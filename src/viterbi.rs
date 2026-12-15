//! Flat forced-alignment Viterbi decoder.
//!
//! Exact port of `_decode_flat_single` / `_decode_flat_batch` /
//! `_canonicalize_skipped_spans` from TIFA's `modules/decoding.py`
//! (originally numba-jitted; Rust is natively fast).
//!
//! Every token emits at least one frame or pays `skip_penalty`, including
//! prefixes and suffixes. Exits and skips consume no frames. Groups restrict
//! gap waiting, not zero-time transitions.

/// Decode one sample: `sim` is `[T, N]` cosine similarities (row-major flat
/// slice), `gap_allowed` has N+1 entries. Returns `(onset, offset)` frame
/// spans per token; degenerate spans have onset == offset.
pub fn decode_flat_single(sim: &[f32], t_frames: usize, n_tokens: usize, skip_penalty: f32, gap_allowed: &[bool]) -> Vec<(i64, i64)> {
    let t_count = t_frames;
    let n = n_tokens;
    let penalty = skip_penalty;
    let sim_at = |t: usize, i: usize| sim[t * n + i];

    let mut gap = vec![f32::NEG_INFINITY; n + 1];
    let mut token = vec![f32::NEG_INFINITY; n];
    // gap_back[t, i]: 0 = wait, 1 = exit from token, 2 = skip
    let mut gap_back = vec![vec![0i8; n + 1]; t_count + 1];
    // token_back[t, i]: 1 = entered from gap, 0 = stayed in token
    let mut token_back = vec![vec![0i8; n]; t_count + 1];
    gap[0] = 0.0;
    for i in 0..n {
        gap[i + 1] = gap[i] - penalty;
        gap_back[0][i + 1] = 2; // skip
    }

    for t in 1..=t_count {
        let mut next_token = vec![0f32; n];
        let mut next_gap = vec![f32::NEG_INFINITY; n + 1];
        for i in 0..n {
            let mut best = token[i];
            if gap[i] > best {
                best = gap[i];
                token_back[t][i] = 1; // enter from gap
            }
            next_token[i] = best + sim_at(t - 1, i);
        }
        for i in 0..=n {
            if gap_allowed[i] {
                next_gap[i] = gap[i]; // wait consumes one frame
            }
        }
        for i in 0..n {
            if next_token[i] > next_gap[i + 1] {
                next_gap[i + 1] = next_token[i];
                gap_back[t][i + 1] = 1; // exit without consuming a frame
            }
            let skipped = next_gap[i] - penalty;
            if skipped > next_gap[i + 1] {
                next_gap[i + 1] = skipped;
                gap_back[t][i + 1] = 2;
            }
        }
        gap = next_gap;
        token = next_token;
    }

    let mut spans = vec![(-1i64, -1i64); n];
    let mut t = t_count as i64;
    let mut i = n as i64;
    let mut in_token = false;
    while t > 0 || i > 0 || in_token {
        if in_token {
            let iu = i as usize;
            if spans[iu].1 < 0 {
                spans[iu].1 = t;
            }
            spans[iu].0 = t - 1;
            let entered = token_back[t as usize][iu];
            t -= 1;
            if entered == 1 {
                in_token = false;
            }
        } else {
            let source = gap_back[t as usize][i as usize];
            if source == 0 {
                t -= 1;
            } else if source == 1 {
                i -= 1;
                in_token = true;
            } else {
                i -= 1;
                let iu = i as usize;
                spans[iu].0 = t;
                spans[iu].1 = t;
            }
        }
    }
    canonicalize_skipped_spans(&mut spans, t_count as i64, gap_allowed);
    spans
}

/// Place silence at the first permitted gap in each skipped-token run.
fn canonicalize_skipped_spans(spans: &mut [(i64, i64)], total_t: i64, gap_allowed: &[bool]) {
    let n = spans.len();
    let mut lo = 0usize;
    while lo < n {
        if spans[lo].0 != spans[lo].1 {
            lo += 1;
            continue;
        }
        let mut hi = lo;
        while hi + 1 < n && spans[hi + 1].0 == spans[hi + 1].1 {
            hi += 1;
        }
        let left = if lo > 0 { spans[lo - 1].1 } else { 0 };
        let right = if hi + 1 < n { spans[hi + 1].0 } else { total_t };
        let mut gap_index = lo;
        while gap_index <= hi + 1 && !gap_allowed[gap_index] {
            gap_index += 1;
        }
        if gap_index > hi + 1 {
            assert!(left == right, "skipped run with no permitted gap must have matching anchors");
        }
        for i in lo..=hi {
            let anchor = if i < gap_index { left } else { right };
            spans[i].0 = anchor;
            spans[i].1 = anchor;
        }
        lo = hi + 1;
    }
}

/// Build the per-position gap permission array from group IDs.
///
/// `gap_allowed[i]` for `1 <= i < N` is true when the group boundary exists
/// between tokens i-1 and i. Without groups every gap is allowed.
pub fn gap_allowed_from_groups(groups: Option<&[i64]>, n: usize) -> Vec<bool> {
    let mut gap_allowed = vec![true; n + 1];
    if let Some(groups) = groups {
        for i in 1..n {
            gap_allowed[i] = groups[i - 1] != groups[i];
        }
    }
    gap_allowed
}

/// Decode a batch: `sims[b]` is row-major `[T_b, N_b]`. `groups[b]` is
/// per-token group IDs or None. Returns spans per sample.
pub fn decode_flat_batch(
    sims: &[&[f32]],
    frame_lengths: &[usize],
    token_lengths: &[usize],
    groups: &[Option<&[i64]>],
    skip_penalty: f32,
) -> Vec<Vec<(i64, i64)>> {
    use rayon::prelude::*;
    sims.par_iter()
        .enumerate()
        .map(|(b, sim)| {
            let (t, n) = (frame_lengths[b], token_lengths[b]);
            if n == 0 || t == 0 {
                return vec![(0i64, 0i64); n];
            }
            let gap_allowed = gap_allowed_from_groups(groups[b], n);
            decode_flat_single(sim, t, n, skip_penalty, &gap_allowed)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Single token over 4 frames: the token must cover all frames when its
    /// emission is positive everywhere.
    #[test]
    fn single_token_full_coverage() {
        let sim = [0.5f32, 0.6, 0.4, 0.7]; // T=4, N=1
        let spans = decode_flat_single(&sim, 4, 1, 0.5, &[true, true]);
        assert_eq!(spans, vec![(0, 4)]);
    }

    /// Two tokens with a clear boundary: token 0 strong in frames 0-1, token
    /// 1 strong in frames 2-3.
    #[test]
    fn two_token_boundary() {
        #[rustfmt::skip]
        let sim = [
            0.9f32, 0.0, // t0
            0.8, 0.1, // t1
            0.1, 0.8, // t2
            0.0, 0.9, // t3
        ];
        let spans = decode_flat_single(&sim, 4, 2, 0.5, &[true, true, true]);
        assert_eq!(spans, vec![(0, 2), (2, 4)]);
    }

    /// A token with terrible emission everywhere should be skipped (zero-width
    /// span) when skipping is cheaper than emitting a frame.
    #[test]
    fn skipped_token_zero_width() {
        #[rustfmt::skip]
        let sim = [
            0.9f32, -5.0, 0.0,
            0.9, -5.0, 0.0,
            0.0, -5.0, 0.9,
            0.0, -5.0, 0.9,
        ];
        let spans = decode_flat_single(&sim, 4, 3, 0.5, &[true, true, true, true]);
        assert_eq!(spans[0], (0, 2));
        assert_eq!(spans[1].0, spans[1].1); // skipped: zero width
        assert_eq!(spans[2], (2, 4));
        // Right-anchored at the permitted gap: sits at the boundary of token 2.
        assert_eq!(spans[1], (2, 2));
    }

    /// Emissions at the sequence boundary: a leading token with bad emission
    /// pays the skip penalty rather than consuming frames.
    #[test]
    fn boundary_skip() {
        #[rustfmt::skip]
        let sim = [
            -5.0f32, 0.9,
            -5.0, 0.9,
        ];
        let spans = decode_flat_single(&sim, 2, 2, 0.5, &[true, true, true]);
        assert_eq!(spans[0].0, spans[0].1); // skipped prefix
        assert_eq!(spans[1], (0, 2));
    }
}
