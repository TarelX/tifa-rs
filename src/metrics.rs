//! Reference-free alignment quality metrics.
//!
//! Port of `modules/metrics/reference_free.py`: confidence, determinacy
//! and monotonicity over a spans/similarity pair for one sample.

/// Mean similarity within predicted spans, averaged over valid tokens.
/// Zero-width spans contribute 0.
pub fn compute_confidence(spans: &[(f64, f64)], similarity: &[f32], t: usize, n: usize) -> f32 {
    let mut total = 0f64;
    for tok in 0..n {
        let (s, e) = spans[tok];
        let mut sum = 0f64;
        let mut count = 0usize;
        for frame in (s as usize)..(e as usize).min(t) {
            if frame >= s as usize {
                sum += similarity[frame * n + tok] as f64;
                count += 1;
            }
        }
        if count > 0 {
            total += sum / count as f64;
        }
    }
    (total / n.max(1) as f64) as f32
}

/// Frame-to-token assignment shared by determinacy and monotonicity.
///
/// Returns `(token_idx or -1 per frame)`.
fn frame_assignment(spans: &[(f64, f64)], t: usize) -> Vec<i64> {
    let onsets: Vec<f64> = spans.iter().map(|&(s, _)| s).collect();
    let offsets: Vec<f64> = spans.iter().map(|&(_, e)| e).collect();
    let mut out = Vec::with_capacity(t);
    for frame in 0..t {
        let frame_f = frame as f64;
        // searchsorted(onsets, frame, side="right") - 1
        let mut pos: i64 = -1;
        for (i, &onset) in onsets.iter().enumerate() {
            if onset <= frame_f {
                pos = i as i64;
            } else {
                break;
            }
        }
        if pos >= 0 && frame_f < offsets[pos as usize] {
            out.push(pos);
        } else {
            out.push(-1);
        }
    }
    out
}

/// ReLU-activated powered similarity with invalid entries zeroed.
fn activated(similarity: &[f32], power: f32) -> Vec<f64> {
    similarity
        .iter()
        .map(|&v| if v > 0.0 { (v as f64).powf(power as f64) } else { 0.0 })
        .collect()
}

/// Determinacy numerator/denominator for one sample.
///
/// `width`: neighborhood half-width in tokens; `None` = all tokens.
pub fn compute_determinacy(
    spans: &[(f64, f64)],
    similarity: &[f32],
    t: usize,
    n: usize,
    power: f32,
    width: Option<usize>,
) -> (f64, f64) {
    let a = activated(similarity, power);
    let assignment = frame_assignment(spans, t);
    let onsets: Vec<f64> = spans.iter().map(|&(s, _)| s).collect();

    // local_sum[frame][tok]: windowed sum over token dim at each frame.
    // Since `a` is frame-major [T,N], compute per frame.
    let mut numerator = 0f64;
    let mut denominator = 0f64;
    let n_per_item = n as i64 - 1;
    for frame in 0..t {
        // pos: same searchsorted as frame_assignment but keep gap logic.
        let frame_f = frame as f64;
        let mut pos: i64 = -1;
        for (i, &onset) in onsets.iter().enumerate() {
            if onset <= frame_f {
                pos = i as i64;
            } else {
                break;
            }
        }
        let is_token = assignment[frame] >= 0;
        // numerator contribution: activation of assigned token, gaps -> 0.
        if is_token {
            let tok = assignment[frame] as usize;
            numerator += a[frame * n + tok];
        }
        // denominator index: token position or clamped gap position.
        let denom_idx = if is_token {
            assignment[frame]
        } else {
            let gap_pos = (pos + 1).max(0).min(n_per_item);
            gap_pos
        };
        if denom_idx < 0 {
            continue;
        }
        let center = denom_idx as usize;
        let sum: f64 = match width {
            None => (0..n).map(|tok| a[frame * n + tok]).sum(),
            Some(w) => {
                let lo = center.saturating_sub(w);
                let hi = (center + w).min(n - 1);
                (lo..=hi).map(|tok| a[frame * n + tok]).sum()
            }
        };
        denominator += sum;
    }
    (numerator, denominator)
}

/// Monotonicity: forward mass ratio averaged over valid token frames.
pub fn compute_monotonicity(
    spans: &[(f64, f64)],
    similarity: &[f32],
    t: usize,
    n: usize,
    power: f32,
    width: Option<usize>,
) -> f32 {
    let a = activated(similarity, power);
    let assignment = frame_assignment(spans, t);
    let mut sum_ratio = 0f64;
    let mut valid_count = 0usize;
    for frame in 0..t {
        let tok = assignment[frame];
        if tok < 0 {
            continue;
        }
        let tok = tok as usize;
        // forward: tokens >= tok; backward: tokens < tok (within width).
        let (fwd, bwd) = match width {
            None => {
                let f: f64 = (tok..n).map(|j| a[frame * n + j]).sum();
                let b: f64 = (0..tok).map(|j| a[frame * n + j]).sum();
                (f, b)
            }
            Some(w) => {
                let hi = (tok + w).min(n - 1);
                let lo = tok.saturating_sub(w);
                let f: f64 = (tok..=hi).map(|j| a[frame * n + j]).sum();
                let b: f64 = (lo..tok).map(|j| a[frame * n + j]).sum();
                (f, b)
            }
        };
        let total = fwd + bwd;
        if total > 0.0 {
            sum_ratio += fwd / total;
            valid_count += 1;
        }
    }
    (sum_ratio / valid_count.max(1) as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confidence_perfect_alignment() {
        // 2 tokens, 4 frames; token 0 spans frames 0-1, token 1 spans 2-3.
        let similarity = vec![
            1.0, 0.0, // frame 0
            1.0, 0.0, // frame 1
            0.0, 1.0, // frame 2
            0.0, 1.0, // frame 3
        ];
        let spans = vec![(0.0, 2.0), (2.0, 4.0)];
        let conf = compute_confidence(&spans, &similarity, 4, 2);
        assert!((conf - 1.0).abs() < 1e-6);
    }

    #[test]
    fn frame_assignment_basic() {
        let spans = vec![(0.0, 2.0), (2.0, 4.0)];
        let assign = frame_assignment(&spans, 5);
        assert_eq!(assign, vec![0, 0, 1, 1, -1]);
    }
}
