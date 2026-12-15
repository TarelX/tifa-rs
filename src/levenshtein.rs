//! Sequence alignment via standard Levenshtein DP.
//!
//! Exact port of TIFA's `lib/levenshtein.py`. Cost is 0 for equality and 1
//! for substitution/indel. Backtrack prefers match over delete over insert.

/// Levenshtein edit distance between two sequences.
pub fn levenshtein_distance<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let (n, m) = (a.len(), b.len());
    let mut dp: Vec<usize> = (0..=m).collect();
    for i in 1..=n {
        let mut prev = dp[0];
        dp[0] = i;
        for j in 1..=m {
            let tmp = dp[j];
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            dp[j] = (prev + cost).min(dp[j] + 1).min(dp[j - 1] + 1);
            prev = tmp;
        }
    }
    dp[m]
}

/// Align `orig` to `mut` via Levenshtein DP.
///
/// Returns `(aligned_orig, aligned_mut)`, both the same length, with `None`
/// marking gaps. Elements of `orig`/`mut` may themselves be `None` (profile
/// consensus columns); equality follows `Option` semantics.
pub fn align_sequences<T: Clone + PartialEq>(
    orig: &[T],
    mutated: &[T],
) -> (Vec<Option<T>>, Vec<Option<T>>) {
    let (n, m) = (orig.len(), mutated.len());
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for (i, row) in dp.iter_mut().enumerate().take(n + 1) {
        row[0] = i;
    }
    for j in 0..=m {
        dp[0][j] = j;
    }

    for i in 1..=n {
        for j in 1..=m {
            let cost = if orig[i - 1] == mutated[j - 1] { 0 } else { 1 };
            let match_val = dp[i - 1][j - 1] + cost;
            let delete_val = dp[i - 1][j] + 1;
            let insert_val = dp[i][j - 1] + 1;
            dp[i][j] = if match_val <= delete_val && match_val <= insert_val {
                match_val
            } else if delete_val <= insert_val {
                delete_val
            } else {
                insert_val
            };
        }
    }

    let mut al_orig: Vec<Option<T>> = Vec::new();
    let mut al_mut: Vec<Option<T>> = Vec::new();
    let (mut i, mut j) = (n, m);
    while i > 0 || j > 0 {
        let match_ok = if i > 0 && j > 0 {
            let cost = if orig[i - 1] == mutated[j - 1] { 0 } else { 1 };
            dp[i][j] == dp[i - 1][j - 1] + cost
        } else {
            false
        };
        if match_ok {
            al_orig.push(Some(orig[i - 1].clone()));
            al_mut.push(Some(mutated[j - 1].clone()));
            i -= 1;
            j -= 1;
        } else if i > 0 && dp[i][j] == dp[i - 1][j] + 1 {
            al_orig.push(Some(orig[i - 1].clone()));
            al_mut.push(None);
            i -= 1;
        } else {
            al_orig.push(None);
            al_mut.push(Some(mutated[j - 1].clone()));
            j -= 1;
        }
    }

    al_orig.reverse();
    al_mut.reverse();
    (al_orig, al_mut)
}

/// Column-wise consensus from a row-oriented profile (all rows same length).
///
/// Ties resolve to the token whose first appearance scanning rows top-to-bottom
/// is earliest, matching Python's `max(dict, key=dict.get)` insertion-order
/// semantics.
fn build_consensus<T: Clone + PartialEq>(rows: &[Vec<Option<T>>]) -> Vec<Option<T>> {
    let n_cols = rows[0].len();
    let mut consensus: Vec<Option<T>> = Vec::with_capacity(n_cols);
    for col in 0..n_cols {
        // (token, count, first-seen order) — insertion order preserved.
        let mut counts: Vec<(&T, usize)> = Vec::new();
        for row in rows {
            if let Some(token) = &row[col] {
                match counts.iter_mut().find(|(t, _)| *t == token) {
                    Some(entry) => entry.1 += 1,
                    None => counts.push((token, 1)),
                }
            }
        }
        // First-maximal wins on ties (Python `max` semantics; Rust's
        // `max_by` would return the last maximum instead).
        let mut best: Option<(&T, usize)> = None;
        for entry in &counts {
            if best.is_none() || entry.1 > best.unwrap().1 {
                best = Some(*entry);
            }
        }
        consensus.push(best.map(|(t, _)| t.clone()));
    }
    consensus
}

/// Align `new_path` to the existing profile and merge it in.
///
/// The consensus row is aligned as a sequence of `Option<T>` elements, where
/// a consensus `None` never equals a new-path token — exactly matching the
/// Python semantics of comparing `None` columns against real tokens.
fn merge_profile<T: Clone + PartialEq>(
    rows: &[Vec<Option<T>>],
    new_path: &[T],
) -> Vec<Vec<Option<T>>> {
    let consensus = build_consensus(rows);
    let wrapped: Vec<Option<T>> = new_path.iter().map(|t| Some(t.clone())).collect();
    let (al_c, al_p) = align_sequences(&consensus, &wrapped);

    // Update existing rows: insert None where the consensus had a gap.
    let mut new_rows: Vec<Vec<Option<T>>> = Vec::with_capacity(rows.len() + 1);
    for old_row in rows {
        let mut new_row: Vec<Option<T>> = Vec::with_capacity(al_c.len());
        let mut old_idx = 0;
        for c_tok in &al_c {
            if c_tok.is_some() {
                new_row.push(old_row[old_idx].clone());
                old_idx += 1;
            } else {
                new_row.push(None);
            }
        }
        new_rows.push(new_row);
    }
    // Flatten: outer None is an alignment gap; Some(inner) unwraps to the
    // emitted token (the wrapping is always Some for new-path elements).
    new_rows.push(al_p.into_iter().map(|cell| cell.unwrap_or(None)).collect());
    new_rows
}

/// Align paths while preserving every source row, including duplicates.
pub fn align_multiple_sequences<T: Clone + PartialEq>(paths: &[Vec<T>]) -> Vec<Vec<Option<T>>> {
    if paths.is_empty() {
        return Vec::new();
    }
    let mut rows: Vec<Vec<Option<T>>> = vec![paths[0].iter().map(|t| Some(t.clone())).collect()];
    for path in &paths[1..] {
        rows = merge_profile(&rows, path);
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_basics() {
        assert_eq!(levenshtein_distance(&[1, 2, 3], &[1, 2, 3]), 0);
        assert_eq!(levenshtein_distance(&[1, 2, 3], &[1, 2]), 1);
        assert_eq!(levenshtein_distance(&[1, 2, 3], &[1, 4, 3]), 1);
        assert_eq!(levenshtein_distance::<i32>(&[], &[1, 2]), 2);
    }

    #[test]
    fn align_simple() {
        let (a, b) = align_sequences(&[1, 2, 3], &[1, 3]);
        assert_eq!(a, vec![Some(1), Some(2), Some(3)]);
        assert_eq!(b, vec![Some(1), None, Some(3)]);
    }

    #[test]
    fn align_prefers_match_over_indel() {
        // Substitution pairs cost the same as indel runs but produce a
        // shorter alignment, which the match-first ordering prefers.
        let (a, b) = align_sequences(&[1, 2], &[2, 1]);
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), 2);
    }

    #[test]
    fn multi_alignment_consensus() {
        // Three rows; the consensus column votes determine gap placement.
        let paths = vec![vec![3, 4, 5], vec![3, 5], vec![3, 4, 4, 5]];
        let rows = align_multiple_sequences(&paths);
        assert_eq!(rows.len(), 3);
        let width = rows[0].len();
        assert!(rows.iter().all(|r| r.len() == width));
        // Row 0 and row 2 share the 3..4..5 skeleton; row 1 has a gap at the
        // position of token 4 in at least one consistent column layout.
        let row1_tokens: Vec<i32> = rows[1].iter().flatten().copied().collect();
        assert_eq!(row1_tokens, vec![3, 5]);
    }
}
