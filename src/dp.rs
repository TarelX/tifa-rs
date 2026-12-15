//! Whole-word pronunciation candidate dynamic programming.
//!
//! Exact port of `select_scored_paths` / `_select_sample` from TIFA's
//! `inference/scoring.py`. Consumes the tensor outputs of `score.onnx` and
//! produces joint candidate choices plus conditional scores.

use std::collections::HashMap;

/// Fragment/offset scoring inputs for one sample, sliced out of the
/// `score.onnx` outputs. All indices are plain integers; costs are f32 in
/// the tensors but accumulate in f64 exactly like the Python host code.
pub struct ScoringInput<'a> {
    /// [W, C] valid-candidate mask.
    pub valid: &'a [Vec<bool>],
    /// [P1, 2] (word ID, segment ID) per fragment; 0 marks invalid entries.
    pub descriptors: &'a [[i64; 2]],
    /// [P1, C] nonzero token count per fragment and candidate.
    pub lengths: &'a [Vec<i64>],
    /// [P1, C, P1] log-probability sums per fragment/candidate/offset.
    pub costs: &'a [Vec<Vec<f32>>],
    /// [P1, P1] SPACE log-probability suffix sums.
    pub tails: &'a [Vec<f32>],
    /// [P1] MASK slot count per segment.
    pub capacity: &'a [i64],
}

type State = (i64, i64);

/// Process every fragment of a complete candidate before returning a state.
fn advance(
    state: State,
    pieces: &[usize],
    choice: usize,
    input: &ScoringInput,
) -> Option<(State, f64)> {
    let (mut segment, mut used) = state;
    let mut score = 0.0f64;
    for &fragment in pieces {
        let current = input.descriptors[fragment][1];
        if current != segment {
            score += input.tails[segment as usize][used as usize] as f64;
            segment = current;
            used = 0;
        }
        let length = input.lengths[fragment][choice];
        if used + length > input.capacity[segment as usize] {
            return None;
        }
        score += input.costs[fragment][choice][used as usize] as f64;
        used += length;
    }
    Some(((segment, used), score))
}

/// Whole-word Viterbi and conditional scores with deterministic ties.
///
/// Returns `(choices, scores)`: 1-based candidate per word (0 for absent
/// words) and per-candidate conditional scores (`-inf` when unreachable).
pub fn select_sample(input: &ScoringInput) -> Result<(Vec<i64>, Vec<Vec<f32>>), String> {
    let n_words = input.valid.len();
    let n_candidates = input.valid.first().map(|r| r.len()).unwrap_or(0);

    // forward layers: word index -> {state: value}
    let mut forward: Vec<HashMap<State, f64>> = vec![HashMap::from([((0, 0), 0.0)])];
    let mut ranks: HashMap<State, usize> = HashMap::from([((0, 0), 0)]);
    let mut parents: Vec<HashMap<State, (State, i64)>> = Vec::new();
    let mut layers: Vec<Vec<(State, State, i64, f64)>> = Vec::new();

    for (w, row) in input.valid.iter().enumerate() {
        let pieces: Vec<usize> = input
            .descriptors
            .iter()
            .enumerate()
            .filter(|(_, d)| d[0] == (w + 1) as i64)
            .map(|(i, _)| i)
            .collect();
        let mut candidates: Vec<i64> = row
            .iter()
            .enumerate()
            .filter(|(_, v)| **v)
            .map(|(c, _)| (c + 1) as i64)
            .collect();
        if candidates.is_empty() {
            candidates.push(0);
        }

        let mut following: HashMap<State, f64> = HashMap::new();
        let mut parent: HashMap<State, (State, i64)> = HashMap::new();
        let mut order: HashMap<State, (usize, i64)> = HashMap::new();
        let mut edges: Vec<(State, State, i64, f64)> = Vec::new();

        for (&source, &value) in forward.last().unwrap() {
            for &c in &candidates {
                let transition = if c > 0 {
                    advance(source, &pieces, (c - 1) as usize, input)
                } else {
                    Some((source, 0.0))
                };
                let Some((target, cost)) = transition else { continue };
                edges.push((source, target, c, cost));
                let total = value + cost;
                let key = (ranks[&source], c);
                let better = match (following.get(&target), order.get(&target)) {
                    (None, _) => true,
                    (Some(&existing), _) if total > existing => true,
                    (Some(&existing), Some(&existing_key)) => {
                        total == existing && key < existing_key
                    }
                    _ => false,
                };
                if better {
                    following.insert(target, total);
                    parent.insert(target, (source, c));
                    order.insert(target, key);
                }
            }
        }
        if following.is_empty() {
            return Err("No complete pronunciation path fits the scoring template.".into());
        }
        // Python: sorted(order, key=order.get) — sort target states by their
        // (rank, c) tuples, stably.
        let mut ordered: Vec<State> = order.keys().copied().collect();
        ordered.sort_by_key(|s| order[s]);
        ranks = ordered
            .into_iter()
            .enumerate()
            .map(|(rank, state)| (state, rank))
            .collect();
        forward.push(following);
        parents.push(parent);
        layers.push(edges);
    }

    let terminal: HashMap<State, f64> = forward
        .last()
        .unwrap()
        .keys()
        .map(|&state| (state, input.tails[state.0 as usize][state.1 as usize] as f64))
        .collect();

    // Best final state: max value + terminal; ties broken by smallest rank.
    // Python: min(states, key=lambda x: (-(forward[x] + terminal[x]), ranks[x]))
    let mut best_state: Option<State> = None;
    let mut best_total = f64::INFINITY;
    for &s in forward.last().unwrap().keys() {
        let total = -(forward.last().unwrap()[&s] + terminal[&s]);
        let better = match best_state {
            None => true,
            Some(bs) => {
                total < best_total || (total == best_total && ranks[&s] < ranks[&bs])
            }
        };
        if better {
            best_state = Some(s);
            best_total = total;
        }
    }
    let mut state = best_state.unwrap();

    let mut choices = vec![0i64; n_words];
    for i in (0..n_words).rev() {
        let (prev_state, choice) = parents[i][&state];
        choices[i] = choice;
        state = prev_state;
    }

    // Conditional candidate scores via the backward pass.
    let mut scores = vec![vec![f32::NEG_INFINITY; n_candidates]; n_words];
    let mut backward = terminal;
    for i in (0..n_words).rev() {
        let mut previous: HashMap<State, f64> =
            forward[i].keys().map(|&s| (s, f64::NEG_INFINITY)).collect();
        for &(source, target, c, cost) in &layers[i] {
            let suffix = cost + backward[&target];
            if suffix > previous[&source] {
                previous.insert(source, suffix);
            }
            if c > 0 {
                let value = forward[i][&source] + suffix;
                let entry = &mut scores[i][(c - 1) as usize];
                if value > *entry as f64 {
                    *entry = value as f32;
                }
            }
        }
        backward = previous;
    }
    Ok((choices, scores))
}

/// Normalize conditional scores: divide by total MASK capacity, add
/// `log(vocab_size)`. Mirrors `select_scored_paths`.
pub fn normalize_scores(scores: &mut [Vec<f32>], capacity: &[i64], vocab_size: usize) {
    let count: i64 = capacity.iter().sum();
    if count > 0 {
        let factor = (vocab_size as f32).ln();
        for row in scores.iter_mut() {
            for value in row.iter_mut() {
                if value.is_finite() {
                    *value = *value / count as f32 + factor;
                } else if *value == f32::NEG_INFINITY {
                    // -inf / count + log(V) is still -inf.
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Single word, single fragment, single candidate: the DP must pick the
    /// only choice and score it as fragment cost plus terminal tail.
    #[test]
    fn single_candidate_passthrough() {
        // P=1 so P1=2: offsets and capacities stay within {0, 1}.
        let valid = vec![vec![true]];
        let descriptors = [[0i64, 0i64], [1, 1]];
        let lengths = vec![vec![0i64], vec![1]];
        // Fragment 1, candidate 0, offset 0: cost -1.5.
        let mut costs = vec![vec![vec![0.0f32; 2]; 1]; 2];
        costs[1] = vec![vec![-1.5, -2.5]];
        let tails = vec![vec![0.0f32, 0.0], vec![-0.25, 0.0]];
        let capacity = vec![0i64, 1];
        let input = ScoringInput {
            valid: &valid,
            descriptors: &descriptors,
            lengths: &lengths,
            costs: &costs,
            tails: &tails,
            capacity: &capacity,
        };
        let (choices, scores) = select_sample(&input).unwrap();
        assert_eq!(choices, vec![1]);
        assert_eq!(scores[0][0], -1.5); // fragment fills the segment: terminal tail is 0
    }
}
