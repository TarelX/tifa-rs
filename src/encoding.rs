//! Encode complete G2P paths into numeric candidate grids.
//!
//! Exact port of TIFA's `lib/g2p_encoding.py`. Candidate columns remain
//! intact across each word's aligned rows; the candidates mask distinguishes
//! empty paths from absent candidates.

use std::collections::HashSet;

use ndarray::Array2;

use crate::g2p_types::{G2PLanguage, G2PWord};
use crate::levenshtein::align_multiple_sequences;
use crate::vocabulary::{qualify_symbol, Vocabulary, NUM_RESERVED_TOKENS};

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct G2PEncodingError(pub String);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OovHandling {
    Raise,
    Discard,
    Force,
}

/// Candidate metadata retained outside the numeric grids.
#[derive(Debug, Clone)]
pub struct CandidateMeta {
    pub reading: usize,
    pub phonemes: Vec<String>,
    pub scripts: Vec<String>,
}

/// Numeric grids laid out for the ONNX scoring/selection pipeline.
///
/// - `paths` [P, C]: complete candidate columns; 0 for aligned gaps/padding
/// - `words` [P]: word IDs w+1; 0 for padding
/// - `groups` [P, C]: consecutive group IDs within each candidate; 0 for gaps
/// - `candidates` [W, C]: validity mask (empty path vs absent candidate)
pub struct EncodedGrids {
    pub paths: Array2<i64>,
    pub words: ndarray::Array1<i64>,
    pub groups: Array2<i64>,
    pub candidates: Array2<bool>,
    pub lexicon: Vec<Vec<CandidateMeta>>,
    pub texts: Vec<String>,
}

/// Resolve a phoneme, or qualify it with the first language when unresolved.
///
/// Returns `(token, symbol)`; token is `None` for stop symbols and
/// unresolvable phonemes.
pub fn resolve_phoneme(
    phoneme: &str,
    language: Option<&G2PLanguage>,
    vocabulary: Option<&Vocabulary>,
    languages: &[String],
    default_language: Option<&str>,
    global_symbols: &HashSet<String>,
    stop_symbols: &HashSet<String>,
) -> (Option<i64>, String) {
    let candidates: Vec<&str> = match language {
        Some(G2PLanguage::Any) => {
            if !languages.is_empty() {
                languages.iter().map(|s| s.as_str()).collect()
            } else if let Some(dl) = default_language {
                vec![dl]
            } else {
                Vec::new()
            }
        }
        other => {
            let tag = match other {
                Some(G2PLanguage::Tag(t)) => Some(t.as_str()),
                _ => default_language,
            };
            tag.into_iter().collect()
        }
    };
    let candidates: &[&str] = if global_symbols.contains(phoneme) { &[] } else { &candidates };
    let fallback = qualify_symbol(phoneme, candidates.first().copied(), global_symbols);
    if stop_symbols.contains(phoneme) {
        return (None, phoneme.to_string());
    }
    if stop_symbols.contains(&fallback) {
        return (None, fallback);
    }
    if let Some(vocab) = vocabulary {
        let owned: Vec<String> = candidates.iter().map(|s| s.to_string()).collect();
        if let Some(resolved) = vocab.resolve(phoneme, &owned) {
            return (Some(resolved.0), resolved.1);
        }
    }
    (None, fallback)
}

struct PathCandidate {
    tokens: Vec<i64>,
    groups: Vec<i64>,
    phonemes: Vec<String>,
    scripts: Vec<String>,
    reading: usize,
}

/// Convert G2P words into numeric grids plus candidate metadata.
///
/// Exact port of `encode_paths`. In force mode an OOV removes the entire
/// candidate, never just a phone.
pub fn encode_paths(
    words: &[G2PWord],
    vocabulary: &Vocabulary,
    oov_handling: OovHandling,
    default_language: Option<&str>,
    languages: &[String],
    global_symbols: &HashSet<String>,
    stop_symbols: &HashSet<String>,
) -> Result<EncodedGrids, G2PEncodingError> {
    let mut all_paths: Vec<Vec<PathCandidate>> = Vec::new();
    for word in words {
        let mut candidates: Vec<PathCandidate> = Vec::new();
        for (reading_index, reading) in word.readings.iter().enumerate() {
            for path in &reading.paths {
                let mut tokens: Vec<i64> = Vec::new();
                let mut groups: Vec<i64> = Vec::new();
                let mut phonemes: Vec<String> = Vec::new();
                let mut scripts: Vec<String> = Vec::new();
                let mut unknown: Vec<String> = Vec::new();
                for group in path {
                    if group.phonemes.is_empty() {
                        return Err(G2PEncodingError(
                            "An empty pronunciation must be an empty path, not an empty group."
                                .into(),
                        ));
                    }
                    let mut group_tokens: Vec<i64> = Vec::new();
                    let mut group_phonemes: Vec<String> = Vec::new();
                    for phoneme in &group.phonemes {
                        let (token, symbol) = resolve_phoneme(
                            phoneme,
                            word.language.as_ref(),
                            Some(vocabulary),
                            languages,
                            default_language,
                            global_symbols,
                            stop_symbols,
                        );
                        if stop_symbols.contains(&symbol) {
                            continue;
                        }
                        let Some(token) = token else {
                            unknown.push(phoneme.clone());
                            continue;
                        };
                        if token < NUM_RESERVED_TOKENS {
                            return Err(G2PEncodingError(format!(
                                "Reserved token in G2P output: {phoneme:?}"
                            )));
                        }
                        group_tokens.push(token);
                        group_phonemes.push(symbol);
                    }
                    if !group_tokens.is_empty() {
                        scripts.push(group.script.clone());
                        tokens.extend(&group_tokens);
                        phonemes.extend(group_phonemes);
                        let group_id = scripts.len() as i64;
                        groups.extend(std::iter::repeat(group_id).take(group_tokens.len()));
                    }
                }
                if !unknown.is_empty() {
                    if oov_handling == OovHandling::Force {
                        continue;
                    }
                    return Err(G2PEncodingError(format!(
                        "Unknown phonemes {unknown:?} in word {:?}",
                        word.text
                    )));
                }
                candidates.push(PathCandidate {
                    tokens,
                    groups,
                    phonemes,
                    scripts,
                    reading: reading_index,
                });
            }
        }
        if candidates.is_empty() && oov_handling != OovHandling::Force {
            return Err(G2PEncodingError(format!(
                "No pronunciation paths for word {:?}",
                word.text
            )));
        }
        all_paths.push(candidates);
    }
    Ok(pack_paths(all_paths, words))
}

/// Lay out whole-word candidates without splitting or deduplicating them.
fn pack_paths(all_paths: Vec<Vec<PathCandidate>>, words: &[G2PWord]) -> EncodedGrids {
    // Per word: align candidate token sequences into a shared profile.
    let mut profiles: Vec<Array2<i64>> = Vec::new();
    for candidates in &all_paths {
        let token_rows: Vec<Vec<i64>> = candidates.iter().map(|c| c.tokens.clone()).collect();
        let rows = align_multiple_sequences(&token_rows);
        let width = rows.first().map(|r| r.len()).unwrap_or(0);
        let mut profile = Array2::<i64>::zeros((candidates.len(), width));
        for (c, row) in rows.iter().enumerate() {
            for (col, tok) in row.iter().enumerate() {
                profile[[c, col]] = tok.unwrap_or(0);
            }
        }
        profiles.push(profile);
    }

    let capacity = profiles.iter().map(|p| p.ncols()).sum::<usize>().max(1);
    let width = all_paths.iter().map(|c| c.len()).max().unwrap_or(0).max(1);
    let n_words = all_paths.len();

    let mut tokens = Array2::<i64>::zeros((capacity, width));
    let mut groups = Array2::<i64>::zeros((capacity, width));
    let mut owners = ndarray::Array1::<i64>::zeros(capacity);
    let mut valid = Array2::<bool>::default((n_words, width));

    let lexicon: Vec<Vec<CandidateMeta>> = all_paths
        .iter()
        .map(|candidates| {
            candidates
                .iter()
                .map(|c| CandidateMeta {
                    reading: c.reading,
                    phonemes: c.phonemes.clone(),
                    scripts: c.scripts.clone(),
                })
                .collect()
        })
        .collect();

    let mut offset = 0usize;
    for (w, (candidates, profile)) in all_paths.iter().zip(profiles.iter()).enumerate() {
        let size = profile.ncols();
        let count = candidates.len();
        for c in 0..count {
            valid[[w, c]] = true;
        }
        for r in 0..size {
            owners[offset + r] = (w + 1) as i64;
            for c in 0..count {
                tokens[[offset + r, c]] = profile[[c, r]];
            }
        }
        for (c, candidate) in candidates.iter().enumerate() {
            // `present` positions are the non-gap cells of this candidate's
            // aligned row; they line up 1:1 with the raw token sequence.
            let mut src = 0usize;
            for r in 0..size {
                if profile[[c, r]] != 0 {
                    groups[[offset + r, c]] = candidate.groups[src];
                    src += 1;
                }
            }
        }
        offset += size;
    }

    EncodedGrids {
        paths: tokens,
        words: owners,
        groups,
        candidates: valid,
        lexicon,
        texts: words.iter().map(|w| w.text.clone()).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::g2p_types::{G2PGroup, G2PReading};

    fn word(text: &str, paths: Vec<Vec<(&str, Vec<&str>)>>) -> G2PWord {
        G2PWord::new(
            text,
            vec![G2PReading {
                paths: paths
                    .into_iter()
                    .map(|path| {
                        path.into_iter()
                            .map(|(script, phonemes)| G2PGroup {
                                script: script.to_string(),
                                phonemes: phonemes.into_iter().map(|p| p.to_string()).collect(),
                            })
                            .collect()
                    })
                    .collect(),
            }],
        )
    }

    fn test_vocab() -> Vocabulary {
        Vocabulary::new_ordered(
            ["aa", "bb", "en/aa", "zh/ni", "zh/h", "zh/ao"]
                .into_iter()
                .enumerate()
                .map(|(i, s)| (s.to_string(), i as i64 + 3)),
        )
    }

    fn no_symbols() -> HashSet<String> {
        HashSet::new()
    }

    #[test]
    fn single_word_single_candidate() {
        let words = vec![word("aa", vec![vec![("aa", vec!["aa"])]])];
        let grids = encode_paths(
            &words,
            &test_vocab(),
            OovHandling::Raise,
            None,
            &[],
            &no_symbols(),
            &no_symbols(),
        )
        .unwrap();
        assert_eq!(grids.paths.shape(), &[1, 1]);
        assert_eq!(grids.paths[[0, 0]], 3); // bare "aa" id
        assert_eq!(grids.words[0], 1);
        assert_eq!(grids.candidates[[0, 0]], true);
        assert_eq!(grids.groups[[0, 0]], 1);
    }

    #[test]
    fn two_candidates_align_with_gap() {
        // Candidates [aa, bb] and [bb]: alignment introduces one gap column.
        let words = vec![word(
            "aabb",
            vec![
                vec![("aa", vec!["aa"]), ("bb", vec!["bb"])],
                vec![("bb", vec!["bb"])],
            ],
        )];
        let grids = encode_paths(
            &words,
            &test_vocab(),
            OovHandling::Raise,
            None,
            &[],
            &no_symbols(),
            &no_symbols(),
        )
        .unwrap();
        // Two aligned rows: candidate 0 occupies both, candidate 1 has a gap.
        assert_eq!(grids.paths.shape()[0], 2);
        let col0: Vec<i64> = grids.paths.column(0).to_vec();
        let col1: Vec<i64> = grids.paths.column(1).to_vec();
        assert!(col0.contains(&0) == false); // candidate 0 fully occupied
        assert!(col1.contains(&0)); // candidate 1 has one gap
        assert!(col1.iter().filter(|&&t| t == 4).count() == 1);
    }

    #[test]
    fn oov_force_drops_candidate() {
        let words = vec![word(
            "zz",
            vec![vec![("zz", vec!["zz"])], vec![("aa", vec!["aa"])]],
        )];
        let grids = encode_paths(
            &words,
            &test_vocab(),
            OovHandling::Force,
            None,
            &[],
            &no_symbols(),
            &no_symbols(),
        )
        .unwrap();
        // The dropped candidate never enters the list: the survivor shifts
        // to index 0 and is the only valid candidate.
        assert_eq!(grids.candidates[[0, 0]], true);
        assert_eq!(grids.lexicon[0].len(), 1);
        assert_eq!(grids.lexicon[0][0].phonemes, vec!["aa".to_string()]);
    }

    #[test]
    fn oov_raise_errors() {
        let words = vec![word("zz", vec![vec![("zz", vec!["zz"])]])];
        assert!(encode_paths(
            &words,
            &test_vocab(),
            OovHandling::Raise,
            None,
            &[],
            &no_symbols(),
            &no_symbols(),
        )
        .is_err());
    }

    #[test]
    fn empty_candidate_keeps_valid_mask() {
        // An empty path is a valid empty candidate: contributes no rows.
        let words = vec![word("sil", vec![vec![]])];
        let grids = encode_paths(
            &words,
            &test_vocab(),
            OovHandling::Raise,
            None,
            &[],
            &no_symbols(),
            &no_symbols(),
        )
        .unwrap();
        assert_eq!(grids.candidates[[0, 0]], true);
        // Zero-width word: no rows owned.
        assert!(grids.words.iter().all(|&w| w == 0));
    }
}
