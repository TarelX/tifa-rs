//! Pronunciation dictionary loading and the plain dictionary converter.
//!
//! Port of g2pflow's `converters/dictionary.py`.

use std::collections::HashMap;
use std::path::Path;

use crate::g2p_types::{G2PGroup, G2PPath, G2PReading, G2PWord};

/// Load a tab-separated pronunciation dictionary.
///
/// Format: `<key>\t<ph1> <ph2> ...`; duplicate keys accumulate pronunciations.
pub fn load_pronunciation_dict(path: &Path) -> std::io::Result<HashMap<String, Vec<Vec<String>>>> {
    let text = std::fs::read_to_string(path)?;
    Ok(parse_pronunciation_dict(&text))
}

pub fn parse_pronunciation_dict(text: &str) -> HashMap<String, Vec<Vec<String>>> {
    let mut result: HashMap<String, Vec<Vec<String>>> = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((key, phoneme_str)) = line.split_once('\t') else { continue };
        if phoneme_str.is_empty() {
            continue;
        }
        let phonemes: Vec<String> = phoneme_str.split_whitespace().map(|s| s.to_string()).collect();
        result.entry(key.to_string()).or_default().push(phonemes);
    }
    result
}

/// Strip a trailing `word(N)` / `word (N)` variant suffix (`\s*\(\d+\)$`).
fn strip_variant_suffix(key: &str) -> &str {
    let trimmed = key.trim_end();
    if !trimmed.ends_with(')') {
        return key;
    }
    let Some(open) = trimmed.rfind('(') else { return key };
    let inner = &trimmed[open + 1..trimmed.len() - 1];
    if inner.is_empty() || !inner.chars().all(|c| c.is_ascii_digit()) {
        return key;
    }
    trimmed[..open].trim_end()
}

/// Pronunciation dictionary lookup with variant-suffix normalization.
pub struct DictionaryConverter {
    dict: HashMap<String, Vec<Vec<String>>>,
    language: crate::g2p::converter::ConverterLanguage,
}

impl DictionaryConverter {
    pub fn new(dict: HashMap<String, Vec<Vec<String>>>) -> Self {
        let mut normalized: HashMap<String, Vec<Vec<String>>> = HashMap::new();
        for (key, prons) in dict {
            let base = strip_variant_suffix(&key).to_lowercase();
            normalized.entry(base).or_default().extend(prons);
        }
        Self { dict: normalized, language: crate::g2p::converter::ConverterLanguage::Any }
    }

    pub fn with_language(mut self, language: crate::g2p::converter::ConverterLanguage) -> Self {
        self.language = language;
        self
    }

    pub fn contains(&self, word: &str) -> bool {
        self.dict.contains_key(&word.to_lowercase())
    }

    /// Find the first whitespace/CJK-delimited word present in the dictionary.
    pub fn find(&self, chars: &[char]) -> Option<(usize, usize)> {
        for (begin, end) in super::text::word_spans(chars) {
            let word: String = chars[begin..end].iter().collect();
            if self.contains(&word) {
                return Some((begin, end));
            }
        }
        None
    }

    pub fn convert_word(&self, text: &str) -> Result<G2PWord, String> {
        let Some(pronunciations) = self.dict.get(&text.to_lowercase()) else {
            return Err(format!(
                "DictionaryConverter: token '{text}' not in dictionary. find should have filtered it."
            ));
        };
        let paths: Vec<G2PPath> = pronunciations
            .iter()
            .map(|p| {
                if p.is_empty() {
                    Vec::new()
                } else {
                    vec![G2PGroup { script: text.to_string(), phonemes: p.clone() }]
                }
            })
            .collect();
        Ok(G2PWord::new(text, vec![G2PReading { paths }]))
    }
}

/// Shared helper for script-dictionary converters (chinese/japanese style):
/// map a reading script to complete paths with group script labels.
pub fn script_dict_to_paths(
    dict: &HashMap<String, Vec<Vec<String>>>,
    script: &str,
) -> Result<Vec<G2PPath>, String> {
    let Some(pronunciations) = dict.get(script) else {
        return Err(format!("Script token {script:?} not found in script-to-phoneme dict."));
    };
    Ok(pronunciations
        .iter()
        .map(|p| {
            if p.is_empty() {
                Vec::new()
            } else {
                vec![G2PGroup { script: script.to_string(), phonemes: p.clone() }]
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_suffix_stripped() {
        assert_eq!(strip_variant_suffix("read(2)"), "read");
        assert_eq!(strip_variant_suffix("read (2)"), "read");
        assert_eq!(strip_variant_suffix("read"), "read");
        assert_eq!(strip_variant_suffix("abc(x)"), "abc(x)");
    }

    #[test]
    fn dict_loading() {
        let dict = parse_pronunciation_dict("aa\tsil bb cc\naa\tdd\n");
        assert_eq!(dict["aa"].len(), 2);
        assert_eq!(dict["aa"][0], vec!["sil", "bb", "cc"]);
    }
}

use crate::g2p::converter::{Converter, ConverterLanguage};
use crate::g2p_types::G2PConversionError;

impl Converter for DictionaryConverter {
    fn language(&self) -> &ConverterLanguage {
        &self.language
    }

    fn find(&self, chars: &[char]) -> Option<(usize, usize)> {
        DictionaryConverter::find(self, chars)
    }

    fn convert_run(&self, text: &str) -> Result<Vec<G2PWord>, G2PConversionError> {
        let mut result = Vec::new();
        for token in super::text::split_words(text) {
            match DictionaryConverter::convert_word(self, &token) {
                Ok(word) => result.push(word),
                Err(reason) => {
                    return Err(G2PConversionError { unconverted: vec![token], reason: Some(reason) })
                }
            }
        }
        Ok(result)
    }

    fn accepts_word(&self, text: &str) -> bool {
        self.contains(text)
    }
}

/// Catch-all converter: each token becomes its own phoneme.
pub struct PassthroughConverter;

impl Converter for PassthroughConverter {
    fn language(&self) -> &ConverterLanguage {
        static ANY: ConverterLanguage = ConverterLanguage::Any;
        &ANY
    }

    fn find(&self, chars: &[char]) -> Option<(usize, usize)> {
        super::text::word_spans(chars).first().copied()
    }

    fn convert_run(&self, text: &str) -> Result<Vec<G2PWord>, G2PConversionError> {
        Ok(super::text::split_words(text)
            .into_iter()
            .map(|token| {
                G2PWord::new(
                    &token,
                    vec![G2PReading {
                        paths: vec![vec![G2PGroup { script: token.clone(), phonemes: vec![token.clone()] }]],
                    }],
                )
            })
            .collect())
    }

    fn accepts_word(&self, _text: &str) -> bool {
        true
    }
}
