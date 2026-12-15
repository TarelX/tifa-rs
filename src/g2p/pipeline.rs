//! Pipeline orchestration: priority-ordered converter claiming.
//!
//! Exact port of g2pflow's `pipeline.py` automatic-text path (PFML is
//! out of scope for the v1 Rust port).

use crate::g2p_types::{G2PConversionError, G2PLanguage, G2PWord};

use super::converter::{Converter, ConverterLanguage};
use super::preprocess;

/// Language resolution, port of g2pflow's `resolve_language`.
fn resolve_language(
    language: &ConverterLanguage,
    languages: Option<&[String]>,
) -> Option<G2PLanguage> {
    match language {
        ConverterLanguage::Any => Some(G2PLanguage::Any),
        ConverterLanguage::Unspecified => None,
        ConverterLanguage::Tags(tags) => {
            let Some(languages) = languages else {
                return tags.first().map(|t| G2PLanguage::Tag(t.clone()));
            };
            if languages.is_empty() {
                return tags.first().map(|t| G2PLanguage::Tag(t.clone()));
            }
            for tag in tags {
                if languages.contains(tag) {
                    return Some(G2PLanguage::Tag(tag.clone()));
                }
            }
            None
        }
    }
}

pub struct G2PPipeline {
    /// Pipeline-level preprocessor IDs, applied in order.
    pub preprocessor_ids: Vec<String>,
    pub converters: Vec<Box<dyn Converter>>,
}

impl G2PPipeline {
    /// Convert literal text as one automatic input fragment.
    pub fn convert(
        &self,
        text: &str,
        languages: Option<&[String]>,
    ) -> Result<Vec<G2PWord>, G2PConversionError> {
        if text.trim().is_empty() {
            return Ok(Vec::new());
        }
        // Converter activation by language filter.
        let active: Vec<&dyn Converter> = self
            .converters
            .iter()
            .filter(|c| {
                let Some(language_set) = languages else { return true };
                if language_set.is_empty() {
                    return true;
                }
                match c.language() {
                    ConverterLanguage::Any | ConverterLanguage::Unspecified => true,
                    ConverterLanguage::Tags(tags) => {
                        tags.iter().any(|tag| language_set.contains(tag))
                    }
                }
            })
            .map(|c| c.as_ref())
            .collect();
        if active.is_empty() {
            return Err(G2PConversionError {
                unconverted: vec![text.to_string()],
                reason: Some("No converter matches the requested languages.".into()),
            });
        }
        self.convert_text(text, &active, languages)
    }

    fn convert_text(
        &self,
        text: &str,
        active: &[&dyn Converter],
        languages: Option<&[String]>,
    ) -> Result<Vec<G2PWord>, G2PConversionError> {
        // Pipeline-level preprocessing.
        let mut fragments = vec![text.to_string()];
        for id in &self.preprocessor_ids {
            let mut next = Vec::new();
            for fragment in &fragments {
                let processed = preprocess::apply_preprocessor(id, std::slice::from_ref(fragment))
                    .unwrap_or_else(|| vec![fragment.clone()]);
                next.extend(processed);
            }
            fragments = next;
        }

        let mut claimed: Vec<(usize, String)> = Vec::new();
        let mut unrecognized: Vec<String> = Vec::new();
        for fragment in &fragments {
            let chars: Vec<char> = fragment.chars().collect();
            // (begin, end, converter index) in char indices
            let mut ranges: Vec<(usize, usize, usize)> = Vec::new();
            // (begin, end, priority) — LIFO stack
            let mut pending: Vec<(usize, usize, usize)> = vec![(0, chars.len(), 0)];
            while let Some((begin, end, priority)) = pending.pop() {
                if begin == end {
                    continue;
                }
                let part: String = chars[begin..end].iter().collect();
                let part_chars: Vec<char> = chars[begin..end].to_vec();
                let mut matched = false;
                for index in priority..active.len() {
                    let Some((left, right)) = active[index].find(&part_chars) else { continue };
                    if left >= right || right > part_chars.len() {
                        return Err(G2PConversionError {
                            unconverted: vec![part.clone()],
                            reason: Some(format!(
                                "converter {index} returned invalid range ({left}, {right})"
                            )),
                        });
                    }
                    ranges.push((begin + left, begin + right, index));
                    // LIFO order routes the left remainder before the right.
                    pending.push((begin + right, end, index));
                    pending.push((begin, begin + left, index + 1));
                    matched = true;
                    break;
                }
                if !matched && !part.trim().is_empty() {
                    unrecognized.push(part);
                }
            }
            ranges.sort();
            claimed.extend(
                ranges
                    .into_iter()
                    .map(|(b, e, index)| (index, chars[b..e].iter().collect::<String>())),
            );
        }

        if !unrecognized.is_empty() {
            return Err(G2PConversionError { unconverted: unrecognized, reason: None });
        }

        let mut result: Vec<G2PWord> = Vec::new();
        for (index, part) in claimed {
            let converter = active[index];
            let language = resolve_language(converter.language(), languages);
            for mut word in converter.convert(&part)? {
                word.language = language.clone();
                result.push(word);
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::g2p::converter::Converter;
    use crate::g2p_types::{G2PGroup, G2PReading};

    /// Trivial test converter: claims ASCII alphabetic runs, one phoneme per
    /// char.
    struct AlphaConverter;
    impl Converter for AlphaConverter {
        fn language(&self) -> &ConverterLanguage {
            static LANG: ConverterLanguage = ConverterLanguage::Any;
            &LANG
        }
        fn find(&self, chars: &[char]) -> Option<(usize, usize)> {
            crate::g2p::text::find_run(chars, |c| c.is_ascii_alphabetic())
        }
        fn convert_run(&self, text: &str) -> Result<Vec<G2PWord>, G2PConversionError> {
            Ok(vec![G2PWord::new(
                text,
                vec![G2PReading {
                    paths: vec![vec![G2PGroup {
                        script: text.to_string(),
                        phonemes: text.chars().map(|c| c.to_string()).collect(),
                    }]],
                }],
            )])
        }
    }

    #[test]
    fn claims_priority_runs() {
        let pipeline = G2PPipeline {
            preprocessor_ids: vec![],
            converters: vec![Box::new(AlphaConverter)],
        };
        // "123" is unrecognized — conversion must fail.
        assert!(pipeline.convert("abc def", None).is_ok());
        assert!(pipeline.convert("abc 123 def", None).is_err());
    }

    #[test]
    fn multiple_runs_preserved() {
        let pipeline = G2PPipeline {
            preprocessor_ids: vec![],
            converters: vec![Box::new(AlphaConverter)],
        };
        let words = pipeline.convert("abc def", None).unwrap();
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "abc");
        assert_eq!(words[1].text, "def");
    }
}
