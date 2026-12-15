//! Converter interface and shared machinery, port of g2pflow's
//! `converters/base.py` and `converters/paradigm.py`.

use crate::g2p_types::{normalize_word, G2PConversionError, G2PGroup, G2PPath, G2PReading, G2PWord};

/// Language registration of a converter.
#[derive(Debug, Clone, PartialEq)]
pub enum ConverterLanguage {
    /// Matches only when no language filter applies or explicit use.
    Any,
    /// Specific ISO tags (e.g. "zh,zho,cmn").
    Tags(Vec<String>),
    /// No language constraint information (e.g. lstm/dictionary configs).
    Unspecified,
}

/// A G2P converter. Offsets in `find` are char indices into the input.
pub trait Converter {
    /// Registered language tags.
    fn language(&self) -> &ConverterLanguage;

    /// Earliest accepted non-empty slice, or None. No pronunciation inference.
    fn find(&self, chars: &[char]) -> Option<(usize, usize)>;

    /// Backend conversion of one claimed run.
    fn convert_run(&self, text: &str) -> Result<Vec<G2PWord>, G2PConversionError>;

    /// Convert and normalize a run, retaining only complete non-empty paths.
    fn convert(&self, text: &str) -> Result<Vec<G2PWord>, G2PConversionError> {
        let words = self.convert_run(text)?;
        let mut result = Vec::new();
        for word in &words {
            if let Some(normalized) = normalize_word(word)? {
                result.push(normalized);
            }
        }
        Ok(result)
    }

    /// Whether this converter can claim an entire pre-segmented word.
    fn accepts_word(&self, text: &str) -> bool {
        if text.is_empty() {
            return false;
        }
        let chars: Vec<char> = text.chars().collect();
        self.find(&chars) == Some((0, chars.len()))
    }

    /// Convert one fixed unit, omitting silent results.
    fn convert_word(&self, text: &str) -> Result<Option<G2PWord>, G2PConversionError> {
        let words = self.convert(text)?;
        if words.len() > 1 {
            return Err(G2PConversionError {
                unconverted: vec![text.to_string()],
                reason: Some(format!("converter returned {} words", words.len())),
            });
        }
        Ok(words.into_iter().next())
    }
}

/// Compose independent backend units, preserving reading/path nesting.
///
/// Port of g2pflow's `compose_word`.
pub fn compose_word(text: &str, words: &[G2PWord], max_readings: Option<usize>) -> Option<G2PWord> {
    if words.is_empty() {
        return None;
    }
    let mut readings: Vec<G2PReading> = Vec::new();
    // Cartesian product over word readings.
    let mut combinations: Vec<Vec<&G2PReading>> = vec![Vec::new()];
    for word in words {
        let mut next: Vec<Vec<&G2PReading>> = Vec::new();
        for combo in &combinations {
            for reading in &word.readings {
                let mut extended = combo.clone();
                extended.push(reading);
                next.push(extended);
            }
        }
        combinations = next;
        if combinations.is_empty() {
            break;
        }
    }
    if let Some(max) = max_readings {
        combinations.truncate(max);
    }
    for combination in combinations {
        // Cartesian product over the paths of each reading in the combination.
        let mut paths: Vec<G2PPath> = vec![Vec::new()];
        for reading in &combination {
            let mut next: Vec<G2PPath> = Vec::new();
            for path in &paths {
                for extension in &reading.paths {
                    let mut extended = path.clone();
                    for group in extension {
                        extended.push(G2PGroup {
                            script: group.script.clone(),
                            phonemes: group.phonemes.clone(),
                        });
                    }
                    next.push(extended);
                }
            }
            paths = next;
        }
        readings.push(G2PReading { paths });
    }
    Some(G2PWord::new(text, readings))
}

/// Dedupe scripts and paths the way `PronunciationScriptConverter._convert`
/// does, then build per-token words.
pub fn words_from_scripts<F>(
    tokens: &[String],
    scripts_per_token: &[Vec<String>],
    mut script_to_paths: F,
) -> Result<Vec<G2PWord>, G2PConversionError>
where
    F: FnMut(&str) -> Result<Vec<G2PPath>, G2PConversionError>,
{
    if scripts_per_token.len() != tokens.len() {
        return Err(G2PConversionError {
            unconverted: tokens.to_vec(),
            reason: Some("text_to_scripts must preserve word count.".into()),
        });
    }
    let mut result = Vec::new();
    for (token, scripts) in tokens.iter().zip(scripts_per_token) {
        let mut readings: Vec<G2PReading> = Vec::new();
        let mut seen_scripts: Vec<&str> = Vec::new();
        for script in scripts {
            if seen_scripts.contains(&script.as_str()) {
                continue;
            }
            seen_scripts.push(script);
            let mut seen_paths: Vec<Vec<(String, Vec<String>)>> = Vec::new();
            let mut paths: Vec<G2PPath> = Vec::new();
            for path in script_to_paths(script)? {
                let key: Vec<(String, Vec<String>)> = path
                    .iter()
                    .map(|g| (g.script.clone(), g.phonemes.clone()))
                    .collect();
                if seen_paths.contains(&key) {
                    continue;
                }
                seen_paths.push(key);
                paths.push(path);
            }
            readings.push(G2PReading { paths });
        }
        result.push(G2PWord::new(token.clone(), readings));
    }
    Ok(result)
}
