//! Core G2P data structures, mirroring g2pflow's `converters/base.py`.

/// A contiguous pronunciation group and its pronunciation script.
#[derive(Debug, Clone, PartialEq)]
pub struct G2PGroup {
    pub script: String,
    pub phonemes: Vec<String>,
}

pub type G2PPath = Vec<G2PGroup>;

/// Complete legal phoneme realizations of one reading.
#[derive(Debug, Clone, PartialEq)]
pub struct G2PReading {
    pub paths: Vec<G2PPath>,
}

/// Language tag on a word; `Any` defers resolution to vocabulary encoding.
#[derive(Debug, Clone, PartialEq)]
pub enum G2PLanguage {
    Any,
    Tag(String),
}

/// One output word with complete pronunciation candidates.
#[derive(Debug, Clone, PartialEq)]
pub struct G2PWord {
    pub text: String,
    pub language: Option<G2PLanguage>,
    pub readings: Vec<G2PReading>,
}

impl G2PWord {
    pub fn new(text: impl Into<String>, readings: Vec<G2PReading>) -> Self {
        Self { text: text.into(), language: None, readings }
    }
}

/// Error raised when tokens cannot be converted by any converter.
#[derive(Debug, thiserror::Error)]
#[error("tokens could not be converted: {unconverted:?}{}", reason.as_deref().map(|r| format!(" ({r})")).unwrap_or_default())]
pub struct G2PConversionError {
    pub unconverted: Vec<String>,
    pub reason: Option<String>,
}

/// Remove silent branches and fill labels without changing viable choices.
///
/// Returns `None` when every path is silent. Port of g2pflow's
/// `normalize_word`.
pub fn normalize_word(word: &G2PWord) -> Result<Option<G2PWord>, G2PConversionError> {
    if word.readings.is_empty() {
        return Err(G2PConversionError {
            unconverted: vec![word.text.clone()],
            reason: Some("the result has no readings".into()),
        });
    }
    let mut readings = Vec::new();
    for reading in &word.readings {
        if reading.paths.is_empty() {
            return Err(G2PConversionError {
                unconverted: vec![word.text.clone()],
                reason: Some("a reading has no candidate paths".into()),
            });
        }
        let mut paths = Vec::new();
        for path in &reading.paths {
            let mut groups = Vec::new();
            for group in path {
                if group.phonemes.is_empty() {
                    continue;
                }
                if group.phonemes.iter().any(|p| p.is_empty()) {
                    return Err(G2PConversionError {
                        unconverted: vec![word.text.clone()],
                        reason: Some("phoneme symbols must be non-empty strings".into()),
                    });
                }
                let script = if group.script.is_empty() {
                    group.phonemes.join(" ")
                } else {
                    group.script.clone()
                };
                groups.push(G2PGroup { script, phonemes: group.phonemes.clone() });
            }
            if !groups.is_empty() {
                paths.push(groups);
            }
        }
        if !paths.is_empty() {
            readings.push(G2PReading { paths });
        }
    }
    if readings.is_empty() {
        return Ok(None);
    }
    let text = if word.text.is_empty() {
        readings
            .iter()
            .flat_map(|r| r.paths.iter())
            .map(|path| path.iter().map(|g| g.script.as_str()).collect::<Vec<_>>().join(" "))
            .collect::<Vec<_>>()
            .join(" | ")
    } else {
        word.text.clone()
    };
    Ok(Some(G2PWord { text, language: word.language.clone(), readings }))
}
