//! Text preprocessors, port of g2pflow's `preprocessors/simple.py`.

/// Split tokens on punctuation and discard the punctuation characters.
/// Apostrophes and hyphens are kept (common in phonetic transcriptions).
pub fn filter_punctuation(tokens: &[String]) -> Vec<String> {
    const ASCII_PUNCT: &str = "!\"#$%&()*+,./:;<=>?@[\\]^_`{|}~";
    // string.punctuation minus apostrophe and hyphen, plus CJK punctuation.
    let is_punct = |c: char| {
        ASCII_PUNCT.contains(c) || "，。；：“”‘’（）【】《》…—～、·！？".contains(c)
    };
    let mut result = Vec::new();
    for token in tokens {
        let mut part = String::new();
        for c in token.chars() {
            if is_punct(c) {
                if !part.is_empty() {
                    result.push(std::mem::take(&mut part));
                }
            } else {
                part.push(c);
            }
        }
        if !part.is_empty() {
            result.push(part);
        }
    }
    result
}

/// Strip leading and trailing whitespace, removing empty tokens.
pub fn strip_whitespace(tokens: &[String]) -> Vec<String> {
    tokens
        .iter()
        .filter_map(|t| {
            let s = t.trim();
            if s.is_empty() { None } else { Some(s.to_string()) }
        })
        .collect()
}

/// Lowercase all tokens.
pub fn lowercase(tokens: &[String]) -> Vec<String> {
    tokens.iter().map(|t| t.to_lowercase()).collect()
}

/// Apply a preprocessor by config ID. Returns `None` for unknown IDs.
pub fn apply_preprocessor(id: &str, tokens: &[String]) -> Option<Vec<String>> {
    match id {
        "filter-punctuation" => Some(filter_punctuation(tokens)),
        "strip-whitespace" => Some(strip_whitespace(tokens)),
        "lowercase" => Some(lowercase(tokens)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn punctuation_splits_and_drops() {
        let out = filter_punctuation(&["hello，world!".to_string()]);
        assert_eq!(out, vec!["hello", "world"]);
    }

    #[test]
    fn apostrophe_kept() {
        let out = filter_punctuation(&["it's".to_string()]);
        assert_eq!(out, vec!["it's"]);
    }
}
