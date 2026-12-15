//! Shared character ranges and word boundaries for converters.
//!
//! Port of g2pflow's `converters/text.py`. All offsets are char indices
//! (Python string index semantics), not byte offsets.

pub const SMALL_KANA: &str = "ゃゅょャュョぁぃぅぇぉァィゥェォ";

pub fn is_kana(c: char) -> bool {
    let cp = c as u32;
    (0x3040..=0x309F).contains(&cp) || (0x30A0..=0x30FF).contains(&cp)
}

pub fn is_cjk(c: char) -> bool {
    let cp = c as u32;
    (0x2E80..=0x2EFF).contains(&cp)
        || (0x2F00..=0x2FDF).contains(&cp)
        || (0x3000..=0x303F).contains(&cp)
        || is_kana(c)
        || (0x31F0..=0x31FF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x4E00..=0x9FFF).contains(&cp)
        || (0xAC00..=0xD7AF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0xFF00..=0xFFEF).contains(&cp)
}

/// Split on whitespace and CJK characters, retaining kana digraphs.
///
/// Yields `(begin, end)` char-index spans.
pub fn word_spans(chars: &[char]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i].is_whitespace() {
            i += 1;
            continue;
        }
        let begin = i;
        if is_kana(chars[i]) && i + 1 < chars.len() && SMALL_KANA.contains(chars[i + 1]) {
            i += 2;
        } else if is_cjk(chars[i]) {
            i += 1;
        } else {
            i += 1;
            while i < chars.len() && !chars[i].is_whitespace() && !is_cjk(chars[i]) {
                i += 1;
            }
        }
        spans.push((begin, i));
    }
    spans
}

pub fn split_words(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    word_spans(&chars)
        .iter()
        .map(|&(b, e)| chars[b..e].iter().collect())
        .collect()
}

/// Find the first contiguous run of accepted characters (char indices).
pub fn find_run(chars: &[char], accepts: impl Fn(char) -> bool) -> Option<(usize, usize)> {
    for (begin, &c) in chars.iter().enumerate() {
        if accepts(c) {
            let mut end = begin + 1;
            while end < chars.len() && accepts(chars[end]) {
                end += 1;
            }
            return Some((begin, end));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_cjk_per_char() {
        assert_eq!(split_words("你好"), vec!["你", "好"]);
    }

    #[test]
    fn latin_words_stay_whole() {
        assert_eq!(split_words("hello world"), vec!["hello", "world"]);
    }

    #[test]
    fn mixed_text() {
        assert_eq!(split_words("你hello好"), vec!["你", "hello", "好"]);
    }

    #[test]
    fn kana_digraphs() {
        // Small kana attaches to the preceding kana.
        assert_eq!(split_words("きゃ"), vec!["きゃ"]);
    }
}
