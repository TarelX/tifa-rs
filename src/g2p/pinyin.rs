//! Sliding-window phrase disambiguation adapted from cpp-pinyin, ported from
//! g2pflow's `converters/cpp_pinyin/`. Only the STYLE_NORMAL output used by
//! TIFA is implemented: tone information is stripped, `ü` becomes `v`.

use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Pack 2-4 char values into a 64-bit phrase key.
fn encode_phrase_key(chars: &[char]) -> u64 {
    let mut key = 0u64;
    for &ch in chars {
        key = (key << 16) | (ch as u64);
    }
    key
}

/// Strip tone information from one syllable (STYLE_NORMAL semantics).
///
/// Handles tone-marked input (Mandarin) by mapping marked vowels to their
/// base, and TONE3 input by dropping the trailing digit.
pub fn strip_tone(pinyin: &str) -> String {
    if pinyin.chars().last().is_some_and(|c| c.is_ascii_digit()) {
        // TONE3 input: drop the trailing digit.
        return pinyin[..pinyin.len() - 1].replace('ü', "v");
    }
    let mut result = String::with_capacity(pinyin.len());
    for ch in pinyin.chars() {
        result.push(tone_base(ch).unwrap_or(ch));
    }
    result.replace('ü', "v")
}

/// Base character for a tone-marked vowel/sonorant, or None when unmarked.
fn tone_base(ch: char) -> Option<char> {
    Some(match ch as u32 {
        0x0101 | 0x00E1 | 0x01CE | 0x00E0 => 'a',
        0x0113 | 0x00E9 | 0x011B | 0x00E8 => 'e',
        0x012B | 0x00ED | 0x01D0 | 0x00EC => 'i',
        0x014D | 0x00F3 | 0x01D2 | 0x00F2 => 'o',
        0x016B | 0x00FA | 0x01D4 | 0x00F9 => 'u',
        0x01D6 | 0x01D8 | 0x01DA | 0x01DC => 'v',
        0x00FC => 'v',
        0x0144 | 0x0148 | 0x01F9 => 'n',
        0x1E3F => 'm',
        _ => return None,
    })
}

/// cpp-pinyin phrase-disambiguation engine.
pub struct PinyinEngine {
    /// char -> [[pron1], [pron2], ...]
    words: HashMap<String, Vec<Vec<String>>>,
    /// phrase key -> [[pron per char], ...]
    phrases: HashMap<u64, Vec<Vec<String>>>,
    /// polyphonic characters
    polyphonic: HashSet<String>,
    /// traditional -> simplified
    trans: HashMap<String, String>,
}

impl PinyinEngine {
    pub fn load(dict_dir: &Path) -> std::io::Result<Self> {
        let words = load_word_dict(&dict_dir.join("word.txt"))?;
        let mut phrases = load_phrase_dict(&dict_dir.join("phrases_dict.txt"))?;
        let user = load_user_dict(&dict_dir.join("user_dict.txt"))?;
        for (key, values) in user {
            phrases.entry(key).or_default().extend(values);
        }
        let polyphonic = load_phrase_map(&dict_dir.join("phrases_map.txt"))?;
        let trans = load_trans_dict(&dict_dir.join("trans_word.txt"))?;
        Ok(Self { words, phrases, polyphonic, trans })
    }

    pub fn simplify_chars(&self, chars: &[String]) -> Vec<String> {
        chars
            .iter()
            .map(|ch| self.trans.get(ch).cloned().unwrap_or_else(|| ch.clone()))
            .collect()
    }

    /// Dictionary readings of one character in insertion order (tones stripped).
    pub fn readings(&self, ch: &str) -> Vec<String> {
        let simplified = self.trans.get(ch).map(|s| s.as_str()).unwrap_or(ch);
        match self.words.get(simplified) {
            None => vec![ch.to_string()],
            Some(candidates) => candidates
                .iter()
                .map(|c| strip_tone(&c[0]))
                .collect(),
        }
    }

    /// Resolve readings from phrase context, falling back to defaults.
    ///
    /// Exact port of `PinyinEngine.query_raw` for STYLE_NORMAL. Returns one
    /// single-element list per input character.
    pub fn query_raw(&self, chars: &[String]) -> Vec<Vec<String>> {
        let mut result: Vec<Vec<String>> = Vec::new();
        let mut cursor = 0usize;

        while cursor < chars.len() {
            let ch = &chars[cursor];
            let Some(candidates) = self.words.get(ch) else {
                result.push(vec![ch.clone()]);
                cursor += 1;
                continue;
            };
            if !self.polyphonic.contains(ch) {
                result.push(vec![strip_tone(&candidates[0][0])]);
                cursor += 1;
                continue;
            }

            // ---- Polyphonic: sliding-window phrase matching ----
            let mut found = false;
            let emit = |key_chars: &[char], result_idx: isize, advance: usize, pop_last: bool, result: &mut Vec<Vec<String>>, cursor: &mut usize, found: &mut bool| {
                let key = encode_phrase_key(key_chars);
                let Some(entries) = self.phrases.get(&key) else { return };
                let phrase_prons: Vec<String> =
                    entries[0].iter().map(|p| strip_tone(p)).collect();
                if pop_last && !result.is_empty() {
                    result.pop();
                }
                for (i, p) in phrase_prons.iter().enumerate() {
                    let idx = result_idx + i as isize;
                    if idx >= 0 && (idx as usize) < result.len() {
                        result[idx as usize] = vec![p.clone()];
                    } else {
                        result.push(vec![p.clone()]);
                    }
                }
                *cursor += advance;
                *found = true;
            };

            let mut length = 4usize;
            while length >= 2 && !found {
                // Direction 1: forward — chars[cursor..cursor+length)
                if cursor + length <= chars.len() {
                    let key_chars: Vec<char> =
                        chars[cursor..cursor + length].join("").chars().collect();
                    let idx = result.len() as isize;
                    emit(&key_chars, idx, length, false, &mut result, &mut cursor, &mut found);
                }
                // Direction 2: 1-backward — chars[cursor-1..cursor-1+length)
                if !found && cursor >= 1 {
                    let start = cursor - 1;
                    let end = (start + length).min(chars.len());
                    let key_chars: Vec<char> =
                        chars[start..end].join("").chars().collect();
                    let idx = result.len() as isize - 1;
                    emit(&key_chars, idx, length - 1, true, &mut result, &mut cursor, &mut found);
                }
                // Direction 3: 1-forward — chars[cursor+1-length..cursor+1)
                if !found && cursor + 1 >= length && cursor + 1 <= chars.len() {
                    let start = cursor + 1 - length;
                    let key_chars: Vec<char> =
                        chars[start..cursor + 1].join("").chars().collect();
                    let idx = start as isize;
                    emit(&key_chars, idx, 1, false, &mut result, &mut cursor, &mut found);
                }
                // Direction 4: 2-forward — chars[cursor+2-length..cursor+2)
                if !found && cursor + 2 >= length && cursor + 2 <= chars.len() {
                    let start = cursor + 2 - length;
                    let end = (cursor + 2).min(chars.len());
                    let key_chars: Vec<char> =
                        chars[start..end].join("").chars().collect();
                    let idx = start as isize;
                    emit(&key_chars, idx, 2, false, &mut result, &mut cursor, &mut found);
                }
                length -= 1;
            }

            if !found {
                result.push(vec![strip_tone(&candidates[0][0])]);
                cursor += 1;
            }
        }
        result
    }
}

// ---------------------------------------------------------------------------
// Dictionary loaders (colon-separated cpp-pinyin format)
// ---------------------------------------------------------------------------

fn load_word_dict(path: &Path) -> std::io::Result<HashMap<String, Vec<Vec<String>>>> {
    let text = std::fs::read_to_string(path)?;
    let mut result = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((char_, pron_str)) = line.split_once(':') else { continue };
        if char_.is_empty() || pron_str.is_empty() {
            continue;
        }
        let prons: Vec<Vec<String>> = pron_str
            .split(',')
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .map(|p| vec![p.to_string()])
            .collect();
        result.insert(char_.to_string(), prons);
    }
    Ok(result)
}

fn load_phrase_dict(path: &Path) -> std::io::Result<HashMap<u64, Vec<Vec<String>>>> {
    let text = std::fs::read_to_string(path)?;
    let mut result = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((phrase, pron_str)) = line.split_once(':') else { continue };
        if phrase.is_empty() || phrase.chars().count() < 2 || pron_str.is_empty() {
            continue;
        }
        let prons: Vec<String> = pron_str
            .split(',')
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .map(|p| p.to_string())
            .collect();
        if prons.len() != phrase.chars().count() {
            continue;
        }
        let key = encode_phrase_key(&phrase.chars().collect::<Vec<_>>());
        result.entry(key).or_insert_with(Vec::new).push(prons);
    }
    Ok(result)
}

fn load_user_dict(path: &Path) -> std::io::Result<HashMap<u64, Vec<Vec<String>>>> {
    let mut result = HashMap::new();
    if !path.exists() {
        return Ok(result);
    }
    let text = std::fs::read_to_string(path)?;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((phrase, pron_str)) = line.split_once(':') else { continue };
        if phrase.is_empty() || phrase.chars().count() < 2 || pron_str.is_empty() {
            continue;
        }
        let prons: Vec<String> = pron_str.split_whitespace().map(|p| p.to_string()).collect();
        if prons.len() != phrase.chars().count() {
            continue;
        }
        let key = encode_phrase_key(&phrase.chars().collect::<Vec<_>>());
        result.entry(key).or_insert_with(Vec::new).push(prons);
    }
    Ok(result)
}

fn load_phrase_map(path: &Path) -> std::io::Result<HashSet<String>> {
    let text = std::fs::read_to_string(path)?;
    let mut result = HashSet::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some((char_, _)) = line.split_once(':') {
            if !char_.is_empty() {
                result.insert(char_.to_string());
            }
        }
    }
    Ok(result)
}

fn load_trans_dict(path: &Path) -> std::io::Result<HashMap<String, String>> {
    let text = std::fs::read_to_string(path)?;
    let mut result = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some((trad, simp)) = line.split_once(':') {
            if !trad.is_empty() && !simp.is_empty() {
                result.insert(trad.to_string(), simp.to_string());
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tone_stripping() {
        assert_eq!(strip_tone("zhong1"), "zhong");
        assert_eq!(strip_tone("nǐ"), "ni");
        assert_eq!(strip_tone("lǜ"), "lv");
        assert_eq!(strip_tone("neoi5"), "neoi");
    }

    #[test]
    fn phrase_key_packing() {
        assert_eq!(encode_phrase_key(&['中', '国']), (0x4E2Du64 << 16) | 0x56FD);
    }
}
