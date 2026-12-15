//! Mandarin pinyin converter, port of g2pflow's chinese.py +
//! PronunciationScriptConverter machinery.

use std::collections::HashMap;
use std::path::Path;

use crate::g2p_types::{G2PConversionError, G2PWord};

use super::converter::{compose_word, words_from_scripts, Converter, ConverterLanguage};
use super::dictionary::script_dict_to_paths;
use super::pinyin::PinyinEngine;
use super::text::{find_run, split_words};

fn is_hanzi(c: char) -> bool {
    (0x4E00..=0x9FA5).contains(&(c as u32))
}

/// Mandarin Chinese pinyin converter backed by the cpp-pinyin engine and a
/// script-to-phoneme dictionary.
pub struct ChinesePinyinConverter {
    script_dict: HashMap<String, Vec<Vec<String>>>,
    engine: PinyinEngine,
    language: ConverterLanguage,
}

impl ChinesePinyinConverter {
    pub fn new(
        script_dict: HashMap<String, Vec<Vec<String>>>,
        cpp_pinyin_dict_dir: &Path,
    ) -> std::io::Result<Self> {
        Ok(Self {
            script_dict,
            engine: PinyinEngine::load(cpp_pinyin_dict_dir)?,
            language: ConverterLanguage::Tags(vec!["zh".into(), "zho".into(), "cmn".into()]),
        })
    }

    /// Render text tokens into pronunciation-script tokens.
    ///
    /// Exact port of `_ChineseScriptConverter.text_to_scripts` with
    /// STYLE_NORMAL.
    pub fn text_to_scripts(&self, words: &[String]) -> Vec<Vec<String>> {
        let simplified = self.engine.simplify_chars(words);
        let best = self.engine.query_raw(&simplified);
        let mut result: Vec<Vec<String>> = Vec::new();
        for (ch, best_list) in simplified.iter().zip(best.iter()) {
            let primary = best_list[0].clone();
            let mut scripts = vec![primary.clone()];
            for reading in self.engine.readings(ch) {
                if reading != primary {
                    scripts.push(reading);
                }
            }
            let supported: Vec<String> = scripts
                .iter()
                .filter(|s| self.script_dict.contains_key(*s))
                .cloned()
                .collect();
            // Preserve the lookup error when none of the readings is supported.
            result.push(if supported.is_empty() { scripts } else { supported });
        }
        result
    }
}

impl Converter for ChinesePinyinConverter {
    fn language(&self) -> &ConverterLanguage {
        &self.language
    }

    fn find(&self, chars: &[char]) -> Option<(usize, usize)> {
        find_run(chars, is_hanzi)
    }

    fn convert_run(&self, text: &str) -> Result<Vec<G2PWord>, G2PConversionError> {
        let tokens = split_words(text);
        let scripts = self.text_to_scripts(&tokens);
        words_from_scripts(&tokens, &scripts, |script| {
            script_dict_to_paths(&self.script_dict, script).map_err(|detail| G2PConversionError {
                unconverted: vec![script.to_string()],
                reason: Some(detail),
            })
        })
    }

    fn convert_word(&self, text: &str) -> Result<Option<G2PWord>, G2PConversionError> {
        let words = self.convert(text)?;
        Ok(compose_word(text, &words, None))
    }
}
