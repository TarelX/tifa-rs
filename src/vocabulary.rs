//! Phoneme vocabulary with language-prefix resolution.
//!
//! Port of TIFA's `lib/vocabulary.py` (runtime parts only; vocabulary
//! construction stays in the Python training pipeline).

use std::collections::HashMap;

pub const MASK_TOKEN: i64 = 1;
pub const SPACE_TOKEN: i64 = 2;
pub const NUM_RESERVED_TOKENS: i64 = 3;

/// Apply the vocabulary's language-prefix rule to one symbol.
pub fn qualify_symbol(
    symbol: &str,
    default_language: Option<&str>,
    global_symbols: &std::collections::HashSet<String>,
) -> String {
    if !global_symbols.contains(symbol)
        && !symbol.contains('/')
        && default_language.is_some()
    {
        return format!("{}/{}", default_language.unwrap(), symbol);
    }
    symbol.to_string()
}

#[derive(Debug, Clone)]
pub struct Vocabulary {
    symbol_to_id: HashMap<String, i64>,
    id_to_symbols: HashMap<i64, Vec<String>>,
}

impl Vocabulary {
    pub fn new(symbol_to_id: HashMap<String, i64>) -> Self {
        let mut id_to_symbols: HashMap<i64, Vec<String>> = HashMap::new();
        for (sym, idx) in &symbol_to_id {
            id_to_symbols.entry(*idx).or_default().push(sym.clone());
        }
        Self { symbol_to_id, id_to_symbols }
    }

    /// Build preserving document order (serde_json `preserve_order`), matching
    /// Python's insertion-ordered `id_to_symbols` grouping.
    pub fn new_ordered<I: IntoIterator<Item = (String, i64)>>(entries: I) -> Self {
        let mut symbol_to_id = HashMap::new();
        let mut id_to_symbols: HashMap<i64, Vec<String>> = HashMap::new();
        for (sym, idx) in entries {
            symbol_to_id.insert(sym.clone(), idx);
            id_to_symbols.entry(idx).or_default().push(sym);
        }
        Self { symbol_to_id, id_to_symbols }
    }

    pub fn vocab_size(&self) -> i64 {
        self.symbol_to_id
            .values()
            .copied()
            .max()
            .unwrap_or(NUM_RESERVED_TOKENS)
            .max(NUM_RESERVED_TOKENS)
            + 1
    }

    pub fn contains(&self, symbol: &str) -> bool {
        self.symbol_to_id.contains_key(symbol)
    }

    /// Return the token ID and exact symbol, trying language prefixes in order.
    pub fn resolve(&self, symbol: &str, languages: &[String]) -> Option<(i64, String)> {
        if let Some(&id) = self.symbol_to_id.get(symbol) {
            return Some((id, symbol.to_string()));
        }
        if symbol.contains('/') {
            return None;
        }
        for language in languages {
            let prefixed = format!("{language}/{symbol}");
            if let Some(&id) = self.symbol_to_id.get(&prefixed) {
                return Some((id, prefixed));
            }
        }
        None
    }

    pub fn encode(&self, symbol: &str, language: Option<&str>) -> Option<i64> {
        let langs: Vec<String> = language.map(|l| vec![l.to_string()]).unwrap_or_default();
        self.resolve(symbol, &langs).map(|(id, _)| id)
    }

    /// Symbols mapped to `token`; multiple when the ID is a merged group.
    pub fn decode(&self, token: i64) -> Option<&[String]> {
        self.id_to_symbols.get(&token).map(|v| v.as_slice())
    }

    pub fn from_json_str(text: &str) -> serde_json::Result<Self> {
        let parsed: serde_json::Value = serde_json::from_str(text)?;
        let symbols = parsed["symbols"]
            .as_object()
            .expect("vocabulary.json must contain a 'symbols' object");
        let entries: Vec<(String, i64)> = symbols
            .iter()
            .map(|(k, v)| (k.clone(), v.as_i64().expect("symbol IDs must be integers")))
            .collect();
        Ok(Self::new_ordered(entries))
    }

    pub fn from_file(path: &std::path::Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Ok(Self::from_json_str(&text)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab() -> Vocabulary {
        Vocabulary::new(HashMap::from([
            ("en/aa".to_string(), 3),
            ("en/bb".to_string(), 4),
            ("aa".to_string(), 5),
        ]))
    }

    #[test]
    fn resolve_bare_first() {
        let v = vocab();
        // Bare symbol wins over any prefixed form.
        assert_eq!(v.resolve("aa", &["en".to_string()]), Some((5, "aa".to_string())));
    }

    #[test]
    fn resolve_prefixed() {
        let v = vocab();
        assert_eq!(v.resolve("bb", &["en".to_string()]), Some((4, "en/bb".to_string())));
        // Already-prefixed symbols never get re-prefixed.
        assert_eq!(v.resolve("en/bb", &["en".to_string()]), Some((4, "en/bb".to_string())));
        assert_eq!(v.resolve("zz", &["en".to_string()]), None);
    }

    #[test]
    fn vocab_size_includes_reserved() {
        assert_eq!(vocab().vocab_size(), 6);
    }
}
