//! G2P pipeline construction from the model's config.yaml.
//!
//! Parses the `inference.g2p` section and instantiates the zh/en converter
//! subset. `@` paths resolve relative to the model directory.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::g2p::chinese::ChinesePinyinConverter;
use crate::g2p::converter::{Converter, ConverterLanguage};
use crate::g2p::dictionary::{load_pronunciation_dict, DictionaryConverter, PassthroughConverter};
use crate::g2p::lstm::LstmConverter;
use crate::g2p::G2PPipeline;

#[derive(Debug, serde::Deserialize)]
struct ModelConfig {
    inference: InferenceSection,
}

#[derive(Debug, serde::Deserialize)]
struct InferenceSection {
    g2p: G2pSection,
}

#[derive(Debug, serde::Deserialize)]
struct G2pSection {
    preprocessors: Vec<PreprocEntry>,
    converters: Vec<ConverterEntry>,
}

#[derive(Debug, serde::Deserialize)]
struct PreprocEntry {
    id: String,
}

#[derive(Debug, serde::Deserialize)]
struct ConverterEntry {
    id: String,
    language: Option<serde_yaml::Value>,
    kwargs: Option<serde_yaml::Mapping>,
}

fn kwarg_str(kwargs: &Option<serde_yaml::Mapping>, key: &str) -> Option<String> {
    kwargs.as_ref()?.get(serde_yaml::Value::String(key.into()))?.as_str().map(String::from)
}

fn kwarg_usize(kwargs: &Option<serde_yaml::Mapping>, key: &str) -> Option<usize> {
    kwargs.as_ref()?.get(serde_yaml::Value::String(key.into()))?.as_u64().map(|v| v as usize)
}

fn resolve_at(path: &str, model_dir: &Path) -> PathBuf {
    if let Some(rest) = path.strip_prefix('@') {
        model_dir.join(rest)
    } else {
        PathBuf::from(path)
    }
}

fn language_of(value: &Option<serde_yaml::Value>) -> ConverterLanguage {
    match value {
        None => ConverterLanguage::Any,
        Some(serde_yaml::Value::Null) => ConverterLanguage::Any,
        Some(serde_yaml::Value::String(s)) => ConverterLanguage::Tags(vec![s.clone()]),
        Some(serde_yaml::Value::Sequence(tags)) => ConverterLanguage::Tags(
            tags.iter().filter_map(|t| t.as_str().map(String::from)).collect(),
        ),
        _ => ConverterLanguage::Any,
    }
}

/// Build the zh/en-capable pipeline from a TIFA model directory.
///
/// `cpp_pinyin_dir` should point at the cpp-pinyin mandarin dictionaries
/// (word.txt, phrases_dict.txt, ...); when absent the chinese-pinyin
/// converter is skipped with a warning.
pub fn build_pipeline(
    model_dir: &Path,
    cpp_pinyin_dir: Option<&Path>,
    environment: &ort::environment::Environment,
) -> Result<(G2PPipeline, Vec<String>)> {
    let mut warnings = Vec::new();
    let config_text = std::fs::read_to_string(model_dir.join("config.yaml"))
        .context("reading model config.yaml")?;
    let config: ModelConfig = serde_yaml::from_str(&config_text).context("parsing config.yaml")?;

    let preprocessor_ids: Vec<String> =
        config.inference.g2p.preprocessors.iter().map(|p| p.id.clone()).collect();

    let mut converters: Vec<Box<dyn Converter>> = Vec::new();
    for entry in &config.inference.g2p.converters {
        let kwargs = &entry.kwargs;
        match entry.id.as_str() {
            "chinese-pinyin" => {
                let Some(dict_path) = kwarg_str(kwargs, "dict_path") else { continue };
                let script_dict = load_pronunciation_dict(&resolve_at(&dict_path, model_dir))
                    .context("loading zh script dictionary")?;
                match cpp_pinyin_dir {
                    Some(dir) if dir.is_dir() => {
                        let conv = ChinesePinyinConverter::new(script_dict, dir)
                            .context("loading cpp-pinyin engine")?;
                        converters.push(Box::new(conv));
                    }
                    _ => warnings.push(
                        "chinese-pinyin converter skipped: cpp-pinyin dictionaries not found".into(),
                    ),
                }
            }
            "lstm" => {
                let dict_path = kwarg_str(kwargs, "dict_path").context("lstm dict_path missing")?;
                let model_path =
                    kwarg_str(kwargs, "model_path").context("lstm model_path missing")?;
                let beam = kwarg_usize(kwargs, "beam_size").unwrap_or(16);
                let dict = load_pronunciation_dict(&resolve_at(&dict_path, model_dir))
                    .context("loading en dictionary")?;
                let model_dir_resolved = resolve_at(&model_path, model_dir);
                if model_dir_resolved.is_dir() {
                    let tags = match &entry.language {
                        Some(serde_yaml::Value::String(s)) => Some(vec![s.clone()]),
                        _ => None,
                    };
                    let conv = LstmConverter::load(dict, &model_dir_resolved, beam, tags, environment)
                        .context("loading LSTM G2P")?;
                    converters.push(Box::new(conv));
                } else {
                    warnings.push(format!(
                        "lstm converter skipped: {} not found",
                        model_dir_resolved.display()
                    ));
                }
            }
            "dictionary" => {
                let Some(dict_path) = kwarg_str(kwargs, "dict_path") else { continue };
                let dict = load_pronunciation_dict(&resolve_at(&dict_path, model_dir))
                    .with_context(|| format!("loading dictionary {dict_path}"))?;
                let conv = DictionaryConverter::new(dict).with_language(language_of(&entry.language));
                converters.push(Box::new(conv));
            }
            "passthrough" => {
                converters.push(Box::new(PassthroughConverter));
            }
            other => {
                warnings.push(format!("converter '{other}' not supported in Rust port, skipped"));
            }
        }
    }
    Ok((G2PPipeline { preprocessor_ids, converters }, warnings))
}
