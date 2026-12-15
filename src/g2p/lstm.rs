//! LSTM G2P converter using ONNX encoder-decoder models.
//!
//! Port of g2pflow's `converters/lstm.py` beam search.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result};
use ndarray::{Array2, Array3};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

use crate::g2p_types::{G2PConversionError, G2PGroup, G2PReading, G2PWord};

use super::converter::{Converter, ConverterLanguage};
use super::text::word_spans;

struct Beam {
    tokens: Vec<i64>,
    score: f64,
    hidden: Array3<f32>,
    cell: Array3<f32>,
    finished: bool,
}

impl Beam {
    fn normalized_score(&self) -> f64 {
        self.score / (self.tokens.len() - 1).max(1) as f64
    }
}

fn extract_tensor3(value: &ort::value::DynValue) -> Result<Array3<f32>> {
    let (shape, data) = value.try_extract_tensor::<f32>()?;
    let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
    let array = match dims.len() {
        3 => Array3::from_shape_vec((dims[0], dims[1], dims[2]), data.to_vec())?,
        2 => Array2::from_shape_vec((dims[0], dims[1]), data.to_vec())?.insert_axis(ndarray::Axis(0)),
        1 => Array3::from_shape_vec((dims[0], 1, 1), data.to_vec())?,
        _ => anyhow::bail!("unexpected rank {} in LSTM tensor", dims.len()),
    };
    Ok(array)
}

/// Run one decoder step; lock, run, extract inside the lock scope.
fn decoder_step(
    session: &Mutex<Session>,
    input_token: i64,
    hidden: &Array3<f32>,
    cell: &Array3<f32>,
    encoder_outputs: &Array3<f32>,
) -> Result<(Vec<f32>, Array3<f32>, Array3<f32>)> {
    let mut guard = session.lock().unwrap();
    let dec_input = Array2::from_shape_vec((1, 1), vec![input_token])?;
    let outputs = guard.run(ort::inputs![
        Tensor::from_array(dec_input)?,
        Tensor::from_array(hidden.clone())?,
        Tensor::from_array(cell.clone())?,
        Tensor::from_array(encoder_outputs.clone())?,
    ])?;
    let (lshape, ldata) = outputs[0].try_extract_tensor::<f32>()?;
    let vocab_size = *lshape.last().unwrap() as usize;
    // Take the last position's logits row.
    let row: Vec<f32> = ldata[ldata.len() - vocab_size..].to_vec();
    let hidden = extract_tensor3(&outputs[1])?;
    let cell = extract_tensor3(&outputs[2])?;
    Ok((row, hidden, cell))
}

/// Dictionary-backed G2P with an LSTM ONNX fallback for OOV words.
pub struct LstmConverter {
    dict: HashMap<String, Vec<Vec<String>>>,
    char_vocab: HashMap<String, i64>,
    idx_to_phoneme: HashMap<i64, String>,
    unk_idx: i64,
    pad_idx: i64,
    bos_idx: i64,
    eos_idx: i64,
    char_unk_idx: i64,
    beam_size: usize,
    max_len: usize,
    encoder: Mutex<Session>,
    decoder: Mutex<Session>,
    language: ConverterLanguage,
}

impl LstmConverter {
    pub fn load(
        dict: HashMap<String, Vec<Vec<String>>>,
        model_dir: &Path,
        beam_size: usize,
        language_tags: Option<Vec<String>>,
        environment: &Environment,
    ) -> Result<Self> {
        let char_vocab: HashMap<String, i64> =
            serde_json::from_str(&std::fs::read_to_string(model_dir.join("char.json"))?)?;
        let phoneme_vocab: HashMap<String, i64> =
            serde_json::from_str(&std::fs::read_to_string(model_dir.join("phonemes.json"))?)?;
        let idx_to_phoneme: HashMap<i64, String> =
            phoneme_vocab.iter().map(|(k, v)| (*v, k.clone())).collect();
        let encoder = Session::builder(environment)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(model_dir.join("encoder.onnx"))
            .context("loading encoder.onnx")?;
        let decoder = Session::builder(environment)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(model_dir.join("decoder.onnx"))
            .context("loading decoder.onnx")?;
        Ok(Self {
            dict,
            char_unk_idx: char_vocab.get("<unk>").copied().unwrap_or(0),
            char_vocab,
            unk_idx: phoneme_vocab["<unk>"],
            pad_idx: phoneme_vocab["<pad>"],
            bos_idx: phoneme_vocab["<bos>"],
            eos_idx: phoneme_vocab["<eos>"],
            idx_to_phoneme,
            beam_size,
            max_len: 48,
            encoder: Mutex::new(encoder),
            decoder: Mutex::new(decoder),
            language: language_tags
                .map(ConverterLanguage::Tags)
                .unwrap_or(ConverterLanguage::Unspecified),
        })
    }

    fn predict(&self, word: &str) -> Result<Vec<Vec<String>>> {
        let word = word.to_lowercase();
        let word = word.trim();
        let mut indices: Vec<i64> = vec![self.bos_idx];
        indices.extend(
            word.chars()
                .map(|c| self.char_vocab.get(&c.to_string()).copied().unwrap_or(self.char_unk_idx)),
        );
        indices.push(self.eos_idx);
        let seq_len = indices.len();

        // Encoder forward: extract owned data inside the lock scope.
        let (encoder_outputs, hidden0, cell0) = {
            let mut guard = self.encoder.lock().unwrap();
            let src = Array2::from_shape_vec((1, seq_len), indices)?;
            let outputs = guard.run(ort::inputs![Tensor::from_array(src)?])?;
            let enc = extract_tensor3(&outputs[0])?;
            let hidden = extract_tensor3(&outputs[1])?;
            let cell = extract_tensor3(&outputs[2])?;
            (enc, hidden, cell)
        };

        let mut beams = vec![Beam {
            tokens: vec![self.bos_idx],
            score: 0.0,
            hidden: hidden0,
            cell: cell0,
            finished: false,
        }];

        for _step in 0..self.max_len {
            if beams.iter().all(|b| b.finished) {
                break;
            }
            let mut candidates: Vec<Beam> = Vec::new();
            for beam in beams.drain(..) {
                if beam.finished {
                    candidates.push(beam);
                    continue;
                }
                let (logit_row, hidden, cell) = decoder_step(
                    &self.decoder,
                    *beam.tokens.last().unwrap(),
                    &beam.hidden,
                    &beam.cell,
                    &encoder_outputs,
                )?;
                // Numerically stable log softmax in f64, matching numpy.
                let max = logit_row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                let sumexp: f64 = logit_row.iter().map(|&v| (v as f64 - max).exp()).sum();
                let log_probs: Vec<f64> =
                    logit_row.iter().map(|&v| v as f64 - max - sumexp.ln()).collect();

                // Top beam_size tokens, stable ascending-index tie order.
                let mut order: Vec<usize> = (0..log_probs.len()).collect();
                order.sort_by(|&a, &b| {
                    log_probs[b].partial_cmp(&log_probs[a]).unwrap().then(a.cmp(&b))
                });
                for &pred in order.iter().take(self.beam_size) {
                    let mut tokens = beam.tokens.clone();
                    tokens.push(pred as i64);
                    candidates.push(Beam {
                        finished: pred as i64 == self.eos_idx,
                        score: beam.score + log_probs[pred],
                        tokens,
                        hidden: hidden.clone(),
                        cell: cell.clone(),
                    });
                }
            }
            candidates.sort_by(|a, b| {
                b.normalized_score().partial_cmp(&a.normalized_score()).unwrap()
            });
            candidates.truncate(self.beam_size);
            beams = candidates;
        }

        // Decode, dedupe preserving rank order.
        let mut seen: Vec<Vec<String>> = Vec::new();
        for beam in &beams {
            let phones: Vec<String> = beam.tokens[1..]
                .iter()
                .filter(|&&t| {
                    t != self.unk_idx && t != self.pad_idx && t != self.bos_idx && t != self.eos_idx
                })
                .filter_map(|t| self.idx_to_phoneme.get(t).cloned())
                .collect();
            if !seen.contains(&phones) {
                seen.push(phones);
            }
        }
        Ok(seen)
    }

    fn infer_oov(&self, token: &str) -> Vec<Vec<String>> {
        self.predict(token).unwrap_or_default()
    }
}

impl Converter for LstmConverter {
    fn language(&self) -> &ConverterLanguage {
        &self.language
    }

    fn find(&self, chars: &[char]) -> Option<(usize, usize)> {
        for (begin, end) in word_spans(chars) {
            let word: String = chars[begin..end].iter().collect::<String>().to_lowercase();
            if self.dict.contains_key(&word)
                || word.chars().all(|c| self.char_vocab.contains_key(&c.to_string()))
            {
                return Some((begin, end));
            }
        }
        None
    }

    fn convert_run(&self, text: &str) -> Result<Vec<G2PWord>, G2PConversionError> {
        let mut result = Vec::new();
        for token in super::text::split_words(text) {
            result.push(self.convert_word(&token)?.ok_or_else(|| G2PConversionError {
                unconverted: vec![token.clone()],
                reason: Some("silent result".into()),
            })?);
        }
        Ok(result)
    }

    fn accepts_word(&self, text: &str) -> bool {
        self.dict.contains_key(&text.to_lowercase())
            || (!text.is_empty() && {
                let chars: Vec<char> = text.chars().collect();
                self.find(&chars) == Some((0, chars.len()))
            })
    }

    fn convert_word(&self, text: &str) -> Result<Option<G2PWord>, G2PConversionError> {
        let pronunciations = self
            .dict
            .get(&text.to_lowercase())
            .cloned()
            .unwrap_or_else(|| self.infer_oov(text));
        let paths: Vec<Vec<G2PGroup>> = pronunciations
            .into_iter()
            .map(|p| {
                if p.is_empty() {
                    Vec::new()
                } else {
                    vec![G2PGroup { script: text.to_string(), phonemes: p }]
                }
            })
            .collect();
        Ok(Some(G2PWord::new(text, vec![G2PReading { paths }])))
    }
}
