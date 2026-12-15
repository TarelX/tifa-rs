//! End-to-end inference orchestration following the ONNX.md host contract.
//!
//! v1 processes each sample independently (batch dim 1), which keeps the
//! host logic simple and matches the tool's cold-start/memory goals.

use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result};
use ndarray::{Array1, Array2, Array3, Array4};
use ort::session::Session;
use ort::value::Tensor;

use crate::dp::{normalize_scores, select_sample, ScoringInput};
use crate::encoding::{encode_paths, EncodedGrids, OovHandling};
use crate::g2p::G2PPipeline;
use crate::onnx::OnnxDeployment;
use crate::lyrics::TimedToken;
use crate::textgrid::{assemble_textgrid, write_textgrid, Assembly, SampleResult, SkipHandling};
use crate::viterbi::{decode_flat_single, gap_allowed_from_groups};
use crate::vocabulary::Vocabulary;

#[derive(Clone)]
pub struct InferOptions {
    pub languages: Vec<String>,
    pub default_language: Option<String>,
    pub oov_handling: OovHandling,
    pub skip_handling: SkipHandling,
    pub skip_penalty: f32,
    pub grouped: bool,
    pub fill: String,
    /// Strip this language prefix from phone labels in output.
    pub label_language: Option<String>,
}

pub struct WordScoreRecord {
    pub index: usize,
    pub text: String,
    pub chosen: i64,
    pub alternatives: Vec<(usize, Vec<String>, Vec<String>, f32)>,
}

pub struct SampleOutput {
    pub identifier: String,
    pub textgrid: Option<String>,
    /// Aligned lyric tokens from the `texts` tier (empty marks excluded).
    pub timed_tokens: Vec<TimedToken>,
    /// Total audio duration in seconds, aligned-output basis.
    pub duration: f64,
    pub agreement: f32,
    pub confidence: f32,
    pub determinacy: f32,
    pub monotonicity: f32,
    pub num_frames: usize,
    pub num_tokens: usize,
    pub num_skipped_tokens: usize,
    pub word_scores: Vec<WordScoreRecord>,
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------------------
// Session helpers: lock, run, extract owned data inside the lock scope.
// ---------------------------------------------------------------------------

fn extract_f32(value: &ort::value::DynValue) -> Result<(Vec<usize>, Vec<f32>)> {
    let (shape, data) = value.try_extract_tensor::<f32>()?;
    Ok((shape.iter().map(|&d| d as usize).collect(), data.to_vec()))
}

fn extract_i64(value: &ort::value::DynValue) -> Result<(Vec<usize>, Vec<i64>)> {
    let (shape, data) = value.try_extract_tensor::<i64>()?;
    Ok((shape.iter().map(|&d| d as usize).collect(), data.to_vec()))
}

fn extract_bool(value: &ort::value::DynValue) -> Result<(Vec<usize>, Vec<bool>)> {
    let (shape, data) = value.try_extract_tensor::<bool>()?;
    Ok((shape.iter().map(|&d| d as usize).collect(), data.to_vec()))
}

fn arr3<T: Clone>(shape: &[usize], data: Vec<T>) -> Result<Array3<T>> {
    Ok(Array3::from_shape_vec((shape[0], shape[1], shape[2]), data)?)
}

fn arr2<T: Clone>(shape: &[usize], data: Vec<T>) -> Result<Array2<T>> {
    Ok(Array2::from_shape_vec((shape[0], shape[1]), data)?)
}

fn arr4<T: Clone>(shape: &[usize], data: Vec<T>) -> Result<Array4<T>> {
    Ok(Array4::from_shape_vec((shape[0], shape[1], shape[2], shape[3]), data)?)
}

fn run_spectrogram(
    session: &Mutex<Session>,
    wave: Array2<f32>,
    dur: Array1<f32>,
) -> Result<(Array3<f32>, Array2<bool>)> {
    let mut guard = session.lock().unwrap();
    let outputs = guard.run(ort::inputs![
        Tensor::from_array(wave)?,
        Tensor::from_array(dur)?,
    ])?;
    let (s_shape, s_data) = extract_f32(&outputs[0])?;
    let (m_shape, m_data) = extract_bool(&outputs[1])?;
    Ok((arr3(&s_shape, s_data)?, arr2(&m_shape, m_data)?))
}

fn run_prepare(
    session: &Mutex<Session>,
    paths: Array3<i64>,
    words: Array2<i64>,
    candidates: Array3<bool>,
    grouped: bool,
) -> Result<(Array2<i64>, Array2<i64>, Array2<i64>)> {
    let mut guard = session.lock().unwrap();
    let outputs = guard.run(ort::inputs![
        Tensor::from_array(paths)?,
        Tensor::from_array(words)?,
        Tensor::from_array(candidates)?,
        Tensor::from_array(ndarray::arr0(grouped))?,
    ])?;
    let (t_shape, t_data) = extract_i64(&outputs[0])?;
    let (s_shape, s_data) = extract_i64(&outputs[1])?;
    let (m_shape, m_data) = extract_i64(&outputs[2])?;
    Ok((arr2(&t_shape, t_data)?, arr2(&s_shape, s_data)?, arr2(&m_shape, m_data)?))
}

fn run_model(
    session: &Mutex<Session>,
    spectrogram: Array3<f32>,
    tokens: Array2<i64>,
    mask_t: Array2<bool>,
    mask_n: Array2<bool>,
) -> Result<(Array3<f32>, Array3<f32>)> {
    let mut guard = session.lock().unwrap();
    let outputs = guard.run(ort::inputs![
        Tensor::from_array(spectrogram)?,
        Tensor::from_array(tokens)?,
        Tensor::from_array(mask_t)?,
        Tensor::from_array(mask_n)?,
    ])?;
    let (s_shape, s_data) = extract_f32(&outputs[0])?;
    let (l_shape, l_data) = extract_f32(&outputs[1])?;
    Ok((arr3(&s_shape, s_data)?, arr3(&l_shape, l_data)?))
}

struct ScoreOutput {
    descriptors: Array3<i64>,
    lengths: Array3<i64>,
    costs: Array4<f32>,
    tails: Array3<f32>,
    capacity: Array2<i64>,
}

fn run_score(
    session: &Mutex<Session>,
    logits: Array3<f32>,
    paths: Array3<i64>,
    words: Array2<i64>,
    segments: Array2<i64>,
    mapping: Array2<i64>,
) -> Result<ScoreOutput> {
    let mut guard = session.lock().unwrap();
    let outputs = guard.run(ort::inputs![
        Tensor::from_array(logits)?,
        Tensor::from_array(paths)?,
        Tensor::from_array(words)?,
        Tensor::from_array(segments)?,
        Tensor::from_array(mapping)?,
    ])?;
    let (d_shape, d_data) = extract_i64(&outputs[0])?;
    let (l_shape, l_data) = extract_i64(&outputs[1])?;
    let (c_shape, c_data) = extract_f32(&outputs[2])?;
    let (t_shape, t_data) = extract_f32(&outputs[3])?;
    let (cap_shape, cap_data) = extract_i64(&outputs[4])?;
    Ok(ScoreOutput {
        descriptors: arr3(&d_shape, d_data)?,
        lengths: arr3(&l_shape, l_data)?,
        costs: arr4(&c_shape, c_data)?,
        tails: arr3(&t_shape, t_data)?,
        capacity: arr2(&cap_shape, cap_data)?,
    })
}

fn run_select(
    session: &Mutex<Session>,
    paths: Array3<i64>,
    words: Array2<i64>,
    groups: Array3<i64>,
    choices: Array2<i64>,
) -> Result<(Array2<i64>, Array2<i64>, Array2<i64>, Array2<bool>)> {
    let mut guard = session.lock().unwrap();
    let outputs = guard.run(ort::inputs![
        Tensor::from_array(paths)?,
        Tensor::from_array(words)?,
        Tensor::from_array(groups)?,
        Tensor::from_array(choices)?,
    ])?;
    let (bt_shape, bt_data) = extract_i64(&outputs[0])?;
    let (bw_shape, bw_data) = extract_i64(&outputs[1])?;
    let (bg_shape, bg_data) = extract_i64(&outputs[2])?;
    let (mn_shape, mn_data) = extract_bool(&outputs[3])?;
    Ok((
        arr2(&bt_shape, bt_data)?,
        arr2(&bw_shape, bw_data)?,
        arr2(&bg_shape, bg_data)?,
        arr2(&mn_shape, mn_data)?,
    ))
}

// ---------------------------------------------------------------------------
// Main per-sample inference.
// ---------------------------------------------------------------------------

/// Run the full pipeline for one sample with batch dim 1.
pub fn infer_one(
    deploy: &OnnxDeployment,
    vocabulary: &Vocabulary,
    grids: &EncodedGrids,
    waveform: &[f32],
    options: &InferOptions,
    identifier: &str,
) -> Result<SampleOutput> {
    let mut warnings = Vec::new();
    let duration = waveform.len() as f32 / deploy.config.samplerate as f32;

    // ---- 1. spectrogram.onnx ----
    let wave = Array2::from_shape_vec((1, waveform.len()), waveform.to_vec())?;
    let dur = Array1::from_vec(vec![duration]);
    let (spectrogram, mask_t) = run_spectrogram(&deploy.spectrogram, wave, dur)?;
    let t_frames = mask_t.iter().filter(|&&v| v).count();

    // ---- 2. grids with batch dim ----
    let c = grids.paths.ncols();
    let paths = grids.paths.clone().insert_axis(ndarray::Axis(0)); // [1,P,C]
    let words = grids.words.clone().insert_axis(ndarray::Axis(0)); // [1,P]
    let groups = grids.groups.clone().insert_axis(ndarray::Axis(0));
    let candidates = grids.candidates.clone().insert_axis(ndarray::Axis(0)); // [1,W,C]

    // ---- 3. prepare.onnx ----
    let (template_tokens, segments, mapping) =
        run_prepare(&deploy.prepare, paths.clone(), words.clone(), candidates.clone(), options.grouped)?;

    // ---- 4/5/6. scoring ----
    let n_words = grids.candidates.nrows();
    let mut choices: Vec<i64> = grids
        .candidates
        .rows()
        .into_iter()
        .map(|row| row.iter().position(|&v| v).map(|i| i as i64 + 1).unwrap_or(0))
        .collect();
    let has_mask = segments.iter().any(|&s| s > 0);
    let mut dp_scores: Option<Vec<Vec<f32>>> = None;
    if has_mask {
        let mask_n: Array2<bool> = template_tokens.mapv(|t| t != 0);
        let (_sim, logits) = run_model(
            &deploy.model,
            spectrogram.clone(),
            template_tokens.clone(),
            mask_t.clone(),
            mask_n,
        )?;
        let score = run_score(
            &deploy.score,
            logits,
            paths.clone(),
            words.clone(),
            segments.clone(),
            mapping.clone(),
        )?;

        // Host DP for sample 0.
        let p1 = score.capacity.ncols();
        let desc_vec: Vec<[i64; 2]> = (0..p1)
            .map(|i| [score.descriptors[[0, i, 0]], score.descriptors[[0, i, 1]]])
            .collect();
        let len_vec: Vec<Vec<i64>> =
            (0..p1).map(|i| (0..c).map(|cc| score.lengths[[0, i, cc]]).collect()).collect();
        let cost_vec: Vec<Vec<Vec<f32>>> = (0..p1)
            .map(|i| {
                (0..c)
                    .map(|cc| (0..p1).map(|o| score.costs[[0, i, cc, o]]).collect())
                    .collect()
            })
            .collect();
        let tail_vec: Vec<Vec<f32>> =
            (0..p1).map(|i| (0..p1).map(|o| score.tails[[0, i, o]]).collect()).collect();
        let cap_vec: Vec<i64> = (0..p1).map(|i| score.capacity[[0, i]]).collect();
        let valid: Vec<Vec<bool>> =
            grids.candidates.rows().into_iter().map(|r| r.to_vec()).collect();
        let input = ScoringInput {
            valid: &valid,
            descriptors: &desc_vec,
            lengths: &len_vec,
            costs: &cost_vec,
            tails: &tail_vec,
            capacity: &cap_vec,
        };
        let (picked, mut scores) =
            select_sample(&input).map_err(|e| anyhow::anyhow!("{e}"))?;
        normalize_scores(&mut scores, &cap_vec, deploy.config.vocab_size as usize);
        choices = picked;
        dp_scores = Some(scores);
    }

    // ---- 7. select.onnx ----
    let choices_arr = Array2::from_shape_vec((1, n_words), choices.clone())?;
    let (best_tokens, best_words, best_groups, mask_n2) =
        run_select(&deploy.select, paths.clone(), words.clone(), groups.clone(), choices_arr)?;
    let n_tokens = mask_n2.iter().filter(|&&v| v).count();
    if n_tokens == 0 || t_frames == 0 {
        warnings.push(format!("Skipping '{identifier}': no valid tokens or frames"));
        return Ok(SampleOutput {
            identifier: identifier.into(),
            textgrid: None,
            timed_tokens: Vec::new(),
            duration: 0.0,
            agreement: 0.0,
            confidence: 0.0,
            determinacy: 0.0,
            monotonicity: 0.0,
            num_frames: 0,
            num_tokens: 0,
            num_skipped_tokens: 0,
            word_scores: Vec::new(),
            warnings,
        });
    }

    // ---- 8/9. model.onnx in alignment mode ----
    let (similarities, token_logits) = run_model(
        &deploy.model,
        spectrogram.clone(),
        best_tokens.clone(),
        mask_t.clone(),
        mask_n2.clone(),
    )?;
    let agreement = compute_agreement(&token_logits, &best_tokens, n_tokens);

    // ---- 10. viterbi decode ----
    let mut sim_slice: Vec<f32> = Vec::with_capacity(t_frames * n_tokens);
    for t in 0..t_frames {
        for n in 0..n_tokens {
            sim_slice.push(similarities[[0, t, n]]);
        }
    }
    let groups_vec: Vec<i64> = (0..n_tokens).map(|i| best_groups[[0, i]]).collect();
    let gap_allowed = gap_allowed_from_groups(Some(&groups_vec), n_tokens);
    let spans =
        decode_flat_single(&sim_slice, t_frames, n_tokens, options.skip_penalty, &gap_allowed);

    // ---- 11. assemble textgrid ----
    let timestep = deploy.config.timestep as f32;
    let spans_sec: Vec<(f64, f64)> = spans
        .iter()
        .map(|&(s, e)| ((s as f32 * timestep) as f64, (e as f32 * timestep) as f64))
        .collect();

    let prefix = options.label_language.as_ref().map(|l| format!("{l}/"));
    let mut phonemes: Vec<String> = Vec::new();
    let mut group_scripts: Vec<String> = Vec::new();
    for (w, meta_list) in grids.lexicon.iter().enumerate() {
        let choice = choices.get(w).copied().unwrap_or(0);
        if choice <= 0 {
            continue;
        }
        let Some(meta) = meta_list.get((choice - 1) as usize) else { continue };
        for ph in &meta.phonemes {
            let stripped = match &prefix {
                Some(p) if ph.starts_with(p.as_str()) => ph[p.len()..].to_string(),
                _ => ph.clone(),
            };
            phonemes.push(stripped);
        }
        group_scripts.extend(meta.scripts.clone());
    }
    let total_duration = t_frames as f32 * timestep;
    let result = SampleResult {
        words: (0..n_tokens).map(|i| best_words[[0, i]]).collect(),
        groups: groups_vec,
        spans: spans_sec,
        phonemes,
        texts: grids.texts.clone(),
        group_scripts,
        total_duration: total_duration as f64,
    };
    for (i, &(s, e)) in result.spans.iter().enumerate() {
        if s >= e {
            warnings.push(format!(
                "Skipped state encountered in '{identifier}', idx {i}: {} [{s:.3}, {e:.3}]",
                result.phonemes.get(i).cloned().unwrap_or_default()
            ));
        }
    }
    let mut timed_tokens = Vec::new();
    let mut duration = total_duration as f64;
    let textgrid = match assemble_textgrid(&result, options.skip_handling) {
        Assembly::Written { tiers, xmax } => {
            duration = xmax;
            if let Some(texts) = tiers.iter().find(|t| t.name == "texts") {
                timed_tokens = texts
                    .intervals
                    .iter()
                    .filter(|iv| !iv.mark.is_empty())
                    .map(|iv| TimedToken { text: iv.mark.clone(), start: iv.xmin, end: iv.xmax })
                    .collect();
            }
            Some(write_textgrid(&tiers, xmax, &options.fill))
        }
        Assembly::Dropped => None,
    };
    // Reference-free metrics on frames spans + similarity matrix.
    let spans_frames: Vec<(f64, f64)> = spans.iter().map(|&(s, e)| (s as f64, e as f64)).collect();
    let confidence = crate::metrics::compute_confidence(&spans_frames, &sim_slice, t_frames, n_tokens);
    let (det_num, det_denom) = crate::metrics::compute_determinacy(
        &spans_frames, &sim_slice, t_frames, n_tokens, 2.0, Some(5),
    );
    let determinacy = (det_num / (det_denom + 1e-8)) as f32;
    let monotonicity = crate::metrics::compute_monotonicity(
        &spans_frames, &sim_slice, t_frames, n_tokens, 2.0, None,
    );
    let num_skipped = spans_frames.iter().filter(|&&(s, e)| s >= e).count();

    // Word score records for words with multiple candidates.
    let mut word_scores = Vec::new();
    if let Some(scores) = &dp_scores {
        for (w, meta_list) in grids.lexicon.iter().enumerate() {
            if meta_list.len() <= 1 {
                continue;
            }
            let chosen = choices.get(w).copied().unwrap_or(0);
            let alternatives = meta_list
                .iter()
                .enumerate()
                .map(|(c, meta)| {
                    let score = scores.get(w).and_then(|row| row.get(c)).copied().unwrap_or(f32::NEG_INFINITY);
                    (c, meta.scripts.clone(), meta.phonemes.clone(), score)
                })
                .collect();
            word_scores.push(WordScoreRecord {
                index: w,
                text: grids.texts.get(w).cloned().unwrap_or_default(),
                chosen: chosen - 1,
                alternatives,
            });
        }
    }

    let _ = vocabulary;
    Ok(SampleOutput {
        identifier: identifier.into(),
        textgrid,
        timed_tokens,
        duration,
        agreement,
        confidence,
        determinacy,
        monotonicity,
        num_frames: t_frames,
        num_tokens: n_tokens,
        num_skipped_tokens: num_skipped,
        word_scores,
        warnings,
    })
}

fn compute_agreement(logits: &Array3<f32>, tokens: &Array2<i64>, n: usize) -> f32 {
    let mut sum = 0f64;
    let mut count = 0usize;
    for i in 0..n {
        let token = tokens[[0, i]];
        if token == 0 {
            continue;
        }
        let v = logits.shape()[2];
        let row: Vec<f32> = (0..v).map(|j| logits[[0, i, j]]).collect();
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|x| (x - max).exp()).collect();
        let total: f32 = exps.iter().sum();
        sum += (exps[token as usize] / total) as f64;
        count += 1;
    }
    (sum / count.max(1) as f64) as f32
}

/// G2P + vocabulary encoding for one transcript.
pub fn encode_text(
    pipeline: &G2PPipeline,
    vocabulary: &Vocabulary,
    text: &str,
    options: &InferOptions,
) -> Result<EncodedGrids> {
    let words = pipeline
        .convert(text, Some(&options.languages))
        .map_err(|e| anyhow::anyhow!("G2P failed: {e}"))?;
    encode_paths(
        &words,
        vocabulary,
        options.oov_handling,
        options.default_language.as_deref(),
        &options.languages,
        &Default::default(),
        &Default::default(),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}

pub use crate::audio::{load_audio, resample};

/// Load and resample audio to the model sample rate.
pub fn prepare_audio(path: &Path, target_rate: u32) -> Result<(Vec<f32>, f32)> {
    let ext_hint = match path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()) {
        Some(ext) if ext == "opus" => {
            " (opus is not supported by the symphonia decode backend in v1; convert to wav/flac first)"
        }
        _ => "",
    };
    let (audio, sr) = load_audio(path)
        .with_context(|| format!("loading {}{ext_hint}", path.display()))?;
    let resampled = resample(&audio, sr, target_rate)?;
    let duration = resampled.len() as f32 / target_rate as f32;
    Ok((resampled, duration))
}
