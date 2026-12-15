//! Batch inference driver shared by the CLI and the GUI.
//!
//! Owns ONNX runtime/deployment setup, transcript resolution and the
//! per-sample processing loop with a log callback.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::builder::build_pipeline;
use crate::encoding::OovHandling;
use crate::g2p::G2PPipeline;
use crate::infer::{encode_text, infer_one, prepare_audio, InferOptions, SampleOutput};
use crate::onnx::{init_runtime, OnnxDeployment};
use crate::textgrid::SkipHandling;
use crate::vocabulary::Vocabulary;

pub struct BatchConfig {
    pub model_dir: PathBuf,
    pub cpp_pinyin_dicts: Option<PathBuf>,
    pub onnxruntime_dir: Option<PathBuf>,
    pub languages: Vec<String>,
    pub default_language: Option<String>,
    pub oov_handling: OovHandling,
    pub skip_handling: SkipHandling,
    pub skip_penalty: f32,
    pub grouped: bool,
    pub fill: String,
}

pub struct Setup {
    pub deploy: OnnxDeployment,
    pub vocabulary: Vocabulary,
    pub pipeline: G2PPipeline,
    pub options: InferOptions,
    pub warnings: Vec<String>,
}

/// Load ONNX runtime, deployment graphs and the G2P pipeline (~2-3 s).
pub fn setup(config: &BatchConfig) -> Result<Setup> {
    let environment = init_runtime(config.onnxruntime_dir.as_deref())?;
    let deploy = OnnxDeployment::load(&config.model_dir, environment.clone())?;
    let vocabulary = Vocabulary::from_file(&config.model_dir.join("vocabulary.json"))?;
    let cpp_dir = config.cpp_pinyin_dicts.clone().or_else(|| {
        let candidate = config.model_dir.join("assets").join("cpp-pinyin");
        candidate.is_dir().then_some(candidate)
    });
    let (pipeline, warnings) =
        build_pipeline(&config.model_dir, cpp_dir.as_deref(), &environment)?;
    let options = InferOptions {
        languages: config.languages.clone(),
        default_language: config.default_language.clone(),
        oov_handling: config.oov_handling,
        skip_handling: config.skip_handling,
        skip_penalty: config.skip_penalty,
        grouped: config.grouped,
        fill: config.fill.clone(),
        label_language: config.default_language.clone(),
    };
    Ok(Setup { deploy, vocabulary, pipeline, options, warnings })
}

/// Resolve audio inputs: single file or recursive directory scan.
pub fn parse_filemap(path: &Path, exts: &[String]) -> Result<Vec<(String, PathBuf)>> {
    let mut out = Vec::new();
    if path.is_file() {
        out.push((path.file_stem().unwrap().to_string_lossy().to_string(), path.to_path_buf()));
    } else if path.is_dir() {
        let mut entries: Vec<PathBuf> = Vec::new();
        for entry in walkdir(path) {
            if entry.is_file() {
                if let Some(ext) = entry.extension().and_then(|e| e.to_str()) {
                    if exts.iter().any(|x| x.eq_ignore_ascii_case(ext)) {
                        entries.push(entry);
                    }
                }
            }
        }
        entries.sort();
        if entries.is_empty() {
            anyhow::bail!("No audio files found in directory: {}", path.display());
        }
        for f in entries {
            let rel = f.strip_prefix(path).unwrap().with_extension("");
            out.push((rel.to_string_lossy().replace('\\', "/"), f));
        }
    } else {
        anyhow::bail!("Input path does not exist: {}", path.display());
    }
    Ok(out)
}

fn walkdir(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else {
                    out.push(p);
                }
            }
        }
    }
    out
}

/// Transcript resolution order: .txt then .lab (PFML out of scope).
fn find_transcript(input_dir: &Path, identifier: &str) -> Option<PathBuf> {
    for ext in ["txt", "lab"] {
        let candidate = input_dir.join(format!("{identifier}.{ext}"));
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub fn process_sample(
    identifier: &str,
    audio_path: &Path,
    input_dir: &Path,
    output_dir: &Path,
    setup: &Setup,
    options: &InferOptions,
    formats: &OutputFormats,
    log: &mut dyn FnMut(String),
) -> Result<Option<SampleOutput>> {
    let Some(transcript_path) = find_transcript(input_dir, identifier) else {
        log(format!("跳过 {identifier}:未找到同名歌词文件(.txt/.lab)"));
        return Ok(None);
    };
    let text = std::fs::read_to_string(&transcript_path)
        .with_context(|| format!("reading {}", transcript_path.display()))?;
    run_single_text(identifier, audio_path, &text, output_dir, setup, options, formats, log)
}

/// Align one audio file against transcript text passed directly (no .txt
/// lookup) — used by the GUI paste-lyrics mode. Everything else matches
/// `process_sample` exactly.
pub fn run_single_text(
    identifier: &str,
    audio_path: &Path,
    text: &str,
    output_dir: &Path,
    setup: &Setup,
    options: &InferOptions,
    formats: &OutputFormats,
    log: &mut dyn FnMut(String),
) -> Result<Option<SampleOutput>> {
    if text.trim().is_empty() {
        log(format!("跳过 {identifier}:歌词文本为空"));
        return Ok(None);
    }

    let grids = match encode_text(&setup.pipeline, &setup.vocabulary, text, options) {
        Ok(g) => g,
        Err(e) => {
            log(format!("跳过 {identifier}:歌词编码失败({e:#})"));
            return Ok(None);
        }
    };
    if grids.candidates.is_empty() {
        log(format!("跳过 {identifier}:歌词编码后无有效内容"));
        return Ok(None);
    }

    let (waveform, _duration) = prepare_audio(audio_path, setup.deploy.config.samplerate)?;
    let output = infer_one(
        &setup.deploy,
        &setup.vocabulary,
        &grids,
        &waveform,
        options,
        identifier,
    )?;
    for warning in &output.warnings {
        log(format!("警告 {identifier}:{warning}"));
    }
    let Some(textgrid) = output.textgrid.clone() else {
        return Ok(None);
    };
    if formats.textgrid {
        let out_path = output_dir.join(format!("{identifier}.TextGrid"));
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&out_path, textgrid)?;
    }

    // Lyric timing exports: standard LRC + structured JSON.
    if !output.timed_tokens.is_empty() && (formats.lrc || formats.json) {
        let (lines, _leftover) = crate::lyrics::match_lines(text, &output.timed_tokens);
        let lrc = crate::lyrics::write_lrc(&lines);
        if formats.lrc && !lrc.is_empty() {
            std::fs::write(output_dir.join(format!("{identifier}.lrc")), lrc)?;
        }
        if formats.json {
            let json = crate::lyrics::write_json(&lines, &output.timed_tokens, output.duration);
            std::fs::write(output_dir.join(format!("{identifier}.json")), json)?;
        }
    }
    Ok(Some(output))
}

/// Which output files to write per sample.
#[derive(Clone, Copy)]
pub struct OutputFormats {
    pub textgrid: bool,
    pub lrc: bool,
    pub json: bool,
}

impl Default for OutputFormats {
    fn default() -> Self {
        Self { textgrid: true, lrc: true, json: true }
    }
}

impl OutputFormats {
    /// Parse a comma-separated list like `textgrid,lrc,json`.
    pub fn parse(spec: &str) -> Self {
        let mut f = Self { textgrid: false, lrc: false, json: false };
        for part in spec.split(',').map(|s| s.trim().to_lowercase()) {
            match part.as_str() {
                "textgrid" => f.textgrid = true,
                "lrc" => f.lrc = true,
                "json" => f.json = true,
                "all" => {
                    f.textgrid = true;
                    f.lrc = true;
                    f.json = true;
                }
                _ => {}
            }
        }
        f
    }
}

pub struct BatchResult {
    pub ok: usize,
    pub skipped: usize,
    pub total: usize,
}

/// Run a batch of samples; `log` receives human-readable progress lines.
pub fn run_batch(
    setup: &Setup,
    options: &InferOptions,
    input: &Path,
    output_dir: &Path,
    input_exts: &[String],
    write_stats: bool,
    mut log: impl FnMut(String),
) -> Result<BatchResult> {
    run_batch_formats(setup, options, input, output_dir, input_exts, write_stats, &OutputFormats::default(), None, &mut log)
}

/// run_batch with explicit output-format selection.
#[allow(clippy::too_many_arguments)]
pub fn run_batch_formats(
    setup: &Setup,
    options: &InferOptions,
    input: &Path,
    output_dir: &Path,
    input_exts: &[String],
    write_stats: bool,
    formats: &OutputFormats,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    mut log: impl FnMut(String),
) -> Result<BatchResult> {
    let input_dir = if input.is_dir() {
        input.to_path_buf()
    } else {
        input.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("."))
    };
    std::fs::create_dir_all(output_dir)?;
    let filemap = parse_filemap(input, input_exts)?;

    let mut stats: Vec<serde_json::Value> = Vec::new();
    let mut score_records: Vec<serde_json::Value> = Vec::new();
    let mut n_ok = 0usize;
    let mut n_skipped = 0usize;

    let mut cancelled = false;
    for (identifier, audio_path) in &filemap {
        if cancel.map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).unwrap_or(false) {
            cancelled = true;
            log("已停止:取消剩余样本".to_string());
            break;
        }
        let sample_start = std::time::Instant::now();
        let result = process_sample(
            identifier,
            audio_path,
            &input_dir,
            output_dir,
            setup,
            options,
            formats,
            &mut log,
        );
        match result {
            Ok(Some(output)) => {
                n_ok += 1;
                stats.push(stat_json(&output));
                if let Some(scores) = score_json(&output) {
                    score_records.push(scores);
                }
                log(format!(
                    "完成 {identifier}(一致度 {:.3},用时 {:.1} 秒)",
                    output.agreement,
                    sample_start.elapsed().as_secs_f64()
                ));
            }
            Ok(None) => {
                n_skipped += 1;
                log(format!("跳过 {identifier}"));
            }
            Err(e) => {
                n_skipped += 1;
                log(format!("出错 {identifier}:{e:#}"));
            }
        }
    }

    if write_stats && !stats.is_empty() {
        let stat_dir = output_dir.join("statistics");
        std::fs::create_dir_all(&stat_dir)?;
        write_diagnosis(&stat_dir, &stats, &score_records)?;
    }

    let _ = cancelled;
    Ok(BatchResult { ok: n_ok, skipped: n_skipped, total: filemap.len() })
}

fn stat_json(output: &SampleOutput) -> serde_json::Value {
    serde_json::json!({
        "identifier": output.identifier,
        "agreement": output.agreement,
        "confidence": output.confidence,
        "determinacy": output.determinacy,
        "monotonicity": output.monotonicity,
        "num_frames": output.num_frames,
        "num_tokens": output.num_tokens,
        "num_skipped_tokens": output.num_skipped_tokens,
    })
}

fn score_json(output: &SampleOutput) -> Option<serde_json::Value> {
    if output.word_scores.is_empty() {
        return None;
    }
    Some(serde_json::json!({
        "identifier": output.identifier,
        "words": output.word_scores.iter().map(|w| serde_json::json!({
            "index": w.index,
            "text": w.text,
            "chosen": w.chosen,
            "alternatives": w.alternatives.iter().map(|(c, scripts, phones, score)| {
                serde_json::json!({
                    "index": c,
                    "scripts": scripts,
                    "phones": phones,
                    "score": score,
                })
            }).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
    }))
}

/// Single-sample job with inline transcript text (GUI paste mode).
/// Writes TextGrid/LRC/JSON plus optional statistics, mirroring run_batch.
#[allow(clippy::too_many_arguments)]
pub fn run_single_job(
    setup: &Setup,
    options: &InferOptions,
    audio_path: &Path,
    text: &str,
    output_dir: &Path,
    write_stats: bool,
    formats: &OutputFormats,
    mut log: impl FnMut(String),
) -> Result<BatchResult> {
    std::fs::create_dir_all(output_dir)?;
    let identifier = audio_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "output".to_string());
    let sample_start = std::time::Instant::now();
    let result = run_single_text(
        &identifier,
        audio_path,
        text,
        output_dir,
        setup,
        options,
        formats,
        &mut log,
    );
    let (mut n_ok, mut n_skipped) = (0usize, 0usize);
    let mut stats = Vec::new();
    let mut score_records = Vec::new();
    match result {
        Ok(Some(output)) => {
            n_ok += 1;
            stats.push(stat_json(&output));
            if let Some(scores) = score_json(&output) {
                score_records.push(scores);
            }
            log(format!(
                "完成 {identifier}(一致度 {:.3},用时 {:.1} 秒)",
                output.agreement,
                sample_start.elapsed().as_secs_f64()
            ));
        }
        Ok(None) => {
            n_skipped += 1;
            log(format!("跳过 {identifier}"));
        }
        Err(e) => {
            n_skipped += 1;
            log(format!("出错 {identifier}:{e:#}"));
        }
    }
    if write_stats && !stats.is_empty() {
        let stat_dir = output_dir.join("statistics");
        std::fs::create_dir_all(&stat_dir)?;
        write_diagnosis(&stat_dir, &stats, &score_records)?;
    }
    Ok(BatchResult { ok: n_ok, skipped: n_skipped, total: 1 })
}

/// diagnosis.json + scores.json with Python-compatible worst-first ordering.
pub fn write_diagnosis(
    stat_dir: &Path,
    stats: &[serde_json::Value],
    score_records: &[serde_json::Value],
) -> Result<()> {
    let metric_keys = ["agreement", "confidence", "determinacy", "monotonicity"];
    let mut ranks: std::collections::HashMap<String, std::collections::HashMap<String, usize>> =
        std::collections::HashMap::new();
    for key in metric_keys {
        let mut order: Vec<usize> = (0..stats.len()).collect();
        order.sort_by(|&a, &b| {
            let va = stats[a][key].as_f64().unwrap_or(0.0);
            let vb = stats[b][key].as_f64().unwrap_or(0.0);
            va.partial_cmp(&vb).unwrap()
        });
        let mut rank_map = std::collections::HashMap::new();
        for (rank, &idx) in order.iter().enumerate() {
            let id = stats[idx]["identifier"].as_str().unwrap_or("").to_string();
            rank_map.insert(id, rank);
        }
        ranks.insert(key.to_string(), rank_map);
    }
    let mut indexed: Vec<(usize, &serde_json::Value)> = stats.iter().enumerate().collect();
    indexed.sort_by_key(|(_, rc)| {
        let id = rc["identifier"].as_str().unwrap_or("");
        let skipped = rc["num_skipped_tokens"].as_i64().unwrap_or(0);
        let rank_tuple: Vec<usize> = metric_keys
            .iter()
            .map(|k| ranks[*k].get(id).copied().unwrap_or(0))
            .collect();
        let min_rank = rank_tuple.iter().copied().min().unwrap_or(0);
        (-skipped, min_rank, rank_tuple)
    });
    let sorted: Vec<serde_json::Value> =
        indexed.into_iter().map(|(_, rc)| rc.clone()).collect();
    std::fs::write(stat_dir.join("diagnosis.json"), serde_json::to_string_pretty(&sorted)?)?;
    std::fs::write(stat_dir.join("scores.json"), serde_json::to_string_pretty(&score_records)?)?;
    Ok(())
}
