//! tifa — forced alignment inference CLI (Rust port of TIFA infer.py).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Parser;
use tifa::builder::build_pipeline;
use tifa::encoding::OovHandling;
use tifa::infer::{encode_text, infer_one, prepare_audio, InferOptions};
use tifa::onnx::{init_runtime, OnnxDeployment};
use tifa::textgrid::SkipHandling;
use tifa::vocabulary::Vocabulary;

#[derive(Parser)]
#[command(name = "tifa", about = "Forced alignment inference (ONNX, CPU/DirectML)")]
struct Cli {
    /// Audio file or directory to process.
    input: PathBuf,

    /// Deployment directory with ONNX graphs, config.json, vocabulary.json,
    /// plus model config.yaml/dictionaries/assets for G2P.
    #[arg(short = 'm', long = "model")]
    model: PathBuf,

    /// Output directory (defaults to the input directory).
    #[arg(short = 'o', long = "output-dir")]
    output_dir: Option<PathBuf>,

    /// Default language: activates its converters; prefix omitted in output.
    #[arg(short = 'l', long = "language")]
    language: Option<String>,

    /// Comma-separated additional G2P language tags in priority order.
    #[arg(short = 'L', long = "extended-language")]
    extended_language: Option<String>,

    /// OOV handling: raise, discard, force.
    #[arg(long = "oov-handling", default_value = "discard")]
    oov_handling: String,

    /// Skip handling: discard, omit, preserve.
    #[arg(long = "skip-handling", default_value = "omit")]
    skip_handling: String,

    /// Raw cosine-score cost per skipped phoneme.
    #[arg(long = "skip-penalty", default_value_t = 0.5)]
    skip_penalty: f32,

    /// Pronunciation scoring unit: levenshtein, word, none.
    #[arg(long = "score-unit", default_value = "levenshtein")]
    score_unit: String,

    /// Fill gaps in all TextGrid tiers with this label.
    #[arg(long = "fill", default_value = "")]
    fill: String,

    /// Comma-separated audio extensions to scan in directory mode.
    /// Note: opus is not supported by the symphonia decode backend (v1).
    #[arg(long = "input-formats", default_value = "wav,flac,mp3,aac,ogg")]
    input_formats: String,

    /// Directory containing cpp-pinyin mandarin dictionaries (word.txt, ...).
    #[arg(long = "cpp-pinyin-dicts")]
    cpp_pinyin_dicts: Option<PathBuf>,

    /// Directory containing onnxruntime.dll.
    #[arg(long = "onnxruntime")]
    onnxruntime: Option<PathBuf>,

    /// Write statistics JSON to <output-dir>/statistics/.
    #[arg(long = "stat")]
    stat: bool,
}

fn parse_filemap(path: &Path, exts: &[String]) -> Result<Vec<(String, PathBuf)>> {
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

macro_rules! timed {
    ($start:expr, $label:expr) => {
        if std::env::var("TIFA_TIMING").is_ok() {
            eprintln!("[timing] {}: {:.2?}", $label, $start.elapsed());
        }
    };
}

fn main() -> Result<()> {
    let boot = std::time::Instant::now();
    let cli = Cli::parse();

    let input_dir = if cli.input.is_dir() { cli.input.clone() } else {
        cli.input.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("."))
    };
    let output_dir = cli.output_dir.clone().unwrap_or_else(|| input_dir.clone());
    std::fs::create_dir_all(&output_dir)?;

    let mut languages: Vec<String> = cli.language.clone().into_iter().collect();
    if let Some(ext) = &cli.extended_language {
        languages.extend(ext.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()));
    }
    languages.dedup();

    let oov_handling = match cli.oov_handling.as_str() {
        "raise" => OovHandling::Raise,
        "discard" => OovHandling::Discard,
        "force" => OovHandling::Force,
        other => anyhow::bail!("invalid --oov-handling: {other}"),
    };
    let skip_handling = match cli.skip_handling.as_str() {
        "discard" => SkipHandling::Discard,
        "omit" => SkipHandling::Omit,
        "preserve" => SkipHandling::Preserve,
        other => anyhow::bail!("invalid --skip-handling: {other}"),
    };
    let grouped = match cli.score_unit.as_str() {
        "levenshtein" | "none" => false,
        "word" => true,
        other => anyhow::bail!("invalid --score-unit: {other}"),
    };
    let scoring_enabled = cli.score_unit != "none";

    // ONNX runtime + deployment.
    let t0 = std::time::Instant::now();
    let environment = init_runtime(cli.onnxruntime.as_deref())?;
    timed!(t0, "init_runtime");
    let t0 = std::time::Instant::now();
    let deploy = OnnxDeployment::load(&cli.model, environment.clone())?;
    timed!(t0, "onnx deployment load");
    let vocabulary = Vocabulary::from_file(&cli.model.join("vocabulary.json"))?;

    // G2P pipeline.
    let cpp_dir = cli.cpp_pinyin_dicts.clone().or_else(|| {
        let candidate = cli.model.join("assets").join("cpp-pinyin");
        candidate.is_dir().then_some(candidate)
    });
    let t0 = std::time::Instant::now();
    let (pipeline, g2p_warnings) = build_pipeline(&cli.model, cpp_dir.as_deref(), &environment)?;
    timed!(t0, "g2p pipeline build");
    for warning in &g2p_warnings {
        eprintln!("warning: {warning}");
    }

    let options = InferOptions {
        languages: languages.clone(),
        default_language: cli.language.clone(),
        oov_handling,
        skip_handling,
        skip_penalty: cli.skip_penalty,
        grouped: grouped && scoring_enabled,
        fill: cli.fill.clone(),
        label_language: cli.language.clone(),
    };

    let exts: Vec<String> = cli
        .input_formats
        .split(',')
        .map(|s| s.trim().trim_start_matches('.').to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let filemap = parse_filemap(&cli.input, &exts)?;

    let mut stats: Vec<serde_json::Value> = Vec::new();
    let mut n_ok = 0usize;
    let mut n_skipped = 0usize;

    let mut score_records: Vec<serde_json::Value> = Vec::new();
    for (identifier, audio_path) in &filemap {
        let result = process_sample(
            identifier,
            audio_path,
            &input_dir,
            &output_dir,
            &deploy,
            &vocabulary,
            &pipeline,
            &options,
        );
        match result {
            Ok(Some(output)) => {
                n_ok += 1;
                stats.push(serde_json::json!({
                    "identifier": output.identifier,
                    "agreement": output.agreement,
                    "confidence": output.confidence,
                    "determinacy": output.determinacy,
                    "monotonicity": output.monotonicity,
                    "num_frames": output.num_frames,
                    "num_tokens": output.num_tokens,
                    "num_skipped_tokens": output.num_skipped_tokens,
                }));
                if !output.word_scores.is_empty() {
                    score_records.push(serde_json::json!({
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
                    }));
                }
                println!("ok      {identifier} (agreement {:.3})", output.agreement);
            }
            Ok(None) => {
                n_skipped += 1;
            }
            Err(e) => {
                n_skipped += 1;
                eprintln!("error   {identifier}: {e:#}");
            }
        }
    }

    if cli.stat && !stats.is_empty() {
        let stat_dir = output_dir.join("statistics");
        std::fs::create_dir_all(&stat_dir)?;
        // Rank-based worst-first ordering, mirroring StatisticsCallback._save.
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
        std::fs::write(
            stat_dir.join("diagnosis.json"),
            serde_json::to_string_pretty(&sorted)?,
        )?;
        std::fs::write(
            stat_dir.join("scores.json"),
            serde_json::to_string_pretty(&score_records)?,
        )?;
    }

    println!("done: {n_ok} ok, {n_skipped} skipped of {}", filemap.len());
    timed!(boot, "total");
    Ok(())
}

fn process_sample(
    identifier: &str,
    audio_path: &Path,
    input_dir: &Path,
    output_dir: &Path,
    deploy: &OnnxDeployment,
    vocabulary: &Vocabulary,
    pipeline: &tifa::g2p::G2PPipeline,
    options: &InferOptions,
) -> Result<Option<tifa::infer::SampleOutput>> {
    let Some(transcript_path) = find_transcript(input_dir, identifier) else {
        eprintln!("skip    {identifier}: no transcript (.txt/.lab) found");
        return Ok(None);
    };
    let text = std::fs::read_to_string(&transcript_path)
        .with_context(|| format!("reading {}", transcript_path.display()))?;
    if text.trim().is_empty() {
        eprintln!("skip    {identifier}: empty transcript");
        return Ok(None);
    }

    let grids = match encode_text(pipeline, vocabulary, &text, options) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skip    {identifier}: {e:#}");
            return Ok(None);
        }
    };
    if grids.candidates.is_empty() {
        eprintln!("skip    {identifier}: no valid words after encoding");
        return Ok(None);
    }

    let (waveform, _duration) = prepare_audio(audio_path, deploy.config.samplerate)?;
    let output = infer_one(deploy, vocabulary, &grids, &waveform, options, identifier)?;
    for warning in &output.warnings {
        eprintln!("warning {identifier}: {warning}");
    }
    let Some(textgrid) = output.textgrid.clone() else {
        return Ok(None);
    };
    let out_path = output_dir.join(format!("{identifier}.TextGrid"));
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&out_path, textgrid)?;
    Ok(Some(output))
}
