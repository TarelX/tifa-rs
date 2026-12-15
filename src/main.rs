//! tifa — forced alignment inference CLI (Rust port of TIFA infer.py).

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use tifa::batch::{run_batch_formats, setup, BatchConfig, OutputFormats};
use tifa::encoding::OovHandling;
use tifa::textgrid::SkipHandling;

#[derive(Parser)]
#[command(name = "tifa", about = "Forced alignment inference (ONNX, CPU/DirectML)")]
struct Cli {
    /// Audio file or directory to process.
    input: Option<PathBuf>,

    /// Deployment directory with ONNX graphs, config.json, vocabulary.json,
    /// plus model config.yaml/dictionaries/assets for G2P.
    /// Defaults to the bundled `model` directory beside the executable.
    #[arg(short = 'm', long = "model")]
    model: Option<PathBuf>,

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

    /// Comma-separated output formats: textgrid,lrc,json or all.
    #[arg(long = "formats", default_value = "textgrid,lrc,json")]
    formats: String,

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

macro_rules! timed {
    ($start:expr, $label:expr) => {
        if std::env::var("TIFA_TIMING").is_ok() {
            eprintln!("[timing] {}: {:.2?}", $label, $start.elapsed());
        }
    };
}

/// True when this process is the only one attached to its console,
/// i.e. the window was created for us (double-click / drag-and-drop)
/// and will vanish when we exit.
#[cfg(windows)]
fn sole_console_process() -> bool {
    unsafe {
        unsafe extern "system" {
            fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
        }
        let mut procs = [0u32; 4];
        GetConsoleProcessList(procs.as_mut_ptr(), procs.len() as u32) == 1
    }
}

#[cfg(not(windows))]
fn sole_console_process() -> bool {
    false
}

fn pause_if_window_owned() {
    if sole_console_process() {
        eprintln!("\nPress Enter to exit...");
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
    }
}

const USAGE_HINT: &str = "tifa — forced alignment inference (ONNX, CPU/DirectML)\n\
\n\
Usage:\n\
  tifa <audio-file-or-dir> [-m MODEL_DIR] [-o OUTPUT_DIR] [-l zh] [-L en] [--stat]\n\
\n\
Drag-and-drop:\n\
  drop an audio file or folder onto tifa.exe — output TextGrids are\n\
  written beside the input, using the bundled `model` directory.\n\
\n\
In terminal, run `tifa --help` for all options.\n";

fn main() -> Result<()> {
    let boot = std::time::Instant::now();
    let argc = std::env::args_os().count();
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(e) => {
            e.print().ok();
            if argc <= 1 {
                eprintln!("{USAGE_HINT}");
            }
            pause_if_window_owned();
            std::process::exit(if e.use_stderr() { 2 } else { 0 });
        }
    };
    if argc <= 1 {
        eprintln!("{USAGE_HINT}");
        pause_if_window_owned();
        std::process::exit(0);
    }
    let Some(input_path) = cli.input.clone() else {
        eprintln!("error: no input audio file or directory given.\n\n{USAGE_HINT}");
        pause_if_window_owned();
        std::process::exit(2);
    };
    let model_dir = cli.model.clone().or_else(|| {
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("model")))
            .filter(|p| p.is_dir())
    });
    let Some(model_dir) = model_dir else {
        eprintln!("error: no model directory — pass `-m <dir>` or put `model` beside tifa.exe");
        pause_if_window_owned();
        std::process::exit(2);
    };

    let output_dir = cli.output_dir.clone().unwrap_or_else(|| {
        if input_path.is_dir() {
            input_path.clone()
        } else {
            input_path.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("."))
        }
    });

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

    let config = BatchConfig {
        model_dir,
        cpp_pinyin_dicts: cli.cpp_pinyin_dicts.clone(),
        onnxruntime_dir: cli.onnxruntime.clone(),
        languages,
        default_language: cli.language.clone(),
        oov_handling,
        skip_handling,
        skip_penalty: cli.skip_penalty,
        grouped: grouped && scoring_enabled,
        fill: cli.fill.clone(),
    };

    let t0 = std::time::Instant::now();
    let setup = setup(&config)?;
    timed!(t0, "setup (onnx + g2p)");
    for warning in &setup.warnings {
        eprintln!("warning: {warning}");
    }

    let exts: Vec<String> = cli
        .input_formats
        .split(',')
        .map(|s| s.trim().trim_start_matches('.').to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let result = run_batch_formats(
        &setup,
        &setup.options.clone(),
        &input_path,
        &output_dir,
        &exts,
        cli.stat,
        &OutputFormats::parse(&cli.formats),
        None,
        |line| {
            if line.starts_with("出错") || line.starts_with("跳过") || line.starts_with("警告") {
                eprintln!("{line}");
            } else {
                println!("{line}");
            }
        },
    )?;

    println!("done: {} ok, {} skipped of {}", result.ok, result.skipped, result.total);
    timed!(boot, "total");
    pause_if_window_owned();
    Ok(())
}
