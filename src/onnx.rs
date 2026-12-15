//! ONNX Runtime session management for the deployed TIFA graphs.
//!
//! Uses `ort` with load-dynamic so the binary starts without ONNX Runtime
//! present; the library path can be configured at runtime.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result};
use ort::environment::Environment;
use ort::session::Session;

/// Deployment config.json contents.
#[derive(Debug, serde::Deserialize)]
pub struct DeployConfig {
    pub samplerate: u32,
    pub timestep: f64,
    pub hop_size: u32,
    pub fft_size: u32,
    pub win_size: u32,
    pub num_mels: u32,
    pub vocab_size: u32,
}

pub struct OnnxDeployment {
    pub config: DeployConfig,
    pub spectrogram: Mutex<Session>,
    pub model: Mutex<Session>,
    pub prepare: Mutex<Session>,
    pub score: Mutex<Session>,
    pub select: Mutex<Session>,
    #[allow(dead_code)]
    environment: Environment,
}

/// Initialize ONNX Runtime from a directory containing `onnxruntime.dll`.
/// Returns the Environment that sessions are built from.
pub fn init_runtime(extra_dir: Option<&Path>) -> Result<Environment> {
    let candidates: Vec<PathBuf> = [
        extra_dir.map(|p| p.to_path_buf()),
        std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())),
    ]
    .into_iter()
    .flatten()
    .collect();
    for dir in &candidates {
        let lib = dir.join(ort_lib_name());
        if lib.is_file() {
            let builder = ort::init_from(&lib)
                .map_err(|e| anyhow::anyhow!("onnxruntime load-dynamic failed: {e}"))?;
            return finish_env(builder);
        }
    }
    finish_env(ort::init())
}

fn finish_env(builder: ort::environment::EnvironmentBuilder) -> Result<Environment> {
    let builder = {
        if std::env::var("TIFA_DISABLE_DML").is_err()
            && <ort::ep::DirectML as ort::ep::ExecutionProvider>::is_available().unwrap_or(false)
        {
            builder.with_execution_providers([ort::ep::DirectML::default().build()])
        } else {
            builder
        }
    };
    builder
        .with_name("tifa")
        .build()
        .map_err(|e| anyhow::anyhow!("onnxruntime environment build failed: {e}"))
}

fn ort_lib_name() -> &'static str {
    if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

fn load_session(environment: &Environment, path: &Path) -> Result<Session> {
    let t0 = std::time::Instant::now();
    let mut builder = Session::builder(environment)
        .map_err(|e| anyhow::anyhow!("session builder: {e}"))?;
    if let Ok(level) = std::env::var("TIFA_OPT_LEVEL") {
        use ort::session::builder::GraphOptimizationLevel;
        let opt = match level.as_str() {
            "disable" => GraphOptimizationLevel::Disable,
            "basic" => GraphOptimizationLevel::Level1,
            "extended" => GraphOptimizationLevel::Level2,
            "all" => GraphOptimizationLevel::Level3,
            _ => GraphOptimizationLevel::Level3,
        };
        builder = builder.with_optimization_level(opt).expect("setting optimization level");
    }
    let session = builder
        .commit_from_file(path)
        .with_context(|| format!("loading {}", path.display()))?;
    if std::env::var("TIFA_TIMING").is_ok() {
        eprintln!("[timing] session {}: {:.2?}", path.file_name().unwrap().to_string_lossy(), t0.elapsed());
    }
    Ok(session)
}

impl OnnxDeployment {
    pub fn load(dir: &Path, environment: Environment) -> Result<Self> {
        let config_text = std::fs::read_to_string(dir.join("config.json"))
            .context("reading config.json")?;
        let config: DeployConfig =
            serde_json::from_str(&config_text).context("parsing config.json")?;
        Ok(Self {
            config,
            spectrogram: Mutex::new(load_session(environment_ref(&environment), &dir.join("spectrogram.onnx"))?),
            model: Mutex::new(load_session(environment_ref(&environment), &dir.join("model.onnx"))?),
            prepare: Mutex::new(load_session(environment_ref(&environment), &dir.join("prepare.onnx"))?),
            score: Mutex::new(load_session(environment_ref(&environment), &dir.join("score.onnx"))?),
            select: Mutex::new(load_session(environment_ref(&environment), &dir.join("select.onnx"))?),
            environment,
        })
    }
}

fn environment_ref(environment: &Environment) -> &Environment {
    environment
}
