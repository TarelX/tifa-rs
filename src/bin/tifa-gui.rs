#![cfg_attr(windows, windows_subsystem = "windows")]
//! tifa-gui — windowed forced alignment tool for non-technical users.
//!
//! Architecture: a long-lived worker thread owns all ONNX/G2P state;
//! the egui main thread only renders and forwards jobs.

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread;

use eframe::egui;
use tifa::batch::{run_batch_formats, run_single_job, setup, BatchConfig, OutputFormats};
use tifa::encoding::OovHandling;
use tifa::textgrid::SkipHandling;

// ---------------------------------------------------------------------------
// Theme
// ---------------------------------------------------------------------------

const BG: egui::Color32 = egui::Color32::from_rgb(0x18, 0x1a, 0x1e);
const CARD: egui::Color32 = egui::Color32::from_rgb(0x20, 0x23, 0x29);
const INSET: egui::Color32 = egui::Color32::from_rgb(0x14, 0x16, 0x1a);
const BORDER: egui::Color32 = egui::Color32::from_rgb(0x33, 0x38, 0x41);
const TEXT: egui::Color32 = egui::Color32::from_rgb(0xe8, 0xea, 0xed);
const DIM: egui::Color32 = egui::Color32::from_rgb(0x99, 0xa0, 0xaa);
const FAINT: egui::Color32 = egui::Color32::from_rgb(0x66, 0x6c, 0x76);
const ACCENT: egui::Color32 = egui::Color32::from_rgb(0x3f, 0xb9, 0x7c);
const ACCENT_HI: egui::Color32 = egui::Color32::from_rgb(0x55, 0xd1, 0x92);
const ACCENT_LO: egui::Color32 = egui::Color32::from_rgb(0x30, 0x95, 0x62);
const WARN: egui::Color32 = egui::Color32::from_rgb(0xd8, 0xa2, 0x3c);
const ERR: egui::Color32 = egui::Color32::from_rgb(0xd9, 0x63, 0x4f);
const DISABLED: egui::Color32 = egui::Color32::from_rgb(0x3a, 0x3e, 0x46);

fn apply_theme(ctx: &egui::Context) {
    // egui 0.31 keeps separate light/dark styles; `set_style` at creation
    // time lands in whichever slot is pre-detection-active and gets lost.
    // Pin the app to dark and mutate the dark style explicitly.
    ctx.set_theme(egui::Theme::Dark);
    ctx.style_mut_of(egui::Theme::Dark, |style| {
        let v = &mut style.visuals;
        v.dark_mode = true;
        v.panel_fill = BG;
        v.window_fill = BG;
        v.extreme_bg_color = INSET;
        v.faint_bg_color = CARD;
        v.override_text_color = Some(TEXT);
        v.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, BORDER);
        v.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, TEXT);
        let tile = egui::Color32::from_rgb(0x2a, 0x2e, 0x36);
        v.widgets.inactive.weak_bg_fill = tile;
        v.widgets.inactive.bg_fill = tile;
        v.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, BORDER);
        v.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, TEXT);
        v.widgets.hovered.weak_bg_fill = egui::Color32::from_rgb(0x34, 0x39, 0x43);
        v.widgets.hovered.bg_fill = egui::Color32::from_rgb(0x34, 0x39, 0x43);
        v.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(0x4a, 0x51, 0x5d));
        v.widgets.hovered.fg_stroke = egui::Stroke::new(1.0, TEXT);
        v.widgets.active.weak_bg_fill = egui::Color32::from_rgb(0x3a, 0x40, 0x4b);
        v.widgets.active.bg_fill = egui::Color32::from_rgb(0x3a, 0x40, 0x4b);
        v.widgets.active.fg_stroke = egui::Stroke::new(1.0, TEXT);
        v.selection.bg_fill = egui::Color32::from_rgb(0x2a, 0x55, 0x42);
        v.selection.stroke = egui::Stroke::new(1.0, TEXT);
        v.hyperlink_color = ACCENT_HI;
        style.spacing.item_spacing = egui::vec2(10.0, 8.0);
        style.spacing.button_padding = egui::vec2(14.0, 7.0);
        style.spacing.scroll = egui::style::ScrollStyle::thin();
        style.text_styles.insert(egui::TextStyle::Body, egui::FontId::proportional(13.5));
        style.text_styles.insert(egui::TextStyle::Button, egui::FontId::proportional(13.5));
        style.text_styles.insert(egui::TextStyle::Heading, egui::FontId::proportional(20.0));
        style.text_styles.insert(egui::TextStyle::Monospace, egui::FontId::monospace(12.0));
    });
}

/// Paint a dashed rounded-ish border inside `rect`.
fn dashed_border(
    painter: &egui::Painter,
    rect: egui::Rect,
    color: egui::Color32,
    width: f32,
    dash: f32,
    gap: f32,
) {
    let stroke = egui::Stroke::new(width, color);
    let inset = width / 2.0;
    let r = rect.shrink(inset);
    let edges = [
        (r.left_top(), r.right_top()),
        (r.right_top(), r.right_bottom()),
        (r.right_bottom(), r.left_bottom()),
        (r.left_bottom(), r.left_top()),
    ];
    for (a, b) in edges {
        let len = (b - a).length();
        let dir = (b - a) / len.max(1e-3);
        let mut t = gap / 2.0;
        while t < len {
            let end = (t + dash).min(len);
            painter.line_segment([a + dir * t, a + dir * end], stroke);
            t = end + gap;
        }
    }
}

/// Custom solid-accent button with full control over states.
fn solid_button(
    ui: &mut egui::Ui,
    text: &str,
    width: f32,
    height: f32,
    enabled: bool,
    fill: egui::Color32,
    text_color: egui::Color32,
) -> egui::Response {
    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::click());
    let visuals_fill = if !enabled {
        DISABLED
    } else if response.is_pointer_button_down_on() {
        ACCENT_LO
    } else if response.hovered() {
        ACCENT_HI
    } else {
        fill
    };
    let fg = if enabled { text_color } else { DIM };
    ui.painter().rect_filled(rect, 8.0, visuals_fill);
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        text,
        egui::FontId::proportional(14.5),
        fg,
    );
    if response.hovered() && enabled {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    response
}

// ---------------------------------------------------------------------------
// Worker thread
// ---------------------------------------------------------------------------

struct Job {
    input: PathBuf,
    output: PathBuf,
    exts: Vec<String>,
    stat: bool,
    fill: String,
    primary_lang: String,
    extended_langs: Vec<String>,
    inline_text: Option<String>,
    formats: OutputFormats,
}

enum Event {
    SetupDone(Vec<String>),
    SetupError(String),
    Log(String),
    JobDone { ok: usize, skipped: usize, total: usize, elapsed: f64 },
    Results(String),
    JobError(String),
}

/// Gather .lrc files in `output_dir` written since the job started.
/// Single result is returned bare; multiple are concatenated with headers.
fn collect_results(output_dir: &std::path::Path, since: std::time::SystemTime) -> String {
    let mut items: Vec<(String, String)> = Vec::new();
    let margin = since - std::time::Duration::from_secs(2);
    if let Ok(rd) = std::fs::read_dir(output_dir) {
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "lrc") {
                let fresh = entry
                    .metadata()
                    .ok()
                    .and_then(|m| m.modified().ok())
                    .is_some_and(|t| t >= margin);
                if !fresh {
                    continue;
                }
                if let Ok(content) = std::fs::read_to_string(&path) {
                    let stem = path
                        .file_stem()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_default();
                    items.push((stem, content));
                }
            }
        }
    }
    items.sort();
    if items.len() == 1 {
        return items[0].1.clone();
    }
    items
        .iter()
        .map(|(stem, c)| format!("【{stem}】\n{c}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn worker(
    model_dir: PathBuf,
    job_rx: Receiver<Job>,
    event_tx: Sender<Event>,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
) {
    let config = BatchConfig {
        model_dir: model_dir.clone(),
        cpp_pinyin_dicts: None,
        onnxruntime_dir: None,
        languages: vec![],
        default_language: None,
        oov_handling: OovHandling::Discard,
        skip_handling: SkipHandling::Omit,
        skip_penalty: 0.5,
        grouped: false,
        fill: String::new(),
    };
    let setup = match setup(&config) {
        Ok(s) => {
            let _ = event_tx.send(Event::SetupDone(s.warnings.clone()));
            s
        }
        Err(e) => {
            let _ = event_tx.send(Event::SetupError(format!("{e:#}")));
            return;
        }
    };
    while let Ok(job) = job_rx.recv() {
        let tx = event_tx.clone();
        let mut options = setup.options.clone();
        options.languages = std::iter::once(job.primary_lang.clone())
            .chain(job.extended_langs.iter().cloned())
            .filter(|s| !s.is_empty())
            .collect();
        options.default_language = Some(job.primary_lang.clone()).filter(|s| !s.is_empty());
        options.label_language = options.default_language.clone();
        options.fill = job.fill.clone();
        let log = |line: String| {
            let _ = tx.send(Event::Log(line));
        };
        let job_start = std::time::SystemTime::now();
        let result = match &job.inline_text {
            Some(text) => run_single_job(
                &setup,
                &options,
                &job.input,
                text,
                &job.output,
                job.stat,
                &job.formats,
                log,
            ),
            None => run_batch_formats(
                &setup,
                &options,
                &job.input,
                &job.output,
                &job.exts,
                job.stat,
                &job.formats,
                Some(cancel.as_ref()),
                log,
            ),
        };
        cancel.store(false, std::sync::atomic::Ordering::Relaxed);
        match result {
            Ok(r) => {
                let results = collect_results(&job.output, job_start);
                if !results.is_empty() {
                    let _ = tx.send(Event::Results(results));
                }
                let elapsed = job_start.elapsed().map(|d| d.as_secs_f64()).unwrap_or(0.0);
                let _ = tx.send(Event::JobDone { ok: r.ok, skipped: r.skipped, total: r.total, elapsed });
            }
            Err(e) => {
                let _ = tx.send(Event::JobError(format!("{e:#}")));
            }
        }
    }
}

fn main() -> eframe::Result<()> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    let model_dir = exe_dir.join("model");

    let (job_tx, job_rx) = channel::<Job>();
    let (event_tx, event_rx) = channel::<Event>();
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let worker_cancel = cancel.clone();
    thread::spawn(move || worker(model_dir, job_rx, event_tx, worker_cancel));

    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../../pic/tifa.png"))
        .ok()
        .map(std::sync::Arc::new);
    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size([680.0, 660.0])
        .with_min_inner_size([560.0, 560.0])
        .with_title("Ti_FA   vx:M78ATMSL");
    if let Some(icon) = icon {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions { viewport, ..Default::default() };
    eframe::run_native(
        "tifa",
        options,
        Box::new(move |cc| {
            install_cjk_font(&cc.egui_ctx);
            apply_theme(&cc.egui_ctx);
            let shot_path = std::env::var("TIFA_GUI_SHOT").ok();
            let shot_countdown = shot_path.as_ref().map(|_| 30u32);
            let autorun = std::env::var("TIFA_GUI_AUTORUN").is_ok();
            let preset_input = std::env::var("TIFA_GUI_PRESET_INPUT").unwrap_or_default();
            let preset_lyrics = std::env::var("TIFA_GUI_PRESET_LYRICS")
                .ok()
                .and_then(|p| std::fs::read_to_string(p).ok())
                .unwrap_or_default();
            Ok(Box::new(App {
                job_tx,
                event_rx,
                shot_countdown,
                shot_path,
                autorun,
                autorun_started: false,
                input: preset_input,
                output: String::new(),
                custom_output: false,
                stat: false,
                fill: String::new(),
                fmt_lrc: true,
                fmt_json: false,
                fmt_textgrid: false,
                primary_lang: "zh".to_string(),
                extended: "en".to_string(),
                lyrics: preset_lyrics,
                ready: false,
                setup_error: None,
                running: false,
                job_started: None,
                cancel,
                log: Vec::new(),
                last_result: None,
                result_text: String::new(),
            }))
        }),
    )
}

fn install_cjk_font(ctx: &egui::Context) {
    let candidates = [
        // Windows
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyh.ttf",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/Deng.ttf",
        // macOS
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        // Linux
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ];
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            let mut fonts = egui::FontDefinitions::default();
            fonts.font_data.insert(
                "cjk".to_string(),
                egui::FontData::from_owned(bytes).into(),
            );
            for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                fonts
                    .families
                    .entry(family)
                    .or_default()
                    .insert(0, "cjk".to_string());
            }
            ctx.set_fonts(fonts);
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

struct App {
    job_tx: Sender<Job>,
    event_rx: Receiver<Event>,
    /// Dev visual check: env TIFA_GUI_SHOT=<path> captures the rendered
    /// frame after warmup and exits, without needing the window visible.
    shot_countdown: Option<u32>,
    shot_path: Option<String>,
    autorun: bool,
    autorun_started: bool,
    input: String,
    output: String,
    custom_output: bool,
    stat: bool,
    fill: String,
    fmt_lrc: bool,
    fmt_json: bool,
    fmt_textgrid: bool,
    primary_lang: String,
    extended: String,
    lyrics: String,
    ready: bool,
    setup_error: Option<String>,
    running: bool,
    job_started: Option<std::time::Instant>,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    log: Vec<String>,
    last_result: Option<(usize, usize, usize)>,
    result_text: String,
}

impl App {
    fn effective_output(&self) -> PathBuf {
        if self.custom_output && !self.output.trim().is_empty() {
            return PathBuf::from(self.output.trim());
        }
        let input = PathBuf::from(self.input.trim());
        if input.is_dir() {
            input
        } else {
            input.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("."))
        }
    }

    fn paste_mode(&self) -> bool {
        let input = PathBuf::from(self.input.trim());
        !self.lyrics.trim().is_empty() && input.is_file()
    }

    fn open_in_explorer(path: &std::path::Path) {
        #[cfg(windows)]
        {
            let _ = std::process::Command::new("explorer.exe").arg(path).spawn();
        }
        #[cfg(target_os = "macos")]
        {
            let _ = std::process::Command::new("open").arg(path).spawn();
        }
        #[cfg(all(not(windows), not(target_os = "macos")))]
        {
            let _ = std::process::Command::new("xdg-open").arg(path).spawn();
        }
    }

    fn log_color(line: &str) -> egui::Color32 {
        let t = line.trim_start();
        if t.starts_with("完成") || t.starts_with("ok") {
            ACCENT
        } else if t.starts_with("跳过") || t.starts_with("警告") || t.starts_with("skip") || t.starts_with("warning") {
            WARN
        } else if t.starts_with("出错") || t.starts_with("error") || t.contains("失败") {
            ERR
        } else {
            DIM
        }
    }

    fn start_job(&mut self) {
        let input = PathBuf::from(self.input.trim());
        let output = self.effective_output();
        let exts: Vec<String> =
            ["wav", "flac", "mp3", "aac", "ogg"].iter().map(|s| s.to_string()).collect();
        let extended: Vec<String> = self
            .extended
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let inline_text =
            if self.paste_mode() { Some(self.lyrics.clone()) } else { None };
        let formats = OutputFormats {
            textgrid: self.fmt_textgrid,
            lrc: self.fmt_lrc || (!self.fmt_json && !self.fmt_textgrid),
            json: self.fmt_json,
        };
        self.running = true;
        self.job_started = Some(std::time::Instant::now());
        self.last_result = None;
        self.result_text.clear();
        if inline_text.is_some() {
            self.log.push(format!("开始处理(粘贴歌词模式): {}", input.display()));
        } else {
            self.log.push(format!("开始处理: {}", input.display()));
        }
        let _ = self.job_tx.send(Job {
            input,
            output,
            exts,
            stat: self.stat,
            fill: self.fill.trim().to_string(),
            primary_lang: self.primary_lang.clone(),
            extended_langs: extended,
            inline_text,
            formats,
        });
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Dev screenshot hook.
        if let Some(cd) = self.shot_countdown.as_mut() {
            let fire = if self.autorun {
                *cd == 0 && self.last_result.is_some()
            } else {
                *cd == 0 && (self.ready || self.setup_error.is_some())
            };
            if fire {
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
            } else if *cd > 0 {
                *cd -= 1;
            }
            ctx.request_repaint();
        }
        let shot = ctx.input(|i| {
            i.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if let (Some(image), Some(path)) = (shot, self.shot_path.clone()) {
            let (w, h) = (image.width(), image.height());
            let mut ppm = format!("P6
{w} {h}
255
").into_bytes();
            for px in image.pixels.iter() {
                ppm.extend_from_slice(&[px.r(), px.g(), px.b()]);
            }
            let _ = std::fs::write(&path, ppm);
            std::process::exit(0);
        }

        while let Ok(event) = self.event_rx.try_recv() {
            match event {
                Event::SetupDone(warnings) => {
                    self.ready = true;
                    for w in warnings {
                        // v1-scope converter notices are noise for end users;
                        // japanese/cantonese input still errors visibly per sample.
                        if !w.contains("not supported in Rust port") {
                            self.log.push(format!("warning: {w}"));
                        }
                    }
                }
                Event::SetupError(e) => {
                    self.setup_error = Some(e);
                }
                Event::Log(line) => {
                    // Zero-duration phoneme notices are diagnostic noise for end users;
                    // output is still correct. CLI keeps them for troubleshooting.
                    if !line.contains("未分配到时长") {
                        self.log.push(line);
                    }
                }
                Event::Results(text) => {
                    self.result_text = text;
                }
                Event::JobDone { ok, skipped, total, elapsed } => {
                    self.running = false;
                    self.job_started = None;
                    self.last_result = Some((ok, skipped, total));
                    self.log.push(format!("完成: {ok} 成功,{skipped} 跳过,共 {total},总用时 {elapsed:.1} 秒"));
                }
                Event::JobError(e) => {
                    self.running = false;
                    self.job_started = None;
                    self.log.push(format!("任务出错: {e}"));
                }
            }
        }

        if self.running {
            ctx.request_repaint_after(std::time::Duration::from_millis(500));
        }

        // Dev autorun: fire one job as soon as the model is ready.
        if self.autorun && self.ready && !self.autorun_started && !self.input.trim().is_empty() {
            self.autorun_started = true;
            self.start_job();
        }

        // Drag-and-drop: multiple files collapse to their common parent dir.
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        if !dropped.is_empty() {
            let paths: Vec<PathBuf> =
                dropped.iter().filter_map(|f| f.path.clone()).collect();
            if paths.len() == 1 {
                self.input = paths[0].to_string_lossy().to_string();
                self.custom_output = false;
            } else if paths.len() > 1 {
                if let Some(parent) = paths[0].parent() {
                    self.input = parent.to_string_lossy().to_string();
                    self.custom_output = false;
                    self.log.push("提示: 多个文件已按所在文件夹批量处理".into());
                }
            }
        }
        let drag_hover = !ctx.input(|i| i.raw.hovered_files.is_empty());

        // ---- bottom CTA panel ----
        egui::TopBottomPanel::bottom("cta")
            .frame(egui::Frame::new().fill(BG).inner_margin(egui::Margin::symmetric(20, 10)))
            .show(ctx, |ui| {
                let can_run = self.ready && !self.running && !self.input.trim().is_empty();
                let width = ui.available_width();
                if self.running {
                    let stop_color = egui::Color32::from_rgb(0xC9, 0x4F, 0x4F);
                    if solid_button(ui, "停 止 对 齐", width, 40.0, true, stop_color, egui::Color32::WHITE)
                        .clicked()
                    {
                        self.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                        self.log.push("正在停止…当前样本跑完后立即终止".into());
                    }
                } else {
                    let cta_text = if !self.ready { "模 型 加 载 中 …" } else { "开 始 对 齐" };
                    if solid_button(ui, cta_text, width, 40.0, can_run, ACCENT, egui::Color32::WHITE)
                        .clicked()
                        && can_run
                    {
                        self.start_job();
                    }
                }
            });

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(BG)
                    .inner_margin(egui::Margin::symmetric(20, 14)),
            )
            .show(ctx, |ui| {
                // ---- header ----
                ui.horizontal(|ui| {
                    // Center the title against the window width; status floats right.
                    let total = ui.available_width();
                    let pad = (total / 2.0 - 32.0).max(0.0);
                    ui.allocate_space(egui::vec2(pad, 1.0));
                    ui.label(egui::RichText::new("Ti_FA").size(20.0).color(TEXT));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if self.running {
                            ui.spinner();
                            let secs = self.job_started.map(|t| t.elapsed().as_secs()).unwrap_or(0);
                            ui.label(
                                egui::RichText::new(format!("对齐中… {secs}s"))
                                    .size(11.5)
                                    .color(ACCENT),
                            );
                        } else if self.ready {
                            ui.label(egui::RichText::new("● 模型就绪").size(11.5).color(ACCENT));
                        } else if self.setup_error.is_some() {
                            ui.label(egui::RichText::new("● 模型加载失败").size(11.5).color(ERR));
                        } else {
                            ui.spinner();
                            ui.label(egui::RichText::new("模型加载中…").size(11.5).color(DIM));
                        }
                    });
                });
                ui.add_space(10.0);

                // ---- drop zone ----
                let zone_height = if self.input.trim().is_empty() { 116.0 } else { 64.0 };
                let (zone_rect, zone_response) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), zone_height),
                    egui::Sense::click(),
                );
                let zone_border = if drag_hover { ACCENT } else { BORDER };
                let zone_fill = if drag_hover {
                    egui::Color32::from_rgb(0x1f, 0x2a, 0x26)
                } else {
                    CARD
                };
                ui.painter().rect_filled(zone_rect, 10.0, zone_fill);
                dashed_border(ui.painter(), zone_rect.shrink(4.0), zone_border, 1.4, 7.0, 5.0);

                if self.input.trim().is_empty() {
                    ui.allocate_ui_at_rect(zone_rect, |ui| {
                        ui.vertical_centered(|ui| {
                            ui.add_space(16.0);
                            // Upload icon drawn with shapes (msyh lacks arrow glyphs).
                            ui.vertical_centered(|ui| {
                                let (icon_rect, _) = ui.allocate_exact_size(
                                    egui::vec2(26.0, 22.0),
                                    egui::Sense::hover(),
                                );
                                let p = ui.painter();
                                let c = FAINT;
                                let st = egui::Stroke::new(1.8, c);
                                let cx = icon_rect.center().x;
                                let top = icon_rect.top() + 1.0;
                                // arrow stem
                                p.line_segment(
                                    [egui::pos2(cx, top + 1.0), egui::pos2(cx, top + 12.0)],
                                    st,
                                );
                                // arrow head
                                p.line_segment(
                                    [egui::pos2(cx - 4.5, top + 5.5), egui::pos2(cx, top + 1.0)],
                                    st,
                                );
                                p.line_segment(
                                    [egui::pos2(cx + 4.5, top + 5.5), egui::pos2(cx, top + 1.0)],
                                    st,
                                );
                                // tray
                                let ty = icon_rect.bottom() - 5.0;
                                p.line_segment(
                                    [egui::pos2(cx - 9.0, ty - 4.0), egui::pos2(cx - 9.0, ty)],
                                    st,
                                );
                                p.line_segment(
                                    [egui::pos2(cx + 9.0, ty - 4.0), egui::pos2(cx + 9.0, ty)],
                                    st,
                                );
                                p.line_segment(
                                    [egui::pos2(cx - 9.0, ty), egui::pos2(cx + 9.0, ty)],
                                    st,
                                );
                            });
                            ui.add_space(2.0);
                            ui.horizontal(|ui| {
                                let w = ui.available_width();
                                ui.allocate_space(egui::vec2((w - 300.0).max(0.0) / 2.0, 1.0));
                                if solid_button(ui, "选择音频", 96.0, 30.0, true, ACCENT, egui::Color32::WHITE)
                                    .clicked()
                                {
                                    if let Some(p) = rfd::FileDialog::new()
                                        .add_filter(
                                            "音频",
                                            &["wav", "flac", "mp3", "aac", "ogg", "m4a"],
                                        )
                                        .pick_file()
                                    {
                                        self.input = p.to_string_lossy().to_string();
                                        self.custom_output = false;
                                    }
                                }
                                if ui
                                    .add(egui::Button::new(
                                        egui::RichText::new("选择文件夹").color(DIM).size(12.5),
                                    ))
                                    .clicked()
                                {
                                    if let Some(p) = rfd::FileDialog::new().pick_folder() {
                                        self.input = p.to_string_lossy().to_string();
                                        self.custom_output = false;
                                    }
                                }
                                ui.label(
                                    egui::RichText::new("或拖拽到此处").size(11.5).color(FAINT),
                                );
                            });
                            ui.add_space(2.0);
                            ui.label(
                                egui::RichText::new("wav / flac / mp3 / m4a / ogg,批量直接拖入文件夹")
                                    .size(11.0)
                                    .color(FAINT),
                            );
                        });
                    });
                } else {
                    ui.allocate_ui_at_rect(zone_rect, |ui| {
                        ui.horizontal(|ui| {
                            ui.add_space(16.0);
                            ui.vertical(|ui| {
                                ui.add_space(14.0);
                                let path_display = self.input.trim().to_string();
                                ui.label(
                                    egui::RichText::new(format!("♪ {path_display}"))
                                        .size(13.0)
                                        .color(TEXT),
                                );
                                let hint = if PathBuf::from(path_display.trim()).is_dir() {
                                    "文件夹批量模式:自动匹配每个音频旁的歌词 .txt"
                                } else if self.paste_mode() {
                                    "单文件模式:使用下方粘贴的歌词文本"
                                } else {
                                    "单文件模式:使用音频旁的歌词 .txt"
                                };
                                ui.label(egui::RichText::new(hint).size(11.0).color(FAINT));
                            });
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.add_space(12.0);
                                    if ui
                                        .add(egui::Button::new(
                                            egui::RichText::new("✕ 清除").size(11.5).color(DIM),
                                        ))
                                        .clicked()
                                    {
                                        self.input.clear();
                                    }
                                    if ui
                                        .add(egui::Button::new(
                                            egui::RichText::new("重新选择").size(11.5).color(DIM),
                                        ))
                                        .clicked()
                                    {
                                        if let Some(p) = rfd::FileDialog::new()
                                            .add_filter(
                                                "音频",
                                                &["wav", "flac", "mp3", "aac", "ogg", "m4a"],
                                            )
                                            .pick_file()
                                        {
                                            self.input = p.to_string_lossy().to_string();
                                            self.custom_output = false;
                                        }
                                    }
                                },
                            );
                        });
                    });
                }
                let _ = zone_response;
                ui.add_space(12.0);

                // ---- paste lyrics + results, side by side ----
                let paste_warn = !self.lyrics.trim().is_empty()
                    && !self.input.trim().is_empty()
                    && PathBuf::from(self.input.trim()).is_dir();
                ui.columns(2, |cols| {
                    // left: paste input
                    let ui = &mut cols[0];
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("对齐文本").size(13.0).color(TEXT));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let n = self.lyrics.chars().count();
                            ui.label(egui::RichText::new(format!("{n} 字")).size(11.0).color(FAINT));
                        });
                    });
                    ui.add_space(2.0);
                    egui::Frame::new()
                        .fill(INSET)
                        .stroke(egui::Stroke::new(1.0, BORDER))
                        .corner_radius(8)
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            egui::ScrollArea::vertical()
                                .id_salt("paste_scroll")
                                .max_height(110.0)
                                .auto_shrink([false, false])
                                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded)
                                .show(ui, |ui| {
                                    ui.set_min_height(110.0);
                                    let w = ui.available_width();
                                    ui.add(
                                        egui::TextEdit::multiline(&mut self.lyrics)
                                            .desired_width(w)
                                            .desired_rows(5)
                                            .frame(false)
                                            .hint_text(
                                                egui::RichText::new(
                                                    "粘贴文稿,按行分行…(可选;留空则用音频旁的同名 .txt)",
                                                )
                                                .color(FAINT)
                                                .size(12.5),
                                            ),
                                    );
                                });
                        });

                    // right: alignment result
                    let ui = &mut cols[1];
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("对齐结果").size(13.0).color(TEXT));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if !self.result_text.is_empty()
                                && ui
                                    .add(egui::Button::new(
                                        egui::RichText::new("复制结果").size(11.5).color(ACCENT_HI),
                                    ))
                                    .clicked()
                            {
                                ui.ctx().copy_text(self.result_text.clone());
                                self.log.push("结果已复制到剪贴板".into());
                            }
                        });
                    });
                    ui.add_space(2.0);
                    egui::Frame::new()
                        .fill(INSET)
                        .stroke(egui::Stroke::new(1.0, BORDER))
                        .corner_radius(8)
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            egui::ScrollArea::vertical()
                                .id_salt("result_scroll")
                                .max_height(110.0)
                                .auto_shrink([false, false])
                                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded)
                                .show(ui, |ui| {
                                    ui.set_min_height(110.0);
                                    if self.result_text.is_empty() {
                                        ui.label(
                                            egui::RichText::new("对齐完成后显示 LRC 结果")
                                                .size(12.0)
                                                .color(FAINT),
                                        );
                                    } else {
                                        let w = ui.available_width();
                                        ui.add(
                                            egui::TextEdit::multiline(&mut self.result_text.as_str())
                                                .desired_width(w)
                                                .frame(false)
                                                .font(egui::TextStyle::Monospace)
                                                .text_color(DIM),
                                        );
                                    }
                                });
                        });
                });
                if paste_warn {
                    ui.label(
                        egui::RichText::new("注意:粘贴文本只在单个音频文件时生效,文件夹批量模式将被忽略")
                            .size(11.0)
                            .color(WARN),
                    );
                }
                ui.add_space(10.0);

                // ---- options row ----
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new("主要语言").size(12.0).color(DIM));
                    egui::ComboBox::from_id_salt("primary_lang")
                        .selected_text(
                            egui::RichText::new(if self.primary_lang == "zh" {
                                "中文"
                            } else {
                                "英文"
                            })
                            .size(12.5),
                        )
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.primary_lang, "zh".to_string(), "中文 (zh)");
                            ui.selectable_value(&mut self.primary_lang, "en".to_string(), "英文 (en)");
                        });
                    ui.label(egui::RichText::new("混唱").size(12.0).color(DIM));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.extended)
                            .desired_width(46.0)
                            .hint_text("en"),
                    );
                    ui.checkbox(&mut self.stat, egui::RichText::new("诊断统计").size(12.5));
                    ui.label(egui::RichText::new("间隙填充").size(12.0).color(DIM));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.fill)
                            .desired_width(42.0)
                            .hint_text("空"),
                    );
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new("输出格式").size(12.0).color(DIM));
                    ui.checkbox(&mut self.fmt_lrc, egui::RichText::new("LRC 歌词").size(12.5));
                    ui.checkbox(&mut self.fmt_json, egui::RichText::new("JSON 逐字").size(12.5));
                    ui.checkbox(&mut self.fmt_textgrid, egui::RichText::new("TextGrid").size(12.5));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(egui::Button::new(egui::RichText::new("输出目录…").size(11.5).color(DIM)))
                            .clicked()
                        {
                            if let Some(p) = rfd::FileDialog::new().pick_folder() {
                                self.output = p.to_string_lossy().to_string();
                                self.custom_output = true;
                            }
                        }
                        let out_text = if self.custom_output && !self.output.trim().is_empty() {
                            self.output.clone()
                        } else {
                            "输出: 音频旁".to_string()
                        };
                        ui.label(egui::RichText::new(out_text).size(11.0).color(FAINT));
                    });
                });
                ui.add_space(10.0);

                // ---- log card ----
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("运行日志").size(13.0).color(TEXT));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if self.last_result.is_some() {
                            if ui
                                .add(egui::Button::new(
                                    egui::RichText::new("打开输出文件夹").size(11.5).color(ACCENT_HI),
                                ))
                                .clicked()
                            {
                                Self::open_in_explorer(&self.effective_output());
                            }
                        }
                        if !self.log.is_empty()
                            && ui
                                .add(egui::Button::new(egui::RichText::new("清空").size(11.5).color(DIM)))
                                .clicked()
                            {
                                self.log.clear();
                            }
                    });
                });
                ui.add_space(2.0);
                let log_height = ui.available_height().max(80.0);
                egui::Frame::new()
                    .fill(INSET)
                    .stroke(egui::Stroke::new(1.0, BORDER))
                    .corner_radius(8)
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical()
                            .max_height(log_height)
                            .auto_shrink([false, false])
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                if self.log.is_empty() {
                                    ui.add_space(20.0);
                                    ui.vertical_centered(|ui| {
                                        ui.label(
                                            egui::RichText::new("暂无日志,对齐后会显示在这里")
                                                .size(12.0)
                                                .color(FAINT),
                                        );
                                    });
                                }
                                for line in &self.log {
                                    ui.label(
                                        egui::RichText::new(line)
                                            .monospace()
                                            .size(12.0)
                                            .color(Self::log_color(line)),
                                    );
                                }
                            });
                        ui.allocate_space(egui::vec2(ui.available_width(), 0.0));
                    });
                ui.add_space(10.0);

                if self.setup_error.is_some() {
                    let err = self.setup_error.clone().unwrap_or_default();
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(format!("模型加载失败: {err}")).size(11.5).color(ERR));
                }
            });

        if self.running || !self.ready {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }
}
