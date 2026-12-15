//! tifa-gui — windowed forced alignment tool for non-technical users.
//!
//! Architecture: a long-lived worker thread owns all ONNX/G2P state;
//! the egui main thread only renders and forwards jobs.

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread;

use eframe::egui;
use tifa::batch::{run_batch, setup, BatchConfig};
use tifa::encoding::OovHandling;
use tifa::textgrid::SkipHandling;

struct Job {
    input: PathBuf,
    output: PathBuf,
    exts: Vec<String>,
    stat: bool,
    fill: String,
    primary_lang: String,
    extended_langs: Vec<String>,
}

enum Event {
    SetupDone(Vec<String>),
    SetupError(String),
    Log(String),
    JobDone { ok: usize, skipped: usize, total: usize },
    JobError(String),
}

fn worker(
    model_dir: PathBuf,
    job_rx: Receiver<Job>,
    event_tx: Sender<Event>,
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
        let result = run_batch(
            &setup,
            &options,
            &job.input,
            &job.output,
            &job.exts,
            job.stat,
            |line| {
                let _ = tx.send(Event::Log(line));
            },
        );
        match result {
            Ok(r) => {
                let _ = tx.send(Event::JobDone { ok: r.ok, skipped: r.skipped, total: r.total });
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
    thread::spawn(move || worker(model_dir, job_rx, event_tx));

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([720.0, 560.0])
            .with_title("tifa 音频对齐工具"),
        ..Default::default()
    };
    eframe::run_native(
        "tifa",
        options,
        Box::new(move |cc| {
            install_cjk_font(&cc.egui_ctx);
            Ok(Box::new(App {
                job_tx,
                event_rx,
                input: String::new(),
                output: String::new(),
                custom_output: false,
                stat: false,
                fill: String::new(),
                primary_lang: "zh".to_string(),
                extended: "en".to_string(),
                ready: false,
                setup_error: None,
                running: false,
                log: Vec::new(),
                last_result: None,
            }))
        }),
    )
}

fn install_cjk_font(ctx: &egui::Context) {
    let candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyh.ttf",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/Deng.ttf",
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

struct App {
    job_tx: Sender<Job>,
    event_rx: Receiver<Event>,
    input: String,
    output: String,
    custom_output: bool,
    stat: bool,
    fill: String,
    primary_lang: String,
    extended: String,
    ready: bool,
    setup_error: Option<String>,
    running: bool,
    log: Vec<String>,
    last_result: Option<(usize, usize, usize)>,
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

    fn open_in_explorer(path: &std::path::Path) {
        #[cfg(windows)]
        {
            let _ = std::process::Command::new("explorer.exe").arg(path).spawn();
        }
        #[cfg(not(windows))]
        {
            let _ = std::process::Command::new("xdg-open").arg(path).spawn();
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Drain worker events.
        while let Ok(event) = self.event_rx.try_recv() {
            match event {
                Event::SetupDone(warnings) => {
                    self.ready = true;
                    for w in warnings {
                        self.log.push(format!("warning: {w}"));
                    }
                    self.log.push("模型加载完成,可以开始".into());
                }
                Event::SetupError(e) => {
                    self.setup_error = Some(e);
                }
                Event::Log(line) => self.log.push(line),
                Event::JobDone { ok, skipped, total } => {
                    self.running = false;
                    self.last_result = Some((ok, skipped, total));
                    self.log.push(format!("完成: {ok} 成功,{skipped} 跳过,共 {total}"));
                }
                Event::JobError(e) => {
                    self.running = false;
                    self.log.push(format!("任务出错: {e}"));
                }
            }
        }

        // Drag-and-drop onto the window.
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        if let Some(file) = dropped.first() {
            if let Some(path) = &file.path {
                self.input = path.to_string_lossy().to_string();
                self.custom_output = false;
            }
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("tifa 音频对齐工具");
            ui.add_space(8.0);

            // Input row.
            ui.horizontal(|ui| {
                ui.label("音频输入:");
                ui.add(egui::TextEdit::singleline(&mut self.input).desired_width(360.0)
                    .hint_text("音频文件或文件夹,可直接拖入窗口"));
                if ui.button("选文件").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("音频", &["wav", "flac", "mp3", "aac", "ogg", "m4a"])
                        .pick_file()
                    {
                        self.input = p.to_string_lossy().to_string();
                        self.custom_output = false;
                    }
                }
                if ui.button("选文件夹").clicked() {
                    if let Some(p) = rfd::FileDialog::new().pick_folder() {
                        self.input = p.to_string_lossy().to_string();
                        self.custom_output = false;
                    }
                }
            });
            ui.label("提示:同名歌词文件(歌名.txt 或 .lab)请放在音频旁边");

            // Output row.
            ui.horizontal(|ui| {
                ui.label("输出目录:");
                let hint = if self.custom_output { "" } else { "默认:与输入相同" };
                let mut text = if self.custom_output {
                    self.output.clone()
                } else {
                    String::new()
                };
                if ui.add(egui::TextEdit::singleline(&mut text).desired_width(300.0).hint_text(hint)).changed() {
                    self.output = text.clone();
                    self.custom_output = !text.trim().is_empty();
                }
                if ui.button("浏览").clicked() {
                    if let Some(p) = rfd::FileDialog::new().pick_folder() {
                        self.output = p.to_string_lossy().to_string();
                        self.custom_output = true;
                    }
                }
            });

            // Options row.
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.stat, "生成诊断统计 (statistics/)");
                ui.label("间隙填充:");
                ui.add(egui::TextEdit::singleline(&mut self.fill).desired_width(50.0).hint_text("空"));
            });
            ui.horizontal(|ui| {
                ui.label("主要语言:");
                egui::ComboBox::from_id_salt("primary_lang")
                    .selected_text(&self.primary_lang)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.primary_lang, "zh".to_string(), "中文 (zh)");
                        ui.selectable_value(&mut self.primary_lang, "en".to_string(), "英文 (en)");
                    });
                ui.label("其他语言:");
                ui.add(egui::TextEdit::singleline(&mut self.extended).desired_width(80.0).hint_text("en"));
            });

            ui.add_space(8.0);

            // Status + run button.
            ui.horizontal(|ui| {
                if let Some(err) = &self.setup_error {
                    ui.colored_label(egui::Color32::RED, format!("模型加载失败: {err}"));
                } else if !self.ready {
                    ui.label("正在加载模型,请稍候…");
                    ui.spinner();
                } else if self.running {
                    ui.label("对齐中…");
                    ui.spinner();
                } else {
                    ui.label("就绪");
                }

                let can_run = self.ready && !self.running && !self.input.trim().is_empty();
                if ui.add_enabled(can_run, egui::Button::new("开始对齐")).clicked() {
                    let input = PathBuf::from(self.input.trim());
                    let output = self.effective_output();
                    let exts: Vec<String> = ["wav", "flac", "mp3", "aac", "ogg"]
                        .iter().map(|s| s.to_string()).collect();
                    let extended: Vec<String> = self.extended
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                    self.running = true;
                    self.last_result = None;
                    self.log.push(format!("开始处理: {}", input.display()));
                    let _ = self.job_tx.send(Job {
                        input,
                        output,
                        exts,
                        stat: self.stat,
                        fill: self.fill.trim().to_string(),
                        primary_lang: self.primary_lang.clone(),
                        extended_langs: extended,
                    });
                }
                if self.last_result.is_some() && ui.button("打开输出文件夹").clicked() {
                    Self::open_in_explorer(&self.effective_output());
                }
            });

            ui.add_space(4.0);
            ui.separator();

            // Log pane.
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for line in &self.log {
                        ui.label(egui::RichText::new(line).monospace().size(12.0));
                    }
                });
        });

        if self.running || !self.ready {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }
}
