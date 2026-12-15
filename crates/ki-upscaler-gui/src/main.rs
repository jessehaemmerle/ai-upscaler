//! ki-upscaler-gui – Desktop-Oberfläche.

use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, TextureHandle, Vec2};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use upscaler_core::catalog;
use upscaler_core::engine::{EngineOptions, Provider, Rgb16Frame};
use upscaler_core::pipeline::{self, Job, Prefilter, PreviewResult, Progress, Stage};
use upscaler_core::presets::{self, Preset};
use upscaler_core::probe::{self, MediaInfo};
use upscaler_core::setup::{self, Flavor, SetupEvent, SetupOptions};

// Projektionsraum-Palette
const BG: Color32 = Color32::from_rgb(0x1E, 0x24, 0x2A);
const PANEL: Color32 = Color32::from_rgb(0x26, 0x2E, 0x35);
const FIELD: Color32 = Color32::from_rgb(0x30, 0x39, 0x41);
const TEXT: Color32 = Color32::from_rgb(0xE4, 0xE8, 0xEB);
const MUTED: Color32 = Color32::from_rgb(0x8E, 0x99, 0xA4);
const ACCENT: Color32 = Color32::from_rgb(0xE3, 0xC0, 0x4D);
const ERROR: Color32 = Color32::from_rgb(0xE8, 0x7B, 0x6E);

enum Msg {
    Progress(Progress),
    Setup(SetupEvent),
    Preview(Result<PreviewResult, String>),
    Finished(Result<(), String>),
    Cancelled,
}

#[derive(PartialEq, Clone, Copy)]
enum Task {
    Setup,
    Preview,
    Upscale,
}

struct Worker {
    task: Task,
    rx: Receiver<Msg>,
    cancel: Arc<AtomicBool>,
}

struct Comparison {
    reference: TextureHandle,
    upscaled: TextureHandle,
    size: [usize; 2],
    note: String,
}

struct App {
    input: Option<PathBuf>,
    info: Option<MediaInfo>,
    output: String,
    model: usize,
    denoise: f32,
    deblock: bool,
    pre_denoise: u8,
    preset: Preset,
    provider: Provider,
    preview_at: f64,
    overwrite: bool,
    comparison: Option<Comparison>,
    split: f32,
    zoom: bool,
    focus: Vec2,
    drag_split: bool,
    worker: Option<Worker>,
    progress: Option<Progress>,
    status: String,
    error: Option<String>,
    runtime: Option<Flavor>,
    restart_needed: bool,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> App {
        style(&cc.egui_ctx);
        let mut app = App {
            input: None,
            info: None,
            output: String::new(),
            model: 0,
            denoise: 50.0,
            deblock: false,
            pre_denoise: 0,
            preset: Preset::Hoch,
            provider: Provider::Auto,
            preview_at: 10.0,
            overwrite: false,
            comparison: None,
            split: 0.5,
            zoom: false,
            focus: Vec2::splat(0.5),
            drag_split: false,
            worker: None,
            progress: None,
            status: String::new(),
            error: None,
            runtime: setup::installed_flavor(),
            restart_needed: false,
        };
        if let Some(arg) = std::env::args_os().nth(1) {
            app.open(PathBuf::from(arg));
        }
        app
    }

    fn open(&mut self, path: PathBuf) {
        self.comparison = None;
        self.error = None;
        match probe::probe(&path) {
            Ok(info) => {
                self.preview_at = (info.duration * 0.3).min(60.0);
                self.output = default_output(&path, self.preset).to_string_lossy().into_owned();
                self.info = Some(info);
                self.input = Some(path);
            }
            Err(e) => {
                self.error = Some(format!("{e:#}"));
                self.info = None;
                self.input = None;
            }
        }
    }

    fn job(&self) -> Option<Job> {
        let input = self.input.clone()?;
        let mut j = Job::new(input, PathBuf::from(&self.output));
        j.model = catalog::MODELS[self.model].id.to_string();
        j.denoise = self.denoise / 100.0;
        j.preset = self.preset;
        j.prefilter = Prefilter { deblock: self.deblock, denoise: self.pre_denoise };
        j.engine = EngineOptions { provider: self.provider, ..EngineOptions::default() };
        j.overwrite = self.overwrite;
        Some(j)
    }

    fn spawn(&mut self, task: Task, ctx: &egui::Context, f: impl FnOnce(&Sender<Msg>, &AtomicBool) + Send + 'static) {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let c = cancel.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let tx2 = tx.clone();
            f(&tx2, &c);
            ctx.request_repaint();
        });
        self.error = None;
        self.progress = None;
        self.worker = Some(Worker { task, rx, cancel });
    }

    fn start_setup(&mut self, ctx: &egui::Context) {
        let ctx2 = ctx.clone();
        self.spawn(Task::Setup, ctx, move |tx, _| {
            let send = |e: SetupEvent| {
                let _ = tx.send(Msg::Setup(e));
                ctx2.request_repaint();
            };
            let res = setup::install(SetupOptions { flavor: Flavor::Cuda, tensorrt: false }, &send)
                .and_then(|_| catalog::download_all(&send));
            let _ = tx.send(Msg::Finished(res.map_err(|e| format!("{e:#}"))));
        });
        self.status = "GPU-Laufzeit wird eingerichtet".into();
    }

    fn start_preview(&mut self, ctx: &egui::Context) {
        let Some(job) = self.job() else { return };
        let at = self.preview_at;
        let ctx2 = ctx.clone();
        self.spawn(Task::Preview, ctx, move |tx, _| {
            let send = |p: Progress| {
                let _ = tx.send(Msg::Progress(p));
                ctx2.request_repaint();
            };
            let res = pipeline::preview(&job, at, &send).map_err(|e| format!("{e:#}"));
            let _ = tx.send(Msg::Preview(res));
        });
        self.status = "Vorschau wird gerechnet".into();
    }

    fn start_upscale(&mut self, ctx: &egui::Context) {
        let Some(job) = self.job() else { return };
        let ctx2 = ctx.clone();
        self.spawn(Task::Upscale, ctx, move |tx, cancel| {
            let send = |p: Progress| {
                let _ = tx.send(Msg::Progress(p));
                ctx2.request_repaint();
            };
            match pipeline::run(&job, &send, cancel) {
                Err(e) if pipeline::is_cancelled(&e) => {
                    let _ = tx.send(Msg::Cancelled);
                }
                res => {
                    let _ = tx.send(Msg::Finished(res.map_err(|e| format!("{e:#}"))));
                }
            }
        });
        self.status = "Hochskalieren läuft".into();
    }

    fn poll(&mut self, ctx: &egui::Context) {
        let Some(w) = &self.worker else { return };
        let task = w.task;
        let mut done = false;
        while let Ok(msg) = w.rx.try_recv() {
            match msg {
                Msg::Progress(p) => {
                    if !p.message.is_empty() {
                        self.status = p.message.clone();
                    }
                    self.progress = Some(p);
                }
                Msg::Setup(SetupEvent::Step(s)) => self.status = s,
                Msg::Setup(SetupEvent::Download { name, done, total }) => {
                    self.status = if total > 0 {
                        format!("{name}: {:.0} % von {} MB", done as f64 * 100.0 / total as f64, total >> 20)
                    } else {
                        format!("{name}: {} MB", done >> 20)
                    };
                }
                Msg::Preview(Ok(r)) => {
                    self.comparison = Some(Comparison {
                        reference: ctx.load_texture("lanczos", to_color_image(&r.reference), egui::TextureOptions::LINEAR),
                        upscaled: ctx.load_texture("ki", to_color_image(&r.upscaled), egui::TextureOptions::LINEAR),
                        size: [r.upscaled.width as usize, r.upscaled.height as usize],
                        note: format!("{:.2} s pro Bild auf {}", r.seconds, r.provider),
                    });
                    self.status = "Vorschau fertig. Teiler ziehen zum Vergleichen.".into();
                    done = true;
                }
                Msg::Preview(Err(e)) => {
                    self.error = Some(e);
                    self.status.clear();
                    done = true;
                }
                Msg::Finished(Ok(())) => {
                    self.status = match task {
                        Task::Setup => {
                            self.restart_needed = true;
                            "GPU-Laufzeit eingerichtet. Bitte die App neu starten.".into()
                        }
                        _ => format!("Fertig: {}", self.output),
                    };
                    self.runtime = setup::installed_flavor();
                    done = true;
                }
                Msg::Finished(Err(e)) => {
                    self.error = Some(e);
                    self.status.clear();
                    done = true;
                }
                Msg::Cancelled => {
                    self.status = "Abgebrochen. Erneut starten setzt beim letzten fertigen Abschnitt fort.".into();
                    done = true;
                }
            }
        }
        if done {
            self.worker = None;
        }
    }

    fn busy(&self) -> bool {
        self.worker.is_some()
    }
}

fn default_output(input: &Path, preset: Preset) -> PathBuf {
    let stem = input.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "video".into());
    input.with_file_name(format!("{stem}.4k.{}", preset.container_ext()))
}

fn to_color_image(f: &Rgb16Frame) -> egui::ColorImage {
    let rgb: Vec<u8> = f.data.iter().map(|v| (v >> 8) as u8).collect();
    egui::ColorImage::from_rgb([f.width as usize, f.height as usize], &rgb)
}

fn fmt_time(s: f64) -> String {
    let s = s.max(0.0) as u64;
    format!("{}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
}

fn style(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = PANEL;
    v.window_fill = PANEL;
    v.extreme_bg_color = FIELD;
    v.faint_bg_color = FIELD;
    v.override_text_color = Some(TEXT);
    v.selection.bg_fill = ACCENT.linear_multiply(0.45);
    v.selection.stroke = Stroke::new(1.0, ACCENT);
    v.hyperlink_color = ACCENT;
    for w in [&mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open] {
        w.corner_radius = CornerRadius::same(4);
    }
    v.widgets.inactive.weak_bg_fill = FIELD;
    v.widgets.inactive.bg_fill = FIELD;
    ctx.set_theme(egui::Theme::Dark);
    ctx.set_visuals_of(egui::Theme::Dark, v);
    ctx.all_styles_mut(|s| {
        s.spacing.item_spacing = Vec2::new(8.0, 8.0);
        s.spacing.button_padding = Vec2::new(12.0, 6.0);
        s.spacing.slider_width = 210.0;
    });
}

fn heading(ui: &mut egui::Ui, text: &str) {
    ui.add_space(6.0);
    ui.label(RichText::new(text).size(15.0).strong());
}

fn hint(ui: &mut egui::Ui, text: &str) {
    ui.label(RichText::new(text).size(12.5).color(MUTED));
}

fn primary(ui: &mut egui::Ui, text: &str, enabled: bool) -> egui::Response {
    let b = egui::Button::new(RichText::new(text).size(15.0).strong().color(if enabled { BG } else { MUTED }))
        .fill(if enabled { ACCENT } else { FIELD })
        .min_size(Vec2::new(ui.available_width(), 38.0));
    ui.add_enabled(enabled, b)
}

impl eframe::App for App {
    fn ui(&mut self, root: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = &root.ctx().clone();
        self.poll(ctx);

        // Datei per Drag & Drop
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        if let Some(p) = dropped.into_iter().next() {
            if !self.busy() {
                self.open(p);
            }
        }

        egui::Panel::right("einstellungen").exact_size(330.0).resizable(false).frame(egui::Frame::new().fill(PANEL).inner_margin(16.0)).show(root, |ui| {
            self.settings(ui, ctx);
        });

        egui::Panel::bottom("status").resizable(false).frame(egui::Frame::new().fill(PANEL).inner_margin(egui::Margin::symmetric(16, 10))).show(root, |ui| {
            self.status_bar(ui);
        });

        egui::CentralPanel::default().frame(egui::Frame::new().fill(BG).inner_margin(16.0)).show(root, |ui| {
            self.viewer(ui, ctx);
        });
    }
}

impl App {
    fn settings(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let busy = self.busy();
        egui::ScrollArea::vertical().show(ui, |ui| {
            if self.restart_needed {
                egui::Frame::new().fill(FIELD).corner_radius(6).inner_margin(12.0).show(ui, |ui| {
                    ui.label(RichText::new("GPU-Laufzeit ist eingerichtet").strong());
                    hint(ui, "Damit die App die neuen NVIDIA-Bibliotheken findet, muss sie einmal neu starten.");
                    if ui.add_enabled(!busy, egui::Button::new("Jetzt neu starten")).clicked() {
                        let e = setup::restart_with_runtime();
                        self.error = Some(format!("Neustart fehlgeschlagen: {e}"));
                    }
                });
            } else if self.runtime != Some(Flavor::Cuda) {
                egui::Frame::new().fill(FIELD).corner_radius(6).inner_margin(12.0).show(ui, |ui| {
                    ui.label(RichText::new("GPU-Laufzeit fehlt").strong());
                    hint(ui, "Lädt ONNX Runtime und die NVIDIA-Bibliotheken (ca. 2 GB) einmalig herunter. Nötig ist nur der NVIDIA-Treiber.");
                    if ui.add_enabled(!busy, egui::Button::new("GPU-Laufzeit einrichten")).clicked() {
                        self.start_setup(ctx);
                    }
                });
            }

            heading(ui, "KI-Modell");
            let before = self.model;
            egui::ComboBox::from_id_salt("modell")
                .width(ui.available_width())
                .selected_text(catalog::MODELS[self.model].title)
                .show_ui(ui, |ui| {
                    for (i, m) in catalog::MODELS.iter().enumerate() {
                        ui.selectable_value(&mut self.model, i, m.title);
                    }
                });
            if before != self.model {
                self.comparison = None;
            }
            hint(ui, catalog::MODELS[self.model].description);

            if catalog::MODELS[self.model].denoise_partner.is_some() {
                heading(ui, "Entrauschen");
                ui.add(egui::Slider::new(&mut self.denoise, 0.0..=100.0).step_by(5.0).fixed_decimals(0).suffix(" %"));
                hint(ui, "Niedrig behält Filmkorn, hoch glättet Kompressionsrauschen.");
            }

            heading(ui, "Vorfilter");
            ui.checkbox(&mut self.deblock, "Blockartefakte glätten");
            ui.horizontal(|ui| {
                ui.label("Zeitliches Entrauschen");
                egui::ComboBox::from_id_salt("vorentrauschen")
                    .selected_text(["Aus", "Leicht", "Mittel", "Stark"][self.pre_denoise as usize])
                    .show_ui(ui, |ui| {
                        for (i, n) in ["Aus", "Leicht", "Mittel", "Stark"].iter().enumerate() {
                            ui.selectable_value(&mut self.pre_denoise, i as u8, *n);
                        }
                    });
            });

            heading(ui, "Qualität");
            let before = self.preset;
            egui::ComboBox::from_id_salt("profil")
                .width(ui.available_width())
                .selected_text(self.preset.title())
                .show_ui(ui, |ui| {
                    for p in presets::ALL {
                        ui.selectable_value(&mut self.preset, p, p.title());
                    }
                });
            if before != self.preset {
                if let Some(input) = &self.input {
                    self.output = default_output(input, self.preset).to_string_lossy().into_owned();
                }
            }

            heading(ui, "Ausführung");
            egui::ComboBox::from_id_salt("provider")
                .selected_text(match self.provider {
                    Provider::Auto => "Automatisch (GPU, sonst CPU)",
                    Provider::Cuda => "NVIDIA CUDA",
                    Provider::TensorRt => "NVIDIA TensorRT",
                    Provider::Cpu => "Nur CPU (sehr langsam)",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.provider, Provider::Auto, "Automatisch (GPU, sonst CPU)");
                    ui.selectable_value(&mut self.provider, Provider::Cuda, "NVIDIA CUDA");
                    ui.selectable_value(&mut self.provider, Provider::TensorRt, "NVIDIA TensorRT");
                    ui.selectable_value(&mut self.provider, Provider::Cpu, "Nur CPU (sehr langsam)");
                });

            heading(ui, "Speichern unter");
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut self.output).desired_width(ui.available_width() - 80.0));
                if ui.add_enabled(self.input.is_some(), egui::Button::new("Ändern")).clicked() {
                    let mut d = rfd::FileDialog::new().set_file_name(
                        Path::new(&self.output).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                    );
                    if let Some(dir) = Path::new(&self.output).parent() {
                        d = d.set_directory(dir);
                    }
                    if let Some(p) = d.save_file() {
                        self.output = p.to_string_lossy().into_owned();
                    }
                }
            });

            if Path::new(&self.output).exists() {
                ui.checkbox(&mut self.overwrite, "Vorhandene Datei überschreiben");
            }

            ui.add_space(14.0);
            let ready = self.input.is_some() && !busy && !self.output.is_empty();
            if self.worker.as_ref().map(|w| w.task) == Some(Task::Upscale) {
                let b = egui::Button::new(RichText::new("Abbrechen").size(15.0)).min_size(Vec2::new(ui.available_width(), 38.0));
                if ui.add(b).clicked() {
                    if let Some(w) = &self.worker {
                        w.cancel.store(true, Ordering::SeqCst);
                    }
                    self.status = "Wird abgebrochen".into();
                }
            } else if primary(ui, "Hochskalieren", ready).clicked() {
                self.start_upscale(ctx);
            }
            if let Some(info) = &self.info {
                let t = presets::target_size(info.display_width, info.height, 3840, 2160);
                hint(ui, &format!("{}×{} wird zu {}×{}. Abgebrochene Läufe setzen beim nächsten Start fort.", info.width, info.height, t.0, t.1));
            }
        });
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        if let Some(e) = &self.error {
            ui.label(RichText::new(e).color(ERROR));
            return;
        }
        match &self.progress {
            Some(p) if p.stage == Stage::Upscaling && p.total > 0 && self.busy() => {
                let frac = (p.done as f32 / p.total as f32).min(1.0);
                ui.add(egui::ProgressBar::new(frac).fill(ACCENT).desired_height(10.0));
                ui.horizontal(|ui| {
                    ui.label(format!("Bild {} von {}", p.done, p.total));
                    ui.separator();
                    ui.label(format!("{:.2} Bilder/s", p.fps));
                    ui.separator();
                    ui.label(format!("noch etwa {}", fmt_time(p.eta_s)));
                    if p.resumed_from > 0 {
                        ui.separator();
                        ui.label(RichText::new(format!("fortgesetzt ab Bild {}", p.resumed_from)).color(MUTED));
                    }
                });
            }
            _ => {
                ui.horizontal(|ui| {
                    if self.busy() {
                        ui.spinner();
                    }
                    ui.label(if self.status.is_empty() { "Bereit" } else { &self.status });
                });
            }
        }
    }

    fn viewer(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let busy = self.busy();
        ui.horizontal(|ui| {
            if ui.add_enabled(!busy, egui::Button::new(RichText::new("Video öffnen").strong())).clicked() {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter("Video", &["mkv", "mp4", "mov", "avi", "webm", "ts", "m2ts", "m4v", "wmv", "flv", "mpg", "mpeg"])
                    .pick_file()
                {
                    self.open(p);
                }
            }
            if let (Some(p), Some(i)) = (&self.input, &self.info) {
                ui.label(RichText::new(p.file_name().unwrap_or_default().to_string_lossy()).strong());
                let rate = i.bit_rate.map(|b| format!(", {:.1} Mbit/s", b as f64 / 1e6)).unwrap_or_default();
                hint(ui, &format!("{}×{}, {:.3} fps, {}, {}{}", i.width, i.height, i.fps(), fmt_time(i.duration), i.codec, rate));
            }
        });
        ui.add_space(8.0);

        let Some(info) = self.info.clone() else {
            ui.centered_and_justified(|ui| {
                ui.label(RichText::new("Video hierher ziehen oder „Video öffnen“ wählen").size(18.0).color(MUTED));
            });
            return;
        };

        ui.horizontal(|ui| {
            ui.label("Zeitpunkt");
            ui.add(egui::Slider::new(&mut self.preview_at, 0.0..=info.duration.max(0.1)).custom_formatter(|v, _| fmt_time(v)));
            if ui.add_enabled(!busy, egui::Button::new("Vorschau rechnen")).clicked() {
                self.start_preview(ctx);
            }
            ui.checkbox(&mut self.zoom, "100 %");
        });
        ui.add_space(6.0);

        let avail = ui.available_size();
        let Some(cmp) = &self.comparison else {
            let (rect, _) = ui.allocate_exact_size(avail, Sense::hover());
            ui.painter().rect_filled(rect, 6, PANEL);
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Vorschau rechnen, um KI und klassische Vergrößerung zu vergleichen",
                egui::FontId::proportional(15.0),
                MUTED,
            );
            return;
        };

        let img = Vec2::new(cmp.size[0] as f32, cmp.size[1] as f32);
        let fit = (avail.x / img.x).min((avail.y - 22.0) / img.y);
        let view = img * fit;
        let (outer, resp) = ui.allocate_exact_size(Vec2::new(avail.x, view.y), Sense::click_and_drag());
        let rect = Rect::from_center_size(Pos2::new(outer.center().x, outer.center().y), view);

        // sichtbarer Bildausschnitt (UV) – eingepasst oder 1:1 um den Fokus
        let uv = if self.zoom {
            let ppp = ctx.pixels_per_point();
            let span = Vec2::new((view.x * ppp / img.x).min(1.0), (view.y * ppp / img.y).min(1.0));
            let c = Vec2::new(
                self.focus.x.clamp(span.x / 2.0, 1.0 - span.x / 2.0),
                self.focus.y.clamp(span.y / 2.0, 1.0 - span.y / 2.0),
            );
            Rect::from_center_size(Pos2::new(c.x, c.y), span)
        } else {
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0))
        };

        let split_x = rect.left() + rect.width() * self.split;
        if resp.drag_started() {
            self.drag_split = resp.interact_pointer_pos().map(|p| (p.x - split_x).abs() < 14.0 || !self.zoom).unwrap_or(false);
        }
        if resp.dragged() {
            if self.drag_split {
                if let Some(p) = resp.interact_pointer_pos() {
                    self.split = ((p.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
                }
            } else {
                let d = resp.drag_delta();
                self.focus -= Vec2::new(d.x / rect.width() * uv.width(), d.y / rect.height() * uv.height());
                self.focus = self.focus.clamp(Vec2::ZERO, Vec2::splat(1.0));
            }
        }
        if resp.clicked() && !self.zoom {
            if let Some(p) = resp.interact_pointer_pos() {
                self.split = ((p.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
            }
        }

        let painter = ui.painter_at(outer);
        painter.image(cmp.reference.id(), rect, uv, Color32::WHITE);
        let right = Rect::from_min_max(Pos2::new(split_x, rect.top()), rect.max);
        painter.with_clip_rect(right).image(cmp.upscaled.id(), rect, uv, Color32::WHITE);
        painter.line_segment([Pos2::new(split_x, rect.top()), Pos2::new(split_x, rect.bottom())], Stroke::new(2.0, ACCENT));
        painter.circle_filled(Pos2::new(split_x, rect.center().y), 7.0, ACCENT);
        let tag = |pos: Pos2, align: egui::Align2, text: &str| {
            let r = painter.text(pos, align, text, egui::FontId::proportional(13.0), TEXT);
            painter.rect_filled(r.expand(5.0), 4, Color32::from_black_alpha(150));
            painter.text(pos, align, text, egui::FontId::proportional(13.0), TEXT);
        };
        tag(rect.left_top() + Vec2::new(12.0, 12.0), egui::Align2::LEFT_TOP, "Klassisch (Lanczos)");
        tag(rect.right_top() + Vec2::new(-12.0, 12.0), egui::Align2::RIGHT_TOP, "KI");
        ui.vertical_centered(|ui| hint(ui, &format!("{}×{}. {}. Teiler ziehen; bei 100 % das Bild ziehen zum Verschieben.", cmp.size[0], cmp.size[1], cmp.note)));
        if resp.hovered() {
            ctx.set_cursor_icon(if self.zoom { egui::CursorIcon::Grab } else { egui::CursorIcon::ResizeHorizontal });
        }
    }
}

fn main() -> eframe::Result {
    setup::ensure_library_path();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("KI-Upscaler")
            .with_app_id("ki-upscaler")
            .with_inner_size([1360.0, 860.0])
            .with_min_inner_size([960.0, 640.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native("KI-Upscaler", options, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}
