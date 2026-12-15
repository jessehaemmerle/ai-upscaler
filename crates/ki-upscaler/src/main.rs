//! ki-upscaler – Kommandozeile.

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use upscaler_core::engine::{EngineOptions, Provider};
use upscaler_core::pipeline::{self, Job, Prefilter, Progress, Stage};
use upscaler_core::presets::{self, Preset};
use upscaler_core::setup::{self, Flavor, SetupEvent, SetupOptions};
use upscaler_core::{catalog, probe};

#[derive(Parser)]
#[command(name = "ki-upscaler", version, about = "KI-Video-Upscaler: 1080p → 4K mit Real-ESRGAN (lokal, NVIDIA-GPU)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// GPU-Laufzeit (ONNX Runtime + CUDA-Bibliotheken) und Modelle herunterladen
    Setup {
        /// Nur CPU-Laufzeit (zum Testen ohne NVIDIA-GPU)
        #[arg(long)]
        cpu: bool,
        /// Zusätzlich TensorRT 10 laden (~1,5 GB, schnellste Inferenz)
        #[arg(long)]
        tensorrt: bool,
    },
    /// Verfügbare KI-Modelle anzeigen
    Models,
    /// Videoeigenschaften und geplante Zielgröße anzeigen
    Info {
        input: PathBuf,
        #[arg(long, default_value = "3840x2160", value_parser = parse_box)]
        r#box: (u32, u32),
    },
    /// Einzelbild rechnen und als PNG speichern (KI und Lanczos zum Vergleich)
    Preview {
        input: PathBuf,
        /// Zeitpunkt in Sekunden
        #[arg(long, default_value_t = 10.0)]
        at: f64,
        /// Basisname der PNG-Dateien (…-ki.png, …-lanczos.png)
        #[arg(short, long, default_value = "vorschau.png")]
        output: PathBuf,
        #[command(flatten)]
        opts: UpscaleOpts,
    },
    /// Video(s) hochskalieren
    Upscale {
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Ausgabedatei (nur bei einer Eingabe). Standard: <name>.4k.mkv
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[command(flatten)]
        opts: UpscaleOpts,
        /// Bilder pro Segment (Fortsetzen nach Abbruch)
        #[arg(long, default_value_t = 600)]
        segment: u32,
        /// Arbeitsordner nach Erfolg behalten
        #[arg(long)]
        keep_work: bool,
        /// Vorhandene Ausgabedateien überschreiben
        #[arg(long)]
        overwrite: bool,
    },
}

#[derive(Args, Clone)]
struct UpscaleOpts {
    /// Modell: general, quality, quality-x2, anime oder Pfad zu .pth/.onnx
    #[arg(short, long, default_value = "general")]
    model: String,
    /// Entrauschen in Prozent (nur Modell „general“): 0 = Korn behalten, 100 = stark glätten
    #[arg(long, default_value_t = 50, value_parser = clap::value_parser!(u8).range(0..=100))]
    denoise: u8,
    /// Qualitätsprofil: hoch, maximal, nvenc, av1, prores
    #[arg(short, long, default_value = "hoch")]
    preset: Preset,
    /// Zielbox, in die das Video eingepasst wird
    #[arg(long, default_value = "3840x2160", value_parser = parse_box)]
    r#box: (u32, u32),
    /// Blockartefakte vor dem Hochskalieren glätten
    #[arg(long)]
    deblock: bool,
    /// Zeitliches Vor-Entrauschen 0–3 (gegen Flimmern bei starkem Rauschen)
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=3))]
    pre_denoise: u8,
    /// Ausführung: auto, cuda, tensorrt, cpu
    #[arg(long, default_value = "auto")]
    provider: Provider,
    /// Kachelgröße in Pixeln (0 = automatisch); kleiner bei VRAM-Mangel
    #[arg(long, default_value_t = 0)]
    tile: u32,
    /// GPU-Nummer
    #[arg(long, default_value_t = 0)]
    device: i32,
    /// FP32 statt FP16 rechnen (langsamer, nur zur Kontrolle)
    #[arg(long)]
    fp32: bool,
}

fn parse_box(s: &str) -> Result<(u32, u32), String> {
    let (w, h) = s.split_once(['x', 'X', '×']).ok_or("Format BREITExHÖHE, z. B. 3840x2160")?;
    let w: u32 = w.trim().parse().map_err(|_| "ungültige Breite")?;
    let h: u32 = h.trim().parse().map_err(|_| "ungültige Höhe")?;
    if w < 16 || h < 16 {
        return Err("Zielbox zu klein".into());
    }
    Ok((w, h))
}

impl UpscaleOpts {
    fn job(&self, input: PathBuf, output: PathBuf) -> Job {
        let mut j = Job::new(input, output);
        j.model = self.model.clone();
        j.denoise = self.denoise as f32 / 100.0;
        j.preset = self.preset;
        j.target_box = self.r#box;
        j.prefilter = Prefilter { deblock: self.deblock, denoise: self.pre_denoise };
        j.engine = EngineOptions {
            provider: self.provider,
            tile: (self.tile > 0).then_some(self.tile),
            device: self.device,
            ..EngineOptions::default()
        };
        if self.fp32 {
            j.fp16 = Some(false);
        }
        j
    }
}

fn default_output(input: &Path, preset: Preset) -> PathBuf {
    let stem = input.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "video".into());
    input.with_file_name(format!("{stem}.4k.{}", preset.container_ext()))
}

fn fmt_time(s: f64) -> String {
    let s = s.max(0.0) as u64;
    format!("{}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
}

fn print_setup(e: SetupEvent) {
    let e = &e;
    match e {
        SetupEvent::Step(s) => eprintln!("\r\x1b[K• {s}"),
        SetupEvent::Download { name, done, total } => {
            if *total > 0 {
                eprint!("\r\x1b[K  {name}: {:>5.1} % von {} MB", *done as f64 * 100.0 / *total as f64, total >> 20);
            } else {
                eprint!("\r\x1b[K  {name}: {} MB", done >> 20);
            }
        }
    }
}

fn print_progress(p: Progress) {
    let p = &p;
    match p.stage {
        Stage::Upscaling if p.total > 0 && p.message.is_empty() => {
            let frac = (p.done as f64 / p.total as f64).min(1.0);
            let bar = 28;
            let filled = (frac * bar as f64) as usize;
            eprint!(
                "\r\x1b[K[{}{}] {:5.1} %  {}/{}  {:.2} B/s  Rest {}",
                "█".repeat(filled),
                "░".repeat(bar - filled),
                frac * 100.0,
                p.done,
                p.total,
                p.fps,
                fmt_time(p.eta_s)
            );
            let _ = std::io::stderr().flush();
        }
        _ if !p.message.is_empty() => {
            eprintln!("\r\x1b[K• {}", p.message);
            if p.resumed_from > 0 {
                eprintln!("  setze bei Bild {} fort", p.resumed_from);
            }
        }
        _ => {}
    }
}

fn cmd_info(input: &Path, target_box: (u32, u32)) -> Result<()> {
    let i = probe::probe(input)?;
    let target = presets::target_size(i.display_width, i.height, target_box.0, target_box.1);
    println!("Datei:      {}", input.display());
    println!("Auflösung:  {}×{} (Anzeige {}×{})", i.width, i.height, i.display_width, i.height);
    println!("Codec:      {} {} {}", i.codec, i.pix_fmt, i.bit_rate.map(|b| format!("{:.1} Mbit/s", b as f64 / 1e6)).unwrap_or_default());
    println!("Bildrate:   {:.3} fps, {} Bilder, {}", i.fps(), i.frames, fmt_time(i.duration));
    println!("Farbe:      Matrix {}, Primärfarben {}, Bereich {}{}", i.color.matrix, i.color.primaries, i.color.range, if i.color.hdr { " – HDR (nicht unterstützt)" } else { "" });
    println!("Spuren:     {} Ton, {} Untertitel", i.audio_streams, i.subtitle_streams);
    println!("Ziel:       {}×{}", target.0, target.1);
    Ok(())
}

fn run() -> Result<i32> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Setup { cpu, tensorrt } => {
            let flavor = if cpu { Flavor::Cpu } else { Flavor::Cuda };
            eprintln!("Installiere nach {}", upscaler_core::paths::data_dir().display());
            if flavor == Flavor::Cuda {
                eprintln!("Lädt ca. {} GB (ONNX Runtime, cuDNN, cuBLAS …). Nur der NVIDIA-Treiber muss installiert sein.", if tensorrt { "3,5" } else { "2" });
            }
            setup::install(SetupOptions { flavor, tensorrt }, &print_setup)?;
            catalog::download_all(&print_setup)?;
            eprintln!("\r\x1b[K✓ Einrichtung abgeschlossen.");
            Ok(0)
        }
        Cmd::Models => {
            for m in catalog::MODELS {
                println!("{:<12} {}×  {}\n             {}", m.id, m.scale, m.title, m.description);
            }
            println!("\nEigene Modelle: Pfad zu einer .pth (SRVGGNetCompact/RRDBNet) oder .onnx angeben.");
            Ok(0)
        }
        Cmd::Info { input, r#box } => {
            cmd_info(&input, r#box)?;
            Ok(0)
        }
        Cmd::Preview { input, at, output, opts } => {
            let job = opts.job(input, PathBuf::new());
            let r = pipeline::preview(&job, at, &print_progress)?;
            let stem = output.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "vorschau".into());
            let ki = output.with_file_name(format!("{stem}-ki.png"));
            let lz = output.with_file_name(format!("{stem}-lanczos.png"));
            pipeline::save_png(&r.upscaled, &ki)?;
            pipeline::save_png(&r.reference, &lz)?;
            eprintln!("✓ {} und {} geschrieben ({:.2} s pro Bild, {})", ki.display(), lz.display(), r.seconds, r.provider);
            Ok(0)
        }
        Cmd::Upscale { inputs, output, opts, segment, keep_work, overwrite } => {
            if output.is_some() && inputs.len() > 1 {
                bail!("-o geht nur mit einer Eingabedatei");
            }
            let outputs: Vec<PathBuf> = inputs
                .iter()
                .map(|i| output.clone().unwrap_or_else(|| default_output(i, opts.preset)))
                .collect();
            let mut seen = std::collections::HashSet::new();
            for o in &outputs {
                if !seen.insert(std::path::absolute(o)?) {
                    bail!("Mehrere Eingaben ergeben dieselbe Ausgabedatei {} – bitte einzeln mit -o umbenennen", o.display());
                }
            }
            let cancel = Arc::new(AtomicBool::new(false));
            let c = cancel.clone();
            ctrlc::set_handler(move || {
                if c.swap(true, Ordering::SeqCst) {
                    std::process::exit(130);
                }
                eprintln!("\n⏸ Abbruch angefordert – aktuelles Segment wird verworfen. Erneut starten setzt fort.");
            })
            .context("Strg+C-Handler")?;
            for (input, out) in inputs.iter().zip(outputs) {
                let mut job = opts.job(input.clone(), out.clone());
                job.segment_frames = segment;
                job.keep_work = keep_work;
                job.overwrite = overwrite;
                eprintln!("▶ {} → {}", input.display(), out.display());
                let t = std::time::Instant::now();
                match pipeline::run(&job, &print_progress, &cancel) {
                    Ok(()) => eprintln!("\r\x1b[K✓ fertig in {}", fmt_time(t.elapsed().as_secs_f64())),
                    Err(e) if pipeline::is_cancelled(&e) => {
                        eprintln!("\r\x1b[K⏸ {e}");
                        return Ok(130);
                    }
                    Err(e) => return Err(e),
                }
            }
            Ok(0)
        }
    }
}

fn main() {
    setup::ensure_library_path();
    match run() {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("\r\x1b[KFehler: {e:#}");
            std::process::exit(1);
        }
    }
}
