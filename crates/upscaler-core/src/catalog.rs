//! Modellkatalog: Download, Prüfsummen und Konvertierungs-Cache.

use crate::models::{self, BuildOptions};
use crate::paths;
use crate::pth;
use crate::setup::{self, SetupEvent};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy)]
pub struct Weights {
    pub file: &'static str,
    /// Pfad relativ zu den Real-ESRGAN-Releases auf GitHub.
    pub url: &'static str,
    pub sha256: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct ModelInfo {
    pub id: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    /// Nativer Vergrößerungsfaktor.
    pub scale: u32,
    pub weights: Weights,
    /// Zweites Modell für die Entrausch-Interpolation (DNI).
    pub denoise_partner: Option<Weights>,
}

const BASE: &str = "https://github.com/xinntao/Real-ESRGAN/releases/download";

pub const MODELS: &[ModelInfo] = &[
    ModelInfo {
        id: "general",
        title: "Allgemein – schnell",
        description: "realesr-general-x4v3: für komprimiertes Realmaterial, Entrauschen einstellbar. Empfohlen.",
        scale: 4,
        weights: Weights {
            file: "realesr-general-x4v3.pth",
            url: "v0.2.5.0/realesr-general-x4v3.pth",
            sha256: "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
        },
        denoise_partner: Some(Weights {
            file: "realesr-general-wdn-x4v3.pth",
            url: "v0.2.5.0/realesr-general-wdn-x4v3.pth",
            sha256: "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca",
        }),
    },
    ModelInfo {
        id: "quality",
        title: "Maximale Qualität – langsam",
        description: "RealESRGAN_x4plus: stärkste Rekonstruktion, etwa 10× langsamer.",
        scale: 4,
        weights: Weights {
            file: "RealESRGAN_x4plus.pth",
            url: "v0.1.0/RealESRGAN_x4plus.pth",
            sha256: "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        },
        denoise_partner: None,
    },
    ModelInfo {
        id: "quality-x2",
        title: "Qualität 2× nativ",
        description: "RealESRGAN_x2plus: rechnet direkt 2×, schonender bei feinen Texturen.",
        scale: 2,
        weights: Weights {
            file: "RealESRGAN_x2plus.pth",
            url: "v0.2.1/RealESRGAN_x2plus.pth",
            sha256: "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
        },
        denoise_partner: None,
    },
    ModelInfo {
        id: "anime",
        title: "Anime / Zeichentrick",
        description: "realesr-animevideov3: für gezeichnetes Material, sehr schnell.",
        scale: 4,
        weights: Weights {
            file: "realesr-animevideov3.pth",
            url: "v0.2.5.0/realesr-animevideov3.pth",
            sha256: "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
        },
        denoise_partner: None,
    },
];

pub fn find(id: &str) -> Option<&'static ModelInfo> {
    MODELS.iter().find(|m| m.id == id)
}

/// Dateiname des konvertierten Modells für die gegebenen Parameter.
pub fn cache_name(id: &str, denoise: f32, opts: &BuildOptions) -> String {
    let dn = (denoise.clamp(0.0, 1.0) * 100.0).round() as u32;
    format!(
        "{id}-dn{dn:03}-{}-{}.onnx",
        if opts.fp16 { "fp16" } else { "fp32" },
        if opts.downscale2x { "down2" } else { "native" }
    )
}

/// Ein vorbereitetes, lauffähiges ONNX-Modell.
#[derive(Debug, Clone)]
pub struct PreparedModel {
    pub path: PathBuf,
    /// Tatsächlicher Faktor des ONNX-Modells (nach eventuellem Downscale).
    pub scale: u32,
}

fn ensure_weights(w: &Weights, progress: &dyn Fn(SetupEvent)) -> Result<PathBuf> {
    let path = paths::models_dir().join(w.file);
    if !path.exists() {
        progress(SetupEvent::Step(format!("Modell {} laden", w.file)));
        setup::download(&format!("{BASE}/{}", w.url), &path, Some(w.sha256), progress)?;
    }
    Ok(path)
}

/// Lädt alle Katalogmodelle herunter (für Offline-Nutzung).
pub fn download_all(progress: &dyn Fn(SetupEvent)) -> Result<()> {
    for m in MODELS {
        ensure_weights(&m.weights, progress)?;
        if let Some(p) = &m.denoise_partner {
            ensure_weights(p, progress)?;
        }
    }
    Ok(())
}

/// Wählt, ob ein 2×-Downscale angehängt wird: nur wenn das Modell mindestens
/// doppelt so stark vergrößert wie nötig (Supersampling, z. B. 4× für 1080p→4K).
pub fn wants_downscale(model_scale: u32, needed_scale: f64) -> bool {
    model_scale % 2 == 0 && (model_scale / 2) as f64 >= needed_scale - 1e-6
}

/// Bereitet ein Modell vor. `spec` ist eine Katalog-ID oder ein Pfad zu einer
/// `.pth`- bzw. `.onnx`-Datei. `denoise` (0..1) wirkt nur bei Modellen mit
/// Entrausch-Partner. `needed_scale` ist der Faktor Eingabe→Ziel.
pub fn prepare(
    spec: &str,
    denoise: f32,
    fp16: bool,
    needed_scale: f64,
    progress: &dyn Fn(SetupEvent),
) -> Result<PreparedModel> {
    let dir = paths::models_dir();
    std::fs::create_dir_all(&dir)?;

    if let Some(info) = find(spec) {
        let opts = BuildOptions { fp16, downscale2x: wants_downscale(info.scale, needed_scale) };
        let denoise = if info.denoise_partner.is_some() { denoise } else { 1.0 };
        let out = dir.join(cache_name(info.id, denoise, &opts));
        let scale = if opts.downscale2x { info.scale / 2 } else { info.scale };
        if out.exists() {
            return Ok(PreparedModel { path: out, scale });
        }
        let main = pth::load(&ensure_weights(&info.weights, progress)?)?;
        let sd = match (&info.denoise_partner, denoise < 0.999) {
            (Some(partner), true) => {
                let other = pth::load(&ensure_weights(partner, progress)?)?;
                models::interpolate(&main, &other, denoise)?
            }
            _ => main,
        };
        progress(SetupEvent::Step(format!("Modell {} konvertieren", info.id)));
        write_model(&sd, &opts, &out)?;
        return Ok(PreparedModel { path: out, scale });
    }

    let path = Path::new(spec);
    if !path.exists() {
        bail!("Modell „{spec}“ unbekannt (weder Katalog-ID noch Datei)");
    }
    match path.extension().and_then(|e| e.to_str()).map(str::to_lowercase).as_deref() {
        Some("onnx") => Ok(PreparedModel { path: path.to_path_buf(), scale: 0 }),
        Some("pth") => {
            let sd = pth::load(path)?;
            let arch = models::detect(&sd)?;
            let opts = BuildOptions { fp16, downscale2x: wants_downscale(arch.scale() as u32, needed_scale) };
            let hash = &setup::sha256_file(path)?[..16];
            let out = dir.join(cache_name(&format!("custom-{hash}"), 1.0, &opts));
            if !out.exists() {
                progress(SetupEvent::Step("Eigenes Modell konvertieren".into()));
                write_model(&sd, &opts, &out)?;
            }
            let s = arch.scale() as u32;
            Ok(PreparedModel { path: out, scale: if opts.downscale2x { s / 2 } else { s } })
        }
        _ => bail!("Modelldatei muss .pth oder .onnx sein"),
    }
}

fn write_model(sd: &pth::StateDict, opts: &BuildOptions, out: &Path) -> Result<()> {
    let arch = models::detect(sd)?;
    let bytes = models::build_onnx(sd, arch, opts)?;
    let tmp = out.with_extension("tmp");
    std::fs::write(&tmp, bytes).with_context(|| format!("{} schreiben", tmp.display()))?;
    std::fs::rename(tmp, out)?;
    Ok(())
}
