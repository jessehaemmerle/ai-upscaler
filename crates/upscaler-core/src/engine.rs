//! Inferenz mit ONNX Runtime: Provider-Wahl, Kachelung mit weichen
//! Übergängen, parallele Vor- und Nachbearbeitung.

use crate::setup;
use anyhow::{anyhow, bail, Context, Result};
use ort::ep;
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use rayon::prelude::*;
use std::path::Path;

/// Ein Bild mit 16 bit pro Kanal, RGB verschachtelt (wie ffmpeg `rgb48le`).
#[derive(Debug, Clone, PartialEq)]
pub struct Rgb16Frame {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u16>,
}

/// Planares Float-Bild [3,H,W] im Bereich 0..1 – das Format des Netzes.
#[derive(Debug, Clone, PartialEq)]
pub struct Planar {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

impl Planar {
    /// Umwandlung von rgb48le (parallel). Läuft im Lese-Thread, nicht auf dem GPU-Thread.
    pub fn from_rgb16(f: &Rgb16Frame) -> Planar {
        Planar { width: f.width, height: f.height, data: to_planar(f) }
    }
    /// Umwandlung nach rgb48le mit Klemmen/Runden (parallel). Läuft im Schreib-Thread.
    pub fn to_rgb16(&self) -> Rgb16Frame {
        from_planar(&self.data, self.width, self.height)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Provider {
    /// CUDA, falls die GPU-Laufzeit installiert ist, sonst CPU.
    #[default]
    Auto,
    TensorRt,
    Cuda,
    Cpu,
}

impl std::str::FromStr for Provider {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "auto" => Provider::Auto,
            "tensorrt" | "trt" => Provider::TensorRt,
            "cuda" | "gpu" => Provider::Cuda,
            "cpu" => Provider::Cpu,
            _ => bail!("unbekannter Provider „{s}“ (auto, cuda, tensorrt, cpu)"),
        })
    }
}

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub provider: Provider,
    /// Kachelgröße in Eingabepixeln; `None` = automatisch.
    pub tile: Option<u32>,
    /// Überlappung je Seite in Eingabepixeln.
    pub overlap: u32,
    pub device: i32,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self { provider: Provider::Auto, tile: None, overlap: 32, device: 0 }
    }
}

static ORT_ENV: std::sync::Mutex<Option<Environment>> = std::sync::Mutex::new(None);

/// Lädt `libonnxruntime.so` (einmal pro Prozess). Fehlschläge werden nicht
/// gespeichert: nach „GPU-Laufzeit einrichten“ klappt der nächste Versuch.
pub fn init_runtime() -> Result<Environment> {
    let mut guard = ORT_ENV.lock().map_err(|_| anyhow!("ONNX-Runtime-Zustand beschädigt"))?;
    if let Some(env) = guard.as_ref() {
        return Ok(env.clone());
    }
    let path = setup::ort_library_path()
        .ok_or_else(|| anyhow!("ONNX Runtime ist nicht installiert – bitte zuerst „ki-upscaler setup“ ausführen"))?;
    let env = ort::init_from(&path)
        .map_err(|e| anyhow!("{} konnte nicht geladen werden: {e}", path.display()))?
        .with_name("ki-upscaler")
        .build()
        .map_err(|e| anyhow!("{e}"))?;
    *guard = Some(env.clone());
    Ok(env)
}

/// Ergänzt typische GPU-Ladefehler um einen verständlichen Hinweis.
fn explain(e: anyhow::Error) -> anyhow::Error {
    let msg = format!("{e:#}");
    if msg.contains("libcuda.so") {
        e.context("NVIDIA-Treiber nicht gefunden – bitte installieren (z. B. „sudo ubuntu-drivers install“) und neu starten")
    } else if msg.contains("libcudnn") || msg.contains("libcublas") || msg.contains("libcudart") {
        e.context("CUDA-Bibliotheken fehlen – bitte „ki-upscaler setup“ erneut ausführen")
    } else if msg.contains("libnvinfer") {
        e.context("TensorRT fehlt – „ki-upscaler setup --tensorrt“ ausführen oder Provider „cuda“ wählen")
    } else {
        e
    }
}

/// Wandelt ORT-Builder-Fehler (nicht `Send`) in `anyhow` um.
fn b<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> Result<T> {
    r.map_err(|e| anyhow!("{e}"))
}

pub struct Engine {
    session: Session,
    scale: u32,
    pad_multiple: u32,
    tile: Option<u32>,
    overlap: u32,
    provider: &'static str,
}

fn build_session(env: &Environment, model: &Path, provider: Provider, device: i32) -> Result<Session> {
    let builder = b(b(Session::builder(env))?.with_optimization_level(GraphOptimizationLevel::Level3))?;
    let mut builder = match provider {
        Provider::Cpu | Provider::Auto => builder,
        Provider::Cuda => b(builder.with_execution_providers([ep::CUDA::default()
            .with_device_id(device)
            .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Exhaustive)
            .with_conv_max_workspace(true)
            .build()
            .error_on_failure()]))?,
        Provider::TensorRt => {
            let cache = crate::paths::data_dir().join("trt-cache");
            std::fs::create_dir_all(&cache)?;
            b(builder.with_execution_providers([
                ep::TensorRT::default()
                    .with_device_id(device)
                    .with_fp16(true)
                    .with_engine_cache(true)
                    .with_engine_cache_path(cache.display())
                    .with_timing_cache(true)
                    .with_timing_cache_path(cache.display())
                    .build()
                    .error_on_failure(),
                ep::CUDA::default().with_device_id(device).build(),
            ]))?
        }
    };
    b(builder.commit_from_file(model))
}

impl Engine {
    pub fn new(model: &Path, opts: &EngineOptions) -> Result<Engine> {
        let env = init_runtime()?;
        let build = |p| build_session(&env, model, p, opts.device).map_err(explain);
        let (session, provider) = match opts.provider {
            Provider::Auto if setup::installed_flavor() == Some(setup::Flavor::Cuda) => match build(Provider::Cuda) {
                Ok(s) => (s, "CUDA"),
                Err(e) => {
                    eprintln!("Warnung: CUDA nicht verfügbar ({e:#}) – rechne auf der CPU (sehr langsam).");
                    (build(Provider::Cpu)?, "CPU")
                }
            },
            Provider::Auto | Provider::Cpu => (build(Provider::Cpu)?, "CPU"),
            Provider::Cuda => (build(Provider::Cuda)?, "CUDA"),
            Provider::TensorRt => (build(Provider::TensorRt)?, "TensorRT"),
        };
        let meta = session.metadata()?;
        let scale = meta.custom("scale").and_then(|s| s.parse().ok());
        let pad_multiple = meta.custom("pad_multiple").and_then(|s| s.parse().ok()).unwrap_or(1);
        let arch = meta.custom("arch");
        drop(meta);
        let mut engine = Engine {
            session,
            scale: scale.unwrap_or(1),
            pad_multiple,
            tile: opts.tile,
            overlap: opts.overlap,
            provider,
        };
        if scale.is_none() {
            // Fremdes ONNX-Modell: Faktor durch einen Probelauf messen.
            let probe = engine.run_planar(vec![0.5; 3 * 32 * 32], 32, 32)?;
            engine.scale = (probe.1 / 32) as u32;
            if engine.scale == 0 {
                bail!("Modell liefert keine vergrößerte Ausgabe");
            }
        }
        if arch.as_deref() == Some("rrdb") {
            // RRDB braucht bei 4× sehr viel VRAM – Kacheln halten den Bedarf in
            // 12 GB. Sein Rezeptivfeld ist groß: unter 96 px Überlappung werden
            // Kachelkanten als feste Streifen sichtbar (gemessen).
            engine.tile.get_or_insert(768);
            engine.overlap = engine.overlap.max(96);
        }
        Ok(engine)
    }

    /// Vergrößerungsfaktor des Modells.
    pub fn scale(&self) -> u32 {
        self.scale
    }

    /// Aktiver Ausführungs-Provider („CUDA“, „TensorRT“, „CPU“).
    pub fn provider(&self) -> &'static str {
        self.provider
    }

    /// Führt das Netz auf einem planaren [3,h,w]-Puffer aus; gibt Daten, Höhe, Breite zurück.
    fn run_planar(&mut self, data: Vec<f32>, w: usize, h: usize) -> Result<(Vec<f32>, usize, usize)> {
        self.run_planar_into(data, w, h, Vec::new())
    }

    /// Wie `run_planar`, kopiert die Ausgabe aber in einen wiederverwendeten Puffer
    /// (spart bei 4K pro Bild ~100 MB Neuallokation samt Seitenfehlern).
    fn run_planar_into(&mut self, data: Vec<f32>, w: usize, h: usize, mut buf: Vec<f32>) -> Result<(Vec<f32>, usize, usize)> {
        let input = Tensor::from_array(([1usize, 3, h, w], data))?;
        let outputs = self.session.run(ort::inputs!["input" => input])?;
        let (shape, out) = outputs[0].try_extract_tensor::<f32>().context("Modellausgabe lesen")?;
        if shape.len() != 4 || shape[1] != 3 {
            bail!("unerwartete Ausgabeform {shape:?}");
        }
        buf.clear();
        buf.extend_from_slice(out);
        Ok((buf, shape[2] as usize, shape[3] as usize))
    }

    /// Vergrößert ein Bild um `scale()`.
    pub fn process(&mut self, frame: &Rgb16Frame) -> Result<Rgb16Frame> {
        if frame.data.len() != (frame.width * frame.height * 3) as usize {
            bail!("Bildpuffer hat falsche Größe");
        }
        Ok(self.infer(Planar::from_rgb16(frame))?.to_rgb16())
    }

    /// Reine Inferenz auf planaren Daten – das, was auf dem GPU-Thread laufen muss.
    pub fn infer(&mut self, input: Planar) -> Result<Planar> {
        self.infer_into(input, Vec::new())
    }

    /// Wie `infer`; `recycled` ist ein früherer Ausgabepuffer, der wiederverwendet wird.
    pub fn infer_into(&mut self, input: Planar, recycled: Vec<f32>) -> Result<Planar> {
        let (w, h) = (input.width as usize, input.height as usize);
        if input.data.len() != w * h * 3 {
            bail!("Bildpuffer hat falsche Größe");
        }
        let s = self.scale as usize;
        let m = self.pad_multiple.max(1) as usize;
        let tile = self.tile.map(|t| t as usize).filter(|t| *t < w.max(h));

        let out = match tile {
            // Schnellster Weg: ganzes Bild, keine Auffüllung – Puffer direkt übergeben
            None if w % m == 0 && h % m == 0 => {
                let (out, oh, ow) = self.run_planar_into(input.data, w, h, recycled)?;
                if oh != h * s || ow != w * s {
                    bail!("Modell lieferte {ow}×{oh} statt {}×{}", w * s, h * s);
                }
                out
            }
            None => self.run_region(&input.data, w, h, 0, 0, w, h)?,
            Some(t) => {
                let planar = &input.data;
                let ov = (self.overlap as usize).min(t / 4);
                let (tw, xs) = tile_layout(w, t, ov);
                let (th, ys) = tile_layout(h, t, ov);
                let (ow, oh) = (w * s, h * s);
                let mut acc = vec![0f32; 3 * ow * oh];
                let mut wsum = vec![0f32; ow * oh];
                for &y0 in &ys {
                    for &x0 in &xs {
                        let res = self.run_region(planar, w, h, x0, y0, tw, th)?;
                        let wx = ramp(x0, tw, w, ov, s);
                        let wy = ramp(y0, th, h, ov, s);
                        let (rw, rh) = (tw * s, th * s);
                        for yy in 0..rh {
                            let oy = y0 * s + yy;
                            for xx in 0..rw {
                                let ox = x0 * s + xx;
                                let wt = wx[xx] * wy[yy];
                                wsum[oy * ow + ox] += wt;
                                for c in 0..3 {
                                    acc[c * ow * oh + oy * ow + ox] += wt * res[c * rw * rh + yy * rw + xx];
                                }
                            }
                        }
                    }
                }
                acc.par_chunks_mut(ow * oh).for_each(|plane| {
                    for (v, wt) in plane.iter_mut().zip(&wsum) {
                        *v /= wt.max(1e-8);
                    }
                });
                acc
            }
        };
        Ok(Planar { width: (w * s) as u32, height: (h * s) as u32, data: out })
    }

    /// Schneidet eine Region aus (mit Randauffüllung auf `pad_multiple`),
    /// rechnet sie und gibt genau `rw*s × rh*s` Pixel planar zurück.
    #[allow(clippy::too_many_arguments)]
    fn run_region(
        &mut self,
        planar: &[f32],
        w: usize,
        h: usize,
        x0: usize,
        y0: usize,
        rw: usize,
        rh: usize,
    ) -> Result<Vec<f32>> {
        let m = self.pad_multiple.max(1) as usize;
        let (pw, ph) = (rw.div_ceil(m) * m, rh.div_ceil(m) * m);
        let mut buf = vec![0f32; 3 * pw * ph];
        buf.par_chunks_mut(pw * ph).enumerate().for_each(|(c, plane)| {
            for y in 0..ph {
                let sy = (y0 + y.min(rh - 1)).min(h - 1);
                for x in 0..pw {
                    let sx = (x0 + x.min(rw - 1)).min(w - 1);
                    plane[y * pw + x] = planar[c * w * h + sy * w + sx];
                }
            }
        });
        let (out, oh, ow) = self.run_planar(buf, pw, ph)?;
        let s = self.scale as usize;
        if oh != ph * s || ow != pw * s {
            bail!("Modell lieferte {ow}×{oh} statt {}×{}", pw * s, ph * s);
        }
        if pw == rw && ph == rh {
            return Ok(out);
        }
        let (cw, ch) = (rw * s, rh * s);
        let mut cropped = vec![0f32; 3 * cw * ch];
        for c in 0..3 {
            for y in 0..ch {
                let src = c * ow * oh + y * ow;
                let dst = c * cw * ch + y * cw;
                cropped[dst..dst + cw].copy_from_slice(&out[src..src + cw]);
            }
        }
        Ok(cropped)
    }
}

/// Gleichmäßige Kachelaufteilung einer Achse: so wenige Kacheln wie möglich
/// (höchstens `t` lang), alle gleich groß (feste Form für TensorRT), mit
/// mindestens `2*ov` Überlappung. Gibt (Kachellänge, Startpositionen) zurück.
fn tile_layout(len: usize, t: usize, ov: usize) -> (usize, Vec<usize>) {
    if t >= len {
        return (len, vec![0]);
    }
    let core = (t - 2 * ov).max(1);
    let n = (len - 2 * ov).div_ceil(core).max(2);
    let tile = (len + (n - 1) * 2 * ov).div_ceil(n).min(t);
    let starts = (0..n).map(|i| ((i * (len - tile)) as f64 / (n - 1) as f64).round() as usize).collect();
    (tile, starts)
}

/// Gewichte entlang einer Achse (Ausgabepixel). An inneren Kachelkanten wird
/// ein Rand von `ov/2` verworfen (dort fehlt dem Netz Kontext) und danach über
/// `ov` linear eingeblendet; an Bildrändern ist das Gewicht 1.
fn ramp(start: usize, t: usize, len: usize, ov: usize, s: usize) -> Vec<f32> {
    let n = t * s;
    let margin = (ov * s / 2) as f32;
    let width = (ov * s).max(1) as f32;
    let w = |d: usize| ((d as f32 + 0.5 - margin) / width).clamp(0.0, 1.0);
    (0..n)
        .map(|i| {
            let mut wt = 1f32;
            if start > 0 {
                wt = wt.min(w(i));
            }
            if start + t < len {
                wt = wt.min(w(n - 1 - i));
            }
            wt.max(1e-6)
        })
        .collect()
}

fn to_planar(f: &Rgb16Frame) -> Vec<f32> {
    let n = (f.width * f.height) as usize;
    let mut out = vec![0f32; 3 * n];
    let (r, rest) = out.split_at_mut(n);
    let (g, b) = rest.split_at_mut(n);
    const K: f32 = 1.0 / 65535.0;
    r.par_iter_mut()
        .zip(g.par_iter_mut())
        .zip(b.par_iter_mut())
        .zip(f.data.par_chunks_exact(3))
        .for_each(|(((r, g), b), px)| {
            *r = px[0] as f32 * K;
            *g = px[1] as f32 * K;
            *b = px[2] as f32 * K;
        });
    out
}

fn from_planar(p: &[f32], w: u32, h: u32) -> Rgb16Frame {
    let n = (w * h) as usize;
    let mut data = vec![0u16; 3 * n];
    let q = |v: f32| (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
    data.par_chunks_exact_mut(3).enumerate().for_each(|(i, px)| {
        px[0] = q(p[i]);
        px[1] = q(p[n + i]);
        px[2] = q(p[2 * n + i]);
    });
    Rgb16Frame { width: w, height: h, data }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_layout_is_even_and_overlapping() {
        assert_eq!(tile_layout(100, 100, 8), (100, vec![0]));
        // 1080p mit 768er-Kacheln und 96 px Überlappung: 3×2 statt 5×3 Kacheln
        let (tw, xs) = tile_layout(1920, 768, 96);
        let (th, ys) = tile_layout(1080, 768, 96);
        assert_eq!((xs.len(), ys.len()), (3, 2));
        assert!(tw <= 768 && th <= 768);
        for (t, v, len) in [(tw, &xs, 1920), (th, &ys, 1080)] {
            assert_eq!(v[0], 0);
            assert_eq!(v[v.len() - 1] + t, len);
            for pair in v.windows(2) {
                assert!(pair[0] + t >= pair[1] + 2 * 96, "Überlappung zu klein: {v:?} t={t}");
            }
        }
    }

    #[test]
    fn explains_missing_driver() {
        let e = explain(anyhow!("Failed to load library x.so with error: libcuda.so.1: cannot open shared object file"));
        assert!(format!("{e:#}").contains("NVIDIA-Treiber"), "{e:#}");
        let other = explain(anyhow!("irgendwas"));
        assert_eq!(format!("{other:#}"), "irgendwas");
    }

    #[test]
    fn planar_roundtrip_is_lossless() {
        let f = Rgb16Frame { width: 3, height: 2, data: (0..18).map(|i| i * 3000).collect() };
        assert_eq!(from_planar(&to_planar(&f), 3, 2), f);
    }
}
