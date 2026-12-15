//! Netzarchitekturen (Real-ESRGAN) als ONNX-Graphen.
//!
//! * `Compact` = SRVGGNetCompact (realesr-general-x4v3, realesr-animevideov3,
//!   viele OpenModelDB-„Compact“-Modelle)
//! * `Rrdb` = RRDBNet (RealESRGAN_x4plus, RealESRGAN_x2plus, ESRGAN-Varianten)

use crate::onnx::{Attr, Dim, GraphBuilder, FLOAT, FLOAT16};
use crate::pth::{StateDict, Tensor};
use anyhow::{anyhow, bail, ensure, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    Compact { num_feat: usize, num_conv: usize, upscale: usize },
    Rrdb { num_feat: usize, num_block: usize, num_grow: usize, scale: usize },
}

impl Arch {
    pub fn scale(&self) -> usize {
        match self {
            Arch::Compact { upscale, .. } => *upscale,
            Arch::Rrdb { scale, .. } => *scale,
        }
    }
    /// Eingabeseiten müssen durch diesen Wert teilbar sein.
    pub fn pad_multiple(&self) -> usize {
        match self {
            Arch::Compact { .. } => 1,
            Arch::Rrdb { scale, .. } => 4 / scale.min(&4),
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Arch::Compact { .. } => "compact",
            Arch::Rrdb { .. } => "rrdb",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BuildOptions {
    /// Gewichte und Rechnung in FP16 (Ein-/Ausgang bleiben FP32).
    pub fp16: bool,
    /// Ergebnis mit antialiasing-Lanczos-3 um Faktor 2 verkleinern (auf der GPU).
    pub downscale2x: bool,
}

fn get<'a>(sd: &'a StateDict, k: &str) -> Result<&'a Tensor> {
    sd.get(k).ok_or_else(|| anyhow!("Gewicht {k} fehlt"))
}

/// Erkennt die Architektur anhand der Gewichtsnamen und -formen.
pub fn detect(sd: &StateDict) -> Result<Arch> {
    if let Some(first) = sd.get("conv_first.weight") {
        let num_feat = first.shape[0];
        let in_ch = first.shape[1];
        let scale = match in_ch {
            3 => 4,
            12 => 2,
            48 => 1,
            _ => bail!("RRDBNet mit {in_ch} Eingangskanälen nicht unterstützt"),
        };
        let num_block = (0..)
            .take_while(|i| sd.contains_key(&format!("body.{i}.rdb1.conv1.weight")))
            .count();
        ensure!(num_block > 0, "RRDBNet ohne Blöcke");
        let num_grow = get(sd, "body.0.rdb1.conv1.weight")?.shape[0];
        return Ok(Arch::Rrdb { num_feat, num_block, num_grow, scale });
    }
    if let (Some(c0), Some(a0)) = (sd.get("body.0.weight"), sd.get("body.1.weight")) {
        ensure!(c0.shape.len() == 4 && a0.shape.len() == 1, "unbekannte Compact-Variante");
        ensure!(c0.shape[1] == 3, "nur RGB-Modelle werden unterstützt");
        let last = (0..)
            .take_while(|i| sd.contains_key(&format!("body.{i}.weight")))
            .last()
            .unwrap_or(0);
        ensure!(last >= 2 && last % 2 == 0, "unerwartete Compact-Struktur");
        let out_ch = get(sd, &format!("body.{last}.weight"))?.shape[0];
        let upscale = ((out_ch / 3) as f64).sqrt().round() as usize;
        ensure!(upscale * upscale * 3 == out_ch, "Skalierungsfaktor nicht bestimmbar");
        return Ok(Arch::Compact { num_feat: c0.shape[0], num_conv: (last - 2) / 2, upscale });
    }
    bail!("Modellarchitektur nicht erkannt (unterstützt: SRVGGNetCompact, RRDBNet)")
}

/// Netzwerk-Interpolation (DNI): `alpha * a + (1 - alpha) * b`.
pub fn interpolate(a: &StateDict, b: &StateDict, alpha: f32) -> Result<StateDict> {
    ensure!(a.len() == b.len(), "Modelle haben unterschiedlich viele Gewichte");
    let mut out = StateDict::new();
    for (k, ta) in a {
        let tb = b.get(k).ok_or_else(|| anyhow!("Gewicht {k} fehlt im zweiten Modell"))?;
        ensure!(ta.shape == tb.shape, "Form von {k} unterscheidet sich");
        let data = ta.data.iter().zip(&tb.data).map(|(x, y)| alpha * x + (1.0 - alpha) * y).collect();
        out.insert(k.clone(), Tensor { shape: ta.shape.clone(), data });
    }
    Ok(out)
}

/// 12-Tap-Kern für Lanczos-3-Verkleinerung um Faktor 2 (Ausgabepixel i liegt
/// bei Eingabekoordinate 2i+0.5; Taps an 2i-5 … 2i+6).
pub fn lanczos3_down2_kernel() -> [f32; 12] {
    fn sinc(x: f64) -> f64 {
        if x.abs() < 1e-12 {
            1.0
        } else {
            let p = std::f64::consts::PI * x;
            p.sin() / p
        }
    }
    let mut k = [0f64; 12];
    for (j, w) in k.iter_mut().enumerate() {
        let d = (j as f64 - 5.5) / 2.0;
        *w = if d.abs() < 3.0 { sinc(d) * sinc(d / 3.0) } else { 0.0 };
    }
    let s: f64 = k.iter().sum();
    k.map(|v| (v / s) as f32)
}

struct Ctx<'a> {
    g: GraphBuilder,
    sd: &'a StateDict,
    fp16: bool,
}

impl Ctx<'_> {
    fn conv(&mut self, x: &str, prefix: &str, pad: i64) -> Result<String> {
        let w = get(self.sd, &format!("{prefix}.weight"))?;
        let k = w.shape[2] as i64;
        let wn = self.g.init_f32(&format!("{prefix}.weight"), &w.shape, &w.data, self.fp16);
        let mut inputs = vec![x.to_string(), wn];
        if let Some(b) = self.sd.get(&format!("{prefix}.bias")) {
            inputs.push(self.g.init_f32(&format!("{prefix}.bias"), &b.shape, &b.data, self.fp16));
        }
        let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
        Ok(self.g.node(
            "Conv",
            &refs,
            &[("kernel_shape", Attr::Ints(vec![k, k])), ("pads", Attr::Ints(vec![pad; 4]))],
        ))
    }

    fn prelu(&mut self, x: &str, prefix: &str) -> Result<String> {
        let w = get(self.sd, &format!("{prefix}.weight"))?;
        let n = self.g.init_f32(&format!("{prefix}.weight"), &[w.shape[0], 1, 1], &w.data, self.fp16);
        Ok(self.g.node("PRelu", &[x, &n], &[]))
    }

    fn lrelu(&mut self, x: &str) -> String {
        self.g.node("LeakyRelu", &[x], &[("alpha", Attr::Float(0.2))])
    }

    fn scalar(&mut self, v: f32) -> String {
        let name = self.g.fresh("const");
        self.g.init_f32(&name, &[], &[v], self.fp16)
    }

    fn upsample_nearest(&mut self, x: &str, s: usize) -> String {
        let name = self.g.fresh("scales");
        let scales = self.g.init_f32(&name, &[4], &[1.0, 1.0, s as f32, s as f32], false);
        self.g.node(
            "Resize",
            &[x, "", &scales],
            &[
                ("mode", Attr::Str("nearest".into())),
                ("coordinate_transformation_mode", Attr::Str("asymmetric".into())),
                ("nearest_mode", Attr::Str("floor".into())),
            ],
        )
    }

    fn compact(&mut self, x: &str, num_conv: usize, upscale: usize) -> Result<String> {
        let mut h = self.conv(x, "body.0", 1)?;
        h = self.prelu(&h, "body.1")?;
        for i in 0..num_conv {
            h = self.conv(&h, &format!("body.{}", 2 + 2 * i), 1)?;
            h = self.prelu(&h, &format!("body.{}", 3 + 2 * i))?;
        }
        h = self.conv(&h, &format!("body.{}", 2 + 2 * num_conv), 1)?;
        let up = self.g.node(
            "DepthToSpace",
            &[&h],
            &[("blocksize", Attr::Int(upscale as i64)), ("mode", Attr::Str("CRD".into()))],
        );
        let base = self.upsample_nearest(x, upscale);
        Ok(self.g.node("Add", &[&up, &base], &[]))
    }

    fn rdb(&mut self, x: &str, prefix: &str, beta: &str) -> Result<String> {
        let mut feats = vec![x.to_string()];
        for i in 1..=5 {
            let inp = if feats.len() == 1 {
                feats[0].clone()
            } else {
                let refs: Vec<&str> = feats.iter().map(String::as_str).collect();
                self.g.node("Concat", &refs, &[("axis", Attr::Int(1))])
            };
            let c = self.conv(&inp, &format!("{prefix}.conv{i}"), 1)?;
            if i < 5 {
                feats.push(self.lrelu(&c));
            } else {
                let scaled = self.g.node("Mul", &[&c, beta], &[]);
                return Ok(self.g.node("Add", &[&scaled, x], &[]));
            }
        }
        unreachable!()
    }

    fn rrdbnet(&mut self, x: &str, num_block: usize, scale: usize) -> Result<String> {
        let beta = self.scalar(0.2);
        let mut feat = x.to_string();
        if scale < 4 {
            // pixel_unshuffle als Faltung mit One-Hot-Gewichten (PyTorch-Kanalreihenfolge)
            let f = 4 / scale;
            let mut w = vec![0f32; 3 * f * f * 3 * f * f];
            for c in 0..3 {
                for by in 0..f {
                    for bx in 0..f {
                        let oc = c * f * f + by * f + bx;
                        w[((oc * 3 + c) * f + by) * f + bx] = 1.0;
                    }
                }
            }
            let wn = self.g.init_f32("unshuffle.weight", &[3 * f * f, 3, f, f], &w, self.fp16);
            let fi = f as i64;
            feat = self.g.node(
                "Conv",
                &[&feat, &wn],
                &[("kernel_shape", Attr::Ints(vec![fi, fi])), ("strides", Attr::Ints(vec![fi, fi]))],
            );
        }
        let first = self.conv(&feat, "conv_first", 1)?;
        let mut h = first.clone();
        for b in 0..num_block {
            let inp = h.clone();
            for r in 1..=3 {
                h = self.rdb(&h, &format!("body.{b}.rdb{r}"), &beta)?;
            }
            let scaled = self.g.node("Mul", &[&h, &beta], &[]);
            h = self.g.node("Add", &[&scaled, &inp], &[]);
        }
        let body = self.conv(&h, "conv_body", 1)?;
        let mut f = self.g.node("Add", &[&first, &body], &[]);
        for up in ["conv_up1", "conv_up2"] {
            let u = self.upsample_nearest(&f, 2);
            let c = self.conv(&u, up, 1)?;
            f = self.lrelu(&c);
        }
        let hr = self.conv(&f, "conv_hr", 1)?;
        let hr = self.lrelu(&hr);
        self.conv(&hr, "conv_last", 1)
    }

    /// Antialiasing-Verkleinerung um 2 als zwei separierbare Depthwise-Faltungen.
    fn downscale2x(&mut self, x: &str) -> String {
        let k = lanczos3_down2_kernel();
        let w: Vec<f32> = (0..3).flat_map(|_| k).collect();
        let pads = self.g.init_i64("down.pads", &[0, 0, 5, 5, 0, 0, 6, 6]);
        let padded = self.g.node("Pad", &[x, &pads], &[("mode", Attr::Str("edge".into()))]);
        let wh = self.g.init_f32("down.wh", &[3, 1, 1, 12], &w, false);
        let wv = self.g.init_f32("down.wv", &[3, 1, 12, 1], &w, false);
        let h = self.g.node(
            "Conv",
            &[&padded, &wh],
            &[
                ("group", Attr::Int(3)),
                ("kernel_shape", Attr::Ints(vec![1, 12])),
                ("strides", Attr::Ints(vec![1, 2])),
            ],
        );
        self.g.node(
            "Conv",
            &[&h, &wv],
            &[
                ("group", Attr::Int(3)),
                ("kernel_shape", Attr::Ints(vec![12, 1])),
                ("strides", Attr::Ints(vec![2, 1])),
            ],
        )
    }
}

/// Erzeugt ein ONNX-Modell. Eingang `input` [1,3,H,W] f32 (0..1, RGB),
/// Ausgang `output` [1,3,H·s,W·s] f32 (nicht geklemmt).
/// Metadaten: `scale`, `pad_multiple`, `arch`.
pub fn build_onnx(sd: &StateDict, arch: Arch, opts: &BuildOptions) -> Result<Vec<u8>> {
    let mut cx = Ctx { g: GraphBuilder::new(), sd, fp16: opts.fp16 };
    cx.g.input("input", FLOAT, &[Dim::Fixed(1), Dim::Fixed(3), Dim::Sym("height"), Dim::Sym("width")]);
    let mut x = "input".to_string();
    if opts.fp16 {
        x = cx.g.node("Cast", &[&x], &[("to", Attr::Int(FLOAT16 as i64))]);
    }
    let mut y = match arch {
        Arch::Compact { num_conv, upscale, .. } => cx.compact(&x, num_conv, upscale)?,
        Arch::Rrdb { num_block, scale, .. } => cx.rrdbnet(&x, num_block, scale)?,
    };
    if opts.fp16 {
        y = cx.g.node("Cast", &[&y], &[("to", Attr::Int(FLOAT as i64))]);
    }
    let mut scale = arch.scale();
    if opts.downscale2x {
        ensure!(scale % 2 == 0, "Verkleinerung um 2 braucht einen geraden Modellfaktor");
        y = cx.downscale2x(&y);
        scale /= 2;
    }
    cx.g.node_named("Identity", &[&y], &["output"], &[]);
    cx.g.output("output", FLOAT, &[Dim::Fixed(1), Dim::Fixed(3), Dim::Sym("out_height"), Dim::Sym("out_width")]);
    cx.g.metadata = vec![
        ("scale".into(), scale.to_string()),
        ("pad_multiple".into(), arch.pad_multiple().to_string()),
        ("arch".into(), arch.name().into()),
    ];
    Ok(cx.g.finish("ki_upscaler", 17))
}
