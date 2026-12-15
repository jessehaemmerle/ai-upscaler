//! Qualitätsprofile für die Kodierung und Zielgröße.

use anyhow::{bail, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Preset {
    /// HEVC 10 bit, CRF 14 – visuell verlustfrei, vernünftige Dateigröße.
    #[default]
    Hoch,
    /// HEVC 10 bit, CRF 10 – sehr hohe Bitrate.
    Maximal,
    /// HEVC 10 bit auf der NVIDIA-GPU (NVENC) – schnell, etwas größer.
    Nvenc,
    /// AV1 10 bit (SVT-AV1) – kleinste Dateien bei gleicher Qualität, langsam.
    Av1,
    /// Apple ProRes 422 HQ – Schnittformat, extrem hohe Bitrate.
    Prores,
}

pub const ALL: [Preset; 5] = [Preset::Hoch, Preset::Maximal, Preset::Nvenc, Preset::Av1, Preset::Prores];

impl Preset {
    pub fn id(self) -> &'static str {
        match self {
            Preset::Hoch => "hoch",
            Preset::Maximal => "maximal",
            Preset::Nvenc => "nvenc",
            Preset::Av1 => "av1",
            Preset::Prores => "prores",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Preset::Hoch => "Hoch – HEVC 10 bit, visuell verlustfrei (empfohlen)",
            Preset::Maximal => "Maximal – HEVC 10 bit, sehr hohe Bitrate",
            Preset::Nvenc => "NVENC – HEVC 10 bit auf der GPU, schnell",
            Preset::Av1 => "AV1 – 10 bit, kleinste Dateien, langsam",
            Preset::Prores => "ProRes 422 HQ – Schnittformat (.mov), riesig",
        }
    }

    /// Pixelformat, in das ffmpeg vor dem Kodieren wandelt.
    pub fn pix_fmt(self) -> &'static str {
        match self {
            Preset::Nvenc => "p010le",
            Preset::Prores => "yuv422p10le",
            _ => "yuv420p10le",
        }
    }

    /// ffmpeg-Argumente für den Video-Encoder (ohne Filter/Farbmarkierung).
    pub fn encoder_args(self) -> Vec<String> {
        let a: &[&str] = match self {
            Preset::Hoch | Preset::Maximal => &[
                "-c:v", "libx265", "-preset", "slow",
                "-crf", if self == Preset::Hoch { "14" } else { "10" },
                "-x265-params", "aq-mode=3:psy-rd=2.0:psy-rdoq=1.0:deblock=-1,-1:no-sao=1:log-level=error",
            ],
            Preset::Nvenc => &[
                "-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq", "-profile:v", "main10",
                "-rc", "vbr", "-cq", "14", "-b:v", "0", "-multipass", "fullres",
                "-spatial-aq", "1", "-temporal-aq", "1", "-rc-lookahead", "32", "-bf", "4", "-b_ref_mode", "middle",
            ],
            Preset::Av1 => &["-c:v", "libsvtav1", "-preset", "4", "-crf", "16", "-svtav1-params", "tune=0"],
            Preset::Prores => &["-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0"],
        };
        a.iter().map(|s| s.to_string()).collect()
    }

    pub fn container_ext(self) -> &'static str {
        match self {
            Preset::Prores => "mov",
            _ => "mkv",
        }
    }
}

impl std::str::FromStr for Preset {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match ALL.iter().find(|p| p.id().eq_ignore_ascii_case(s)) {
            Some(p) => Ok(*p),
            None => bail!("unbekanntes Profil „{s}“ (hoch, maximal, nvenc, av1, prores)"),
        }
    }
}

/// Größte gerade Auflösung mit dem Seitenverhältnis `w:h`, die in die Box passt.
pub fn target_size(w: u32, h: u32, box_w: u32, box_h: u32) -> (u32, u32) {
    let scale = (box_w as f64 / w as f64).min(box_h as f64 / h as f64);
    let even = |v: f64| ((v / 2.0).round() as u32 * 2).max(2);
    let (tw, th) = (even(w as f64 * scale).min(box_w), even(h as f64 * scale).min(box_h));
    (tw, th)
}
