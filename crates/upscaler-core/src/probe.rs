//! Videoanalyse mit ffprobe.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, PartialEq)]
pub struct ColorInfo {
    /// swscale-Matrixname: bt709, bt601, bt2020, smpte240m
    pub matrix: String,
    /// ffmpeg-Namen für die Markierung der Ausgabe
    pub primaries: String,
    pub transfer: String,
    /// „tv“ (begrenzt) oder „pc“ (voll)
    pub range: String,
    /// HDR (PQ/HLG) wird nicht unterstützt
    pub hdr: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MediaInfo {
    pub width: u32,
    pub height: u32,
    /// Breite bei quadratischen Pixeln (berücksichtigt anamorphe Quellen)
    pub display_width: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    /// Startzeit des Videostreams (für exakte Ton-Bild-Synchronität)
    pub video_start: f64,
    pub frames: u64,
    pub duration: f64,
    pub codec: String,
    pub pix_fmt: String,
    pub bit_rate: Option<u64>,
    pub color: ColorInfo,
    pub audio_streams: usize,
    pub subtitle_streams: usize,
    /// Halbbildmaterial (field_order tt/bb/tb/bt)
    pub interlaced: bool,
    /// Codec je Untertitelspur (Reihenfolge wie in der Datei)
    pub subtitle_codecs: Vec<String>,
}

impl MediaInfo {
    pub fn fps(&self) -> f64 {
        self.fps_num as f64 / self.fps_den as f64
    }
}

fn parse_ratio(s: &str) -> Option<(u32, u32)> {
    let (a, b) = s.split_once(['/', ':'])?;
    let (a, b) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
    (a > 0 && b > 0).then_some((a, b))
}

fn str_of<'a>(v: &'a Value, k: &str) -> Option<&'a str> {
    v.get(k)?.as_str().filter(|s| !s.is_empty() && *s != "unknown" && *s != "N/A")
}

fn resolve_color(stream: &Value, height: u32) -> ColorInfo {
    let hd = height >= 720;
    let matrix = match str_of(stream, "color_space") {
        Some("bt709") => "bt709",
        Some("smpte170m" | "bt470bg" | "fcc") => "bt601",
        Some("bt2020nc" | "bt2020c") => "bt2020",
        Some("smpte240m") => "smpte240m",
        _ if hd => "bt709",
        _ => "bt601",
    };
    let default_prim = if hd { "bt709" } else { "smpte170m" };
    let primaries = str_of(stream, "color_primaries").unwrap_or(default_prim).to_string();
    let transfer = str_of(stream, "color_transfer").unwrap_or(if hd { "bt709" } else { "smpte170m" }).to_string();
    let range = match str_of(stream, "color_range") {
        Some("pc" | "jpeg") => "pc",
        _ => "tv",
    };
    let hdr = matches!(transfer.as_str(), "smpte2084" | "arib-std-b67");
    ColorInfo { matrix: matrix.into(), primaries, transfer, range: range.into(), hdr }
}

/// Liest die Eigenschaften des ersten Videostreams.
pub fn probe(path: &Path) -> Result<MediaInfo> {
    if !path.exists() {
        bail!("Datei nicht gefunden: {}", path.display());
    }
    let out = Command::new(crate::ffmpeg::ffprobe_bin())
        .args(["-v", "error", "-print_format", "json", "-show_format", "-show_streams"])
        .arg(path)
        .output()
        .context("ffprobe nicht gefunden – bitte ffmpeg installieren (sudo apt install ffmpeg)")?;
    if !out.status.success() {
        bail!("ffprobe konnte {} nicht lesen: {}", path.display(), String::from_utf8_lossy(&out.stderr).trim());
    }
    let json: Value = serde_json::from_slice(&out.stdout)?;
    let streams = json["streams"].as_array().cloned().unwrap_or_default();
    let kind = |s: &Value| s["codec_type"].as_str().unwrap_or("").to_string();
    let video = streams
        .iter()
        .find(|s| kind(s) == "video" && s["disposition"]["attached_pic"].as_i64() != Some(1))
        .ok_or_else(|| anyhow!("{} enthält keinen Videostream", path.display()))?;

    let width = video["width"].as_u64().unwrap_or(0) as u32;
    let height = video["height"].as_u64().unwrap_or(0) as u32;
    if width == 0 || height == 0 {
        bail!("Auflösung des Videos unbekannt");
    }
    let (fps_num, fps_den) = str_of(video, "avg_frame_rate")
        .and_then(parse_ratio)
        .or_else(|| str_of(video, "r_frame_rate").and_then(parse_ratio))
        .ok_or_else(|| anyhow!("Bildrate des Videos unbekannt"))?;
    let duration = str_of(video, "duration")
        .or_else(|| str_of(&json["format"], "duration"))
        .and_then(|d| d.parse::<f64>().ok())
        .unwrap_or(0.0);
    let frames = str_of(video, "nb_frames")
        .and_then(|n| n.parse::<u64>().ok())
        .unwrap_or_else(|| (duration * fps_num as f64 / fps_den as f64).round() as u64);
    let display_width = str_of(video, "sample_aspect_ratio")
        .and_then(parse_ratio)
        .map(|(a, b)| (width as f64 * a as f64 / b as f64).round() as u32)
        .unwrap_or(width);
    let bit_rate = str_of(video, "bit_rate")
        .or_else(|| str_of(&json["format"], "bit_rate"))
        .and_then(|b| b.parse().ok());

    Ok(MediaInfo {
        width,
        height,
        display_width,
        fps_num,
        fps_den,
        video_start: str_of(video, "start_time").and_then(|t| t.parse().ok()).unwrap_or(0.0),
        frames,
        duration,
        codec: str_of(video, "codec_name").unwrap_or("?").to_string(),
        pix_fmt: str_of(video, "pix_fmt").unwrap_or("?").to_string(),
        bit_rate,
        color: resolve_color(video, height),
        audio_streams: streams.iter().filter(|s| kind(s) == "audio").count(),
        subtitle_streams: streams.iter().filter(|s| kind(s) == "subtitle").count(),
        interlaced: matches!(str_of(video, "field_order"), Some("tt" | "bb" | "tb" | "bt")),
        subtitle_codecs: streams
            .iter()
            .filter(|s| kind(s) == "subtitle")
            .map(|s| s["codec_name"].as_str().unwrap_or("?").to_string())
            .collect(),
    })
}
