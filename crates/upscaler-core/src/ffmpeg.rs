//! Befehlszeilen für ffmpeg: Dekodieren nach rgb48le, Kodieren der Segmente,
//! Zusammenfügen mit den Original-Tonspuren.

use crate::presets::Preset;
use crate::probe::MediaInfo;
use std::path::Path;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct Prefilter {
    /// Blockartefakte vor dem Hochskalieren glätten (ffmpeg `deblock`).
    pub deblock: bool,
    /// Zeitliches Entrauschen (ffmpeg `hqdn3d`): 0 = aus, 1 = leicht, 2 = mittel, 3 = stark.
    pub denoise: u8,
}

/// ffmpeg-Programm: `KI_UPSCALER_FFMPEG` oder `ffmpeg` aus dem PATH.
pub fn ffmpeg_bin() -> std::ffi::OsString {
    std::env::var_os("KI_UPSCALER_FFMPEG").filter(|v| !v.is_empty()).unwrap_or_else(|| "ffmpeg".into())
}

/// ffprobe-Programm: `KI_UPSCALER_FFPROBE` oder `ffprobe` aus dem PATH.
pub fn ffprobe_bin() -> std::ffi::OsString {
    std::env::var_os("KI_UPSCALER_FFPROBE").filter(|v| !v.is_empty()).unwrap_or_else(|| "ffprobe".into())
}

/// Liest „major.minor“ aus der ersten Zeile von `ffmpeg -version`.
pub fn parse_version(first_line: &str) -> Option<(u32, u32)> {
    let v = first_line.split_whitespace().nth(2)?;
    let v = v.trim_start_matches('n');
    let mut parts = v.split(|c: char| !c.is_ascii_digit());
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().and_then(|m| m.parse().ok()).unwrap_or(0);
    Some((major, minor))
}

/// Mindestens ffmpeg 5.1 (für `-fps_mode`); Git-Builds unbekannter Version werden akzeptiert.
pub fn check_version() -> anyhow::Result<()> {
    let out = std::process::Command::new(ffmpeg_bin())
        .arg("-version")
        .output()
        .map_err(|_| anyhow::anyhow!("ffmpeg nicht gefunden – bitte installieren (sudo apt install ffmpeg)"))?;
    let text = String::from_utf8_lossy(&out.stdout);
    if let Some((major, minor)) = parse_version(text.lines().next().unwrap_or("")) {
        if (major, minor) < (5, 1) {
            anyhow::bail!("ffmpeg {major}.{minor} ist zu alt – mindestens 5.1 nötig (Ubuntu 24.04 oder neuer)");
        }
    }
    Ok(())
}

fn s(v: &str) -> String {
    v.to_string()
}

/// Dekoder: liefert Bilder als rgb48le mit konstanter Bildrate auf stdout.
pub fn decoder_args(input: &Path, info: &MediaInfo, pre: &Prefilter, seek: Option<f64>, frames: Option<u64>) -> Vec<String> {
    let mut filters = Vec::new();
    if info.interlaced {
        // Halbbilder (z. B. 1080i-TV-Aufnahmen) vor allem anderen auflösen
        filters.push(s("bwdif=mode=send_frame:parity=auto:deint=all"));
    }
    if pre.deblock {
        filters.push(s("deblock=filter=strong:block=8:alpha=0.12:beta=0.07"));
    }
    match pre.denoise {
        0 => {}
        1 => filters.push(s("hqdn3d=1.5:1.5:3:3")),
        2 => filters.push(s("hqdn3d=3:3:5:5")),
        _ => filters.push(s("hqdn3d=5:4:8:7")),
    }
    // Konstante Bildrate per fps-Filter (ab dem ersten Bild, ohne Auffüllen bis
    // zum Dateistart – `-r` würde dort Bilder verdoppeln).
    filters.push(format!("fps={}/{}", info.fps_num, info.fps_den));
    // Farbmatrix explizit setzen: swscale nimmt sonst BT.601 an.
    filters.push(format!(
        "scale=in_color_matrix={}:in_range={}:flags=accurate_rnd+full_chroma_int+bitexact,format=rgb48le",
        info.color.matrix, info.color.range
    ));
    let mut a = vec![s("-nostdin"), s("-hide_banner"), s("-v"), s("error")];
    if let Some(t) = seek {
        a.extend([s("-ss"), format!("{t:.3}")]);
    }
    a.extend([s("-i"), input.to_string_lossy().into_owned(), s("-map"), s("0:v:0"), s("-vf"), filters.join(",")]);
    a.extend([s("-fps_mode"), s("passthrough")]);
    if let Some(n) = frames {
        a.extend([s("-frames:v"), n.to_string()]);
    }
    a.extend([s("-f"), s("rawvideo"), s("-pix_fmt"), s("rgb48le"), s("-")]);
    a
}

/// Encoder für ein Segment: liest rgb48le von stdin.
#[allow(clippy::too_many_arguments)]
pub fn encoder_args(
    in_w: u32,
    in_h: u32,
    info: &MediaInfo,
    target: (u32, u32),
    preset: Preset,
    output: &Path,
) -> Vec<String> {
    let mut a = vec![s("-nostdin"), s("-hide_banner"), s("-v"), s("error"), s("-y")];
    a.extend([s("-f"), s("rawvideo"), s("-pix_fmt"), s("rgb48le"), s("-s"), format!("{in_w}x{in_h}")]);
    a.extend([s("-r"), format!("{}/{}", info.fps_num, info.fps_den), s("-i"), s("-")]);
    let size = if (in_w, in_h) != target { format!("{}:{}:", target.0, target.1) } else { String::new() };
    a.extend([
        s("-vf"),
        format!(
            "scale={size}flags=lanczos+accurate_rnd+full_chroma_int:out_color_matrix=bt709:out_range=tv,format={},setsar=1",
            preset.pix_fmt()
        ),
    ]);
    a.extend(preset.encoder_args());
    a.extend([
        s("-colorspace"), s("bt709"),
        s("-color_primaries"), info.color.primaries.clone(),
        s("-color_trc"), info.color.transfer.clone(),
        s("-color_range"), s("tv"),
    ]);
    a.extend([s("-an"), s("-f"), s("matroska"), output.to_string_lossy().into_owned()]);
    a
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioMode {
    /// Tonspuren unverändert übernehmen.
    Copy,
    /// Neu kodieren, wenn der Container die Originalformate nicht aufnimmt.
    Reencode,
}

/// Untertitel-Codecs, die sich nach mov_text (MP4/MOV) wandeln lassen.
fn is_text_subtitle(codec: &str) -> bool {
    matches!(codec, "subrip" | "srt" | "ass" | "ssa" | "mov_text" | "webvtt" | "text" | "microdvd" | "subviewer")
}

fn is_mp4_family(output: &Path) -> bool {
    let ext = output.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    matches!(ext.as_str(), "mp4" | "m4v" | "mov")
}

/// Bild-Untertitel (PGS, VobSub …), die in MP4/MOV nicht übernommen werden können.
pub fn dropped_subtitles(info: &MediaInfo, output: &Path) -> usize {
    if is_mp4_family(output) {
        info.subtitle_codecs.iter().filter(|c| !is_text_subtitle(c)).count()
    } else {
        0
    }
}

/// Fügt die Segmente zusammen und übernimmt Ton, Untertitel, Kapitel und Metadaten.
pub fn mux_args(list: &Path, input: &Path, info: &MediaInfo, output: &Path, preset: Preset, audio: AudioMode) -> Vec<String> {
    let ext = output.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let mp4 = matches!(ext.as_str(), "mp4" | "m4v");
    let mov = ext == "mov";
    let mut a = vec![s("-nostdin"), s("-hide_banner"), s("-v"), s("error"), s("-y")];
    // Video an die Originalstartzeit legen und Zeitstempel behalten, damit der
    // Ton-Bild-Versatz der Quelle exakt erhalten bleibt.
    a.extend([s("-itsoffset"), format!("{:.6}", info.video_start)]);
    a.extend([s("-f"), s("concat"), s("-safe"), s("0"), s("-i"), list.to_string_lossy().into_owned()]);
    a.extend([s("-i"), input.to_string_lossy().into_owned()]);
    a.extend([s("-map"), s("0:v:0")]);
    if info.audio_streams > 0 {
        a.extend([s("-map"), s("1:a")]);
    }
    let mut text_subs = false;
    if mp4 || mov {
        // MP4/MOV kennen nur mov_text: Textuntertitel umwandeln, Bilduntertitel auslassen
        for (i, codec) in info.subtitle_codecs.iter().enumerate() {
            if is_text_subtitle(codec) {
                a.extend([s("-map"), format!("1:s:{i}")]);
                text_subs = true;
            }
        }
    } else if info.subtitle_streams > 0 {
        a.extend([s("-map"), s("1:s?"), s("-map"), s("1:t?")]);
    }
    a.extend([s("-map_metadata"), s("1"), s("-map_chapters"), s("1"), s("-c"), s("copy")]);
    a.extend([s("-copyts"), s("-avoid_negative_ts"), s("make_zero")]);
    if text_subs {
        a.extend([s("-c:s"), s("mov_text")]);
    }
    if audio == AudioMode::Reencode && info.audio_streams > 0 {
        if mov {
            a.extend([s("-c:a"), s("pcm_s24le")]);
        } else {
            a.extend([s("-c:a"), s("aac"), s("-b:a"), s("320k")]);
        }
    }
    if mp4 {
        if matches!(preset, Preset::Hoch | Preset::Maximal | Preset::Nvenc) {
            a.extend([s("-tag:v"), s("hvc1")]); // damit Apple-Player HEVC abspielen
        }
        a.extend([s("-movflags"), s("+faststart")]);
    }
    a.push(output.to_string_lossy().into_owned());
    a
}
