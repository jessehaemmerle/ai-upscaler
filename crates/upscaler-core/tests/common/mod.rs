#![allow(dead_code)]
use std::path::PathBuf;

/// Pfad zu einer Testmodell-Datei (siehe scripts/fetch-test-models.sh).
/// Fehlt sie, schlägt der Test fehl, statt still übersprungen zu werden.
pub fn test_model(name: &str) -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test-models").join(name);
    assert!(p.exists(), "Testmodell fehlt: {} – bitte scripts/fetch-test-models.sh ausführen", p.display());
    p
}

/// Richtet ONNX Runtime (CPU) für Tests ein: `ORT_DYLIB_PATH` oder test-models/ort.
pub fn init_ort() {
    if std::env::var_os("ORT_DYLIB_PATH").is_none() {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test-models/ort/libonnxruntime.so");
        assert!(p.exists(), "ONNX Runtime fehlt: scripts/fetch-test-models.sh ausführen");
        std::env::set_var("ORT_DYLIB_PATH", p);
    }
}

/// Baut ein ONNX-Testmodell aus einer .pth-Datei (gecacht in target/).
pub fn onnx_model(pth_name: &str, opts: upscaler_core::models::BuildOptions) -> PathBuf {
    use upscaler_core::{models, pth};
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/test-onnx");
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join(format!("{pth_name}-{}-{}.onnx", opts.fp16, opts.downscale2x));
    if !out.exists() {
        let sd = pth::load(&test_model(pth_name)).unwrap();
        let arch = models::detect(&sd).unwrap();
        // eindeutig pro Prozess und Thread: Tests laufen parallel
        let tmp = out.with_extension(format!("{}-{:?}.tmp", std::process::id(), std::thread::current().id()).replace(['(', ')'], ""));
        std::fs::write(&tmp, models::build_onnx(&sd, arch, &opts).unwrap()).unwrap();
        std::fs::rename(tmp, &out).unwrap();
    }
    out
}

/// Deterministisches Testbild mit Kanten, Verläufen und Rauschen.
pub fn test_frame(w: u32, h: u32) -> upscaler_core::engine::Rgb16Frame {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    let mut s: u32 = 12345;
    for y in 0..h {
        for x in 0..w {
            for c in 0..3u32 {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                let noise = (s >> 24) as f32 / 255.0 * 0.1;
                let base = if (x / 7 + y / 5) % 2 == 0 { 0.8 } else { 0.2 };
                let grad = (x as f32 / w as f32) * 0.3 * c as f32 / 2.0;
                let v = ((base + grad + noise).min(1.0) * 65535.0) as u16;
                data.push(v);
            }
        }
    }
    upscaler_core::engine::Rgb16Frame { width: w, height: h, data }
}

/// Erzeugt (gecacht) ein Testvideo mit ffmpeg. `audio` = Anzahl Tonspuren.
pub fn test_video(name: &str, w: u32, h: u32, secs: f32, fps: &str, audio: usize, extra: &[&str]) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/test-videos");
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join(name);
    if out.exists() {
        return out;
    }
    let mut args: Vec<String> = vec![
        "-y".into(), "-v".into(), "error".into(),
        "-f".into(), "lavfi".into(),
        "-i".into(), format!("testsrc2=size={w}x{h}:rate={fps}:duration={secs}"),
    ];
    for i in 0..audio {
        args.extend(["-f".into(), "lavfi".into(), "-i".into(), format!("sine=frequency={}:duration={secs}", 440 * (i + 1))]);
    }
    for i in 0..=audio {
        args.extend(["-map".into(), format!("{i}")]);
    }
    args.extend(extra.iter().map(|s| s.to_string()));
    args.extend(["-c:v".into(), "libx264".into(), "-crf".into(), "35".into(), "-pix_fmt".into(), "yuv420p".into()]);
    if audio > 0 {
        args.extend(["-c:a".into(), "aac".into()]);
    }
    let tmp = dir.join(format!("tmp-{}-{name}", std::process::id()));
    args.push(tmp.to_string_lossy().into_owned());
    let st = std::process::Command::new("ffmpeg").args(&args).status().unwrap();
    assert!(st.success(), "ffmpeg konnte Testvideo nicht erzeugen");
    std::fs::rename(&tmp, &out).unwrap();
    out
}
