use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn cli() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_ki-upscaler"));
    let home = root().join("target/ki-home-cli");
    let models = home.join("models");
    std::fs::create_dir_all(&models).unwrap();
    for f in ["realesr-general-x4v3.pth", "realesr-general-wdn-x4v3.pth"] {
        if !models.join(f).exists() {
            std::fs::copy(root().join("test-models").join(f), models.join(f)).unwrap();
        }
    }
    c.env("KI_UPSCALER_HOME", home).env("ORT_DYLIB_PATH", root().join("test-models/ort/libonnxruntime.so"));
    c
}

fn video() -> PathBuf {
    let dir = root().join("target/test-videos");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("cli-src.mkv");
    if !p.exists() {
        let st = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=25:duration=1"])
            .args(["-f", "lavfi", "-i", "sine=duration=1", "-c:v", "libx264", "-c:a", "aac"])
            .arg(&p)
            .status()
            .unwrap();
        assert!(st.success());
    }
    p
}

#[test]
fn info_shows_resolution_and_target() {
    let out = cli().arg("info").arg(video()).output().unwrap();
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(s.contains("64×48"), "{s}");
    assert!(s.contains("2880×2160"), "{s}"); // 4:3 in die 4K-Box
}

#[test]
fn models_lists_catalog() {
    let out = cli().arg("models").output().unwrap();
    let s = String::from_utf8_lossy(&out.stdout);
    for id in ["general", "quality", "quality-x2", "anime"] {
        assert!(s.contains(id), "{s}");
    }
}

#[test]
fn upscale_writes_default_output_name() {
    let src = video();
    let expected = src.with_file_name("cli-src.4k.mkv");
    let _ = std::fs::remove_file(&expected);
    let out = cli()
        .args(["upscale", "--provider", "cpu", "--box", "128x96", "--fp32", "--overwrite"])
        .arg(&src)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(expected.exists());
}

#[test]
fn rejects_bad_denoise() {
    let out = cli().args(["upscale", "--denoise", "150"]).arg(video()).output().unwrap();
    assert!(!out.status.success());
}

#[test]
fn preview_writes_two_pngs() {
    let dir = root().join("target/test-out");
    std::fs::create_dir_all(&dir).unwrap();
    let base = dir.join("cli-preview.png");
    let out = cli()
        .args(["preview", "--provider", "cpu", "--box", "128x96", "--at", "0.5", "-o"])
        .arg(&base)
        .arg(video())
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(dir.join("cli-preview-ki.png").exists());
    assert!(dir.join("cli-preview-lanczos.png").exists());
}

#[test]
fn rejects_duplicate_outputs_in_batch() {
    let src = video();
    let twin = src.with_file_name("cli-src.mp4");
    std::fs::copy(&src, &twin).unwrap();
    let out = cli().args(["upscale", "--provider", "cpu", "--box", "128x96"]).arg(&src).arg(&twin).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("dieselbe Ausgabedatei"), "{}", String::from_utf8_lossy(&out.stderr));
}
