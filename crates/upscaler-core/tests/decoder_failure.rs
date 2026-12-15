//! Eigene Test-Binärdatei: setzt KI_UPSCALER_FFMPEG prozessweit.
mod common;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use upscaler_core::engine::{EngineOptions, Provider};
use upscaler_core::manifest::Manifest;
use upscaler_core::pipeline::{self, Job};

#[test]
fn dying_decoder_does_not_commit_partial_segment() {
    common::init_ort();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target");
    std::env::set_var("KI_UPSCALER_HOME", root.join("ki-home-decfail"));
    let models = root.join("ki-home-decfail/models");
    std::fs::create_dir_all(&models).unwrap();
    for f in ["realesr-general-x4v3.pth", "realesr-general-wdn-x4v3.pth"] {
        if !models.join(f).exists() {
            std::fs::copy(common::test_model(f), models.join(f)).unwrap();
        }
    }
    let input = common::test_video("decfail.mkv", 64, 48, 3.0, "25", 1, &[]);
    let out_dir = root.join("test-out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let output = out_dir.join("decfail.mkv");
    let _ = std::fs::remove_file(&output);
    let _ = std::fs::remove_dir_all(pipeline::work_dir(&output));

    // Wrapper: Dekoder liefert 45 Bilder (64×48×6 Byte) und stirbt dann mit Fehler.
    let wrapper = out_dir.join("ffmpeg-dies.sh");
    std::fs::write(
        &wrapper,
        "#!/bin/sh\ncase \"$*\" in *\"0:v:0\"*rawvideo*) ffmpeg \"$@\" | head -c 829440; exit 1;; *) exec ffmpeg \"$@\";; esac\n",
    )
    .unwrap();
    std::os::unix::fs::PermissionsExt::set_mode(&mut std::fs::metadata(&wrapper).unwrap().permissions(), 0o755);
    std::fs::set_permissions(&wrapper, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();

    let mut job = Job::new(input.clone(), output.clone());
    job.fp16 = Some(false);
    job.engine = EngineOptions { provider: Provider::Cpu, ..Default::default() };
    job.target_box = (128, 96);
    job.segment_frames = 30;

    std::env::set_var("KI_UPSCALER_FFMPEG", &wrapper);
    let err = pipeline::run(&job, &|_p| {}, &AtomicBool::new(false)).expect_err("Dekoderfehler muss gemeldet werden");
    assert!(format!("{err:#}").contains("Dekodieren"), "{err:#}");
    let m = Manifest::load(&pipeline::work_dir(&output)).unwrap();
    assert_eq!(m.segments_done, 1, "unvollständiges Segment darf nicht als fertig gelten");

    std::env::remove_var("KI_UPSCALER_FFMPEG");
    pipeline::run(&job, &|_p| {}, &AtomicBool::new(false)).unwrap();
    let n = std::process::Command::new("ffprobe")
        .args(["-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0"])
        .arg(&output)
        .output()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&n.stdout).trim(), "75");
}
