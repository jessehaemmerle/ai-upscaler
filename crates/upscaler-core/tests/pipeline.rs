mod common;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use upscaler_core::engine::{EngineOptions, Provider};
use upscaler_core::pipeline::{self, Job, Prefilter, Progress, Stage};
use upscaler_core::presets::Preset;

fn job(input: &Path, output: &Path) -> Job {
    common::init_ort();
    // Modell-Cache der Tests getrennt vom Nutzerverzeichnis
    std::env::set_var("KI_UPSCALER_HOME", PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/ki-home"));
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/ki-home/models");
    std::fs::create_dir_all(&models).unwrap();
    for f in ["realesr-general-x4v3.pth", "realesr-general-wdn-x4v3.pth"] {
        if !models.join(f).exists() {
            std::fs::copy(common::test_model(f), models.join(f)).unwrap();
        }
    }
    Job {
        input: input.to_path_buf(),
        output: output.to_path_buf(),
        model: "general".into(),
        denoise: 0.5,
        fp16: Some(false),
        engine: EngineOptions { provider: Provider::Cpu, ..Default::default() },
        preset: Preset::Hoch,
        target_box: (128, 96),
        prefilter: Prefilter::default(),
        segment_frames: 30,
        keep_work: false,
        overwrite: false,
    }
}

fn out_path(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out");
    std::fs::create_dir_all(&d).unwrap();
    let p = d.join(name);
    let _ = std::fs::remove_file(&p);
    let _ = std::fs::remove_dir_all(pipeline::work_dir(&p));
    p
}

/// (Bildanzahl, Breite, Höhe, Tonspuren, Farbmatrix, Dauer)
fn inspect(p: &Path) -> (u64, u32, u32, usize, String, f64) {
    let out = std::process::Command::new("ffprobe")
        .args(["-v", "error", "-count_frames", "-print_format", "json", "-show_streams", "-show_format"])
        .arg(p)
        .output()
        .unwrap();
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let streams = j["streams"].as_array().unwrap();
    let v = streams.iter().find(|s| s["codec_type"] == "video").unwrap();
    (
        v["nb_read_frames"].as_str().unwrap().parse().unwrap(),
        v["width"].as_u64().unwrap() as u32,
        v["height"].as_u64().unwrap() as u32,
        streams.iter().filter(|s| s["codec_type"] == "audio").count(),
        v["color_space"].as_str().unwrap_or("").to_string(),
        j["format"]["duration"].as_str().unwrap().parse().unwrap(),
    )
}

#[test]
fn upscales_with_all_audio_tracks() {
    let input = common::test_video("pipe-2audio.mkv", 64, 48, 3.0, "25", 2, &[]);
    let output = out_path("pipe-2audio.mkv");
    let cancel = AtomicBool::new(false);
    pipeline::run(&job(&input, &output), &|_p: Progress| {}, &cancel).unwrap();
    let (frames, w, h, audio, cs, dur) = inspect(&output);
    assert_eq!((w, h), (128, 96));
    assert_eq!(frames, 75);
    assert_eq!(audio, 2);
    assert_eq!(cs, "bt709");
    assert!((dur - 3.0).abs() < 0.15, "Dauer {dur}");
    assert!(!pipeline::work_dir(&output).exists(), "Arbeitsordner nicht aufgeräumt");
}

/// Versatz Ton minus Bild (Sekunden) laut ffprobe.
fn av_offset(p: &Path) -> f64 {
    let out = std::process::Command::new("ffprobe")
        .args(["-v", "error", "-print_format", "json", "-show_streams"])
        .arg(p)
        .output()
        .unwrap();
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let start = |kind: &str| -> f64 {
        j["streams"].as_array().unwrap().iter().find(|s| s["codec_type"] == kind).unwrap()["start_time"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap()
    };
    start("audio") - start("video")
}

#[test]
fn keeps_av_sync_for_offset_ts_source() {
    // MPEG-TS mit Startzeit 1,4 s und Ton, der vor dem Bild beginnt
    let input = common::test_video("pipe-sync.ts", 64, 48, 2.0, "25", 1, &["-output_ts_offset", "1.4"]);
    let output = out_path("pipe-sync.mkv");
    pipeline::run(&job(&input, &output), &|_p| {}, &AtomicBool::new(false)).unwrap();
    let (src, dst) = (av_offset(&input), av_offset(&output));
    assert!((src - dst).abs() < 0.002, "Versatz Quelle {src:.4} s, Ergebnis {dst:.4} s");
    assert_eq!(inspect(&output).0, 50);
}

#[test]
fn works_without_audio() {
    let input = common::test_video("pipe-noaudio.mp4", 64, 48, 1.0, "25", 0, &[]);
    let output = out_path("pipe-noaudio.mkv");
    pipeline::run(&job(&input, &output), &|_p| {}, &AtomicBool::new(false)).unwrap();
    let (frames, w, h, audio, _, _) = inspect(&output);
    assert_eq!((frames, w, h, audio), (25, 128, 96, 0));
}

fn cancel_after_first_segment(j: &Job) {
    let cancel = AtomicBool::new(false);
    let res = pipeline::run(
        j,
        &|p: Progress| {
            if p.stage == Stage::Upscaling && p.done >= 40 {
                cancel.store(true, Ordering::SeqCst);
            }
        },
        &cancel,
    );
    let err = res.expect_err("Abbruch erwartet");
    assert!(pipeline::is_cancelled(&err), "{err:#}");
    assert!(pipeline::work_dir(&j.output).exists());
}

#[test]
fn resumes_after_cancel() {
    let input = common::test_video("pipe-resume.mkv", 64, 48, 3.0, "25", 1, &[]);
    let output = out_path("pipe-resume.mkv");
    let j = job(&input, &output);
    cancel_after_first_segment(&j);
    let first = Mutex::new(None);
    pipeline::run(
        &j,
        &|p: Progress| {
            let mut f = first.lock().unwrap();
            if f.is_none() && p.stage == Stage::Upscaling {
                *f = Some(p.resumed_from);
            }
        },
        &AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(*first.lock().unwrap(), Some(30), "sollte nach Segment 1 fortsetzen");
    let (frames, _, _, audio, _, _) = inspect(&output);
    assert_eq!((frames, audio), (75, 1));
}

#[test]
fn changed_settings_discard_old_work() {
    let input = common::test_video("pipe-mismatch.mkv", 64, 48, 3.0, "25", 0, &[]);
    let output = out_path("pipe-mismatch.mkv");
    let j = job(&input, &output);
    cancel_after_first_segment(&j);
    let mut j2 = j.clone();
    j2.preset = Preset::Maximal;
    let first = Mutex::new(None);
    pipeline::run(
        &j2,
        &|p: Progress| {
            let mut f = first.lock().unwrap();
            if f.is_none() && p.stage == Stage::Upscaling {
                *f = Some(p.resumed_from);
            }
        },
        &AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(*first.lock().unwrap(), Some(0));
    assert_eq!(inspect(&output).0, 75);
}

#[test]
fn prores_preset_and_prefilters() {
    let input = common::test_video("pipe-prores.mkv", 64, 48, 1.0, "24", 1, &[]);
    let output = out_path("pipe-prores.mov");
    let mut j = job(&input, &output);
    j.preset = Preset::Prores;
    j.prefilter = Prefilter { deblock: true, denoise: 2 };
    pipeline::run(&j, &|_p| {}, &AtomicBool::new(false)).unwrap();
    let (frames, w, h, audio, _, _) = inspect(&output);
    assert_eq!((frames, w, h, audio), (24, 128, 96, 1));
}

#[test]
fn rejects_input_already_at_target() {
    let input = common::test_video("pipe-big.mkv", 256, 192, 0.5, "25", 0, &[]);
    let output = out_path("pipe-big.mkv");
    let err = pipeline::run(&job(&input, &output), &|_p| {}, &AtomicBool::new(false)).unwrap_err();
    assert!(format!("{err:#}").contains("bereits"), "{err:#}");
}

#[test]
fn keeps_subtitles_and_chapters() {
    let base = common::test_video("pipe-subs-base.mkv", 64, 48, 2.0, "25", 1, &[]);
    let dir = base.parent().unwrap();
    let input = dir.join("pipe-subs.mkv");
    if !input.exists() {
        std::fs::write(dir.join("subs.srt"), "1\n00:00:00,500 --> 00:00:01,500\nHallo Welt\n").unwrap();
        std::fs::write(dir.join("chapters.txt"), ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1000\ntitle=Eins\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=1000\nEND=2000\ntitle=Zwei\n").unwrap();
        let st = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-i"]).arg(&base)
            .arg("-i").arg(dir.join("subs.srt"))
            .arg("-i").arg(dir.join("chapters.txt"))
            .args(["-map", "0", "-map", "1", "-map_chapters", "2", "-c", "copy"])
            .arg(&input)
            .status()
            .unwrap();
        assert!(st.success());
    }
    let output = out_path("pipe-subs.mkv");
    pipeline::run(&job(&input, &output), &|_p| {}, &AtomicBool::new(false)).unwrap();
    let out = std::process::Command::new("ffprobe")
        .args(["-v", "error", "-print_format", "json", "-show_streams", "-show_chapters"])
        .arg(&output)
        .output()
        .unwrap();
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let subs = j["streams"].as_array().unwrap().iter().filter(|s| s["codec_type"] == "subtitle").count();
    assert_eq!(subs, 1);
    assert_eq!(j["chapters"].as_array().unwrap().len(), 2);
}

#[test]
fn relative_output_path_works() {
    // Tests laufen im Crate-Verzeichnis; relative Pfade wie auf der Kommandozeile
    let input = common::test_video("pipe-rel.mkv", 64, 48, 1.0, "25", 0, &[]);
    let abs = out_path("pipe-rel-out.mkv");
    let rel = PathBuf::from("../../target/test-out/pipe-rel-out.mkv");
    assert!(rel.parent().unwrap().exists());
    let mut j = job(&input, &rel);
    j.input = PathBuf::from("../../target/test-videos/pipe-rel.mkv");
    pipeline::run(&j, &|_p| {}, &AtomicBool::new(false)).unwrap();
    assert!(abs.exists());
}

#[test]
fn mov_output_keeps_text_subtitles() {
    // pipe-subs.mkv wird von keeps_subtitles_and_chapters erzeugt; hier eigenständig nachbauen
    let base = common::test_video("pipe-subs-base.mkv", 64, 48, 2.0, "25", 1, &[]);
    let dir = base.parent().unwrap();
    let input = dir.join("pipe-subs-mov.mkv");
    if !input.exists() {
        std::fs::write(dir.join("subs-mov.srt"), "1\n00:00:00,500 --> 00:00:01,500\nHallo Welt\n").unwrap();
        let st = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-i"]).arg(&base)
            .arg("-i").arg(dir.join("subs-mov.srt"))
            .args(["-map", "0", "-map", "1", "-c", "copy"])
            .arg(&input)
            .status()
            .unwrap();
        assert!(st.success());
    }
    let output = out_path("pipe-subs.mov");
    let mut j = job(&input, &output);
    j.preset = Preset::Prores;
    pipeline::run(&j, &|_p| {}, &AtomicBool::new(false)).unwrap();
    let out = std::process::Command::new("ffprobe")
        .args(["-v", "error", "-print_format", "json", "-show_streams"])
        .arg(&output)
        .output()
        .unwrap();
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let subs = j["streams"].as_array().unwrap().iter().filter(|s| s["codec_type"] == "subtitle").count();
    assert_eq!(subs, 1, "Textuntertitel müssen in .mov als mov_text erhalten bleiben");
}

fn quick_err(j: &Job) -> String {
    let t = std::time::Instant::now();
    let err = pipeline::run(j, &|_p| {}, &AtomicBool::new(false)).unwrap_err();
    assert!(t.elapsed().as_secs_f64() < 5.0, "Fehler muss vor der Verarbeitung kommen");
    assert!(!pipeline::work_dir(&j.output).exists(), "kein Arbeitsordner bei ungültiger Ausgabe");
    format!("{err:#}")
}

#[test]
fn rejects_unsupported_output_extension_up_front() {
    let input = common::test_video("pipe-noaudio.mp4", 64, 48, 1.0, "25", 0, &[]);
    let e = quick_err(&job(&input, &out_path("bad.webm")));
    assert!(e.contains("Dateiendung"), "{e}");
}

#[test]
fn rejects_prores_in_mp4() {
    let input = common::test_video("pipe-noaudio.mp4", 64, 48, 1.0, "25", 0, &[]);
    let mut j = job(&input, &out_path("bad-prores.mp4"));
    j.preset = Preset::Prores;
    let e = quick_err(&j);
    assert!(e.contains("ProRes"), "{e}");
}

#[test]
fn refuses_to_overwrite_existing_output() {
    let input = common::test_video("pipe-noaudio.mp4", 64, 48, 1.0, "25", 0, &[]);
    let output = out_path("exists.mkv");
    std::fs::write(&output, b"alt").unwrap();
    let e = quick_err(&job(&input, &output));
    assert!(e.contains("existiert bereits"), "{e}");
    assert_eq!(std::fs::read(&output).unwrap(), b"alt");
    let mut j = job(&input, &output);
    j.overwrite = true;
    pipeline::run(&j, &|_p| {}, &AtomicBool::new(false)).unwrap();
    assert!(std::fs::metadata(&output).unwrap().len() > 100);
}

#[test]
fn rejects_directory_as_output() {
    let input = common::test_video("pipe-noaudio.mp4", 64, 48, 1.0, "25", 0, &[]);
    let dir = out_path("ordner.mkv");
    std::fs::create_dir_all(&dir).unwrap();
    let e = quick_err(&job(&input, &dir));
    assert!(e.contains("Ordner"), "{e}");
}
