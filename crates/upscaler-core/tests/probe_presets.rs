mod common;
use upscaler_core::presets::{target_size, Preset};
use upscaler_core::probe;

#[test]
fn target_size_fits_4k_box() {
    assert_eq!(target_size(1920, 1080, 3840, 2160), (3840, 2160));
    assert_eq!(target_size(1920, 800, 3840, 2160), (3840, 1600));
    assert_eq!(target_size(1440, 1080, 3840, 2160), (2880, 2160));
    let (w, h) = target_size(1281, 721, 3840, 2160);
    assert!(w % 2 == 0 && h % 2 == 0 && w <= 3840 && h <= 2160, "{w}x{h}");
    assert!(w >= 3830 || h >= 2150);
}

#[test]
fn presets_have_expected_encoders() {
    let joined = |p: Preset| p.encoder_args().join(" ");
    assert!(joined(Preset::Hoch).contains("libx265") && joined(Preset::Hoch).contains("-crf 14"));
    assert!(joined(Preset::Maximal).contains("-crf 10"));
    assert!(joined(Preset::Nvenc).contains("hevc_nvenc"));
    assert!(joined(Preset::Av1).contains("libsvtav1"));
    assert!(joined(Preset::Prores).contains("prores_ks"));
    assert_eq!(Preset::Prores.container_ext(), "mov");
    assert_eq!(Preset::Hoch.container_ext(), "mkv");
    assert_eq!("maximal".parse::<Preset>().unwrap(), Preset::Maximal);
}

#[test]
fn probes_test_video() {
    let v = common::test_video("probe.mkv", 320, 180, 2.0, "25", 2, &[]);
    let info = probe::probe(&v).unwrap();
    assert_eq!((info.width, info.height), (320, 180));
    assert_eq!((info.fps_num, info.fps_den), (25, 1));
    assert!((info.duration - 2.0).abs() < 0.1, "{}", info.duration);
    assert!((49..=51).contains(&info.frames), "{}", info.frames);
    assert_eq!(info.audio_streams, 2);
    // unmarkiertes Material < 720p gilt als BT.601
    assert_eq!(info.color.matrix, "bt601");
}

#[test]
fn untagged_hd_is_bt709_and_ntsc_rate_parsed() {
    let v = common::test_video("probe-hd.mp4", 1280, 720, 1.0, "30000/1001", 0, &[]);
    let info = probe::probe(&v).unwrap();
    assert_eq!(info.color.matrix, "bt709");
    assert_eq!((info.fps_num, info.fps_den), (30000, 1001));
}

#[test]
fn probe_reports_missing_file() {
    let err = probe::probe(std::path::Path::new("/nonexistent/x.mkv")).unwrap_err();
    assert!(format!("{err:#}").contains("x.mkv"));
}
