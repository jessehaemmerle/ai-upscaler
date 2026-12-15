use upscaler_core::catalog;
use upscaler_core::models::BuildOptions;
use upscaler_core::setup;

#[test]
fn picks_manylinux_x86_64_wheel() {
    let json: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/pypi-cuda-runtime.json")).unwrap();
    let w = setup::pick_wheel(&json).unwrap();
    assert!(w.filename.contains("x86_64"), "{}", w.filename);
    assert!(w.filename.ends_with(".whl"));
    assert!(w.url.starts_with("https://"));
    assert_eq!(w.sha256.len(), 64);
}

#[test]
fn cache_name_changes_with_params() {
    let a = catalog::cache_name("general", 0.5, &BuildOptions { fp16: true, downscale2x: true });
    let b = catalog::cache_name("general", 0.6, &BuildOptions { fp16: true, downscale2x: true });
    let c = catalog::cache_name("general", 0.5, &BuildOptions { fp16: false, downscale2x: true });
    let d = catalog::cache_name("general", 0.5, &BuildOptions { fp16: true, downscale2x: false });
    assert!(a != b && a != c && a != d && b != c);
    assert!(a.ends_with(".onnx"));
}

#[test]
fn catalog_has_default_models() {
    for id in ["general", "quality", "quality-x2", "anime"] {
        assert!(catalog::find(id).is_some(), "{id}");
    }
    assert!(catalog::find("general").unwrap().denoise_partner.is_some());
    assert!(catalog::find("nope").is_none());
}

#[test]
fn data_dir_honours_override() {
    std::env::set_var("KI_UPSCALER_HOME", "/tmp/ki-test-home");
    assert_eq!(upscaler_core::paths::data_dir(), std::path::PathBuf::from("/tmp/ki-test-home"));
    std::env::remove_var("KI_UPSCALER_HOME");
}

#[test]
fn downscale_only_when_model_supersamples() {
    assert!(catalog::wants_downscale(4, 2.0)); // 1080p → 4K mit 4×-Modell
    assert!(!catalog::wants_downscale(4, 3.0)); // 720p → 4K
    assert!(!catalog::wants_downscale(2, 2.0)); // natives 2×-Modell
    assert!(catalog::wants_downscale(4, 1.5));
}

#[test]
fn runtime_downloads_are_pinned_with_hashes() {
    let hex = |s: &str| s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit());
    for w in setup::CUDA_WHEELS {
        assert!(!w.version.is_empty() && hex(w.sha256), "{}", w.package);
    }
    for f in [setup::Flavor::Cuda, setup::Flavor::Cpu] {
        let (name, sha) = setup::ort_archive(f);
        assert!(name.ends_with(".tgz") && hex(sha), "{name}");
    }
}
