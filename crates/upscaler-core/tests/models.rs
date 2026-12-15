mod common;
use upscaler_core::models::{self, Arch, BuildOptions};
use upscaler_core::pth;

fn out_dir() -> std::path::PathBuf {
    let d = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/onnx-ref");
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn detects_compact_general() {
    let sd = pth::load(&common::test_model("realesr-general-x4v3.pth")).unwrap();
    assert_eq!(models::detect(&sd).unwrap(), Arch::Compact { num_feat: 64, num_conv: 32, upscale: 4 });
}

#[test]
fn detects_compact_anime() {
    let sd = pth::load(&common::test_model("realesr-animevideov3.pth")).unwrap();
    assert_eq!(models::detect(&sd).unwrap(), Arch::Compact { num_feat: 64, num_conv: 16, upscale: 4 });
}

#[test]
fn detects_rrdb_x4_and_x2() {
    let sd = pth::load(&common::test_model("RealESRGAN_x4plus.pth")).unwrap();
    assert_eq!(models::detect(&sd).unwrap(), Arch::Rrdb { num_feat: 64, num_block: 23, num_grow: 32, scale: 4 });
    let sd = pth::load(&common::test_model("RealESRGAN_x2plus.pth")).unwrap();
    assert_eq!(models::detect(&sd).unwrap(), Arch::Rrdb { num_feat: 64, num_block: 23, num_grow: 32, scale: 2 });
}

#[test]
fn interpolate_blends_weights() {
    let a = pth::load(&common::test_model("realesr-general-x4v3.pth")).unwrap();
    let b = pth::load(&common::test_model("realesr-general-wdn-x4v3.pth")).unwrap();
    let m = models::interpolate(&a, &b, 0.25).unwrap();
    let (x, y, z) = (&a["body.0.weight"].data, &b["body.0.weight"].data, &m["body.0.weight"].data);
    for i in 0..10 {
        assert!((z[i] - (0.25 * x[i] + 0.75 * y[i])).abs() < 1e-6);
    }
}

#[test]
fn interpolate_rejects_mismatched_models() {
    let a = pth::load(&common::test_model("realesr-general-x4v3.pth")).unwrap();
    let b = pth::load(&common::test_model("realesr-animevideov3.pth")).unwrap();
    assert!(models::interpolate(&a, &b, 0.5).is_err());
}

/// Schreibt die Referenzmodelle, die tools/verify_models.py gegen PyTorch prüft.
#[test]
fn builds_reference_onnx_files() {
    let d = out_dir();
    let cases = [
        ("realesr-general-x4v3.pth", "compact", BuildOptions { fp16: false, downscale2x: false }),
        ("realesr-general-x4v3.pth", "compact_fp16", BuildOptions { fp16: true, downscale2x: false }),
        ("realesr-general-x4v3.pth", "compact_down", BuildOptions { fp16: false, downscale2x: true }),
        ("RealESRGAN_x4plus.pth", "rrdb4", BuildOptions { fp16: false, downscale2x: false }),
        ("RealESRGAN_x2plus.pth", "rrdb2", BuildOptions { fp16: false, downscale2x: false }),
    ];
    for (file, name, opts) in cases {
        let sd = pth::load(&common::test_model(file)).unwrap();
        let arch = models::detect(&sd).unwrap();
        let bytes = models::build_onnx(&sd, arch, &opts).unwrap();
        assert!(bytes.len() > 1000);
        std::fs::write(d.join(format!("{name}.onnx")), bytes).unwrap();
    }
}

#[test]
fn lanczos_kernel_is_normalized_and_symmetric() {
    let k = models::lanczos3_down2_kernel();
    assert_eq!(k.len(), 12);
    assert!((k.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    for i in 0..6 {
        assert!((k[i] - k[11 - i]).abs() < 1e-7);
    }
}
