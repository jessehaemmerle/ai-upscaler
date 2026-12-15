mod common;
use upscaler_core::pth;

#[test]
fn loads_real_esrgan_compact() {
    let sd = pth::load(&common::test_model("realesr-general-x4v3.pth")).unwrap();
    let w = &sd["body.0.weight"];
    assert_eq!(w.shape, vec![64, 3, 3, 3]);
    assert_eq!(w.data.len(), 1728);
    assert!((w.data[0] - -0.125_057_25).abs() < 1e-7);
    assert!((w.data[2] - -2.435_091).abs() < 1e-6);
    let b = &sd["body.0.bias"];
    assert_eq!(b.shape, vec![64]);
    assert!((b.data[1] - 0.746_391_06).abs() < 1e-7);
    assert_eq!(sd.len(), 34 * 2 + 33); // 34 Convs (w+b) + 33 PReLU
}

#[test]
fn loads_rrdb_params_ema() {
    let sd = pth::load(&common::test_model("RealESRGAN_x4plus.pth")).unwrap();
    assert_eq!(sd["conv_first.weight"].shape, vec![64, 3, 3, 3]);
    assert_eq!(sd["body.0.rdb1.conv1.weight"].shape, vec![32, 64, 3, 3]);
    assert!(sd.keys().all(|k| !k.starts_with("params")));
}

#[test]
fn rejects_non_pth_file() {
    let dir = std::env::temp_dir().join("pth-test-garbage.pth");
    std::fs::write(&dir, b"not a zip").unwrap();
    assert!(pth::load(&dir).is_err());
}
