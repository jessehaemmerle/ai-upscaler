mod common;
use upscaler_core::engine::{Engine, EngineOptions, Provider};
use upscaler_core::models::BuildOptions;

fn engine(model: &std::path::Path, tile: Option<u32>, overlap: u32) -> Engine {
    common::init_ort();
    Engine::new(model, &EngineOptions { provider: Provider::Cpu, tile, overlap, device: 0 }).unwrap()
}

fn max_diff(a: &[u16], b: &[u16]) -> u16 {
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap()
}

#[test]
fn reads_scale_from_metadata() {
    let m = common::onnx_model("realesr-general-x4v3.pth", BuildOptions { fp16: false, downscale2x: true });
    let e = engine(&m, None, 0);
    assert_eq!(e.scale(), 2);
    assert_eq!(e.provider(), "CPU");
}

#[test]
fn tiled_equals_full_frame() {
    let m = common::onnx_model("realesr-general-x4v3.pth", BuildOptions::default());
    let frame = common::test_frame(300, 200);
    let full = engine(&m, None, 0).process(&frame).unwrap();
    let tiled = engine(&m, Some(128), 32).process(&frame).unwrap();
    assert_eq!((tiled.width, tiled.height), (1200, 800));
    let d = max_diff(&full.data, &tiled.data);
    // unter 0,5/255 Abweichung: keine sichtbaren Nähte
    assert!(d < 128, "max Abweichung {d} (u16)");
}

#[test]
fn odd_sizes_ok() {
    let m = common::onnx_model("realesr-general-x4v3.pth", BuildOptions::default());
    let out = engine(&m, None, 0).process(&common::test_frame(37, 23)).unwrap();
    assert_eq!((out.width, out.height), (148, 92));
    assert_eq!(out.data.len(), 148 * 92 * 3);
}

#[test]
fn pads_input_for_x2_model() {
    let m = common::onnx_model("RealESRGAN_x2plus.pth", BuildOptions::default());
    let out = engine(&m, None, 0).process(&common::test_frame(21, 13)).unwrap();
    assert_eq!((out.width, out.height), (42, 26));
}

#[test]
fn flat_gray_stays_gray() {
    let m = common::onnx_model("realesr-general-x4v3.pth", BuildOptions { fp16: false, downscale2x: true });
    let frame = upscaler_core::engine::Rgb16Frame { width: 40, height: 30, data: vec![32768; 40 * 30 * 3] };
    let out = engine(&m, None, 0).process(&frame).unwrap();
    let avg = out.data.iter().map(|v| *v as f64).sum::<f64>() / out.data.len() as f64;
    assert!((avg - 32768.0).abs() < 2000.0, "Mittelwert {avg}");
}

#[test]
fn rrdb_tiles_are_seamless_with_default_overlap() {
    // Qualitätsmodell wird standardmäßig gekachelt; Überlappung kommt aus der Engine
    let m = common::onnx_model("RealESRGAN_x4plus.pth", BuildOptions { fp16: false, downscale2x: true });
    let frame = common::test_frame(320, 192);
    let full = engine(&m, Some(4096), 0).process(&frame).unwrap();
    let tiled = engine(&m, Some(288), 32).process(&frame).unwrap(); // 32 wird für RRDB auf das Minimum angehoben
    let mut d: Vec<u16> = full.data.iter().zip(&tiled.data).map(|(a, b)| a.abs_diff(*b)).collect();
    d.sort();
    let (max, p999) = (d[d.len() - 1], d[d.len() * 999 / 1000]);
    assert!(max < 2 * 257 && p999 < 128, "max {max}, p99.9 {p999} (u16)");
}
