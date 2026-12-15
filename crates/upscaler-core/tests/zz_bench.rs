mod common;
use std::time::Instant;
use upscaler_core::engine::{Engine, EngineOptions, Provider};
#[test]
#[ignore]
fn bench_identity_overhead() {
    // Identitätsmodell ohne Rechenlast: misst nur Vor-/Nachbearbeitung + ORT-Overhead
    use upscaler_core::onnx::*;
    let mut g = GraphBuilder::new();
    g.input("input", FLOAT, &[Dim::Fixed(1), Dim::Fixed(3), Dim::Sym("h"), Dim::Sym("w")]);
    let sc = g.init_f32("s", &[4], &[1.0, 1.0, 2.0, 2.0], false);
    let r = g.node("Resize", &["input", "", &sc], &[("mode", Attr::Str("nearest".into()))]);
    g.node_named("Identity", &[&r], &["output"], &[]);
    g.output("output", FLOAT, &[Dim::Fixed(1), Dim::Fixed(3), Dim::Sym("oh"), Dim::Sym("ow")]);
    g.metadata = vec![("scale".into(), "2".into())];
    let p = std::env::temp_dir().join("ident2.onnx");
    std::fs::write(&p, g.finish("x", 17)).unwrap();
    common::init_ort();
    let mut e = Engine::new(&p, &EngineOptions { provider: Provider::Cpu, ..Default::default() }).unwrap();
    let f = common::test_frame(1920, 1080);
    e.process(&f).unwrap();
    let t = Instant::now();
    for _ in 0..5 { e.process(&f).unwrap(); }
    eprintln!("1080p→4K Overhead pro Bild: {:.1} ms", t.elapsed().as_secs_f64() * 1000.0 / 5.0);
}

#[test]
#[ignore]
fn bench_inference_thread_overhead() {
    use upscaler_core::onnx::*;
    let mut g = GraphBuilder::new();
    g.input("input", FLOAT, &[Dim::Fixed(1), Dim::Fixed(3), Dim::Sym("h"), Dim::Sym("w")]);
    let sc = g.init_f32("s", &[4], &[1.0, 1.0, 2.0, 2.0], false);
    let r = g.node("Resize", &["input", "", &sc], &[("mode", Attr::Str("nearest".into()))]);
    g.node_named("Identity", &[&r], &["output"], &[]);
    g.output("output", FLOAT, &[Dim::Fixed(1), Dim::Fixed(3), Dim::Sym("oh"), Dim::Sym("ow")]);
    g.metadata = vec![("scale".into(), "2".into())];
    let p = std::env::temp_dir().join("ident2b.onnx");
    std::fs::write(&p, g.finish("x", 17)).unwrap();
    common::init_ort();
    let mut e = Engine::new(&p, &EngineOptions { provider: Provider::Cpu, ..Default::default() }).unwrap();
    let pl = upscaler_core::engine::Planar::from_rgb16(&common::test_frame(1920, 1080));
    e.infer(pl.clone()).unwrap();
    let t = Instant::now();
    for _ in 0..5 { e.infer(pl.clone()).unwrap(); }
    eprintln!("GPU-Thread (nur infer, inkl. Klon der Eingabe): {:.1} ms", t.elapsed().as_secs_f64() * 1000.0 / 5.0);
}

#[test]
#[ignore]
fn bench_conversions() {
    use upscaler_core::engine::Planar;
    let f = common::test_frame(1920, 1080);
    let t = Instant::now();
    for _ in 0..10 { std::hint::black_box(Planar::from_rgb16(&f)); }
    eprintln!("from_rgb16 1080p: {:.1} ms", t.elapsed().as_secs_f64() * 100.0);
    let big = Planar { width: 3840, height: 2160, data: vec![0.5; 3 * 3840 * 2160] };
    let t = Instant::now();
    for _ in 0..10 { std::hint::black_box(big.to_rgb16()); }
    eprintln!("to_rgb16 4K: {:.1} ms", t.elapsed().as_secs_f64() * 100.0);
    let t = Instant::now();
    for _ in 0..10 { std::hint::black_box(big.data.to_vec()); }
    eprintln!("memcpy 4K f32 (100 MB): {:.1} ms", t.elapsed().as_secs_f64() * 100.0);
}

#[test]
#[ignore]
fn bench_reused_copy() {
    let src = vec![0.5f32; 3 * 3840 * 2160];
    let mut buf: Vec<f32> = Vec::new();
    buf.extend_from_slice(&src);
    let t = Instant::now();
    for _ in 0..10 { buf.clear(); buf.extend_from_slice(&src); std::hint::black_box(&buf); }
    eprintln!("memcpy 4K in wiederverwendeten Puffer: {:.1} ms", t.elapsed().as_secs_f64() * 100.0);
}
