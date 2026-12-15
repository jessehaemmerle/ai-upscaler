//! Eigene Test-Binärdatei: prüft das Laden von ONNX Runtime ohne Vorbelastung.
use std::path::PathBuf;

#[test]
fn failed_runtime_load_is_not_cached() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    std::env::set_var("KI_UPSCALER_HOME", root.join("target/ki-home-empty"));
    std::env::remove_var("ORT_DYLIB_PATH");
    assert!(upscaler_core::engine::init_runtime().is_err(), "ohne Laufzeit muss das Laden scheitern");
    // Nach der Einrichtung (hier: Pfad gesetzt) muss es ohne Neustart klappen
    std::env::set_var("ORT_DYLIB_PATH", root.join("test-models/ort/libonnxruntime.so"));
    upscaler_core::engine::init_runtime().expect("zweiter Versuch nach Einrichtung");
}
