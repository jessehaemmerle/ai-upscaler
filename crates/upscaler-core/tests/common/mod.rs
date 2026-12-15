#![allow(dead_code)]
use std::path::PathBuf;

/// Pfad zu einer Testmodell-Datei (siehe scripts/fetch-test-models.sh).
/// Fehlt sie, schlägt der Test fehl, statt still übersprungen zu werden.
pub fn test_model(name: &str) -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test-models").join(name);
    assert!(p.exists(), "Testmodell fehlt: {} – bitte scripts/fetch-test-models.sh ausführen", p.display());
    p
}
