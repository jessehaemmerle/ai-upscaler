//! Verzeichnisse der App.
use std::path::PathBuf;

/// Datenverzeichnis: `$KI_UPSCALER_HOME`, sonst `$XDG_DATA_HOME/ki-upscaler`,
/// sonst `~/.local/share/ki-upscaler`.
pub fn data_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("KI_UPSCALER_HOME").filter(|p| !p.is_empty()) {
        return PathBuf::from(p);
    }
    if let Some(p) = std::env::var_os("XDG_DATA_HOME").filter(|p| !p.is_empty()) {
        return PathBuf::from(p).join("ki-upscaler");
    }
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    home.join(".local/share/ki-upscaler")
}

/// ONNX Runtime und CUDA-Bibliotheken.
pub fn runtime_dir() -> PathBuf {
    data_dir().join("runtime")
}

/// Heruntergeladene Gewichte und konvertierte ONNX-Modelle.
pub fn models_dir() -> PathBuf {
    data_dir().join("models")
}
