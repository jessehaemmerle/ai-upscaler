//! Kern des KI-Upscalers: Modellkonvertierung, Inferenz und Video-Pipeline.
pub mod pth;
pub mod models;
pub mod onnx;
pub mod catalog;
pub mod paths;
pub mod setup;
pub mod engine;
pub mod presets;
pub mod probe;
pub mod ffmpeg;
pub mod manifest;
pub mod pipeline;
