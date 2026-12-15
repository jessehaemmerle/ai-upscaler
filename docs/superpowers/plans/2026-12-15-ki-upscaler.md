# KI-Upscaler Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rust-App (CLI + GUI, .deb), die 1080p-Video per lokalem Real-ESRGAN auf NVIDIA via ONNX Runtime auf 4K hochskaliert und hochwertig kodiert.

**Architecture:** Workspace mit `upscaler-core` (pth→ONNX-Konverter, ORT-Engine, ffmpeg-Pipeline mit Segmenten), `ki-upscaler` (CLI) und `ki-upscaler-gui` (eframe). ORT wird zur Laufzeit dynamisch geladen; `setup` lädt ORT + CUDA-Libs in ein App-Verzeichnis.

**Tech Stack:** Rust 1.97, `ort` 2.0.0-rc.15 (`load-dynamic`), rayon, crossbeam-channel, zip, ureq 3, serde/serde_json, clap 4, eframe/egui, rfd, cargo-deb. ffmpeg/ffprobe als externe Programme.

**Spec:** `docs/superpowers/specs/2026-12-15-ki-upscaler-design.md`

## Global Constraints

- Kein Python auf dem Zielsystem; Python+torch nur im Dev-Container für Referenztests (`tools/`).
- ORT-Build: `onnxruntime-linux-x64-gpu_cuda12-1.32.0.tgz` (CUDA 12, Treiber ≥ 525); CPU-Build `onnxruntime-linux-x64-1.32.0.tgz` als Fallback.
- Laufzeitverzeichnis: `$XDG_DATA_HOME/ki-upscaler` (Standard `~/.local/share/ki-upscaler`), Unterordner `runtime/`, `models/`.
- Farbe: Ein- und Ausgabe BT.709, unmarkiertes Material mit Höhe ≥ 720 gilt als BT.709, sonst BT.601.
- Pixel-Zwischenformat: `rgb48le`.
- Standardprofil `hoch` = libx265 10 bit CRF 14 preset slow; Segmentgröße 600 Bilder.
- UI-Texte auf Deutsch.

## Review Focus

1. Eingabe mit ungerader Auflösung oder nicht 16:9 (z. B. 1920×800, 1440×1080) → Ausgabe gerade Dimensionen, Seitenverhältnis erhalten. (Task 5: `target_size` Tests)
2. Video ohne Audio / mit mehreren Audio- und Untertitelspuren → Mux darf nicht fehlschlagen, alle Spuren erhalten. (Task 6 E2E mit 2 Audiospuren + ohne Audio)
3. Abbruch mitten im Lauf und Neustart → keine doppelten/fehlenden Bilder, gleiche Gesamtzahl. (Task 6 Resume-Test)
4. Neustart mit anderen Einstellungen auf altem Arbeitsordner → darf alte Segmente nicht weiterverwenden. (Task 6 Manifest-Mismatch-Test)
5. Kachelgrenzen → keine sichtbaren Nähte: gekachelte Ausgabe == Vollbild-Ausgabe (max. Abweichung < 1/255). (Task 4 Test)

---

### Task 1: Workspace + `.pth`-Leser

**Files:** Create `Cargo.toml` (workspace), `crates/upscaler-core/{Cargo.toml,src/lib.rs,src/pth.rs}`, `tools/make_fixtures.py`, `crates/upscaler-core/tests/fixtures/`.

**Interfaces:** Produces `pth::load(path: &Path) -> Result<BTreeMap<String, Tensor>>`, `struct Tensor { shape: Vec<usize>, data: Vec<f32> }`. Unterstützt Pickle-Protokoll 2 aus `torch.save` (Opcodes für dict/tuple/global/persistent_id/reduce/binint/…), Storage-Typen Float/Half; State-Dict ggf. unter Schlüssel `params_ema` oder `params`.

- [ ] Test `loads_reference_state_dict`: Fixture (`tools/make_fixtures.py` speichert kleines SRVGG-State-Dict + `.npz`-Erwartung als Rohdaten) → Namen, Shapes, Werte gleich.
- [ ] Test `loads_real_esrgan_compact`: echte `realesr-general-x4v3.pth` (falls in `target/test-models` vorhanden, sonst skip) → 70+ Tensoren, `body.0.weight` Shape `[64,3,3,3]`.
- [ ] Implementieren, Tests grün, commit.

### Task 2: ONNX-Writer + Modellgraphen

**Files:** `src/onnx.rs`, `src/models.rs`, `tools/reference.py`.

**Interfaces:** Produces `models::Arch { Compact{num_feat,num_conv,upscale}, Rrdb{num_feat,num_block,num_grow,scale} }`, `models::detect(&StateDict) -> Result<Arch>`, `models::BuildOptions { fp16: bool, downscale2x: bool }`, `models::build_onnx(&StateDict, Arch, &BuildOptions) -> Result<Vec<u8>>`, `models::interpolate(a,&b,alpha) -> StateDict`. Graph-Ein/Ausgang: `input` f32 `[1,3,H,W]` (dynamisch), `output` f32 `[1,3,H*s,W*s]`. Downscale: separable Lanczos-3, Faktor 2 (12 Taps, reflect-Pad), als zwei depthwise Convs.

- [ ] Test (Python-Referenz, nur wenn `torch` importierbar): `tools/reference.py` baut gleiche Netze in torch, vergleicht mit ORT-CPU-Ausgabe des erzeugten Modells → max|Δ| < 1e-3 für Compact, RRDB×4, RRDB×2 (pixel-unshuffle), FP16-Variante < 2e-2, Downscale vs. Referenz-Lanczos < 1e-3.
- [ ] Rust-Test `onnx_roundtrip_runs`: erzeugtes Modell lädt im CPU-ORT und liefert Shape `[1,3,4H,4W]` bzw. `[1,3,2H,2W]` mit downscale.
- [ ] Implementieren, grün, commit.

### Task 3: Runtime-Setup + Modellkatalog

**Files:** `src/paths.rs`, `src/setup.rs`, `src/catalog.rs`.

**Interfaces:** `paths::data_dir() -> PathBuf`; `setup::install(opts: SetupOptions, progress: &dyn Fn(SetupEvent)) -> Result<()>` mit `SetupOptions { gpu: bool }`; `setup::ort_library_path() -> Option<PathBuf>`; `catalog::MODELS: &[ModelInfo]`, `catalog::prepare(name:&str, denoise: f32, build: &BuildOptions) -> Result<PathBuf>` (lädt `.pth` falls nötig, konvertiert, cached unter Hash der Parameter). NVIDIA-Wheels via PyPI-JSON-API: `nvidia-cuda-runtime-cu12`, `nvidia-cublas-cu12`, `nvidia-cudnn-cu12`, `nvidia-cufft-cu12`, `nvidia-curand-cu12`, `nvidia-cuda-nvrtc-cu12` (manylinux x86_64), nur `lib/*.so*` extrahieren.

- [ ] Test `cache_key_changes_with_params`, Test `picks_manylinux_x86_64_wheel` (gegen gespeichertes JSON-Fixture).
- [ ] Manuell: `ki-upscaler setup --cpu` im Container lädt CPU-ORT; `models prepare general` erzeugt `.onnx`.
- [ ] commit.

### Task 4: Engine (ORT-Session, Kachelung)

**Files:** `src/engine.rs`.

**Interfaces:** `Engine::new(model: &Path, opts: EngineOptions) -> Result<Engine>`, `EngineOptions { provider: Provider(Auto|Cuda|TensorRt|Cpu), tile: Option<u32>, overlap: u32, device: i32 }`; `Engine::scale(&self) -> u32` (gemessen); `Engine::process(&mut self, frame: &Rgb16Frame) -> Result<Rgb16Frame>`; `struct Rgb16Frame { width: u32, height: u32, data: Vec<u16> }` (interleaved RGB).

- [ ] Test `tiled_equals_full_frame`: Compact-Fixture-Modell, 96×64-Bild, Kachel 32 + Overlap 8 vs. ohne Kachel → max Δ ≤ 1 (u16-Skala /257).
- [ ] Test `odd_sizes_ok`: 37×23 Bild → 148×92.
- [ ] commit.

### Task 5: Probe + Presets + Zielgröße

**Files:** `src/probe.rs`, `src/presets.rs`.

**Interfaces:** `probe::probe(path) -> Result<MediaInfo>` (`width,height,fps_num,fps_den,frames:u64,duration:f64,color: ColorInfo{matrix,primaries,transfer,range}`, `audio_streams`, `subtitle_streams`); `presets::Preset` enum `Hoch|Maximal|Nvenc|Av1|Prores` mit `encoder_args(&self) -> Vec<String>`, `container_ext()`; `presets::target_size(w,h, box_w:u32, box_h:u32) -> (u32,u32)` (gerade, Seitenverhältnis erhalten).

- [ ] Tests „4K-Box“ (Breite ≤ 3840, Höhe ≤ 2160, gerade): `target_size(1920,1080)=(3840,2160)`, `(1920,800)=(3840,1600)`, `(1440,1080)=(2880,2160)`, `(1281,721)` → beide gerade und ≤ Box.
- [ ] Test probe gegen erzeugtes Testvideo (ffmpeg testsrc, 2 Audiospuren).
- [ ] commit.

### Task 6: Pipeline (Decode → Inferenz → Encode, Segmente, Resume, Mux)

**Files:** `src/pipeline.rs`, `src/manifest.rs`.

**Interfaces:** `pipeline::Job { input, output, model_path, engine: EngineOptions, preset: Preset, target_box: (u32,u32), prefilter: Prefilter{deblock:bool, denoise:u8}, segment_frames: u32, keep_work: bool }`; `pipeline::run(job: &Job, progress: &dyn Fn(Progress), cancel: &AtomicBool) -> Result<()>`; `Progress { done: u64, total: u64, fps: f64, eta_s: f64, stage: Stage }`.

- [ ] E2E-Test (`#[ignore]` falls kein ffmpeg/ORT): 3-s-Testvideo 64×48 mit 2 Audiospuren → Ausgabe hat gleiche Bildzahl, Auflösung, 2 Audiospuren, BT.709-Tags, Dauer ±0,1 s.
- [ ] Resume-Test: Abbruch via `cancel` nach erstem Segment, Neustart → gleiche Bildzahl.
- [ ] Manifest-Mismatch-Test: anderer Preset → Arbeitsordner wird verworfen.
- [ ] Ohne-Audio-Test.
- [ ] commit.

### Task 7: CLI

**Files:** `crates/ki-upscaler/{Cargo.toml,src/main.rs}`. Befehle: `setup [--cpu]`, `models`, `info <video>`, `preview <video> --at <s> -o <png>`, `upscale <in> [-o out] --model --denoise --preset --height --tile --provider --deblock --pre-denoise --segment`. Fortschrittsanzeige in einer Zeile.

- [ ] Manuell im Container: kompletter Lauf auf Testvideo + `preview`.
- [ ] commit.

### Task 8: GUI

**Files:** `crates/ki-upscaler-gui/{Cargo.toml,src/main.rs}`. Datei wählen, Info anzeigen, Einstellungen, Vorschau (Original-Ausschnitt vs. hochskaliert nebeneinander), Start/Abbrechen, Fortschritt, Setup-Button wenn Runtime fehlt. Arbeit im Hintergrund-Thread.

- [ ] Build grün; Screenshot unter Xvfb.
- [ ] commit.

### Task 9: Paketierung + Doku

**Files:** `packaging/ki-upscaler.desktop`, `packaging/icon.svg`, `[package.metadata.deb]`, `scripts/build-deb.sh`, `README.md` (Deutsch).

- [ ] `cargo deb` erzeugt Paket; `dpkg -c` zeigt beide Binaries + .desktop.
- [ ] commit, push.
