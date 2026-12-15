# KI-Upscaler – Design

Status: vom Nutzer freigegeben (2026-12-15), Ziel-GPU: NVIDIA.

## Absicht

1080p-Videos mit niedriger Bitrate (sichtbare H.264/H.265-Kompressionsartefakte)
lokal per KI auf 4K (3840×2160) hochskalieren und in sehr hoher Qualität
speichern. Zielsystem: Ubuntu, NVIDIA-GPU mit 12 GB VRAM, Ryzen 7 5700
(8C/16T), 32 GB RAM.

## Ziele

- Bestmögliche Bildqualität für komprimiertes 1080p-Material: Artefakte entfernen,
  Details rekonstruieren, Farben korrekt (BT.709) erhalten.
- Ausführbare Ubuntu-App: Desktop-GUI und CLI, als `.deb` installierbar.
- Lokal, ohne Cloud. Kein Python auf dem Zielsystem nötig.
- Robust bei Läufen über viele Stunden: Abbruch → fortsetzen.

## Nicht-Ziele

- Zeitlich-rekurrente Video-SR-Modelle (BasicVSR++ etc.): bei 1080p-Eingabe auf
  12 GB nicht praktikabel; wir arbeiten pro Bild mit optionaler zeitlicher
  Vorfilterung.
- AMD/Intel-GPUs (CPU-Fallback funktioniert, aber langsam).
- Frame-Interpolation, HDR-Konvertierung.

## Anti-Ziele

- Falsche Farben (BT.601/709-Verwechslung), Audio-Desync, verlorene Tonspuren
  oder Untertitel.
- Ein Absturz nach 10 Stunden, der alles verwirft.
- Eine Installation, die den Nutzer durch CUDA/cuDNN-Versionshölle schickt.

## Ansätze (betrachtet)

1. **Python + PyTorch** (spandrel, torch.compile). Einfach, aber mehrere GB
   Installation, Python-Abhängigkeitspflege beim Nutzer.
2. **Rust + ONNX Runtime (CUDA/TensorRT-EP), Modelle nativ in Rust nach ONNX
   konvertiert** – gewählt. Ein Binary, ORT und CUDA-Libs werden vom Setup aus
   offiziellen Quellen (GitHub-Release von ONNX Runtime, NVIDIA-Wheels auf
   PyPI) in ein App-Verzeichnis geladen. Nur der NVIDIA-Treiber muss installiert
   sein.
3. **Rust + ncnn/Vulkan** (realesrgan-ncnn-vulkan). Herstellerunabhängig, aber
   langsamer als CUDA/TensorRT und schlechter in einen Stream-Pipeline
   integrierbar. Verworfen, weil die GPU NVIDIA ist.

## Architektur

Cargo-Workspace:

- `upscaler-core` (Bibliothek)
  - `pth`: Leser für PyTorch-`.pth` (ZIP + Pickle) → benannte f32-Tensoren.
  - `onnx`: minimaler Protobuf-Encoder für ONNX-Modelle.
  - `models`: Architekturen SRVGGNetCompact und RRDBNet als ONNX-Graph;
    Gewichts-Interpolation (DNI) für die Entrausch-Stärke von
    `realesr-general-x4v3` + `-wdn-`; optional FP16-Graph mit FP32-I/O;
    optional angehängter antialiasing-2×-Downscale (separable Lanczos-Faltung
    mit Stride 2) direkt auf der GPU.
  - `catalog`: Modellkatalog (Download-URLs, SHA-256) und Konvertierungs-Cache.
  - `setup`: lädt ONNX Runtime (CUDA-12-Build) und NVIDIA-Libs (cuDNN, cuBLAS,
    cuFFT, cuRAND, CUDA-Runtime, NVRTC) als Wheels von PyPI und entpackt die
    `.so` in `~/.local/share/ki-upscaler/runtime`.
  - `probe`: ffprobe-JSON → Auflösung, FPS, Farbraum, Frameanzahl, Streams.
  - `engine`: ORT-Session (dynamisch geladen), Kachelung mit Überlappung und
    Feathering, Vor-/Nachbearbeitung parallel (rayon).
  - `pipeline`: ffmpeg-Decoder → Inferenz → ffmpeg-Encoder als 3-stufige
    Pipeline mit begrenzten Kanälen (Backpressure); Segmente für Fortsetzen;
    Concat + Remux von Audio/Untertiteln/Kapiteln/Metadaten.
  - `presets`: Encoder-Profile.
- `ki-upscaler` (CLI, clap): `setup`, `models`, `upscale`, `preview`, `info`.
- `ki-upscaler-gui` (egui/eframe): Dateiauswahl, Einstellungen, Vorschau
  Vorher/Nachher, Fortschritt (FPS, Restzeit), Abbrechen/Fortsetzen.
- Paketierung: `cargo-deb`, `.desktop`-Datei, Icon.

## Bildpfad

1. ffmpeg dekodiert → `rgb48le` (16 bit, keine Banding-Verluste), explizite
   Eingangsmatrix aus ffprobe (unmarkiertes HD → BT.709), CFR mit der
   gemessenen Bildrate, damit Bildzahl und Audio synchron bleiben.
   Optionaler Vorfilter gegen Blockartefakte (`deblock`) / zeitliches
   Entrauschen (`hqdn3d`).
2. Modell (4×) → GPU-Downscale 2× → 3840×2160 (bei 1920×1080-Eingabe).
   Andere Seitenverhältnisse: auf Zielbreite/-höhe skaliert, Restanpassung im
   Encoder mit Lanczos.
3. Ausgabe `rgb48le` → ffmpeg → YUV 4:2:0 10 bit, BT.709 markiert.

## Qualitätsprofile

| Profil | Encoder | Einstellungen |
|---|---|---|
| `hoch` (Standard) | libx265 10 bit | CRF 14, preset slow |
| `maximal` | libx265 10 bit | CRF 10, preset slow |
| `nvenc` | hevc_nvenc 10 bit | p7, tune hq, CQ 14 |
| `av1` | libsvtav1 10 bit | CRF 16, preset 4 |
| `prores` | prores_ks | 422 HQ (.mov) |

Oberhalb „visuell verlustfrei“ wächst nur die Datei; das wird in der App erklärt.

## Modelle

| Name | Datei | Zweck |
|---|---|---|
| `general` (Standard) | realesr-general-x4v3 (+wdn) | schnell, für komprimiertes Realmaterial, Entrausch-Regler |
| `quality` | RealESRGAN_x4plus | höchste Qualität, ~10× langsamer |
| `quality-x2` | RealESRGAN_x2plus | natives 2× |
| `anime` | realesr-animevideov3 | Zeichentrick/Anime |
| eigene | beliebige `.onnx` (1×3×H×W, Faktor wird gemessen) | OpenModelDB etc. |

## Fortsetzen

Ausgabe in Segmente (Standard 600 Bilder) in `<ausgabe>.work/`; ein Manifest
hält Einstellungen + fertige Segmente fest. Neustart mit gleichen Einstellungen
überspringt fertige Segmente (Dekodieren und Verwerfen ist billig).
Am Ende: Concat ohne Neukodierung + Remux der Original-Audio/Untertitel.

## Verifikation

- Konverter: Ausgaben der ONNX-Graphen vs. PyTorch-Referenz (nur im
  Entwicklungscontainer) – max. Abweichung < 1e-3.
- Pipeline: Ende-zu-Ende auf CPU-ORT mit kurzem Testvideo (Bildzahl, Dauer,
  Audio vorhanden, Farbmarkierung, Fortsetzen nach Abbruch).
- GPU-Pfad: im Container nicht testbar (keine GPU) – wird so berichtet.

## Dem Bauenden überlassen

Kachelgröße-Heuristik, Thread-Anzahlen, GUI-Layout im Detail.
