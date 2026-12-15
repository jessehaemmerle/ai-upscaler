# KI-Upscaler

Skaliert Videos lokal mit KI hoch: 1080p mit niedriger Bitrate wird zu 4K
(3840×2160) in sehr hoher Qualität. Die App läuft komplett auf dem eigenen
Rechner, gedacht für eine NVIDIA-GPU mit 12 GB VRAM unter Ubuntu.

![Vorher/Nachher-Vergleich in der App](docs/screenshot.png)

## Was die App macht

1. **Dekodieren** mit ffmpeg in 16 bit pro Kanal, mit korrekter Farbmatrix
   (BT.709 für HD). Optional werden Blockartefakte vorab geglättet und
   zeitlich entrauscht.
2. **KI-Hochskalierung** mit Real-ESRGAN über ONNX Runtime auf der GPU (CUDA,
   optional TensorRT, FP16). Für 1080p → 4K rechnet das Modell 4× und
   verkleinert danach auf der GPU mit Lanczos-3 auf 2× (Supersampling). Das
   reduziert Kanten-Treppen und KI-Artefakte.
3. **Kodieren** in Abschnitten (standardmäßig 600 Bilder). Ein Abbruch, auch
   nach Stunden, verliert höchstens den laufenden Abschnitt. Ein erneuter
   Start mit gleichen Einstellungen setzt dort fort.
4. **Zusammenfügen** ohne Neukodierung: Alle Tonspuren, Untertitel, Kapitel
   und Metadaten werden übernommen. Der Ton-Bild-Versatz der Quelle bleibt
   exakt erhalten. In .mp4/.mov werden Text-Untertitel nach mov_text
   gewandelt; Bild-Untertitel (PGS, VobSub) passen nur in .mkv, darauf weist
   die App hin.

Halbbildmaterial (z. B. 1080i-TV-Aufnahmen) wird erkannt und vorab mit
`bwdif` in Vollbilder umgerechnet.

## Installation

Voraussetzungen:
- Ubuntu 24.04 oder neuer (x86_64); nötig ist ffmpeg ≥ 5.1, Ubuntu 22.04
  liefert nur 4.4
- NVIDIA-Treiber ≥ 525 (empfohlen ≥ 550), zum Beispiel über
  `sudo ubuntu-drivers install`
- ffmpeg

Der Paketbau läuft auf einem Rechner mit Rust (≥ 1.95), am besten direkt auf
dem Zielrechner; das Paket verlangt die glibc-Version des Build-Systems. Ergebnis ist
`target/deb/ki-upscaler_<version>_amd64.deb`:

```bash
./scripts/build-deb.sh
```

```bash
sudo apt install ./target/deb/ki-upscaler_0.1.0_amd64.deb
```

Danach einmalig die GPU-Laufzeit einrichten, entweder in der App über
„GPU-Laufzeit einrichten“ oder so:

```bash
ki-upscaler setup
```

Die Einrichtung lädt etwa 2 GB nach `~/.local/share/ki-upscaler/`:
- ONNX Runtime 1.32 (CUDA-12-Build, von GitHub)
- cuDNN, cuBLAS, cuRAND, CUDA-Runtime und NVRTC als offizielle NVIDIA-Pakete
  von PyPI
- die Real-ESRGAN-Modelle, mit SHA-256 geprüft

Alle Downloads haben feste Versionen und werden per SHA-256 geprüft.
Systemweit wird nichts außer dem Treiber gebraucht, Python ebenfalls nicht.

TensorRT (optional, schnellste Inferenz) wird nicht automatisch geladen, da
NVIDIA es nicht als normales PyPI-Paket anbietet. Wer TensorRT 10 für CUDA 12
installiert hat (z. B. aus NVIDIAs Paketquelle, Paket `libnvinfer10`), kann
`--provider tensorrt` wählen. Die erste Ausführung baut dann einige Minuten
lang die TensorRT-Engine; sie wird zwischengespeichert.

## Bedienung

### Desktop-App

„KI-Upscaler“ im Anwendungsmenü starten. Dann ein Video in das Fenster
ziehen oder über „Video öffnen“ wählen. „Vorschau rechnen“ zeigt ein
Einzelbild links klassisch (Lanczos) und rechts per KI hochskaliert. Den
gelben Teiler ziehen zum Vergleichen, „100 %“ zeigt Pixel 1:1. Passen die
Einstellungen, auf „Hochskalieren“ klicken.

### Kommandozeile

```bash
ki-upscaler upscale film.mkv
```

Das erzeugt `film.4k.mkv`. Mehrere Dateien gehen auch, zum Beispiel
`ki-upscaler upscale *.mp4`.

Videoeigenschaften und Zielgröße ansehen:

```bash
ki-upscaler info film.mkv
```

Einstellungen an einem Einzelbild bei Minute 2 testen. Das schreibt
`test-ki.png` und `test-lanczos.png`:

```bash
ki-upscaler preview film.mkv --at 120 -o test.png --denoise 30
```

Maximale Qualität, mit Vorfiltern gegen Blockartefakte:

```bash
ki-upscaler upscale film.mkv --model quality --preset maximal --deblock
```

Strg+C bricht sauber ab. Derselbe Befehl setzt später fort.

| Option | Bedeutung |
|---|---|
| `--model` | `general` (Standard), `quality`, `quality-x2`, `anime` oder Pfad zu `.pth`/`.onnx` |
| `--denoise 0–100` | Entrauschen (nur `general`): 0 behält Korn, 100 glättet stark. Standard 50 |
| `--preset` | `hoch`, `maximal`, `nvenc`, `av1`, `prores` (siehe unten) |
| `--deblock` | Blockartefakte vor der KI glätten (bei sehr niedriger Bitrate) |
| `--pre-denoise 0–3` | zeitliches Entrauschen vorab, gegen flimmerndes Rauschen |
| `--box 3840x2160` | Zielbox; das Seitenverhältnis bleibt erhalten |
| `--provider` | `auto`, `cuda`, `tensorrt`, `cpu` |
| `--tile N` | Kachelgröße bei VRAM-Mangel (z. B. 512) |
| `--segment N` | Bilder pro Abschnitt (Fortsetzungs-Raster), Standard 600 |

## Modelle

| ID | Modell | Wofür |
|---|---|---|
| `general` | realesr-general-x4v3 (+ wdn) | **Standard.** Schnell, trainiert auf komprimiertem Material, Entrauschen stufenlos per Gewichts-Interpolation |
| `quality` | RealESRGAN_x4plus | Stärkste Rekonstruktion, etwa 10× langsamer; läuft automatisch in Kacheln (768 px, 96 px Überlappung, nahtlos) |
| `quality-x2` | RealESRGAN_x2plus | Rechnet direkt 2×, schont feine Texturen |
| `anime` | realesr-animevideov3 | Zeichentrick, Anime |

Eigene Modelle im SRVGGNetCompact- oder RRDBNet-Format (z. B. von
OpenModelDB) lassen sich als `.pth` angeben; sie werden automatisch nach
ONNX konvertiert. `.onnx`-Modelle mit Eingang `[1,3,H,W]` gehen direkt.

## Qualitätsprofile

| Profil | Encoder | Einstellung | Einsatz |
|---|---|---|---|
| `hoch` | x265 10 bit | CRF 14, slow, psy-rd, ohne SAO | visuell verlustfrei, **empfohlen** |
| `maximal` | x265 10 bit | CRF 10 | sehr hohe Bitrate, Archiv |
| `nvenc` | NVENC HEVC 10 bit | p7, CQ 14, Multipass | deutlich schneller, etwas größer |
| `av1` | SVT-AV1 10 bit | CRF 16, preset 4 | kleinste Dateien, langsam |
| `prores` | ProRes 422 HQ | `.mov` | Schnittformat, riesige Dateien |

Zur „höchstmöglichen Bitrate“: Ab „visuell verlustfrei“ (`hoch`) macht mehr
Bitrate das Bild nicht besser, nur die Datei größer. `maximal` und `prores`
sind für Archiv und Weiterbearbeitung gedacht.

## Was man erwarten kann

- **Geschwindigkeit:** Hängt vom Modell ab und ist hier nicht gemessen; die
  Entwicklungsumgebung hatte keine GPU. Grob geschätzt schafft `general` auf
  einer 12-GB-Karte der RTX-30/40-Klasse einige Bilder pro Sekunde und
  `quality` unter 1 Bild/s. Ein Spielfilm kann also viele Stunden dauern;
  dafür gibt es das Fortsetzen.
- **Grenzen:** Die KI rechnet Bild für Bild. Bei sehr starkem Rauschen kann
  feines Detail leicht flimmern; `--pre-denoise 1` hilft. HDR-Material
  (PQ/HLG) wird abgelehnt statt mit falschen Farben ausgegeben.

## Fehlerbehebung

- **„CUDA nicht verfügbar … rechne auf der CPU“:** Treiber prüfen
  (`nvidia-smi`) und `ki-upscaler setup` erneut ausführen. Mit
  `--provider cuda` erscheint die genaue Fehlermeldung.
- **Zu wenig Grafikspeicher:** `--tile 512` oder `--tile 384` setzen.
- **Vorhandene Datei:** Die App überschreibt nichts ungefragt; dafür
  `--overwrite` bzw. in der App „Vorhandene Datei überschreiben“.
- **Eigenes ffmpeg:** `KI_UPSCALER_FFMPEG` und `KI_UPSCALER_FFPROBE` auf die
  Programme zeigen lassen.
- **Dateiauswahl öffnet sich nicht:** Die App nutzt das XDG-Portal
  (`xdg-desktop-portal`). Alternativ das Video ins Fenster ziehen.

## Entwicklung

```bash
./scripts/fetch-test-models.sh
```

```bash
cargo test
```

`scripts/fetch-test-models.sh` lädt die Gewichte und eine CPU-ONNX-Runtime
nach `test-models/`. `cargo test` braucht ffmpeg und läuft komplett auf der
CPU.

Die ONNX-Konvertierung lässt sich gegen PyTorch prüfen (braucht torch,
spandrel, onnx und onnxruntime):

```bash
python3 tools/verify_models.py
```

Aufbau:
- `crates/upscaler-core`: `.pth`-Leser (sichere Pickle-VM), ONNX-Graph-Bau,
  Engine mit Kachelung, ffmpeg-Pipeline, Setup
- `crates/ki-upscaler`: Kommandozeile
- `crates/ki-upscaler-gui`: Desktop-App (egui)

## Lizenzen

Dieser Code steht unter der GPL-3.0 (siehe `LICENSE`). Die Real-ESRGAN-Modelle
(BSD-3-Clause, Xintao Wang u. a.), ONNX Runtime (MIT) und die
NVIDIA-Bibliotheken (NVIDIA-Lizenz) werden nicht mitgeliefert; `setup` lädt
sie direkt aus den offiziellen Quellen auf den eigenen Rechner.
