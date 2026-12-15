#!/usr/bin/env bash
# Lädt die Real-ESRGAN-Gewichte für die Tests nach ./test-models
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p test-models
base=https://github.com/xinntao/Real-ESRGAN/releases/download
for u in v0.2.5.0/realesr-general-x4v3.pth v0.2.5.0/realesr-general-wdn-x4v3.pth \
         v0.1.0/RealESRGAN_x4plus.pth v0.2.1/RealESRGAN_x2plus.pth v0.2.5.0/realesr-animevideov3.pth; do
  f=test-models/$(basename "$u")
  [ -s "$f" ] || curl -fsSL -o "$f" "$base/$u"
done
