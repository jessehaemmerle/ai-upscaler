#!/usr/bin/env bash
# Baut ki-upscaler_<version>_amd64.deb (CLI + Desktop-App) nach target/deb/
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(grep -m1 '^version' Cargo.toml | cut -d'"' -f2)
cargo build --release -p ki-upscaler -p ki-upscaler-gui
root=target/deb/ki-upscaler_${version}_amd64
rm -rf "$root"
install -Dm755 target/release/ki-upscaler      "$root/usr/bin/ki-upscaler"
install -Dm755 target/release/ki-upscaler-gui  "$root/usr/bin/ki-upscaler-gui"
install -Dm644 packaging/ki-upscaler.desktop   "$root/usr/share/applications/ki-upscaler.desktop"
install -Dm644 packaging/ki-upscaler.svg       "$root/usr/share/icons/hicolor/scalable/apps/ki-upscaler.svg"
install -Dm644 README.md                       "$root/usr/share/doc/ki-upscaler/README.md"
install -Dm644 LICENSE                         "$root/usr/share/doc/ki-upscaler/copyright"
strip "$root/usr/bin/"* || true
size=$(du -sk "$root" | cut -f1)
# glibc-Mindestversion aus den gebauten Binärdateien (z. B. 2.35 auf Ubuntu 22.04)
glibc=$(objdump -T "$root/usr/bin/"* | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1 | cut -d_ -f2)
mkdir -p "$root/DEBIAN"
cat > "$root/DEBIAN/control" <<CTRL
Package: ki-upscaler
Version: ${version}
Section: video
Priority: optional
Architecture: amd64
Installed-Size: ${size}
Depends: ffmpeg (>= 7:5.1), libc6 (>= ${glibc}), libgl1, libegl1, libxkbcommon-x11-0
Recommends: xdg-desktop-portal
Maintainer: Jesse Hämmerle
Description: KI-Video-Upscaler (1080p zu 4K) mit Real-ESRGAN
 Skaliert Videos lokal mit Real-ESRGAN auf NVIDIA-GPUs hoch und kodiert
 sie in hoher Qualität (HEVC/AV1 10 bit, ProRes). Ton, Untertitel und
 Kapitel werden übernommen; abgebrochene Läufe lassen sich fortsetzen.
 Nach der Installation einmal "ki-upscaler setup" ausführen oder in der
 App "GPU-Laufzeit einrichten" wählen.
CTRL
dpkg-deb --build --root-owner-group "$root" >/dev/null
echo "$root.deb"
