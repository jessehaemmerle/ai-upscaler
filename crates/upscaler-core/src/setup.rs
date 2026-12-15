//! Einrichtung der Laufzeit: ONNX Runtime (CUDA-12-Build von GitHub) und die
//! NVIDIA-Bibliotheken (offizielle Wheels von PyPI) werden in
//! `~/.local/share/ki-upscaler/runtime` entpackt. Nur der NVIDIA-Treiber muss
//! systemweit installiert sein.

use crate::paths;
use anyhow::{anyhow, bail, Context, Result};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub const ORT_VERSION: &str = "1.32.0";

/// Ein fest gewähltes Wheel von PyPI (Version und SHA-256 des Linux-x86_64-Wheels).
#[derive(Debug, Clone, Copy)]
pub struct PinnedWheel {
    pub package: &'static str,
    pub version: &'static str,
    pub sha256: &'static str,
}

/// NVIDIA-Pakete, die der CUDA-Provider von ONNX Runtime 1.32 (CUDA 12) braucht.
/// Feste Versionen: reproduzierbare Installation, keine Überraschungen durch
/// neue CUDA-Releases mit höheren Treiberanforderungen.
pub const CUDA_WHEELS: &[PinnedWheel] = &[
    PinnedWheel { package: "nvidia-cuda-runtime-cu12", version: "12.9.79", sha256: "25bba2dfb01d48a9b59ca474a1ac43c6ebf7011f1b0b8cc44f54eb6ac48a96c3" },
    PinnedWheel { package: "nvidia-cublas-cu12", version: "12.9.3.13", sha256: "d7d51055f161b317c7105ddaae90e71eda059026074ffef93cf7cde2886bfe72" },
    PinnedWheel { package: "nvidia-curand-cu12", version: "10.3.10.19", sha256: "49b274db4780d421bd2ccd362e1415c13887c53c214f0d4b761752b8f9f6aa1e" },
    PinnedWheel { package: "nvidia-cudnn-cu12", version: "9.29.0.40", sha256: "d9b9184290e7f9997bcd7ccaef4e992f7f736e0717755bbd6002afac611e97aa" },
    PinnedWheel { package: "nvidia-cuda-nvrtc-cu12", version: "12.9.86", sha256: "210cf05005a447e29214e9ce50851e83fc5f4358df8b453155d5e1918094dcb4" },
];

/// Dateiname und SHA-256 des ONNX-Runtime-Archivs.
pub fn ort_archive(flavor: Flavor) -> (String, &'static str) {
    match flavor {
        Flavor::Cuda => (
            format!("onnxruntime-linux-x64-gpu_cuda12-{ORT_VERSION}.tgz"),
            "78d4893569fb3a9ed61cb860a89241133c33e09b08d25043a1b6e72bd918099b",
        ),
        Flavor::Cpu => (
            format!("onnxruntime-linux-x64-{ORT_VERSION}.tgz"),
            "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503",
        ),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flavor {
    /// NVIDIA-GPU über CUDA (und optional TensorRT).
    Cuda,
    /// Nur CPU (langsam, zum Testen).
    Cpu,
}

impl Flavor {
    fn as_str(self) -> &'static str {
        match self {
            Flavor::Cuda => "cuda",
            Flavor::Cpu => "cpu",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SetupOptions {
    pub flavor: Flavor,
}

#[derive(Debug, Clone)]
pub enum SetupEvent {
    Step(String),
    Download { name: String, done: u64, total: u64 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct WheelFile {
    pub filename: String,
    pub url: String,
    pub sha256: String,
}

/// Wählt aus einer PyPI-JSON-Antwort das Linux-x86_64-Wheel.
pub fn pick_wheel(json: &serde_json::Value) -> Option<WheelFile> {
    json["urls"].as_array()?.iter().find_map(|u| {
        let filename = u["filename"].as_str()?;
        let ok = u["packagetype"].as_str() == Some("bdist_wheel")
            && filename.contains("manylinux")
            && filename.contains("x86_64");
        if !ok {
            return None;
        }
        Some(WheelFile {
            filename: filename.to_string(),
            url: u["url"].as_str()?.to_string(),
            sha256: u["digests"]["sha256"].as_str()?.to_string(),
        })
    })
}

pub(crate) fn agent() -> ureq::Agent {
    use ureq::tls::{RootCerts, TlsConfig};
    ureq::Agent::config_builder()
        // System-Zertifikatsspeicher statt eingebauter Liste (wichtig hinter Firmen-Proxys)
        .tls_config(TlsConfig::builder().root_certs(RootCerts::PlatformVerifier).build())
        .timeout_connect(Some(std::time::Duration::from_secs(30)))
        .user_agent(concat!("ki-upscaler/", env!("CARGO_PKG_VERSION")))
        .build()
        .into()
}

/// Lädt `url` nach `dest` (atomar über `.part`), prüft optional SHA-256.
pub fn download(url: &str, dest: &Path, sha256: Option<&str>, progress: &dyn Fn(SetupEvent)) -> Result<()> {
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let name = dest.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let resp = agent().get(url).call().with_context(|| format!("Download {url}"))?;
    let total = resp.body().content_length().unwrap_or(0);
    let mut reader = resp.into_body().into_reader();
    let part = dest.with_extension("part");
    let mut file = std::fs::File::create(&part)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut done = 0u64;
    let mut last_report = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        file.write_all(&buf[..n])?;
        done += n as u64;
        if done - last_report > (4 << 20) || done == total {
            last_report = done;
            progress(SetupEvent::Download { name: name.clone(), done, total });
        }
    }
    file.sync_all()?;
    drop(file);
    if let Some(want) = sha256 {
        let got = format!("{:x}", hasher.finalize());
        if !got.eq_ignore_ascii_case(want) {
            let _ = std::fs::remove_file(&part);
            bail!("Prüfsumme von {name} stimmt nicht (erwartet {want}, erhalten {got})");
        }
    }
    std::fs::rename(&part, dest)?;
    Ok(())
}

/// SHA-256 einer Datei als Hex.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h)?;
    Ok(format!("{:x}", h.finalize()))
}

fn pypi_json(package: &str, version: Option<&str>) -> Result<serde_json::Value> {
    let url = match version {
        Some(v) => format!("https://pypi.org/pypi/{package}/{v}/json"),
        None => format!("https://pypi.org/pypi/{package}/json"),
    };
    let body = agent().get(&url).call()?.into_body().read_to_string()?;
    Ok(serde_json::from_str(&body)?)
}

fn is_shared_lib(name: &str) -> bool {
    let base = name.rsplit('/').next().unwrap_or(name);
    base.starts_with("lib") && (base.ends_with(".so") || base.contains(".so."))
}

/// Entpackt alle `lib*.so*` eines Wheels flach nach `dest`.
fn extract_wheel_libs(wheel: &Path, dest: &Path) -> Result<usize> {
    let mut zip = zip::ZipArchive::new(std::fs::File::open(wheel)?)?;
    let mut n = 0;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        let name = entry.name().to_string();
        if entry.is_dir() || !is_shared_lib(&name) {
            continue;
        }
        let base = name.rsplit('/').next().unwrap();
        let mut out = std::fs::File::create(dest.join(base))?;
        std::io::copy(&mut entry, &mut out)?;
        n += 1;
    }
    Ok(n)
}

/// Entpackt `lib/*.so*` (inkl. Symlinks) aus dem ONNX-Runtime-Archiv.
fn extract_ort(tgz: &Path, dest: &Path) -> Result<()> {
    let mut ar = tar::Archive::new(flate2::read::GzDecoder::new(std::fs::File::open(tgz)?));
    for entry in ar.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.into_owned();
        let s = path.to_string_lossy();
        if s.contains("/lib/") && is_shared_lib(&s) {
            let base = path.file_name().unwrap().to_owned();
            entry.unpack(dest.join(base))?;
        }
    }
    Ok(())
}

/// Installiert die Laufzeit. Bereits installierte Laufzeit wird ersetzt.
pub fn install(opts: SetupOptions, progress: &dyn Fn(SetupEvent)) -> Result<()> {
    let data = paths::data_dir();
    let downloads = data.join("downloads");
    let staging = data.join("runtime.new");
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging)?;

    let (ort_name, ort_sha) = ort_archive(opts.flavor);
    progress(SetupEvent::Step(format!("ONNX Runtime {ORT_VERSION} laden")));
    let tgz = downloads.join(&ort_name);
    if !tgz.exists() || sha256_file(&tgz).ok().as_deref() != Some(ort_sha) {
        let url = format!("https://github.com/microsoft/onnxruntime/releases/download/v{ORT_VERSION}/{ort_name}");
        download(&url, &tgz, Some(ort_sha), progress)?;
    }
    extract_ort(&tgz, &staging).context("ONNX Runtime entpacken")?;

    if opts.flavor == Flavor::Cuda {
        for w in CUDA_WHEELS {
            progress(SetupEvent::Step(format!("{} {} laden", w.package, w.version)));
            let json = pypi_json(w.package, Some(w.version))?;
            let wheel = pick_wheel(&json).ok_or_else(|| anyhow!("kein Linux-Wheel für {}", w.package))?;
            if !wheel.sha256.eq_ignore_ascii_case(w.sha256) {
                bail!("{} {}: PyPI meldet eine andere Prüfsumme als erwartet – Abbruch", w.package, w.version);
            }
            let file = downloads.join(&wheel.filename);
            if !file.exists() || sha256_file(&file).ok().as_deref() != Some(w.sha256) {
                download(&wheel.url, &file, Some(w.sha256), progress)?;
            }
            let n = extract_wheel_libs(&file, &staging).with_context(|| format!("{} entpacken", w.package))?;
            if n == 0 {
                bail!("{} enthielt keine Bibliotheken", w.package);
            }
            let _ = std::fs::remove_file(&file);
        }
    }
    std::fs::write(staging.join("flavor"), opts.flavor.as_str())?;
    let runtime = paths::runtime_dir();
    let _ = std::fs::remove_dir_all(&runtime);
    std::fs::rename(&staging, &runtime)?;
    let _ = std::fs::remove_file(&tgz);
    progress(SetupEvent::Step("Laufzeit installiert".into()));
    Ok(())
}

/// Installierte Variante, falls vorhanden.
pub fn installed_flavor() -> Option<Flavor> {
    match std::fs::read_to_string(paths::runtime_dir().join("flavor")).ok()?.trim() {
        "cuda" => Some(Flavor::Cuda),
        "cpu" => Some(Flavor::Cpu),
        _ => None,
    }
}

/// Pfad zu `libonnxruntime.so`: `ORT_DYLIB_PATH` oder die installierte Laufzeit.
pub fn ort_library_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from).filter(|p| p.exists()) {
        return Some(p);
    }
    let p = paths::runtime_dir().join("libonnxruntime.so");
    p.exists().then_some(p)
}

/// Startet das Programm neu, damit eine frisch installierte Laufzeit über
/// `LD_LIBRARY_PATH` gefunden wird. Kehrt nur im Fehlerfall zurück.
pub fn restart_with_runtime() -> std::io::Error {
    use std::os::unix::process::CommandExt;
    let rt = paths::runtime_dir().to_string_lossy().into_owned();
    let current = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
    let new = if current.is_empty() { rt } else { format!("{rt}:{current}") };
    match std::env::current_exe() {
        Ok(exe) => std::process::Command::new(exe)
            .args(std::env::args_os().skip(1))
            .env("LD_LIBRARY_PATH", new)
            .env("KI_UPSCALER_REEXEC", "1")
            .exec(),
        Err(e) => e,
    }
}

/// Startet den Prozess einmal neu, damit `LD_LIBRARY_PATH` die Laufzeit
/// enthält (die CUDA-Provider-Bibliothek findet cuDNN/cuBLAS sonst nicht).
/// Kehrt nur zurück, wenn kein Neustart nötig war.
pub fn ensure_library_path() {
    use std::os::unix::process::CommandExt;
    let runtime = paths::runtime_dir();
    if !runtime.join("libonnxruntime.so").exists() || std::env::var_os("KI_UPSCALER_REEXEC").is_some() {
        return;
    }
    let current = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
    let rt = runtime.to_string_lossy();
    if current.split(':').any(|p| p == rt) {
        return;
    }
    let new = if current.is_empty() { rt.to_string() } else { format!("{rt}:{current}") };
    let Ok(exe) = std::env::current_exe() else { return };
    let err = std::process::Command::new(exe)
        .args(std::env::args_os().skip(1))
        .env("LD_LIBRARY_PATH", new)
        .env("KI_UPSCALER_REEXEC", "1")
        .exec();
    eprintln!("Neustart mit LD_LIBRARY_PATH fehlgeschlagen: {err}");
}
