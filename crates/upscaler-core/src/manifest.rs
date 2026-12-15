//! Fortschritts-Manifest im Arbeitsordner: erlaubt das Fortsetzen
//! abgebrochener Läufe, aber nur mit identischen Einstellungen.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Manifest {
    /// Alles, was das Ergebnis beeinflusst (Eingabe, Modell, Profil, …).
    pub fingerprint: String,
    pub segment_frames: u32,
    /// Anzahl fertig kodierter Segmente (seg_00000 … seg_{n-1}).
    pub segments_done: u32,
}

impl Manifest {
    pub fn path(work: &Path) -> PathBuf {
        work.join("manifest.json")
    }

    pub fn load(work: &Path) -> Option<Manifest> {
        let s = std::fs::read_to_string(Self::path(work)).ok()?;
        serde_json::from_str(&s).ok()
    }

    /// Atomar schreiben (tmp + rename), damit ein Absturz nichts zerstört.
    pub fn save(&self, work: &Path) -> Result<()> {
        let tmp = work.join("manifest.json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        std::fs::rename(tmp, Self::path(work))?;
        Ok(())
    }
}

pub fn segment_path(work: &Path, index: u32) -> PathBuf {
    work.join(format!("seg_{index:05}.mkv"))
}
