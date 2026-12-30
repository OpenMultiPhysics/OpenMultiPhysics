//! ROM files (`.omprom`): gzip-compressed JSON of a field ROM or a reduced dynamical system.

use super::field_rom::FieldRomFile;
use super::opinf::ReducedSystem;
use super::pino::PinoFile;
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::Path;

/// Content of a `.omprom` file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "rom", rename_all = "snake_case")]
pub enum RomFile {
    /// parametric field ROM ([`super::FieldRom`])
    Field(FieldRomFile),
    /// reduced dynamical system ([`ReducedSystem`], from operator inference or DMD)
    System(ReducedSystem),
    /// physics-informed neural operator ROM ([`super::PinoModel`])
    Pino(PinoFile),
}

/// Writes `value` as gzip-compressed JSON (plain JSON when the path ends in `.json`).
pub fn write_gz_json(path: &Path, value: &RomFile) -> Result<(), String> {
    let json = serde_json::to_vec(value).map_err(|e| format!("cannot serialize the ROM: {e}"))?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let bytes = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")) {
        json
    } else {
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&json).map_err(|e| format!("cannot compress the ROM: {e}"))?;
        enc.finish().map_err(|e| format!("cannot compress the ROM: {e}"))?
    };
    std::fs::write(path, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// Reads a file written by [`write_gz_json`] (gzip or plain JSON, detected from the content).
pub fn read_gz_json(path: &Path) -> Result<RomFile, String> {
    let raw = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    from_bytes(&raw).map_err(|e| format!("{}: {e}", path.display()))
}

/// Parses the bytes of a `.omprom` file.
pub fn from_bytes(raw: &[u8]) -> Result<RomFile, String> {
    let json = if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        let mut s = Vec::new();
        GzDecoder::new(raw).read_to_end(&mut s).map_err(|e| format!("not a valid gzip ROM file: {e}"))?;
        s
    } else {
        raw.to_vec()
    };
    serde_json::from_slice(&json).map_err(|e| format!("not a valid ROM file: {e}"))
}

/// Saves a reduced system.
pub fn save_system(path: &Path, sys: &ReducedSystem) -> Result<(), String> {
    write_gz_json(path, &RomFile::System(sys.clone()))
}

/// Loads a reduced system.
pub fn load_system(path: &Path) -> Result<ReducedSystem, String> {
    match read_gz_json(path)? {
        RomFile::System(s) => Ok(s),
        RomFile::Field(_) | RomFile::Pino(_) => {
            Err(format!("{} holds a field/PINO ROM, not a reduced dynamical system", path.display()))
        }
    }
}
