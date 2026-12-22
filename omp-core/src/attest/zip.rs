//! A minimal ZIP writer / reader for evidence packs: "stored" (uncompressed) entries only, no ZIP64. Enough to
//! hand a pack folder around as one file and to open it again for verification; other tools can unzip it.

use crate::zipio::{ZipWriter, crc32, is_safe_entry_name, scan_zip};
use std::path::{Path, PathBuf};

/// All files below `dir` as (relative path with `/`, absolute path), sorted.
pub fn list_files(dir: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    fn walk(base: &Path, d: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<(), String> {
        for e in std::fs::read_dir(d).map_err(|e| format!("{}: {e}", d.display()))? {
            let p = e.map_err(|e| e.to_string())?.path();
            if p.is_dir() {
                walk(base, &p, out)?;
            } else {
                let rel = p
                    .strip_prefix(base)
                    .map_err(|e| e.to_string())?
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                out.push((rel, p));
            }
        }
        Ok(())
    }
    let mut v = vec![];
    walk(dir, dir, &mut v)?;
    v.sort();
    Ok(v)
}

/// Writes the files below `dir` into `zip_path` (entry names relative to `dir`, prefixed by `prefix/` when given).
pub fn write_zip(dir: &Path, zip_path: &Path, prefix: Option<&str>) -> Result<(), String> {
    let files = list_files(dir)?;
    let mut w = ZipWriter::new();
    for (rel, abs) in &files {
        let data = std::fs::read(abs).map_err(|e| format!("{}: {e}", abs.display()))?;
        let name = match prefix {
            Some(p) => format!("{p}/{rel}"),
            None => rel.clone(),
        };
        w.add_stored(&name, &data)?;
    }
    let out = w.finish()?;
    std::fs::write(zip_path, out).map_err(|e| format!("{}: {e}", zip_path.display()))
}

/// Extracts a ZIP written by [`write_zip`] (stored entries) into `dest`; returns the single top-level folder
/// name when all entries share one. Refuses names that would leave `dest` and compressed entries.
pub fn extract_zip(zip_path: &Path, dest: &Path) -> Result<Option<String>, String> {
    let b = std::fs::read(zip_path).map_err(|e| format!("{}: {e}", zip_path.display()))?;
    let entries = scan_zip(&b)?;
    let mut tops = std::collections::BTreeSet::new();
    let mut all_have_top = true;
    for entry in entries {
        if entry.name.ends_with('/') {
            continue;
        }
        if entry.method != 0 {
            return Err(format!("'{}' is compressed: unzip the pack with a ZIP tool and verify the folder", entry.name));
        }
        if !is_safe_entry_name(&entry.name) {
            return Err(format!("unsafe entry name '{}'", entry.name));
        }
        if entry.raw.len() != entry.size || crc32(entry.raw) != entry.crc {
            return Err(format!("CRC error in '{}'", entry.name));
        }
        match entry.name.split_once('/') {
            Some((top, _)) => {
                tops.insert(top.to_string());
            }
            None => all_have_top = false,
        }
        let target = dest.join(&entry.name);
        if let Some(d) = target.parent() {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        }
        std::fs::write(&target, entry.raw).map_err(|e| format!("{}: {e}", target.display()))?;
    }
    Ok(if all_have_top && tops.len() == 1 { tops.into_iter().next() } else { None })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsafe_entry_names_are_refused() {
        let dir = std::env::temp_dir().join(format!("omp-zip-slip-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for bad in ["C:/Users/x/evil", "a/../b", "/abs", "a\\b", "a/b:c"] {
            let src = dir.join("src");
            let _ = std::fs::remove_dir_all(&src);
            std::fs::create_dir_all(&src).unwrap();
            let z = dir.join("t.zip");
            // a ZIP whose single entry carries the unsafe name
            let mut b: Vec<u8> = Vec::new();
            let data = b"x";
            let name = bad.as_bytes();
            let crc = crc32(data);
            b.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            b.extend_from_slice(&crc.to_le_bytes());
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&(name.len() as u16).to_le_bytes());
            b.extend_from_slice(&[0, 0]);
            b.extend_from_slice(name);
            b.extend_from_slice(data);
            let cd = b.len();
            b.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02, 20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            b.extend_from_slice(&crc.to_le_bytes());
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&(name.len() as u16).to_le_bytes());
            b.extend_from_slice(&[0; 12]);
            b.extend_from_slice(&0u32.to_le_bytes());
            b.extend_from_slice(name);
            let cd_len = b.len() - cd;
            b.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0, 1, 0, 1, 0]);
            b.extend_from_slice(&(cd_len as u32).to_le_bytes());
            b.extend_from_slice(&(cd as u32).to_le_bytes());
            b.extend_from_slice(&[0, 0]);
            std::fs::write(&z, &b).unwrap();
            let e = extract_zip(&z, &src).unwrap_err();
            assert!(e.contains("unsafe entry name"), "{bad}: {e}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn crc_of_check_string() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }
}
