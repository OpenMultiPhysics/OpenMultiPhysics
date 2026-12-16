//! A minimal ZIP writer / reader for evidence packs: "stored" (uncompressed) entries only, no ZIP64. Enough to
//! hand a pack folder around as one file and to open it again for verification; other tools can unzip it.

use std::path::{Path, PathBuf};

fn crc32(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            *e = c;
        }
        t
    });
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = t[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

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

fn u16le(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn u32le(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

/// Writes the files below `dir` into `zip_path` (entry names relative to `dir`, prefixed by `prefix/` when given).
pub fn write_zip(dir: &Path, zip_path: &Path, prefix: Option<&str>) -> Result<(), String> {
    let files = list_files(dir)?;
    let mut out: Vec<u8> = vec![];
    let mut central: Vec<u8> = vec![];
    for (rel, abs) in &files {
        let data = std::fs::read(abs).map_err(|e| format!("{}: {e}", abs.display()))?;
        if data.len() > u32::MAX as usize / 2 || out.len() > u32::MAX as usize / 2 {
            return Err("the pack is too large for a plain ZIP file (4 GB): keep it as a folder".into());
        }
        let name = match prefix {
            Some(p) => format!("{p}/{rel}"),
            None => rel.clone(),
        };
        let crc = crc32(&data);
        let off = out.len() as u32;
        // local header
        u32le(&mut out, 0x0403_4b50);
        u16le(&mut out, 20);
        u16le(&mut out, 0x0800); // UTF-8 names
        u16le(&mut out, 0); // stored
        u16le(&mut out, 0);
        u16le(&mut out, 0x21); // 1980-01-01
        u32le(&mut out, crc);
        u32le(&mut out, data.len() as u32);
        u32le(&mut out, data.len() as u32);
        u16le(&mut out, name.len() as u16);
        u16le(&mut out, 0);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&data);
        // central directory entry
        u32le(&mut central, 0x0201_4b50);
        u16le(&mut central, 20);
        u16le(&mut central, 20);
        u16le(&mut central, 0x0800);
        u16le(&mut central, 0);
        u16le(&mut central, 0);
        u16le(&mut central, 0x21);
        u32le(&mut central, crc);
        u32le(&mut central, data.len() as u32);
        u32le(&mut central, data.len() as u32);
        u16le(&mut central, name.len() as u16);
        u16le(&mut central, 0);
        u16le(&mut central, 0);
        u16le(&mut central, 0);
        u16le(&mut central, 0);
        u32le(&mut central, 0);
        u32le(&mut central, off);
        central.extend_from_slice(name.as_bytes());
    }
    let cd_off = out.len() as u32;
    let cd_len = central.len() as u32;
    out.extend_from_slice(&central);
    u32le(&mut out, 0x0605_4b50);
    u16le(&mut out, 0);
    u16le(&mut out, 0);
    u16le(&mut out, files.len() as u16);
    u16le(&mut out, files.len() as u16);
    u32le(&mut out, cd_len);
    u32le(&mut out, cd_off);
    u16le(&mut out, 0);
    if files.len() > u16::MAX as usize {
        return Err("too many files for a plain ZIP file".into());
    }
    std::fs::write(zip_path, out).map_err(|e| format!("{}: {e}", zip_path.display()))
}

fn rd16(b: &[u8], o: usize) -> Result<usize, String> {
    b.get(o..o + 2).map(|x| u16::from_le_bytes([x[0], x[1]]) as usize).ok_or_else(|| "truncated ZIP file".to_string())
}

fn rd32(b: &[u8], o: usize) -> Result<usize, String> {
    b.get(o..o + 4)
        .map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]) as usize)
        .ok_or_else(|| "truncated ZIP file".to_string())
}

/// Extracts a ZIP written by [`write_zip`] (stored entries) into `dest`; returns the single top-level folder
/// name when all entries share one. Refuses names that would leave `dest` and compressed entries.
pub fn extract_zip(zip_path: &Path, dest: &Path) -> Result<Option<String>, String> {
    let b = std::fs::read(zip_path).map_err(|e| format!("{}: {e}", zip_path.display()))?;
    let eocd = (0..b.len().saturating_sub(21))
        .rev()
        .take(70_000)
        .find(|&i| b[i..i + 4] == [0x50, 0x4b, 0x05, 0x06])
        .ok_or("not a ZIP file")?;
    let n = rd16(&b, eocd + 10)?;
    let mut p = rd32(&b, eocd + 16)?;
    let mut tops = std::collections::BTreeSet::new();
    let mut all_have_top = true;
    for _ in 0..n {
        if rd32(&b, p)? != 0x0201_4b50 {
            return Err("damaged ZIP central directory".into());
        }
        let method = rd16(&b, p + 10)?;
        let crc = rd32(&b, p + 16)?;
        let csize = rd32(&b, p + 20)?;
        let nlen = rd16(&b, p + 28)?;
        let elen = rd16(&b, p + 30)?;
        let clen = rd16(&b, p + 32)?;
        let lho = rd32(&b, p + 42)?;
        let name = String::from_utf8_lossy(b.get(p + 46..p + 46 + nlen).ok_or("truncated ZIP file")?).into_owned();
        p += 46 + nlen + elen + clen;
        if name.ends_with('/') {
            continue;
        }
        if method != 0 {
            return Err(format!("'{name}' is compressed: unzip the pack with a ZIP tool and verify the folder"));
        }
        // only plain relative names: no drive letters or other ':' (absolute on Windows), no '\\', no '..'
        let plain = Path::new(&name).components().all(|c| matches!(c, std::path::Component::Normal(_)));
        if name.starts_with('/')
            || name.contains(['\\', ':'])
            || name.split('/').any(|s| s == ".." || s.is_empty())
            || !plain
            || Path::new(&name).is_absolute()
        {
            return Err(format!("unsafe entry name '{name}'"));
        }
        let lnlen = rd16(&b, lho + 26)?;
        let lelen = rd16(&b, lho + 28)?;
        let start = lho + 30 + lnlen + lelen;
        let data = b.get(start..start + csize).ok_or("truncated ZIP file")?;
        if crc32(data) as usize != crc {
            return Err(format!("CRC error in '{name}'"));
        }
        match name.split_once('/') {
            Some((top, _)) => {
                tops.insert(top.to_string());
            }
            None => all_have_top = false,
        }
        let target = dest.join(&name);
        if let Some(d) = target.parent() {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        }
        std::fs::write(&target, data).map_err(|e| format!("{}: {e}", target.display()))?;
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
