//! Shared pure-Rust ZIP archive reader/writer (stored and deflate, no ZIP64/encryption),
//! IEEE CRC-32, and XML attribute escaping helpers.
//!
//! `kernel` layer: zero dependencies on other `omp-core` modules.

use std::io::{Read, Write};
use std::path::{Component, Path};

// MS-DOS date and time of 1980-01-01 00:00:00 so archives remain reproducible.
const DOS_TIME: u16 = 0;
const DOS_DATE: u16 = (1 << 5) | 1;

/// IEEE CRC-32 checksum of `data`.
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = flate2::Crc::new();
    c.update(data);
    c.sum()
}

/// Escapes text for an XML attribute value (and normalizes ASCII line breaks/tabs to spaces).
pub fn xml_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '"' => o.push_str("&quot;"),
            '\'' => o.push_str("&apos;"),
            '\n' | '\r' | '\t' => o.push(' '),
            c => o.push(c),
        }
    }
    o
}

/// Returns `true` when a ZIP entry name is a plain relative path safe to extract under a directory.
///
/// Rejects leading `/`, drive letters or other `:`, backslashes, empty segments, `..`, and any
/// non-normal path component.
pub fn is_safe_entry_name(name: &str) -> bool {
    let plain = Path::new(name).components().all(|c| matches!(c, Component::Normal(_)));
    !name.starts_with('/')
        && !name.contains(['\\', ':'])
        && !name.split('/').any(|s| s == ".." || s.is_empty())
        && plain
        && !Path::new(name).is_absolute()
}

/// An entry read from a ZIP archive.
#[derive(Clone, Debug)]
pub struct ZipEntry {
    pub name: String,
    pub data: Vec<u8>,
    /// Unix permission bits of the entry (`0` when the archive does not carry them).
    pub mode: u32,
}

/// Parsed central-directory metadata pointing to raw entry payload inside the archive buffer.
pub struct RawZipEntry<'a> {
    pub name: String,
    pub method: u16,
    pub crc: u32,
    pub size: usize,
    pub mode: u32,
    pub raw: &'a [u8],
}

struct Central {
    name: String,
    crc: u32,
    csize: u32,
    size: u32,
    offset: u32,
    method: u16,
    made_by: u16,
    ext_attr: u32,
}

fn put16(b: &mut Vec<u8>, v: u16) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn put32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn get16(b: &[u8], o: usize) -> Result<u16, String> {
    b.get(o..o + 2).map(|s| u16::from_le_bytes([s[0], s[1]])).ok_or_else(|| "truncated zip archive".to_string())
}

fn get32(b: &[u8], o: usize) -> Result<u32, String> {
    b.get(o..o + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| "truncated zip archive".to_string())
}

/// Writes a ZIP archive into memory.
pub struct ZipWriter {
    buf: Vec<u8>,
    central: Vec<Central>,
}

impl Default for ZipWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl ZipWriter {
    pub fn new() -> Self {
        ZipWriter { buf: vec![], central: vec![] }
    }

    fn push_entry(
        &mut self,
        name: &str,
        data_len: usize,
        crc: u32,
        method: u16,
        payload: &[u8],
        made_by: u16,
        ext_attr: u32,
    ) -> Result<(), String> {
        if name.len() > u16::MAX as usize {
            return Err("zip entry name exceeds 65535 bytes".into());
        }
        if data_len > u32::MAX as usize / 2 || self.buf.len() > u32::MAX as usize / 2 {
            return Err("zip archive too large (zip64 is not supported)".into());
        }
        let offset = self.buf.len() as u32;
        let b = &mut self.buf;
        put32(b, 0x0403_4b50);
        put16(b, 20);
        put16(b, 0x0800); // names are UTF-8
        put16(b, method);
        put16(b, DOS_TIME);
        put16(b, DOS_DATE);
        put32(b, crc);
        put32(b, payload.len() as u32);
        put32(b, data_len as u32);
        put16(b, name.len() as u16);
        put16(b, 0);
        b.extend_from_slice(name.as_bytes());
        b.extend_from_slice(payload);
        self.central.push(Central {
            name: name.to_string(),
            crc,
            csize: payload.len() as u32,
            size: data_len as u32,
            offset,
            method,
            made_by,
            ext_attr,
        });
        Ok(())
    }

    /// Adds a file with Unix permission bits `mode` (`0o755` for a shared library).
    /// Deflates when the compressed payload is smaller than the raw bytes.
    pub fn add(&mut self, name: &str, data: &[u8], mode: u32) -> Result<(), String> {
        if data.len() > u32::MAX as usize / 2 || self.buf.len() > u32::MAX as usize / 2 {
            return Err("zip archive too large (zip64 is not supported)".into());
        }
        let crc = crc32(data);
        // Bundled libraries can be tens to hundreds of MB: fast level keeps export quick.
        let level = if data.len() > (8 << 20) { flate2::Compression::fast() } else { flate2::Compression::default() };
        let mut enc = flate2::write::DeflateEncoder::new(Vec::new(), level);
        enc.write_all(data).map_err(|e| format!("deflate: {e}"))?;
        let comp = enc.finish().map_err(|e| format!("deflate: {e}"))?;
        let (method, payload): (u16, &[u8]) = if comp.len() < data.len() { (8, &comp) } else { (0, data) };
        self.push_entry(name, data.len(), crc, method, payload, (3 << 8) | 20, (0o100000 | mode) << 16)
    }

    /// Adds an uncompressed ("stored") file with portable default metadata.
    pub fn add_stored(&mut self, name: &str, data: &[u8]) -> Result<(), String> {
        let crc = crc32(data);
        self.push_entry(name, data.len(), crc, 0, data, 20, 0)
    }

    /// Returns the finished archive bytes.
    pub fn finish(mut self) -> Result<Vec<u8>, String> {
        let cd_start = self.buf.len();
        let central = std::mem::take(&mut self.central);
        for c in &central {
            let b = &mut self.buf;
            put32(b, 0x0201_4b50);
            put16(b, c.made_by);
            put16(b, 20);
            put16(b, 0x0800);
            put16(b, c.method);
            put16(b, DOS_TIME);
            put16(b, DOS_DATE);
            put32(b, c.crc);
            put32(b, c.csize);
            put32(b, c.size);
            put16(b, c.name.len() as u16);
            put16(b, 0);
            put16(b, 0);
            put16(b, 0);
            put16(b, 0);
            put32(b, c.ext_attr);
            put32(b, c.offset);
            b.extend_from_slice(c.name.as_bytes());
        }
        let cd_size = self.buf.len() - cd_start;
        let b = &mut self.buf;
        put32(b, 0x0605_4b50);
        put16(b, 0);
        put16(b, 0);
        put16(b, central.len() as u16);
        put16(b, central.len() as u16);
        put32(b, cd_size as u32);
        put32(b, cd_start as u32);
        put16(b, 0);
        if central.len() > u16::MAX as usize {
            return Err("zip archive has too many entries".into());
        }
        Ok(self.buf)
    }
}

/// Parses central-directory and local-header slices of a ZIP archive without decompressing.
pub fn scan_zip(bytes: &[u8]) -> Result<Vec<RawZipEntry<'_>>, String> {
    if bytes.len() < 22 {
        return Err("not a zip archive (too short)".into());
    }
    let lo = bytes.len().saturating_sub(22 + 65535);
    let eocd = (lo..=bytes.len() - 22)
        .rev()
        .find(|&i| bytes[i..i + 4] == [0x50, 0x4b, 0x05, 0x06])
        .ok_or("not a zip archive (no end-of-central-directory record)")?;
    let n = get16(bytes, eocd + 10)? as usize;
    let mut p = get32(bytes, eocd + 16)? as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        if get32(bytes, p)? != 0x0201_4b50 {
            return Err("corrupt zip central directory".into());
        }
        let flags = get16(bytes, p + 8)?;
        let method = get16(bytes, p + 10)?;
        let crc = get32(bytes, p + 16)?;
        let csize = get32(bytes, p + 20)? as usize;
        let size = get32(bytes, p + 24)? as usize;
        let (nl, el, cl) =
            (get16(bytes, p + 28)? as usize, get16(bytes, p + 30)? as usize, get16(bytes, p + 32)? as usize);
        let attr = get32(bytes, p + 38)?;
        let local = get32(bytes, p + 42)? as usize;
        let name_bytes = bytes.get(p + 46..p + 46 + nl).ok_or("truncated zip archive")?;
        let name = String::from_utf8_lossy(name_bytes).to_string();
        p += 46 + nl + el + cl;
        if flags & 1 != 0 {
            return Err(format!("zip entry '{name}' is encrypted"));
        }
        if size == 0xFFFF_FFFF || csize == 0xFFFF_FFFF {
            return Err("zip64 archives are not supported".into());
        }
        if get32(bytes, local)? != 0x0403_4b50 {
            return Err(format!("corrupt zip local header of '{name}'"));
        }
        let start = local + 30 + get16(bytes, local + 26)? as usize + get16(bytes, local + 28)? as usize;
        let raw = bytes.get(start..start + csize).ok_or_else(|| format!("truncated zip entry '{name}'"))?;
        let mode = if attr >> 16 != 0 { (attr >> 16) & 0o7777 } else { 0 };
        out.push(RawZipEntry { name, method, crc, size, mode, raw });
    }
    Ok(out)
}

/// Reads every entry of a ZIP archive (directories yield empty entries whose name ends in `/`).
/// Supports stored (0) and deflate (8) entries and verifies uncompressed length and CRC-32.
pub fn read_zip(bytes: &[u8]) -> Result<Vec<ZipEntry>, String> {
    let raw_entries = scan_zip(bytes)?;
    let mut out = Vec::with_capacity(raw_entries.len());
    for entry in raw_entries {
        let data = match entry.method {
            0 => entry.raw.to_vec(),
            8 => {
                let mut o = Vec::with_capacity(entry.size.min(1 << 20));
                flate2::read::DeflateDecoder::new(entry.raw)
                    .read_to_end(&mut o)
                    .map_err(|e| format!("zip entry '{}': {e}", entry.name))?;
                o
            }
            m => return Err(format!("zip entry '{}' uses the unsupported compression method {m}", entry.name)),
        };
        if data.len() != entry.size || crc32(&data) != entry.crc {
            return Err(format!("zip entry '{}' is corrupt (size or checksum mismatch)", entry.name));
        }
        out.push(ZipEntry { name: entry.name, data, mode: entry.mode });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_of_check_string() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn xml_escape_escapes_special_chars() {
        assert_eq!(xml_escape("a&b<c>d\"e'f\ng\rh\ti"), "a&amp;b&lt;c&gt;d&quot;e&apos;f g h i");
    }

    #[test]
    fn zip_roundtrip_stored_and_deflate() {
        let mut w = ZipWriter::new();
        w.add_stored("plain.txt", b"hello world").unwrap();
        let big = vec![b'A'; 4096];
        w.add("comp.bin", &big, 0o755).unwrap();
        let bytes = w.finish().unwrap();
        let entries = read_zip(&bytes).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].name, "plain.txt");
        assert_eq!(entries[0].data, b"hello world");
        assert_eq!(entries[1].name, "comp.bin");
        assert_eq!(entries[1].data, big);
        assert_eq!(entries[1].mode, 0o755);
    }
}
