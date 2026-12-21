//! Animated GIF writer without external tools: a global palette of up to 256 colors by median cut, GIF LZW, endless loop.
//! The exports of the 3D view (results viewer, [`super::export`]) use it, since the ffmpeg of the packages has no GIF encoder.

use std::path::{Path, PathBuf};

/// Writes the image files `frames` (PNG, any bit depth) as an endlessly looping animated GIF at `fps`: one global palette by
/// median cut of the colors of all frames, frames wider than 960 px scaled down. `alive` is asked between frames and returns
/// false to cancel (`dest` is then not written): Ok(true) when written, Ok(false) when cancelled.
pub fn write_gif(frames: &[PathBuf], fps: f32, dest: &Path, alive: &mut dyn FnMut() -> bool) -> Result<bool, String> {
    let n = frames.len();
    const MAX_W: u32 = 960;
    let load = |i: usize| -> Result<image::RgbImage, String> {
        let img = image::open(&frames[i]).map_err(|e| format!("{}: {e}", frames[i].display()))?.to_rgb8();
        if img.width() > MAX_W {
            let h = (img.height() as f32 * MAX_W as f32 / img.width() as f32).round().max(1.0) as u32;
            Ok(image::imageops::resize(&img, MAX_W, h, image::imageops::FilterType::Triangle))
        } else {
            Ok(img)
        }
    };
    let key = |p: &image::Rgb<u8>| ((p[0] as usize >> 3) << 10) | ((p[1] as usize >> 3) << 5) | (p[2] as usize >> 3);
    let mut hist = vec![0u32; 32768];
    let mut dims = (0u32, 0u32);
    // Keep decoded frames within a bounded memory budget to avoid decoding PNGs twice.
    const CACHE_BUDGET_BYTES: usize = 128 << 20;
    let mut cached_bytes = 0usize;
    let mut cache: Vec<Option<image::RgbImage>> = Vec::with_capacity(n);
    for i in 0..n {
        if !alive() {
            return Ok(false);
        }
        let img = load(i)?;
        dims = img.dimensions();
        for p in img.pixels() {
            hist[key(p)] += 1;
        }
        let bytes = img.as_raw().len();
        if cached_bytes + bytes <= CACHE_BUDGET_BYTES {
            cached_bytes += bytes;
            cache.push(Some(img));
        } else {
            cache.push(None);
        }
    }
    if n == 0 || dims.0 == 0 {
        return Err("no frames".into());
    }
    let pal = median_cut(&hist);
    // palette index of every 15-bit color that occurs
    let mut lut = vec![0u8; 32768];
    for (k, c) in hist.iter().enumerate() {
        if *c == 0 {
            continue;
        }
        let rgb = [expand5(k >> 10), expand5((k >> 5) & 31), expand5(k & 31)];
        let d = |q: &[u8; 3]| (0..3).map(|j| (rgb[j] as i32 - q[j] as i32).pow(2)).sum::<i32>();
        lut[k] = pal.iter().enumerate().min_by_key(|(_, q)| d(q)).map(|(i, _)| i as u8).unwrap_or(0);
    }
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"GIF89a");
    out.extend_from_slice(&(dims.0 as u16).to_le_bytes());
    out.extend_from_slice(&(dims.1 as u16).to_le_bytes());
    out.extend_from_slice(&[0xF7, 0, 0]);
    for i in 0..256 {
        out.extend_from_slice(&pal.get(i).copied().unwrap_or([0, 0, 0]));
    }
    // endless loop
    out.extend_from_slice(&[0x21, 0xFF, 0x0B]);
    out.extend_from_slice(b"NETSCAPE2.0");
    out.extend_from_slice(&[3, 1, 0, 0, 0]);
    let delay = ((100.0 / fps.max(1.0)).round() as u16).max(2);
    let mut lzw_dict = vec![u16::MAX; 4096 * 256];
    for i in 0..n {
        if !alive() {
            return Ok(false);
        }
        let img = match cache[i].take() {
            Some(im) => im,
            None => load(i)?,
        };
        if img.dimensions() != dims {
            return Err("the frames differ in size".into());
        }
        let idx: Vec<u8> = img.pixels().map(|p| lut[key(p)]).collect();
        out.extend_from_slice(&[0x21, 0xF9, 4, 0x00]);
        out.extend_from_slice(&delay.to_le_bytes());
        out.extend_from_slice(&[0, 0]);
        out.push(0x2C);
        out.extend_from_slice(&[0, 0, 0, 0]);
        out.extend_from_slice(&(dims.0 as u16).to_le_bytes());
        out.extend_from_slice(&(dims.1 as u16).to_le_bytes());
        out.push(0);
        out.push(8);
        for chunk in lzw(&idx, &mut lzw_dict).chunks(255) {
            out.push(chunk.len() as u8);
            out.extend_from_slice(chunk);
        }
        out.push(0);
    }
    out.push(0x3B);
    std::fs::write(dest, out).map_err(|e| format!("{}: {e}", dest.display()))?;
    Ok(true)
}

fn expand5(v: usize) -> u8 {
    ((v << 3) | (v >> 2)) as u8
}

/// Up to 256 colors representing a histogram of 15-bit colors (median cut).
fn median_cut(hist: &[u32]) -> Vec<[u8; 3]> {
    let items: Vec<(u16, u32)> =
        hist.iter().enumerate().filter(|(_, c)| **c > 0).map(|(k, c)| (k as u16, *c)).collect();
    if items.is_empty() {
        return vec![[0, 0, 0]];
    }
    let chan = |k: u16, c: usize| ((k >> (10 - 5 * c)) & 31) as i32;
    let pop = |b: &Vec<(u16, u32)>| b.iter().map(|x| x.1 as u64).sum::<u64>();
    let mut boxes: Vec<Vec<(u16, u32)>> = vec![items];
    while boxes.len() < 256 {
        let Some(bi) = (0..boxes.len()).filter(|&i| boxes[i].len() > 1).max_by_key(|&i| pop(&boxes[i])) else { break };
        let mut b = boxes.swap_remove(bi);
        let (mut best, mut best_range) = (0, -1);
        for c in 0..3 {
            let (lo, hi) = b.iter().fold((31, 0), |a, x| (a.0.min(chan(x.0, c)), a.1.max(chan(x.0, c))));
            if hi - lo > best_range {
                best_range = hi - lo;
                best = c;
            }
        }
        b.sort_by_key(|x| chan(x.0, best));
        let total = pop(&b);
        let mut acc = 0u64;
        let mut cut = 1;
        for (i, x) in b.iter().enumerate() {
            acc += x.1 as u64;
            if acc * 2 >= total {
                cut = i + 1;
                break;
            }
        }
        let cut = cut.clamp(1, b.len() - 1);
        let hi = b.split_off(cut);
        boxes.push(b);
        boxes.push(hi);
    }
    boxes
        .iter()
        .map(|b| {
            let total = pop(b).max(1) as f64;
            let mut m = [0.0f64; 3];
            for x in b {
                for (c, v) in m.iter_mut().enumerate() {
                    *v += chan(x.0, c) as f64 * x.1 as f64;
                }
            }
            [
                expand5((m[0] / total).round() as usize),
                expand5((m[1] / total).round() as usize),
                expand5((m[2] / total).round() as usize),
            ]
        })
        .collect()
}

/// GIF flavor of LZW (8-bit indices, LSB-first codes of 9 to 12 bits, clear code 256, end code 257).
fn lzw(data: &[u8], dict: &mut [u16]) -> Vec<u8> {
    const CLEAR: u32 = 256;
    const END: u32 = 257;
    struct Bits {
        out: Vec<u8>,
        acc: u32,
        n: u32,
    }
    impl Bits {
        fn put(&mut self, code: u32, size: u32) {
            self.acc |= code << self.n;
            self.n += size;
            while self.n >= 8 {
                self.out.push(self.acc as u8);
                self.acc >>= 8;
                self.n -= 8;
            }
        }
    }
    let mut w = Bits { out: Vec::with_capacity(data.len() / 3), acc: 0, n: 0 };
    let mut size = 9u32;
    let mut next = END + 1;
    dict.fill(u16::MAX);
    w.put(CLEAR, size);
    let Some(&first) = data.first() else {
        w.put(END, size);
        return w.out;
    };
    let mut cur = first as u32;
    for &b in &data[1..] {
        let key = ((cur as usize) << 8) | b as usize;
        let c = dict[key];
        if c != u16::MAX {
            cur = c as u32;
            continue;
        }
        w.put(cur, size);
        if next < 4096 {
            dict[key] = next as u16;
            next += 1;
            if next == (1 << size) + 1 && size < 12 {
                size += 1;
            }
        } else {
            w.put(CLEAR, size);
            dict.fill(u16::MAX);
            size = 9;
            next = END + 1;
        }
        cur = b as u32;
    }
    w.put(cur, size);
    w.put(END, size);
    if w.n > 0 {
        w.out.push(w.acc as u8);
    }
    w.out
}
