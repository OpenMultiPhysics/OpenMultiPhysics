//! Animated GIF writer (`render::gif::write_gif`): the file is a valid GIF89a stream that decodes to the frames it was given.
//!
//! The stream is parsed here block by block as the GIF89a specification (CompuServe, 31 July 1990) defines it: header
//! `GIF89a`, logical screen descriptor (width, height, global color table of at most 256 entries), the Netscape 2.0
//! application extension with loop count 0 (endless), one graphic control extension per frame whose delay is in hundredths
//! of a second (`round(100 / fps)`, at least 2 as browsers treat 0 and 1 as 10), image descriptors, LZW data in sub-blocks
//! (minimum code size 8, clear code 256, end code 257, codes of 9 to 12 bits, least significant bit first, the dictionary
//! is reset when it is full) and the trailer 0x3B at the very end. The LZW decoder below is the textbook one, not the
//! encoder's inverse by construction.
//!
//! Every decoded pixel is looked up in the palette and compared with the source PNG. The writer quantizes to 15 bits (5 bits
//! per channel), so a color is off by at most 7 levels per channel (the low three bits are dropped and the widening
//! `(v << 3) | (v >> 2)` restores the top); the sources have at most 16 colors that differ by 60 levels or more, so every
//! color has its own palette entry and the tolerance is that quantization, 7 levels. One frame of 160 x 120 pixels with random
//! colors needs more than 4096 dictionary entries and exercises the code size growth to 12 bits and the dictionary reset.
//! A frame wider than 960 pixels is scaled down to 960. Cancellation (the `alive` callback returns false) writes no file.

use crate::util::*;
use omp::render::gif::write_gif;
use std::path::{Path, PathBuf};

struct Frame {
    delay: u16,
    left: u16,
    top: u16,
    w: u16,
    h: u16,
    packed: u8,
    min_code: u8,
    data: Vec<u8>,
}

struct Gif {
    w: u16,
    h: u16,
    palette: Vec<[u8; 3]>,
    loops: Option<u16>,
    frames: Vec<Frame>,
}

fn u16le(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

/// The concatenated data of the sub-blocks that start at `*pos` (each a length byte and its data, ended by a zero length).
fn sub_blocks(b: &[u8], pos: &mut usize) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let n = b[*pos] as usize;
        *pos += 1;
        if n == 0 {
            return out;
        }
        out.extend_from_slice(&b[*pos..*pos + n]);
        *pos += n;
    }
}

fn parse(b: &[u8]) -> Gif {
    assert_eq!(&b[..6], b"GIF89a", "header");
    let (w, h, packed) = (u16le(b, 6), u16le(b, 8), b[10]);
    assert!(packed & 0x80 != 0, "no global color table");
    let entries = 1usize << ((packed & 7) + 1);
    assert!(entries <= 256);
    let mut pos = 13;
    let palette: Vec<[u8; 3]> =
        (0..entries).map(|i| [b[pos + 3 * i], b[pos + 3 * i + 1], b[pos + 3 * i + 2]]).collect();
    pos += 3 * entries;
    let (mut loops, mut frames, mut delay) = (None, Vec::new(), 0u16);
    loop {
        match b[pos] {
            0x21 => {
                let label = b[pos + 1];
                pos += 2;
                match label {
                    0xF9 => {
                        assert_eq!(b[pos], 4, "graphic control block size");
                        delay = u16le(b, pos + 2);
                        pos += 5;
                        assert_eq!(b[pos], 0, "graphic control terminator");
                        pos += 1;
                    }
                    0xFF => {
                        assert_eq!(b[pos], 11, "application extension block size");
                        let id = b[pos + 1..pos + 12].to_vec();
                        pos += 12;
                        let data = sub_blocks(b, &mut pos);
                        if id == b"NETSCAPE2.0" {
                            assert!(data.len() == 3 && data[0] == 1, "Netscape loop block {data:?}");
                            loops = Some(u16le(&data, 1));
                        }
                    }
                    other => panic!("unexpected extension {other:#x}"),
                }
            }
            0x2C => {
                let (left, top, fw, fh, fpacked) =
                    (u16le(b, pos + 1), u16le(b, pos + 3), u16le(b, pos + 5), u16le(b, pos + 7), b[pos + 9]);
                pos += 10;
                assert_eq!(fpacked & 0x80, 0, "local color tables are not expected");
                let min_code = b[pos];
                pos += 1;
                let data = sub_blocks(b, &mut pos);
                frames.push(Frame { delay, left, top, w: fw, h: fh, packed: fpacked, min_code, data });
            }
            0x3B => {
                assert_eq!(pos + 1, b.len(), "bytes after the trailer");
                break;
            }
            other => panic!("unexpected block {other:#x} at byte {pos}"),
        }
    }
    Gif { w, h, palette, loops, frames }
}

/// GIF LZW decoder (textbook form): code size min_code + 1 growing to 12 when the next free code reaches 2^size.
fn lzw_decode(data: &[u8], min_code: u32) -> Result<Vec<u8>, String> {
    let (clear, end) = (1u32 << min_code, (1u32 << min_code) + 1);
    let (mut size, mut next) = (min_code + 1, end + 1);
    let mut dict: Vec<(u32, u8)> = Vec::new(); // code end+1+i -> (prefix code, last byte)
    let (mut acc, mut nbits, mut at) = (0u32, 0u32, 0usize);
    let (mut out, mut prev): (Vec<u8>, Option<u32>) = (Vec::new(), None);
    let expand = |dict: &Vec<(u32, u8)>, mut code: u32| -> Vec<u8> {
        let mut s = Vec::new();
        while code > end {
            let (p, b) = dict[(code - end - 1) as usize];
            s.push(b);
            code = p;
        }
        s.push(code as u8);
        s.reverse();
        s
    };
    loop {
        while nbits < size {
            if at >= data.len() {
                return Err("the data ends before the end code".to_string());
            }
            acc |= (data[at] as u32) << nbits;
            at += 1;
            nbits += 8;
        }
        let code = acc & ((1 << size) - 1);
        acc >>= size;
        nbits -= size;
        if code == clear {
            size = min_code + 1;
            next = end + 1;
            dict.clear();
            prev = None;
            continue;
        }
        if code == end {
            return Ok(out);
        }
        match prev {
            None => {
                if code >= clear {
                    return Err(format!("first code {code} after a clear is not a literal"));
                }
                out.push(code as u8);
            }
            Some(p) => {
                let s = if code < next {
                    expand(&dict, code)
                } else if code == next {
                    let mut s = expand(&dict, p);
                    s.push(s[0]);
                    s
                } else {
                    return Err(format!("code {code} is beyond the next free code {next}"));
                };
                out.extend_from_slice(&s);
                if next < 4096 {
                    dict.push((p, s[0]));
                    next += 1;
                    if next == (1 << size) && size < 12 {
                        size += 1;
                    }
                }
            }
        }
        prev = Some(code);
    }
}

fn save_png(path: &Path, w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) {
    image::RgbImage::from_fn(w, h, |x, y| image::Rgb(f(x, y)))
        .save(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

/// Decodes every frame of `gif` and compares it with `sources` (levels per channel).
fn check_pixels(label: &str, gif: &Gif, sources: &[PathBuf], tol: i32) {
    assert_eq!(gif.frames.len(), sources.len(), "{label}: number of frames");
    for (k, (fr, src)) in gif.frames.iter().zip(sources).enumerate() {
        assert_eq!((fr.left, fr.top, fr.w, fr.h), (0, 0, gif.w, gif.h), "{label}: frame {k} descriptor");
        assert_eq!(fr.packed, 0, "{label}: frame {k}: no local table, not interlaced");
        assert_eq!(fr.min_code, 8, "{label}: frame {k}: minimum LZW code size");
        let idx = lzw_decode(&fr.data, fr.min_code as u32).unwrap_or_else(|e| panic!("{label}: frame {k}: {e}"));
        assert_eq!(idx.len(), gif.w as usize * gif.h as usize, "{label}: frame {k}: number of pixels");
        let img = image::open(src).unwrap().to_rgb8();
        let mut worst = 0;
        for (i, p) in img.pixels().enumerate() {
            let q = gif.palette[idx[i] as usize];
            worst = worst.max((0..3).map(|c| (p[c] as i32 - q[c] as i32).abs()).max().unwrap());
        }
        assert!(
            worst <= tol,
            "{label}: frame {k}: a pixel is {worst} levels from the source (quantization allows {tol})"
        );
    }
}

#[test]
fn gif_is_a_valid_looping_stream_of_the_frames() {
    let dir = out_dir("gif_writer_valid_stream");
    std::fs::create_dir_all(&dir).unwrap();
    let mut always = || true;

    // ---- three frames of colored stripes (16 x 12): the stream structure and the pixels
    let table = |k: u32| [(k % 4 * 80) as u8, (k / 4 % 4 * 60) as u8, (k * 53 % 256) as u8];
    let small: Vec<PathBuf> = (0..3)
        .map(|f| {
            let p = dir.join(format!("small_{f}.png"));
            save_png(&p, 16, 12, |x, y| table((x / 4 + 4 * (y / 6) + 3 * f) % 16));
            p
        })
        .collect();
    let out = dir.join("small.gif");
    let _ = std::fs::remove_file(&out);
    assert_eq!(write_gif(&small, 25.0, &out, &mut always), Ok(true));
    let bytes = std::fs::read(&out).unwrap();
    let gif = parse(&bytes);
    assert_eq!((gif.w, gif.h), (16, 12), "logical screen");
    assert!(gif.palette.len() <= 256);
    assert_eq!(gif.loops, Some(0), "the loop count must be 0 (endless)");
    assert!(
        gif.frames.iter().all(|f| f.delay == 4),
        "delay at 25 fps is 4 hundredths: {:?}",
        gif.frames.iter().map(|f| f.delay).collect::<Vec<_>>()
    );
    check_pixels("stripes", &gif, &small, 7);

    // the frame rate maps to the delay, with a floor of 2 hundredths
    let out_fast = dir.join("fast.gif");
    write_gif(&small[..1], 100.0, &out_fast, &mut always).unwrap();
    assert_eq!(
        parse(&std::fs::read(&out_fast).unwrap()).frames[0].delay,
        2,
        "delay is at least 2 hundredths of a second"
    );
    let out_slow = dir.join("slow.gif");
    write_gif(&small[..2], 2.0, &out_slow, &mut always).unwrap();
    assert!(parse(&std::fs::read(&out_slow).unwrap()).frames.iter().all(|f| f.delay == 50), "2 fps is 50 hundredths");

    // ---- 160 x 120 pixels of random colors: the dictionary fills, grows to 12 bits and resets
    let mut rng = Rng::new(89);
    let noise: Vec<u8> = (0..160 * 120).map(|_| (rng.f() * 16.0) as u8 % 16).collect();
    let big = vec![{
        let p = dir.join("noise.png");
        save_png(&p, 160, 120, |x, y| table(noise[(y * 160 + x) as usize] as u32));
        p
    }];
    let out_big = dir.join("noise.gif");
    write_gif(&big, 10.0, &out_big, &mut always).unwrap();
    check_pixels("random colors", &parse(&std::fs::read(&out_big).unwrap()), &big, 7);

    // ---- more than 256 colors: the palette stays at 256 entries and the stream stays valid
    let ramp = vec![{
        let p = dir.join("ramp.png");
        save_png(&p, 64, 64, |x, y| [(x * 4) as u8, (y * 4) as u8, ((x + y) * 2) as u8]);
        p
    }];
    let out_ramp = dir.join("ramp.gif");
    write_gif(&ramp, 10.0, &out_ramp, &mut always).unwrap();
    let g = parse(&std::fs::read(&out_ramp).unwrap());
    assert_eq!(g.palette.len(), 256);
    let idx = lzw_decode(&g.frames[0].data, 8).unwrap();
    assert_eq!(idx.len(), 64 * 64);
    // colour error of the 256-entry palette on the 4096-colour ramp (a surface in RGB space): measured here, the bound
    // is set from the run (the quantizer is not specified by the format)
    let ramp_img = image::open(&ramp[0]).unwrap().to_rgb8();
    let worst_ramp = ramp_img
        .pixels()
        .enumerate()
        .map(|(i, p)| (0..3).map(|c| (p[c] as i32 - g.palette[idx[i] as usize][c] as i32).abs()).max().unwrap())
        .max()
        .unwrap();
    crate::common::measure("gif_ramp_worst_level_error", worst_ramp as f64, f64::NAN);
    // Regression guard, 24 levels against the 15 observed: the quantizer is not specified by the format, so no
    // closed form bounds the error of 16 colours sharing an entry
    assert!(worst_ramp <= 24, "worst colour error of the 256-entry palette {worst_ramp} levels");

    // ---- a frame wider than 960 pixels is scaled down to 960 (height 20 -> round(20 * 960 / 1000) = 19)
    let wide = vec![{
        let p = dir.join("wide.png");
        save_png(&p, 1000, 20, |x, _| table(x / 63 % 16));
        p
    }];
    let out_wide = dir.join("wide.gif");
    write_gif(&wide, 10.0, &out_wide, &mut always).unwrap();
    let g = parse(&std::fs::read(&out_wide).unwrap());
    assert_eq!((g.w, g.h), (960, 19), "scaled logical screen");
    assert_eq!(lzw_decode(&g.frames[0].data, 8).unwrap().len(), 960 * 19);

    // ---- cancellation writes nothing; bad input is an error
    let out_cancel = dir.join("cancel.gif");
    let _ = std::fs::remove_file(&out_cancel);
    let mut calls = 0;
    let mut stop_on_third = || {
        calls += 1;
        calls < 3
    };
    assert_eq!(write_gif(&small, 10.0, &out_cancel, &mut stop_on_third), Ok(false));
    assert!(!out_cancel.exists(), "a cancelled export must not leave a file");
    assert!(write_gif(&[], 10.0, &out_cancel, &mut always).is_err(), "no frames");
    assert!(
        write_gif(&[small[0].clone(), wide[0].clone()], 10.0, &out_cancel, &mut always).is_err(),
        "frames of different sizes"
    );
    assert!(write_gif(&[dir.join("missing.png")], 10.0, &out_cancel, &mut always).is_err(), "a missing file");
}
