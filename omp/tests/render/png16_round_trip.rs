//! 16-bit PNG output of the exporter (`render::export::write_png16`): the file is a true 16-bit RGB PNG, and every channel is
//! the display value quantized to 16 bits, `round(65535 v)` with `v` clamped to [0, 1].
//!
//! Reference: the PNG specification (ISO/IEC 15948) stores 16-bit samples as big-endian integers 0..65535 and the image crate
//! decodes them exactly, so the only error allowed is the quantization of the writer. The expected integer is
//! `floor(65535 v + 0.5)` in double precision; the writer computes the same in single precision, whose product error (about
//! 0.004 level) can flip the rounding of a value that lies within that distance of a half level, hence the tolerance of one
//! level (1.5e-5 of full scale) per sample, which is still 257 times finer than an 8-bit file. Values below 0 and above 1
//! must clamp to 0 and 65535, and 0.5 must give 32768. A ramp of 64 columns has 64 distinct levels per channel plus the
//! offset between channels; after the round trip most samples must lie off the 8-bit grid (multiples of 257 are exactly the
//! 8-bit values widened to 16 bits), which fails if the file carried only 8 bits.

use crate::util::*;
use omp::render::export::write_png16;

#[test]
fn png16_keeps_sixteen_bits_and_clamps() {
    let (w, h) = (64u32, 4u32);
    let n = (w * h) as usize;
    let mut rgb: Vec<f32> =
        (0..3 * n).map(|i| ((i / 3) % w as usize) as f32 / (w - 1) as f32 * 0.9 + (i % 3) as f32 * 0.0031).collect();
    // out-of-range values clamp, exact ends and the half-level case are kept
    rgb[0] = -0.25;
    rgb[1] = 1.75;
    rgb[2] = 1.0;
    rgb[3] = 0.0;
    rgb[4] = 0.5;
    rgb[5] = 32767.5 / 65535.0 + 1e-7;
    let file = out_dir("png16_round_trip").join("deeper").join("ramp16.png");
    let _ = std::fs::remove_dir_all(file.parent().unwrap());
    write_png16(&file, w, h, &rgb).expect("write");

    let img = image::open(&file).expect("decode");
    assert!(matches!(img, image::DynamicImage::ImageRgb16(_)), "the PNG is not a 16-bit RGB image: {:?}", img.color());
    assert_eq!((img.width(), img.height()), (w, h));
    let got = img.to_rgb16();
    let mut off_grid = 0usize;
    for (i, (g, v)) in got.as_raw().iter().zip(&rgb).enumerate() {
        let want = (v.clamp(0.0, 1.0) as f64 * 65535.0 + 0.5).floor() as i64;
        assert!((*g as i64 - want).abs() <= 1, "sample {i}: stored {g}, expected {want} for {v}");
        off_grid += (*g % 257 != 0) as usize;
    }
    assert_eq!(&got.as_raw()[..3], &[0, 65535, 65535], "clamping of -0.25, 1.75 and 1.0");
    assert_eq!(got.as_raw()[3], 0);
    assert_eq!(got.as_raw()[4], 32768, "0.5 maps to round(32767.5) = 32768");
    assert!(
        off_grid > n,
        "only {off_grid} of {} samples are off the 8-bit grid: the file carries 8 bits, not 16",
        3 * n
    );

    // a buffer of the wrong size is an error, not a panic
    assert!(write_png16(&file.with_file_name("bad.png"), w, h, &rgb[..3 * n - 3]).is_err());
}
