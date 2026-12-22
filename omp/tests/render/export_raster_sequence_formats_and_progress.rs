//! Image-sequence export (`render::export::run_export`) with the raster preset: file naming, sidecars, the GIF of the sequence,
//! progress reporting, and the 16-bit and OpenEXR files of a preset that cannot do better than 8 bits.
//! References:
//! * Naming: a sequence (`FrameSel::All`) writes `<stem>_0000.png`, `<stem>_0001.png`, ... next to `out`, a single frame writes
//!   `out` with the extension of the format; each image has a sidecar `<image>.json` that holds the frame index, the
//!   simulation time of the frame (here 0, 0.1, 0.2 s) and the size.
//! * Progress: called before the first image (`done` 0) and after every image, with `total` = images + 1 when a video is made
//!   and `done` never decreasing; the last call has `done` = `total`.
//! * Video: the GIF is written to `<stem>.gif` next to the images, 96 x 64 pixels like the frames (a GIF89a stream, checked in
//!   `gif_writer_valid_stream`).
//! * Raster with `png16`: a 16-bit RGB PNG whose samples are the 8-bit image widened, `v8 x 257` (65535 / 255 = 257), with the
//!   warning that the raster holds only 8 bits (tolerance one 16-bit level, the rounding of `c / 255 x 65535` in f32). Raster with `exr` and AOV layers: the layers are refused with a warning (they need a
//!   path tracer preset) and the file holds R, G, B, A, where R, G and B are the 8-bit sRGB image decoded to linear light with
//!   the IEC 61966-2-1 curve (tolerance 1e-5 relative to 1, the f32 rounding of the decode; a missing or doubled gamma is 0.1 or
//!   more in the mid tones).
//! Counts, names and sizes are exact.

use crate::util::*;
use omp::render::export::{
    Aovs, CameraSpec, ExportJob, FrameSel, ImageFormat, Preset, StillRequest, VideoFormat, read_exr, run_export,
};

fn request() -> StillRequest {
    StillRequest { preset: Preset::Raster, width: 96, height: 64, ..Default::default() }
}

fn srgb_to_linear(v: f64) -> f64 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

#[test]
fn raster_sequences_are_named_numbered_and_encoded_as_documented() {
    let src = repeated_source("fourbar", 3, 0.1);
    let dir = out_dir("export_raster_sequence_formats_and_progress");
    let _ = std::fs::remove_dir_all(&dir);

    // ---- a three-frame sequence with a GIF
    let seq = ExportJob {
        frames: FrameSel::All,
        request: request(),
        format: ImageFormat::Png8,
        out: dir.join("seq").join("turn.png"),
        video: VideoFormat::Gif { fps: 10.0 },
        ..Default::default()
    };
    let mut calls: Vec<(usize, usize)> = Vec::new();
    let r = run_export(&src, &seq, &mut |p| {
        calls.push((p.done, p.total));
        true
    })
    .expect("sequence export");
    assert!(r.warnings.is_empty(), "warnings: {:?}", r.warnings);
    let names: Vec<String> = r.files.iter().map(|f| f.file_name().unwrap().to_string_lossy().into_owned()).collect();
    assert_eq!(names, ["turn_0000.png", "turn_0001.png", "turn_0002.png"]);
    for (k, f) in r.files.iter().enumerate() {
        let img = image::open(f).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
        assert_eq!((img.width(), img.height()), (96, 64), "{}", f.display());
        let side: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{}.json", f.display())).expect("sidecar"))
                .expect("sidecar JSON");
        assert_eq!(
            (side["frame"].as_u64(), side["frames"].as_u64(), side["width"].as_u64(), side["height"].as_u64()),
            (Some(k as u64), Some(3), Some(96), Some(64)),
            "sidecar of {}",
            f.display()
        );
        assert!((num(&side["t"]) - 0.1 * k as f64).abs() < 1e-12, "sidecar time of frame {k}: {}", side["t"]);
        assert_eq!((side["backend"].as_str(), side["format"].as_str()), (Some("cpu_raster"), Some("png")));
    }
    let gif = r.video.clone().expect("the GIF of the sequence");
    assert_eq!(gif, dir.join("seq").join("turn.gif"));
    let bytes = std::fs::read(&gif).unwrap();
    assert_eq!(&bytes[..6], b"GIF89a");
    assert_eq!((u16::from_le_bytes([bytes[6], bytes[7]]), u16::from_le_bytes([bytes[8], bytes[9]])), (96, 64));
    assert!(calls.first() == Some(&(0, 4)) && calls.last() == Some(&(4, 4)), "progress calls {calls:?}");
    assert!(
        calls.iter().all(|c| c.1 == 4) && calls.windows(2).all(|w| w[0].0 <= w[1].0),
        "progress must have total 4 and never go back: {calls:?}"
    );
    assert!(
        calls.iter().filter(|c| c.0 == 1).count() >= 1
            && calls.iter().any(|c| c.0 == 2)
            && calls.iter().any(|c| c.0 == 3),
        "progress after every image: {calls:?}"
    );

    // a video of a single frame is refused with a warning, the image stays
    let one = ExportJob {
        frames: FrameSel::One(1),
        request: request(),
        out: dir.join("single"),
        video: VideoFormat::Gif { fps: 10.0 },
        ..Default::default()
    };
    let r1 = run_export(&src, &one, &mut |_| true).expect("single frame");
    assert_eq!(
        r1.files,
        [dir.join("single.png")],
        "a single frame is written to `out` with the extension of the format"
    );
    assert!(
        r1.video.is_none() && r1.warnings.iter().any(|w| w.contains("at least two frames")),
        "warnings: {:?}",
        r1.warnings
    );

    // ---- raster with png16: the 8-bit image widened
    let reference = render_one(&src);
    let p16 = ExportJob {
        frames: FrameSel::Last,
        request: request(),
        format: ImageFormat::Png16,
        out: dir.join("deep.png"),
        ..Default::default()
    };
    let r16 = run_export(&src, &p16, &mut |_| true).expect("png16");
    assert!(
        r16.warnings.iter().any(|w| w.contains("16-bit PNG holds the 8-bit image")),
        "warnings: {:?}",
        r16.warnings
    );
    let deep = image::open(&r16.files[0]).unwrap();
    assert!(matches!(deep, image::DynamicImage::ImageRgb16(_)), "not a 16-bit PNG: {:?}", deep.color());
    let (d16, rgba) = (deep.to_rgb16(), &reference.rgba);
    for i in 0..96 * 64 {
        for c in 0..3 {
            let (got, want) = (d16.as_raw()[3 * i + c] as i64, rgba[4 * i + c] as i64 * 257);
            assert!(
                (got - want).abs() <= 1,
                "pixel {i} channel {c}: 16-bit {got} vs 8-bit {} x 257 = {want}",
                rgba[4 * i + c]
            );
        }
    }

    // ---- raster with exr and AOV layers: color only, in linear light
    let ex = ExportJob {
        frames: FrameSel::Last,
        request: request(),
        format: ImageFormat::Exr,
        aovs: Aovs::ALL,
        out: dir.join("lin.exr"),
        ..Default::default()
    };
    let rx = run_export(&src, &ex, &mut |_| true).expect("exr");
    assert!(
        rx.warnings.iter().any(|w| w.contains("AOV layers need a path tracer preset")),
        "warnings: {:?}",
        rx.warnings
    );
    let ((w, h), ch) = read_exr(&rx.files[0]).expect("read the EXR back");
    assert_eq!((w, h), (96, 64));
    let mut names: Vec<&str> = ch.iter().map(|c| c.0.as_str()).collect();
    names.sort();
    assert_eq!(names, ["A", "B", "G", "R"], "a raster EXR holds no AOV layers");
    assert!(ch.iter().find(|x| x.0 == "A").unwrap().1.iter().all(|a| *a == 1.0), "the raster image is opaque: alpha 1");
    for (c, name) in ["R", "G", "B"].into_iter().enumerate() {
        let data = &ch.iter().find(|x| x.0 == name).unwrap().1;
        let worst = (0..96 * 64)
            .map(|i| (data[i] as f64 - srgb_to_linear(rgba[4 * i + c] as f64 / 255.0)).abs())
            .fold(0.0, f64::max);
        crate::common::measure(&format!("raster_exr_{name}_worst_vs_srgb_decode"), worst, 0.0);
        // the EXR holds single-precision values: half an ulp near 1 is 6e-8 and the decode is evaluated in double
        // precision, so the observed 1.6e-7 is the storage rounding (twice that is the bound)
        assert!(worst < 3.2e-7, "{name}: largest difference from the sRGB-decoded 8-bit image {worst:e}");
    }
}

/// The raster still of the last frame with the same camera as the exports (the fit of the frame).
fn render_one(src: &omp::render::export::StillSource) -> omp::render::export::Still {
    raster_still(src, 96, 64, CameraSpec::Fit)
}
