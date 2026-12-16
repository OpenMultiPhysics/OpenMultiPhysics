//! Cancelling an image-sequence export (`render::export::run_export`): when the progress callback returns false the run stops after
//! the image in progress and returns `Ok` with the files written so far and the warning "cancelled after n of m frames"; no video
//! is made, and the images that were not rendered do not exist.
//! Reference: the documented contract of `run_export` ("when it returns false the run stops after the image in progress and the
//! report holds the files written so far with the warning 'cancelled after n of m frames' (a partial video is removed)"). The
//! callback is called once before the first image and after every image, so a callback that answers `done < 1` stops after one
//! frame, and one that answers false at once stops before the first. The source is the initial state of the example `fourbar`
//! repeated for 4 frames, the raster preset (no graphics adapter needed), 96 x 64 pixels, GIF requested: the video must not appear.
//! Exact counts, no tolerance.

use crate::util::*;
use omp::render::export::{ExportJob, FrameSel, ImageFormat, Preset, StillRequest, VideoFormat, run_export};

fn job(dir: &std::path::Path) -> ExportJob {
    ExportJob {
        frames: FrameSel::All,
        request: StillRequest { preset: Preset::Raster, width: 96, height: 64, ..Default::default() },
        format: ImageFormat::Png8,
        out: dir.join("cut.png"),
        video: VideoFormat::Gif { fps: 10.0 },
        ..Default::default()
    }
}

#[test]
fn cancelled_export_returns_the_files_written_so_far() {
    let src = repeated_source("fourbar", 4, 0.1);
    let dir = out_dir("export_cancel_returns_partial");
    let _ = std::fs::remove_dir_all(&dir);

    // ---- stop after the first image
    let mut calls = Vec::new();
    let r = run_export(&src, &job(&dir), &mut |p| {
        calls.push((p.done, p.total));
        p.done < 1
    })
    .expect("a cancelled export is not an error");
    assert_eq!(r.files.len(), 1, "files: {:?}", r.files);
    assert_eq!(r.files[0], dir.join("cut_0000.png"));
    assert!(r.files[0].is_file(), "the image that was finished must exist");
    assert!(dir.join("cut_0000.png.json").is_file(), "and its sidecar");
    assert!(!dir.join("cut_0001.png").exists(), "the second image was not rendered");
    assert!(r.video.is_none() && !dir.join("cut.gif").exists(), "a cancelled run makes no video");
    assert!(r.warnings.iter().any(|w| w == "cancelled after 1 of 4 frames"), "warnings: {:?}", r.warnings);
    assert_eq!(
        calls,
        [(0, 5), (1, 5)],
        "progress is reported before the first image and after the first (4 images and the video make 5 steps)"
    );
    let img = image::open(&r.files[0]).expect("a readable PNG");
    assert_eq!((img.width(), img.height()), (96, 64));

    // ---- stop before the first image
    let dir0 = dir.join("at_once");
    let r0 = run_export(&src, &job(&dir0), &mut |_| false).expect("a cancelled export is not an error");
    assert!(r0.files.is_empty() && r0.video.is_none(), "files: {:?}", r0.files);
    assert!(r0.warnings.iter().any(|w| w == "cancelled after 0 of 4 frames"), "warnings: {:?}", r0.warnings);
    assert!(!dir0.join("cut_0000.png").exists());

    // ---- stop after the third image
    let dir2 = dir.join("after_three");
    let r2 = run_export(&src, &job(&dir2), &mut |p| p.done < 3).unwrap();
    assert_eq!(r2.files.len(), 3);
    assert!((0..3).all(|k| dir2.join(format!("cut_{k:04}.png")).is_file()) && !dir2.join("cut_0003.png").exists());
    assert!(r2.warnings.iter().any(|w| w == "cancelled after 3 of 4 frames"), "warnings: {:?}", r2.warnings);
}
