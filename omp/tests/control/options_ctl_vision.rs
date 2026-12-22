//! Detection-mode options of the vision measurement block (`ctl_vision_measure`): each segmentation mode is applied to the
//! same synthetic RGBA frame and the blob statistics it reports are compared with the per-pixel score the mode is
//! defined by.
//!
//! Frame (100 x 60 px, 1 mm/px): neutral grey background (110, 110, 110) and three bars, each 6 px high:
//! A pure red (255, 0, 0), 40 px long; B pure green (0, 255, 0), 30 px long; C pure blue (0, 0, 255), 20 px long.
//!
//! Per-pixel scores (normalised to [0, 1], a pixel is foreground when score >= threshold):
//! * red channel, R / 255: A 1, B 0, C 0, background 110 / 255 = 0.4314;
//! * ITU-R BT.709 relative luminance (0.2126 R + 0.7152 G + 0.0722 B) / 255: A 0.2126, B 0.7152, C 0.0722, background
//!   110 / 255 = 0.4314 (the weights sum to 1);
//! * colour delta, the Euclidean RGB distance to the median colour of the ROI border (the grey background) divided by
//!   255 sqrt(3): A, B and C all sqrt(145^2 + 110^2 + 110^2) / (255 sqrt(3)) = 212.66 / 441.67 = 0.4815, background 0.
//!
//! The expected blob counts and areas follow from which of these sets lie above the threshold, with 4-connected
//! labelling: the grey background with the bars cut out is one blob of 6000 px minus the bars that are below the
//! threshold. Thresholds are placed on both sides of the scores so that a wrong weight or normalisation would change the
//! count (for example 0.70 and 0.72 around the green luminance 0.7152, and 0.47 and 0.49 around the colour delta 0.4815).
//! Bar lengths and widths are the principal-axis extents of an axis-aligned rectangle, exact to rounding (1e-9).
//!
//! The block post-processes `sens_camera` captures held in the case result, so the frame is placed there directly and
//! `evaluate_vision_blocks` is applied to a project holding one monitor per table row.

use crate::common::*;
use omp::run::empty_result;
use omp::sensors::vision::evaluate_vision_blocks;
use omp::sensors::{CAMERA, CameraRgbaFrame, SensorRawCapture, SensorRawData};

const W: u32 = 100;
const H: u32 = 60;
const BG: [u8; 4] = [110, 110, 110, 255];

fn paint(frame: &mut CameraRgbaFrame, x0: u32, y0: u32, x1: u32, y1: u32, col: [u8; 4]) {
    for y in y0..y1 {
        for x in x0..x1 {
            let off = 4 * (y * frame.width + x) as usize;
            frame.rgba[off..off + 4].copy_from_slice(&col);
        }
    }
}

fn test_frame() -> CameraRgbaFrame {
    let rgba: Vec<u8> = (0..W * H).flat_map(|_| BG).collect();
    let mut f = CameraRgbaFrame { t: 0.0, width: W, height: H, rgba };
    paint(&mut f, 10, 10, 50, 16, [255, 0, 0, 255]); // A: 40 x 6
    paint(&mut f, 10, 25, 40, 31, [0, 255, 0, 255]); // B: 30 x 6
    paint(&mut f, 10, 40, 30, 46, [0, 0, 255, 255]); // C: 20 x 6
    f
}

/// (kind, key, option, monitor name, threshold, expected blob count, expected gap count, expected largest area [mm^2],
/// expected (length, width) of the largest blob [mm] when it is a bar).
type Row = (&'static str, &'static str, &'static str, &'static str, f64, f64, f64, f64, Option<(f64, f64)>);

const ROWS: &[Row] = &[
    ("ctl_vision_measure", "mode", "RedChannel", "Red_bar", 0.50, 1.0, 0.0, 240.0, Some((40.0, 6.0))),
    ("ctl_vision_measure", "mode", "RedChannel", "Red_grey", 0.40, 1.0, 0.0, 5700.0, None),
    ("ctl_vision_measure", "mode", "LumaThreshold", "Luma_green", 0.70, 1.0, 0.0, 180.0, Some((30.0, 6.0))),
    ("ctl_vision_measure", "mode", "LumaThreshold", "Luma_none", 0.72, 0.0, 0.0, 0.0, Some((0.0, 0.0))),
    ("ctl_vision_measure", "mode", "LumaThreshold", "Luma_grey", 0.40, 1.0, 0.0, 5640.0, None),
    ("ctl_vision_measure", "mode", "ColorDelta", "Delta_bars", 0.47, 3.0, 2.0, 240.0, Some((40.0, 6.0))),
    ("ctl_vision_measure", "mode", "ColorDelta", "Delta_none", 0.49, 0.0, 0.0, 0.0, Some((0.0, 0.0))),
];

#[test]
fn detection_mode_options_segment_by_red_channel_rec709_luma_and_border_colour_delta() {
    let mut proj = Project::default();
    for (kind, key, option, name, thr, ..) in ROWS {
        let id = proj.add(kind, [0.0, 0.0]);
        proj.components.iter_mut().find(|c| c.id == id).expect("monitor").name = (*name).into();
        proj.set(id, key, ch(option));
        proj.set(id, "threshold", n(*thr));
        proj.set(id, "mm_per_px", n(1.0));
        proj.set(id, "min_blob_px", i(4));
    }
    let mut res = empty_result(&proj, 0);
    res.time = vec![0.0];
    res.sensor_raw.push(SensorRawCapture {
        comp: "Cam".into(),
        kind: CAMERA.into(),
        data: SensorRawData::CameraRgba(vec![test_frame()]),
        comp_id: 1,
        body_idx: 0,
        mount_offset: [0.0; 3],
        mount_quat: [1.0, 0.0, 0.0, 0.0],
        fov_deg: 45.0,
        aspect: 1.6,
        max_range: 100.0,
        exposure_label: String::new(),
        vision_overlays: Vec::new(),
    });
    evaluate_vision_blocks(&proj, &mut res);

    let get = |comp: &str, name: &str| -> f64 {
        let k = res
            .channels
            .iter()
            .position(|c| c.comp == comp && c.name == name)
            .unwrap_or_else(|| panic!("channel {comp}:{name} missing"));
        res.data[k][0]
    };
    for (_, _, option, name, thr, count, gaps, area, bar) in ROWS {
        let label = format!("{option} threshold {thr}");
        assert_eq!(get(name, "blob_count"), *count, "{label}: blob count");
        assert_eq!(get(name, "gap_count"), *gaps, "{label}: gap count");
        close(get(name, "area_mm2"), *area, 1e-9, &format!("{label}: area of the largest blob"));
        if let Some((len, wid)) = bar {
            close(get(name, "measured_length_mm"), *len, 1e-9, &format!("{label}: length"));
            close(get(name, "measured_width_mm"), *wid, 1e-9, &format!("{label}: width"));
        }
    }
}

#[test]
fn vision_measure_runs_end_to_end_when_sensor_module_is_available() {
    if omp::chrono::sensor_available() == 0 {
        skip_note("Chrono::Sensor not available");
        return;
    }
    let mut bld = B::new("vision_measure_e2e", "");
    let body = bld.add("body", "Rig", 0.0, 0.0, &[("mass_mode", ch("Point mass")), ("fixed", b(true))]);
    let cam = bld.add(
        "sens_camera",
        "Cam",
        160.0,
        0.0,
        &[("store_raw", b(true)), ("width", i(64)), ("height", i(48)), ("fps", n(20.0))],
    );
    bld.add(
        "ctl_vision_measure",
        "Vis",
        320.0,
        0.0,
        &[("mode", ch("RedChannel")), ("threshold", n(0.5)), ("mm_per_px", n(1.0)), ("min_blob_px", i(4))],
    );
    bld.con(cam, "body", body, "frame");
    bld.p.study.kind = StudyKind::Transient;
    bld.p.study.t_end = 0.1;
    bld.p.study.dt = 0.01;
    bld.p.study.out_dt = 0.05;
    let r = run(&bld.p, 0);
    assert!(r.error.is_none(), "vision e2e run failed: {:?}", r.error);
    let bc = channel(&r, "Vis", "blob_count");
    assert!(!bc.is_empty() && bc.iter().all(|v| v.is_finite() && *v >= 0.0), "invalid blob_count: {bc:?}");
}
