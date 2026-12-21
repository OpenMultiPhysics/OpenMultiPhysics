//! Validation of the pure-Rust RGBA8 telemetry HUD compositor (`omp::render::hud`), HUD-enabled
//! export pipeline (`omp::render::export::run_export_with_options`), and modal impact audio WAV
//! synthesis (`omp::audio::synthesize_case_impact_wav` / `write_wav`).
//!
//! Independent references:
//! * **HUD compositor & export pipeline**:
//!   - Every configured corner panel (`TopLeft` camera PiP, `TopRight` PLC ladder, `BottomLeft`
//!     time-series curve, `BottomRight` AMR/LiDAR map) and the top title/timestamp bar modify pixels
//!     strictly inside their anchored regions while preserving framebuffer dimensions (`w * h * 4`)
//!     and leaving the central 3D viewport unobstructed.
//!   - Degenerate inputs (`0 x 0`, tiny `16 x 16` buffers, `NaN` timestamps) return cleanly without
//!     panicking.
//! * **Modal impact audio & 16-bit PCM WAV format** (Microsoft/IBM RIFF WAVE specification;
//!   Kirchhoff–Love plate & Euler–Bernoulli rod modes):
//!   - A 1.0 kg steel sphere ($R = 0.05\text{ m}$) dropped from bottom clearance $H = 0.10\text{ m}$
//!     onto an SMC floor hits at $t_{\text{imp}} = \sqrt{2H/g} = 0.1428\text{ s}$ with
//!     $|v_{\text{imp}}| = \sqrt{2gH} = 1.401\text{ m/s}$, producing a contact normal-force peak
//!     detected by `sensor_contact` and `synthesize_case_impact_wav`.
//!   - The written 16-bit mono PCM WAV file has exact 44-byte RIFF/WAVE header fields
//!     (`audio_format = 1`, `channels = 1`, `bits_per_sample = 16`, `byte_rate = 2 * fs`,
//!     `data_len = 2 * round((t_end + tail_s) * fs)`), peak amplitude normalized to
//!     $-1\text{ dBFS}$ ($0.891 \times 32767 \approx 29\,195$), non-silent RMS energy, and all PCM
//!     samples bounded in `[-32768, 32767]`.

use crate::common::*;
use crate::util::{out_dir, repeated_source};
use omp::audio::{
    ImpactEvent, ImpactSynthConfig, steel_bolt_modes, steel_plate_modes, synthesize_case_impact_wav,
    synthesize_impact_audio, write_wav,
};
use omp::model::ContactMethod;
use omp::render::export::{
    AnimationOptions, ExportJob, FrameSel, ImageFormat, Preset, StillRequest, run_export_with_options,
};
use omp::render::hud::{
    CameraInsetPanel, HudAnchor, HudConfig, LidarMapPanel, PlcPanel, PlcRungSpec, TimeSeriesPanel, composite_hud_rgba,
};
use omp::run::ChannelMeta;
use omp::sensors::{CameraRgbaFrame, LidarPointCloud, SensorRawCapture, SensorRawData};

fn blank_case_result() -> CaseResult {
    CaseResult {
        case: 0,
        case_name: "synthetic".into(),
        kind: StudyKind::Transient,
        channels: vec![],
        time: vec![],
        data: vec![],
        frames: vec![],
        modes: vec![],
        spectra: vec![],
        visuals: vec![],
        arrows: vec![],
        fields: vec![],
        metrics: vec![],
        size: 1.0,
        log: vec![],
        error: None,
        wall_time: 0.0,
        simulated_time: None,
        solver_wall_time: None,
        n_coords: (0, 0, 0),
        field_name: String::new(),
        harmonics: vec![],
        flow: None,
        flow_frames: vec![],
        audio: vec![],
        curves: vec![],
        pathways: vec![],
        circ: None,
        mech: None,
        therm: None,
        vehicles: vec![],
        cfd: None,
        nozzle_fields: vec![],
        pde_fields: vec![],
        mag: None,
        mag_3d: None,
        sensor_raw: vec![],
        audit: None,
        topopt: None,
        stress_tensors: vec![],
        fe_volumes: vec![],
        fatigue_maps: vec![],
        store: None,
        store_key: omp::run::StoreKey::fresh(),
        sections: Default::default(),
    }
}

fn synthetic_telemetry_result() -> CaseResult {
    let mut res = blank_case_result();
    let n = 21usize;
    res.time = (0..n).map(|k| k as f64 * 0.1).collect();

    let push = |res: &mut CaseResult, comp: &str, name: &str, unit: &str, vals: Vec<f64>| {
        res.channels.push(ChannelMeta { comp: comp.into(), name: name.into(), unit: unit.into() });
        res.data.push(vals);
    };

    let temps: Vec<f64> = (0..n)
        .map(|k| {
            let s = k as f64 / (n - 1) as f64;
            300.0 + 1550.0 * (std::f64::consts::PI * s).sin()
        })
        .collect();
    push(&mut res, "Weld", "T_max", "K", temps);
    push(&mut res, "PLC", "safety_ok", "-", vec![1.0; n]);
    push(&mut res, "PLC", "run_cmd", "-", (0..n).map(|k| if k >= 3 && k <= 16 { 1.0 } else { 0.0 }).collect());

    let x_true: Vec<f64> = (0..n).map(|k| 1.0 + 0.35 * k as f64).collect();
    let y_true: Vec<f64> = (0..n).map(|k| 1.5 + 0.08 * k as f64).collect();
    let x_est: Vec<f64> = x_true.iter().map(|x| x + 0.008).collect();
    let y_est: Vec<f64> = y_true.iter().map(|y| y - 0.005).collect();
    push(&mut res, "AMR", "x_true", "m", x_true);
    push(&mut res, "AMR", "y_true", "m", y_true);
    push(&mut res, "AMR", "x_est", "m", x_est);
    push(&mut res, "AMR", "y_est", "m", y_est);

    // Synthetic 32x24 thermal camera frame for the CameraInsetPanel PiP.
    let (cw, ch_h) = (32u32, 24u32);
    let mut cam_rgba = Vec::with_capacity((cw * ch_h * 4) as usize);
    for y in 0..ch_h {
        for x in 0..cw {
            let hot = (10..22).contains(&x) && (9..15).contains(&y);
            let px = if hot { [250, 175, 30, 255] } else { [24, 38, 72, 255] };
            cam_rgba.extend_from_slice(&px);
        }
    }
    res.sensor_raw.push(SensorRawCapture {
        comp: "Cam".into(),
        kind: "sens_camera".into(),
        data: SensorRawData::CameraRgba(vec![CameraRgbaFrame { t: 1.0, width: cw, height: ch_h, rgba: cam_rgba }]),
        comp_id: 0,
        body_idx: -1,
        mount_offset: [0.0; 3],
        mount_quat: [1.0, 0.0, 0.0, 0.0],
        fov_deg: 0.0,
        aspect: 0.0,
        max_range: 0.0,
        exposure_label: String::new(),
        vision_overlays: Vec::new(),
    });

    // Synthetic LiDAR scan for LidarMapPanel.
    let pts: Vec<[f32; 4]> = (0..36)
        .map(|k| {
            let ang = (k as f32) * std::f32::consts::TAU / 36.0;
            [2.0 * ang.cos(), 2.0 * ang.sin(), 0.0, 1.0]
        })
        .collect();
    res.sensor_raw.push(SensorRawCapture {
        comp: "Lidar".into(),
        kind: "sens_lidar".into(),
        data: SensorRawData::Lidar(vec![LidarPointCloud {
            t: 1.0,
            points: pts,
            sensor_pos: [0.0; 3],
            sensor_quat: [1.0, 0.0, 0.0, 0.0],
        }]),
        comp_id: 0,
        body_idx: -1,
        mount_offset: [0.0; 3],
        mount_quat: [1.0, 0.0, 0.0, 0.0],
        fov_deg: 0.0,
        aspect: 0.0,
        max_range: 0.0,
        exposure_label: String::new(),
        vision_overlays: Vec::new(),
    });

    res
}

fn full_hud_config() -> HudConfig {
    HudConfig {
        title: "HUD Validation".into(),
        show_title_bar: true,
        time_series: vec![TimeSeriesPanel {
            title: "Weld Temp".into(),
            comp: "Weld".into(),
            channel: "T_max".into(),
            unit: "K".into(),
            threshold: Some((1720.0, "T_melt".into())),
            y_range: None,
            color: [255, 172, 48],
            anchor: HudAnchor::BottomLeft,
        }],
        plc: Some(PlcPanel {
            title: "PLC Ladder".into(),
            rungs: vec![PlcRungSpec {
                label: "R1".into(),
                contacts: vec![("PLC".into(), "safety_ok".into(), "SAFE".into(), false)],
                coil: ("PLC".into(), "run_cmd".into(), "RUN".into()),
            }],
            tags: vec![("PLC".into(), "safety_ok".into(), "OK".into())],
            anchor: HudAnchor::TopRight,
        }),
        lidar_map: Some(LidarMapPanel {
            title: "AMR Map".into(),
            floorplan_m: Some([0.0, 0.0, 10.0, 6.0]),
            planned_path: vec![[1.0, 1.5], [8.0, 1.5], [8.0, 4.5]],
            actual_xy: Some(("AMR".into(), "x_true".into(), "y_true".into())),
            estimated_xy: Some(("AMR".into(), "x_est".into(), "y_est".into())),
            lidar_comp: Some("Lidar".into()),
            anchor: HudAnchor::BottomRight,
        }),
        camera_inset: Some(CameraInsetPanel {
            title: "Cam PiP".into(),
            camera_comp: "Cam".into(),
            metric: None,
            pass_range: None,
            pass_channel: None,
            weld_length_mm: Some(32.5),
            status_pass: Some(true),
            anchor: HudAnchor::TopLeft,
        }),
        exposure_badge: None,
        opacity: 0.85,
    }
}

fn changed_pixels_in_rect(a: &[u8], b: &[u8], w: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> usize {
    let mut count = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let off = 4 * (y * w + x);
            if a[off..off + 3] != b[off..off + 3] {
                count += 1;
            }
        }
    }
    count
}

#[test]
fn hud_compositor_and_export_options_draw_nonempty_overlay() {
    let res = synthetic_telemetry_result();
    let cfg = full_hud_config();

    // 1. Direct RGBA8 framebuffer compositing across all 4 corner panels + top title bar.
    let (w, h) = (640u32, 360u32);
    let bg = [200u8, 210, 220, 255];
    let baseline: Vec<u8> = bg.into_iter().cycle().take((w * h * 4) as usize).collect();
    let mut frame = baseline.clone();

    composite_hud_rgba(&mut frame, w, h, 1.0, &cfg, &res);
    assert_eq!(frame.len(), (w * h * 4) as usize);

    let wu = w as usize;
    let hu = h as usize;
    let top_bar_diff = changed_pixels_in_rect(&baseline, &frame, wu, 0, 0, wu, 18);
    let tl_diff = changed_pixels_in_rect(&baseline, &frame, wu, 0, 20, wu / 3, hu / 2);
    let tr_diff = changed_pixels_in_rect(&baseline, &frame, wu, 2 * wu / 3, 20, wu, hu / 2);
    let bl_diff = changed_pixels_in_rect(&baseline, &frame, wu, 0, hu / 2, wu / 3, hu);
    let br_diff = changed_pixels_in_rect(&baseline, &frame, wu, 2 * wu / 3, hu / 2, wu, hu);
    let center_diff = changed_pixels_in_rect(&baseline, &frame, wu, 240, 120, 400, 240);

    assert!(top_bar_diff > 1000, "title bar should draw pixels, changed={top_bar_diff}");
    assert!(tl_diff > 2000, "TopLeft camera PiP should draw pixels, changed={tl_diff}");
    assert!(tr_diff > 2000, "TopRight PLC panel should draw pixels, changed={tr_diff}");
    assert!(bl_diff > 2000, "BottomLeft time-series panel should draw pixels, changed={bl_diff}");
    assert!(br_diff > 2000, "BottomRight LiDAR panel should draw pixels, changed={br_diff}");
    assert_eq!(center_diff, 0, "HUD panels must not obstruct center viewport (changed={center_diff})");

    // Robustness on degenerate buffers and NaN frame timestamp.
    let mut empty_buf: Vec<u8> = Vec::new();
    composite_hud_rgba(&mut empty_buf, 0, 0, 0.0, &cfg, &res);
    let mut tiny_buf = vec![128u8; 16 * 16 * 4];
    composite_hud_rgba(&mut tiny_buf, 16, 16, f64::NAN, &cfg, &res);

    // 2. End-to-end run_export_with_options with HUD enabled into target/tmp/render/hud_test/.
    let dir = out_dir("hud_test");
    let _ = std::fs::remove_dir_all(&dir);
    let src = repeated_source("fourbar", 2, 0.5);
    let req = StillRequest { preset: Preset::Raster, width: 320, height: 240, ..Default::default() };

    let job_plain = ExportJob {
        frames: FrameSel::One(1),
        request: req.clone(),
        format: ImageFormat::Png8,
        out: dir.join("plain.png"),
        ..Default::default()
    };
    let rep_plain =
        run_export_with_options(&src, &job_plain, &AnimationOptions::default(), Some(&res), None, &mut |_| true)
            .expect("plain raster export");

    let job_hud = ExportJob {
        frames: FrameSel::One(1),
        request: req,
        format: ImageFormat::Png8,
        out: dir.join("with_hud.png"),
        ..Default::default()
    };
    let opts = AnimationOptions { hud: Some(cfg), audio_wav: None, ..Default::default() };
    let rep_hud =
        run_export_with_options(&src, &job_hud, &opts, Some(&res), None, &mut |_| true).expect("HUD raster export");

    assert_eq!(rep_plain.files.len(), 1);
    assert_eq!(rep_hud.files.len(), 1);
    let img_plain = image::open(&rep_plain.files[0]).expect("open plain PNG").to_rgba8();
    let img_hud = image::open(&rep_hud.files[0]).expect("open HUD PNG").to_rgba8();
    assert_eq!(img_plain.dimensions(), (320, 240));
    assert_eq!(img_hud.dimensions(), (320, 240));

    let hud_changed = changed_pixels_in_rect(img_plain.as_raw(), img_hud.as_raw(), 320, 0, 0, 320, 240);
    assert!(hud_changed > 5000, "exported PNG with HUD enabled should modify overlay pixels, changed={hud_changed}");
}

#[test]
fn impact_audio_synthesizes_valid_wav_from_contact_case() {
    // 1. Run a compact Chrono drop-impact case measured by sensor_contact.
    let mut bld = B::new("Sphere drop impact audio check", "");
    let floor =
        bld.add("floor", "Floor", 100.0, 260.0, &[("young", n(1.0e7)), ("friction", n(0.3)), ("restitution", n(0.6))]);
    bld.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.05], [2.0, 2.0, 0.10], [0.0; 3]));

    let ball = bld.add(
        "body",
        "Ball",
        100.0,
        120.0,
        &[
            ("mass", n(1.0)),
            ("pos", v3(0.0, 0.0, 0.15)),
            ("collide", b(true)),
            ("young", n(1.0e7)),
            ("friction", n(0.3)),
            ("restitution", n(0.6)),
        ],
    );
    bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], 0.05));

    let sensor = bld.add(
        "sensor_contact",
        "DropPlate",
        320.0,
        120.0,
        &[("counterpart", Value::Text("Floor".into())), ("rate", n(0.0))],
    );
    bld.con(sensor, "body", ball, "frame");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.contact_method = ContactMethod::Smc;
    p.study.gravity = [0.0, 0.0, -9.81];
    p.study.t_end = 0.40;
    p.study.dt = 1.0e-3;
    p.study.out_dt = 2.0e-3;

    let r = run(&p, 0);

    // 2. Synthesize 16-bit mono PCM WAV directly from the simulated contact force channel.
    let dir = out_dir("impact_audio_test");
    let _ = std::fs::remove_dir_all(&dir);
    let wav_path = dir.join("drop_impact.wav");

    let sample_rate = 16_000u32;
    let tail_s = 0.15_f64;
    let cfg = ImpactSynthConfig {
        sample_rate,
        force_threshold_n: 5.0,
        min_gap_s: 0.02,
        component_filter: Some("DropPlate".into()),
        modes: steel_plate_modes(0.005, 0.35),
        tail_s,
        machine_tracks: Vec::new(),
        impact_gain: 1.0,
        machine_gain: 0.0,
    };

    let n_events = synthesize_case_impact_wav(&r, &wav_path, &cfg).expect("synthesize_case_impact_wav");
    assert!(n_events >= 1, "expected at least 1 drop-impact event, got {n_events}");

    let bytes = std::fs::read(&wav_path).expect("read synthesized WAV");
    assert!(bytes.len() > 44, "WAV file too short: {} bytes", bytes.len());
    assert_eq!(&bytes[0..4], b"RIFF", "missing RIFF magic");
    assert_eq!(&bytes[8..12], b"WAVE", "missing WAVE magic");
    assert_eq!(&bytes[12..16], b"fmt ", "missing fmt chunk");
    assert_eq!(&bytes[36..40], b"data", "missing data chunk");

    let chunk_size = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let fmt_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let audio_fmt = u16::from_le_bytes(bytes[20..22].try_into().unwrap());
    let channels = u16::from_le_bytes(bytes[22..24].try_into().unwrap());
    let wav_rate = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let byte_rate = u32::from_le_bytes(bytes[28..32].try_into().unwrap());
    let block_align = u16::from_le_bytes(bytes[32..34].try_into().unwrap());
    let bits_per_sample = u16::from_le_bytes(bytes[34..36].try_into().unwrap());
    let data_len = u32::from_le_bytes(bytes[40..44].try_into().unwrap());

    assert_eq!(fmt_len, 16);
    assert_eq!(audio_fmt, 1, "expected PCM format tag 1");
    assert_eq!(channels, 1, "expected mono channel count 1");
    assert_eq!(wav_rate, sample_rate);
    assert_eq!(byte_rate, sample_rate * 2);
    assert_eq!(block_align, 2);
    assert_eq!(bits_per_sample, 16);
    assert_eq!(chunk_size, 36 + data_len);
    assert_eq!(bytes.len(), 44 + data_len as usize);

    let t_end = *r.time.last().unwrap();
    let expected_samples = ((t_end + tail_s) * sample_rate as f64).round() as usize;
    let pcm_samples: Vec<i16> = bytes[44..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(
        pcm_samples.len(),
        expected_samples,
        "PCM sample count {} vs expected {expected_samples}",
        pcm_samples.len()
    );

    let peak_pcm = pcm_samples.iter().map(|&s| (s as i32).abs()).max().unwrap_or(0);
    let rms_pcm = (pcm_samples.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / pcm_samples.len() as f64).sqrt();
    // Peak normalized to -1 dBFS (0.891 * 32767 = 29195.4); allow 1% quantization / rounding.
    assert_rel_close(peak_pcm as f64, 0.891 * 32767.0, 0.01, "impact WAV peak amplitude (-1 dBFS)");
    assert!(rms_pcm > 500.0, "impact WAV should carry non-silent RMS energy, got {rms_pcm:.1}");

    // 3. Verify direct write_wav round-trip with steel_bolt_modes on a single impulse.
    let direct_path = dir.join("bolt_ring.wav");
    let bolt_clip = synthesize_impact_audio(
        &[ImpactEvent { time_s: 0.02, peak_force_n: 150.0, impulse_ns: 0.15, duration_s: 0.0005, source_index: 0 }],
        &steel_bolt_modes(0.010, 0.08),
        0.25,
        sample_rate,
    );
    write_wav(&direct_path, &bolt_clip).expect("write_wav bolt clip");
    let bolt_bytes = std::fs::read(&direct_path).expect("read bolt WAV");
    assert_eq!(&bolt_bytes[0..4], b"RIFF");
    assert_eq!(&bolt_bytes[8..12], b"WAVE");
    assert_eq!(bolt_bytes.len(), 44 + (0.25 * sample_rate as f64) as usize * 2);
}
