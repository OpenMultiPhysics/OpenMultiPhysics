//! Validation of IEC 61131-3 PLC virtual commissioning (`ctl_plc`: Structured Text, Ladder Logic,
//! Sequential Function Chart, fail-safe E-stop gate, and timed fault injection) and 2D/3D LiDAR
//! scan-matching localization (`ctl_lidar_localize`).
//!
//! Independent references:
//! * **Closed-loop ST PLC on a Chrono rotary motor with viscous drag & E-stop** (IEC 61131-3 cyclic
//!   scan; first-order rotational dynamics $J \dot{\omega} + c \omega = \tau$):
//!   - Flywheel inertia $J = 0.05\text{ kg}\cdot\text{m}^2$, viscous drag $c = 0.4\text{ N}\cdot\text{m}\cdot\text{s/rad}$,
//!     proportional ST law $\tau_{\text{cmd}} = K_p (\omega_{\text{ref}} - \omega)$ with
//!     $K_p = 2.0\text{ N}\cdot\text{m}\cdot\text{s/rad}$ and $\omega_{\text{ref}} = 5.0\text{ rad/s}$
//!     sampled at $T_{\text{scan}} = 10\text{ ms}$.
//!   - Enabled ($t < 0.50\text{ s}$): exact steady speed
//!     $\omega_{\text{ss}} = \frac{K_p \omega_{\text{ref}}}{c + K_p} = \frac{10.0}{2.4} = 4.1667\text{ rad/s}$
//!     with time constant $\tau_{\text{on}} = J/(c + K_p) = 20.8\text{ ms}$.
//!   - E-stop trip at $t = 0.50\text{ s}$: `safety_ok` and `io:torque_cmd` drop to `0` within
//!     $1\,T_{\text{scan}} = 10\text{ ms}$, and the rotor coasts down exponentially with
//!     $\tau_{\text{off}} = J/c = 0.125\text{ s}$ ($\omega(1.20\text{ s}) \approx 4.17\,e^{-5.6} = 0.015\text{ rad/s}$).
//! * **Ladder Logic (LD) + timed fault injection** & **Sequential Function Chart (SFC)**:
//!   - Ladder rung `[sensor_in] [/estop_trip] -> (run_out)` stays de-energized until a timed
//!     `FaultMode::StuckHigh` window on `sensor_in` over $t \in [0.20, 0.40]\text{ s}$ energizes
//!     rung 0 (`rung_mask = 1`, `io:run_out = 1`), then returns cleanly to `0` after $t = 0.40\text{ s}$.
//!   - Three-step SFC (`0 Idle -> 1 Active -> 2 Done`) transitions deterministically on `step_time`
//!     at $0.15\text{ s}$ and $0.35\text{ s}$, updating `active_sfc_step` and `io:cmd_out`.
//! * **LiDAR PL-ICP scan-matching localization** (Chen & Medioni 1992; Censi 2008; Huber 1981):
//!   - A rigid AMR body translating through a walled factory aisle with asymmetric rack/pillar
//!     features is tracked by `ctl_lidar_localize` (720 planar rays, 10 mm range noise) with bounded
//!     position error ($\text{RMS} < 30\text{ mm}$, $\max < 50\text{ mm}$) and heading error
//!     ($< 2^\circ$), outperforming uncorrected wheel-odometry / gyro drift.

use crate::common::*;
use omp::plc::{FaultMode, FaultSpec, IoBinding, IoDir, PlcType};
use omp::robotics::localize::{AmrDriveConfig, FloorplanMap2D, run_amr_localization_route};
use omp::sensors::SensorRawData;

fn make_io(
    tag: &str,
    dir: IoDir,
    data_type: PlcType,
    unit: &str,
    default_val: f64,
    comp: &str,
    ch_name: &str,
) -> IoBinding {
    IoBinding {
        tag: tag.into(),
        dir,
        data_type,
        unit: unit.into(),
        default_val,
        description: String::new(),
        target_component: comp.into(),
        target_channel: ch_name.into(),
        scale: 1.0,
        offset: 0.0,
        threshold: 0.5,
    }
}

const PLC_LD: (&str, &str, &str) = ("ctl_plc", "lang", "Ladder Logic (LD)");
const PLC_SFC: (&str, &str, &str) = ("ctl_plc", "lang", "Sequential Function Chart (SFC)");

#[test]
fn plc_st_ladder_sfc_closed_loop_motor_estop_and_fault_injection() {
    // ------------------------------------------------------------------
    // 1. Closed-loop Structured Text (ST) PLC driving Chrono motor_rot + inertia with mid-run E-stop
    // ------------------------------------------------------------------
    let (j_rot, c_drag, kp, w_ref) = (0.05_f64, 0.4_f64, 2.0_f64, 5.0_f64);
    let t_estop = 0.50_f64;
    let scan_ms = 10.0_f64;

    let mut bld = B::new("PLC ST closed-loop motor with E-stop", "");
    let gnd = bld.add("ground", "Ground", 80.0, 260.0, &[]);
    let wheel = bld.add(
        "body",
        "Flywheel",
        320.0,
        100.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(2.0)),
            ("inertia", v3(j_rot, j_rot, j_rot)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    bld.set_geom(wheel, cyl_asset("Flywheel", [0.0, 0.0, -0.02], [0.0, 0.0, 0.02], 0.10));

    let motor = bld.add(
        "motor_rot",
        "DriveMotor",
        240.0,
        240.0,
        &[
            ("mode", ch("Torque")),
            ("guide", ch("Revolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Const { v: 0.0 })),
        ],
    );
    let drag = bld.add(
        "rsda",
        "ViscousDrag",
        420.0,
        240.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("k", n(0.0)), ("c", n(c_drag))],
    );
    bld.con(motor, "rotor", wheel, "frame");
    bld.con(motor, "stator", gnd, "frame");
    bld.con(drag, "A", wheel, "frame");
    bld.con(drag, "B", gnd, "frame");

    // Safety E-stop healthy (1.0) for t < 0.50 s, tripped (0.0) for t >= 0.50 s.
    bld.add(
        "ctl_math",
        "EstopSignal",
        80.0,
        80.0,
        &[("op", ch("CustomExpr")), ("expr", Value::Text("if(lt(t, 0.5), 1.0, 0.0)".into()))],
    );

    let st_prog = r#"
        VAR
            kp : REAL := 2.0;
            w_ref : REAL := 5.0;
        END_VAR
        safety_ok := estop_ok;
        IF estop_ok THEN
            torque_cmd := kp * (w_ref - motor_speed);
            IF torque_cmd < 0.0 THEN
                torque_cmd := 0.0;
            END_IF;
        ELSE
            torque_cmd := 0.0;
        END_IF;
    "#;
    let st_io = vec![
        make_io("estop_ok", IoDir::Di, PlcType::Bool, "-", 1.0, "EstopSignal", "out"),
        make_io("motor_speed", IoDir::Ai, PlcType::Real, "rad/s", 0.0, "DriveMotor", "speed"),
        make_io("torque_cmd", IoDir::Ao, PlcType::Real, "N*m", 0.0, "DriveMotor", "fn"),
    ];
    bld.add(
        "ctl_plc",
        "DrivePLC",
        240.0,
        80.0,
        &[
            ("lang", ch("Structured Text (ST)")),
            ("program", Value::Text(st_prog.into())),
            ("io_map", Value::Text(serde_json::to_string(&st_io).unwrap())),
            ("scan_ms", n(scan_ms)),
            ("watchdog_ms", n(50.0)),
            ("safety_gate", b(true)),
            ("emit_io_channels", b(true)),
        ],
    );

    let mut p_st = bld.p;
    p_st.study.kind = StudyKind::Transient;
    p_st.study.gravity = [0.0; 3];
    p_st.study.t_end = 1.20;
    p_st.study.dt = 2.0e-3;
    p_st.study.out_dt = 5.0e-3;

    let r_st = run(&p_st, 0);
    let w_ch = channel(&r_st, "DriveMotor", "speed");
    let safety_ch = channel(&r_st, "DrivePLC", "safety_ok");
    let cmd_ch = channel(&r_st, "DrivePLC", "io:torque_cmd");

    // Steady-state closed-loop speed before E-stop: w_ss = kp * w_ref / (c_drag + kp) = 4.1667 rad/s.
    let w_ss_exact = kp * w_ref / (c_drag + kp);
    let i_pre = index_at_time(&r_st.time, 0.45);
    assert!(
        safety_ch[i_pre] > 0.5 && cmd_ch[i_pre] > 0.5,
        "pre-E-stop PLC must be enabled: safety_ok={}, torque_cmd={}",
        safety_ch[i_pre],
        cmd_ch[i_pre]
    );
    // 3% tolerance accounts for 10 ms cyclic-scan zero-order hold discretization.
    assert_rel_close(w_ch[i_pre], w_ss_exact, 0.03, "closed-loop motor speed before E-stop");

    // E-stop trip drops PLC safety_ok and torque_cmd to 0 within 1 scan_ms (10 ms).
    let i_post_1scan = index_at_time(&r_st.time, t_estop + scan_ms * 1e-3 + 1e-4);
    assert!(
        safety_ch[i_post_1scan] < 0.5 && cmd_ch[i_post_1scan].abs() < 1e-9,
        "E-stop must zero PLC output within 1 scan (t={:.3} s): safety_ok={}, torque_cmd={}",
        r_st.time[i_post_1scan],
        safety_ch[i_post_1scan],
        cmd_ch[i_post_1scan]
    );

    // Viscous spin-down after E-stop: tau_off = J / c = 0.125 s. One time constant after the trip the speed is
    // e^-1 = 0.368 of the speed before it; the torque may stay on for up to one scan (10 ms) after the trip, which
    // raises the ratio to at most e^-(0.115 / 0.125) = 0.399. Band 0.35 .. 0.42.
    let i_mid_decay = index_at_time(&r_st.time, t_estop + j_rot / c_drag);
    assert!(
        w_ch[i_mid_decay] < 0.42 * w_ch[i_pre] && w_ch[i_mid_decay] > 0.35 * w_ch[i_pre],
        "speed 1*tau after E-stop ({:.3} rad/s) should decay near e^-1 * {:.3} rad/s",
        w_ch[i_mid_decay],
        w_ch[i_pre]
    );
    let w_final = *w_ch.last().unwrap();
    assert!(w_final.abs() < 0.08, "motor should decelerate cleanly to near rest by t=1.2 s, got {w_final:.4} rad/s");

    // ------------------------------------------------------------------
    // 2. Ladder Logic (LD) + timed FaultSpec injection inside ctl_plc
    // ------------------------------------------------------------------
    let mut b_ld = B::new("PLC Ladder and fault injection", "");
    b_ld.add("shaft", "Clock", 80.0, 220.0, &[("inertia", n(1.0))]);
    b_ld.add("ctl_math", "SensorSrc", 80.0, 80.0, &[("op", ch("CustomExpr")), ("expr", Value::Text("0.0".into()))]);
    let ld_prog = "RUNG EnableRun: [sensor_in] [/estop_trip] -> (run_out)";
    let ld_io = vec![
        make_io("sensor_in", IoDir::Di, PlcType::Bool, "-", 0.0, "SensorSrc", "out"),
        make_io("estop_trip", IoDir::Di, PlcType::Bool, "-", 0.0, "", ""),
        make_io("run_out", IoDir::Do, PlcType::Bool, "-", 0.0, "", ""),
    ];
    let ld_faults = vec![FaultSpec {
        tag: "sensor_in".into(),
        mode: FaultMode::StuckHigh,
        t_start: 0.20,
        t_end: Some(0.40),
        value: None,
        delay_scans: 0,
    }];
    b_ld.add(
        PLC_LD.0,
        "LadderPLC",
        280.0,
        80.0,
        &[
            (PLC_LD.1, ch(PLC_LD.2)),
            ("program", Value::Text(ld_prog.into())),
            ("io_map", Value::Text(serde_json::to_string(&ld_io).unwrap())),
            ("faults", Value::Text(serde_json::to_string(&ld_faults).unwrap())),
            ("scan_ms", n(10.0)),
            ("emit_io_channels", b(true)),
        ],
    );
    let mut p_ld = b_ld.p;
    p_ld.study.kind = StudyKind::Transient;
    p_ld.study.gravity = [0.0; 3];
    p_ld.study.t_end = 0.60;
    p_ld.study.dt = 5.0e-3;
    p_ld.study.out_dt = 1.0e-2;

    let r_ld = run(&p_ld, 0);
    let sens_in = channel(&r_ld, "LadderPLC", "io:sensor_in");
    let run_out = channel(&r_ld, "LadderPLC", "io:run_out");
    let rung_mask = channel(&r_ld, "LadderPLC", "rung_mask");

    let k_before = index_at_time(&r_ld.time, 0.10);
    let k_during = index_at_time(&r_ld.time, 0.30);
    let k_after = index_at_time(&r_ld.time, 0.50);
    assert!(
        sens_in[k_before] < 0.5 && run_out[k_before] < 0.5 && rung_mask[k_before] < 0.5,
        "before fault (t=0.1 s): sensor_in={}, run_out={}, rung_mask={}",
        sens_in[k_before],
        run_out[k_before],
        rung_mask[k_before]
    );
    assert!(
        sens_in[k_during] > 0.5 && run_out[k_during] > 0.5 && (rung_mask[k_during] - 1.0).abs() < 1e-6,
        "during StuckHigh fault (t=0.3 s): sensor_in={}, run_out={}, rung_mask={}",
        sens_in[k_during],
        run_out[k_during],
        rung_mask[k_during]
    );
    assert!(
        sens_in[k_after] < 0.5 && run_out[k_after] < 0.5 && rung_mask[k_after] < 0.5,
        "after fault cleared (t=0.5 s): sensor_in={}, run_out={}, rung_mask={}",
        sens_in[k_after],
        run_out[k_after],
        rung_mask[k_after]
    );

    // ------------------------------------------------------------------
    // 3. Sequential Function Chart (SFC) stepping cleanly inside ctl_plc
    // ------------------------------------------------------------------
    let mut b_sfc = B::new("PLC SFC compact step machine", "");
    b_sfc.add("shaft", "Clock", 80.0, 220.0, &[("inertia", n(1.0))]);
    let sfc_prog = r#"
STEP 0 Idle INITIAL:
    N cmd_out = 0.0
STEP 1 Active:
    N cmd_out = 10.0
STEP 2 Done:
    N cmd_out = 2.0
TRANS 0 -> 1 WHEN step_time >= 0.15
TRANS 1 -> 2 WHEN step_time >= 0.20
"#;
    let sfc_io = vec![make_io("cmd_out", IoDir::Ao, PlcType::Real, "-", 0.0, "", "")];
    b_sfc.add(
        PLC_SFC.0,
        "SfcPLC",
        280.0,
        80.0,
        &[
            (PLC_SFC.1, ch(PLC_SFC.2)),
            ("program", Value::Text(sfc_prog.into())),
            ("io_map", Value::Text(serde_json::to_string(&sfc_io).unwrap())),
            ("scan_ms", n(10.0)),
            ("emit_io_channels", b(true)),
        ],
    );
    let mut p_sfc = b_sfc.p;
    p_sfc.study.kind = StudyKind::Transient;
    p_sfc.study.gravity = [0.0; 3];
    p_sfc.study.t_end = 0.50;
    p_sfc.study.dt = 5.0e-3;
    p_sfc.study.out_dt = 1.0e-2;

    let r_sfc = run(&p_sfc, 0);
    let step_ch = channel(&r_sfc, "SfcPLC", "active_sfc_step");
    let out_ch = channel(&r_sfc, "SfcPLC", "io:cmd_out");

    let ks0 = index_at_time(&r_sfc.time, 0.05);
    let ks1 = index_at_time(&r_sfc.time, 0.25);
    let ks2 = index_at_time(&r_sfc.time, 0.45);
    close(step_ch[ks0], 0.0, 1e-6, "SFC step at t=0.05 s");
    close(out_ch[ks0], 0.0, 1e-6, "SFC cmd_out at t=0.05 s");
    close(step_ch[ks1], 1.0, 1e-6, "SFC step at t=0.25 s");
    close(out_ch[ks1], 10.0, 1e-6, "SFC cmd_out at t=0.25 s");
    close(step_ch[ks2], 2.0, 1e-6, "SFC step at t=0.45 s");
    close(out_ch[ks2], 2.0, 1e-6, "SFC cmd_out at t=0.45 s");
}

#[test]
fn lidar_localize_post_step_tracks_factory_aisle() {
    let mut bld = B::new("AMR factory aisle LiDAR localization", "");
    let gnd = bld.add("ground", "FactoryBase", 80.0, 320.0, &[]);

    // Fixed rigid-body factory corridor walls and asymmetric pillars intersecting z_slice = 0.60 m.
    let walls: [(&str, [f64; 3], [f64; 3], f32); 6] = [
        ("SouthWall", [6.0, -0.15, 1.0], [12.0, 0.30, 2.0], 60.0),
        ("NorthWall", [6.0, 6.15, 1.0], [12.0, 0.30, 2.0], 120.0),
        ("WestWall", [-0.15, 3.0, 1.0], [0.30, 6.0, 2.0], 180.0),
        ("EastWall", [12.15, 3.0, 1.0], [0.30, 6.0, 2.0], 240.0),
        ("RackA", [4.5, 4.2, 1.0], [2.4, 1.0, 2.0], 300.0),
        ("DockPillar", [8.5, 4.4, 1.0], [1.2, 1.2, 2.0], 360.0),
    ];
    for (name, pos, sz, y_ui) in walls {
        let obs = bld.add(
            "body",
            name,
            640.0,
            y_ui,
            &[
                ("fixed", b(true)),
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(200.0)),
                ("inertia", v3(20.0, 20.0, 20.0)),
                ("pos", v3(pos[0], pos[1], pos[2])),
            ],
        );
        bld.set_geom(obs, box_asset(name, [0.0; 3], sz, [0.0; 3]));
    }

    // Moving AMR rigid body guided smoothly along the factory aisle (+X at 1.2 m/s over 3.0 s).
    let amr = bld.add("body", "AmrBody", 280.0, 200.0, &[("mass", n(35.0)), ("pos", v3(1.5, 1.5, 0.25))]);
    bld.set_geom(amr, box_asset("AmrBody", [0.0; 3], [0.70, 0.44, 0.24], [0.0; 3]));

    let drive = bld.add(
        "motor_lin",
        "AisleDrive",
        280.0,
        340.0,
        &[
            ("mode", ch("Speed")),
            ("guide", ch("Prismatic")),
            ("pos", v3(1.5, 1.5, 0.25)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Const { v: 1.2 })),
        ],
    );
    bld.con(drive, "slider", amr, "frame");
    bld.con(drive, "guide", gnd, "frame");

    // Attach sens_lidar when a Chrono::Sensor ray-tracing backend is available in this build.
    let has_rt_lidar = omp::chrono::sensor_available() >= 2;
    if !has_rt_lidar {
        // the localisation checks below still run; only the ray-traced sensor and its raw point cloud are left out
        crate::common::require_or_skip("OMP_REQUIRE_SENSOR", false, "a Chrono::Sensor ray-tracing backend (sens_lidar)");
    }
    let lidar_comp_name = if has_rt_lidar {
        let lidar = bld.add(
            "sens_lidar",
            "AmrLidar",
            460.0,
            140.0,
            &[
                ("rate", n(5.0)),
                ("h_samples", i(90)),
                ("v_channels", i(2)),
                ("hfov", n(360.0)),
                ("v_max", n(1.0)),
                ("v_min", n(-1.0)),
                ("max_dist", n(25.0)),
                ("store_raw", b(true)),
                ("offset", v3(0.25, 0.0, 0.35)),
            ],
        );
        bld.con(lidar, "body", amr, "frame");
        "AmrLidar"
    } else {
        ""
    };

    bld.add(
        "ctl_lidar_localize",
        "LidarLocalizer",
        460.0,
        280.0,
        &[
            ("lidar_comp", Value::Text(lidar_comp_name.into())),
            ("body_comp", Value::Text("AmrBody".into())),
            ("z_slice_m", n(0.60)),
            ("z_band_m", n(0.15)),
            ("n_rays", i(720)),
            ("fov_deg", n(360.0)),
            ("max_range_m", n(25.0)),
            ("lidar_noise_m", n(0.01)),
            ("seed", i(42)),
        ],
    );

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 3.0;
    p.study.dt = 1.0e-2;
    p.study.out_dt = 5.0e-2;

    let r = run(&p, 0);

    let x_true = channel(&r, "LidarLocalizer", "x_true");
    let y_true = channel(&r, "LidarLocalizer", "y_true");
    let x_est = channel(&r, "LidarLocalizer", "x_est");
    let y_est = channel(&r, "LidarLocalizer", "y_est");
    let pos_err = channel(&r, "LidarLocalizer", "pos_err_m");
    let hdg_err = channel(&r, "LidarLocalizer", "heading_err_deg");
    let scan_rms = channel(&r, "LidarLocalizer", "scan_match_rms_m");

    assert_eq!(x_est.len(), r.time.len());
    assert!(
        x_true
            .iter()
            .chain(&y_true)
            .chain(&x_est)
            .chain(&y_est)
            .chain(&pos_err)
            .chain(&hdg_err)
            .chain(&scan_rms)
            .all(|v| v.is_finite()),
        "all LidarLocalizer channels must be finite"
    );

    // AMR traverses 1.2 m/s * 3.0 s = 3.6 m along +X (from x = 1.5 m to x = 5.1 m).
    let x_final_true = *x_true.last().unwrap();
    let x_final_est = *x_est.last().unwrap();
    close(x_final_true, 5.1, 0.05, "AMR final ground-truth X");
    assert!(
        (x_final_est - x_final_true).abs() < 0.05,
        "estimated final X ({x_final_est:.4} m) vs ground truth ({x_final_true:.4} m)"
    );

    let rms_err = metric(&r, "LidarLocalizer", "rms_pos_err_m");
    let max_err = metric(&r, "LidarLocalizer", "max_pos_err_m");
    let max_hdg = metric(&r, "LidarLocalizer", "max_heading_err_deg");
    assert!(rms_err.is_finite() && rms_err < 0.03, "PL-ICP RMS position error {rms_err:.4} m exceeded 30 mm bound");
    assert!(max_err.is_finite() && max_err < 0.05, "PL-ICP max position error {max_err:.4} m exceeded 50 mm bound");
    assert!(max_hdg.is_finite() && max_hdg < 2.0, "PL-ICP max heading error {max_hdg:.3} deg exceeded 2 deg bound");

    if has_rt_lidar {
        let cap = r
            .sensor_raw
            .iter()
            .find(|c| c.comp == "AmrLidar")
            .expect("AmrLidar raw point clouds missing when RT backend is available");
        let SensorRawData::Lidar(scans) = &cap.data else {
            panic!("expected SensorRawData::Lidar for AmrLidar");
        };
        assert!(!scans.is_empty(), "AmrLidar produced zero scans");
    }

    // Verify FloorplanMap2D extracted from the Project also bounds multi-turn localization drift
    // far below uncorrected odometry drift.
    let map = FloorplanMap2D::from_project(&p, 0.60, &["AmrBody"]);
    assert!(map.walls.len() >= 6, "expected >= 6 walls extracted from Project, got {}", map.walls.len());
    let waypoints = [[1.5, 1.5], [10.0, 1.5], [10.0, 2.8], [1.5, 2.8]];
    let cfg = AmrDriveConfig {
        speed_mps: 1.5,
        scan_rate_hz: 10.0,
        n_rays: 720,
        lidar_noise_std_m: 0.015,
        odom_slip_bias: 0.04,
        gyro_bias_radps: 0.01,
        seed: 7,
        ..Default::default()
    };
    let trace = run_amr_localization_route(&map, &waypoints, &cfg);
    assert!(
        trace.max_pos_err_m < 0.03 && trace.final_odom_err_m > 5.0 * trace.rms_pos_err_m,
        "multi-turn PL-ICP max_err={:.4} m, rms={:.4} m vs odom_err={:.4} m",
        trace.max_pos_err_m,
        trace.rms_pos_err_m,
        trace.final_odom_err_m
    );
}
