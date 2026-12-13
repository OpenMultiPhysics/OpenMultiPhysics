//! Nonstandard perturbation, boundary-regime, and malformed-input stress tests for:
//! - 3D welding element-birth thermo-elastoplastic J2 FEM (`omp::am::weld_birth`):
//!   first-law discrete enthalpy balance (`|E_in - E_loss - E_stored| / max(E_in, 1) < 1e-10`),
//!   isothermal zero-power equilibrium, time-step convergence (`0.5x` / `2.0x` dt), and extreme
//!   high-power + high-convection (`h = 5000 W/(m^2*K)`) stability.
//! - IEC 61131-3 cyclic-scan PLC digital twin (`ctl_plc`, `omp::plc`):
//!   scan-rate perturbations (`1 ms` vs `50 ms`), simultaneous overlapping sensor/actuator faults
//!   with rapid E-stop chatter under ISO 13849-1 two-channel `SafetyRelay` + `safety_gate`, and
//!   40-cycle loopback Modbus-TCP SIL (`127.0.0.1`) stress with fault injection and clean shutdown.
//! - Embedded SolidCraft transactional batch engine (`omp::geom::solidcraft_bridge`) and
//!   parametric `CadLink` case synchronization (`omp::geom::cad_bridge`):
//!   clean `Err` + full rollback on degenerate scripts and NaN-free handling on zero/negative/OOB sweeps.
//! - Obstacle-avoiding 3D cable auto-router (`omp_cad::routing`):
//!   cluttered tight-clearance feasible corridor, completely enclosed/unreachable target termination
//!   without panic or infinite loop, and invalid-spec rejection.
//! - 2D/3D LiDAR PL-ICP scan-matching localization (`omp::robotics::localize`):
//!   high range noise (`sigma = 0.08 m`), sparse beam count, large initial pose offsets, and
//!   pathological scan inputs.
//! - OpenUSD binary Crate (`.usdc`), `.usdz`, and ASCII `.usda` readers (`omp::usd_crate`,
//!   `omp::usd_import`):
//!   truncated magic/headers, corrupt LZ4 blocks, oversized length claims, invalid ZIP archives,
//!   deeply nested `.usda` hierarchies, and cyclic reference guards.
//! - Pure-Rust FE/thermal software camera rasterizer (`omp::sensors::link`):
//!   zero-span (`t_min_k == t_max_k`) and inverted (`t_min_k > t_max_k`) temperature ranges,
//!   degenerate zero-area triangles, and camera poses on/inside the mesh.
//! - Representative manufacturing demos (`mfg_*`):
//!   `dt` and physical parameter scaling (`+/-25%`) verified for finiteness and physics audit health.

use crate::common::*;
use crate::{assert_all_finite, assert_audit_not_fail, set_comp_attr};
use omp::am::weld_birth::{
    WeldBirthSolver, WeldHeatSource, WeldMaterial, WeldMesh3d, WeldProcessConfig,
};
use omp::colormap::Colormap;
use omp::fmu_export::zipio::ZipWriter;
use omp::geom::cad_bridge::{
    ConvertOptions, convert_assembly_to_project, sync_assemblies_for_case,
};
use omp::geom::solidcraft_bridge::{measure_solidcraft_assembly, run_solidcraft_batch_on_assembly};
use omp::plc::{
    FaultMode, FaultSpec, IoBinding, IoDir, LoopbackModbusTcpBus, LoopbackModbusTcpServer,
    ModbusRegisterMap, PlcIoBus, PlcRuntime, PlcType, compile_st, validate_loopback_host,
};
use omp::robotics::localize::{FloorplanMap2D, LidarLocalizer, LidarLocalizerConfig, Pose2D};
use omp::sensors::link::{CameraPose, FeSurfaceOverlay, composite_fe_surface_onto_camera};
use omp::sensors::{CameraDepthFrame, CameraRgbaFrame};
use omp::usd_crate::{is_usdc_bytes, lz4_decompress_block, parse_usdc};
use omp::usd_import::{
    import_usd_physics_bytes, import_usd_physics_str, import_usdz_bytes, parse_usd_bytes,
    parse_usda,
};
use omp_cad::{
    AssemblyAsset, CableRouteSpec, CadFeatureKind, CadParam, CadPart, DimValue, ExposedCadParam,
    FeatureOp, PartInstance, PhysicsRole, Transform3D, route_cable_around_assembly,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::time::Duration;

// =========================================================================
// 1. 3D Welding Element-Birth: Zero Power, dt Scaling, Extreme Power + Chill
// =========================================================================

fn make_cantilever_weld_plate() -> (WeldMesh3d, Vec<(usize, f64)>) {
    let mesh = WeldMesh3d::structured_hex8_plate_with_bead(
        0.060, 0.030, 0.008, 6, 1, 1, 0.008, 0.003,
    );
    let mut fixed_dofs = Vec::new();
    for (nid, p) in mesh.nodes.iter().enumerate() {
        if p[0] <= 1.0e-6 {
            fixed_dofs.push((3 * nid, 0.0));
            fixed_dofs.push((3 * nid + 1, 0.0));
            fixed_dofs.push((3 * nid + 2, 0.0));
        }
    }
    (mesh, fixed_dofs)
}

fn assert_weld_result_finite(label: &str, r: &omp::am::weld_birth::WeldProcessResult) {
    assert!(
        r.temp_final_k.iter().all(|v| v.is_finite()),
        "{label}: non-finite temp_final_k"
    );
    assert!(
        r.temp_peak_k.iter().all(|v| v.is_finite()),
        "{label}: non-finite temp_peak_k"
    );
    assert!(
        r.u_final_m.iter().all(|v| v.is_finite()),
        "{label}: non-finite u_final_m"
    );
    assert!(
        r.vm_stress_elem_pa.iter().all(|v| v.is_finite()),
        "{label}: non-finite vm_stress_elem_pa"
    );
    assert!(
        r.vm_stress_node_pa.iter().all(|v| v.is_finite()),
        "{label}: non-finite vm_stress_node_pa"
    );
    assert!(
        r.pbar_elem.iter().all(|v| v.is_finite()),
        "{label}: non-finite pbar_elem"
    );
    assert!(
        r.max_distortion_m.is_finite()
            && r.max_vm_stress_pa.is_finite()
            && r.max_pbar.is_finite()
            && r.energy_balance_rel_err.is_finite(),
        "{label}: non-finite scalar summary"
    );
}

#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn perturb_weld_birth_dt_power_and_cooling_extremes() {
    let mat = WeldMaterial::structural_steel_s355();

    // 1. Zero power (0 W): exact isothermal equilibrium, zero distortion, exact energy balance.
    {
        let (mesh, fixed_dofs) = make_cantilever_weld_plate();
        let source = WeldHeatSource::straight_goldak(
            [0.010, 0.0, 0.0],
            [0.050, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.020,
            0.0,
            0.80,
            0.004,
            0.008,
            0.004,
            0.004,
        );
        let cfg = WeldProcessConfig {
            t_init_k: 293.15,
            t_ambient_k: 293.15,
            h_conv_w_m2k: 20.0,
            bottom_fixture_conv: None,
            t_end_s: 2.0,
            dt_s: 0.25,
            fixed_dofs,
            ..WeldProcessConfig::default()
        };
        let res = WeldBirthSolver::new(mesh, mat.clone(), source, cfg)
            .solve()
            .expect("zero-power weld solve failed");
        assert_weld_result_finite("weld/zero_power", &res);
        assert!(
            res.energy_balance_rel_err < 1.0e-10,
            "weld/zero_power: energy_balance_rel_err = {:.3e} >= 1e-10",
            res.energy_balance_rel_err
        );
        let max_dt = res
            .temp_final_k
            .iter()
            .map(|&t| (t - 293.15).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_dt < 1.0e-9,
            "weld/zero_power: departed isothermal equilibrium by {max_dt:.3e} K"
        );
        assert!(
            res.max_distortion_m < 1.0e-12,
            "weld/zero_power: non-zero distortion {:.3e} m",
            res.max_distortion_m
        );
        assert!(
            res.max_vm_stress_pa < 1.0e-6,
            "weld/zero_power: non-zero residual stress {:.3e} Pa",
            res.max_vm_stress_pa
        );
    }

    // 2. Time-step scaling (0.5x, 1.0x, 2.0x baseline): finite, exact discrete energy balance,
    //    and peak temperature consistent within 15% of baseline.
    let run_heated = |dt_s: f64, power_w: f64, h_conv: f64, bottom_fix: Option<(f64, f64)>| {
        let (mut mesh, fixed_dofs) = make_cantilever_weld_plate();
        let source = WeldHeatSource::straight_goldak(
            [0.010, 0.0, 0.0],
            [0.050, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.020,
            power_w,
            0.80,
            0.004,
            0.008,
            0.004,
            0.004,
        );
        let regions = mesh.elem_region.clone();
        mesh.assign_birth_times_from_path(&source, 0.008, |e, _| regions[e] == 1);
        let cfg = WeldProcessConfig {
            t_init_k: 293.15,
            t_ambient_k: 293.15,
            h_conv_w_m2k: h_conv,
            bottom_fixture_conv: bottom_fix,
            t_end_s: 3.0,
            dt_s,
            fixed_dofs,
            ..WeldProcessConfig::default()
        };
        WeldBirthSolver::new(mesh, mat.clone(), source, cfg).solve()
    };

    let base_power = 1800.0;
    let base_dt = 0.20;
    let res_base = run_heated(base_dt, base_power, 20.0, None).expect("weld baseline solve failed");
    assert_weld_result_finite("weld/dt_1.0x", &res_base);
    assert!(
        res_base.energy_balance_rel_err < 1.0e-10,
        "weld/dt_1.0x: energy_balance_rel_err = {:.3e} >= 1e-10",
        res_base.energy_balance_rel_err
    );
    let t_peak_base = res_base
        .temp_peak_k
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        t_peak_base > 400.0,
        "weld/dt_1.0x: expected substantial heating (> 400 K), got {t_peak_base:.2} K"
    );

    for (tag, dt_scale) in [("dt_0.5x", 0.5_f64), ("dt_2.0x", 2.0_f64)] {
        let res = run_heated(base_dt * dt_scale, base_power, 20.0, None)
            .unwrap_or_else(|e| panic!("weld/{tag}: solve failed: {e}"));
        let label = format!("weld/{tag}");
        assert_weld_result_finite(&label, &res);
        assert!(
            res.energy_balance_rel_err < 1.0e-10,
            "{label}: energy_balance_rel_err = {:.3e} >= 1e-10",
            res.energy_balance_rel_err
        );
        let t_peak = res
            .temp_peak_k
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            rel(t_peak, t_peak_base) < 0.15,
            "{label}: peak temperature {t_peak:.2} K differs by {:.1}% from baseline {t_peak_base:.2} K (>= 15%)",
            100.0 * rel(t_peak, t_peak_base)
        );
    }

    // 3. Extreme high power (2.0x) + high convective chill (h = 5000 W/(m^2*K)):
    //    must converge cleanly in both thermal Newton and J2 elastoplasticity without NaN/blowup.
    let res_extreme = run_heated(base_dt, 2.0 * base_power, 5000.0, Some((5000.0, 293.15)))
        .expect("weld/high_power_high_chill: solver failed");
    assert_weld_result_finite("weld/high_power_high_chill", &res_extreme);
    assert!(
        res_extreme.energy_balance_rel_err < 1.0e-10,
        "weld/high_power_high_chill: energy_balance_rel_err = {:.3e} >= 1e-10",
        res_extreme.energy_balance_rel_err
    );
    let min_t_ext = res_extreme
        .temp_final_k
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let peak_t_ext = res_extreme
        .temp_peak_k
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let final_max_ext = res_extreme
        .temp_final_k
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        min_t_ext >= 250.0,
        "weld/high_power_high_chill: unphysical undercooling {min_t_ext:.2} K"
    );
    assert!(
        final_max_ext < peak_t_ext,
        "weld/high_power_high_chill: expected post-arc cooling ({final_max_ext:.2} K vs peak {peak_t_ext:.2} K)"
    );
}

// =========================================================================
// 2. PLC Scan Rates, Overlapping Faults + E-Stop Chatter, Modbus-TCP SIL
// =========================================================================

fn make_plc_io(
    tag: &str,
    dir: IoDir,
    data_type: PlcType,
    default_val: f64,
    target_component: &str,
    target_channel: &str,
) -> IoBinding {
    IoBinding {
        tag: tag.into(),
        dir,
        data_type,
        unit: String::new(),
        default_val,
        description: String::new(),
        target_component: target_component.into(),
        target_channel: target_channel.into(),
        scale: 1.0,
        offset: 0.0,
        threshold: 0.5,
    }
}

fn build_closed_loop_plc_motor(scan_ms: f64) -> Project {
    let mut bld = B::new("PLC closed-loop motor", "");
    let gnd = bld.add("ground", "Base", 80.0, 200.0, &[]);
    let rotor = bld.add(
        "body",
        "Rotor",
        380.0,
        200.0,
        &[("mass", n(2.0)), ("pos", v3(0.0, 0.0, 0.2))],
    );
    bld.set_geom(rotor, box_asset("Rotor", [0.0; 3], [0.20, 0.08, 0.08], [0.0; 3]));
    let drv = bld.add(
        "motor_rot",
        "Drive",
        230.0,
        200.0,
        &[
            ("mode", ch("Speed")),
            ("guide", ch("Revolute")),
            ("pos", v3(0.0, 0.0, 0.2)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Const { v: 0.0 })),
        ],
    );
    bld.con(drv, "rotor", rotor, "frame");
    bld.con(drv, "stator", gnd, "frame");

    let io_bindings = vec![
        make_plc_io("speed_fb", IoDir::Ai, PlcType::Real, 0.0, "Drive", "speed"),
        make_plc_io("speed_cmd", IoDir::Ao, PlcType::Real, 0.0, "Drive", "fn"),
    ];
    let io_json = serde_json::to_string(&io_bindings).expect("serialize io_map");
    let st_prog = "\
        safety_ok := TRUE;\n\
        speed_cmd := LIMIT(0.0, 4.0 + 0.5 * (8.0 - speed_fb), 10.0);\n";

    bld.add(
        "ctl_plc",
        "MotorPLC",
        230.0,
        60.0,
        &[
            ("lang", ch("Structured Text (ST)")),
            ("program", Value::Text(st_prog.into())),
            ("io_map", Value::Text(io_json)),
            ("scan_ms", n(scan_ms)),
            ("watchdog_ms", n(100.0)),
            ("faults", Value::Text("[]".into())),
            ("safety_gate", b(true)),
            ("emit_io_channels", b(true)),
        ],
    );

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.5;
    p.study.dt = 2.0e-3;
    p.study.out_dt = 5.0e-3;
    p
}

#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn perturb_plc_scan_rates_faults_chatter_and_modbus_sil() {
    // 1. Scan rates 1 ms vs 50 ms on a closed-loop ctl_plc motor model.
    let mut scan_counts = Vec::new();
    for scan_ms in [1.0_f64, 50.0_f64] {
        let p = build_closed_loop_plc_motor(scan_ms);
        let r = run(&p, 0);
        let label = format!("plc_motor/scan_{scan_ms:.0}ms");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);

        let omega_end = last(&r, "Drive", "speed");
        assert!(
            omega_end > 2.0 && omega_end <= 10.5,
            "{label}: unexpected motor speed {omega_end:.3} rad/s"
        );
        scan_counts.push(last(&r, "MotorPLC", "scan_count"));
    }
    assert!(
        scan_counts[0] > scan_counts[1] * 5.0,
        "plc_motor: 1 ms scan rate should execute many more scans than 50 ms ({scan_counts:?})"
    );

    // 2. Simultaneous overlapping sensor/actuator faults + rapid E-stop chatter under SafetyRelay.
    {
        let st_prog = "\
            VAR\n\
                sr : SafetyRelay;\n\
            END_VAR\n\
            sr(CH1 := estop_ch1, CH2 := estop_ch2, EDM := TRUE, RESET := reset_pb, DISCREPANCY_S := 0.05);\n\
            safety_ok := sr.SAFE_OK;\n\
            raw_cmd := LIMIT(0.0, 6.0 + 0.4 * (10.0 - speed_fb), 10.0);\n\
            speed_cmd := SEL(safety_ok, 0.0, raw_cmd);\n";
        let ir = compile_st(st_prog).expect("compile safety ST");
        let bindings = vec![
            make_plc_io("estop_ch1", IoDir::Di, PlcType::Bool, 1.0, "", ""),
            make_plc_io("estop_ch2", IoDir::Di, PlcType::Bool, 1.0, "", ""),
            make_plc_io("reset_pb", IoDir::Di, PlcType::Bool, 0.0, "", ""),
            make_plc_io("speed_fb", IoDir::Ai, PlcType::Real, 0.0, "", ""),
            make_plc_io("speed_cmd", IoDir::Ao, PlcType::Real, 0.0, "", ""),
        ];
        // Overlapping sensor spikes, delay, and E-stop fault windows.
        let faults = vec![
            FaultSpec {
                tag: "speed_fb".into(),
                mode: FaultMode::ForceValue,
                t_start: 0.15,
                t_end: Some(0.55),
                value: Some(1.0e6),
                delay_scans: 0,
            },
            FaultSpec {
                tag: "speed_fb".into(),
                mode: FaultMode::DelayScans,
                t_start: 0.25,
                t_end: Some(0.65),
                value: None,
                delay_scans: 3,
            },
            FaultSpec {
                tag: "estop_ch1".into(),
                mode: FaultMode::StuckLow,
                t_start: 0.30,
                t_end: Some(0.50),
                value: None,
                delay_scans: 0,
            },
            FaultSpec {
                tag: "estop_ch2".into(),
                mode: FaultMode::Invert,
                t_start: 0.40,
                t_end: Some(0.60),
                value: None,
                delay_scans: 0,
            },
        ];
        let mut rt = PlcRuntime::new(ir, bindings, faults, 0.01, 0.05, true)
            .expect("PlcRuntime::new");

        let dt = 0.01;
        let mut tripped_seen = false;
        let mut armed_seen = false;
        for step in 0..120 {
            let t = step as f64 * dt;
            let mut ext = BTreeMap::new();
            // Arm relay on scans 1..3 via rising edge on reset_pb, then inject rapid E-stop chatter
            // across t in [0.60, 0.90] s (alternating every scan).
            let chatter_open = (0.60..=0.90).contains(&t) && (step % 2 == 0);
            ext.insert("estop_ch1".into(), if chatter_open { 0.0 } else { 1.0 });
            ext.insert("estop_ch2".into(), if chatter_open { 0.0 } else { 1.0 });
            ext.insert("reset_pb".into(), if step == 2 { 1.0 } else { 0.0 });
            ext.insert("speed_fb".into(), if step % 7 == 0 { f64::NAN } else { 5.0 });

            let tr = rt.scan(t, dt, &ext);
            let outs = rt.committed_outputs_f64();
            let u = outs["speed_cmd"];
            assert!(
                u.is_finite() && (0.0..=10.0).contains(&u),
                "plc_chatter step={step} t={t:.2}: speed_cmd = {u} outside [0, 10]"
            );
            if tr.safety_ok {
                armed_seen = true;
            } else {
                tripped_seen = true;
                assert_eq!(
                    u, 0.0,
                    "plc_chatter step={step} t={t:.2}: safety_gate failed to clamp speed_cmd to 0"
                );
            }
            // Once fault window opens estop_ch1 at t = 0.30 s, relay must drop and stay dropped
            // through chatter (no clean reset edge is issued after step 2).
            if t >= 0.30 {
                assert!(
                    !tr.safety_ok && u == 0.0,
                    "plc_chatter step={step} t={t:.2}: safety relay should remain tripped after fault/chatter"
                );
            }
        }
        assert!(armed_seen, "plc_chatter: expected SafetyRelay to arm before fault injection");
        assert!(tripped_seen, "plc_chatter: expected SafetyRelay to trip on fault/chatter");
    }

    // 3. Loopback Modbus-TCP SIL stress: 40 rapid scan cycles + injected fault + clean shutdown.
    {
        assert!(validate_loopback_host("192.168.1.50").is_err());
        assert!(validate_loopback_host("127.0.0.1").is_ok());

        let ir = compile_st(
            "motor_on := start_btn AND NOT estop;\n\
             speed_out := SEL(motor_on, 0.0, LIMIT(0.0, sp_in * 2.0, 20.0));\n",
        )
        .expect("compile SIL ST");
        let bindings = vec![
            make_plc_io("start_btn", IoDir::Di, PlcType::Bool, 0.0, "", ""),
            make_plc_io("estop", IoDir::Di, PlcType::Bool, 0.0, "", ""),
            make_plc_io("sp_in", IoDir::Ai, PlcType::Real, 0.0, "", ""),
            make_plc_io("motor_on", IoDir::Do, PlcType::Bool, 0.0, "", ""),
            make_plc_io("speed_out", IoDir::Ao, PlcType::Real, 0.0, "", ""),
        ];
        let reg_map = ModbusRegisterMap::from_bindings(&bindings);
        let rt = PlcRuntime::new(ir, bindings.clone(), vec![], 0.01, 0.05, false)
            .expect("PlcRuntime::new for SIL");
        let mut srv = LoopbackModbusTcpServer::start_loopback(0, Some(rt), reg_map)
            .expect("start loopback Modbus-TCP server");
        let port = srv.local_addr().port();

        let bus_faults = vec![FaultSpec {
            tag: "estop".into(),
            mode: FaultMode::StuckHigh,
            t_start: 0.15,
            t_end: Some(0.25),
            value: Some(1.0),
            delay_scans: 0,
        }];
        let mut client = LoopbackModbusTcpBus::new(
            "stress_sil",
            "127.0.0.1",
            port,
            1,
            bindings,
            bus_faults,
            Duration::from_secs(2),
        )
        .expect("construct LoopbackModbusTcpBus");

        for cycle in 0..40 {
            let t = (cycle + 1) as f64 * 0.01;
            let sp = 1.0 + 0.1 * (cycle as f64);
            let mut inputs = BTreeMap::new();
            inputs.insert("start_btn".into(), 1.0);
            inputs.insert("estop".into(), 0.0);
            inputs.insert("sp_in".into(), sp);

            let out = client
                .step_scan(t, 0.01, &inputs)
                .unwrap_or_else(|e| panic!("Modbus-TCP SIL cycle {cycle} failed: {e}"));
            let motor_on = out["motor_on"];
            let speed_out = out["speed_out"];
            assert!(
                motor_on.is_finite() && speed_out.is_finite(),
                "Modbus-TCP SIL cycle {cycle}: non-finite output"
            );
            if (0.15 - 1e-9..=0.25 + 1e-9).contains(&t) {
                assert_eq!(motor_on, 0.0, "SIL cycle {cycle} t={t:.2}: fault should stop motor");
                assert_eq!(speed_out, 0.0, "SIL cycle {cycle} t={t:.2}: fault should zero speed");
            } else {
                let expected_speed = (sp * 2.0).clamp(0.0, 20.0);
                assert_eq!(motor_on, 1.0, "SIL cycle {cycle} t={t:.2}: motor should be running");
                assert!(
                    (speed_out - expected_speed).abs() < 1.0e-3,
                    "SIL cycle {cycle} t={t:.2}: speed_out = {speed_out:.4} vs {expected_speed:.4}"
                );
            }
        }

        drop(client);
        srv.stop();
    }
}

// =========================================================================
// 3. SolidCraft Batch Rollback & CadLink Degenerate Parameter Sweeps
// =========================================================================

#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn perturb_solidcraft_batch_and_cad_link_degenerate_sweeps() {
    // 1. Seed a baseline SolidCraft assembly with a single 20 x 20 x 20 mm cube (V = 8e-6 m^3).
    let mut asm = AssemblyAsset::new("batch_rollback_test");
    let seed_batch = json!({
        "steps": [
            {
                "cmd": "solid.box",
                "params": {
                    "length": 20.0,
                    "width": 20.0,
                    "height": 20.0,
                    "operation": "new",
                    "body_name": "BaseCube"
                }
            }
        ],
        "assertions": [
            { "kind": "body_count", "expected": 1 },
            { "kind": "volume_m3", "expected": 8.0e-6, "rel_tol": 1.0e-3 }
        ]
    });
    let seed_rep = run_solidcraft_batch_on_assembly(&mut asm, &seed_batch)
        .expect("baseline SolidCraft batch failed");
    assert_eq!(seed_rep.assertions_passed, 2);
    let baseline_json = asm.solidcraft_json.clone().expect("solidcraft_json populated");
    let baseline_meas = measure_solidcraft_assembly(&asm).expect("baseline measure_si");
    assert_eq!(baseline_meas.body_count, 1);

    let check_untouched = |label: &str, asm: &AssemblyAsset| {
        assert_eq!(
            asm.solidcraft_json.as_ref(),
            Some(&baseline_json),
            "{label}: transactional rollback mutated solidcraft_json"
        );
        let m = measure_solidcraft_assembly(asm).expect("post-rollback measure_si");
        assert_eq!(m.body_count, 1, "{label}: body_count mutated after rollback");
        assert!(
            rel(m.total_volume_m3, baseline_meas.total_volume_m3) < 1.0e-9,
            "{label}: volume mutated after rollback ({} vs {})",
            m.total_volume_m3,
            baseline_meas.total_volume_m3
        );
    };

    // 1a. Zero extrude depth -> clean Err, assembly untouched.
    let zero_extrude = json!({
        "rollback_on_error": true,
        "steps": [
            { "cmd": "sketch.create", "params": { "plane": "XY", "name": "ZeroSk" } },
            { "cmd": "sketch.rectangle.two_point", "params": { "p0": [0.0, 0.0], "p1": [10.0, 10.0] } },
            { "cmd": "sketch.finish", "params": {} },
            { "cmd": "solid.extrude", "params": { "sketch": "ZeroSk", "distance": 0.0, "operation": "new" } }
        ]
    });
    assert!(
        run_solidcraft_batch_on_assembly(&mut asm, &zero_extrude).is_err(),
        "zero extrude depth must return Err"
    );
    check_untouched("zero_extrude", &asm);

    // 1b. Zero box dimension -> clean Err, assembly untouched.
    let zero_box = json!({
        "rollback_on_error": true,
        "steps": [
            { "cmd": "solid.box", "params": { "length": 10.0, "width": 10.0, "height": 0.0, "operation": "new" } }
        ]
    });
    assert!(
        run_solidcraft_batch_on_assembly(&mut asm, &zero_box).is_err(),
        "zero box height must return Err"
    );
    check_untouched("zero_box", &asm);

    // 1b-2. Negative box dimension in dry_run mode (signed extent or Err; must never panic or mutate).
    let neg_box_dry = json!({
        "dry_run": true,
        "rollback_on_error": true,
        "steps": [
            { "cmd": "solid.box", "params": { "length": 10.0, "width": 10.0, "height": -5.0, "operation": "new" } }
        ]
    });
    if let Ok(rep) = run_solidcraft_batch_on_assembly(&mut asm, &neg_box_dry) {
        assert!(rep.rolled_back, "dry_run batch must mark rolled_back = true");
        assert!(rep.measure.total_volume_m3.is_finite() && rep.measure.total_volume_m3 > 0.0);
    }
    check_untouched("neg_box_dry", &asm);

    // 1c. Negative extrude depth in dry_run mode (SolidCraft interprets negative distance as
    //     flipped extrusion side; verify it either returns clean Err or a valid finite solid,
    //     never panics, and dry_run leaves prior assembly untouched).
    let neg_extrude_dry = json!({
        "dry_run": true,
        "rollback_on_error": true,
        "steps": [
            { "cmd": "sketch.create", "params": { "plane": "XY", "name": "NegSk" } },
            { "cmd": "sketch.rectangle.two_point", "params": { "p0": [30.0, 0.0], "p1": [40.0, 10.0] } },
            { "cmd": "sketch.finish", "params": {} },
            { "cmd": "solid.extrude", "params": { "sketch": "NegSk", "distance": -5.0, "operation": "new" } }
        ]
    });
    if let Ok(rep) = run_solidcraft_batch_on_assembly(&mut asm, &neg_extrude_dry) {
        assert!(rep.rolled_back, "dry_run batch must mark rolled_back = true");
        assert!(rep.measure.total_volume_m3.is_finite() && rep.measure.total_volume_m3 > 0.0);
    }
    check_untouched("neg_extrude_dry", &asm);

    // 1d. Unknown template variable -> clean Err, assembly untouched.
    let unknown_var = json!({
        "rollback_on_error": true,
        "vars": { "w": 10.0 },
        "steps": [
            { "cmd": "solid.box", "params": { "length": "{{does_not_exist}}", "width": "{{w}}", "height": 10.0, "operation": "new" } }
        ]
    });
    assert!(
        run_solidcraft_batch_on_assembly(&mut asm, &unknown_var).is_err(),
        "unknown template variable must return Err"
    );
    check_untouched("unknown_var", &asm);

    // 1e. Failed SI assertion after mutating step -> clean Err + full rollback.
    let failed_assert = json!({
        "rollback_on_error": true,
        "steps": [
            {
                "cmd": "solid.box",
                "params": {
                    "length": 10.0,
                    "width": 10.0,
                    "height": 10.0,
                    "corner": [40.0, 0.0, 0.0],
                    "operation": "new",
                    "body_name": "ExtraCube"
                }
            }
        ],
        "assertions": [
            { "kind": "volume_m3", "expected": 123.0, "rel_tol": 1.0e-3 }
        ]
    });
    let err_msg = run_solidcraft_batch_on_assembly(&mut asm, &failed_assert)
        .expect_err("failed SI assertion must return Err");
    assert!(
        err_msg.contains("rolled back"),
        "expected rollback marker in error: {err_msg}"
    );
    check_untouched("failed_si_assertion", &asm);

    // 1f. Invalid `$select` topology query -> clean Err, assembly untouched.
    let bad_select = json!({
        "rollback_on_error": true,
        "steps": [
            {
                "cmd": "solid.box",
                "params": {
                    "length": 10.0,
                    "width": 10.0,
                    "height": 10.0,
                    "corner": "$select(nonexistent_topology_kind)",
                    "operation": "new"
                }
            }
        ]
    });
    assert!(
        run_solidcraft_batch_on_assembly(&mut asm, &bad_select).is_err(),
        "invalid $select query must return Err"
    );
    check_untouched("invalid_select", &asm);

    // 2. Out-of-bounds / zero-dimension CadLink parameter sweep: clean error or safe handling,
    //    never panics or writes NaN mass/inertia onto linked components.
    let mut cad_asm = AssemblyAsset::new("cad_link_sweep_asm");
    let mut part = CadPart::new("link_part", "LinkBox");
    part.material_id = Some("al_6061_t6".into());
    part.add_param(CadParam::new("L", 0.20, "m"));
    part.add_feature(
        "box",
        CadFeatureKind::PrimitiveBox {
            center: [0.0; 3],
            size: [
                DimValue::Param("L".into()),
                DimValue::Value(0.05),
                DimValue::Value(0.05),
            ],
            op: FeatureOp::Add,
        },
    );
    cad_asm.parts.push(part);
    cad_asm.instances.push(PartInstance {
        id: "link_inst".into(),
        name: "LinkBox".into(),
        part_id: "link_part".into(),
        transform: Transform3D::identity(),
        fixed: false,
        material_override: Some("al_6061_t6".into()),
        physics_role: PhysicsRole::RigidBody,
    });
    cad_asm.exposed_params.push(ExposedCadParam {
        name: "box_L".into(),
        part_id: "link_part".into(),
        param_name: "L".into(),
        value: 0.20,
        unit: "m".into(),
        min: Some(0.05),
        max: Some(0.50),
    });

    let mut proj = convert_assembly_to_project(&cad_asm, &[], &ConvertOptions::default())
        .expect("convert_assembly_to_project failed")
        .project;
    assert!(proj.cases.has_param("box_L"));
    for _ in 0..3 {
        proj.cases.add_case();
    }
    if let Some(cp) = proj.cases.params.iter_mut().find(|p| p.name == "box_L") {
        cp.values = vec![0.20, 0.0, -0.10, 5.0];
    }

    let assert_body_mass_inertia_finite = |tag: &str, p: &Project| {
        let comp = p
            .components
            .iter()
            .find(|c| c.name == "LinkBox")
            .expect("LinkBox component missing");
        match comp.params.get("mass") {
            Some(Value::Num(m)) => assert!(
                m.is_finite() && *m > 0.0,
                "{tag}: invalid LinkBox mass {m}"
            ),
            other => panic!("{tag}: unexpected LinkBox mass {other:?}"),
        }
        if let Some(Value::Vec3(inert)) = comp.params.get("inertia") {
            assert!(
                inert.iter().all(|v| v.is_finite() && *v > 0.0),
                "{tag}: non-finite or non-positive LinkBox inertia {inert:?}"
            );
        }
        if let Some(Value::Vec3(ixy)) = comp.params.get("inertia_xy") {
            assert!(
                ixy.iter().all(|v| v.is_finite()),
                "{tag}: non-finite LinkBox inertia_xy {ixy:?}"
            );
        }
    };

    // Case 0 (valid L = 0.20 m) must succeed.
    sync_assemblies_for_case(&mut proj, 0).expect("CadLink sync case 0 failed");
    assert_body_mass_inertia_finite("cad_link/valid_0.20", &proj);

    // Case 1 (zero L = 0.0) and Case 2 (negative L = -0.10) must fail cleanly without corrupting inertia.
    assert!(
        sync_assemblies_for_case(&mut proj, 1).is_err(),
        "CadLink sync with zero dimension should return Err"
    );
    assert_body_mass_inertia_finite("cad_link/zero_dim", &proj);

    assert!(
        sync_assemblies_for_case(&mut proj, 2).is_err(),
        "CadLink sync with negative dimension should return Err"
    );
    assert_body_mass_inertia_finite("cad_link/neg_dim", &proj);

    // Case 3 (out-of-bounds large L = 5.0 m > max 0.50 m): must either sync cleanly with finite
    // positive inertia or return Err, never panic or leave NaN.
    let _ = sync_assemblies_for_case(&mut proj, 3);
    assert_body_mass_inertia_finite("cad_link/oob_large", &proj);
}

// =========================================================================
// 4. Cable Auto-Routing: Cluttered Tight Corridor, Unreachable Target, Invalid Specs
// =========================================================================

fn add_box_obstacle(asm: &mut AssemblyAsset, id: &str, center: [f64; 3], size: [f64; 3]) {
    let part_id = format!("{id}_part");
    let mut part = CadPart::new(&part_id, id);
    part.add_feature(
        "box",
        CadFeatureKind::PrimitiveBox {
            center: [0.0; 3],
            size: [
                DimValue::Value(size[0]),
                DimValue::Value(size[1]),
                DimValue::Value(size[2]),
            ],
            op: FeatureOp::Add,
        },
    );
    asm.parts.push(part);
    asm.instances.push(PartInstance {
        id: id.into(),
        name: id.into(),
        part_id,
        transform: Transform3D::from_translation(center),
        fixed: true,
        material_override: None,
        physics_role: PhysicsRole::RigidBody,
    });
}

#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn perturb_cable_routing_cluttered_tight_and_unreachable() {
    // 1. Densely cluttered staggered obstacles with tight clearance & bend radius.
    let mut cluttered = AssemblyAsset::new("cluttered_cabinet");
    add_box_obstacle(&mut cluttered, "obs_a", [0.25, -0.06, 0.25], [0.14, 0.24, 0.36]);
    add_box_obstacle(&mut cluttered, "obs_b", [0.50, 0.08, 0.25], [0.14, 0.24, 0.36]);
    add_box_obstacle(&mut cluttered, "obs_c", [0.75, -0.06, 0.25], [0.14, 0.24, 0.36]);
    add_box_obstacle(&mut cluttered, "obs_top", [0.50, 0.00, 0.48], [0.68, 0.42, 0.08]);

    let tight_spec = CableRouteSpec {
        name: "tight_harness".into(),
        start_pos: [0.0, 0.0, 0.25],
        start_dir: [1.0, 0.0, 0.0],
        end_pos: [1.0, 0.0, 0.25],
        end_dir: [-1.0, 0.0, 0.0],
        diameter_m: 0.012,
        min_bend_radius_m: 0.035,
        clearance_m: 0.008,
        color_rgba: [0.9, 0.5, 0.1, 1.0],
        waypoints_hint: Vec::new(),
    };
    let res = route_cable_around_assembly(&cluttered, &tight_spec)
        .expect("feasible cluttered cable route failed");
    assert!(res.centerline.len() >= 20);
    assert!(
        res.centerline
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())),
        "cluttered route contains non-finite centerline point"
    );
    assert!(
        res.swept_verts
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite()))
            && !res.swept_tris.is_empty(),
        "cluttered route swept mesh invalid"
    );
    assert!(
        res.length_m > 1.0,
        "cluttered route must detour around obstacles (length = {:.4} m)",
        res.length_m
    );
    assert!(
        res.clearance_ok && res.min_obstacle_clearance_m + 1.0e-6 >= tight_spec.clearance_m,
        "cluttered route violated clearance: min_clr = {:.4} m < {:.4} m",
        res.min_obstacle_clearance_m,
        tight_spec.clearance_m
    );

    // 2. Completely enclosed / unreachable target: 6 thick walls sealing end_pos = [1.0, 0.0, 0.25]
    //    inside an airtight hollow box (cavity 0.18 m cube, wall thickness 0.12 m).
    let mut sealed = AssemblyAsset::new("sealed_enclosure");
    let c = [1.0, 0.0, 0.25];
    let half_cav = 0.09;
    let wall_t = 0.12;
    let span = 2.0 * (half_cav + wall_t); // 0.42 m outer face
    add_box_obstacle(&mut sealed, "wall_xn", [c[0] - half_cav - 0.5 * wall_t, c[1], c[2]], [wall_t, span, span]);
    add_box_obstacle(&mut sealed, "wall_xp", [c[0] + half_cav + 0.5 * wall_t, c[1], c[2]], [wall_t, span, span]);
    add_box_obstacle(&mut sealed, "wall_yn", [c[0], c[1] - half_cav - 0.5 * wall_t, c[2]], [span, wall_t, span]);
    add_box_obstacle(&mut sealed, "wall_yp", [c[0], c[1] + half_cav + 0.5 * wall_t, c[2]], [span, wall_t, span]);
    add_box_obstacle(&mut sealed, "wall_zn", [c[0], c[1], c[2] - half_cav - 0.5 * wall_t], [span, span, wall_t]);
    add_box_obstacle(&mut sealed, "wall_zp", [c[0], c[1], c[2] + half_cav + 0.5 * wall_t], [span, span, wall_t]);

    let unreachable_spec = CableRouteSpec {
        name: "unreachable_target".into(),
        start_pos: [0.0, 0.0, 0.25],
        start_dir: [1.0, 0.0, 0.0],
        end_pos: c,
        end_dir: [-1.0, 0.0, 0.0],
        diameter_m: 0.016,
        min_bend_radius_m: 0.040,
        clearance_m: 0.010,
        color_rgba: [0.8, 0.2, 0.2, 1.0],
        waypoints_hint: Vec::new(),
    };
    let t0 = Instant::now();
    let outcome = route_cable_around_assembly(&sealed, &unreachable_spec);
    assert!(
        t0.elapsed() < Duration::from_secs(15),
        "unreachable cable route took too long ({:?})",
        t0.elapsed()
    );
    match outcome {
        Err(_) => {} // Clean unreachable error.
        Ok(r) => {
            // If the router falls back to a chord instead of returning Err, it must never falsely
            // report clearance_ok == true and must produce finite geometry.
            assert!(
                !r.clearance_ok && r.min_obstacle_clearance_m < 0.0,
                "unreachable enclosed target falsely reported clearance_ok={} (min_clr={:.4} m)",
                r.clearance_ok,
                r.min_obstacle_clearance_m
            );
            assert!(
                r.centerline.iter().all(|p| p.iter().all(|v| v.is_finite())),
                "unreachable fallback produced non-finite centerline"
            );
        }
    }

    // 3. Invalid degenerate specs must return clean Err without panicking.
    for (tag, mut bad) in [
        ("zero_diameter", {
            let mut s = tight_spec.clone();
            s.diameter_m = 0.0;
            s
        }),
        ("neg_clearance", {
            let mut s = tight_spec.clone();
            s.clearance_m = -0.01;
            s
        }),
        ("coincident_endpoints", {
            let mut s = tight_spec.clone();
            s.end_pos = s.start_pos;
            s
        }),
        ("nan_start", {
            let mut s = tight_spec.clone();
            s.start_pos = [f64::NAN, 0.0, 0.25];
            s
        }),
    ] {
        bad.name = tag.into();
        assert!(
            route_cable_around_assembly(&cluttered, &bad).is_err(),
            "routing/{tag}: expected Err for invalid spec"
        );
    }
}

// =========================================================================
// 5. LiDAR Localization: High Noise, Sparse Beams, Large Initial Pose Offset
// =========================================================================

#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn perturb_lidar_localize_high_noise_and_large_offset() {
    let mut map = FloorplanMap2D::new();
    map.add_perimeter_room(0.0, 0.0, 12.0, 8.0);
    // Asymmetric interior obstacles break rotational/corridor symmetry.
    map.add_wall_aabb([2.5, 4.5], [4.2, 6.2]);
    map.add_wall_aabb([7.0, 1.5], [9.0, 3.0]);
    map.add_wall_aabb([6.2, 5.2], [7.2, 6.8]);

    let true_pose = Pose2D::new(4.5, 3.0, 0.35);

    // 1. High range noise (sigma = 0.08 m) + sparse beams (36 rays) + moderate offset.
    let sparse_scan = map.simulate_lidar_scan(true_pose, 36, TAU, 25.0, 0.08, 42);
    let loc_sparse = LidarLocalizer::new(LidarLocalizerConfig {
        max_iters: 35,
        correspondence_dist_m: 0.90,
        huber_delta_m: 0.12,
        ..LidarLocalizerConfig::default()
    });
    let init_sparse = Pose2D::new(true_pose.x + 0.25, true_pose.y - 0.20, true_pose.theta + 0.12);
    let rep_sparse = loc_sparse.match_scan_detailed(
        init_sparse,
        &sparse_scan.ranges,
        &sparse_scan.angles,
        &map,
    );
    assert!(
        rep_sparse.est_pose.x.is_finite()
            && rep_sparse.est_pose.y.is_finite()
            && rep_sparse.est_pose.theta.is_finite()
            && rep_sparse.residual_rms_m.is_finite()
            && rep_sparse.inlier_frac.is_finite(),
        "lidar/high_noise_sparse: non-finite localization report {rep_sparse:?}"
    );
    let pos_err_sparse = rep_sparse.est_pose.pos_dist(true_pose);
    let ang_err_sparse = rep_sparse.est_pose.heading_diff(true_pose).abs();
    assert!(
        pos_err_sparse < 0.30 && ang_err_sparse < 0.20,
        "lidar/high_noise_sparse: excessive error pos={pos_err_sparse:.3} m, ang={ang_err_sparse:.3} rad"
    );

    // 2. Large initial pose offset (+0.55 m, -0.45 m, +0.28 rad) under high noise (sigma = 0.08 m).
    let noisy_scan = map.simulate_lidar_scan(true_pose, 120, TAU, 25.0, 0.08, 1337);
    let loc_large = LidarLocalizer::new(LidarLocalizerConfig {
        max_iters: 45,
        correspondence_dist_m: 1.10,
        huber_delta_m: 0.12,
        ..LidarLocalizerConfig::default()
    });
    let init_large = Pose2D::new(true_pose.x + 0.55, true_pose.y - 0.45, true_pose.theta + 0.28);
    let init_dist = init_large.pos_dist(true_pose);
    let rep_large = loc_large.match_scan_detailed(
        init_large,
        &noisy_scan.ranges,
        &noisy_scan.angles,
        &map,
    );
    assert!(
        rep_large.est_pose.x.is_finite()
            && rep_large.est_pose.y.is_finite()
            && rep_large.est_pose.theta.is_finite()
            && rep_large.residual_rms_m.is_finite(),
        "lidar/large_offset: non-finite localization report {rep_large:?}"
    );
    let pos_err_large = rep_large.est_pose.pos_dist(true_pose);
    assert!(
        pos_err_large < init_dist && pos_err_large < 0.35,
        "lidar/large_offset: failed to reduce error ({pos_err_large:.3} m vs init {init_dist:.3} m)"
    );

    // 3. Pathological edge inputs: empty scan, NaN/Inf rays, ultra-sparse 4 rays, and far off-map pose.
    let pathological = [
        ("empty_scan", true_pose, vec![], vec![]),
        (
            "nan_inf_rays",
            true_pose,
            vec![f64::NAN, f64::INFINITY, -1.0, 2.5, 3.0, 3.5],
            vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
        ),
        (
            "ultra_sparse_4",
            init_sparse,
            sparse_scan.ranges.iter().step_by(9).copied().collect(),
            sparse_scan.angles.iter().step_by(9).copied().collect(),
        ),
        (
            "far_off_map",
            Pose2D::new(50.0, -50.0, 1.2),
            sparse_scan.ranges.clone(),
            sparse_scan.angles.clone(),
        ),
    ];
    for (tag, pred, ranges, angles) in pathological {
        let rep = loc_sparse.match_scan_detailed(pred, &ranges, &angles, &map);
        assert!(
            rep.est_pose.x.is_finite()
                && rep.est_pose.y.is_finite()
                && rep.est_pose.theta.is_finite()
                && rep.inlier_frac.is_finite(),
            "lidar/{tag}: non-finite pose/inlier_frac in {rep:?}"
        );
    }
}

// =========================================================================
// 6. OpenUSD Crate (`.usdc`), `.usdz`, and `.usda` Malformed & Edge Inputs
// =========================================================================

fn make_usdc_header(version: [u8; 3], toc_offset: u64) -> Vec<u8> {
    let mut buf = vec![0u8; 88];
    buf[0..8].copy_from_slice(b"PXR-USDC");
    buf[8] = version[0];
    buf[9] = version[1];
    buf[10] = version[2];
    buf[16..24].copy_from_slice(&toc_offset.to_le_bytes());
    buf
}

#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn perturb_usd_crate_and_import_malformed_and_edge_inputs() {
    // 1. Truncated / empty / invalid magic & header buffers -> clean Err, never panic.
    assert!(!is_usdc_bytes(&[]));
    assert!(!is_usdc_bytes(b"PXR-USD"));
    assert!(is_usdc_bytes(b"PXR-USDC"));

    let bad_usdc_cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", vec![]),
        ("short_magic", b"PXR-USD".to_vec()),
        ("truncated_header", b"PXR-USDC\x00\x08\x00\x00\x00\x00\x00\x00".to_vec()),
        ("bad_version", make_usdc_header([9, 9, 0], 88)),
        ("oob_toc_offset", make_usdc_header([0, 8, 0], u64::MAX)),
        ("huge_section_count", {
            let mut b = make_usdc_header([0, 8, 0], 88);
            b.extend_from_slice(&10_000_000_u64.to_le_bytes());
            b
        }),
        ("negative_section_bounds", {
            let mut b = make_usdc_header([0, 8, 0], 88);
            b.extend_from_slice(&1_u64.to_le_bytes());
            let mut name = [0u8; 16];
            name[..6].copy_from_slice(b"TOKENS");
            b.extend_from_slice(&name);
            b.extend_from_slice(&(-16_i64).to_le_bytes());
            b.extend_from_slice(&32_i64.to_le_bytes());
            b
        }),
        ("oversized_tokens_alloc_guard", {
            // Valid TOC pointing to a TOKENS section claiming 1 GiB uncompressed (> 512 MiB cap).
            let tok_start = 88_i64;
            let mut tok_payload = Vec::new();
            tok_payload.extend_from_slice(&1_u64.to_le_bytes()); // n_tokens
            tok_payload.extend_from_slice(&(1024_u64 * 1024 * 1024).to_le_bytes()); // uncomp = 1 GiB
            tok_payload.extend_from_slice(&4_u64.to_le_bytes()); // comp_len = 4
            tok_payload.extend_from_slice(&[0u8, 0x10, b'x', 0x00]); // dummy LZ4 bytes
            let toc_offset = (88 + tok_payload.len()) as u64;
            let mut b = make_usdc_header([0, 8, 0], toc_offset);
            b.extend_from_slice(&tok_payload);
            b.extend_from_slice(&1_u64.to_le_bytes());
            let mut name = [0u8; 16];
            name[..6].copy_from_slice(b"TOKENS");
            b.extend_from_slice(&name);
            b.extend_from_slice(&tok_start.to_le_bytes());
            b.extend_from_slice(&(tok_payload.len() as i64).to_le_bytes());
            b
        }),
    ];

    for (tag, buf) in &bad_usdc_cases {
        assert!(
            parse_usdc(buf).is_err(),
            "usdc/{tag}: parse_usdc must reject malformed buffer"
        );
        if !buf.is_empty() {
            let _ = parse_usd_bytes(buf);
            let _ = import_usd_physics_bytes(buf, None);
        }
    }

    // 2. Corrupt LZ4 blocks fed directly to lz4_decompress_block -> clean Err.
    let bad_lz4_cases: [(&str, &[u8], usize); 4] = [
        ("truncated_lit_len", &[0xF0, 0xFF], 64),
        ("zero_match_offset", &[0x10, b'A', 0x00, 0x00], 64),
        ("oob_match_offset", &[0x10, b'A', 0x05, 0x00], 64),
        ("exceeds_max_out", &[0x80, b'a', b'b', b'c', b'd', b'e', b'f', b'g', b'h'], 2),
    ];
    for (tag, src, max_out) in bad_lz4_cases {
        let mut out = Vec::new();
        assert!(
            lz4_decompress_block(src, &mut out, max_out).is_err(),
            "lz4/{tag}: expected Err for corrupt block"
        );
    }

    // 3. Invalid .usdz archives (empty, truncated ZIP header, ZIP without any USD root layer).
    assert!(import_usdz_bytes(&[]).is_err());
    assert!(import_usdz_bytes(b"PK\x03\x04truncated_zip_payload").is_err());
    assert!(import_usd_physics_bytes(b"PK\x03\x04truncated_zip_payload", None).is_err());

    let mut zw = ZipWriter::new();
    zw.add("readme.txt", b"no usd layer here", 0o644)
        .expect("zip add");
    let non_usd_zip = zw.finish().expect("zip finish");
    assert!(
        import_usdz_bytes(&non_usd_zip).is_err(),
        "usdz without .usda/.usdc root must return Err"
    );

    // 4. Empty, malformed, deeply nested, and cyclic .usda stages.
    let _ = parse_usda("");
    let minimal = parse_usda("#usda 1.0\n").expect("empty #usda 1.0 stage should parse");
    assert!(minimal.prims.is_empty());

    assert!(
        parse_usda("#usda 1.0\ndef Xform \"Root\" { def Xform \"Broken\" {").is_err(),
        "unclosed .usda braces must return Err"
    );

    // Deeply nested valid .usda hierarchy (48 levels deep).
    let depth = 48usize;
    let mut deep = String::from("#usda 1.0\n(\n    upAxis = \"Z\"\n)\n");
    for d in 0..depth {
        deep.push_str(&format!("def Xform \"Level{d}\" {{\n"));
    }
    for _ in 0..depth {
        deep.push_str("}\n");
    }
    let stage = parse_usda(&deep).expect("48-level nested .usda should parse cleanly");
    let mut cur = stage.prims.first();
    let mut counted = 0usize;
    while let Some(p) = cur {
        counted += 1;
        cur = p.children.first();
    }
    assert_eq!(counted, depth, "nested .usda prim depth mismatch");
    assert!(
        import_usd_physics_str(&deep).is_ok(),
        "importing 48-level empty Xform hierarchy should succeed cleanly"
    );

    // Self-referential / cyclic prim reference must terminate cleanly without infinite recursion.
    let cyclic = "#usda 1.0\n\
        def Xform \"Root\" (\n\
            references = </Root>\n\
        )\n\
        {\n\
        }\n";
    let _ = import_usd_physics_str(cyclic);
}

// =========================================================================
// 7. FE/Thermal Software Camera Rasterizer: Degenerate Ranges & Geometry
// =========================================================================

fn assert_overlay_stats_finite(
    label: &str,
    stats: &omp::sensors::link::CameraOverlayStats,
    depth: &CameraDepthFrame,
) {
    assert!(
        stats.mean_r.is_finite()
            && stats.mean_g.is_finite()
            && stats.mean_b.is_finite()
            && stats.min_luma.is_finite()
            && stats.max_luma.is_finite()
            && stats.mean_depth.is_finite()
            && stats.nearest_depth.is_finite()
            && stats.farthest_depth.is_finite()
            && stats.valid_fraction.is_finite(),
        "{label}: non-finite CameraOverlayStats {stats:?}"
    );
    assert!(
        depth.depth.iter().all(|d| d.is_finite()),
        "{label}: non-finite depth buffer pixel"
    );
}

#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn perturb_thermal_camera_degenerate_ranges_and_geometry() {
    let (w, h) = (32u32, 24u32);
    let n_px = (w * h) as usize;
    let mk_frames = || {
        (
            CameraRgbaFrame {
                t: 0.0,
                width: w,
                height: h,
                rgba: vec![0u8; n_px * 4],
            },
            CameraDepthFrame {
                t: 0.0,
                width: w,
                height: h,
                depth: vec![100.0f32; n_px],
            },
        )
    };

    let pose_origin = CameraPose {
        pos: [0.0, 0.0, 0.0],
        quat: [1.0, 0.0, 0.0, 0.0], // +X forward, +Y left, +Z up
    };
    let quad_verts = [
        [1.0f32, -0.4, -0.3],
        [1.0, 0.4, -0.3],
        [1.0, 0.4, 0.3],
        [1.0, -0.4, 0.3],
    ];
    let quad_tris = [[0u32, 1, 2], [0, 2, 3]];
    let quad_temps = [300.0f32, 500.0, 800.0, 1200.0];

    // 1. Equal temperature bounds (t_min_k == t_max_k) and inverted bounds (t_min_k > t_max_k).
    for (tag, t_min, t_max) in [("equal_range", 500.0, 500.0), ("inverted_range", 1200.0, 300.0)] {
        let (mut rgba, mut depth) = mk_frames();
        let surf = FeSurfaceOverlay {
            verts: &quad_verts,
            tris: &quad_tris,
            temps_k: Some(&quad_temps),
            vertex_colors: None,
            base_color: [200, 100, 50],
            t_min_k: t_min,
            t_max_k: t_max,
            colormap: Colormap::Turbo,
        };
        let stats = composite_fe_surface_onto_camera(
            Some(&mut rgba),
            Some(&mut depth),
            pose_origin,
            FRAC_PI_2,
            100.0,
            &[surf],
        );
        assert_overlay_stats_finite(tag, &stats, &depth);
        assert!(
            stats.fe_pixels_drawn > 0,
            "{tag}: expected visible quad to draw pixels"
        );
    }

    // 2. Degenerate zero-area triangles (collinear, collapsed, and out-of-bounds vertex index).
    {
        let (mut rgba, mut depth) = mk_frames();
        let deg_verts = [
            [1.0f32, 0.0, 0.0],
            [1.0, 0.5, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ];
        let deg_tris = [[0u32, 1, 2], [0, 3, 0], [0, 1, 99]];
        let deg_temps = [400.0f32; 4];
        let surf = FeSurfaceOverlay {
            verts: &deg_verts,
            tris: &deg_tris,
            temps_k: Some(&deg_temps),
            vertex_colors: None,
            base_color: [255, 255, 255],
            t_min_k: 300.0,
            t_max_k: 900.0,
            colormap: Colormap::Viridis,
        };
        let stats = composite_fe_surface_onto_camera(
            Some(&mut rgba),
            Some(&mut depth),
            pose_origin,
            FRAC_PI_2,
            100.0,
            &[surf],
        );
        assert_overlay_stats_finite("degenerate_tris", &stats, &depth);
        assert_eq!(
            stats.fe_pixels_drawn, 0,
            "degenerate zero-area / OOB triangles should draw 0 pixels"
        );
    }

    // 3. Camera directly ON the mesh plane and INSIDE a closed unit cube, plus NaN/Inf temperatures.
    let cube_verts = [
        [-0.5f32, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ];
    let cube_tris = [
        [0u32, 1, 2], [0, 2, 3], // -Z
        [4, 6, 5], [4, 7, 6], // +Z
        [0, 4, 5], [0, 5, 1], // -Y
        [2, 6, 7], [2, 7, 3], // +Y
        [0, 3, 7], [0, 7, 4], // -X
        [1, 5, 6], [1, 6, 2], // +X
    ];
    let cube_temps = [300.0f32, 450.0, 600.0, 750.0, 900.0, 1050.0, f32::NAN, f32::INFINITY];

    for (tag, pos) in [
        ("camera_on_plane", [0.5, 0.0, 0.0]),
        ("camera_on_vertex", [0.5, 0.5, 0.5]),
        ("camera_inside_cube", [0.0, 0.0, 0.0]),
    ] {
        let (mut rgba, mut depth) = mk_frames();
        let surf = FeSurfaceOverlay {
            verts: &cube_verts,
            tris: &cube_tris,
            temps_k: Some(&cube_temps),
            vertex_colors: None,
            base_color: [128, 128, 128],
            t_min_k: 300.0,
            t_max_k: 1100.0,
            colormap: Colormap::Plasma,
        };
        let stats = composite_fe_surface_onto_camera(
            Some(&mut rgba),
            Some(&mut depth),
            CameraPose { pos, quat: [1.0, 0.0, 0.0, 0.0] },
            FRAC_PI_2,
            100.0,
            &[surf],
        );
        assert_overlay_stats_finite(tag, &stats, &depth);
    }

    // 4. Degenerate FOV bounds (0.0 and PI) must return cleanly without panicking.
    for (tag, fov) in [("zero_fov", 0.0_f64), ("pi_fov", PI)] {
        let (mut rgba, mut depth) = mk_frames();
        let surf = FeSurfaceOverlay {
            verts: &quad_verts,
            tris: &quad_tris,
            temps_k: Some(&quad_temps),
            vertex_colors: None,
            base_color: [200, 100, 50],
            t_min_k: 300.0,
            t_max_k: 1200.0,
            colormap: Colormap::Default,
        };
        let stats = composite_fe_surface_onto_camera(
            Some(&mut rgba),
            Some(&mut depth),
            pose_origin,
            fov,
            100.0,
            &[surf],
        );
        assert_overlay_stats_finite(tag, &stats, &depth);
        assert_eq!(stats.fe_pixels_drawn, 0);
    }
}

// =========================================================================
// 8. Manufacturing Demos (`mfg_*`): dt & Physical Parameter Scaling (+/-25%)
// =========================================================================

#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn perturb_mfg_demos_dt_and_param_scaling() {
    // 1. Flagship virtual robotic welding cell (PLC + VBD tarp + Goldak FEA + vision + LiDAR):
    //    scale dt by 1.5x and mid-seam Goldak power case param by +25%.
    {
        let mut p = demo_id("mfg_virtual_welding_cell_flagship");
        p.study.dt *= 1.5;
        p.study.out_dt = p.study.out_dt.max(p.study.dt);
        if let Some(cp) = p.cases.params.iter_mut().find(|cp| cp.name == "p_mid")
            && let Some(v0) = cp.values.first_mut()
        {
            *v0 *= 1.25;
        }
        let r = run(&p, 0);
        let label = "mfg_virtual_welding_cell_flagship/dt1.5x_p+25%";
        assert!(r.time.len() >= 2, "{label}: too few samples");
        assert_all_finite(label, &r);
        assert_audit_not_fail(label, &p, &r);
    }

    // 2. PLC SFC cobot CNC tending cell:
    //    scale dt by 1.5x and CobotArm mass by +25% (12 kg -> 15 kg).
    {
        let mut p = demo_id("mfg_plc_cobot_cnc_tending_cell");
        p.study.dt *= 1.5;
        p.study.out_dt = p.study.out_dt.max(p.study.dt);
        set_comp_attr(&mut p, "CobotArm", "mass", n(15.0));
        let r = run(&p, 0);
        let label = "mfg_plc_cobot_cnc_tending_cell/dt1.5x_mass+25%";
        assert!(r.time.len() >= 2, "{label}: too few samples");
        assert_all_finite(label, &r);
        assert_audit_not_fail(label, &p, &r);
    }

    // 3. CNC VMC spindle regenerative chatter, ballscrew servo & thermal growth:
    //    refine dt by 0.5x and scale BearingLoss power +25% (180 W -> 225 W) & SpindleTip mass -25% (2.0 -> 1.5 kg).
    {
        let mut p = demo_id("mfg_cnc_vmc_spindle_chatter_thermal");
        p.study.dt *= 0.5;
        set_comp_attr(&mut p, "SpindleTip", "mass", n(1.5));
        set_comp_attr(&mut p, "BearingLoss", "P", f(FnSpec::Const { v: 225.0 }));
        let r = run(&p, 0);
        let label = "mfg_cnc_vmc_spindle_chatter_thermal/dt0.5x_m-25%_P+25%";
        assert!(r.time.len() >= 2, "{label}: too few samples");
        assert_all_finite(label, &r);
        assert_audit_not_fail(label, &p, &r);
    }

    // 4. WAAM robotic multi-pass deposition (3D element-birth J2 welding):
    //    scale dt by 1.5x (0.50 -> 0.75 s) and convective film h_conv by +25% (25 -> 31.25 W/(m^2*K)).
    {
        let mut p = demo_id("mfg_waam_robot_cell_deposition");
        p.study.dt *= 1.5;
        p.study.out_dt = p.study.out_dt.max(p.study.dt);
        set_comp_attr(&mut p, "WaamDeposition", "dt", n(0.75));
        set_comp_attr(&mut p, "WaamDeposition", "h_conv", n(31.25));
        let r = run(&p, 0);
        let label = "mfg_waam_robot_cell_deposition/dt1.5x_h+25%";
        assert!(r.time.len() >= 2, "{label}: too few samples");
        assert_all_finite(label, &r);
        assert_audit_not_fail(label, &p, &r);
    }

    // 5. Robotic welding workcell reach, tipping margin & cycle-time optimization:
    //    refine dt by 0.5x and scale WeldPayload case param m_pay by +25% (18 -> 22.5 kg).
    {
        let mut p = demo_id("mfg_workcell_reach_tipping_opt");
        p.study.dt *= 0.5;
        if let Some(cp) = p.cases.params.iter_mut().find(|cp| cp.name == "m_pay")
            && let Some(v0) = cp.values.first_mut()
        {
            *v0 *= 1.25;
        }
        let r = run(&p, 0);
        let label = "mfg_workcell_reach_tipping_opt/dt0.5x_mpay+25%";
        assert!(r.time.len() >= 2, "{label}: too few samples");
        assert_all_finite(label, &r);
        assert_audit_not_fail(label, &p, &r);
    }
}
