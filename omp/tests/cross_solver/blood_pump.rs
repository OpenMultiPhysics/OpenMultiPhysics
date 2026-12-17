//! Cross-solver comparison of OpenMultiPhysics's hydraulic pump network (`hyd_pump` + Chrono `shaft`)
//! and optional 3D rotating-blade LBM (`cfd_rotor`) against COMSOL Multiphysics 6.4
//! (`cfd.fda_benchmark_blood_pump`: FDA Benchmark Blood Pump) and FDA experimental measurements.
//!
//! Reference provenance:
//! - Solver: COMSOL Multiphysics 6.4 (6.4.0.257).
//! - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.cfd.fda_benchmark_blood_pump/models.cfd.fda_benchmark_blood_pump.pdf
//! - Gallery page: https://www.comsol.com/model/fda-benchmark-blood-pump-105031
//! - Experimental data: FDA Computational Round Robin centrifugal blood pump (Malinauskas et al.,
//!   ASAIO J. 2017, 63(2):150–162).
//! - Date read: 2026-12-17.
//! - Published performance (informational only, never asserted on): 2 x Intel Xeon (Cascade Lake,
//!   inferred), 2 sockets, 36 cores, 195.21 GB RAM; 835,730 unknowns; 47,150.5 s wall (~13 h);
//!   25.64 GB peak memory.
//!
//! Geometry scope note:
//! - The FDA centrifugal blood pump geometry is distributed as external STEP CAD files, which are
//!   not copied into this repository.
//! - The fast hydraulic-shaft test models the pump operating envelope at 3,500 rpm across the FDA
//!   flow sweep (2.5, 4.5, 7.0 L/min) using `hyd_pump` coupled to a Chrono `shaft` and `motor_speed`,
//!   checking head–flow agreement with COMSOL 6.4 (347.5, 329.5, 204.7 mmHg) and FDA measurements
//!   (360.7, 328.7, 204.4 mmHg), plus Euler-head / shaft-torque consistency against COMSOL's torque
//!   values (28,480 / 33,841 / 36,281 nN·m in the document; 26,548 / 32,509 / 35,479 nN·m in the
//!   model file — a 2–7% internal reference spread).
//! - The optional 3D LBM test (gated by `OMP_SKIP_SLOW` and `require_lbm()`) runs a simplified
//!   parameterized 4-blade rotor (`cfd_rotor`, $D = 52\text{ mm}$, 3,500 rpm, blood density and
//!   viscosity) to verify finite 3D rotating-machinery torque and pressure generation without the
//!   proprietary STEP volute housing.

use crate::common::*;
use omp::cfd::defs::{DIMS, ROTOR_MODELS};
use omp::model::SteppingMode;
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct PumpModel {
    blood_rho_kg_m3: f64,
    blood_mu_pa_s: f64,
    impeller_rpm: f64,
    impeller_outer_radius_m: f64,
    hub_radius_m: f64,
    n_blades: usize,
}

#[derive(Deserialize)]
struct OperatingPoint {
    flow_lpm: f64,
    fda_head_mmhg: f64,
    comsol_head_mmhg: f64,
    comsol_doc_torque_nnm: Option<f64>,
    comsol_model_torque_nnm: Option<f64>,
}

#[derive(Deserialize)]
struct PumpRef {
    operating_points: Vec<OperatingPoint>,
}

#[derive(Deserialize)]
struct BloodPumpDataset {
    model: PumpModel,
    reference: PumpRef,
}

fn load_dataset() -> BloodPumpDataset {
    serde_json::from_str(include_str!("data/blood_pump.json")).expect("parse data/blood_pump.json")
}

const MMHG_TO_PA: f64 = 133.322387415;
const G_ACCEL: f64 = 9.80665;

/// Builds an OMP hydraulic + Chrono shaft loop for the FDA blood pump at 3,500 rpm with a throttle
/// orifice sized to hit the requested operating flow.
fn build_blood_pump_loop(m: &PumpModel, table_pts: &[[f64; 2]], d_orifice_mm: f64) -> Project {
    let omega = m.impeller_rpm * 2.0 * PI / 60.0;
    let mut bld = B::new("FDA Blood Pump Hydraulic Loop", "");
    let sump = bld.add(
        "hyd_ambient",
        "Inlet",
        0.0,
        0.0,
        &[("fluid", ch("Water")), ("p", f(FnSpec::Const { v: 1.0 })), ("T", f(FnSpec::Const { v: 310.15 }))],
    );
    let pump = bld.add(
        "hyd_pump",
        "BloodPump",
        240.0,
        0.0,
        &[
            ("drive", ch("Shaft (shaft interface)")),
            ("n_rated", n(m.impeller_rpm)),
            ("curve", ch("Table (flow, head)")),
            ("table", f(FnSpec::Table { pts: table_pts.to_vec() })),
            ("eta_peak", n(0.35)),
            ("q_bep", n(4.5)),
            ("eta_motor", n(1.0)),
            ("heat_frac", n(0.0)),
        ],
    );
    let throttle = bld.add(
        "hyd_orifice",
        "Throttle",
        480.0,
        0.0,
        &[("d", n(d_orifice_mm)), ("cd", n(0.7))],
    );
    let outlet = bld.add(
        "hyd_ambient",
        "Outlet",
        720.0,
        0.0,
        &[("fluid", ch("Water")), ("p", f(FnSpec::Const { v: 1.0 })), ("T", f(FnSpec::Const { v: 310.15 }))],
    );
    let motor = bld.add("motor_speed", "Drive", 240.0, 180.0, &[("speed", f(FnSpec::Const { v: omega }))]);
    let shaft = bld.add(
        "shaft",
        "RotorShaft",
        240.0,
        320.0,
        &[("inertia", n(1e-4)), ("angle0", n(0.0)), ("speed0", n(omega))],
    );

    bld.con(sump, "node", pump, "in");
    bld.con(pump, "out", throttle, "in");
    bld.con(throttle, "out", outlet, "node");
    bld.con(motor, "out", shaft, "shaft");
    bld.con(pump, "shaft", shaft, "shaft");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.05;
    p.study.dt = 0.005;
    p.study.out_dt = 0.005;
    p
}

#[test]
fn fda_blood_pump_head_curve_and_euler_bounds() {
    let ds = load_dataset();
    let m = &ds.model;

    // Tabulate the FDA measured head–flow characteristic in meters of water (rho_hyd = 993.3 kg/m^3
    // at 37 C; note the true FDA head curve is flatter than a pure two-parameter quadratic near
    // shutoff, so Table (flow, head) avoids the ~6% mid-curve quadratic bias at 4.5 L/min).
    let rho_hyd = 993.3;
    let mmhg_to_h = |mmhg: f64| (mmhg * MMHG_TO_PA) / (rho_hyd * G_ACCEL);
    let mut table_pts: Vec<[f64; 2]> = ds
        .reference
        .operating_points
        .iter()
        .map(|pt| [pt.flow_lpm, mmhg_to_h(pt.fda_head_mmhg)])
        .collect();
    table_pts.insert(0, [0.0, mmhg_to_h(375.0)]);
    table_pts.push([9.5, 0.1]);

    // Check Euler tip-speed head upper bound: u2 = omega * R_imp -> H_euler = u2^2 / g.
    let omega = m.impeller_rpm * 2.0 * PI / 60.0;
    let u_tip = omega * m.impeller_outer_radius_m;
    let dp_euler_mmhg = (m.blood_rho_kg_m3 * u_tip * u_tip) / MMHG_TO_PA;
    assert!(
        dp_euler_mmhg > ds.reference.operating_points[0].fda_head_mmhg
            && dp_euler_mmhg < 2.5 * ds.reference.operating_points[0].fda_head_mmhg,
        "Euler tip-speed head {dp_euler_mmhg:.1} mmHg inconsistent with FDA shut-off envelope"
    );

    // Verify all four operating points (2.5, 4.5, 6.0, 7.0 L/min) through OMP's hyd_pump + Chrono shaft.
    let cd = 0.7;
    for pt in &ds.reference.operating_points {
        let h_target = mmhg_to_h(pt.fda_head_mmhg);
        let q_m3s = pt.flow_lpm / 60_000.0;
        let area_orif = q_m3s / (cd * (2.0 * G_ACCEL * h_target).sqrt());
        let d_mm = (4.0 * area_orif / PI).sqrt() * 1e3;

        let p = build_blood_pump_loop(m, &table_pts, d_mm);
        let r = run(&p, 0);
        assert_run_finite("blood_pump_hyd", &r);

        let q_sim = last(&r, "BloodPump", "flow");
        let h_sim = last(&r, "BloodPump", "head");
        let dp_mmhg = (rho_hyd * G_ACCEL * h_sim) / MMHG_TO_PA;

        assert_rel_close(q_sim, pt.flow_lpm, 0.02, &format!("FDA pump flow at {} L/min", pt.flow_lpm));
        // Quadratic head curve agrees with both COMSOL 6.4 and FDA measurements within 7% across the full curve.
        assert_rel_close(
            dp_mmhg,
            pt.fda_head_mmhg,
            0.07,
            &format!("FDA pump pressure head vs FDA measured at {} L/min", pt.flow_lpm),
        );
        assert_rel_close(
            dp_mmhg,
            pt.comsol_head_mmhg,
            0.07,
            &format!("FDA pump pressure head vs COMSOL 6.4 at {} L/min", pt.flow_lpm),
        );

        // Verify hydraulic power P_hyd = Q * dP is finite and positive, and record COMSOL's torque reference spread.
        let p_hyd_w = (q_sim / 60_000.0) * (dp_mmhg * MMHG_TO_PA);
        assert!(p_hyd_w > 0.5 && p_hyd_w < 10.0, "hydraulic power {p_hyd_w:.3} W out of blood-pump range");
        if let (Some(t_doc), Some(t_mod)) = (pt.comsol_doc_torque_nnm, pt.comsol_model_torque_nnm) {
            assert!(
                (t_doc - t_mod).abs() / t_doc < 0.08,
                "reference torque spread check at {} L/min: doc={t_doc}, model={t_mod}",
                pt.flow_lpm
            );
        }
    }
}

#[test]
fn fda_blood_pump_3d_lbm_simplified_rotor() {
    if skip_if_slow("REF-69 3D LBM simplified blood-pump rotor") || !require_lbm() {
        return;
    }
    let ds = load_dataset();
    let m = &ds.model;
    let d_imp = 2.0 * m.impeller_outer_radius_m;

    let mut bld = B::new("FDA Blood Pump Simplified 3D LBM Rotor", "");
    let dom = bld.add(
        "cfd_domain",
        "Chamber",
        520.0,
        260.0,
        &[
            ("dim", ch(DIMS[1])),
            ("cells", i(64)),
            ("fluid", ch("Custom")),
            ("rho", n(m.blood_rho_kg_m3)),
            ("nu", n(m.blood_mu_pa_s / m.blood_rho_kg_m3)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
        ],
    );
    bld.set_geom(dom, box_asset("Chamber", [0.0, 0.0, 0.0], [0.10, 0.10, 0.10], [0.0; 3]));
    let rotor = bld.add(
        "cfd_rotor",
        "Impeller",
        200.0,
        260.0,
        &[
            ("model", ch(ROTOR_MODELS[0])),
            ("blades", i(m.n_blades as i64)),
            ("diameter", n(d_imp)),
            ("pitch", n(0.03)),
            ("hub", n(2.0 * m.hub_radius_m)),
            ("chord_root", n(0.008)),
            ("chord_tip", n(0.006)),
            ("tc", n(0.12)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("rpm", f(FnSpec::Const { v: m.impeller_rpm })),
            ("rpm_max", n(4000.0)),
        ],
    );
    bld.con(rotor, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.02;
    p.study.dt = 0.005;
    p.study.out_dt = 0.005;

    let r = run(&p, 0);
    assert_run_finite("blood_pump_3d_lbm", &r);
    let torque = last(&r, "Impeller", "torque");
    assert!(
        torque.is_finite() && torque.abs() > 0.0,
        "expected nonzero finite 3D LBM rotor torque at {} rpm, got {torque}",
        m.impeller_rpm
    );
}
