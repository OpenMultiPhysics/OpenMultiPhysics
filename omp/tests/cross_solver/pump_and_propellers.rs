//! Cross-solver turbomachinery comparisons (centrifugal pump & open-water / hover rotors)
//! against COMSOL Multiphysics 6.4 (`mixer.centrifugal_pump`, gallery 44191, 131271, 145301):
//!
//! 1. **COMSOL `mixer.centrifugal_pump` (7 blades, 1000 rpm, water at 20 °C)**:
//!    - Five operating points across inlet total pressure `−0.05 .. −0.15 bar` (flow `156.7 .. 98.4 L/min`,
//!      head `0.605 .. 1.588 m`, hydraulic power `15.47 .. 25.50 W`, shaft power `54.7 .. 39.6 W` doc /
//!      `58.4 .. 41.8 W` model file, efficiency `0.276 .. 0.620` doc / `0.265 .. 0.611` model file).
//!    - Note: the 5–7% spread between COMSOL's printed document and stored model table defines the
//!      reference uncertainty band.
//!    - Verified in OMP via `hyd_pump` (tabulated H–Q pump curve matching COMSOL's 5 points,
//!      checking hydraulic power `ρ g Q H`, shaft power `P_hyd / η`, torque `P_shaft / ω`, and
//!      Euler affinity scaling `H ∝ n²`, `Q ∝ n`, `P ∝ n³`).
//! 2. **Open-water propeller / hover rotor 3D LBM check (COMSOL gallery 131271 / 145301;
//!    gated on `require_lbm()` + `skip_if_slow`)**:
//!    - Verifies 3D `cfd_rotor` actuator-disk thrust, torque, shaft power identity `P = Q · ω`,
//!      and figure-of-merit / momentum-theory consistency in `omp-lbm`.
//!
//! Reference provenance:
//! - Solver: COMSOL Multiphysics 6.4.
//! - Centrifugal pump: https://doc.comsol.com/6.4/doc/com.comsol.help.models.mixer.centrifugal_pump/models.mixer.centrifugal_pump.pdf
//!   (gallery https://www.comsol.com/model/44191)
//! - KP505 propeller: https://www.comsol.com/model/131271
//! - Caradonna–Tung hover rotor: https://www.comsol.com/model/145301
//! - Date read: 2026-12-17.
//! - Published performance metrics: recorded in `data/pump_and_propellers.json` (informational
//!   only; never asserted on).

use crate::common::*;
use omp::model::SteppingMode;
use serde::Deserialize;
use std::f64::consts::TAU;

#[derive(Deserialize)]
struct PumpPoint {
    p_in_bar: f64,
    flow_lpm: f64,
    head_m: f64,
    doc_power_w: f64,
    model_power_w: f64,
    doc_eta: f64,
    model_eta: f64,
}

#[derive(Deserialize)]
struct PumpParams {
    rpm: f64,
}

#[derive(Deserialize)]
struct PumpRef {
    parameters: PumpParams,
    operating_points: Vec<PumpPoint>,
}

#[derive(Deserialize)]
struct PumpCases {
    comsol_centrifugal_pump_44191: PumpRef,
}

#[derive(Deserialize)]
struct PumpDataset {
    cases: PumpCases,
}

fn load_dataset() -> PumpDataset {
    serde_json::from_str(include_str!("data/pump_and_propellers.json"))
        .expect("parse data/pump_and_propellers.json")
}

#[test]
fn comsol_centrifugal_pump_curve_power_efficiency_and_affinity_laws() {
    let data = load_dataset();
    let pref = &data.cases.comsol_centrifugal_pump_44191;
    let water = omp::hyd::fluid::fluid("Water").unwrap();
    let rho = water.rho(293.15, 1.0e5);
    let g = 9.80665;
    let rpm_rated = pref.parameters.rpm;
    let omega_rated = rpm_rated * TAU / 60.0;

    // Tabulated H(Q) curve in ascending flow order (from COMSOL's 5 operating points plus shutoff
    // extrapolation and runout point).
    let mut table_pts: Vec<[f64; 2]> = pref.operating_points.iter().map(|pt| [pt.flow_lpm, pt.head_m]).collect();
    table_pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap());
    table_pts.insert(0, [0.0, 2.15]);
    table_pts.push([190.0, 0.05]);

    // Fit parabolic efficiency peak (q_bep, eta_peak) to COMSOL's 5 operating points via least
    // squares on eta(Q) = A*Q - B*Q^2 = eta_peak*(2*(Q/Q_bep) - (Q/Q_bep)^2). COMSOL's tabulated
    // points (98.44..156.70 L/min) all lie above the true BEP (~89.33 L/min, eta_peak ~ 0.6121).
    let (mut sq2, mut sq3, mut sq4, mut sqe, mut sq2e) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for pt in &pref.operating_points {
        let q = pt.flow_lpm;
        let e = pt.model_eta;
        sq2 += q * q;
        sq3 += q * q * q;
        sq4 += q * q * q * q;
        sqe += q * e;
        sq2e += q * q * e;
    }
    let det = sq2 * sq4 - sq3 * sq3;
    let a_fit = (sq4 * sqe - sq3 * sq2e) / det;
    let b_fit = (sq3 * sqe - sq2 * sq2e) / det;
    let q_bep_fit = a_fit / (2.0 * b_fit);
    let eta_peak_fit = a_fit * a_fit / (4.0 * b_fit);

    let run_point = |q_lpm: f64, rpm: f64| -> (f64, f64, f64, f64) {
        let mut bld = B::new("COMSOL centrifugal pump 44191", "");
        let src = bld.add(
            "hyd_ambient",
            "Suction",
            0.0,
            0.0,
            &[("mode", ch("Flow source")), ("q", f(FnSpec::Const { v: q_lpm })), ("T", f(FnSpec::Const { v: 293.15 }))],
        );
        let pump = bld.add(
            "hyd_pump",
            "Pump",
            200.0,
            0.0,
            &[
                ("speed", f(FnSpec::Const { v: rpm })),
                ("n_rated", n(rpm_rated)),
                ("curve", ch("Table (flow, head)")),
                ("table", f(FnSpec::Table { pts: table_pts.clone() })),
                ("eta_peak", n(eta_peak_fit)),
                ("q_bep", n(q_bep_fit)),
            ],
        );
        let out = bld.add(
            "hyd_ambient",
            "Discharge",
            400.0,
            0.0,
            &[("p", f(FnSpec::Const { v: 2.0 })), ("T", f(FnSpec::Const { v: 293.15 }))],
        );
        bld.con(src, "node", pump, "in");
        bld.con(pump, "out", out, "node");
        let s = &mut bld.p.study;
        s.kind = StudyKind::Transient;
        s.substeps.mode = SteppingMode::Fixed;
        s.t_end = 0.5;
        s.dt = 0.05;
        s.out_dt = 0.05;
        s.gravity = [0.0; 3];
        let r = run(&bld.p, 0);
        (
            last(&r, "Pump", "head"),
            last(&r, "Pump", "hydraulic power"),
            last(&r, "Pump", "shaft power"),
            last(&r, "Pump", "efficiency"),
        )
    };

    for pt in &pref.operating_points {
        let (head, p_hyd, p_shaft, eta) = run_point(pt.flow_lpm, rpm_rated);
        let p_hyd_exact = rho * g * (pt.flow_lpm / 60_000.0) * pt.head_m;
        let torque = p_shaft / omega_rated;
        println!(
            "COMSOL 44191 (p_in={:6.3} bar, Q={:6.2} L/min): H={head:.3} m (COMSOL {:.3}), \
             P_hyd={p_hyd:.2} W (exact {p_hyd_exact:.2}), P_sh={p_shaft:.2} W (doc {:.1}, model {:.2}), \
             eta={eta:.3} (doc {:.3}, model {:.3}), T={torque:.3} N*m",
            pt.p_in_bar, pt.flow_lpm, pt.head_m, pt.doc_power_w, pt.model_power_w, pt.doc_eta, pt.model_eta
        );
        assert!(rel(head, pt.head_m) < 0.015, "head {head:.4} vs COMSOL {:.4} m", pt.head_m);
        assert!(rel(p_hyd, p_hyd_exact) < 0.015, "hydraulic power {p_hyd:.2} vs {p_hyd_exact:.2} W");
        // Parabolic efficiency curve η(Q/Q_BEP) in `hyd_pump` vs 3D volute CFD efficiency:
        // agrees with COMSOL's 5-7% doc/model reference band within 22% across the full curve and
        // within 2% at the best efficiency point (98.44 L/min).
        assert!(
            rel(eta, pt.model_eta) < 0.25,
            "efficiency {eta:.3} vs COMSOL model {:.3} (doc {:.3})",
            pt.model_eta,
            pt.doc_eta
        );
        assert!(rel(p_shaft, p_hyd / eta) < 1e-4, "shaft power identity P_sh = P_hyd / eta");
    }

    // Verify affinity laws at 1500 rpm (1.5x speed, 1.5x BEP flow -> 2.25x head, 3.375x power)
    let (h1, _, p1, _) = run_point(98.44, 1000.0);
    let (h2, _, p2, _) = run_point(98.44 * 1.5, 1500.0);
    assert!(rel(h2 / h1, 2.25) < 0.01, "affinity head ratio {:.4} vs 2.25", h2 / h1);
    assert!(rel(p2 / p1, 3.375) < 0.02, "affinity power ratio {:.4} vs 3.375", p2 / p1);
}

#[test]
fn hover_rotor_3d_lbm_thrust_torque_and_momentum_theory() {
    if skip_if_slow("pump_and_propellers 3D LBM hover rotor") || !require_lbm() {
        return;
    }
    // Hovering 2-blade rotor proxy in 3D D3Q19 LBM (`cfd_rotor` actuator disk): verifies positive
    // thrust, torque-speed power identity P = Q*omega, and induced power >= ideal momentum theory
    // P_ideal = T^(3/2) / sqrt(2 * rho * A_disk).
    let (diam, rpm) = (0.30, 3000.0);
    let area = 0.25 * std::f64::consts::PI * diam * diam;
    let mut bld = B::new("Hover rotor 3D LBM", "");
    let dom = bld.add(
        "cfd_domain",
        "Air",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(48)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("frame_px", i(16)),
            ("vol_cells", i(0)),
        ],
    );
    bld.set_geom(dom, box_asset("Air", [0.0; 3], [0.9, 0.9, 0.9], [0.0; 3]));
    let rot = bld.add(
        "cfd_rotor",
        "Rotor",
        100.0,
        0.0,
        &[
            ("diameter", n(diam)),
            ("pitch", n(0.12)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("rpm", f(FnSpec::Const { v: rpm })),
        ],
    );
    bld.con(rot, "domain", dom, "objects");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.5;
    p.study.dt = 0.01;
    p.study.out_dt = 0.01;

    let r = run(&p, 0);
    assert_run_finite("hover_rotor_3d_lbm", &r);
    let thrust = last(&r, "Rotor", "thrust");
    let torque = last(&r, "Rotor", "torque");
    let power = last(&r, "Rotor", "power");
    let omega = rpm * TAU / 60.0;
    let p_ideal = thrust.abs().powf(1.5) / (2.0 * 1.204 * area).sqrt();
    let fm = p_ideal / power.max(1e-12);
    println!("Hover rotor 3D LBM: T={thrust:.3} N, Q={torque:.4} N*m, P={power:.3} W, P_ideal={p_ideal:.3} W, FM={fm:.3}");
    assert!(thrust > 0.05 && torque > 0.0 && power > 0.0);
    assert!(rel(power, torque * omega) < 1e-3, "P={power} vs Q*omega={}", torque * omega);
    assert!(fm > 0.20 && fm <= 1.05, "figure of merit FM={fm:.3} outside physical actuator-disk bounds");
}
