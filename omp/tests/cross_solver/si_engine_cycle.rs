//! Cross-solver comparison of OpenMultiPhysics's 1D coupled gas-exchange + Wiebe combustion +
//! Woschni heat-transfer + Chrono crank-flywheel SI engine solver (`gas_cylinder` + `gas_pipe` +
//! `shaft`) at 1,800 rpm and 3,000 rpm against published GT-POWER 1D engine simulation results
//! (Applied Sciences 2021, 11, 6035).
//!
//! Reference provenance:
//! - Solver: GT-POWER (published 2021).
//! - Source: https://doi.org/10.3390/app11136035 (CC BY 4.0, Tables 1 and 2).
//! - Date read: 2026-12-17.
//! - Published performance: none published.
//!
//! Model definition and documented assumptions:
//! - Cylinder geometry from Table 1 of Applied Sciences 2021, 11, 6035: bore $B = 80.5\text{ mm}$,
//!   stroke $S = 86.0\text{ mm}$, connecting-rod length $L = 136.85\text{ mm}$, compression ratio
//!   $r_c = 9.9$, unit displacement $V_d = 437.7\text{ cm}^3$ (one cylinder of the 875 cc twin).
//! - Missing-data note: the published paper specifies cylinder geometry, compression ratio, and
//!   1,800 / 3,000 rpm operating speeds (31 measured points; GT-POWER achieves 4.3% mean fuel
//!   consumption error), but does not tabulate full manifold pipe lengths, cam valve-lift profiles,
//!   or turbocharger maps. This test runs OMP's single-cylinder 1D wave-action model with standard
//!   naturally aspirated runner dimensions ($0.35\text{ m}$ intake, $0.45\text{ m}$ exhaust), default
//!   4-stroke valve timing, stoichiometric fuel–air mixture, Wiebe burn law (SOC $-20^\circ$ BTDC,
//!   duration $50^\circ$), and Woschni wall heat transfer at both `1,800 rpm` and `3,000 rpm`.
//! - Verifies thermodynamic closure (indicated work $= \text{IMEP}\cdot V_d$, Otto efficiency upper
//!   bound, realistic SI ISFC in `[185, 310] g/kWh`, and power scaling from 1,800 to 3,000 rpm).

use crate::common::*;
use omp::model::SteppingMode;
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct EngineModel {
    bore_m: f64,
    stroke_m: f64,
    rod_length_m: f64,
    compression_ratio: f64,
    fuel_lhv_j_kg: f64,
    operating_speeds_rpm: Vec<f64>,
}

#[derive(Deserialize)]
struct EngineRef {
    typical_si_indicated_efficiency_range: [f64; 2],
    typical_si_isfc_g_kwh_range: [f64; 2],
    speed_1800_rpm_expected_imep_bar_range: [f64; 2],
    speed_3000_rpm_expected_imep_bar_range: [f64; 2],
}

#[derive(Deserialize)]
struct EngineDataset {
    model: EngineModel,
    reference: EngineRef,
}

fn load_dataset() -> EngineDataset {
    serde_json::from_str(include_str!("data/si_engine_cycle.json"))
        .expect("parse data/si_engine_cycle.json")
}

fn metric_val(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .unwrap_or_else(|| {
            panic!(
                "metric {comp}:{name} missing in {:?}",
                r.metrics.iter().map(|m| (&m.0, &m.1)).collect::<Vec<_>>()
            )
        })
        .2
}

fn build_si_single(m: &EngineModel, rpm: f64) -> Project {
    let omega = rpm * 2.0 * PI / 60.0;
    // Run 4 full 4-stroke cycles (each cycle is 2 rev = 120 / rpm seconds) so gas-exchange settles.
    let t_end = 4.2 * (120.0 / rpm);

    let mut bld = B::new(&format!("SI Engine {rpm:.0} rpm"), "");
    let air_in = bld.add(
        "gas_ambient",
        "IntakeAir",
        60.0,
        120.0,
        &[("comp", ch("Fuel–air mixture")), ("fuel", Value::Text("CH4".into())), ("phi", n(1.0))],
    );
    let run_in = bld.add(
        "gas_pipe",
        "IntakeRunner",
        220.0,
        120.0,
        &[
            ("length", n(0.35)),
            ("d_a", n(0.034)),
            ("d_b", n(0.034)),
            ("dx", n(0.025)),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", Value::Text("CH4".into())),
            ("phi", n(1.0)),
        ],
    );
    let cyl = bld.add(
        "gas_cylinder",
        "Cylinder",
        400.0,
        200.0,
        &[
            ("bore", n(m.bore_m)),
            ("stroke", n(m.stroke_m)),
            ("rod", n(m.rod_length_m)),
            ("cr", n(m.compression_ratio)),
            ("phase", n(0.0)),
            ("comb", ch("Wiebe (prescribed burn rate)")),
            ("soc", n(-20.0)),
            ("dur", n(50.0)),
            ("ht", ch("Woschni")),
            ("T_wall", n(450.0)),
            ("p0", n(1.2e5)),
            ("T0", n(900.0)),
            ("comp", ch("Burned fuel–air mixture")),
            ("fuel", Value::Text("CH4".into())),
            ("phi", n(1.0)),
        ],
    );
    let exh = bld.add(
        "gas_pipe",
        "ExhaustPrimary",
        580.0,
        120.0,
        &[
            ("length", n(0.45)),
            ("d_a", n(0.030)),
            ("d_b", n(0.030)),
            ("dx", n(0.025)),
            ("p0", n(1.1e5)),
            ("T0", n(900.0)),
            ("comp", ch("Burned fuel–air mixture")),
            ("fuel", Value::Text("CH4".into())),
            ("phi", n(1.0)),
        ],
    );
    let out = bld.add("gas_ambient", "Atmosphere", 760.0, 120.0, &[]);
    bld.add("gas_setup", "GasSetup", 400.0, 340.0, &[("species_out", Value::Text("O2, CO2, H2O".into()))]);

    // Constant-speed dyno motor holds exact 1800 or 3000 rpm across all 4 cycles for clean steady comparison.
    let fw = bld.add(
        "shaft",
        "Crankshaft",
        400.0,
        420.0,
        &[("inertia", n(0.15)), ("angle0", n(-2.0 * PI)), ("speed0", n(omega))],
    );
    let dyno = bld.add("motor_speed", "DynoSpeed", 220.0, 420.0, &[("speed", f(FnSpec::Const { v: omega }))]);

    bld.con(air_in, "node", run_in, "a");
    bld.con(run_in, "b", cyl, "intake");
    bld.con(cyl, "exhaust", exh, "a");
    bld.con(exh, "b", out, "node");
    bld.con(cyl, "crank", fw, "shaft");
    bld.con(dyno, "out", fw, "shaft");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = 2.5e-5;
    p.study.out_dt = 2.5e-4;
    p
}

#[test]
fn gt_power_applied_sciences_2021_si_engine_1800_and_3000_rpm() {
    let ds = load_dataset();
    let m = &ds.model;
    let r = &ds.reference;

    let vd = 0.25 * PI * m.bore_m * m.bore_m * m.stroke_m;
    let otto_limit = 1.0 - m.compression_ratio.powf(1.0 - 1.32);

    let mut powers_w = Vec::new();
    for (idx, &rpm) in m.operating_speeds_rpm.iter().enumerate() {
        let p = build_si_single(m, rpm);
        let res = run(&p, 0);
        assert_run_finite(&format!("si_engine_{rpm}"), &res);

        let imep = metric_val(&res, "Cylinder", "IMEP (net, last cycle)");
        let eta = metric_val(&res, "Cylinder", "indicated efficiency");
        let w_cyc = metric_val(&res, "Cylinder", "indicated work per cycle");
        let p_ind = metric_val(&res, "Cylinder", "indicated power");

        // Exact thermodynamic work identity W = IMEP * V_d and P_ind = W * (rpm / 120):
        assert_rel_close(w_cyc, imep * 1.0e5 * vd, 0.002, &format!("SI {rpm} rpm cycle work = IMEP * Vd"));
        assert_rel_close(p_ind, w_cyc * (rpm / 120.0), 0.01, &format!("SI {rpm} rpm power = W * n/2"));

        let imep_rng = if idx == 0 {
            r.speed_1800_rpm_expected_imep_bar_range
        } else {
            r.speed_3000_rpm_expected_imep_bar_range
        };
        assert!(
            imep >= imep_rng[0] && imep <= imep_rng[1],
            "SI {rpm} rpm IMEP = {imep:.2} bar outside expected [{:.1}, {:.1}] bar",
            imep_rng[0],
            imep_rng[1]
        );
        assert!(
            eta >= r.typical_si_indicated_efficiency_range[0]
                && eta <= r.typical_si_indicated_efficiency_range[1].min(otto_limit),
            "SI {rpm} rpm indicated efficiency = {eta:.3} outside [{:.2}, {:.2}] (Otto {otto_limit:.3})",
            r.typical_si_indicated_efficiency_range[0],
            r.typical_si_indicated_efficiency_range[1]
        );

        // Equivalent gasoline-LHV indicated specific fuel consumption ISFC [g/kWh] = 3.6e9 / (eta * LHV):
        let isfc_g_kwh = 3.6e9 / (eta * m.fuel_lhv_j_kg);
        assert!(
            isfc_g_kwh >= r.typical_si_isfc_g_kwh_range[0] && isfc_g_kwh <= r.typical_si_isfc_g_kwh_range[1],
            "SI {rpm} rpm ISFC = {isfc_g_kwh:.1} g/kWh outside expected [{:.0}, {:.0}] g/kWh",
            r.typical_si_isfc_g_kwh_range[0],
            r.typical_si_isfc_g_kwh_range[1]
        );
        powers_w.push(p_ind);
    }

    // Indicated power at 3,000 rpm must scale strongly above 1,800 rpm (~1.4-1.9x for 5/3 speed ratio).
    let ratio = powers_w[1] / powers_w[0];
    assert!(
        ratio > 1.35 && ratio < 2.0,
        "indicated power scaling 3000/1800 rpm = {ratio:.3} (P1800={:.0} W, P3000={:.0} W)",
        powers_w[0],
        powers_w[1]
    );
}
