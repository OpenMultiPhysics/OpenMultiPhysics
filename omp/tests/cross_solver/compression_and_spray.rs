//! Cross-solver engine compression and HCCI auto-ignition
//! comparisons against Ansys Forte 2026 R1 and COMSOL Multiphysics 6.4:
//!
//! 1. **Ansys Forte `vmfrt006` (adiabatic piston compression)**:
//!    - Closed motored cylinder with adiabatic walls (`gas_cylinder`), checked against exact
//!      variable-γ NASA-7 isentropic compression (`T_TDC = 727.24 K`, `p_TDC/p_0 = 24.2413` at
//!      CR = 10) at two step sizes (`dt = 40 µs` and `20 µs`), plus zero net cycle IMEP.
//! 2. **COMSOL `chem.compression_ignition` (gallery 1852, HCCI methane–air, GRI-Mech 3.0)**:
//!    - Bore 0.13 m, stroke 0.16 m, connecting rod 0.2693 m, CR = 15, 1500 rpm (BDC -> TDC in
//!      20.0 ms), initial pressure 1.5 bar, lean CH4–air (`φ = 0.5`).
//!    - Gated on `require_cantera()`: at `T_init = 500 K` the charge auto-ignites just before TDC
//!      (COMSOL reports 0.0193 s); at `T_init = 400 K` the charge does not ignite (pure motored
//!      compression, peak T < 1200 K).
//!
//! Removed from this file: the Forte `vmfrt005` droplet and `vmfrt007` closed-cycle analogues. Neither compared omp with
//! a published number (the dataset holds the Forte lift-off length and ignition delay of `vmfrt005`, which need a spray
//! flame model, and no `vmfrt007` result): the droplet lifetime against the textbook d²-law now lives in the `cfd` module
//! (`cfd_spray_d2_law_hot_pressurised_gas`), and the plausibility windows of the direct-injection demo cycle are
//! dropped (the example has its own expected-value checks).
//!
//! Reference provenance:
//! - Ansys Forte 2026 R1:
//!   - vmfrt006: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/fbu_vm/Hlp_vmfrt006.html
//! - COMSOL Multiphysics 6.4 (`chem.compression_ignition`, gallery 1852):
//!   https://doc.comsol.com/6.4/doc/com.comsol.help.models.chem.compression_ignition/models.chem.compression_ignition.pdf
//! - Date read: 2026-12-17.
//! - Published performance metrics: recorded in `data/compression_and_spray.json` (informational
//!   only; never asserted on).

use crate::common::*;
use omp::model::SteppingMode;
use serde::Deserialize;

#[derive(Deserialize)]
struct Vmfrt006Analytic {
    t_tdc_k: f64,
    p_ratio_tdc: f64,
}

#[derive(Deserialize)]
struct Vmfrt006Case {
    analytic_variable_gamma: Vmfrt006Analytic,
}

#[derive(Deserialize)]
struct HcciParams {
    bore_m: f64,
    stroke_m: f64,
    rod_m: f64,
    compression_ratio: f64,
    rpm: f64,
    p_init_pa: f64,
    phi: f64,
}

#[derive(Deserialize)]
struct HcciComputed {
    ignition_delay_at_500k_s: f64,
    tdc_time_s: f64,
}

#[derive(Deserialize)]
struct HcciCase {
    parameters: HcciParams,
    comsol_computed: HcciComputed,
}

#[derive(Deserialize)]
struct CompSprayCases {
    forte_vmfrt006_adiabatic_piston_compression: Vmfrt006Case,
    comsol_hcci_compression_ignition_1852: HcciCase,
}

#[derive(Deserialize)]
struct CompSprayDataset {
    cases: CompSprayCases,
}

fn load_dataset() -> CompSprayDataset {
    serde_json::from_str(include_str!("data/compression_and_spray.json"))
        .expect("parse data/compression_and_spray.json")
}

#[test]
fn forte_vmfrt006_adiabatic_piston_compression() {
    let data = load_dataset();
    let v6 = &data.cases.forte_vmfrt006_adiabatic_piston_compression.analytic_variable_gamma;

    // --- 1. Forte vmfrt006: adiabatic motored compression at two step sizes ---
    let run_motored = |dt: f64| -> (f64, f64, f64) {
        let mut bld = B::new("Forte vmfrt006 adiabatic piston", "");
        bld.add(
            "gas_cylinder",
            "Cylinder",
            100.0,
            100.0,
            &[
                ("bore", n(0.086)),
                ("stroke", n(0.086)),
                ("rod", n(0.145)),
                ("cr", n(10.0)),
                ("rpm", n(1200.0)),
                ("phase", n(-180.0)),
                ("iv_lift", n(0.0)),
                ("ev_lift", n(0.0)),
                ("comb", ch("Motored (no combustion)")),
                ("ht", ch("Adiabatic")),
                ("p0", n(1.0e5)),
                ("T0", n(300.0)),
                ("comp", ch("Air (Gas Setup oxidizer)")),
            ],
        );
        let s = &mut bld.p.study;
        s.kind = StudyKind::Transient;
        s.substeps.mode = SteppingMode::Fixed;
        s.gravity = [0.0; 3];
        s.t_end = 0.10; // 1 full revolution (BDC -> TDC -> BDC)
        s.dt = dt;
        s.out_dt = 1e-4;
        let r = run(&bld.p, 0);
        let p = channel(&r, "Cylinder", "pressure");
        let t = channel(&r, "Cylinder", "temperature");
        let pmax = p.iter().cloned().fold(f64::MIN, f64::max);
        let tmax = t.iter().cloned().fold(f64::MIN, f64::max);
        let p_end = *p.last().unwrap();
        (pmax / 1.0e5, tmax, p_end / 1.0e5)
    };

    let (pr_c, t_c, _) = run_motored(4e-5);
    let (pr_f, t_f, pend_f) = run_motored(2e-5);
    println!(
        "Forte vmfrt006 adiabatic compression: p_ratio coarse={pr_c:.4} fine={pr_f:.4} (exact {:.4}), \
         T_tdc coarse={t_c:.2} fine={t_f:.2} K (exact {:.2} K), p_end/p0={pend_f:.4}",
        v6.p_ratio_tdc, v6.t_tdc_k
    );
    measure("p_ratio_fine", pr_f, v6.p_ratio_tdc);
    measure("t_tdc_fine_k", t_f, v6.t_tdc_k);
    measure("p_end_ratio", pend_f, 1.0);
    // Closed-form isentropic compression: observed 2.7e-6 (pressure ratio) and 4.0e-6 (temperature) at dt = 20 us, 8.5e-9
    // for the return to p0 and 5.7e-6 between dt = 40 us and 20 us (second-order time stepping). Limits 6e-6, 8e-6, 2e-8
    // and 1.2e-5 (about twice the observed).
    assert!(rel(pr_f, v6.p_ratio_tdc) < 6e-6);
    assert!(rel(t_f, v6.t_tdc_k) < 8e-6);
    assert!(rel(pend_f, 1.0) < 2e-8, "reversible cycle did not return to p0: {pend_f}");
    assert!(rel(pr_f, pr_c) < 1.2e-5);
}

#[test]
fn comsol_hcci_methane_compression_ignition_500k_ignites_400k_misfires() {
    if !require_cantera() {
        return;
    }
    let data = load_dataset();
    let hcci = &data.cases.comsol_hcci_compression_ignition_1852;
    let hp = &hcci.parameters;

    // Closed-cylinder HCCI starting at BDC (-180 deg crank angle) with valves shut and adiabatic
    // walls, matching COMSOL gallery 1852 (bore 0.13 m, stroke 0.16 m, rod 0.2693 m, CR 15,
    // 1500 rpm, p_init 1.5 bar, CH4-air phi = 0.5, GRI-Mech 3.0).
    let run_hcci = |t_init: f64| -> (f64, Option<f64>) {
        let mut bld = B::new("COMSOL 1852 HCCI CH4-air", "");
        bld.add(
            "gas_cylinder",
            "Cylinder",
            200.0,
            100.0,
            &[
                ("bore", n(hp.bore_m)),
                ("stroke", n(hp.stroke_m)),
                ("rod", n(hp.rod_m)),
                ("cr", n(hp.compression_ratio)),
                ("rpm", n(hp.rpm)),
                ("phase", n(-180.0)),
                ("iv_lift", n(0.0)),
                ("ev_lift", n(0.0)),
                ("comb", ch("Detailed kinetics (Cantera)")),
                ("ht", ch("Adiabatic")),
                ("p0", n(hp.p_init_pa)),
                ("T0", n(t_init)),
                ("comp", ch("Fuel–air mixture")),
                ("fuel", Value::Text("CH4".into())),
                ("phi", n(hp.phi)),
            ],
        );
        bld.add(
            "gas_setup",
            "GasSetup",
            200.0,
            260.0,
            &[
                ("mech", ch("gri30.yaml (natural gas, propane, hydrogen: 53 species)")),
                ("chem_tmin", n(700.0)),
                ("species_out", Value::Text("CH4, O2, CO2, H2O".into())),
            ],
        );
        let s = &mut bld.p.study;
        s.kind = StudyKind::Transient;
        s.substeps.mode = SteppingMode::Fixed;
        s.gravity = [0.0; 3];
        // 1500 rpm -> 0.04 s/rev; BDC -> TDC is 0.020 s; simulate 0.030 s (past TDC).
        s.t_end = 0.030;
        s.dt = 2e-5;
        s.out_dt = 1e-4;
        let r = run(&bld.p, 0);
        let temp = channel(&r, "Cylinder", "temperature");
        let tmax = temp.iter().cloned().fold(f64::MIN, f64::max);
        // Ignition time: first instant temperature crosses 1600 K (well above motored ~1250 K peak).
        let t_ign = r
            .time
            .iter()
            .zip(&temp)
            .find(|&(_, &t)| t > 1600.0)
            .map(|(&ti, _)| ti);
        (tmax, t_ign)
    };

    let (tmax_500, t_ign_500) = run_hcci(500.0);
    let (tmax_400, t_ign_400) = run_hcci(400.0);

    println!(
        "COMSOL 1852 HCCI CH4-air: T_init=500 K -> T_max={tmax_500:.0} K, t_ign={t_ign_500:?} s \
         (COMSOL {:.4} s, TDC {:.4} s); T_init=400 K -> T_max={tmax_400:.0} K, t_ign={t_ign_400:?}",
        hcci.comsol_computed.ignition_delay_at_500k_s,
        hcci.comsol_computed.tdc_time_s,
    );

    measure("tmax_500_k", tmax_500, f64::NAN);
    measure("tmax_400_k", tmax_400, f64::NAN);
    assert!(tmax_500 > 2000.0, "expected auto-ignition at T_init=500 K, got T_max={tmax_500:.1} K");
    let t_ign = t_ign_500.expect("expected ignition time at T_init=500 K");
    measure("t_ign_500_s", t_ign, hcci.comsol_computed.ignition_delay_at_500k_s);
    // Ignition instant (first output time above 1600 K) equals COMSOL's 19.3 ms to the 0.1 ms output interval. The
    // limit is 0.25 ms (1.3 % of 19.3 ms, 2.5 output intervals), which is what the crossing of the threshold can move
    // by with the operator-splitting step against COMSOL's coupled DAE kinetics solver on GRI-Mech 3.0.
    assert!(
        (t_ign - hcci.comsol_computed.ignition_delay_at_500k_s).abs() < 0.00025,
        "HCCI ignition time {t_ign:.5} s vs COMSOL {:.4} s",
        hcci.comsol_computed.ignition_delay_at_500k_s
    );
    assert!(
        t_ign_400.is_none() && tmax_400 < 1300.0,
        "expected no ignition at T_init=400 K, got T_max={tmax_400:.1} K, t_ign={t_ign_400:?}"
    );
}
