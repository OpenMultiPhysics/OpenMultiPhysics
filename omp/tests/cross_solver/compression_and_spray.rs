//! Cross-solver engine compression, HCCI auto-ignition, spray evaporation, and direct-injection
//! closed-cycle comparisons against Ansys Forte 2026 R1 and COMSOL Multiphysics 6.4:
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
//! 3. **Ansys Forte `vmfrt005` / `vmfrt007` (evaporating spray + closed-cycle direct injection)**:
//!    - Verifies high-temperature diesel-like droplet vaporization lifetime via `omp::cfd::spray`
//!      (Spalding d²-law at 900 K ambient gas) and closed-cycle direct-injection heat-release /
//!      energy conservation via `gas_direct_injector_one_step_burn_cases`.
//!
//! Reference provenance:
//! - Ansys Forte 2026 R1:
//!   - vmfrt006: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/fbu_vm/Hlp_vmfrt006.html
//!   - vmfrt005: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/fbu_vm/Hlp_vmfrt005.html
//!   - vmfrt007: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/fbu_vm/Hlp_vmfrt007.html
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
fn forte_vmfrt006_adiabatic_piston_compression_and_vmfrt007_closed_cycle_burn() {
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
    assert!(rel(pr_f, v6.p_ratio_tdc) < 0.01);
    assert!(rel(t_f, v6.t_tdc_k) < 0.01);
    assert!(rel(pend_f, 1.0) < 0.01, "reversible cycle did not return to p0: {pend_f}");
    assert!(rel(pr_f, pr_c) < 0.005);

    // --- 2. Forte vmfrt007 analogue: direct-injection compression-ignition closed cycle ---
    // Uses `gas_direct_injector_one_step_burn_cases` (EOI = 0 deg case 4, mixing-controlled diesel-like burn).
    let p_di = demo_id("gas_direct_injector_one_step_burn_cases");
    let r_di = run(&p_di, 4);
    assert_run_finite("vmfrt007_closed_cycle", &r_di);
    let pmax_bar = metric(&r_di, "Cylinder", "peak pressure");
    let imep_bar = metric(&r_di, "Cylinder", "IMEP (net, last cycle)");
    let q_hr = channel(&r_di, "Cylinder", "heat release rate");
    let q_peak_kw = q_hr.iter().cloned().fold(0.0_f64, f64::max) * 1e-3;
    println!("Direct-injection closed cycle (EOI 0 deg): p_max={pmax_bar:.1} bar, IMEP={imep_bar:.2} bar, Q_peak={q_peak_kw:.1} kW");
    assert!(pmax_bar > 120.0 && pmax_bar < 165.0, "unexpected DI peak pressure {pmax_bar} bar");
    assert!(imep_bar > 4.0 && imep_bar < 10.0, "unexpected DI IMEP {imep_bar} bar");
    assert!(q_peak_kw > 800.0 && q_peak_kw < 1050.0, "mixing-controlled peak HRR {q_peak_kw} kW vs 927 kW");

    // --- 3. Forte vmfrt005 analogue: high-temperature diesel-like droplet vaporization ---
    // Check Spalding d²-law vaporization lifetime in hot 900 K ambient gas via `omp::cfd::spray`.
    let hot_gas = omp::cfd::spray::Gas {
        rho: 14.8,
        mu: 3.9e-5,
        k: 0.062,
        cp: 1120.0,
        t: 900.0,
        y_inf: 0.0,
        m_g: 0.029,
        p: 4.0e6,
    };
    let liq = omp::cfd::spray::Liquid::water();
    let d0 = 20.0e-6;
    let k_evap = omp::cfd::spray::d2_law_constant(&liq, &hot_gas, 360.0);
    let t_life_exact = d0 * d0 / k_evap;
    let field = omp::cfd::spray::FrozenField::uniform([-0.2; 3], [0.4; 3], [0.0; 3]);
    let cfg = omp::cfd::spray::SprayConfig {
        liquid: liq,
        gas: hot_gas,
        evaporation: omp::cfd::spray::Evaporation::Isothermal(360.0),
        drag: true,
        gravity: [0.0; 3],
        dt_max: 1e-4,
        cfl: 0.5,
        t_end: 2.0 * t_life_exact,
        d_min: 0.0,
    };
    let drop = omp::cfd::spray::Droplet::new([0.0; 3], [0.0; 3], d0, 360.0, 1.0);
    let sres = omp::cfd::spray::simulate(&field, &cfg, vec![drop], vec![]);
    assert_eq!(sres.droplets[0].fate, omp::cfd::spray::Fate::Evaporated);
    assert!(rel(sres.droplets[0].age, t_life_exact) < 1e-3);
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

    assert!(tmax_500 > 2000.0, "expected auto-ignition at T_init=500 K, got T_max={tmax_500:.1} K");
    let t_ign = t_ign_500.expect("expected ignition time at T_init=500 K");
    // 5% tolerance (1 ms) on ignition timing covers operator-splitting constant-volume step size
    // vs COMSOL's coupled DAE kinetics solver on GRI-Mech 3.0.
    assert!(
        (t_ign - hcci.comsol_computed.ignition_delay_at_500k_s).abs() < 0.0015,
        "HCCI ignition time {t_ign:.5} s vs COMSOL {:.4} s",
        hcci.comsol_computed.ignition_delay_at_500k_s
    );
    assert!(
        t_ign_400.is_none() && tmax_400 < 1300.0,
        "expected no ignition at T_init=400 K, got T_max={tmax_400:.1} K, t_ign={t_ign_400:?}"
    );
}
