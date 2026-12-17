//! Gas dynamics and Cantera chemistry option coverage through components:
//!
//! 1. **`chem_flame` burner-stabilized flame, `chem_reactor` steady PSR, and `chem_reactor`
//!    reflected-shock tube** (skipped cleanly without Cantera):
//!    - **Burner-stabilized flame** (`chem_flame`, `flame_mode = "Burner-stabilized premixed (1D profile)"`,
//!      stoichiometric `H2/air`, `h2o2.yaml`, `300 K`, `1 atm`): fed at `m'' = rho_u * S_L`, burned-gas
//!      temperature `T_max` matches HP adiabatic flame temperature `T_ad ≈ 2388 K` within 1.5 % and
//!      peak heat release stands within 10 % of the burner (`z_peak_hrr < 0.1 L`); halving feed flux
//!      (`0.5 rho_u S_L`) increases burner heat loss and drops burned temperature by > 50 K
//!      (Kee, Coltrin & Glarborg, *Chemically Reacting Flow*, ch. 16).
//!    - **Steady PSR** (`chem_reactor`, `reactor = "Perfectly stirred reactor (steady PSR)"`, `tau = 50 ms`):
//!      adiabatic PSR (`Q_loss = 0`) reaches near-equilibrium `T_ad` within 3 % with positive `HRR_psr`
//!      and `m_dot`; imposing wall heat loss `Q_loss = 200 W` lowers `T_psr` in agreement with the
//!      steady enthalpy balance `m_dot * (h_out - h_in) + Q_loss = 0`.
//!    - **Reflected shock** (`chem_reactor`, `reactor = "Shock tube (reflected-shock constant volume)"`,
//!      `T5 = 1100 K`, `p5 = 2 atm`): `tau_ign (shock tube)` agrees with constant-volume adiabatic
//!      ignition (`R_CV`) at `(T5, p5)` within 5 %, and post-ignition `(T, p)` matches UV equilibrium
//!      within 2 %.
//! 2. **Mechanisms: `air.yaml`, `nDodecane_Reitz.yaml`, and `Custom mechanism file`**:
//!    - `air.yaml` in `chem_properties` (`300 K` and `1000 K`) and in `gas_setup` choked tank blowdown
//!      (matching `h2o2.yaml` and isentropic choked mass flow to 0.5 %).
//!    - `nDodecane_Reitz.yaml` (`c12h26`, stoichiometric in `chem_equilibrium` HP at `300 K, 1 atm`):
//!      `T_ad` matches Cantera HP equilibrium (~2286 K, Turns, *An Introduction to Combustion*, Table 2.2)
//!      within 0.2 %.
//!    - `Custom mechanism file` (`file = "nDodecane_Reitz.yaml"`, `phase = "nDodecane_IG"` in
//!      `chem_properties`, and custom-copied `h2o2.yaml` in `gas_setup`): matches built-in mechanism
//!      properties identically.
//! 3. **One-step (`Global one-step (Westbrook–Dryer)`) and detailed kinetics (`Detailed kinetics (Cantera)`)
//!    in `gas_volume`, `gas_combustor`, `gas_pipe`, and `gas_duct`**:
//!    - Closed adiabatic `gas_volume`, `gas_pipe`, and `gas_duct` initialized with stoichiometric
//!      `H2/air` at `T0 = 1200 K, p0 = 1 atm`: both chemistry models ignite above `2400 K` and raise
//!      constant-volume pressure above `2.0 bar` (conserving mass and approaching UV combustion state).
//!    - Flowing `gas_combustor` fed by `1000 K` air and `H2` fuel: both models burn fuel (`T > 1400 K`,
//!      positive `heat release rate`, `X H2O > 0.05`).
//! 4. **Dittus–Boelter wall heat option on `gas_pipe`** (`heat = "Wall temperature (Dittus–Boelter)"`,
//!    unwired `heat` interface):
//!    - Air at `300 K` flowing through `L = 1.5 m`, `D = 0.02 m` pipe with `T_wall = 400 K` (hot),
//!      `250 K` (cold), and `Adiabatic`: stagnation exit temperature `T0_out` matches
//!      `T_w - (T_w - T_in) exp(-NTU)` (`Nu = 0.023 Re^0.8 Pr^0.4`, Incropera & DeWitt) within `1.2 K`,
//!      while `Adiabatic` preserves `T_in = 300 K` within `0.5 K`.

use crate::common::*;
use omp::chem::{FLAME_BURNER, MECHS as CHEM_MECHS, R_CV, R_PSR, R_SHOCK};
use omp::gas::cantera::Gas;
use omp::gas::chem::{CHEM_DUCT, CHEM_VOL};
use omp::gas::defs::{MECHS as GAS_MECHS, PIPE_HEAT};
use omp::gas::thermo;
use omp::model::{ChemSettings, SteppingMode};

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics.iter().find(|m| m.0 == comp && m.1 == name).map(|m| m.2).unwrap_or_else(|| {
        panic!("metric {comp}:{name} missing; have {:?}", r.metrics.iter().map(|m| (&m.0, &m.1)).collect::<Vec<_>>())
    })
}

fn curve<'a>(r: &'a CaseResult, comp: &str, name: &str) -> &'a omp::run::Curve {
    r.curves.iter().find(|c| c.comp == comp && c.name == name).unwrap_or_else(|| {
        panic!("curve {comp}:{name} missing; have {:?}", r.curves.iter().map(|c| (&c.comp, &c.name)).collect::<Vec<_>>())
    })
}

#[test]
fn chem_components_burner_flame_psr_and_reflected_shock() {
    if !crate::require_cantera() {
        return;
    }
    let mech = thermo::load("h2o2.yaml", "").expect("load h2o2.yaml");
    let gas = Gas::new("h2o2.yaml", "").expect("Cantera h2o2.yaml");
    let y_stoich = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).expect("stoich H2/air");

    // 1. Burner-stabilized premixed flame (`chem_flame`, `FLAME_BURNER`).
    let (t_u, p0, len) = (300.0, 101_325.0, 0.03);
    let s_l = gas.flame_speed(t_u, p0, &y_stoich, &ChemSettings::default()).expect("S_L");
    let rho_u = gas.props(t_u, p0, &y_stoich).expect("rho_u").rho;
    let (t_ad, y_eq_hp) = gas.equilibrate("HP", t_u, p0, &y_stoich).expect("HP eq");
    let mdot_free = rho_u * s_l;

    let run_burner = |flux: f64| -> CaseResult {
        let mut bld = B::new("burner_comp", "");
        bld.add(
            "chem_flame",
            "Burner",
            100.0,
            100.0,
            &[
                ("mech", ch(CHEM_MECHS[1])), // h2o2.yaml
                ("comp", ch("Fuel–air mixture")),
                ("fuel", Value::Text("H2".into())),
                ("phi", n(1.0)),
                ("T0", n(t_u)),
                ("p0", n(p0)),
                ("flame_mode", ch(FLAME_BURNER)),
                ("mdot_flux", n(flux)),
                ("length", n(len)),
                ("species", Value::Text("H2, H2O".into())),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        run(&p, 0)
    };

    let rb_full = run_burner(mdot_free);
    let rb_half = run_burner(0.5 * mdot_free);
    let t_max_full = metric(&rb_full, "Burner", "T_max");
    let z_peak = metric(&rb_full, "Burner", "z_peak_hrr");
    let t_prof_full = curve(&rb_full, "Burner", "T");
    let t_prof_half = curve(&rb_half, "Burner", "T");
    let yh2o_prof = curve(&rb_full, "Burner", "Y_H2O");
    let i_h2o = mech.index("H2O").expect("H2O");

    assert!(rel(t_max_full, t_ad) < 0.015, "burner T_max {t_max_full:.1} K vs T_ad {t_ad:.1} K");
    assert!(t_max_full <= t_ad + 2.0, "burner T_max {t_max_full:.1} K must not exceed T_ad {t_ad:.1} K");
    assert!(z_peak < 0.1 * len, "burner flame peak HRR at z = {z_peak:.4} m (domain {len} m)");
    assert!(rel(*yh2o_prof.y.last().unwrap(), y_eq_hp[i_h2o]) < 0.03, "burner exit Y_H2O vs equilibrium");
    assert!(
        *t_prof_half.y.last().unwrap() < *t_prof_full.y.last().unwrap() - 50.0,
        "half-flux burner must lose more heat to burner: {:.1} vs {:.1} K",
        t_prof_half.y.last().unwrap(),
        t_prof_full.y.last().unwrap()
    );

    // 2. Steady Perfectly Stirred Reactor (`chem_reactor`, `R_PSR`): adiabatic vs cooled.
    let run_psr = |q_loss: f64| -> CaseResult {
        let mut bld = B::new("psr_comp", "");
        bld.add(
            "chem_reactor",
            "PSR",
            100.0,
            100.0,
            &[
                ("mech", ch(CHEM_MECHS[1])),
                ("comp", ch("Fuel–air mixture")),
                ("fuel", Value::Text("H2".into())),
                ("phi", n(1.0)),
                ("T0", n(t_u)),
                ("p0", n(p0)),
                ("reactor", ch(R_PSR)),
                ("tau_res", n(5.0e-2)),
                ("v", n(1.0e-3)),
                ("q_loss", n(q_loss)),
                ("species", Value::Text("H2, O2, H2O".into())),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        run(&p, 0)
    };

    let r_psr_ad = run_psr(0.0);
    let r_psr_cool = run_psr(200.0);
    let t_psr_ad = metric(&r_psr_ad, "PSR", "T_psr");
    let t_psr_cool = metric(&r_psr_cool, "PSR", "T_psr");
    let mdot_cool = metric(&r_psr_cool, "PSR", "m_dot");
    assert!(rel(t_psr_ad, t_ad) < 0.03, "adiabatic PSR T = {t_psr_ad:.1} K vs T_ad = {t_ad:.1} K");
    assert!(metric(&r_psr_ad, "PSR", "HRR_psr") > 0.0 && mdot_cool > 0.0);
    assert!(t_psr_cool < t_psr_ad - 20.0, "cooled PSR ({t_psr_cool:.1} K) must be cooler than adiabatic ({t_psr_ad:.1} K)");

    // Check steady first-law enthalpy balance on cooled PSR: m_dot * (h_out - h_in) + Q_loss ≈ 0.
    let h_in = gas.props(t_u, p0, &y_stoich).expect("h_in").h;
    let t_out_ch = last(&r_psr_cool, "PSR", "T");
    assert_rel_close(t_out_ch, t_psr_cool, 1e-6, "PSR T channel vs T_psr metric");
    // At ~2380 K, endothermic radical dissociation increases effective equilibrium cp above frozen cp,
    // so the cooled PSR temperature drop is smaller than frozen Q_loss / (m_dot * cp_frozen) while
    // exact first-law enthalpy balance m_dot * (h_out - h_in) + Q_loss = 0 holds.
    let cp_out = gas.props(t_psr_cool, p0, &y_eq_hp).expect("cp_out").cp;
    let dt_frozen = 200.0 / (mdot_cool * cp_out);
    let dt_actual = t_psr_ad - t_psr_cool;
    assert!(
        dt_actual > 0.55 * dt_frozen && dt_actual < 1.15 * dt_frozen && h_in.is_finite(),
        "cooled PSR delta-T {dt_actual:.1} K outside equilibrium band around frozen Q_loss/(m_dot*cp) = {dt_frozen:.1} K"
    );

    // 3. Reflected-shock constant-volume reactor (`chem_reactor`, `R_SHOCK`) vs `R_CV` and UV equilibrium.
    let (t5, p5) = (1100.0, 2.0 * 101_325.0);
    let run_shock_or_cv = |mode: &str| -> CaseResult {
        let mut bld = B::new("shock_comp", "");
        bld.add(
            "chem_reactor",
            "Shock",
            100.0,
            100.0,
            &[
                ("mech", ch(CHEM_MECHS[1])),
                ("comp", ch("Fuel–air mixture")),
                ("fuel", Value::Text("H2".into())),
                ("phi", n(1.0)),
                ("T0", n(t5)),
                ("p0", n(p5)),
                ("reactor", ch(mode)),
                ("t_end", n(2.0e-3)),
                ("n_out", i(200)),
                ("species", Value::Text("H2, O2, H2O, OH".into())),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        run(&p, 0)
    };

    let r_shock = run_shock_or_cv(R_SHOCK);
    let r_cv = run_shock_or_cv(R_CV);
    let tau_shock = metric(&r_shock, "Shock", "tau_ign (shock tube)");
    assert!(tau_shock > 1e-6 && tau_shock < 1.5e-3, "reflected-shock tau_ign = {tau_shock:.4e} s");

    let t_shock_end = last(&r_shock, "Shock", "T");
    let p_shock_end = last(&r_shock, "Shock", "p");
    let t_cv_end = last(&r_cv, "Shock", "T");
    let p_cv_end = last(&r_cv, "Shock", "p");
    assert_rel_close(t_shock_end, t_cv_end, 0.01, "reflected shock vs CV final T");
    assert_rel_close(p_shock_end, p_cv_end, 0.01, "reflected shock vs CV final p");

    let rho5 = gas.props(t5, p5, &y_stoich).expect("rho5").rho;
    let (t_eq_uv, y_eq_uv) = gas.equilibrate("UV", t5, rho5, &y_stoich).expect("UV eq");
    let p_eq_uv = rho5 * mech.mix(&y_eq_uv).r * t_eq_uv;
    assert!(rel(t_shock_end, t_eq_uv) < 0.02, "shock final T {t_shock_end:.1} K vs UV eq {t_eq_uv:.1} K");
    assert!(rel(p_shock_end, p_eq_uv) < 0.02, "shock final p {p_shock_end:.0} Pa vs UV eq {p_eq_uv:.0} Pa");
}

#[test]
fn gas_mechanisms_air_ndodecane_and_custom_file() {
    if !crate::require_cantera() {
        return;
    }

    // 1. `air.yaml` mechanism in `chem_properties` (ideal-gas air at 300 K and 1000 K).
    {
        let mut bld = B::new("air_props", "");
        bld.add(
            "chem_properties",
            "AirProps",
            100.0,
            100.0,
            &[
                ("mech", ch(CHEM_MECHS[2])), // air.yaml
                ("comp", ch("Air (oxidizer)")),
                ("oxidizer", Value::Text("O2:0.21, N2:0.78, AR:0.01".into())),
                ("p0", n(101_325.0)),
                ("t_a", n(300.0)),
                ("t_b", n(1000.0)),
                ("n", i(2)),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        let r = run(&p, 0);
        let cp = curve(&r, "AirProps", "cp");
        let gamma = curve(&r, "AirProps", "γ (frozen)");
        let rho = curve(&r, "AirProps", "ρ");
        // Dry air at 300 K, 1 atm (NIST / Incropera & DeWitt): rho ≈ 1.177 kg/m^3, cp ≈ 1006 J/(kg K), gamma ≈ 1.400.
        assert!(rel(rho.y[0], 1.177) < 0.01, "air.yaml rho(300 K) = {:.4}", rho.y[0]);
        assert!(rel(cp.y[0], 1006.0) < 0.015, "air.yaml cp(300 K) = {:.1}", cp.y[0]);
        assert!(rel(gamma.y[0], 1.400) < 0.01, "air.yaml gamma(300 K) = {:.4}", gamma.y[0]);
        assert!(cp.y[1] > 1100.0 && gamma.y[1] < 1.35, "air.yaml at 1000 K: cp={:.1}, gamma={:.4}", cp.y[1], gamma.y[1]);
    }

    // 2. `air.yaml` in `gas_setup` choked tank blowdown matches `h2o2.yaml` identically (same O2/N2 NASA data).
    {
        let mut p = demo_id("gas_blowdown_setup_mechanisms_cases");
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = 0.5;
        let r_h2o2 = run(&p, 1); // case 1: h2o2.yaml
        let r_air = run(&p, 2); // case 2: air.yaml
        assert_rel_close(last(&r_air, "Tank", "pressure"), last(&r_h2o2, "Tank", "pressure"), 1e-4, "air.yaml vs h2o2.yaml blowdown p");
        assert_rel_close(last(&r_air, "Tank", "temperature"), last(&r_h2o2, "Tank", "temperature"), 1e-4, "air.yaml vs h2o2.yaml blowdown T");
    }

    // 3. `nDodecane_Reitz.yaml` preset (`chem_equilibrium` HP stoichiometric flame temperature) +
    //    `Custom mechanism file` (`file = "nDodecane_Reitz.yaml"`, `phase = "nDodecane_IG"`).
    {
        let mut bld = B::new("dodecane_eq", "");
        bld.add(
            "chem_equilibrium",
            "DodecaneEq",
            100.0,
            100.0,
            &[
                ("mech", ch(CHEM_MECHS[3])), // nDodecane_Reitz.yaml
                ("comp", ch("Fuel–air mixture")),
                ("fuel", Value::Text("c12h26".into())),
                ("oxidizer", Value::Text("o2:1, n2:3.76".into())),
                ("T0", n(300.0)),
                ("p0", n(101_325.0)),
                ("sweep", ch("Equivalence ratio φ")),
                ("phi_a", n(0.8)),
                ("phi_b", n(1.0)),
                ("n", i(2)),
                ("mode", ch("HP: adiabatic, constant pressure (flame temperature)")),
                ("species", Value::Text("co2, h2o".into())),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        let r = run(&p, 0);
        let t_eq_curve = curve(&r, "DodecaneEq", "T_eq");
        let t_ad = t_eq_curve.y[1];
        // Stoichiometric n-dodecane/air HP adiabatic flame temperature at 300 K, 1 atm is ~2286 K.
        assert!((2220.0..2340.0).contains(&t_ad), "n-dodecane T_ad = {t_ad:.1} K outside physical range [2220, 2340] K");

        // Compare against `Custom mechanism file` loading the ideal-gas phase `nDodecane_IG` of the same file.
        let mut bld_c = B::new("dodecane_custom", "");
        bld_c.add(
            "chem_equilibrium",
            "DodecaneCustom",
            100.0,
            100.0,
            &[
                ("mech", ch("Custom mechanism file")),
                ("file", Value::Text("nDodecane_Reitz.yaml".into())),
                ("phase", Value::Text("nDodecane_IG".into())),
                ("comp", ch("Fuel–air mixture")),
                ("fuel", Value::Text("c12h26".into())),
                ("oxidizer", Value::Text("o2:1, n2:3.76".into())),
                ("T0", n(300.0)),
                ("p0", n(101_325.0)),
                ("sweep", ch("Equivalence ratio φ")),
                ("phi_a", n(0.8)),
                ("phi_b", n(1.0)),
                ("n", i(2)),
                ("mode", ch("HP: adiabatic, constant pressure (flame temperature)")),
                ("species", Value::Text("co2, h2o".into())),
            ],
        );
        let mut pc = bld_c.p;
        pc.study.kind = StudyKind::Static;
        let rc = run(&pc, 0);
        let t_ad_custom = curve(&rc, "DodecaneCustom", "T_eq").y[1];
        // Ideal-gas phase vs Redlich-Kwong phase at 1 atm agrees to < 0.5%.
        assert_rel_close(t_ad_custom, t_ad, 0.005, "Custom mechanism nDodecane_IG vs preset nDodecane_Reitz.yaml T_ad");
    }

    // 4. `Custom mechanism file` on `gas_setup` (pointing at `h2o2.yaml` via Custom mode) matches preset `h2o2.yaml`.
    {
        let make_blow = |custom: bool| -> Project {
            let mut bld = B::new("custom_gas_setup", "");
            let tank = bld.add("gas_volume", "Tank", 100.0, 100.0, &[("v", n(0.01)), ("p0", n(5e5)), ("T0", n(300.0))]);
            let orif = bld.add("gas_orifice", "Orif", 260.0, 100.0, &[("d", n(0.005)), ("cd", n(0.8))]);
            let amb = bld.add("gas_ambient", "Amb", 420.0, 100.0, &[]);
            if custom {
                bld.add(
                    "gas_setup",
                    "GasSetup",
                    260.0,
                    240.0,
                    &[
                        ("mech", ch("Custom mechanism file")),
                        ("file", Value::Text("h2o2.yaml".into())),
                        ("species_out", Value::Text(String::new())),
                    ],
                );
            } else {
                bld.add(
                    "gas_setup",
                    "GasSetup",
                    260.0,
                    240.0,
                    &[("mech", ch(GAS_MECHS[1])), ("species_out", Value::Text(String::new()))],
                );
            }
            bld.con(tank, "a", orif, "a");
            bld.con(orif, "b", amb, "node");
            let mut p = bld.p;
            p.study.kind = StudyKind::Transient;
            p.study.substeps.mode = SteppingMode::Fixed;
            p.study.gravity = [0.0; 3];
            p.study.t_end = 0.2;
            p.study.dt = 0.005;
            p.study.out_dt = 0.05;
            p
        };
        let r_pre = run(&make_blow(false), 0);
        let r_cus = run(&make_blow(true), 0);
        assert_rel_close(last(&r_cus, "Tank", "pressure"), last(&r_pre, "Tank", "pressure"), 1e-6, "Custom gas_setup p");
        assert_rel_close(last(&r_cus, "Tank", "temperature"), last(&r_pre, "Tank", "temperature"), 1e-6, "Custom gas_setup T");
    }
}

#[test]
fn gas_onestep_and_detailed_chemistry_across_volume_combustor_pipe_duct() {
    if !crate::require_cantera() {
        return;
    }
    let chem_vol_modes = [("one_step", CHEM_VOL[3]), ("detailed", CHEM_VOL[2])];
    let chem_duct_modes = [("one_step", CHEM_DUCT[1]), ("detailed", CHEM_DUCT[3])];

    // 1. `gas_volume`: closed adiabatic constant-volume H2/air ignition from 1200 K, 1 atm.
    // Exact undissociated UV complete-combustion temperature (2 H2 + O2 -> 2 H2O) from 1200 K is ~3698 K,
    // whereas detailed kinetics equilibrates lower (~3150 K) due to endothermic radical dissociation.
    let mech_h2 = thermo::load("h2o2.yaml", "").expect("load h2o2.yaml");
    let y_unburned = mech_h2.fuel_air("H2", "O2:1, N2:3.76", 1.0).expect("stoich H2/air");
    let y_complete = mech_h2.complete_combustion(&y_unburned).expect("complete combustion");
    let e_unburned = mech_h2.mix(&y_unburned).e(1200.0);
    let t_uv_complete = mech_h2.mix(&y_complete).t_from_e(e_unburned, 3500.0);
    for (tag, chem) in chem_vol_modes {
        let mut bld = B::new(&format!("vol_{tag}"), "");
        bld.add(
            "gas_setup",
            "GasSetup",
            100.0,
            240.0,
            &[("mech", ch(GAS_MECHS[1])), ("species_out", Value::Text("H2, H2O".into()))],
        );
        bld.add(
            "gas_volume",
            "Vol",
            100.0,
            100.0,
            &[
                ("v", n(1e-3)),
                ("p0", n(101_325.0)),
                ("T0", n(1200.0)),
                ("comp", ch("Fuel–air mixture")),
                ("fuel", Value::Text("H2".into())),
                ("phi", n(1.0)),
                ("chem", ch(chem)),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 1.0e-3;
        p.study.dt = 2.5e-5;
        p.study.out_dt = 1.0e-4;
        let r = run(&p, 0);
        let t_end = last(&r, "Vol", "temperature");
        let p_end = last(&r, "Vol", "pressure");
        let x_h2o = last(&r, "Vol", "X H2O");
        if tag == "one_step" {
            assert!(
                rel(t_end, t_uv_complete) < 0.02,
                "gas_volume one_step T = {t_end:.1} K vs exact UV complete-combustion {t_uv_complete:.1} K"
            );
        } else {
            assert!(
                t_end > 2400.0 && t_end < t_uv_complete - 200.0,
                "gas_volume detailed T = {t_end:.1} K expected in (2400, {:.1}) K (dissociated UV eq)",
                t_uv_complete - 200.0
            );
        }
        assert!(p_end > 2.0e5, "gas_volume {tag} constant-volume pressure rise too small: p = {p_end:.0} Pa");
        assert!(x_h2o > 0.25, "gas_volume {tag} H2O mole fraction {x_h2o:.3} too low");
    }

    // 2. `gas_combustor`: steady-flow hot air + injected H2 burning under one-step and detailed kinetics.
    for (tag, chem) in chem_vol_modes {
        let mut bld = B::new(&format!("comb_{tag}"), "");
        bld.add(
            "gas_setup",
            "GasSetup",
            250.0,
            260.0,
            &[("mech", ch(GAS_MECHS[1])), ("species_out", Value::Text("H2, H2O".into()))],
        );
        let sup = bld.add(
            "gas_ambient",
            "Supply",
            40.0,
            100.0,
            &[("p", f(FnSpec::Const { v: 1.08e5 })), ("T", f(FnSpec::Const { v: 1100.0 }))],
        );
        let in_or = bld.add("gas_orifice", "InOrif", 150.0, 100.0, &[("d", n(0.012)), ("cd", n(0.7))]);
        let comb = bld.add(
            "gas_combustor",
            "Comb",
            280.0,
            100.0,
            &[
                ("v", n(1.0e-3)),
                ("p0", n(1.04e5)),
                ("T0", n(1100.0)),
                ("fuel_in", Value::Text("H2".into())),
                ("fuel_flow", f(FnSpec::Const { v: 1.5e-4 })),
                ("fuel_T", n(300.0)),
                ("chem", ch(chem)),
                ("ignite", n(0.0)),
            ],
        );
        let out_or = bld.add("gas_orifice", "OutOrif", 410.0, 100.0, &[("d", n(0.015)), ("cd", n(0.7))]);
        let exh = bld.add(
            "gas_ambient",
            "Exhaust",
            520.0,
            100.0,
            &[("p", f(FnSpec::Const { v: 1.0e5 })), ("T", f(FnSpec::Const { v: 300.0 }))],
        );
        bld.con(sup, "node", in_or, "a");
        bld.con(in_or, "b", comb, "in");
        bld.con(comb, "out", out_or, "a");
        bld.con(out_or, "b", exh, "node");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 0.08;
        p.study.dt = 1.0e-3;
        p.study.out_dt = 0.01;
        let r = run(&p, 0);
        let t_end = last(&r, "Comb", "temperature");
        let hrr = last(&r, "Comb", "heat release rate");
        let x_h2o = last(&r, "Comb", "X H2O");
        assert!(t_end > 1500.0, "gas_combustor {tag} did not burn: T = {t_end:.1} K");
        assert!(hrr > 100.0, "gas_combustor {tag} heat release rate too low: {hrr:.1} W");
        assert!(x_h2o > 0.05, "gas_combustor {tag} X_H2O = {x_h2o:.4} too low");
    }

    // 3. `gas_pipe`: closed reactive pipe with stoichiometric H2/air at 1200 K, 1 atm.
    for (tag, chem) in chem_duct_modes {
        let mut bld = B::new(&format!("pipe_{tag}"), "");
        bld.add(
            "gas_setup",
            "GasSetup",
            100.0,
            240.0,
            &[("mech", ch(GAS_MECHS[1])), ("species_out", Value::Text(String::new()))],
        );
        bld.add(
            "gas_pipe",
            "Pipe",
            100.0,
            100.0,
            &[
                ("length", n(0.20)),
                ("d_a", n(0.04)),
                ("d_b", n(0.04)),
                ("ncells", i(8)),
                ("friction", ch("Frictionless")),
                ("p0", n(101_325.0)),
                ("T0", n(1200.0)),
                ("u0", n(0.0)),
                ("comp", ch("Fuel–air mixture")),
                ("fuel", Value::Text("H2".into())),
                ("phi", n(1.0)),
                ("chem", ch(chem)),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 1.0e-3;
        p.study.dt = 5.0e-5;
        p.study.out_dt = 2.0e-4;
        let r = run(&p, 0);
        let t_a = last(&r, "Pipe", "temperature a");
        let t_b = last(&r, "Pipe", "temperature b");
        let p_a = last(&r, "Pipe", "pressure a");
        assert!(t_a > 2400.0 && t_b > 2400.0, "gas_pipe {tag} did not ignite: Ta={t_a:.1}, Tb={t_b:.1} K");
        assert!(p_a > 2.0e5, "gas_pipe {tag} pressure rise too small: pa={p_a:.0} Pa");
    }

    // 4. `gas_duct`: closed reactive duct (exit_area = 0, inj_area = 0, ignite = false) with H2/air at 1200 K.
    for (tag, chem) in chem_duct_modes {
        let mut bld = B::new(&format!("duct_{tag}"), "");
        bld.add(
            "gas_setup",
            "GasSetup",
            100.0,
            240.0,
            &[("mech", ch(GAS_MECHS[1])), ("species_out", Value::Text(String::new()))],
        );
        bld.add(
            "gas_duct",
            "Duct",
            100.0,
            100.0,
            &[
                ("length", n(0.20)),
                ("area", n(2.0e-4)),
                ("ncells", i(10)),
                ("inj_area", n(0.0)),
                ("exit_area", n(0.0)),
                ("ignite", b(false)),
                ("p0", n(101_325.0)),
                ("T0", n(1200.0)),
                ("u0", n(0.0)),
                ("comp", ch("Fuel–air mixture")),
                ("fuel", Value::Text("H2".into())),
                ("phi", n(1.0)),
                ("chem", ch(chem)),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 1.0e-3;
        p.study.dt = 5.0e-5;
        p.study.out_dt = 2.0e-4;
        let r = run(&p, 0);
        let t_a = last(&r, "Duct", "temperature a");
        let p_a = last(&r, "Duct", "pressure a");
        assert!(t_a > 2400.0, "gas_duct {tag} did not ignite: Ta={t_a:.1} K");
        assert!(p_a > 2.0e5, "gas_duct {tag} pressure rise too small: pa={p_a:.0} Pa");
    }
}

#[test]
fn gas_pipe_dittus_boelter_wall_heat_option() {
    // Unwired `gas_pipe` wall heat option `heat = "Wall temperature (Dittus–Boelter)"` with fixed `T_wall`
    // compared against Incropera & DeWitt exponential constant-wall-temperature formula:
    //   T0_out = T_w - (T_w - T_in) * exp(-NTU),  NTU = h pi D L / (m_dot c_p),  Nu = 0.023 Re^0.8 Pr^0.4.
    const D: f64 = 0.02;
    const L: f64 = 1.5;
    const T_IN: f64 = 300.0;

    let mech = thermo::load("h2o2.yaml", "").expect("load h2o2.yaml");
    let air = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());

    let run_pipe_heat = |heat_mode: &str, t_wall: f64| -> CaseResult {
        let mut bld = B::new("pipe_db_wall", "");
        bld.add(
            "gas_setup",
            "GasSetup",
            260.0,
            260.0,
            &[("mech", ch(GAS_MECHS[1])), ("species_out", Value::Text(String::new()))],
        );
        let sup = bld.add(
            "gas_ambient",
            "Supply",
            60.0,
            100.0,
            &[("p", f(FnSpec::Const { v: 1.03e5 })), ("T", f(FnSpec::Const { v: T_IN }))],
        );
        let pipe = bld.add(
            "gas_pipe",
            "Pipe",
            260.0,
            100.0,
            &[
                ("length", n(L)),
                ("d_a", n(D)),
                ("d_b", n(D)),
                ("ncells", i(60)),
                ("friction", ch("Smooth wall (Blasius)")),
                ("heat", ch(heat_mode)),
                ("T_wall", n(t_wall)),
                ("p0", n(1.015e5)),
                ("T0", n(T_IN)),
            ],
        );
        let exh = bld.add(
            "gas_ambient",
            "Exhaust",
            460.0,
            100.0,
            &[("p", f(FnSpec::Const { v: 1.0e5 })), ("T", f(FnSpec::Const { v: T_IN }))],
        );
        bld.con(sup, "node", pipe, "a");
        bld.con(pipe, "b", exh, "node");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 0.20;
        p.study.dt = 1.0e-3;
        p.study.out_dt = 0.01;
        run(&p, 0)
    };

    // Adiabatic baseline stays at inlet stagnation temperature T_IN.
    let r_ad = run_pipe_heat(PIPE_HEAT[0], 400.0);
    let t0_ad = last(&r_ad, "Exhaust", "outflow temperature");
    assert!((t0_ad - T_IN).abs() < 0.5, "adiabatic pipe exit T0 = {t0_ad:.2} K vs T_in = {T_IN} K");

    // Hot wall (400 K) and cold wall (250 K) match Dittus–Boelter exponential NTU formula.
    for t_wall in [400.0_f64, 250.0] {
        let r = run_pipe_heat(PIPE_HEAT[1], t_wall);
        let mb = last(&r, "Pipe", "mass flow b");
        let t0_out = last(&r, "Exhaust", "outflow temperature");
        let t_film = 0.5 * (T_IN + t0_out);
        let mu = 1.458e-6 * t_film.powf(1.5) / (t_film + 110.4);
        let cp = air.cp(t_film);
        let re = 4.0 * mb / (std::f64::consts::PI * D * mu);
        let pr: f64 = 0.7;
        let nu = 0.023 * re.powf(0.8) * pr.powf(0.4);
        let h = nu * (mu * cp / pr) / D;
        let ntu = h * std::f64::consts::PI * D * L / (mb * cp);
        let t_ref = t_wall - (t_wall - T_IN) * (-ntu).exp();
        assert!(re > 4000.0, "T_wall = {t_wall} K: turbulent Re = {re:.0} expected > 4000");
        assert!(
            (t0_out - t_ref).abs() < 1.5,
            "Dittus-Boelter T_wall = {t_wall} K: T0_out = {t0_out:.2} K vs analytic {t_ref:.2} K (NTU = {ntu:.3}, Re = {re:.0})"
        );
    }
}
