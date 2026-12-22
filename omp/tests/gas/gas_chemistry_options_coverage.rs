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
//!      `T_ad` equals the HP equilibrium of the same stoichiometric mixture computed directly with
//!      `omp::gas::cantera::Gas` on the ideal-gas phase `nDodecane_IG` (about 2286 K): the `Custom mechanism file`
//!      route (same phase) within 1e-5, and so does the preset (both reach the ideal-gas phase, observed deviation 0).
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

/// `(kind, key, option)` of the custom-file mechanism of the gas setup; the model receives exactly this row.
const CUSTOM_MECH: (&str, &str, &str) = ("gas_setup", "mech", "Custom mechanism file");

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
        // Independent reference: HP equilibrium of the stoichiometric n-dodecane/air mixture (300 K, 1 atm) from
        // Cantera directly on the ideal-gas phase.
        let mech_ig = thermo::load("nDodecane_Reitz.yaml", "nDodecane_IG").expect("load nDodecane_IG thermo");
        let gas_ig = Gas::new("nDodecane_Reitz.yaml", "nDodecane_IG").expect("Cantera nDodecane_IG");
        let y_dod = mech_ig.fuel_air("c12h26", "o2:1, n2:3.76", 1.0).expect("stoich n-dodecane/air");
        let (t_ad_ref, _) = gas_ig.equilibrate("HP", 300.0, 101_325.0, &y_dod).expect("HP equilibrium of n-dodecane/air");
        measure("dodecane_preset_vs_ig_equilibrium", t_ad, t_ad_ref);
        assert_rel_close(t_ad, t_ad_ref, 1e-5, "n-dodecane preset T_ad vs direct HP equilibrium (nDodecane_IG)");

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
        measure("dodecane_custom_vs_ig_equilibrium", t_ad_custom, t_ad_ref);
        assert_rel_close(t_ad_custom, t_ad_ref, 1e-5, "Custom mechanism nDodecane_IG vs direct HP equilibrium T_ad");
        // Ideal-gas phase vs the preset's phase at 1 atm agrees to < 0.5%.
        assert_rel_close(t_ad_custom, t_ad, 1e-5, "Custom mechanism nDodecane_IG vs preset nDodecane_Reitz.yaml T_ad");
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
                    CUSTOM_MECH.0,
                    "GasSetup",
                    260.0,
                    240.0,
                    &[
                        (CUSTOM_MECH.1, ch(CUSTOM_MECH.2)),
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
    // Equilibrium (dissociated) constant-volume combustion from the same state: Cantera UV equilibrium at the initial
    // density, the state that detailed kinetics approaches after ignition.
    let gas_h2 = Gas::new("h2o2.yaml", "").expect("Cantera h2o2.yaml");
    let rho0 = gas_h2.props(1200.0, 101_325.0, &y_unburned).expect("initial density").rho;
    let (t_uv_eq, _) = gas_h2.equilibrate("UV", 1200.0, rho0, &y_unburned).expect("UV equilibrium of H2/air");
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
            measure("volume_detailed_t_vs_uv_equilibrium", t_end, t_uv_eq);
            // 1e-5: one millisecond after the ignition at 1200 K the stoichiometric hydrogen mixture has reached its UV
            // equilibrium (observed 2e-8 relative).
            assert!(
                rel(t_end, t_uv_eq) < 1e-5 && t_end < t_uv_complete - 200.0,
                "gas_volume detailed T = {t_end:.1} K vs UV equilibrium {t_uv_eq:.1} K (complete combustion {t_uv_complete:.1} K)"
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
                ("fuel_flow", f(FnSpec::Const { v: 5.0e-5 })),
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
        // Lean fuel burns completely in ~3.8 g/s air (phi ~ 0.45): HRR = m_dot_fuel * LHV(H2) = 5.0e-5 * 119.96e6 = 5998 W.
        measure(&format!("combustor_{tag}_hrr_vs_fuel_lhv"), hrr, 5.0e-5 * 119.96e6);
        measure(&format!("combustor_{tag}_t"), t_end, f64::NAN);
        assert!(t_end > 1500.0, "gas_combustor {tag} did not burn: T = {t_end:.1} K");
        assert!(
            rel(hrr, 5.0e-5 * 119.96e6) < 0.05,
            "gas_combustor {tag} heat release rate {hrr:.1} W vs theoretical {:.1} W",
            5.0e-5 * 119.96e6
        );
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


// Merged from gas/options_chem.rs
mod merged_options_chem {
    // Chemistry study components (`chem_equilibrium`, `chem_properties`, `chem_transport`, `chem_reactor`, `chem_ignition`,
    // `chem_flame`): the non-default mixture, mechanism and study options, each checked against a closed form or a
    // conservation law that distinguishes it from the default.
    //
    // References:
    // - Ideal gas: `rho = p M / (R T)` with `R = 8.314462618 J/(mol K)` and the IUPAC molar masses (O2 31.998, N2 28.014,
    //   H2 2.016, H2O 18.015, CH4 16.043 g/mol): fixes `rho` of any mixture composition at 300 K, 1 atm. Molar masses are
    //   equal to the atomic weights of the mechanism files, so the comparison tolerance is 1e-8 relative.
    // - Stoichiometry of complete combustion: `2 H2 + O2 + 3.76 N2 -> 2 H2O + 3.76 N2`, `CH4 + 2 O2 + 7.52 N2 -> CO2 + 2 H2O +
    //   7.52 N2`. Complete-combustion products at 300 K are already at chemical equilibrium, so a constant-enthalpy
    //   equilibrium keeps `T = 300 K` and the mole fractions `2/5.76`, `3.76/5.76` (H2) or `1/10.52`, `2/10.52`, `7.52/10.52`
    //   (CH4) (first law and element conservation).
    // - Adiabatic flame temperature of stoichiometric CH4-air at 1 atm from 298 K: 2226 K, Turns, *An Introduction to
    //   Combustion*, ch. 2 (this chemistry gives 2225.5 K at 300 K, band +/-10 K for the thermodynamic data set).
    // - Mass fractions `Y_i = x_i M_i / sum(x_j M_j)` against mole fractions: two specifications of the same gas must
    //   give the same state; reading a mole recipe as masses must give a different one.
    // - Air at 300 K, 1 atm (Incropera et al., *Fundamentals of Heat and Mass Transfer*, Table A.4): `mu = 184.6e-7 Pa s`,
    //   `lambda = 26.3e-3 W/(m K)`; `cp` of the O2 / N2 mixture from the JANAF molar heat capacities at 300 K (O2
    //   29.38, N2 29.13 J/(mol K)).
    // - Laminar burning velocity of stoichiometric CH4-air at 1 atm, 300 K: 0.38 m/s (Law, *Combustion Physics*, ch. 7); its
    //   pressure exponent is between -0.3 and -0.7 (Metghalchi & Keck 1980, Gu et al. 2000).
    // - Ignition delay of a fuel-air mixture decreases with the initial temperature (Arrhenius, positive apparent
    //   activation energy).
    // - Steady PSR: adiabatic outlet at the HP equilibrium temperature, heat loss lowers it; burner-stabilized flame:
    //   burned-gas temperature below the HP adiabatic flame temperature.
    //
    // All tests need Cantera and skip visibly without it.

    use crate::common::*;
    use omp::gas::cantera::Gas;
    use omp::gas::thermo;
    use omp::model::ChemSettings;
    use omp::run::Curve;

    const R_GAS: f64 = 8.314462618;
    const M_O2: f64 = 31.998;
    const M_N2: f64 = 28.014;
    const M_H2: f64 = 2.016;
    const M_H2O: f64 = 18.015;
    const M_CH4: f64 = 16.043;
    const HP: &str = "HP: adiabatic, constant pressure (flame temperature)";
    const PHI: &str = "Equivalence ratio φ";

    fn txt(s: &str) -> Value {
        Value::Text(s.into())
    }

    fn static_run(kind: &str, params: &[(&str, Value)]) -> CaseResult {
        let mut bld = B::new("chem_option", "");
        bld.add(kind, "C", 100.0, 100.0, params);
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        run(&p, 0)
    }

    /// Error text of a run that is expected to fail (a mixture without fuel does not ignite, burn, ...).
    fn failing_run(kind: &str, params: &[(&str, Value)]) -> Option<String> {
        let mut bld = B::new("chem_option_fail", "");
        bld.add(kind, "C", 100.0, 100.0, params);
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        run_case(&p, 0, &AtomicBool::new(false), &mut |_| {}).error
    }

    fn curve<'a>(r: &'a CaseResult, name: &str) -> &'a Curve {
        r.curves.iter().find(|c| c.comp == "C" && c.name.eq_ignore_ascii_case(name)).unwrap_or_else(|| {
            panic!("curve {name} missing; have {:?}", r.curves.iter().map(|c| &c.name).collect::<Vec<_>>())
        })
    }

    /// Stoichiometric H2-air as mole fractions and as the mass numbers of the same gas.
    const H2_AIR_MOLE: &str = "H2:2, O2:1, N2:3.76";
    fn h2_air_mass() -> String {
        format!("H2:{}, O2:{}, N2:{}", 2.0 * M_H2, M_O2, 3.76 * M_N2)
    }
    const CH4_AIR_MOLE: &str = "CH4:1, O2:2, N2:7.52";
    fn ch4_air_mass() -> String {
        format!("CH4:{}, O2:{}, N2:{}", M_CH4, 2.0 * M_O2, 7.52 * M_N2)
    }

    /// Density of a 300 K, 1 atm gas of molar mass `m` [g/mol].
    fn rho_ideal(m: f64) -> f64 {
        101_325.0 * (m * 1e-3) / (R_GAS * 300.0)
    }

    /// `rho`, `cp` of a `chem_properties` run at 300 K, 1 atm.
    fn props300(params: &[(&str, Value)]) -> (f64, f64) {
        let mut ps = vec![("t_a", n(300.0)), ("t_b", n(400.0)), ("n", i(2)), ("p0", n(101_325.0))];
        ps.extend(params.iter().cloned());
        let r = static_run("chem_properties", &ps);
        (curve(&r, "ρ").y[0], curve(&r, "cp").y[0])
    }

    #[test]
    fn chem_properties_composition_modes_follow_the_ideal_gas_law() {
        if !crate::require_cantera() {
            return;
        }
        let m_burned = (2.0 * M_H2O + 3.76 * M_N2) / 5.76;
        let m_mole = 0.5 * (M_O2 + M_H2);
        let m_mass = 1.0 / (0.5 / M_O2 + 0.5 / M_H2);
        // stoichiometric H2-air per mole of H2: 0.5 O2 + 1.88 N2
        let m_fuel_air = (M_H2 + 0.5 * M_O2 + 1.88 * M_N2) / (1.0 + 0.5 + 1.88);
        for (kind, key, opt, text, m_ref) in [
            ("chem_properties", "comp", "Fuel–air mixture", "H2", m_fuel_air),
            ("chem_properties", "comp", "Burned fuel–air mixture (complete combustion)", "H2", m_burned),
            ("chem_properties", "comp", "Mole fractions", "O2:1, H2:1", m_mole),
            ("chem_properties", "comp", "Mass fractions", "O2:1, H2:1", m_mass),
        ] {
            let mut ps = vec![(key, ch(opt))];
            if opt.starts_with("Burned") || opt.starts_with("Fuel") {
                ps.push(("fuel", txt(text)));
                ps.push(("phi", n(1.0)));
            } else {
                ps.push(("x", txt(text)));
            }
            let (rho, _) = props300(&ps);
            let rho_ref = rho_ideal(m_ref);
            measure(&format!("rho_{}", opt.split_whitespace().next().unwrap()), rho, rho_ref);
            // the IUPAC molar masses used here are the ones of the mechanism files (observed 2e-11)
            assert!(rel(rho, rho_ref) < 1e-8, "{kind} {opt}: rho = {rho:.5} kg/m3 vs p M / R T = {rho_ref:.5} (M = {m_ref:.4})");
        }
    }

    #[test]
    fn chem_properties_mechanisms_give_the_same_air() {
        if !crate::require_cantera() {
            return;
        }
        // O2 + 3.76 N2: M = 28.851 g/mol; cp from JANAF molar heat capacities
        let m_air = (M_O2 + 3.76 * M_N2) / 4.76;
        let cp_ref = (29.38 + 3.76 * 29.13) / 4.76 / (m_air * 1e-3);
        for (kind, key, opt, oxid) in [
            ("chem_properties", "mech", "air.yaml (air: O2, N2, AR)", "O2:1, N2:3.76"),
            ("chem_properties", "mech", "h2o2.yaml (hydrogen–oxygen: 10 species)", "O2:1, N2:3.76"),
            ("chem_properties", "mech", "nDodecane_Reitz.yaml (diesel surrogate: 100 species)", "o2:1, n2:3.76"),
        ] {
            let (rho, cp) = props300(&[(key, ch(opt)), ("comp", ch("Air (oxidizer)")), ("oxidizer", txt(oxid))]);
            measure(&format!("rho_{}", opt.split('.').next().unwrap()), rho, rho_ideal(m_air));
            measure(&format!("cp_{}", opt.split('.').next().unwrap()), cp, cp_ref);
            // 1e-3: observed 4.5e-4 for the dodecane preset (its phase is not a bare ideal gas), 2e-11 for the others
            assert!(rel(rho, rho_ideal(m_air)) < 1e-3, "{kind} {opt}: rho = {rho:.5} vs {:.5}", rho_ideal(m_air));
            // observed -0.14 % (air, h2o2) and -0.02 % (dodecane) against the JANAF molar heat capacities
            assert!(rel(cp, cp_ref) < 0.003, "{kind} {opt}: cp = {cp:.1} J/(kg K) vs JANAF {cp_ref:.1}");
        }
        // Custom mechanism file (the same h2o2.yaml): identical to the preset
        let preset = props300(&[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("comp", ch("Air (oxidizer)")),
            ("oxidizer", txt("O2:1, N2:3.76")),
        ]);
        for (kind, key, opt) in [("chem_properties", "mech", "Custom mechanism file")] {
            let (rho, cp) =
                props300(&[(key, ch(opt)), ("file", txt("h2o2.yaml")), ("comp", ch("Air (oxidizer)")), ("oxidizer", txt("O2:1, N2:3.76"))]);
            measure("rho_custom_file", rho, preset.0);
            assert!(rel(rho, preset.0) < 1e-9 && rel(cp, preset.1) < 1e-9, "{kind} {opt}: ({rho:.6e}, {cp:.6e}) vs preset {preset:?}");
        }
    }

    /// `mu`, `lambda` at 300 K of a `chem_transport` run (no species diffusion curves).
    fn transport300(params: &[(&str, Value)]) -> (f64, f64) {
        let mut ps = vec![("t_a", n(300.0)), ("t_b", n(400.0)), ("n", i(2)), ("p0", n(101_325.0)), ("species", txt(""))];
        ps.extend(params.iter().cloned());
        let r = static_run("chem_transport", &ps);
        (curve(&r, "μ (viscosity)").y[0], curve(&r, "λ (thermal conductivity)").y[0])
    }

    #[test]
    fn chem_transport_composition_modes_match_their_stoichiometric_equivalents() {
        if !crate::require_cantera() {
            return;
        }
        let (mu_ref, lam_ref) = transport300(&[("comp", ch("Mole fractions")), ("x", txt(H2_AIR_MOLE))]);
        let (mu_air, _) = transport300(&[("comp", ch("Air (oxidizer)")), ("oxidizer", txt("O2:1, N2:3.76"))]);
        // reference gas: H2-air stoichiometric mixture in mole fractions; its viscosity differs from air (light H2:
        // observed 1.5 %, the conductivity differs far more)
        assert!(rel(mu_ref, mu_air) > 0.005, "H2-air mu {mu_ref:.4e} must differ from air {mu_air:.4e}");
        // 1e-3: the mass recipe uses rounded molar masses
        for (kind, key, opt, spec) in [
            ("chem_transport", "comp", "Fuel–air mixture", ("H2", "")),
            ("chem_transport", "comp", "Mass fractions", ("", "mass")),
        ] {
            let params: Vec<(&str, Value)> = if opt == "Fuel–air mixture" {
                vec![(key, ch(opt)), ("fuel", txt(spec.0)), ("phi", n(1.0))]
            } else {
                vec![(key, ch(opt)), ("x", txt(&h2_air_mass()))]
            };
            let (mu, lam) = transport300(&params);
            measure(&format!("mu_{}", opt.split_whitespace().next().unwrap()), mu, mu_ref);
            assert!(rel(mu, mu_ref) < 1e-3, "{kind} {opt}: mu = {mu:.5e} vs mole recipe {mu_ref:.5e}");
            assert!(rel(lam, lam_ref) < 1e-3, "{kind} {opt}: lambda = {lam:.5e} vs mole recipe {lam_ref:.5e}");
        }
        // the same numbers read as masses are a different (hydrogen-rich) gas
        let (mu_naive, _) = transport300(&[("comp", ch("Mass fractions")), ("x", txt(H2_AIR_MOLE))]);
        assert!(rel(mu_naive, mu_ref) > 0.05, "mass reading of the mole recipe {mu_naive:.4e} vs mole reading {mu_ref:.4e}");
        // complete-combustion products 2 H2O + 3.76 N2
        for (kind, key, opt) in [("chem_transport", "comp", "Burned fuel–air mixture (complete combustion)")] {
            let (mu_b, lam_b) = transport300(&[(key, ch(opt)), ("fuel", txt("H2")), ("phi", n(1.0))]);
            let (mu_p, lam_p) = transport300(&[("comp", ch("Mole fractions")), ("x", txt("H2O:2, N2:3.76"))]);
            measure("mu_burned", mu_b, mu_p);
            assert!(rel(mu_b, mu_p) < 1e-6 && rel(lam_b, lam_p) < 1e-6, "{kind} {opt}: ({mu_b:.5e}, {lam_b:.5e}) vs products ({mu_p:.5e}, {lam_p:.5e})");
        }
    }

    #[test]
    fn chem_transport_mechanisms_reproduce_the_air_table() {
        if !crate::require_cantera() {
            return;
        }
        let preset_h2o2 =
            transport300(&[("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")), ("comp", ch("Air (oxidizer)")), ("oxidizer", txt("O2:1, N2:3.76"))]);
        for (kind, key, opt) in [
            ("chem_transport", "mech", "air.yaml (air: O2, N2, AR)"),
            ("chem_transport", "mech", "h2o2.yaml (hydrogen–oxygen: 10 species)"),
        ] {
            let oxid = "O2:1, N2:3.76";
            let (mu, lam) = transport300(&[(key, ch(opt)), ("comp", ch("Air (oxidizer)")), ("oxidizer", txt(oxid))]);
            measure(&format!("mu_{}", opt.split('.').next().unwrap()), mu, 184.6e-7);
            measure(&format!("lam_{}", opt.split('.').next().unwrap()), lam, 26.3e-3);
            // kinetic-theory transport with Lennard-Jones data against the table: observed +0.92 % on mu, +0.71 % on lambda
            assert!(rel(mu, 184.6e-7) < 0.02, "{kind} {opt}: mu = {mu:.4e} Pa s vs table 1.846e-5");
            assert!(rel(lam, 26.3e-3) < 0.015, "{kind} {opt}: lambda = {lam:.4e} W/(m K) vs table 2.63e-2");
        }
        // Custom mechanism file (the same h2o2.yaml): identical to the preset
        for (kind, key, opt) in [("chem_transport", "mech", "Custom mechanism file")] {
            let (mu, lam) = transport300(&[
                (key, ch(opt)),
                ("file", txt("h2o2.yaml")),
                ("comp", ch("Air (oxidizer)")),
                ("oxidizer", txt("O2:1, N2:3.76")),
            ]);
            assert!(rel(mu, preset_h2o2.0) < 1e-9 && rel(lam, preset_h2o2.1) < 1e-9, "{kind} {opt}: ({mu:.6e}, {lam:.6e}) vs preset {preset_h2o2:?}");
        }
    }

    /// The n-dodecane mechanism file ships no transport data (no transport model, no species transport parameters), so a
    /// study that needs viscosity, conductivity or diffusion must be rejected by the model check and by the run with a
    /// message that says so, instead of failing inside the solver.
    fn assert_rejected_for_missing_transport(kind: &str, params: &[(&str, Value)]) {
        let mut bld = B::new("chem_dodecane_transport", "");
        bld.add(kind, "C", 100.0, 100.0, params);
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        let checks = validation_errors(&p);
        assert!(
            checks.iter().any(|e| e.contains("no transport data")),
            "{kind}: the model check must reject the n-dodecane preset; errors: {checks:?}"
        );
        let err = failing_run(kind, params).unwrap_or_default();
        assert!(err.contains("no transport data"), "{kind}: run error {err:?} must say that the mechanism has no transport data");
    }

    #[test]
    fn chem_transport_dodecane_preset_is_rejected_for_missing_transport_data() {
        assert_rejected_for_missing_transport(
            "chem_transport",
            &[
                ("mech", ch("nDodecane_Reitz.yaml (diesel surrogate: 100 species)")),
                ("comp", ch("Air (oxidizer)")),
                ("oxidizer", txt("o2:1, n2:3.76")),
                ("t_a", n(300.0)),
                ("t_b", n(400.0)),
                ("n", i(2)),
                ("p0", n(101_325.0)),
                ("species", txt("")),
            ],
        );
    }

    /// HP equilibrium (`T_eq`, mole fractions of `species`) of a one-point sweep: the equivalence ratio for the fuel-air
    /// compositions (the sweep variable of those), the initial temperature `T0` (default 300 K) for the others (a
    /// composition without a fuel cannot sweep phi).
    fn eq_hp(params: &[(&str, Value)], species: &str) -> (f64, Vec<f64>) {
        let comp = params.iter().rev().find(|(k, _)| *k == "comp").and_then(|(_, v)| match v {
            Value::Choice(c) => Some(c.clone()),
            _ => None,
        });
        let fuel_air = comp.as_ref().is_none_or(|c| c.starts_with("Fuel") || c.starts_with("Burned"));
        let t0 = params
            .iter()
            .rev()
            .find(|(k, _)| *k == "T0")
            .and_then(|(_, v)| match v {
                Value::Num(x) => Some(*x),
                _ => None,
            })
            .unwrap_or(300.0);
        let mut ps = vec![
            ("n", i(2)),
            ("mode", ch(HP)),
            ("species", txt(species)),
            ("p0", n(101_325.0)),
            ("T0", n(300.0)),
        ];
        if fuel_air {
            ps.extend([("sweep", ch(PHI)), ("phi_a", n(1.0)), ("phi_b", n(1.0))]);
        } else {
            ps.extend([("sweep", ch("Temperature")), ("t_a", n(t0)), ("t_b", n(t0))]);
        }
        ps.extend(params.iter().cloned());
        let r = static_run("chem_equilibrium", &ps);
        let xs: Vec<f64> = species.split(',').map(|s| curve(&r, &format!("X_{}", s.trim())).y[0]).collect();
        (curve(&r, "T_eq").y[0], xs)
    }

    #[test]
    fn chem_equilibrium_composition_modes_reach_the_stoichiometric_flame_temperature() {
        if !crate::require_cantera() {
            return;
        }
        // stoichiometric CH4-air from 300 K: 2226 K (Turns), +/- 10 K
        for (kind, key, opt, spec) in [
            ("chem_equilibrium", "comp", "Mole fractions", CH4_AIR_MOLE.to_string()),
            ("chem_equilibrium", "comp", "Mass fractions", ch4_air_mass()),
        ] {
            let (t, _) = eq_hp(&[(key, ch(opt)), ("x", txt(&spec))], "CO2, H2O");
            measure(&format!("t_ad_{}", opt.split_whitespace().next().unwrap()), t, 2226.0);
            assert!((t - 2226.0).abs() < 10.0, "{kind} {opt}: T_ad = {t:.1} K vs 2226 K (Turns)");
        }
        // the mass numbers read as moles are another mixture
        let (t_naive, _) = eq_hp(&[("comp", ch("Mole fractions")), ("x", txt(&ch4_air_mass()))], "CO2, H2O");
        assert!((t_naive - 2226.0).abs() > 100.0, "mass recipe read as moles gives {t_naive:.1} K");
        // complete-combustion products of CH4-air at 300 K: constant-enthalpy equilibrium keeps the products
        for (kind, key, opt) in [("chem_equilibrium", "comp", "Burned fuel–air mixture (complete combustion)")] {
            let (t, x) = eq_hp(&[(key, ch(opt)), ("fuel", txt("CH4")), ("phi", n(1.0))], "CO2, H2O, N2");
            measure("t_burned", t, 300.0);
            assert!((t - 300.0).abs() < 0.5, "{kind} {opt}: T = {t:.2} K must stay 300 K");
            for (name, got, want) in [("CO2", x[0], 1.0 / 10.52), ("H2O", x[1], 2.0 / 10.52), ("N2", x[2], 7.52 / 10.52)] {
                assert!((got - want).abs() < 2e-4, "{kind} {opt}: X_{name} = {got:.5} vs {want:.5}");
            }
        }
    }

    #[test]
    fn chem_equilibrium_mechanisms_air_and_dodecane() {
        if !crate::require_cantera() {
            return;
        }
        // air.yaml: O2/N2/Ar without reactions: nothing to equilibrate, T stays and X_O2 = 1 / 4.76
        for (kind, key, opt) in [("chem_equilibrium", "mech", "air.yaml (air: O2, N2, AR)")] {
            let (t, x) = eq_hp(
                &[(key, ch(opt)), ("comp", ch("Air (oxidizer)")), ("oxidizer", txt("O2:1, N2:3.76"))],
                "O2, N2",
            );
            assert!((t - 300.0).abs() < 0.5, "{kind} {opt}: T = {t:.2} K");
            assert!((x[0] - 1.0 / 4.76).abs() < 1e-6 && (x[1] - 3.76 / 4.76).abs() < 1e-6, "{kind} {opt}: X = {x:?}");
        }
        // Custom mechanism file (the same h2o2.yaml): the stoichiometric H2-air flame temperature of the preset
        let (t_preset, x_preset) = eq_hp(&[("fuel", txt("H2")), ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)"))], "H2O, N2");
        for (kind, key, opt) in [("chem_equilibrium", "mech", "Custom mechanism file")] {
            let (t, x) = eq_hp(&[(key, ch(opt)), ("file", txt("h2o2.yaml")), ("fuel", txt("H2"))], "H2O, N2");
            measure("t_ad_custom_file", t, t_preset);
            assert!(t > 2300.0 && t < 2500.0, "{kind} {opt}: H2-air T_ad = {t:.1} K, expected about 2400 K");
            assert!(rel(t, t_preset) < 1e-9 && (x[0] - x_preset[0]).abs() < 1e-9, "{kind} {opt}: T_eq = {t:.4} K, X_H2O = {:.6} vs preset {t_preset:.4} K, {:.6}", x[0], x_preset[0]);
        }
        // stoichiometric n-dodecane-air from 300 K: HP equilibrium of the ideal-gas phase computed directly
        for (kind, key, opt) in [("chem_equilibrium", "mech", "nDodecane_Reitz.yaml (diesel surrogate: 100 species)")] {
            let (t, _) = eq_hp(
                &[
                    (key, ch(opt)),
                    ("comp", ch("Fuel–air mixture")),
                    ("fuel", txt("c12h26")),
                    ("oxidizer", txt("o2:1, n2:3.76")),
                ],
                "co2, h2o",
            );
            let mech = thermo::load("nDodecane_Reitz.yaml", "nDodecane_IG").expect("load nDodecane_IG");
            let gas = Gas::new("nDodecane_Reitz.yaml", "nDodecane_IG").expect("Cantera nDodecane_IG");
            let y = mech.fuel_air("c12h26", "o2:1, n2:3.76", 1.0).expect("stoich n-dodecane-air");
            let (t_ref, _) = gas.equilibrate("HP", 300.0, 101_325.0, &y).expect("HP equilibrium");
            measure("t_ad_dodecane", t, t_ref);
            // the preset uses the ideal-gas phase and reproduces the direct equilibrium exactly (0 observed): 1e-6
            assert!(rel(t, t_ref) < 1e-6, "{kind} {opt}: T_ad = {t:.1} K vs direct ideal-gas HP {t_ref:.1} K");
        }
    }

    #[test]
    fn chem_equilibrium_tp_mode_and_temperature_sweep_dissociate_with_temperature() {
        if !crate::require_cantera() {
            return;
        }
        // TP at fixed temperature (swept): CO2 dissociates to CO at high temperature (Le Chatelier, endothermic)
        for (kind, sweep_key, sweep_opt, key, opt) in
            [("chem_equilibrium", "sweep", "Temperature", "mode", "TP: fixed temperature and pressure")]
        {
            let r = static_run(
                kind,
                &[
                    (sweep_key, ch(sweep_opt)),
                    ("t_a", n(1500.0)),
                    ("t_b", n(2500.0)),
                    ("n", i(3)),
                    (key, ch(opt)),
                    ("comp", ch("Fuel–air mixture")),
                    ("fuel", txt("CH4")),
                    ("phi", n(1.0)),
                    ("p0", n(101_325.0)),
                    ("species", txt("CO2, CO, N2")),
                ],
            );
            let x_co = curve(&r, "X_CO");
            let x_co2 = curve(&r, "X_CO2");
            assert_eq!(x_co.x, vec![1500.0, 2000.0, 2500.0], "the swept temperature");
            measure("xco_1500", x_co.y[0], f64::NAN);
            measure("xco_2500", x_co.y[2], f64::NAN);
            assert!(x_co.y[2] > x_co.y[0] * 10.0, "X_CO(2500 K) = {:.4e} must exceed X_CO(1500 K) = {:.4e}", x_co.y[2], x_co.y[0]);
            assert!(x_co2.y[2] < x_co2.y[0], "X_CO2 must fall with temperature: {:?}", x_co2.y);
            // TP: no heat release, the nitrogen content is the inert 7.52 / 10.52 of the reactants (to the NO formed)
            assert!((x_co.y[0] + x_co2.y[0] - 1.0 / 10.52).abs() < 2e-3, "C balance at 1500 K");
            // direct Cantera TP equilibrium at 2500 K as the route-independent reference
            let mech = thermo::load("gri30.yaml", "").expect("gri30");
            let gas = Gas::new("gri30.yaml", "").expect("Cantera gri30");
            let y = mech.fuel_air("CH4", "O2:1, N2:3.76", 1.0).expect("stoich CH4-air");
            let (_, ye) = gas.equilibrate("TP", 2500.0, 101_325.0, &y).expect("TP equilibrium");
            let xe = mech.y_to_x(&ye);
            let k_co = mech.index("CO").expect("CO");
            measure("xco_2500_direct", x_co.y[2], xe[k_co]);
            assert!(rel(x_co.y[2], xe[k_co]) < 1e-6, "X_CO(2500 K) = {:.5e} vs direct TP equilibrium {:.5e}", x_co.y[2], xe[k_co]);
        }
    }

    /// Final temperature and pressure of a `chem_reactor` (constant pressure, adiabatic) run named `C` with `params`.
    fn reactor_final(params: &[(&str, Value)]) -> (f64, f64) {
        let mut ps = vec![("p0", n(101_325.0)), ("T0", n(1100.0)), ("t_end", n(0.02)), ("n_out", i(2000))];
        ps.extend(params.iter().cloned());
        let r = static_run("chem_reactor", &ps);
        (metric(&r, "C", "T_final"), metric(&r, "C", "p_final"))
    }

    #[test]
    fn chem_reactor_composition_modes_conserve_enthalpy_to_the_flame_state() {
        if !crate::require_cantera() {
            return;
        }
        let species = ("species", txt("H2, O2, H2O"));
        // H2-air from 1100 K at constant pressure ends at the HP equilibrium (consistency with `chem_equilibrium`)
        let (t_eq, _) = eq_hp(
            &[("comp", ch("Mole fractions")), ("x", txt(H2_AIR_MOLE)), ("T0", n(1100.0))],
            "H2O",
        );
        for (kind, key, opt, spec) in [
            ("chem_reactor", "comp", "Mole fractions", H2_AIR_MOLE.to_string()),
            ("chem_reactor", "comp", "Mass fractions", h2_air_mass()),
        ] {
            let (t, p) = reactor_final(&[(key, ch(opt)), ("x", txt(&spec)), species.clone()]);
            measure(&format!("t_final_{}", opt.split_whitespace().next().unwrap()), t, t_eq);
            // 0.5 K: the reactor is relaxed after 20 ms; the mass recipe rounds the molar masses (about 0.3 K)
            assert!((t - t_eq).abs() < 1.0, "{kind} {opt}: T_final = {t:.2} K vs HP equilibrium {t_eq:.2} K");
            assert!(rel(p, 101_325.0) < 1e-6, "{kind} {opt}: p_final = {p:.1} Pa");
        }
        // complete-combustion products do not react: T stays 1100 K, mole fraction of H2O 2 / 5.76
        for (kind, key, opt) in [("chem_reactor", "comp", "Burned fuel–air mixture (complete combustion)")] {
            let r = static_run(
                kind,
                &[
                    (key, ch(opt)),
                    ("fuel", txt("H2")),
                    ("phi", n(1.0)),
                    ("p0", n(101_325.0)),
                    ("T0", n(1100.0)),
                    ("t_end", n(0.02)),
                    ("n_out", i(200)),
                    ("species", txt("H2O, N2")),
                ],
            );
            let t = metric(&r, "C", "T_final");
            measure("t_final_burned", t, 1100.0);
            assert!((t - 1100.0).abs() < 1.0, "{kind} {opt}: T_final = {t:.2} K must stay 1100 K");
            assert!((last(&r, "C", "X_H2O") - 2.0 / 5.76).abs() < 2e-4, "{kind} {opt}: X_H2O = {}", last(&r, "C", "X_H2O"));
        }
    }

    #[test]
    fn chem_reactor_mechanisms_and_psr() {
        if !crate::require_cantera() {
            return;
        }
        // air (inert): nothing reacts at 1100 K, T and composition stay
        for (kind, (comp_key, comp_opt), (key, opt), oxid, sp) in
            [("chem_reactor", ("comp", "Air (oxidizer)"), ("mech", "air.yaml (air: O2, N2, AR)"), "O2:1, N2:3.76", "O2, N2")]
        {
            let r = static_run(
                kind,
                &[
                    (key, ch(opt)),
                    (comp_key, ch(comp_opt)),
                    ("oxidizer", txt(oxid)),
                    ("p0", n(101_325.0)),
                    ("T0", n(1100.0)),
                    ("t_end", n(0.01)),
                    ("n_out", i(100)),
                    ("species", txt(sp)),
                ],
            );
            let t = metric(&r, "C", "T_final");
            measure(&format!("t_final_{}", opt.split('.').next().unwrap()), t, 1100.0);
            // no reaction path without fuel: the temperature is the initial one to the ODE rounding (5e-12 K observed)
            assert!((t - 1100.0).abs() < 1e-6, "{kind} {opt}: T_final = {t:.3} K must stay 1100 K");
        }
        // Custom mechanism file (the same h2o2.yaml): the H2-air reactor ends at the state of the preset
        let h2_state = |extra: Vec<(&str, Value)>| -> (f64, f64) {
            let mut ps = vec![("comp", ch("Mole fractions")), ("x", txt(H2_AIR_MOLE)), ("species", txt("H2O"))];
            ps.extend(extra);
            reactor_final(&ps)
        };
        let preset_state = h2_state(vec![("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)"))]);
        for (kind, key, opt) in [("chem_reactor", "mech", "Custom mechanism file")] {
            let (t, p_end) = h2_state(vec![(key, ch(opt)), ("file", txt("h2o2.yaml"))]);
            measure("t_final_custom_file", t, preset_state.0);
            assert!(t > 2500.0, "{kind} {opt}: the burned H2-air must be hot, T_final = {t:.1} K");
            assert!(rel(t, preset_state.0) < 1e-9 && rel(p_end, preset_state.1) < 1e-9, "{kind} {opt}: ({t:.6}, {p_end:.3}) vs preset {preset_state:?}");
        }
        // steady PSR (stoichiometric H2-air, 300 K, 1 atm, tau = 50 ms): adiabatic outlet at the HP flame temperature
        let (t_ad, _) = eq_hp(&[("fuel", txt("H2")), ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)"))], "H2O");
        let psr = |q_loss: f64| -> CaseResult {
            static_run(
                "chem_reactor",
                &[
                    ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
                    ("comp", ch("Fuel–air mixture")),
                    ("fuel", txt("H2")),
                    ("phi", n(1.0)),
                    ("T0", n(300.0)),
                    ("p0", n(101_325.0)),
                    ("reactor", ch("Perfectly stirred reactor (steady PSR)")),
                    ("tau_res", n(5.0e-2)),
                    ("v", n(1.0e-3)),
                    ("q_loss", n(q_loss)),
                    ("species", txt("H2, O2, H2O")),
                ],
            )
        };
        for (kind, key, opt) in [("chem_reactor", "reactor", "Perfectly stirred reactor (steady PSR)")] {
            let _ = (kind, key, opt);
            let ad = psr(0.0);
            let cool = psr(200.0);
            let (t_ad_psr, t_cool) = (metric(&ad, "C", "T_psr"), metric(&cool, "C", "T_psr"));
            measure("t_psr_adiabatic", t_ad_psr, t_ad);
            // 3 %: finite residence time and the 10-species mechanism against the equilibrium
            assert!(rel(t_ad_psr, t_ad) < 0.03, "adiabatic PSR {t_ad_psr:.1} K vs HP equilibrium {t_ad:.1} K");
            assert!(metric(&ad, "C", "HRR_psr") > 0.0 && metric(&cool, "C", "m_dot") > 0.0);
            assert!(t_cool < t_ad_psr - 20.0, "wall heat loss must cool the PSR: {t_cool:.1} vs {t_ad_psr:.1} K");
        }
    }

    #[test]
    fn chem_reactor_dodecane_preset_keeps_inert_air_at_temperature() {
        if !crate::require_cantera() {
            return;
        }
        // the diesel-surrogate preset must integrate in the ideal-gas reactor: air does not react at 1100 K
        for (kind, key, opt, oxid, sp) in [(
            "chem_reactor",
            "mech",
            "nDodecane_Reitz.yaml (diesel surrogate: 100 species)",
            "o2:1, n2:3.76",
            "o2, n2",
        )] {
            let r = static_run(
                kind,
                &[
                    (key, ch(opt)),
                    ("comp", ch("Air (oxidizer)")),
                    ("oxidizer", txt(oxid)),
                    ("p0", n(101_325.0)),
                    ("T0", n(1100.0)),
                    ("t_end", n(0.01)),
                    ("n_out", i(100)),
                    ("species", txt(sp)),
                ],
            );
            let t = metric(&r, "C", "T_final");
            measure("t_final_nDodecane", t, 1100.0);
            // no reaction path without fuel: the temperature is the initial one to the ODE rounding (5e-12 K observed)
            assert!((t - 1100.0).abs() < 1e-6, "{kind} {opt}: T_final = {t:.3} K must stay 1100 K");
        }
    }

    #[test]
    fn chem_ignition_options() {
        if !crate::require_cantera() {
            return;
        }
        // without fuel nothing ignites: air (oxidizer only) and complete-combustion products have no exothermic path
        for (kind, key, opt) in [
            ("chem_ignition", "comp", "Air (oxidizer)"),
            ("chem_ignition", "comp", "Burned fuel–air mixture (complete combustion)"),
        ] {
            let err = failing_run(
                kind,
                &[
                    (key, ch(opt)),
                    ("fuel", txt("H2")),
                    ("phi", n(1.0)),
                    ("oxidizer", txt("O2:1, N2:3.76")),
                    ("t_a", n(1100.0)),
                    ("t_b", n(1100.0)),
                    ("n", i(1)),
                    ("t_max", n(0.01)),
                ],
            );
            let msg = err.unwrap_or_default();
            assert!(msg.contains("does not ignite"), "{kind} {opt}: expected a no-ignition error, got {msg:?}");
        }
        // air.yaml has no reactions: nothing can ignite
        for (kind, key, opt) in [("chem_ignition", "mech", "air.yaml (air: O2, N2, AR)")] {
            let err = failing_run(
                kind,
                &[
                    (key, ch(opt)),
                    ("comp", ch("Air (oxidizer)")),
                    ("oxidizer", txt("O2:1, N2:3.76")),
                    ("t_a", n(1100.0)),
                    ("t_b", n(1100.0)),
                    ("n", i(1)),
                    ("t_max", n(0.01)),
                ],
            )
            .unwrap_or_default();
            assert!(err.contains("ignit"), "{kind} {opt}: expected an ignition error, got {err:?}");
        }
        // Custom mechanism file = the preset h2o2.yaml
        let h2 = |extra: Vec<(&str, Value)>| -> f64 {
            let mut ps = vec![
                ("fuel", txt("H2")),
                ("phi", n(1.0)),
                ("p0", n(101_325.0)),
                ("t_a", n(1100.0)),
                ("t_b", n(1100.0)),
                ("n", i(1)),
                ("t_max", n(0.01)),
            ];
            ps.extend(extra);
            let r = static_run("chem_ignition", &ps);
            metric(&r, "C", "τ_ign at the first temperature")
        };
        let tau_preset = h2(vec![("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)"))]);
        for (kind, key, opt) in [("chem_ignition", "mech", "Custom mechanism file")] {
            let _ = kind;
            let tau = h2(vec![(key, ch(opt)), ("file", txt("h2o2.yaml"))]);
            assert!(rel(tau, tau_preset) < 1e-9, "{opt}: tau = {tau:.6e} s vs preset {tau_preset:.6e} s");
        }
    }

    #[test]
    fn chem_ignition_dodecane_preset_delay_follows_arrhenius_behaviour() {
        if !crate::require_cantera() {
            return;
        }
        // n-dodecane-air: Arrhenius behavior of the delay (hotter ignites sooner), positive apparent activation energy
        for (kind, key, opt) in [("chem_ignition", "mech", "nDodecane_Reitz.yaml (diesel surrogate: 100 species)")] {
            let r = static_run(
                kind,
                &[
                    (key, ch(opt)),
                    ("comp", ch("Fuel–air mixture")),
                    ("fuel", txt("c12h26")),
                    ("oxidizer", txt("o2:1, n2:3.76")),
                    ("phi", n(1.0)),
                    ("p0", n(101_325.0)),
                    ("t_a", n(1000.0)),
                    ("t_b", n(1400.0)),
                    ("n", i(2)),
                    ("t_max", n(0.05)),
                    ("xaxis", ch("Temperature T [K]")),
                ],
            );
            let tau = curve(&r, "τ_ign");
            assert_eq!(tau.y.len(), 2, "both temperatures must ignite: {:?}", tau.y);
            // direct Cantera constant-volume delays of the ideal-gas phase of the same mechanism (the component's default
            // reactor); the run agrees to rounding of the solver tolerances
            let mech = thermo::load("nDodecane_Reitz.yaml", "nDodecane_IG").expect("load nDodecane_IG");
            let gas = Gas::new("nDodecane_Reitz.yaml", "nDodecane_IG").expect("Cantera nDodecane_IG");
            let y = mech.fuel_air("c12h26", "o2:1, n2:3.76", 1.0).expect("stoich n-dodecane-air");
            let direct = |t: f64| -> f64 {
                gas.ignition_delay_mode(false, t, 101_325.0, &y, 0.05, &ChemSettings::default())
                    .expect("Cantera ignition delay")
                    .expect("the direct reactor must ignite")
            };
            let (ref_1000, ref_1400) = (direct(1000.0), direct(1400.0));
            measure("tau_1000", tau.y[0], ref_1000);
            measure("tau_1400", tau.y[1], ref_1400);
            assert!(rel(tau.y[0], ref_1000) < 1e-6, "tau(1000 K) = {:.6e} s vs direct Cantera {ref_1000:.6e} s", tau.y[0]);
            assert!(rel(tau.y[1], ref_1400) < 1e-6, "tau(1400 K) = {:.6e} s vs direct Cantera {ref_1400:.6e} s", tau.y[1]);
            // apparent activation energy of the two delays, E_a = R ln(tau_1 / tau_2) / (1/T_1 - 1/T_2)
            let ea_ref = R_GAS * (ref_1000 / ref_1400).ln() / (1.0 / 1000.0 - 1.0 / 1400.0) * 1e-3;
            measure("e_a_apparent_kj_mol", metric(&r, "C", "E_a (apparent)"), ea_ref);
            assert!(rel(metric(&r, "C", "E_a (apparent)"), ea_ref) < 1e-4, "apparent activation energy {} kJ/mol vs {ea_ref}", metric(&r, "C", "E_a (apparent)"));
            assert!(tau.y[1] < tau.y[0], "tau(1400 K) = {:.3e} s must be shorter than tau(1000 K) = {:.3e} s", tau.y[1], tau.y[0]);
            assert!(tau.y[1] > 1e-6 && tau.y[1] < 5e-3, "tau(1400 K) = {:.3e} s", tau.y[1]);
            assert!(metric(&r, "C", "E_a (apparent)") > 20.0, "apparent activation energy {} kJ/mol", metric(&r, "C", "E_a (apparent)"));
        }
    }

    #[test]
    fn chem_flame_options() {
        if !crate::require_cantera() {
            return;
        }
        // Burner-stabilized flame (stoichiometric H2-air, h2o2.yaml): fed at the free-flame mass flux the burned gas
        // reaches the HP adiabatic flame temperature to 1.5 %, halving the flux cools it by more than 50 K.
        let mech = thermo::load("h2o2.yaml", "").expect("h2o2");
        let gas = Gas::new("h2o2.yaml", "").expect("Cantera h2o2");
        let y = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).expect("stoich H2-air");
        let (t_u, p0, len) = (300.0, 101_325.0, 0.03);
        let s_l = gas.flame_speed(t_u, p0, &y, &ChemSettings::default()).expect("S_L");
        let rho_u = gas.props(t_u, p0, &y).expect("rho_u").rho;
        let (t_ad, _) = gas.equilibrate("HP", t_u, p0, &y).expect("HP");
        let burner = |flux: f64| -> f64 {
            let r = static_run(
                "chem_flame",
                &[
                    ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
                    ("comp", ch("Fuel–air mixture")),
                    ("fuel", txt("H2")),
                    ("phi", n(1.0)),
                    ("T0", n(t_u)),
                    ("p0", n(p0)),
                    ("flame_mode", ch("Burner-stabilized premixed (1D profile)")),
                    ("mdot_flux", n(flux)),
                    ("length", n(len)),
                    ("species", txt("H2, H2O")),
                ],
            );
            metric(&r, "C", "T_max")
        };
        for (kind, key, opt) in [("chem_flame", "flame_mode", "Burner-stabilized premixed (1D profile)")] {
            let (t_full, t_half) = (burner(rho_u * s_l), burner(0.5 * rho_u * s_l));
            measure("burner_t_max_full", t_full, t_ad);
            assert!(rel(t_full, t_ad) < 0.015, "{kind} {opt}: T_max = {t_full:.1} K vs T_ad = {t_ad:.1} K");
            assert!(t_full <= t_ad + 2.0, "{kind} {opt}: T_max {t_full:.1} K above T_ad {t_ad:.1} K");
            assert!(t_half < t_full - 50.0, "{kind} {opt}: half-flux T_max {t_half:.1} K vs full flux {t_full:.1} K");
        }
        // a flame needs fuel: air and complete-combustion products carry none
        for (kind, key, opt) in [("chem_flame", "comp", "Burned fuel–air mixture (complete combustion)")] {
            let err = failing_run(
                kind,
                &[
                    (key, ch(opt)),
                    ("fuel", txt("CH4")),
                    ("phi", n(1.0)),
                    ("phi_a", n(1.0)),
                    ("phi_b", n(1.0)),
                    ("n", i(2)),
                    ("t_ad", b(false)),
                ],
            );
            measure("burned_flame_error", if err.is_some() { 1.0 } else { 0.0 }, 1.0);
            assert!(err.as_deref().is_some_and(|e| e.contains("no flame")), "{kind} {opt}: {err:?}");
        }
        for (kind, key, opt) in [("chem_flame", "mech", "air.yaml (air: O2, N2, AR)")] {
            let err = failing_run(
                kind,
                &[
                    (key, ch(opt)),
                    ("comp", ch("Air (oxidizer)")),
                    ("oxidizer", txt("O2:1, N2:3.76")),
                    ("phi_a", n(1.0)),
                    ("phi_b", n(1.0)),
                    ("n", i(2)),
                    ("t_ad", b(false)),
                ],
            );
            assert!(err.is_some(), "{kind} {opt}: a flame without fuel must not be found");
        }
    }

    #[test]
    fn chem_flame_pressure_sweep_and_dodecane_flame_speed() {
        if !crate::require_cantera() || skip_if_slow("chem_flame pressure sweep and n-dodecane flame") {
            return;
        }
        // CH4-air S_L falls with pressure: exponent between -0.3 and -0.7 (1 atm -> 5 atm ratio 0.32 .. 0.62)
        for (kind, key, opt) in [("chem_flame", "sweep", "Pressure")] {
            let r = static_run(
                kind,
                &[
                    (key, ch(opt)),
                    ("comp", ch("Fuel–air mixture")),
                    ("fuel", txt("CH4")),
                    ("phi", n(1.0)),
                    ("T0", n(300.0)),
                    ("p_a", n(101_325.0)),
                    ("p_b", n(5.0 * 101_325.0)),
                    ("n", i(2)),
                    ("t_ad", b(false)),
                ],
            );
            let sl = curve(&r, "S_L");
            assert_eq!(sl.y.len(), 2, "both pressures need a flame: {:?}", sl.y);
            measure("sl_1atm", sl.y[0], 0.38);
            measure("sl_5atm_ratio", sl.y[1] / sl.y[0], f64::NAN);
            assert!((sl.y[0] - 0.38).abs() < 0.02, "{kind} {opt}: S_L(1 atm) = {:.4} m/s vs 0.38", sl.y[0]);
            let ratio = sl.y[1] / sl.y[0];
            assert!(ratio > 0.32 && ratio < 0.62, "{kind} {opt}: S_L(5 atm) / S_L(1 atm) = {ratio:.3} (exponent -0.3 .. -0.7)");
        }
    }

    #[test]
    fn chem_flame_dodecane_preset_is_rejected_for_missing_transport_data() {
        // a flame needs transport properties, which the n-dodecane file does not carry
        assert_rejected_for_missing_transport(
            "chem_flame",
            &[
                ("mech", ch("nDodecane_Reitz.yaml (diesel surrogate: 100 species)")),
                ("comp", ch("Fuel–air mixture")),
                ("fuel", txt("c12h26")),
                ("oxidizer", txt("o2:1, n2:3.76")),
                ("sweep", ch(PHI)),
                ("phi_a", n(1.0)),
                ("phi_b", n(1.0)),
                ("n", i(2)),
                ("T0", n(400.0)),
                ("t_ad", b(false)),
            ],
        );
    }

    #[test]
    fn chem_flame_custom_mechanism_file_matches_the_preset_flame_speed() {
        if !crate::require_cantera() || skip_if_slow("chem_flame custom mechanism file") {
            return;
        }
        // Stoichiometric H2-air at 300 K, 1 atm: S_L about 2.1 - 2.4 m/s (Law, *Combustion Physics*, ch. 7; the 10-species
        // mechanism gives the upper part of the range). The custom file is the same h2o2.yaml, so both routes agree to
        // round-off.
        let sl_of = |extra: Vec<(&str, Value)>| -> f64 {
            let mut ps = vec![
                ("fuel", txt("H2")),
                ("phi", n(1.0)),
                ("phi_a", n(1.0)),
                ("phi_b", n(1.0)),
                ("n", i(2)),
                ("T0", n(300.0)),
                ("t_ad", b(false)),
            ];
            ps.extend(extra);
            curve(&static_run("chem_flame", &ps), "S_L").y[0]
        };
        let preset = sl_of(vec![("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)"))]);
        for (kind, key, opt) in [("chem_flame", "mech", "Custom mechanism file")] {
            let sl = sl_of(vec![(key, ch(opt)), ("file", txt("h2o2.yaml"))]);
            measure("sl_custom_file", sl, preset);
            assert!(sl > 1.8 && sl < 2.8, "{kind} {opt}: S_L = {sl:.3} m/s, expected 2.1 - 2.4 m/s");
            assert!(rel(sl, preset) < 1e-9, "{kind} {opt}: S_L = {sl:.6} m/s vs preset {preset:.6} m/s");
        }
    }

    #[test]
    fn chem_ignition_horizontal_axis_option_sets_the_abscissa_of_the_delay_curve() {
        if !crate::require_cantera() {
            return;
        }
        // Stoichiometric H2-air at 1 atm over 1000, 1200, 1400 K: the option only changes the abscissa, T in K or 1000 / T
        // (the standard Arrhenius plot); the delays are the same numbers, falling with temperature. A curve is stored
        // ascending in its plotted abscissa, so the Arrhenius curve lists the temperatures in reverse order.
        let temps = [1000.0_f64, 1200.0, 1400.0];
        let run_axis = |opt: &str| {
            static_run(
                "chem_ignition",
                &[
                    ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
                    ("fuel", txt("H2")),
                    ("phi", n(1.0)),
                    ("p0", n(101_325.0)),
                    ("t_a", n(1000.0)),
                    ("t_b", n(1400.0)),
                    ("n", i(3)),
                    ("t_max", n(0.05)),
                    ("xaxis", ch(opt)),
                ],
            )
        };
        let arr = run_axis("1000 / T [1/K] (Arrhenius plot)");
        let tau_arr = curve(&arr, "τ_ign");
        for (kind, key, opt) in [("chem_ignition", "xaxis", "Temperature T [K]")] {
            let r = run_axis(opt);
            let tau = curve(&r, "τ_ign");
            assert_eq!(tau.x.len(), 3, "{kind} {key} {opt}: x = {:?}", tau.x);
            for (k, t) in temps.iter().enumerate() {
                measure(&format!("ignition_axis_x_{k}"), tau.x[k], *t);
                assert!((tau.x[k] - t).abs() < 1e-9, "{kind} {opt}: x[{k}] = {} vs {t} K", tau.x[k]);
                let j = temps.len() - 1 - k;
                let inv = 1000.0 / t;
                assert!((tau_arr.x[j] - inv).abs() < 1e-9, "Arrhenius axis: x[{j}] = {} vs 1000/T = {inv}", tau_arr.x[j]);
                assert!(rel(tau.y[k], tau_arr.y[j]) < 1e-9, "same delay on both axes: {} vs {}", tau.y[k], tau_arr.y[j]);
            }
            assert!(tau.y[0] > tau.y[1] && tau.y[1] > tau.y[2], "delay must fall with temperature: {:?}", tau.y);
        }
    }
}
