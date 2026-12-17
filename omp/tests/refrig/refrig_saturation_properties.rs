//! Refrigerant `FluidTable` saturation properties and inverse round-trips:
//!
//! 1. `native_helmholtz_eos_matches_nist_srd69` (unconditional, pure-Rust `EOS_SPECS` tables for R-134a,
//!    R-744 CO2 and R-718 IAPWS-95): verifies that the tabulated `FluidTable` wrappers reproduce their
//!    underlying multiparameter Helmholtz EOS (`omp::fluids::pure_fluid`, validated to 2·10⁻⁶ against
//!    NIST SRD 69 in `fluids_saturation_reference_points`) within logarithmic pressure-grid table
//!    interpolation error (`< 0.1 K`, `< 0.3 %`), carry the IIR 200 kJ/kg reference state, and invert
//!    cleanly across subcritical and supercritical pressures (`h_pt` → `state` → `h_ps`).
//! 2. `saturation_data_of_the_refrigerants` (Cantera `SPECS` from `liquidvapor.yaml`): Cantera's
//!    `PureFluidPhase` uses W. C. Reynolds' TPX equations of state (*Thermodynamic Properties in SI*,
//!    Stanford University, 1979 — not the newer NIST SRD 69 multiparameter Helmholtz equations), so
//!    wider tolerances (~1–2 %) reflect TPX-vs-Helmholtz differences for R-134a, CO2, water, methane
//!    and cryogens (N2, O2, H2) alongside table inverse round-trip consistency.

use omp::fluids::pure_fluid;
use omp::refrig::fluid::{Fluid, fluid};

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

/// Verifies `h_pt` → `state` → `h_ps` inverse consistency across subcritical and supercritical states.
fn check_round_trips(f: &Fluid) {
    for p in [0.3 * f.pc, 0.6 * f.pc, 1.3 * f.pc] {
        for t in [f.t_min + 30.0, f.tc + 20.0, f.t_max - 30.0] {
            if p < f.pc && (t - f.tsat(p)).abs() < 2.0 {
                continue;
            }
            let h = f.h_pt(p, t);
            let st = f.state(p, h);
            assert!((st.t - t).abs() < 0.05, "{}: T(p = {p}, h_pt({t})) = {}", f.name, st.t);
            let h2 = f.h_ps(p, st.s);
            assert!((h2 - h).abs() < 100.0, "{}: h_ps round trip {h2} vs {h} J/kg", f.name);
        }
    }
}

#[test]
fn native_helmholtz_eos_matches_nist_srd69() {
    // Tabulated native Helmholtz EOS tables match their direct pure_fluid EOS (validated against
    // NIST SRD 69 in fluids_saturation_reference_points) within table interpolation tolerance.
    for &(label, eos_id, t_pts, check_nbp, t_ref, check_iir) in &[
        ("R-134a (Tillner-Roth EOS)", "R134a", &[253.15, 273.15, 313.15][..], true, 273.15, true),
        ("R-744 (Span-Wagner EOS)", "R744", &[233.15, 253.15, 273.15][..], false, 273.15, true),
        ("R-718 (IAPWS-95)", "R718", &[373.15][..], true, 373.15, false),
    ] {
        let tab = fluid(label).unwrap();
        let eos = pure_fluid(eos_id).unwrap();
        assert!(
            (tab.tc - eos.tc).abs() < 0.05 && rel(tab.pc, eos.pc) < 0.001,
            "{label} critical point {} K {} Pa vs EOS {} K {} Pa",
            tab.tc,
            tab.pc,
            eos.tc,
            eos.pc
        );
        for &t in t_pts {
            let p_ref = eos.sat_t(t).unwrap().p;
            let ps = tab.psat(t);
            assert!(rel(ps, p_ref) < 0.003, "{label} psat({t} K) = {ps} Pa vs EOS {p_ref} Pa");
        }
        if check_nbp {
            let nbp_ref = eos.sat_p(101325.0).unwrap().t;
            let nbp = tab.tsat(101325.0);
            assert!((nbp - nbp_ref).abs() < 0.1, "{label} NBP {nbp} K vs EOS {nbp_ref} K");
        }
        let s_eos = eos.sat_t(t_ref).unwrap();
        let (l_eos, v_eos) = (eos.props_single(t_ref, s_eos.rho_l), eos.props_single(t_ref, s_eos.rho_v));
        let s_tab = tab.sat(s_eos.p);
        if check_iir {
            assert!((s_tab.hl - 200e3).abs() < 100.0, "{label} IIR h_l(0 °C) = {}", s_tab.hl);
        }
        assert!(
            rel(s_tab.hv - s_tab.hl, v_eos.h - l_eos.h) < 0.003,
            "{label} h_fg({t_ref} K) = {} J/kg vs EOS {} J/kg",
            s_tab.hv - s_tab.hl,
            v_eos.h - l_eos.h
        );
        if eos_id != "R718" {
            check_round_trips(&tab);
        }
    }
}

#[test]
fn saturation_data_of_the_refrigerants() {
    if !crate::require_cantera() {
        return;
    }
    // Cantera TPX backend (W. C. Reynolds' equations of state in liquidvapor.yaml): compare R-134a,
    // R-744 and R-718 against the native Helmholtz EOS anchors (wider tolerances reflect TPX vs
    // multiparameter Helmholtz differences), plus methane and cryogens against NIST SRD 69.
    let r134a = fluid("R-134a (HFC-134a)").unwrap();
    let r134a_eos = pure_fluid("R134a").unwrap();
    for t in [253.15, 273.15, 313.15] {
        let p = r134a_eos.sat_t(t).unwrap().p;
        let ps = r134a.psat(t);
        assert!(rel(ps, p) < 0.015, "R-134a TPX psat({t} K) = {ps} Pa vs {p} Pa");
    }
    assert!(
        (r134a.tsat(101325.0) - r134a_eos.sat_p(101325.0).unwrap().t).abs() < 0.5,
        "R-134a TPX normal boiling point {}",
        r134a.tsat(101325.0)
    );
    let s0 = r134a.sat(r134a.psat(273.15));
    let s0_eos = r134a_eos.sat_t(273.15).unwrap();
    let hfg_r134a = r134a_eos.props_single(273.15, s0_eos.rho_v).h - r134a_eos.props_single(273.15, s0_eos.rho_l).h;
    assert!((s0.hl - 200e3).abs() < 500.0, "IIR reference h_l(0 °C) = {}", s0.hl);
    assert!(rel(s0.hv, 200e3 + hfg_r134a) < 0.005, "R-134a TPX h_v(0 °C) = {} J/kg", s0.hv);
    assert!(rel(s0.hv - s0.hl, hfg_r134a) < 0.015, "R-134a TPX h_fg(0 °C) = {} J/kg", s0.hv - s0.hl);
    assert!(
        (r134a.tc - r134a_eos.tc).abs() < 0.5 && rel(r134a.pc, r134a_eos.pc) < 0.01,
        "R-134a TPX critical point {} K {} Pa",
        r134a.tc,
        r134a.pc
    );

    // R-744 (CO2)
    let co2 = fluid("R-744 (carbon dioxide)").unwrap();
    let co2_eos = pure_fluid("R744").unwrap();
    for t in [233.15, 253.15, 273.15] {
        let p = co2_eos.sat_t(t).unwrap().p;
        let ps = co2.psat(t);
        assert!(rel(ps, p) < 0.015, "CO2 TPX psat({t} K) = {ps} Pa vs {p} Pa");
    }
    assert!(
        (co2.tc - co2_eos.tc).abs() < 0.5 && rel(co2.pc, co2_eos.pc) < 0.01,
        "CO2 TPX critical point {} K {} Pa",
        co2.tc,
        co2.pc
    );
    let sc = co2.sat(co2.psat(273.15));
    let sc_eos = co2_eos.sat_t(273.15).unwrap();
    let hfg_co2 = co2_eos.props_single(273.15, sc_eos.rho_v).h - co2_eos.props_single(273.15, sc_eos.rho_l).h;
    assert!(rel(sc.hv - sc.hl, hfg_co2) < 0.02, "CO2 TPX h_fg(0 °C) = {} J/kg vs {hfg_co2}", sc.hv - sc.hl);

    // R-718 (water)
    let w = fluid("R-718 (water)").unwrap();
    let w_eos = pure_fluid("R718").unwrap();
    let sw_eos = w_eos.sat_t(373.15).unwrap();
    let hfg_w = w_eos.props_single(373.15, sw_eos.rho_v).h - w_eos.props_single(373.15, sw_eos.rho_l).h;
    assert!(rel(w.psat(373.15), sw_eos.p) < 0.01, "water TPX psat(100 °C) = {}", w.psat(373.15));
    let sw = w.sat(sw_eos.p);
    assert!(rel(sw.hv - sw.hl, hfg_w) < 0.01, "water TPX h_fg(100 °C) = {}", sw.hv - sw.hl);

    // R-50 (methane, Setzmann & Wagner 1991, NIST SRD 69)
    let ch4 = fluid("R-50 (methane)").unwrap();
    assert!((ch4.tsat(101325.0) - 111.67).abs() < 0.5, "methane TPX normal boiling point {}", ch4.tsat(101325.0));
    assert!(rel(ch4.psat(150.0), 1.0405e6) < 0.02, "methane TPX psat(150 K) = {}", ch4.psat(150.0));

    // Cryogens: normal boiling points (NIST SRD 69)
    for (label, nbp) in [("R-728 (nitrogen)", 77.36), ("R-732 (oxygen)", 90.19), ("R-702 (hydrogen)", 20.37)] {
        let fl = fluid(label).unwrap();
        let t = fl.tsat(101325.0);
        assert!((t - nbp).abs() < 0.01 * nbp, "{label}: normal boiling point {t} K vs {nbp} K");
    }

    // Cantera table inverse round-trip consistency
    check_round_trips(&r134a);
    check_round_trips(&co2);
}
