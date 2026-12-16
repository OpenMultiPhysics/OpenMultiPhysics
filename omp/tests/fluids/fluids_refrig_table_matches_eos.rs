//! The refrigerant tables of the ref_* components built from the Helmholtz EOS (`refrig::fluid`, 120 rows in
//! ln p × 32 liquid + 48 vapor nodes, linear interpolation): T_sat, h(p, T), v and s agree with the direct EOS
//! within the interpolation error of that grid away from the critical point (p < 0.8 p_c, on this test grid:
//! ≤ 0.04 K equivalent in h (|Δh|/c_p) for the refrigerants and 0.064 K for water over its wide 0.8 kPa –
//! 26 MPa table, ≤ 1.3e-3 K in T_sat, ≤ 9e-4 in v; random sampling found up to 0.063 K / 0.12 K). The
//! Cantera fluids stay the first choices, so existing models are unchanged.

use omp::fluids::pure_fluid;
use omp::refrig::fluid::{EOS_SPECS, FLUIDS, fluid};

#[test]
fn eos_tables_match_the_equations_of_state() {
    assert_eq!(FLUIDS[0], "R-134a (HFC-134a)", "default refrigerant unchanged");
    for spec in EOS_SPECS {
        assert!(FLUIDS.contains(&spec.label), "{} offered as a choice", spec.label);
        let tab = fluid(spec.label).unwrap();
        let f = pure_fluid(spec.id).unwrap();
        assert!((tab.tc - f.tc).abs() < 1e-9 && (tab.pc - f.pc).abs() < 1e-6);
        let (dt_h, dt_sat) = if spec.id == "R718" { (0.2, 0.01) } else { (0.1, 0.005) };
        for i in 0..=12 {
            let p = (tab.p_min.ln() + (i as f64 + 0.37) / 13.0 * ((0.8 * f.pc).ln() - tab.p_min.ln())).exp();
            let sat = f.sat_p(p).unwrap();
            assert!(
                (tab.tsat(p) - sat.t).abs() < dt_sat,
                "{}: table T_sat({p} Pa) {} vs EOS {}",
                spec.label,
                tab.tsat(p),
                sat.t
            );
            for j in 0..=10 {
                let t = spec.t_min + 1.0 + (j as f64 + 0.5) / 11.0 * (spec.t_max - spec.t_min - 2.0);
                if (t - sat.t).abs() < 0.5 {
                    continue;
                }
                let d = f.pt(p, t).unwrap();
                let h = tab.h_pt(p, t);
                assert!(
                    (h - d.h).abs() / d.cp < dt_h,
                    "{} at {p:.0} Pa, {t:.1} K: table h {h} vs EOS {} J/kg",
                    spec.label,
                    d.h
                );
                let st = tab.state(p, d.h);
                assert!((st.v * d.rho - 1.0).abs() < 2e-3, "{}: table v {} vs EOS {}", spec.label, st.v, 1.0 / d.rho);
                assert!((st.s - d.s).abs() / d.cp < 1e-3, "{}: table s {} vs EOS {}", spec.label, st.s, d.s);
            }
        }
        // transport from the EOS fluid (Cantera's tables have none)
        assert!(tab.sat_viscosity(270.0).is_some() && tab.surface_tension(270.0).is_some());
    }
    assert!(fluid("R-134a (HFC-134a)").map(|t| t.sat_viscosity(270.0).is_none()).unwrap_or(true));
}
