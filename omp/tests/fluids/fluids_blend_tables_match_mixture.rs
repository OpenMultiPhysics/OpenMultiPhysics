//! The refrigerant tables of the blends (`refrig::fluid::MIX_SPECS`: R-454B, R-454C, R-513A, R-515B; 120 rows
//! in ln p with bubble and dew points, 16 two-phase nodes uniform in h between them, 32 liquid + 48 vapor
//! single-phase nodes; linear interpolation) against the direct multi-fluid mixture model at the nominal
//! composition, at 12 pressures between 1.3 p_min and 0.93 p_c (away from the critical point, where the
//! table's linear interpolation degrades as for the pure fluids).
//!
//! Measured maxima (standalone harness on these sources) and the tolerances, about 3–5 times larger:
//! * saturation: dew T ≤ 1.7e-3 K, bubble T ≤ 1.1e-3 K (tolerance 0.01 K); h_l, h_v ≤ 32 J/kg (100 J/kg; the
//!   rows interpolate linearly in ln p); v_l, v_v ≤ 4.2e-4 (2e-3); dew and bubble pressures at T ≤ 3.8e-5 (2e-4);
//! * two phase (p–q flash of the model → table state at its enthalpy): T ≤ 6.1e-3 K for R-454C (glide 5–8 K,
//!   tolerance 0.02 K), ≤ 2.3e-3 K for the others (0.008 K); mass quality ≤ 2e-3 (6e-3; h_l and h_v between
//!   rows); v ≤ 8e-4 (3e-3);
//! * single phase 3 and 30 K below the bubble point, 3 and 40 K above the dew point: T(p, h) ≤ 0.035 K (0.1 K),
//!   v ≤ 9.5e-4 (3e-3), h(p, T) ≤ 0.019 K equivalent |Δh|/c_p (0.06 K).
//! The pure-fluid tables, including the pseudo-pure R-410A, have no glide (bubble point = dew point).

use omp::fluids::blend;
use omp::refrig::fluid::{EOS_SPECS, FLUIDS, MIX_SPECS, fluid};

#[test]
fn blend_tables_match_the_mixture_model() {
    for spec in EOS_SPECS {
        let tab = fluid(spec.label).unwrap();
        let s = tab.sat(0.5 * tab.pc);
        assert!(!tab.glide && s.t == s.tl, "{}: pure (or pseudo-pure) fluid without glide", spec.label);
    }
    for spec in MIX_SPECS {
        assert!(FLUIDS.contains(&spec.label), "{} offered as a choice", spec.label);
        let tab = fluid(spec.label).unwrap();
        let m = blend(spec.id).unwrap();
        let (tc, pc, _) = m.crit.unwrap();
        assert!(
            tab.glide && (tab.tc - tc).abs() < 1e-9 && (tab.pc - pc).abs() < 1e-6,
            "{}: critical point of the model",
            spec.label
        );
        let tol_t2 = if spec.id == "R454C" { 0.02 } else { 0.008 };
        for i in 0..12 {
            let (a, b) = ((1.3 * tab.p_min).ln(), (0.93 * pc).ln());
            let p = (a + (b - a) * (i as f64 + 0.37) / 12.0).exp();
            let (bub, dew) = m.bubble_dew(p, None).unwrap();
            // saturation: T_sat is the dew point, T_l the bubble point
            let sat = tab.sat(p);
            assert!(
                (sat.t - dew.t).abs() < 0.01 && (sat.tl - bub.t).abs() < 0.01,
                "{}: at {p} Pa table dew {} bubble {} vs model {} {}",
                spec.label,
                sat.t,
                sat.tl,
                dew.t,
                bub.t
            );
            assert!(
                (sat.hl - bub.h).abs() < 100.0 && (sat.hv - dew.h).abs() < 100.0,
                "{}: at {p} Pa table h_l {} h_v {} vs model {} {}",
                spec.label,
                sat.hl,
                sat.hv,
                bub.h,
                dew.h
            );
            assert!(
                (sat.vl * bub.liq.rho - 1.0).abs() < 2e-3 && (sat.vv * dew.vap.rho - 1.0).abs() < 2e-3,
                "{}: at {p} Pa saturated volumes",
                spec.label
            );
            let pd = m.flash_t_beta(dew.t, 1.0, None).unwrap().p;
            let pb = m.flash_t_beta(bub.t, 0.0, None).unwrap().p;
            assert!(
                (tab.psat(dew.t) / pd - 1.0).abs() < 2e-4 && (tab.psat_bubble(bub.t) / pb - 1.0).abs() < 2e-4,
                "{}: dew / bubble pressure at {} / {} K: table {} {} vs model {pd} {pb}",
                spec.label,
                dew.t,
                bub.t,
                tab.psat(dew.t),
                tab.psat_bubble(bub.t)
            );
            // two phase: the temperature glides with the quality
            for k in 0..5 {
                let q = (k as f64 + 0.5) / 5.0;
                let e = m.flash_pq(p, q, None).unwrap();
                let st = tab.state(p, e.h);
                assert!(
                    (st.t - e.t).abs() < tol_t2,
                    "{}: two-phase T at {p} Pa, q {q}: table {} model {}",
                    spec.label,
                    st.t,
                    e.t
                );
                assert!((st.x - q).abs() < 6e-3, "{}: quality at {p} Pa: table {} model {q}", spec.label, st.x);
                assert!(
                    (st.v / e.v - 1.0).abs() < 3e-3,
                    "{}: two-phase volume at {p} Pa, q {q}: table {} model {}",
                    spec.label,
                    st.v,
                    e.v
                );
            }
            // single phase
            for (dt, liquid) in [(-30.0, true), (-3.0, true), (3.0, false), (40.0, false)] {
                let t = if liquid { bub.t + dt } else { dew.t + dt };
                if t < spec.t_min + 1.0 || t > spec.t_max - 1.0 {
                    continue;
                }
                let s = m.pt(p, t, liquid, None).unwrap();
                let st = tab.state(p, s.h);
                assert!((st.t - t).abs() < 0.1, "{}: T at {p} Pa, {t} K: table {}", spec.label, st.t);
                assert!(
                    (st.v * s.rho - 1.0).abs() < 3e-3,
                    "{}: v at {p} Pa, {t} K: table {} model {}",
                    spec.label,
                    st.v,
                    1.0 / s.rho
                );
                assert!(
                    (tab.h_pt(p, t) - s.h).abs() / s.cp < 0.06,
                    "{}: h at {p} Pa, {t} K: table {} model {}",
                    spec.label,
                    tab.h_pt(p, t),
                    s.h
                );
            }
        }
    }
}
