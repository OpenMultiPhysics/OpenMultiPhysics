//! Behaviour of the property library outside the range of its equations: the contract documented in the code, checked
//! for R-134a, CO2, water and propane (pure fluids) and for the glycol solutions and the dielectric oil.
//!
//! Contract (thermodynamics: the saturation curve ends at the triple point and at the critical point):
//! * `sat_t`: below 0.98 T_triple an error ('below the triple point'); from there to T_c a saturation state with
//!   0 < p < p_c and ρ_l > ρ_c > ρ_v; at T_c the critical point (p_c, ρ_c on both sides) exactly; above T_c an
//!   error ('no saturation above the critical temperature').
//! * `sat_p`: p ≤ 0 an error; at and above p_c the critical point (the clamp used by supercritical cycles).
//! * `rho_pt`: p ≤ 0 or T ≤ 0 an error; below T_c the stable root (compressed liquid above p_sat, vapor below);
//!   a forced branch that does not exist is clamped to the saturated density of that branch; above T_c a single
//!   density that rises with the pressure and has no jump at p_c (no phase change in the supercritical region).
//! * `ph`: an enthalpy below the liquid at the triple-point temperature or above the vapor at the upper temperature
//!   limit is an error that names the range; inside, the state is found (round trip with `pt`).
//! * Incompressible liquids: an error below the freezing point (solutions) or above the upper temperature limit and for
//!   a mass fraction outside the correlation range; a state a little inside the range is returned.
//!
//! The tolerances are the iteration tolerances of the solvers (10⁻⁹ on densities, 10⁻¹² on the critical point).

use omp::fluids::incomp::Liquid;
use omp::fluids::pure_fluid;

#[test]
fn saturation_and_flash_limits_of_the_pure_fluids() {
    for id in ["R134a", "R744", "R718", "R290"] {
        let f = pure_fluid(id).unwrap();
        // saturation temperature range
        let e = f.sat_t(0.97 * f.t_triple).unwrap_err();
        assert!(e.contains("below the triple point"), "{id}: {e}");
        assert!(f.sat_t(f64::NAN).is_err(), "{id}: NaN temperature");
        let tp = f.sat_t(f.t_triple).unwrap();
        assert!(
            tp.p > 0.0 && tp.p < 0.1 * f.pc && tp.rho_l > f.rhoc && tp.rho_v < f.rhoc,
            "{id}: triple point p {} ρ_l {} ρ_v {}",
            tp.p,
            tp.rho_l,
            tp.rho_v
        );
        let cp = f.sat_t(f.tc).unwrap();
        assert!(
            (cp.p / f.pc - 1.0).abs() < 1e-12
                && (cp.rho_l / f.rhoc - 1.0).abs() < 1e-12
                && (cp.rho_v / f.rhoc - 1.0).abs() < 1e-12,
            "{id}: critical point {:?}",
            cp
        );
        let e = f.sat_t(1.001 * f.tc).unwrap_err();
        assert!(e.contains("critical temperature"), "{id}: {e}");
        // saturation pressure range
        assert!(f.sat_p(0.0).is_err() && f.sat_p(-1e5).is_err(), "{id}: non-positive pressure");
        for p in [f.pc, 2.0 * f.pc, 50.0 * f.pc] {
            let s = f.sat_p(p).unwrap();
            assert!(
                (s.t / f.tc - 1.0).abs() < 1e-12 && (s.p / f.pc - 1.0).abs() < 1e-12,
                "{id}: p = {p} Pa clamps to the critical point, got {} K {} Pa",
                s.t,
                s.p
            );
        }

        // density: invalid states, stable root, forced branches
        assert!(
            f.rho_pt(-1.0, 300.0, None).is_err()
                && f.rho_pt(1e5, 0.0, None).is_err()
                && f.rho_pt(0.0, 300.0, None).is_err(),
            "{id}: invalid state accepted"
        );
        let t = 0.8 * f.tc;
        let s = f.sat_t(t).unwrap();
        let liquid = f.rho_pt(1.5 * s.p, t, None).unwrap();
        let vapor = f.rho_pt(0.5 * s.p, t, None).unwrap();
        assert!(
            liquid > s.rho_l && vapor < s.rho_v,
            "{id}: stable roots {liquid} / {vapor} vs saturated {} / {}",
            s.rho_l,
            s.rho_v
        );
        let rv = f.rho_pt(1.5 * s.p, t, Some(false)).unwrap();
        let rl = f.rho_pt(0.5 * s.p, t, Some(true)).unwrap();
        assert!((rv / s.rho_v - 1.0).abs() < 1e-9, "{id}: forced vapor above p_sat {rv} vs ρ_v,sat {}", s.rho_v);
        assert!((rl / s.rho_l - 1.0).abs() < 1e-9, "{id}: forced liquid below p_sat {rl} vs ρ_l,sat {}", s.rho_l);
        // supercritical: one density, rising with p, no jump at p_c
        let ts = 1.2 * f.tc;
        let rho: Vec<f64> = [0.5, 0.99, 1.0, 1.01, 2.0].iter().map(|k| f.rho_pt(k * f.pc, ts, None).unwrap()).collect();
        assert!(rho.windows(2).all(|w| w[1] > w[0]), "{id}: supercritical density not increasing with p: {rho:?}");
        assert!((rho[3] - rho[1]) / rho[2] < 0.1, "{id}: density jump across p_c at 1.2 T_c: {rho:?}");

        // enthalpy flash: outside the range an error, inside a round trip
        let p = 0.3 * f.pc;
        let st = f.pt(p, 1.3 * f.tc).unwrap();
        let back = f.ph(p, st.h).unwrap();
        assert!((back.t / st.t - 1.0).abs() < 1e-8, "{id}: ph round trip {} K vs {} K", back.t, st.t);
        let lo = f.ph(p, st.h - 1.0e7).unwrap_err();
        assert!(lo.contains("below the range"), "{id}: {lo}");
        let hi = f.ph(p, st.h + 1.0e9).unwrap_err();
        assert!(hi.contains("above the range"), "{id}: {hi}");
    }
}

#[test]
fn incompressible_liquids_refuse_states_outside_their_correlations() {
    for (name, x) in [("MEG", 0.3), ("MPG", 0.3), ("PMS1", 0.0)] {
        let l = Liquid::new(name, x).unwrap();
        let tf = l.t_freeze();
        assert!(l.props(tf + 2.0, 2e5).is_ok(), "{name}: a state 2 K above the freezing point {tf} K");
        let e = l.props(tf - 2.0, 2e5).unwrap_err();
        assert!(e.contains("outside"), "{name}: {e}");
        assert!(l.props(600.0, 2e5).is_err(), "{name}: 600 K is above the upper limit");
        assert!(l.t_ph(2e5, 1.0e9).is_err(), "{name}: an enthalpy far above the range gives a temperature error");
    }
    // concentration range of the solutions
    assert!(
        Liquid::new("MEG", 0.8).is_err() && Liquid::new("MPG", -0.1).is_err(),
        "mass fraction outside the correlation range"
    );
    assert!(Liquid::new("unobtainium", 0.3).is_err(), "unknown liquid");
}
