//! Critical points: CO2 (Span & Wagner 1996: T_c = 304.1282 K, p_c = 7.3773 MPa, ρ_c = 467.6 kg/m³) and water
//! (IAPWS-95: 647.096 K, 22.064 MPa, 322 kg/m³) from the equation of state, i.e. p(T_c, ρ_c) and
//! (∂p/∂ρ)_T = 0 there, and the saturation curve closing on the critical point. For the pseudo-pure R-410A the
//! critical point is that of the equation of state itself (found numerically), not the tabulated one.

use omp::fluids::pure_fluid;

#[test]
fn critical_points_of_the_equations_of_state() {
    for (id, tc, pc, rhoc) in [("R744", 304.1282, 7.3773e6, 467.6), ("R718", 647.096, 22.064e6, 322.0)] {
        let f = pure_fluid(id).unwrap();
        assert!((f.tc - tc).abs() < 1e-3 && (f.rhoc / rhoc - 1.0).abs() < 1e-3, "{id}: T_c {} ρ_c {}", f.tc, f.rhoc);
        // published p_c to 5 digits
        let p = f.p(tc, f.rhoc);
        assert!((p / pc - 1.0).abs() < 1e-5, "{id}: p(T_c, ρ_c) = {p} Pa, reference {pc}");
        // the critical point is a horizontal inflection of the critical isotherm: (∂p/∂ρ)_T ≈ 0 relative to
        // the ideal-gas value R·T_c (both EOS are constrained to it: measured 1e-11)
        let dp = f.crit_dpdrho() / (f.r * f.tc);
        assert!(dp.abs() < 1e-6, "{id}: (∂p/∂ρ)_T/(R T_c) = {dp} at the critical point");
        // saturation closes on it with the critical scaling |ρ − ρ_c|/ρ_c ≈ B·(1 − T/T_c)^β (β ≈ 0.326,
        // B ≈ 1.8–2): at 0.9999 T_c about 0.09 on both sides, and p_sat ≈ p_c − (dp/dT)·ΔT, i.e.
        // (T_c/p_c)·(dp/dT) ≈ 7 times 1e-4 below p_c
        let s = f.sat_t(0.9999 * f.tc).unwrap();
        let (dl, dv) = (s.rho_l / f.rhoc - 1.0, 1.0 - s.rho_v / f.rhoc);
        assert!(dl > 0.05 && dl < 0.15 && dv > 0.05 && dv < 0.15, "{id}: ρ_l {} ρ_v {} near T_c", s.rho_l, s.rho_v);
        assert!(s.p < f.pc && (s.p / f.pc - 1.0).abs() < 1.5e-3, "{id}: p_sat near T_c {} vs p_c {}", s.p, f.pc);
    }
    // pseudo-pure R-410A: critical point of its EOS (tabulated 344.494 K / 4.9012 MPa for the blend)
    let f = pure_fluid("R410A").unwrap();
    assert!(
        (f.tc - 344.446).abs() < 0.01 && (f.pc / 4.8963e6 - 1.0).abs() < 1e-3,
        "R-410A EOS critical point {} K {} Pa",
        f.tc,
        f.pc
    );
    assert!(
        (f.crit_dpdrho() / (f.r * f.tc)).abs() < 1e-6,
        "R-410A: (∂p/∂ρ)_T at the EOS critical point {}",
        f.crit_dpdrho()
    );
    assert!(f.sat_t(0.999 * f.tc).is_ok(), "R-410A saturation up to 0.999 T_c");
}
