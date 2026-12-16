//! Secondary fluids: ethylene and propylene glycol solutions (Melinder 2010 polynomials as in CoolProp's
//! incompressible library, mass fraction 0–0.6) and the silicone-oil dielectric coolant PMS1 against
//! CoolProp 8.1.0, the freezing points of the 30 % solutions (ASHRAE Handbook: −15 °C MEG, −13 °C MPG
//! approximately), h consistent with c_p, and the T(p, h) inversion.

use omp::fluids::incomp::Liquid;

#[test]
fn glycol_and_dielectric_properties() {
    let rel = |a: f64, b: f64| (a / b - 1.0).abs();
    // (liquid, x, ρ, c_p, λ, η) at 300 K, 2 bar, CoolProp 8.1.0 (INCOMP::MEG-30% etc.)
    for (name, x, r) in [
        ("MEG", 0.3, [1035.13, 3738.19, 0.47121, 0.0017821]),
        ("MPG", 0.3, [1020.50, 3875.43, 0.44995, 0.0023301]),
        ("PMS1", 0.0, [901.6, 1668.94, 0.122276, 0.0025648]),
    ] {
        let l = Liquid::new(name, x).unwrap();
        let p = l.props(300.0, 2e5).unwrap();
        // reference values printed to 5–6 digits: rounding up to 1e-5
        for (v, rv, what) in [(p.rho, r[0], "ρ"), (p.cp, r[1], "c_p"), (p.k, r[2], "λ"), (p.mu, r[3], "η")] {
            assert!(rel(v, rv) < 2e-5, "{name}-{x}: {what} {v} vs CoolProp {rv}");
        }
        assert!((p.pr - p.mu * p.cp / p.k).abs() < 1e-9 * p.pr);
        // h(T) is the integral of c_p (at p_ref = 1 atm, where the flow-work term (p − p_ref)/ρ(T) vanishes):
        // central difference, O(dT²) truncation
        let dh = (l.props(300.5, 101325.0).unwrap().h - l.props(299.5, 101325.0).unwrap().h) / 1.0;
        assert!(rel(dh, p.cp) < 1e-6, "{name}: dh/dT {dh} vs c_p {}", p.cp);
        let t = l.t_ph(2e5, p.h).unwrap();
        assert!((t - 300.0).abs() < 1e-6, "{name}: T(p, h) = {t}");
    }
    let tf = Liquid::new("ethylene glycol", 0.3).unwrap().t_freeze() - 273.15;
    assert!((tf + 15.0).abs() < 1.0, "MEG-30 % freezes at {tf} °C");
    let tf = Liquid::new("PG", 0.3).unwrap().t_freeze() - 273.15;
    assert!((tf + 13.0).abs() < 1.0, "MPG-30 % freezes at {tf} °C");
    // more glycol: lower freezing point, higher viscosity
    let (a, b) = (Liquid::new("MEG", 0.2).unwrap(), Liquid::new("MEG", 0.5).unwrap());
    assert!(b.t_freeze() < a.t_freeze() - 20.0 && b.viscosity(280.0) > 2.0 * a.viscosity(280.0));
    // below the freezing point or outside the concentration range: an error
    assert!(Liquid::new("MEG", 0.3).unwrap().props(250.0, 1e5).is_err());
    assert!(Liquid::new("MEG", 0.8).is_err());
}
