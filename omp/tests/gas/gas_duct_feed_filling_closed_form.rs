//! Reactive duct fed through its distributed injectors from a plenum: choked injection rate and the closed-volume
//! first law of the fill.
//!
//! Setup: a closed (both ends wall, no exit) frozen air duct, length 0.3 m, cross-section 2·10⁻³ m² (V = 0.6 L), at
//! 1 bar, 300 K, fed along its length through an injector slot of 10⁻⁴ m²/m (3·10⁻⁵ m² in all, C_d = 0.7) from a
//! plenum at 6 bar, 300 K. While the duct pressure stays below 0.528·6 bar = 3.17 bar the slot is choked:
//!   ṁ_inj = C_d·A_inj·L·p0/√(R·T0)·√γ·(2/(γ+1))^((γ+1)/(2(γ−1)))        (Anderson, Modern Compressible Flow, choked mass flow),
//! independent of the duct state: 0.029336 kg/s, constant. Over 30 ms the duct pressure rises from 1 to 2.77 bar
//! (still choked) and the mass inside from m0 = p0·V/(R·T0) by ṁ·t.
//! First law of the closed rigid adiabatic volume filled with gas of the plenum enthalpy h(T0) (no wall heat transfer):
//!   m·e(T) = m0·e(T0) + ṁ·t·h(T0),   p = m·R(T)·T/V,    m = m0 + ṁ·t,
//! with the NASA polynomials of the Gas Setup mechanism (the species data of the solver). The fill is slow against the
//! acoustics of the duct (the transit time is 0.9 ms), so the pressure is uniform and the 'pressure mid' probe and the
//! end temperature represent the volume average. The flow rate and the end state at t = 10, 20, 30 ms are checked to
//! 0.2 % (the observed agreement is about 10⁻⁵; the margin is for the wave motion of the 60 finite volumes).

use crate::common::*;

const L: f64 = 0.3;
const AREA: f64 = 2.0e-3;
const INJ: f64 = 1.0e-4;
const CD: f64 = 0.7;
const P_FEED: f64 = 6.0e5;
const T0: f64 = 300.0;
const P0: f64 = 1.0e5;

#[test]
fn duct_fill_through_the_injector_slot_follows_the_choked_rate_and_first_law() {
    let mut b = B::new("duct filled through the injector slot", "");
    let duct = b.add(
        "gas_duct",
        "Duct",
        200.0,
        0.0,
        &[
            ("length", n(L)),
            ("area", n(AREA)),
            ("ncells", i(60)),
            ("inj_area", n(INJ)),
            ("inj_cd", n(CD)),
            ("exit_area", n(0.0)),
            ("chem", ch("None (frozen)")),
            ("ignite", Value::Bool(false)),
            ("friction", ch("Frictionless")),
            ("p0", n(P0)),
            ("T0", n(T0)),
            ("comp", ch("Air (Gas Setup oxidizer)")),
        ],
    );
    let plenum = b.add(
        "gas_ambient",
        "Plenum",
        200.0,
        200.0,
        &[("p", f(FnSpec::Const { v: P_FEED })), ("T", f(FnSpec::Const { v: T0 }))],
    );
    b.add("gas_setup", "GasSetup", 0.0, 200.0, &[("species_out", Value::Text(String::new()))]);
    b.con(duct, "feed", plenum, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.03;
    s.dt = 2e-5;
    s.out_dt = 1e-3;
    let r = run(&b.p, 0);

    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let air = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let g = air.gamma(T0);
    let md =
        CD * INJ * L * P_FEED / (air.r * T0).sqrt() * g.sqrt() * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
    let vol = AREA * L;
    let m0 = P0 * vol / (air.r * T0);

    // choked injection: constant and equal to the nozzle formula
    let inj = channel(&r, "Duct", "injected mass flow");
    let k = inj.len() - 1;
    for x in &inj[k / 3..] {
        assert!(rel(*x, md) < 2e-3, "injected mass flow {x} kg/s vs choked value {md} kg/s");
    }
    // closed-volume first law at three times
    let (pm, ta) = (channel(&r, "Duct", "pressure mid"), channel(&r, "Duct", "temperature a"));
    for t_chk in [0.01, 0.02, 0.03] {
        let j =
            r.time.iter().position(|t| (*t - t_chk).abs() < 1e-9).unwrap_or_else(|| panic!("no sample at {t_chk} s"));
        let m = m0 + md * t_chk;
        let u = m0 * air.e(T0) + md * t_chk * air.h(T0);
        let t_ref = air.t_from_e(u / m, 330.0);
        let p_ref = m * air.r * t_ref / vol;
        assert!(rel(ta[j], t_ref) < 2e-3, "t = {t_chk} s: temperature {} K vs first law {t_ref} K", ta[j]);
        assert!(rel(pm[j], p_ref) < 2e-3, "t = {t_chk} s: pressure {} Pa vs first law {p_ref} Pa", pm[j]);
    }
    assert!(pm[k] < 0.528 * P_FEED, "the slot left the choked regime: {} Pa", pm[k]);
}
