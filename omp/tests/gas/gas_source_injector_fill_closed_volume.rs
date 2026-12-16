//! Mass and energy bookkeeping of the gas sources: Acoustic Source (volume velocity) and Injector (mass flow of a given
//! composition and temperature) filling a closed, rigid, adiabatic volume.
//!
//! 1. Volume-velocity source. The source adds the mass ṁ = ρ_node·q at the enthalpy of the node gas itself
//!    (component help), so with a rigid volume V (ρ = m/V) and h = c_p·T:
//!      dm/dt = m·q/V  ->  m = m0·exp(q·t/V);   d(m c_v T) = c_p·T·dm  ->  T = T0·(m/m0)^(γ−1);
//!      p = ρ·R·T  ->  p = p0·(m/m0)^γ = p0·exp(γ·q·t/V).
//!    Setup: q = 1 L/s into V = 1 L from 1 atm, 300 K for 0.2 s (q·t/V = 0.2). The reference γ is the mean of the
//!    values at the start and end temperatures (γ drifts from 1.400 to 1.397); tolerance 0.3 % on p and T ratios
//!    (the observed deviations are 0.03 %: the variable γ and the 1 ms step), 0.1 % on the mass ratio (exact law).
//!    The mass flow channel of the source is ρ·q = m·q/V.
//! 2. Injector. 2 g/s of CO2 at 400 K for 1 s into V = 5 L of air at 1 atm, 300 K (5.86 g). Rigid adiabatic volume,
//!    energy: U_final = U_air(300 K) + m_inj·h_CO2(400 K), with the NASA polynomials of the Gas Setup mechanism for
//!    the species (the same ones as in the solver, so the reference differs only by the ODE integration of the fill):
//!    the final temperature T solves m_tot·e_mix(T) = U_air + m_inj·h_CO2(400), p = m_tot·R_mix·T/V, X_CO2 = n_CO2/n_tot
//!    and the mass is m_0 + ∫ṁ dt. Tolerance 10⁻³ on T, p and X_CO2 (observed 10⁻⁵ to 10⁻⁶), and 10⁻⁶ on the mass.
//!    The reference value of the Python/NASA check done while writing the test: T = 352.038 K, p = 1.45504 bar,
//!    X_CO2 = 0.18284.

use crate::common::*;

#[test]
fn volume_velocity_source_fills_a_closed_volume_exponentially() {
    let (q, v, t_end) = (1.0e-3, 1.0e-3, 0.2);
    let mut b = B::new("source into a closed volume", "");
    let s = b.add("gas_source", "Speaker", 0.0, 0.0, &[("q", f(FnSpec::Const { v: q }))]);
    let tank = b.add(
        "gas_volume",
        "Tank",
        200.0,
        0.0,
        &[
            ("v", n(v)),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("comp", ch("Mole fractions")),
            ("x", Value::Text("O2:1, N2:3.76".into())),
        ],
    );
    b.con(s, "node", tank, "a");
    let st = &mut b.p.study;
    st.kind = StudyKind::Transient;
    st.gravity = [0.0; 3];
    st.t_end = t_end;
    st.dt = 1e-3;
    st.out_dt = 0.02;
    let r = run(&b.p, 0);
    let (m, p, t, md) = (
        channel(&r, "Tank", "mass"),
        channel(&r, "Tank", "pressure"),
        channel(&r, "Tank", "temperature"),
        channel(&r, "Speaker", "mass flow"),
    );
    let k = m.len() - 1;
    let tt = r.time[k];
    assert!((tt - t_end).abs() < 1e-9);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    // γ of air at the mean temperature of the fill
    let air = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let g = 0.5 * (air.gamma(t[0]) + air.gamma(t[k]));
    let grow = (q * tt / v).exp();
    assert!(rel(m[k] / m[0], grow) < 1e-3, "mass ratio {} vs exp(q·t/V) = {grow}", m[k] / m[0]);
    assert!(rel(p[k] / p[0], grow.powf(g)) < 3e-3, "pressure ratio {} vs exp(γ·q·t/V) = {}", p[k] / p[0], grow.powf(g));
    assert!(
        rel(t[k] / t[0], grow.powf(g - 1.0)) < 3e-3,
        "temperature ratio {} vs exp((γ−1)·q·t/V) = {}",
        t[k] / t[0],
        grow.powf(g - 1.0)
    );
    // mass flow of the source is ρ·q and integrates to the mass gain
    assert!(rel(md[k], m[k] * q / v) < 2e-3, "source mass flow {} kg/s vs ρ·q = {} kg/s", md[k], m[k] * q / v);
    let dm: f64 = (0..k).map(|i| 0.5 * (md[i] + md[i + 1]) * (r.time[i + 1] - r.time[i])).sum();
    assert!(rel(dm, m[k] - m[0]) < 2e-3, "∫ṁ dt = {dm} kg vs mass gain {} kg", m[k] - m[0]);
}

#[test]
fn injector_fills_a_closed_volume_with_the_energy_balance_of_its_stream() {
    let (v, p0, t0, t_inj, md, t_end) = (5.0e-3, 101325.0, 300.0, 400.0, 2.0e-3, 1.0);
    let mut b = B::new("CO2 injector into air", "");
    let inj = b.add(
        "gas_injector",
        "Supply",
        0.0,
        0.0,
        &[("species", Value::Text("CO2".into())), ("flow", f(FnSpec::Const { v: md })), ("T", n(t_inj))],
    );
    let tank = b.add(
        "gas_volume",
        "Tank",
        200.0,
        0.0,
        &[
            ("v", n(v)),
            ("p0", n(p0)),
            ("T0", n(t0)),
            ("comp", ch("Mole fractions")),
            ("x", Value::Text("O2:1, N2:3.76".into())),
        ],
    );
    b.add("gas_setup", "GasSetup", 0.0, 200.0, &[("species_out", Value::Text("O2, N2, CO2".into()))]);
    b.con(inj, "node", tank, "a");
    let st = &mut b.p.study;
    st.kind = StudyKind::Transient;
    st.gravity = [0.0; 3];
    st.t_end = t_end;
    st.dt = 1e-3;
    st.out_dt = 0.1;
    let r = run(&b.p, 0);

    // reference: rigid adiabatic fill, U_final = U_air + m_inj·h_CO2(T_inj)
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let y_air = mech.y_of_x("O2:1, N2:3.76").unwrap();
    let y_co2 = mech.y_of_x("CO2:1").unwrap();
    let air = mech.mix(&y_air);
    let co2 = mech.mix(&y_co2);
    let m_air = p0 * v / (air.r * t0);
    let m_inj = md * t_end;
    let m_tot = m_air + m_inj;
    let y_f: Vec<f64> = y_air.iter().zip(&y_co2).map(|(a, c)| (m_air * a + m_inj * c) / m_tot).collect();
    let fin = mech.mix(&y_f);
    let u_tot = m_air * air.e(t0) + m_inj * co2.h(t_inj);
    let t_ref = fin.t_from_e(u_tot / m_tot, 330.0);
    let p_ref = m_tot * fin.r * t_ref / v;
    let x = mech.y_to_x(&y_f);
    let x_co2 = x[mech.index("CO2").unwrap()];

    assert!(
        rel(last(&r, "Supply", "injected mass"), m_inj) < 1e-6,
        "injected mass {} kg vs {m_inj} kg",
        last(&r, "Supply", "injected mass")
    );
    assert!(
        rel(last(&r, "Supply", "mass flow"), md) < 1e-6,
        "injector mass flow {} kg/s",
        last(&r, "Supply", "mass flow")
    );
    let m = channel(&r, "Tank", "mass");
    let k = m.len() - 1;
    assert!(rel(m[k] - m[0], m_inj) < 1e-6, "mass gain {} kg vs {m_inj} kg", m[k] - m[0]);
    let (t, p, xc) = (last(&r, "Tank", "temperature"), last(&r, "Tank", "pressure"), last(&r, "Tank", "X CO2"));
    assert!(rel(t, t_ref) < 1e-3, "final temperature {t} K vs energy balance {t_ref} K");
    assert!(rel(p, p_ref) < 1e-3, "final pressure {p} Pa vs {p_ref} Pa");
    assert!(rel(xc, x_co2) < 1e-3, "CO2 mole fraction {xc} vs {x_co2}");
    // the injected CO2 and the compression heat the gas, but not beyond the injection temperature plus the compression heat
    assert!(t > t0 && t < t_inj + 100.0, "T = {t} K");
}
