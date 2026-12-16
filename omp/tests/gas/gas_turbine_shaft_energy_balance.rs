//! Turbine on a Chrono shaft: choked swallowing capacity, isentropic efficiency over the blade-speed ratio, and the
//! power balance of the gas <-> shaft link.
//!
//! Setup: reservoir (4 bar, 300 K) -> turbine (equivalent nozzle A = 2·10⁻⁴ m², C_d = 1, tip radius 45 mm,
//! η_max = 0.8 at the blade-speed ratio 0.7) -> reservoir (1 bar); the turbine 'shaft' is wired to a Chrono shaft of
//! inertia J = 0.01 kg·m² that starts at 6900 rad/s (≈ 66 000 rpm) and has no other load.
//!
//! References (closed forms, air from the NASA polynomials of the Gas Setup mechanism):
//! * Choked nozzle flow (expansion ratio 4 > 1.893): ṁ = C_d·A·p0/√(R·T0)·√γ·(2/(γ+1))^((γ+1)/(2(γ−1)))
//!   (Anderson, Modern Compressible Flow, choked mass flow). Tolerance 0.3 %: the solver evaluates γ at the stagnation
//!   state, the reference at 300 K.
//! * Isentropic enthalpy drop Δh_s = h(T0) − h(T_s), T_s the frozen isentropic temperature at 1 bar, spouting
//!   velocity c_s = √(2 Δh_s), blade-speed ratio ω·r/c_s, and η = η_max·(1 − ((bsr − 0.7)/0.7)²) (the efficiency
//!   island of the component description). Shaft power P = ṁ·η·Δh_s. Tolerance 0.5 % on P (the channel is the
//!   value of the last rate evaluation of the step), 10⁻³ on η.
//! * Energy balance of the shaft: ½·J·(ω_end² − ω0²) = ∫P dt, with P evaluated from the reference above along the
//!   recorded speed history (trapezoid rule). The rotor accelerates (sign of the torque) and the instantaneous
//!   balance J·ω·dω/dt = P holds. Tolerance 1 %: Chrono and the gas network exchange the torque once per step
//!   (1 ms) and the speed changes by 1.5 % over the run.
//! * First law across the turbine: the enthalpy that enters the network at the supply reservoir minus the one that
//!   leaves at the exhaust reservoir equals the shaft power: 'enthalpy flow into network' of both reservoirs add up
//!   to P (1 %).

use crate::common::*;

const P0: f64 = 4.0e5;
const PB: f64 = 1.0e5;
const T0: f64 = 300.0;
const AREA: f64 = 2.0e-4;
const R_TIP: f64 = 0.045;
const ETA_MAX: f64 = 0.8;
const BSR_OPT: f64 = 0.7;
const J: f64 = 0.01;
const W0: f64 = 6900.0;
const T_END: f64 = 0.5;

fn model() -> Project {
    let mut b = B::new("turbine on a shaft", "");
    let sup = b.add(
        "gas_ambient",
        "Supply",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: P0 })), ("T", f(FnSpec::Const { v: T0 }))],
    );
    let tur = b.add(
        "gas_turbine",
        "Turbine",
        200.0,
        0.0,
        &[("area", n(AREA)), ("cd", n(1.0)), ("r_tip", n(R_TIP)), ("eta_max", n(ETA_MAX)), ("bsr_opt", n(BSR_OPT))],
    );
    let exh = b.add(
        "gas_ambient",
        "Exhaust",
        400.0,
        0.0,
        &[("p", f(FnSpec::Const { v: PB })), ("T", f(FnSpec::Const { v: T0 }))],
    );
    let spool = b.add("shaft", "Spool", 200.0, 150.0, &[("inertia", n(J)), ("speed0", n(W0))]);
    b.con(sup, "node", tur, "in");
    b.con(tur, "out", exh, "node");
    b.con(tur, "shaft", spool, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = T_END;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}

#[test]
fn turbine_power_balances_the_shaft_and_the_enthalpy_flows() {
    let r = run(&model(), 0);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let mix = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let g = mix.gamma(T0);
    let mdot_ref = AREA * P0 / (mix.r * T0).sqrt() * g.sqrt() * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
    let dh_s = mix.h(T0) - mix.h(mix.t_isentropic(T0, P0, PB));
    let c_s = (2.0 * dh_s).sqrt();
    let eta_of = |w: f64| (ETA_MAX * (1.0 - ((w * R_TIP / c_s - BSR_OPT) / BSR_OPT).powi(2))).clamp(0.0, ETA_MAX);
    let power_of = |w: f64| mdot_ref * eta_of(w) * dh_s;

    let w = channel(&r, "Spool", "speed");
    let k = w.len() - 1;
    // choked flow and pressure ratio
    let md = last(&r, "Turbine", "mass flow");
    assert!(rel(md, mdot_ref) < 3e-3, "mass flow {md} kg/s vs choked-nozzle value {mdot_ref} kg/s");
    let pr = last(&r, "Turbine", "pressure ratio");
    assert!(rel(pr, P0 / PB) < 1e-6, "pressure ratio {pr} vs {}", P0 / PB);
    // efficiency over the blade-speed ratio and shaft power
    let eta = last(&r, "Turbine", "efficiency");
    assert!((eta - eta_of(w[k])).abs() < 1e-3, "efficiency {eta} vs island formula {} at {} rad/s", eta_of(w[k]), w[k]);
    let p = last(&r, "Turbine", "power");
    assert!(rel(p, power_of(w[k])) < 5e-3, "power {p} W vs ṁ·η·Δh_s = {} W", power_of(w[k]));
    // the rotor speeds up (sign of the torque) monotonically
    assert!(w[k] > W0 + 50.0, "speed {} rad/s did not rise above {W0}", w[k]);
    assert!(w.windows(2).all(|x| x[1] >= x[0] - 1e-9), "speed is not monotonic: {w:?}");
    // energy balance over the run
    let de = 0.5 * J * (w[k] * w[k] - W0 * W0);
    let e_ref: f64 = (0..k).map(|i| 0.5 * (power_of(w[i]) + power_of(w[i + 1])) * (r.time[i + 1] - r.time[i])).sum();
    assert!(rel(de, e_ref) < 1e-2, "kinetic energy gain {de} J vs ∫P dt = {e_ref} J");
    // instantaneous balance J·ω·dω/dt = P
    let acc = last(&r, "Spool", "acceleration");
    assert!(acc > 0.0, "acceleration {acc} rad/s²");
    assert!(rel(J * w[k] * acc, p) < 1e-2, "J·ω·α = {} W vs turbine power {p} W", J * w[k] * acc);
    // first law over the gas path: the reservoirs' enthalpy flows add up to the shaft power
    let hs = last(&r, "Supply", "enthalpy flow into network");
    let he = last(&r, "Exhaust", "enthalpy flow into network");
    assert!(rel(hs + he, p) < 1e-2, "enthalpy balance {} W vs shaft power {p} W", hs + he);
}
