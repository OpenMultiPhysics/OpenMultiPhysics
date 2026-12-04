//! Hydrogen–air perfectly stirred reactor (Cantera GRI-Mech kinetics in a gas volume, the gas part of the
//! `cfd_chem_reactor_wall_3d` example) with its shell held at a fixed temperature: the burned gas leaves at the
//! temperature of the steady energy balance of a stirred reactor with wall heat loss,
//!     ṁ·(h_burned(T) − h_feed) + h·A·(T − T_w) = 0,
//! with the enthalpies of the complete-combustion products (no dissociation at about 1 700 K). The chemistry is
//! operator-split from the flow, so this checks the chemistry sub-steps at a study step of 10 ms against a residence
//! time of about 60 ms: without them the gas ran about 100 K too hot, the wall heat was 9 % low and 7 % of the fuel
//! left unburned. Also checks the energy balance of the gas network (enthalpy flow out = −wall heat flow, the
//! feed being at the reference enthalpy), the heat release rate against ṁ·y_H2·LHV and the 'outflow temperature'
//! channel of the exhaust boundary (an Ambient / Open End at 300 K on the outlet orifice: the example's CFD Gas Inlet is
//! dropped with the CFD components). Skipped without Cantera.

use crate::common::*;

#[test]
fn stirred_reactor_temperature_follows_the_energy_balance() {
    if !omp::gas::cantera::available() {
        eprintln!("skipped: Cantera is not linked");
        return;
    }
    let mut p = demo_id("cfd_chem_reactor_wall_3d");
    // the gas network and the shell only; the shell is held at a fixed temperature by a huge heat capacity
    let drop: Vec<u32> = p.components.iter().filter(|c| c.kind.starts_with("cfd_")).map(|c| c.id).collect();
    p.components.retain(|c| !drop.contains(&c.id));
    p.connections.retain(|x| !drop.contains(&x.a.comp) && !drop.contains(&x.b.comp));
    // the CFD Gas Inlet that vented the exhaust into the duct is gone with them: an open end at the atmosphere of the
    // Gas Setup (101 325 Pa, 300 K) takes its place at the outlet orifice (the exhaust reservoir of the energy balance)
    let outlet = p.components.iter().find(|c| c.name == "Outlet").unwrap().id;
    let exhaust = p.add("gas_ambient", [600.0, 0.0]);
    p.rename(exhaust, "Exhaust");
    p.connect((outlet, "b"), (exhaust, "node"));
    p.cases.cases.truncate(1);
    p.cases.params.clear();
    let shell = p.components.iter().find(|c| c.name == "Shell").unwrap().id;
    let t_w = 484.0;
    p.set(shell, "c", Value::Num(1e12));
    p.set(shell, "T0", Value::Num(t_w));
    p.study.t_end = 2.0;
    p.study.dt = 0.01;
    p.study.out_dt = 0.1;
    let r = run(&p, 0);

    // theory: the numbers of the example (feed 0.15 g/s of stoichiometric H2–air at 300 K, h·A = 25 × 6.5e-3 W/K)
    let (mdot, ha) = (1.5e-4, 25.0 * 6.5e-3);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let y_f = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).unwrap();
    let y_b = mech.complete_combustion(&y_f).unwrap();
    let (mix_f, mix_b) = (mech.mix(&y_f), mech.mix(&y_b));
    let h_f = mix_f.h(300.0);
    let balance = |t: f64| mdot * (mix_b.h(t) - h_f) + ha * (t - t_w);
    let (mut lo, mut hi) = (1200.0, 2400.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if balance(mid) > 0.0 { hi = mid } else { lo = mid }
    }
    let t_theory = 0.5 * (lo + hi);
    let q_theory = ha * (t_theory - t_w);
    assert!((1650.0..1800.0).contains(&t_theory), "theory {t_theory} K");

    let t = last(&r, "Reactor", "temperature");
    assert!(rel(t, t_theory) < 0.015, "reactor temperature {t} K vs energy balance {t_theory} K");
    // well below the 2 380 K flame temperature, nearly complete burning
    assert!(last(&r, "Reactor", "X H2O") > 0.33 && last(&r, "Reactor", "X H2") < 0.01);
    // wall heat flow (into the shell: negative from the gas) and heat release
    let q_wall = -last(&r, "Reactor", "wall heat flow");
    assert!(rel(q_wall, q_theory) < 0.05, "wall heat {q_wall} W vs {q_theory} W");
    let lhv_h2 = mech.lhv(mech.index("H2").unwrap());
    let q_chem = mdot * y_f[mech.index("H2").unwrap()] * lhv_h2;
    let hrr = last(&r, "Reactor", "heat release rate");
    assert!(hrr > 0.95 * q_chem && hrr < 1.02 * q_chem, "heat release {hrr} W vs {q_chem} W");
    // the gas network conserves energy: what enters with the feed minus the wall heat leaves with the exhaust
    // (the enthalpy flow into the network from the boundary is the negative of that)
    let h_out = last(&r, "Exhaust", "enthalpy flow into network");
    assert!(rel(h_out, q_wall - mdot * h_f) < 0.03, "exhaust enthalpy flow {h_out} W vs wall heat {q_wall} W");
    // the exhaust gas has the temperature of the reactor; the boundary temperature is the atmosphere's
    let t_out = last(&r, "Exhaust", "outflow temperature");
    assert!(rel(t_out, t) < 0.01, "outflow temperature {t_out} K vs reactor {t} K");
    assert!((last(&r, "Exhaust", "boundary temperature") - 300.0).abs() < 1e-9);
}
