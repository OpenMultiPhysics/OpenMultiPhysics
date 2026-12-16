//! Tank blowdown through a choked orifice: ṁ = Cd·A·p0·√(γ/(R·T0))·(2/(γ+1))^((γ+1)/(2(γ−1))).

use crate::common::*;

#[test]
fn blowdown_choked_mass_flow_and_pressure_decay() {
    let p = demo_id("gas_blowdown");
    let r = run(&p, 0);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let y = mech.y_of_x("O2:1, N2:3.76").unwrap();
    let mix = mech.mix(&y);
    let (cd, d) = (0.8, 0.005);
    let area = std::f64::consts::PI * d * d / 4.0;
    let choked = |p0: f64, t0: f64| {
        let g = mix.gamma(t0);
        cd * area * p0 * (g / (mix.r * t0)).sqrt() * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)))
    };
    let pt = channel(&r, "Tank", "pressure");
    let tt = channel(&r, "Tank", "temperature");
    let md = channel(&r, "Orifice", "mass flow");
    // first output after the start (the flow develops within the first step)
    let m1 = md[1];
    let m1_th = choked(pt[1], tt[1]);
    assert!(rel(m1, m1_th) < 0.02, "mass flow {m1} kg/s vs choked {m1_th} kg/s");
    // initial flow (tank at 10 bar, 300 K)
    let m0_th = choked(1e6, 300.0);
    let mmax = md.iter().cloned().fold(0.0, f64::max);
    assert!(rel(mmax, m0_th) < 0.03, "initial flow {mmax} vs {m0_th} kg/s");
    // still choked at 5 bar (t = 1 … 2 s): compare as well
    let k = r.time.iter().position(|t| *t >= 1.5).unwrap();
    assert!(pt[k] > 2.0 * 101325.0);
    assert!(
        rel(md[k], choked(pt[k], tt[k])) < 0.02,
        "mass flow {} vs {} at p = {} Pa",
        md[k],
        choked(pt[k], tt[k]),
        pt[k]
    );
    // monotonic emptying
    assert!(pt.windows(2).all(|w| w[1] <= w[0] + 1e-3), "tank pressure not monotonic");
    assert!(pt[0] > 9.99e5 && *pt.last().unwrap() < 1.05 * 101325.0, "end pressure {}", pt.last().unwrap());
    // isentropic expansion of the remaining gas: T = T0·(p/p0)^((γ−1)/γ) (adiabatic tank)
    let tk = 300.0 * (pt[k] / 1e6).powf(0.4 / 1.4);
    assert!(rel(tt[k], tk) < 0.01, "tank temperature {} K vs isentropic {tk} K", tt[k]);
}
