//! Droplet evaporation in quiescent dry air: the d²-law `d² = d0² − K t` with the Spalding number
//! `K = 8 ρ_g D_v ln(1 + B_M)/ρ_l` (Sh = 2).
//!
//! Water in air at 300 K, 1 atm (`ρ_g = 1.177`, `D_v = 2.5e-5 m²/s`, `ρ_l = 997`, `L_v = 2.26e6 J/kg`, Clausius–Clapeyron
//! `p_sat(300 K) = 4131.2 Pa`): `X_s = 0.04077`, `Y_s = 0.025760`, `B_M = Y_s/(1 − Y_s) = 0.026441`,
//! `K = 6.1618e-9 m²/s` (evaluated independently in numpy). A 50 µm droplet lives `d0²/K = 0.40573 s`.
//! * Isothermal droplet at 300 K: lifetime to 1e-6 relative (the update of `d²` is exact for the constant rate);
//!   at `t = t_life/2` the diameter satisfies `d² = d0²/2` (1e-9); the evaporated mass equals the droplet mass.
//! * Air saturated with vapor (`Y_∞ = 0.03 > Y_s`): `B_M < 0`, the droplet does not evaporate (diameter unchanged).
//! * Lumped droplet temperature: a 100 µm droplet cools from 300 K to the wet-bulb temperature of the model
//!   (279.93 K from `k_g(T_g − T) = ρ_g D_v L_v ln(1 + B_M(T))`, numpy bisection; tolerance 0.1 K at t = 1 s ≈ 7.5 heat-up
//!   times `ρ_l c_l d²/(12 k_g) = 0.13 s`), and between 1 s and 2 s its `d²` shrinks with `K(T_wb) = 1.874e-9 m²/s` (3 %).

use omp::cfd::spray::*;

fn cfg(evaporation: Evaporation, gas: Gas, t_end: f64) -> SprayConfig {
    SprayConfig {
        liquid: Liquid::water(),
        gas,
        evaporation,
        drag: true,
        gravity: [0.0; 3],
        dt_max: 0.05,
        cfl: 0.5,
        t_end,
        d_min: 0.0,
    }
}

fn quiescent() -> FrozenField {
    FrozenField::uniform([-1.0; 3], [2.0; 3], [0.0; 3])
}

#[test]
fn spray_d2_law_lifetime_and_wet_bulb() {
    let gas = Gas::air_300k();
    let liq = Liquid::water();
    let k_exact = 6.161_767e-9;
    let k = d2_law_constant(&liq, &gas, 300.0);
    assert!((k - k_exact).abs() < 1e-6 * k_exact, "K = {k} vs {k_exact}");
    let d0 = 50.0e-6;
    let t_life = d0 * d0 / k_exact;

    // lifetime
    let field = quiescent();
    let drop = Droplet::new([0.0; 3], [0.0; 3], d0, 300.0, 1.0);
    let res = simulate(&field, &cfg(Evaporation::Isothermal(300.0), gas, 2.0 * t_life), vec![drop.clone()], vec![]);
    let d = &res.droplets[0];
    assert_eq!(d.fate, Fate::Evaporated, "fate {:?}", d.fate);
    assert!((d.age - t_life).abs() < 1e-6 * t_life, "lifetime {} s vs d0²/K = {t_life} s", d.age);
    let m0 = liq.rho * std::f64::consts::PI * d0.powi(3) / 6.0;
    assert!((res.evaporated_mass - m0).abs() < 1e-9 * m0, "evaporated mass {} vs {m0}", res.evaporated_mass);

    // half-life: d² = d0²/2
    let res = simulate(&field, &cfg(Evaporation::Isothermal(300.0), gas, 0.5 * t_life), vec![drop], vec![]);
    let d = &res.droplets[0];
    assert_eq!(d.fate, Fate::Airborne);
    assert!((d.d * d.d - 0.5 * d0 * d0).abs() < 1e-6 * d0 * d0, "d² = {} vs {}", d.d * d.d, 0.5 * d0 * d0);

    // saturated air: B_M = 0
    // (saturated or supersaturated: Y_∞ above the surface value Y_s = 0.02576)
    let sat = Gas { y_inf: 0.03, ..gas };
    assert!(
        spalding_bm(&liq, &sat, 300.0) < 0.0 && d2_law_constant(&liq, &sat, 300.0) == 0.0,
        "K in saturated air {}",
        d2_law_constant(&liq, &sat, 300.0)
    );
    let res = simulate(
        &field,
        &cfg(Evaporation::Isothermal(300.0), sat, 1.0),
        vec![Droplet::new([0.0; 3], [0.0; 3], d0, 300.0, 1.0)],
        vec![],
    );
    assert_eq!(res.droplets[0].fate, Fate::Airborne);
    assert!((res.droplets[0].d - d0).abs() < 1e-12 * d0, "diameter at saturation {}", res.droplets[0].d);

    // lumped temperature: wet-bulb
    let t_wb = wet_bulb_temperature(&liq, &gas);
    assert!((t_wb - 279.928).abs() < 0.01, "wet-bulb temperature {t_wb} K");
    let big = Droplet::new([0.0; 3], [0.0; 3], 100.0e-6, 300.0, 1.0);
    let c1 = SprayConfig { dt_max: 0.02, d_min: 1e-9, ..cfg(Evaporation::Lumped, gas, 1.0) };
    let c2 = SprayConfig { t_end: 2.0, ..c1 };
    let r1 = simulate(&field, &c1, vec![big.clone()], vec![]);
    let r2 = simulate(&field, &c2, vec![big], vec![]);
    let (a, b) = (&r1.droplets[0], &r2.droplets[0]);
    assert!((a.t - t_wb).abs() < 0.1, "droplet temperature {} K vs wet bulb {t_wb} K", a.t);
    let slope = (a.d * a.d - b.d * b.d) / 1.0;
    let k_wb = 1.874_24e-9;
    assert!((slope - k_wb).abs() < 0.03 * k_wb, "d² slope {slope} vs K(T_wb) = {k_wb}");
}
