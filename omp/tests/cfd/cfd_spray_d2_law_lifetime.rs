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

use crate::common::assert_abs_below;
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
    assert_abs_below(t_wb, 279.928, 0.01, "wet-bulb temperature [K]");
    let big = Droplet::new([0.0; 3], [0.0; 3], 100.0e-6, 300.0, 1.0);
    let c1 = SprayConfig { dt_max: 0.02, d_min: 1e-9, ..cfg(Evaporation::Lumped, gas, 1.0) };
    let c2 = SprayConfig { t_end: 2.0, ..c1 };
    let r1 = simulate(&field, &c1, vec![big.clone()], vec![]);
    let r2 = simulate(&field, &c2, vec![big], vec![]);
    let (a, b) = (&r1.droplets[0], &r2.droplets[0]);
    assert_abs_below(a.t, t_wb, 0.1, "droplet temperature vs wet bulb [K]");
    let slope = (a.d * a.d - b.d * b.d) / 1.0;
    let k_wb = 1.874_24e-9;
    assert!((slope - k_wb).abs() < 0.03 * k_wb, "d² slope {slope} vs K(T_wb) = {k_wb}");
}


// Merged from cfd/cfd_spray_d2_law_hot_pressurised_gas.rs
mod merged_cfd_spray_d2_law_hot_pressurised_gas {
    // Droplet lifetime in hot, pressurised gas against the textbook d²-law closed form: `d(d²)/dt = -K` with the Spalding
    // number `K = 8 ρ_g D_v ln(1 + B_M)/ρ_l` (Sh = 2) and `B_M = (Y_s - Y_∞)/(1 - Y_s)`, where the surface vapour mass
    // fraction follows from the mole fraction `x_s = p_sat(T_d)/p` (Clausius-Clapeyron from the liquid model's reference
    // point) and `Y_s = x_s M_v/(x_s M_v + (1 - x_s) M_g)`.
    //
    // Case: a 20 µm water droplet held at 360 K (isothermal) in dry gas at 900 K, 40 bar (`ρ_g = 14.8`, `M_g = 0.029`) moving
    // with a frozen uniform field. At `T_d = 360 K`: `p_sat = 62.74 kPa`, `x_s = 0.01568`, `B_M = 0.009899`,
    // `K = 2.924e-8 m²/s`, lifetime `d0²/K = 13.68 ms`. The d² update is exact for the constant rate, so the simulated
    // evaporation age must equal the closed form to 1e-3 (the step is `dt_max = 0.1 ms`, 0.7 % of the lifetime).
    // The complementary low-pressure, ambient-temperature case is `cfd_spray_d2_law_lifetime`.

    use crate::common::{assert_rel_below, measure};

    #[test]
    fn droplet_lifetime_in_hot_pressurised_gas_follows_the_d2_law() {
        let hot_gas = omp::cfd::spray::Gas {
            rho: 14.8,
            mu: 3.9e-5,
            k: 0.062,
            cp: 1120.0,
            t: 900.0,
            y_inf: 0.0,
            m_g: 0.029,
            p: 4.0e6,
        };
        let liq = omp::cfd::spray::Liquid::water();
        let d0 = 20.0e-6;
        let (t_drop, r_gas) = (360.0_f64, 8.314_462_618_f64);
        let p_sat = liq.p_ref * (-(liq.l_v * liq.m_v / r_gas) * (1.0 / t_drop - 1.0 / liq.t_boil)).exp();
        let x_s = p_sat / hot_gas.p;
        let y_s = x_s * liq.m_v / (x_s * liq.m_v + (1.0 - x_s) * hot_gas.m_g);
        let b_m = (y_s - hot_gas.y_inf) / (1.0 - y_s);
        let k_evap = 8.0 * hot_gas.rho * liq.d_v * (1.0 + b_m).ln() / liq.rho;
        let t_life_exact = d0 * d0 / k_evap;
        let field = omp::cfd::spray::FrozenField::uniform([-0.2; 3], [0.4; 3], [0.0; 3]);
        let cfg = omp::cfd::spray::SprayConfig {
            liquid: liq,
            gas: hot_gas,
            evaporation: omp::cfd::spray::Evaporation::Isothermal(360.0),
            drag: true,
            gravity: [0.0; 3],
            dt_max: 1e-4,
            cfl: 0.5,
            t_end: 2.0 * t_life_exact,
            d_min: 0.0,
        };
        let drop = omp::cfd::spray::Droplet::new([0.0; 3], [0.0; 3], d0, 360.0, 1.0);
        let sres = omp::cfd::spray::simulate(&field, &cfg, vec![drop], vec![]);
        assert_eq!(sres.droplets[0].fate, omp::cfd::spray::Fate::Evaporated);
        let age = sres.droplets[0].age;
        measure("droplet_lifetime_s", age, t_life_exact);
        assert_rel_below(age, t_life_exact, 1e-3, "droplet lifetime vs d2-law");
    }
}
