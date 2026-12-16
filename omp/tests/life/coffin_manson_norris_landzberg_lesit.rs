//! Thermal-cycling life laws.
//! * Coffin-Manson with n = 2: life ratio for dT_test = 100 K, dT_use = 40 K is (100/40)^2 = 6.25.
//! * Norris-Landzberg (SnPb: n = 1.9, m = 1/3, Ea/k = 1414 K), test 100 K at 24 cycles/day, Tmax 398.15 K, use 40 K at 2 cycles/day, Tmax 348.15 K:
//!   N_use / N_test = 2.5^1.9 (2/24)^(1/3) exp[1414 (1/348.15 - 1/398.15)] = 4.148275; SAC (2.65, 0.136, 2185 K): 17.78530.
//!   A lower frequency, i.e. a longer dwell, shortens the life (factor (f/f_ref)^m).
//! * LESIT with the constants of Held et al. (1997), A = 3.025e5, alpha = -5.039, Ea = 9.89e-20 J (0.6172852 eV):
//!   N(dT = 60 K, Tjm = 380 K) = 3.025e5 * 60^-5.039 * exp(Ea/(kB Tjm)) = 50981.4999 (kB = 8.617333262e-5 eV/K,
//!   Ea/(kB Tjm) = 18.8508).
//! * Bayerer (CIPS 2008): dT = 80 K, Tjmin = 313.15 K, t_on = 1 s, 10 A per foot, 1200 V, 300 um: 373762.78.

use crate::common::*;
use omp::life::thermal::*;

#[test]
fn coffin_manson_and_norris_landzberg_life_ratios() {
    assert!(rel(coffin_manson(3000.0, 165.0, 82.5, 2.0), 12000.0) < 1e-12);
    let cm = NorrisLandzberg::coffin_manson(2.0);
    assert!(rel(cm.life_ratio(100.0, 40.0, 24.0, 2.0, 398.15, 348.15), 6.25) < 1e-12);
    let r = NorrisLandzberg::SNPB.life_ratio(100.0, 40.0, 24.0, 2.0, 398.15, 348.15);
    assert!(rel(r, 4.148275019609177) < 1e-9, "{r}");
    let r2 = NorrisLandzberg::SAC.life_ratio(100.0, 40.0, 24.0, 2.0, 398.15, 348.15);
    assert!(rel(r2, 17.78529744998401) < 1e-9, "{r2}");
    // identical conditions: ratio 1; slower cycling alone shortens the life
    assert!((NorrisLandzberg::SNPB.life_ratio(100.0, 100.0, 24.0, 24.0, 398.15, 398.15) - 1.0).abs() < 1e-12);
    assert!(NorrisLandzberg::SNPB.life_ratio(100.0, 100.0, 24.0, 2.0, 398.15, 398.15) < 1.0);
    // a hotter peak shortens the life
    assert!(NorrisLandzberg::SNPB.life_ratio(100.0, 100.0, 24.0, 24.0, 398.15, 418.15) < 1.0);
    // reference-life form
    let sref = SolderRef { n_ref: 3000.0, dt_ref: 165.0, f_ref: 24.0, tmax_ref: 398.15 };
    assert!(rel(sref.cycles(&NorrisLandzberg::SNPB, 165.0, 24.0, 398.15), 3000.0) < 1e-12);
    // use condition relative to the reference: (165/100)^1.9 (2/24)^(1/3) exp[1414 (1/348.15 - 1/398.15)]
    let n_use = sref.cycles(&NorrisLandzberg::SNPB, 100.0, 2.0, 348.15);
    assert!(
        rel(
            n_use,
            3000.0
                * (165.0f64 / 100.0).powf(1.9)
                * (2.0f64 / 24.0).powf(1.0 / 3.0)
                * (1414.0f64 * (1.0 / 348.15 - 1.0 / 398.15)).exp()
        ) < 1e-12
    );
}

#[test]
fn lesit_and_bayerer_power_cycling() {
    let l = Lesit::default();
    assert!(rel(l.ea_ev, 0.6172852474641695) < 1e-12);
    let n = l.cycles(60.0, 380.0);
    assert!(rel(n, 50981.49986556981) < 1e-9, "{n}");
    // doubling the swing divides the life by 2^5.039; a hotter mean temperature shortens it
    assert!(rel(l.cycles(30.0, 380.0) / l.cycles(60.0, 380.0), 2f64.powf(5.039)) < 1e-12);
    assert!(l.cycles(60.0, 400.0) < l.cycles(60.0, 380.0));
    let b = Bayerer { t_on: 1.0, i_foot: 10.0, v_class: 1200.0, d_um: 300.0 };
    let nb = b.cycles(80.0, 313.15);
    assert!(rel(nb, 373762.78268538776) < 1e-9, "{nb}");
    // power-law factors: D^-0.5, t_on^-0.463
    assert!(rel(Bayerer { d_um: 400.0, ..b }.cycles(80.0, 313.15) / nb, (400.0f64 / 300.0).powf(-0.5)) < 1e-12);
    assert!(rel(Bayerer { t_on: 2.0, ..b }.cycles(80.0, 313.15) / nb, 2f64.powf(-0.463)) < 1e-12);
}
