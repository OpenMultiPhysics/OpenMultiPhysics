//! Wet-coil model and frost correlations of the moist-air coil.
//!
//! Per segment Q = k·[(T_a − T_r) + (h_lat/c_p)·(W_in − W_s(T_s))⁺] with the surface temperature from the flux through the
//! refrigerant-side resistance, T_s = T_r + Q/UA_fr.
//! * no moisture removal when the whole coil is above the dew point of the air: (air at 20 °C, W of 30 % RH, refrigerant at
//!   15 °C) gives zero latent potential;
//! * a cold refrigerant (-8 °C) and humid air (1 °C, 90 %) gives a surface below the frost point and a latent potential
//!   that satisfies the fixed point T_s = T_r + k·(ΔT + latent)/UA_fr (1e-5 K) with T_r < T_s < T_a, and the surface warms
//!   with a larger frost resistance (smaller UA_fr);
//! * frost density ρ = 650·exp(0.277·T[°C]) (Hayashi): at -10 °C 40.7 kg/m³, clamped by the limits; conductivity
//!   k = 0.132 + 3.13e-4·ρ + 1.6e-7·ρ² (Lee): ρ = 100 gives 0.132 + 0.0313 + 0.0016 = 0.1649 W/(m·K);
//! * the fan curve flow ratio (a·θ^(−m) + 1 − a)^(−1/2): 1 for an open coil, (0.7·4 + 0.3)^(−1/2) = 0.5679 at θ = 0.5, m = 2.

use omp::psychro;
use omp::refrig::frost::{Moist, flow_ratio, frost_conductivity, frost_density};

#[test]
fn wet_coil_potential_and_frost_correlations() {
    let p = 101_325.0;
    // above the dew point: dry coil
    let m = Moist { w_in: psychro::w_from_rh(293.15, 0.3, p), p, cp: 1006.0, ua_fr: 400.0 };
    let (dl, ts) = m.wet(293.15, 288.15, 40.0, 1.0);
    assert!(dl == 0.0 && ts > 288.15 - 1e-9, "dry coil: latent potential {dl} K, surface {ts} K");
    // wet, frosting coil
    let w = psychro::w_from_rh(274.15, 0.9, p);
    let wet = |ua_fr: f64| Moist { w_in: w, p, cp: 1006.0, ua_fr }.wet(274.15, 265.15, 60.0, 1.0);
    let (dl, ts) = wet(500.0);
    assert!(
        dl > 0.3 && ts < psychro::T_TRIPLE && ts > 265.15 && ts < 274.15,
        "surface {ts} K, latent potential {dl} K"
    );
    let lam = Moist::h_lat(ts) / 1006.0;
    let fixed = 265.15 + 60.0 * ((274.15 - 265.15) + lam * (w - psychro::w_sat(ts, p))) / 500.0;
    assert!((fixed - ts).abs() < 1e-5, "fixed point of the surface temperature: {ts} vs {fixed}");
    assert!((dl - lam * (w - psychro::w_sat(ts, p))).abs() < 1e-9, "latent potential at the surface state");
    let (_, ts_frost) = wet(250.0);
    assert!(ts_frost > ts, "a frost resistance (lower UA_fr) warms the surface: {ts_frost} vs {ts}");
    // correlations
    assert!(
        (frost_density(263.15, 30.0, 400.0) - 650.0 * (-2.77_f64).exp()).abs() < 1e-9
            && (frost_density(263.15, 30.0, 400.0) - 40.7).abs() < 0.1
    );
    assert_eq!(frost_density(200.0, 30.0, 400.0), 30.0);
    assert_eq!(frost_density(273.15, 30.0, 400.0), 400.0);
    assert!((frost_conductivity(100.0) - 0.1649).abs() < 1e-12);
    assert!((flow_ratio(1.0, 0.7, 2.0) - 1.0).abs() < 1e-12);
    assert!((flow_ratio(0.5, 0.7, 2.0) - 3.1_f64.powf(-0.5)).abs() < 1e-12);
}
