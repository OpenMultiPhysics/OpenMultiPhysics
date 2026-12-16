//! AHRI 540 map compressor with an electronic expansion valve (example `ref_ahri_eev_superheat`, dynamic loop).
//!
//! 1. Map: with the suction superheat at the map's rated 11.1 K (setpoint until 900 s) the density correction is 1, so the
//!    mass flow and the shaft power equal the polynomials at the saturated suction and discharge temperatures of the run
//!    (3 % tolerance: the superheat settles within a kelvin or two of 11.1 K, which moves the density, and so the corrected
//!    flow, by < 0.5 %, and the dynamic loop is not perfectly stationary).
//! 2. Orifice law of the valve: ṁ = C_d·A·√(2ρΔp), so ρ_eq = ṁ²/(2·(C_d·A)²·Δp) must be the density of subcooled
//!    liquid R-134a, 1000-1300 kg/m³ (30-50 °C liquid is 1100-1190).
//! 3. Linear characteristic: C_d·A = 0.3 mm² · stroke fraction at all times, and the stroke moves at most
//!    50 steps/s / 500 steps = 0.1 per second (plus one step of quantization) between 5 s samples.
//! 4. The measured superheat reaches the setpoint of each phase: 11.1 K (850 s), 5 K (1790 s), 8 K (2400 s), within 1.5 K.
//! Skipped when Cantera is not available (refrigerant properties).

use crate::common::*;
use omp::refrig::ahri::{DEFAULT_MDOT, DEFAULT_POWER, poly};

#[test]
fn map_compressor_and_eev_follow_polynomial_orifice_law_and_setpoints() {
    let mut p = demo_id("ref_ahri_eev_superheat");
    crate::set_comp_fluid(&mut p, "R-134a (Tillner-Roth EOS)");
    let r = run(&p, 0);
    let t = &r.time;
    let at = |t0: f64| t.iter().position(|x| *x >= t0 - 1e-6).unwrap();
    let ch = |c: &str, n: &str| channel(&r, c, n);
    let (te, tc, md, pw) = (
        ch("Compressor", "evaporating temperature"),
        ch("Compressor", "condensing temperature"),
        ch("Compressor", "mass flow"),
        ch("Compressor", "shaft power"),
    );
    // (1) the map
    let k = at(850.0);
    let (ts, td) = (te[k] - 273.15, tc[k] - 273.15);
    let (m_map, p_map) = (poly(&DEFAULT_MDOT, ts, td), poly(&DEFAULT_POWER, ts, td));
    assert!(
        rel(md[k], m_map) < 0.03,
        "at ({ts:.1} °C, {td:.1} °C): ṁ {} g/s vs polynomial {} g/s",
        md[k] * 1e3,
        m_map * 1e3
    );
    assert!(rel(pw[k], p_map) < 0.03, "at ({ts:.1} °C, {td:.1} °C): P {} W vs polynomial {} W", pw[k], p_map);
    // (2) orifice law
    let (vm, va, vp, vs) = (
        ch("EEV", "mass flow"),
        ch("EEV", "flow area C_d·A"),
        ch("EEV", "pressure drop"),
        ch("EEV", "stroke fraction"),
    );
    let rho_eq = vm[k] * vm[k] / (2.0 * (va[k] * 1e-6).powi(2) * vp[k]);
    assert!(
        (1000.0..1300.0).contains(&rho_eq),
        "equivalent density {rho_eq} kg/m³ (ṁ {} g/s, C_d·A {} mm², Δp {} bar)",
        vm[k] * 1e3,
        va[k],
        vp[k] / 1e5
    );
    // (3) characteristic and stepper
    for j in 0..t.len() {
        assert!(
            (va[j] - 0.3 * vs[j]).abs() < 1e-3 * 0.3 + 1e-9 || va[j] <= 0.0201,
            "t = {} s: C_d·A {} mm² vs 0.3·stroke {}",
            t[j],
            va[j],
            0.3 * vs[j]
        );
        if j > 0 {
            let dmax = 0.1 * (t[j] - t[j - 1]) * 1.02 + 1.0 / 500.0;
            assert!(
                (vs[j] - vs[j - 1]).abs() <= dmax,
                "t = {} s: stroke moved {} in {} s",
                t[j],
                vs[j] - vs[j - 1],
                t[j] - t[j - 1]
            );
        }
    }
    // (4) superheat setpoints
    let sh = ch("Evaporator", "outlet superheat");
    for (t0, set) in [(850.0, 11.1), (1790.0, 5.0), (2400.0, 8.0)] {
        let j = at(t0);
        assert!((sh[j] - set).abs() < 1.5, "t = {t0} s: superheat {} K vs setpoint {set} K", sh[j]);
    }
}
