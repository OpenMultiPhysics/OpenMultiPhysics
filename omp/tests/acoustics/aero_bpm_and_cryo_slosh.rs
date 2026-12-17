//! Validation checks for Brooks–Pope–Marcolini (NASA RP-1218) airfoil broadband self-noise
//! and two-zone stratified cryogenic tank thermodynamics + Abramson (NASA SP-106) slosh modes.
//!
//! Independent references:
//! - T. F. Brooks, D. S. Pope & M. A. Marcolini, *Airfoil Self-Noise and Prediction*, NASA
//!   RP-1218, 1989 (NACA 0012 anechoic wind-tunnel 1/3-octave measurements: c = 0.3048 m,
//!   L = 0.4572 m, U = 71.3 m/s, alpha = 0 deg, tripped, r_e = 1.22 m, also distributed in the
//!   public UCI Airfoil Self-Noise dataset).
//! - H. N. Abramson (ed.), *The Dynamic Behavior of Liquids in Moving Containers*, NASA SP-106,
//!   1966, Ch. 2 Table 2.1 & Ch. 6 Eq. (6.5) / Fig. 6.2 (cylindrical tank lateral slosh roots of
//!   J_1'(lambda) = 0, deep- and shallow-tank frequencies, and sloshing modal mass fractions).

use omp::acoustics1d::bpm::{
    BoundaryLayerTrip, BpmAir, BpmObserver, BpmRotor, BpmSegment, evaluate_flyover_epnl, evaluate_rotor_bpm,
    evaluate_segment_bpm, naca0012_boundary_layer,
};
use omp::chem::cryo_tank::{
    BondRegime, CryoTankState, CryogenKind, CryogenProps, cylindrical_slosh_modes, nasa_ksite_lh2_preset,
    simulate_cryo_tank,
};
use omp::psychoacoustics::FieldType;

/// Independent Bessel derivative J_1'(x) = J_0(x) - J_1(x)/x from power series (Abramowitz & Stegun 9.1.10).
fn bessel_j1_prime(x: f64) -> f64 {
    let mut j0 = 0.0;
    let mut j1 = 0.0;
    let mut t0 = 1.0;
    let mut t1 = 0.5 * x;
    let hx2 = 0.25 * x * x;
    for k in 0..40 {
        j0 += t0;
        j1 += t1;
        let kf = (k + 1) as f64;
        t0 *= -hx2 / (kf * kf);
        t1 *= -hx2 / (kf * (kf + 1.0));
        if t0.abs() < 1e-16 && t1.abs() < 1e-16 {
            break;
        }
    }
    j0 - j1 / x
}

#[test]
fn bpm_spherical_spreading_and_u5_velocity_scaling() {
    let air = BpmAir::default();
    let seg_low = BpmSegment {
        chord_m: 0.3048,
        span_m: 0.4572,
        velocity_mps: 35.0,
        alpha_deg: 2.0,
        te_thickness_m: 0.0,
        te_wedge_deg: 14.0,
        trip: BoundaryLayerTrip::HeavyTrip,
        tip: None,
    };
    let seg_high = BpmSegment { velocity_mps: 70.0, ..seg_low };
    let obs1 = BpmObserver { distance_m: 10.0, theta_deg: 90.0, phi_deg: 90.0 };
    let obs2 = BpmObserver { distance_m: 20.0, theta_deg: 90.0, phi_deg: 90.0 };

    let sp1 = evaluate_segment_bpm(&seg_low, &obs1, &air);
    let sp2 = evaluate_segment_bpm(&seg_low, &obs2, &air);
    // Exact 1/r^2 cylindrical-line spreading: doubling distance drops OASPL by 20*log10(2) = 6.0206 dB
    let delta_r = sp1.oaspl_db - sp2.oaspl_db;
    assert!((delta_r - 20.0_f64 * 2.0_f64.log10()).abs() < 1e-6, "1/r^2 spreading mismatch: {delta_r}");

    // Doubling freestream speed U raises dipole trailing-edge self-noise ~ 10*log10(2^5) = 15.05 dB
    // (small Re/delta* shift allows +/-2.0 dB bracket)
    let sp_u2 = evaluate_segment_bpm(&seg_high, &obs1, &air);
    let delta_u = sp_u2.oaspl_db - sp1.oaspl_db;
    assert!(delta_u > 13.0 && delta_u < 17.5, "U^5 scaling delta = {delta_u} dB");

    // Chord scaling: doubling chord doubles boundary layer thickness and radiated power (~ +3 dB shifted in frequency)
    let seg_2c = BpmSegment { chord_m: 2.0 * seg_low.chord_m, ..seg_low };
    let sp_2c = evaluate_segment_bpm(&seg_2c, &obs1, &air);
    assert!(sp_2c.oaspl_db > sp1.oaspl_db);

    // Independent published wind-tunnel benchmark: Brooks, Pope & Marcolini (NASA RP-1218, 1989)
    // NACA 0012 tripped airfoil, c = 0.3048 m, L = 0.4572 m, U = 71.3 m/s, alpha = 0 deg,
    // observer r_e = 1.22 m at (90 deg, 90 deg). Measured suction-side displacement thickness
    // delta* = 0.002663 m and 1/3-octave Scaled SPL = SPL_{1/3} - 10 log10(delta* M^5 L / r_e^2)
    // at 800, 1000, 1250, 1600, 2000 Hz (bands 15..=19): 126.20, 125.20, 125.95, 127.59, 127.46 dB.
    let seg_nasa = BpmSegment {
        chord_m: 0.3048,
        span_m: 0.4572,
        velocity_mps: 71.3,
        alpha_deg: 0.0,
        te_thickness_m: 0.0,
        te_wedge_deg: 14.0,
        trip: BoundaryLayerTrip::HeavyTrip,
        tip: None,
    };
    let obs_nasa = BpmObserver { distance_m: 1.22, theta_deg: 90.0, phi_deg: 90.0 };
    let bl_nasa = naca0012_boundary_layer(0.3048, 71.3, 0.0, air.nu_m2s, BoundaryLayerTrip::HeavyTrip);
    assert!(
        (bl_nasa.delta_star_s_m - 0.002663).abs() / 0.002663 < 0.02,
        "NASA RP-1218 NACA 0012 delta* = {:.6} m vs measured 0.002663 m",
        bl_nasa.delta_star_s_m
    );
    let sp_nasa = evaluate_segment_bpm(&seg_nasa, &obs_nasa, &air);
    let mach = 71.3 / air.c0_mps;
    let scale_db = 10.0 * (bl_nasa.delta_star_s_m * mach.powi(5) * 0.4572 / (1.22_f64 * 1.22)).log10();
    // Tolerance 3.0 dB reflects NASA RP-1218 semi-empirical fit scatter against wind-tunnel spectra.
    let nasa_measured: [(usize, f64, f64); 5] = [
        (15, 800.0, 126.201),
        (16, 1000.0, 125.201),
        (17, 1250.0, 125.951),
        (18, 1600.0, 127.591),
        (19, 2000.0, 127.461),
    ];
    for (idx, freq_hz, meas_scaled_db) in nasa_measured {
        let pred_scaled_db = sp_nasa.total_spl_db[idx] - scale_db;
        assert!(
            (pred_scaled_db - meas_scaled_db).abs() < 3.0,
            "NASA RP-1218 NACA 0012 at {freq_hz} Hz: predicted scaled SPL {pred_scaled_db:.2} dB vs measured {meas_scaled_db:.2} dB"
        );
    }
}

#[test]
fn bpm_rotor_iso532_loudness_and_epnl_bridge() {
    let air = BpmAir::default();
    let rotor = BpmRotor::default();
    let obs = BpmObserver { distance_m: 50.0, theta_deg: 75.0, phi_deg: 90.0 };
    let sp = evaluate_rotor_bpm(&rotor, 125.66, 5.0, &obs, &air);
    let zw = sp.zwicker_loudness(FieldType::Free);
    assert!(sp.oaspl_db > 40.0 && sp.oaspl_dba.is_finite());
    assert!(zw.loudness_sone > 1.0 && zw.loudness_phon > 40.0);

    let frames: Vec<_> =
        (-8..=8).map(|k| (125.66, 5.0, [0.0, 0.0, 1.2], [k as f64 * 20.0, 0.0, 100.0], [40.0, 0.0, 0.0])).collect();
    let (specs, epnl) = evaluate_flyover_epnl(&rotor, &frames, 0.5, &air);
    assert_eq!(specs.len(), 17);
    assert!(epnl.pnltm > 40.0 && epnl.epnl_epndb.is_finite());
}

#[test]
fn cryo_tank_ksite_boiloff_conservation_and_abramson_slosh() {
    let spec = nasa_ksite_lh2_preset(0.49, 3.5);
    let init = CryoTankState::equilibrium(&spec, 0.49, 101_325.0);
    let (_end, samples) = simulate_cryo_tank(&spec, init, 2000.0, 0.5, 400);
    let last = samples.last().expect("cryo simulation samples");

    assert!(last.mass_balance_error_rel < 1e-10, "cryo mass error {}", last.mass_balance_error_rel);
    assert!(last.energy_balance_error_rel < 1e-9, "cryo energy error {}", last.energy_balance_error_rel);
    assert!(last.pressure_pa > 101_325.0, "self-pressurization must raise tank pressure");
    assert!(last.t_ullage_k >= last.t_liquid_k, "ullage vapor stratifies warmer than liquid");

    // Independent Abramson (NASA SP-106, Table 2.1 & Ch. 6) cylindrical lateral slosh verification:
    // 1. Verify roots lambda_1..3 satisfy J_1'(lambda_n) = 0 from independent Bessel series
    let lox = CryogenProps::from_kind(CryogenKind::Lox);
    let r = 0.5;
    let g = 9.81;
    let deep = cylindrical_slosh_modes(&lox, r, 1.0, g, 5); // h/R = 2.0 (deep-tank limit)
    for m in deep.modes.iter().take(3) {
        assert!(
            bessel_j1_prime(m.lambda_n).abs() < 1e-12,
            "mode {} root lambda = {} does not satisfy J_1'(lambda) = 0",
            m.mode_index,
            m.lambda_n
        );
    }
    // 2. NASA SP-106 Table 2.1 / Eq. (2.18) deep-tank (h/R = 2.0) dimensionless frequency:
    //    omega_1^2 * R / g = 1.841184 * tanh(1.841184 * 2.0) = 1.83885 => f_1 = 0.9562 Hz for R = 0.5 m
    let dimless_deep = deep.modes[0].omega_rad_s.powi(2) * r / g;
    assert!(
        (dimless_deep - 1.83885).abs() < 1e-4,
        "NASA SP-106 deep-tank omega_1^2 R/g = {dimless_deep:.5} vs 1.83885"
    );
    assert!((deep.modes[0].freq_hz - 0.9562).abs() < 5e-4, "f_1 = {:.4} Hz vs 0.9562 Hz", deep.modes[0].freq_hz);
    // Deep-tank second-to-first frequency ratio f_2 / f_1 = sqrt(5.33144 / 1.84118) = 1.7017
    let f2_over_f1 = deep.modes[1].freq_hz / deep.modes[0].freq_hz;
    assert!((f2_over_f1 - 1.7017).abs() < 2e-3, "deep-tank f_2/f_1 = {f2_over_f1:.4} vs 1.7017");

    // 3. NASA SP-106 Ch. 6 Fig. 6.2 sloshing mass fraction at h/R = 1.0:
    //    m_1 / m_tot = 2 / (lambda_1 * (lambda_1^2 - 1) * 1.0) * tanh(lambda_1) = 0.4326
    let mid = cylindrical_slosh_modes(&lox, r, 0.5, g, 5); // h/R = 1.0
    let m1_frac = mid.modes[0].mass_kg / mid.total_liquid_mass_kg;
    assert!((m1_frac - 0.4326).abs() < 5e-4, "NASA SP-106 h/R=1.0 m_1/m_tot = {m1_frac:.4} vs 0.4326");

    // 4. NASA SP-106 Ch. 2 Fig. 2.13 shallow-tank (h/R = 0.25) frequency drop:
    //    omega_1^2 * R / g = 1.841184 * tanh(1.841184 * 0.25) = 0.7920
    let shallow = cylindrical_slosh_modes(&lox, r, 0.125, g, 3);
    let dimless_shallow = shallow.modes[0].omega_rad_s.powi(2) * r / g;
    assert!(
        (dimless_shallow - 0.7920).abs() < 5e-4,
        "NASA SP-106 shallow-tank (h/R=0.25) omega_1^2 R/g = {dimless_shallow:.5} vs 0.7920"
    );

    // Conserve total mass and vertical center of mass moment
    let sum_m: f64 = deep.modes.iter().map(|m| m.mass_kg).sum();
    assert!((sum_m + deep.rigid_mass_kg - deep.total_liquid_mass_kg).abs() < 1e-9);
    let moment: f64 = deep.modes.iter().map(|m| m.mass_kg * m.height_from_bottom_m).sum::<f64>()
        + deep.rigid_mass_kg * deep.rigid_height_from_bottom_m;
    let exact_moment = deep.total_liquid_mass_kg * 0.5 * 1.0;
    assert!((moment - exact_moment).abs() / exact_moment < 1e-12);

    // Bond number transition: 1g is gravity dominated; 1e-5g micro-g is capillary dominated
    assert_eq!(deep.bond_regime, BondRegime::GravityDominated);
    let micro_g = cylindrical_slosh_modes(&lox, 0.25, 0.4, 1e-5 * 9.81, 3);
    assert_eq!(micro_g.bond_regime, BondRegime::CapillaryDominated);
}
