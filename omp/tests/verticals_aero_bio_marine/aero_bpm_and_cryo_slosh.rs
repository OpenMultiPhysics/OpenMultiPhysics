//! Validation checks for Brooks–Pope–Marcolini (NASA RP-1218) airfoil broadband self-noise
//! and two-zone stratified cryogenic tank thermodynamics + Abramson (NASA SP-106) slosh modes.

use omp::acoustics1d::bpm::{
    BpmAir, BpmObserver, BpmRotor, BpmSegment, BoundaryLayerTrip, evaluate_flyover_epnl,
    evaluate_rotor_bpm, evaluate_segment_bpm,
};
use omp::chem::cryo_tank::{
    BondRegime, CYLINDRICAL_SLOSH_ROOTS, CryoTankState, CryogenKind, CryogenProps,
    cylindrical_slosh_modes, nasa_ksite_lh2_preset, simulate_cryo_tank,
};
use omp::psychoacoustics::FieldType;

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
    assert!(
        (delta_r - 20.0_f64 * 2.0_f64.log10()).abs() < 1e-6,
        "1/r^2 spreading mismatch: {delta_r}"
    );

    // Doubling freestream speed U raises dipole trailing-edge self-noise ~ 10*log10(2^5) = 15.05 dB
    // (small Re/delta* shift allows +/-2.0 dB bracket)
    let sp_u2 = evaluate_segment_bpm(&seg_high, &obs1, &air);
    let delta_u = sp_u2.oaspl_db - sp1.oaspl_db;
    assert!(delta_u > 13.0 && delta_u < 17.5, "U^5 scaling delta = {delta_u} dB");

    // Chord scaling: doubling chord doubles boundary layer thickness and radiated power (~ +3 dB shifted in frequency)
    let seg_2c = BpmSegment { chord_m: 2.0 * seg_low.chord_m, ..seg_low };
    let sp_2c = evaluate_segment_bpm(&seg_2c, &obs1, &air);
    assert!(sp_2c.oaspl_db > sp1.oaspl_db);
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

    let frames: Vec<_> = (-8..=8)
        .map(|k| (125.66, 5.0, [0.0, 0.0, 1.2], [k as f64 * 20.0, 0.0, 100.0], [40.0, 0.0, 0.0]))
        .collect();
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

    assert!(
        last.mass_balance_error_rel < 1e-10,
        "cryo mass error {}",
        last.mass_balance_error_rel
    );
    assert!(
        last.energy_balance_error_rel < 1e-9,
        "cryo energy error {}",
        last.energy_balance_error_rel
    );
    assert!(last.pressure_pa > 101_325.0, "self-pressurization must raise tank pressure");
    assert!(last.t_ullage_k >= last.t_liquid_k, "ullage vapor stratifies warmer than liquid");

    // Abramson cylindrical lateral slosh closed-form checks (LOX tank)
    let lox = CryogenProps::from_kind(CryogenKind::Lox);
    let r = 1.5;
    let h = 2.4;
    let g = 9.81;
    let model = cylindrical_slosh_modes(&lox, r, h, g, 5);
    let lam1 = CYLINDRICAL_SLOSH_ROOTS[0];
    let w1_exact = (lam1 * g / r * (lam1 * h / r).tanh()).sqrt();
    assert!((model.modes[0].omega_rad_s - w1_exact).abs() / w1_exact < 1e-12);

    // Conserve total mass and vertical center of mass moment
    let sum_m: f64 = model.modes.iter().map(|m| m.mass_kg).sum();
    assert!((sum_m + model.rigid_mass_kg - model.total_liquid_mass_kg).abs() < 1e-9);
    let moment: f64 = model.modes.iter().map(|m| m.mass_kg * m.height_from_bottom_m).sum::<f64>()
        + model.rigid_mass_kg * model.rigid_height_from_bottom_m;
    let exact_moment = model.total_liquid_mass_kg * 0.5 * h;
    assert!((moment - exact_moment).abs() / exact_moment < 1e-12);

    // Bond number transition: 1g is gravity dominated; 1e-5g micro-g is capillary dominated
    assert_eq!(model.bond_regime, BondRegime::GravityDominated);
    let micro_g = cylindrical_slosh_modes(&lox, 0.25, 0.4, 1e-5 * 9.81, 3);
    assert_eq!(micro_g.bond_regime, BondRegime::CapillaryDominated);
}
