//! Soft robotics & biomedical FSI checks: monotonic pneumatic curvature kappa(P),
//! Nitinol superelastic hysteresis W_diss > 0, vascular stent COF/RRF, and Womersley Poiseuille limit.

use num_complex::Complex64;
use omp::soft::nitinol::{NitinolParams, NitinolStent, simulate_uniaxial_cycle};
use omp::soft::pneumatic_cavity::PneumaticBendingActuator;
use omp::soft::pulsatile_fsi::{ArterialSegmentFsi, womersley_harmonic};

#[test]
fn pneumatic_actuator_monotonic_curvature_and_charging() {
    let act = PneumaticBendingActuator::default();
    let pressures = [10_000.0, 30_000.0, 60_000.0, 100_000.0];
    let mut prev_k = 0.0;
    let mut prev_v = act.rest_volume_m3;
    for &p in &pressures {
        let eq = act.solve_equilibrium(p).expect("pneumatic eq");
        assert!(eq.curvature_inv_m > prev_k, "kappa not monotonic at P={p}");
        assert!(eq.cavity_volume_m3 > prev_v, "volume should expand with curvature");
        assert!(eq.blocked_force_n > 0.0);
        // Ideal gas identity check
        let residual = (eq.abs_pressure_pa * eq.cavity_volume_m3)
            - eq.gas_mass_kg * act.r_gas * act.temperature_k;
        assert!(residual.abs() < 1e-10);
        prev_k = eq.curvature_inv_m;
        prev_v = eq.cavity_volume_m3;
    }

    let trace = act
        .simulate_transient_charging(60_000.0, 1.5e-7, 2.5, 0.005)
        .expect("transient pneumatic charging");
    // Cavity nearly doubles in volume (18 -> 36 cm^3) as it bends, raising pneumatic RC time constant;
    // by t = 2.5 s it settles cleanly at supply gauge pressure 60 kPa while conserving P_cav * V = m * R * T.
    let p_final = *trace.gauge_pressure_pa.last().unwrap();
    assert!(
        (p_final - 60_000.0).abs() < 50.0,
        "expected charging convergence to 60 kPa, got {p_final}"
    );
    for ((&pg, &vc), &m) in trace
        .gauge_pressure_pa
        .iter()
        .zip(trace.cavity_volume_m3.iter())
        .zip(trace.gas_mass_kg.iter())
    {
        let err = ((act.p_atm_pa + pg) * vc - m * act.r_gas * act.temperature_k).abs();
        assert!(err < 1e-8, "ideal-gas mass balance error {err}");
    }
}

#[test]
fn nitinol_superelastic_hysteresis_and_stent_cof_rrf() {
    let params = NitinolParams::default();
    let temp_k = 310.15; // 37 C > Af (292 K)
    let (eps, sig, xi, w_diss) = simulate_uniaxial_cycle(&params, 0.055, temp_k, 100);

    // Loop must close cleanly back to zero strain & austenite upon full unloading
    assert!(eps.last().unwrap().abs() < 1e-12);
    assert!(xi.last().unwrap().abs() < 1e-12, "residual martensite xi={}", xi.last().unwrap());
    assert!(sig.last().unwrap().abs() < 1e-3);
    assert!(w_diss > 1.0e6, "expected significant superelastic hysteresis W_diss > 1 MJ/m^3, got {w_diss}");

    // Forward loading stress exceeds reverse unloading plateau stress at mid-loop (eps ~ 0.03)
    assert!(sig[55] > sig[145], "forward plateau {} <= reverse plateau {}", sig[55], sig[145]);

    // Self-expanding Nitinol stent radial forces: RRF (loading) > COF (unloading) > 0
    let stent = NitinolStent::default();
    let (rrf, cof) = stent.evaluate_crimp_and_deploy(0.0022, 40).expect("stent radial");
    let mid_rrf = rrf[20].total_radial_force_n;
    let mid_cof = cof[20].total_radial_force_n;
    assert!(mid_cof > 0.0, "COF must be positive");
    assert!(mid_rrf >= mid_cof, "hysteretic RRF {mid_rrf} must exceed or equal COF {mid_cof}");
}

#[test]
fn womersley_poiseuille_limit_and_pulsatile_fsi_cycle() {
    let r = 0.003;
    let rho = 1060.0;
    let mu = 0.0035;
    let grad_p = Complex64::new(500.0, 0.0);

    // Very low Womersley number alpha -> 0 must match Hagen-Poiseuille
    let wom_low = womersley_harmonic(r, 1e-4, rho, mu, grad_p);
    assert!(wom_low.womersley_alpha < 0.02);
    assert!((wom_low.amplitude_ratio_to_poiseuille - 1.0).abs() < 1e-4);

    let q_poiseuille = std::f64::consts::PI * r.powi(4) / (8.0 * mu) * 500.0;
    assert!((wom_low.flow_phasor_m3_s.re - q_poiseuille).abs() / q_poiseuille < 1e-4);

    // Physiologic heart rate: alpha ~ 4-5 has inertia lag and reduced amplitude ratio
    let wom_hr = womersley_harmonic(r, 2.0 * std::f64::consts::PI * 1.167, rho, mu, grad_p);
    assert!(wom_hr.womersley_alpha > 2.0);
    assert!(wom_hr.amplitude_ratio_to_poiseuille < 0.9);

    let fsi = ArterialSegmentFsi::default();
    let cyc = fsi.simulate_cardiac_cycle(6, 64).expect("cardiac FSI");
    assert!(cyc.systolic_pressure_mmhg > cyc.diastolic_pressure_mmhg);
    assert!(cyc.pulsatile_radial_strain_pct > 0.0);
    assert!(cyc.time_averaged_wss_pa > 0.1);
}
