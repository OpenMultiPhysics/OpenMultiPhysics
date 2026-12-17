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
        let residual = (eq.abs_pressure_pa * eq.cavity_volume_m3) - eq.gas_mass_kg * act.r_gas * act.temperature_k;
        assert!(residual.abs() < 1e-10);
        prev_k = eq.curvature_inv_m;
        prev_v = eq.cavity_volume_m3;
    }

    let trace = act.simulate_transient_charging(60_000.0, 1.5e-7, 2.5, 0.005).expect("transient pneumatic charging");
    // Cavity nearly doubles in volume (18 -> 36 cm^3) as it bends, raising pneumatic RC time constant;
    // by t = 2.5 s it settles cleanly at supply gauge pressure 60 kPa while conserving P_cav * V = m * R * T.
    let p_final = *trace.gauge_pressure_pa.last().unwrap();
    assert!((p_final - 60_000.0).abs() < 50.0, "expected charging convergence to 60 kPa, got {p_final}");
    for ((&pg, &vc), &m) in
        trace.gauge_pressure_pa.iter().zip(trace.cavity_volume_m3.iter()).zip(trace.gas_mass_kg.iter())
    {
        let err = ((act.p_atm_pa + pg) * vc - m * act.r_gas * act.temperature_k).abs();
        assert!(err < 1e-8, "ideal-gas mass balance error {err}");
    }
}

#[test]
fn nitinol_superelastic_hysteresis_and_stent_cof_rrf() {
    // 1. Independent published uniaxial superelastic benchmark:
    //    Auricchio & Taylor (1997), Comput. Methods Appl. Mech. Eng. 143, 175–194, Sec. 4.1:
    //    E = 53 GPa, eps_L = 0.07, sigma_s^AM = 520 MPa, sigma_f^AM = 600 MPa,
    //    sigma_s^MA = 300 MPa, sigma_f^MA = 200 MPa (loaded to 8.5% strain and unloaded to 0).
    //    Closed-form complete-loop dissipated energy density for E_A = E_M:
    //      W_diss = 0.5 * (sigma_s^AM + sigma_f^AM - sigma_s^MA - sigma_f^MA) * eps_L = 21.70 MJ/m^3.
    let at97 = NitinolParams {
        e_a_pa: 53.0e9,
        e_m_pa: 53.0e9,
        eps_l: 0.07,
        m_f_k: 240.0,
        m_s_k: 248.0,
        a_s_k: 270.0,
        a_f_k: 280.0,
        c_m_pa_per_k: 10.0e6,
        c_a_pa_per_k: 10.0e6,
    };
    let (eps_at, sig_at, xi_at, w_at) = simulate_uniaxial_cycle(&at97, 0.085, 300.0, 200);
    // Elastic austenite branch at eps = 0.425% (step 10): sigma = E * eps = 225.25 MPa, xi = 0
    assert!((sig_at[10] - 53.0e9 * eps_at[10]).abs() / sig_at[10] < 1e-6);
    assert!(xi_at[10] < 1e-12);
    // Forward transformation plateau at eps = 4.25% (step 100): sigma in (520, 600) MPa (~556.6 MPa)
    assert!(
        (sig_at[100] - 556.57e6).abs() / 556.57e6 < 2e-3,
        "Auricchio-Taylor 1997 forward plateau at 4.25% strain: {:.2} MPa vs 556.57 MPa",
        sig_at[100] * 1e-6
    );
    // Fully transformed martensite peak at eps = 8.5% (step 200): sigma = E * (0.085 - 0.07) = 795 MPa
    assert!((xi_at[200] - 1.0).abs() < 1e-12);
    assert!(
        (sig_at[200] - 795.0e6).abs() / 795.0e6 < 1e-6,
        "Auricchio-Taylor 1997 peak stress {:.2} MPa vs 795.0 MPa",
        sig_at[200] * 1e-6
    );
    // Reverse unloading plateau at eps = 4.25% (step 300): sigma in (200, 300) MPa (~253.9 MPa)
    assert!(
        (sig_at[300] - 253.87e6).abs() / 253.87e6 < 2e-3,
        "Auricchio-Taylor 1997 reverse plateau at 4.25% strain: {:.2} MPa vs 253.87 MPa",
        sig_at[300] * 1e-6
    );
    // Complete thermodynamic loop dissipation W_diss = 21.70 MJ/m^3
    assert!(
        (w_at - 21.70e6).abs() / 21.70e6 < 1e-3,
        "Auricchio-Taylor 1997 loop dissipation {:.4} MJ/m^3 vs exact 21.70 MJ/m^3",
        w_at * 1e-6
    );
    assert!(xi_at.last().unwrap().abs() < 1e-12 && sig_at.last().unwrap().abs() < 1e-3);

    // 2. Medical-grade NiTi at 37 C (Duerig, Pelton & Stockel 1999, Mater. Sci. Eng. A 273-275, Fig. 2):
    //    Upper loading plateau ~350-500 MPa, lower unloading plateau ~150-250 MPa at ~3% strain,
    //    complete zero-strain elastic recovery upon full unloading above Af.
    let params = NitinolParams::default();
    let temp_k = 310.15; // 37 C > Af (292 K)
    let (eps, sig, xi, w_diss) = simulate_uniaxial_cycle(&params, 0.055, temp_k, 100);

    // Loop must close cleanly back to zero strain & austenite upon full unloading
    assert!(eps.last().unwrap().abs() < 1e-12);
    assert!(xi.last().unwrap().abs() < 1e-12, "residual martensite xi={}", xi.last().unwrap());
    assert!(sig.last().unwrap().abs() < 1e-3);
    assert!(
        w_diss > 7.0e6 && w_diss < 14.0e6,
        "expected medical NiTi 37 C hysteresis W_diss in [7, 14] MJ/m^3, got {:.3} MJ/m^3",
        w_diss * 1e-6
    );

    // Mid-loop (eps ~ 3.03%): loading plateau ~375 MPa in [340, 480] MPa; unloading ~177 MPa in [140, 240] MPa
    assert!(
        sig[55] > 340.0e6 && sig[55] < 480.0e6,
        "medical NiTi 37 C loading plateau {:.1} MPa outside published [340, 480] MPa",
        sig[55] * 1e-6
    );
    assert!(
        sig[145] > 140.0e6 && sig[145] < 240.0e6,
        "medical NiTi 37 C unloading plateau {:.1} MPa outside published [140, 240] MPa",
        sig[145] * 1e-6
    );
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
