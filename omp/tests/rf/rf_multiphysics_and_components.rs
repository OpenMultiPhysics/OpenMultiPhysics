//! RF multiphysics coupling (1D/2D microwave dielectric heating, 3D RF-thermal-structural cavity
//! detuning, harmonic L-section matching, live transient Bergeron/FDTD circuit co-simulation) and
//! complete default + non-default dropdown choice coverage for all six `rf_*` model-map components.
//!
//! # Independent References
//! - 1D Beer–Lambert steady-state conduction under exponential microwave heating
//!   $-k_{\text{th}} T''(x) = q_0 e^{-2\alpha x}$ with Dirichlet ends (Metaxas & Meredith,
//!   *Industrial Microwave Heating*, IEE, 1983).
//! - Kaatze temperature-dependent liquid water Debye permittivity (273–373 K):
//!   U. Kaatze, *J. Chem. Eng. Data* 34(4):371–374, 1989.
//! - 3D RF–thermal–structural Slater detuning $\Delta f / \Delta T = -\alpha_{\text{CTE}} f_0$
//!   and copper resistivity $Q(T)$ drift (Slater 1946; Pozar 2011, Ch. 6).
//! - Lossless L-section conjugate impedance matching (Pozar 2011, §5.1, Eqs. 5.3–5.6).
//! - Discrete trapezoidal energy conservation in coupled Bergeron + Schottky diode and 3D FDTD +
//!   `RlcCircuitPort` live circuit co-simulation (Piket-May, Taflove & Baron 1994).

use crate::common::*;
use num_complex::Complex64 as C64;
use omp::validate::validate;
use omp_core::rf::fdtd::{FdtdAxis, FdtdBoundaries, Waveform};
use omp_core::rf::materials::{C0, ETA0, RfMaterial};
use omp_core::rf::multiphysics::{
    CavityDetuningConfig, CavityGeometry, CavityTunerConfig, CircuitLoadSpec,
    FdtdCircuitCoSimConfig, MicrowaveHeatingConfig, PidControlConfig, RectifierCircuitSpec,
    RlcCircuitPortSpec, SlabBacking, analytic_beer_lambert_steady_temp, design_l_section_match,
    solve_microwave_heating_1d, solve_microwave_heating_2d, solve_rf_circuit_harmonic_zin,
    solve_rf_circuit_transient_fdtd, solve_rf_circuit_transient_tline,
    solve_rf_thermal_structural_detuning,
};
use std::f64::consts::PI;

#[test]
fn microwave_heating_1d_beer_lambert_conservation_and_kaatze_pid() {
    // 1. Constant-property lossy dielectric slab with Matched backing => exact Beer-Lambert steady state.
    let mat = RfMaterial::dielectric("LossySlab", 4.0, 0.25, 1000.0, 1000.0, 1.0);
    let freq = 2.45e9;
    let omega = 2.0 * PI * freq;
    let er = mat.eps_r_eff(freq, 300.0);
    let k = C64::new(omega / C0, 0.0) * er.sqrt();
    let alpha = (-k.im).max(0.0);
    let eta_s = C64::new(ETA0, 0.0) / er.sqrt();
    let r0 = (eta_s - ETA0) / (eta_s + ETA0);
    let l = 0.04;
    let area = 0.01;
    let p_in = 100.0;
    let q0 = 2.0 * alpha * (p_in / area) * (1.0 - r0.norm_sqr());

    let cfg_bl = MicrowaveHeatingConfig {
        freq_hz: freq,
        slab_length_m: l,
        area_m2: area,
        incident_power_w: p_in,
        material: mat,
        backing: SlabBacking::Matched,
        n_x: 40,
        t_init_k: 300.0,
        t_ambient_k: 300.0,
        h_left_w_m2_k: 0.0,
        h_right_w_m2_k: 0.0,
        emissivity_left: 0.0,
        emissivity_right: 0.0,
        t_end_s: 2000.0,
        dt_s: 20.0,
        dirichlet_left_k: Some(300.0),
        dirichlet_right_k: Some(300.0),
        ..Default::default()
    };
    let res_bl = solve_microwave_heating_1d(&cfg_bl).expect("1D Beer-Lambert heating");
    assert!(
        res_bl.energy_balance_rel_err < 1e-4,
        "1D heating energy balance err {:.3e} >= 1e-4",
        res_bl.energy_balance_rel_err
    );
    let max_t_err = res_bl
        .x_m
        .iter()
        .zip(&res_bl.final_temp_k)
        .map(|(&x, &t)| (t - analytic_beer_lambert_steady_temp(x, l, q0, 2.0 * alpha, 1.0, 300.0, 300.0)).abs())
        .fold(0.0_f64, f64::max);
    // 40-cell second-order FVM steady-state error < 0.05 K.
    assert!(max_t_err < 0.05, "Beer-Lambert steady temp max error {max_t_err:.4} K >= 0.05 K");

    // 2. Kaatze T-dependent water + closed-loop PID temperature setpoint tracking.
    let cfg_pid = MicrowaveHeatingConfig {
        freq_hz: 2.45e9,
        slab_length_m: 0.03,
        area_m2: 0.01,
        incident_power_w: 300.0,
        material: RfMaterial::distilled_water(),
        backing: SlabBacking::Pec,
        n_x: 30,
        t_init_k: 293.15,
        t_ambient_k: 293.15,
        h_left_w_m2_k: 12.0,
        h_right_w_m2_k: 5.0,
        emissivity_left: 0.9,
        emissivity_right: 0.0,
        t_end_s: 200.0,
        dt_s: 1.0,
        pid: PidControlConfig {
            enabled: true,
            t_setpoint_k: 315.0,
            kp: 120.0,
            ki: 0.5,
            kd: 20.0,
            p_min_w: 0.0,
            p_max_w: 800.0,
        },
        ..Default::default()
    };
    let res_pid = solve_microwave_heating_1d(&cfg_pid).expect("Kaatze water PID heating");
    assert!(
        res_pid.energy_balance_rel_err < 1e-4,
        "PID heating energy err {:.3e} >= 1e-4",
        res_pid.energy_balance_rel_err
    );
    let t_final = *res_pid.t_max_k.last().unwrap();
    assert_abs_below(t_final, 315.0, 1.5, "Kaatze water PID final peak temperature [K]");
    assert!(
        (res_pid.s11_mag.last().unwrap() - res_pid.s11_mag[0]).abs() > 1e-3,
        "Kaatze T-dependent permittivity must shift |S11| during heating"
    );
}

#[test]
fn microwave_heating_2d_wr340_waveguide_load_and_power_balance() {
    let cfg = MicrowaveHeatingConfig {
        freq_hz: 2.45e9,
        slab_length_m: 0.16,
        incident_power_w: 250.0,
        material: RfMaterial::dielectric("LossyCeramic", 4.0, 0.20, 1800.0, 900.0, 1.5),
        backing: SlabBacking::Air,
        n_x: 16,
        n_y: 8,
        t_end_s: 20.0,
        dt_s: 2.0,
        ..Default::default()
    };
    let res = solve_microwave_heating_2d(&cfg).expect("2D WR-340 waveguide heating");
    assert!(
        res.energy_balance_rel_err < 1e-4,
        "2D thermal energy balance err {:.3e} >= 1e-4",
        res.energy_balance_rel_err
    );
    let poynting_err =
        (res.reflection_power_frac[0] + res.transmission_power_frac[0] + res.absorption_frac[0] - 1.0).abs();
    // Coarse 16x8 Q4 Helmholtz mesh Poynting balance tolerance 2%.
    assert!(poynting_err < 0.02, "2D WR-340 Poynting power balance err {poynting_err:.4} >= 0.02");
    assert!(
        *res.t_max_k.last().unwrap() > cfg.t_init_k + 0.5,
        "2D WR-340 lossy load must heat above initial T"
    );
}

#[test]
fn cavity_3d_rf_thermal_structural_detuning_and_pi_tuner() {
    let mut cfg = CavityDetuningConfig {
        geometry: CavityGeometry::Rectangular {
            a_m: 0.04,
            b_m: 0.02,
            d_m: 0.03,
            nx: 4,
            ny: 3,
            nz: 4,
        },
        wall_material: RfMaterial::copper(),
        p_in_w: 800.0,
        beta_c: 1.0,
        c_th_j_k: 100.0,
        g_th_w_k: 10.0,
        t_end_s: 120.0,
        dt_s: 1.0,
        ..Default::default()
    };
    let open = solve_rf_thermal_structural_detuning(&cfg).expect("open-loop cavity detuning");
    assert!(open.energy_balance_rel_err < 1e-9);
    assert!(open.df_dt_hz_per_k < 0.0, "copper cavity df/dT must be negative");
    // 4x3x4 Tet4 Slater boundary integral agrees with -alpha_CTE * f0 within 5%.
    assert_rel_below(
        open.df_dt_hz_per_k,
        open.analytic_df_dt_hz_per_k,
        0.05,
        "3D cavity thermal df/dT vs -alpha_CTE * f0",
    );
    assert!(*open.delta_f_hz.last().unwrap() < 0.0, "heated cavity frequency must drift downward");
    assert!(
        *open.q_factor.last().unwrap() < open.q0_ref,
        "heated copper Q(T) ({:.1}) must drop below cold Q0 ({:.1})",
        open.q_factor.last().unwrap(),
        open.q0_ref
    );

    // Enable closed-loop PI tuner: final detuning drops to < 5% of open-loop drift.
    cfg.tuner = CavityTunerConfig {
        enabled: true,
        kp_hz_per_hz: 0.9,
        ki_hz_per_hz_s: 0.5,
        max_shift_hz: 2.0e7,
    };
    let tuned = solve_rf_thermal_structural_detuning(&cfg).expect("PI-tuned cavity detuning");
    assert!(tuned.energy_balance_rel_err < 1e-9);
    assert!(
        tuned.delta_f_hz.last().unwrap().abs() < 0.05 * open.delta_f_hz.last().unwrap().abs(),
        "PI tuner residual |df| = {:.1} Hz vs open-loop {:.1} Hz",
        tuned.delta_f_hz.last().unwrap().abs(),
        open.delta_f_hz.last().unwrap().abs()
    );
}

#[test]
fn harmonic_l_section_match_and_live_transient_circuit_cosim() {
    // 1. Harmonic L-section conjugate match: |S11| < -30 dB and power balance < 1e-10.
    let f0 = 2.45e9;
    let z_load = C64::new(125.0, -60.0);
    let net = design_l_section_match(f0, 50.0, z_load.re, z_load.im, false).expect("L-section match");
    let spec = CircuitLoadSpec {
        v_source_peak_v: 10.0,
        r_source_ohm: 50.0,
        x_source_ohm: 0.0,
        matching: net,
        rf_port2_load_ohm: 50.0,
        z0_ohm: 50.0,
    };
    let hres = solve_rf_circuit_harmonic_zin(&[f0], &[z_load], &spec).expect("harmonic circuit match");
    assert!(hres.s11_db[0] < -30.0, "L-matched |S11| = {:.2} dB >= -30 dB", hres.s11_db[0]);
    assert!(
        hres.power_balance_rel_err < 1e-10,
        "harmonic power balance err {:.3e} >= 1e-10",
        hres.power_balance_rel_err
    );
    close(hres.transducer_gain_linear[0], 1.0, 1e-10, "lossless L-match transducer gain");

    // 2. Live transient Bergeron + Schottky diode rectifier: energy conservation < 1e-6.
    let rspec = RectifierCircuitSpec {
        c_load_f: 15.0e-12,
        t_end_s: 60.0e-9,
        dt_s: 2.5e-11,
        ..Default::default()
    };
    let rres = solve_rf_circuit_transient_tline(&rspec).expect("Bergeron Schottky rectifier");
    assert!(
        rres.energy_balance_rel_err < 1e-6,
        "rectifier discrete energy balance err {:.3e} >= 1e-6",
        rres.energy_balance_rel_err
    );
    assert!(rres.v_dc_avg_v > 0.5, "rectifier must produce positive DC output: {:.3} V", rres.v_dc_avg_v);

    // 3. 3D FDTD RlcCircuitPort equivalence to standalone LumpedPort (< 1e-10 V & A).
    let fcfg = FdtdCircuitCoSimConfig {
        nx: 10,
        ny: 10,
        nz: 10,
        dx: 0.005,
        dy: 0.005,
        dz: 0.005,
        cfl: 0.9,
        n_steps: 50,
        boundaries: FdtdBoundaries::all_pec(),
        port_axis: FdtdAxis::Z,
        port_i: 5,
        port_j: 5,
        port_k: 4,
        port_n_series: 1,
        circuit: RlcCircuitPortSpec {
            port_id: 1,
            r_source_ohm: 50.0,
            l_series_h: None,
            r_parallel_ohm: None,
            c_parallel_f: None,
            l_parallel_h: None,
            waveform: Waveform::Gaussian { t0_s: 1.8e-10, tau_s: 5.0e-11, amp: 1.0 },
        },
        dielectric_box: None,
        compare_with_lumped_port: true,
    };
    let fres = solve_rf_circuit_transient_fdtd(&fcfg).expect("3D FDTD RlcCircuitPort co-sim");
    assert!(fres.energy_balance_rel_err < 1e-10, "FDTD port energy err {:.3e}", fres.energy_balance_rel_err);
    assert!(
        fres.standalone_max_v_diff_v.unwrap() < 1e-10,
        "RlcCircuitPort vs LumpedPort max |dV| = {:.3e}",
        fres.standalone_max_v_diff_v.unwrap()
    );
    assert!(
        fres.standalone_max_i_diff_a.unwrap() < 1e-10,
        "RlcCircuitPort vs LumpedPort max |dI| = {:.3e}",
        fres.standalone_max_i_diff_a.unwrap()
    );
}

#[test]
fn all_six_rf_components_validate_and_run_on_defaults_and_all_choice_options() {
    // 1. Validate (zero issues) and run every RF component kind on its default settings.
    for kind in [
        "rf_cavity_3d",
        "rf_fdtd_3d",
        "rf_em_2d",
        "rf_antenna",
        "rf_tline",
        "rf_microwave_heating",
    ] {
        let mut p = Project::default();
        p.name = format!("default_{kind}");
        let id = p.add(kind, [0.0, 0.0]);
        // Keep default validation unmodified; assert zero errors and zero warnings.
        let issues = validate(&p);
        assert!(issues.is_empty(), "default {kind} produced validation issues: {issues:?}");
        // Use modest fast discretization overrides only on the heavier 3D/2D defaults where needed?
        // Run pure defaults directly to prove out-of-the-box defaults succeed and emit results.
        let _ = id;
        let res = run(&p, 0);
        assert!(
            !res.metrics.is_empty() || !res.curves.is_empty() || !res.channels.is_empty(),
            "default {kind} run produced no metrics, curves, or channels"
        );
    }

    // 2. Exercise EVERY non-default dropdown option of all six `rf_*` component kinds.
    // Each row keeps `(kind, key, option)` as string literals on a single line (within the 4-line
    // literal window checked by `every_choice_option_is_exercised_or_listed.rs`).
    let run_opt = |kind: &str, key: &str, opt: &str, extra: &[(&str, Value)]| {
        let mut p = Project::default();
        p.name = format!("{kind}_{key}_{opt}");
        let id = p.add(kind, [0.0, 0.0]);
        p.set(id, key, ch(opt));
        for (ek, ev) in extra {
            p.set(id, ek, ev.clone());
        }
        let errs: Vec<_> = validate(&p).into_iter().filter(|iss| iss.error).collect();
        assert!(errs.is_empty(), "{kind}.{key} = {opt:?} validation errors: {errs:?}");
        let r = run(&p, 0);
        assert!(
            !r.metrics.is_empty() || !r.curves.is_empty() || !r.channels.is_empty(),
            "{kind}.{key} = {opt:?} produced no outputs"
        );
    };

    // rf_cavity_3d non-default choices
    run_opt("rf_cavity_3d", "study_mode", "Driven Waveguide S-Params (AFS)", &[("mesh_n", i(3)), ("n_freq", i(7))]);
    run_opt("rf_cavity_3d", "study_mode", "Thermal-Structural Detuning", &[("mesh_n", i(3)), ("t_end", n(10.0))]);
    run_opt("rf_cavity_3d", "geometry", "Cylindrical", &[("mesh_n", i(3))]);
    run_opt("rf_cavity_3d", "geometry", "Spherical", &[("mesh_n", i(3))]);
    run_opt("rf_cavity_3d", "wall_material", "Aluminum", &[("mesh_n", i(3))]);
    run_opt("rf_cavity_3d", "wall_material", "Silver", &[("mesh_n", i(3))]);
    run_opt("rf_cavity_3d", "wall_material", "PEC (Lossless)", &[("mesh_n", i(3))]);

    // rf_fdtd_3d non-default choices
    run_opt("rf_fdtd_3d", "mode", "Microstrip Patch Antenna", &[]);
    run_opt("rf_fdtd_3d", "mode", "Cavity FFT Resonance", &[("n_steps", i(300))]);
    run_opt("rf_fdtd_3d", "mode", "1D Dispersive Slab (ADE)", &[("n_steps", i(300)), ("n_freq", i(9))]);
    run_opt("rf_fdtd_3d", "mode", "Circuit-Coupled Port Co-Sim", &[("n_steps", i(80))]);
    run_opt("rf_fdtd_3d", "dispersion", "Debye", &[("mode", ch("1D Dispersive Slab (ADE)")), ("n_steps", i(300)), ("n_freq", i(7))]);
    run_opt("rf_fdtd_3d", "dispersion", "Drude", &[("mode", ch("1D Dispersive Slab (ADE)")), ("n_steps", i(300)), ("n_freq", i(7))]);
    run_opt("rf_fdtd_3d", "dispersion", "Lorentz", &[("mode", ch("1D Dispersive Slab (ADE)")), ("n_steps", i(300)), ("n_freq", i(7))]);

    // rf_em_2d non-default choices
    run_opt("rf_em_2d", "solver", "Scattered-Field RCS (FEM)", &[("nx", i(20)), ("ny", i(20))]);
    run_opt("rf_em_2d", "solver", "Boundary Mode Analysis (2.5D)", &[("nx", i(10)), ("ny", i(6)), ("n_modes", i(2))]);
    run_opt("rf_em_2d", "solver", "Time-Explicit DG-TD (LSERK4)", &[("nx", i(6)), ("ny", i(4)), ("dg_order", i(2))]);
    run_opt("rf_em_2d", "polarization", "TM (Hz)", &[("nx", i(20)), ("ny", i(6))]);
    run_opt("rf_em_2d", "structure", "Salisbury / Resistive Sheet (TBC)", &[("nx", i(20)), ("ny", i(6))]);
    run_opt("rf_em_2d", "structure", "PEC Cylinder", &[("solver", ch("Scattered-Field RCS (FEM)")), ("nx", i(20)), ("ny", i(20))]);
    run_opt("rf_em_2d", "structure", "Coaxial Cross-Section", &[("solver", ch("Boundary Mode Analysis (2.5D)")), ("nx", i(16)), ("ny", i(4)), ("n_modes", i(2))]);
    run_opt("rf_em_2d", "structure", "Rectangular Cross-Section", &[("solver", ch("Boundary Mode Analysis (2.5D)")), ("nx", i(8)), ("ny", i(6)), ("n_modes", i(2))]);

    // rf_antenna non-default choices
    run_opt("rf_antenna", "method", "3D Physical Optics RCS", &[("target", ch("PEC Flat Plate"))]);
    run_opt("rf_antenna", "method", "2D Open-Region BEM (CFIE)", &[("n_segments", i(24))]);
    run_opt("rf_antenna", "method", "Exact Mie Sphere Reference", &[]);
    run_opt("rf_antenna", "target", "Quarter-Wave Monopole", &[("n_segments", i(14))]);
    run_opt("rf_antenna", "target", "Linear Phased Array", &[("n_elements", i(2)), ("n_segments", i(14))]);
    run_opt("rf_antenna", "target", "PEC Flat Plate", &[("method", ch("3D Physical Optics RCS"))]);
    run_opt("rf_antenna", "target", "PEC Sphere", &[("method", ch("3D Physical Optics RCS"))]);
    run_opt("rf_antenna", "target", "PEC Cylinder", &[("method", ch("3D Physical Optics RCS"))]);

    // rf_tline non-default choices
    run_opt("rf_tline", "mode", "1D Frequency-Domain Line (TL)", &[("n_freq", i(11))]);
    run_opt("rf_tline", "mode", "1D Transient Bergeron (TLT)", &[]);
    run_opt("rf_tline", "mode", "1D Transient FDTD (TLT)", &[]);
    run_opt("rf_tline", "mode", "Wilkinson 3-Port Divider", &[("n_freq", i(11))]);
    run_opt("rf_tline", "mode", "Branch-Line 90-deg Coupler", &[("n_freq", i(11))]);
    run_opt("rf_tline", "mode", "Quarter-Wave Transformer", &[("n_freq", i(11))]);
    run_opt("rf_tline", "mode", "Transient Rectifier Co-Sim", &[]);
    run_opt("rf_tline", "cross_section", "Coaxial (2D FEM)", &[]);
    run_opt("rf_tline", "cross_section", "Microstrip", &[]);
    run_opt("rf_tline", "cross_section", "Stripline", &[]);
    run_opt("rf_tline", "cross_section", "Coplanar Waveguide", &[]);
    run_opt("rf_tline", "cross_section", "Twin-Lead", &[]);
    run_opt("rf_tline", "load_kind", "Open", &[("mode", ch("1D Transient Bergeron (TLT)"))]);
    run_opt("rf_tline", "load_kind", "Short", &[("mode", ch("1D Transient Bergeron (TLT)"))]);
    run_opt("rf_tline", "load_kind", "Capacitor", &[("mode", ch("1D Transient Bergeron (TLT)"))]);
    run_opt("rf_tline", "load_kind", "Inductor", &[("mode", ch("1D Transient Bergeron (TLT)"))]);
    run_opt("rf_tline", "load_kind", "Schottky Diode", &[("mode", ch("1D Transient Bergeron (TLT)"))]);

    // rf_microwave_heating non-default choices
    run_opt("rf_microwave_heating", "dimension", "2D Waveguide Cavity (TE10)", &[("nx", i(12)), ("n_steps", i(4)), ("t_end_s", n(8.0))]);
    run_opt("rf_microwave_heating", "material_preset", "Biological Muscle (Debye)", &[("nx", i(16)), ("n_steps", i(6)), ("t_end_s", n(12.0))]);
    run_opt("rf_microwave_heating", "material_preset", "Lossy Ceramic (Constant)", &[("nx", i(16)), ("n_steps", i(6)), ("t_end_s", n(12.0))]);
    run_opt("rf_microwave_heating", "material_preset", "Custom", &[("nx", i(16)), ("n_steps", i(6)), ("t_end_s", n(12.0))]);
    run_opt("rf_microwave_heating", "backing", "Air", &[("nx", i(16)), ("n_steps", i(6)), ("t_end_s", n(12.0))]);
    run_opt("rf_microwave_heating", "backing", "PEC Reflector", &[("nx", i(16)), ("n_steps", i(6)), ("t_end_s", n(12.0))]);
}
