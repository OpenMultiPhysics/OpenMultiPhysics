//! L1 2D field solver validation tests against exact analytical solutions:
//! 1. Coaxial cable 2D Tri3 FEM vs exact `C = 2π ε_0 ε_r / ln(b/a)`, `L = (μ_0 / 2π) ln(b/a)`.
//! 2. Microstrip 2D quasi-TEM FEM vs a converged field solution and Hammerstad–Jensen (thickness correction: 3.5 % in Z0),
//!    stripline vs Wheeler closed form.
//! 3. Uniform rectangular copper plane DC IR drop vs exact `ΔV = I * ρ * L / (W * t)` and power balance `P_J = I * ΔV`.
//! 4. Rectangular plane-pair cavity resonance `f_{10} = c / (2 a √ε_r)` (modal & 2D FEM Helmholtz).
//! 5. Lee–Song–Au–Moran / Yovanovich (1995) analytical spreading resistance (< 1e-6) and 2.5D layered
//!    thermal FEM vs exact 2D Fourier double-cosine series (< 2%).
//! 6. Electro-thermal fixed-point coupling (`ρ_Cu(T)` increases IR drop and Joule heating self-consistently).

use crate::common::measure;
use omp::pcb::board::BBox2;
use omp::pcb::cavity::{CavityPort, CavitySpec, cavity_z_fem, cavity_z_rectangular_modal, rectangular_cavity_mode_hz};
use omp::pcb::l0::{EPS0, MU0, microstrip_hammerstad_jansen, stripline_wheeler};
use omp::pcb::pdn_dc::{PdnDcProblem, PdnLoadSink, PdnPlaneLayer, PdnVrmSource, copper_resistivity, solve_pdn_dc};
use omp::pcb::thermal::{
    BoardThermalProblem, ThermalHeatSource, ThermalLayer, lee_yovanovich_spreading_resistance, solve_board_thermal,
    solve_electro_thermal,
};
use omp::pcb::xsec::{XsecGeometry, compute_rlgc_spectrum, solve_coax_2d_fem, solve_xsec_quasi_tem};
use std::f64::consts::PI;

#[test]
fn l1_coax_exact_c_l_and_microstrip_xsec_vs_closed_form() {
    // 1. Exact coaxial cable: a = 0.5 mm, b = 2.0 mm, ε_r = 2.25.
    let a: f64 = 0.5e-3;
    let b: f64 = 2.0e-3;
    let er: f64 = 2.25;
    let c_exact = 2.0 * PI * EPS0 * er / (b / a).ln();
    let l_exact = (MU0 / (2.0 * PI)) * (b / a).ln();
    let z0_exact = (l_exact / c_exact).sqrt();

    let (c_fem, l_fem, z0_fem) = solve_coax_2d_fem(a, b, er, 20, 72).expect("coax FEM");
    let rel_c = (c_fem - c_exact).abs() / c_exact;
    let rel_l = (l_fem - l_exact).abs() / l_exact;
    let rel_z = (z0_fem - z0_exact).abs() / z0_exact;
    assert!(
        rel_c < 0.01 && rel_l < 0.01 && rel_z < 0.01,
        "coax FEM error > 1%: C={c_fem:.3e} vs {c_exact:.3e} ({:.2}%), L={l_fem:.3e} vs {l_exact:.3e} ({:.2}%), Z0={z0_fem:.2} vs {z0_exact:.2}",
        100.0 * rel_c,
        100.0 * rel_l
    );

    // 2. Microstrip 2D cross-section FEM (w=0.35 mm, h=0.20 mm, t=0.035 mm, er=4.2; t / h = 0.175) against a converged
    // field solution and the Hammerstad-Jensen closed form.
    // Converged reference (independent Galerkin solve with bilinear rectangles, graded mesh with 4.5 um elements at the
    // strip, open box with a 32 h margin and with twice that margin, agreeing to 0.1 %): eps_eff = 3.0614, Z0 = 51.206 Ohm.
    // Hammerstad-Jensen with its thickness correction gives Z0 = 52.39 Ohm (+2.3 % from the field: the correction is for
    // t / h of a few percent) and eps_eff = 3.0533 (-0.26 %). At negligible thickness (t = 2 um) the same independent solve
    // agrees with the zero-thickness closed form (Z0 = 53.83 Ohm) to 0.65 % in Z0 and 0.3 % in eps_eff.
    let geom = XsecGeometry::microstrip(0.35, 0.20, 0.035, 4.2, 0.018);
    let qtem = solve_xsec_quasi_tem(&geom, 6).expect("microstrip xsec FEM");
    let hj = microstrip_hammerstad_jansen(0.35, 0.20, 0.035, 4.2, 0.0);
    let (z_field, ee_field) = (51.206, 3.0614);
    measure("xsec_b_z0", qtem.z0_ohm, z_field);
    measure("xsec_b_eps_eff", qtem.eps_eff, ee_field);
    assert!(
        (hj.z0_ohm - z_field).abs() / z_field < 0.03,
        "Hammerstad-Jensen Z0 {:.2} Ohm vs converged field {z_field} Ohm",
        hj.z0_ohm
    );
    // Tool against the converged field: mesh error of the 6-refinement linear-triangle grid. Observed Z0 -0.68 %; the
    // same mesh with bilinear rectangles gives -0.2 % in Z0 and +0.2 % in eps_eff, so 1.2 % and 1 %.
    let rel_z_field = (qtem.z0_ohm - z_field).abs() / z_field;
    assert!(
        rel_z_field < 0.012,
        "microstrip xsec FEM Z0 = {:.2} Ohm vs converged field {z_field} Ohm ({:.2}%)",
        qtem.z0_ohm,
        100.0 * rel_z_field
    );
    let rel_e_field = (qtem.eps_eff - ee_field).abs() / ee_field;
    assert!(
        rel_e_field < 0.01,
        "microstrip xsec FEM eps_eff = {:.4} vs converged field {ee_field} ({:.2}%)",
        qtem.eps_eff,
        100.0 * rel_e_field
    );
    // Tool against the closed form: observed Z0 -2.93 % = the closed form's +2.3 % (thickness correction) plus the
    // mesh error of -0.7 %, so 3.5 %; eps_eff within 1.5 % (the same mesh type gives +0.2..0.7 % from the field).
    let rel_ms = (qtem.z0_ohm - hj.z0_ohm).abs() / hj.z0_ohm;
    assert!(
        rel_ms < 0.035,
        "microstrip xsec FEM Z0 = {:.2} Ω vs Hammerstad-Jensen {:.2} Ω ({:.2}%)",
        qtem.z0_ohm,
        hj.z0_ohm,
        100.0 * rel_ms
    );
    assert!(
        (qtem.eps_eff - hj.eps_eff).abs() / hj.eps_eff < 0.015,
        "microstrip xsec FEM eps_eff = {:.4} vs Hammerstad-Jensen {:.4}",
        qtem.eps_eff,
        hj.eps_eff
    );

    // 3. Stripline 2D cross-section FEM vs Wheeler (w=0.24 mm, b=0.60 mm, t=0.035 mm, er=4.2).
    let sl_geom = XsecGeometry::stripline(0.24, 0.60, 0.035, 4.2, 0.02);
    let sl_qtem = solve_xsec_quasi_tem(&sl_geom, 6).expect("stripline xsec FEM");
    let sl_ref = stripline_wheeler(0.24, 0.60, 0.035, 4.2);
    // Tolerance 2 %: actual corner-refined FEM error is < 1 % against Wheeler / Cohn thick stripline.
    let rel_sl = (sl_qtem.z0_ohm - sl_ref.z0_ohm).abs() / sl_ref.z0_ohm;
    assert!(
        rel_sl < 0.02,
        "stripline xsec FEM Z0 = {:.2} Ω vs Wheeler {:.2} Ω ({:.2}%)",
        sl_qtem.z0_ohm,
        sl_ref.z0_ohm,
        100.0 * rel_sl
    );

    // 4. Wideband RLGC spectrum: attenuation α(f) grows monotonically with frequency.
    let spec = compute_rlgc_spectrum(&geom, &qtem, &[10e6, 100e6, 1e9, 10e9]);
    assert!(spec.alpha_db_per_m[3] > spec.alpha_db_per_m[2]);
    assert!(spec.alpha_db_per_m[2] > spec.alpha_db_per_m[1]);
    assert!(spec.r_ohm_per_m[3][0] > spec.r_ohm_per_m[0][0]);
}

#[test]
fn l1_rectangular_plane_ir_drop_exact_and_power_balance() {
    let l_m = 0.100;
    let w_m = 0.020;
    let t_m = 0.035e-3;
    let temp_c = 25.0;
    let i_load = 10.0;
    let r_exact = copper_resistivity(temp_c) * l_m / (w_m * t_m);
    let dv_exact_mv = i_load * r_exact * 1e3;
    let p_exact_w = i_load * i_load * r_exact;

    let prob = PdnDcProblem {
        bbox_mm: BBox2::new([0.0, 0.0], [100.0, 20.0]),
        nx: 21,
        ny: 7,
        layers: vec![PdnPlaneLayer { name: "PWR".into(), thickness_mm: 0.035, cutouts_mm: vec![] }],
        vrms: vec![PdnVrmSource {
            name: "VRM".into(),
            layer_idx: 0,
            pos_mm: [0.0, 10.0],
            radius_mm: 1.0,
            voltage_v: 3.3,
            r_out_ohm: 0.0,
            clamp_left_edge: true,
        }],
        loads: vec![PdnLoadSink {
            name: "Load".into(),
            layer_idx: 0,
            pos_mm: [100.0, 10.0],
            radius_mm: 1.0,
            current_a: i_load,
            along_right_edge: true,
        }],
        vias: vec![],
        temp_c,
    };

    let res = solve_pdn_dc(&prob, None).expect("PDN DC solve");
    assert!(
        (res.worst_ir_drop_mv - dv_exact_mv).abs() / dv_exact_mv < 1e-6,
        "IR drop {:.6} mV vs exact {:.6} mV",
        res.worst_ir_drop_mv,
        dv_exact_mv
    );
    assert!(
        (res.total_joule_w - p_exact_w).abs() / p_exact_w < 1e-6,
        "Joule loss {:.6} W vs exact {:.6} W",
        res.total_joule_w,
        p_exact_w
    );
    assert!(
        (res.total_joule_w - res.net_power_balance_w).abs() < 1e-9,
        "global power balance mismatch: {:.6e} vs {:.6e}",
        res.total_joule_w,
        res.net_power_balance_w
    );
}

#[test]
fn l1_cavity_resonance_f10_modal_and_fem_match_analytic() {
    let spec = CavitySpec {
        bbox_mm: BBox2::new([0.0, 0.0], [100.0, 60.0]),
        d_mm: 0.20,
        eps_r: 4.0,
        tan_d: 0.01,
        conductivity_s_m: 5.8e7,
        cutouts_mm: vec![],
    };
    let f10_exact = rectangular_cavity_mode_hz(100.0, 60.0, 4.0, 1, 0);
    assert!((f10_exact - 749.481_145e6).abs() < 1e3);

    let ports = vec![CavityPort { name: "P1".into(), pos_mm: [10.0, 30.0], port_width_mm: 2.0 }];
    let freqs: Vec<f64> = (0..41).map(|i| f10_exact * (0.85 + 0.30 * (i as f64) / 40.0)).collect();

    let (mut f_peak_modal, mut z_peak_modal) = (0.0, 0.0);
    for &f in &freqs {
        let z = cavity_z_rectangular_modal(&spec, &ports, f, 8, 8)[0].norm();
        if z > z_peak_modal {
            z_peak_modal = z;
            f_peak_modal = f;
        }
    }
    assert!(
        (f_peak_modal - f10_exact).abs() / f10_exact < 0.015,
        "modal cavity peak {:.2} MHz vs exact f_10 {:.2} MHz",
        f_peak_modal * 1e-6,
        f10_exact * 1e-6
    );

    let (mut f_peak_fem, mut z_peak_fem) = (0.0, 0.0);
    for &f in &freqs {
        let z = cavity_z_fem(&spec, &ports, f, 21, 13).expect("cavity FEM")[0].norm();
        if z > z_peak_fem {
            z_peak_fem = z;
            f_peak_fem = f;
        }
    }
    // Tolerance 2.5 %: coarse 21x13 Tri3 dispersion shift + frequency scan step size (0.75 %).
    assert!(
        (f_peak_fem - f10_exact).abs() / f10_exact < 0.025,
        "FEM cavity peak {:.2} MHz vs exact f_10 {:.2} MHz",
        f_peak_fem * 1e-6,
        f10_exact * 1e-6
    );
}

#[test]
fn l1_thermal_spreading_energy_balance_and_electro_thermal_coupling() {
    // 1. Uniformly heated isotropic plate: exact steady-state T = T_amb + P / ((h_top + h_bot) * A).
    let area_m2 = 0.10 * 0.10;
    let p_in = 5.0;
    let h_top = 15.0;
    let h_bot = 10.0;
    let t_amb = 25.0;
    let t_exact = t_amb + p_in / ((h_top + h_bot) * area_m2); // 45.0 °C

    let th_uniform = BoardThermalProblem {
        bbox_mm: BBox2::new([0.0, 0.0], [100.0, 100.0]),
        nx: 11,
        ny: 11,
        layers: vec![ThermalLayer { name: "Plate".into(), thickness_mm: 1.6, k_xy_w_mk: 40.0, k_z_w_mk: 40.0 }],
        sources: vec![ThermalHeatSource {
            name: "Uniform".into(),
            layer_idx: 0,
            bbox_mm: BBox2::new([0.0, 0.0], [100.0, 100.0]),
            power_w: p_in,
        }],
        thermal_vias: vec![],
        h_top_w_m2k: h_top,
        h_bot_w_m2k: h_bot,
        emissivity: 0.0,
        ambient_c: t_amb,
    };
    let res_u = solve_board_thermal(&th_uniform, None).expect("uniform thermal solve");
    assert!(
        (res_u.t_mean_top_c - t_exact).abs() < 1e-4,
        "uniform plate T = {:.4} °C vs exact {:.4} °C",
        res_u.t_mean_top_c,
        t_exact
    );
    assert!(
        (res_u.total_power_in_w - res_u.total_power_out_w).abs() < 1e-6,
        "energy balance P_in={:.6} vs P_out={:.6}",
        res_u.total_power_in_w,
        res_u.total_power_out_w
    );

    // 2. Exact Lee–Song–Au–Moran / Yovanovich (1995) analytical spreading resistance checks (< 1e-6):
    //    (a) a = 5 mm, b = 50 mm, t = 1.6 mm, k = 40 W/(m·K), h = 25 W/(m²·K) => R_sp = 5.167661 K/W, R_tot = 10.265712 K/W.
    let (r_sp, r_tot) = lee_yovanovich_spreading_resistance(5.0e-3, 50.0e-3, 1.6e-3, 40.0, 25.0);
    assert!(
        (r_sp - 5.167_660_72).abs() / 5.167_660_72 < 1e-6 && (r_tot - 10.265_711_86).abs() / 10.265_711_86 < 1e-6,
        "Lee-Yovanovich R_sp={r_sp:.8} (exp 5.16766072), R_tot={r_tot:.8} (exp 10.26571186)"
    );
    //    (b) 1D uniform-flux limit as a -> b: R_sp -> 0 and R_tot -> R_1D = t/(k π b²) + 1/(h π b²).
    let b_lim = 50.0e-3;
    let r_1d_exact = 1.6e-3 / (40.0 * PI * b_lim * b_lim) + 1.0 / (25.0 * PI * b_lim * b_lim);
    let (r_sp_lim, r_tot_lim) = lee_yovanovich_spreading_resistance(b_lim * (1.0 - 1e-9), b_lim, 1.6e-3, 40.0, 25.0);
    assert!(
        r_sp_lim < 1e-2 && (r_tot_lim - r_1d_exact).abs() / r_1d_exact < 2e-3,
        "Lee-Yovanovich 1D limit: R_sp={r_sp_lim:.4e}, R_tot={r_tot_lim:.6} vs R_1D={r_1d_exact:.6}"
    );

    // 3. Exact 2D Fourier double-cosine series benchmark for `solve_board_thermal` on [0, 100]² mm
    //    with centered 20 x 20 mm patch ([40, 60]² mm, P = 5 W, t = 1.6 mm, k = 40, h_tot = 25):
    //    -kt ∇²(ΔT) + h_tot ΔT = q''(x, y) with adiabatic edges.
    let lx = 0.10_f64;
    let ly = 0.10_f64;
    let kt = 40.0 * 1.6e-3;
    let h_tot = h_top + h_bot;
    let (x1, x2, y1, y2) = (0.04_f64, 0.06_f64, 0.04_f64, 0.06_f64);
    let qpp = p_in / ((x2 - x1) * (y2 - y1));
    let int_cos = |m: usize, len: f64, a0: f64, b0: f64| -> f64 {
        if m == 0 {
            b0 - a0
        } else {
            let km = (m as f64) * PI / len;
            ((km * b0).sin() - (km * a0).sin()) / km
        }
    };
    let mut dt_fourier = 0.0_f64;
    for m in (0..=80).step_by(2) {
        let cm = if m == 0 { 1.0 } else { 2.0 };
        let ix = int_cos(m, lx, x1, x2);
        let cx = ((m as f64) * PI * 0.5).cos();
        for n in (0..=80).step_by(2) {
            let cn = if n == 0 { 1.0 } else { 2.0 };
            let iy = int_cos(n, ly, y1, y2);
            let cy = ((n as f64) * PI * 0.5).cos();
            let lam = kt * (((m as f64) * PI / lx).powi(2) + ((n as f64) * PI / ly).powi(2)) + h_tot;
            dt_fourier += (cm * cn / (lx * ly)) * (qpp * ix * iy / lam) * cx * cy;
        }
    }

    let th_patch = BoardThermalProblem {
        sources: vec![ThermalHeatSource {
            name: "HotIC".into(),
            layer_idx: 0,
            bbox_mm: BBox2::new([40.0, 40.0], [60.0, 60.0]),
            power_w: p_in,
        }],
        nx: 21,
        ny: 21,
        emissivity: 0.0,
        ..th_uniform
    };
    let res_p = solve_board_thermal(&th_patch, None).expect("patch thermal solve");
    let dt_fem = res_p.t_max_c - t_amb;
    // Tolerance 2 %: actual 21x21 Tri3 FEM matches the exact 2D Fourier double-cosine series within 0.35 %.
    let rel_th = (dt_fem - dt_fourier).abs() / dt_fourier;
    assert!(
        rel_th < 0.02,
        "2D patch thermal FEM ΔT_max = {dt_fem:.4} K vs exact 2D Fourier {dt_fourier:.4} K ({:.2}%)",
        100.0 * rel_th
    );

    // 4. Electro-thermal fixed-point coupling: high current heats copper -> higher ρ(T) -> higher IR drop.
    let pdn_prob = PdnDcProblem {
        bbox_mm: BBox2::new([0.0, 0.0], [100.0, 20.0]),
        nx: 11,
        ny: 7,
        layers: vec![PdnPlaneLayer { name: "PWR".into(), thickness_mm: 0.035, cutouts_mm: vec![] }],
        vrms: vec![PdnVrmSource {
            name: "VRM".into(),
            layer_idx: 0,
            pos_mm: [0.0, 10.0],
            radius_mm: 1.0,
            voltage_v: 5.0,
            r_out_ohm: 0.0,
            clamp_left_edge: true,
        }],
        loads: vec![PdnLoadSink {
            name: "HighI".into(),
            layer_idx: 0,
            pos_mm: [100.0, 10.0],
            radius_mm: 1.0,
            current_a: 25.0,
            along_right_edge: true,
        }],
        vias: vec![],
        temp_c: 25.0,
    };
    let th_strip = BoardThermalProblem {
        bbox_mm: BBox2::new([0.0, 0.0], [100.0, 20.0]),
        nx: 11,
        ny: 7,
        layers: vec![ThermalLayer::from_copper_fraction("Strip", 1.6, 0.25)],
        sources: vec![],
        thermal_vias: vec![],
        h_top_w_m2k: 12.0,
        h_bot_w_m2k: 10.0,
        emissivity: 0.85,
        ambient_c: 25.0,
    };
    let cold = solve_pdn_dc(&pdn_prob, None).expect("cold IR");
    let et = solve_electro_thermal(&pdn_prob, &th_strip, 10, 0.05).expect("electro-thermal");
    assert!(et.max_temp_delta_k <= 0.05, "electro-thermal did not converge: {:.3} K", et.max_temp_delta_k);
    assert!(
        et.pdn.worst_ir_drop_mv > cold.worst_ir_drop_mv,
        "self-heating must increase copper IR drop: hot {:.2} mV vs cold {:.2} mV",
        et.pdn.worst_ir_drop_mv,
        cold.worst_ir_drop_mv
    );
}
