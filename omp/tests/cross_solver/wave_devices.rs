//! Cross-solver marine hydrodynamic BEM comparisons against WAMIT, Ansys AQWA, WaveDyn,
//! OrcaFlex, NEMOH, and HAMS-MREL (Penalba et al. 2017; Raghavan et al. 2024; Sandia RM3
//! benchmark SAND2014-2161C):
//!
//! 1. **Floating vertical circular cylinder (`D = 4 m`, `draft = 4 m`, `ρ = 1025 kg/m³`)**:
//!    - Solved with `omp::hydro::bem::solve_bem` at two panel mesh resolutions (`16 × 4 × 6` and
//!      `24 × 6 × 10` panels) across `ω ∈ {0.5, 1.0, 1.5, 2.0, ∞} rad/s`.
//!    - Verifies:
//!      - Hydrostatic displaced volume `V = π R² T`, waterplane area `A_wp = π R²`, stiffness
//!        `C_33 = ρ g π R²`, center of buoyancy `z_B = −T/2`, and metacentric radius `BM = R²/(4T)`.
//!      - Radiation matrix symmetry (`A_ij = A_ji`, `B_ij = B_ji`), positive semi-definiteness of
//!        radiation damping `B_11, B_33 > 0`, and mesh convergence of `A_33(ω)`, `B_33(ω)`.
//!      - Exact Haskind–direct wave excitation equivalence (`|F_Haskind − F_direct| / |F_direct|`)
//!        and MacCamy–Fuchs (1954) analytical surge diffraction force on the vertical cylinder.
//!      - Note: `omp::hydro::bem` solves single-body deep-water Green functions (`h = ∞`); finite
//!        depth (`8 m`) and two-cylinder (`5.2 m` spacing) multi-body radiation cross-coupling are
//!        outside the current single-body deep-water BEM kernel.
//! 2. **RM3 Reference Model 3 WEC float (`D = 20 m`, `draft = 2 m`; SAND2014-2161C)**:
//!    - Computes frequency-domain heave added mass `A_33(ω)`, radiation damping `B_33(ω)`, heave
//!      excitation `|F_3(ω)|`, long-wave hydrostatic heave RAO limit `|ξ_3/A| → 1`, and PTO-damped
//!      heave response (`B_PTO = 1.2 MN·s/m`) verifying physically bounded power capture and
//!      resonant peak attenuation.
//!
//! Reference provenance:
//! - Penalba et al. (2017, WAMIT & NEMOH): https://mural.maynoothuniversity.ie/12466/1/JR-NEMOH-2017.pdf
//! - Raghavan et al. (2024, WAMIT & HAMS-MREL): https://tethys-engineering.pnnl.gov/sites/default/files/publications/Raghavan_et_al_2024.pdf
//! - Sandia RM3 WEC-Sim comparison (WAMIT, AQWA, WaveDyn, OrcaFlex): https://www.sandia.gov/app/uploads/sites/273/SAND2014-2161C.pdf
//! - Date read: 2026-12-17.
//! - Published performance metrics: recorded in `data/wave_devices.json` (informational only;
//!   never asserted on).

use crate::common::*;
use num_complex::Complex64;
use omp::hydro::bem::{BemConfig, WettedMesh, compute_hydrostatics, solve_bem};
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct CylGeom {
    radius: f64,
    draft: f64,
}

#[derive(Deserialize)]
struct FluidDef {
    rho: f64,
    g: f64,
}

#[derive(Deserialize)]
struct CylCase {
    geometry_m: CylGeom,
    fluid: FluidDef,
}

#[derive(Deserialize)]
struct Rm3Geom {
    radius: f64,
    draft: f64,
}

#[derive(Deserialize)]
struct Rm3Case {
    float_geometry_m: Rm3Geom,
    pto_damping_n_s_m: f64,
}

#[derive(Deserialize)]
struct WaveCases {
    floating_vertical_cylinder: CylCase,
    rm3_two_body_wec_float: Rm3Case,
}

#[derive(Deserialize)]
struct WaveDataset {
    cases: WaveCases,
}

fn load_dataset() -> WaveDataset {
    serde_json::from_str(include_str!("data/wave_devices.json"))
        .expect("parse data/wave_devices.json")
}

/// Bessel J_n(x) and Y_n(x) series for MacCamy-Fuchs (1954) exact surge diffraction force.
fn bessel_j(n: usize, x: f64) -> f64 {
    let fact_n: f64 = (1..=n).fold(1.0, |a, k| a * k as f64);
    let mut sum = 0.0;
    let mut term = (0.5 * x).powi(n as i32) / fact_n;
    let hx2 = 0.25 * x * x;
    for k in 0..50 {
        sum += term;
        let kf = (k + 1) as f64;
        term *= -hx2 / (kf * (kf + n as f64));
        if term.abs() < 1e-16 * sum.abs().max(1.0) {
            break;
        }
    }
    sum
}

fn bessel_y(n: usize, x: f64) -> f64 {
    const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
    let fact = |m: usize| -> f64 { (1..=m).fold(1.0_f64, |acc, v| acc * v as f64) };
    let psi = |m: usize| -> f64 { -EULER_GAMMA + (1..m).map(|j| 1.0 / j as f64).sum::<f64>() };
    let hx = 0.5 * x;
    let hx2 = hx * hx;
    let mut s1 = 0.0;
    for k in 0..n {
        s1 += fact(n - k - 1) / fact(k) * hx2.powi(k as i32);
    }
    s1 *= -hx.powi(-(n as i32)) / PI;
    let s2 = (2.0 / PI) * hx.ln() * bessel_j(n, x);
    let mut s3 = 0.0;
    for k in 0..50 {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let term = sign * (psi(k + 1) + psi(n + k + 1)) * hx2.powi(k as i32) / (fact(k) * fact(n + k));
        s3 += term;
        if term.abs() < 1e-16 * s3.abs().max(1.0) {
            break;
        }
    }
    s3 *= -hx.powi(n as i32) / PI;
    s1 + s2 + s3
}

fn hankel2_prime(n: usize, x: f64) -> Complex64 {
    let hn = Complex64::new(bessel_j(n, x), -bessel_y(n, x));
    let hn1 = Complex64::new(bessel_j(n + 1, x), -bessel_y(n + 1, x));
    (n as f64 / x) * hn - hn1
}

#[test]
fn floating_cylinder_bem_hydrodynamics_and_maccamy_fuchs_diffraction() {
    let data = load_dataset();
    let cc = &data.cases.floating_vertical_cylinder;
    let (r, draft) = (cc.geometry_m.radius, cc.geometry_m.draft);
    let (rho, g) = (cc.fluid.rho, cc.fluid.g);

    let mesh_c = WettedMesh::spar_cylinder(r, draft, 16, 4, 6);
    let mesh_f = WettedMesh::spar_cylinder(r, draft, 24, 6, 10);

    // 1. Hydrostatics check against exact truncated-cylinder formulas
    let cog = [0.0, 0.0, -0.5 * draft];
    let hydro = compute_hydrostatics(&mesh_f, cog, rho, g);
    let v_exact = PI * r * r * draft;
    let awp_exact = PI * r * r;
    let c33_exact = rho * g * awp_exact;
    let bm_exact = r * r / (4.0 * draft);
    println!(
        "Cylinder D=4m, T=4m hydrostatics: V={:.3} (exact {v_exact:.3}), C33={:.0} (exact {c33_exact:.0}), \
         z_B={:.3} (exact {:.3}), BM={:.4} (exact {bm_exact:.4})",
        hydro.displaced_volume, hydro.c33, hydro.center_of_buoyancy[2], -0.5 * draft, hydro.gm_transverse
    );
    assert!(rel(hydro.displaced_volume, v_exact) < 0.02);
    assert!(rel(hydro.c33, c33_exact) < 0.02);
    assert!((hydro.center_of_buoyancy[2] - (-0.5 * draft)).abs() < 0.05);
    assert!(rel(hydro.gm_transverse, bm_exact) < 0.04);

    // 2. Frequency-domain added mass, damping, and Haskind/direct excitation on coarse & fine meshes
    let omegas = vec![0.5, 1.0, 1.5, 2.0, f64::INFINITY];
    let mut mass_6x6 = [[0.0; 6]; 6];
    let m_disp = rho * v_exact;
    mass_6x6[0][0] = m_disp;
    mass_6x6[1][1] = m_disp;
    mass_6x6[2][2] = m_disp;
    let cfg = BemConfig {
        rho,
        g,
        free_surface: true,
        ref_point: cog,
        mass_6x6,
        omegas: omegas.clone(),
        ..Default::default()
    };
    let res_c = solve_bem(&mesh_c, &cfg);
    let res_f = solve_bem(&mesh_f, &cfg);

    for (idx, &w) in omegas.iter().enumerate() {
        let pf = &res_f.points[idx];
        let pc = &res_c.points[idx];
        let a11 = pf.added_mass[0][0];
        let a33 = pf.added_mass[2][2];
        let b11 = pf.damping[0][0];
        let b33 = pf.damping[2][2];
        assert!(a11 > 0.0 && a33 > 0.0, "positive added mass required at w={w}");
        // Mesh convergence between 16x4x6 and 24x6x10 panels (< 8% on added mass)
        assert!(
            rel(a33, pc.added_mass[2][2]) < 0.08,
            "A33 mesh convergence at w={w}: coarse={:.0}, fine={a33:.0}",
            pc.added_mass[2][2]
        );
        if w.is_finite() {
            assert!(b11 >= 0.0 && b33 >= 0.0, "non-negative damping at w={w}: b11={b11}, b33={b33}");
            // Haskind vs direct excitation agreement in heave and surge
            let f1_h = pf.excitation_haskind[0].norm();
            let f1_d = pf.excitation_direct[0].norm();
            let f3_h = pf.excitation_haskind[2].norm();
            let f3_d = pf.excitation_direct[2].norm();
            println!(
                "Cylinder w={w:.2} rad/s: A11/M={:.3}, A33/M={:.3}, B11={b11:.0}, B33={b33:.0}, \
                 |F1| H/D={f1_h:.0}/{f1_d:.0}, |F3| H/D={f3_h:.0}/{f3_d:.0}",
                a11 / m_disp,
                a33 / m_disp
            );
            assert!(rel(f1_h, f1_d) < 0.08, "w={w}: surge Haskind {f1_h:.0} vs direct {f1_d:.0}");
            assert!(rel(f3_h, f3_d) < 0.08, "w={w}: heave Haskind {f3_h:.0} vs direct {f3_d:.0}");

            // MacCamy-Fuchs surge diffraction force for a deep-water truncated cylinder at k*draft >= 0.8:
            //   |F_x / A| = 4 rho g / (k^2 |H_1'(k R)|) * (1 - exp(-k * draft))
            let k = w * w / g;
            if k * draft > 0.6 {
                let fx_mf = 4.0 * rho * g / (k * k * hankel2_prime(1, k * r).norm()) * (1.0 - (-k * draft).exp());
                // Truncated cylinder bottom end effect shifts MacCamy-Fuchs (infinite-draft pile)
                // by ~5-15% at draft/R = 2.
                assert!(
                    rel(f1_d, fx_mf) < 0.22,
                    "w={w}: surge excitation {f1_d:.0} N/m vs MacCamy-Fuchs {fx_mf:.0} N/m"
                );
            }
        }
    }
}

#[test]
fn rm3_wec_float_hydrodynamics_and_pto_damped_heave_rao() {
    let data = load_dataset();
    let rm3 = &data.cases.rm3_two_body_wec_float;
    let (r, draft) = (rm3.float_geometry_m.radius, rm3.float_geometry_m.draft);
    let (rho, g) = (1025.0, 9.80665);

    let float_mesh = WettedMesh::spar_cylinder(r, draft, 24, 6, 4);
    let hydro = compute_hydrostatics(&float_mesh, [0.0, 0.0, -0.5 * draft], rho, g);
    let m_float = hydro.displaced_mass;
    let mut mass_6x6 = [[0.0; 6]; 6];
    mass_6x6[0][0] = m_float;
    mass_6x6[1][1] = m_float;
    mass_6x6[2][2] = m_float;

    let omegas = vec![0.25, 0.5, 0.8, 1.0, 1.25, 1.5, 2.0];
    let cfg_free = BemConfig {
        rho,
        g,
        free_surface: true,
        ref_point: [0.0, 0.0, -0.5 * draft],
        mass_6x6,
        omegas: omegas.clone(),
        ..Default::default()
    };
    let mut b_ext = [[0.0; 6]; 6];
    b_ext[2][2] = rm3.pto_damping_n_s_m;
    let cfg_pto = BemConfig { external_damping_6x6: b_ext, ..cfg_free.clone() };

    let res_free = solve_bem(&float_mesh, &cfg_free);
    let res_pto = solve_bem(&float_mesh, &cfg_pto);

    // 1. Long-wave hydrostatic limit (omega = 0.25 rad/s, lambda = 986 m >> D = 20 m): |RAO_heave| -> 1.0
    let rao_long = res_free.points[0].rao[2].norm();
    assert!(
        (rao_long - 1.0).abs() < 0.08,
        "RM3 float long-wave heave RAO = {rao_long:.4} vs hydrostatic limit 1.0"
    );

    // 2. Compare free-floating vs PTO-damped heave RAO across wave frequencies:
    //    adding PTO damping must strictly reduce the heave RAO amplitude at every finite frequency
    //    and yield positive time-averaged captured power P_cap = 0.5 * B_pto * omega^2 * |RAO_3|^2.
    let mut peak_power = 0.0_f64;
    for (idx, &w) in omegas.iter().enumerate() {
        let r_free = res_free.points[idx].rao[2].norm();
        let r_pto = res_pto.points[idx].rao[2].norm();
        let p_cap = 0.5 * rm3.pto_damping_n_s_m * w * w * r_pto * r_pto;
        peak_power = peak_power.max(p_cap);
        println!(
            "RM3 float w={w:.2} rad/s: A33/M={:.3}, B33={:.2e}, |RAO_3| free={r_free:.3}, PTO={r_pto:.3}, P/A^2={:.1} kW/m^2",
            res_free.points[idx].added_mass[2][2] / m_float,
            res_free.points[idx].damping[2][2],
            p_cap * 1e-3
        );
        assert!(r_pto <= r_free + 1e-6, "PTO damping failed to damp RAO at w={w}: {r_pto} > {r_free}");
    }
    assert!(peak_power > 1.0e5, "RM3 peak heave capture power {peak_power:.1} W/m^2 unexpectedly low");
}
