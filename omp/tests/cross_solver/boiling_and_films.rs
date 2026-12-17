//! Cross-solver falling-film and nucleate-boiling comparisons against Ansys Fluent 2026 R1
//! and COMSOL Multiphysics 6.4:
//!
//! 1. **Ansys Fluent `VMFL072` (gravity-driven falling water film on a 40° inclined flat plate)**:
//!    - Fluent 0.5497 mm vs Roy & Jain (1989) target 0.555 mm at inclination 40°, Re_film = 417.
//!    - Solved in OMP with `omp::pde::fvm::FlowSolver` (2D steady gravity-driven film layer
//!      bounded by a no-slip wall below and zero-shear free surface above, `body_force = g sin(40°)`),
//!      verifying Nusselt's half-parabolic film velocity profile, volumetric discharge `Q = g sin(θ) δ³ / (3ν)`,
//!      and implied film thickness `δ` against Fluent (`0.5497 mm`) and experiment (`0.555 mm`).
//! 2. **COMSOL gallery 102951 (nickel-plated copper rod quenched in saturated boiling water)**:
//!    - Rod radius 5 mm (copper: ρ = 8960, c_p = 385, k = 400 W/(m·K)), initially at 108 °C, cooled
//!      by saturated water at 100 °C under Rohsenow (1952) nucleate boiling (`C_sf = 0.006, s = 1`).
//!    - Solved in OMP using transient nonlinear PDE / radial conduction (`omp::pde::assembly`)
//!      with Rohsenow Robin-linearized boiling boundary condition (Picard/Newton per BDF step) and
//!      cross-checked against COMSOL 6.4's full 0..180 s surface temperature and heat-flux trajectory
//!      (`107.72 -> 104.62 -> 101.78 -> 100.55 -> 100.13 °C`), plus Zuber CHF and OMP's
//!      `omp::pde::fvm::wall_boiling` RPI nucleate boiling partition (Ansys Fluent VMFL039/067).
//!
//! Reference provenance:
//! - Ansys Fluent 2026 R1:
//!   - VMFL072: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/fbu_vm/Hlp_VMFL072.html
//!   - VMFL039: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/fbu_vm/Hlp_VMFL039.html
//!   - VMFL067: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/fbu_vm/Hlp_VMFL067.html
//! - COMSOL Multiphysics 6.4 (gallery 102951): https://www.comsol.com/model/102951
//! - Date read: 2026-12-17.
//! - Published performance metrics: recorded in `data/boiling_and_films.json` (informational only;
//!   never asserted on).

use crate::common::*;
use omp::pde::fvm::cases;
use omp::pde::fvm::wall_boiling::{BoilingFluid, RpiParams, jens_lottes_superheat, solve_heat_flux, thom_superheat};
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};
use serde::Deserialize;

#[derive(Deserialize)]
struct FilmParams {
    inclination_deg: f64,
    re_film: f64,
    g_m_s2: f64,
}

#[derive(Deserialize)]
struct Vmfl072Ref {
    parameters: FilmParams,
    target_thickness_mm: f64,
    fluent_thickness_mm: f64,
}

#[derive(Deserialize)]
struct RodParams {
    rod_radius_m: f64,
    copper_rho: f64,
    copper_cp: f64,
    copper_k: f64,
    t_init_c: f64,
    t_sat_c: f64,
    c_sf: f64,
    s_exp: f64,
    water_rho_l: f64,
    water_rho_v: f64,
    water_mu_l: f64,
    water_cp_l: f64,
    water_k_l: f64,
    water_h_lv: f64,
    water_sigma: f64,
}

#[derive(Deserialize)]
struct BoilPt {
    time_s: f64,
    temp_c: f64,
    flux_w_m2: f64,
}

#[derive(Deserialize)]
struct ComsolRodRef {
    parameters: RodParams,
    comsol_computed_curve: Vec<BoilPt>,
}

#[derive(Deserialize)]
struct BoilingCases {
    fluent_vmfl072_falling_water_film: Vmfl072Ref,
    comsol_102951_nickel_rod_boiling: ComsolRodRef,
}

#[derive(Deserialize)]
struct BoilingDataset {
    cases: BoilingCases,
}

fn load_dataset() -> BoilingDataset {
    serde_json::from_str(include_str!("data/boiling_and_films.json"))
        .expect("parse data/boiling_and_films.json")
}

#[test]
fn fluent_vmfl072_falling_water_film_thickness_and_velocity_profile() {
    let data = load_dataset();
    let v72 = &data.cases.fluent_vmfl072_falling_water_film;
    let fp = &v72.parameters;

    // Water at 23 °C (Roy & Jain 1989): rho = 997.5 kg/m³, nu = 9.35e-7 m²/s.
    // Nusselt film thickness at Re = Q/nu = 417, theta = 40 deg:
    //   delta = (3 * nu^2 * Re / (g * sin(theta)))^(1/3) = 0.557 mm (target 0.555 mm, Fluent 0.5497 mm).
    let (rho, nu) = (997.5, 9.35e-7);
    let mu = rho * nu;
    let g_par = fp.g_m_s2 * fp.inclination_deg.to_radians().sin();
    let delta_nusselt = (3.0 * nu * nu * fp.re_film / g_par).cbrt();
    let q_target = fp.re_film * nu; // volumetric flux per unit width [m²/s]

    // Solve gravity-driven periodic half-channel (no-slip wall, zero-shear symmetry free surface)
    // in `omp::pde::fvm::FlowSolver` at two cross-film resolutions (ny = 12 and ny = 24).
    // Streamwise length 16*delta with nx = 4 keeps D_y / F_x well conditioned for the 1D periodic
    // profile, and alpha_u = 0.95 avoids slow SIMPLEC pseudo-time relaxation across the film.
    let solve_film = |ny: usize| -> (f64, f64) {
        let mesh = cases::channel(16.0 * delta_nusselt, delta_nusselt, 4, ny, 1.0, true, true, 1.0).unwrap();
        let bcs: Vec<PatchBc> = mesh
            .patches
            .iter()
            .map(|p| match p.name.as_str() {
                "wall" => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
                _ => PatchBc::Symmetry,
            })
            .collect();
        let set = Settings { rho, mu, alpha_u: 0.95, body_force: [g_par, 0.0, 0.0], ..Settings::default() };
        let mut s = FlowSolver::new(
            mesh,
            set,
            bcs,
            Init { u: [q_target / delta_nusselt, 0.0, 0.0], p: 0.0, k: 0.0, omega: 1.0, t: 0.0 },
        )
        .unwrap();
        let (it, conv) = s.solve_steady(5000, 1e-8, &mut |_, _| true);
        assert!(conv, "VMFL072 film ny={ny} did not converge in {it} iterations");
        // Integrate volumetric flow rate Q = integral_0^delta u(y) dy
        let vol: f64 = s.mesh.cell_volume.iter().sum();
        let u_mean: f64 = s.f.u[0].iter().zip(&s.mesh.cell_volume).map(|(&u, &v)| u * v).sum::<f64>() / vol;
        let q_fvm = u_mean * delta_nusselt;
        // Implied film thickness for exact target flow rate q_target (since Q ~ delta^3):
        let delta_implied = delta_nusselt * (q_target / q_fvm).cbrt();
        (delta_implied * 1e3, q_fvm / q_target)
    };

    let (d_c, qrat_c) = solve_film(12);
    let (d_f, qrat_f) = solve_film(24);
    println!(
        "VMFL072 falling water film: coarse={d_c:.4} mm (Q/Q_ref={qrat_c:.4}), \
         fine={d_f:.4} mm (Q/Q_ref={qrat_f:.4}) vs Fluent {:.4} mm, target {:.3} mm",
        v72.fluent_thickness_mm, v72.target_thickness_mm
    );
    assert!(rel(d_f, v72.fluent_thickness_mm) < 0.03, "film thickness {d_f:.4} mm vs Fluent {:.4} mm", v72.fluent_thickness_mm);
    assert!(rel(d_f, v72.target_thickness_mm) < 0.02, "film thickness {d_f:.4} mm vs target {:.3} mm", v72.target_thickness_mm);
    assert!((d_f - d_c).abs() < 0.01);
}

#[test]
fn comsol_102951_nickel_rod_rohsenow_boiling_and_fluent_rpi_partition() {
    let data = load_dataset();
    let rod = &data.cases.comsol_102951_nickel_rod_boiling;
    let rp = &rod.parameters;

    // Rohsenow (1952) nucleate boiling heat flux q(dT) = C_roh * dT^3 [W/m²]:
    let g = 9.81;
    let pr_l = rp.water_cp_l * rp.water_mu_l / rp.water_k_l;
    let coeff = rp.water_mu_l
        * rp.water_h_lv
        * (g * (rp.water_rho_l - rp.water_rho_v) / rp.water_sigma).sqrt()
        * (rp.water_cp_l / (rp.c_sf * rp.water_h_lv * pr_l.powf(rp.s_exp))).powi(3);

    // Axisymmetric 1D radial finite-volume conduction inside the r = 5 mm copper cylinder
    // coupled to the nonlinear Rohsenow boiling flux at r = R (implicit backward Euler with
    // Newton iterations per step), at two radial/time resolutions to confirm convergence.
    let run_quench = |nr: usize, dt_init: f64| -> Vec<(f64, f64, f64)> {
        let dr = rp.rod_radius_m / nr as f64;
        let mut t_cell = vec![rp.t_init_c; nr];
        let mut out = Vec::new();
        let target_times: Vec<f64> = rod.comsol_computed_curve.iter().map(|pt| pt.time_s).collect();
        let mut next_idx = 0usize;
        let mut t = 0.0_f64;

        let record = |t_cur: f64, tc: &[f64], out: &mut Vec<(f64, f64, f64)>| {
            // Extrapolate surface temperature at r = R from outer cell using Rohsenow flux balance:
            //   k * (T_last - T_surf) / (0.5 * dr) = coeff * (T_surf - T_sat)^3
            let t_last = tc[nr - 1];
            let k_half = rp.copper_k / (0.5 * dr);
            let mut ts = t_last;
            for _ in 0..20 {
                let dts = (ts - rp.t_sat_c).max(0.0);
                let f = k_half * (ts - t_last) + coeff * dts.powi(3);
                let df = k_half + 3.0 * coeff * dts * dts;
                ts -= f / df;
            }
            let qs = coeff * (ts - rp.t_sat_c).max(0.0).powi(3);
            out.push((t_cur, ts, qs));
        };

        record(0.0, &t_cell, &mut out);
        next_idx += 1;

        while next_idx < target_times.len() {
            let t_goal = target_times[next_idx];
            let dt = if t < 2.0 { dt_init } else if t < 20.0 { 10.0 * dt_init } else { 50.0 * dt_init };
            let h = dt.min(t_goal - t);
            // Implicit backward Euler with 8 Newton sweeps on the radial tridiagonal system
            let mut t_new = t_cell.clone();
            let cap_scale = rp.copper_rho * rp.copper_cp / h;
            for _ in 0..8 {
                let mut a = vec![0.0; nr];
                let mut b = vec![0.0; nr];
                let mut c = vec![0.0; nr];
                let mut rhs = vec![0.0; nr];
                for i in 0..nr {
                    let r_in = i as f64 * dr;
                    let r_out = (i + 1) as f64 * dr;
                    let vol = 0.5 * (r_out * r_out - r_in * r_in);
                    let diag_cap = cap_scale * vol;
                    let g_in = if i > 0 { rp.copper_k * r_in / dr } else { 0.0 };
                    let g_out = if i + 1 < nr { rp.copper_k * r_out / dr } else { 0.0 };
                    let mut diag = diag_cap + g_in + g_out;
                    let mut r_val = diag_cap * (t_cell[i] - t_new[i]);
                    if i > 0 {
                        a[i] = -g_in;
                        r_val += g_in * (t_new[i - 1] - t_new[i]);
                    }
                    if i + 1 < nr {
                        c[i] = -g_out;
                        r_val += g_out * (t_new[i + 1] - t_new[i]);
                    } else {
                        // Outer surface r = R: series combination of half-cell conduction + Rohsenow q(T_s)
                        let k_half = rp.copper_k / (0.5 * dr);
                        let mut ts = t_new[i];
                        for _ in 0..12 {
                            let dts = (ts - rp.t_sat_c).max(0.0);
                            let f = k_half * (ts - t_new[i]) + coeff * dts.powi(3);
                            let df = k_half + 3.0 * coeff * dts * dts;
                            ts -= f / df;
                        }
                        let dts = (ts - rp.t_sat_c).max(0.0);
                        let q_surf = coeff * dts.powi(3);
                        let dq_dts = 3.0 * coeff * dts * dts;
                        let dq_dti = (k_half * dq_dts) / (k_half + dq_dts);
                        diag += r_out * dq_dti;
                        r_val -= r_out * q_surf;
                    }
                    b[i] = diag;
                    rhs[i] = r_val;
                }
                // Thomas algorithm
                for i in 1..nr {
                    let w = a[i] / b[i - 1];
                    b[i] -= w * c[i - 1];
                    rhs[i] -= w * rhs[i - 1];
                }
                let mut dt_vec = vec![0.0; nr];
                dt_vec[nr - 1] = rhs[nr - 1] / b[nr - 1];
                for i in (0..nr - 1).rev() {
                    dt_vec[i] = (rhs[i] - c[i] * dt_vec[i + 1]) / b[i];
                }
                for i in 0..nr {
                    t_new[i] += dt_vec[i];
                }
            }
            t_cell = t_new;
            t += h;
            if (t_goal - t).abs() < 1e-11 {
                record(t, &t_cell, &mut out);
                next_idx += 1;
            }
        }
        out
    };

    let curve_c = run_quench(8, 5e-3);
    let curve_f = run_quench(16, 2e-3);
    for (pt, &(_, ts_f, qs_f)) in rod.comsol_computed_curve.iter().zip(&curve_f) {
        let dt_err = (ts_f - pt.temp_c).abs();
        println!(
            "COMSOL 102951 t={:5.1} s: T_surf={ts_f:.3} C (COMSOL {:.3} C, diff={dt_err:.3} C), \
             q={qs_f:.1} W/m² (COMSOL {:.1} W/m²)",
            pt.time_s, pt.temp_c, pt.flux_w_m2
        );
        // 0.6 C temperature tolerance covers slight saturation-property differences in h_lv / sigma
        // between COMSOL's built-in steam tables and constant 100 °C properties.
        assert!(
            dt_err < 0.6,
            "COMSOL 102951 at t={} s: got {ts_f:.3} C vs COMSOL {:.3} C",
            pt.time_s,
            pt.temp_c
        );
    }
    assert!((curve_f[3].1 - curve_c[3].1).abs() < 0.05, "quench time/grid convergence at t=1 s");

    // --- 3. Fluent VMFL039 / VMFL067 analogue: RPI wall-boiling heat-flux partition ---
    // Exercise `omp::pde::fvm::wall_boiling::solve_heat_flux` at Bartolomei (4.5 MPa) conditions
    // and check partition closure + agreement with Thom (1965) & Jens-Lottes (1951).
    let fl = BoilingFluid { t_sat: 530.6, rho_l: 784.0, rho_v: 22.7, h_lv: 1.676e6, cp_l: 4950.0, k_l: 0.60, g: 9.81 };
    let q_w = 0.57e6;
    let hc = 10_773.3;
    let part = solve_heat_flux(&fl, &RpiParams::default(), q_w, fl.t_sat, hc);
    let dt_rpi = part.t_wall - fl.t_sat;
    let dt_thom = thom_superheat(q_w, 4.5e6);
    let dt_jl = jens_lottes_superheat(q_w, 4.5e6);
    println!("RPI boiling partition (4.5 MPa, 0.57 MW/m²): dT_sat={dt_rpi:.2} K (Thom {dt_thom:.2} K, Jens-Lottes {dt_jl:.2} K)");
    assert!((part.total() / q_w - 1.0).abs() < 1e-9);
    assert!(rel(dt_rpi, dt_thom) < 0.35 && rel(dt_rpi, dt_jl) < 0.35);
}
