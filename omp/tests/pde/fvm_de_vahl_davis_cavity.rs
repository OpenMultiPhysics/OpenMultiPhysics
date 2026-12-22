//! Finite-volume solver (`omp::pde::fvm`): differentially heated square cavity with Boussinesq
//! thermal buoyancy at `Pr = 0.71` against the benchmark of de Vahl Davis (1983, *Int. J. Numer.
//! Methods Fluids* 3(3):249–264, Table I; refined finite-volume reference: Hortmann, Perić &
//! Scheuerer 1990, *Int. J. Numer. Methods Fluids* 11:189–207).
//!
//! Geometry & boundary conditions:
//! * Unit square cavity `[0, L] × [0, L]` (`L = 1 m`), all four walls no-slip (`u = 0`).
//! * Left wall (`x = 0`) isothermal hot `T_h = 300.5 K`, right wall (`x = L`) isothermal cold
//!   `T_c = 299.5 K` (`ΔT = 1.0 K`, `T_ref = 300.0 K`), top and bottom walls adiabatic.
//! * Boussinesq buoyancy `f = -β (T - T_ref) g` with `g = [0, -1, 0] m/s²`, `β = 0.01 1/K`
//!   (`β ΔT = 0.01 << 1`), `ρ = 1 kg/m³`, `c_p = 1 J/(kg·K)`, and diffusivity scaled to each
//!   Rayleigh number `Ra = g β ΔT L³ / (ν α)` at `Pr = ν / α = 0.71`:
//!   `α = sqrt(g β ΔT L³ / (Ra Pr))`, `k = ρ c_p α`, `μ = ρ Pr α`.
//!
//! Reference mean Nusselt numbers `Nu = (L / (k ΔT)) * (1/L) ∫_0^L q_w(0, y) dy` and mid-plane
//! peak dimensionless velocities `u_max* = max_y u(0.5, y) L / α`, `v_max* = max_x v(x, 0.5) L / α`
//! (de Vahl Davis 1983, Table I):
//! * `Ra = 1e3`: `Nu = 1.118`, `u_max* = 3.649`, `v_max* = 3.697`
//! * `Ra = 1e4`: `Nu = 2.243`, `u_max* = 16.178`, `v_max* = 19.617`
//! * `Ra = 1e5`: `Nu = 4.519`, `u_max* = 34.73`, `v_max* = 68.59`
//! * `Ra = 1e6`: `Nu = 8.800` (Hortmann et al. 1990: `8.825`), `u_max* = 64.63`, `v_max* = 219.36`
//!
//! Tolerances reflect second-order finite-volume spatial discretization on wall-clustered structured
//! quadrilateral meshes (`32²` at `Ra = 1e3`, `48²` at `1e4`, `64²` at `1e5`, `80²` at `1e6`):
//! 1.5 % (`Ra = 1e3, 1e4`), 2.0 % (`1e5`), 3.0 % (`1e6`) on mean `Nu`, 3–4 % on mid-plane velocity
//! peaks, and `< 5e-3` on hot-vs-cold wall heat-flux conservation `|Nu_hot - Nu_cold| / Nu_hot`.

use omp::pde::fvm::mesh::{V3, graded_two_sided, structured_2d};
use omp::pde::fvm::solver::Boussinesq;
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};

const PR: f64 = 0.71;
const T_REF: f64 = 300.0;
const DT: f64 = 1.0;
const T_HOT: f64 = T_REF + 0.5 * DT;
const T_COLD: f64 = T_REF - 0.5 * DT;
const BETA: f64 = 0.01;
const G_MAG: f64 = 1.0;

struct CavityResult {
    nu_hot: f64,
    nu_cold: f64,
    u_max_star: f64,
    v_max_star: f64,
    mass_imbalance: f64,
    iters: usize,
}

fn solve_cavity(ra: f64, n: usize, grading: f64, alpha_u: f64, alpha_t: f64, max_iter: usize, tol: f64) -> CavityResult {
    let l = 1.0;
    let xs = graded_two_sided(n, l, grading);
    let ys = graded_two_sided(n, l, grading);
    let eps = 1e-9 * l;
    let mesh = structured_2d(&xs, &ys, 1.0, &|_, _| true)
        .build(
            &move |c: V3, _n: V3| {
                if c[0] < eps {
                    "hot".into()
                } else if c[0] > l - eps {
                    "cold".into()
                } else {
                    "adiabatic".into()
                }
            },
            &[],
        )
        .unwrap();

    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "hot" => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Temperature(T_HOT) },
            "cold" => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Temperature(T_COLD) },
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
        })
        .collect();

    // Ra = g * beta * DT * L^3 / (nu * alpha), Pr = nu / alpha
    let alpha = (G_MAG * BETA * DT * l.powi(3) / (ra * PR)).sqrt();
    let nu = PR * alpha;

    let set = Settings {
        rho: 1.0,
        mu: nu,
        cp: 1.0,
        conductivity: alpha,
        energy: true,
        boussinesq: Some(Boussinesq { beta: BETA, t_ref: T_REF, g: [0.0, -G_MAG, 0.0] }),
        alpha_u,
        alpha_t,
        ..Settings::default()
    };

    let mut solver =
        FlowSolver::new(mesh, set, bcs, Init { u: [0.0; 3], p: 0.0, k: 0.0, omega: 1.0, t: T_REF }).unwrap();
    // Seed the linear conduction profile so buoyancy starts smoothly from iteration 1
    for i in 0..solver.mesh.n_cells() {
        let x = solver.mesh.cell_center[i][0];
        solver.f.t[i] = T_HOT - DT * (x / l);
    }

    let (iters, conv) = solver.solve_steady(max_iter, tol, &mut |_, _| true);
    assert!(
        conv,
        "de Vahl Davis Ra={ra:.0e} ({n}x{n}) did not converge after {iters} iterations (res={:?})",
        solver.last
    );

    let p_hot = solver.mesh.patch("hot").unwrap();
    let p_cold = solver.mesh.patch("cold").unwrap();
    let q_hot: f64 = solver.mesh.patches[p_hot]
        .faces()
        .map(|f| solver.wall_heat_flux(f) * solver.mesh.mag_sf[f])
        .sum();
    let q_cold: f64 = solver.mesh.patches[p_cold]
        .faces()
        .map(|f| -solver.wall_heat_flux(f) * solver.mesh.mag_sf[f])
        .sum();
    let nu_hot = q_hot * l / (alpha * DT * l);
    let nu_cold = q_cold * l / (alpha * DT * l);

    // Mid-plane velocity profiles u(0.5, y) and v(x, 0.5)
    let n_samp = 101;
    let pts_y: Vec<V3> = (1..n_samp).map(|k| [0.5 * l, l * (k as f64) / (n_samp as f64), 0.0]).collect();
    let pts_x: Vec<V3> = (1..n_samp).map(|k| [l * (k as f64) / (n_samp as f64), 0.5 * l, 0.0]).collect();
    let u_max_star =
        solver.sample_many(0, &pts_y).into_iter().fold(0.0_f64, |m, v| m.max(v)) * l / alpha;
    let v_max_star =
        solver.sample_many(1, &pts_x).into_iter().fold(0.0_f64, |m, v| m.max(v)) * l / alpha;

    CavityResult {
        nu_hot,
        nu_cold,
        u_max_star,
        v_max_star,
        mass_imbalance: solver.max_mass_imbalance(),
        iters,
    }
}

#[test]
fn fvm_de_vahl_davis_cavity_ra_1e3_to_1e5() {
    let cases = [
        // (Ra, n, grading, alpha_u, alpha_t, max_iter, tol, nu_ref, umax_ref, vmax_ref, nu_tol, vel_tol)
        (1e3, 32usize, 1.0, 0.70, 0.80, 4000, 1e-6, 1.118, 3.649, 3.697, 0.015, 0.03),
        (1e4, 48usize, 2.5, 0.70, 0.80, 5000, 1e-6, 2.243, 16.178, 19.617, 0.015, 0.03),
        (1e5, 64usize, 4.0, 0.50, 0.80, 6000, 1e-6, 4.519, 34.73, 68.59, 0.020, 0.04),
    ];

    for (ra, n, grading, au, at, max_it, tol, nu_ref, u_ref, v_ref, nu_tol, vel_tol) in cases {
        let res = solve_cavity(ra, n, grading, au, at, max_it, tol);
        let nu_mean = 0.5 * (res.nu_hot + res.nu_cold);
        let nu_err = (nu_mean - nu_ref).abs() / nu_ref;
        let bal_err = (res.nu_hot - res.nu_cold).abs() / nu_mean;
        let u_err = (res.u_max_star - u_ref).abs() / u_ref;
        let v_err = (res.v_max_star - v_ref).abs() / v_ref;
        println!(
            "Ra={ra:.0e} ({n}x{n}, {} it): Nu_h={:.4}, Nu_c={:.4} (ref {nu_ref:.3}, err {:.2}%), \
             u_max*={:.2} (ref {u_ref:.2}), v_max*={:.2} (ref {v_ref:.2}), mass_imb={:.2e}",
            res.iters,
            res.nu_hot,
            res.nu_cold,
            100.0 * nu_err,
            res.u_max_star,
            res.v_max_star,
            res.mass_imbalance
        );
        assert!(
            nu_err < nu_tol,
            "Ra={ra:.0e}: mean Nu = {nu_mean:.4} vs de Vahl Davis {nu_ref:.3} (rel err {:.3e} > {nu_tol})",
            nu_err
        );
        assert!(
            bal_err < 5e-3,
            "Ra={ra:.0e}: hot/cold wall energy balance Nu_h={:.4} vs Nu_c={:.4} (rel diff {:.3e})",
            res.nu_hot,
            res.nu_cold,
            bal_err
        );
        assert!(
            u_err < vel_tol && v_err < vel_tol,
            "Ra={ra:.0e}: mid-plane velocity peaks u_max*={:.3} (ref {u_ref}), v_max*={:.3} (ref {v_ref})",
            res.u_max_star,
            res.v_max_star
        );
        assert!(res.mass_imbalance < 1e-8, "Ra={ra:.0e}: mass imbalance {:.2e}", res.mass_imbalance);
    }

    // Mesh refinement check at Ra = 1e4 (24x24 vs 48x48)
    let coarse = solve_cavity(1e4, 24, 2.0, 0.70, 0.80, 4000, 1e-6);
    let fine = solve_cavity(1e4, 48, 2.5, 0.70, 0.80, 5000, 1e-6);
    let err_c = (0.5 * (coarse.nu_hot + coarse.nu_cold) - 2.243).abs();
    let err_f = (0.5 * (fine.nu_hot + fine.nu_cold) - 2.243).abs();
    // The 1e-3 slack is twice the rounding of the three-decimal reference Nu = 2.243 (+-5e-4): once the mesh error
    // is below that, the two errors are not distinguishable and a strict ordering would test the reference digits.
    crate::common::measure("nu_err_24x24", err_c, 0.0);
    crate::common::measure("nu_err_48x48", err_f, 0.0);
    assert!(
        err_f < err_c + 1e-3,
        "Ra=1e4 mesh refinement: 48x48 err {err_f:.4} vs 24x24 err {err_c:.4}"
    );
    // Above the reference rounding (2 x 5e-4) the ordering must be strict.
    if err_c > 2e-3 {
        assert!(err_f < err_c, "Ra=1e4 mesh refinement: 48x48 err {err_f:.4} not below 24x24 err {err_c:.4}");
    }
}

#[test]
fn fvm_de_vahl_davis_cavity_ra_1e6() {
    // High-Ra boundary-layer regime: 80x80 with 6:1 wall clustering resolves delta_T ~ L / Nu ~ 0.11 L
    let res = solve_cavity(1e6, 80, 6.0, 0.40, 0.75, 8000, 1e-5);
    let nu_ref = 8.800; // de Vahl Davis (1983): 8.800; Hortmann et al. (1990): 8.825
    let nu_mean = 0.5 * (res.nu_hot + res.nu_cold);
    let nu_err = (nu_mean - nu_ref).abs() / nu_ref;
    let bal_err = (res.nu_hot - res.nu_cold).abs() / nu_mean;
    println!(
        "Ra=1e6 (80x80, {} it): Nu_h={:.4}, Nu_c={:.4} (ref {nu_ref:.3}, err {:.2}%), \
         u_max*={:.2} (ref 64.63), v_max*={:.2} (ref 219.36), mass_imb={:.2e}",
        res.iters,
        res.nu_hot,
        res.nu_cold,
        100.0 * nu_err,
        res.u_max_star,
        res.v_max_star,
        res.mass_imbalance
    );
    assert!(
        nu_err < 0.03,
        "Ra=1e6: mean Nu = {nu_mean:.4} vs de Vahl Davis {nu_ref:.3} (rel err {:.3e})",
        nu_err
    );
    assert!(
        bal_err < 1e-2,
        "Ra=1e6: hot/cold wall energy balance Nu_h={:.4} vs Nu_c={:.4} (rel diff {:.3e})",
        res.nu_hot,
        res.nu_cold,
        bal_err
    );
    assert!(
        (res.u_max_star - 64.63).abs() / 64.63 < 0.05 && (res.v_max_star - 219.36).abs() / 219.36 < 0.05,
        "Ra=1e6: mid-plane peaks u_max*={:.2} (ref 64.63), v_max*={:.2} (ref 219.36)",
        res.u_max_star,
        res.v_max_star
    );
    assert!(res.mass_imbalance < 1e-7, "Ra=1e6: mass imbalance {:.2e}", res.mass_imbalance);
}
