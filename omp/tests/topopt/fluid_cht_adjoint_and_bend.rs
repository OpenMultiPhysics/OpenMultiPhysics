//! Stokes Poiseuille analytical validation, coupled Navier–Stokes + CHT adjoints, and pipe-bend TopOpt.
//!
//! 1. **2D Planar Poiseuille Stokes flow:**
//!    Straight channel $[0, L] \times [0, H]$ ($L = 0.20\text{ m}$, $H = 0.02\text{ m}$, depth
//!    $d = 1.0\text{ m}$, $\mu = 10^{-3}\text{ Pa}\cdot\text{s}$) with parabolic inlet velocity
//!    $u(y) = 4 u_{\max} (y/H)(1 - y/H)$, $u_{\max} = 0.05\text{ m/s}$ ($\bar{u} = \frac{2}{3} u_{\max}$),
//!    no-slip top/bottom walls, and zero-pressure outlet (Batchelor, *An Introduction to Fluid
//!    Dynamics*, 1967, §4.2):
//!    $$\Delta P_{\text{exact}} = \frac{8 \mu u_{\max} L}{H^2} = 0.20\text{ Pa}, \qquad
//!      \Phi_{\text{exact}} = Q\,\Delta P_{\text{exact}} = \frac{16 \mu u_{\max}^2 L d}{3 H} = 1.3333\times 10^{-4}\text{ W}.$$
//!    Verifies machine-precision discrete continuity (`mass_imbalance_rel < 1e-12`), analytical
//!    pressure drop and dissipation within `1%` (midpoint inlet quadrature discretization error
//!    $1/(2 n_y^2) \approx 0.2\%$ at $n_y = 16$), and centerline velocity within `1%`.
//! 2. **Coupled Navier–Stokes + CHT discrete adjoint vs centered FD ($< 10^{-5}$):**
//!    Evaluates `FluidChtProblem::cold_plate_cht_2d` with nonlinear convection (`include_convection = true`)
//!    via `eval_fluid_cht_all_sensitivities`, verifying exact coupled discrete adjoint sensitivities
//!    for $\Delta P$, $T_{\text{KS}}$, and $\Phi$ against centered FD ($h = 10^{-6}$), along with
//!    machine-precision mass and first-law energy conservation (`< 1e-12`).
//! 3. **Bounded Borrvall–Petersson $90^\circ$ pipe-bend MMA optimization:**
//!    Runs `solve_fluid_cht_topopt` on `FluidChtProblem::pipe_bend_2d(16, 16, 0.30)` and verifies
//!    strong power-dissipation reduction vs the uniform-density baseline at the final Brinkman
//!    penalty, strict fluid volume-fraction feasibility, and machine-precision mass conservation.
//!
//! # References
//! * G. K. Batchelor, *An Introduction to Fluid Dynamics*, Cambridge University Press, 1967 (§4.2).
//! * T. Borrvall, J. Petersson, "Topology optimization of fluids in Stokes flow",
//!   *Int. J. Numer. Meth. Fluids* 41(1):77–107, 2003.
//! * F. H. Harlow, J. E. Welch, "Numerical calculation of time-dependent viscous incompressible
//!   flow of fluid with free surface", *Phys. Fluids* 8(12):2182–2189, 1965.

use omp::topopt::{
    FlowBoundaryBc, FluidChtObjective, FluidChtProblem, FluidChtSolverCache, eval_fluid_cht,
    eval_fluid_cht_all_sensitivities, solve_fluid_cht_topopt,
};

#[test]
fn stokes_poiseuille_pressure_drop_and_mass_conservation() {
    let nx = 20usize;
    let ny = 16usize;
    let lx = 0.20_f64;
    let ly = 0.02_f64;
    let mu = 1.0e-3_f64;
    let u_max = 0.05_f64;

    let mut prob = FluidChtProblem::new(nx, ny, lx, ly);
    prob.depth_m = 1.0;
    prob.rho_fluid_kg_m3 = 0.0;
    prob.include_convection = false;
    prob.mu_pa_s = mu;
    prob.alpha_min = 0.0;
    prob.alpha_max = 1.0e5;
    prob.objective = FluidChtObjective::PressureDrop;
    prob.solver_opts.use_quadratic_wall = true;

    let dy = prob.dy();
    for j in 0..ny {
        let s = ((j as f64 + 0.5) * dy) / ly;
        prob.west_bc[j] = FlowBoundaryBc::Inlet {
            u_n: 4.0 * u_max * s * (1.0 - s),
            u_t: 0.0,
        };
        prob.east_bc[j] = FlowBoundaryBc::Outlet {
            p_out_pa: 0.0,
            group: 0,
        };
    }

    let open_fluid = vec![1.0_f64; prob.n_cells()];
    let mut cache = FluidChtSolverCache::default();
    let ev = eval_fluid_cht(&prob, &open_fluid, false, &mut cache).expect("Poiseuille solve");

    // 1. Machine-precision discrete continuity.
    assert!(
        ev.mass_imbalance_rel < 1e-12,
        "Stokes Poiseuille mass imbalance {:.3e} >= 1e-12",
        ev.mass_imbalance_rel
    );

    // 2. Closed-form Poiseuille pressure drop and power dissipation.
    let dp_exact = 8.0 * mu * u_max * lx / (ly * ly); // 0.20 Pa
    let q_exact = (2.0 / 3.0) * u_max * ly * prob.depth_m;
    let phi_exact = dp_exact * q_exact;

    // 1% tolerance accounts for cell-midpoint discretization of the parabolic inlet profile
    // (1 / (2 * ny^2) ~ 0.20% at ny = 16).
    let dp_rel = (ev.pressure_drop_pa - dp_exact).abs() / dp_exact;
    assert!(
        dp_rel < 0.01,
        "Poiseuille dP={:.6} Pa vs exact={:.6} Pa (rel={:.3e})",
        ev.pressure_drop_pa,
        dp_exact,
        dp_rel
    );
    let phi_rel = (ev.power_dissipation_w - phi_exact).abs() / phi_exact;
    assert!(
        phi_rel < 0.01,
        "Poiseuille dissipation={:.6e} W vs exact={:.6e} W (rel={:.3e})",
        ev.power_dissipation_w,
        phi_exact,
        phi_rel
    );

    // 3. Centerline velocity at mid-channel matches parabolic peak u_max.
    let mid_i = nx / 2;
    let u_center_avg = 0.5
        * (ev.u_cell[prob.cell_idx(mid_i, ny / 2 - 1)] + ev.u_cell[prob.cell_idx(mid_i, ny / 2)]);
    // At y = H/2 +/- dy/2, exact parabola value is u_max * (1 - 1/ny^2).
    let u_mid_exact = u_max * (1.0 - 1.0 / ((ny * ny) as f64));
    let u_rel = (u_center_avg - u_mid_exact).abs() / u_mid_exact;
    assert!(
        u_rel < 0.01,
        "Poiseuille centerline u={:.6} vs exact={:.6} (rel={:.3e})",
        u_center_avg,
        u_mid_exact,
        u_rel
    );
}

#[test]
fn coupled_navier_stokes_cht_adjoint_matches_centered_fd() {
    let mut prob = FluidChtProblem::cold_plate_cht_2d(10, 8, 0.50);
    prob.include_convection = true;
    prob.solver_opts.newton_tol = 1e-12;
    let nc = prob.n_cells();

    let rho: Vec<f64> = (0..nc)
        .map(|c| {
            let i = c / prob.ny;
            let j = c % prob.ny;
            0.25 + 0.60 * ((0.5 * i as f64 + 0.7 * j as f64 + 0.3).sin().abs())
        })
        .collect();

    let mut cache = FluidChtSolverCache::default();
    let base = eval_fluid_cht_all_sensitivities(&prob, &rho, &mut cache)
        .expect("coupled NS+CHT adjoint solve");
    assert!(
        base.mass_imbalance_rel < 1e-12,
        "NS+CHT mass imbalance {:.3e} >= 1e-12",
        base.mass_imbalance_rel
    );
    assert!(
        base.energy_imbalance_rel < 1e-12,
        "NS+CHT energy imbalance {:.3e} >= 1e-12",
        base.energy_imbalance_rel
    );

    let probes = [
        prob.cell_idx(1, 3),
        prob.cell_idx(3, 4),
        prob.cell_idx(4, 2),
        prob.cell_idx(5, 5),
        prob.cell_idx(7, 3),
        prob.cell_idx(8, 4),
    ];
    let h = 1e-6_f64;
    for &c in &probes {
        let mut rp = rho.clone();
        let mut rm = rho.clone();
        rp[c] += h;
        rm[c] -= h;
        let ep = eval_fluid_cht(&prob, &rp, false, &mut cache).unwrap();
        let em = eval_fluid_cht(&prob, &rm, false, &mut cache).unwrap();

        let fd_dp = (ep.pressure_drop_pa - em.pressure_drop_pa) / (2.0 * h);
        let adj_dp = base.d_dp_drho[c];
        let rel_dp = (adj_dp - fd_dp).abs() / fd_dp.abs().max(adj_dp.abs()).max(1e-12);
        assert!(
            rel_dp < 1e-5,
            "coupled NS+CHT d(dP)/drho[{c}] mismatch: adj={adj_dp:.8e}, fd={fd_dp:.8e}, rel={rel_dp:.2e}"
        );

        let fd_tks = (ep.ks_peak_temp_k - em.ks_peak_temp_k) / (2.0 * h);
        let adj_tks = base.d_tks_drho[c];
        let rel_tks = (adj_tks - fd_tks).abs() / fd_tks.abs().max(adj_tks.abs()).max(1e-12);
        assert!(
            rel_tks < 1e-5,
            "coupled NS+CHT d(T_KS)/drho[{c}] mismatch: adj={adj_tks:.8e}, fd={fd_tks:.8e}, rel={rel_tks:.2e}"
        );

        let fd_phi = (ep.power_dissipation_w - em.power_dissipation_w) / (2.0 * h);
        let adj_phi = base.d_phi_drho[c];
        let rel_phi = (adj_phi - fd_phi).abs() / fd_phi.abs().max(adj_phi.abs()).max(1e-12);
        assert!(
            rel_phi < 1e-5,
            "coupled NS+CHT d(Phi)/drho[{c}] mismatch: adj={adj_phi:.8e}, fd={fd_phi:.8e}, rel={rel_phi:.2e}"
        );
    }
}

#[test]
fn borrvall_petersson_pipe_bend_mma_reduces_dissipation() {
    let vol_max = 0.30_f64;
    let mut prob = FluidChtProblem::pipe_bend_2d(16, 16, vol_max);
    prob.topopt_cfg.max_iter = 35;
    prob.topopt_cfg.q_brinkman_stages = vec![(0, 0.01), (18, 0.1)];

    let res = solve_fluid_cht_topopt(&prob).expect("pipe bend MMA optimization");

    // Uniform-density baseline evaluated at the final continuation Brinkman parameter q_f = 0.1.
    let mut prob_qfin = prob.clone();
    prob_qfin.q_brinkman = 0.1;
    let mut cache = FluidChtSolverCache::default();
    let unif = eval_fluid_cht(&prob_qfin, &vec![vol_max; prob.n_cells()], false, &mut cache)
        .expect("uniform baseline solve");

    assert!(
        res.final_vol_frac <= vol_max + 1e-3,
        "pipe bend fluid volume fraction {:.4} exceeded limit {:.4}",
        res.final_vol_frac,
        vol_max
    );
    assert!(
        res.eval.mass_imbalance_rel < 1e-12,
        "pipe bend mass imbalance {:.3e} >= 1e-12",
        res.eval.mass_imbalance_rel
    );
    assert!(
        res.eval.power_dissipation_w < 0.30 * unif.power_dissipation_w,
        "pipe bend dissipation did not drop cleanly: opt={:.4e} W vs uniform={:.4e} W",
        res.eval.power_dissipation_w,
        unif.power_dissipation_w
    );
}
