//! Laminar annulus and non-Newtonian channel fluid-mechanics benchmarks:
//!
//! 1. **Rotating concentric Taylor–Couette flow** (White 2006, *Viscous Fluid Flow*, 3rd ed.,
//!    §3-2.3; Taylor 1923):
//!    Annulus `R_in = 0.35 m`, `R_out = 1.00 m`, inner cylinder rotating at `ω_in = 0.001 rad/s`,
//!    outer cylinder stationary, `ν = 1e-5 m²/s`, `ρ = 1.0 kg/m³` (`Re = ω_in R_in (R_out − R_in)/ν
//!    = 22.75`, strictly laminar Couette regime). Exact analytical solution:
//!    - `U_θ(r) = A r + B / r`, with `A = −ω_in R_in² / (R_out² − R_in²) = −1.396011e-4 s⁻¹` and
//!      `B = ω_in R_in² R_out² / (R_out² − R_in²) = 1.396011e-4 m²/s`.
//!    - Radial centrifugal pressure balance `dP/dr = ρ U_θ(r)² / r`:
//!      `P(r) − P(r_0) = ρ [½ A² (r² − r_0²) + 2 A B ln(r/r_0) − ½ B² (1/r² − 1/r_0²)]`.
//!    Solved on a `24 × 64` polar quadrilateral annulus with `omp::pde::fvm::FlowSolver` (pure CPU,
//!    per-face tangential inner-wall velocity patches).
//!
//! 2. **Horizontal concentric cylinders natural convection** (Kuehn & Goldstein 1976, *J. Fluid
//!    Mech.* 74(4):695–719; Raithby & Hollands 1975, *Adv. Heat Transfer* 11:265–315; Incropera
//!    et al., §9.7.3):
//!    Inner cylinder `R_i = 17.8 mm` at `T_i = 347 K`, outer cylinder `R_o = 46.25 mm` at
//!    `T_o = 327 K` (`L = 28.45 mm`, `D_o / D_i = 2.598`), air Boussinesq at `T_ref = 337 K`
//!    (`ρ = 1.046 kg/m³`, `μ = 2.02e-5 Pa·s`, `k = 0.0288 W/(m·K)`, `c_p = 1008 J/(kg·K)`,
//!    `β = 1/337 K⁻¹`, `Pr = 0.707`, `Ra_L = 2.54 × 10⁴`). Pure conduction carries
//!    `Q_cond = 2π k ΔT / ln(R_o / R_i) = 3.790 W/m`; Raithby–Hollands / Kuehn–Goldstein gives
//!    equivalent conductivity ratio `k_eq = Q / Q_cond = 2.580`. Solved on a wall-clustered
//!    `28 × 64` polar annulus with `omp::pde::fvm::FlowSolver` (pure CPU).
//!
//! 3. **Non-Newtonian 3:1 sudden-expansion channel** (Tanner 1992, *Engineering Rheology*; Bird,
//!    Armstrong & Hassager 1987, *Dynamics of Polymeric Liquids*, vol. 1, §4.2):
//!    2D channel expanding 3:1 from `H_in = 0.05 m` to `H_out = 0.15 m` via `cfd_domain` (`omp-lbm`
//!    D2Q9 Carreau–Yasuda rheology, gated on `require_lbm()`), comparing power-law indices
//!    `n = 0.5` (shear-thinning), `n = 1.0` (Newtonian), and `n = 1.5` (shear-thickening).
//!    Downstream in the fully developed expanded channel (`|2y/H| = 0.5`), the exact power-law
//!    velocity profile is `u(y) / u_max = 1 − |2y/H|^((n+1)/n)`:
//!    `0.875` (`n = 0.5`, blunter than parabolic), `0.750` (`n = 1.0`, exact parabola), and
//!    `0.685` (`n = 1.5`, sharper than parabolic).

use crate::common::*;
use omp::pde::fvm::mesh::{CellShape, Mesh, MeshBuilder, V3, graded_two_sided};
use omp::pde::fvm::ops::GradScheme;
use omp::pde::fvm::solver::Boussinesq;
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};
use std::f64::consts::PI;

/// Builds a 2D structured polar annulus (`r ∈ [r_in, r_out]`, `θ ∈ [0, 2π)`) with `nr` radial
/// layers (two-sided wall grading `radial_ratio`) and `nt` azimuthal sectors.
/// When `split_inner_faces` is true, each inner-wall face receives its own patch name `inner_{k}`
/// so spatially varying tangential wall velocity `u = [-ω y, ω x, 0]` can be prescribed exactly.
fn build_annulus_mesh(r_in: f64, r_out: f64, nr: usize, nt: usize, radial_ratio: f64, split_inner_faces: bool) -> Mesh {
    let rs: Vec<f64> = graded_two_sided(nr, r_out - r_in, radial_ratio).into_iter().map(|s| r_in + s).collect();
    let mut mb = MeshBuilder::new(2, 1.0);
    for &r in &rs {
        for it in 0..nt {
            let th = 2.0 * PI * it as f64 / nt as f64;
            mb.points.push([r * th.cos(), r * th.sin(), 0.0]);
        }
    }
    let vid = |ir: usize, it: usize| ir * nt + (it % nt);
    for ir in 0..nr {
        for it in 0..nt {
            mb.cells.push(CellShape::Polygon(vec![
                vid(ir, it),
                vid(ir + 1, it),
                vid(ir + 1, it + 1),
                vid(ir, it + 1),
            ]));
        }
    }
    let r_mid = 0.5 * (r_in + r_out);
    mb.build(
        &move |c: V3, _n: V3| {
            let rad = c[0].hypot(c[1]);
            if rad < r_mid {
                if split_inner_faces {
                    let mut ang = c[1].atan2(c[0]);
                    if ang < 0.0 {
                        ang += 2.0 * PI;
                    }
                    let idx = ((ang / (2.0 * PI)) * nt as f64).floor() as usize % nt;
                    format!("inner_{idx}")
                } else {
                    "inner".into()
                }
            } else {
                "outer".into()
            }
        },
        &[],
    )
    .expect("build 2D polar annulus FVM mesh")
}

#[test]
fn taylor_couette_annulus_velocity_and_pressure_fvm() {
    let (r_in, r_out, omega_in, nu, rho) = (0.35_f64, 1.0, 0.001, 1.0e-5, 1.0);
    let a_coef = -omega_in * r_in * r_in / (r_out * r_out - r_in * r_in);
    let b_coef = omega_in * r_in * r_in * r_out * r_out / (r_out * r_out - r_in * r_in);
    let u_theta_exact = |r: f64| a_coef * r + b_coef / r;
    let dp_exact = |r0: f64, r1: f64| {
        rho * (0.5 * a_coef * a_coef * (r1 * r1 - r0 * r0)
            + 2.0 * a_coef * b_coef * (r1 / r0).ln()
            - 0.5 * b_coef * b_coef * (1.0 / (r1 * r1) - 1.0 / (r0 * r0)))
    };

    let mesh = build_annulus_mesh(r_in, r_out, 24, 64, 1.0, true);
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| {
            if p.name.starts_with("inner_") {
                let fc = mesh.face_center[p.start];
                // Azimuthal velocity u = omega x r = (-omega * y, omega * x, 0)
                PatchBc::Wall { u: [-omega_in * fc[1], omega_in * fc[0], 0.0], thermal: Thermal::Adiabatic }
            } else {
                PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic }
            }
        })
        .collect();

    let set = Settings {
        rho,
        mu: rho * nu,
        grad_p: GradScheme::LeastSquares,
        n_nonorth: 1,
        alpha_u: 0.7,
        ..Settings::default()
    };
    let mut s = FlowSolver::new(mesh, set, bcs, Init { u: [0.0; 3], p: 0.0, k: 0.0, omega: 1.0, t: 300.0 }).unwrap();
    let (it, conv) = s.solve_steady(4000, 1e-7, &mut |_, _| true);
    assert!(conv, "Taylor-Couette FVM did not converge after {it} iterations (res={:?})", s.last);

    let u_in = omega_in * r_in;
    // Sample azimuthal & radial velocity averaged across four cardinal rays
    for &r in &[0.45_f64, 0.60, 0.80] {
        let mut ut_sum = 0.0;
        let mut ur_max = 0.0_f64;
        for k in 0..4 {
            let th = k as f64 * 0.5 * PI;
            let pt = [r * th.cos(), r * th.sin(), 0.0];
            let ux = s.sample(0, pt);
            let uy = s.sample(1, pt);
            let ur = ux * th.cos() + uy * th.sin();
            let ut = -ux * th.sin() + uy * th.cos();
            ut_sum += ut;
            ur_max = ur_max.max(ur.abs());
        }
        let ut_sim = 0.25 * ut_sum;
        let ut_ref = u_theta_exact(r);
        measure(&format!("tc_utheta_r{}", (r * 100.0) as i64), ut_sim, ut_ref);
        // 2 % tolerance covers O(dtheta^2) chordal polygon approximation of 64-sector annulus.
        assert_rel_below(ut_sim, ut_ref, 0.02, &format!("Taylor-Couette U_theta(r={r})"));
        assert!(ur_max < 1e-2 * u_in, "spurious radial velocity at r={r}: {ur_max:.3e} vs U_in={u_in:.3e}");
    }

    // Radial centrifugal pressure rise P(0.90) - P(0.40) = ∫_{0.40}^{0.90} rho U_theta^2 / r dr
    let mean_p = |r: f64| -> f64 {
        (0..4)
            .map(|k| {
                let th = k as f64 * 0.5 * PI;
                s.sample(3, [r * th.cos(), r * th.sin(), 0.0])
            })
            .sum::<f64>()
            * 0.25
    };
    let dp_sim = mean_p(0.90) - mean_p(0.40);
    let dp_ref = dp_exact(0.40, 0.90);
    measure("tc_radial_dp_Pa", dp_sim, dp_ref);
    // Centrifugal pressure difference is O(1e-8 Pa); 5 % tolerance covers O(h^2) gradient discretization.
    assert_rel_below(dp_sim, dp_ref, 0.05, "Taylor-Couette radial pressure rise P(0.90) - P(0.40)");
    assert!(s.max_mass_imbalance() < 1e-8, "Taylor-Couette mass imbalance {:.2e}", s.max_mass_imbalance());
}

#[test]
fn concentric_cylinders_natural_convection_kuehn_goldstein_fvm() {
    let (r_i, r_o) = (0.0178_f64, 0.04625);
    let (t_i, t_o) = (347.0_f64, 327.0);
    let t_ref = 0.5 * (t_i + t_o); // 337 K
    let dt = t_i - t_o; // 20 K
    let (rho, mu, k_th, cp, beta, g_mag) = (1.046_f64, 2.02e-5, 0.0288, 1008.0, 1.0 / t_ref, 9.81);
    let gap = r_o - r_i;
    let nu = mu / rho;
    let alpha = k_th / (rho * cp);
    let pr = nu / alpha;
    let ra_l = g_mag * beta * dt * gap.powi(3) / (nu * alpha);

    // Pure conduction rate per unit length and Raithby & Hollands (1975) / Kuehn & Goldstein (1976) k_eq
    let q_cond = 2.0 * PI * k_th * dt / (r_o / r_i).ln();
    let (di, do_) = (2.0 * r_i, 2.0 * r_o);
    let f_cyl = (do_ / di).ln().powi(4) / (gap.powi(3) * (di.powf(-0.6) + do_.powf(-0.6)).powi(5));
    let k_eq_ref = 0.386 * (pr / (0.861 + pr)).powf(0.25) * (f_cyl * ra_l).powf(0.25);
    assert_abs_below(k_eq_ref, 2.580, 0.02, "analytic Raithby-Hollands k_eq");

    let mesh = build_annulus_mesh(r_i, r_o, 28, 64, 3.0, false);
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inner" => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Temperature(t_i) },
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Temperature(t_o) },
        })
        .collect();

    let set = Settings {
        rho,
        mu,
        cp,
        conductivity: k_th,
        energy: true,
        boussinesq: Some(Boussinesq { beta, t_ref, g: [0.0, -g_mag, 0.0] }),
        grad_p: GradScheme::LeastSquares,
        n_nonorth: 1,
        alpha_u: 0.55,
        alpha_t: 0.80,
        ..Settings::default()
    };

    let mut s = FlowSolver::new(mesh, set, bcs, Init { u: [0.0; 3], p: 0.0, k: 0.0, omega: 1.0, t: t_ref }).unwrap();
    // Seed logarithmic conduction temperature profile for smooth buoyancy startup
    let ln_rat = (r_o / r_i).ln();
    for c in 0..s.mesh.n_cells() {
        let r = s.mesh.cell_center[c][0].hypot(s.mesh.cell_center[c][1]).clamp(r_i, r_o);
        s.f.t[c] = t_i - dt * (r / r_i).ln() / ln_rat;
    }

    let (it, conv) = s.solve_steady(6000, 1e-5, &mut |_, _| true);
    assert!(conv, "Concentric cylinders natural convection did not converge after {it} iterations (res={:?})", s.last);

    let p_in = s.mesh.patch("inner").expect("inner patch");
    let p_out = s.mesh.patch("outer").expect("outer patch");
    let q_in: f64 = s.mesh.patches[p_in].faces().map(|f| s.wall_heat_flux(f) * s.mesh.mag_sf[f]).sum();
    let q_out: f64 = s.mesh.patches[p_out].faces().map(|f| -s.wall_heat_flux(f) * s.mesh.mag_sf[f]).sum();
    let q_mean = 0.5 * (q_in + q_out);
    let k_eq_sim = q_mean / q_cond;
    let bal_err = (q_in - q_out).abs() / q_mean;

    // Rising thermal plume: top mid-gap (0, +r_mid) must be hotter than bottom mid-gap (0, -r_mid)
    let r_mid = 0.5 * (r_i + r_o);
    let t_top = s.sample(6, [0.0, r_mid, 0.0]);
    let t_bot = s.sample(6, [0.0, -r_mid, 0.0]);
    let vy_side = 0.5 * (s.sample(1, [r_mid, 0.0, 0.0]) + s.sample(1, [-r_mid, 0.0, 0.0]));

    println!(
        "Concentric cylinders (Ra_L={ra_l:.2e}, {it} it): k_eq={k_eq_sim:.3} (Raithby-Hollands {k_eq_ref:.3}), \
         T_top={t_top:.2} K vs T_bot={t_bot:.2} K, bal={bal_err:.2e}, vy_side={vy_side:.4} m/s"
    );
    measure("concentric_cyl_keq", k_eq_sim, k_eq_ref);
    measure("concentric_cyl_plume_dT_K", t_top - t_bot, 0.0);

    assert!(t_top > t_bot + 3.0, "buoyant plume must heat top gap above bottom: T_top={t_top:.2} K, T_bot={t_bot:.2} K");
    assert!(k_eq_sim > 1.5, "natural convection must enhance heat transfer above conduction: k_eq={k_eq_sim:.3}");
    // 15 % tolerance reflects ±10 % empirical correlation scatter of Raithby-Hollands / Kuehn-Goldstein
    // plus 28×64 polar discretization.
    assert_rel_below(k_eq_sim, k_eq_ref, 0.15, "concentric cylinders equivalent conductivity k_eq");
    assert!(bal_err < 0.015, "inner/outer wall heat balance mismatch: Q_in={q_in:.3}, Q_out={q_out:.3} W/m");
    assert!(s.max_mass_imbalance() < 1e-8, "concentric cylinders mass imbalance {:.2e}", s.max_mass_imbalance());
}

/// 2D 3:1 sudden-expansion channel (`H_in = 0.05 m`, `H_out = 0.15 m`, `L = 0.60 m`) in `cfd_domain`
/// (D2Q9 Carreau–Yasuda rheology) for power-law index `n_pow ∈ {0.5, 1.0, 1.5}`.
fn expansion_channel_model(n_pow: f64) -> Project {
    let (h_in, h_out, lx) = (0.05_f64, 0.15, 0.60);
    let l_up = 0.20; // upstream narrow section x in [-0.30, -0.10]
    let step_h = 0.5 * (h_out - h_in); // 0.05 m top & bottom step blocks
    let mut bld = B::new(&format!("Non-Newtonian 3:1 expansion n={n_pow}"), "");

    let mut params: Vec<(&str, Value)> = vec![
        ("dim", ch("2D (D2Q9, x–y plane)")),
        ("cells", i(180)), // dx = 3.333 mm -> 15 cells across H_in, 45 across H_out
        ("fluid", ch("Custom")),
        ("rho", n(1.0)),
        ("nu", n(0.015)),
        ("gravity", b(false)),
        ("u_inf", f(FnSpec::Const { v: 0.15 })),
        ("dir", v3(1.0, 0.0, 0.0)),
        ("init_flow", b(false)),
        ("bc_x", ch("Far field (free stream)")),
        ("bc_y", ch("No-slip walls")),
        ("u_ref", n(0.30)),
        ("u_lat", n(0.04)),
        ("frame_px", i(32)),
    ];
    if (n_pow - 1.0).abs() > 1e-6 {
        let (nu0, nu_inf) = if n_pow < 1.0 { (0.035, 0.002) } else { (0.005, 0.0005) };
        params.extend([
            ("rheology", ch("Carreau-Yasuda")),
            ("nu_zero", n(nu0)),
            ("nu_inf", n(nu_inf)),
            ("cy_lambda", n(5.0)),
            ("cy_n", n(n_pow)),
            ("cy_a", n(2.0)),
        ]);
    }
    let dom = bld.add("cfd_domain", "Channel", 0.0, 0.0, &params);
    bld.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [lx, h_out], 0.0));

    // Top and bottom contraction blocks forming the 3:1 expansion at x = -0.10 m
    let x_blk = -0.5 * lx + 0.5 * l_up;
    let y_blk = 0.5 * h_in + 0.5 * step_h;
    for (name, sy) in [("TopStep", 1.0_f64), ("BotStep", -1.0)] {
        let blk = bld.add("cfd_body", name, -120.0, (sy * 80.0) as f32, &[("source", ch("Geometry asset"))]);
        bld.set_geom(blk, rect_asset(name, [x_blk, sy * y_blk], [l_up, step_h], 0.0));
        bld.con(blk, "domain", dom, "objects");
    }

    // Downstream probes at x = +0.20 m (6 H_in = 2 H_out downstream of expansion) across H_eff ≈ 43*dx
    let h_eff = 43.0 * (lx / 180.0);
    let p_cl = bld.add("cfd_probe", "Center", 150.0, 0.0, &[("pos", v3(0.20, 0.0, 0.0))]);
    let p_half = bld.add("cfd_probe", "Half", 150.0, 80.0, &[("pos", v3(0.20, 0.25 * h_eff, 0.0))]);
    bld.con(p_cl, "domain", dom, "objects");
    bld.con(p_half, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 4.0;
    p.study.dt = 0.1;
    p.study.out_dt = 0.1;
    p
}

#[test]
fn non_newtonian_3to1_expansion_tanner_profile_lbm() {
    if !require_lbm() {
        return;
    }
    // Exact Tanner (1992) fully developed power-law velocity ratio at |2y/H| = 0.5:
    // u(y)/u_max = 1 - 0.5^((n + 1)/n)
    let tanner_ratio = |n_pow: f64| 1.0 - 0.5_f64.powf((n_pow + 1.0) / n_pow);
    let mut ratios = [0.0_f64; 3];
    for (idx, &n_pow) in [0.5_f64, 1.0, 1.5].iter().enumerate() {
        let r = run(&expansion_channel_model(n_pow), 0);
        let u_cl = last(&r, "Center", "velocity x");
        let u_half = last(&r, "Half", "velocity x");
        assert!(u_cl > 0.01, "n={n_pow}: downstream centerline speed {u_cl:.4} m/s unexpectedly small");
        let ratio = u_half / u_cl;
        let ref_ratio = tanner_ratio(n_pow);
        ratios[idx] = ratio;
        measure(&format!("expansion_ratio_n{}", (n_pow * 10.0) as i64), ratio, ref_ratio);
        // 10 % tolerance allows finite Carreau-Yasuda transition plateau (nu0, nu_inf) vs pure
        // power-law and finite downstream development length (2 H_out).
        assert_abs_below(
            ratio,
            ref_ratio,
            0.10,
            &format!("3:1 expansion u(H/4)/u_max at n={n_pow} vs Tanner {ref_ratio:.3}"),
        );
    }
    // Physical ordering: shear-thinning (n=0.5) is blunter than Newtonian (n=1.0), which is blunter
    // than shear-thickening (n=1.5).
    assert!(
        ratios[0] > ratios[1] + 0.02 && ratios[1] > ratios[2] + 0.02,
        "expected monotonic blunting with decreasing n: n=0.5 ({:.3}) > n=1.0 ({:.3}) > n=1.5 ({:.3})",
        ratios[0],
        ratios[1],
        ratios[2]
    );
}
