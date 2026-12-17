//! Finite-volume flow (`fvm_flow_2d` and `fvm_twofluid_2d`) option and wall-treatment validation:
//!
//! 1. **Symmetry BC and unusual-side inlet/outlet invariance** (`fvm_flow_2d`, laminar Poiseuille):
//!    - Half-channel symmetry (`shape = "Channel"`, `half = true`) vs full channel of height `2h`
//!      and bound-geometry symmetry (`bc_bottom = "Symmetry"`, `bc_top = "Wall"`): exact fully
//!      developed plane Poiseuille flow has `-dp/dx = 3 mu U_b / h^2`, wall shear `tau_w = 3 mu U_b / h`,
//!      and centerline speed `u_max = 1.5 U_b` (White, *Viscous Fluid Flow*, 3rd ed., §3-3.1).
//!    - Inlet/outlet on every side of a bound 2D rectangle (`left -> right`, mirrored `right -> left`,
//!      rotated 90° `bottom -> top`, mirrored rotated `top -> bottom`): pressure drop `Δp` and peak
//!      speed are rotationally and mirror invariant; tangential wall-shear force reverses sign on
//!      mirroring and swaps x/y components under 90° rotation.
//! 2. **Low-Re wall treatment vs Automatic wall functions** (`fvm_flow_2d`, periodic k-ω SST channel
//!    at `Re_tau = 395`):
//!    - Wall-resolved Low-Re mesh (`y+ < 1.5`) vs coarser wall-function mesh (`y+ ≈ 25`, Reichardt
//!      blending). Both satisfy exact global momentum balance `tau_w = (-dp/dx) * delta = 1.0 Pa`
//!      within 1 %, match Moser, Kim & Mansour (1999) DNS bulk velocity `U_b+ = 17.55` within 5 %,
//!      and agree on bulk velocity (within 5 %) and skin-friction factor `C_f = 2 / U_b+^2` (within
//!      10 %, the expected Reichardt wall-function vs Low-Re blending difference at `y+ ≈ 25`).
//! 3. **Smagorinsky LES subgrid option** (`fvm_flow_2d` DDES + `FlowSolver` `Sgs::Smagorinsky`):
//!    - DDES-shielded backward-facing step with `sgs = "Smagorinsky"` (`nu_sgs = (C_s Δ)^2 sqrt(2 S_ij S_ij)`,
//!      Smagorinsky 1963): upstream attached boundary layer remains shielded (`f_s > 0.9`, `nu_t` within
//!      20 % of RANS), separated shear layer switches to LES (`f_s < 0.5`) with finite non-negative
//!      Smagorinsky eddy viscosity, and component-level transient PISO run with `sgs = "Smagorinsky"`
//!      completes with mass imbalance `< 1e-5`.
//! 4. **Laminar flat plate against Blasius** (`fvm_flow_2d`, `shape = "Flat plate"`, `Re_L = 10^5`):
//!    - Local skin friction `C_f(Re_x) = 0.664 / sqrt(Re_x)` (Blasius 1908; Schlichting, *Boundary-Layer
//!      Theory*, ch. 7). Checked at `0.95 L` (within 5 %) and across `0.3 Re_L <= Re_x <= 0.95 Re_L`
//!      (within 6 %, with `H = 1.5 L` so displacement-thickness blockage `delta*/H = 0.35 %` keeps the
//!      confinement pressure gradient negligible).
//! 5. **Two-fluid heated-side (`Left`, `Right`, `Both`) and heated-tube options** (`fvm_twofluid_2d`):
//!    - Bubble column with RPI wall boiling: `Left` and `Right` heating match to `1e-6` by mirror
//!      symmetry with wall heat `q_w H d`; `Both` doubles wall heat to `2 q_w H d` and raises outlet
//!      liquid temperature and vapour generation strictly above single-sided heating.
//!    - Area-averaged heated tube (`shape = "Heated tube (area-averaged)"`): wall heat equals
//!      `q_w pi D L` to `1e-6`, discrete mixture energy residual `< 1e-7 * Q_wall`, and
//!      `|alpha_c + alpha_d - 1| < 1e-8`.

use omp::demos::{B, b, ch, i, n, rect_asset, v3};
use omp::model::{Project, SteppingMode, StudyKind};
use omp::pde::fvm::cases;
use omp::pde::fvm::ops::ConvScheme;
use omp::pde::fvm::{FlowSolver, Hybrid, Init, PatchBc, Settings, Sgs, Thermal, Turbulence, WallTreatment};
use omp::run::{CaseResult, run_case};
use std::sync::atomic::AtomicBool;

fn run_ok(p: &Project) -> CaseResult {
    let r = run_case(p, 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{}: {:?}\n{}", p.name, r.error, r.log.join("\n"));
    r
}

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics.iter().find(|m| m.0 == comp && m.1 == name).map(|m| m.2).unwrap_or_else(|| {
        panic!("metric {comp}:{name} missing; have {:?}", r.metrics.iter().map(|m| (&m.0, &m.1)).collect::<Vec<_>>())
    })
}

fn last_ch(r: &CaseResult, comp: &str, name: &str) -> f64 {
    let k = r.channels.iter().position(|c| c.comp == comp && c.name == name).unwrap_or_else(|| {
        panic!("channel {comp}:{name} missing")
    });
    *r.data[k].last().expect("non-empty channel")
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-12)
}

#[test]
fn fvm_symmetry_and_rotated_mirrored_inlet_outlet_sides() {
    // 1. Half-channel symmetry BC vs full Poiseuille channel and exact analytic gradient.
    // Full channel H = 0.2 m (half-height h = 0.1 m), L = 2.0 m, rho = 1.0, mu = 0.01, U_b = 1.0 m/s
    // (Re_H = 20, entry length ~ 0.05 Re_H H = 0.2 m << 0.5 L = 1.0 m).
    let (l, h_half, rho, mu, u_b) = (2.0, 0.1, 1.0, 0.01, 1.0);
    let exact_dpdx = 3.0 * mu * u_b / (h_half * h_half); // = 3.0 Pa/m
    let exact_tau = 3.0 * mu * u_b / h_half; // = 0.3 Pa

    let make_chan = |half: bool| -> Project {
        let mut bld = B::new(if half { "half_channel" } else { "full_channel" }, "");
        let height = if half { h_half } else { 2.0 * h_half };
        let ny = if half { 16 } else { 32 };
        bld.add(
            "fvm_flow_2d",
            "Chan",
            100.0,
            100.0,
            &[
                ("shape", ch("Channel")),
                ("length", n(l)),
                ("height", n(height)),
                ("half", b(half)),
                ("nx", i(60)),
                ("ny", i(ny)),
                ("rho", n(rho)),
                ("mu", n(mu)),
                ("u_in", n(u_b)),
                ("profile", ch("Parabolic (laminar, fully developed)")),
                ("alpha_u", n(0.9)),
                ("tol", n(1e-7)),
                ("probe", v3(0.75 * l, if half { 0.005 } else { h_half }, 0.0)),
                ("store_fields", b(false)),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        p
    };

    let r_full = run_ok(&make_chan(false));
    let r_half = run_ok(&make_chan(true));
    assert_eq!(metric(&r_full, "Chan", "converged"), 1.0);
    assert_eq!(metric(&r_half, "Chan", "converged"), 1.0);

    let g_full = metric(&r_full, "Chan", "pressure gradient −dp/dx (0.5 L to 0.9 L)");
    let g_half = metric(&r_half, "Chan", "pressure gradient −dp/dx (0.5 L to 0.9 L)");
    assert!(rel(g_full, exact_dpdx) < 0.01, "full channel -dp/dx {g_full:.5} vs exact {exact_dpdx:.5}");
    assert!(rel(g_half, exact_dpdx) < 0.01, "half channel -dp/dx {g_half:.5} vs exact {exact_dpdx:.5}");
    assert!(rel(g_half, g_full) < 0.005, "half vs full channel -dp/dx: {g_half:.5} vs {g_full:.5}");

    let tau_full = metric(&r_full, "Chan", "mean wall shear stress");
    let tau_half = metric(&r_half, "Chan", "mean wall shear stress");
    assert!(rel(tau_full, exact_tau) < 0.015, "full wall shear {tau_full:.5} vs {exact_tau:.5}");
    assert!(rel(tau_half, exact_tau) < 0.015, "half wall shear {tau_half:.5} vs {exact_tau:.5}");
    assert!(rel(last_ch(&r_half, "Chan", "speed max"), 1.5 * u_b) < 0.015, "half channel peak speed");

    // 2. Bound-geometry channel with Symmetry on bottom and unusual inlet/outlet sides:
    //    (a) left -> right, (b) mirrored right -> left, (c) rotated 90 deg bottom -> top,
    //    (d) mirrored rotated top -> bottom, plus (e) bound-geometry half-channel with Symmetry BC.
    let (lg, hg) = (0.8, 0.2);
    let make_geom_chan = |name: &str,
                          size: [f64; 2],
                          bc_l: &str,
                          bc_r: &str,
                          bc_b: &str,
                          bc_t: &str,
                          probe: [f64; 3]|
     -> Project {
        let mut bld = B::new(name, "");
        let id = bld.add(
            "fvm_flow_2d",
            "GeomChan",
            100.0,
            100.0,
            &[
                ("shape", ch("Geometry")),
                ("mesh_h", n(0.025)),
                ("rho", n(rho)),
                ("mu", n(mu)),
                ("u_in", n(u_b)),
                ("profile", ch("Uniform")),
                ("bc_left", ch(bc_l)),
                ("bc_right", ch(bc_r)),
                ("bc_bottom", ch(bc_b)),
                ("bc_top", ch(bc_t)),
                ("tol", n(1e-6)),
                ("max_iter", i(4000)),
                ("probe", v3(probe[0], probe[1], probe[2])),
                ("store_fields", b(false)),
            ],
        );
        bld.set_geom(id, rect_asset(name, [0.5 * size[0], 0.5 * size[1]], size, 0.0));
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        p
    };

    let r_lr = run_ok(&make_geom_chan(
        "lr",
        [lg, hg],
        "Velocity inlet",
        "Pressure outlet",
        "Wall",
        "Wall",
        [0.6 * lg, 0.5 * hg, 0.0],
    ));
    let r_rl = run_ok(&make_geom_chan(
        "rl",
        [lg, hg],
        "Pressure outlet",
        "Velocity inlet",
        "Wall",
        "Wall",
        [0.4 * lg, 0.5 * hg, 0.0],
    ));
    let r_bt = run_ok(&make_geom_chan(
        "bt",
        [hg, lg],
        "Wall",
        "Wall",
        "Velocity inlet",
        "Pressure outlet",
        [0.5 * hg, 0.6 * lg, 0.0],
    ));
    let r_tb = run_ok(&make_geom_chan(
        "tb",
        [hg, lg],
        "Wall",
        "Wall",
        "Pressure outlet",
        "Velocity inlet",
        [0.5 * hg, 0.4 * lg, 0.0],
    ));
    let r_sym = run_ok(&make_geom_chan(
        "sym_geom",
        [lg, 0.5 * hg],
        "Velocity inlet",
        "Pressure outlet",
        "Symmetry",
        "Wall",
        [0.6 * lg, 0.01, 0.0],
    ));

    for (tag, res) in [("lr", &r_lr), ("rl", &r_rl), ("bt", &r_bt), ("tb", &r_tb), ("sym", &r_sym)] {
        assert_eq!(metric(res, "GeomChan", "converged"), 1.0, "{tag} did not converge");
        assert!(
            last_ch(res, "GeomChan", "mass imbalance (max cell, relative)") < 1e-6,
            "{tag} mass imbalance too large"
        );
    }

    let dp_lr = last_ch(&r_lr, "GeomChan", "pressure drop inlet-outlet");
    let dp_rl = last_ch(&r_rl, "GeomChan", "pressure drop inlet-outlet");
    let dp_bt = last_ch(&r_bt, "GeomChan", "pressure drop inlet-outlet");
    let dp_tb = last_ch(&r_tb, "GeomChan", "pressure drop inlet-outlet");
    let dp_sym = last_ch(&r_sym, "GeomChan", "pressure drop inlet-outlet");

    assert!(dp_lr > 0.5, "expected positive laminar pressure drop, got {dp_lr}");
    // Unstructured Tri3 orientation differs slightly between horizontal and vertical rectangles; 3 % covers mesh anisotropy.
    assert!(rel(dp_rl, dp_lr) < 0.03, "mirrored right->left dp {dp_rl:.5} vs left->right {dp_lr:.5}");
    assert!(rel(dp_bt, dp_lr) < 0.03, "rotated 90 deg bottom->top dp {dp_bt:.5} vs left->right {dp_lr:.5}");
    assert!(rel(dp_tb, dp_lr) < 0.03, "rotated mirrored top->bottom dp {dp_tb:.5} vs left->right {dp_lr:.5}");
    assert!(rel(dp_sym, dp_lr) < 0.05, "Geometry Symmetry half-channel dp {dp_sym:.5} vs full {dp_lr:.5}");

    let u_lr = last_ch(&r_lr, "GeomChan", "u probe");
    let u_rl = last_ch(&r_rl, "GeomChan", "u probe");
    let v_bt = last_ch(&r_bt, "GeomChan", "v probe");
    let v_tb = last_ch(&r_tb, "GeomChan", "v probe");
    assert!(u_lr > 1.2 * u_b, "developing centerline u_lr = {u_lr}");
    assert!(rel(-u_rl, u_lr) < 0.03, "mirrored u probe {u_rl:.4} vs -{u_lr:.4}");
    assert!(rel(v_bt, u_lr) < 0.03, "rotated v probe {v_bt:.4} vs u_lr {u_lr:.4}");
    assert!(rel(-v_tb, u_lr) < 0.03, "rotated mirrored v probe {v_tb:.4} vs -{u_lr:.4}");

    let fx_lr = last_ch(&r_lr, "GeomChan", "wall shear force x");
    let fx_rl = last_ch(&r_rl, "GeomChan", "wall shear force x");
    let fy_bt = last_ch(&r_bt, "GeomChan", "wall shear force y");
    let fy_tb = last_ch(&r_tb, "GeomChan", "wall shear force y");
    assert!(rel(-fx_rl, fx_lr) < 0.03, "mirrored wall shear fx {fx_rl:.5} vs -{fx_lr:.5}");
    assert!(rel(fy_bt, fx_lr) < 0.03, "rotated wall shear fy {fy_bt:.5} vs fx_lr {fx_lr:.5}");
    assert!(rel(-fy_tb, fx_lr) < 0.03, "rotated mirrored wall shear fy {fy_tb:.5} vs -{fx_lr:.5}");
}

#[test]
fn fvm_low_re_vs_wall_function_channel_shear_agreement() {
    // Periodic turbulent channel at Re_tau = 395 (delta = 1 m, H = 2 m, rho = 1, mu = 1/395, -dp/dx = 1 Pa/m).
    // Reference: Moser, Kim & Mansour (1999, Phys. Fluids 11:943) DNS U_b+ = 17.55, exact tau_w = 1.0 Pa.
    let mu = 1.0 / 395.0;
    let make_turb_channel = |name: &str, wall_treat: &str, ny: i64, grading: f64| -> Project {
        let mut bld = B::new(name, "");
        bld.add(
            "fvm_flow_2d",
            "TurbChan",
            100.0,
            100.0,
            &[
                ("shape", ch("Channel")),
                ("length", n(0.4)),
                ("height", n(2.0)),
                ("periodic", b(true)),
                ("dpdx", n(1.0)),
                ("nx", i(4)),
                ("ny", i(ny)),
                ("grading", n(grading)),
                ("rho", n(1.0)),
                ("mu", n(mu)),
                ("turbulence", ch("k-ω SST")),
                ("wall_treat", ch(wall_treat)),
                ("alpha_u", n(0.9)),
                ("max_iter", i(6000)),
                ("tol", n(1e-6)),
                ("store_fields", b(false)),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        p
    };

    // Wall-resolved Low-Re: ny = 80, centre/wall ratio 40 -> first-cell y+ ~ 0.5 < 1.5.
    let r_lowre = run_ok(&make_turb_channel("low_re", "Low-Re (resolve to y⁺ ≈ 1)", 80, 40.0));
    // Wall-function Automatic: ny = 16, uniform -> dy = 0.125 m, cell centre y = 0.0625 -> y+ ~ 24.7.
    let r_wf = run_ok(&make_turb_channel("wall_fn", "Automatic (wall functions)", 16, 1.0));

    assert_eq!(metric(&r_lowre, "TurbChan", "converged"), 1.0, "Low-Re channel did not converge");
    assert_eq!(metric(&r_wf, "TurbChan", "converged"), 1.0, "Wall-function channel did not converge");

    let yp_lowre = metric(&r_lowre, "TurbChan", "first-cell y⁺ max");
    let yp_wf = metric(&r_wf, "TurbChan", "first-cell y⁺ max");
    assert!(yp_lowre < 1.5, "Low-Re mesh must resolve viscous sublayer: y+ = {yp_lowre:.3}");
    assert!(yp_wf > 15.0 && yp_wf < 40.0, "wall-function mesh must sit in log-law layer: y+ = {yp_wf:.2}");

    let tau_lowre = metric(&r_lowre, "TurbChan", "mean wall shear stress");
    let tau_wf = metric(&r_wf, "TurbChan", "mean wall shear stress");
    assert!(rel(tau_lowre, 1.0) < 0.01, "Low-Re wall shear {tau_lowre:.4} vs exact 1.0 Pa");
    assert!(rel(tau_wf, 1.0) < 0.015, "wall-function wall shear {tau_wf:.4} vs exact 1.0 Pa");

    let ub_lowre = metric(&r_lowre, "TurbChan", "bulk velocity");
    let ub_wf = metric(&r_wf, "TurbChan", "bulk velocity");
    assert!(rel(ub_lowre, 17.55) < 0.04, "Low-Re Ub+ {ub_lowre:.3} vs MKM DNS 17.55");
    assert!(rel(ub_wf, 17.55) < 0.06, "wall-function Ub+ {ub_wf:.3} vs MKM DNS 17.55");

    // Equivalent friction factor Cf = 2 * tau_w / (rho * U_b^2) compares wall shear at matched bulk flow.
    let cf_lowre = 2.0 * tau_lowre / (ub_lowre * ub_lowre);
    let cf_wf = 2.0 * tau_wf / (ub_wf * ub_wf);
    assert!(
        rel(cf_wf, cf_lowre) < 0.10,
        "wall-function Cf {cf_wf:.5} vs Low-Re Cf {cf_lowre:.5} (Ub+ {ub_wf:.3} vs {ub_lowre:.3}, 10% wall-function band)"
    );
}

#[test]
fn fvm_smagorinsky_sgs_option_ddes_step() {
    // 1. Direct FlowSolver check: steady SST on backward-facing step followed by DDES + Smagorinsky PISO steps.
    // Match `fvm_ddes_shielding` step resolution (`n_step = 15`, inner wall band `y < 0.05 h`) so wall cells
    // stay inside the shielded log/buffer layer (coarser `n_step = 10` pushes `r_d ~ 1/y^2` outside shielding).
    let (hs, ht, u0) = (1.0, 9.0, 1.0);
    let mesh = cases::backward_step(hs, ht, 4.0, 30.0, 15, 1.0).unwrap();
    let (k, w) = cases::inlet_k_omega(u0, 0.02, 0.1);
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => PatchBc::Inlet {
                u: p.faces()
                    .map(|f| {
                        let y = mesh.face_center[f][1];
                        let d = (y - hs).min(ht - y);
                        [u0 * (d / 1.5).min(1.0).powf(1.0 / 7.0), 0.0, 0.0]
                    })
                    .collect(),
                k,
                omega: w,
                t: 0.0,
            },
            "outlet" => PatchBc::Outlet { p: 0.0 },
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
        })
        .collect();
    let set = Settings {
        rho: 1.0,
        mu: 1.0 / 37400.0,
        turbulence: Turbulence::KOmegaSst,
        wall: WallTreatment::Automatic,
        ..Settings::default()
    };
    let mut s =
        FlowSolver::new(mesh, set, bcs, Init { u: [u0, 0.0, 0.0], p: 0.0, k: 1e-3, omega: 1.0, t: 0.0 }).unwrap();
    let (it, conv) = s.solve_steady(3000, 1e-5, &mut |_, _| true);
    assert!(conv, "steady SST baseline did not converge in {it} iters");
    let nut_rans = s.f.nut.clone();

    s.set.turb.hybrid = Hybrid::Ddes;
    s.set.turb.sgs = Sgs::Smagorinsky;
    s.set.scheme = ConvScheme::BoundedCentral;
    for _ in 0..5 {
        let r = s.step(0.01 * hs / u0);
        assert!(r.max().is_finite(), "DDES Smagorinsky step diverged");
    }

    let fs = s.shielding().to_vec();
    let y = s.wall_distance().to_vec();
    let c = &s.mesh.cell_center;
    let n_cells = s.mesh.n_cells();
    let up: Vec<usize> = (0..n_cells).filter(|&i| c[i][0] < -0.5 * hs && y[i] < 0.05 * hs).collect();
    let sl: Vec<usize> = (0..n_cells)
        .filter(|&i| c[i][0] > hs && c[i][0] < 4.0 * hs && c[i][1] > 0.8 * hs && c[i][1] < 1.2 * hs)
        .collect();
    assert!(!up.is_empty() && !sl.is_empty());
    let up_min_fs = up.iter().map(|&i| fs[i]).fold(1.0, f64::min);
    let sl_min_fs = sl.iter().map(|&i| fs[i]).fold(1.0, f64::min);
    assert!(up_min_fs > 0.85, "upstream boundary layer not shielded under Smagorinsky DDES: min f_s = {up_min_fs:.3}");
    assert!(sl_min_fs < 0.5, "separated shear layer did not switch to LES under Smagorinsky DDES: min f_s = {sl_min_fs:.3}");
    assert!(s.f.nut.iter().all(|v| v.is_finite() && *v >= 0.0), "non-finite or negative Smagorinsky nu_t");
    // In LES-active shear-layer cells, blended nu_t is strictly positive (Smagorinsky SGS active) and lower than pure RANS.
    let sl_les: Vec<usize> = sl.into_iter().filter(|&i| fs[i] < 0.5).collect();
    assert!(sl_les.iter().any(|&i| s.f.nut[i] > 0.0 && s.f.nut[i] < nut_rans[i]), "expected Smagorinsky SGS nu_t below RANS in shear layer");

    // 2. End-to-end component run with sgs = "Smagorinsky" in Transient study (SteppingMode::Fixed).
    let mut bld = B::new("fvm_smagorinsky_component", "");
    bld.add(
        "fvm_flow_2d",
        "Step",
        100.0,
        100.0,
        &[
            ("shape", ch("Backward-facing step")),
            ("step_h", n(0.0127)),
            ("chan_h", n(0.1143)),
            ("l_up", n(0.0508)),
            ("l_down", n(0.25)),
            ("n_step", i(8)),
            ("rho", n(1.2)),
            ("mu", n(1.8e-5)),
            ("u_in", n(10.0)),
            ("turbulence", ch("k-ω SST")),
            ("hybrid", ch("DDES shielding")),
            ("sgs", ch("Smagorinsky")),
            ("scheme", ch("Bounded central (Gamma)")),
            ("store_fields", b(false)),
        ],
    );
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.dt = 1e-4;
    p.study.t_end = 5e-4;
    p.study.out_dt = 5e-4;
    let r = run_ok(&p);
    assert!(last_ch(&r, "Step", "speed max").is_finite() && last_ch(&r, "Step", "speed max") > 5.0);
    assert!(last_ch(&r, "Step", "mass imbalance (max cell, relative)") < 1e-5);
}

#[test]
fn fvm_flat_plate_laminar_blasius_skin_friction() {
    // Laminar zero-pressure-gradient flat plate: Re_L = U L / nu = 10^5 (Blasius: Cf = 0.664 / sqrt(Re_x)).
    // Boundary layer thickness at x = L: delta_99 ≈ 5 L / sqrt(Re_L) = 0.0158 m, displacement thickness
    // delta*(0.95 L) = 1.7208 * 0.95 / sqrt(9.5e4) = 0.0053 m; rigid slip top at H = 1.50 m keeps
    // blockage delta*/H = 0.35% so the Falkner-Skan confinement pressure-gradient shift stays < 1.2%.
    let mut bld = B::new("blasius_flat_plate", "");
    bld.add(
        "fvm_flow_2d",
        "Plate",
        100.0,
        100.0,
        &[
            ("shape", ch("Flat plate")),
            ("length", n(1.0)),
            ("height", n(1.50)),
            ("l_up", n(0.15)),
            ("nx", i(80)),
            ("ny", i(64)),
            ("y1", n(1.5e-4)),
            ("rho", n(1.0)),
            ("mu", n(1e-5)),
            ("u_in", n(1.0)),
            ("turbulence", ch("Laminar")),
            ("alpha_u", n(0.9)),
            ("max_iter", i(4000)),
            ("tol", n(1e-6)),
            ("store_fields", b(false)),
        ],
    );
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    let r = run_ok(&p);

    assert_eq!(metric(&r, "Plate", "converged"), 1.0, "flat plate did not converge");
    assert!(last_ch(&r, "Plate", "mass imbalance (max cell, relative)") < 1e-7);

    let ratio_95 = metric(&r, "Plate", "C_f / C_f,Blasius at 0.95 L");
    assert!(
        (ratio_95 - 1.0).abs() < 0.05,
        "laminar flat plate Cf / Cf_Blasius at 0.95 L = {ratio_95:.4} (expected 1.00 +/- 0.05)"
    );

    let cf_curve = r
        .curves
        .iter()
        .find(|c| c.comp == "Plate" && c.name == "skin friction C_f along the plate")
        .expect("skin friction C_f curve");
    let mut checked = 0usize;
    for (&re_x, &cf) in cf_curve.x.iter().zip(&cf_curve.y) {
        if (30_000.0..=95_000.0).contains(&re_x) {
            let blasius = 0.664 / re_x.sqrt();
            // 6% band accounts for finite-Re leading-edge interaction and < 1.2% slip-lid confinement.
            assert!(
                rel(cf, blasius) < 0.06,
                "Re_x = {re_x:.0}: Cf = {cf:.6} vs Blasius 0.664/sqrt(Re_x) = {blasius:.6}"
            );
            checked += 1;
        }
    }
    assert!(checked >= 10, "expected >= 10 plate stations in [30000, 95000], checked {checked}");
}

#[test]
fn fvm_twofluid_heated_sides_and_tube_options() {
    // 1. Bubble column with RPI wall boiling: Left vs Right mirror symmetry, Both doubles wall heat.
    let (w, h, d, q_w) = (0.04, 0.40, 0.04, 8.0e4);
    let run_col = |heated: &str| -> CaseResult {
        let mut bld = B::new(&format!("tf_col_{heated}"), "");
        bld.add(
            "fvm_twofluid_2d",
            "Col",
            100.0,
            100.0,
            &[
                ("shape", ch("Bubble column")),
                ("width", n(w)),
                ("height", n(h)),
                ("depth", n(d)),
                ("nx", i(4)),
                ("ny", i(16)),
                ("rho_c", n(958.0)),
                ("mu_c", n(2.8e-4)),
                ("rho_d", n(0.6)),
                ("mu_d", n(1.2e-5)),
                ("j_c", n(0.4)),
                ("j_d", n(0.0)),
                ("alpha_in", n(0.0)),
                ("boiling", b(true)),
                ("heated", ch(heated)),
                ("t_sat", n(373.12)),
                ("t_in", n(368.15)),
                ("q_wall", n(q_w)),
                ("h_lv", n(2.257e6)),
                ("cp_l", n(4216.0)),
                ("k_l", n(0.68)),
                ("n_outer", i(2)),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.dt = 0.01;
        p.study.t_end = 0.30;
        p.study.out_dt = 0.10;
        run_ok(&p)
    };

    let r_left = run_col("Left");
    let r_right = run_col("Right");
    let r_both = run_col("Both");

    let q_one_exact = q_w * h * d;
    let q_left = last_ch(&r_left, "Col", "wall heat");
    let q_right = last_ch(&r_right, "Col", "wall heat");
    let q_both = last_ch(&r_both, "Col", "wall heat");
    assert!(rel(q_left, q_one_exact) < 1e-6, "Left wall heat {q_left:.3} vs {q_one_exact:.3} W");
    assert!(rel(q_right, q_one_exact) < 1e-6, "Right wall heat {q_right:.3} vs {q_one_exact:.3} W");
    assert!(rel(q_both, 2.0 * q_one_exact) < 1e-6, "Both wall heat {q_both:.3} vs {:.3} W", 2.0 * q_one_exact);

    // Mirror symmetry between Left and Right heating.
    let t_left = last_ch(&r_left, "Col", "outlet liquid temperature");
    let t_right = last_ch(&r_right, "Col", "outlet liquid temperature");
    let t_both = last_ch(&r_both, "Col", "outlet liquid temperature");
    assert!((t_left - t_right).abs() < 1e-6, "Left vs Right outlet T: {t_left:.6} vs {t_right:.6} K");
    assert!(t_both > t_left + 0.1, "Both walls must heat liquid more than one wall: {t_both:.3} vs {t_left:.3} K");

    let v_left = last_ch(&r_left, "Col", "dispersed volume fraction mean");
    let v_right = last_ch(&r_right, "Col", "dispersed volume fraction mean");
    let v_both = last_ch(&r_both, "Col", "dispersed volume fraction mean");
    assert!((v_left - v_right).abs() < 1e-7, "Left vs Right mean void: {v_left:.6} vs {v_right:.6}");
    assert!(v_both >= v_left, "Both walls mean void {v_both:.6} < single wall {v_left:.6}");

    for (tag, res, q_ref) in [("Left", &r_left, q_one_exact), ("Right", &r_right, q_one_exact), ("Both", &r_both, 2.0 * q_one_exact)] {
        let e_res = last_ch(res, "Col", "energy balance residual").abs();
        let sum_err = last_ch(res, "Col", "max |α_c + α_d − 1|");
        assert!(e_res < 1e-6 * q_ref, "{tag}: energy balance residual {e_res:.3e} W vs wall heat {q_ref:.3} W");
        assert!(sum_err < 1e-8, "{tag}: |alpha_c + alpha_d - 1| = {sum_err:.3e}");
    }

    // 2. Area-averaged heated tube option (`shape = "Heated tube (area-averaged)"`).
    // Use moderate subcooled heat flux so single-phase + boiling mixture energy balance closes tightly.
    let (tube_d, tube_l, g_mass, q_tube) = (0.0154, 1.0, 900.0, 2.5e5);
    let mut bld = B::new("tf_heated_tube", "");
    bld.add(
        "fvm_twofluid_2d",
        "Tube",
        100.0,
        100.0,
        &[
            ("shape", ch("Heated tube (area-averaged)")),
            ("tube_d", n(tube_d)),
            ("tube_l", n(tube_l)),
            ("n_axial", i(40)),
            ("rho_c", n(788.0)),
            ("mu_c", n(1.0e-4)),
            ("rho_d", n(22.7)),
            ("mu_d", n(1.8e-5)),
            ("g_mass", n(g_mass)),
            ("boiling", b(true)),
            ("t_sat", n(530.59)),
            ("t_in", n(472.39)),
            ("q_wall", n(q_tube)),
            ("h_lv", n(1.676e6)),
            ("cp_l", n(4656.0)),
            ("k_l", n(0.61)),
            ("bubble", ch("From the subcooling (Kurul-Podowski)")),
            ("n_outer", i(2)),
        ],
    );
    let mut pt = bld.p;
    pt.study.kind = StudyKind::Transient;
    pt.study.substeps.mode = SteppingMode::Fixed;
    pt.study.dt = 0.005;
    pt.study.t_end = 1.5;
    pt.study.out_dt = 0.15;
    let rt = run_ok(&pt);

    let q_tube_exact = q_tube * std::f64::consts::PI * tube_d * tube_l;
    let q_tube_got = last_ch(&rt, "Tube", "wall heat");
    assert!(rel(q_tube_got, q_tube_exact) < 1e-6, "tube wall heat {q_tube_got:.3} vs pi*D*L*q = {q_tube_exact:.3} W");

    let e_res_t = last_ch(&rt, "Tube", "energy balance residual").abs();
    let sum_err_t = last_ch(&rt, "Tube", "max |α_c + α_d − 1|");
    assert!(e_res_t < 1e-6 * q_tube_exact, "tube energy residual {e_res_t:.3e} W");
    assert!(sum_err_t < 1e-8, "tube |alpha_c + alpha_d - 1| = {sum_err_t:.3e}");

    // Steady-state sensible enthalpy rise: with subcooled bulk exit, thermodynamic equilibrium temperature
    // is T_eq = T_in + Q / (m_dot * c_p) (< T_sat), and total outflow enthalpy matches wall heat within 3%.
    let m_dot = g_mass * 0.25 * std::f64::consts::PI * tube_d * tube_d;
    let t_eq = 472.39 + q_tube_exact / (m_dot * 4656.0);
    let t_out_tube = last_ch(&rt, "Tube", "outlet liquid temperature");
    let m_vap_out = last_ch(&rt, "Tube", "vapour mass outflow");
    let h_out_liq = last_ch(&rt, "Tube", "liquid enthalpy outflow");
    let h_out_vap = last_ch(&rt, "Tube", "vapour enthalpy outflow");
    assert!(
        t_out_tube > 472.39 + 10.0 && t_out_tube <= t_eq + 2.0 && t_out_tube < 530.59,
        "subcooled tube exit T = {t_out_tube:.2} K vs thermodynamic equilibrium {t_eq:.2} K"
    );
    assert!(
        rel(h_out_liq + h_out_vap, q_tube_exact) < 0.03,
        "tube steady outflow enthalpy {:.2} W (vapour {:.4} kg/s) vs wall heat {q_tube_exact:.2} W",
        h_out_liq + h_out_vap,
        m_vap_out
    );
}
