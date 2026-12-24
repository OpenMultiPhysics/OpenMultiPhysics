//! Mode-I delamination of a double cantilever beam with bilinear cohesive elements under displacement
//! control, against LEFM corrected beam theory.
//!
//! Specimen of Alfano & Crisfield (2001, IJNME 50, 1701–1736): L = 100 mm, arms
//! h = 1.5 mm, width b = 20 mm, initial crack a0 = 30 mm, unidirectional carbon/epoxy E11 = 135.3 GPa,
//! E22 = 9 GPa, G12 = 5.2 GPa, ν12 = 0.24, G_Ic = 280 J/m². Plane stress Q8 arms (2 × 200 elements
//! each), 3 + 3 node interface elements with Simpson integration, K = 10¹⁵ Pa/m, σmax = 30 MPa. Alfano &
//! Crisfield use plane strain, σmax = 57 MPa and a much stiffer penalty; here the plane-stress arms differ by
//! 1/(1 − ν12ν21) ≈ 1.004, and the lowered strength lengthens the process zone without changing the LEFM limit
//! (Turon et al. 2007).
//!
//! Reference: corrected beam theory (Williams 1989), C = 8(a + χh)³/(E11 b h³) and
//! G = 12 P² (a + χh)²/(E11 b² h³) = G_Ic, χ = 1.83. The propagation branch P(δ) does not depend on χ.
//! Checks: initial compliance within 2 %, peak load within 5 %, propagation branch
//! (δ = 3–6 mm) within 4 %, crack length at δ = 6 mm within 3 mm of LEFM (process zone ≈ 3 mm), and
//! the energy balance: dissipated work W − U between G_Ic·b·(cracked length) and G_Ic·b·(cracked
//! length + 5 mm). A small viscous regularization (η = 0.2 % of a load step) carries the solution over
//! the local node-by-node instabilities without arc-length control; larger η over-predicts the load
//! (η = 2 %: branch +26 %).
//! (Observed: compliance −0.12 %, peak −1.7 %, branch max 2.9 %, crack 53.4 vs 54.9 mm.)

use crate::common::assert_abs_below;
use omp::pde::solid::czm::{
    BilinearLaw, CohesiveInterface, CzmOptions, dcb_chi, dcb_lefm_load, run_displacement_control,
};
use omp::pde::solid::mat::{PlaneKind, orthotropic3d, plane_from_3d};
use omp::pde::solid::mesh2d::{ElemKind, Mesh2d, uniform};
use omp::pde::solid::solid2d::Solid2d;

#[test]
fn solid_czm_dcb_beam_theory() {
    let (l, h, b, a0) = (0.1f64, 1.5e-3f64, 0.02f64, 0.03f64);
    let (e11, e22, g12) = (135.3e9f64, 9.0e9f64, 5.2e9f64);
    let g_ic = 280.0f64;
    let c3 = orthotropic3d([e11, e22, e22], 0.24, 0.24, 0.46, [e22 / (2.0 * 1.46), g12, g12]).unwrap();
    let d = plane_from_3d(&c3, PlaneKind::Stress).unwrap();
    let nx = 200usize;
    let lower = Mesh2d::tensor(&uniform(0.0, l, nx), &uniform(0.0, h, 2), ElemKind::Q8);
    let upper = Mesh2d::tensor(&uniform(0.0, l, nx), &uniform(h, 2.0 * h, 2), ElemKind::Q8);
    let nlow = lower.nodes.len();
    let mut mesh = lower;
    mesh.append(&upper);
    let find = |range: std::ops::Range<usize>, x: f64, y: f64| -> usize {
        range
            .clone()
            .find(|&i| (mesh.nodes[i][0] - x).abs() < 1e-12 && (mesh.nodes[i][1] - y).abs() < 1e-12)
            .expect("node")
    };
    let xs = uniform(0.0, l, nx);
    let mut pairs = Vec::new();
    for i in 0..nx {
        let (x0, x1) = (xs[i], xs[i + 1]);
        if x0 < a0 - 1e-12 {
            continue;
        }
        let xm = 0.5 * (x0 + x1);
        let bot = vec![find(0..nlow, x0, h), find(0..nlow, x1, h), find(0..nlow, xm, h)];
        let top = vec![
            find(nlow..mesh.nodes.len(), x0, h),
            find(nlow..mesh.nodes.len(), x1, h),
            find(nlow..mesh.nodes.len(), xm, h),
        ];
        pairs.push((bot, top));
    }
    let law = BilinearLaw { k: 1.0e15, sigma_max: 30.0e6, tau_max: 30.0e6, g_ic, g_iic: g_ic, eta_bk: 2.0 };
    let mut iface = CohesiveInterface::new(pairs, law, b);
    iface.viscosity = 1.0e-7; // viscous regularization η (m of opening), 0.2 % of a load step
    let fixed: Vec<usize> =
        mesh.nodes_where(|p| (p[0] - l).abs() < 1e-12).iter().flat_map(|&n| [2 * n, 2 * n + 1]).collect();
    let n_top = find(nlow..mesh.nodes.len(), 0.0, 2.0 * h);
    let n_bot = find(0..nlow, 0.0, 0.0);
    let solid = Solid2d::new(mesh, vec![d], b);
    let control = [(2 * n_top + 1, 0.5), (2 * n_bot + 1, -0.5)];
    let targets: Vec<f64> = (1..=120).map(|k| 0.05e-3 * k as f64).collect();
    let steps = run_displacement_control(&solid, &iface, &fixed, &control, &targets, CzmOptions::default()).unwrap();

    // energy balance: external work W = ∫ P dδ, stored energy U = ½ P δ (secant unloading of the
    // linear arms and damaged-elastic interface), dissipation D = W − U
    let mut work = 0.0f64;
    let (mut p_prev, mut d_prev) = (0.0f64, 0.0f64);
    for s in &steps {
        work += 0.5 * (s.force + p_prev) * (s.delta - d_prev);
        p_prev = s.force;
        d_prev = s.delta;
    }
    let last = steps.last().unwrap();
    let dissipated = work - 0.5 * last.force * last.delta;
    let g_cracked = g_ic * b * last.cracked;
    println!("energy: W = {work:.4} J, D = {dissipated:.4} J, G_Ic·b·cracked = {g_cracked:.4} J");
    assert!(dissipated >= g_cracked && dissipated <= g_cracked + g_ic * b * 5.0e-3, "energy balance");
    let chi = dcb_chi(e11, e22, g12);
    let lefm = |dl: f64| dcb_lefm_load(e11, b, h, a0, chi, g_ic, dl);
    let s0 = &steps[0];
    let c_fe = s0.delta / s0.force;
    let c_th = s0.delta / lefm(s0.delta);
    let p_peak_fe = steps.iter().map(|s| s.force).fold(0.0f64, f64::max);
    let ae0 = a0 + chi * h;
    let p_peak_th = b * (e11 * h.powi(3) * g_ic / 12.0).sqrt() / ae0;
    let mut branch = 0.0f64;
    for s in steps.iter().filter(|s| s.delta >= 3.0e-3) {
        branch = branch.max((s.force / lefm(s.delta) - 1.0).abs());
    }
    let a_lefm = (last.delta * e11 * h.powi(3) / (8.0 * (e11 * h.powi(3) * g_ic / 12.0).sqrt())).sqrt() - chi * h;
    let a_fe = a0 + last.cracked;
    let iters: usize = steps.iter().map(|s| s.iterations).sum();
    println!(
        "χ = {chi:.3}; compliance FE {c_fe:.4e} vs {c_th:.4e} ({:+.2} %); peak FE {p_peak_fe:.2} N vs {p_peak_th:.2} N ({:+.2} %); branch max err {:.2} %; a(6 mm) FE {:.2} mm vs LEFM {:.2} mm; {} steps, {iters} Newton iterations",
        100.0 * (c_fe / c_th - 1.0),
        100.0 * (p_peak_fe / p_peak_th - 1.0),
        100.0 * branch,
        a_fe * 1e3,
        a_lefm * 1e3,
        steps.len()
    );
    for s in steps.iter().step_by(10) {
        println!(
            "  δ = {:.2} mm  P = {:7.2} N  LEFM {:7.2} N  cracked {:.2} mm",
            s.delta * 1e3,
            s.force,
            lefm(s.delta),
            s.cracked * 1e3
        );
    }
    assert_abs_below(c_fe / c_th, 1.0, 0.02, "initial compliance");
    assert_abs_below(p_peak_fe / p_peak_th, 1.0, 0.05, "peak load");
    assert!(branch < 0.04, "propagation branch");
    assert_abs_below(a_fe, a_lefm, 3.0e-3, "crack length");
}
