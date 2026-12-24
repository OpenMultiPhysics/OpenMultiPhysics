//! Snap-back of a long bar with a cohesive crack, followed by the dissipation-based arc-length method.
//!
//! A bar of length L = 1 m, width W = 0.1 m, thickness t = 0.01 m (E = 1 GPa, ν = 0, plane stress,
//! 2 × 8 bilinear elements) has a cohesive interface across its whole section at mid-length (bilinear
//! law, K = 10¹² Pa/m, σmax = 1 MPa, G_c = 100 J/m²: δ0 = 1 µm, δf = 2G_c/σmax = 0.2 mm). One end is
//! held, the other is pulled by the force P (the stress σ = P/(W t) is uniform). Exact equilibrium path:
//!   pre-peak  δ = σ (L/E + 1/K),
//!   softening δ = σ L/E + δf − σ (δf − δ0)/σmax.
//! Since L/E = 1e−9 m/Pa > (δf − δ0)/σmax = 1.99e−10 m/Pa, δ decreases from 1.001 mm at the peak
//! (P = σmax W t = 1 kN) to δf = 0.2 mm at separation: a snap-back. Displacement control cannot follow
//! it (past the peak the only equilibrium is the separated bar: the stored elastic energy ½ P δ = 0.5 J
//! is lost in one step, five times the fracture energy G_c W t = 0.1 J). The arc-length solver traces the
//! whole branch; checks:
//! * peak load 1 kN, every dissipation-controlled point on the exact path (|δ − δ_exact| < 1e−6 δ_peak);
//! * δ decreases monotonically on the softening branch and falls below 0.3 δ_peak;
//! * the accumulated dissipation Σ ½(λ0Δδ − Δλδ0) equals the exact dissipated energy of the softening
//!   state reached (area under the traction–separation curve minus the recoverable ½ T w), and tends to
//!   G_c W t = 0.1 J (energy balance), within 1e−6.

use crate::common::assert_abs_below;
use omp::pde::solid::czm::{
    ArcLengthOptions, BilinearLaw, CohesiveInterface, CzmOptions, run_arc_length, run_displacement_control,
};
use omp::pde::solid::mat::{PlaneKind, iso_plane};
use omp::pde::solid::mesh2d::{ElemKind, Mesh2d, uniform};
use omp::pde::solid::solid2d::Solid2d;

#[test]
fn solid_czm_arc_length_snapback() {
    let (l, w, t, e) = (1.0f64, 0.1f64, 0.01f64, 1.0e9f64);
    let (k, smax, gc) = (1.0e12f64, 1.0e6f64, 100.0f64);
    let (d0, df) = (smax / k, 2.0 * gc / smax);
    let ny = 2usize;
    let left = Mesh2d::tensor(&uniform(0.0, 0.5 * l, 4), &uniform(0.0, w, ny), ElemKind::Q4);
    let right = Mesh2d::tensor(&uniform(0.5 * l, l, 4), &uniform(0.0, w, ny), ElemKind::Q4);
    let nleft = left.nodes.len();
    let mut mesh = left;
    mesh.append(&right);
    let find = |range: std::ops::Range<usize>, x: f64, y: f64| -> usize {
        range
            .clone()
            .find(|&i| (mesh.nodes[i][0] - x).abs() < 1e-12 && (mesh.nodes[i][1] - y).abs() < 1e-12)
            .expect("node")
    };
    let ys = uniform(0.0, w, ny);
    let nall = mesh.nodes.len();
    // bottom face = left block, ordered along −y so that the right block lies on its left (normal +x)
    let pairs: Vec<(Vec<usize>, Vec<usize>)> = (0..ny)
        .map(|j| {
            let (y1, y0) = (ys[j + 1], ys[j]);
            (
                vec![find(0..nleft, 0.5 * l, y1), find(0..nleft, 0.5 * l, y0)],
                vec![find(nleft..nall, 0.5 * l, y1), find(nleft..nall, 0.5 * l, y0)],
            )
        })
        .collect();
    let law = BilinearLaw { k, sigma_max: smax, tau_max: smax, g_ic: gc, g_iic: gc, eta_bk: 2.0 };
    let iface = CohesiveInterface::new(pairs, law, t);
    let mut fixed: Vec<usize> = mesh.nodes_where(|q| q[0].abs() < 1e-12).iter().map(|&n| 2 * n).collect();
    fixed.push(2 * find(0..nleft, 0.0, 0.0) + 1);
    // consistent nodal weights of a uniform end traction: P = λ, δ = mean end displacement
    let end: Vec<usize> = (0..=ny).map(|j| find(nleft..nall, l, ys[j])).collect();
    let load: Vec<(usize, f64)> = end
        .iter()
        .enumerate()
        .map(|(j, &n)| (2 * n, if j == 0 || j == ny { 0.5 / ny as f64 } else { 1.0 / ny as f64 }))
        .collect();
    let solid = Solid2d::new(mesh, vec![iso_plane(e, 0.0, PlaneKind::Stress)], t);

    let area = w * t;
    let p_peak = smax * area;
    let delta_peak = smax * (l / e + 1.0 / k);
    let exact = |p: f64, soft: bool| -> f64 {
        let s = p / area;
        if soft { s * l / e + df - s * (df - d0) / smax } else { s * (l / e + 1.0 / k) }
    };
    // dissipated energy of a softening state with traction s (J): area under T(w) minus ½ T w
    let diss_exact = |s: f64| -> f64 {
        let wc = df - s * (df - d0) / smax;
        (0.5 * smax * d0 + 0.5 * (smax + s) * (wc - d0) - 0.5 * s * wc) * area
    };

    let opt = ArcLengthOptions {
        dlambda0: 50.0,
        dtau0: 1.0e-3,
        dtau_max: 4.0e-3,
        stop_load_ratio: 1.0e-3,
        ..Default::default()
    };
    let res = run_arc_length(&solid, &iface, &fixed, &load, opt).unwrap();
    let steps = &res.steps;
    let peak = steps.iter().map(|s| s.lambda).fold(0.0f64, f64::max);
    let soft: Vec<_> = steps.iter().filter(|s| s.dissipation_control).collect();
    let mut path_err = 0.0f64;
    for s in steps {
        let on_soft = s.dissipation_control && s.lambda < p_peak * (1.0 - 1e-9);
        path_err = path_err.max((s.delta - exact(s.lambda, on_soft)).abs() / delta_peak);
    }
    let last = steps.last().unwrap();
    let d_exact = diss_exact(last.lambda / area);
    let iters: usize = steps.iter().map(|s| s.iterations).sum();
    println!(
        "{} steps ({} dissipation-controlled), {iters} Newton iterations, stop: {}; peak {peak:.3} N (exact {p_peak:.3}); max path error {path_err:.2e} δ_peak; δ min {:.4e} m (δ_peak {delta_peak:.4e}); dissipated {:.6e} J (exact {d_exact:.6e}, G_c W t {:.6e})",
        steps.len(),
        soft.len(),
        res.stop_reason,
        soft.iter().map(|s| s.delta).fold(f64::MAX, f64::min),
        last.dissipated,
        gc * area
    );
    for s in steps.iter().step_by(4) {
        println!(
            "  P = {:8.3} N  δ = {:.5e} m  D = {:.4e} J  {}",
            s.lambda,
            s.delta,
            s.dissipated,
            if s.dissipation_control { "dissipation" } else { "force" }
        );
    }
    assert_abs_below(peak / p_peak, 1.0, 1e-6, "peak load");
    assert!(path_err < 1e-6, "equilibrium path");
    assert!(soft.len() >= 10, "softening branch resolved");
    assert!(soft.windows(2).all(|p| p[1].delta <= p[0].delta + 1e-12 * delta_peak), "snap-back: δ decreases");
    assert!(soft.iter().map(|s| s.delta).fold(f64::MAX, f64::min) < 0.3 * delta_peak);
    assert_abs_below(last.dissipated, d_exact, 1e-6 * gc * area, "dissipated energy");
    assert!((last.dissipated - gc * area).abs() < 2e-3 * gc * area, "energy balance G_c W t");

    // displacement control cannot follow the snap-back
    let control: Vec<(usize, f64)> = end.iter().map(|&n| (2 * n, 1.0)).collect();
    let targets: Vec<f64> = (1..=60).map(|i| 2.0e-5 * i as f64).collect();
    match run_displacement_control(
        &solid,
        &iface,
        &fixed,
        &control,
        &targets,
        CzmOptions { max_cuts: 6, ..Default::default() },
    ) {
        Err(e) => println!("displacement control: {e}"),
        Ok(st) => {
            let mid = st
                .iter()
                .filter(|s| s.force > 0.05 * p_peak && s.force < 0.95 * p_peak && s.delta > delta_peak)
                .count();
            let lastd = st.last().unwrap();
            println!(
                "displacement control: {} steps, final P = {:.3e} N at δ = {:.3e} m; softening points {mid}",
                st.len(),
                lastd.force,
                lastd.delta
            );
            assert_eq!(mid, 0, "displacement control has no softening states beyond the peak");
        }
    }
}
