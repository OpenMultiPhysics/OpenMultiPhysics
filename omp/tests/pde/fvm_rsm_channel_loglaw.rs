//! Finite-volume solver (`omp::pde::fvm`): SSG/LRR-ω Reynolds-stress model (simple-diffusion variant of
//! the NASA Turbulence Modeling Resource, C2_LRR = 0.52) in the fully developed channel at Re_τ = 395,
//! wall-resolved (first-cell y⁺ = 0.5, low-Re wall treatment: R_ij = 0 at the wall).
//!
//! δ = 1, u_τ = 1, ν = 1/395, driving force 1 m/s², so τ_w/ρ = 1 exactly. References: U_b⁺ = 17.55 (DNS,
//! Moser, Kim & Mansour 1999), log law u⁺ = ln(y⁺)/0.41 + 5.2, and the log-layer anisotropy of the DNS at
//! y⁺ ≈ 100 (u'u'/k ≈ 1.0, v'v'/k ≈ 0.4, w'w'/k ≈ 0.6, −u'v'/k ≈ 0.3). Prototype (1D cell-centred channel,
//! same closure and implicit treatment, 60 cells): U_b⁺ 17.80, u⁺(50) 14.97, u⁺(100) 17.12, and at
//! y⁺ = 100 u'u'/k 0.913, v'v'/k 0.432, w'w'/k 0.655, −u'v'/k 0.307. Asserted: τ_w within 1 %, U_b⁺ within
//! 4 %, u⁺ within 6 % of the log law, anisotropy within the bands below (the eddy-viscosity models give
//! isotropic normal stresses 2k/3 instead).

use crate::common::assert_abs_below;
use omp::pde::fvm::mesh::{V3, graded, graded_two_sided, growth_for_first_cell, structured_2d};
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal, Turbulence, WallTreatment};

#[test]
fn fvm_rsm_channel_loglaw() {
    let (re_tau, ny, y1p, l) = (395.0, 80usize, 0.5, 0.4);
    let nu = 1.0 / re_tau;
    let half = ny / 2;
    let q = growth_for_first_cell(half, 1.0, y1p * nu);
    let ys = graded_two_sided(ny, 2.0, q.powi(half as i32 - 1));
    let mesh = structured_2d(&graded(4, l, 1.0), &ys, 1.0, &|_, _| true)
        .build(
            &|c: V3, _n: V3| {
                if c[0] < 1e-9 {
                    "left".into()
                } else if c[0] > l - 1e-9 {
                    "right".into()
                } else {
                    "wall".into()
                }
            },
            &[("left".into(), "right".into(), [l, 0.0, 0.0])],
        )
        .unwrap();
    let bcs = vec![PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic }];
    let set = Settings {
        rho: 1.0,
        mu: nu,
        body_force: [1.0, 0.0, 0.0],
        turbulence: Turbulence::ReynoldsStress,
        wall: WallTreatment::LowRe,
        alpha_u: 0.9,
        ..Settings::default()
    };
    let mut s =
        FlowSolver::new(mesh, set, bcs, Init { u: [15.0, 0.0, 0.0], p: 0.0, k: 1.0, omega: 10.0, t: 0.0 }).unwrap();
    let (it, conv) = s.solve_steady(10000, 1e-5, &mut |_, _| true);
    assert!(conv, "not converged after {it} iterations");
    let ub: f64 = (0..s.mesh.n_cells()).map(|i| s.f.u[0][i] * s.mesh.cell_volume[i]).sum::<f64>() / s.mesh.volume();
    let w = s.mesh.patch("wall").unwrap();
    let faces: Vec<usize> = s.mesh.patches[w].faces().collect();
    let tau = faces.iter().map(|&f| s.wall_shear(f)[0].abs()).sum::<f64>() / faces.len() as f64;
    println!("{it} iterations: tau_w {tau:.4}, Ub+ {ub:.3} (DNS 17.55)");
    assert_abs_below(tau, 1.0, 0.01, "wall shear");
    assert_abs_below(ub / 17.55, 1.0, 0.04, &format!("bulk velocity {ub}"));
    for yp in [50.0, 100.0] {
        let u = s.sample(0, [0.2, yp * nu, 0.0]);
        let log = yp.ln() / 0.41 + 5.2;
        println!("y+ {yp}: u+ {u:.3}, log law {log:.3}");
        assert_abs_below(u / log, 1.0, 0.06, &format!("u+ at y+ {yp}: {u} vs {log}"));
    }
    // log-layer anisotropy at y+ = 100 (field indices 8.. = xx, yy, zz, xy)
    let x = [0.2, 100.0 * nu, 0.0];
    let k = s.sample(4, x);
    let (uu, vv, ww, uv) = (s.sample(8, x) / k, s.sample(9, x) / k, s.sample(10, x) / k, -s.sample(11, x) / k);
    println!("y+ 100: u'u'/k {uu:.3}, v'v'/k {vv:.3}, w'w'/k {ww:.3}, -u'v'/k {uv:.3}");
    assert_abs_below(uu + vv + ww, 2.0, 0.02, "trace of R/k");
    assert!(uu > 0.8 && uu < 1.2, "u'u'/k {uu}");
    assert!(vv > 0.3 && vv < 0.55, "v'v'/k {vv}");
    assert!(ww > 0.5 && ww < 0.8, "w'w'/k {ww}");
    assert!(uv > 0.25 && uv < 0.36, "-u'v'/k {uv}");
}
