//! Discrete adjoint of the steady incompressible finite-volume equations (`omp::pde::fvm::adjoint`)
//! against central finite differences of a shape parameter.
//!
//! Laminar channel [0, 3] × [0, 1] m, 30 × 10 quadrilaterals, parabolic inlet (mean 1 m/s),
//! ν = 0.02 m²/s (Re = 50 on the height), linear-upwind convection. Design parameter a: a sin² bump
//! of the bottom wall over 1 m < x < 2 m (height a), carried into the volume by the Wendland C² RBF
//! morph (support 1.5 m). Objective: pressure drop inlet → outlet.
//!
//! Python prototype of the same discretisation (complex-step Jacobian, dense solves): J = 0.69912 Pa,
//! dJ/da = 0.403404 Pa/m from the adjoint; central differences 0.403394 (h = 10⁻³, relative 2.5·10⁻⁵)
//! and 0.4034041 (h = 10⁻⁴, relative 3.6·10⁻⁷). The Newton primal converges to max |R| ≈ 10⁻¹⁴, so the
//! central difference with h = 10⁻⁴ has a truncation error O(h²) ~ 10⁻⁸ and a round-off ~10⁻¹⁰:
//! asserted agreement 10⁻⁴ relative. Also checked: the coloured Jacobian against a directional dual
//! derivative, Σ dJ/dx · ẋ against the one-pass directional derivative, and the chain rule through
//! the RBF morph (`morph_gradient`).

use omp::pde::fvm::adjoint::{AdjBc, AdjointProblem, Convection, Objective};
use omp::pde::fvm::mesh::{V3, structured_2d};
use omp::pde::fvm::morph::{boundary_nodes, morph_gradient, morph_points};

#[test]
fn fvm_adjoint_fd_check() {
    let (l, h) = (3.0, 1.0);
    let xs: Vec<f64> = (0..=30).map(|i| l * i as f64 / 30.0).collect();
    let ys: Vec<f64> = (0..=10).map(|j| h * j as f64 / 10.0).collect();
    let e = 1e-9;
    let mesh = structured_2d(&xs, &ys, 1.0, &|_, _| true)
        .build(
            &|c: V3, _n: V3| {
                if c[0] < e {
                    "inlet".into()
                } else if c[0] > l - e {
                    "outlet".into()
                } else if c[1] < e {
                    "bottom".into()
                } else {
                    "top".into()
                }
            },
            &[],
        )
        .unwrap();
    let pin = mesh.patch("inlet").unwrap();
    let pout = mesh.patch("outlet").unwrap();
    let bc: Vec<AdjBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => AdjBc::Inlet {
                u: p.faces()
                    .map(|f| {
                        let y = mesh.face_center[f][1];
                        [6.0 * y * (h - y) / (h * h), 0.0, 0.0]
                    })
                    .collect(),
            },
            "outlet" => AdjBc::Outlet { p: 0.0 },
            _ => AdjBc::Wall { u: [0.0; 3] },
        })
        .collect();
    // bump displacement of the bottom-wall nodes and its morph into the volume
    let bn = boundary_nodes(&mesh);
    let disp: Vec<V3> = bn
        .iter()
        .map(|&i| {
            let x = mesh.points[i];
            if x[1].abs() < e && (1.0..=2.0).contains(&x[0]) {
                [0.0, (std::f64::consts::PI * (x[0] - 1.0)).sin().powi(2), 0.0]
            } else {
                [0.0; 3]
            }
        })
        .collect();
    let radius = 1.5;
    let (moved, _) = morph_points(&mesh, &bn, &disp, radius, None, 0).unwrap();
    let xdot: Vec<V3> = moved.iter().zip(&mesh.points).map(|(a, b)| [a[0] - b[0], a[1] - b[1], 0.0]).collect();

    let mut pr = AdjointProblem::new(
        mesh.clone(),
        1.0,
        0.02,
        None,
        1.0,
        Convection::LinearUpwind,
        bc,
        Objective::PressureDrop { inlet: pin, outlet: pout },
    )
    .unwrap();
    pr.init_uniform([1.0, 0.0, 0.0]);
    let (it, res) = pr.solve(30, 1e-12, true).unwrap();
    let j0 = pr.objective_value();
    println!("Newton {it} iterations, max |R| = {res:.2e}, J = {j0:.10}, colours {:?}", pr.colors());
    assert!(res < 1e-11, "primal not converged: {res}");
    // Independent analytic continuum Poiseuille pressure drop: Δp = 12·μ·U·L/H² = 0.72 Pa (within 4 % on 10 cells across H)
    let dp_poiseuille = 12.0 * 0.02 * 1.0 * l / (h * h);
    assert!(
        (j0 - dp_poiseuille).abs() / dp_poiseuille < 0.04,
        "J = {j0} Pa vs continuum Poiseuille {dp_poiseuille} Pa"
    );
    // Regression guard (origin: independent dense-Jacobian Python prototype of the 30×10 linear-upwind discretization)
    assert!((j0 - 0.6991194301483539).abs() < 1e-6 * j0, "J = {j0} differs from regression-guard prototype 0.69911943");
    let jc = pr.jacobian_check();
    println!("Jacobian colouring check: {jc:.2e}");
    assert!(jc < 1e-10, "coloured Jacobian inconsistent: {jc}");

    let sens = pr.sensitivities().unwrap();
    let d_dir = pr.directional(&sens, &xdot);
    let d_sum: f64 = sens.dj_dx.iter().zip(&xdot).map(|(g, x)| g[0] * x[0] + g[1] * x[1]).sum();
    // chain rule through the morph: gradient w.r.t. the boundary displacements, dotted with δ
    let gb = morph_gradient(&mesh, radius, &sens.dj_dx).unwrap();
    let d_morph: f64 = gb.iter().zip(&disp).map(|((_, g), d)| g[0] * d[0] + g[1] * d[1]).sum();
    println!("adjoint dJ/da: directional {d_dir:.10}, nodal {d_sum:.10}, through morph {d_morph:.10}");
    assert!((d_dir - d_sum).abs() < 1e-9 * d_dir.abs(), "nodal sensitivities inconsistent");
    assert!((d_morph - d_sum).abs() < 1e-8 * d_dir.abs(), "morph chain rule inconsistent");

    // central finite differences (primal re-solved by Newton on the morphed meshes)
    let state0 = pr.state.clone();
    let hh = 1e-4;
    let shifted = |s: f64| -> Vec<V3> {
        mesh.points.iter().zip(&xdot).map(|(p, d)| [p[0] + s * d[0], p[1] + s * d[1], 0.0]).collect()
    };
    let jp = pr.objective_at(&shifted(hh), 20, 1e-13).unwrap();
    pr.state = state0.clone();
    let jm = pr.objective_at(&shifted(-hh), 20, 1e-13).unwrap();
    let fd = (jp - jm) / (2.0 * hh);
    let rel = (d_dir - fd).abs() / fd.abs();
    println!("central FD dJ/da = {fd:.10} (h = {hh}), relative difference {rel:.2e}");
    // Regression guard (origin: independent dense-Jacobian Python prototype of the 30×10 linear-upwind discretization;
    // primary validation is the central finite-difference check immediately below)
    assert!((d_dir - 0.40340394629).abs() < 1e-5, "adjoint gradient {d_dir} differs from regression-guard prototype");
    assert!(rel < 1e-4, "adjoint vs FD: {rel}");
    // surface sensitivity of the bottom wall exists and is finite
    let sb = pr.surface_sensitivity(&sens, mesh.patch("bottom").unwrap());
    assert!(sb.iter().all(|(_, v)| v.is_finite()) && !sb.is_empty());
}
