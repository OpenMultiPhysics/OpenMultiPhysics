//! Finite-volume solver (`omp::pde::fvm`): laminar forced convection between parallel plates at equal
//! constant wall temperature; fully developed Nusselt number Nu = h D_h / k = 7.5407 (Shah & London 1978,
//! *Laminar Flow Forced Convection in Ducts*, Table 104; cases::NU_PLATES_T).
//!
//! L = 2 m, H = 0.1 m (D_h = 0.2 m), parabolic inlet with U = 1 m/s, ν = 1e-3 m²/s (Re_Dh = 200),
//! Pr = μ c_p / k = 1 (Pe_Dh = 200: axial conduction changes Nu by < 0.1 %), inlet 300 K, walls 350 K.
//! Local Nu(x) = q_w D_h / (k (T_w − T_b)) with T_b the flux-weighted bulk temperature of the cell column
//! at x. Prototype: 7.5414 (ny = 10), 7.5412 (ny = 20) at x = 1.5–1.8 m. Asserted: 1 % at x = 1.55 m.

use crate::common::assert_abs_below;
use omp::pde::fvm::cases::{self, NU_PLATES_T};
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};

#[test]
fn fvm_heated_channel_nusselt() {
    let (l, h, ub, kth, nx, ny) = (2.0, 0.1, 1.0, 1.0, 100usize, 10usize);
    let mesh = cases::channel(l, h, nx, ny, 1.0, false, false, 1.0).unwrap();
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => PatchBc::Inlet {
                u: p.faces()
                    .map(|f| {
                        let y = mesh.face_center[f][1] / h;
                        [6.0 * ub * y * (1.0 - y), 0.0, 0.0]
                    })
                    .collect(),
                k: 0.0,
                omega: 1.0,
                t: 300.0,
            },
            "outlet" => PatchBc::Outlet { p: 0.0 },
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Temperature(350.0) },
        })
        .collect();
    let set = Settings {
        rho: 1.0,
        mu: 1e-3,
        cp: 1000.0,
        conductivity: kth,
        energy: true,
        alpha_u: 0.9,
        ..Settings::default()
    };
    let mut s =
        FlowSolver::new(mesh, set, bcs, Init { u: [ub, 0.0, 0.0], p: 0.0, k: 0.0, omega: 1.0, t: 300.0 }).unwrap();
    let (it, conv) = s.solve_steady(5000, 1e-8, &mut |_, _| true);
    assert!(conv, "not converged after {it} iterations");
    let dx = l / nx as f64;
    let x0 = ((1.55 / dx).floor() + 0.5) * dx;
    let (mut num, mut den) = (0.0, 0.0);
    for i in 0..s.mesh.n_cells() {
        if (s.mesh.cell_center[i][0] - x0).abs() < 0.5 * dx {
            num += s.f.u[0][i] * s.f.t[i] * s.mesh.cell_volume[i];
            den += s.f.u[0][i] * s.mesh.cell_volume[i];
        }
    }
    let tb = num / den;
    let w = s.mesh.patch("wall").unwrap();
    let qs: Vec<f64> = s.mesh.patches[w]
        .faces()
        .filter(|&f| (s.mesh.face_center[f][0] - x0).abs() < 0.5 * dx)
        .map(|f| s.wall_heat_flux(f))
        .collect();
    let q = qs.iter().sum::<f64>() / qs.len() as f64;
    let nu = q * 2.0 * h / (kth * (350.0 - tb));
    println!("{it} iterations: x {x0:.3} m, T_b {tb:.4} K, q_w {q:.4} W/m², Nu {nu:.4} (exact {NU_PLATES_T})");
    assert_abs_below(nu / cases::NU_PLATES_T, 1.0, 0.01, &format!("Nu {nu}"));
}
