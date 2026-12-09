//! Finite-volume solver (`omp::pde::fvm`): turbulent zero-pressure-gradient flat plate, skin friction of
//! k-ω SST and GEKO against the Schlichting correlation C_f = (2 log₁₀ Re_x − 0.65)^−2.3.
//!
//! U = 1 m/s, ν = 10⁻⁶ m²/s, plate length 5 m (Re_L = 5 × 10⁶), inlet 0.25 m upstream of the leading edge
//! with Tu = 1 % and ν_t/ν = 10, slip top boundary at 0.4 m (≈ 4.5 δ at the trailing edge), first cell
//! 4 × 10⁻⁵ m (centre y⁺ ≈ 0.9), automatic wall treatment, `cases::flat_plate` mesh of 132 × 60 cells.
//! Prototype (parabolic boundary-layer marching with the same closures, 140 wall-normal nodes): SST
//! C_f/C_f,Schlichting − 1 = −0.093 at Re_x = 10⁶ and −0.079 at 3 × 10⁶; GEKO −0.111 and −0.100 (the
//! SST under-prediction of ≈ 6–9 % at these Re_x is also reported on the NASA Turbulence Modeling Resource
//! 2D zero-pressure-gradient plate). Asserted: −15 % < C_f/C_f,Schlichting − 1 < +5 % for both models at
//! Re_x = 10⁶ and 3 × 10⁶, and GEKO within 5 % of SST.

use omp::pde::fvm::cases;
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal, Turbulence, WallTreatment};

fn plate(model: Turbulence) -> Vec<(f64, f64)> {
    let (u0, nu) = (1.0, 1e-6);
    let mesh = cases::flat_plate(0.25, 5.0, 0.4, 12, 120, 60, 4e-5, 2e-3, 1.0).unwrap();
    let k = 1.5 * (0.01 * u0) * (0.01 * u0);
    let w = k / (10.0 * nu);
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => PatchBc::Inlet { u: p.faces().map(|_| [u0, 0.0, 0.0]).collect(), k, omega: w, t: 0.0 },
            "outlet" => PatchBc::Outlet { p: 0.0 },
            "wall" => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
            _ => PatchBc::Symmetry,
        })
        .collect();
    let set = Settings { rho: 1.0, mu: nu, turbulence: model, wall: WallTreatment::Automatic, alpha_u: 0.9, ..Settings::default() };
    let mut s = FlowSolver::new(mesh, set, bcs, Init { u: [u0, 0.0, 0.0], p: 0.0, k, omega: w, t: 0.0 }).unwrap();
    let (it, conv) = s.solve_steady(4000, 1e-5, &mut |_, _| true);
    assert!(conv, "{model:?}: not converged after {it} iterations");
    let wp = s.mesh.patch("wall").unwrap();
    let mut cf: Vec<(f64, f64)> = s.mesh.patches[wp].faces().map(|f| (s.mesh.face_center[f][0] * u0 / nu, s.wall_shear(f)[0] / (0.5 * u0 * u0))).collect();
    cf.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    println!("{model:?}: {it} iterations");
    cf
}

fn at(cf: &[(f64, f64)], re: f64) -> f64 {
    let i = cf.iter().position(|p| p.0 >= re).unwrap();
    let (a, b) = (cf[i - 1], cf[i]);
    a.1 + (b.1 - a.1) * (re - a.0) / (b.0 - a.0)
}

#[test]
fn fvm_flat_plate_turbulent_cf() {
    let sst = plate(Turbulence::KOmegaSst);
    let geko = plate(Turbulence::Geko);
    for re in [1e6, 3e6] {
        let r = cases::cf_schlichting(re);
        let (a, b) = (at(&sst, re), at(&geko, re));
        println!("Re_x {re:.0e}: Cf SST {a:.5} ({:+.3}), GEKO {b:.5} ({:+.3}), Schlichting {r:.5}, White {:.5}", a / r - 1.0, b / r - 1.0, cases::cf_white(re));
        for (name, v) in [("SST", a), ("GEKO", b)] {
            assert!(v / r - 1.0 > -0.15 && v / r - 1.0 < 0.05, "{name} Cf {v} at Re_x {re} vs {r}");
        }
        assert!((b / a - 1.0).abs() < 0.05, "GEKO {b} vs SST {a}");
    }
}
