//! Finite-volume energy equation coupled to discrete-ordinates radiation (`FlowSolver::enable_radiation`):
//! combined conduction and radiation in a gray, absorbing-emitting, non-scattering slab between black
//! walls at T₁ = 1000 K and T₂ = 500 K (Viskanta & Grosh 1962, J. Heat Transfer 84:63).
//!
//! τ_L = κ L = 1 (κ = 1 /m, L = 1 m), conduction-radiation parameter N = k κ / (4 σ T₁³) = 0.1
//! (k = 22.68 W/(m·K)), no flow. Reference: the exact solution of the 1D problem in exponential
//! integrals (Modest 2013, *Radiative Heat Transfer*, 3rd ed., §14.3: q_r(τ) and G(τ) of a slab with
//! black walls), with the energy equation −k dT/dy + q_r = Ψ σT₁⁴ iterated to round-off on 200 / 400 /
//! 800 panels (independent script; Ψ converged to 10⁻⁶). The same code reproduces the
//! radiative-equilibrium flux Ψ(τ_L = 1) = 0.5532 of Heaslet & Warming (1965, Int. J. Heat Mass Transfer
//! 8:979) to 0.04 %. Exact: Ψ = 0.769381 (total flux / σT₁⁴), radiative part at the hot wall 0.536526,
//! θ(L/2) = T/T₁ = 0.803239.
//!
//! The 1D analogue of this discretisation (cell-centred conduction with half-cell wall gradients, step
//! scheme, the S₈ set of `radiation_do`, independent script) gives at 50 cells Ψ +0.43 %, radiative
//! part +0.74 %, θ(L/2) −0.05 %; Ψ converges at first order (differences 4.0, 2.1, 1.1·10⁻³ from 25 to
//! 200 cells) to the S₈ limit −0.12 % from exact. Asserted at 50 cells: Ψ within 2 %, the radiative part
//! within 3 %, θ(L/2) within 0.5 %, the heat entering at the hot wall equal to the heat leaving at the
//! cold wall within 0.5 % (energy balance of the coupling), and the radiative power balance of the
//! discrete-ordinates solve (Σ ∇·q V = Σ q_w A) to 10⁻⁶.

use crate::common::assert_abs_below;
use omp::pde::fvm::mesh::{Mesh, V3, graded, structured_2d};
use omp::pde::fvm::radiation_do::{Quadrature, SIGMA_SB, Spectral};
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};

const PSI: f64 = 0.769381;
const PSI_RAD_HOT: f64 = 0.536526;
const THETA_MID: f64 = 0.803239;

fn slab(n: usize, l: f64) -> Mesh {
    let xs = graded(n, l, 1.0);
    let e = 1e-9;
    structured_2d(&xs, &[0.0, 0.05], 1.0, &|_, _| true)
        .build(
            &|c: V3, _n: V3| {
                if c[0] < e {
                    "hot".into()
                } else if c[0] > l - e {
                    "cold".into()
                } else {
                    "sym".into()
                }
            },
            &[],
        )
        .unwrap()
}

#[test]
fn fvm_radiation_conduction_slab() {
    let (l, t1, t2, kappa, n_cr) = (1.0_f64, 1000.0_f64, 500.0_f64, 1.0_f64, 0.1_f64);
    let k_th = 4.0 * SIGMA_SB * t1.powi(3) * n_cr / kappa;
    let mesh = slab(50, l);
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "hot" => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Temperature(t1) },
            "cold" => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Temperature(t2) },
            _ => PatchBc::Symmetry,
        })
        .collect();
    let n_patches = mesh.patches.len();
    let set = Settings { rho: 1.0, mu: 1e-3, cp: 1000.0, conductivity: k_th, energy: true, ..Settings::default() };
    let init = Init { u: [0.0; 3], p: 0.0, k: 0.0, omega: 1.0, t: 0.5 * (t1 + t2) };
    let mut s = FlowSolver::new(mesh, set, bcs, init).unwrap();
    s.enable_radiation(Quadrature::LevelSymmetric(8), Spectral::Gray { kappa }, 0.0, vec![1.0; n_patches], 1).unwrap();
    s.radiation.as_mut().unwrap().solver.tol = 1e-12;
    let (it, conv) = s.solve_energy_steady(3000, 1e-8);
    println!("{it} energy iterations, residual {:.2e}, converged {conv}", s.last.t);
    assert!(conv, "energy iterations did not converge: residual {} after {it}", s.last.t);

    let m = &s.mesh;
    let side = |name: &str| -> (f64, f64, f64) {
        let pi = m.patch(name).unwrap();
        let (mut cond, mut rad, mut area) = (0.0, 0.0, 0.0);
        for f in m.patches[pi].faces() {
            cond += s.wall_heat_flux(f) * m.mag_sf[f];
            rad += s.wall_radiative_flux(f) * m.mag_sf[f];
            area += m.mag_sf[f];
        }
        (cond / area, rad / area, area)
    };
    let eb1 = SIGMA_SB * t1.powi(4);
    let (c_hot, r_hot, _) = side("hot");
    let (c_cold, r_cold, _) = side("cold");
    let q_hot = c_hot + r_hot;
    let q_cold = -(c_cold + r_cold);
    let psi = q_hot / eb1;
    let t_mid = s.sample(6, [0.5 * l, 0.025, 0.0]) / t1;
    println!(
        "Psi {psi:.5} (exact {PSI}), radiative part {:.5} (exact {PSI_RAD_HOT}), conductive {:.5}, theta(L/2) {t_mid:.5} (exact {THETA_MID}), q_cold / q_hot {:.6}",
        r_hot / eb1,
        c_hot / eb1,
        q_cold / q_hot
    );
    assert_abs_below(psi / PSI, 1.0, 0.02, &format!("total heat flux Psi = {psi}, exact {PSI}"));
    assert_abs_below(
        r_hot / eb1 / PSI_RAD_HOT,
        1.0,
        0.03,
        &format!("radiative flux at the hot wall {}, exact {PSI_RAD_HOT}", r_hot / eb1),
    );
    assert_abs_below(t_mid / THETA_MID, 1.0, 0.005, &format!("mid-plane temperature ratio {t_mid}, exact {THETA_MID}"));
    assert_abs_below(q_cold / q_hot, 1.0, 0.005, &format!("energy balance: {q_hot} W/m² in, {q_cold} W/m² out"));
    let r = s.radiation.as_ref().unwrap().last.as_ref().unwrap();
    assert!(r.converged, "radiation source iteration not converged");
    let bal = (r.power_medium - r.power_boundary).abs() / r.power_boundary.abs().max(1e-300);
    assert!(bal < 1e-6, "radiative power balance {} W vs {} W", r.power_medium, r.power_boundary);
}
