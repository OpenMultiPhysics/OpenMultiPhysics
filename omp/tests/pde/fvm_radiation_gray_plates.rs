//! Finite-volume energy equation with coupled discrete-ordinates radiation and a different
//! emissivity on each wall (`FlowSolver::enable_radiation` with one emissivity per patch): a
//! transparent medium (κ = 0) between two infinite diffuse gray plates.
//!
//! Exact: the net radiative flux between the plates is q_r = σ (T₁⁴ − T₂⁴) / (1/ε₁ + 1/ε₂ − 1)
//! (Modest 2013, *Radiative Heat Transfer*, 3rd ed., ch. 6, exchange between diffuse gray surfaces;
//! Incropera & DeWitt, two-surface enclosure of large parallel planes), and with no absorption the medium sees no radiative source, so the
//! temperature is linear and the conductive flux is k (T₁ − T₂)/L. T₁ = 1000 K, T₂ = 500 K, ε₁ = 0.3,
//! ε₂ = 0.6, L = 1 m, k = 1 W/(m·K): q_r = 13 289.94 W/m², q_c = 500 W/m².
//!
//! Discretisation: with κ = 0 the step scheme carries the intensity unchanged along each direction,
//! and the wall emission is divided by the discrete hemispherical weight, so the discrete radiosity
//! exchange equals the exact one to the tolerance of the source iteration (the S₈ quadrature carries no
//! angular error for diffuse exchange between parallel plates); the two-point conduction flux is exact
//! for a linear profile. Asserted: radiative flux at both plates within 10⁻⁶ of the exact value (this
//! also checks that each wall uses its own emissivity: ε = 0.45 on both walls would give +16 %, 0.3 on
//! both −29 %, 0.6 on both +71 %), conductive flux within 10⁻⁵, zero radiative source in the medium.

use crate::common::assert_abs_below;
use omp::pde::fvm::mesh::{Mesh, V3, graded, structured_2d};
use omp::pde::fvm::radiation_do::{Quadrature, SIGMA_SB, Spectral};
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};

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
fn fvm_radiation_gray_plates() {
    let (l, t1, t2, eps1, eps2, k_th) = (1.0_f64, 1000.0_f64, 500.0_f64, 0.3_f64, 0.6_f64, 1.0_f64);
    let mesh = slab(20, l);
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "hot" => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Temperature(t1) },
            "cold" => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Temperature(t2) },
            _ => PatchBc::Symmetry,
        })
        .collect();
    // emissivity per patch; the symmetry patch value is not used
    let emissivity: Vec<f64> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "hot" => eps1,
            "cold" => eps2,
            _ => 1.0,
        })
        .collect();
    let set = Settings { rho: 1.0, mu: 1e-3, cp: 1000.0, conductivity: k_th, energy: true, ..Settings::default() };
    let init = Init { u: [0.0; 3], p: 0.0, k: 0.0, omega: 1.0, t: 0.5 * (t1 + t2) };
    let mut s = FlowSolver::new(mesh, set, bcs, init).unwrap();
    s.enable_radiation(Quadrature::LevelSymmetric(8), Spectral::Gray { kappa: 0.0 }, 0.0, emissivity, 1).unwrap();
    s.radiation.as_mut().unwrap().solver.tol = 1e-13;
    let (it, conv) = s.solve_energy_steady(5000, 1e-10);
    println!("{it} energy iterations, residual {:.2e}, converged {conv}", s.last.t);
    assert!(conv, "energy iterations did not converge: residual {} after {it}", s.last.t);

    let exact_r = SIGMA_SB * (t1.powi(4) - t2.powi(4)) / (1.0 / eps1 + 1.0 / eps2 - 1.0);
    let exact_c = k_th * (t1 - t2) / l;
    let m = &s.mesh;
    let side = |name: &str| -> (f64, f64) {
        let pi = m.patch(name).unwrap();
        let (mut cond, mut rad, mut area) = (0.0, 0.0, 0.0);
        for f in m.patches[pi].faces() {
            cond += s.wall_heat_flux(f) * m.mag_sf[f];
            rad += s.wall_radiative_flux(f) * m.mag_sf[f];
            area += m.mag_sf[f];
        }
        (cond / area, rad / area)
    };
    let (c_hot, r_hot) = side("hot");
    let (c_cold, r_cold) = side("cold");
    println!(
        "radiative {r_hot:.4} / {:.4} W/m² (exact {exact_r:.4}), conductive {c_hot:.6} / {:.6} W/m² (exact {exact_c})",
        -r_cold, -c_cold
    );
    assert_abs_below(
        r_hot / exact_r,
        1.0,
        1e-6,
        &format!("radiative flux from the hot plate {r_hot}, exact {exact_r}"),
    );
    assert_abs_below(
        -r_cold / exact_r,
        1.0,
        1e-6,
        &format!("radiative flux into the cold plate {}, exact {exact_r}", -r_cold),
    );
    assert!(
        (c_hot / exact_c - 1.0).abs() < 1e-5 && (-c_cold / exact_c - 1.0).abs() < 1e-5,
        "conductive flux {c_hot} / {}, exact {exact_c}",
        -c_cold
    );
    let r = s.radiation.as_ref().unwrap().last.as_ref().unwrap();
    assert!(r.converged, "radiation source iteration not converged");
    let smax = r.source.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    assert!(smax < 1e-9 * exact_r, "radiative source in a transparent medium: {smax} W/m³");
}
