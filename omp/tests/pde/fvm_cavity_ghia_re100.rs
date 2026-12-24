//! Finite-volume solver (`omp::pde::fvm`): lid-driven square cavity at Re = U L / ν = 100 against
//! Ghia, Ghia & Shin (1982, J. Comput. Phys. 48:387, Tables I and II).
//!
//! 64 × 64 uniform quadrilaterals, SIMPLEC, linear-upwind convection, α_u = 0.9. Compared at the
//! 15 interior points of each table: u/U on the vertical centreline and v/U on the horizontal one.
//! Prototype: max |u − Ghia| = 0.0043, max |v − Ghia| = 0.0092, minimum centreline u = −0.2134
//! (Ghia −0.2109). Ghia's own data come from a 129² second-order solution and are rounded to 5 digits;
//! the remaining differences are the O(h²) error of the 64² mesh (32²: 0.0027 / 0.0072, so the
//! comparison sits at the accuracy of the reference itself). Asserted: 0.01 (u) and 0.015 (v).

use crate::common::assert_abs_below;
use omp::pde::fvm::cases::{self, GHIA_RE100_U, GHIA_RE100_V};
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};

#[test]
fn fvm_cavity_ghia_re100() {
    let mesh = cases::cavity(1.0, 1.0, 64, 64, 1.0, 1.0).unwrap();
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| PatchBc::Wall {
            u: if p.name == "lid" { [1.0, 0.0, 0.0] } else { [0.0; 3] },
            thermal: Thermal::Adiabatic,
        })
        .collect();
    let set = Settings { rho: 1.0, mu: 0.01, alpha_u: 0.9, ..Settings::default() };
    let mut s = FlowSolver::new(mesh, set, bcs, Init { u: [0.0; 3], p: 0.0, k: 0.0, omega: 1.0, t: 0.0 }).unwrap();
    let (it, conv) = s.solve_steady(5000, 1e-6, &mut |_, _| true);
    assert!(conv, "not converged after {it} iterations");
    let pu: Vec<[f64; 3]> = GHIA_RE100_U[1..16].iter().map(|&(y, _)| [0.5, y, 0.0]).collect();
    let pv: Vec<[f64; 3]> = GHIA_RE100_V[1..16].iter().map(|&(x, _)| [x, 0.5, 0.0]).collect();
    let us = s.sample_many(0, &pu);
    let vs = s.sample_many(1, &pv);
    let eu = us.iter().zip(&GHIA_RE100_U[1..16]).map(|(a, b)| (a - b.1).abs()).fold(0.0, f64::max);
    let ev = vs.iter().zip(&GHIA_RE100_V[1..16]).map(|(a, b)| (a - b.1).abs()).fold(0.0, f64::max);
    println!(
        "{it} iterations: max |u − Ghia| {eu:.4}, max |v − Ghia| {ev:.4}, u(0.5, 0.4531) = {:.5} (Ghia −0.21090)",
        us[8]
    );
    assert!(eu < 0.01, "u deviation {eu}");
    assert!(ev < 0.015, "v deviation {ev}");
    assert_abs_below(us[8] + 0.2109, 0.0, 0.01, "|us[8] + 0.2109|");
}


// Merged from pde/fvm_component_cavity_example.rs
mod merged_fvm_component_cavity_example {
    // End-to-end run of the `fvm_cavity_re100` example (component `fvm_flow_2d`, Static study): model check,
    // setup from the attributes, steady SIMPLEC solve, metrics, curves and fields.
    //
    // Expected (Ghia, Ghia & Shin 1982, Re = 100; prototype of the same component run): the metrics
    // 'max |u/U − Ghia 1982| (vertical centreline)' = 0.0043 and '... (horizontal centreline)' = 0.0092,
    // asserted below 0.01 and 0.015 (the accuracy of the 64² mesh, see `fvm_cavity_ghia_re100`);
    // 'converged' = 1; 'mass imbalance (max cell, relative)' below 1e-8; the Fields view gets speed,
    // u_x, u_y and pressure on the 65² mesh vertices.

    use crate::common::run_case;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn fvm_component_cavity_example() {
        let d = omp::demos::demos().into_iter().find(|d| d.id == "fvm_cavity_re100").expect("example fvm_cavity_re100");
        let p = (d.build)();
        let r = run_case(&p, 0, &AtomicBool::new(false), &mut |_| {});
        assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
        let m = |name: &str| -> f64 {
            r.metrics.iter().find(|x| x.0 == "Cavity" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
        };
        let eu = m("max |u/U − Ghia 1982| (vertical centreline)");
        let ev = m("max |v/U − Ghia 1982| (horizontal centreline)");
        println!("Ghia deviation u {eu:.4}, v {ev:.4}");
        assert_eq!(m("converged"), 1.0);
        assert!(eu < 0.01 && ev < 0.015);
        assert!(m("mass imbalance (max cell, relative)") < 1e-8);
        for f in ["speed |u|", "velocity u_x", "velocity u_y", "pressure p"] {
            let fr =
                r.pde_fields.iter().find(|x| x.comp == "Cavity" && x.field == f).unwrap_or_else(|| panic!("field {f}"));
            assert_eq!(fr.nodes.len(), 65 * 65);
            assert_eq!(fr.frames.len(), 1);
            assert!(fr.frames[0].values.iter().all(|v| v.is_finite()));
        }
        assert!(r.curves.iter().any(|c| c.name == "u / U on the vertical centreline"));
    }
}
