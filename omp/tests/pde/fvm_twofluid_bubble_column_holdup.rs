//! Eulerian two-fluid model (`omp::pde::fvm::multiphase`): co-current upward bubbly flow in a
//! vertical column, gas hold-up against the drift-flux relation.
//!
//! Water (998 kg/m³, 1 mPa·s) and air (1.2 kg/m³) bubbles of 2 mm, Schiller–Naumann drag with the
//! interfacial area 6 α_d α_c / d, gravity −9.81 m/s². Inlet at the bottom: liquid superficial
//! velocity j_c = 0.1 m/s, gas j_d = 0.02 m/s at α_d = 0.1 (not in equilibrium); pressure outlet at
//! the top; free-slip side planes. In the developed flow the 1D momentum balances give
//! ∂p/∂y = −ρ_m g and K u_r = α_d α_c (ρ_c − ρ_d) g, i.e. the slip is the terminal velocity of a
//! single bubble, ¾ C_D(Re) ρ_c u_r²/d = (ρ_c − ρ_d) g (u_r = 0.2082 m/s), and continuity of each
//! phase gives the hold-up from j_d/α − j_c/(1 − α) = u_r (Zuber & Findlay 1965 with C₀ = 1):
//! α = 0.063490.
//!
//! Python prototype of the same scheme (1D, 40 cells): hold-up 0.06349025114473 in the upper half
//! (relative error 1.4·10⁻¹⁴), α_c + α_d − 1 ≤ 1.5·10⁻¹². Asserted: hold-up within 10⁻⁶ relative,
//! phase volume fractions summing to one within 10⁻⁸, gas and liquid outflow equal to the inflow
//! within 10⁻⁶ relative (steady phase mass conservation), slip within 10⁻⁶ of the terminal velocity.

use crate::common::assert_abs_below;
use omp::pde::fvm::linalg::SolverControl;
use omp::pde::fvm::mesh::{V3, graded, structured_2d};
use omp::pde::fvm::multiphase::{TfBc, TwoFluid, TwoFluidSettings, drift_flux_holdup};

#[test]
fn fvm_twofluid_bubble_column_holdup() {
    let (h, w) = (1.0, 0.1);
    let e = 1e-9;
    let mesh = structured_2d(&graded(2, w, 1.0), &graded(40, h, 1.0), 0.1, &|_, _| true)
        .build(
            &|c: V3, _n: V3| {
                if c[1] < e {
                    "inlet".into()
                } else if c[1] > h - e {
                    "outlet".into()
                } else {
                    "side".into()
                }
            },
            &[],
        )
        .unwrap();
    let (jc, jd, a_in) = (0.1, 0.02, 0.1);
    let bc: Vec<TfBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => TfBc::Inlet { alpha_d: a_in, u_c: [0.0, jc / (1.0 - a_in), 0.0], u_d: [0.0, jd / a_in, 0.0] },
            "outlet" => TfBc::Outlet { p: 0.0, alpha_d_backflow: 0.0 },
            _ => TfBc::Symmetry,
        })
        .collect();
    let set = TwoFluidSettings {
        p_ctrl: SolverControl { tol: 1e-14, rel_tol: 0.0, max_iter: 5000 },
        ..TwoFluidSettings::default()
    };
    let ur = set.terminal_slip();
    let a_ex = drift_flux_holdup(jc, jd, ur);
    println!("terminal slip {ur:.6} m/s, drift-flux hold-up {a_ex:.8}");
    assert_abs_below(ur, 0.20823, 2e-4, "terminal slip");
    let mut s = TwoFluid::new(mesh, set, bc, 1e-8, [0.0, jc, 0.0], [0.0, jc, 0.0]).unwrap();
    let dt = 0.025;
    let mut sum_err = 0.0f64;
    for n in 0..4000 {
        sum_err = sum_err.max(s.step(dt).unwrap());
        if n % 1000 == 0 {
            println!(
                "t = {:.1} s: Courant {:.3}, mean α_d {:.6}",
                s.time,
                s.courant(dt),
                s.dispersed_volume() / s.mesh.volume()
            );
        }
    }
    let nc = s.mesh.n_cells();
    let upper: Vec<usize> = (0..nc).filter(|&c| s.mesh.cell_center[c][1] > 0.5 * h).collect();
    let hold = upper.iter().map(|&c| s.alpha[1][c]).sum::<f64>() / upper.len() as f64;
    let c = upper[upper.len() / 2];
    let slip = s.u[1][1][c] - s.u[0][1][c];
    let pin = s.mesh.patch("inlet").unwrap();
    let pout = s.mesh.patch("outlet").unwrap();
    let area = w * 0.1;
    let (gin, gout) = (-s.patch_phase_flow(pin, 1), s.patch_phase_flow(pout, 1));
    let (lin, lout) = (-s.patch_phase_flow(pin, 0), s.patch_phase_flow(pout, 0));
    println!(
        "hold-up {hold:.10} (exact {a_ex:.10}), slip {slip:.8}, gas in/out {gin:.6e}/{gout:.6e}, liquid {lin:.6e}/{lout:.6e}, |Σα − 1| ≤ {sum_err:.1e}"
    );
    assert_abs_below(hold / a_ex, 1.0, 1e-6, &format!("hold-up {hold} vs {a_ex}"));
    assert_abs_below(slip, ur, 1e-6, "slip");
    assert!(sum_err < 1e-8);
    assert!((gin - jd * area).abs() < 1e-12 && (gout / gin - 1.0).abs() < 1e-6);
    assert!((lin - jc * area).abs() < 1e-12 && (lout / lin - 1.0).abs() < 1e-6);
}
