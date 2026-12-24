//! Finite-volume solver (`omp::pde::fvm`): turbulent backward-facing step of Driver & Seegmiller (1985,
//! AIAA J. 23(2):163) with the SSG/LRR-ω Reynolds-stress model, automatic wall treatment.
//!
//! Same case and mesh as `fvm_backward_step_sst` (Re_h = 37 400, expansion ratio 9/8, 3 170 cells).
//! Measured x_r = 6.26 ± 0.10 h (Driver & Seegmiller); RSM predictions are typically 5.5-6.5 h. The coarse
//! mesh, the automatic wall treatment of the stresses and the simple (isotropic) stress diffusion put
//! the result 1.7 % below the experiment (6.15 h observed). Asserted: convergence to 1e-5 within 5 000 iterations with a steadily decaying
//! residual history (no bursts: after 1 000 iterations the residual never exceeds 100 times the lowest
//! value reached so far), experiment band 5.6-6.9 h (+-10 %), a +-5 % regression guard around the recorded 6.15 h (not a reference), negative floor shear over 2 h < x < 5 h, and realisable stresses
//! everywhere (R_ii >= 0, |R_xy| <= sqrt(R_xx R_yy)).
//!
//! Velocity under-relaxation 0.5: the Reynolds stresses enter the momentum equation explicitly (only the
//! stabilising k/ω viscosity is implicit), and with the default 0.7 the SIMPLEC iterations of this case
//! settle into a bounded oscillation at residuals of about 4e-4 near the step lip instead of converging;
//! a lower stress under-relaxation (0.5, 0.3) or an implicit viscosity from the stresses does not remove
//! it, 0.5 for the velocity does (about 1 500 iterations).

use crate::common::assert_abs_below;
use omp::pde::fvm::cases;
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal, Turbulence, WallTreatment};

#[test]
fn fvm_backward_step_rsm() {
    let (hs, ht, u0) = (1.0, 9.0, 1.0);
    let mesh = cases::backward_step(hs, ht, 4.0, 30.0, 15, 1.0).unwrap();
    println!("{} cells", mesh.n_cells());
    let (k, w) = cases::inlet_k_omega(u0, 0.02, 0.1);
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => PatchBc::Inlet {
                u: p.faces()
                    .map(|f| {
                        let y = mesh.face_center[f][1];
                        let d = (y - hs).min(ht - y);
                        [u0 * (d / 1.5).min(1.0).powf(1.0 / 7.0), 0.0, 0.0]
                    })
                    .collect(),
                k,
                omega: w,
                t: 0.0,
            },
            "outlet" => PatchBc::Outlet { p: 0.0 },
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
        })
        .collect();
    let set = Settings {
        rho: 1.0,
        mu: 1.0 / 37400.0,
        turbulence: Turbulence::ReynoldsStress,
        wall: WallTreatment::Automatic,
        alpha_u: 0.5,
        ..Settings::default()
    };
    let mut s =
        FlowSolver::new(mesh, set, bcs, Init { u: [u0, 0.0, 0.0], p: 0.0, k: 1e-3, omega: 1.0, t: 0.0 }).unwrap();
    let mut hist: Vec<f64> = Vec::new();
    let (it, conv) = s.solve_steady(5000, 1e-5, &mut |i, r| {
        if i % 250 == 0 {
            println!(
                "iteration {i}: u {:.2e} p {:.2e} k {:.2e} omega {:.2e} continuity {:.2e}",
                r.u, r.p, r.k, r.omega, r.continuity
            );
        }
        hist.push(r.u.max(r.p).max(r.k).max(r.omega));
        true
    });
    assert!(conv, "not converged after {it} iterations");
    // steady decay: no residual burst once the start-up transient is over
    let mut lowest = f64::INFINITY;
    for (i, &r) in hist.iter().enumerate() {
        if i >= 1000 {
            assert!(r <= 100.0 * lowest, "residual burst at iteration {i}: {r:.2e} (lowest so far {lowest:.2e})");
        }
        lowest = lowest.min(r);
    }
    let fl = s.mesh.patch("floor").unwrap();
    let samples: Vec<(f64, f64)> =
        s.mesh.patches[fl].faces().map(|f| (s.mesh.face_center[f][0], s.wall_shear(f)[0])).collect();
    let xr = cases::reattachment(&samples, hs);
    let behind = samples.iter().filter(|p| p.0 > 2.0 && p.0 < 5.0).all(|p| p.1 < 0.0);
    println!(
        "{it} iterations: reattachment x_r / h = {xr:.3} (Driver & Seegmiller 6.26 ± 0.10, RSM typically 5.5-6.5)"
    );
    crate::common::measure("xr_over_h_rsm", xr, 6.26);
    assert!(behind, "no recirculation behind the step");
    // experiment sanity: within 10 % of 6.26 (RSM is -1.7 % on this mesh)
    assert!(xr > 0.9 * 6.26 && xr < 1.1 * 6.26, "reattachment {xr}");
    // regression guard (not a reference): the recorded RSM value 6.15 h
    assert_abs_below(xr / 6.15, 1.0, 0.05, &format!("RSM reattachment {xr} moved from the recorded 6.15 h"));
    for i in 0..s.mesh.n_cells() {
        let (xx, yy, zz, xy) = (s.f.r[0][i], s.f.r[1][i], s.f.r[2][i], s.f.r[3][i]);
        assert!(
            xx >= 0.0 && yy >= 0.0 && zz >= 0.0 && xy.abs() <= (xx * yy).sqrt() * (1.0 + 1e-12),
            "cell {i}: R not realisable"
        );
    }

    // Verify model validation warns when steady SSG/LRR-ω RSM uses alpha_u > 0.5 and stays clear at alpha_u <= 0.4.
    let mut proj = (omp::demos::demos().into_iter().find(|d| d.id == "fvm_backstep_models").unwrap().build)();
    let rsm_comp = proj.components.iter_mut().find(|c| c.name == "Step RSM").unwrap();
    rsm_comp.params.insert("alpha_u".into(), omp::model::Value::Num(0.7));
    let issues_hi = omp::validate::validate(&proj);
    assert!(
        issues_hi.iter().any(|iss| !iss.error && iss.msg.contains("α_u ≤ 0.4")),
        "expected RSM alpha_u stability warning at alpha_u = 0.7, got {:?}",
        issues_hi.iter().map(|i| &i.msg).collect::<Vec<_>>()
    );
    let rsm_comp = proj.components.iter_mut().find(|c| c.name == "Step RSM").unwrap();
    rsm_comp.params.insert("alpha_u".into(), omp::model::Value::Num(0.4));
    let issues_lo = omp::validate::validate(&proj);
    assert!(
        !issues_lo.iter().any(|iss| iss.msg.contains("α_u ≤ 0.4")),
        "unexpected RSM alpha_u stability warning at alpha_u = 0.4"
    );
}
