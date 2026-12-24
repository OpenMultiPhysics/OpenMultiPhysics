//! Finite-volume solver (`omp::pde::fvm`): turbulent backward-facing step of Driver & Seegmiller (1985,
//! AIAA J. 23(2):163) with the 6-parameter GEKO model, automatic wall treatment.
//!
//! Same case and mesh as `fvm_backward_step_sst` (Re_h = 37 400, expansion ratio 9/8, 1/7 power-law
//! inlet, 3 170 cells). Measured reattachment x_r = 6.26 ± 0.10 h; SST on this mesh: 6.51 h. GEKO with
//! its default C_SEP = 1.75, C_NW = 0.5, C_MIX = 0.3, C_JET = 0.9, C_CORNER = 1.0, C_CURV = 1.0 is
//! calibrated close to SST in separated flows while offering monotonic separation sensitivity via C_SEP.
//! Asserted: convergence within 3 000 iterations, band 5.5–7.0 h (experiment ±12 %) and ±5 % around the recorded 5.77 h (regression guard), negative floor shear over 2 h < x < 5 h,
//! monotonic increase of x_r with C_SEP (1.0 < 1.75 < 2.5), and validation warnings when any of the 6 GEKO
//! coefficients lies outside its recommended range.

use crate::common::assert_abs_below;
use omp::pde::fvm::cases;
use omp::pde::fvm::turb::geko_cmix_cor;
use omp::pde::fvm::{FlowSolver, GekoCoeffs, Init, PatchBc, Settings, Thermal, TurbOptions, Turbulence, WallTreatment};

fn solve_step(geko: GekoCoeffs) -> (f64, bool, usize) {
    let (hs, ht, u0) = (1.0, 9.0, 1.0);
    let mesh = cases::backward_step(hs, ht, 4.0, 30.0, 15, 1.0).unwrap();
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
        turbulence: Turbulence::Geko,
        turb: TurbOptions { geko, ..TurbOptions::default() },
        wall: WallTreatment::Automatic,
        ..Settings::default()
    };
    let mut s =
        FlowSolver::new(mesh, set, bcs, Init { u: [u0, 0.0, 0.0], p: 0.0, k: 1e-3, omega: 1.0, t: 0.0 }).unwrap();
    let (it, conv) = s.solve_steady(3000, 1e-5, &mut |_, _| true);
    let fl = s.mesh.patch("floor").unwrap();
    let samples: Vec<(f64, f64)> =
        s.mesh.patches[fl].faces().map(|f| (s.mesh.face_center[f][0], s.wall_shear(f)[0])).collect();
    let xr = cases::reattachment(&samples, hs);
    let behind = samples.iter().filter(|p| p.0 > 2.0 && p.0 < 5.0).all(|p| p.1 < 0.0);
    assert!(behind || geko.c_sep < 1.5, "no recirculation behind the step at C_SEP = {}", geko.c_sep);
    (xr, conv, it)
}

#[test]
fn fvm_backward_step_geko() {
    let (xr, conv, it) = solve_step(GekoCoeffs::default());
    assert!(conv, "default GEKO not converged after {it} iterations");
    println!("{it} iterations: reattachment x_r / h = {xr:.3} (Driver & Seegmiller 6.26 ± 0.10)");
    crate::common::measure("xr_over_h_geko", xr, 6.26);
    // experiment sanity: within 12 % of 6.26 (default GEKO is -7.8 % on this mesh; SST is +4.0 %)
    assert!(xr > 0.88 * 6.26 && xr < 1.12 * 6.26, "reattachment {xr}");
    // regression guard (not a reference): the recorded default-GEKO value 5.77 h
    assert_abs_below(xr / 5.77, 1.0, 0.05, &format!("GEKO reattachment {xr} moved from the recorded 5.77 h"));

    // Monotonic C_SEP separation sensitivity: larger C_SEP separates earlier and reattaches further downstream.
    let (xr_lo, conv_lo, it_lo) =
        solve_step(GekoCoeffs { c_sep: 1.0, c_mix: geko_cmix_cor(1.0), ..GekoCoeffs::default() });
    let (xr_hi, conv_hi, it_hi) =
        solve_step(GekoCoeffs { c_sep: 2.5, c_mix: geko_cmix_cor(2.5), ..GekoCoeffs::default() });
    assert!(conv_lo && conv_hi, "C_SEP sweep not converged (lo: {it_lo}, hi: {it_hi})");
    println!("C_SEP sweep: x_r(1.0) = {xr_lo:.3}, x_r(1.75) = {xr:.3}, x_r(2.5) = {xr_hi:.3}");
    crate::common::measure("xr_over_h_geko_csep1p0", xr_lo, 6.26);
    crate::common::measure("xr_over_h_geko_csep2p5", xr_hi, 6.26);
    assert!(
        xr_lo < xr && xr < xr_hi,
        "expected monotonic increase x_r(1.0)={xr_lo:.3} < x_r(1.75)={xr:.3} < x_r(2.5)={xr_hi:.3}"
    );

    // Validate all 6 GEKO parameter warnings and clean defaults.
    let mut proj = (omp::demos::demos().into_iter().find(|d| d.id == "fvm_backstep_models").unwrap().build)();
    let default_issues = omp::validate::validate(&proj);
    assert!(
        !default_issues.iter().any(|iss| iss.msg.contains("GEKO")),
        "unexpected GEKO validation warning at defaults: {:?}",
        default_issues.iter().map(|i| &i.msg).collect::<Vec<_>>()
    );
    let idx = proj.components.iter().position(|c| c.name == "Step GEKO").unwrap();
    for (key, bad, label) in [
        ("geko_csep", 3.0, "C_SEP"),
        ("geko_cnw", 2.5, "C_NW"),
        ("geko_cmix", -0.2, "C_MIX"),
        ("geko_cjet", 1.2, "C_JET"),
        ("geko_ccorner", 2.0, "C_CORNER"),
        ("geko_ccurv", -0.1, "C_CURV"),
    ] {
        proj.components[idx].params.insert(key.into(), omp::model::Value::Num(bad));
        let issues = omp::validate::validate(&proj);
        assert!(
            issues.iter().any(|iss| !iss.error && iss.msg.contains(label)),
            "expected warning for {key} = {bad}, got {:?}",
            issues.iter().map(|i| &i.msg).collect::<Vec<_>>()
        );
    }
}
