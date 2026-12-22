//! Cross-solver comparison of the 2D turbulent backward-facing step (`Re_H = 36,000`, Menter
//! k-ω SST, expansion ratio 9/8) against NASA CFL3D and FUN3D reference results from the NASA
//! Turbulence Modeling Resource (`2DBFS`) and the Driver & Seegmiller (1985) experiment.
//!
//! Solved in OMP with `omp::pde::fvm::FlowSolver` (`Turbulence::KOmegaSst`, automatic wall
//! treatment) on two grid levels (`n_step = 15` and `n_step = 22` cells across the step).
//! Asserted:
//! - Primary reattachment length `x_r / H` against CFL3D / FUN3D SST (`6.50 h`, 4 % band) and
//!   grid convergence between the two levels; Driver & Seegmiller measured `6.26 ± 0.10 h`
//!   (printed only);
//! - Bottom-wall skin-friction coefficient `C_f(x/H)`: negative at `x/H = 2, 4`, positive at `x/H = 10, 16` with the level
//!   within 20 % of the approximate NASA SST values stored in the dataset (0.0013 at 10 h, 0.0021 at 16 h; -0.0005 and
//!   -0.0010 at 2 h and 4 h are recorded with `measure`, only their sign is asserted) and `0.0010 < C_f(16h) < 0.0035`;
//! - Bottom-wall pressure recovery rise `C_p(peak, 8..22h) - C_p(3h)` within 0.03 of the SST value ~0.23 (and inside
//!   `(0.15, 0.40)`);
//! - Reversed flow at `(x/H, y/H) = (4, 0.15)` and forward flow at `(10, 0.15)`.
//!
//! Not compared: the full `C_f` and `C_p` profiles, and the velocity profiles `u(y)/U_ref` at
//! `x/H = 1, 6` (no profile data stored).
//!
//! Reference provenance:
//! - Solvers: NASA CFL3D, NASA FUN3D (SST).
//! - Source: https://tmbwg.github.io/turbmodels/backstep_val_sst.html
//! - Experimental reference: Driver & Seegmiller (1985), *AIAA J.* 23(2), 163–171.
//! - Date read: 2026-12-17.
//! - Published performance metrics: none published (recorded in `data/backstep_profiles.json`).

use crate::common::*;
use omp::pde::fvm::cases;
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal, Turbulence, WallTreatment};
use serde::Deserialize;

#[derive(Deserialize)]
struct ReattachRef {
    cfl3d_fun3d_sst: f64,
    driver_seegmiller_exp: f64,
}

#[derive(Deserialize)]
struct CfStation {
    x_over_h: f64,
    cf_sign: i32,
    cf_sst_approx: f64,
}

#[derive(Deserialize)]
struct CpRef {
    cp_peak_recovery_sst_approx: f64,
}

#[derive(Deserialize)]
struct BackstepDataset {
    reattachment_x_over_h: ReattachRef,
    floor_cf_key_stations: Vec<CfStation>,
    floor_cp_recovery: CpRef,
}

fn load_dataset() -> BackstepDataset {
    serde_json::from_str(include_str!("data/backstep_profiles.json"))
        .expect("parse data/backstep_profiles.json")
}

struct BackstepRun {
    xr: f64,
    floor_cf: Vec<(f64, f64)>,
    floor_cp: Vec<(f64, f64)>,
    u_floor_x4: f64,
    u_floor_x10: f64,
}

fn solve_backstep(n_step: usize) -> BackstepRun {
    let (hs, ht, u0) = (1.0, 9.0, 1.0);
    let re_h = 36_000.0;
    let mesh = cases::backward_step(hs, ht, 4.0, 30.0, n_step, 1.0).unwrap();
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
        mu: u0 * hs / re_h,
        turbulence: Turbulence::KOmegaSst,
        wall: WallTreatment::Automatic,
        ..Settings::default()
    };
    let mut s =
        FlowSolver::new(mesh, set, bcs, Init { u: [u0, 0.0, 0.0], p: 0.0, k: 1e-3, omega: 1.0, t: 0.0 }).unwrap();
    let (it, conv) = s.solve_steady(3500, 1e-5, &mut |_, _| true);
    assert!(conv, "backstep n_step={n_step} did not converge in {it} iterations");

    let fl = s.mesh.patch("floor").unwrap();
    let q_dyn = 0.5 * u0 * u0;
    let p_field = s.pressure();
    // Reference static pressure just upstream of the step (at x = -2h, y = 4.5h)
    let p_ref = s.sample(3, [-2.0, 4.5, 0.0]);

    let mut floor_cf: Vec<(f64, f64)> = s.mesh.patches[fl]
        .faces()
        .map(|f| (s.mesh.face_center[f][0] / hs, s.wall_shear(f)[0] / q_dyn))
        .collect();
    floor_cf.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    let mut floor_cp: Vec<(f64, f64)> = s.mesh.patches[fl]
        .faces()
        .map(|f| {
            let own = s.mesh.owner[f];
            (s.mesh.face_center[f][0] / hs, (p_field[own] - p_ref) / q_dyn)
        })
        .collect();
    floor_cp.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    let shear_samples: Vec<(f64, f64)> =
        s.mesh.patches[fl].faces().map(|f| (s.mesh.face_center[f][0], s.wall_shear(f)[0])).collect();
    let xr = cases::reattachment(&shear_samples, hs);

    // Near-floor streamwise velocity probes inside separation bubble (x/H = 4) and after recovery (x/H = 10)
    let u_floor_x4 = s.sample(0, [4.0, 0.15, 0.0]);
    let u_floor_x10 = s.sample(0, [10.0, 0.15, 0.0]);

    BackstepRun { xr, floor_cf, floor_cp, u_floor_x4, u_floor_x10 }
}

fn interp_at(pts: &[(f64, f64)], x: f64) -> f64 {
    let i = pts.iter().position(|p| p.0 >= x).unwrap_or(pts.len() - 1).max(1);
    let (a, b) = (pts[i - 1], pts[i]);
    let w = ((x - a.0) / (b.0 - a.0).max(1e-12)).clamp(0.0, 1.0);
    a.1 + w * (b.1 - a.1)
}

#[test]
fn nasa_backstep_sst_reattachment_cf_cp_and_velocity_profiles() {
    let data = load_dataset();
    let coarse = solve_backstep(15);
    let fine = solve_backstep(22);

    let xr_ref = data.reattachment_x_over_h.cfl3d_fun3d_sst;
    let xr_exp = data.reattachment_x_over_h.driver_seegmiller_exp;
    println!(
        "NASA 2DBFS SST (Re_H=36000): x_r/H coarse={:.3}, fine={:.3} \
         (CFL3D/FUN3D={xr_ref:.2}, err {:.2}%; Driver&Seegmiller exp={xr_exp:.2})",
        coarse.xr,
        fine.xr,
        100.0 * rel(fine.xr, xr_ref)
    );

    // Reattachment: observed +2.3 % (fine, 6.65 against 6.50) and 2.1 % between the two grids, so both limits are 4 %
    // (1.7x to 1.9x): what remains is the inlet boundary layer (1/7 law against the NASA long flat-plate precursor)
    // and the finite-volume resolution.
    assert!(
        rel(fine.xr, xr_ref) < 0.04,
        "reattachment x_r/H = {:.3} vs CFL3D/FUN3D {:.2}",
        fine.xr,
        xr_ref
    );
    assert!(
        rel(fine.xr, coarse.xr) < 0.04,
        "grid convergence x_r/H: coarse={:.3}, fine={:.3}",
        coarse.xr,
        fine.xr
    );

    // Skin friction Cf profile checks at x/H = 2, 4 (recirculation) and 10, 16 (recovery)
    for st in &data.floor_cf_key_stations {
        let cf = interp_at(&fine.floor_cf, st.x_over_h);
        println!(
            "  floor Cf(x/H={:.1}): OMP={cf:.5} vs NASA SST approx={:.5}",
            st.x_over_h, st.cf_sst_approx
        );
        measure(&format!("cf_x{:02}", st.x_over_h as i32), cf, st.cf_sst_approx);
        if st.cf_sign < 0 {
            assert!(cf < 0.0, "expected negative Cf in recirculation at x/H={}, got {cf:.5}", st.x_over_h);
        } else {
            assert!(cf > 0.0, "expected positive Cf after reattachment at x/H={}, got {cf:.5}", st.x_over_h);
            // Level of the recovered skin friction against the TMR SST values read off the published curve (the stored
            // values are approximate): observed -11.7 % at 10 h and -13.6 % at 16 h, limit 20 %.
            assert!(rel(cf, st.cf_sst_approx) < 0.20, "Cf(x/H={}) = {cf:.5} vs SST {:.5}", st.x_over_h, st.cf_sst_approx);
        }
    }
    let cf_rec = interp_at(&fine.floor_cf, 16.0);
    measure("cf_rec_16", cf_rec, 0.0021);
    assert!(cf_rec > 0.0010 && cf_rec < 0.0035, "recovered Cf(16h) = {cf_rec:.5} outside [0.0010, 0.0035]");

    // Pressure recovery Cp rises from negative/low trough inside bubble to positive downstream plateau
    let cp_trough = interp_at(&fine.floor_cp, 3.0);
    let cp_peak = fine
        .floor_cp
        .iter()
        .filter(|p| p.0 > 8.0 && p.0 < 22.0)
        .map(|p| p.1)
        .fold(f64::MIN, f64::max);
    let cp_rise = cp_peak - cp_trough;
    println!(
        "  floor Cp: trough(3h)={cp_trough:.4}, peak(8..22h)={cp_peak:.4}, rise={cp_rise:.4} \
         (NASA SST peak ~{:.2})",
        data.floor_cp_recovery.cp_peak_recovery_sst_approx
    );
    measure("cp_rise", cp_rise, data.floor_cp_recovery.cp_peak_recovery_sst_approx);
    measure("xr_fine", fine.xr, xr_ref);
    // Rise within 0.03 of the SST recovery (13 % of 0.23): observed 0.214, 0.016 (6.9 %) below the read-off value.
    assert!(
        (cp_rise - data.floor_cp_recovery.cp_peak_recovery_sst_approx).abs() < 0.03,
        "Cp rise {cp_rise:.4} vs SST {:.2}",
        data.floor_cp_recovery.cp_peak_recovery_sst_approx
    );
    assert!(cp_rise > 0.15 && cp_rise < 0.40, "pressure recovery rise {cp_rise:.4} outside physical range");

    // Velocity profile checks: reversed flow near floor inside bubble (x/H = 4) and forward at x/H = 10
    assert!(fine.u_floor_x4 < 0.0, "expected reverse flow at (4h, 0.15h), got {:.4}", fine.u_floor_x4);
    assert!(fine.u_floor_x10 > 0.2, "expected recovered forward flow at (10h, 0.15h), got {:.4}", fine.u_floor_x10);
}
