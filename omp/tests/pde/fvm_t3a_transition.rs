//! Finite-volume solver (`omp::pde::fvm`): bypass transition on the ERCOFTAC T3A flat plate with k-ω SST
//! and the one-equation γ model of Menter, Smirnov, Liu & Avancha (2015, Flow Turb. Combust. 95:583).
//!
//! U = 5.4 m/s, ν = 1.5 × 10⁻⁵ m²/s, inlet 0.05 m upstream of the leading edge with Tu = 3.4 % and
//! ν_t/ν = 12 (Tu ≈ 3.3 % at the leading edge), plate length 1.5 m (Re_L = 5.4 × 10⁵), low-Re wall
//! treatment with the first cell at y⁺ ≲ 0.5. Measured start of transition (Roach & Brierley 1992;
//! Savill 1993): Re_x ≈ 1.4 × 10⁵, fully turbulent from Re_x ≈ 3 × 10⁵. Prototype (parabolic
//! boundary-layer marching with the same closure and the same implicit split of the γ source, 200 × 1500
//! cells): C_f / C_f,Blasius 1.14 at Re_x = 5 × 10⁴, C_f minimum at Re_x = 1.45 × 10⁵, 1.3 × Blasius at
//! Re_x = 1.67 × 10⁵, C_f / C_f,Schlichting 0.95-0.97 from Re_x = 3 × 10⁵ to 5.2 × 10⁵ (0.86-0.95 of
//! White's C_f on a 120 × 600 mesh). Asserted: steady convergence to 1e-5; laminar C_f (0.85–1.30
//! Blasius) at Re_x = 5 × 10⁴; onset, the first Re_x > 3 × 10⁴ where C_f exceeds 1.3 Blasius,
//! between 1.0 × 10⁵ and 2.5 × 10⁵; fully turbulent C_f within [0.80, 1.20] of Schlichting and
//! White for 3.5 × 10⁵ ≤ Re_x < 5.2 × 10⁵ (20 % margin for the coarser 130 × 60 mesh and
//! post-transition overshoot).
//! (Plain SST, without the γ equation, is turbulent from the leading edge at this Tu.)

use omp::pde::fvm::cases;
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal, Transition, TurbOptions, Turbulence, WallTreatment};

fn run(transition: Transition) -> Vec<(f64, f64)> {
    let (u0, nu) = (cases::T3A_U, cases::T3A_NU);
    let mesh = cases::flat_plate(0.05, 1.5, 0.15, 10, 120, 60, 5e-5, 1e-3, 1.0).unwrap();
    let k = 1.5 * (0.034 * u0) * (0.034 * u0);
    let w = k / (12.0 * nu);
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
    let set = Settings {
        rho: 1.0,
        mu: nu,
        turbulence: Turbulence::KOmegaSst,
        turb: TurbOptions { transition, ..TurbOptions::default() },
        wall: WallTreatment::LowRe,
        alpha_u: 0.9,
        ..Settings::default()
    };
    let mut s = FlowSolver::new(mesh, set, bcs, Init { u: [u0, 0.0, 0.0], p: 0.0, k, omega: w, t: 0.0 }).unwrap();
    let (it, conv) = s.solve_steady(6000, 1e-5, &mut |_, _| true);
    let r = s.last.max();
    println!("{transition:?}: {it} iterations, final residual {r:.2e}");
    assert!(conv, "{transition:?}: not converged to 1e-5 after {it} iterations (final residual {r:.2e})");
    let wp = s.mesh.patch("wall").unwrap();
    let mut cf: Vec<(f64, f64)> = s.mesh.patches[wp]
        .faces()
        .map(|f| (s.mesh.face_center[f][0] * u0 / nu, s.wall_shear(f)[0] / (0.5 * u0 * u0)))
        .collect();
    cf.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    cf
}

fn at(cf: &[(f64, f64)], re: f64) -> f64 {
    let i = cf.iter().position(|p| p.0 >= re).unwrap();
    let (a, b) = (cf[i - 1], cf[i]);
    a.1 + (b.1 - a.1) * (re - a.0) / (b.0 - a.0)
}

#[test]
fn fvm_t3a_transition() {
    let cf = run(Transition::Gamma);
    for re in [5e4, 1e5, 1.5e5, 2e5, 3e5, 4e5, 5e5] {
        println!(
            "Re_x {re:.1e}: Cf {:.5}, Blasius {:.5}, Schlichting {:.5}",
            at(&cf, re),
            cases::cf_blasius(re),
            cases::cf_schlichting(re)
        );
    }
    let lam = at(&cf, 5e4) / cases::cf_blasius(5e4);
    assert!(lam > 0.85 && lam < 1.3, "not laminar at Re_x = 5e4: Cf / Blasius = {lam}");
    let onset = cf.iter().find(|p| p.0 > 3e4 && p.1 > 1.3 * cases::cf_blasius(p.0)).map(|p| p.0).unwrap_or(f64::NAN);
    println!("transition onset Re_x = {onset:.3e} (T3A: {:.1e})", cases::T3A_ONSET_REX);
    assert!(onset > 1.0e5 && onset < 2.5e5, "onset Re_x {onset}");
    let turb_ratios: Vec<f64> =
        cf.iter().filter(|p| p.0 >= 3.5e5 && p.0 < 5.2e5).map(|p| p.1 / cases::cf_schlichting(p.0)).collect();
    let turb_min = turb_ratios.iter().copied().fold(f64::INFINITY, f64::min);
    let turb_max = turb_ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let white_max = cf
        .iter()
        .filter(|p| p.0 >= 3.5e5 && p.0 < 5.2e5)
        .map(|p| p.1 / cases::cf_white(p.0))
        .fold(f64::NEG_INFINITY, f64::max);
    println!(
        "Cf / Schlichting in [3.5e5, 5.2e5): min {turb_min:.3}, max {turb_max:.3} (max Cf / White {white_max:.3})"
    );
    assert!(turb_min >= 0.80, "transition not complete downstream: min Cf / Schlichting = {turb_min}");
    assert!(
        turb_max <= 1.20 && white_max <= 1.20,
        "turbulent Cf overshoot too high: max Cf / Schlichting = {turb_max}, Cf / White = {white_max}"
    );
}
