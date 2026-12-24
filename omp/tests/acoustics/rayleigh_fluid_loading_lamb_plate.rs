//! Fluid-loaded (two-way) Rayleigh radiator on a modal surface (`acoustics1d::link::fluid_loaded_analysis`): wet
//! natural frequency of a clamped circular plate in an infinite rigid baffle with water on one side.
//!
//! Lamb (1920, Proc. R. Soc. A 98:205) with the mode shape W = (1 − r²/a²)², modal mass ρ_s h π a²/5: added
//! virtual mass incremental factor β = 0.6689 (ρ_f/ρ_s)(a/h) and f_wet = f_dry / √(1 + β). Steel plate a = 0.1 m,
//! h = 2 mm (ρ_s = 7850 kg/m³) in water (ρ_f = 1000 kg/m³, c = 1480 m/s): β = 4.2605, f_dry = 500 Hz →
//! f_wet = 218.00 Hz (ka ≈ 0.09, so compressibility is negligible). An independent Python calculation of the same
//! panel impedance matrix: β/β_Lamb = 0.970 / 0.988 / 0.993 for 6 / 10 / 14 disc
//! rings, converging as 1/rings². Here 12 rings: asserted f_wet within 1 % and β within 2 % of Lamb. The power
//! balance of the point-force response (input = structural loss + radiated power) is an identity of the modal
//! system: 1e-8 relative. Fluid loading lowers the drive-point resonance.

use crate::common::assert_abs_below;
use omp::acoustics1d::link::{FluidLoadCfg, fluid_loaded_analysis};
use omp::acoustics1d::rayleigh::{Faces, disc_mesh};
use omp::wbm_link::ModalSurface;
use std::sync::atomic::AtomicBool;

#[test]
fn rayleigh_fluid_loading_lamb_plate() {
    let (a, h, rs, rf, c) = (0.1, 0.002, 7850.0, 1000.0, 1480.0);
    let (verts, tris) = disc_mesh(a, 12);
    let shape: Vec<[f64; 3]> =
        verts.iter().map(|v| [0.0, 0.0, (1.0 - (v[0] * v[0] + v[1] * v[1]) / (a * a)).max(0.0).powi(2)]).collect();
    let ms = ModalSurface {
        name: "plate".into(),
        verts,
        tris,
        freqs: vec![500.0],
        mass: vec![rs * h * std::f64::consts::PI * a * a / 5.0],
        shapes: vec![shape],
    };
    let cfg = FluidLoadCfg {
        name: "radiator".into(),
        dir: [0.0, 0.0, 1.0],
        faces: Faces::Facing,
        cos_min: 0.5,
        rho: rf,
        c,
        obs: vec![[0.0, 0.0, 1.0]],
        eta: 0.02,
        f_rigid: 0.1,
        force: 1.0,
        force_point: [0.0, 0.0, 0.0],
        force_dir: [0.0, 0.0, 1.0],
        freqs: (0..61).map(|i| 100.0 + 10.0 * i as f64).collect(),
        n_wet: 1,
    };
    let out = fluid_loaded_analysis(&cfg, &ms, &AtomicBool::new(false), &mut |s| println!("{s}")).unwrap();
    let beta_lamb = 0.6689 * rf * a / (rs * h);
    let f_lamb = 500.0 / (1.0 + beta_lamb).sqrt();
    println!(
        "wet {} Hz (Lamb {f_lamb}), beta {} (Lamb {beta_lamb}), balance {}",
        out.f_wet[0], out.added_mass_ratio[0], out.balance_error
    );
    assert_abs_below(out.f_wet[0] / f_lamb, 1.0, 0.01, "out.f_wet[0] / f_lamb");
    assert_abs_below(out.added_mass_ratio[0] / beta_lamb, 1.0, 0.02, "out.added_mass_ratio[0] / beta_lamb");
    assert!(out.balance_error < 1e-8);
    let peak = |name: &str| {
        let s = out.spectra.iter().find(|s| s.name == name).unwrap();
        let k = (0..s.data.len()).max_by(|&i, &j| s.data[i].total_cmp(&s.data[j])).unwrap();
        s.freq[k]
    };
    let (fw, fd) = (peak("drive-point velocity (fluid-loaded)"), peak("drive-point velocity (in vacuo)"));
    println!("drive-point resonance: fluid-loaded {fw} Hz, in vacuo {fd} Hz");
    assert!((fw - f_lamb).abs() < 15.0 && (fd - 500.0).abs() < 15.0);
}
