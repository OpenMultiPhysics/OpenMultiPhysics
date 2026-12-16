//! Linearity of the vibro-acoustic link (rigid body → Acoustics (WBM) radiation): a free rigid sphere (a = 0.1 m)
//! shaken by a harmonic force F in the frequency-domain study moves with the velocity amplitude U = F / (m ω)
//! (m = ρ_s·4/3 π a³; the radiation load does not act back on the body, one-way coupling) and radiates a dipole field
//! whose pressure is proportional to U. Hence at a fixed microphone and frequency
//!     SPL(2F) − SPL(F)      = 20 log10(2) = +6.0206 dB,
//!     SPL(ρ_s/2) − SPL(ρ_s) = 20 log10(2) = +6.0206 dB    (half the mass, twice the velocity).
//! The absolute level of this model against the exact dipole solution is checked in `oscillating_sphere_radiation`.
//! Tolerance 0.01 dB: the radiation problem is linear in the surface velocity and the body velocity is a closed form of
//! F and m, so the differences are exact up to the solver precision; the geometry and mesh are identical in the runs.

use crate::common::*;

fn radiator(f0: f64, rho_s: f64) -> Project {
    let a = 0.1f64;
    let mut bld = B::new("sphere", "");
    let s = bld.add("body", "Ball", 200.0, 100.0, &[("density", n(rho_s))]);
    bld.set_geom(s, sphere_asset("Ball", [0.0; 3], a));
    let f = bld.add("force", "Shaker", 50.0, 100.0, &[("dir", v3(0.0, 0.0, f0))]);
    bld.con(f, "to", s, "frame");
    let ac = bld.add(
        "wbm_acoustics",
        "Acoustics",
        400.0,
        100.0,
        &[
            ("mode", ch("Radiation of the connected body (rigid or FE solid)")),
            ("mics", Value::Text("0 0 1".into())),
            ("h", n(0.02)),
            ("patches", i(6)),
            ("c", n(343.0)),
            ("rho", n(1.21)),
            ("store_fields", Value::Bool(false)),
        ],
    );
    bld.con(ac, "body", s, "frame");
    let mut p = bld.p;
    p.study.kind = StudyKind::Frequency;
    p.study.gravity = [0.0; 3];
    p.study.f_min = 200.0;
    p.study.f_max = 400.0;
    p.study.n_freq = 2;
    p
}

fn spl(r: &CaseResult) -> Vec<f64> {
    r.spectra
        .iter()
        .find(|s| s.name == "SPL at (0, 0, 1)")
        .unwrap_or_else(|| panic!("spectra: {:?}", r.spectra.iter().map(|s| s.name.clone()).collect::<Vec<_>>()))
        .data
        .clone()
}

#[test]
fn oscillating_sphere_radiation_scaling() {
    let base = spl(&run(&radiator(10.0, 1000.0), 0));
    let double_force = spl(&run(&radiator(20.0, 1000.0), 0));
    let light = spl(&run(&radiator(10.0, 500.0), 0));
    let db = 20.0 * 2f64.log10();
    assert_eq!(base.len(), 2);
    for k in 0..base.len() {
        assert!(base[k].is_finite());
        assert!(
            (double_force[k] - base[k] - db).abs() < 0.01,
            "line {k}: SPL(2F) − SPL(F) = {:.4} dB, expected {db:.4} dB",
            double_force[k] - base[k]
        );
        assert!(
            (light[k] - base[k] - db).abs() < 0.01,
            "line {k}: SPL(ρ/2) − SPL(ρ) = {:.4} dB, expected {db:.4} dB",
            light[k] - base[k]
        );
    }
}
