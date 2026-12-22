//! Acoustics (WBM) radiation from a flexible FE Solid Part: a free, very stiff FE box shaken by a
//! harmonic force in the frequency-domain study moves as a rigid body, so the sound it radiates
//! (from its surface node velocities) matches that of a rigid box of the same size and mass
//! under the same force (from its body velocity). The SPL spectra are compared at two microphones. The difference
//! left is the elastic motion of the box at E = 1e12 Pa (relative size (f / f1)^2 <= 1.4e-5 at 300 Hz, with the first
//! elastic mode f1 about sqrt(E / rho) / 2L = 79 kHz) and the surface-velocity path of the radiation: 1.7e-5 dB
//! observed, so the bound is 4e-5 dB.

use crate::common::*;

fn model(flexible: bool) -> Project {
    let (a, rho) = (0.2f64, 1000.0f64);
    let mut bld = B::new("radiator", "");
    let part = if flexible {
        let id = bld.add(
            "fe_solid",
            "Box",
            200.0,
            100.0,
            &[
                ("element", ch("Hexa 8 (corotational)")),
                ("size", n(0.05)),
                ("min_size", n(0.05)),
                ("E", n(1e12)),
                ("nu", n(0.3)),
                ("rho", n(rho)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(id, solid_box([-a / 2.0; 3], [a / 2.0; 3], vec![all_area("all")]));
        (id, "all")
    } else {
        let id = bld.add("body", "Box", 200.0, 100.0, &[("density", n(rho))]);
        bld.set_geom(id, box_asset("Box", [0.0; 3], [a, a, a], [0.0; 3]));
        (id, "frame")
    };
    let f = bld.add("force", "Shaker", 50.0, 100.0, &[("dir", v3(0.0, 0.0, 10.0))]);
    bld.con(f, "to", part.0, part.1);
    let ac = bld.add(
        "wbm_acoustics",
        "Acoustics",
        400.0,
        100.0,
        &[
            ("mode", ch("Radiation of the connected body (rigid or FE solid)")),
            ("mics", Value::Text("0 0 1; 0.6 0 0.8".into())),
            ("h", n(0.04)),
            ("patches", i(2)),
            ("store_fields", Value::Bool(false)),
        ],
    );
    bld.con(ac, "body", part.0, part.1);
    let mut p = bld.p;
    p.study.kind = StudyKind::Frequency;
    p.study.gravity = [0.0; 3];
    p.study.f_min = 100.0;
    p.study.f_max = 300.0;
    p.study.n_freq = 3;
    p
}

#[test]
fn flexible_radiation_matches_rigid() {
    let rr = run(&model(false), 0);
    let rf = run(&model(true), 0);
    let spl = |r: &CaseResult, mic: &str| {
        r.spectra
            .iter()
            .find(|s| s.name == format!("SPL at ({mic})"))
            .unwrap_or_else(|| panic!("{:?}", r.log))
            .data
            .clone()
    };
    let mut worst = 0.0_f64;
    for mic in ["0, 0, 1", "0.6, 0, 0.8"] {
        let (a, b2) = (spl(&rr, mic), spl(&rf, mic));
        assert_eq!(a.len(), 3, "three frequencies expected");
        assert_eq!(a.len(), b2.len());
        for (x, y) in a.iter().zip(&b2) {
            assert!(x.is_finite() && y.is_finite(), "mic ({mic}): rigid {x} dB, flexible {y} dB not finite");
            worst = worst.max((x - y).abs());
        }
    }
    measure("max_spl_difference_db", worst, 0.0);
    assert!(worst <= 4e-5, "rigid and flexible radiation differ by {worst} dB (bound 4e-5 dB)");
}
