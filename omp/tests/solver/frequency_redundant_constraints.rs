//! Redundant constraints in the frequency-domain and modal studies: a steel bar of linear tetrahedra on
//! three symmetry rollers (x = 0, y = 0, z = 0; one constraint row per node and axis) under a harmonic
//! traction on its end x = L, once as it is and once with the x = 0 and y = 0 rollers applied twice.
//! The duplicated rows make the linearized matrix singular at every frequency (before: "the linearized
//! system is singular") and the shifted eigenproblem singular; they are left out, so both models give
//! the same frequency response and the same modes. The response peaks near the first axial mode of the
//! fixed-free bar, f = c/(4L) with c = √(E/ρ) (the roller faces let the section contract, so the bar is
//! in uniaxial stress).

use crate::common::*;

const L: f64 = 1.0;
const W: f64 = 0.2;

fn bar(size: f64, twice: bool) -> Project {
    let mut bld = B::new("bar", "");
    let blk = bld.add(
        "fe_solid",
        "Bar",
        300.0,
        160.0,
        &[
            ("element", ch("Tetra 4 (corotational)")),
            ("size", n(size)),
            ("min_size", n(size)),
            ("E", n(2e11)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("beta", n(0.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        blk,
        solid_box(
            [0.0; 3],
            [L, W, W],
            vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                plane_area("x1", [L, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
        ),
    );
    let mut list = vec![("x0", "cx", "Roller x0"), ("y0", "cy", "Roller y0"), ("z0", "cz", "Roller z0")];
    if twice {
        list.extend([("x0", "cx", "Roller x0 again"), ("y0", "cy", "Roller y0 again")]);
    }
    for (k, (area, mask, name)) in list.into_iter().enumerate() {
        let prm: Vec<(&str, Value)> =
            ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(*c == mask))).collect();
        let s = bld.add("fixed_support", name, 100.0, 80.0 + 80.0 * k as f32, &prm);
        bld.con(s, "to", blk, area);
    }
    let p = bld.add("pressure", "Traction", 500.0, 160.0, &[("p", n(-1e5)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(p, "surface", blk, "x1");
    let mut prj = bld.p;
    prj.study.gravity = [0.0; 3];
    prj
}

#[test]
fn frequency_redundant_constraints() {
    // frequency response of the end displacement
    let c = (2e11f64 / 7800.0).sqrt();
    let f1 = c / (4.0 * L);
    let response = |twice: bool| {
        let mut p = bar(0.05, twice);
        p.study.kind = StudyKind::Frequency;
        p.study.f_min = 0.2 * f1;
        p.study.f_max = 1.5 * f1;
        p.study.n_freq = 60;
        p.study.loss_factor = 0.02;
        let r = run(&p, 0);
        r.spectra
            .iter()
            .find(|s| s.comp == "Bar" && s.name == "x1 mean displacement x amplitude")
            .expect("end displacement spectrum")
            .clone()
    };
    let (a, b2) = (response(false), response(true));
    assert_eq!(a.data.len(), b2.data.len());
    for (k, (x, y)) in a.data.iter().zip(&b2.data).enumerate() {
        assert!(rel(*y, *x) < 1e-8, "{} Hz: {y:e} with the duplicated rollers vs {x:e}", a.freq[k]);
    }
    let (kmax, _) = a.data.iter().enumerate().fold((0, 0.0), |m, (i, v)| if *v > m.1 { (i, *v) } else { m });
    // the bar has no material damping (Rayleigh β = 0; the part default of 1e-4 s would be a damping ratio of
    // π·f·β = 0.4 at this frequency and move the flattened maximum to 0.79·f1): the peak is the first axial mode,
    // within the spacing of the 60 frequency samples (28 Hz) of c/(4L) (modal study of the same mesh: 0.3 % below)
    assert!(rel(a.freq[kmax], f1) < 0.06, "peak at {} Hz, c/(4L) = {f1} Hz", a.freq[kmax]);

    // modes: dense solution (small model) and Krylov-Schur (more than 2000 coordinates)
    for size in [0.05, 0.035] {
        let modes = |twice: bool| {
            let mut p = bar(size, twice);
            p.study.kind = StudyKind::Modal;
            p.study.n_modes = 6;
            let r = run(&p, 0);
            assert!(r.modes.len() >= 6, "{} modes", r.modes.len());
            r.modes.iter().map(|m| m.freq).collect::<Vec<f64>>()
        };
        let (fa, fb) = (modes(false), modes(true));
        for (x, y) in fa.iter().zip(&fb) {
            assert!(rel(*y, *x) < 1e-6, "size {size}: mode at {y} Hz with the duplicated rollers vs {x} Hz");
        }
    }
}
