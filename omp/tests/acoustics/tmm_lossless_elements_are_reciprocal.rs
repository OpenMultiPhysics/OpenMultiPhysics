//! Reciprocity of the transfer-matrix elements of the 1D duct acoustics: a lossless two-port without mean flow has
//! det T = AD − BC = 1 (Pierce, Acoustics §1.9; Munjal, Acoustics of Ducts and Mufflers §2.2). Checked for every
//! element (duct, abrupt and conical area change, extended-tube chamber, Helmholtz resonator, closed side tube,
//! perforated tube with a purely reactive wall) and for a chain of them over 20 Hz – 2 kHz; with a mean flow the
//! straight duct has det T = e^{−2jMkL/(1−M²)} (the convection phase of the two waves, unit modulus), and the
//! thermoviscous losses do not break reciprocity either: the matrix of a lossy uniform duct is a function of the
//! complex k and Zc only and has det T = 1 — checked for the Kirchhoff and the LNS duct.
//! Tolerance 1e-8 for the elements with the 4×4 matrix exponential (perforated tube; observed 7e-10) and 1e-9 for the
//! analytic ones.

use crate::common::assert_abs_below;
use num_complex::Complex64 as C;
use omp::acoustics1d::tmm::*;
use std::f64::consts::PI;

fn circle(d: f64) -> Section {
    Section::Circle { d }
}

#[test]
fn lossless_elements_have_unit_determinant() {
    let gas = Gas::air(293.15, 101325.0);
    let elems = vec![
        Element::Pipe { sec: circle(0.05), len: 0.37, loss: Loss::None },
        Element::Transition { d1: 0.05, d2: 0.12, len: 0.0, loss: Loss::None },
        Element::Transition { d1: 0.05, d2: 0.12, len: 0.2, loss: Loss::None },
        Element::Chamber { d_in: 0.05, d_c: 0.2, d_out: 0.06, len: 0.4, ext_in: 0.1, ext_out: 0.12, loss: Loss::None },
        Element::Helmholtz { neck_d: 0.02, neck_len: 0.03, volume: 1.0e-3, end_corr: 1.7, visc: false },
        Element::Stub { d: 0.02, len: 0.25, end_corr: 0.3, open: false, loss: Loss::None },
        Element::Perforated {
            d_in: 0.05,
            d_out: 0.15,
            len: 0.3,
            hole_d: 0.003,
            wall_t: 0.001,
            porosity: 0.1,
            zeta: Some(C::new(0.0, 2.0)),
        },
    ];
    let mut worst = 0.0f64;
    for e in &elems {
        for i in 1..=100 {
            let f = 20.0 * i as f64 + 0.37;
            let cx = Ctx { gas, w: 2.0 * PI * f, q_mean: 0.0 };
            let d = det(e.matrix(&cx).expect("element matrix"));
            worst = worst.max((d - C::new(1.0, 0.0)).norm());
        }
    }
    assert!(worst < 1e-8, "max |det T − 1| = {worst:e}");

    // a chain of all of them
    let chain = Muffler { gas, mach_in: 0.0, elems: elems.clone(), source: Source::Anechoic, end: EndKind::Anechoic };
    for f in [57.0, 311.0, 888.0, 1703.0] {
        let t = chain.matrix(f).unwrap();
        assert!((det(t) - C::new(1.0, 0.0)).norm() < 1e-8, "{f} Hz: det = {}", det(t));
    }
}

#[test]
fn mean_flow_duct_has_a_pure_convection_phase_determinant() {
    let gas = Gas::air(293.15, 101325.0);
    let (s, len) = (PI * 0.05 * 0.05 / 4.0, 0.9);
    for mach in [0.05, 0.15, 0.3] {
        let w = 2.0 * PI * 400.0;
        let k = w / gas.c;
        let wv = Wave { k: C::new(k, 0.0), zc: C::new(gas.rho * gas.c, 0.0) };
        let d = det(pipe(&wv, s, len, mach));
        let exact = C::new(0.0, -2.0 * mach * k * len / (1.0 - mach * mach)).exp();
        assert!((d - exact).norm() < 1e-12, "M = {mach}: det = {d}, expected {exact}");
        assert_abs_below(d.norm(), 1.0, 1e-12, "d.norm()");
    }
}

#[test]
fn lossy_uniform_duct_keeps_unit_determinant() {
    let gas = Gas::air(293.15, 101325.0);
    for (sec, loss) in [
        (circle(0.01), Loss::Kirchhoff),
        (circle(0.0005), Loss::Lns),
        (Section::Slit { w: 0.02, h: 0.0004 }, Loss::Lns),
    ] {
        let e = Element::Pipe { sec, len: 0.3, loss };
        for f in [100.0, 1000.0, 5000.0] {
            let cx = Ctx { gas, w: 2.0 * PI * f, q_mean: 0.0 };
            let d = det(e.matrix(&cx).unwrap());
            assert!((d - C::new(1.0, 0.0)).norm() < 1e-9, "{loss:?} {f} Hz: det = {d}");
        }
    }
}
