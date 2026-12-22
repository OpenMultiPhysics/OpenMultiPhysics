//! Perforated inner tube in a closed concentric cavity (Sullivan & Crocker), integrated with an exact matrix
//! exponential of the coupled inner-duct / cavity equations
//!     p' = −jωρ Q/S,   Q1' = −jωS1 p1/(ρc²) − P (p1 − p2)/Zw,   Q2' = −jωS2 p2/(ρc²) + P (p1 − p2)/Zw.
//! Limits and invariants checked (air, 20 °C, 50 mm tube in a 150 mm shell, 0.3 m):
//! * rigid wall (Zw → ∞, ζ = 10⁶): the element is the plain 50 mm duct: |T − T_duct| < 1e-4 relative to |T|;
//! * the full model with the plate impedance ζ = (0.006 + jk(t_w + 0.75 d_h))/σ is passive: with anechoic ends the
//!   transmission loss is ≥ 0 at every frequency (power is only absorbed or reflected) and positive somewhere;
//! * every wall is reciprocal, det T = 1 (also a resistive one: reciprocity is not lossless-ness);
//! * a purely reactive wall (ζ imaginary) conserves energy: with the transmission and reflection coefficients
//!   t = 2/(A + B/Z0 + Z0 C + D), r = (A + B/Z0 − Z0 C − D)/(A + B/Z0 + Z0 C + D) between matched ducts,
//!   |t|² + |r|² = 1 to 1e-8, while a resistive wall (ζ real) absorbs: |t|² + |r|² = 0.66 / 0.37 / 0.22 / 0.13
//!   at 90 / 410 / 777 / 1500 Hz for ζ = 2;
//! * the closed-cavity resonance condition kL = nπ of an uncoupled cavity does not produce NaN (frequency nudge) and
//!   the element stays reciprocal there (det T = 1 to 1e-6).

use crate::common::measure;
use num_complex::Complex64 as C;
use omp::acoustics1d::tmm::*;
use std::f64::consts::PI;

fn gas() -> Gas {
    Gas::air(293.15, 101325.0)
}

fn perf(zeta: Option<C>) -> Element {
    Element::Perforated { d_in: 0.05, d_out: 0.15, len: 0.3, hole_d: 0.003, wall_t: 0.001, porosity: 0.1, zeta }
}

fn duct(len: f64) -> Element {
    Element::Pipe { sec: Section::Circle { d: 0.05 }, len, loss: Loss::None }
}

#[test]
fn rigid_wall_limit_is_the_plain_duct() {
    let g = gas();
    for f in [150.0, 700.0, 1900.0] {
        let cx = Ctx { gas: g, w: 2.0 * PI * f, q_mean: 0.0 };
        let t = perf(Some(C::new(1.0e6, 0.0))).matrix(&cx).unwrap();
        let tp = duct(0.3).matrix(&cx).unwrap();
        let scale = [
            t[0].norm(),
            t[3].norm(),
            t[1].norm() / (g.rho * g.c / (PI * 0.05 * 0.05 / 4.0)),
            t[2].norm() * (g.rho * g.c / (PI * 0.05 * 0.05 / 4.0)),
        ]
        .iter()
        .cloned()
        .fold(0.0, f64::max);
        for i in 0..4 {
            let sc = if i == 1 {
                g.rho * g.c / (PI * 0.05 * 0.05 / 4.0)
            } else if i == 2 {
                1.0 / (g.rho * g.c / (PI * 0.05 * 0.05 / 4.0))
            } else {
                1.0
            };
            assert!((t[i] - tp[i]).norm() / sc / scale < 1e-4, "{f} Hz, element {i}: {} vs {}", t[i], tp[i]);
        }
    }
}

#[test]
fn plate_impedance_model_is_passive() {
    let g = gas();
    let m = Muffler {
        gas: g,
        mach_in: 0.0,
        elems: vec![duct(0.2), perf(None), duct(0.2)],
        source: Source::Anechoic,
        end: EndKind::Anechoic,
    };
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 1..=300 {
        let f = 7.3 * i as f64;
        let tl = m.response(f).unwrap().tl;
        lo = lo.min(tl);
        hi = hi.max(tl);
    }
    assert!(lo > -1e-6, "a passive element must not amplify: min TL = {lo} dB");
    assert!(hi > 3.0, "the perforated resonator attenuates: max TL = {hi} dB");
}

#[test]
fn reactive_wall_is_lossless_and_resistive_wall_is_not() {
    let g = gas();
    let z0 = g.rho * g.c / (PI * 0.05 * 0.05 / 4.0);
    // power fraction |t|² + |r|² leaving the element toward both matched ducts: 1 when nothing is absorbed
    let kept = |zeta: C, f: f64| {
        let cx = Ctx { gas: g, w: 2.0 * PI * f, q_mean: 0.0 };
        let t = perf(Some(zeta)).matrix(&cx).unwrap();
        let den = t[0] + t[1] / z0 + z0 * t[2] + t[3];
        let tr = C::new(2.0, 0.0) / den;
        let rf = (t[0] + t[1] / z0 - z0 * t[2] - t[3]) / den;
        (tr.norm_sqr() + rf.norm_sqr(), det(t))
    };
    for f in [90.0, 410.0, 777.0, 1500.0] {
        let (e_react, d_react) = kept(C::new(0.0, 2.0), f);
        assert!((d_react - C::new(1.0, 0.0)).norm() < 1e-8, "{f} Hz: det (reactive) = {d_react}");
        assert!((e_react - 1.0).abs() < 1e-8, "{f} Hz: reactive wall |t|² + |r|² = {e_react}");
        let (e_res, d_res) = kept(C::new(2.0, 0.0), f);
        assert!(
            (d_res - C::new(1.0, 0.0)).norm() < 1e-8,
            "{f} Hz: a resistive wall is still reciprocal, det = {d_res}"
        );
        assert!(e_res < 0.7, "{f} Hz: resistive wall |t|² + |r|² = {e_res} (absorbs)");
    }
    // resistive wall: passive and attenuating
    let m = Muffler {
        gas: g,
        mach_in: 0.0,
        elems: vec![duct(0.2), perf(Some(C::new(2.0, 0.0))), duct(0.2)],
        source: Source::Anechoic,
        end: EndKind::Anechoic,
    };
    let tl: Vec<f64> = (1..=100).map(|i| m.response(15.7 * i as f64).unwrap().tl).collect();
    assert!(tl.iter().all(|t| *t > -1e-6) && tl.iter().cloned().fold(0.0, f64::max) > 1.0);
}

#[test]
fn uncoupled_cavity_resonance_does_not_break_the_element() {
    // k L = π for the 0.3 m cavity at f = c/(2L) = 572 Hz: the cavity pressure at the entry is not determined by the
    // closed-end conditions of an uncoupled cavity; the element must stay finite there
    let g = gas();
    let f = g.c / (2.0 * 0.3);
    let cx = Ctx { gas: g, w: 2.0 * PI * f, q_mean: 0.0 };
    let t = perf(Some(C::new(1.0e9, 0.0))).matrix(&cx);
    match t {
        Ok(t) => {
            assert!(t.iter().all(|x| x.re.is_finite() && x.im.is_finite()));
            // the element stays reciprocal at the singular frequency (det T = 1; 1e-6 allows for the conditioning of
            // the nearly singular cavity equations, 1e-8 holds away from it)
            let d = det(t);
            assert!((d - C::new(1.0, 0.0)).norm() < 1e-6, "det T = {d} at the cavity resonance {f} Hz");

            // With ζ = 1e9 the wall is rigid, so the element is the plain 50 mm duct there too; a finite but wrong
            // matrix (for example from the frequency nudge) would pass the finiteness and det checks above. The
            // elements are compared on the impedance scale of the tube, ‖T_ij - T_duct,ij‖ / scale < 1e-3.
            let z0 = g.rho * g.c / (PI * 0.05 * 0.05 / 4.0);
            let tp = duct(0.3).matrix(&cx).unwrap();
            let sc = [1.0, z0, 1.0 / z0, 1.0];
            let worst = (0..4).map(|i| (t[i] - tp[i]).norm() / sc[i]).fold(0.0_f64, f64::max);
            measure("perforated_resonance_vs_plain_duct", worst, 0.0);
            // observed 1.2e-8 (the 1e9 Pa s/m impedance of the wall is not infinite): 1e-7
            assert!(worst < 1e-7, "rigid-wall element at the cavity resonance deviates from the duct by {worst:.3e}");

            // Continuity: T(f) lies within the change a plain duct has over ±0.1 Hz (k L changes by 5.5e-4 rad, so
            // every entry on the tube impedance scale moves by at most that, 5.5e-4 for the 0.3 m tube; observed
            // 5.49e-4); 5.6e-4 leaves 2 % for the rest.
            for df in [-0.1, 0.1] {
                let cxn = Ctx { gas: g, w: 2.0 * PI * (f + df), q_mean: 0.0 };
                let tn = perf(Some(C::new(1.0e9, 0.0))).matrix(&cxn).unwrap();
                let jump = (0..4).map(|i| (t[i] - tn[i]).norm() / sc[i]).fold(0.0_f64, f64::max);
                measure("perforated_resonance_jump_per_0p1hz", jump, 0.0);
                assert!(jump < 5.6e-4, "T jumps by {jump:.3e} between {f} Hz and {} Hz", f + df);
            }
        }
        Err(e) => panic!("{e}"),
    }
}
