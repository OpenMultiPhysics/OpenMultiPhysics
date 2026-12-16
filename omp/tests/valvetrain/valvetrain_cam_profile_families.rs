//! Generated cam profiles: lift, position of the nose, symmetry, closure at the base circle and consistency of the
//! tabulated velocity and acceleration with the finite differences of the lift, for every lobe family.

use omp::valvetrain::cam::{Family, Lobe, Profile};
use std::f64::consts::PI;

fn lobe(family: Family) -> Lobe {
    Lobe {
        family,
        lift: 0.008,
        nose: PI,
        dur_open: 1.0,
        dur_close: 1.0,
        ramp_h: 0.0002,
        ramp_dur: 0.2,
        nose_acc: 4.0,
        n: 1,
    }
}

#[test]
fn lobe_families_are_closed_symmetric_and_consistent() {
    for family in [Family::Poly345, Family::Poly4567, Family::Polydyne, Family::Cycloidal, Family::Harmonic] {
        let l = lobe(family);
        assert!(l.problems().is_empty(), "{family:?}: {:?}", l.problems());
        let p = Profile::from_lobe(&l);
        let s = p.stats();
        // the peak lift is the lobe lift at the nose
        assert!((s.h_max - l.lift).abs() < 2e-3 * l.lift, "{family:?}: peak lift {} m", s.h_max);
        assert!((s.phi_h_max - PI).abs() < 0.02, "{family:?}: nose at {} rad", s.phi_h_max);
        assert!(s.h_min.abs() < 1e-9, "{family:?}: base circle {}", s.h_min);
        // equal flanks: symmetric about the nose
        for d in [0.2, 0.5, 0.9] {
            let (a, b) = (p.eval(PI - d)[0], p.eval(PI + d)[0]);
            assert!((a - b).abs() < 1e-6 * l.lift.max(1e-3), "{family:?}: h({}) = {a}, h({}) = {b}", PI - d, PI + d);
        }
        // zero lift outside the lobe, exactly
        for phi in [0.1, 1.0, 2.0 * PI - 0.1] {
            assert!(p.eval(phi)[0].abs() < 1e-12, "{family:?}: lift {} at {phi}", p.eval(phi)[0]);
        }
        // tabulated derivatives against finite differences of the lift
        let hstep = 1e-4;
        for phi in [PI - 0.65, PI - 0.4, PI - 0.1, PI + 0.3, PI + 0.55] {
            let fd_v = (p.eval(phi + hstep)[0] - p.eval(phi - hstep)[0]) / (2.0 * hstep);
            let fd_a = (p.eval(phi + hstep)[1] - p.eval(phi - hstep)[1]) / (2.0 * hstep);
            assert!(
                (fd_v - p.eval(phi)[1]).abs() < 2e-3 * s.v_max,
                "{family:?}: velocity at {phi}: {} against {fd_v}",
                p.eval(phi)[1]
            );
            assert!(
                (fd_a - p.eval(phi)[2]).abs() < 5e-3 * s.a_max.max(-s.a_min),
                "{family:?}: acceleration at {phi}: {} against {fd_a}",
                p.eval(phi)[2]
            );
        }
        // the cam decelerates the follower just before the nose: negative acceleration there
        assert!(p.eval(PI - 0.05)[2] < 0.0, "{family:?}: acceleration at the nose");
    }
}

#[test]
fn invalid_lobes_are_reported() {
    // flanks longer than half the angle between two lobes (two lobes per revolution: 90°)
    let mut l = lobe(Family::Cycloidal);
    l.n = 2;
    l.dur_open = 1.6;
    assert!(!l.problems().is_empty(), "a 92° flank of a two-lobe cam must be rejected");
    // a ramp that is as long as the flank, a ramp higher than the lift
    let mut l = lobe(Family::Polydyne);
    l.ramp_dur = 1.0;
    assert!(!l.problems().is_empty(), "a ramp as long as the flank must be rejected");
    let mut l = lobe(Family::Polydyne);
    l.ramp_h = 0.01;
    assert!(!l.problems().is_empty(), "a ramp above the lift must be rejected");
    assert!(lobe(Family::Polydyne).problems().is_empty());
}
