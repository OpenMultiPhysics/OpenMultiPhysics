//! Bolt pretension section (two RBE3 references on the faces of a cut, force motor then locked length) against the
//! joint diagram of a preloaded bolted joint.
//!
//! The model is the example `fea_bolt_pretension`: a 10 × 10 mm × 0.1 m steel shank (k_b = E A / L = 210 MN/m) cut at
//! mid-length, the clamped members a spring k_c = 4 k_b under the plate held by the nut half. Pretension 10 kN, locked
//! at 0.15 s, then an external separating force of 5 kN on the plate (0.2 s to 0.3 s). With Φ = k_b/(k_b + k_c) = 0.2:
//! * before the external load (0.19 s): bolt force F_pre = 10 kN, member spring compressed by 10 kN;
//! * at the end (0.4 s): bolt force F_pre + Φ F_ext = 11 kN, member force F_pre − (1 − Φ) F_ext = 6 kN.
//!
//! Tolerance 3 %: the solid shank is slightly stiffer than E A / L (its clamped base restrains the Poisson contraction),
//! which moves Φ by about 1 %, and the quasi-static ramps leave small vibrations (implicit Euler damps them).

use crate::common::*;

#[test]
fn bolt_pretension_joint_diagram() {
    let p = demo_id("fea_bolt_pretension");
    let r = run(&p, 0);
    let t = r.time.clone();
    let fb = channel(&r, "Pretension", "bolt force");
    let i = index_at_time(&t, 0.19);
    assert!(rel(fb[i], 1e4) < 0.03, "bolt force after locking {}", fb[i]);
    let fb_end = last(&r, "Pretension", "bolt force");
    assert!(rel(fb_end, 1.1e4) < 0.03, "bolt force under the external load {fb_end}");
    // the member spring is compressed: positive force (a stretched spring reports a negative force)
    let fm_end = last(&r, "Members", "force");
    assert!(rel(fm_end, 6e3) < 0.03, "member force {fm_end}");
}
