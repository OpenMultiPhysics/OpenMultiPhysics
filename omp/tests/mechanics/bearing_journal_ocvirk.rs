//! Hydrodynamic journal bearing (`bearing_journal`, short-bearing film) on the `bearing_journal_rotor` example: a 200 kg
//! rotor in two journal bearings (D = 50 mm, L = 25 mm, c = 50 µm, μ = 0.01 Pa s) at 3000 rpm, W = 981 N each.
//!
//! Expected from Ocvirk's short-bearing theory (Gümbel π-film) at the static equilibrium:
//! * Sommerfeld number S = μ N L D / W (R/c)² = 0.1593 and, from S (L/D)² = (1-ε²)² / (π ε √(π²(1-ε²) + 16ε²)), the
//!   eccentricity ratio ε = 0.6729;
//! * attitude angle atan(π √(1-ε²) / (4ε)) = 40.80°; minimum film c (1 - ε) = 16.35 µm;
//! * friction torque 2π μ ω R³ L / (c √(1-ε²)) + e W sin φ / 2 = 0.2193 N m.
//!
//! The run starts with centred journals; the linearized whirl mode decays at 180 1/s (eigenvalues of the rigid rotor
//! with the film coefficients), so after 0.4 s the transient is below 1e-30. Tolerance 1 % (the film force is
//! integrated with 48 Gauss points, exact to 1e-10; the residual is the step-size error of HHT).

use crate::common::*;

#[test]
fn bearing_journal_ocvirk() {
    let r = run(&demo_id("bearing_journal_rotor"), 0);
    for b in ["JournalA", "JournalB"] {
        let eps = last(&r, b, "eccentricity ratio");
        assert_rel_below(eps, 0.6729, 0.01, &format!("{b}: ε"));
        let phi = last(&r, b, "attitude angle");
        assert_rel_below(phi, 40.80, 0.01, &format!("{b}: attitude"));
        let h = last(&r, b, "min film thickness");
        assert_rel_below(h, 16.35e-6, 0.02, &format!("{b}: h_min"));
        let s = last(&r, b, "Sommerfeld number");
        assert_rel_below(s, 0.1593, 0.01, &format!("{b}: S"));
        let fr = last(&r, b, "radial force Fr");
        assert_rel_below(fr, 981.0, 0.01, &format!("{b}: film force"));
        let tq = last(&r, b, "friction torque");
        assert_rel_below(tq, 0.2193, 0.01, &format!("{b}: friction torque"));
    }
}
