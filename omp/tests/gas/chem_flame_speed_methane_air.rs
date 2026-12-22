//! Laminar flame speed of stoichiometric methane–air at 300 K, 1 atm (Cantera freely propagating flame, GRI-Mech 3.0,
//! mixture-averaged transport), through the `chem_flame` component with the flame-domain width handled by the bridge.
//!
//! Reference: GRI-Mech 3.0 with mixture-averaged transport gives S_L = 0.38 m/s for CH4–air at φ = 1, 300 K, 1 atm (the
//! description of the `chem_flame_speed` example quotes the same), and measured burning velocities of this flame lie
//! at 0.36–0.40 m/s (Law, Combustion Physics, 2006, ch. 7). Run with the fix (flame domain widened until the end
//! gradients are small) the bridge gives 0.3808 m/s; the old fixed 3 cm domain could leave non-zero gradients at its
//! boundaries and bias the speed. The accepted band is 0.38 m/s ± 1 % (observed +0.2 %, inside the
//! measured spread 0.36–0.40 m/s), and the one-point sweep sits at φ = 1.
//!
//! Run: one flame, about 6 s in release mode.

use crate::common::*;

#[test]
fn stoichiometric_methane_air_flame_speed() {
    if !crate::require_cantera() {
        return;
    }
    let mut p = demo_id("chem_flame_speed");
    p.components.retain(|c| c.name == "CH4-air");
    p.connections.clear();
    for c in p.components.iter_mut() {
        c.params.insert("phi_a".into(), n(1.0));
        c.params.insert("phi_b".into(), n(1.0));
        c.params.insert("n".into(), i(2));
    }
    let r = run(&p, 0);
    let sl = metric(&r, "CH4-air", "S_L,max");
    measure("flame_speed_vs_gri_mech", sl, 0.38);
    // Observed 0.3808 m/s (+0.2 % from the GRI-Mech value 0.38); 1 % = ±0.0038 m/s, inside the measured spread.
    assert!(rel(sl, 0.38) < 0.01, "flame speed {sl} m/s vs 0.38 m/s of CH4–air at φ = 1 (GRI-Mech 3.0, 1 %)");
    let phi = metric(&r, "CH4-air", "φ at S_L,max");
    assert!((phi - 1.0).abs() < 1e-9, "φ of the sweep point {phi}");
}
