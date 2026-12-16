//! Documentation hooks (`specific_help` and `channel_notes`) for the electrical circuit domain (`el_*`).

/// Per-attribute help overrides for `el_*` circuit components.
pub fn specific_help(kind: &str, key: &str) -> Option<&'static str> {
    Some(match (kind, key) {
        // circuit elements: keys that also exist as generic mechanical keys
        ("el_coupled_inductors", "l1") => {
            "Self inductance L1 of winding 1 (H). The mutual inductance is M = k·√(L1·L2)."
        }
        ("el_transformer", "l1") => {
            "Primary self inductance L1 (H) with the secondary winding open, referred to the primary. The leakage inductance is (1 − k)·L1."
        }
        ("el_transformer", "ratio") => {
            "Turns ratio n = N1/N2 of the primary to the secondary winding: the open-circuit voltage ratio is v1/v2 ≈ n."
        }
        ("el_transformer", "k") => {
            "Coupling factor k in [0, 1): mutual inductance M = k·√(L1·L2); the larger k, the smaller the leakage inductance (1 − k)·L1."
        }
        ("el_ideal_transformer", "ratio") => "Turns ratio n = N1/N2: v1 = n·v2 and i2 = −n·i1.",
        ("el_dab_ctrl", "ratio") => {
            "Turns ratio n = N1/N2 of the transformer between the bridges, used in the power-transfer law I₂ = n·V₁·D·(1 − D)/(2·f·L)."
        }
        ("el_peltier", "k") => {
            "Thermal conductance K (W/K) of the module between the hot and the cold side at zero current."
        }
        ("el_voice_coil", "b") => {
            "Mechanical resistance R_ms (N·s/m) of the suspension and the air load: damping force = R_ms·velocity."
        }
        ("el_diode", "mode") => {
            "Piecewise-linear diode (forward voltage V_f plus slope resistance r_d) or exponential Shockley diode i = I_s·(exp(v / (N·V_T)) − 1) with series resistance, junction capacitances and temperature scaling."
        }
        ("el_diode", "m") => {
            "Grading exponent M of the junction depletion capacitance C_j = C_j0 / (1 − v/V_j)^M (0.5 abrupt junction, 0.33 linearly graded junction)."
        }
        ("el_pattern", "width") => {
            "Number of bits of a pattern word (1..8). The word drives the pins b0 .. b(width − 1)."
        }
        ("el_saturable_inductor", "l0") => {
            "Unsaturated (small-current) inductance L_0 (H) of the smooth L(i) model; the differential inductance falls towards L_∞ for currents above I_sat."
        }
        ("el_saturable_inductor" | "el_solenoid", "material") => {
            "Core material of the B–H core model: a generic built-in B(H) curve, or the table given as Core B(H) curve."
        }
        ("el_saturable_inductor", "alpha") => {
            "Frequency exponent α of the Steinmetz core loss P = k_i·f^α·B^β per unit volume."
        }
        ("el_solenoid", "mass") => {
            "Mass of the plunger (kg) in the built-in mechanics. With the shaft interface wired the Shaft line is the moving mass instead."
        }
        ("el_solenoid", "b") => "Viscous damping of the plunger (N·s/m): damping force = b·velocity.",
        ("el_foc", "mode") => {
            "Speed control (speed PI → torque → current references) or torque control (the reference is the torque)."
        }
        _ => return None,
    })
}

/// Component documentation notes for `el_*` circuit components.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    if super::is_circuit(kind) { Some(super::notes(kind)) } else { None }
}
