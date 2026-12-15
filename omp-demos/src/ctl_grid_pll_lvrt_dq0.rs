#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Three-phase grid synchronization and Low-Voltage Ride-Through (LVRT) sag using E2 grid control blocks:
/// `ctl_grid_fault` (60 Hz, V_peak = 325.27 V, 50% voltage sag for t in [0.10, 0.20] s) wired to
/// `ctl_pll` (SRF-PLL with normalized phase detector) and `ctl_dq0` (amplitude-invariant abc -> dq0
/// driven by PLL | theta). The rotating-frame direct voltage v_d drives an electrical DC-bus voltage
/// monitor (Vbus -> Rload = 10 ohm -> GND) via `ctl_actuator`.
///
/// Analytic check:
/// - Nominal (pre-fault t ≈ 0.09 s and post-fault t ≈ 0.29 s): PLL locks to f = 60.00 Hz,
///   Park | out1 (v_d) = 325.27 V, Park | out2 (v_q) = 0.0 V, Park | out3 (v_0) = 0.0 V,
///   and load current Vbus | current ≈ 32.53 A.
/// - During 50% LVRT sag (t in [0.10, 0.20] s): PLL holds f = 60.00 Hz (normalized detector keeps
///   loop bandwidth invariant), Park | out1 (v_d) drops to 0.5 * 325.27 = 162.635 V,
///   Park | out2 (v_q) ≈ 0.0 V, and load current drops to ≈ 16.26 A.
pub fn build() -> Project {
    let mut b = B::new(
        "Three-phase grid SRF-PLL and dq0 transform under LVRT voltage sag",
        "Three-phase grid synchronization and Low-Voltage Ride-Through (LVRT) voltage sag analysis using the E2 grid-control blocks. \
         A programmable Grid Fault generator (Grid) produces a balanced 60 Hz, 230 V_rms (V_peak = 325.27 V) three-phase voltage with a 20 deg initial phase offset and applies a 50% positive-sequence LVRT voltage sag (v_rem = 0.5) on t in [0.10, 0.20] s. \
         A Synchronous Reference Frame Phase-Locked Loop (PLL, K_p = 180 rad/(s·pu), K_i = 16000 rad/(s^2·pu), normalized phase error, ω_n = 126.5 rad/s, ζ = 0.71) tracks electrical phase θ and frequency f from (v_a, v_b, v_c). \
         An amplitude-invariant Clarke-Park block (Park, abc -> dq0) rotates the three-phase grid voltages using PLL | theta to extract (v_d, v_q, v_0). \
         The direct-axis voltage v_d drives a DC-link voltage monitor source (Vbus) feeding a 10 ohm load (Rload) to ground via a Signal Actuator (VdAct). \
         Analytic check: starting from θ_0 = 0 rad against a 20 deg grid phase offset, the PLL locks within ~45 ms to f = 60.00 Hz with Park | out1 (v_d) = 325.27 V and Park | out2 (v_q) ≈ 0 V (Vbus current 32.53 A). During the 50% LVRT sag (t in [0.10, 0.20] s), voltage normalization preserves PLL lock at 60.00 Hz while v_d steps cleanly to 162.635 V (Vbus current 16.26 A) with v_q ≈ 0 V and v_0 = 0 V, then recovers to 325.27 V after fault clearing at t = 0.20 s.",
    );
    b.note(
        60.0,
        20.0,
        "Grid generates 60 Hz 3-phase voltages with a 50% LVRT sag on t = 0.10–0.20 s. PLL tracks electrical angle θ and feeds Park (abc -> dq0); v_d drives Vbus across the 10 ohm load.",
    );

    // ------------------------------------------------------------------ control lane (3-phase grid + PLL + dq0)
    let grid = b.add(
        "ctl_grid_fault",
        "Grid",
        100.0,
        140.0,
        &[
            ("v_peak", n(325.27)),
            ("freq", n(60.0)),
            ("phase0_deg", n(20.0)),
            ("t_fault", n(0.10)),
            ("t_clear", n(0.20)),
            ("v_rem", n(0.5)),
            ("v_neg", n(0.0)),
            ("phase_jump_deg", n(0.0)),
        ],
    );
    let pll = b.add(
        "ctl_pll",
        "PLL",
        340.0,
        80.0,
        &[
            ("f_nom", n(60.0)),
            ("kp", n(180.0)),
            ("ki", n(16000.0)),
            ("normalize", yes()),
            ("v_min", n(1e-3)),
            ("f_min", n(40.0)),
            ("f_max", n(80.0)),
            ("theta0", n(0.0)),
        ],
    );
    let park = b.add(
        "ctl_dq0",
        "Park",
        560.0,
        160.0,
        &[("mode", ch("abc -> dq0")), ("scaling", ch("Amplitude-invariant"))],
    );
    let vd_act = b.add(
        "ctl_actuator",
        "VdAct",
        780.0,
        160.0,
        &[
            ("target", txt("Vbus | dc")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("u_min", n(0.0)),
            ("u_max", n(600.0)),
        ],
    );

    b.con(grid, "va", pll, "va");
    b.con(grid, "vb", pll, "vb");
    b.con(grid, "vc", pll, "vc");
    b.con(grid, "va", park, "in1");
    b.con(grid, "vb", park, "in2");
    b.con(grid, "vc", park, "in3");
    b.con(pll, "theta", park, "theta");
    b.con(park, "out1", vd_act, "in");

    // ------------------------------------------------------------------ electrical lane (DC-bus voltage monitor)
    let vbus = b.add("el_vsource", "Vbus", 340.0, 340.0, &[("dc", n(325.27))]);
    let rload = b.add("el_resistor", "Rload", 560.0, 340.0, &[("r", n(10.0))]);
    let gnd = b.add("el_ground", "GND", 450.0, 460.0, &[]);

    b.con(vbus, "p", rload, "p");
    b.con(rload, "n", gnd, "p");
    b.con(vbus, "n", gnd, "p");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.30;
    s.dt = 1e-4;
    s.out_dt = 1e-3;
    s.gravity = [0.0; 3];
    b.p
}
