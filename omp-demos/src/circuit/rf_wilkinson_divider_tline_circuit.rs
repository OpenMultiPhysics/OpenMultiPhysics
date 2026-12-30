//! 2.4 GHz RF transmission-line and microwave network suite: Wilkinson 3-port power divider,
//! 2D FEM coaxial cross-section RLGC extraction (TLP), and transient Schottky rectifier co-sim.
use crate::prelude::*;

/// 2.4 GHz RF transmission-line and microwave network model (`rf_tline`) wired to an RF source
/// (`el_vsource`) and ground reference (`el_ground`) on `port1`.
///
/// Analytic & textbook checks (Pozar 2011, Ch. 2 & §7.3; Paul 2008):
/// - **Case 0 — Wilkinson 3-port power divider (`f_0 = 2.4 GHz`, `Z_0 = 50 Ohm`, quarter-wave
///   arms `Z_arm = sqrt(2) Z_0 = 70.71 Ohm`, isolation resistor `R = 2 Z_0 = 100 Ohm`, swept
///   `1.0–4.0 GHz` with 31 points hitting `2.400 GHz` exactly):** at design frequency $f_0$,
///   equal power split $|S_{21}| = |S_{31}| = -3.010\text{ dB}$, port match $|S_{11}| < -30\text{ dB}$,
///   and output isolation $|S_{23}| < -30\text{ dB}$.
/// - **Case 1 — Coaxial cable 2D FEM cross-section parameter extraction (TLP,
///   `r_in = 0.65 mm`, `r_out = 2.20 mm`, PTFE `eps_r = 2.2`, `tan delta = 0.001`, copper
///   `sigma = 5.8e7 S/m`):** analytic lossless TEM impedance
///   $Z_0 = \frac{\eta_0}{2\pi\sqrt{\varepsilon_r}}\ln(r_o/r_i) = 49.29\text{ }\Omega$
///   (2D FEM extracts $Z_0 \approx 49.5\text{ }\Omega$, $\varepsilon_{\text{eff}} = 2.20$,
///   $C' = 100.4\text{ pF/m}$, $L' = 243.9\text{ nH/m}$).
/// - **Case 2 — Transient RF Schottky rectifier co-simulation (`2.4 GHz`, `V_s = 2.0 V`,
///   `R_s = 50 Ohm`, `50 mm` Bergeron transmission line coupled to a nonlinear Schottky diode +
///   `R_L = 100 Ohm` / `C_L = 10 pF` filter):** rectifies the 2.4 GHz carrier into a positive
///   filtered DC output voltage with strict transient energy conservation.
pub fn build() -> Project {
    let mut b = B::new(
        "RF transmission line - Wilkinson divider, 2D FEM coaxial TLP and rectifier co-simulation",
        "2.4 GHz RF transmission-line and microwave multi-port network suite wired to a sinusoidal \
RF source (2 V) and ground reference on port1. Compares three cases: (0) a matched 50-Ohm \
Wilkinson 3-port power divider swept across 1–4 GHz (exact sample at 2.4 GHz); (1) 2D \
cross-section finite-element RLGC parameter extraction (TLP) for a PTFE coaxial cable \
(r_in = 0.65 mm, r_out = 2.20 mm, eps_r = 2.2, tan delta = 0.001, copper sigma = 5.8e7 S/m); \
and (2) time-domain Bergeron transmission-line co-simulation driving a nonlinear Schottky diode \
rectifier with a 100 Ohm / 10 pF RC smoothing filter. Analytic checks (Pozar 2011; Paul 2008): \
Case 0 exact Wilkinson split |S21| = |S31| = -3.01 dB, |S11| < -30 dB, and isolation \
|S23| < -30 dB at 2.4 GHz; Case 1 coaxial Z_0 ≈ 49.5 Ohm (analytic 49.29 Ohm), eps_eff = 2.20, \
C' = 100.4 pF/m, L' = 243.9 nH/m; Case 2 steady rectified DC voltage with low ripple and discrete \
energy balance verification.",
    );

    let vsrc = b.add(
        "el_vsource",
        "RFSource",
        150.0,
        200.0,
        &[("wave", ch("Sine")), ("amp", n(2.0)), ("freq", n(2.4e9)), ("ac_mag", n(2.0))],
    );
    let tl = b.add(
        "rf_tline",
        "TLineNetwork",
        390.0,
        200.0,
        &[
            ("mode", Value::Param("mode".into())),
            ("cross_section", ch("Coaxial (2D FEM)")),
            ("load_kind", Value::Param("load_kind".into())),
            ("freq_hz", n(2.4e9)),
            ("f_start", n(1.0e9)),
            ("f_stop", n(4.0e9)),
            ("n_freq", i(31)),
            ("z0_ohm", n(50.0)),
            ("length_m", n(0.05)),
            ("eps_r", n(2.2)),
            ("tan_delta", n(0.001)),
            ("sigma_cond", n(5.8e7)),
            ("r_inner", n(0.00065)),
            ("r_outer", n(0.00220)),
            ("r_source_ohm", n(50.0)),
            ("r_load_ohm", n(100.0)),
            ("c_load_f", n(10.0e-12)),
            ("v_source_v", n(2.0)),
            ("t_end_s", n(4.0e-9)),
            ("export_spice", no()),
        ],
    );
    if let Some(c) = b.p.comp_mut(tl) {
        c.size = Some([150.0, 82.0]);
    }
    let gnd = b.add("el_ground", "RefGnd", 390.0, 340.0, &[]);

    b.con(vsrc, "p", tl, "port1");
    b.con(gnd, "p", tl, "port1");

    b.note(
        60.0,
        35.0,
        "2.4 GHz RF TLine: Case 0 Wilkinson (|S21| = -3.01 dB, |S11|,|S23| < -30 dB); Case 1 2D FEM coax (Z0 ≈ 49.5 Ohm, eps_eff = 2.2); Case 2 Schottky rectifier.",
    );

    b.p.cases.cases = vec![
        Case::new("Wilkinson 3-port power divider (2.4 GHz)"),
        Case::new("Coaxial cable 2D FEM RLGC & Z0 extraction (TLP)"),
        Case::new("Transient Schottky rectifier co-simulation (Bergeron + RC)"),
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "mode".into(),
            description: "RF transmission-line analysis mode".into(),
            options: vec![
                "Cross-Section Parameters (TLP)".into(),
                "1D Frequency-Domain Line (TL)".into(),
                "1D Transient Bergeron (TLT)".into(),
                "1D Transient FDTD (TLT)".into(),
                "Wilkinson 3-Port Divider".into(),
                "Branch-Line 90-deg Coupler".into(),
                "Quarter-Wave Transformer".into(),
                "Transient Rectifier Co-Sim".into(),
            ],
            values: vec![
                "Wilkinson 3-Port Divider".into(),
                "Cross-Section Parameters (TLP)".into(),
                "Transient Rectifier Co-Sim".into(),
            ],
        },
        ChoiceCaseParam {
            name: "load_kind".into(),
            description: "far-end load termination".into(),
            options: vec![
                "Resistor".into(),
                "Open".into(),
                "Short".into(),
                "Capacitor".into(),
                "Inductor".into(),
                "Schottky Diode".into(),
            ],
            values: vec!["Resistor".into(), "Resistor".into(), "Schottky Diode".into()],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
