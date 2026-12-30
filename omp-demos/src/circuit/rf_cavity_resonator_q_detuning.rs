//! 3D H(curl) Nédélec FEM copper X-band cavity resonator: eigenmodes, lossy IBC Q factor, and
//! two-way thermal-structural Slater frequency detuning.
use crate::prelude::*;

/// Copper X-band metallic cavity resonator (`rf_cavity_3d`) solved with spurious-free 3D
/// $H(\text{curl})$ Whitney 1-form (Nédélec) tetrahedral finite elements and discrete gradient
/// deflation, wired to convective wall cooling (`th_convection` + `th_temperature`) on `heat`.
///
/// Analytic checks (Pozar 2011, Ch. 6; Jin 2014, Ch. 8; Slater 1946):
/// - **Case 0 — Rectangular copper cavity (`a = 22.86 mm`, `b = 10.16 mm`, `d = 22.86 mm`,
///   `sigma = 5.7e7 S/m`):** fundamental $\text{TE}_{101}$ frequency
///   $f_0 = \frac{c_0}{2}\sqrt{a^{-2} + d^{-2}} = 9.2732\text{ GHz}$, surface resistance
///   $R_s = \sqrt{\pi f_0 \mu_0 / \sigma} = 25.34\text{ m}\Omega$, and conductor quality factor
///   $Q_c = 7770$.
/// - **Case 1 — Cylindrical copper cavity (`R = 12.192 mm`, `h = 10.16 mm`,
///   `sigma = 5.7e7 S/m`):** fundamental $\text{TM}_{010}$ frequency
///   $f_0 = \frac{c_0 x_{01}}{2\pi R} = 9.4113\text{ GHz}$ ($x_{01} = 2.40483$), surface
///   resistance $R_s = 25.53\text{ m}\Omega$, and conductor quality factor
///   $Q_c = \frac{x_{01}\eta_0}{2 R_s (1 + R/h)} = 8065$.
/// - **Case 2 — Thermal-structural Slater detuning (`P_in = 100 W CW`, critical coupling
///   `beta_c = 1.0`, `C_th = 50 J/K`, `G_th = 2.0 W/K`, `T_amb = 293.15 K`, `t_end = 60 s`):**
///   copper thermal expansion ($\alpha \approx 16.5 \times 10^{-6}\text{ K}^{-1}$) yields
///   Slater cavity detuning sensitivity $df/dT \approx -\alpha f_0 \approx -153\text{ kHz/K}$,
///   self-limiting Lorentzian RF wall absorption as the cavity drifts off resonance, and tight
///   discrete thermal energy balance.
pub fn build() -> Project {
    let mut b = B::new(
        "RF 3D cavity resonator - H(curl) eigenmodes, IBC Q factor and Slater thermal detuning",
        "3D H(curl) Nédélec (Whitney 1-form) finite-element analysis of a copper X-band metallic \
cavity resonator (sigma = 5.7e7 S/m) with discrete gradient deflation, lossy impedance boundary \
condition (IBC) wall-loss quality factor Q, and two-way thermal-structural Slater frequency \
detuning wired to convective cooling (G_th = h*A = 2.0 W/K to 293.15 K ambient). Compares three \
cases: (0) rectangular WR-90 copper cavity (22.86 x 10.16 x 22.86 mm) fundamental TE101 \
eigenmode and wall-loss Q; (1) circular cylindrical copper cavity (R = 12.192 mm, h = 10.16 mm) \
fundamental TM010 eigenmode and Q; and (2) 100 W CW transient thermal-structural Slater detuning \
with temperature-dependent wall conductivity sigma(T) and Lorentzian RF detuning feedback. \
Analytic checks (Pozar 2011; Jin 2014; Slater 1946): Case 0 rectangular TE101 f_0 = 9.273 GHz, \
Q_c = 7770; Case 1 cylindrical TM010 f_0 = 9.411 GHz, Q_c = 8065; Case 2 copper thermal expansion \
sensitivity df/dT = -alpha * f_0 ≈ -153 kHz/K with coupled temperature rise, Q(T) degradation, \
and self-limiting |S11| detuning.",
    );

    let cav = b.add(
        "rf_cavity_3d",
        "XBandCavity",
        340.0,
        200.0,
        &[
            ("study_mode", Value::Param("study_mode".into())),
            ("geometry", Value::Param("geometry".into())),
            ("wall_material", ch("Copper")),
            ("dim_a", n(0.02286)),
            ("dim_b", n(0.01016)),
            ("dim_d", n(0.02286)),
            ("radius", n(0.012192)),
            ("height", n(0.01016)),
            ("eps_r", n(1.0)),
            ("tan_delta", n(0.0)),
            ("sigma_wall", n(5.7e7)),
            ("n_modes", i(2)),
            ("mesh_n", i(4)),
            ("p_in_w", n(100.0)),
            ("beta_c", n(1.0)),
            ("c_th", n(50.0)),
            ("g_th", n(2.0)),
            ("t_amb", n(293.15)),
            ("t_end", n(60.0)),
            ("tuner_on", no()),
        ],
    );
    if let Some(c) = b.p.comp_mut(cav) {
        c.size = Some([150.0, 82.0]);
    }

    let conv = b.add(
        "th_convection",
        "WallCooling",
        590.0,
        140.0,
        &[("h", n(50.0)), ("area", n(0.04)), ("Tf", f(FnSpec::Const { v: 293.15 }))],
    );
    let tamb = b.add(
        "th_temperature",
        "AmbientTemp",
        590.0,
        260.0,
        &[("T", f(FnSpec::Const { v: 293.15 }))],
    );

    b.con(cav, "heat", conv, "surface");
    b.con(cav, "heat", tamb, "node");

    b.note(
        60.0,
        35.0,
        "Copper X-band 3D H(curl) cavity: Rect TE101 f0 = 9.273 GHz (Q = 7770), Cyl TM010 f0 = 9.411 GHz (Q = 8065), Slater df/dT ≈ -153 kHz/K at 100 W CW.",
    );

    b.p.cases.cases = vec![
        Case::new("Rectangular copper TE101 eigenmodes & Q"),
        Case::new("Cylindrical copper TM010 eigenmodes & Q"),
        Case::new("Thermal-structural Slater detuning (100 W CW)"),
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "study_mode".into(),
            description: "3D H(curl) cavity analysis mode".into(),
            options: vec![
                "Eigenmodes & Q (Lossy IBC)".into(),
                "Driven Waveguide S-Params (AFS)".into(),
                "Thermal-Structural Detuning".into(),
            ],
            values: vec![
                "Eigenmodes & Q (Lossy IBC)".into(),
                "Eigenmodes & Q (Lossy IBC)".into(),
                "Thermal-Structural Detuning".into(),
            ],
        },
        ChoiceCaseParam {
            name: "geometry".into(),
            description: "3D metallic cavity shape".into(),
            options: vec!["Rectangular".into(), "Cylindrical".into(), "Spherical".into()],
            values: vec!["Rectangular".into(), "Cylindrical".into(), "Rectangular".into()],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
