//! 2.45 GHz two-way coupled electromagnetic-thermal microwave heating of a temperature-dependent
//! distilled-water slab (Stogryn 1971 / Kaatze 1989 preset): open-loop 1200 W CW vs. closed-loop PID.
use crate::prelude::*;

/// Two-way coupled 2.45 GHz microwave dielectric heating showcase (`rf_microwave_heating`) wired
/// to an RF source (`el_vsource` + `el_ground`) on `port` and convective/ambient cooling
/// (`th_convection` + `th_temperature`) on `heat`.
///
/// Physics & reference checks (Stogryn 1971; Kaatze 1989; Metaxas & Meredith 1983):
/// - **Dielectric & thermal coupling:** at $f = 2.45\text{ GHz}$, the distilled-water preset
///   (`Distilled Water (Kaatze T-dep)`, using the Malmberg–Maryott 1956 / Stogryn 1971 single-Debye
///   parameters plus $\sigma = 0.005\text{ S/m}$) gives $\tilde{\varepsilon}_r = 78.59 - j10.52$
///   at $293.15\text{ K}$, $71.20 - j5.39$ at $318.15\text{ K}$, and $67.58 - j3.30$ at $333.15\text{ K}$.
///   Each macro-step re-solves the stratified 1D multi-layer EM transfer matrix for
///   $Q_{\text{rf}}(x, T) = \frac{1}{2}\omega\varepsilon_0 \varepsilon''(T)|E(x, T)|^2$ and advances
///   the implicit finite-volume heat equation with convective ($h = 15\text{ W/(m}^2\cdot\text{K)}$)
///   and Stefan–Boltzmann ($\varepsilon = 0.85$) cooling on both faces of the
///   $40\text{ mm} \times 0.01\text{ m}^2$ slab over $120\text{ s}$.
/// - **Case 0 — Open-loop 1200 W CW heating:** actuator runs at full $P_{\text{in}} = 1200\text{ W}$
///   CW (via an unreachable ceiling setpoint $T_{\text{sp}} = 1000\text{ K}$ saturating the
///   $1200\text{ W}$ power limit identically at every step). Front-face peak temperature $T_{\max}$
///   rises rapidly past $318.15\text{ K}$ while temperature-dependent dielectric feedback shifts
///   $|S_{11}|$ and penetration depth dynamically.
/// - **Case 1 — Closed-loop PID temperature control (`T_sp = 318.15 K`, `K_p = 80 W/K`,
///   `K_i = 0.4 W/(K*s)`):** modulates incident RF power $P_{\text{in}}(t) \in [0, 1200]\text{ W}$
///   to regulate the slab peak temperature $T_{\max}$ smoothly to $318.15\text{ K}$ ($45\,^\circ\text{C}$).
/// - **Conservation check:** both cases maintain discrete global EM-thermal energy conservation
///   residual $< 10^{-9}$.
pub fn build() -> Project {
    let mut b = B::new(
        "Microwave dielectric heating - two-way Kaatze EM-thermal coupling and PID temperature control",
        "2.45 GHz two-way coupled electromagnetic-thermal microwave heating of a 40 mm distilled \
water slab (beam area 0.01 m^2, matched backing, 120 s transient) using the temperature-dependent \
single-Debye water preset (Stogryn 1971 / Malmberg–Maryott 1956 fit, sigma = 0.005 S/m), coupled \
to convective (h = 15 W/(m^2*K) to 293.15 K ambient) and radiative (emissivity = 0.85) surface \
cooling. Wired to a 2.45 GHz RF source + ground on 'port' and convection + ambient temperature on \
'heat'. Compares two cases: (0) open-loop full-power 1200 W CW heating (actuator saturated at \
1200 W throughout) showing non-uniform exponential Lambert/standing-wave front heating and \
temperature-driven shift in |S11| and penetration depth as water loss eps''(T) drops with \
temperature; and (1) closed-loop PI-controlled heating (K_p = 80 W/K, K_i = 0.4 W/(K*s)) throttling \
incident power P_in(t) to regulate peak temperature T_max smoothly to 318.15 K (45 degC). \
Reference checks (Stogryn 1971; Kaatze 1989; Metaxas & Meredith 1983): at 2.45 GHz the water \
preset permittivity drops from 78.59 - j10.52 (293.15 K) to 71.20 - j5.39 (318.15 K) and \
67.58 - j3.30 (333.15 K), Case 1 holds T_max near 318.15 K while reducing P_in well below 1200 W, \
and discrete global energy conservation error stays below 1e-9 in both cases.",
    );

    let vsrc = b.add(
        "el_vsource",
        "Magnetron2450",
        150.0,
        200.0,
        &[("wave", ch("Sine")), ("amp", n(1.0)), ("freq", n(2.45e9)), ("ac_mag", n(1.0))],
    );
    let mwh = b.add(
        "rf_microwave_heating",
        "MicrowaveHeater",
        390.0,
        200.0,
        &[
            ("dimension", ch("1D Stratified Slab")),
            ("material_preset", ch("Distilled Water (Kaatze T-dep)")),
            ("backing", ch("Matched / Open")),
            ("freq_hz", n(2.45e9)),
            ("p_in_w", n(1200.0)),
            ("slab_thick_m", n(0.04)),
            ("area_m2", n(0.01)),
            ("t_init_k", n(293.15)),
            ("t_amb_k", n(293.15)),
            ("h_conv", n(15.0)),
            ("emissivity", n(0.85)),
            ("t_end_s", n(120.0)),
            ("n_steps", i(40)),
            ("nx", i(30)),
            ("pid_enabled", yes()),
            ("t_setpoint_k", Value::Param("t_setpoint_k".into())),
            ("pid_kp", n(80.0)),
            ("pid_ki", n(0.4)),
        ],
    );
    if let Some(c) = b.p.comp_mut(mwh) {
        c.size = Some([150.0, 82.0]);
    }
    let gnd = b.add("el_ground", "RFGnd", 390.0, 340.0, &[]);
    let conv = b.add(
        "th_convection",
        "SurfaceCooling",
        640.0,
        140.0,
        &[("h", n(15.0)), ("area", n(0.01)), ("Tf", f(FnSpec::Const { v: 293.15 }))],
    );
    let tamb = b.add(
        "th_temperature",
        "AmbientAir",
        640.0,
        260.0,
        &[("T", f(FnSpec::Const { v: 293.15 }))],
    );

    b.con(vsrc, "p", mwh, "port");
    b.con(gnd, "p", mwh, "port");
    b.con(mwh, "heat", conv, "surface");
    b.con(mwh, "heat", tamb, "node");

    b.note(
        60.0,
        35.0,
        "2.45 GHz Kaatze water heating (40 mm slab, 120 s): Case 0 open-loop 1200 W CW; Case 1 closed-loop PID regulating T_max to 318.15 K (energy err < 1e-9).",
    );

    b.p.cases.cases = vec![
        Case::new("Open-loop 1200 W CW heating (Kaatze T-dep water)"),
        Case::new("Closed-loop PID heating (T_sp = 318.15 K)"),
    ];
    b.p.cases.params = vec![CaseParam {
        name: "t_setpoint_k".into(),
        unit: "K".into(),
        description: "PID peak temperature setpoint (1000 K saturates 1200 W actuator for open-loop CW)".into(),
        values: vec![1000.0, 318.15],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
