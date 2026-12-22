use crate::prelude::*;

/// General-purpose academic 6-group delayed-neutron point kinetics and passive single-phase
/// natural-circulation thermosyphon loop (`th_point_kinetics`).
///
/// Strictly open textbook thermal-hydraulics & reactor-physics benchmark (Keepin 1957 U-235 6-group
/// data; Duderstadt & Hamilton 1976; Way & Wigner 1948 empirical decay heat; Todreas & Kazimi 2011):
/// - Case 1 (`Reactivity step (ROS2 + feedback)`): $+0.25\,\$$ step insertion at $P_0 = 1.0\,\text{MW}_{\text{th}}$
///   with negative Doppler fuel ($\alpha_f = -2.5\times 10^{-5}\,\text{K}^{-1}$) and coolant
///   ($\alpha_c = -1.5\times 10^{-4}\,\text{K}^{-1}$) reactivity feedback integrated by L-stable ROS2.
///   Analytic prompt jump ratio $n_1/n_0 = \beta / (\beta - \rho) = 1 / (1 - 0.25) = 1.333$; negative
///   thermal feedback then turns power back toward a new steady equilibrium.
/// - Case 2 (`Decay-heat thermosyphon (shutdown)`): post-shutdown Way–Wigner decay heat following
///   $24\,\text{h}$ operation drives pump-free Boussinesq natural circulation across $\Delta z = 6\,\text{m}$
///   ($L = 18\,\text{m}, A = 0.05\,\text{m}^2, K_{\text{tot}} = 12, UA_{\text{HX}} = 50\,\text{kW/K}$),
///   tracking the closed-form steady-state thermosyphon law
///   $\dot{m}_{\text{ss}} = (2 g \rho_0^2 \beta_{\text{th}} Q \Delta z A^2 / (c_p K_{\text{tot}}))^{1/3}$.
pub fn build() -> Project {
    let mut b = B::new(
        "Passive natural-circulation thermosyphon - decay-heat removal loop",
        "General-purpose academic 6-group delayed-neutron point kinetics and passive natural-circulation \
         thermosyphon study (`th_point_kinetics`, textbook physics: Keepin 1957, Duderstadt & Hamilton 1976, \
         Way & Wigner 1948, Todreas & Kazimi 2011). A 1.0 MWth heated core feeds a pump-free Boussinesq \
         thermosyphon loop (elevation Δz = 6.0 m, loop length 18 m, flow area 0.05 m², loss coefficient \
         K_tot = 12, ultimate heat sink UA = 50 kW/K at 313.15 K) over 60 s (dt = 0.1 s). Parametric \
         cases compare: (1) a +0.25$ delayed-supercritical reactivity step integrated by L-stable 2-stage \
         Rosenbrock ROS2 with negative Doppler (α_f = -2.5e-5 1/K) and coolant (α_c = -1.5e-4 1/K) \
         feedback, and (2) post-shutdown Way–Wigner decay-heat removal after 86 400 s operation. \
         Analytic checks: the +0.25$ step exhibits prompt jump ratio β/(β - ρ) = 1.333 before negative \
         temperature feedback stabilizes power, and natural circulation mass flow follows the analytical \
         thermosyphon scaling ṁ_ss = (2·g·ρ₀²·β_th·Q·Δz·A²/(c_p·K_tot))^(1/3).",
    );

    b.note(
        60.0,
        35.0,
        "Academic 6-group ROS2 point kinetics + passive thermosyphon (Δz = 6 m, K = 12): CorePower + DecayHeatHX/UltimateSink + RiserLoopPipe/ExpansionTank -> PassiveThermosyphonLoop.",
    );

    let core_q = b.add(
        "th_heat_source",
        "CorePower",
        110.0,
        140.0,
        &[("P", fc(1.0e6))],
    );
    let hx = b.add(
        "th_conduction",
        "DecayHeatHX",
        180.0,
        270.0,
        &[("mode", ch("Thermal conductance")), ("g", n(5.0e4))],
    );
    let sink = b.add(
        "th_temperature",
        "UltimateSink",
        60.0,
        270.0,
        &[("T", fc(313.15))],
    );

    let loop_pipe = b.add(
        "hyd_pipe",
        "RiserLoopPipe",
        620.0,
        200.0,
        &[
            ("len", n(18.0)),
            ("d", n(252.31)),
            ("dz", n(6.0)),
            ("k_minor", n(12.0)),
        ],
    );
    let exp_tank = b.add(
        "hyd_tank",
        "ExpansionTank",
        780.0,
        200.0,
        &[("T0", n(313.15))],
    );

    let pk = b.add(
        "th_point_kinetics",
        "PassiveThermosyphonLoop",
        390.0,
        200.0,
        &[
            ("mode", Value::Param("mode".into())),
            // thermal power, heat-sink conductance and sink temperature come from the wired CorePower, DecayHeatHX and
            // UltimateSink components (they override the attributes p0, hx_ua and t_sink of this component)
            ("rho_step_dollars", n(0.25)),
            ("alpha_fuel", n(-2.5e-5)),
            ("alpha_coolant", n(-1.5e-4)),
            ("lambda_gen", n(5.0e-5)),
            ("t_operation", n(86_400.0)),
            ("loop_height", n(6.0)),
            ("loop_length", n(18.0)),
            ("flow_area", n(0.05)),
            ("k_loss", n(12.0)),
            ("duration", n(60.0)),
            ("dt", n(0.1)),
        ],
    );
    if let Some(c) = b.p.comp_mut(pk) {
        c.size = Some([150.0, 82.0]);
    }

    b.con(core_q, "node", pk, "thermal");
    b.con(sink, "node", hx, "a");
    b.con(hx, "b", pk, "thermal");
    b.con(pk, "liquid", loop_pipe, "in");
    b.con(loop_pipe, "out", exp_tank, "node");

    b.p.cases.cases = vec![
        Case { name: "Reactivity step (+0.25$, ROS2 feedback)".into(), active: true },
        Case { name: "Decay-heat thermosyphon (shutdown)".into(), active: true },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "mode".into(),
        description: "point kinetics / passive thermosyphon transient mode".into(),
        options: vec![
            "Reactivity step (ROS2 + feedback)".into(),
            "Decay-heat thermosyphon (shutdown)".into(),
        ],
        values: vec![
            "Reactivity step (ROS2 + feedback)".into(),
            "Decay-heat thermosyphon (shutdown)".into(),
        ],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 60.0;
    s.dt = 0.1;
    s.out_dt = 0.1;
    s.gravity = [0.0; 3];
    b.p
}
