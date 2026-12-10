//! Coupled compressible pneumatic cavity and hyperelastic soft gripper bending actuator (PneuNet).
#![allow(unused_imports)]
use super::*;
use crate::model::{Case, ChoiceCaseParam, Project, StudyKind, Value};

/// Coupled compressible pneumatic cavity (`P_abs * V(kappa) = m * R * T`) and Neo-Hookean
/// hyperelastic elastomeric bending finger (`soft_pneumatic_actuator`, `L = 100 mm`, `b = 20 mm`,
/// extensible wall offset `8 mm`, thickness `2.5 mm`, cavity area `1.8 cm^2`, moment arm `5.5 mm`,
/// supply pressure `40 kPa` gauge).
///
/// Analytic & physics checks (Polygerinos et al. 2015; Ogden 1997):
/// - Follower-pressure bending moment at `40 kPa` gauge:
///   `M_p = P_gauge * A_cav * e_arm = 40e3 * 1.8e-4 * 5.5e-3 = 0.0396 N*m`.
/// - Small-strain linearized Neo-Hookean bending stiffness `K_b = EI_base + 3 mu b t y_w^2`:
///   - Dragon Skin 10 (`mu = 150 kPa`): `K_b = 1.59e-3 N*m^2` -> finite-strain curvature
///     `kappa ~ 18–23 m^-1` (tip bending `theta = kappa * L ~ 105–130 deg`).
///   - Ecoflex 00-30 (`mu = 45 kPa`): `K_b = 5.82e-4 N*m^2` (~2.7x softer -> much larger bending
///     curvature and cavity volume inflation at the same 40 kPa supply pressure).
/// - Coupled ideal-gas closure `|P_abs * V(kappa) / (m * R * T) - 1| < 1e-11` throughout RK2
///   isentropic choked/subsonic orifice charging (`gamma = 1.4`).
pub fn build() -> Project {
    let mut b = B::new(
        "Pneumatic soft gripper finger - coupled ideal-gas cavity and Neo-Hookean bending",
        "Coupled fluid-structure model of a PneuNet elastomeric soft robotic bending finger \
(soft_pneumatic_actuator: active length L = 100 mm, width 20 mm, extensible top wall offset 8 mm, \
thickness 2.5 mm, cavity area 1.8 cm^2, pressure moment arm 5.5 mm, strain-limiting base EI = 1.5e-4 N*m^2, \
rest cavity volume V_0 = 18 cm^3, pressurized to 40 kPa gauge at 293.15 K). Simultaneously solves \
compressible ideal-gas cavity state P_abs * V(kappa) = m * R * T and hyperelastic Neo-Hookean follower-pressure \
bending balance M_el(kappa) = P_gauge * A_cav * e_arm, including RK2 choked/subsonic orifice valve charging \
(Cd*A = 5e-8 m^2, gamma = 1.4) and cavity volume expansion V(kappa). Cases compare (1) Dragon Skin 10 \
(mu = 150 kPa) under transient orifice charging, (2) softer Ecoflex 00-30 (mu = 45 kPa) under transient \
charging, and (3) Dragon Skin 10 under a quasi-static 0–40 kPa pressure sweep. Analytic check \
(Polygerinos et al. 2015): follower moment M_p = 0.0396 N*m at 40 kPa drives ~105–130 deg tip bending \
in Dragon Skin 10 and substantially higher curvature in softer Ecoflex 00-30, with ideal-gas closure \
residual < 1e-11 and positive boundary PV work.",
    );

    b.add(
        "soft_pneumatic_actuator",
        "PneuNetFinger",
        280.0,
        180.0,
        &[
            ("mode", Value::Param("pneu_mode".into())),
            ("material", Value::Param("elastomer".into())),
            ("length", n(0.10)),
            ("width", n(0.020)),
            ("wall_offset", n(0.008)),
            ("wall_thickness", n(0.0025)),
            ("cavity_area", n(1.8e-4)),
            ("moment_arm", n(0.0055)),
            ("base_ei", n(1.5e-4)),
            ("rest_volume", n(1.8e-5)),
            ("p_supply", n(40_000.0)),
            ("orifice_cd_a", n(5.0e-8)),
            ("temp", n(293.15)),
            ("duration", n(1.0)),
            ("dt", n(0.01)),
            ("n_points", i(25)),
        ],
    );

    b.note(
        280.0,
        60.0,
        "Coupled P*V(kappa) = mRT + Neo-Hookean follower bending (40 kPa): Dragon Skin 10 vs Ecoflex 00-30 & sweep.",
    );

    b.p.cases.cases = vec![
        Case {
            name: "Dragon Skin 10 — transient orifice charging".into(),
            active: true,
        },
        Case {
            name: "Ecoflex 00-30 — transient orifice charging".into(),
            active: true,
        },
        Case {
            name: "Dragon Skin 10 — quasi-static pressure sweep".into(),
            active: true,
        },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "elastomer".into(),
            description: "silicone elastomer hyperelastic preset".into(),
            options: vec![
                "Dragon Skin 10 (150 kPa)".into(),
                "Ecoflex 00-30 (45 kPa)".into(),
                "Custom Neo-Hookean".into(),
            ],
            values: vec![
                "Dragon Skin 10 (150 kPa)".into(),
                "Ecoflex 00-30 (45 kPa)".into(),
                "Dragon Skin 10 (150 kPa)".into(),
            ],
        },
        ChoiceCaseParam {
            name: "pneu_mode".into(),
            description: "pneumatic actuation study mode".into(),
            options: vec![
                "Transient pneumatic charging".into(),
                "Pressure sweep (quasi-static)".into(),
            ],
            values: vec![
                "Transient pneumatic charging".into(),
                "Transient pneumatic charging".into(),
                "Pressure sweep (quasi-static)".into(),
            ],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.0;
    s.dt = 0.01;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}
