use crate::prelude::*;

/// Exhaust aftertreatment monolith train (`echem_catalyst_brick`): DOC oxidation, NH3-SCR and wall-flow DPF
/// soot-cake pressure drop over an inlet-temperature sweep.
///
/// Analytic / literature checks:
/// - Voltz et al. (1973) Langmuir–Hinshelwood CO oxidation lights off steeply; T50 of CO about 511 K here, more
///   than 98 % conversion above 550 K.
/// - Konstandopoulos & Johnson (1989) Darcy wall + soot-cake model: the pressure drop rises with the gas viscosity
///   and velocity (temperature) and with the soot load (2 g vs 12 g).
///
/// The SCR brick of the library (Nova & Tronconi 2014 reaction set) converts 87 % of the NOx already at 380 K and all
/// of it from 396 K up, so its result is not a light-off prediction: no SCR window is claimed.
pub fn build() -> Project {
    let mut b = B::new(
        "Exhaust aftertreatment train - DOC exotherm, SCR monolith and DPF pressure drop",
        "At which exhaust temperature does the diesel oxidation catalyst light off, and how much back-pressure does \
         soot add to the particulate filter? The plots show CO conversion, NOx conversion, DPF pressure drop and \
         outlet gas temperature over the inlet temperature. Model (`echem_catalyst_brick`, mode = DOC + SCR + DPF \
         Train): Langmuir-Hinshelwood CO/HC oxidation (Voltz 1973), NH3-SCR monolith with NH3 surface storage and a \
         wall-flow filter (Konstandopoulos & Johnson 1989). Exhaust flow 0.08 kg/s (1500 ppm CO, 400 ppm NO, \
         50 ppm NO2, 450 ppm NH3) through 0.15 m long, 0.015 m² bricks, inlet 380 to 760 K (25 points, 14 axial \
         cells). Cases: filter with 2 g and with 12 g of soot. Results: CO reaches 50 % conversion at 511 K and \
         exceeds 98 % above 550 K; the filter pressure drop at 760 K is 2.76 kPa with 2 g and 4.12 kPa with 12 g \
         of soot (monolith 5.0 kPa, Hagen-Poiseuille estimate 4.9 kPa). The SCR brick converts 87 % of the NOx \
         already at 380 K and all of it from 396 K up: its reaction rates are far faster than those of a real \
         catalyst, so read the light-off from the oxidation catalyst only and no SCR temperature window. This is a \
         standalone Static sweep: the brick evaluates its own inlet temperatures, so no gas source, manifold or \
         thermal node is wired (those act in a Transient gas network). No emission limit is evaluated.",
    );

    b.note(
        60.0,
        35.0,
        "DOC + NH3-SCR + DPF standalone light-off sweep (380-760 K inlet temperature, 0.08 kg/s, 2 g vs 12 g soot). The brick runs self-contained; its gas and thermal interfaces are left open (wire gas and gas_out into a Transient gas network for live flow).",
    );

    let brick = b.add(
        "echem_catalyst_brick",
        "Aftertreatment",
        100.0,
        200.0,
        &[
            ("mode", ch("DOC + SCR + DPF Train")),
            ("length", n(0.15)),
            ("frontal_area", n(0.015)),
            ("mass_flow", n(0.08)),
            ("t_min", n(380.0)),
            ("t_max", n(760.0)),
            ("n_temps", i(25)),
            ("y_co_ppm", n(1500.0)),
            ("y_no_ppm", n(400.0)),
            ("y_no2_ppm", n(50.0)),
            ("y_nh3_ppm", n(450.0)),
            ("initial_soot", Value::Param("soot_kg".into())),
            ("n_cells", i(14)),
        ],
    );
    if let Some(c) = b.p.comp_mut(brick) {
        c.size = Some([144.0, 78.0]);
    }

    b.p.cases.cases = vec![
        Case::new("Clean DPF (2 g soot)"),
        Case::new("Loaded DPF (12 g soot)"),
    ];
    b.p.cases.params = vec![CaseParam {
        name: "soot_kg".into(),
        unit: "kg".into(),
        description: "initial wall-flow DPF soot mass loading".into(),
        values: vec![0.002, 0.012],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
