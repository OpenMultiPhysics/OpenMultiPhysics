//! How little rare-earth magnet does a traction motor rotor need? IPM rotor topology optimization.
use crate::prelude::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use std::f64::consts::PI;

/// Cascaded design search (`topopt_ipm_motor`) for the rotor of an 8-pole / 48-slot interior permanent magnet (IPM)
/// traction motor: magnet length, thickness, place and tilt of the V pair and the flux barriers (moving morphable
/// capsules) are varied to lower the magnet mass and raise the efficiency over WLTC Class 3b operating points.
///
/// Model-map setup:
/// - `IPM_Machine` (`mag_domain_2d`) draws the cross-section of the case 0 motor; `Stator_Winding_3Ph` and
///   `Rotor_V_Magnets` wire into it and `Rotor_Airgap_Link` couples it to `Rotor_Shaft`.
/// - `IPM_Motor_TopOpt` reads the stack length and the maximum speed from the connected machine and shaft. The
///   radii, winding and magnet grade that it evaluates are those of the chosen preset, not of the drawing.
///
/// Gates, cheapest first (a design that fails one is not evaluated further):
/// - manufacturability (bridge >= 1 mm, webs, no islands) and magnet mass `m = 4 p L_m t_m L_z rho`,
/// - centrifugal von Mises stress at 110 % of the maximum speed below 320 MPa (99th percentile; `sigma ~ omega^2`),
/// - nonlinear 2D sliding-band magnetostatics: peak torque and torque at maximum speed within the inverter limits, and
///   demagnetization margin of the magnets at 150 degC,
/// - efficiency over 24 representative WLTC Class 3b points (Arkkio 1987 torque, Bertotti 1988 core loss, Dowell
///   1966 AC copper loss).
///
/// Cases:
/// - 0: 150 kW hairpin motor, `L_z = 140 mm`, 360 V, 480 A, 12 000 rpm, at least 220 N m and 42 N m at top speed.
///   The starting design has `m_PM = 16 x 0.0255 x 0.0065 x 0.140 x 7500 = 2.785 kg`.
/// - 1: the public benchmark machine of Burress et al., ORNL/TM-2011/267, `L_z = 50.8 mm`, 650 V, 210 A,
///   13 500 rpm, at least 112 N m and 24 N m; `m_PM = 16 x 0.01788 x 0.00716 x 0.0508 x 7500 = 0.780 kg`. Its
///   starting design does not pass the torque and demagnetization gate with magnets at 150 degC in this coarse 2D
///   model (it does at 100 degC), so no starting efficiency exists. That is a limit of the model, not a statement
///   about the machine.
pub fn build() -> Project {
    let mut b = B::new(
        "IPM traction motor rotor - drive-cycle efficiency against magnet mass",
        "How little rare-earth magnet does the rotor of a traction motor need? The results show the Pareto front of \
drive-cycle efficiency against magnet mass and the cross-section of the chosen 8-pole / 48-slot rotor. 40 designs per \
case pass four gates: manufacturability, centrifugal stress at 110 % of top speed (< 320 MPa), peak and top-speed \
torque with demagnetization margin at 150 degC (2D sliding-band magnetostatics), and efficiency over 24 WLTC Class 3b \
points (core and AC copper loss). Case 1, 150 kW hairpin motor (140 mm stack, 12 000 rpm, at least 220 N m): magnet \
about halved, from 2.79 to 1.2 to 1.4 kg, efficiency from 94.7 to about 96.6 %. Case 2, the public ORNL/TM-2011/267 \
benchmark machine (50.8 mm stack, 13 500 rpm, at least 112 N m): magnet from 0.78 to 0.44 to 0.58 kg, efficiency \
93.4 to 94.0 %; its starting design misses the torque and demagnetization gate at 150 degC in this model, so no \
efficiency gain is stated. The ranges are the spread of repeated runs: the search is not exactly repeatable. Every \
reported design meets the torque targets and stays below 320 MPa. A coarse 2D screening model: confirm a chosen \
design with a fine mesh, 3D end effects and tests.",
    );

    // Cross-section of the 150 kW motor of case 0 (painter's order; SI radii): rotor 50..86.2 mm, stator 87..135 mm.
    let mut rotor_feats = vec![fe_circle(0.0862), fe_circle_sub(0.050)];
    let mut pm_feats = Vec::new();
    for k in 0..8 {
        let pole = k as f64 * 45.0;
        // One V pair per pole, mirrored about the pole axis: centre radius 70.5 mm at +-12.38 deg, tilted +-55.6 deg.
        for side in [1.0, -1.0] {
            let at = (pole + side * 12.376).to_radians();
            let tilt = pole + side * 55.577;
            let (c, u) = ([0.0705 * at.cos(), 0.0705 * at.sin()], [tilt.to_radians().cos(), tilt.to_radians().sin()]);
            // flux barriers at both ends of the magnet
            for (along, r) in [(0.01475, 0.0034), (-0.01375, 0.0026)] {
                let hole = [c[0] + along * u[0], c[1] + along * u[1]];
                rotor_feats.push(Feature { op: BoolOp::Subtract, shape: Shape::Circle { center: hole, r } });
            }
            let magnet = Shape::Rect { center: c, size: [0.0255, 0.0065], angle: tilt };
            pm_feats.push(Feature { op: BoolOp::Union, shape: magnet });
        }
    }

    // 48 slots, two per pole and phase: slots 0, 1 of every pole pair carry phase A, slots 6, 7 return it.
    let mut slot_go_feats = Vec::new();
    let mut slot_ret_feats = Vec::new();
    let mut slot_bc_feats = Vec::new();
    for j in 0..48 {
        let ang = (j as f64 + 0.5) * 7.5;
        let (s, c) = ang.to_radians().sin_cos();
        let slot = Shape::Rect { center: [0.099 * c, 0.099 * s], size: [0.022, 0.0048], angle: ang };
        let slot = Feature { op: BoolOp::Union, shape: slot };
        match j % 12 {
            0 | 1 => slot_go_feats.push(slot),
            6 | 7 => slot_ret_feats.push(slot),
            _ => slot_bc_feats.push(slot),
        }
    }

    let steel = "Non-oriented electrical steel (M19-class)";
    let regions = vec![
        mag_region("stator_air", "Air", vec![fe_circle(0.150)]),
        mag_region("stator_core", steel, vec![fe_circle(0.135), fe_circle_sub(0.087)]),
        mag_region("slot_go", "Air", slot_go_feats),
        mag_region("slot_ret", "Air", slot_ret_feats),
        mag_region("slot_bc", "Air", slot_bc_feats),
        mag_region("rotor_air", "Air", vec![fe_circle(0.0866)]),
        mag_region("rotor_core", steel, rotor_feats),
        mag_region("rotor_pm", "N42 NdFeB", pm_feats),
    ];

    // 1. Primary 2D Planar Magnetic Domain
    let dom = b.add(
        "mag_domain_2d",
        "IPM_Machine",
        340.0,
        210.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("depth", Value::Param("stack_length".into())),
            ("elem", ch("Tri3")),
            ("size", n(0.003)),
            ("air_bc", ch("Dirichlet A=0")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());
    set_comp_size(&mut b, dom, 130.0, 74.0);

    // 2. Stator 3-phase hairpin winding & buried V-magnets (left column)
    let winding = b.add(
        "mag_winding",
        "Stator_Winding_3Ph",
        120.0,
        170.0,
        &[
            ("region", txt("slot_go")),
            ("return_region", txt("slot_ret")),
            ("type", ch("Stranded")),
            ("turns", i(8)),
            ("polarity", i(1)),
            ("i_src", f(FnSpec::Const { v: 480.0 })),
        ],
    );
    set_comp_size(&mut b, winding, 110.0, 60.0);

    let magnets = b.add(
        "mag_magnet",
        "Rotor_V_Magnets",
        120.0,
        310.0,
        &[
            ("region", txt("rotor_pm")),
            ("grade", ch("N42 NdFeB")),
            ("dir_mode", ch("Radial")),
            ("pole_pairs", i(4)),
            ("origin", v3(0.0, 0.0, 0.0)),
        ],
    );
    set_comp_size(&mut b, magnets, 110.0, 60.0);

    // 3. Air-gap sliding-band motion link & mechanical rotor shaft
    let airgap_link = b.add(
        "mag_motion_link",
        "Rotor_Airgap_Link",
        340.0,
        360.0,
        &[
            ("region", txt("rotor_core,rotor_pm,rotor_air")),
            ("air_regions", txt("stator_air,rotor_air")),
            ("motion", ch("Rotation")),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("origin", v3(0.0, 0.0, 0.0)),
            ("sliding_band", yes()),
            ("gap_radius", n(0.0866)),
            ("rotor_region", txt("rotor_core,rotor_pm,rotor_air")),
            ("stator_region", txt("stator_air")),
            ("force_method", ch("Arkkio / MST")),
        ],
    );
    set_comp_size(&mut b, airgap_link, 110.0, 60.0);

    let shaft = b.add(
        "shaft",
        "Rotor_Shaft",
        540.0,
        360.0,
        &[
            ("inertia", n(0.04)),
            ("angle0", n(0.0)),
            ("speed0", Value::Param("omega_max".into())),
        ],
    );
    set_comp_size(&mut b, shaft, 100.0, 56.0);

    // 4. IPM motor rotor topology optimization analysis block (right column)
    let topopt = b.add(
        "topopt_ipm_motor",
        "IPM_Motor_TopOpt",
        740.0,
        260.0,
        &[
            ("preset", Value::Param("preset".into())),
            ("param_mode", ch("Implicit MMV (Capsules)")),
            ("search_method", ch("Batch cEHVI BO")),
            ("max_evals", i(40)),
            ("init_doe", i(8)),
            ("overspeed_factor", n(1.10)),
            ("pm_temp_c", n(150.0)),
            ("min_bridge_mm", n(1.0)),
            ("sigma_allow_mpa", n(320.0)),
            ("run_uq", i(0)),
        ],
    );
    set_comp_size(&mut b, topopt, 130.0, 74.0);

    // Wire electromagnetic sources, airgap shaft coupling, and TopOpt analysis
    b.con(winding, "domain", dom, "domain");
    b.con(magnets, "domain", dom, "domain");
    b.con(airgap_link, "domain", dom, "domain");
    b.con(airgap_link, "shaft", shaft, "shaft");
    b.con(topopt, "machine", dom, "domain");
    b.con(topopt, "shaft", shaft, "shaft");

    b.note(
        60.0,
        30.0,
        "Motor cross-section and shaft give stack length and top speed; the rotor search trades magnet mass against drive-cycle efficiency.",
    );

    b.p.cases.cases = vec![
        Case::new("150 kW hairpin IPM, 140 mm stack"),
        Case::new("Benchmark IPM, ORNL/TM-2011/267, 50.8 mm stack"),
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "stack_length".into(),
            unit: "m".into(),
            description: "active lamination stack length L_z".into(),
            values: vec![0.140, 0.0508],
        },
        CaseParam {
            name: "omega_max".into(),
            unit: "rad/s".into(),
            description: "maximum rotor mechanical speed".into(),
            values: vec![12000.0 * PI / 30.0, 13500.0 * PI / 30.0],
        },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "preset".into(),
        description: "IPM traction motor benchmark preset".into(),
        options: vec![
            "EV 150kW Hairpin IPM".into(),
            "ORNL 2010 Prius IPM".into(),
        ],
        values: vec![
            "EV 150kW Hairpin IPM".into(),
            "ORNL 2010 Prius IPM".into(),
        ],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
