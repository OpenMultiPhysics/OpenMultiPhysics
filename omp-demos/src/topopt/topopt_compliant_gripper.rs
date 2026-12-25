//! 2D compliant force-inverter / monolithic gripper topology optimization (3-field robust vs nominal).
use crate::prelude::*;

/// 2D monolithic compliant gripper / force-inverter mechanism topology optimization
/// (`topopt_solid_adv`) wired on the model map to a polymer FE Solid Part (`Gripper_Blank`,
/// `0.10 x 0.05 x 0.005 m` PEEK half-symmetry blank, `E = 3.0 GPa`, `nu = 0.30`,
/// `rho = 1300 kg/m^3`) with wired `Frame_Anchor`, `Symmetry_Y` (`y = 0`), `Actuator_Force`
/// (`50 N` along `+X`), and finite input/output port springs (`Actuator_Spring`,
/// `k_in = 1.5e5 N/m`, and `Workpiece_Spring`, `k_out = 3.0e4 N/m`, grounded at `Frame_Ground`).
/// Solved on a `44 x 22` half-symmetry design domain (mirrored across `y = 0` into a `44 x 44`
/// full monolithic gripper with passive workpiece jaw cutout, solid actuator input lug,
/// deformed-shape displacement overlay, and 3D extruded solid; $V_f = 0.35$, filter radius
/// $r_{\min} = 1.8$ elements, `55` MMA iterations). The model is linear and this mode has no stress output:
/// hinge stresses are not checked.
///
/// Analytic & benchmark checks (Sigmund 1997; Bendsøe & Sigmund 2003; Wang, Lazarov & Sigmund 2011;
/// Svanberg 1987):
/// - Primal actuator equilibrium $\mathbf{K}\mathbf{u} = \mathbf{f}_{\mathrm{in}}$ with finite
///   input actuator spring $k_{\mathrm{in}} = 0.01 E t = 1.5\times 10^5\text{ N/m}$ and output
///   workpiece spring $k_{\mathrm{out}} = 0.002 E t = 3.0\times 10^4\text{ N/m}$ is paired with
///   the unit-dummy-load adjoint $\mathbf{K}\boldsymbol{\lambda} = \mathbf{l}_{\mathrm{out}}$.
/// - Exact mutual strain-energy sensitivity
///   $\frac{d u_{\mathrm{out}}}{d\bar{\rho}_e} = -\boldsymbol{\lambda}_e^T
///    \frac{\partial \mathbf{K}_e}{\partial \bar{\rho}_e} \mathbf{u}_e$
///   drives MMA to synthesize monolithic flexure hinges and lever arms without separate pinned joints.
/// - Uniform initial density ($x_e = 0.35$) produces non-inverted forward motion ($u_{\mathrm{out}} > 0$);
///   optimized compliant mechanism synthesis achieves strict motion/force inversion ($u_{\mathrm{out}} < 0$)
///   while meeting the volume constraint $V_f \le 0.35$.
/// - **Case 0 (`Compliant Force Inverter 2D`):** 3-field robust formulation (eroded / nominal /
///   dilated Heaviside thresholds $\eta \in \{0.3, 0.5, 0.7\}$) eliminates fragile one-node point
///   hinges and enforces minimum printable flexure thickness across manufacturing tolerances.
/// - **Case 1 (`Compliant Gripper (Nominal 1-Field)`):** Single-field nominal baseline for direct
///   visual and displacement comparison against the 3-field robust flexure hinges.
pub fn build() -> Project {
    let mut b = B::new(
        "Compliant force inverter and gripper topology optimization 2D",
        "Can one piece of polymer, without joints, turn a push into a pull at its jaw? The optimizer shapes the flexures of a monolithic gripper; the plots show the layout and its deformed shape, the 3D view the design blank with its two port springs.\n\n\
Model: a 100 x 50 x 5 mm PEEK half blank (E = 3.0 GPa, nu = 0.30), clamped at the frame corner with a symmetry plane at y = 0, pushed with 50 N along +x against an actuator spring of 150 kN/m, the jaw acting on a workpiece spring of 30 kN/m; 44 x 22 design grid mirrored to the full part, volume fraction 0.35, filter radius 1.8 elements, 55 MMA iterations. The objective is the inverted jaw displacement, with adjoint sensitivities (Sigmund 1997).\n\n\
Cases: (1) 3-field robust formulation (eroded, nominal and dilated projections; Wang, Lazarov and Sigmund 2011), which avoids one-node hinges; (2) nominal 1-field baseline.\n\n\
Results: the solid blank moves the jaw forward by about 0.012 mm; the optimized layouts move it backward by 0.26 mm (robust) and 0.27 mm (nominal). Linear elasticity without stress output: hinge stresses are not checked.",
    );

    // Primary polymer gripper blank part (center of map).
    let part = b.add(
        "fe_solid",
        "Gripper_Blank",
        380.0,
        220.0,
        &[
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(3.0e9)),
            ("nu", n(0.30)),
            ("rho", n(1300.0)),
            ("gravity", no()),
        ],
    );
    if let Some(c) = b.p.comp_mut(part) {
        c.size = Some([136.0, 78.0]);
    }
    let mut part_geom = solid_box_asset(
        [0.0, 0.0, 0.0],
        [0.10, 0.05, 0.005],
        vec![
            geom_iface("design_domain", GeomEntityKind::Face, GeomSelector::All),
            plane_iface("symmetry", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            box_iface("anchor", [-0.002, 0.044, -0.002], [0.006, 0.052, 0.007]),
            box_iface("actuator_in", [-0.002, -0.002, -0.002], [0.006, 0.006, 0.007]),
            box_iface("jaw_out", [0.094, -0.002, -0.002], [0.102, 0.006, 0.007]),
        ],
        0.001,
    );
    part_geom.name = "Gripper_Blank".into();
    b.set_geom_mesh(part, part_geom, ElemShape::Tet4, 0.004, 0.004, 1.3);

    // Supports and actuator force (left column).
    let anchor = b.add(
        "fixed_support",
        "Frame_Anchor",
        120.0,
        120.0,
        &[("cx", yes()), ("cy", yes()), ("cz", yes())],
    );
    b.con(anchor, "to", part, "anchor");

    let act_force = b.add(
        "force",
        "Actuator_Force",
        120.0,
        220.0,
        &[("dir", v3(50.0, 0.0, 0.0))],
    );
    b.con(act_force, "to", part, "actuator_in");

    let sym_y = b.add(
        "fixed_support",
        "Symmetry_Y",
        120.0,
        320.0,
        &[("cx", no()), ("cy", yes()), ("cz", yes())],
    );
    b.con(sym_y, "to", part, "symmetry");

    // Input actuator and output workpiece port springs grounded to Frame_Ground (bottom lane).
    let ground = b.add("ground", "Frame_Ground", 380.0, 470.0, &[]);

    let k_in = b.add(
        "tsda",
        "Actuator_Spring",
        290.0,
        360.0,
        &[("k", n(1.5e5)), ("c", n(0.0)), ("pa", v3(0.0, 0.0, 0.0025)), ("pb", v3(-0.03, 0.0, 0.0025))],
    );
    b.con(k_in, "A", part, "actuator_in");
    b.con(k_in, "B", ground, "frame");

    let k_out = b.add(
        "tsda",
        "Workpiece_Spring",
        470.0,
        360.0,
        &[("k", n(3.0e4)), ("c", n(0.0)), ("pa", v3(0.1, 0.0, 0.0025)), ("pb", v3(0.13, 0.0, 0.0025))],
    );
    b.con(k_out, "A", part, "jaw_out");
    b.con(k_out, "B", ground, "frame");

    // Compliant mechanism topology optimization study wired to Gripper_Blank (right).
    let topopt = b.add(
        "topopt_solid_adv",
        "Compliant_Gripper",
        640.0,
        220.0,
        &[
            ("problem", Value::Param("problem".into())),
            ("nx", i(44)),
            ("ny", i(22)),
            ("vol_frac", n(0.35)),
            ("r_min", n(1.8)),
            ("sigma_allow_mpa", n(220.0)),
            ("max_iter", i(55)),
        ],
    );
    if let Some(c) = b.p.comp_mut(topopt) {
        c.size = Some([136.0, 78.0]);
    }
    b.con(topopt, "part", part, "design_domain");

    b.note(
        60.0,
        30.0,
        "2D Compliant Gripper TopOpt (44x22 mirrored -> 44x44, Vf = 0.35): BCs & Port Springs -> Gripper_Blank -> Compliant_Gripper (Robust 3-Field vs Nominal).",
    );

    b.p.cases.cases = vec![
        Case::new("3-Field Robust Monolithic Gripper (erosion/nom/dilation)"),
        Case::new("Nominal 1-Field Gripper (comparison)"),
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "problem".into(),
        description: "compliant gripper formulation (robust 3-field vs nominal 1-field)".into(),
        options: vec![
            "Compliant Force Inverter 2D".into(),
            "Compliant Gripper (Nominal 1-Field)".into(),
        ],
        values: vec![
            "Compliant Force Inverter 2D".into(),
            "Compliant Gripper (Nominal 1-Field)".into(),
        ],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
