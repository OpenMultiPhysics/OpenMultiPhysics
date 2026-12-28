use crate::prelude::*;

/// High-temperature alloy block under triaxial creep and uniaxial stress relaxation
/// (`fe_solid`, `"Creep (multiphysics)"`), comparing Norton secondary creep (M = 0) and
/// Bailey-Norton time-hardening primary creep (M = -0.5) across two cases.
///
/// Closed-form checks following NAFEMS R0027 (Hyde & Becker, Benchmarks for Creep, 1993):
///   Material: E = 200 GPa, nu = 0.30, rho = 8200 kg/m^3, A = 2.5e-29 Pa^-3/s (accelerated lab
///   time scaling), N = 3.0; block 40 x 40 x 40 mm (2 x 2 x 2 Hexa 8, A_face = 1.6e-3 m^2).
///
/// 1. Constant triaxial load (`CreepBlock`): sigma_z = 250 MPa tension, sigma_x = sigma_y = 50 MPa
///    lateral tension => deviatoric von Mises stress q = sigma_z - sigma_x = 200 MPa (hydrostatic
///    mean stress +116.7 MPa does not drive isochoric J2 creep).
///    Elastic axial strain: eps_zz,e = (250 - 2*0.30*50)/200e3 = 1.100e-3 (u_z,e = 44.00 um).
///    - Case 1 (Norton, M = 0): eps_c(t) = A q^N t => at t = 10 s, eps_c = 2.000e-3,
///      u_z = 40 mm * (1.100 + 2.000)e-3 = 124.00 um.
///    - Case 2 (Bailey-Norton, M = -0.5): eps_c(t) = (A/(M+1)) q^N t^(M+1) => at t = 10 s,
///      eps_c = 1.265e-3, u_z = 40 mm * (1.100 + 1.265)e-3 = 94.60 um.
///
/// 2. Held-displacement stress relaxation (`RelaxBlock`): axial stretch u_z = 40.00 um
///    (eps_0 = 1.000e-3 => initial stress sigma_0 = 200.0 MPa, initial reaction F_0 = 320.0 kN),
///    lateral faces free via per-DOF `prescribed_motion` (cz = true, cx = cy = false).
///    Closed form: sigma(t) = [sigma_0^(1-N) + (N-1) E (A/(M+1)) t^(M+1)]^(-1/(N-1)):
///    - Case 1 (Norton, M = 0) at t = 10 s: sigma = 89.44 MPa, reaction F_z = 143.11 kN (-55.3 %).
///    - Case 2 (Bailey-Norton, M = -0.5) at t = 10 s: sigma = 106.45 MPa, F_z = 170.32 kN (-46.8 %).
pub fn build() -> Project {
    let mut b = B::new(
        "High-temperature alloy block - triaxial creep and stress relaxation (NAFEMS R27, cases)",
        "Two identical 40 x 40 x 40 mm high-temperature Ni-alloy blocks (Hexa 8 multiphysics creep, \
         E = 200 GPa, nu = 0.30, rho = 8200 kg/m^3, A = 2.5e-29 Pa^-3/s with accelerated laboratory \
         time scaling, N = 3.0) tested side by side under (top) constant triaxial tensile stress and \
         (bottom) held axial displacement relaxation, across two cases comparing Norton secondary creep \
         (M = 0) and Bailey-Norton primary time-hardening creep (M = -0.5), matching the analytical \
         structure of NAFEMS R0027 (Hyde & Becker, 1993). 'CreepBlock' carries sigma_z = 250 MPa and \
         lateral sigma_x = sigma_y = 50 MPa (equivalent von Mises stress q = 200 MPa, demonstrating \
         pressure-independent J2 creep flow): elastic top displacement is 44.00 um, growing by creep to \
         124.00 um (eps_c = 2.000e-3) for Norton and 94.60 um (eps_c = 1.265e-3) for Bailey-Norton at \
         t = 10 s. 'RelaxBlock' is stretched axially by u_z = 40.00 um (eps_0 = 1.0e-3, initial \
         sigma_0 = 200.0 MPa, reaction F_0 = 320.0 kN) with per-DOF prescribed motion (cz only, leaving \
         lateral Poisson and isochoric creep contraction free): exact relaxation \
         sigma(t) = [sigma_0^(1-N) + (N-1) E (A/(M+1)) t^(M+1)]^(-1/(N-1)) gives 89.44 MPa (143.1 kN, \
         -55.3 %) for Norton and 106.45 MPa (170.3 kN, -46.8 %) for Bailey-Norton at t = 10 s (with a \
         0.1 s load ramp shifting effective hold time by ~0.08 s).",
    );

    let has_mat = b.add_pbr_color(
        "steel_aisi304",
        "creep_alloy",
        "High-Temp Ni-Base Alloy",
        [158, 152, 146, 255],
        0.80,
        0.32,
    );

    let l = 0.04;
    let h = 0.02;
    let ramp = FnSpec::Table { pts: vec![[0.0, 0.0], [0.1, 1.0], [10.0, 1.0]] };

    // ------------------------------------------------------------------ Lane 1: Constant triaxial load creep
    let creep_ifaces = vec![
        plane_iface("x0", [0.0, l / 2.0, l / 2.0], [1.0, 0.0, 0.0]),
        plane_iface("y0", [l / 2.0, 0.0, l / 2.0], [0.0, 1.0, 0.0]),
        plane_iface("z0", [l / 2.0, l / 2.0, 0.0], [0.0, 0.0, 1.0]),
        plane_iface("x1", [l, l / 2.0, l / 2.0], [1.0, 0.0, 0.0]),
        plane_iface("y1", [l / 2.0, l, l / 2.0], [0.0, 1.0, 0.0]),
        plane_iface("z1", [l / 2.0, l / 2.0, l], [0.0, 0.0, 1.0]),
    ];
    let creep_block = b.add(
        "fe_solid",
        "CreepBlock",
        400.0,
        160.0,
        &[
            ("physics", ch("Creep (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(200e9)),
            ("nu", n(0.30)),
            ("rho", n(8200.0)),
            ("creep_law", Value::Param("creep_law".into())),
            ("creep_a", n(2.5e-29)),
            ("creep_n", n(3.0)),
            ("creep_m", Value::Param("creep_m".into())),
            ("gravity", no()),
        ],
    );
    b.set_geom_mesh(creep_block, solid_box_asset([0.0; 3], [l, l, l], creep_ifaces, h), ElemShape::Hex8, h, h, 1.3);
    if has_mat && let Some(c) = b.p.comp_mut(creep_block) {
        c.material = Some("creep_alloy".into());
    }

    let add_roller = |b: &mut B, target: u32, name: &str, x: f32, y: f32, held: [bool; 3], face: &str| {
        let s = b.add(
            "fixed_support",
            name,
            x,
            y,
            &[
                ("cx", Value::Bool(held[0])),
                ("cy", Value::Bool(held[1])),
                ("cz", Value::Bool(held[2])),
                ("crx", no()),
                ("cry", no()),
                ("crz", no()),
            ],
        );
        b.con(s, "to", target, face);
    };
    add_roller(&mut b, creep_block, "CreepSymX", 120.0, 60.0, [true, false, false], "x0");
    add_roller(&mut b, creep_block, "CreepSymY", 120.0, 160.0, [false, true, false], "y0");
    add_roller(&mut b, creep_block, "CreepSymZ", 120.0, 260.0, [false, false, true], "z0");

    // Tensile tractions (negative pressure pulls outward along the face normal):
    // sigma_z = 250 MPa, sigma_x = sigma_y = 50 MPa => von Mises q = 200 MPa.
    let load_z = b.add("pressure", "AxialLoad", 680.0, 60.0, &[("p", n(-250e6)), ("fn", f(ramp.clone()))]);
    let load_x = b.add("pressure", "LatLoadX", 680.0, 160.0, &[("p", n(-50e6)), ("fn", f(ramp.clone()))]);
    let load_y = b.add("pressure", "LatLoadY", 680.0, 260.0, &[("p", n(-50e6)), ("fn", f(ramp))]);
    b.con(load_z, "surface", creep_block, "z1");
    b.con(load_x, "surface", creep_block, "x1");
    b.con(load_y, "surface", creep_block, "y1");

    // ------------------------------------------------------------------ Lane 2: Held-displacement relaxation
    let x_off = 0.08;
    let relax_ifaces = vec![
        plane_iface("x0", [x_off, l / 2.0, l / 2.0], [1.0, 0.0, 0.0]),
        plane_iface("y0", [x_off + l / 2.0, 0.0, l / 2.0], [0.0, 1.0, 0.0]),
        plane_iface("z0", [x_off + l / 2.0, l / 2.0, 0.0], [0.0, 0.0, 1.0]),
        plane_iface("z1", [x_off + l / 2.0, l / 2.0, l], [0.0, 0.0, 1.0]),
    ];
    let relax_block = b.add(
        "fe_solid",
        "RelaxBlock",
        400.0,
        460.0,
        &[
            ("physics", ch("Creep (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(200e9)),
            ("nu", n(0.30)),
            ("rho", n(8200.0)),
            ("creep_law", Value::Param("creep_law".into())),
            ("creep_a", n(2.5e-29)),
            ("creep_n", n(3.0)),
            ("creep_m", Value::Param("creep_m".into())),
            ("gravity", no()),
        ],
    );
    b.set_geom_mesh(
        relax_block,
        solid_box_asset([x_off, 0.0, 0.0], [x_off + l, l, l], relax_ifaces, h),
        ElemShape::Hex8,
        h,
        h,
        1.3,
    );
    if has_mat && let Some(c) = b.p.comp_mut(relax_block) {
        c.material = Some("creep_alloy".into());
    }

    add_roller(&mut b, relax_block, "RelaxSymX", 120.0, 360.0, [true, false, false], "x0");
    add_roller(&mut b, relax_block, "RelaxSymY", 120.0, 460.0, [false, true, false], "y0");
    add_roller(&mut b, relax_block, "RelaxSymZ", 120.0, 560.0, [false, false, true], "z0");

    // Impose constant axial stretch u_z = 40 um (eps_0 = 1e-3 => sigma_0 = 200 MPa) leaving x, y free.
    let hold_u = FnSpec::Table { pts: vec![[0.0, 0.0], [0.1, 4.0e-5], [10.0, 4.0e-5]] };
    let hold = b.add(
        "prescribed_motion",
        "HeldStretch",
        680.0,
        460.0,
        &[("cx", no()), ("cy", no()), ("cz", yes()), ("z", f(hold_u))],
    );
    b.con(hold, "to", relax_block, "z1");

    b.note(
        60.0,
        10.0,
        "NAFEMS R27 checks at t=10 s: CreepBlock u_z = 124.0 / 94.6 um (Norton / Bailey-Norton); RelaxBlock F_z = 320 -> 143.1 / 170.3 kN.",
    );

    b.p.cases.cases = vec![
        Case::new("Norton secondary creep (M = 0)"),
        Case::new("Bailey-Norton time-hardening (M = -0.5)"),
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "creep_law".into(),
        description: "viscoplastic power-law creep formulation".into(),
        options: vec!["Norton".into(), "Time-hardening".into()],
        values: vec!["Norton".into(), "Time-hardening".into()],
    }];
    b.p.cases.params = vec![CaseParam {
        name: "creep_m".into(),
        unit: "-".into(),
        description: "Bailey-Norton primary creep time exponent M".into(),
        values: vec![0.0, -0.5],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 10.0;
    s.dt = 0.1;
    s.out_dt = 0.2;
    s.integrator = Integrator::EulerImplicit;
    s.gravity = [0.0; 3];
    b.p
}
