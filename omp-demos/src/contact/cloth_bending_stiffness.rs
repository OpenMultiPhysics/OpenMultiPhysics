use crate::prelude::*;

/// Peirce cantilever cloth-stiffness sweep (`vbd_body`, `kind = "Cloth Sheet"`, `pin_mode = "Top Edge"`)
/// across three flexural rigidities (`Soft`, `Medium`, `Stiff`) via `CaseSetup`.
///
/// Analytic / physical reference (Peirce 1930, *J. Textile Inst.* 21(9):T377-T416; Grinspun et al. 2003;
/// Chen et al. 2024):
/// - Cloth strip: width `W = 0.16 m` (along X), total length `L_tot = 0.40 m` (along Y), thickness
///   `t = 0.002 m`, mesh `nx = 6`, `ny = 20` (147 vertices, 240 triangles, `dy = 0.020 m`).
/// - Density `rho = 400 kg/m^3` -> areal mass `rho * t = 0.80 kg/m^2`, areal weight
///   `w = rho * t * g = 7.848 N/m^2`, total mass `m = 0.0512 kg`, overhang mass `m_ov = 0.0256 kg`.
/// - The rear half `y in [0.0, +0.20] m` is clamped horizontally between fixed rigid `Table` (top at
///   `z = 0.449 m`) and `Clamp` (bottom at `z = 0.451 m`, matching `contact_margin = 0.001 m`) with
///   the back edge pinned (`pin_mode = "Top Edge"`), leaving a free cantilever overhang `L = 0.20 m`
///   extending over `y in [-0.20, 0.0] m` (well above `floor_z = 0.0 m`).
/// - Peirce gravito-elastic bending length `D = (B / (rho * t * g))^(1/3)` and dimensionless overhang
///   `Gamma = L / D` across the 3 `CaseSetup` cases (`B` parameter):
///   1. Soft   (`B = 2.0e-4 N*m`): `D = 29.4 mm`, `L / D = 6.80` -> steep heavy-drape sag (largest
///      `Cloth | max_disp`, lowest `Cloth | com_z`).
///   2. Medium (`B = 5.0e-3 N*m`): `D = 86.0 mm`, `L / D = 2.32` -> intermediate elastica curve.
///   3. Stiff  (`B = 8.0e-2 N*m`): `D = 217 mm`,  `L / D = 0.92` -> small-deflection cantilever
///      (`w * L^4 / (8 * B) = 19.6 mm`, Discrete Shells diagonal+axial grid effective rigidity ~2*B
///      gives ~10-20 mm sag, nearly horizontal).
/// - Monotonicity check: `max_disp(Soft) > max_disp(Medium) > max_disp(Stiff)` and
///   `com_z(Soft) < com_z(Medium) < com_z(Stiff)` with bounded energy and zero NaN.
pub fn build() -> Project {
    let w_strip = 0.16;
    let l_tot = 0.40;
    let l_ov: f64 = 0.20;
    let t_cloth = 0.002;
    let rho = 400.0;
    let g = 9.81;
    let q_area = rho * t_cloth * g;

    let b_soft: f64 = 2.0e-4;
    let b_med: f64 = 5.0e-3;
    let b_stiff: f64 = 8.0e-2;
    let d_soft = (b_soft / q_area).cbrt();
    let d_med = (b_med / q_area).cbrt();
    let d_stiff = (b_stiff / q_area).cbrt();
    let delta_eb_stiff = q_area * l_ov.powi(4) / (8.0 * b_stiff);

    let mut b = B::new(
        "VBD cloth cantilever bending stiffness sweep (Peirce drape, cases)",
        &format!(
            "A horizontal woven cloth strip ({w_strip:.2} m wide x {l_tot:.2} m long x 2 mm thick, \
             rho = {rho:.0} kg/m^3, areal weight w = rho*t*g = {q_area:.3} N/m^2, E = 500 kPa, \
             nx = 6, ny = 20 -> 147 vertices) is modeled with Vertex Block Descent (vbd_body, \
             Cloth Sheet, Grinspun et al. 2003 Discrete Shells bending). The rear half (y in [0, 0.20] m) \
             is pinned along its back edge (pin_mode = 'Top Edge') and clamped horizontally between a fixed \
             rigid Table and Clamp plate, replicating a Peirce (1930) cantilever stiffness tester with a \
             free overhang L = {l_ov:.2} m. The 3-case CaseSetup sweeps bending rigidity [B] across three \
             Peirce drape regimes characterized by bending length D = (B/(rho*t*g))^(1/3): \
             (1) Soft B = {b_soft:.1e} N*m -> D = {:.1} mm (L/D = {:.2}, heavy drape); \
             (2) Medium B = {b_med:.1e} N*m -> D = {:.1} mm (L/D = {:.2}, moderate elastica arch); \
             (3) Stiff B = {b_stiff:.1e} N*m -> D = {:.1} mm (L/D = {:.2}, small-deflection Euler-Bernoulli \
             scale w*L^4/(8*B) = {:.1} mm). Analytic check: tip sag decreases monotonically with B \
             (Cloth | max_disp: Soft > Medium > Stiff; Cloth | com_z: Soft < Medium < Stiff) with smooth \
             settling and decaying kinetic energy.",
            d_soft * 1e3,
            l_ov / d_soft,
            d_med * 1e3,
            l_ov / d_med,
            d_stiff * 1e3,
            l_ov / d_stiff,
            delta_eb_stiff * 1e3,
        ),
    );

    b.add(
        "vbd_body",
        "Cloth",
        240.0,
        160.0,
        &[
            ("kind", ch("Cloth Sheet")),
            ("dims", v3(w_strip, l_tot, t_cloth)),
            ("pos", v3(0.0, 0.0, 0.45)),
            ("nx", i(6)),
            ("ny", i(20)),
            ("nz", i(1)),
            ("rho", n(rho)),
            ("young", n(5.0e5)),
            ("nu", n(0.3)),
            ("bending", Value::Param("B".into())),
            ("damping", n(0.015)),
            ("substeps", i(4)),
            ("iterations", i(15)),
            ("pin_mode", ch("Top Edge")),
            ("friction", n(0.45)),
            ("floor_z", n(0.0)),
            ("self_collision", no()),
            ("contact_thickness", n(0.002)),
            ("coupled_bodies", txt("Table;Clamp")),
            ("backend", ch("Auto (GPU)")),
        ],
    );

    let table = b.add(
        "body",
        "Table",
        480.0,
        100.0,
        &[
            ("fixed", yes()),
            ("pos", v3(0.0, 0.10, 0.419)),
            ("collide", yes()),
            ("friction", n(0.50)),
        ],
    );
    b.set_geom(table, box_asset("Table", [0.0; 3], [0.24, 0.20, 0.06], [0.0; 3]));
    b.p.comp_mut(table).unwrap().material = Some("al_6061_t6".into());

    // Four grounded support legs under Table down to Floor (z = 0, visual-only / not in coupled_bodies)
    let cyl =
        |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    let foot = GeomOp::Cone { a: pv3([0.0; 3]), b: pv3([0.0, 0.0, 0.016]), ra: pnum(0.024), rb: pnum(0.014) };
    let leg_geom = b.add_geom(cad_union(
        "TableLeg",
        vec![("Levelling foot", foot), ("Shaft", cyl(0.0, 0.389, 0.012)), ("Top collar", cyl(0.365, 0.389, 0.018))],
    ));
    for (idx, (lx, ly)) in [
        (-0.10_f64, 0.02_f64),
        (0.10, 0.02),
        (-0.10, 0.18),
        (0.10, 0.18),
    ]
    .into_iter()
    .enumerate()
    {
        let leg = b.add(
            "body",
            &format!("TableLeg{}", idx + 1),
            680.0,
            60.0 + 65.0 * (idx as f32),
            &[("fixed", yes()), ("pos", v3(lx, ly, 0.0))],
        );
        b.bind_geom(leg, leg_geom);
        b.p.comp_mut(leg).unwrap().material = Some("steel_s355".into());
    }

    let clamp = b.add(
        "body",
        "Clamp",
        480.0,
        240.0,
        &[
            ("fixed", yes()),
            ("pos", v3(0.0, 0.10, 0.461)),
            ("collide", yes()),
            ("friction", n(0.50)),
        ],
    );
    b.set_geom(clamp, box_asset("Clamp", [0.0; 3], [0.24, 0.20, 0.02], [0.0; 3]));
    b.p.comp_mut(clamp).unwrap().material = Some("steel_s355".into());

    let floor = b.add(
        "floor",
        "Floor",
        360.0,
        340.0,
        &[("friction", n(0.45)), ("restitution", n(0.1))],
    );
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.05], [1.2, 1.2, 0.1], [0.0; 3]));

    b.p.cases.cases = vec![
        Case::new("Soft"),
        Case::new("Medium"),
        Case::new("Stiff"),
    ];
    b.p.cases.params = vec![CaseParam {
        name: "B".into(),
        unit: "N·m".into(),
        description: "cloth flexural bending rigidity".into(),
        values: vec![b_soft, b_med, b_stiff],
    }];

    b.note(
        80.0,
        40.0,
        "Peirce cantilever cloth strip (L = 0.20 m overhang): D = (B/(rho*t*g))^(1/3) = 29 / 86 / 217 mm across Soft / Medium / Stiff cases",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.0;
    s.dt = 5.0e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0, 0.0, -g];
    b.p
}
