use crate::prelude::*;
use omp_core::materials::{MaterialAppearance, PropLaw, find_builtin_material};

/// Liquid-metal Pb-17Li breeding blanket MHD duct with conjugate heat transfer (`mhd_blanket_duct`) at `B = 5 T`
/// (`Ha ~ 5400`), comparing insulating walls (`c_H = 0`, Shercliff 1953), a thin conducting wall (`c_H = 0.05`, Hunt
/// 1965) and a bare steel wall (`c_H = 0.36`, about the 14 mm wall that is drawn).
///
/// Analytic checks (Pb-17Li property correlations of Jauch et al. 1986 at the duct mid-point temperature):
/// - Hartmann number `Ha = B a sqrt(sigma / mu)` with half width `a = 0.05 m`, about 5400.
/// - Thermal load over `L = 2.0 m`: `Q = P_w,first + q''' A L = 70 kW + 2.0e6 * 0.01 * 2.0 = 110 kW`, where `70 kW` is
///   `350 kW/m^2` on the one `0.1 m x 2 m` side that faces the plasma. The duct model spreads it over the wetted
///   perimeter (`87.5 kW/m^2`).
/// - Bulk enthalpy balance: `dT = Q / (m_dot c_p) = 110 000 / (20 * 189.5) = 29 K`, outlet `629 K`.
///
/// The 2D cross-section solver is off: its fixed uniform grid does not resolve the Hartmann layer (`a / Ha`, about
/// `9 um`) or the side layers (about `0.7 mm`).
pub fn build() -> Project {
    let mut b = B::new(
        "Liquid-metal blanket duct CHT - MHD pressure drop and heat removal",
        "How much pumping pressure does a magnetic field cost a liquid-metal cooled fusion blanket, and how much does an \
insulating wall save? Three cases change only the electrical conductance of the duct wall; you see pressure drop, \
pumping power and the coolant and wall temperatures along the duct.\n\n\
Model: eutectic Pb-17Li at 20 kg/s and 600 K inlet in a 0.10 x 0.10 x 2.0 m duct in a 5 T transverse field \
(Hartmann number about 5400), with 2.0 MW/m³ nuclear heating and 350 kW/m² on the side that faces the plasma \
(70 kW, spread around the perimeter by this 1D axial model of 40 cells). Walls: insulating (Shercliff 1953), \
conductance ratio 0.05 (about 2 mm of steel behind an imperfect insulator, Hunt 1965) and 0.36 (bare 14 mm steel \
wall). The drawn duct and the magnet are schematic and supply dimensions and field.\n\n\
Results: pressure drop 1.6 kPa insulating, 205 kPa at 0.05 and 340 kPa for the bare wall (pumping power 3 W to \
700 W), which is the argument for an insulating insert. Outlet temperature 629 K and peak wall temperature 663 K in \
all cases: the heat transfer model uses a fixed Nusselt number, so the field does not change the cooling here. \
Checks: the outlet temperature follows Q / (m c_p) = 29 K above the inlet. Velocity profiles are not computed \
(the layers at this field are far thinner than the cross-section grid).",
    );

    b.note(
        60.0,
        35.0,
        "Pb-17Li blanket duct at B = 5 T (Ha ~ 5400): BlanketFirstWall + TFCoils + FirstWallFlux + CoolantInlet + PbLiChannel -> PbLiBlanketDuct.",
    );

    // Register authentic PBR materials: semi-transparent cutaway RAFM blanket steel, Pb-17Li liquid metal & copper TF coils
    if let Some(mut steel) = find_builtin_material("steel_aisi304") {
        steel.id = "rafm_blanket_steel".into();
        steel.name = "Brushed RAFM Ferritic Blanket Steel (Cutaway)".into();
        steel.color = [176, 184, 194, 92];
        steel.appearance = Some(MaterialAppearance {
            color: [176, 184, 194, 92],
            metallic: 0.82,
            roughness: 0.24,
            opacity: 0.32,
            transmission: 0.45,
            ..Default::default()
        });
        b.p.materials.push(steel);
    }
    if let Some(mut pbli) = find_builtin_material("steel_aisi304") {
        pbli.id = "pbli_liquid_metal".into();
        pbli.name = "Eutectic Pb-17Li Liquid Metal (600 K)".into();
        pbli.color = [168, 182, 198, 255];
        pbli.rho = PropLaw::Const(9806.0);
        pbli.k_th = PropLaw::Const(16.0);
        pbli.cp = PropLaw::Const(189.5);
        pbli.sigma_el = PropLaw::Const(8.60e5);
        pbli.appearance = Some(MaterialAppearance {
            color: [168, 182, 198, 255],
            metallic: 0.94,
            roughness: 0.12,
            ..Default::default()
        });
        b.p.materials.push(pbli);
    }
    if let Some(cu) = find_builtin_material("cu_c11000") {
        b.p.materials.push(cu);
    }

    // 1. RAFM ferritic steel blanket duct shell (semi-transparent cutaway so Pb-17Li core is visible)
    let wall = b.add(
        "fe_solid",
        "BlanketFirstWall",
        140.0,
        210.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(200.0e9)),
            ("nu", n(0.30)),
            ("rho", n(7800.0)),
            ("k", n(30.0)),
            ("cp", n(520.0)),
            ("alpha", n(1.15e-5)),
            ("T0", n(600.0)),
            ("gravity", no()),
        ],
    );
    let mut wall_feats: Vec<GeomFeature> = Vec::new();
    let mut push_wall = |name: &str, shape: GeomOp| {
        let id = (wall_feats.len() + 1) as u32;
        wall_feats.push(GeomFeature {
            id,
            name: name.into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape,
        });
    };
    push_wall("FirstWallPlate", GeomOp::Box { center: pv3([1.0, 0.0, 0.058]), size: pv3([2.0, 0.124, 0.014]), rot_deg: pv3([0.0; 3]) });
    push_wall("BackWallPlate", GeomOp::Box { center: pv3([1.0, 0.0, -0.058]), size: pv3([2.0, 0.124, 0.014]), rot_deg: pv3([0.0; 3]) });
    push_wall("SideWallNegY", GeomOp::Box { center: pv3([1.0, -0.058, 0.0]), size: pv3([2.0, 0.014, 0.116]), rot_deg: pv3([0.0; 3]) });
    push_wall("SideWallPosY", GeomOp::Box { center: pv3([1.0, 0.058, 0.0]), size: pv3([2.0, 0.014, 0.116]), rot_deg: pv3([0.0; 3]) });
    push_wall("InletFlange", GeomOp::Box { center: pv3([0.012, 0.0, 0.0]), size: pv3([0.024, 0.170, 0.170]), rot_deg: pv3([0.0; 3]) });
    push_wall("OutletFlange", GeomOp::Box { center: pv3([1.988, 0.0, 0.0]), size: pv3([0.024, 0.170, 0.170]), rot_deg: pv3([0.0; 3]) });
    push_wall("InletManifoldPipe", GeomOp::Cylinder { a: pv3([-0.14, 0.0, 0.0]), b: pv3([0.0, 0.0, 0.0]), radius: pnum(0.044) });
    push_wall("OutletManifoldPipe", GeomOp::Cylinder { a: pv3([2.0, 0.0, 0.0]), b: pv3([2.14, 0.0, 0.0]), radius: pnum(0.044) });
    let wall_next_id = (wall_feats.len() + 1) as u32;
    let wall_asset = GeometryAsset {
        name: "BlanketFirstWallCAD".into(),
        dim: GeomDim::D3,
        features: wall_feats,
        interfaces: vec![all_iface("duct")],
        next_feature_id: wall_next_id,
        ..Default::default()
    };
    b.set_geom_mesh(wall, wall_asset, ElemShape::Tet4, 0.05, 0.02, 1.3);
    if let Some(c) = b.p.comp_mut(wall) {
        c.material = Some("rafm_blanket_steel".into());
    }

    // 2. Silver-mercury Pb-17Li liquid-metal flow core (2.0 m x 0.10 x 0.10 m) with inlet/outlet diffuser cones
    let pbli_ch = b.add(
        "cfd_domain",
        "PbLiChannel",
        620.0,
        210.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("fluid", ch("Custom")),
            ("rho", n(9806.0)),
            ("nu", n(1.97e-7)),
        ],
    );
    let mut pbli_feats: Vec<GeomFeature> = Vec::new();
    let mut push_pbli = |name: &str, shape: GeomOp| {
        let id = (pbli_feats.len() + 1) as u32;
        pbli_feats.push(GeomFeature {
            id,
            name: name.into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape,
        });
    };
    push_pbli("PbLiLiquidCore", GeomOp::Box { center: pv3([1.0, 0.0, 0.0]), size: pv3([2.00, 0.100, 0.100]), rot_deg: pv3([0.0; 3]) });
    push_pbli("PbLiInletJet", GeomOp::Cone { a: pv3([-0.16, 0.0, 0.0]), b: pv3([0.0, 0.0, 0.0]), ra: pnum(0.036), rb: pnum(0.048) });
    push_pbli("PbLiOutletJet", GeomOp::Cone { a: pv3([2.0, 0.0, 0.0]), b: pv3([2.16, 0.0, 0.0]), ra: pnum(0.048), rb: pnum(0.036) });
    let pbli_next_id = (pbli_feats.len() + 1) as u32;
    let pbli_asset = GeometryAsset {
        name: "PbLiFlowCoreCAD".into(),
        dim: GeomDim::D3,
        features: pbli_feats,
        next_feature_id: pbli_next_id,
        ..Default::default()
    };
    b.set_geom(pbli_ch, pbli_asset);
    if let Some(c) = b.p.comp_mut(pbli_ch) {
        c.material = Some("pbli_liquid_metal".into());
    }

    // 3. Schematic B_z = 5 T transverse-field coil pairs above and below the Hartmann walls (such small coils could not
    // make this field; the magnet component only gives the duct its flux density)
    let tf_coils = b.add(
        "mag_magnet",
        "TFCoils",
        380.0,
        90.0,
        &[
            ("grade", ch("Custom")),
            ("Br", n(5.0)),
            ("mu_rec", n(1.0)),
        ],
    );
    let mut coil_feats: Vec<GeomFeature> = Vec::new();
    for (k, (cx, cz)) in [
        (0.45, 0.115),
        (0.45, -0.115),
        (1.00, 0.115),
        (1.00, -0.115),
        (1.55, 0.115),
        (1.55, -0.115),
    ]
    .iter()
    .enumerate()
    {
        coil_feats.push(GeomFeature {
            id: (k + 1) as u32,
            name: match k {
                0 => "TFCoilTop1",
                1 => "TFCoilBot1",
                2 => "TFCoilTop2",
                3 => "TFCoilBot2",
                4 => "TFCoilTop3",
                _ => "TFCoilBot3",
            }
            .into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Torus {
                center: pv3([*cx, 0.0, *cz]),
                axis: pv3([0.0, 0.0, 1.0]),
                major: pnum(0.185),
                minor: pnum(0.020),
            },
        });
    }
    let coil_next_id = (coil_feats.len() + 1) as u32;
    let coil_asset = GeometryAsset {
        name: "TFHelmholtzCoilsCAD".into(),
        dim: GeomDim::D3,
        features: coil_feats,
        next_feature_id: coil_next_id,
        ..Default::default()
    };
    b.set_geom(tf_coils, coil_asset);
    if let Some(c) = b.p.comp_mut(tf_coils) {
        c.material = Some("cu_c11000".into());
    }

    // 4. First-wall surface heat load (70 kW = 350 kW/m^2 * 0.10 m * 2.0 m, one side) & 600 K coolant inlet temperature
    let fw_flux = b.add(
        "th_heat_source",
        "FirstWallFlux",
        280.0,
        345.0,
        &[("P", fc(7.0e4))],
    );
    let inlet_temp = b.add(
        "th_temperature",
        "CoolantInlet",
        480.0,
        345.0,
        &[("T", fc(600.0))],
    );

    let duct = b.add(
        "mhd_blanket_duct",
        "PbLiBlanketDuct",
        380.0,
        210.0,
        &[
            ("fluid", ch("Pb-17Li")),
            ("wall_conductance", Value::Param("c_H".into())),
            ("mass_flow", n(20.0)),
            ("vol_heat", n(2.0e6)),
            ("n_axial", i(40)),
            ("solve_2d_profile", no()),
        ],
    );
    if let Some(c) = b.p.comp_mut(duct) {
        c.size = Some([144.0, 82.0]);
    }

    // The duct reads its inputs from the wiring (and has no duplicate attributes): bore length / 2a / 2b from the
    // PbLiChannel bounding box (2.0 x 0.10 x 0.10 m), B from TFCoils (Br = 5 T), wall heat flux from FirstWallFlux
    // (P / wetted area = 70 kW / 0.8 m^2 = 87.5 kW/m^2) and the inlet temperature from CoolantInlet (600 K).
    // The Static study runs the duct solver only; PbLiChannel is not meshed or run as a CFD domain here.
    b.con(wall, "duct", duct, "duct");
    b.con(tf_coils, "domain", duct, "magnetic");
    b.con(pbli_ch, "objects", duct, "fluid");
    b.con(fw_flux, "node", duct, "thermal");
    b.con(inlet_temp, "node", duct, "thermal");

    b.p.cases.cases = vec![
        Case::new("Insulating walls (Shercliff, c_H = 0)"),
        Case::new("Conducting walls (Hunt, c_H = 0.05)"),
        Case::new("Bare steel wall (c_H = 0.36)"),
    ];
    b.p.cases.params = vec![CaseParam {
        name: "c_H".into(),
        unit: "-".into(),
        description: "Hartmann wall electrical conductance ratio".into(),
        values: vec![0.0, 0.05, 0.36],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
