use crate::prelude::*;
use omp_core::materials::{MaterialAppearance, PropLaw, find_builtin_material};

/// Liquid-metal Pb-17Li breeding blanket MHD duct conjugate heat transfer (`mhd_blanket_duct`)
/// at $B = 5\,\text{T}$ ($Ha \approx 5300 \gg 100$) with 2D cross-section $(u, b_x)$ solver
/// comparing insulating Shercliff walls ($c_H = 0$) against conducting Hunt walls ($c_H = 0.05$).
///
/// Analytic checks (Pb-17Li Jauch et al. 1986 correlations near $T_{\text{in}} = 600\,\text{K}$:
/// $\rho \approx 9806\,\text{kg/m}^3$, $\mu \approx 1.93\times 10^{-3}\,\text{Pa}\cdot\text{s}$,
/// $\sigma \approx 8.60\times 10^5\,\text{S/m}$, $c_p \approx 189.5\,\text{J/(kg}\cdot\text{K)}$):
/// - Hartmann number $Ha = B a \sqrt{\sigma/\mu} \approx 5.0 \times 0.05 \times \sqrt{8.60\times 10^5 / 1.93\times 10^{-3}} \approx 5280$.
/// - Total thermal load over $L = 2.0\,\text{m}$ ($A = 4ab = 0.01\,\text{m}^2$, $P_w = 4(a+b) = 0.40\,\text{m}$):
///   $Q = (q''_w P_w + q''' A) L = (3.5\times 10^5 \times 0.40 + 2.0\times 10^6 \times 0.01) \times 2.0 = 320\,\text{kW}$.
/// - Axial bulk enthalpy balance: $\Delta T_b = Q / (\dot{m} c_p) \approx 320\,000 / (20 \times 189.5) \approx 84.4\,\text{K}$
///   ($T_{\text{out}} \approx 684\,\text{K}$).
/// - Conducting Hartmann walls ($c_H = 0.05$, Hunt 1965) dramatically raise MHD pressure drop
///   compared to electrically insulating Shercliff walls ($c_H = 0$) and form high-velocity side-wall
///   Hunt jets (`2D peak-to-mean velocity` $> 1.5$).
pub fn build() -> Project {
    let mut b = B::new(
        "Liquid-metal blanket duct CHT - MHD pressure drop and heat removal",
        "Magnetohydrodynamic (MHD) rectangular blanket cooling duct study (`mhd_blanket_duct`) for \
         eutectic Pb-17Li liquid metal in a B = 5.0 T transverse magnetic field (L = 2.0 m, 2a × 2b = \
         0.10 × 0.10 m, mass flow 20 kg/s, T_inlet = 600 K from CoolantInlet, first-wall surface heat flux \
         q'' = 350 kW/m² from FirstWallFlux (280 kW over the 0.8 m² wetted wall), B = 5 T from TFCoils, \
         bore dimensions from the PbLiChannel flow-domain geometry (not a CFD run), \
         volumetric nuclear heating q''' = 2.0 MW/m³, 40 axial CHT cells, 2D coupled (u, b_x) quarter-duct \
         FVM cross-section enabled). Parametric cases compare electrically insulating walls (Shercliff 1953, \
         c_H = 0) against conducting Hartmann walls (Hunt 1965, c_H = 0.05). Analytic checks: at 600 K \
         Pb-17Li (σ ≈ 8.6×10⁵ S/m, μ ≈ 1.93 mPa·s) yields Ha = B·a·√(σ/μ) ≈ 5300 at the inlet and ≈ 5660 at the duct \
         mid-point where the duct solver evaluates it (>> 100); total heat \
         removed Q = (q''·P_w + q'''·A)·L = 320 kW produces ΔT_bulk = Q/(ṁ·c_p) ≈ 84.4 K (T_out ≈ 684 K); \
         conducting Hartmann walls (c_H = 0.05) increase Lorentz braking pressure drop by over an order of \
         magnitude relative to insulating Shercliff walls and induce pronounced Hunt side-wall velocity jets.",
    );

    b.note(
        60.0,
        35.0,
        "Pb-17Li blanket duct at B = 5 T (Ha ~ 5300): BlanketFirstWall + TFCoils + FirstWallFlux + CoolantInlet + PbLiChannel -> PbLiBlanketDuct.",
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

    // 3. Copper B_z = 5 T transverse-field Helmholtz magnet coil pairs above & below the Hartmann walls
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

    // 4. First-wall surface heat load (280 kW = 350 kW/m^2 * 0.40 m * 2.0 m) & 600 K coolant inlet temperature
    let fw_flux = b.add(
        "th_heat_source",
        "FirstWallFlux",
        280.0,
        345.0,
        &[("P", fc(2.8e5))],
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
            ("solve_2d_profile", yes()),
        ],
    );
    if let Some(c) = b.p.comp_mut(duct) {
        c.size = Some([144.0, 82.0]);
    }

    // The duct reads its inputs from the wiring (and has no duplicate attributes): bore length / 2a / 2b from the
    // PbLiChannel bounding box (2.0 x 0.10 x 0.10 m), B from TFCoils (Br = 5 T), wall heat flux from FirstWallFlux
    // (P / wetted area = 280 kW / 0.8 m^2 = 350 kW/m^2) and the inlet temperature from CoolantInlet (600 K).
    // The Static study runs the duct solver only; PbLiChannel is not meshed or run as a CFD domain here.
    b.con(wall, "duct", duct, "duct");
    b.con(tf_coils, "domain", duct, "magnetic");
    b.con(pbli_ch, "objects", duct, "fluid");
    b.con(fw_flux, "node", duct, "thermal");
    b.con(inlet_temp, "node", duct, "thermal");

    b.p.cases.cases = vec![
        Case { name: "Insulating walls (Shercliff, c_H = 0)".into(), active: true },
        Case { name: "Conducting walls (Hunt, c_H = 0.05)".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "c_H".into(),
        unit: "-".into(),
        description: "Hartmann wall electrical conductance ratio".into(),
        values: vec![0.0, 0.05],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
