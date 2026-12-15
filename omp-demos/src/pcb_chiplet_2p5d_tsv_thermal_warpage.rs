#![allow(unused_imports)]
use super::*;
use omp_core::delphi_dc::DELPHI_MODES;
use omp_core::fe::ElemShape;
use omp_core::geom::{BoolOpOrMod, GeomDim, GeomFeature, GeomOp, GeometryAsset};
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};
use omp_core::pcb::chiplet::{
    TsvArraySpec, WarpageLayer, compute_multilayer_warpage, homogenize_tsv_interposer,
};

fn push_pbr_mat(
    b: &mut B,
    base_id: &str,
    id: &str,
    name: &str,
    color: [u8; 4],
    metallic: f32,
    roughness: f32,
) {
    if let Some(mut m) = find_builtin_material(base_id) {
        m.id = id.into();
        m.name = name.into();
        m.color = color;
        m.appearance = Some(MaterialAppearance {
            color,
            metallic,
            roughness,
            ..Default::default()
        });
        b.p.materials.push(m);
    }
}

fn cad_union(name: &str, shapes: Vec<(&str, GeomOp)>) -> GeometryAsset {
    let features: Vec<GeomFeature> = shapes
        .into_iter()
        .enumerate()
        .map(|(i, (fname, shape))| GeomFeature {
            id: (i + 1) as u32,
            name: fname.into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape,
        })
        .collect();
    let next_feature_id = (features.len() + 1) as u32;
    GeometryAsset {
        name: name.into(),
        dim: GeomDim::D3,
        features,
        next_feature_id,
        ..Default::default()
    }
}

/// 2.5D chiplet-on-TSV-interposer 0D+3D co-simulation: 7-port DELPHI compact thermal package,
/// homogenized TSV thermal spreading, SAC305 micro-bump + LESIT power-cycling life monitors,
/// and 3D thermo-elastic interposer/substrate CTE warpage (`fe_solid`, Hexa 8 multiphysics).
///
/// Analytic checks:
/// 1. TSV interposer homogenization (`TsvArraySpec::default()`: 50 um pitch, 10 um Cu TSV, 0.5 um SiO2
///    liner) gives effective through-plane conductivity k_z = 155.1 W/(m*K) across a 100 um interposer
///    over a 10 x 10 mm compute chiplet footprint (A = 1e-4 m^2):
///    R_tsv = t / (k_z * A) = 1e-4 / (155.1 * 1e-4) = 0.00645 K/W.
/// 2. ComputeChiplet (7-port DELPHI Star+Shunt, cyclic 20 W <-> 80 W workload over 600 s periods) and
///    HBM_Chiplet (2-Resistor, steady 15 W) reject heat upward into a 305 K liquid cold plate and
///    downward through TSVs + micro-bumps + organic substrate to a 315 K PCB sink.
/// 3. Multilayer Timoshenko/CLT CTE warpage (`compute_multilayer_warpage`) for a 0.10 mm Si interposer
///    (E = 130 GPa, alpha = 2.6 ppm/K) bonded to a 0.80 mm organic ABF substrate (E = 18 GPa,
///    alpha = 15 ppm/K) over a 40 K operating swing across a 34 mm diagonal yields reference thermal bow;
///    the 3D thermo-elastic `SiInterposer3D` (`Hexa 8`, 24 x 24 x 10 mm homogenized package coupon)
///    captures cyclic vertical thermal-gradient curling at `WarpageProbe`.
/// 4. `MicroBumpLife` (SAC305 Norris-Landzberg) and `PowerCycleLife` (LESIT) rainflow-count micro-bump
///    and die-junction swings over the 4-cycle mission profile.
pub fn build() -> Project {
    let tsv = homogenize_tsv_interposer(&TsvArraySpec::default());
    let r_tsv_interposer = 100e-6 / (tsv.k_z_w_mk * 1.0e-4);

    // Analytic bilayer CLT warpage check (Si TSV interposer on organic ABF substrate, Delta_T = +40 K)
    let stack = vec![
        WarpageLayer {
            name: "OrganicABF_Substrate".into(),
            thickness_mm: 0.80,
            e_gpa: 18.0,
            nu: 0.30,
            cte_ppm_k: 15.0,
        },
        WarpageLayer {
            name: "Si_TSV_Interposer".into(),
            thickness_mm: 0.10,
            e_gpa: tsv.e_xy_gpa,
            nu: 0.28,
            cte_ppm_k: tsv.cte_xy_ppm_k,
        },
    ];
    let warp_ref = compute_multilayer_warpage(&stack, 40.0, 34.0).ok();
    let warp_um = warp_ref.as_ref().map(|w| w.warpage_um.abs()).unwrap_or(45.0);

    let mut b = B::new(
        "2.5D chiplet interposer - TSV thermal spreading, micro-bump fatigue and 3D CTE warpage",
        &format!(
            "0D+3D heterogeneous 2.5D chiplet packaging thermal, reliability, and thermo-elastic warpage \
co-simulation. Top/middle 0D thermal network couples a 7-port DELPHI Star+Shunt ComputeChiplet (cyclic \
20 W <-> 80 W workload over 600 s periods) and a 2-Resistor HBM_Chiplet (steady 15 W) through a 100 um \
homogenized copper-TSV silicon interposer (k_z = {:.1} W/(m*K), k_xy = {:.1} W/(m*K), R_tsv = {:.4} K/W) \
to a 305 K liquid cold plate above and micro-bumps + organic substrate + 315 K PCB sink below. \
SAC305 Norris-Landzberg (MicroBumpLife) and LESIT bond-wire/die-attach (PowerCycleLife) monitors \
rainflow-count thermal cycles. Bottom 3D thermo-elastic FEA (SiInterposer3D, Hexa 8 multiphysics, \
24 x 24 x 10 mm homogenized package coupon with E_eff = {:.1} GPa, alpha_eff = {:.2} ppm/K) resolves \
cyclic top-surface die heating against 315 K bottom substrate clamping and 305 K top cold-plate \
convection, measuring 3D thermo-elastic bow at WarpageProbe. Analytic checks: CLT bilayer warpage for \
a 40 K excursion across 34 mm diagonal is {:.1} um; compute chiplet cycles Delta_T_bump ~ 35-45 K.",
            tsv.k_z_w_mk,
            tsv.k_xy_w_mk,
            r_tsv_interposer,
            tsv.e_xy_gpa * 0.45,
            tsv.cte_xy_ppm_k * 3.0,
            warp_um,
        ),
    );

    // Cyclic compute chiplet workload (4 cycles over 2400 s)
    let p_compute = FnSpec::Table {
        pts: vec![
            [0.0, 20.0],
            [300.0, 80.0],
            [600.0, 20.0],
            [900.0, 80.0],
            [1200.0, 20.0],
            [1500.0, 80.0],
            [1800.0, 20.0],
            [2100.0, 80.0],
            [2400.0, 20.0],
        ],
    };

    // ------------------------------------------------------------------ Lane 1: 0D DELPHI Star+Shunt & 2R chiplet thermal network
    let compute_die = b.add(
        "th_delphi",
        "ComputeChiplet",
        80.0,
        120.0,
        &[
            ("mode", ch(DELPHI_MODES[1])),
            ("p_diss", f(p_compute)),
            ("c_j", n(1.2)),
            ("T0", n(310.0)),
            ("r_j_ti", n(0.35)),
            ("r_j_to", n(1.40)),
            ("r_j_bi", n(0.85)),
            ("r_j_bo", n(2.20)),
            ("r_j_s", n(8.0)),
            ("r_j_l", n(6.0)),
            ("r_ti_to", n(1.8)),
            ("r_bi_bo", n(2.5)),
            ("r_to_s", n(6.0)),
            ("r_bo_l", n(5.0)),
            ("r_s_l", n(10.0)),
        ],
    );
    let hbm_die = b.add(
        "th_delphi",
        "HBM_Chiplet",
        80.0,
        340.0,
        &[
            ("mode", ch(DELPHI_MODES[0])),
            ("p_diss", f(FnSpec::Const { v: 15.0 })),
            ("c_j", n(1.5)),
            ("T0", n(310.0)),
            ("r_jc", n(0.50)),
            ("r_jb", n(1.10)),
        ],
    );

    // Top TIM -> Cold Plate
    let tim_c = b.add(
        "th_conduction",
        "TIM_Compute",
        320.0,
        60.0,
        &[("mode", ch("Thermal resistance")), ("r", n(0.25))],
    );
    let tim_c_outer = b.add(
        "th_conduction",
        "TIM_OuterRing",
        320.0,
        140.0,
        &[("mode", ch("Thermal resistance")), ("r", n(0.60))],
    );
    let tim_h = b.add(
        "th_conduction",
        "TIM_HBM",
        320.0,
        280.0,
        &[("mode", ch("Thermal resistance")), ("r", n(0.35))],
    );
    let cold_plate = b.add(
        "th_temperature",
        "ColdPlate_305K",
        560.0,
        100.0,
        &[("T", f(FnSpec::Const { v: 305.0 }))],
    );

    // Bottom TSV interposer + micro-bump node + lateral spreading + organic substrate -> PCB sink
    let r_tsv_c = b.add(
        "th_conduction",
        "TSV_Compute",
        320.0,
        210.0,
        &[("mode", ch("Thermal resistance")), ("r", n(r_tsv_interposer + 0.20))],
    );
    let r_tsv_h = b.add(
        "th_conduction",
        "TSV_HBM",
        320.0,
        360.0,
        &[("mode", ch("Thermal resistance")), ("r", n(r_tsv_interposer + 0.25))],
    );
    let ubump_node = b.add(
        "th_mass",
        "MicroBumpZone",
        540.0,
        220.0,
        &[("mode", ch("Heat capacity")), ("c", n(4.0)), ("T0", n(312.0))],
    );
    let r_lat = b.add(
        "th_conduction",
        "InterposerSpread",
        540.0,
        340.0,
        &[("mode", ch("Thermal resistance")), ("r", n(1.5))],
    );
    let sub_node = b.add(
        "th_mass",
        "SubstrateZone",
        740.0,
        340.0,
        &[("mode", ch("Heat capacity")), ("c", n(6.0)), ("T0", n(312.0))],
    );
    let r_sub = b.add(
        "th_conduction",
        "OrganicSubstrate",
        740.0,
        220.0,
        &[("mode", ch("Thermal resistance")), ("r", n(1.8))],
    );
    let pcb_sink = b.add(
        "th_temperature",
        "PCB_Sink_315K",
        940.0,
        220.0,
        &[("T", f(FnSpec::Const { v: 315.0 }))],
    );

    // ------------------------------------------------------------------ Lane 2: Reliability monitors
    b.add(
        "ctl_life_solder",
        "MicroBumpLife",
        940.0,
        330.0,
        &[
            ("meas", txt("MicroBumpZone | temperature")),
            ("preset", ch("SAC305 (Pan et al.)")),
            ("n_ref", n(3000.0)),
            ("dt_ref", n(165.0)),
            ("f_ref", n(24.0)),
            ("tmax_ref", n(398.15)),
            ("gate", n(2.0)),
            ("cycles_per_day", n(24.0)),
        ],
    );
    b.add(
        "ctl_life_bondwire",
        "PowerCycleLife",
        940.0,
        430.0,
        &[
            ("meas", txt("ComputeChiplet | temperature")),
            ("model", ch(omp_core::life::monitor::WIRE_MODELS[0])),
            ("a", n(3.025e5)),
            ("alpha", n(-5.039)),
            ("ea_ev", n(0.6172852)),
            ("gate", n(2.0)),
        ],
    );

    // ------------------------------------------------------------------ Lane 3: 3D Thermo-elastic interposer/substrate warpage FEA
    let e_eff = tsv.e_xy_gpa * 0.45e9; // composite interposer + organic substrate effective modulus
    let alpha_eff = tsv.cte_xy_ppm_k * 3.0e-6; // effective mismatch CTE
    let interposer_3d = b.add(
        "fe_solid",
        "SiInterposer3D",
        420.0,
        580.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(e_eff)),
            ("nu", n(0.29)),
            ("rho", n(2300.0)),
            ("k", n(tsv.k_xy_w_mk * 0.35)),
            ("cp", n(850.0)),
            ("alpha", n(alpha_eff)),
            ("T0", n(312.0)),
            ("gravity", Value::Bool(false)),
        ],
    );
    b.set_geom_mesh(
        interposer_3d,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.024, 0.024, 0.010],
            vec![
                plane_iface("anchor", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_iface("bottom", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                plane_iface("top", [0.0, 0.0, 0.010], [0.0, 0.0, 1.0]),
                near_iface("free_edge", [0.024, 0.012, 0.010]),
            ],
            0.004,
        ),
        ElemShape::Hex8,
        0.004,
        0.004,
        1.3,
    );

    b.fix(interposer_3d, "anchor", 160.0, 520.0);
    let sub_t_bc = b.add(
        "temperature_bc",
        "SubstrateRefTemp",
        160.0,
        640.0,
        &[("T", fc(315.0))],
    );
    b.con(sub_t_bc, "surface", interposer_3d, "bottom");

    // Cyclic compute die heat flux on top face (20-80 W across 24 x 24 mm footprint = 34.7-138.9 kW/m^2)
    let area_top = 0.024 * 0.024;
    let q_die = FnSpec::Table {
        pts: vec![
            [0.0, 20.0 / area_top],
            [300.0, 80.0 / area_top],
            [600.0, 20.0 / area_top],
            [900.0, 80.0 / area_top],
            [1200.0, 20.0 / area_top],
            [1500.0, 80.0 / area_top],
            [1800.0, 20.0 / area_top],
            [2100.0, 80.0 / area_top],
            [2400.0, 20.0 / area_top],
        ],
    };
    let flux_bc = b.add("heat_flux_bc", "DieFootprintFlux", 420.0, 460.0, &[("q", f(q_die))]);
    b.con(flux_bc, "surface", interposer_3d, "top");

    let cp_conv = b.add(
        "convection_bc",
        "ColdPlateConv",
        660.0,
        520.0,
        &[("h", n(4000.0)), ("Tinf", fc(305.0))],
    );
    b.con(cp_conv, "surface", interposer_3d, "top");

    let warp_probe = b.add("point_probe", "WarpageProbe", 660.0, 640.0, &[]);
    b.con(warp_probe, "at", interposer_3d, "free_edge");

    // ------------------------------------------------------------------ PBR materials & 3D 2.5D chiplet package CAD stack
    push_pbr_mat(&mut b, "silicon", "chiplet_si_indigo", "Metallic-Indigo Silicon Interposer & Dies", [48, 58, 78, 255], 0.65, 0.15);
    push_pbr_mat(&mut b, "fr4_tg170", "pcb_emerald_fr4", "Emerald-Green FR-4 PCB Substrate", [24, 112, 62, 255], 0.05, 0.42);
    push_pbr_mat(&mut b, "cu_c11000", "microbump_gold", "Gold Micro-Bump & Bondpad Array", [228, 184, 58, 255], 0.95, 0.18);
    if let Some(mut m) = find_builtin_material("cu_c11000") {
        m.id = "copper_ihs_cutaway".into();
        m.name = "Semi-Transparent Cutaway Copper IHS Cold Plate".into();
        m.color = [214, 128, 86, 255];
        m.appearance = Some(MaterialAppearance {
            color: [214, 128, 86, 255],
            metallic: 0.72,
            roughness: 0.22,
            opacity: 0.42,
            transmission: 0.45,
            ior: 1.50,
            ..Default::default()
        });
        b.p.materials.push(m);
    }

    b.p.comp_mut(interposer_3d).unwrap().material = Some("chiplet_si_indigo".into());

    let board_gnd = b.add("ground", "PackageBoardMount", 780.0, 520.0, &[]);
    let add_stack_body = |b: &mut B, name: &str, parent: u32, px: f32, py: f32, mat: &str, asset: GeometryAsset| -> u32 {
        let id = b.add(
            "body",
            name,
            px,
            py,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(0.05)),
                ("com", v3(0.0, 0.0, 0.0)),
                ("inertia", v3(1e-5, 1e-5, 1e-5)),
                ("pos", v3(0.0, 0.0, 0.0)),
                ("collide", no()),
            ],
        );
        b.set_geom(id, asset);
        b.p.comp_mut(id).unwrap().material = Some(mat.into());
        let fj = b.add("fixed_joint", &format!("{name}Weld"), px - 60.0, py, &[]);
        b.con(fj, "A", id, "frame");
        b.con(fj, "B", parent, "frame");
        id
    };

    // Emerald-green FR-4 carrier PCB with corner mounting standoffs & edge connector strip
    let pcb_feats = vec![
        ("CarrierPCB", GeomOp::Box { center: pv3([0.012, 0.012, -0.0036]), size: pv3([0.044, 0.044, 0.0032]), rot_deg: pv3([0.0; 3]) }),
        ("EdgeConnector", GeomOp::Box { center: pv3([0.012, -0.0115, -0.0036]), size: pv3([0.032, 0.004, 0.0036]), rot_deg: pv3([0.0; 3]) }),
        ("Standoff1", GeomOp::Cylinder { a: pv3([-0.007, -0.007, -0.007]), b: pv3([-0.007, -0.007, -0.002]), radius: pnum(0.0022) }),
        ("Standoff2", GeomOp::Cylinder { a: pv3([0.031, -0.007, -0.007]), b: pv3([0.031, -0.007, -0.002]), radius: pnum(0.0022) }),
        ("Standoff3", GeomOp::Cylinder { a: pv3([-0.007, 0.031, -0.007]), b: pv3([-0.007, 0.031, -0.002]), radius: pnum(0.0022) }),
        ("Standoff4", GeomOp::Cylinder { a: pv3([0.031, 0.031, -0.007]), b: pv3([0.031, 0.031, -0.002]), radius: pnum(0.0022) }),
    ];
    let pcb_body = add_stack_body(&mut b, "MotherboardPCB3D", board_gnd, 900.0, 520.0, "pcb_emerald_fr4", cad_union("MotherboardPCB3D", pcb_feats));

    // SAC305 BGA solder ball grid welded onto carrier PCB beneath SiInterposer3D
    let mut bga_feats: Vec<(&str, GeomOp)> = Vec::new();
    for ix in 0..4usize {
        for iy in 0..4usize {
            let x = 0.003 + 0.006 * ix as f64;
            let y = 0.003 + 0.006 * iy as f64;
            bga_feats.push(("BGABall", GeomOp::Sphere { center: pv3([x, y, -0.001]), radius: pnum(0.00105) }));
        }
    }
    let bga_body = add_stack_body(&mut b, "BGASolderBalls3D", pcb_body, 900.0, 600.0, "solder_sac305", cad_union("BGASolderBalls3D", bga_feats));

    // Bright gold C4 micro-bump pillars & perimeter bondpad frame above SiInterposer3D
    let mut bump_feats: Vec<(&str, GeomOp)> = vec![
        ("BondpadRailY0", GeomOp::Box { center: pv3([0.012, 0.0015, 0.0103]), size: pv3([0.022, 0.0012, 0.0006]), rot_deg: pv3([0.0; 3]) }),
        ("BondpadRailY1", GeomOp::Box { center: pv3([0.012, 0.0225, 0.0103]), size: pv3([0.022, 0.0012, 0.0006]), rot_deg: pv3([0.0; 3]) }),
    ];
    for ix in 0..5usize {
        for iy in 0..3usize {
            let x = 0.004 + 0.004 * ix as f64;
            let y = 0.006 + 0.006 * iy as f64;
            bump_feats.push((
                "MicroBump",
                GeomOp::Cylinder { a: pv3([x, y, 0.0100]), b: pv3([x, y, 0.0109]), radius: pnum(0.00055) },
            ));
        }
    }
    let bump_body = add_stack_body(&mut b, "MicroBumpArray3D", bga_body, 900.0, 680.0, "microbump_gold", cad_union("MicroBumpArray3D", bump_feats));

    // Heterogeneous 2.5D silicon chiplets welded onto micro-bump array: central Compute die + twin HBM stacks
    let die_feats = vec![
        ("ComputeDie", GeomOp::Box { center: pv3([0.012, 0.012, 0.0120]), size: pv3([0.0095, 0.0110, 0.0022]), rot_deg: pv3([0.0; 3]) }),
        ("ComputeDieCap", GeomOp::Box { center: pv3([0.012, 0.012, 0.0133]), size: pv3([0.0085, 0.0100, 0.0005]), rot_deg: pv3([0.0; 3]) }),
        ("HBMStackLeft", GeomOp::Box { center: pv3([0.0042, 0.012, 0.0121]), size: pv3([0.0044, 0.0105, 0.0024]), rot_deg: pv3([0.0; 3]) }),
        ("HBMStackRight", GeomOp::Box { center: pv3([0.0198, 0.012, 0.0121]), size: pv3([0.0044, 0.0105, 0.0024]), rot_deg: pv3([0.0; 3]) }),
    ];
    let die_body = add_stack_body(&mut b, "ChipletDies3D", bump_body, 1100.0, 560.0, "chiplet_si_indigo", cad_union("ChipletDies3D", die_feats));

    // Semi-transparent cutaway copper IHS cold-plate micro-fin block welded above chiplets
    let mut ihs_feats: Vec<(&str, GeomOp)> = vec![
        ("CopperIHSBase", GeomOp::Box { center: pv3([0.012, 0.0165, 0.0156]), size: pv3([0.025, 0.013, 0.0022]), rot_deg: pv3([0.0; 3]) }),
        ("CoolantPortIn", GeomOp::Cylinder { a: pv3([0.005, 0.023, 0.0168]), b: pv3([0.005, 0.030, 0.0168]), radius: pnum(0.0016) }),
        ("CoolantPortOut", GeomOp::Cylinder { a: pv3([0.019, 0.023, 0.0168]), b: pv3([0.019, 0.030, 0.0168]), radius: pnum(0.0016) }),
        ("PortRingIn", GeomOp::Torus { center: pv3([0.005, 0.028, 0.0168]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(0.0020), minor: pnum(0.0005) }),
        ("PortRingOut", GeomOp::Torus { center: pv3([0.019, 0.028, 0.0168]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(0.0020), minor: pnum(0.0005) }),
    ];
    for k in 0..5usize {
        let fx = 0.002 + 0.005 * k as f64;
        ihs_feats.push((
            "MicroFin",
            GeomOp::Box { center: pv3([fx, 0.0165, 0.0182]), size: pv3([0.0014, 0.012, 0.0032]), rot_deg: pv3([0.0; 3]) },
        ));
    }
    add_stack_body(&mut b, "CopperIHS3D", die_body, 1100.0, 660.0, "copper_ihs_cutaway", cad_union("CopperIHS3D", ihs_feats));

    // Wire 0D thermal network
    b.con(compute_die, "top_inner", tim_c, "a");
    b.con(tim_c, "b", cold_plate, "node");
    b.con(compute_die, "top_outer", tim_c_outer, "a");
    b.con(tim_c_outer, "b", cold_plate, "node");
    b.con(hbm_die, "case", tim_h, "a");
    b.con(tim_h, "b", cold_plate, "node");

    b.con(compute_die, "bot_inner", r_tsv_c, "a");
    b.con(compute_die, "bot_outer", r_tsv_c, "a");
    b.con(r_tsv_c, "b", ubump_node, "node");
    b.con(hbm_die, "board", r_tsv_h, "a");
    b.con(r_tsv_h, "b", sub_node, "node");
    b.con(ubump_node, "node", r_lat, "a");
    b.con(r_lat, "b", sub_node, "node");
    b.con(ubump_node, "node", r_sub, "a");
    b.con(r_sub, "b", pcb_sink, "node");

    b.note(80.0, 10.0, "Top: 7-Port DELPHI Compute + HBM TSV Network & Life Monitors | Bottom: 3D Thermo-Elastic Package CTE Warpage");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2400.0;
    s.dt = 20.0;
    s.out_dt = 20.0;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.tol = 1e-6;
    s.gravity = [0.0; 3];
    b.p
}
