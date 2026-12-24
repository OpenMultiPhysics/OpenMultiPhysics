use crate::prelude::*;
use omp_core::delphi_dc::DELPHI_MODES;
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use omp_core::pcb::chiplet::{TsvArraySpec, WarpageLayer, compute_multilayer_warpage, homogenize_tsv_interposer};

/// 2.5D chiplet-on-TSV-interposer 0D+3D co-simulation: 7-port DELPHI compact thermal package,
/// homogenized TSV thermal spreading, SAC305 micro-bump + LESIT power-cycling life monitors,
/// and a 3D thermo-elastic bilayer (`fe_solid`, Hexa 8 multiphysics: 0.10 mm TSV-homogenized Si interposer
/// tied on a 0.80 mm organic ABF substrate, quarter model on symmetry rollers) whose CTE-mismatch bow is
/// compared with the Timoshenko / CLT bilayer value.
///
/// Analytic checks:
/// 1. TSV interposer homogenization (`TsvArraySpec::default()`: 50 um pitch, 10 um Cu TSV, 0.5 um SiO2
///    liner) gives effective through-plane conductivity k_z = 155.1 W/(m*K) across a 100 um interposer
///    over a 10 x 10 mm compute chiplet footprint (A = 1e-4 m^2):
///    R_tsv = t / (k_z * A) = 1e-4 / (155.1 * 1e-4) = 0.00645 K/W.
/// 2. ComputeChiplet (7-port DELPHI Star+Shunt, cyclic 20 W <-> 80 W workload over 600 s periods) and
///    HBM_Chiplet (2-Resistor, steady 15 W) reject heat upward into a 305 K liquid cold plate and
///    downward through TSVs + micro-bumps + organic substrate to a 315 K PCB sink.
/// 3. Bilayer warpage: the biaxial Timoshenko / CLT curvature of the Si (E_xy, alpha_xy of the TSV
///    homogenization, nu = 0.28, 0.10 mm) on ABF (E = 18 GPa, nu = 0.30, alpha = 15 ppm/K, 0.80 mm) stack for a uniform
///    +40 K rise is kappa = 0.676 1/m (`compute_multilayer_warpage`). The corner (12, 12 mm) of the quarter model
///    lies r = 12 sqrt(2) mm from the centre, so its bow relative to the centre is w = kappa r^2 / 2 = 97.4 um
///    (97.7 um over a 34 mm diagonal). The FE (0.4 mm Hexa 8, shear locking ~ h^2) gives 90.2 um (-7.4 %); mesh study
///    1.2 / 0.8 / 0.6 / 0.4 / 0.3 mm: 63.1 / 74.3 / 79.2 / 90.2 / 93.4 um, Richardson 0.4 -> 0.3 mm: 97.6 um.
///    0.4 mm is the trade-off between accuracy and run time, and the model check reports the locking for both layers.
/// 4. `MicroBumpLife` (SAC305 Norris-Landzberg) and `PowerCycleLife` (LESIT) rainflow-count micro-bump
///    and die-junction swings over the two 600 s workload periods.
///
/// The two FE layers follow the stack temperature of `StackNode` through weak conductances (common time constant
/// 12 s, short against the 600 s load period) instead of being wired to the stiff TIM and TSV links: a stiff link
/// to a 0.02 J/K layer makes the staggered thermal <-> FE exchange oscillate, while the bow of a biaxial bilayer
/// depends only on the temperature rise of the two layers.
pub fn build() -> Project {
    let tsv = homogenize_tsv_interposer(&TsvArraySpec::default());
    let r_tsv_interposer = 100e-6 / (tsv.k_z_w_mk * 1.0e-4);

    // Analytic bilayer CLT warpage check (Si TSV interposer on organic ABF substrate, Delta_T = +40 K), evaluated over
    // the d = 24 sqrt(2) mm diagonal of the full plate: the corner of the quarter model is d / 2 from its centre.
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
    let d_diag_mm = 24.0 * 2f64.sqrt();
    let warp_ref = compute_multilayer_warpage(&stack, 40.0, d_diag_mm).ok();
    let warp_um = warp_ref.as_ref().map(|w| w.warpage_um.abs()).unwrap_or(97.4);
    let kappa_clt = warp_ref.as_ref().map(|w| w.curvature_1_per_m.abs()).unwrap_or(0.676);
    let bow_per_k = warp_um * 1e-6 / 40.0; // CLT bow of the corner relative to the centre per kelvin of stack rise [m/K]
    // Substrate CTE of the design variant (assumed low-CTE core laminate); the CLT bow is linear in the CTE mismatch
    let (alpha_abf, alpha_low, alpha_si) = (15.0e-6, 8.0e-6, tsv.cte_xy_ppm_k * 1e-6);
    let bow_low_per_k = bow_per_k * (alpha_low - alpha_si) / (alpha_abf - alpha_si);

    let mut b = B::new(
        "2.5D chiplet interposer - TSV thermal spreading, micro-bump fatigue and 3D CTE warpage",
        &format!(
            "Does a 2.5D package (compute chiplet and memory stacks on a silicon interposer and an organic substrate) \
stay cool and flat under a load that switches between 20 W and 80 W, and what does a low-CTE substrate buy? The 3D \
view shows the package with a cut-away lid; the plots give junction and micro-bump temperatures, the corner bow and \
its closed-form value, and life figures. \
Model: a thermal network (seven-resistance compact model of the compute die, two-resistance model of the memory, \
through-silicon-via interposer with k_z = {k_z:.0} W/(m*K), cold plate at 305 K above, board at 315 K below) with \
micro-bump solder and junction life monitors, coupled to a finite element quarter model of the 24 x 24 mm \
interposer (0.1 mm) bonded to its substrate (0.8 mm), stress-free at 310 K. Cases: the load cycle (two periods of \
600 s); a uniform +40 K rise; the load cycle with a substrate CTE of 8 instead of 15 ppm/K. \
Hand check: the bilayer (Timoshenko) curvature for +40 K is {kappa:.3} 1/m, a corner bow of {warp:.1} um relative to \
the centre; the finite element mesh of 0.4 mm gives 90.2 um, 7 % low because linear bricks are stiff in bending. \
Results: compute junction peak 335 K; corner bow peak 36 um with the standard substrate and 15 um with the low-CTE \
one (CLT ratio {ratio:.2}), against an assumed design limit of 50 um.",
            k_z = tsv.k_z_w_mk,
            kappa = kappa_clt,
            warp = warp_um,
            ratio = bow_low_per_k / bow_per_k,
        ),
    );

    // Cyclic compute chiplet workload (two 600 s periods; the run ends at 1200 s, the table continues for longer runs)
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

    // Bottom TSV interposer + micro-bump node -> 3D FE SiInterposer3D -> organic substrate -> PCB sink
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
    let r_top_fe = b.add(
        "th_conduction",
        "InterposerTop",
        540.0,
        340.0,
        &[("mode", ch("Thermal resistance")), ("r", n(r_tsv_interposer + 0.10))],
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
        640.0,
        460.0,
        &[("mode", ch("Thermal resistance")), ("r", n(1.8))],
    );
    let r_pcb = b.add(
        "th_conduction",
        "PCB_Bond",
        840.0,
        280.0,
        &[("mode", ch("Thermal resistance")), ("r", n(0.40))],
    );
    let pcb_sink = b.add(
        "th_temperature",
        "PCB_Sink_315K",
        960.0,
        220.0,
        &[("T", f(FnSpec::Const { v: 315.0 }))],
    );

    // Package leads and side walls also conduct into the PCB sink (the last two DELPHI interfaces)
    let r_leads = b.add("th_conduction", "LeadSolder", 320.0, 430.0, &[("mode", ch("Thermal resistance")), ("r", n(2.0))]);
    let r_sides = b.add("th_conduction", "SideMold", 320.0, 500.0, &[("mode", ch("Thermal resistance")), ("r", n(15.0))]);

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

    // ------------------------------------------------------------------ Lane 3: 3D thermo-elastic bilayer (quarter model)
    // ABF substrate (bottom, z = 0 .. 0.8 mm) and TSV-homogenized Si interposer (top, 0.8 .. 0.9 mm) are two parts with one
    // material each, bonded by a node-to-face tie. Both are stress-free at T0 = 310 K. Isotropic Hexa 8 mesh of 0.4 mm
    // (ABF 30 x 30 x 2, Si 30 x 30 x 1 elements): the linear elements lock in bending (about -7 % bow at this size, see
    // the module documentation), which is the trade-off against run time (about 200 s for the three cases in parallel).
    let (half_l, t_abf, t_si) = (0.012_f64, 0.0008_f64, 0.0001_f64);
    let t_tot = t_abf + t_si;
    let h_mesh = 0.0004;
    let eps = 1e-6;
    let abf_3d = b.add(
        "fe_solid",
        "ABFSubstrate3D",
        420.0,
        640.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(18.0e9)),
            ("nu", n(0.30)),
            ("rho", n(1900.0)),
            ("k", n(400.0)), // thermally transparent: the layers follow StackNode, no gradient is modelled
            ("cp", n(1100.0)),
            ("alpha", Value::Param("alpha_sub".into())),
            ("T0", n(310.0)),
            ("gravity", Value::Bool(false)),
        ],
    );
    b.set_geom_mesh(
        abf_3d,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [half_l, half_l, t_abf],
            vec![
                plane_iface("bottom", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                plane_iface("top", [0.0, 0.0, t_abf], [0.0, 0.0, 1.0]),
                plane_iface("x0", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_iface("y0", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                near_iface("centre", [0.0, 0.0, 0.0]),
                near_iface("corner", [half_l, half_l, 0.0]),
            ],
            h_mesh,
        ),
        ElemShape::Hex8,
        h_mesh,
        h_mesh,
        1.3,
    );
    let si_3d = b.add(
        "fe_solid",
        "SiInterposer3D",
        420.0,
        400.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(tsv.e_xy_gpa * 1e9)),
            ("nu", n(0.28)),
            ("rho", n(2330.0)),
            ("k", n(400.0)),
            ("cp", n(700.0)),
            ("alpha", n(tsv.cte_xy_ppm_k * 1e-6)),
            ("T0", n(310.0)),
            ("gravity", Value::Bool(false)),
        ],
    );
    // The lowest node row of the Si layer is tied to the ABF, not supported: the symmetry rows start just above it.
    b.set_geom_mesh(
        si_3d,
        solid_box_asset(
            [0.0, 0.0, t_abf],
            [half_l, half_l, t_tot],
            vec![
                plane_iface("bottom", [0.0, 0.0, t_abf], [0.0, 0.0, 1.0]),
                plane_iface("top", [0.0, 0.0, t_tot], [0.0, 0.0, 1.0]),
                geom_iface(
                    "x0_free",
                    GeomEntityKind::Point,
                    GeomSelector::Box { min: [-eps, -1.0, t_abf + 1e-5], max: [eps, 1.0, t_tot + eps] },
                ),
                geom_iface(
                    "y0_free",
                    GeomEntityKind::Point,
                    GeomSelector::Box { min: [-1.0, -eps, t_abf + 1e-5], max: [1.0, eps, t_tot + eps] },
                ),
            ],
            h_mesh,
        ),
        ElemShape::Hex8,
        h_mesh,
        h_mesh,
        1.3,
    );
    // Si bottom nodes follow the ABF top surface (both areas are multiphysics parts)
    let bond = b.add("node_face_tie", "Bond", 640.0, 520.0, &[("max_gap", n(1e-4))]);
    b.con(bond, "nodes", si_3d, "bottom");
    b.con(bond, "faces", abf_3d, "top");

    // Symmetry rollers (one support per part and axis; a support wired to two parts is singular) and the vertical pin
    let roller = |b: &mut B, name: &str, axis: usize, part: u32, area: &str, y: f32| {
        let mut flag = [no(), no(), no()];
        flag[axis] = yes();
        let [fx, fy, fz] = flag;
        let s = b.add(
            "fixed_support",
            name,
            160.0,
            y,
            &[("cx", fx), ("cy", fy), ("cz", fz), ("crx", no()), ("cry", no()), ("crz", no())],
        );
        b.con(s, "to", part, area);
    };
    roller(&mut b, "SymX_ABF", 0, abf_3d, "x0", 600.0);
    roller(&mut b, "SymY_ABF", 1, abf_3d, "y0", 650.0);
    roller(&mut b, "PinZ", 2, abf_3d, "centre", 700.0);
    roller(&mut b, "SymX_Si", 0, si_3d, "x0_free", 360.0);
    roller(&mut b, "SymY_Si", 1, si_3d, "y0_free", 410.0);

    // Vertical displacement of the ABF bottom corner (12, 12 mm); the centre is pinned, so it is the relative bow
    let warp_probe = b.add("point_probe", "WarpageProbe", 660.0, 700.0, &[]);
    b.con(warp_probe, "at", abf_3d, "corner");

    // Stack temperature node and the weak followers: the thin FE layers must not sit on the stiff TIM / TSV links
    let stack_node = b.add(
        "th_mass",
        "StackNode",
        740.0,
        460.0,
        &[("mode", ch("Heat capacity")), ("c", n(1.06)), ("T0", n(312.0))], // full 24 x 24 x 0.9 mm stack, rho c V
    );
    let abf_follow = b.add(
        "th_conduction",
        "ABFFollow",
        600.0,
        560.0,
        &[("mode", ch("Thermal conductance")), ("g", n(0.02))],
    );
    let si_follow = b.add(
        "th_conduction",
        "SiFollow",
        600.0,
        420.0,
        &[("mode", ch("Thermal conductance")), ("g", n(0.02 * 0.0976))], // same time constant: C_Si / C_ABF = 0.0976
    );
    b.con(abf_follow, "a", stack_node, "node");
    b.con(abf_follow, "b", abf_3d, "bottom");
    b.con(si_follow, "a", stack_node, "node");
    b.con(si_follow, "b", si_3d, "top");

    // Bow check: BowSensor is the probe sampled by a control block; BowTheory is the CLT bow of the actual mean ABF
    // temperature, w = bow_per_k * (T - 310 K); BowResidual = BowSensor - BowTheory.
    let bow_sensor = b.add("ctl_sensor", "BowSensor", 840.0, 700.0, &[("meas", txt("WarpageProbe | area mean displacement z"))]);
    let bow_theory = b.add(
        "ctl_sensor",
        "BowTheory",
        840.0,
        760.0,
        &[
            ("meas", txt("ABFSubstrate3D | part temperature mean")),
            ("scale", Value::Param("bow_k".into())),
            ("offset", Value::Param("bow_off".into())),
        ],
    );
    let bow_res = b.add("ctl_sum", "BowResidual", 980.0, 730.0, &[("s1", n(1.0)), ("s2", n(-1.0)), ("s3", n(0.0))]);
    b.con(bow_sensor, "out", bow_res, "in1");
    b.con(bow_theory, "out", bow_res, "in2");

    // ------------------------------------------------------------------ PBR materials & 3D 2.5D chiplet package CAD stack
    b.add_pbr_color("silicon", "chiplet_si_indigo", "Metallic-Indigo Silicon Interposer & Dies", [48, 58, 78, 255], 0.65, 0.15);
    b.add_pbr_color("fr4_tg170", "pcb_emerald_fr4", "Emerald-Green FR-4 PCB Substrate", [24, 112, 62, 255], 0.05, 0.42);
    b.add_pbr_color("cu_c11000", "microbump_gold", "Gold Micro-Bump & Bondpad Array", [228, 184, 58, 255], 0.95, 0.18);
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

    // The package is centred on (0, 0), the symmetry centre of the FE quarter model (its +x +y quadrant)
    // Emerald-green FR-4 carrier PCB with corner mounting standoffs & edge connector strip
    let pcb_feats = vec![
        ("CarrierPCB", GeomOp::Box { center: pv3([0.0, 0.0, -0.0036]), size: pv3([0.044, 0.044, 0.0032]), rot_deg: pv3([0.0; 3]) }),
        ("EdgeConnector", GeomOp::Box { center: pv3([0.0, -0.0235, -0.0036]), size: pv3([0.032, 0.004, 0.0036]), rot_deg: pv3([0.0; 3]) }),
        ("Standoff1", GeomOp::Cylinder { a: pv3([-0.019, -0.019, -0.007]), b: pv3([-0.019, -0.019, -0.002]), radius: pnum(0.0022) }),
        ("Standoff2", GeomOp::Cylinder { a: pv3([0.019, -0.019, -0.007]), b: pv3([0.019, -0.019, -0.002]), radius: pnum(0.0022) }),
        ("Standoff3", GeomOp::Cylinder { a: pv3([-0.019, 0.019, -0.007]), b: pv3([-0.019, 0.019, -0.002]), radius: pnum(0.0022) }),
        ("Standoff4", GeomOp::Cylinder { a: pv3([0.019, 0.019, -0.007]), b: pv3([0.019, 0.019, -0.002]), radius: pnum(0.0022) }),
    ];
    let pcb_body = add_stack_body(&mut b, "MotherboardPCB3D", board_gnd, 900.0, 520.0, "pcb_emerald_fr4", cad_union("MotherboardPCB3D", pcb_feats));

    // SAC305 BGA solder ball grid welded onto carrier PCB beneath SiInterposer3D
    let mut bga_feats: Vec<(&str, GeomOp)> = Vec::new();
    for ix in 0..4usize {
        for iy in 0..4usize {
            let x = -0.009 + 0.006 * ix as f64;
            let y = -0.009 + 0.006 * iy as f64;
            bga_feats.push(("BGABall", GeomOp::Sphere { center: pv3([x, y, -0.001]), radius: pnum(0.00105) }));
        }
    }
    let bga_body = add_stack_body(&mut b, "BGASolderBalls3D", pcb_body, 900.0, 600.0, "solder_sac305", cad_union("BGASolderBalls3D", bga_feats));

    // Bright gold C4 micro-bump pillars & perimeter bondpad frame above SiInterposer3D
    let mut bump_feats: Vec<(&str, GeomOp)> = vec![
        ("BondpadRailY0", GeomOp::Box { center: pv3([0.0, -0.0105, 0.0012]), size: pv3([0.022, 0.0012, 0.0006]), rot_deg: pv3([0.0; 3]) }),
        ("BondpadRailY1", GeomOp::Box { center: pv3([0.0, 0.0105, 0.0012]), size: pv3([0.022, 0.0012, 0.0006]), rot_deg: pv3([0.0; 3]) }),
    ];
    for ix in 0..5usize {
        for iy in 0..3usize {
            let x = -0.008 + 0.004 * ix as f64;
            let y = -0.006 + 0.006 * iy as f64;
            bump_feats.push((
                "MicroBump",
                GeomOp::Cylinder { a: pv3([x, y, 0.0009]), b: pv3([x, y, 0.0018]), radius: pnum(0.00055) },
            ));
        }
    }
    let bump_body = add_stack_body(&mut b, "MicroBumpArray3D", bga_body, 900.0, 680.0, "microbump_gold", cad_union("MicroBumpArray3D", bump_feats));

    // Heterogeneous 2.5D silicon chiplets welded onto micro-bump array: central Compute die + twin HBM stacks
    let die_feats = vec![
        ("ComputeDie", GeomOp::Box { center: pv3([0.0, 0.0, 0.0029]), size: pv3([0.0095, 0.0110, 0.0022]), rot_deg: pv3([0.0; 3]) }),
        ("ComputeDieCap", GeomOp::Box { center: pv3([0.0, 0.0, 0.0042]), size: pv3([0.0085, 0.0100, 0.0005]), rot_deg: pv3([0.0; 3]) }),
        ("HBMStackLeft", GeomOp::Box { center: pv3([-0.0078, 0.0, 0.003125]), size: pv3([0.0044, 0.0105, 0.00265]), rot_deg: pv3([0.0; 3]) }),
        ("HBMStackRight", GeomOp::Box { center: pv3([0.0078, 0.0, 0.003125]), size: pv3([0.0044, 0.0105, 0.00265]), rot_deg: pv3([0.0; 3]) }),
    ];
    let die_body = add_stack_body(&mut b, "ChipletDies3D", bump_body, 1100.0, 560.0, "chiplet_si_indigo", cad_union("ChipletDies3D", die_feats));

    // Semi-transparent cutaway copper IHS cold-plate micro-fin block welded above chiplets
    let mut ihs_feats: Vec<(&str, GeomOp)> = vec![
        ("CopperIHSBase", GeomOp::Box { center: pv3([0.0, 0.0045, 0.00555]), size: pv3([0.025, 0.013, 0.0022]), rot_deg: pv3([0.0; 3]) }),
        ("CoolantPortIn", GeomOp::Cylinder { a: pv3([-0.007, 0.011, 0.00675]), b: pv3([-0.007, 0.018, 0.00675]), radius: pnum(0.0016) }),
        ("CoolantPortOut", GeomOp::Cylinder { a: pv3([0.007, 0.011, 0.00675]), b: pv3([0.007, 0.018, 0.00675]), radius: pnum(0.0016) }),
        ("PortRingIn", GeomOp::Torus { center: pv3([-0.007, 0.016, 0.00675]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(0.0020), minor: pnum(0.0005) }),
        ("PortRingOut", GeomOp::Torus { center: pv3([0.007, 0.016, 0.00675]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(0.0020), minor: pnum(0.0005) }),
    ];
    for k in 0..5usize {
        let fx = -0.010 + 0.005 * k as f64;
        ihs_feats.push((
            "MicroFin",
            GeomOp::Box { center: pv3([fx, 0.0045, 0.00825]), size: pv3([0.0014, 0.012, 0.0032]), rot_deg: pv3([0.0; 3]) },
        ));
    }
    add_stack_body(&mut b, "CopperIHS3D", die_body, 1100.0, 660.0, "copper_ihs_cutaway", cad_union("CopperIHS3D", ihs_feats));

    // Wire the 0D thermal network into StackNode; the FE layers follow it through ABFFollow / SiFollow
    b.con(compute_die, "top_inner", tim_c, "a");
    b.con(tim_c, "b", cold_plate, "node");
    b.con(compute_die, "top_outer", tim_c_outer, "a");
    b.con(tim_c_outer, "b", cold_plate, "node");
    b.con(hbm_die, "case", tim_h, "a");
    b.con(tim_h, "b", cold_plate, "node");

    b.con(compute_die, "bot_inner", r_tsv_c, "a");
    b.con(compute_die, "bot_outer", r_tsv_c, "a");
    b.con(compute_die, "leads", r_leads, "a");
    b.con(r_leads, "b", pcb_sink, "node");
    b.con(compute_die, "sides", r_sides, "a");
    b.con(r_sides, "b", pcb_sink, "node");
    b.con(r_tsv_c, "b", ubump_node, "node");
    b.con(ubump_node, "node", r_top_fe, "a");
    b.con(r_top_fe, "b", stack_node, "node");
    b.con(hbm_die, "board", r_tsv_h, "a");
    b.con(r_tsv_h, "b", stack_node, "node");
    b.con(r_sub, "a", stack_node, "node");
    b.con(r_sub, "b", sub_node, "node");
    b.con(sub_node, "node", r_pcb, "a");
    b.con(r_pcb, "b", pcb_sink, "node");

    b.note(80.0, 10.0, "Top: 7-Port DELPHI Compute + HBM TSV Network & Life Monitors | Bottom: 3D Thermo-Elastic Si-on-ABF Bilayer (quarter model), Bow vs Timoshenko / CLT");

    // Cyclic workload, a uniform +40 K rise (powers off, both sinks at 350 K) for the CLT comparison, and the
    // cyclic workload with a low-CTE substrate
    b.p.cases.cases = vec![
        Case::new("Cyclic workload"),
        Case::new("Uniform +40 K"),
        Case::new("Cyclic workload, low-CTE substrate"),
    ];
    let cp = |name: &str, unit: &str, description: &str, values: [f64; 3]| CaseParam {
        name: name.into(),
        unit: unit.into(),
        description: description.into(),
        values: values.to_vec(),
    };
    b.p.cases.params = vec![
        cp("p_lo", "W", "ComputeChiplet low power", [20.0, 0.0, 20.0]),
        cp("p_hi", "W", "ComputeChiplet high power", [80.0, 0.0, 80.0]),
        cp("p_hbm", "W", "HBM_Chiplet power", [15.0, 0.0, 15.0]),
        cp("t_cold", "K", "cold plate temperature", [305.0, 350.0, 305.0]),
        cp("t_pcb", "K", "PCB sink temperature", [315.0, 350.0, 315.0]),
        cp("alpha_sub", "1/K", "substrate coefficient of thermal expansion", [alpha_abf, alpha_abf, alpha_low]),
        cp("bow_k", "m/K", "closed-form corner bow per kelvin", [bow_per_k, bow_per_k, bow_low_per_k]),
        cp("bow_off", "m", "closed-form corner bow at 0 K", [-bow_per_k * 310.0, -bow_per_k * 310.0, -bow_low_per_k * 310.0]),
    ];
    if let Some(c) = b.p.comp_mut(compute_die) {
        for i in 0..9 {
            c.fn_exprs.insert(format!("p_diss.table.{i}.y"), if i % 2 == 0 { "p_lo" } else { "p_hi" }.into());
        }
    }
    if let Some(c) = b.p.comp_mut(hbm_die) {
        c.fn_exprs.insert("p_diss.const.v".into(), "p_hbm".into());
    }
    if let Some(c) = b.p.comp_mut(cold_plate) {
        c.fn_exprs.insert("T.const.v".into(), "t_cold".into());
    }
    if let Some(c) = b.p.comp_mut(pcb_sink) {
        c.fn_exprs.insert("T.const.v".into(), "t_pcb".into());
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1200.0;
    s.dt = 2.0;
    s.out_dt = 20.0;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.tol = 1e-6;
    s.gravity = [0.0; 3];
    // dt = 2.0 s keeps the first-order staggered thermal <-> FE exchange error below the 20 % warning threshold
    // (tau_FE = 12 s); out_dt = 20.0 s keeps output history compact.
    s.substeps = omp_core::model::PhysicsSteps {
        mode: omp_core::model::SteppingMode::CustomMultiRate,
        mech_dt: 2.0,
        adaptive_thermal: true,
        adaptive_mech: false,
        power_bond_monitor: true,
        ..Default::default()
    };
    b.p
}
