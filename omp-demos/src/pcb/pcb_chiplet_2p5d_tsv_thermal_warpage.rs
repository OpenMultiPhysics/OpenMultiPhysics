use crate::prelude::*;
use omp_core::delphi_dc::DELPHI_MODES;
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use omp_core::pcb::chiplet::{TsvArraySpec, WarpageLayer, compute_multilayer_warpage, homogenize_tsv_interposer};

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
/// 4. `MicroBumpLife` (SAC305 Norris-Landzberg) and `PowerCycleLife` (LESIT) rainflow-count micro-bump
///    and die-junction swings over the 4-cycle mission profile.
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
    let warp_34_um = kappa_clt * 0.034_f64.powi(2) / 8.0 * 1e6; // same curvature over the 34 mm diagonal of the package

    let mut b = B::new(
        "2.5D chiplet interposer - TSV thermal spreading, micro-bump fatigue and 3D CTE warpage",
        &format!(
            "0D+3D heterogeneous 2.5D chiplet packaging co-simulation: thermal network, reliability monitors and a \
3D thermo-elastic bilayer of the TSV interposer on its organic substrate. The 0D thermal network couples a 7-port DELPHI Star+Shunt \
ComputeChiplet (cyclic 20 W <-> 80 W workload over 600 s periods) and a 2-Resistor HBM_Chiplet (steady 15 W) upward via TIMs \
to a 305 K liquid cold plate and downward through TSV_Compute (k_z = {k_z:.1} W/(m*K), k_xy = {k_xy:.1} W/(m*K), \
R_tsv = {r_tsv:.4} K/W), MicroBumpZone, InterposerTop and TSV_HBM into StackNode, the lumped heat capacity of the \
24 x 24 x 0.9 mm interposer + substrate stack (1.06 J/K). The stack leaves through OrganicSubstrate -> SubstrateZone -> \
PCB_Bond into the 315 K PCB sink. The remaining DELPHI interfaces of the ComputeChiplet conduct to the PCB sink as well: leads \
through LeadSolder (2.0 K/W) and the package sides through SideMold (15 K/W), so all seven DELPHI interfaces are connected. \
SAC305 Norris-Landzberg (MicroBumpLife) and LESIT bond-wire/die-attach (PowerCycleLife) monitors rainflow-count the thermal \
cycles: the compute junction swings by about 25 K (310 K to a 335 K peak) and the micro-bump zone by about 15 K (312 K to \
327 K peak). The 3D bodies of the CAD stack (carrier PCB, BGA balls, micro-bump pillars, dies, copper IHS) are visual only. \
BILAYER WARPAGE. Two Hexa 8 thermo-elastic (multiphysics) parts, one material each: ABFSubstrate3D (0.80 mm, E = 18 GPa, nu = 0.30, \
alpha = 15 ppm/K) and SiInterposer3D (0.10 mm, TSV-homogenized E_xy = {e_xy:.1} GPa, alpha_xy = {a_xy:.2} ppm/K, nu = 0.28), both \
stress-free at 310 K, are bonded by the node-to-face tie 'Bond' (Si bottom nodes follow the ABF top surface). Only one quarter \
(12 x 12 mm) of the 24 x 24 mm plate is meshed (0.4 mm, 30 x 30 x 2 and 30 x 30 x 1 elements): symmetry rollers on the two \
mid-planes (SymX_*, SymY_*) and a vertical pin at the centre (PinZ) hold it without constraining the in-plane expansion. The two layers follow \
the stack temperature of StackNode through weak conductances (ABFFollow 0.02 W/K and SiFollow 0.00195 W/K, common time constant \
12 s, short against the 600 s load period) rather than being wired to the stiff TIM and TSV links: a stiff link to a \
0.02 J/K layer makes the first-order staggered thermal <-> FE exchange oscillate by tens of kelvin at dt = 20 s, while the bow of a \
biaxial bilayer depends only on the temperature rise of the two layers. Expected result (Timoshenko / CLT, compute_multilayer_warpage): for a uniform rise \
of 40 K the curvature is kappa = {kappa:.3} 1/m, and the corner (12, 12 mm), r = 12 sqrt(2) mm = 17.0 mm from the centre, rises \
by w = kappa r^2 / 2 = {warp:.1} um relative to the centre ({warp34:.1} um over the 34 mm diagonal of the package); the ABF layer (higher \
alpha) is the bottom one, so the corners move up (+z). WarpageProbe reads that corner displacement (the centre is pinned, so it is the \
relative bow) and BowSensor reports it. Case 'Uniform +40 K' (powers off, both sinks at 350 K, final steady stack) checks the number: the FE gives \
90.2 um, 7.4 % below CLT. The deficit is linear Hexa 8 shear locking (it falls with h^2: 1.2 / 0.8 / 0.6 / 0.4 / 0.3 mm give 63.1 / 74.3 / \
79.2 / 90.2 / 93.4 um and a Richardson estimate of 97.6 um from the last two meshes), and the model check reports it for both layers. 0.4 mm is the \
trade-off between accuracy and run time (about 45 s per case; 0.3 mm doubles it). Case 'Cyclic workload': BowTheory = {bow_per_k:.3e} m/K * (mean temperature of \
ABFSubstrate3D - 310 K) is the CLT bow of the actual stack temperature and BowResidual = BowSensor - BowTheory stays within 2.8 um (7 % of the 38 um CLT peak, \
the same locking deficit); the bow follows the cycles with a peak of 35 um. COUPLING ENERGY: study dt = 2.0 s (tau_FE = 12 s, output interval 20 s) keeps the first-order thermal <-> FE \
interface energy error well below the 20 % warning threshold (~13 % vs 44-45 % at dt = 20 s); the network results \
do not depend on it (compute junction peak 335.38 K, micro-bump damage 4.09e-7).",
            k_z = tsv.k_z_w_mk,
            k_xy = tsv.k_xy_w_mk,
            r_tsv = r_tsv_interposer,
            e_xy = tsv.e_xy_gpa,
            a_xy = tsv.cte_xy_ppm_k,
            kappa = kappa_clt,
            warp = warp_um,
            warp34 = warp_34_um,
            bow_per_k = bow_per_k,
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
    // the description), which is the trade-off against a run time of about 45 s per case.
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
            ("alpha", n(15.0e-6)),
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
            ("scale", n(bow_per_k)),
            ("offset", n(-bow_per_k * 310.0)),
        ],
    );
    let bow_res = b.add("ctl_sum", "BowResidual", 980.0, 730.0, &[("s1", n(1.0)), ("s2", n(-1.0)), ("s3", n(0.0))]);
    b.con(bow_sensor, "out", bow_res, "in1");
    b.con(bow_theory, "out", bow_res, "in2");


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
        ("BondpadRailY0", GeomOp::Box { center: pv3([0.012, 0.0015, 0.0012]), size: pv3([0.022, 0.0012, 0.0006]), rot_deg: pv3([0.0; 3]) }),
        ("BondpadRailY1", GeomOp::Box { center: pv3([0.012, 0.0225, 0.0012]), size: pv3([0.022, 0.0012, 0.0006]), rot_deg: pv3([0.0; 3]) }),
    ];
    for ix in 0..5usize {
        for iy in 0..3usize {
            let x = 0.004 + 0.004 * ix as f64;
            let y = 0.006 + 0.006 * iy as f64;
            bump_feats.push((
                "MicroBump",
                GeomOp::Cylinder { a: pv3([x, y, 0.0009]), b: pv3([x, y, 0.0018]), radius: pnum(0.00055) },
            ));
        }
    }
    let bump_body = add_stack_body(&mut b, "MicroBumpArray3D", bga_body, 900.0, 680.0, "microbump_gold", cad_union("MicroBumpArray3D", bump_feats));

    // Heterogeneous 2.5D silicon chiplets welded onto micro-bump array: central Compute die + twin HBM stacks
    let die_feats = vec![
        ("ComputeDie", GeomOp::Box { center: pv3([0.012, 0.012, 0.0029]), size: pv3([0.0095, 0.0110, 0.0022]), rot_deg: pv3([0.0; 3]) }),
        ("ComputeDieCap", GeomOp::Box { center: pv3([0.012, 0.012, 0.0042]), size: pv3([0.0085, 0.0100, 0.0005]), rot_deg: pv3([0.0; 3]) }),
        ("HBMStackLeft", GeomOp::Box { center: pv3([0.0042, 0.012, 0.0030]), size: pv3([0.0044, 0.0105, 0.0024]), rot_deg: pv3([0.0; 3]) }),
        ("HBMStackRight", GeomOp::Box { center: pv3([0.0198, 0.012, 0.0030]), size: pv3([0.0044, 0.0105, 0.0024]), rot_deg: pv3([0.0; 3]) }),
    ];
    let die_body = add_stack_body(&mut b, "ChipletDies3D", bump_body, 1100.0, 560.0, "chiplet_si_indigo", cad_union("ChipletDies3D", die_feats));

    // Semi-transparent cutaway copper IHS cold-plate micro-fin block welded above chiplets
    let mut ihs_feats: Vec<(&str, GeomOp)> = vec![
        ("CopperIHSBase", GeomOp::Box { center: pv3([0.012, 0.0165, 0.0065]), size: pv3([0.025, 0.013, 0.0022]), rot_deg: pv3([0.0; 3]) }),
        ("CoolantPortIn", GeomOp::Cylinder { a: pv3([0.005, 0.023, 0.0077]), b: pv3([0.005, 0.030, 0.0077]), radius: pnum(0.0016) }),
        ("CoolantPortOut", GeomOp::Cylinder { a: pv3([0.019, 0.023, 0.0077]), b: pv3([0.019, 0.030, 0.0077]), radius: pnum(0.0016) }),
        ("PortRingIn", GeomOp::Torus { center: pv3([0.005, 0.028, 0.0077]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(0.0020), minor: pnum(0.0005) }),
        ("PortRingOut", GeomOp::Torus { center: pv3([0.019, 0.028, 0.0077]), axis: pv3([0.0, 1.0, 0.0]), major: pnum(0.0020), minor: pnum(0.0005) }),
    ];
    for k in 0..5usize {
        let fx = 0.002 + 0.005 * k as f64;
        ihs_feats.push((
            "MicroFin",
            GeomOp::Box { center: pv3([fx, 0.0165, 0.0091]), size: pv3([0.0014, 0.012, 0.0032]), rot_deg: pv3([0.0; 3]) },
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

    // Two cases: the cyclic workload, and a uniform +40 K rise (powers off, both sinks at 350 K) for the CLT comparison
    b.p.cases.cases = vec![
        Case { name: "Cyclic workload".into(), active: true },
        Case { name: "Uniform +40 K".into(), active: true },
    ];
    let cp = |name: &str, unit: &str, description: &str, values: [f64; 2]| CaseParam {
        name: name.into(),
        unit: unit.into(),
        description: description.into(),
        values: values.to_vec(),
    };
    b.p.cases.params = vec![
        cp("p_lo", "W", "ComputeChiplet low power", [20.0, 0.0]),
        cp("p_hi", "W", "ComputeChiplet high power", [80.0, 0.0]),
        cp("p_hbm", "W", "HBM_Chiplet power", [15.0, 0.0]),
        cp("t_cold", "K", "cold plate temperature", [305.0, 350.0]),
        cp("t_pcb", "K", "PCB sink temperature", [315.0, 350.0]),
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
    s.t_end = 2400.0;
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
