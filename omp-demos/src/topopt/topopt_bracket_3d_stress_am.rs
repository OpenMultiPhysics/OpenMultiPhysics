//! Flagship 3D continuum structural topology optimization: Hex8 SIMP compliance, von Mises stress,
//! and 3D Langelaar 45-degree LPBF AM overhang with max-member-thickness capping.
use crate::prelude::*;
use omp_core::materials::{MaterialAppearance, find_builtin_material};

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

/// Flagship 3D continuum `Hex8` structural topology optimization (`topopt_solid_3d`) wired on the
/// model map to a 3D LPBF Ti-6Al-4V FE Solid Part (`Bracket_3D_Envelope`, `0.16 x 0.06 x 0.08 m`,
/// $E = 110\text{ GPa}$, $\nu = 0.34$, $\rho = 4430\text{ kg/m}^3$) with wired `Root_Clamp`
/// (`fixed_support` on $x = 0$) and `Tip_Shear_Load` (`force`, $F_z = -5\text{ kN}$ along the
/// right tip edge), solved on a `16 x 6 x 8` structured `Hex8` voxel grid ($V_f = 0.30$, cone
/// density filter $r_{\min} = 1.6$ voxels, Heaviside projection continuation $\beta_{\max} = 8$,
/// `32` iterations).
///
/// Outputs a watertight 3D Marching Tetrahedra iso-surface mesh with multi-field per-vertex
/// overlays (`"Density"`, `"Von Mises Stress"` [MPa], `"Displacement"` [mm]), a structured
/// [`omp_core::topopt::VolumeField3D`] for live iso-thresholding and ParaView `.vtu` export,
/// 3D engineering context annotations (`FixedSupport`, `ForceArrow`), and mid-Y XZ 2D slices.
///
/// Analytic & benchmark checks (Andreassen et al. 2011; Wang, Lazarov & Sigmund 2011; Langelaar
/// 2017; Wu et al. 2018; Svanberg 1987):
/// - **Case 0 (`Unconstrained 3D SIMP Cantilever Bracket`):** Classical 3D compliance minimization
///   at $V_f = 0.30$; carves hollow side pockets and converging 3D box-truss load paths from the
///   clamped root to the tip shear line, cutting compliance sharply below the uniform baseline.
/// - **Case 1 (`3D Langelaar 45-deg AM Overhang + Max Member Thickness Cap`):** Composes the
///   3D 5-neighbor layer-by-layer Langelaar $45^\circ$ overhang filter along $+Z$ with a Wu–Guest
///   $P$-norm local neighborhood volume cap ($\bar{v}_{\max} = 0.65$) under multi-constraint MMA,
///   producing a self-supporting LPBF-printable 3D ribbed arch/truss free of unsupported downward
///   faces and thick thermal hot-spots.
pub fn build() -> Project {
    let mut b = B::new(
        "3D continuum structural topology optimization - Hex8 SIMP compliance, stress and 45 deg AM overhang",
        "Flagship 3D continuum Hex8 structural topology optimization on the model map: a 3D LPBF \
Ti-6Al-4V FE Solid Part (Bracket_3D_Envelope, 0.16 x 0.06 x 0.08 m, E = 110 GPa, nu = 0.34, \
rho = 4430 kg/m^3) is wired to its Root_Clamp fixed support (x = 0) and Tip_Shear_Load (-5 kN \
along -Z), then connected to Bracket_3D_TopOpt (16x6x8 Hex8 voxel grid, V_f = 0.30, cone filter \
r_min = 1.6 voxels, Heaviside beta_max = 8, 32 iterations) emitting a watertight 3D Marching \
Tetrahedra surface with multi-field vertex overlays (Density, Von Mises Stress [MPa], \
Displacement [mm]), a structured VolumeField3D for live iso-thresholding and ParaView .vtu \
export, and 3D support/load annotations. Cases compare: (1) Unconstrained 3D SIMP Cantilever \
Bracket (minimum compliance box-truss) and (2) 3D Langelaar 45-deg AM Overhang + Wu-Guest Local \
Max-Member-Thickness Cap (bar_v_max = 0.65, self-supporting LPBF-printable 3D ribbed truss via \
multi-constraint MMA; Andreassen et al. 2011; Langelaar 2017; Wu et al. 2018).",
    );

    // Satin LPBF Ti-6Al-4V aerospace bracket PBR material finish.
    push_pbr_mat(
        &mut b,
        "ti_6al_4v",
        "lpbf_ti6al4v_satin",
        "LPBF Ti-6Al-4V Satin Bead-Blasted",
        [152, 154, 160, 255],
        0.88,
        0.34,
    );

    // Primary 3D LPBF Ti-6Al-4V bracket design envelope (center of map).
    let part = b.add(
        "fe_solid",
        "Bracket_3D_Envelope",
        360.0,
        220.0,
        &[
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(110.0e9)),
            ("nu", n(0.34)),
            ("rho", n(4430.0)),
            ("gravity", no()),
        ],
    );
    if let Some(c) = b.p.comp_mut(part) {
        c.size = Some([138.0, 78.0]);
        c.material = Some("lpbf_ti6al4v_satin".into());
    }
    let part_geom = GeometryAsset {
        name: "Bracket_3D_Envelope".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Box {
            center: pv3([0.08, 0.03, 0.04]),
            size: pv3([0.16, 0.06, 0.08]),
            rot_deg: pv3([0.0; 3]),
        })],
        interfaces: vec![
            geom_iface("design_domain", GeomEntityKind::Face, GeomSelector::All),
            plane_iface("root_face", [0.0, 0.03, 0.04], [1.0, 0.0, 0.0]),
            box_iface("tip_edge", [0.154, -0.002, -0.002], [0.162, 0.062, 0.012]),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(part, part_geom, ElemShape::Tet4, 0.012, 0.008, 1.3);

    // Left column: structural BCs wired cleanly without crossings.
    let clamp = b.add(
        "fixed_support",
        "Root_Clamp",
        120.0,
        155.0,
        &[("cx", yes()), ("cy", yes()), ("cz", yes())],
    );
    b.con(clamp, "to", part, "root_face");

    let tip_load = b.add(
        "force",
        "Tip_Shear_Load",
        120.0,
        285.0,
        &[("dir", v3(0.0, 0.0, -5000.0))],
    );
    b.con(tip_load, "to", part, "tip_edge");

    // Right column: 3D continuum Hex8 topology optimization analysis block.
    let topopt = b.add(
        "topopt_solid_3d",
        "Bracket_3D_TopOpt",
        605.0,
        220.0,
        &[
            ("problem", ch("3D Cantilever Bracket")),
            ("nx", i(16)),
            ("ny", i(6)),
            ("nz", i(8)),
            ("vol_frac", n(0.30)),
            ("r_min", n(1.6)),
            ("filter_type", ch("Cone Density")),
            ("heaviside_beta", n(8.0)),
            ("max_iter", i(32)),
            ("am_overhang", Value::Param("am_overhang".into())),
            ("build_dir", ch("+Z")),
            ("draw_mode", ch("None")),
            (
                "max_member_vol_frac",
                Value::Param("max_member_vol_frac".into()),
            ),
            ("void_drain_factor", n(0.0)),
            ("check_buckling", no()),
            ("iso_method", ch("Marching Tetrahedra")),
        ],
    );
    if let Some(c) = b.p.comp_mut(topopt) {
        c.size = Some([138.0, 78.0]);
    }
    b.con(topopt, "part", part, "design_domain");

    b.note(
        60.0,
        30.0,
        "3D Continuum TopOpt (16x6x8 Hex8, Vf = 0.30, LPBF Ti-6Al-4V): Root_Clamp & Tip_Shear_Load -> Bracket_3D_Envelope -> Bracket_3D_TopOpt (SIMP vs 45-deg AM + Max Thickness).",
    );

    b.p.cases.cases = vec![
        Case {
            name: "Unconstrained 3D SIMP Cantilever Bracket (compliance + stress)".into(),
            active: true,
        },
        Case {
            name: "3D Langelaar 45-deg AM Overhang + Max Member Thickness Cap".into(),
            active: true,
        },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "am_overhang".into(),
            unit: "-".into(),
            description: "enable 3D Langelaar 45-deg AM overhang filter along +Z (0: off, 1: on)"
                .into(),
            values: vec![0.0, 1.0],
        },
        CaseParam {
            name: "max_member_vol_frac".into(),
            unit: "-".into(),
            description: "Wu-Guest local neighborhood volume cap limiting maximum member thickness (0: off)"
                .into(),
            values: vec![0.0, 0.65],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
