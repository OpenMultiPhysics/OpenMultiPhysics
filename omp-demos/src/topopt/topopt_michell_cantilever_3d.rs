//! 3D Michell cantilever continuum structural topology optimization benchmark
//! (Sigmund, Aage & Andreassen 2016).
use crate::prelude::*;

/// 3D Michell cantilever (`25 × 6.25 × 50 mm`, proportions `1 : 1/4 : 2`, `E = 210 GPa`,
/// `ν = 0.3`) clamped along its base (`z = 0`) and loaded horizontally (`F_x = 1000 N`) over the
/// central fifth (`x ∈ [10, 15] mm`) of its top face (`z = 50 mm`). `topopt_solid_3d` solves
/// minimum-compliance SIMP with cone density filtering and Heaviside projection (`β_max = 16`)
/// at target volume fraction `f = 0.15` on a fast `16 × 4 × 32` cubic Hex8 voxel grid (`h = 1.5625 mm`).
///
/// Reference (Sigmund, Aage & Andreassen 2016, *Struct. Multidisc. Optim.* 54(2), 361–373):
/// normalized compliance `Φ = (C · E · t / F²) · f · (L / W)` with `L / W = 2`, `t = 6.25 mm`,
/// `F = 1000 N`, `f = 0.15`:
/// - `32 × 64 × 8` mesh: `Φ = 54.53` (`C ≈ 0.1385 J`)
/// - `48 × 96 × 12` mesh: `Φ = 51.38` (`C ≈ 0.1305 J`)
/// - `64 × 128 × 16` mesh: `Φ = 49.43` (`C ≈ 0.1255 J`)
/// The `16 × 4 × 32` demo grid resolves the characteristic twin-flange Michell truss topology in
/// under a minute (`C ≈ 0.14–0.16 J`, `Φ ≈ 55–63`) and converges monotonically toward the published
/// fine-grid values when `nx, ny, nz` are doubled.
pub fn build() -> Project {
    let (wx, ty, lz) = (0.025_f64, 0.00625_f64, 0.050_f64);
    let mut b = B::new(
        "3D Michell cantilever topology optimization - compliance vs Sigmund-Aage-Andreassen",
        "Minimum-compliance 3D continuum topology optimization of the Michell cantilever benchmark \
         (Sigmund, Aage & Andreassen 2016, Struct. Multidisc. Optim. 54(2), 361-373). The steel \
         design space measures 25 x 6.25 x 50 mm (aspect ratio 1 : 1/4 : 2, E = 210 GPa, nu = 0.3, \
         rho = 7850 kg/m^3), clamped along its base z = 0 and loaded horizontally by F_x = 1000 N \
         across the central fifth (x in [10, 15] mm) of its top face z = 50 mm. Using Connected CAD \
         Domain mode on a 16 x 4 x 32 cubic Hex8 voxel grid (2048 elements, 1.5625 mm voxels) with \
         target volume fraction f = 0.15, cone density filter r_min = 1.4 voxels, and Heaviside \
         projection up to beta = 16, SIMP carves the classic twin-flange diagonal-truss Michell \
         layout. Reference normalized compliance Phi = (C * E * t / F^2) * f * (L / W) from \
         Sigmund, Aage & Andreassen (2016) Table 2 at f = 0.15: Phi = 54.53 (C = 0.1385 J) on \
         32 x 64 x 8, Phi = 51.38 (C = 0.1305 J) on 48 x 96 x 12, and Phi = 49.43 (C = 0.1255 J) \
         on 64 x 128 x 16.",
    );

    b.add_pbr_color(
        "steel_s355",
        "michell_tool_steel",
        "Bead-Blasted Tool Steel (Michell Cantilever)",
        [170, 178, 190, 255],
        0.78,
        0.34,
    );

    // Center: 3D Michell cantilever design space (25 x 6.25 x 50 mm).
    let part = b.add(
        "fe_solid",
        "MichellDesignSpace",
        380.0,
        220.0,
        &[
            ("element", ch("Hexa 20 (corotational)")),
            ("E", n(210.0e9)),
            ("nu", n(0.3)),
            ("rho", n(7850.0)),
            ("gravity", no()),
        ],
    );
    if let Some(c) = b.p.comp_mut(part) {
        c.size = Some([146.0, 78.0]);
        c.material = Some("michell_tool_steel".into());
    }
    let part_geom = GeometryAsset {
        name: "MichellDesignSpace".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Box {
            center: pv3([0.5 * wx, 0.5 * ty, 0.5 * lz]),
            size: pv3([wx, ty, lz]),
            rot_deg: pv3([0.0; 3]),
        })],
        interfaces: vec![
            geom_iface("design_domain", GeomEntityKind::Face, GeomSelector::All),
            box_iface("base_clamp", [-0.0005, -0.0005, -0.0005], [wx + 0.0005, ty + 0.0005, 0.0004]),
            box_iface("top_central_fifth", [0.4 * wx, -0.0005, lz - 0.0004], [0.6 * wx, ty + 0.0005, lz + 0.0005]),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(part, part_geom, ElemShape::Hex20, 0.005, 0.005, 1.3);

    // Left column: base clamp and top horizontal shear load.
    let clamp = b.add(
        "fixed_support",
        "BaseClamp",
        130.0,
        155.0,
        &[("cx", yes()), ("cy", yes()), ("cz", yes())],
    );
    b.con(clamp, "to", part, "base_clamp");

    let shear_load = b.add(
        "force",
        "TopShearLoad",
        130.0,
        285.0,
        &[("dir", v3(1000.0, 0.0, 0.0))],
    );
    b.con(shear_load, "to", part, "top_central_fifth");

    // Right column: 3D continuum Hex8 SIMP topology optimizer (Connected CAD Domain).
    let topopt = b.add(
        "topopt_solid_3d",
        "Michell_3D_TopOpt",
        640.0,
        220.0,
        &[
            ("problem", ch("Connected CAD Domain")),
            ("nx", i(16)),
            ("ny", i(4)),
            ("nz", i(32)),
            ("vol_frac", n(0.15)),
            ("r_min", n(1.4)),
            ("filter_type", ch("Cone Density")),
            ("heaviside_beta", n(16.0)),
            ("max_iter", i(60)),
            ("am_overhang", no()),
            ("build_dir", ch("+Z")),
            ("draw_mode", ch("None")),
            ("max_member_vol_frac", n(0.0)),
            ("void_drain_factor", n(0.0)),
            ("check_buckling", no()),
            ("iso_method", ch("Marching Tetrahedra")),
        ],
    );
    if let Some(c) = b.p.comp_mut(topopt) {
        c.size = Some([146.0, 78.0]);
    }
    b.con(topopt, "part", part, "design_domain");

    b.note(
        70.0,
        45.0,
        "Sigmund, Aage & Andreassen (2016) 3D Michell cantilever (25 x 6.25 x 50 mm, f = 0.15, \
         F_x = 1 kN): 16 x 4 x 32 Hex8 SIMP with Heaviside beta -> 16.",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
