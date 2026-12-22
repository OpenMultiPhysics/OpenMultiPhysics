//! Flagship 3D volumetric Darcy-Brinkman fluid flow and Conjugate Heat Transfer (CHT) cold-plate
//! and flow-manifold topology optimization.
use crate::prelude::*;
use omp_core::geom::convert::box_face_interfaces;
use omp_core::library::Domain;
use omp_core::materials::{MaterialAppearance, find_builtin_material};

fn push_pbr_mat(
    b: &mut B,
    base_id: &str,
    id: &str,
    name: &str,
    app: MaterialAppearance,
) {
    if let Some(mut m) = find_builtin_material(base_id) {
        m.id = id.into();
        m.name = name.into();
        m.color = app.color;
        m.appearance = Some(app);
        b.p.materials.push(m);
    }
}

fn set_size(b: &mut B, id: u32, w: f32, h: f32) {
    if let Some(c) = b.p.comp_mut(id) {
        c.size = Some([w, h]);
    }
}

/// Flagship 3D volumetric Darcy–Brinkman incompressible Navier–Stokes and Conjugate Heat Transfer
/// (CHT) topology optimization (`topopt_fluid_cht` in `"3D (Volumetric)"` mode) on a `12 x 8 x 5`
/// 3D Marker-and-Cell (MAC) staggered finite-volume grid ($V_f = 0.45$, $Re = 15$, `18` GCMMA
/// iterations) with exact coupled 3D fluid–thermal discrete adjoints.
///
/// Model-map setup:
/// - `ColdPlate_3D_Domain` (`cfd_domain`, 3D D3Q19 water at $300\text{ K}$, $0.06 \times 0.04
///   \times 0.02\text{ m}$, no-slip walls, thermal enabled) defines the 3D fluid/thermal volume.
/// - `Coolant_Inlet` (`cfd_inlet`, wired to `"face x0"`) supplies $300\text{ K}$ coolant.
/// - `Heated_Baseplate` (`cfd_body`, resolved CHT) couples to `Baseplate_Node` (`th_mass`) and
///   `Baseplate_Heat` (`th_heat_source`, $120\text{ W}$).
/// - `Fluid_CHT_3D_TopOpt` (`topopt_fluid_cht`, `dim_mode = "3D (Volumetric)"`) wires `"fluid"` to
///   `ColdPlate_3D_Domain."objects"` and `"heat"` to `Baseplate_Node."node"`.
///
/// Outputs a closed 3D Marching Tetrahedra fluid-channel surface mesh colored by multi-field
/// per-vertex physics (`"Temperature"` [K], `"Velocity"` [m/s], `"Fluid Density"`), a complete
/// [`omp_core::topopt::VolumeField3D`] (`density`, `solid_density`, `velocity_mag`, `vx`, `vy`, `vz`,
/// `pressure`, `temperature`) for live 3D iso-thresholding and ParaView `.vtu` export, 3D port and
/// baseplate annotations, and mid-Z 2D section fields.
///
/// Analytic & benchmark checks (Borrvall & Petersson 2003; Alexandersen et al. 2014; Harlow & Welch
/// 1965; Patankar 1980; Svanberg 2002):
/// - **Exact 3D discrete conservation:** 3D staggered MAC velocity–pressure coupling guarantees
///   cell-wise divergence-free continuity $\|\nabla_h \cdot \mathbf{u}\|_\infty < 10^{-10}$ and
///   global thermal energy conservation across the full 3D control volume.
/// - **Case 0 (`3D Conjugate Heat Transfer Cold Plate`):** Water-cooled $60 \times 40 \times 20\text{ mm}$
///   aluminum heat sink heated from below ($120\text{ W}$ / $50\text{ kW/m}^2$); carves 3D
///   branching channels diving toward the heated $z = 0$ baseplate to minimize weighted pressure
///   drop and Kreisselmeier–Steinhauser peak baseplate temperature.
/// - **Case 1 (`3D Flow Manifold Splitter (1-to-2 Equal Split)`):** $80 \times 60 \times 40\text{ mm}$
///   3D single-inlet to dual-outlet (East + North) flow distributor jointly minimizing viscous
///   power dissipation and 50/50 outlet flow-rate imbalance.
pub fn build() -> Project {
    let mut b = B::new(
        "3D fluid and CHT topology optimization - volumetric cold plate and manifold splitter",
        "Flagship 3D volumetric Darcy-Brinkman Navier-Stokes and Conjugate Heat Transfer (CHT) \
topology optimization on a 12x8x5 3D staggered Marker-and-Cell (MAC) finite-volume grid \
(V_f = 0.45, Re = 15, pressure weight = 0.35, 18 GCMMA iterations) with exact coupled 3D \
fluid-thermal discrete adjoints, 3D Marching Tetrahedra fluid-channel surface extraction \
(colored by Temperature [K], Velocity [m/s], and Fluid Density), full 3D VolumeField3D export, \
and 3D port/baseplate annotations. Model-map setup: a 3D water CFD Fluid Domain \
(ColdPlate_3D_Domain, 0.06 x 0.04 x 0.02 m, D3Q19, thermal enabled, T0 = 300 K) is wired to \
Coolant_Inlet on face x0 and a resolved-CHT Heated_Baseplate coupled to Baseplate_Node and a \
120 W Baseplate_Heat source; Fluid_CHT_3D_TopOpt runs topopt_fluid_cht in 3D (Volumetric) mode. Naming notes: the Coolant_Inlet kind is the generic opening whose only non-wave mode is called 'Gas jet' (it supplies the mass flow and temperature; the fluid is the water of the domain), and the case parameter [problem] uses the optimizer's problem names, in which 'Cold Plate CHT 2D' is the shared name of the cold-plate problem (it runs as the 3D volumetric cold plate here because the optimizer mode is 3D (Volumetric)). \
Cases compare: (1) 3D Liquid-Cooled Cold Plate CHT (branching 3D channels over a heated bottom \
baseplate minimizing pressure drop and KS peak temperature) and (2) 3D 1-to-2 Flow Manifold \
Splitter (West inlet dividing evenly across East and North 3D outlets while minimizing hydraulic \
power dissipation; Borrvall & Petersson 2003; Alexandersen et al. 2014; Patankar 1980).",
    );

    // Realistic C11000 micro-fin copper cold plate and translucent polycarbonate manifold cover PBR materials.
    push_pbr_mat(
        &mut b,
        "cu_c11000",
        "c11000_microfin_copper",
        "C11000 Micro-Fin Copper Cold Plate",
        MaterialAppearance {
            color: [204, 128, 82, 255],
            metallic: 0.92,
            roughness: 0.24,
            ..Default::default()
        },
    );
    push_pbr_mat(
        &mut b,
        "polycarbonate",
        "polycarbonate_manifold_cover",
        "Translucent Polycarbonate Manifold Cover",
        MaterialAppearance {
            color: [195, 224, 244, 108],
            metallic: 0.0,
            roughness: 0.08,
            opacity: 0.36,
            transmission: 0.72,
            ior: 1.585,
            ..Default::default()
        },
    );

    // 1. Primary 3D water CFD domain (0.06 x 0.04 x 0.02 m)
    let dom = b.add(
        "cfd_domain",
        "ColdPlate_3D_Domain",
        355.0,
        190.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("fluid", ch("Water (20 °C)")),
            ("thermal", yes()),
            ("T0", n(300.0)),
            ("cells", i(48)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
        ],
    );
    let mut dom_asset = box_asset(
        "ColdPlate_3D_Domain",
        [0.03, 0.02, 0.01],
        [0.06, 0.04, 0.02],
        [0.0; 3],
    );
    dom_asset.interfaces = box_face_interfaces(
        [0.03, 0.02, 0.01],
        [0.06, 0.04, 0.02],
        [
            "face x0", "face x1", "face y0", "face y1", "face z0", "face z1",
        ],
        Some(Domain::Fluid),
    );
    b.set_geom(dom, dom_asset);
    if let Some(c) = b.p.comp_mut(dom) {
        c.material = Some("polycarbonate_manifold_cover".into());
    }
    set_size(&mut b, dom, 138.0, 76.0);

    // 2. Coolant inlet on West face (x = 0)
    let inlet = b.add(
        "cfd_inlet",
        "Coolant_Inlet",
        120.0,
        170.0,
        &[
            ("mode", ch("Gas jet")),
            ("flow", f(FnSpec::Const { v: 0.05 })),
            ("T", f(FnSpec::Const { v: 300.0 })),
        ],
    );
    set_size(&mut b, inlet, 108.0, 56.0);

    // 3. Heated bottom aluminum baseplate region (resolved CHT)
    let baseplate = b.add(
        "cfd_body",
        "Heated_Baseplate",
        355.0,
        320.0,
        &[
            ("source", ch("Geometry asset")),
            ("heat", ch("Resolved (LBM temperature field)")),
        ],
    );
    b.set_geom(
        baseplate,
        box_asset(
            "Heated_Baseplate",
            [0.03, 0.02, 0.002],
            [0.06, 0.04, 0.004],
            [0.0; 3],
        ),
    );
    if let Some(c) = b.p.comp_mut(baseplate) {
        c.material = Some("c11000_microfin_copper".into());
    }
    set_size(&mut b, baseplate, 124.0, 60.0);

    // 4. Lumped thermal node + 120 W baseplate heat source (50 kW/m^2 over 60 x 40 mm)
    let th_node = b.add(
        "th_mass",
        "Baseplate_Node",
        355.0,
        445.0,
        &[("c", n(18.0)), ("T0", n(300.0))],
    );
    set_size(&mut b, th_node, 118.0, 56.0);

    let heat_load = b.add(
        "th_heat_source",
        "Baseplate_Heat",
        120.0,
        445.0,
        &[("P", f(FnSpec::Const { v: 120.0 }))],
    );
    set_size(&mut b, heat_load, 108.0, 56.0);

    // 5. 3D Volumetric Fluid & CHT topology optimization analysis block on the right
    let topopt = b.add(
        "topopt_fluid_cht",
        "Fluid_CHT_3D_TopOpt",
        605.0,
        290.0,
        &[
            ("dim_mode", ch("3D (Volumetric)")),
            ("problem", Value::Param("problem".into())),
            ("nx", i(12)),
            ("ny", i(8)),
            ("nz", i(5)),
            ("vol_frac", n(0.45)),
            ("reynolds", n(15.0)),
            ("weight_pressure", n(0.35)),
            ("max_iter", i(18)),
        ],
    );
    set_size(&mut b, topopt, 142.0, 76.0);

    // Clean, non-overlapping wiring
    b.con(inlet, "domain", dom, "face x0");
    b.con(baseplate, "domain", dom, "objects");
    b.con(baseplate, "heat", th_node, "node");
    b.con(heat_load, "node", th_node, "node");
    b.con(topopt, "fluid", dom, "objects");
    b.con(topopt, "heat", th_node, "node");

    b.note(
        60.0,
        30.0,
        "3D Volumetric Fluid/CHT TopOpt (12x8x5 3D MAC, Vf = 0.45, Re = 15, 120 W baseplate): ColdPlate_3D_Domain + Thermal Network -> Fluid_CHT_3D_TopOpt.",
    );

    b.p.cases.cases = vec![
        Case {
            name: "3D Conjugate Heat Transfer Cold Plate (60x40x20 mm, water/Al6061)".into(),
            active: true,
        },
        Case {
            name: "3D Flow Manifold Splitter (1-to-2 equal East/North split)".into(),
            active: true,
        },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "problem".into(),
        description: "3D volumetric Darcy-Brinkman fluid or CHT benchmark problem".into(),
        options: vec![
            "Cold Plate CHT 2D".into(),
            "Manifold Splitter 3D".into(),
        ],
        values: vec![
            "Cold Plate CHT 2D".into(),
            "Manifold Splitter 3D".into(),
        ],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
