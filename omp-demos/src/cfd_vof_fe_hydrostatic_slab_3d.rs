#![allow(unused_imports)]
use super::*;
use omp_core::cfd::defs::COUPLINGS;
use omp_core::fe::ElemShape;
use omp_core::geom::{GeomEntityKind, GeomInterfaceDef, GeomSelector};
use omp_core::library::Domain;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Hydrostatic wall pressure of a liquid column on an FE slab (3D free-surface lattice Boltzmann → FE nodal loads).
///
/// Tank `0.22 × 0.3 × 0.22 m` (`22 × 30 × 22` cells of 10 mm; the no-slip walls take the outermost cell layer, so the
/// liquid spans exactly the slab's `0.2 × 0.2 m` top face), an aluminium slab `0.2 × 0.02 × 0.2 m` forms the floor
/// (clamped on its underside, tetrahedra of 20 mm), water (`ρ = 998.2 kg/m³`) fills the tank 0.10 m above the slab.
/// Analytic check: pressure on the slab `p = ρ g h = 979 Pa`, load `ρ g h A = 998.2·9.81·0.10·0.04 = 39.2 N` (−y);
/// the clamp reacts with `+39.2 N` (gravity of the slab is off).
pub fn build() -> Project {
    let rho = 998.2;
    let mut b = B::new(
        "Hydrostatic load of a water column on an FE slab (VOF wall pressure → FE loads)",
        "A tank of 0.22 × 0.3 × 0.22 m (22 × 30 × 22 cells of 10 mm, no-slip walls that take the outermost cell layer, so the liquid spans exactly the slab's 0.2 × 0.2 m top face; free surface, gravity 9.81 m/s² along −y; water-like ρ = 998.2 kg/m³, ν = 0.02 m²/s so that the lattice relaxation time is 0.8) has an aluminium slab \
         (E = 70 GPa, ν = 0.33, 0.2 × 0.02 × 0.2 m, tetrahedra of 20 mm, clamped on its underside) as its floor and holds water up to 0.10 m above the slab (the liquid region fills y from −0.13 to −0.03 m). The CFD body is wired to the slab's \
         connection area 'wetted' (all nodes) with the simplified coupling (the slab is voxelized as the solid floor of the lattice) and 'VOF wall pressure → FE loads' on: probes 15 mm above the centroid of every surface triangle read the gauge pressure of the liquid, a \
         moving least-squares plane fit with the hydrostatic correction ρ g·15 mm gives the wall pressure at the facets (dry probes = gas at zero), and the consistent nodal forces −p n dA act on the slab's nodes (the buoyancy of the displaced fluid is not added: the lattice pressure already contains the head). \
         Analytic check: p = ρ g h = 998.2·9.81·0.10 = 979 Pa on the top face of area 0.04 m², i.e. a load of 39.2 N pushing the slab down: 'Slab flow' channels 'wall pressure force y' = −39.2 N (the lattice free-surface step puts the surface in the middle of its interface cell: ±5 % for h = 10 cells), \
         'max. wall pressure' ≈ 979 Pa (the top face is the only wet one: the others touch the solid floor and walls of the lattice and read dry), and the clamp ('Base support') reacts with 'reaction Fy' = +39.2 N once the slab has stopped ringing. \
         Plots: wall pressure force y and maximum wall pressure of 'Slab flow'; reaction Fy of 'Base support'; 3D view: the slab coloured by its deformation, the liquid.",
    );
    let slab = b.add(
        "fe_solid",
        "Slab",
        200.0,
        260.0,
        &[("element", ch("Tetra 4 (corotational)")), ("E", n(7.0e10)), ("nu", n(0.33)), ("rho", n(2700.0)), ("beta", n(1e-4)), ("gravity", Value::Bool(false))],
    );
    b.set_geom_mesh(
        slab,
        solid_box_asset([-0.1, -0.15, -0.1], [0.1, -0.13, 0.1], vec![plane_iface("base", [0.0, -0.15, 0.0], [0.0, 1.0, 0.0]), GeomInterfaceDef { name: "wetted".into(), entity_kind: GeomEntityKind::Face, selectors: vec![GeomSelector::All], surface_only: true, frame_axis: None, default_domain: Some(Domain::Mech) }], 0.02),
        ElemShape::Tet4,
        0.02,
        0.02,
        1.3,
    );
    let sup = b.add("fixed_support", "Base support", 40.0, 260.0, &[]);
    b.con(sup, "to", slab, "base");
    let dom = b.add(
        "cfd_domain",
        "Tank",
        560.0,
        260.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(30)),
            ("fluid", ch("Custom")),
            ("rho", n(rho)),
            ("nu", n(0.02)),
            ("gravity", yes()),
            ("free_surface", yes()),
            ("surface_tension", n(0.0)),
            ("u_inf", fc(0.0)),
            ("init_flow", no()),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("u_ref", n(1.0)),
            ("u_lat", n(0.05)),
            ("precision", ch("FP32")),
            ("frame_px", i(64)),
            ("vol_cells", i(12000)),
        ],
    );
    b.set_geom(dom, box_asset("Tank", [0.0; 3], [0.22, 0.3, 0.22], [0.0; 3]));
    let body = b.add("cfd_body", "Slab flow", 380.0, 120.0, &[("coupling", ch(COUPLINGS[0])), ("vof_loads", yes()), ("relax", n(1.0))]);
    let liq = b.add("cfd_liquid", "Water", 740.0, 120.0, &[("source", ch("Box / rectangle")), ("center", v3(0.0, -0.08, 0.0)), ("size", v3(0.2, 0.10, 0.2))]);
    b.con(body, "body", slab, "wetted");
    b.con(body, "domain", dom, "objects");
    b.con(liq, "domain", dom, "objects");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -9.81, 0.0];
    s.t_end = 0.6;
    s.dt = 0.01;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}
