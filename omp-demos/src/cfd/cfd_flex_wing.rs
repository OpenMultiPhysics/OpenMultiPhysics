use crate::prelude::*;
use omp_core::fe::Plane;
use omp_core::library::Domain;

/// Root clamp of the wing: two jaws along the root chord (rotated with the 5° angle of attack), a post and a foot on the
/// floor of the tunnel. Drawn only: the root itself is held by the FE support of the 'root' interface.
fn clamp_asset() -> GeometryAsset {
    let plate = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0, 0.0, -5.0]) };
    let (cos, sin) = (5.0f64.to_radians().cos(), 5.0f64.to_radians().sin());
    let at = |u: f64, z: f64| [u * cos, -u * sin, z];
    cad_union(
        "RootClamp",
        vec![
            ("Jaws", plate(at(0.05, -0.012), [0.116, 0.016, 0.024])),
            ("Post", plate(at(0.05, -0.058), [0.030, 0.012, 0.070])),
            ("Foot", plate(at(0.05, -0.096), [0.140, 0.060, 0.008])),
        ],
    )
}

/// Flexible cantilever wing (FE shell) in a 3D lattice Boltzmann flow: detailed (element-wise immersed boundary) fluid–structure coupling.
pub fn build() -> Project {
    let mut b = B::new(
        "Flexible wing in a 15 m per s air stream (3D CFD + FE shell, detailed FSI)",
        "Aeroelastic deflection of a flexible flat-plate wing: a 0.4 m span, 0.1 m chord, 1 mm thick plate of a carbon / epoxy laminate (quasi-isotropic: E = 50 GPa, ρ = 1600 kg/m³; Reissner shell, 8 × 32 elements, first bending mode ≈ 5.6 Hz in vacuum) is clamped at its root (z = 0, connection area 'root' with a fixed support) and held at 5° angle of attack in an air stream of 15 m/s (Re = U∞·c/ν ≈ 10⁵). The flow is simulated with the `omp-lbm` lattice Boltzmann solver (D3Q19 with LES, 160 × 100 × 140 cells of 5 mm, 20 cells along the chord, far-field faces; the box reaches 0.25 m upstream, 0.45 m downstream, 0.1 m below the root and 0.2 m above the tip, so the root end is open to the flow). The second connection area 'wetted' holds all nodes of the shell and is wired to a CFD immersed body with the detailed coupling: immersed boundary markers 0.7 cells apart cover every shell element (both sides), they follow the deformed plate with their own velocities, the fluid gets a direct-forcing force at each marker and the opposite, element-wise force acts on the nodes of the shell. The plate is a sheet thinner than a cell, which the immersed boundary handles without thickening. The lift therefore bends the wing: a quick lifting-line estimate (finite wing of aspect ratio 4, C_L ≈ 0.37, 5 N/m of span, uniform load on a cantilever) gives a tip deflection of ≈ 4 cm (10 % of the span); the lift is applied ahead of the mid-chord elastic axis, so the wing also twists nose-up by a fraction of a degree, and the deflection in turn changes the loading towards the tip. The start is impulsive (free stream everywhere, plate suddenly in it), so the wing rings at its natural frequency (lower in air because of the added mass) around the new equilibrium and is damped by the flow; the run covers about 19 flow-through times of the box and 5 periods of the first mode. CFD view: speed / vorticity / pressure on the mid-span plane (z = 0.2 m), the whole 3D flow and the surface pressure on the deformed wing. Plots: elastic deformation, maximum displacement and nodal loads of the immersed body, lift and drag (C_l, C_d with the plate area as reference), and the wake probe 0.15 m behind the trailing edge. The domain's 'Fluid–structure coupling' attribute switches all objects between the detailed and the simplified coupling (the plate is then voxelized as a rigid two-cell slab that follows the best-fit rigid motion of its nodes and the resultant load is spread over the nodes, so the wing bends with the total lift but without its distribution): use it, or a case parameter, to compare both. Self weight is off, so that the deflection is aerodynamic.",
    );
    let wing = b.add(
        "fe_shell",
        "Wing",
        200.0,
        260.0,
        &[("element", ch("Reissner shell (4-node)")), ("t", n(0.001)), ("E", n(5.0e10)), ("nu", n(0.3)), ("rho", n(1600.0)), ("beta", n(1e-4)), ("gravity", Value::Bool(false))],
    );
    // chord (u) along x, span (v) along z: the plate plane is rotated 90° about x and then −5° about z (angle of attack 5°: trailing edge down)
    let mut wing_asset = shell_asset(
        vec![geom_union(GeomOp::Rect { center: pv2([0.05, 0.2]), size: pv2([0.1, 0.4]), angle_deg: pnum(0.0) })],
        vec![
            plane_iface("root", [0.0; 3], [0.0, 0.0, 1.0]),
            GeomInterfaceDef {
                name: "wetted".into(),
                entity_kind: GeomEntityKind::Face,
                selectors: vec![GeomSelector::All],
                surface_only: true,
                frame_axis: None,
                default_domain: Some(Domain::Mech),
            },
        ],
        0.0125,
    );
    wing_asset.plane = Plane { origin: [0.0; 3], rot: [90.0, 0.0, -5.0] };
    b.set_geom_mesh(wing, wing_asset, ElemShape::Quad4, 0.0125, 0.0125, 1.3);
    b.fix(wing, "root", 40.0, 260.0);
    let clamp = b.add("body", "Root clamp", 40.0, 120.0, &[("fixed", yes())]);
    b.set_geom(clamp, clamp_asset());
    let dom = b.add(
        "cfd_domain",
        "Wind tunnel",
        560.0,
        260.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(160)),
            ("u_inf", f(FnSpec::Const { v: 15.0 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("fsi", ch(omp_core::cfd::defs::FSI_MODES[0])),
            ("frame_px", i(320)),
        ],
    );
    b.set_geom(dom, box_asset("Wind tunnel", [0.15, 0.0, 0.25], [0.8, 0.5, 0.7], [0.0; 3]));
    let body = b.add("cfd_body", "Wing flow", 380.0, 120.0, &[("coupling", ch(omp_core::cfd::defs::COUPLINGS[1])), ("spacing", n(0.7)), ("relax", n(1.0)), ("a_ref", n(0.04))]);
    let probe = b.add("cfd_probe", "Wake probe", 560.0, 100.0, &[("pos", v3(0.25, -0.02, 0.2))]);
    b.con(body, "body", wing, "wetted");
    b.con(body, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 1.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}
