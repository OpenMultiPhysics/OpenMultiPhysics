#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomDim, GeomOp, GeometryAsset};
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Unified Vertex Block Descent (`vbd_body`) cloth sheet draping symmetrically over a fixed
/// Chrono rigid sphere collider via two-way penalty contact and Coulomb friction.
///
/// Analytic / physical references (Chen et al. 2024; Grinspun et al. 2003; Van Gelder 1998):
/// - Square woven cloth sheet: 0.80 m x 0.80 m x 0.002 m, nx = 18, ny = 18 (361 vertices,
///   648 triangles), rho = 400 kg/m^3 => areal density 0.80 kg/m^2, total cloth mass
///   m_cloth = 400 * 0.80 * 0.80 * 0.002 = 0.512 kg, weight W = m_cloth * g = 5.0227 N.
/// - Released horizontally at z = 0.72 m (4 cm above crown z = 0.68 m of a fixed sphere of
///   radius R = 0.18 m centered at [0, 0, 0.50] m): initial contact occurs at
///   t_hit = sqrt(2 * 0.04 / 9.81) = 0.090 s.
/// - Geometric drape clearance: half-diagonal 0.566 m minus equator arc (pi/2)*R = 0.283 m
///   leaves a ~0.283 m hanging corner skirt (corner elevation z ~= 0.22 m > floor_z = 0.0 m),
///   so the sphere carries 100% of the cloth weight in static equilibrium:
///   Cloth | rigid_fz -> -W = -5.023 N (downward contact load on Sphere), with finite bounded
///   elastic/kinetic energy, smooth drape (Cloth | com_z settling from 0.72 m to ~0.48-0.52 m),
///   and zero NaN or element inversion.
pub fn build() -> Project {
    let mut b = B::new(
        "VBD cloth sheet drape over a rigid sphere (GPU)",
        "A 0.80 m x 0.80 m woven cloth sheet (thickness 2 mm, rho = 400 kg/m^3, mass m = 0.512 kg, \
         weight W = 5.023 N, E = 50 kPa, bending rigidity 5e-4 N*m, nx = 18, ny = 18 -> 361 vertices) \
         is released from z = 0.72 m to drape symmetrically over a fixed Chrono rigid sphere (R = 0.18 m, \
         center z = 0.50 m, crown z = 0.68 m) using primal graph-colored Vertex Block Descent (vbd_body, \
         Chen et al. 2024; Discrete Shells bending, Grinspun et al. 2003) on CubeCL GPU (omp-vbd) or \
         in-process Rayon CPU fallback. Analytic checks: (1) free-fall touchdown on the sphere crown occurs \
         at t_hit = sqrt(2*0.04/9.81) = 0.090 s; (2) the draped skirt stays above floor_z = 0 m \
         (corner z ~= 0.22 m), so static equilibrium transfers 100% of the cloth weight onto the sphere \
         collider, Cloth | rigid_fz -> -m*g = -5.023 N (downward force on Sphere); (3) all 361 vertices \
         remain smooth and finite with Cloth | com_z settling from 0.72 m to ~0.48-0.52 m and decaying \
         kinetic energy.",
    );

    b.add(
        "vbd_body",
        "Cloth",
        240.0,
        160.0,
        &[
            ("kind", ch("Cloth Sheet")),
            ("dims", v3(0.80, 0.80, 0.002)),
            ("pos", v3(0.0, 0.0, 0.72)),
            ("nx", i(18)),
            ("ny", i(18)),
            ("nz", i(1)),
            ("rho", n(400.0)),
            ("young", n(5.0e4)),
            ("nu", n(0.3)),
            ("bending", n(5.0e-4)),
            ("damping", n(0.005)),
            ("substeps", i(4)),
            ("iterations", i(10)),
            ("pin_mode", ch("None")),
            ("friction", n(0.35)),
            ("floor_z", n(0.0)),
            ("coupled_bodies", txt("Sphere")),
            ("backend", ch("Auto (GPU)")),
        ],
    );

    let sphere = b.add(
        "body",
        "Sphere",
        480.0,
        160.0,
        &[
            ("fixed", yes()),
            ("pos", v3(0.0, 0.0, 0.50)),
            ("collide", yes()),
            ("friction", n(0.45)),
        ],
    );
    b.set_geom(sphere, sphere_asset("Sphere", [0.0; 3], 0.18));
    b.p.comp_mut(sphere).unwrap().material = Some("brass_c360".into());

    // Grounded steel pedestal supporting Sphere down to Floor (visual-only, preserving exact Cloth | rigid_fz)
    let ped = b.add("body", "SpherePedestal", 660.0, 160.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(
        ped,
        GeometryAsset {
            name: "SpherePedestal".into(),
            dim: GeomDim::D3,
            features: vec![
                geom_union(GeomOp::Cylinder {
                    a: pv3([0.0, 0.0, 0.0]),
                    b: pv3([0.0, 0.0, 0.34]),
                    radius: pnum(0.032),
                }),
                geom_union(GeomOp::Cylinder {
                    a: pv3([0.0, 0.0, 0.0]),
                    b: pv3([0.0, 0.0, 0.02]),
                    radius: pnum(0.11),
                }),
            ],
            ..Default::default()
        },
    );
    b.p.comp_mut(ped).unwrap().material = Some("steel_s355".into());

    let floor = b.add(
        "floor",
        "Floor",
        360.0,
        320.0,
        &[("friction", n(0.35)), ("restitution", n(0.1))],
    );
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.05], [1.6, 1.6, 0.1], [0.0; 3]));

    b.note(
        80.0,
        40.0,
        "VBD Cloth (18x18, m = 0.512 kg, W = 5.023 N) draping over rigid Sphere (R = 0.18 m): Cloth | rigid_fz -> -5.023 N",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.0;
    s.dt = 5.0e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}
