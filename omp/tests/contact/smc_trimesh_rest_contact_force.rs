//! A sphere resting on the two-triangle top face of a rigid triangle-mesh slab (SMC contact) is held by one contact
//! whose force equals its weight, also when it rests on the diagonal edge the two triangles share, and also when the
//! slab is translated and rotated. The mesh de-duplication of the Bullet collision system classified contact points
//! of rigid meshes in the wrong space (world position against shape-local vertices) and so dropped or doubled
//! contacts on shared edges.
//!
//! Sphere R = 0.1 m, ρ = 1000 kg/m³: m = 4.189 kg, weight m·g = 41.09 N. The slab is a closed box 2 × 2 × 0.1 m
//! whose top face has the diagonal y = x (local frame). Cases: sphere over the diagonal at the slab centre (an edge
//! shared by both triangles), over a point of the diagonal away from the centre, over the interior of one triangle, and
//! over a point of the diagonal of a slab moved by (2, −1, 0.3) m and turned by 30° about Z.
//! Checks over the last 0.2 s of a 1 s run (the sphere has come to rest on the contact stiffness):
//! * the number of contacts is 1 (a doubled edge contact would give 2);
//! * the mean contact force on the sphere is the weight within 1 % (the run gave 41.092 N, the exact weight).

use crate::common::*;

fn rest(floor_pos: [f64; 3], floor_rot: f64, local: [f64; 2]) -> (f64, f64, f64) {
    let dir = std::env::temp_dir().join("omp_test_smc_trimesh_slab");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("slab.obj");
    let v = [
        [-1.0, -1.0, -0.1],
        [1.0, -1.0, -0.1],
        [1.0, 1.0, -0.1],
        [-1.0, 1.0, -0.1],
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    let faces = [
        [1, 3, 2],
        [1, 4, 3],
        [5, 6, 7],
        [5, 7, 8],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 4, 8],
        [3, 8, 7],
        [4, 1, 5],
        [4, 5, 8],
    ];
    let mut obj = String::new();
    for p in v {
        obj += &format!("v {} {} {}\n", p[0], p[1], p[2]);
    }
    for fc in faces {
        obj += &format!("f {} {} {}\n", fc[0], fc[1], fc[2]);
    }
    std::fs::write(&path, obj).unwrap();

    let (c, s) = (floor_rot.to_radians().cos(), floor_rot.to_radians().sin());
    let world = [floor_pos[0] + c * local[0] - s * local[1], floor_pos[1] + s * local[0] + c * local[1]];
    let (r, rho, g) = (0.1f64, 1000.0f64, 9.81f64);
    let mut bld = B::new("sphere on a mesh slab", "");
    let slab = bld.add(
        "body",
        "Slab",
        0.0,
        0.0,
        &[
            ("density", n(rho)),
            ("fixed", b(true)),
            ("collide", b(true)),
            ("pos", v3(floor_pos[0], floor_pos[1], floor_pos[2])),
            ("rot", v3(0.0, 0.0, floor_rot)),
        ],
    );
    bld.set_geom(
        slab,
        GeometryAsset {
            name: "Slab".into(),
            dim: GeomDim::D3,
            features: vec![geom_union(GeomOp::SurfaceImport {
                src: omp::geom::ImportSource::from_path(path.display().to_string()),
            })],
            ..Default::default()
        },
    );
    let ball = bld.add(
        "body",
        "Ball",
        100.0,
        0.0,
        &[("density", n(rho)), ("pos", v3(world[0], world[1], floor_pos[2] + r)), ("collide", b(true))],
    );
    bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], r));
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, 0.0, -g];
    p.study.contact_method = omp::model::ContactMethod::Smc;
    p.study.t_end = 1.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 5e-3;
    let res = run(&p, 0);
    let from = res.time.iter().position(|t| *t >= 0.8).expect("time");
    let mean = |name: &str| {
        let y = channel(&res, "Ball", name);
        y[from..].iter().sum::<f64>() / (y.len() - from) as f64
    };
    (mean("contact force z"), mean("number of contacts"), 4.0 / 3.0 * std::f64::consts::PI * r.powi(3) * rho * g)
}

#[test]
fn smc_trimesh_rest_contact_force() {
    let mut fails = vec![];
    for (what, pos, rot, local) in [
        ("on the diagonal at the centre", [0.0, 0.0, 0.0], 0.0, [0.0, 0.0]),
        ("on the diagonal off centre", [0.0, 0.0, 0.0], 0.0, [0.5, 0.5]),
        ("inside a triangle", [0.0, 0.0, 0.0], 0.0, [0.5, 0.2]),
        ("on the diagonal of a moved, turned slab", [2.0, -1.0, 0.3], 30.0, [0.4, 0.4]),
    ] {
        let (f, nc, w) = rest(pos, rot, local);
        println!("{what}: contact force {f:.3} N (weight {w:.3} N), contacts {nc:.2}");
        if (nc - 1.0).abs() > 1e-9 {
            fails.push(format!("{what}: {nc} contacts instead of 1"));
        }
        if rel(f, w) > 0.01 {
            fails.push(format!("{what}: contact force {f:.3} N vs weight {w:.3} N"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
