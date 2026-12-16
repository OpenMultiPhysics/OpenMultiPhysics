//! A mesh body (ChBodyAuxRef) whose center of mass is away from its reference origin, pushed by a
//! body-fixed force F through the reference origin: a_COM = F/m, α = J⁻¹·((p_ref − p_COM) × F), and
//! the reported acceleration is that of the reference point, a_COM + α × (p_ref − p_COM).

use crate::common::*;

#[test]
fn mesh_body_local_force() {
    // a 0.2 × 0.1 × 0.1 m box with a corner at the reference origin: COM at (0.1, 0.05, 0.05)
    let (lx, ly, lz) = (0.2, 0.1, 0.1);
    let dir = std::env::temp_dir().join("omp_test_mesh_body_local_force");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("box.obj");
    let v = [
        [0.0, 0.0, 0.0],
        [lx, 0.0, 0.0],
        [lx, ly, 0.0],
        [0.0, ly, 0.0],
        [0.0, 0.0, lz],
        [lx, 0.0, lz],
        [lx, ly, lz],
        [0.0, ly, lz],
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

    let (rho, fx) = (1000.0, 10.0);
    let mut bld = B::new("mesh body force", "");
    let body = bld.add("body", "Box", 100.0, 0.0, &[("density", n(rho))]);
    bld.set_geom(
        body,
        GeometryAsset {
            name: "Box".into(),
            dim: GeomDim::D3,
            features: vec![geom_union(GeomOp::SurfaceImport {
                src: omp::geom::ImportSource { path: path.display().to_string(), ..Default::default() },
            })],
            ..Default::default()
        },
    );
    let force = bld.add(
        "force",
        "Push",
        0.0,
        0.0,
        &[("dir", v3(fx, 0.0, 0.0)), ("point", v3(0.0, 0.0, 0.0)), ("local", b(true))],
    );
    bld.con(force, "to", body, "frame");
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1e-3;
    p.study.dt = 1e-5;
    p.study.out_dt = 1e-3;
    let r = run(&p, 0);
    let m = rho * lx * ly * lz;
    let jx = [m * (ly * ly + lz * lz) / 12.0, m * (lx * lx + lz * lz) / 12.0, m * (lx * lx + ly * ly) / 12.0];
    let d = [-lx / 2.0, -ly / 2.0, -lz / 2.0]; // reference origin relative to the COM
    let torque = [d[1] * 0.0 - d[2] * 0.0, d[2] * fx - d[0] * 0.0, d[0] * 0.0 - d[1] * fx];
    let alpha = [torque[0] / jx[0], torque[1] / jx[1], torque[2] / jx[2]];
    let a_com = [fx / m, 0.0, 0.0];
    let cross =
        [alpha[1] * d[2] - alpha[2] * d[1], alpha[2] * d[0] - alpha[0] * d[2], alpha[0] * d[1] - alpha[1] * d[0]];
    let a_ref = [a_com[0] + cross[0], a_com[1] + cross[1], a_com[2] + cross[2]];
    let k = r.time.len() - 1;
    let ax = ["x", "y", "z"];
    let amag = (alpha[0] * alpha[0] + alpha[1] * alpha[1] + alpha[2] * alpha[2]).sqrt();
    let rmag = (a_ref[0] * a_ref[0] + a_ref[1] * a_ref[1] + a_ref[2] * a_ref[2]).sqrt();
    for i in 0..3 {
        let al = channel(&r, "Box", &format!("angular acceleration {}", ax[i]))[k];
        let ac = channel(&r, "Box", &format!("acceleration {}", ax[i]))[k];
        assert!((al - alpha[i]).abs() < 1e-3 * amag, "angular acceleration {}: {al} vs {}", ax[i], alpha[i]);
        assert!((ac - a_ref[i]).abs() < 1e-3 * rmag, "reference-point acceleration {}: {ac} vs {}", ax[i], a_ref[i]);
    }
}
