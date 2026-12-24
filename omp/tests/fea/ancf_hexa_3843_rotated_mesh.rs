//! ANCF 3843 brick elements (code 46) on a rotated brick mesh respond like the axis-aligned mesh. The element takes the
//! nodal slope vectors dr/dX, dr/dY, dr/dZ in its own reference axes; they used to be hard-coded to the global axes,
//! which is wrong for every brick that is not aligned with them.
//!
//! A 1 × 0.1 × 0.1 m bar (E = 2 GPa, ν = 0, 16 × 4 × 4 bricks) is clamped at one end and loaded at the other by a
//! 1 kN force perpendicular to its axis. The mesh is a Gmsh file written here, once axis-aligned and once rotated by
//! Rz(30°)·Rx(25°) together with the load and the selection planes of root and tip.
//! * Reference 1 (beam theory): the Timoshenko tip deflection P·L³/(3EI) + P·L/(κGA) with κ = 5/6 is 20.12 mm. A
//!   run of the aligned model gave 19.67 mm (2.3 % soft, the 4 bricks across the section are slightly stiffer in
//!   shear and softer in bending than the beam): the tolerance is 3 %, the same as for the aligned bar of
//!   `solid_cantilever_tip_load`.
//! * Reference 2 (frame indifference): the tip displacement vector of the rotated bar is R · (aligned displacement),
//!   component by component within 0.2 % of its length (the run agreed to 5 digits).
//! Before the fix the rotated bar was far from this (the slopes of its corner nodes did not follow the mesh).

use crate::common::*;

type M3 = [[f64; 3]; 3];

fn rotation(az: f64, ax: f64) -> M3 {
    let (a, b) = (az.to_radians(), ax.to_radians());
    let rz = [[a.cos(), -a.sin(), 0.0], [a.sin(), a.cos(), 0.0], [0.0, 0.0, 1.0]];
    let rx = [[1.0, 0.0, 0.0], [0.0, b.cos(), -b.sin()], [0.0, b.sin(), b.cos()]];
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = (0..3).map(|k| rz[i][k] * rx[k][j]).sum();
        }
    }
    m
}

fn apply(m: &M3, v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

/// Gmsh v2 file of the structured brick grid of the bar, rotated by `m`.
fn write_mesh(path: &str, m: &M3, (nx, ny): (usize, usize), (l, h): (f64, f64)) {
    let id = |i: usize, j: usize, k: usize| (i * (ny + 1) + j) * (ny + 1) + k + 1;
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{}\n", (nx + 1) * (ny + 1) * (ny + 1));
    for i in 0..=nx {
        for j in 0..=ny {
            for k in 0..=ny {
                let x = apply(m, [l * i as f64 / nx as f64, h * j as f64 / ny as f64, h * k as f64 / ny as f64]);
                s += &format!("{} {:.17e} {:.17e} {:.17e}\n", id(i, j, k), x[0], x[1], x[2]);
            }
        }
    }
    s += &format!("$EndNodes\n$Elements\n{}\n", nx * ny * ny);
    let mut e = 0;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..ny {
                e += 1;
                let c = [
                    id(i, j, k),
                    id(i + 1, j, k),
                    id(i + 1, j + 1, k),
                    id(i, j + 1, k),
                    id(i, j, k + 1),
                    id(i + 1, j, k + 1),
                    id(i + 1, j + 1, k + 1),
                    id(i, j + 1, k + 1),
                ];
                s += &format!("{e} 5 2 0 1 {}\n", c.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
            }
        }
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write the mesh");
}

/// Tip mean displacement of the bar built with the rotation `m`.
fn tip_displacement(m: &M3, tag: &str) -> [f64; 3] {
    let (l, h, e, pl) = (1.0, 0.1, 2e9, 1000.0);
    let path = std::env::temp_dir()
        .join(format!("omp_bar3843_{}_{tag}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_mesh(&path, m, (16, 4), (l, h));
    let ex = apply(m, [1.0, 0.0, 0.0]);
    let tip = [ex[0] * l, ex[1] * l, ex[2] * l];
    let load = apply(m, [0.0, 0.0, -pl]);
    let mut bld = B::new("rotated bar", "");
    let bar = bld.add(
        "fe_solid",
        "Bar",
        300.0,
        100.0,
        &[("element", ch("Hexa ANCF 3843")), ("E", n(e)), ("nu", n(0.0)), ("rho", n(1000.0)), ("gravity", b(false))],
    );
    let area = |name: &str, p: [f64; 3]| fe::Area {
        name: name.into(),
        sel: vec![fe::Selector::Plane { point: p, normal: ex, tol: 1e-6 }],
        surface_only: true,
    };
    bld.set_fe(
        bar,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: fe::Plane::default(),
            areas: vec![area("root", [0.0; 3]), area("tip", tip)],
        },
    );
    bld.fix(bar, "root", 100.0, 100.0);
    let fz = bld.add("force", "TipLoad", 500.0, 100.0, &[("dir", v3(load[0], load[1], load[2]))]);
    bld.con(fz, "to", bar, "tip");
    let mut p = bld.p;
    static_study(&mut p);
    let r = run(&p, 0);
    let _ = std::fs::remove_file(&path);
    [
        last(&r, "Bar", "tip mean displacement x"),
        last(&r, "Bar", "tip mean displacement y"),
        last(&r, "Bar", "tip mean displacement z"),
    ]
}

#[test]
fn ancf_hexa_3843_rotated_mesh() {
    let (l, h, e, nu, pl) = (1.0f64, 0.1f64, 2e9f64, 0.0f64, 1000.0f64);
    let i_ = h.powi(4) / 12.0;
    let g = e / (2.0 * (1.0 + nu));
    let exact = pl * l.powi(3) / (3.0 * e * i_) + pl * l / (5.0 / 6.0 * g * h * h);

    let identity = rotation(0.0, 0.0);
    let aligned = tip_displacement(&identity, "aligned");
    let w = -aligned[2];
    assert_rel_below(w, exact, 0.03, "aligned bar: tip deflection vs Timoshenko");

    let q = rotation(30.0, 25.0);
    let rotated = tip_displacement(&q, "rotated");
    let expect = apply(&q, aligned);
    let size = aligned.iter().map(|v| v * v).sum::<f64>().sqrt();
    for k in 0..3 {
        assert_abs_below(
            rotated[k],
            expect[k],
            2e-3 * size,
            &format!("rotated bar: tip displacement {rotated:?} vs R·(aligned) {expect:?}, component {k}"),
        );
    }
}
