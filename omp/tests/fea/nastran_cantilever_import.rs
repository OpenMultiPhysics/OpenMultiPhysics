//! Nastran bulk data import (`fe::nastran`, `fe::deck`): a solid cantilever 1 × 0.05 × 0.05 m of 80 × 4 × 4 CHEXA
//! (small field with continuations), MAT1 (E = 2 GPa, ν = 0, ρ = 1000 kg/m³), clamped by SPC1 at x = 0, with FORCE
//! cards at the tip, imported as the volume mesh of an FE solid part with the deck's material.
//!
//! Expected: the deck's material and node sets (1 MAT1, 25 root grids, 1 N total tip load); the imported part gives
//! the tip deflection of the box meshed by the hexahedral mesher at the same element size (1 %: the same
//! 80 × 4 × 4 grid if the mesher produces a structured one), and both the Timoshenko value δ = P L³/(3 E I) + P L/(κ G A) within 6 % (the tolerance of
//! `solid_cantilever_tip_load` for Hexa 8 at this element size).

use crate::common::*;

fn deck(l: f64, h: f64, nx: usize, ny: usize) -> String {
    let id = |i: usize, j: usize, k: usize| 1 + i + (nx + 1) * (j + (ny + 1) * k);
    let mut s = String::from("$ solid cantilever\nBEGIN BULK\n");
    for k in 0..=ny {
        for j in 0..=ny {
            for i in 0..=nx {
                let (x, y, z) = (l * i as f64 / nx as f64, h * j as f64 / ny as f64, h * k as f64 / ny as f64);
                s.push_str(&format!("GRID,{},,{x:.9},{y:.9},{z:.9}\n", id(i, j, k)));
            }
        }
    }
    let mut eid = 1;
    for k in 0..ny {
        for j in 0..ny {
            for i in 0..nx {
                let g = [
                    id(i, j, k),
                    id(i + 1, j, k),
                    id(i + 1, j + 1, k),
                    id(i, j + 1, k),
                    id(i, j, k + 1),
                    id(i + 1, j, k + 1),
                    id(i + 1, j + 1, k + 1),
                    id(i, j + 1, k + 1),
                ];
                s.push_str(&format!(
                    "{:<8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}+E{:<6}\n",
                    "CHEXA", eid, 1, g[0], g[1], g[2], g[3], g[4], g[5], eid
                ));
                s.push_str(&format!("{:<8}{:>8}{:>8}\n", format!("+E{eid}"), g[6], g[7]));
                eid += 1;
            }
        }
    }
    s.push_str("PSOLID,1,7\nMAT1,7,2.+9,,0.,1000.\n");
    for k in 0..=ny {
        for j in 0..=ny {
            s.push_str(&format!("SPC1,1,123,{}\n", id(0, j, k)));
            s.push_str(&format!("FORCE,2,{},0,{},0.,0.,-1.\n", id(nx, j, k), 1.0 / ((ny + 1) * (ny + 1)) as f64));
        }
    }
    s.push_str("ENDDATA\n");
    s
}

#[test]
fn nastran_cantilever_import() {
    let (l, h, p) = (1.0f64, 0.05f64, 1.0f64);
    let (nx, ny) = (80usize, 4usize);
    let path = std::env::temp_dir().join(format!("omp_nastran_cantilever_{}.bdf", std::process::id()));
    std::fs::write(&path, deck(l, h, nx, ny)).unwrap();
    let path = path.to_string_lossy().to_string();

    // the deck as a part: mesh, material, SPC set and loads
    let dm = omp::fe::deck::read(&path).unwrap();
    assert_eq!(dm.mesh.shape, ElemShape::Hex8);
    assert_eq!(dm.mesh.elems.len(), nx * ny * ny);
    let mat = dm.material.clone().expect("MAT1");
    assert_eq!((mat.e, mat.nu, mat.rho), (2e9, 0.0, 1000.0));
    assert_eq!(dm.constraints.len(), 1);
    assert_eq!(dm.constraints[0].nodes.len(), (ny + 1) * (ny + 1));
    assert_abs_below(dm.total_force()[2] + p, 0.0, 1e-9, "|dm.total_force()[2] + p|");

    let size = l / nx as f64;
    let solve = |part: FePart| -> f64 {
        let mut bld = B::new("bar", "");
        let bar = bld.add(
            "fe_solid",
            "Bar",
            300.0,
            100.0,
            &[
                ("element", ch("Hexa 8 (corotational)")),
                ("size", n(size)),
                ("min_size", n(size)),
                ("E", n(mat.e)),
                ("nu", n(mat.nu)),
                ("rho", n(mat.rho)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(bar, part);
        bld.fix(bar, "root", 100.0, 100.0);
        let fz = bld.add("force", "TipLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -p))]);
        bld.con(fz, "to", bar, "tip");
        let mut pr = bld.p;
        static_study(&mut pr);
        let r = run(&pr, 0);
        -last(&r, "Bar", "tip mean displacement z")
    };
    let areas =
        || vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0])];
    let imported = solve(FePart {
        dim: PartDim::Solid,
        features: vec![union(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
        plane: Plane::default(),
        areas: areas(),
    });
    let native = solve(solid_box([0.0; 3], [l, h, h], areas()));
    let _ = std::fs::remove_file(&path);
    assert_rel_below(imported, native, 0.01, "imported vs meshed");
    let e = mat.e;
    let i_ = h.powi(4) / 12.0;
    let g = e / 2.0;
    let exact = p * l.powi(3) / (3.0 * e * i_) + p * l / (5.0 / 6.0 * g * h * h);
    assert_rel_below(imported, exact, 0.06, "imported vs Timoshenko");
}
