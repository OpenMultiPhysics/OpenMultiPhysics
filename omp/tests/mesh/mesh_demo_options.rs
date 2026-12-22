//! Example models meshing with extended `MeshSpec` options (verifies the `ext` hook in
//! `geom::mesh::mesh_asset_with_spec_cancel` and the registry lines of the examples).
//!
//! * th_fe_inflated_wall: Hex8 lattice 2 x 2 x 4 (12.5 mm) with 10 inflation layers on the wall
//!   z = 0: the column x = y = 0 has nodes at z = 0, h1, h1 (1 + g), ... (h1 = 0.1 mm, g = 1.3), the
//!   cell count grows by 4 wall facets x 10 layers, the block volume 0.025 x 0.025 x 0.05 is kept.
//! * fe_l_bracket_electrostatics_amr: the singular-corner sizing refines the tetrahedra towards
//!   the re-entrant edge (size 3 mm at the edge, 20 mm far away), conformingly, with the volume of
//!   the L-block ((0.2 x 0.2 - 0.1 x 0.1) x 0.02 = 6.0e-4 m^3) unchanged.

use crate::common::*;
use omp::fe::amr::{hanging_nodes, longest_edges};
use omp::geom::eval::empty_env;
use omp::geom::mesh::{invalidate_mesh_cache, mesh_asset};

fn asset_of(p: &Project, name: &str) -> GeometryAsset {
    p.geometries.iter().find(|g| g.name == name).unwrap_or_else(|| panic!("geometry {name}")).clone()
}

#[test]
fn inflated_wall_example_meshes_with_layers() {
    let p = demo_id("th_fe_inflated_wall");
    let asset = asset_of(&p, "Water slab");
    let env = empty_env();
    let m = mesh_asset(&asset, &env).unwrap();
    assert_eq!(m.shape, ElemShape::Hex8);
    assert_eq!(m.elems.len(), 16 + 4 * 10, "base 2 x 2 x 4 hexahedra plus 4 wall facets x 10 layers: {}", m.stats());
    let vol: f64 = omp::fe::quality::mesh_elem_qualities(&m).unwrap().1.iter().map(|q| q.measure).sum();
    assert!((vol - 0.025 * 0.025 * 0.05).abs() < 1e-12, "volume {vol}");
    let mut zs: Vec<f64> = m.nodes.iter().filter(|x| x[0].abs() < 1e-12 && x[1].abs() < 1e-12).map(|x| x[2]).collect();
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut cum = 0.0;
    assert!(zs[0].abs() < 1e-14);
    for l in 0..10 {
        cum += 1.0e-4 * 1.3f64.powi(l);
        assert!((zs[l as usize + 1] - cum).abs() < 1e-9, "level {}: {} vs {cum}", l + 1, zs[l as usize + 1]);
    }
    assert!(m.stats().contains("quality (hexahedron)"), "{}", m.stats());
    assert!(m.warnings.iter().any(|w| w.starts_with("inflation:")), "{:?}", m.warnings);
    // the wall interface still selects the z = 0 face
    assert!(m.nodes.iter().filter(|x| x[2].abs() < 1e-9).count() == 9);
}

#[test]
fn l_bracket_example_refines_towards_the_corner() {
    let p = demo_id("fe_l_bracket_electrostatics_amr");
    let asset = asset_of(&p, "L dielectric");
    let env = empty_env();
    let fine = mesh_asset(&asset, &env).unwrap();
    let mut plain = asset.clone();
    plain.mesh_spec.as_mut().unwrap().ext = Default::default();
    invalidate_mesh_cache(&plain, plain.mesh_spec.as_ref().unwrap(), &env, None);
    let base = mesh_asset(&plain, &env).unwrap();
    assert!(fine.elems.len() > 2 * base.elems.len(), "{} -> {} elements", base.elems.len(), fine.elems.len());
    assert_eq!(hanging_nodes(&fine), 0, "refined mesh must be conforming");
    let vol = |m: &fe::Mesh| {
        m.elems
            .iter()
            .map(|e| {
                tet_volume(
                    m.nodes[e[0] as usize],
                    m.nodes[e[1] as usize],
                    m.nodes[e[2] as usize],
                    m.nodes[e[3] as usize],
                )
            })
            .sum::<f64>()
    };
    assert!((vol(&fine) - 6.0e-4).abs() < 1e-9, "volume {}", vol(&fine));
    assert!((vol(&base) - 6.0e-4).abs() < 1e-9, "volume {}", vol(&base));
    // size at the re-entrant edge (x = y = 0) versus far from it
    let l = longest_edges(&fine);
    let near = fine
        .elems
        .iter()
        .zip(&l)
        .filter(|(e, _)| {
            let c =
                (0..3).map(|d| e.iter().map(|k| fine.nodes[*k as usize][d]).sum::<f64>() / 4.0).collect::<Vec<f64>>();
            c[0].hypot(c[1]) < 0.01
        })
        .map(|(_, l)| *l)
        .fold(f64::INFINITY, f64::min);
    let far = fine
        .elems
        .iter()
        .zip(&l)
        .filter(|(e, _)| {
            let c =
                (0..3).map(|d| e.iter().map(|k| fine.nodes[*k as usize][d]).sum::<f64>() / 4.0).collect::<Vec<f64>>();
            c[0].hypot(c[1]) > 0.1
        })
        .map(|(_, l)| *l)
        .fold(0.0, f64::max);
    assert!(near < 0.006, "longest edge near the corner {near}");
    assert!(far > 0.01, "elements far from the corner stay coarse: {far}");
    assert!(omp::fe::quality::mesh_report(&fine).n_inverted == 0);
}

#[test]
fn extended_mesh_option_examples_run_end_to_end() {
    for id in ["th_fe_inflated_wall", "fe_l_bracket_electrostatics_amr"] {
        let p = demo_id(id);
        let errs = validation_errors(&p);
        assert!(errs.is_empty(), "{id}: validation errors {errs:?}");
        let r = run(&p, 0);
        assert!(r.error.is_none(), "{id}: solver error {:?}", r.error);
        assert!(
            !r.metrics.is_empty() || !r.channels.is_empty() || !r.frames.is_empty(),
            "{id}: empty simulation result"
        );
        for (c, k, v, _) in &r.metrics {
            assert!(v.is_finite(), "{id}: non-finite metric {c}:{k}");
        }
    }
}
