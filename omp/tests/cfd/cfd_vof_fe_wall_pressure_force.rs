//! VOF wall pressure to FE nodal loads: the total force of the mapped loads equals the pressure integral `−∫ p n dA`.
//!
//! * Hydrostatic vertical wall, `ρ = 1000`, `g = 9.81`, water depth `h = 2 m` on a `1 m × 3 m` wall (the wall is dry
//!   above the free surface: VOF fill fraction 0, pressure 0 there). Force on the wall `F = ρ g h² w / 2 = 19620 N`,
//!   directed away from the fluid. The pressure is linear in the wet part, so the moving-least-squares fit reproduces
//!   it exactly and the 2×2 Gauss rule integrates it exactly (the free surface lies on a facet edge); tolerance 1e-4.
//! * `conserve`: with sample areas the scaled loads reproduce the sample integral `Σ p_s A_s` (here 10 % larger
//!   because the samples are given an area 10 % too big).
//! * Closed cube in uniform pressure: the net force vanishes (`∮ n dA = 0`).
//! * Submerged cube in hydrostatic pressure: the net force is the buoyancy `ρ g V = 9810 N` upwards (Archimedes), the
//!   horizontal components vanish.

use crate::common::assert_abs_below;
use omp::cfd::vof_fe::*;

const RHO: f64 = 1000.0;
const G: f64 = 9.81;

fn wall_samples(h: f64, area_factor: f64) -> WallSamples {
    let d = 0.02;
    let (mut pos, mut p, mut fill, mut area) = (vec![], vec![], vec![], vec![]);
    for iy in 0..56 {
        for iz in 0..156 {
            let y = -0.05 + d * iy as f64;
            let z = -0.05 + d * iz as f64;
            let wet = z < h;
            pos.push([0.01, y, z]);
            p.push(if wet { RHO * G * (h - z) } else { 0.0 });
            fill.push(if wet { 1.0 } else { 0.0 });
            area.push(d * d * area_factor);
        }
    }
    WallSamples { pos, p, fill: Some(fill), area: Some(area) }
}

#[test]
fn vof_fe_hydrostatic_wall_force() {
    let h = 2.0;
    // fluid at x > 0: the right-hand normal u × v = ŷ × ẑ = +x̂ points into the fluid
    let wall = FeSurface::rectangle([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0], 4, 30);
    assert_abs_below(wall.area(), 3.0, 1e-12, "wall area");
    let samples = wall_samples(h, 1.0);
    let loads = map_pressure_to_nodes(&wall, &samples, &MapOptions::default()).unwrap();
    let expect = RHO * G * h * h * 1.0 / 2.0;
    assert!((loads.total[0] + expect).abs() < 1e-4 * expect, "Fx = {} vs {}", loads.total[0], -expect);
    assert!(
        loads.total[1].abs() < 1e-4 * expect && loads.total[2].abs() < 1e-4 * expect,
        "off-axis force {:?}",
        loads.total
    );
    assert!((loads.pressure_force - expect).abs() < 1e-4 * expect, "pressure force {}", loads.pressure_force);
    // the nodal forces add up to the total and nodes above the free surface carry nothing
    let sum: f64 = loads.force.iter().map(|f| f[0]).sum();
    assert_abs_below(sum, loads.total[0], 1e-9 * expect, "sum of nodal forces vs total force x");
    for (n, f) in wall.nodes.iter().zip(&loads.force) {
        if n[2] > h + 0.15 {
            assert_abs_below(f[0], 0.0, 1e-6 * expect, &format!("force on the dry node at z = {} [N]", n[2]));
        }
    }
    assert!((loads.p_max - RHO * G * h).abs() < 0.02 * RHO * G * h, "peak pressure {}", loads.p_max);
    assert_abs_below(loads.scale, 1.0, 1e-15, "load scale factor");
}

#[test]
fn vof_fe_conservative_scaling() {
    let h = 2.0;
    let wall = FeSurface::rectangle([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0], 4, 30);
    let plain = map_pressure_to_nodes(&wall, &wall_samples(h, 1.0), &MapOptions::default()).unwrap();
    let samples = wall_samples(h, 1.1);
    let src: f64 = samples.p.iter().zip(samples.area.as_ref().unwrap()).map(|(p, a)| p * a).sum();
    let cons = map_pressure_to_nodes(&wall, &samples, &MapOptions { k: 12, conserve: true }).unwrap();
    assert!(
        (cons.pressure_force - src).abs() < 1e-9 * src,
        "scaled pressure force {} vs source {src}",
        cons.pressure_force
    );
    assert_abs_below(cons.total[0] / plain.total[0], cons.scale, 1e-9, "total scales with the factor");
    // the scale is the source integral over the mapped one. The sample patch is larger than the wall (1.12 m x 2.06 m of wet
    // samples against 1 m x 2 m: +12 % width, +3 % depth in the triangular profile) and each sample area is 10 % too big:
    // 1.1 * 1.12 * 2.06^2 / 2^2 = 1.307
    assert_abs_below(cons.scale, src / plain.pressure_force, 1e-9, "scale factor vs source over plain pressure force");
    assert_abs_below(cons.scale, 1.307, 0.005, "scale factor");
    // without areas the conservative option is refused
    let mut bad = wall_samples(h, 1.0);
    bad.area = None;
    assert!(map_pressure_to_nodes(&wall, &bad, &MapOptions { k: 12, conserve: true }).is_err());
}

fn cube_surface() -> FeSurface {
    // outward normals (the fluid is outside the structure)
    let faces: [([f64; 3], [f64; 3], [f64; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
    ];
    let mut s = FeSurface::default();
    for (o, u, v) in faces {
        let f = FeSurface::rectangle(o, u, v, 4, 4);
        let base = s.nodes.len();
        s.nodes.extend(f.nodes);
        s.facets.extend(f.facets.into_iter().map(|q| q.into_iter().map(|i| i + base).collect::<Vec<_>>()));
    }
    s
}

fn cube_samples(p_of: impl Fn([f64; 3]) -> f64) -> WallSamples {
    let mut pos = vec![];
    let mut p = vec![];
    for i in 0..15 {
        for j in 0..15 {
            for k in 0..15 {
                let x = [-0.2 + 0.1 * i as f64, -0.2 + 0.1 * j as f64, -0.2 + 0.1 * k as f64];
                pos.push(x);
                p.push(p_of(x));
            }
        }
    }
    WallSamples { pos, p, fill: None, area: None }
}

#[test]
fn vof_fe_closed_cube_uniform_pressure_has_no_net_force() {
    let cube = cube_surface();
    assert_abs_below(cube.area(), 6.0, 1e-12, "cube area");
    let loads = map_pressure_to_nodes(&cube, &cube_samples(|_| 1000.0), &MapOptions::default()).unwrap();
    for c in 0..3 {
        assert_abs_below(loads.total[c], 0.0, 1e-6, &format!("net force component {c}"));
    }
    assert_abs_below(loads.pressure_force, 6000.0, 1e-6, "∫p dA");
}

#[test]
fn vof_fe_submerged_cube_buoyancy() {
    let cube = cube_surface();
    // free surface at z = 3 above the unit cube
    let loads =
        map_pressure_to_nodes(&cube, &cube_samples(|x| RHO * G * (3.0 - x[2])), &MapOptions::default()).unwrap();
    let buoyancy = RHO * G * 1.0;
    assert!((loads.total[2] - buoyancy).abs() < 1e-4 * buoyancy, "Fz = {} vs {buoyancy}", loads.total[2]);
    assert!(
        loads.total[0].abs() < 1e-4 * buoyancy && loads.total[1].abs() < 1e-4 * buoyancy,
        "horizontal {:?}",
        loads.total
    );
}
