//! Steady conduction with uniform internal heating q (W/m³) in the multiphysics thermal part (Hexa 8), against two
//! closed forms (Incropera et al., Fundamentals of Heat and Mass Transfer, section 3.5; Carslaw and Jaeger, section 1.8):
//!
//! 1. A bar of length L = 0.1 m (k = 50 W/(m·K), q = 1e6 W/m³) with both ends held at T0 = 300 K and the sides
//!    insulated: T(x) = T0 + q·x·(L − x)/(2k), 325 K at the middle and 318.75 K at x = L/4. A one-dimensional problem is
//!    reproduced exactly by linear elements, so this checks the source and the boundary temperatures to 1e-3 of the rise.
//! 2. A hollow cylinder ri = 50 mm, ro = 100 mm (both surfaces at T0, ends and symmetry planes insulated, same k and q):
//!    T(r) = T0 + q·(ro² − r²)/(4k) + C·ln(ro/r), C = −q·(ro² − ri²)/(4k·ln(ro/ri)); at r = 75 mm the rise is 6.3111 K.
//!    The profile is curved in two dimensions and linear elements make a discretization error. A quarter of the ring
//!    (20 mm long, one cell along z) is meshed here as a structured polar grid with nr = 2, 4, 8 cells through the wall
//!    and 3, 6, 12 around the quarter (every node on the true circles), so that the meshes are exact halvings.
//!
//! Expected order: 2 (linear elements, nodal temperature, chords for the circles). Measured error of the 75 mm node
//! divided by the rise: −7.61 / −1.95 / −0.493 % (orders 1.96 and 1.99). The test requires 1.8, the finest mesh within
//! 1 % of the rise, and the Richardson extrapolation with p = 2 of the two finest meshes, T8 + (T8 − T4)/3, within 0.1 %
//! of the rise (the runs gave −0.007 %): a wrong source scaling or a wrong boundary would not converge to the closed form.
//! The run is transient to steady state (the diffusion time (ro − ri)²/(π² α) is 0.5 s, run 60 s with dt = 5 s of Euler
//! implicit, which reaches the discrete steady solution).

use crate::common::*;
use std::f64::consts::FRAC_PI_2;

const K: f64 = 50.0;
const Q: f64 = 1e6;
const T0: f64 = 300.0;

fn transient_to_steady(p: &mut Project) {
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 60.0;
    p.study.dt = 5.0;
    p.study.out_dt = 60.0;
    p.study.integrator = Integrator::EulerImplicit;
    p.study.gravity = [0.0; 3];
}

/// Temperatures at x = L/2 and L/4 of the heated bar.
fn bar(h: f64) -> (f64, f64) {
    let l = 0.1;
    let mut bld = B::new("heated bar", "");
    let bar = bld.add(
        "fe_solid",
        "Bar",
        300.0,
        100.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(h)),
            ("min_size", n(h)),
            ("k", n(K)),
            ("rho", n(1000.0)),
            ("cp", n(100.0)),
            ("T0", n(T0)),
        ],
    );
    let areas = vec![
        plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
        plane_area("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
        all_area("all"),
        near_area("mid", [0.5 * l, 0.0, 0.0]),
        near_area("quarter", [0.25 * l, 0.0, 0.0]),
    ];
    bld.set_fe(bar, solid_box([0.0; 3], [l, 0.02, 0.02], areas));
    for (name, area, y) in [("Root 0", "x0", 100.0f32), ("Root 1", "x1", 180.0)] {
        let tb = bld.add("temperature_bc", name, 100.0, y, &[("T", f(FnSpec::Const { v: T0 }))]);
        bld.con(tb, "surface", bar, area);
    }
    let src = bld.add("heat_source", "Source", 500.0, 100.0, &[("q", f(FnSpec::Const { v: Q }))]);
    bld.con(src, "region", bar, "all");
    let mut p = bld.p;
    transient_to_steady(&mut p);
    let r = run(&p, 0);
    (last(&r, "Bar", "mid temperature mean"), last(&r, "Bar", "quarter temperature mean"))
}

const RI: f64 = 0.05;
const RO: f64 = 0.1;
const LZ: f64 = 0.02;

/// Gmsh v2 file of the quarter ring with Hex8 cells: `nr` through the wall, `nt` around the quarter, one along z.
fn write_ring_mesh(path: &str, nr: usize, nt: usize) {
    let id = |a: usize, bb: usize, c: usize| (a * (nt + 1) + bb) * 2 + c + 1;
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{}\n", (nr + 1) * (nt + 1) * 2);
    for a in 0..=nr {
        for bb in 0..=nt {
            for c in 0..2 {
                let r = RI + (RO - RI) * a as f64 / nr as f64;
                let th = FRAC_PI_2 * bb as f64 / nt as f64;
                s += &format!("{} {:.17e} {:.17e} {:.17e}\n", id(a, bb, c), r * th.cos(), r * th.sin(), LZ * c as f64);
            }
        }
    }
    s += &format!("$EndNodes\n$Elements\n{}\n", nr * nt);
    let mut e = 0;
    for a in 0..nr {
        for bb in 0..nt {
            e += 1;
            let c = [
                id(a, bb, 0),
                id(a + 1, bb, 0),
                id(a + 1, bb + 1, 0),
                id(a, bb + 1, 0),
                id(a, bb, 1),
                id(a + 1, bb, 1),
                id(a + 1, bb + 1, 1),
                id(a, bb + 1, 1),
            ];
            s += &format!("{e} 5 2 0 1 {}\n", c.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
        }
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write the mesh");
}

/// Temperature of the node at r = 75 mm on the plane y = 0.
fn ring(nr: usize, nt: usize) -> f64 {
    let path = std::env::temp_dir()
        .join(format!("omp_heated_ring_{}_{nr}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_ring_mesh(&path, nr, nt);
    // inner surface: nodes within a sphere around the mid-length point that reaches the bore corners but not the first
    // node layer inside the wall; outer surface: a brush along the cylinder ro (nodes within 1 mm of its points)
    let inner = fe::Area {
        name: "inner".into(),
        sel: vec![fe::Selector::Sphere { center: [0.0, 0.0, 0.5 * LZ], r: RI.hypot(0.5 * LZ) + 1e-4 }],
        surface_only: true,
    };
    let pts: Vec<[f64; 3]> = (0..=360)
        .flat_map(|k| {
            [0.0, 0.5 * LZ, LZ].into_iter().map(move |z| {
                let t = (0.25 * k as f64).to_radians();
                [RO * t.cos(), RO * t.sin(), z]
            })
        })
        .collect();
    let outer =
        fe::Area { name: "outer".into(), sel: vec![fe::Selector::Paint { pts, radius: 0.001 }], surface_only: true };
    let mut bld = B::new("heated ring", "");
    let ringp = bld.add(
        "fe_solid",
        "Ring",
        300.0,
        100.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("k", n(K)),
            ("rho", n(1000.0)),
            ("cp", n(100.0)),
            ("T0", n(T0)),
        ],
    );
    bld.set_fe(
        ringp,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: fe::Plane::default(),
            areas: vec![inner, outer, all_area("all"), near_area("mid", [0.5 * (RI + RO), 0.0, 0.5 * LZ])],
        },
    );
    for (name, area, y) in [("Wall in", "inner", 100.0f32), ("Wall out", "outer", 180.0)] {
        let tb = bld.add("temperature_bc", name, 100.0, y, &[("T", f(FnSpec::Const { v: T0 }))]);
        bld.con(tb, "surface", ringp, area);
    }
    let src = bld.add("heat_source", "Source", 500.0, 100.0, &[("q", f(FnSpec::Const { v: Q }))]);
    bld.con(src, "region", ringp, "all");
    let mut p = bld.p;
    transient_to_steady(&mut p);
    let r = run(&p, 0);
    let _ = std::fs::remove_file(&path);
    last(&r, "Ring", "mid temperature mean")
}

#[test]
fn thermal_fe_internal_heating_parabola() {
    // 1. bar
    let l = 0.1;
    let (mid, quarter) = bar(0.0125);
    let (rise_mid, rise_quarter) = (Q * l * l / (8.0 * K), 3.0 * Q * l * l / (32.0 * K));
    assert!(((mid - T0) - rise_mid).abs() < 1e-3 * rise_mid, "bar middle: {mid} K vs {} K", T0 + rise_mid);
    assert!(
        ((quarter - T0) - rise_quarter).abs() < 1e-3 * rise_mid,
        "bar quarter point: {quarter} K vs {} K",
        T0 + rise_quarter
    );

    // 2. hollow cylinder
    let c = -Q / (4.0 * K) * (RO * RO - RI * RI) / (RO / RI).ln();
    let r = 0.5 * (RI + RO);
    let rise = Q / (4.0 * K) * (RO * RO - r * r) + c * (RO / r).ln();
    let t: Vec<f64> = [(2, 3), (4, 6), (8, 12)].iter().map(|&(nr, nt)| ring(nr, nt)).collect();
    let err: Vec<f64> = t.iter().map(|v| (v - T0 - rise) / rise).collect();
    let (p01, p12) = ((err[0] / err[1]).abs().log2(), (err[1] / err[2]).abs().log2());
    let limit = t[2] + (t[2] - t[1]) / 3.0;
    println!(
        "ring: (T − exact) / rise = {:+.5} / {:+.5} / {:+.5} at nr = 2 / 4 / 8, observed order {p01:.2} and {p12:.2}, extrapolated {:+.6}",
        err[0],
        err[1],
        err[2],
        (limit - T0 - rise) / rise
    );
    assert!(err[1].abs() < err[0].abs() && err[2].abs() < err[1].abs(), "error not decreasing ({err:?})");
    assert!(p01 >= 1.8 && p12 >= 1.8, "observed order {p01:.2} / {p12:.2} below 1.8 (errors {err:?})");
    assert!(err[2].abs() < 0.01, "error {:+.5} of the rise at the finest mesh", err[2]);
    assert!(((limit - T0 - rise) / rise).abs() < 1e-3, "extrapolated {limit} K vs {} K", T0 + rise);
}
