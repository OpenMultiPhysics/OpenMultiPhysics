//! Interpolated bounce-back on a lattice split into sub-domains: forces, torques, flow probes and link counts of
//! static, rotating and translating bodies that straddle the split planes equal the single-domain run.
//!
//! Each curved-wall link belongs to the sub-domain that owns its fluid cell. The interpolation reads the fluid cell,
//! the cell one link further into the fluid and the solid cell, all within one cell of an owned cell, so a halo of one
//! cell carries the data once the populations are exchanged; the links are applied after the exchange. The force on
//! a body is summed over the links of every sub-domain that holds one of its wall cells in its interior or first halo
//! layer, each counting only the links of its own fluid cells.
//!
//! Reference: the single-domain run. The decomposition changes nothing in the arithmetic of a cell, so the flow field
//! is bit-identical; the body forces are sums over the sub-domains and differ only by the summation order.
//!
//! Cases (D2Q9 unless stated, BGK, FP32, intra-device sub-domains on device 0; splits 2x1, 1x2 and 2x2):
//! * static cylinder, radius 5 (360 corners) at (48.3, 24.2) in a 96 x 48 channel (parabolic inlet 0.05, outlet,
//!   walls), 4 x 500 steps;
//! * rotating cylinder, radius 9 (256 corners) at (32.13, 32.29), Omega = 0.003, in a closed 64 x 64 box,
//!   4 x 200 steps, re-voxelized every step;
//! * translating cylinder, radius 6 (256 corners), from x = 38.2 at 0.02 per step across the plane x = 48 in a
//!   96 x 48 channel periodic in x, 4 x 100 steps with a new pose per block;
//! * D3Q19: sphere of radius 5 (24 x 48 latitude-longitude triangles) at (24.2, 16.3, 15.9) turning at 0.004 about x
//!   in a periodic 48 x 32 x 32 box with a volume force 1e-6 along x, 3 x 150 steps, split 2x1x1; the same with
//!   FP16S storage, splits 2x1x1 and 1x2x1.
//!
//! Measured: the largest force difference is 3.6e-7 of the largest force component (static: 1.6e-7, rotating:
//! 3.6e-7, translating: 7.3e-8, sphere: 3.8e-7, sphere with FP16S storage: 2.0e-8), the torque difference at most
//! 7.1e-8 of max(|T|, |F| R); the probes are bit-identical except in the translating case (4e-9) and the FP32
//! sphere (9e-11). The link counts of `IBB STATS` are equal.
//! The mass correction of the curved-wall links (`IBB MASS`, on by default) runs in the closed and periodic boxes
//! (rotating, translating, sphere) and not in the channel with an inlet and an outlet (static). Its total is summed
//! in fixed point, so every split takes out the total of the single-domain run.
//!
//! Tolerances: 2e-6 relative for forces and torques (about five times the largest measured difference; FP32 summation
//! order over a few hundred to a few thousand links), 1e-7 absolute for the probes. FP16S storage takes the same
//! tolerances: the halo exchange copies the stored 16-bit values, so the sub-domains decode the same numbers and
//! only the summation order of the forces differs.
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 50 s in release mode.

mod common;

use common::*;
use std::f64::consts::PI;

struct Run {
    forces: Vec<[f64; 6]>,
    probes: Vec<[f64; 4]>,
    stats: ((u64, u64), Vec<(u32, u64, u64)>),
}

fn split_keys(split: Option<[usize; 3]>) -> String {
    match split {
        None => String::new(),
        Some(s) => {
            let n = s[0] * s[1] * s[2];
            format!("devices={} split={},{},{}", vec!["0"; n].join(","), s[0], s[1], s[2])
        }
    }
}

fn finish(mut cli: Lbm, blocks: Vec<Vec<String>>) -> Run {
    let stats = ibb_stats(&cli.send("IBB STATS"));
    cli.quit();
    Run {
        forces: blocks.iter().map(|r| force(r, 0)).collect(),
        probes: blocks.iter().map(|r| probe(r, 0)).collect(),
        stats,
    }
}

fn static_cylinder(split: Option<[usize; 3]>) -> Run {
    let mut cli = Lbm::spawn();
    cli.send(&format!(
        "INIT 96 48 1 0.0333333 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb=1 {}",
        split_keys(split)
    ));
    cli.send("BOUNDARY x0 parabolic 0.05 0 0 1 1");
    cli.send("BOUNDARY x1 outlet 0 0 0 1 1");
    cli.send("BOUNDARY y0 wall 0 0 0 1 1");
    cli.send("BOUNDARY y1 wall 0 0 0 1 1");
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 360", &circle_poly(5.0, 360));
    cli.send("POSE 0 48.3 24.2 0.5 1 0 0 0 0 0 0 0 0 0");
    cli.send_payload("PROBES 1", &[70.0, 24.0, 0.5]);
    cli.send("START");
    let blocks = (0..4).map(|_| cli.send("STEP 500 1 0")).collect();
    finish(cli, blocks)
}

fn rotating_cylinder(split: Option<[usize; 3]>) -> Run {
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT 64 64 1 0.1 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb=1 {}", split_keys(split)));
    for f in ["x0", "x1", "y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} wall 0 0 0 1 1"));
    }
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 256", &circle_poly(9.0, 256));
    cli.send("POSE 0 32.13 32.29 0.5 1 0 0 0 0 0 0 0 0 0.003");
    cli.send_payload("PROBES 1", &[50.0, 32.0, 0.5]);
    cli.send("START");
    let blocks = (0..4).map(|_| cli.send("STEP 200 1 0")).collect();
    finish(cli, blocks)
}

fn translating_cylinder(split: Option<[usize; 3]>) -> Run {
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT 96 48 1 0.05 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb=1 {}", split_keys(split)));
    cli.send("BOUNDARY x0 periodic 0 0 0 1 1");
    cli.send("BOUNDARY x1 periodic 0 0 0 1 1");
    cli.send("BOUNDARY y0 wall 0 0 0 1 1");
    cli.send("BOUNDARY y1 wall 0 0 0 1 1");
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 256", &circle_poly(6.0, 256));
    cli.send("POSE 0 38.2 24.1 0.5 1 0 0 0 0.02 0 0 0 0 0");
    cli.send_payload("PROBES 1", &[70.0, 24.0, 0.5]);
    cli.send("START");
    let mut blocks = Vec::new();
    for k in 0..4 {
        cli.send(&format!("POSE 0 {} 24.1 0.5 1 0 0 0 0.02 0 0 0 0 0", 38.2 + 0.02 * 100.0 * (k + 1) as f64));
        blocks.push(cli.send("STEP 100 1 0"));
    }
    finish(cli, blocks)
}

/// Latitude-longitude triangulation of a sphere of radius `r` about the origin (`MESH` payload).
fn sphere_mesh(r: f64, nt: usize, np: usize) -> Vec<f32> {
    let p = |t: f64, f: f64| [r * t.sin() * f.cos(), r * t.sin() * f.sin(), r * t.cos()];
    let mut tris = Vec::new();
    for i in 0..nt {
        let (t0, t1) = (PI * i as f64 / nt as f64, PI * (i + 1) as f64 / nt as f64);
        for j in 0..np {
            let (f0, f1) = (2.0 * PI * j as f64 / np as f64, 2.0 * PI * (j + 1) as f64 / np as f64);
            let (a, b, c, d) = (p(t0, f0), p(t1, f0), p(t1, f1), p(t0, f1));
            if i > 0 {
                tris.extend(a.iter().chain(&b).chain(&d).map(|&v| v as f32));
            }
            if i < nt - 1 {
                tris.extend(b.iter().chain(&c).chain(&d).map(|&v| v as f32));
            }
        }
    }
    tris
}

fn rotating_sphere(split: Option<[usize; 3]>, fp: &str) -> Run {
    let mut cli = Lbm::spawn();
    cli.send(&format!(
        "INIT 48 32 32 0.05 1e-6 0 0 0 0 -1 lattice=D3Q19 fp={fp} thermal=0 ibb=1 {}",
        split_keys(split)
    ));
    for f in ["x0", "x1", "y0", "y1", "z0", "z1"] {
        cli.send(&format!("BOUNDARY {f} periodic 0 0 0 1 1"));
    }
    let mesh = sphere_mesh(5.0, 24, 48);
    cli.send_header_payload("OBJECT 0 mesh 0", &format!("MESH {}", mesh.len() / 9), &mesh);
    cli.send("POSE 0 24.2 16.3 15.9 1 0 0 0 0 0 0 0.004 0 0");
    cli.send_payload("PROBES 1", &[40.0, 16.0, 16.0]);
    cli.send("START");
    let blocks = (0..3).map(|_| cli.send("STEP 150 1 0")).collect();
    finish(cli, blocks)
}

fn compare(label: &str, radius: f64, reference: &Run, split: &Run) {
    let fmax = reference.forces.iter().flat_map(|f| f[..3].iter()).fold(0.0_f64, |m, v| m.max(v.abs()));
    let tmax = reference.forces.iter().flat_map(|f| f[3..].iter()).fold(0.0_f64, |m, v| m.max(v.abs()));
    let tscale = tmax.max(fmax * radius);
    for (blk, (a, b)) in reference.forces.iter().zip(&split.forces).enumerate() {
        for k in 0..3 {
            assert!(
                (a[k] - b[k]).abs() <= 2e-6 * fmax,
                "{label}, block {blk}: force component {k} {:.9e} split vs {:.9e} single domain",
                b[k],
                a[k]
            );
            assert!(
                (a[3 + k] - b[3 + k]).abs() <= 2e-6 * tscale,
                "{label}, block {blk}: torque component {k} {:.9e} split vs {:.9e} single domain",
                b[3 + k],
                a[3 + k]
            );
        }
    }
    for (blk, (a, b)) in reference.probes.iter().zip(&split.probes).enumerate() {
        for k in 0..4 {
            assert!(
                (a[k] - b[k]).abs() <= 1e-7,
                "{label}, block {blk}: probe channel {k} {:.9e} split vs {:.9e} single domain",
                b[k],
                a[k]
            );
        }
    }
    assert_eq!(reference.stats, split.stats, "{label}: curved-wall link counts differ");
    assert!(reference.stats.0 .0 > 0, "{label}: no curved-wall links");
}

#[test]
fn ibb_multidomain_cylinder_matches_single_domain() {
    if !require_device("ibb_multidomain_cylinder_matches_single_domain") {
        return;
    }
    type Case = (&'static str, f64, fn(Option<[usize; 3]>) -> Run);
    let cases: [Case; 3] =
        [("static cylinder", 5.0, static_cylinder), ("rotating cylinder", 9.0, rotating_cylinder), (
            "translating cylinder",
            6.0,
            translating_cylinder,
        )];
    for (name, radius, run) in cases {
        let reference = run(None);
        for split in [[2, 1, 1], [1, 2, 1], [2, 2, 1]] {
            let label = format!("{name}, split {}x{}", split[0], split[1]);
            compare(&label, radius, &reference, &run(Some(split)));
        }
    }
    let reference = rotating_sphere(None, "FP32");
    compare("rotating sphere (D3Q19), split 2x1x1", 5.0, &reference, &rotating_sphere(Some([2, 1, 1]), "FP32"));
    let reference = rotating_sphere(None, "FP16S");
    for split in [[2, 1, 1], [1, 2, 1]] {
        let label = format!("rotating sphere (D3Q19, FP16S), split {}x{}x1", split[0], split[1]);
        compare(&label, 5.0, &reference, &rotating_sphere(Some(split), "FP16S"));
    }
}
