//! Free-slip (symmetry) lattice faces, `BOUNDARY <face> slip`: specular reflection of the populations on the plane
//! half a cell outside the last fluid layer (zero normal velocity, zero shear stress).
//!
//! References: specular reflection boundary (Succi, *The Lattice Boltzmann Equation*, Oxford 2001, sec. 6.2;
//! Krueger et al., *The Lattice Boltzmann Method*, Springer 2017, sec. 5.3.3). A symmetry plane through the middle of
//! a plane Poiseuille channel leaves the half-channel solution equal to that half of the full channel; a uniform
//! stream parallel to a slip face is an exact steady solution; a body cut by a symmetry plane feels half the drag of
//! the whole body and no lift across the plane, at rest and moving along the plane.
//!
//! Cases and measured values (protocol client, FP32):
//! * Uniform stream u0 = 0.05 along x, periodic x. D2Q9 with slip y faces, 32 x 24, 1e4 steps: largest deviation of
//!   u_x 1.1e-6 (periodic box: 3e-9), |u_y| 3e-9, composite mass change below 1e-7 of the total (FP32 rounding of the
//!   density field, as in a periodic box); FP16S: identical to the periodic box. D3Q19 / D3Q27 with slip y and z
//!   faces (edges), 32 x 24 x 16, 3000 steps: 1e-8 / 5.8e-7 (periodic box: 1.9e-7 / 2e-8).
//! * Half channel: body-force channel of width H with walls, against the lower half (H / 2 cells) with a wall and a
//!   slip face on the centreline, tau = 0.8, 25 diffusion times. Largest difference of the half profile from the full
//!   one 2.7e-5 (H = 16) and 1.6e-5 (H = 32) of the centre velocity; error against the parabola: full 2.04e-3 and
//!   5.76e-4, half 2.07e-3 and 5.92e-4 (the half channel has the error of the full channel with twice its cells).
//! * Cylinder at Re 20 (D = 16, far-field inlet and outlet, 24 D x 8 D box with slip lateral faces): full C_D
//!   2.50977 (curved walls), C_L 3e-7; far-field lateral faces instead of slip: C_D 2.52605 (+0.65 %). Half box
//!   (4 D, the axis on the lower slip face): twice the half drag equals the full drag to 8e-8 (curved walls) and 4e-8
//!   (staircase walls, C_D 2.55765), with the whole cylinder posed on the face or a half cylinder whose flat side lies
//!   on it (the same bits).
//! * Cylinder (D = 16) moving at 0.04 along a slip face through fluid at rest, closed box 256 x 128 (periodic x, slip
//!   y) against its lower half 256 x 65, mean force over steps 3000 to 4000: twice the half force against the full
//!   force -6.6e-4 (curved walls) and +7.1e-4 (staircase); half cylinder on the face -1.3e-3 and +7.1e-4. Change of
//!   the mass: -9e-10 / -1.3e-9 (curved walls, full / twice the half) and -1.55e-7 / -1.55e-7 (staircase) of the
//!   total. Each step on which a cell is covered or uncovered is identical to the full lattice except for where the
//!   object's mass balance puts the mass error of the move (its neighbor sets differ next to the face).
//!
//! Tolerances: uniform stream within 2e-6 (u_x) and 1e-7 (u_y, u_z), mass change below 1e-6 of the total; half
//! channel within 1e-4 of the full profile and its error within 10 % of the full channel's; cylinder lift below 1e-6
//! and the far-field lateral faces raising C_D by 0.2 to 2 %; half-box drag within 1e-4 of half the full drag;
//! moving cylinder: mean force within 3e-3, mass change of the half box within 1e-7 of the total of the full one's.
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 20 s in release mode.

mod common;

use common::*;

fn mass(cli: &mut Lbm) -> f64 {
    let reply = cli.send("LEVEL STATS");
    reply[0].split_whitespace().nth(2).expect("mass").parse().expect("mass")
}

/// Largest deviations (|u_x - u0|, |u_y|, |u_z|) at the probes and the relative mass change of a uniform stream.
fn uniform(lattice: &str, fp: &str, nz: usize, faces: &[(&str, &str)], steps: u64) -> (f64, f64, f64) {
    let u0 = 0.05;
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT 32 24 {nz} 0.02 0 0 0 0 0 -1 lattice={lattice} fp={fp} thermal=0"));
    for (f, k) in faces {
        cli.send(&format!("BOUNDARY {f} {k} 0 0 0 1 1"));
    }
    let mut pts = Vec::new();
    let zs: Vec<f32> = if nz == 1 { vec![0.5] } else { vec![1.5, 2.5, 8.0, nz as f32 - 1.5] };
    for y in [1.5_f32, 2.5, 12.0, 22.5] {
        for &z in &zs {
            pts.extend([5.5_f32, y, z]);
        }
    }
    let np = pts.len() / 3;
    cli.send_payload(&format!("PROBES {np}"), &pts);
    cli.send(&format!("INITFLOW {u0:e} 0 0 1"));
    cli.send("START");
    let m0 = mass(&mut cli);
    let reply = cli.send(&format!("STEP {steps} {steps} 0"));
    let m1 = mass(&mut cli);
    cli.quit();
    let (mut du, mut dt) = (0.0_f64, 0.0_f64);
    for i in 0..np {
        let p = probe(&reply, i);
        du = du.max((p[1] - u0).abs());
        dt = dt.max(p[2].abs()).max(p[3].abs());
    }
    (du, dt, (m1 - m0) / m0)
}

#[test]
fn slip_uniform_stream_stays_uniform() {
    if !require_device("slip_uniform_stream_stays_uniform") {
        return;
    }
    let p2 = [("x0", "periodic"), ("x1", "periodic"), ("y0", "slip"), ("y1", "slip")];
    let p3 = [("x0", "periodic"), ("x1", "periodic"), ("y0", "slip"), ("y1", "slip"), ("z0", "slip"), ("z1", "slip")];
    for (lat, fp, nz, faces, steps) in [
        ("D2Q9", "FP32", 1, &p2[..], 10_000),
        ("D2Q9", "FP16S", 1, &p2[..], 10_000),
        ("D3Q19", "FP32", 16, &p3[..], 3000),
        ("D3Q27", "FP32", 16, &p3[..], 3000),
    ] {
        let (du, dt, dm) = uniform(lat, fp, nz, faces, steps);
        eprintln!("uniform stream {lat} {fp}: |u_x - u0| {du:.2e}, transverse {dt:.2e}, mass {dm:.2e}");
        // FP16S stores the populations with a 16-bit mantissa: the periodic box drifts as much (1.2e-5)
        let tol_u = if fp == "FP16S" { 2e-5 } else { 2e-6 };
        assert!(du < tol_u, "{lat} {fp}: u_x deviates by {du:.2e}");
        assert!(dt < 1e-7, "{lat} {fp}: transverse velocity {dt:.2e}");
        if fp == "FP32" {
            assert!(dm.abs() < 1e-6, "{lat}: mass change {dm:.2e} of the total");
        }
    }
}

/// Profile of a body-force channel at the cell rows (`H` = width of the full channel) and its analytic values.
fn channel(ny: usize, lower: &str, upper: &str, h: f64) -> (Vec<f64>, Vec<f64>) {
    let (tau, umax) = (0.8_f64, 0.01_f64);
    let nu = (tau - 0.5) / 3.0;
    let g = 8.0 * nu * umax / (h * h);
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT 4 {ny} 1 {nu:.9e} {g:.9e} 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0"));
    cli.send("BOUNDARY x0 periodic 0 0 0 1 1");
    cli.send("BOUNDARY x1 periodic 0 0 0 1 1");
    cli.send(&format!("BOUNDARY y0 {lower} 0 0 0 1 1"));
    cli.send(&format!("BOUNDARY y1 {upper} 0 0 0 1 1"));
    let rows: Vec<usize> = (1..ny - 1).collect();
    let pts: Vec<f32> = rows.iter().flat_map(|&j| [2.5_f32, j as f32 + 0.5, 0.5]).collect();
    cli.send_payload(&format!("PROBES {}", rows.len()), &pts);
    cli.send("START");
    let steps = (25.0 * h * h / (std::f64::consts::PI.powi(2) * nu)) as u64;
    let reply = cli.send(&format!("STEP {steps} {steps} 0"));
    cli.quit();
    let u: Vec<f64> = (0..rows.len()).map(|i| probe(&reply, i)[1]).collect();
    // the wall lies on the half link at y = 1
    let ua: Vec<f64> = rows.iter().map(|&j| j as f64 - 0.5).map(|y| g / (2.0 * nu) * y * (h - y)).collect();
    (u, ua)
}

#[test]
fn slip_half_channel_equals_full_channel() {
    if !require_device("slip_half_channel_equals_full_channel") {
        return;
    }
    for h in [16_usize, 32] {
        let (uf, af) = channel(h + 2, "wall", "wall", h as f64);
        let (uh, ah) = channel(h / 2 + 2, "wall", "slip", h as f64);
        let top = af.iter().cloned().fold(0.0, f64::max);
        let diff = uh.iter().zip(&uf).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / top;
        let ef = uf.iter().zip(&af).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / top;
        let eh = uh.iter().zip(&ah).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / top;
        eprintln!("half channel H = {h}: against the full channel {diff:.2e}; error full {ef:.3e}, half {eh:.3e}");
        assert!(diff < 1e-4, "H = {h}: the half channel differs from the full one by {diff:.2e}");
        assert!((eh / ef - 1.0).abs() < 0.1, "H = {h}: error of the half channel {eh:.3e}, full {ef:.3e}");
    }
}

/// Lower half of a circle of radius `r` (`n` segments), its flat side on the local x axis.
fn half_circle_poly(r: f64, n: usize) -> Vec<f32> {
    (0..=n)
        .flat_map(|k| {
            let a = std::f64::consts::PI * (1.0 + k as f64 / n as f64);
            [(r * a.cos()) as f32, (r * a.sin()) as f32]
        })
        .collect()
}

/// Polygon of a cylinder of radius `r`: the whole circle, or its lower half.
fn cylinder_poly(r: f64, half_body: bool) -> Vec<f32> {
    if half_body { half_circle_poly(r, 128) } else { circle_poly(r, 256) }
}

/// (C_D, C_L) of a Re 20 cylinder of 16 cells in a box `ny` high with lateral faces `lateral`, centre at `yc`
/// (`half_body`: only its lower half).
fn cylinder(ny: usize, lateral: &str, yc: f64, ibb: u32, half_body: bool) -> (f64, f64) {
    let (d, u, re) = (16.0_f64, 0.05_f64, 20.0_f64);
    let nu = u * d / re;
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT 384 {ny} 1 {nu:.9e} 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb={ibb}"));
    for f in ["x0", "x1"] {
        cli.send(&format!("BOUNDARY {f} farfield {u:e} 0 0 1 1"));
    }
    let ul = if lateral == "farfield" { u } else { 0.0 };
    for f in ["y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} {lateral} {ul:e} 0 0 1 1"));
    }
    let poly = cylinder_poly(d / 2.0, half_body);
    cli.send_header_payload("OBJECT 0 poly 0", &format!("POLY {}", poly.len() / 2), &poly);
    cli.send(&format!("POSE 0 128 {yc} 0.5 1 0 0 0 0 0 0 0 0 0"));
    cli.send(&format!("INITFLOW {u:e} 0 0 1"));
    cli.send("START");
    cli.send("STEP 14000 1000 0");
    let f = force(&cli.send("STEP 2000 2000 0"), 0);
    cli.quit();
    (2.0 * f[0] / (u * u * d), 2.0 * f[1] / (u * u * d))
}

#[test]
fn slip_lateral_faces_of_a_cylinder_box() {
    if !require_device("slip_lateral_faces_of_a_cylinder_box") {
        return;
    }
    let (cd, cl) = cylinder(128, "slip", 64.0, 1, false);
    let (cd_ff, _) = cylinder(128, "farfield", 64.0, 1, false);
    eprintln!("Re 20 cylinder: slip lateral faces C_D {cd:.5} C_L {cl:.2e}; far-field lateral faces C_D {cd_ff:.5}");
    assert!(cl.abs() < 1e-6, "lift {cl:.2e} of the symmetric cylinder between slip faces");
    let r = cd_ff / cd - 1.0;
    assert!(r > 0.002 && r < 0.02, "far-field lateral faces change C_D by {r:.3e} against slip faces");
}

/// A body cut by a slip face has half the drag of the whole body: the cylinder posed on the face (its upper half in
/// the face layer) and a half cylinder whose flat side lies on the face (continued into the layer as its mirror
/// image), with curved and staircase walls.
#[test]
fn slip_half_cylinder_has_half_the_drag() {
    if !require_device("slip_half_cylinder_has_half_the_drag") {
        return;
    }
    for ibb in [1, 0] {
        let (full, _) = cylinder(128, "slip", 64.0, ibb, false);
        let (half, _) = cylinder(65, "slip", 64.0, ibb, false);
        let (half_body, _) = cylinder(65, "slip", 64.0, ibb, true);
        eprintln!(
            "Re 20 cylinder, ibb={ibb}: full C_D {full:.5}, twice the half {:.5}, twice the half body {:.5}",
            2.0 * half,
            2.0 * half_body
        );
        for (what, h) in [("cylinder on the face", half), ("half cylinder", half_body)] {
            let r = 2.0 * h / full - 1.0;
            assert!(r.abs() < 1e-4, "ibb={ibb}, {what}: twice the half drag against the full drag {r:+.2e}");
        }
    }
}

/// Mean x force over steps 3000 to 4000, mass change and initial mass of a cylinder (D = 16) moving at 0.04 along x
/// with its axis on the lower slip face of a closed box `ny` high (periodic x).
fn moving_cylinder(ny: usize, ibb: u32, half_body: bool) -> (f64, f64, f64) {
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT 256 {ny} 1 4e-2 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb={ibb}"));
    for f in ["x0", "x1"] {
        cli.send(&format!("BOUNDARY {f} periodic 0 0 0 1 1"));
    }
    for f in ["y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} slip 0 0 0 1 1"));
    }
    let poly = cylinder_poly(8.0, half_body);
    cli.send_header_payload("OBJECT 0 poly 0", &format!("POLY {}", poly.len() / 2), &poly);
    cli.send("POSE 0 64.3 64 0.5 1 0 0 0 0.04 0 0 0 0 0");
    cli.send("START");
    let m0 = mass(&mut cli);
    cli.send("STEP 3000 1 0");
    let mut fx = 0.0;
    for _ in 0..40 {
        fx += force(&cli.send("STEP 25 25 0"), 0)[0] / 40.0;
    }
    let m1 = mass(&mut cli);
    cli.quit();
    (fx, m1 - m0, m0)
}

/// A cylinder moving along a slip face (its axis on the face) through fluid at rest: the half box has half the force
/// and half the mass change of the whole box, with the whole cylinder or a half cylinder posed on the face, curved
/// and staircase walls (objects are covered and uncovered next to the face).
#[test]
fn slip_moving_cylinder_along_the_face() {
    if !require_device("slip_moving_cylinder_along_the_face") {
        return;
    }
    for ibb in [1, 0] {
        let (f_full, dm_full, m_full) = moving_cylinder(128, ibb, false);
        for half_body in [false, true] {
            let (f, dm, _) = moving_cylinder(65, ibb, half_body);
            let r = 2.0 * f / f_full - 1.0;
            let dmr = (2.0 * dm - dm_full) / m_full;
            eprintln!(
                "moving cylinder, ibb={ibb}, half body {half_body}: twice the half force against the full {r:+.2e}; \
                 mass change full {:.2e}, twice the half {:.2e} of the total",
                dm_full / m_full,
                2.0 * dm / m_full
            );
            assert!(r.abs() < 3e-3, "ibb={ibb}, half body {half_body}: mean force {r:+.2e} against the full box");
            assert!(dmr.abs() < 1e-7, "ibb={ibb}, half body {half_body}: mass change differs by {dmr:.2e}");
        }
    }
}

#[test]
fn slip_refusals() {
    if !require_device("slip_refusals") {
        return;
    }
    let mut cli = Lbm::spawn();
    cli.send("INIT 24 32 1 0.1 0 0 0 0 0 -1 fs=1");
    let e = cli.send_err("BOUNDARY y0 slip 0 0 0 1 1");
    assert!(e.contains("free surface"), "unexpected reply `{e}`");
    cli.quit();
    let mut cli = Lbm::spawn();
    let hello = cli.send("HELLO");
    assert!(hello.iter().any(|l| l.contains(" slip=1")), "HELLO does not announce slip=1");
    cli.quit();
}
