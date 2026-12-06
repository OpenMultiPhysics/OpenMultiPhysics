//! Steady heat conduction (no flow, no gravity) from a cylinder held at T0 + ΔT, centered in a square box of width W
//! whose faces are held at T0 (2D lattice with a temperature field, resolved heat transfer): the heat flow per unit
//! length is the conduction shape factor of a circle in a square, Q' = 2π·k·ΔT / ln(1.08·W/D) (Incropera, Table 4.1).
//! Checks the lattice → SI scaling of the resolved heat flow, its sign and its independence of the thermal relaxation
//! time (the heat is the energy the fixed-temperature cells give the lattice; the former Fourier estimate over the first
//! link gave 0.53–1.35 × the shape factor for τ_T = 0.55–1.3). The fluid is a fictitious one with a large diffusivity
//! (α = 1e-3 m²/s), so that the steady state comes within seconds.
//! Tolerance 8 %: the circle is 20 cells across, and its staircase wall conducts like a slightly larger circle (half a
//! cell more in radius gives ln(5.4) / ln(5.14) = +3 %); the measured heat flow is +4.8 % above the shape factor.
//! Skipped without the FluidX3D helper or an OpenCL device.

use crate::common::*;

const D: f64 = 0.02;
const W: f64 = 0.1;
const K: f64 = 1.0;
const DT: f64 = 10.0;

#[test]
fn conduction_from_a_cylinder_in_a_square() {
    if omp::cfd::helper::locate("omp-fluidx3d-2d-thermal").is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let mut b = B::new("Conduction shape factor", "");
    let dom = b.add(
        "cfd_domain",
        "Box",
        0.0,
        100.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(100)),
            ("fluid", ch("Custom")),
            ("rho", n(1.0)),
            ("nu", n(1e-3)),
            ("k", n(K)),
            ("cp", n(1000.0)),
            ("beta", n(0.0)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("init_flow", Value::Bool(false)),
            ("thermal", Value::Bool(true)),
            ("T0", n(300.0)),
            ("t_span", n(DT)),
            ("u_ref", n(1.0)),
            ("frame_px", i(16)),
        ],
    );
    b.set_geom(dom, rect_asset("Box", [0.0, 0.0], [W, W], 0.0));
    let cyl = b.add(
        "cfd_body",
        "Cylinder",
        0.0,
        0.0,
        &[("source", ch("Geometry asset")), ("heat", ch("Resolved (LBM temperature field)")), ("T_wall", f(FnSpec::Const { v: 300.0 + DT }))],
    );
    b.set_geom(cyl, circle_asset("Cylinder", [0.0, 0.0], 0.5 * D));
    b.con(cyl, "domain", dom, "objects");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 6.0;
    p.study.dt = 0.01;
    p.study.out_dt = 0.1;
    let r = run(&p, 0);
    let q = channel(&r, "Cylinder", "heat flow");
    let n0 = r.time.iter().position(|t| *t >= 4.0).unwrap();
    let q_mean = q[n0..].iter().sum::<f64>() / (q.len() - n0) as f64;
    let q_exact = 2.0 * std::f64::consts::PI * K * DT / (1.08 * W / D).ln();
    assert!(q_mean > 0.0, "heat must flow out of the warm cylinder: {q_mean} W");
    assert!(rel(q_mean, q_exact) < 0.08, "heat flow {q_mean} W/m vs shape factor {q_exact} W/m");
    // steady over the last two seconds
    assert!(rel(q[q.len() - 1], q_mean) < 0.01, "not steady: {} vs mean {q_mean}", q[q.len() - 1]);
}
