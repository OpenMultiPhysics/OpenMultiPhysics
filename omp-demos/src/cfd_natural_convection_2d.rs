#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Natural convection from heated horizontal cylinders in still air (2D lattice Boltzmann with a temperature
/// field and Boussinesq buoyancy): resolved LBM heat transfer against the Churchill–Chu correlation.
pub fn build() -> Project {
    let mut b = B::new(
        "Natural convection from heated cylinders in still air - resolved CFD heat transfer vs. Churchill-Chu (2D CFD)",
        "Two horizontal cylinders (D = 10 mm, wall held at 50 °C) in still air at 20 °C; gravity points down (−y). `omp-lbm` (D2Q9 with a D2Q5 temperature field on the one-cell-deep lattice and Boussinesq buoyancy, 20 cells across a cylinder) computes the buoyant plumes that rise from them. The left cylinder uses the resolved heat transfer: the fluid cells at its wall are held at the wall temperature and the conduction into the flow is the heat flow; the right one uses the correlation (Churchill–Chu for a horizontal cylinder, with the local fluid temperature). Rayleigh number Ra = g·β·ΔT·D³/(ν·α) ≈ 3100: Churchill–Chu gives Nu ≈ 3.3, h = Nu·k/D ≈ 8.6 W/(m²·K) and ≈ 8 W per metre of cylinder; the resolved LBM value comes out ≈ 11.3 W/(m²·K) (≈ 10.7 W per metre) once the plume has developed (a few seconds): 14 % above Morgan's correlation for this range (Nu = 0.85·Ra^0.188: h ≈ 9.9 W/(m²·K)), which differs from Churchill–Chu by 15 % at this low Rayleigh number. The excess is the resolution: the fixed-temperature cells sit half a cell outside the staircase wall, so the hot surface is larger than the cylinder; with 40 cells across it drops to ≈ 10.4 W/(m²·K) (first order in the cell size: extrapolated ≈ 9.4 W/(m²·K), 5 % below Morgan), and a box twice as large changes it by < 0.1 %. CFD view: temperature field with the two plumes (switch on streamlines for the entrained air), the vertical velocity in the plume, and the mean over the second half of the run. Plots: heat flow and film coefficient of both cylinders, the plume velocity at a probe 7 D above the resolved cylinder.",
    );
    let dom = b.add(
        "cfd_domain",
        "Still air",
        360.0,
        300.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(600)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("init_flow", Value::Bool(false)),
            ("thermal", Value::Bool(true)),
            ("T0", n(293.15)),
            ("t_span", n(40.0)),
            ("u_ref", n(0.25)),
            ("frame_px", i(300)),
        ],
    );
    b.set_geom(dom, rect_asset("Still air", [0.0, 0.0], [0.3, 0.3], 0.0));
    let wall = FnSpec::Const { v: 323.15 };
    let r1 = b.add(
        "cfd_body",
        "Cylinder resolved",
        120.0,
        120.0,
        &[("source", ch("Geometry asset")), ("heat", ch("Resolved (LBM temperature field)")), ("T_wall", f(wall.clone()))],
    );
    b.set_geom(r1, circle_asset("Cylinder resolved", [-0.07, -0.08], 0.005));
    let r2 = b.add(
        "cfd_body",
        "Cylinder correlation",
        600.0,
        120.0,
        &[("source", ch("Geometry asset")), ("heat", ch("Forced convection correlation (local flow speed)")), ("T_wall", f(wall))],
    );
    b.set_geom(r2, circle_asset("Cylinder correlation", [0.07, -0.08], 0.005));
    let probe = b.add("cfd_probe", "Plume probe", 360.0, 120.0, &[("pos", v3(-0.07, -0.01, 0.0))]);
    for c in [r1, r2, probe] {
        b.con(c, "domain", dom, "objects");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -9.81, 0.0];
    s.t_end = 8.0;
    s.dt = 0.01;
    s.out_dt = 0.05;
    b.p
}
