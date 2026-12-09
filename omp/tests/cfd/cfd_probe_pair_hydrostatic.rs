//! Pressure difference of a CFD probe pair (`ref_probe`) under gravity: the hydrostatic part ρ·g·Δh is counted once.
//!
//! A lattice without a volume force (single phase, gravity on the bodies only) holds no hydrostatic pressure, so the
//! probe pair adds ρ·g·(r_i − r_ref) to the difference of the lattice pressures. A lattice that carries the weight of
//! the fluid (free surface, or coupled particles in a box closed along gravity) already holds it, c_s²·∇ρ = f
//! (hydrostatic balance of the lattice momentum equation), so nothing is added; before, it was added again and the
//! free-surface tank read 2·ρ·g·Δh.
//!
//! 1. `probe_dp_hydro` (pure function): ρ·g·Δr without lattice weight, 0 with it, and the sign convention (a probe
//!    below its reference sees the higher pressure).
//! 2. Free-surface tank at rest (the setup of `cfd_fs_hydrostatic_rest`, σ = 0, 2D, 32 cells over 0.32 m): the
//!    'pressure difference' of the bottom probe referred to the top probe, 0.11 m apart, is ρ·g·0.11 = 1079 Pa within
//!    5 % (the tolerance of the gauge-pressure check of that test), and far from the double count 2158 Pa. Skipped
//!    without `omp-lbm` or a compute device.

use crate::common::*;
use omp::cfd::link::probe_dp_hydro;

#[test]
fn probe_pair_hydrostatic_decision() {
    let rho = 1000.0;
    let g = [0.0, -9.81, 0.0];
    // probe 0.11 m below its reference
    let dr = [0.0, -0.11, 0.0];
    let dp = probe_dp_hydro(rho, g, dr, false);
    assert!(
        (dp - rho * 9.81 * 0.11).abs() < 1e-9,
        "lattice without weight: added part {dp} Pa"
    );
    assert!(dp > 0.0, "the lower probe sees the higher pressure");
    assert_eq!(
        probe_dp_hydro(rho, g, dr, true),
        0.0,
        "lattice with weight: nothing added"
    );
    // horizontal pair: no hydrostatic part either way
    assert_eq!(probe_dp_hydro(rho, g, [0.2, 0.0, 0.0], false), 0.0);
}

#[test]
fn probe_pair_free_surface_counts_hydrostatics_once() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices()
            .map(|d| d.is_empty())
            .unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }
    let rho = 1000.0;
    let g = 9.81;
    let mut bld = B::new("Free-surface probe pair", "");
    let dom = bld.add(
        "cfd_domain",
        "Tank",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(32)),
            ("fluid", ch("Custom")),
            ("rho", n(rho)),
            ("nu", n(0.0886)),
            ("gravity", b(true)),
            ("free_surface", b(true)),
            ("surface_tension", n(0.0)),
            ("bc_x", ch("Periodic")),
            ("bc_y", ch("No-slip walls")),
            ("u_lat", n(0.02)),
            ("frame_px", i(32)),
        ],
    );
    bld.set_geom(dom, rect_asset("Tank", [0.0, 0.0], [0.24, 0.32], 0.0));
    let liq = bld.add(
        "cfd_liquid",
        "Water",
        0.0,
        120.0,
        &[
            ("source", ch("Box / rectangle")),
            ("center", v3(0.0, -0.075, 0.0)),
            ("size", v3(0.24, 0.17, 1.0)),
        ],
    );
    let p_bot = bld.add(
        "cfd_probe",
        "Bottom",
        150.0,
        0.0,
        &[
            ("pos", v3(0.0, -0.135, 0.0)),
            ("ref_probe", Value::Text("Top".into())),
        ],
    );
    let p_top = bld.add(
        "cfd_probe",
        "Top",
        150.0,
        -80.0,
        &[("pos", v3(0.0, -0.025, 0.0))],
    );
    bld.con(liq, "domain", dom, "objects");
    bld.con(p_bot, "domain", dom, "objects");
    bld.con(p_top, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, -g, 0.0];
    p.study.t_end = 0.55;
    p.study.dt = 0.055;
    p.study.out_dt = 0.055;

    let r = run(&p, 0);
    let dp_exact = rho * g * 0.11;
    let dp_pair = last(&r, "Bottom", "pressure difference");
    let dp_gauge = last(&r, "Bottom", "gauge pressure") - last(&r, "Top", "gauge pressure");
    assert!(
        rel(dp_pair, dp_exact) < 0.05,
        "probe-pair Δp = {dp_pair:.1} Pa vs ρ·g·Δy = {dp_exact:.1} Pa (double count: {:.1} Pa)",
        2.0 * dp_exact
    );
    assert!(
        (dp_pair - dp_gauge).abs() < 1e-6 * dp_exact.max(1.0) + 1e-3,
        "probe-pair Δp {dp_pair:.3} Pa differs from the gauge-pressure difference {dp_gauge:.3} Pa"
    );
}
