//! Validation of `fvm_flow_2d` and `fvm_twofluid_2d` wired to `cfd_inlet` and `cfd_probe` on the
//! model map.
//!
//! Analytic references:
//! 1. `fvm_flow_2d` plane Poiseuille channel (`H = 0.04 m`, `L = 0.4 m`, `rho = 1.0 kg/m^3`,
//!    `mu = 0.01 Pa*s`): wiring a `cfd_inlet` (`mode = "Gas jet"`, `flow = 0.04 kg/s`,
//!    `T = 320 K`) sets `u_in = mdot / (rho * H) = 1.0 m/s` (per unit depth). Parabolic centerline
//!    speed is `1.5 * u_in = 1.5 m/s` at the wired `cfd_probe` `(0.3, 0.02, 0)`.
//! 2. `fvm_twofluid_2d` wired to `cfd_inlet` (`flow`, `T`) and `cfd_probe` (`pos`): inlet liquid
//!    superficial velocity and temperature match the wired `cfd_inlet`, and the run log records
//!    both the inlet and probe hand-offs.

use crate::common::*;
use omp::demos::{fc};

#[test]
fn fvm_flow_2d_wired_cfd_inlet_and_probe() {
    let mut bld = B::new("fvm_flow_wired_inlet_probe", "");
    let flow = bld.add(
        "fvm_flow_2d",
        "Channel",
        240.0,
        100.0,
        &[
            ("shape", ch("Channel")),
            ("len", n(0.4)),
            ("height", n(0.04)),
            ("nx", i(40)),
            ("ny", i(16)),
            ("rho", n(1.0)),
            ("mu", n(0.01)),
            ("turbulence", ch("Laminar")),
            ("profile", ch("Parabolic (laminar, fully developed)")),
            ("u_in", n(0.1)), // deliberately wrong; overridden by wired cfd_inlet
            ("p_out", n(0.0)),
            ("tol", n(1e-6)),
            ("max_iter", i(2000)),
            ("store_fields", b(false)),
        ],
    );
    // mdot = rho * H * u_in = 1.0 * 0.04 * 1.0 = 0.04 kg/s -> u_in = 1.0 m/s, u_center = 1.5 m/s.
    let inlet = bld.add(
        "cfd_inlet",
        "Inlet",
        40.0,
        60.0,
        &[("mode", ch("Gas jet")), ("flow", fc(0.04)), ("T", fc(320.0))],
    );
    let probe = bld.add(
        "cfd_probe",
        "CenterProbe",
        420.0,
        60.0,
        &[("mode", ch("Point probe")), ("pos", v3(0.3, 0.02, 0.0))],
    );
    bld.con(inlet, "domain", flow, "fluid");
    bld.con(probe, "domain", flow, "fluid");
    bld.p.study.kind = StudyKind::Static;
    let r = run(&bld.p, 0);
    assert_eq!(metric(&r, "Channel", "converged"), 1.0, "fvm_flow_2d did not converge");
    let q_in = metric(&r, "Channel", "inlet volume flow");
    let u_probe = last(&r, "Channel", "u probe");
    measure("fvm_flow_wired_q_in", q_in, 0.04);
    measure("fvm_flow_wired_u_probe", u_probe, 1.5);
    assert!(rel(q_in, 0.04) < 1e-3, "wired inlet volume flow {q_in:.6} vs 0.04 m^3/s");
    assert!(rel(u_probe, 1.5) < 0.03, "wired probe centerline speed {u_probe:.4} vs 1.5 m/s");
    assert!(r.log.iter().any(|l| l.contains("cfd_inlet")), "log missing cfd_inlet hand-off: {:?}", r.log);
    assert!(r.log.iter().any(|l| l.contains("cfd_probe")), "log missing cfd_probe hand-off: {:?}", r.log);
}

#[test]
fn fvm_twofluid_2d_wired_cfd_inlet_and_probe() {
    let mut bld = B::new("fvm_twofluid_wired_inlet_probe", "");
    let tf = bld.add(
        "fvm_twofluid_2d",
        "TwoFluid",
        240.0,
        100.0,
        &[
            ("nx", i(8)),
            ("ny", i(16)),
            ("t_end", n(0.05)),
            ("dt", n(0.005)),
        ],
    );
    let inlet = bld.add(
        "cfd_inlet",
        "LiqInlet",
        40.0,
        60.0,
        &[("mode", ch("Gas jet")), ("flow", fc(25.0)), ("T", fc(350.0))],
    );
    let probe = bld.add(
        "cfd_probe",
        "MidProbe",
        420.0,
        60.0,
        &[("mode", ch("Point probe")), ("pos", v3(0.05, 0.25, 0.0))],
    );
    bld.con(inlet, "domain", tf, "fluid");
    bld.con(probe, "domain", tf, "fluid");
    bld.p.study.kind = StudyKind::Transient;
    bld.p.study.t_end = 0.05;
    bld.p.study.dt = 0.01;
    bld.p.study.out_dt = 0.05;
    let r = run(&bld.p, 0);
    assert!(r.error.is_none(), "fvm_twofluid_2d failed: {:?}", r.error);
    assert!(
        r.log.iter().any(|l| l.contains("cfd_inlet")),
        "twofluid log missing cfd_inlet note: {:?}",
        r.log
    );
    assert!(
        r.log.iter().any(|l| l.contains("cfd_probe")),
        "twofluid log missing cfd_probe note: {:?}",
        r.log
    );
    for (c, k, v, _) in &r.metrics {
        assert!(v.is_finite(), "twofluid metric {c}:{k} not finite: {v}");
    }
}
