//! `cfd_probe` mode "FW-H surface" in a quiescent box (3D, `ρ = 1.204 kg/m³`, `ν = 1e-3 m²/s`, gravity off, no-slip
//! walls, `24³` cells, nothing moves): zero baseline and plumbing of the mode. The surface (radius 0.3 m about the
//! center, 8 × 16 panels) sees zero pressure fluctuation and zero velocity, so the observers (0.8 m and 5 m away) hear
//! nothing: |p'| below 1e-4 Pa, and the channels 'p' at observer i' and 'OASPL at observer i' exist (the run
//! needs the helper to deliver the panel samples through `PROBES`). The analytic checks of the propagation are in
//! `cfd_fwh_stream_causal_monopole_dipole`. Skipped without `omp-lbm` or a compute device.

use crate::common::*;

#[test]
fn fwh_surface_in_quiescent_box_is_silent() {
    if omp::cfd::helper::locate_lbm().is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }
    let mut bld = B::new("FW-H quiescent", "");
    let dom = bld.add(
        "cfd_domain",
        "Box",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(24)),
            ("fluid", ch("Custom")),
            ("rho", n(1.204)),
            ("nu", n(1.0e-3)),
            ("k", n(0.0257)),
            ("cp", n(1005.0)),
            ("beta", n(3.43e-3)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("init_flow", b(false)),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("u_ref", n(1.0)),
            ("u_lat", n(0.1)),
            ("precision", ch("FP32")),
            ("frame_px", i(16)),
            ("vol_cells", i(0)),
        ],
    );
    bld.set_geom(dom, box_asset("Box", [0.0; 3], [1.2, 1.2, 1.2], [0.0; 3]));
    let pr = bld.add(
        "cfd_probe",
        "Noise",
        0.0,
        100.0,
        &[
            ("mode", ch("FW-H surface (far-field noise)")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("fwh_radius", n(0.3)),
            ("fwh_panels", i(8)),
            ("fwh_observers", Value::Text("0.8, 0, 0; 0, 0, 5".into())),
            ("fwh_c0", n(343.0)),
            ("tau", n(0.05)),
        ],
    );
    bld.con(pr, "domain", dom, "objects");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.2;
    p.study.dt = 0.01;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);
    for obs in 1..=2 {
        let s = channel(&r, "Noise", &format!("p' at observer {obs}"));
        let peak = s.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        assert!(peak < 1e-4, "observer {obs}: |p'| = {peak:e} Pa in a quiescent box");
        channel(&r, "Noise", &format!("OASPL at observer {obs}"));
    }
}
