//! Multi-subdomain decomposition parity check: identical 2D FP32 flow past a cylinder run on a
//! single domain (`devices = ""`) and split across two intra-GPU sub-domains (`devices = "0,0"`).
//! Sequential axis-by-axis crossing halo exchange (edge and corner crossings follow from the order of the axes) keeps body
//! drag, lift, wake probe velocity/pressure, and domain max speed identical to round-off (< 1e-5).

use crate::common::*;

fn build_split_case(devices: &str) -> Project {
    let mut bld = B::new("Split parity cylinder", "");
    let dom = bld.add(
        "cfd_domain",
        "Tunnel",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("precision", ch("FP32")),
            ("cells", i(96)),
            ("u_inf", f(FnSpec::Const { v: 0.1 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("u_lat", n(0.08)),
            ("devices", Value::Text(devices.into())),
            ("frame_px", i(96)),
        ],
    );
    bld.set_geom(dom, rect_asset("Tunnel", [0.0, 0.0], [0.24, 0.12], 0.0));
    let cyl = bld.add("cfd_body", "Cylinder", 100.0, 0.0, &[("source", ch("Geometry asset"))]);
    bld.set_geom(cyl, circle_asset("Cylinder", [-0.04, 0.002], 0.01));
    let probe = bld.add("cfd_probe", "Wake", 200.0, 0.0, &[("pos", v3(0.02, 0.0, 0.0))]);
    bld.con(cyl, "domain", dom, "objects");
    bld.con(probe, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.5;
    p.study.dt = 0.01;
    p.study.out_dt = 0.05;
    p
}

#[test]
fn split_matches_single() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    let r1 = run(&build_split_case(""), 0);
    let r2 = run(&build_split_case("0,0"), 0);

    let viz2 = r2.cfd.as_ref().expect("split CFD viz missing");
    assert_eq!(
        viz2.domains[0].subdomains.len(),
        2,
        "expected 2 sub-domains for devices=\"0,0\", got {}",
        viz2.domains[0].subdomains.len()
    );

    for (comp, ch_name) in [
        ("Cylinder", "drag"),
        ("Cylinder", "lift"),
        ("Wake", "velocity x"),
        ("Wake", "velocity y"),
        ("Wake", "gauge pressure"),
        ("Tunnel", "max. flow speed"),
    ] {
        let a = last(&r1, comp, ch_name);
        let b = last(&r2, comp, ch_name);
        let scale = a.abs().max(b.abs()).max(1e-12);
        let diff = (a - b).abs() / scale;
        assert!(
            diff < 1.0e-5,
            "single vs 2-subdomain mismatch on {comp}:{ch_name}: single={a:.8e}, split={b:.8e}, rel_diff={diff:.3e}"
        );
    }
}
