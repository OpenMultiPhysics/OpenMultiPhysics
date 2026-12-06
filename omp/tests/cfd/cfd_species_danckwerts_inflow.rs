//! Danckwerts inflow condition of the transported species: the dilute-hydrogen plug-flow reactor of
//! `cfd_reaction_plug_flow` (isothermal, 750 K, first order in H2 with k = 2.10 1/s, Y_H2 = 2.8055·10⁻⁴, u = 0.2 m/s,
//! periodic upper / lower faces) with a large diffusivity, D = ν/Sc = 0.01 m²/s (Sc = 7.48·10⁻³), on a 100-cell lattice
//! (2 mm cells): the fluid spans 98 cells between the far-field layers, L = 0.196 m, so the axial Péclet number is
//! Pe = u·L/D = 3.92 and Da = k·L/u = 2.058 (cell Péclet number 0.04).
//! Reference: the axial-dispersion reactor with Danckwerts boundary conditions, u·Y_in = u·Y − D·dY/dx at the inlet and
//! dY/dx = 0 at the outlet (Danckwerts 1953; solution of Wehner & Wilhelm 1956, a = √(1 + 4·Da/Pe)):
//!   Y(z)/Y_in = 2·e^(Pe·z/2)·[(1 + a)·e^(a·Pe·(1 − z)/2) − (1 − a)·e^(−a·Pe·(1 − z)/2)]
//!               / [(1 + a)²·e^(a·Pe/2) − (1 − a)²·e^(−a·Pe/2)]
//!   conversion at the outlet 0.7919 (plug flow: 0.872), at mid-length (z = 0.5) 0.6532; the hydrogen burned is
//!   ṁ·Y_in·0.7919 = 4.133·10⁻⁸ kg/s (ṁ = ρ·u·H·span = 1.86·10⁻⁴ kg/s): the inflow face supplies exactly ṁ·Y_in.
//! The former far-field link (diffusion from the far-field cell, a Dirichlet value one cell upstream) supplied 1.37 ×
//! ṁ·Y_in here (burned 5.658·10⁻⁸ kg/s, mid-length conversion 0.5285; a 1D replica of the scheme predicted 5.662·10⁻⁸ and
//! 0.5250), with the same conversion = burned / fed. Replica of the Danckwerts link: 4.1333·10⁻⁸ kg/s, 0.6532, 0.7919.
//! Tolerances: 1.5 % on the burned hydrogen, 0.01 on the conversions (the lattice and the replica of the old scheme
//! agreed to 0.1 % / 0.004; the means over the last second are steady to 3·10⁻⁴).
//! Skipped without the FluidX3D helper or an OpenCL device.

use crate::common::*;

#[test]
fn species_inflow_face_supplies_the_convected_flux_only() {
    if omp::cfd::helper::locate("omp-fluidx3d-2d").is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let mut b = B::new("Axial-dispersion reactor in the lattice (Danckwerts inflow)", "");
    b.add("gas_setup", "Gas Setup", 0.0, -100.0, &[]);
    let dom = b.add(
        "cfd_domain",
        "Channel",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("depth", n(0.1)),
            ("cells", i(100)),
            ("fluid", ch("Custom")),
            ("rho", n(0.465)),
            ("nu", n(7.48e-5)),
            ("k", n(0.0549)),
            ("cp", n(1087.0)),
            ("beta", n(1.0 / 750.0)),
            ("gravity", Value::Bool(false)),
            ("u_inf", f(FnSpec::Const { v: 0.2 })),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("Periodic")),
            ("T0", n(750.0)),
            ("y_amb", Value::Text("H2:0.004, O2:0.2092, N2:0.7868".into())),
            ("sc", n(7.48e-3)),
            ("reaction", ch("Global one-step (Westbrook–Dryer)")),
            ("r_fuels", Value::Text("H2".into())),
            ("frame_px", i(64)),
        ],
    );
    b.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [0.2, 0.02], 0.0));
    for (name, x) in [("Mid", 0.0), ("Exit", 0.097)] {
        let probe = b.add("cfd_probe", name, 200.0, 0.0, &[("pos", v3(x, 0.0, 0.0))]);
        b.con(probe, "domain", dom, "objects");
    }
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 4.0;
    p.study.dt = 0.01;
    p.study.out_dt = 0.05;
    let r = run(&p, 0);
    let mean = |comp: &str, name: &str| {
        let v = channel(&r, comp, name);
        let n0 = r.time.iter().position(|t| *t >= 3.0).unwrap();
        v[n0..].iter().sum::<f64>() / (v.len() - n0) as f64
    };
    let y_in = 2.8055e-4;
    let burned = mean("Channel", "H2 burned");
    assert!(rel(burned, 4.133e-8) < 0.015, "H2 burned {burned} kg/s vs ṁ·Y_in·X = 4.133e-8 kg/s (Dirichlet inflow: 5.66e-8)");
    let x = mean("Channel", "H2 conversion");
    assert!((x - 0.7919).abs() < 0.01, "conversion {x} vs Wehner–Wilhelm 0.7919");
    let x_mid = 1.0 - mean("Mid", "Y_H2") / y_in;
    assert!((x_mid - 0.6532).abs() < 0.01, "mid-length conversion {x_mid} vs Wehner–Wilhelm 0.6532 (Dirichlet inflow: 0.53)");
    let x_exit = 1.0 - mean("Exit", "Y_H2") / y_in;
    assert!((x_exit - 0.7919).abs() < 0.01, "exit conversion {x_exit} vs Wehner–Wilhelm 0.7919");
    // mass: what leaves = what enters − what burns
    let h2_out = mean("Channel", "H2 mass flow out of the box");
    assert!(rel(-h2_out, burned) < 0.01, "net H2 out of the box {h2_out} kg/s vs burned {burned} kg/s");
}
