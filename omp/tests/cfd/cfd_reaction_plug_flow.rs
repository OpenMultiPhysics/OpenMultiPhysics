//! Reactions in the lattice: dilute hydrogen (0.4 % by volume, Y_H2 = 2.81·10⁻⁴) in air at 750 K flows at 0.4 m/s through
//! a 2D channel 0.2 m long with periodic upper / lower faces (uniform plug flow), and burns in every cell at the global
//! Westbrook–Dryer rate (k = 2.10 1/s at 750 K, first order in H2). The reactor is the fluid between the far-field layers
//! (one cell of 1 mm at each end of the 200-cell box): L = 0.198 m, Da = k·L/u = 1.039.
//!   isothermal channel (no temperature field): conversion 1 − exp(−Da) = 0.646 (axial diffusion D = ν/Sc, Danckwerts
//!     inflow, 1D replica of the lattice scheme: 0.6458; measured in the window below: 0.6443);
//!   adiabatic channel (passive temperature, ΔT_ad = 31.5 K): the plug-flow ODE u·dY/dx = −k(T)·Y with
//!     T = T0 + (Y0 − Y)·q/c_p over L gives 0.802 (measured 0.8012);
//!   energy: heat release rate = heat flow out of the box (= ṁ·Y_H2·X·q = 10.21 W; measured 10.217 W with the former
//!     Dirichlet inflow, which supplied 0.11 % more hydrogen by diffusion);
//!   mass: H2 mass flow out of the box (net) = −H2 burned; H2O out = 8.936 × H2 burned (18.015 / 2.016).
//! Tolerances: 0.004 on the conversions (measured − reference: −0.0015 / −0.0008, the means over the last 0.5 s are
//! steady to 10⁻⁵), 2 % on the mass balances, 1 % on the heat balances (measured 2·10⁻⁵ and 0.07 %).
//! Skipped without the FluidX3D helper or an OpenCL device.

use crate::common::*;

#[test]
fn hydrogen_burns_in_the_lattice_like_a_plug_flow_reactor() {
    if omp::cfd::helper::locate("omp-fluidx3d-2d").is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let mut b = B::new("Plug-flow reactor in the lattice", "");
    b.add("gas_setup", "Gas Setup", 0.0, -100.0, &[]);
    for (k, (name, heat)) in [("Adiabatic", true), ("Isothermal", false)].into_iter().enumerate() {
        let mut attrs = vec![
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("depth", n(0.1)),
            ("cells", i(200)),
            ("fluid", ch("Custom")),
            ("rho", n(0.465)),
            ("nu", n(7.48e-5)),
            ("k", n(0.0549)),
            ("cp", n(1087.0)),
            ("beta", n(1.0 / 750.0)),
            ("gravity", Value::Bool(false)),
            ("u_inf", f(FnSpec::Const { v: 0.4 })),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("Periodic")),
            ("T0", n(750.0)),
            ("y_amb", Value::Text("H2:0.004, O2:0.2092, N2:0.7868".into())),
            ("reaction", ch("Global one-step (Westbrook–Dryer)")),
            ("r_fuels", Value::Text("H2".into())),
            ("frame_px", i(64)),
        ];
        if heat {
            attrs.push(("passive_t", Value::Bool(true)));
        }
        let dom = b.add("cfd_domain", name, 0.0, 200.0 * k as f32, &attrs);
        b.set_geom(dom, rect_asset(name, [0.0, 0.0], [0.2, 0.02], 0.0));
        let probe = b.add("cfd_probe", &format!("{name} probe"), 200.0, 200.0 * k as f32, &[("pos", v3(0.0, 0.0, 0.0))]);
        b.con(probe, "domain", dom, "objects");
    }
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.5;
    p.study.dt = 0.01;
    p.study.out_dt = 0.02;
    let r = run(&p, 0);
    let mean = |comp: &str, name: &str| {
        let v = channel(&r, comp, name);
        let n0 = r.time.iter().position(|t| *t >= 1.0).unwrap();
        v[n0..].iter().sum::<f64>() / (v.len() - n0) as f64
    };
    let x_iso = mean("Isothermal", "H2 conversion");
    assert!((x_iso - 0.646).abs() < 0.004, "isothermal conversion {x_iso} vs 1 − exp(−Da) = 0.646");
    let x_ad = mean("Adiabatic", "H2 conversion");
    assert!((x_ad - 0.802).abs() < 0.004, "adiabatic conversion {x_ad} vs plug-flow ODE 0.802");
    for dom in ["Adiabatic", "Isothermal"] {
        let burned = mean(dom, "H2 burned");
        let h2_out = mean(dom, "H2 mass flow out of the box");
        let h2o_out = mean(dom, "H2O mass flow out of the box");
        assert!(rel(-h2_out, burned) < 0.02, "{dom}: net H2 out of the box {h2_out} kg/s vs burned {burned} kg/s");
        assert!(rel(h2o_out, 8.936 * burned) < 0.02, "{dom}: H2O out of the box {h2o_out} kg/s vs 8.936 × burned {burned} kg/s");
        // ṁ·Y_H2·q per unit conversion: 3.72·10⁻⁴ kg/s × 2.806·10⁻⁴ × 122.0 MJ/kg = 12.74 W
        let q = mean(dom, "heat release rate");
        let x = mean(dom, "H2 conversion");
        assert!(rel(q, 12.74 * x) < 0.01, "{dom}: heat release {q} W vs ṁ·Y·X·q = {} W", 12.74 * x);
    }
    let q_rel = mean("Adiabatic", "heat release rate");
    let q_out = mean("Adiabatic", "heat flow out of the box");
    assert!(rel(q_out, q_rel) < 0.01, "heat out of the box {q_out} W vs heat release {q_rel} W");
    assert!(rel(q_rel, 10.21) < 0.01, "heat release {q_rel} W vs 10.21 W");
    // the mid probe, 99 mm from the inflow face: 1 − exp(−Da/2) = 0.405 burned (isothermal; replica 0.406, measured
    // 0.4067), 0.486 (adiabatic, ODE), +15.3 K (measured 765.33 K)
    let y0 = 2.806e-4;
    let y_iso = last(&r, "Isothermal probe", "Y_H2");
    assert!((1.0 - y_iso / y0 - 0.405).abs() < 0.006, "isothermal mid-channel conversion {}", 1.0 - y_iso / y0);
    let t_ad = last(&r, "Adiabatic probe", "temperature");
    assert!((t_ad - 765.3).abs() < 0.5, "adiabatic mid-channel temperature {t_ad} K vs 765.3 K");
}
