//! Two-way hydraulic liquid network coupling (`Domain::Liquid`, interface `liquid`) on
//! `sph_inlet` (SPH liquid emitter) and `cfd_inlet` (LBM CFD inlet):
//!
//! 1. **`sph_inlet` wired to `hyd_ambient` → `hyd_orifice` → `sph_inlet.liquid`**:
//!    - Volumetric/mass flow entering `sph_domain` tracks the hydraulic orifice flow rate
//!      $Q = C_d A_0 \sqrt{2 \Delta p / \rho}$, and SPH `liquid mass` gain matches
//!      `hydraulic delivered mass` within discrete particle emission granularity.
//!    - When hydrostatic fluid depth builds above a submerged tank emitter, `hydraulic back-pressure`
//!      increases with $\rho g h$ and throttles the hydraulic inflow accordingly.
//!    - Step halving ($\Delta t = 4, 2, 1\;\mathrm{ms}$) converges delivered mass cleanly.
//! 2. **`cfd_inlet` wired to `hyd_ambient` → `hyd_orifice` → `cfd_inlet.liquid`** (skipped if
//!    no `omp-lbm` / GPU device):
//!    - Hydraulic network feeds liquid mass and temperature into the LBM domain while reading
//!      back the local lattice gauge+ambient back-pressure at the inlet patch, satisfying mass
//!      balance and converging under step halving.

use crate::common::*;
use omp::geom::convert::box_face_interfaces;
use omp::library::Domain;

fn build_sph_liquid_inlet(submerged: bool, dt: f64) -> Project {
    let mut bld = B::new("SPH liquid network inlet", "");
    let wall_mode = if submerged { "Open top (tank)" } else { "Open all (free)" };
    let dom = bld.add(
        "sph_domain",
        "Tank",
        240.0,
        140.0,
        &[
            ("dim", ch("2D (x–y plane)")),
            ("plane", ch("x–y (z normal)")),
            ("solver", ch("DFSPH (incompressible, fast)")),
            ("fluid", ch("Water (20 °C)")),
            ("wall_mode", ch(wall_mode)),
            ("center", v3(0.20, 0.20, 0.0)),
            ("size", v3(0.40, 0.40, 0.05)),
            ("dx", n(0.01)),
            ("gravity", b(true)),
        ],
    );
    if submerged {
        let pool = bld.add(
            "sph_liquid",
            "Pool",
            60.0,
            240.0,
            &[("source", ch("Box / rectangle")), ("center", v3(0.20, 0.14, 0.0)), ("size", v3(0.40, 0.28, 0.05))],
        );
        bld.con(pool, "domain", dom, "objects");
    }
    let sup = bld.add(
        "hyd_ambient",
        "Supply",
        -140.0,
        0.0,
        &[("p", f(FnSpec::Const { v: 2.0 })), ("T", f(FnSpec::Const { v: 293.15 }))],
    );
    let ori = bld.add("hyd_orifice", "Valve", 0.0, 0.0, &[("d", n(12.0)), ("cd", n(0.75))]);
    let inl = bld.add(
        "sph_inlet",
        "Jet",
        140.0,
        0.0,
        &[
            ("opening", ch("Rectangle")),
            ("pos", v3(0.005, 0.05, 0.0)),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("size_a", n(0.05)),
            ("t_start", n(0.0)),
            ("t_end", n(1.0)),
            ("max_particles", i(8000)),
            ("p_amb", n(101_325.0)),
        ],
    );
    bld.con(sup, "node", ori, "in");
    bld.con(ori, "out", inl, "liquid");
    bld.con(inl, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, -9.81, 0.0];
    p.study.t_end = 0.08;
    p.study.dt = dt;
    p.study.out_dt = 0.008;
    p
}

#[test]
fn sph_inlet_liquid_interface_balance_and_step_halving() {
    let r_open_c = run(&build_sph_liquid_inlet(false, 4e-3), 0);
    let r_open_m = run(&build_sph_liquid_inlet(false, 2e-3), 0);
    let r_open_f = run(&build_sph_liquid_inlet(false, 1e-3), 0);
    let r_sub = run(&build_sph_liquid_inlet(true, 1e-3), 0);

    let m_hyd = last(&r_open_f, "Jet", "hydraulic delivered mass");
    let q_hyd = last(&r_open_f, "Jet", "hydraulic volumetric flow");
    let pb_open = last(&r_open_f, "Jet", "hydraulic back-pressure");
    let m_sph = channel(&r_open_f, "Tank", "liquid mass");
    let dm_sph = *m_sph.last().unwrap() - m_sph[0];

    assert!(m_hyd > 0.01 && q_hyd > 1.0, "no hydraulic inflow into SPH inlet: m={m_hyd}, Q={q_hyd} L/min");
    assert!(
        rel(dm_sph, m_hyd) < 0.15,
        "SPH liquid mass gain {dm_sph:.4} kg vs hydraulic delivered mass {m_hyd:.4} kg"
    );

    // Submerged nozzle in tank sees higher back-pressure due to hydrostatic head ρgh and smaller inflow
    let pb_sub = last(&r_sub, "Jet", "hydraulic back-pressure");
    let q_sub = last(&r_sub, "Jet", "hydraulic volumetric flow");
    assert!(
        pb_sub > pb_open + 500.0,
        "submerged inlet back-pressure {pb_sub:.1} Pa should exceed open-domain {pb_open:.1} Pa"
    );
    assert!(q_sub < q_hyd, "higher tank back-pressure must throttle inflow: {q_sub:.3} vs {q_hyd:.3} L/min");

    // Step-halving convergence on hydraulic delivered mass. Discrete SPH particle emission introduces
    // ~1e-5 kg (~1e-4 relative) quantization noise across step sizes, well inside the 5e-3 bound.
    let mc = last(&r_open_c, "Jet", "hydraulic delivered mass");
    let mm = last(&r_open_m, "Jet", "hydraulic delivered mass");
    assert!(
        (mm - m_hyd).abs() <= (mc - mm).abs() + 2e-4 * m_hyd
            && (mm - m_hyd).abs() < 5e-3 * m_hyd
            && (mc - m_hyd).abs() < 5e-3 * m_hyd,
        "SPH liquid inlet step halving: mc={mc:.6}, mm={mm:.6}, mf={m_hyd:.6}"
    );
}

#[test]
fn cfd_inlet_liquid_interface_balance_and_step_halving() {
    if !crate::common::require_lbm() {
        return;
    }
    let build_cfd_liq = |dt: f64| -> Project {
        let mut bld = B::new("CFD liquid network inlet", "");
        let dom = bld.add(
            "cfd_domain",
            "PipeBox",
            120.0,
            180.0,
            &[
                ("dim", ch("3D (D3Q19)")),
                ("cells", i(24)),
                ("fluid", ch("Water (20 °C)")),
                ("gravity", b(false)),
                ("u_inf", f(FnSpec::Const { v: 0.2 })),
                ("bc_x", ch("Far field (free stream)")),
                ("bc_y", ch("No-slip walls")),
                ("bc_z", ch("No-slip walls")),
                ("T0", n(293.15)),
                ("passive_t", Value::Bool(true)),
                ("u_ref", n(1.0)),
                ("u_lat", n(0.08)),
                ("precision", ch("FP32")),
                ("frame_px", i(24)),
                ("vol_cells", i(512)),
            ],
        );
        let mut dom_asset = box_asset("PipeBox", [0.0; 3], [0.12, 0.06, 0.06], [0.0; 3]);
        dom_asset.interfaces = box_face_interfaces(
            [0.0; 3],
            [0.12, 0.06, 0.06],
            ["face x0", "face x1", "face y0", "face y1", "face z0", "face z1"],
            Some(Domain::Fluid),
        );
        bld.set_geom(dom, dom_asset);
        let sup = bld.add(
            "hyd_ambient",
            "Supply",
            -160.0,
            0.0,
            &[("p", f(FnSpec::Const { v: 1.5 })), ("T", f(FnSpec::Const { v: 315.0 }))],
        );
        let ori = bld.add("hyd_orifice", "Valve", 0.0, 0.0, &[("d", n(8.0)), ("cd", n(0.7))]);
        let inl = bld.add(
            "cfd_inlet",
            "WaterInlet",
            160.0,
            0.0,
            &[("p_amb", n(101_325.0))],
        );
        bld.set_geom(inl, circle_asset("Water opening", [-0.02, 0.0], 0.01));
        bld.con(sup, "node", ori, "in");
        bld.con(ori, "out", inl, "liquid");
        bld.con(inl, "domain", dom, "face y0");

        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 0.064;
        p.study.dt = dt;
        p.study.out_dt = 0.016;
        p
    };

    let rc = run(&build_cfd_liq(3.2e-3), 0);
    let rm = run(&build_cfd_liq(1.6e-3), 0);
    let rf = run(&build_cfd_liq(8.0e-4), 0);

    let mdot_hyd = last(&rf, "WaterInlet", "hydraulic mass flow");
    let mdot_cfd = last(&rf, "WaterInlet", "mass flow into the box");
    let pb = last(&rf, "WaterInlet", "hydraulic back-pressure");
    assert!(mdot_hyd > 0.05 && rel(mdot_cfd, mdot_hyd) < 0.02, "CFD vs Hyd mdot: {mdot_cfd} vs {mdot_hyd}");
    assert!(pb > 9.0e4 && pb < 1.5e5, "unexpected CFD back-pressure at inlet: {pb} Pa");
    let q_heat = last(&rf, "PipeBox", "heat into the fluid");
    let t_max = last(&rf, "PipeBox", "max fluid temperature");
    assert!(q_heat > 100.0 && t_max > 293.5, "hot hydraulic feed failed to heat fluid domain: Q={q_heat} W, T_max={t_max} K");

    let qc = last(&rc, "WaterInlet", "hydraulic delivered mass");
    let qm = last(&rm, "WaterInlet", "hydraulic delivered mass");
    let qf = last(&rf, "WaterInlet", "hydraulic delivered mass");
    assert!((qm - qf).abs() <= (qc - qm).abs() + 1e-4 * qf && rel(qm, qf) < 5e-3, "step halving: {qc}, {qm}, {qf}");
}
