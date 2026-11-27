//! Actuator-disk rotor (blade element theory on the 3D lattice): a 10 × 4.5 in propeller hovering at 6000 rpm. The
//! inflow the lattice computes at the disk must match momentum theory for the thrust it produces, v_i = √(T/(2ρA)),
//! the thrust and torque must be positive and the figure of merit physical. Skipped without the FluidX3D helper or an
//! OpenCL device.

mod common;
use common::*;

#[test]
fn actuator_disk_inflow_matches_momentum_theory() {
    if omp::cfd::helper::locate("omp-fluidx3d-3d").is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let mut p = demo_id("cfd_propeller");
    // the flow and the rotor only (no acoustic model)
    let drop: Vec<u32> = p.components.iter().filter(|c| c.kind.starts_with("ac_") || c.kind.starts_with("wbm")).map(|c| c.id).collect();
    p.components.retain(|c| !drop.contains(&c.id));
    p.connections.retain(|x| !drop.contains(&x.a.comp) && !drop.contains(&x.b.comp));
    let dom = p.components.iter().find(|c| c.kind == "cfd_domain").unwrap().id;
    p.set(dom, "frame_px", i(32));
    p.study.t_end = 0.12;
    let r = run(&p, 0);
    let t = last(&r, "Prop", "thrust");
    let q = last(&r, "Prop", "torque");
    let v_in = last(&r, "Prop", "disk inflow velocity");
    assert!((2.0..4.5).contains(&t), "thrust {t} N");
    assert!(q > 0.01 && q < 0.08, "torque {q} N·m");
    let v_mt = (t / (2.0 * 1.204 * std::f64::consts::PI * 0.127f64.powi(2))).sqrt();
    assert!(rel(v_in, v_mt) < 0.15, "disk inflow {v_in} m/s vs momentum theory {v_mt} m/s");
    let fm = last(&r, "Prop", "figure of merit");
    assert!((0.4..0.95).contains(&fm), "figure of merit {fm}");
    // the slipstream leaves against the thrust axis (+x): air moves towards −x behind the disk
    assert!(last(&r, "Slipstream probe", "velocity x") < -2.0);
}
