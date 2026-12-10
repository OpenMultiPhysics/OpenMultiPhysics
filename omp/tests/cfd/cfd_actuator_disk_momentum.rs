//! Actuator-disk rotor (blade element theory on the 3D lattice): a 10 × 4.5 in propeller hovering at 6000 rpm.
//! The inflow the lattice computes at the disk matches momentum theory v_i = √(T/(2ρA)) within 12 %, thrust and
//! torque match annular BEMT (T ≈ 2.81 N, Q ≈ 0.0324 N·m, FM ≈ 0.66) within ~10–14 %, the reported figure of
//! merit equals its definition T^(3/2)/(P·√(2ρA)), and the slipstream exits along −x.
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;

#[test]
fn actuator_disk_inflow_matches_momentum_theory() {
    if omp::cfd::helper::locate_lbm().is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no omp-lbm helper or no compute device");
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
    let pw = last(&r, "Prop", "power");
    let v_in = last(&r, "Prop", "disk inflow velocity");
    let area = std::f64::consts::PI * 0.127f64.powi(2);
    // Annular BEMT / actuator-disk reference at 6000 rpm: T ≈ 2.65–2.81 N, Q ≈ 0.0325 N·m, FM ≈ 0.60–0.66
    assert!((2.50..3.15).contains(&t), "thrust {t:.4} N outside [2.50, 3.15] N");
    assert!((0.028..0.037).contains(&q), "torque {q:.5} N·m outside [0.028, 0.037] N·m");
    let v_mt = (t / (2.0 * 1.204 * area)).sqrt();
    assert!(rel(v_in, v_mt) < 0.12, "disk inflow {v_in:.4} m/s vs momentum theory {v_mt:.4} m/s");
    let fm = last(&r, "Prop", "figure of merit");
    let fm_def = t.powf(1.5) / (pw * (2.0 * 1.204 * area).sqrt());
    assert!(rel(fm, fm_def) < 1e-3, "figure of merit {fm:.4} vs definition {fm_def:.4}");
    assert!((0.58..0.75).contains(&fm), "figure of merit {fm:.4} outside [0.58, 0.75]");
    // the slipstream leaves against the thrust axis (+x): air moves towards −x behind the disk
    assert!(last(&r, "Slipstream probe", "velocity x") < -4.0);
}
