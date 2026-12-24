//! Rigid body symmetry axis of the native capsule (`body` `axis`) and the component form of the applied
//! force (`force` `mode`), each against Newton-Euler for a free body.
//!
//! 1. Capsule `axis`: a capsule of radius r = 0.05 m and cylinder length h = 0.4 m (density 1000 kg/m^3) is
//!    free in space (no gravity) and loaded by a constant moment T = 0.01 N m about the world x axis, which is a
//!    principal axis for both orientations of the symmetry axis. Then `w_x = T t / I_xx`, with
//!    - symmetry axis X: `I_xx` is the axial inertia `m_c r^2 / 2 + 2 (2/5) m_h r^2` (solid cylinder and two
//!      hemispheres, `m_c = rho pi r^2 h`, `m_h = (2/3) rho pi r^3`);
//!    - symmetry axis Z (default): `I_xx` is the transverse inertia
//!      `m_c (3 r^2 + h^2) / 12 + 2 m_h (83/320 r^2 + (h/2 + 3 r / 8)^2)` (hemisphere about its own centre of mass
//!      `(2/5 - 9/64) m_h r^2`, parallel-axis shift to the capsule centre).
//!    Both are textbook solid-body formulas (Beer & Johnston, *Vector Mechanics for Engineers*, inertia tables).
//!    The ratio of the two angular velocities is about 15, so an ignored axis cannot pass.
//!    Tolerance 5e-3: the moment is constant, the free body obeys `I w' = T` exactly; the error is the fixed-step
//!    (dt = 1 ms) integration of the velocity and the tessellation-free analytic inertia of the capsule.
//! 2. Force `mode` "Components fx(t), fy(t), fz(t)": a 2 kg point mass is loaded by `fx = 6 t` N (ramp),
//!    `fy = -3` N (constant) and `fz = 1 - 2 t` N (ramp), so `v = int F dt / m`:
//!    `vx = 1.5 t^2`, `vy = -1.5 t`, `vz = (t - t^2) / 2`. The default mode (a direction times one function) on
//!    the same body gives only `vz = t / m` and `vx = vy = 0`, so ignoring the components would be visible.
//!    Tolerance 2e-3: fixed step dt = 1 ms, the force is a linear function of time.

use crate::common::*;
use omp::model::SteppingMode;
use std::f64::consts::PI;

fn capsule_inertias(r: f64, h: f64, rho: f64) -> (f64, f64) {
    let m_c = rho * PI * r * r * h;
    let m_h = 2.0 / 3.0 * rho * PI * r.powi(3);
    let axial = 0.5 * m_c * r * r + 2.0 * 0.4 * m_h * r * r;
    let d = 0.5 * h + 3.0 * r / 8.0;
    let transverse = m_c * (3.0 * r * r + h * h) / 12.0 + 2.0 * m_h * (83.0 / 320.0 * r * r + d * d);
    (axial, transverse)
}

#[test]
fn capsule_symmetry_axis_selects_the_axial_or_the_transverse_inertia() {
    let (r, h, rho, torque, t_end) = (0.05_f64, 0.4_f64, 1000.0_f64, 0.01_f64, 0.2_f64);
    let (axial, transverse) = capsule_inertias(r, h, rho);
    let mut speeds = Vec::new();
    // (kind, key, option, inertia about the world x axis)
    for (kind, key, option, i_xx) in
        [("body", "axis", "X", axial), ("body", "axis", "Z", transverse)]
    {
        assert_eq!(kind, "body");
        let mut bld = B::new("capsule", "");
        let bd = bld.add(
            kind,
            "Capsule",
            150.0,
            0.0,
            &[("shape", ch("Capsule")), ("radius", n(r)), ("height", n(h)), ("density", n(rho)), (key, ch(option))],
        );
        let mo = bld.add("force", "Torque", 250.0, 0.0, &[("type", ch("Moment")), ("dir", v3(torque, 0.0, 0.0))]);
        bld.con(mo, "to", bd, "frame");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0; 3];
        p.study.t_end = t_end;
        p.study.dt = 1e-3;
        p.study.out_dt = 0.02;
        let res = run(&p, 0);
        let w = last(&res, "Capsule", "angular velocity x");
        let w_exact = torque * t_end / i_xx;
        measure(&format!("capsule_axis_{option}_wx"), w, w_exact);
        // closed-form rigid-body inertia: 3e-14 observed
        assert_rel_close(w, w_exact, 1e-9, &format!("{key} = {option}: w_x of a capsule under a moment about x"));
        speeds.push(w);
    }
    assert!(speeds[0] > 10.0 * speeds[1], "the axial inertia is far smaller than the transverse one: {speeds:?}");
}

#[test]
fn force_components_give_the_three_axis_histories_of_a_point_mass() {
    let (m, t_end) = (2.0_f64, 0.5_f64);
    let comps = |fx: FnSpec, fy: FnSpec, fz: FnSpec| -> Project {
        let mut bld = B::new("force", "");
        let bd = bld.add("body", "Mass", 150.0, 0.0, &[("mass_mode", ch("Point mass")), ("mass", n(m))]);
        let (kind, key, option) = ("force", "mode", "Components fx(t), fy(t), fz(t)");
        let fo = bld.add(kind, "Load", 250.0, 0.0, &[(key, ch(option)), ("fx", f(fx)), ("fy", f(fy)), ("fz", f(fz))]);
        bld.con(fo, "to", bd, "frame");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0; 3];
        p.study.t_end = t_end;
        p.study.dt = 1e-3;
        p.study.out_dt = 0.02;
        p
    };
    let r = run(
        &comps(FnSpec::Ramp { y0: 0.0, slope: 6.0 }, FnSpec::Const { v: -3.0 }, FnSpec::Ramp { y0: 1.0, slope: -2.0 }),
        0,
    );
    let (vx, vy, vz) = (
        last(&r, "Mass", "velocity x"),
        last(&r, "Mass", "velocity y"),
        last(&r, "Mass", "velocity z"),
    );
    let (ex, ey, ez) = (3.0 * t_end * t_end / m, -3.0 * t_end / m, (t_end - t_end * t_end) / m);
    measure("force_components_vx", vx, ex);
    measure("force_components_vy", vy, ey);
    measure("force_components_vz", vz, ez);
    // The force is sampled at the start of each 1 ms step, so a force ramp of slope s leaves the first-order error
    // s dt t_end / (2 m) in the velocity: -7.5e-4 m/s (-2.0e-3 relative) for fx and +2.5e-4 m/s (+2.0e-3) for fz,
    // as observed; 3e-3 is 1.5 times that. The constant force fy is integrated exactly.
    assert_rel_close(vx, ex, 3e-3, "components mode: vx under fx = 6 t");
    assert_rel_close(vy, ey, 1e-6, "components mode: vy under fy = -3 N");
    assert_rel_close(vz, ez, 3e-3, "components mode: vz under fz = 1 - 2 t");

    // the default definition, one direction times one function: only the z axis moves, at t / m
    let mut bld = B::new("force default", "");
    let bd = bld.add("body", "Mass", 150.0, 0.0, &[("mass_mode", ch("Point mass")), ("mass", n(m))]);
    let fo = bld.add("force", "Load", 250.0, 0.0, &[("dir", v3(0.0, 0.0, 1.0))]);
    bld.con(fo, "to", bd, "frame");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.02;
    let d = run(&p, 0);
    measure("force_default_vz", last(&d, "Mass", "velocity z"), t_end / m);
    assert_rel_close(last(&d, "Mass", "velocity z"), t_end / m, 1e-6, "default mode: vz = t / m (constant force, exact)");
    assert_abs_below(last(&d, "Mass", "velocity x"), 0.0, 1e-9, "default mode: no x motion");
    assert!(vx > 0.05, "components mode must move the mass along x ({vx} m/s)");
}
