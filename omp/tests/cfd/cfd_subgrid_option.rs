//! Subgrid model option of the lattice Boltzmann domain (`omp-lbm`): `subgrid` is "Automatic" (default), "On" or "Off".
//! Automatic keeps the Smagorinsky-Lilly eddy viscosity (`C_s = 0.1`, Hou et al. 1996) off in 3D when the cell Reynolds
//! number `U_ref dx / nu = 3 u_lat / (tau - 1/2)` is at most 10 (a resolved flow, where the model only adds numerical
//! viscosity) and on above it; in 2D it is on only as a stabilizer near `tau = 1/2` (`tau - 1/2 < 0.005`). The run log has
//! one line per domain, `subgrid model on|off (reason), cell Reynolds number X`, and the model check warns for "Off" when
//! `tau - 1/2 < 0.005` (the lattice is unstable without the model).
//!
//! 1. `subgrid_default_and_log_line`: the log line of four models with the option left at its default: 2D at cell
//!    Reynolds number 6 (off, no stabilizer needed), 3D at 6 (off, "at most 10"), 3D at 15 (on, "above 10") and 2D at 60
//!    (`tau - 1/2 = 0.0025`: on as a stabilizer).
//! 2. `subgrid_option_in_poiseuille_flow`: body-force driven periodic plane Poiseuille flow between no-slip walls
//!    (`H = 10 mm`, 16 rows, `nu = 7.8e-6 m²/s`, `U_mean = 0.05 m/s`, `U_cl = 1.5 U_mean`, cell Reynolds number 6,
//!    `tau = 0.525`; the 3D box has a periodic span of 8 cells and FP32 storage, the helper's default is FP16S) in 2D and 3D.
//!    The flow is the same in both: with the model off the centre velocity of 3D equals that of 2D (observed 4.4e-5
//!    relative, the two velocity sets), "Automatic" in 3D at this cell Reynolds number is the "Off" run to rounding (observed
//!    identical), and "On" lowers the centre velocity (more dissipation) by the amount that follows from the model. Closed
//!    form of that amount: the eddy viscosity of Poiseuille flow is `nu_sgs = C_s² |du/dy|` (lattice units), so the shear
//!    stress balance `(nu + C_s² |u'|) u' = F (n/2 - y')` for `y'` from the wall to the centre, with the force `F` of the
//!    drive, gives a centre velocity `0.98 %` below the one without the model (`C_s² = 0.01`, `nu_lat = 0.00833`,
//!    `F = 1.30e-5`, integrated numerically in the test); observed `-0.92 %` in 3D and `-0.96 %` in 2D. The tolerance is
//!    0.25 percentage points, four times the observed difference to the closed form, for the lattice (the discrete strain
//!    from the non-equilibrium momentum flux, the viscosity argument of the helper's clamp `tau >= 0.51`, not reached here)
//!    and the 1 % lattice slip of the half-way bounce-back wall at `tau = 0.525` that the closed form leaves out.
//! 3. `subgrid_off_warns_near_tau_half`: the model check (no run) warns for "Off" at `tau = 0.5025` and not at
//!    `tau = 0.525`, and does not warn for "Automatic" or "On" at `tau = 0.5025`.
//! Skipped (1 and 2) when `omp-lbm` is not installed or finds no compute device.

use crate::common::*;
use omp::validate::validate;

const H: f64 = 0.01;
const ROWS: usize = 16;
const LX: f64 = 0.02;
const RHO: f64 = 1.0;
const U_MEAN: f64 = 0.05;
const U_CL: f64 = 1.5 * U_MEAN;
const U_LAT: f64 = 0.05;
/// Kinematic viscosity [m²/s] giving the cell Reynolds number `U_cl dx / nu` = `re_cell`.
fn nu_for(re_cell: f64) -> f64 {
    U_CL * (H / ROWS as f64) / re_cell
}

/// Periodic Poiseuille channel (2D, or 3D with a span of 8 cells) at cell Reynolds number `re_cell`, centre probe `P0`.
fn channel(dim3: bool, re_cell: f64, t_end: f64) -> Project {
    let dx = H / ROWS as f64;
    let ly = (ROWS + 2) as f64 * dx;
    let lz = 8.0 * dx;
    let nu_phys = nu_for(re_cell);
    let mut attrs = vec![
        ("dim", ch(if dim3 { "3D (D3Q19)" } else { "2D (D2Q9, x–y plane)" })),
        ("cells", i((LX / dx).round() as i64)),
        ("fluid", ch("Custom")),
        ("rho", n(RHO)),
        ("nu", n(nu_phys)),
        ("gravity", b(false)),
        ("u_inf", f(FnSpec::Const { v: 0.0 })),
        ("dir", v3(1.0, 0.0, 0.0)),
        ("init_flow", b(false)),
        ("bc_x", ch("Periodic")),
        ("bc_y", ch("No-slip walls")),
        ("u_ref", n(U_CL)),
        ("u_lat", n(U_LAT)),
        ("t_ramp", n(0.0)),
        ("frame_px", i(32)),
        ("precision", ch("FP32")),
    ];
    if dim3 {
        attrs.push(("bc_z", ch("Periodic")));
        attrs.push(("vol_cells", i(0)));
    }
    let mut bld = B::new("Subgrid model channel", "");
    let dom = bld.add("cfd_domain", "Channel", 0.0, 0.0, &attrs);
    if dim3 {
        bld.set_geom(dom, box_asset("Channel", [0.0; 3], [LX, ly, lz], [0.0; 3]));
    } else {
        bld.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [LX, ly], 0.0));
    }
    let dp_drive = 12.0 * RHO * nu_phys * U_MEAN * LX / (H * H);
    let drive = bld.add(
        "cfd_body",
        "BodyForce",
        -120.0,
        120.0,
        &[
            ("source", ch("Porous / fan blockage")),
            ("porous_center", v3(0.0, 0.0, 0.0)),
            ("porous_size", v3(LX, ly, if dim3 { lz } else { 1.0 })),
            ("porous_k", n(0.0)),
            ("forchheimer_c2", n(0.0)),
            ("fan_dp0", n(dp_drive)),
            ("fan_dir", v3(1.0, 0.0, 0.0)),
            ("fan_slope", n(0.0)),
        ],
    );
    bld.con(drive, "domain", dom, "objects");
    let probe = bld.add("cfd_probe", "P0", 200.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    bld.con(probe, "domain", dom, "objects");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = 0.05;
    p.study.out_dt = 0.05;
    p
}

/// The setup log line of the subgrid model: "Channel: subgrid model on|off (...), cell Reynolds number X".
fn subgrid_line(r: &CaseResult) -> String {
    let lines: Vec<&String> = r.log.iter().filter(|l| l.contains("subgrid model on") || l.contains("subgrid model off")).collect();
    assert_eq!(lines.len(), 1, "one subgrid log line per domain, got {lines:?}");
    lines[0].clone()
}

#[test]
fn subgrid_default_and_log_line() {
    if !crate::common::require_lbm() {
        return;
    }
    // (3D?, cell Reynolds number, expected state, fragment of the reason)
    let cases = [
        (false, 6.0, "off", "2D lattice, no stabilizer needed"),
        (true, 6.0, "off", "cell Reynolds number at most 10"),
        (true, 15.0, "on", "cell Reynolds number above 10"),
        (false, 60.0, "on", "stabilizer near τ = 1/2"),
    ];
    for (dim3, re, state, reason) in cases {
        let r = run(&channel(dim3, re, 0.5), 0);
        let line = subgrid_line(&r);
        assert!(
            line.contains(&format!("subgrid model {state} (")) && line.contains(reason) && line.contains(&format!("cell Reynolds number {re}")),
            "{} at cell Reynolds number {re}: expected {state} ({reason}), log line: {line}",
            if dim3 { "3D" } else { "2D" }
        );
    }
}

/// Centre velocity [m/s] of the channel after the run.
fn centre_velocity(p: &Project) -> f64 {
    last(&run(p, 0), "P0", "velocity x")
}

/// Relative change of the centre velocity of lattice Poiseuille flow by a Smagorinsky eddy viscosity `C_s² |u'|`: the
/// stress balance `(nu + C_s² |u'|) u' = F (n/2 - y')` from the wall to the centre, integrated with the midpoint rule.
fn smagorinsky_centre_change(re_cell: f64) -> f64 {
    let (n_rows, cs2) = (ROWS as f64, 0.1 * 0.1);
    let dx = H / n_rows;
    let nu_phys = nu_for(re_cell);
    let dt = U_LAT * dx / U_CL;
    let nu_lat = nu_phys * dt / (dx * dx);
    let force_lat = 12.0 * nu_phys * U_MEAN / (H * H) * dt * dt / dx; // acceleration of the drive in lattice units
    let steps = 20000;
    let h = 0.5 * n_rows / steps as f64;
    let (mut u_with, mut u_without) = (0.0, 0.0);
    for k in 0..steps {
        let stress = force_lat * (0.5 * n_rows - (k as f64 + 0.5) * h);
        u_without += stress / nu_lat * h;
        u_with += (-nu_lat + (nu_lat * nu_lat + 4.0 * cs2 * stress).sqrt()) / (2.0 * cs2) * h;
    }
    u_with / u_without - 1.0
}

#[test]
fn subgrid_option_in_poiseuille_flow() {
    if !crate::common::require_lbm() {
        return;
    }
    let t_end = 8.0; // 6 viscous diffusion times H² / (π² nu)
    let predicted = smagorinsky_centre_change(6.0);
    assert!((predicted + 0.0098).abs() < 2e-4, "closed-form change {predicted}");

    // 2D: default (off at this cell Reynolds number), then the option forced
    let u2_auto = centre_velocity(&channel(false, 6.0, t_end));
    let mut p = channel(false, 6.0, t_end);
    set_attr(&mut p, "cfd_domain", "subgrid", ch("Off"));
    let u2_off = centre_velocity(&p);
    let mut p = channel(false, 6.0, t_end);
    set_attr(&mut p, "cfd_domain", "subgrid", ch("On"));
    let u2_on = centre_velocity(&p);

    // 3D: the same three
    let u3_auto = centre_velocity(&channel(true, 6.0, t_end));
    let mut p = channel(true, 6.0, t_end);
    set_attr(&mut p, "cfd_domain", "subgrid", ch("Off"));
    let u3_off = centre_velocity(&p);
    let mut p = channel(true, 6.0, t_end);
    set_attr(&mut p, "cfd_domain", "subgrid", ch("On"));
    let u3_on = centre_velocity(&p);

    measure("u_centre_3d_off_vs_2d_off", u3_off, u2_off);
    measure("subgrid_on_change_3d", u3_on / u3_off - 1.0, predicted);
    measure("subgrid_on_change_2d", u2_on / u2_off - 1.0, predicted);

    // Automatic is Off at this cell Reynolds number, in 2D and 3D: the same run (observed identical)
    assert_rel_below(u2_auto, u2_off, 1e-6, "2D Automatic vs Off");
    assert_rel_below(u3_auto, u3_off, 1e-6, "3D Automatic vs Off");
    // the flow is the same in 2D and 3D (observed 4.4e-5; the lattice is 1 % below the exact 0.075 m/s at tau = 0.525)
    assert_rel_below(u3_off, u2_off, 5e-4, "centre velocity of the 3D channel vs the 2D channel, model off");
    assert!((u2_off / U_CL - 1.0).abs() < 0.02, "2D centre velocity {u2_off} vs the exact {U_CL}");
    // "On" adds dissipation: the centre velocity falls, by the closed-form amount
    for (name, on, off) in [("2D", u2_on, u2_off), ("3D", u3_on, u3_off)] {
        let change = on / off - 1.0;
        assert!(change < 0.0, "{name}: 'On' raised the centre velocity ({off} -> {on})");
        assert!(
            (change - predicted).abs() < 0.0025,
            "{name}: change of the centre velocity by the subgrid model {change} vs closed form {predicted}"
        );
    }
}

/// A 2D or 3D channel at `tau - 1/2` = 0.0025 (cell Reynolds number 60) or 0.025 (6), with the given subgrid choice.
fn checked_channel(dim3: bool, re_cell: f64, sub: Value) -> Project {
    let mut p = channel(dim3, re_cell, 0.5);
    set_attr(&mut p, "cfd_domain", "subgrid", sub);
    p
}

fn warns_unstable_without_model(p: &Project) -> bool {
    validate(p).iter().any(|i| !i.error && i.msg.contains("Subgrid model is off and the relaxation time"))
}

#[test]
fn subgrid_off_warns_near_tau_half() {
    for dim3 in [false, true] {
        let what = if dim3 { "3D" } else { "2D" };
        // tau = 0.5025 < 0.505: Off warns, Automatic and On do not
        assert!(warns_unstable_without_model(&checked_channel(dim3, 60.0, ch("Off"))), "{what}: no warning for Off at tau = 0.5025");
        assert!(!warns_unstable_without_model(&checked_channel(dim3, 60.0, ch("Automatic"))), "{what}: warning for Automatic");
        assert!(!warns_unstable_without_model(&checked_channel(dim3, 60.0, ch("On"))), "{what}: warning for On");
        // tau = 0.525: Off is fine
        assert!(!warns_unstable_without_model(&checked_channel(dim3, 6.0, ch("Off"))), "{what}: warning for Off at tau = 0.525");
    }
}
