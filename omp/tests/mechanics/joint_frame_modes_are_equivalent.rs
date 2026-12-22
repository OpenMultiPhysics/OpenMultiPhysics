//! Reference-frame equivalence of all 33 mechanical joint and link component kinds that expose
//! placement or orientation frame modes (`loc_mode`, `axis_mode`, or `pt_mode`).
//!
//! Reference: Euclidean rigid-body frame invariance (kinematic identity). Two rigid bodies A and B
//! start at distinct world positions `p_A`, `p_B` with distinct non-trivial 3D Cardan Z-Y-X
//! orientations `R_A = R_z(ψ_A) R_y(θ_A) R_x(φ_A)` and `R_B = R_z(ψ_B) R_y(θ_B) R_x(φ_B)`
//! (`[25°, -15°, 40°]` and `[-30°, 20°, -35°]`), distinct anisotropic inertia tensors, gravity, and
//! a 3D external force and moment on body A so every constrained and free DOF is loaded in 3D.
//! Expressing the identical world-space anchor point `p_W` and unit axis `u_W` in body A's or body
//! B's local frame via the exact inverse rigid transform
//!   `offset_i = R_i^T (p_W - p_i)`,   `u_i = R_i^T u_W`   (i ∈ {A, B})
//! must assemble the identical physical joint and produce identical motion and reaction histories
//! across all supported modes:
//! * Location + axis kinds (24 kinds, plus `revolute` and `prismatic` with active limits = 26
//!   cases): `loc_mode` ∈ {`Absolute`, `Relative to A`, `Relative to B`, `Auto (between parts)`}
//!   and `axis_mode` ∈ {`Absolute`, `In A frame`, `In B frame`}, including cross-body combinations
//!   (`Relative to A` + `In B frame`, `Relative to B` + `In A frame`).
//! * Location-only kinds (3 kinds: `spherical`, `fixed_joint`, `align`): all 4 `loc_mode` values.
//! * Two-point kinds (6 kinds: `distance`, `tsda`, `lin_actuator`, `hydraulic_actuator`, `rev_sph`,
//!   `rev_trans`): `pt_mode` = `Relative to parts` vs `Absolute` for off-origin anchors (exercising
//!   both rotated local offsets), and `Part origins` vs `Absolute` for body-origin anchors.
//!
//! Tolerances (fixed stepping `SteppingMode::Fixed`, `dt = 1 ms`, `t_end = 0.05 s`; HHT `dt = 0.2 ms`,
//! `t_end = 0.01 s` for stiff bearing laws):
//! * Start (`t = 0`): `1e-9` relative with the same channel-scale floor for near-zero channels (IEEE-754
//!   quaternion round-trip roundoff `~1e-16 m` scaled by bushing stiffness `5e4 N/m` gives `~5e-12 N`).
//! * Over the run (`t > 0` through `t_end`): `1e-6` relative with a floor of `1e-3` of the channel scale (accounts
//!   for `O(1e-7)` finite-difference load-Jacobian sensitivity on elastic bushings over 50 steps;
//!   algebraic joints agree to `< 1e-8`).

use crate::common::*;
use omp::model::{LinearSolver, SteppingMode};
use std::collections::{HashMap, HashSet};

const POS_A: [f64; 3] = [0.15, -0.25, 0.40];
const ROT_A_DEG: [f64; 3] = [25.0, -15.0, 40.0];
const POS_B: [f64; 3] = [-0.35, 0.45, -0.10];
const ROT_B_DEG: [f64; 3] = [-30.0, 20.0, -35.0];

/// Midpoint of `POS_A` and `POS_B`: off-origin for both A (`[-0.25, 0.35, -0.25]`) and B
/// (`[0.25, -0.35, 0.25]`), and matches `Auto (between parts)` when both bodies have zero half-extents.
const J_POS: [f64; 3] = [-0.10, 0.10, 0.15];
const J_AXIS_RAW: [f64; 3] = [0.3, -0.5, 0.8];

/// Off-origin world anchor points for two-point connectors (non-zero 3D offsets from both body origins).
const PA_WORLD: [f64; 3] = [0.28, -0.14, 0.52];
const PB_WORLD: [f64; 3] = [-0.20, 0.31, 0.08];

const START_TOL: f64 = 1e-9;
const RUN_TOL: f64 = 1e-6;
// ---- Independent 3D rotation math (Cardan Z-Y-X: R = R_z(yaw) * R_y(pitch) * R_x(roll)) ----

fn euler_rot_mat(deg: [f64; 3]) -> [[f64; 3]; 3] {
    let (sx, cx) = deg[0].to_radians().sin_cos();
    let (sy, cy) = deg[1].to_radians().sin_cos();
    let (sz, cz) = deg[2].to_radians().sin_cos();
    [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
}

fn mat_t_mul_v(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[1][0] * v[1] + r[2][0] * v[2],
        r[0][1] * v[0] + r[1][1] * v[1] + r[2][1] * v[2],
        r[0][2] * v[0] + r[1][2] * v[1] + r[2][2] * v[2],
    ]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit3(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

/// Initial velocity and angular velocity of body A for pure spin `omega_mag` about `axis_w`
/// passing through `J_POS`, so the coincident joint point starts with zero relative translation velocity.
fn pure_spin_about_joint(omega_mag: f64, axis_w: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let w = scale3(axis_w, omega_mag);
    let v = cross3(w, sub3(POS_A, J_POS));
    (v, w)
}

#[derive(Clone)]
struct ModelCfg {
    kind: &'static str,
    iface_a: &'static str,
    iface_b: &'static str,
    extra: Vec<(&'static str, Value)>,
    solver: Option<LinearSolver>,
    integrator: Integrator,
    spin_a: Option<f64>,
    driveline: bool,
    dt: f64,
    t_end: f64,
    out_dt: f64,
    /// Channels mathematically singular (`0/0` or `1/0`) at exact concentric assembly (`t = 0`);
    /// still checked strictly at every `t > 0` sample.
    skip_t0_channels: &'static [&'static str],
}

impl ModelCfg {
    fn standard(kind: &'static str) -> Self {
        Self {
            kind,
            iface_a: "A",
            iface_b: "B",
            extra: vec![],
            solver: None,
            integrator: Integrator::EulerImplicitLinearized,
            spin_a: None,
            driveline: false,
            dt: 1e-3,
            t_end: 0.05,
            out_dt: 5e-3,
            skip_t0_channels: &[],
        }
    }
}

fn build_model(cfg: &ModelCfg, frame_params: &[(&str, Value)]) -> Project {
    let axis_w = unit3(J_AXIS_RAW);
    let (vel_a, angvel_a) = match cfg.spin_a {
        Some(w) => pure_spin_about_joint(w, axis_w),
        None => ([0.0; 3], [0.0; 3]),
    };

    let mut bld = B::new(&format!("frame_equiv_{}", cfg.kind), "");
    let ba = bld.add(
        "body",
        "BodyA",
        0.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(2.0)),
            ("inertia", v3(0.03, 0.05, 0.07)),
            ("pos", v3(POS_A[0], POS_A[1], POS_A[2])),
            ("rot", v3(ROT_A_DEG[0], ROT_A_DEG[1], ROT_A_DEG[2])),
            ("vel", v3(vel_a[0], vel_a[1], vel_a[2])),
            ("angvel", v3(angvel_a[0], angvel_a[1], angvel_a[2])),
        ],
    );
    let bb = bld.add(
        "body",
        "BodyB",
        300.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(3.5)),
            ("inertia", v3(0.08, 0.04, 0.06)),
            ("pos", v3(POS_B[0], POS_B[1], POS_B[2])),
            ("rot", v3(ROT_B_DEG[0], ROT_B_DEG[1], ROT_B_DEG[2])),
        ],
    );
    // Clear auto-attached default box geometry so both bodies have zero bounding-box half-extents;
    // then `Auto (between parts)` resolves deterministically to the exact midpoint `J_POS`.
    for id in [ba, bb] {
        if let Some(c) = bld.p.comp_mut(id) {
            c.geom = None;
        }
    }
    bld.p.geometries.clear();

    let mut jparams: Vec<(&str, Value)> = cfg.extra.clone();
    jparams.extend(frame_params.iter().cloned());
    let j = bld.add(cfg.kind, "Joint", 150.0, 0.0, &jparams);

    let lf = bld.add(
        "force",
        "LoadF",
        0.0,
        120.0,
        &[
            ("type", ch("Force")),
            ("dir", v3(12.0, -7.0, 5.0)),
            ("point", v3(POS_A[0], POS_A[1], POS_A[2])),
            ("local", b(false)),
            ("fn", f(FnSpec::Const { v: 1.0 })),
        ],
    );
    let lm = bld.add(
        "force",
        "LoadM",
        0.0,
        -120.0,
        &[("type", ch("Moment")), ("dir", v3(1.8, -2.4, 1.3)), ("local", b(false)), ("fn", f(FnSpec::Const { v: 1.0 }))],
    );

    bld.con(j, cfg.iface_a, ba, "frame");
    bld.con(j, cfg.iface_b, bb, "frame");
    bld.con(lf, "to", ba, "frame");
    bld.con(lm, "to", ba, "frame");

    if cfg.driveline {
        let (s1_iface, s2_iface, tq) = if cfg.kind == "motor_driveline" {
            ("rotor shaft", "stator shaft", 4.0)
        } else {
            ("slider shaft", "guide shaft", 15.0)
        };
        let sa = bld.add("shaft", "ShA", 100.0, -120.0, &[("inertia", n(0.01))]);
        let sb = bld.add("shaft", "ShB", 200.0, -120.0, &[("inertia", n(0.01))]);
        let drv = bld.add("torque_source", "Drive", 150.0, -220.0, &[("torque", f(FnSpec::Const { v: tq }))]);
        bld.con(j, s1_iface, sa, "shaft");
        bld.con(j, s2_iface, sb, "shaft");
        bld.con(drv, "out", sa, "shaft");
        bld.con(drv, "stator", sb, "shaft");
    }

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.integrator = cfg.integrator;
    p.study.solver = cfg.solver;
    p.study.gravity = [0.0, 0.0, -9.81];
    p.study.dt = cfg.dt;
    p.study.t_end = cfg.t_end;
    p.study.out_dt = cfg.out_dt;
    p.study.max_iters = 30;
    if matches!(cfg.integrator, Integrator::EulerImplicit | Integrator::Hht) {
        p.study.tol = 1e-10;
    }
    p
}

/// Asserts that `base` actually transmits a non-trivial 3D load across the joint (prevents
/// vacuous agreement of an unloaded or disconnected mechanism).
///
/// Checks both angular acceleration (nonzero whenever the joint transmits a moment or an
/// off-origin force) and horizontal linear acceleration `a_x, a_y` (orthogonal to gravity
/// `[0, 0, -9.81]`, so nonzero even when a pure central-force two-point link attaches at BodyB's
/// center of mass and exerts zero torque).
fn assert_nontrivial_load(r: &CaseResult, label: &str) {
    let mut max_alpha = 0.0f64;
    let mut max_horiz_a = 0.0f64;
    for (ch, vals) in r.channels.iter().zip(&r.data) {
        if ch.comp == "BodyB" && ch.name.starts_with("angular acceleration ") {
            for &v in vals {
                assert!(v.is_finite(), "{label}: non-finite BodyB {}", ch.name);
                max_alpha = max_alpha.max(v.abs());
            }
        }
        if ch.comp == "BodyB" && matches!(ch.name.as_str(), "acceleration x" | "acceleration y") {
            for &v in vals {
                assert!(v.is_finite(), "{label}: non-finite BodyB {}", ch.name);
                max_horiz_a = max_horiz_a.max(v.abs());
            }
        }
    }
    assert!(
        max_alpha > 1.0 || max_horiz_a > 0.5,
        "{label}: BodyB experienced negligible acceleration (|α|={max_alpha:.3e} rad/s², |a_xy|={max_horiz_a:.3e} m/s²); load did not transmit"
    );
}

/// Checks every physics channel (excluding wall-clock `Solver` diagnostics) of `cmp` against `base`:
/// `START_TOL` (1e-9 relative) at `t = 0`, and `RUN_TOL` (1e-6 relative) for all `t > 0`, both against the channel scale
/// `max(|baseline|, floor)` with `floor = clamp(1e-3 * range, 1e-3, 1)`.
fn assert_results_equivalent(base: &CaseResult, cmp: &CaseResult, label: &str, skip_t0: &[&str]) {
    assert_eq!(base.time.len(), cmp.time.len(), "{label}: sample count mismatch");
    assert!(base.time.len() >= 3, "{label}: too few time samples ({})", base.time.len());
    assert_eq!(base.channels.len(), cmp.channels.len(), "{label}: channel count mismatch");

    let mut worst_err = 0.0_f64; // largest error / tolerance over all channels and samples (1 = at the limit)
    for (ci, (cb, cc)) in base.channels.iter().zip(&cmp.channels).enumerate() {
        assert_eq!((&cb.comp, &cb.name), (&cc.comp, &cc.name), "{label}: channel {ci} name mismatch");
        if cb.comp == "Solver" {
            continue;
        }
        let vb = &base.data[ci];
        let vc = &cmp.data[ci];
        assert_eq!(vb.len(), vc.len(), "{label}: {}:{} length mismatch", cb.comp, cb.name);

        let skip_start = cb.comp == "Joint" && skip_t0.contains(&cb.name.as_str());
        // Error scale of this channel: the sample itself, but not less than a thousandth of the channel's range over
        // the run, with the floor limited to [1e-3, 1] (so a channel of micrometre size is compared at its own scale
        // instead of against the former absolute floor of 1, and no channel is ever compared more loosely than before).
        // The lower limit is the roundoff level of the channels that are second finite differences of positions:
        // eps * |x| / dt^2 = 2.2e-16 / (1e-3)^2 = 2e-10 for the 1 ms steps, so with the relative tolerance of 1e-6 the
        // difference allowed on a channel that is zero in exact arithmetic (the angular acceleration of a motor at
        // constant speed, range 1.3e-6) is 1e-9, five times the roundoff and 250 times the measured difference (4e-12).
        let range = vb.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let floor = (1.0e-3 * range).clamp(1.0e-3, 1.0);
        for (ri, (&eb, &gc)) in vb.iter().zip(vc).enumerate() {
            if ri == 0 && skip_start {
                continue;
            }
            let tol = if ri == 0 { START_TOL } else { RUN_TOL };
            // At t = 0 a channel that is zero in exact arithmetic (the forces and the eccentricity of a bearing at its
            // concentric start) carries the round-off of the rigid transform that expresses the anchor in the frame of A
            // or B, about 1e-16 m times the stiffness of the law (a bearing force of 7e-10 N in a run whose force
            // reaches 400 N, an eccentricity ratio of 2.6e-12 in a run that reaches 0.4), so the floor of the error
            // scale is 1e-2 of the channel range there (1e-11 of the range after the tolerance of 1e-9; 6e-12 observed
            // at most over all rows) and has no upper limit.
            let denom = if ri == 0 { eb.abs().max((1.0e-2 * range).max(1.0e-3)) } else { eb.abs().max(floor) };
            let err = (gc - eb).abs() / denom;
            if gc.is_finite() && eb.is_finite() {
                worst_err = worst_err.max(err / tol);
            }
            if !(gc.is_finite() && eb.is_finite() && err <= tol) {
                let tag = format!("equiv_fail_{}_{}_{}", label.replace(' ', "_"), cb.comp, cb.name.replace(' ', "_"));
                crate::common::measure(&tag, err, tol);
            }
            assert!(
                gc.is_finite() && eb.is_finite() && err <= tol,
                "{label}: {}:{} at t = {:.4} s (row {ri}): got = {gc:.12e}, baseline = {eb:.12e}, norm_err = {err:.3e} > {tol:.1e}",
                cb.comp,
                cb.name,
                base.time[ri],
            );
        }
    }
    crate::common::measure(&format!("equiv_worst_{}", label.replace(' ', "_")), worst_err, 1.0);
}

fn loc_axis_cases() -> Vec<(&'static str, ModelCfg)> {
    let mut v = vec![
        ("revolute", ModelCfg::standard("revolute")),
        (
            "revolute (limits)",
            ModelCfg {
                extra: vec![("limits", b(true)), ("lim_min", n(-0.02)), ("lim_max", n(0.02))],
                ..ModelCfg::standard("revolute")
            },
        ),
        ("prismatic", ModelCfg::standard("prismatic")),
        (
            "prismatic (limits)",
            ModelCfg {
                extra: vec![("limits", b(true)), ("lim_min", n(-0.005)), ("lim_max", n(0.005))],
                ..ModelCfg::standard("prismatic")
            },
        ),
        ("cylindrical", ModelCfg::standard("cylindrical")),
        (
            "universal",
            ModelCfg { extra: vec![("axis_b", v3(0.2, 0.9, -0.3))], ..ModelCfg::standard("universal") },
        ),
        ("planar", ModelCfg::standard("planar")),
        ("parallel", ModelCfg::standard("parallel")),
        ("orthogonal", ModelCfg::standard("orthogonal")),
        ("distance_z", ModelCfg { extra: vec![("distance", n(0.0))], ..ModelCfg::standard("distance_z") }),
        ("point_line", ModelCfg::standard("point_line")),
        ("point_plane", ModelCfg::standard("point_plane")),
        ("oldham", ModelCfg::standard("oldham")),
        ("rev_prismatic", ModelCfg::standard("rev_prismatic")),
        (
            "generic_joint",
            ModelCfg {
                extra: vec![
                    ("cx", b(true)),
                    ("cy", b(false)),
                    ("cz", b(true)),
                    ("crx", b(true)),
                    ("cry", b(false)),
                    ("crz", b(false)),
                ],
                ..ModelCfg::standard("generic_joint")
            },
        ),
        (
            "joint_brake",
            ModelCfg {
                extra: vec![("tmax", n(5.0)), ("stick", n(1.1)), ("modulation", f(FnSpec::Const { v: 1.0 }))],
                spin_a: Some(5.0),
                ..ModelCfg::standard("joint_brake")
            },
        ),
        (
            "clearance_joint",
            ModelCfg {
                extra: vec![
                    ("clearance", n(0.002)),
                    ("diameter", n(0.02)),
                    ("friction", n(0.1)),
                    ("restitution", n(0.5)),
                ],
                solver: Some(LinearSolver::Psor),
                // At exact concentric start (r = 0), ChLinkLockClearance::UpdateTime aligns marker2
                // along O(1e-16) roundoff eccentricity; checked strictly for all t > 0.
                skip_t0_channels: &["relative rotation z (joint frame)"],
                ..ModelCfg::standard("clearance_joint")
            },
        ),
        (
            "rsda",
            ModelCfg {
                extra: vec![
                    ("k", n(50.0)),
                    ("c", n(1.0)),
                    ("angle0", n(0.2)),
                    ("torque", f(FnSpec::Const { v: 3.0 })),
                ],
                ..ModelCfg::standard("rsda")
            },
        ),
        (
            "bushing",
            ModelCfg {
                extra: vec![
                    ("kt", v3(1e4, 2e4, 5e4)),
                    ("ct", v3(50.0, 100.0, 150.0)),
                    ("kr", v3(5e2, 1e3, 2e3)),
                    ("cr", v3(1.0, 2.0, 3.0)),
                ],
                ..ModelCfg::standard("bushing")
            },
        ),
        ("screw", ModelCfg { extra: vec![("pitch", n(0.05))], ..ModelCfg::standard("screw") }),
        (
            "motor_rot",
            ModelCfg {
                iface_a: "rotor",
                iface_b: "stator",
                extra: vec![
                    ("mode", ch("Speed")),
                    ("fn", f(FnSpec::Const { v: 3.0 })),
                    ("guide", ch("Revolute")),
                ],
                ..ModelCfg::standard("motor_rot")
            },
        ),
        (
            "motor_lin",
            ModelCfg {
                iface_a: "slider",
                iface_b: "guide",
                extra: vec![
                    ("mode", ch("Speed")),
                    ("fn", f(FnSpec::Const { v: 0.5 })),
                    ("guide", ch("Prismatic")),
                ],
                ..ModelCfg::standard("motor_lin")
            },
        ),
        (
            "motor_driveline",
            ModelCfg {
                iface_a: "rotor",
                iface_b: "stator",
                driveline: true,
                ..ModelCfg::standard("motor_driveline")
            },
        ),
        (
            "motor_driveline_lin",
            ModelCfg {
                iface_a: "slider",
                iface_b: "guide",
                driveline: true,
                ..ModelCfg::standard("motor_driveline_lin")
            },
        ),
        (
            "bearing_rolling",
            ModelCfg {
                // Realistic CN radial internal clearance (20 µm) avoids the zero-clearance δ = ±1e-16
                // step discontinuity at t = 0 while loading into Hertzian contact within the first step.
                extra: vec![("clearance", n(20e-6))],
                integrator: Integrator::Hht,
                spin_a: Some(50.0),
                dt: 2e-4,
                t_end: 0.01,
                out_dt: 2e-3,
                ..ModelCfg::standard("bearing_rolling")
            },
        ),
        (
            "bearing_journal",
            ModelCfg {
                extra: vec![("k_axial", n(1e4)), ("k_tilt", n(1e2))],
                integrator: Integrator::Hht,
                spin_a: Some(100.0),
                dt: 2e-4,
                t_end: 0.01,
                out_dt: 2e-3,
                // At exact concentric start (e = 0), attitude angle atan2(e_y, e_x) and Sommerfeld
                // number ~ 1/W are singular 0/0 and 1/0 ratios; checked strictly for all t > 0.
                skip_t0_channels: &["attitude angle", "Sommerfeld number"],
                ..ModelCfg::standard("bearing_journal")
            },
        ),
    ];
    v.shrink_to_fit();
    v
}

const LOC_ONLY_KINDS: [&str; 3] = ["spherical", "fixed_joint", "align"];

fn two_point_cases() -> Vec<ModelCfg> {
    let axis_w = unit3(J_AXIS_RAW);
    vec![
        ModelCfg::standard("distance"),
        ModelCfg {
            extra: vec![
                ("k", n(500.0)),
                ("c", n(5.0)),
                ("l0", n(0.5)),
                ("force", f(FnSpec::Const { v: 10.0 })),
            ],
            ..ModelCfg::standard("tsda")
        },
        ModelCfg {
            extra: vec![
                ("offset", n(-1.0)),
                ("fn", f(FnSpec::Sine { amp: 0.05, freq: 4.0, phase: 0.0, offset: 0.0 })),
            ],
            ..ModelCfg::standard("lin_actuator")
        },
        ModelCfg {
            extra: vec![("input", f(FnSpec::Const { v: 0.5 }))],
            integrator: Integrator::EulerImplicit,
            ..ModelCfg::standard("hydraulic_actuator")
        },
        ModelCfg { extra: vec![("axis", v3(axis_w[0], axis_w[1], axis_w[2]))], ..ModelCfg::standard("rev_sph") },
        ModelCfg {
            extra: vec![("axis", v3(axis_w[0], axis_w[1], axis_w[2])), ("dir_x", v3(0.8, 0.5, -0.2))],
            ..ModelCfg::standard("rev_trans")
        },
    ]
}

#[test]
fn joint_frame_modes_location_and_axis_are_equivalent() {
    let ra = euler_rot_mat(ROT_A_DEG);
    let rb = euler_rot_mat(ROT_B_DEG);
    let off_a = mat_t_mul_v(&ra, sub3(J_POS, POS_A));
    let off_b = mat_t_mul_v(&rb, sub3(J_POS, POS_B));
    let axis_w = unit3(J_AXIS_RAW);
    let axis_a = mat_t_mul_v(&ra, axis_w);
    let axis_b = mat_t_mul_v(&rb, axis_w);

    let baseline_params = [
        ("loc_mode", ch("Absolute")),
        ("pos", v3(J_POS[0], J_POS[1], J_POS[2])),
        ("axis_mode", ch("Absolute")),
        ("axis", v3(axis_w[0], axis_w[1], axis_w[2])),
    ];
    let mode_variants: [(&str, Vec<(&str, Value)>); 7] = [
        (
            "Relative to A / Absolute",
            vec![
                ("loc_mode", ch("Relative to A")),
                ("offset", v3(off_a[0], off_a[1], off_a[2])),
                ("axis_mode", ch("Absolute")),
                ("axis", v3(axis_w[0], axis_w[1], axis_w[2])),
            ],
        ),
        (
            "Relative to B / Absolute",
            vec![
                ("loc_mode", ch("Relative to B")),
                ("offset", v3(off_b[0], off_b[1], off_b[2])),
                ("axis_mode", ch("Absolute")),
                ("axis", v3(axis_w[0], axis_w[1], axis_w[2])),
            ],
        ),
        (
            "Auto (between parts) / Absolute",
            vec![
                ("loc_mode", ch("Auto (between parts)")),
                ("axis_mode", ch("Absolute")),
                ("axis", v3(axis_w[0], axis_w[1], axis_w[2])),
            ],
        ),
        (
            "Absolute / In A frame",
            vec![
                ("loc_mode", ch("Absolute")),
                ("pos", v3(J_POS[0], J_POS[1], J_POS[2])),
                ("axis_mode", ch("In A frame")),
                ("axis", v3(axis_a[0], axis_a[1], axis_a[2])),
            ],
        ),
        (
            "Absolute / In B frame",
            vec![
                ("loc_mode", ch("Absolute")),
                ("pos", v3(J_POS[0], J_POS[1], J_POS[2])),
                ("axis_mode", ch("In B frame")),
                ("axis", v3(axis_b[0], axis_b[1], axis_b[2])),
            ],
        ),
        (
            "Relative to A / In B frame",
            vec![
                ("loc_mode", ch("Relative to A")),
                ("offset", v3(off_a[0], off_a[1], off_a[2])),
                ("axis_mode", ch("In B frame")),
                ("axis", v3(axis_b[0], axis_b[1], axis_b[2])),
            ],
        ),
        (
            "Relative to B / In A frame",
            vec![
                ("loc_mode", ch("Relative to B")),
                ("offset", v3(off_b[0], off_b[1], off_b[2])),
                ("axis_mode", ch("In A frame")),
                ("axis", v3(axis_a[0], axis_a[1], axis_a[2])),
            ],
        ),
    ];

    for (label, cfg) in loc_axis_cases() {
        let base = run(&build_model(&cfg, &baseline_params), 0);
        assert_nontrivial_load(&base, label);
        for (mname, mparams) in &mode_variants {
            let cmp = run(&build_model(&cfg, mparams), 0);
            assert_results_equivalent(&base, &cmp, &format!("{label} [{mname}]"), cfg.skip_t0_channels);
        }
    }
}

#[test]
fn joint_frame_modes_location_only_are_equivalent() {
    let ra = euler_rot_mat(ROT_A_DEG);
    let rb = euler_rot_mat(ROT_B_DEG);
    let off_a = mat_t_mul_v(&ra, sub3(J_POS, POS_A));
    let off_b = mat_t_mul_v(&rb, sub3(J_POS, POS_B));

    let baseline_params = [("loc_mode", ch("Absolute")), ("pos", v3(J_POS[0], J_POS[1], J_POS[2]))];
    let mode_variants: [(&str, Vec<(&str, Value)>); 3] = [
        ("Relative to A", vec![("loc_mode", ch("Relative to A")), ("offset", v3(off_a[0], off_a[1], off_a[2]))]),
        ("Relative to B", vec![("loc_mode", ch("Relative to B")), ("offset", v3(off_b[0], off_b[1], off_b[2]))]),
        ("Auto (between parts)", vec![("loc_mode", ch("Auto (between parts)"))]),
    ];

    for kind in LOC_ONLY_KINDS {
        let cfg = ModelCfg::standard(kind);
        let base = run(&build_model(&cfg, &baseline_params), 0);
        assert_nontrivial_load(&base, kind);
        for (mname, mparams) in &mode_variants {
            let cmp = run(&build_model(&cfg, mparams), 0);
            assert_results_equivalent(&base, &cmp, &format!("{kind} [{mname}]"), cfg.skip_t0_channels);
        }
    }
}

#[test]
fn joint_frame_modes_two_point_are_equivalent() {
    let ra = euler_rot_mat(ROT_A_DEG);
    let rb = euler_rot_mat(ROT_B_DEG);
    let pa_local = mat_t_mul_v(&ra, sub3(PA_WORLD, POS_A));
    let pb_local = mat_t_mul_v(&rb, sub3(PB_WORLD, POS_B));

    let off_abs = [
        ("pt_mode", ch("Absolute")),
        ("pa", v3(PA_WORLD[0], PA_WORLD[1], PA_WORLD[2])),
        ("pb", v3(PB_WORLD[0], PB_WORLD[1], PB_WORLD[2])),
    ];
    let off_rel = [
        ("pt_mode", ch("Relative to parts")),
        ("pa", v3(pa_local[0], pa_local[1], pa_local[2])),
        ("pb", v3(pb_local[0], pb_local[1], pb_local[2])),
    ];
    let orig_abs = [
        ("pt_mode", ch("Absolute")),
        ("pa", v3(POS_A[0], POS_A[1], POS_A[2])),
        ("pb", v3(POS_B[0], POS_B[1], POS_B[2])),
    ];
    let orig_mode = [("pt_mode", ch("Part origins"))];
    let orig_rel_zero = [
        ("pt_mode", ch("Relative to parts")),
        ("pa", v3(0.0, 0.0, 0.0)),
        ("pb", v3(0.0, 0.0, 0.0)),
    ];

    for cfg in two_point_cases() {
        let kind = cfg.kind;
        // 1. Non-zero off-origin anchor points: exercises both body-A and body-B rotations.
        let base_off = run(&build_model(&cfg, &off_abs), 0);
        assert_nontrivial_load(&base_off, &format!("{kind} (off-origin)"));
        let cmp_rel = run(&build_model(&cfg, &off_rel), 0);
        assert_results_equivalent(&base_off, &cmp_rel, &format!("{kind} [Relative to parts]"), cfg.skip_t0_channels);

        // 2. Body-origin anchor points: exercises `Part origins` and zero-offset `Relative to parts`.
        let base_orig = run(&build_model(&cfg, &orig_abs), 0);
        assert_nontrivial_load(&base_orig, &format!("{kind} (part-origins)"));
        let cmp_orig = run(&build_model(&cfg, &orig_mode), 0);
        assert_results_equivalent(&base_orig, &cmp_orig, &format!("{kind} [Part origins]"), cfg.skip_t0_channels);
        let cmp_zero = run(&build_model(&cfg, &orig_rel_zero), 0);
        assert_results_equivalent(
            &base_orig,
            &cmp_zero,
            &format!("{kind} [Relative to parts (zero)]"),
            cfg.skip_t0_channels,
        );
    }
}

#[test]
fn joint_frame_modes_cover_every_library_kind() {
    let mut covered: HashSet<&'static str> = HashSet::new();
    for (_, cfg) in loc_axis_cases() {
        covered.insert(cfg.kind);
    }
    for kind in LOC_ONLY_KINDS {
        covered.insert(kind);
    }
    for cfg in two_point_cases() {
        covered.insert(cfg.kind);
    }
    assert_eq!(covered.len(), 33, "expected 33 distinct joint/link kinds with frame modes");

    for def in omp::library::library() {
        let has_frame_mode = def.param("loc_mode").is_some()
            || def.param("axis_mode").is_some()
            || def.param("pt_mode").is_some();
        if has_frame_mode {
            assert!(
                covered.contains(def.kind),
                "component '{}' defines loc_mode/axis_mode/pt_mode in the library but is missing from joint_frame_modes_are_equivalent",
                def.kind
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// One row per (kind, key, option)
//
// Every row builds the joint of `kind` with `key = option` (the numbers that describe the same physical joint in that
// mode) and compares the whole run with the reference joint of the same kind, given in the default placement: location
// `Auto (between parts)` (the midpoint `J_POS`, as both bodies have no extent) and axis `Absolute`. The identity is the
// frame invariance described at the top: the option's reading of its numbers (body-A frame, body-B frame, world) is
// right exactly when the run agrees with the reference to the tolerances above.
//
// Rows with `sensitive = true` also run the "misread" joint, which carries the same numbers but in the `Absolute` mode
// (for `Absolute` itself: the anchor moved by 0.25 m in each coordinate), and require that it differs from the
// reference by more than 1e-3 of the channel scale (1000 times the tolerance of the identity). That excludes the
// vacuous agreement of a joint whose result does not depend on the placement. Rows skip it when the joint does
// not depend on the quantity (torque-only links, rotation-only constraints) or when the misread joint makes the run
// diverge (the location of `bearing_journal`). The misread runs were checked with single
// runs of the same models (final values of all channels): the misread joints deviate by 5e-3 to 240 times the channel
// scale (bearings, bushing, clearance and the driveline motors included; a misplaced `bearing_journal` anchor gives
// non-finite channels), except for the location of `align`, `orthogonal`, `rsda` and `motor_lin`, whose results do not
// depend on it.
// ---------------------------------------------------------------------------------------------------------------------

/// `(kind, key, option, sensitive)`.
type FrameRow = (&'static str, &'static str, &'static str, bool);

const LOC_MODE_ROWS: &[FrameRow] = &[
    ("align", "loc_mode", "Relative to A", false),
    ("align", "loc_mode", "Relative to B", false),
    ("bearing_journal", "loc_mode", "Relative to A", false),
    ("bearing_journal", "loc_mode", "Relative to B", false),
    ("bearing_rolling", "loc_mode", "Relative to A", true),
    ("bearing_rolling", "loc_mode", "Relative to B", true),
    ("bushing", "loc_mode", "Relative to B", true),
    ("clearance_joint", "loc_mode", "Absolute", true),
    ("clearance_joint", "loc_mode", "Relative to A", true),
    ("clearance_joint", "loc_mode", "Relative to B", true),
    ("cylindrical", "loc_mode", "Relative to A", true),
    ("cylindrical", "loc_mode", "Relative to B", true),
    ("distance_z", "loc_mode", "Relative to A", true),
    ("distance_z", "loc_mode", "Relative to B", true),
    ("fixed_joint", "loc_mode", "Relative to B", true),
    ("generic_joint", "loc_mode", "Relative to A", true),
    ("generic_joint", "loc_mode", "Relative to B", true),
    ("joint_brake", "loc_mode", "Absolute", true),
    ("joint_brake", "loc_mode", "Relative to A", true),
    ("joint_brake", "loc_mode", "Relative to B", true),
    ("motor_driveline", "loc_mode", "Relative to A", true),
    ("motor_driveline", "loc_mode", "Relative to B", true),
    ("motor_driveline_lin", "loc_mode", "Relative to A", true),
    ("motor_driveline_lin", "loc_mode", "Relative to B", true),
    ("motor_lin", "loc_mode", "Relative to A", false),
    ("motor_lin", "loc_mode", "Relative to B", false),
    ("motor_rot", "loc_mode", "Relative to B", true),
    ("oldham", "loc_mode", "Relative to A", true),
    ("oldham", "loc_mode", "Relative to B", true),
    ("orthogonal", "loc_mode", "Absolute", false),
    ("orthogonal", "loc_mode", "Relative to A", false),
    ("orthogonal", "loc_mode", "Relative to B", false),
    ("parallel", "loc_mode", "Relative to A", true),
    ("parallel", "loc_mode", "Relative to B", true),
    ("planar", "loc_mode", "Relative to A", true),
    ("planar", "loc_mode", "Relative to B", true),
    ("point_line", "loc_mode", "Relative to A", true),
    ("point_line", "loc_mode", "Relative to B", true),
    ("point_plane", "loc_mode", "Relative to A", true),
    ("point_plane", "loc_mode", "Relative to B", true),
    ("prismatic", "loc_mode", "Relative to B", true),
    ("rev_prismatic", "loc_mode", "Relative to A", true),
    ("rev_prismatic", "loc_mode", "Relative to B", true),
    ("revolute", "loc_mode", "Relative to B", true),
    ("rsda", "loc_mode", "Relative to A", false),
    ("rsda", "loc_mode", "Relative to B", false),
    ("screw", "loc_mode", "Absolute", true),
    ("screw", "loc_mode", "Relative to A", true),
    ("screw", "loc_mode", "Relative to B", true),
    ("spherical", "loc_mode", "Relative to A", true),
    ("universal", "loc_mode", "Relative to A", true),
    ("universal", "loc_mode", "Relative to B", true),
];

const AXIS_MODE_ROWS: &[FrameRow] = &[
    ("bearing_journal", "axis_mode", "In A frame", true),
    ("bearing_journal", "axis_mode", "In B frame", true),
    ("bearing_rolling", "axis_mode", "In A frame", true),
    ("bearing_rolling", "axis_mode", "In B frame", true),
    ("bushing", "axis_mode", "In A frame", true),
    ("bushing", "axis_mode", "In B frame", true),
    ("clearance_joint", "axis_mode", "In A frame", true),
    ("clearance_joint", "axis_mode", "In B frame", true),
    ("cylindrical", "axis_mode", "In A frame", true),
    ("cylindrical", "axis_mode", "In B frame", true),
    ("distance_z", "axis_mode", "In A frame", true),
    ("distance_z", "axis_mode", "In B frame", true),
    ("generic_joint", "axis_mode", "In A frame", true),
    ("generic_joint", "axis_mode", "In B frame", true),
    ("joint_brake", "axis_mode", "In A frame", true),
    ("joint_brake", "axis_mode", "In B frame", true),
    ("motor_driveline", "axis_mode", "In A frame", true),
    ("motor_driveline", "axis_mode", "In B frame", true),
    ("motor_driveline_lin", "axis_mode", "In A frame", true),
    ("motor_driveline_lin", "axis_mode", "In B frame", true),
    ("motor_lin", "axis_mode", "In A frame", true),
    ("motor_lin", "axis_mode", "In B frame", true),
    ("motor_rot", "axis_mode", "In A frame", true),
    ("oldham", "axis_mode", "In A frame", true),
    ("oldham", "axis_mode", "In B frame", true),
    ("orthogonal", "axis_mode", "In A frame", true),
    ("orthogonal", "axis_mode", "In B frame", true),
    ("parallel", "axis_mode", "In A frame", true),
    ("parallel", "axis_mode", "In B frame", true),
    ("planar", "axis_mode", "In A frame", true),
    ("planar", "axis_mode", "In B frame", true),
    ("point_line", "axis_mode", "In A frame", true),
    ("point_line", "axis_mode", "In B frame", true),
    ("point_plane", "axis_mode", "In A frame", true),
    ("point_plane", "axis_mode", "In B frame", true),
    ("prismatic", "axis_mode", "In A frame", true),
    ("prismatic", "axis_mode", "In B frame", true),
    ("rev_prismatic", "axis_mode", "In A frame", true),
    ("rev_prismatic", "axis_mode", "In B frame", true),
    ("revolute", "axis_mode", "In A frame", true),
    ("revolute", "axis_mode", "In B frame", true),
    ("rsda", "axis_mode", "In A frame", true),
    ("rsda", "axis_mode", "In B frame", true),
    ("screw", "axis_mode", "In A frame", true),
    ("screw", "axis_mode", "In B frame", true),
    ("universal", "axis_mode", "In A frame", true),
    ("universal", "axis_mode", "In B frame", true),
];

/// Two-point links: `pt_mode` against the same anchors given in the world frame (`Absolute`). `Part origins` anchors the
/// link at the body origins (reference: `Absolute` with `pa = POS_A`, `pb = POS_B`), `Relative to parts` takes the anchors
/// in the body frames (reference: `Absolute` with the world points `PA_WORLD`, `PB_WORLD`).
const PT_MODE_ROWS: &[FrameRow] = &[
    ("distance", "pt_mode", "Part origins", true),
    ("distance", "pt_mode", "Relative to parts", true),
    ("lin_actuator", "pt_mode", "Part origins", true),
    ("lin_actuator", "pt_mode", "Relative to parts", true),
    ("hydraulic_actuator", "pt_mode", "Part origins", true),
    ("hydraulic_actuator", "pt_mode", "Relative to parts", true),
    ("rev_sph", "pt_mode", "Part origins", true),
    ("rev_sph", "pt_mode", "Relative to parts", true),
    ("rev_trans", "pt_mode", "Part origins", true),
    ("rev_trans", "pt_mode", "Relative to parts", true),
    ("tsda", "pt_mode", "Part origins", true),
    ("tsda", "pt_mode", "Relative to parts", true),
];

/// Model configuration of a kind (the plain variant: without limits).
fn cfg_of(kind: &str) -> ModelCfg {
    if let Some((_, c)) = loc_axis_cases().into_iter().find(|(_, c)| c.kind == kind) {
        return c;
    }
    if let Some(k) = LOC_ONLY_KINDS.iter().find(|k| **k == kind) {
        return ModelCfg::standard(*k);
    }
    two_point_cases().into_iter().find(|c| c.kind == kind).unwrap_or_else(|| panic!("no model configuration for {kind}"))
}

fn has_axis_mode(kind: &str) -> bool {
    loc_axis_cases().iter().any(|(_, c)| c.kind == kind)
}

/// World frame geometry of the rows, expressed in the frames of A and B by the exact inverse rigid transform.
struct RowGeom {
    off_a: [f64; 3],
    off_b: [f64; 3],
    axis_w: [f64; 3],
    axis_a: [f64; 3],
    axis_b: [f64; 3],
}

fn row_geom() -> RowGeom {
    let (ra, rb) = (euler_rot_mat(ROT_A_DEG), euler_rot_mat(ROT_B_DEG));
    let axis_w = unit3(J_AXIS_RAW);
    RowGeom {
        off_a: mat_t_mul_v(&ra, sub3(J_POS, POS_A)),
        off_b: mat_t_mul_v(&rb, sub3(J_POS, POS_B)),
        axis_w,
        axis_a: mat_t_mul_v(&ra, axis_w),
        axis_b: mat_t_mul_v(&rb, axis_w),
    }
}

fn vec3v(a: [f64; 3]) -> Value {
    v3(a[0], a[1], a[2])
}

/// Reference joint of a location / axis row: default location (`Auto (between parts)`) and axis `Absolute`.
fn reference_params(kind: &str) -> Vec<(&'static str, Value)> {
    let g = row_geom();
    let mut p = vec![("loc_mode", ch("Auto (between parts)"))];
    if has_axis_mode(kind) {
        p.push(("axis_mode", ch("Absolute")));
        p.push(("axis", vec3v(g.axis_w)));
    }
    p
}

/// The joint of a row: `key = option` with the numbers that put the joint at `J_POS` along `axis_w` in that mode; the other
/// placement key is `Absolute`.
fn row_params<'a>(kind: &str, key: &'a str, option: &'a str) -> Vec<(&'a str, Value)> {
    let g = row_geom();
    let mut p: Vec<(&str, Value)> = vec![];
    if key == "loc_mode" {
        p.push((key, ch(option)));
        match option {
            "Relative to A" => p.push(("offset", vec3v(g.off_a))),
            "Relative to B" => p.push(("offset", vec3v(g.off_b))),
            _ => p.push(("pos", vec3v(J_POS))),
        }
        if has_axis_mode(kind) {
            p.push(("axis_mode", ch("Absolute")));
            p.push(("axis", vec3v(g.axis_w)));
        }
    } else {
        p.push(("loc_mode", ch("Absolute")));
        p.push(("pos", vec3v(J_POS)));
        p.push((key, ch(option)));
        let axis = match option {
            "In A frame" => g.axis_a,
            "In B frame" => g.axis_b,
            _ => g.axis_w,
        };
        p.push(("axis", vec3v(axis)));
    }
    p
}

/// The misread joint of a row: the numbers of `row_params` given as world coordinates (`Absolute` mode); for the
/// `Absolute` location itself the anchor is moved by 0.25 m in each coordinate.
fn misread_params<'a>(kind: &str, key: &'a str, option: &'a str) -> Vec<(&'a str, Value)> {
    let g = row_geom();
    let mut p: Vec<(&str, Value)> = vec![];
    if key == "loc_mode" {
        let pos = match option {
            "Relative to A" => g.off_a,
            "Relative to B" => g.off_b,
            _ => [J_POS[0] + 0.25, J_POS[1] + 0.25, J_POS[2] + 0.25],
        };
        p.push((key, ch("Absolute")));
        p.push(("pos", vec3v(pos)));
        if has_axis_mode(kind) {
            p.push(("axis_mode", ch("Absolute")));
            p.push(("axis", vec3v(g.axis_w)));
        }
    } else {
        let axis = if option == "In A frame" { g.axis_a } else { g.axis_b };
        p.push(("loc_mode", ch("Absolute")));
        p.push(("pos", vec3v(J_POS)));
        p.push((key, ch("Absolute")));
        p.push(("axis", vec3v(axis)));
    }
    p
}

/// Largest deviation of `cmp` from `base` over all physics channels and samples, as a fraction of the channel scale
/// `max(|baseline|, floor)` (floor as in [`assert_results_equivalent`]).
fn max_scaled_deviation(base: &CaseResult, cmp: &CaseResult) -> f64 {
    assert_eq!(base.channels.len(), cmp.channels.len(), "channel count mismatch");
    let mut worst = 0.0_f64;
    for (ci, cb) in base.channels.iter().enumerate() {
        if cb.comp == "Solver" {
            continue;
        }
        let (vb, vc) = (&base.data[ci], &cmp.data[ci]);
        let range = vb.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let floor = (1.0e-3 * range).clamp(1.0e-3, 1.0);
        for (&eb, &gc) in vb.iter().zip(vc) {
            let err = (gc - eb).abs() / eb.abs().max(floor);
            worst = worst.max(if err.is_finite() { err } else { f64::INFINITY });
        }
    }
    worst
}

fn frame_rows(rows: &[FrameRow]) {
    let mut refs: HashMap<&str, CaseResult> = HashMap::new();
    for &(kind, key, option, sensitive) in rows {
        let cfg = cfg_of(kind);
        let reference = refs.entry(kind).or_insert_with(|| {
            let r = run(&build_model(&cfg, &reference_params(kind)), 0);
            assert_nontrivial_load(&r, kind);
            r
        });
        let tag = format!("{kind} [{key} = {option}]");
        let r = run(&build_model(&cfg, &row_params(kind, key, option)), 0);
        assert_results_equivalent(reference, &r, &tag, cfg.skip_t0_channels);
        if sensitive {
            let wrong = run(&build_model(&cfg, &misread_params(kind, key, option)), 0);
            let dev = max_scaled_deviation(reference, &wrong);
            crate::common::measure(&format!("misread {tag}"), dev, 1e-3);
            assert!(
                dev > 1e-3,
                "{tag}: the same numbers read in the Absolute mode give the same run (deviation {dev:.2e}), so the row does not test the option"
            );
        }
    }
}

#[test]
fn joint_loc_mode_rows_agree_with_the_default_placement() {
    frame_rows(LOC_MODE_ROWS);
}

#[test]
fn joint_axis_mode_rows_agree_with_the_absolute_axis() {
    frame_rows(AXIS_MODE_ROWS);
}

#[test]
fn two_point_link_pt_mode_rows_agree_with_world_anchors() {
    let (ra, rb) = (euler_rot_mat(ROT_A_DEG), euler_rot_mat(ROT_B_DEG));
    let pa_local = mat_t_mul_v(&ra, sub3(PA_WORLD, POS_A));
    let pb_local = mat_t_mul_v(&rb, sub3(PB_WORLD, POS_B));
    let mut refs: HashMap<(&str, &str), CaseResult> = HashMap::new();
    for &(kind, key, option, _sensitive) in PT_MODE_ROWS {
        let cfg = cfg_of(kind);
        let origins = option == "Part origins";
        let (pa, pb) = if origins { (POS_A, POS_B) } else { (PA_WORLD, PB_WORLD) };
        let reference = refs.entry((kind, option)).or_insert_with(|| {
            let p = [("pt_mode", ch("Absolute")), ("pa", vec3v(pa)), ("pb", vec3v(pb))];
            let r = run(&build_model(&cfg, &p), 0);
            assert_nontrivial_load(&r, kind);
            r
        });
        let tag = format!("{kind} [{key} = {option}]");
        let row: Vec<(&str, Value)> = if origins {
            vec![(key, ch(option))]
        } else {
            vec![(key, ch(option)), ("pa", vec3v(pa_local)), ("pb", vec3v(pb_local))]
        };
        let r = run(&build_model(&cfg, &row), 0);
        assert_results_equivalent(reference, &r, &tag, cfg.skip_t0_channels);
        // misread: the same numbers as world coordinates (`Relative to parts`), or the anchors moved by 0.25 m (`Part origins`)
        let (ma, mb) = if origins {
            ([pa[0] + 0.25, pa[1] + 0.25, pa[2] + 0.25], [pb[0] + 0.25, pb[1] + 0.25, pb[2] + 0.25])
        } else {
            (pa_local, pb_local)
        };
        let wrong = run(&build_model(&cfg, &[("pt_mode", ch("Absolute")), ("pa", vec3v(ma)), ("pb", vec3v(mb))]), 0);
        let dev = max_scaled_deviation(reference, &wrong);
        crate::common::measure(&format!("misread {tag}"), dev, 1e-3);
        assert!(
            dev > 1e-3,
            "{tag}: the same numbers read in the Absolute mode give the same run (deviation {dev:.2e}), so the row does not test the option"
        );
    }
}
