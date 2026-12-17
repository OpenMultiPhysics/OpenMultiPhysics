//! Cross-solver comparison of OpenMultiPhysics mechanical joints and spring-damper forces against
//! published MSC ADAMS reference trajectories and constraint reactions.
//!
//! Reference provenance:
//! - Solver: MSC ADAMS (as published in the Project Chrono joint validation dataset).
//! - Source: https://github.com/projectchrono/chrono/tree/main/data/testing/joints
//! - Date read: 2026-12-17.
//! - Published performance metrics: none published.
//! - Stored reference data: `omp/tests/cross_solver/data/adams_joints.json` (11 checkpoints per
//!   case at `t = 0.0, 0.5, ..., 5.0 s`, spanning all 5.0 s of simulation).
//!
//! Coverage across all 11 joint/force families (27 sub-cases, including rotated and offset axes):
//! 1. `revolute`: Y-axis at origin and tilted Y=Z axis at `(1, 2, 3)`.
//! 2. `spherical`: origin and offset `(1, 2, 3)` with `-45 deg` X body orientation.
//! 3. `cylindrical`: Z-axis free fall, Y-axis swing, and tilted Y=Z coupled slide-and-swing.
//! 4. `prismatic`: Z-axis fall, tilted Y=Z slide, and Y-axis static equilibrium.
//! 5. `universal`: `+90 deg` X, `+90 deg` Y, and `+90 deg` about `(1, -1, 0) / sqrt(2)`.
//! 6. `distance`: CG constraint, perpendicular offset at `(1, 2, 3)`, and `-90 deg` Z double pendulum.
//! 7. `lin_actuator`: vertical Z ramp (`1 m/s`) and tilted X=Z ramp (`0.5 m/s`) with prismatic guide.
//! 8. `rev_sph`: Z-axis and tilted Y=Z axis at `(1, 2, 3)` (compares body-2 pendulum reactions).
//! 9. `rotspring` (`revolute` + `rsda`): linear rotational spring-damper (`k = 200`, `c = 10`) about Y.
//!    Note: ADAMS `RotSpring_Case02` (nonlinear `k(theta) = 50 + 10|theta|`) is omitted because OMP's
//!    `rsda` component currently supports linear stiffness only.
//! 10. `transpring` (`tsda`, linear law): vertical drop (`k = 10`, `c = 0.5`) and offset (`k = 100`, `c = 5`).
//! 11. `transpringcb` (`tsda`, nonlinear table law): linear tables (Cases 01–02) and nonlinear
//!     `F(d) = 50*d + 10*|d|*d`, `c = 5` (Cases 03–04, including 3D offset and `-90 deg` Z orientation).
//!
//! Discretization and tolerances:
//! All models use `SteppingMode::Fixed`, `Integrator::EulerImplicitLinearized`, `g = 9.80665 m/s^2`,
//! `t_end = 5.0 s`, and `out_dt = 0.01 s`, matching the Chrono joint test setups. Discretization
//! error scales as O(dt) for the first-order linearized implicit Euler stepper (verified by step
//! refinement: halving/refining `dt` from `5e-4` to `1e-4 s` reduces `revolute_case01` position RMS
//! from `8.1e-4` to `1.6e-4 m` and `cylindrical_case03` reaction torque RMS from `0.25` to
//! `0.050 N*m`; refining `dt` from `1e-4` to `1e-5 s` reduces `distance_case02` reaction force RMS
//! from `0.66` to `0.065 N`). For `transpringcb` Cases 03–04, the nonlinear spring table uses 401
//! uniformly spaced knots on `[-4, 4] m` (`h = 0.02 m`), contributing `< 1e-3 N` piecewise-linear
//! interpolation error. Because OMP records `t = 0` prior to the first constraint solve, reaction
//! forces and torques are compared for `t > 0` (`t = 0.5, 1.0, ..., 5.0 s`).

use crate::common::*;
use omp::model::{ContactMethod, MulticoreMode, SteppingMode};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::OnceLock;

const G: f64 = 9.80665;
const SQRT1_2: f64 = std::f64::consts::FRAC_1_SQRT_2;

#[derive(Deserialize)]
struct AdamsDataset {
    case: String,
    solver: String,
    version: String,
    source: String,
    date_read: String,
    performance: String,
    times: Vec<f64>,
    cases: BTreeMap<String, AdamsCaseRef>,
}

#[derive(Deserialize)]
struct AdamsCaseRef {
    pos: Vec<[f64; 3]>,
    vel: Vec<[f64; 3]>,
    quat: Vec<[f64; 4]>,
    avel: Vec<[f64; 3]>,
    rforce: Vec<[f64; 3]>,
    rtorque: Option<Vec<[f64; 3]>>,
    rforce_act: Option<Vec<[f64; 3]>>,
    rtorque_act: Option<Vec<[f64; 3]>>,
}

struct Tols {
    pos: f64,
    vel: f64,
    quat: f64,
    avel: f64,
    rforce: f64,
    rtorque: f64,
}

fn dataset() -> &'static AdamsDataset {
    static DATA: OnceLock<AdamsDataset> = OnceLock::new();
    DATA.get_or_init(|| {
        let d: AdamsDataset =
            serde_json::from_str(include_str!("data/adams_joints.json")).expect("parse adams_joints.json");
        assert_eq!(d.case, "adams_joints");
        assert!(!d.solver.is_empty() && !d.version.is_empty() && !d.source.is_empty());
        assert!(!d.date_read.is_empty() && !d.performance.is_empty());
        d
    })
}

fn configure_study(p: &mut Project, dt: f64) {
    p.study.t_end = 5.0;
    p.study.dt = dt;
    p.study.out_dt = 0.01;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.integrator = Integrator::EulerImplicitLinearized;
    p.study.max_iters = 300;
    p.study.tol = dt * 1e-4;
    p.study.gravity = [0.0, 0.0, -G];
    p.study.solver_qr = true;
    p.study.contact_method = ContactMethod::Smc;
    p.study.multicore = MulticoreMode::Off;
    p.study.threads = 1;
}

fn add_body(
    bld: &mut B,
    name: &str,
    pos: [f64; 3],
    rot_deg: [f64; 3],
    mass: f64,
    inertia: [f64; 3],
    vel: [f64; 3],
) -> u32 {
    bld.add(
        "body",
        name,
        200.0,
        100.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(mass)),
            ("inertia", v3(inertia[0], inertia[1], inertia[2])),
            ("pos", v3(pos[0], pos[1], pos[2])),
            ("rot", v3(rot_deg[0], rot_deg[1], rot_deg[2])),
            ("vel", v3(vel[0], vel[1], vel[2])),
        ],
    )
}

fn sample_indices(r: &CaseResult, times: &[f64]) -> Vec<usize> {
    times
        .iter()
        .map(|&t_ref| {
            let (idx, &t_got) = r
                .time
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (*a - t_ref).abs().total_cmp(&(*b - t_ref).abs()))
                .expect("empty time series");
            assert!(
                (t_got - t_ref).abs() < 1e-6,
                "missing checkpoint t = {t_ref}: nearest sample t = {t_got}"
            );
            idx
        })
        .collect()
}

fn sample_vec3(r: &CaseResult, comp: &str, names: [&str; 3], idxs: &[usize], scale: f64) -> Vec<[f64; 3]> {
    let c0 = channel(r, comp, names[0]);
    let c1 = channel(r, comp, names[1]);
    let c2 = channel(r, comp, names[2]);
    idxs.iter().map(|&i| [scale * c0[i], scale * c1[i], scale * c2[i]]).collect()
}

fn sample_quat(r: &CaseResult, comp: &str, idxs: &[usize]) -> Vec<[f64; 4]> {
    let cw = channel(r, comp, "quaternion w");
    let cx = channel(r, comp, "quaternion x");
    let cy = channel(r, comp, "quaternion y");
    let cz = channel(r, comp, "quaternion z");
    idxs.iter().map(|&i| [cw[i], cx[i], cy[i], cz[i]]).collect()
}

fn rms_vec3(sim: &[[f64; 3]], reference: &[[f64; 3]], start: usize) -> f64 {
    let count = (sim.len() - start) as f64;
    (0..3)
        .map(|k| {
            let ss: f64 = (start..sim.len()).map(|i| (sim[i][k] - reference[i][k]).powi(2)).sum();
            (ss / count).sqrt()
        })
        .fold(0.0, f64::max)
}

fn rms_quat(sim: &[[f64; 4]], reference: &[[f64; 4]]) -> f64 {
    let count = sim.len() as f64;
    (0..4)
        .map(|k| {
            let ss: f64 = (0..sim.len())
                .map(|i| {
                    let dot: f64 = (0..4).map(|j| sim[i][j] * reference[i][j]).sum();
                    let sgn = if dot >= 0.0 { 1.0 } else { -1.0 };
                    (sgn * sim[i][k] - reference[i][k]).powi(2)
                })
                .sum();
            (ss / count).sqrt()
        })
        .fold(0.0, f64::max)
}

fn assert_agrees(case_id: &str, field: &str, rms: f64, tol: f64) {
    assert!(
        rms.is_finite() && rms <= tol,
        "{case_id} {field}: RMS = {rms:.3e} exceeds criterion (agrees with ADAMS within {tol:.2e})"
    );
}

fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [w, x, y, z] = q;
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)]
}

fn qconj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

fn euler_xyz_quat(deg: [f64; 3]) -> [f64; 4] {
    let h = |a: f64| (a.to_radians() * 0.5).sin_cos();
    let (sx, cx) = h(deg[0]);
    let (sy, cy) = h(deg[1]);
    let (sz, cz) = h(deg[2]);
    let qmul = |a: [f64; 4], b: [f64; 4]| {
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    };
    qmul([cz, 0.0, 0.0, sz], qmul([cy, 0.0, sy, 0.0], [cx, sx, 0.0, 0.0]))
}

fn check_kinematics(r: &CaseResult, body: &str, case_id: &str, tols: &Tols) -> Vec<usize> {
    let data = dataset();
    let rf = &data.cases[case_id];
    let idxs = sample_indices(r, &data.times);
    let pos = sample_vec3(r, body, ["position x", "position y", "position z"], &idxs, 1.0);
    let vel = sample_vec3(r, body, ["velocity x", "velocity y", "velocity z"], &idxs, 1.0);
    let quat = sample_quat(r, body, &idxs);
    let avel = sample_vec3(r, body, ["angular velocity x", "angular velocity y", "angular velocity z"], &idxs, 1.0);

    assert_agrees(case_id, "position [m]", rms_vec3(&pos, &rf.pos, 0), tols.pos);
    assert_agrees(case_id, "velocity [m/s]", rms_vec3(&vel, &rf.vel, 0), tols.vel);
    assert_agrees(case_id, "quaternion [-]", rms_quat(&quat, &rf.quat), tols.quat);
    assert_agrees(case_id, "angular velocity [rad/s]", rms_vec3(&avel, &rf.avel, 0), tols.avel);
    idxs
}

fn check_joint_reactions(
    r: &CaseResult,
    joint: &str,
    case_id: &str,
    idxs: &[usize],
    sign: f64,
    rsda_axis: Option<[f64; 3]>,
    tols: &Tols,
) {
    let rf = &dataset().cases[case_id];
    let rforce = sample_vec3(r, joint, ["reaction Fx", "reaction Fy", "reaction Fz"], idxs, sign);
    let mut rtorque = sample_vec3(r, joint, ["reaction Tx", "reaction Ty", "reaction Tz"], idxs, sign);
    if let Some(ax) = rsda_axis {
        let tq = channel(r, "Spring", "torque");
        for (k, &idx) in idxs.iter().enumerate() {
            for j in 0..3 {
                rtorque[k][j] += tq[idx] * ax[j];
            }
        }
    }
    assert_agrees(case_id, "reaction force [N]", rms_vec3(&rforce, &rf.rforce, 1), tols.rforce);
    if let Some(ref rt_ref) = rf.rtorque {
        assert_agrees(case_id, "reaction torque [N*m]", rms_vec3(&rtorque, rt_ref, 1), tols.rtorque);
    }
}

fn single_joint_project(
    kind: &str,
    jpos: [f64; 3],
    axis: Option<[f64; 3]>,
    ppos: [f64; 3],
    prot_deg: [f64; 3],
    inertia: [f64; 3],
    swap_ab: bool,
    extra: &[(&str, Value)],
    dt: f64,
) -> Project {
    let mut bld = B::new(&format!("adams_{kind}"), "");
    let gnd = bld.add("ground", "Ground", 0.0, 100.0, &[]);
    let pend = add_body(&mut bld, "Pendulum", ppos, prot_deg, 1.0, inertia, [0.0; 3]);
    let mut jp: Vec<(&str, Value)> = vec![("loc_mode", ch("Absolute")), ("pos", v3(jpos[0], jpos[1], jpos[2]))];
    if let Some(ax) = axis {
        jp.push(("axis_mode", ch("Absolute")));
        jp.push(("axis", v3(ax[0], ax[1], ax[2])));
    }
    jp.extend_from_slice(extra);
    let j = bld.add(kind, "Joint", 100.0, 100.0, &jp);
    if swap_ab {
        bld.con(j, "A", gnd, "frame");
        bld.con(j, "B", pend, "frame");
    } else {
        bld.con(j, "A", pend, "frame");
        bld.con(j, "B", gnd, "frame");
    }
    let mut p = bld.p;
    configure_study(&mut p, dt);
    p
}

#[test]
fn adams_revolute() {
    let inertia = [0.04, 0.1, 0.1];
    // Case 01: joint at origin aligned with global Y; Case 02: joint at (1, 2, 3) aligned with Y = Z.
    let cases = [
        (
            "revolute_case01",
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [-90.0, 0.0, 0.0],
            Tols { pos: 2e-3, vel: 1e-4, quat: 1e-3, avel: 1e-3, rforce: 3e-2, rtorque: 1e-3 },
        ),
        (
            "revolute_case02",
            [1.0, 2.0, 3.0],
            [0.0, SQRT1_2, SQRT1_2],
            [3.0, 2.0, 3.0],
            [-45.0, 0.0, 0.0],
            Tols { pos: 2e-3, vel: 1e-4, quat: 1e-3, avel: 1e-3, rforce: 2e-2, rtorque: 2e-3 },
        ),
    ];
    for (cid, jpos, axis, ppos, prot, tols) in cases {
        let p = single_joint_project("revolute", jpos, Some(axis), ppos, prot, inertia, false, &[], 5e-4);
        let r = run(&p, 0);
        let idxs = check_kinematics(&r, "Pendulum", cid, &tols);
        check_joint_reactions(&r, "Joint", cid, &idxs, 1.0, None, &tols);
    }
}

#[test]
fn adams_spherical() {
    let inertia = [0.04, 0.1, 0.1];
    let cases = [
        (
            "spherical_case01",
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            Tols { pos: 2e-3, vel: 2e-3, quat: 1e-3, avel: 2e-3, rforce: 3e-2, rtorque: 1e-5 },
        ),
        (
            "spherical_case02",
            [1.0, 2.0, 3.0],
            [3.0, 2.0, 3.0],
            [-45.0, 0.0, 0.0],
            Tols { pos: 2e-3, vel: 1e-4, quat: 1e-3, avel: 1e-3, rforce: 3e-2, rtorque: 1e-5 },
        ),
    ];
    for (cid, jpos, ppos, prot, tols) in cases {
        let p = single_joint_project("spherical", jpos, None, ppos, prot, inertia, false, &[], 5e-4);
        let r = run(&p, 0);
        let idxs = check_kinematics(&r, "Pendulum", cid, &tols);
        check_joint_reactions(&r, "Joint", cid, &idxs, 1.0, None, &tols);
    }
}

#[test]
fn adams_cylindrical() {
    let inertia = [0.04, 0.1, 0.1];
    // Case 01: vertical drop along Z; Case 02: Y-axis swing; Case 03: tilted Y = Z slide + swing
    // (O(dt) sliding-position phase drift shifts r x F reaction torque at the fixed ground frame,
    // matching Chrono's 0.5 N*m RMS tolerance at dt = 5e-4 s).
    let cases = [
        (
            "cylindrical_case01",
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            Tols { pos: 1.5e-2, vel: 2e-4, quat: 1e-6, avel: 1e-6, rforce: 1e-6, rtorque: 1e-6 },
        ),
        (
            "cylindrical_case02",
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [-90.0, 0.0, 0.0],
            Tols { pos: 2e-3, vel: 1e-4, quat: 1e-3, avel: 1e-3, rforce: 3e-2, rtorque: 1e-5 },
        ),
        (
            "cylindrical_case03",
            [1.0, 2.0, 3.0],
            [0.0, SQRT1_2, SQRT1_2],
            [3.0, 2.0, 3.0],
            [-45.0, 0.0, 0.0],
            Tols { pos: 1e-2, vel: 2e-4, quat: 1e-3, avel: 1e-3, rforce: 2e-2, rtorque: 5e-1 },
        ),
    ];
    for (cid, jpos, axis, ppos, prot, tols) in cases {
        let p = single_joint_project("cylindrical", jpos, Some(axis), ppos, prot, inertia, false, &[], 5e-4);
        let r = run(&p, 0);
        let idxs = check_kinematics(&r, "Pendulum", cid, &tols);
        check_joint_reactions(&r, "Joint", cid, &idxs, 1.0, None, &tols);
    }
}

#[test]
fn adams_prismatic() {
    let inertia = [0.04, 0.1, 0.1];
    // Case 01: vertical drop; Case 02: tilted Y = Z slide; Case 03: horizontal Y static test.
    let cases = [
        (
            "prismatic_case01",
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            Tols { pos: 1.5e-2, vel: 2e-4, quat: 1e-6, avel: 1e-6, rforce: 1e-6, rtorque: 1e-6 },
        ),
        (
            "prismatic_case02",
            [1.0, 2.0, 3.0],
            [0.0, SQRT1_2, SQRT1_2],
            [3.0, 2.0, 3.0],
            [-45.0, 0.0, 0.0],
            Tols { pos: 1e-2, vel: 2e-4, quat: 1e-5, avel: 1e-6, rforce: 2e-3, rtorque: 1e-1 },
        ),
        (
            "prismatic_case03",
            [1.0, 2.0, 3.0],
            [0.0, 1.0, 0.0],
            [3.0, 2.0, 3.0],
            [-90.0, 0.0, 0.0],
            Tols { pos: 1e-5, vel: 1e-6, quat: 1e-5, avel: 1e-6, rforce: 1e-5, rtorque: 1e-5 },
        ),
    ];
    for (cid, jpos, axis, ppos, prot, tols) in cases {
        let p = single_joint_project("prismatic", jpos, Some(axis), ppos, prot, inertia, false, &[], 5e-4);
        let r = run(&p, 0);
        let idxs = check_kinematics(&r, "Pendulum", cid, &tols);
        check_joint_reactions(&r, "Joint", cid, &idxs, 1.0, None, &tols);
    }
}

#[test]
fn adams_universal() {
    // Universal joint pendulum has its long axis along local Z: I = (0.1, 0.1, 0.04).
    // Ground is wired to A (cross arm X) and Pendulum to B (cross arm Y), matching Chrono's
    // Initialize(ground, pendulum, frame); OMP reports reaction on B, so negate for reaction on ground.
    let inertia = [0.1, 0.1, 0.04];
    let sqrt2 = std::f64::consts::SQRT_2;

    // Case 01: joint frame rotated +90 deg about X -> X=(1,0,0), Y=(0,0,1), Z=(0,-1,0).
    // Case 02: joint frame rotated +90 deg about Y -> X=(0,0,-1), Y=(0,1,0), Z=(1,0,0), built via
    //   axis=(0,1,0) and axis_b=(1,0,0).
    // Case 03: joint frame rotated +90 deg about (1,-1,0)/sqrt(2) -> X=(0.5,-0.5,s), Y=(-0.5,0.5,s),
    //   Z=(-s,-s,0), built via axis=(-0.5,0.5,s) and axis_b=(-s,-s,0).
    let cases: [(&str, [f64; 3], Option<[f64; 3]>, [f64; 3], [f64; 3], Tols); 3] = [
        (
            "universal_case01",
            [0.0, -1.0, 0.0],
            None,
            [0.0, 2.0, 0.0],
            [90.0, 0.0, 0.0],
            Tols { pos: 2e-3, vel: 2e-3, quat: 1e-3, avel: 2e-3, rforce: 3e-2, rtorque: 1e-6 },
        ),
        (
            "universal_case02",
            [0.0, 1.0, 0.0],
            Some([1.0, 0.0, 0.0]),
            [-2.0, 0.0, 0.0],
            [0.0, 90.0, 0.0],
            Tols { pos: 2e-3, vel: 2e-3, quat: 1e-3, avel: 2e-3, rforce: 3e-2, rtorque: 1e-6 },
        ),
        (
            "universal_case03",
            [-0.5, 0.5, SQRT1_2],
            Some([-SQRT1_2, -SQRT1_2, 0.0]),
            [sqrt2, sqrt2, 0.0],
            [90.0, -45.0, -45.0],
            Tols { pos: 2e-3, vel: 2e-3, quat: 1e-3, avel: 2e-3, rforce: 3e-2, rtorque: 1e-3 },
        ),
    ];
    for (cid, axis, axis_b, ppos, prot, tols) in cases {
        let extra = match axis_b {
            Some(ab) => vec![("axis_b", v3(ab[0], ab[1], ab[2]))],
            None => vec![],
        };
        let p = single_joint_project(
            "universal",
            [0.0; 3],
            Some(axis),
            ppos,
            prot,
            inertia,
            true,
            &extra,
            5e-4,
        );
        let r = run(&p, 0);
        let idxs = check_kinematics(&r, "Pendulum", cid, &tols);
        check_joint_reactions(&r, "Joint", cid, &idxs, -1.0, None, &tols);
    }
}

#[test]
fn adams_distance() {
    // Case 01: rod to CG; Case 02: rod perpendicular to pendulum at (1, 2, 3) (high tension peaks
    // require dt = 1e-5 s matching Chrono); Case 03: double pendulum rotated -90 deg about Z.
    let cases = [
        (
            "distance_case01",
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0],
            1e-4,
            Tols { pos: 1e-3, vel: 1e-4, quat: 1e-6, avel: 1e-6, rforce: 2e-2, rtorque: 1e-6 },
        ),
        (
            "distance_case02",
            [1.0, 4.0, 3.0],
            [1.0, 2.0, 3.0],
            [-1.0, 4.0, 3.0],
            [0.0, 0.0, 0.0],
            1e-5,
            Tols { pos: 5e-4, vel: 5e-4, quat: 5e-4, avel: 1e-3, rforce: 5e-2, rtorque: 1e-6 },
        ),
        (
            "distance_case03",
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [0.0, 0.0, -90.0],
            1e-4,
            Tols { pos: 1e-3, vel: 1e-4, quat: 5e-4, avel: 5e-4, rforce: 3e-2, rtorque: 1e-6 },
        ),
    ];
    for (cid, pa, pb, ppos, prot, dt, tols) in cases {
        let mut bld = B::new(cid, "");
        let gnd = bld.add("ground", "Ground", 0.0, 100.0, &[]);
        let pend = add_body(&mut bld, "Pendulum", ppos, prot, 1.0, [0.04, 0.1, 0.1], [0.0; 3]);
        let dist = bld.add(
            "distance",
            "Joint",
            100.0,
            100.0,
            &[
                ("pt_mode", ch("Absolute")),
                ("pa", v3(pa[0], pa[1], pa[2])),
                ("pb", v3(pb[0], pb[1], pb[2])),
            ],
        );
        bld.con(dist, "A", pend, "frame");
        bld.con(dist, "B", gnd, "frame");
        let mut p = bld.p;
        configure_study(&mut p, dt);
        let r = run(&p, 0);
        let idxs = check_kinematics(&r, "Pendulum", cid, &tols);
        check_joint_reactions(&r, "Joint", cid, &idxs, 1.0, None, &tols);
    }
}

#[test]
fn adams_lin_actuator() {
    // Prismatic guide (A = plate, B = ground -> reactions on ground = RforceP / RtorqueP) plus
    // lock linear actuator (A = ground, B = plate -> reactions on plate = RforceA / RtorqueA).
    let cases = [
        (
            "lin_actuator_case01",
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            1.0,
            Tols { pos: 1e-5, vel: 1e-5, quat: 1e-6, avel: 1e-6, rforce: 1e-4, rtorque: 1e-5 },
            1e-4,
            1e-5,
        ),
        (
            "lin_actuator_case02",
            [0.0, 45.0, 0.0],
            [SQRT1_2, 0.0, SQRT1_2],
            0.5,
            Tols { pos: 1e-4, vel: 1e-4, quat: 1e-5, avel: 1e-6, rforce: 1e-3, rtorque: 1e-3 },
            1e-3,
            1e-5,
        ),
    ];
    for (cid, rot_deg, axis, speed, tols, act_f_tol, act_t_tol) in cases {
        let mut bld = B::new(cid, "");
        let gnd = bld.add("ground", "Ground", 0.0, 100.0, &[]);
        let vel = [speed * axis[0], speed * axis[1], speed * axis[2]];
        let plate = add_body(&mut bld, "Plate", [0.0; 3], rot_deg, 1.0, [1.0, 1.0, 1.0], vel);
        let pris = bld.add(
            "prismatic",
            "Prismatic",
            100.0,
            60.0,
            &[
                ("loc_mode", ch("Absolute")),
                ("pos", v3(0.0, 0.0, 0.0)),
                ("axis_mode", ch("Absolute")),
                ("axis", v3(axis[0], axis[1], axis[2])),
            ],
        );
        let act = bld.add(
            "lin_actuator",
            "Actuator",
            100.0,
            140.0,
            &[
                ("pt_mode", ch("Absolute")),
                ("pa", v3(0.0, 0.0, 0.0)),
                ("pb", v3(axis[0], axis[1], axis[2])),
                ("offset", n(1.0)),
                ("fn", f(FnSpec::Ramp { y0: 0.0, slope: speed })),
            ],
        );
        bld.con(pris, "A", plate, "frame");
        bld.con(pris, "B", gnd, "frame");
        bld.con(act, "A", gnd, "frame");
        bld.con(act, "B", plate, "frame");
        let mut p = bld.p;
        configure_study(&mut p, 1e-3);
        let r = run(&p, 0);
        let idxs = check_kinematics(&r, "Plate", cid, &tols);
        check_joint_reactions(&r, "Prismatic", cid, &idxs, 1.0, None, &tols);

        let rf = &dataset().cases[cid];
        let act_f = sample_vec3(&r, "Actuator", ["reaction Fx", "reaction Fy", "reaction Fz"], &idxs, 1.0);
        let act_t = sample_vec3(&r, "Actuator", ["reaction Tx", "reaction Ty", "reaction Tz"], &idxs, 1.0);
        assert_agrees(
            cid,
            "actuator reaction force [N]",
            rms_vec3(&act_f, rf.rforce_act.as_ref().unwrap(), 1),
            act_f_tol,
        );
        assert_agrees(
            cid,
            "actuator reaction torque [N*m]",
            rms_vec3(&act_t, rf.rtorque_act.as_ref().unwrap(), 1),
            act_t_tol,
        );
    }
}

#[test]
fn adams_revsph() {
    // Revolute end on ground (A), spherical end on pendulum (B) with I = (0.1, 0.04, 0.1).
    // OMP exposes reaction on B (pendulum), matching ADAMS Rforce_Body2 / Rtorque_Body2.
    let cases = [
        (
            "revsph_case01",
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            Tols { pos: 2e-4, vel: 2e-4, quat: 1e-4, avel: 2e-4, rforce: 5e-2, rtorque: 1e-4 },
        ),
        (
            "revsph_case02",
            [1.0, 2.0, 3.0],
            [0.0, 1.0, 1.0],
            [3.0, 2.0, 3.0],
            [3.0, 4.0, 3.0],
            Tols { pos: 2e-4, vel: 2e-4, quat: 1e-4, avel: 1e-3, rforce: 1e-1, rtorque: 1e-4 },
        ),
    ];
    for (cid, pa, axis, pb, ppos, tols) in cases {
        let mut bld = B::new(cid, "");
        let gnd = bld.add("ground", "Ground", 0.0, 100.0, &[]);
        let pend = add_body(&mut bld, "Pendulum", ppos, [0.0; 3], 1.0, [0.1, 0.04, 0.1], [0.0; 3]);
        let rs = bld.add(
            "rev_sph",
            "Joint",
            100.0,
            100.0,
            &[
                ("pt_mode", ch("Absolute")),
                ("pa", v3(pa[0], pa[1], pa[2])),
                ("pb", v3(pb[0], pb[1], pb[2])),
                ("axis", v3(axis[0], axis[1], axis[2])),
            ],
        );
        bld.con(rs, "A", gnd, "frame");
        bld.con(rs, "B", pend, "frame");
        let mut p = bld.p;
        configure_study(&mut p, 2e-5);
        let r = run(&p, 0);
        let idxs = check_kinematics(&r, "Pendulum", cid, &tols);
        check_joint_reactions(&r, "Joint", cid, &idxs, 1.0, None, &tols);
    }
}

#[test]
fn adams_rotspring() {
    // Case 01: revolute joint about Y at origin combined with linear RSDA (k = 200 N*m/rad,
    // c = 10 N*m*s/rad). Total reaction torque on ground = revolute constraint torque + RSDA torque * axis.
    let mut bld = B::new("rotspring_case01", "");
    let gnd = bld.add("ground", "Ground", 0.0, 100.0, &[]);
    let pend = add_body(&mut bld, "Pendulum", [2.0, 0.0, 0.0], [-90.0, 0.0, 0.0], 1.0, [0.04, 0.1, 0.1], [0.0; 3]);
    let rev = bld.add(
        "revolute",
        "Joint",
        100.0,
        60.0,
        &[
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis_mode", ch("Absolute")),
            ("axis", v3(0.0, 1.0, 0.0)),
        ],
    );
    let sp = bld.add(
        "rsda",
        "Spring",
        100.0,
        140.0,
        &[
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis_mode", ch("Absolute")),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("k", n(200.0)),
            ("c", n(10.0)),
        ],
    );
    bld.con(rev, "A", pend, "frame");
    bld.con(rev, "B", gnd, "frame");
    bld.con(sp, "A", pend, "frame");
    bld.con(sp, "B", gnd, "frame");
    let mut p = bld.p;
    configure_study(&mut p, 2e-4);
    let r = run(&p, 0);
    let tols = Tols { pos: 5e-4, vel: 5e-4, quat: 5e-4, avel: 5e-4, rforce: 5e-3, rtorque: 1e-2 };
    let idxs = check_kinematics(&r, "Pendulum", "rotspring_case01", &tols);
    check_joint_reactions(&r, "Joint", "rotspring_case01", &idxs, 1.0, Some([0.0, 1.0, 0.0]), &tols);
}

fn run_tsda_case(
    cid: &str,
    pa: [f64; 3],
    pb: [f64; 3],
    ppos: [f64; 3],
    prot_deg: [f64; 3],
    k: f64,
    c: f64,
    table: Option<Vec<[f64; 2]>>,
    dt: f64,
    tols: &Tols,
) {
    let mut bld = B::new(cid, "");
    let gnd = bld.add("ground", "Ground", 0.0, 100.0, &[]);
    let pend = add_body(&mut bld, "Pendulum", ppos, prot_deg, 1.0, [0.04, 0.1, 0.1], [0.0; 3]);
    let mut sp_params: Vec<(&str, Value)> = vec![
        ("pt_mode", ch("Absolute")),
        ("pa", v3(pa[0], pa[1], pa[2])),
        ("pb", v3(pb[0], pb[1], pb[2])),
        ("c", n(c)),
        ("l0", n(-1.0)),
    ];
    if let Some(pts) = table {
        sp_params.push(("law", ch("Nonlinear table")));
        sp_params.push(("f_defl", f(FnSpec::Table { pts })));
    } else {
        sp_params.push(("law", ch("Linear")));
        sp_params.push(("k", n(k)));
    }
    let sp = bld.add("tsda", "Spring", 100.0, 100.0, &sp_params);
    bld.con(sp, "A", pend, "frame");
    bld.con(sp, "B", gnd, "frame");
    let mut p = bld.p;
    configure_study(&mut p, dt);
    let r = run(&p, 0);

    let idxs = check_kinematics(&r, "Pendulum", cid, tols);
    // Reconstruct global spring force vector acting on ground along unit(pt_ground - pt_pendulum).
    let sf = channel(&r, "Spring", "force");
    let pos = sample_vec3(&r, "Pendulum", ["position x", "position y", "position z"], &idxs, 1.0);
    let quat = sample_quat(&r, "Pendulum", &idxs);
    let q0 = euler_xyz_quat(prot_deg);
    let rel_loc = qrot(qconj(q0), [pa[0] - ppos[0], pa[1] - ppos[1], pa[2] - ppos[2]]);
    let mut rforce = Vec::with_capacity(idxs.len());
    for (k_i, &idx) in idxs.iter().enumerate() {
        let off = qrot(quat[k_i], rel_loc);
        let p1 = [pos[k_i][0] + off[0], pos[k_i][1] + off[1], pos[k_i][2] + off[2]];
        let d = [pb[0] - p1[0], pb[1] - p1[1], pb[2] - p1[2]];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let u = if len > 1e-12 { [d[0] / len, d[1] / len, d[2] / len] } else { [0.0; 3] };
        let f_s = sf[idx];
        rforce.push([f_s * u[0], f_s * u[1], f_s * u[2]]);
    }
    let rf = &dataset().cases[cid];
    assert_agrees(cid, "spring force [N]", rms_vec3(&rforce, &rf.rforce, 1), tols.rforce);
}

#[test]
fn adams_transpring() {
    run_tsda_case(
        "transpring_case01",
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        10.0,
        0.5,
        None,
        1e-4,
        &Tols { pos: 5e-4, vel: 5e-4, quat: 1e-6, avel: 1e-6, rforce: 5e-3, rtorque: 0.0 },
    );
    run_tsda_case(
        "transpring_case02",
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0],
        100.0,
        5.0,
        None,
        1e-4,
        &Tols { pos: 1e-3, vel: 1e-3, quat: 1e-6, avel: 1e-6, rforce: 1e-2, rtorque: 0.0 },
    );
}

#[test]
fn adams_transpringcb() {
    // Nonlinear spring law F(d) = 50*d + 10*|d|*d sampled on [-4, 4] m at 0.02 m spacing
    // (401 knots; maximum piecewise-linear interpolation error = 1/8 * 20 * 0.02^2 = 1e-3 N).
    let nl_pts: Vec<[f64; 2]> = (0..=400)
        .map(|i| {
            let d = -4.0 + 0.02 * i as f64;
            [d, 50.0 * d + 10.0 * d.abs() * d]
        })
        .collect();

    run_tsda_case(
        "transpringcb_case01",
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        0.0,
        0.5,
        Some(vec![[-10.0, -100.0], [10.0, 100.0]]),
        1e-4,
        &Tols { pos: 5e-4, vel: 5e-4, quat: 1e-6, avel: 1e-6, rforce: 5e-3, rtorque: 0.0 },
    );
    run_tsda_case(
        "transpringcb_case02",
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0],
        0.0,
        5.0,
        Some(vec![[-10.0, -1000.0], [10.0, 1000.0]]),
        1e-4,
        &Tols { pos: 1e-3, vel: 1e-3, quat: 1e-6, avel: 1e-6, rforce: 1e-2, rtorque: 0.0 },
    );
    run_tsda_case(
        "transpringcb_case03",
        [1.0, 4.0, 3.0],
        [1.0, 2.0, 3.0],
        [-1.0, 4.0, 3.0],
        [0.0, 0.0, 0.0],
        0.0,
        5.0,
        Some(nl_pts.clone()),
        2e-5,
        &Tols { pos: 1e-3, vel: 1e-3, quat: 5e-4, avel: 1e-2, rforce: 1e-2, rtorque: 0.0 },
    );
    run_tsda_case(
        "transpringcb_case04",
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 4.0, 0.0],
        [0.0, 0.0, -90.0],
        0.0,
        5.0,
        Some(nl_pts),
        1e-4,
        &Tols { pos: 1e-3, vel: 1e-3, quat: 5e-4, avel: 5e-3, rforce: 1e-2, rtorque: 0.0 },
    );
}
