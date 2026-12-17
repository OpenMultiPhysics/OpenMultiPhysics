//! Andrews' squeezing mechanism (seven-body planar closed-loop mechanism, 1 DOF, 3 kinematic loops)
//! from Schiehlen (1990, *Multibody Systems Handbook*, "Seven-Body Mechanism"), Hairer & Wanner
//! (*Solving Ordinary Differential Equations II*, §VII.7, pp. 530–536), and the Bari/CWI Test Set
//! for IVP Solvers (`andrews`).
//!
//! Seven rigid bodies in the x–y plane (zero gravity) connected by frictionless revolute joints
//! at ground pivots O = (0, 0), A = (−0.06934, −0.00227) m, B = (−0.03635, 0.03273) m, driven from
//! rest at t = 0 by a constant crank torque M₀ = 0.033 N·m on Body 1 about O against a linear
//! spring (k = 4530 N/m, rest length l₀ = 0.07785 m) between C = (0.014, 0.072) m and point F on
//! Body 3 (x_F = x_B + s_d cos γ + s_c sin γ, y_F = y_B + s_d sin γ − s_c cos γ).
//!
//! Generalized coordinates q = (β, θ, γ, φ, δ, ω, ε) at t = 0:
//!   β₀ = −0.06171389001427645, θ₀ = 0, γ₀ = 0.4552798191630704,
//!   φ₀ = 0.22266839016588588, δ₀ = 0.48736497954384255,
//!   ω₀ = −0.22266839016588588, ε₀ = 1.2305474445498212 rad.
//!
//! Independent reference at t = 0.03 s computed by reducing the 7-body system to its exact 1-DOF
//! Lagrangian ODE M_eff(β) β̈ + ½ (dM_eff/dβ) β̇² = M₀ − dV/dβ and integrating with 4th-order
//! Runge–Kutta (N = 6000 steps, converged to < 1e-10 rad):
//!   q(0.03) = (15.81077119, −15.75637106, 0.04082224, −0.53473012,
//!               0.52440997,   0.53473012, 1.04808074) rad.
//!
//! Verified with explicit `SteppingMode::Fixed` (HHT, tol = 1e-10) under step refinement
//! dt = 2e-5, 1e-5, 5e-6 s: error decreases monotonically at ~2nd order, and all 7 generalized
//! coordinates at dt = 5e-6 s match the reference within 1e-4 rad (measured max error 3.4e-5 rad).

use crate::common::*;
use omp::model::SteppingMode;
use std::f64::consts::PI;

const M1: f64 = 0.04325;
const M2: f64 = 0.00365;
const M3: f64 = 0.02373;
const M4: f64 = 0.00706;
const M5: f64 = 0.07050;
const M6: f64 = 0.00706;
const M7: f64 = 0.05498;

const I1: f64 = 2.194e-6;
const I2: f64 = 4.410e-7;
const I3: f64 = 5.255e-6;
const I4: f64 = 5.667e-7;
const I5: f64 = 1.169e-5;
const I6: f64 = 5.667e-7;
const I7: f64 = 1.912e-5;

const XA: f64 = -0.06934;
const YA: f64 = -0.00227;
const XB: f64 = -0.03635;
const YB: f64 = 0.03273;
const XC: f64 = 0.014;
const YC: f64 = 0.072;

const C0: f64 = 4530.0;
const L0: f64 = 0.07785;
const MOM: f64 = 0.033;

const D_LEN: f64 = 0.028;
const DA: f64 = 0.0115;
const E_LEN: f64 = 0.02;
const EA: f64 = 0.01421;
const RR: f64 = 0.007;
const RA: f64 = 0.00092;
const SS: f64 = 0.035;
const SA: f64 = 0.01874;
const SB: f64 = 0.01043;
const SC: f64 = 0.018;
const SD: f64 = 0.02;
const TA: f64 = 0.02308;
const TB: f64 = 0.00916;
const U_LEN: f64 = 0.04;
const UA: f64 = 0.01228;
const UB: f64 = 0.00449;
const ZF: f64 = 0.02;
const ZT: f64 = 0.04;
const FA: f64 = EA;

const Q0: [f64; 7] = [
    -0.06171389001427645,
    0.0,
    0.4552798191630704,
    0.22266839016588588,
    0.48736497954384255,
    -0.22266839016588588,
    1.2305474445498212,
];

/// Solves the 3 closed-loop kinematic equations for q = [β, θ, γ, φ, δ, ω, ε] given crank angle `beta`.
fn solve_kinematics(beta: f64, q_guess: [f64; 7]) -> [f64; 7] {
    let [_, mut th, mut ga, mut ph, mut de, mut om, mut ep] = q_guess;
    let (cb, sb_) = (beta.cos(), beta.sin());
    for _ in 0..25 {
        let (cbt, sbt) = ((beta + th).cos(), (beta + th).sin());
        let (cg, sg) = (ga.cos(), ga.sin());
        let f1 = RR * cb - D_LEN * cbt - SS * sg - XB;
        let f2 = RR * sb_ - D_LEN * sbt + SS * cg - YB;
        if f1.abs() + f2.abs() < 1e-15 {
            break;
        }
        let (j11, j12) = (D_LEN * sbt, -SS * cg);
        let (j21, j22) = (-D_LEN * cbt, -SS * sg);
        let det = j11 * j22 - j12 * j21;
        th -= (j22 * f1 - j12 * f2) / det;
        ga -= (-j21 * f1 + j11 * f2) / det;
    }
    let p2x = RR * cb - D_LEN * (beta + th).cos();
    let p2y = RR * sb_ - D_LEN * (beta + th).sin();
    for _ in 0..25 {
        let (cdp, sdp) = ((de + ph).cos(), (de + ph).sin());
        let (cd, sd_) = (de.cos(), de.sin());
        let f1 = p2x - E_LEN * sdp - ZT * cd - XA;
        let f2 = p2y + E_LEN * cdp - ZT * sd_ - YA;
        if f1.abs() + f2.abs() < 1e-15 {
            break;
        }
        let (j11, j12) = (-E_LEN * cdp, -E_LEN * cdp + ZT * sd_);
        let (j21, j22) = (-E_LEN * sdp, -E_LEN * sdp - ZT * cd);
        let det = j11 * j22 - j12 * j21;
        ph -= (j22 * f1 - j12 * f2) / det;
        de -= (-j21 * f1 + j11 * f2) / det;
    }
    for _ in 0..25 {
        let (ceo, seo) = ((ep + om).cos(), (ep + om).sin());
        let (ce, se) = (ep.cos(), ep.sin());
        let f1 = p2x - ZF * ceo - U_LEN * se - XA;
        let f2 = p2y - ZF * seo + U_LEN * ce - YA;
        if f1.abs() + f2.abs() < 1e-15 {
            break;
        }
        let (j11, j12) = (ZF * seo, ZF * seo - U_LEN * ce);
        let (j21, j22) = (-ZF * ceo, -ZF * ceo - U_LEN * se);
        let det = j11 * j22 - j12 * j21;
        om -= (j22 * f1 - j12 * f2) / det;
        ep -= (-j21 * f1 + j11 * f2) / det;
    }
    [beta, th, ga, ph, de, om, ep]
}

/// Exact analytic dq/dβ by implicit differentiation of the 3 closed kinematic loops.
fn dq_dbeta(q: [f64; 7]) -> [f64; 7] {
    let [b, th, ga, ph, de, om, ep] = q;
    let (cb, sb_) = (b.cos(), b.sin());
    let (cbt, sbt) = ((b + th).cos(), (b + th).sin());
    let (cg, sg) = (ga.cos(), ga.sin());
    let r1 = RR * sb_ - D_LEN * sbt;
    let r2 = -RR * cb + D_LEN * cbt;
    let (j11, j12) = (D_LEN * sbt, -SS * cg);
    let (j21, j22) = (-D_LEN * cbt, -SS * sg);
    let det1 = j11 * j22 - j12 * j21;
    let thp = (j22 * r1 - j12 * r2) / det1;
    let gap = (-j21 * r1 + j11 * r2) / det1;

    let p2xp = -RR * sb_ + D_LEN * sbt * (1.0 + thp);
    let p2yp = RR * cb - D_LEN * cbt * (1.0 + thp);

    let (cdp, sdp) = ((de + ph).cos(), (de + ph).sin());
    let (cd, sd_) = (de.cos(), de.sin());
    let (k11, k12) = (-E_LEN * cdp, -E_LEN * cdp + ZT * sd_);
    let (k21, k22) = (-E_LEN * sdp, -E_LEN * sdp - ZT * cd);
    let det2 = k11 * k22 - k12 * k21;
    let php = (k22 * (-p2xp) - k12 * (-p2yp)) / det2;
    let dep = (-k21 * (-p2xp) + k11 * (-p2yp)) / det2;

    let (ceo, seo) = ((ep + om).cos(), (ep + om).sin());
    let (ce, se) = (ep.cos(), ep.sin());
    let (l11, l12) = (ZF * seo, ZF * seo - U_LEN * ce);
    let (l21, l22) = (-ZF * ceo, -ZF * ceo - U_LEN * se);
    let det3 = l11 * l22 - l12 * l21;
    let omp = (l22 * (-p2xp) - l12 * (-p2yp)) / det3;
    let epp = (-l21 * (-p2xp) + l11 * (-p2yp)) / det3;
    [1.0, thp, gap, php, dep, omp, epp]
}

/// Reduced 1-DOF generalized inertia M_eff(q) and generalized force Q_eff(q) = M₀ − dV/dβ.
fn reduced_m_q(q: [f64; 7]) -> (f64, f64) {
    let [b, th, ga, ph, de, om, ep] = q;
    let [_, thp, gap, php, dep, omp, epp] = dq_dbeta(q);
    let mut m = I1 + M1 * RA * RA;

    let g2xp = -RR * b.sin() + DA * (b + th).sin() * (1.0 + thp);
    let g2yp = RR * b.cos() - DA * (b + th).cos() * (1.0 + thp);
    m += M2 * (g2xp * g2xp + g2yp * g2yp) + I2 * (1.0 + thp).powi(2);

    m += (I3 + M3 * (SA * SA + SB * SB)) * gap * gap;
    m += (I5 + M5 * (TA * TA + TB * TB)) * dep * dep;

    let g4xp = -ZT * de.sin() * dep + (E_LEN - EA) * (de + ph).cos() * (dep + php);
    let g4yp = ZT * de.cos() * dep + (E_LEN - EA) * (de + ph).sin() * (dep + php);
    m += M4 * (g4xp * g4xp + g4yp * g4yp) + I4 * (dep + php).powi(2);

    m += (I7 + M7 * (UA * UA + UB * UB)) * epp * epp;

    let g6xp = U_LEN * ep.cos() * epp - (ZF - FA) * (ep + om).sin() * (epp + omp);
    let g6yp = U_LEN * ep.sin() * epp + (ZF - FA) * (ep + om).cos() * (epp + omp);
    m += M6 * (g6xp * g6xp + g6yp * g6yp) + I6 * (epp + omp).powi(2);

    let (cg, sg) = (ga.cos(), ga.sin());
    let fx = XB + SD * cg + SC * sg;
    let fy = YB + SD * sg - SC * cg;
    let dfx = -SD * sg + SC * cg;
    let dfy = SD * cg + SC * sg;
    let len = (fx - XC).hypot(fy - YC);
    let dv_dg = C0 * (len - L0) * ((fx - XC) * dfx + (fy - YC) * dfy) / len;
    (m, MOM - dv_dg * gap)
}

/// Independent reference solution at t = 0.03 s via RK4 on the exact 1-DOF reduced Lagrangian ODE.
fn reference_q_at_003() -> [f64; 7] {
    let nsteps = 6000usize;
    let dt = 0.03 / nsteps as f64;
    let mut beta = Q0[0];
    let mut bdot = 0.0_f64;
    let mut q_cur = Q0;
    let accel = |b: f64, bd: f64, qr: [f64; 7]| -> (f64, [f64; 7]) {
        let q = solve_kinematics(b, qr);
        let (m0, q0) = reduced_m_q(q);
        let h = 1e-6;
        let (mp, _) = reduced_m_q(solve_kinematics(b + h, q));
        let (mm, _) = reduced_m_q(solve_kinematics(b - h, q));
        let dm = (mp - mm) / (2.0 * h);
        ((q0 - 0.5 * dm * bd * bd) / m0, q)
    };
    for _ in 0..nsteps {
        let (a1, qn) = accel(beta, bdot, q_cur);
        q_cur = qn;
        let (a2, _) = accel(beta + 0.5 * dt * bdot, bdot + 0.5 * dt * a1, q_cur);
        let (a3, _) = accel(beta + 0.5 * dt * (bdot + 0.5 * dt * a1), bdot + 0.5 * dt * a2, q_cur);
        let (a4, _) = accel(beta + dt * (bdot + 0.5 * dt * a2), bdot + dt * a3, q_cur);
        beta += dt / 6.0 * (bdot + 2.0 * (bdot + 0.5 * dt * a1) + 2.0 * (bdot + 0.5 * dt * a2) + (bdot + dt * a3));
        bdot += dt / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
    }
    solve_kinematics(beta, q_cur)
}

/// Builds the 7-body Andrews' squeezer mechanism in Chrono for fixed step `dt`.
fn build_andrews_model(dt: f64) -> Project {
    let [beta0, th, ga, ph, de, om, ep] = Q0;
    let p1 = [RR * beta0.cos(), RR * beta0.sin()];
    let p2 = [p1[0] - D_LEN * (beta0 + th).cos(), p1[1] - D_LEN * (beta0 + th).sin()];
    let p3 = [XA + ZT * de.cos(), YA + ZT * de.sin()];
    let p4 = [XA + U_LEN * ep.sin(), YA - U_LEN * ep.cos()];

    let g1 = [RA * beta0.cos(), RA * beta0.sin()];
    let g2 = [p1[0] - DA * (beta0 + th).cos(), p1[1] - DA * (beta0 + th).sin()];
    let g3 = [XB + SA * ga.sin() + SB * ga.cos(), YB - SA * ga.cos() + SB * ga.sin()];
    let g4 = [p3[0] + (E_LEN - EA) * (de + ph).sin(), p3[1] - (E_LEN - EA) * (de + ph).cos()];
    let g5 = [XA + TA * de.cos() - TB * de.sin(), YA + TA * de.sin() + TB * de.cos()];
    let g6 = [p4[0] + (ZF - FA) * (ep + om).cos(), p4[1] + (ZF - FA) * (ep + om).sin()];
    let g7 = [XA + UA * ep.sin() + UB * ep.cos(), YA - UA * ep.cos() + UB * ep.sin()];
    let f_pt = [XB + SD * ga.cos() + SC * ga.sin(), YB + SD * ga.sin() - SC * ga.cos()];

    let mut bld = B::new("Andrews squeezer", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);

    let mut add_link = |name: &str, x_ui: f32, mass: f64, izz: f64, g: [f64; 2]| {
        let id = bld.add(
            "body",
            name,
            x_ui,
            0.0,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(mass)),
                ("com", v3(0.0, 0.0, 0.0)),
                ("inertia", v3(izz, izz, izz)),
                ("pos", v3(g[0], g[1], 0.0)),
                ("collide", b(false)),
            ],
        );
        bld.set_geom(id, sphere_asset(name, [0.0; 3], 0.002));
        id
    };

    let b1 = add_link("B1", 100.0, M1, I1, g1);
    let b2 = add_link("B2", 200.0, M2, I2, g2);
    let b3 = add_link("B3", 300.0, M3, I3, g3);
    let b4 = add_link("B4", 400.0, M4, I4, g4);
    let b5 = add_link("B5", 500.0, M5, I5, g5);
    let b6 = add_link("B6", 600.0, M6, I6, g6);
    let b7 = add_link("B7", 700.0, M7, I7, g7);

    let drive = bld.add(
        "motor_rot",
        "Drive",
        50.0,
        100.0,
        &[
            ("mode", ch("Torque")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Const { v: MOM })),
            ("guide", ch("Revolute")),
        ],
    );
    bld.con(drive, "rotor", b1, "frame");
    bld.con(drive, "stator", gnd, "frame");

    let mut add_rev = |name: &str, x_ui: f32, pt: [f64; 2], a: u32, c: u32| {
        let j = bld.add(
            "revolute",
            name,
            x_ui,
            100.0,
            &[("loc_mode", ch("Absolute")), ("pos", v3(pt[0], pt[1], 0.0)), ("axis", v3(0.0, 0.0, 1.0))],
        );
        bld.con(j, "A", a, "frame");
        bld.con(j, "B", c, "frame");
    };

    add_rev("J_12", 150.0, p1, b1, b2);
    add_rev("J_23", 250.0, p2, b2, b3);
    add_rev("J_3G", 350.0, [XB, YB], b3, gnd);
    add_rev("J_5G", 450.0, [XA, YA], b5, gnd);
    add_rev("J_45", 550.0, p3, b4, b5);
    add_rev("J_43", 650.0, p2, b4, b3);
    add_rev("J_7G", 750.0, [XA, YA], b7, gnd);
    add_rev("J_67", 850.0, p4, b6, b7);
    add_rev("J_63", 950.0, p2, b6, b3);

    let sp = bld.add(
        "tsda",
        "Spring",
        300.0,
        200.0,
        &[("pa", v3(XC, YC, 0.0)), ("pb", v3(f_pt[0], f_pt[1], 0.0)), ("k", n(C0)), ("c", n(0.0)), ("l0", n(L0))],
    );
    bld.con(sp, "A", gnd, "frame");
    bld.con(sp, "B", b3, "frame");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.03;
    p.study.dt = dt;
    p.study.out_dt = 1e-4;
    p.study.integrator = Integrator::Hht;
    p.study.tol = 1e-10;
    p.study.substeps.mode = SteppingMode::Fixed;
    p
}

/// Extracts unwrapped generalized coordinates q = [β, θ, γ, φ, δ, ω, ε] at t = 0.03 s from a run.
fn extract_final_q(r: &CaseResult) -> [f64; 7] {
    let unwrap_yaw = |name: &str| -> f64 {
        let qw = channel(r, name, "quaternion w");
        let qx = channel(r, name, "quaternion x");
        let qy = channel(r, name, "quaternion y");
        let qz = channel(r, name, "quaternion z");
        let mut ang = 0.0_f64;
        for k in 0..qw.len() {
            let yaw = (2.0 * (qw[k] * qz[k] + qx[k] * qy[k])).atan2(1.0 - 2.0 * (qy[k] * qy[k] + qz[k] * qz[k]));
            if k == 0 {
                ang = yaw;
            } else {
                let mut d = yaw - ang;
                while d > PI {
                    d -= 2.0 * PI;
                }
                while d < -PI {
                    d += 2.0 * PI;
                }
                ang += d;
            }
        }
        ang
    };
    let psi0 = [Q0[0], Q0[0] + Q0[1], Q0[2], Q0[4] + Q0[3], Q0[4], Q0[6] + Q0[5], Q0[6]];
    let names = ["B1", "B2", "B3", "B4", "B5", "B6", "B7"];
    let mut psi = [0.0_f64; 7];
    for i in 0..7 {
        psi[i] = psi0[i] + unwrap_yaw(names[i]);
    }
    [psi[0], psi[1] - psi[0], psi[2], psi[3] - psi[4], psi[4], psi[5] - psi[6], psi[6]]
}

#[test]
fn andrews_squeezer_step_refinement() {
    let q_ref = reference_q_at_003();
    // Cross-check independent Lagrangian reference against converged 10-digit values
    assert!((q_ref[0] - 15.81077119).abs() < 1e-6, "reference β(0.03) = {}", q_ref[0]);
    assert!((q_ref[2] - 0.04082224).abs() < 1e-6, "reference γ(0.03) = {}", q_ref[2]);

    let dts = [2.0e-5, 1.0e-5, 5.0e-6];
    let mut max_errs = Vec::with_capacity(dts.len());
    for &dt in &dts {
        let p = build_andrews_model(dt);
        let r = run(&p, 0);
        assert!((*r.time.last().unwrap() - 0.03).abs() < 1e-9, "did not reach t = 0.03 s");
        let q_sim = extract_final_q(&r);
        let err_max = q_sim.iter().zip(&q_ref).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        max_errs.push((dt, err_max, q_sim));
    }

    // Monotonic step-refinement convergence (HHT-α ~2nd order)
    assert!(
        max_errs[1].1 < max_errs[0].1 && max_errs[2].1 < max_errs[1].1,
        "Andrews' squeezer error did not decrease under step refinement: {:?}",
        max_errs.iter().map(|(dt, e, _)| (*dt, *e)).collect::<Vec<_>>()
    );
    let order = (max_errs[1].1 / max_errs[2].1).log2();
    assert!(order > 1.7, "observed temporal convergence order {order:.2} below 1.7 (errors {:?})", max_errs);

    // Final finest step (dt = 5e-6 s) matches all 7 generalized coordinates within 1e-4 rad
    let (_, finest_max, q_finest) = max_errs[2];
    for i in 0..7 {
        close(q_finest[i], q_ref[i], 1e-4, &format!("Andrews' squeezer q_{} at t = 0.03 s", i + 1));
    }
    assert!(finest_max < 1e-4, "max coordinate error {finest_max:.3e} >= 1e-4");
}
