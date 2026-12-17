//! Dzhanibekov / intermediate-axis theorem: torque-free asymmetric rigid rotor with principal
//! moments of inertia I = (1, 2, 3) kg·m² started at ω(0) = (0.01, 1.0, 0.0) rad/s (1 % transverse
//! perturbation about the unstable intermediate axis y), in zero gravity.
//!
//! Analytic reference (Landau & Lifshitz, *Mechanics*, §37; Euler's torque-free rigid-body
//! equations):
//! * Conserved kinetic energy: T = ½ (I₁ ω₁² + I₂ ω₂² + I₃ ω₃²) = 1.00005 J.
//! * Conserved angular momentum magnitude: |L| = √(I₁² ω₁² + I₂² ω₂² + I₃² ω₃²) = √4.0001 N·m·s.
//! * Since 2 I₁ T < L² < 2 I₂ T, the intermediate-axis body-frame component ω₂(t) = ω_y,body(t)
//!   executes periodic sign reversals with exact Jacobi elliptic modulus
//!   k² = [(I₃ − I₂)(L² − 2 I₁ T)] / [(I₂ − I₁)(2 I₃ T − L²)] = 0.999900009999...,
//!   complete elliptic integral K(k) = 5.99163933 (evaluated via AGM), and time scale
//!   τ = √[I₁ I₂ I₃ / ((I₂ − I₁)(2 I₃ T − L²))] = 1.73196421 s.
//! * Exact half-period between consecutive zero-crossings of ω₂(t) (180° flip interval):
//!   T_flip = 2 K(k) τ = 20.75461 s, with the first zero-crossing at T_flip / 2 = 10.37731 s.
//!
//! Verified with explicit `SteppingMode::Fixed` (dt = 2 ms, tol = 1e-11, t_end = 45 s) under both
//! `Integrator::Hht` and energy-conserving average-acceleration `Integrator::Newmark` (γ = 0.5,
//! β = 0.25): flip interval and first crossing within 0.5 % (measured < 0.02 %), kinetic energy
//! and angular momentum (both |L| and world vector components) conserved to 1e-6 (measured ~3–6e-7).

use crate::common::*;
use omp::model::SteppingMode;

/// Complete elliptic integral of the first kind K(m) (with parameter m = k² ∈ [0, 1)) via the
/// arithmetic–geometric mean (Gauss AGM, machine precision in < 10 iterations).
fn elliptic_k(m: f64) -> f64 {
    let mut a = 1.0_f64;
    let mut b = (1.0 - m).sqrt();
    for _ in 0..32 {
        let an = 0.5 * (a + b);
        let bn = (a * b).sqrt();
        a = an;
        b = bn;
        if (a - b).abs() < 1e-15 * a {
            break;
        }
    }
    std::f64::consts::FRAC_PI_2 / a
}

/// Rotates a world-frame vector `v` into the body frame using unit quaternion `(qw, qx, qy, qz)`
/// representing body-to-world orientation (v_body = R(q)ᵀ v_world).
fn world_to_body(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [qw, qx, qy, qz] = q;
    let r00 = 1.0 - 2.0 * (qy * qy + qz * qz);
    let r01 = 2.0 * (qx * qy - qw * qz);
    let r02 = 2.0 * (qx * qz + qw * qy);
    let r10 = 2.0 * (qx * qy + qw * qz);
    let r11 = 1.0 - 2.0 * (qx * qx + qz * qz);
    let r12 = 2.0 * (qy * qz - qw * qx);
    let r20 = 2.0 * (qx * qz - qw * qy);
    let r21 = 2.0 * (qy * qz + qw * qx);
    let r22 = 1.0 - 2.0 * (qx * qx + qy * qy);
    [
        r00 * v[0] + r10 * v[1] + r20 * v[2],
        r01 * v[0] + r11 * v[1] + r21 * v[2],
        r02 * v[0] + r12 * v[1] + r22 * v[2],
    ]
}

/// Rotates a body-frame vector `v` into the world frame using unit quaternion `(qw, qx, qy, qz)`.
fn body_to_world(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [qw, qx, qy, qz] = q;
    let r00 = 1.0 - 2.0 * (qy * qy + qz * qz);
    let r01 = 2.0 * (qx * qy - qw * qz);
    let r02 = 2.0 * (qx * qz + qw * qy);
    let r10 = 2.0 * (qx * qy + qw * qz);
    let r11 = 1.0 - 2.0 * (qx * qx + qz * qz);
    let r12 = 2.0 * (qy * qz - qw * qx);
    let r20 = 2.0 * (qx * qz - qw * qy);
    let r21 = 2.0 * (qy * qz + qw * qx);
    let r22 = 1.0 - 2.0 * (qx * qx + qy * qy);
    [
        r00 * v[0] + r01 * v[1] + r02 * v[2],
        r10 * v[0] + r11 * v[1] + r12 * v[2],
        r20 * v[0] + r21 * v[1] + r22 * v[2],
    ]
}

fn run_flip_case(label: &str, integrator: Integrator, newmark_symp: bool) {
    let (i1, i2, i3) = (1.0_f64, 2.0_f64, 3.0_f64);
    let w0 = [0.01_f64, 1.0_f64, 0.0_f64];
    let t_exact = 0.5 * (i1 * w0[0].powi(2) + i2 * w0[1].powi(2) + i3 * w0[2].powi(2));
    let l0_vec = [i1 * w0[0], i2 * w0[1], i3 * w0[2]];
    let l2_exact = l0_vec[0].powi(2) + l0_vec[1].powi(2) + l0_vec[2].powi(2);
    let l_exact = l2_exact.sqrt();

    // Jacobi elliptic flip interval (Landau & Lifshitz §37)
    let m = ((i3 - i2) * (l2_exact - 2.0 * i1 * t_exact)) / ((i2 - i1) * (2.0 * i3 * t_exact - l2_exact));
    let tau = (i1 * i2 * i3 / ((i2 - i1) * (2.0 * i3 * t_exact - l2_exact))).sqrt();
    let t_flip_exact = 2.0 * elliptic_k(m) * tau;
    let t_first_exact = 0.5 * t_flip_exact;
    assert!((t_flip_exact - 20.75461).abs() < 1e-4, "analytic T_flip sanity: {t_flip_exact}");
    assert!((t_first_exact - 10.37731).abs() < 1e-4, "analytic first crossing sanity: {t_first_exact}");

    let mut bld = B::new("Intermediate-axis rotor", "");
    let rotor = bld.add(
        "body",
        "Rotor",
        0.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(i1, i2, i3)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("angvel", v3(w0[0], w0[1], w0[2])),
            ("collide", b(false)),
        ],
    );
    bld.set_geom(rotor, box_asset("Rotor", [0.0; 3], [0.2, 0.14, 0.08], [0.0; 3]));
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 45.0;
    p.study.dt = 2e-3;
    p.study.out_dt = 0.02;
    p.study.integrator = integrator;
    if newmark_symp {
        p.study.newmark_gamma = Some(0.5);
        p.study.newmark_beta = Some(0.25);
    }
    p.study.tol = 1e-11;
    p.study.substeps.mode = SteppingMode::Fixed;

    let res = run(&p, 0);
    let wx = channel(&res, "Rotor", "angular velocity x");
    let wy = channel(&res, "Rotor", "angular velocity y");
    let wz = channel(&res, "Rotor", "angular velocity z");
    let qw = channel(&res, "Rotor", "quaternion w");
    let qx = channel(&res, "Rotor", "quaternion x");
    let qy = channel(&res, "Rotor", "quaternion y");
    let qz = channel(&res, "Rotor", "quaternion z");
    let ke_ch = channel(&res, "Rotor", "kinetic energy");

    let mut wb_y = Vec::with_capacity(res.time.len());
    let mut max_dt_rel = 0.0_f64;
    let mut max_dl_rel = 0.0_f64;
    let mut max_dl_vec_rel = 0.0_f64;

    for k in 0..res.time.len() {
        let q = [qw[k], qx[k], qy[k], qz[k]];
        let wb = world_to_body(q, [wx[k], wy[k], wz[k]]);
        wb_y.push(wb[1]);

        let ke = 0.5 * (i1 * wb[0].powi(2) + i2 * wb[1].powi(2) + i3 * wb[2].powi(2));
        max_dt_rel = max_dt_rel.max((ke - t_exact).abs() / t_exact);
        max_dt_rel = max_dt_rel.max((ke_ch[k] - t_exact).abs() / t_exact);

        let lb = [i1 * wb[0], i2 * wb[1], i3 * wb[2]];
        let l_mag = (lb[0].powi(2) + lb[1].powi(2) + lb[2].powi(2)).sqrt();
        max_dl_rel = max_dl_rel.max((l_mag - l_exact).abs() / l_exact);

        let lw = body_to_world(q, lb);
        let dl_vec = ((lw[0] - l0_vec[0]).powi(2) + (lw[1] - l0_vec[1]).powi(2) + (lw[2] - l0_vec[2]).powi(2)).sqrt();
        max_dl_vec_rel = max_dl_vec_rel.max(dl_vec / l_exact);
    }

    let mut crossings = Vec::new();
    for k in 1..res.time.len() {
        if wb_y[k - 1] * wb_y[k] < 0.0 {
            let frac = wb_y[k - 1].abs() / (wb_y[k - 1].abs() + wb_y[k].abs());
            crossings.push(res.time[k - 1] + frac * (res.time[k] - res.time[k - 1]));
        }
    }
    assert!(
        crossings.len() >= 2,
        "{label}: expected at least 2 sign flips of body-frame ω_y in 45 s, got {crossings:?}"
    );
    let t_first = crossings[0];
    let t_flip = crossings[1] - crossings[0];

    assert_rel_close(t_first, t_first_exact, 5e-3, &format!("{label} first ω_y sign flip"));
    assert_rel_close(t_flip, t_flip_exact, 5e-3, &format!("{label} flip interval T_flip"));
    assert!(
        max_dt_rel < 1e-6,
        "{label}: relative kinetic energy drift {max_dt_rel:.3e} exceeds 1e-6 (T0 = {t_exact})"
    );
    assert!(
        max_dl_rel < 1e-6,
        "{label}: relative angular momentum magnitude drift {max_dl_rel:.3e} exceeds 1e-6 (|L0| = {l_exact})"
    );
    assert!(
        max_dl_vec_rel < 1e-6,
        "{label}: relative world angular momentum vector drift {max_dl_vec_rel:.3e} exceeds 1e-6"
    );
}

#[test]
fn intermediate_axis_flip() {
    run_flip_case("HHT", Integrator::Hht, false);
    run_flip_case("Newmark(0.5,0.25)", Integrator::Newmark, true);
}
