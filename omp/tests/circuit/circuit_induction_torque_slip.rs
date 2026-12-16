//! Induction machine on a stiff 400 V / 50 Hz sine supply at a held speed (rotor inertia 10⁶ kg·m²): the
//! steady-state torque equals the inverse-Γ equivalent circuit, Z = R_s + jω_s·L_σ + (jω_s·L_M ∥ R_R/s),
//! I_R = I_s·jω_s·L_M/(jω_s·L_M + R_R/s), T = 1.5·p·|I_R|²·R_R/(s·ω_s) (peak-value phasors), for motoring,
//! high-slip and generating operation.

use crate::common::*;
use num_complex::Complex64;

fn torque_at(slip: f64) -> (f64, f64) {
    let (pp, rs, rr, ls, lm) = (2.0, 3.7, 2.1, 0.021, 0.224);
    let vm = 400.0 * (2.0f64 / 3.0).sqrt();
    let ws = 2.0 * std::f64::consts::PI * 50.0;
    let mut b = B::new("im", "");
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let m =
        b.add("el_induction", "Motor", 0.0, 0.0, &[("j", n(1e6)), ("b", n(0.0)), ("w0", n((1.0 - slip) * ws / pp))]);
    for (ph, deg) in [("a", 0.0), ("b", -120.0), ("c", 120.0)] {
        let v = b.add(
            "el_vsource",
            &format!("V{ph}"),
            0.0,
            0.0,
            &[("wave", ch("Sine")), ("amp", n(vm)), ("freq", n(50.0)), ("phase", n(deg + 90.0))],
        );
        b.con(v, "n", g, "p");
        b.con(v, "p", m, ph);
    }
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1.0;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-3;
    let r = run(&p, 0);
    let te = last(&r, "Motor", "electromagnetic torque");
    let j = Complex64::i();
    let rrs = Complex64::new(rr / slip, 0.0);
    let zm = j * ws * lm;
    let z = rs + j * ws * ls + zm * rrs / (zm + rrs);
    let is = Complex64::new(vm, 0.0) / z;
    let ir = is * zm / (zm + rrs);
    let exact = 1.5 * pp * ir.norm_sqr() * rr / (slip * ws);
    (te, exact)
}

#[test]
fn induction_torque_slip_curve() {
    for s in [0.02, 0.05, 0.2, -0.03] {
        let (te, exact) = torque_at(s);
        println!("slip {s}: {te} N·m vs {exact} N·m");
        assert!(rel(te, exact) < 0.01, "slip {s}: {te} vs {exact}");
    }
}
