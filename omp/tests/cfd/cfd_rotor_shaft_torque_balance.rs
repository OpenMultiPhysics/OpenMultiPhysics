//! Shaft link of a CFD Rotor (actuator disk, 3D lattice, 48³ cells): a constant torque τ = 0.01 N·m from a torque
//! source spins a small shaft inertia (J = 1e-5 kg·m²) that carries the rotor of a 10 × 4.5 in propeller. The rotor
//! loads the shaft with the aerodynamic torque Q(ω) (channel 'torque': the drive torque the rotor takes, positive when
//! the drive turns it) and takes the power P = Q·ω (channel 'power'), so with Newton's third law for the shaft,
//!   J dω/dt = τ − Q   →   J ω(t) = τ t − ∫₀ᵗ Q dt          (angular impulse),
//!   ½ J ω(t)² = ∫₀ᵗ τ ω dt − ∫₀ᵗ P dt                      (energy: work of the source minus the aerodynamic power),
//!   Q(ω_∞) = τ                                               (steady state, torque balance), P = Q ω at every sample.
//! A sign error of the reaction torque or a missing one is not subtle: without it ∫Q dt (most of τ t once the rotor has spun up) is missing
//! from the impulse balance, and with the wrong sign the shaft would run away. At τ = 0.01 N·m the rotor settles at
//! a few thousand rpm (Q of this propeller is 0.01 … 0.08 N·m at 6000 rpm, so ω_∞ lies between 220 and 630 rad/s,
//! under the 7000 rpm of 'rpm_max'; the spin-up takes ≈ 0.5 s and the linearised approach rate 2τ/(J ω_∞) ≈ 4/s, so
//! the 2 s run is converged to e⁻⁸).
//! Tolerances: the balances are checked against the total impulse τ·t_end (2 % for the impulse, 3 % for the energy
//! relative to ∫τω dt): the sampled integrals use the trapezoid rule on 0.01 s outputs and the aerodynamic torque is
//! applied to the shaft one study step after it is computed (0.05 % of the run); 3 % on the steady torque balance (as
//! in `cfd_motor_drives_rotor`, the lattice's torque fluctuates at the percent level), 1e-6 on P = Q ω using the
//! rotor's own speed channel (evaluated at the same pre-Chrono step instant as torque and power).
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;

const TORQUE: f64 = 0.01;
const J: f64 = 1e-5;

#[test]
fn rotor_shaft_torque_balance() {
    if !crate::common::require_lbm() {
        return;
    }
    let mut b = B::new("Rotor shaft torque balance", "");
    let d = b.add(
        "cfd_domain",
        "Air",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(48)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("frame_px", i(16)),
            ("vol_cells", i(0)),
        ],
    );
    b.set_geom(d, box_asset("Air", [0.0; 3], [0.6, 0.6, 0.6], [0.0; 3]));
    let rot = b.add(
        "cfd_rotor",
        "Prop",
        100.0,
        0.0,
        &[("diameter", n(0.254)), ("pitch", n(0.114)), ("axis", v3(0.0, 0.0, 1.0)), ("rpm_max", n(7000.0))],
    );
    let sh = b.add("shaft", "Rotor", 200.0, 0.0, &[("inertia", n(J))]);
    let tq = b.add("torque_source", "Drive", 200.0, 100.0, &[("torque", f(FnSpec::Const { v: TORQUE }))]);
    b.con(tq, "out", sh, "shaft");
    b.con(rot, "shaft", sh, "shaft");
    b.con(rot, "domain", d, "objects");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 2.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);
    let w = channel(&r, "Rotor", "speed");
    let w_prop = channel(&r, "Prop", "speed");
    let q = channel(&r, "Prop", "torque");
    let pw = channel(&r, "Prop", "power");
    let t = &r.time;
    let k_end = t.len() - 1;
    assert!(w[k_end] > 100.0, "the rotor did not spin up: {} rad/s", w[k_end]);
    assert!(w[k_end] < 7000.0 * std::f64::consts::TAU / 60.0, "the rotor ran past its rpm_max: {} rad/s", w[k_end]);
    // power = torque × speed (rotor speed channel matches pre-step load evaluation), and tracks Chrono shaft speed within one step
    for k in 0..=k_end {
        let om = w_prop[k] * std::f64::consts::PI / 30.0;
        assert!(
            (pw[k] - q[k] * om).abs() <= 1e-6 * (1.0 + pw[k].abs()),
            "t = {} s: power {} W vs Q·ω = {} W",
            t[k],
            pw[k],
            q[k] * om
        );
        if k >= 1 {
            assert!(
                (w[k] - om).abs() <= (TORQUE / J) * p.study.dt * 1.1 + 1e-6 * (1.0 + w[k].abs()),
                "t = {} s: shaft ω {} vs rotor ω {}",
                t[k],
                w[k],
                om
            );
        }
    }
    assert!(
        rel(w_prop[k_end] * std::f64::consts::PI / 30.0, w[k_end]) < 1e-3,
        "steady rotor ω {} vs shaft ω {}",
        w_prop[k_end] * std::f64::consts::PI / 30.0,
        w[k_end]
    );
    let trapz =
        |y: &dyn Fn(usize) -> f64| (1..=k_end).map(|k| 0.5 * (y(k) + y(k - 1)) * (t[k] - t[k - 1])).sum::<f64>();
    // angular impulse
    let int_q = trapz(&|k| q[k]);
    let impulse = TORQUE * t[k_end];
    assert!(int_q > 0.3 * impulse, "the rotor took almost no torque: ∫Q dt = {int_q} N·m·s of {impulse} N·m·s");
    let jw = J * w[k_end];
    assert!(
        (jw - (impulse - int_q)).abs() < 0.02 * impulse,
        "J ω = {jw} N·m·s vs τ t − ∫Q dt = {} N·m·s (τ t = {impulse}, ∫Q dt = {int_q})",
        impulse - int_q
    );
    // energy
    let work = trapz(&|k| TORQUE * w[k]);
    let aero = trapz(&|k| pw[k]);
    let ke = 0.5 * J * w[k_end] * w[k_end];
    assert!(
        (ke - (work - aero)).abs() < 0.03 * work,
        "½ J ω² = {ke} J vs ∫τω dt − ∫P dt = {} J (work {work} J, aerodynamic {aero} J)",
        work - aero
    );
    // steady torque balance over the last 0.4 s
    let n0 = t.iter().position(|x| *x >= 1.6).unwrap();
    let q_mean = q[n0..].iter().sum::<f64>() / (q.len() - n0) as f64;
    assert!(rel(q_mean, TORQUE) < 0.03, "steady rotor torque {q_mean} N·m vs source torque {TORQUE} N·m");
}
