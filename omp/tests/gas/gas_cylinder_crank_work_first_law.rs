//! Motored cylinder on a Chrono crank shaft with Woschni wall heat transfer: the energy the speed motor feeds into the
//! crank over one cycle equals the work of the gas on the piston, ∮(p − p_cc)·dV, and (first law of the closed gas)
//! the heat lost to the wall plus the change of the internal energy.
//!
//! Setup: bore = stroke = 86 mm, rod 145 mm, CR 10, valves shut (zero lift, so the mass is constant), air starting at
//! 1 bar, 300 K, Woschni heat transfer; the crank shaft (J = 0.1 kg·m²) is held at 1200 rpm by a speed motor, so the
//! motor power is the shaft power of the cylinder link. The window 0.1 – 0.2 s is one full 720° cycle (1200 rpm =
//! 20 rev/s) that starts and ends at the same crank angle and volume. Outputs every 40 μs (0.29° of crank angle) so
//! that ∮p dV is resolved.
//!
//! References:
//! * Crank torque of the cylinder: M = (p − p_cc)·A_piston·dx/dθ (component help), so over one cycle the work on the
//!   piston is ∮(p − p_cc)·dV and, as ∮dV = 0, = ∮p·dV. The motor holds the speed against the gas torque, so its
//!   energy is E_motor = −∮p dV (the heat loss makes it positive). Tolerance: 1 % of the compression work
//!   |W_c| = −∫p dV over the dV < 0 part (≈ 430 J), because the cycle integral is a small difference of two large
//!   numbers: the net value is about 11 J, so 1 % of W_c is 4 J (observed difference 0.9 J, the finite-difference
//!   dV/dt at 0.3° of crank angle).
//! * First law of the closed gas, rigid walls apart from the piston: dU = −p dV − δQ_loss, so over the window
//!   E_motor = −∮p dV = Q_loss + ΔU, with Q_loss = ∫ 'wall heat loss' dt (the step-mean heat flow, W, positive out of
//!   the gas) and ΔU = m·(e(T_end) − e(T_start)) with the NASA polynomials of the solver. Tolerance 3 % of E_motor
//!   (observed 0.1 %): the energy channels are step means integrated by the trapezoid rule at the output interval.
//! * Sign: the motor does net positive work (it covers the heat loss; without heat loss it would be zero, see the
//!   adiabatic motoring test).

use crate::common::*;

const RPM: f64 = 1200.0;

#[test]
fn motored_cylinder_shaft_energy_is_the_pv_work_and_balances_heat_loss_and_internal_energy() {
    let w = RPM * std::f64::consts::PI / 30.0;
    let mut b = B::new("motored cylinder on a speed-controlled crank", "");
    let cyl = b.add(
        "gas_cylinder",
        "Cylinder",
        100.0,
        100.0,
        &[
            ("bore", n(0.086)),
            ("stroke", n(0.086)),
            ("rod", n(0.145)),
            ("cr", n(10.0)),
            ("phase", n(-180.0)),
            ("iv_lift", n(0.0)),
            ("ev_lift", n(0.0)),
            ("comb", ch("Motored (no combustion)")),
            ("ht", ch("Woschni")),
            ("p0", n(1e5)),
            ("T0", n(300.0)),
            ("comp", ch("Air (Gas Setup oxidizer)")),
        ],
    );
    let crank = b.add("shaft", "Crank", 100.0, 300.0, &[("inertia", n(0.1)), ("speed0", n(w))]);
    let dyno = b.add("motor_speed", "Dyno", 300.0, 300.0, &[("speed", f(FnSpec::Const { v: w }))]);
    b.con(cyl, "crank", crank, "shaft");
    b.con(dyno, "out", crank, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.2;
    s.dt = 2e-5;
    s.out_dt = 4e-5;
    let r = run(&b.p, 0);

    let t = &r.time;
    let (pw, p, v, q, tg, m) = (
        channel(&r, "Dyno", "power"),
        channel(&r, "Cylinder", "pressure"),
        channel(&r, "Cylinder", "volume"),
        channel(&r, "Cylinder", "wall heat loss (step mean)"),
        channel(&r, "Cylinder", "temperature"),
        channel(&r, "Cylinder", "mass"),
    );
    let i0 = t.iter().position(|x| *x >= 0.1 - 1e-9).expect("window start");
    let i1 = t.len() - 1;
    assert!(
        (v[i0] - v[i1]).abs() < 1e-3 * v[i0],
        "the window is not a whole number of cycles: V = {} -> {} m³",
        v[i0],
        v[i1]
    );
    let trap =
        |y: &dyn Fn(usize) -> f64| -> f64 { (i0..i1).map(|k| 0.5 * (y(k) + y(k + 1)) * (t[k + 1] - t[k])).sum() };
    // dV/dt by central differences of the output history
    let dvdt = |k: usize| -> f64 {
        let (a, b) = (k.max(1) - 1, (k + 1).min(t.len() - 1));
        (v[b] - v[a]) / (t[b] - t[a])
    };
    let e_motor = trap(&|k| pw[k]);
    let w_pv = trap(&|k| p[k] * dvdt(k)); // ∮ p dV
    let w_comp = -trap(&|k| (p[k] * dvdt(k)).min(0.0)); // compression work, > 0
    let q_loss = trap(&|k| q[k]);
    let dm = (m[i1] - m[i0]).abs() / m[i1];
    assert!(dm < 1e-6, "the gas mass changes by {dm:.1e} with the valves shut");
    assert!(w_comp > 300.0, "compression work {w_comp} J");

    assert!(e_motor > 0.0, "net motor energy {e_motor} J: the motor must cover the heat loss");
    assert!(
        (e_motor + w_pv).abs() < 0.01 * w_comp,
        "motor energy {e_motor} J vs −∮p dV = {} J (1 % of the compression work {w_comp} J is {} J)",
        -w_pv,
        0.01 * w_comp
    );
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let air = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let du = m[i1] * (air.e(tg[i1]) - air.e(tg[i0]));
    assert!(q_loss > 0.0, "heat loss {q_loss} J");
    assert_rel_below(e_motor, q_loss + du, 0.03, &format!("motor energy vs Q_loss + ΔU = {q_loss} + {du} J"));
}
