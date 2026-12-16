//! Energy audit of an electro-mechanical-thermal chain: a 24 V source runs up a DC motor coupled to a Chrono
//! flywheel (J = 1 g·m², viscous friction b = 10⁻⁴ N·m·s from a DC machine braking into a resistor); the copper loss heats an adiabatic 50 J/K winding mass.
//! ∫V·i dt = ½·J·ω² + ∫b·ω² dt + ∫i²·R dt + ½·L·i², and C·ΔT = ∫i²·R dt (0.5 %).

use crate::common::*;

#[test]
fn energy_audit_motor_flywheel() {
    let (v, k, ra, la, j, bf, c) = (24.0, 0.06, 0.5, 1.5e-3, 1e-3, 1e-4, 50.0);
    let mut b = B::new("energy audit", "");
    let src = b.add("el_vsource", "V", 0.0, 0.0, &[("dc", n(v))]);
    let am = b.add("el_ammeter", "Supply", 0.0, 0.0, &[]);
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let m = b.add(
        "el_dc_motor",
        "Motor",
        0.0,
        0.0,
        &[
            ("preset", ch("Custom")),
            ("ra", n(ra)),
            ("la", n(la)),
            ("k", n(k)),
            ("thermal", Value::Bool(true)),
            ("c_th", n(0.0)),
            ("alpha_r", n(0.0)),
        ],
    );
    let sh = b.add("shaft", "Flywheel", 0.0, 0.0, &[("inertia", n(j))]);
    // viscous friction b = k2²/(R2 + R_L): a small DC machine braking into a resistor
    let fr = b.add(
        "el_dc_motor",
        "Brake",
        0.0,
        0.0,
        &[("preset", ch("Custom")), ("ra", n(1.0)), ("la", n(1e-5)), ("k", n(0.02))],
    );
    let rl = b.add("el_resistor", "RL", 0.0, 0.0, &[("r", n(3.0))]);
    b.con(fr, "p", rl, "p");
    b.con(fr, "n", g, "p");
    b.con(rl, "n", g, "p");
    let mass = b.add("th_mass", "Winding", 0.0, 0.0, &[("c", n(c)), ("T0", n(300.0))]);
    b.con(src, "p", am, "p");
    b.con(am, "n", m, "p");
    b.con(src, "n", g, "p");
    b.con(m, "n", g, "p");
    b.con(m, "shaft", sh, "shaft");
    b.con(fr, "shaft", sh, "shaft");
    b.con(m, "heat", mass, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 1e-3;
    let r = run(&p, 0);
    let e_in = last(&r, "Supply", "energy");
    let w = channel(&r, "Flywheel", "speed");
    let pcu = channel(&r, "Motor", "copper loss");
    let trap =
        |y: &[f64]| r.time.windows(2).zip(y.windows(2)).map(|(t, y)| 0.5 * (y[0] + y[1]) * (t[1] - t[0])).sum::<f64>();
    // energy the brake takes from the shaft (its mechanical power is negative while generating) ≈ ∫b·ω² dt
    let e_fric = -trap(&channel(&r, "Brake", "mechanical power"));
    let e_visc = trap(&w.iter().map(|x| bf * x * x).collect::<Vec<_>>());
    assert!(rel(e_fric, e_visc) < 0.01, "brake {e_fric} J vs ∫b·ω² {e_visc} J");
    let e_cu = trap(&pcu);
    let wl = *w.last().unwrap();
    let il = last(&r, "Motor", "armature current");
    let e_kin = 0.5 * j * wl * wl;
    let e_mag = 0.5 * la * il * il;
    let e_heat = c * (last(&r, "Winding", "temperature") - 300.0);
    println!("in {e_in} J = kinetic {e_kin} + friction {e_fric} + copper {e_cu} (heat {e_heat}) + magnetic {e_mag}");
    assert!(rel(e_kin + e_fric + e_heat + e_mag, e_in) < 5e-3, "balance {} vs {e_in}", e_kin + e_fric + e_heat + e_mag);
    assert!(rel(e_heat, e_cu) < 5e-3, "heat {e_heat} vs copper loss {e_cu}");
}
