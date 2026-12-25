use crate::prelude::*;
use std::f64::consts::PI;

pub fn build() -> Project {
    let mut b = B::new(
        "Rotating blade",
        "After demo_FEA_beams_rotor: a hub driven by a speed motor spins a blade of tapered Timoshenko (FPM) elements; centrifugal stiffening raises the blade frequencies. Checks: the hub reaches 20 rad/s at 2 s, so the 3 m blade tip (r = 3.2 m) moves at 64 m/s (run: 63.8 m/s); the centrifugal tension at the root is rho A Omega^2 (r_tip^2 - r_root^2) / 2 = 16.2 kg/m * 400 / s^2 * (10.24 - 0.04) m^2 / 2 = 33.0 kN (run: peak 33.1 kN, 32.7 kN at the end). The hub is an imported STEP part (drum, root cuff around the blade, counterweight) with the mass and inertia of a solid steel drum of 0.2 m radius and 0.1 m height (98 kg).",
    );
    let gnd = b.add("ground", "Ground", 80.0, 320.0, &[]);
    // mass and inertia of a solid steel drum of radius 0.2 m and height 0.1 m; the CAD part is only drawn
    let (r, h) = (0.2f64, 0.1f64);
    let m = 7800.0 * PI * r * r * h;
    let it = m * (3.0 * r * r + h * h) / 12.0;
    let hub = b.add(
        "body",
        "Hub",
        260.0,
        160.0,
        &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(m)), ("inertia", v3(it, it, 0.5 * m * r * r))],
    );
    import_step(&mut b, hub, "blade_hub");
    let mot = b.add(
        "motor_rot",
        "Drive",
        260.0,
        320.0,
        &[
            ("mode", ch("Speed")),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 2.0, y1: 20.0 })),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    let blade = b.add(
        "fe_line",
        "Blade",
        480.0,
        160.0,
        &[
            ("element", ch("Tapered Timoshenko beam (FPM)")),
            ("wy", n(0.3)),
            ("wz", n(0.02)),
            ("E", n(7e10)),
            ("rho", n(2700.0)),
            ("beta", n(1e-3)),
            ("ydir", v3(0.0, 0.0, 1.0)),
            ("gravity", Value::Bool(false)),
        ],
    );
    b.set_geom(blade, line_asset(vec![[0.2, 0.0, 0.0], [3.2, 0.0, 0.0]], vec![], 0.25));
    b.con(mot, "rotor", hub, "frame");
    b.con(mot, "stator", gnd, "frame");
    b.con(blade, "end A", hub, "frame");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
