use crate::prelude::*;
use std::f64::consts::PI;

pub fn build() -> Project {
    let mut b = B::new(
        "Slewing beam",
        "After demo_MOD_slewing_beam: a flexible beam (Craig-Bampton reduced Euler beam) is welded to a hub driven by an angle motor through a smooth slewing manoeuvre; the tip vibrates. The hub is an imported STEP part with a clevis around the arm root (mass and inertia of a 3.14 kg solid drum of 0.1 m radius). Checks: the hub reaches 1.5 rad = 85.94 deg at 2 s (run: 85.944 deg); the 1.5 m arm (E = 70 GPa, I = 5.2e-10 m^4, rho A = 0.675 kg/m) then rings at the clamped-free first bending frequency 0.5596 / L^2 sqrt(EI / (rho A)) = 1.83 Hz (run: period 0.549 s = 1.82 Hz).",
    );
    let gnd = b.add("ground", "Ground", 80.0, 320.0, &[]);
    // mass and inertia of a solid drum of radius 0.1 m, height 0.1 m and 1000 kg/m^3; the CAD part is only drawn
    let (r, h) = (0.1f64, 0.1f64);
    let m = 1000.0 * PI * r * r * h;
    let it = m * (3.0 * r * r + h * h) / 12.0;
    let hub = b.add(
        "body",
        "Hub",
        260.0,
        160.0,
        &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(m)), ("inertia", v3(it, it, 0.5 * m * r * r))],
    );
    import_step(&mut b, hub, "slew_hub");
    let mot = b.add(
        "motor_rot",
        "SlewMotor",
        260.0,
        320.0,
        &[
            ("mode", ch("Angle")),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 2.0, y1: 1.5 })),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    let beam = b.add(
        "fe_line",
        "Arm",
        480.0,
        160.0,
        &[
            ("element", ch("Euler beam")),
            ("wy", n(0.005)),
            ("wz", n(0.05)),
            ("E", n(7e10)),
            ("rho", n(2700.0)),
            ("beta", n(1e-3)),
            ("reduce", Value::Bool(true)),
            ("n_modes", i(6)),
            ("gravity", Value::Bool(false)),
        ],
    );
    b.set_geom(beam, line_asset(vec![[0.1, 0.0, 0.0], [1.6, 0.0, 0.0]], vec![], 0.1));
    b.con(mot, "rotor", hub, "frame");
    b.con(mot, "stator", gnd, "frame");
    b.con(beam, "end A", hub, "frame");
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
