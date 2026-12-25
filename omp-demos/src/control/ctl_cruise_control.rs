use crate::prelude::*;

/// Cruise control of a 1500 kg car on a 3° slope: a PID Controller sets the force of a Linear Actuator (Force control)
/// to hold 25 m/s through a grade step (3° → 6° at t = 60 s). Steady force F = m·g·sin θ + c·v (1145 N, then 1913 N);
/// P-only offset v = (K_p·r − F_grade)/(K_p + c) (23.595 m/s, then 22.653 m/s) against zero error with integral action.
pub fn build() -> Project {
    let mut b = B::new(
        "Cruise control - PID speed hold on a slope through a linear actuator",
        "Cruise control of a 1500 kg car on a 3° slope: the PID Controller 'CruisePID' (no interfaces: it names the measured channel and the driven input in its attributes) sets the force of a Linear Actuator in Force control (positive up the slope) to hold 25 m/s (90 km/h). Plant: m·v' = F − c·v − m·g·sin θ, with the linearized aerodynamic and rolling drag c = 15 N·s/m (375 N at 25 m/s) as a damper to the ground and a 'Hill' force that raises the grade from 3° to 6° (an extra m·g·(sin 6° − sin 3°) = 768 N) at t = 60 s. The force is limited to 0–3000 N (maximum acceleration about 1.5 m/s² on the slope, no braking). Two cases (case parameter [ki]): PI (K_p = 800 N·s/m, K_i = 80 N/m, T_i = 10 s) and P only (K_i = 0). \
         Analytic check: the actuator force balances slope and drag, F = m·g·sin θ + c·v = 770 + 375 = 1145 N on the 3° slope and 1913 N after the grade step (1538 N of grade force). PI: zero speed error (run: below 0.004 m/s before and after the step; force 1146 N and 1913 N). P only: v = (K_p·r − F_grade)/(K_p + c) = 23.595 m/s (error 1.405 m/s) before the step and 22.653 m/s (error 2.347 m/s) after it (run: 23.595 and 22.653 m/s), approached with the time constant m/(K_p + c) = 1.84 s. Start from rest: the force is saturated at 3000 N until the speed reaches 21.3 m/s (t = 15.5 s); with PI the integrator is held at zero meanwhile (anti-windup), the speed does not overshoot (peak 24.997 m/s) and passes 24 m/s at 19.9 s; without anti-windup (clear the option in CruisePID) the integral term would wind up to about 17.8 kN and the speed overshoot to 37.8 m/s (136 km/h) at t = 30 s. PI step response: the closed-loop poles solve m·s² + (c + K_p)·s + K_i = 0, s = −0.129 and −0.415 1/s (dominant time constant 7.8 s); after the grade step the speed dips by ΔF/(m·(p₂ − p₁))·(e^(p₁·t*) − e^(p₂·t*)) = 0.73 m/s about 4 s later (run: 0.73 m/s) and is back within ±0.25 m/s after 15.4 s. Look at Drive | speed and force, CruisePID | output and integral term, with both cases overlaid.",
    );
    b.note(80.0, 40.0, "CruisePID measures Drive | speed and sets Drive | fn, the actuator force (no wires: both are named in its attributes). Cases: PI and P only.");

    // slope: the actuator axis and the car lie 3° above the horizontal, gravity points down (-z)
    let th = 3.0_f64.to_radians();
    let (m_car, g, c_drag) = (1500.0, 9.81, 15.0);
    let axis = (th.cos(), th.sin());
    let gnd = b.add("ground", "Ground", 150.0, 400.0, &[]);
    let car = b.add(
        "body",
        "Car",
        400.0,
        220.0,
        // the drawn body does not set the mass properties: those of a 4.2 x 1.4 x 1.8 m box about its centre
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_car)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(650.0, 2610.0, 2450.0)),
            ("pos", v3(0.0, 0.0, 0.8)),
            // the part is drawn with y up: stand it on its wheels and pitch it nose up
            ("rot", v3(90.0, -3.0, 0.0)),
        ],
    );
    import_step(&mut b, car, "car_sedan");
    let drive = b.add("motor_lin", "Drive", 150.0, 220.0, &[("mode", ch("Force")), ("axis", v3(axis.0, 0.0, axis.1)), ("fn", f(FnSpec::Const { v: 0.0 }))]);
    // drag: damper along the slope between the car and a point of the ground behind it
    let drag = b.add("tsda", "Drag", 400.0, 390.0, &[("pt_mode", ch("Absolute")), ("pa", v3(0.0, 0.0, 0.8)), ("pb", v3(-0.5 * axis.0, 0.0, 0.8 - 0.5 * axis.1)), ("k", n(0.0)), ("c", n(c_drag)), ("l0", n(0.5))]);
    // grade step: extra force against the motion along the slope, m·g·(sin 6° − sin 3°)
    let d_f = m_car * g * (6.0_f64.to_radians().sin() - th.sin());
    let hill = b.add(
        "force",
        "Hill",
        650.0,
        220.0,
        &[("type", ch("Force")), ("mode", ch("Direction × f(t)")), ("dir", v3(-axis.0, 0.0, -axis.1)), ("fn", f(FnSpec::Step { t0: 60.0, y0: 0.0, t1: 60.5, y1: d_f })), ("point", v3(0.0, 0.0, 0.8))],
    );
    b.con(drive, "slider", car, "frame");
    b.con(drive, "guide", gnd, "frame");
    b.con(drag, "A", car, "frame");
    b.con(drag, "B", gnd, "frame");
    b.con(hill, "to", car, "frame");

    // speed controller: force [N], 0 to 3 kN; K_i is the case parameter [ki]
    b.add(
        "ctl_pid",
        "CruisePID",
        150.0,
        40.0,
        &[
            ("meas", Value::Text("Drive | speed".into())),
            ("sp", f(FnSpec::Const { v: 25.0 })),
            ("target", Value::Text("Drive | fn".into())),
            ("kp", n(800.0)),
            ("ki", Value::Param("ki".into())),
            ("u_min", n(0.0)),
            ("u_max", n(3000.0)),
        ],
    );

    b.p.cases.cases = vec![omp_core::model::Case::new("PI controller"), omp_core::model::Case::new("P only")];
    b.p.cases.params = vec![omp_core::model::CaseParam { name: "ki".into(), unit: "N/m".into(), description: "integral gain K_i of the speed controller".into(), values: vec![80.0, 0.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 120.0;
    s.dt = 0.01;
    s.out_dt = 0.1;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}
