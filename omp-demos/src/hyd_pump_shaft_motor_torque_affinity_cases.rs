#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Centrifugal pump on a Chrono shaft (Drive = Shaft): a speed motor turns the pump shaft at 2400, 3000 or 3600 rpm (cases), the pump (20 m shut-off head, 90 L/min free delivery and 60 L/min best-efficiency
/// flow at the rated 3000 rpm, peak efficiency 0.65) pumps water from a sump through a 10 mm orifice (C_d 0.7) back to the sump. The operating point is the intersection of the pump curve with the orifice
/// curve: H_p = H0 s^2 - H0 (Q/Q_max)^2 (affinity laws, s = n/n_rated) and H = Q^2/(2 g (C_d A)^2). The shaft power is P = rho g Q H/eta, the load torque of the shaft is P/omega, and by the
/// affinity laws Q scales with n, H with n^2, P with n^3 and the torque with n^2 (Sulzer / Karassik, Pump Handbook).
pub fn build() -> Project {
    let mut b = B::new(
        "Centrifugal pump on a Chrono shaft - shaft power, torque and the affinity laws (cases)",
        concat!(
            "A speed motor (Chrono motor_speed on a 0.005 kg m^2 shaft) drives a pump with Drive = 'Shaft (shaft interface)' at 2400, 3000 and 3600 rpm (cases); the pump takes water at 20 degC from a 1 bar sump, delivers through a 10 mm orifice (C_d = 0.7) back to a 1 bar reservoir. Pump: quadratic head curve H = 20 m (1 - (Q/90 L/min)^2) at the rated 3000 rpm, efficiency eta = 0.65 (2x - x^2) with x = Q/(s 60 L/min), motor efficiency 0.9; the pump loads the shaft with its torque P_shaft/omega.
",
            "Analytic check at 3000 rpm: solving H0 (1 - (Q/Q_max)^2) = Q^2/(2 g (C_d A)^2) gives Q = 52.87 L/min and H = 13.10 m (simulated 52.79 L/min and 13.09 m, -0.15 %), efficiency 0.65 (2x - x^2) = 0.6406 at x = 0.880 (simulated 0.6406), shaft power P = rho g Q H/eta = 176.0 W (simulated 175.96 W), shaft torque P/omega = 0.5601 N m (simulated 0.5601 N m, the reaction torque of the speed motor is the same), electrical power P/0.9 = 195.5 W and a temperature rise of the water of (P - P_hyd)/(m cp) = 0.017 K. Affinity laws (the head curve scales with s^2, the orifice curve is fixed, so the operating point moves along the system curve): the flows of 42.22, 52.79 and 63.36 L/min are in the ratio 0.8 : 1 : 1.2, the heads of 8.37, 13.09 and 18.85 m scale with s^2 (0.64 : 1 : 1.44), the shaft powers of 90.0, 176.0 and 304.2 W with s^3 (0.512 : 1 : 1.728) and the torques of 0.358, 0.560 and 0.807 N m with s^2, all within 0.1 %.",
        ),
    );
    let sump = b.add(
        "hyd_ambient",
        "Sump",
        0.0,
        0.0,
        &[
            ("fluid", ch("Water")),
            ("p", fc(1.0)),
            ("T", fc(293.15)),
        ],
    );
    let pump = b.add(
        "hyd_pump",
        "Pump",
        250.0,
        0.0,
        &[
            ("drive", ch("Shaft (shaft interface)")),
            ("n_rated", n(3000.0)),
            ("curve", ch("Quadratic (shut-off head, free delivery)")),
            ("h0", n(20.0)),
            ("q_max", n(90.0)),
            ("eta_peak", n(0.65)),
            ("q_bep", n(60.0)),
            ("eta_motor", n(0.9)),
            ("heat_frac", n(1.0)),
        ],
    );
    let throttle = b.add(
        "hyd_orifice",
        "Throttle",
        500.0,
        0.0,
        &[
            ("d", n(10.0)),
            ("cd", n(0.7)),
        ],
    );
    let return_c = b.add(
        "hyd_ambient",
        "Return",
        750.0,
        0.0,
        &[
            ("fluid", ch("Water")),
            ("p", fc(1.0)),
            ("T", fc(293.15)),
        ],
    );
    let motor = b.add(
        "motor_speed",
        "Motor",
        250.0,
        200.0,
        &[
            ("speed", Value::Param("w".into())),
        ],
    );
    let pump_shaft = b.add(
        "shaft",
        "Pump shaft",
        250.0,
        350.0,
        &[
            ("inertia", n(0.005)),
            ("angle0", n(0.0)),
            ("speed0", Value::Param("w".into())),
        ],
    );
    b.con(sump, "node", pump, "in");
    b.con(pump, "out", throttle, "in");
    b.con(throttle, "out", return_c, "node");
    b.con(motor, "out", pump_shaft, "shaft");
    b.con(pump, "shaft", pump_shaft, "shaft");
    b.p.cases.cases = vec![Case { name: "2400 rpm".into(), active: true }, Case { name: "3000 rpm".into(), active: true }, Case { name: "3600 rpm".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "w".into(), unit: "rad/s".into(), description: String::new(), values: vec![251.32741228718345, 314.1592653589793, 376.99111843077515] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 3.0;
s.dt = 0.01;
s.out_dt = 0.1;
    b.p
}
