#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// Electric quadcopter take-off: battery, ESCs and FOC-controlled PMSMs (circuit engine), rotor shafts and a
/// guided airframe (Chrono), four actuator-disk propellers in a 3D lattice that follows the drone (`omp-lbm`),
/// motor heating cooled by the propeller wash (thermal network + CFD convection) and rotor noise.
pub fn build() -> Project {
    let mut b = B::new(
        "Electric quadcopter take-off - battery, ESCs, PMSMs, propellers, airframe, motor cooling (electric + mechanics + thermal + 3D CFD)",
        "A 0.8 kg quadcopter on a vertical guide rail takes off. Electric: a 4S battery (14.8 V, 30 mΩ) feeds four three-phase ESCs (averaged inverters) whose field-oriented controllers ramp the motors to 6500 rpm in 0.12 s; the 920 KV outrunner PMSMs (7 pole pairs) draw the battery current. Mechanics: each motor drives its rotor shaft (propeller + bell inertia); the airframe is a Chrono body on a vertical prismatic guide, resting on a launch pad (contact) and loaded by gravity and by the propeller thrust. CFD: the four 10 × 4.5 in propellers (two clockwise, two counter-clockwise) are actuator disks (blade element theory with the inflow of the lattice) in an `omp-lbm` D3Q19 lattice (≈ 1.3 M cells, 32 cells per diameter) that moves with the airframe, so the far field sees the climb speed and the rotor wakes interact with the frame; their aerodynamic torque loads the motor shafts and their thrust lifts the frame; the frame and the motor housings are immersed bodies too. Thermal: the motor copper losses heat the motor housings (self-heating model on the heat interface), which are cooled by convection in the local propeller wash (correlation with the flow speed sampled by the CFD). Thrust ≈ 4 × 3.2 N > weight 7.8 N, so the drone climbs: see the frame height and speed, thrust, torque, electrical power, battery current (ammeter positive on discharge, from the battery through the ESCs) and voltage sag, motor temperatures and the rotor tones (Gutin) at 1.5 m. The motor stators are wired to the airframe ('housing' interface), so the airframe takes the reaction torques of the motors: here the guide rail holds the yaw (balanced by the two pairs of opposite rotors anyway); on a free airframe a speed difference between the pairs yaws the drone. Housing temperatures rise slowly (thermal time constants of minutes): extend the end time to see them settle.",
    );
    let gnd = b.add("ground", "Ground", 60.0, 720.0, &[]);
    let frame = b.add("body", "Airframe", 520.0, 600.0, &[("mass", n(0.8)), ("pos", v3(0.0, 0.0, 0.0)), ("collide", Value::Bool(true))]);
    b.set_geom(frame, box_asset("Airframe", [0.0; 3], [0.14, 0.14, 0.04], [0.0; 3]));
    // the airframe rests on a launch pad (contact) until the thrust exceeds its weight
    let pad = b.add("body", "Launch pad", 300.0, 820.0, &[("pos", v3(0.0, 0.0, -0.03)), ("fixed", Value::Bool(true)), ("collide", Value::Bool(true))]);
    b.set_geom(pad, box_asset("Launch pad", [0.0; 3], [0.3, 0.3, 0.02], [0.0; 3]));
    let guide = b.add("prismatic", "Guide rail", 300.0, 720.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(guide, "A", frame, "frame");
    b.con(guide, "B", gnd, "frame");
    let probe = b.add("point_probe", "Height", 520.0, 760.0, &[]);
    b.con(probe, "at", frame, "frame");
    // battery and DC bus
    let bat = b.add("el_vsource", "Battery", 60.0, 300.0, &[("dc", n(14.8))]);
    let ri = b.add("el_resistor", "Battery Ri", 60.0, 180.0, &[("r", n(0.03))]);
    let am = b.add("el_ammeter", "Battery current", 60.0, 60.0, &[]);
    let eg = b.add("el_ground", "GND", 60.0, 420.0, &[]);
    b.con(bat, "p", ri, "n");
    b.con(ri, "p", am, "p");
    b.con(bat, "n", eg, "p");
    // the lattice moves with the airframe
    let dom = b.add(
        "cfd_domain",
        "Air",
        900.0,
        600.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(128)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("bc_z", ch("Far field (free stream)")),
        ],
    );
    b.set_geom(dom, box_asset("Air", [0.0, 0.0, -0.12], [0.8, 0.8, 1.0], [0.0; 3]));
    b.con(dom, "follow", frame, "frame");
    let body_flow = b.add("cfd_body", "Airframe flow", 700.0, 720.0, &[("source", ch("Wired body"))]);
    b.con(body_flow, "body", frame, "frame");
    b.con(body_flow, "domain", dom, "objects");
    let arm = 0.16;
    let rpm = FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.12, y1: 6500.0 };
    for k in 0..4 {
        let (sx, sy) = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)][k];
        let (x, y) = (sx * arm, sy * arm);
        // diagonal pairs turn the same way: front-right / rear-left counter-clockwise
        let ccw = k % 2 == 0;
        let row = 130.0 * k as f32;
        let esc = b.add("el_inverter3", &format!("ESC {}", k + 1), 220.0, 40.0 + row, &[("fsw", n(24e3)), ("vdc_nom", n(14.8))]);
        let mot = b.add(
            "el_pmsm",
            &format!("Motor {}", k + 1),
            400.0,
            40.0 + row,
            &[
                ("preset", ch("Custom")),
                ("pp", i(7)),
                ("rs", n(0.08)),
                ("ld", n(2.5e-5)),
                ("lq", n(2.5e-5)),
                ("psif", n(0.00099)),
                ("thermal", Value::Bool(true)),
                ("c_th", n(15.0)),
                ("housing_axis", v3(0.0, 0.0, if ccw { 1.0 } else { -1.0 })),
            ],
        );
        let foc = b.add(
            "el_foc",
            &format!("FOC {}", k + 1),
            220.0,
            100.0 + row,
            &[("mode", ch("Speed")), ("ref", f(rpm.clone())), ("alpha_c", n(500.0)), ("alpha_s", n(25.0)), ("j_est", n(5.0e-5)), ("i_max", n(30.0))],
        );
        let sh = b.add("shaft", &format!("Rotor {}", k + 1), 560.0, 40.0 + row, &[("inertia", n(5.0e-5))]);
        let prop = b.add(
            "cfd_rotor",
            &format!("Prop {}", k + 1),
            720.0,
            40.0 + row,
            &[
                ("blades", i(2)),
                ("diameter", n(0.254)),
                ("pitch", n(0.114)),
                ("sense", ch(if ccw { "Counter-clockwise about the thrust axis" } else { "Clockwise about the thrust axis" })),
                ("pos", v3(x, y, 0.06)),
                ("axis", v3(0.0, 0.0, 1.0)),
                ("rpm_max", n(7000.0)),
                ("mic_dist", n(1.5)),
                ("mic_angle", n(100.0)),
            ],
        );
        let cool = b.add(
            "cfd_body",
            &format!("Motor {} housing", k + 1),
            560.0,
            100.0 + row,
            &[("source", ch("Geometry asset")), ("heat", ch("Forced convection correlation (local flow speed)"))],
        );
        b.set_geom(cool, cyl_asset(&format!("Motor {} housing", k + 1), [x, y, 0.025], [x, y, 0.045], 0.014));
        b.con(am, "n", esc, "dcp");
        b.con(esc, "dcn", eg, "p");
        for ph in ["a", "b", "c"] {
            b.con(esc, ph, mot, ph);
        }
        b.con(foc, "meas", mot, "sense");
        b.con(foc, "cmd", esc, "cmd");
        b.con(mot, "shaft", sh, "shaft");
        // the stator sits in the frame: it takes the reaction of the motor torque (the yaw moment of the rotor)
        b.con(mot, "housing", frame, "frame");
        b.con(prop, "shaft", sh, "shaft");
        b.con(prop, "mount", frame, "frame");
        b.con(prop, "domain", dom, "objects");
        b.con(cool, "body", frame, "frame");
        b.con(cool, "domain", dom, "objects");
        b.con(cool, "heat", mot, "heat");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.4;
    s.dt = 1e-4;
    s.out_dt = 2e-3;
    b.p
}
