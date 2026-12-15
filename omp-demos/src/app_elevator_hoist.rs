//! Traction elevator / hoist: PMSM under FOC speed control → 20:1 gear → drum → car and counterweight.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

// Sizing (small goods lift / home elevator class):
//  * car + load 400 kg, counterweight 350 kg (car + ~40 % of the rated load is usual; here the car
//    side is 50 kg heavier when lifting), drum radius 0.25 m, rated speed 1 m/s (drum 4 rad/s),
//    20:1 gear → motor 80 rad/s = 764 rpm;
//  * static imbalance at the drum (m_car − m_cw)·g·r = 50·9.81·0.25 = 122.6 N·m → 6.13 N·m at the
//    motor; acceleration 0.5 m/s²: inertia at the motor (750 kg·r² + drum) / 20² + rotor ≈ 0.124 kg·m²
//    → 4.96 N·m more while speeding up. Both well within a 2.2 kW / 14 N·m PMSM.
//  * the rope is inextensible and does not slip: each mass hangs on the drum through a rack-and-pinion
//    constraint (v = ω·r), the car on one side of the drum, the counterweight on the other.
pub fn build() -> Project {
    let mut b = B::new(
        "Elevator hoist - PMSM drive lifting a car one floor",
        "Traction hoist (small elevator): a 2.2 kW PMSM under field-oriented speed control follows a trapezoidal profile (764 rpm motor, 1 m/s car, 0.5 m/s²) through a 20:1 gear to a 0.25 m drum that lifts a 400 kg car by 3 m against a 350 kg counterweight; at the end a holding brake on the motor shaft engages and the drive is switched off. Results: the motor torque is 6.14 N·m at constant speed, the static imbalance (m_car − m_cw)·g·r/N = 6.13 N·m, plus 4.9 N·m while accelerating (11.1 N·m, 4.5 A on the plateau; at the start of each ramp the speed PI, a double pole at 2π·10 rad/s, overshoots the acceleration step by e⁻² ≈ 13.5 %: car 0.57 m/s² and 11.7 N·m / 4.75 A peak about 32 ms after the ramp starts); the DC link supplies 1747 J for 1472 J of potential energy and 274 J of copper loss. At 5.4 s the holding brake engages and 0.2 s later the drive is disabled (FOC enable → 0, zero current): the brake then carries 6.14 N·m and the car does not drift.",
    );
    // electrical row
    let vdc = b.add("el_vsource", "Vdc", 60.0, 60.0, &[("dc", n(540.0))]);
    let g = b.add("el_ground", "GND", 60.0, 180.0, &[]);
    let inv = b.add("el_inverter3", "Inverter", 210.0, 60.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let profile = FnSpec::Table { pts: vec![[0.0, 0.0], [0.2, 0.0], [2.2, 763.94], [3.2, 763.94], [5.2, 0.0], [6.5, 0.0]] };
    let foc = b.add("el_foc", "SpeedControl", 210.0, 180.0, &[("mode", ch("Speed")), ("ref", f(profile)), ("alpha_c", n(400.0)), ("alpha_s", n(10.0)), ("j_est", n(0.124)), ("i_max", n(12.0)), ("enable", f(FnSpec::Step { t0: 5.6, y0: 1.0, t1: 5.61, y1: 0.0 }))]);
    let m = b.add("el_pmsm", "Motor", 360.0, 60.0, &[]);
    // shaft row
    let rotor = b.add("shaft", "MotorShaft", 510.0, 60.0, &[("inertia", n(2e-3))]);
    let brake = b.add("brake", "HoldingBrake", 510.0, 180.0, &[("tmax", n(25.0)), ("modulation", f(FnSpec::Step { t0: 5.4, y0: 0.0, t1: 5.5, y1: 1.0 }))]);
    let gear = b.add("gear", "Gear20", 660.0, 60.0, &[("ratio", n(0.05))]);
    let out = b.add("shaft", "DrumShaft", 810.0, 60.0, &[("inertia", n(0.01))]);
    let sb = b.add("shaft_body", "ShaftToDrum", 960.0, 60.0, &[("axis", v3(0.0, 1.0, 0.0))]);
    // 3D mechanical row
    let gnd = b.add("ground", "Frame", 810.0, 300.0, &[]);
    let drum = b.add("body", "Drum", 960.0, 180.0, &[("mass", n(50.0))]);
    b.set_geom(drum, cyl_asset("Drum", [0.0, -0.15, 0.0], [0.0, 0.15, 0.0], 0.25));
    let bearing = b.add("revolute", "DrumBearing", 960.0, 300.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    let car = b.add("body", "Car", 1110.0, 180.0, &[("mass", n(400.0)), ("pos", v3(-0.75, 0.0, -3.0))]);
    b.set_geom(car, box_asset("Car", [0.0; 3], [1.0, 1.0, 2.0], [0.0; 3]));
    let cw = b.add("body", "Counterweight", 1260.0, 180.0, &[("mass", n(350.0)), ("pos", v3(0.4, 0.0, -2.0))]);
    b.set_geom(cw, box_asset("Counterweight", [0.0; 3], [0.3, 0.6, 1.0], [0.0; 3]));
    let rope1 = b.add("rack_pinion", "CarRope", 1110.0, 60.0, &[("radius", n(0.25)), ("pinion_axis", v3(0.0, 1.0, 0.0)), ("rack_dir", v3(0.0, 0.0, 1.0))]);
    let rope2 = b.add("rack_pinion", "CounterweightRope", 1260.0, 60.0, &[("radius", n(0.25)), ("pinion_axis", v3(0.0, 1.0, 0.0)), ("rack_dir", v3(0.0, 0.0, 1.0))]);
    let g1 = b.add("prismatic", "CarGuide", 1110.0, 300.0, &[("loc_mode", ch("Relative to A")), ("axis", v3(0.0, 0.0, 1.0))]);
    let g2 = b.add("prismatic", "CounterweightGuide", 1260.0, 300.0, &[("loc_mode", ch("Relative to A")), ("axis", v3(0.0, 0.0, 1.0))]);
    b.add("energy_probe", "Energy", 1410.0, 180.0, &[]);
    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    b.con(inv, "a", m, "a");
    b.con(inv, "b", m, "b");
    b.con(inv, "c", m, "c");
    b.con(foc, "meas", m, "sense");
    b.con(foc, "cmd", inv, "cmd");
    b.con(m, "shaft", rotor, "shaft");
    b.con(brake, "shaft", rotor, "shaft");
    b.con(gear, "in", rotor, "shaft");
    b.con(gear, "out", out, "shaft");
    b.con(sb, "shaft", out, "shaft");
    b.con(sb, "body", drum, "frame");
    b.con(bearing, "A", drum, "frame");
    b.con(bearing, "B", gnd, "frame");
    b.con(rope1, "pinion", drum, "frame");
    b.con(rope1, "rack", car, "frame");
    b.con(rope2, "pinion", drum, "frame");
    b.con(rope2, "rack", cw, "frame");
    b.con(g1, "A", car, "frame");
    b.con(g1, "B", gnd, "frame");
    b.con(g2, "A", cw, "frame");
    b.con(g2, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    // the holding brake slips / sticks: an iterative VI solver
    s.solver = Some(omp_core::model::LinearSolver::BarzilaiBorwein);
    s.t_end = 6.5;
    s.dt = 5e-4;
    s.out_dt = 5e-3;
    b.p
}
