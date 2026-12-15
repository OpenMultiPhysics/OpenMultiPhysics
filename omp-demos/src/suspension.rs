#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("Quarter-car suspension", "After demo_MBS_suspension: a 250 kg sprung mass on a spring-damper above a 30 kg wheel carrier, whose tire spring rests on a road plate driven over a 5 cm bump by a Prescribed Motion. The springs are preloaded (rest lengths for the static ride height), so the car sits still until the bump at 1 s lifts the sprung mass by up to 7.6 cm. Checks: the sprung mass (m = 250 kg, k = 25 kN/m, c = 1.5 kN s/m) has omega = sqrt(k / m) = 10 rad/s and zeta = c / (2 sqrt(k m)) = 0.30, a damped period 2 pi / (omega sqrt(1 - zeta^2)) = 0.66 s (run: 0.675 s with the tire in series) and a step overshoot of 5 cm * (1 + exp(-pi zeta / sqrt(1 - zeta^2))) = 6.9 cm (run: 7.6 cm, the road drops again at 1.3 s just as the mass peaks); after the bump it returns to the ride height z = 0.8 m (run: 0.7987 m at 3 s).");
    let gnd = b.add("ground", "Ground", 80.0, 420.0, &[]);
    let body = b.add("body", "SprungMass", 420.0, 60.0, &[("mass", n(250.0)), ("pos", v3(0.0, 0.0, 0.8))]);
    b.set_geom(body, box_asset("SprungMass", [0.0; 3], [0.5, 0.5, 0.2], [0.0; 3]));
    let wheel = b.add("body", "Wheel", 420.0, 220.0, &[("mass", n(30.0)), ("pos", v3(0.0, 0.0, 0.3))]);
    b.set_geom(wheel, cyl_asset("Wheel", [0.0, -0.1, 0.0], [0.0, 0.1, 0.0], 0.3));
    let road = b.add("body", "Road", 420.0, 360.0, &[("mass", n(10.0)), ("pos", v3(0.0, 0.0, -0.01))]);
    b.set_geom(road, box_asset("Road", [0.0; 3], [0.6, 0.6, 0.02], [0.0; 3]));
    let susp = b.add("tsda", "Suspension", 600.0, 140.0, &[("pa", v3(0.0, 0.0, 0.8)), ("pb", v3(0.0, 0.0, 0.3)), ("k", n(2.5e4)), ("c", n(1500.0)), ("l0", n(0.598_1))]);
    let tire = b.add("tsda", "TireSpring", 600.0, 300.0, &[("pa", v3(0.0, 0.0, 0.3)), ("pb", v3(0.0, 0.0, 0.0)), ("k", n(2e5)), ("c", n(100.0)), ("l0", n(0.313_734))]);
    let g1 = b.add("prismatic", "BodyGuide", 240.0, 60.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let g2 = b.add("prismatic", "WheelGuide", 240.0, 220.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let bump = b.add("prescribed_motion", "Bump", 240.0, 360.0, &[("z", f(FnSpec::Table { pts: vec![[0.0, 0.0], [1.0, 0.0], [1.05, 0.05], [1.3, 0.05], [1.35, 0.0], [3.0, 0.0]] }))]);
    b.con(susp, "A", body, "frame");
    b.con(susp, "B", wheel, "frame");
    b.con(tire, "A", wheel, "frame");
    b.con(tire, "B", road, "frame");
    b.con(g1, "A", body, "frame");
    b.con(g1, "B", gnd, "frame");
    b.con(g2, "A", wheel, "frame");
    b.con(g2, "B", gnd, "frame");
    b.con(bump, "to", road, "frame");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.005;
    b.p
}
