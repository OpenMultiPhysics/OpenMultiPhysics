use crate::prelude::*;

pub fn build() -> Project {
    let mut b = B::new("Truck with payload", "A MAN 5t truck carries a 1 t payload on a spring-damper mount wired to the vehicle chassis (the chassis is an ordinary rigid body of the model). The truck starts at 10 m/s with its wheels rolling, standing on its tires from the first step (initial height 0.6 m: no landing at the start), and so does the payload; braking from 1 s (pedal up to 0.8 by 1.5 s) excites it. Result: no jolt at the start (the truck coasts with the throttle closed at about 0.15 m/s², 9.78 m/s at 1 s; payload surge 5 mm in the first 0.1 s), then it brakes at about 5 m/s² and stands at 3.2 s after 21.8 m (it then rocks back by about 0.2 m on its suspension), with the payload surging 66 mm forward on its mount. Checks (Newton): the wheel loads add up to 104.5 kN, i.e. 10.65 t with the payload (the vehicle weight), and the braking force divided by that mass gives the measured deceleration (mean braking force about 54 to 57 kN from 1.8 to 2.9 s, with a ±20 kN ripple from the payload and suspension, / 10.65 t = 5.1 to 5.3 m/s^2, run: 5.04 m/s^2); from 8.51 m/s at 1.5 s the constant-deceleration stop takes v^2 / (2 a) = 7.2 m (run: 7.2 m, 21.8 m in total). The payload mount (k = 200 kN/m, c = 5 kN s/m, zeta = 0.18) would surge m a / k = 25 mm quasi-statically and 39 mm for a step of 5 m/s^2; the run shows 66 mm, the rest coming from the pitching of the truck. Performance (vehicle_metrics, from 0.5 s): the stopping distance from the moment the brake input exceeds 0.1 (1.1 s) is 10.4 m and the stopping time 2.0 s, the maximum deceleration 8.4 m/s² (peak, with the payload ripple), the maximum roll angle 0.1°.");
    let v = b.add(
        "vehicle_wheeled",
        "Truck",
        360.0,
        200.0,
        &[
            ("model", ch("MAN 5t truck")),
            ("engine", ch("Simple map")),
            ("transmission", ch("Automatic (simple map)")),
            ("init_pos", v3(0.0, 0.0, 0.6)),
            ("init_speed", n(10.0)),
        ],
    );
    let t = b.add("vehicle_terrain", "Road", 200.0, 380.0, &[("type", ch("Rigid box patch"))]);
    let d = b.add("vehicle_driver", "Driver", 520.0, 380.0, &[("throttle", f(FnSpec::Const { v: 0.0 })), ("braking", f(FnSpec::Step { t0: 1.0, y0: 0.0, t1: 1.5, y1: 0.8 }))]);
    let load = b.add("body", "Payload", 600.0, 80.0, &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(1000.0)), ("com", v3(0.0, 0.0, 0.0)), ("inertia", v3(1000.0 * 2.44 / 12.0, 1000.0 * 2.44 / 12.0, 240.0)), ("pos", v3(-2.0, 0.0, 2.2)), ("vel", v3(10.0, 0.0, 0.0))]);
    import_step(&mut b, load, "cargo_crate");
    let mount = b.add("bushing", "Mount", 480.0, 80.0, &[("loc_mode", ch("Relative to A")), ("offset", v3(0.0, 0.0, -0.5)), ("type", ch("Spherical (translations only)")), ("kt", v3(2e5, 2e5, 5e5)), ("ct", v3(5e3, 5e3, 5e3))]);
    let guide = b.add("align", "AntiRotation", 480.0, 0.0, &[("pos", v3(-0.7, 0.0, 1.15))]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let m = b.add("vehicle_metrics", "Performance", 680.0, 260.0, &[("v_target", n(20.0)), ("t_from", n(0.5))]);
    b.con(m, "vehicle", v, "systems");
    b.con(mount, "A", load, "frame");
    b.con(mount, "B", v, "chassis");
    b.con(guide, "A", load, "frame");
    b.con(guide, "B", v, "chassis");
    let s = &mut b.p.study;
    s.t_end = 5.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = true;
    b.p
}
