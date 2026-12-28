use crate::prelude::*;

// A disc top: steel disc (r = 4 cm, 1 cm thick, 0.392 kg) on a stem whose 3 mm steel ball tip touches
// the floor 4 cm below the disc center (smooth SMC contact; the tip is a separate sphere welded to the
// disc, so the center of mass sits l = 4 cm above the contact point). I3 = m·r²/2 = 3.14e-4 kg·m²,
// I1 about the tip = m·(3r² + t²)/12 + m·l² = 7.87e-4 kg·m². Sleeping/precessing needs
// ω3 > √(4·I1·m·g·l)/I3 = 70 rad/s; the slow-precession rate is Ω = m·g·l/(I3·ω3). A small air-drag
// moment (3.1 mN·m) slows the spin so that the top passes the stability limit and falls over.
pub fn build() -> Project {
    let th = 15f64.to_radians();
    let (l, rt, w3) = (0.04, 0.003, 120.0);
    let ax = [0.0, -th.sin(), th.cos()];
    let mut b = B::new(
        "Spinning top",
        "A steel disc top (r = 4 cm, 0.39 kg, center of mass 4 cm above a 3 mm ball tip) spun at 120 rad/s and tilted 15° on a floor with friction (smooth SMC contact). It precesses at 4.2 → 5.5 rad/s while air drag slows the spin from 110 to 90 rad/s, within 5 % of Ω = m·g·l/(I3·ω3) (nutation-averaged); once the spin drops below the sleeping limit √(4·I1·m·g·l)/I3 = 70 rad/s (about 5 s) the tilt grows and the top falls over. The drawing shows a relieved rim, hub, stem and handle; mass and inertia are those of the plain 1 cm disc.",
    );
    let floor = b.add("floor", "Floor", 300.0, 420.0, &[("friction", n(0.3)), ("restitution", n(0.0))]);
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.1], [2.0, 2.0, 0.2], [0.0; 3]));
    // mass and inertia of the plain disc (r = 4 cm, 1 cm thick steel); the drawn rotor is a relieved disc with a stem
    let (r, t) = (0.04f64, 0.01f64);
    let m = 7800.0 * std::f64::consts::PI * r * r * t;
    let (i1, i3) = (m * (3.0 * r * r + t * t) / 12.0, 0.5 * m * r * r);
    let disc = b.add(
        "body",
        "Top",
        300.0,
        160.0,
        &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(m)), ("com", v3(0.0, 0.0, 0.0)), ("inertia", v3(i1, i1, i3)), ("pos", v3(l * ax[0], l * ax[1], rt + l * ax[2])), ("rot", v3(15.0, 0.0, 0.0)), ("collide", Value::Bool(true)), ("friction", n(0.3)), ("restitution", n(0.0)), ("angvel", v3(w3 * ax[0], w3 * ax[1], w3 * ax[2]))],
    );
    import_step(&mut b, disc, "top_rotor");
    let tip = b.add(
        "body",
        "Tip",
        150.0,
        160.0,
        &[("density", n(7800.0)), ("pos", v3(0.0, 0.0, rt)), ("collide", Value::Bool(true)), ("friction", n(0.3)), ("restitution", n(0.0)), ("angvel", v3(w3 * ax[0], w3 * ax[1], w3 * ax[2]))],
    );
    b.set_geom(tip, sphere_asset("Tip", [0.0; 3], rt));
    let stem = b.add("fixed_joint", "Stem", 225.0, 280.0, &[("loc_mode", ch("Relative to A"))]);
    b.con(stem, "A", tip, "frame");
    b.con(stem, "B", disc, "frame");
    let drag = b.add("force", "AirDrag", 450.0, 160.0, &[("type", ch("Moment")), ("dir", v3(0.0, 0.0, -3.1e-3)), ("local", Value::Bool(true))]);
    b.con(drag, "to", disc, "frame");
    let s = &mut b.p.study;
    s.t_end = 7.0;
    s.dt = 1e-4;
    s.out_dt = 5e-3;
    b.p
}
