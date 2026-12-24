use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// Cylinder between `a` and `b`.
fn rod(a: [f64; 3], b: [f64; 3], r: f64) -> GeomOp {
    GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) }
}

/// Box of the given center and size, turned by `deg` about z.
fn block(center: [f64; 3], size: [f64; 3], deg: f64) -> GeomOp {
    GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0, 0.0, deg]) }
}

// The three frames are all at the origin and turn about (or move along) their own axis there, so each casing is drawn
// at its own height: the generator above, the induction machine in the middle, the cart below.

/// Stator of the synchronous machine: slotted lamination stack with a mounting flange.
fn pmsm_asset() -> GeometryAsset {
    let z = 0.35;
    let mut shapes = vec![
        ("Stack", Union, rod([0.0, 0.0, z - 0.06], [0.0, 0.0, z + 0.06], 0.1)),
        ("Mounting flange", Union, rod([0.0, 0.0, z - 0.075], [0.0, 0.0, z - 0.055], 0.118)),
        ("Terminal box", Union, block([0.11, 0.0, z], [0.04, 0.06, 0.07], 0.0)),
        ("Bore", Subtract, rod([0.0, 0.0, z - 0.1], [0.0, 0.0, z + 0.1], 0.06)),
    ];
    let slots = [
        "Slot 1", "Slot 2", "Slot 3", "Slot 4", "Slot 5", "Slot 6", "Slot 7", "Slot 8", "Slot 9", "Slot 10", "Slot 11",
        "Slot 12",
    ];
    for (k, slot) in slots.into_iter().enumerate() {
        let deg = 30.0 * k as f64 + 15.0;
        let (s, c) = deg.to_radians().sin_cos();
        shapes.push((slot, Subtract, block([0.068 * c, 0.068 * s, z], [0.03, 0.016, 0.15], deg)));
    }
    cad_csg("FramePmsm", shapes)
}

/// Totally enclosed induction motor: ribbed casing, end shields, fan cowl and terminal box.
fn induction_asset() -> GeometryAsset {
    let cyl = |z0: f64, z1: f64, r: f64| rod([0.0, 0.0, z0], [0.0, 0.0, z1], r);
    let mut shapes = vec![
        ("Casing", cyl(-0.11, 0.11, 0.108)),
        ("Drive end shield", cyl(0.1, 0.13, 0.118)),
        ("Rear end shield", cyl(-0.13, -0.1, 0.118)),
        ("Fan cowl", cyl(-0.19, -0.125, 0.1)),
        ("Bearing boss", cyl(0.125, 0.15, 0.04)),
        ("Shaft end", cyl(0.14, 0.2, 0.019)),
        ("Terminal box", block([0.128, 0.0, 0.0], [0.055, 0.08, 0.09], 0.0)),
    ];
    let ribs = [
        "Rib 1", "Rib 2", "Rib 3", "Rib 4", "Rib 5", "Rib 6", "Rib 7", "Rib 8", "Rib 9", "Rib 10", "Rib 11", "Rib 12",
        "Rib 13", "Rib 14", "Rib 15", "Rib 16",
    ];
    for (k, rib) in ribs.into_iter().enumerate() {
        let deg = 22.5 * k as f64 + 11.25;
        let (s, c) = deg.to_radians().sin_cos();
        shapes.push((rib, block([0.115 * c, 0.115 * s, 0.0], [0.022, 0.006, 0.19], deg)));
    }
    cad_union("FrameIm", shapes)
}

/// Cart on four wheels that carries the solenoid coil, its stroke along x.
fn cart_asset() -> GeometryAsset {
    let z = -0.35;
    let coil = |x0: f64, x1: f64, r: f64| rod([x0, 0.0, z + 0.065], [x1, 0.0, z + 0.065], r);
    let wheel = |x: f64, y: f64| rod([x, y - 0.012, z - 0.035], [x, y + 0.012, z - 0.035], 0.03);
    cad_csg(
        "Cart",
        vec![
            ("Deck", Union, block([0.0, 0.0, z], [0.34, 0.18, 0.02], 0.0)),
            ("Wheel front left", Union, wheel(0.12, -0.097)),
            ("Wheel front right", Union, wheel(0.12, 0.097)),
            ("Wheel rear left", Union, wheel(-0.12, -0.097)),
            ("Wheel rear right", Union, wheel(-0.12, 0.097)),
            ("Saddle", Union, block([0.0, 0.0, z + 0.018], [0.12, 0.06, 0.02], 0.0)),
            ("Winding", Union, coil(-0.075, 0.075, 0.045)),
            ("Coil flange front", Union, coil(0.07, 0.085, 0.056)),
            ("Coil flange rear", Union, coil(-0.085, -0.07, 0.056)),
            ("Plunger bore", Subtract, coil(-0.1, 0.1, 0.016)),
        ],
    )
}

/// Reaction of electric machines on their housing: a permanent-magnet synchronous generator, an induction generator and a
/// solenoid, each mounted on a free body, with the shaft turning a flywheel (or the plunger). The machine force acts between the
/// rotor (plunger) and the stator, so the total momentum of every lane stays zero.
pub fn build() -> Project {
    let mut b = B::new(
        "Electric machines on a free housing - momentum of the reaction (PMSM, induction machine, solenoid)",
        "Three independent lanes, no gravity, no joints. Each machine takes its shaft (or plunger) interface from a flywheel (a plunger mass) and its housing interface from a free body, so the reaction of the electromagnetic torque (force) acts on that body about the shaft axis (along the stroke axis) instead of on the ground. \
Lane 1: a PMSM (p = 3, R_s = 0.5 Ω, L_d = L_q = 5 mH, ψ_f = 0.1 Wb) turns a 0.05 kg·m² flywheel that starts at 100 rad/s and brakes it into three 2 Ω load resistors; the frame has 0.05 kg·m². \
Lane 2: a 2.2 kW induction machine on a stiff 400 V / 50 Hz sine supply; a 0.5 kg·m² flywheel starts at 164.9 rad/s, 5 % above the synchronous speed 157.1 rad/s of the two pole pairs, so the machine generates and brakes it; the frame has 0.5 kg·m². \
Lane 3: a solenoid on a 12 V supply pulls a 0.05 kg plunger (a translational Shaft) along the x axis of a 0.5 kg cart. \
Check (angular momentum about the shaft axis, linear momentum for the solenoid): J_f·(ω_f − ω_f0) + J_b·ω_b = 0 at every instant, and the frame turns against the flywheel (ω_b of the opposite sign of ω_f − ω_f0): after 0.3 s the PMSM frame turns at J_f·Δω/J_b ≈ 20.5 rad/s for Δω = −20.5 rad/s of the flywheel (the machine sees only the relative speed); the induction frame at 3.8 rad/s; for the solenoid m_c·v_c + m_p·v_p = 0, the cart moves opposite to the plunger. The three housings are drawn one above the other on their common z axis: generator, induction machine, cart.",
    );
    // lane 1: PMSM generator
    let f1 = reaction_frame(&mut b, "FramePmsm", 360.0, 40.0, 2.0, 0.05);
    frame_only(&mut b, f1);
    b.set_geom(f1, pmsm_asset());
    let m1 = b.add(
        "el_pmsm",
        "Pmsm",
        200.0,
        120.0,
        &[
            ("preset", ch("Custom")),
            ("pp", i(3)),
            ("rs", n(0.5)),
            ("ld", n(5e-3)),
            ("lq", n(5e-3)),
            ("psif", n(0.1)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let w1 = b.add("shaft", "FlyPmsm", 360.0, 200.0, &[("inertia", n(0.05)), ("speed0", n(100.0))]);
    let g1 = b.add("el_ground", "GndPmsm", 0.0, 240.0, &[]);
    b.con(m1, "housing", f1, "frame");
    b.con(m1, "shaft", w1, "shaft");
    for (k, ph) in ["a", "b", "c"].iter().enumerate() {
        let r =
            b.add("el_resistor", &format!("Load{}", ph.to_uppercase()), 40.0, 40.0 + 80.0 * k as f32, &[("r", n(2.0))]);
        b.con(m1, ph, r, "p");
        b.con(r, "n", g1, "p");
    }
    // lane 2: induction generator on a sine supply
    let f2 = reaction_frame(&mut b, "FrameIm", 360.0, 400.0, 2.0, 0.5);
    frame_only(&mut b, f2);
    b.set_geom(f2, induction_asset());
    let m2 = b.add("el_induction", "Induction", 200.0, 480.0, &[("housing_axis", v3(0.0, 0.0, 1.0))]);
    let w2 = b.add("shaft", "FlyIm", 360.0, 560.0, &[("inertia", n(0.5)), ("speed0", n(164.9))]);
    let g2 = b.add("el_ground", "GndIm", 0.0, 600.0, &[]);
    b.con(m2, "housing", f2, "frame");
    b.con(m2, "shaft", w2, "shaft");
    for (k, (ph, deg)) in [("a", 90.0), ("b", -30.0), ("c", 210.0)].iter().enumerate() {
        let v = b.add(
            "el_vsource",
            &format!("Supply{}", ph.to_uppercase()),
            40.0,
            400.0 + 80.0 * k as f32,
            &[("wave", ch("Sine")), ("amp", n(326.6)), ("freq", n(50.0)), ("phase", n(*deg))],
        );
        b.con(v, "p", m2, ph);
        b.con(v, "n", g2, "p");
    }
    // lane 3: solenoid on a cart
    let cart = reaction_frame(&mut b, "Cart", 360.0, 760.0, 0.5, 0.01);
    frame_only(&mut b, cart);
    b.set_geom(cart, cart_asset());
    let sol = b.add("el_solenoid", "Solenoid", 200.0, 840.0, &[("housing_axis", v3(1.0, 0.0, 0.0))]);
    let pl = b.add("shaft", "Plunger", 360.0, 920.0, &[("inertia", n(0.05))]);
    let vs = b.add("el_vsource", "Vs", 40.0, 800.0, &[("dc", n(12.0))]);
    let g3 = b.add("el_ground", "GndSol", 0.0, 960.0, &[]);
    b.con(sol, "housing", cart, "frame");
    b.con(sol, "shaft", pl, "shaft");
    b.con(vs, "p", sol, "p");
    b.con(vs, "n", g3, "p");
    b.con(sol, "n", g3, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.3;
    s.dt = 2e-4;
    s.out_dt = 2e-3;
    b.p
}
