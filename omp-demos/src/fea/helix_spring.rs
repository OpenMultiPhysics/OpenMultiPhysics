use crate::prelude::*;

/// The 1 kg weight that is also the lower spring seat: a disk with a spigot inside the coil and a lock nut below. The
/// origin is the center of the disk, its top face takes the end of the wire.
fn weight_asset() -> GeometryAsset {
    let cyl =
        |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    cad_union(
        "Weight",
        vec![
            ("Disk", cyl(-0.01, 0.01, 0.042)),
            ("Spigot", cyl(0.01, 0.018, 0.024)),
            ("Lock nut", cyl(-0.018, -0.01, 0.024)),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Helical spring",
        "A coil spring of Euler beams (FE Line Part with a Helix geometry, 6 turns) carrying a 1 kg mass on its axis. Wire d = 4 mm, mean coil diameter D = 60 mm, n = 6 turns, G = E / (2 (1 + ν)) = 80.8 GPa: the axial stiffness is G d⁴/(8 D³ n) = 1.99 kN/m, so the weight, released with the spring unstretched, oscillates about the static deflection m g / k = 4.9 mm (plus 0.3 mm from the coil's own weight) at about 7 Hz (the mesh of 19 beams per turn is 2 % too stiff).",
    );
    let sp = b.add(
        "fe_line",
        "Coil",
        320.0,
        200.0,
        &[
            ("element", ch("Euler beam")),
            ("section", ch("Circular")),
            ("wy", n(0.004)),
            ("E", n(2.1e11)),
            ("beta", n(1e-3)),
        ],
    );
    let asset = GeometryAsset {
        name: "Coil".into(),
        dim: GeomDim::D1,
        features: vec![geom_union(GeomOp::Helix {
            center: pv3([0.0; 3]),
            axis: pv3([0.0, 0.0, -1.0]),
            radius: pnum(0.03),
            pitch: pnum(0.02),
            turns: pnum(6.0),
        })],
        interfaces: vec![near_iface("top", [0.03, 0.0, 0.0]), near_iface("bottom", [0.03, 0.0, -0.12])],
        ..Default::default()
    };
    b.set_geom_mesh(sp, asset, ElemShape::Seg2, 0.01, 0.01, 1.3);
    b.fix(sp, "top", 120.0, 200.0);
    // inertia of a 1 kg cylinder of 35 mm radius and 20 mm height; the seat disk is only drawn
    let (r, h) = (0.035f64, 0.02f64);
    let it = (3.0 * r * r + h * h) / 12.0;
    let m = b.add(
        "body",
        "Weight",
        520.0,
        200.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(it, it, 0.5 * r * r)),
            ("pos", v3(0.0, 0.0, -0.13)),
        ],
    );
    b.set_geom(m, weight_asset());
    b.con(sp, "bottom", m, "frame");
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 5e-4;
    s.out_dt = 0.005;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p
}
