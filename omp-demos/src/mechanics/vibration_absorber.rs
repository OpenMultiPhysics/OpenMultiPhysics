//! Tuned vibration absorber in the frequency domain.
use crate::prelude::*;

/// The vibrating machine: a motor with an unbalance disc on a pedestal and base plate, 0.3 m high about its origin.
fn machine_asset() -> GeometryAsset {
    let bx =
        |center: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let along_y = |y0: f64, y1: f64, r: f64| GeomOp::Cylinder {
        a: pv3([0.0, y0, 0.01]),
        b: pv3([0.0, y1, 0.01]),
        radius: pnum(r),
    };
    cad_union(
        "Machine",
        vec![
            ("Base plate", bx([0.0, 0.0, -0.13], [0.6, 0.4, 0.04])),
            ("Pedestal", bx([0.0, 0.0, -0.08], [0.24, 0.22, 0.08])),
            ("Motor casing", along_y(-0.13, 0.13, 0.11)),
            ("End shields", along_y(-0.15, 0.15, 0.08)),
            ("Shaft", along_y(0.14, 0.19, 0.02)),
            ("Unbalance disc", along_y(0.17, 0.19, 0.07)),
            ("Top pad", bx([0.0, 0.0, 0.133], [0.18, 0.14, 0.034])),
        ],
    )
}

/// The tuned mass: two steel discs clamped on a stem, 0.1 m high about its origin.
fn absorber_asset() -> GeometryAsset {
    let cyl =
        |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    cad_union(
        "Absorber",
        vec![
            ("Lower disc", cyl(-0.05, -0.012, 0.078)),
            ("Stem", cyl(-0.02, 0.02, 0.028)),
            ("Upper disc", cyl(0.012, 0.042, 0.078)),
            ("Clamp nut", cyl(0.042, 0.05, 0.022)),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Tuned vibration absorber (frequency response)",
        "Steady-state frequency-domain study of a machine (100 kg on a 400 kN/m mount, natural frequency ≈ 10 Hz) shaken by a harmonic force of 100 N, with a tuned absorber (5 kg on a 20 kN/m spring, also tuned to ≈ 10 Hz). The machine's response has an anti-resonance at the absorber frequency, where the absorber cancels the excitation, flanked by two resonance peaks (Den Hartog). Spectra tab: displacement, velocity and acceleration amplitudes and phases of both masses; Modes tab: the operating deflection shapes at the two peaks.",
    );
    let gnd = b.add("ground", "Ground", 120.0, 420.0, &[]);
    // inertia of the plain blocks of the same masses; both only move along z
    let mass = |b: &mut B, name: &str, y: f32, m: f64, inertia: [f64; 3], z: f64| {
        let params = [
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m)),
            ("inertia", v3(inertia[0], inertia[1], inertia[2])),
            ("pos", v3(0.0, 0.0, z)),
        ];
        b.add("body", name, 320.0, y, &params)
    };
    let m1 = mass(&mut b, "Machine", 260.0, 100.0, [2.083_333_333_333_333_5, 3.75, 4.333_333_333_333_333], 0.5);
    b.set_geom(m1, machine_asset());
    let m2 =
        mass(&mut b, "Absorber", 100.0, 5.0, [0.013_541_666_666_666_667, 0.013_541_666_666_666_667, 0.018_75], 0.9);
    b.set_geom(m2, absorber_asset());
    let k1 = b.add(
        "tsda",
        "Mount",
        220.0,
        340.0,
        &[("pa", v3(0.0, 0.0, 0.35)), ("pb", v3(0.0, 0.0, 0.0)), ("k", n(4e5)), ("c", n(200.0)), ("l0", n(0.35))],
    );
    b.con(k1, "A", m1, "frame");
    b.con(k1, "B", gnd, "frame");
    let k2 = b.add(
        "tsda",
        "Absorber spring",
        220.0,
        180.0,
        &[("pa", v3(0.0, 0.0, 0.85)), ("pb", v3(0.0, 0.0, 0.65)), ("k", n(2e4)), ("c", n(5.0)), ("l0", n(0.2))],
    );
    b.con(k2, "A", m2, "frame");
    b.con(k2, "B", m1, "frame");
    for (m, name, y) in [(m1, "Guide 1", 300.0), (m2, "Guide 2", 140.0)] {
        let g = b.add("prismatic", name, 470.0, y, &[("axis", v3(0.0, 0.0, 1.0)), ("loc_mode", ch("Relative to A"))]);
        b.con(g, "A", m, "frame");
        b.con(g, "B", gnd, "frame");
    }
    let f = b.add("force", "Unbalance", 470.0, 400.0, &[("dir", v3(0.0, 0.0, 100.0))]);
    b.con(f, "to", m1, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 2.0;
    s.f_max = 25.0;
    s.n_freq = 400;
    s.loss_factor = 0.0;
    b.p
}
