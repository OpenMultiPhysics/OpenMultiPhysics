use crate::prelude::*;

/// A bladed turbine wheel about x: hub, web and rim of a disc `t` thick with tip radius `r`, carrying 16 blades set at
/// 35 degrees to the axis. Mass and inertia are given on the body, so the shape is only drawn.
fn wheel_asset(name: &str, r: f64, t: f64) -> GeometryAsset {
    let disc = |half: f64, radius: f64| GeomOp::Cylinder {
        a: pv3([-half, 0.0, 0.0]),
        b: pv3([half, 0.0, 0.0]),
        radius: pnum(radius),
    };
    let (root, set) = (0.81 * r, 35f64.to_radians());
    let mut shapes =
        vec![("Hub", disc(t / 2.0, 0.45 * r)), ("Web", disc(t / 5.0, root - 0.01)), ("Rim", disc(0.36 * t, root))];
    let blades = [
        "Blade 1", "Blade 2", "Blade 3", "Blade 4", "Blade 5", "Blade 6", "Blade 7", "Blade 8", "Blade 9", "Blade 10",
        "Blade 11", "Blade 12", "Blade 13", "Blade 14", "Blade 15", "Blade 16",
    ];
    for (k, blade) in blades.into_iter().enumerate() {
        // turned by `set` about its own radial axis (z), then to its angle about x; as angles about x, y and z
        let (s, c) = (std::f64::consts::TAU * k as f64 / 16.0).sin_cos();
        let (sb, cb) = set.sin_cos();
        let rot = [(s * cb).atan2(c), -(s * sb).asin(), (c * sb).atan2(cb)].map(f64::to_degrees);
        let mid = (root - 0.008 + r) / 2.0;
        let shape = GeomOp::Box {
            center: pv3([0.0, -mid * s, mid * c]),
            size: pv3([0.95 * t, 0.007, r - root + 0.008]),
            rot_deg: pv3(rot),
        };
        shapes.push((blade, shape));
    }
    cad_union(name, shapes)
}

/// Flexible three-wheel turbine rotor on two plain journal bearings: rotordynamics analysis (Campbell
/// diagram, critical speeds, oil-whip threshold, unbalance response) and a run-up transient, with three
/// cases on bearing clearance and oil viscosity.
pub fn build() -> Project {
    let mut b = B::new(
        "Turbine rotor on journal bearings - Campbell diagram, critical speed, oil-whip threshold, unbalance response (cases)",
        "A 1.6 m steel shaft (d = 160 mm, Timoshenko beam elements, E = 207 GPa, 7850 kg/m^3, shaft damping beta = 2e-5 s) carries three wheels (95.5 kg at x = 0.45 m, 133.2 kg at 0.95 m and 1.15 m) and runs in two plain journal bearings at x = 0.1 m and 1.5 m (D = 100 mm, L = 40 mm, short-bearing film). A speed motor runs the rotor up to 7000 rpm in 1 s. The Rotordynamics analysis builds the lateral rotor model from the map (shaft stations, wheels as rigid disks with gyroscopic moments, bearings linearized at their equilibrium for every speed) and sweeps 500-12000 rpm: Campbell diagram, log decrements, critical speeds, separation margin, stability threshold and the response to an unbalance of 1e-3 kg m on Wheel 2. Cases: (A) clearance 150 um, oil 0.008 Pa s; (B) 100 um, 0.008 Pa s; (C) 100 um, cold oil 0.03 Pa s.\n\nChecks. Rotor mass 252.5 + 95.5 + 2 x 133.2 = 614.4 kg; the lever rule gives the bearing loads 2781 N (A) and 3246 N (B), the radial force of Bearing A at the end of the run. Ocvirk short bearing at 7000 rpm: S = mu N L D / W (R/c)^2 and S (L/D)^2 = (1 - eps^2)^2 / (pi eps sqrt(pi^2 (1 - eps^2) + 16 eps^2)) give for Bearing A eps = 0.742 (A), 0.626 (B), 0.364 (C), attitude angles atan(pi sqrt(1 - eps^2) / (4 eps)) = 35.4, 44.4 and 63.5 deg; the transient settles on the same values. A lightly loaded plain bearing (small eps) is unstable above about twice the first critical speed of the rotor on the film: the analysis finds the oil-whip threshold near 10050 rpm (A), 7430 rpm (B) and 6310 rpm (C, below the operating speed: UNSTABLE, whirl frequency ratio 0.52, close to the half-frequency whirl of a short bearing). Case C shows it in the transient: after about 1 s at full speed the first mode (56 Hz) grows into an oil-whip limit cycle (Bearing A eccentricity ratio about 0.87, Wheel 2 orbit radius about 0.16 mm), while cases A and B stay centred on their equilibrium. The unbalance response of Wheel 2 peaks near 4800-5000 rpm at the 1x critical speed of the second mode, about 12 um for A and B; the stiffer, better damped film of case C lowers it to about 7.5 um; at 7000 rpm all three cases respond with about 3.5 um.",
    );
    let gnd = b.add("ground", "Housing", 140.0, 470.0, &[]);
    let w_op = 7000.0 * std::f64::consts::PI / 30.0;
    let mot = b.add(
        "motor_rot",
        "Drive",
        140.0,
        220.0,
        &[
            ("mode", ch("Speed")),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1.0, y1: w_op })),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("guide", ch("Free")),
        ],
    );
    let shaft = b.add(
        "fe_line",
        "Shaft",
        460.0,
        220.0,
        &[
            ("element", ch("Tapered Timoshenko beam")),
            ("section", ch("Circular")),
            ("wy", n(0.16)),
            ("E", n(2.07e11)),
            ("nu", n(0.3)),
            ("rho", n(7850.0)),
            ("beta", n(2e-5)),
            ("gravity", Value::Bool(true)),
        ],
    );
    let stations = [("brg A", 0.1), ("brg B", 1.5), ("wheel 1", 0.45), ("wheel 2", 0.95), ("wheel 3", 1.15)];
    b.set_geom(
        shaft,
        line_asset(
            vec![[0.0, 0.0, 0.0], [1.6, 0.0, 0.0]],
            stations.iter().map(|(name, x)| near_iface(name, [*x, 0.0, 0.0])).collect(),
            0.1,
        ),
    );
    // wheels: steel disks (radius, thickness) at their axial stations
    for (k, (x, r, t, px)) in
        [(0.45, 0.22, 0.08, 340.0), (0.95, 0.3, 0.06, 460.0), (1.15, 0.3, 0.06, 580.0)].into_iter().enumerate()
    {
        let name = format!("Wheel {}", k + 1);
        // a steel disc of the tip radius and thickness; x is the polar axis
        let m = 7850.0 * std::f64::consts::PI * r * r * t;
        let across = m * (3.0 * r * r + t * t) / 12.0;
        let params = [
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m)),
            ("inertia", v3(m * r * r / 2.0, across, across)),
            ("pos", v3(x, 0.0, 0.0)),
        ];
        let w = b.add("body", &name, px, 70.0, &params);
        b.set_geom(w, wheel_asset(&name, r, t));
        b.con(w, "frame", shaft, &format!("wheel {}", k + 1));
    }
    let journal = |b: &mut B, name: &str, x: f64, k_axial: f64, px: f32| -> u32 {
        b.add(
            "bearing_journal",
            name,
            px,
            360.0,
            &[
                ("loc_mode", ch("Absolute")),
                ("pos", v3(x, 0.0, 0.0)),
                ("axis", v3(1.0, 0.0, 0.0)),
                ("d", n(0.1)),
                ("l", n(0.04)),
                ("clearance", Value::Param("c".into())),
                ("mu", Value::Param("mu".into())),
                ("film", ch("Short bearing (Ocvirk, π-film)")),
                ("k_axial", n(k_axial)),
            ],
        )
    };
    let ja = journal(&mut b, "Bearing A", 0.1, 1e8, 340.0);
    let jb = journal(&mut b, "Bearing B", 1.5, 0.0, 580.0);
    let rd = b.add(
        "rotor_dynamics",
        "Rotordynamics",
        800.0,
        220.0,
        &[
            ("speed_min", n(500.0)),
            ("speed_max", n(12000.0)),
            ("n_speeds", Value::Int(116)),
            ("n_modes", Value::Int(6)),
            ("orders", txt("1, 2")),
            ("unbalance", txt("1e-3  0  Wheel 2")),
        ],
    );
    b.con(mot, "rotor", shaft, "end A");
    b.con(mot, "stator", gnd, "frame");
    b.con(ja, "A", shaft, "brg A");
    b.con(ja, "B", gnd, "frame");
    b.con(jb, "A", shaft, "brg B");
    b.con(jb, "B", gnd, "frame");
    b.con(rd, "rotor", shaft, "end B");
    b.p.cases.cases = ["A: c 150 um, 0.008 Pa s", "B: c 100 um, 0.008 Pa s", "C: c 100 um, cold oil 0.03 Pa s"]
        .iter()
        .map(|s| Case { name: (*s).into(), active: true })
        .collect();
    b.p.cases.params = vec![
        CaseParam {
            name: "c".into(),
            unit: "m".into(),
            description: "radial clearance of both bearings".into(),
            values: vec![150e-6, 100e-6, 100e-6],
        },
        CaseParam {
            name: "mu".into(),
            unit: "Pa s".into(),
            description: "oil viscosity".into(),
            values: vec![0.008, 0.008, 0.03],
        },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 3.0;
    s.dt = 1e-4;
    s.out_dt = 2e-3;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}
