//! Plate-backed air cavity with the panel on the x min face: coupled modes only, and the response to a volume-velocity point source in the cavity.
#![allow(unused_imports)]
use super::*;
use omp_core::fe::Plane;
use omp_core::geom::{GeomEntityKind, GeomInterfaceDef, GeomOp, GeomSelector};
use omp_core::library::Domain;
use omp_core::model::{Case, ChoiceCaseParam, Project, StudyKind, Value};

/// Edge interface of the panel along a line given in world coordinates (the panel is placed in the plane x = 0 by its work plane).
fn edge(name: &str, point: [f64; 3], normal: [f64; 3]) -> GeomInterfaceDef {
    GeomInterfaceDef {
        name: name.into(),
        entity_kind: GeomEntityKind::Line,
        selectors: vec![GeomSelector::Plane { point, normal, tol: 1.5e-6 }],
        surface_only: true,
        frame_axis: None,
        default_domain: Some(Domain::Mech),
    }
}

/// The aluminium panel of the Dowell plate-cavity problem (0.5 x 0.4 m, 1 mm, simply supported) turned into the plane x = 0 (u along y, v along z) and closing
/// the air box 0.1 m deep behind it (cavity face 'x min'). The 'excitation' and 'spacing' of the cavity are case parameters: 'None (coupled modes only)',
/// and a 1e-4 m^3/s volume-velocity point source in the box swept over 20 to 160 Hz with linear and logarithmic frequency spacing.
///
/// Analytic reference: in vacuo f_mn = (pi/2) sqrt(D / (rho h)) ((m/a)^2 + (n/b)^2) = 24.81, 53.85, 70.19, 99.23, 102.26 Hz (Pretlove 1965, J. Sound Vib. 2:197);
/// coupled with the air box (Dowell, Gorman and Smith 1977, J. Sound Vib. 52:519) 51.68, 68.14, 82.86, 97.32, 112.17 Hz. The orientation of the panel does
/// not change them; a point source excites the coupled modes, so the SPL response peaks at these frequencies.
pub fn build() -> Project {
    let mut b = B::new(
        "Plate-backed air cavity on the x min face - point source in the cavity, linear and logarithmic sweeps (vibroacoustic cavity, cases)",
        "The aluminium panel of the Dowell plate-cavity problem (0.5 x 0.4 m, 1 mm, E = 70 GPa, nu = 0.3, rho = 2700 kg/m^3, simply supported, Reissner shells 20 x 16) is placed in the plane x = 0 by the work plane of its geometry (u along y, v along z) and closes the air box \
0.1 x 0.5 x 0.4 m (rho = 1.21 kg/m^3, c = 343 m/s, P2 elements of 50 mm, 20 cavity modes with residual flexibility) on its 'x min' face. Three cases vary the excitation of the cavity [ex] and the frequency spacing [sp]: coupled modes only ('None (coupled modes only)'), and a volume-velocity point source of 1e-4 m^3/s at (0.05, 0.1, 0.1) m \
in the box swept from 20 to 160 Hz in 141 steps with 'Linear' and with 'Logarithmic' spacing (SPL at the panel centre (0.05, 0.25, 0.2) m and at (0.08, 0.4, 0.3) m). \
Analytic check: the in-vacuo plate modes f_mn = (pi/2) sqrt(D/(rho h)) ((m/a)^2 + (n/b)^2) are 24.81, 53.85, 70.19, 99.23 and 102.26 Hz (Pretlove 1965); computed 24.76, 53.69, 70.19, 98.45 and 102.22 Hz. The coupled plate-cavity frequencies of Dowell, Gorman and Smith (1977) are 51.68, 68.14, 82.86, 97.32 and 112.17 Hz; \
computed 51.56, 68.19, 82.92, 96.62 and 111.90 Hz (within 0.7 %), the same as for the panel on the top face, since the orientation of the panel changes nothing. With the source the SPL spectrum peaks at the coupled modes that move air: at 83 Hz (131.9 dB with linear spacing, 127.6 dB on the logarithmic grid, whose points miss the sharp peak), \
112 Hz and 151 Hz (coupled mode 7, 150.8 Hz); the panel centre has a dip at 25 Hz, the in-vacuo (1,1) mode that the air stiffens to 52 Hz. The power balance (source power = structural loss, rigid walls) closes to 8e-13. The three cases run in parallel in a few seconds (the two sweeps take longest).",
    );
    let plate = b.add(
        "fe_shell",
        "Panel",
        360.0,
        230.0,
        &[("element", ch("Reissner shell (4-node)")), ("t", n(0.001)), ("E", n(7.0e10)), ("nu", n(0.3)), ("rho", n(2700.0)), ("gravity", Value::Bool(false))],
    );
    let mut ifaces = vec![
        edge("edge x0", [0.0, 0.0, 0.2], [0.0, 1.0, 0.0]),
        edge("edge x1", [0.0, 0.5, 0.2], [0.0, 1.0, 0.0]),
        edge("edge y0", [0.0, 0.25, 0.0], [0.0, 0.0, 1.0]),
        edge("edge y1", [0.0, 0.25, 0.4], [0.0, 0.0, 1.0]),
    ];
    ifaces.push(GeomInterfaceDef {
        name: "wetted".into(),
        entity_kind: GeomEntityKind::Face,
        selectors: vec![GeomSelector::All],
        surface_only: true,
        frame_axis: None,
        default_domain: Some(Domain::Mech),
    });
    let mut asset = shell_asset(vec![geom_union(GeomOp::Rect { center: pv2([0.25, 0.2]), size: pv2([0.5, 0.4]), angle_deg: pnum(0.0) })], ifaces, 0.025);
    // work plane x = 0: (u, v, 0) -> (0, u, v)
    asset.plane = Plane { origin: [0.0; 3], rot: [90.0, 0.0, 90.0] };
    b.set_geom(plate, asset);
    // simply supported: translations fixed, rotations free
    let pinned = [("crx", Value::Bool(false)), ("cry", Value::Bool(false)), ("crz", Value::Bool(false))];
    for (k, name) in ["edge x0", "edge x1", "edge y0", "edge y1"].iter().enumerate() {
        let s = b.add("fixed_support", &format!("Pin {name}"), 120.0, 110.0 + 80.0 * k as f32, &pinned);
        b.con(s, "to", plate, name);
    }
    let cav = b.add(
        "vibroacoustic_cavity",
        "Air cavity",
        620.0,
        230.0,
        &[
            ("lx", n(0.1)),
            ("ly", n(0.5)),
            ("lz", n(0.4)),
            ("origin", v3(0.0, 0.0, 0.0)),
            ("face", ch("x min")),
            ("element", ch("P2 (Tet10)")),
            ("h", n(0.05)),
            ("n_cavity_modes", Value::Int(20)),
            ("rho", n(1.21)),
            ("c", n(343.0)),
            ("walls", ch("Rigid")),
            ("eta", n(0.01)),
            ("excitation", Value::Param("ex".into())),
            ("q_src", n(1.0e-4)),
            ("src_point", v3(0.05, 0.1, 0.1)),
            ("f_min", n(20.0)),
            ("f_max", n(160.0)),
            ("n_freq", Value::Int(141)),
            ("spacing", Value::Param("sp".into())),
            ("probes", txt("0.05 0.25 0.2; 0.08 0.4 0.3")),
        ],
    );
    b.con(cav, "body", plate, "wetted");
    b.note(360.0, 90.0, "Panel in the plane x = 0. Coupled modes 51.7, 68.1, 82.9, 97.3, 112.2 Hz (Dowell); SPL peaks at 83, 112 and 151 Hz.");
    let none = "None (coupled modes only)";
    let src = "Point source in the cavity (volume velocity)";
    let combos = [("Modes only", none, "Linear"), ("Point source, linear sweep", src, "Linear"), ("Point source, logarithmic sweep", src, "Logarithmic")];
    b.p.cases.cases = combos.iter().map(|c| Case { name: c.0.into(), active: true }).collect();
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "ex".into(),
            description: "excitation of the cavity".into(),
            options: vec![none.into(), "Point force on the structure".into(), src.into()],
            values: combos.iter().map(|c| c.1.into()).collect(),
        },
        ChoiceCaseParam {
            name: "sp".into(),
            description: "frequency spacing of the response sweep".into(),
            options: vec!["Linear".into(), "Logarithmic".into()],
            values: combos.iter().map(|c| c.2.into()).collect(),
        },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 12;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
