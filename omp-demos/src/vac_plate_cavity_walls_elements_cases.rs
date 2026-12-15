//! Plate-backed air cavity with P1 / P2 pressure elements and rigid / impedance walls (`vibroacoustic_cavity`).
#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomEntityKind, GeomInterfaceDef, GeomOp, GeomSelector, convert::rect_edge_interfaces};
use omp_core::library::Domain;
use omp_core::model::{Case, ChoiceCaseParam, Project, StudyKind, Value};

/// The panel and air box of the plate-backed cavity (aluminium 0.5 x 0.4 m, 1 mm, simply supported, box 0.1 m deep) with the pressure element
/// (P1 Tet4 or P2 Tet10) and the wall condition of the five other faces (rigid or locally reacting impedance zeta = 2) as case parameters.
///
/// Analytic reference: the rigid-wall box has the modes f = c/2 sqrt((l/Lx)^2 + (m/Ly)^2 + (n/Lz)^2): 343.0 (1,0,0), 428.75 (0,1,0) and 549.1 Hz (1,1,0)
/// for c = 343 m/s (Kinsler et al., Fundamentals of Acoustics, sec. 11.4); the coupled plate-cavity frequencies of Dowell, Gorman and Smith (1977, J. Sound
/// Vib. 52:519) are 51.68, 68.14, 82.86, 97.32 and 112.17 Hz.
pub fn build() -> Project {
    let mut b = B::new(
        "Plate-backed air cavity - P1 / P2 pressure elements and rigid / impedance walls (vibroacoustic cavity, cases)",
        "The aluminium panel (0.5 x 0.4 m, 1 mm, simply supported, Reissner shells 20 x 16) closing an air box 0.1 m deep (rho = 1.21 kg/m^3, c = 343 m/s, 50 mm mesh), with the case parameters [el] (P1 Tet4 or P2 Tet10 pressure elements) and \
[wl] (the other five faces rigid or locally reacting with the specific impedance ratio zeta = 2). A 1 N point force at (0.1, 0.1) m is swept from 20 to 160 Hz. Analytic check: the rigid-wall box modes c/2 sqrt((l/Lx)^2 + (m/Ly)^2 + (n/Lz)^2) are \
343.0, 428.75 and 549.1 Hz (metrics 'cavity f 2..4'); P2 gives 343.00, 428.76 and 549.10 Hz, P1 gives 344.33 (+0.4 %), 431.32 (+0.6 %) and 557.22 Hz (+1.5 %). The coupled plate-cavity frequencies of Dowell, Gorman and Smith (1977) are 51.68, 68.14, 82.86, 97.32 and 112.17 Hz; \
P2 gives 51.56, 68.19, 82.93, 96.62 and 111.87 Hz and P1 gives 51.64, 68.30, 83.05, 96.80 and 112.03 Hz (all within 1 %). The coupled modes use rigid walls, so they do not depend on [wl]; the wall impedance enters the frequency response: \
the peak SPL at the cavity centre is 145.9 dB (P2) and 146.4 dB (P1) with rigid walls and 115.5 dB with impedance walls (the walls absorb the power of the 1 N drive), and the power balance (input = structural loss + wall absorption) closes to 4e-13 in all four cases.",
    );
    let plate = b.add(
        "fe_shell",
        "Panel",
        360.0,
        230.0,
        &[("element", ch("Reissner shell (4-node)")), ("t", n(0.001)), ("E", n(7.0e10)), ("nu", n(0.3)), ("rho", n(2700.0)), ("gravity", Value::Bool(false))],
    );
    let mut ifaces = rect_edge_interfaces([0.25, 0.2], [0.5, 0.4], 0.0, ["edge x0", "edge x1", "edge y0", "edge y1"], Some(Domain::Mech));
    ifaces.push(GeomInterfaceDef {
        name: "wetted".into(),
        entity_kind: GeomEntityKind::Face,
        selectors: vec![GeomSelector::All],
        surface_only: true,
        frame_axis: None,
        default_domain: Some(Domain::Mech),
    });
    b.set_geom(plate, shell_asset(vec![geom_union(GeomOp::Rect { center: pv2([0.25, 0.2]), size: pv2([0.5, 0.4]), angle_deg: pnum(0.0) })], ifaces, 0.025));
    // simply supported: translations fixed, rotations free
    let pinned = [("crx", Value::Bool(false)), ("cry", Value::Bool(false)), ("crz", Value::Bool(false))];
    for (i, edge) in ["edge x0", "edge x1", "edge y0", "edge y1"].iter().enumerate() {
        let s = b.add("fixed_support", &format!("Pin {edge}"), 120.0, 110.0 + 80.0 * i as f32, &pinned);
        b.con(s, "to", plate, edge);
    }
    let cav = b.add(
        "vibroacoustic_cavity",
        "Air cavity",
        620.0,
        230.0,
        &[
            ("lx", n(0.5)),
            ("ly", n(0.4)),
            ("lz", n(0.1)),
            ("origin", v3(0.0, 0.0, -0.1)),
            ("face", ch("z max (top)")),
            ("element", Value::Param("el".into())),
            ("h", n(0.05)),
            ("n_cavity_modes", Value::Int(20)),
            ("rho", n(1.21)),
            ("c", n(343.0)),
            ("walls", Value::Param("wl".into())),
            ("zeta_re", n(2.0)),
            ("zeta_im", n(0.0)),
            ("eta", n(0.01)),
            ("excitation", ch("Point force on the structure")),
            ("force", n(1.0)),
            ("force_point", v3(0.1, 0.1, 0.0)),
            ("force_dir", v3(0.0, 0.0, -1.0)),
            ("f_min", n(20.0)),
            ("f_max", n(160.0)),
            ("n_freq", Value::Int(141)),
            ("probes", txt("0.25 0.2 -0.05")),
        ],
    );
    b.con(cav, "body", plate, "wetted");
    b.note(360.0, 90.0, "Rigid-wall box modes 343.0 / 428.75 / 549.1 Hz; coupled plate-cavity modes 51.7, 68.1, 82.9, 97.3, 112.2 Hz (Dowell).");
    let combos = [("P2, rigid walls", "P2 (Tet10)", "Rigid"), ("P1, rigid walls", "P1 (Tet4)", "Rigid"), ("P2, impedance walls", "P2 (Tet10)", "Impedance (all other faces)"), ("P1, impedance walls", "P1 (Tet4)", "Impedance (all other faces)")];
    b.p.cases.cases = combos.iter().map(|c| Case { name: c.0.into(), active: true }).collect();
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "el".into(), description: "pressure element".into(), options: vec!["P1 (Tet4)".into(), "P2 (Tet10)".into()], values: combos.iter().map(|c| c.1.into()).collect() },
        ChoiceCaseParam { name: "wl".into(), description: "other walls of the box".into(), options: vec!["Rigid".into(), "Impedance (all other faces)".into()], values: combos.iter().map(|c| c.2.into()).collect() },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 12;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
