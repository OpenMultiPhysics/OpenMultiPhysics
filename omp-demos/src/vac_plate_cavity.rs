//! Simply supported plate backed by a closed air cavity: two-way vibroacoustic coupling of Chrono shell
//! modes with a finite-element pressure field (`vibroacoustic_cavity`).
#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomEntityKind, GeomInterfaceDef, GeomOp, GeomSelector, convert::rect_edge_interfaces};
use omp_core::library::Domain;
use omp_core::model::{Project, StudyKind, Value};

/// Aluminium panel 0.5 × 0.4 m, 1 mm, simply supported on all edges, closing an air cavity 0.1 m deep.
///
/// Analytic check (Pretlove 1965, J. Sound Vib. 2:197; Dowell, Gorman & Smith 1977, J. Sound Vib. 52:519):
/// in vacuo f_mn = (π/2)√(D/ρh)((m/a)² + (n/b)²) = 24.81 (1,1), 53.85 (2,1), 70.19 (1,2), 99.23 (2,2),
/// 102.26 Hz (3,1). Coupled (Dowell's modal solution with the 12 lowest plate modes and 16³ rigid-wall
/// cavity modes): 51.68, 68.14, 82.86, 97.32, 112.17, 145.61 Hz. The trapped air stiffens the volume-
/// displacing (1,1) mode from 24.8 Hz to about 97 Hz (Pretlove's single-mode air spring: 96.90 Hz) and adds
/// mass to the others ((2,1) 53.85 → 51.68 Hz).
pub fn build() -> Project {
    let mut b = B::new(
        "Plate-backed air cavity - two-way vibroacoustic modes (Dowell)",
        "An aluminium panel 0.5 × 0.4 m, 1 mm thick (E = 70 GPa, ν = 0.3, ρ = 2700 kg/m³, Reissner shells 20 × 16), simply supported on all four edges \
(Fixed Supports with the rotations released), closes an air-filled box 0.1 m deep (ρ = 1.21 kg/m³, c = 343 m/s) below it. The Modal study gives the 12 lowest \
in-vacuo plate modes; the Vibroacoustic Cavity couples them two ways with a P2 finite-element pressure field of the box (20 cavity modes with residual \
flexibility) and also sweeps the response to a 1 N point force at (0.1, 0.1) m from 20 to 160 Hz. \
Analytic check: in vacuo f_mn = (π/2)·sqrt(D/(ρh))·((m/a)² + (n/b)²) = 24.81, 53.85, 70.19, 99.23, 102.26 Hz (metrics 'in vacuo f i', within about 1 % for the shell mesh). \
Coupled (Dowell, Gorman & Smith 1977 modal solution, 12 plate modes): 51.68, 68.14, 82.86, 97.32, 112.17, 145.61 Hz (metrics 'coupled f i', within about 1.5 %). \
The trapped air stiffens the volume-displacing (1,1) mode from 24.8 Hz to about 97 Hz (Pretlove 1965 single-mode air spring: 96.90 Hz) and loads the other modes with mass \
((2,1): 53.85 → 51.68 Hz). The power balance of the response (force input = structural loss + power into the air, rigid walls: zero net) holds to round-off.",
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
            ("element", ch("P2 (Tet10)")),
            ("h", n(0.05)),
            ("n_cavity_modes", Value::Int(20)),
            ("rho", n(1.21)),
            ("c", n(343.0)),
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
    b.note(360.0, 90.0, "Plate modes in vacuo: 24.8, 53.9, 70.2, 99.2 Hz. Coupled with the trapped air (Dowell): 51.7, 68.1, 82.9, 97.3, 112.2 Hz.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 12;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
