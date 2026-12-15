#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{Project, StudyKind, Value};

/// Ring sector with cyclic symmetry, all harmonic indices.
///
/// Thin-ring bending ω_k = √(E h²/(12 ρ R⁴)) k(k² − 1)/√(k² + 1) (Blevins 1979): k = 2 706.5 Hz (FE 703.8 Hz),
/// k = 3 1998 Hz (FE 1974 Hz).
pub fn build() -> Project {
    let mut b = B::new(
        "Ring modes from one sector - cyclic symmetry by nodal diameter (plane FE)",
        "Free steel ring (r = 90...100 mm, 10 mm thick, E = 210 GPa, rho = 7850 kg/m^3) modelled by one 30 deg sector of 4 x 2 Q8 elements (Elastic part 2D, Modal, cyclic symmetry with N = 12 sectors). Each harmonic index k = 0...6 (nodal diameters) is solved on the sector with u_high = exp(i k alpha) R(alpha) u_low; together the harmonics give the spectrum of the whole ring (identical to a full 12-sector model to 1e-10). k = 0 and k = 1 contain the rigid-body modes (0 Hz). Analytic check (thin ring in-plane bending, Blevins 1979): f_k = sqrt(E h^2 / (12 rho R^4)) k (k^2 - 1) / sqrt(k^2 + 1) / (2 pi) = 706.5 Hz for k = 2 (FE 703.8 Hz, -0.4 %) and 1998 Hz for k = 3 (FE 1974 Hz, -1.2 %); the deviation grows with k as shear and rotary inertia of the thick ring (h/R = 0.1) set in. Curves: frequency per harmonic index (nodal-diameter diagram); fields: sector mode shapes.",
    );
    let part = b.add(
        "fe_solid",
        "SteelRing",
        160.0,
        160.0,
        &[("element", ch("Tetra 10 (corotational)")), ("E", n(210.0e9)), ("nu", n(0.3)), ("rho", n(7850.0))],
    );
    b.set_geom_mesh(
        part,
        solid_box_asset([0.09, 0.0, 0.0], [0.1, 0.05, 0.01], vec![all_iface("domain")], 0.01),
        ElemShape::Tet10,
        0.01,
        0.01,
        1.3,
    );
    let analysis = b.add(
        "solid_elastic_2d",
        "Ring sector",
        400.0,
        160.0,
        &[
            ("shape", ch("Ring sector")),
            ("r_in", n(0.09)),
            ("r_out", n(0.1)),
            ("n_sectors", i(12)),
            ("harmonic", i(-1)),
            ("e", n(210.0e9)),
            ("nu", n(0.3)),
            ("rho", n(7850.0)),
            ("plane", ch("Plane stress")),
            ("thickness", n(0.01)),
            ("element", ch("Q8 (quadratic)")),
            ("n_t", i(4)),
            ("n_r", i(2)),
        ],
    );
    b.con(analysis, "part", part, "domain");
    b.note(260.0, 50.0, "One 30 deg sector, k = 0...6. k = 2 bending: 703.8 Hz vs ring theory 706.5 Hz.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 4;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
