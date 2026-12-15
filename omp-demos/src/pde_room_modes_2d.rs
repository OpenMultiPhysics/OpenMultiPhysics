#![allow(unused_imports)]
use super::*;
use omp_core::geom::GeomOp;
use omp_core::model::{Project, StudyKind, Value};

/// Acoustic eigenmodes of a rectangular 2D room (5 m × 4 m, rigid walls) with the coefficient-form
/// PDE component (`pde_field_2d`, Acoustics physics, Lagrange P2 / Tri6).
///
/// Analytic check (rigid-walled rectangle, Neumann conditions, Kuttruff 2009, "Room Acoustics",
/// Eq. 3.24 in 2D): $f_{mn} = \frac{c_0}{2}\sqrt{(m/L_x)^2 + (n/L_y)^2}$ with $c_0 = 343$ m/s:
/// 0 (uniform pressure), 34.300 (1,0), 42.875 (0,1), 54.907 (1,1), 68.600 (2,0), 80.896 (2,1),
/// 85.750 (0,2), 92.356 (1,2), 102.900 (3,0), 109.814 Hz (2,2). With h = 0.25 m the P2 error of
/// the first nine nonzero modes is below 0.01 %.
pub fn build() -> Project {
    let mut b = B::new(
        "2D room acoustic modes - rectangular room eigenfrequencies",
        "Rectangular 2D room, 5 m x 4 m, rigid walls (zero normal velocity), air c0 = 343 m/s, solved as the Helmholtz \
eigenproblem -div(grad p) = (omega/c0)^2 p with quadratic triangles (PDE Field 2D, Acoustics, Modal study). \
Analytic check: f_mn = c0/2 * sqrt((m/Lx)^2 + (n/Ly)^2) = 0, 34.300, 42.875, 54.907, 68.600, 80.896, 85.750, \
92.356, 102.900, 109.814 Hz for (m,n) = (0,0) (1,0) (0,1) (1,1) (2,0) (2,1) (0,2) (1,2) (3,0) (2,2). \
The metrics f 1 ... f 10 match to better than 0.01 %; the field frames show the mode shapes cos(m pi x/Lx) cos(n pi y/Ly).",
    );
    let wall = b.add("fe_shell", "RoomEnclosure", 120.0, 160.0, &[("element", ch("Reissner shell (4-node)")), ("t", n(0.05))]);
    b.set_geom(
        wall,
        shell_asset(
            vec![geom_union(GeomOp::Rect { center: pv2([2.5, 2.0]), size: pv2([5.0, 4.0]), angle_deg: pnum(0.0) })],
            vec![all_iface("domain")],
            0.5,
        ),
    );
    let ac = b.add(
        "ac_domain",
        "RoomAir",
        560.0,
        160.0,
        &[("adim", ch("2D")), ("region", ch("Bounded (cavity)")), ("c", n(343.0)), ("rho", n(1.204))],
    );
    b.set_geom(ac, rect_asset("RoomAir", [2.5, 2.0], [5.0, 4.0], 0.0));
    let pde = b.add(
        "pde_field_2d",
        "Room",
        340.0,
        160.0,
        &[
            ("shape", ch("Rectangle")),
            ("lx", n(5.0)),
            ("ly", n(4.0)),
            ("element", ch("P2 (Tri6)")),
            ("h", n(0.25)),
            ("physics", ch("Acoustics")),
            ("c0", n(343.0)),
            ("bc_left", ch("Zero flux")),
            ("bc_right", ch("Zero flux")),
            ("bc_bottom", ch("Zero flux")),
            ("bc_top", ch("Zero flux")),
            ("probe", v3(0.4, 0.3, 0.0)),
        ],
    );
    b.con(pde, "part", wall, "domain");
    b.con(pde, "acoustic", ac, "boundaries");
    b.note(340.0, 50.0, "Rigid walls: every boundary group is 'Zero flux' (n·grad p = 0). Modal study, 10 modes: f_mn = c0/2·√((m/Lx)² + (n/Ly)²).");
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 10;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
