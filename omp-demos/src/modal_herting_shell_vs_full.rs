#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomOp, convert::rect_edge_interfaces};
use omp_core::library::Domain;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Two identical clamped aluminium plates (Reissner shells), one full and one reduced by the Herting method (Chrono::Modal): the reduced plate keeps the nodes of
/// its clamped edge and its tip edge as boundary nodes and replaces all other nodes by modal coordinates (6 rigid-body modes plus 14 free-free modes).
///
/// Reference: the same plate unreduced (`plate_modal`) gives 9.458, 31.03, 58.50, 104.67 and 139.63 Hz for the first five modes; the lowest Kirchhoff estimate for a
/// cantilever plate, f1 = 0.56 / L^2 sqrt(D / (rho h)) with D = E h^3 / (12 (1 - nu^2)) (Leissa, Vibration of Plates, 1969), is 9.7 Hz for the 0.6 x 0.4 x 0.004 m plate.
/// Each frequency appears twice (full and reduced plate), so 12 modes list six pairs (the sixth full-plate mode is 168.73 Hz). With the clamp held by constraint links on
/// the boundary nodes of the reduced plate, a trial run (clamp with free drilling rotation) gave pairs equal to better than 1e-5 relative.
pub fn build() -> Project {
    let mut b = B::new(
        "Clamped plates - full shell model and Herting reduction",
        "Two identical 0.6 x 0.4 x 0.004 m aluminium plates (E = 70 GPa, nu = 0.33, rho = 2700 kg/m3, Reissner 4-node shells on a 0.05 m mesh, no damping), each clamped along its \
edge x0 by a Fixed Support. The first plate is the full finite-element model; the second is reduced with the Herting method (Chrono::Modal): the nodes of its clamped edge and its tip edge stay \
as boundary nodes and all other nodes are replaced by 20 modal coordinates (the 6 rigid-body modes and 14 free-free modes). Check: every frequency of the modal list (12 modes) appears twice, once per \
plate, and the reduced plate agrees with the full one to better than 0.1 %. Full-plate frequencies (the same plate in 'plate_modal'): 9.458, 31.03, 58.50, 104.67, 139.63 and 168.73 Hz; the Kirchhoff \
estimate for the first mode of a cantilever plate, f1 = 0.56 / L^2 sqrt(D/(rho h)) = 9.7 Hz (Leissa, Vibration of Plates, 1969), is 2.5 % above the shell result.",
    );
    let plate = |b: &mut B, name: &str, cy: f64, y: f32, reduce: bool| {
        let mut attrs: Vec<(&str, Value)> = vec![
            ("element", ch("Reissner shell (4-node)")),
            ("t", n(0.004)),
            ("E", n(7e10)),
            ("nu", n(0.33)),
            ("rho", n(2700.0)),
            ("beta", n(0.0)),
            ("gravity", no()),
        ];
        let mut ifaces = rect_edge_interfaces([0.3, cy], [0.6, 0.4], 0.0, ["edge x0", "edge x1", "edge y0", "edge y1"], Some(Domain::Mech));
        if reduce {
            attrs.push(("reduce", yes()));
            attrs.push(("reduction", ch("Herting")));
            attrs.push(("n_modes", i(20)));
            // boundary nodes of the reduced part: the clamped edge and the tip edge only
            ifaces.truncate(2);
        }
        let pl = b.add("fe_shell", name, 360.0, y, &attrs);
        b.set_geom(pl, shell_asset(vec![geom_union(GeomOp::Rect { center: pv2([0.3, cy]), size: pv2([0.6, 0.4]), angle_deg: pnum(0.0) })], ifaces, 0.05));
        b.fix(pl, "edge x0", 140.0, y);
    };
    plate(&mut b, "Plate full", 0.2, 130.0, false);
    plate(&mut b, "Plate Herting", 1.0, 330.0, true);
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 12;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
