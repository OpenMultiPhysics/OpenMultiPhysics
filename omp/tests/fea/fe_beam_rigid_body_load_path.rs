//! FE part wired to a rigid body: the load path through an FE beam. A rigid hub (m = 2 kg, a 0.1 m cube of density
//! 2000 kg/m³) is welded to the tip of a horizontal cantilever (L = 1 m, 0.02 × 0.02 m section, E = 2e11 Pa, beam weight
//! off) through the beam's "end B" interface and carries its weight in a static solve under g = 9.81 m/s².
//! Statics: the root support reaction is the hub weight, Fz = +m·g = 19.62 N (upward on the part), Fx = 0 and the root
//! moment is M_y = -m·g·L = -19.62 N·m (negative: the support resists the hub's moment). The beam deflects by
//! δ = m·g·L³/(3·E·I) = 2.4525e-3 m, and the hub (rigid, welded) sits exactly at the tip node.
//! Elements: Euler, IGA (Cosserat rod) and Timoshenko beams.
//! Tolerances: reaction and moment 1e-3 (the runs gave 19.6200 N and -19.6199 N·m: equilibrium is exact up to the solver
//! tolerance), deflection 1 % (the runs gave 2.4525e-3, 2.4515e-3 and 2.4531e-3 m, i.e. below 0.05 %; the IGA and
//! Timoshenko elements are not exact for a tip load), hub minus tip position 1e-6 m (rigid weld, the runs agreed to all
//! printed digits).

use crate::common::*;

#[test]
fn fe_beam_rigid_body_load_path() {
    let (l, w, e, g) = (1.0f64, 0.02f64, 2e11f64, 9.81f64);
    let m = 2000.0 * 0.1f64.powi(3);
    let weight = m * g;
    let delta = weight * l.powi(3) / (3.0 * e * w.powi(4) / 12.0);
    let mut fails = vec![];
    for el in ["Euler beam", "IGA beam (Cosserat rod)", "Tapered Timoshenko beam"] {
        let mut bld = B::new("beam with hub", "");
        let bm = bld.add(
            "fe_line",
            "Beam",
            300.0,
            100.0,
            &[
                ("element", ch(el)),
                ("size", n(0.1)),
                ("min_size", n(0.1)),
                ("wy", n(w)),
                ("wz", n(w)),
                ("E", n(e)),
                ("nu", n(0.0)),
                ("rho", n(7800.0)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(bm, line(vec![[0.0; 3], [l, 0.0, 0.0]], vec![]));
        let root = bld.add("fixed_support", "Root", 100.0, 100.0, &[]);
        bld.con(root, "to", bm, "end A");
        let hub = bld.add("body", "Hub", 500.0, 100.0, &[("density", n(2000.0)), ("pos", v3(l, 0.0, 0.0))]);
        bld.set_geom(hub, box_asset("Hub", [0.0; 3], [0.1, 0.1, 0.1], [0.0; 3]));
        bld.con(bm, "end B", hub, "frame");
        let mut p = bld.p;
        static_study(&mut p);
        p.study.gravity = [0.0, 0.0, -g];
        let r = run(&p, 0);
        let (fz, fx, my) =
            (last(&r, "Root", "reaction Fz"), last(&r, "Root", "reaction Fx"), last(&r, "Root", "reaction Ty"));
        let (tip, hub_z) = (last(&r, "Beam", "end B displacement z"), last(&r, "Hub", "position z"));
        if rel(fz, weight) >= 1e-3 || fx.abs() > 1e-3 * weight {
            fails.push(format!("{el}: root force (Fx, Fz) = ({fx:.3e}, {fz:.4}) N vs (0, {weight:.4}) N"));
        }
        if rel(my, -weight * l) >= 1e-3 {
            fails.push(format!("{el}: root moment My = {my:.4} N·m vs {:.4} N·m", -weight * l));
        }
        if rel(-tip, delta) >= 0.01 {
            fails.push(format!("{el}: tip deflection {:.5e} m vs m·g·L³/(3EI) = {delta:.5e} m", -tip));
        }
        if (hub_z - tip).abs() > 1e-6 {
            fails.push(format!("{el}: hub z = {hub_z:.7e} m differs from the tip node's {tip:.7e} m"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
