use crate::prelude::*;

pub fn build() -> Project {
    let mut b = B::new(
        "Bolt pretension and joint diagram",
        "A steel bolt shank (10 × 10 mm, 0.1 m, Hexa 8, E = 210 GPa: k_b = E A / L = 210 MN/m) is cut at mid-length into a head half, clamped at its base, and a nut half, which holds a 1 kg plate on a prismatic guide. The clamped members are the spring under the plate, k_c = 840 MN/m = 4 k_b. The Bolt Pretension section couples the two cut faces by distributing (RBE3) couplings and pulls them together with 10 kN (ramp to 0.1 s), then locks the reached length at 0.15 s. From 0.2 s to 0.3 s an external force of 5 kN pulls the plate up. Check (joint diagram): with Φ = k_b/(k_b + k_c) = 0.2, the bolt force rises from F_pre = 10 kN to F_pre + Φ F_ext = 11 kN, the member force falls from 10 kN to F_pre − (1 − Φ) F_ext = 6 kN; the joint separates only at F_ext = F_pre/(1 − Φ) = 12.5 kN. The Members spring (k_c = 4 k_b = 840 MN/m between the plate and the base) stands for the clamped members under the plate; they are not meshed, and their stiffness is what sets Φ.",
    );
    let e = 2.1e11;
    let attrs = |b: &mut B, name: &str, x: f32| b.add("fe_solid", name, x, 260.0, &[("element", ch("Hexa 8 (corotational)")), ("E", n(e)), ("nu", n(0.3)), ("rho", n(7800.0)), ("beta", n(1e-5)), ("gravity", Value::Bool(false))]);
    let head = attrs(&mut b, "Head half", 240.0);
    let nut = attrs(&mut b, "Nut half", 600.0);
    b.set_geom_mesh(
        head,
        solid_box_asset([0.0; 3], [0.01, 0.01, 0.05], vec![plane_iface("base", [0.0; 3], [0.0, 0.0, 1.0]), plane_iface("cut", [0.0, 0.0, 0.05], [0.0, 0.0, 1.0])], 0.005),
        ElemShape::Hex8,
        0.005,
        0.005,
        1.3,
    );
    b.set_geom_mesh(
        nut,
        solid_box_asset([0.0, 0.0, 0.05], [0.01, 0.01, 0.1], vec![plane_iface("cut", [0.0, 0.0, 0.05], [0.0, 0.0, 1.0]), plane_iface("top", [0.0, 0.0, 0.1], [0.0, 0.0, 1.0])], 0.005),
        ElemShape::Hex8,
        0.005,
        0.005,
        1.3,
    );
    b.fix(head, "base", 80.0, 260.0);
    let bolt = b.add(
        "bolt_pretension",
        "Pretension",
        420.0,
        260.0,
        &[("force", n(1e4)), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.1, y1: 1.0 })), ("t_lock", n(0.15)), ("axis", v3(0.0, 0.0, 1.0))],
    );
    b.con(bolt, "a", head, "cut");
    b.con(bolt, "b", nut, "cut");
    let plate = b.add("body", "Plate", 780.0, 260.0, &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(1.0)), ("pos", v3(0.005, 0.005, 0.1))]);
    // 1 kg steel plate of 60 x 60 x 36 mm (7800 kg/m3) sitting on the bolt top, next to the 10 x 10 mm shank.
    b.set_geom(plate, box_asset("Plate", [0.0, 0.0, 0.018], [0.06, 0.06, 0.036], [0.0; 3]));
    b.con(nut, "top", plate, "frame");
    let guide = b.add("prismatic", "Guide", 780.0, 420.0, &[("loc_mode", ch("Absolute")), ("pos", v3(0.005, 0.005, 0.1)), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(guide, "A", plate, "frame");
    let k_c = 4.0 * e * 1e-4 / 0.1;
    let member = b.add(
        "tsda",
        "Members",
        940.0,
        420.0,
        &[("pt_mode", ch("Absolute")), ("pa", v3(0.005, 0.005, 0.1)), ("pb", v3(0.005, 0.005, 0.0)), ("k", n(k_c)), ("c", n(2e4)), ("l0", n(-1.0))],
    );
    b.con(member, "A", plate, "frame");
    let fext = b.add("force", "External load", 940.0, 260.0, &[("dir", v3(0.0, 0.0, 5e3)), ("point", v3(0.005, 0.005, 0.1)), ("fn", f(FnSpec::Step { t0: 0.2, y0: 0.0, t1: 0.3, y1: 1.0 }))]);
    b.con(fext, "to", plate, "frame");
    let s = &mut b.p.study;
    s.t_end = 0.4;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::EulerImplicit;
    s.gravity = [0.0; 3];
    b.p
}
