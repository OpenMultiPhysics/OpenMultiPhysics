use crate::prelude::*;

pub fn build() -> Project {
    let (l, h) = (1.0f64, 0.05f64);
    let mut b = B::new(
        "Cantilever with a tip mass on a rigid (RBE2) tie: modal frequency",
        "A steel cantilever (1 x 0.05 x 0.05 m, Hexa 8 corotational, E = 210 GPa, nu = 0.3, 7800 kg/m3, 19.5 kg) clamped at x = 0 carries a 20 kg body (a heavy-metal cylinder socketed over the bar end, an imported STEP part) at the centroid of its tip face, tied to the face by a rigid coupling (RBE2). Modal study: the first bending modes (a degenerate pair, y and z) follow the Rayleigh single-degree-of-freedom beam, f = sqrt(3 E I / (M L^3)) / (2 pi) with the effective mass M = m_tip + (33/140) m_beam = 24.6 kg and I = h^4/12: 18.38 Hz; the Hexa 8 mesh is stiffer by about 3 % in bending, so the model gives about 1.5 % more. The default study is Modal, so the 1 N shaker force on the tip body and the sweep settings (2 to 40 Hz) are inactive; select the Frequency study to run them. There the response at low frequency is the static compliance L^3/(3 E I) = 3.05 um/N (mesh: 3.7 % lower) and the response peaks at the same frequency (see the test rbe2_modal_frequency).",
    );
    let bar = b.add(
        "fe_solid",
        "Bar",
        340.0,
        200.0,
        &[
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(2.1e11)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("gravity", Value::Bool(false)),
        ],
    );
    b.set_geom_mesh(
        bar,
        solid_box_asset(
            [0.0; 3],
            [l, h, h],
            vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
            0.0125,
        ),
        ElemShape::Hex8,
        0.0125,
        0.0125,
        1.3,
    );
    b.fix(bar, "root", 120.0, 200.0);
    // mass, center of mass (the tip-face centroid) and inertia are given, so the CAD part is only drawn
    let tip = b.add(
        "body",
        "Reference",
        740.0,
        200.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(20.0)),
            ("inertia", v3(0.033, 0.033, 0.033)),
            ("pos", v3(l, h / 2.0, h / 2.0)),
        ],
    );
    import_step(&mut b, tip, "tip_mass_socket");
    let rbe = b.add("fe_rbe2", "RBE2", 540.0, 200.0, &[("cm", Value::Text("123456".into()))]);
    b.con(rbe, "nodes", bar, "tip");
    b.con(rbe, "ref", tip, "frame");
    let f = b.add("force", "Shaker", 740.0, 340.0, &[("dir", v3(0.0, 0.0, 1.0)), ("point", v3(l, h / 2.0, h / 2.0))]);
    b.con(f, "to", tip, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 6;
    s.gravity = [0.0; 3];
    s.f_min = 2.0;
    s.f_max = 40.0;
    s.n_freq = 77;
    s.loss_factor = 0.02;
    b.p
}
