use crate::prelude::*;

/// Two identical cantilevers, one as a full finite-element model and one reduced by the Herting method.
pub fn build() -> Project {
    let mut b = B::new(
        "Cantilever beams - full model and Herting reduction",
        "Two identical 2 m steel cantilevers (50 x 50 mm, E = 210 GPa, nu = 0.3, rho = 7800 kg/m3, 20 Euler elements, no damping, no gravity); the first is the full finite-element model, the second is reduced to 8 modes with the Herting method (modal assembly with the interface node kept). Check: the modes of both beams coincide, as two bending planes of each beam give four modes at the same frequency. Euler-Bernoulli theory: f_n = lambda_n^2 / (2 pi L^2) sqrt(E I / (rho A)) with lambda = 1.8751, 4.6941, 7.8548 and sqrt(E I / (rho A)) = 74.89 m2/s: f1 = 10.48 Hz, f2 = 65.66 Hz, f3 = 183.9 Hz. Run (8 modes): 10.4533 Hz (x4: two beams, two planes) and 64.880 / 64.881 Hz (x4), so the full and the reduced beam agree to better than 1e-4 relative; the finite elements lie 0.2 % (f1) and 1.2 % (f2) below the Euler-Bernoulli values.",
    );
    // both stands share one CAD part
    let mut stand = None;
    let mut beam = |b: &mut B, tag: &str, y: f64, reduce: bool, py: f32| {
        let base = b.add(
            "body",
            &format!("Base{tag}"),
            80.0,
            py,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(800.0)),
                ("inertia", v3(1600.0 / 3.0, 1000.0 / 3.0, 1000.0 / 3.0)),
                ("pos", v3(-0.5, y, 0.0)),
            ],
        );
        match stand {
            Some(id) => b.bind_geom(base, id),
            None => stand = Some(import_step(b, base, "clamp_stand")),
        }
        b.fix(base, "frame", 80.0, py + 140.0);
        let mut attrs: Vec<(&str, Value)> = vec![
            ("element", ch("Euler beam")),
            ("wy", n(0.05)),
            ("wz", n(0.05)),
            ("E", n(2.1e11)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("alpha", n(0.0)),
            ("beta", n(0.0)),
            ("gravity", Value::Bool(false)),
        ];
        if reduce {
            attrs.push(("reduce", Value::Bool(true)));
            attrs.push(("reduction", ch("Herting")));
            attrs.push(("n_modes", i(8)));
        }
        let beam = b.add("fe_line", &format!("Beam{tag}"), 320.0, py, &attrs);
        b.set_geom(beam, line_asset(vec![[0.0, y, 0.0], [2.0, y, 0.0]], vec![], 0.1));
        b.con(beam, "end A", base, "frame");
    };
    beam(&mut b, "", 0.0, false, 100.0);
    beam(&mut b, "_H", 3.0, true, 380.0);
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 8;
    s.gravity = [0.0; 3];
    b.p
}
