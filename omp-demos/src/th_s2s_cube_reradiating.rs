#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Cubic enclosure with a hot and a cold face and four reradiating (adiabatic) walls.
///
/// Unit cube, all faces `ε = 0.8`, face x0 at 600 K, face x1 at 300 K, the four side walls floating.
/// View factors (Howell C-11 / C-14): `F_12 = 0.19982` between opposite faces, `0.20004` between adjacent ones.
/// By symmetry the four walls share one radiosity; the network `1 – (2 + reradiating wall) – 2` gives
/// `Q = σ(T_1⁴ − T_2⁴) / [2(1 − ε)/(εA) + 1/(A F_12 + 1/(2/(A F_1r)))] = 3179 W`
/// and the walls settle at `T_r = ((T_1⁴ + T_2⁴)/2)^{1/4} = 512.24 K`.
pub fn build() -> Project {
    let mut b = B::new(
        "S2S radiation in a cube with reradiating walls",
        "Gray-diffuse S2S enclosure (th_s2s_enclosure, Box with 6 faces, 1 m cube, emissivity 0.8 everywhere): face x0 held at 600 K, face x1 at 300 K, the four side walls are not connected (adiabatic reradiating surfaces whose temperature follows from the radiation balance). Closed-form view factors (Analytic method): F12 = 0.19982 for opposite faces, 0.20004 for adjacent faces (rows sum to 1). Analytic result from the radiosity resistance network with the four equal walls lumped as one reradiating surface: net exchange Q = 3179 W from the hot to the cold face (the 'heat flow out' channel of the Fixed Temperature components, equal and opposite), and a wall temperature Tr = ((T1^4 + T2^4)/2)^(1/4) = 512.2 K (channels 'Cube [x0]'... 'Cube [z1]' on the side walls y0, y1, z0, z1). Switch the view factors to 'Ray casting (BVH)' to see the quasi-Monte-Carlo estimate (agreement about 0.5 %).",
    );
    let enc = b.add(
        "th_s2s_enclosure",
        "Cube",
        360.0,
        200.0,
        &[
            ("geometry", ch("Box (6 faces)")),
            ("lx", n(1.0)),
            ("ly", n(1.0)),
            ("lz", n(1.0)),
            ("emissivity", n(0.8)),
            ("view_method", ch("Analytic (plates, box)")),
            ("smooth", yes()),
            ("t_env", n(293.15)),
        ],
    );
    let hot = b.add("th_temperature", "Face_x0_600K", 120.0, 200.0, &[("T", fc(600.0))]);
    let cold = b.add("th_temperature", "Face_x1_300K", 620.0, 200.0, &[("T", fc(300.0))]);
    b.con(enc, "s1", hot, "node");
    b.con(enc, "s2", cold, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.t_end = 1.0;
    s.dt = 1.0;
    s.out_dt = 1.0;
    s.gravity = [0.0; 3];
    b.p
}
