#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Two large parallel gray plates (S2S radiosity enclosure): net exchange against the classical formula.
///
/// Plates 100 m × 100 m a gap of 0.1 m apart (aspect ratio 1000, `F_12 = 0.9980` from Hottel's closed form),
/// `ε_1 = 0.8` at 400 K and `ε_2 = 0.5` at 300 K. For infinite plates
/// `q = σ(T_1⁴ − T_2⁴)/(1/ε_1 + 1/ε_2 − 1) = 441.03 W/m²`; the edge leakage to the 293.15 K surroundings
/// (`1 − F_12 = 0.2 %`) changes it slightly: the radiosity solution gives 442.7 W/m² leaving plate 1 and
/// 439.9 W/m² reaching plate 2.
pub fn build() -> Project {
    let mut b = B::new(
        "S2S radiation between two large parallel plates",
        "Surface-to-surface radiation (th_s2s_enclosure) between two 100 m x 100 m gray plates 0.1 m apart: plate 1 (emissivity 0.8) held at 400 K, plate 2 (emissivity 0.5) held at 300 K, surroundings 293.15 K. View factor F12 = 0.9980 from Hottel's closed form for aligned parallel rectangles (the Analytic method; switch the enclosure to 'Ray casting (BVH)' for cosine-weighted ray casting, which agrees to about 0.3 %). For infinite plates the net exchange is q = sigma (T1^4 - T2^4) / (1/e1 + 1/e2 - 1) = 441.0 W/m^2, i.e. 4.41 GW over 1e4 m^2; the solved network gives 442.7 W/m^2 leaving plate 1 (the small excess goes to the surroundings through the plate edges) and 439.9 W/m^2 reaching plate 2. Compare the 'heat flow out' channels of the two Fixed Temperature components divided by 1e4 m^2.",
    );
    let enc = b.add(
        "th_s2s_enclosure",
        "Plates",
        300.0,
        180.0,
        &[
            ("geometry", ch("Parallel plates")),
            ("a", n(100.0)),
            ("b", n(100.0)),
            ("gap", n(0.1)),
            ("emissivity", n(0.8)),
            ("eps_list", txt("0.8, 0.5")),
            ("view_method", ch("Analytic (plates, box)")),
            ("smooth", yes()),
            ("t_env", n(293.15)),
        ],
    );
    let hot = b.add("th_temperature", "Plate1_400K", 80.0, 100.0, &[("T", fc(400.0))]);
    let cold = b.add("th_temperature", "Plate2_300K", 80.0, 280.0, &[("T", fc(300.0))]);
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
