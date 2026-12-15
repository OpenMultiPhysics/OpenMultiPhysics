#![allow(unused_imports)]
use super::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::link::MagInlineRegion;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

fn reg(id: u32, name: &str, material: &str, sigma: Option<f64>, features: Vec<Feature>) -> MagInlineRegion {
    MagInlineRegion {
        id: Some(id),
        name: name.into(),
        material: material.into(),
        features,
        sigma,
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: None,
    }
}

fn circle(cx: f64, r: f64, op: BoolOp) -> Feature {
    Feature { op, shape: Shape::Circle { center: [cx, 0.0], r } }
}

/// Skin effect in a pair of round copper wires (go and return, radius a = 10 mm, centre distance 0.1 m, depth 1 m, sigma = 5.8e7 S/m)
/// driven by 100 A peak, 2D planar time-harmonic MQS with a 'Solid conductor' winding (Frequency study, 20 to 320 Hz, 5 log steps,
/// Tri6 elements, Kelvin far-field).
///
/// Analytic reference (Smythe, Static and Dynamic Electricity; Jackson sec. 5.18): the AC resistance of an isolated round wire is
/// R_ac / R_dc = Re{ (k a / 2) J_0(k a) / J_1(k a) }, k = (1 - j) / delta, delta = sqrt(2 / (omega mu_0 sigma)). With
/// R_dc = 2 / (sigma pi a^2) = 0.1098 mOhm (both wires, 1 m), the Joule loss P = I^2 R_ac / 2 is
/// 0.551, 0.558, 0.585, 0.675 and 0.886 W at 20, 40, 80, 160 and 320 Hz (a / delta = 0.68, 0.96, 1.35, 1.91, 2.71).
pub fn build() -> Project {
    let mut b = B::new(
        "Skin effect in a round-wire pair - solid conductor winding, eddy loss versus frequency (2D, Tri6)",
        "A go and a return copper wire (radius 10 mm, sigma = 5.8e7 S/m, centre distance 0.1 m, 1 m deep) form one 'Solid conductor' winding (return region with negative \
polarity) carrying 100 A peak in a 2D planar time-harmonic MQS domain (Tri6 elements of 4 mm in a disc of radius 0.25 m with the Kelvin far-field boundary). The Frequency \
study runs 20 to 320 Hz in 5 logarithmic steps. Analytic check (isolated round wire; Smythe, Static and Dynamic Electricity): R_ac/R_dc = Re[(ka/2) J0(ka)/J1(ka)] with \
k = (1-j)/delta, so the Joule loss P = I^2 R_ac / 2 with R_dc = 2/(sigma pi a^2) = 0.1098 mOhm is 0.551, 0.558, 0.585, 0.675 and 0.886 W at the five frequencies \
(a/delta = 0.68, 0.96, 1.35, 1.91, 2.71, R_ac/R_dc = 1.004 to 1.614). The computed spectrum 'eddy loss' of the domain is 0.552, 0.560, 0.589, 0.683 and 0.899 W: 0.2 % to \
1.5 % above the isolated-wire values, the proximity effect of the return wire at d/a = 10 (the error grows with a/delta; 4 mm elements resolve delta = 3.5 mm at \
320 Hz only coarsely).",
    );
    let (a, d) = (0.01, 0.1);
    let regions = vec![
        reg(0, "air", "Air", None, vec![circle(0.0, 0.25, BoolOp::Union), circle(-d / 2.0, a, BoolOp::Subtract), circle(d / 2.0, a, BoolOp::Subtract)]),
        reg(1, "go", "Copper", Some(5.8e7), vec![circle(-d / 2.0, a, BoolOp::Union)]),
        reg(2, "ret", "Copper", Some(5.8e7), vec![circle(d / 2.0, a, BoolOp::Union)]),
    ];
    let dom = b.add(
        "mag_domain_2d",
        "WireDomain",
        300.0,
        180.0,
        &[
            ("formulation", ch("Time-harmonic (MQS)")),
            ("depth", n(1.0)),
            ("elem", ch("Tri6")),
            ("size", n(0.004)),
            ("air_bc", ch("Kelvin far-field")),
            ("freq", n(100.0)),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());
    let w = b.add(
        "mag_winding",
        "Wire",
        120.0,
        180.0,
        &[
            ("region", txt("go")),
            ("return_region", txt("ret")),
            ("type", ch("Solid conductor")),
            ("turns", i(1)),
            ("polarity", i(1)),
            ("sigma", n(5.8e7)),
            ("ac_mag", n(100.0)),
            ("ac_phase", n(0.0)),
        ],
    );
    b.con(w, "domain", dom, "domain");
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.f_min = 20.0;
    s.f_max = 320.0;
    s.n_freq = 5;
    s.freq_log = true;
    s.gravity = [0.0; 3];
    b.p
}
