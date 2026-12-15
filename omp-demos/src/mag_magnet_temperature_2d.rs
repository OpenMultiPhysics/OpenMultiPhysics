#![allow(unused_imports)]
use super::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::link::MagInlineRegion;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

fn reg(id: u32, name: &str, material: &str, features: Vec<Feature>) -> MagInlineRegion {
    MagInlineRegion {
        id: Some(id),
        name: name.into(),
        material: material.into(),
        features,
        sigma: Some(0.0),
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: None,
    }
}

fn rect(cx: f64, cy: f64, w: f64, h: f64) -> Feature {
    Feature { op: BoolOp::Union, shape: Shape::Rect { center: [cx, cy], size: [w, h], angle: 0.0 } }
}

/// Permanent magnet in a 2D magnetostatic domain with a temperature step on its 'heat' interface.
/// Parameters: 20 x 10 mm magnet (B_r = 1.2 T at 25 C, alpha_Br = -0.0012 1/K, mu_rec = 1.05) magnetized along +y in air.
/// Analytic check: the field is linear in B_r (no iron, constant mu_rec), so every field value scales with
/// B_r(T) = B_r (1 + alpha_Br (T - 25 C)): the ratio hot / cold is 1 - 0.0012 * 75 = 0.91 at 100 C.
pub fn build() -> Project {
    let mut b = B::new(
        "Permanent magnet field at a temperature step (2D magnetostatics + heat)",
        "A 20 × 10 mm NdFeB-class magnet (B_r = 1.2 T at 25 °C, α_Br = −0.12 %/K, μ_rec = 1.05, magnetized along +y, depth 20 mm) in an air box (2D planar Magnetostatic domain, solved at every step). A temperature source on the magnet's 'heat' interface holds 25 °C and steps to 100 °C at 0.5 s. Analytic check: without iron and with constant μ_rec the field is linear in B_r, so the flux density at the magnet centre and the mean flux density of the magnet scale with B_r(T) = B_r [1 + α_Br (T − 25 °C)]: hot / cold = 1 − 0.0012 · 75 = 0.91. The coercivity H_cj falls faster (α_Hcj = −0.55 %/K), so the demagnetization margin of this open magnet drops from about 26 % at 25 °C to below 0 at 100 °C.",
    );

    let regions = vec![reg(0, "air", "Air", vec![rect(0.0, 0.0, 0.12, 0.12)]), reg(1, "pm", "N42 NdFeB", vec![rect(0.0, 0.0, 0.020, 0.010)])];
    let dom = b.add(
        "mag_domain_2d",
        "Domain",
        300.0,
        180.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("depth", n(0.02)),
            ("elem", ch("Tri3")),
            ("size", n(0.002)),
            ("air_bc", ch("Dirichlet A=0")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());
    let pm = b.add(
        "mag_magnet",
        "Magnet",
        100.0,
        180.0,
        &[
            ("region", txt("pm")),
            ("grade", ch("Custom")),
            ("Br", n(1.2)),
            ("mu_rec", n(1.05)),
            ("Hcj", n(9.5e5)),
            ("alpha_Br", n(-0.0012)),
            ("alpha_Hcj", n(-0.0055)),
            ("T_ref", n(25.0)),
            ("dir_mode", ch("Uniform")),
            ("dir", v3(0.0, 1.0, 0.0)),
        ],
    );
    let probe = b.add("mag_field_probe", "Centre", 500.0, 180.0, &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("By"))]);
    let temp = b.add(
        "th_temperature",
        "Temperature",
        100.0,
        40.0,
        &[("T", f(FnSpec::Step { t0: 0.5, y0: 298.15, t1: 0.51, y1: 373.15 }))],
    );

    b.con(pm, "domain", dom, "domain");
    b.con(probe, "domain", dom, "domain");
    b.con(pm, "heat", temp, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.0;
    s.dt = 0.1;
    s.out_dt = 0.1;
    s.gravity = [0.0; 3];
    b.p
}
