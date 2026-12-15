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

fn disc(r: f64, op: BoolOp) -> Feature {
    Feature { op, shape: Shape::Circle { center: [0.0, 0.0], r } }
}

/// Copper loss of a finite-element winding heating a thermal mass whose resistance rises with temperature.
/// Parameters: I = 4 A in N = 100 turns of the coaxial winding, r_dc = 0.5 Ohm at 25 C (alpha = 0.00393 1/K),
/// C = 2 J/K, G = 0.25 W/K to a 25 C ambient.
/// Analytic check: P(T) = I^2 r0 (1 + alpha dT) = G dT gives dT_ss = P0 / (G - alpha P0) with P0 = 8 W, i.e. 36.60 K,
/// and tau = C / (G - alpha P0) = 9.151 s: dT(t) = dT_ss (1 - exp(-t / tau)).
pub fn build() -> Project {
    let mut b = B::new(
        "Finite-element winding copper loss heating a thermal mass (2D magnetics + heat)",
        "A 100-turn stranded winding (coaxial inner and outer conductors in a 2D planar Magnetostatic domain, r_dc = 0.5 Ω at 25 °C, copper α = 0.00393 1/K) carries 4 A. Its copper loss goes through the winding's 'heat' interface into a 2 J/K thermal mass that leaks 0.25 W/K to a 25 °C ambient, and the warmer winding has a larger resistance. The domain's own 'heat' interface is wired to a second thermal mass; a magnetostatic field without eddy or core loss delivers no heat there. Analytic check: the loss P = I² r₀ (1 + α ΔT) = 8 W (1 + α ΔT) balances G ΔT at ΔT_ss = P₀ / (G − α P₀) = 36.60 K, approached with τ = C / (G − α P₀) = 9.151 s (60 s = 6.6 τ in 600 steps of 0.1 s; implicit Euler stretches τ by dt / 2 to about 9.2 s). Energy check: the heat that left the winding equals the heat stored plus the heat leaked.",
    );

    let (r1i, r1o, r2i, r2o, rb) = (0.010, 0.020, 0.050, 0.060, 0.09);
    let regions = vec![
        reg(
            0,
            "air",
            "Air",
            None,
            vec![disc(rb, BoolOp::Union), disc(r1o, BoolOp::Subtract), disc(r1i, BoolOp::Union), disc(r2o, BoolOp::Subtract), disc(r2i, BoolOp::Union)],
        ),
        reg(1, "inner", "Copper", Some(0.0), vec![disc(r1o, BoolOp::Union), disc(r1i, BoolOp::Subtract)]),
        reg(2, "outer", "Copper", Some(0.0), vec![disc(r2o, BoolOp::Union), disc(r2i, BoolOp::Subtract)]),
    ];

    let dom = b.add(
        "mag_domain_2d",
        "Cable",
        300.0,
        180.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("depth", n(1.0)),
            ("elem", ch("Tri6")),
            ("size", n(0.012)),
            ("air_bc", ch("Dirichlet A=0")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());
    let coax = b.add(
        "mag_winding",
        "Coax",
        100.0,
        180.0,
        &[
            ("region", txt("inner")),
            ("return_region", txt("outer")),
            ("type", ch("Stranded")),
            ("turns", i(100)),
            ("polarity", i(1)),
            ("r_dc", n(0.5)),
            ("alpha_r", n(0.00393)),
            ("T_ref", n(25.0)),
            ("i_src", f(FnSpec::Const { v: 4.0 })),
        ],
    );
    let body = b.add("th_mass", "Body", 500.0, 100.0, &[("c", n(2.0)), ("T0", n(298.15))]);
    let dom_body = b.add("th_mass", "DomainBody", 500.0, 300.0, &[("c", n(2.0)), ("T0", n(298.15))]);
    let leak = b.add("th_conduction", "Leak", 700.0, 100.0, &[("mode", ch("Thermal conductance")), ("g", n(0.25))]);
    let amb = b.add("th_temperature", "Ambient", 880.0, 100.0, &[("T", f(FnSpec::Const { v: 298.15 }))]);

    b.con(coax, "domain", dom, "domain");
    b.con(coax, "heat", body, "node");
    b.con(dom, "heat", dom_body, "node");
    b.con(body, "node", leak, "a");
    b.con(leak, "b", amb, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 60.0;
    s.dt = 0.1;
    s.out_dt = 0.1;
    s.gravity = [0.0; 3];
    s.circuit.t_amb = 25.0;
    b.p
}
