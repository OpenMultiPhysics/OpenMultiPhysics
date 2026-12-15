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

/// Finite-element winding on a voltage source: the coaxial cable as an N-turn winding with a series resistance.
/// Parameters: inner conductor 10..20 mm, outer conductor 50..60 mm (radii), 1 m deep, N = 100 turns, r_dc = 1 Ohm,
/// 10 V step. Analytic check: L = N^2 L1 with the per-turn inductance of the uniform-current coaxial cable
/// L1 = mu0 h / (2 pi) ln(r2i / r1o) + internal terms of both conductors = 0.22861 uH, so L = 2.2861 mH and
/// tau = L / R = 2.286 ms: i(t) = (V / R) (1 - exp(-t / tau)).
pub fn build() -> Project {
    let mut b = B::new(
        "Finite-element winding on a voltage source - RL step (0D circuit + 2D magnetics)",
        "A 100-turn stranded winding whose go and return conductors are the inner (10..20 mm) and outer (50..60 mm) conductors of a 1 m long coaxial line (2D planar Transient (MQS) domain, Tri6 elements of 8 mm) is wired through its 'p' and 'n' interfaces to a 10 V step source and a series resistance r_dc = 1 Ω. The circuit imposes the terminal voltage, the solver returns the flux linkage. Analytic check: the inductance of uniform currents in the two conductors, L = N² [μ₀ h / (2π) ln(r₂ᵢ / r₁ₒ) + internal terms] = 2.2861 mH, so τ = L / R = 2.286 ms and i(t) = (V / R)(1 − e^(−t/τ)) (9.27 A after 6 ms; implicit Euler with 60 steps of 0.1 ms lies up to 0.8 % of V / R (2.2 % early in the rise) below this curve), the flux linkage is Ψ = L i and the stored magnetic energy is ½ Ψ i. Energy check: the energy delivered by the source equals the copper loss plus the stored energy up to the first-order implicit-Euler error.",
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

    let sup = b.add(
        "el_vsource",
        "Supply",
        60.0,
        100.0,
        &[("wave", ch("Function")), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1e-6, y1: 10.0 }))],
    );
    let gnd = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let coax = b.add(
        "mag_winding",
        "Coax",
        280.0,
        100.0,
        &[
            ("region", txt("inner")),
            ("return_region", txt("outer")),
            ("type", ch("Stranded")),
            ("turns", i(100)),
            ("polarity", i(1)),
            ("r_dc", n(1.0)),
            ("i_src", f(FnSpec::Const { v: 0.0 })),
        ],
    );
    let dom = b.add(
        "mag_domain_2d",
        "Cable",
        500.0,
        100.0,
        &[
            ("formulation", ch("Transient (MQS)")),
            ("depth", n(1.0)),
            ("elem", ch("Tri6")),
            ("size", n(0.008)),
            ("air_bc", ch("Dirichlet A=0")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());

    b.con(sup, "p", coax, "p");
    b.con(coax, "n", gnd, "p");
    b.con(sup, "n", gnd, "p");
    b.con(coax, "domain", dom, "domain");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.006;
    s.dt = 1.0e-4;
    s.out_dt = 1.0e-4;
    s.gravity = [0.0; 3];
    b.p
}
