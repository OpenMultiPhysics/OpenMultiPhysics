//! Mode-II delamination of an end-notched flexure (ENF) specimen with a short crack, traced through its
//! snap-back by the dissipation-based arc-length method, against LEFM beam theory.
//!
//! Three-point bending, span 2L = 100 mm, arms h = 1.5 mm, width b = 20 mm, initial crack a0 = 25 mm
//! (a0/L = 0.5), carbon/epoxy E11 = 135.3 GPa, E22 = 9 GPa, G12 = 5.2 GPa (as in the DCB test),
//! G_IIc = 1000 J/m², τmax = 60 MPa, K = 10¹⁴ Pa/m. Plane stress Q8 arms (2 × 100 elements each),
//! Simpson-integrated interface elements over the whole length; those in the pre-crack start fully
//! damaged and act as frictionless penalty contact. The load P acts at mid-span on the top face.
//!
//! LEFM (simple beam theory, Russell & Street 1985; Carlsson, Gillespie & Pipes 1986, J. Compos. Mater.
//! 20, 594–604): C(a) = (2L³ + 3a³)/(8 E11 b h³), G_II = 9 a² P² / (16 E11 b² h³). On the propagation
//! branch P(a) = (4b / 3a) √(E11 h³ G_IIc) and δ = P C(a), which decreases with a for a < 0.7 L: crack
//! growth from a0/L = 0.5 is unstable under displacement control (snap-back, δ falls 9 % between
//! a = 25 and 35 mm). Checks:
//! * a snap-back: after the peak load δ decreases by more than 1.5 % before it rises again;
//! * the propagation branch (crack grown ≥ 3 mm, LEFM crack length ≤ 0.8 L so that the crack front stays
//!   clear of the load point, where beam theory does not hold) lies within 4 % of δ_LEFM(P) (the 2D
//!   model includes the shear deformation that beam theory omits: initial compliance +4.9 %);
//! * energy balance: the dissipation Σ ½(λ0Δδ − Δλδ0) exceeds G_IIc b Δa (cracked length) by less
//!   than G_IIc b · 5 mm (energy held in the mode-II process zone, about 2 mm long);
//! * every dissipation-controlled step dissipates energy (path parameter monotonic).
//! (Prototype: 268 steps; peak 627 N; δ 2.819 → 2.724 mm (3.4 %); branch error 2.47 %;
//! D − G_IIc b Δa = 0.031 J ≈ G_IIc b · 1.5 mm.)

use omp::pde::solid::czm::{ArcLengthOptions, BilinearLaw, CohesiveInterface, run_arc_length};
use omp::pde::solid::mat::{PlaneKind, orthotropic3d, plane_from_3d};
use omp::pde::solid::mesh2d::{ElemKind, Mesh2d, uniform};
use omp::pde::solid::solid2d::Solid2d;

#[test]
fn solid_czm_enf_arc_length_lefm() {
    let (l, h, b, a0) = (0.05f64, 1.5e-3f64, 0.02f64, 0.025f64);
    let (e11, e22, g12) = (135.3e9f64, 9.0e9f64, 5.2e9f64);
    let g2 = 1000.0f64;
    let c3 = orthotropic3d([e11, e22, e22], 0.24, 0.24, 0.46, [e22 / (2.0 * 1.46), g12, g12]).unwrap();
    let d = plane_from_3d(&c3, PlaneKind::Stress).unwrap();
    let nx = 100usize;
    let lower = Mesh2d::tensor(&uniform(0.0, 2.0 * l, nx), &uniform(0.0, h, 2), ElemKind::Q8);
    let upper = Mesh2d::tensor(&uniform(0.0, 2.0 * l, nx), &uniform(h, 2.0 * h, 2), ElemKind::Q8);
    let nlow = lower.nodes.len();
    let mut mesh = lower;
    mesh.append(&upper);
    let nall = mesh.nodes.len();
    let find = |range: std::ops::Range<usize>, x: f64, y: f64| -> usize {
        range
            .clone()
            .find(|&i| (mesh.nodes[i][0] - x).abs() < 1e-12 && (mesh.nodes[i][1] - y).abs() < 1e-12)
            .expect("node")
    };
    let xs = uniform(0.0, 2.0 * l, nx);
    let mut pairs = Vec::new();
    let mut d_init = Vec::new();
    for i in 0..nx {
        let (x0, x1) = (xs[i], xs[i + 1]);
        let xm = 0.5 * (x0 + x1);
        pairs.push((
            vec![find(0..nlow, x0, h), find(0..nlow, x1, h), find(0..nlow, xm, h)],
            vec![find(nlow..nall, x0, h), find(nlow..nall, x1, h), find(nlow..nall, xm, h)],
        ));
        let pre = if xm < a0 { 1.0 } else { 0.0 };
        d_init.extend([pre, pre, pre]);
    }
    let law = BilinearLaw { k: 1.0e14, sigma_max: 60.0e6, tau_max: 60.0e6, g_ic: 280.0, g_iic: g2, eta_bk: 2.0 };
    let mut iface = CohesiveInterface::new(pairs, law, b);
    iface.d_init = d_init;
    let (n0, n1) = (find(0..nlow, 0.0, 0.0), find(0..nlow, 2.0 * l, 0.0));
    let fixed = vec![2 * n0, 2 * n0 + 1, 2 * n1 + 1];
    let n_load = find(nlow..nall, l, 2.0 * h);
    let solid = Solid2d::new(mesh, vec![d], b);
    let opt = ArcLengthOptions {
        dlambda0: 20.0,
        dtau0: 2.0e-4,
        dtau_max: 2.0e-3,
        stop_crack: 0.95 * l,
        max_steps: 400,
        ..Default::default()
    };
    let res = run_arc_length(&solid, &iface, &fixed, &[(2 * n_load + 1, -1.0)], opt).unwrap();
    let steps = &res.steps;

    let c = |a: f64| (2.0 * l.powi(3) + 3.0 * a.powi(3)) / (8.0 * e11 * b * h.powi(3));
    let a_of_p = |p: f64| 4.0 * b / (3.0 * p) * (e11 * h.powi(3) * g2).sqrt();
    let (ipk, pk) = steps
        .iter()
        .enumerate()
        .fold((0usize, 0.0f64), |acc, (i, s)| if s.lambda > acc.1 { (i, s.lambda) } else { acc });
    let d_pk = steps[ipk].delta;
    let d_min_after = steps[ipk..].iter().map(|s| s.delta).fold(f64::MAX, f64::min);
    let mut branch = 0.0f64;
    for s in steps.iter().filter(|s| s.cracked >= a0 + 3.0e-3 && a_of_p(s.lambda) <= 0.8 * l) {
        let a = a_of_p(s.lambda);
        branch = branch.max((s.delta / (s.lambda * c(a)) - 1.0).abs());
    }
    let last = steps.last().unwrap();
    let g_da = g2 * b * (last.cracked - a0);
    let c0 = steps[0].delta / steps[0].lambda;
    println!(
        "{} steps ({}); C0 FE {c0:.4e} vs beam {:.4e} ({:+.1} %); peak {pk:.1} N at δ {:.4} mm, δ min after the peak {:.4} mm ({:.2} % snap-back); branch max err {:.2} %; D {:.4} J vs G b Δa {g_da:.4} J (cracked {:.2} mm)",
        steps.len(),
        res.stop_reason,
        c(a0),
        100.0 * (c0 / c(a0) - 1.0),
        d_pk * 1e3,
        d_min_after * 1e3,
        100.0 * (1.0 - d_min_after / d_pk),
        100.0 * branch,
        last.dissipated,
        last.cracked * 1e3
    );
    assert!(d_min_after < 0.985 * d_pk, "snap-back after the peak");
    assert!(branch < 0.04, "LEFM propagation branch");
    assert!(last.cracked > a0 + 10.0e-3, "crack must grow");
    assert!(last.dissipated >= g_da && last.dissipated <= g_da + g2 * b * 5.0e-3, "energy balance");
    let mut prev = 0.0f64;
    for s in steps.iter().filter(|s| s.dissipation_control) {
        assert!(s.dissipated > prev, "dissipation must increase");
        prev = s.dissipated;
    }
}


// Merged from pde/solid_component_enf_arc_length_snapback.rs
mod merged_solid_component_enf_arc_length_snapback {
    // End-to-end run of the `solid_enf_arc_length_snapback` example (component `solid_cohesive_2d`,
    // Static, path control "Arc length (dissipation)"): an end-notched flexure specimen (span 2L =
    // 100 mm, a0 = 25 mm, h = 1.5 mm per arm, G_IIc = 1000 J/m²) whose unstable mode-II growth
    // (a0 / (L/2) = 0.5 < 0.7) snaps back, which displacement control cannot follow.
    //
    // Expected (beam theory: C = (2 L³ + 3 a³) / (8 E11 b h³), G_II = 9 a² P² / (16 E11 b² h³);
    // prototype of the same run): the path turns back (δ falls 3.4 % after the peak); on the
    // propagation branch δ(P) stays within 2.5 % of δ_LEFM(P) while a ≤ 0.8 L; the dissipated energy
    // 0.440 J exceeds G_c b Δa = 0.403 J by the energy still held in the process zone (9 %); the peak
    // is 13 % below beam theory (shear compliance and the process zone ahead of the tip).
    // Asserted: snap-back depth > 1 %, branch < 4 %, 1 ≤ D / (G_c b Δa) < 1.15.

    use crate::common::run_case;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn solid_component_enf_arc_length_snapback() {
        let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_enf_arc_length_snapback").expect("example");
        let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
        assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
        let m = |name: &str| -> f64 {
            r.metrics.iter().find(|x| x.0 == "ENF specimen" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
        };
        let snap = m("snap-back depth (δ_peak − min δ after the peak) / δ_peak");
        let branch = m("propagation branch: max |δ / δ_LEFM(P) − 1|");
        let ratio = m("dissipated energy") / m("G_c b Δa");
        println!("snap-back {snap:.4}, branch {branch:.4}, D / (G b Δa) {ratio:.4}, peak {:.1} N", m("peak load"));
        assert!(snap > 0.01, "no snap-back followed");
        assert!(branch < 0.04);
        assert!((1.0..1.15).contains(&ratio));
        let ld = r.curves.iter().find(|c| c.name == "load-displacement (arc length)").expect("curve");
        assert!(ld.x.windows(2).any(|w| w[1] < w[0]), "δ never decreases");
    }
}
