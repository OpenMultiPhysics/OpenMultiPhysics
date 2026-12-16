//! Damping of a bushing in a transient run: a 1 kg body on a translational bushing (k, c) released
//! with an initial velocity oscillates at ω = √(k/m) and decays with ζ = c/(2·√(k·m)), measured
//! from the exponential envelope of the peaks; default integrator (Euler implicit, linearized: its
//! numerical damping ω·h/2 is added to the reference) and HHT.

use crate::common::*;

#[test]
fn bushing_damping_decay() {
    let (m, k, c) = (1.0f64, 1e4f64, 20.0f64);
    let omega = (k / m).sqrt();
    let zeta = c / (2.0 * (k * m).sqrt());
    let dt = 1e-5;
    let mut fails = vec![];
    for integ in [Integrator::EulerImplicitLinearized, Integrator::Hht] {
        let mut bld = B::new("mount", "");
        let gnd = bld.add("ground", "Ground", 80.0, 300.0, &[]);
        let bx = bld.add(
            "body",
            "Box",
            300.0,
            100.0,
            &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(m)), ("vel", v3(0.0, 0.0, 0.1))],
        );
        bld.set_geom(bx, box_asset("Box", [0.0; 3], [0.1, 0.1, 0.1], [0.0; 3]));
        let bu = bld.add(
            "bushing",
            "Mount",
            200.0,
            200.0,
            &[("type", ch("Spherical (translations only)")), ("kt", v3(k, k, k)), ("ct", v3(c, c, c))],
        );
        bld.con(bu, "A", bx, "frame");
        bld.con(bu, "B", gnd, "frame");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 0.5;
        p.study.dt = dt;
        p.study.out_dt = 1e-4;
        p.study.integrator = integ;
        let r = run(&p, 0);
        let z = channel(&r, "Box", "position z");
        let z0 = z[0];
        let pk: Vec<(f64, f64)> = r
            .time
            .iter()
            .zip(&z)
            .collect::<Vec<_>>()
            .windows(3)
            .filter_map(|w| {
                let (a, b2, c2) = ((w[0].1 - z0).abs(), (w[1].1 - z0).abs(), (w[2].1 - z0).abs());
                (b2 > a && b2 >= c2).then(|| (*w[1].0, b2.ln()))
            })
            .collect();
        assert!(pk.len() >= 8, "too few peaks");
        let nn = pk.len() as f64;
        let (mx, my) = (pk.iter().map(|p| p.0).sum::<f64>() / nn, pk.iter().map(|p| p.1).sum::<f64>() / nn);
        let slope = pk.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>()
            / pk.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
        let got = -slope / omega;
        let exact = zeta + if integ == Integrator::EulerImplicitLinearized { omega * dt / 2.0 } else { 0.0 };
        if rel(got, exact) >= 0.03 {
            fails.push(format!("{}: ζ = {got:.5} vs {exact:.5}", integ.name()));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
