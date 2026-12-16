//! Elastic gear pair (ChShaftsElasticGear): teeth of stiffness k act at the pitch points of radii r_A, r_B; the tooth
//! deflection is δ = r_A·θ_A + r_B·θ_B (the wheel turns against the pinion) and the contact force F = k·δ (c = 0)
//! loads the two shafts with the torques −F·r_A and −F·r_B. Two free inertias therefore oscillate in the mesh mode
//! ω_m² = k·(r_A²/J_A + r_B²/J_B). Started with the pinion at ω₀ and the wheel at rest (δ̇₀ = r_A·ω₀) the contact
//! force is F = (k·r_A·ω₀/ω_m)·sin(ω_m·t), and the energy ½·J_A·ω_A² + ½·J_B·ω_B² + F²/(2k) = ½·J_A·ω₀² is
//! conserved; the shaft torques stay in the ratio of the pitch radii, (J_A·Δω_A)/r_A = (J_B·ω_B)/r_B (= −∫F dt).
//! Source: two-degree-of-freedom torsional system with a linear mesh stiffness (Inman, Engineering Vibration).
//!
//! r_A = 0.05 m, r_B = 0.1 m, J_A = 0.01, J_B = 0.05 kg·m², k = 1e5 N/m, ω₀ = 20 rad/s: ω_m = √(1e5·(0.25 + 0.2)) =
//! 212.13 rad/s (period 29.62 ms), F_max = 471.4 N, energy 2 J. HHT with dt = 0.2 ms (ω_m·dt = 0.042) and output every
//! 0.2 ms: half periods within 0.2 %, peak force within 0.2 % (sampling), energy and torque pair within 0.2 %.

use crate::common::*;

#[test]
fn elastic_gear_mesh_frequency() {
    let (ra, rb, ja, jb, k, w0) = (0.05f64, 0.1f64, 0.01f64, 0.05f64, 1e5f64, 20.0f64);
    let mut bld = B::new("elastic gear mesh", "");
    let sa = bld.add("shaft", "Pinion", 0.0, 0.0, &[("inertia", n(ja)), ("speed0", n(w0))]);
    let sb = bld.add("shaft", "Wheel", 200.0, 0.0, &[("inertia", n(jb))]);
    let mesh = bld.add("elastic_gear", "Mesh", 100.0, 0.0, &[("ra", n(ra)), ("rb", n(rb)), ("k", n(k)), ("c", n(0.0))]);
    bld.add("energy_probe", "Energy", 0.0, 100.0, &[]);
    bld.con(mesh, "A", sa, "shaft");
    bld.con(mesh, "B", sb, "shaft");
    let mut p = bld.p;
    p.study.integrator = Integrator::Hht;
    p.study.t_end = 0.3;
    p.study.dt = 2e-4;
    p.study.out_dt = 2e-4;
    let r = run(&p, 0);

    let wm = (k * (ra * ra / ja + rb * rb / jb)).sqrt();
    let fm = channel(&r, "Mesh", "contact force");
    let (wa, wb) = (channel(&r, "Pinion", "speed"), channel(&r, "Wheel", "speed"));

    // mesh frequency: spacing of the force zero crossings
    let cross: Vec<f64> = (0..fm.len() - 1)
        .filter(|&i| fm[i] * fm[i + 1] < 0.0)
        .map(|i| r.time[i] + (r.time[i + 1] - r.time[i]) * fm[i].abs() / (fm[i].abs() + fm[i + 1].abs()))
        .collect();
    assert!(cross.len() >= 10, "too few oscillations: {} crossings", cross.len());
    let half = std::f64::consts::PI / wm;
    for w in cross.windows(2) {
        assert!(rel(w[1] - w[0], half) < 2e-3, "half period {} s vs π/ω_m = {half} s", w[1] - w[0]);
    }
    let fmax = fm.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let f_exact = k * ra * w0 / wm;
    assert!(rel(fmax, f_exact) < 2e-3, "peak contact force {fmax} N vs k·r_A·ω₀/ω_m = {f_exact} N");

    // energy conservation and the torque pair
    let e0 = 0.5 * ja * w0 * w0;
    let mut impulse = 0.0;
    for i in 0..fm.len() {
        if i > 0 {
            impulse += 0.5 * (fm[i] + fm[i - 1]) * (r.time[i] - r.time[i - 1]);
        }
        let e = 0.5 * ja * wa[i] * wa[i] + 0.5 * jb * wb[i] * wb[i] + 0.5 * fm[i] * fm[i] / k;
        assert!((e - e0).abs() < 2e-3 * e0, "t = {}: energy {e} J vs {e0} J", r.time[i]);
        let (qa, qb) = (ja * (wa[i] - w0) / ra, jb * wb[i] / rb);
        assert!((qa - qb).abs() < 2e-3 * ja * w0 / ra, "t = {}: J_A·Δω_A/r_A = {qa} vs J_B·ω_B/r_B = {qb}", r.time[i]);
        // both equal ∓∫F dt
        assert!(
            (qa.abs() - impulse.abs()).abs() < 5e-3 * ja * w0 / ra,
            "t = {}: |J_A·Δω_A/r_A| = {} vs |∫F dt| = {}",
            r.time[i],
            qa.abs(),
            impulse.abs()
        );
    }
}
