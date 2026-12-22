//! Parametric field ROM (POD + Gaussian-process coefficients) on an analytic two-parameter field
//! f(x; μ₁, μ₂) = μ₁ sin(πx) + μ₂² cos(2πx) + μ₁ μ₂ x² (rank 3 in x, smooth coefficients): predictions at
//! unseen parameters agree to 3 % of the field norm with Gaussian-process coefficients (the likelihood-fitted
//! Matérn kernel has no quadratic trend, so it does not reproduce the quadratic coefficient laws exactly; its
//! standard deviation is of the size of the error) and to 0.1 % with polynomial-chaos coefficients, the standard
//! deviation is returned and small at a training point; a vector ROM with PCE coefficients reproduces polynomial outputs; a 10⁵-node,
//! 20-mode ROM predicts in a few milliseconds (design budget 2 ms on an idle machine).

use crate::common::measure;
use omp::opt::schema::SurrogateKind;
use omp::rom::{FieldLocation, FieldMesh, FieldMeta, FieldRom, FieldRomOptions, train_vector_rom};
use std::f64::consts::PI;
use std::time::Instant;

fn field(x: &[f64], mu: &[f64]) -> Vec<f64> {
    x.iter()
        .map(|&xi| mu[0] * (PI * xi).sin() + mu[1] * mu[1] * (2.0 * PI * xi).cos() + mu[0] * mu[1] * xi * xi)
        .collect()
}

fn rel(a: &[f64], b: &[f64]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(p, q)| (p - q) * (p - q)).sum();
    let den: f64 = b.iter().map(|q| q * q).sum();
    (num / den).sqrt()
}

#[test]
fn gp_field_rom_predicts_unseen_parameters() {
    let n = 2000;
    let x: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    let mut params = vec![];
    let mut fields = vec![];
    for i in 0..6 {
        for j in 0..5 {
            let mu = vec![1.0 + 2.0 * i as f64 / 5.0, 0.5 + 1.0 * j as f64 / 4.0];
            fields.push(field(&x, &mu));
            params.push(mu);
        }
    }
    let mesh = FieldMesh { nodes: x.iter().map(|&xi| [xi, 0.0, 0.0]).collect(), tris: vec![] };
    let meta = FieldMeta {
        name: "u".into(),
        unit: "K".into(),
        location: FieldLocation::Nodes,
        mesh: Some(mesh),
        labels: vec![],
    };
    let rom = FieldRom::train(
        &params,
        &fields,
        vec!["mu1".into(), "mu2".into()],
        Some(vec![(1.0, 3.0), (0.5, 1.5)]),
        meta,
        &FieldRomOptions::default(),
    )
    .unwrap();
    assert_eq!(rom.param_names(), &["mu1".to_string(), "mu2".to_string()]);
    assert_eq!(rom.bounds(), &[(1.0, 3.0), (0.5, 1.5)]);
    assert_eq!(rom.mesh().map(|m| m.nodes.len()), Some(n));
    assert!(rom.rank() <= 3, "the field family has rank 3 after centering, got {}", rom.rank());
    for mu in [[1.3, 0.62], [2.55, 1.21], [1.9, 0.97], [2.9, 0.55]] {
        let (f, s) = rom.predict(&mu);
        let e = rel(&f, &field(&x, &mu));
        let s = s.expect("GP coefficients give a standard deviation");
        assert_eq!(s.len(), n);
        println!("mu = {mu:?}: relative L2 error {e:.2e}, max std {:.2e}", s.iter().cloned().fold(0.0, f64::max));
        measure(&format!("gp_field_rel_l2_mu_{:.2}_{:.2}", mu[0], mu[1]), e, 0.0);
        // observed 2.7e-4 to 1.6e-2 (largest at mu = (1.3, 0.62), where the neighbouring training points are
        // farthest apart relative to the length scale of the fit), so 3e-2
        assert!(e < 3e-2, "relative L2 error {e} at mu = {mu:?}");
    }
    // at a training point the predictive std is a small fraction of the field
    let (f, s) = rom.predict(&params[7]);
    let fmax = f.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let smax = s.unwrap().iter().cloned().fold(0.0, f64::max);
    measure("gp_field_std_over_field_at_training_point", smax / fmax, 0.0);
    // observed 8.9e-6 (the noise level of the fit): 2e-5
    assert!(smax < 2e-5 * fmax, "std {smax} at a training point vs field {fmax}");
    // file round trip (regressors refitted deterministically)
    let back = FieldRom::from_file(rom.to_file()).unwrap();
    let (f2, _) = back.predict(&[2.0, 1.0]);
    let (f1, _) = rom.predict(&[2.0, 1.0]);
    assert!(rel(&f2, &f1) < 1e-10);
}

#[test]
fn pce_field_rom_reproduces_quadratic_coefficient_laws() {
    // the POD coefficients of the same field family are quadratic in (μ₁, μ₂), inside the span of a degree-3 PCE
    let n = 400;
    let x: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    let mut params = vec![];
    let mut fields = vec![];
    for i in 0..6 {
        for j in 0..5 {
            let mu = vec![1.0 + 2.0 * i as f64 / 5.0, 0.5 + 1.0 * j as f64 / 4.0];
            fields.push(field(&x, &mu));
            params.push(mu);
        }
    }
    let opts = FieldRomOptions { kind: SurrogateKind::Pce, ..Default::default() };
    let rom = FieldRom::train(
        &params,
        &fields,
        vec!["mu1".into(), "mu2".into()],
        Some(vec![(1.0, 3.0), (0.5, 1.5)]),
        FieldMeta::default(),
        &opts,
    )
    .unwrap();
    for mu in [[1.3, 0.62], [2.55, 1.21], [1.9, 0.97], [2.9, 0.55]] {
        let (f, _) = rom.predict(&mu);
        let e = rel(&f, &field(&x, &mu));
        println!("PCE field ROM, mu = {mu:?}: relative L2 error {e:.2e}");
        measure(&format!("pce_field_rel_l2_mu_{:.2}_{:.2}", mu[0], mu[1]), e, 0.0);
        // the coefficients are inside the polynomial space, so only round-off remains: observed 2.5e-16 to 1.5e-15
        assert!(e < 1e-12, "relative L2 error {e} at mu = {mu:?}");
    }
}

#[test]
fn pce_vector_rom_reproduces_polynomial_outputs() {
    let mut inputs = vec![];
    let mut outputs = vec![];
    for i in 0..7 {
        for j in 0..7 {
            let (a, b) = (i as f64 / 6.0 * 2.0 - 1.0, j as f64 / 6.0 * 4.0);
            inputs.push(vec![a, b]);
            outputs.push(vec![1.0 + 2.0 * a - b + 0.5 * a * b, a * a - 0.1 * b * b]);
        }
    }
    let rom = train_vector_rom(
        vec!["a".into(), "b".into()],
        vec![(-1.0, 1.0), (0.0, 4.0)],
        vec!["y1".into(), "y2".into()],
        &inputs,
        &outputs,
        "pce",
    )
    .unwrap();
    let (y, _) = rom.predict(&[0.3, 2.7]);
    let (a, b) = (0.3, 2.7);
    let want = [1.0 + 2.0 * a - b + 0.5 * a * b, a * a - 0.1 * b * b];
    println!("PCE vector ROM: {y:?} vs {want:?}");
    measure("pce_vector_y1_error", (y[0] - want[0]).abs(), 0.0);
    measure("pce_vector_y2_error", (y[1] - want[1]).abs(), 0.0);
    // the outputs are inside the polynomial space: round-off only, observed 1.1e-16
    assert!((y[0] - want[0]).abs() < 1e-12 && (y[1] - want[1]).abs() < 1e-12);
}

#[test]
fn large_field_prediction_is_fast() {
    let n = 100_000;
    let x: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    // Σ_k cos(k π μ₁ / 2) (1 + μ₂) / k · sin(k π x): on μ₁ ∈ [0, 2] the cosines are a full-period Fourier family, so
    // the 20 modes stay well separated (cos(k μ₁) over the same range is nearly dependent beyond k ≈ 13)
    let f = |mu: &[f64]| -> Vec<f64> {
        x.iter()
            .map(|&xi| {
                (1..=20)
                    .map(|k| {
                        (0.5 * PI * (k as f64) * mu[0]).cos() * (1.0 + mu[1]) / k as f64 * (k as f64 * PI * xi).sin()
                    })
                    .sum()
            })
            .collect()
    };
    let mut params = vec![];
    let mut fields = vec![];
    for s in 0..40 {
        let mu = vec![(s as f64 * 0.618_034).fract() * 2.0, (s as f64 * 0.414_214).fract()];
        fields.push(f(&mu));
        params.push(mu);
    }
    let mut opts = FieldRomOptions::default();
    opts.pod.max_rank = 20;
    let rom = FieldRom::train(
        &params,
        &fields,
        vec!["p".into(), "q".into()],
        Some(vec![(0.0, 2.0), (0.0, 1.0)]),
        FieldMeta::default(),
        &opts,
    )
    .unwrap();
    assert_eq!(rom.rank(), 20);
    // The 20 sine modes span the whole snapshot family, so the rank-20 basis loses nothing and the only error left at
    // a training parameter is the regression of the modal coefficients. The coefficient of mode k oscillates k / 2
    // periods over the mu_1 range (10 periods for k = 20) and is sampled at 40 scattered points in two parameters, so the
    // high modes are under-resolved and the Gaussian process fits a noise level above its floor instead of
    // interpolating: observed 2.06 %. The bound is twice that. It still separates a working reconstruction from a
    // wrong basis or a mis-mapped prediction (errors of order 1 of the norm); the physics of the surrogate is checked
    // by the other tests of this file, this test only guards the speed of a 100 000-node prediction.
    let (f_train, _) = rom.predict(&params[7]);
    let e_train = rel(&f_train, &fields[7]);
    measure("large_field_rel_l2_at_training_point", e_train, 0.0);
    assert!(e_train < 4e-2, "relative L2 error {e_train} at a training parameter {:?}", params[7]);
    let mut field = vec![0.0; n];
    let mut std = vec![0.0; n];
    rom.predict_into(&[1.0, 0.5], &mut field, Some(std.as_mut_slice())); // warm-up
    let reps = 50;
    let t0 = Instant::now();
    for k in 0..reps {
        rom.predict_into(&[0.5 + 0.01 * k as f64, 0.5], &mut field, Some(std.as_mut_slice()));
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
    println!("prediction of a {n}-node, 20-mode field with std: {ms:.3} ms");
    // Timing is not a physics criterion: the enforced budget is 20 ms per prediction (10x the 2 ms design target,
    // for a loaded machine); the accuracy of the prediction is checked above.
    measure("large_field_predict_ms", ms, 2.0);
    assert!(ms < 20.0);
}
