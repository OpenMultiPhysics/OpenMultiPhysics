#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::opt::random_field::{CovKernel, FieldDomain, FieldMarginal, KlSettings, RandomField, RandomFieldSpec, lognormal_from_mean_cov};
use omp_core::opt::schema::{CmpOp, Constraint, CorrelationSpec, Distribution, McOutputSpec, McSampler, McSettings, McSetup, UncertainVar};

const SEGMENTS: usize = 8;
const LENGTH: f64 = 1.0;
const E0: f64 = 2.0e11;
const COV: f64 = 0.15;
const CORR_LEN: f64 = 0.4;
const MODES: usize = 4;
const FORCE: f64 = 750.0;
const B_W: f64 = 0.04;
const H_W: f64 = 0.05;

/// Clamped Euler-Bernoulli cantilever with a spatially random Young's modulus (stochastic field), tip deflection statistics.
///
/// Field: `E(x) = E0 exp(s G(x) - s^2 / 2)`, `s^2 = ln(1 + v^2)`, `v = 0.15`, so `E` is lognormal with mean `E0 = 200 GPa` and CoV `v`.
/// `G` is a zero-mean, unit-variance Gaussian field with exponential correlation `exp(-|x - x'| / l)`, `l = 0.4 m`, represented by its
/// Karhunen-Loeve expansion on the 8 beam segments (mid-point Nystrom, 4 modes): `G_i = sum_k sqrt(lambda_k) phi_k(i) xi_k`, `xi_k ~ N(0, 1)`
/// are the case parameters `xi1 ... xi4`. Each segment's modulus is the expression of the amplitudes above (one cell = one segment).
///
/// Tip deflection by the unit-load method for piecewise-constant `E_i`: `delta = sum_i c_i / E_i`, `c_i = F/I * [(L - a_i)^3 - (L - b_i)^3] / 3`
/// (exact for the Hermite beam element under a tip load). Nominal (xi = 0, E_i = E0 exp(-s^2/2)): `delta = 3.0336 mm`
/// (uniform `E0`: 3.000 mm). Over the random field: `E[delta] ~ 3.06 mm`, `std ~ 0.37 mm` (CoV 12 %), first mode ~ 75 % of the variance.
pub fn build() -> Project {
    let s2 = (1.0 + COV * COV).ln();
    let s = s2.sqrt();
    let dom = FieldDomain::line(LENGTH, SEGMENTS).expect("field domain");
    let mut spec = RandomFieldSpec::new(CovKernel::Exponential, CORR_LEN, FieldMarginal::Translated(lognormal_from_mean_cov(E0, COV)));
    spec.kl = KlSettings { max_modes: MODES, variance_fraction: 1.0, max_cells: 4000 };
    let field = RandomField::build(&dom, &spec).expect("KL expansion");
    let coef = field.gaussian_coefficients();
    let modes = field.n_modes();

    let mut b = B::new(
        "Cantilever with random Young's modulus field",
        "Clamped 1D Euler-Bernoulli cantilever (L = 1 m, b = 40 mm, h = 50 mm, tip load 750 N) built from eight segments whose Young's modulus follows a spatial random field: lognormal, mean 200 GPa, CoV 15 %, exponential correlation with length 0.4 m. The field is a Karhunen-Loève expansion with four independent N(0,1) amplitudes [xi1]..[xi4] (case parameters, sampled by the Monte Carlo study); segment i has E_i = E0·exp(s·Σ_k √λ_k φ_k(x_i) ξ_k - s²/2), s² = ln(1 + 0.15²). Tip deflection per sample by the unit-load method, δ = Σ c_i/E_i with c_i = F/I·[(L-a_i)³ - (L-b_i)³]/3, is output next to the FE result: they agree for every sample (the cubic Hermite element is exact for this load), nominal δ = 3.034 mm (uniform 200 GPa: 3.000 mm). Run the Monte Carlo study: E[δ] ≈ 3.06 mm = δ0·(1 + CoV²) for the full field, std ≈ 0.37 mm (CoV 12 %), and the first KL mode carries ≈ 75 % of the variance. Add run_mop (CV R² importance) or a Sobol analysis on the amplitudes to rank the modes.",
    );

    // chain of segments, root on the left
    let (x0, dx, y) = (240.0_f32, 90.0_f32, 200.0_f32);
    let seg_len = LENGTH / SEGMENTS as f64;
    let inertia = B_W * H_W.powi(3) / 12.0;
    let mut ids: Vec<u32> = Vec::new();
    let mut closed_form = String::new();
    for i in 0..SEGMENTS {
        let sum: Vec<String> = (0..modes).map(|k| format!("({:.10e})*xi{}", s * coef[i][k], k + 1)).collect();
        let e_expr = format!("{:.6e}*exp({} - {:.10e})", E0, sum.join(" + "), 0.5 * s2);
        let id = b.add(
            "fe_line",
            &format!("Seg{}", i + 1),
            x0 + dx * i as f32,
            y,
            &[
                ("element", ch("Euler beam")),
                ("section", ch("Rectangular")),
                ("wy", n(B_W)),
                ("wz", n(H_W)),
                ("E", Value::Param(e_expr.clone())),
                ("nu", n(0.3)),
                ("rho", n(7800.0)),
                ("beta", n(0.0)),
                ("gravity", Value::Bool(false)),
            ],
        );
        let (a, e) = (seg_len * i as f64, seg_len * (i + 1) as f64);
        b.set_geom(id, line_asset(vec![[a, 0.0, 0.0], [e, 0.0, 0.0]], vec![], seg_len));
        if i > 0 {
            b.con(ids[i - 1], "end B", id, "end A");
        }
        ids.push(id);
        let ci = FORCE / inertia * ((LENGTH - a).powi(3) - (LENGTH - e).powi(3)) / 3.0;
        if i > 0 {
            closed_form.push_str(" + ");
        }
        closed_form.push_str(&format!("{:.10e}/({})", ci * 1000.0, e_expr));
    }
    b.fix(ids[0], "end A", x0 - 110.0, y);
    let load = b.add("force", "TipLoad", x0 + dx * (SEGMENTS - 1) as f32 + 120.0, y, &[("dir", v3(0.0, 0.0, -FORCE))]);
    b.con(load, "to", ids[SEGMENTS - 1], "end B");
    b.note(x0, y + 90.0, "Segment moduli E_i = E0 exp(s G_i - s^2/2), G_i = sum_k sqrt(lambda_k) phi_k(x_i) xi_k (4 KL modes, exponential correlation, l = 0.4 m)");

    b.p.cases.cases = vec![Case { name: "Mean field (xi = 0)".into(), active: true }];
    b.p.cases.params = (1..=modes)
        .map(|k| CaseParam { name: format!("xi{k}"), unit: "".into(), description: format!("KL amplitude of mode {k}"), values: vec![0.0] })
        .collect();

    let tip = format!("Seg{}.end B displacement |u|", SEGMENTS);
    b.p.mc = Some(McSetup {
        vars: (1..=modes)
            .map(|k| UncertainVar { param: format!("xi{k}"), unit: "".into(), dist: Distribution::Normal { mean: 0.0, std: 1.0 } })
            .collect(),
        correlations: CorrelationSpec::default(),
        outputs: vec![
            McOutputSpec { name: "Tip deflection (FE)".into(), expr: format!("1000 * final(\"{tip}\")"), unit: "mm".into(), lsl: None, usl: Some(4.0) },
            McOutputSpec { name: "Tip deflection (unit-load closed form)".into(), expr: closed_form, unit: "mm".into(), lsl: None, usl: None },
        ],
        constraints: vec![],
        settings: McSettings { sampler: McSampler::Sobol, n_samples: 256, seed: 7, use_surrogate: false, compute_sobol: false, ..Default::default() },
    });

    let st = &mut b.p.study;
    st.kind = StudyKind::Static;
    st.static_nonlinear = false;
    st.gravity = [0.0; 3];
    st.solver_qr = false;
    b.p
}
