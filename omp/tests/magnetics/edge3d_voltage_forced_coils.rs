//! 3D $H(\mathrm{curl})$ edge-element voltage-forced stranded coils (`omp::mag::fem3d_edge::EdgeTransientSolver::step_voltage`
//! and model-level `mag_domain_3d` + `mag_winding` + `el_vsource` coupling).
//!
//! # Physics & Independent References
//!
//! 1. **Linear 3D RL coil under DC voltage step $V_0$:**
//!    A stranded coil of resistance $R$ and self-inductance $L$ (computed from the 3D magnetostatic
//!    edge-element inductance matrix $\mathbf{L}_{00} = \mathbf{c}^T \mathbf{K}^{-1} \mathbf{c}$)
//!    satisfies the exact ODE $L\,\mathrm{d}I/\mathrm{d}t + R\,I = V_0$, with closed-form solution
//!    $$I(t) = \frac{V_0}{R}\left(1 - e^{-R t / L}\right), \qquad
//!      \Phi(t) = L\,I(t), \qquad
//!      W_m(t) = \frac{1}{2} L\,I(t)^2.$$
//!    Under Backward Euler with constant step $\Delta t$, the exact discrete recurrence is
//!    $I_n = (V_0 \Delta t + L I_{n-1}) / (L + R \Delta t)$ and the discrete energy identity is
//!    $$\sum_{n=1}^{N} V_0 I_n \Delta t = \sum_{n=1}^{N} R I_n^2 \Delta t + \frac{1}{2} L I_N^2
//!      + \frac{1}{2} L \sum_{n=1}^{N} (I_n - I_{n-1})^2,$$
//!    where the positive numerical-dissipation term vanishes as $O(\Delta t / \tau)$.
//!
//! 2. **Nonlinear ferromagnetic $B$–$H$ core 3D voltage-forced coil (TEAM Workshop Problem 24 saturation physics):**
//!    Driving a 3D stranded coil wrapped around a nonlinear saturating steel core (`1018 Steel` $B$–$H$ curve)
//!    under a DC voltage step pushes $|\mathbf{B}|$ past the saturation knee ($B > 1.2\;\mathrm{T}$),
//!    reducing the differential inductance $L_{\text{diff}}(I) = \mathrm{d}\Phi/\mathrm{d}I$ below the
//!    unsaturated linear inductance $L_{\text{lin}}$. Consequently the nonlinear current $I_{\text{nl}}(t)$
//!    rises strictly faster than the linear unsaturated curve $I_{\text{lin}}(t)$ while satisfying KVL
//!    at every Newton–Schur step.
//!
//! 3. **Model-level `mag_domain_3d` (`Edge3D`) + `mag_winding` + `el_vsource` transient circuit coupling:**
//!    A 3D circular ring coil (`Torus`) in a grounded air box wired to a step voltage source reproduces
//!    the closed-form Backward Euler RL response and flux-energy consistency $W_m = \frac{1}{2}\Psi I$.

use crate::common::*;
use omp::fe::{ElemShape, Mesh};
use omp::mag::fem3d_edge::{
    EdgeCoilExcitation, EdgeCoilSpec, EdgeDirichletBc, EdgeGauge, EdgeRegionSpec, EdgeTransientSolver,
    EdgeTransientStepConfig, edge_unit_load_vector, extract_edge_inductance_matrix,
};
use omp::mag::gauge::{EdgeMesh, solve_solenoidal_coil_cut};
use omp::mag::link::MagInlineRegion;
use omp::mag::materials::{BhCurve, MagMaterial};

/// Builds a conforming 3D Kuhn 6-tet-per-hex `Tet4` mesh covering `[-0.06, 0.06]^3` on a `6 x 6 x 6`
/// hex grid (`h = 0.02 m`, 1296 tetrahedra):
/// * Region 0: air exterior
/// * Region 1: central core `[-0.02, 0.02]^3` (`2 x 2 x 2` hexes)
/// * Region 2: closed square-ring stranded coil around the core in `z in [-0.02, 0.02]`,
///   `max(|x|, |y|) in [0.02, 0.04]` (24 hexes forming a watertight loop around the z-axis)
fn build_core_coil_tet4_mesh() -> (Mesh, EdgeMesh, Vec<EdgeDirichletBc>, Vec<usize>) {
    let n = 6usize;
    let h = 0.02;
    let x0 = -0.06;
    let mut nodes = Vec::with_capacity((n + 1).pow(3));
    for ix in 0..=n {
        for iy in 0..=n {
            for iz in 0..=n {
                nodes.push([x0 + ix as f64 * h, x0 + iy as f64 * h, x0 + iz as f64 * h]);
            }
        }
    }
    let idx = |ix: usize, iy: usize, iz: usize| -> u32 { ((ix * (n + 1) + iy) * (n + 1) + iz) as u32 };
    // Conforming Kuhn 6-tetrahedron subdivision of each hex (all positive volume = h^3 / 6).
    let mut elems = Vec::with_capacity(n * n * n * 6);
    let mut elem_region = Vec::with_capacity(n * n * n * 6);
    let mut coil_elems = Vec::new();
    for ix in 0..n {
        for iy in 0..n {
            for iz in 0..n {
                let v000 = idx(ix, iy, iz);
                let v100 = idx(ix + 1, iy, iz);
                let v010 = idx(ix, iy + 1, iz);
                let v110 = idx(ix + 1, iy + 1, iz);
                let v001 = idx(ix, iy, iz + 1);
                let v101 = idx(ix + 1, iy, iz + 1);
                let v011 = idx(ix, iy + 1, iz + 1);
                let v111 = idx(ix + 1, iy + 1, iz + 1);

                let in_core = (2..4).contains(&ix) && (2..4).contains(&iy) && (2..4).contains(&iz);
                let in_ring_xy = (1..5).contains(&ix) && (1..5).contains(&iy) && !((2..4).contains(&ix) && (2..4).contains(&iy));
                let in_coil = in_ring_xy && (2..4).contains(&iz);
                let reg = if in_core { 1u32 } else if in_coil { 2u32 } else { 0u32 };

                let tets = [
                    vec![v000, v100, v110, v111],
                    vec![v000, v100, v111, v101],
                    vec![v000, v010, v111, v110],
                    vec![v000, v010, v011, v111],
                    vec![v000, v001, v101, v111],
                    vec![v000, v001, v111, v011],
                ];
                for tet in tets {
                    let ei = elems.len();
                    elems.push(tet);
                    elem_region.push(reg);
                    if reg == 2 {
                        coil_elems.push(ei);
                    }
                }
            }
        }
    }

    let mesh = Mesh { nodes, elems, shape: ElemShape::Tet4, elem_region, ..Default::default() };
    let edge_mesh = EdgeMesh::from_tet4_mesh(&mesh).expect("EdgeMesh::from_tet4_mesh");
    let dirichlet_a: Vec<EdgeDirichletBc> = edge_mesh
        .boundary_edges
        .iter()
        .enumerate()
        .filter_map(|(e, &is_b)| if is_b { Some(EdgeDirichletBc { edge: e, value: 0.0 }) } else { None })
        .collect();
    (mesh, edge_mesh, dirichlet_a, coil_elems)
}

#[test]
fn edge3d_linear_voltage_forced_rl_step_and_energy_balance() {
    let (mesh, edge_mesh, dirichlet_a, coil_elems) = build_core_coil_tet4_mesh();

    // Linear materials: air (region 0), linear core mu_r = 50 (region 1, sigma = 0), stranded coil (region 2, sigma = 0).
    let core_lin = MagMaterial {
        name: "LinearCore".into(),
        bh: BhCurve::linear(50.0),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        mu_r_imag: 0.0,
        pm: None,
    };
    let materials = [MagMaterial::air(), core_lin];
    let regions = [
        EdgeRegionSpec { material_idx: 0, ..Default::default() },
        EdgeRegionSpec { material_idx: 1, ..Default::default() },
        EdgeRegionSpec { material_idx: 0, ..Default::default() },
    ];

    // Discretely solenoidal unit-current coil field (N = 200 turns per 1 A terminal current).
    let n_turns = 200.0;
    let coil_sol = solve_solenoidal_coil_cut(
        &mesh,
        &edge_mesh,
        &coil_elems,
        1.0,
        [0.03, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        Some(&|p: [f64; 3]| p[0] > 0.0),
        n_turns,
    )
    .expect("solve_solenoidal_coil_cut");
    let f_unit = edge_unit_load_vector(&mesh, &edge_mesh, &coil_sol.elem_js).expect("edge_unit_load_vector");

    // Extract exact discrete 3D FE inductance L_fe.
    let l_mat = extract_edge_inductance_matrix(
        &mesh,
        &edge_mesh,
        &materials,
        &regions,
        EdgeGauge::TreeCotree,
        &dirichlet_a,
        &[Some(f_unit.as_slice())],
        None,
        false,
    )
    .expect("extract_edge_inductance_matrix");
    let l_fe = l_mat[0][0];
    assert!(l_fe > 1e-5 && l_fe.is_finite(), "expected positive 3D FE inductance, got {l_fe:e} H");

    let v0 = 10.0;
    let r_coil = 1.0;
    let tau = l_fe / r_coil;
    let n_steps = 120usize;
    let dt = 3.0 * tau / n_steps as f64; // dt = tau / 40 => Backward Euler error < 1% of V0/R

    let mut solver = EdgeTransientSolver::new(edge_mesh.n_edges(), mesh.nodes.len());
    let mut cfg = EdgeTransientStepConfig::new(dt, &regions);
    cfg.gauge = EdgeGauge::TreeCotree;
    cfg.dirichlet_a = &dirichlet_a;
    let coils = [EdgeCoilSpec {
        resistance: r_coil,
        l_end: 0.0,
        unit_js: None,
        coupling_vec: Some(&f_unit),
    }];
    let exc = [EdgeCoilExcitation::Voltage(v0)];

    let mut i_be = 0.0;
    let mut i_prev = 0.0;
    let mut e_in = 0.0;
    let mut e_r = 0.0;
    let mut e_be_diss = 0.0;
    let mut max_cont_err = 0.0_f64;
    let mut last_w = 0.0;

    for step_idx in 1..=n_steps {
        let res = solver
            .step_voltage(&mesh, &edge_mesh, &materials, &cfg, &coils, &exc)
            .expect("linear step_voltage");
        let i_cur = res.currents[0];
        let phi_cur = res.flux_linkages[0];
        let t_cur = step_idx as f64 * dt;

        // 1. Exact Backward Euler recursion match (< 1e-9 relative).
        i_be = (v0 * dt + l_fe * i_be) / (l_fe + r_coil * dt);
        assert!(
            (i_cur - i_be).abs() < 1e-9 * (v0 / r_coil),
            "step {step_idx}: I={i_cur:.12} A vs exact BE recursion {i_be:.12} A"
        );
        // 2. Exact KVL residual, flux linkage Phi = L * I, and magnetic energy W = 1/2 L I^2.
        assert!(
            res.max_voltage_residual < 1e-9,
            "step {step_idx}: KVL residual {:.3e} V",
            res.max_voltage_residual
        );
        assert!(
            (phi_cur - l_fe * i_cur).abs() < 1e-9 * (l_fe * v0 / r_coil),
            "step {step_idx}: flux linkage {phi_cur:.6e} vs L*I = {:.6e}",
            l_fe * i_cur
        );
        let w_exact = 0.5 * l_fe * i_cur * i_cur;
        assert!(
            (res.state.energy - w_exact).abs() < 1e-8 * w_exact.max(1e-12),
            "step {step_idx}: stored energy {:.6e} J vs 1/2 L I^2 = {w_exact:.6e} J",
            res.state.energy
        );

        let i_exact = (v0 / r_coil) * (1.0 - (-t_cur / tau).exp());
        max_cont_err = max_cont_err.max((i_cur - i_exact).abs() / (v0 / r_coil));

        e_in += v0 * i_cur * dt;
        e_r += res.copper_losses[0] * dt;
        e_be_diss += 0.5 * l_fe * (i_cur - i_prev).powi(2);
        i_prev = i_cur;
        last_w = res.state.energy;
    }

    // 3. Continuous analytical transient I(t) = (V0/R)(1 - exp(-R t / L)) matched within 1.5% at dt = tau/40.
    assert!(
        max_cont_err < 0.015,
        "max error vs analytic (V0/R)(1-exp(-t/tau)) = {:.3}% (> 1.5%)",
        100.0 * max_cont_err
    );

    // 4. Energy conservation: integral(V I dt) == integral(I^2 R dt) + 1/2 L I^2 (within O(dt/tau) < 2%,
    //    and exact to < 1e-8 when including Backward Euler's analytical dissipation 1/2 L sum (dI)^2).
    let bal_cont = (e_in - e_r - last_w).abs() / e_in;
    assert!(
        bal_cont < 0.02,
        "continuous energy conservation residual = {:.3}% (E_in={e_in:.4e}, E_R={e_r:.4e}, W_m={last_w:.4e})",
        100.0 * bal_cont
    );
    let bal_exact = (e_in - (e_r + last_w + e_be_diss)).abs() / e_in;
    assert!(
        bal_exact < 1e-8,
        "exact discrete Backward Euler energy identity failed: residual = {bal_exact:.3e}"
    );
}

#[test]
fn edge3d_nonlinear_bh_core_voltage_forced_saturation_acceleration() {
    let (mesh, edge_mesh, dirichlet_a, coil_elems) = build_core_coil_tet4_mesh();

    // Nonlinear saturating 1018 Steel core (sigma = 0 to isolate nonlinear B-H saturation cleanly)
    // vs unsaturated linear twin with constant initial permeability mu_r_init.
    let bh_steel = BhCurve::preset("1018 Steel");
    let mu_r_init = bh_steel.mu_r_init();
    assert!(!bh_steel.is_linear() && mu_r_init > 100.0);

    let core_nl = MagMaterial {
        name: "Steel1018_NL".into(),
        bh: bh_steel,
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        mu_r_imag: 0.0,
        pm: None,
    };
    let core_lin = MagMaterial {
        name: "Steel1018_Linear".into(),
        bh: BhCurve::linear(mu_r_init),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        mu_r_imag: 0.0,
        pm: None,
    };
    let mats_nl = [MagMaterial::air(), core_nl];
    let mats_lin = [MagMaterial::air(), core_lin];
    let regions = [
        EdgeRegionSpec { material_idx: 0, ..Default::default() },
        EdgeRegionSpec { material_idx: 1, ..Default::default() },
        EdgeRegionSpec { material_idx: 0, ..Default::default() },
    ];

    let n_turns = 250.0;
    let coil_sol = solve_solenoidal_coil_cut(
        &mesh,
        &edge_mesh,
        &coil_elems,
        1.0,
        [0.03, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        Some(&|p: [f64; 3]| p[0] > 0.0),
        n_turns,
    )
    .expect("solve_solenoidal_coil_cut");
    let f_unit = edge_unit_load_vector(&mesh, &edge_mesh, &coil_sol.elem_js).expect("edge_unit_load_vector");

    let l_lin = extract_edge_inductance_matrix(
        &mesh,
        &edge_mesh,
        &mats_lin,
        &regions,
        EdgeGauge::TreeCotree,
        &dirichlet_a,
        &[Some(f_unit.as_slice())],
        None,
        false,
    )
    .expect("linear inductance")[0][0];

    // High DC step voltage V0 = 800 V into R = 1 Ohm drives NI_inf = 200,000 A*turns across the 40 mm core,
    // pushing core flux density deeply into saturation (B > 1.5 T) so I_nl rises noticeably faster than I_lin.
    let v0 = 800.0;
    let r_coil = 1.0;
    let tau_lin = l_lin / r_coil;
    let n_steps = 25usize;
    let dt = 1.5 * tau_lin / n_steps as f64;

    let mut cfg = EdgeTransientStepConfig::new(dt, &regions);
    cfg.gauge = EdgeGauge::TreeCotree;
    cfg.dirichlet_a = &dirichlet_a;
    cfg.max_newton_iters = 30;
    cfg.rel_tol = 1e-8;
    let coils = [EdgeCoilSpec {
        resistance: r_coil,
        l_end: 0.0,
        unit_js: None,
        coupling_vec: Some(&f_unit),
    }];
    let exc = [EdgeCoilExcitation::Voltage(v0)];

    let mut sol_nl = EdgeTransientSolver::new(edge_mesh.n_edges(), mesh.nodes.len());
    let mut sol_lin = EdgeTransientSolver::new(edge_mesh.n_edges(), mesh.nodes.len());

    let mut peak_b_nl = 0.0_f64;
    let mut max_ratio_nl_over_lin = 0.0_f64;
    let mut last_i_nl = 0.0;
    let mut last_phi_nl = 0.0;

    for step_idx in 1..=n_steps {
        let r_nl = sol_nl
            .step_voltage(&mesh, &edge_mesh, &mats_nl, &cfg, &coils, &exc)
            .expect("nonlinear step_voltage");
        let r_lin = sol_lin
            .step_voltage(&mesh, &edge_mesh, &mats_lin, &cfg, &coils, &exc)
            .expect("linear twin step_voltage");

        assert!(
            r_nl.state.newton_iters >= 1 && r_nl.state.newton_iters <= cfg.max_newton_iters,
            "step {step_idx}: Newton iterations {} out of bounds",
            r_nl.state.newton_iters
        );
        assert!(
            r_nl.max_voltage_residual < 1e-6,
            "step {step_idx}: nonlinear KVL residual {:.3e} V too large",
            r_nl.max_voltage_residual
        );
        assert!(r_nl.currents[0].is_finite() && r_nl.currents[0] > 0.0);

        peak_b_nl = peak_b_nl.max(r_nl.state.max_b);
        if r_lin.currents[0] > 1.0 {
            max_ratio_nl_over_lin = max_ratio_nl_over_lin.max(r_nl.currents[0] / r_lin.currents[0]);
        }
        last_i_nl = r_nl.currents[0];
        last_phi_nl = r_nl.flux_linkages[0];
    }

    // Core genuinely enters magnetic saturation (B > 1.2 T), secant inductance drops below unsaturated L_lin,
    // and nonlinear current rises strictly faster than the linear unsaturated baseline.
    assert!(peak_b_nl > 1.2, "expected core saturation B > 1.2 T, got peak B = {peak_b_nl:.3} T");
    assert!(
        max_ratio_nl_over_lin > 1.05,
        "saturating core must accelerate current rise above unsaturated linear curve: max I_nl/I_lin = {max_ratio_nl_over_lin:.4}"
    );
    let l_secant_end = last_phi_nl / last_i_nl;
    assert!(
        l_secant_end < 0.90 * l_lin,
        "saturated secant inductance {l_secant_end:.4e} H must drop below unsaturated L_lin = {l_lin:.4e} H"
    );
}

#[test]
fn edge3d_model_level_winding_voltage_source_rl_transient() {
    // End-to-end Project-level verification of DomainSolver::Edge3D wired to an electrical voltage source.
    let torus = Shape::Torus { center: [0.0; 3], axis: [0.0, 0.0, 1.0], major: 0.06, minor: 0.02 };
    let region = |id: u32, name: &str, material: &str, features: Vec<Feature>, sigma: Option<f64>| MagInlineRegion {
        id: Some(id),
        name: name.into(),
        material: material.into(),
        features,
        sigma,
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: Some(false),
    };
    let regions = vec![
        region(
            0,
            "air",
            "Air",
            vec![union(Shape::Box { center: [0.0; 3], size: [0.24; 3], rot: [0.0; 3] }), subtract(torus.clone())],
            None,
        ),
        region(1, "coil", "Copper", vec![union(torus)], Some(0.0)),
    ];

    let v0 = 10.0;
    let r_dc = 1.0;
    let mut b = B::new("edge3d_rl_step", "");
    let sup = b.add(
        "el_vsource",
        "Supply",
        60.0,
        100.0,
        &[("wave", ch("Function")), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1e-6, y1: v0 }))],
    );
    let gnd = b.add("el_ground", "GND", 60.0, 240.0, &[]);
    let dom = b.add(
        "mag_domain_3d",
        "Dom",
        460.0,
        100.0,
        &[
            ("solver", ch("Edge elements (H(curl) A-V)")),
            ("formulation", ch("Transient (MQS)")),
            ("gauge", ch("Tree-cotree")),
            ("elem", ch("Tet4")),
            ("size", n(0.028)),
            ("air_bc", ch("Dirichlet (grounded)")),
            ("regions", Value::Text(serde_json::to_string(&regions).unwrap())),
        ],
    );
    let coil = b.add(
        "mag_winding",
        "Coil",
        260.0,
        100.0,
        &[
            ("region", Value::Text("coil".into())),
            ("type", ch("Stranded")),
            ("coil_shape", ch("Region / Mesh")),
            ("center", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("turns", i(100)),
            ("r_dc", n(r_dc)),
            ("i_src", f(FnSpec::Const { v: 0.0 })),
        ],
    );
    b.con(sup, "p", coil, "p");
    b.con(coil, "n", gnd, "p");
    b.con(sup, "n", gnd, "p");
    b.con(coil, "domain", dom, "domain");

    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.003; // ~3 time constants (L ~ 1.0 mH, R = 1 Ohm => tau ~ 1 ms)
    p.study.dt = 1.0e-4;
    p.study.out_dt = 1.0e-4;
    p.study.gravity = [0.0; 3];

    let r = run(&p, 0);
    let t = &r.time;
    let i_ch = channel(&r, "Coil", "current");
    let psi_ch = channel(&r, "Coil", "flux linkage Ψ");
    let l_end = last(&r, "Coil", "inductance L");
    let w_end = last(&r, "Dom", "stored energy");

    assert!(l_end > 5e-4 && l_end < 1.5e-3, "3D ring inductance L = {l_end:.4e} H outside expected ~1 mH range");
    // Compare trajectory against exact Backward Euler recursion for the model's extracted FE inductance L.
    let mut i_be = 0.0;
    for k in 1..t.len() {
        let dt = t[k] - t[k - 1];
        i_be = (v0 * dt + l_end * i_be) / (l_end + r_dc * dt);
        assert!(
            (i_ch[k] - i_be).abs() < 0.02 * (v0 / r_dc),
            "t={:.4}s: Edge3D circuit current {:.4} A vs BE recursion {i_be:.4} A",
            t[k],
            i_ch[k]
        );
    }
    let i_last = *i_ch.last().unwrap();
    let psi_last = *psi_ch.last().unwrap();
    assert!(
        (w_end - 0.5 * psi_last * i_last).abs() < 1e-4 * w_end.max(1e-12),
        "3D stored energy {w_end:.6e} J vs 1/2 Psi I = {:.6e} J",
        0.5 * psi_last * i_last
    );
}
