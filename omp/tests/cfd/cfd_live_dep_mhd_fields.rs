//! Live multiphysics field coupling into CFD (`omp-lbm` + `mag` + `fe::electro`):
//!
//! 1. **Live magnetics $\mathbf{B}$ driving MHD Hartmann braking (`cfd_domain.mag` ← `mag_domain_2d.domain`)**:
//!    A 2D air-gap electromagnet (`mag_domain_2d` with opposing coil windings at $x = \pm 25\;\mathrm{mm}$)
//!    generates a vertical field $B_y$ across the periodic Hartmann liquid-metal channel. Comparing
//!    low ($I = 100\;\mathrm{A}$) and high ($I = 800\;\mathrm{A}$) coil excitation verifies that
//!    `cfd_domain` receives live `MHD B y` scaling linearly ($8\times$, 2 %) with coil current, that the flow
//!    is braked (centre velocity at 800 A below 0.35 of that at 100 A: a threshold, not a comparison with the
//!    Hartmann profile, since the 1.6 s run is of the order of the viscous diffusion time a²/ν ≈ 2 s and the flow has
//!    not reached the steady Hartmann state), and that the centre velocity ratio u(800 A)/u(100 A) at t = 1.6 s is
//!    the one of the transient channel flow with the Lorentz damping rate k = σ B²/ρ (short-circuited walls,
//!    `mhd_wall_c = -1`, E = 0): ∂u/∂t = G/ρ + ν ∂²u/∂y² − k u, no-slip at y = ±a (a = 13 cells = 13 mm of the 26 fluid
//!    rows), whose centre velocity from rest is u_c(t) = Σ_n (−1)ⁿ 4/((2n+1)π) (G/ρ) (1 − e^(−λ_n t))/λ_n with
//!    λ_n = ν β_n² + k, β_n = (2n+1) π/(2a); the forcing G cancels in the ratio, and k follows from the sampled B_y
//!    (0.5 %, observed +0.15 %), and that the result converges under step halving (2 %).
//! 2. **Live electrostatic $\nabla|\mathbf{E}|^2$ driving DEP particle drift (`cfd_particles.electro` ← `fe_solid.electro`)**:
//!    An electrostatic `fe_solid` chamber (`V = V_0` on a narrow strip electrode at $x = -1\;\mathrm{mm}$,
//!    grounded right face at $x = +1\;\mathrm{mm}$) creates a strongly inhomogeneous field inside
//!    the quiescent CFD microchannel (`[-1, 1] × [-1, 1] mm`). Seeding a dielectric particle with
//!    $\operatorname{Re}[f_{\mathrm{CM}}] = 0.8$ produces zero drift at $V_0 = 0$, $x < 0$ pDEP drift
//!    toward the high-field electrode at $V_0 = 300\;\mathrm{V}$, a drift ratio of 4 at
//!    $V_0 = 600\;\mathrm{V}$ (the force, and with it the Stokes-drag drift velocity of the particle whose
//!    relaxation time 9 µs is far below the step, scales with $V_0^2$, so the drift ratio is $4 \pm 1.5\,\%$ (observed +0.7 %) while the
//!    displacement is small against the field length scale), and convergence under step
//!    halving ($\Delta t = 2 \to 1\;\mathrm{ms}$, 5 %).
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;
use omp::biomed::dep::EPS0;
use omp::fe::BoolOp;
use omp::mag::link::MagInlineRegion;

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

fn rect_f(cx: f64, cy: f64, w: f64, h: f64) -> Feature {
    Feature { op: BoolOp::Union, shape: Shape::Rect { center: [cx, cy], size: [w, h], angle: 0.0 } }
}

fn circle_f(cx: f64, cy: f64, r: f64) -> Feature {
    Feature { op: BoolOp::Union, shape: Shape::Circle { center: [cx, cy], r } }
}

fn build_live_mhd_case(i_coil: f64, dt: f64) -> Project {
    let regions = vec![
        reg(
            0,
            "air",
            "Air",
            vec![
                circle_f(0.0, 0.0, 0.06),
                Feature { op: BoolOp::Subtract, shape: Shape::Rect { center: [-0.025, 0.0], size: [0.010, 0.030], angle: 0.0 } },
                Feature { op: BoolOp::Subtract, shape: Shape::Rect { center: [0.025, 0.0], size: [0.010, 0.030], angle: 0.0 } },
            ],
        ),
        reg(1, "coil_go", "Copper", vec![rect_f(-0.025, 0.0, 0.010, 0.030)]),
        reg(2, "coil_ret", "Copper", vec![rect_f(0.025, 0.0, 0.010, 0.030)]),
    ];

    let mut bld = B::new(&format!("Live MHD I={i_coil}"), "");
    let mag_dom = bld.add(
        "mag_domain_2d",
        "Magnet",
        -180.0,
        0.0,
        &[
            ("formulation", ch("Transient (MQS)")),
            ("depth", n(0.05)),
            ("elem", ch("Tri6")),
            ("size", n(0.004)),
            ("air_bc", ch("Dirichlet A=0")),
            ("regions", Value::Text(serde_json::to_string(&regions).unwrap())),
        ],
    );
    let winding = bld.add(
        "mag_winding",
        "Coil",
        -340.0,
        0.0,
        &[
            ("region", Value::Text("coil_go".into())),
            ("return_region", Value::Text("coil_ret".into())),
            ("type", ch("Stranded")),
            ("turns", i(200)),
            ("i_src", f(FnSpec::Const { v: i_coil })),
        ],
    );
    bld.con(winding, "domain", mag_dom, "domain");

    let cfd_dom = bld.add(
        "cfd_domain",
        "Channel",
        60.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(28)),
            ("fluid", ch("Custom")),
            ("rho", n(1000.0)),
            ("nu", n(1.0e-4)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("init_flow", b(false)),
            ("bc_x", ch("Periodic")),
            ("bc_y", ch("No-slip walls")),
            ("u_ref", n(0.05)),
            ("u_lat", n(0.05)),
            ("t_ramp", n(0.0)),
            ("frame_px", i(28)),
            ("mhd_sigma", n(1000.0)),
            ("mhd_wall_c", n(-1.0)),
        ],
    );
    bld.set_geom(cfd_dom, rect_asset("Channel", [0.0, 0.0], [0.016, 0.028], 0.0));
    let drive = bld.add(
        "cfd_body",
        "Pump",
        60.0,
        140.0,
        &[
            ("source", ch("Porous / fan blockage")),
            ("porous_center", v3(0.0, 0.0, 0.0)),
            ("porous_size", v3(0.016, 0.028, 1.0)),
            ("porous_k", n(0.0)),
            ("forchheimer_c2", n(0.0)),
            ("fan_dp0", n(0.32)),
            ("fan_dir", v3(1.0, 0.0, 0.0)),
            ("fan_slope", n(0.0)),
        ],
    );
    let probe = bld.add("cfd_probe", "CenterProbe", 220.0, 140.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    bld.con(drive, "domain", cfd_dom, "objects");
    bld.con(probe, "domain", cfd_dom, "objects");
    bld.con(cfd_dom, "mag", mag_dom, "domain");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.6;
    p.study.dt = dt;
    p.study.out_dt = 0.2;
    p
}

#[test]
fn live_mag_domain_b_field_drives_hartmann_mhd_braking() {
    if !crate::common::require_lbm() {
        return;
    }
    let r_low = run(&build_live_mhd_case(100.0, 0.025), 0);
    let r_high_c = run(&build_live_mhd_case(800.0, 0.05), 0);
    let r_high_f = run(&build_live_mhd_case(800.0, 0.025), 0);

    let by_low = last(&r_low, "Channel", "MHD B y");
    let by_high = last(&r_high_f, "Channel", "MHD B y");
    assert!(by_low.abs() > 0.05, "expected nonzero sampled B_y from magnetics domain, got {by_low}");
    assert!(rel(by_high, 8.0 * by_low) < 0.02, "B_y did not scale 8x with coil current: {by_high} vs 8*{by_low}");

    let u_low = last(&r_low, "CenterProbe", "velocity x");
    let u_high_c = last(&r_high_c, "CenterProbe", "velocity x");
    let u_high_f = last(&r_high_f, "CenterProbe", "velocity x");
    assert!(u_low > 0.0 && u_high_f > 0.0, "expected positive forward channel velocity: low={u_low}, high={u_high_f}");
    // Transient Lorentz-damped channel flow (see the header): centre velocity from rest at t = 1.6 s
    let (a_half, nu, rho, sigma, t_run) = (0.013_f64, 1.0e-4_f64, 1000.0_f64, 1000.0_f64, 1.6_f64);
    let u_c = |b_y: f64| -> f64 {
        let k = sigma * b_y * b_y / rho;
        (0..400)
            .map(|nn| {
                let beta = (2 * nn + 1) as f64 * std::f64::consts::PI / (2.0 * a_half);
                let lam = nu * beta * beta + k;
                let sign = if nn % 2 == 0 { 1.0 } else { -1.0 };
                sign * 4.0 / ((2 * nn + 1) as f64 * std::f64::consts::PI) * (1.0 - (-lam * t_run).exp()) / lam
            })
            .sum()
    };
    let ratio_ref = u_c(by_high) / u_c(by_low);
    let ratio_sim = u_high_f / u_low;
    measure("hartmann_centre_velocity_ratio", ratio_sim, ratio_ref);
    // Observed +0.15 % (the 26-row lattice channel against the series); 0.5 %.
    assert!(
        rel(ratio_sim, ratio_ref) < 0.005,
        "centre velocity ratio u(800 A)/u(100 A) = {ratio_sim:.4} vs transient Lorentz-damped channel flow {ratio_ref:.4} \
         (B_y {by_low:.4} T and {by_high:.4} T)"
    );
    assert!(
        u_high_f < 0.35 * u_low,
        "8x live B must strongly brake Hartmann flow: u(800A)={u_high_f:.5} vs u(100A)={u_low:.5}"
    );
    assert!(rel(u_high_c, u_high_f) < 0.02, "MHD step halving check: {u_high_c:.6} vs {u_high_f:.6}");
}

fn build_live_dep_case(v_tip: f64, dt: f64) -> Project {
    let mut bld = B::new(&format!("Live DEP V={v_tip}"), "");
    let solid = bld.add(
        "fe_solid",
        "ElectroChamber",
        -220.0,
        0.0,
        &[
            ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("size", n(3.0e-4)),
            ("min_size", n(2.5e-4)),
            ("eps", n(78.5 * EPS0)),
        ],
    );
    bld.set_fe(
        solid,
        solid_box(
            [-0.001, -0.001, -0.0005],
            [0.001, 0.001, 0.0005],
            vec![
                plane_area("ground", [0.001, 0.0, 0.0], [1.0, 0.0, 0.0]),
                box_area("tip", [-0.00105, -0.00035, -0.0006], [-0.00095, 0.00035, 0.0006]),
            ],
        ),
    );
    let vg = bld.add("voltage_bc", "GndFace", -360.0, 60.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    let vt = bld.add("voltage_bc", "TipElectrode", -360.0, -60.0, &[("V", f(FnSpec::Const { v: v_tip }))]);
    bld.con(vg, "surface", solid, "ground");
    bld.con(vt, "surface", solid, "tip");

    let dom = bld.add(
        "cfd_domain",
        "Microbox",
        60.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(20)),
            ("fluid", ch("Custom")),
            ("rho", n(1000.0)),
            ("nu", n(1.0e-5)),
            ("gravity", b(false)),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("u_ref", n(0.02)),
            ("u_lat", n(0.02)),
            ("t_ramp", n(0.0)),
            ("frame_px", i(20)),
        ],
    );
    bld.set_geom(dom, rect_asset("Microbox", [0.0, 0.0], [0.002, 0.002], 0.0));
    let ps = bld.add(
        "cfd_particles",
        "Particle",
        60.0,
        140.0,
        &[
            ("mode", ch("Passive tracers (one-way)")),
            ("count", i(1)),
            ("rho_p", n(1000.0)),
            ("diameter", n(4.0e-5)),
            ("v0", v3(0.0, 0.0, 0.0)),
            ("region", ch("Point / single particle")),
            ("center", v3(-2.0e-4, 0.0, 0.0)),
            ("dep", b(true)),
            ("dep_cm_mode", ch("Direct Re[f_CM]")),
            ("dep_cm_re", n(0.8)),
            ("dep_eps_r_m", n(78.5)),
        ],
    );
    bld.con(ps, "domain", dom, "objects");
    bld.con(ps, "electro", solid, "electro");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.02;
    p.study.dt = dt;
    p.study.out_dt = 0.005;
    p
}

#[test]
fn live_electro_fe_drives_dep_particle_drift() {
    if !crate::common::require_lbm() {
        return;
    }
    let r0 = run(&build_live_dep_case(0.0, 1e-3), 0);
    let r1 = run(&build_live_dep_case(300.0, 1e-3), 0);
    let r2_c = run(&build_live_dep_case(600.0, 2e-3), 0);
    let r2_f = run(&build_live_dep_case(600.0, 1e-3), 0);

    let x_init = -2.0e-4;
    let dx0 = last(&r0, "Particle", "mean x") - x_init;
    let dx1 = last(&r1, "Particle", "mean x") - x_init;
    let dx2_c = last(&r2_c, "Particle", "mean x") - x_init;
    let dx2_f = last(&r2_f, "Particle", "mean x") - x_init;

    assert!(dx0.abs() < 1e-10, "zero voltage must produce zero DEP drift, got {dx0:e}");
    // High |E| is at the narrow tip electrode on the left (x = -1 mm), so pDEP pulls in -x direction
    assert!(dx1 < -1e-7, "expected negative x pDEP drift toward narrow tip electrode, got {dx1:e} m");
    let ratio = dx2_f / dx1;
    measure("dep_drift_ratio_600v_300v", ratio, 4.0);
    measure("dep_drift_300v", dx1, f64::NAN);
    assert!(
        rel(ratio, 4.0) < 0.015,
        "doubling electrode voltage should scale DEP drift 4x (V^2, 1.5 %): dx(600V)/dx(300V) = {ratio:.3} ({dx2_f:e} vs {dx1:e})"
    );
    assert!(rel(dx2_c, dx2_f) < 0.05, "live DEP step-halving check: {dx2_c:e} vs {dx2_f:e}");
}
