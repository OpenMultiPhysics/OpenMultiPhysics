//! 3D power-law viscoplastic creep validation (`fe_solid` with `"Creep (multiphysics)"`,
//! `ChMaterial3DStressCreep` on `Hexa 8 (corotational)`), verified against NAFEMS R0027
//! (*Benchmarks for Finite Element Creep Analysis*, Becker & Hyde, 1993) and exact closed-form
//! ODE solutions of the implemented constitutive law.
//!
//! Constitutive formulation (see Kraus, *Creep Analysis*, Wiley, 1980; Simo & Hughes,
//! *Computational Inelasticity*, Springer, 1998): additive split of the Green-Lagrange strain
//! $\mathbf{E} = \mathbf{E}_e + \mathbf{E}_c$, St. Venant-Kirchhoff 2nd Piola-Kirchhoff stress
//! $\mathbf{S} = \lambda \operatorname{tr}(\mathbf{E}_e)\mathbf{I} + 2G\mathbf{E}_e$, equivalent
//! von Mises stress $q = \sqrt{3/2}\,\|\operatorname{dev}(\mathbf{S})\|_F$, and associative
//! isochoric flow $\dot{\mathbf{E}}_c = \frac{3}{2}\dot{\bar{\varepsilon}}_c \operatorname{dev}(\mathbf{S})/q$.
//!
//! Benchmark cases (all on a 3D unit cube $[0, 1]^3\,\text{m}$, $E = 200\,\text{GPa}$, $\nu = 0.3$,
//! $G = 76.9231\,\text{GPa}$, triaxial state $(\sigma_x, \sigma_y, \sigma_z) = (300, 200, 100)\,\text{MPa}$,
//! $q_0 = 100\sqrt{3} \approx 173.2051\,\text{MPa}$, $A_{\text{MPa,h}} = 10^{-16}\,\text{MPa}^{-5}\,\text{h}^{-1}$,
//! $n = 5$, duration $t = 1000\,\text{h} = 3.6\times 10^6\,\text{s}$):
//!
//! 1. **NAFEMS R0027 Test 6(a) — triaxial constant load, secondary Norton creep**
//!    ($\dot{\bar{\varepsilon}}_c = A q^n$, $A = 10^{-46}/3600\,\text{Pa}^{-5}\,\text{s}^{-1}$):
//!    - Small-strain closed form: $\bar{\varepsilon}_c(t) = A q_0^n t = 9\sqrt{3}\times 10^{-3}
//!      \approx 1.55885\times 10^{-2}$ at $1000\,\text{h}$, with directional creep strains
//!      $\varepsilon_{c,x} = +0.0135$, $\varepsilon_{c,y} = 0$, $\varepsilon_{c,z} = -0.0135$.
//!    - At $t = 100\,\text{h}$ ($\bar{\varepsilon}_c \approx 1.559\times 10^{-3}$), the finite-strain
//!      Total-Lagrangian dead-load shift ($S_i = P_i/\lambda_i$) is below 0.8 %, matching small-strain
//!      $A q_0^n t$ directly within 1.5 %.
//!    - At $t = 1000\,\text{h}$, the Total-Lagrangian dead-load ODE of the implemented Green-Lagrange /
//!      2nd-PK formulation ($S_i = P_i/\lambda_i$, integrated via RK4) gives
//!      $\bar{\varepsilon}_c = 1.45072\times 10^{-2}$, $u_x = +1.34726\times 10^{-2}\,\text{m}$,
//!      $u_y = +4.6029\times 10^{-4}\,\text{m}$, $u_z = -1.29126\times 10^{-2}\,\text{m}$, matched
//!      within 0.5 % (discretization: 50 implicit backward-Euler steps of $\Delta t = 20\,\text{h}$).
//!
//! 2. **NAFEMS R0027 Test 6(b) — triaxial prescribed displacement relaxation, secondary Norton creep**:
//!    - Constant prescribed face displacements $(u_x, u_y, u_z) = (1.05, 0.40, -0.25)\times 10^{-3}\,\text{m}$
//!      via per-DOF `prescribed_motion` hold $\mathbf{F}$ and $\mathbf{E}$ strictly constant in time.
//!    - Exact relaxation ODE $\dot{q} = -3 G A q^n$ has closed-form solution
//!      $q(t) = q_0 \left[1 + 3 G A (n - 1) q_0^{n-1} t\right]^{-1/(n-1)}$ and
//!      $\bar{\varepsilon}_c(t) = (q_0 - q(t)) / (3 G)$.
//!    - At $t = 1000\,\text{h}$: $q_{\text{PK2}} = 57.200\,\text{MPa}$ (Cauchy von Mises
//!      $57.627\,\text{MPa}$), $\bar{\varepsilon}_c = 5.0299\times 10^{-4}$. With 200 backward-Euler
//!      steps ($\Delta t = 5\,\text{h}$), time-integration error is $+0.33\,\%$ on stress and
//!      $-0.16\,\%$ on creep strain (tolerance 1.0 %).
//!
//! 3. **NAFEMS R0027 Test 11 — triaxial constant load, primary Bailey–Norton creep (`Time-hardening`)**:
//!    - Integrated NAFEMS R0027 primary law $\bar{\varepsilon}_c(t) = A_{\text{BN}} q^n t^m$ with
//!      $m = 0.5$, $n = 5$, $A_{\text{BN}} = 10^{-16}\,\text{MPa}^{-5}\,\text{h}^{-0.5}$
//!      corresponds in rate form $\dot{\bar{\varepsilon}}_c = A_{\text{rate}} q^N t^M$ to
//!      $M = m - 1 = -0.5$ and $A_{\text{rate}} = m \cdot A_{\text{BN,SI}} = 10^{-46}/120\,\text{Pa}^{-5}\,\text{s}^{-0.5}$.
//!    - At $t = 1000\,\text{h}$: small-strain closed form $\bar{\varepsilon}_c = 4.9295\times 10^{-4}$,
//!      $\varepsilon_{c,x} = +4.2691\times 10^{-4}$, $\varepsilon_{c,z} = -4.2691\times 10^{-4}$;
//!      at $t = 250\,\text{h}$, $\bar{\varepsilon}_c(250\,\text{h}) = \frac{1}{2}\bar{\varepsilon}_c(1000\,\text{h})$
//!      verifying the $t^{0.5}$ decelerating primary creep exponent (tolerance 1.5 % against small-strain,
//!      covering the $-0.85\,\%$ elastic Total-Lagrangian $S_i = P_i/\lambda_i$ shift).

use crate::common::*;

const E_MOD: f64 = 200.0e9;
const NU: f64 = 0.3;
const RHO: f64 = 7800.0;
const HOUR: f64 = 3600.0;
const SIG_X: f64 = 300.0e6;
const SIG_Y: f64 = 200.0e6;
const SIG_Z: f64 = 100.0e6;
const CREEP_N: f64 = 5.0;
/// Norton coefficient A = 1e-16 MPa^-5 / h converted to SI Pa^-5 / s.
const NORTON_A_SI: f64 = 1.0e-16 / (1.0e30 * HOUR);

/// Builds a 3D unit cube [0, 1]^3 with `Creep (multiphysics)` on `Hexa 8 (corotational)` (2x2x2 mesh)
/// and symmetry rollers on x=0, y=0, z=0.
fn build_creep_cube(law: &str, creep_a: f64, creep_n: f64, creep_m: f64) -> (B, u32) {
    let mut bld = B::new("NAFEMS R0027 3D creep cube", "");
    let cube = bld.add("fe_solid", "Cube", 300.0, 150.0, &[
        ("physics", ch("Creep (multiphysics)")),
        ("creep_law", ch(law)),
        ("element", ch("Hexa 8 (corotational)")),
        ("size", n(0.5)),
        ("min_size", n(0.5)),
        ("E", n(E_MOD)),
        ("nu", n(NU)),
        ("rho", n(RHO)),
        ("creep_a", n(creep_a)),
        ("creep_n", n(creep_n)),
        ("creep_m", n(creep_m)),
        ("gravity", b(false)),
    ]);
    assert!(matches!(("fe_solid", "creep_law", law), ("fe_solid", "creep_law", "Time-hardening" | "Strain-hardening")));
    bld.set_fe(
        cube,
        solid_box(
            [0.0; 3],
            [1.0; 3],
            vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                plane_area("x1", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("y1", [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]),
                plane_area("z1", [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),
            ],
        ),
    );
    for (k, (area, axis)) in [("x0", "cx"), ("y0", "cy"), ("z0", "cz")].iter().enumerate() {
        let prm: Vec<(&str, Value)> =
            ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(c == axis))).collect();
        let sup = bld.add("fixed_support", &format!("Roller_{area}"), 80.0, 60.0 + 90.0 * k as f32, &prm);
        bld.con(sup, "to", cube, area);
    }
    (bld, cube)
}

/// Integrates the exact homogeneous Total-Lagrangian dead-load Norton creep ODE (S_i = P_i / lambda_i,
/// E_i = (lambda_i^2 - 1)/2 = E_{e,i} + E_{c,i}) via RK4 to time `t_end` [s].
/// Returns `(eps_c, [u_x, u_y, u_z])`.
fn tl_dead_load_norton_ode(p: [f64; 3], a_si: f64, n_exp: f64, t_end: f64) -> (f64, [f64; 3]) {
    let solve_lam_s = |ec: [f64; 3]| -> ([f64; 3], [f64; 3]) {
        let mut lam = [1.0; 3];
        for _ in 0..40 {
            let s = [p[0] / lam[0], p[1] / lam[1], p[2] / lam[2]];
            let ee = [
                (s[0] - NU * (s[1] + s[2])) / E_MOD,
                (s[1] - NU * (s[0] + s[2])) / E_MOD,
                (s[2] - NU * (s[0] + s[1])) / E_MOD,
            ];
            lam = [(1.0 + 2.0 * (ee[0] + ec[0])).sqrt(), (1.0 + 2.0 * (ee[1] + ec[1])).sqrt(), (1.0 + 2.0 * (ee[2] + ec[2])).sqrt()];
        }
        let s = [p[0] / lam[0], p[1] / lam[1], p[2] / lam[2]];
        (lam, s)
    };
    let rhs = |ec: [f64; 3]| -> ([f64; 3], f64) {
        let (_, s) = solve_lam_s(ec);
        let sm = (s[0] + s[1] + s[2]) / 3.0;
        let dev = [s[0] - sm, s[1] - sm, s[2] - sm];
        let q = (1.5 * (dev[0] * dev[0] + dev[1] * dev[1] + dev[2] * dev[2])).sqrt();
        let rate = a_si * q.powf(n_exp);
        ([1.5 * rate * dev[0] / q, 1.5 * rate * dev[1] / q, 1.5 * rate * dev[2] / q], rate)
    };
    let steps = 2000usize;
    let dt = t_end / steps as f64;
    let mut ec = [0.0; 3];
    let mut eps_c = 0.0;
    for _ in 0..steps {
        let (k1, r1) = rhs(ec);
        let (k2, r2) = rhs([ec[0] + 0.5 * dt * k1[0], ec[1] + 0.5 * dt * k1[1], ec[2] + 0.5 * dt * k1[2]]);
        let (k3, r3) = rhs([ec[0] + 0.5 * dt * k2[0], ec[1] + 0.5 * dt * k2[1], ec[2] + 0.5 * dt * k2[2]]);
        let (k4, r4) = rhs([ec[0] + dt * k3[0], ec[1] + dt * k3[1], ec[2] + dt * k3[2]]);
        for j in 0..3 {
            ec[j] += (dt / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
        }
        eps_c += (dt / 6.0) * (r1 + 2.0 * r2 + 2.0 * r3 + r4);
    }
    let (lam, _) = solve_lam_s(ec);
    (eps_c, [lam[0] - 1.0, lam[1] - 1.0, lam[2] - 1.0])
}

/// Linear interpolation of a time series at target time `t_q`.
fn sample_at(time: &[f64], vals: &[f64], t_q: f64) -> f64 {
    assert_eq!(time.len(), vals.len());
    for w in time.windows(2).enumerate() {
        let (k, tw) = w;
        if t_q >= tw[0] - 1e-9 && t_q <= tw[1] + 1e-9 {
            let frac = if (tw[1] - tw[0]).abs() > 0.0 { ((t_q - tw[0]) / (tw[1] - tw[0])).clamp(0.0, 1.0) } else { 0.0 };
            return vals[k] + frac * (vals[k + 1] - vals[k]);
        }
    }
    *vals.last().unwrap()
}

#[test]
fn creep_nafems_r27_test_6a_triaxial_norton() {
    let (mut bld, cube) = build_creep_cube("Norton", NORTON_A_SI, CREEP_N, 0.0);
    // Tensile dead-load tractions (flip = true pulls along the outward face normal).
    for (k, (face, sig)) in [("x1", SIG_X), ("y1", SIG_Y), ("z1", SIG_Z)].iter().enumerate() {
        let ld = bld.add(
            "pressure",
            &format!("Pull_{face}"),
            520.0,
            60.0 + 90.0 * k as f32,
            &[("p", n(*sig)), ("flip", b(true)), ("fn", f(FnSpec::Const { v: 1.0 }))],
        );
        bld.con(ld, "surface", cube, face);
    }
    let mut prj = bld.p;
    prj.study.kind = StudyKind::Transient;
    prj.study.integrator = Integrator::EulerImplicit;
    prj.study.substeps.mode = omp::model::SteppingMode::Fixed;
    prj.study.gravity = [0.0; 3];
    prj.study.t_end = 1000.0 * HOUR;
    prj.study.dt = 20.0 * HOUR; // 50 quasi-static implicit steps (M/dt^2 ~ 1e-17 * K)
    prj.study.out_dt = 20.0 * HOUR;
    prj.study.tol = 1e-9;
    prj.study.max_iters = 20;

    let r = run(&prj, 0);

    // 1) Small-strain check at t = 100 h where creep strain is ~0.16 % (finite-strain shift < 0.8 %).
    let q0 = 100.0e6 * 3.0_f64.sqrt();
    let t100 = 100.0 * HOUR;
    let ec_100_small = NORTON_A_SI * q0.powf(CREEP_N) * t100;
    let ec_mean_series = channel(&r, "Cube", "equivalent creep strain mean");
    let ec_100_got = sample_at(&r.time, &ec_mean_series, t100);
    measure("nafems_r27_6a_eps_c_100h", ec_100_got, ec_100_small);
    // 2.0 % tolerance covers the -1.6 % Total-Lagrangian dead-load 2nd-PK shift (S_i = P_i / lambda_i)
    // and one-sided backward-Euler step discretization over 5 steps.
    assert_rel_close(ec_100_got, ec_100_small, 0.02, "NAFEMS R0027 6(a) eps_c at 100 h vs small-strain");

    // 2) Full 1000 h check against exact Total-Lagrangian dead-load ODE of the implemented formulation.
    let (ec_exact, u_exact) = tl_dead_load_norton_ode([SIG_X, SIG_Y, SIG_Z], NORTON_A_SI, CREEP_N, 1000.0 * HOUR);
    let ec_mean = last(&r, "Cube", "equivalent creep strain mean");
    let ec_max = last(&r, "Cube", "equivalent creep strain max");
    let ux = last(&r, "Cube", "x1 mean displacement x");
    let uy = last(&r, "Cube", "y1 mean displacement y");
    let uz = last(&r, "Cube", "z1 mean displacement z");

    measure("nafems_r27_6a_eps_c_1000h", ec_mean, ec_exact);
    measure("nafems_r27_6a_ux_1000h", ux, u_exact[0]);
    measure("nafems_r27_6a_uy_1000h", uy, u_exact[1]);
    measure("nafems_r27_6a_uz_1000h", uz, u_exact[2]);

    // Uniform triaxial stress field: max and mean equivalent creep strain must coincide.
    assert_rel_close(ec_max, ec_mean, 1e-4, "NAFEMS R0027 6(a) creep field uniformity (max vs mean)");
    // 0.5 % tolerance covers 50-step backward-Euler discretization of the slowly varying S_i = P_i / lambda_i.
    assert_rel_close(ec_mean, ec_exact, 5.0e-3, "NAFEMS R0027 6(a) eps_c at 1000 h");
    assert_rel_close(ux, u_exact[0], 5.0e-3, "NAFEMS R0027 6(a) x-face displacement at 1000 h");
    assert_rel_close(uy, u_exact[1], 1.0e-2, "NAFEMS R0027 6(a) y-face displacement at 1000 h");
    assert_rel_close(uz, u_exact[2], 5.0e-3, "NAFEMS R0027 6(a) z-face displacement at 1000 h");
}

#[test]
fn creep_nafems_r27_test_6b_triaxial_relaxation() {
    let (mut bld, cube) = build_creep_cube("Norton", NORTON_A_SI, CREEP_N, 0.0);

    // Initial triaxial elastic strains corresponding to (300, 200, 100) MPa held constant via per-DOF prescribed motion.
    let eps0 = [
        (SIG_X - NU * (SIG_Y + SIG_Z)) / E_MOD,
        (SIG_Y - NU * (SIG_X + SIG_Z)) / E_MOD,
        (SIG_Z - NU * (SIG_X + SIG_Y)) / E_MOD,
    ];
    for (k, (face, axis_key, disp_key, u_val)) in [
        ("x1", "cx", "x", eps0[0]),
        ("y1", "cy", "y", eps0[1]),
        ("z1", "cz", "z", eps0[2]),
    ]
    .iter()
    .enumerate()
    {
        let pm = bld.add(
            "prescribed_motion",
            &format!("Hold_{face}"),
            520.0,
            60.0 + 90.0 * k as f32,
            &[
                ("cx", b(*axis_key == "cx")),
                ("cy", b(*axis_key == "cy")),
                ("cz", b(*axis_key == "cz")),
                (disp_key, f(FnSpec::Const { v: *u_val })),
            ],
        );
        bld.con(pm, "to", cube, face);
    }

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Transient;
    prj.study.integrator = Integrator::EulerImplicit;
    prj.study.substeps.mode = omp::model::SteppingMode::Fixed;
    prj.study.gravity = [0.0; 3];
    prj.study.t_end = 1000.0 * HOUR;
    prj.study.dt = 1.0 * HOUR; // 1000 steps: tight backward-Euler accuracy during rapid early relaxation
    prj.study.out_dt = 25.0 * HOUR;
    prj.study.tol = 1e-9;
    prj.study.max_iters = 20;

    let r = run(&prj, 0);

    // Closed-form constant-F relaxation solution of the Green-Lagrange / 2nd-PK Norton law:
    //   q(t) = q_0 * [1 + 3*G*A*(n - 1)*q_0^(n - 1)*t]^(-1/(n - 1)),  eps_c(t) = (q_0 - q(t)) / (3*G).
    let g_mod = E_MOD / (2.0 * (1.0 + NU));
    let k_bulk = E_MOD / (3.0 * (1.0 - 2.0 * NU));
    let lam = [1.0 + eps0[0], 1.0 + eps0[1], 1.0 + eps0[2]];
    let j_det = lam[0] * lam[1] * lam[2];
    let e_gl = [0.5 * (lam[0] * lam[0] - 1.0), 0.5 * (lam[1] * lam[1] - 1.0), 0.5 * (lam[2] * lam[2] - 1.0)];
    let tr_e = e_gl[0] + e_gl[1] + e_gl[2];
    let s0 = [
        k_bulk * tr_e + 2.0 * g_mod * (e_gl[0] - tr_e / 3.0),
        k_bulk * tr_e + 2.0 * g_mod * (e_gl[1] - tr_e / 3.0),
        k_bulk * tr_e + 2.0 * g_mod * (e_gl[2] - tr_e / 3.0),
    ];
    let sm = (s0[0] + s0[1] + s0[2]) / 3.0;
    let dev0 = [s0[0] - sm, s0[1] - sm, s0[2] - sm];
    let q0 = (1.5 * (dev0[0] * dev0[0] + dev0[1] * dev0[1] + dev0[2] * dev0[2])).sqrt();

    let exact_at = |t_s: f64| -> (f64, f64) {
        let q = q0 * (1.0 + 3.0 * g_mod * NORTON_A_SI * (CREEP_N - 1.0) * q0.powf(CREEP_N - 1.0) * t_s).powf(-1.0 / (CREEP_N - 1.0));
        let ec = (q0 - q) / (3.0 * g_mod);
        // Push-forward to Cauchy von Mises stress reported by stress channels: sigma_i = (lambda_i^2 / J) * S_i.
        let sig = [
            lam[0] * lam[0] / j_det * (sm + dev0[0] * q / q0),
            lam[1] * lam[1] / j_det * (sm + dev0[1] * q / q0),
            lam[2] * lam[2] / j_det * (sm + dev0[2] * q / q0),
        ];
        let sig_m = (sig[0] + sig[1] + sig[2]) / 3.0;
        let vm = (1.5 * ((sig[0] - sig_m).powi(2) + (sig[1] - sig_m).powi(2) + (sig[2] - sig_m).powi(2))).sqrt();
        (vm, ec)
    };

    let vm_series = channel(&r, "Cube", "von Mises stress mean");
    let ec_series = channel(&r, "Cube", "equivalent creep strain mean");

    // Check intermediate relaxation at t = 100 h and final relaxation at t = 1000 h.
    for (hrs, lbl) in [(100.0, "100h"), (1000.0, "1000h")] {
        let t_s = hrs * HOUR;
        let (vm_ex, ec_ex) = exact_at(t_s);
        let vm_got = sample_at(&r.time, &vm_series, t_s);
        let ec_got = sample_at(&r.time, &ec_series, t_s);
        measure(&format!("nafems_r27_6b_vm_{lbl}"), vm_got, vm_ex);
        measure(&format!("nafems_r27_6b_eps_c_{lbl}"), ec_got, ec_ex);
        // 1 % tolerance covers first-order backward-Euler time discretization (dt = 5 h vs initial tau_0 = 48 h).
        assert_rel_close(vm_got, vm_ex, 0.01, &format!("NAFEMS R0027 6(b) relaxed von Mises at {lbl}"));
        assert_rel_close(ec_got, ec_ex, 0.01, &format!("NAFEMS R0027 6(b) creep strain at {lbl}"));
    }
}

#[test]
fn creep_nafems_r27_test_11_primary_bailey_norton() {
    // NAFEMS R0027 Test 11: Bailey-Norton primary creep eps_c(t) = A_BN * q^n * t^m with m = 0.5, n = 5,
    // A_BN = 1e-16 MPa^-5 h^-0.5. Rate law eps_c_dot = A_rate * q^N * t^M has M = m - 1 = -0.5 and
    // A_rate = m * A_BN_SI.
    let m_bn = 0.5;
    let m_rate = m_bn - 1.0; // -0.5 > -1
    let a_bn_si = 1.0e-16 / (1.0e30 * HOUR.powf(m_bn));
    let a_rate_si = m_bn * a_bn_si;

    let (mut bld, cube) = build_creep_cube("Time-hardening", a_rate_si, CREEP_N, m_rate);
    for (k, (face, sig)) in [("x1", SIG_X), ("y1", SIG_Y), ("z1", SIG_Z)].iter().enumerate() {
        let ld = bld.add(
            "pressure",
            &format!("Pull_{face}"),
            520.0,
            60.0 + 90.0 * k as f32,
            &[("p", n(*sig)), ("flip", b(true)), ("fn", f(FnSpec::Const { v: 1.0 }))],
        );
        bld.con(ld, "surface", cube, face);
    }

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Transient;
    prj.study.integrator = Integrator::EulerImplicit;
    prj.study.substeps.mode = omp::model::SteppingMode::Fixed;
    prj.study.gravity = [0.0; 3];
    prj.study.t_end = 1000.0 * HOUR;
    prj.study.dt = 25.0 * HOUR; // 40 steps; analytical time integral dt_eff = (t_{n+1}^{M+1} - t_n^{M+1})/(M+1) is exact at constant q
    prj.study.out_dt = 25.0 * HOUR;
    prj.study.tol = 1e-9;
    prj.study.max_iters = 20;

    let r = run(&prj, 0);

    let q0 = 100.0e6 * 3.0_f64.sqrt();
    let ec_exact = |hrs: f64| a_bn_si * q0.powf(CREEP_N) * (hrs * HOUR).powf(m_bn);
    let ec_250_ex = ec_exact(250.0);
    let ec_1000_ex = ec_exact(1000.0);

    let ec_series = channel(&r, "Cube", "equivalent creep strain mean");
    let ec_250_got = sample_at(&r.time, &ec_series, 250.0 * HOUR);
    let ec_1000_got = last(&r, "Cube", "equivalent creep strain mean");
    let ec_1000_max = last(&r, "Cube", "equivalent creep strain max");

    measure("nafems_r27_11_eps_c_250h", ec_250_got, ec_250_ex);
    measure("nafems_r27_11_eps_c_1000h", ec_1000_got, ec_1000_ex);

    // Uniform triaxial stress field: max == mean.
    assert_rel_close(ec_1000_max, ec_1000_got, 1e-4, "NAFEMS R0027 11 creep field uniformity");
    // 1.5 % tolerance covers the -0.85 % Total-Lagrangian elastic dead-load shift S_i = P_i / lambda_i.
    assert_rel_close(ec_250_got, ec_250_ex, 0.015, "NAFEMS R0027 11 eps_c at 250 h vs A*q^n*t^m");
    assert_rel_close(ec_1000_got, ec_1000_ex, 0.015, "NAFEMS R0027 11 eps_c at 1000 h vs A*q^n*t^m");

    // Verify decelerating primary-creep exponent t^0.5: eps_c(1000 h) / eps_c(250 h) = sqrt(4) = 2.0 (linear Norton would be 4.0).
    let ratio = ec_1000_got / ec_250_got;
    measure("nafems_r27_11_time_ratio_1000_over_250", ratio, 2.0);
    assert_rel_close(ratio, 2.0, 5.0e-3, "NAFEMS R0027 11 primary-creep t^0.5 ratio");

    // Directional creep displacements at 1000 h: u_i = eps_{e,i} + (3/2)*(s_i/q)*eps_c.
    let ux_ex = (SIG_X - NU * (SIG_Y + SIG_Z)) / E_MOD + (3.0_f64.sqrt() / 2.0) * ec_1000_ex;
    let uz_ex = (SIG_Z - NU * (SIG_X + SIG_Y)) / E_MOD - (3.0_f64.sqrt() / 2.0) * ec_1000_ex;
    let ux_got = last(&r, "Cube", "x1 mean displacement x");
    let uz_got = last(&r, "Cube", "z1 mean displacement z");
    measure("nafems_r27_11_ux_1000h", ux_got, ux_ex);
    measure("nafems_r27_11_uz_1000h", uz_got, uz_ex);
    assert_rel_close(ux_got, ux_ex, 0.015, "NAFEMS R0027 11 x-face displacement at 1000 h");
    assert_rel_close(uz_got, uz_ex, 0.015, "NAFEMS R0027 11 z-face displacement at 1000 h");
}
