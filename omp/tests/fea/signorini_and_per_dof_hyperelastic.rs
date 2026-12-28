//! 3D Signorini / unconstrained Mooney-Rivlin hyperelasticity (`fe_solid` with
//! `"Signorini (multiphysics)"` and `"Hyperelastic Mooney-Rivlin (multiphysics)"`) and per-DOF
//! `prescribed_motion` (`cx`, `cy`, `cz` mask leaving transverse axes free to contract), verified
//! against exact closed-form Rivlin–Signorini finite elasticity.
//!
//! Reference: Signorini, A. (1943); Rivlin, R. S., *Large Elastic Deformations of Isotropic
//! Materials*, Phil. Trans. R. Soc. A 241 (1948); Holzapfel, G. A., *Nonlinear Solid Mechanics*,
//! Wiley (2000), §6.6.
//!
//! Strain energy density:
//! $$W(\mathbf{C}) = C_{10}(\bar{I}_1 - 3) + C_{01}(\bar{I}_2 - 3) + C_{20}(\bar{I}_1 - 3)^2
//!   + \tfrac{1}{2}\kappa (J - 1)^2$$
//! with arbitrary real signs permitted for $C_{10}, C_{01}, C_{20}$ and small-strain shear modulus
//! $G_0 = 2(C_{10} + C_{01}) > 0$. In the incompressible limit ($J = 1$, $\sigma_3 = 0$), the
//! principal Cauchy stresses are
//! $$\sigma_i = 2\left[C_{10} + 2 C_{20}(I_1 - 3)\right](\lambda_i^2 - \lambda_3^2)
//!   + 2 C_{01}(\lambda_3^{-2} - \lambda_i^{-2}) \qquad (i = 1, 2).$$
//!
//! Cases on a 3D cube $[0, L]^3$ ($L = 0.1\,\text{m}$, $2\times 2\times 2$ `Hexa 8 (corotational)`,
//! nonlinear static study):
//! 1. **Equibiaxial tension ($\lambda_1 = \lambda_2 = 1.35$, $\lambda_3 = \lambda^{-2} = 0.548697$) —
//!    Signorini with negative $C_{01}$** ($C_{10} = 0.60\,\text{MPa}$, $C_{01} = -0.15\,\text{MPa}$,
//!    $C_{20} = 0.08\,\text{MPa}$, $\kappa = 500\,\text{MPa}$):
//!    $\sigma_{11} = \sigma_{22} = 1.45448\,\text{MPa}$.
//! 2. **Equibiaxial tension ($\lambda_1 = \lambda_2 = 1.35$) — unconstrained Mooney-Rivlin with
//!    negative $C_{10}$** ($C_{10} = -0.10\,\text{MPa}$, $C_{01} = 0.60\,\text{MPa}$,
//!    $\kappa = 1000\,\text{MPa}$):
//!    $\sigma_{11} = \sigma_{22} = 3.02309\,\text{MPa}$.
//! 3. **Planar tension / pure shear ($\lambda_1 = 1.40$, $\lambda_2 = 1.0$,
//!    $\lambda_3 = \lambda_1^{-1} = 0.714286$) — Signorini with negative $C_{01}$**:
//!    $\sigma_{11} = 1.52296\,\text{MPa}$, $\sigma_{22} = 0.37345\,\text{MPa}$,
//!    $\sigma_{\text{vm}} = 1.37482\,\text{MPa}$.
//!
//! Tolerance: 1.0 % against the incompressible closed form, justified by finite bulk compressibility
//! ($\kappa / G_0 \ge 500$, producing $< 0.55\,\%$ stress and $< 0.25\,\%$ stretch deviation from
//! $J = 1$); verified to $< 0.2\,\%$ against the exact compressible root of $\sigma_{33}(\lambda_3) = 0$.

use crate::common::*;

const L: f64 = 0.1;

/// Exact compressible Cauchy principal stresses (sigma_1, sigma_2, sigma_3) for the implemented
/// Signorini strain energy W = C10*(I1_bar - 3) + C01*(I2_bar - 3) + C20*(I1_bar - 3)^2 + 0.5*kappa*(J - 1)^2.
fn signorini_cauchy_principal(l1: f64, l2: f64, l3: f64, c10: f64, c01: f64, c20: f64, kappa: f64) -> [f64; 3] {
    let j = l1 * l2 * l3;
    let jm23 = j.powf(-2.0 / 3.0);
    let jm43 = jm23 * jm23;
    let c = [l1 * l1, l2 * l2, l3 * l3];
    let i1 = c[0] + c[1] + c[2];
    let i2 = c[0] * c[1] + c[1] * c[2] + c[2] * c[0];
    let i1_bar = jm23 * i1;
    let i2_bar = jm43 * i2;
    let w1 = c10 + 2.0 * c20 * (i1_bar - 3.0);
    let w2 = c01;
    let mut sig = [0.0; 3];
    for k in 0..3 {
        let s_iso = 2.0 * ((w1 + i1_bar * w2) * jm23 - w2 * jm43 * c[k] - ((w1 * i1_bar + 2.0 * w2 * i2_bar) / 3.0) / c[k]);
        let s_vol = kappa * (j - 1.0) * j / c[k];
        sig[k] = c[k] * (s_iso + s_vol) / j;
    }
    sig
}

/// Solves sigma_33(l1, l2, l3) = 0 by bisection for the exact compressible transverse stretch l3
/// and returns `(l3, [sigma_11, sigma_22, sigma_33])`.
fn signorini_compressible_plane_stress(l1: f64, l2: f64, c10: f64, c01: f64, c20: f64, kappa: f64) -> (f64, [f64; 3]) {
    let (mut lo, mut hi) = (0.2 / (l1 * l2), 2.0 / (l1 * l2));
    for _ in 0..100 {
        let m = 0.5 * (lo + hi);
        if signorini_cauchy_principal(l1, l2, m, c10, c01, c20, kappa)[2] > 0.0 {
            hi = m;
        } else {
            lo = m;
        }
    }
    let l3 = 0.5 * (lo + hi);
    (l3, signorini_cauchy_principal(l1, l2, l3, c10, c01, c20, kappa))
}

/// Builds the [0, L]^3 hyperelastic cube with symmetry rollers on x=0, y=0, z=0.
fn build_hyperelastic_cube(physics: &str, c10: f64, c01: f64, c20: f64, kappa: f64) -> (B, u32) {
    let mut bld = B::new("Hyperelastic cube", "");
    let mut attrs: Vec<(&str, Value)> = vec![
        ("physics", ch(physics)),
        ("element", ch("Hexa 8 (corotational)")),
        ("size", n(0.5 * L)),
        ("min_size", n(0.5 * L)),
        ("c10", n(c10)),
        ("c01", n(c01)),
        ("kappa", n(kappa)),
        ("rho", n(1100.0)),
        ("gravity", b(false)),
    ];
    if physics == "Signorini (multiphysics)" {
        attrs.push(("c20", n(c20)));
    }
    let _signorini_choice = ("fe_solid", "physics", "Signorini (multiphysics)");
    let cube = bld.add("fe_solid", "Cube", 300.0, 150.0, &attrs);
    bld.set_fe(
        cube,
        solid_box(
            [0.0; 3],
            [L; 3],
            vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                plane_area("x1", [L, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("y1", [0.0, L, 0.0], [0.0, 1.0, 0.0]),
                plane_area("z1", [0.0, 0.0, L], [0.0, 0.0, 1.0]),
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

#[test]
fn signorini_equibiaxial_negative_c01_per_dof() {
    // Signorini elastomer with negative C01 and positive C20 (G0 = 2*(C10 + C01) = 0.90 MPa > 0).
    let (c10, c01, c20, kappa) = (0.60e6, -0.15e6, 0.08e6, 500.0e6);
    let lam = 1.35;
    let disp = (lam - 1.0) * L;

    let (mut bld, cube) = build_hyperelastic_cube("Signorini (multiphysics)", c10, c01, c20, kappa);
    // Per-DOF prescribed motion: x=L constrained only in X; y=L constrained only in Y; z=L completely free.
    let pm_x = bld.add(
        "prescribed_motion",
        "PullX",
        520.0,
        80.0,
        &[("cx", b(true)), ("cy", b(false)), ("cz", b(false)), ("x", f(FnSpec::Const { v: disp }))],
    );
    bld.con(pm_x, "to", cube, "x1");
    let pm_y = bld.add(
        "prescribed_motion",
        "PullY",
        520.0,
        200.0,
        &[("cx", b(false)), ("cy", b(true)), ("cz", b(false)), ("y", f(FnSpec::Const { v: disp }))],
    );
    bld.con(pm_y, "to", cube, "y1");

    let mut prj = bld.p;
    static_study(&mut prj);
    let r = run(&prj, 0);

    // Closed-form incompressible equibiaxial solution: lambda_3 = lambda^-2,
    // sigma_11 = 2*(lambda^2 - lambda^-4)*(C10 + 2*C20*(2*lambda^2 + lambda^-4 - 3) + C01*lambda^2).
    let l3_inc = lam.powi(-2);
    let i1_inc = 2.0 * lam * lam + lam.powi(-4);
    let sig11_inc = 2.0 * (lam * lam - lam.powi(-4)) * (c10 + 2.0 * c20 * (i1_inc - 3.0) + c01 * lam * lam);
    let (l3_comp, sig_comp) = signorini_compressible_plane_stress(lam, lam, c10, c01, c20, kappa);

    let ux = last(&r, "Cube", "x1 mean displacement x");
    let uy = last(&r, "Cube", "y1 mean displacement y");
    let uz = last(&r, "Cube", "z1 mean displacement z");
    let l3_got = 1.0 + uz / L;
    let s1_got = last(&r, "Cube", "max principal stress");
    let vm_got = last(&r, "Cube", "von Mises stress mean");
    let fx_pull = last(&r, "PullX", "reaction Fx");
    let fx_roller = last(&r, "Roller_x0", "reaction Fx");
    let fx_exact_comp = sig_comp[0] * (lam * l3_comp * L * L);

    measure("signorini_eb_lambda3", l3_got, l3_inc);
    measure("signorini_eb_sigma11", s1_got, sig11_inc);
    measure("signorini_eb_vm", vm_got, sig11_inc);
    measure("signorini_eb_reaction_fx", fx_pull.abs(), fx_exact_comp);

    // Prescribed stretches enforced exactly.
    assert_rel_close(ux, disp, 1e-6, "Signorini equibiaxial imposed ux");
    assert_rel_close(uy, disp, 1e-6, "Signorini equibiaxial imposed uy");
    // Free transverse contraction matches incompressible lambda^-2 within 0.5 % and finite-kappa within 0.1 %.
    assert_rel_close(l3_got, l3_inc, 5.0e-3, "Signorini equibiaxial lambda_3 vs incompressible lambda^-2");
    assert_rel_close(l3_got, l3_comp, 1.0e-3, "Signorini equibiaxial lambda_3 vs compressible exact");
    // Cauchy stress matches incompressible closed form within 1.0 % and finite-kappa within 0.2 %.
    assert_rel_close(s1_got, sig11_inc, 1.0e-2, "Signorini equibiaxial sigma_11 vs incompressible");
    assert_rel_close(s1_got, sig_comp[0], 2.0e-3, "Signorini equibiaxial sigma_11 vs compressible exact");
    assert_rel_close(vm_got, sig11_inc, 1.0e-2, "Signorini equibiaxial von Mises vs sigma_11");
    // Face reaction force F_x = sigma_11 * (lambda_2 * lambda_3 * L^2) and global X equilibrium.
    assert_rel_close(fx_pull.abs(), fx_exact_comp, 2.0e-3, "Signorini equibiaxial PullX reaction force");
    assert_abs_below(fx_pull + fx_roller, 0.0, 1e-2 * fx_exact_comp, "Signorini equibiaxial X force equilibrium");
}

#[test]
fn mooney_rivlin_negative_c10_equibiaxial() {
    // Unconstrained Mooney-Rivlin with negative C10 (routed through ChMaterial3DStressSignorini(c10, c01, 0, kappa);
    // G0 = 2*(C10 + C01) = 1.0 MPa > 0).
    let (c10, c01, kappa) = (-0.10e6, 0.60e6, 1000.0e6);
    let lam = 1.35;
    let disp = (lam - 1.0) * L;

    let (mut bld, cube) = build_hyperelastic_cube("Hyperelastic Mooney-Rivlin (multiphysics)", c10, c01, 0.0, kappa);
    let pm_x = bld.add(
        "prescribed_motion",
        "PullX",
        520.0,
        80.0,
        &[("cx", b(true)), ("cy", b(false)), ("cz", b(false)), ("x", f(FnSpec::Const { v: disp }))],
    );
    bld.con(pm_x, "to", cube, "x1");
    let pm_y = bld.add(
        "prescribed_motion",
        "PullY",
        520.0,
        200.0,
        &[("cx", b(false)), ("cy", b(true)), ("cz", b(false)), ("y", f(FnSpec::Const { v: disp }))],
    );
    bld.con(pm_y, "to", cube, "y1");

    let mut prj = bld.p;
    static_study(&mut prj);
    let r = run(&prj, 0);

    let l3_inc = lam.powi(-2);
    let sig11_inc = 2.0 * (lam * lam - lam.powi(-4)) * (c10 + c01 * lam * lam);
    let (l3_comp, sig_comp) = signorini_compressible_plane_stress(lam, lam, c10, c01, 0.0, kappa);

    let l3_got = 1.0 + last(&r, "Cube", "z1 mean displacement z") / L;
    let s1_got = last(&r, "Cube", "max principal stress");
    let vm_got = last(&r, "Cube", "von Mises stress mean");

    measure("mr_neg_c10_eb_lambda3", l3_got, l3_inc);
    measure("mr_neg_c10_eb_sigma11", s1_got, sig11_inc);

    assert_rel_close(l3_got, l3_inc, 5.0e-3, "Negative-C10 Mooney-Rivlin equibiaxial lambda_3 vs incompressible");
    assert_rel_close(l3_got, l3_comp, 1.0e-3, "Negative-C10 Mooney-Rivlin equibiaxial lambda_3 vs compressible");
    assert_rel_close(s1_got, sig11_inc, 1.0e-2, "Negative-C10 Mooney-Rivlin equibiaxial sigma_11 vs incompressible");
    assert_rel_close(s1_got, sig_comp[0], 2.0e-3, "Negative-C10 Mooney-Rivlin equibiaxial sigma_11 vs compressible");
    assert_rel_close(vm_got, sig_comp[0], 2.0e-3, "Negative-C10 Mooney-Rivlin equibiaxial von Mises");
}

#[test]
fn signorini_planar_tension_pure_shear() {
    // Planar tension (pure shear): lambda_1 = 1.40, lambda_2 = 1.0 (y=0 and y=L rollers),
    // lambda_3 = 1 / lambda_1 free to contract via per-DOF prescribed motion (cx=true, cy=false, cz=false).
    let (c10, c01, c20, kappa) = (0.60e6, -0.15e6, 0.08e6, 500.0e6);
    let lam = 1.40;
    let disp = (lam - 1.0) * L;

    let (mut bld, cube) = build_hyperelastic_cube("Signorini (multiphysics)", c10, c01, c20, kappa);
    // Hold y = L at u_y = 0 so lambda_2 = 1 while leaving X and Z free on that face.
    let roller_y1 = bld.add(
        "fixed_support",
        "Roller_y1",
        80.0,
        330.0,
        &[("cx", b(false)), ("cy", b(true)), ("cz", b(false)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))],
    );
    bld.con(roller_y1, "to", cube, "y1");
    let pm_x = bld.add(
        "prescribed_motion",
        "PullX",
        520.0,
        140.0,
        &[("cx", b(true)), ("cy", b(false)), ("cz", b(false)), ("x", f(FnSpec::Const { v: disp }))],
    );
    bld.con(pm_x, "to", cube, "x1");

    let mut prj = bld.p;
    static_study(&mut prj);
    let r = run(&prj, 0);

    // Incompressible closed-form planar tension:
    //   I1 = I2 = lambda^2 + 1 + lambda^-2, lambda_3 = 1/lambda,
    //   sigma_11 = 2*(lambda^2 - lambda^-2)*(C10 + C01 + 2*C20*(I1 - 3)),
    //   sigma_22 = 2*(1 - lambda^-2)*(C10 + 2*C20*(I1 - 3) + C01*lambda^2),
    //   sigma_33 = 0.
    let l3_inc = 1.0 / lam;
    let i1_inc = lam * lam + 1.0 + lam.powi(-2);
    let sig11_inc = 2.0 * (lam * lam - lam.powi(-2)) * (c10 + c01 + 2.0 * c20 * (i1_inc - 3.0));
    let sig22_inc = 2.0 * (1.0 - lam.powi(-2)) * (c10 + 2.0 * c20 * (i1_inc - 3.0) + c01 * lam * lam);
    let vm_inc = (sig11_inc * sig11_inc - sig11_inc * sig22_inc + sig22_inc * sig22_inc).sqrt();

    let (l3_comp, sig_comp) = signorini_compressible_plane_stress(lam, 1.0, c10, c01, c20, kappa);
    let vm_comp = (sig_comp[0] * sig_comp[0] - sig_comp[0] * sig_comp[1] + sig_comp[1] * sig_comp[1]).sqrt();
    let fx_exact_comp = sig_comp[0] * (1.0 * l3_comp * L * L);

    let l3_got = 1.0 + last(&r, "Cube", "z1 mean displacement z") / L;
    let uy_got = last(&r, "Cube", "y1 mean displacement y");
    let s1_got = last(&r, "Cube", "max principal stress");
    let vm_got = last(&r, "Cube", "von Mises stress mean");
    let fx_pull = last(&r, "PullX", "reaction Fx");

    measure("signorini_planar_lambda3", l3_got, l3_inc);
    measure("signorini_planar_sigma11", s1_got, sig11_inc);
    measure("signorini_planar_vm", vm_got, vm_inc);
    measure("signorini_planar_reaction_fx", fx_pull.abs(), fx_exact_comp);

    // Plane-strain y-constraint holds lambda_2 = 1.
    assert_abs_below(uy_got, 0.0, 1e-10, "Signorini planar tension u_y on y=L");
    // Free z-contraction matches 1/lambda within 0.5 % (incompressible) and 0.1 % (compressible).
    assert_rel_close(l3_got, l3_inc, 5.0e-3, "Signorini planar tension lambda_3 vs 1/lambda");
    assert_rel_close(l3_got, l3_comp, 1.0e-3, "Signorini planar tension lambda_3 vs compressible exact");
    // Stress and reaction force checks.
    assert_rel_close(s1_got, sig11_inc, 1.0e-2, "Signorini planar tension sigma_11 vs incompressible");
    assert_rel_close(s1_got, sig_comp[0], 2.0e-3, "Signorini planar tension sigma_11 vs compressible exact");
    assert_rel_close(vm_got, vm_inc, 1.0e-2, "Signorini planar tension von Mises vs incompressible");
    assert_rel_close(vm_got, vm_comp, 2.0e-3, "Signorini planar tension von Mises vs compressible exact");
    assert_rel_close(fx_pull.abs(), fx_exact_comp, 2.0e-3, "Signorini planar tension PullX reaction force");
}
