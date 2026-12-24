//! Short-fibre micromechanics: Mori–Tanaka, Advani–Tucker orientation averaging and the Folgar–Tucker
//! / Jeffery orientation dynamics.
//!
//! * Mori–Tanaka with spherical inclusions equals the Hashin–Shtrikman lower bound (stiff inclusions
//!   in a soft matrix; Weng 1984, Int. J. Eng. Sci. 22, 845) for K and G, to round-off.
//! * Orientation averaging (Advani & Tucker 1987): perfect alignment a = e1e1 with the quadratic closure
//!   returns the unit-cell stiffness; 3D random a = I/3 with the linear closure (exact for isotropy)
//!   returns an isotropic tensor whose moduli lie between the aligned E2 and E1; planar random
//!   a = diag(½, ½, 0) gives in-plane isotropy (C11 = C22, C66 = (C11 − C12)/2) with any closure.
//! * Aspect-ratio trend: the aligned E1 grows monotonically from the sphere value to the
//!   continuous-fibre (rule-of-mixtures-like) value.
//! * Folgar–Tucker with C_I = 0 and the quadratic closure (exact for a = pp) reproduces Jeffery's orbit
//!   of a single fibre in simple shear, tan φ = r⁻¹ tan(ψ0 − γ̇ r t/(r² + 1)) (Jeffery 1922), and with
//!   C_I > 0 the trace of a stays 1 while the flow-direction component grows.

use crate::common::assert_abs_below;
use omp::pde::solid::mat::{engineering_constants, iso3d};
use omp::pde::solid::micromech::{
    Closure, closure, eshelby_spheroid, folgar_tucker, hashin_shtrikman, kg_from_enu, mori_tanaka, orientation_average,
    short_fibre_stiffness,
};

#[test]
fn solid_short_fibre_mori_tanaka_orientation() {
    let (em, num, ef, nuf, vf) = (2.5e9f64, 0.38f64, 72.0e9f64, 0.22f64, 0.2f64);
    let (cm, cf) = (iso3d(em, num), iso3d(ef, nuf));
    // MT spheres = HS lower bound
    let c_sph = mori_tanaka(&cm, &cf, vf, &eshelby_spheroid(num, 1.0)).unwrap();
    let (k_mt, g_mt) = ((c_sph[0][0] + 2.0 * c_sph[0][1]) / 3.0, c_sph[3][3]);
    let (km, gm) = kg_from_enu(em, num);
    let (kf, gf) = kg_from_enu(ef, nuf);
    let ((kl, gl), _) = hashin_shtrikman(km, gm, 1.0 - vf, kf, gf);
    println!("MT spheres K = {k_mt:.6e} (HS⁻ {kl:.6e}), G = {g_mt:.6e} (HS⁻ {gl:.6e})");
    assert!((k_mt / kl - 1.0).abs() < 1e-10 && (g_mt / gl - 1.0).abs() < 1e-10);

    // aligned unit cell, aspect ratio 20
    let ud = mori_tanaka(&cm, &cf, vf, &eshelby_spheroid(num, 20.0)).unwrap();
    let e_ud = engineering_constants(&ud).unwrap();
    let a_al = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    let c_al = orientation_average(&ud, &a_al, &closure(&a_al, Closure::Quadratic));
    let err = (0..6)
        .flat_map(|i| (0..6).map(move |j| (i, j)))
        .map(|(i, j)| (c_al[i][j] - ud[i][j]).abs())
        .fold(0.0f64, f64::max);
    assert!(err < 1e-8 * ud[0][0], "aligned average {err}");
    let a_iso = [[1.0 / 3.0, 0.0, 0.0], [0.0, 1.0 / 3.0, 0.0], [0.0, 0.0, 1.0 / 3.0]];
    let c_iso = orientation_average(&ud, &a_iso, &closure(&a_iso, Closure::Linear));
    let e_iso = engineering_constants(&c_iso).unwrap();
    println!("UD E1 = {:.4e}, E2 = {:.4e}; random 3D E = {:.4e}", e_ud.e[0], e_ud.e[1], e_iso.e[0]);
    assert!(
        (c_iso[0][0] - c_iso[1][1]).abs() < 1e-8 * c_iso[0][0]
            && (c_iso[0][0] - c_iso[0][1] - 2.0 * c_iso[3][3]).abs() < 1e-8 * c_iso[0][0]
    );
    assert!(e_iso.e[0] > e_ud.e[1] && e_iso.e[0] < e_ud.e[0]);
    let a_pl = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]];
    let c_pl = short_fibre_stiffness(em, num, ef, nuf, vf, 20.0, &a_pl, Closure::Hybrid).unwrap();
    assert!(
        (c_pl[0][0] - c_pl[1][1]).abs() < 1e-8 * c_pl[0][0]
            && (c_pl[5][5] - 0.5 * (c_pl[0][0] - c_pl[0][1])).abs() < 1e-8 * c_pl[0][0]
    );
    let mut prev = 0.0f64;
    for ar in [1.0, 2.0, 5.0, 10.0, 50.0, 1000.0] {
        let e1 = engineering_constants(&mori_tanaka(&cm, &cf, vf, &eshelby_spheroid(num, ar)).unwrap()).unwrap().e[0];
        assert!(e1 > prev, "E1 must grow with the aspect ratio");
        prev = e1;
    }

    // Jeffery orbit: r = 5, γ̇ = 1, start along y (ψ0 = π/2)
    let r = 5.0f64;
    let l = [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    let a0 = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
    let t = 3.0f64;
    let a = folgar_tucker(&a0, &l, 0.0, r, Closure::Quadratic, t, 3000);
    let psi = std::f64::consts::FRAC_PI_2 - r * t / (r * r + 1.0);
    let phi = (psi.tan() / r).atan();
    let a11 = phi.cos().powi(2);
    println!("Jeffery: a11 = {:.10} (analytic {a11:.10})", a[0][0]);
    assert_abs_below(a[0][0], a11, 1e-7, "a[0][0] vs a11");
    // Folgar–Tucker with rotary diffusion from the isotropic state
    let a = folgar_tucker(&a_iso, &l, 0.01, 20.0, Closure::Hybrid, 50.0, 5000);
    let tr = a[0][0] + a[1][1] + a[2][2];
    println!(
        "Folgar–Tucker C_I = 0.01: a11 = {:.4}, a22 = {:.4}, a33 = {:.4}, trace = {tr:.12}",
        a[0][0], a[1][1], a[2][2]
    );
    assert!((tr - 1.0).abs() < 1e-10 && a[0][0] > 0.6 && (a[0][1] - a[1][0]).abs() < 1e-12);
}
