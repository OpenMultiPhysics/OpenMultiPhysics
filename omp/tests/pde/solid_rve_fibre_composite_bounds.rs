//! Periodic voxel RVE homogenization of a unidirectional glass/epoxy composite (square fibre array,
//! v_f ≈ 0.5) and of a two-phase laminate.
//!
//! Fibre RVE (24³ voxels, phase of the voxel centre; Voigt-mixed composite voxels over-stiffen this
//! 20:1 contrast by ~20 % at 16³ and are not used): E_f = 72 GPa, ν_f = 0.22, k_f = 1.0 W/(m·K);
//! E_m = 3.5 GPa, ν_m = 0.35, k_m = 0.2 W/(m·K). Checks against micromechanics:
//! * E1 within 1 % of the rule of mixtures (Hill 1964: the exact value exceeds it by O(Δν²)),
//! * E2 between the Reuss and Voigt bounds, above Mori–Tanaka (for aligned cylinders in a softer
//!   matrix MT coincides with the Hashin–Shtrikman lower bound of the transverse bulk modulus and is a
//!   lower estimate of E2) and within 6.5 % of Halpin–Tsai (ξ = 2, calibrated on square/hexagonal
//!   array elasticity solutions),
//! * axial conductivity equal to the rule of mixtures (exact for composite voxels) and transverse
//!   conductivity within 3 % of Rayleigh's square-array formula.
//! Laminate RVE (8³ voxels, layers normal to z): effective stiffness equal to the exact layered
//! (Backus) average and conductivities equal to the parallel / series rules of mixtures to 1e-8.
//! (Observed in the test run: v_f = 0.493, E1 +0.067 %, E2 = 11.83 GPa: +4.3 % vs Halpin–Tsai, +32 % vs MT; k_T +1.8 %
//! vs Rayleigh; mesh study E2 = 12.66 / 11.62 / 11.83 / 12.23 GPa at 8³ / 16³ / 24³ / 32³ follows the
//! voxel volume fraction 0.500 / 0.484 / 0.493 / 0.512.)

use crate::common::assert_abs_below;
use omp::pde::solid::mat::{engineering_constants, iso3d};
use omp::pde::solid::micromech::{
    eshelby_spheroid, halpin_tsai, inverse_rule_of_mixtures, layered_stiffness, mori_tanaka, rayleigh_square_array,
    rule_of_mixtures,
};
use omp::pde::solid::rve::VoxelRve;

#[test]
fn solid_rve_fibre_composite_bounds() {
    let (ef, nuf, kf) = (72.0e9f64, 0.22f64, 1.0f64);
    let (em, num, km) = (3.5e9f64, 0.35f64, 0.2f64);
    let (cf, cm) = (iso3d(ef, nuf), iso3d(em, num));
    let size = 1.0e-5;
    let r = (0.5 / std::f64::consts::PI).sqrt() * size;
    let rve = VoxelRve::from_indicator(24, size, 1, &|x| (x[1] - 0.5 * size).hypot(x[2] - 0.5 * size) < r);
    let res = rve.homogenize(&cm, &cf, km, kf).unwrap();
    let vf = res.vf;
    let eng = engineering_constants(&res.c).unwrap();
    let e1_rom = rule_of_mixtures(ef, em, vf);
    let mt = engineering_constants(&mori_tanaka(&cm, &cf, vf, &eshelby_spheroid(num, 1.0e6)).unwrap()).unwrap();
    let e2_ht = halpin_tsai(ef, em, vf, 2.0);
    let (e2_reuss, e2_voigt) = (inverse_rule_of_mixtures(ef, em, vf), rule_of_mixtures(ef, em, vf));
    let kt_ray = rayleigh_square_array(km, kf, vf);
    println!(
        "v_f = {vf:.4}, {} DOFs: E1 = {:.4e} (ROM {:.4e}, {:+.2} %), E2 = {:.4e} (MT {:.4e} {:+.1} %, HT {:.4e} {:+.1} %, Reuss {:.3e}, Voigt {:.3e}), G12 = {:.4e} (MT {:.4e}), ν12 = {:.4} (MT {:.4})",
        res.n_dof,
        eng.e[0],
        e1_rom,
        100.0 * (eng.e[0] / e1_rom - 1.0),
        eng.e[1],
        mt.e[1],
        100.0 * (eng.e[1] / mt.e[1] - 1.0),
        e2_ht,
        100.0 * (eng.e[1] / e2_ht - 1.0),
        e2_reuss,
        e2_voigt,
        eng.g[2],
        mt.g[2],
        eng.nu12,
        mt.nu12
    );
    println!(
        "k_axial = {:.5} (ROM {:.5}), k_T = {:.5} (Rayleigh {kt_ray:.5}, {:+.2} %)",
        res.k[0][0],
        rule_of_mixtures(kf, km, vf),
        res.k[1][1],
        100.0 * (res.k[1][1] / kt_ray - 1.0)
    );
    crate::common::measure("e2_vs_halpin_tsai", eng.e[1], e2_ht);
    crate::common::measure("e2_vs_mori_tanaka", eng.e[1], mt.e[1]);
    crate::common::measure("e1_vs_rule_of_mixtures", eng.e[0], e1_rom);
    crate::common::measure("kt_vs_rayleigh", res.k[1][1], kt_ray);
    assert_abs_below(vf, 0.5, 0.01, "vf");
    assert_abs_below(eng.e[0] / e1_rom, 1.0, 2e-3, "E1 vs rule of mixtures");
    assert!(eng.e[1] > e2_reuss && eng.e[1] < e2_voigt, "E2 bounds");
    assert!(eng.e[1] > mt.e[1] && (eng.e[1] / e2_ht - 1.0).abs() < 0.065, "E2 vs MT / HT");
    assert!((eng.e[1] - eng.e[2]).abs() < 1e-6 * eng.e[1], "square-array symmetry E2 = E3");
    assert_abs_below(res.k[0][0] / rule_of_mixtures(kf, km, vf), 1.0, 1e-8, "axial conductivity");
    assert_abs_below(res.k[1][1] / kt_ray, 1.0, 0.03, "transverse conductivity");

    // laminate: phase 1 for z < size/2, exact layered average
    let lam = VoxelRve::from_indicator(8, size, 1, &|x| x[2] < 0.5 * size);
    let rl = lam.homogenize(&cm, &cf, km, kf).unwrap();
    let exact = layered_stiffness(&[cm, cf], &[0.5, 0.5], 2).unwrap();
    let mut err = 0.0f64;
    for i in 0..6 {
        for j in 0..6 {
            err = err.max((rl.c[i][j] - exact[i][j]).abs() / exact[0][0]);
        }
    }
    println!("laminate: max |C_FE − C_exact| / C11 = {err:.2e}, k_x = {:.5}, k_z = {:.5}", rl.k[0][0], rl.k[2][2]);
    assert!(err < 1e-8, "laminate stiffness");
    assert_abs_below(
        rl.k[0][0] / rule_of_mixtures(kf, km, 0.5),
        1.0,
        1e-8,
        "axial conductivity vs rule of mixtures (vf 0.5)",
    );
    assert_abs_below(
        rl.k[2][2] / inverse_rule_of_mixtures(kf, km, 0.5),
        1.0,
        1e-8,
        "transverse conductivity vs inverse rule of mixtures",
    );
}


// Merged from pde/solid_component_rve_fibre_composite.rs
mod merged_solid_component_rve_fibre_composite {
    // End-to-end run of the `solid_rve_fibre_composite` example (component `solid_rve`, Static): a
    // glass/epoxy square fibre array (v_f = 0.5) on a 20³ voxel cell, periodic voxel finite-element
    // homogenization of the stiffness (six load cases) and the conductivity (three), one material per
    // voxel.
    //
    // Expected (observed in the test run; voxel v_f = 0.520): E1 within 0.06 % of the rule of
    // mixtures (exact for aligned fibres up to the Poisson mismatch), k11 equal to the rule of mixtures
    // (parallel conduction, exact), E2 +4.8 % over Halpin-Tsai (ξ = 2, an estimate) and k22 +1.2 % over
    // Rayleigh's square-array formula; transverse isotropy C22 = C33, C55 = C66. Asserted: E1 0.2 %,
    // k11 1e-9, E2 7.5 % (observed +4.85 %), k22 2 % (observed +1.17 %), symmetry 1e-9.

    use crate::common::assert_abs_below;
    use crate::common::run_case;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn solid_component_rve_fibre_composite() {
        let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_rve_fibre_composite").expect("example");
        let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
        assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
        let m = |name: &str| -> f64 {
            r.metrics.iter().find(|x| x.0 == "Glass-epoxy RVE" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
        };
        let (d1, d2, dk) = (
            m("E1 deviation from the rule of mixtures"),
            m("E2 deviation from Halpin-Tsai"),
            m("k22 deviation from Rayleigh"),
        );
        println!("v_f {:.3}: E1 {d1:+.2e}, E2 {d2:+.3}, k22 {dk:+.3}", m("volume fraction (voxels)"));
        crate::common::measure("e1_dev_rule_of_mixtures", d1, 0.0);
        crate::common::measure("e2_dev_halpin_tsai", d2, 0.0);
        crate::common::measure("k22_dev_rayleigh", dk, 0.0);
        assert!(d1.abs() < 2e-3 && d2.abs() < 0.075 && dk.abs() < 0.02);
        assert_abs_below(m("k11") / m("k11 rule of mixtures"), 1.0, 1e-9, "k11 vs k11 rule of mixtures");
        assert!((m("C22") / m("C33") - 1.0).abs() < 1e-9 && (m("C55") / m("C66") - 1.0).abs() < 1e-9);
        assert!(
            r.pde_fields.iter().any(|x| x.comp == "Glass-epoxy RVE" && x.field == "inclusion phase (mid section)")
        );
    }
}
