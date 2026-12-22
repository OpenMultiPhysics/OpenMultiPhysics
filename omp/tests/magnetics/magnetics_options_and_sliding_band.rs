//! Magnetics option and sliding-band validation:
//!
//! 1. **3D edge-element gauges (`Tree-cotree`, `Regularized`, `Tree-cotree + reg`)**:
//!    - Thick circular ring coil (`R = 60 mm`, `a = 20 mm`, `N = 100`, `I = 2 A`) in a `0.24 m`
//!      Dirichlet air box (`Tet4`, `mag_domain_3d`). Because the curl-curl solution `B = curl A`
//!      and magnetic energy `W = (1/2) int B . H dV` are gauge-invariant, `Tree-cotree`,
//!      `Regularized` (`eps_rel = 1e-6`), and `Tree-cotree + reg` must agree on center/axial `B_z`,
//!      stored energy `W`, and winding flux linkage `Psi = 2 W / I`.
//! 2. **Natural (Neumann) air boundary vs large domain**:
//!    - Same 3D ring coil solved with `air_bc = "Natural (Neumann)"` (`H x n = 0` on outer box)
//!      vs `air_bc = "Dirichlet (grounded)"` (`B . n = 0`) on a compact box (`0.24 m`) and on a
//!      larger box (`0.40 m`). Method of images (Jackson, *Classical Electrodynamics*, §5.5) shows
//!      Dirichlet walls compress axial flux (`B_dir < B_free`) while Neumann walls reinforce it
//!      (`B_nat > B_free`), and both approach the free-space Biot–Savart limit as box size grows.
//!    - Also verifies 2D `Kelvin far-field` open boundary on a compact `0.14 m` circle against a
//!      large `0.40 m` Dirichlet domain for a circular dipole / coil pair.
//! 3. **Permanent-magnet grades (`SmCo`, `Ferrite Y30`, `Alnico 5`)**:
//!    - 0D magnetic circuit (`mag_pm` + `mag_reluctance` + `mag_flux_probe` + `mag_ground`) with
//!      matched pole area `A_m = A_g = 4 cm^2`, magnet thickness `l_m = 10 mm`, air gap `g = 2 mm`.
//!      Exact reluctance balance: `B_g = B_r / (1 + mu_rec * g / l_m)` and
//!      `H_m = (B_g - B_r) / (mu_0 * mu_rec)` (Fitzgerald, Kingsley & Umans, *Electric Machinery*, §1.3).
//! 4. **Soft-magnetic core material presets**:
//!    - All 6 built-in `CORE_PRESETS` (`Non-oriented electrical steel (M19-class)`,
//!      `Non-oriented electrical steel (0.35 mm)`, `MnZn power ferrite`, `1018 Steel`,
//!      `Fe-49Co-2V alloy`, `Cast iron`) driven by a closed-loop `mag_mmf` at known `H = F / l_c`
//!      (one operating point each), matching `BhCurve::preset(name).b_of_h(H)` to `1e-7` and
//!      preserving physical saturation ordering (`Fe-49Co-2V > M19 > Cast iron > MnZn ferrite`).
//! 5. **Sliding-band cogging torque and open-circuit back-EMF (`omp::mag::sliding::SlidingModel2D`)**:
//!    - 4-pole (`2p = 4`), 6-slot (`Q_s = 6`) surface-PM machine with circular sliding-band mortar
//!      interface at `r_gap = 0.032 m` (`r_pm = 0.029 m`, `r_tooth = 0.036 m`, 7 mm mechanical gap):
//!      - **Cogging torque** at `I = 0`: periodic with fundamental cogging period
//!        `theta_cog = 2 pi / LCM(Q_s, 2p) = pi / 6` (30°), non-zero ripple (`~0.026 N m` because the
//!        7 mm air gap attenuates the 12th cogging harmonic by `(0.029/0.036)^12 ≈ 0.074`),
//!        zero mean over one cogging period by conservation of magnetic energy (`∮ T_cog dθ = 0`),
//!        and consistent with `-dW/dθ`.
//!      - **Open-circuit back-EMF**: rotating at constant speed `omega_m = 100 rad/s` (`omega_e = 200 rad/s`)
//!        via `SlidingModel2D::step_transient`: terminal voltage equals `dψ/dt` (Faraday's law
//!        `e = -dψ/dt`), flux linkage `ψ(θ)` and back-EMF `e(t)` are zero-mean and dominated by the
//!        electrical fundamental `2*omega_m` with `|E_1| = omega_e |Ψ_1|`.

use crate::common::*;
use omp::fe::{ElemShape, Mesh};
use omp::mag::MU0;
use omp::mag::defs::{CORE_PRESETS, PM_GRADES};
use omp::circuit::engine::Coef;
use omp::mag::fem2d::{Bc2D, Fem2dModel, RegionProp2D, TransientExcitation, Winding2D};
use omp::mag::force::arkkio_torque_2d;
use omp::mag::link::MagInlineRegion;
use omp::mag::materials::{BhCurve, MagMaterial, PmSpec};
use omp::mag::sliding::{SlidingGeometry, SlidingInterface, SlidingModel2D};
use std::f64::consts::PI;

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics.iter().find(|m| m.0 == comp && m.1 == name).map(|m| m.2).unwrap_or_else(|| {
        panic!("metric {comp}:{name} missing; have {:?}", r.metrics.iter().map(|m| (&m.0, &m.1)).collect::<Vec<_>>())
    })
}

/// Exact free-space Biot–Savart on-axis `B_z(0, 0, z)` of a `J_phi ~ 1/r` circular torus.
fn torus_free_bz(r_maj: f64, a_min: f64, ni: f64, z: f64) -> f64 {
    let (nr, nt) = (8usize, 16usize);
    let mut pts = Vec::with_capacity(nr * nt);
    let mut w_sum = 0.0;
    for ir in 0..nr {
        let rho = a_min * ((ir as f64 + 0.5) / nr as f64).sqrt();
        for it in 0..nt {
            let th = (it as f64 + 0.5) * 2.0 * PI / nt as f64;
            let r = r_maj + rho * th.cos();
            let z0 = rho * th.sin();
            let w = 1.0 / r;
            pts.push((r, z0, w));
            w_sum += w;
        }
    }
    pts.iter()
        .map(|&(r, z0, w)| {
            let cur = ni * w / w_sum;
            MU0 * cur * r * r / (2.0 * (r * r + (z - z0).powi(2)).powf(1.5))
        })
        .sum()
}

/// The gauge and air-boundary rows are `(kind, key, option)`; the model receives exactly these.
fn ring_3d_model(box_l: f64, elem_size: f64, gauge: (&str, &str, &str), air_bc: (&str, &str, &str)) -> Project {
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
            vec![union(Shape::Box { center: [0.0; 3], size: [box_l; 3], rot: [0.0; 3] }), subtract(torus.clone())],
            None,
        ),
        region(1, "coil", "Copper", vec![union(torus)], Some(0.0)),
    ];
    let mut bld = B::new("ring_3d", "");
    let dom = bld.add(
        gauge.0,
        "Dom",
        200.0,
        100.0,
        &[
            ("solver", ch("Edge elements (H(curl) A-V)")),
            ("formulation", ch("Magnetostatic")),
            (gauge.1, ch(gauge.2)),
            ("elem", ch("Tet4")),
            ("size", n(elem_size)),
            (air_bc.1, ch(air_bc.2)),
            ("regions", Value::Text(serde_json::to_string(&regions).unwrap())),
        ],
    );
    let w = bld.add(
        "mag_winding",
        "Coil",
        400.0,
        50.0,
        &[
            ("region", Value::Text("coil".into())),
            ("coil_shape", ch("Region / Mesh")),
            ("center", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("turns", i(100)),
            ("i_src", f(FnSpec::Const { v: 2.0 })),
        ],
    );
    let centre =
        bld.add("mag_field_probe", "Centre", 400.0, 150.0, &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("Bz"))]);
    let axial =
        bld.add("mag_field_probe", "Axial", 400.0, 200.0, &[("pos", v3(0.0, 0.0, 0.05)), ("component", ch("Bz"))]);
    for c in [w, centre, axial] {
        bld.con(c, "domain", dom, "domain");
    }
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p
}

#[test]
fn mag_3d_tree_cotree_vs_regularized_gauge() {
    let r_tc = run(&ring_3d_model(0.24, 0.024, ("mag_domain_3d", "gauge", "Tree-cotree"), ("mag_domain_3d", "air_bc", "Dirichlet (grounded)")), 0);
    let r_reg = run(&ring_3d_model(0.24, 0.024, ("mag_domain_3d", "gauge", "Regularized"), ("mag_domain_3d", "air_bc", "Dirichlet (grounded)")), 0);
    let r_both = run(&ring_3d_model(0.24, 0.024, ("mag_domain_3d", "gauge", "Tree-cotree + reg"), ("mag_domain_3d", "air_bc", "Dirichlet (grounded)")), 0);

    let bz0_tc = last(&r_tc, "Centre", "Bz");
    let bza_tc = last(&r_tc, "Axial", "Bz");
    let w_tc = metric(&r_tc, "Dom", "stored energy");
    let psi_tc = last(&r_tc, "Coil", "flux linkage Ψ");

    let bz0_free = torus_free_bz(0.06, 0.02, 200.0, 0.0);
    assert!(bz0_tc > 0.7 * bz0_free && bz0_tc < bz0_free, "Dirichlet box centre Bz {bz0_tc:.5e} vs free {bz0_free:.5e}");
    assert_rel_close(w_tc, 0.5 * psi_tc * 2.0, 1e-3, "Tree-cotree W = 0.5 * Psi * I");

    for (tag, res) in [("Regularized", &r_reg), ("Tree-cotree + reg", &r_both)] {
        // eps_rel = 1e-6 mass regularization perturbs B and W by < 1e-3 relative to exact Tree-cotree.
        assert_rel_close(last(res, "Centre", "Bz"), bz0_tc, 2e-3, &format!("{tag} vs Tree-cotree centre Bz"));
        assert_rel_close(last(res, "Axial", "Bz"), bza_tc, 2e-3, &format!("{tag} vs Tree-cotree axial Bz"));
        assert_rel_close(metric(res, "Dom", "stored energy"), w_tc, 2e-3, &format!("{tag} vs Tree-cotree energy"));
        assert_rel_close(last(res, "Coil", "flux linkage Ψ"), psi_tc, 2e-3, &format!("{tag} vs Tree-cotree Psi"));
    }
}

#[test]
fn mag_natural_air_boundary_vs_large_domain() {
    // 1. 3D Edge elements: Natural (Neumann, H x n = 0) vs Dirichlet (B . n = 0) on compact (0.24 m)
    //    and larger (0.40 m) boxes against exact free-space Biot–Savart.
    let bz_free = torus_free_bz(0.06, 0.02, 200.0, 0.0);
    let r_dir_small = run(&ring_3d_model(0.24, 0.024, ("mag_domain_3d", "gauge", "Regularized"), ("mag_domain_3d", "air_bc", "Dirichlet (grounded)")), 0);
    let r_nat_small = run(&ring_3d_model(0.24, 0.024, ("mag_domain_3d", "gauge", "Regularized"), ("mag_domain_3d", "air_bc", "Natural (Neumann)")), 0);
    let r_dir_large = run(&ring_3d_model(0.40, 0.032, ("mag_domain_3d", "gauge", "Regularized"), ("mag_domain_3d", "air_bc", "Dirichlet (grounded)")), 0);
    let r_nat_large = run(&ring_3d_model(0.40, 0.032, ("mag_domain_3d", "gauge", "Regularized"), ("mag_domain_3d", "air_bc", "Natural (Neumann)")), 0);

    let bz_ds = last(&r_dir_small, "Centre", "Bz");
    let bz_ns = last(&r_nat_small, "Centre", "Bz");
    let bz_dl = last(&r_dir_large, "Centre", "Bz");
    let bz_nl = last(&r_nat_large, "Centre", "Bz");

    // Physical bracketing: flux-parallel Dirichlet compresses field below free space; flux-normal Neumann enhances it.
    assert!(bz_ds < bz_ns, "compact box: Natural Neumann Bz ({bz_ns:.5e}) must exceed Dirichlet ({bz_ds:.5e})");
    assert!(bz_ds < bz_free && bz_ns > bz_free * 0.98, "compact box Bz should bracket free-space {bz_free:.5e}: dir={bz_ds:.5e}, nat={bz_ns:.5e}");
    // Enlarging the domain shrinks the gap between Dirichlet and Natural boundaries toward the free-space limit.
    let spread_small = (bz_ns - bz_ds).abs();
    let spread_large = (bz_nl - bz_dl).abs();
    assert!(
        spread_large < 0.5 * spread_small,
        "large domain must narrow Dirichlet-Neumann spread: large={spread_large:.4e} vs small={spread_small:.4e}"
    );
    assert!(rel(bz_nl, bz_free) < 0.06, "large-domain Natural Bz {bz_nl:.5e} vs free-space {bz_free:.5e}");

    let w_nl = metric(&r_nat_large, "Dom", "stored energy");
    let w_dl = metric(&r_dir_large, "Dom", "stored energy");
    assert!(rel(w_nl, w_dl) < 0.08, "large-domain Natural ({w_nl:.5e} J) and Dirichlet ({w_dl:.5e} J) energies must agree");

    // 2. 2D Kelvin far-field open boundary on a compact 0.14 m air circle vs large 0.40 m Dirichlet box
    //    for a two-wire dipole (+I at x = -0.02 m, -I at x = +0.02 m, radius 0.005 m, I = 100 A).
    //    Exact Biot–Savart at origin (0, 0): B_y = 2 * mu_0 I / (2 pi d) = mu_0 I / (pi * 0.02) = 2.000 mT.
    let make_2d_wires = |r_air: f64, elem_h: f64, air_bc: &str| -> Project {
        let go = Shape::Circle { center: [-0.02, 0.0], r: 0.005 };
        let ret = Shape::Circle { center: [0.02, 0.0], r: 0.005 };
        let regions = vec![
            MagInlineRegion {
                id: Some(0),
                name: "air".into(),
                material: "Air".into(),
                features: vec![union(Shape::Circle { center: [0.0, 0.0], r: r_air }), subtract(go.clone()), subtract(ret.clone())],
                sigma: None,
                j_src: None,
                pm_dir: None,
                bh_points: None,
                use_total_potential: None,
            },
            MagInlineRegion {
                id: Some(1),
                name: "go".into(),
                material: "Copper".into(),
                features: vec![union(go)],
                sigma: Some(0.0),
                j_src: None,
                pm_dir: None,
                bh_points: None,
                use_total_potential: None,
            },
            MagInlineRegion {
                id: Some(2),
                name: "ret".into(),
                material: "Copper".into(),
                features: vec![union(ret)],
                sigma: Some(0.0),
                j_src: None,
                pm_dir: None,
                bh_points: None,
                use_total_potential: None,
            },
        ];
        let mut bld = B::new("wires_2d", "");
        let dom = bld.add(
            "mag_domain_2d",
            "Dom2D",
            200.0,
            100.0,
            &[
                ("formulation", ch("Magnetostatic")),
                ("depth", n(1.0)),
                ("elem", ch("Tri6")),
                ("size", n(elem_h)),
                ("air_bc", ch(air_bc)),
                ("regions", Value::Text(serde_json::to_string(&regions).unwrap())),
            ],
        );
        let w = bld.add(
            "mag_winding",
            "Wires",
            400.0,
            50.0,
            &[
                ("region", Value::Text("go".into())),
                ("return_region", Value::Text("ret".into())),
                ("type", ch("Stranded")),
                ("turns", i(1)),
                ("i_src", f(FnSpec::Const { v: 100.0 })),
            ],
        );
        let pr = bld.add("mag_field_probe", "Mid", 400.0, 150.0, &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("|B|"))]);
        bld.con(w, "domain", dom, "domain");
        bld.con(pr, "domain", dom, "domain");
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        p
    };
    let b_exact_2d = MU0 * 100.0 / (PI * 0.02);
    let r_kelvin = run(&make_2d_wires(0.10, 0.008, "Kelvin far-field"), 0);
    let r_big_2d = run(&make_2d_wires(0.40, 0.015, "Dirichlet A=0"), 0);
    let b_kelvin = last(&r_kelvin, "Mid", "|B|");
    let b_big_2d = last(&r_big_2d, "Mid", "|B|");
    assert!(rel(b_kelvin, b_exact_2d) < 0.015, "2D Kelvin far-field |B| = {b_kelvin:.6e} vs exact {b_exact_2d:.6e} T");
    assert!(rel(b_kelvin, b_big_2d) < 0.02, "2D Kelvin far-field {b_kelvin:.6e} vs large domain {b_big_2d:.6e} T");
}

#[test]
fn mag_pm_grades_smco_ferrite_alnico_and_all_core_presets() {
    // 1. Permanent magnet grades (SmCo, Ferrite Y30, Alnico 5, plus N42 NdFeB) in a 0D reluctance loop:
    //    B_g = B_r / (1 + mu_rec * g / l_m),  H_m = (B_g - B_r) / (mu_0 * mu_rec).
    let (l_m, a_m, g) = (0.010, 4.0e-4, 0.002);
    //    Each row also bounds the remanence and the recoil permeability of the grade by the usual data-sheet ranges
    //    (Br in T, mu_rec relative): sintered Sm2Co17 Br 1.0 - 1.12 and mu_rec 1.0 - 1.15; Y30 ferrite Br 0.37 - 0.41 and
    //    mu_rec 1.0 - 1.3; Alnico 5 Br 1.2 - 1.31 and mu_rec 2 - 6; N42 NdFeB Br 1.28 - 1.36 and mu_rec 1.0 - 1.15
    //    (Cullity & Graham, *Introduction to Magnetic Materials*, ch. 14; Fitzgerald, Kingsley & Umans, ch. 1).
    for &(kind, key, grade, br_lo, br_hi, mu_lo, mu_hi) in &[
        ("mag_pm", "grade", "SmCo", 1.0, 1.12, 1.0, 1.15),
        ("mag_pm", "grade", "Ferrite Y30", 0.37, 0.41, 1.0, 1.3),
        ("mag_pm", "grade", "Alnico 5", 1.2, 1.31, 2.0, 6.0),
        ("mag_pm", "grade", "N42 NdFeB", 1.25, 1.36, 1.0, 1.15),
    ] {
        assert!(PM_GRADES.contains(&grade));
        let spec = PmSpec::try_preset(grade).expect("preset exists");
        measure(&format!("pm_br_{grade}"), spec.br0, 0.5 * (br_lo + br_hi));
        assert!(spec.br0 >= br_lo && spec.br0 <= br_hi, "{grade}: Br = {} T outside [{br_lo}, {br_hi}] T", spec.br0);
        assert!(spec.mu_rec >= mu_lo && spec.mu_rec <= mu_hi, "{grade}: mu_rec = {} outside [{mu_lo}, {mu_hi}]", spec.mu_rec);
        let b_exact = spec.br0 / (1.0 + spec.mu_rec * g / l_m);
        let h_exact = (b_exact - spec.br0) / (MU0 * spec.mu_rec);

        let mut bld = B::new(&format!("pm_{grade}"), "");
        let gnd = bld.add("mag_ground", "G", 0.0, 0.0, &[]);
        let pm = bld.add(kind, "PM", 120.0, 0.0, &[(key, ch(grade)), ("length", n(l_m)), ("area", n(a_m))]);
        let gap = bld.add("mag_reluctance", "Gap", 260.0, 0.0, &[("model", ch("Geometry")), ("gap", n(g)), ("area", n(a_m))]);
        let pr = bld.add("mag_flux_probe", "Probe", 400.0, 0.0, &[("area", n(a_m))]);
        bld.con(gnd, "m", pm, "a");
        bld.con(pm, "b", gap, "a");
        bld.con(gap, "b", pr, "a");
        bld.con(pr, "b", gnd, "m");
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        let r = run(&p, 0);

        let b_sim = last(&r, "Probe", "flux density");
        let h_sim = last(&r, "PM", "field");
        assert_rel_close(b_sim, b_exact, 1e-6, &format!("PM grade '{grade}' air-gap B"));
        assert_rel_close(h_sim, h_exact, 1e-6, &format!("PM grade '{grade}' operating H_m"));
    }

    // 2. All 6 soft-magnetic core material presets: closed 0D core driven by H = MMF / l_c = 10 kA/m
    //    (well into technical saturation knee so every preset has a distinct, characteristic B(H)).
    //    Each row also bounds B(10 kA/m) by the usual data of the class, in T: non-oriented steel 1.8 - 2.0 (including
    //    mu0 H = 0.013 T), 1018 low-carbon steel 1.7 - 1.9, Fe-49Co-2V 2.15 - 2.40, grey cast iron 0.9 - 1.5, MnZn power
    //    ferrite 0.42 - 0.56 (Cullity & Graham, *Introduction to Magnetic Materials*, ch. 13 - 14; Bozorth, *Ferromagnetism*).
    let (l_c, a_c, k_stack, h_test) = (0.20, 4.0e-4, 1.0, 10_000.0);
    let mmf = h_test * l_c;
    let mut b_by_preset = Vec::new();
    let core_rows: [(&str, &str, &str, f64, f64); 6] = [
        ("mag_core", "material", "Non-oriented electrical steel (M19-class)", 1.8, 2.0),
        ("mag_core", "material", "Non-oriented electrical steel (0.35 mm)", 1.8, 2.0),
        ("mag_core", "material", "MnZn power ferrite", 0.42, 0.56),
        ("mag_core", "material", "1018 Steel", 1.7, 1.9),
        ("mag_core", "material", "Fe-49Co-2V alloy", 2.15, 2.40),
        ("mag_core", "material", "Cast iron", 0.9, 1.5),
    ];
    assert_eq!(
        core_rows.len(),
        CORE_PRESETS.iter().filter(|&&m| m != "Custom").count(),
        "every core preset needs a row"
    );
    for &(kind, key, mat, b_lo, b_hi) in &core_rows {
        assert!(CORE_PRESETS.contains(&mat), "unknown core preset {mat}");
        let curve = BhCurve::try_preset(mat).expect("core preset exists");
        let b_exact = curve.b_of_h(h_test);
        assert!(b_exact >= b_lo && b_exact <= b_hi, "{mat}: B(10 kA/m) = {b_exact} T outside [{b_lo}, {b_hi}] T");

        let mut bld = B::new(&format!("core_{mat}"), "");
        let gnd = bld.add("mag_ground", "G", 0.0, 0.0, &[]);
        let src = bld.add("mag_mmf", "MMF", 100.0, 0.0, &[("mode", ch("Imposed MMF")), ("mmf", f(FnSpec::Const { v: mmf }))]);
        let core = bld.add(
            kind,
            "Core",
            260.0,
            0.0,
            &[("length", n(l_c)), ("area", n(a_c)), ("k_stack", n(k_stack)), (key, ch(mat))],
        );
        bld.con(gnd, "m", src, "a");
        bld.con(src, "b", core, "a");
        bld.con(core, "b", gnd, "m");
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        let r = run(&p, 0);

        let b_sim = last(&r, "Core", "flux density");
        assert_rel_close(b_sim, b_exact, 1e-6, &format!("Core preset '{mat}' B(10 kA/m)"));
        b_by_preset.push((mat, b_sim));
    }
    let find_b = |name: &str| b_by_preset.iter().find(|(m, _)| *m == name).unwrap().1;
    // Physical saturation ordering at H = 10 kA/m: Fe-49Co-2V (~2.3 T) > M19 (~1.8 T) > Cast iron (~1.1 T) > MnZn ferrite (~0.5 T).
    assert!(find_b("Fe-49Co-2V alloy") > find_b("Non-oriented electrical steel (M19-class)"));
    assert!(find_b("Non-oriented electrical steel (M19-class)") > find_b("Cast iron"));
    assert!(find_b("Cast iron") > find_b("MnZn power ferrite"));
}

/// Builds a structured Tri3 annular mesh from explicit radial stations `radii` and `nt`
/// circumferential sectors using alternating quad diagonals ("Union Jack") to eliminate chiral
/// triangulation bias in the discrete Arkkio air-gap torque integral.
fn build_annular_tri3(
    radii: &[f64],
    nt: usize,
    mut region_of: impl FnMut(f64, f64) -> u32,
) -> (Mesh, Vec<[u32; 3]>, Vec<[u32; 3]>, Vec<u32>) {
    let nr = radii.len() - 1;
    let mut nodes = Vec::with_capacity((nr + 1) * nt);
    for &r in radii {
        for it in 0..nt {
            let th = 2.0 * PI * (it as f64) / (nt as f64);
            nodes.push([r * th.cos(), r * th.sin(), 0.0]);
        }
    }
    let idx = |ir: usize, it: usize| -> u32 { (ir * nt + (it % nt)) as u32 };
    let mut elems = Vec::with_capacity(2 * nr * nt);
    let mut elem_region = Vec::with_capacity(2 * nr * nt);
    for ir in 0..nr {
        for it in 0..nt {
            let n00 = idx(ir, it);
            let n10 = idx(ir + 1, it);
            let n11 = idx(ir + 1, it + 1);
            let n01 = idx(ir, it + 1);
            let tris = if (ir + it) % 2 == 0 {
                [[n00, n10, n11], [n00, n11, n01]]
            } else {
                [[n00, n10, n01], [n10, n11, n01]]
            };
            for tri in tris {
                let cx = (nodes[tri[0] as usize][0] + nodes[tri[1] as usize][0] + nodes[tri[2] as usize][0]) / 3.0;
                let cy = (nodes[tri[0] as usize][1] + nodes[tri[1] as usize][1] + nodes[tri[2] as usize][1]) / 3.0;
                elems.push(tri.to_vec());
                elem_region.push(region_of(cx, cy));
            }
        }
    }
    let inner_edges: Vec<[u32; 3]> = (0..nt).map(|it| [idx(0, it), idx(0, it + 1), u32::MAX]).collect();
    let outer_edges: Vec<[u32; 3]> = (0..nt).map(|it| [idx(nr, it), idx(nr, it + 1), u32::MAX]).collect();
    let outer_nodes: Vec<u32> = (0..nt).map(|it| idx(nr, it)).collect();
    let mesh = Mesh { nodes, elems, shape: ElemShape::Tri3, elem_region, ..Default::default() };
    (mesh, inner_edges, outer_edges, outer_nodes)
}

/// 4-pole (2p = 4), 6-slot (Q_s = 6) surface-PM machine on a circular sliding-band mortar interface
/// (`r_gap = 0.032 m`, depth `0.05 m`), with a 40-turn 1-phase concentrated coil spanning 120° mech.
fn build_4pole_6slot_sliding_machine() -> (SlidingModel2D, f64) {
    let r_gap = 0.032;
    let depth = 0.05;
    // Stator: r in [0.032, 0.060], nt = 72 (5 deg per sector -> exact multiple of 6 slots and 4 poles).
    // Regions: 1 = air gap (r < 0.036), 2 = iron yoke/teeth (linear iron), 3 = open slot air, 4 = CoilA (+), 5 = CoilA (-).
    let s_radii = [r_gap, 0.034, 0.036, 0.040, 0.045, 0.050, 0.055, 0.060];
    let (s_mesh, s_in_edges, _, s_out_nodes) = build_annular_tri3(&s_radii, 72, |x, y| {
        let r = x.hypot(y);
        let th = y.atan2(x).rem_euclid(2.0 * PI);
        if r < 0.036 {
            1 // stator air gap (2 radial layers)
        } else if r > 0.050 {
            2 // stator back iron
        } else {
            // 6 equally spaced slots of angular width 30 deg (exact 6 sectors) centered at k * 60 deg (k = 0..6)
            let slot_pitch = 2.0 * PI / 6.0;
            let k = ((th / slot_pitch).round() as isize).rem_euclid(6) as usize;
            let center = k as f64 * slot_pitch;
            let mut dth = (th - center).abs();
            if dth > PI {
                dth = 2.0 * PI - dth;
            }
            if dth < 15.0_f64.to_radians() {
                if k == 0 {
                    4 // CoilA go (at 0 deg)
                } else if k == 2 {
                    5 // CoilA return (at 120 deg -> spans 2/3 pole pitch = 120 deg mech = 240 deg elec, strong flux linkage)
                } else {
                    3 // other open slots (air)
                }
            } else {
                2 // stator iron teeth
            }
        }
    });

    // Rotor: r in [0.016, 0.032], nt = 72 (5 deg per sector).
    // Regions: 10 = rotor air gap (r > 0.029), 11 = rotor iron core (r < 0.023), 12 = 4-pole PM arc (70 deg pole arc).
    let r_radii = [0.016, 0.0195, 0.023, 0.026, 0.029, 0.0305, r_gap];
    let (r_mesh, _, r_out_edges, _) = build_annular_tri3(&r_radii, 72, |x, y| {
        let r = x.hypot(y);
        let th = y.atan2(x).rem_euclid(2.0 * PI);
        if r < 0.023 {
            11 // rotor iron
        } else if r < 0.029 {
            // 4 poles centered at 0, 90, 180, 270 deg with 70 deg pole arc (35 deg half-width)
            let pole_pitch = 0.5 * PI;
            let k = ((th / pole_pitch).round() as isize).rem_euclid(4) as usize;
            let mut dth = (th - k as f64 * pole_pitch).abs();
            if dth > PI {
                dth = 2.0 * PI - dth;
            }
            if dth < 35.0_f64.to_radians() { 12 } else { 10 }
        } else {
            10 // rotor air gap
        }
    });

    let mut stator = Fem2dModel::new(s_mesh, depth).unwrap();
    let linear_iron = MagMaterial { name: "LinearIron".into(), bh: BhCurve::linear(1500.0), ..MagMaterial::air() };
    stator.set_region(1, RegionProp2D::default());
    stator.set_region(2, RegionProp2D { mat: linear_iron.clone(), sigma_override: Some(0.0), ..Default::default() });
    stator.set_region(3, RegionProp2D::default());
    stator.set_region(4, RegionProp2D::default());
    stator.set_region(5, RegionProp2D::default());
    stator.add_bc(Bc2D::Dirichlet { nodes: s_out_nodes.clone(), values: vec![0.0; s_out_nodes.len()] });
    stator.add_winding(Winding2D {
        name: "CoilA".into(),
        arms: vec![(4, 1.0), (5, -1.0)],
        turns: 40.0,
        r_dc: 0.2,
        l_end: 0.0,
        ..Default::default()
    });

    let mut rotor = Fem2dModel::new(r_mesh, depth).unwrap();
    rotor.set_region(10, RegionProp2D::default());
    rotor.set_region(11, RegionProp2D { mat: linear_iron, sigma_override: Some(0.0), ..Default::default() });
    rotor.set_region(12, RegionProp2D { mat: MagMaterial::preset("N42 NdFeB"), sigma_override: Some(0.0), ..Default::default() });
    let mut dirs = Vec::with_capacity(rotor.elems.len());
    for (ei, el) in rotor.elems.iter().enumerate() {
        if rotor.mesh.elem_region_of(ei) == 12 {
            let cx = (rotor.nodes[el[0]][0] + rotor.nodes[el[1]][0] + rotor.nodes[el[2]][0]) / 3.0;
            let cy = (rotor.nodes[el[0]][1] + rotor.nodes[el[1]][1] + rotor.nodes[el[2]][1]) / 3.0;
            let th = cy.atan2(cx);
            let sgn = if (2.0 * th).cos() >= 0.0 { 1.0 } else { -1.0 };
            dirs.push(Some([sgn * th.cos(), sgn * th.sin()]));
        } else {
            dirs.push(None);
        }
    }
    rotor.set_elem_pm_dirs(dirs).unwrap();

    let iface = SlidingInterface {
        geom: SlidingGeometry::Circular { center: [0.0, 0.0], radius: r_gap, period_rad: 2.0 * PI, anti_periodic: false },
        stator_edges: s_in_edges,
        rotor_edges: r_out_edges,
    };
    (SlidingModel2D::new(stator, rotor, iface), r_gap)
}

#[test]
fn mag_sliding_band_cogging_torque_and_open_circuit_back_emf() {
    let (mut model, r_gap) = build_4pole_6slot_sliding_machine();

    // 1. Open-circuit cogging torque over one cogging period: theta_cog = 2*pi / LCM(Q_s=6, 2p=4) = pi / 6 (30 deg).
    let theta_cog = PI / 6.0;
    let n_cog = 12usize;
    let mut t_cog = Vec::with_capacity(n_cog);
    let mut w_tot = Vec::with_capacity(n_cog);
    for k in 0..n_cog {
        let th = (k as f64) * theta_cog / (n_cog as f64);
        let sol = model.solve_static(th, &[0.0], &[]).unwrap();
        let tz = arkkio_torque_2d(&model.stator, &sol.stator, [0.0, 0.0], r_gap, 0.036, Some(&[1]), 1.0).unwrap();
        t_cog.push(tz);
        w_tot.push(sol.stator.total_energy + sol.rotor.total_energy);
    }
    // Check periodicity at th = theta_cog vs th = 0.
    let sol_end = model.solve_static(theta_cog, &[0.0], &[]).unwrap();
    let tz_end = arkkio_torque_2d(&model.stator, &sol_end.stator, [0.0, 0.0], r_gap, 0.036, Some(&[1]), 1.0).unwrap();

    let t_peak = t_cog.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let t_mean = t_cog.iter().sum::<f64>() / (n_cog as f64);
    // The 4-pole 6-slot machine has a 7 mm mechanical gap (r_pm = 29 mm, r_tooth = 36 mm), which
    // attenuates the 12th cogging harmonic ((29/36)^12 ≈ 0.074) to a physical peak of ~0.0259 N m.
    assert!(
        t_peak > 0.015,
        "slotted PM machine must produce non-zero cogging torque: peak = {t_peak:.4} N m"
    );
    assert!(
        t_mean.abs() < 0.05 * t_peak,
        "cogging torque mean over one slot-pole period must vanish: mean = {t_mean:.5}, peak = {t_peak:.5} N m"
    );
    assert!(
        (tz_end - t_cog[0]).abs() < 0.05 * t_peak,
        "cogging torque must be periodic with theta_cog = 30 deg: T(0) = {:.4}, T(30 deg) = {:.4} N m",
        t_cog[0],
        tz_end
    );
    // Stored energy is also periodic over one cogging period (conservation of energy: closed integral of T dtheta = 0).
    let w_end = sol_end.stator.total_energy + sol_end.rotor.total_energy;
    assert_rel_close(w_end, w_tot[0], 1e-3, "stored magnetic energy periodic over cogging period");

    // 2. Open-circuit back-EMF over one full electrical cycle (p = 2 -> mechanical half-turn pi rad)
    //    at constant speed omega_m = 100 rad/s (omega_e = 200 rad/s, T_e = pi / 100 s).
    let omega_m = 100.0;
    let omega_e = 2.0 * omega_m;
    let n_elec = 24usize;
    let dt = (PI / omega_m) / (n_elec as f64);
    let cf = Coef::be(dt);

    // Initialize transient history at theta = 0 (sigma = 0 everywhere, so step_transient at theta = 0
    // produces the exact magnetostatic field and populates a_prev on commit_step).
    let sol0 = model.step_transient(cf, 0.0, &[TransientExcitation::Current(0.0)], &[]).unwrap();
    model.commit_step(cf);

    let mut psi_wave = Vec::with_capacity(n_elec);
    let mut emf_wave = Vec::with_capacity(n_elec);
    let mut prev_psi = sol0.stator.winding_flux_linkage[0];

    for step in 1..=n_elec {
        let th = omega_m * (step as f64) * dt;
        let sol = model.step_transient(cf, th, &[TransientExcitation::Current(0.0)], &[]).unwrap();
        let psi = sol.stator.winding_flux_linkage[0];
        let v_term = sol.stator.winding_voltages[0]; // passive convention: v_term = +dpsi/dt at I = 0
        let fd_dpsi_dt = (psi - prev_psi) / dt;
        // Exact discrete Faraday law: terminal voltage equals backward-Euler dpsi/dt to 1e-6.
        assert!(
            (v_term - fd_dpsi_dt).abs() <= 1e-6 * v_term.abs().max(fd_dpsi_dt.abs()).max(1e-3),
            "step {step}: terminal voltage {v_term:.6} V vs dpsi/dt = {fd_dpsi_dt:.6} V"
        );
        psi_wave.push(psi);
        emf_wave.push(-v_term); // e_oc = -dpsi/dt
        prev_psi = psi;
        model.commit_step(cf);
    }

    // Discrete Fourier decomposition over one full electrical period [0, 2*pi):
    // fundamental (h = 1) must dominate both flux linkage and back-EMF, with |E_1| = omega_e |Psi_1|
    // (adjusted by backward-Euler discrete differentiation factor |1 - e^{-j dphi}| / dphi).
    let dphi = 2.0 * PI / (n_elec as f64);
    let dft = |sig: &[f64], h: usize| -> (f64, f64) {
        let mut re = 0.0;
        let mut im = 0.0;
        for (k, &v) in sig.iter().enumerate() {
            let ph = (h as f64) * ((k + 1) as f64) * dphi;
            re += v * ph.cos();
            im += v * ph.sin();
        }
        let scale = 2.0 / (sig.len() as f64);
        (re * scale, im * scale)
    };
    let psi_mean = psi_wave.iter().sum::<f64>() / (n_elec as f64);
    let emf_mean = emf_wave.iter().sum::<f64>() / (n_elec as f64);
    let (psi1_re, psi1_im) = dft(&psi_wave, 1);
    let (emf1_re, emf1_im) = dft(&emf_wave, 1);
    let psi1_amp = psi1_re.hypot(psi1_im);
    let emf1_amp = emf1_re.hypot(emf1_im);
    let psi_rms = (psi_wave.iter().map(|v| v * v).sum::<f64>() / (n_elec as f64)).sqrt();
    let emf_rms = (emf_wave.iter().map(|v| v * v).sum::<f64>() / (n_elec as f64)).sqrt();

    assert!(psi1_amp > 1e-4, "coil flux linkage fundamental too small: {psi1_amp:.4e} Wb");
    assert!(psi_mean.abs() < 0.03 * psi1_amp, "flux linkage mean {psi_mean:.4e} not zero vs {psi1_amp:.4e}");
    assert!(emf_mean.abs() < 0.03 * emf1_amp, "back-EMF mean {emf_mean:.4e} not zero vs {emf1_amp:.4e}");
    // Fundamental accounts for > 85% of flux linkage RMS (surface-PM quasi-trapezoidal waveform).
    assert!(
        (psi1_amp / 2.0_f64.sqrt()) / psi_rms > 0.85,
        "flux linkage should be dominated by electrical fundamental: fund_rms/rms = {:.3}",
        (psi1_amp / 2.0_f64.sqrt()) / psi_rms
    );
    assert!(emf_rms > 0.5, "open-circuit back-EMF RMS too small: {emf_rms:.3} V");

    // Exact BE discrete Faraday amplitude ratio: |1 - exp(-j*dphi)| / dphi = 2*sin(dphi/2) / dphi.
    let be_gain = 2.0 * (0.5 * dphi).sin() / dphi;
    let emf1_expected = omega_e * psi1_amp * be_gain;
    assert_rel_close(emf1_amp, emf1_expected, 1e-4, "back-EMF fundamental |E_1| = omega_e |Psi_1|");
}
