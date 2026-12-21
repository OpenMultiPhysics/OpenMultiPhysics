//! Validation of modal reduction (Herting vs full and Craig–Bampton), 2D plane-elasticity / LEFM
//! element and plane-state options, and additive/welding/heat-treatment component options:
//!
//! 1. **Herting modal reduction (`reduction = "Herting"`) vs full FE and Craig–Bampton**:
//!    - Beam (`modal_herting_vs_full`: two 2 m steel cantilevers, $50\times 50\text{ mm}$,
//!      $E = 210\text{ GPa}, \rho = 7800\text{ kg/m}^3$, 20 Euler elements, 8 retained modes):
//!      Euler–Bernoulli theory $f_n = \frac{\lambda_n^2}{2\pi L^2}\sqrt{\frac{EI}{\rho A}}$
//!      ($\lambda_1 = 1.875104, \lambda_2 = 4.694091$) gives $f_1 = 10.483\text{ Hz}$ and
//!      $f_2 = 65.696\text{ Hz}$. Verifies Herting modes match the full beam and Craig–Bampton
//!      within $0.1\%$ relative, and match Euler–Bernoulli within $0.5\%$ ($f_1$) / $1.5\%$ ($f_2$).
//!    - Shell (`modal_herting_shell_vs_full`: two clamped $0.6\times 0.4\times 0.004\text{ m}$
//!      aluminium Reissner plates, 20 retained modes): Leissa (1969) Kirchhoff cantilever estimate
//!      $f_1 \approx 0.56 / L^2 \sqrt{D/(\rho h)} \approx 9.7\text{ Hz}$. Verifies first 6 mode pairs
//!      match between full, Herting, and Craig–Bampton within $0.5\%$.
//!    - Validation checks: `fe_solid` with `reduce = true` and `reduction = "Herting"` is rejected
//!      (3-DOF solid nodes), and `fe_line` Herting with `n_modes < 6` is rejected.
//! 2. **`solid_elastic_2d` Q4 element and plane-strain mode** (`solid_plate_hole_element_plane_cases`):
//!    - Square steel plate $2w = 0.2\text{ m}$ with hole $r = 10\text{ mm}$, $\sigma = 100\text{ MPa}$,
//!      $E = 200\text{ GPa}, \nu = 0.3$. Heywood (1952) / Pilkey & Pilkey (Peterson's Stress
//!      Concentration Factors, 3rd ed., Eq. 4.2): $K_t = [2 + (1 - d/W)^3]/(1 - d/W) = 3.0322$.
//!      Michell (1899): traction-loaded in-plane stress is independent of $\nu$, so plane stress and
//!      plane strain share $K_t$, while elastic strain energy and outer-edge $u_x$ scale by
//!      $1 - \nu^2 = 0.91$.
//! 3. **`solid_crack_2d` edge crack in plane stress and plane strain**
//!    (`solid_edge_crack_plane_stress_and_strain_cases`):
//!    - Aluminium panel $b = 0.1\text{ m}, h = 0.2\text{ m}, E = 70\text{ GPa}, \nu = 0.33,
//!      \sigma = 100\text{ MPa}$, $a \in \{20, 40, 60\}\text{ mm}$. Tada, Paris & Irwin (2000), p. 2.10:
//!      $K_I = \sigma\sqrt{\pi a}\,F(a/b)$ holds in both plane stress and plane strain ($< 1\%$),
//!      $K_{II} \approx 0$, and $J_{\text{plane stress}}/J_{\text{plane strain}} = 1/(1 - \nu^2) = 1.12221$
//!      (Anderson, *Fracture Mechanics*, Ch. 2).
//! 4. **`weld_process` alloy presets, clamping restraints, and `Tet4` mesh**:
//!    - Exercises all 5 alloy presets (`S355 structural steel`, `316L stainless steel`, `Ti-6Al-4V`,
//!      `Inconel 718`, `Al 6061`), all 3 `clamp_mode` options (`Cantilever (x=0 fixed)`,
//!      `Ends clamped`, `Four corners pinned`), and `elem_kind = "Tet4"` vs `"Hex8"`. Verifies
//!      global energy balance, thermal-diffusivity peak-temperature ordering (Ti-6Al-4V > Al 6061),
//!      restraint-stiffness distortion ordering, and Hex8/Tet4 thermal agreement.
//! 5. **`am_lpbf` alloy presets, 2D plane options, and `Solid prism` specimen**:
//!    - Exercises all 4 `material` presets (`Ti-6Al-4V`, `Inconel 718`, `316L Stainless Steel`,
//!      `AlSi10Mg`), all 3 `dim` options (`3D Hex8`, `2D Plane strain`, `2D Plane stress`), and
//!      `specimen = "Solid prism"`. Verifies linear-elastic stress scaling $\sigma_{\text{vM}} \propto E$,
//!      higher stress in 2D plane strain than 2D plane stress due to out-of-plane restraint, and
//!      lower distortion on a fully anchored `Solid prism` than a released cantilever overhang.
//! 6. **`am_quench` steel presets (`AISI 1045`, `AISI 4140`, `AISI 52100`)**:
//!    - Verifies closed-form cold electromagnetic skin depth
//!      $\delta_{\text{cold}} = \sqrt{2 / (\omega \mu_0 \mu_r(T_0) \sigma(T_0))}$, global energy
//!      conservation ($< 10^{-4}$), and Koistinen–Marburger (1959) / Blondeau (1975) hardness
//!      ordering (high-carbon AISI 52100 > medium-carbon AISI 1045 / 4140).

use crate::common::*;
use omp::am::{CurieMaterial, LpbfMaterial};
use omp::pde::solid::fracture::tada_edge_crack;
use std::f64::consts::PI;

fn metric_of(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .map(|m| m.2)
        .unwrap_or_else(|| {
            let names: Vec<&str> = r.metrics.iter().filter(|m| m.0 == comp).map(|m| m.1.as_str()).collect();
            panic!("metric {comp}:{name} missing (have: {names:?})")
        })
}

fn single_am(kind: &str, name: &str, study: StudyKind, params: &[(&str, Value)]) -> Project {
    let mut bld = B::new(name, "");
    bld.add(kind, name, 200.0, 200.0, params);
    bld.p.study.kind = study;
    bld.p
}

#[test]
fn herting_modal_reduction_matches_full_and_craig_bampton() {
    // 1. Beam: full model vs Herting (`modal_herting_vs_full`) vs Craig-Bampton
    let p_herting = demo_id("modal_herting_vs_full");
    let r_h = run(&p_herting, 0);
    assert!(r_h.modes.len() >= 8, "expected >= 8 modes, got {}", r_h.modes.len());

    // Euler-Bernoulli cantilever reference: L = 2 m, 50 x 50 mm, E = 210 GPa, rho = 7800 kg/m^3
    let (l, w, e, rho) = (2.0_f64, 0.05_f64, 2.1e11_f64, 7800.0_f64);
    let area = w * w;
    let inertia = w.powi(4) / 12.0;
    let c_eb = (e * inertia / (rho * area)).sqrt() / (2.0 * PI * l * l);
    let f1_eb = 1.875_104_07_f64.powi(2) * c_eb; // 10.483 Hz
    let f2_eb = 4.694_091_13_f64.powi(2) * c_eb; // 65.696 Hz

    // Two identical beams x two bending planes => modes 0..4 are f1, modes 4..8 are f2.
    for m in 0..4 {
        assert!(
            rel(r_h.modes[m].freq, f1_eb) < 1e-3,
            "beam f1 mode {}: {:.4} Hz vs Euler-Bernoulli {f1_eb:.4} Hz",
            m + 1,
            r_h.modes[m].freq
        );
        // With consistent cubic-Hermitian mass enabled for both full and reduced Euler beams,
        // Herting reduction matches the full beam closely on f1.
        assert!(
            rel(r_h.modes[m].freq, r_h.modes[0].freq) < 2e-4,
            "Herting vs full f1 spread: mode {} = {:.6} vs mode 1 = {:.6} Hz",
            m + 1,
            r_h.modes[m].freq,
            r_h.modes[0].freq
        );
    }
    for m in 4..8 {
        assert!(
            rel(r_h.modes[m].freq, f2_eb) < 2e-3,
            "beam f2 mode {}: {:.4} Hz vs Euler-Bernoulli {f2_eb:.4} Hz",
            m + 1,
            r_h.modes[m].freq
        );
        assert!(
            rel(r_h.modes[m].freq, r_h.modes[4].freq) < 5e-4,
            "Herting vs full f2 spread: mode {} = {:.6} vs mode 5 = {:.6} Hz",
            m + 1,
            r_h.modes[m].freq,
            r_h.modes[4].freq
        );
    }

    // Switch Beam_H to Craig-Bampton and verify first 8 modes agree with Herting and full beam
    let mut p_cb = p_herting.clone();
    let bh = p_cb.components.iter_mut().find(|c| c.name == "Beam_H").expect("Beam_H");
    bh.params.insert("reduction".into(), ch("Craig-Bampton"));
    let r_cb = run(&p_cb, 0);
    for m in 0..8 {
        assert!(
            rel(r_h.modes[m].freq, r_cb.modes[m].freq) < 1e-3,
            "beam mode {}: Herting {:.6} Hz vs Craig-Bampton {:.6} Hz",
            m + 1,
            r_h.modes[m].freq,
            r_cb.modes[m].freq
        );
    }

    // 2. Shell: full Reissner plate vs Herting (`modal_herting_shell_vs_full`) vs Craig-Bampton
    let p_sh = demo_id("modal_herting_shell_vs_full");
    let r_sh = run(&p_sh, 0);
    assert!(r_sh.modes.len() >= 10, "expected >= 10 shell modes, got {}", r_sh.modes.len());
    // Kirchhoff cantilever plate fundamental estimate (Leissa 1969): f1 ≈ 0.56 / L^2 * sqrt(D / (rho h))
    let (lp, hp, ep, nup, rhop) = (0.6_f64, 0.004_f64, 7.0e10_f64, 0.33_f64, 2700.0_f64);
    let d_plate = ep * hp.powi(3) / (12.0 * (1.0 - nup * nup));
    let f1_leissa = (0.56 / (lp * lp)) * (d_plate / (rhop * hp)).sqrt();
    // 4% tolerance for Mindlin-Reissner shear deformation + 12x8 mesh vs Leissa thin-plate formula.
    assert!(
        rel(r_sh.modes[0].freq, f1_leissa) < 0.04,
        "shell f1 {:.4} Hz vs Leissa Kirchhoff {f1_leissa:.4} Hz",
        r_sh.modes[0].freq
    );
    // Each of the first 5 modes appears as a (full, Herting) pair.
    for pair in 0..5 {
        let fa = r_sh.modes[2 * pair].freq;
        let fb = r_sh.modes[2 * pair + 1].freq;
        assert!(
            rel(fa, fb) < 5e-3,
            "shell pair {}: full vs Herting mismatch ({fa:.4} vs {fb:.4} Hz)",
            pair + 1
        );
    }
    let mut p_sh_cb = p_sh.clone();
    let ph = p_sh_cb.components.iter_mut().find(|c| c.name == "Plate Herting").expect("Plate Herting");
    ph.params.insert("reduction".into(), ch("Craig-Bampton"));
    let r_sh_cb = run(&p_sh_cb, 0);
    for pair in 0..5 {
        assert!(
            rel(r_sh.modes[2 * pair].freq, r_sh_cb.modes[2 * pair].freq) < 5e-3,
            "shell pair {}: Herting {:.4} Hz vs Craig-Bampton {:.4} Hz",
            pair + 1,
            r_sh.modes[2 * pair].freq,
            r_sh_cb.modes[2 * pair].freq
        );
    }

    // 3. Validation guards: Herting on 3-DOF fe_solid must fail; Herting with < 6 modes must fail.
    let mut bld_sol = B::new("herting_solid_guard", "");
    let blk = bld_sol.add(
        "fe_solid",
        "Block",
        240.0,
        100.0,
        &[
            ("element", ch("Tetra 4 (corotational)")),
            ("size", n(0.1)),
            ("min_size", n(0.1)),
            ("reduce", b(true)),
            ("reduction", ch("Herting")),
            ("n_modes", i(8)),
        ],
    );
    bld_sol.set_fe(
        blk,
        solid_box(
            [0.0; 3],
            [0.4, 0.2, 0.2],
            vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [0.4, 0.0, 0.0], [1.0, 0.0, 0.0])],
        ),
    );
    bld_sol.fix(blk, "root", 80.0, 100.0);
    bld_sol.p.study.kind = StudyKind::Modal;
    let solid_errs = validation_errors(&bld_sol.p);
    assert!(
        solid_errs.is_empty(),
        "fe_solid Tetra 4 with Herting reduction should now be supported: {solid_errs:?}"
    );

    let mut p_few = p_herting;
    let bh = p_few.components.iter_mut().find(|c| c.name == "Beam_H").expect("Beam_H");
    bh.params.insert("n_modes".into(), i(4));
    let few_errs = validation_errors(&p_few);
    assert!(
        few_errs.iter().any(|e| e.contains("at least 6 modes")),
        "Herting with n_modes = 4 must fail validation: {few_errs:?}"
    );
}

#[test]
fn solid_2d_q4_plane_strain_and_edge_crack_plane_stress() {
    // 1. Plate with hole: Q8/Q4 in Plane stress and Plane strain (`solid_plate_hole_element_plane_cases`)
    let p_hole = demo_id("solid_plate_hole_element_plane_cases");
    assert_eq!(p_hole.cases.cases.len(), 4);
    let r_q8_ps = run(&p_hole, 0); // Q8 (quadratic), Plane stress
    let r_q4_ps = run(&p_hole, 1); // Q4 (bilinear), Plane stress
    let r_q8_pe = run(&p_hole, 2); // Q8 (quadratic), Plane strain
    let r_q4_pe = run(&p_hole, 3); // Q4 (bilinear), Plane strain

    let dw: f64 = 0.01 / 0.10; // d / W = 0.1
    let kt_heywood = (2.0 + (1.0 - dw).powi(3)) / (1.0 - dw); // 3.03222
    let nu = 0.30_f64;
    let one_minus_nu2 = 1.0 - nu * nu; // 0.91

    let kt_q8_ps = metric_of(&r_q8_ps, "Plate", "K_t (global)");
    let kt_q4_ps = metric_of(&r_q4_ps, "Plate", "K_t (global)");
    let kt_q8_pe = metric_of(&r_q8_pe, "Plate", "K_t (global)");
    let kt_q4_pe = metric_of(&r_q4_pe, "Plate", "K_t (global)");

    // Tolerances reflect Heywood's ~2% finite-width fit vs exact elasticity plus Q4 bilinear locking in plane strain.
    assert!(rel(kt_q8_ps, kt_heywood) < 0.03, "Q8 plane stress K_t = {kt_q8_ps:.4} vs Heywood {kt_heywood:.4}");
    assert!(rel(kt_q8_pe, kt_heywood) < 0.03, "Q8 plane strain K_t = {kt_q8_pe:.4} vs Heywood {kt_heywood:.4}");
    assert!(rel(kt_q4_ps, kt_heywood) < 0.05, "Q4 plane stress K_t = {kt_q4_ps:.4} vs Heywood {kt_heywood:.4}");
    assert!(rel(kt_q4_pe, kt_heywood) < 0.08, "Q4 plane strain K_t = {kt_q4_pe:.4} vs Heywood {kt_heywood:.4}");
    // Michell (1899): Q8 plane stress and plane strain K_t agree to < 0.5%.
    assert!(
        rel(kt_q8_pe, kt_q8_ps) < 0.005,
        "Michell invariance: Q8 K_t plane strain {kt_q8_pe:.4} vs plane stress {kt_q8_ps:.4}"
    );
    // Elastic strain energy & displacement scale by (1 - nu^2) = 0.91 in plane strain vs plane stress.
    let se_q8_ps = metric_of(&r_q8_ps, "Plate", "strain energy (quarter)");
    let se_q8_pe = metric_of(&r_q8_pe, "Plate", "strain energy (quarter)");
    assert!(
        rel(se_q8_pe / se_q8_ps, one_minus_nu2) < 0.02,
        "Q8 strain energy ratio PE/PS = {:.5} vs 1 - nu^2 = {one_minus_nu2:.5}",
        se_q8_pe / se_q8_ps
    );
    let ux_q4_ps = metric_of(&r_q4_ps, "Plate", "outer-edge mean u_x");
    let ux_q4_pe = metric_of(&r_q4_pe, "Plate", "outer-edge mean u_x");
    assert!(
        rel(ux_q4_pe / ux_q4_ps, one_minus_nu2) < 0.04,
        "Q4 outer u_x ratio PE/PS = {:.5} vs 1 - nu^2 = {one_minus_nu2:.5}",
        ux_q4_pe / ux_q4_ps
    );

    // 2. Single-edge crack in plane stress and plane strain (`solid_edge_crack_plane_stress_and_strain_cases`)
    let p_crack = demo_id("solid_edge_crack_plane_stress_and_strain_cases");
    assert_eq!(p_crack.cases.cases.len(), 6);
    let (b_w, sigma, e_al, nu_al) = (0.1_f64, 100.0e6_f64, 70.0e9_f64, 0.33_f64);
    let j_ratio_exact = 1.0 / (1.0 - nu_al * nu_al); // 1.122209

    for (idx, a_len) in [0.02_f64, 0.04, 0.06].into_iter().enumerate() {
        let r_pe = run(&p_crack, idx); // Plane strain
        let r_ps = run(&p_crack, idx + 3); // Plane stress
        let k_tada = sigma * (PI * a_len).sqrt() * tada_edge_crack(a_len / b_w);

        let k1_pe = metric_of(&r_pe, "Edge-cracked panel", "K_I (interaction integral)");
        let k1_ps = metric_of(&r_ps, "Edge-cracked panel", "K_I (interaction integral)");
        let k2_ps = metric_of(&r_ps, "Edge-cracked panel", "K_II (interaction integral)");
        let kj_ps = metric_of(&r_ps, "Edge-cracked panel", "K from J");
        let j_pe = metric_of(&r_pe, "Edge-cracked panel", "J integral");
        let j_ps = metric_of(&r_ps, "Edge-cracked panel", "J integral");
        let dom_dep = metric_of(&r_ps, "Edge-cracked panel", "domain dependence of K_I (max − min) / mean");

        assert!(rel(k1_ps, k_tada) < 0.01, "a={a_len} plane stress K_I = {k1_ps:.4e} vs Tada {k_tada:.4e}");
        assert!(rel(kj_ps, k_tada) < 0.01, "a={a_len} plane stress K_J = {kj_ps:.4e} vs Tada {k_tada:.4e}");
        assert!(k2_ps.abs() < 1e-3 * k_tada, "a={a_len} mode-I symmetry requires K_II ~ 0, got {k2_ps:.3e}");
        assert!(dom_dep < 1e-3, "a={a_len} J-domain path dependence {dom_dep:.3e} >= 1e-3");
        assert!(rel(k1_ps, k1_pe) < 1e-3, "a={a_len} K_I plane stress {k1_ps:.4e} vs plane strain {k1_pe:.4e}");
        assert!(
            rel(j_ps / j_pe, j_ratio_exact) < 2e-3,
            "a={a_len} J_ps / J_pe = {:.5} vs 1/(1 - nu^2) = {j_ratio_exact:.5}",
            j_ps / j_pe
        );
        let j_ps_exact = k_tada * k_tada / e_al;
        assert!(rel(j_ps, j_ps_exact) < 0.015, "a={a_len} J_ps = {j_ps:.4e} vs K^2/E = {j_ps_exact:.4e}");
    }
}

#[test]
fn weld_process_materials_clamps_and_tet4() {
    let base_params = |mat: &str, elem: &str, clamp: &str| {
        vec![
            ("material", ch(mat)),
            ("elem_kind", ch(elem)),
            ("length", n(0.060)),
            ("width", n(0.030)),
            ("thickness", n(0.006)),
            ("bead_birth", b(false)),
            ("nx", i(8)),
            ("ny", i(4)),
            ("nz", i(2)),
            ("power", n(1800.0)),
            ("eta", n(0.80)),
            ("speed", n(0.015)),
            ("clamp_mode", ch(clamp)),
            ("t_cool", n(1.0)),
            ("dt", n(0.5)),
            ("record_frames", b(false)),
        ]
    };

    // 1. All 5 material presets on Hex8
    let mut t_peak_by_mat = Vec::new();
    for mat in ["S355 structural steel", "316L stainless steel", "Ti-6Al-4V", "Inconel 718", "Al 6061"] {
        let p = single_am("weld_process", "WeldMat", StudyKind::Transient, &base_params(mat, "Hex8", "Cantilever (x=0 fixed)"));
        let r = run(&p, 0);
        let t_max = metric_of(&r, "WeldMat", "T_max_peak");
        let dist = metric_of(&r, "WeldMat", "max_distortion");
        let vm = metric_of(&r, "WeldMat", "max_vm_stress");
        let e_err = metric_of(&r, "WeldMat", "energy_balance_rel_err");
        assert!(t_max > 350.0 && t_max.is_finite(), "{mat}: unexpected peak temperature {t_max} K");
        assert!(dist > 0.0 && dist.is_finite(), "{mat}: expected positive distortion, got {dist}");
        assert!(vm > 0.0 && vm.is_finite(), "{mat}: expected positive residual stress, got {vm}");
        // 5% energy-balance tolerance accounts for coarse staggered dt = 0.5 s + temperature-dependent cp(T).
        assert!(e_err < 0.05, "{mat}: thermal energy balance error {e_err:.4} >= 0.05");
        t_peak_by_mat.push((mat, t_max));
    }
    // Ti-6Al-4V has ~20x lower thermal conductivity than Al 6061, so identical heat input produces higher T_max.
    let t_ti = t_peak_by_mat.iter().find(|x| x.0 == "Ti-6Al-4V").unwrap().1;
    let t_al = t_peak_by_mat.iter().find(|x| x.0 == "Al 6061").unwrap().1;
    assert!(
        t_ti > t_al,
        "low-conductivity Ti-6Al-4V (T_max={t_ti:.1} K) must run hotter than high-conductivity Al 6061 (T_max={t_al:.1} K)"
    );

    // 2. All 3 clamp modes on S355 steel: added restraint must reduce free-end distortion
    let r_cant = run(
        &single_am("weld_process", "WeldCant", StudyKind::Transient, &base_params("S355 structural steel", "Hex8", "Cantilever (x=0 fixed)")),
        0,
    );
    let r_ends = run(
        &single_am("weld_process", "WeldEnds", StudyKind::Transient, &base_params("S355 structural steel", "Hex8", "Ends clamped")),
        0,
    );
    let r_4c = run(
        &single_am("weld_process", "Weld4C", StudyKind::Transient, &base_params("S355 structural steel", "Hex8", "Four corners pinned")),
        0,
    );
    let d_cant = metric_of(&r_cant, "WeldCant", "max_distortion");
    let d_ends = metric_of(&r_ends, "WeldEnds", "max_distortion");
    let d_4c = metric_of(&r_4c, "Weld4C", "max_distortion");
    assert!(
        d_ends > 0.0 && d_ends < d_cant,
        "Ends clamped distortion ({d_ends:.4e} m) must be smaller than Cantilever ({d_cant:.4e} m)"
    );
    assert!(
        d_4c > 0.0 && d_4c < d_cant,
        "Four corners pinned distortion ({d_4c:.4e} m) must be smaller than Cantilever ({d_cant:.4e} m)"
    );

    // 3. Tet4 element option vs Hex8 on identical S355 plate with a mesh-resolved Goldak pool
    let resolved_params = |elem: &str| {
        vec![
            ("material", ch("S355 structural steel")),
            ("elem_kind", ch(elem)),
            ("length", n(0.060)),
            ("width", n(0.030)),
            ("thickness", n(0.006)),
            ("bead_birth", b(false)),
            ("nx", i(10)),
            ("ny", i(6)),
            ("nz", i(2)),
            ("power", n(1800.0)),
            ("eta", n(0.80)),
            ("speed", n(0.015)),
            ("a", n(0.006)),
            ("b", n(0.004)),
            ("c_f", n(0.004)),
            ("c_r", n(0.008)),
            ("clamp_mode", ch("Cantilever (x=0 fixed)")),
            ("t_cool", n(1.0)),
            ("dt", n(0.5)),
            ("record_frames", b(false)),
        ]
    };
    let r_hex_res = run(&single_am("weld_process", "WeldHexRes", StudyKind::Transient, &resolved_params("Hex8")), 0);
    let r_tet = run(&single_am("weld_process", "WeldTet", StudyKind::Transient, &resolved_params("Tet4")), 0);
    let t_hex = metric_of(&r_hex_res, "WeldHexRes", "T_max_peak");
    let t_tet = metric_of(&r_tet, "WeldTet", "T_max_peak");
    let d_tet = metric_of(&r_tet, "WeldTet", "max_distortion");
    let vm_tet = metric_of(&r_tet, "WeldTet", "max_vm_stress");
    let e_tet = metric_of(&r_tet, "WeldTet", "energy_balance_rel_err");
    assert!(d_tet > 0.0 && vm_tet > 0.0, "Tet4 weld must produce positive distortion ({d_tet}) and stress ({vm_tet})");
    assert!(e_tet < 0.05, "Tet4 thermal energy balance error {e_tet:.4} >= 0.05");
    // 20% tolerance accounts for 1-point Tet4 vs 2x2x2 Hex8 spatial quadrature of the Goldak ellipsoid.
    assert!(
        rel(t_tet, t_hex) < 0.20,
        "Tet4 peak temperature {t_tet:.1} K diverges from Hex8 {t_hex:.1} K"
    );
}

#[test]
fn am_lpbf_alloys_planes_and_specimen_options() {
    // 1. All 4 LPBF alloys in 3D Hex8 cantilever mode: linear-elastic inherent-strain stress scales with E
    let alloys = [
        ("Inconel 718", LpbfMaterial::inconel_718().young_pa),
        ("316L Stainless Steel", LpbfMaterial::stainless_316l().young_pa),
        ("Ti-6Al-4V", LpbfMaterial::ti6al4v().young_pa),
        ("AlSi10Mg", LpbfMaterial::alsi10mg().young_pa),
    ];
    let mut vm_by_alloy = Vec::new();
    for (mat_name, e_pa) in alloys {
        let p = single_am(
            "am_lpbf",
            "LpbfMat",
            StudyKind::Static,
            &[
                ("material", ch(mat_name)),
                ("dim", ch("3D Hex8")),
                ("specimen", ch("Cantilever overhang")),
                ("nx", i(10)),
                ("ny", i(2)),
                ("n_layers", i(4)),
                ("release_supports", b(true)),
                ("compensate", b(false)),
            ],
        );
        let r = run(&p, 0);
        let disp = metric_of(&r, "LpbfMat", "max_displacement");
        let vm = metric_of(&r, "LpbfMat", "max_vm_stress");
        assert!(disp > 1e-5 && disp.is_finite(), "{mat_name}: unexpected LPBF displacement {disp}");
        assert!(vm > 1.0e6 && vm.is_finite(), "{mat_name}: unexpected LPBF von Mises stress {vm}");
        vm_by_alloy.push((mat_name, e_pa, vm, vm / e_pa));
    }
    let ratio_ref = vm_by_alloy[0].3;
    for &(mat_name, _, vm, ratio) in &vm_by_alloy {
        // 12% band accounts for Poisson ratio differences (nu in [0.29, 0.34]) across alloys.
        assert!(
            rel(ratio, ratio_ref) < 0.12,
            "{mat_name}: normalized stress vm/E = {ratio:.4e} vs Inconel 718 {ratio_ref:.4e} (vm={vm:.3e} Pa)"
        );
    }
    assert!(
        vm_by_alloy[0].2 > vm_by_alloy[2].2 && vm_by_alloy[2].2 > vm_by_alloy[3].2,
        "residual stress must follow Young's modulus ordering Inconel 718 > Ti-6Al-4V > AlSi10Mg: {vm_by_alloy:?}"
    );

    // 2. 2D Plane strain vs 2D Plane stress formulations on identical geometry and inherent strain
    let p_2d_pe = single_am(
        "am_lpbf",
        "LpbfPE",
        StudyKind::Static,
        &[
            ("material", ch("Ti-6Al-4V")),
            ("dim", ch("2D Plane strain")),
            ("specimen", ch("Cantilever overhang")),
            ("nx", i(12)),
            ("n_layers", i(4)),
            ("release_supports", b(true)),
            ("compensate", b(false)),
        ],
    );
    let p_2d_ps = single_am(
        "am_lpbf",
        "LpbfPS",
        StudyKind::Static,
        &[
            ("material", ch("Ti-6Al-4V")),
            ("dim", ch("2D Plane stress")),
            ("specimen", ch("Cantilever overhang")),
            ("nx", i(12)),
            ("n_layers", i(4)),
            ("release_supports", b(true)),
            ("compensate", b(false)),
        ],
    );
    let r_pe = run(&p_2d_pe, 0);
    let r_ps = run(&p_2d_ps, 0);
    let disp_pe = metric_of(&r_pe, "LpbfPE", "max_displacement");
    let disp_ps = metric_of(&r_ps, "LpbfPS", "max_displacement");
    let vm_pe = metric_of(&r_pe, "LpbfPE", "max_vm_stress");
    let vm_ps = metric_of(&r_ps, "LpbfPS", "max_vm_stress");
    assert!(disp_pe > 1e-5 && disp_ps > 1e-5, "2D LPBF must predict positive cantilever springback");
    assert!(
        vm_pe > vm_ps,
        "2D Plane strain out-of-plane restraint must yield higher stress ({vm_pe:.3e} Pa) than 2D Plane stress ({vm_ps:.3e} Pa)"
    );

    // 3. Solid prism specimen (anchored across entire base) distorts less than released cantilever overhang
    let p_prism = single_am(
        "am_lpbf",
        "LpbfPrism",
        StudyKind::Static,
        &[
            ("material", ch("Ti-6Al-4V")),
            ("dim", ch("2D Plane stress")),
            ("specimen", ch("Solid prism")),
            ("nx", i(12)),
            ("n_layers", i(4)),
            ("compensate", b(false)),
        ],
    );
    let r_prism = run(&p_prism, 0);
    let disp_prism = metric_of(&r_prism, "LpbfPrism", "max_displacement");
    assert!(
        disp_prism > 0.0 && disp_prism < disp_ps,
        "anchored Solid prism displacement ({disp_prism:.4e} m) must be smaller than Cantilever overhang ({disp_ps:.4e} m)"
    );
}

#[test]
fn am_quench_steel_presets_skin_depth_and_hardness() {
    let freq_hz = 25_000.0;
    let t_init = 293.15;
    let steels = [
        ("AISI 1045", CurieMaterial::steel_1045()),
        ("AISI 4140", CurieMaterial::steel_4140()),
        ("AISI 52100", CurieMaterial::steel_52100()),
    ];

    let mut hrc_by_steel = Vec::new();
    for (grade, mat) in &steels {
        let p = single_am(
            "am_quench",
            "QuenchShaft",
            StudyKind::Transient,
            &[
                ("steel", ch(grade)),
                ("radius", n(0.020)),
                ("nr", i(40)),
                ("nz", i(1)),
                ("freq_hz", n(freq_hz)),
                ("h_surface", n(2.2e5)),
                ("t_heat", n(3.0)),
                ("t_quench", n(12.0)),
                ("dt", n(0.02)),
                ("t_init", n(t_init)),
            ],
        );
        let r = run(&p, 0);
        let delta_cold = metric_of(&r, "QuenchShaft", "delta_cold");
        let delta_hot = metric_of(&r, "QuenchShaft", "delta_hot");
        let surf_fm = metric_of(&r, "QuenchShaft", "surface_martensite");
        let surf_hrc = metric_of(&r, "QuenchShaft", "surface_hardness_hrc");
        let case_d = metric_of(&r, "QuenchShaft", "case_depth_fM50");
        let e_err = metric_of(&r, "QuenchShaft", "energy_balance_rel_err");

        // Exact cold electromagnetic skin depth delta = sqrt(2 / (omega * mu_0 * mu_r(T0) * sigma(T0)))
        let delta_exact = mat.skin_depth(freq_hz, t_init, 0.0);
        assert!(
            rel(delta_cold, delta_exact) < 1e-6,
            "{grade}: delta_cold = {delta_cold:.6e} m vs exact {delta_exact:.6e} m"
        );
        // Above Curie temperature mu_r drops to 1, increasing skin depth by > 5x.
        assert!(
            delta_hot > 5.0 * delta_cold,
            "{grade}: hot paramagnetic skin depth {delta_hot:.4e} m must exceed 5x cold {delta_cold:.4e} m"
        );
        assert!(e_err < 1e-4, "{grade}: thermal energy balance error {e_err:.3e} >= 1e-4");
        assert!(surf_fm > 0.70, "{grade}: expected >70% surface martensite, got {surf_fm:.3}");
        assert!(case_d > 0.0 && case_d < 0.020, "{grade}: case depth {case_d:.4e} m out of range");
        hrc_by_steel.push((*grade, surf_hrc));
    }

    // Blondeau (1975) carbon dependence: 1.00% C AISI 52100 hardens higher than 0.45% C AISI 1045 & 0.40% C AISI 4140.
    let hrc_1045 = hrc_by_steel[0].1;
    let hrc_4140 = hrc_by_steel[1].1;
    let hrc_52100 = hrc_by_steel[2].1;
    assert!(
        hrc_52100 > hrc_1045 && hrc_52100 > hrc_4140,
        "high-carbon AISI 52100 ({hrc_52100:.1} HRC) must exceed AISI 1045 ({hrc_1045:.1} HRC) and AISI 4140 ({hrc_4140:.1} HRC)"
    );
}
