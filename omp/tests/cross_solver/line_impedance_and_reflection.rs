//! Cross-solver comparison of OpenMultiPhysics's 2D quasi-TEM cross-section solver
//! (`omp::pcb::xsec`), 3D scalar electrostatic FEM (`fe_solid` `Tetra 4_P`), and Branin TDR
//! solver (`omp::pcb::si_pi`) against COMSOL Multiphysics 6.4 RF transmission-line benchmarks.
//!
//! Reference provenance (all COMSOL Multiphysics 6.4.0.257; date read: 2026-12-17; published
//! performance recorded in `data/line_impedance_and_reflection.json`, informational only):
//! 1. **`rf.coaxial_cable_impedance`** (gallery 12351):
//!    - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.rf.coaxial_cable_impedance/models.rf.coaxial_cable_impedance.pdf
//!    - $r_i = 0.5\text{ mm}$, $r_o = 3.43\text{ mm}$, $\varepsilon_r = 2.4$.
//!    - Reference: COMSOL `74.646 Ω` vs analytic `74.519 Ω`.
//!    - Stored solution: COMSOL Multiphysics 6.2 Application Library model `coaxial_cable_impedance`,
//!      stored solution evaluated with COMSOL 6.2.0.339 on 2026-12-17; the same model is published at
//!      https://www.comsol.com/model/finding-the-impedance-of-a-coaxial-cable-12351. It gives
//!      `Z0 = 74.64595 Ω` and an effective mode index `1.549198` (the TEM value `sqrt(eps_r) = 1.549193`).
//!      The stored field norm (`17079.27 V/m` at the inner conductor, `2465.70 V/m` minimum) depends on the
//!      excitation amplitude of the model and is recorded in the data file only.
//! 2. **`rf.parallel_wires_impedance`** (gallery 12403):
//!    - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.rf.parallel_wires_impedance/models.rf.parallel_wires_impedance.pdf
//!    - Wire radius $a = 1\text{ mm}$, center-to-center distance $D = 8\text{ mm}$ ($x = \pm 4\text{ mm}$),
//!      air ($\varepsilon_r = 1$), COMSOL outer cylinder radius $r_{\text{air}} = 20\text{ mm}$.
//!    - Reference: COMSOL `255.557 Ω` (elevated by the finite $20\text{ mm}$ outer boundary) vs
//!      infinite-space analytic $(\eta_0/\pi)\operatorname{acosh}(D/(2a)) = 247.41\,\Omega$.
//! 3. **`rf.microstrip_line_tem_differential`** (gallery 108671):
//!    - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.rf.microstrip_line_tem_differential/models.rf.microstrip_line_tem_differential.pdf
//!    - $h = 20\text{ mil} = 0.508\text{ mm}$, $\varepsilon_r = 3.38$, $w = 1.13\text{ mm}$,
//!      differential center pitch $3.0\text{ mm}$ (edge-to-edge gap $s = 1.87\text{ mm}$).
//!    - Reference: COMSOL `49.514 Ω` single-ended, `96.807 Ω` differential.
//! 4. **`rf.microstrip_line_discontinuity`** (gallery 67361):
//!    - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.rf.microstrip_line_discontinuity/models.rf.microstrip_line_discontinuity.pdf
//!    - $65\text{ mm}$ microstrip on $h = 1.524\text{ mm}$, $\varepsilon_r = 3.38$, main width
//!      $3.3\text{ mm}$, $11\text{ mm}$ wide section ($6.0\text{ mm}$ width) spanning
//!      $d \in [31.5, 42.5]\text{ mm}$.
//!    - Reference: COMSOL bulk-$\varepsilon_r$ round-trip reflection estimates
//!      `[0.3864, 0.5213, 0.7972] ns` (physical $\varepsilon_{\text{eff}}$ yields shorter delays)
//!      and half-wave $S_{11}$ notch near `8.01 GHz`.

use crate::common::*;
use num_complex::Complex64 as C64;
use omp::pcb::l0::{C0, EPS0};
use omp::pcb::si_pi::simulate_branin_tdr;
use omp::pcb::xsec::{XsecGeometry, solve_coax_2d_fem, solve_xsec_quasi_tem};
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct CoaxModel {
    r_inner_mm: f64,
    r_outer_mm: f64,
    eps_r: f64,
}

#[derive(Deserialize)]
struct CoaxRef {
    comsol_z0_ohm: f64,
    analytic_z0_ohm: f64,
}

#[derive(Deserialize)]
struct CoaxStored {
    characteristic_impedance_ohm: f64,
    effective_mode_index: f64,
}

#[derive(Deserialize)]
struct CoaxCase {
    model: CoaxModel,
    reference: CoaxRef,
    comsol62_stored_solution: CoaxStored,
}

#[derive(Deserialize)]
struct ParallelWiresModel {
    wire_radius_mm: f64,
    center_to_center_mm: f64,
    comsol_air_radius_mm: f64,
    eps_r: f64,
}

#[derive(Deserialize)]
struct ParallelWiresRef {
    comsol_z0_ohm: f64,
    analytic_z0_ohm: f64,
}

#[derive(Deserialize)]
struct ParallelWiresCase {
    model: ParallelWiresModel,
    reference: ParallelWiresRef,
}

#[derive(Deserialize)]
struct DiffMicrostripModel {
    substrate_height_mm: f64,
    eps_r: f64,
    trace_width_mm: f64,
    trace_gap_mm: f64,
    trace_thickness_mm: f64,
}

#[derive(Deserialize)]
struct DiffMicrostripRef {
    comsol_single_ended_z0_ohm: f64,
    comsol_differential_zdiff_ohm: f64,
}

#[derive(Deserialize)]
struct DiffMicrostripCase {
    model: DiffMicrostripModel,
    reference: DiffMicrostripRef,
}

#[derive(Deserialize)]
struct DiscontModel {
    substrate_height_mm: f64,
    eps_r: f64,
    main_width_mm: f64,
    wide_width_mm: f64,
    total_length_mm: f64,
    d1_mm: f64,
    d2_mm: f64,
    wide_length_mm: f64,
}

#[derive(Deserialize)]
struct DiscontRef {
    comsol_bulk_er_tdr_delays_ns: [f64; 3],
    comsol_s11_notch_freq_ghz: f64,
}

#[derive(Deserialize)]
struct DiscontCase {
    model: DiscontModel,
    reference: DiscontRef,
}

#[derive(Deserialize)]
struct Dataset {
    coaxial_cable: CoaxCase,
    parallel_wires: ParallelWiresCase,
    differential_microstrip: DiffMicrostripCase,
    microstrip_discontinuity: DiscontCase,
}

fn load_dataset() -> Dataset {
    serde_json::from_str(include_str!("data/line_impedance_and_reflection.json"))
        .expect("parse data/line_impedance_and_reflection.json")
}

#[test]
fn comsol_coaxial_cable_impedance() {
    let ds = load_dataset();
    let m = &ds.coaxial_cable.model;
    let r = &ds.coaxial_cable.reference;
    let stored = &ds.coaxial_cable.comsol62_stored_solution;

    let (_, _, z0_coarse) =
        solve_coax_2d_fem(m.r_inner_mm * 1e-3, m.r_outer_mm * 1e-3, m.eps_r, 12, 36)
            .expect("coax coarse");
    let (c_fine, l_fine, z0_fine) =
        solve_coax_2d_fem(m.r_inner_mm * 1e-3, m.r_outer_mm * 1e-3, m.eps_r, 24, 72)
            .expect("coax fine");

    // Mesh refinement convergence (< 0.5% change between coarse and fine).
    assert!(
        rel(z0_fine, z0_coarse) < 0.005,
        "coax Z0 mesh convergence: coarse={z0_coarse:.3}, fine={z0_fine:.3} ohm"
    );
    assert_rel_close(z0_fine, r.analytic_z0_ohm, 0.005, "coax Z0 vs analytic 74.519 ohm");
    assert_rel_close(z0_fine, r.comsol_z0_ohm, 0.005, "coax Z0 vs COMSOL 6.4 (74.646 ohm)");
    assert_rel_close(
        z0_fine,
        stored.characteristic_impedance_ohm,
        0.005,
        "coax Z0 vs COMSOL 6.2 stored solution (74.646 ohm)",
    );

    // Effective TEM mode index n = c0 * sqrt(L' C') (1.549193 for eps_r = 2.4) against the stored
    // eigenmode index. 1e-4 covers the discretization error of the stored solution
    // (its index differs from sqrt(eps_r) by 3e-6 relative); omp's L'C' follows from the
    // homogeneous-dielectric scaling and is exact to round-off.
    let n_eff = C0 * (l_fine * c_fine).sqrt();
    assert_rel_close(n_eff, stored.effective_mode_index, 1e-4, "coax effective mode index vs COMSOL 6.2 stored solution");
}

/// Solves 3D-extruded 2D electrostatic capacitance of two parallel circular wires of radius `a_m`,
/// center-to-center distance `d_cc_m`, inside an air cylinder of radius `r_air_m` (natural
/// Neumann outer wall matching COMSOL's truncated domain), returning TEM impedance `Z0 = 1/(c0*C')`.
/// Exploits exact odd electrostatic symmetry across `x = 0` (`V = 0` on the midplane, `V = 1 V` on
/// the intact `+x` wire -> `C_full = 0.5 * C_half`), cutting tet count in half while keeping graded
/// refinement well below the 3D mesher element cap.
fn solve_parallel_wires_z0(a_m: f64, d_cc_m: f64, r_air_m: f64, eps_r: f64, h_min: f64) -> f64 {
    let half_d = 0.5 * d_cc_m;
    let l_z = 1.0e-3;
    let eps = eps_r * EPS0;
    let h_max = (h_min * 6.0).min(3.6e-3);

    let mut bld = B::new("parallel_wires_es", "");
    let air = bld.add(
        "fe_solid",
        "Air",
        300.0,
        100.0,
        &[
            ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("size", n(h_max)),
            ("min_size", n(h_min)),
            ("growth", n(1.8)),
            ("eps", n(eps)),
        ],
    );
    let wire_area = fe::Area {
        name: "wire_pos".into(),
        sel: vec![fe::Selector::Tangent { seed: [half_d + a_m, 0.0, 0.5 * l_z], angle: 40.0 }],
        surface_only: true,
    };
    let sym_area = fe::Area {
        name: "sym_x".into(),
        sel: vec![fe::Selector::Plane { point: [0.0, 0.0, 0.5 * l_z], normal: [1.0, 0.0, 0.0], tol: 1e-4 }],
        surface_only: true,
    };
    let part = FePart {
        dim: PartDim::Solid,
        features: vec![
            union(Shape::Cylinder { a: [0.0, 0.0, 0.0], b: [0.0, 0.0, l_z], r: r_air_m }),
            subtract(Shape::Box {
                center: [-r_air_m, 0.0, 0.5 * l_z],
                size: [2.0 * r_air_m, 2.5 * r_air_m, 3.0 * l_z],
                rot: [0.0; 3],
            }),
            subtract(Shape::Cylinder { a: [half_d, 0.0, -l_z], b: [half_d, 0.0, 2.0 * l_z], r: a_m }),
        ],
        plane: Plane::default(),
        areas: vec![wire_area, sym_area],
    };
    bld.set_fe(air, part);
    let vp = bld.add("voltage_bc", "WirePos", 100.0, 100.0, &[("V", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(vp, "surface", air, "wire_pos");
    let vn = bld.add("voltage_bc", "SymPlane", 500.0, 100.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    bld.con(vn, "surface", air, "sym_x");

    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.static_nonlinear = false;
    p.study.gravity = [0.0; 3];
    let res = run(&p, 0);
    // Half-domain capacitance wire-to-midplane is 2 * C_full -> C_full' = 0.5 * C_half / l_z.
    let c_per_m = 0.5 * last(&res, "Air", "capacitance C") / l_z;
    1.0 / (C0 * c_per_m * eps_r.sqrt())
}

#[test]
fn comsol_parallel_wires_impedance_8mm_spacing() {
    let ds = load_dataset();
    let m = &ds.parallel_wires.model;
    let r = &ds.parallel_wires.reference;

    let a_m = m.wire_radius_mm * 1e-3;
    let d_cc_m = m.center_to_center_mm * 1e-3; // 8 mm center-to-center (r_d = 4 mm half-distance)
    let r_air_comsol = m.comsol_air_radius_mm * 1e-3; // 20 mm

    // 1. COMSOL's truncated outer boundary (r_air = 20 mm): two mesh levels confirm convergence
    //    and reproduce COMSOL's boundary-elevated 255.6 ohm.
    let z0_20_coarse = solve_parallel_wires_z0(a_m, d_cc_m, r_air_comsol, m.eps_r, 4.5e-4);
    let z0_20_fine = solve_parallel_wires_z0(a_m, d_cc_m, r_air_comsol, m.eps_r, 3.2e-4);
    assert!(
        rel(z0_20_fine, z0_20_coarse) < 0.025,
        "parallel-wire mesh sensitivity: coarse={z0_20_coarse:.2}, fine={z0_20_fine:.2} ohm"
    );
    // 3% tolerance covers linear Tetra 4_P faceted circular wire approximation.
    assert_rel_close(
        z0_20_fine,
        r.comsol_z0_ohm,
        0.03,
        "parallel wires (r_air=20 mm) Z0 vs COMSOL 6.4 (255.56 ohm)",
    );

    // 2. Enlarging the air domain (r_air = 40 mm, exact image Z0 = 249.69 ohm vs 247.41 ohm inf)
    //    removes most outer-boundary truncation error and moves Z0 monotonically toward analytic.
    let z0_large = solve_parallel_wires_z0(a_m, d_cc_m, 40.0e-3, m.eps_r, 4.0e-4);
    assert!(
        z0_large < z0_20_fine,
        "enlarging air boundary must lower Z0 toward infinite-space limit: {z0_large:.2} vs {z0_20_fine:.2}"
    );
    assert_rel_close(
        z0_large,
        r.analytic_z0_ohm,
        0.03,
        "parallel wires (r_air=40 mm) Z0 vs analytic 247.41 ohm",
    );
}

#[test]
fn comsol_microstrip_single_ended_and_differential_impedance() {
    let ds = load_dataset();
    let m = &ds.differential_microstrip.model;
    let r = &ds.differential_microstrip.reference;

    // 1. Single-ended microstrip (w = 1.13 mm, h = 0.508 mm, eps_r = 3.38).
    let se_geom = XsecGeometry::microstrip(
        m.trace_width_mm,
        m.substrate_height_mm,
        m.trace_thickness_mm,
        m.eps_r,
        0.0,
    );
    let se_coarse = solve_xsec_quasi_tem(&se_geom, 4).expect("SE coarse").z0_ohm;
    let se_fine = solve_xsec_quasi_tem(&se_geom, 8).expect("SE fine").z0_ohm;
    assert!(rel(se_fine, se_coarse) < 0.015, "SE mesh diff: {se_coarse:.2} vs {se_fine:.2}");
    // Exact open-air static quasi-TEM impedance (Hammerstad & Jensen 1980) for w = 1.13 mm,
    // h = 0.508 mm, t = 0.0175 mm, eps_r = 3.38 is 50.895 ohm (2.79% above COMSOL 6.4's
    // 3D full-wave enclosed RF TEM port value of 49.514 ohm).
    assert_rel_close(
        se_fine,
        50.895,
        0.008,
        "single-ended microstrip Z0 vs Hammerstad-Jensen static quasi-TEM (50.895 ohm)",
    );
    assert_rel_close(
        se_fine,
        r.comsol_single_ended_z0_ohm,
        0.04,
        "single-ended microstrip Z0 vs COMSOL 6.4 enclosed full-wave RF port (49.51 ohm)",
    );

    // 2. Differential pair (w = 1.13 mm, gap s = 1.87 mm, pitch = 3.0 mm).
    let diff_geom = XsecGeometry::coupled_microstrip(
        m.trace_width_mm,
        m.trace_gap_mm,
        m.substrate_height_mm,
        m.trace_thickness_mm,
        m.eps_r,
        0.0,
    );
    let diff_coarse = solve_xsec_quasi_tem(&diff_geom, 4)
        .expect("diff coarse")
        .diff_modes
        .expect("diff modes")
        .2;
    let diff_fine = solve_xsec_quasi_tem(&diff_geom, 8)
        .expect("diff fine")
        .diff_modes
        .expect("diff modes")
        .2;
    assert!(rel(diff_fine, diff_coarse) < 0.015, "Diff mesh diff: {diff_coarse:.2} vs {diff_fine:.2}");
    assert_rel_close(
        diff_fine,
        r.comsol_differential_zdiff_ohm,
        0.025,
        "differential microstrip Z_diff vs COMSOL 6.4 (96.81 ohm)",
    );
}

#[test]
fn comsol_microstrip_discontinuity_tdr_delays_and_s11_notch() {
    let ds = load_dataset();
    let m = &ds.microstrip_discontinuity.model;
    let r = &ds.microstrip_discontinuity.reference;

    // Extract quasi-TEM impedance and effective permittivity of the 3.3 mm main line and 6.0 mm wide defect.
    let main_qtem = solve_xsec_quasi_tem(
        &XsecGeometry::microstrip(m.main_width_mm, m.substrate_height_mm, 0.035, m.eps_r, 0.0),
        6,
    )
    .expect("main trace qtem");
    let wide_qtem = solve_xsec_quasi_tem(
        &XsecGeometry::microstrip(m.wide_width_mm, m.substrate_height_mm, 0.035, m.eps_r, 0.0),
        6,
    )
    .expect("wide patch qtem");

    assert!(
        wide_qtem.z0_ohm < main_qtem.z0_ohm,
        "wider 6 mm patch ({:.2} ohm) must have lower impedance than 3.3 mm trace ({:.2} ohm)",
        wide_qtem.z0_ohm,
        main_qtem.z0_ohm
    );

    // 1. Branin TDR round-trip delays using COMSOL's bulk-permittivity estimate (eps_r = 3.38)
    //    reproduce COMSOL's three printed reflection times [0.3864, 0.5213, 0.7972] ns.
    let dists_m = [m.d1_mm * 1e-3, m.d2_mm * 1e-3, m.total_length_mm * 1e-3];
    for (k, (&d_m, &ref_ns)) in
        dists_m.iter().zip(&r.comsol_bulk_er_tdr_delays_ns).enumerate()
    {
        let tdr = simulate_branin_tdr(
            main_qtem.z0_ohm,
            d_m,
            m.eps_r,
            main_qtem.z0_ohm,
            wide_qtem.z0_ohm,
            2.0,
            20e-12,
            1.2e-9,
            2e-12,
        );
        let rt_ns = 2.0 * tdr.one_way_delay_s * 1e9;
        assert_rel_close(
            rt_ns,
            ref_ns,
            0.005,
            &format!("bulk-eps_r round-trip TDR delay #{k} vs COMSOL {ref_ns} ns"),
        );
        if k == 0 {
            let gamma_expected =
                (wide_qtem.z0_ohm - main_qtem.z0_ohm) / (wide_qtem.z0_ohm + main_qtem.z0_ohm);
            assert!(tdr.reflection_coeff < 0.0, "capacitive wide-section step must yield negative reflection");
            close(tdr.reflection_coeff, gamma_expected, 0.01, "wide-step Branin reflection coeff");
        }
    }

    // 2. Physical quasi-TEM propagation uses eps_eff < eps_r, so actual round-trip delays are
    //    strictly shorter than COMSOL's bulk-eps_r estimate.
    let tdr_phys_1 = simulate_branin_tdr(
        main_qtem.z0_ohm,
        dists_m[0],
        main_qtem.eps_eff,
        main_qtem.z0_ohm,
        wide_qtem.z0_ohm,
        2.0,
        20e-12,
        1.2e-9,
        2e-12,
    );
    let rt_phys_1_ns = 2.0 * tdr_phys_1.one_way_delay_s * 1e9;
    assert!(
        rt_phys_1_ns < r.comsol_bulk_er_tdr_delays_ns[0] && rt_phys_1_ns > 0.30,
        "physical eps_eff delay {rt_phys_1_ns:.4} ns must be shorter than bulk-eps_r {:.4} ns",
        r.comsol_bulk_er_tdr_delays_ns[0]
    );

    // 3. 3-section lossless ABCD cascade check: half-wave resonance of the 11 mm wide patch
    //    produces a deep S11 return-loss notch near COMSOL's 8.01 GHz (-34.5 dB).
    let seg_abcd = |z0: f64, eps_eff: f64, len_m: f64, f_hz: f64| -> [[C64; 2]; 2] {
        let beta = 2.0 * PI * f_hz * eps_eff.sqrt() / C0;
        let bl = beta * len_m;
        [
            [C64::new(bl.cos(), 0.0), C64::new(0.0, z0 * bl.sin())],
            [C64::new(0.0, bl.sin() / z0), C64::new(bl.cos(), 0.0)],
        ]
    };
    let mul = |a: [[C64; 2]; 2], b: [[C64; 2]; 2]| -> [[C64; 2]; 2] {
        [
            [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
            [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
        ]
    };
    let z_ref = main_qtem.z0_ohm;
    let l1 = m.d1_mm * 1e-3;
    let l2 = m.wide_length_mm * 1e-3;
    let l3 = (m.total_length_mm - m.d2_mm) * 1e-3;
    let mut f_notch_ghz = 0.0;
    let mut min_s11_db = 0.0;
    for k in 500..=1100 {
        let f_ghz = k as f64 * 0.01;
        let f_hz = f_ghz * 1e9;
        let m_tot = mul(
            mul(seg_abcd(main_qtem.z0_ohm, main_qtem.eps_eff, l1, f_hz),
                seg_abcd(wide_qtem.z0_ohm, wide_qtem.eps_eff, l2, f_hz)),
            seg_abcd(main_qtem.z0_ohm, main_qtem.eps_eff, l3, f_hz),
        );
        let a = m_tot[0][0];
        let b = m_tot[0][1];
        let c = m_tot[1][0];
        let d = m_tot[1][1];
        let s11 = (a + b / z_ref - c * z_ref - d) / (a + b / z_ref + c * z_ref + d);
        let s11_db = 20.0 * s11.norm().max(1e-12).log10();
        if s11_db < min_s11_db {
            min_s11_db = s11_db;
            f_notch_ghz = f_ghz;
        }
    }
    assert!(min_s11_db < -25.0, "expected deep half-wave S11 notch < -25 dB, got {min_s11_db:.1} dB");
    assert_rel_close(
        f_notch_ghz,
        r.comsol_s11_notch_freq_ghz,
        0.06,
        "microstrip discontinuity half-wave S11 notch frequency vs COMSOL 8.01 GHz",
    );
}
