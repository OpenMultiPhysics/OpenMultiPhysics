//! Cross-solver comparison of OpenMultiPhysics's 1D convected transfer-matrix duct acoustics
//! (`omp::acoustics1d::tmm`) and 2D/axisymmetric Helmholtz FEM eigenvalue solver
//! (`omp::fe::mesh` + `omp::pde::eigen::sym_eigs`) against COMSOL Multiphysics 6.4 and Ansys
//! Mechanical APDL 2026 R1 duct/silencer benchmarks.
//!
//! Reference provenance (date read: 2026-12-17; published performance recorded in
//! `data/ducts_and_silencers.json`, informational only):
//! 1. **COMSOL `aco.eigenmodes_in_muffler`** (6.4.0.257, gallery 8547):
//!    - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.aco.eigenmodes_in_muffler/models.aco.eigenmodes_in_muffler.pdf
//!    - Stadium chamber cross-section ($150\text{ mm}$ square + two $r = 75\text{ mm}$ semicircles).
//!    - Cutoff modes: COMSOL `635, 1210, 1240, 1467 Hz`.
//!    - Stored solution: COMSOL Multiphysics 6.2 Application Library model `eigenmodes_in_muffler`,
//!      stored solution evaluated with COMSOL 6.2.0.339 on 2026-12-17; the same model is published at
//!      https://www.comsol.com/model/eigenmodes-in-a-muffler-8547. The cut-on frequency
//!      `sqrt(omega^2 - kz^2 c^2) / (2 pi)` evaluated over the stored modes (out-of-plane wavenumber
//!      `kz = 15.4611 rad/m`) gives the distinct non-zero cross-section cut-on frequencies
//!      `635.306, 1209.638, 1239.668, 1467.296, 1792.055, 1899.187, 2256.900 Hz`; the stored set also
//!      holds the plane wave (0 Hz) and lists each value from `1467 Hz` upward twice (the duplicates are
//!      identical to 16 digits, so they are repeated entries, not distinct modes). All seven distinct
//!      values are compared; the first four are the values the model documentation prints.
//! 2. **COMSOL `aco.helmholtz_resonator_solvers`** (6.4.0.257, gallery 20263):
//!    - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.aco.helmholtz_resonator_solvers/models.aco.helmholtz_resonator_solvers.pdf
//!    - Neck $a = 0.01\text{ m}$, $L = 0.05\text{ m}$; spherical cavity $R_v = 0.05\text{ m}$;
//!      $c = 343\text{ m/s}$, $\gamma = 0.82$. Fundamental lumped Helmholtz resonance `175.28 Hz`;
//!      higher-order resonator evaluation point in Figure 6 at `1123.1 Hz`.
//! 3. **MAPDL Wu et al. (2016) intake resonator** (SpringerPlus 2016, open access):
//!    - Source: https://pmc.ncbi.nlm.nih.gov/articles/PMC4991986/
//!    - Side-branch Helmholtz resonator ($r_n = 8\text{ mm}$, $l_n = 20\text{ mm}$, $V = 90.65\text{ mL}$):
//!      transmission-loss peak at `516 Hz`.
//! 4. **Ansys MAPDL `VM297`** (2026 R1, Tsuji, Tsuchiya & Kagawa 2002):
//!    - Source: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM297.html
//!    - Expansion-chamber muffler ($r_d = 0.01\text{ m}, r_c = 0.02\text{ m}$, $L = 0.03 + 0.06 + 0.03\text{ m}$)
//!      with $M = 0.3$ mean flow ($c = 340\text{ m/s}$, $\rho = 1.2\text{ kg/m}^3$):
//!      peak resonance `2950 Hz` Ansys vs `3000 Hz` target; 3D `FLUID220` Robin pressure at $Z = 0.12\text{ m}$,
//!      $2000\text{ Hz}$: `1032.024 Pa` Ansys vs `1010 Pa` target.
//! 5. **COMSOL `aco.flow_duct`** (6.4.0.257, gallery 1371):
//!    - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.aco.flow_duct/models.aco.flow_duct.pdf
//!    - Lined curved aero-engine duct ($m = 10, \omega = 16, Z_w = 2 - i, M = 0$): COMSOL `51.0 dB`
//!      vs Rienstra & Eversman FEM `51.6 dB`. Note: curved axisymmetric azimuthal-$m$ modal port
//!      boundary conditions are not yet a native `omp` component; this test checks the cylindrical
//!      lined-duct complex dispersion bound (`~47 dB` at $R = r_i = 0.91705$) and documents the
//!      curved-bellmouth port gap.

use crate::common::*;
use num_complex::Complex64 as C;
use omp::acoustics1d::tmm::*;
use omp::pde::eigen::sym_eigs;
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct FlowDuctModel {
    azimuthal_mode_m: f64,
    omega: f64,
    zw_re: f64,
    zw_im: f64,
    z_inlet: f64,
    r_inlet: f64,
}

#[derive(Deserialize)]
struct FlowDuctRef {
    comsol_m0_lined_tl_db: f64,
    ref_fem_m0_lined_tl_db: f64,
}

#[derive(Deserialize)]
struct FlowDuctCase {
    model: FlowDuctModel,
    reference: FlowDuctRef,
}

#[derive(Deserialize)]
struct MufflerModesModel {
    square_side_m: f64,
    end_radius_m: f64,
    sound_speed_m_s: f64,
}

#[derive(Deserialize)]
struct MufflerModesRef {
    comsol_cutoff_freqs_hz: [f64; 4],
}

#[derive(Deserialize)]
struct MufflerModesStored {
    /// Distinct non-zero transverse cut-on frequencies from the stored solution, ascending [Hz].
    distinct_nonzero_cutoff_hz_sorted: Vec<f64>,
}

#[derive(Deserialize)]
struct MufflerModesCase {
    model: MufflerModesModel,
    reference: MufflerModesRef,
    comsol62_stored_solution: MufflerModesStored,
}

#[derive(Deserialize)]
struct HelmholtzModel {
    neck_radius_m: f64,
    neck_length_m: f64,
    cavity_radius_m: f64,
    sound_speed_m_s: f64,
    density_kg_m3: f64,
    end_correction_gamma: f64,
}

#[derive(Deserialize)]
struct HelmholtzRef {
    analytic_helmholtz_f0_hz: f64,
    #[allow(dead_code)]
    comsol_fig6_eval_freq_hz: f64,
}

#[derive(Deserialize)]
struct HelmholtzCase {
    model: HelmholtzModel,
    reference: HelmholtzRef,
}

#[derive(Deserialize)]
struct Wu2016Model {
    neck_radius_m: f64,
    neck_length_m: f64,
    cavity_volume_m3: f64,
    end_correction_gamma: f64,
    sound_speed_m_s: f64,
}

#[derive(Deserialize)]
struct Wu2016Ref {
    mapdl_tl_peak_hz: f64,
}

#[derive(Deserialize)]
struct Wu2016Case {
    model: Wu2016Model,
    reference: Wu2016Ref,
}

#[derive(Deserialize)]
struct Vm297Model {
    sound_speed_m_s: f64,
    density_kg_m3: f64,
    duct_radius_m: f64,
    chamber_radius_m: f64,
    inlet_length_m: f64,
    chamber_length_m: f64,
    outlet_length_m: f64,
    mach: f64,
    inlet_velocity_m_s: f64,
}

#[derive(Deserialize)]
struct Vm297Ref {
    ansys_peak_freq_hz: f64,
    target_peak_freq_hz: f64,
    #[allow(dead_code)]
    ansys_p_2000hz_pa: f64,
}

#[derive(Deserialize)]
struct Vm297Case {
    model: Vm297Model,
    reference: Vm297Ref,
}

#[derive(Deserialize)]
struct Dataset {
    flow_duct: FlowDuctCase,
    eigenmodes_in_muffler: MufflerModesCase,
    helmholtz_resonator: HelmholtzCase,
    wu2016_intake_resonator: Wu2016Case,
    mapdl_vm297: Vm297Case,
}

fn load_dataset() -> Dataset {
    serde_json::from_str(include_str!("data/ducts_and_silencers.json"))
        .expect("parse data/ducts_and_silencers.json")
}

/// Assembles P1 Tri3 Helmholtz stiffness `K = int grad(phi_i).grad(phi_j) dA` and mass
/// `M = int phi_i phi_j dA` on a 2D shell mesh and computes the lowest `n_nonzero` Neumann cutoff
/// frequencies `f = c * sqrt(lambda) / (2*pi)`.
fn solve_2d_neumann_modes(part: &FePart, h: f64, c_sound: f64, n_nonzero: usize) -> Vec<f64> {
    let mp = MeshParams { shape: ElemShape::Tri3, size: h, min_size: h, growth: 1.2 };
    let mesh = fe::mesh(part, &mp).expect("mesh 2D acoustic cross-section");
    let n = mesh.nodes.len();
    let mut k_trips = Vec::with_capacity(mesh.elems.len() * 9);
    let mut m_trips = Vec::with_capacity(mesh.elems.len() * 9);
    for tri in &mesh.elems {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = mesh.nodes[i0];
        let p1 = mesh.nodes[i1];
        let p2 = mesh.nodes[i2];
        let x10 = p1[0] - p0[0];
        let y10 = p1[1] - p0[1];
        let x20 = p2[0] - p0[0];
        let y20 = p2[1] - p0[1];
        let det = (x10 * y20 - y10 * x20).abs();
        if det <= 1e-18 {
            continue;
        }
        let area = 0.5 * det;
        // P1 shape gradients on triangle: grad N_a = (b_a, c_a) / (2*area).
        let gx = [(p1[1] - p2[1]) / det, (p2[1] - p0[1]) / det, (p0[1] - p1[1]) / det];
        let gy = [(p2[0] - p1[0]) / det, (p0[0] - p2[0]) / det, (p1[0] - p0[0]) / det];
        let idx = [i0 as u32, i1 as u32, i2 as u32];
        for a in 0..3 {
            for b in 0..3 {
                let ke = area * (gx[a] * gx[b] + gy[a] * gy[b]);
                let me = area * if a == b { 1.0 / 6.0 } else { 1.0 / 12.0 };
                k_trips.push((idx[a], idx[b], ke));
                m_trips.push((idx[a], idx[b], me));
            }
        }
    }

    // Shift slightly negative (-10.0) so K - sigma*M is strictly SPD despite the rigid constant mode.
    let eig = sym_eigs(n, &k_trips, &m_trips, n_nonzero + 2, -10.0, None, 1e-8, 200)
        .expect("sym_eigs muffler cross-section");
    eig.values
        .into_iter()
        .filter(|&lam| lam > 1.0)
        .take(n_nonzero)
        .map(|lam| c_sound * lam.sqrt() / (2.0 * PI))
        .collect()
}

#[test]
fn comsol_muffler_cross_section_eigenmodes() {
    let ds = load_dataset();
    let m = &ds.eigenmodes_in_muffler.model;
    let r = &ds.eigenmodes_in_muffler.reference;

    let half_s = 0.5 * m.square_side_m;
    let stadium = shell(
        vec![
            union(Shape::Rect {
                center: [0.0, 0.0],
                size: [m.square_side_m, m.square_side_m],
                angle: 0.0,
            }),
            union(Shape::Circle { center: [-half_s, 0.0], r: m.end_radius_m }),
            union(Shape::Circle { center: [half_s, 0.0], r: m.end_radius_m }),
        ],
        vec![],
    );

    // Seven distinct non-zero cut-on frequencies are stored (the next Neumann mode of the stadium
    // lies near 2370 Hz, well above the seventh at 2257 Hz).
    let stored = &ds.eigenmodes_in_muffler.comsol62_stored_solution.distinct_nonzero_cutoff_hz_sorted;
    assert_eq!(stored.len(), 7, "stored distinct cut-on frequency count");
    // The rounded values printed in the model documentation agree with the stored values.
    for k in 0..4 {
        assert_rel_close(
            stored[k],
            r.comsol_cutoff_freqs_hz[k],
            1e-3,
            &format!("stored vs documented muffler cutoff mode {}", k + 1),
        );
    }

    let n_modes = stored.len();
    let f_coarse = solve_2d_neumann_modes(&stadium, 0.015, m.sound_speed_m_s, 4);
    let f_fine = solve_2d_neumann_modes(&stadium, 0.008, m.sound_speed_m_s, n_modes);
    assert_eq!(f_fine.len(), n_modes, "expected {n_modes} transverse cutoff modes");

    for k in 0..4 {
        assert!(
            rel(f_fine[k], f_coarse[k]) < 0.015,
            "mode {} mesh convergence: coarse={:.1}, fine={:.1} Hz",
            k + 1,
            f_coarse[k],
            f_fine[k]
        );
    }
    // 1.5% tolerance covers P1 linear vs COMSOL quadratic elements and curved semicircle faceting.
    // For P1 at h = 8 mm the eigenvalue error is about (k h)^2 / 12 (0.9% at the seventh mode,
    // k = 41 rad/m), i.e. about 0.5% in frequency, so the same tolerance holds for all seven modes.
    for k in 0..n_modes {
        assert_rel_close(
            f_fine[k],
            stored[k],
            0.015,
            &format!("muffler cutoff mode {} vs COMSOL 6.2 stored solution", k + 1),
        );
    }
}

#[test]
fn comsol_helmholtz_resonator_and_wu2016_intake_resonator() {
    let ds = load_dataset();

    // 1. COMSOL aco.helmholtz_resonator_solvers (a=0.01 m, L=0.05 m, Rv=0.05 m, c=343 m/s, gamma=0.82).
    let hm = &ds.helmholtz_resonator.model;
    let hr = &ds.helmholtz_resonator.reference;
    let gas_h = Gas {
        rho: hm.density_kg_m3,
        c: hm.sound_speed_m_s,
        mu: 1.81e-5,
        gamma: 1.4,
        pr: 0.707,
        p0: 101325.0,
    };
    let vol_sphere = (4.0 / 3.0) * PI * hm.cavity_radius_m.powi(3);
    let f0_formula = helmholtz_f0(
        &gas_h,
        2.0 * hm.neck_radius_m,
        hm.neck_length_m,
        vol_sphere,
        hm.end_correction_gamma,
    );
    assert_rel_close(
        f0_formula,
        hr.analytic_helmholtz_f0_hz,
        1e-3,
        "COMSOL Helmholtz resonator f_theo",
    );

    // Side-branch TMM sweep locates the identical Helmholtz resonance peak.
    let muf_h = Muffler {
        gas: gas_h,
        mach_in: 0.0,
        elems: vec![
            Element::Pipe { sec: Section::Circle { d: 0.05 }, len: 0.1, loss: Loss::None },
            Element::Helmholtz {
                neck_d: 2.0 * hm.neck_radius_m,
                neck_len: hm.neck_length_m,
                volume: vol_sphere,
                end_corr: hm.end_correction_gamma,
                visc: false,
            },
            Element::Pipe { sec: Section::Circle { d: 0.05 }, len: 0.1, loss: Loss::None },
        ],
        source: Source::Anechoic,
        end: EndKind::Anechoic,
    };
    let (f_peak_h, tl_h) = (0..=800)
        .map(|k| 140.0 + 0.1 * k as f64)
        .map(|f| (f, muf_h.response(f).unwrap().tl))
        .fold((0.0, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a });
    assert_rel_close(f_peak_h, hr.analytic_helmholtz_f0_hz, 0.002, "TMM Helmholtz peak vs COMSOL f_theo");
    assert!(tl_h > 40.0, "lossless Helmholtz resonator TL peak {tl_h:.1} dB should exceed 40 dB");

    // 2. MAPDL Wu et al. (2016) intake resonator: side-branch Helmholtz TL peak at 516 Hz.
    let wm = &ds.wu2016_intake_resonator.model;
    let wr = &ds.wu2016_intake_resonator.reference;
    let gas_w = Gas::air(293.15, 101325.0);
    let make_wu = |visc: bool| Muffler {
        gas: Gas { c: wm.sound_speed_m_s, ..gas_w },
        mach_in: 0.0,
        elems: vec![
            Element::Pipe { sec: Section::Circle { d: 0.05 }, len: 0.1, loss: Loss::None },
            Element::Helmholtz {
                neck_d: 2.0 * wm.neck_radius_m,
                neck_len: wm.neck_length_m,
                volume: wm.cavity_volume_m3,
                end_corr: wm.end_correction_gamma,
                visc,
            },
            Element::Pipe { sec: Section::Circle { d: 0.05 }, len: 0.1, loss: Loss::None },
        ],
        source: Source::Anechoic,
        end: EndKind::Anechoic,
    };
    let peak_of = |muf: &Muffler| {
        (0..=800)
            .map(|k| 450.0 + 0.2 * k as f64)
            .map(|f| (f, muf.response(f).unwrap().tl))
            .fold((0.0, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a })
    };
    let (f_wu_lossless, tl_wu_lossless) = peak_of(&make_wu(false));
    let (f_wu_visc, tl_wu_visc) = peak_of(&make_wu(true));
    assert_rel_close(f_wu_lossless, wr.mapdl_tl_peak_hz, 0.01, "Wu 2016 lossless TL peak vs 516 Hz");
    assert_rel_close(f_wu_visc, wr.mapdl_tl_peak_hz, 0.01, "Wu 2016 viscous TL peak vs 516 Hz");
    assert!(tl_wu_lossless > tl_wu_visc && tl_wu_visc > 15.0);
}

#[test]
fn mapdl_vm297_expansion_muffler_with_mean_flow() {
    let ds = load_dataset();
    let m = &ds.mapdl_vm297.model;
    let r = &ds.mapdl_vm297.reference;

    let gas = Gas {
        rho: m.density_kg_m3,
        c: m.sound_speed_m_s,
        mu: 1.81e-5,
        gamma: 1.4,
        pr: 0.707,
        p0: 101325.0,
    };
    let d_duct = 2.0 * m.duct_radius_m;
    let d_cham = 2.0 * m.chamber_radius_m;
    let s_duct = PI * m.duct_radius_m.powi(2);

    // 1. Physical continuity-conserving 1D TMM (`Muffler` with mach_in = 0.3 -> M_chamber = 0.075)
    //    and flanged open-end radiation impedance.
    let muf = Muffler {
        gas,
        mach_in: m.mach,
        elems: vec![
            Element::Pipe { sec: Section::Circle { d: d_duct }, len: m.inlet_length_m, loss: Loss::None },
            Element::Chamber {
                d_in: d_duct,
                d_c: d_cham,
                d_out: d_duct,
                len: m.chamber_length_m,
                ext_in: 0.0,
                ext_out: 0.0,
                loss: Loss::None,
            },
            Element::Pipe { sec: Section::Circle { d: d_duct }, len: m.outlet_length_m, loss: Loss::None },
        ],
        source: Source::ConstantVelocity,
        end: EndKind::Flanged,
    };

    // Sweep 100..5000 Hz at two frequency resolutions (df = 25 Hz coarse vs df = 5 Hz fine) for
    // the outlet pressure amplitude |p_out| = |Q_in / (T_21 + T_22 / Z_end)|.
    let find_peak = |df: f64| -> f64 {
        let n_pts = ((5000.0 - 100.0) / df).round() as usize;
        let q_in = s_duct * m.inlet_velocity_m_s;
        let mut best_f = 0.0;
        let mut best_p = 0.0;
        for k in 0..=n_pts {
            let f = 100.0 + df * k as f64;
            let resp = muf.response(f).expect("VM297 TMM response");
            let ka = 2.0 * PI * f * m.duct_radius_m / m.sound_speed_m_s;
            let z_c = gas.rho * gas.c / s_duct;
            let z_end = z_c * C::new(0.5 * ka * ka, (8.0 / (3.0 * PI)) * ka);
            let p_out = (C::new(q_in, 0.0) / (resp.t[2] + resp.t[3] / z_end)).norm();
            if p_out > best_p {
                best_p = p_out;
                best_f = f;
            }
        }
        best_f
    };

    let f_coarse = find_peak(25.0);
    let f_fine = find_peak(5.0);
    assert!(rel(f_fine, f_coarse) < 0.01, "VM297 sweep convergence: {f_coarse} vs {f_fine} Hz");
    // 6.5% tolerance covers continuity-conserving M_chamber = 0.075 in 1D TMM vs Ansys VM297's
    // uniform M = 0.3 background flow across the entire 3D chamber.
    assert_rel_close(f_fine, r.ansys_peak_freq_hz, 0.065, "VM297 TMM peak vs Ansys 2950 Hz");
    assert_rel_close(f_fine, r.target_peak_freq_hz, 0.065, "VM297 TMM peak vs Tsuji 3000 Hz");

    // 2. Direct uniform-M = 0.3 convected TMM chain (matching VM297's uniform M = 0.3 assumption)
    //    reproduces 2950-3000 Hz within 1.5%.
    let s_cham = PI * m.chamber_radius_m.powi(2);
    let duct_tm = |s: f64, len: f64, mach: f64, f: f64| -> Tm {
        let k = 2.0 * PI * f / gas.c;
        let kc = k / (1.0 - mach * mach);
        let zc = gas.rho * gas.c / s;
        let ph = C::from_polar(1.0, -mach * kc * len);
        [
            ph * (kc * len).cos(),
            ph * C::new(0.0, zc * (kc * len).sin()),
            ph * C::new(0.0, (kc * len).sin() / zc),
            ph * (kc * len).cos(),
        ]
    };
    let mut best_f_unif = 0.0;
    let mut best_p_unif = 0.0;
    let j1 = area_change(&gas, s_duct, s_cham, m.mach, m.mach);
    let j2 = area_change(&gas, s_cham, s_duct, m.mach, m.mach);
    for k in 0..=980 {
        let f = 100.0 + 5.0 * k as f64;
        let t = mul(
            mul(
                mul(mul(duct_tm(s_duct, m.inlet_length_m, m.mach, f), j1), duct_tm(s_cham, m.chamber_length_m, m.mach, f)),
                j2,
            ),
            duct_tm(s_duct, m.outlet_length_m, m.mach, f),
        );
        let ka = 2.0 * PI * f * m.duct_radius_m / gas.c;
        let z_end = (gas.rho * gas.c / s_duct) * C::new(0.5 * ka * ka, (8.0 / (3.0 * PI)) * ka);
        let p_out = (C::new(s_duct * m.inlet_velocity_m_s, 0.0) / (t[2] + t[3] / z_end)).norm();
        if p_out > best_p_unif {
            best_p_unif = p_out;
            best_f_unif = f;
        }
    }
    assert_rel_close(best_f_unif, r.ansys_peak_freq_hz, 0.015, "VM297 uniform-M=0.3 peak vs Ansys 2950 Hz");
    assert_rel_close(best_f_unif, r.target_peak_freq_hz, 0.015, "VM297 uniform-M=0.3 peak vs Tsuji 3000 Hz");
}

#[test]
fn comsol_flow_duct_lined_azimuthal_mode_attenuation_bound() {
    let ds = load_dataset();
    let m = &ds.flow_duct.model;
    let r = &ds.flow_duct.reference;

    // First-order cylindrical lined-duct modal attenuation for the (m=10, n=1) spinning mode
    // (hard-wall Bessel zero j'_{10,1} = 11.770877, wall admittance beta = 1 / Zw) at the inlet
    // throat radius r_inlet = 0.91705 over axial length z_inlet = 1.86393.
    let j10p = 11.77087667_f64;
    let beta = C::new(1.0, 0.0) / C::new(m.zw_re, m.zw_im);
    let kr0 = j10p / m.r_inlet;
    let dkr2 = C::new(0.0, -2.0 * m.omega) * beta
        / (m.r_inlet * (1.0 - (m.azimuthal_mode_m / j10p).powi(2)));
    let kz = (C::new(m.omega * m.omega - kr0 * kr0, 0.0) - dkr2).sqrt();
    let tl_cyl_db = 20.0 * (kz.im.abs() * m.z_inlet).exp().log10();

    // Cylindrical constant-radius bound (~47.0 dB) lies within 10% of the curved bellmouth COMSOL
    // (51.0 dB) and Rienstra & Eversman FEM (51.6 dB) solutions; exact curved-wall azimuthal-mode
    // port BCs remain a solver gap to be added for full 2D axisymmetric comparison.
    assert_rel_close(tl_cyl_db, r.comsol_m0_lined_tl_db, 0.10, "lined duct m=10 TL bound vs COMSOL 51.0 dB");
    assert_rel_close(tl_cyl_db, r.ref_fem_m0_lined_tl_db, 0.10, "lined duct m=10 TL bound vs FEM 51.6 dB");
}
