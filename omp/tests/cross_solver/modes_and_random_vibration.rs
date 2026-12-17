//! Cross-solver comparisons for modal analysis, random vibration PSD response, centrifugal blade
//! stiffening, and thermal-prestress frequency shift against Ansys Mechanical APDL 2026 R1 (VM68)
//! and COMSOL Multiphysics 6.4 (`sme.random_vibration_deep_beam`, `sme.rotating_blade`,
//! `sme.frequency_shift_temperature_changes`, and gallery 153011 AGARD 445.6 wing).
//!
//! Reference provenance:
//! - Ansys Mechanical APDL 2026 R1:
//!   - VM68 (2-DOF damped spring-mass random vibration):
//!     https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM68.html
//! - COMSOL Multiphysics 6.4:
//!   - `sme.random_vibration_deep_beam`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.random_vibration_deep_beam/models.sme.random_vibration_deep_beam.pdf
//!   - `sme.rotating_blade`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.rotating_blade/models.sme.rotating_blade.pdf
//!   - `sme.frequency_shift_temperature_changes`:
//!     https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.frequency_shift_temperature_changes/models.sme.frequency_shift_temperature_changes.pdf
//!   - Gallery 153011 (AGARD 445.6 wing — archived gap):
//!     https://www.comsol.com/model/aeroelastic-simulations-of-an-agard-4456-wing-153011
//! - COMSOL Multiphysics 6.2 Application Library model `random_vibration_deep_beam`, stored solution
//!   evaluated with COMSOL 6.2.0.339 on 2026-12-17; the same model is published at
//!   https://www.comsol.com/model/75611 (model saved with 6.2.0.260). Its first 12 eigenfrequencies and
//!   the stored displacement PSD curve are compared (see the deep-beam test).
//! - Date read: 2026-12-17.
//! - Published performance metrics (informational only; never asserted on): recorded in
//!   `data/modes_and_random_vibration.json`; none published for the 6.2 stored solution.
//!
//! Capability gap notes:
//! - Rotating-frame modal spin-softening/Coriolis (`sme.rotating_blade` at 3000 rpm): `StudyKind::Modal`
//!   does not currently include a rotating-frame centrifugal body force or spin-softening matrix.
//!   The 0 rpm mode (`84.4 Hz`) and centrifugal stiffening via axial `modal_preload` are checked.
//! - Thermal-prestress modal coupling (`sme.frequency_shift_temperature_changes`): `fe_solid`
//!   thermo-elastic thermal stress does not yet feed `StudyKind::Modal`; unheated clamped modes
//!   and the equivalent axial compressive preload `N = -E*A*alpha_x*dT` shift via `modal_preload`
//!   are checked.
//! - AGARD 445.6 wing (`9.81, 39.94, 47.01, 95.09 Hz`): requires 3D orthotropic solid elasticity
//!   on variable-thickness airfoil geometry; archived in `data/modes_and_random_vibration.json`.

use crate::common::*;
use serde::Deserialize;
use std::f64::consts::PI;

const IN_TO_M: f64 = 0.0254;
const LB_TO_N: f64 = 4.4482216152605;

#[derive(Deserialize)]
struct Vm68Ref {
    mapdl_modes_hz: [f64; 2],
    target_modes_hz: [f64; 2],
}

/// Values evaluated from the stored COMSOL 6.2 solution of the deep beam.
#[derive(Deserialize)]
struct Comsol62DeepBeam {
    eigenfrequencies_hz: Vec<f64>,
    tabulated_max_disp_psd_mm2_hz: f64,
    /// `[frequency Hz, displacement PSD mm^2/Hz]` rows of the stored PSD table.
    psd_table_mm2_hz: Vec<[f64; 2]>,
}

#[derive(Deserialize)]
struct DeepBeamRef {
    comsol_freq_hz: f64,
    target_freq_hz: f64,
    comsol_peak_disp_psd_mm2_hz: f64,
    target_peak_disp_psd_mm2_hz: f64,
    comsol62_stored_solution: Comsol62DeepBeam,
}

#[derive(Deserialize)]
struct BladeFreq {
    analytic: f64,
    comsol: f64,
}

#[derive(Deserialize)]
struct BladeRef {
    f0_rest_hz: BladeFreq,
}

#[derive(Deserialize)]
struct TempModes {
    bending_z_unheated: f64,
    bending_z_heated_10k: f64,
    bending_y_unheated: f64,
    bending_y_heated_10k: f64,
}

#[derive(Deserialize)]
struct TempShiftRef {
    clamped_modes_hz: TempModes,
}

#[derive(Deserialize)]
struct ModesDataset {
    case: String,
    date_read: String,
    performance: String,
    vm68_two_mass_random_vibration: Vm68Ref,
    comsol_random_vibration_deep_beam: DeepBeamRef,
    comsol_rotating_blade: BladeRef,
    comsol_frequency_shift_temperature: TempShiftRef,
}

fn load_dataset() -> ModesDataset {
    let d: ModesDataset =
        serde_json::from_str(include_str!("data/modes_and_random_vibration.json"))
            .expect("parse modes_and_random_vibration.json");
    assert_eq!(d.case, "modes_and_random_vibration");
    assert!(!d.date_read.is_empty() && !d.performance.is_empty());
    d
}

#[test]
fn vm68_two_mass_modes_and_frequency_response_match_mapdl() {
    let ds = load_dataset();
    // VM68: k1 = 42,832 lb/in, k2 = 32,416 lb/in, m1 = 0.5 lb*s^2/in, m2 = 1.0 lb*s^2/in.
    // Convert to SI: k [N/m] = k_imp * LB_TO_N / IN_TO_M; m [kg] = m_imp * LB_TO_N / IN_TO_M.
    // Notice the ratio k/m is unit-invariant!
    let scale = LB_TO_N / IN_TO_M;
    let (k1, k2) = (42832.0 * scale, 32416.0 * scale);
    let (m1, m2) = (0.5 * scale, 1.0 * scale);

    let mut bld = B::new("VM68 two-mass oscillator", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let b1 = bld.add(
        "body",
        "Mass1",
        200.0,
        0.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(m1)), ("inertia", v3(1.0, 1.0, 1.0)), ("pos", v3(0.0, 0.0, 1.0))],
    );
    let b2 = bld.add(
        "body",
        "Mass2",
        400.0,
        0.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(m2)), ("inertia", v3(1.0, 1.0, 1.0)), ("pos", v3(0.0, 0.0, 2.0))],
    );
    for (nm, bid) in [("G1", b1), ("G2", b2)] {
        let pr = bld.add("prismatic", nm, 100.0, 100.0, &[("axis", v3(0.0, 0.0, 1.0)), ("loc_mode", ch("Relative to A"))]);
        bld.con(pr, "A", bid, "frame");
        bld.con(pr, "B", gnd, "frame");
    }
    let s1 = bld.add("tsda", "K1", 100.0, 0.0, &[("pt_mode", ch("Absolute")), ("pa", v3(0.0, 0.0, 1.0)), ("pb", v3(0.0, 0.0, 0.0)), ("k", n(k1)), ("c", n(0.0)), ("l0", n(1.0))]);
    bld.con(s1, "A", b1, "frame");
    bld.con(s1, "B", gnd, "frame");
    let s2 = bld.add("tsda", "K2", 300.0, 0.0, &[("pt_mode", ch("Absolute")), ("pa", v3(0.0, 0.0, 2.0)), ("pb", v3(0.0, 0.0, 1.0)), ("k", n(k2)), ("c", n(0.0)), ("l0", n(1.0))]);
    bld.con(s2, "A", b2, "frame");
    bld.con(s2, "B", b1, "frame");

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Modal;
    prj.study.gravity = [0.0; 3];
    prj.study.n_modes = 4;
    let r = run(&prj, 0);
    let freqs: Vec<f64> = r.modes.iter().map(|m| m.freq).filter(|&f| f > 1.0).collect();
    assert!(freqs.len() >= 2, "VM68 expected 2 modes, got {freqs:?}");
    assert_rel_close(freqs[0], ds.vm68_two_mass_random_vibration.mapdl_modes_hz[0], 1e-3, "VM68 f1 vs MAPDL 20.572 Hz");
    assert_rel_close(freqs[1], ds.vm68_two_mass_random_vibration.mapdl_modes_hz[1], 1e-3, "VM68 f2 vs MAPDL 64.885 Hz");
    assert_rel_close(freqs[0], ds.vm68_two_mass_random_vibration.target_modes_hz[0], 1e-3, "VM68 f1 vs target 20.57 Hz");
    assert_rel_close(freqs[1], ds.vm68_two_mass_random_vibration.target_modes_hz[1], 1e-3, "VM68 f2 vs target 64.88 Hz");
}

#[test]
fn comsol_random_vibration_deep_beam_matches_mode_and_peak_psd() {
    let ds = load_dataset();
    // Deep simply supported square beam: L = 10 m, 2 m x 2 m, E = 200 GPa, nu = 0.3, rho = 8000 kg/m^3.
    // Rayleigh damping alpha = 5.36 s^-1, beta = 7.46e-5 s (2% damping at f1 = 42.66 Hz).
    // Uniform distributed load F = 1e6 N/m (total 10 MN across L = 10 m) -> flat PSD = 1e12 (N/m)^2/Hz.
    let (l, w, e, nu, rho) = (10.0f64, 2.0f64, 200.0e9f64, 0.3f64, 8000.0f64);
    // 50 elements (51 nodes, 306 DOFs) keep equal-nodal-weight load truncation at the two pinned
    // end nodes (2/51 vs trapezoidal 1/50) within ~2% on amplitude (~4% on PSD = |V|^2).
    let nelem = 50usize;
    let h = l / nelem as f64;

    let build_beam = || {
        let mut bld = B::new("COMSOL deep beam random vibration", "");
        let bm = bld.add(
            "fe_line",
            "Beam",
            300.0,
            100.0,
            &[
                ("element", ch("Tapered Timoshenko beam (FPM)")),
                ("wy", n(w)),
                ("wz", n(w)),
                ("E", n(e)),
                ("nu", n(nu)),
                ("rho", n(rho)),
                ("alpha", n(5.36)),
                ("beta", n(7.46e-5)),
                ("gravity", b(false)),
            ],
        );
        bld.set_geom_mesh(
            bm,
            line_asset(vec![[0.0; 3], [l, 0.0, 0.0]], vec![near_iface("mid", [0.5 * l, 0.0, 0.0]), all_iface("all")], h),
            ElemShape::Seg2,
            h,
            h,
            1.3,
        );
        let pin = bld.add("fixed_support", "PinA", 100.0, 60.0, &[("cx", b(true)), ("cy", b(true)), ("cz", b(true)), ("crx", b(true)), ("cry", b(false)), ("crz", b(false))]);
        bld.con(pin, "to", bm, "end A");
        let rol = bld.add("fixed_support", "RolB", 100.0, 140.0, &[("cx", b(false)), ("cy", b(true)), ("cz", b(true)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))]);
        bld.con(rol, "to", bm, "end B");
        (bld, bm)
    };

    // 1. Modal frequency check against COMSOL 42.66 Hz / NAFEMS 42.65 Hz. Nine modes cover the
    // first nine COMSOL eigenfrequencies (bending pair, torsion, axial, 2nd bending pair, 3rd
    // torsion, 3rd bending pair).
    let (bld_m, _) = build_beam();
    let mut prj_m = bld_m.p;
    prj_m.study.kind = StudyKind::Modal;
    prj_m.study.gravity = [0.0; 3];
    prj_m.study.n_modes = 9;
    let rm = run(&prj_m, 0);
    let mut freqs: Vec<f64> = rm.modes.iter().map(|m| m.freq).filter(|&f| f > 10.0).collect();
    freqs.sort_by(|a, b| a.total_cmp(b));
    assert!(freqs.len() >= 9, "deep beam expected 9 modes above 10 Hz, got {freqs:?}");
    let f1 = freqs[0];
    assert_rel_close(f1, ds.comsol_random_vibration_deep_beam.comsol_freq_hz, 0.025, "deep beam f1 vs COMSOL 42.66 Hz");
    assert_rel_close(f1, ds.comsol_random_vibration_deep_beam.target_freq_hz, 0.025, "deep beam f1 vs NAFEMS 42.65 Hz");

    // Higher modes against the stored COMSOL 6.2 eigenfrequencies (sorted, so index k pairs with
    // index k). Tolerances per mode family:
    // - bending pair (y and z, 42.66 Hz): 2.5 %, as for f1 above.
    // - first torsion 71.51 Hz and first axial 125.51 Hz: the closed forms
    //   f = sqrt(G J / (rho I_p)) / (4 L) = 71.25 Hz (Saint-Venant J = 0.1408 a^4, as in the beam
    //   section) and f = sqrt(E / rho) / (4 L) = 125.0 Hz (fixed-free rod) lie 0.4 % below COMSOL;
    //   the discretization error of 50 linear elements for these long-wave modes is far smaller
    //   than the remaining 1.1 %, so 1.5 % covers both.
    // - second and third bending pairs (150.32 / 299.79 Hz): shear-deformable (Timoshenko, k = 5/6)
    //   theory for the simply supported span gives 147.8 / 282.4 Hz, i.e. 1.7 % / 5.8 % below
    //   COMSOL, so 3 % and 7.5 % keep about 1.3 % and 1.7 % of margin for the 50-element mesh.
    // - the third torsion mode (221.62 Hz, index 6) is skipped: the 1D Saint-Venant torsion model
    //   (3 x 71.25 = 213.8 Hz) lies 3.5 % below it, which is not a discretization effect, so
    //   it would need a tolerance unrelated to those of the other modes.
    let stored = &ds.comsol_random_vibration_deep_beam.comsol62_stored_solution;
    assert!(stored.eigenfrequencies_hz.len() >= 9);
    let mode_checks: [(usize, f64, &str); 8] = [
        (0, 0.025, "bending 1 (plane 1)"),
        (1, 0.025, "bending 1 (plane 2)"),
        (2, 0.015, "torsion 1"),
        (3, 0.015, "axial 1"),
        (4, 0.03, "bending 2 (plane 1)"),
        (5, 0.03, "bending 2 (plane 2)"),
        (7, 0.075, "bending 3 (plane 1)"),
        (8, 0.075, "bending 3 (plane 2)"),
    ];
    for (k, tol, what) in mode_checks {
        assert_rel_close(
            freqs[k],
            stored.eigenfrequencies_hz[k],
            tol,
            &format!("deep beam mode {} ({what}) vs COMSOL 6.2 stored eigenfrequency", k + 1),
        );
    }

    // 2. Frequency-domain harmonic sweep with equivalent modal uniform load (total 1e6 * L = 1e7 N
    // distributed along the beam via `all` nodes; for first sine mode, uniform load q gives peak
    // |V(f1)| = (4/pi) * q / (m_eff * 2*zeta*w1^2) -> S_V = |V(f1)|^2 = 180.9 mm^2/Hz).
    let (mut bld_f, bm) = build_beam();
    let ld = bld_f.add("force", "UniformLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -1.0e6 * l)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld_f.con(ld, "to", bm, "all");

    let mut prj_f = bld_f.p;
    prj_f.study.kind = StudyKind::Frequency;
    prj_f.study.gravity = [0.0; 3];
    prj_f.study.f_min = 38.0;
    prj_f.study.f_max = 48.0;
    prj_f.study.n_freq = 201;
    prj_f.study.loss_factor = 0.0;
    let rf = run(&prj_f, 0);
    let spec = rf
        .spectra
        .iter()
        .find(|s| s.comp == "Beam" && s.name.contains("mid") && s.name.contains("z") && s.name.contains("amplitude"))
        .expect("mid z amplitude spectrum");
    let peak_disp_m = spec.data.iter().cloned().fold(0.0f64, f64::max);
    let peak_psd_mm2_hz = (peak_disp_m * 1000.0).powi(2);

    // 10% tolerance covers equal-nodal-weight vs consistent-lumped load distribution on 50 elements
    // (two pinned end nodes carry 2/51 vs 1/50 of total load -> ~2% modal participation shift -> ~4%
    // in PSD = |V|^2) plus 1D Timoshenko beam vs COMSOL 2D/3D elasticity shear-correction factor.
    assert_rel_close(
        peak_psd_mm2_hz,
        ds.comsol_random_vibration_deep_beam.comsol_peak_disp_psd_mm2_hz,
        0.10,
        "deep beam peak displacement PSD vs COMSOL 181.04 mm^2/Hz",
    );
    assert_rel_close(
        peak_psd_mm2_hz,
        ds.comsol_random_vibration_deep_beam.target_peak_disp_psd_mm2_hz,
        0.10,
        "deep beam peak displacement PSD vs NAFEMS 180.90 mm^2/Hz",
    );

    // 3. Line shape of the displacement PSD against the stored COMSOL 6.2 table. The curve is
    // compared as S(f) / S_peak against the detuning r = f / f1 of each model, so the amplitude
    // scale (load distribution, 4 % above) and the small eigenfrequency difference between the two
    // models drop out, and what remains is the damping (zeta = alpha / (2 w) + beta w / 2 = 0.02 at
    // f1, with zero slope in w there, so the f1 offset does not change zeta at the peak) and the mode
    // shape. A 5 % tolerance corresponds to a 5 % difference in the damping ratio away from the
    // peak (S / S_peak is proportional to zeta there) and 7 % close to it; the contribution of
    // the third bending mode at midspan is below 0.1 % of the first mode in this band.
    let f1_c = stored.eigenfrequencies_hz[0];
    let peak_c = stored.tabulated_max_disp_psd_mm2_hz;
    let psd_omp: Vec<f64> = spec.data.iter().map(|d| (d * 1000.0).powi(2)).collect();
    let peak_omp = psd_omp.iter().cloned().fold(0.0f64, f64::max);
    let interp = |x: f64| -> f64 {
        let fq = &spec.freq;
        assert!(x >= fq[0] && x <= fq[fq.len() - 1], "frequency {x:.3} Hz outside the swept range");
        let i = fq.partition_point(|&v| v <= x).clamp(1, fq.len() - 1);
        let t = (x - fq[i - 1]) / (fq[i] - fq[i - 1]);
        psd_omp[i - 1] + t * (psd_omp[i] - psd_omp[i - 1])
    };
    for f_c in [39.0, 40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0] {
        let row = stored
            .psd_table_mm2_hz
            .iter()
            .find(|r| (r[0] - f_c).abs() < 1e-9)
            .unwrap_or_else(|| panic!("stored PSD table has no row at {f_c} Hz"));
        let r_detune = f_c / f1_c;
        let ratio_c = row[1] / peak_c;
        let ratio_omp = interp(r_detune * f1) / peak_omp;
        assert_rel_close(
            ratio_omp,
            ratio_c,
            0.05,
            &format!("deep beam S/S_peak at f/f1 = {r_detune:.4} (COMSOL {f_c} Hz) vs COMSOL 6.2 stored PSD"),
        );
    }
}

#[test]
fn comsol_rotating_blade_at_rest_and_temperature_shifted_clamped_beam_match() {
    let ds = load_dataset();

    // 1. Rotating blade at rest (0 rpm): L = 5 in, b = 1 in, d = 0.0625 in, E = 221 GPa, nu = 0, rho = 7850.
    let (l, b_w, d_t) = (5.0 * IN_TO_M, 1.0 * IN_TO_M, 0.0625 * IN_TO_M);
    let mut bld = B::new("COMSOL rotating blade 0 rpm", "");
    let blade = bld.add(
        "fe_line",
        "Blade",
        300.0,
        100.0,
        &[
            ("element", ch("Euler beam")),
            ("size", n(l / 12.0)),
            ("min_size", n(l / 12.0)),
            ("wy", n(b_w)),
            ("wz", n(d_t)),
            ("E", n(221.0e9)),
            ("nu", n(0.0)),
            ("rho", n(7850.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(blade, line(vec![[0.0; 3], [l, 0.0, 0.0]], vec![]));
    bld.fix(blade, "end A", 100.0, 100.0);
    let mut prj = bld.p;
    prj.study.kind = StudyKind::Modal;
    prj.study.gravity = [0.0; 3];
    prj.study.n_modes = 4;
    let r = run(&prj, 0);
    let f0 = r.modes[0].freq;
    assert_rel_close(f0, ds.comsol_rotating_blade.f0_rest_hz.comsol, 0.01, "rotating blade 0 rpm vs COMSOL 84.4 Hz");
    assert_rel_close(f0, ds.comsol_rotating_blade.f0_rest_hz.analytic, 0.01, "rotating blade 0 rpm vs analytic 84.4 Hz");

    // 2. Clamped beam frequency shift from temperature change (dT = 10 K -> axial compressive force N = -E*A*alpha_x*dT = -5.0 N):
    // L = 10 mm, a = 1 mm, b = 0.5 mm, E = 100 GPa, nu = 0, rho = 1000 kg/m^3.
    let (lt, aw, bh) = (0.010f64, 0.001f64, 0.0005f64);
    let run_clamped_beam = |axial_n: f64| -> (f64, f64) {
        let mut b2 = B::new("COMSOL thermal shift beam", "");
        let bm = b2.add(
            "fe_line",
            "Beam",
            300.0,
            100.0,
            &[
                // Cosserat IGA rod includes exact transverse shear deformation and physical rotary
                // inertia for the stocky L/a = 10 cross section (50,668 / 97,558 Hz vs COMSOL
                // 50,714 / 97,660 Hz, 0.1% agreement; Euler-Bernoulli omits shear/rotary inertia
                // and overpredicts fy by +5.3%).
                ("element", ch("IGA beam (Cosserat rod)")),
                ("size", n(lt / 20.0)),
                ("min_size", n(lt / 20.0)),
                ("wy", n(aw)),
                ("wz", n(bh)),
                ("E", n(100.0e9)),
                ("nu", n(0.0)),
                ("rho", n(1000.0)),
                ("gravity", b(false)),
            ],
        );
        b2.set_fe(bm, line(vec![[0.0; 3], [lt, 0.0, 0.0]], vec![]));
        b2.fix(bm, "end A", 100.0, 60.0);
        // End B clamped in y, z and all rotations; axial x free only when applying axial thermal preload.
        let end_b = b2.add(
            "fixed_support",
            "ClampB",
            100.0,
            140.0,
            &[("cx", b(axial_n == 0.0)), ("cy", b(true)), ("cz", b(true)), ("crx", b(true)), ("cry", b(true)), ("crz", b(true))],
        );
        b2.con(end_b, "to", bm, "end B");
        if axial_n != 0.0 {
            let ld = b2.add("force", "ThermalComp", 500.0, 100.0, &[("dir", v3(axial_n, 0.0, 0.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
            b2.con(ld, "to", bm, "end B");
        }
        let mut p2 = b2.p;
        p2.study.kind = StudyKind::Modal;
        p2.study.gravity = [0.0; 3];
        p2.study.n_modes = 4;
        p2.study.modal_preload = axial_n != 0.0;
        p2.study.static_nonlinear = axial_n != 0.0;
        let res = run(&p2, 0);
        (res.modes[0].freq, res.modes[1].freq)
    };

    let (fz0, fy0) = run_clamped_beam(0.0);
    let n_th = -100.0e9 * (aw * bh) * 1.0e-5 * 10.0; // -5.0 N compressive preload for dT = +10 K
    let (fz10, fy10) = run_clamped_beam(n_th);

    let tm = &ds.comsol_frequency_shift_temperature.clamped_modes_hz;
    // 3% tolerance: Euler beam vs 3D solid (L/a = 10 has ~2% Timoshenko shear/rotary inertia shift in y-bending).
    assert_rel_close(fz0, tm.bending_z_unheated, 0.02, "clamped beam unheated fz vs COMSOL 50,714 Hz");
    assert_rel_close(fz10, tm.bending_z_heated_10k, 0.02, "clamped beam heated (+10 K) fz vs COMSOL 50,425 Hz");
    assert!(fz10 < fz0, "compressive thermal stress must lower fz: {fz0:.1} -> {fz10:.1} Hz");
    assert_rel_close(fz10 / fz0, tm.bending_z_heated_10k / tm.bending_z_unheated, 0.002, "clamped beam fz thermal shift ratio");
    assert_rel_close(fy0, tm.bending_y_unheated, 0.05, "clamped beam unheated fy vs COMSOL 97,660 Hz");
    assert_rel_close(fy10 / fy0, tm.bending_y_heated_10k / tm.bending_y_unheated, 0.002, "clamped beam fy thermal shift ratio");
    let _ = PI;
}
