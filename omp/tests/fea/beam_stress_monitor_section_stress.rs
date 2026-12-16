//! Beam Stress Monitor (`beam_stress`): the peak axial-plus-bending stress |N/A ± Mz·c/I| of an IGA (Cosserat rod)
//! cantilever, read from nodal equilibrium section cuts across all control points (including both beam ends).
//! Source: elementary beam theory (Gere & Goodno, Mechanics of Materials), statics of a cantilever.
//!
//! Beam L = 1 m, section wy × wz = 0.02 × 0.01 m (wy is the section depth in the bending plane x–y), E = 2e11 Pa,
//! ν = 0.3, no gravity.
//!   - Pure tension N = 2000 N: σ = N/A = 2000/(2e-4 m²) = 1.0e7 Pa, for either sign of N.
//!   - Pure end moment M = 20 N·m about z: M is constant along the beam, so σ = M·c/I = 3.0e7 Pa
//!     (c = wy/2, I = wz·wy³/12) for either sign of M and any mesh size h = 0.1, 0.05, 0.025 m.
//!   - Tip shear load Fy = ±20 N: Mz = ±P·L = ±20 N·m at the clamped root, so peak σ = 3.0e7 Pa whether
//!     clamped at end A or end B, even on coarse meshes (h = 0.2, 0.1 m) and in linear static studies.
//!   - Combined axial N = 2000 N + tip shear Fy = 20 N: peak σ = N/A + P·L·c/I = 4.0e7 Pa.

use crate::common::*;

const L: f64 = 1.0;
const WY: f64 = 0.02;
const WZ: f64 = 0.01;

/// Peak stress of the monitor for tip force `(fx, fy)` [N] and tip moment `mz` [N·m] about z, element size `h`.
fn peak_stress(fx: f64, fy: f64, mz: f64, h: f64, clamp_b: bool, linear: bool) -> f64 {
    let mut bld = B::new("beam stress", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch("IGA beam (Cosserat rod)")),
            ("size", n(h)),
            ("min_size", n(h)),
            ("wy", n(WY)),
            ("wz", n(WZ)),
            ("E", n(2e11)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(bm, line(vec![[0.0; 3], [L, 0.0, 0.0]], vec![]));
    let (clamp_end, load_end) = if clamp_b { ("end B", "end A") } else { ("end A", "end B") };
    bld.fix(bm, clamp_end, 100.0, 100.0);
    if fx != 0.0 || fy != 0.0 {
        let pull =
            bld.add("force", "Load", 500.0, 100.0, &[("dir", v3(fx, fy, 0.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
        bld.con(pull, "to", bm, load_end);
    }
    if mz != 0.0 {
        let bend = bld.add(
            "force",
            "Bend",
            500.0,
            250.0,
            &[("type", ch("Moment")), ("dir", v3(0.0, 0.0, mz)), ("fn", f(FnSpec::Const { v: 1.0 }))],
        );
        bld.con(bend, "to", bm, load_end);
    }
    bld.add("beam_stress", "BeamStress", 700.0, 100.0, &[]);
    let mut p = bld.p;
    static_study(&mut p);
    if linear {
        p.study.static_nonlinear = false;
    }
    let r = run(&p, 0);
    last(&r, "BeamStress", "max. beam stress (axial + bending)")
}

#[test]
fn beam_stress_monitor_section_stress() {
    let (n_axial, f_tip, m_bend) = (2000.0f64, 20.0f64, 20.0f64);
    let area = WY * WZ;
    let sigma_n = n_axial / area;
    let sigma_m = m_bend * (0.5 * WY) / (WZ * WY.powi(3) / 12.0);
    assert!(rel(sigma_n, 1.0e7) < 1e-12 && rel(sigma_m, 3.0e7) < 1e-12, "reference values: {sigma_n}, {sigma_m}");

    // pure axial force: N/A, independent of the sign of N
    for fx in [n_axial, -n_axial] {
        let s = peak_stress(fx, 0.0, 0.0, 0.1, false, false);
        assert!(rel(s, sigma_n) < 1e-3, "axial force {fx} N: peak stress {s} Pa vs N/A = {sigma_n} Pa");
    }

    // pure end moment: M·c/I, exact at nodal cuts for either sign and all mesh sizes
    for h in [0.1, 0.05, 0.025] {
        let (sp, sn) =
            (peak_stress(0.0, 0.0, m_bend, h, false, false), peak_stress(0.0, 0.0, -m_bend, h, false, false));
        assert!(rel(sp, sn) < 1e-5, "h = {h}: +M gives {sp} Pa, -M gives {sn} Pa (the monitor reports |N/A ± M·c/I|)");
        assert!(rel(sp, sigma_m) < 1e-3, "h = {h}: pure moment peak stress {sp} Pa vs M·c/I = {sigma_m} Pa");
    }

    // tip load: peak stress at clamped root (either end A or end B), mesh-independent
    for clamp_b in [false, true] {
        for h in [0.2, 0.1] {
            for fy in [f_tip, -f_tip] {
                let s = peak_stress(0.0, fy, 0.0, h, clamp_b, false);
                assert!(
                    rel(s, sigma_m) < 1e-3,
                    "clamp_b={clamp_b}, h={h}, fy={fy}: root stress {s} Pa vs P·L·c/I = {sigma_m} Pa"
                );
            }
        }
    }

    // combined axial + tip shear: nonlinear static exhibits geometric tension stiffening
    // M_root = F * tanh(k * L) / k with k = sqrt(N / (E * I_zz)), strictly below linear M_root = F * L.
    let izz = WZ * WY.powi(3) / 12.0;
    let e_mod = 2e11_f64;
    let k = (n_axial / (e_mod * izz)).sqrt();
    let m_root_nl = f_tip * (k * L).tanh() / k;
    let sigma_comb_nl = sigma_n + m_root_nl * (0.5 * WY) / izz;
    let s_comb = peak_stress(n_axial, f_tip, 0.0, 0.1, false, false);
    assert!(
        s_comb < sigma_n + sigma_m,
        "tension stiffening must reduce nonlinear combined stress ({s_comb} Pa) below linear ({} Pa)",
        sigma_n + sigma_m
    );
    assert!(
        rel(s_comb, sigma_comb_nl) < 1e-3,
        "nonlinear combined stress {s_comb} Pa vs beam-column analytic {sigma_comb_nl} Pa"
    );

    // linear static combined check (40 MPa) and linear static tip shear check (30 MPa)
    let s_comb_lin = peak_stress(n_axial, f_tip, 0.0, 0.1, false, true);
    assert!(
        rel(s_comb_lin, sigma_n + sigma_m) < 1e-3,
        "linear combined stress {s_comb_lin} Pa vs {} Pa",
        sigma_n + sigma_m
    );
    let s_lin = peak_stress(0.0, f_tip, 0.0, 0.1, false, true);
    assert!(rel(s_lin, sigma_m) < 1e-3, "linear static root stress {s_lin} Pa vs {sigma_m} Pa");
}
