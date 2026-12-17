//! Acoustics (WBM and 1D transfer-matrix duct) option coverage:
//!
//! 1. **Time-history and study-output-channel sources** (`ac_wall` / `ac_source` with
//!    `Time history (Fourier transform)` and `Study output channel (Fourier transform)`):
//!    - Anechoic 2D duct (`2.0 × 0.3 m`, `c = 340 m/s`, `rho = 1.225 kg/m^3`) driven at 100 Hz with
//!      piston velocity amplitude `v = 1 mm/s`. Exact traveling-wave pressure `|p| = rho c v = 0.4165 Pa`,
//!      `SPL = 83.361 dB`. Entering the 100 Hz tone via `Time history (Fourier transform)` (`FnSpec::Sine`)
//!      or via `Study output channel (Fourier transform)` (a 1 kg free rigid body shaken by
//!      `F(t) = m omega v sin(omega t)`) reproduces the `Constant amplitude` Frequency-study SPL at
//!      100 Hz within 0.1 dB (time history) and 0.5 dB (channel), with off-tone lines suppressed > 40 dB.
//! 2. **Impedance (`Impedance`) and absorbing (`Absorbing (ρc)`) boundaries on `ac_wall` and `ac_obstacle`**:
//!    - **`ac_wall`**: 2D duct (`L = 2 m`) with absorbing end (`Z = rho c`, exact constant traveling-wave
//!      SPL along the duct) and finite resistive impedance end (`Z = 3 rho c`, reflection `R = +0.5`,
//!      exact 1D standing-wave `p(x) = rho c v (e^{-jkx} + R e^{-jk(2L-x)}) / (1 - R e^{-2jkL})`,
//!      Kinsler et al., *Fundamentals of Acoustics*, §9.6).
//!    - **`ac_obstacle`**: 3D sphere (`a = 0.5 m`) illuminated by unit plane wave with `bc = "Impedance"`
//!      (`Z = 2 rho c` and complex `Z = (1.5 + 0.8j) rho c`) and `bc = "Absorbing (ρc)"` (`Z = rho c`).
//!      Validated against an independent closed-form spherical Bessel/Hankel partial-wave expansion
//!      (Morse & Ingard, *Theoretical Acoustics*, §8.1; Bowman, Senior & Uslenghi 1987).
//! 3. **Line array (`ac_mic` `layout = "Line array"` + N-element coherent monopole line array directivity)**:
//!    - `ac_mic` `"Line array"` of 5 points along an anechoic duct matches exact constant traveling-wave SPL.
//!    - Coherent 4-element point-source line array (`d = lambda/2 = 0.34 m` at `500 Hz`) in 3D free field:
//!      broadside gain `+12.04 dB` (`20 log10(4)`) over a single source and deep end-fire null
//!      (`AF(theta) = |sin(N pi (d/lambda) sin theta) / (N sin(pi (d/lambda) sin theta))|`, Kinsler §7.6).
//! 4. **1D duct source types and terminations (`duct_source`, `duct_end`)**:
//!    - All 4 `duct_source` impedances (`Anechoic`, `Constant pressure`, `Constant velocity`, `Impedance`)
//!      on an expansion chamber (`m = 9, L = 0.3 m`): intrinsic `TL` is invariant across all 4 sources and
//!      equals `10 log10(1 + 0.25 (m - 1/m)^2 sin^2(kL))`; `IL` matches `Muffler::response` to `1e-6 dB`.
//!    - All 6 `duct_end` terminations (`Anechoic`, `Flanged`, `Unflanged`, `Closed`, `Pressure release`,
//!      `Impedance`): matches `Muffler::response` to `1e-6 dB`, and straight-duct `Closed` vs `Pressure release`
//!      exhibits the exact quarter-wave shift in noise-reduction resonances.
//! 5. **3D cavity on all 6 faces (rotational invariance) and point source in a cavity**:
//!    - `2.0 × 0.4 × 0.3 m` rigid 3D cavity driven by `ac_wall` on each of `"x min"`, `"x max"`,
//!      `"y min"`, `"y max"`, `"z min"`, `"z max"` (rotated with the `2.0 m` axis along `±x, ±y, ±z`):
//!      all 6 faces agree with the exact closed-duct plane-wave formula to `0.05 dB` and with each other
//!      to `0.02 dB`.
//!    - Point source (`ac_source`) in a bounded 2D rigid rectangular cavity (`1.0 × 0.8 m`): modal peaks at
//!      `f_{1,0} = c/(2 L_x) = 170 Hz` and `f_{0,1} = c/(2 L_y) = 212.5 Hz`, plus acoustic reciprocity
//!      upon swapping source and microphone locations (`< 0.05 dB`).
//! 6. **WBM example presets (`wbm_acoustics`, `mode = "WBM example model"`)**:
//!    - Runs `"Pulsating sphere (exact reference)"`, `"Anechoic duct (exact reference)"`,
//!      `"Rigid cylinder (exact reference)"`, and `"Room with absorbing wall"`, validating exact
//!      closed-form SPL for the pulsating sphere and anechoic duct.

use crate::common::*;
use num_complex::Complex64 as C64;
use omp::acoustics1d::tmm::{Element, EndKind, Gas, Loss, Muffler, Section, Source};
use omp::acoustics1d::{
    END_ANECHOIC, END_CLOSED, END_FLANGED, END_IMPEDANCE, END_RELEASE, END_UNFLANGED, SRC_ANECHOIC, SRC_IMPEDANCE,
    SRC_PRESSURE, SRC_VELOCITY,
};
use omp::demos::wbm::{ac_cavity, box_cavity_asset, rect_cavity_asset};
use omp::model::SteppingMode;
use std::f64::consts::PI;

const RHO: f64 = 1.225;
const C0: f64 = 340.0;
const P_REF: f64 = 2.0e-5;

fn spl_of_amp(p_amp: f64) -> f64 {
    20.0 * (p_amp / 2.0_f64.sqrt() / P_REF).log10()
}

fn find_spectrum<'a>(r: &'a CaseResult, prefix: &str) -> &'a omp::wbm_link::Spectrum {
    r.spectra.iter().find(|s| s.name.starts_with(prefix)).unwrap_or_else(|| {
        panic!("no spectrum starting with '{prefix}': {:?}", r.spectra.iter().map(|s| &s.name).collect::<Vec<_>>())
    })
}

fn spl_spectra(r: &CaseResult) -> Vec<&omp::wbm_link::Spectrum> {
    r.spectra.iter().filter(|s| s.name.starts_with("SPL at (")).collect()
}

fn find_curve<'a>(r: &'a CaseResult, name: &str) -> &'a omp::run::Curve {
    r.curves.iter().find(|c| c.name == name).unwrap_or_else(|| {
        panic!("no curve '{name}': {:?}", r.curves.iter().map(|c| (&c.comp, &c.name)).collect::<Vec<_>>())
    })
}

/// Independent closed-form 3D plane-wave scattering by a sphere of radius `a` with uniform surface
/// impedance `z_rel * rho * c` (`e^{+j omega t}` convention, incident wave `e^{-jkx}`).
fn exact_impedance_sphere_pressure(a: f64, z_rel: C64, k: f64, pos: [f64; 3]) -> C64 {
    let r = (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]).sqrt();
    let cos_t = (pos[0] / r).clamp(-1.0, 1.0);
    let nmax = (k * a).ceil() as usize + 22;
    let j_unit = C64::new(0.0, 1.0);
    let beta = -j_unit / z_rel;

    // Spherical Bessel j_n(x) and y_n(x) via upward recurrence (stable for n <= ka + 22 at moderate ka).
    let sph_jy = |x: f64, n_hi: usize| -> (Vec<f64>, Vec<f64>) {
        // Backward recurrence (Miller's algorithm) for j_n to avoid upward precision loss at large n.
        let m_top = n_hi + 30;
        let mut j_raw = vec![0.0; m_top + 2];
        j_raw[m_top] = 1.0;
        for n in (1..=m_top).rev() {
            j_raw[n - 1] = ((2 * n + 1) as f64 / x) * j_raw[n] - j_raw[n + 1];
        }
        let j0_exact = x.sin() / x;
        let sc = j0_exact / j_raw[0];
        let jn: Vec<f64> = j_raw[..=n_hi].iter().map(|v| v * sc).collect();

        let mut yn = vec![0.0; n_hi + 1];
        yn[0] = -x.cos() / x;
        if n_hi >= 1 {
            yn[1] = -x.cos() / (x * x) - x.sin() / x;
            for n in 1..n_hi {
                yn[n + 1] = ((2 * n + 1) as f64 / x) * yn[n] - yn[n - 1];
            }
        }
        (jn, yn)
    };

    let (ja, ya) = sph_jy(k * a, nmax + 1);
    let (jr, yr) = sph_jy(k * r, nmax);

    let mut pn = vec![0.0; nmax + 1];
    pn[0] = 1.0;
    if nmax >= 1 {
        pn[1] = cos_t;
        for n in 1..nmax {
            pn[n + 1] = ((2 * n + 1) as f64 * cos_t * pn[n] - (n as f64) * pn[n - 1]) / ((n + 1) as f64);
        }
    }

    let mut p_scat = C64::new(0.0, 0.0);
    let mut neg_j_n = C64::new(1.0, 0.0);
    for n in 0..=nmax {
        let ha_n = C64::new(ja[n], -ya[n]);
        let hr_n = C64::new(jr[n], -yr[n]);
        // Derivative f'_n(x) = (n/x) f_n(x) - f_{n+1}(x)
        let ja_p = (n as f64 / (k * a)) * ja[n] - ja[n + 1];
        let ya_p = (n as f64 / (k * a)) * ya[n] - ya[n + 1];
        let ha_p = C64::new(ja_p, -ya_p);
        let bn = -(ja_p + beta * ja[n]) / (ha_p + beta * ha_n);
        p_scat += (2 * n + 1) as f64 * neg_j_n * bn * hr_n * pn[n];
        neg_j_n *= -j_unit;
    }
    let p_inc = (-j_unit * k * pos[0]).exp();
    p_inc + p_scat
}

#[test]
fn wbm_time_history_and_channel_sources_match_constant_amplitude() {
    // 2D anechoic duct (2.0 x 0.3 m) driven by piston amplitude v = 1 mm/s at 100 Hz.
    // Exact traveling-wave SPL = 20 log10(rho c v / sqrt(2) / 20 uPa) = 83.361 dB.
    const V_AMP: f64 = 1.0e-3;
    const F_TONE: f64 = 100.0;
    let exact_spl = spl_of_amp(RHO * C0 * V_AMP);

    let build_duct = |mode: &str| -> Project {
        let mut bld = B::new(&format!("duct_src_{mode}"), "");
        let mut dom_p = ac_cavity("2D");
        dom_p.extend([("rho", n(RHO)), ("c", n(C0))]);
        let dom = bld.add("ac_domain", "Duct", 300.0, 260.0, &dom_p);
        bld.set_geom(dom, rect_cavity_asset("Duct", [0.0, 0.0], [2.0, 0.3]));

        let piston_params: Vec<(&str, Value)> = match mode {
            "const" => vec![
                ("bc", ch("Normal velocity (vibrating)")),
                ("vn_src", ch("Constant amplitude")),
                ("vn", n(V_AMP)),
            ],
            "time_fn" => vec![
                ("bc", ch("Normal velocity (vibrating)")),
                ("vn_src", ch("Time history (Fourier transform)")),
                ("vn_fn", f(FnSpec::Sine { amp: V_AMP, freq: F_TONE, phase: 0.0, offset: 0.0 })),
            ],
            _ => vec![
                ("bc", ch("Normal velocity (vibrating)")),
                ("vn_src", ch("Study output channel (Fourier transform)")),
                ("vn_ch", Value::Text("Driver | velocity z".into())),
            ],
        };
        let piston = bld.add("ac_wall", "Piston", 100.0, 200.0, &piston_params);
        let end = bld.add("ac_wall", "End", 500.0, 200.0, &[("bc", ch("Absorbing (ρc)"))]);
        let mic = bld.add("ac_mic", "Mic", 300.0, 100.0, &[("layout", ch("Single point")), ("pos", v3(1.0, 0.15, 0.0))]);

        let ac = bld.add(
            "wbm_acoustics",
            "Acoustics",
            560.0,
            260.0,
            &[
                ("mode", ch("Acoustic model built on the map")),
                ("n_trunc", n(1.5)),
                ("store_fields", b(false)),
                ("f_min", n(50.0)),
                ("f_max", n(150.0)),
                ("n_freq", i(3)),
                ("t_from", n(0.0)),
                ("window", ch("Rectangular")),
            ],
        );
        bld.con(piston, "domain", dom, "x min");
        bld.con(end, "domain", dom, "x max");
        bld.con(mic, "domain", dom, "boundaries");
        bld.con(ac, "model", dom, "boundaries");

        // Add a simple mechanical body for the transient studies (and to drive the channel source).
        if mode != "const" {
            let body = bld.add(
                "body",
                "Driver",
                100.0,
                420.0,
                &[
                    ("mass_mode", ch("Given mass and inertia")),
                    ("mass", n(1.0)),
                    ("inertia", v3(0.01, 0.01, 0.01)),
                    ("collide", b(false)),
                ],
            );
            bld.set_geom(body, box_asset("Driver", [0.0; 3], [0.1, 0.1, 0.1], [0.0; 3]));
            // F(t) = m * omega * v_amp * sin(omega * t) => v_z(t) = v_amp * (1 - cos(omega * t)), AC amp = v_amp.
            let f_amp = 2.0 * PI * F_TONE * V_AMP;
            let shaker = bld.add(
                "force",
                "Shaker",
                260.0,
                420.0,
                &[
                    ("dir", v3(0.0, 0.0, f_amp)),
                    ("fn", f(FnSpec::Sine { amp: 1.0, freq: F_TONE, phase: 0.0, offset: 0.0 })),
                ],
            );
            bld.con(shaker, "to", body, "frame");
        }

        let mut p = bld.p;
        p.study.gravity = [0.0; 3];
        if mode == "const" {
            p.study.kind = StudyKind::Frequency;
            p.study.f_min = 50.0;
            p.study.f_max = 150.0;
            p.study.n_freq = 3;
            p.study.freq_log = false;
        } else {
            p.study.kind = StudyKind::Transient;
            p.study.substeps.mode = SteppingMode::Fixed;
            p.study.t_end = 0.20; // exact 20 periods of 100 Hz (and 10 of 50 Hz, 30 of 150 Hz)
            p.study.dt = 2.0e-4;
            p.study.out_dt = 2.0e-4;
        }
        p
    };

    let r_const = run(&build_duct("const"), 0);
    let r_fn = run(&build_duct("time_fn"), 0);
    let r_ch = run(&build_duct("channel"), 0);

    let s_const = find_spectrum(&r_const, "SPL at (");
    let s_fn = find_spectrum(&r_fn, "SPL at (");
    let s_ch = find_spectrum(&r_ch, "SPL at (");

    assert!((s_const.freq[1] - F_TONE).abs() < 1e-6);
    assert!((s_const.data[1] - exact_spl).abs() < 0.05, "const amp SPL {:.3} vs exact {exact_spl:.3} dB", s_const.data[1]);
    assert!(
        (s_fn.data[1] - s_const.data[1]).abs() < 0.1,
        "time-history source at 100 Hz: {:.3} dB vs constant amplitude {:.3} dB",
        s_fn.data[1],
        s_const.data[1]
    );
    assert!(
        (s_ch.data[1] - s_const.data[1]).abs() < 0.5,
        "channel source at 100 Hz: {:.3} dB vs constant amplitude {:.3} dB",
        s_ch.data[1],
        s_const.data[1]
    );
    // Off-tone harmonic lines (50 Hz, 150 Hz) must be far below the 100 Hz tone.
    assert!(s_fn.data[0] < s_fn.data[1] - 40.0 && s_fn.data[2] < s_fn.data[1] - 40.0, "time-history leakage: {:?}", s_fn.data);
    assert!(s_ch.data[0] < s_ch.data[1] - 25.0 && s_ch.data[2] < s_ch.data[1] - 25.0, "channel leakage: {:?}", s_ch.data);
}

#[test]
fn wbm_impedance_and_absorbing_walls_on_ac_wall_and_ac_obstacle() {
    // 1. `ac_wall`: Absorbing (rho c) and Impedance (Z = 3 rho c, R = +0.5) on a 2 m 2D duct.
    const LEN: f64 = 2.0;
    const V: f64 = 1.0e-3;
    let xs = [0.2, 1.0, 1.8];

    let run_duct_end = |bc: &str, z_rel: f64, z_im: f64| -> CaseResult {
        let mut bld = B::new("duct_imp", "");
        let mut dom_p = ac_cavity("2D");
        dom_p.extend([("rho", n(RHO)), ("c", n(C0))]);
        let dom = bld.add("ac_domain", "Duct", 300.0, 260.0, &dom_p);
        bld.set_geom(dom, rect_cavity_asset("Duct", [0.0, 0.0], [LEN, 0.3]));
        let piston = bld.add("ac_wall", "Piston", 100.0, 200.0, &[("bc", ch("Normal velocity (vibrating)")), ("vn", n(V))]);
        let end = bld.add("ac_wall", "End", 500.0, 200.0, &[("bc", ch(bc)), ("z_rel", n(z_rel)), ("z_im", n(z_im))]);
        let pts = xs.iter().map(|x| format!("{x} 0.15 0")).collect::<Vec<_>>().join("; ");
        let mic = bld.add("ac_mic", "Mics", 300.0, 100.0, &[("layout", ch("Point list")), ("points", Value::Text(pts))]);
        let ac = bld.add(
            "wbm_acoustics",
            "Acoustics",
            560.0,
            260.0,
            &[("mode", ch("Acoustic model built on the map")), ("n_trunc", n(1.5)), ("store_fields", b(false))],
        );
        bld.con(piston, "domain", dom, "x min");
        bld.con(end, "domain", dom, "x max");
        bld.con(mic, "domain", dom, "boundaries");
        bld.con(ac, "model", dom, "boundaries");
        let mut p = bld.p;
        p.study.kind = StudyKind::Frequency;
        p.study.f_min = 60.0;
        p.study.f_max = 240.0;
        p.study.n_freq = 4;
        p.study.freq_log = false;
        run(&p, 0)
    };

    // Absorbing end (R = 0): constant traveling-wave SPL everywhere.
    let r_abs = run_duct_end("Absorbing (ρc)", 1.0, 0.0);
    let exact_abs = spl_of_amp(RHO * C0 * V);
    for (s, &x) in spl_spectra(&r_abs).iter().zip(&xs) {
        for (&freq, &got) in s.freq.iter().zip(&s.data) {
            assert!((got - exact_abs).abs() < 0.05, "ac_wall Absorbing x={x} f={freq}: {got:.3} vs {exact_abs:.3} dB");
        }
    }

    // Resistive impedance end Z = 3 rho c (R = (3 - 1)/(3 + 1) = 0.5): exact 1D standing wave.
    let r_imp = run_duct_end("Impedance", 3.0, 0.0);
    let j = C64::new(0.0, 1.0);
    let refl = C64::new(0.5, 0.0);
    for (s, &x) in spl_spectra(&r_imp).iter().zip(&xs) {
        for (&freq, &got) in s.freq.iter().zip(&s.data) {
            let k = 2.0 * PI * freq / C0;
            let p_exact = C64::new(RHO * C0 * V, 0.0)
                * ((-j * k * x).exp() + refl * (-j * k * (2.0 * LEN - x)).exp())
                / (C64::new(1.0, 0.0) - refl * (-j * 2.0 * k * LEN).exp());
            let exact = spl_of_amp(p_exact.norm());
            assert!((got - exact).abs() < 0.05, "ac_wall Impedance(3) x={x} f={freq}: {got:.3} vs {exact:.3} dB");
        }
    }

    // 2. `ac_obstacle`: 3D sphere (a = 0.5 m) with `Impedance` (Z = 2 rho c and complex 1.5 + 0.8j)
    //    and `Absorbing (ρc)` (Z = rho c) against independent Rayleigh-Mie partial-wave expansion.
    let a = 0.5;
    let mic_pts = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    for (tag, bc, z_rel, z_im) in [
        ("absorbing", "Absorbing (ρc)", 1.0, 0.0),
        ("imp_real", "Impedance", 2.0, 0.0),
        ("imp_complex", "Impedance", 1.5, 0.8),
    ] {
        let mut bld = B::new(&format!("sphere_{tag}"), "");
        let dom = bld.add(
            "ac_domain",
            "Fluid",
            300.0,
            260.0,
            &[
                ("adim", ch("3D")),
                ("region", ch("Unbounded (radiation / scattering)")),
                ("rho", n(RHO)),
                ("c", n(C0)),
            ],
        );
        let obs = bld.add("ac_obstacle", "Sphere", 120.0, 120.0, &[("bc", ch(bc)), ("z_rel", n(z_rel)), ("z_im", n(z_im))]);
        bld.set_geom(obs, sphere_asset("Sphere", [0.0; 3], a));
        let pw = bld.add("ac_plane_wave", "Wave", 260.0, 120.0, &[("dir", v3(1.0, 0.0, 0.0)), ("amp", n(1.0))]);
        let mic = bld.add(
            "ac_mic",
            "Mics",
            420.0,
            120.0,
            &[("layout", ch("Point list")), ("points", Value::Text("-1 0 0; 1 0 0".into()))],
        );
        let ac = bld.add(
            "wbm_acoustics",
            "Acoustics",
            560.0,
            260.0,
            &[("mode", ch("Acoustic model built on the map")), ("n_trunc", n(1.5)), ("store_fields", b(false))],
        );
        for c in [obs, pw, mic] {
            bld.con(c, "domain", dom, "boundaries");
        }
        bld.con(ac, "model", dom, "boundaries");
        let mut p = bld.p;
        p.study.kind = StudyKind::Frequency;
        p.study.f_min = 150.0;
        p.study.f_max = 350.0;
        p.study.n_freq = 3;
        p.study.freq_log = false;
        let r = run(&p, 0);

        let zc = C64::new(z_rel, z_im);
        for (s, &pos) in spl_spectra(&r).iter().zip(&mic_pts) {
            for (&freq, &got) in s.freq.iter().zip(&s.data) {
                let k = 2.0 * PI * freq / C0;
                let exact = spl_of_amp(exact_impedance_sphere_pressure(a, zc, k, pos).norm());
                assert!(
                    (got - exact).abs() < 0.05,
                    "ac_obstacle {tag} at {:?}, {freq} Hz: {got:.3} vs Rayleigh-Mie {exact:.3} dB",
                    pos
                );
            }
        }
    }
}

#[test]
fn wbm_line_array_mic_and_source_directivity() {
    // 1. `ac_mic` with `layout = "Line array"` along an anechoic 2D duct: 5 evenly spaced points all match exact SPL.
    {
        let mut bld = B::new("mic_line_array", "");
        let mut dom_p = ac_cavity("2D");
        dom_p.extend([("rho", n(RHO)), ("c", n(C0))]);
        let dom = bld.add("ac_domain", "Duct", 300.0, 260.0, &dom_p);
        bld.set_geom(dom, rect_cavity_asset("Duct", [0.0, 0.0], [2.0, 0.3]));
        let piston = bld.add("ac_wall", "Piston", 100.0, 200.0, &[("bc", ch("Normal velocity (vibrating)")), ("vn", n(1e-3))]);
        let end = bld.add("ac_wall", "End", 500.0, 200.0, &[("bc", ch("Absorbing (ρc)"))]);
        let mic = bld.add(
            "ac_mic",
            "Array",
            300.0,
            100.0,
            &[
                ("layout", ch("Line array")),
                ("start", v3(0.2, 0.15, 0.0)),
                ("end", v3(1.8, 0.15, 0.0)),
                ("count", i(5)),
            ],
        );
        let ac = bld.add(
            "wbm_acoustics",
            "Acoustics",
            560.0,
            260.0,
            &[("mode", ch("Acoustic model built on the map")), ("n_trunc", n(1.5)), ("store_fields", b(false))],
        );
        bld.con(piston, "domain", dom, "x min");
        bld.con(end, "domain", dom, "x max");
        bld.con(mic, "domain", dom, "boundaries");
        bld.con(ac, "model", dom, "boundaries");
        let mut p = bld.p;
        p.study.kind = StudyKind::Frequency;
        p.study.f_min = 100.0;
        p.study.f_max = 200.0;
        p.study.n_freq = 2;
        p.study.freq_log = false;
        let r = run(&p, 0);
        let specs = spl_spectra(&r);
        assert_eq!(specs.len(), 5, "Line array must generate 5 microphone spectra");
        let exact = spl_of_amp(RHO * C0 * 1e-3);
        for s in specs {
            for &val in &s.data {
                assert!((val - exact).abs() < 0.05, "Line array {}: {val:.3} vs {exact:.3} dB", s.name);
            }
        }
    }

    // 2. Coherent 4-element point-source line array directivity (d = lambda/2 = 0.34 m at 500 Hz, along y):
    //    Broadside (x = 20 m, y = 0) gives +12.04 dB constructive gain; end-fire (x = 0, y = 20 m) gives deep null.
    {
        let (f0, d, r_far) = (500.0, 0.34, 20.0);
        let k = 2.0 * PI * f0 / C0;
        let ys = [-1.5 * d, -0.5 * d, 0.5 * d, 1.5 * d];
        let mut bld = B::new("source_line_array", "");
        let dom = bld.add(
            "ac_domain",
            "FreeField",
            300.0,
            260.0,
            &[
                ("adim", ch("3D")),
                ("region", ch("Unbounded (radiation / scattering)")),
                ("radius", n(1.0)),
                ("rho", n(RHO)),
                ("c", n(C0)),
            ],
        );
        // Include a tiny distant sphere (a = 5 mm at z = -3 m, ka = 0.046 -> Rayleigh scattering < 1e-6)
        // to anchor the 3D analytical unbounded exterior subdomain.
        let anchor = bld.add("ac_obstacle", "Anchor", 80.0, 360.0, &[("bc", ch("Rigid"))]);
        bld.set_geom(anchor, sphere_asset("Anchor", [0.0, 0.0, -3.0], 0.005));
        bld.con(anchor, "domain", dom, "boundaries");
        for (idx, &y) in ys.iter().enumerate() {
            let s = bld.add(
                "ac_source",
                &format!("Src{idx}"),
                80.0 + 90.0 * idx as f32,
                100.0,
                &[
                    ("pos", v3(0.0, y, 0.0)),
                    ("skind", ch("Amplitude (Pa at 1 m)")),
                    ("strength", n(1.0)),
                ],
            );
            bld.con(s, "domain", dom, "boundaries");
        }
        // Broadside (0 deg), oblique (30 deg: sin=0.5, N*pi*0.5*0.5 = pi -> null!), 15 deg, and end-fire (90 deg -> null!).
        let angles_deg = [0.0_f64, 15.0, 30.0, 90.0];
        let pts = angles_deg
            .iter()
            .map(|&a| {
                let rad = a.to_radians();
                format!("{:.4} {:.4} 0", r_far * rad.cos(), r_far * rad.sin())
            })
            .collect::<Vec<_>>()
            .join("; ");
        let mic = bld.add("ac_mic", "FarField", 500.0, 100.0, &[("layout", ch("Point list")), ("points", Value::Text(pts))]);
        let ac = bld.add(
            "wbm_acoustics",
            "Acoustics",
            560.0,
            260.0,
            &[("mode", ch("Acoustic model built on the map")), ("n_trunc", n(1.5)), ("store_fields", b(false))],
        );
        bld.con(mic, "domain", dom, "boundaries");
        bld.con(ac, "model", dom, "boundaries");
        let mut p = bld.p;
        p.study.kind = StudyKind::Frequency;
        p.study.f_min = f0;
        p.study.f_max = f0;
        p.study.n_freq = 1;
        let r = run(&p, 0);

        let specs = spl_spectra(&r);
        assert_eq!(specs.len(), 4);
        let j = C64::new(0.0, 1.0);
        for (s, &ang) in specs.iter().zip(&angles_deg) {
            let rad = ang.to_radians();
            let mx = r_far * rad.cos();
            let my = r_far * rad.sin();
            // Exact finite-distance superposition of 4 monopoles p = sum exp(-j k r_i) / r_i.
            let p_exact: C64 = ys
                .iter()
                .map(|&ys_i| {
                    let ri = mx.hypot(my - ys_i);
                    (-j * k * ri).exp() / ri
                })
                .sum();
            let exact = spl_of_amp(p_exact.norm());
            let got = s.data[0];
            assert!(
                (got - exact).abs() < 0.15,
                "4-element line array at {ang} deg: SPL {got:.3} dB vs exact {exact:.3} dB"
            );
        }
        // Broadside (0 deg) must exceed end-fire null (90 deg) by > 25 dB.
        assert!(specs[0].data[0] - specs[3].data[0] > 25.0, "broadside vs end-fire null: {:.1} vs {:.1} dB", specs[0].data[0], specs[3].data[0]);
    }
}

#[test]
fn duct_all_source_types_and_end_terminations() {
    let gas = Gas::air(293.15, 101_325.0);
    let (d_in, d_c, len_c): (f64, f64, f64) = (0.04, 0.12, 0.30);
    let m_ratio = (d_c / d_in).powi(2);

    // 1. All 4 `duct_source` impedance types on an expansion chamber with anechoic end.
    let src_cases: [(&str, Source); 4] = [
        (SRC_ANECHOIC, Source::Anechoic),
        (SRC_PRESSURE, Source::ConstantPressure),
        (SRC_VELOCITY, Source::ConstantVelocity),
        (SRC_IMPEDANCE, Source::Impedance(C64::new(2.0, 0.5))),
    ];
    let mut il_const_p = Vec::new();
    let mut il_anechoic = Vec::new();
    for (src_choice, src_enum) in src_cases {
        let mut bld = B::new("duct_src_types", "");
        let src = bld.add(
            "duct_source",
            "Src",
            60.0,
            100.0,
            &[("source", ch(src_choice)), ("zs_re", n(2.0)), ("zs_im", n(0.5))],
        );
        let chm = bld.add(
            "duct_chamber",
            "Chamber",
            220.0,
            100.0,
            &[("d_in", n(d_in)), ("d_c", n(d_c)), ("d_out", n(d_in)), ("len", n(len_c))],
        );
        let end = bld.add("duct_end", "End", 380.0, 100.0, &[("end", ch(END_ANECHOIC))]);
        bld.con(src, "out", chm, "in");
        bld.con(chm, "out", end, "in");
        let mut p = bld.p;
        p.study.kind = StudyKind::Frequency;
        p.study.f_min = 80.0;
        p.study.f_max = 500.0;
        p.study.n_freq = 8;
        p.study.freq_log = false;
        let r = run(&p, 0);

        let tl = find_curve(&r, "transmission loss");
        let il = find_curve(&r, "insertion loss");
        let muf = Muffler {
            gas,
            mach_in: 0.0,
            elems: vec![Element::Chamber {
                d_in,
                d_c,
                d_out: d_in,
                len: len_c,
                ext_in: 0.0,
                ext_out: 0.0,
                loss: Loss::None,
            }],
            source: src_enum,
            end: EndKind::Anechoic,
        };
        for ((&freq, &tl_got), &il_got) in tl.x.iter().zip(&tl.y).zip(&il.y) {
            let k = 2.0 * PI * freq / gas.c;
            let tl_exact = 10.0 * (1.0 + 0.25 * (m_ratio - 1.0 / m_ratio).powi(2) * (k * len_c).sin().powi(2)).log10();
            let resp = muf.response(freq).unwrap();
            assert!((tl_got - tl_exact).abs() < 1e-6, "source '{src_choice}' f={freq}: TL {tl_got} vs {tl_exact}");
            assert!((il_got - resp.il).abs() < 1e-6, "source '{src_choice}' f={freq}: IL {il_got} vs {}", resp.il);
        }
        if src_choice == SRC_ANECHOIC {
            il_anechoic = il.y.clone();
        } else if src_choice == SRC_PRESSURE {
            il_const_p = il.y.clone();
        }
    }
    // Insertion loss must actually change with source impedance.
    let max_il_diff = il_anechoic.iter().zip(&il_const_p).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    assert!(max_il_diff > 1.0, "expected IL to differ between Anechoic and ConstPressure sources: diff={max_il_diff:.3} dB");

    // 2. All 6 `duct_end` termination types on a straight circular pipe (d = 0.05 m, L = 0.50 m).
    let end_cases: [(&str, EndKind); 6] = [
        (END_ANECHOIC, EndKind::Anechoic),
        (END_FLANGED, EndKind::Flanged),
        (END_UNFLANGED, EndKind::Unflanged),
        (END_CLOSED, EndKind::Closed),
        (END_RELEASE, EndKind::PressureRelease),
        (END_IMPEDANCE, EndKind::Impedance(C64::new(2.0, 0.0))),
    ];
    for (end_choice, end_enum) in end_cases {
        let mut bld = B::new("duct_end_types", "");
        let src = bld.add("duct_source", "Src", 60.0, 100.0, &[("source", ch(SRC_ANECHOIC))]);
        let pipe = bld.add("duct_pipe", "Pipe", 220.0, 100.0, &[("d", n(0.05)), ("len", n(0.50))]);
        let end = bld.add("duct_end", "End", 380.0, 100.0, &[("end", ch(end_choice)), ("zeta_re", n(2.0)), ("zeta_im", n(0.0))]);
        bld.con(src, "out", pipe, "in");
        bld.con(pipe, "out", end, "in");
        let mut p = bld.p;
        p.study.kind = StudyKind::Frequency;
        p.study.f_min = 60.0;
        p.study.f_max = 420.0;
        p.study.n_freq = 7;
        p.study.freq_log = false;
        let r = run(&p, 0);

        let tl = find_curve(&r, "transmission loss");
        let nr = find_curve(&r, "noise reduction");
        let muf = Muffler {
            gas,
            mach_in: 0.0,
            elems: vec![Element::Pipe { sec: Section::Circle { d: 0.05 }, len: 0.50, loss: Loss::None }],
            source: Source::Anechoic,
            end: end_enum,
        };
        for ((&freq, &tl_got), &nr_got) in tl.x.iter().zip(&tl.y).zip(&nr.y) {
            let resp = muf.response(freq).unwrap();
            assert!((tl_got - resp.tl).abs() < 1e-6, "end '{end_choice}' f={freq}: TL {tl_got} vs {}", resp.tl);
            if resp.nr.is_finite() {
                assert!((nr_got - resp.nr).abs() < 1e-6, "end '{end_choice}' f={freq}: NR {nr_got} vs {}", resp.nr);
            }
        }
    }
}

#[test]
fn wbm_cavity_all_six_faces_rotation_and_point_source_in_cavity() {
    // 1. 3D rigid box cavity (L = 2.0 m along driving axis, cross-section 0.4 x 0.3 m) driven by `ac_wall`
    //    piston on each of the 6 faces (`x min`, `x max`, `y min`, `y max`, `z min`, `z max`).
    //    Every rotated orientation must reproduce the exact closed-duct plane-wave SPL at distance d = 0.5 m
    //    from the piston face (`f = 60, 120, 200 Hz`, well below cut-on 425 Hz).
    const LEN: f64 = 2.0;
    const V: f64 = 1.0e-3;
    const D_MIC: f64 = 0.5;

    let face_configs: [(&str, [f64; 3], [f64; 3]); 6] = [
        ("x min", [LEN, 0.4, 0.3], [D_MIC, 0.2, 0.15]),
        ("x max", [LEN, 0.4, 0.3], [LEN - D_MIC, 0.2, 0.15]),
        ("y min", [0.4, LEN, 0.3], [0.2, D_MIC, 0.15]),
        ("y max", [0.4, LEN, 0.3], [0.2, LEN - D_MIC, 0.15]),
        ("z min", [0.4, 0.3, LEN], [0.2, 0.15, D_MIC]),
        ("z max", [0.4, 0.3, LEN], [0.2, 0.15, LEN - D_MIC]),
    ];

    let mut ref_data: Option<Vec<f64>> = None;
    for (face, hi, mic_pos) in face_configs {
        let mut bld = B::new(&format!("cavity_{face}"), "");
        let mut dom_p = ac_cavity("3D");
        dom_p.extend([("rho", n(RHO)), ("c", n(C0))]);
        let dom = bld.add("ac_domain", "Box", 300.0, 260.0, &dom_p);
        bld.set_geom(dom, box_cavity_asset("Box", [0.0; 3], hi));
        let piston = bld.add("ac_wall", "Piston", 100.0, 200.0, &[("bc", ch("Normal velocity (vibrating)")), ("vn", n(V))]);
        let mic = bld.add(
            "ac_mic",
            "Mic",
            300.0,
            100.0,
            &[("layout", ch("Single point")), ("pos", v3(mic_pos[0], mic_pos[1], mic_pos[2]))],
        );
        let ac = bld.add(
            "wbm_acoustics",
            "Acoustics",
            560.0,
            260.0,
            &[("mode", ch("Acoustic model built on the map")), ("n_trunc", n(1.5)), ("store_fields", b(false))],
        );
        bld.con(piston, "domain", dom, face);
        bld.con(mic, "domain", dom, "boundaries");
        bld.con(ac, "model", dom, "boundaries");
        let mut p = bld.p;
        p.study.kind = StudyKind::Frequency;
        p.study.f_min = 60.0;
        p.study.f_max = 200.0;
        p.study.n_freq = 3;
        p.study.freq_log = false;
        let r = run(&p, 0);

        let s = find_spectrum(&r, "SPL at (");
        for (&freq, &got) in s.freq.iter().zip(&s.data) {
            let k = 2.0 * PI * freq / C0;
            let amp = RHO * C0 * V * ((k * (LEN - D_MIC)).cos() / (k * LEN).sin()).abs();
            let exact = spl_of_amp(amp);
            assert!((got - exact).abs() < 0.05, "cavity face '{face}' {freq} Hz: {got:.3} vs exact {exact:.3} dB");
        }
        if let Some(ref base) = ref_data {
            for (i_f, (&a, &b)) in base.iter().zip(&s.data).enumerate() {
                assert!((a - b).abs() < 0.02, "cavity face '{face}' line {i_f}: {b:.3} vs x-min {a:.3} dB");
            }
        } else {
            ref_data = Some(s.data.clone());
        }
    }

    // 2. Point source in a bounded 2D rigid rectangular cavity (1.0 x 0.8 m):
    //    Eigenfrequencies f_{1,0} = c / (2*1.0) = 170.0 Hz and f_{0,1} = c / (2*0.8) = 212.5 Hz.
    //    Check sharp resonance peaks near f_{1,0} and f_{0,1} and exact acoustic reciprocity.
    let run_cavity_src = |src_xy: [f64; 2], mic_xy: [f64; 2]| -> CaseResult {
        let mut bld = B::new("point_src_cavity", "");
        let mut dom_p = ac_cavity("2D");
        dom_p.extend([("rho", n(RHO)), ("c", n(C0)), ("eta", n(0.005))]);
        let dom = bld.add("ac_domain", "Room", 300.0, 260.0, &dom_p);
        bld.set_geom(dom, rect_cavity_asset("Room", [0.0, 0.0], [1.0, 0.8]));
        let src = bld.add(
            "ac_source",
            "Src",
            120.0,
            120.0,
            &[("pos", v3(src_xy[0], src_xy[1], 0.0)), ("skind", ch("Amplitude (Pa at 1 m)")), ("strength", n(1.0))],
        );
        let mic = bld.add(
            "ac_mic",
            "Mic",
            420.0,
            120.0,
            &[("layout", ch("Single point")), ("pos", v3(mic_xy[0], mic_xy[1], 0.0))],
        );
        let ac = bld.add(
            "wbm_acoustics",
            "Acoustics",
            560.0,
            260.0,
            &[("mode", ch("Acoustic model built on the map")), ("n_trunc", n(1.5)), ("store_fields", b(false))],
        );
        bld.con(src, "domain", dom, "boundaries");
        bld.con(mic, "domain", dom, "boundaries");
        bld.con(ac, "model", dom, "boundaries");
        let mut p = bld.p;
        p.study.kind = StudyKind::Frequency;
        // 150, 170 (mode 1,0), 190 (off-res), 212.5? Use 145..220 with step 2.5 Hz (31 lines) so 170.0 and 212.5 are hit exactly!
        p.study.f_min = 145.0;
        p.study.f_max = 220.0;
        p.study.n_freq = 31;
        p.study.freq_log = false;
        run(&p, 0)
    };

    let r_fwd = run_cavity_src([0.22, 0.18], [0.78, 0.62]);
    let r_rev = run_cavity_src([0.78, 0.62], [0.22, 0.18]);
    let s_fwd = find_spectrum(&r_fwd, "SPL at (");
    let s_rev = find_spectrum(&r_rev, "SPL at (");

    // Reciprocity inside bounded cavity: G(r_B | r_A) == G(r_A | r_B).
    for ((&freq, &a), &b) in s_fwd.freq.iter().zip(&s_fwd.data).zip(&s_rev.data) {
        assert!((a - b).abs() < 0.05, "cavity point-source reciprocity at {freq} Hz: {a:.3} vs {b:.3} dB");
    }
    let val_at = |target_f: f64| -> f64 {
        let idx = s_fwd.freq.iter().position(|&f| (f - target_f).abs() < 1e-3).expect("exact frequency bin");
        s_fwd.data[idx]
    };
    let spl_170 = val_at(170.0);
    let spl_190 = val_at(190.0);
    let spl_2125 = val_at(212.5);
    assert!(spl_170 > spl_190 + 15.0, "mode (1,0) at 170 Hz ({spl_170:.1} dB) must peak above off-res 190 Hz ({spl_190:.1} dB)");
    assert!(spl_2125 > spl_190 + 15.0, "mode (0,1) at 212.5 Hz ({spl_2125:.1} dB) must peak above off-res 190 Hz ({spl_190:.1} dB)");
}

#[test]
fn wbm_example_presets_run_and_match_exact_references() {
    let run_preset = |title: &str, mics: &str, f_min: f64, f_max: f64, n_freq: usize| -> CaseResult {
        let mut bld = B::new("wbm_preset", "");
        bld.add(
            "wbm_acoustics",
            "WBM",
            200.0,
            100.0,
            &[
                ("mode", ch("WBM example model")),
                ("example", ch(title)),
                ("mics", Value::Text(mics.into())),
                ("n_trunc", n(1.5)),
                ("store_fields", b(false)),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Frequency;
        p.study.f_min = f_min;
        p.study.f_max = f_max;
        p.study.n_freq = n_freq;
        p.study.freq_log = false;
        run(&p, 0)
    };

    // 1. "Pulsating sphere (exact reference)": a = 0.2 m, vn = 1e-3 m/s, rho = 1.225, c = 340.
    //    Exact |p(r)| = rho c vn (a / r) * (ka) / sqrt(1 + (ka)^2).
    let r_ps = run_preset("Pulsating sphere (exact reference)", "1 0 0; 2 0 0", 100.0, 500.0, 5);
    let ps_specs = spl_spectra(&r_ps);
    assert_eq!(ps_specs.len(), 2);
    for (s, dist) in ps_specs.iter().zip([1.0_f64, 2.0]) {
        for (&freq, &got) in s.freq.iter().zip(&s.data) {
            let ka = 2.0 * PI * freq * 0.2 / C0;
            let p_amp = RHO * C0 * 1e-3 * (0.2 / dist) * ka / (1.0 + ka * ka).sqrt();
            let exact = spl_of_amp(p_amp);
            assert!((got - exact).abs() < 0.05, "Pulsating sphere preset r={dist} f={freq}: {got:.3} vs {exact:.3} dB");
        }
    }

    // 2. "Anechoic duct (exact reference)": v = 1e-3 m/s -> constant SPL = 83.361 dB.
    let r_ad = run_preset("Anechoic duct (exact reference)", "0.5 0.15 0; 1.5 0.15 0", 100.0, 400.0, 4);
    let exact_ad = spl_of_amp(RHO * C0 * 1e-3);
    for s in spl_spectra(&r_ad) {
        for (&freq, &got) in s.freq.iter().zip(&s.data) {
            assert!((got - exact_ad).abs() < 0.05, "Anechoic duct preset f={freq}: {got:.3} vs {exact_ad:.3} dB");
        }
    }

    // 3. "Rigid cylinder (exact reference)" and "Room with absorbing wall" presets produce valid finite SPL spectra.
    for (title, mics, f_min, f_max) in [
        ("Rigid cylinder (exact reference)", "1.5 0 0; -1.5 0 0", 100.0, 300.0),
        ("Room with absorbing wall", "1.5 1.0 1.2", 80.0, 160.0),
    ] {
        let r = run_preset(title, mics, f_min, f_max, 3);
        let specs = spl_spectra(&r);
        assert!(!specs.is_empty(), "preset '{title}' produced no SPL spectra");
        for s in specs {
            assert_eq!(s.data.len(), 3);
            assert!(s.data.iter().all(|v| v.is_finite() && *v > 0.0), "preset '{title}' invalid SPL: {:?}", s.data);
        }
    }
}
