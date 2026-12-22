//! Acoustics (WBM and 1D transfer-matrix duct) option coverage:
//!
//! 1. **Time-history and study-output-channel sources** (`ac_wall` / `ac_source` with
//!    `Time history (Fourier transform)` and `Study output channel (Fourier transform)`):
//!    - Anechoic 2D duct (`2.0 × 0.3 m`, `c = 340 m/s`, `rho = 1.225 kg/m^3`) driven at 100 Hz with
//!      piston velocity amplitude `v = 1 mm/s`. Exact traveling-wave pressure `|p| = rho c v = 0.4165 Pa`,
//!      `SPL = 83.361 dB`. Entering the 100 Hz tone via `Time history (Fourier transform)` (`FnSpec::Sine`)
//!      or via `Study output channel (Fourier transform)` (a 1 kg free rigid body shaken by
//!      `F(t) = m omega v sin(omega t)`) reproduces the `Constant amplitude` Frequency-study SPL at
//!      100 Hz within 0.1 dB (time history) and 0.5 dB (channel), with off-tone lines suppressed > 40 dB
//!      (time history) and > 25 dB (channel).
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
//!      closed-form SPL for the pulsating sphere, anechoic duct and rigid cylinder (modal series at 3
//!      frequencies and 2 points); the absorbing-wall room is compared with a separable modal Green's function series (rigid walls plus one
//!      `Z = 3 rho c` wall) and until its tolerance is set from a run it is checked for finite positive SPL.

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

    // Each source row is `(kind, key, option)`; `build_duct` passes exactly this row to the piston wall.
    let build_duct = |row: (&str, &str, &str)| -> Project {
        let mode = row.2;
        let mut bld = B::new(&format!("duct_src_{mode}"), "");
        let mut dom_p = ac_cavity("2D");
        dom_p.extend([("rho", n(RHO)), ("c", n(C0))]);
        let dom = bld.add("ac_domain", "Duct", 300.0, 260.0, &dom_p);
        bld.set_geom(dom, rect_cavity_asset("Duct", [0.0, 0.0], [2.0, 0.3]));

        let piston_params: Vec<(&str, Value)> = match mode {
            "Constant amplitude" => vec![("bc", ch("Normal velocity (vibrating)")), (row.1, ch(row.2)), ("vn", n(V_AMP))],
            "Time history (Fourier transform)" => vec![
                ("bc", ch("Normal velocity (vibrating)")),
                (row.1, ch(row.2)),
                ("vn_fn", f(FnSpec::Sine { amp: V_AMP, freq: F_TONE, phase: 0.0, offset: 0.0 })),
            ],
            _ => vec![
                ("bc", ch("Normal velocity (vibrating)")),
                (row.1, ch(row.2)),
                ("vn_ch", Value::Text("Driver | velocity z".into())),
            ],
        };
        let piston = bld.add(row.0, "Piston", 100.0, 200.0, &piston_params);
        let end = bld.add("ac_wall", "End", 500.0, 200.0, &[("bc", ch("Absorbing (ρc)"))]);
        let mic =
            bld.add("ac_mic", "Mic", 300.0, 100.0, &[("layout", ch("Single point")), ("pos", v3(1.0, 0.15, 0.0))]);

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
        if mode != "Constant amplitude" {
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
        if mode == "Constant amplitude" {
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

    let r_const = run(&build_duct(("ac_wall", "vn_src", "Constant amplitude")), 0);
    let r_fn = run(&build_duct(("ac_wall", "vn_src", "Time history (Fourier transform)")), 0);
    let r_ch = run(&build_duct(("ac_wall", "vn_src", "Study output channel (Fourier transform)")), 0);

    let s_const = find_spectrum(&r_const, "SPL at (");
    let s_fn = find_spectrum(&r_fn, "SPL at (");
    let s_ch = find_spectrum(&r_ch, "SPL at (");

    assert!((s_const.freq[1] - F_TONE).abs() < 1e-6);
    assert!(
        (s_const.data[1] - exact_spl).abs() < 0.05,
        "const amp SPL {:.3} vs exact {exact_spl:.3} dB",
        s_const.data[1]
    );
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
    assert!(
        s_fn.data[0] < s_fn.data[1] - 40.0 && s_fn.data[2] < s_fn.data[1] - 40.0,
        "time-history leakage: {:?}",
        s_fn.data
    );
    assert!(
        s_ch.data[0] < s_ch.data[1] - 25.0 && s_ch.data[2] < s_ch.data[1] - 25.0,
        "channel leakage: {:?}",
        s_ch.data
    );
}

#[test]
fn wbm_impedance_and_absorbing_walls_on_ac_wall_and_ac_obstacle() {
    // 1. `ac_wall`: Absorbing (rho c) and Impedance (Z = 3 rho c, R = +0.5) on a 2 m 2D duct.
    const LEN: f64 = 2.0;
    const V: f64 = 1.0e-3;
    let xs = [0.2, 1.0, 1.8];

    // The end-wall row is `(kind, key, option)`; the closure passes exactly this row to the model.
    let run_duct_end = |row: (&str, &str, &str), z_rel: f64, z_im: f64| -> CaseResult {
        let mut bld = B::new("duct_imp", "");
        let mut dom_p = ac_cavity("2D");
        dom_p.extend([("rho", n(RHO)), ("c", n(C0))]);
        let dom = bld.add("ac_domain", "Duct", 300.0, 260.0, &dom_p);
        bld.set_geom(dom, rect_cavity_asset("Duct", [0.0, 0.0], [LEN, 0.3]));
        let piston =
            bld.add("ac_wall", "Piston", 100.0, 200.0, &[("bc", ch("Normal velocity (vibrating)")), ("vn", n(V))]);
        let end = bld.add(row.0, "End", 500.0, 200.0, &[(row.1, ch(row.2)), ("z_rel", n(z_rel)), ("z_im", n(z_im))]);
        let pts = xs.iter().map(|x| format!("{x} 0.15 0")).collect::<Vec<_>>().join("; ");
        let mic =
            bld.add("ac_mic", "Mics", 300.0, 100.0, &[("layout", ch("Point list")), ("points", Value::Text(pts))]);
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
    let r_abs = run_duct_end(("ac_wall", "bc", "Absorbing (ρc)"), 1.0, 0.0);
    let exact_abs = spl_of_amp(RHO * C0 * V);
    for (s, &x) in spl_spectra(&r_abs).iter().zip(&xs) {
        for (&freq, &got) in s.freq.iter().zip(&s.data) {
            assert!((got - exact_abs).abs() < 0.05, "ac_wall Absorbing x={x} f={freq}: {got:.3} vs {exact_abs:.3} dB");
        }
    }

    // Resistive impedance end Z = 3 rho c (R = (3 - 1)/(3 + 1) = 0.5): exact 1D standing wave.
    let r_imp = run_duct_end(("ac_wall", "bc", "Impedance"), 3.0, 0.0);
    let j = C64::new(0.0, 1.0);
    let refl = C64::new(0.5, 0.0);
    for (s, &x) in spl_spectra(&r_imp).iter().zip(&xs) {
        for (&freq, &got) in s.freq.iter().zip(&s.data) {
            let k = 2.0 * PI * freq / C0;
            let p_exact = C64::new(RHO * C0 * V, 0.0) * ((-j * k * x).exp() + refl * (-j * k * (2.0 * LEN - x)).exp())
                / (C64::new(1.0, 0.0) - refl * (-j * 2.0 * k * LEN).exp());
            let exact = spl_of_amp(p_exact.norm());
            assert!((got - exact).abs() < 0.05, "ac_wall Impedance(3) x={x} f={freq}: {got:.3} vs {exact:.3} dB");
        }
    }

    // 2. `ac_obstacle`: 3D sphere (a = 0.5 m) with `Impedance` (Z = 2 rho c and complex 1.5 + 0.8j)
    //    and `Absorbing (ρc)` (Z = rho c) against independent Rayleigh-Mie partial-wave expansion.
    let a = 0.5;
    let mic_pts = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    for (tag, row, z_rel, z_im) in [
        ("absorbing", ("ac_obstacle", "bc", "Absorbing (ρc)"), 1.0, 0.0),
        ("imp_real", ("ac_obstacle", "bc", "Impedance"), 2.0, 0.0),
        ("imp_complex", ("ac_obstacle", "bc", "Impedance"), 1.5, 0.8),
    ] {
        let mut bld = B::new(&format!("sphere_{tag}"), "");
        let dom = bld.add(
            "ac_domain",
            "Fluid",
            300.0,
            260.0,
            &[("adim", ch("3D")), ("region", ch("Unbounded (radiation / scattering)")), ("rho", n(RHO)), ("c", n(C0))],
        );
        let obs =
            bld.add(row.0, "Sphere", 120.0, 120.0, &[(row.1, ch(row.2)), ("z_rel", n(z_rel)), ("z_im", n(z_im))]);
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
        let piston =
            bld.add("ac_wall", "Piston", 100.0, 200.0, &[("bc", ch("Normal velocity (vibrating)")), ("vn", n(1e-3))]);
        let end = bld.add("ac_wall", "End", 500.0, 200.0, &[("bc", ch("Absorbing (ρc)"))]);
        let line_array = ("ac_mic", "layout", "Line array");
        let mic = bld.add(
            line_array.0,
            "Array",
            300.0,
            100.0,
            &[
                (line_array.1, ch(line_array.2)),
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
                &[("pos", v3(0.0, y, 0.0)), ("skind", ch("Amplitude (Pa at 1 m)")), ("strength", n(1.0))],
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
        let mic =
            bld.add("ac_mic", "FarField", 500.0, 100.0, &[("layout", ch("Point list")), ("points", Value::Text(pts))]);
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
        assert!(
            specs[0].data[0] - specs[3].data[0] > 25.0,
            "broadside vs end-fire null: {:.1} vs {:.1} dB",
            specs[0].data[0],
            specs[3].data[0]
        );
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
    assert!(
        max_il_diff > 1.0,
        "expected IL to differ between Anechoic and ConstPressure sources: diff={max_il_diff:.3} dB"
    );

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
        let end = bld.add(
            "duct_end",
            "End",
            380.0,
            100.0,
            &[("end", ch(end_choice)), ("zeta_re", n(2.0)), ("zeta_im", n(0.0))],
        );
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
        let piston =
            bld.add("ac_wall", "Piston", 100.0, 200.0, &[("bc", ch("Normal velocity (vibrating)")), ("vn", n(V))]);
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
    assert!(
        spl_170 > spl_190 + 15.0,
        "mode (1,0) at 170 Hz ({spl_170:.1} dB) must peak above off-res 190 Hz ({spl_190:.1} dB)"
    );
    assert!(
        spl_2125 > spl_190 + 15.0,
        "mode (0,1) at 212.5 Hz ({spl_2125:.1} dB) must peak above off-res 190 Hz ({spl_190:.1} dB)"
    );
}

#[test]
fn wbm_example_presets_run_and_match_exact_references() {
    // The example row is `(kind, key, option)`; the closure passes exactly this row to the model.
    let run_preset = |row: (&str, &str, &str), mics: &str, f_min: f64, f_max: f64, n_freq: usize| -> CaseResult {
        let mut bld = B::new("wbm_preset", "");
        assert_eq!(row.0, "wbm_acoustics");
        bld.add(
            "wbm_acoustics", "WBM", 200.0, 100.0,
            &[
                ("mode", ch("WBM example model")),
                (row.1, ch(row.2)),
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
    let r_ps = run_preset(("wbm_acoustics", "example", "Pulsating sphere (exact reference)"), "1 0 0; 2 0 0", 100.0, 500.0, 5);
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
    let r_ad = run_preset(("wbm_acoustics", "example", "Anechoic duct (exact reference)"), "0.5 0.15 0; 1.5 0.15 0", 100.0, 400.0, 4);
    let exact_ad = spl_of_amp(RHO * C0 * 1e-3);
    for s in spl_spectra(&r_ad) {
        for (&freq, &got) in s.freq.iter().zip(&s.data) {
            assert!((got - exact_ad).abs() < 0.05, "Anechoic duct preset f={freq}: {got:.3} vs {exact_ad:.3} dB");
        }
    }

    // 3a. "Rigid cylinder (exact reference)": plane wave of 1 Pa amplitude on a rigid cylinder (a = 0.5 m).
    //     Modal series p = sum eps_n i^n [J_n(kr) - J_n'(ka) / H_n'(ka) H_n(kr)] cos(n theta) (Morse & Ingard, Ch. 8),
    //     evaluated independently (python3, Bessel integrals, c = 340 m/s, SPL of the rms amplitude), gives
    //     at (-1, 0, 0) / (1, 0, 0): 91.362 / 90.984 dB (20 Hz), 86.544 / 89.187 dB (216 Hz), 93.485 / 87.655 dB
    //     (412 Hz). Tolerance 0.05 dB, as for the sphere and duct presets (the preset records a run within 0.004 dB).
    let r_cyl = run_preset(("wbm_acoustics", "example", "Rigid cylinder (exact reference)"), "-1 0 0; 1 0 0", 20.0, 412.0, 3);
    let cyl_specs = spl_spectra(&r_cyl);
    assert_eq!(cyl_specs.len(), 2);
    let cyl_exact = [[91.362, 86.544, 93.485], [90.984, 89.187, 87.655]];
    for (s, exact_row) in cyl_specs.iter().zip(cyl_exact) {
        assert_eq!(s.data.len(), 3);
        for ((&freq, &got), exact) in s.freq.iter().zip(&s.data).zip(exact_row) {
            assert!((got - exact).abs() < 0.05, "Rigid cylinder preset {} f={freq}: {got:.3} vs {exact:.3} dB", s.name);
        }
    }

    // 3b. "Room with absorbing wall": 3.0 x 2.0 x 2.4 m box, rigid walls except x = Lx with a locally reacting
    //     impedance Z = 3 rho c (admittance ratio beta = 1/3), volume-velocity monopole Q = 1e-3 m^3/s at
    //     (0.4, 0.3, 0.5), microphone at (1.5, 1.0, 1.2). With one impedance wall the problem separates: transverse
    //     rigid modes psi = cos(ny pi y / Ly) cos(nz pi z / Lz), and for each of them a 1D Green's function in x with
    //     kx^2 = k^2 - (ny pi / Ly)^2 - (nz pi / Lz)^2, rigid at x = 0 (u1 = cos kx x) and
    //     dp/dx = -j k beta p at x = Lx (u2 = cos kx(Lx-x) + (j k beta / kx) sin kx(Lx-x), time factor e^{j w t}):
    //       p = j w rho Q sum psi(r) psi(r0) / Lambda_t * u1(x_<) u2(x_>) / C,
    //       C = u1' u2 - u1 u2' at x0, Lambda_t = integral psi^2 dy dz (Morse & Ingard, Ch. 9, Pierce, Ch. 6).
    //     The series (30 x 30 transverse modes; evanescent terms decay as exp(-kappa |x - x0|)) is evaluated here.
    let room_ref = |f: f64| -> f64 {
        let (lx, ly, lz) = (3.0_f64, 2.0_f64, 2.4_f64);
        let (x0, y0, z0) = (0.4_f64, 0.3_f64, 0.5_f64);
        let (xm, ym, zm) = (1.5_f64, 1.0_f64, 1.2_f64);
        let (q, beta) = (1.0e-3, 1.0 / 3.0);
        let w = 2.0 * PI * f;
        let k = w / C0;
        let mut sum = C64::new(0.0, 0.0);
        for ny in 0..30 {
            for nz in 0..30 {
                let (ky, kz) = (ny as f64 * PI / ly, nz as f64 * PI / lz);
                let kx = C64::new(k * k - ky * ky - kz * kz, 1e-12).sqrt();
                let a = C64::new(0.0, k * beta) / kx;
                let u1 = |x: f64| (kx * x).cos();
                let u2 = |x: f64| (kx * (lx - x)).cos() + a * (kx * (lx - x)).sin();
                let u1d0 = -kx * (kx * x0).sin();
                let u2d0 = kx * (kx * (lx - x0)).sin() - a * kx * (kx * (lx - x0)).cos();
                let wr = u1d0 * u2(x0) - u1(x0) * u2d0;
                let g = u1(x0) * u2(xm) / wr;
                let lam_y = if ny == 0 { ly } else { 0.5 * ly };
                let lam_z = if nz == 0 { lz } else { 0.5 * lz };
                let psi = (ky * ym).cos() * (kz * zm).cos() * (ky * y0).cos() * (kz * z0).cos();
                sum += g * (psi / (lam_y * lam_z));
            }
        }
        spl_of_amp((C64::new(0.0, w * RHO * q) * sum).norm())
    };
    // Reference convention: SPL of the rms amplitude, as for the sphere and cylinder presets above.
    let row = ("wbm_acoustics", "example", "Room with absorbing wall");
    let title = row.2;
    let r = run_preset(row, "1.5 1.0 1.2", 80.0, 160.0, 3);
    let specs = spl_spectra(&r);
    assert!(!specs.is_empty(), "preset '{title}' produced no SPL spectra");
    for s in specs {
        assert_eq!(s.data.len(), 3);
        for (&freq, &got) in s.freq.iter().zip(&s.data) {
            let want = room_ref(freq);
            measure(&format!("room_absorbing_wall_spl_{freq:.0}hz"), got, want);
            // observed -0.28 dB at 120 Hz and +0.29 dB at 160 Hz (0.4 and 0.5 %): the discretisation of the preset against
            // the modal series with 30 x 30 transverse modes (evanescent tail below 1e-4 dB), so 0.6 dB
            assert!(
                (got - want).abs() < 0.6,
                "room with absorbing wall at {freq} Hz: {got:.2} dB vs exact {want:.2} dB"
            );
        }
        assert!(s.data.iter().all(|v| v.is_finite() && *v > 0.0), "preset '{title}' invalid SPL: {:?}", s.data);
    }
}

/// `ac_obstacle` driven by `Time history (Fourier transform)`: a pulsating sphere (a = 0.2 m) in free space whose
/// surface velocity is the sine `vn_fn(t) = v sin(2 pi 200 t)`, v = 1 mm/s. The exact radiated pressure of a
/// pulsating sphere is |p(r)| = rho c v (a / r) ka / sqrt(1 + (ka)^2) (Kinsler et al., *Fundamentals of Acoustics*,
/// §7.5), SPL of the rms amplitude as for the example presets. The Fourier transform of 40 whole periods
/// (t_end = 0.2 s) puts the tone on the 200 Hz line (0.1 dB, as for the `ac_wall` time-history source above) and the
/// 100 Hz and 300 Hz lines carry only leakage (more than 40 dB below).
#[test]
fn obstacle_time_history_velocity_source_radiates_the_pulsating_sphere_field() {
    const V_AMP: f64 = 1.0e-3;
    const A: f64 = 0.2;
    const F_TONE: f64 = 200.0;
    // `(kind, key, option)` of the source; the model receives exactly this row.
    let row = ("ac_obstacle", "vn_src", "Time history (Fourier transform)");
    let mut bld = B::new("sphere_time_history", "");
    let dom = bld.add(
        "ac_domain",
        "Fluid",
        300.0,
        260.0,
        &[("adim", ch("3D")), ("region", ch("Unbounded (radiation / scattering)")), ("rho", n(RHO)), ("c", n(C0))],
    );
    let obs = bld.add(
        row.0,
        "Sphere",
        120.0,
        120.0,
        &[
            ("bc", ch("Normal velocity (vibrating)")),
            (row.1, ch(row.2)),
            ("vn_fn", f(FnSpec::Sine { amp: V_AMP, freq: F_TONE, phase: 0.0, offset: 0.0 })),
        ],
    );
    bld.set_geom(obs, sphere_asset("Sphere", [0.0; 3], A));
    let mic = bld.add(
        "ac_mic",
        "Mic",
        420.0,
        120.0,
        &[("layout", ch("Point list")), ("points", Value::Text("1 0 0; 2 0 0".into()))],
    );
    let ac = bld.add(
        "wbm_acoustics",
        "Acoustics",
        560.0,
        260.0,
        &[
            ("mode", ch("Acoustic model built on the map")),
            ("n_trunc", n(1.5)),
            ("store_fields", b(false)),
            ("f_min", n(100.0)),
            ("f_max", n(300.0)),
            ("n_freq", i(3)),
            ("t_from", n(0.0)),
            ("window", ch("Rectangular")),
        ],
    );
    for c in [obs, mic] {
        bld.con(c, "domain", dom, "boundaries");
    }
    bld.con(ac, "model", dom, "boundaries");
    // A mechanical body only gives the transient study something to step, as in the `ac_wall` test above.
    bld.add(
        "body",
        "Idle",
        100.0,
        420.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.01, 0.01, 0.01)),
            ("collide", b(false)),
        ],
    );
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.t_end = 0.20;
    p.study.dt = 2.0e-4;
    p.study.out_dt = 2.0e-4;
    let r = run(&p, 0);
    let specs = spl_spectra(&r);
    assert_eq!(specs.len(), 2, "two microphones expected");
    for (s, dist) in specs.iter().zip([1.0_f64, 2.0]) {
        assert!((s.freq[1] - F_TONE).abs() < 1e-6, "middle line {} Hz", s.freq[1]);
        let ka = 2.0 * PI * F_TONE * A / C0;
        let exact = spl_of_amp(RHO * C0 * V_AMP * (A / dist) * ka / (1.0 + ka * ka).sqrt());
        measure(&format!("obstacle_time_history_spl_r{dist}"), s.data[1], exact);
        // observed -0.019 dB at both distances (the 200 us step and the 0.2 s window); bound 0.04 dB
        assert!((s.data[1] - exact).abs() < 0.04, "r = {dist} m: {:.3} dB vs pulsating sphere {exact:.3} dB", s.data[1]);
        assert!(
            s.data[0] < s.data[1] - 40.0 && s.data[2] < s.data[1] - 40.0,
            "r = {dist} m: leakage lines {:?} dB against the tone {:.3} dB",
            s.data,
            s.data[1]
        );
    }
}


// Merged from acoustics/options_acoustics.rs
mod merged_options_acoustics {
    // Acoustic component options that the other acoustics tests leave out or name only through library constants:
    // the sector partition of a 2D near field, arc microphone arrays, time-history and study-channel excitation of
    // plane waves and point sources, viscothermal losses of the expansion chamber and the side tube, and the
    // faces, point source and logarithmic spacing of the plate-backed air cavity.
    //
    // References:
    // * Rigid circular cylinder (a = 0.5 m) in a plane wave of 1 Pa: modal series p = sum eps_n i^n [J_n(kr) - J_n'(ka) /
    //   H_n'(ka) H_n(kr)] cos(n theta) (Morse and Ingard, Theoretical Acoustics, sec. 8.2), SPL at (-1, 0, 0) / (1, 0, 0) of
    //   91.362 / 86.544 / 93.485 / 92.632 / 89.208 / 94.684 dB and 90.984 / 89.187 / 87.655 / 86.520 / 85.609 / 84.844 dB at
    //   20 / 216 / 412 / 608 / 804 / 1000 Hz; the library's closed form `wbm::analytic::pressure` evaluates the same series.
    // * Free-field monopole of volume velocity Q: |p| = omega rho Q / (4 pi r) (Kinsler et al., Fundamentals of Acoustics).
    // * Plane-wave duct with a lossy expansion chamber (Munjal, Acoustics of Ducts and Mufflers): transmission loss
    //   TL = 20 log10 |cos(theta) + (j/2) sin(theta) (m + 1/m)| with the complex electrical length theta = k_c L, the Kirchhoff
    //   wavenumber k_c = omega/c + alpha (1 - j) and area ratio m; for a side tube closed at its end and a plane-wave duct
    //   TL = 20 log10 |1 + (j/2) (S_s / S_1) tan(theta)|.
    // * Cavity faces: the coupled plate-cavity frequencies of Dowell, Gorman and Smith (1977) do not depend on which face of the
    //   box the panel closes: 51.68, 68.14, 82.86, 97.32 Hz.

    use crate::common::*;
    use num_complex::Complex64 as C64;
    use omp::acoustics1d::lns;
    use omp::acoustics1d::tmm::Gas;
    use omp::demos::{pnum, pv2};
    use omp::model::SteppingMode;
    use std::f64::consts::PI;
    use wbm::geom::V3;

    const P_REF: f64 = 2.0e-5;

    fn spl_of_amp(p_amp: f64) -> f64 {
        20.0 * (p_amp / 2.0_f64.sqrt() / P_REF).log10()
    }

    fn spl_spectra(r: &CaseResult) -> Vec<&omp::wbm_link::Spectrum> {
        r.spectra.iter().filter(|s| s.name.starts_with("SPL at (")).collect()
    }

    fn curve<'a>(r: &'a CaseResult, name: &str) -> &'a omp::run::Curve {
        r.curves.iter().find(|c| c.name == name).unwrap_or_else(|| {
            panic!("no curve '{name}': {:?}", r.curves.iter().map(|c| (&c.comp, &c.name)).collect::<Vec<_>>())
        })
    }

    // ---------------------------------------------------------------------------------------------
    // ac_domain partition, ac_mic arc array
    // ---------------------------------------------------------------------------------------------

    #[test]
    fn sector_partition_of_the_near_field_reproduces_the_rigid_cylinder_series() {
        // 0.1 dB against the modal series: the automatic partition of the same model agrees to 0.004 dB (the demo's record),
        // the sector partition of Bergen (2010) differs by the subdomain shapes (truncation of the wave expansions) only.
        let exact_m1 = [91.362, 86.544, 93.485, 92.632, 89.208, 94.684];
        let exact_p1 = [90.984, 89.187, 87.655, 86.520, 85.609, 84.844];
        for (kind, key, opt) in [("ac_domain", "partition", "Sectors around the obstacle (2D)")] {
            let mut p = demo_id("wbm_cyl_rigid");
            set_attr(&mut p, kind, key, ch(opt));
            let r = run(&p, 0);
            let specs = spl_spectra(&r);
            assert_eq!(specs.len(), 2, "two microphones");
            let (s_m1, s_p1) = match specs[0].name.contains("(-1") {
                true => (specs[0], specs[1]),
                false => (specs[1], specs[0]),
            };
            assert_eq!(s_m1.data.len(), 6, "six sweep lines");
            let mut worst = 0.0_f64;
            for (k, f) in s_m1.freq.iter().enumerate() {
                worst = worst.max((s_m1.data[k] - exact_m1[k]).abs()).max((s_p1.data[k] - exact_p1[k]).abs());
                assert!((s_m1.data[k] - exact_m1[k]).abs() < 0.1, "(-1,0,0) at {f:.0} Hz: {:.3} vs {:.3} dB", s_m1.data[k], exact_m1[k]);
                assert!((s_p1.data[k] - exact_p1[k]).abs() < 0.1, "(1,0,0) at {f:.0} Hz: {:.3} vs {:.3} dB", s_p1.data[k], exact_p1[k]);
            }
            crate::common::measure("sector_partition_worst_db", worst, 0.0);
        }
    }

    #[test]
    fn arc_microphone_array_samples_a_circle_of_a_free_field_monopole() {
        // Monopole of Q = 1e-3 m3/s at 200 Hz (rho = 1.225, c = 340): |p| = omega rho Q / (4 pi r) on the whole arc r = 2 m.
        for (kind, key, opt) in [("ac_mic", "layout", "Arc array")] {
            let mut p = demo_id("wbm_monopole_transient_sources_cases");
            set_attr(&mut p, "ac_source", "s_src", ch("Constant amplitude"));
            for (k, v) in [
                (key, ch(opt)),
                ("center", v3(0.0, 0.0, 0.0)),
                ("radius", n(2.0)),
                ("normal", v3(0.0, 0.0, 1.0)),
                ("a0", n(0.0)),
                ("a1", n(180.0)),
                ("count", i(5)),
            ] {
                set_attr(&mut p, kind, k, v);
            }
            p.study.kind = StudyKind::Frequency;
            p.study.f_min = 200.0;
            p.study.f_max = 200.0;
            p.study.n_freq = 1;
            p.study.freq_log = false;
            let r = run(&p, 0);
            let specs = spl_spectra(&r);
            assert_eq!(specs.len(), 5, "five microphones on the arc");
            let p_amp = 2.0 * PI * 200.0 * 1.225 * 1e-3 / (4.0 * PI * 2.0);
            let exact = spl_of_amp(p_amp);
            let coords = |name: &str| -> Vec<f64> {
                name.trim_start_matches("SPL at (")
                    .trim_end_matches(')')
                    .split(',')
                    .map(|t| t.trim().parse::<f64>().unwrap_or_else(|_| panic!("microphone name '{name}'")))
                    .collect()
            };
            for (k, s) in specs.iter().enumerate() {
                let c = coords(&s.name);
                let ang = (45.0 * k as f64).to_radians();
                crate::common::measure(&format!("arc_mic_{k}_spl"), s.data[0], exact);
                assert!((c[0] - 2.0 * ang.cos()).abs() < 1e-3 && (c[1] - 2.0 * ang.sin()).abs() < 1e-3 && c[2].abs() < 1e-9, "microphone {k} at {c:?}");
                // 0.1 dB: the 2 cm rigid ball that anchors the 3D exterior scatters below 0.1 % (0.01 dB).
                // 2e-3 dB: at most 1.1e-3 dB observed (the 5 point-source level samples of the arc)
                assert!((s.data[0] - exact).abs() < 2e-3, "arc microphone {k}: {:.3} vs {exact:.3} dB", s.data[0]);
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Time-history and study-channel excitation
    // ---------------------------------------------------------------------------------------------

    #[test]
    fn plane_wave_amplitude_from_a_time_history_or_a_study_channel_matches_the_cylinder_series() {
        // Tone of 500 Hz (50 whole periods in the 0.1 s record, Hann window) on the 125 / 250 / 500 / 1000 Hz logarithmic lines.
        // Exact series at the 500 Hz line from the library's closed form (0.02 dB for the time history, 0.01 dB observed;
        // 0.15 dB for the channel, 0.07 dB observed: the driven mass has a start-up transient as in the other channel tests);
        // the other lines carry only leakage and stay 25 dB below.
        let model = wbm::examples::by_id("cyl_rigid").expect("library example");
        let an = model.analytic.as_ref().expect("exact solution");
        let inc = wbm::model::PlaneWave { dir: [1.0, 0.0, 0.0], amp: num_complex::Complex64::new(1.0, 0.0) };
        let k = 2.0 * PI * 500.0 / 340.0;
        let exact = |x: f64| {
            let pe = wbm::analytic::pressure(an, V3::xy(x, 0.0), k, 1.225, 340.0, Some(&inc)).expect("exact pressure");
            20.0 * (pe.norm() / 2.0_f64.sqrt() / P_REF).log10()
        };
        for (kind, key, opt, tol) in [
            ("ac_plane_wave", "a_src", "Study output channel (Fourier transform)", 0.15),
            ("ac_plane_wave", "a_src", "Time history (Fourier transform)", 0.02),
        ] {
            let mut p = demo_id("wbm_plane_wave_cylinder_transient_sources_cases");
            set_attr(&mut p, kind, key, ch(opt));
            let r = run(&p, 0);
            let specs = spl_spectra(&r);
            assert_eq!(specs.len(), 2, "two microphones");
            for s in specs {
                let x = if s.name.contains("(-1") { -1.0 } else { 1.0 };
                assert_eq!(s.freq.len(), 4, "four lines");
                assert!((s.freq[2] - 500.0).abs() < 1e-6 * 500.0, "third line {} Hz", s.freq[2]);
                let want = exact(x);
                crate::common::measure(&format!("plane_wave_{}_{x}", opt.len()), s.data[2], want);
                assert!((s.data[2] - want).abs() < tol, "{opt}, x = {x}: {:.3} vs series {want:.3} dB", s.data[2]);
                for j in [0usize, 1, 3] {
                    assert!(s.data[j] < s.data[2] - 25.0, "{opt}: line {j} {:.1} dB vs tone {:.1} dB", s.data[j], s.data[2]);
                }
            }
        }
    }

    #[test]
    fn point_source_strength_from_a_time_history_matches_the_free_field_monopole() {
        // Q = 1e-3 m3/s at 200 Hz (third of the lines 100 / 141 / 200 / 283 / 400 Hz): |p| = omega rho Q / (4 pi r) at r = 1 m and 2 m.
        for (kind, key, opt) in [("ac_source", "s_src", "Time history (Fourier transform)")] {
            let mut p = demo_id("wbm_monopole_transient_sources_cases");
            set_attr(&mut p, kind, key, ch(opt));
            let r = run(&p, 0);
            let specs = spl_spectra(&r);
            assert_eq!(specs.len(), 2, "two microphones");
            for (s, dist) in specs.iter().zip([1.0_f64, 2.0]) {
                assert!((s.freq[2] - 200.0).abs() < 1e-6 * 200.0, "third line {} Hz", s.freq[2]);
                let want = spl_of_amp(2.0 * PI * 200.0 * 1.225 * 1e-3 / (4.0 * PI * dist));
                crate::common::measure(&format!("monopole_time_history_r{dist}"), s.data[2], want);
                // 0.1 dB: the 2 cm ball anchoring the 3D exterior scatters below 0.1 % (0.01 dB), Hann window amplitude-corrected.
                // 0.02 dB: 0.01 dB observed at r = 2 m
                assert!((s.data[2] - want).abs() < 0.02, "r = {dist} m: {:.3} vs {want:.3} dB", s.data[2]);
                for j in [0usize, 1, 3, 4] {
                    assert!(s.data[j] < s.data[2] - 25.0, "line {j}: {:.1} dB vs tone {:.1} dB", s.data[j], s.data[2]);
                }
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Viscothermal losses of duct elements
    // ---------------------------------------------------------------------------------------------

    fn duct_with(element: &str, params: &[(&str, Value)], loss: &str, f_lo: f64, f_hi: f64) -> CaseResult {
        let mut b = B::new("duct_loss", "");
        let src = b.add("duct_source", "Source", 100.0, 100.0, &[("T", n(293.15))]);
        let inlet = b.add("duct_pipe", "Inlet", 250.0, 100.0, &[("d", n(0.04)), ("len", n(0.3))]);
        let mut attrs: Vec<(&str, Value)> = params.to_vec();
        attrs.push(("losses", ch(loss)));
        let el = b.add(element, "Element", 400.0, 100.0, &attrs);
        let outlet = b.add("duct_pipe", "Outlet", 550.0, 100.0, &[("d", n(0.04)), ("len", n(0.3))]);
        let end = b.add("duct_end", "Termination", 700.0, 100.0, &[("end", ch("Anechoic"))]);
        b.con(src, "out", inlet, "in");
        b.con(inlet, "out", el, "in");
        b.con(el, "out", outlet, "in");
        b.con(outlet, "out", end, "in");
        let mut p = b.p;
        p.study.kind = StudyKind::Frequency;
        p.study.f_min = f_lo;
        p.study.f_max = f_hi;
        p.study.n_freq = 3;
        p.study.freq_log = false;
        p.study.gravity = [0.0; 3];
        run(&p, 0)
    }

    #[test]
    fn chamber_viscothermal_losses_add_the_kirchhoff_attenuation_to_the_transmission_loss() {
        // Expansion chamber D = 120 mm, L = 0.3 m between 40 mm tubes (m = 9), three lines around the first pass band c / (2 L).
        // Closed form with the complex electrical length of the Kirchhoff wavenumber. Tolerance 5e-3 dB on the Kirchhoff element
        // (3.0e-3 dB observed; the loss correction of the characteristic impedance, O(alpha / k) = 0.2 %, changes the 0.14 dB
        // addition by 1e-4 dB) and 1.5e-3 dB on the LNS element (9e-4 dB observed; the two wavenumbers differ by O(1 / s) = 0.2 %
        // at s = 930).
        let gas = Gas::air(293.15, 101325.0);
        let (m, len, a) = (9.0_f64, 0.3_f64, 0.06_f64);
        let f0 = gas.c / (2.0 * len);
        let chamber = [("d_in", n(0.04)), ("d_c", n(0.12)), ("d_out", n(0.04)), ("len", n(len))];
        let tl_exact = |f: f64| -> f64 {
            let w = 2.0 * PI * f;
            let alpha = lns::kirchhoff_alpha(&gas, a, w);
            let theta = C64::new(w / gas.c + alpha, -alpha) * len;
            let t = theta.cos() + C64::new(0.0, 0.5) * theta.sin() * (m + 1.0 / m);
            20.0 * t.norm().log10()
        };
        let lossless = duct_with("duct_chamber", &chamber, "None", f0 - 10.0, f0 + 10.0);
        for (kind, key, opt, tol) in [
            ("duct_chamber", "losses", "Kirchhoff (wide duct)", 5e-3),
            ("duct_chamber", "losses", "LNS (narrow duct, Zwikker-Kosten / Stinson)", 1.5e-3),
        ] {
            assert_eq!((kind, key), ("duct_chamber", "losses"));
            let r = duct_with(kind, &chamber, opt, f0 - 10.0, f0 + 10.0);
            let (tl, tl0) = (curve(&r, "transmission loss"), curve(&lossless, "transmission loss"));
            assert_eq!(tl.x.len(), 3, "three lines");
            for ((f, y), y0) in tl.x.iter().zip(&tl.y).zip(&tl0.y) {
                let want = tl_exact(*f);
                crate::common::measure(&format!("chamber_tl_{}_{f:.0}", opt.len()), *y, want);
                assert!((y - want).abs() < tol, "{opt} at {f:.1} Hz: TL {y:.4} dB vs {want:.4} dB");
                assert!(*y > *y0 + 0.05, "{opt} at {f:.1} Hz: losses must add transmission loss ({y:.4} dB vs lossless {y0:.4} dB)");
            }
        }
    }

    #[test]
    fn stub_viscothermal_losses_bound_the_quarter_wave_resonance() {
        // Closed side tube d = 20 mm, L = 0.25 m (no end correction) on a 40 mm duct: lossless the transmission loss at c / (4 L)
        // is unbounded, with the wall boundary layer it is TL = 20 log10 |1 + (j/2) (S_s / S_1) tan(k_c L)| ~ 20 dB. Tolerance 0.1 dB
        // on both elements (0.06 dB and 0.05 dB observed; the O(1 / s) = 1 % in alpha at s = 120 and the characteristic
        // impedance loss correction O(alpha / k) = 1 % bound the model difference at that size).
        let gas = Gas::air(293.15, 101325.0);
        let (len, a) = (0.25_f64, 0.01_f64);
        let f0 = gas.c / (4.0 * len);
        let stub = [("d", n(0.02)), ("len", n(len)), ("end", ch("Closed (quarter-wave resonator)")), ("end_corr", n(0.0))];
        let tl_exact = |f: f64| -> f64 {
            let w = 2.0 * PI * f;
            let alpha = lns::kirchhoff_alpha(&gas, a, w);
            let theta = C64::new(w / gas.c + alpha, -alpha) * len;
            let t = C64::new(1.0, 0.0) + C64::new(0.0, 0.5) * 0.25 * theta.tan();
            20.0 * t.norm().log10()
        };
        for (kind, key, opt, tol) in [
            ("duct_stub", "losses", "Kirchhoff (wide duct)", 0.1),
            ("duct_stub", "losses", "LNS (narrow duct, Zwikker-Kosten / Stinson)", 0.1),
        ] {
            assert_eq!((kind, key), ("duct_stub", "losses"));
            let r = duct_with(kind, &stub, opt, f0 - 10.0, f0 + 10.0);
            let tl = curve(&r, "transmission loss");
            assert_eq!(tl.x.len(), 3, "three lines");
            for (f, y) in tl.x.iter().zip(&tl.y) {
                let want = tl_exact(*f);
                crate::common::measure(&format!("stub_tl_{}_{f:.0}", opt.len()), *y, want);
                assert!((y - want).abs() < tol, "{opt} at {f:.1} Hz: TL {y:.3} dB vs {want:.3} dB");
            }
            let mid = tl.y[1];
            assert!(mid.is_finite() && mid > 10.0 && mid < 40.0, "{opt}: resonance TL {mid} dB must be bounded by the losses");
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Plate-backed air cavity: faces, point source, logarithmic spacing
    // ---------------------------------------------------------------------------------------------

    /// The aluminium panel of the Dowell problem (0.5 x 0.4 m, 1 mm, simply supported) in `plane`, closing the air box
    /// `size` at `origin` on `face`.
    fn panel_cavity(face: &str, size: [f64; 3], origin: [f64; 3], plane: Plane, extra: &[(&str, Value)]) -> Project {
        let mut b = B::new("panel_on_face", "");
        let plate = b.add(
            "fe_shell",
            "Panel",
            360.0,
            230.0,
            &[
                ("element", ch("Reissner shell (4-node)")),
                ("t", n(0.001)),
                ("E", n(7.0e10)),
                ("nu", n(0.3)),
                ("rho", n(2700.0)),
                ("gravity", Value::Bool(false)),
            ],
        );
        let pt = |u: f64, v: f64| plane.to_world([u, v]);
        let sub = |a: [f64; 3], c: [f64; 3]| [a[0] - c[0], a[1] - c[1], a[2] - c[2]];
        let (e_u, e_v) = (sub(pt(1.0, 0.0), pt(0.0, 0.0)), sub(pt(0.0, 1.0), pt(0.0, 0.0)));
        let edges = [
            ("edge x0", pt(0.0, 0.2), e_u),
            ("edge x1", pt(0.5, 0.2), e_u),
            ("edge y0", pt(0.25, 0.0), e_v),
            ("edge y1", pt(0.25, 0.4), e_v),
        ];
        let mut ifaces: Vec<GeomInterfaceDef> = edges
            .iter()
            .map(|(name, point, normal)| GeomInterfaceDef {
                name: (*name).into(),
                entity_kind: GeomEntityKind::Line,
                selectors: vec![GeomSelector::Plane { point: *point, normal: *normal, tol: 1.5e-6 }],
                surface_only: true,
                frame_axis: None,
                default_domain: Some(omp::library::Domain::Mech),
            })
            .collect();
        ifaces.push(GeomInterfaceDef {
            name: "wetted".into(),
            entity_kind: GeomEntityKind::Face,
            selectors: vec![GeomSelector::All],
            surface_only: true,
            frame_axis: None,
            default_domain: Some(omp::library::Domain::Mech),
        });
        let mut asset = shell_asset(
            vec![geom_union(GeomOp::Rect { center: pv2([0.25, 0.2]), size: pv2([0.5, 0.4]), angle_deg: pnum(0.0) })],
            ifaces,
            0.025,
        );
        asset.plane = plane;
        b.set_geom(plate, asset);
        let pinned = [("crx", Value::Bool(false)), ("cry", Value::Bool(false)), ("crz", Value::Bool(false))];
        for (k, (name, _, _)) in edges.iter().enumerate() {
            let s = b.add("fixed_support", &format!("Pin {name}"), 120.0, 110.0 + 80.0 * k as f32, &pinned);
            b.con(s, "to", plate, name);
        }
        let mut attrs: Vec<(&str, Value)> = vec![
            ("lx", n(size[0])),
            ("ly", n(size[1])),
            ("lz", n(size[2])),
            ("origin", v3(origin[0], origin[1], origin[2])),
            ("face", ch(face)),
            ("element", ch("P2 (Tet10)")),
            ("h", n(0.05)),
            ("n_cavity_modes", Value::Int(20)),
            ("rho", n(1.21)),
            ("c", n(343.0)),
            ("walls", ch("Rigid")),
            ("eta", n(0.01)),
        ];
        attrs.extend(extra.iter().cloned());
        let cav = b.add("vibroacoustic_cavity", "Air cavity", 620.0, 230.0, &attrs);
        b.con(cav, "body", plate, "wetted");
        let s = &mut b.p.study;
        s.kind = StudyKind::Modal;
        s.n_modes = 12;
        s.gravity = [0.0; 3];
        s.solver_qr = false;
        b.p
    }

    #[test]
    fn panel_on_any_face_of_the_air_box_gives_the_same_coupled_modes() {
        // Dowell, Gorman and Smith (1977) modal solution: 51.68, 68.14, 82.86, 97.32 Hz, independent of the face the panel closes.
        // Tolerance 1.5 % as for the panel on the top face (the 20 x 16 shell mesh and 2 x 50 mm P2 cavity mesh).
        let dowell = [51.68, 68.14, 82.86, 97.32];
        let on_x = |x0: f64| Plane { origin: [x0, 0.0, 0.0], rot: [90.0, 0.0, 90.0] };
        let on_y = |y0: f64| Plane { origin: [0.0, y0, 0.0], rot: [90.0, 0.0, 0.0] };
        for (kind, key, opt) in [
            ("vibroacoustic_cavity", "face", "x max"),
            ("vibroacoustic_cavity", "face", "x min"),
            ("vibroacoustic_cavity", "face", "y max"),
            ("vibroacoustic_cavity", "face", "y min"),
            ("vibroacoustic_cavity", "face", "z min (bottom)"),
        ] {
            assert_eq!((kind, key), ("vibroacoustic_cavity", "face"));
            let (size, plane) = match opt {
                "x max" => ([0.1, 0.5, 0.4], on_x(0.1)),
                "x min" => ([0.1, 0.5, 0.4], on_x(0.0)),
                "y max" => ([0.5, 0.1, 0.4], on_y(0.1)),
                "y min" => ([0.5, 0.1, 0.4], on_y(0.0)),
                _ => ([0.5, 0.4, 0.1], Plane { origin: [0.0; 3], rot: [0.0; 3] }),
            };
            let r = run(&panel_cavity(opt, size, [0.0; 3], plane, &[]), 0);
            for (k, want) in dowell.iter().enumerate() {
                let got = metric(&r, "Air cavity", &format!("coupled f {}", k + 1));
                crate::common::measure(&format!("cavity_face_{}_f{}", opt.len(), k + 1), got, *want);
                // 1.2 %: the coarse plate-cavity mesh; -0.7 % at the fourth mode (observed), at most 0.24 % at the others
                assert!(rel(got, *want) < 0.012, "face {opt}: coupled f {} = {got:.2} Hz vs {want} Hz", k + 1);
            }
        }
    }

    #[test]
    fn cavity_point_source_response_has_its_peaks_at_the_coupled_modes_on_a_logarithmic_grid() {
        // Volume-velocity source in the box swept 20 ... 160 Hz in 141 points: with logarithmic spacing the grid is geometric
        // f_i = 20 (8)^(i / 140), and the SPL has local maxima at the coupled modes that move air, 82.86 and 112.17 Hz (Dowell et al.),
        // found on the grid within 3 % (one grid step is 1.5 %, the finite element mesh moves the modes by up to 1 %).
        let extra = [
            ("excitation", ch("Point source in the cavity (volume velocity)")),
            ("q_src", n(1.0e-4)),
            ("src_point", v3(0.05, 0.1, 0.1)),
            ("f_min", n(20.0)),
            ("f_max", n(160.0)),
            ("n_freq", Value::Int(141)),
            ("probes", Value::Text("0.05 0.25 0.2".into())),
            ("spacing", ch("Logarithmic")),
        ];
        for (kind, key, opt) in [("vibroacoustic_cavity", "excitation", "Point source in the cavity (volume velocity)")] {
            assert_eq!((kind, key), ("vibroacoustic_cavity", "excitation"));
            let plane = Plane { origin: [0.0; 3], rot: [90.0, 0.0, 90.0] };
            let r = run(&panel_cavity("x min", [0.1, 0.5, 0.4], [0.0; 3], plane, &extra), 0);
            let spl = r
                .spectra
                .iter()
                .find(|s| s.name.starts_with("SPL"))
                .unwrap_or_else(|| panic!("no SPL spectrum for {opt}: {:?}", r.spectra.iter().map(|s| s.name.clone()).collect::<Vec<_>>()));
            assert_eq!(spl.freq.len(), 141);
            for (i, f) in spl.freq.iter().enumerate() {
                let want = 20.0 * 8.0_f64.powf(i as f64 / 140.0);
                assert!((f - want).abs() < 1e-6 * want, "grid point {i}: {f} Hz vs geometric {want} Hz");
            }
            let peaks: Vec<f64> = (1..spl.freq.len() - 1)
                .filter(|&i| spl.data[i] > spl.data[i - 1] && spl.data[i] > spl.data[i + 1])
                .map(|i| spl.freq[i])
                .collect();
            crate::common::measure("cavity_source_n_peaks", peaks.len() as f64, f64::NAN);
            for want in [82.86, 112.17] {
                assert!(peaks.iter().any(|f| rel(*f, want) < 0.03), "no SPL maximum within 3 % of {want} Hz: peaks at {peaks:?} Hz");
            }
        }
    }
}


// Merged from acoustics/options_wbm.rs
mod merged_options_wbm {
    // Acoustics (WBM) options that the other acoustics tests leave out: the built-in WBM example models
    // that have no entry in the exact-reference sweep test, the model-file mode, the logarithmic frequency
    // spacing and the Hann window of the transient analysis.
    //
    // References:
    // * Examples with an exact solution (`Model::analytic`): total pressure of the classical modal series
    //   (Morse and Ingard, Theoretical Acoustics, ch. 8; Bowman, Senior and Uslenghi, Electromagnetic and
    //   Acoustic Scattering by Simple Shapes) evaluated by the library's closed form `wbm::analytic::pressure`
    //   at the example's probes; SPL = 20 log10(|p| / sqrt(2) / 20 uPa). Tolerance 0.01 dB (observed: below
    //   3e-5 dB for the analytic-subdomain models; 0.02 dB for the hybrid finite element monopole (-0.012 dB at 275 Hz and
    //   -0.013 dB at 500 Hz) and 0.4 dB for the hybrid rigid sphere, whose voxel surface reads 0.25 dB off at 600 Hz). The 2D
    //   piston in a baffle has the one low-frequency exception: at 20 Hz (k r = 0.22 at the truncation circle) its
    //   few Cartesian wave functions (14 modes at geo_factor = 2.0) reach +0.11 dB on-axis at [0, 1, 0] and +0.38 dB
    //   off-axis at [1, 0.5, 0] (4.4 % pressure error from the velocity discontinuity at x = +-0.5 m, converging to
    //   0.01 dB at geo_factor = 6.0); tolerance 0.45 dB at 20 Hz and 0.15 dB at higher frequencies (observed <= 0.06 dB
    //   at 610 and 1200 Hz).
    // * Examples without an exact solution: the same problem rebuilt on the model map from acoustic
    //   components is an independent route to the wave based model (component to model translation, own
    //   geometry construction), so its SPL at the probes must equal the built-in example to 5e-4 dB
    //   (exact for identical geometry; polygon and automatic partitions differ by the partition only; observed
    //   worst deviation 1e-4 dB for the non-convex cavity, below 1e-9 dB for the others; tolerance 5e-4 dB).
    // * Model file: the JSON of an example model, read back, is the same model (same SPL to 1e-6 dB).
    // * Logarithmic spacing: n points between f_min and f_max with constant ratio, f_i = f_min (f_max / f_min)^(i / (n - 1)).
    // * Hann window: the transform of a record that is not a whole number of periods leaks the forcing line
    //   into the other lines of a rectangular window (sidelobes fall as 1/offset), the amplitude-corrected
    //   Hann window (sidelobes fall as 1/offset^3) keeps the line amplitude and suppresses the leakage.

    use crate::common::*;
    use wbm::geom::V3;

    const P_REF: f64 = 2.0e-5;

    /// SPL spectra of the microphones, in microphone order.
    fn spl_spectra(r: &CaseResult) -> Vec<&omp::wbm_link::Spectrum> {
        r.spectra.iter().filter(|s| s.name.starts_with("SPL at (")).collect()
    }

    /// The built-in example of the library rebuilt as a project with the example selected by `title`.
    fn example_project(id: &str, title: &str, n_freq: usize) -> Project {
        let mut p = omp::demos::wbm::wbm_demo(id);
        set_attr(&mut p, "wbm_acoustics", "example", ch(title));
        p.study.n_freq = n_freq;
        p
    }

    #[test]
    fn wbm_example_models_with_exact_solution_match_the_closed_form() {
        // every row is run and all misses are reported together
        let mut bad: Vec<String> = Vec::new();
        for (kind, key, title, id) in [
            ("wbm_acoustics", "example", "Cylinder + transparent level (exact reference)", "ml_transparent"),
            ("wbm_acoustics", "example", "Hemisphere on a baffle (exact reference)", "hemisphere_baffle"),
            ("wbm_acoustics", "example", "Impedance sphere (exact reference)", "impedance_sphere"),
            ("wbm_acoustics", "example", "Monopole inside the FE region (exact reference)", "fe_monopole"),
            ("wbm_acoustics", "example", "Piston in a rigid baffle (exact reference)", "piston_baffle"),
            ("wbm_acoustics", "example", "Pulsating cylinder (exact reference)", "pulsating_cyl"),
            ("wbm_acoustics", "example", "Rigid sphere (exact reference)", "sphere_rigid"),
            ("wbm_acoustics", "example", "Rigid sphere via FE–WB (exact reference)", "fe_sphere"),
            ("wbm_acoustics", "example", "Sound-soft cylinder (exact reference)", "cyl_soft"),
            ("wbm_acoustics", "example", "Sound-soft sphere (exact reference)", "sphere_soft"),
        ] {
            assert_eq!((kind, key), ("wbm_acoustics", "example"));
            let model = wbm::examples::by_id(id).expect("library example");
            let an = model.analytic.as_ref().unwrap_or_else(|| panic!("{title}: the example has no exact solution"));
            // Hybrid finite-element examples. Monopole in the FE region: 0.02 dB (-0.012 dB at 275 Hz and -0.013 dB at
            // 500 Hz, -2e-6 relative at 50 Hz: the mesh error grows with frequency). Rigid sphere represented by voxel
            // faces of 30 mm (10 per radius): staircase and mesh error of -0.023 dB at 325 Hz up to
            // 0.25 dB at 600 Hz against the series solution (0.002 dB at 50 Hz), so 0.4 dB. The 2D piston: 0.15 dB.
            let tol = match id {
                "piston_baffle" => 0.15,
                "fe_monopole" => 0.02,
                "fe_sphere" => 0.4,
                _ => 0.01,
            };
            let r = run(&example_project(id, title, 3), 0);
            let specs = spl_spectra(&r);
            assert_eq!(specs.len(), model.probes.len(), "{title}: one SPL spectrum per probe");
            for (s, probe) in specs.iter().zip(&model.probes) {
                assert_eq!(s.freq.len(), 3, "{title}: three sweep lines");
                for (f, got) in s.freq.iter().zip(&s.data) {
                    let k = 2.0 * std::f64::consts::PI * f / model.fluid.c;
                    let pe = wbm::analytic::pressure(
                        an,
                        V3::from_arr(*probe),
                        k,
                        model.fluid.rho,
                        model.fluid.c,
                        model.incident.as_ref(),
                    )
                    .unwrap_or_else(|| panic!("{title}: no exact pressure at probe {probe:?}"));
                    let exact = 20.0 * (pe.norm() / 2.0_f64.sqrt() / P_REF).log10();
                    crate::common::measure(&format!("wbm_exact_{id}_{f:.0}Hz"), *got, exact);
                    let tol = if id == "piston_baffle" && *f < 100.0 { 0.45 } else { tol };
                    if (got - exact).abs() >= tol {
                        bad.push(format!("{title}: probe {probe:?}, {f:.0} Hz: SPL {got:.3} dB vs exact {exact:.3} dB"));
                    }
                }
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("; "));
    }

    #[test]
    fn wbm_example_models_equal_their_component_built_twins() {
        if skip_if_slow("component-built twins of the WBM examples") {
            return;
        }
        for (kind, key, title, id) in [
            ("wbm_acoustics", "example", "2D car-like cavity", "car2d"),
            ("wbm_acoustics", "example", "Bass-reflex loudspeaker", "bassreflex"),
            ("wbm_acoustics", "example", "C-shaped scatterer", "c_shape"),
            ("wbm_acoustics", "example", "Cat's eye scattering", "cats_eye"),
            ("wbm_acoustics", "example", "Diffraction through a slit in a baffle", "slit_baffle"),
            ("wbm_acoustics", "example", "Helmholtz resonator scatterer", "resonator2d"),
            ("wbm_acoustics", "example", "Monopole next to a rigid cube", "cube_source"),
            ("wbm_acoustics", "example", "Noise barrier with line source", "barrier"),
            ("wbm_acoustics", "example", "Non-convex 3D cavity", "cavity3d"),
            ("wbm_acoustics", "example", "Outdoor noise barrier on rigid ground", "outdoor_barrier"),
            ("wbm_acoustics", "example", "Rigid cube", "cube_rigid"),
            ("wbm_acoustics", "example", "Rigid square cylinder", "square_rigid"),
            ("wbm_acoustics", "example", "Sonic crystal (3×3 rod array)", "sonic_crystal"),
            ("wbm_acoustics", "example", "Sonic crystal: 5×5 rigid cylinders", "ml_crystal"),
            ("wbm_acoustics", "example", "Three rigid spheres (3D)", "ml_spheres"),
            ("wbm_acoustics", "example", "Two rigid cylinders (multiple scattering)", "two_cylinders"),
            ("wbm_acoustics", "example", "Two rooms coupled by a doorway", "two_rooms"),
            ("wbm_acoustics", "example", "Two square cylinders, one level each", "ml_squares"),
        ] {
            assert_eq!((kind, key), ("wbm_acoustics", "example"));
            let twin = omp::demos::demos()
                .into_iter()
                .find(|d| d.id == format!("wbm_{id}"))
                .unwrap_or_else(|| panic!("{title}: no component-built twin wbm_{id}"));
            let mut tp = (twin.build)();
            tp.study.n_freq = 3;
            let (ra, rb) = (run(&example_project(id, title, 3), 0), run(&tp, 0));
            let (sa, sb) = (spl_spectra(&ra), spl_spectra(&rb));
            assert!(!sa.is_empty(), "{title}: no SPL spectra");
            assert_eq!(sa.len(), sb.len(), "{title}: number of microphones");
            let mut worst = 0.0_f64;
            for (x, y) in sa.iter().zip(&sb) {
                assert_eq!(x.freq.len(), y.freq.len(), "{title}: sweep lines");
                for ((f, u), v) in x.freq.iter().zip(&x.data).zip(&y.data) {
                    assert!(u.is_finite() && v.is_finite(), "{title} {}: {u} / {v} dB", x.name);
                    worst = worst.max((u - v).abs());
                    assert!((u - v).abs() <= 5e-4, "{title} {} at {f:.0} Hz: example {u:.3} dB vs map-built {v:.3} dB", x.name);
                }
            }
            crate::common::measure(&format!("wbm_twin_worst_{id}"), worst, 0.0);
        }
    }

    #[test]
    fn wbm_large_example_models_radiate_finite_levels_at_their_probes() {
        if skip_if_slow("engine block and gearbox WBM examples") {
            return;
        }
        // No exact solution and no map-built twin: the example must resolve to its own model (one SPL
        // spectrum per probe of the library model) and radiate a finite, positive power.
        for (kind, key, title, id) in [
            ("wbm_acoustics", "example", "Engine block radiation", "engine_block"),
            ("wbm_acoustics", "example", "Ribbed gearbox housing", "gearbox"),
        ] {
            assert_eq!((kind, key), ("wbm_acoustics", "example"));
            let model = wbm::examples::by_id(id).expect("library example");
            let r = run(&example_project(id, title, 2), 0);
            let specs = spl_spectra(&r);
            let n_probes = model.probes.len().max(1);
            assert_eq!(specs.len(), n_probes, "{title}: one SPL spectrum per probe");
            for s in &specs {
                assert!(s.data.iter().all(|v| v.is_finite()), "{title} {}: non-finite SPL {:?}", s.name, s.data);
                crate::common::measure(&format!("wbm_large_{id}_spl"), s.data[0], f64::NAN);
            }
            let power = r.spectra.iter().find(|s| s.name == "radiated power").unwrap_or_else(|| {
                panic!("{title}: no radiated power in {:?}", r.spectra.iter().map(|s| s.name.clone()).collect::<Vec<_>>())
            });
            assert!(power.data.iter().all(|v| v.is_finite() && *v > 0.0), "{title}: radiated power {:?}", power.data);
        }
    }

    #[test]
    fn wbm_model_file_mode_reproduces_the_example_it_was_saved_from() {
        // "Rigid square cylinder": the JSON of the library model, loaded through the file mode, must give
        // the same SPL as the example mode.
        let model = wbm::examples::by_id("square_rigid").expect("library example");
        let path = std::env::temp_dir().join("omp_wbm_options_square_rigid.json");
        std::fs::write(&path, serde_json::to_string(&model).expect("serialise model")).expect("write model file");
        let r_ex = run(&example_project("square_rigid", "Rigid square cylinder", 3), 0);
        let mut p = example_project("square_rigid", "Rigid square cylinder", 3);
        for (kind, key, opt) in [("wbm_acoustics", "mode", "WBM model file (JSON)")] {
            set_attr(&mut p, kind, key, ch(opt));
        }
        set_attr(&mut p, "wbm_acoustics", "file", Value::Text(path.to_string_lossy().into_owned()));
        let r_file = run(&p, 0);
        let (sa, sb) = (spl_spectra(&r_ex), spl_spectra(&r_file));
        assert!(!sa.is_empty() && sa.len() == sb.len(), "SPL spectra: {} vs {}", sa.len(), sb.len());
        for (x, y) in sa.iter().zip(&sb) {
            for (u, v) in x.data.iter().zip(&y.data) {
                assert!(u.is_finite() && (u - v).abs() < 1e-6, "{}: example {u} dB vs model file {v} dB", x.name);
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    /// Free 0.2 m cube shaken at 200 Hz, radiated sound in a transient study over three lines 100 ... 300 Hz.
    fn shaken_cube(spacing: &str, window: &str, t_end: f64) -> CaseResult {
        let (a, rho) = (0.2_f64, 1000.0_f64);
        let mut bld = B::new("radiator", "");
        let id = bld.add("body", "Box", 200.0, 100.0, &[("density", n(rho))]);
        bld.set_geom(id, box_asset("Box", [0.0; 3], [a, a, a], [0.0; 3]));
        let shaker = bld.add(
            "force",
            "Shaker",
            50.0,
            100.0,
            &[("dir", v3(0.0, 0.0, 10.0)), ("fn", f(FnSpec::Sine { amp: 1.0, freq: 200.0, phase: 0.0, offset: 0.0 }))],
        );
        bld.con(shaker, "to", id, "frame");
        let ac = bld.add(
            "wbm_acoustics",
            "Acoustics",
            400.0,
            100.0,
            &[
                ("mode", ch("Radiation of the connected body (rigid or FE solid)")),
                ("mics", Value::Text("0 0 1".into())),
                ("h", n(0.04)),
                ("patches", i(2)),
                ("store_fields", Value::Bool(false)),
                ("f_min", n(100.0)),
                ("f_max", n(300.0)),
                ("n_freq", i(3)),
                ("t_from", n(0.1)),
                ("spacing", ch(spacing)),
                ("window", ch(window)),
            ],
        );
        bld.con(ac, "body", id, "frame");
        let mut p = bld.p;
        p.study.gravity = [0.0; 3];
        p.study.kind = StudyKind::Transient;
        p.study.t_end = t_end;
        p.study.dt = 1e-4;
        p.study.out_dt = 1e-4;
        run(&p, 0)
    }

    #[test]
    fn wbm_logarithmic_spacing_places_the_lines_on_a_geometric_progression() {
        // f_i = 100 (300 / 100)^(i / 2): 100, 173.205, 300 Hz against the linear 100, 200, 300 Hz.
        for (kind, key, opt) in [("wbm_acoustics", "spacing", "Logarithmic")] {
            assert_eq!((kind, key), ("wbm_acoustics", "spacing"));
            let r_log = shaken_cube(opt, "Rectangular", 0.5);
            let r_lin = shaken_cube("Linear", "Rectangular", 0.5);
            let (sl, sn) = (spl_spectra(&r_log), spl_spectra(&r_lin));
            assert_eq!(sl.len(), 1);
            let want = [100.0, 100.0 * 3.0_f64.sqrt(), 300.0];
            assert_eq!(sl[0].freq.len(), 3, "three lines");
            for (got, w) in sl[0].freq.iter().zip(want) {
                crate::common::measure("wbm_log_line", *got, w);
                assert!((got - w).abs() < 1e-6 * w, "logarithmic line {got} Hz vs {w} Hz");
            }
            let lin_mid = sn[0].freq[1];
            assert!((lin_mid - 200.0).abs() < 1e-6, "linear mid line {lin_mid} Hz");
            assert!(sl[0].data.iter().all(|v| v.is_finite()), "levels {:?}", sl[0].data);
        }
    }

    #[test]
    fn wbm_hann_window_suppresses_the_leakage_of_a_non_periodic_record() {
        // Record 0.1 ... 0.4025 s = 60.5 periods of the 200 Hz force: the rectangular window leaks the
        // tone into the 100 and 300 Hz lines (1 / offset), the Hann window does not (1 / offset^3), while the
        // amplitude-corrected line at 200 Hz stays within 1e-3 dB (observed 2e-6 dB); observed leakage suppression
        // 56 dB (100 Hz) and 61 dB (300 Hz), asserted as 30 dB.
        for (kind, key, opt) in [("wbm_acoustics", "window", "Hann")] {
            assert_eq!((kind, key), ("wbm_acoustics", "window"));
            let r_hann = shaken_cube("Linear", opt, 0.4025);
            let r_rect = shaken_cube("Linear", "Rectangular", 0.4025);
            let (sh, sr) = (spl_spectra(&r_hann), spl_spectra(&r_rect));
            let (h, w) = (&sh[0].data, &sr[0].data);
            assert_eq!(h.len(), 3);
            for (name, a, b) in [("100 Hz", h[0], w[0]), ("200 Hz", h[1], w[1]), ("300 Hz", h[2], w[2])] {
                crate::common::measure(&format!("wbm_window_{}", name.replace(' ', "_")), a, b);
            }
            assert!((h[1] - w[1]).abs() < 1e-3, "forcing line: Hann {} dB vs rectangular {} dB", h[1], w[1]);
            assert!(h[0] < w[0] - 30.0, "100 Hz leakage: Hann {} dB vs rectangular {} dB", h[0], w[0]);
            assert!(h[2] < w[2] - 30.0, "300 Hz leakage: Hann {} dB vs rectangular {} dB", h[2], w[2]);
        }
    }
}
