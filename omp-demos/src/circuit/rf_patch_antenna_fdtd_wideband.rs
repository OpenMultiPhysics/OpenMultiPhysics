//! 3D explicit Yee FDTD wideband electromagnetics: 2.45 GHz FR-4 microstrip patch antenna with
//! CFS-CPML + NTFF radiation patterns, and WR-90 rectangular waveguide with 9 mm dielectric slab.
use crate::prelude::*;

/// Explicit 3D Yee-grid FDTD wideband RF showcase (`rf_fdtd_3d`) wired to a coaxial port source
/// (`el_vsource` + `el_ground`) on `port`.
///
/// Analytic & textbook checks (Balanis 2016, Ch. 14; Pozar 2011, Ch. 3; Taflove & Hagness 2005):
/// - **Case 0 — FR-4 microstrip patch antenna (`W = 37.2 mm`, `L = 26.5 mm`,
///   `h = 1.6 mm`, `eps_r = 4.4`, `tan delta = 0.02`, probe feed offset `y_0 = 9.0 mm`,
///   `Z_0 = 50 Ohm`):** single-pulse 3D Yee FDTD + CPML yields fundamental $\text{TM}_{010}$
///   Hammerstad/Balanis resonance $f_{\text{res}} \approx 2.65\text{ GHz}$
///   ($\varepsilon_{\text{eff}} = 4.081$, $\Delta L = 0.739\text{ mm}$, $L_{\text{eff}} = 27.98\text{ mm}$;
///   note `L = 28.5 mm` would sit near `2.475 GHz`), matched return loss $|S_{11}|$,
///   and broadside E/H-plane NTFF directivity $D_{\max} \approx 5.9\text{ dBi}$.
/// - **Case 1 — WR-90 rectangular waveguide wideband S-parameters (`a = 22.86 mm`,
///   `b = 10.16 mm`, `L = 45 mm`, centered `9 mm` lossless `eps_r = 4.0` dielectric slab,
///   `8.2–12.4 GHz` single-pulse DFT sweep, 21 points):** fundamental $\text{TE}_{10}$ cutoff
///   $f_c = c_0 / (2 a) = 6.557\text{ GHz}$; at mid-band $10.30\text{ GHz}$ (grid point 11),
///   the exact Fabry–Pérot transfer matrix gives $|S_{21}| = -1.072\text{ dB}$ and
///   $|S_{11}| = -6.600\text{ dB}$ (at $10.0\text{ GHz}$: $|S_{21}| = -0.740\text{ dB}$,
///   $|S_{11}| = -8.049\text{ dB}$) with lossless passivity $|S_{11}|^2 + |S_{21}|^2 = 1.0$.
pub fn build() -> Project {
    let mut b = B::new(
        "RF 3D FDTD wideband - 2.45 GHz FR-4 microstrip patch antenna and WR-90 waveguide",
        "Explicit 3D Yee-grid FDTD wideband electromagnetic simulation with CFS-CPML absorbing \
boundaries and near-to-far-field (NTFF) radiation transforms, wired to a 50-Ohm RF port source \
and ground reference. Compares two single-pulse wideband cases: (0) a probe-fed FR-4 microstrip \
patch antenna (W = 37.2 mm, L = 26.5 mm, h = 1.6 mm, eps_r = 4.4, tan delta = 0.02, y_0 = 9.0 mm, \
cells_per_lambda = 12, n_steps = 600) extracting broadband |S11| and 3D E/H-plane NTFF directivity \
patterns from one Gaussian excitation; and (1) an X-band WR-90 rectangular waveguide (22.86 x 10.16 \
x 45 mm) loaded with a centered 9 mm lossless dielectric slab (eps_r = 4.0) across 8.2–12.4 GHz \
(21 points). Analytic checks (Balanis 2016; Pozar 2011; Taflove & Hagness 2005): Case 0 \
Hammerstad/Balanis resonance f_res ≈ 2.65 GHz for L = 26.5 mm (eps_eff = 4.081, dL = 0.739 mm, \
L_eff = 27.98 mm; L = 28.5 mm would sit near 2.475 GHz) and broadside directivity D ≈ 5.9–7 dBi; \
Case 1 TE10 cutoff f_c = 6.557 GHz, exact 10.30 GHz mid-band slab transfer-matrix |S21| = -1.072 dB, \
|S11| = -6.600 dB (and 10.0 GHz: |S21| = -0.740 dB, |S11| = -8.049 dB).",
    );

    let vsrc = b.add(
        "el_vsource",
        "PulseSource",
        150.0,
        200.0,
        &[("wave", ch("Sine")), ("amp", n(1.0)), ("freq", n(2.45e9)), ("ac_mag", n(1.0))],
    );
    let fdtd = b.add(
        "rf_fdtd_3d",
        "YeeFDTD3D",
        390.0,
        200.0,
        &[
            ("mode", Value::Param("mode".into())),
            ("width_a", n(0.02286)),
            ("height_b", n(0.01016)),
            ("length_l", n(0.045)),
            ("slab_eps_r", n(4.0)),
            ("slab_sigma", n(0.0)),
            ("slab_length", n(0.009)),
            ("patch_w", n(0.0372)),
            ("patch_l", n(0.0265)),
            ("sub_h", n(0.0016)),
            ("sub_eps_r", n(4.4)),
            ("sub_tan_d", n(0.02)),
            ("feed_offset_y", n(0.0090)),
            ("z0_ohm", n(50.0)),
            ("f_start", Value::Param("f_start".into())),
            ("f_stop", Value::Param("f_stop".into())),
            ("n_freq", i(21)),
            ("cells_per_lambda", n(12.0)),
            ("n_steps", i(600)),
        ],
    );
    if let Some(c) = b.p.comp_mut(fdtd) {
        c.size = Some([150.0, 82.0]);
    }
    let gnd = b.add("el_ground", "PortGnd", 390.0, 340.0, &[]);

    b.con(vsrc, "p", fdtd, "port");
    b.con(gnd, "p", fdtd, "port");

    b.note(
        60.0,
        35.0,
        "3D Yee FDTD + CPML: Case 0 FR-4 patch L = 26.5 mm (f_res ≈ 2.65 GHz, D ≈ 5.9–7 dBi); Case 1 WR-90 + 9 mm eps_r = 4 slab (10.30 GHz |S21| = -1.072 dB, 10.0 GHz -0.740 dB).",
    );

    b.p.cases.cases = vec![
        Case::new("2.45 GHz FR-4 microstrip patch antenna (NTFF)"),
        Case::new("WR-90 waveguide wideband S-params (9 mm eps_r = 4 slab)"),
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "mode".into(),
        description: "3D explicit FDTD simulation mode".into(),
        options: vec![
            "Waveguide Wideband S-Params".into(),
            "Microstrip Patch Antenna".into(),
            "Cavity FFT Resonance".into(),
            "1D Dispersive Slab (ADE)".into(),
            "Circuit-Coupled Port Co-Sim".into(),
        ],
        values: vec![
            "Microstrip Patch Antenna".into(),
            "Waveguide Wideband S-Params".into(),
        ],
    }];
    b.p.cases.params = vec![
        CaseParam {
            name: "f_start".into(),
            unit: "Hz".into(),
            description: "wideband DFT start frequency".into(),
            values: vec![1.9e9, 8.2e9],
        },
        CaseParam {
            name: "f_stop".into(),
            unit: "Hz".into(),
            description: "wideband DFT stop frequency".into(),
            values: vec![3.0e9, 12.4e9],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
