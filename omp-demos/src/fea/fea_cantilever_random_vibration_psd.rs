//! Random vibration PSD response of a square-section 3D solid cantilever beam under broadband
//! base acceleration excitation (Johnsen & Dey 1978, ASKA UM 218 benchmark).
use crate::prelude::*;
use omp_core::model::PsdInputUnit;

/// Square-section steel cantilever beam (`1.0 × 0.1 × 0.1 m`, `E = 210 GPa`, `ν = 0.3`,
/// `ρ = 8000 kg/m³`) clamped at `x = 0` and driven by a base acceleration PSD along the `Y` axis
/// over `20–2000 Hz` (`0.02 g²/Hz` at 20 Hz, `0.053 g²/Hz` from 52 to 900 Hz, `0.0022 g²/Hz` at
/// 2000 Hz; log-log piecewise power-law interpolation, total input RMS `7.786 g`).
///
/// Reference (Johnsen & Dey 1978, ASKA UM 218):
/// - Hysteretic damping `η = 0.05` corresponds to modal viscous damping ratio `ζ = η / 2 = 0.025`
///   (`Q = 20`).
/// - First three `Y`-bending resonances in the band: `f_1 ≈ 81.8 Hz` (Euler-Bernoulli 82.8 Hz),
///   `f_2 ≈ 488 Hz` (Euler-Bernoulli 519 Hz), `f_3 ≈ 1280 Hz` (Euler-Bernoulli 1452 Hz).
/// - First-mode tip relative displacement PSD peak at `f_1`: `S_u(f_1) ≈ 0.072 mm²/Hz`;
///   Miles' single-mode estimate of tip displacement RMS `u_y,RMS ≈ 0.68 mm` (`3σ ≈ 2.0 mm`).
pub fn build() -> Project {
    let (l, h) = (1.0_f64, 0.1_f64);
    let mut b = B::new(
        "Cantilever beam random vibration - base acceleration PSD response",
        "Broadband random vibration (PSD) analysis of a 3D square-section steel cantilever beam \
         (1.0 x 0.1 x 0.1 m, E = 210 GPa, nu = 0.3, rho = 8000 kg/m^3, 20 x 2 x 2 quadratic Hexa 20 \
         corotational mesh) clamped at x = 0 (Johnsen & Dey 1978, ASKA UM 218 benchmark). A base \
         acceleration PSD along Y spans 20-2000 Hz with breakpoints (20 Hz, 0.02 g^2/Hz), \
         (52 Hz, 0.053 g^2/Hz), (900 Hz, 0.053 g^2/Hz), and (2000 Hz, 0.0022 g^2/Hz) (exact input \
         base acceleration RMS = 7.786 g), with modal damping ratio zeta = 0.025 (equivalent to \
         hysteretic loss factor eta = 0.05, Q = 20). Twelve extracted modes capture all three \
         Y-bending resonances inside the excitation band (f_1 = 81.8 Hz, f_2 = 488 Hz, f_3 = 1280 Hz; \
         Euler-Bernoulli f_1 = 82.8 Hz, f_2 = 519 Hz). Analytic check at the first resonance: peak \
         tip relative displacement PSD S_u(f_1) = 0.072 mm^2/Hz and Miles 1st-mode tip displacement \
         RMS u_y,RMS = 0.68 mm (3-sigma peak ~2.0 mm).",
    );

    b.add_pbr_color(
        "steel_s355",
        "brushed_steel_cantilever",
        "Brushed Structural Steel (Cantilever Beam)",
        [164, 174, 186, 255],
        0.88,
        0.26,
    );

    // Primary 3D Hexa 20 cantilever solid (right-center of map).
    let beam = b.add(
        "fe_solid",
        "CantileverBeam",
        420.0,
        220.0,
        &[
            ("element", ch("Hexa 20 (corotational)")),
            ("E", n(210.0e9)),
            ("nu", n(0.3)),
            ("rho", n(8000.0)),
            ("gravity", no()),
        ],
    );
    if let Some(c) = b.p.comp_mut(beam) {
        c.size = Some([150.0, 78.0]);
        c.material = Some("brushed_steel_cantilever".into());
    }
    b.set_geom_mesh(
        beam,
        solid_box_asset(
            [0.0, -0.5 * h, -0.5 * h],
            [l, 0.5 * h, 0.5 * h],
            vec![
                plane_iface("root", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                near_iface("tip", [l, 0.0, 0.0]),
            ],
            0.05,
        ),
        ElemShape::Hex20,
        0.05,
        0.05,
        1.3,
    );

    // Left: clamped root support at x = 0.
    let clamp = b.add(
        "fixed_support",
        "RootClamp",
        140.0,
        220.0,
        &[("cx", yes()), ("cy", yes()), ("cz", yes())],
    );
    b.con(clamp, "to", beam, "root");

    b.note(
        90.0,
        70.0,
        "ASKA UM 218 base PSD along Y (20-2000 Hz, 7.786 g RMS, zeta = 0.025): excites Y-bending \
         modes at ~82 Hz, ~488 Hz, and ~1280 Hz (tip RMS ~0.68 mm).",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::RandomVibration;
    s.gravity = [0.0; 3];
    s.n_modes = 12;
    s.damped_modal = false;
    s.psd_axis = [0.0, 1.0, 0.0];
    s.psd_damping = 0.025;
    s.psd_unit = PsdInputUnit::G2PerHz;
    s.psd_points = vec![
        [20.0, 0.02],
        [52.0, 0.053],
        [900.0, 0.053],
        [2000.0, 0.0022],
    ];
    s.psd_f_min = 20.0;
    s.psd_f_max = 2000.0;
    s.psd_n_freqs = 200;
    s.solver_qr = false;
    b.p
}
