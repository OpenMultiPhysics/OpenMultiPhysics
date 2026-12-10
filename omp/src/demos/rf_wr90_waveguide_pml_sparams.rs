//! WR-90 rectangular waveguide TE10 multi-frequency S-parameter sweep with UPML and dielectric slab.
#![allow(unused_imports)]
use super::*;
use crate::model::{Case, CaseParam, Project, StudyKind, Value};

/// X-band WR-90 rectangular waveguide (`a = 22.86 mm`, physical length `L = 60 mm`) solved across
/// `8.0–12.0 GHz` in the fundamental `TE_10` mode (`E_z` polarization, PEC sidewalls at `y = 0, a`)
/// using 2D frequency-domain Helmholtz FEM with Uniaxial Perfectly Matched Layers (UPML) and
/// discrete Total-Field / Scattered-Field (TF/SF) wave ports (`rf_waveguide_2d`).
///
/// Analytic checks (Pozar 2011; Jin 2014):
/// - Fundamental `TE_10` cutoff frequency: `f_c = c_0 / (2 a) = 6.557 GHz`.
/// - At mid-band `f = 10.0 GHz`: `k_0 = 209.58 rad/m`, `k_c = pi / a = 137.43 rad/m`, air guide
///   wavenumber `beta_0 = sqrt(k_0^2 - k_c^2) = 158.24 rad/m` (`lambda_g = 39.71 mm`).
/// - Case 0 (centered full-height lossless dielectric slab, `eps_r = 4.0`, thickness `d = 10 mm`):
///   slab wavenumber `beta_s = sqrt(4 k_0^2 - k_c^2) = 396.00 rad/m`, impedance ratio
///   `r = beta_s / beta_0 = 2.5026`, electrical thickness `beta_s d = 3.960 rad`.
///   Exact Fabry-Perot transfer matrix yields `|S21| = 0.7932` (`-2.01 dB`),
///   `|S11| = 0.6089` (`-4.31 dB`), and lossless passivity `|S11|^2 + |S21|^2 = 1.000`.
/// - Case 1 (empty air-filled WR-90 guide): matched transmission `|S21| = 0.00 dB`,
///   UPML reflection `|S11| < -40 dB`, and passivity `|S11|^2 + |S21|^2 = 1.000`.
pub fn build() -> Project {
    let mut b = B::new(
        "WR-90 waveguide TE10 S-parameters - 8 to 12 GHz UPML sweep with dielectric slab",
        "2D frequency-domain electromagnetic simulation of a standard X-band WR-90 rectangular waveguide \
(broad wall a = 22.86 mm, physical length L = 60 mm, TE10 Ez mode) terminated by 10-cell Uniaxial \
Perfectly Matched Layers (UPML) and excited by discrete TF/SF wave ports across 8–12 GHz (17 points, \
0.25 GHz step, 48x12 physical mesh). Compares two cases: (1) a centered 10 mm lossless dielectric slab \
(eps_r = 4.0, mu_r = 1.0) exhibiting Fabry-Perot interference ripples in |S11| and |S21|, and (2) an empty \
air-filled WR-90 reference guide verifying UPML absorption. Analytic checks (Pozar 2011; Jin 2014): \
TE10 cutoff f_c = c_0 / (2 a) = 6.557 GHz; at 10.0 GHz, beta_0 = 158.24 rad/m and beta_s = 396.00 rad/m \
give exact Fabry-Perot |S21| = 0.7932 (-2.01 dB), |S11| = 0.6089 (-4.31 dB) for the slab case, \
|S21| = 0 dB / |S11| < -40 dB for the empty guide, and lossless power conservation |S11|^2 + |S21|^2 = 1.000 \
across the entire X-band sweep. Inspect the S-parameter curves and mid-band 2D complex E_z field map.",
    );

    b.add(
        "rf_waveguide_2d",
        "WR90_Waveguide",
        280.0,
        180.0,
        &[
            ("width_a", n(0.02286)),
            ("length_l", n(0.060)),
            ("polarization", ch("TE (Ez)")),
            ("mode", i(1)),
            ("slab_eps_r", Value::Param("slab_eps_r".into())),
            ("slab_mu_r", n(1.0)),
            ("slab_sigma", n(0.0)),
            ("slab_length", Value::Param("slab_length".into())),
            ("f_start", n(8.0e9)),
            ("f_stop", n(12.0e9)),
            ("n_freq", i(17)),
            ("nx_phys", i(48)),
            ("ny", i(12)),
            ("pml_cells", i(10)),
        ],
    );

    b.note(
        280.0,
        60.0,
        "WR-90 TE10 (f_c = 6.557 GHz, 8–12 GHz): 10 mm eps_r = 4 slab vs empty guide; 10 GHz exact |S21| = -2.01 dB, |S11| = -4.31 dB.",
    );

    b.p.cases.cases = vec![
        Case {
            name: "Dielectric slab (eps_r = 4.0, d = 10 mm)".into(),
            active: true,
        },
        Case {
            name: "Empty WR-90 guide (air)".into(),
            active: true,
        },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "slab_eps_r".into(),
            unit: "-".into(),
            description: "relative permittivity of centered slab".into(),
            values: vec![4.0, 1.0],
        },
        CaseParam {
            name: "slab_length".into(),
            unit: "m".into(),
            description: "axial thickness of centered slab (0 = empty guide)".into(),
            values: vec![0.010, 0.0],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
