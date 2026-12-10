//! 2D RF waveguide and acoustic muffler frequency-domain wave inverse design (Wirtinger adjoint).
#![allow(unused_imports)]
use super::*;
use crate::model::{Case, ChoiceCaseParam, Project, StudyKind, Value};

/// 2D frequency-domain electromagnetic and acoustic wave topology optimization (`topopt_wave`)
/// using complex Helmholtz FEM with Uniaxial Perfectly Matched Layers (UPML) and exact complex
/// Wirtinger discrete adjoints on a `24 x 12` design region ($V_f = 0.50$, 20 MMA iterations).
///
/// For each frequency sample, solves $\mathbf{A}(\bar{\rho})\mathbf{u} = \mathbf{b}$ and the
/// unconjugated transpose adjoint $\mathbf{A}^T\boldsymbol{\lambda} = (\partial J / \partial \mathbf{u})^T$
/// reusing one cached complex sparse LU factorization:
/// $$\frac{dJ}{d\bar{\rho}_e} = \frac{\partial J}{\partial \bar{\rho}_e}
///   - 2\,\operatorname{Re}\!\left(\boldsymbol{\lambda}_e^T
///     \frac{\partial \mathbf{A}_e}{\partial \bar{\rho}_e}\mathbf{u}_e\right).$$
///
/// Analytic & benchmark checks (Brandwood 1983; Gedney 1996; Pozar 2011; Jin 2014; Jensen &
/// Sigmund 2011; Dühring, Jensen & Sigmund 2008):
/// - **Case 0 (`RF WR-90 Bandpass Filter`):** X-band WR-90 waveguide ($a = 22.86\text{ mm}$,
///   fundamental $\text{TE}_{10}$ cutoff $f_{c,10} = c_0 / (2a) = 6.557\text{ GHz}$). Synthesizes a
///   dielectric resonator profile that maximizes passband transmission $|S_{21}|^2$ while
///   suppressing stopband transmission and conserving lossless power $|S_{11}|^2 + |S_{21}|^2 \le 1.000$.
/// - **Case 1 (`RF WR-90 Mode Converter (TE10->TE20)`):** Operating above the $\text{TE}_{20}$ cutoff
///   $f_{c,20} = c_0 / a = 13.11\text{ GHz}$, a symmetric empty guide has identically zero
///   $\text{TE}_{10} \to \text{TE}_{20}$ coupling ($|S_{21}^{(2 \leftarrow 1)}|^2 = 0$). Inverse
///   design breaks transverse symmetry with a dielectric scatterer to convert incident $\text{TE}_{10}$
///   power into the antisymmetric $\text{TE}_{20}$ output mode while obeying passivity.
/// - **Case 2 (`Acoustic Reactive Muffler 2D`):** Rigid-wall 2D acoustic duct with UPML ports
///   modeled via RAMP inverse-density and inverse-bulk-modulus interpolation (Dühring–Jensen–Sigmund
///   2008). Synthesizes internal baffles/resonators that raise Transmission Loss
///   $\mathrm{TL}(f) = -10\log_{10}|T(f)|^2$ [dB] strongly above the straight empty duct
///   ($\mathrm{TL} = 0\text{ dB}$).
pub fn build() -> Project {
    let mut b = B::new(
        "RF waveguide and acoustic muffler wave inverse design 2D (Wirtinger adjoint)",
        "2D frequency-domain electromagnetic and acoustic wave inverse design on a 24x12 design \
region (V_f = 0.50, 20 MMA iterations) using complex Helmholtz FEM, Uniaxial PML (UPML) absorbing \
ports, and exact Wirtinger discrete adjoints on cached complex sparse LU factorizations. Cases \
compare: (1) RF WR-90 Bandpass Filter (a = 22.86 mm, TE10 cutoff f_c10 = 6.557 GHz, maximizing \
passband |S21|^2 and stopband rejection), (2) RF WR-90 Mode Converter (TE10 -> TE20 above \
f_c20 = 13.11 GHz, breaking transverse symmetry to convert fundamental mode power from 0% toward \
high TE20 conversion), and (3) Acoustic Reactive Muffler 2D (maximizing Transmission Loss \
TL = -10 log10 |T|^2 [dB] above the 0 dB straight-duct baseline). Analytic checks (Pozar 2011; \
Jin 2014; Jensen & Sigmund 2011; Duhring, Jensen & Sigmund 2008): lossless RF passivity \
|S11|^2 + |S21|^2 <= 1.000, zero TE10->TE20 coupling in symmetric air guide, and positive acoustic \
muffler TL gain.",
    );

    b.add(
        "topopt_wave",
        "Wave_Inverse_Design",
        280.0,
        180.0,
        &[
            ("problem", Value::Param("problem".into())),
            ("nx", i(24)),
            ("ny", i(12)),
            ("vol_frac", n(0.50)),
            ("max_iter", i(20)),
        ],
    );

    b.note(
        280.0,
        60.0,
        "2D Complex Wave Inverse Design (24x12, UPML + Wirtinger adjoint, 20 MMA iters): WR-90 Bandpass, TE10->TE20 Converter, Acoustic Muffler.",
    );

    b.p.cases.cases = vec![
        Case {
            name: "RF WR-90 Bandpass Filter (X-band TE10)".into(),
            active: true,
        },
        Case {
            name: "RF WR-90 Mode Converter (TE10 -> TE20)".into(),
            active: true,
        },
        Case {
            name: "Acoustic Reactive Muffler 2D (max Transmission Loss)".into(),
            active: true,
        },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "problem".into(),
        description: "2D RF waveguide or acoustic wave inverse design benchmark".into(),
        options: vec![
            "RF WR-90 Bandpass Filter".into(),
            "RF WR-90 Mode Converter (TE10->TE20)".into(),
            "Acoustic Reactive Muffler 2D".into(),
            "Acoustic Sound Barrier 2D".into(),
        ],
        values: vec![
            "RF WR-90 Bandpass Filter".into(),
            "RF WR-90 Mode Converter (TE10->TE20)".into(),
            "Acoustic Reactive Muffler 2D".into(),
        ],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
