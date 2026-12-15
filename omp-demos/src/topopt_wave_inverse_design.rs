//! 2D RF waveguide and acoustic muffler frequency-domain wave inverse design (Wirtinger adjoint).
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, Project, StudyKind, Value};

fn set_size(b: &mut B, id: u32, w: f32, h: f32) {
    if let Some(c) = b.p.comp_mut(id) {
        c.size = Some([w, h]);
    }
}

/// 2D frequency-domain electromagnetic and acoustic wave topology optimization (`topopt_wave`)
/// using complex Helmholtz FEM with Uniaxial Perfectly Matched Layers (UPML), exact complex
/// Wirtinger discrete adjoints, and Heaviside continuation ($\beta_{\max} = 24$) on a crisp
/// `48 x 18` physical mesh ($\ge 10$ points per wavelength inside X-band dielectric, $V_f = 0.50$,
/// `40` MMA iterations), emitting real propagating wavefront overlays ($\operatorname{Re}(E_z)$ /
/// $\operatorname{Re}(p)$) and watertight 3D extruded dielectric/baffle inserts.
///
/// Model-map setup (two parallel physical wave branches feeding `Wave_Inverse_Design`):
/// - **RF branch (top):** `WR90_Waveguide` (`rf_waveguide_2d`, $a = 22.86\text{ mm}$,
///   $L = 60\text{ mm}$, $\text{TE}_{10}$ $E_z$, $\varepsilon_r = 4.0$, $9.8$–$10.2\text{ GHz}$)
///   wires `"domain"` to `Wave_Inverse_Design."waveguide"`.
/// - **Acoustic branch (bottom):** `Acoustic_Duct` (`ac_domain`, 2D bounded cavity
///   $1.0 \times 0.30\text{ m}$, $c = 343\text{ m/s}$, $\rho = 1.225\text{ kg/m}^3$) with
///   `Inlet_Source` (`ac_source` at $(0.05, 0.15)\text{ m}$) and `Outlet_Mic` (`ac_mic` at
///   $(0.95, 0.15)\text{ m}$) wired to `Acoustic_Duct."boundaries"`, which in turn wires to
///   `Wave_Inverse_Design."acoustic"`.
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
/// - **Dispersion resolution ($\ge 10$ PPW):** On WR-90 ($a = 22.86\text{ mm}$, $L = 60\text{ mm}$)
///   at $10\text{ GHz}$ ($\lambda_0 = 30.0\text{ mm}$, $\lambda_d \approx 15.0\text{ mm}$ for
///   $\varepsilon_r = 4$), `48 x 18` gives $h_x = 1.25\text{ mm}$ and $h_y = 1.27\text{ mm}$
///   ($\approx 11.8$–$12.0$ elements per dielectric wavelength), preventing numerical dispersion.
/// - **Case 0 (`RF WR-90 Bandpass Filter`):** X-band WR-90 waveguide ($a = 22.86\text{ mm}$,
///   fundamental $\text{TE}_{10}$ cutoff $f_{c,10} = c_0 / (2a) = 6.557\text{ GHz}$). Synthesizes
///   crisp binary dielectric resonator islands maximizing passband transmission $|S_{21}|^2$ near
///   $10\text{ GHz}$ while suppressing stopband leakage and conserving lossless power
///   $|S_{11}|^2 + |S_{21}|^2 \le 1.000$.
/// - **Case 1 (`RF WR-90 Mode Converter (TE10->TE20)`):** Operating above the $\text{TE}_{20}$ cutoff
///   $f_{c,20} = c_0 / a = 13.11\text{ GHz}$ ($15\text{ GHz}$), a symmetric empty guide has identically
///   zero $\text{TE}_{10} \to \text{TE}_{20}$ coupling ($|S_{21}^{(2 \leftarrow 1)}|^2 = 0$). Inverse
///   design breaks transverse symmetry with binary dielectric scatterers to convert incident
///   $\text{TE}_{10}$ power into the antisymmetric $\text{TE}_{20}$ output mode while obeying passivity.
/// - **Case 2 (`Acoustic Reactive Muffler 2D`):** Rigid-wall 2D acoustic duct with UPML ports
///   modeled via RAMP inverse-density and inverse-bulk-modulus interpolation (Dühring–Jensen–Sigmund
///   2008). Synthesizes internal baffles and Helmholtz-like cavities that raise Transmission Loss
///   $\mathrm{TL}(f) = -10\log_{10}|T(f)|^2$ [dB] strongly above the straight empty duct
///   ($\mathrm{TL} = 0\text{ dB}$).
pub fn build() -> Project {
    let mut b = B::new(
        "RF waveguide and acoustic muffler wave inverse design 2D (Wirtinger adjoint)",
        "2D frequency-domain electromagnetic and acoustic wave inverse design on a dispersion-free \
48x18 physical mesh (>= 10 points per wavelength in X-band dielectric, V_f = 0.50, 40 MMA \
iterations) using complex Helmholtz FEM, Uniaxial PML (UPML) absorbing ports, exact Wirtinger \
discrete adjoints on cached complex sparse LU factorizations, and Heaviside continuation \
(beta_max = 24), emitting propagating wavefront overlays Re(E_z) / Re(p) and 3D extruded inserts. \
Model-map setup: two parallel wave physics branches wire into Wave_Inverse_Design — top branch \
WR90_Waveguide (rf_waveguide_2d, a = 22.86 mm, L = 60 mm, eps_r = 4.0, TE10 Ez) on 'waveguide', \
and bottom branch Acoustic_Duct (2D bounded cavity 1.0 x 0.30 m, c = 343 m/s, rho = 1.225 kg/m^3) \
with Inlet_Source and Outlet_Mic on 'acoustic'. \
Cases compare: (1) RF WR-90 Bandpass Filter (9.8-10.2 GHz passband, a = 22.86 mm, TE10 cutoff \
f_c10 = 6.557 GHz, binary dielectric resonator islands maximizing passband |S21|^2 and stopband \
rejection), (2) RF WR-90 Mode Converter (TE10 -> TE20 above f_c20 = 13.11 GHz, breaking transverse \
symmetry to convert fundamental mode power from 0% toward high TE20 conversion), and (3) Acoustic \
Reactive Muffler 2D (500-1500 Hz, maximizing Transmission Loss TL = -10 log10 |T|^2 [dB] above the \
0 dB straight-duct baseline). Analytic checks (Pozar 2011; Jin 2014; Jensen & Sigmund 2011; \
Duhring, Jensen & Sigmund 2008): lossless RF passivity |S11|^2 + |S21|^2 <= 1.000, zero \
TE10->TE20 coupling in a symmetric air guide, and acoustic muffler TL gain > 2 dB.",
    );

    // 1. Top branch: RF WR-90 waveguide
    let wg = b.add(
        "rf_waveguide_2d",
        "WR90_Waveguide",
        340.0,
        160.0,
        &[
            ("width_a", n(0.02286)),
            ("length_l", n(0.06)),
            ("polarization", ch("TE (Ez)")),
            ("mode", i(1)),
            ("slab_eps_r", n(4.0)),
            ("slab_mu_r", n(1.0)),
            ("slab_sigma", n(0.0)),
            ("slab_length", n(0.0)),
            ("f_start", n(9.8e9)),
            ("f_stop", n(10.2e9)),
            ("n_freq", i(11)),
            ("nx_phys", i(48)),
            ("ny", i(18)),
            ("pml_cells", i(10)),
        ],
    );
    set_size(&mut b, wg, 130.0, 74.0);

    // 2. Bottom branch: 2D bounded acoustic duct + source + microphone
    let ac_dom = b.add(
        "ac_domain",
        "Acoustic_Duct",
        340.0,
        350.0,
        &[
            ("adim", ch("2D")),
            ("region", ch("Bounded (cavity)")),
            ("c", n(343.0)),
            ("rho", n(1.225)),
        ],
    );
    b.set_geom(ac_dom, rect_asset("Acoustic_Duct", [0.50, 0.15], [1.0, 0.30], 0.0));
    set_size(&mut b, ac_dom, 130.0, 74.0);

    let ac_src = b.add(
        "ac_source",
        "Inlet_Source",
        120.0,
        290.0,
        &[
            ("pos", v3(0.05, 0.15, 0.0)),
            ("skind", ch("Amplitude (Pa at 1 m)")),
            ("strength", n(1.0)),
        ],
    );
    set_size(&mut b, ac_src, 96.0, 54.0);

    let ac_mic = b.add(
        "ac_mic",
        "Outlet_Mic",
        120.0,
        410.0,
        &[
            ("layout", ch("Single point")),
            ("pos", v3(0.95, 0.15, 0.0)),
        ],
    );
    set_size(&mut b, ac_mic, 96.0, 54.0);

    // 3. Analysis block on the right
    let topopt = b.add(
        "topopt_wave",
        "Wave_Inverse_Design",
        580.0,
        255.0,
        &[
            ("problem", Value::Param("problem".into())),
            ("nx", i(48)),
            ("ny", i(18)),
            ("vol_frac", n(0.50)),
            ("max_iter", i(40)),
        ],
    );
    set_size(&mut b, topopt, 130.0, 74.0);

    // Wire RF branch and Acoustic branch into Wave_Inverse_Design
    b.con(wg, "domain", topopt, "waveguide");
    b.con(ac_src, "domain", ac_dom, "boundaries");
    b.con(ac_mic, "domain", ac_dom, "boundaries");
    b.con(ac_dom, "boundaries", topopt, "acoustic");

    b.note(
        60.0,
        30.0,
        "2D Wave Inverse Design (48x18 >= 10 PPW, UPML + Wirtinger adjoint): WR90_Waveguide & Acoustic_Duct (Source/Mic) -> Wave_Inverse_Design.",
    );

    b.p.cases.cases = vec![
        Case {
            name: "RF WR-90 Bandpass Filter (9.8-10.2 GHz)".into(),
            active: true,
        },
        Case {
            name: "RF WR-90 Mode Converter (TE10->TE20)".into(),
            active: true,
        },
        Case {
            name: "Acoustic Reactive Muffler 2D (500-1500 Hz)".into(),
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
