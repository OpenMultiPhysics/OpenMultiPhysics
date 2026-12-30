//! Open-region 3D thin-wire Method of Moments (MoM) dipole & phased array with L-section
//! matching, and 3D Physical Optics (PO) monostatic RCS of a PEC flat plate.
use crate::prelude::*;

/// Open-region 3D thin-wire Method of Moments (MoM) antenna radiation, automatic L-section
/// conjugate impedance matching, and 3D Physical Optics (PO) scattering showcase (`rf_antenna`)
/// wired to a 1 GHz RF source (`el_vsource` + `el_ground`) on `port`.
///
/// Analytic & textbook checks (Balanis 2016, Ch. 4 & 6; Pozar 2011, §5.1; Gordon 1975):
/// - **Case 0 — 1 GHz resonant half-wave dipole (`L = 0.1425 m = 0.475 lambda`,
///   `a = 0.5 mm`, `21` wire segments, `Z_0 = 50 Ohm`, `auto_match = true`):** textbook thin-wire
///   input impedance $\text{Re}(Z_{\text{in}}) \approx 72\text{ }\Omega$ (near-zero reactance),
///   peak directivity $D_{\max} \approx 2.15\text{ dBi}$, E-plane HPBW $\approx 78^\circ$, and
///   synthesized L-section match driving matched $|S_{11}| < -30\text{ dB}$.
/// - **Case 1 — 4-element uniform linear phased array (`d = 0.5 lambda`, progressive phase
///   steered to `30 deg` from broadside):** full mutual-coupling MoM solution increasing peak
///   directivity by $\sim 6\text{ dB}$ over a single dipole ($\approx 7.5\text{–}8.5\text{ dBi}$)
///   with main beam scanned toward $\theta = 30^\circ$.
/// - **Case 2 — 3D Physical Optics monostatic RCS of a `0.30 m x 0.30 m` PEC flat plate at
///   `1.0 GHz` (`lambda = 0.29979 m`, normal incidence):** Gordon facet integration reproduces the
///   exact PO broadside plate formula
///   $\sigma = \frac{4\pi A^2}{\lambda^2} = \frac{4\pi (0.09)^2}{(0.29979)^2} = 1.1325\text{ m}^2$
///   ($+0.54\text{ dBsm}$).
pub fn build() -> Project {
    let mut b = B::new(
        "RF 3D antenna and RCS - thin-wire MoM dipole, phased array and Physical Optics plate",
        "Open-region 3D antenna radiation and electromagnetic scattering suite at 1.0 GHz \
(lambda = 0.2998 m) combining thin-wire Pocklington EFIE Method of Moments (rooftop basis \
functions), automatic lossless L-section impedance matching, and 3D Gordon Physical Optics (PO) \
facet RCS integration, wired to a 50-Ohm RF source and ground on 'port'. Compares three cases: \
(0) a resonant half-wave wire dipole (L = 0.1425 m = 0.475 lambda, wire radius a = 0.5 mm, \
21 segments) with automatic L-section matching to 50 Ohm; (1) a 4-element half-wavelength-spaced \
linear phased array steered to 30 deg with full inter-element mutual coupling; and (2) 3D \
Physical Optics bistatic and monostatic RCS of a 0.30 m x 0.30 m PEC flat plate at normal \
incidence. Analytic checks (Balanis 2016; Pozar 2011; Gordon 1975): Case 0 half-wave dipole \
Re(Z_in) ≈ 72 Ohm, D_max ≈ 2.15 dBi, HPBW ≈ 78 deg, matched |S11| < -30 dB; Case 1 4-element \
steered array D_max ≈ 8 dBi; Case 2 exact PO plate monostatic RCS 4*pi*A^2/lambda^2 = 1.1325 m^2 \
(+0.54 dBsm).",
    );

    let vsrc = b.add(
        "el_vsource",
        "RFExciter",
        150.0,
        200.0,
        &[("wave", ch("Sine")), ("amp", n(1.0)), ("freq", n(1.0e9)), ("ac_mag", n(1.0))],
    );
    let ant = b.add(
        "rf_antenna",
        "AntennaRCS",
        390.0,
        200.0,
        &[
            ("method", Value::Param("method".into())),
            ("target", Value::Param("target".into())),
            ("freq_hz", n(1.0e9)),
            ("length_m", n(0.1425)),
            ("wire_radius_m", n(0.0005)),
            ("n_elements", Value::Param("n_elements".into())),
            ("spacing_lambda", n(0.5)),
            ("steer_deg", Value::Param("steer_deg".into())),
            ("plate_w", n(0.30)),
            ("plate_h", n(0.30)),
            ("radius_m", n(0.05)),
            ("z0_ohm", n(50.0)),
            ("n_segments", i(21)),
            ("auto_match", yes()),
        ],
    );
    if let Some(c) = b.p.comp_mut(ant) {
        c.size = Some([150.0, 82.0]);
    }
    let gnd = b.add("el_ground", "FeedGnd", 390.0, 340.0, &[]);

    b.con(vsrc, "p", ant, "port");
    b.con(gnd, "p", ant, "port");

    b.note(
        60.0,
        35.0,
        "1 GHz 3D MoM & PO: Case 0 lambda/2 dipole (Re(Z_in) ≈ 72 Ohm, D ≈ 2.15 dBi, L-matched); Case 1 4-elem array @ 30 deg; Case 2 PEC plate RCS = 1.1325 m^2 (+0.54 dBsm).",
    );

    b.p.cases.cases = vec![
        Case::new("1 GHz half-wave dipole with L-section match (L = 0.475 lambda)"),
        Case::new("4-element linear phased array steered to 30 deg"),
        Case::new("3D Physical Optics RCS of 0.30 m x 0.30 m PEC plate"),
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "method".into(),
            description: "antenna or scattering solver method".into(),
            options: vec![
                "3D Wire MoM (Dipole / Array)".into(),
                "3D Physical Optics RCS".into(),
                "2D Open-Region BEM (CFIE)".into(),
                "Exact Mie Sphere Reference".into(),
            ],
            values: vec![
                "3D Wire MoM (Dipole / Array)".into(),
                "3D Wire MoM (Dipole / Array)".into(),
                "3D Physical Optics RCS".into(),
            ],
        },
        ChoiceCaseParam {
            name: "target".into(),
            description: "antenna topology or metallic scattering target".into(),
            options: vec![
                "Half-Wave Dipole".into(),
                "Quarter-Wave Monopole".into(),
                "Linear Phased Array".into(),
                "PEC Flat Plate".into(),
                "PEC Sphere".into(),
                "PEC Cylinder".into(),
            ],
            values: vec![
                "Half-Wave Dipole".into(),
                "Linear Phased Array".into(),
                "PEC Flat Plate".into(),
            ],
        },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "n_elements".into(),
            unit: "-".into(),
            description: "number of linear array elements".into(),
            values: vec![1.0, 4.0, 1.0],
        },
        CaseParam {
            name: "steer_deg".into(),
            unit: "deg".into(),
            description: "phased-array main-beam scan angle from broadside".into(),
            values: vec![0.0, 30.0, 0.0],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
