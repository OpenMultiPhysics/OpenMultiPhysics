//! WR-90 rectangular waveguide TE10 multi-frequency S-parameter sweep with UPML and dielectric slab.
#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::{GeomDim, GeomOp, GeometryAsset};
use omp_core::materials::{MaterialAppearance, PropLaw, find_builtin_material};
use omp_core::model::{Case, CaseParam, Project, StudyKind, Value};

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

    // Semi-transparent cutaway aluminum waveguide shell & translucent lossless dielectric slab (eps_r = 4.0)
    if let Some(mut al) = find_builtin_material("al_6061_t6") {
        al.id = "wr90_al_cutaway".into();
        al.name = "WR-90 Aluminum Waveguide Wall (Cutaway)".into();
        al.color = [188, 198, 210, 96];
        al.appearance = Some(MaterialAppearance {
            color: [188, 198, 210, 96],
            metallic: 0.85,
            roughness: 0.22,
            opacity: 0.35,
            transmission: 0.45,
            ..Default::default()
        });
        b.p.materials.push(al);
    }
    if let Some(mut diel) = find_builtin_material("borosilicate_glass")
        .or_else(|| find_builtin_material("alumina_ceramic"))
        .or_else(|| find_builtin_material("al_6061_t6"))
    {
        diel.id = "rf_dielectric_slab".into();
        diel.name = "Lossless RF Dielectric Slab (eps_r = 4.0)".into();
        diel.eps_r = PropLaw::Const(4.0);
        diel.mu_r = PropLaw::Const(1.0);
        diel.sigma_el = PropLaw::Const(0.0);
        diel.color = [88, 168, 232, 140];
        diel.appearance = Some(MaterialAppearance {
            color: [88, 168, 232, 140],
            metallic: 0.05,
            roughness: 0.15,
            opacity: 0.48,
            transmission: 0.52,
            ..Default::default()
        });
        b.p.materials.push(diel);
    }

    // WR-90 rectangular waveguide cavity (L = 60 mm, broad wall a = 22.86 mm, height b = 10.16 mm)
    let cavity = b.add(
        "fe_solid",
        "WaveguideCavity",
        130.0,
        145.0,
        &[
            ("physics", ch("Linear elastic (3D solid)")),
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(68.9e9)),
            ("nu", n(0.33)),
            ("rho", n(2700.0)),
            ("gravity", no()),
        ],
    );
    let cavity_geom = GeometryAsset {
        name: "WR90CavityWall".into(),
        dim: GeomDim::D3,
        features: vec![
            geom_union(GeomOp::Box {
                center: pv3([0.030, 0.01143, 0.00508]),
                size: pv3([0.060, 0.02586, 0.01316]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_sub(GeomOp::Box {
                center: pv3([0.030, 0.01143, 0.00508]),
                size: pv3([0.064, 0.02286, 0.01016]),
                rot_deg: pv3([0.0; 3]),
            }),
        ],
        interfaces: vec![all_iface("guide")],
        ..Default::default()
    };
    b.set_geom_mesh(cavity, cavity_geom, ElemShape::Tet4, 0.006, 0.003, 1.3);
    if let Some(c) = b.p.comp_mut(cavity) {
        c.material = Some("wr90_al_cutaway".into());
    }

    // Centered 10 mm lossless dielectric slab inside WR-90 guide (x = 25..35 mm)
    let slab = b.add(
        "fe_solid",
        "DielectricSlab",
        130.0,
        265.0,
        &[
            ("physics", ch("Linear elastic (3D solid)")),
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(70.0e9)),
            ("nu", n(0.22)),
            ("rho", n(2200.0)),
            ("gravity", no()),
        ],
    );
    let slab_geom = GeometryAsset {
        name: "DielectricSlabCAD".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Box {
            center: pv3([0.030, 0.01143, 0.00508]),
            size: pv3([0.010, 0.02286, 0.01016]),
            rot_deg: pv3([0.0; 3]),
        })],
        interfaces: vec![all_iface("slab")],
        ..Default::default()
    };
    b.set_geom_mesh(slab, slab_geom, ElemShape::Tet4, 0.004, 0.002, 1.3);
    if let Some(c) = b.p.comp_mut(slab) {
        c.material = Some("rf_dielectric_slab".into());
    }

    // Port 1 RF wave-port excitation source + reference ground
    let port1 = b.add(
        "el_vsource",
        "Port1Source",
        380.0,
        340.0,
        &[("wave", ch("Sine")), ("ac_mag", n(1.0))],
    );
    let gnd = b.add("el_ground", "Port1Gnd", 500.0, 340.0, &[]);

    let wg = b.add(
        "rf_waveguide_2d",
        "WR90_Waveguide",
        380.0,
        200.0,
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
    if let Some(c) = b.p.comp_mut(wg) {
        c.size = Some([140.0, 78.0]);
    }

    b.con(cavity, "guide", wg, "part");
    b.con(slab, "slab", wg, "part");
    b.con(port1, "p", wg, "port");
    b.con(port1, "n", gnd, "p");

    b.note(
        60.0,
        35.0,
        "WR-90 TE10 (8–12 GHz): WaveguideCavity + DielectricSlab + Port1Source -> WR90_Waveguide (10 GHz exact |S21| = -2.01 dB, |S11| = -4.31 dB).",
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
