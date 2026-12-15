//! Self-expanding superelastic Nitinol vascular stent radial deployment and Clausius-Clapeyron hysteresis.
#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::{BoolOpOrMod, ExtrudeTarget, GeomDim, GeomFeature, GeomOp, GeometryAsset, RegionTag};
use omp_core::materials::{MaterialAppearance, MaterialDef, find_builtin_material};
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use std::f64::consts::TAU;

fn custom_mat(base: &str, id: &str, name: &str, app: MaterialAppearance) -> MaterialDef {
    let mut m = find_builtin_material(base).unwrap_or_else(|| find_builtin_material("nitinol_superelastic").unwrap());
    m.id = id.into();
    m.name = name.into();
    m.color = app.color;
    m.appearance = Some(app);
    m
}

fn build_stent_lattice_asset() -> GeometryAsset {
    let mut asset = GeometryAsset {
        name: "NitinolStentLattice".into(),
        dim: GeomDim::D3,
        regions: vec![RegionTag {
            name: "nitinol_stent_polished".into(),
            color: Some([195, 206, 218]),
            note: "Laser-cut superelastic NiTi vascular stent (D = 8.0 mm, L = 25 mm)".into(),
        }],
        ..Default::default()
    };
    let r_nom = 0.0040_f64; // 8.0 mm nominal deployed diameter
    let r_strut = 0.00016_f64; // ~180 x 140 um strut cross-section equivalent radius
    let n_rings = 6usize;
    let n_crowns = 6usize; // clean, fast OCCT B-rep crown lattice
    let ring_pitch = 0.025 / (n_rings as f64);
    let amp = 0.38 * ring_pitch;

    let mut push_feat = |name: &str, shape: GeomOp| {
        let id = asset.alloc_feature_id();
        asset.features.push(GeomFeature {
            id,
            name: name.into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape,
        });
    };

    // 6 axial zig-zag V-crown rings + peak-to-valley longitudinal connector bridges
    for ri in 0..n_rings {
        let zc = -0.0125 + (ri as f64 + 0.5) * ring_pitch;
        let phase = if ri % 2 == 0 { 0.0 } else { TAU / (2.0 * n_crowns as f64) };
        for ci in 0..n_crowns {
            let th0 = phase + TAU * (ci as f64) / (n_crowns as f64);
            let th1 = phase + TAU * (ci as f64 + 0.5) / (n_crowns as f64);
            let th2 = phase + TAU * (ci as f64 + 1.0) / (n_crowns as f64);
            let p0 = [r_nom * th0.cos(), r_nom * th0.sin(), zc - amp];
            let p1 = [r_nom * th1.cos(), r_nom * th1.sin(), zc + amp];
            let p2 = [r_nom * th2.cos(), r_nom * th2.sin(), zc - amp];
            push_feat(
                "CrownStrutUp",
                GeomOp::Cylinder { a: pv3(p0), b: pv3(p1), radius: pnum(r_strut) },
            );
            push_feat(
                "CrownStrutDn",
                GeomOp::Cylinder { a: pv3(p1), b: pv3(p2), radius: pnum(r_strut) },
            );
            // Axial connector bridge linking alternating crowns to next ring
            if ri + 1 < n_rings && ci % 2 == 0 {
                let pb = [r_nom * th1.cos(), r_nom * th1.sin(), zc + ring_pitch - amp];
                push_feat(
                    "AxialBridge",
                    GeomOp::Cylinder { a: pv3(p1), b: pv3(pb), radius: pnum(0.95 * r_strut) },
                );
            }
        }
    }
    // Proximal & distal radiopaque gold-marker crown rings
    push_feat(
        "ProximalEndRing",
        GeomOp::Torus {
            center: pv3([0.0, 0.0, -0.0125]),
            axis: pv3([0.0, 0.0, 1.0]),
            major: pnum(r_nom),
            minor: pnum(1.1 * r_strut),
        },
    );
    push_feat(
        "DistalEndRing",
        GeomOp::Torus {
            center: pv3([0.0, 0.0, 0.0125]),
            axis: pv3([0.0, 0.0, 1.0]),
            major: pnum(r_nom),
            minor: pnum(1.1 * r_strut),
        },
    );
    asset.interfaces = vec![all_iface("stent")];
    asset
}

fn build_arterial_vessel_asset() -> GeometryAsset {
    let mut asset = GeometryAsset {
        name: "ArterialVesselWall".into(),
        dim: GeomDim::D3,
        regions: vec![RegionTag {
            name: "arterial_tissue_rose".into(),
            color: Some([214, 92, 98]),
            note: "Translucent compliant arterial vessel wall surrounding deployed stent".into(),
        }],
        ..Default::default()
    };
    // Hollow revolved arterial vessel wall with subtle physiological radial expansion over the stented zone
    let wall_rz: Vec<[f64; 2]> = vec![
        [0.00385, -0.017],
        [0.00408, -0.011],
        [0.00412, 0.011],
        [0.00385, 0.017],
        [0.00475, 0.017],
        [0.00502, 0.011],
        [0.00506, -0.011],
        [0.00475, -0.017],
    ];
    let id = asset.alloc_feature_id();
    asset.features.push(GeomFeature {
        id,
        name: "ArterialWallRevol".into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Revolve2D {
            profile: Box::new(ExtrudeTarget::Inline {
                features: vec![GeomFeature {
                    id: 1,
                    name: "ArteryWallProfile".into(),
                    enabled: true,
                    op: BoolOpOrMod::Union,
                    region: None,
                    shape: GeomOp::Polygon { pts: wall_rz.iter().map(|&p| pv2(p)).collect() },
                }],
            }),
            origin: pv3([0.0; 3]),
            rot_deg: pv3([90.0, 0.0, 0.0]),
            axis_origin: pv3([0.0; 3]),
            axis_dir: pv3([0.0, 0.0, 1.0]),
            angle_deg: pnum(360.0),
        },
    });
    asset
}

/// Self-expanding medical-grade Nitinol (NiTi) vascular stent (`D_nom = 8.0 mm`, crimped catheter
/// diameter `D_crimp = 2.5 mm`, axial length `L = 25 mm`, `6` axial rings x `10` V-crowns per ring,
/// strut `180 x 140 um`, crown hinge arm `1.8 mm`) solved with incremental Brinson / Auricchio
/// 1D superelastic return-mapping across through-thickness strut fibers (`soft_nitinol_stent`).
///
/// Analytic & constitutive checks (Brinson 1993; Auricchio & Taylor 1997; Duerig et al. 1999):
/// - Medical NiTi transformation temperatures: `M_f = 245 K`, `M_s = 265 K`, `A_s = 278 K`,
///   `A_f = 292 K`, Clausius-Clapeyron slopes `C_M = C_A = 7.0 MPa/K`, `E_A = 60 GPa`, `E_M = 28 GPa`,
///   `eps_L = 0.05`.
/// - **Case 0 (body temperature `310.15 K` / `37 C`)**:
///   Forward `A -> M` plateau `sigma_s^AM = C_M (T - M_s) = 316.05 MPa`, `sigma_f^AM = 456.05 MPa`;
///   reverse `M -> A` plateau `sigma_s^MA = C_A (T - A_s) = 225.05 MPa`, `sigma_f^MA = 127.05 MPa`.
/// - **Case 1 (room temperature `295.15 K` / `22 C`, `-15 K`)**:
///   Clausius-Clapeyron lowers all transformation thresholds by `C_M * dT = 105 MPa`
///   (`sigma_s^AM = 211.05 MPa`, `sigma_s^MA = 120.05 MPa`), reducing both Radial Resistive Force
///   (RRF during crimping) and Chronic Outward Force (COF during arterial expansion).
/// - Superelastic biased stiffness: `COF < RRF` (`COF / RRF < 1`) at every deployed diameter,
///   yielding gentle chronic arterial support combined with high radial crush resistance.
pub fn build() -> Project {
    let mut b = B::new(
        "Superelastic Nitinol vascular stent - RRF/COF deployment hysteresis (37 C vs 22 C)",
        "Self-expanding medical-grade Nitinol (NiTi) vascular stent radial crimping and arterial deployment \
study (soft_nitinol_stent: nominal diameter D_nom = 8.0 mm, catheter crimp diameter D_crimp = 2.5 mm, \
length L = 25 mm, 6 axial rings with 10 V-crowns per ring, strut 180 x 140 um, crown arm 1.8 mm, \
E_A = 60 GPa, E_M = 28 GPa, max transformation strain eps_L = 5%). Through-thickness fiber integration \
of the 1D Brinson / Auricchio incremental return-mapping SMA law computes Radial Resistive Force \
(RRF, catheter crimping), Chronic Outward Force (COF, arterial deployment), radial contact pressure, \
outer-fiber martensite fraction xi, and the uniaxial superelastic stress-strain hysteresis loop. \
Cases compare Clausius-Clapeyron temperature sensitivity at physiological body temperature \
(310.15 K / 37 C) vs room temperature (295.15 K / 22 C, both above A_f = 292 K for full superelastic \
recovery). Analytic check (Brinson 1993; Duerig et al. 1999): with M_s = 265 K, A_s = 278 K, and \
C_M = C_A = 7.0 MPa/K, forward/reverse plateau stresses shift exactly by 105 MPa between 310.15 K \
(sigma_s^AM = 316.1 MPa, sigma_s^MA = 225.1 MPa) and 295.15 K (211.1 MPa / 120.1 MPa), producing \
strictly positive superelastic loop dissipation and biased stiffness COF/RRF < 1.",
    );

    // Authentic biomedical PBR materials: polished superelastic Nitinol and translucent coral-rose arterial tissue
    b.p.materials.extend([
        custom_mat(
            "nitinol_superelastic",
            "nitinol_stent_polished",
            "Electropolished Medical-Grade Nitinol (NiTi)",
            MaterialAppearance {
                color: [195, 206, 218, 255],
                metallic: 0.92,
                roughness: 0.18,
                ..Default::default()
            },
        ),
        custom_mat(
            "silicone_elastomer",
            "arterial_tissue_rose",
            "Translucent Coral-Rose Arterial Tissue",
            MaterialAppearance {
                color: [214, 92, 98, 128],
                metallic: 0.02,
                roughness: 0.45,
                opacity: 0.35,
                transmission: 0.55,
                ..Default::default()
            },
        ),
    ]);

    // Superelastic NiTi stent FE part bound to the 3D crown-lattice GeometryAsset
    let stent_part = b.add(
        "fe_solid",
        "StentLattice",
        130.0,
        200.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(60.0e9)),
            ("nu", n(0.33)),
            ("rho", n(6450.0)),
            ("k", n(18.0)),
            ("cp", n(837.0)),
            ("alpha", n(1.1e-5)),
            ("T0", n(310.15)),
            ("gravity", no()),
        ],
    );
    b.set_geom_mesh(stent_part, build_stent_lattice_asset(), ElemShape::Tet4, 0.001, 0.0005, 1.3);
    if let Some(c) = b.p.comp_mut(stent_part) {
        c.material = Some("nitinol_stent_polished".into());
    }

    // Physiological thermal bath (37 C / 22 C controlled via case parameter temp_k)
    let body_temp = b.add(
        "th_temperature",
        "BodyTemp",
        380.0,
        340.0,
        &[("T", fc(310.15))],
    );

    // Arterial luminal blood-flow domain and translucent compliant arterial vessel wall
    let blood_flow = b.add(
        "cfd_domain",
        "BloodFlowDomain",
        630.0,
        200.0,
        &[
            ("dim", ch("3D")),
            ("fluid", ch("Custom")),
            ("rho", n(1060.0)),
            ("nu", n(3.3e-6)),
        ],
    );
    b.set_geom(
        blood_flow,
        box_asset("BloodLumenBox", [0.0, 0.0, 0.0], [0.011, 0.011, 0.036], [0.0; 3]),
    );

    let artery = b.add(
        "body",
        "ArterialVessel",
        630.0,
        85.0,
        &[("fixed", yes())],
    );
    b.set_geom(artery, build_arterial_vessel_asset());
    if let Some(c) = b.p.comp_mut(artery) {
        c.material = Some("arterial_tissue_rose".into());
    }

    let stent = b.add(
        "soft_nitinol_stent",
        "NitinolStent",
        380.0,
        200.0,
        &[
            ("nominal_diam", n(0.008)),
            ("crimp_diam", n(0.0025)),
            ("length", n(0.025)),
            ("strut_thickness", n(0.00018)),
            ("strut_width", n(0.00014)),
            ("num_crowns", i(10)),
            ("num_rings", i(6)),
            ("crown_arm", n(0.0018)),
            ("temp", Value::Param("temp_k".into())),
            ("e_austenite", n(60.0e9)),
            ("e_martensite", n(28.0e9)),
            ("eps_l", n(0.05)),
            ("n_steps", i(40)),
        ],
    );
    if let Some(c) = b.p.comp_mut(stent) {
        c.size = Some([136.0, 78.0]);
        c.material = Some("nitinol_stent_polished".into());
    }

    b.con(stent_part, "stent", stent, "part");
    b.con(body_temp, "node", stent, "thermal");
    b.con(blood_flow, "objects", stent, "fluid");
    b.con(artery, "frame", blood_flow, "follow");

    b.note(
        60.0,
        35.0,
        "NiTi stent (8.0 -> 2.5 mm): StentLattice + BodyTemp + BloodFlowDomain/ArterialVessel -> NitinolStent (+105 MPa shift 295->310 K; COF < RRF).",
    );

    b.p.cases.cases = vec![
        Case {
            name: "Body temperature (310.15 K / 37 °C)".into(),
            active: true,
        },
        Case {
            name: "Room temperature (295.15 K / 22 °C)".into(),
            active: true,
        },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "temp_k".into(),
        unit: "K".into(),
        description: "stent ambient / arterial deployment temperature".into(),
        values: vec![310.15, 295.15],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
