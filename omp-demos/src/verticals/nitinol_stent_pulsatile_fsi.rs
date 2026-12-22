//! Self-expanding superelastic Nitinol vascular stent radial deployment and Clausius-Clapeyron hysteresis.
use crate::prelude::*;
use omp_core::geom::{ImportSource, RegionTag};
use omp_core::materials::{MaterialAppearance, MaterialDef, find_builtin_material};
use omp_core::soft::cavity_link::laser_cut_stent_obj;

fn custom_mat(base: &str, id: &str, name: &str, app: MaterialAppearance) -> MaterialDef {
    let mut m = find_builtin_material(base).unwrap_or_else(|| find_builtin_material("nitinol_superelastic").unwrap());
    m.id = id.into();
    m.name = name.into();
    m.color = app.color;
    m.appearance = Some(app);
    m
}

fn build_stent_lattice_asset() -> GeometryAsset {
    // Watertight electropolished laser-cut Nitinol hypotube vascular stent:
    // D_nom = 8.0 mm, L = 25 mm, 6 continuous 360° serpentine U-crown rings × 10 crowns/ring,
    // 180 × 140 µm beveled hypotube strut cross-section, staggered S-curved flex bridges,
    // and proximal/distal radiopaque marker tabs.
    let obj_bytes = laser_cut_stent_obj(0.008, 0.025, 0.00018, 0.00014, 6, 10);
    let mut src = ImportSource::from_embedded("nitinol_stent_lattice.obj", &obj_bytes);
    src.crease = 38.0;
    GeometryAsset {
        name: "NitinolStentLattice".into(),
        dim: GeomDim::D3,
        regions: vec![RegionTag {
            name: "nitinol_stent_polished".into(),
            color: Some([195, 206, 218]),
            note: "Laser-cut superelastic NiTi vascular stent (D = 8.0 mm, L = 25 mm, 6 rings × 10 U-crowns)".into(),
        }],
        features: vec![GeomFeature {
            id: 1,
            name: "LaserCutHypotubeStent".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::SurfaceImport { src },
        }],
        next_feature_id: 2,
        interfaces: vec![all_iface("stent")],
        ..Default::default()
    }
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
recovery); the case parameter temp_k sets the stent law temperature, the BodyTemp node and the StentLattice \
reference temperature together. This is a Static (1D fiber) device study of the stent alone: there is no vessel \
or blood-flow model, hence no pulsatile fluid-structure interaction. Analytic check (Brinson 1993; Duerig et al. 1999): with M_s = 265 K, A_s = 278 K, and \
C_M = C_A = 7.0 MPa/K, forward/reverse plateau stresses shift exactly by 105 MPa between 310.15 K \
(sigma_s^AM = 316.1 MPa, sigma_s^MA = 225.1 MPa) and 295.15 K (211.1 MPa / 120.1 MPa), producing \
strictly positive superelastic loop dissipation and biased stiffness COF/RRF < 1.",
    );

    // Authentic biomedical PBR material: polished superelastic Nitinol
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
            ("T0", Value::Param("temp_k".into())),
            ("gravity", no()),
        ],
    );
    b.set_geom_mesh(stent_part, build_stent_lattice_asset(), ElemShape::Tet4, 0.001, 0.0005, 1.3);
    if let Some(c) = b.p.comp_mut(stent_part) {
        c.material = Some("nitinol_stent_polished".into());
    }

    // Physiological thermal bath (37 C / 22 C): one case parameter temp_k drives BodyTemp, StentLattice.T0 and NitinolStent.temp
    let body_temp = b.add(
        "th_temperature",
        "BodyTemp",
        380.0,
        340.0,
        &[("T", Value::Param("temp_k".into()))],
    );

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

    b.note(
        60.0,
        35.0,
        "NiTi stent (8.0 -> 2.5 mm): StentLattice + BodyTemp (case temp_k) -> NitinolStent (+105 MPa shift 295->310 K; COF < RRF).",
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
