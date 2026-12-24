//! Self-expanding superelastic Nitinol vascular stent radial deployment and Clausius-Clapeyron hysteresis.
use crate::prelude::*;
use omp_core::geom::{ImportSource, RegionTag};
use omp_core::materials::MaterialAppearance;
use omp_core::soft::cavity_link::laser_cut_stent_obj;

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
/// - Superelastic biased stiffness: `COF < RRF` (`COF / RRF < 1`) at the same diameter: at half travel the run gives
///   0.46 at 37 C and 0.26 at 22 C.
///
/// The absolute radial force of `soft_nitinol_stent` scales wrongly with the number of crowns (a ring under radial load
/// has a hoop force `F / (2 pi)`, so the force for a given hinge moment does not grow with the crown count), so only
/// stresses, strains, martensite fractions and force ratios are read from this example.
pub fn build() -> Project {
    let mut b = B::new(
        "Superelastic Nitinol stent - crimp and deployment hysteresis at 37 C and 22 C",
        "Why does a self-expanding stent push outward on the artery more gently than it resists being squeezed, and \
what does the temperature change? You see a laser-cut NiTi lattice (8 mm diameter, 25 mm long, 6 rings of 10 crowns) \
and, for 37 C and 22 C, the stress-strain loop of the alloy, the martensite fraction in the crown hinges and the \
stress on the lattice as it is crimped to 2.5 mm and released.\n\n\
Model: the crown hinges are integrated through the strut thickness (180 x 140 um, arm 1.8 mm) with a 1D incremental \
superelastic law after Brinson and Auricchio (E_A = 60 GPa, E_M = 28 GPa, transformation strain 5 %, A_f = 292 K, \
7 MPa/K). One case parameter sets the temperature. It is a static study of the stent alone: no vessel and no blood \
flow, hence no pulsatile fluid-structure interaction, and the drawn lattice is not solved.\n\n\
Checks: the plateau stresses are C (T - M_s) and C (T - A_s), 316 and 225 MPa at 37 C and 211 and 120 MPa at 22 C, \
shifted by exactly 105 MPa. At half travel the unloading force is 0.46 of the loading force at 37 C and 0.26 at 22 C. \
Read the stress, strain and martensite results first. The radial force and pressure plots that the component also \
draws are several times too high: use them only for the loop shape, each value relative to the peak of its plot.",
    );

    // PBR material: polished superelastic Nitinol
    b.add_pbr_material(
        "nitinol_superelastic",
        "nitinol_stent_polished",
        "Electropolished Nitinol (NiTi)",
        MaterialAppearance {
            color: [195, 206, 218, 255],
            metallic: 0.92,
            roughness: 0.18,
            ..Default::default()
        },
    );

    // Superelastic NiTi stent FE part bound to the 3D crown-lattice GeometryAsset. It is drawn, not solved: the element
    // size only has to resolve the 0.14 x 0.18 mm struts so that the lattice shows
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
    b.set_geom_mesh(stent_part, build_stent_lattice_asset(), ElemShape::Tet4, 0.0002, 0.0001, 1.3);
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
        "NiTi stent (8.0 -> 2.5 mm): StentLattice + BodyTemp (case temp_k) -> NitinolStent (+105 MPa shift 295->310 K).",
    );

    b.p.cases.cases = vec![
        Case::new("Body temperature (310.15 K / 37 °C)"),
        Case::new("Room temperature (295.15 K / 22 °C)"),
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
