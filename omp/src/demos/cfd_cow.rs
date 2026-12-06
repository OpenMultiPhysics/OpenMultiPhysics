#![allow(unused_imports)]
use super::*;
use crate::geom::{BoolOpOrMod, GeomDim, GeomFeature, GeomOp, GeometryAsset, ImportSource};
use crate::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

// Aerodynamics of a cow.
//
// Mesh. omp/assets/cow/cow.stl is the cow mesh of the repository (a dairy cow with udder and tail, standing on its
// four hooves), in arbitrary file units: 120 long (nose to tail), 74 high, 37 wide. It was reduced from 500 000 to
// 30 000 triangles by quadric edge collapse (closed surface, volume within 0.05 %) and moved so that the file origin is
// the middle of the footprint box with the hooves at z = 0 (a pure translation: no rotation, no scaling). The nose
// points to +x in the file.
//
// Scale. 0.02 m per file unit gives 2.40 m (nose to tail) × 1.48 m (highest point) × 0.74 m (widest) and a solid volume
// of 0.689 m³, i.e. 690 kg at the density of a cow (≈ 1000 kg/m³): a Holstein-Friesian cow of 650–700 kg is about 2.3–2.5 m
// long, 1.45–1.50 m tall at the withers and 0.6–0.75 m across the ribs and shoulders, so the single factor reproduces
// length, height and mass at once (one scale for all three axes, the mesh proportions are kept).

/// The cow mesh, written to a temporary folder on first use (the examples are compiled into the program: nothing
/// is looked up relative to the executable, so installed packages find it too).
fn mesh() -> String {
    let bytes: &'static [u8] = include_bytes!("../../assets/cow/cow.stl");
    let dir = std::env::temp_dir().join("omp_cow");
    let path = dir.join("cow.stl");
    if std::fs::metadata(&path).map(|m| m.len() != bytes.len() as u64).unwrap_or(true) {
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(&path, bytes);
    }
    path.display().to_string()
}

/// Wind speeds of the cases [m/s]: a gentle breeze (Beaufort 3), a fresh breeze (5) and a near gale (7).
const WIND: [f64; 3] = [5.0, 10.0, 15.0];

pub fn build() -> Project {
    let mut b = B::new(
        "Aerodynamics of a cow - wind loads on a Holstein standing on the ground (3D CFD)",
        "A spherical cow is easy; a real one is not. A Holstein dairy cow (STL mesh scaled by 0.02 m per file unit: 2.40 m from nose to tail, 1.48 m to the top of the head, back line 1.30–1.38 m, 0.74 m across the barrel, 0.689 m³ i.e. about 690 kg, \
         frontal silhouette area A = 0.686 m²; a Holstein cow is 2.3–2.5 m long, 1.45 m at the withers, 650–700 kg, so the one factor fits length and mass, the back is a few cm low) stands on the ground, hooves 1 cm in, and the wind comes from the nose. \
         `omp-lbm` lattice Boltzmann (D3Q19, LES), a 12 × 5 × 4.6 m box (blockage A / (5 × 4.6 m²) = 3 %: the cow is placed 1.8 m behind the upstream face and 7.8 m before the downstream one, sides far field, the floor is the ground, the roof a wall like a wind-tunnel test section), \
         320 cells along the box (Δx = 3.75 cm: 39 cells over the cow's height, about 7 cells across a leg), uniform start with the free-stream speed, 3 s of flow (about 12 body lengths of travel at 5 m/s, 30 at 15 m/s). \
         Cases: wind speed u = 5, 10, 15 m/s (Beaufort 3, 5 and 7), Reynolds numbers Re_H = u·H/ν = 0.5, 1.0, 1.5 million (H = 1.48 m, ν = 1.516e-5 m²/s; 0.8, 1.6 and 2.4 million on the body length). \
         Expected: a blunt, round-edged body of this kind has a drag coefficient C_D = F / (½ρu²·A) of about 0.5–1 (a cube or a standing person, with sharp edges and a wide wake, about 1.0–1.3; a long box on the ground, or a body with rounded edges, less because the flow reattaches along the flanks; \
         Hoerner, Fluid-Dynamic Drag; no wind-tunnel value for a cow itself is known), nearly independent of the speed in this Reynolds range, so the force follows the dynamic pressure ½ρu² = 15.1, 60.2 and 135.4 Pa, a lift coefficient near zero (small positive, a cow is a cambered body near a floor) and no side force (the body is symmetric, the mean side force vanishes). \
         Obtained (mean of the second half of the run, first 1.5 s are the start-up transient): C_D ≈ 0.72, 0.71, 0.71 (drag 7.5, 29.3, 66.2 N, drag area C_D·A ≈ 0.49 m²), C_L ≈ 0.03–0.04 (0.3, 1.5, 3.6 N), side force |F_y| ≤ 1 N; \
         refining the lattice from Δx = 4.0 cm to 3.75 cm changed C_D by 3 %, so take ±5 % as the numerical uncertainty (the thin boundary layer of the smooth hide is not resolved at this Reynolds number, no wall function is used, and the ears, hair and the udder detail are below the cell size). \
         That is below the 0.8–1.2 of a sharp-edged bluff body, as expected for the long, round barrel with a narrow head and neck in front (L/H = 1.6, W/H = 0.5). \
         Plots: drag and lift of 'Cow' (force, C_d, C_l, L/D, force y for the side force, Strouhal number of the lift), speed and pressure at 'Wake probe' 0.8 m behind the tail. CFD view: speed in the vertical mid-plane (the stagnation on the nose, the speed-up over the back, the separated wake behind the rump and the flow under the belly) and the horizontal plane at belly height. \
         The mesh is part of the program (omp/assets/cow/cow.stl, written to a temporary folder when the model is built), reduced from 500 000 to 30 000 triangles (closed surface, volume within 0.05 %). \
         A 3-case run takes about 1–2 minutes on a GPU (65 s on an Apple M4 Max: 10 / 21 / 31 s; 15 m/s costs about as much as the other two together because the lattice time step shrinks with the speed).",
    );
    // box: 12 m long (3 m upstream of the middle of the cow, 9 m downstream), 5 m wide, 4.6 m high. The floor of the box is
    // the ground (no-slip, z = 0); the roof is a wall too (a ground board and a test section roof, as in a wind
    // tunnel); the sides are far field.
    let dom = b.add(
        "cfd_domain",
        "Air",
        520.0,
        260.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(320)),
            ("u_inf", Value::Param("u".into())),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("Far field (free stream)")),
            ("bc_z", ch("No-slip walls")),
            // weightless: the lift is the force along +z, buoyancy of 1.2 kg/m³ air on a cow is irrelevant (and would only add a
            // constant to the force channels)
            ("gravity", Value::Bool(false)),
            // a fixed body re-voxelized every 4th lattice step gives forces that depend on how the output steps fall on that
            // cycle (±7 % in the drag of this model): every step is exact for a body that does not move
            ("revox", i(1)),
            ("frame_px", i(400)),
        ],
    );
    b.set_geom(dom, box_asset("Air", [3.0, 0.0, 2.3], [12.0, 5.0, 4.6], [0.0; 3]));
    let cow = b.add(
        "cfd_body",
        "Cow",
        200.0,
        260.0,
        &[
            ("source", ch("Geometry asset")),
            // frontal (y–z) silhouette area of the mesh, 0.686 m² (the automatic value counts overlapping surfaces twice)
            ("a_ref", n(0.686)),
            ("gravity", Value::Bool(false)),
        ],
    );
    b.set_geom(
        cow,
        GeometryAsset {
            name: "Cow".into(),
            dim: GeomDim::D3,
            features: vec![
                geom_union(GeomOp::SurfaceImport {
                    src: ImportSource { path: mesh(), scale: 0.02, offset: [0.0, 0.0, -0.01], ..Default::default() },
                }),
                // the file has the nose at +x: turn it by 180° so the nose points upstream into the +x wind, hooves 1 cm into the ground
                GeomFeature {
                    id: 0,
                    name: "Rotate".into(),
                    enabled: true,
                    op: BoolOpOrMod::Modify,
                    region: None,
                    shape: GeomOp::Transform { translate: pv3([0.0; 3]), rot_deg: pv3([0.0, 0.0, 180.0]), scale: pnum(1.0) },
                },
            ],
            ..Default::default()
        },
    );
    let probe = b.add("cfd_probe", "Wake probe", 520.0, 60.0, &[("pos", v3(2.0, 0.0, 0.9))]);
    b.con(cow, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    b.p.cases.cases = WIND.iter().map(|u| Case { name: format!("{u} m/s"), active: true }).collect();
    b.p.cases.params = vec![CaseParam { name: "u".into(), unit: "m/s".into(), description: "wind speed".into(), values: WIND.to_vec() }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 3.0;
    s.dt = 0.03;
    s.out_dt = 0.03;
    b.p
}
