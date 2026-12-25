//! WBM application example 'Non-convex 3D cavity' after B. Pluymers, "Wave based modelling methods for steady-state vibro-acoustics", PhD thesis, KU Leuven, 2006, sec. 5.3; built on the model map from acoustic components.
use crate::prelude::*;
use omp_core::geom::ImportSource;
use omp_core::library::Domain;

fn hex_obj_bytes(corners: &[[f64; 3]]) -> Vec<u8> {
    let mut out = String::new();
    for p in corners {
        out.push_str(&format!("v {} {} {}\n", p[0], p[1], p[2]));
    }
    const QUADS: [[usize; 4]; 6] = [[1, 2, 3, 4], [5, 6, 7, 8], [1, 2, 6, 5], [2, 3, 7, 6], [3, 4, 8, 7], [4, 1, 5, 8]];
    for (fi, q) in QUADS.iter().enumerate() {
        out.push_str(&format!("g face_{}\n", fi + 1));
        out.push_str(&format!("f {} {} {}\n", q[0], q[1], q[2]));
        out.push_str(&format!("f {} {} {}\n", q[0], q[2], q[3]));
    }
    out.into_bytes()
}

fn hex_face_interfaces(corners: &[[f64; 3]]) -> Vec<GeomInterfaceDef> {
    const SPECS: [(&str, [usize; 4]); 6] = [
        ("hex 1-2-3-4", [0, 1, 2, 3]),
        ("hex 5-6-7-8", [4, 5, 6, 7]),
        ("hex 1-2-6-5", [0, 1, 5, 4]),
        ("hex 2-3-7-6", [1, 2, 6, 5]),
        ("hex 3-4-8-7", [2, 3, 7, 6]),
        ("hex 4-1-5-8", [3, 0, 4, 7]),
    ];
    SPECS
        .iter()
        .map(|(name, idx)| {
            let pts = [corners[idx[0]], corners[idx[1]], corners[idx[2]], corners[idx[3]]];
            let u = [pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2]];
            let v = [pts[3][0] - pts[0][0], pts[3][1] - pts[0][1], pts[3][2] - pts[0][2]];
            let nrm = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            let span = pts.iter().map(|p| p[0].abs().max(p[1].abs()).max(p[2].abs())).fold(1.0, f64::max);
            GeomInterfaceDef {
                name: (*name).to_string(),
                entity_kind: GeomEntityKind::Face,
                selectors: vec![GeomSelector::Plane { point: pts[0], normal: nrm, tol: 1e-5 * span }],
                surface_only: true,
                frame_axis: None,
                default_domain: Some(Domain::Acoustic),
            }
        })
        .collect()
}

pub fn build() -> Project {
    // corner points 1-16 of the cavity (Pluymers 2006, "Wave based modelling methods for steady-state vibro-acoustics", fig. 5.2 / table 5.1)
    const T: [[f64; 3]; 16] = [
        [0.0, 0.0, 0.0],
        [1.75, 0.0, 0.0],
        [1.75, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.25, 0.75, 0.0],
        [1.25, 0.75, 0.0],
        [1.25, 0.75, 0.8125],
        [0.25, 0.75, 0.8125],
        [2.5, 1.5, 0.0],
        [4.0, 1.5, 0.0],
        [4.0, 1.5, 0.625],
        [2.5, 1.5, 0.625],
        [2.5, 2.0, 0.0],
        [3.5, 2.0, 0.0],
        [3.5, 2.0, 0.5],
        [2.5, 2.0, 0.5],
    ];
    let hex = |name: &str, idx: [usize; 8]| -> super::AcPart {
        let corners: Vec<[f64; 3]> = idx.iter().map(|k| T[k - 1]).collect();
        let bytes = hex_obj_bytes(&corners);
        let src = ImportSource::from_embedded(format!("{name}.obj"), &bytes);
        let asset = GeometryAsset {
            name: name.into(),
            dim: GeomDim::D3,
            features: vec![geom_union(GeomOp::SurfaceImport { src })],
            interfaces: hex_face_interfaces(&corners),
            ..Default::default()
        };
        super::ac_part_geom("ac_block", name, vec![], asset)
    };
    // three convex hexahedral subdomains; faces they share become coupling interfaces automatically
    let b1 = hex("Block 1", [1, 2, 3, 4, 5, 6, 7, 8]);
    let b2 = hex("Block 2", [2, 3, 12, 9, 6, 7, 16, 13]);
    let b3 = hex("Block 3", [9, 10, 11, 12, 13, 14, 15, 16]);
    // absorbing panel 1-4-8-5: Z = 441 - 1241j Pa s/m (damped variant of the Pluymers 2006 benchmark; the air is damped too)
    let zc = 340.0 * 1.225;
    let panel = super::ac_wall("Absorbing panel", vec![("bc", ch("Impedance")), ("z_rel", n(441.0 / zc)), ("z_im", n(-1241.0 / zc))]);
    let mut dom = super::ac_cavity("3D");
    dom.push(("eta", n(0.02)));
    let mut p = super::wbm_map_geom("cavity3d", dom, None, vec![b1, b2, b3, panel, super::ac_monopole("Monopole", [1.7, 0.9, 0.5], 1.0)], &[(3, Some(0), "hex 4-1-5-8")]);
    // the map helper sets 6 frequencies, too coarse to show the effect
    p.study.n_freq = 77;
    p.description = "Where are the acoustic resonances of an irregular enclosure? The pressure in a non-convex cavity with one absorbing panel is swept over frequency and the field can be viewed on cut planes.\n\n\
Model: after B. Pluymers, Wave based modelling methods for steady-state vibro-acoustics, PhD thesis, KU Leuven, 2006, sec. 5.3, with damped air (η = 0.02); three hexahedral blocks coupled on their shared faces, a monopole source and a panel of impedance 441 - 1241j Pa·s/m; 77 frequencies from 20 to 400 Hz.\n\n\
Results: at the first microphone the level rises towards 0 Hz (compression of the closed volume), peaks near 75, 150 and 210 Hz and dips near 170 and 270 Hz.".into();
    p
}
