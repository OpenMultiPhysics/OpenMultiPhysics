//! Original WBM application example 'Non-convex 3D cavity (thesis §5.3)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    // corner points 1-16 of the cavity (thesis fig. 5.2 / table 5.1)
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
    let hex = |name: &str, idx: [usize; 8]| -> AcPart {
        let txt = idx.iter().map(|k| format!("{} {} {}", T[k - 1][0], T[k - 1][1], T[k - 1][2])).collect::<Vec<_>>().join("; ");
        ("ac_block", name.into(), vec![("shape", ch("Hexahedron (8 corners, 3D)")), ("corners", Value::Text(txt))])
    };
    // three convex hexahedral subdomains; faces they share become coupling interfaces automatically
    let b1 = hex("Block 1", [1, 2, 3, 4, 5, 6, 7, 8]);
    let b2 = hex("Block 2", [2, 3, 12, 9, 6, 7, 16, 13]);
    let b3 = hex("Block 3", [9, 10, 11, 12, 13, 14, 15, 16]);
    // absorbing panel 1-4-8-5: Z = 441 - 1241j Pa s/m (damped variant of the thesis; the air is damped too)
    let zc = 340.0 * 1.225;
    let panel = ("ac_wall", "Absorbing panel".to_string(), vec![("face", ch("hex 4-1-5-8")), ("bc", ch("Impedance")), ("z_rel", n(441.0 / zc)), ("z_im", n(-1241.0 / zc))]);
    let mut dom = super::ac_cavity("3D");
    dom.push(("eta", n(0.02)));
    super::wbm_map_linked("cavity3d", dom, vec![b1, b2, b3, panel, super::ac_monopole("Monopole", [1.7, 0.9, 0.5], 1.0)], &[(3, 0)])
}
