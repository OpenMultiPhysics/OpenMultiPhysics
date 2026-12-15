#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// The FEA contact scene with a node-cloud contact on the solid block and a segment (swept sphere) contact on the cable.
pub fn build() -> Project {
    let mut p = super::fea_contacts::build();
    p.name = "FEA contacts - node cloud on a solid, segments on a cable (SMC)".into();
    p.description = "The scene of the FEA contact example with the two other contact representations of a flexible part: the soft tetrahedral block (0.3 x 0.08 x 0.08 m, E = 2 MPa) carries a contact sphere (2 mm) on every node ('Node cloud', cheap, node-to-surface contact only) instead of its boundary faces, and the ANCF cable (d = 6 mm) is covered by spheres swept along its elements ('Segments (beams, cables)') instead of a sphere on every node. Smooth penalty contact (ChSystemSMC). Check: the block falls 0.15 m onto the 0.1 m cube, hitting at sqrt(2 h / g) = 0.175 s with 1.72 m/s, and ends resting on it with a mean displacement of -0.15 m (run: -0.149 m, as with the face contact), the cube stays on the floor at z = 0.050 m (run: 0.0497 m); the cable falls on the fixed sphere (r = 0.1 m, top at z = 0.25 m), drapes over it (mean downward displacement 0.058 m at 0.8 s, run); the largest contact penetration in the scene ends at 0.3 mm (run). Chrono demo_FEA_contacts_SMC, BSD-3.".into();
    for c in p.components.iter_mut() {
        match c.kind.as_str() {
            "fe_solid" => {
                c.params.insert("contact".into(), ch("Node cloud"));
            }
            "fe_line" => {
                c.params.insert("contact".into(), ch("Segments (beams, cables)"));
            }
            _ => {}
        }
    }
    p
}
