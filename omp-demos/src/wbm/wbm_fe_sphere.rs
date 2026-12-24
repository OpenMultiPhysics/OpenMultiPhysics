//! Original WBM application example 'Rigid sphere via FE–WB (exact reference)', built on the model map from acoustic components.
use crate::prelude::*;

pub fn build() -> Project {
    // rigid sphere (radius 0.3 m) represented by the voxel faces of the FE mesh
    let mut p = super::wbm_map("fe_sphere", super::ac_dom_fe(0.65, 0.36, 0.03, 4), vec![super::ac_sphere3("Sphere", [0.0; 3], 0.3, "Rigid"), super::ac_wave([1.0, 0.0, 0.0])]);
    p.description = "How accurate is the coupling of finite elements to the wave based method? A plane wave is scattered by a rigid sphere whose surface is meshed by finite element voxels, and the pressure is compared with the exact series solution.\n\n\
Model: sphere of radius 0.3 m in a finite element region coupled to the unbounded wave based domain on a truncation sphere; microphones at (±1, 0, 0) m. The remaining error comes from the staircase surface of the sphere and the finite element discretisation.".into();
    p
}
