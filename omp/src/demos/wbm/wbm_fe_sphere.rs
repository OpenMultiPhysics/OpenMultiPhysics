//! Original WBM application example 'Rigid sphere via FE–WB (exact reference)' (Hybrid FE–WB (meshed 3D)), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("fe_sphere")
}
