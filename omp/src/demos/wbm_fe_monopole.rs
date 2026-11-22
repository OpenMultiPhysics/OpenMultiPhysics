//! Original WBM application example 'Monopole inside the FE region (exact reference)' (Hybrid FE–WB (meshed 3D)), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("fe_monopole")
}
