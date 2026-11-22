//! Original WBM application example 'Engine block radiation' (Hybrid FE–WB (meshed 3D)), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("engine_block")
}
