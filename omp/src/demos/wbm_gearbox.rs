//! Original WBM application example 'Ribbed gearbox housing' (Hybrid FE–WB (meshed 3D)), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("gearbox")
}
