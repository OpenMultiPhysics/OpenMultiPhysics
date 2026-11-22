//! Original WBM application example 'Cat's eye scattering (Bergen §4.3.4)' (Hybrid FE–WB (meshed 3D)), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("cats_eye")
}
