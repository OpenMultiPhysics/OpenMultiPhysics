//! Original WBM application example 'C-shaped scatterer (Bergen §4.3.2)' (2D scattering), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("c_shape")
}
