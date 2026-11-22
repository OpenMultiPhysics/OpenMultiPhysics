//! Original WBM application example 'Helmholtz resonator scatterer' (2D scattering), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("resonator2d")
}
