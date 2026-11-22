//! Original WBM application example '2D car-like cavity (thesis §4.3)' (2D interior), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("car2d")
}
