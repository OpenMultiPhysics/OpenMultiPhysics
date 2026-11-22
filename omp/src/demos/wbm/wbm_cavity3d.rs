//! Original WBM application example 'Non-convex 3D cavity (thesis §5.3)' (3D interior), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("cavity3d")
}
