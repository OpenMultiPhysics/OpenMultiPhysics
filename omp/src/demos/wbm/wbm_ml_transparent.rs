//! Original WBM application example 'Cylinder + transparent level (exact, Bergen §6.3.1)' (Multi-level WBM), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("ml_transparent")
}
