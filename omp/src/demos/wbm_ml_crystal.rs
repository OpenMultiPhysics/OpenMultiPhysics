//! Original WBM application example 'Sonic crystal: 5×5 rigid cylinders' (Multi-level WBM), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("ml_crystal")
}
