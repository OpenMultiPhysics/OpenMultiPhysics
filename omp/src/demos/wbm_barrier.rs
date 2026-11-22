//! Original WBM application example 'Noise barrier with line source' (2D radiation), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("barrier")
}
