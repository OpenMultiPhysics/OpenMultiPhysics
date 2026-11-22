//! Original WBM application example 'Bass-reflex loudspeaker (thesis §6.4)' (2D radiation), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("bassreflex")
}
