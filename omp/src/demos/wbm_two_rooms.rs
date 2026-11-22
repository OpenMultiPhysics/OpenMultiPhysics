//! Original WBM application example 'Two rooms coupled by a doorway' (3D interior), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("two_rooms")
}
