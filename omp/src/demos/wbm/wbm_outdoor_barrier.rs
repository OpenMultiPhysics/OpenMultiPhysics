//! Original WBM application example 'Outdoor noise barrier on rigid ground (Bergen §5.2.4)' (Semi-unbounded), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("outdoor_barrier")
}
