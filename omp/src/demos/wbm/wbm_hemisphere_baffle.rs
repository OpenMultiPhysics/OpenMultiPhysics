//! Original WBM application example 'Hemisphere on a baffle (exact, Bergen §5.2.2)' (Semi-unbounded), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("hemisphere_baffle")
}
