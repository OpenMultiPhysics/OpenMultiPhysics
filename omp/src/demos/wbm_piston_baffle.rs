//! Original WBM application example 'Piston in a rigid baffle (exact, Bergen §5.2.1)' (Semi-unbounded), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("piston_baffle")
}
