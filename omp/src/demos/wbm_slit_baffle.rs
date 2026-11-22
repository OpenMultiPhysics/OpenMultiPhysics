//! Original WBM application example 'Diffraction through a slit in a baffle (Bergen §5.2.3)' (Semi-unbounded), run as an additional analysis.
use crate::model::Project;

pub fn build() -> Project {
    super::wbm_demo("slit_baffle")
}
