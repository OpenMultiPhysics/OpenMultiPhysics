//! Original WBM application example 'Sound-soft cylinder (exact reference)', built on the model map from acoustic components.
use crate::prelude::*;

pub fn build() -> Project {
    super::wbm_map("cyl_soft", super::ac_dom2(0.0), vec![super::ac_circle2("Cylinder", [0.0, 0.0], 0.5, "Sound-soft (p = 0)"), super::ac_wave([1.0, 0.0, 0.0])])
}
