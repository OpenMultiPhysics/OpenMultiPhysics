//! Original WBM application example 'Outdoor noise barrier on rigid ground (Bergen §5.2.4)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    // 1.5 m high, 10 cm thick barrier standing on rigid ground; line source 1.5 m in front of it, 0.3 m above the ground
    let ground = ("ac_baffle", "Rigid ground".to_string(), vec![("offset", n(0.0))]);
    let barrier = super::ac_box("Barrier", [0.0, 0.75, 0.0], [0.1, 1.5, 0.0], "Rigid");
    super::wbm_map("outdoor_barrier", super::ac_dom2(2.4), vec![ground, barrier, super::ac_monopole("Line source", [-1.5, 0.3, 0.0], 1.0)])
}
