//! Original WBM application example 'Sonic crystal (3×3 rod array)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    {
        let mut parts = vec![];
        for i in -1..=1 {
            for j in -1..=1 {
                parts.push(super::ac_box(&format!("Rod {}{}", i + 2, j + 2), [0.2 * i as f64, 0.2 * j as f64, 0.0], [0.08, 0.08, 0.0], "Rigid"));
            }
        }
        parts.push(super::ac_wave([1.0, 0.0, 0.0]));
        let mut dom = super::ac_dom2(0.42);
        dom.push(("segments", i(28)));
        super::wbm_map("sonic_crystal", dom, parts)
    }
}
