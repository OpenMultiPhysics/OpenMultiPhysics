#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("WBM acoustic sweep", "Runs a model of the WBM acoustics application (here the pulsating sphere with an exact reference solution) over a frequency sweep as an additional analysis. Choose any other WBM example or model file in the component attributes.");
    b.add("wbm_acoustics", "Acoustics", 360.0, 200.0, &[("mode", ch("WBM example model")), ("example", ch("Pulsating sphere (exact reference)")), ("mics", Value::Text("1 0 0; 0 0 2".into()))]);
    super::acoustic_sweep(&mut b.p, 100.0, 1000.0, 10);
    b.p
}
