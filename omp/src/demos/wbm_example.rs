#![allow(unused_imports)]
use super::*;
use crate::fe::{Selector, Shape};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new("WBM acoustic sweep", "Runs a model of the WBM acoustics application (here the pulsating sphere with an exact reference solution) over a frequency sweep as an additional analysis. Choose any other WBM example or model file in the component attributes.");
    b.add("wbm_acoustics", "Acoustics", 360.0, 200.0, &[("mode", ch("WBM example model")), ("example", ch("Pulsating sphere (exact reference)")), ("f_min", n(100.0)), ("f_max", n(1000.0)), ("n_freq", i(10)), ("mics", Value::Text("1 0 0; 0 0 2".into()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
