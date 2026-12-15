//! WBM application example 'Cat's eye scattering' after B. Bergen, "Wave based modelling techniques for unbounded acoustic problems", PhD thesis, KU Leuven, 2010, sec. 4.3.4; built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomDim, GeomOp, GeometryAsset};
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    // rigid sphere of radius 0.5 m with one octant removed (the re-entrant corner is a retro-reflector),
    // meshed with finite elements and coupled to outgoing waves on the truncation sphere (radius 1 m)
    let asset = GeometryAsset {
        name: "Sphere".into(),
        dim: GeomDim::D3,
        features: vec![
            geom_union(GeomOp::Sphere { center: pv3([0.0; 3]), radius: pnum(0.5) }),
            geom_sub(GeomOp::Box { center: pv3([0.3, 0.3, 0.3]), size: pv3([0.6, 0.6, 0.6]), rot_deg: pv3([0.0; 3]) }),
        ],
        ..Default::default()
    };
    let obs = super::ac_part_geom("ac_obstacle", "Sphere", vec![("bc", ch("Rigid"))], asset);
    super::wbm_map("cats_eye", super::ac_dom_fe(1.0, 0.56, 0.05, 4), vec![obs, super::ac_wave([-1.0, -1.0, -1.0])])
}
