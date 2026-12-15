//! WBM application example 'Bass-reflex loudspeaker' after B. Pluymers, "Wave based modelling methods for steady-state vibro-acoustics", PhD thesis, KU Leuven, 2006, sec. 6.4; built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    // closed cabinet (250 x 400 mm, 12 mm walls) with a membrane in the front panel and a reflex port along the floor
    let v = 1e-3;
    let (w, h, t) = (0.25, 0.4, 0.012);
    let (m0, m1) = (0.225, 0.325); // membrane extent in y
    let (ph, pl) = (0.025, 0.10); // interface height and length
    let yp = t + ph;
    // solid cabinet (walls + membrane + interface plate) as one polygon; edge k runs from vertex k to vertex k+1
    let pts = [[0.0, 0.0], [w, 0.0], [w, t], [t, t], [t, h - t], [w - t, h - t], [w - t, m1], [w - t, m0], [w - t, yp + t], [w - pl, yp + t], [w - pl, yp], [w, yp], [w, m0], [w, m1], [w, h], [0.0, h]];
    let mut asset = poly_asset("Cabinet", pts.to_vec());
    asset.interfaces = vec![
        super::poly_edge_iface("membrane inside", &pts, 7),
        super::poly_edge_iface("membrane outside", &pts, 13),
    ];
    let cabinet = super::ac_part_geom("ac_obstacle", "Cabinet", vec![("bc", ch("Rigid"))], asset);
    let vel = |a: f64| vec![("bc", ch("Normal velocity (vibrating)")), ("vn", n(a))];
    let mut dom = super::ac_dom2(0.5);
    dom.push(("center", v3(w / 2.0, h / 2.0, 0.0)));
    dom.push(("segments", i(28)));
    super::wbm_map_geom(
        "bassreflex",
        dom,
        None,
        vec![
            cabinet,
            // membrane back face (edge 7) moves away from the cabinet air, front face (edge 13) pushes the outside air
            super::ac_wall("Membrane (inside)", vel(-v)),
            super::ac_wall("Membrane (outside)", vel(v)),
        ],
        &[(1, Some(0), "membrane inside"), (2, Some(0), "membrane outside")],
    )
}
