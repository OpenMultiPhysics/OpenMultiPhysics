//! Particle-set metadata of the CFD result record (`PartSetViz`): the physical diameter and density of a
//! `cfd_particles` set travel with the result so the 3D view can draw spheres of the real size. Results written before
//! the fields existed carry neither and must still load, with 0 meaning "not recorded". Reference values are the
//! inputs of the model itself (`d = 0.4 mm`, `ρ_p = 20000 kg/m³`), so equality is exact up to the 64-bit round trip.

use crate::common::*;
use omp::cfd::viz::{DomainViz, PartSetViz};

/// Old results have a particle set with a name, an id and the coupling flag only.
#[test]
fn old_json_without_diameter_and_density_loads_as_zero() {
    let old = r#"{"comp":"Sphere","id":2,"coupled":true}"#;
    let s: PartSetViz = serde_json::from_str(old).expect("a set from before the size fields");
    assert_eq!((s.comp.as_str(), s.id, s.coupled), ("Sphere", 2, true));
    assert_eq!(s.diameter, 0.0);
    assert_eq!(s.density, 0.0);
}

#[test]
fn diameter_and_density_round_trip() {
    let s = PartSetViz { comp: "Sand".into(), id: 7, coupled: false, diameter: 4.0e-4, density: 2.0e4, is_liquid: false };
    let back: PartSetViz = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
    assert_eq!(back.diameter, 4.0e-4);
    assert_eq!(back.density, 2.0e4);
    assert!(!back.coupled && back.id == 7 && back.comp == "Sand");
}

/// The same through a whole domain record: the part sets of an old result (the two keys removed) come back with zeros,
/// the other sets of the record keep their values.
#[test]
fn old_domain_record_loads_with_zero_sizes() {
    let dom = DomainViz {
        comp: "Tank".into(),
        part_sets: vec![
            PartSetViz { comp: "A".into(), id: 0, coupled: true, diameter: 1.0e-3, density: 1500.0, is_liquid: false },
            PartSetViz { comp: "B".into(), id: 1, coupled: false, diameter: 2.0e-3, density: 900.0, is_liquid: false },
        ],
        ..Default::default()
    };
    let mut v = serde_json::to_value(&dom).unwrap();
    let sets = v.get_mut("part_sets").and_then(|s| s.as_array_mut()).expect("part_sets is written");
    assert_eq!(sets.len(), 2);
    let first = sets[0].as_object_mut().unwrap();
    assert!(first.remove("diameter").is_some() && first.remove("density").is_some(), "the new fields are serialized");
    let back: DomainViz = serde_json::from_value(v).expect("old record loads");
    assert_eq!(back.part_sets.len(), 2);
    assert_eq!((back.part_sets[0].diameter, back.part_sets[0].density), (0.0, 0.0));
    assert_eq!((back.part_sets[1].diameter, back.part_sets[1].density), (2.0e-3, 900.0));
}

/// A run of one two-way coupled particle in a 3D tank records the set with the diameter and density of the model.
/// Needs the `omp-lbm` helper and a compute device; skipped without them like the other CFD runs.
#[test]
fn particle_set_viz_carries_the_physical_diameter_and_density() {
    if omp::cfd::helper::locate_lbm().is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }
    let rho_p = 20_000.0;
    let d_p = 4.0e-4;

    let mut bld = B::new("Particle viz metadata", "");
    let dom = bld.add(
        "cfd_domain",
        "Tank",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("precision", ch("FP32")),
            ("cells", i(24)),
            ("fluid", ch("Custom")),
            ("rho", n(1000.0)),
            ("nu", n(0.002)),
            ("gravity", b(true)),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("u_ref", n(0.2)),
            ("u_lat", n(0.01)),
            ("frame_px", i(24)),
            ("vol_cells", i(50_000)),
        ],
    );
    bld.set_geom(dom, box_asset("Tank", [0.0; 3], [0.020, 0.024, 0.020], [0.0; 3]));
    let ps = bld.add(
        "cfd_particles",
        "Sphere",
        0.0,
        120.0,
        &[
            ("mode", ch("Two-way coupled (Schiller–Naumann drag)")),
            ("count", i(1)),
            ("rho_p", n(rho_p)),
            ("diameter", n(d_p)),
            ("v0", v3(0.0, 0.0, 0.0)),
            ("region", ch("Point / single particle")),
            ("center", v3(0.0, 0.006, 0.0)),
        ],
    );
    bld.con(ps, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, -9.81, 0.0];
    p.study.t_end = 0.08;
    p.study.dt = 0.04;
    p.study.out_dt = 0.04;

    let r = run(&p, 0);
    let viz = r.cfd.as_ref().expect("CFD viz missing");
    let sets = &viz.domains[0].part_sets;
    assert_eq!(sets.len(), 1, "one particle set: {sets:?}");
    let s = &sets[0];
    assert_eq!(s.comp, "Sphere");
    assert!(s.coupled, "two-way coupled set");
    assert!(rel(s.diameter, d_p) < 1e-12, "diameter {} vs {d_p}", s.diameter);
    assert!(rel(s.density, rho_p) < 1e-12, "density {} vs {rho_p}", s.density);
}
