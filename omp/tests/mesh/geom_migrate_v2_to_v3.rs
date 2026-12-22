//! Legacy Format 0 / 1 / 2 → Format 3 (`FORMAT = 3`) migration validation:
//! Deserializes legacy `Project` JSON fixtures containing `solid`, `thermal_solid`, `beam`,
//! `cable`, `plate`, `fe_solid` (with `legacy_fe`), `ac_obstacle` + `ac_cutout` + `ac_wall`,
//! `gas_rocket_nozzle` (with `geom` JSON), `body`, and `peri_solid`; runs `omp::migrate::migrate`;
//! and verifies `format == FORMAT` (3), retirement of legacy component kinds (`ac_cutout`,
//! `beam`, `cable`, `plate`, `solid`, `thermal_solid`), preservation of connections/interfaces,
//! and zero validation errors from `omp::validate::validate`.

use crate::common::*;
use omp::fe::{Area, BoolOp, FePart, Feature, PartDim, Plane, Selector, Shape};
use omp::gas::nozzle::{BellSpec, CHEM_FROZEN, MODEL_Q1D, SRC_GEOM, bell_geom};
use omp::geom::eval::{case_env, empty_env, eval_preview};
use omp::geom::{BoolOpOrMod, GeomDim, GeomOp, GeomSelector, ParamNum};
use omp::migrate::migrate;
use omp::model::{FORMAT, Study, StudyKind};
use omp::subassembly as sub;
use omp::validate::validate;
use serde_json::json;
use std::f64::consts::PI;

fn assert_no_validation_errors(label: &str, p: &Project) {
    let issues = validate(p);
    let errs: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(p)).collect();
    assert!(errs.is_empty(), "{label}: unexpected validation errors: {errs:#?}");
}

fn preview_bounds(verts: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in verts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (lo, hi)
}

#[test]
fn geom_migrate_v0_structural_and_thermal() {
    let study = Study { kind: StudyKind::Transient, gravity: [0.0; 3], ..Study::default() };
    let study_json = serde_json::to_value(&study).unwrap();

    // Format 0 fixture: solid, thermal_solid, beam (wired to fixed_support), cable (wired to fixed_support), plate
    let raw = json!({
        "name": "LegacyFormat0",
        "components": [
            {
                "id": 1,
                "kind": "solid",
                "name": "Solid1",
                "pos": [100.0, 100.0],
                "params": {
                    "origin": {"Vec3": [0.0, 0.0, 0.0]},
                    "size": {"Vec3": [1.0, 0.1, 0.1]},
                    "n": {"Vec3": [5.0, 2.0, 2.0]},
                    "E": {"Num": 2.1e11},
                    "nu": {"Num": 0.3},
                    "rho": {"Num": 7800.0},
                    "bc_x0": {"Choice": "Fixed"},
                    "load_face": {"Choice": "x1"},
                    "load": {"Vec3": [100.0, 0.0, 0.0]}
                }
            },
            {
                "id": 2,
                "kind": "thermal_solid",
                "name": "Thermal1",
                "pos": [100.0, 300.0],
                "params": {
                    "origin": {"Vec3": [0.0, 1.0, 0.0]},
                    "size": {"Vec3": [1.0, 0.1, 0.1]},
                    "n": {"Vec3": [5.0, 2.0, 2.0]},
                    "mode": {"Choice": "Thermal"},
                    "rho": {"Num": 7800.0},
                    "k": {"Num": 50.0},
                    "c": {"Num": 450.0},
                    "bc_x0": {"Choice": "Temperature"},
                    "v1_x0": {"Num": 300.0},
                    "bc_x1": {"Choice": "Heat flux"},
                    "v1_x1": {"Num": 500.0},
                    "q_vol": {"Num": 1000.0}
                }
            },
            {
                "id": 3,
                "kind": "beam",
                "name": "Beam1",
                "pos": [400.0, 100.0],
                "params": {
                    "a": {"Vec3": [0.0, 2.0, 0.0]},
                    "b": {"Vec3": [1.0, 2.0, 0.0]},
                    "nel": {"Int": 10},
                    "wy": {"Num": 0.02},
                    "wz": {"Num": 0.02},
                    "E": {"Num": 2.1e11},
                    "nu": {"Num": 0.3},
                    "rho": {"Num": 7800.0},
                    "tip_load": {"Vec3": [0.0, 0.0, -10.0]}
                }
            },
            {
                "id": 4,
                "kind": "fixed_support",
                "name": "BeamFix",
                "pos": [300.0, 100.0],
                "params": {}
            },
            {
                "id": 5,
                "kind": "cable",
                "name": "Cable1",
                "pos": [400.0, 300.0],
                "params": {
                    "a": {"Vec3": [0.0, 3.0, 0.0]},
                    "b": {"Vec3": [1.0, 3.0, 0.0]},
                    "nel": {"Int": 12},
                    "d": {"Num": 0.01},
                    "E": {"Num": 1.0e11},
                    "rho": {"Num": 7800.0}
                }
            },
            {
                "id": 6,
                "kind": "fixed_support",
                "name": "CableFix",
                "pos": [300.0, 300.0],
                "params": {}
            },
            {
                "id": 7,
                "kind": "plate",
                "name": "Plate1",
                "pos": [700.0, 100.0],
                "params": {
                    "origin": {"Vec3": [0.0, 4.0, 0.0]},
                    "lx": {"Num": 1.0},
                    "ly": {"Num": 0.5},
                    "nx": {"Int": 10},
                    "ny": {"Int": 5},
                    "t": {"Num": 0.01},
                    "E": {"Num": 2.1e11},
                    "nu": {"Num": 0.3},
                    "rho": {"Num": 7800.0},
                    "bc_x0": {"Choice": "Fixed"},
                    "pressure": {"Num": 100.0}
                }
            }
        ],
        "connections": [
            {"a": {"comp": 4, "interface": "to"}, "b": {"comp": 3, "interface": "end A"}},
            {"a": {"comp": 6, "interface": "to"}, "b": {"comp": 5, "interface": "end A"}}
        ],
        "study": study_json,
        "next_id": 8,
        "format": 0
    });

    let mut p: Project = serde_json::from_str(&serde_json::to_string(&raw).unwrap()).unwrap();
    assert_eq!(p.format, 0);

    let log = migrate(&mut p);
    assert!(!log.is_empty());
    assert_eq!(p.format, FORMAT);
    assert!(FORMAT >= 4);

    for retired in ["solid", "thermal_solid", "beam", "cable", "plate", "ac_cutout"] {
        assert!(p.components.iter().all(|c| c.kind != retired), "retired component kind '{retired}' still present");
    }

    assert_eq!(p.comp(1).unwrap().kind, "fe_solid");
    assert_eq!(p.comp(2).unwrap().kind, "fe_solid");
    assert_eq!(p.comp(2).unwrap().params.get("cp"), Some(&Value::Num(450.0)));
    assert_eq!(p.comp(3).unwrap().kind, "fe_line");
    assert_eq!(p.comp(5).unwrap().kind, "fe_line");
    assert_eq!(p.comp(7).unwrap().kind, "fe_shell");

    for id in [1u32, 2, 3, 5, 7] {
        let c = p.comp(id).unwrap();
        assert!(c.geom.is_some(), "component {id} missing GeometryAsset binding");
        assert!(c.legacy_fe.is_none(), "component {id} still has legacy_fe");
    }

    // Preserved explicit connections + promoted BC connections
    let has_conn = |cid: u32, iface: &str, peer_kind: &str| {
        p.connections.iter().any(|cn| {
            (cn.a.comp == cid && cn.a.interface == iface && p.comp(cn.b.comp).is_some_and(|x| x.kind == peer_kind))
                || (cn.b.comp == cid
                    && cn.b.interface == iface
                    && p.comp(cn.a.comp).is_some_and(|x| x.kind == peer_kind))
        })
    };
    assert!(has_conn(1, "face x0", "fixed_support"));
    assert!(has_conn(1, "face x1", "force"));
    assert!(has_conn(2, "face x0", "temperature_bc"));
    assert!(has_conn(2, "face x1", "heat_flux_bc"));
    assert!(has_conn(2, "volume", "heat_source"));
    assert!(has_conn(3, "end A", "fixed_support"));
    assert!(has_conn(3, "end B", "force"));
    assert!(has_conn(5, "end A", "fixed_support"));
    assert!(has_conn(7, "edge x0", "fixed_support"));
    assert!(has_conn(7, "surface", "pressure"));

    // Assert actual migrated geometry coordinates, dimensions, and volumes
    let env = empty_env();
    for (cid, exp_vol, exp_ctr) in
        [(1u32, 1.0 * 0.1 * 0.1, [0.5, 0.05, 0.05]), (2u32, 1.0 * 0.1 * 0.1, [0.5, 1.05, 0.05])]
    {
        let aid = p.comp(cid).unwrap().geom.as_ref().unwrap().asset_id;
        let prev = eval_preview(p.geometry(aid).unwrap(), &env, None).unwrap();
        measure(&format!("migrated_solid_volume_comp{cid}_m3"), prev.props.volume, exp_vol);
        measure(
            &format!("migrated_solid_centroid_error_comp{cid}_m"),
            (0..3).map(|k| (prev.props.centroid[k] - exp_ctr[k]).abs()).fold(0.0, f64::max),
            0.0,
        );
        assert!(rel(prev.props.volume, exp_vol) < 1e-9, "comp {cid} vol {} vs {exp_vol}", prev.props.volume);
        for k in 0..3 {
            assert!(
                (prev.props.centroid[k] - exp_ctr[k]).abs() < 1e-9,
                "comp {cid} ctr[{k}] {} vs {}",
                prev.props.centroid[k],
                exp_ctr[k]
            );
        }
    }
    let plate_aid = p.comp(7).unwrap().geom.as_ref().unwrap().asset_id;
    let plate_prev = eval_preview(p.geometry(plate_aid).unwrap(), &env, None).unwrap();
    measure("migrated_plate_area_m2", plate_prev.props.area, 0.5);
    assert!(rel(plate_prev.props.area, 0.5) < 1e-9, "Plate1 area {} vs 0.5", plate_prev.props.area);
    let (plo, phi) = preview_bounds(&plate_prev.verts);
    assert!((plo[0] - 0.0).abs() < 1e-6 && (phi[0] - 1.0).abs() < 1e-6);
    assert!((plo[1] - 4.0).abs() < 1e-6 && (phi[1] - 4.5).abs() < 1e-6);

    for (cid, exp_y) in [(3u32, 2.0), (5u32, 3.0)] {
        let aid = p.comp(cid).unwrap().geom.as_ref().unwrap().asset_id;
        let prev = eval_preview(p.geometry(aid).unwrap(), &env, None).unwrap();
        let (llo, lhi) = preview_bounds(&prev.edge_pts);
        assert!((llo[0] - 0.0).abs() < 1e-6 && (lhi[0] - 1.0).abs() < 1e-6);
        assert!((llo[1] - exp_y).abs() < 1e-6 && (lhi[1] - exp_y).abs() < 1e-6);
    }

    // Idempotence: second migrate produces empty log and leaves Project identical
    let snapshot = p.clone();
    let log2 = migrate(&mut p);
    assert!(log2.is_empty(), "second migrate must be a no-op, got: {log2:?}");
    assert_eq!(p, snapshot, "second migrate changed Project");

    // JSON save/load round-trip
    let json_text = serde_json::to_string(&p).unwrap();
    let roundtrip: Project = serde_json::from_str(&json_text).unwrap();
    assert_eq!(roundtrip, p, "JSON round-trip mismatch");

    assert_no_validation_errors("Format 0 migration", &p);
}

#[test]
fn geom_migrate_v2_fe_body_peri_nozzle() {
    let study = Study { kind: StudyKind::Transient, gravity: [0.0; 3], ..Study::default() };
    let study_json = serde_json::to_value(&study).unwrap();

    let legacy_fe = FePart {
        dim: PartDim::Solid,
        features: vec![Feature {
            op: BoolOp::Union,
            shape: Shape::Box { center: [0.1, 0.1, 0.1], size: [0.2, 0.2, 0.2], rot: [0.0; 3] },
        }],
        plane: Plane::default(),
        areas: vec![Area {
            name: "face x0".into(),
            sel: vec![Selector::Plane { point: [0.0, 0.1, 0.1], normal: [1.0, 0.0, 0.0], tol: 1e-4 }],
            surface_only: true,
        }],
    };
    let nozzle_wall_json = bell_geom(&BellSpec::default()).unwrap().to_json();

    let raw = json!({
        "name": "LegacyFormat2Parts",
        "components": [
            {
                "id": 1,
                "kind": "fe_solid",
                "name": "FeBox",
                "pos": [100.0, 100.0],
                "params": {
                    "physics": {"Choice": "Elastic (corotational / ANCF)"},
                    "element": {"Choice": "Tetra 4 (corotational)"},
                    "size": {"Num": 0.05},
                    "min_size": {"Num": 0.05},
                    "growth": {"Num": 1.3},
                    "E": {"Num": 2.1e11},
                    "nu": {"Num": 0.3},
                    "rho": {"Num": 7800.0}
                },
                "fe": serde_json::to_value(&legacy_fe).unwrap()
            },
            {
                "id": 2,
                "kind": "fixed_support",
                "name": "FeFix",
                "pos": [0.0, 100.0],
                "params": {}
            },
            {
                "id": 3,
                "kind": "body",
                "name": "RigidBox",
                "pos": [100.0, 250.0],
                "params": {
                    "shape": {"Choice": "Box"},
                    "size": {"Vec3": [0.2, 0.2, 0.2]},
                    "mass_mode": {"Choice": "From density"},
                    "density": {"Num": 7800.0},
                    "pos": {"Vec3": [1.0, 0.0, 0.0]}
                }
            },
            {
                "id": 4,
                "kind": "peri_solid",
                "name": "PeriBar",
                "pos": [300.0, 100.0],
                "params": {
                    "shape": {"Choice": "Box"},
                    "size": {"Vec3": [0.6, 0.3, 0.3]},
                    "region_lo": {"Vec3": [-1.0, -1.0, -1.0]},
                    "region_hi": {"Vec3": [-0.15, 1.0, 1.0]},
                    "material": {"Choice": "Bond-based (ChMatterPeriBB)"},
                    "E": {"Num": 1.0e7},
                    "density": {"Num": 1000.0},
                    "spacing": {"Num": 0.05},
                    "horizon": {"Num": 0.15}
                }
            },
            {
                "id": 5,
                "kind": "fixed_support",
                "name": "PeriFix",
                "pos": [200.0, 100.0],
                "params": {}
            },
            {
                "id": 6,
                "kind": "gas_volume",
                "name": "Plenum",
                "pos": [100.0, 400.0],
                "params": {
                    "v": {"Num": 2.0e-3},
                    "p0": {"Num": 5.0e6},
                    "T0": {"Num": 3000.0},
                    "comp": {"Choice": "Mole fractions"},
                    "x": {"Text": "N2:1"}
                }
            },
            {
                "id": 7,
                "kind": "gas_rocket_nozzle",
                "name": "Nozzle",
                "pos": [300.0, 400.0],
                "params": {
                    "geom_src": {"Choice": SRC_GEOM},
                    "geom": {"Text": nozzle_wall_json},
                    "model": {"Choice": MODEL_Q1D},
                    "chem": {"Choice": CHEM_FROZEN},
                    "ncells": {"Int": 50},
                    "p0": {"Num": 101325.0},
                    "T0": {"Num": 300.0},
                    "comp": {"Choice": "Mole fractions"},
                    "x": {"Text": "N2:1"}
                }
            },
            {
                "id": 8,
                "kind": "gas_ambient",
                "name": "Ambient",
                "pos": [500.0, 400.0],
                "params": {
                    "p": {"Num": 101325.0},
                    "T": {"Func": {"Const": {"v": 300.0}}}
                }
            }
        ],
        "connections": [
            {"a": {"comp": 2, "interface": "to"}, "b": {"comp": 1, "interface": "face x0"}},
            {"a": {"comp": 5, "interface": "to"}, "b": {"comp": 4, "interface": "region"}},
            {"a": {"comp": 6, "interface": "b"}, "b": {"comp": 7, "interface": "in"}},
            {"a": {"comp": 7, "interface": "out"}, "b": {"comp": 8, "interface": "node"}}
        ],
        "study": study_json,
        "next_id": 9,
        "format": 2
    });

    let mut p: Project = serde_json::from_str(&serde_json::to_string(&raw).unwrap()).unwrap();
    assert_eq!(p.format, 2);
    assert!(p.comp(1).unwrap().legacy_fe.is_some());

    migrate(&mut p);
    assert_eq!(p.format, FORMAT);

    for id in [1u32, 3, 4, 7] {
        let c = p.comp(id).unwrap();
        assert!(c.geom.is_some(), "component {id} ({}) missing geom", c.kind);
        assert!(c.legacy_fe.is_none());
    }
    let noz = p.comp(7).unwrap();
    assert!(!noz.params.contains_key("geom"), "legacy geom JSON attr should be removed");
    assert_eq!(noz.geom.as_ref().unwrap().profile.as_deref(), Some("wall"));

    // Verify connections preserved and interfaces resolved
    assert!(p.interfaces(1).iter().any(|i| i.name == "face x0"));
    assert!(p.interfaces(3).iter().any(|i| i.name == "frame"));
    assert!(p.interfaces(4).iter().any(|i| i.name == "region"));
    assert_eq!(p.connections.len(), 4);

    // Assert migrated dimensions & volumes
    let env = empty_env();
    let fe_aid = p.comp(1).unwrap().geom.as_ref().unwrap().asset_id;
    let fe_prev = eval_preview(p.geometry(fe_aid).unwrap(), &env, None).unwrap();
    measure("migrated_fe_box_volume_m3", fe_prev.props.volume, 0.008);
    assert!(rel(fe_prev.props.volume, 0.008) < 1e-9, "FeBox vol {}", fe_prev.props.volume);
    measure(
        "migrated_fe_box_centroid_error_m",
        (0..3).map(|k| (fe_prev.props.centroid[k] - 0.1).abs()).fold(0.0, f64::max),
        0.0,
    );
    for k in 0..3 {
        assert!((fe_prev.props.centroid[k] - 0.1).abs() < 1e-6);
    }
    let body_aid = p.comp(3).unwrap().geom.as_ref().unwrap().asset_id;
    let body_prev = eval_preview(p.geometry(body_aid).unwrap(), &env, None).unwrap();
    measure("migrated_rigid_box_volume_m3", body_prev.props.volume, 0.008);
    assert!(rel(body_prev.props.volume, 0.008) < 1e-9, "RigidBox vol {}", body_prev.props.volume);
    let peri_aid = p.comp(4).unwrap().geom.as_ref().unwrap().asset_id;
    let peri_prev = eval_preview(p.geometry(peri_aid).unwrap(), &env, None).unwrap();
    measure("migrated_peri_bar_volume_m3", peri_prev.props.volume, 0.6 * 0.3 * 0.3);
    assert!(rel(peri_prev.props.volume, 0.6 * 0.3 * 0.3) < 1e-9, "PeriBar vol {}", peri_prev.props.volume);

    assert_no_validation_errors("Format 2 parts/nozzle migration", &p);
}

#[test]
fn geom_migrate_v2_acoustics_cutout_and_wall() {
    let study = Study {
        kind: StudyKind::Frequency,
        gravity: [0.0; 3],
        f_min: 50.0,
        f_max: 200.0,
        n_freq: 3,
        ..Study::default()
    };
    let study_json = serde_json::to_value(&study).unwrap();

    let raw = json!({
        "name": "LegacyFormat2Acoustics",
        "components": [
            {
                "id": 1,
                "kind": "ac_domain",
                "name": "Fluid",
                "pos": [300.0, 300.0],
                "params": {
                    "adim": {"Choice": "3D"},
                    "region": {"Choice": "Unbounded with FE near field (3D, hybrid FE–WB)"},
                    "radius": {"Num": 1.0},
                    "fe_core": {"Vec3": [0.56, 0.56, 0.56]},
                    "fe_h": {"Num": 0.05},
                    "fe_layers": {"Int": 4}
                }
            },
            {
                "id": 2,
                "kind": "ac_obstacle",
                "name": "Sphere",
                "pos": [100.0, 100.0],
                "params": {
                    "shape": {"Choice": "Circle / sphere"},
                    "center": {"Vec3": [0.0, 0.0, 0.0]},
                    "radius": {"Num": 0.5},
                    "bc": {"Choice": "Rigid"}
                }
            },
            {
                "id": 3,
                "kind": "ac_cutout",
                "name": "Missing octant",
                "pos": [250.0, 100.0],
                "params": {
                    "center": {"Vec3": [0.3, 0.3, 0.3]},
                    "size": {"Vec3": [0.6, 0.6, 0.6]}
                }
            },
            {
                "id": 4,
                "kind": "ac_wall",
                "name": "WallPatch",
                "pos": [100.0, 0.0],
                "params": {
                    "face": {"Choice": "Surface"},
                    "bc": {"Choice": "Sound-soft (p = 0)"}
                }
            },
            {
                "id": 5,
                "kind": "ac_plane_wave",
                "name": "Wave",
                "pos": [400.0, 100.0],
                "params": {
                    "dir": {"Vec3": [-1.0, -1.0, -1.0]},
                    "amp": {"Num": 1.0}
                }
            },
            {
                "id": 6,
                "kind": "ac_mic",
                "name": "Mic",
                "pos": [550.0, 100.0],
                "params": {
                    "layout": {"Choice": "Single point"},
                    "pos": {"Vec3": [1.2, 1.2, 1.2]}
                }
            },
            {
                "id": 7,
                "kind": "wbm_acoustics",
                "name": "Acoustics",
                "pos": [600.0, 300.0],
                "params": {
                    "mode": {"Choice": "Acoustic model built on the map"},
                    "n_trunc": {"Num": 1.5}
                }
            },
            {
                "id": 8,
                "kind": "ac_obstacle",
                "name": "BoxObs",
                "pos": [100.0, 400.0],
                "params": {
                    "shape": {"Choice": "Rectangle / box"},
                    "center": {"Vec3": [2.0, 0.0, 0.0]},
                    "size": {"Vec3": [0.4, 0.2, 0.6]},
                    "bc": {"Choice": "Rigid"}
                }
            },
            {
                "id": 9,
                "kind": "ac_wall",
                "name": "BoxWallXMax",
                "pos": [100.0, 500.0],
                "params": {
                    "face": {"Choice": "x max"},
                    "bc": {"Choice": "Sound-soft (p = 0)"}
                }
            }
        ],
        "connections": [
            {"a": {"comp": 2, "interface": "domain"}, "b": {"comp": 1, "interface": "boundaries"}},
            {"a": {"comp": 3, "interface": "domain"}, "b": {"comp": 1, "interface": "boundaries"}},
            {"a": {"comp": 4, "interface": "domain"}, "b": {"comp": 2, "interface": "walls"}},
            {"a": {"comp": 5, "interface": "domain"}, "b": {"comp": 1, "interface": "boundaries"}},
            {"a": {"comp": 6, "interface": "domain"}, "b": {"comp": 1, "interface": "boundaries"}},
            {"a": {"comp": 7, "interface": "model"}, "b": {"comp": 1, "interface": "boundaries"}},
            {"a": {"comp": 8, "interface": "domain"}, "b": {"comp": 1, "interface": "boundaries"}},
            {"a": {"comp": 9, "interface": "domain"}, "b": {"comp": 8, "interface": "walls"}}
        ],
        "study": study_json,
        "next_id": 10,
        "format": 2
    });

    let mut p: Project = serde_json::from_str(&serde_json::to_string(&raw).unwrap()).unwrap();
    migrate(&mut p);

    assert_eq!(p.format, FORMAT);
    assert!(p.components.iter().all(|c| c.kind != "ac_cutout"), "ac_cutout must be removed");

    let obs = p.comp(2).unwrap();
    let aid = obs.geom.as_ref().expect("ac_obstacle must bind GeometryAsset").asset_id;
    let asset = p.geometry(aid).unwrap();
    assert_eq!(asset.features.len(), 2, "expected Sphere + folded Subtract Box");
    assert_eq!(asset.features[0].op, BoolOpOrMod::Union);
    assert_eq!(asset.features[1].op, BoolOpOrMod::Subtract);
    assert!(asset.interfaces.iter().any(|i| i.name == "Surface"), "ac_wall face promoted to GeomInterfaceDef");

    let env = empty_env();
    let obs_prev = eval_preview(asset, &env, None).unwrap();
    let exp_v_obs = (7.0 / 6.0) * PI * 0.5f64.powi(3);
    let v_tol = if obs_prev.used_occt { 1e-4 } else { 0.06 };
    assert!(
        rel(obs_prev.props.volume, exp_v_obs) < v_tol,
        "Sphere-cutout vol {} vs {exp_v_obs}",
        obs_prev.props.volume
    );

    let wall_wired = p.connections.iter().any(|cn| {
        (cn.a.comp == 4 && cn.b.comp == 2 && cn.b.interface == "Surface")
            || (cn.b.comp == 4 && cn.a.comp == 2 && cn.a.interface == "Surface")
    });
    assert!(wall_wired, "ac_wall should be rewired to ac_obstacle::Surface");

    // Valid ac_wall face choice ("x max") must produce GeomSelector::Plane at x = 2.2 (NOT GeomSelector::All)
    let box_aid = p.comp(8).unwrap().geom.as_ref().unwrap().asset_id;
    let box_asset = p.geometry(box_aid).unwrap();
    let xmax_iface =
        box_asset.interfaces.iter().find(|i| i.name == "x max").expect("BoxObs should have 'x max' interface");
    assert!(
        matches!(
            xmax_iface.selectors.as_slice(),
            [GeomSelector::Plane { point, normal, .. }]
                if (point[0] - 2.2).abs() < 1e-6 && (normal[0] - 1.0).abs() < 1e-6
        ),
        "expected GeomSelector::Plane at x=2.2 for 'x max', got {:?}",
        xmax_iface.selectors
    );
    let box_wall_wired = p.connections.iter().any(|cn| {
        (cn.a.comp == 9 && cn.b.comp == 8 && cn.b.interface == "x max")
            || (cn.b.comp == 9 && cn.a.comp == 8 && cn.a.interface == "x max")
    });
    assert!(box_wall_wired, "BoxWallXMax should be rewired to BoxObs::x max");

    assert_no_validation_errors("Format 2 acoustics migration", &p);
}

#[test]
fn geom_migrate_v2_missing_kinds_and_param_exprs() {
    let study = Study { kind: StudyKind::Transient, gravity: [0.0, 0.0, -9.81], ..Study::default() };
    let study_json = serde_json::to_value(&study).unwrap();

    // Includes floor, conveyor, particle_cloud, granular, cfd_domain, cfd_body, cfd_inlet, cfd_rotor,
    // vehicle_terrain (+ vehicle_wheeled), and Value::Param expressions on dimensions.
    let raw = json!({
        "name": "LegacyFormat2AllKindsAndParams",
        "components": [
            {
                "id": 1,
                "kind": "floor",
                "name": "Floor1",
                "pos": [0.0, 0.0],
                "params": {
                    "height": {"Param": "H_fl"},
                    "size": {"Param": "S_fl"}
                }
            },
            {
                "id": 2,
                "kind": "conveyor",
                "name": "Belt1",
                "pos": [150.0, 0.0],
                "params": {
                    "lx": {"Param": "L_conv"},
                    "ly": {"Num": 0.1},
                    "lz": {"Num": 0.6}
                }
            },
            {
                "id": 3,
                "kind": "particle_cloud",
                "name": "Cloud1",
                "pos": [300.0, 0.0],
                "params": {
                    "lo": {"Vec3": [-0.3, -0.2, 0.2]},
                    "hi": {"Vec3": [0.3, 0.2, 0.6]}
                }
            },
            {
                "id": 4,
                "kind": "granular",
                "name": "Gran1",
                "pos": [450.0, 0.0],
                "params": {
                    "lo": {"Vec3": [-0.4, -0.4, 0.0]},
                    "hi": {"Vec3": [0.4, 0.4, 0.5]}
                }
            },
            {
                "id": 5,
                "kind": "body",
                "name": "ParamBody",
                "pos": [600.0, 0.0],
                "params": {
                    "shape": {"Choice": "Box"},
                    "size": {"Param": "3*V+3; 0.5; 0.2"},
                    "pos": {"Vec3": [2.0, 0.0, 0.0]}
                }
            },
            {
                "id": 6,
                "kind": "cfd_domain",
                "name": "CfdDom",
                "pos": [0.0, 200.0],
                "params": {
                    "dim": {"Choice": "3D (D3Q19)"},
                    "center": {"Vec3": [0.0, 0.0, 0.0]},
                    "size": {"Param": "D_dom; 1.0; 1.0"},
                    "cells": {"Int": 64}
                }
            },
            {
                "id": 7,
                "kind": "cfd_body",
                "name": "CfdBox",
                "pos": [200.0, 150.0],
                "params": {
                    "shape": {"Choice": "Box / rectangle"},
                    "pos": {"Vec3": [0.0, 0.0, 0.0]},
                    "size": {"Vec3": [0.2, 0.1, 0.1]}
                }
            },
            {
                "id": 8,
                "kind": "cfd_inlet",
                "name": "CfdIn",
                "pos": [200.0, 250.0],
                "params": {
                    "face": {"Choice": "x min"},
                    "pos": {"Vec3": [0.0, 0.0, 0.0]},
                    "shape": {"Choice": "Circle"},
                    "diameter": {"Param": "D_in"}
                }
            },
            {
                "id": 9,
                "kind": "cfd_rotor",
                "name": "CfdRotor",
                "pos": [200.0, 350.0],
                "params": {
                    "blades": {"Int": 2},
                    "diameter": {"Num": 0.25}
                }
            },
            {
                "id": 10,
                "kind": "vehicle_wheeled",
                "name": "Car",
                "pos": [0.0, 450.0],
                "params": {}
            },
            {
                "id": 11,
                "kind": "vehicle_terrain",
                "name": "Road",
                "pos": [200.0, 450.0],
                "params": {
                    "type": {"Choice": "Rigid box patch"},
                    "length": {"Param": "L_road"},
                    "width": {"Num": 20.0},
                    "height": {"Num": 0.0}
                }
            }
        ],
        "connections": [
            {"a": {"comp": 7, "interface": "domain"}, "b": {"comp": 6, "interface": "objects"}},
            {"a": {"comp": 8, "interface": "domain"}, "b": {"comp": 6, "interface": "objects"}},
            {"a": {"comp": 9, "interface": "domain"}, "b": {"comp": 6, "interface": "objects"}},
            {"a": {"comp": 11, "interface": "vehicle"}, "b": {"comp": 10, "interface": "systems"}}
        ],
        "cases": {
            "cases": [{"name": "Case 1", "active": true}],
            "params": [
                {"name": "V", "unit": "m", "description": "", "values": [0.5]},
                {"name": "H_fl", "unit": "m", "description": "", "values": [0.2]},
                {"name": "S_fl", "unit": "m", "description": "", "values": [10.0]},
                {"name": "L_conv", "unit": "m", "description": "", "values": [4.0]},
                {"name": "D_dom", "unit": "m", "description": "", "values": [3.0]},
                {"name": "D_in", "unit": "m", "description": "", "values": [0.4]},
                {"name": "L_road", "unit": "m", "description": "", "values": [120.0]}
            ]
        },
        "study": study_json,
        "next_id": 12,
        "format": 2
    });

    let mut p: Project = serde_json::from_str(&serde_json::to_string(&raw).unwrap()).unwrap();
    let log = migrate(&mut p);
    assert_eq!(p.format, FORMAT);

    // Every geometry-bearing kind receives a GeometryAsset; cfd_rotor remains valid (optional geom)
    for id in [1u32, 2, 3, 4, 5, 6, 7, 8, 11] {
        assert!(
            p.comp(id).unwrap().geom.is_some(),
            "component {id} ({}) missing GeometryAsset after migration",
            p.comp(id).unwrap().kind
        );
    }
    assert_eq!(p.comp(9).unwrap().kind, "cfd_rotor");

    // cfd_inlet rewired to cfd_domain::face x0
    let inlet_wired = p.connections.iter().any(|cn| {
        (cn.a.comp == 8 && cn.b.comp == 6 && cn.b.interface == "face x0")
            || (cn.b.comp == 8 && cn.a.comp == 6 && cn.a.interface == "face x0")
    });
    assert!(inlet_wired, "cfd_inlet should be rewired to cfd_domain::face x0");

    // Verify ParamNum::Expr is preserved (not overwritten by defaults) and evaluates accurately
    let env = case_env(&p.cases, 0);

    let body_aid = p.comp(5).unwrap().geom.as_ref().unwrap().asset_id;
    let body_asset = p.geometry(body_aid).unwrap();
    match &body_asset.features[0].shape {
        GeomOp::Box { size, .. } => {
            assert_eq!(size[0], ParamNum::Expr("3*V+3".into()), "ParamBody expression dropped");
        }
        other => panic!("expected Box, got {other:?}"),
    }
    let body_prev = eval_preview(body_asset, &env, None).unwrap();
    let exp_body_v = 4.5 * 0.5 * 0.2;
    measure("migrated_param_body_volume_m3", body_prev.props.volume, exp_body_v);
    assert!(rel(body_prev.props.volume, exp_body_v) < 1e-9, "ParamBody vol {} vs {exp_body_v}", body_prev.props.volume);

    let floor_aid = p.comp(1).unwrap().geom.as_ref().unwrap().asset_id;
    let floor_prev = eval_preview(p.geometry(floor_aid).unwrap(), &env, None).unwrap();
    let exp_floor_v = 20.0 * 20.0 * 0.2; // (2 * S_fl)^2 * 0.2
    let f_tol = if floor_prev.used_occt { 1e-4 } else { 0.08 };
    assert!(
        rel(floor_prev.props.volume, exp_floor_v) < f_tol,
        "Floor1 vol {} vs {exp_floor_v}",
        floor_prev.props.volume
    );

    let conv_aid = p.comp(2).unwrap().geom.as_ref().unwrap().asset_id;
    let conv_asset = p.geometry(conv_aid).unwrap();
    match &conv_asset.features[0].shape {
        GeomOp::Box { size, .. } => assert!(matches!(size[0], ParamNum::Expr(_)), "Belt1 lx expression dropped"),
        other => panic!("expected Box, got {other:?}"),
    }
    let conv_prev = eval_preview(conv_asset, &env, None).unwrap();
    measure("migrated_conveyor_volume_m3", conv_prev.props.volume, 4.0 * 0.1 * 0.6);
    assert!(rel(conv_prev.props.volume, 4.0 * 0.1 * 0.6) < 1e-9, "Belt1 vol {}", conv_prev.props.volume);

    let cloud_aid = p.comp(3).unwrap().geom.as_ref().unwrap().asset_id;
    let cloud_prev = eval_preview(p.geometry(cloud_aid).unwrap(), &env, None).unwrap();
    measure("migrated_particle_cloud_volume_m3", cloud_prev.props.volume, 0.6 * 0.4 * 0.4);
    assert!(rel(cloud_prev.props.volume, 0.6 * 0.4 * 0.4) < 1e-9, "Cloud1 vol {}", cloud_prev.props.volume);

    let gran_aid = p.comp(4).unwrap().geom.as_ref().unwrap().asset_id;
    let gran_prev = eval_preview(p.geometry(gran_aid).unwrap(), &env, None).unwrap();
    measure("migrated_granular_volume_m3", gran_prev.props.volume, 0.8 * 0.8 * 0.5);
    assert!(rel(gran_prev.props.volume, 0.8 * 0.8 * 0.5) < 1e-9, "Gran1 vol {}", gran_prev.props.volume);

    let dom_aid = p.comp(6).unwrap().geom.as_ref().unwrap().asset_id;
    let dom_prev = eval_preview(p.geometry(dom_aid).unwrap(), &env, None).unwrap();
    measure("migrated_cfd_domain_volume_m3", dom_prev.props.volume, 3.0 * 1.0 * 1.0);
    assert!(rel(dom_prev.props.volume, 3.0 * 1.0 * 1.0) < 1e-9, "CfdDom vol {}", dom_prev.props.volume);

    let cfd_body_aid = p.comp(7).unwrap().geom.as_ref().unwrap().asset_id;
    let cfd_body_prev = eval_preview(p.geometry(cfd_body_aid).unwrap(), &env, None).unwrap();
    measure("migrated_cfd_body_volume_m3", cfd_body_prev.props.volume, 0.2 * 0.1 * 0.1);
    assert!(rel(cfd_body_prev.props.volume, 0.2 * 0.1 * 0.1) < 1e-9, "CfdBox vol {}", cfd_body_prev.props.volume);

    let inlet_aid = p.comp(8).unwrap().geom.as_ref().unwrap().asset_id;
    let inlet_asset = p.geometry(inlet_aid).unwrap();
    assert_eq!(inlet_asset.dim, GeomDim::D2);
    match &inlet_asset.features[0].shape {
        GeomOp::Circle { radius, .. } => {
            assert!(matches!(radius, ParamNum::Expr(_)), "CfdIn diameter expression dropped")
        }
        other => panic!("expected Circle, got {other:?}"),
    }
    let inlet_prev = eval_preview(inlet_asset, &env, None).unwrap();
    measure("migrated_cfd_inlet_area_m2", inlet_prev.props.area, PI * 0.2 * 0.2);
    // Without the exact kernel the circle is a polygon: the observed deficit of 1.138 % is that of 24 sides,
    // 1 - sin(2 pi / 24) / (2 pi / 24) = 1.1383 %, so the area is (24 / 2) r^2 sin(2 pi / 24) to rounding.
    let inlet_tol = if inlet_prev.used_occt { 1e-4 } else { 1e-6 };
    let inlet_ref = if inlet_prev.used_occt { PI * 0.2 * 0.2 } else { 12.0 * 0.2 * 0.2 * (2.0 * PI / 24.0).sin() };
    assert!(rel(inlet_prev.props.area, inlet_ref) < inlet_tol, "CfdIn area {}", inlet_prev.props.area);

    let road_aid = p.comp(11).unwrap().geom.as_ref().unwrap().asset_id;
    let road_prev = eval_preview(p.geometry(road_aid).unwrap(), &env, None).unwrap();
    let r_tol = if road_prev.used_occt { 1e-4 } else { 0.08 };
    assert!(rel(road_prev.props.volume, 120.0 * 20.0 * 0.2) < r_tol, "Road vol {}", road_prev.props.volume);

    // Idempotence + JSON file save/load round-trip
    let snapshot = p.clone();
    assert!(migrate(&mut p).is_empty(), "second migrate should emit no log ({log:?})");
    assert_eq!(p, snapshot);

    let tmp_path = std::env::temp_dir().join(format!("omp_migrate_v3_roundtrip_{}.json", std::process::id()));
    omp::run::save_file(&tmp_path, &p, None).unwrap();
    let (loaded, _) = omp::run::load_file(&tmp_path).unwrap();
    let _ = std::fs::remove_file(&tmp_path);
    assert_eq!(loaded, p);

    assert_no_validation_errors("Format 2 missing kinds & params migration", &p);
}

#[test]
fn geom_migrate_v2_subfile_read_and_import() {
    let legacy_fe = FePart {
        dim: PartDim::Solid,
        features: vec![Feature {
            op: BoolOp::Union,
            shape: Shape::Box { center: [0.15, 0.1, 0.05], size: [0.3, 0.2, 0.1], rot: [0.0; 3] },
        }],
        plane: Plane::default(),
        areas: vec![Area {
            name: "face x0".into(),
            sel: vec![Selector::Plane { point: [0.0, 0.1, 0.05], normal: [1.0, 0.0, 0.0], tol: 1e-4 }],
            surface_only: true,
        }],
    };

    let raw_subfile = json!({
        "format": "omp-subassembly-1",
        "model_format": 2,
        "main": "LegacyBlockSub",
        "defs": [
            {
                "name": "LegacyBlockSub",
                "description": "",
                "components": [
                    {
                        "id": 1,
                        "kind": "fe_solid",
                        "name": "FePart",
                        "pos": [100.0, 100.0],
                        "params": {
                            "physics": {"Choice": "Elastic (corotational / ANCF)"},
                            "element": {"Choice": "Tetra 4 (corotational)"},
                            "size": {"Num": 0.05},
                            "min_size": {"Num": 0.05},
                            "growth": {"Num": 1.3},
                            "E": {"Num": 2.1e11},
                            "nu": {"Num": 0.3},
                            "rho": {"Num": 7800.0}
                        },
                        "fe": serde_json::to_value(&legacy_fe).unwrap()
                    },
                    {
                        "id": 2,
                        "kind": "fixed_support",
                        "name": "Fix",
                        "pos": [0.0, 100.0],
                        "params": {}
                    }
                ],
                "connections": [
                    {"a": {"comp": 2, "interface": "to"}, "b": {"comp": 1, "interface": "face x0"}}
                ],
                "notes": [],
                "next_id": 3,
                "ports": [],
                "params": []
            }
        ],
        "case_params": []
    });

    // 1. SubFile migration on subassembly::read_file
    let sub_path = std::env::temp_dir().join(format!("omp_legacy_v2_sub_{}.ompsub.json", std::process::id()));
    std::fs::write(&sub_path, serde_json::to_string_pretty(&raw_subfile).unwrap()).unwrap();
    let sf_read = sub::read_file(&sub_path).unwrap();
    let _ = std::fs::remove_file(&sub_path);

    assert_eq!(sf_read.model_format, FORMAT, "read_file must upgrade SubFile.model_format");
    assert_eq!(sf_read.geometries.len(), 1, "read_file must migrate legacy_fe into SubFile.geometries");
    let c_read = &sf_read.defs[0].components[0];
    assert!(c_read.geom.is_some(), "read_file must bind GeometryAsset");
    assert!(c_read.legacy_fe.is_none(), "read_file must clear legacy_fe");
    let prev_read = eval_preview(&sf_read.geometries[0], &empty_env(), None).unwrap();
    assert!(rel(prev_read.props.volume, 0.3 * 0.2 * 0.1) < 0.05);

    // 2. Direct SubFile migration on subassembly::import
    let sf_unmigrated: sub::SubFile = serde_json::from_value(raw_subfile).unwrap();
    assert_eq!(sf_unmigrated.model_format, 2);
    assert!(sf_unmigrated.geometries.is_empty());

    let mut dst = Project::default();
    let imported_name = sub::import(&mut dst, sf_unmigrated).unwrap();
    assert_eq!(imported_name, "LegacyBlockSub");
    assert_eq!(dst.geometries.len(), 1, "import must migrate and bundle GeometryAsset");
    let def = dst.subs.iter().find(|d| d.name == "LegacyBlockSub").unwrap();
    let fe_c = def.components.iter().find(|c| c.id == 1).unwrap();
    assert!(fe_c.geom.is_some());
    assert!(fe_c.legacy_fe.is_none());
    sub::add_instance(&mut dst, &imported_name, [100.0, 100.0], None).unwrap();
    assert_no_validation_errors("SubFile import migration", &dst);
}
