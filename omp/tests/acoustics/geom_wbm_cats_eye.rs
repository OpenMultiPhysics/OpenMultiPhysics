//! Cat's eye scattering (cf. B. Bergen, "Wave based modelling techniques for unbounded acoustic problems", PhD thesis, KU Leuven, 2010, sec. 4.3.4) via a Step 1 boolean `GeometryAsset`:
//! Rigid sphere of radius 0.5 m centered at the origin minus octant box [0, 0.6]^3
//! (`Sphere` + `Subtract Box`), bound directly to `ac_obstacle` with zero `ac_cutout` components,
//! coupled to an unbounded 3D hybrid FE–WB `ac_domain` (truncation radius 1.0 m, FE core
//! half-extent 0.56 m, h = 0.05 m, 4 layers), incident plane wave along (-1, -1, -1), and
//! probes at (1.2, 1.2, 1.2) and (-1.2, -1.2, -1.2) over 20..400 Hz (6 frequencies).
//!
//! Reference: Bergen 2010, sec. 4.3.4, and `wbm::examples` (`cats_eye`), compared at all 6 frequencies within
//! 0.05 dB (solver tolerance from parallel sparse/WBM summation order, matching
//! `map_built_wbm_models_match_the_originals`).

use crate::common::*;
use omp::fe::Plane;
use omp::geom::{BoolOpOrMod, GeomDim, GeomFeature, GeomOp, GeometryAsset, ParamNum, v3_num};
use omp::validate::validate;

#[test]
fn geom_wbm_cats_eye() {
    let mut bld = B::new("Cat's eye (GeometryAsset)", "");

    let aid = bld.add_geom(GeometryAsset {
        id: 1,
        name: "CatsEyeSphere".into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: vec![
            GeomFeature {
                id: 1,
                name: "Sphere".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Sphere {
                    center: v3_num([0.0; 3]),
                    radius: ParamNum::Num(0.5),
                },
            },
            GeomFeature {
                id: 2,
                name: "OctantCut".into(),
                enabled: true,
                op: BoolOpOrMod::Subtract,
                region: None,
                shape: GeomOp::Box {
                    center: v3_num([0.3, 0.3, 0.3]),
                    size: v3_num([0.6, 0.6, 0.6]),
                    rot_deg: v3_num([0.0; 3]),
                },
            },
        ],
        regions: Vec::new(),
        interfaces: Vec::new(),
        mesh_spec: None,
        node_overrides: Vec::new(),
        next_feature_id: 0,
        cad_link: None,
        external_script: None,
    });

    let dom = bld.add(
        "ac_domain",
        "Fluid",
        380.0,
        320.0,
        &[
            ("adim", ch("3D")),
            ("region", ch("Unbounded with FE near field (3D, hybrid FE–WB)")),
            ("radius", n(1.0)),
            ("fe_core", v3(0.56, 0.56, 0.56)),
            ("fe_h", n(0.05)),
            ("fe_layers", i(4)),
        ],
    );
    let obs = bld.add("ac_obstacle", "CatsEye", 120.0, 130.0, &[("bc", ch("Rigid"))]);
    bld.bind_geom(obs, aid);

    let wave = bld.add("ac_plane_wave", "Plane wave", 320.0, 130.0, &[("dir", v3(-1.0, -1.0, -1.0)), ("amp", n(1.0))]);
    let mic = bld.add(
        "ac_mic",
        "Microphones",
        520.0,
        130.0,
        &[
            ("layout", ch("Point list")),
            ("points", Value::Text("1.2 1.2 1.2; -1.2 -1.2 -1.2".into())),
        ],
    );
    let ac = bld.add(
        "wbm_acoustics",
        "Acoustics",
        640.0,
        320.0,
        &[
            ("mode", ch("Acoustic model built on the map")),
            ("n_trunc", n(1.5)),
        ],
    );

    bld.con(obs, "domain", dom, "boundaries");
    bld.con(wave, "domain", dom, "boundaries");
    bld.con(mic, "domain", dom, "boundaries");
    bld.con(ac, "model", dom, "boundaries");

    let mut p = bld.p;
    p.study.kind = StudyKind::Frequency;
    p.study.gravity = [0.0; 3];
    p.study.f_min = 20.0;
    p.study.f_max = 400.0;
    p.study.n_freq = 6;
    p.study.freq_log = false;

    assert!(
        p.components.iter().all(|c| c.kind != "ac_cutout"),
        "GeometryAsset cats_eye must have zero ac_cutout components"
    );
    let issues = validate(&p);
    let errs: Vec<String> = issues.iter().filter(|x| x.error).map(|x| x.text(&p)).collect();
    assert!(errs.is_empty(), "validation errors: {errs:#?}");

    let res = run(&p, 0);
    let ref_res = run(&omp::demos::wbm::wbm_demo("cats_eye"), 0);

    let spl_of = |r: &CaseResult| -> Vec<(String, Vec<f64>)> {
        r.spectra
            .iter()
            .filter(|s| s.name.starts_with("SPL"))
            .map(|s| (s.name.clone(), s.data.clone()))
            .collect()
    };
    let got = spl_of(&res);
    let expected = spl_of(&ref_res);
    assert_eq!(got.len(), 2, "expected 2 microphone SPL spectra");
    assert_eq!(got.len(), expected.len());

    // Bergen 2010, sec. 4.3.4 / wbm::examples::cats_eye SPL tolerance (0.05 dB for parallel WBM summation)
    let tol_db = 0.05;
    for (g, e) in got.iter().zip(&expected) {
        assert_eq!(g.0, e.0);
        assert_eq!(g.1.len(), e.1.len());
        for (k, (u, v)) in g.1.iter().zip(&e.1).enumerate() {
            assert!(
                (u - v).abs() <= tol_db,
                "{} freq[{k}]: got {u:.4} dB vs reference {v:.4} dB",
                g.0
            );
        }
    }
}
