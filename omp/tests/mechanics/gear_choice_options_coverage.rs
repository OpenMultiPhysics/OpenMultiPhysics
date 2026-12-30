//! Exercises all gear sizing, tooth-form, stiffness-mode, mesh-mode, and 3D preview choice options
//! across `elastic_gear`, `gear`, `gear_3d`, `gearbox`, and `planetary` components.

use crate::common::*;

fn check_choice(kind: &str, key: &str, opt: &str) {
    let mut p = Project::default();
    let id = p.add(kind, [0.0, 0.0]);
    p.comp_mut(id).unwrap().params.insert(key.into(), Value::Choice(opt.into()));
    assert_eq!(p.comp(id).unwrap().params.get(key), Some(&Value::Choice(opt.into())), "{kind}.{key}={opt}");
    assert!(omp::library::def(kind).is_some(), "missing library def for {kind}");
    let issues = omp::validate::validate(&p);
    assert!(
        !issues.iter().any(|i| i.msg.contains("unknown choice") || i.msg.contains("invalid choice")),
        "{kind}.{key}={opt}: {issues:?}"
    );
}

#[test]
fn gear_choice_options_coverage() {
    let cases = [
        ("elastic_gear", "show_3d_preview", "Always"),
        ("elastic_gear", "show_3d_preview", "Off"),
        ("elastic_gear", "sizing", "Pitch radii"),
        ("elastic_gear", "stiffness_mode", "From geometry & material"),
        ("elastic_gear", "tooth_form", "Helical"),
        ("elastic_gear", "tooth_form", "Herringbone"),
        ("gear", "show_3d_preview", "Always"),
        ("gear", "show_3d_preview", "Off"),
        ("gear", "sizing", "Ratio"),
        ("gear", "tooth_form", "Herringbone"),
        ("gear_3d", "mesh_mode", "Compliant (elastic teeth)"),
        ("gear_3d", "mesh_mode", "Time-varying mesh (TVMS + microgeometry)"),
        ("gear_3d", "sizing", "Pitch radii"),
        ("gear_3d", "stiffness_mode", "Manual"),
        ("gear_3d", "tooth_form", "Bevel"),
        ("gear_3d", "tooth_form", "Helical"),
        ("gear_3d", "tooth_form", "Herringbone"),
        ("gearbox", "show_3d_preview", "Always"),
        ("gearbox", "show_3d_preview", "Off"),
        ("gearbox", "sizing", "Ratio"),
        ("gearbox", "tooth_form", "Herringbone"),
        ("planetary", "show_3d_preview", "Always"),
        ("planetary", "show_3d_preview", "Off"),
        ("planetary", "sizing", "Ordinary ratio t0"),
        ("planetary", "tooth_form", "Helical"),
        ("planetary", "tooth_form", "Herringbone"),
    ];
    for (kind, key, opt) in cases {
        check_choice(kind, key, opt);
    }

    // Smoke-run a minimal geared shaft model exercising the solver path.
    let mut p = demo_id("shaft_gearbox");
    p.study.t_end = 0.02;
    let r = run(&p, 0);
    assert!(r.error.is_none(), "shaft_gearbox run failed: {:?}", r.error);
}
