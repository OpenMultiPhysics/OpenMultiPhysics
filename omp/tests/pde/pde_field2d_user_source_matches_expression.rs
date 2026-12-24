//! `pde_field_2d` source from a user-code module (attributes `f_module`, `f_params`; `usercode::SourceHook`, entry `omp_source`):
//! steady heat conduction on the unit square (k = 1 W/(m K), all four sides held at 0 K) with the Gaussian source
//! S = q0 exp(-r^2 / (2 sigma^2)), q0 = 10 W/m^3, sigma = 0.5 m, centred at the origin, once as the expression `f` and once as the
//! built-in module `builtin:physics` (`omp_init` parameters [1, 0, 0.4, q0, sigma]; that module is a Gaussian source in WAT).
//!
//! Expected: both runs solve the same discrete problem, so the probe temperature agrees to 1e-6 relative (the module has its
//! own exp); the value is positive and below that of the uniform source q0 = 10 W/m^3 (the Gaussian is nowhere larger),
//! T = 0.0737 q0 L^2 / k = 0.737 K at the centre. A module without `omp_source` and a module that does not exist are model
//! errors (the message names `f_module`).

use crate::common::run_case;
use omp::model::{Project, StudyKind, Value};
use std::sync::atomic::AtomicBool;

fn model(user: Option<(&str, &str)>) -> Project {
    let mut b = omp::demos::B::new("user source", "");
    let mut params: Vec<(&str, Value)> = vec![
        ("shape", omp::demos::ch("Rectangle")),
        ("lx", omp::demos::n(1.0)),
        ("ly", omp::demos::n(1.0)),
        ("element", omp::demos::ch("P2 (Tri6)")),
        ("h", omp::demos::n(0.05)),
        ("physics", omp::demos::ch("Heat conduction")),
        ("c", Value::Text("1".into())),
        ("probe", omp::demos::v3(0.5, 0.5, 0.0)),
    ];
    for (bc, val) in
        [("bc_left", "left_val"), ("bc_right", "right_val"), ("bc_bottom", "bottom_val"), ("bc_top", "top_val")]
    {
        params.push((bc, omp::demos::ch("Dirichlet")));
        params.push((val, Value::Text("0".into())));
    }
    match user {
        None => params.push(("f", Value::Text("10*exp(-(x*x+y*y)/(2*0.25))".into()))),
        Some((module, par)) => {
            params.push(("f_module", Value::Text(module.into())));
            params.push(("f_params", Value::Text(par.into())));
        }
    }
    b.add("pde_field_2d", "Plate", 300.0, 200.0, &params);
    b.p.study.kind = StudyKind::Static;
    b.p
}

fn probe(p: &Project) -> Result<f64, String> {
    let r = run_case(p, 0, &AtomicBool::new(false), &mut |_| {});
    if let Some(e) = r.error {
        return Err(e);
    }
    let k = r.channels.iter().position(|c| c.comp == "Plate" && c.name == "T probe").expect("T probe");
    Ok(*r.data[k].last().unwrap())
}

#[test]
fn user_source_module_matches_the_expression() {
    let expr = probe(&model(None)).unwrap();
    let wasm = probe(&model(Some(("builtin:physics", "1, 0, 0.4, 10, 0.5")))).unwrap();
    assert!(((wasm - expr) / expr).abs() < 1e-6, "module {wasm} vs expression {expr}");
    assert!(expr > 0.0 && expr < 0.737, "probe {expr}");
    // a module without omp_source (the PI controller) and a missing file are reported by the model check
    for (bad, par) in [("builtin:pi", "1, 0, -1, 1"), ("no_such_module.wasm", "")] {
        let issues = omp::validate::validate(&model(Some((bad, par))));
        assert!(issues.iter().any(|i| i.error && i.msg.contains("f_module")), "{bad}: {issues:?}");
        assert!(probe(&model(Some((bad, par)))).is_err(), "{bad} must not run");
    }
}
