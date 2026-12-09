//! The static-equilibrium audit rebuilds the applied force vector of a force component from its channel magnitude and its `dir`
//! attribute. `dir` may be a literal vector or three expressions over case parameters ("0; 0; -f"); both must give the
//! same balance with the support reaction (sum of applied and reaction forces = 0), including the sign of the direction.

use crate::common::*;
use omp::audit::{audit_case, AuditStatus};
use omp::model::{Case, CaseParam};

/// Clamped Euler beam, static, tip load of 750 N with the given `dir` attribute.
fn cantilever(dir: Value) -> Project {
    let mut b = B::new("audit dir", "static cantilever for the force-balance audit");
    let beam = b.add(
        "fe_line",
        "Beam",
        320.0,
        200.0,
        &[
            ("element", ch("Euler beam")),
            ("section", ch("Rectangular")),
            ("wy", n(0.040)),
            ("wz", n(0.050)),
            ("E", n(2.0e11)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("beta", n(0.0)),
            ("gravity", Value::Bool(false)),
        ],
    );
    b.set_geom(beam, line_asset(vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![], 0.25));
    b.fix(beam, "end A", 120.0, 200.0);
    let load = b.add("force", "TipLoad", 520.0, 200.0, &[("dir", dir)]);
    b.con(load, "to", beam, "end B");
    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![CaseParam { name: "f".into(), unit: "N".into(), description: "tip load".into(), values: vec![750.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}

fn equilibrium(p: &Project) -> (AuditStatus, f64) {
    let r = run(p, 0);
    let a = audit_case(p, &r);
    let c = a
        .checks
        .iter()
        .find(|c| c.name == "Static force equilibrium")
        .unwrap_or_else(|| panic!("no static equilibrium check in {:?}", a.checks.iter().map(|c| &c.name).collect::<Vec<_>>()));
    (c.status, c.residual.unwrap_or(0.0))
}

#[test]
fn expression_direction_balances_like_a_literal_vector() {
    // downward tip load given as a literal vector, as three expressions, and upward as an expression
    let cases = [
        ("literal 0, 0, -750", v3(0.0, 0.0, -750.0), -1.0),
        ("expression 0; 0; -f", Value::Param("0; 0; -f".into()), -1.0),
        ("expression 0; 0; f", Value::Param("0; 0; f".into()), 1.0),
    ];
    for (label, dir, sign) in cases {
        let p = cantilever(dir);
        let r = run(&p, 0);
        let uz = last(&r, "Beam", "end B displacement z");
        assert!(uz * sign > 0.0 && (uz.abs() - 3.0e-3).abs() < 1e-5, "{label}: tip displacement z = {uz} m");
        let fz = last(&r, "Support1", "reaction Fz");
        assert!((fz + sign * 750.0).abs() < 1e-3, "{label}: reaction Fz = {fz} N");
        let (status, residual) = equilibrium(&p);
        assert_eq!(status, AuditStatus::Pass, "{label}: static equilibrium audit {status:?} (residual {residual})");
        assert!(residual < 1e-6, "{label}: relative imbalance {residual}");
    }
}
