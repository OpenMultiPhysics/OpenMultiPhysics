//! `ctl_math` custom expressions evaluate every function of the model expression engine.
//!
//! Constant signals u1 = 2 and u2 = -3 feed one custom-expression block per function. Expected values (exact
//! to rounding): sign(u2) = -1; pow(u1, 3) = 8; floor(u2/2) = floor(-1.5) = -2; ceil(u2/2) = -1;
//! round(u1/3) = round(0.667) = 1; cosh(u1) = (e^2 + e^-2)/2 = 3.7622; if(gt(u1, u2), 10, 20) = 10;
//! if(lt(u1, u2), 10, 20) = 20; min(u1, u2, 5) = -3 (three arguments); atan2(1, 1) = pi/4. Before the block
//! shared the evaluator of the expression engine these returned 0.

use crate::common::*;

#[test]
fn custom_expression_supports_the_expression_engine_functions() {
    let mut b = B::new("ctl_math_custom_functions", "");
    let x = b.add("ctl_gain", "X", 0.0, 0.0, &[("gain", n(0.0)), ("bias", n(2.0))]);
    let y = b.add("ctl_gain", "Y", 0.0, 100.0, &[("gain", n(0.0)), ("bias", n(-3.0))]);
    let cases: [(&str, &str, f64); 10] = [
        ("Sign", "sign(u2)", -1.0),
        ("Pow", "pow(u1,3)", 8.0),
        ("Floor", "floor(u2/2)", -2.0),
        ("Ceil", "ceil(u2/2)", -1.0),
        ("Round", "round(u1/3)", 1.0),
        ("Cosh", "cosh(u1)", 2.0f64.cosh()),
        ("IfGt", "if(gt(u1,u2),10,20)", 10.0),
        ("IfLt", "if(lt(u1,u2),10,20)", 20.0),
        ("Min3", "min(u1,u2,5)", -3.0),
        ("Atan2", "atan2(1,1)", std::f64::consts::FRAC_PI_4),
    ];
    for (k, (name, expr, _)) in cases.iter().enumerate() {
        let blk = b.add(
            "ctl_math",
            name,
            200.0,
            60.0 * k as f32,
            &[("op", ch("CustomExpr")), ("expr", Value::Text(expr.to_string()))],
        );
        b.con(x, "out", blk, "in1");
        b.con(y, "out", blk, "in2");
    }
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.1;
    p.study.dt = 0.01;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);
    for (name, expr, expected) in cases {
        let v = last(&r, name, "out");
        assert!((v - expected).abs() < 1e-12, "{expr}: {v} vs {expected}");
    }
}
