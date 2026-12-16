//! A `ctl_math` custom expression with a function the expression engine does not have is a model-check error
//! that names the function (it used to output 0 silently).

use crate::common::*;

#[test]
fn unknown_function_in_custom_expression_is_a_model_check_error() {
    let mut b = B::new("ctl_math_unknown_function", "");
    let x = b.add("ctl_gain", "X", 0.0, 0.0, &[("gain", n(0.0)), ("bias", n(2.0))]);
    let blk = b.add(
        "ctl_math",
        "Bad",
        200.0,
        0.0,
        &[("op", ch("CustomExpr")), ("expr", Value::Text("frobnicate(u1)".into()))],
    );
    b.con(x, "out", blk, "in1");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.1;
    p.study.dt = 0.01;
    let errs = validation_errors(&p);
    assert!(errs.iter().any(|e| e.contains("frobnicate")), "model check errors: {errs:?}");
}
