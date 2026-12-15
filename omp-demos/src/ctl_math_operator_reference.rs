#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Signal Math blocks of the control signal graph evaluated on three constant signals x = 2, y = -3 and z = 3 (Signal Gain blocks with zero gain and a
/// bias): Multiply(x, y) = -6, Divide(x, y) = -2/3, Abs(y) = 3, Sqrt(x) = 1.414214, Sin(x) = 0.909297, Cos(x) = -0.416147, Exp(x) = 7.389056,
/// Ln(z) = 1.098612, Pow(x, z) = 8, Min(x, y) = -3, Max(x, y) = 2 and Hypot(x, y) = sqrt(13) = 3.605551. The outputs are exact to rounding.
pub fn build() -> Project {
    let mut b = B::new(
        "Signal math operators - twelve algebraic and transcendental blocks (analytic reference values)",
        "Reference bench for the twelve operators of the Signal Math block, all fed from three constant signals made with Signal Gain blocks (zero gain, constant bias): x = 2, y = −3 and z = 3. Expected outputs (channel \"<block> | out\", constant over the run): Multiply(x, y) = −6; Divide(x, y) = −0.666667; Abs(y) = 3; Sqrt(x) = 1.414214; Sin(x) = 0.909297; Cos(x) = −0.416147; Exp(x) = 7.389056; Ln(z) = 1.098612; Pow(x, z) = x^z = 8; Min(x, y) = −3; Max(x, y) = 2; Hypot(x, y) = √(x² + y²) = 3.605551. Unary operators read their first input (in1); Divide, Sqrt and Ln use the denominator / domain floor eps = 1e-12 so that a zero input does not produce a non-finite signal. A thirteenth block evaluates the custom expression u1·u2 + sin(t)·hypot(u1, u2) of the same inputs and time as a check of the expression parser; the last sample (the blocks see the time of the previous 10 ms step, t = 0.99 s) is −6 + sin(0.99)·3.605551 = −2.9857.",
    );
    let x = b.add("ctl_gain", "X", 60.0, 100.0, &[("gain", n(0.0)), ("bias", n(2.0))]);
    let y = b.add("ctl_gain", "Y", 60.0, 300.0, &[("gain", n(0.0)), ("bias", n(-3.0))]);
    let z = b.add("ctl_gain", "Z", 60.0, 500.0, &[("gain", n(0.0)), ("bias", n(3.0))]);
    let mul = b.add("ctl_math", "Mul", 300.0, 60.0, &[("op", ch("Multiply"))]);
    let div = b.add("ctl_math", "Div", 300.0, 130.0, &[("op", ch("Divide"))]);
    let abs = b.add("ctl_math", "Abs", 300.0, 200.0, &[("op", ch("Abs"))]);
    let sqrt = b.add("ctl_math", "Sqrt", 300.0, 270.0, &[("op", ch("Sqrt"))]);
    let sin = b.add("ctl_math", "Sin", 300.0, 340.0, &[("op", ch("Sin"))]);
    let cos = b.add("ctl_math", "Cos", 300.0, 410.0, &[("op", ch("Cos"))]);
    let exp = b.add("ctl_math", "Exp", 300.0, 480.0, &[("op", ch("Exp"))]);
    let ln = b.add("ctl_math", "Ln", 300.0, 550.0, &[("op", ch("Ln"))]);
    let pow = b.add("ctl_math", "Pow", 300.0, 620.0, &[("op", ch("Pow"))]);
    let min = b.add("ctl_math", "Min", 300.0, 690.0, &[("op", ch("Min"))]);
    let max = b.add("ctl_math", "Max", 300.0, 760.0, &[("op", ch("Max"))]);
    let hypot = b.add("ctl_math", "Hypot", 300.0, 830.0, &[("op", ch("Hypot"))]);
    let expr = b.add("ctl_math", "Expr", 300.0, 900.0, &[("op", ch("CustomExpr")), ("expr", txt("u1*u2+sin(t)*hypot(u1,u2)"))]);
    b.con(x, "out", mul, "in1");
    b.con(y, "out", mul, "in2");
    b.con(x, "out", div, "in1");
    b.con(y, "out", div, "in2");
    b.con(y, "out", abs, "in1");
    b.con(x, "out", sqrt, "in1");
    b.con(x, "out", sin, "in1");
    b.con(x, "out", cos, "in1");
    b.con(x, "out", exp, "in1");
    b.con(z, "out", ln, "in1");
    b.con(x, "out", pow, "in1");
    b.con(z, "out", pow, "in2");
    b.con(x, "out", min, "in1");
    b.con(y, "out", min, "in2");
    b.con(x, "out", max, "in1");
    b.con(y, "out", max, "in2");
    b.con(x, "out", hypot, "in1");
    b.con(y, "out", hypot, "in2");
    b.con(x, "out", expr, "in1");
    b.con(y, "out", expr, "in2");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.0;
    s.dt = 0.01;
    s.out_dt = 0.01;
    b.p
}
