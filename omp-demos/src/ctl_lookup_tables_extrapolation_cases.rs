#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Lookup-table blocks of the control signal graph driven by three ramps u1 = 2 t, u2 = 1.5 t, u3 = t (t = 0 ... 1 s, so every ramp leaves the
/// unit-cube table domain). Table1D: breakpoints (0, 0), (0.5, 1), (1, 4) (slopes 2 and 6). Table2D: rows over u1, columns over u2, corner values
/// 0, 1; 2, 6, i.e. z = 2 u1 + u2 + 3 u1 u2 (bilinear interpolation reproduces it exactly). Table3D: values 0 ... 7 on the unit cube,
/// w = 4 u1 + 2 u2 + u3 (trilinear, exact). The case parameter [extrap] selects clamp (hold the edge value) or linear extrapolation.
/// At t = 1 s (the inputs lag by one step: u = 1.98, 1.485, 0.99): clamp gives 4, 6 and 6.99; linear extension gives 9.88, 14.27 and 11.88.
pub fn build() -> Project {
    let mut b = B::new(
        "Lookup tables 1D / 2D / 3D - exact multilinear interpolation, clamp versus linear extrapolation (cases)",
        "Lookup-table blocks driven by three ramps: u1 = 2·t, u2 = 1.5·t and u3 = t (Signal Math blocks with a custom expression, t = 0 … 1 s), so the inputs run past the edge of the unit-cube table domain at t = 0.5 s (u1 = 1) and later. Table1D (breakpoints 0, 0.5, 1 with values 0, 1, 4) is a piecewise-linear 1D table with slopes 2 and 6. Table2D has x = (0, 1), y = (0, 1) and corner values \"0, 1; 2, 6\" (rows over u1, columns over u2), i.e. z = 2·u1 + u2 + 3·u1·u2, which bilinear interpolation reproduces exactly inside the cell. Table3D is an inline JSON table on the unit cube with values 0 … 7 (first axis slowest), w = 4·u1 + 2·u2 + u3, reproduced exactly by trilinear interpolation. Two cases (Case Setup choice parameter [extrap]) select the extrapolation of all three tables: \"Clamp\" holds the edge value outside the table, \"Linear\" continues the outermost cell. Analytic check inside the tables: Table1D = 2·u1 for u1 ≤ 0.5 and 1 + 6·(u1 − 0.5) up to 1; at u = (0.98, 0.735, 0.49) the tables return 3.88, 4.856 and 5.88. At the end of the run (the ramps lag one 10 ms step: u = 1.98, 1.485, 0.99) Clamp gives 4, 6 and 6.99 (= 4 + 2 + 0.99, the third input still inside) while Linear gives 4 + 6·0.98 = 9.88, 2·1.98 + 1.485 + 3·1.98·1.485 = 14.27 and 4·1.98 + 2·1.485 + 0.99 = 11.88.",
    );
    let ux = b.add("ctl_math", "Ux", 60.0, 100.0, &[("op", ch("CustomExpr")), ("expr", txt("2*t"))]);
    let uy = b.add("ctl_math", "Uy", 60.0, 260.0, &[("op", ch("CustomExpr")), ("expr", txt("1.5*t"))]);
    let uz = b.add("ctl_math", "Uz", 60.0, 420.0, &[("op", ch("CustomExpr")), ("expr", txt("t"))]);
    let table1d = b.add("ctl_lut1d", "Table1D", 300.0, 100.0, &[("inline_x", txt("0, 0.5, 1")), ("inline_y", txt("0, 1, 4")), ("extrap", Value::Param("extrap".into()))]);
    let table2d = b.add("ctl_lut2d", "Table2D", 300.0, 260.0, &[("inline_x", txt("0, 1")), ("inline_y", txt("0, 1")), ("inline_z", txt("0, 1; 2, 6")), ("extrap", Value::Param("extrap".into()))]);
    let table3d = b.add("ctl_lut3d", "Table3D", 300.0, 420.0, &[("inline_json", txt("{\"name\":\"Table3D\",\"axes\":[[0,1],[0,1],[0,1]],\"values\":[0,1,2,3,4,5,6,7]}")), ("extrap", Value::Param("extrap".into()))]);
    b.con(ux, "out", table1d, "in1");
    b.con(ux, "out", table2d, "in1");
    b.con(uy, "out", table2d, "in2");
    b.con(ux, "out", table3d, "in1");
    b.con(uy, "out", table3d, "in2");
    b.con(uz, "out", table3d, "in3");
    b.p.cases.cases = vec![
        Case { name: "Clamp".into(), active: true },
        Case { name: "Linear".into(), active: true },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "extrap".into(), description: "".into(), options: vec!["Clamp".into(), "Linear".into()], values: vec!["Clamp".into(), "Linear".into()] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.0;
    s.dt = 0.01;
    s.out_dt = 0.01;
    b.p
}
