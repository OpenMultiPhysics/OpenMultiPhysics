//! Lookup-table blocks (1D, 2D, 3D) against the multilinear function their breakpoints define, with both extrapolation modes. The
//! bench drives them with the ramps u1 = 2 t, u2 = 1.5 t, u3 = t (all lagging one 10 ms step) that leave the unit-cube table
//! domain. The tables are
//!   Table1D: breakpoints 0, 0.5, 1 with values 0, 1, 4, i.e. 2 u for u <= 0.5 and 1 + 6 (u - 0.5) above;
//!   Table2D: corner values 0, 1; 2, 6 (rows over u1, columns over u2), i.e. z = 2 u1 + u2 + 3 u1 u2 (bilinear reproduces it exactly);
//!   Table3D: values 0 ... 7 on the unit cube (first axis slowest), w = 4 u1 + 2 u2 + u3 (trilinear reproduces it exactly).
//! 'Clamp' holds the edge value (inputs are limited to the table range first), 'Linear' continues the outermost cell, so the same
//! formula holds outside the table. Each table output is compared with the formula of the recorded inputs of the same sample:
//! linear interpolation of exactly representable data is exact to rounding (1e-9). The two cases must differ once an input leaves
//! the table, and agree before.

use crate::common::*;

fn table1d(u: f64) -> f64 {
    if u <= 0.5 { 2.0 * u } else { 1.0 + 6.0 * (u - 0.5) }
}

fn bilinear(u1: f64, u2: f64) -> f64 {
    2.0 * u1 + u2 + 3.0 * u1 * u2
}

fn trilinear(u1: f64, u2: f64, u3: f64) -> f64 {
    4.0 * u1 + 2.0 * u2 + u3
}

#[test]
fn lookup_tables_interpolate_multilinearly_and_extrapolate_by_clamp_or_continuation() {
    let p = demo_id("ctl_lookup_tables_extrapolation_cases");
    let clamp_run = run(&p, 0);
    let linear_run = run(&p, 1);
    let unit = |u: f64| u.clamp(0.0, 1.0);
    let mut outside = 0;
    for (case, r) in [("Clamp", &clamp_run), ("Linear", &linear_run)] {
        let clamp = case == "Clamp";
        let (ux, uy, uz) = (channel(r, "Ux", "out"), channel(r, "Uy", "out"), channel(r, "Uz", "out"));
        let (t1, t2, t3) = (channel(r, "Table1D", "out"), channel(r, "Table2D", "out"), channel(r, "Table3D", "out"));
        assert!(r.time.len() >= 100, "{case}: {} samples", r.time.len());
        for i in 0..r.time.len() {
            let (a, b, c) = if clamp { (unit(ux[i]), unit(uy[i]), unit(uz[i])) } else { (ux[i], uy[i], uz[i]) };
            let label = |s: &str| format!("{case} {s} at t = {}", r.time[i]);
            close(t1[i], table1d(a), 1e-9, &label("Table1D"));
            close(t2[i], bilinear(a, b), 1e-9, &label("Table2D"));
            close(t3[i], trilinear(a, b, c), 1e-9, &label("Table3D"));
            if clamp && ux[i] > 1.0 {
                outside += 1;
            }
        }
    }
    assert!(outside > 40, "the ramp leaves the table domain at only {outside} samples");
    // final values quoted for u = (1.98, 1.485, 0.99): clamp 4, 6, 6.99; continuation 9.88, 14.2659, 11.88
    for (r, e) in [(&clamp_run, [4.0, 6.0, 6.99]), (&linear_run, [9.88, 14.2659, 11.88])] {
        for (k, comp) in ["Table1D", "Table2D", "Table3D"].iter().enumerate() {
            close(last(r, comp, "out"), e[k], 1e-9, &format!("final {comp}"));
        }
    }
    // the cases agree while the inputs are inside the table (u1 <= 1 up to t = 0.5 s) and differ after it
    let (tc, tl) = (channel(&clamp_run, "Table2D", "out"), channel(&linear_run, "Table2D", "out"));
    let t = &clamp_run.time;
    for i in 0..t.len() {
        if t[i] < 0.45 {
            close(tc[i], tl[i], 1e-12, "cases agree inside the table");
        }
        if t[i] > 0.7 {
            assert!((tc[i] - tl[i]).abs() > 0.1, "cases still agree at t = {}", t[i]);
        }
    }
}
