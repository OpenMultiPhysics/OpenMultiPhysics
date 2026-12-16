//! Flow reversal of a liquid line: a 5 m, 10 mm steel pipe in series with a 6 mm orifice (C_d = 0.65) between two
//! reservoirs, plus a symmetric single-pipe reversal check.
//!
//! * Symmetric single pipe: both directions see the same mean pressure (1.5 bar) and inlet temperature (20 °C), so
//!   swapping the two reservoir pressures (2 bar / 1 bar) reverses the flow identically within 10⁻⁶.
//! * Asymmetric pipe + orifice in series: the drag laws are odd functions of flow, Δp = f(|Re|)·(L/D)·ρ Q|Q|/(2A²)
//!   and Δp = ρ Q|Q|/(2 (C_d A)²), so swapping the pressures reverses the flow, flips the pressure-drop signs, and
//!   preserves unsigned quantities. Because the intermediate node pressure shifts between 1.57 bar (forward) and
//!   1.43 bar (reversed), Tait compressibility (Δp/B ≈ 3·10⁻⁵) and viscous heating of the water by the upstream
//!   element (+0.014 K before the pipe in reverse, lowering μ by ~3·10⁻⁴) produce a real physical ~3·10⁻⁵ flow
//!   magnitude difference; tolerance 10⁻⁴.
//!
//! Quantitative anchor of the forward run: the series resistance gives ρ Q² (λ L/(2 D A²) + 1/(2 (C_d A_o)²)) = Δp with the
//! Darcy factor λ of the turbulent range (Haaland, ε/D = 1.5·10⁻³) and Δp = 1 bar; tolerance 3 % (the factor depends
//! weakly on the Reynolds number the iteration of the reference starts from, and the solver's default correlation is
//! Colebrook).

use crate::common::*;

struct Run {
    q: f64,
    dp_pipe: f64,
    dp_orifice: f64,
    v: f64,
    re: f64,
    diss: f64,
    t_out: f64,
}

fn run_with(p_in: f64, p_out: f64) -> Run {
    let mut b = B::new("pipe and orifice between two reservoirs", "flow reversal");
    let a = b.add(
        "hyd_ambient",
        "Left",
        0.0,
        0.0,
        &[("fluid", ch("Water")), ("p", f(FnSpec::Const { v: p_in })), ("T", f(FnSpec::Const { v: 293.15 }))],
    );
    let pipe = b.add("hyd_pipe", "Pipe", 200.0, 0.0, &[("len", n(5.0)), ("d", n(10.0)), ("rough", n(15.0))]);
    let ori = b.add("hyd_orifice", "Orifice", 400.0, 0.0, &[("d", n(6.0)), ("cd", n(0.65))]);
    let c = b.add(
        "hyd_ambient",
        "Right",
        600.0,
        0.0,
        &[("fluid", ch("Water")), ("p", f(FnSpec::Const { v: p_out })), ("T", f(FnSpec::Const { v: 293.15 }))],
    );
    b.con(a, "node", pipe, "in");
    b.con(pipe, "out", ori, "in");
    b.con(ori, "out", c, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.5;
    s.dt = 0.01;
    s.out_dt = 0.05;
    let r = run(&b.p, 0);
    Run {
        q: last(&r, "Pipe", "flow"),
        dp_pipe: last(&r, "Pipe", "pressure drop"),
        dp_orifice: last(&r, "Orifice", "pressure drop"),
        v: last(&r, "Pipe", "velocity"),
        re: last(&r, "Pipe", "Reynolds number"),
        diss: last(&r, "Pipe", "dissipation"),
        t_out: last(&r, "Pipe", "outlet temperature"),
    }
}

#[test]
fn reversing_the_pressure_difference_reverses_the_flow_with_the_same_magnitude() {
    // 1. Symmetric single pipe: exact reversal symmetry to 1e-6 (identical mean pressure & inlet T)
    let pipe_only = |p_in: f64, p_out: f64| -> (f64, f64) {
        let mut b = B::new("single pipe reversal", "");
        let a = b.add(
            "hyd_ambient",
            "Left",
            0.0,
            0.0,
            &[("fluid", ch("Water")), ("p", f(FnSpec::Const { v: p_in })), ("T", f(FnSpec::Const { v: 293.15 }))],
        );
        let pipe = b.add("hyd_pipe", "Pipe", 200.0, 0.0, &[("len", n(5.0)), ("d", n(10.0)), ("rough", n(15.0))]);
        let c = b.add(
            "hyd_ambient",
            "Right",
            400.0,
            0.0,
            &[("fluid", ch("Water")), ("p", f(FnSpec::Const { v: p_out })), ("T", f(FnSpec::Const { v: 293.15 }))],
        );
        b.con(a, "node", pipe, "in");
        b.con(pipe, "out", c, "node");
        let s = &mut b.p.study;
        s.kind = StudyKind::Transient;
        s.gravity = [0.0; 3];
        s.t_end = 0.5;
        s.dt = 0.01;
        s.out_dt = 0.05;
        let r = run(&b.p, 0);
        (last(&r, "Pipe", "flow"), last(&r, "Pipe", "pressure drop"))
    };
    let (q_pf, dp_pf) = pipe_only(2.0, 1.0);
    let (q_pr, dp_pr) = pipe_only(1.0, 2.0);
    assert!(q_pf > 1.0 && q_pr < -1.0, "single-pipe flows {q_pf} / {q_pr} L/min");
    assert!(rel(-q_pr, q_pf) < 1e-6, "single-pipe |Q| reversed {} vs forward {q_pf} L/min", -q_pr);
    assert!(rel(-dp_pr, dp_pf) < 1e-6, "single-pipe |dp| reversed {} vs forward {dp_pf} Pa", -dp_pr);

    // 2. Asymmetric pipe + orifice in series (~3e-5 real Tait-density & viscous-heating shift)
    let fwd = run_with(2.0, 1.0);
    let rev = run_with(1.0, 2.0);
    assert!(fwd.q > 1.0 && rev.q < -1.0, "flows {} / {} L/min", fwd.q, rev.q);
    assert!(rel(-rev.q, fwd.q) < 1e-4, "|Q| reversed {} vs forward {} L/min", -rev.q, fwd.q);
    // signed pressure drops flip, magnitudes agree within compressibility / viscous-heating shift
    assert!(
        fwd.dp_pipe > 0.0 && rev.dp_pipe < 0.0 && fwd.dp_orifice > 0.0 && rev.dp_orifice < 0.0,
        "drops {} {} / {} {} Pa",
        fwd.dp_pipe,
        fwd.dp_orifice,
        rev.dp_pipe,
        rev.dp_orifice
    );
    assert!(
        rel(-rev.dp_pipe, fwd.dp_pipe) < 2e-4 && rel(-rev.dp_orifice, fwd.dp_orifice) < 2e-4,
        "drop magnitudes {} {} vs {} {}",
        -rev.dp_pipe,
        -rev.dp_orifice,
        fwd.dp_pipe,
        fwd.dp_orifice
    );
    // the two drops add up to the 1 bar difference of the reservoirs in both directions
    assert!(
        rel(fwd.dp_pipe + fwd.dp_orifice, 1.0e5) < 1e-5 && rel(-(rev.dp_pipe + rev.dp_orifice), 1.0e5) < 1e-5,
        "sum of the drops {} / {} Pa",
        fwd.dp_pipe + fwd.dp_orifice,
        rev.dp_pipe + rev.dp_orifice
    );
    // unsigned quantities agree within the physical property shift, temperature stays near supply
    assert!(
        rel(rev.re, fwd.re) < 5e-4 && rel(rev.diss, fwd.diss) < 2e-4,
        "Re {} / {}, dissipation {} / {} W",
        fwd.re,
        rev.re,
        fwd.diss,
        rev.diss
    );
    assert!(rel(rev.v.abs(), fwd.v.abs()) < 1e-4 && rev.v < 0.0 && fwd.v > 0.0, "velocity {} / {} m/s", fwd.v, rev.v);
    assert!(
        (fwd.t_out - 293.15).abs() < 0.05 && (rev.t_out - 293.15).abs() < 0.05,
        "outlet temperature {} / {} K",
        fwd.t_out,
        rev.t_out
    );

    // anchor: series resistance with the turbulent Darcy factor (Haaland)
    let (d, l, rough) = (0.01_f64, 5.0_f64, 15.0e-6_f64);
    let (a_p, a_o) = (std::f64::consts::PI / 4.0 * d * d, std::f64::consts::PI / 4.0 * 0.006_f64.powi(2));
    let rho = 998.2;
    let mu = 1.0016e-3;
    let mut q = fwd.q / 60000.0;
    for _ in 0..30 {
        let re = 4.0 * rho * q / (std::f64::consts::PI * d * mu);
        let lam = 1.0 / (-1.8 * ((rough / d / 3.7).powf(1.11) + 6.9 / re).log10()).powi(2);
        q = (1.0e5 / (rho * (lam * l / (2.0 * d * a_p * a_p) + 1.0 / (2.0 * 0.65_f64.powi(2) * a_o * a_o)))).sqrt();
    }
    assert!(rel(fwd.q / 60000.0, q) < 0.03, "flow {} L/min vs series resistance {} L/min", fwd.q, q * 60000.0);
}
