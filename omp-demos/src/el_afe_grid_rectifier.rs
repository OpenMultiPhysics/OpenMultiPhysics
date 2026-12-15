#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Grid-connected three-phase Active Front-End (AFE) PWM rectifier controlled by `el_afe_ctrl`:
/// 480 V_rms / 60 Hz star grid (E_pk = 391.92 V) -> 1 mH / 10 mOhm boost inductors -> 10 kHz SVPWM
/// three-phase converter (`AFE`) -> 2 mF DC-link capacitor and 32 Ohm resistive load.
///
/// Analytic checks:
/// - PLL locks to the 60 Hz grid voltage sensed on pins `a`, `b`, `c` against neutral `n` (`f_pll = 60.0 Hz`,
///   `e_d = 480 * sqrt(2/3) = 391.92 V`).
/// - Initial setpoint V_dc* = 800 V (0..0.05 s): P_load = 800^2 / 32 = 20.00 kW; at unity power factor
///   (i_q* = 0), power balance 1.5 * E * i_d = P_load + 1.5 * R * i_d^2 gives i_d = 34.05 A.
/// - Step setpoint V_dc* = 750 V (0.05..0.12 s): P_load = 750^2 / 32 = 17.58 kW -> i_d = 29.93 A, i_q ~ 0 A.
pub fn build() -> Project {
    let mut b = B::new(
        "Three-phase Active Front-End (AFE) PWM rectifier with PLL and DC-link regulation",
        "Grid-connected 20 kW three-phase Active Front-End (AFE) PWM rectifier using `el_afe_ctrl` \
voltage-oriented control: a 480 V_rms / 60 Hz star grid (phase peak E = 480·√(2/3) = 391.92 V) feeds a \
10 kHz SVPWM switching three-phase converter (`AFE`) through 1 mH / 10 mΩ boost inductors (`La`, `Lb`, \
`Lc`) onto a 2 mF DC-link capacitor (`Cdc`) and a 32 Ω resistive DC load (`Load`). `AFE_Ctrl` senses the \
three grid phase voltages on pins `a`, `b`, `c` (against the star neutral `n`), locks its synchronous-frame \
PLL to 60 Hz, regulates V_dc at 800 V then steps down to 750 V at t = 50 ms, and holds unity power factor \
(i_q* = 0).\n\n\
Analytic checks: at unity power factor, steady-state active power balance 1.5·E·i_d = V_dc²/R_load + \
1.5·R·i_d² predicts i_d = 34.05 A at V_dc = 800 V (20.00 kW) and i_d = 29.93 A at V_dc = 750 V (17.58 kW), \
with i_q ≈ 0 A and PLL frequency 60.0 Hz.",
    );

    b.note(40.0, -70.0, "DC Load & Link (800 V -> 750 V)  <-  10 kHz SVPWM AFE  <-  1 mH Boost Inductors  <-  480 V / 60 Hz Grid; AFE_Ctrl above");

    let e_pk = 480.0 * (2.0_f64 / 3.0).sqrt();
    let load = b.add("el_resistor", "Load", 40.0, 240.0, &[("r", n(32.0))]);
    let cdc = b.add("el_capacitor", "Cdc", 180.0, 240.0, &[("c", n(2.0e-3)), ("ic", n(800.0))]);
    let gnd = b.add("el_ground", "GND", 180.0, 380.0, &[]);
    let inv = b.add(
        "el_inverter3",
        "AFE",
        360.0,
        240.0,
        &[
            ("model", ch("Switching (PWM, power devices)")),
            ("device", ch("Ideal switch")),
            ("r_on", n(1.0e-3)),
            ("fsw", n(10.0e3)),
            ("dead", n(0.0)),
            ("vdc_nom", n(800.0)),
            ("thermal", no()),
        ],
    );
    let v_ref = FnSpec::Table {
        pts: vec![[0.0, 800.0], [0.05, 800.0], [0.050001, 750.0], [0.12, 750.0]],
    };
    let ctl = b.add(
        "el_afe_ctrl",
        "AFE_Ctrl",
        660.0,
        -10.0,
        &[
            ("ref", f(v_ref)),
            ("iq_ref", n(0.0)),
            ("l", n(1.0e-3)),
            ("r", n(0.01)),
            ("c_dc", n(2.0e-3)),
            ("f_grid", n(60.0)),
            ("alpha_c", n(400.0)),
            ("alpha_v", n(40.0)),
            ("pll_bw", n(30.0)),
            ("i_max", n(130.0)),
            ("k_u", n(0.95)),
        ],
    );

    let mut grid = Vec::new();
    for (k, (ph, deg, y)) in [("A", 0.0, 120.0), ("B", -120.0, 240.0), ("C", 120.0, 360.0)].into_iter().enumerate() {
        let ind = b.add("el_inductor", &format!("L{}", ph.to_lowercase()), 560.0, y, &[("l", n(1.0e-3)), ("r", n(0.01))]);
        let src = b.add(
            "el_vsource",
            &format!("Grid{ph}"),
            780.0,
            y,
            &[("wave", ch("Sine")), ("amp", n(e_pk)), ("freq", n(60.0)), ("phase", n(deg))],
        );
        let port = ["a", "b", "c"][k];
        b.con(inv, port, ind, "p");
        b.con(ind, "n", src, "p");
        b.con(ctl, port, src, "p");
        grid.push(src);
    }
    b.con(grid[0], "n", grid[1], "n");
    b.con(grid[1], "n", grid[2], "n");
    b.con(ctl, "n", grid[0], "n");
    b.con(ctl, "cmd", inv, "cmd");

    b.con(inv, "dcp", cdc, "p");
    b.con(inv, "dcn", cdc, "n");
    b.con(cdc, "n", gnd, "p");
    b.con(load, "p", cdc, "p");
    b.con(load, "n", cdc, "n");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.12;
    s.dt = 4.0e-5;
    s.out_dt = 4.0e-5;
    s.circuit.sw_points = 20.0;
    b.p
}
