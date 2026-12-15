#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Reset behavior of an edge-triggered D flip-flop: asynchronous reset acts at once on its level, synchronous reset only at the active clock edge (standard digital-design behavior, e.g. Weste and Harris, CMOS VLSI Design, ch. 7).
pub fn build() -> Project {
    let mut b = B::new(
        "D flip-flop reset modes - asynchronous high and low, synchronous high",
        concat!(
            "Three rising-edge D flip-flops (internal 1.8 V rails, clock-to-Q delay 20 ns) share a 1 MHz clock (50 % duty, rising edges at 0.5, 1.5, 2.5 ... us), a constant D = 1 and a 250 kHz reset signal (high during 0 to 2 us, 4 to 6 us, ...; low during 2 to 4 us, ...). They differ in the reset mode: 'Async High', 'Async Low' and 'Sync High'. Each output drives a 10 kohm resistor to ground; 12 us are simulated with a 10 ns step.
",
            "Expected behavior (clock-to-Q delay plus the RC of the output stage, about 30 ns): with Async High the flip-flop is held at 0 while the reset is high (0-2 us), takes D = 1 at the first clock edge with the reset low (2.5 us) and is cleared immediately when the reset rises at 4.0 us; with Async Low it is cleared while the reset is low, so it captures D at 0.5 us (reset high, inactive), is cleared when the reset falls at 2.0 us and captures again at 4.5 us; with Sync High the reset is only sampled at the clock edge, so it holds 0 at the edges 0.5 and 1.5 us, captures at 2.5 us, ignores the reset rising at 4.0 us and clears at the edge 4.5 us. Simulated output transitions (us, threshold 0.9 V): Async High up 2.53, down 4.03, up 6.53, down 8.03, up 10.53; Async Low up 0.53, down 2.03, up 4.53, down 6.03, up 8.53, down 10.03; Sync High up 2.53, down 4.53, up 6.53, down 8.53, up 10.53. All fall within 30 ns of the expected instants.",
        ),
    );
    let clk = b.add(
        "el_clock",
        "Clk",
        60.0,
        100.0,
        &[
            ("freq", n(1000000.0)),
            ("duty", n(0.5)),
            ("delay", n(5.0e-7)),
            ("v_lo", n(0.0)),
            ("v_hi", n(1.8)),
            ("tr", n(5.0e-9)),
            ("tf", n(5.0e-9)),
        ],
    );
    let rst = b.add(
        "el_clock",
        "Rst",
        60.0,
        300.0,
        &[
            ("freq", n(250000.0)),
            ("duty", n(0.5)),
            ("delay", n(0.0)),
            ("v_lo", n(0.0)),
            ("v_hi", n(1.8)),
            ("tr", n(5.0e-9)),
            ("tf", n(5.0e-9)),
        ],
    );
    let d = b.add(
        "el_vsource",
        "D",
        60.0,
        500.0,
        &[
            ("dc", n(1.8)),
        ],
    );
    let ff_async_high = b.add(
        "el_dff",
        "FF Async High",
        360.0,
        60.0,
        &[
            ("edge", ch("Rising")),
            ("reset_mode", ch("Async High")),
            ("tp_cq", n(2.0e-8)),
            ("internal_rails", yes()),
            ("vdd_nom", n(1.8)),
        ],
    );
    let r_async_high = b.add(
        "el_resistor",
        "R Async High",
        600.0,
        60.0,
        &[
            ("r", n(10000.0)),
        ],
    );
    let ff_async_low = b.add(
        "el_dff",
        "FF Async Low",
        360.0,
        280.0,
        &[
            ("edge", ch("Rising")),
            ("reset_mode", ch("Async Low")),
            ("tp_cq", n(2.0e-8)),
            ("internal_rails", yes()),
            ("vdd_nom", n(1.8)),
        ],
    );
    let r_async_low = b.add(
        "el_resistor",
        "R Async Low",
        600.0,
        280.0,
        &[
            ("r", n(10000.0)),
        ],
    );
    let ff_sync_high = b.add(
        "el_dff",
        "FF Sync High",
        360.0,
        500.0,
        &[
            ("edge", ch("Rising")),
            ("reset_mode", ch("Sync High")),
            ("tp_cq", n(2.0e-8)),
            ("internal_rails", yes()),
            ("vdd_nom", n(1.8)),
        ],
    );
    let r_sync_high = b.add(
        "el_resistor",
        "R Sync High",
        600.0,
        500.0,
        &[
            ("r", n(10000.0)),
        ],
    );
    let gnd = b.add(
        "el_ground",
        "GND",
        60.0,
        700.0,
        &[
        ],
    );
    b.con(clk, "out", ff_async_high, "clk");
    b.con(rst, "out", ff_async_high, "rst");
    b.con(d, "p", ff_async_high, "d");
    b.con(ff_async_high, "q", r_async_high, "p");
    b.con(r_async_high, "n", gnd, "p");
    b.con(clk, "out", ff_async_low, "clk");
    b.con(rst, "out", ff_async_low, "rst");
    b.con(d, "p", ff_async_low, "d");
    b.con(ff_async_low, "q", r_async_low, "p");
    b.con(r_async_low, "n", gnd, "p");
    b.con(clk, "out", ff_sync_high, "clk");
    b.con(rst, "out", ff_sync_high, "rst");
    b.con(d, "p", ff_sync_high, "d");
    b.con(ff_sync_high, "q", r_sync_high, "p");
    b.con(r_sync_high, "n", gnd, "p");
    b.con(clk, "vss", gnd, "p");
    b.con(rst, "vss", gnd, "p");
    b.con(d, "n", gnd, "p");
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 1.2e-5;
s.dt = 1.0e-8;
s.out_dt = 1.0e-8;
    b.p
}
