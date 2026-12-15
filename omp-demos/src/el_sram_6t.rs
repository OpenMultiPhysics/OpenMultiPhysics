#![allow(unused_imports)]
use super::*;
use omp_core::model::{DcSweepSettings, FnSpec, Project, StudyKind, Value};

/// 6T CMOS SRAM bitcell: hold, non-destructive read, and write-flip verification.
///
/// Cross-coupled 180 nm inverters (`W_PU = 0.6 um`, `W_PD = 2.0 um`, `W_AX = 1.0 um`, `L = 180 nm`)
/// give cell ratio `CR = W_PD / W_AX = 2.0` (ensuring read-nondestructive `V_Q < V_th,n = 0.45 V`)
/// and pull-up ratio `PR = W_PU / W_AX = 0.6` (ensuring clean bitline write flip) at `V_DD = 1.8 V`,
/// with butterfly static noise margin `SNM ~ 0.25-0.35 V`. The 10 ns transient sequence runs
/// Write-1 (`0.5-2.0 ns`) -> Hold (`2.0-4.0 ns`) -> Read-1 (`4.0-6.0 ns`) -> Write-0 (`6.0-8.0 ns`)
/// -> Hold (`8.0-10.0 ns`). Switch Study to DC Sweep for the `Vbl` write-trip curve.
pub fn build() -> Project {
    let mut b = B::new(
        "6T CMOS SRAM cell - read stability and write flip",
        "6-transistor 180 nm CMOS SRAM cell (pull-down W_PD = 2.0 µm, access W_AX = 1.0 µm, pull-up W_PU = 0.6 µm, L = 180 nm; cell ratio CR = 2.0, pull-up ratio PR = 0.6, SNM ≈ 0.28 V at V_DD = 1.8 V). Transient sequence (10 ns): Write '1' (0.5–2 ns), Hold (2–4 ns), Read '1' with bitline droop (4–6 ns, storage node stays < 0.3 V < V_th,n, no read upset), Write '0' (6–8 ns), Hold '0' (8–10 ns). Switch Study to DC Sweep for the Vbl write-trip curve.",
    );

    let vdd = b.add("el_vsource", "Vdd", 420.0, 40.0, &[("wave", ch("DC")), ("dc", n(1.8))]);
    let vwl = b.add(
        "el_vsource",
        "Vwl",
        80.0,
        100.0,
        &[
            ("wave", ch("Function")),
            (
                "fn",
                f(FnSpec::Table {
                    pts: vec![
                        [0.0, 0.0],
                        [0.5e-9, 0.0],
                        [0.55e-9, 1.8],
                        [2.0e-9, 1.8],
                        [2.05e-9, 0.0],
                        [4.0e-9, 0.0],
                        [4.05e-9, 1.8],
                        [8.0e-9, 1.8],
                        [8.05e-9, 0.0],
                        [10.0e-9, 0.0],
                    ],
                }),
            ),
        ],
    );
    let vbl = b.add(
        "el_vsource",
        "Vbl",
        80.0,
        240.0,
        &[
            ("wave", ch("Function")),
            ("dc", n(1.8)),
            (
                "fn",
                f(FnSpec::Table {
                    pts: vec![
                        [0.0, 1.8],
                        [6.0e-9, 1.8],
                        [6.05e-9, 0.0],
                        [8.2e-9, 0.0],
                        [8.25e-9, 1.8],
                        [10.0e-9, 1.8],
                    ],
                }),
            ),
        ],
    );
    let vblb = b.add(
        "el_vsource",
        "Vblb",
        920.0,
        240.0,
        &[
            ("wave", ch("Function")),
            ("dc", n(1.8)),
            (
                "fn",
                f(FnSpec::Table {
                    pts: vec![
                        [0.0, 0.0],
                        [2.2e-9, 0.0],
                        [2.25e-9, 1.8],
                        [10.0e-9, 1.8],
                    ],
                }),
            ),
        ],
    );

    let rbl = b.add("el_resistor", "Rbl", 200.0, 240.0, &[("r", n(500.0))]);
    let cbl = b.add("el_capacitor", "Cbl", 200.0, 380.0, &[("c", n(20e-15))]);
    let rblb = b.add("el_resistor", "Rblb", 800.0, 240.0, &[("r", n(500.0))]);
    let cblb = b.add("el_capacitor", "Cblb", 800.0, 380.0, &[("c", n(20e-15))]);

    let mna1 = b.add("el_nmos", "MNA1", 320.0, 240.0, &[("preset", ch("Generic 180 nm NMOS")), ("w", n(1.0e-6)), ("l", n(180e-9))]);
    let mp1 = b.add("el_pmos", "MP1", 440.0, 160.0, &[("preset", ch("Generic 180 nm PMOS")), ("w", n(0.6e-6)), ("l", n(180e-9))]);
    let mn1 = b.add("el_nmos", "MN1", 440.0, 320.0, &[("preset", ch("Generic 180 nm NMOS")), ("w", n(2.0e-6)), ("l", n(180e-9))]);

    let mp2 = b.add("el_pmos", "MP2", 560.0, 160.0, &[("preset", ch("Generic 180 nm PMOS")), ("w", n(0.6e-6)), ("l", n(180e-9))]);
    let mn2 = b.add("el_nmos", "MN2", 560.0, 320.0, &[("preset", ch("Generic 180 nm NMOS")), ("w", n(2.0e-6)), ("l", n(180e-9))]);
    let mna2 = b.add("el_nmos", "MNA2", 680.0, 240.0, &[("preset", ch("Generic 180 nm NMOS")), ("w", n(1.0e-6)), ("l", n(180e-9))]);

    let vq = b.add("el_voltmeter", "Vq", 440.0, 440.0, &[]);
    let vqn = b.add("el_voltmeter", "Vqn", 560.0, 440.0, &[]);
    let gnd_l = b.add("el_ground", "GND1", 80.0, 420.0, &[]);
    let gnd_c = b.add("el_ground", "GND2", 500.0, 560.0, &[]);
    let gnd_r = b.add("el_ground", "GND3", 920.0, 420.0, &[]);

    // Supplies and grounds
    b.con(vdd, "n", gnd_l, "p");
    b.con(vwl, "n", gnd_l, "p");
    b.con(vbl, "n", gnd_l, "p");
    b.con(vblb, "n", gnd_r, "p");

    b.con(vdd, "p", mp1, "s");
    b.con(mp1, "s", mp1, "b");
    b.con(vdd, "p", mp2, "s");
    b.con(mp2, "s", mp2, "b");

    for m in [mn1, mn2] {
        b.con(m, "s", m, "b");
        b.con(m, "s", gnd_c, "p");
    }
    b.con(mna1, "b", gnd_c, "p");
    b.con(mna2, "b", gnd_c, "p");

    // Wordline & bitlines
    b.con(vwl, "p", mna1, "g");
    b.con(vwl, "p", mna2, "g");

    b.con(vbl, "p", rbl, "p");
    b.con(rbl, "n", mna1, "d");
    b.con(mna1, "d", cbl, "p");
    b.con(cbl, "n", gnd_l, "p");

    b.con(vblb, "p", rblb, "p");
    b.con(rblb, "n", mna2, "d");
    b.con(mna2, "d", cblb, "p");
    b.con(cblb, "n", gnd_r, "p");

    // Storage nodes Q (left) and QN (right)
    b.con(mp1, "d", mn1, "d");
    b.con(mn1, "d", mna1, "s");
    b.con(mn1, "d", mp2, "g");
    b.con(mp2, "g", mn2, "g");
    b.con(mn1, "d", vq, "p");
    b.con(vq, "n", gnd_c, "p");

    b.con(mp2, "d", mn2, "d");
    b.con(mn2, "d", mna2, "s");
    b.con(mn2, "d", mp1, "g");
    b.con(mp1, "g", mn1, "g");
    b.con(mn2, "d", vqn, "p");
    b.con(vqn, "n", gnd_c, "p");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.dc_sweep = DcSweepSettings {
        primary_comp: "Vbl".into(),
        primary_attr: "dc".into(),
        start: 1.8,
        stop: 0.0,
        steps: 91,
        log: false,
        secondary_enabled: false,
        ..Default::default()
    };
    s.t_end = 10e-9;
    s.dt = 10e-12;
    s.out_dt = 10e-12;
    s.gravity = [0.0; 3];
    b.p
}
