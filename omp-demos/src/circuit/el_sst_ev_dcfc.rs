//! Power cell of a modular solid-state transformer (SST) for an EV DC fast charger, shared by the four SST examples
//! (`el_sst_ev_dcfc`, `el_sst_ev_dcfc_load_step`, `opt_sst_dab_design`, `opt_sst_afe_filter`).
//!
//! A medium-voltage (MV) SST stacks N identical power cells in series on every phase of the MV grid (input-series,
//! output-parallel, ISOP): each cell sees 1/N of the MV phase voltage and the full line current, and the N isolated
//! DC outputs are paralleled on the vehicle bus. The map holds one cell-equivalent, i.e. the three cells of the three
//! phases at the same position of the stack, driven by a balanced three-phase source of V_LL/N (line-line RMS):
//! grid → boost inductors → two-level active front end (AFE) → 800 V DC link → dual active bridge (DAB) with a
//! high-frequency transformer → 150-1000 V battery. The double-line-frequency power pulsation of single-phase cells
//! is not modeled (the three-phase equivalent has constant power); the cabinet is N times this cell.

use crate::prelude::*;

pub(crate) enum Load {
    /// battery: EMF in series with the internal resistance seen by one cell (the pack resistance times N)
    Battery { vbat: Value, r: Value },
    /// constant-current electronic load
    SinkDc { amps: Value },
    /// electronic load with a piecewise-linear current profile
    SinkFn { pts: Vec<[f64; 2]> },
}

pub(crate) struct Cell {
    /// phase-peak voltage of the grid source of one cell: V_LL / N · √(2/3)
    pub amp: Value,
    /// boost inductance and its winding resistance per phase
    pub l_boost: Value,
    pub r_boost: Value,
    /// AFE switching frequency
    pub f_afe: Value,
    /// turns ratio N1/N2 of the HF transformer, series inductance (+ resistance) on the primary, DAB switching frequency
    pub ratio: Value,
    pub lk: Value,
    pub lk_r: Value,
    pub f_dab: Value,
    /// DAB output voltage reference and initial output capacitor voltage
    pub vset: Value,
    pub v_init: Value,
    pub load: Load,
    /// map notes: MV grid of the cell and the output
    pub grid_label: String,
    pub out_label: String,
    pub t_end: f64,
}

pub(crate) fn sst_cell(name: &str, description: &str, c: Cell) -> Project {
    let mut b = B::new(name, description);
    let dev_afe = ("igbt", ch("Generic 1200 V / 150 A IGBT module (2 × 75 A)"));
    let dev_dab = ("mosfet", ch("Generic 1200 V / 360 A SiC MOSFET module (12 × 30 A)"));
    let sw = ch("Switching (PWM, power devices)");

    // ------------------------------------------------------------------ MV grid, 1/N slice (star, floating neutral)
    let mut grid = vec![];
    for (k, (ph, deg)) in [("A", 0.0), ("B", -120.0), ("C", 120.0)].into_iter().enumerate() {
        let y = 40.0 + 150.0 * k as f32;
        grid.push(b.add("el_vsource", &format!("Grid{ph}"), 960.0, y, &[("wave", ch("Sine")), ("amp", c.amp.clone()), ("freq", n(60.0)), ("phase", n(deg))]));
    }
    b.con(grid[0], "n", grid[1], "n");
    b.con(grid[1], "n", grid[2], "n");

    // ------------------------------------------------------------------ boost inductors, active front end, DC link
    let mut ind = vec![];
    for (k, ph) in ["A", "B", "C"].iter().enumerate() {
        let y = 40.0 + 150.0 * k as f32;
        ind.push(b.add("el_inductor", &format!("Lboost{ph}"), 780.0, y, &[("l", c.l_boost.clone()), ("r", c.r_boost.clone())]));
    }
    let afe = b.add(
        "el_inverter3",
        "AFE",
        580.0,
        150.0,
        &[("model", sw.clone()), ("device", ch("IGBT")), dev_afe, ("fsw", c.f_afe.clone()), ("dead", n(1e-6)), ("carrier", ch("Triangle (centre aligned)")), ("vdc_nom", n(800.0)), ("thermal", Value::Bool(false))],
    );
    let afe_ctl = b.add(
        "el_afe_ctrl",
        "AFE_Ctrl",
        400.0,
        150.0,
        &[
            ("ref", f(FnSpec::Table { pts: vec![[0.0, 680.0], [0.015, 800.0]] })),
            ("l", c.l_boost.clone()),
            ("r", c.r_boost.clone()),
            ("c_dc", n(2e-3)),
            ("f_grid", n(60.0)),
            ("alpha_c", n(400.0)),
            ("alpha_v", n(40.0)),
            ("i_max", n(130.0)),
        ],
    );
    let cdc = b.add("el_capacitor", "Cdc", 580.0, 380.0, &[("c", n(2e-3)), ("ic", n(680.0))]);
    let vlink = b.add("el_voltmeter", "Vlink", 400.0, 380.0, &[]);
    let g1 = b.add("el_ground", "GND_grid", 580.0, 520.0, &[]);
    for k in 0..3 {
        b.con(grid[k], "p", ind[k], "p");
        b.con(ind[k], "n", afe, ["a", "b", "c"][k]);
        b.con(afe_ctl, ["a", "b", "c"][k], grid[k], "p");
    }
    b.con(afe_ctl, "n", grid[0], "n");
    b.con(afe_ctl, "cmd", afe, "cmd");
    b.con(afe, "dcp", cdc, "p");
    b.con(afe, "dcn", cdc, "n");
    b.con(vlink, "p", cdc, "p");
    b.con(vlink, "n", cdc, "n");
    b.con(cdc, "n", g1, "p");

    // ------------------------------------------------------------------ dual active bridge with the HF transformer
    let hb1 = b.add("el_hbridge", "HB1", 260.0, 380.0, &[("model", sw.clone()), ("device", ch("MOSFET")), dev_dab.clone(), ("fsw", c.f_dab.clone()), ("dead", n(1e-6)), ("thermal", Value::Bool(false))]);
    let lk = b.add("el_inductor", "Lk", 260.0, 560.0, &[("l", c.lk.clone()), ("r", c.lk_r.clone())]);
    let xf = b.add("el_ideal_transformer", "HFT", 420.0, 560.0, &[("ratio", c.ratio.clone())]);
    let lm = b.add("el_inductor", "Lm", 420.0, 700.0, &[("l", n(5e-3))]);
    let hb2 = b.add("el_hbridge", "HB2", 580.0, 560.0, &[("model", sw), ("device", ch("MOSFET")), dev_dab, ("fsw", c.f_dab.clone()), ("dead", n(1e-6)), ("thermal", Value::Bool(false))]);
    let dab_ctl = b.add(
        "el_dab_ctrl",
        "DAB_Ctrl",
        420.0,
        400.0,
        &[("ref", c.vset.clone()), ("lk", c.lk.clone()), ("ratio", c.ratio.clone()), ("c_out", n(1e-3)), ("alpha_v", n(150.0)), ("i_max", n(80.0))],
    );
    b.con(afe, "dcp", hb1, "dcp");
    b.con(afe, "dcn", hb1, "dcn");
    b.con(hb1, "a", lk, "p");
    b.con(lk, "n", xf, "p1");
    b.con(hb1, "b", xf, "n1");
    b.con(lm, "p", xf, "p1");
    b.con(lm, "n", xf, "n1");
    b.con(xf, "p2", hb2, "a");
    b.con(xf, "n2", hb2, "b");
    b.con(dab_ctl, "pri", hb1, "cmd");
    b.con(dab_ctl, "cmd", hb2, "cmd");

    // ------------------------------------------------------------------ output capacitor, output ammeter, battery or electronic load
    let cout = b.add("el_capacitor", "Cout", 760.0, 560.0, &[("c", n(1e-3)), ("ic", c.v_init.clone())]);
    let iout = b.add("el_ammeter", "Iout", 900.0, 560.0, &[]);
    let vout = b.add("el_voltmeter", "Vout", 760.0, 700.0, &[]);
    let g2 = b.add("el_ground", "GND_out", 900.0, 700.0, &[]);
    b.con(hb2, "dcp", cout, "p");
    b.con(cout, "n", g2, "p");
    b.con(hb2, "dcn", g2, "p");
    b.con(vout, "p", cout, "p");
    b.con(vout, "n", cout, "n");
    b.con(cout, "p", iout, "p");
    match c.load {
        Load::Battery { vbat, r } => {
            let rbat = b.add("el_resistor", "Rbat", 1040.0, 560.0, &[("r", r)]);
            let ebat = b.add("el_vsource", "Battery", 1180.0, 560.0, &[("dc", vbat)]);
            b.con(iout, "n", rbat, "p");
            b.con(rbat, "n", ebat, "p");
            b.con(ebat, "n", g2, "p");
        }
        Load::SinkDc { amps } => {
            // the current flows out of p and returns into n: p at ground, n at the output node draws the current from the output
            let sink = b.add("el_isource", "Load", 1040.0, 560.0, &[("dc", amps)]);
            b.con(sink, "n", iout, "n");
            b.con(sink, "p", g2, "p");
        }
        Load::SinkFn { pts } => {
            let sink = b.add("el_isource", "Load", 1040.0, 560.0, &[("wave", ch("Function")), ("fn", f(FnSpec::Table { pts }))]);
            b.con(sink, "n", iout, "n");
            b.con(sink, "p", g2, "p");
        }
    }

    b.note(960.0, -40.0, &c.grid_label);
    b.note(580.0, -40.0, "Active front end (800 V DC link)");
    b.note(260.0, 300.0, "Dual active bridge with HF transformer");
    b.note(900.0, 480.0, &c.out_label);

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    // 0.5 µs solver step: resolves the 1 µs dead times and the phase shift of the bridges
    s.circuit.step = 5e-7;
    s.t_end = c.t_end;
    s.dt = 1e-5;
    s.out_dt = 1e-5;
    b.p
}

/// 4.16 kV grid, nine cells per phase (462 V line-line per cell), five parametric cases.
///
/// DAB single-phase-shift law I2 = n V1 D (1 - D) / (2 f L) with n = 0.8, V1 = 800 V, f = 20 kHz, L = 50 uH, so
/// D (1 - D) = I2 / 320, independent of the output voltage (loss-free): D = 0.169 (30.5 deg) at 45 A, 0.194
/// (34.9 deg) at 50 A, 0.146 (26.3 deg) at 40 A. The maximum transferable power V1 n V2 / (8 f L) is 16.7 kW at
/// 209 V, 32.8 kW at 410 V and 64.8 kW at 810 V, so D < 0.45 everywhere. The cell current is
/// I = (vset - vbat) / (r_pack n_cell).
///
/// Grid side (balanced three-phase, P = 1.5 e_d i_d with the PLL phase voltage e_d = 377 V peak, unity power factor,
/// i_q ~ 0): at 800 V, i_d ~ 72 A peak = 51 A rms in the MV line (9 cells * 40.8 kW = 367 kW; I = 367 kW /
/// (sqrt(3) 4.16 kV) = 51 A). With the sag the AFE voltage demand stays inside the linear range
/// 0.95 * 800 / sqrt(3) = 439 V.
pub fn build() -> Project {
    let mut p = sst_cell(
        "SST EV DC fast charger - 4.16 kV grid, 9 series cells, 150-1000 V cases",
        "How much current does the medium-voltage line carry, and how efficient is each cell, when a solid-state transformer charges 200 to 1000 V vehicles? The plots show DC link, output voltage and current, phase shift and grid power.\n\n\
Model: a solid-state transformer (SST) charger on a 4.16 kV (line-line RMS, 60 Hz) grid, ≈ 360 kW per cabinet. N = 9 identical cells are in series on every phase (4160 V / 9 = 462 V line-line, 377 V phase peak per cell, full line current); their isolated DC outputs are paralleled on the vehicle bus (cabinet power = 9 · cell power, battery current = 9 · cell current). The map holds one cell-equivalent, the three cells at one position of the stack, as a balanced three-phase power cell.\n\n\
Cell: 1 mH / 10 mΩ boost inductors (about 7 % of the cell base impedance) → two-level active front end (1200 V / 150 A IGBT modules, 10 kHz SVPWM, PLL + DC-link PI + dq current loops) → 800 V DC link (2 mF, pre-charged to 680 V, ramped to 800 V in 15 ms) → dual active bridge (DAB: two 1200 V SiC MOSFET bridges at 20 kHz, 50 µH, N1/N2 = 0.8, 5 mH magnetizing inductance) → 1 mF output capacitor → battery (EMF with 0.2 Ω / 9 = 22.2 mΩ, which is 0.2 Ω seen by one cell).\n\n\
Cases (parameters [v_mv] [n_cell] [vbat] [vset] [r_pack]): 200 V / 400 A, 400 V / 450 A, 800 V / 450 A, 1000 V / 360 A cabinet current, and 800 V / 450 A with the grid 15 % low (3536 V). The cell output is regulated to [vset] = [vbat] + R·I, so the cell current is 45, 50, 50, 40, 50 A.\n\n\
Checks, loss-free: phase shift D·180° = 30.5° at 45 A, 34.9° at 50 A and 26.3° at 40 A, independent of the output voltage; the cells run at 56 %, 62.5 % and 50 % of the maximum transferable power. Output per cell 9.4 / 20.5 / 40.5 / 40.3 / 40.5 kW, i.e. 85 / 185 / 365 / 363 / 365 kW per cabinet.\n\n\
Grid side and efficiency (run): at 800 V the cell takes ≈ 40.8 kW (97.6 %), i.e. 72 A peak = 51 A rms in the MV line; with the 15 % sag ≈ 61 A rms (86 A peak, inside the 130 A limit). The efficiency is ≈ 94 % at 200 V (≈ 9.8 kW from the grid), ≈ 97 % at 400 V (≈ 20.8 kW) and ≈ 98 % at 1000 V (≈ 40.6 kW).\n\n\
Read after ≈ 30 ms: DC link (Cdc, Vlink) 800 V ± 0.5 V, output (Cout, Vout) within a volt of [vset], phase shift in DAB_Ctrl within a few degrees of the loss-free value, power from the grid (AFE_Ctrl active power, GridA-C power delivered), output power (Iout) and the loss channels of AFE / HB1 / HB2.\n\n\
Limits: a power-stage bench. The double-line-frequency power pulsation of single-phase cells is not modelled; the battery is an EMF with its cell share of the pack resistance, an electrical load only (no state of charge, heat or thermal management); the devices run without thermal networks; the grid is an ideal stiff source (no MV line impedance, no input filter); the ground symbols are references only (the HF transformer isolates the output).",
        Cell {
            amp: Value::Param("v_mv * sqrt(2 / 3) / n_cell".into()),
            l_boost: n(1e-3),
            r_boost: n(10e-3),
            f_afe: n(10e3),
            ratio: n(0.8),
            lk: n(50e-6),
            lk_r: n(20e-3),
            f_dab: n(20e3),
            vset: Value::Param("vset".into()),
            v_init: Value::Param("vbat".into()),
            load: Load::Battery { vbat: Value::Param("vbat".into()), r: Value::Param("r_pack * n_cell".into()) },
            grid_label: "4.16 kV MV grid, one of 9 series cells (462 V L-L)".into(),
            out_label: "Battery 150-1000 V (cell share of the pack)".into(),
            t_end: 0.05,
        },
    );
    let r_pack = 0.2 / 9.0;
    p.cases.cases = vec![
        Case::new("200 V / 400 A (85 kW)"),
        Case::new("400 V / 450 A (185 kW)"),
        Case::new("800 V / 450 A (365 kW)"),
        Case::new("1000 V / 360 A (363 kW)"),
        Case::new("800 V / 450 A, MV grid -15 %"),
    ];
    p.cases.params = vec![
        CaseParam { name: "v_mv".into(), unit: "V".into(), description: "medium-voltage grid, line-line RMS".into(), values: vec![4160.0, 4160.0, 4160.0, 4160.0, 3536.0] },
        CaseParam { name: "n_cell".into(), unit: "-".into(), description: "series cells per phase".into(), values: vec![9.0; 5] },
        CaseParam { name: "vbat".into(), unit: "V".into(), description: "battery EMF".into(), values: vec![200.0, 400.0, 800.0, 1000.0, 800.0] },
        CaseParam { name: "vset".into(), unit: "V".into(), description: "DAB output voltage setpoint".into(), values: vec![209.0, 410.0, 810.0, 1008.0, 810.0] },
        CaseParam { name: "r_pack".into(), unit: "Ω".into(), description: "battery pack internal resistance".into(), values: vec![r_pack; 5] },
    ];
    p
}
