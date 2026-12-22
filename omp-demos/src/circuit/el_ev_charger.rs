use crate::prelude::*;

/// Power stage of an EV DC fast charger: active front-end rectifier + isolated dual active bridge, 480 V grid.
/// Shared by the case-parametric example and the set-point-step example.
pub(crate) enum Load {
    /// battery: EMF in series with an internal resistance of 0.2 Ω
    Battery { vbat: Value },
    /// constant-current electronic load drawing `amps` from the output (initial output voltage `v0`)
    Sink { amps: f64, v0: f64 },
}

pub(crate) fn charger(name: &str, description: &str, vset: Value, load: Load, set_ref: Option<FnSpec>) -> Project {
    let mut b = B::new(name, description);
    let sq3 = 3f64.sqrt();
    let vpk = 480.0 * 2f64.sqrt() / sq3; // phase peak of a 480 V (line-line RMS) grid
    let dev_afe = ("igbt", ch("Generic 1200 V / 150 A IGBT module (2 × 75 A)"));
    let dev_dab = ("mosfet", ch("Generic 1200 V / 360 A SiC MOSFET module (12 × 30 A)"));
    let sw = ch("Switching (PWM, power devices)");

    // ------------------------------------------------------------------ three-phase 480 V / 60 Hz grid (star, floating neutral)
    let mut grid = vec![];
    for (k, (ph, deg)) in [("a", 0.0), ("b", -120.0), ("c", 120.0)].into_iter().enumerate() {
        let y = 40.0 + 150.0 * k as f32;
        grid.push(b.add("el_vsource", &format!("Grid{}", ph.to_uppercase()), 960.0, y, &[("wave", ch("Sine")), ("amp", n(vpk)), ("freq", n(60.0)), ("phase", n(deg))]));
    }
    b.con(grid[0], "n", grid[1], "n");
    b.con(grid[1], "n", grid[2], "n");

    // ------------------------------------------------------------------ boost inductors, active front end, DC link
    let mut ind = vec![];
    for (k, ph) in ["a", "b", "c"].iter().enumerate() {
        let y = 40.0 + 150.0 * k as f32;
        ind.push(b.add("el_inductor", &format!("Lboost{}", ph.to_uppercase()), 780.0, y, &[("l", n(1e-3)), ("r", n(10e-3))]));
    }
    let afe = b.add(
        "el_inverter3",
        "AFE",
        580.0,
        150.0,
        &[("model", sw.clone()), ("device", ch("IGBT")), dev_afe, ("fsw", n(10e3)), ("dead", n(1e-6)), ("carrier", ch("Triangle (centre aligned)")), ("vdc_nom", n(800.0)), ("thermal", Value::Bool(false))],
    );
    let afe_ctl = b.add(
        "el_afe_ctrl",
        "AFE_Ctrl",
        400.0,
        150.0,
        &[("ref", f(FnSpec::Table { pts: vec![[0.0, 680.0], [0.015, 800.0]] })), ("l", n(1e-3)), ("r", n(10e-3)), ("c_dc", n(2e-3)), ("f_grid", n(60.0)), ("alpha_c", n(400.0)), ("alpha_v", n(40.0)), ("i_max", n(130.0))],
    );
    let cdc = b.add("el_capacitor", "Cdc", 580.0, 380.0, &[("c", n(2e-3)), ("ic", n(680.0))]);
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
    b.con(cdc, "n", g1, "p");

    // ------------------------------------------------------------------ dual active bridge: primary bridge, series inductance, HF transformer, secondary bridge
    let hb1 = b.add("el_hbridge", "HB1", 260.0, 380.0, &[("model", sw.clone()), ("device", ch("MOSFET")), dev_dab.clone(), ("fsw", n(20e3)), ("dead", n(1e-6)), ("thermal", Value::Bool(false))]);
    let lk = b.add("el_inductor", "Lk", 260.0, 560.0, &[("l", n(50e-6)), ("r", n(20e-3))]);
    let xf = b.add("el_ideal_transformer", "HFT", 420.0, 560.0, &[("ratio", n(0.8))]);
    let lm = b.add("el_inductor", "Lm", 420.0, 700.0, &[("l", n(5e-3))]);
    let hb2 = b.add("el_hbridge", "HB2", 580.0, 560.0, &[("model", sw), ("device", ch("MOSFET")), dev_dab, ("fsw", n(20e3)), ("dead", n(1e-6)), ("thermal", Value::Bool(false))]);
    let dab_ctl = b.add(
        "el_dab_ctrl",
        "DAB_Ctrl",
        420.0,
        400.0,
        &[("ref", set_ref.map(f).unwrap_or_else(|| vset.clone())), ("lk", n(50e-6)), ("ratio", n(0.8)), ("c_out", n(1e-3)), ("alpha_v", n(150.0)), ("i_max", n(80.0))],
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

    // ------------------------------------------------------------------ output: filter capacitor and the battery (EMF + internal resistance)
    let v_init = match &load {
        Load::Battery { vbat } => vbat.clone(),
        Load::Sink { v0, .. } => n(*v0),
    };
    let cout = b.add("el_capacitor", "Cout", 760.0, 560.0, &[("c", n(1e-3)), ("ic", v_init)]);
    let g2 = b.add("el_ground", "GND_out", 900.0, 700.0, &[]);
    b.con(hb2, "dcp", cout, "p");
    b.con(cout, "n", g2, "p");
    b.con(hb2, "dcn", g2, "p");
    match load {
        Load::Battery { vbat } => {
            let rbat = b.add("el_resistor", "Rbat", 900.0, 560.0, &[("r", n(0.2))]);
            let ebat = b.add("el_vsource", "Battery", 1040.0, 560.0, &[("dc", vbat)]);
            b.con(cout, "p", rbat, "p");
            b.con(rbat, "n", ebat, "p");
            b.con(ebat, "n", g2, "p");
        }
        Load::Sink { amps, .. } => {
            // the current flows out of p and returns into n: p at ground, n at the output node draws the current from the output
            let sink = b.add("el_isource", "Load", 900.0, 560.0, &[("dc", n(amps))]);
            b.con(sink, "n", cout, "p");
            b.con(sink, "p", g2, "p");
        }
    }

    // meters
    let vdc = b.add("el_voltmeter", "Vlink", 400.0, 380.0, &[]);
    b.con(vdc, "p", cdc, "p");
    b.con(vdc, "n", cdc, "n");
    let vout = b.add("el_voltmeter", "Vout", 760.0, 700.0, &[]);
    b.con(vout, "p", cout, "p");
    b.con(vout, "n", cout, "n");
    let _ = vset;

    b.note(960.0, -40.0, "3-phase 480 V / 60 Hz grid");
    b.note(580.0, -40.0, "Active front end (800 V DC link)");
    b.note(260.0, 300.0, "Dual active bridge, 20 kHz");
    b.note(900.0, 480.0, "DC output 150-1000 V");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    // 0.5 µs solver step: resolves the 1 µs dead times and the phase shift of the bridges to 0.02 of a half period
    s.circuit.step = 5e-7;
    s.t_end = 0.08;
    s.dt = 1e-5;
    s.out_dt = 1e-5;
    b.p
}

pub fn build() -> Project {
    let mut p = charger(
        "EV DC fast charger - active front end and dual active bridge",
        "Power stage of a ≈ 50 kW EV DC fast charger: 3-phase 480 V (line-line RMS) / 60 Hz grid → active front-end rectifier → 800 V DC link → isolated dual active bridge (DAB) DC-DC converter → regulated 150–1000 V battery output. \
Stage 1, active front end: three IGBT legs (generic 1200 V / 150 A modules of two 75 A IGBTs in parallel; rating check: the peak current, reached during the DC-link ramp-up, is ≈ 91 A in the 800 V case and ≈ 110 A in the 1000 V case, at most 130 A by the controller's current limit, and the blocking voltage is 800 V of 1200 V; 10 kHz centre-aligned SVPWM, 1 µs dead time) behind 1 mH / 10 mΩ boost inductors hold the DC link (2 mF, pre-charged to 680 V through the diodes, reference ramped to 800 V in 15 ms) at 800 V with unity power factor: a PLL on the grid voltages, a DC-voltage PI loop (40 Hz) giving the d-axis current reference and dq current PI loops (400 Hz) with decoupling. \
Stage 2, DAB: two SiC MOSFET full bridges (generic 1200 V / 360 A modules of twelve 30 A SiC MOSFETs in parallel, 20 kHz, 1 µs dead time; rating check: the primary bridge current peaks at ≈ 100 A (≈ 58 A rms) in the 800 V case (≈ 79 A / 60 A rms at 1000 V), but the circulating current grows as the output voltage falls below n·V_link: ≈ 150 A (≈ 74 A rms) at 400 V and ≈ 180 A in the 150 V case (≈ 225 A including the start-up transient), within the 360 A of the module, and the blocking voltage of 800–1000 V stays within the 1200 V rating (peak HB2 Vds ≈ 1003 V at 1000 V); the run log lists any device whose peak voltage or current exceeds its rating) around an ideal high-frequency transformer (turns ratio N1/N2 = 0.8, i.e. 800 V on the primary for 1000 V on the secondary) with 50 µH series inductance (20 mΩ) and a 5 mH magnetizing inductance. The secondary bridge lags the primary one by the phase shift D·(half period); the controller turns the output current command of its voltage PI loop (150 Hz bandwidth, 80 A limit) into D through the power-transfer law I = n·V1·D·(1 − D)/(2·f·L), the maximum transferable power V1·n·V2/(8·f·L) is 80 kW at 1000 V (D = 0.5) and 32 kW at 400 V, while 7–50 kW is used here. \
Load: a battery (EMF in series with 0.2 Ω) behind a 1 mF output capacitor; this is a power-stage bench: the battery is an electrical load only (no state of charge, heat or thermal management; the cell models with a thermal interface are 'EV battery module - drive-cycle heating and PID-controlled liquid cooling' and 'EV battery liquid cooling loop'), and the converter devices run without thermal networks; the output is regulated 10 V above the EMF, i.e. 50 A charging current. Case parameters [vset] / [vbat]: 400 V, 800 V and 1000 V output (a 150 V case is set up too: switch it on in Case Setup). \
Expected after ≈ 30 ms (800 V case): DC link 800 V (±0.5 V ripple), output within 0.3 V of the setpoint (±0.2 V ripple), phase shift ≈ 34°, 40 kW from the grid (iq ≈ 0, d-axis current ≈ 68 A) for 39 kW delivered, i.e. ≈ 97.5 % including the device conduction and switching losses of the three bridges (≈ 95.5 % at 400 V with 20 kW from the grid, ≈ 98 % at 1000 V with 50 kW, ≈ 87 % in the 150 V case with 7.9 kW). Read the DC link (Cdc, Vlink) and output voltages (Cout, Vout), the controller channels (id / iq, power, phase shift in degrees), the phase currents (Lboost…), the transformer current (Lk) and the losses of AFE / HB1 / HB2. The grid is an ideal stiff source and there is no EMI filter; the two grounds are only references (the transformer isolates the output).",
        Value::Param("vset".into()),
        Load::Battery { vbat: Value::Param("vbat".into()) },
        None,
    );
    p.cases.cases = vec![
        Case { name: "400 V".into(), active: true },
        Case { name: "800 V".into(), active: true },
        Case { name: "1000 V".into(), active: true },
        Case { name: "150 V".into(), active: false },
    ];
    p.cases.params = vec![
        CaseParam { name: "vset".into(), unit: "V".into(), description: "output voltage setpoint".into(), values: vec![400.0, 800.0, 1000.0, 150.0] },
        CaseParam { name: "vbat".into(), unit: "V".into(), description: "battery EMF".into(), values: vec![390.0, 790.0, 990.0, 140.0] },
    ];
    p
}
