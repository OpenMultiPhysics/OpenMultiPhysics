//! Semiconductor device data in the style of datasheet databases (transistordatabase): channel
//! resistance / saturation voltage with temperature coefficients, body / free-wheeling diode,
//! switching energies Eon / Eoff / Err (scaled with current, voltage and temperature),
//! a Foster thermal impedance, plus a few generic built-in presets (typical order-of-magnitude
//! values, not taken from any manufacturer's datasheet).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwitchKind {
    /// ideal controlled switch (R_on / G_off), optional anti-parallel diode
    Ideal,
    /// MOSFET: bidirectional channel resistance R_ds,on(Tj) and body diode
    Mosfet,
    /// IGBT: unidirectional V_ce0 + r_ce·i channel and free-wheeling diode
    Igbt,
    /// a diode only (anode = source pin, cathode = drain pin)
    Diode,
}

/// Forward model of a diode (piecewise linear): v = vf(Tj) + rd(Tj)·i.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiodeSpec {
    pub vf: f64,
    pub rd: f64,
    /// threshold voltage temperature coefficient [V/K]
    pub tc_vf: f64,
    /// relative resistance temperature coefficient [1/K]
    pub tc_rd: f64,
}

/// Switching energy model: E = E_ref · (|i| / i_ref)^ke · (|v| / v_ref)^kv · (1 + tc_e·(Tj − t_ref)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LossSpec {
    pub e_on: f64,
    pub e_off: f64,
    /// diode reverse recovery energy
    pub e_rr: f64,
    pub i_ref: f64,
    pub v_ref: f64,
    pub ke: f64,
    pub kv: f64,
    pub tc_e: f64,
    pub t_ref: f64,
}

impl LossSpec {
    pub const NONE: LossSpec = LossSpec { e_on: 0.0, e_off: 0.0, e_rr: 0.0, i_ref: 1.0, v_ref: 1.0, ke: 1.0, kv: 1.0, tc_e: 0.0, t_ref: 25.0 };
    pub fn scale(&self, i: f64, v: f64, tj: f64) -> f64 {
        let i = i.abs() / self.i_ref.max(1e-12);
        let v = v.abs() / self.v_ref.max(1e-12);
        i.powf(self.ke) * v.powf(self.kv) * (1.0 + self.tc_e * (tj - self.t_ref)).max(0.0)
    }
    pub fn turn_on(&self, i: f64, v: f64, tj: f64) -> f64 {
        self.e_on * self.scale(i, v, tj)
    }
    pub fn turn_off(&self, i: f64, v: f64, tj: f64) -> f64 {
        self.e_off * self.scale(i, v, tj)
    }
    pub fn recovery(&self, i: f64, v: f64, tj: f64) -> f64 {
        self.e_rr * self.scale(i, v, tj)
    }
}

/// Two-stage Foster thermal impedance junction → case plus a case → ambient (heat sink, 1 s time constant) stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThermalSpec {
    /// junction-to-case steady-state resistance [K/W] (0: no thermal model, Tj = ambient)
    pub r_jc: f64,
    pub tau1: f64,
    pub tau2: f64,
    /// share of r_jc in the first Foster stage
    pub frac1: f64,
    /// case-to-ambient resistance (heat sink) [K/W]
    pub r_ca: f64,
    /// temperature feedback on the electrical parameters
    pub feedback: bool,
}

impl ThermalSpec {
    pub const NONE: ThermalSpec = ThermalSpec { r_jc: 0.0, tau1: 1e-3, tau2: 1e-1, frac1: 0.6, r_ca: 0.0, feedback: true };
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwitchSpec {
    pub kind: SwitchKind,
    /// gate threshold voltage (gate-pin driven)
    pub v_th: f64,
    /// MOSFET / ideal channel resistance at `t_ref`, relative tempco
    pub r_on: f64,
    pub tc_r: f64,
    /// IGBT saturation voltage threshold and slope resistance at `t_ref`
    pub v_ce0: f64,
    pub r_ce: f64,
    pub tc_vce: f64,
    pub g_off: f64,
    pub diode: Option<DiodeSpec>,
    pub loss: LossSpec,
    pub thermal: ThermalSpec,
    /// blocking voltage / rated current (documentation and checks)
    pub v_max: f64,
    pub i_nom: f64,
}

impl SwitchSpec {
    /// Ideal switch: R_on = 1 mΩ, no losses.
    pub fn ideal() -> SwitchSpec {
        SwitchSpec {
            kind: SwitchKind::Ideal,
            v_th: 2.5,
            r_on: 1e-3,
            tc_r: 0.0,
            v_ce0: 0.0,
            r_ce: 0.0,
            tc_vce: 0.0,
            g_off: 1e-9,
            diode: None,
            loss: LossSpec::NONE,
            thermal: ThermalSpec::NONE,
            v_max: f64::INFINITY,
            i_nom: f64::INFINITY,
        }
    }
    pub fn diode(vf: f64, rd: f64) -> SwitchSpec {
        SwitchSpec { kind: SwitchKind::Diode, diode: Some(DiodeSpec { vf, rd, tc_vf: 0.0, tc_rd: 0.0 }), ..SwitchSpec::ideal() }
    }
}

pub const MOSFET_PRESETS: &[&str] = &["Custom", "Generic 100 V / 40 A Si MOSFET", "Generic 650 V / 30 A Si MOSFET", "Generic 1200 V / 30 A SiC MOSFET", "Generic 1200 V / 120 A SiC MOSFET module (4 × 30 A)", "Generic 1200 V / 360 A SiC MOSFET module (12 × 30 A)"];
pub const IGBT_PRESETS: &[&str] = &["Custom", "Generic 600 V / 50 A IGBT", "Generic 1200 V / 75 A IGBT", "Generic 1200 V / 150 A IGBT module (2 × 75 A)"];
pub const DIODE_PRESETS: &[&str] = &["Custom", "Ideal (0.7 V)", "Generic 40 V / 10 A Schottky", "Generic 600 V / 15 A fast recovery", "Generic 1200 V / 30 A SiC Schottky"];

/// Built-in generic device data.
pub fn preset(name: &str) -> Option<SwitchSpec> {
    let mos = |v_max: f64, i_nom: f64, r_on: f64, tc_r: f64, vf: f64, rd: f64, e_on: f64, e_off: f64, e_rr: f64, i_ref: f64, v_ref: f64, rth: f64| SwitchSpec {
        kind: SwitchKind::Mosfet,
        v_th: 4.0,
        r_on,
        tc_r,
        diode: Some(DiodeSpec { vf, rd, tc_vf: -2e-3, tc_rd: 0.003 }),
        loss: LossSpec { e_on, e_off, e_rr, i_ref, v_ref, ke: 1.1, kv: 1.0, tc_e: 0.002, t_ref: 25.0 },
        thermal: ThermalSpec { r_jc: rth, tau1: 2e-3, tau2: 0.05, frac1: 0.6, r_ca: 0.0, feedback: true },
        v_max,
        i_nom,
        ..SwitchSpec::ideal()
    };
    let igbt = |v_max: f64, i_nom: f64, v_ce0: f64, r_ce: f64, vf: f64, rd: f64, e_on: f64, e_off: f64, e_rr: f64, v_ref: f64, rth: f64| SwitchSpec {
        kind: SwitchKind::Igbt,
        v_th: 5.5,
        v_ce0,
        r_ce,
        tc_vce: 1e-3,
        tc_r: 0.004,
        diode: Some(DiodeSpec { vf, rd, tc_vf: -1.5e-3, tc_rd: 0.003 }),
        loss: LossSpec { e_on, e_off, e_rr, i_ref: i_nom, v_ref, ke: 1.0, kv: 1.3, tc_e: 0.003, t_ref: 25.0 },
        thermal: ThermalSpec { r_jc: rth, tau1: 5e-3, tau2: 0.1, frac1: 0.6, r_ca: 0.0, feedback: true },
        v_max,
        i_nom,
        ..SwitchSpec::ideal()
    };
    Some(match name {
        "Generic 100 V / 40 A Si MOSFET" => mos(100.0, 40.0, 0.015, 0.006, 0.8, 0.01, 40e-6, 30e-6, 8e-6, 40.0, 50.0, 1.2),
        "Generic 650 V / 30 A Si MOSFET" => mos(650.0, 30.0, 0.09, 0.008, 0.9, 0.04, 120e-6, 40e-6, 25e-6, 15.0, 400.0, 0.8),
        "Generic 1200 V / 30 A SiC MOSFET" => mos(1200.0, 30.0, 0.08, 0.004, 3.2, 0.06, 450e-6, 150e-6, 20e-6, 20.0, 800.0, 0.7),
        "Generic 600 V / 50 A IGBT" => igbt(600.0, 50.0, 0.9, 0.018, 1.0, 0.012, 1.2e-3, 1.5e-3, 0.6e-3, 300.0, 0.6),
        "Generic 1200 V / 75 A IGBT" => igbt(1200.0, 75.0, 1.0, 0.014, 1.1, 0.010, 5.5e-3, 6.0e-3, 3.0e-3, 600.0, 0.35),
        // n devices of the single-device data in parallel, sharing the current equally: n·i_nom, r/n, n·E at n·i_ref
        // (E = n·E_ref·((i/n)/i_ref)^ke), R_th,jc/n (every die at the same junction temperature)
        "Generic 1200 V / 120 A SiC MOSFET module (4 × 30 A)" => mos(1200.0, 120.0, 0.02, 0.004, 3.2, 0.015, 1.8e-3, 0.6e-3, 80e-6, 80.0, 800.0, 0.175),
        "Generic 1200 V / 360 A SiC MOSFET module (12 × 30 A)" => mos(1200.0, 360.0, 0.08 / 12.0, 0.004, 3.2, 0.06 / 12.0, 5.4e-3, 1.8e-3, 240e-6, 240.0, 800.0, 0.7 / 12.0),
        "Generic 1200 V / 150 A IGBT module (2 × 75 A)" => igbt(1200.0, 150.0, 1.0, 0.007, 1.1, 0.005, 11.0e-3, 12.0e-3, 6.0e-3, 600.0, 0.175),
        _ => return None,
    })
}

/// Diode preset (kind `Diode`).
pub fn diode_preset(name: &str) -> Option<SwitchSpec> {
    let d = |vf: f64, rd: f64, tc_vf: f64, e_rr: f64, i_ref: f64, v_ref: f64, v_max: f64, i_nom: f64, rth: f64| SwitchSpec {
        kind: SwitchKind::Diode,
        diode: Some(DiodeSpec { vf, rd, tc_vf, tc_rd: 0.003 }),
        loss: LossSpec { e_rr, i_ref, v_ref, ke: 1.0, kv: 1.0, tc_e: 0.002, ..LossSpec::NONE },
        thermal: ThermalSpec { r_jc: rth, tau1: 3e-3, tau2: 0.08, frac1: 0.6, r_ca: 0.0, feedback: true },
        v_max,
        i_nom,
        ..SwitchSpec::ideal()
    };
    Some(match name {
        "Ideal (0.7 V)" => SwitchSpec::diode(0.7, 1e-3),
        "Generic 40 V / 10 A Schottky" => d(0.35, 0.012, -1.5e-3, 0.0, 10.0, 20.0, 40.0, 10.0, 2.5),
        "Generic 600 V / 15 A fast recovery" => d(1.0, 0.03, -2e-3, 30e-6, 15.0, 400.0, 600.0, 15.0, 1.6),
        "Generic 1200 V / 30 A SiC Schottky" => d(1.0, 0.04, 1.5e-3, 5e-6, 30.0, 600.0, 1200.0, 30.0, 0.9),
        _ => return None,
    })
}

/// Least-squares line v = v0 + r·i through a conduction curve of (current, voltage) points
/// (the linearized model of datasheet curves). Returns (v0, r); points below 1 % of the
/// largest current are ignored. With a single point the line goes through the origin.
pub fn linearize(pts: &[[f64; 2]]) -> (f64, f64) {
    let imax = pts.iter().map(|p| p[0].abs()).fold(0.0, f64::max);
    let p: Vec<&[f64; 2]> = pts.iter().filter(|q| q[0].abs() >= 0.01 * imax && q[0] > 0.0).collect();
    match p.len() {
        0 => (0.0, 1e-3),
        1 => (0.0, p[0][1] / p[0][0]),
        n => {
            let nf = n as f64;
            let (si, sv) = (p.iter().map(|q| q[0]).sum::<f64>(), p.iter().map(|q| q[1]).sum::<f64>());
            let (sii, siv) = (p.iter().map(|q| q[0] * q[0]).sum::<f64>(), p.iter().map(|q| q[0] * q[1]).sum::<f64>());
            let den = nf * sii - si * si;
            if den.abs() < 1e-300 {
                return (0.0, sv / si);
            }
            let r = (nf * siv - si * sv) / den;
            let v0 = (sv - r * si) / nf;
            (v0.max(0.0), r.max(1e-6))
        }
    }
}
