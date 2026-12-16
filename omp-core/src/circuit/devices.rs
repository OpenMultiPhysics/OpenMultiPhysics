//! Semiconductor device data in the style of datasheet databases (`omp-device/v1` open JSON
//! schema), clean-room logic MOSFET (NMOS/PMOS) and BJT (NPN/PNP) parameter sets, plus built-in
//! generic presets (typical order-of-magnitude values, not taken from any manufacturer's
//! datasheet).

use serde::{Deserialize, Serialize};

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
    pub const NONE: LossSpec =
        LossSpec { e_on: 0.0, e_off: 0.0, e_rr: 0.0, i_ref: 1.0, v_ref: 1.0, ke: 1.0, kv: 1.0, tc_e: 0.0, t_ref: 25.0 };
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
    pub const NONE: ThermalSpec =
        ThermalSpec { r_jc: 0.0, tau1: 1e-3, tau2: 1e-1, frac1: 0.6, r_ca: 0.0, feedback: true };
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
        SwitchSpec {
            kind: SwitchKind::Diode,
            diode: Some(DiodeSpec { vf, rd, tc_vf: 0.0, tc_rd: 0.0 }),
            ..SwitchSpec::ideal()
        }
    }
}

pub const MOSFET_PRESETS: &[&str] = &[
    "Custom",
    "Generic 100 V / 40 A Si MOSFET",
    "Generic 650 V / 30 A Si MOSFET",
    "Generic 1200 V / 30 A SiC MOSFET",
    "Generic 1200 V / 120 A SiC MOSFET module (4 × 30 A)",
    "Generic 1200 V / 360 A SiC MOSFET module (12 × 30 A)",
    "Generic 1200 V / 1200 A SiC MOSFET module (40 × 30 A)",
];
pub const IGBT_PRESETS: &[&str] = &[
    "Custom",
    "Generic 600 V / 50 A IGBT",
    "Generic 1200 V / 75 A IGBT",
    "Generic 1200 V / 150 A IGBT module (2 × 75 A)",
];
pub const DIODE_PRESETS: &[&str] = &[
    "Custom",
    "Ideal (0.7 V)",
    "Generic 40 V / 10 A Schottky",
    "Generic 600 V / 15 A fast recovery",
    "Generic 1200 V / 30 A SiC Schottky",
];

/// Built-in generic device data.
pub fn preset(name: &str) -> Option<SwitchSpec> {
    let mos = |v_max: f64,
               i_nom: f64,
               r_on: f64,
               tc_r: f64,
               vf: f64,
               rd: f64,
               e_on: f64,
               e_off: f64,
               e_rr: f64,
               i_ref: f64,
               v_ref: f64,
               rth: f64| SwitchSpec {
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
    let igbt = |v_max: f64,
                i_nom: f64,
                v_ce0: f64,
                r_ce: f64,
                vf: f64,
                rd: f64,
                e_on: f64,
                e_off: f64,
                e_rr: f64,
                v_ref: f64,
                rth: f64| SwitchSpec {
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
        "Generic 100 V / 40 A Si MOSFET" => {
            mos(100.0, 40.0, 0.015, 0.006, 0.8, 0.01, 40e-6, 30e-6, 8e-6, 40.0, 50.0, 1.2)
        }
        "Generic 650 V / 30 A Si MOSFET" => {
            mos(650.0, 30.0, 0.09, 0.008, 0.9, 0.04, 120e-6, 40e-6, 25e-6, 15.0, 400.0, 0.8)
        }
        "Generic 1200 V / 30 A SiC MOSFET" => {
            mos(1200.0, 30.0, 0.08, 0.004, 3.2, 0.06, 450e-6, 150e-6, 20e-6, 20.0, 800.0, 0.7)
        }
        "Generic 600 V / 50 A IGBT" => igbt(600.0, 50.0, 0.9, 0.018, 1.0, 0.012, 1.2e-3, 1.5e-3, 0.6e-3, 300.0, 0.6),
        "Generic 1200 V / 75 A IGBT" => igbt(1200.0, 75.0, 1.0, 0.014, 1.1, 0.010, 5.5e-3, 6.0e-3, 3.0e-3, 600.0, 0.35),
        // n devices of the single-device data in parallel, sharing the current equally: n·i_nom, r/n, n·E at n·i_ref
        // (E = n·E_ref·((i/n)/i_ref)^ke), R_th,jc/n (every die at the same junction temperature)
        "Generic 1200 V / 120 A SiC MOSFET module (4 × 30 A)" => {
            mos(1200.0, 120.0, 0.02, 0.004, 3.2, 0.015, 1.8e-3, 0.6e-3, 80e-6, 80.0, 800.0, 0.175)
        }
        "Generic 1200 V / 360 A SiC MOSFET module (12 × 30 A)" => {
            mos(1200.0, 360.0, 0.08 / 12.0, 0.004, 3.2, 0.06 / 12.0, 5.4e-3, 1.8e-3, 240e-6, 240.0, 800.0, 0.7 / 12.0)
        }
        "Generic 1200 V / 1200 A SiC MOSFET module (40 × 30 A)" => {
            mos(1200.0, 1200.0, 0.08 / 40.0, 0.004, 3.2, 0.06 / 40.0, 18.0e-3, 6.0e-3, 800e-6, 800.0, 800.0, 0.7 / 40.0)
        }
        "Generic 1200 V / 150 A IGBT module (2 × 75 A)" => {
            igbt(1200.0, 150.0, 1.0, 0.007, 1.1, 0.005, 11.0e-3, 12.0e-3, 6.0e-3, 600.0, 0.175)
        }
        _ => return None,
    })
}

/// Diode preset (kind `Diode`).
pub fn diode_preset(name: &str) -> Option<SwitchSpec> {
    let d = |vf: f64, rd: f64, tc_vf: f64, e_rr: f64, i_ref: f64, v_ref: f64, v_max: f64, i_nom: f64, rth: f64| {
        SwitchSpec {
            kind: SwitchKind::Diode,
            diode: Some(DiodeSpec { vf, rd, tc_vf, tc_rd: 0.003 }),
            loss: LossSpec { e_rr, i_ref, v_ref, ke: 1.0, kv: 1.0, tc_e: 0.002, ..LossSpec::NONE },
            thermal: ThermalSpec { r_jc: rth, tau1: 3e-3, tau2: 0.08, frac1: 0.6, r_ca: 0.0, feedback: true },
            v_max,
            i_nom,
            ..SwitchSpec::ideal()
        }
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

// =========================================================================
// Clean-room logic MOSFET (NMOS / PMOS) and BJT (NPN / PNP) models
// =========================================================================

/// Clean-room textbook compact MOSFET specification (Shichman–Hodges extended with body effect,
/// channel-length modulation, DIBL, velocity saturation, vertical-field mobility degradation,
/// temperature scaling, and overlap / junction capacitances).
///
/// Sign convention: `vth0` is stored as a positive threshold magnitude at `t_ref = 25 °C` for both
/// enhancement-mode NMOS and PMOS (`is_pmos` selects terminal voltage polarity); `alpha_vth` is
/// negative so `|V_th|` decreases as temperature rises.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogicMosSpec {
    /// Device polarity (`false` = NMOS, `true` = PMOS).
    pub is_pmos: bool,
    /// Channel width [m].
    pub w: f64,
    /// Channel length [m].
    pub l: f64,
    /// Zero-bias threshold voltage magnitude at 25 °C [V].
    pub vth0: f64,
    /// Low-field surface carrier mobility at 25 °C [m²/(V·s)].
    pub mu0: f64,
    /// Gate oxide thickness [m].
    pub tox: f64,
    /// Body-effect coefficient `gamma` [V^(1/2)].
    pub gamma: f64,
    /// Bulk Fermi potential `phi_f` [V] (surface strong inversion at `2 * phi_f`).
    pub phi_f: f64,
    /// Channel-length modulation parameter `lambda` [1/V].
    pub lambda: f64,
    /// Carrier saturation velocity [m/s].
    pub vsat: f64,
    /// Vertical-field mobility degradation factor `theta` [1/V].
    pub theta: f64,
    /// Drain-induced barrier lowering (DIBL) coefficient `eta` [V/V].
    pub dibl: f64,
    /// Threshold voltage temperature coefficient [V/K].
    pub alpha_vth: f64,
    /// Mobility temperature exponent `k_mu` [-] in `mu(T) = mu0 * (T / T_ref)^k_mu`.
    pub k_mu: f64,
    /// Zero-bias source/drain-to-bulk junction capacitance [F].
    pub cj0: f64,
    /// Gate-source overlap capacitance per unit width [F/m].
    pub cgso: f64,
    /// Gate-drain overlap capacitance per unit width [F/m].
    pub cgdo: f64,
    /// Gate-bulk overlap capacitance per unit length [F/m].
    pub cgbo: f64,
    /// Foster junction-to-case / case-to-ambient thermal impedance.
    pub thermal: ThermalSpec,
}

impl LogicMosSpec {
    /// Silicon dioxide relative permittivity `eps_ox = 3.9 * eps_0` [F/m].
    const EPS_OX: f64 = 3.9 * 8.854_187_812_8e-12;

    /// Default generic 180 nm NMOS device.
    pub fn nmos_default() -> Self {
        logic_mos_preset("Generic 180 nm NMOS", false).expect("built-in NMOS preset")
    }

    /// Default generic 180 nm PMOS device.
    pub fn pmos_default() -> Self {
        logic_mos_preset("Generic 180 nm PMOS", true).expect("built-in PMOS preset")
    }

    /// Gate oxide capacitance per unit area `C_ox = eps_ox / tox` [F/m²].
    pub fn cox(&self) -> f64 {
        Self::EPS_OX / self.tox.max(1e-12)
    }

    /// Intrinsic transconductance parameter `kp(T) = mu(T) * C_ox` [A/V²].
    pub fn kp(&self, tj_c: f64) -> f64 {
        let t_k = (tj_c + 273.15).max(50.0);
        let t_ref_k = 298.15;
        let mu = self.mu0 * (t_k / t_ref_k).powf(self.k_mu);
        mu * self.cox()
    }

    /// Temperature-adjusted threshold voltage magnitude at junction temperature `tj_c` [°C].
    pub fn vth_at(&self, tj_c: f64) -> f64 {
        (self.vth0 + self.alpha_vth * (tj_c - 25.0)).max(0.01)
    }
}

pub const NMOS_PRESETS: &[&str] = &["Custom", "Generic 180 nm NMOS", "Generic 65 nm NMOS", "Generic 1 µm Analog NMOS"];

pub const PMOS_PRESETS: &[&str] = &["Custom", "Generic 180 nm PMOS", "Generic 65 nm PMOS", "Generic 1 µm Analog PMOS"];

/// Built-in clean-room generic logic / analog MOSFET presets (textbook order-of-magnitude
/// parameters, not tied to any foundry PDK). Returns `None` for `"Custom"` or unknown names.
pub fn logic_mos_preset(name: &str, is_pmos: bool) -> Option<LogicMosSpec> {
    Some(match (is_pmos, name) {
        (false, "Generic 180 nm NMOS") => LogicMosSpec {
            is_pmos: false,
            w: 1.0e-6,
            l: 0.18e-6,
            vth0: 0.45,
            mu0: 0.045,
            tox: 4.1e-9,
            gamma: 0.42,
            phi_f: 0.38,
            lambda: 0.08,
            vsat: 1.0e5,
            theta: 0.30,
            dibl: 0.04,
            alpha_vth: -1.5e-3,
            k_mu: -1.5,
            cj0: 1.2e-15,
            cgso: 2.8e-10,
            cgdo: 2.8e-10,
            cgbo: 1.0e-10,
            thermal: ThermalSpec::NONE,
        },
        (true, "Generic 180 nm PMOS") => LogicMosSpec {
            is_pmos: true,
            w: 2.0e-6,
            l: 0.18e-6,
            vth0: 0.48,
            mu0: 0.015,
            tox: 4.1e-9,
            gamma: 0.45,
            phi_f: 0.38,
            lambda: 0.09,
            vsat: 8.0e4,
            theta: 0.35,
            dibl: 0.04,
            alpha_vth: -1.5e-3,
            k_mu: -1.5,
            cj0: 2.4e-15,
            cgso: 2.8e-10,
            cgdo: 2.8e-10,
            cgbo: 1.0e-10,
            thermal: ThermalSpec::NONE,
        },
        (false, "Generic 65 nm NMOS") => LogicMosSpec {
            is_pmos: false,
            w: 0.5e-6,
            l: 0.065e-6,
            vth0: 0.32,
            mu0: 0.035,
            tox: 1.8e-9,
            gamma: 0.30,
            phi_f: 0.42,
            lambda: 0.18,
            vsat: 1.1e5,
            theta: 0.50,
            dibl: 0.09,
            alpha_vth: -1.2e-3,
            k_mu: -1.5,
            cj0: 0.45e-15,
            cgso: 2.2e-10,
            cgdo: 2.2e-10,
            cgbo: 0.8e-10,
            thermal: ThermalSpec::NONE,
        },
        (true, "Generic 65 nm PMOS") => LogicMosSpec {
            is_pmos: true,
            w: 1.0e-6,
            l: 0.065e-6,
            vth0: 0.34,
            mu0: 0.012,
            tox: 1.8e-9,
            gamma: 0.32,
            phi_f: 0.42,
            lambda: 0.20,
            vsat: 8.5e4,
            theta: 0.55,
            dibl: 0.09,
            alpha_vth: -1.2e-3,
            k_mu: -1.5,
            cj0: 0.90e-15,
            cgso: 2.2e-10,
            cgdo: 2.2e-10,
            cgbo: 0.8e-10,
            thermal: ThermalSpec::NONE,
        },
        (false, "Generic 1 µm Analog NMOS") => LogicMosSpec {
            is_pmos: false,
            w: 10.0e-6,
            l: 1.0e-6,
            vth0: 0.70,
            mu0: 0.055,
            tox: 20.0e-9,
            gamma: 0.55,
            phi_f: 0.35,
            lambda: 0.02,
            vsat: 1.0e5,
            theta: 0.10,
            dibl: 0.005,
            alpha_vth: -2.0e-3,
            k_mu: -1.5,
            cj0: 15.0e-15,
            cgso: 3.5e-10,
            cgdo: 3.5e-10,
            cgbo: 1.2e-10,
            thermal: ThermalSpec::NONE,
        },
        (true, "Generic 1 µm Analog PMOS") => LogicMosSpec {
            is_pmos: true,
            w: 25.0e-6,
            l: 1.0e-6,
            vth0: 0.75,
            mu0: 0.018,
            tox: 20.0e-9,
            gamma: 0.60,
            phi_f: 0.35,
            lambda: 0.025,
            vsat: 8.0e4,
            theta: 0.12,
            dibl: 0.005,
            alpha_vth: -2.0e-3,
            k_mu: -1.5,
            cj0: 35.0e-15,
            cgso: 3.5e-10,
            cgdo: 3.5e-10,
            cgbo: 1.2e-10,
            thermal: ThermalSpec::NONE,
        },
        _ => return None,
    })
}

/// Clean-room Gummel–Poon / Ebers–Moll BJT specification (NPN or PNP).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BjtSpec {
    /// Polarity (`false` = NPN, `true` = PNP).
    pub is_pnp: bool,
    /// Transport saturation current `I_S` at 25 °C [A].
    pub is: f64,
    /// Ideal maximum forward common-emitter current gain `beta_F` [-].
    pub bf: f64,
    /// Ideal maximum reverse common-emitter current gain `beta_R` [-].
    pub br: f64,
    /// Forward current emission coefficient `n_F` [-].
    pub nf: f64,
    /// Reverse current emission coefficient `n_R` [-].
    pub nr: f64,
    /// Forward Early voltage `V_AF` [V].
    pub vaf: f64,
    /// Reverse Early voltage `V_AR` [V].
    pub var: f64,
    /// Forward knee current for high-level injection `I_KF` [A].
    pub ikf: f64,
    /// Zero-bias base ohmic resistance `R_B` [Ω].
    pub rb: f64,
    /// Collector ohmic resistance `R_C` [Ω].
    pub rc: f64,
    /// Emitter ohmic resistance `R_E` [Ω].
    pub re: f64,
    /// Zero-bias base-emitter depletion capacitance `C_JE` [F].
    pub cje: f64,
    /// Zero-bias base-collector depletion capacitance `C_JC` [F].
    pub cjc: f64,
    /// Ideal forward transit time `tau_F` [s].
    pub tf: f64,
    /// Ideal reverse transit time `tau_R` [s].
    pub tr: f64,
    /// Semiconductor energy bandgap `E_g` [eV] (silicon ≈ 1.11 eV).
    pub eg: f64,
    /// Saturation current temperature exponent `X_TI` [-].
    pub xti: f64,
    /// Forward/reverse beta temperature exponent `X_TB` [-].
    pub xtb: f64,
    /// Foster junction-to-case / case-to-ambient thermal impedance.
    pub thermal: ThermalSpec,
}

impl BjtSpec {
    /// Default generic small-signal NPN transistor.
    pub fn npn_default() -> Self {
        bjt_preset("Generic Small-Signal NPN", false).expect("built-in NPN preset")
    }

    /// Default generic small-signal PNP transistor.
    pub fn pnp_default() -> Self {
        bjt_preset("Generic Small-Signal PNP", true).expect("built-in PNP preset")
    }
}

pub const NPN_PRESETS: &[&str] = &["Custom", "Generic Small-Signal NPN", "Generic Fast-Switch NPN"];
pub const PNP_PRESETS: &[&str] = &["Custom", "Generic Small-Signal PNP", "Generic Fast-Switch PNP"];

/// Built-in clean-room generic BJT presets (textbook order-of-magnitude values, not copied from
/// any manufacturer's datasheet). Returns `None` for `"Custom"` or unknown names.
pub fn bjt_preset(name: &str, is_pnp: bool) -> Option<BjtSpec> {
    Some(match (is_pnp, name) {
        (false, "Generic Small-Signal NPN") => BjtSpec {
            is_pnp: false,
            is: 1.0e-14,
            bf: 200.0,
            br: 3.0,
            nf: 1.0,
            nr: 1.0,
            vaf: 100.0,
            var: 20.0,
            ikf: 0.05,
            rb: 10.0,
            rc: 2.0,
            re: 0.5,
            cje: 8.0e-12,
            cjc: 4.0e-12,
            tf: 0.35e-9,
            tr: 10.0e-9,
            eg: 1.11,
            xti: 3.0,
            xtb: 1.5,
            thermal: ThermalSpec { r_jc: 80.0, tau1: 5e-3, tau2: 0.2, frac1: 0.5, r_ca: 0.0, feedback: true },
        },
        (true, "Generic Small-Signal PNP") => BjtSpec {
            is_pnp: true,
            is: 1.0e-14,
            bf: 180.0,
            br: 2.5,
            nf: 1.0,
            nr: 1.0,
            vaf: 80.0,
            var: 18.0,
            ikf: 0.04,
            rb: 12.0,
            rc: 2.5,
            re: 0.6,
            cje: 10.0e-12,
            cjc: 5.0e-12,
            tf: 0.45e-9,
            tr: 12.0e-9,
            eg: 1.11,
            xti: 3.0,
            xtb: 1.5,
            thermal: ThermalSpec { r_jc: 80.0, tau1: 5e-3, tau2: 0.2, frac1: 0.5, r_ca: 0.0, feedback: true },
        },
        (false, "Generic Fast-Switch NPN") => BjtSpec {
            is_pnp: false,
            is: 2.0e-14,
            bf: 100.0,
            br: 4.0,
            nf: 1.0,
            nr: 1.0,
            vaf: 60.0,
            var: 15.0,
            ikf: 0.25,
            rb: 4.0,
            rc: 0.8,
            re: 0.2,
            cje: 15.0e-12,
            cjc: 6.0e-12,
            tf: 0.15e-9,
            tr: 5.0e-9,
            eg: 1.11,
            xti: 3.0,
            xtb: 1.5,
            thermal: ThermalSpec { r_jc: 50.0, tau1: 3e-3, tau2: 0.12, frac1: 0.5, r_ca: 0.0, feedback: true },
        },
        (true, "Generic Fast-Switch PNP") => BjtSpec {
            is_pnp: true,
            is: 2.0e-14,
            bf: 90.0,
            br: 3.5,
            nf: 1.0,
            nr: 1.0,
            vaf: 55.0,
            var: 14.0,
            ikf: 0.20,
            rb: 5.0,
            rc: 1.0,
            re: 0.25,
            cje: 18.0e-12,
            cjc: 7.5e-12,
            tf: 0.20e-9,
            tr: 6.5e-9,
            eg: 1.11,
            xti: 3.0,
            xtb: 1.5,
            thermal: ThermalSpec { r_jc: 50.0, tau1: 3e-3, tau2: 0.12, frac1: 0.5, r_ca: 0.0, feedback: true },
        },
        _ => return None,
    })
}

// =========================================================================
// Open JSON device import schema (`omp-device/v1`)
// =========================================================================

/// Result of importing a [`DeviceJson`] specification.
#[derive(Clone, Debug, PartialEq)]
pub enum ImportedDevice {
    Switch { name: String, spec: SwitchSpec },
    LogicMos { name: String, spec: LogicMosSpec },
    Bjt { name: String, spec: BjtSpec },
}

/// Top-level JSON representation of a semiconductor device (`omp-device/v1` open schema).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeviceJson {
    #[serde(default = "default_schema")]
    pub schema: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(flatten)]
    pub data: DeviceDataJson,
}

fn default_schema() -> String {
    "omp-device/v1".to_string()
}

/// Device-kind-specific payload inside [`DeviceJson`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DeviceDataJson {
    Mosfet(PowerSwitchJson),
    Igbt(PowerSwitchJson),
    Diode(PowerDiodeJson),
    Ideal(PowerSwitchJson),
    LogicMosfet(LogicMosJson),
    Nmos(LogicMosJson),
    Pmos(LogicMosJson),
    Bjt(BjtJson),
    Npn(BjtJson),
    Pnp(BjtJson),
}

/// Optional hot-temperature conduction curve used to derive linear temperature coefficients.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConductionCurveHotJson {
    /// Junction temperature [°C] for `points`.
    pub t_j: f64,
    /// `[current_A, voltage_V]` sample pairs.
    pub points: Vec<[f64; 2]>,
}

/// Single measured switching energy operating point `(i, v, e, tj)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SwitchingPointJson {
    /// Switched current [A].
    pub i: f64,
    /// Blocking / DC-link voltage [V].
    pub v: f64,
    /// Switching energy [J].
    pub e: f64,
    /// Junction temperature [°C] (defaults to 25 °C if omitted).
    #[serde(default = "default_tref")]
    pub tj: f64,
}

fn default_tref() -> f64 {
    25.0
}

/// Power MOSFET, IGBT, or ideal switch JSON block.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PowerSwitchJson {
    pub v_max: Option<f64>,
    pub i_nom: Option<f64>,
    pub v_th: Option<f64>,
    pub g_off: Option<f64>,
    pub t_ref: Option<f64>,
    pub r_on: Option<f64>,
    pub tc_r: Option<f64>,
    pub v_ce0: Option<f64>,
    pub r_ce: Option<f64>,
    pub tc_vce: Option<f64>,
    /// Optional forward conduction points `[current_A, voltage_V]` at `t_ref` (linearized via [`linearize`]).
    pub conduction_points: Option<Vec<[f64; 2]>>,
    /// Optional forward conduction points at an elevated junction temperature to infer `tc_r` / `tc_vce`.
    pub conduction_points_hot: Option<ConductionCurveHotJson>,
    /// Optional anti-parallel / body diode specification.
    pub diode: Option<PowerDiodeJson>,
    /// Optional switching energy parameters or measured loss points.
    pub losses: Option<LossesJson>,
    /// Optional Foster thermal impedance parameters.
    pub thermal: Option<ThermalJson>,
}

/// Diode (standalone or body/free-wheeling) JSON block.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PowerDiodeJson {
    pub vf: Option<f64>,
    pub rd: Option<f64>,
    pub tc_vf: Option<f64>,
    pub tc_rd: Option<f64>,
    pub v_max: Option<f64>,
    pub i_nom: Option<f64>,
    pub t_ref: Option<f64>,
    /// Optional `[current_A, voltage_V]` forward curve points at `t_ref`.
    pub conduction_points: Option<Vec<[f64; 2]>>,
    /// Optional `[current_A, voltage_V]` forward curve points at elevated `t_j`.
    pub conduction_points_hot: Option<ConductionCurveHotJson>,
    pub losses: Option<LossesJson>,
    pub thermal: Option<ThermalJson>,
}

/// Switching energy parameters (`E_on`, `E_off`, `E_rr`) or raw test-point arrays.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LossesJson {
    pub e_on: Option<f64>,
    pub e_off: Option<f64>,
    pub e_rr: Option<f64>,
    pub i_ref: Option<f64>,
    pub v_ref: Option<f64>,
    pub ke: Option<f64>,
    pub kv: Option<f64>,
    pub tc_e: Option<f64>,
    pub t_ref: Option<f64>,
    pub e_on_points: Option<Vec<SwitchingPointJson>>,
    pub e_off_points: Option<Vec<SwitchingPointJson>>,
    pub e_rr_points: Option<Vec<SwitchingPointJson>>,
}

/// Foster RC thermal network JSON block. Accepts either explicit 2-stage parameters (`r_jc`,
/// `tau1`, `tau2`, `frac1`) or multi-stage `foster_r` [K/W] with `foster_tau` [s] or `foster_c` [J/K].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ThermalJson {
    pub r_jc: Option<f64>,
    pub tau1: Option<f64>,
    pub tau2: Option<f64>,
    pub frac1: Option<f64>,
    pub r_ca: Option<f64>,
    pub feedback: Option<bool>,
    pub foster_r: Option<Vec<f64>>,
    pub foster_tau: Option<Vec<f64>>,
    pub foster_c: Option<Vec<f64>>,
}

/// Logic / analog MOSFET JSON block.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LogicMosJson {
    pub is_pmos: Option<bool>,
    pub w: Option<f64>,
    pub l: Option<f64>,
    pub vth0: Option<f64>,
    pub mu0: Option<f64>,
    pub tox: Option<f64>,
    pub gamma: Option<f64>,
    pub phi_f: Option<f64>,
    pub lambda: Option<f64>,
    pub vsat: Option<f64>,
    pub theta: Option<f64>,
    pub dibl: Option<f64>,
    pub alpha_vth: Option<f64>,
    pub k_mu: Option<f64>,
    pub cj0: Option<f64>,
    pub cgso: Option<f64>,
    pub cgdo: Option<f64>,
    pub cgbo: Option<f64>,
    pub thermal: Option<ThermalJson>,
}

/// BJT JSON block.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BjtJson {
    pub is_pnp: Option<bool>,
    pub is: Option<f64>,
    pub bf: Option<f64>,
    pub br: Option<f64>,
    pub nf: Option<f64>,
    pub nr: Option<f64>,
    pub vaf: Option<f64>,
    pub var: Option<f64>,
    pub ikf: Option<f64>,
    pub rb: Option<f64>,
    pub rc: Option<f64>,
    pub re: Option<f64>,
    pub cje: Option<f64>,
    pub cjc: Option<f64>,
    pub tf: Option<f64>,
    pub tr: Option<f64>,
    pub eg: Option<f64>,
    pub xti: Option<f64>,
    pub xtb: Option<f64>,
    pub thermal: Option<ThermalJson>,
}

fn check_finite(val: f64, field: &str) -> Result<f64, String> {
    if !val.is_finite() {
        return Err(format!("device JSON: '{field}' must be finite"));
    }
    Ok(val)
}

fn check_non_neg(val: f64, field: &str) -> Result<f64, String> {
    check_finite(val, field)?;
    if val < 0.0 {
        return Err(format!("device JSON: '{field}' must be >= 0 (got {val})"));
    }
    Ok(val)
}

fn check_pos(val: f64, field: &str) -> Result<f64, String> {
    check_finite(val, field)?;
    if val <= 0.0 {
        return Err(format!("device JSON: '{field}' must be > 0 (got {val})"));
    }
    Ok(val)
}

fn thermal_from_json(t: Option<&ThermalJson>, default: ThermalSpec) -> Result<ThermalSpec, String> {
    let Some(t) = t else {
        return Ok(default);
    };
    let r_ca = check_non_neg(t.r_ca.unwrap_or(default.r_ca), "thermal.r_ca")?;
    let feedback = t.feedback.unwrap_or(default.feedback);

    if let Some(r_vec) = &t.foster_r {
        if r_vec.is_empty() {
            return Ok(ThermalSpec { r_jc: 0.0, r_ca, feedback, ..default });
        }
        let taus: Vec<f64> = if let Some(tau_vec) = &t.foster_tau {
            if tau_vec.len() != r_vec.len() {
                return Err(format!(
                    "device JSON: foster_r length {} != foster_tau length {}",
                    r_vec.len(),
                    tau_vec.len()
                ));
            }
            tau_vec.clone()
        } else if let Some(c_vec) = &t.foster_c {
            if c_vec.len() != r_vec.len() {
                return Err(format!("device JSON: foster_r length {} != foster_c length {}", r_vec.len(), c_vec.len()));
            }
            r_vec.iter().zip(c_vec).map(|(&r, &c)| r * c).collect()
        } else {
            return Err("device JSON: 'thermal.foster_r' requires 'foster_tau' or 'foster_c'".to_string());
        };
        let mut stages: Vec<(f64, f64)> = Vec::with_capacity(r_vec.len());
        for (idx, (&r, &tau)) in r_vec.iter().zip(&taus).enumerate() {
            check_non_neg(r, &format!("thermal.foster_r[{idx}]"))?;
            check_pos(tau, &format!("thermal.foster_tau[{idx}]"))?;
            if r > 0.0 {
                stages.push((tau, r));
            }
        }
        if stages.is_empty() {
            return Ok(ThermalSpec { r_jc: 0.0, r_ca, feedback, ..default });
        }
        stages.sort_by(|a, b| a.0.total_cmp(&b.0));
        let r_jc: f64 = stages.iter().map(|&(_, r)| r).sum();
        let (tau1, tau2, frac1) = if stages.len() == 1 {
            (stages[0].0, stages[0].0, 1.0)
        } else {
            let split = stages.len() / 2;
            let r1: f64 = stages[..split].iter().map(|&(_, r)| r).sum();
            let r2: f64 = stages[split..].iter().map(|&(_, r)| r).sum();
            let tau1 = stages[..split].iter().map(|&(tau, r)| tau * r).sum::<f64>() / r1.max(1e-30);
            let tau2 = stages[split..].iter().map(|&(tau, r)| tau * r).sum::<f64>() / r2.max(1e-30);
            (tau1, tau2, (r1 / r_jc).clamp(0.0, 1.0))
        };
        return Ok(ThermalSpec { r_jc, tau1, tau2, frac1, r_ca, feedback });
    }

    let r_jc = check_non_neg(t.r_jc.unwrap_or(default.r_jc), "thermal.r_jc")?;
    let tau1 = check_pos(t.tau1.unwrap_or(default.tau1), "thermal.tau1")?;
    let tau2 = check_pos(t.tau2.unwrap_or(default.tau2), "thermal.tau2")?;
    let frac1 = check_finite(t.frac1.unwrap_or(default.frac1), "thermal.frac1")?.clamp(0.0, 1.0);
    Ok(ThermalSpec { r_jc, tau1, tau2, frac1, r_ca, feedback })
}

fn summarize_switching_points(
    pts: &[SwitchingPointJson],
    i_ref_target: Option<f64>,
    v_ref_target: Option<f64>,
    ke_hint: Option<f64>,
    kv_hint: Option<f64>,
) -> Result<(f64, f64, f64, f64, f64), String> {
    let mut valid: Vec<SwitchingPointJson> = Vec::with_capacity(pts.len());
    for (idx, &p) in pts.iter().enumerate() {
        check_finite(p.i, &format!("losses.points[{idx}].i"))?;
        check_finite(p.v, &format!("losses.points[{idx}].v"))?;
        check_non_neg(p.e, &format!("losses.points[{idx}].e"))?;
        check_finite(p.tj, &format!("losses.points[{idx}].tj"))?;
        if p.i.abs() > 0.0 && p.v.abs() > 0.0 {
            valid.push(p);
        }
    }
    if valid.is_empty() {
        return Ok((0.0, i_ref_target.unwrap_or(1.0), v_ref_target.unwrap_or(1.0), ke_hint.unwrap_or(1.0), 25.0));
    }
    // Pick representative point (median current magnitude) as reference if caller omitted i_ref/v_ref.
    valid.sort_by(|a, b| a.i.abs().total_cmp(&b.i.abs()));
    let rep = valid[valid.len() / 2];
    let i_ref = i_ref_target.unwrap_or_else(|| rep.i.abs()).max(1e-12);
    let v_ref = v_ref_target.unwrap_or_else(|| rep.v.abs()).max(1e-12);
    let ke = if let Some(ke) = ke_hint {
        ke
    } else if valid.len() >= 2 {
        // Estimate log-log current exponent across points near the same voltage.
        let near_v: Vec<&SwitchingPointJson> =
            valid.iter().filter(|p| (p.v.abs() - rep.v.abs()).abs() <= 0.25 * rep.v.abs() && p.e > 0.0).collect();
        if near_v.len() >= 2 {
            let n = near_v.len() as f64;
            let sx: f64 = near_v.iter().map(|p| p.i.abs().ln()).sum();
            let sy: f64 = near_v.iter().map(|p| p.e.ln()).sum();
            let sxx: f64 = near_v.iter().map(|p| p.i.abs().ln().powi(2)).sum();
            let sxy: f64 = near_v.iter().map(|p| p.i.abs().ln() * p.e.ln()).sum();
            let den = n * sxx - sx * sx;
            if den.abs() > 1e-12 { ((n * sxy - sx * sy) / den).clamp(0.3, 2.0) } else { 1.0 }
        } else {
            1.0
        }
    } else {
        1.0
    };
    let kv = kv_hint.unwrap_or(1.0);
    let scale = (rep.i.abs() / i_ref).powf(ke) * (rep.v.abs() / v_ref).powf(kv);
    let e_at_ref = if scale > 1e-30 { rep.e / scale } else { rep.e };
    Ok((e_at_ref, i_ref, v_ref, ke, rep.tj))
}

fn loss_from_json(l: Option<&LossesJson>, default_i_nom: f64, default_v_max: f64) -> Result<LossSpec, String> {
    let Some(l) = l else {
        return Ok(LossSpec::NONE);
    };
    let i_hint = l.i_ref.filter(|&v| v > 0.0);
    let v_hint = l.v_ref.filter(|&v| v > 0.0);
    let ke_hint = l.ke;
    let kv_hint = l.kv;

    let mut i_ref =
        i_hint.unwrap_or_else(|| if default_i_nom.is_finite() && default_i_nom > 0.0 { default_i_nom } else { 1.0 });
    let mut v_ref = v_hint
        .unwrap_or_else(|| if default_v_max.is_finite() && default_v_max > 0.0 { 0.5 * default_v_max } else { 1.0 });
    let mut ke = ke_hint.unwrap_or(1.0);
    let kv = kv_hint.unwrap_or(1.0);
    let mut t_ref = l.t_ref.unwrap_or(25.0);
    let mut ref_from_pts = false;

    let e_on = if let Some(v) = l.e_on {
        check_non_neg(v, "losses.e_on")?
    } else if let Some(pts) = &l.e_on_points {
        let (e, ir, vr, k, tj) = summarize_switching_points(pts, i_hint, v_hint, ke_hint, kv_hint)?;
        if i_hint.is_none() {
            i_ref = ir;
        }
        if v_hint.is_none() {
            v_ref = vr;
        }
        if ke_hint.is_none() {
            ke = k;
        }
        if l.t_ref.is_none() {
            t_ref = tj;
        }
        ref_from_pts = true;
        e
    } else {
        0.0
    };

    let e_off = if let Some(v) = l.e_off {
        check_non_neg(v, "losses.e_off")?
    } else if let Some(pts) = &l.e_off_points {
        let (e, ir, vr, k, tj) = if ref_from_pts {
            summarize_switching_points(pts, Some(i_ref), Some(v_ref), Some(ke), Some(kv))?
        } else {
            summarize_switching_points(pts, i_hint, v_hint, ke_hint, kv_hint)?
        };
        if !ref_from_pts {
            if i_hint.is_none() {
                i_ref = ir;
            }
            if v_hint.is_none() {
                v_ref = vr;
            }
            if ke_hint.is_none() {
                ke = k;
            }
            if l.t_ref.is_none() {
                t_ref = tj;
            }
            ref_from_pts = true;
        }
        e
    } else {
        0.0
    };

    let e_rr = if let Some(v) = l.e_rr {
        check_non_neg(v, "losses.e_rr")?
    } else if let Some(pts) = &l.e_rr_points {
        let (e, ir, vr, k, tj) = if ref_from_pts {
            summarize_switching_points(pts, Some(i_ref), Some(v_ref), Some(ke), Some(kv))?
        } else {
            summarize_switching_points(pts, i_hint, v_hint, ke_hint, kv_hint)?
        };
        if !ref_from_pts {
            if i_hint.is_none() {
                i_ref = ir;
            }
            if v_hint.is_none() {
                v_ref = vr;
            }
            if ke_hint.is_none() {
                ke = k;
            }
            if l.t_ref.is_none() {
                t_ref = tj;
            }
        }
        e
    } else {
        0.0
    };

    check_pos(i_ref, "losses.i_ref")?;
    check_pos(v_ref, "losses.v_ref")?;
    check_finite(ke, "losses.ke")?;
    check_finite(kv, "losses.kv")?;
    let tc_e = check_finite(l.tc_e.unwrap_or(0.0), "losses.tc_e")?;
    check_finite(t_ref, "losses.t_ref")?;

    Ok(LossSpec { e_on, e_off, e_rr, i_ref, v_ref, ke, kv, tc_e, t_ref })
}

fn diode_from_json(d: &PowerDiodeJson) -> Result<DiodeSpec, String> {
    let t_ref = d.t_ref.unwrap_or(25.0);
    let (vf, rd) = if let Some(pts) = &d.conduction_points {
        let (v0, r) = linearize(pts);
        (d.vf.unwrap_or(v0), d.rd.unwrap_or(r))
    } else {
        (d.vf.unwrap_or(0.7), d.rd.unwrap_or(0.01))
    };
    check_non_neg(vf, "diode.vf")?;
    check_pos(rd, "diode.rd")?;

    let (tc_vf, tc_rd) = if let Some(hot) = &d.conduction_points_hot {
        let dt = hot.t_j - t_ref;
        if dt.abs() > 1.0 {
            let (v_hot, r_hot) = linearize(&hot.points);
            (
                d.tc_vf.unwrap_or((v_hot - vf) / dt),
                d.tc_rd.unwrap_or(if rd > 0.0 { (r_hot - rd) / (rd * dt) } else { 0.0 }),
            )
        } else {
            (d.tc_vf.unwrap_or(-2e-3), d.tc_rd.unwrap_or(0.003))
        }
    } else {
        (d.tc_vf.unwrap_or(-2e-3), d.tc_rd.unwrap_or(0.003))
    };
    check_finite(tc_vf, "diode.tc_vf")?;
    check_finite(tc_rd, "diode.tc_rd")?;
    Ok(DiodeSpec { vf, rd, tc_vf, tc_rd })
}

fn switch_from_json(kind: SwitchKind, s: &PowerSwitchJson) -> Result<SwitchSpec, String> {
    let v_max = s.v_max.unwrap_or(f64::INFINITY);
    let i_nom = s.i_nom.unwrap_or(f64::INFINITY);
    if v_max.is_nan() || v_max <= 0.0 {
        return Err(format!("device JSON: 'v_max' must be positive (got {v_max})"));
    }
    if i_nom.is_nan() || i_nom <= 0.0 {
        return Err(format!("device JSON: 'i_nom' must be positive (got {i_nom})"));
    }
    let t_ref = s.t_ref.unwrap_or(25.0);
    let g_off = check_non_neg(s.g_off.unwrap_or(1e-9), "g_off")?;

    let (mut v_th, mut r_on, mut tc_r, mut v_ce0, mut r_ce, mut tc_vce) = match kind {
        SwitchKind::Mosfet => (s.v_th.unwrap_or(4.0), s.r_on.unwrap_or(0.05), s.tc_r.unwrap_or(0.005), 0.0, 0.0, 0.0),
        SwitchKind::Igbt => (
            s.v_th.unwrap_or(5.5),
            1e-3,
            s.tc_r.unwrap_or(0.004),
            s.v_ce0.unwrap_or(0.9),
            s.r_ce.unwrap_or(0.02),
            s.tc_vce.unwrap_or(1e-3),
        ),
        SwitchKind::Ideal => (s.v_th.unwrap_or(2.5), s.r_on.unwrap_or(1e-3), s.tc_r.unwrap_or(0.0), 0.0, 0.0, 0.0),
        SwitchKind::Diode => unreachable!(),
    };

    if let Some(pts) = &s.conduction_points {
        let (v0, r) = linearize(pts);
        match kind {
            SwitchKind::Mosfet | SwitchKind::Ideal => {
                if s.r_on.is_none() {
                    r_on = r;
                }
            }
            SwitchKind::Igbt => {
                if s.v_ce0.is_none() {
                    v_ce0 = v0;
                }
                if s.r_ce.is_none() {
                    r_ce = r;
                }
            }
            SwitchKind::Diode => {}
        }
    }

    if let Some(hot) = &s.conduction_points_hot {
        let dt = hot.t_j - t_ref;
        if dt.abs() > 1.0 {
            let (v0_h, r_h) = linearize(&hot.points);
            match kind {
                SwitchKind::Mosfet | SwitchKind::Ideal => {
                    if s.tc_r.is_none() && r_on > 0.0 {
                        tc_r = (r_h - r_on) / (r_on * dt);
                    }
                }
                SwitchKind::Igbt => {
                    if s.tc_vce.is_none() {
                        tc_vce = (v0_h - v_ce0) / dt;
                    }
                    if s.tc_r.is_none() && r_ce > 0.0 {
                        tc_r = (r_h - r_ce) / (r_ce * dt);
                    }
                }
                SwitchKind::Diode => {}
            }
        }
    }

    check_finite(v_th, "v_th")?;
    v_th = v_th.max(0.0);
    check_pos(r_on, "r_on")?;
    check_finite(tc_r, "tc_r")?;
    check_non_neg(v_ce0, "v_ce0")?;
    check_non_neg(r_ce, "r_ce")?;
    check_finite(tc_vce, "tc_vce")?;

    let diode = match &s.diode {
        Some(d) => Some(diode_from_json(d)?),
        None => None,
    };
    let loss = loss_from_json(s.losses.as_ref(), i_nom, v_max)?;
    let thermal = thermal_from_json(s.thermal.as_ref(), ThermalSpec::NONE)?;

    Ok(SwitchSpec { kind, v_th, r_on, tc_r, v_ce0, r_ce, tc_vce, g_off, diode, loss, thermal, v_max, i_nom })
}

fn logic_mos_from_json(j: &LogicMosJson, is_pmos: bool) -> Result<LogicMosSpec, String> {
    let base = if is_pmos { LogicMosSpec::pmos_default() } else { LogicMosSpec::nmos_default() };
    let spec = LogicMosSpec {
        is_pmos,
        w: check_pos(j.w.unwrap_or(base.w), "w")?,
        l: check_pos(j.l.unwrap_or(base.l), "l")?,
        vth0: check_pos(j.vth0.unwrap_or(base.vth0).abs(), "vth0")?,
        mu0: check_pos(j.mu0.unwrap_or(base.mu0), "mu0")?,
        tox: check_pos(j.tox.unwrap_or(base.tox), "tox")?,
        gamma: check_non_neg(j.gamma.unwrap_or(base.gamma), "gamma")?,
        phi_f: check_pos(j.phi_f.unwrap_or(base.phi_f), "phi_f")?,
        lambda: check_non_neg(j.lambda.unwrap_or(base.lambda), "lambda")?,
        vsat: check_pos(j.vsat.unwrap_or(base.vsat), "vsat")?,
        theta: check_non_neg(j.theta.unwrap_or(base.theta), "theta")?,
        dibl: check_non_neg(j.dibl.unwrap_or(base.dibl), "dibl")?,
        alpha_vth: check_finite(j.alpha_vth.unwrap_or(base.alpha_vth), "alpha_vth")?,
        k_mu: check_finite(j.k_mu.unwrap_or(base.k_mu), "k_mu")?,
        cj0: check_non_neg(j.cj0.unwrap_or(base.cj0), "cj0")?,
        cgso: check_non_neg(j.cgso.unwrap_or(base.cgso), "cgso")?,
        cgdo: check_non_neg(j.cgdo.unwrap_or(base.cgdo), "cgdo")?,
        cgbo: check_non_neg(j.cgbo.unwrap_or(base.cgbo), "cgbo")?,
        thermal: thermal_from_json(j.thermal.as_ref(), base.thermal)?,
    };
    Ok(spec)
}

fn bjt_from_json(j: &BjtJson, is_pnp: bool) -> Result<BjtSpec, String> {
    let base = if is_pnp { BjtSpec::pnp_default() } else { BjtSpec::npn_default() };
    let spec = BjtSpec {
        is_pnp,
        is: check_pos(j.is.unwrap_or(base.is), "is")?,
        bf: check_pos(j.bf.unwrap_or(base.bf), "bf")?,
        br: check_pos(j.br.unwrap_or(base.br), "br")?,
        nf: check_pos(j.nf.unwrap_or(base.nf), "nf")?,
        nr: check_pos(j.nr.unwrap_or(base.nr), "nr")?,
        vaf: check_pos(j.vaf.unwrap_or(base.vaf), "vaf")?,
        var: check_pos(j.var.unwrap_or(base.var), "var")?,
        ikf: check_pos(j.ikf.unwrap_or(base.ikf), "ikf")?,
        rb: check_non_neg(j.rb.unwrap_or(base.rb), "rb")?,
        rc: check_non_neg(j.rc.unwrap_or(base.rc), "rc")?,
        re: check_non_neg(j.re.unwrap_or(base.re), "re")?,
        cje: check_non_neg(j.cje.unwrap_or(base.cje), "cje")?,
        cjc: check_non_neg(j.cjc.unwrap_or(base.cjc), "cjc")?,
        tf: check_non_neg(j.tf.unwrap_or(base.tf), "tf")?,
        tr: check_non_neg(j.tr.unwrap_or(base.tr), "tr")?,
        eg: check_pos(j.eg.unwrap_or(base.eg), "eg")?,
        xti: check_finite(j.xti.unwrap_or(base.xti), "xti")?,
        xtb: check_finite(j.xtb.unwrap_or(base.xtb), "xtb")?,
        thermal: thermal_from_json(j.thermal.as_ref(), base.thermal)?,
    };
    Ok(spec)
}

/// Parses and validates a semiconductor device from OpenMultiPhysics's open [`DeviceJson`]
/// schema (`omp-device/v1`), supporting power switches (conduction points, switching energies,
/// Foster RC networks), logic MOSFETs (NMOS/PMOS), and BJTs (NPN/PNP).
pub fn import_device_json(json: &str) -> Result<ImportedDevice, String> {
    let doc: DeviceJson = serde_json::from_str(json).map_err(|e| format!("invalid device JSON: {e}"))?;
    if !doc.schema.is_empty() && doc.schema != "omp-device/v1" {
        return Err(format!("unsupported device JSON schema '{}' (expected 'omp-device/v1')", doc.schema));
    }
    let name = doc.name;
    match doc.data {
        DeviceDataJson::Mosfet(ref s) => {
            Ok(ImportedDevice::Switch { name, spec: switch_from_json(SwitchKind::Mosfet, s)? })
        }
        DeviceDataJson::Igbt(ref s) => {
            Ok(ImportedDevice::Switch { name, spec: switch_from_json(SwitchKind::Igbt, s)? })
        }
        DeviceDataJson::Ideal(ref s) => {
            Ok(ImportedDevice::Switch { name, spec: switch_from_json(SwitchKind::Ideal, s)? })
        }
        DeviceDataJson::Diode(ref d) => {
            let v_max = d.v_max.unwrap_or(f64::INFINITY);
            let i_nom = d.i_nom.unwrap_or(f64::INFINITY);
            if v_max.is_nan() || v_max <= 0.0 {
                return Err(format!("device JSON: 'v_max' must be positive (got {v_max})"));
            }
            if i_nom.is_nan() || i_nom <= 0.0 {
                return Err(format!("device JSON: 'i_nom' must be positive (got {i_nom})"));
            }
            let diode = diode_from_json(d)?;
            let loss = loss_from_json(d.losses.as_ref(), i_nom, v_max)?;
            let thermal = thermal_from_json(d.thermal.as_ref(), ThermalSpec::NONE)?;
            let spec = SwitchSpec {
                kind: SwitchKind::Diode,
                diode: Some(diode),
                loss,
                thermal,
                v_max,
                i_nom,
                ..SwitchSpec::ideal()
            };
            Ok(ImportedDevice::Switch { name, spec })
        }
        DeviceDataJson::LogicMosfet(ref m) => {
            let is_pmos = m.is_pmos.unwrap_or(false);
            Ok(ImportedDevice::LogicMos { name, spec: logic_mos_from_json(m, is_pmos)? })
        }
        DeviceDataJson::Nmos(ref m) => Ok(ImportedDevice::LogicMos { name, spec: logic_mos_from_json(m, false)? }),
        DeviceDataJson::Pmos(ref m) => Ok(ImportedDevice::LogicMos { name, spec: logic_mos_from_json(m, true)? }),
        DeviceDataJson::Bjt(ref b) => {
            let is_pnp = b.is_pnp.unwrap_or(false);
            Ok(ImportedDevice::Bjt { name, spec: bjt_from_json(b, is_pnp)? })
        }
        DeviceDataJson::Npn(ref b) => Ok(ImportedDevice::Bjt { name, spec: bjt_from_json(b, false)? }),
        DeviceDataJson::Pnp(ref b) => Ok(ImportedDevice::Bjt { name, spec: bjt_from_json(b, true)? }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logic_mos_and_bjt_presets_are_valid() {
        for &name in &NMOS_PRESETS[1..] {
            let m = logic_mos_preset(name, false).expect(name);
            assert!(!m.is_pmos && m.w > 0.0 && m.l > 0.0 && m.tox > 0.0 && m.kp(25.0) > 0.0);
        }
        for &name in &PMOS_PRESETS[1..] {
            let m = logic_mos_preset(name, true).expect(name);
            assert!(m.is_pmos && m.w > 0.0 && m.l > 0.0 && m.tox > 0.0 && m.kp(25.0) > 0.0);
        }
        assert!(logic_mos_preset("Custom", false).is_none());

        for &name in &NPN_PRESETS[1..] {
            let q = bjt_preset(name, false).expect(name);
            assert!(!q.is_pnp && q.is > 0.0 && q.bf > 1.0 && q.vaf > 0.0);
        }
        for &name in &PNP_PRESETS[1..] {
            let q = bjt_preset(name, true).expect(name);
            assert!(q.is_pnp && q.is > 0.0 && q.bf > 1.0 && q.vaf > 0.0);
        }
        assert!(bjt_preset("Custom", true).is_none());
    }

    #[test]
    fn import_power_switch_json_with_curves_and_foster() {
        let json = r#"{
            "schema": "omp-device/v1",
            "name": "Example 1200V SiC MOSFET",
            "kind": "mosfet",
            "v_max": 1200.0,
            "i_nom": 40.0,
            "v_th": 4.2,
            "conduction_points": [[10.0, 0.5], [20.0, 1.0], [40.0, 2.0]],
            "conduction_points_hot": { "t_j": 125.0, "points": [[20.0, 1.4], [40.0, 2.8]] },
            "diode": { "conduction_points": [[10.0, 2.6], [30.0, 3.8]] },
            "losses": {
                "e_on_points": [
                    { "i": 20.0, "v": 800.0, "e": 300e-6, "tj": 25.0 },
                    { "i": 40.0, "v": 800.0, "e": 600e-6, "tj": 25.0 }
                ],
                "e_off": 250e-6,
                "e_rr": 40e-6,
                "i_ref": 40.0,
                "v_ref": 800.0
            },
            "thermal": {
                "foster_r": [0.1, 0.2, 0.3],
                "foster_tau": [1e-3, 1e-2, 1e-1]
            }
        }"#;
        let ImportedDevice::Switch { name, spec } = import_device_json(json).unwrap() else {
            panic!("expected Switch");
        };
        assert_eq!(name, "Example 1200V SiC MOSFET");
        assert_eq!(spec.kind, SwitchKind::Mosfet);
        assert!((spec.r_on - 0.05).abs() < 1e-6);
        assert!((spec.tc_r - 0.004).abs() < 1e-6);
        let d = spec.diode.unwrap();
        assert!((d.vf - 2.0).abs() < 1e-6 && (d.rd - 0.06).abs() < 1e-6);
        assert!((spec.loss.e_on - 600e-6).abs() < 1e-9);
        assert!((spec.thermal.r_jc - 0.6).abs() < 1e-9);
        assert!((spec.thermal.frac1 - (0.1 / 0.6)).abs() < 1e-9);
    }

    #[test]
    fn import_logic_mos_and_bjt_json() {
        let mos_json = r#"{
            "name": "InvPMOS",
            "kind": "pmos",
            "w": 4e-6,
            "l": 1.8e-7,
            "vth0": 0.5,
            "mu0": 0.016
        }"#;
        let ImportedDevice::LogicMos { name, spec } = import_device_json(mos_json).unwrap() else {
            panic!("expected LogicMos");
        };
        assert_eq!(name, "InvPMOS");
        assert!(spec.is_pmos);
        assert!((spec.w - 4e-6).abs() < 1e-15);

        let bjt_json = r#"{
            "name": "Q_npn",
            "kind": "npn",
            "bf": 250.0,
            "vaf": 120.0
        }"#;
        let ImportedDevice::Bjt { name, spec } = import_device_json(bjt_json).unwrap() else {
            panic!("expected Bjt");
        };
        assert_eq!(name, "Q_npn");
        assert!(!spec.is_pnp);
        assert!((spec.bf - 250.0).abs() < 1e-9);
    }
}
