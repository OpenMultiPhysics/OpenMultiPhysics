//! Behavioral analog macromodels (`el_opamp`, `el_comparator`, `el_schmitt`) and behavioral
//! digital/mixed-signal cells (`el_gate`, `el_dff`, `el_dlatch`, `el_clock`, `el_pattern`,
//! `el_adc`, `el_dac`) for the MNA circuit engine.
//!
//! All quantities use SI units (`V`, `A`, `Ω`, `S`, `F`, `s`, `Hz`, `W`, `J`).
//! Every logic element supports real `vdd` / `vss` power-rail pins (or internal nominal rails),
//! input loading (`R_in || C_in`), output RC/drive impedance (`R_out`, `C_out`), propagation
//! delays (`τ = t_pd / ln 2`), exact Jacobian MNA stamps (`MnaSink`), AC small-signal stamps
//! (where applicable), and edge/threshold crossing margins for event location.

use num_complex::Complex64;

use super::engine::{Coef, GMIN, Node};
use super::semi::MnaSink;
use super::thermal::Heat;

const R_MIN: f64 = 1e-9;
const SOFT_LIM: f64 = 40.0;
const LN2: f64 = std::f64::consts::LN_2;
const LN9: f64 = 2.197_224_577_336_219_6;

// --------------------------------------------------------------------------- smooth helpers

/// C¹ smoothstep mapping `x` from `[edge0, edge1]` into `[0, 1]`.
/// Returns `(value, d_value/dx)`. Safely returns `(0.0, 0.0)` if `edge1 <= edge0`.
#[inline]
pub fn smoothstep(x: f64, edge0: f64, edge1: f64) -> (f64, f64) {
    let span = edge1 - edge0;
    if span <= 1e-12 {
        return (if x >= edge0 { 1.0 } else { 0.0 }, 0.0);
    }
    let u = (x - edge0) / span;
    if u <= 0.0 {
        (0.0, 0.0)
    } else if u >= 1.0 {
        (1.0, 0.0)
    } else {
        (u * u * (3.0 - 2.0 * u), 6.0 * u * (1.0 - u) / span)
    }
}

#[inline]
fn softplus_val_der(x: f64, scale: f64) -> (f64, f64) {
    let s = scale.max(1e-9);
    let u = x / s;
    if u > SOFT_LIM {
        (x, 1.0)
    } else if u < -SOFT_LIM {
        let e = u.exp();
        (s * e, e)
    } else {
        let e = u.exp();
        (s * e.ln_1p(), e / (1.0 + e))
    }
}

/// C∞ smooth rail clamp of `x` to `[lo, hi]` with corner radius `knee`.
/// Returns `(clamped, ∂/∂x, ∂/∂lo, ∂/∂hi)`. Handles `hi <= lo` safely without division by zero.
#[inline]
pub fn smooth_clamp(x: f64, lo: f64, hi: f64, knee: f64) -> (f64, f64, f64, f64) {
    if hi <= lo {
        let mid = 0.5 * (lo + hi);
        return (mid, 0.0, 0.5, 0.5);
    }
    let k = knee.max(1e-6).min(0.25 * (hi - lo));
    let (sp_lo, sig_lo) = softplus_val_der(x - lo, k);
    let (sp_hi, sig_hi) = softplus_val_der(x - hi, k);
    let val = lo + sp_lo - sp_hi;
    let dx = (sig_lo - sig_hi).clamp(0.0, 1.0);
    let dlo = 1.0 - sig_lo;
    let dhi = sig_hi;
    (val, dx, dlo, dhi)
}

/// Resolves supply rail voltages `(vdd, vss, dv = vdd - vss)` cleanly.
#[inline]
pub fn resolve_rails(vdd_pin: f64, vss_pin: f64, rail_powered: bool, vdd_nom: f64, vss_nom: f64) -> (f64, f64, f64) {
    if rail_powered { (vdd_pin, vss_pin, vdd_pin - vss_pin) } else { (vdd_nom, vss_nom, vdd_nom - vss_nom) }
}

/// Helper to stamp a linear RC branch `1/r || c` between `(a, b)` under `cf`.
#[inline]
fn stamp_rc<S: MnaSink>(
    sink: &mut S,
    a: Node,
    b: Node,
    r: f64,
    c: f64,
    v_prev: f64,
    v_m: f64,
    i_prev: f64,
    cf: Option<Coef>,
) {
    let g_r = if r.is_finite() && r > 0.0 { 1.0 / r.max(R_MIN) } else { 0.0 };
    if g_r > 0.0 {
        sink.add_cond(a, b, g_r);
    }
    if c > 0.0
        && let Some(cf) = cf
    {
        let g_c = cf.a0 * c;
        let k = c * (cf.a1 * v_prev + cf.a2 * v_m) + cf.b1 * i_prev;
        sink.add_cond(a, b, g_c);
        sink.add_rhs(a, -k);
        sink.add_rhs(b, k);
    }
}

// ===========================================================================
// 1. ANALOG OP-AMP MACROMODEL (`el_opamp`)
// ===========================================================================

/// Behavioral single-pole slew-rate-limited operational amplifier parameters (`el_opamp`).
///
/// Formulated with internal dominant-pole voltage `v1` (1 MNA branch unknown):
/// `C_p dv1/dt + v1/R_p + I_aw(v1) = I_max tanh(g_m0 (v_inp - v_inm - V_os) / I_max)`,
/// where `g_m0 = 2π · GBW · C_p`, `R_p = A_0 / g_m0`, `I_max = SR · C_p`.
#[derive(Clone, Debug, PartialEq)]
pub struct OpAmpParams {
    /// Differential input resistance [Ω].
    pub rin: f64,
    /// Differential input capacitance [F].
    pub cin: f64,
    /// Open-loop DC gain `A_0` [-].
    pub a0: f64,
    /// Gain-bandwidth product [Hz].
    pub gbw: f64,
    /// Slew rate [V/s].
    pub sr: f64,
    /// Output series resistance [Ω].
    pub rout: f64,
    /// Input offset voltage `V_os` [V].
    pub vos: f64,
    /// Output saturation headroom below rails [V].
    pub vdrop: f64,
    /// When `true`, rails come from `(vdd, vss)` pins and load current is drawn from them;
    /// when `false`, uses `(vdd_nom, vss_nom)`.
    pub rail_powered: bool,
    pub vdd_nom: f64,
    pub vss_nom: f64,
    /// Quiescent supply current [A].
    pub iq: f64,
    /// Internal dominant-pole scaling capacitance [F] (cancels from observables; default `10 pF`).
    pub cp: f64,
}

impl Default for OpAmpParams {
    fn default() -> Self {
        Self {
            rin: 1.0e12,
            cin: 2.0e-12,
            a0: 1.0e5,
            gbw: 10.0e6,
            sr: 1.0e7,
            rout: 50.0,
            vos: 0.0,
            vdrop: 0.1,
            rail_powered: true,
            vdd_nom: 15.0,
            vss_nom: -15.0,
            iq: 1.0e-3,
            cp: 10.0e-12,
        }
    }
}

impl OpAmpParams {
    #[inline]
    fn pole_coeffs(&self) -> (f64, f64, f64, f64) {
        let cp = self.cp.max(1e-15);
        let gbw = self.gbw.max(1.0);
        let a0 = self.a0.max(1.0);
        let gm0 = std::f64::consts::TAU * gbw * cp;
        let rp = a0 / gm0;
        let imax = self.sr.max(1.0) * cp;
        (cp, gm0, rp, imax)
    }
}

/// Runtime state of `el_opamp` (allocates `1` MNA unknown `x[br]` representing internal pole `v1`).
#[derive(Clone, Debug)]
pub struct OpAmpModel {
    pub params: OpAmpParams,
    /// Nodes `[inp, inm, out, vdd, vss]`.
    pub inp: Node,
    pub inm: Node,
    pub out: Node,
    pub vdd: Node,
    pub vss: Node,
    pub heat: Option<Heat>,
    /// Newton operating point `[v_inp, v_inm, v_out, v_dd, v_ss, v1]`.
    pub vid_op: f64,
    pub vout_op: f64,
    pub vdd_op: f64,
    pub vss_op: f64,
    pub v1_op: f64,
    /// Differential input cap history (`v_id0, v_idm, i_cin0`).
    pub vid0: f64,
    pub vidm: f64,
    pub icin0: f64,
    /// Pole cap history (`v1_0, v1_m, i_cp0`).
    pub v1_0: f64,
    pub v1_m: f64,
    pub icp0: f64,
    /// Committed outputs.
    pub i_out: f64,
    pub p_diss: f64,
    pub e_diss: f64,
}

impl OpAmpModel {
    pub fn new(params: OpAmpParams, inp: Node, inm: Node, out: Node, vdd: Node, vss: Node) -> Self {
        let (vdd_op, vss_op) = (params.vdd_nom, params.vss_nom);
        Self {
            params,
            inp,
            inm,
            out,
            vdd,
            vss,
            heat: None,
            vid_op: 0.0,
            vout_op: 0.5 * (vdd_op + vss_op),
            vdd_op,
            vss_op,
            v1_op: 0.0,
            vid0: 0.0,
            vidm: 0.0,
            icin0: 0.0,
            v1_0: 0.0,
            v1_m: 0.0,
            icp0: 0.0,
            i_out: 0.0,
            p_diss: 0.0,
            e_diss: 0.0,
        }
    }

    /// Updates Newton linearization point from `[v_inp, v_inm, v_out, v_dd, v_ss]` and `v1`.
    pub fn update_newton(&mut self, v_nodes: [f64; 5], v1: f64) {
        self.vid_op = v_nodes[0] - v_nodes[1];
        self.vout_op = v_nodes[2];
        let (vdd, vss, _) =
            resolve_rails(v_nodes[3], v_nodes[4], self.params.rail_powered, self.params.vdd_nom, self.params.vss_nom);
        self.vdd_op = vdd;
        self.vss_op = vss;
        self.v1_op = v1;
    }

    /// Evaluates nonlinear transconductance stage and output rail-clamp stage at current `*_op`.
    fn eval_stages(&self) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
        let (_, gm0, rp, imax) = self.params.pole_coeffs();
        let dv_rail = self.vdd_op - self.vss_op;
        let powered = dv_rail > 2.0 * self.params.vdrop + 1e-4;
        let v_mid = 0.5 * (self.vdd_op + self.vss_op);

        // Input tanh gain stage (disabled cleanly if rails collapse).
        let (i_gm, gm_eff) = if powered || !self.params.rail_powered {
            let vid = self.vid_op - self.params.vos;
            let arg = (gm0 * vid / imax).clamp(-200.0, 200.0);
            let th = arg.tanh();
            let sech2 = 1.0 - th * th;
            (imax * th, gm0 * sech2)
        } else {
            (0.0, 0.0)
        };

        // Soft anti-windup diode clamp on v1 keeping overload recovery physical.
        let half_span = (0.5 * dv_rail - self.params.vdrop).max(0.0);
        let aw_limit = half_span + 0.1;
        let g_aw = 100.0 / rp.max(1.0);
        let (sp_hi, sig_hi) = softplus_val_der(self.v1_op - aw_limit, 0.02);
        let (sp_lo, sig_lo) = softplus_val_der(-aw_limit - self.v1_op, 0.02);
        let i_aw = g_aw * (sp_hi - sp_lo);
        let g_aw_eff = g_aw * (sig_hi + sig_lo);

        // Rail-clamped output voltage v_clamp(v_mid + v1, vss + vdrop, vdd - vdrop).
        let v_lo = self.vss_op + self.params.vdrop;
        let v_hi = self.vdd_op - self.params.vdrop;
        let (v_clamp, dc_dvraw, dc_dlo, dc_dhi) = smooth_clamp(v_mid + self.v1_op, v_lo, v_hi, 0.02);
        // Since v_mid = 0.5*(vdd+vss), v_lo = vss+vdrop, v_hi = vdd-vdrop:
        let dc_dv1 = dc_dvraw;
        let dc_dvdd = 0.5 * dc_dvraw + dc_dhi;
        let dc_dvss = 0.5 * dc_dvraw + dc_dlo;
        (i_gm, gm_eff, i_aw, g_aw_eff, v_clamp, dc_dv1, dc_dvdd, dc_dvss)
    }

    /// Stamps `el_opamp` (`inp, inm, out, vdd, vss` + branch row `br_row` for `v1`) into `MnaSink`.
    pub fn stamp<S: MnaSink>(&self, sink: &mut S, br_row: usize, cf: Option<Coef>) {
        let (cp, _, rp, _) = self.params.pole_coeffs();
        // 1. Differential input impedance Rin || Cin across (inp, inm).
        stamp_rc(sink, self.inp, self.inm, self.params.rin, self.params.cin, self.vid0, self.vidm, self.icin0, cf);

        // 2. Pole row `br_row`: C_p dv1/dt + v1/R_p + I_aw(v1) - I_gm(vid) = 0
        let (i_gm, gm_eff, i_aw, g_aw_eff, v_clamp, dc_dv1, dc_dvdd, dc_dvss) = self.eval_stages();
        let a0 = cf.map(|c| c.a0).unwrap_or(0.0);
        let hist = cf.map(|c| cp * (c.a1 * self.v1_0 + c.a2 * self.v1_m) + c.b1 * self.icp0).unwrap_or(0.0);
        let g_pole = cp * a0 + 1.0 / rp.max(1e-6) + g_aw_eff;
        sink.add_br_br(br_row, br_row, g_pole);
        sink.add_br_mat(br_row, self.inp, -gm_eff);
        sink.add_br_mat(br_row, self.inm, gm_eff);
        let rhs_pole = (i_gm - gm_eff * self.vid_op) - (i_aw - g_aw_eff * self.v1_op) - hist;
        sink.add_br_rhs(br_row, rhs_pole);

        // 3. Output stage behind Rout: I_leaving_out = g_out * (v_out - v_clamp)
        let g_out = 1.0 / self.params.rout.max(R_MIN);
        sink.add_mat(self.out, self.out, g_out);
        sink.add_mat_br(self.out, br_row, -g_out * dc_dv1);
        let mut lin_clamp = dc_dv1 * self.v1_op;
        if self.params.rail_powered {
            sink.add_mat(self.out, self.vdd, -g_out * dc_dvdd);
            sink.add_mat(self.out, self.vss, -g_out * dc_dvss);
            lin_clamp += dc_dvdd * self.vdd_op + dc_dvss * self.vss_op;
        }
        let v_clamp_const = v_clamp - lin_clamp;
        sink.add_rhs(self.out, g_out * v_clamp_const);

        // 4. Rail current draw (when rail_powered):
        if self.params.rail_powered {
            let i_out_op = g_out * (v_clamp - self.vout_op);
            let (i_src, sig_src) = softplus_val_der(i_out_op, 1e-4);
            let i_sink = i_src - i_out_op;
            let sig_sink = 1.0 - sig_src;
            let dv_rail = self.vdd_op - self.vss_op;
            let (dv_pos, s_pos) = softplus_val_der(dv_rail, 0.05);
            let e_q = (-dv_pos / 0.5).exp();
            let iq_eff = self.params.iq.max(0.0) * (1.0 - e_q);
            let g_iq = self.params.iq.max(0.0) / 0.5 * e_q * s_pos;
            // Current leaving vdd into opamp = iq_eff + i_src; leaving opamp into vss = iq_eff + i_sink.
            // Linearize i_out = g_out * (v_clamp - v_out):
            sink.add_cond(self.vdd, self.vss, g_iq);
            let iq_const = iq_eff - g_iq * dv_rail;
            // vdd stamps from i_src(i_out): di_src/dx = sig_src * g_out * (dv_clamp/dx - dv_out/dx)
            let g_src = sig_src * g_out;
            sink.add_mat(self.vdd, self.out, -g_src);
            sink.add_mat_br(self.vdd, br_row, g_src * dc_dv1);
            sink.add_mat(self.vdd, self.vdd, g_src * dc_dvdd);
            sink.add_mat(self.vdd, self.vss, g_src * dc_dvss);
            let i_src_const = i_src - sig_src * (i_out_op) + g_src * v_clamp_const; // = i_src - g_src*(lin_clamp - vout_op)
            let rhs_vdd = -(iq_const + i_src - g_src * (lin_clamp - self.vout_op));
            sink.add_rhs(self.vdd, rhs_vdd);
            let _ = i_src_const;

            // vss sinks (iq_eff + i_sink), so current leaving vss into opamp is -(iq_eff + i_sink):
            let g_snk = sig_sink * g_out;
            sink.add_mat(self.vss, self.out, -g_snk);
            sink.add_mat_br(self.vss, br_row, g_snk * dc_dv1);
            sink.add_mat(self.vss, self.vdd, g_snk * dc_dvdd);
            sink.add_mat(self.vss, self.vss, g_snk * dc_dvss);
            let rhs_vss = iq_const + i_sink - g_snk * (self.vout_op - lin_clamp);
            sink.add_rhs(self.vss, rhs_vss);
        }
    }

    /// Small-signal AC admittance stamp around DC operating point (`omega` in rad/s).
    pub fn stamp_ac<F>(&self, br_row: usize, omega: f64, mut add: F)
    where
        F: FnMut(Option<Node>, Option<usize>, Option<Node>, Option<usize>, Complex64),
    {
        let (cp, _, rp, _) = self.params.pole_coeffs();
        let (_, gm_eff, _, g_aw_eff, _, dc_dv1, dc_dvdd, dc_dvss) = self.eval_stages();
        // Input:
        let y_in = Complex64::new(1.0 / self.params.rin.max(R_MIN), omega * self.params.cin.max(0.0));
        add(Some(self.inp), None, Some(self.inp), None, y_in);
        add(Some(self.inm), None, Some(self.inm), None, y_in);
        add(Some(self.inp), None, Some(self.inm), None, -y_in);
        add(Some(self.inm), None, Some(self.inp), None, -y_in);
        // Pole equation:
        let y_pole = Complex64::new(1.0 / rp.max(1e-6) + g_aw_eff, omega * cp);
        add(None, Some(br_row), None, Some(br_row), y_pole);
        add(None, Some(br_row), Some(self.inp), None, Complex64::new(-gm_eff, 0.0));
        add(None, Some(br_row), Some(self.inm), None, Complex64::new(gm_eff, 0.0));
        // Output stage:
        let g_out = Complex64::new(1.0 / self.params.rout.max(R_MIN), 0.0);
        add(Some(self.out), None, Some(self.out), None, g_out);
        add(Some(self.out), None, None, Some(br_row), -g_out * dc_dv1);
        if self.params.rail_powered {
            add(Some(self.out), None, Some(self.vdd), None, -g_out * dc_dvdd);
            add(Some(self.out), None, Some(self.vss), None, -g_out * dc_dvss);
        }
    }

    /// Small-signal AC terminal currents `(i_in, i_into_out)` into the op-amp at `inp` and `out`
    /// consistent with [`Self::stamp_ac`].
    pub fn ac_currents(
        &self,
        v_inp: Complex64,
        v_inm: Complex64,
        v_out: Complex64,
        v_dd: Complex64,
        v_ss: Complex64,
        v1: Complex64,
        omega: f64,
    ) -> (Complex64, Complex64) {
        let (_, _, _, _, _, dc_dv1, dc_dvdd, dc_dvss) = self.eval_stages();
        let y_in = Complex64::new(1.0 / self.params.rin.max(R_MIN), omega * self.params.cin.max(0.0));
        let i_in = (v_inp - v_inm) * y_in;
        let g_out = 1.0 / self.params.rout.max(R_MIN);
        let mut dv_clamp = v1 * dc_dv1;
        if self.params.rail_powered {
            dv_clamp += v_dd * dc_dvdd + v_ss * dc_dvss;
        }
        let i_into_out = (v_out - dv_clamp) * g_out;
        (i_in, i_into_out)
    }

    pub fn refresh_derivs(&mut self, v_nodes: [f64; 5], v1: f64, cf_be: Coef) {
        self.update_newton(v_nodes, v1);
        let (cp, _, _, _) = self.params.pole_coeffs();
        self.icin0 = self.params.cin * cf_be.a0 * (self.vid_op - self.vid0);
        self.icp0 = cp * cf_be.a0 * (v1 - self.v1_0);
    }

    pub fn commit(&mut self, v_nodes: [f64; 5], v1: f64, h: f64, cf: Coef, t_amb: f64) {
        self.update_newton(v_nodes, v1);
        let (cp, _, _, _) = self.params.pole_coeffs();
        self.icin0 =
            self.params.cin * (cf.a0 * self.vid_op + cf.a1 * self.vid0 + cf.a2 * self.vidm) + cf.b1 * self.icin0;
        self.vidm = self.vid0;
        self.vid0 = self.vid_op;

        self.icp0 = cp * (cf.a0 * v1 + cf.a1 * self.v1_0 + cf.a2 * self.v1_m) + cf.b1 * self.icp0;
        self.v1_m = self.v1_0;
        self.v1_0 = v1;

        let (_, _, _, _, v_clamp, _, _, _) = self.eval_stages();
        let i_out = (v_clamp - self.vout_op) / self.params.rout.max(R_MIN);
        self.i_out = i_out;
        let dv_rail = (self.vdd_op - self.vss_op).max(0.0);
        let p = if self.params.rail_powered {
            let (i_src, _) = softplus_val_der(i_out, 1e-4);
            let i_sink = i_src - i_out;
            let iq_eff = self.params.iq.max(0.0) * (1.0 - (-dv_rail / 0.5).exp());
            (self.vdd_op - self.vout_op).max(0.0) * i_src
                + (self.vout_op - self.vss_op).max(0.0) * i_sink
                + dv_rail * iq_eff
        } else {
            ((v_clamp - self.vout_op).powi(2) / self.params.rout.max(R_MIN)).max(0.0)
        };
        self.p_diss = p.max(0.0);
        self.e_diss += self.p_diss * h;
        if let Some(hh) = &mut self.heat {
            hh.step(self.p_diss, h, t_amb);
        }
    }

    pub fn lte_slots(&self) -> [(f64, f64); 2] {
        let (cp, _, _, _) = self.params.pole_coeffs();
        [(self.vid0, self.icin0 / self.params.cin.max(1e-30)), (self.v1_0, self.icp0 / cp.max(1e-30))]
    }
}

// ===========================================================================
// 2. COMPARATOR (`el_comparator`) & SCHMITT TRIGGER (`el_schmitt`)
// ===========================================================================

/// Behavioral comparator with hysteresis, propagation delay pole `τ_d = t_pd / ln 2`, and
/// push-pull or open-drain output stage (`el_comparator`).
#[derive(Clone, Debug)]
pub struct ComparatorModel {
    pub open_drain: bool,
    pub tpd: f64,
    pub hyst: f64,
    pub vos: f64,
    pub rout: f64,
    pub cin: f64,
    pub cout: f64,
    pub rin: f64,
    pub g_off: f64,
    pub rail_powered: bool,
    pub vdd_nom: f64,
    pub vss_nom: f64,
    /// Nodes `[inp, inm, out, vdd, vss]`.
    pub inp: Node,
    pub inm: Node,
    pub out: Node,
    pub vdd: Node,
    pub vss: Node,
    /// Discrete hysteresis state (`true`: output high target `1.0`, `false`: `0.0`).
    pub high: bool,
    /// Open-drain pull-down FET state (`true`: actively pulling low through `rout`; `false`: released high-Z).
    /// Transitions when the internal delayed drive `s` crosses 0.5 (exact propagation delay `t_pd` on both
    /// release and pull-down, independent of the external pull-up resistance ratio `R_pu / R_out`).
    pub od_on: bool,
    /// Delayed normalized output drive `s in [0, 1]`.
    pub s: f64,
    pub s0: f64,
    pub vid0: f64,
    pub vidm: f64,
    pub icin0: f64,
    pub vout0: f64,
    pub voutm: f64,
    pub icout0: f64,
    pub i_out: f64,
}

impl ComparatorModel {
    pub fn new(
        open_drain: bool,
        tpd: f64,
        hyst: f64,
        vos: f64,
        rout: f64,
        cin: f64,
        inp: Node,
        inm: Node,
        out: Node,
        vdd: Node,
        vss: Node,
    ) -> Self {
        Self {
            open_drain,
            tpd,
            hyst,
            vos,
            rout,
            cin,
            cout: 5.0e-15,
            rin: 1.0e8,
            g_off: GMIN,
            rail_powered: true,
            vdd_nom: 5.0,
            vss_nom: 0.0,
            inp,
            inm,
            out,
            vdd,
            vss,
            high: false,
            od_on: true,
            s: 0.0,
            s0: 0.0,
            vid0: 0.0,
            vidm: 0.0,
            icin0: 0.0,
            vout0: 0.0,
            voutm: 0.0,
            icout0: 0.0,
            i_out: 0.0,
        }
    }

    /// Crossing margin (`>= 0`: hysteresis state consistent; `< 0`: flipped across threshold).
    #[inline]
    pub fn margin(&self, v_inp: f64, v_inm: f64) -> f64 {
        let vd = v_inp - v_inm - self.vos;
        let h2 = 0.5 * self.hyst.max(0.0);
        if self.high { vd + h2 } else { h2 - vd }
    }

    /// Updates discrete hysteresis state; returns `true` if `high` toggled.
    pub fn update_state(&mut self, v_inp: f64, v_inm: f64) -> bool {
        let m = self.margin(v_inp, v_inm);
        if m < 0.0 {
            self.high = !self.high;
            true
        } else {
            false
        }
    }

    /// Exact time in `(t0 + tol, t_lim)` when the delayed internal state `s` crosses `0.5` and toggles
    /// an open-drain output pull-down transistor (`s(t) = y + (s0 - y) * exp(-(t - t0) / tau)`, `tau = t_pd / ln 2`).
    pub fn next_break(&self, t0: f64, tol: f64, t_lim: f64) -> Option<f64> {
        if !self.open_drain {
            return None;
        }
        let tau = self.tpd.max(0.0) / LN2;
        if tau <= 1e-18 {
            return None;
        }
        let dt = if self.od_on && self.high {
            // Heading high (y = 1): crosses s = 0.5 when (1 - s0) * exp(-dt / tau) = 0.5
            let num = 2.0 * (1.0 - self.s0);
            if num <= 1.0 {
                return None;
            }
            tau * num.ln()
        } else if !self.od_on && !self.high {
            // Heading low (y = 0): crosses s = 0.5 when s0 * exp(-dt / tau) = 0.5
            let num = 2.0 * self.s0;
            if num <= 1.0 {
                return None;
            }
            tau * num.ln()
        } else {
            return None;
        };
        let te = t0 + dt;
        if dt > tol && te < t_lim { Some(te) } else { None }
    }

    /// Updates the open-drain pull-down FET state `od_on` for a step of length `h` using the midpoint
    /// value of `s` (matching PWM edge sampling in `Circuit::pre_step`). Returns `true` if `od_on` toggled.
    pub fn update_open_drain(&mut self, h: f64) -> bool {
        if !self.open_drain {
            return false;
        }
        let y = if self.high { 1.0 } else { 0.0 };
        let tau = self.tpd.max(0.0) / LN2;
        let s_mid = if tau > 1e-18 && h > 0.0 { y + (self.s0 - y) * (-0.5 * h / tau).exp() } else { y };
        let next_od = s_mid < 0.5;
        if next_od != self.od_on {
            self.od_on = next_od;
            true
        } else {
            false
        }
    }

    /// Advances the first-order delay pole `τ_d = t_pd / ln 2` over step `h` from `s0`.
    pub fn prepare_step(&mut self, h: f64) {
        let y = if self.high { 1.0 } else { 0.0 };
        let tau = self.tpd.max(0.0) / LN2;
        self.s = if tau > 1e-18 && h > 0.0 { y + (self.s0 - y) * (-h / tau).exp() } else { y };
    }

    /// Resolves DC state (`high = vd >= 0`, `s = y`, `od_on = !high`).
    pub fn set_dc(&mut self, v_inp: f64, v_inm: f64) -> bool {
        let vd = v_inp - v_inm - self.vos;
        let next = if self.hyst > 0.0 {
            if self.high { vd >= -0.5 * self.hyst } else { vd > 0.5 * self.hyst }
        } else {
            vd >= 0.0
        };
        let changed = next != self.high;
        self.high = next;
        self.od_on = !next;
        self.s = if self.high { 1.0 } else { 0.0 };
        self.s0 = self.s;
        changed
    }

    pub fn stamp<S: MnaSink>(&self, sink: &mut S, vdd_pin: f64, vss_pin: f64, cf: Option<Coef>) {
        let (vdd, vss, dv) = resolve_rails(vdd_pin, vss_pin, self.rail_powered, self.vdd_nom, self.vss_nom);
        let v_ref = if self.rail_powered { self.vss } else { 0 };
        stamp_rc(sink, self.inp, self.inm, self.rin, self.cin, self.vid0, self.vidm, self.icin0, cf);
        stamp_rc(sink, self.out, v_ref, f64::INFINITY, self.cout, self.vout0, self.voutm, self.icout0, cf);
        let (gp, gn) = if dv <= 1e-6 {
            (self.g_off, self.g_off)
        } else {
            let g_on = 1.0 / self.rout.max(R_MIN);
            if self.open_drain {
                (self.g_off, if self.od_on { g_on + self.g_off } else { self.g_off })
            } else {
                (self.s * g_on + self.g_off, (1.0 - self.s) * g_on + self.g_off)
            }
        };
        if self.rail_powered {
            sink.add_cond(self.out, self.vdd, gp);
            sink.add_cond(self.out, self.vss, gn);
        } else {
            let g_tot = gp + gn;
            let v_eq = (gp * vdd + gn * vss) / g_tot.max(1e-30);
            sink.add_cond(self.out, 0, g_tot);
            sink.add_rhs(self.out, g_tot * v_eq);
        }
    }

    pub fn commit(&mut self, v_inp: f64, v_inm: f64, v_out: f64, vdd_pin: f64, vss_pin: f64, cf: Coef) {
        let vid = v_inp - v_inm;
        self.icin0 = self.cin * (cf.a0 * vid + cf.a1 * self.vid0 + cf.a2 * self.vidm) + cf.b1 * self.icin0;
        self.vidm = self.vid0;
        self.vid0 = vid;
        let (vdd, vss, dv) = resolve_rails(vdd_pin, vss_pin, self.rail_powered, self.vdd_nom, self.vss_nom);
        let v_ref_val = if self.rail_powered { vss } else { 0.0 };
        let vos_out = v_out - v_ref_val;
        self.icout0 = self.cout * (cf.a0 * vos_out + cf.a1 * self.vout0 + cf.a2 * self.voutm) + cf.b1 * self.icout0;
        self.voutm = self.vout0;
        self.vout0 = vos_out;
        self.s0 = self.s;
        let g_on = 1.0 / self.rout.max(R_MIN);
        let gp = if dv <= 1e-6 || self.open_drain { self.g_off } else { self.s * g_on + self.g_off };
        let gn = if dv <= 1e-6 {
            self.g_off
        } else if self.open_drain {
            if self.od_on { g_on + self.g_off } else { self.g_off }
        } else {
            (1.0 - self.s) * g_on + self.g_off
        };
        self.i_out = gp * (vdd - v_out) - gn * (v_out - vss);
    }
}

/// Behavioral single-ended Schmitt trigger (`el_schmitt`) with explicit `V_T+`, `V_T-` thresholds.
#[derive(Clone, Debug)]
pub struct SchmittModel {
    pub inverting: bool,
    pub vtp_frac: f64,
    pub vtn_frac: f64,
    pub tpd: f64,
    pub rout: f64,
    pub cin: f64,
    pub cout: f64,
    pub rin: f64,
    pub g_off: f64,
    pub rail_powered: bool,
    pub vdd_nom: f64,
    pub vss_nom: f64,
    pub in_pin: Node,
    pub out: Node,
    pub vdd: Node,
    pub vss: Node,
    pub input_high: bool,
    pub s: f64,
    pub s0: f64,
    pub vin0: f64,
    pub vinm: f64,
    pub icin0: f64,
    pub vout0: f64,
    pub voutm: f64,
    pub icout0: f64,
}

impl SchmittModel {
    pub fn new(
        inverting: bool,
        vtp_frac: f64,
        vtn_frac: f64,
        tpd: f64,
        rout: f64,
        cin: f64,
        cout: f64,
        in_pin: Node,
        out: Node,
        vdd: Node,
        vss: Node,
    ) -> Self {
        let s_init = if inverting { 1.0 } else { 0.0 };
        Self {
            inverting,
            vtp_frac,
            vtn_frac,
            tpd,
            rout,
            cin,
            cout,
            rin: 1.0e8,
            g_off: GMIN,
            rail_powered: true,
            vdd_nom: 1.8,
            vss_nom: 0.0,
            in_pin,
            out,
            vdd,
            vss,
            input_high: false,
            s: s_init,
            s0: s_init,
            vin0: 0.0,
            vinm: 0.0,
            icin0: 0.0,
            vout0: 0.0,
            voutm: 0.0,
            icout0: 0.0,
        }
    }

    #[inline]
    pub fn thresholds(&self, vdd_pin: f64, vss_pin: f64) -> (f64, f64, f64) {
        let (vdd, vss, dv) = resolve_rails(vdd_pin, vss_pin, self.rail_powered, self.vdd_nom, self.vss_nom);
        let lo_f = self.vtn_frac.min(self.vtp_frac);
        let hi_f = self.vtp_frac.max(self.vtn_frac);
        let _ = vdd;
        (vss + lo_f * dv, vss + hi_f * dv, dv)
    }

    #[inline]
    pub fn margin(&self, v_in: f64, vdd_pin: f64, vss_pin: f64) -> f64 {
        let (vtn, vtp, _) = self.thresholds(vdd_pin, vss_pin);
        if self.input_high { v_in - vtn } else { vtp - v_in }
    }

    pub fn update_state(&mut self, v_in: f64, vdd_pin: f64, vss_pin: f64) -> bool {
        if self.margin(v_in, vdd_pin, vss_pin) < 0.0 {
            self.input_high = !self.input_high;
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn target_high(&self) -> bool {
        if self.inverting { !self.input_high } else { self.input_high }
    }

    pub fn prepare_step(&mut self, h: f64) {
        let y = if self.target_high() { 1.0 } else { 0.0 };
        let tau = self.tpd.max(0.0) / LN2;
        self.s = if tau > 1e-18 && h > 0.0 { y + (self.s0 - y) * (-h / tau).exp() } else { y };
    }

    pub fn stamp<S: MnaSink>(&self, sink: &mut S, vdd_pin: f64, vss_pin: f64, cf: Option<Coef>) {
        let (vdd, vss, dv) = resolve_rails(vdd_pin, vss_pin, self.rail_powered, self.vdd_nom, self.vss_nom);
        let v_ref = if self.rail_powered { self.vss } else { 0 };
        stamp_rc(sink, self.in_pin, v_ref, self.rin, self.cin, self.vin0, self.vinm, self.icin0, cf);
        stamp_rc(sink, self.out, v_ref, f64::INFINITY, self.cout, self.vout0, self.voutm, self.icout0, cf);
        let (gp, gn) = if dv <= 1e-6 {
            (self.g_off, self.g_off)
        } else {
            let g_on = 1.0 / self.rout.max(R_MIN);
            (self.s * g_on + self.g_off, (1.0 - self.s) * g_on + self.g_off)
        };
        if self.rail_powered {
            sink.add_cond(self.out, self.vdd, gp);
            sink.add_cond(self.out, self.vss, gn);
        } else {
            let g_tot = gp + gn;
            sink.add_cond(self.out, 0, g_tot);
            sink.add_rhs(self.out, gp * vdd + gn * vss);
        }
    }

    pub fn commit(&mut self, v_in: f64, v_out: f64, vdd_pin: f64, vss_pin: f64, cf: Coef) {
        let (_, vss, _) = resolve_rails(vdd_pin, vss_pin, self.rail_powered, self.vdd_nom, self.vss_nom);
        let v_ref = if self.rail_powered { vss } else { 0.0 };
        let vi = v_in - v_ref;
        let vo = v_out - v_ref;
        self.icin0 = self.cin * (cf.a0 * vi + cf.a1 * self.vin0 + cf.a2 * self.vinm) + cf.b1 * self.icin0;
        self.vinm = self.vin0;
        self.vin0 = vi;
        self.icout0 = self.cout * (cf.a0 * vo + cf.a1 * self.vout0 + cf.a2 * self.voutm) + cf.b1 * self.icout0;
        self.voutm = self.vout0;
        self.vout0 = vo;
        self.s0 = self.s;
    }
}

// ===========================================================================
// 3. BEHAVIORAL LOGIC GATE (`el_gate`)
// ===========================================================================

/// Supported Boolean / tri-state gate functions for `el_gate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateFunc {
    Not,
    Buf,
    And,
    Nand,
    Or,
    Nor,
    Xor,
    Xnor,
    /// 2:1 multiplexer: inputs `[a, b, sel]` (`sel=0 -> a`, `sel=1 -> b`).
    Mux2,
    /// Tri-state buffer: input `a` with active-high enable `en`.
    Tri,
}

/// Behavioral CMOS logic gate with smoothstep input sensing, asymmetric propagation delays
/// `(tp_lh, tp_hl)`, rail-connected CMOS pull-up/pull-down output stage, and thermal power.
#[derive(Clone, Debug)]
pub struct LogicGateModel {
    pub func: GateFunc,
    pub n_in: usize,
    pub vil_frac: f64,
    pub vih_frac: f64,
    pub tp_lh: f64,
    pub tp_hl: f64,
    pub rout_p: f64,
    pub rout_n: f64,
    pub cin: f64,
    pub cout: f64,
    pub rin: f64,
    pub g_off: f64,
    /// When `true`, uses `vdd_nom`/`vss_nom` internally without drawing rail pin current.
    pub internal_rails: bool,
    pub vdd_nom: f64,
    pub vss_nom: f64,
    /// Input nodes (`0..n_in.min(4)` active; for `Mux2`: `[a, b, sel]`; for `Tri`: `inputs[0]` + `en`).
    pub inputs: [Node; 4],
    pub en: Node,
    pub out: Node,
    pub vdd: Node,
    pub vss: Node,
    pub heat: Option<Heat>,
    /// Delayed output drive `s in [0, 1]` and enable drive `s_en in [0, 1]`.
    pub s: f64,
    pub s0: f64,
    pub s_en: f64,
    pub s_en0: f64,
    /// Continuous soft logic target in `[0, 1]` (used in DC operating point).
    pub y_dc: f64,
    /// Latest Boolean output state (`0` or `1`).
    pub logic_out: bool,
    /// Input & output cap history relative to `V_SS`.
    pub vin0: [f64; 5],
    pub vinm: [f64; 5],
    pub icin0: [f64; 5],
    pub vout0: f64,
    pub voutm: f64,
    pub icout0: f64,
    /// Committed telemetry: rail current `i_vdd` [A], gate dissipation `P_gate` [W], energy [J].
    pub i_vdd: f64,
    pub p_gate: f64,
    pub e_gate: f64,
}

impl LogicGateModel {
    pub fn new(func: GateFunc, n_in: usize, inputs: [Node; 4], en: Node, out: Node, vdd: Node, vss: Node) -> Self {
        let n_eff = match func {
            GateFunc::Not | GateFunc::Buf | GateFunc::Tri => 1,
            GateFunc::Mux2 => 3,
            _ => n_in.clamp(2, 4),
        };
        let init_out = matches!(func, GateFunc::Not | GateFunc::Nand | GateFunc::Nor | GateFunc::Xnor);
        let s_init = if init_out { 1.0 } else { 0.0 };
        Self {
            func,
            n_in: n_eff,
            vil_frac: 0.3,
            vih_frac: 0.7,
            tp_lh: 100.0e-12,
            tp_hl: 100.0e-12,
            rout_p: 100.0,
            rout_n: 100.0,
            cin: 5.0e-15,
            cout: 5.0e-15,
            rin: 1.0e8,
            g_off: GMIN,
            internal_rails: false,
            vdd_nom: 1.8,
            vss_nom: 0.0,
            inputs,
            en,
            out,
            vdd,
            vss,
            heat: None,
            s: s_init,
            s0: s_init,
            s_en: 1.0,
            s_en0: 1.0,
            y_dc: s_init,
            logic_out: init_out,
            vin0: [0.0; 5],
            vinm: [0.0; 5],
            icin0: [0.0; 5],
            vout0: 0.0,
            voutm: 0.0,
            icout0: 0.0,
            i_vdd: 0.0,
            p_gate: 0.0,
            e_gate: 0.0,
        }
    }

    /// Evaluates normalized smoothstep levels `u_k in [0, 1]` and soft Boolean `(y_soft, en_soft)`
    /// given input voltages `v_in = [v0, v1, v2, v3]`, `v_en`, `vdd`, `vss`.
    pub fn eval_soft(&self, v_in: [f64; 4], v_en: f64, vdd_pin: f64, vss_pin: f64) -> (f64, f64, f64) {
        let (_, vss, dv) = resolve_rails(vdd_pin, vss_pin, !self.internal_rails, self.vdd_nom, self.vss_nom);
        if dv <= 1e-6 {
            return (0.0, 0.0, 0.0);
        }
        let inv_dv = 1.0 / dv;
        let sense = |v: f64| smoothstep((v - vss) * inv_dv, self.vil_frac, self.vih_frac).0;
        let n = self.n_in.clamp(1, 4);
        let mut u = [0.0; 4];
        for k in 0..n {
            u[k] = sense(v_in[k]);
        }
        let u_en = if self.func == GateFunc::Tri { sense(v_en) } else { 1.0 };
        let y = match self.func {
            GateFunc::Not => 1.0 - u[0],
            GateFunc::Buf | GateFunc::Tri => u[0],
            GateFunc::And => u[..n].iter().product(),
            GateFunc::Nand => 1.0 - u[..n].iter().product::<f64>(),
            GateFunc::Or => 1.0 - u[..n].iter().map(|&v| 1.0 - v).product::<f64>(),
            GateFunc::Nor => u[..n].iter().map(|&v| 1.0 - v).product(),
            GateFunc::Xor => u[..n].iter().fold(0.0, |acc, &v| acc + v - 2.0 * acc * v),
            GateFunc::Xnor => 1.0 - u[..n].iter().fold(0.0, |acc, &v| acc + v - 2.0 * acc * v),
            GateFunc::Mux2 => (1.0 - u[2]) * u[0] + u[2] * u[1],
        };
        (y.clamp(0.0, 1.0), u_en, dv)
    }

    /// Evaluates crisp Boolean output `(logic_out, en_high)` from `0.5 * (V_DD + V_SS)` threshold.
    pub fn eval_bool(&self, v_in: [f64; 4], v_en: f64, vdd_pin: f64, vss_pin: f64) -> (bool, bool) {
        let (_, vss, dv) = resolve_rails(vdd_pin, vss_pin, !self.internal_rails, self.vdd_nom, self.vss_nom);
        if dv <= 1e-6 {
            return (false, false);
        }
        let v_th = vss + 0.5 * dv;
        let n = self.n_in.clamp(1, 4);
        let b = [v_in[0] >= v_th, v_in[1] >= v_th, v_in[2] >= v_th, v_in[3] >= v_th];
        let en = if self.func == GateFunc::Tri { v_en >= v_th } else { true };
        let out = match self.func {
            GateFunc::Not => !b[0],
            GateFunc::Buf | GateFunc::Tri => b[0],
            GateFunc::And => b[..n].iter().all(|&x| x),
            GateFunc::Nand => !b[..n].iter().all(|&x| x),
            GateFunc::Or => b[..n].iter().any(|&x| x),
            GateFunc::Nor => !b[..n].iter().any(|&x| x),
            GateFunc::Xor => b[..n].iter().filter(|&&x| x).count() % 2 == 1,
            GateFunc::Xnor => b[..n].iter().filter(|&&x| x).count() % 2 == 0,
            GateFunc::Mux2 => {
                if b[2] {
                    b[1]
                } else {
                    b[0]
                }
            }
        };
        (out, en)
    }

    /// Updates DC operating point continuously via smoothstep soft-Boolean (smooth fixed point
    /// for bistable loops / ring oscillators during `dc_op`!).
    pub fn update_dc(&mut self, v_in: [f64; 4], v_en: f64, vdd_pin: f64, vss_pin: f64) {
        let (y, u_en, _) = self.eval_soft(v_in, v_en, vdd_pin, vss_pin);
        self.y_dc = y;
        self.s = y;
        self.s0 = y;
        self.s_en = u_en;
        self.s_en0 = u_en;
        self.logic_out = y >= 0.5;
    }

    /// Advances transient asymmetric propagation delay `(tp_lh, tp_hl)` over step `h`.
    pub fn prepare_step(&mut self, v_in: [f64; 4], v_en: f64, vdd_pin: f64, vss_pin: f64, h: f64) {
        let (y_bool, en_bool) = self.eval_bool(v_in, v_en, vdd_pin, vss_pin);
        let y_tgt = if y_bool { 1.0 } else { 0.0 };
        let en_tgt = if en_bool { 1.0 } else { 0.0 };
        let tau = if y_tgt > self.s0 { self.tp_lh.max(0.0) / LN2 } else { self.tp_hl.max(0.0) / LN2 };
        self.s = if tau > 1e-18 && h > 0.0 { y_tgt + (self.s0 - y_tgt) * (-h / tau).exp() } else { y_tgt };
        let tau_en = 0.5 * (self.tp_lh + self.tp_hl).max(0.0) / LN2;
        self.s_en = if self.func == GateFunc::Tri && tau_en > 1e-18 && h > 0.0 {
            en_tgt + (self.s_en0 - en_tgt) * (-h / tau_en).exp()
        } else {
            en_tgt
        };
        self.logic_out = self.s >= 0.5;
    }

    /// Crossing margin (`>= 0`: soft logic side consistent with `logic_out`).
    #[inline]
    pub fn margin(&self, v_in: [f64; 4], v_en: f64, vdd_pin: f64, vss_pin: f64) -> f64 {
        let (y_soft, _, _) = self.eval_soft(v_in, v_en, vdd_pin, vss_pin);
        if self.logic_out { y_soft - 0.5 } else { 0.5 - y_soft }
    }

    /// Conductances `(G_p, G_n)` at current `(s, s_en)` guarding zero/negative rails.
    #[inline]
    pub fn output_conductances(&self, dv_rail: f64) -> (f64, f64) {
        if dv_rail <= 1e-6 {
            return (self.g_off, self.g_off);
        }
        let (sp, _) = smoothstep(self.s, 0.49, 0.51);
        let sn = 1.0 - sp;
        let gp = self.s_en * sp / self.rout_p.max(R_MIN) + self.g_off;
        let gn = self.s_en * sn / self.rout_n.max(R_MIN) + self.g_off;
        (gp, gn)
    }

    /// Stamps input loading (`R_in || C_in`), output driver (`G_p` to `vdd`, `G_n` to `vss`),
    /// and output capacitance `C_out` to `vss`.
    pub fn stamp<S: MnaSink>(&self, sink: &mut S, vdd_pin: f64, vss_pin: f64, cf: Option<Coef>) {
        let (vdd, vss, dv) = resolve_rails(vdd_pin, vss_pin, !self.internal_rails, self.vdd_nom, self.vss_nom);
        let v_ref = if self.internal_rails { 0 } else { self.vss };
        let n = self.n_in.clamp(1, 4);
        for k in 0..n {
            stamp_rc(sink, self.inputs[k], v_ref, self.rin, self.cin, self.vin0[k], self.vinm[k], self.icin0[k], cf);
        }
        if self.func == GateFunc::Tri {
            stamp_rc(sink, self.en, v_ref, self.rin, self.cin, self.vin0[4], self.vinm[4], self.icin0[4], cf);
        }
        stamp_rc(sink, self.out, v_ref, f64::INFINITY, self.cout, self.vout0, self.voutm, self.icout0, cf);

        let (gp, gn) = self.output_conductances(dv);
        if !self.internal_rails {
            sink.add_cond(self.out, self.vdd, gp);
            sink.add_cond(self.out, self.vss, gn);
        } else {
            let g_tot = gp + gn;
            sink.add_cond(self.out, 0, g_tot);
            sink.add_rhs(self.out, gp * vdd + gn * vss);
        }
    }

    pub fn commit(
        &mut self,
        v_in: [f64; 4],
        v_en: f64,
        v_out: f64,
        vdd_pin: f64,
        vss_pin: f64,
        h: f64,
        cf: Coef,
        t_amb: f64,
    ) {
        let (vdd, vss, dv) = resolve_rails(vdd_pin, vss_pin, !self.internal_rails, self.vdd_nom, self.vss_nom);
        let v_ref_val = if self.internal_rails { 0.0 } else { vss };
        let n = self.n_in.clamp(1, 4);
        for k in 0..n {
            let vi = v_in[k] - v_ref_val;
            self.icin0[k] =
                self.cin * (cf.a0 * vi + cf.a1 * self.vin0[k] + cf.a2 * self.vinm[k]) + cf.b1 * self.icin0[k];
            self.vinm[k] = self.vin0[k];
            self.vin0[k] = vi;
        }
        if self.func == GateFunc::Tri {
            let vi = v_en - v_ref_val;
            self.icin0[4] =
                self.cin * (cf.a0 * vi + cf.a1 * self.vin0[4] + cf.a2 * self.vinm[4]) + cf.b1 * self.icin0[4];
            self.vinm[4] = self.vin0[4];
            self.vin0[4] = vi;
        }
        let vo = v_out - v_ref_val;
        self.icout0 = self.cout * (cf.a0 * vo + cf.a1 * self.vout0 + cf.a2 * self.voutm) + cf.b1 * self.icout0;
        self.voutm = self.vout0;
        self.vout0 = vo;

        self.s0 = self.s;
        self.s_en0 = self.s_en;
        let (gp, gn) = self.output_conductances(dv);
        let ip = gp * (vdd - v_out);
        let in_ = gn * (v_out - vss);
        let p = if dv > 1e-6 { ((vdd - v_out) * ip + (v_out - vss) * in_).max(0.0) } else { 0.0 };
        self.i_vdd = if dv > 1e-6 { ip } else { 0.0 };
        self.p_gate = p;
        self.e_gate += p * h;
        if let Some(hh) = &mut self.heat {
            hh.step(p, h, t_amb);
        }
    }
}

// ===========================================================================
// 4. SEQUENTIAL CELLS (`el_dff`, `el_dlatch`)
// ===========================================================================

/// Active clock edge polarity for `el_dff`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeKind {
    Rising,
    Falling,
}

/// Reset behavior for `el_dff`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetMode {
    None,
    AsyncHigh,
    AsyncLow,
    SyncHigh,
}

/// D flip-flop (`el_dff`) with edge detection, async/sync reset, async set, complementary
/// `q`/`qn` outputs, and built-in `t_setup` & `t_hold` timing violation monitors.
#[derive(Clone, Debug)]
pub struct DffModel {
    pub edge: EdgeKind,
    pub reset_mode: ResetMode,
    pub t_setup: f64,
    pub t_hold: f64,
    pub tp_cq: f64,
    pub rout: f64,
    pub cin: f64,
    pub cout: f64,
    pub rin: f64,
    pub g_off: f64,
    pub init_q: bool,
    pub internal_rails: bool,
    pub vdd_nom: f64,
    pub vss_nom: f64,
    /// Pins `[d, clk, rst, set]`, `[q, qn]`, `[vdd, vss]`.
    pub d: Node,
    pub clk: Node,
    pub rst: Node,
    pub set: Node,
    pub q: Node,
    pub qn: Node,
    pub vdd: Node,
    pub vss: Node,
    pub heat: Option<Heat>,
    /// Latched logical state `Q`, previous clock & D logic states for edge/timing checks.
    pub logic_q: bool,
    pub clk_prev: bool,
    pub d_prev: bool,
    /// Last transition timestamps (`None` before first observed transition).
    pub t_d_last_change: Option<f64>,
    pub t_clk_last_edge: Option<f64>,
    pub violations: u64,
    pub setup_violations: u64,
    pub hold_violations: u64,
    pub last_violation_t: Option<f64>,
    pub last_setup_violation_t: Option<f64>,
    pub last_hold_violation_t: Option<f64>,
    /// Output slew state `s_q in [0, 1]` (`s_qn = 1 - s_q`).
    pub s_q: f64,
    pub s_q0: f64,
    pub v_in0: [f64; 4],
    pub v_inm: [f64; 4],
    pub i_in0: [f64; 4],
    pub v_out0: [f64; 2],
    pub v_outm: [f64; 2],
    pub i_out0: [f64; 2],
    pub p_diss: f64,
    pub e_diss: f64,
}

impl DffModel {
    pub fn new(
        edge: EdgeKind,
        reset_mode: ResetMode,
        init_q: bool,
        d: Node,
        clk: Node,
        rst: Node,
        set: Node,
        q: Node,
        qn: Node,
        vdd: Node,
        vss: Node,
    ) -> Self {
        let sq = if init_q { 1.0 } else { 0.0 };
        Self {
            edge,
            reset_mode,
            t_setup: 50.0e-12,
            t_hold: 30.0e-12,
            tp_cq: 150.0e-12,
            rout: 100.0,
            cin: 5.0e-15,
            cout: 5.0e-15,
            rin: 1.0e8,
            g_off: GMIN,
            init_q,
            internal_rails: false,
            vdd_nom: 1.8,
            vss_nom: 0.0,
            d,
            clk,
            rst,
            set,
            q,
            qn,
            vdd,
            vss,
            heat: None,
            logic_q: init_q,
            clk_prev: false,
            d_prev: false,
            t_d_last_change: None,
            t_clk_last_edge: None,
            violations: 0,
            setup_violations: 0,
            hold_violations: 0,
            last_violation_t: None,
            last_setup_violation_t: None,
            last_hold_violation_t: None,
            s_q: sq,
            s_q0: sq,
            v_in0: [0.0; 4],
            v_inm: [0.0; 4],
            i_in0: [0.0; 4],
            v_out0: [0.0; 2],
            v_outm: [0.0; 2],
            i_out0: [0.0; 2],
            p_diss: 0.0,
            e_diss: 0.0,
        }
    }

    #[inline]
    fn mid_thresh(&self, vdd_pin: f64, vss_pin: f64) -> (f64, f64, f64, f64) {
        let (vdd, vss, dv) = resolve_rails(vdd_pin, vss_pin, !self.internal_rails, self.vdd_nom, self.vss_nom);
        (vdd, vss, dv, vss + 0.5 * dv)
    }

    /// Crossing margin on `clk` relative to `0.5 * (V_DD + V_SS)`.
    #[inline]
    pub fn clk_margin(&self, v_clk: f64, vdd_pin: f64, vss_pin: f64) -> f64 {
        let (_, _, _, vm) = self.mid_thresh(vdd_pin, vss_pin);
        if self.clk_prev { v_clk - vm } else { vm - v_clk }
    }

    /// Evaluates clock edge, async/sync reset & set, and `t_setup` / `t_hold` timing checks
    /// at time `t1`. Call once per committed step `[t0, t1]`!
    pub fn step_logic(&mut self, t1: f64, v_d: f64, v_clk: f64, v_rst: f64, v_set: f64, vdd_pin: f64, vss_pin: f64) {
        let (_, _, dv, vm) = self.mid_thresh(vdd_pin, vss_pin);
        if dv <= 1e-6 {
            return;
        }
        let d_hi = v_d >= vm;
        let clk_hi = v_clk >= vm;
        let rst_pin_hi = self.rst != 0 && v_rst >= vm;
        let rst_pin_lo = self.rst != 0 && v_rst < vm;
        let set_active = self.set != 0 && v_set >= vm;

        let async_rst = match self.reset_mode {
            ResetMode::AsyncHigh => rst_pin_hi,
            ResetMode::AsyncLow => rst_pin_lo,
            ResetMode::None | ResetMode::SyncHigh => false,
        };

        // Track D transitions and hold violation against last active clock edge:
        if d_hi != self.d_prev {
            if let Some(t_edge) = self.t_clk_last_edge {
                if !async_rst && !set_active && (t1 - t_edge) < self.t_hold {
                    self.violations += 1;
                    self.hold_violations += 1;
                    self.last_violation_t = Some(t1);
                    self.last_hold_violation_t = Some(t1);
                }
            }
            self.t_d_last_change = Some(t1);
            self.d_prev = d_hi;
        }

        let active_edge = match self.edge {
            EdgeKind::Rising => !self.clk_prev && clk_hi,
            EdgeKind::Falling => self.clk_prev && !clk_hi,
        };
        self.clk_prev = clk_hi;

        if async_rst {
            self.logic_q = false;
        } else if set_active {
            self.logic_q = true;
        } else if active_edge {
            if self.reset_mode == ResetMode::SyncHigh && rst_pin_hi {
                self.logic_q = false;
            } else {
                if let Some(t_d) = self.t_d_last_change {
                    if (t1 - t_d) < self.t_setup {
                        self.violations += 1;
                        self.setup_violations += 1;
                        self.last_violation_t = Some(t1);
                        self.last_setup_violation_t = Some(t1);
                    }
                }
                self.logic_q = d_hi;
            }
            self.t_clk_last_edge = Some(t1);
        }
    }

    pub fn prepare_step(&mut self, h: f64) {
        let y = if self.logic_q { 1.0 } else { 0.0 };
        let tau = self.tp_cq.max(0.0) / LN2;
        self.s_q = if tau > 1e-18 && h > 0.0 { y + (self.s_q0 - y) * (-h / tau).exp() } else { y };
    }

    pub fn stamp<S: MnaSink>(&self, sink: &mut S, vdd_pin: f64, vss_pin: f64, cf: Option<Coef>) {
        let (vdd, vss, dv, _) = self.mid_thresh(vdd_pin, vss_pin);
        let v_ref = if self.internal_rails { 0 } else { self.vss };
        let in_pins = [self.d, self.clk, self.rst, self.set];
        for (k, &pin) in in_pins.iter().enumerate() {
            if pin != 0 {
                stamp_rc(sink, pin, v_ref, self.rin, self.cin, self.v_in0[k], self.v_inm[k], self.i_in0[k], cf);
            }
        }
        let out_pins = [self.q, self.qn];
        let drives = [self.s_q, 1.0 - self.s_q];
        for (k, (&pin, &s)) in out_pins.iter().zip(&drives).enumerate() {
            if pin == 0 {
                continue;
            }
            stamp_rc(sink, pin, v_ref, f64::INFINITY, self.cout, self.v_out0[k], self.v_outm[k], self.i_out0[k], cf);
            let (gp, gn) = if dv <= 1e-6 {
                (self.g_off, self.g_off)
            } else {
                let g_on = 1.0 / self.rout.max(R_MIN);
                (s * g_on + self.g_off, (1.0 - s) * g_on + self.g_off)
            };
            if !self.internal_rails {
                sink.add_cond(pin, self.vdd, gp);
                sink.add_cond(pin, self.vss, gn);
            } else {
                sink.add_cond(pin, 0, gp + gn);
                sink.add_rhs(pin, gp * vdd + gn * vss);
            }
        }
    }

    pub fn commit(
        &mut self,
        t1: f64,
        v_in: [f64; 4],
        v_out: [f64; 2],
        vdd_pin: f64,
        vss_pin: f64,
        h: f64,
        cf: Coef,
        t_amb: f64,
    ) {
        self.step_logic(t1, v_in[0], v_in[1], v_in[2], v_in[3], vdd_pin, vss_pin);
        let (vdd, vss, dv, _) = self.mid_thresh(vdd_pin, vss_pin);
        let v_ref = if self.internal_rails { 0.0 } else { vss };
        for k in 0..4 {
            let vi = v_in[k] - v_ref;
            self.i_in0[k] =
                self.cin * (cf.a0 * vi + cf.a1 * self.v_in0[k] + cf.a2 * self.v_inm[k]) + cf.b1 * self.i_in0[k];
            self.v_inm[k] = self.v_in0[k];
            self.v_in0[k] = vi;
        }
        let mut p_tot = 0.0;
        let drives = [self.s_q, 1.0 - self.s_q];
        for (k, (&vo_raw, &s)) in v_out.iter().zip(&drives).enumerate() {
            let vo = vo_raw - v_ref;
            self.i_out0[k] =
                self.cout * (cf.a0 * vo + cf.a1 * self.v_out0[k] + cf.a2 * self.v_outm[k]) + cf.b1 * self.i_out0[k];
            self.v_outm[k] = self.v_out0[k];
            self.v_out0[k] = vo;
            if dv > 1e-6 {
                let g_on = 1.0 / self.rout.max(R_MIN);
                let gp = s * g_on + self.g_off;
                let gn = (1.0 - s) * g_on + self.g_off;
                p_tot += gp * (vdd - vo_raw).powi(2) + gn * (vo_raw - vss).powi(2);
            }
        }
        self.s_q0 = self.s_q;
        self.p_diss = p_tot;
        self.e_diss += p_tot * h;
        if let Some(hh) = &mut self.heat {
            hh.step(p_tot, h, t_amb);
        }
    }
}

/// Level-sensitive D Latch (`el_dlatch`) with optional async reset and complementary `q`/`qn`.
#[derive(Clone, Debug)]
pub struct DLatchModel {
    pub active_high: bool,
    pub tp_dq: f64,
    pub tp_enq: f64,
    pub rout: f64,
    pub cin: f64,
    pub cout: f64,
    pub rin: f64,
    pub g_off: f64,
    pub internal_rails: bool,
    pub vdd_nom: f64,
    pub vss_nom: f64,
    pub d: Node,
    pub en: Node,
    pub rst: Node,
    pub q: Node,
    pub qn: Node,
    pub vdd: Node,
    pub vss: Node,
    pub heat: Option<Heat>,
    pub logic_q: bool,
    pub s_q: f64,
    pub s_q0: f64,
    pub v_in0: [f64; 3],
    pub v_inm: [f64; 3],
    pub i_in0: [f64; 3],
    pub v_out0: [f64; 2],
    pub v_outm: [f64; 2],
    pub i_out0: [f64; 2],
    pub p_diss: f64,
    pub e_diss: f64,
}

impl DLatchModel {
    pub fn new(
        active_high: bool,
        init_q: bool,
        d: Node,
        en: Node,
        rst: Node,
        q: Node,
        qn: Node,
        vdd: Node,
        vss: Node,
    ) -> Self {
        let sq = if init_q { 1.0 } else { 0.0 };
        Self {
            active_high,
            tp_dq: 120.0e-12,
            tp_enq: 120.0e-12,
            rout: 100.0,
            cin: 5.0e-15,
            cout: 5.0e-15,
            rin: 1.0e8,
            g_off: GMIN,
            internal_rails: false,
            vdd_nom: 1.8,
            vss_nom: 0.0,
            d,
            en,
            rst,
            q,
            qn,
            vdd,
            vss,
            heat: None,
            logic_q: init_q,
            s_q: sq,
            s_q0: sq,
            v_in0: [0.0; 3],
            v_inm: [0.0; 3],
            i_in0: [0.0; 3],
            v_out0: [0.0; 2],
            v_outm: [0.0; 2],
            i_out0: [0.0; 2],
            p_diss: 0.0,
            e_diss: 0.0,
        }
    }

    pub fn prepare_step(&mut self, v_d: f64, v_en: f64, v_rst: f64, vdd_pin: f64, vss_pin: f64, h: f64) {
        let (_, vss, dv) = resolve_rails(vdd_pin, vss_pin, !self.internal_rails, self.vdd_nom, self.vss_nom);
        if dv <= 1e-6 {
            return;
        }
        let vm = vss + 0.5 * dv;
        let rst_hi = self.rst != 0 && v_rst >= vm;
        let en_active = (v_en >= vm) == self.active_high;
        if rst_hi {
            self.logic_q = false;
        } else if en_active {
            self.logic_q = v_d >= vm;
        }
        let y = if self.logic_q { 1.0 } else { 0.0 };
        let tpd = if en_active { self.tp_dq.max(self.tp_enq) } else { self.tp_dq };
        let tau = tpd.max(0.0) / LN2;
        self.s_q = if tau > 1e-18 && h > 0.0 { y + (self.s_q0 - y) * (-h / tau).exp() } else { y };
    }

    pub fn stamp<S: MnaSink>(&self, sink: &mut S, vdd_pin: f64, vss_pin: f64, cf: Option<Coef>) {
        let (vdd, vss, dv) = resolve_rails(vdd_pin, vss_pin, !self.internal_rails, self.vdd_nom, self.vss_nom);
        let v_ref = if self.internal_rails { 0 } else { self.vss };
        for (k, &pin) in [self.d, self.en, self.rst].iter().enumerate() {
            if pin != 0 {
                stamp_rc(sink, pin, v_ref, self.rin, self.cin, self.v_in0[k], self.v_inm[k], self.i_in0[k], cf);
            }
        }
        for (k, (&pin, &s)) in [self.q, self.qn].iter().zip(&[self.s_q, 1.0 - self.s_q]).enumerate() {
            if pin == 0 {
                continue;
            }
            stamp_rc(sink, pin, v_ref, f64::INFINITY, self.cout, self.v_out0[k], self.v_outm[k], self.i_out0[k], cf);
            let (gp, gn) = if dv <= 1e-6 {
                (self.g_off, self.g_off)
            } else {
                let g_on = 1.0 / self.rout.max(R_MIN);
                (s * g_on + self.g_off, (1.0 - s) * g_on + self.g_off)
            };
            if !self.internal_rails {
                sink.add_cond(pin, self.vdd, gp);
                sink.add_cond(pin, self.vss, gn);
            } else {
                sink.add_cond(pin, 0, gp + gn);
                sink.add_rhs(pin, gp * vdd + gn * vss);
            }
        }
    }

    pub fn commit(
        &mut self,
        v_in: [f64; 3],
        v_out: [f64; 2],
        vdd_pin: f64,
        vss_pin: f64,
        h: f64,
        cf: Coef,
        t_amb: f64,
    ) {
        let (vdd, vss, dv) = resolve_rails(vdd_pin, vss_pin, !self.internal_rails, self.vdd_nom, self.vss_nom);
        let v_ref = if self.internal_rails { 0.0 } else { vss };
        for k in 0..3 {
            let vi = v_in[k] - v_ref;
            self.i_in0[k] =
                self.cin * (cf.a0 * vi + cf.a1 * self.v_in0[k] + cf.a2 * self.v_inm[k]) + cf.b1 * self.i_in0[k];
            self.v_inm[k] = self.v_in0[k];
            self.v_in0[k] = vi;
        }
        let mut p_tot = 0.0;
        for (k, (&vo_raw, &s)) in v_out.iter().zip(&[self.s_q, 1.0 - self.s_q]).enumerate() {
            let vo = vo_raw - v_ref;
            self.i_out0[k] =
                self.cout * (cf.a0 * vo + cf.a1 * self.v_out0[k] + cf.a2 * self.v_outm[k]) + cf.b1 * self.i_out0[k];
            self.v_outm[k] = self.v_out0[k];
            self.v_out0[k] = vo;
            if dv > 1e-6 {
                let g_on = 1.0 / self.rout.max(R_MIN);
                let gp = s * g_on + self.g_off;
                let gn = (1.0 - s) * g_on + self.g_off;
                p_tot += gp * (vdd - vo_raw).powi(2) + gn * (vo_raw - vss).powi(2);
            }
        }
        self.s_q0 = self.s_q;
        self.p_diss = p_tot;
        self.e_diss += p_tot * h;
        if let Some(hh) = &mut self.heat {
            hh.step(p_tot, h, t_amb);
        }
    }
}

// ===========================================================================
// 5. CLOCK GENERATOR (`el_clock`) & DIGITAL PATTERN SOURCE (`el_pattern`)
// ===========================================================================

/// Deterministic per-cycle Gaussian jitter hash (Box-Muller over splitmix64) so `eval(t)`
/// stays pure across rejected/retried time steps.
#[inline]
fn cycle_jitter(cycle: u64, sigma: f64) -> f64 {
    if sigma <= 0.0 {
        return 0.0;
    }
    let hash = |mut z: u64| -> f64 {
        z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    };
    let u1 = hash(cycle.wrapping_mul(2)).max(1e-12);
    let u2 = hash(cycle.wrapping_mul(2).wrapping_add(1));
    sigma * (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Digital clock generator (`el_clock`) up to GHz frequencies with duty, rise/fall ramps,
/// optional deterministic RMS cycle jitter, and output source resistance `R_out`.
#[derive(Clone, Debug, PartialEq)]
pub struct ClockGen {
    pub freq: f64,
    pub duty: f64,
    pub v_lo: f64,
    pub v_hi: f64,
    pub tr: f64,
    pub tf: f64,
    pub delay: f64,
    pub jitter_rms: f64,
    pub rout: f64,
    pub out: Node,
    pub vss: Node,
}

impl ClockGen {
    pub fn new(freq: f64, out: Node, vss: Node) -> Self {
        Self {
            freq,
            duty: 0.5,
            v_lo: 0.0,
            v_hi: 1.8,
            tr: 50.0e-12,
            tf: 50.0e-12,
            delay: 0.0,
            jitter_rms: 0.0,
            rout: 10.0,
            out,
            vss,
        }
    }

    #[inline]
    fn cycle_times(&self, k: u64) -> (f64, f64, f64, f64, f64) {
        let per = 1.0 / self.freq.max(1e-12);
        let tr = self.tr.max(0.0);
        let tf = self.tf.max(0.0);
        let d = self.duty.clamp(0.0, 1.0);
        let t_jit = cycle_jitter(k, self.jitter_rms).clamp(-0.25 * per, 0.25 * per);
        let t0 = self.delay + (k as f64) * per + if k > 0 { t_jit } else { 0.0 };
        let pw = (d * per).min((per - tr - tf).max(0.0));
        (t0, t0 + tr, t0 + tr + pw, t0 + tr + pw + tf, self.delay + ((k + 1) as f64) * per)
    }

    /// Evaluates open-circuit clock voltage relative to `vss` at time `t` [s].
    pub fn eval(&self, t: f64) -> f64 {
        if self.freq <= 0.0 || t < self.delay {
            return self.v_lo;
        }
        let per = 1.0 / self.freq;
        let k0 = ((t - self.delay) / per).floor().max(0.0) as u64;
        for k in k0.saturating_sub(1)..=k0 + 1 {
            let (t_s, t_r, t_f0, t_f1, _) = self.cycle_times(k);
            if t < t_s {
                if k == 0 {
                    return self.v_lo;
                }
                continue;
            }
            if t < t_r && t_r > t_s {
                return self.v_lo + (self.v_hi - self.v_lo) * (t - t_s) / (t_r - t_s);
            }
            if t < t_f0 {
                return self.v_hi;
            }
            if t < t_f1 && t_f1 > t_f0 {
                return self.v_hi + (self.v_lo - self.v_hi) * (t - t_f0) / (t_f1 - t_f0);
            }
            if t < self.cycle_times(k + 1).0 {
                return self.v_lo;
            }
        }
        self.v_lo
    }

    pub fn logic(&self, t: f64) -> bool {
        self.eval(t) >= 0.5 * (self.v_lo + self.v_hi)
    }

    /// Earliest edge breakpoint in `(t0, t1]` so time stepping lands accurately on GHz edges.
    pub fn next_break(&self, t0: f64, t1: f64) -> Option<f64> {
        if self.freq <= 0.0 || t1 <= t0 {
            return None;
        }
        let per = 1.0 / self.freq;
        let tol = 1e-16 + 1e-12 * per;
        let k_start = ((t0 - self.delay) / per).floor().max(0.0) as u64;
        let mut best: Option<f64> = None;
        for k in k_start.saturating_sub(1)..=k_start + 2 {
            let (a, b, c, d, _) = self.cycle_times(k);
            for pt in [a, b, c, d] {
                if pt > t0 + tol && pt <= t1 && best.is_none_or(|x| pt < x) {
                    best = Some(pt);
                }
            }
        }
        best
    }

    pub fn stamp<S: MnaSink>(&self, sink: &mut S, t: f64, dc_mode: bool) {
        let v = if dc_mode { self.v_lo } else { self.eval(t) };
        let g = 1.0 / self.rout.max(R_MIN);
        sink.add_cond(self.out, self.vss, g);
        sink.add_rhs(self.out, g * v);
        sink.add_rhs(self.vss, -g * v);
    }
}

/// Parses hex/binary/decimal pattern strings (`"0xA5, 0x3C"`, `"10110100"`, `"0,1,0,1"`) into
/// `width`-bit words (`width` in `1..=8`).
pub fn parse_pattern(text: &str, width: usize) -> Result<Vec<u8>, String> {
    let w = width.clamp(1, 8);
    let mask = ((1u16 << w) - 1) as u8;
    let tokens: Vec<&str> = text
        .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() {
        return Err("empty pattern".into());
    }
    let mut out = Vec::new();
    for tok in tokens {
        let clean = tok.replace('_', "");
        if let Some(hex) = clean.strip_prefix("0x").or_else(|| clean.strip_prefix("0X")) {
            let val = u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex '{tok}': {e}"))?;
            let n_bits = hex.len() * 4;
            if w == 1 && n_bits > 1 {
                for b in (0..n_bits).rev() {
                    out.push(((val >> b) & 1) as u8);
                }
            } else if w < 8 && val > mask as u64 && n_bits > w {
                let n_words = n_bits.div_ceil(w);
                for k in (0..n_words).rev() {
                    out.push(((val >> (k * w)) as u8) & mask);
                }
            } else {
                out.push((val as u8) & mask);
            }
        } else if let Some(bin) = clean.strip_prefix("0b").or_else(|| clean.strip_prefix("0B")) {
            let val = u64::from_str_radix(bin, 2).map_err(|e| format!("invalid binary '{tok}': {e}"))?;
            if w == 1 {
                for ch in bin.chars() {
                    out.push(if ch == '1' { 1 } else { 0 });
                }
            } else {
                out.push((val as u8) & mask);
            }
        } else if clean.len() > 1 && clean.chars().all(|c| c == '0' || c == '1') {
            if w == 1 {
                for ch in clean.chars() {
                    out.push(if ch == '1' { 1 } else { 0 });
                }
            } else {
                let bits: Vec<u8> = clean.chars().map(|c| if c == '1' { 1 } else { 0 }).collect();
                for chunk in bits.chunks(w) {
                    let mut val = 0u8;
                    for &b in chunk {
                        val = (val << 1) | b;
                    }
                    out.push(val & mask);
                }
            }
        } else {
            let val: u64 = clean.parse().map_err(|e| format!("invalid pattern token '{tok}': {e}"))?;
            out.push((val as u8) & mask);
        }
    }
    Ok(out)
}

/// Multi-pin digital pattern source (`el_pattern`) outputting `width in {1, 2, 4, 8}` pins.
#[derive(Clone, Debug, PartialEq)]
pub struct PatternGen {
    pub width: usize,
    pub f_bit: f64,
    pub words: Vec<u8>,
    pub repeat: bool,
    pub v_lo: f64,
    pub v_hi: f64,
    pub tr: f64,
    pub tf: f64,
    pub rout: f64,
    pub pins: [Node; 8],
    pub vss: Node,
}

impl PatternGen {
    pub fn from_str(
        width: usize,
        f_bit: f64,
        pattern: &str,
        repeat: bool,
        pins: [Node; 8],
        vss: Node,
    ) -> Result<Self, String> {
        let w = width.clamp(1, 8);
        let words = parse_pattern(pattern, w)?;
        Ok(Self {
            width: w,
            f_bit,
            words,
            repeat,
            v_lo: 0.0,
            v_hi: 1.8,
            tr: 50.0e-12,
            tf: 50.0e-12,
            rout: 10.0,
            pins,
            vss,
        })
    }

    #[inline]
    fn word_at(&self, idx: usize) -> u8 {
        if self.words.is_empty() {
            return 0;
        }
        if idx < self.words.len() {
            self.words[idx]
        } else if self.repeat {
            self.words[idx % self.words.len()]
        } else {
            *self.words.last().unwrap_or(&0)
        }
    }

    /// Evaluates continuous output voltages `[b0..b7]` relative to `vss` with `tr`/`tf` ramps.
    pub fn eval_pins(&self, t: f64) -> [f64; 8] {
        let mut out = [self.v_lo; 8];
        if self.words.is_empty() || self.f_bit <= 0.0 || t < 0.0 {
            let w0 = self.word_at(0);
            for b in 0..self.width.min(8) {
                if ((w0 >> b) & 1) == 1 {
                    out[b] = self.v_hi;
                }
            }
            return out;
        }
        let dt_bit = 1.0 / self.f_bit;
        let idx = (t / dt_bit).floor() as usize;
        let tau = t - (idx as f64) * dt_bit;
        let w_cur = self.word_at(idx);
        let w_prev = if idx == 0 { w_cur } else { self.word_at(idx - 1) };
        for b in 0..self.width.min(8) {
            let cur = ((w_cur >> b) & 1) == 1;
            let prev = ((w_prev >> b) & 1) == 1;
            out[b] = if cur == prev {
                if cur { self.v_hi } else { self.v_lo }
            } else if cur {
                let tr = self.tr.max(0.0);
                if tr > 0.0 && tau < tr { self.v_lo + (self.v_hi - self.v_lo) * (tau / tr) } else { self.v_hi }
            } else {
                let tf = self.tf.max(0.0);
                if tf > 0.0 && tau < tf { self.v_hi + (self.v_lo - self.v_hi) * (tau / tf) } else { self.v_lo }
            };
        }
        out
    }

    pub fn eval_bus(&self, t: f64) -> u8 {
        if self.f_bit <= 0.0 || t < 0.0 {
            return self.word_at(0);
        }
        let idx = (t * self.f_bit).floor() as usize;
        self.word_at(idx)
    }

    pub fn next_break(&self, t0: f64, t1: f64) -> Option<f64> {
        if self.f_bit <= 0.0 || self.words.len() <= 1 || t1 <= t0 {
            return None;
        }
        let dt_bit = 1.0 / self.f_bit;
        let tol = 1e-16 + 1e-12 * dt_bit;
        let k0 = (t0 / dt_bit).floor().max(0.0) as usize;
        let kmax = if self.repeat { k0 + 2 } else { (k0 + 2).min(self.words.len()) };
        let mut best: Option<f64> = None;
        for k in k0..=kmax {
            let t_edge = (k as f64) * dt_bit;
            for pt in [t_edge, t_edge + self.tr.max(0.0), t_edge + self.tf.max(0.0)] {
                if pt > t0 + tol && pt <= t1 && best.is_none_or(|x| pt < x) {
                    best = Some(pt);
                }
            }
        }
        best
    }

    pub fn stamp<S: MnaSink>(&self, sink: &mut S, t: f64, dc_mode: bool) {
        let v_pins = self.eval_pins(if dc_mode { 0.0 } else { t });
        let g = 1.0 / self.rout.max(R_MIN);
        for b in 0..self.width.min(8) {
            let pin = self.pins[b];
            if pin != 0 {
                sink.add_cond(pin, self.vss, g);
                sink.add_rhs(pin, g * v_pins[b]);
                sink.add_rhs(self.vss, -g * v_pins[b]);
            }
        }
    }
}

// ===========================================================================
// 6. MIXED-SIGNAL ADC (`el_adc`) & DAC (`el_dac`)
// ===========================================================================

/// N-bit Analog-to-Digital Converter (`el_adc`, supporting 1/4/8/12-bit up to 16-bit).
#[derive(Clone, Debug)]
pub struct AdcModel {
    pub bits: u8,
    pub v_fs: f64,
    pub v_ref_lo: f64,
    pub v_lo: f64,
    pub v_hi: f64,
    /// Periodic sampling interval [s] (`<= 0.0` uses rising edge of `clk` pin).
    pub ts: f64,
    pub rout: f64,
    pub cin: f64,
    pub tr: f64,
    pub in_pin: Node,
    pub vref_n: Node,
    pub clk: Node,
    pub bit_pins: [Node; 12],
    pub code: u16,
    pub sig_out: f64,
    pub clk_prev: bool,
    pub next_sample_t: f64,
    pub s_bits: [f64; 12],
    pub s_bits0: [f64; 12],
    pub vin0: f64,
    pub vinm: f64,
    pub icin0: f64,
}

impl AdcModel {
    pub fn new(bits: u8, v_fs: f64, in_pin: Node, vref_n: Node, clk: Node, bit_pins: [Node; 12]) -> Self {
        let bits = bits.clamp(1, 12);
        Self {
            bits,
            v_fs,
            v_ref_lo: 0.0,
            v_lo: 0.0,
            v_hi: 1.8,
            ts: 0.0,
            rout: 50.0,
            cin: 10.0e-15,
            tr: 50.0e-12,
            in_pin,
            vref_n,
            clk,
            bit_pins,
            code: 0,
            sig_out: 0.0,
            clk_prev: false,
            next_sample_t: 0.0,
            s_bits: [0.0; 12],
            s_bits0: [0.0; 12],
            vin0: 0.0,
            vinm: 0.0,
            icin0: 0.0,
        }
    }

    /// Quantizes analog voltage `v_in - v_ref_n` into `0 .. (1 << bits) - 1`.
    #[inline]
    pub fn quantize(&self, v_in: f64, v_ref_n: f64) -> (u16, f64) {
        let n_levels = (1u32 << self.bits) as f64;
        let max_code = (1u32 << self.bits) - 1;
        let u = (((v_in - v_ref_n) - self.v_ref_lo) / self.v_fs.max(1e-12)).clamp(0.0, 1.0);
        let code = (u * n_levels).floor().clamp(0.0, max_code as f64) as u16;
        let norm = code as f64 / max_code.max(1) as f64;
        (code, norm)
    }

    /// Checks clock or periodic trigger at time `t` and updates sampled `code` & `sig_out`.
    pub fn sample_if_due(&mut self, t: f64, v_in: f64, v_ref_n: f64, v_clk: f64) -> bool {
        let triggered = if self.ts > 0.0 {
            if t >= self.next_sample_t - 1e-15 {
                while self.next_sample_t <= t + 1e-15 {
                    self.next_sample_t += self.ts;
                }
                true
            } else {
                false
            }
        } else {
            let clk_hi = (v_clk - v_ref_n) >= 0.5 * (self.v_lo + self.v_hi);
            let rising = !self.clk_prev && clk_hi;
            self.clk_prev = clk_hi;
            rising
        };
        if triggered {
            let (c, norm) = self.quantize(v_in, v_ref_n);
            self.code = c;
            self.sig_out = norm;
        }
        triggered
    }

    pub fn prepare_step(&mut self, h: f64) {
        let tau = self.tr.max(0.0) / LN9;
        for b in 0..self.bits as usize {
            let tgt = if ((self.code >> b) & 1) == 1 { 1.0 } else { 0.0 };
            self.s_bits[b] =
                if tau > 1e-18 && h > 0.0 { tgt + (self.s_bits0[b] - tgt) * (-h / tau).exp() } else { tgt };
        }
    }

    pub fn stamp<S: MnaSink>(&self, sink: &mut S, cf: Option<Coef>) {
        stamp_rc(sink, self.in_pin, self.vref_n, 1.0e9, self.cin, self.vin0, self.vinm, self.icin0, cf);
        if self.clk != 0 {
            sink.add_cond(self.clk, self.vref_n, 1.0e-9);
        }
        let g = 1.0 / self.rout.max(R_MIN);
        for b in 0..self.bits as usize {
            let pin = self.bit_pins[b];
            if pin != 0 {
                let v = self.v_lo + self.s_bits[b] * (self.v_hi - self.v_lo);
                sink.add_cond(pin, self.vref_n, g);
                sink.add_rhs(pin, g * v);
                sink.add_rhs(self.vref_n, -g * v);
            }
        }
    }

    pub fn commit(&mut self, t: f64, v_in: f64, v_ref_n: f64, v_clk: f64, cf: Coef) {
        let vi = v_in - v_ref_n;
        self.icin0 = self.cin * (cf.a0 * vi + cf.a1 * self.vin0 + cf.a2 * self.vinm) + cf.b1 * self.icin0;
        self.vinm = self.vin0;
        self.vin0 = vi;
        self.s_bits0 = self.s_bits;
        self.sample_if_due(t, v_in, v_ref_n, v_clk);
    }
}

/// N-bit Digital-to-Analog Converter (`el_dac`, supporting 1/4/8/12-bit).
#[derive(Clone, Debug)]
pub struct DacModel {
    pub bits: u8,
    pub v_fs: f64,
    pub v_ref_lo: f64,
    pub v_th: f64,
    pub rout: f64,
    pub tr: f64,
    pub cin: f64,
    /// When `true`, `code = 2^N - 1` maps to `v_ref_lo + v_fs`; when `false`, binary-weighted `code / 2^N * v_fs`.
    pub full_scale_max: bool,
    pub bit_pins: [Node; 12],
    pub out: Node,
    pub vref_n: Node,
    /// Element index of the ADC whose `sig_out` is wired to this DAC's `sig_in` (the normalized word then
    /// drives the code and the bit pins are ignored); `None` decodes the bit pins unless `ext_sig` is set.
    pub sig_src: Option<usize>,
    /// External normalized word `[0, 1]` driven into `sig_in` from a wired `ctl_*` control block
    /// (`SignalGraph` via `Runtime::set_source`). When `Some`, overrides the digital bit pins.
    pub ext_sig: Option<f64>,
    pub code: u16,
    pub v_target: f64,
    pub v_drive: f64,
    pub v_drive0: f64,
    pub i_out: f64,
}

impl DacModel {
    pub fn new(bits: u8, v_fs: f64, bit_pins: [Node; 12], out: Node, vref_n: Node) -> Self {
        Self {
            bits: bits.clamp(1, 12),
            v_fs,
            v_ref_lo: 0.0,
            v_th: 0.9,
            rout: 50.0,
            tr: 1.0e-9,
            cin: 5.0e-15,
            full_scale_max: false,
            bit_pins,
            out,
            vref_n,
            sig_src: None,
            ext_sig: None,
            code: 0,
            v_target: 0.0,
            v_drive: 0.0,
            v_drive0: 0.0,
            i_out: 0.0,
        }
    }

    /// Reconstructs integer `code` and target analog voltage from optional `sig_in` `[0, 1]` or
    /// digital bit pins `b0..b{N-1}` relative to `v_ref_n`.
    pub fn decode(&mut self, sig_in: Option<f64>, bit_voltages: &[f64], v_ref_n: f64) -> (u16, f64) {
        let max_code = (1u32 << self.bits) - 1;
        let code = if let Some(s) = sig_in {
            (s.clamp(0.0, 1.0) * max_code as f64).round() as u16
        } else {
            let mut c = 0u16;
            for b in 0..self.bits as usize {
                let vb = bit_voltages.get(b).copied().unwrap_or(0.0) - v_ref_n;
                if vb >= self.v_th {
                    c |= 1u16 << b;
                }
            }
            c
        };
        let denom = if self.full_scale_max { max_code.max(1) as f64 } else { (1u32 << self.bits) as f64 };
        let v_tgt = self.v_ref_lo + (code as f64 / denom) * self.v_fs;
        self.code = code;
        self.v_target = v_tgt;
        (code, v_tgt)
    }

    pub fn prepare_step(&mut self, h: f64) {
        let tau = self.tr.max(0.0) / LN9;
        self.v_drive = if tau > 1e-18 && h > 0.0 {
            self.v_target + (self.v_drive0 - self.v_target) * (-h / tau).exp()
        } else {
            self.v_target
        };
    }

    pub fn stamp<S: MnaSink>(&self, sink: &mut S, dc_mode: bool) {
        for b in 0..self.bits as usize {
            if self.bit_pins[b] != 0 {
                sink.add_cond(self.bit_pins[b], self.vref_n, 1.0e-8);
            }
        }
        let v = if dc_mode { self.v_target } else { self.v_drive };
        let g = 1.0 / self.rout.max(R_MIN);
        sink.add_cond(self.out, self.vref_n, g);
        sink.add_rhs(self.out, g * v);
        sink.add_rhs(self.vref_n, -g * v);
    }

    pub fn commit(&mut self, v_out: f64, v_ref_n: f64) {
        self.v_drive0 = self.v_drive;
        self.i_out = (self.v_drive - (v_out - v_ref_n)) / self.rout.max(R_MIN);
    }
}

// ===========================================================================
// 7. UNIT TESTS
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pattern_parsing_formats() {
        assert_eq!(parse_pattern("0,1,0,1", 1).unwrap(), vec![0, 1, 0, 1]);
        assert_eq!(parse_pattern("10110100", 1).unwrap(), vec![1, 0, 1, 1, 0, 1, 0, 0]);
        assert_eq!(parse_pattern("0x0, 0x5, 0xA, 0xF", 4).unwrap(), vec![0, 5, 10, 15]);
        assert_eq!(parse_pattern("0xA5, 0x3C", 8).unwrap(), vec![0xA5, 0x3C]);
        assert_eq!(parse_pattern("0xA5", 1).unwrap(), vec![1, 0, 1, 0, 0, 1, 0, 1]);
    }

    #[test]
    fn gate_truth_and_zero_rail_guard() {
        let mut g = LogicGateModel::new(GateFunc::Nand, 2, [1, 2, 0, 0], 0, 3, 4, 0);
        g.internal_rails = true;
        g.vdd_nom = 1.8;
        g.vss_nom = 0.0;
        assert_eq!(g.eval_bool([0.0, 0.0, 0.0, 0.0], 0.0, 1.8, 0.0).0, true);
        assert_eq!(g.eval_bool([1.8, 0.0, 0.0, 0.0], 0.0, 1.8, 0.0).0, true);
        assert_eq!(g.eval_bool([1.8, 1.8, 0.0, 0.0], 0.0, 1.8, 0.0).0, false);
        // Zero rail guard: no NaN, output conductances drop to g_off
        let (gp, gn) = g.output_conductances(0.0);
        assert!((gp - g.g_off).abs() < 1e-18 && (gn - g.g_off).abs() < 1e-18);
    }

    #[test]
    fn dff_edge_and_setup_hold_violations() {
        let mut dff = DffModel::new(EdgeKind::Rising, ResetMode::AsyncHigh, false, 1, 2, 3, 0, 4, 5, 6, 0);
        dff.internal_rails = true;
        dff.t_setup = 50e-12;
        dff.t_hold = 30e-12;
        // D rises at t = 100 ps, clk rises at 120 ps -> dt = 20 ps < 50 ps setup violation!
        dff.step_logic(100e-12, 1.8, 0.0, 0.0, 0.0, 1.8, 0.0);
        dff.step_logic(120e-12, 1.8, 1.8, 0.0, 0.0, 1.8, 0.0);
        assert_eq!(dff.setup_violations, 1);
        assert!(dff.logic_q);
        // D drops at 130 ps -> dt = 10 ps < 30 ps hold violation!
        dff.step_logic(130e-12, 0.0, 1.8, 0.0, 0.0, 1.8, 0.0);
        assert_eq!(dff.hold_violations, 1);
        assert_eq!(dff.violations, 2);
        // Async reset clears Q
        dff.step_logic(200e-12, 0.0, 1.8, 1.8, 0.0, 1.8, 0.0);
        assert!(!dff.logic_q);
    }

    #[test]
    fn adc_dac_round_trip() {
        let adc = AdcModel::new(8, 1.8, 1, 0, 2, [0; 12]);
        let mut dac = DacModel::new(8, 1.8, [0; 12], 3, 0);
        dac.full_scale_max = true;
        let (code, norm) = adc.quantize(0.9, 0.0);
        assert_eq!(code, 128);
        let (dcode, v_out) = dac.decode(Some(norm), &[], 0.0);
        assert_eq!(dcode, code);
        assert!((v_out - 0.9).abs() < 0.01);
    }
}
