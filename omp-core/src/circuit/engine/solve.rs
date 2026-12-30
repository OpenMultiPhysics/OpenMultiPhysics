use super::snap::{ElemDynState, Snap, Stats};
use super::stamp::{build_lte_abstol, build_stamp_plan, emit, stamp_elem, stamp_elem_fast};
use super::{
    Circuit, Coef, Elem, ElemSlots, GAMMA, GMIN, Gate, Kind, Mode, Node, Options, PmsmLutRuntime, R_MIN, St, Sw,
};
use crate::circuit::control::{Controller, CtrlKind, Leg, Meas, hbridge_duties};
use crate::circuit::devices::SwitchKind;
use crate::circuit::semi::pnjlim;
use crate::circuit::waveform::{Waveform, pwm_next_edge};
use crate::model::{CircuitMethod, MIN_CIRCUIT_STEP};

impl Circuit {
    pub fn new(
        n_nodes: usize,
        mut elems: Vec<Elem>,
        legs: Vec<Leg>,
        ctrls: Vec<Controller>,
        opts: Options,
    ) -> Result<Circuit, String> {
        let mut nb = 0;
        for e in elems.iter_mut() {
            e.br = nb;
            nb += e.n_branch();
        }
        let n_unk = n_nodes.saturating_sub(1) + nb;
        let nonlinear = elems.iter().any(|e| {
            matches!(
                e.kind,
                Kind::Diode { .. }
                    | Kind::Pv(_)
                    | Kind::P2dCell(_)
                    | Kind::FuelCell(_)
                    | Kind::Mosfet(_)
                    | Kind::Bjt(_)
                    | Kind::Shockley(_)
                    | Kind::OpAmp(_)
                    | Kind::SatInd(_)
                    | Kind::Solenoid(_)
                    | Kind::Gate(_)
                    | Kind::Comparator(_)
                    | Kind::Schmitt(_)
            )
        });
        // heated components start at the ambient temperature plus their initial rise
        let t_amb = opts.t_amb;
        for e in elems.iter_mut() {
            match &mut e.kind {
                Kind::R { r, r0, heat: Some(h), .. } => {
                    h.init(t_amb);
                    *r = *r0 * h.factor();
                }
                Kind::C { heat: Some(h), .. } => {
                    h.init(t_amb);
                }
                Kind::Ind(l) => {
                    if let Some(h) = &mut l.heat {
                        h.init(t_amb);
                        let f = h.factor();
                        for w in 0..l.nw {
                            l.r[w] = l.r0[w] * f;
                        }
                    }
                }
                Kind::ConvHeat(ch) => {
                    ch.heat.init(t_amb);
                }
                Kind::Pmsm(m) => {
                    if let Some(h) = &mut m.heat {
                        h.init(t_amb);
                        m.rs = m.rs0 * h.factor();
                    }
                }
                Kind::Im(m) => {
                    if let Some(h) = &mut m.heat {
                        h.init(t_amb);
                        let f = h.factor();
                        m.rs = m.rs0 * f;
                        m.rr = m.rr0 * f;
                    }
                }
                Kind::Dcm(m) => {
                    if let Some(h) = &mut m.heat {
                        h.init(t_amb);
                        m.ra = m.ra0 * h.factor();
                    }
                }
                Kind::Batt(b) => {
                    if let Some(h) = &mut b.heat {
                        h.init(t_amb);
                        let f = h.factor();
                        b.set_r_factor(f);
                    }
                }
                Kind::Pv(c) => {
                    if let Some(h) = &mut c.heat {
                        h.init(t_amb);
                    }
                }
                Kind::Mosfet(m) => {
                    if let Some(h) = &mut m.heat {
                        h.init(t_amb);
                        m.tj = h.t;
                        m.tj_max = m.tj_max.max(m.tj);
                    }
                }
                Kind::Bjt(b) => {
                    if let Some(h) = &mut b.heat {
                        h.init(t_amb);
                        b.tj = h.t;
                        b.tj_max = b.tj_max.max(b.tj);
                    }
                }
                Kind::Shockley(s) => {
                    if let Some(h) = &mut s.heat {
                        h.init(t_amb);
                        s.tj = h.t;
                        s.tj_max = s.tj_max.max(s.tj);
                    }
                }
                Kind::SatInd(s) => {
                    if let Some(h) = &mut s.heat {
                        h.init(t_amb);
                        let ht = h.t;
                        s.refresh_temp(ht);
                    }
                }
                Kind::Solenoid(s) => {
                    if let Some(h) = &mut s.heat {
                        h.init(t_amb);
                        let ht = h.t;
                        s.refresh_temp(ht);
                    }
                }
                Kind::OpAmp(o) => {
                    if let Some(h) = &mut o.heat {
                        h.init(t_amb);
                    }
                }
                Kind::Gate(g) => {
                    if let Some(h) = &mut g.heat {
                        h.init(t_amb);
                    }
                }
                Kind::Dff(d) => {
                    if let Some(h) = &mut d.heat {
                        h.init(t_amb);
                    }
                }
                Kind::DLatch(l) => {
                    if let Some(h) = &mut l.heat {
                        h.init(t_amb);
                    }
                }
                Kind::Tec(m) => {
                    if !m.ext_h {
                        m.t_h = t_amb + 273.15;
                    }
                    if !m.ext_c {
                        m.t_c = t_amb + 273.15;
                    }
                }
                _ => {}
            }
        }
        let gates = vec![false; legs.len() * 2];
        let mut marg_idx = vec![];
        for (i, e) in elems.iter().enumerate() {
            match &e.kind {
                Kind::Sw(s) => {
                    if matches!(s.gate, Gate::Pin { .. }) {
                        marg_idx.push((i, 0u8));
                    }
                    if s.spec.kind == SwitchKind::Igbt {
                        marg_idx.push((i, 1));
                    }
                    if s.spec.diode.is_some() {
                        marg_idx.push((i, 2));
                    }
                }
                Kind::Comparator(_) | Kind::Schmitt(_) => {
                    marg_idx.push((i, 0u8));
                }
                _ => {}
            }
        }
        let has_nat = !marg_idx.is_empty();
        let mut edge_legs = vec![];
        for k in 0..legs.len() {
            let drives =
                elems.iter().any(|e| matches!(&e.kind, Kind::Sw(s) if matches!(s.gate, Gate::Driven(g) if g / 2 == k)));
            if drives && legs[k].fsw > 0.0 {
                edge_legs.push(k);
            }
        }
        // switches on a series junction node (exactly two switch terminals, ground excluded)
        let mut touch: std::collections::HashMap<Node, Vec<usize>> = std::collections::HashMap::new();
        for (i, e) in elems.iter().enumerate() {
            if let Kind::Sw(s) = &e.kind {
                for nd in [s.d, s.s] {
                    if nd != 0 {
                        touch.entry(nd).or_default().push(i);
                    }
                }
            }
        }
        let mut partners = vec![vec![]; elems.len()];
        for v in touch.values().filter(|v| v.len() == 2 && v[0] != v[1]) {
            partners[v[0]].push(v[1]);
            partners[v[1]].push(v[0]);
        }
        let fallbacks = vec![0; elems.len()];
        let oneshot_pulse_elems: Vec<usize> = elems
            .iter()
            .enumerate()
            .filter_map(|(i, e)| match &e.kind {
                Kind::V(s) | Kind::I(s) => match s.wave {
                    Waveform::Pulse { period, rise, fall, .. } if period <= 0.0 && (rise > 0.0 || fall > 0.0) => {
                        Some(i)
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect();
        let sl_abstol = build_lte_abstol(&elems, opts.lte_abstol);
        let (mat, a_lin, diag_slots, elem_slots, has_generic_elems) =
            build_stamp_plan(&elems, n_nodes, n_unk, opts.sparse_threshold);
        let mut c = Circuit {
            elems,
            n_nodes,
            gmin: vec![GMIN; n_nodes],
            legs,
            ctrls,
            opts,
            t: 0.0,
            n_unk,
            x: vec![0.0; n_unk],
            mat,
            z: vec![0.0; n_unk],
            a_lin,
            diag_slots,
            elem_slots,
            has_generic_elems,
            oneshot_pulse_elems,
            sl_abstol,
            xk_buf: Vec::with_capacity(n_unk),
            xn_buf: Vec::with_capacity(n_unk),
            ax_buf: Vec::with_capacity(n_unk),
            dx_buf: Vec::with_capacity(n_unk),
            dc_scale: 1.0,
            ptc_c: 0.0,
            ptc_x_prev: vec![],
            gates,
            restart: true,
            nonlinear,
            labels: vec![],
            out: vec![],
            stats: Stats::default(),
            h_sub: 0.0,
            h_last: 0.0,
            h_try: 0.0,
            h_lo: 0.0,
            h_hi: f64::INFINITY,
            sl_cur: vec![],
            sl_prev: vec![],
            prev_valid: false,
            has_nat,
            marg_idx,
            edge_legs,
            snap: Snap::default(),
            ev_tries: 0,
            unfrozen: false,
            partners,
            fallbacks,
            stage_frozen: true,
            sw_bad: vec![],
            be_retry: false,
            lu_tol: 1e-18,
            t_step_end: 0.0,
            quiet_restart: false,
            hold_by_reader: false,
            meter_restart: true,
            collect_dirty: false,
            recorded_nets: vec![],
        };
        // channel labels from a dummy emission
        let mut labels = vec![];
        for e in &c.elems {
            if !e.emit {
                continue;
            }
            emit(e, &c.x, c.n_nodes, 0.0, &mut |l, u, _| {
                labels.push((
                    e.comp.clone(),
                    if e.tag.is_empty() { l.to_string() } else { format!("{} {l}", e.tag) },
                    u.to_string(),
                ))
            });
        }
        for k in &c.ctrls {
            let names: &[(&str, &str)] = match &k.kind {
                // limitation channels are appended at the end so that the indices of the older channels stay
                CtrlKind::Foc(_) => &[
                    ("speed reference", "rad/s"),
                    ("torque reference", "N·m"),
                    ("id reference", "A"),
                    ("iq reference", "A"),
                    ("id", "A"),
                    ("iq", "A"),
                    ("vd command", "V"),
                    ("vq command", "V"),
                    ("modulation index", "-"),
                    ("voltage demand / limit", "-"),
                    ("current limited", "-"),
                    ("realizable torque", "N·m"),
                    ("id field weakening", "A"),
                    ("voltage limited", "-"),
                ],
                CtrlKind::Vhz(_) => &[
                    ("stator frequency", "Hz"),
                    ("voltage amplitude", "V"),
                    ("modulation index", "-"),
                    ("voltage demand / limit", "-"),
                    ("voltage limited", "-"),
                ],
                CtrlKind::Dc(_) => &[
                    ("speed reference", "rad/s"),
                    ("current reference", "A"),
                    ("voltage command", "V"),
                    ("modulation index", "-"),
                    ("voltage demand / limit", "-"),
                    ("current limited", "-"),
                    ("voltage limited", "-"),
                ],
                CtrlKind::Afe(_) => &[
                    ("DC voltage reference", "V"),
                    ("id reference", "A"),
                    ("iq reference", "A"),
                    ("id", "A"),
                    ("iq", "A"),
                    ("vd command", "V"),
                    ("vq command", "V"),
                    ("grid voltage d", "V"),
                    ("grid frequency (PLL)", "Hz"),
                    ("active power", "W"),
                    ("reactive power", "var"),
                    ("modulation index", "-"),
                    ("voltage demand / limit", "-"),
                    ("current limited", "-"),
                    ("voltage limited", "-"),
                ],
                CtrlKind::Dab(_) => &[
                    ("voltage reference", "V"),
                    ("output voltage", "V"),
                    ("primary link voltage", "V"),
                    ("output current command", "A"),
                    ("phase shift", "deg"),
                    ("phase shift demand / limit", "-"),
                    ("current limited", "-"),
                    ("phase shift limited", "-"),
                ],
            };
            for (n, u) in names {
                labels.push((k.comp.clone(), n.to_string(), u.to_string()));
            }
        }
        c.labels = labels;
        c.out = vec![0.0; c.labels.len()];
        for k in c.ctrls.iter_mut() {
            k.next_t = 0.0;
        }
        Ok(c)
    }

    /// Registers named circuit nets `(node, name)` to be recorded as standard channels
    /// `Net <name> | voltage [V]` during [`Circuit::collect`]. Replaces any previously
    /// registered nets.
    pub fn set_recorded_nets(&mut self, nets: Vec<(Node, String)>) {
        let prev = self.recorded_nets.len();
        if prev > 0 && self.labels.len() >= prev {
            let base = self.labels.len() - prev;
            self.labels.truncate(base);
            self.out.truncate(base);
        }
        for (_, name) in &nets {
            self.labels.push((format!("Net {name}"), "voltage".to_string(), "V".to_string()));
            self.out.push(0.0);
        }
        self.recorded_nets = nets;
        self.collect_dirty = true;
    }

    pub(super) fn volt(x: &[f64], n: Node) -> f64 {
        if n == 0 { 0.0 } else { x[n - 1] }
    }

    /// Whether the circuit has any switching legs or sources with a characteristic frequency.
    pub fn auto_step(&self, dt: f64) -> f64 {
        if self.opts.step > 0.0 {
            return self.opts.step.min(dt);
        }
        let mut h = dt;
        let pts = self.opts.sw_points.max(4.0);
        let has_sw = self.elems.iter().any(|e| matches!(e.kind, Kind::Sw(_)));
        for l in &self.legs {
            // When switching instants are not located, resolve dead time via the global step cap.
            // With event location enabled, `next_break` schedules exact dead-time expiries so smooth
            // conduction intervals are not globally throttled by `l.dead`.
            if !self.opts.locate_events && l.dead > 0.0 && has_sw {
                h = h.min(l.dead);
            }
            if l.fsw > 0.0 && has_sw {
                // averaged legs do not need to resolve the carrier, switching ones do
                h = h.min(1.0 / (l.fsw * pts));
            }
        }
        for e in &self.elems {
            match &e.kind {
                Kind::V(s) | Kind::I(s) => {
                    let f = s.wave.freq_hint();
                    if f > 0.0 {
                        h = h.min(1.0 / (f * 40.0));
                    }
                }
                Kind::Sw(s) => {
                    if let Gate::Pin { .. } = s.gate {
                        // gate driven by a source: handled by the source frequency
                    }
                }
                Kind::Clock(c) => {
                    if c.freq > 0.0 {
                        h = h.min(1.0 / (c.freq * 16.0));
                    }
                }
                Kind::Pattern(p) => {
                    if p.f_bit > 0.0 {
                        h = h.min(1.0 / (p.f_bit * 8.0));
                    }
                }
                Kind::Adc(a) => {
                    if a.ts > 0.0 {
                        h = h.min(a.ts);
                    }
                }
                _ => {}
            }
        }
        for k in &self.ctrls {
            h = h.min(k.ts);
        }
        h.max(MIN_CIRCUIT_STEP)
    }

    // ------------------------------------------------------------------------------ stamping

    pub(super) fn stamp(&mut self, mode: Mode, t: f64, x: &[f64]) {
        let nn = self.n_nodes;
        self.z.fill(0.0);
        let ptc_g = match mode {
            Mode::Tran { cf, .. } if self.ptc_c > 0.0 => cf.a0 * self.ptc_c,
            _ => 0.0,
        };
        let dc_scale = self.dc_scale;
        let ptc = self.ptc_c > 0.0;

        let can_fast = self.a_lin.len() == self.mat.val_len() && (!self.mat.is_sparse() || self.mat.has_pattern());
        if !can_fast {
            self.mat.clear();
            let mut st = St { a: &mut self.mat, z: &mut self.z };
            for k in 1..nn {
                st.a.add(k - 1, k - 1, self.gmin[k] + ptc_g);
                if ptc_g > 0.0
                    && let Some(&vp) = self.ptc_x_prev.get(k - 1)
                {
                    st.z[k - 1] += ptc_g * vp;
                }
            }
            for e in &self.elems {
                stamp_elem(e, &mut st, mode, t, nn, x, dc_scale, ptc);
            }
            return;
        }

        // Copy pre-stamped static linear baseline A_lin in one memcpy, then stamp dynamic slots directly.
        self.mat.load_vals_from(&self.a_lin);
        if let Some(vals) = self.mat.vals_mut() {
            for k in 1..nn {
                let s = self.diag_slots[k - 1];
                if s != usize::MAX {
                    vals[s] += self.gmin[k] + ptc_g;
                }
                if ptc_g > 0.0
                    && let Some(&vp) = self.ptc_x_prev.get(k - 1)
                {
                    self.z[k - 1] += ptc_g * vp;
                }
            }
            for (e, slots) in self.elems.iter().zip(&self.elem_slots) {
                stamp_elem_fast(e, *slots, vals, &mut self.z, mode, t, nn, dc_scale, ptc);
            }
        }
        if self.has_generic_elems {
            let mut st = St { a: &mut self.mat, z: &mut self.z };
            for (e, slots) in self.elems.iter().zip(&self.elem_slots) {
                if matches!(slots, ElemSlots::Generic) {
                    stamp_elem(e, &mut st, mode, t, nn, x, dc_scale, ptc);
                }
            }
        }
    }

    // ------------------------------------------------------------------------------ solving

    pub(super) fn solve_linear_into(&mut self, out: &mut [f64]) -> Result<(), String> {
        if self.n_unk == 0 {
            return Ok(());
        }
        self.mat.factor_tol(self.lu_tol)?;
        self.mat.solve_into(&self.z, out)
    }

    /// Resolves nonlinear devices and switch states for the step at time `t`. Returns `(flipped, converged)`.
    pub(super) fn solve_step_core(&mut self, mode: Mode, t: f64, frozen: bool) -> Result<(bool, bool), String> {
        let n = self.n_unk;
        let mut xk = std::mem::take(&mut self.xk_buf);
        let mut xn = std::mem::take(&mut self.xn_buf);
        let mut ax = std::mem::take(&mut self.ax_buf);
        let mut dx = std::mem::take(&mut self.dx_buf);
        xk.clear();
        xk.extend_from_slice(&self.x);
        xn.resize(n, 0.0);
        let mut converged = false;
        let mut flipped = false;
        let max = self.opts.max_iter.max(2);
        let nn = self.n_nodes;
        let is_dc = matches!(mode, Mode::Dc) || self.ptc_c > 0.0;
        let cf_opt = match mode {
            Mode::Dc => None,
            Mode::Tran { cf, .. } => Some(cf),
        };
        let bypass_rel = 0.1 * self.opts.reltol;
        let bypass_abs = 0.1 * self.opts.abstol;
        let mut prev_dx_scaled = f64::INFINITY;
        let mut prev_ratio = f64::INFINITY;
        let mut prev_switched = false;
        let mut chord_steps: usize = 0;
        let mut sw_sig_m1: Option<u64> = (!frozen && self.has_nat).then(|| self.switch_state_sig());
        let mut sw_sig_m2: Option<u64> = None;

        let loop_res: Result<(), String> = (|| {
            for it in 0..max {
                let mut any_limited = false;
                // Newton operating points of nonlinear semiconductor and magnetic devices
                if self.nonlinear {
                    for e in self.elems.iter_mut() {
                        let b = nn - 1 + e.br;
                        match &mut e.kind {
                            Kind::Diode { a, k, is, nvt, vd, id } => {
                                let vnew = Self::volt(&xk, *a) - Self::volt(&xk, *k);
                                let vcrit = *nvt * (*nvt / (std::f64::consts::SQRT_2 * *is)).ln();
                                let vlim = pnjlim(vnew, *vd, *nvt, vcrit);
                                if (vlim - vnew).abs() > 1e-12 {
                                    any_limited = true;
                                }
                                *vd = vlim;
                                *id = *is * ((*vd / *nvt).min(80.0).exp() - 1.0);
                            }
                            Kind::Pv(c) => {
                                c.refresh(t);
                                let v = Self::volt(&xk, c.p) - Self::volt(&xk, c.n);
                                let (i, g) = c.current(v, c.i_op);
                                c.v0 = v;
                                c.i_op = i;
                                c.g_op = g;
                            }
                            Kind::P2dCell(c) => {
                                let ib = xk.get(b).copied().unwrap_or(0.0);
                                if c.update_newton(ib) {
                                    any_limited = true;
                                }
                            }
                            Kind::FuelCell(fc) => {
                                let ib = xk.get(b).copied().unwrap_or(0.0);
                                if fc.update_newton(ib) {
                                    any_limited = true;
                                }
                            }
                            Kind::Mosfet(m) => {
                                let v = [
                                    Self::volt(&xk, m.nodes[0]),
                                    Self::volt(&xk, m.nodes[1]),
                                    Self::volt(&xk, m.nodes[2]),
                                    Self::volt(&xk, m.nodes[3]),
                                ];
                                any_limited |= m.update_newton_tol(v, bypass_rel, bypass_abs);
                            }
                            Kind::Bjt(bj) => {
                                let v = [
                                    Self::volt(&xk, bj.int_nodes[0]),
                                    Self::volt(&xk, bj.int_nodes[1]),
                                    Self::volt(&xk, bj.int_nodes[2]),
                                ];
                                bj.update_newton_intrinsic(v);
                                if (bj.v_op[0] - v[0]).abs() > 1e-12
                                    || (bj.v_op[1] - v[1]).abs() > 1e-12
                                    || (bj.v_op[2] - v[2]).abs() > 1e-12
                                {
                                    any_limited = true;
                                }
                            }
                            Kind::Shockley(s) => {
                                let v_ak = Self::volt(&xk, s.a) - Self::volt(&xk, s.k);
                                s.update_newton(v_ak, cf_opt);
                                if (s.vak_op - v_ak).abs() > 1e-12 {
                                    any_limited = true;
                                }
                            }
                            Kind::OpAmp(o) => {
                                let v_nodes = [
                                    Self::volt(&xk, o.inp),
                                    Self::volt(&xk, o.inm),
                                    Self::volt(&xk, o.out),
                                    Self::volt(&xk, o.vdd),
                                    Self::volt(&xk, o.vss),
                                ];
                                let v1 = xk.get(b).copied().unwrap_or(0.0);
                                o.update_newton(v_nodes, v1);
                            }
                            Kind::SatInd(s) => {
                                let i_tr = xk.get(b).copied().unwrap_or(0.0);
                                s.update_newton(i_tr);
                            }
                            Kind::Solenoid(s) => {
                                let i_tr = xk.get(b).copied().unwrap_or(0.0);
                                s.update_newton(i_tr, is_dc);
                            }
                            Kind::Gate(g) if is_dc => {
                                let v_in = [
                                    Self::volt(&xk, g.inputs[0]),
                                    Self::volt(&xk, g.inputs[1]),
                                    Self::volt(&xk, g.inputs[2]),
                                    Self::volt(&xk, g.inputs[3]),
                                ];
                                g.update_dc(
                                    v_in,
                                    Self::volt(&xk, g.en),
                                    Self::volt(&xk, g.vdd),
                                    Self::volt(&xk, g.vss),
                                );
                            }
                            Kind::Comparator(c) if is_dc => {
                                c.set_dc(Self::volt(&xk, c.inp), Self::volt(&xk, c.inm));
                            }
                            Kind::Schmitt(s) if is_dc => {
                                s.update_state(
                                    Self::volt(&xk, s.in_pin),
                                    Self::volt(&xk, s.vdd),
                                    Self::volt(&xk, s.vss),
                                );
                                s.prepare_step(0.0);
                            }
                            _ => {}
                        }
                    }
                }
                if is_dc {
                    // the ADCs quantize the current iterate, so that a DAC wired to their sig_out follows it
                    for e in self.elems.iter_mut() {
                        if let Kind::Adc(a) = &mut e.kind {
                            let (code, norm) = a.quantize(Self::volt(&xk, a.in_pin), Self::volt(&xk, a.vref_n));
                            a.code = code;
                            a.sig_out = norm;
                        }
                    }
                    let adc_sig = self.adc_signals();
                    for e in self.elems.iter_mut() {
                        if let Kind::Dac(d) = &mut e.kind {
                            let mut bv = [0.0; 12];
                            for k in 0..d.bits as usize {
                                bv[k] = Self::volt(&xk, d.bit_pins[k]);
                            }
                            let sig = d.sig_src.and_then(|i| adc_sig.get(i).copied().flatten()).or(d.ext_sig);
                            d.decode(sig, &bv[..d.bits as usize], Self::volt(&xk, d.vref_n));
                        }
                    }
                }
                self.stamp(mode, t, &xk);

                // Chord-Newton on fast-converging transient polish iterations for larger systems:
                // reuse the cached LU factor via residual solve `J_old * dx = z_k - J(x_k) * x_k`,
                // falling back immediately to a fresh LU factorization if convergence stalls or
                // becomes non-finite. Kept off in DC mode so operating points converge quadratically
                // to machine precision for DC adjoints and finite-difference sensitivities.
                let try_chord = !is_dc
                    && self.nonlinear
                    && n >= 24
                    && it >= 2
                    && !prev_switched
                    && !any_limited
                    && prev_ratio < 0.25
                    && chord_steps < 4
                    && self.mat.has_factor();
                let mut used_chord = false;
                if try_chord {
                    ax.resize(n, 0.0);
                    dx.resize(n, 0.0);
                    self.mat.mul_vec_into(&xk, &mut ax);
                    for i in 0..n {
                        ax[i] = self.z[i] - ax[i];
                    }
                    if self.mat.solve_into(&ax, &mut dx).is_ok() {
                        let mut finite = true;
                        let mut chord_scaled = 0.0f64;
                        for i in 0..n {
                            let v = xk[i] + dx[i];
                            if !v.is_finite() {
                                finite = false;
                                break;
                            }
                            xn[i] = v;
                            let sc = self.opts.abstol + self.opts.reltol * v.abs().max(xk[i].abs());
                            chord_scaled = chord_scaled.max(dx[i].abs() / sc);
                        }
                        if finite && (chord_scaled <= 1.0 || chord_scaled < 0.5 * prev_dx_scaled) {
                            used_chord = true;
                            chord_steps += 1;
                        }
                    }
                }
                if !used_chord {
                    chord_steps = 0;
                    self.solve_linear_into(&mut xn)?;
                }

                self.stats.iterations += 1;
                if xn.iter().any(|v| !v.is_finite()) {
                    return Err("non-finite circuit solution".into());
                }
                let changed = !frozen && self.update_states(&xn);
                flipped |= changed;
                prev_switched = changed;
                if changed && self.has_nat {
                    let sig = self.switch_state_sig();
                    // Terminate 2-cycle switch-state cycling (A -> B -> A -> B) early and flag
                    // the stage unconverged instead of burning all `max_iter` iterations. Require
                    // more iterations when nonlinear devices are present (even when un-limited,
                    // e.g. op-amps, saturating inductors, PV cells, solenoids, logic gates,
                    // comparators, Schmitt triggers) so smooth Newton settling is not cut short.
                    let min_osc_it = if self.nonlinear { 12 } else { 2 };
                    if it >= min_osc_it && !any_limited && sw_sig_m2 == Some(sig) {
                        std::mem::swap(&mut xk, &mut xn);
                        converged = false;
                        break;
                    }
                    sw_sig_m2 = sw_sig_m1;
                    sw_sig_m1 = Some(sig);
                }
                let mut dev = 0.0f64;
                let mut dx_scaled = 0.0f64;
                if self.nonlinear {
                    for (&a, &b) in xn.iter().zip(&xk) {
                        let sc = self.opts.abstol + self.opts.reltol * a.abs().max(b.abs());
                        let d = (a - b).abs();
                        dev = dev.max(d - sc);
                        dx_scaled = dx_scaled.max(d / sc);
                    }
                    prev_ratio = if prev_dx_scaled > 0.0 && prev_dx_scaled.is_finite() {
                        dx_scaled / prev_dx_scaled
                    } else {
                        f64::INFINITY
                    };
                    prev_dx_scaled = dx_scaled;
                }
                std::mem::swap(&mut xk, &mut xn);
                if !changed && dev <= 0.0 {
                    converged = true;
                    break;
                }
            }
            Ok(())
        })();

        if let Err(e) = loop_res {
            self.xk_buf = xk;
            self.xn_buf = xn;
            self.ax_buf = ax;
            self.dx_buf = dx;
            return Err(e);
        }

        std::mem::swap(&mut self.x, &mut xk);
        self.xk_buf = xk;
        self.xn_buf = xn;
        self.ax_buf = ax;
        self.dx_buf = dx;

        // Keep nonlinear device operating points synced with the final x
        if self.nonlinear {
            for e in self.elems.iter_mut() {
                let b = nn - 1 + e.br;
                match &mut e.kind {
                    Kind::Diode { a, k, is, nvt, vd, id } => {
                        let v = Self::volt(&self.x, *a) - Self::volt(&self.x, *k);
                        *vd = v;
                        *id = *is * ((*vd / *nvt).min(80.0).exp() - 1.0);
                    }
                    Kind::Mosfet(m) => {
                        let v = [
                            Self::volt(&self.x, m.nodes[0]),
                            Self::volt(&self.x, m.nodes[1]),
                            Self::volt(&self.x, m.nodes[2]),
                            Self::volt(&self.x, m.nodes[3]),
                        ];
                        m.sync_voltages_tol(v, bypass_rel, bypass_abs);
                    }
                    Kind::Bjt(bj) => {
                        let v = [
                            Self::volt(&self.x, bj.int_nodes[0]),
                            Self::volt(&self.x, bj.int_nodes[1]),
                            Self::volt(&self.x, bj.int_nodes[2]),
                        ];
                        bj.sync_voltages_intrinsic(v);
                    }
                    Kind::Shockley(s) => {
                        let v_ak = Self::volt(&self.x, s.a) - Self::volt(&self.x, s.k);
                        s.update_newton(v_ak, cf_opt);
                    }
                    Kind::OpAmp(o) => {
                        let v_nodes = [
                            Self::volt(&self.x, o.inp),
                            Self::volt(&self.x, o.inm),
                            Self::volt(&self.x, o.out),
                            Self::volt(&self.x, o.vdd),
                            Self::volt(&self.x, o.vss),
                        ];
                        let v1 = self.x.get(b).copied().unwrap_or(0.0);
                        o.update_newton(v_nodes, v1);
                    }
                    Kind::SatInd(s) => {
                        let i_tr = self.x.get(b).copied().unwrap_or(0.0);
                        s.update_newton(i_tr);
                    }
                    Kind::Solenoid(s) => {
                        let i_tr = self.x.get(b).copied().unwrap_or(0.0);
                        s.update_newton(i_tr, is_dc);
                    }
                    _ => {}
                }
            }
        }
        Ok((flipped, converged))
    }

    /// Resolves nonlinear devices and switch states for the step at time `t`. With `frozen` the switch
    /// states are kept: the caller watches the switching margins.
    /// Returns true if the iteration changed a switch state.
    pub(super) fn solve_step(&mut self, mode: Mode, t: f64, frozen: bool) -> Result<bool, String> {
        let (flipped, converged) = self.solve_step_core(mode, t, frozen)?;
        if !converged {
            self.stats.unconverged += 1;
        }
        Ok(flipped)
    }

    /// Lightweight 64-bit FNV-1a signature of all discrete switch, comparator, and Schmitt states
    /// for detecting 2-cycle state oscillation in [`Self::solve_step_core`].
    fn switch_state_sig(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, b: u8| {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x100000001b3);
        };
        for e in &self.elems {
            match &e.kind {
                Kind::Sw(s) => {
                    let bits = (s.gate_on as u8) | ((s.tr_on as u8) << 1) | ((s.d_on as u8) << 2);
                    mix(&mut h, bits);
                }
                Kind::Comparator(c) => mix(&mut h, c.high as u8),
                Kind::Schmitt(s) => mix(&mut h, s.input_high as u8),
                _ => {}
            }
        }
        h
    }

    /// Re-evaluates the on / off states of switches, diodes, comparators, and Schmitt triggers for the trial solution; true if any changed.
    pub(super) fn update_states(&mut self, x: &[f64]) -> bool {
        let mut changed = false;
        for e in self.elems.iter_mut() {
            match &mut e.kind {
                Kind::Sw(s) => {
                    let v = Self::volt(x, s.d) - Self::volt(x, s.s);
                    // gate
                    let g = match s.gate {
                        Gate::Off => false,
                        Gate::Driven(_) => s.gate_on,
                        Gate::Pin { g, th } => Self::volt(x, g) - Self::volt(x, s.s) > th,
                    };
                    if g != s.gate_on {
                        s.gate_on = g;
                        changed = true;
                    }
                    // transistor branch of an IGBT: conducts while the current is positive
                    if s.spec.kind == SwitchKind::Igbt {
                        let on = if !s.gate_on {
                            false
                        } else if s.tr_on {
                            (v - s.v_ce0) / s.r_ce >= -1e-9
                        } else {
                            v > s.v_ce0 + 1e-9
                        };
                        if on != s.tr_on {
                            s.tr_on = on;
                            changed = true;
                        }
                    }
                    // diode: anode = source, cathode = drain
                    if s.spec.diode.is_some() {
                        let vd = -v;
                        let on = if s.d_on { (vd - s.vf) / s.rd >= -1e-9 } else { vd > s.vf + 1e-9 };
                        if on != s.d_on {
                            s.d_on = on;
                            changed = true;
                        }
                    }
                }
                Kind::Comparator(c) => {
                    if c.update_state(Self::volt(x, c.inp), Self::volt(x, c.inm)) {
                        changed = true;
                    }
                }
                Kind::Schmitt(s) => {
                    if s.update_state(Self::volt(x, s.in_pin), Self::volt(x, s.vdd), Self::volt(x, s.vss)) {
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        changed
    }

    // ------------------------------------------------------------------------------ time stepping

    /// Tolerance for comparing a time with a controller sampling instant. `next_break` and `run_controllers` must
    /// use the same one: a sampling instant that `next_break` treats as already reached (within the tolerance of
    /// the step start) has to be executed by `run_controllers` at that step, otherwise the sample is skipped by a
    /// whole step, or a step is shortened to an instant that is then not recognized.
    pub(super) fn time_tol(&self) -> f64 {
        1e-6 * self.h_sub
    }

    pub(super) fn run_controllers(&mut self, t: f64) {
        let tol = self.time_tol();
        for ci in 0..self.ctrls.len() {
            if t >= self.ctrls[ci].next_t - tol {
                let ctrl_dc = self.ctrls[ci].dc;
                let vdc = Self::volt(&self.x, ctrl_dc.0) - Self::volt(&self.x, ctrl_dc.1);
                let mut m = Meas { vdc, ..Default::default() };
                // grid-connected / DAB controllers: sensed AC voltages, a second DC link and the converter leg currents
                if let Some(s) = self.ctrls[ci].sense {
                    let vn = Self::volt(&self.x, s[3]);
                    m.vabc = [
                        Self::volt(&self.x, s[0]) - vn,
                        Self::volt(&self.x, s[1]) - vn,
                        Self::volt(&self.x, s[2]) - vn,
                    ];
                }
                let aux = self.ctrls[ci].aux;
                m.v1 = Self::volt(&self.x, aux.0) - Self::volt(&self.x, aux.1);
                if matches!(self.ctrls[ci].kind, CtrlKind::Afe(_)) {
                    for (k, le) in self.ctrls[ci].leg_elems.iter().take(3).enumerate() {
                        // current from the grid into the converter = minus the current out of the leg
                        m.iabc[k] = -self.leg_out_current(le[0], le[1]);
                    }
                }
                if let Some(mi) = self.ctrls[ci].machine {
                    match &self.elems[mi].kind {
                        Kind::Pmsm(p) => {
                            let (i, th, w) = p.meas();
                            m.iabc = i;
                            m.th_e = th;
                            m.omega_m = w;
                        }
                        Kind::Im(p) => {
                            m.iabc = p.iabc;
                            m.th_e = p.th_e;
                            m.omega_m = p.mech.omega;
                        }
                        Kind::Dcm(p) => {
                            m.i_dc = p.i;
                            m.omega_m = p.mech.omega;
                        }
                        _ => {}
                    }
                }
                let ts = self.ctrls[ci].ts;
                let modulation = self.ctrls[ci].modulation;
                let legs = self.ctrls[ci].legs.clone();
                let vdc_used = if m.vdc > 1.0 { m.vdc } else { 1.0 };
                match &mut self.ctrls[ci].kind {
                    CtrlKind::Foc(f) => {
                        let v = f.sample(t, ts, &m);
                        let d = modulation.duties(v, if m.vdc > 1.0 { m.vdc } else { f.vdc_nom });
                        for (k, l) in legs.iter().enumerate() {
                            self.legs[*l].duty = d[k];
                        }
                    }
                    CtrlKind::Vhz(f) => {
                        let v = f.sample(t, ts, &m);
                        let d = modulation.duties(v, if m.vdc > 1.0 { m.vdc } else { f.vdc_nom });
                        for (k, l) in legs.iter().enumerate() {
                            self.legs[*l].duty = d[k];
                        }
                    }
                    CtrlKind::Afe(f) => {
                        let v = f.sample(t, ts, &m);
                        let d = modulation.duties(v, if m.vdc > 1.0 { m.vdc } else { f.vdc_nom });
                        for (k, l) in legs.iter().enumerate() {
                            self.legs[*l].duty = d[k];
                        }
                    }
                    CtrlKind::Dab(f) => {
                        let d = f.sample(t, ts, &m);
                        // the secondary bridge lags the primary one by D half periods
                        for l in legs.iter() {
                            self.legs[*l].phase_cmd = self.legs[*l].phase_off - 0.5 * d;
                        }
                    }
                    CtrlKind::Dc(f) => {
                        let u = f.sample(t, ts, &m);
                        let d = hbridge_duties(u, if m.vdc > 1.0 { m.vdc } else { f.vdc_nom });
                        for (k, l) in legs.iter().enumerate() {
                            self.legs[*l].duty = d[k];
                        }
                    }
                }
                let _ = vdc_used;
                let c = &mut self.ctrls[ci];
                let ts = c.ts.max(1e-12);
                c.next_t += ts;
                while c.next_t <= t + tol {
                    c.next_t += ts;
                }
            }
        }
    }

    /// Duty ratios of legs driven by a time function or mirrored from another leg.
    pub(super) fn refresh_duties(&mut self, t: f64) {
        for l in self.legs.iter_mut() {
            if let Some(d) = l.eval_open_duty(t) {
                l.duty = d;
            }
            // phase-shift operation: the carrier phase follows the shift function [deg of the switching period]
            if let Some(f) = &l.phase_fn {
                l.phase_cmd = l.phase_off - f.eval(t) / 360.0;
            }
        }
        for k in 0..self.legs.len() {
            if let Some(m) = self.legs[k].mirror {
                self.legs[k].duty = 1.0 - self.legs[m].duty;
            }
        }
    }

    /// Current flowing out of a converter leg into its output node (switching legs: high-side minus low-side device current).
    pub(super) fn leg_out_current(&self, hi: usize, lo: usize) -> f64 {
        match &self.elems[hi].kind {
            Kind::Sw(h) => {
                let l = match self.elems.get(lo).map(|e| &e.kind) {
                    Some(Kind::Sw(l)) => l.i_tr - l.i_d,
                    _ => 0.0,
                };
                (h.i_tr - h.i_d) - l
            }
            Kind::AvgLeg { .. } => -self.x.get(self.n_nodes - 1 + self.elems[hi].br).copied().unwrap_or(0.0),
            _ => 0.0,
        }
    }

    /// Sets the duty of the averaged legs to its value at time `t`: open-loop duties (time function, mirror) follow `t`,
    /// a held controller output is unchanged. Used for the stages of a composite step, which end at different times.
    pub(super) fn set_avg_duties(&mut self, t: f64) {
        let d: Vec<f64> = (0..self.legs.len()).map(|k| self.leg_duty(k, t)).collect();
        for e in self.elems.iter_mut() {
            if let Kind::AvgLeg { leg, duty, .. } = &mut e.kind {
                *duty = d[*leg];
            }
        }
    }

    /// Duty ratio of leg `k` at time `t` (time function, mirror of another leg, or the held controller output).
    pub(super) fn leg_duty(&self, k: usize, t: f64) -> f64 {
        let l = &self.legs[k];
        if let Some(d) = l.eval_open_duty(t) {
            d
        } else if let Some(m) = l.mirror {
            1.0 - self.leg_duty(m, t)
        } else {
            l.duty
        }
    }

    /// Earliest breakpoint in (t0, t_lim] (or `t_lim`): controller sampling instants and, when switching
    /// instants are located, PWM edges, dead-time expiries and the edges of sources.
    pub(super) fn next_break(&self, t0: f64, t_lim: f64) -> f64 {
        let mut tb = t_lim;
        let tol = self.time_tol();
        for c in &self.ctrls {
            if c.next_t > t0 + tol && c.next_t < tb {
                tb = c.next_t;
            }
        }
        if !self.opts.locate_events {
            return tb;
        }
        for &k in &self.edge_legs {
            let l = &self.legs[k];
            if let Some(te) = pwm_next_edge(l.carrier, l.fsw, l.phase, &|t| self.leg_duty(k, t), t0, tb)
                && te > t0 + tol
                && te < tb
            {
                tb = te;
            }
            if let Some(te) = l.dead_end(t0)
                && te > t0 + tol
                && te < tb
            {
                tb = te;
            }
            // If a PWM command edge occurs right at t0, `pre_step` will initiate a dead-time
            // interval `[t0, t0 + l.dead]`; schedule its expiry so steps larger than `l.dead`
            // still land exactly at the dead-time turn-on instant.
            if l.dead > 0.0 {
                let tiny = (1e-9 / l.fsw).min(0.25 * l.dead);
                let t_probe = t0 + tiny;
                let cmd_now = l.cmd_at(self.leg_duty(k, t_probe), t_probe);
                if let Some(te) = l.pending_dead_end(cmd_now, t0)
                    && te > t0 + tol
                    && te < tb
                {
                    tb = te;
                }
            }
        }
        for e in &self.elems {
            match &e.kind {
                Kind::V(s) | Kind::I(s) => {
                    if let Some(te) = s.wave.next_break(t0, tb)
                        && te > t0 + tol
                        && te < tb
                    {
                        tb = te;
                    }
                }
                Kind::Clock(c) => {
                    if let Some(te) = c.next_break(t0, tb)
                        && te > t0 + tol
                        && te < tb
                    {
                        tb = te;
                    }
                }
                Kind::Pattern(p) => {
                    if let Some(te) = p.next_break(t0, tb)
                        && te > t0 + tol
                        && te < tb
                    {
                        tb = te;
                    }
                }
                Kind::Adc(a) => {
                    if a.ts > 0.0 && a.next_sample_t > t0 + tol && a.next_sample_t < tb {
                        tb = a.next_sample_t;
                    }
                }
                Kind::Comparator(c) => {
                    if let Some(te) = c.next_break(t0, tol, tb) {
                        tb = te;
                    }
                }
                _ => {}
            }
        }
        tb
    }

    /// Gate commands, averaged duties and source jumps of the step from `t0` to `t0 + h`. Gates are taken at
    /// the middle of the step when switching instants are located (no edge lies inside the step), else at its end.
    pub(super) fn pre_step(&mut self, t0: f64, h: f64) {
        let locate = self.opts.locate_events;
        let t1 = t0 + h;
        self.refresh_duties(t1);
        let (t_eval, t_mark) = if locate { (t0 + 0.5 * h, t0) } else { (t1, t1) };
        let mut changed = false;
        for k in 0..self.legs.len() {
            let duty = self.leg_duty(k, t_eval);
            let cmd = self.legs[k].cmd_at(duty, t_eval);
            let l = &mut self.legs[k];
            if l.apply(cmd, t_mark) {
                changed = true;
            }
            self.gates[2 * k] = l.gate_hi;
            self.gates[2 * k + 1] = l.gate_lo;
        }
        let gates = &self.gates;
        let legs = &self.legs;
        let mut jump = false;
        let mut held = false;
        for e in self.elems.iter_mut() {
            match &mut e.kind {
                Kind::Sw(s) => {
                    if let Gate::Driven(k) = s.gate {
                        s.gate_on = gates[k];
                    }
                }
                Kind::AvgLeg { leg, duty, .. } => {
                    // a controller output is held over its sampling period (zero-order hold): its change is a jump of
                    // the leg voltage, so the step restarts with the derivatives of the new voltage (otherwise the
                    // trapezoidal stage integrates it as a ramp from the old value and the plant receives a volt-second
                    // error of ½·γ·h·Δv per sample)
                    let l = &legs[*leg];
                    if l.duty_fn.is_none() && l.mirror.is_none() && (l.duty - *duty).abs() > 1e-12 {
                        held = true;
                    }
                    *duty = l.duty;
                }
                Kind::PiezoPort(mp) => {
                    // `v_bar` is a zero-order-hold mechanical velocity held across the macro step; a change is a step
                    // in `i_em = n · v_bar`, so refresh capacitor derivatives at `t0+` instead of letting TR-BDF2
                    // Stage 1 integrate a ramp from the previous macro step's velocity.
                    if (mp.v_bar - mp.v_bar_prev).abs() > 1e-12 {
                        held = true;
                        mp.v_bar_prev = mp.v_bar;
                    }
                }
                Kind::V(s) | Kind::I(s) => {
                    if s.wave.has_edges() {
                        let tv = if locate { t0 + 1e-6 * h } else { t1 };
                        let v = s.wave.eval(tv);
                        let span = match &s.wave {
                            Waveform::Pulse { v1, v2, .. } => (v2 - v1).abs(),
                            Waveform::Pwm { lo, hi, .. } => (hi - lo).abs(),
                            _ => v.abs().max(s.last.abs()),
                        };
                        if (v - s.last).abs() > 0.05 * span {
                            jump = true;
                        }
                    }
                }
                Kind::Comparator(c) => {
                    if c.update_open_drain(h) {
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        if changed || jump {
            self.restart = true;
        } else if held && !self.restart {
            self.restart = true;
            self.quiet_restart = true;
        }
    }

    /// Normalized word `sig_out` of every ADC by element index (`None` for other elements), read by DACs
    /// whose `sig_in` is wired to an ADC. Empty when no DAC uses the signal path.
    pub(super) fn adc_signals(&self) -> Vec<Option<f64>> {
        if !self.elems.iter().any(|e| matches!(&e.kind, Kind::Dac(d) if d.sig_src.is_some())) {
            return vec![];
        }
        self.elems.iter().map(|e| if let Kind::Adc(a) = &e.kind { Some(a.sig_out) } else { None }).collect()
    }

    /// Source values of a stage ending at `t_src` (edges: the value just before the end), machine companions,
    /// behavioral logic delays, and solenoid stroke predictions.
    pub(super) fn prepare_stage(&mut self, t0: f64, h: f64, t_src: f64, cf: Coef) -> Result<(), String> {
        let edge = self.opts.locate_events;
        let adc_sig = self.adc_signals();
        let x = &self.x;
        for e in self.elems.iter_mut() {
            match &mut e.kind {
                Kind::V(s) | Kind::I(s) => {
                    let tv =
                        if s.wave.has_edges() { if edge { t_src - 1e-6 * h } else { self.t_step_end } } else { t_src };
                    s.last = s.wave.eval(tv);
                }
                Kind::Pmsm(m) => {
                    if m.mech.ext && (!m.mech.ext_w0.is_finite() || !m.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                    if let Some(lr) = e.pmsm_lut.as_deref_mut() {
                        lr.prepare(m, t0, h, cf);
                    } else {
                        m.prepare(t0, h, cf);
                    }
                }
                Kind::Im(m) => {
                    if m.mech.ext && (!m.mech.ext_w0.is_finite() || !m.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                    m.prepare(t0, h, cf);
                }
                Kind::Dcm(m) => {
                    if m.mech.ext && (!m.mech.ext_w0.is_finite() || !m.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                }
                Kind::Solenoid(s) => {
                    if s.mech.ext && (!s.mech.ext_w0.is_finite() || !s.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                    s.prepare(t0, h, cf);
                }
                Kind::Comparator(c) => c.prepare_step(h),
                Kind::Schmitt(s) => s.prepare_step(h),
                Kind::Gate(g) => {
                    let v_in = [
                        Self::volt(x, g.inputs[0]),
                        Self::volt(x, g.inputs[1]),
                        Self::volt(x, g.inputs[2]),
                        Self::volt(x, g.inputs[3]),
                    ];
                    g.prepare_step(v_in, Self::volt(x, g.en), Self::volt(x, g.vdd), Self::volt(x, g.vss), h);
                }
                Kind::Dff(d) => d.prepare_step(h),
                Kind::DLatch(l) => {
                    l.prepare_step(
                        Self::volt(x, l.d),
                        Self::volt(x, l.en),
                        Self::volt(x, l.rst),
                        Self::volt(x, l.vdd),
                        Self::volt(x, l.vss),
                        h,
                    );
                }
                Kind::Adc(a) => a.prepare_step(h),
                Kind::Dac(d) => {
                    let mut bv = [0.0; 12];
                    for k in 0..d.bits as usize {
                        bv[k] = Self::volt(x, d.bit_pins[k]);
                    }
                    let sig = d.sig_src.and_then(|i| adc_sig.get(i).copied().flatten()).or(d.ext_sig);
                    d.decode(sig, &bv[..d.bits as usize], Self::volt(x, d.vref_n));
                    d.prepare_step(h);
                }
                Kind::LossSum { dcp, dcn, tau_sw, e_sw_pool, g_sw, .. } => {
                    let v_dc = (Self::volt(x, *dcp) - Self::volt(x, *dcn)).abs();
                    if *e_sw_pool > 1e-18 && v_dc > 1.0 && h > 0.0 && *tau_sw > 0.0 {
                        let frac = 1.0 - (-h / *tau_sw).exp();
                        let p_target = (*e_sw_pool * frac) / h;
                        *g_sw = (p_target / (v_dc * v_dc)).min(1.0 / R_MIN);
                    } else {
                        *g_sw = 0.0;
                    }
                }
                _ => {}
            }
        }
        // Update averaged-converter switching-loss DC-bus conductances from current leg currents and V_dc.
        let nn = self.n_nodes;
        for ei in 0..self.elems.len() {
            let info = if let Kind::ConvHeat(ch) = &self.elems[ei].kind
                && !ch.avg_idx.is_empty()
                && ch.e_sw > 0.0
                && ch.fsw > 0.0
            {
                let v_dc = (Self::volt(&self.x, ch.dcp) - Self::volt(&self.x, ch.dcn)).abs();
                if v_dc > 1.0 {
                    let mut p_sw = 0.0;
                    for &ai in &ch.avg_idx {
                        let br_a = self.elems[ai].br;
                        let i_abs = self.x.get(nn - 1 + br_a).copied().unwrap_or(0.0).abs();
                        let scale = if ch.i_ref > 0.0 && ch.v_ref > 0.0 {
                            (i_abs / ch.i_ref) * (v_dc / ch.v_ref)
                        } else {
                            1.0
                        };
                        p_sw += ch.fsw * ch.e_sw * scale;
                    }
                    Some((p_sw / (v_dc * v_dc)).min(1.0 / R_MIN))
                } else {
                    Some(0.0)
                }
            } else {
                None
            };
            if let Some(g) = info
                && let Kind::ConvHeat(ch) = &mut self.elems[ei].kind
            {
                ch.g_loss = g;
            }
        }
        Ok(())
    }

    /// Propagates converter thermal-hub temperatures (`Kind::ConvHeat`) into bridge switches (`t_case`)
    /// and averaged legs (`r_on(T)`).
    pub fn sync_conv_temps(&mut self) {
        for ei in 0..self.elems.len() {
            let (t_c, sw_list, avg_list, r_on_t) = match &self.elems[ei].kind {
                Kind::ConvHeat(ch) => {
                    let r_t = ch.r_on0 * (1.0 + ch.tc_r * (ch.heat.t - 25.0)).max(0.05);
                    (ch.heat.t, ch.sw_idx.clone(), ch.avg_idx.clone(), r_t)
                }
                _ => continue,
            };
            for si in sw_list {
                if let Kind::Sw(s) = &mut self.elems[si].kind {
                    s.t_case = t_c;
                    if s.ext_case && (s.spec.thermal.r_jc <= 0.0 || (self.t == 0.0 && s.foster == [0.0; 3])) {
                        s.tj = t_c;
                        s.tj_max = s.tj_max.max(t_c);
                        s.refresh_params();
                    }
                }
            }
            for ai in avg_list {
                if let Kind::AvgLeg { r_on, .. } = &mut self.elems[ai].kind {
                    *r_on = r_on_t;
                }
            }
        }
    }

    /// One solved and committed stage of length `h` from `t0` (sources evaluated at `t_src`).
    /// Returns `(flipped, converged)`.
    pub(super) fn run_stage(
        &mut self,
        cf: Coef,
        h: f64,
        t0: f64,
        t_src: f64,
        frozen: bool,
    ) -> Result<(bool, bool), String> {
        self.t = t0;
        self.sync_conv_temps();
        self.prepare_stage(t0, h, t_src, cf)?;
        let (flipped, converged) = self.solve_step_core(Mode::Tran { h, cf }, t0 + h, frozen)?;
        if !converged && self.opts.step_halving {
            return Ok((flipped, false));
        }
        self.stage_frozen = frozen;
        self.commit(h, cf);
        self.h_last = h;
        if flipped {
            self.restart = true;
        }
        if self.opts.adaptive {
            self.shift_slots();
        }
        Ok((flipped, converged))
    }

    /// Consistent initialization at the start of a step after a switching event: the circuit is solved once
    /// with the dynamic states frozen (a tiny backward-Euler step) in the new topology, which gives the state
    /// derivatives (capacitor currents, inductor voltages, machine terminal voltages) the trapezoidal stage needs.
    /// Returns `Ok(true)` if any capacitive / semiconductor charge state jumped impulsively over the `eps` step
    /// (signaling the caller to use L-stable backward Euler instead of trapezoidal `b1 = -1` ringing).
    pub(super) fn refresh_derivs(&mut self, t0: f64, h: f64) -> Result<bool, String> {
        let eps = (1e-3 * h).max(1e-18);
        let cf = Coef::be(eps);
        let nn = self.n_nodes;
        let locate = self.opts.locate_events;
        for e in self.elems.iter_mut() {
            match &mut e.kind {
                Kind::V(s) | Kind::I(s) => {
                    s.last =
                        s.wave.eval(if locate { if s.wave.has_edges() { t0 + 1e-6 * h } else { t0 } } else { t0 + h })
                }
                Kind::Pmsm(m) => {
                    if m.mech.ext && (!m.mech.ext_w0.is_finite() || !m.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                    if let Some(lr) = e.pmsm_lut.as_deref_mut() {
                        lr.prepare(m, t0, eps, cf);
                    } else {
                        m.prepare(t0, eps, cf);
                    }
                }
                Kind::Im(m) => {
                    if m.mech.ext && (!m.mech.ext_w0.is_finite() || !m.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                    m.prepare(t0, eps, cf);
                }
                Kind::Dcm(m) => {
                    if m.mech.ext && (!m.mech.ext_w0.is_finite() || !m.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                }
                Kind::Solenoid(s) => {
                    if s.mech.ext && (!s.mech.ext_w0.is_finite() || !s.mech.ext_acc.is_finite()) {
                        return Err(format!("{}: non-finite external shaft state from mechanics", e.comp));
                    }
                    s.prepare(t0, eps, cf);
                }
                _ => {}
            }
        }
        self.t = t0;
        self.lu_tol = 1e-28;
        let solved = self.solve_step(Mode::Tran { h: eps, cf }, t0 + eps, false);
        self.lu_tol = 1e-18;
        solved?;
        let x: &[f64] = &self.x;
        let mut impulsive = false;
        for e in self.elems.iter_mut() {
            let br = e.br;
            match &mut e.kind {
                Kind::C { a, b, c, esr, v0, i0, .. } => {
                    let v = Self::volt(x, *a) - Self::volt(x, *b);
                    let gc = *c * cf.a0;
                    let i_new = gc * (v - *v0) / (1.0 + gc * *esr);
                    let vc = v - *esr * i_new;
                    if (vc - *v0).abs() > 0.05 * (1.0 + vc.abs().max(v0.abs())) {
                        impulsive = true;
                    }
                    *i0 = i_new;
                }
                Kind::Ind(l) => {
                    for w in 0..l.nw {
                        let cur = x[nn - 1 + br + w];
                        let v = Self::volt(x, l.p[w]) - Self::volt(x, l.n[w]);
                        l.vl0[w] = v - l.r[w].max(R_MIN) * cur;
                    }
                }
                Kind::Dcm(m) => {
                    let cur = x[nn - 1 + br];
                    let v = Self::volt(x, m.p) - Self::volt(x, m.n);
                    m.vl = v - m.ra * cur - m.k * m.mech.predict(t0, eps);
                }
                Kind::Pmsm(m) => m.set_terminal_voltage([
                    Self::volt(x, m.nodes[0]),
                    Self::volt(x, m.nodes[1]),
                    Self::volt(x, m.nodes[2]),
                ]),
                Kind::Im(m) => m.set_terminal_voltage([
                    Self::volt(x, m.nodes[0]),
                    Self::volt(x, m.nodes[1]),
                    Self::volt(x, m.nodes[2]),
                ]),
                Kind::Mosfet(m) => {
                    let v = [
                        Self::volt(x, m.nodes[0]),
                        Self::volt(x, m.nodes[1]),
                        Self::volt(x, m.nodes[2]),
                        Self::volt(x, m.nodes[3]),
                    ];
                    let q_old = m.q0;
                    m.refresh_derivs(v, cf);
                    for k in 0..4 {
                        if (m.eval.q[k] - q_old[k]).abs() > 0.05 * (1e-13 + m.eval.q[k].abs().max(q_old[k].abs())) {
                            impulsive = true;
                        }
                    }
                }
                Kind::Bjt(bj) => {
                    let v = [
                        Self::volt(x, bj.int_nodes[0]),
                        Self::volt(x, bj.int_nodes[1]),
                        Self::volt(x, bj.int_nodes[2]),
                    ];
                    let q_old = bj.q0;
                    bj.refresh_derivs(v, cf);
                    for k in 0..3 {
                        if (bj.eval.q[k] - q_old[k]).abs() > 0.05 * (1e-13 + bj.eval.q[k].abs().max(q_old[k].abs())) {
                            impulsive = true;
                        }
                    }
                }
                Kind::Shockley(s) => {
                    let q_old = s.q0;
                    s.refresh_derivs(Self::volt(x, s.a) - Self::volt(x, s.k), cf);
                    if (s.q_d - q_old).abs() > 0.05 * (1e-13 + s.q_d.abs().max(q_old.abs())) {
                        impulsive = true;
                    }
                }
                Kind::SatInd(s) => {
                    let cur = x[nn - 1 + br];
                    let v = Self::volt(x, s.p) - Self::volt(x, s.n);
                    s.refresh_derivs(cur, v);
                }
                Kind::Solenoid(s) => {
                    let cur = x[nn - 1 + br];
                    let v = Self::volt(x, s.p) - Self::volt(x, s.n);
                    s.refresh_derivs(cur, v);
                }
                Kind::OpAmp(o) => {
                    let v_nodes = [
                        Self::volt(x, o.inp),
                        Self::volt(x, o.inm),
                        Self::volt(x, o.out),
                        Self::volt(x, o.vdd),
                        Self::volt(x, o.vss),
                    ];
                    o.refresh_derivs(v_nodes, x[nn - 1 + br], cf);
                }
                // quantities integrated by the trapezoidal rule start from their value in the new topology
                // (meters do NOT take the artificial eps = 1e-3·h impulse sample — `meter_restart` makes
                // `commit` integrate the first post-restart stage with its right-endpoint value instead)
                Kind::Sw(s) => {
                    let v = Self::volt(x, s.d) - Self::volt(x, s.s);
                    let (i_tr, i_d) = s.currents(v);
                    s.p_cond = (v * i_tr).max(0.0) + (-v * i_d).max(0.0);
                }
                _ => {}
            }
        }
        self.meter_restart = true;
        if self.opts.adaptive {
            let mut cur = std::mem::take(&mut self.sl_cur);
            self.slots(&mut cur);
            self.sl_cur = cur;
            self.prev_valid = false;
        }
        Ok(impulsive)
    }

    // ---- state variables for the error control

    /// (value, derivative) of the dynamic state variables: capacitor voltages, inductor and armature currents.
    pub(super) fn slots(&self, out: &mut Vec<(f64, f64)>) {
        out.clear();
        for e in &self.elems {
            match &e.kind {
                Kind::C { c, v0, i0, .. } => out.push((*v0, *i0 / c.max(1e-30))),
                Kind::Ind(l) => {
                    if l.nw == 1 {
                        out.push((l.i0[0], l.vl0[0] / l.l[0][0].max(1e-30)));
                    } else {
                        let det = (l.l[0][0] * l.l[1][1] - l.l[0][1] * l.l[1][0]).max(1e-60);
                        out.push((l.i0[0], (l.l[1][1] * l.vl0[0] - l.l[0][1] * l.vl0[1]) / det));
                        out.push((l.i0[1], (l.l[0][0] * l.vl0[1] - l.l[1][0] * l.vl0[0]) / det));
                    }
                }
                Kind::Dcm(m) => out.push((m.i, m.vl / m.la.max(1e-30))),
                // PMSM: dq flux linkages, dψd/dt = −R·id + ωe ψq + vd, dψq/dt = −R·iq − ωe ψd + vq
                Kind::Pmsm(m) => {
                    let we = m.pp * m.mech.omega;
                    let [pd, pq] = m.psi;
                    if e.pmsm_lut.is_some() {
                        out.push((pd, -m.rs * m.idq[0] + we * pq + m.vdq[0]));
                        out.push((pq, -m.rs * m.idq[1] - we * pd + m.vdq[1]));
                    } else {
                        let (rd, rq) = (m.rs / m.ld.max(1e-30), m.rs / m.lq.max(1e-30));
                        out.push((pd, -rd * pd + we * pq + m.vdq[0] + rd * m.psif));
                        out.push((pq, -we * pd - rq * pq + m.vdq[1]));
                    }
                }
                // induction machine: stator and rotor flux linkages (alpha, beta), see `Im::prepare`
                Kind::Im(m) => {
                    let we = m.pp * m.mech.omega;
                    let (a, b, c) = (m.rs / m.lsgm.max(1e-30), m.rr / m.lsgm.max(1e-30), m.rr / m.lm.max(1e-30));
                    let x = m.x;
                    let d = [x[0] - x[2], x[1] - x[3]];
                    out.push((x[0], m.vab[0] - a * d[0]));
                    out.push((x[1], m.vab[1] - a * d[1]));
                    out.push((x[2], b * d[0] - c * x[2] - we * x[3]));
                    out.push((x[3], b * d[1] - c * x[3] + we * x[2]));
                }
                // battery polarization voltages: dv/dt = (R·i − v)/(R·C)
                Kind::Batt(b) => {
                    for k in &b.rc {
                        out.push((k.v, (k.r * b.i - k.v) / (k.r * k.c).max(1e-30)));
                    }
                }
                Kind::Mosfet(m) => out.extend_from_slice(&m.lte_slots()),
                Kind::Bjt(b) => out.extend_from_slice(&b.lte_slots()),
                Kind::Shockley(s) => out.push(s.lte_slot()),
                Kind::SatInd(s) => out.push(s.lte_slot()),
                Kind::Solenoid(s) => out.push(s.lte_slot()),
                Kind::OpAmp(o) => out.extend_from_slice(&o.lte_slots()),
                _ => {}
            }
        }
    }

    pub(super) fn shift_slots(&mut self) {
        let mut new = Vec::with_capacity(self.sl_cur.len());
        self.slots(&mut new);
        self.sl_prev.clear();
        self.sl_prev.extend(self.sl_cur.iter().map(|s| s.1));
        self.sl_cur = new;
        self.prev_valid = true;
    }

    /// Normalized local truncation error estimate of the step of length `h` (≤ 1: accepted).
    /// `s0`: states at the start, `sg`: after the trapezoidal stage of a TR-BDF2 step, `fp`/`hp`: derivatives at
    /// the point before the start and the length of the step before.
    pub(super) fn lte_norm(
        &self,
        s0: &[(f64, f64)],
        sg: Option<&[(f64, f64)]>,
        fp: &[f64],
        hp: f64,
        pv: bool,
        h: f64,
    ) -> f64 {
        let s1 = &self.sl_cur;
        let (rt, at) = (self.opts.lte_reltol, self.opts.lte_abstol);
        let mut worst = 0.0f64;
        for k in 0..s1.len().min(s0.len()) {
            let err = if let Some(sg) = sg {
                // Hosea–Shampine: LTE ≈ 2 C h D with D = f₀/γ − f_γ/(γ(1−γ)) + f₁/(1−γ) and C = (3γ² − 4γ + 2) / (12 (2 − γ))
                let d = s0[k].1 / GAMMA - sg[k].1 / (GAMMA * (1.0 - GAMMA)) + s1[k].1 / (1.0 - GAMMA);
                0.080_88 * h * d.abs()
            } else {
                match self.opts.method {
                    CircuitMethod::BackwardEuler => 0.5 * h * (s1[k].1 - s0[k].1).abs(),
                    m => {
                        if !pv || fp.len() != s1.len() || hp <= 0.0 {
                            return 0.0;
                        }
                        let dd2 = ((s1[k].1 - s0[k].1) / h - (s0[k].1 - fp[k]) / hp) / (h + hp);
                        // trapezoidal: h³ x‴ / 12, BDF2: 2 h³ x‴ / 9, with x‴ ≈ 2 f[t₋₁, t₀, t₁]
                        let c = if m == CircuitMethod::Trapezoidal { 1.0 / 6.0 } else { 4.0 / 9.0 };
                        c * h * h * h * dd2.abs()
                    }
                }
            };
            let slot_at = self.sl_abstol.get(k).copied().unwrap_or(at);
            let sc = slot_at + rt * s0[k].0.abs().max(s1[k].0.abs());
            worst = worst.max(err / sc);
        }
        worst
    }

    // ---- switching margins

    /// Margins of the switch states for the solution `x` (≥ 0: the state is consistent; the unit is amperes
    /// or volts depending on the quantity that decides). Layout follows `marg_idx`.
    pub(super) fn margins(&self, x: &[f64], out: &mut Vec<f64>) {
        out.clear();
        for e in &self.elems {
            match &e.kind {
                Kind::Sw(s) => {
                    let (m, n) = Self::sw_margins(x, s);
                    out.extend_from_slice(&m[..n]);
                }
                Kind::Comparator(c) => out.push(c.margin(Self::volt(x, c.inp), Self::volt(x, c.inm))),
                Kind::Schmitt(s) => {
                    out.push(s.margin(Self::volt(x, s.in_pin), Self::volt(x, s.vdd), Self::volt(x, s.vss)))
                }
                _ => {}
            }
        }
    }

    /// Margins of one switch (at most three: gate pin, IGBT channel, diode) and their number; the same
    /// criteria as [`Circuit::update_states`].
    pub(super) fn sw_margins(x: &[f64], s: &Sw) -> ([f64; 3], usize) {
        let mut m = [0.0; 3];
        let mut n = 0;
        let v = Self::volt(x, s.d) - Self::volt(x, s.s);
        if let Gate::Pin { g, th } = s.gate {
            let vg = Self::volt(x, g) - Self::volt(x, s.s) - th;
            m[n] = if s.gate_on { vg } else { -vg };
            n += 1;
        }
        if s.spec.kind == SwitchKind::Igbt {
            m[n] = if !s.gate_on {
                f64::INFINITY
            } else if s.tr_on {
                (v - s.v_ce0) / s.r_ce + 1e-9
            } else {
                s.v_ce0 + 1e-9 - v
            };
            n += 1;
        }
        if s.spec.diode.is_some() {
            let vd = -v;
            m[n] = if s.d_on { (vd - s.vf) / s.rd + 1e-9 } else { s.vf + 1e-9 - vd };
            n += 1;
        }
        (m, n)
    }

    /// Switches the state behind margin `k`.
    pub(super) fn flip(&mut self, k: usize) {
        let (i, what) = self.marg_idx[k];
        match &mut self.elems[i].kind {
            Kind::Sw(s) => match what {
                0 => s.gate_on = !s.gate_on,
                1 => s.tr_on = !s.tr_on,
                _ => s.d_on = !s.d_on,
            },
            Kind::Comparator(c) => c.high = !c.high,
            Kind::Schmitt(s) => s.input_high = !s.input_high,
            _ => {}
        }
    }

    // ---- stepping

    pub(super) fn take_snapshot(&mut self, t0: f64) {
        let tol = self.time_tol();
        let sn = &mut self.snap;
        sn.t = self.t;
        sn.x.clone_from(&self.x);
        if sn.kinds.len() != self.elems.len() {
            sn.kinds.clear();
            sn.kinds.reserve(self.elems.len());
            for e in &mut self.elems {
                sn.kinds.push(ElemDynState::from_kind(&mut e.kind));
            }
        } else {
            for (dst, e) in sn.kinds.iter_mut().zip(&mut self.elems) {
                dst.capture(&mut e.kind);
            }
        }
        sn.pmsm_luts.clear();
        sn.pmsm_luts.extend(self.elems.iter().map(|e| e.pmsm_lut.as_deref().map(PmsmLutRuntime::snap)));
        sn.legs.clone_from(&self.legs);
        sn.gates.clone_from(&self.gates);
        sn.restart = self.restart;
        sn.meter_restart = self.meter_restart;
        sn.h_last = self.h_last;
        sn.sl_cur.clone_from(&self.sl_cur);
        sn.sl_prev.clone_from(&self.sl_prev);
        sn.prev_valid = self.prev_valid;
        let due = self.ctrls.iter().any(|c| t0 >= c.next_t - tol);
        sn.ctrls_valid = due;
        if due {
            sn.ctrls.clone_from(&self.ctrls);
        }
    }

    pub(super) fn restore_snapshot(&mut self) {
        let sn = &self.snap;
        self.t = sn.t;
        self.x.clone_from(&sn.x);
        for (e, k) in self.elems.iter_mut().zip(&sn.kinds) {
            k.restore(&mut e.kind);
        }
        for (e, ls) in self.elems.iter_mut().zip(&sn.pmsm_luts) {
            if let (Some(lr), Some(s)) = (e.pmsm_lut.as_deref_mut(), *ls) {
                lr.restore(s);
            }
        }
        self.legs.clone_from(&sn.legs);
        self.gates.clone_from(&sn.gates);
        self.restart = sn.restart;
        self.meter_restart = sn.meter_restart;
        self.h_last = sn.h_last;
        self.sl_cur.clone_from(&sn.sl_cur);
        self.sl_prev.clone_from(&sn.sl_prev);
        self.prev_valid = sn.prev_valid;
        if sn.ctrls_valid {
            self.ctrls.clone_from(&sn.ctrls);
        }
    }
}
