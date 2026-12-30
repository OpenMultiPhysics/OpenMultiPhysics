use super::stamp::{Crossing, EV_TRIES_MAX, Out, cross_time, emit, quantize_step};
use super::{Circuit, Coef, Elem, GAMMA, Kind, R_MIN};
use crate::circuit::control::CtrlKind;
use crate::model::{CircuitMethod, MIN_CIRCUIT_STEP};

impl Circuit {
    /// Takes one accepted step of at most `h_want` that ends no later than `t_end`; returns its length.
    /// Steps rejected by the error control, shortened to land on a switching instant, or halved on Newton
    /// non-convergence are repeated cleanly from the step-start snapshot.
    pub(super) fn step_once(&mut self, h_want: f64, t_end: f64) -> Result<f64, String> {
        let t0 = self.t;
        let rej = self.opts.adaptive || self.has_nat || (self.opts.step_halving && self.nonlinear);
        if rej {
            self.take_snapshot(t0);
        }
        let mut h_force: Option<f64> = None;
        let mut tries = 0;
        self.ev_tries = 0;
        self.unfrozen = false;
        let max_tries = if self.opts.step_halving { 32 } else { 24 };
        loop {
            match self.try_step(h_want, t_end, h_force, tries >= max_tries, tries > 0, rej)? {
                Out::Done(h) => return Ok(h),
                Out::Retry(h) => {
                    self.restore_snapshot();
                    self.stats.rejected += 1;
                    h_force = Some(h);
                    tries += 1;
                }
            }
        }
    }

    pub(super) fn try_step(
        &mut self,
        h_want: f64,
        t_end: f64,
        h_force: Option<f64>,
        force: bool,
        rejected: bool,
        can_retry: bool,
    ) -> Result<Out, String> {
        let t0 = self.t;
        let locate = self.opts.locate_events;
        let adaptive = self.opts.adaptive;
        let method = self.opts.method;
        self.run_controllers(t0);
        self.refresh_duties(t0);
        for l in self.legs.iter_mut() {
            l.take_phase(t0);
        }
        // step length: the wanted step, locally refined inside active one-shot pulse ramps and
        // merged with the breakpoints and the end of the interval
        let rem = t_end - t0;
        let mut h = match h_force {
            Some(h) => h.min(rem),
            None => {
                let mut hw = h_want;
                if self.opts.step <= 0.0 && !self.oneshot_pulse_elems.is_empty() {
                    for &idx in &self.oneshot_pulse_elems {
                        if let Kind::V(s) | Kind::I(s) = &self.elems[idx].kind
                            && let Some(h_loc) = s.wave.local_step_hint(t0)
                        {
                            hw = hw.min(h_loc.max(MIN_CIRCUIT_STEP));
                        }
                    }
                }
                let tb = self.next_break(t0, t0 + (1.6 * hw).min(rem));
                let r = tb - t0;
                if r <= 1.0001 * hw {
                    r
                } else if r < 1.6 * hw {
                    0.5 * r
                } else {
                    hw
                }
            }
        };
        if (t_end - (t0 + h)).abs() < 1e-12 * h.max(MIN_CIRCUIT_STEP) {
            h = rem;
        }
        if h <= 0.0 || !h.is_finite() {
            return Err("the circuit time step collapsed".into());
        }
        let t1 = if h == rem { t_end } else { t0 + h };
        self.t_step_end = t1;
        self.quiet_restart = false;
        self.pre_step(t0, h);
        let restart_step = self.restart;
        let quiet = std::mem::take(&mut self.quiet_restart);
        self.restart = false;
        let can_halve = can_retry && self.opts.step_halving && !force && h > 2.0 * MIN_CIRCUIT_STEP;
        let mut be_step = std::mem::take(&mut self.be_retry);
        let mut impulsive = false;
        let mut refresh_unconv = false;
        if restart_step {
            let unconv_before = self.stats.unconverged;
            match self.refresh_derivs(t0, h) {
                Ok(imp) => {
                    impulsive = imp;
                    if imp {
                        be_step = true;
                    }
                    if self.stats.unconverged > unconv_before {
                        refresh_unconv = true;
                        be_step = true;
                    }
                }
                Err(_) if can_halve => {
                    self.be_retry = true;
                    return Ok(Out::Retry((0.5 * h).max(MIN_CIRCUIT_STEP)));
                }
                Err(e) => return Err(e),
            }
        }
        let h_ev_min = (1e-3 * self.h_sub).max(1e-18);
        let mut frozen = locate && !force && self.has_nat && !self.unfrozen;
        let mut m_a: Vec<f64> = vec![];
        let mut m_b: Vec<f64> = vec![];
        if frozen {
            self.margins(&self.x, &mut m_a);
            // a state that is already wrong at the start of the step is a crossing at t0 that cannot be located
            // by shortening the step: iterate the states to consistency (stage solutions with the wrong state
            // would otherwise be committed, and `cross_time` ignores margins that start violated).
            // Likewise, if `refresh_derivs` did not converge, do not trust `m_a >= 0` on the unconverged iterate.
            if let Some(k) = m_a.iter().position(|m| *m < 0.0) {
                frozen = false;
                self.fall_back(k);
            } else if refresh_unconv {
                frozen = false;
                self.fall_back(usize::MAX);
            }
        }
        let s0 = if adaptive { self.sl_cur.clone() } else { vec![] };
        let (fp, hp, pv) =
            if adaptive { (self.sl_prev.clone(), self.h_last, self.prev_valid) } else { (vec![], 0.0, false) };
        let comp = !be_step
            && match method {
                CircuitMethod::TrBdf2 => true,
                CircuitMethod::Trapezoidal | CircuitMethod::Bdf2 => restart_step || self.h_last <= 0.0,
                CircuitMethod::BackwardEuler => false,
            };
        let mut sg: Option<Vec<(f64, f64)>> = None;
        let mut t_a = t0;
        if comp {
            let h1 = GAMMA * h;
            let h2 = h - h1;
            let cf1 = Coef::tr(h1);
            let mut cf2 = Coef::bdf2(h2, h1);
            // For GAMMA = 2 - sqrt(2), TR Stage 1 and BDF2 Stage 2 have mathematically identical
            // Jacobian coefficient `a0 = 2 / (GAMMA * h)`; aligning `cf2.a0` removes 1-ULP rounding
            // drift so both stages share one cached LU factorization while keeping `a0 + a1 + a2 == 0`.
            cf2.a0 = cf1.a0;
            cf2.a1 = -(cf2.a0 + cf2.a2);
            // the averaged legs of an open-loop duty see the duty at the end of the stage
            self.set_avg_duties(t0 + h1);
            let (fl, conv) = match self.run_stage(cf1, h1, t0, t0 + h1, frozen) {
                Ok(r) => r,
                Err(_) if can_halve => {
                    self.be_retry = true;
                    return Ok(Out::Retry((0.5 * h).max(MIN_CIRCUIT_STEP)));
                }
                Err(e) => return Err(e),
            };
            if !conv {
                if can_halve {
                    self.be_retry = true;
                    return Ok(Out::Retry((0.5 * h).max(MIN_CIRCUIT_STEP)));
                }
                self.stats.unconverged += 1;
            }
            if can_retry && fl && !restart_step && !force {
                // a switch state changed inside the step (unlocated event): redo the step as a restart step
                self.be_retry = true;
                return Ok(Out::Retry(h));
            }
            if adaptive {
                sg = Some(self.sl_cur.clone());
            }
            if frozen {
                self.margins(&self.x, &mut m_b);
                if let Some(tc) = cross_time(&m_a, t0, &m_b, t0 + h1) {
                    match self.shorten(tc, t0, h, h_ev_min, false) {
                        Crossing::Shorten(hc) => return Ok(Out::Retry(hc)),
                        // cannot be located any finer: do not carry the wrong state into the second stage
                        Crossing::Resolve => {
                            let k = (0..m_b.len()).find(|k| m_b[*k] < 0.0).unwrap_or(0);
                            self.fall_back(k);
                            return Ok(Out::Retry(h));
                        }
                        Crossing::Keep => {}
                    }
                }
                std::mem::swap(&mut m_a, &mut m_b);
                t_a = t0 + h1;
            }
            self.set_avg_duties(t1);
            let (fl, conv) = match self.run_stage(cf2, h2, t0 + h1, t1, frozen) {
                Ok(r) => r,
                Err(_) if can_halve => {
                    self.be_retry = true;
                    return Ok(Out::Retry((0.5 * h).max(MIN_CIRCUIT_STEP)));
                }
                Err(e) => return Err(e),
            };
            if !conv {
                if can_halve {
                    self.be_retry = true;
                    return Ok(Out::Retry((0.5 * h).max(MIN_CIRCUIT_STEP)));
                }
                self.stats.unconverged += 1;
            }
            if can_retry && fl && !restart_step && !force {
                self.be_retry = true;
                return Ok(Out::Retry(h));
            }
        } else {
            let cf = match method {
                _ if be_step => Coef::be(h),
                CircuitMethod::BackwardEuler => Coef::be(h),
                CircuitMethod::Trapezoidal => Coef::tr(h),
                _ => Coef::bdf2(h, self.h_last),
            };
            let (fl, conv) = match self.run_stage(cf, h, t0, t1, frozen) {
                Ok(r) => r,
                Err(_) if can_halve => {
                    self.be_retry = true;
                    return Ok(Out::Retry((0.5 * h).max(MIN_CIRCUIT_STEP)));
                }
                Err(e) => return Err(e),
            };
            if !conv {
                if can_halve {
                    self.be_retry = true;
                    return Ok(Out::Retry((0.5 * h).max(MIN_CIRCUIT_STEP)));
                }
                self.stats.unconverged += 1;
            }
            if can_retry && fl && !restart_step && !force && !be_step && method != CircuitMethod::BackwardEuler {
                self.be_retry = true;
                return Ok(Out::Retry(h));
            }
        }
        self.t = t1;
        // switching margins at the end of the step: crossings shorten the step, small ones are switched
        let mut flips: Vec<usize> = vec![];
        if frozen {
            self.margins(&self.x, &mut m_b);
            if m_b.iter().any(|m| *m < 0.0) {
                if let Some(tc) = cross_time(&m_a, t_a, &m_b, t1) {
                    match self.shorten(tc, t0, h, h_ev_min, true) {
                        Crossing::Shorten(hc) => return Ok(Out::Retry(hc)),
                        // the end of the step is far behind the crossing: repeat with the states iterated to
                        // consistency instead of accepting the solution of the wrong state
                        Crossing::Resolve => {
                            let k = (0..m_b.len()).find(|k| m_b[*k] < 0.0).unwrap_or(0);
                            self.fall_back(k);
                            return Ok(Out::Retry(h));
                        }
                        Crossing::Keep => {}
                    }
                }
                flips = (0..m_b.len()).filter(|k| m_b[*k] < 0.0).collect();
            }
        }
        // error control
        let mut err = 0.0;
        if adaptive && !force && !impulsive {
            err = self.lte_norm(&s0, sg.as_deref(), &fp, hp, pv, h);
            if err > 1.0 && h > self.h_lo * (1.0 + 1e-9) {
                let pw = if comp || method != CircuitMethod::BackwardEuler { 3.0 } else { 2.0 };
                let fac = (0.9 * err.powf(-1.0 / pw)).clamp(0.2, 0.9);
                let h_base = if self.h_sub > 0.0 { self.h_sub } else { h_want.max(MIN_CIRCUIT_STEP) };
                let raw_hn = (h * fac).max(self.h_lo);
                self.h_try = quantize_step(raw_hn, h_base).clamp(self.h_lo, (0.9 * h).max(self.h_lo));
                return Ok(Out::Retry(self.h_try));
            }
        }
        if restart_step && !quiet {
            self.stats.events += 1;
        }
        if !flips.is_empty() {
            for k in flips {
                self.flip(k);
            }
            self.restart = true;
        }
        if adaptive {
            let pw = if comp || method != CircuitMethod::BackwardEuler { 3.0 } else { 2.0 };
            let cap = if !comp && method == CircuitMethod::Bdf2 { 2.0 } else { 4.0 };
            let mut fac = (0.9 * err.max(1e-10).powf(-1.0 / pw)).clamp(0.2, cap);
            if rejected {
                fac = fac.min(1.0);
            }
            // Hold the step size constant across smooth steps (0.8 <= fac <= 1.5) and quantize
            // changes onto a half-octave grid so `a0` reuses cached LU factorizations.
            let h_base = if self.h_sub > 0.0 { self.h_sub } else { h_want.max(MIN_CIRCUIT_STEP) };
            let mut hn = if fac > 1.5 || fac < 0.8 {
                let target = h * fac;
                if target >= self.h_hi { self.h_hi } else { quantize_step(target, h_base) }
            } else if rejected {
                h
            } else {
                h_want
            };
            if !rejected && h < h_want * 0.999 && fac >= 1.0 {
                hn = hn.max(h_want);
            }
            self.h_try = hn.clamp(self.h_lo, self.h_hi);
        }
        self.stats.steps += 1;
        Ok(Out::Done(h))
    }

    /// The rest of this step is taken with the switch states iterated to consistency (`unfrozen`), because the state
    /// behind margin `k` is wrong at the start or its crossing cannot be located. Counted once per step (the next
    /// step is again a frozen TR-BDF2 step) and per device for the run-log note.
    pub(super) fn fall_back(&mut self, k: usize) {
        if !self.unfrozen {
            self.unfrozen = true;
            self.stats.fallbacks += 1;
            if let Some((i, _)) = self.marg_idx.get(k) {
                self.fallbacks[*i] += 1;
            }
        }
    }

    /// A crossing of a switching margin at `tc` inside a step of length `h` from `t0`: the step length to
    /// repeat the step with (landing just behind the crossing), keep the step (the crossing is at its end, or
    /// the step is already at the finest resolution) and set the switch there, or, when the shortenings
    /// (`EV_TRIES_MAX`) did not locate the crossing, repeat the step with the states iterated to consistency.
    pub(super) fn shorten(&mut self, tc: f64, t0: f64, h: f64, h_ev_min: f64, at_end: bool) -> Crossing {
        let hc = ((tc - t0).max(0.0) * 1.002).max(h_ev_min);
        let near_end = at_end && (t0 + h - tc) <= 0.005 * h;
        if near_end || hc >= h * (1.0 - 1e-6) {
            Crossing::Keep
        } else if self.ev_tries >= EV_TRIES_MAX {
            Crossing::Resolve
        } else {
            self.ev_tries += 1;
            Crossing::Shorten(hc)
        }
    }

    /// One time step of length `h` (fixed step interface).
    pub fn step(&mut self, h: f64) -> Result<(), String> {
        let t_end = self.t + h;
        self.step_once(h, t_end)?;
        self.collect();
        Ok(())
    }

    /// Updates element histories from the accepted solution of the stage from `self.t` of length `h`
    /// (companion coefficients `cf`) and advances the time to the end of the stage.
    pub(super) fn commit(&mut self, h: f64, cf: Coef) {
        let nn = self.n_nodes;
        let x: &[f64] = &self.x;
        let t1 = self.t + h;
        let t_amb = self.opts.t_amb;
        // Peak values only from solutions in which the states of the device and of the switches on its series junction
        // are consistent. A solution with a wrong state (a diode left off while forward biased) puts a wrong voltage
        // across the partner too (up to the link voltage on top of the physical one), while the other devices of the
        // circuit are not affected: a device that never settles does not disable the check of the rest.
        let mut bad = std::mem::take(&mut self.sw_bad);
        bad.clear();
        bad.resize(self.elems.len(), false);
        for (i, e) in self.elems.iter().enumerate() {
            if let Kind::Sw(s) = &e.kind {
                let (m, n) = Self::sw_margins(x, s);
                bad[i] = m[..n].iter().any(|v| !(*v >= 0.0));
            }
        }
        let partners = &self.partners;
        let stage_frozen = self.stage_frozen;
        let meter_restart = self.meter_restart;
        for (ei, e) in self.elems.iter_mut().enumerate() {
            let br = e.br;
            match &mut e.kind {
                Kind::C { a, b, c, esr, v0, vm, i0, i, heat, .. } => {
                    let v = Self::volt(x, *a) - Self::volt(x, *b);
                    let i_prev = *i0;
                    let gc = cf.a0 * *c;
                    let i_hist = *c * (cf.a1 * *v0 + cf.a2 * *vm) + cf.b1 * *i0;
                    *i = (gc * v + i_hist) / (1.0 + gc * *esr);
                    let vc = v - *esr * *i;
                    *vm = *v0;
                    *v0 = vc;
                    *i0 = *i;
                    if let Some(hh) = heat {
                        let p_esr = if meter_restart {
                            *esr * *i * *i
                        } else {
                            0.5 * *esr * (i_prev * i_prev + *i * *i)
                        };
                        hh.step(p_esr, h, t_amb);
                    }
                }
                Kind::R { a, b, r, r0, heat: Some(hh) } => {
                    let v = Self::volt(x, *a) - Self::volt(x, *b);
                    let f = hh.step(v * v / r.max(R_MIN), h, t_amb);
                    *r = *r0 * f;
                }
                Kind::Ind(l) => {
                    let mut p_cu = 0.0;
                    for w in 0..l.nw {
                        let cur = x[nn - 1 + br + w];
                        let v = Self::volt(x, l.p[w]) - Self::volt(x, l.n[w]);
                        l.vl0[w] = v - l.r[w].max(R_MIN) * cur;
                        l.im[w] = l.i0[w];
                        l.i0[w] = cur;
                        p_cu += l.r[w] * cur * cur;
                    }
                    let p_core = if l.r_core > 0.0 {
                        let v1 = Self::volt(x, l.p[0]) - Self::volt(x, l.n[0]);
                        v1 * v1 / l.r_core
                    } else {
                        0.0
                    };
                    if let Some(hh) = &mut l.heat {
                        let f = hh.step(p_cu + p_core, h, t_amb);
                        for w in 0..l.nw {
                            l.r[w] = l.r0[w] * f;
                        }
                    }
                }
                Kind::V(s) => {
                    // Energy delivered into the circuit: E = ∫ (-i_branch) · (v_p - v_n) dt [J].
                    // On the first stage after a restart/switching discontinuity (`meter_restart`), use the
                    // post-event right-endpoint power so pre-event topology power is never averaged into the new state.
                    let p_new = -x[nn - 1 + br] * (Self::volt(x, s.p) - Self::volt(x, s.n));
                    if meter_restart {
                        s.e_del += p_new * h;
                    } else {
                        s.e_del += 0.5 * (s.p_prev + p_new) * h;
                    }
                    s.p_prev = p_new;
                }
                Kind::I(s) => {
                    // Energy delivered into the circuit: E = ∫ i_src · (v_p - v_n) dt [J],
                    // using `s.last` (the exact current stamped for this stage).
                    let p_new = s.last * (Self::volt(x, s.p) - Self::volt(x, s.n));
                    if meter_restart {
                        s.e_del += p_new * h;
                    } else {
                        s.e_del += 0.5 * (s.p_prev + p_new) * h;
                    }
                    s.p_prev = p_new;
                }
                Kind::Diode { a, k: kk, is, nvt, vd, id } => {
                    *vd = Self::volt(x, *a) - Self::volt(x, *kk);
                    *id = *is * ((*vd / *nvt).min(80.0).exp() - 1.0);
                }
                Kind::Sw(s) => {
                    let v = Self::volt(x, s.d) - Self::volt(x, s.s);
                    let (i_tr, i_d) = s.currents(v);
                    // switching energies at the events of this step
                    let mut e_ev = 0.0;
                    let loss = s.spec.loss;
                    if s.has_tr() && s.gate_on && !s.prev_gate_on {
                        let en = loss.turn_on(i_tr, s.v_ds_prev, s.tj);
                        s.e_on += en;
                        e_ev += en;
                    }
                    if s.has_tr() && !s.gate_on && s.prev_gate_on {
                        let en = loss.turn_off(s.i_tr_prev, v, s.tj);
                        s.e_off += en;
                        e_ev += en;
                    }
                    if s.prev_d_on && !s.d_on && s.i_d_prev > 0.0 {
                        let en = loss.recovery(s.i_d_prev, v, s.tj);
                        s.e_rr += en;
                        e_ev += en;
                    }
                    let p_new = (v * i_tr).max(0.0) + (-v * i_d).max(0.0);
                    // conduction loss integrated with the trapezoidal rule (the value at the start of the stage is p_cond);
                    // the same energy is handed to a thermal network wired to the heat interface
                    let e_c = 0.5 * (s.p_cond + p_new) * h;
                    s.e_cond += e_c;
                    s.p_cond = p_new;
                    s.v_ds_prev = v;
                    s.i_tr_prev = i_tr;
                    s.i_d_prev = i_d;
                    // a violated margin after a stage with iterated states is a state that did not settle (an event at the end
                    // of a frozen stage is the normal way a crossing is passed)
                    if bad[ei] && !stage_frozen {
                        s.n_unsettled += 1;
                    }
                    if !bad[ei] && !partners[ei].iter().any(|p| bad[*p]) {
                        s.v_peak = s.v_peak.max(v);
                        s.i_peak = s.i_peak.max(i_tr.abs()).max(i_d.abs());
                    }
                    s.v_ds = v;
                    s.i_tr = i_tr;
                    s.i_d = i_d;
                    s.prev_gate_on = s.gate_on;
                    s.prev_d_on = s.d_on;
                    // thermal network: Foster stages driven by the dissipated power
                    let th = s.spec.thermal;
                    let p_loss = s.p_cond + e_ev / h;
                    if s.ext_case {
                        // case on a thermal network: junction = case + Foster junction → case stages
                        s.e_step += e_c + e_ev;
                        let rs = [th.r_jc * th.frac1, th.r_jc * (1.0 - th.frac1)];
                        let taus = [th.tau1.max(1e-9), th.tau2.max(1e-9)];
                        let mut sum = 0.0;
                        for j in 0..2 {
                            let a = (-h / taus[j]).exp();
                            s.foster[j] = s.foster[j] * a + rs[j] * p_loss * (1.0 - a);
                            sum += s.foster[j];
                        }
                        s.tj = (s.t_case + sum).min(500.0);
                    } else if th.r_jc > 0.0 || th.r_ca > 0.0 {
                        let p = p_loss;
                        // third stage: heat sink (large thermal mass, 1 s)
                        let rs = [th.r_jc * th.frac1, th.r_jc * (1.0 - th.frac1), th.r_ca];
                        let taus = [th.tau1.max(1e-9), th.tau2.max(1e-9), 1.0];
                        let mut sum = 0.0;
                        for j in 0..3 {
                            let a = (-h / taus[j]).exp();
                            s.foster[j] = s.foster[j] * a + rs[j] * p * (1.0 - a);
                            sum += s.foster[j];
                        }
                        s.tj = (t_amb + sum).min(500.0);
                    } else {
                        s.tj = t_amb;
                    }
                    s.tj_max = s.tj_max.max(s.tj);
                    s.refresh_params();
                }
                Kind::Pmsm(m) => {
                    let v = [Self::volt(x, m.nodes[0]), Self::volt(x, m.nodes[1]), Self::volt(x, m.nodes[2])];
                    let p_loss = if let Some(lr) = e.pmsm_lut.as_deref_mut() {
                        lr.commit(m, t1, h, v, cf)
                    } else {
                        m.commit(t1, h, v);
                        m.p_cu
                    };
                    if meter_restart {
                        m.e_el += m.p_el * h;
                    } else {
                        m.e_el += 0.5 * (m.p_el_prev + m.p_el) * h;
                    }
                    m.p_el_prev = m.p_el;
                    if let Some(hh) = &mut m.heat {
                        m.rs = m.rs0 * hh.step(p_loss, h, t_amb);
                    }
                }
                Kind::Im(m) => {
                    let v = [Self::volt(x, m.nodes[0]), Self::volt(x, m.nodes[1]), Self::volt(x, m.nodes[2])];
                    m.commit(t1, h, v);
                    if meter_restart {
                        m.e_el += m.p_el * h;
                    } else {
                        m.e_el += 0.5 * (m.p_el_prev + m.p_el) * h;
                    }
                    m.p_el_prev = m.p_el;
                    if let Some(hh) = &mut m.heat {
                        let f = hh.step(m.p_cu, h, t_amb);
                        m.rs = m.rs0 * f;
                        m.rr = m.rr0 * f;
                    }
                }
                Kind::Dcm(m) => {
                    let cur = x[nn - 1 + br];
                    let v = Self::volt(x, m.p) - Self::volt(x, m.n);
                    let vl = v - m.ra * cur - m.k * m.mech.predict(self.t, h);
                    m.commit(t1, h, v, cur, vl);
                    if meter_restart {
                        m.e_el += m.p_el * h;
                    } else {
                        m.e_el += 0.5 * (m.p_el_prev + m.p_el) * h;
                    }
                    m.p_el_prev = m.p_el;
                    if let Some(hh) = &mut m.heat {
                        m.ra = m.ra0 * hh.step(m.p_cu, h, t_amb);
                    }
                }
                Kind::Batt(b) => {
                    let v = Self::volt(x, b.p) - Self::volt(x, b.n);
                    let q = b.commit(h, x[nn - 1 + br], v);
                    if let Some(hh) = &mut b.heat {
                        let f = hh.step(q / h.max(1e-300), h, t_amb);
                        b.set_r_factor(f);
                    }
                }
                Kind::P2dCell(c) => {
                    let v = Self::volt(x, c.p) - Self::volt(x, c.n);
                    c.commit(h, x[nn - 1 + br], v);
                }
                Kind::FuelCell(fc) => {
                    let v = Self::volt(x, fc.p) - Self::volt(x, fc.n);
                    fc.commit(h, x[nn - 1 + br], v);
                }
                Kind::Tec(m) => {
                    let v = Self::volt(x, m.p) - Self::volt(x, m.n);
                    m.commit(h, x[nn - 1 + br], v);
                }
                Kind::Pv(c) => {
                    let v = Self::volt(x, c.p) - Self::volt(x, c.n);
                    c.commit(h, v, t_amb);
                }
                Kind::Voltmeter(m) => {
                    let v = Self::volt(x, m.p) - Self::volt(x, m.n);
                    if meter_restart {
                        // right-endpoint rule on the first stage after a restart avoids mixing
                        // pre-event values or artificial refresh_derivs impulses into running RMS / mean
                        m.acc += v * h;
                        m.acc2 += v * v * h;
                    } else {
                        // trapezoidal accumulation (m.val: value at the start of the stage)
                        m.acc += 0.5 * (m.val + v) * h;
                        m.acc2 += 0.5 * (m.val * m.val + v * v) * h;
                    }
                    m.val = v;
                }
                Kind::Ammeter(m) => {
                    let cur = x[nn - 1 + br];
                    let pw = Self::volt(x, m.p) * cur;
                    if meter_restart {
                        m.acc += cur * h;
                        m.acc2 += cur * cur * h;
                        m.e += pw * h;
                    } else {
                        m.acc += 0.5 * (m.val + cur) * h;
                        m.acc2 += 0.5 * (m.val * m.val + cur * cur) * h;
                        m.e += 0.5 * (m.pw + pw) * h;
                    }
                    m.val = cur;
                    m.pw = pw;
                }
                Kind::Mosfet(m) => {
                    let v = [
                        Self::volt(x, m.nodes[0]),
                        Self::volt(x, m.nodes[1]),
                        Self::volt(x, m.nodes[2]),
                        Self::volt(x, m.nodes[3]),
                    ];
                    m.commit(v, h, cf, t_amb);
                }
                Kind::Bjt(bj) => {
                    let v_int = [
                        Self::volt(x, bj.int_nodes[0]),
                        Self::volt(x, bj.int_nodes[1]),
                        Self::volt(x, bj.int_nodes[2]),
                    ];
                    let v_ext = [Self::volt(x, bj.nodes[0]), Self::volt(x, bj.nodes[1]), Self::volt(x, bj.nodes[2])];
                    bj.commit(v_int, v_ext, h, cf, t_amb);
                }
                Kind::Shockley(s) => {
                    s.commit(Self::volt(x, s.a) - Self::volt(x, s.k), h, cf, t_amb);
                }
                Kind::OpAmp(o) => {
                    let v_nodes = [
                        Self::volt(x, o.inp),
                        Self::volt(x, o.inm),
                        Self::volt(x, o.out),
                        Self::volt(x, o.vdd),
                        Self::volt(x, o.vss),
                    ];
                    o.commit(v_nodes, x[nn - 1 + br], h, cf, t_amb);
                }
                Kind::Comparator(c) => {
                    c.commit(
                        Self::volt(x, c.inp),
                        Self::volt(x, c.inm),
                        Self::volt(x, c.out),
                        Self::volt(x, c.vdd),
                        Self::volt(x, c.vss),
                        cf,
                    );
                }
                Kind::Schmitt(s) => {
                    s.commit(
                        Self::volt(x, s.in_pin),
                        Self::volt(x, s.out),
                        Self::volt(x, s.vdd),
                        Self::volt(x, s.vss),
                        cf,
                    );
                }
                Kind::Gate(g) => {
                    let v_in = [
                        Self::volt(x, g.inputs[0]),
                        Self::volt(x, g.inputs[1]),
                        Self::volt(x, g.inputs[2]),
                        Self::volt(x, g.inputs[3]),
                    ];
                    g.commit(
                        v_in,
                        Self::volt(x, g.en),
                        Self::volt(x, g.out),
                        Self::volt(x, g.vdd),
                        Self::volt(x, g.vss),
                        h,
                        cf,
                        t_amb,
                    );
                }
                Kind::Dff(d) => {
                    d.commit(
                        t1,
                        [Self::volt(x, d.d), Self::volt(x, d.clk), Self::volt(x, d.rst), Self::volt(x, d.set)],
                        [Self::volt(x, d.q), Self::volt(x, d.qn)],
                        Self::volt(x, d.vdd),
                        Self::volt(x, d.vss),
                        h,
                        cf,
                        t_amb,
                    );
                }
                Kind::DLatch(l) => {
                    l.commit(
                        [Self::volt(x, l.d), Self::volt(x, l.en), Self::volt(x, l.rst)],
                        [Self::volt(x, l.q), Self::volt(x, l.qn)],
                        Self::volt(x, l.vdd),
                        Self::volt(x, l.vss),
                        h,
                        cf,
                        t_amb,
                    );
                }
                Kind::Adc(a) => {
                    a.commit(t1, Self::volt(x, a.in_pin), Self::volt(x, a.vref_n), Self::volt(x, a.clk), cf);
                }
                Kind::Dac(d) => {
                    d.commit(Self::volt(x, d.out), Self::volt(x, d.vref_n));
                }
                Kind::SatInd(s) => {
                    let cur = x[nn - 1 + br];
                    let v_pn = Self::volt(x, s.p) - Self::volt(x, s.n);
                    s.commit(cur, v_pn, h, cf, t_amb);
                }
                Kind::Solenoid(s) => {
                    let cur = x[nn - 1 + br];
                    s.commit(t1, cur, h, cf, t_amb);
                }
                Kind::MagPort { p, n, i, v, .. } => {
                    *i = x[nn - 1 + br];
                    *v = Self::volt(x, *p) - Self::volt(x, *n);
                }
                Kind::PiezoPort(mp) => {
                    let v_now = Self::volt(x, mp.p) - Self::volt(x, mp.n);
                    // Terminal voltage across the parallel clamped capacitor C₀ is continuous across ZOH `i_em`
                    // updates, so always use the trapezoidal rule for an unbiased step average `V_avg = v_int / dt`.
                    mp.v_int += 0.5 * (mp.v_prev + v_now) * h;
                    mp.v_prev = v_now;
                }
                _ => {}
            }
        }
        // Update converter switching-loss DC-bus sinks and thermal hubs after all switches commit.
        for ei in 0..self.elems.len() {
            let update = if let Kind::LossSum { idx, dcp, dcn, g_sw, p_sw_prev, e_sw_prev, .. } = &self.elems[ei].kind {
                let v_dc = Self::volt(&self.x, *dcp) - Self::volt(&self.x, *dcn);
                let p_new = *g_sw * v_dc * v_dc;
                let e_drawn = if meter_restart { p_new * h } else { 0.5 * (*p_sw_prev + p_new) * h };
                let e_sw_now: f64 = idx
                    .iter()
                    .filter_map(|&k| {
                        if let Kind::Sw(s) = &self.elems[k].kind { Some(s.e_on + s.e_off + s.e_rr) } else { None }
                    })
                    .sum();
                let delta_e = (e_sw_now - *e_sw_prev).max(0.0);
                Some((p_new, e_drawn, e_sw_now, delta_e))
            } else {
                None
            };
            if let Some((p_new, e_drawn, e_sw_now, delta_e)) = update
                && let Kind::LossSum { e_sw_prev, e_sw_pool, p_sw_prev, .. } = &mut self.elems[ei].kind
            {
                *p_sw_prev = p_new;
                *e_sw_pool = (*e_sw_pool - e_drawn).max(0.0) + delta_e;
                *e_sw_prev = e_sw_now;
            }
            if matches!(self.elems[ei].kind, Kind::ConvHeat(_)) {
                let sw_list = if let Kind::ConvHeat(ch) = &self.elems[ei].kind { ch.sw_idx.clone() } else { vec![] };
                let avg_list = if let Kind::ConvHeat(ch) = &self.elems[ei].kind { ch.avg_idx.clone() } else { vec![] };
                if !sw_list.is_empty() {
                    let mut de = 0.0;
                    for si in sw_list {
                        if let Kind::Sw(s) = &mut self.elems[si].kind {
                            de += std::mem::take(&mut s.e_step);
                        }
                    }
                    if let Kind::ConvHeat(ch) = &mut self.elems[ei].kind {
                        ch.heat.step(de / h.max(1e-300), h, t_amb);
                    }
                } else if !avg_list.is_empty() {
                    let mut p_cond_now = 0.0;
                    for ai in avg_list {
                        let br_a = self.elems[ai].br;
                        if let Kind::AvgLeg { r_on, .. } = &self.elems[ai].kind {
                            let i_out = -self.x[nn - 1 + br_a];
                            p_cond_now += *r_on * i_out * i_out;
                        }
                    }
                    if let Kind::ConvHeat(ch) = &mut self.elems[ei].kind {
                        let v_dc = Self::volt(&self.x, ch.dcp) - Self::volt(&self.x, ch.dcn);
                        let p_sw_now = ch.g_loss * v_dc * v_dc;
                        let e_c = if meter_restart { p_cond_now * h } else { 0.5 * (ch.p_cond_prev + p_cond_now) * h };
                        let e_s = if meter_restart { p_sw_now * h } else { 0.5 * (ch.p_sw_prev + p_sw_now) * h };
                        ch.p_cond = p_cond_now;
                        ch.p_sw = p_sw_now;
                        ch.p_cond_prev = p_cond_now;
                        ch.p_sw_prev = p_sw_now;
                        ch.e_cond += e_c;
                        ch.e_sw_acc += e_s;
                        ch.heat.step((e_c + e_s) / h.max(1e-300), h, t_amb);
                    }
                }
            }
        }
        self.sw_bad = bad;
        self.meter_restart = false;
        self.t = t1;
    }

    /// Refreshes the output vector from the element states.
    pub fn collect(&mut self) {
        self.sync_conv_temps();
        let mut o = std::mem::take(&mut self.out);
        o.clear();
        let t = self.t;
        for e in &self.elems {
            if !e.emit {
                continue;
            }
            if let Kind::LossSum { idx, .. } = &e.kind {
                let tt = t.max(1e-12);
                let (mut cond, mut sw, mut tmax) = (0.0, 0.0, self.opts.t_amb);
                for i in idx {
                    if let Kind::Sw(s) = &self.elems[*i].kind {
                        cond += s.e_cond;
                        sw += s.e_on + s.e_off + s.e_rr;
                        tmax = f64::max(tmax, s.tj_max);
                    }
                }
                o.extend([cond / tt, sw / tt, (cond + sw) / tt, tmax]);
                continue;
            }
            emit(e, &self.x, self.n_nodes, t, &mut |_, _, v| o.push(v));
        }
        for c in self.ctrls.iter_mut() {
            let l = *c.kind.limits();
            match &c.kind {
                CtrlKind::Foc(f) => o.extend([
                    f.w_ref,
                    f.t_ref,
                    f.idq_ref[0],
                    f.idq_ref[1],
                    f.idq[0],
                    f.idq[1],
                    f.vdq[0],
                    f.vdq[1],
                    l.m_idx,
                    l.hold_v,
                    l.hold_i,
                    f.t_real,
                    f.id_fw,
                    l.hold_vf,
                ]),
                CtrlKind::Vhz(f) => o.extend([f.f, f.vpk, l.m_idx, l.hold_v, l.hold_vf]),
                CtrlKind::Dc(f) => o.extend([f.w_ref, f.i_ref, f.u, l.m_idx, l.hold_v, l.hold_i, l.hold_vf]),
                CtrlKind::Afe(f) => o.extend([
                    f.vdc_r,
                    f.idq_ref[0],
                    f.idq_ref[1],
                    f.idq[0],
                    f.idq[1],
                    f.vdq[0],
                    f.vdq[1],
                    f.edq[0],
                    f.f_pll,
                    f.p,
                    f.q,
                    l.m_idx,
                    l.hold_v,
                    l.hold_i,
                    l.hold_vf,
                ]),
                CtrlKind::Dab(f) => o.extend([f.v_r, f.v2, f.v1, f.i_cmd, f.d * 180.0, l.hold_v, l.hold_i, l.hold_vf]),
            }
            // max-hold channels: a new interval starts at every refresh, unless the result recorder resets them
            // itself at its output instants (see `reset_holds`)
            if !self.hold_by_reader {
                c.kind.limits_mut().reset_hold();
            }
        }
        for &(node, _) in &self.recorded_nets {
            o.push(Self::volt(&self.x, node));
        }
        self.out = o;
        self.collect_dirty = false;
    }

    /// Marks [`Circuit::out`] stale so the next [`Circuit::ensure_collected`] recomputes it.
    #[inline]
    pub fn mark_outputs_dirty(&mut self) {
        self.collect_dirty = true;
    }

    /// Refreshes [`Circuit::out`] when a previous step deferred [`Circuit::collect`].
    #[inline]
    pub fn ensure_collected(&mut self) {
        if self.collect_dirty {
            self.collect();
        }
    }

    /// Returns `true` if [`Circuit::out`] is stale and needs [`Circuit::ensure_collected`].
    #[inline]
    pub fn is_collect_dirty(&self) -> bool {
        self.collect_dirty
    }

    /// Starts a new interval of the max-hold channels of the controllers ('voltage limited', 'current limited').
    /// Called by a result recorder right after it has read [`Circuit::out`] at an output instant: from then on the
    /// max-hold covers the whole output interval instead of one call of [`Circuit::advance`].
    pub fn reset_holds(&mut self) {
        self.hold_by_reader = true;
        for c in self.ctrls.iter_mut() {
            c.kind.limits_mut().reset_hold();
        }
    }

    /// Run-log notes on power devices whose blocking voltage or current exceeded the rating (`v_max`, `i_nom`) of the
    /// device: one line per device with the peak values reached in the run.
    pub fn rating_notes(&self) -> Vec<String> {
        let mut v = vec![];
        for e in &self.elems {
            if let Kind::Sw(s) = &e.kind {
                let (over_v, over_i) = (s.v_peak > s.spec.v_max, s.i_peak > s.spec.i_nom);
                if !over_v && !over_i {
                    continue;
                }
                let name = if e.tag.is_empty() { e.comp.clone() } else { format!("{} {}", e.comp, e.tag) };
                let mut what = vec![];
                if over_v {
                    what.push(format!("blocking voltage {:.4} V exceeds the rating {:.4} V", s.v_peak, s.spec.v_max));
                }
                if over_i {
                    what.push(format!("current {:.4} A exceeds the rated current {:.4} A", s.i_peak, s.spec.i_nom));
                }
                v.push(format!("{name}: {} (peak values of the run; the device model does not fail, check the selection of the device)", what.join(", ")));
            }
        }
        v
    }

    /// Run-log notes on drives that were limited for a noticeable share of the run (more than 1 % of the time):
    /// the share limited by the voltage and by the current, and the largest unlimited voltage per limit; followed
    /// by the notes on exceeded device ratings.
    pub fn limit_notes(&self) -> Vec<String> {
        let mut v = vec![];
        for c in &self.ctrls {
            let l = c.kind.limits();
            if l.t_run <= 0.0 {
                continue;
            }
            let (sv, si) = (l.t_v / l.t_run, l.t_i / l.t_run);
            if sv <= 0.01 && si <= 0.01 {
                continue;
            }
            let what = match c.kind {
                CtrlKind::Dab(_) => "phase-shift limited",
                _ => "voltage limited",
            };
            v.push(format!(
                "{}: {what} for {:.1} % of the run (largest demand {:.2} × the limit), current limited for {:.1} %; see the channels 'voltage limited', 'voltage demand / limit' and 'current limited'",
                c.comp,
                100.0 * sv,
                l.peak_v,
                100.0 * si
            ));
        }
        v.extend(self.unchecked_notes());
        v.extend(self.rating_notes());
        v
    }

    /// Run-log notes on the cases where the switching logic left the standard path (not rating notes): steps that
    /// had to be repeated with the switch states iterated to consistency (first-order backward Euler instead of
    /// TR-BDF2) because a crossing of a switching margin could not be located, with the devices that caused them,
    /// and devices whose state did not settle in more than 1 % of the steps, whose peak values (and those of the
    /// switch in series with them) are not checked against the ratings while the state is inconsistent.
    pub fn unchecked_notes(&self) -> Vec<String> {
        let mut v = vec![];
        let name = |e: &Elem| if e.tag.is_empty() { e.comp.clone() } else { format!("{} {}", e.comp, e.tag) };
        let steps = self.stats.steps.max(1);
        if self.stats.unconverged > 0 {
            v.push(format!(
                "warning: circuit solver did not fully converge switch/nonlinear states on {} of {} steps ({:.3} %); results may be inaccurate (check switching loop damping, snubbers, or reduce circuit step)",
                self.stats.unconverged,
                steps,
                100.0 * self.stats.unconverged as f64 / steps as f64
            ));
        }
        if self.stats.fallbacks > 0 {
            let by: Vec<String> = self
                .elems
                .iter()
                .zip(&self.fallbacks)
                .filter(|(_, n)| **n > 0)
                .map(|(e, n)| format!("{} ({n})", name(e)))
                .collect();
            v.push(format!(
                "circuit: {} of {} steps ({:.3} %) were repeated with the switch states iterated to consistency (a first-order backward Euler step if a state changed) because a switching instant could not be located: {}",
                self.stats.fallbacks,
                steps,
                100.0 * self.stats.fallbacks as f64 / steps as f64,
                if by.is_empty() { "-".to_string() } else { by.join(", ") }
            ));
        }
        for e in &self.elems {
            if let Kind::Sw(s) = &e.kind
                && s.n_unsettled >= 5
                && s.n_unsettled as f64 > 0.01 * steps as f64
            {
                v.push(format!(
                    "{}: the switch state did not settle in {} stages of {} steps; its peak values and those of the switch in series with it are not checked against the ratings while it is inconsistent",
                    name(e),
                    s.n_unsettled,
                    steps
                ));
            }
        }
        v
    }

    /// Advances by exactly `dt`: fixed sub-steps of the automatic / configured step, or adaptive steps, that
    /// always land on the end of the interval, the controller sampling instants and (located) switching instants.
    ///
    /// When `collect_outputs` is `false`, skips [`Circuit::collect`] at the end of the interval and marks
    /// `collect_dirty = true`; call [`Circuit::ensure_collected`] before reading [`Circuit::out`].
    pub fn advance_ex(&mut self, dt: f64, collect_outputs: bool) -> Result<(), String> {
        let t_end = self.t + dt;
        let h0 = self.auto_step(dt);
        let n = ((dt / h0) - 1e-9).ceil().max(1.0);
        let h_fix = dt / n;
        self.h_sub = h_fix;
        let adaptive = self.opts.adaptive;
        // Default auto floor 1e-2 * h_fix gives 100x adaptive edge refinement while preventing
        // pathological step collapse (e.g. 1e-11 s on unresolved picofarad PCB parasitics);
        // an explicit user `h_min > 0` overrides this floor directly.
        self.h_lo = if self.opts.h_min > 0.0 { self.opts.h_min } else { 1e-2 * h_fix };
        self.h_hi = if self.opts.h_max > 0.0 { self.opts.h_max } else { 8.0 * h_fix };
        self.h_hi = self.h_hi.max(self.h_lo);
        if adaptive && self.h_try <= 0.0 {
            self.h_try = h_fix;
        }
        let eps = 1e-6 * h_fix.min(dt);
        while self.t < t_end - eps {
            let hw = if adaptive { self.h_try.clamp(self.h_lo, self.h_hi) } else { h_fix };
            self.step_once(hw, t_end).map_err(|e| format!("{e} (t = {:.6e} s)", self.t))?;
        }
        self.t = t_end;
        if collect_outputs {
            self.collect();
        } else {
            self.collect_dirty = true;
        }
        Ok(())
    }

    /// Advances by exactly `dt`: fixed sub-steps of the automatic / configured step, or adaptive steps, that
    /// always land on the end of the interval, the controller sampling instants and (located) switching instants.
    pub fn advance(&mut self, dt: f64) -> Result<(), String> {
        self.advance_ex(dt, true)
    }

    /// Sets the nominal sub-step (reported step of the run summary).
    pub fn set_step(&mut self, h: f64) {
        self.h_sub = h;
    }
}
