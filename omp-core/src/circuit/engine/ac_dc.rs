use super::{Circuit, CircuitGrads, Coef, Elem, GMIN, Gate, Kind, Mode, Node, R_MIN, heat_mut};
use crate::circuit::devices::SwitchKind;
use crate::circuit::linalg::{ComplexCircuitMatrix, solve_complex_auto};
use num_complex::Complex64;

impl Circuit {
    /// Initial state: zero (with element initial conditions) or the DC operating point.
    pub fn init(&mut self) -> Result<(), String> {
        for e in self.elems.iter_mut() {
            match &mut e.kind {
                Kind::C { ic, v0, vm, i0, .. } => {
                    *v0 = *ic;
                    *vm = *ic;
                    *i0 = 0.0;
                }
                Kind::Ind(l) => {
                    l.i0 = l.ic;
                    l.im = l.ic;
                    l.vl0 = [0.0; 2];
                }
                Kind::V(s) | Kind::I(s) => {
                    s.e_del = 0.0;
                    s.p_prev = 0.0;
                }
                Kind::Pmsm(m) => {
                    m.e_el = 0.0;
                    m.p_el_prev = 0.0;
                }
                Kind::Im(m) => {
                    m.e_el = 0.0;
                    m.p_el_prev = 0.0;
                }
                Kind::Dcm(m) => {
                    m.e_el = 0.0;
                    m.p_el_prev = 0.0;
                }
                Kind::LossSum { e_sw_prev, e_sw_pool, g_sw, p_sw_prev, .. } => {
                    *e_sw_prev = 0.0;
                    *e_sw_pool = 0.0;
                    *g_sw = 0.0;
                    *p_sw_prev = 0.0;
                }
                Kind::ConvHeat(ch) => {
                    ch.g_loss = 0.0;
                    ch.p_cond = 0.0;
                    ch.p_sw = 0.0;
                    ch.e_cond = 0.0;
                    ch.e_sw_acc = 0.0;
                    ch.p_cond_prev = 0.0;
                    ch.p_sw_prev = 0.0;
                }
                Kind::PiezoPort(mp) => {
                    mp.v_int = 0.0;
                    mp.v_prev = 0.0;
                    mp.v_bar_prev = mp.v_bar;
                }
                _ => {}
            }
        }
        // gate commands at t = 0
        self.refresh_duties(0.0);
        for (k, l) in self.legs.iter_mut().enumerate() {
            l.update(0.0);
            self.gates[2 * k] = l.gate_hi;
            self.gates[2 * k + 1] = l.gate_lo;
        }
        for e in self.elems.iter_mut() {
            if let Kind::Sw(s) = &mut e.kind
                && let Gate::Driven(k) = s.gate
            {
                s.gate_on = self.gates[k];
                s.prev_gate_on = s.gate_on;
            }
            if let Kind::AvgLeg { leg, duty, .. } = &mut e.kind {
                *duty = self.legs[*leg].duty;
            }
        }
        self.sync_conv_temps();
        if self.opts.dc_init {
            self.dc_op()?;
        }
        self.restart = true;
        self.h_last = 0.0;
        self.prev_valid = false;
        self.h_try = 0.0;
        if !self.opts.dc_init {
            // node voltages of the initial state (sources at t = 0, dynamic states held), so that the controllers sample
            // the real DC link and grid voltages at t = 0, before the first step is solved (otherwise they see 0 V and fall
            // back to a nominal value); the outputs at t = 0 are collected from this state too, so that pre-charged
            // capacitors and inductors (initial conditions) show their voltages and currents at the first output point
            let h_init = if self.opts.step > 0.0 {
                self.opts.step.min(1e-6)
            } else if self.h_sub > 0.0 {
                self.h_sub.min(1e-6)
            } else {
                1e-6
            };
            if let Ok(mut imp) = self.refresh_derivs(0.0, h_init) {
                let has_semi = self
                    .elems
                    .iter()
                    .any(|e| matches!(e.kind, Kind::Mosfet(_) | Kind::Bjt(_) | Kind::Shockley(_) | Kind::OpAmp(_)));
                let sync_semi = |elems: &mut [Elem], x: &[f64], nn: usize| {
                    for e in elems.iter_mut() {
                        let br = e.br;
                        match &mut e.kind {
                            Kind::Mosfet(m) => {
                                let v = [
                                    Self::volt(x, m.nodes[0]),
                                    Self::volt(x, m.nodes[1]),
                                    Self::volt(x, m.nodes[2]),
                                    Self::volt(x, m.nodes[3]),
                                ];
                                m.sync_voltages(v);
                                m.q0 = m.eval.q;
                                m.qm = m.eval.q;
                                m.iq0 = [0.0; 4];
                                m.i_term = m.eval.i_dc;
                            }
                            Kind::Bjt(bj) => {
                                let v = [
                                    Self::volt(x, bj.int_nodes[0]),
                                    Self::volt(x, bj.int_nodes[1]),
                                    Self::volt(x, bj.int_nodes[2]),
                                ];
                                bj.sync_voltages_intrinsic(v);
                                bj.q0 = bj.eval.q;
                                bj.qm = bj.eval.q;
                                bj.iq0 = [0.0; 3];
                                bj.i_term = bj.eval.i_dc;
                            }
                            Kind::Shockley(s) => {
                                s.update_newton(Self::volt(x, s.a) - Self::volt(x, s.k), None);
                                s.q0 = s.q_d;
                                s.qm = s.q_d;
                                s.iq0 = 0.0;
                                s.i_tot = s.id_dc;
                            }
                            Kind::OpAmp(o) => {
                                let v_nodes = [
                                    Self::volt(x, o.inp),
                                    Self::volt(x, o.inm),
                                    Self::volt(x, o.out),
                                    Self::volt(x, o.vdd),
                                    Self::volt(x, o.vss),
                                ];
                                let v1 = x[nn - 1 + br];
                                o.update_newton(v_nodes, v1);
                                o.vid0 = o.vid_op;
                                o.vidm = o.vid_op;
                                o.icin0 = 0.0;
                                o.v1_0 = v1;
                                o.v1_m = v1;
                                o.icp0 = 0.0;
                            }
                            _ => {}
                        }
                    }
                };
                let nn = self.n_nodes;
                if has_semi {
                    // Equilibrate semiconductor intrinsic charges with the held C/L initial conditions so
                    // step 1 does not see a spurious capacitive-divider mismatch between `q0` and `C.v0`.
                    sync_semi(&mut self.elems, &self.x, nn);
                    for _ in 0..8 {
                        let x_prev = self.x.clone();
                        match self.refresh_derivs(0.0, h_init) {
                            Ok(imp_next) => {
                                imp = imp_next;
                                sync_semi(&mut self.elems, &self.x, nn);
                                let max_dv =
                                    self.x.iter().zip(&x_prev).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
                                if max_dv < 1e-6 {
                                    break;
                                }
                            }
                            Err(_) => {
                                self.x = x_prev;
                                break;
                            }
                        }
                    }
                }
                let x = self.x.clone();
                for e in self.elems.iter_mut() {
                    let br = e.br;
                    match &mut e.kind {
                        Kind::Voltmeter(m) => m.val = Self::volt(&x, m.p) - Self::volt(&x, m.n),
                        Kind::Ammeter(m) if !imp => {
                            m.val = x[nn - 1 + br];
                            m.pw = Self::volt(&x, m.p) * m.val;
                        }
                        Kind::V(s) if !imp => {
                            s.p_prev = -x[nn - 1 + br] * (Self::volt(&x, s.p) - Self::volt(&x, s.n));
                        }
                        Kind::I(s) if !imp => {
                            s.p_prev = s.last * (Self::volt(&x, s.p) - Self::volt(&x, s.n));
                        }
                        Kind::C { i0, i, .. } => *i = *i0,
                        Kind::Sw(s) => {
                            let v = Self::volt(&x, s.d) - Self::volt(&x, s.s);
                            let (i_tr, i_d) = s.currents(v);
                            s.v_ds = v;
                            s.v_ds_prev = v;
                            s.i_tr = i_tr;
                            s.i_d = i_d;
                            s.i_tr_prev = i_tr;
                            s.i_d_prev = i_d;
                            s.prev_gate_on = s.gate_on;
                            s.prev_d_on = s.d_on;
                            s.p_cond = (v * i_tr).max(0.0) + (-v * i_d).max(0.0);
                        }
                        Kind::Pv(c) => {
                            let v = Self::volt(&x, c.p) - Self::volt(&x, c.n);
                            let (i, _) = c.current(v, c.i_op);
                            c.v = v;
                            c.i = i;
                        }
                        Kind::Dcm(m) => {
                            m.i = x[nn - 1 + br];
                            m.i_m = m.i;
                            m.v = Self::volt(&x, m.p) - Self::volt(&x, m.n);
                            m.te = m.k * m.i;
                            m.p_el = m.v * m.i;
                            m.p_el_prev = m.p_el;
                            m.p_cu = m.ra * m.i * m.i;
                        }
                        Kind::Batt(b) => {
                            b.i = -x[nn - 1 + br];
                            b.v = Self::volt(&x, b.p) - Self::volt(&x, b.n);
                        }
                        Kind::P2dCell(c) => {
                            c.set_dc_op(x[nn - 1 + br], Self::volt(&x, c.p) - Self::volt(&x, c.n));
                        }
                        Kind::FuelCell(fc) => {
                            fc.set_dc_op(x[nn - 1 + br], Self::volt(&x, fc.p) - Self::volt(&x, fc.n));
                        }
                        Kind::Tec(m) => {
                            m.i = x[nn - 1 + br];
                            m.v = Self::volt(&x, m.p) - Self::volt(&x, m.n);
                            let (pel_c, pel_h, joule) = (m.alpha * m.i * m.t_c, m.alpha * m.i * m.t_h, m.i * m.i * m.r);
                            let cond = m.k * (m.t_h - m.t_c);
                            m.q_c = pel_c - 0.5 * joule - cond;
                            m.q_h = pel_h + 0.5 * joule - cond;
                        }
                        Kind::Mosfet(m) => {
                            let v = [
                                Self::volt(&x, m.nodes[0]),
                                Self::volt(&x, m.nodes[1]),
                                Self::volt(&x, m.nodes[2]),
                                Self::volt(&x, m.nodes[3]),
                            ];
                            m.sync_voltages(v);
                            m.q0 = m.eval.q;
                            m.qm = m.eval.q;
                            m.iq0 = [0.0; 4];
                            m.i_term = m.eval.i_dc;
                        }
                        Kind::Bjt(bj) => {
                            let v = [
                                Self::volt(&x, bj.int_nodes[0]),
                                Self::volt(&x, bj.int_nodes[1]),
                                Self::volt(&x, bj.int_nodes[2]),
                            ];
                            bj.sync_voltages_intrinsic(v);
                            bj.q0 = bj.eval.q;
                            bj.qm = bj.eval.q;
                            bj.iq0 = [0.0; 3];
                            bj.i_term = bj.eval.i_dc;
                        }
                        Kind::Shockley(s) => {
                            s.update_newton(Self::volt(&x, s.a) - Self::volt(&x, s.k), None);
                            s.q0 = s.q_d;
                            s.qm = s.q_d;
                            s.iq0 = 0.0;
                            s.i_tot = s.id_dc;
                        }
                        Kind::SatInd(s) => {
                            let cur = x[nn - 1 + br];
                            s.update_newton(cur);
                            s.psi0 = s.psi_op;
                            s.psim = s.psi_op;
                            s.vl0 = 0.0;
                            s.i0 = cur;
                            s.b0 = s.b_op;
                        }
                        Kind::Solenoid(s) => {
                            let cur = x[nn - 1 + br];
                            s.x_stage = s.mech.theta;
                            s.update_newton(cur, true);
                            s.psi0 = s.eval.psi;
                            s.psim = s.eval.psi;
                            s.vl0 = 0.0;
                            s.i0 = cur;
                            s.f_em0 = s.eval.f_em;
                        }
                        Kind::OpAmp(o) => {
                            let v_nodes = [
                                Self::volt(&x, o.inp),
                                Self::volt(&x, o.inm),
                                Self::volt(&x, o.out),
                                Self::volt(&x, o.vdd),
                                Self::volt(&x, o.vss),
                            ];
                            let v1 = x[nn - 1 + br];
                            o.update_newton(v_nodes, v1);
                            o.vid0 = o.vid_op;
                            o.vidm = o.vid_op;
                            o.icin0 = 0.0;
                            o.v1_0 = v1;
                            o.v1_m = v1;
                            o.icp0 = 0.0;
                        }
                        Kind::MagPort { p, n, i, v, .. } => {
                            *i = x[nn - 1 + br];
                            *v = Self::volt(&x, *p) - Self::volt(&x, *n);
                        }
                        _ => {}
                    }
                }
            } else {
                self.x.iter_mut().for_each(|v| *v = 0.0);
            }
        }
        self.collect();
        Ok(())
    }

    /// Syncs dynamic states from `self.x` at a converged DC / PTC operating point without accumulating energy.
    pub(super) fn sync_dc_states(&mut self) {
        let x = self.x.clone();
        let nn = self.n_nodes;
        for e in self.elems.iter_mut() {
            let br = e.br;
            match &mut e.kind {
                Kind::C { a, b, v0, vm, i0, i, .. } => {
                    *v0 = Self::volt(&x, *a) - Self::volt(&x, *b);
                    *vm = *v0;
                    *i0 = 0.0;
                    *i = 0.0;
                }
                Kind::Ind(l) => {
                    for w in 0..l.nw {
                        l.i0[w] = x[nn - 1 + br + w];
                        l.im[w] = l.i0[w];
                        l.vl0[w] = 0.0;
                    }
                }
                Kind::Mosfet(m) => {
                    let v = [
                        Self::volt(&x, m.nodes[0]),
                        Self::volt(&x, m.nodes[1]),
                        Self::volt(&x, m.nodes[2]),
                        Self::volt(&x, m.nodes[3]),
                    ];
                    m.sync_voltages(v);
                    m.q0 = m.eval.q;
                    m.qm = m.eval.q;
                    m.iq0 = [0.0; 4];
                    m.i_term = m.eval.i_dc;
                }
                Kind::Bjt(bj) => {
                    let v = [
                        Self::volt(&x, bj.int_nodes[0]),
                        Self::volt(&x, bj.int_nodes[1]),
                        Self::volt(&x, bj.int_nodes[2]),
                    ];
                    bj.sync_voltages_intrinsic(v);
                    bj.q0 = bj.eval.q;
                    bj.qm = bj.eval.q;
                    bj.iq0 = [0.0; 3];
                    bj.i_term = bj.eval.i_dc;
                }
                Kind::Shockley(s) => {
                    s.update_newton(Self::volt(&x, s.a) - Self::volt(&x, s.k), None);
                    s.q0 = s.q_d;
                    s.qm = s.q_d;
                    s.iq0 = 0.0;
                    s.i_tot = s.id_dc;
                }
                Kind::SatInd(s) => {
                    let cur = x[nn - 1 + br];
                    s.update_newton(cur);
                    s.psi0 = s.psi_op;
                    s.psim = s.psi_op;
                    s.vl0 = 0.0;
                    s.i0 = cur;
                    s.b0 = s.b_op;
                }
                Kind::Solenoid(s) => {
                    let cur = x[nn - 1 + br];
                    s.xm = s.mech.theta;
                    s.vm = s.mech.omega;
                    s.x_stage = s.mech.theta;
                    s.update_newton(cur, true);
                    s.psi0 = s.eval.psi;
                    s.psim = s.eval.psi;
                    s.vl0 = 0.0;
                    s.i0 = cur;
                    s.f_em0 = s.eval.f_em;
                }
                Kind::OpAmp(o) => {
                    let v_nodes = [
                        Self::volt(&x, o.inp),
                        Self::volt(&x, o.inm),
                        Self::volt(&x, o.out),
                        Self::volt(&x, o.vdd),
                        Self::volt(&x, o.vss),
                    ];
                    let v1 = x[nn - 1 + br];
                    o.update_newton(v_nodes, v1);
                    o.vid0 = o.vid_op;
                    o.vidm = o.vid_op;
                    o.icin0 = 0.0;
                    o.v1_0 = v1;
                    o.v1_m = v1;
                    o.icp0 = 0.0;
                    let v_mid = 0.5 * (o.vdd_op + o.vss_op);
                    let v_clamp = crate::circuit::logic::smooth_clamp(
                        v_mid + o.v1_op,
                        o.vss_op + o.params.vdrop,
                        o.vdd_op - o.params.vdrop,
                        0.02,
                    )
                    .0;
                    o.i_out = (v_clamp - o.vout_op) / o.params.rout.max(R_MIN);
                    o.p_diss = ((v_clamp - o.vout_op).powi(2) / o.params.rout.max(R_MIN)).max(0.0);
                }
                _ => {}
            }
        }
    }

    /// DC operating point at t = 0 (sources at their DC value, capacitors open, inductors short).
    /// When `opts.continuation == true`, falls back through Gmin stepping -> source stepping ->
    /// Pseudo-Transient Continuation (PTC, `C_ptc = 1e-11 F`) if direct Newton fails.
    pub fn dc_op(&mut self) -> Result<(), String> {
        self.sync_conv_temps();
        self.refresh_duties(0.0);
        for (k, l) in self.legs.iter_mut().enumerate() {
            l.update(0.0);
            self.gates[2 * k] = l.gate_hi;
            self.gates[2 * k + 1] = l.gate_lo;
        }
        for e in self.elems.iter_mut() {
            match &mut e.kind {
                Kind::Sw(s) => {
                    if let Gate::Driven(k) = s.gate {
                        s.gate_on = self.gates[k];
                    }
                }
                Kind::AvgLeg { leg, duty, .. } => *duty = self.legs[*leg].duty,
                _ => {}
            }
        }

        self.dc_scale = 1.0;
        self.ptc_c = 0.0;
        let direct = self.solve_step_core(Mode::Dc, 0.0, false);
        let mut converged = matches!(direct, Ok((_, true)));

        if !converged && self.opts.continuation {
            self.take_snapshot(0.0);
            let orig_gmin = self.gmin.clone();

            // 1. Gmin stepping: 1e-2 -> 1e-12 S -> 0
            let gmin_ladder = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 0.0];
            let mut ok = true;
            for &g in &gmin_ladder {
                for k in 1..self.n_nodes {
                    self.gmin[k] = orig_gmin[k] + g;
                }
                if !matches!(self.solve_step_core(Mode::Dc, 0.0, false), Ok((_, true))) {
                    ok = false;
                    break;
                }
            }
            self.gmin = orig_gmin.clone();
            if ok {
                converged = true;
            } else {
                self.restore_snapshot();
            }

            // 2. Source stepping: 0 -> 100 % with bisection
            if !converged {
                self.x.fill(0.0);
                let mut s_cur = 0.0f64;
                let mut ds = 0.05f64;
                let mut ok_src = matches!(self.solve_step_core(Mode::Dc, 0.0, false), Ok((_, true)));
                if ok_src {
                    while s_cur < 1.0 - 1e-12 {
                        let s_next = (s_cur + ds).min(1.0);
                        self.dc_scale = s_next;
                        let saved_x = self.x.clone();
                        if matches!(self.solve_step_core(Mode::Dc, 0.0, false), Ok((_, true))) {
                            s_cur = s_next;
                            ds = (ds * 1.5).min(0.25);
                        } else {
                            self.x = saved_x;
                            ds *= 0.5;
                            if ds < 1e-4 {
                                ok_src = false;
                                break;
                            }
                        }
                    }
                }
                self.dc_scale = 1.0;
                if ok_src {
                    converged = true;
                } else {
                    self.restore_snapshot();
                }
            }

            // 3. Pseudo-Transient Continuation (PTC): C_ptc = 1e-11 F Backward Euler
            if !converged {
                self.x.fill(0.0);
                self.sync_dc_states();
                self.dc_scale = 1.0;
                self.ptc_c = 1.0e-11;
                self.ptc_x_prev = self.x.clone();
                let mut h_ptc = 1.0e-11;
                let mut ok_ptc = false;
                for _ in 0..80 {
                    let cf = Coef::be(h_ptc);
                    match self.solve_step_core(Mode::Tran { h: h_ptc, cf }, 0.0, false) {
                        Ok((_, true)) => {
                            let max_dx = self
                                .x
                                .iter()
                                .zip(&self.ptc_x_prev)
                                .map(|(a, b)| (a - b).abs() / (1.0 + a.abs().max(b.abs())))
                                .fold(0.0f64, f64::max);
                            self.ptc_x_prev = self.x.clone();
                            self.sync_dc_states();
                            if max_dx <= (self.opts.abstol + self.opts.reltol) && h_ptc >= 1.0e-4 {
                                ok_ptc = true;
                                break;
                            }
                            h_ptc = (h_ptc * 2.0).min(1.0);
                        }
                        _ => {
                            self.x = self.ptc_x_prev.clone();
                            h_ptc *= 0.25;
                            if h_ptc < 1.0e-15 {
                                break;
                            }
                        }
                    }
                }
                self.ptc_c = 0.0;
                self.ptc_x_prev.clear();
                if ok_ptc && matches!(self.solve_step_core(Mode::Dc, 0.0, false), Ok((_, true))) {
                    converged = true;
                }
            }
        }

        if !converged {
            // Final polish / preserve error reporting on genuine singularity
            let (_, conv) = self.solve_step_core(Mode::Dc, 0.0, false)?;
            if !conv {
                self.stats.unconverged += 1;
            }
        }
        self.sync_dc_states();
        let x = self.x.clone();
        let nn = self.n_nodes;
        for e in self.elems.iter_mut() {
            let br = e.br;
            match &mut e.kind {
                Kind::Sw(s) => {
                    let v = Self::volt(&x, s.d) - Self::volt(&x, s.s);
                    s.v_ds = v;
                    s.v_ds_prev = v;
                    s.i_tr = if s.has_tr() {
                        match s.spec.kind {
                            SwitchKind::Igbt => {
                                if s.tr_on {
                                    (v - s.v_ce0) / s.r_ce
                                } else {
                                    s.spec.g_off * v
                                }
                            }
                            _ => {
                                if s.gate_on {
                                    v / s.r_on
                                } else {
                                    s.spec.g_off * v
                                }
                            }
                        }
                    } else {
                        0.0
                    };
                    s.i_d = if s.spec.diode.is_some() {
                        if s.d_on { (-v - s.vf) / s.rd } else { s.spec.g_off * (-v) }
                    } else {
                        0.0
                    };
                    s.i_tr_prev = s.i_tr;
                    s.i_d_prev = s.i_d;
                    s.prev_gate_on = s.gate_on;
                    s.prev_d_on = s.d_on;
                    s.p_cond = (s.v_ds * s.i_tr).max(0.0) + (-s.v_ds * s.i_d).max(0.0);
                }
                Kind::Dcm(m) => {
                    m.i = x[nn - 1 + br];
                    m.v = Self::volt(&x, m.p) - Self::volt(&x, m.n);
                    m.te = m.k * m.i;
                    m.p_el = m.v * m.i;
                    m.p_el_prev = m.p_el;
                    m.e_el = 0.0;
                    m.p_cu = m.ra * m.i * m.i;
                }
                Kind::Pmsm(m) => {
                    m.e_el = 0.0;
                    m.p_el_prev = m.p_el;
                }
                Kind::Im(m) => {
                    m.e_el = 0.0;
                    m.p_el_prev = m.p_el;
                }
                Kind::LossSum { e_sw_prev, e_sw_pool, g_sw, p_sw_prev, .. } => {
                    *e_sw_prev = 0.0;
                    *e_sw_pool = 0.0;
                    *g_sw = 0.0;
                    *p_sw_prev = 0.0;
                }
                Kind::ConvHeat(ch) => {
                    ch.g_loss = 0.0;
                    ch.p_cond = 0.0;
                    ch.p_sw = 0.0;
                    ch.e_cond = 0.0;
                    ch.e_sw_acc = 0.0;
                    ch.p_cond_prev = 0.0;
                    ch.p_sw_prev = 0.0;
                }
                Kind::PiezoPort(mp) => {
                    mp.v_prev = Self::volt(&x, mp.p) - Self::volt(&x, mp.n);
                    mp.v_int = 0.0;
                    mp.v_bar_prev = mp.v_bar;
                }
                Kind::Batt(b) => {
                    b.i = -x[nn - 1 + br];
                    b.v = Self::volt(&x, b.p) - Self::volt(&x, b.n);
                    // the polarization of a steady current
                    let i = b.i;
                    for k in b.rc.iter_mut() {
                        k.v = k.r * i;
                    }
                    let t = b.heat.as_ref().map(|h| h.t).unwrap_or(self.opts.t_amb) + 273.15;
                    b.p_heat = (b.r0 + b.rc.iter().map(|k| k.r).sum::<f64>()) * i * i - b.ns * i * t * b.dudt;
                }
                Kind::P2dCell(c) => {
                    c.set_dc_op(x[nn - 1 + br], Self::volt(&x, c.p) - Self::volt(&x, c.n));
                }
                Kind::FuelCell(fc) => {
                    fc.set_dc_op(x[nn - 1 + br], Self::volt(&x, fc.p) - Self::volt(&x, fc.n));
                }
                Kind::Tec(m) => {
                    m.i = x[nn - 1 + br];
                    m.v = Self::volt(&x, m.p) - Self::volt(&x, m.n);
                    let (pel_c, pel_h, joule) = (m.alpha * m.i * m.t_c, m.alpha * m.i * m.t_h, m.i * m.i * m.r);
                    let cond = m.k * (m.t_h - m.t_c);
                    m.q_c = pel_c - 0.5 * joule - cond;
                    m.q_h = pel_h + 0.5 * joule - cond;
                }
                // photovoltaic cell: terminal voltage and current of the operating point (the energy starts at zero)
                Kind::Pv(c) => {
                    let v = Self::volt(&x, c.p) - Self::volt(&x, c.n);
                    let (i, _) = c.current(v, c.i_op);
                    c.v = v;
                    c.i = i;
                }
                Kind::Adc(a) => {
                    let (code, norm) = a.quantize(Self::volt(&x, a.in_pin), Self::volt(&x, a.vref_n));
                    a.code = code;
                    a.sig_out = norm;
                }
                Kind::Dac(d) => {
                    d.v_drive = d.v_target;
                    d.v_drive0 = d.v_target;
                    d.i_out = (d.v_drive - (Self::volt(&x, d.out) - Self::volt(&x, d.vref_n))) / d.rout.max(R_MIN);
                }
                Kind::Gate(g) => {
                    let v_out = Self::volt(&x, g.out);
                    let vdd = if g.internal_rails { g.vdd_nom } else { Self::volt(&x, g.vdd) };
                    let vss = if g.internal_rails { g.vss_nom } else { Self::volt(&x, g.vss) };
                    let dv = vdd - vss;
                    let (gp, gn) = g.output_conductances(dv);
                    let ip = gp * (vdd - v_out);
                    let in_ = gn * (v_out - vss);
                    g.i_vdd = if dv > 1e-6 { ip } else { 0.0 };
                    g.p_gate = if dv > 1e-6 { ((vdd - v_out) * ip + (v_out - vss) * in_).max(0.0) } else { 0.0 };
                }
                Kind::MagPort { p, n, i, v, .. } => {
                    *i = x[nn - 1 + br];
                    *v = Self::volt(&x, *p) - Self::volt(&x, *n);
                }
                Kind::Voltmeter(m) => m.val = Self::volt(&x, m.p) - Self::volt(&x, m.n),
                Kind::Ammeter(m) => {
                    m.val = x[nn - 1 + br];
                    m.pw = Self::volt(&x, m.p) * m.val;
                }
                Kind::V(s) => {
                    s.e_del = 0.0;
                    s.p_prev = -x[nn - 1 + br] * (Self::volt(&x, s.p) - Self::volt(&x, s.n));
                }
                Kind::I(s) => {
                    s.e_del = 0.0;
                    s.p_prev = s.wave.dc_value() * (Self::volt(&x, s.p) - Self::volt(&x, s.n));
                }
                _ => {}
            }
        }
        // dissipated power of the operating point in the thermal nodes (see `dc_heat`); rotors stand still, so the
        // three-phase machines carry no current
        for e in self.elems.iter_mut() {
            let br = e.br;
            let p = match &e.kind {
                Kind::R { a, b, r, heat: Some(_), .. } => {
                    let v = Self::volt(&x, *a) - Self::volt(&x, *b);
                    v * v / r.max(R_MIN)
                }
                Kind::C { heat: Some(_), .. } => 0.0,
                Kind::Ind(l) if l.heat.is_some() => {
                    let mut p_tot = 0.0;
                    for w in 0..l.nw {
                        let iw = x[nn - 1 + br + w];
                        p_tot += l.r[w] * iw * iw;
                    }
                    if l.r_core > 0.0 {
                        let v1 = Self::volt(&x, l.p[0]) - Self::volt(&x, l.n[0]);
                        p_tot += v1 * v1 / l.r_core;
                    }
                    p_tot
                }
                Kind::Dcm(m) if m.heat.is_some() => m.ra * m.i * m.i,
                // steady current: the polarization voltages are R_k·i, so the heat is (R0 + ΣR_k)·i², minus the reversible n_s·i·T·dU/dT
                Kind::Batt(b) if b.heat.is_some() => {
                    let t = b.heat.as_ref().map(|h| h.t).unwrap_or(self.opts.t_amb) + 273.15;
                    (b.r0 + b.rc.iter().map(|k| k.r).sum::<f64>()) * b.i * b.i - b.ns * b.i * t * b.dudt
                }
                Kind::Pv(c) if c.heat.is_some() => c.absorb * c.g * c.area - c.v * c.i,
                Kind::Mosfet(m) if m.heat.is_some() => m.eval.p_diss,
                Kind::Bjt(bj) if bj.heat.is_some() => bj.total_power(),
                Kind::Shockley(s) if s.heat.is_some() => s.p_cond,
                Kind::OpAmp(o) if o.heat.is_some() => o.p_diss,
                Kind::Gate(g) if g.heat.is_some() => g.p_gate,
                Kind::Dff(d) if d.heat.is_some() => d.p_diss,
                Kind::DLatch(l) if l.heat.is_some() => l.p_diss,
                Kind::SatInd(s) if s.heat.is_some() => s.r.max(R_MIN) * x[nn - 1 + br] * x[nn - 1 + br],
                Kind::Solenoid(s) if s.heat.is_some() => s.r.max(R_MIN) * x[nn - 1 + br] * x[nn - 1 + br],
                _ => continue,
            };
            if let Some(h) = heat_mut(&mut e.kind) {
                h.p = p;
            }
        }
        // Populate DC operating-point heat on converter thermal hubs from bridge switches / avg legs.
        for ei in 0..self.elems.len() {
            let p_dc = match &self.elems[ei].kind {
                Kind::ConvHeat(ch) if !ch.sw_idx.is_empty() => ch
                    .sw_idx
                    .iter()
                    .filter_map(|&si| if let Kind::Sw(s) = &self.elems[si].kind { Some(s.p_cond) } else { None })
                    .sum(),
                Kind::ConvHeat(ch) if !ch.avg_idx.is_empty() => ch
                    .avg_idx
                    .iter()
                    .filter_map(|&ai| {
                        let br_a = self.elems[ai].br;
                        if let Kind::AvgLeg { r_on, .. } = &self.elems[ai].kind {
                            let i_out = -x[nn - 1 + br_a];
                            Some(*r_on * i_out * i_out)
                        } else {
                            None
                        }
                    })
                    .sum(),
                _ => continue,
            };
            if let Kind::ConvHeat(ch) = &mut self.elems[ei].kind {
                ch.heat.p = p_dc;
                if !ch.avg_idx.is_empty() {
                    ch.p_cond = p_dc;
                    ch.p_cond_prev = p_dc;
                }
            }
        }
        self.collect();
        Ok(())
    }

    // ------------------------------------------------------------------------------ AC analysis

    /// Complex node voltages and branch currents at frequency `f` [Hz] around the present state.
    /// `inject`: a unit test current from the second to the first node with all sources zeroed
    /// (impedance measurement) instead of the AC source excitation.
    pub fn ac_solve(&self, f: f64, inject: Option<(Node, Node)>) -> Result<Vec<Complex64>, String> {
        let (trips, z) = self.ac_assemble_triplets(f, inject);
        solve_complex_auto(self.n_unk, self.opts.sparse_threshold, &trips, &z)
    }

    pub(super) fn ac_assemble_triplets(
        &self,
        f: f64,
        inject: Option<(Node, Node)>,
    ) -> (Vec<(usize, usize, Complex64)>, Vec<Complex64>) {
        let n = self.n_unk;
        let w = std::f64::consts::TAU * f;
        let mut trips: Vec<(usize, usize, Complex64)> = Vec::with_capacity(n * 4);
        let mut z = vec![Complex64::new(0.0, 0.0); n];
        let nn = self.n_nodes;
        let mut add = |r: Option<usize>, c: Option<usize>, v: Complex64| {
            if (v.re != 0.0 || v.im != 0.0)
                && let (Some(r), Some(c)) = (r, c)
            {
                trips.push((r, c, v));
            }
        };
        let rw = |nd: Node| if nd == 0 { None } else { Some(nd - 1) };
        let cm = |re: f64, im: f64| Complex64::new(re, im);
        let zero_src = inject.is_some();
        for k in 1..nn {
            add(Some(k - 1), Some(k - 1), cm(self.gmin[k], 0.0));
        }
        let admit = |p: Node, q: Node, y: Complex64, add: &mut dyn FnMut(Option<usize>, Option<usize>, Complex64)| {
            let (rp, rq) = (rw(p), rw(q));
            add(rp, rp, y);
            add(rq, rq, y);
            add(rp, rq, -y);
            add(rq, rp, -y);
        };
        for e in &self.elems {
            let b = nn - 1 + e.br;
            match &e.kind {
                Kind::R { a: p, b: q, r, .. } => admit(*p, *q, cm(1.0 / r.max(R_MIN), 0.0), &mut add),
                Kind::C { a: p, b: q, c, esr, .. } => {
                    let y = if *esr > 0.0 {
                        cm(0.0, w * c) / cm(1.0, w * c * esr)
                    } else {
                        cm(0.0, w * c)
                    };
                    admit(*p, *q, y, &mut add);
                }
                Kind::Ind(l) => {
                    if l.r_core > 0.0 {
                        admit(l.p[0], l.n[0], cm(1.0 / l.r_core, 0.0), &mut add);
                    }
                    for k in 0..l.nw {
                        add(rw(l.p[k]), Some(b + k), cm(1.0, 0.0));
                        add(rw(l.n[k]), Some(b + k), cm(-1.0, 0.0));
                        add(Some(b + k), rw(l.p[k]), cm(1.0, 0.0));
                        add(Some(b + k), rw(l.n[k]), cm(-1.0, 0.0));
                        for j in 0..l.nw {
                            let rr = if j == k { l.r[k].max(R_MIN) } else { 0.0 };
                            add(Some(b + k), Some(b + j), cm(-rr, -w * l.l[k][j]));
                        }
                    }
                }
                Kind::V(s) if inject.is_some_and(|(p, q)| (s.p == p && s.n == q) || (s.p == q && s.n == p)) => {
                    add(Some(b), Some(b), cm(1.0, 0.0));
                }
                Kind::V(s) => {
                    add(rw(s.p), Some(b), cm(1.0, 0.0));
                    add(rw(s.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(s.p), cm(1.0, 0.0));
                    add(Some(b), rw(s.n), cm(-1.0, 0.0));
                    if !zero_src {
                        z[b] += Complex64::from_polar(s.ac_mag, s.ac_phase.to_radians());
                    }
                }
                Kind::I(s) => {
                    if !zero_src {
                        let c = Complex64::from_polar(s.ac_mag, s.ac_phase.to_radians());
                        if let Some(r) = rw(s.p) {
                            z[r] += c;
                        }
                        if let Some(r) = rw(s.n) {
                            z[r] -= c;
                        }
                    }
                }
                Kind::Vcvs { p, n: q, cp, cn, mu } => {
                    add(rw(*p), Some(b), cm(1.0, 0.0));
                    add(rw(*q), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(*p), cm(1.0, 0.0));
                    add(Some(b), rw(*q), cm(-1.0, 0.0));
                    add(Some(b), rw(*cp), cm(-mu, 0.0));
                    add(Some(b), rw(*cn), cm(*mu, 0.0));
                }
                Kind::Vccs { p, n: q, cp, cn, gm } => {
                    add(rw(*p), rw(*cp), cm(-gm, 0.0));
                    add(rw(*p), rw(*cn), cm(*gm, 0.0));
                    add(rw(*q), rw(*cp), cm(*gm, 0.0));
                    add(rw(*q), rw(*cn), cm(-gm, 0.0));
                }
                Kind::Ccvs { p, n: q, sp, sn, rm } => {
                    add(rw(*sp), Some(b), cm(1.0, 0.0));
                    add(rw(*sn), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(*sp), cm(1.0, 0.0));
                    add(Some(b), rw(*sn), cm(-1.0, 0.0));
                    add(rw(*p), Some(b + 1), cm(1.0, 0.0));
                    add(rw(*q), Some(b + 1), cm(-1.0, 0.0));
                    add(Some(b + 1), rw(*p), cm(1.0, 0.0));
                    add(Some(b + 1), rw(*q), cm(-1.0, 0.0));
                    add(Some(b + 1), Some(b), cm(-rm, 0.0));
                }
                Kind::Cccs { p, n: q, sp, sn, beta } => {
                    add(rw(*sp), Some(b), cm(1.0, 0.0));
                    add(rw(*sn), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(*sp), cm(1.0, 0.0));
                    add(Some(b), rw(*sn), cm(-1.0, 0.0));
                    add(rw(*p), Some(b), cm(-beta, 0.0));
                    add(rw(*q), Some(b), cm(*beta, 0.0));
                }
                Kind::Xfmr { p1, n1, p2, n2, ratio } => {
                    add(rw(*p1), Some(b), cm(1.0, 0.0));
                    add(rw(*n1), Some(b), cm(-1.0, 0.0));
                    add(rw(*p2), Some(b), cm(-ratio, 0.0));
                    add(rw(*n2), Some(b), cm(*ratio, 0.0));
                    add(Some(b), rw(*p1), cm(1.0, 0.0));
                    add(Some(b), rw(*n1), cm(-1.0, 0.0));
                    add(Some(b), rw(*p2), cm(-ratio, 0.0));
                    add(Some(b), rw(*n2), cm(*ratio, 0.0));
                }
                Kind::Diode { a: p, k: q, is, nvt, vd, .. } => {
                    let g = is / nvt * (vd / nvt).min(80.0).exp();
                    admit(*p, *q, cm(g + GMIN, 0.0), &mut add);
                }
                Kind::Sw(s) => admit(s.d, s.s, cm(s.ac_conductance(), 0.0), &mut add),
                Kind::AvgLeg { dcp, dcn, out, duty, r_on, .. } => {
                    add(rw(*dcp), Some(b), cm(-duty, 0.0));
                    add(rw(*dcn), Some(b), cm(-(1.0 - duty), 0.0));
                    add(rw(*out), Some(b), cm(1.0, 0.0));
                    add(Some(b), rw(*out), cm(1.0, 0.0));
                    add(Some(b), rw(*dcp), cm(-duty, 0.0));
                    add(Some(b), rw(*dcn), cm(-(1.0 - duty), 0.0));
                    if *r_on > 0.0 {
                        add(Some(b), Some(b), cm(-r_on, 0.0));
                    }
                }
                Kind::Dcm(m) => {
                    add(rw(m.p), Some(b), cm(1.0, 0.0));
                    add(rw(m.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(m.p), cm(1.0, 0.0));
                    add(Some(b), rw(m.n), cm(-1.0, 0.0));
                    let mut z = cm(m.ra.max(R_MIN), w * m.la);
                    if m.linear && w > 0.0 {
                        let mut zm = cm(m.mech.b, w * m.mech.j - m.mech.k_s / w);
                        if m.piston_r > 0.0 && m.rho_air > 0.0 && m.c_air > 0.0 {
                            let ka = w * m.piston_r / m.c_air;
                            let (r1, x1) = crate::acoustics1d::special::piston_impedance(2.0 * ka);
                            let s_rad = std::f64::consts::PI * m.piston_r * m.piston_r;
                            zm += cm(r1, x1) * (m.rho_air * m.c_air * s_rad);
                        }
                        z += cm(m.k * m.k, 0.0) / zm;
                    }
                    add(Some(b), Some(b), -z);
                }
                Kind::Batt(bt) => {
                    let mut z = cm(bt.r0.max(R_MIN), 0.0);
                    for k in &bt.rc {
                        z += cm(k.r, 0.0) / cm(1.0, w * k.r * k.c);
                    }
                    add(rw(bt.p), Some(b), cm(1.0, 0.0));
                    add(rw(bt.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(bt.p), cm(1.0, 0.0));
                    add(Some(b), rw(bt.n), cm(-1.0, 0.0));
                    add(Some(b), Some(b), -z);
                }
                Kind::P2dCell(c) => {
                    add(rw(c.p), Some(b), cm(1.0, 0.0));
                    add(rw(c.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(c.p), cm(1.0, 0.0));
                    add(Some(b), rw(c.n), cm(-1.0, 0.0));
                    add(Some(b), Some(b), cm(-c.r_eff.max(R_MIN), 0.0));
                }
                Kind::FuelCell(fc) => {
                    add(rw(fc.p), Some(b), cm(1.0, 0.0));
                    add(rw(fc.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(fc.p), cm(1.0, 0.0));
                    add(Some(b), rw(fc.n), cm(-1.0, 0.0));
                    add(Some(b), Some(b), cm(-fc.r_tan.max(R_MIN), 0.0));
                }
                Kind::Pv(c) => admit(c.p, c.n, cm((-c.g_op).max(0.0), 0.0), &mut add),
                Kind::Tec(m) => {
                    add(rw(m.p), Some(b), cm(1.0, 0.0));
                    add(rw(m.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(m.p), cm(1.0, 0.0));
                    add(Some(b), rw(m.n), cm(-1.0, 0.0));
                    add(Some(b), Some(b), cm(-m.r.max(R_MIN), 0.0));
                }
                Kind::Ammeter(m) => {
                    add(rw(m.p), Some(b), cm(1.0, 0.0));
                    add(rw(m.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(m.p), cm(1.0, 0.0));
                    add(Some(b), rw(m.n), cm(-1.0, 0.0));
                }
                Kind::Mosfet(m) => {
                    let y = m.ac_admittance(w);
                    for r in 0..4 {
                        for c in 0..4 {
                            add(rw(m.nodes[r]), rw(m.nodes[c]), y[r][c]);
                        }
                    }
                }
                Kind::Bjt(bj) => {
                    let ohms = [bj.params.rc, bj.params.rb, bj.params.re];
                    for k in 0..3 {
                        if bj.nodes[k] != bj.int_nodes[k] && ohms[k] > 0.0 {
                            admit(bj.nodes[k], bj.int_nodes[k], cm(1.0 / ohms[k].max(R_MIN), 0.0), &mut add);
                        }
                    }
                    let y = bj.ac_admittance_intrinsic(w);
                    for r in 0..3 {
                        for c in 0..3 {
                            add(rw(bj.int_nodes[r]), rw(bj.int_nodes[c]), y[r][c]);
                        }
                    }
                }
                Kind::Shockley(s) => admit(s.a, s.k, s.ac_admittance(w), &mut add),
                Kind::OpAmp(o) => {
                    o.stamp_ac(b, w, |rn, rbr, cn, cbr, v| {
                        let r_idx = rbr.or_else(|| rn.and_then(rw));
                        let c_idx = cbr.or_else(|| cn.and_then(rw));
                        add(r_idx, c_idx, v);
                    });
                }
                Kind::SatInd(s) => {
                    add(rw(s.p), Some(b), cm(1.0, 0.0));
                    add(rw(s.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(s.p), cm(1.0, 0.0));
                    add(Some(b), rw(s.n), cm(-1.0, 0.0));
                    add(Some(b), Some(b), -s.ac_impedance(w));
                }
                Kind::Solenoid(s) => {
                    add(rw(s.p), Some(b), cm(1.0, 0.0));
                    add(rw(s.n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(s.p), cm(1.0, 0.0));
                    add(Some(b), rw(s.n), cm(-1.0, 0.0));
                    add(Some(b), Some(b), -s.ac_impedance(w));
                }
                Kind::MagPort { p, n, r_dc, r_th, .. } => {
                    let r_ac = if *r_dc > 0.0 { *r_dc } else { *r_th }.max(R_MIN);
                    add(rw(*p), Some(b), cm(1.0, 0.0));
                    add(rw(*n), Some(b), cm(-1.0, 0.0));
                    add(Some(b), rw(*p), cm(1.0, 0.0));
                    add(Some(b), rw(*n), cm(-1.0, 0.0));
                    add(Some(b), Some(b), cm(-r_ac, 0.0));
                }
                Kind::Comparator(c) => {
                    let vdd_pin = Self::volt(&self.x, c.vdd);
                    let vss_pin = Self::volt(&self.x, c.vss);
                    let (_, _, dv) =
                        crate::circuit::logic::resolve_rails(vdd_pin, vss_pin, c.rail_powered, c.vdd_nom, c.vss_nom);
                    let v_ref = if c.rail_powered { c.vss } else { 0 };
                    admit(c.inp, c.inm, cm(1.0 / c.rin.max(R_MIN), w * c.cin), &mut add);
                    admit(c.out, v_ref, cm(0.0, w * c.cout), &mut add);
                    let g_on = 1.0 / c.rout.max(R_MIN);
                    let gp = if dv <= 1e-6 || c.open_drain { c.g_off } else { c.s * g_on + c.g_off };
                    let gn = if dv <= 1e-6 { c.g_off } else { (1.0 - c.s) * g_on + c.g_off };
                    if c.rail_powered {
                        admit(c.out, c.vdd, cm(gp, 0.0), &mut add);
                        admit(c.out, c.vss, cm(gn, 0.0), &mut add);
                    } else {
                        admit(c.out, 0, cm(gp + gn, 0.0), &mut add);
                    }
                }
                Kind::Schmitt(s) => {
                    let vdd_pin = Self::volt(&self.x, s.vdd);
                    let vss_pin = Self::volt(&self.x, s.vss);
                    let (_, _, dv) =
                        crate::circuit::logic::resolve_rails(vdd_pin, vss_pin, s.rail_powered, s.vdd_nom, s.vss_nom);
                    let v_ref = if s.rail_powered { s.vss } else { 0 };
                    admit(s.in_pin, v_ref, cm(1.0 / s.rin.max(R_MIN), w * s.cin), &mut add);
                    admit(s.out, v_ref, cm(0.0, w * s.cout), &mut add);
                    let g_on = 1.0 / s.rout.max(R_MIN);
                    let gp = if dv <= 1e-6 { s.g_off } else { s.s * g_on + s.g_off };
                    let gn = if dv <= 1e-6 { s.g_off } else { (1.0 - s.s) * g_on + s.g_off };
                    if s.rail_powered {
                        admit(s.out, s.vdd, cm(gp, 0.0), &mut add);
                        admit(s.out, s.vss, cm(gn, 0.0), &mut add);
                    } else {
                        admit(s.out, 0, cm(gp + gn, 0.0), &mut add);
                    }
                }
                Kind::Gate(g) => {
                    let v_ref = if g.internal_rails { 0 } else { g.vss };
                    for k in 0..g.n_in.clamp(1, 4) {
                        admit(g.inputs[k], v_ref, cm(1.0 / g.rin.max(R_MIN), w * g.cin), &mut add);
                    }
                    admit(g.out, v_ref, cm(0.0, w * g.cout), &mut add);
                    let dv = if g.internal_rails {
                        g.vdd_nom - g.vss_nom
                    } else {
                        Self::volt(&self.x, g.vdd) - Self::volt(&self.x, g.vss)
                    };
                    let (gp, gn) = g.output_conductances(dv);
                    if !g.internal_rails {
                        admit(g.out, g.vdd, cm(gp, 0.0), &mut add);
                        admit(g.out, g.vss, cm(gn, 0.0), &mut add);
                    } else {
                        admit(g.out, 0, cm(gp + gn, 0.0), &mut add);
                    }
                }
                Kind::Clock(c) => admit(c.out, c.vss, cm(1.0 / c.rout.max(R_MIN), 0.0), &mut add),
                Kind::Pattern(p) => {
                    let g = 1.0 / p.rout.max(R_MIN);
                    for k in 0..p.width.min(8) {
                        if p.pins[k] != 0 {
                            admit(p.pins[k], p.vss, cm(g, 0.0), &mut add);
                        }
                    }
                }
                Kind::Adc(a) => {
                    admit(a.in_pin, a.vref_n, cm(1e-9, w * a.cin), &mut add);
                    if a.clk != 0 {
                        admit(a.clk, a.vref_n, cm(1e-9, 0.0), &mut add);
                    }
                    let g = 1.0 / a.rout.max(R_MIN);
                    for k in 0..a.bits as usize {
                        if a.bit_pins[k] != 0 {
                            admit(a.bit_pins[k], a.vref_n, cm(g, 0.0), &mut add);
                        }
                    }
                }
                Kind::Dac(d) => {
                    for k in 0..d.bits as usize {
                        if d.bit_pins[k] != 0 {
                            admit(d.bit_pins[k], d.vref_n, cm(1e-8, w * d.cin), &mut add);
                        }
                    }
                    admit(d.out, d.vref_n, cm(1.0 / d.rout.max(R_MIN), 0.0), &mut add);
                }
                Kind::Dff(d) => {
                    let v_ref = if d.internal_rails { 0 } else { d.vss };
                    for &pin in &[d.d, d.clk, d.rst, d.set] {
                        if pin != 0 {
                            admit(pin, v_ref, cm(1.0 / d.rin.max(R_MIN), w * d.cin), &mut add);
                        }
                    }
                    let dv = if d.internal_rails {
                        d.vdd_nom - d.vss_nom
                    } else {
                        Self::volt(&self.x, d.vdd) - Self::volt(&self.x, d.vss)
                    };
                    let g_on = 1.0 / d.rout.max(R_MIN);
                    for (&pin, &s) in [d.q, d.qn].iter().zip(&[d.s_q, 1.0 - d.s_q]) {
                        if pin != 0 {
                            admit(pin, v_ref, cm(0.0, w * d.cout), &mut add);
                            let (gp, gn) = if dv <= 1e-6 {
                                (d.g_off, d.g_off)
                            } else {
                                (s * g_on + d.g_off, (1.0 - s) * g_on + d.g_off)
                            };
                            if !d.internal_rails {
                                admit(pin, d.vdd, cm(gp, 0.0), &mut add);
                                admit(pin, d.vss, cm(gn, 0.0), &mut add);
                            } else {
                                admit(pin, 0, cm(gp + gn, 0.0), &mut add);
                            }
                        }
                    }
                }
                Kind::DLatch(l) => {
                    let v_ref = if l.internal_rails { 0 } else { l.vss };
                    for &pin in &[l.d, l.en, l.rst] {
                        if pin != 0 {
                            admit(pin, v_ref, cm(1.0 / l.rin.max(R_MIN), w * l.cin), &mut add);
                        }
                    }
                    let dv = if l.internal_rails {
                        l.vdd_nom - l.vss_nom
                    } else {
                        Self::volt(&self.x, l.vdd) - Self::volt(&self.x, l.vss)
                    };
                    let g_on = 1.0 / l.rout.max(R_MIN);
                    for (&pin, &s) in [l.q, l.qn].iter().zip(&[l.s_q, 1.0 - l.s_q]) {
                        if pin != 0 {
                            admit(pin, v_ref, cm(0.0, w * l.cout), &mut add);
                            let (gp, gn) = if dv <= 1e-6 {
                                (l.g_off, l.g_off)
                            } else {
                                (s * g_on + l.g_off, (1.0 - s) * g_on + l.g_off)
                            };
                            if !l.internal_rails {
                                admit(pin, l.vdd, cm(gp, 0.0), &mut add);
                                admit(pin, l.vss, cm(gn, 0.0), &mut add);
                            } else {
                                admit(pin, 0, cm(gp + gn, 0.0), &mut add);
                            }
                        }
                    }
                }
                // three-phase machines and thermal/mechanical coupling stubs are open in AC small-signal
                Kind::Pmsm(_)
                | Kind::Im(_)
                | Kind::Voltmeter(_)
                | Kind::Zprobe { .. }
                | Kind::LossSum { .. }
                | Kind::ConvHeat(_)
                | Kind::PiezoPort(_) => {}
            }
        }
        if let Some((p, q)) = inject {
            if let Some(r) = rw(p) {
                z[r] += cm(1.0, 0.0);
            }
            if let Some(r) = rw(q) {
                z[r] -= cm(1.0, 0.0);
            }
        }
        (trips, z)
    }

    /// Solves the DC adjoint system `J_MNA^T lambda = dj_dx` at the converged operating point `self.x`.
    /// For nonlinear devices (`Diode`, `Pv`, `Mosfet`, `Bjt`, `Shockley`, `OpAmp`, `SatInd`, `Solenoid`),
    /// refreshes their tangent conductance at `self.x` and ensures the `Mode::Dc` Jacobian is stamped and
    /// LU-factored before calling `CircuitMatrix::solve_transpose`.
    pub fn dc_adjoint(&mut self, dj_dx: &[f64]) -> Result<Vec<f64>, String> {
        if dj_dx.len() != self.n_unk {
            return Err(format!("dc_adjoint: dj_dx length {} != n_unk {}", dj_dx.len(), self.n_unk));
        }
        if self.n_unk == 0 {
            return Ok(vec![]);
        }
        if self.nonlinear {
            let nn = self.n_nodes;
            for e in self.elems.iter_mut() {
                let b = nn - 1 + e.br;
                match &mut e.kind {
                    Kind::Diode { a, k, is, nvt, vd, id } => {
                        let v = Self::volt(&self.x, *a) - Self::volt(&self.x, *k);
                        *vd = v;
                        *id = *is * ((v / *nvt).min(80.0).exp() - 1.0);
                    }
                    Kind::Pv(c) => {
                        let v = Self::volt(&self.x, c.p) - Self::volt(&self.x, c.n);
                        let (i, g) = c.current(v, c.i_op);
                        c.v0 = v;
                        c.i_op = i;
                        c.g_op = g;
                    }
                    Kind::Mosfet(m) => {
                        m.sync_voltages([
                            Self::volt(&self.x, m.nodes[0]),
                            Self::volt(&self.x, m.nodes[1]),
                            Self::volt(&self.x, m.nodes[2]),
                            Self::volt(&self.x, m.nodes[3]),
                        ]);
                    }
                    Kind::Bjt(bj) => {
                        let v = [
                            Self::volt(&self.x, bj.int_nodes[0]),
                            Self::volt(&self.x, bj.int_nodes[1]),
                            Self::volt(&self.x, bj.int_nodes[2]),
                        ];
                        bj.sync_voltages_intrinsic(v);
                    }
                    Kind::Shockley(s) => s.update_newton(Self::volt(&self.x, s.a) - Self::volt(&self.x, s.k), None),
                    Kind::OpAmp(o) => {
                        let vn = [
                            Self::volt(&self.x, o.inp),
                            Self::volt(&self.x, o.inm),
                            Self::volt(&self.x, o.out),
                            Self::volt(&self.x, o.vdd),
                            Self::volt(&self.x, o.vss),
                        ];
                        o.update_newton(vn, self.x.get(b).copied().unwrap_or(0.0));
                    }
                    Kind::SatInd(s) => s.update_newton(self.x.get(b).copied().unwrap_or(0.0)),
                    Kind::Solenoid(s) => s.update_newton(self.x.get(b).copied().unwrap_or(0.0), true),
                    _ => {}
                }
            }
        }
        let x_snap = self.x.clone();
        self.stamp(Mode::Dc, 0.0, &x_snap);
        self.mat.factor_tol(self.lu_tol)?;
        self.mat.solve_transpose(dj_dx)
    }

    /// Exact analytical DC parameter sensitivities `dJ / dp_k = lambda^T (dz/dp_k - dA/dp_k * x)`
    /// for resistors (`Kind::R`), inductor winding resistances (`Kind::Ind`), DC voltage sources (`Kind::V`),
    /// and DC current sources (`Kind::I`).
    pub fn dc_param_grads(&mut self, dj_dx: &[f64]) -> Result<CircuitGrads, String> {
        let lam = self.dc_adjoint(dj_dx)?;
        let nn = self.n_nodes;
        let v_at = |nd: Node| if nd == 0 { 0.0 } else { self.x[nd - 1] };
        let l_at = |nd: Node| if nd == 0 { 0.0 } else { lam[nd - 1] };
        let mut grads = CircuitGrads::default();
        for (ei, e) in self.elems.iter().enumerate() {
            let b = nn - 1 + e.br;
            match &e.kind {
                Kind::R { a, b: q, r, .. } => {
                    let g = if *r > R_MIN { (l_at(*a) - l_at(*q)) * (v_at(*a) - v_at(*q)) / (*r * *r) } else { 0.0 };
                    grads.elem_r.push((ei, g));
                }
                Kind::Ind(l) => {
                    for w in 0..l.nw {
                        let g = if l.r[w] > R_MIN { lam[b + w] * self.x[b + w] } else { 0.0 };
                        grads.elem_r.push((ei, g));
                    }
                }
                Kind::V(_) => grads.elem_v.push((ei, lam[b])),
                Kind::I(s) => grads.elem_i.push((ei, l_at(s.p) - l_at(s.n))),
                _ => {}
            }
        }
        Ok(grads)
    }

    /// Solves the AC small-signal system `Y x = z` and its unconjugated transpose adjoint `Y^T lambda = dj_dv^T`
    /// reusing a single [`ComplexCircuitMatrix`] factorization, returning `(x, lambda, grads)`.
    ///
    /// Convention: `dj_dv` is the Wirtinger derivative `∂J/∂x` of a real scalar objective `J(x, x*)`
    /// satisfying `δJ = 2 Re(Σ dj_dv[k] · δx[k])` (e.g., `conj(x[k]) / (2 |x[k]|)` for `J = |x[k]|`,
    /// or `0.5` for `J = Re(x[k])`). Parameter sensitivities are `dJ/dp_k = 2 Re[lambda^T (dz/dp_k - dY/dp_k · x)]`.
    pub fn ac_solve_with_adjoint(
        &self,
        f: f64,
        inject: Option<(Node, Node)>,
        dj_dv: &[Complex64],
    ) -> Result<(Vec<Complex64>, Vec<Complex64>, CircuitGrads), String> {
        if dj_dv.len() != self.n_unk {
            return Err(format!("ac_solve_with_adjoint: dj_dv length {} != n_unk {}", dj_dv.len(), self.n_unk));
        }
        if self.n_unk == 0 {
            return Ok((vec![], vec![], CircuitGrads::default()));
        }
        let (trips, z) = self.ac_assemble_triplets(f, inject);
        let mut cm = ComplexCircuitMatrix::with_threshold(self.n_unk, self.opts.sparse_threshold);
        for (r, c, v) in trips {
            cm.add(r, c, v);
        }
        cm.factor().map_err(|_| "the AC circuit equations are singular".to_string())?;
        let x = cm.solve(&z)?;
        let lam = cm.solve_transpose(dj_dv)?;

        let w = std::f64::consts::TAU * f;
        let zero = Complex64::new(0.0, 0.0);
        let nn = self.n_nodes;
        let v_at = |nd: Node| if nd == 0 { zero } else { x[nd - 1] };
        let l_at = |nd: Node| if nd == 0 { zero } else { lam[nd - 1] };
        let zero_src = inject.is_some();
        let mut grads = CircuitGrads::default();
        for (ei, e) in self.elems.iter().enumerate() {
            let b = nn - 1 + e.br;
            match &e.kind {
                Kind::R { a: p, b: q, r, .. } => {
                    let g = if *r > R_MIN {
                        2.0 * ((l_at(*p) - l_at(*q)) * (v_at(*p) - v_at(*q)) / (*r * *r)).re
                    } else {
                        0.0
                    };
                    grads.elem_r.push((ei, g));
                }
                Kind::C { a: p, b: q, .. } => {
                    let g = 2.0 * (-Complex64::new(0.0, w) * (l_at(*p) - l_at(*q)) * (v_at(*p) - v_at(*q))).re;
                    grads.elem_c.push((ei, g));
                }
                Kind::Ind(l) => {
                    for k in 0..l.nw {
                        let gr = if l.r[k] > R_MIN { 2.0 * (lam[b + k] * x[b + k]).re } else { 0.0 };
                        grads.elem_r.push((ei, gr));
                        let gl = 2.0 * (Complex64::new(0.0, w) * lam[b + k] * x[b + k]).re;
                        grads.elem_l.push((ei, gl));
                    }
                }
                Kind::V(s) => {
                    if zero_src {
                        grads.elem_v.push((ei, 0.0));
                    } else {
                        let unit = Complex64::from_polar(1.0, s.ac_phase.to_radians());
                        grads.elem_v.push((ei, 2.0 * (lam[b] * unit).re));
                    }
                }
                Kind::I(s) => {
                    if zero_src {
                        grads.elem_i.push((ei, 0.0));
                    } else {
                        let unit = Complex64::from_polar(1.0, s.ac_phase.to_radians());
                        grads.elem_i.push((ei, 2.0 * ((l_at(s.p) - l_at(s.n)) * unit).re));
                    }
                }
                _ => {}
            }
        }
        Ok((x, lam, grads))
    }

    /// Complex value of an element's channels in an AC solution: (label, unit, value).
    pub fn ac_emit(&self, e: &Elem, xs: &[Complex64], f: f64, mut out: impl FnMut(&str, &str, Complex64)) {
        let nn = self.n_nodes;
        let w = std::f64::consts::TAU * f;
        let v = |n: Node| if n == 0 { Complex64::new(0.0, 0.0) } else { xs[n - 1] };
        let br = nn - 1 + e.br;
        match &e.kind {
            Kind::R { a, b, r, .. } => {
                let vv = v(*a) - v(*b);
                out("voltage", "V", vv);
                out("current", "A", vv / r.max(R_MIN));
            }
            Kind::C { a, b, c, .. } => {
                let vv = v(*a) - v(*b);
                out("voltage", "V", vv);
                out("current", "A", vv * Complex64::new(0.0, w * c));
            }
            Kind::Ind(l) => {
                out("current", "A", xs[br]);
                out("voltage", "V", v(l.p[0]) - v(l.n[0]));
                if l.nw > 1 {
                    out("current 2", "A", xs[br + 1]);
                    out("voltage 2", "V", v(l.p[1]) - v(l.n[1]));
                }
            }
            Kind::V(s) => {
                out("voltage", "V", v(s.p) - v(s.n));
                out("current", "A", -xs[br]);
            }
            Kind::I(s) => {
                out("voltage", "V", v(s.p) - v(s.n));
                out("current", "A", Complex64::from_polar(s.ac_mag, s.ac_phase.to_radians()));
            }
            Kind::Voltmeter(m) => out("voltage", "V", v(m.p) - v(m.n)),
            Kind::Ammeter(_) => out("current", "A", xs[br]),
            Kind::Vcvs { p, n, .. } => {
                out("voltage", "V", v(*p) - v(*n));
                out("current", "A", -xs[br]);
            }
            Kind::Ccvs { p, n, .. } => {
                out("voltage", "V", v(*p) - v(*n));
                out("current", "A", -xs[br + 1]);
            }
            Kind::Vccs { p, n, cp, cn, gm } => {
                out("voltage", "V", v(*p) - v(*n));
                out("current", "A", (v(*cp) - v(*cn)) * *gm);
            }
            Kind::Cccs { p, n, beta, .. } => {
                out("voltage", "V", v(*p) - v(*n));
                out("current", "A", xs[br] * *beta);
            }
            Kind::Xfmr { p1, n1, p2, n2, .. } => {
                out("primary voltage", "V", v(*p1) - v(*n1));
                out("secondary voltage", "V", v(*p2) - v(*n2));
                out("primary current", "A", xs[br]);
            }
            // Shockley diode: small-signal conductance at the operating point
            Kind::Diode { a, k, is, nvt, vd, .. } => {
                let vv = v(*a) - v(*k);
                out("voltage", "V", vv);
                out("current", "A", vv * (is / nvt * (vd / nvt).min(80.0).exp() + GMIN));
            }
            Kind::Sw(s) => {
                let vds = v(s.d) - v(s.s);
                let i_ds = vds * s.ac_conductance();
                if s.spec.kind == SwitchKind::Diode {
                    // d = cathode, s = anode: anode -> cathode like the Shockley diode
                    out("voltage", "V", -vds);
                    out("current", "A", -i_ds);
                } else {
                    out("voltage Vds", "V", vds);
                    out("current", "A", i_ds);
                }
            }
            Kind::AvgLeg { dcp, dcn, out: o, duty, .. } => {
                out("duty", "-", Complex64::new(*duty, 0.0));
                out("output voltage", "V", v(*o) - v(*dcn));
                out("output current", "A", -xs[br]);
                out("DC link voltage", "V", v(*dcp) - v(*dcn));
            }
            Kind::Pv(c) => {
                // current out of the + terminal: I = −g·V for the small-signal conductance g = −dI/dV
                let vv = v(c.p) - v(c.n);
                out("voltage", "V", vv);
                out("current", "A", -vv * (-c.g_op).max(0.0));
            }
            Kind::Dcm(m) => {
                out("current", "A", xs[br]);
                out("voltage", "V", v(m.p) - v(m.n));
            }
            Kind::Batt(b) => {
                out("current", "A", -xs[br]);
                out("voltage", "V", v(b.p) - v(b.n));
            }
            Kind::P2dCell(c) => {
                out("current", "A", -xs[br]);
                out("voltage", "V", v(c.p) - v(c.n));
            }
            Kind::FuelCell(fc) => {
                out("current", "A", if fc.solver.is_electrolyzer() { xs[br] } else { -xs[br] });
                out("voltage", "V", v(fc.p) - v(fc.n));
            }
            Kind::Tec(m) => {
                out("current", "A", xs[br]);
                out("voltage", "V", v(m.p) - v(m.n));
            }
            Kind::Mosfet(m) => {
                let vd = v(m.nodes[0]);
                let vg = v(m.nodes[1]);
                let vs = v(m.nodes[2]);
                let vb = v(m.nodes[3]);
                let y = m.ac_admittance(w);
                let id = y[0][0] * vd + y[0][1] * vg + y[0][2] * vs + y[0][3] * vb;
                if m.params.is_pmos {
                    out("Vsd", "V", vs - vd);
                    out("Isd", "A", -id);
                } else {
                    out("Vds", "V", vd - vs);
                    out("Ids", "A", id);
                }
            }
            Kind::Bjt(bj) => {
                let y = bj.ac_admittance_intrinsic(w);
                let vc = v(bj.int_nodes[0]);
                let vb = v(bj.int_nodes[1]);
                let ve = v(bj.int_nodes[2]);
                let ic = y[0][0] * vc + y[0][1] * vb + y[0][2] * ve;
                let ib = y[1][0] * vc + y[1][1] * vb + y[1][2] * ve;
                if bj.params.is_pnp {
                    out("Vec", "V", v(bj.nodes[2]) - v(bj.nodes[0]));
                    out("Ic", "A", ic);
                    out("Ib", "A", ib);
                } else {
                    out("Vce", "V", v(bj.nodes[0]) - v(bj.nodes[2]));
                    out("Ic", "A", ic);
                    out("Ib", "A", ib);
                }
            }
            Kind::Shockley(s) => {
                let vv = v(s.a) - v(s.k);
                out("voltage", "V", vv);
                out("current", "A", vv * s.ac_admittance(w));
            }
            Kind::OpAmp(o) => {
                out("vout", "V", v(o.out));
                out("vid", "V", v(o.inp) - v(o.inm));
            }
            Kind::SatInd(s) => {
                out("current", "A", xs[br]);
                out("voltage", "V", v(s.p) - v(s.n));
            }
            Kind::Solenoid(s) => {
                out("current", "A", xs[br]);
                out("voltage", "V", v(s.p) - v(s.n));
            }
            Kind::MagPort { p, n, .. } => {
                out("current", "A", xs[br]);
                out("voltage", "V", v(*p) - v(*n));
            }
            _ => {}
        }
    }
}
