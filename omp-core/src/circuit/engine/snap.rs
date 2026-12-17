use super::{Kind, PmsmLutSnap, Sw};
use crate::circuit::control::{Controller, Leg};
use crate::circuit::logic::{
    AdcModel, ComparatorModel, DLatchModel, DacModel, DffModel, LogicGateModel, OpAmpModel, SchmittModel,
};
use crate::circuit::machines::{Dcm, Im, Mech, Pmsm};
use crate::circuit::semi::{BjtState, EkvmosState, SatInductorState, ShockleyState, SolenoidEval, SolenoidState};
use crate::circuit::thermal::Heat;
use crate::model::FnSpec;

/// Dynamic scalar state of [`Sw`] for zero-allocation step rollback (omits immutable `SwitchSpec`).
#[derive(Clone, Copy)]
pub(super) struct SwDyn {
    gate_on: bool,
    tr_on: bool,
    d_on: bool,
    prev_gate_on: bool,
    prev_d_on: bool,
    tj: f64,
    tj_max: f64,
    foster: [f64; 3],
    t_case: f64,
    e_step: f64,
    r_on: f64,
    v_ce0: f64,
    r_ce: f64,
    vf: f64,
    rd: f64,
    v_ds: f64,
    i_tr: f64,
    i_d: f64,
    v_ds_prev: f64,
    i_tr_prev: f64,
    i_d_prev: f64,
    p_cond: f64,
    e_on: f64,
    e_off: f64,
    e_rr: f64,
    e_cond: f64,
    v_peak: f64,
    i_peak: f64,
    n_unsettled: u64,
}

impl SwDyn {
    #[inline]
    pub(super) fn from_sw(s: &Sw) -> Self {
        Self {
            gate_on: s.gate_on,
            tr_on: s.tr_on,
            d_on: s.d_on,
            prev_gate_on: s.prev_gate_on,
            prev_d_on: s.prev_d_on,
            tj: s.tj,
            tj_max: s.tj_max,
            foster: s.foster,
            t_case: s.t_case,
            e_step: s.e_step,
            r_on: s.r_on,
            v_ce0: s.v_ce0,
            r_ce: s.r_ce,
            vf: s.vf,
            rd: s.rd,
            v_ds: s.v_ds,
            i_tr: s.i_tr,
            i_d: s.i_d,
            v_ds_prev: s.v_ds_prev,
            i_tr_prev: s.i_tr_prev,
            i_d_prev: s.i_d_prev,
            p_cond: s.p_cond,
            e_on: s.e_on,
            e_off: s.e_off,
            e_rr: s.e_rr,
            e_cond: s.e_cond,
            v_peak: s.v_peak,
            i_peak: s.i_peak,
            n_unsettled: s.n_unsettled,
        }
    }

    #[inline]
    pub(super) fn restore_to(&self, s: &mut Sw) {
        s.gate_on = self.gate_on;
        s.tr_on = self.tr_on;
        s.d_on = self.d_on;
        s.prev_gate_on = self.prev_gate_on;
        s.prev_d_on = self.prev_d_on;
        s.tj = self.tj;
        s.tj_max = self.tj_max;
        s.foster = self.foster;
        s.t_case = self.t_case;
        s.e_step = self.e_step;
        s.r_on = self.r_on;
        s.v_ce0 = self.v_ce0;
        s.r_ce = self.r_ce;
        s.vf = self.vf;
        s.rd = self.rd;
        s.v_ds = self.v_ds;
        s.i_tr = self.i_tr;
        s.i_d = self.i_d;
        s.v_ds_prev = self.v_ds_prev;
        s.i_tr_prev = self.i_tr_prev;
        s.i_d_prev = self.i_d_prev;
        s.p_cond = self.p_cond;
        s.e_on = self.e_on;
        s.e_off = self.e_off;
        s.e_rr = self.e_rr;
        s.e_cond = self.e_cond;
        s.v_peak = self.v_peak;
        s.i_peak = self.i_peak;
        s.n_unsettled = self.n_unsettled;
    }
}

/// Dynamic scalar state of [`Mech`] (omits immutable `load: FnSpec`).
#[derive(Clone, Copy)]
struct MechDyn {
    omega: f64,
    theta: f64,
    alpha: f64,
    ext_w0: f64,
    ext_acc: f64,
    ext_t0: f64,
    t_int: f64,
    te: f64,
}

impl MechDyn {
    #[inline]
    pub(super) fn from_mech(m: &Mech) -> Self {
        Self {
            omega: m.omega,
            theta: m.theta,
            alpha: m.alpha,
            ext_w0: m.ext_w0,
            ext_acc: m.ext_acc,
            ext_t0: m.ext_t0,
            t_int: m.t_int,
            te: m.te,
        }
    }

    #[inline]
    pub(super) fn restore_to(&self, m: &mut Mech) {
        m.omega = self.omega;
        m.theta = self.theta;
        m.alpha = self.alpha;
        m.ext_w0 = self.ext_w0;
        m.ext_acc = self.ext_acc;
        m.ext_t0 = self.ext_t0;
        m.t_int = self.t_int;
        m.te = self.te;
    }
}

/// Dynamic scalar state of [`Dcm`] (omits immutable `mech.load: FnSpec` and `bl_fn`).
#[derive(Clone, Copy)]
pub(super) struct DcmDyn {
    ra: f64,
    heat: Option<Heat>,
    k: f64,
    mech: MechDyn,
    i: f64,
    i_m: f64,
    vl: f64,
    te: f64,
    v: f64,
    p_el: f64,
    p_cu: f64,
    e_el: f64,
    p_el_prev: f64,
    rad_vl: f64,
    f_rad_mean: f64,
    p_rad: f64,
}

impl DcmDyn {
    #[inline]
    pub(super) fn from_dcm(m: &Dcm) -> Self {
        Self {
            ra: m.ra,
            heat: m.heat,
            k: m.k,
            mech: MechDyn::from_mech(&m.mech),
            i: m.i,
            i_m: m.i_m,
            vl: m.vl,
            te: m.te,
            v: m.v,
            p_el: m.p_el,
            p_cu: m.p_cu,
            e_el: m.e_el,
            p_el_prev: m.p_el_prev,
            rad_vl: m.rad_vl,
            f_rad_mean: m.f_rad_mean,
            p_rad: m.p_rad,
        }
    }

    #[inline]
    pub(super) fn restore_to(&self, m: &mut Dcm) {
        m.ra = self.ra;
        m.heat = self.heat;
        m.k = self.k;
        self.mech.restore_to(&mut m.mech);
        m.i = self.i;
        m.i_m = self.i_m;
        m.vl = self.vl;
        m.te = self.te;
        m.v = self.v;
        m.p_el = self.p_el;
        m.p_cu = self.p_cu;
        m.e_el = self.e_el;
        m.p_el_prev = self.p_el_prev;
        m.rad_vl = self.rad_vl;
        m.f_rad_mean = self.f_rad_mean;
        m.p_rad = self.p_rad;
    }
}

/// Dynamic state of [`crate::circuit::cells::Batt`] (omits immutable `ocv: FnSpec` and `Rc` definitions).
pub(super) struct BattDyn {
    q: f64,
    soc: f64,
    r0: f64,
    temp_r_factor: f64,
    aging_r_scale: f64,
    rc_rv: Vec<(f64, f64)>,
    i: f64,
    v: f64,
    p_heat: f64,
    e_heat: f64,
    ah: f64,
    e_out: f64,
    heat: Option<Heat>,
}

impl BattDyn {
    pub(super) fn from_batt(b: &crate::circuit::cells::Batt) -> Self {
        Self {
            q: b.q,
            soc: b.soc,
            r0: b.r0,
            temp_r_factor: b.temp_r_factor,
            aging_r_scale: b.aging_r_scale,
            rc_rv: b.rc.iter().map(|k| (k.r, k.v)).collect(),
            i: b.i,
            v: b.v,
            p_heat: b.p_heat,
            e_heat: b.e_heat,
            ah: b.ah,
            e_out: b.e_out,
            heat: b.heat,
        }
    }

    #[inline]
    pub(super) fn capture(&mut self, b: &crate::circuit::cells::Batt) {
        self.q = b.q;
        self.soc = b.soc;
        self.r0 = b.r0;
        self.temp_r_factor = b.temp_r_factor;
        self.aging_r_scale = b.aging_r_scale;
        self.rc_rv.clear();
        self.rc_rv.extend(b.rc.iter().map(|k| (k.r, k.v)));
        self.i = b.i;
        self.v = b.v;
        self.p_heat = b.p_heat;
        self.e_heat = b.e_heat;
        self.ah = b.ah;
        self.e_out = b.e_out;
        self.heat = b.heat;
    }

    #[inline]
    pub(super) fn restore_to(&self, b: &mut crate::circuit::cells::Batt) {
        b.q = self.q;
        b.soc = self.soc;
        b.r0 = self.r0;
        b.temp_r_factor = self.temp_r_factor;
        b.aging_r_scale = self.aging_r_scale;
        for (k, &(r, v)) in b.rc.iter_mut().zip(&self.rc_rv) {
            k.r = r;
            k.v = v;
        }
        b.i = self.i;
        b.v = self.v;
        b.p_heat = self.p_heat;
        b.e_heat = self.e_heat;
        b.ah = self.ah;
        b.e_out = self.e_out;
        b.heat = self.heat;
    }
}

/// Dynamic scalar state of [`crate::circuit::cells::Tec`].
#[derive(Clone, Copy)]
pub(super) struct TecDyn {
    t_h: f64,
    t_c: f64,
    i: f64,
    v: f64,
    q_c: f64,
    q_h: f64,
    e_h: f64,
    e_c: f64,
    e_el: f64,
}

impl TecDyn {
    #[inline]
    pub(super) fn from_tec(m: &crate::circuit::cells::Tec) -> Self {
        Self { t_h: m.t_h, t_c: m.t_c, i: m.i, v: m.v, q_c: m.q_c, q_h: m.q_h, e_h: m.e_h, e_c: m.e_c, e_el: m.e_el }
    }

    #[inline]
    pub(super) fn restore_to(&self, m: &mut crate::circuit::cells::Tec) {
        m.t_h = self.t_h;
        m.t_c = self.t_c;
        m.i = self.i;
        m.v = self.v;
        m.q_c = self.q_c;
        m.q_h = self.q_h;
        m.e_h = self.e_h;
        m.e_c = self.e_c;
        m.e_el = self.e_el;
    }
}

/// Dynamic scalar state of [`crate::circuit::cells::Pv`] (omits immutable `irr: FnSpec`).
#[derive(Clone, Copy)]
pub(super) struct PvDyn {
    g: f64,
    t_cell: f64,
    heat: Option<Heat>,
    iph: f64,
    i0: f64,
    a: f64,
    v0: f64,
    i_op: f64,
    g_op: f64,
    v: f64,
    i: f64,
    e: f64,
}

impl PvDyn {
    #[inline]
    pub(super) fn from_pv(c: &crate::circuit::cells::Pv) -> Self {
        Self {
            g: c.g,
            t_cell: c.t_cell,
            heat: c.heat,
            iph: c.iph,
            i0: c.i0,
            a: c.a,
            v0: c.v0,
            i_op: c.i_op,
            g_op: c.g_op,
            v: c.v,
            i: c.i,
            e: c.e,
        }
    }

    #[inline]
    pub(super) fn restore_to(&self, c: &mut crate::circuit::cells::Pv) {
        c.g = self.g;
        c.t_cell = self.t_cell;
        c.heat = self.heat;
        c.iph = self.iph;
        c.i0 = self.i0;
        c.a = self.a;
        c.v0 = self.v0;
        c.i_op = self.i_op;
        c.g_op = self.g_op;
        c.v = self.v;
        c.i = self.i;
        c.e = self.e;
    }
}

/// Dynamic scalar state of [`SatInductorState`] (omits immutable `BhCurve`/`PchipSpline` tables).
#[derive(Clone, Copy)]
pub(super) struct SatIndDyn {
    r: f64,
    heat: Option<Heat>,
    i_op: f64,
    psi_op: f64,
    ld_op: f64,
    b_op: f64,
    psi0: f64,
    psim: f64,
    vl0: f64,
    i0: f64,
    b0: f64,
    p_cu: f64,
    p_core: f64,
    e_cu: f64,
    e_core: f64,
}

impl SatIndDyn {
    #[inline]
    pub(super) fn from_sat(s: &SatInductorState) -> Self {
        Self {
            r: s.r,
            heat: s.heat,
            i_op: s.i_op,
            psi_op: s.psi_op,
            ld_op: s.ld_op,
            b_op: s.b_op,
            psi0: s.psi0,
            psim: s.psim,
            vl0: s.vl0,
            i0: s.i0,
            b0: s.b0,
            p_cu: s.p_cu,
            p_core: s.p_core,
            e_cu: s.e_cu,
            e_core: s.e_core,
        }
    }

    #[inline]
    pub(super) fn restore_to(&self, s: &mut SatInductorState) {
        s.r = self.r;
        s.heat = self.heat;
        s.i_op = self.i_op;
        s.psi_op = self.psi_op;
        s.ld_op = self.ld_op;
        s.b_op = self.b_op;
        s.psi0 = self.psi0;
        s.psim = self.psim;
        s.vl0 = self.vl0;
        s.i0 = self.i0;
        s.b0 = self.b0;
        s.p_cu = self.p_cu;
        s.p_core = self.p_core;
        s.e_cu = self.e_cu;
        s.e_core = self.e_core;
    }
}

/// Dynamic scalar state of [`SolenoidState`] (omits immutable `Lut2d` and `FnSpec` tables).
#[derive(Clone, Copy)]
pub(super) struct SolenoidDyn {
    r: f64,
    heat: Option<Heat>,
    mech: MechDyn,
    xm: f64,
    vm: f64,
    x_stage: f64,
    i_op: f64,
    eval: SolenoidEval,
    psi0: f64,
    psim: f64,
    vl0: f64,
    i0: f64,
    f_em0: f64,
    p_cu: f64,
    e_cu: f64,
    x_out_warned: bool,
}

impl SolenoidDyn {
    #[inline]
    pub(super) fn from_sol(s: &SolenoidState) -> Self {
        Self {
            r: s.r,
            heat: s.heat,
            mech: MechDyn::from_mech(&s.mech),
            xm: s.xm,
            vm: s.vm,
            x_stage: s.x_stage,
            i_op: s.i_op,
            eval: s.eval,
            psi0: s.psi0,
            psim: s.psim,
            vl0: s.vl0,
            i0: s.i0,
            f_em0: s.f_em0,
            p_cu: s.p_cu,
            e_cu: s.e_cu,
            x_out_warned: s.x_out_warned,
        }
    }

    #[inline]
    pub(super) fn restore_to(&self, s: &mut SolenoidState) {
        s.r = self.r;
        s.heat = self.heat;
        self.mech.restore_to(&mut s.mech);
        s.xm = self.xm;
        s.vm = self.vm;
        s.x_stage = self.x_stage;
        s.i_op = self.i_op;
        s.eval = self.eval;
        s.psi0 = self.psi0;
        s.psim = self.psim;
        s.vl0 = self.vl0;
        s.i0 = self.i0;
        s.f_em0 = self.f_em0;
        s.p_cu = self.p_cu;
        s.e_cu = self.e_cu;
        s.x_out_warned = self.x_out_warned;
    }
}

/// Compact per-element dynamic snapshot updated in-place across circuit substeps without
/// deep-cloning immutable heap structures (`Waveform`/`FnSpec`, `BhCurve`, `Lut2d`, `LossSum`,
/// `PatternGen`, `SwitchSpec`, etc.).
pub(super) enum ElemDynState {
    None,
    R { r: f64, heat: Option<Heat> },
    C { v0: f64, vm: f64, i0: f64, i: f64, heat: Option<Heat> },
    Ind { r: [f64; 2], i0: [f64; 2], im: [f64; 2], vl0: [f64; 2], heat: Option<Heat> },
    Src { last: f64, e_del: f64, p_prev: f64 },
    Diode { vd: f64, id: f64 },
    Sw(Box<SwDyn>),
    AvgLeg { duty: f64, r_on: f64 },
    Pmsm(Box<Pmsm>),
    Im(Box<Im>),
    Dcm(Box<DcmDyn>),
    Meter { acc: f64, acc2: f64, e: f64, val: f64, pw: f64 },
    LossSum { e_sw_prev: f64, e_sw_pool: f64, g_sw: f64, p_sw_prev: f64 },
    Batt(Box<BattDyn>),
    P2dCell(Box<super::super::cells::LiveP2dCell>),
    FuelCell(Box<super::super::cells::LiveFuelCell>),
    Tec(Box<TecDyn>),
    Pv(Box<PvDyn>),
    Mosfet(Box<EkvmosState>),
    Bjt(Box<BjtState>),
    Shockley(Box<ShockleyState>),
    OpAmp(Box<OpAmpModel>),
    Comparator(Box<ComparatorModel>),
    Schmitt(Box<SchmittModel>),
    Gate(Box<LogicGateModel>),
    Dff(Box<DffModel>),
    DLatch(Box<DLatchModel>),
    Adc(Box<AdcModel>),
    Dac(Box<DacModel>),
    SatInd(Box<SatIndDyn>),
    Solenoid(Box<SolenoidDyn>),
    MagPort { r_th: f64, v_th: f64, i: f64, v: f64 },
    ConvHeat {
        g_loss: f64,
        p_cond: f64,
        p_sw: f64,
        e_cond: f64,
        e_sw_acc: f64,
        p_cond_prev: f64,
        p_sw_prev: f64,
        heat: Heat,
    },
    PiezoPort { v_bar_prev: f64, v_int: f64, v_prev: f64, h: f64 },
}

impl ElemDynState {
    pub(super) fn from_kind(kind: &mut Kind) -> Self {
        match kind {
            Kind::R { r, heat, .. } => Self::R { r: *r, heat: *heat },
            Kind::C { v0, vm, i0, i, heat, .. } => Self::C { v0: *v0, vm: *vm, i0: *i0, i: *i, heat: *heat },
            Kind::Ind(l) => Self::Ind { r: l.r, i0: l.i0, im: l.im, vl0: l.vl0, heat: l.heat },
            Kind::V(s) | Kind::I(s) => Self::Src { last: s.last, e_del: s.e_del, p_prev: s.p_prev },
            Kind::Vcvs { .. }
            | Kind::Vccs { .. }
            | Kind::Ccvs { .. }
            | Kind::Cccs { .. }
            | Kind::Xfmr { .. }
            | Kind::Zprobe { .. }
            | Kind::Clock(_)
            | Kind::Pattern(_) => Self::None,
            Kind::LossSum { e_sw_prev, e_sw_pool, g_sw, p_sw_prev, .. } => {
                Self::LossSum { e_sw_prev: *e_sw_prev, e_sw_pool: *e_sw_pool, g_sw: *g_sw, p_sw_prev: *p_sw_prev }
            }
            Kind::Diode { vd, id, .. } => Self::Diode { vd: *vd, id: *id },
            Kind::Sw(s) => Self::Sw(Box::new(SwDyn::from_sw(s))),
            Kind::AvgLeg { duty, r_on, .. } => Self::AvgLeg { duty: *duty, r_on: *r_on },
            Kind::Pmsm(m) => {
                let saved_load = std::mem::replace(&mut m.mech.load, FnSpec::Const { v: 0.0 });
                let snap = Box::new(m.clone());
                m.mech.load = saved_load;
                Self::Pmsm(snap)
            }
            Kind::Im(m) => {
                let saved_load = std::mem::replace(&mut m.mech.load, FnSpec::Const { v: 0.0 });
                let snap = Box::new(m.clone());
                m.mech.load = saved_load;
                Self::Im(snap)
            }
            Kind::Dcm(m) => Self::Dcm(Box::new(DcmDyn::from_dcm(m))),
            Kind::Voltmeter(m) | Kind::Ammeter(m) => {
                Self::Meter { acc: m.acc, acc2: m.acc2, e: m.e, val: m.val, pw: m.pw }
            }
            Kind::Batt(b) => Self::Batt(Box::new(BattDyn::from_batt(b))),
            Kind::P2dCell(c) => Self::P2dCell(c.clone()),
            Kind::FuelCell(fc) => Self::FuelCell(fc.clone()),
            Kind::Tec(t) => Self::Tec(Box::new(TecDyn::from_tec(t))),
            Kind::Pv(c) => Self::Pv(Box::new(PvDyn::from_pv(c))),
            Kind::Mosfet(m) => Self::Mosfet(Box::new(m.clone())),
            Kind::Bjt(b) => Self::Bjt(Box::new(b.clone())),
            Kind::Shockley(s) => Self::Shockley(Box::new(s.clone())),
            Kind::OpAmp(o) => Self::OpAmp(Box::new(o.clone())),
            Kind::Comparator(c) => Self::Comparator(Box::new(c.clone())),
            Kind::Schmitt(s) => Self::Schmitt(Box::new(s.clone())),
            Kind::Gate(g) => Self::Gate(Box::new(g.clone())),
            Kind::Dff(d) => Self::Dff(Box::new(d.clone())),
            Kind::DLatch(l) => Self::DLatch(Box::new(l.clone())),
            Kind::Adc(a) => Self::Adc(Box::new(a.clone())),
            Kind::Dac(d) => Self::Dac(Box::new(d.clone())),
            Kind::SatInd(s) => Self::SatInd(Box::new(SatIndDyn::from_sat(s))),
            Kind::Solenoid(s) => Self::Solenoid(Box::new(SolenoidDyn::from_sol(s))),
            Kind::MagPort { r_th, v_th, i, v, .. } => Self::MagPort { r_th: *r_th, v_th: *v_th, i: *i, v: *v },
            Kind::ConvHeat(ch) => Self::ConvHeat {
                g_loss: ch.g_loss,
                p_cond: ch.p_cond,
                p_sw: ch.p_sw,
                e_cond: ch.e_cond,
                e_sw_acc: ch.e_sw_acc,
                p_cond_prev: ch.p_cond_prev,
                p_sw_prev: ch.p_sw_prev,
                heat: ch.heat,
            },
            Kind::PiezoPort(mp) => {
                Self::PiezoPort { v_bar_prev: mp.v_bar_prev, v_int: mp.v_int, v_prev: mp.v_prev, h: mp.h }
            }
        }
    }

    #[inline]
    pub(super) fn capture(&mut self, kind: &mut Kind) {
        match (self, kind) {
            (
                Self::None,
                Kind::Vcvs { .. }
                | Kind::Vccs { .. }
                | Kind::Ccvs { .. }
                | Kind::Cccs { .. }
                | Kind::Xfmr { .. }
                | Kind::Zprobe { .. }
                | Kind::Clock(_)
                | Kind::Pattern(_),
            ) => {}
            (
                Self::LossSum { e_sw_prev: dp, e_sw_pool: dl, g_sw: dg, p_sw_prev: dpp },
                Kind::LossSum { e_sw_prev, e_sw_pool, g_sw, p_sw_prev, .. },
            ) => {
                *dp = *e_sw_prev;
                *dl = *e_sw_pool;
                *dg = *g_sw;
                *dpp = *p_sw_prev;
            }
            (Self::R { r: dr, heat: dh }, Kind::R { r, heat, .. }) => {
                *dr = *r;
                *dh = *heat;
            }
            (Self::C { v0: dv0, vm: dvm, i0: di0, i: di, heat: dh }, Kind::C { v0, vm, i0, i, heat, .. }) => {
                *dv0 = *v0;
                *dvm = *vm;
                *di0 = *i0;
                *di = *i;
                *dh = *heat;
            }
            (Self::Ind { r: dr, i0: di0, im: dim, vl0: dvl0, heat: dh }, Kind::Ind(l)) => {
                *dr = l.r;
                *di0 = l.i0;
                *dim = l.im;
                *dvl0 = l.vl0;
                *dh = l.heat;
            }
            (Self::Src { last, e_del, p_prev }, Kind::V(s) | Kind::I(s)) => {
                *last = s.last;
                *e_del = s.e_del;
                *p_prev = s.p_prev;
            }
            (Self::Diode { vd: dvd, id: did }, Kind::Diode { vd, id, .. }) => {
                *dvd = *vd;
                *did = *id;
            }
            (Self::Sw(dst), Kind::Sw(s)) => **dst = SwDyn::from_sw(s),
            (Self::AvgLeg { duty: dd, r_on: dr }, Kind::AvgLeg { duty, r_on, .. }) => {
                *dd = *duty;
                *dr = *r_on;
            }
            (Self::Pmsm(dst), Kind::Pmsm(m)) => {
                let saved_load = std::mem::replace(&mut m.mech.load, FnSpec::Const { v: 0.0 });
                dst.as_mut().clone_from(m);
                m.mech.load = saved_load;
            }
            (Self::Im(dst), Kind::Im(m)) => {
                let saved_load = std::mem::replace(&mut m.mech.load, FnSpec::Const { v: 0.0 });
                dst.as_mut().clone_from(m);
                m.mech.load = saved_load;
            }
            (Self::Dcm(dst), Kind::Dcm(m)) => **dst = DcmDyn::from_dcm(m),
            (Self::Meter { acc, acc2, e, val, pw }, Kind::Voltmeter(m) | Kind::Ammeter(m)) => {
                *acc = m.acc;
                *acc2 = m.acc2;
                *e = m.e;
                *val = m.val;
                *pw = m.pw;
            }
            (Self::Batt(dst), Kind::Batt(b)) => dst.capture(b),
            (Self::P2dCell(dst), Kind::P2dCell(c)) => **dst = (**c).clone(),
            (Self::FuelCell(dst), Kind::FuelCell(fc)) => **dst = (**fc).clone(),
            (Self::Tec(dst), Kind::Tec(t)) => **dst = TecDyn::from_tec(t),
            (Self::Pv(dst), Kind::Pv(c)) => **dst = PvDyn::from_pv(c),
            (Self::Mosfet(dst), Kind::Mosfet(m)) => **dst = m.clone(),
            (Self::Bjt(dst), Kind::Bjt(b)) => **dst = b.clone(),
            (Self::Shockley(dst), Kind::Shockley(s)) => **dst = s.clone(),
            (Self::OpAmp(dst), Kind::OpAmp(o)) => **dst = o.clone(),
            (Self::Comparator(dst), Kind::Comparator(c)) => **dst = c.clone(),
            (Self::Schmitt(dst), Kind::Schmitt(s)) => **dst = s.clone(),
            (Self::Gate(dst), Kind::Gate(g)) => **dst = g.clone(),
            (Self::Dff(dst), Kind::Dff(d)) => **dst = d.clone(),
            (Self::DLatch(dst), Kind::DLatch(l)) => **dst = l.clone(),
            (Self::Adc(dst), Kind::Adc(a)) => **dst = a.clone(),
            (Self::Dac(dst), Kind::Dac(d)) => **dst = d.clone(),
            (Self::SatInd(dst), Kind::SatInd(s)) => **dst = SatIndDyn::from_sat(s),
            (Self::Solenoid(dst), Kind::Solenoid(s)) => **dst = SolenoidDyn::from_sol(s),
            (Self::MagPort { r_th: dr, v_th: dv, i: di, v: dvv }, Kind::MagPort { r_th, v_th, i, v, .. }) => {
                *dr = *r_th;
                *dv = *v_th;
                *di = *i;
                *dvv = *v;
            }
            (
                Self::ConvHeat {
                    g_loss: dg,
                    p_cond: dpc,
                    p_sw: dps,
                    e_cond: dec,
                    e_sw_acc: des,
                    p_cond_prev: dpcp,
                    p_sw_prev: dpsp,
                    heat: dh,
                },
                Kind::ConvHeat(ch),
            ) => {
                *dg = ch.g_loss;
                *dpc = ch.p_cond;
                *dps = ch.p_sw;
                *dec = ch.e_cond;
                *des = ch.e_sw_acc;
                *dpcp = ch.p_cond_prev;
                *dpsp = ch.p_sw_prev;
                *dh = ch.heat;
            }
            (Self::PiezoPort { v_bar_prev: dvbp, v_int: dvi, v_prev: dvp, h: dh }, Kind::PiezoPort(mp)) => {
                *dvbp = mp.v_bar_prev;
                *dvi = mp.v_int;
                *dvp = mp.v_prev;
                *dh = mp.h;
            }
            (slot, k) => *slot = Self::from_kind(k),
        }
    }

    #[inline]
    pub(super) fn restore(&self, kind: &mut Kind) {
        match (self, kind) {
            (Self::None, _) => {}
            (Self::R { r: sr, heat: sh }, Kind::R { r, heat, .. }) => {
                *r = *sr;
                *heat = *sh;
            }
            (Self::C { v0: sv0, vm: svm, i0: si0, i: si, heat: sh }, Kind::C { v0, vm, i0, i, heat, .. }) => {
                *v0 = *sv0;
                *vm = *svm;
                *i0 = *si0;
                *i = *si;
                *heat = *sh;
            }
            (Self::Ind { r: sr, i0: si0, im: sim, vl0: svl0, heat: sh }, Kind::Ind(l)) => {
                l.r = *sr;
                l.i0 = *si0;
                l.im = *sim;
                l.vl0 = *svl0;
                l.heat = *sh;
            }
            (Self::Src { last, e_del, p_prev }, Kind::V(s) | Kind::I(s)) => {
                s.last = *last;
                s.e_del = *e_del;
                s.p_prev = *p_prev;
            }
            (Self::Diode { vd: svd, id: sid }, Kind::Diode { vd, id, .. }) => {
                *vd = *svd;
                *id = *sid;
            }
            (Self::Sw(src), Kind::Sw(s)) => src.restore_to(s),
            (Self::AvgLeg { duty: sd, r_on: sr }, Kind::AvgLeg { duty, r_on, .. }) => {
                *duty = *sd;
                *r_on = *sr;
            }
            (Self::Pmsm(src), Kind::Pmsm(m)) => {
                let saved_load = std::mem::replace(&mut m.mech.load, FnSpec::Const { v: 0.0 });
                m.clone_from(src);
                m.mech.load = saved_load;
            }
            (Self::Im(src), Kind::Im(m)) => {
                let saved_load = std::mem::replace(&mut m.mech.load, FnSpec::Const { v: 0.0 });
                m.clone_from(src);
                m.mech.load = saved_load;
            }
            (Self::Dcm(src), Kind::Dcm(m)) => src.restore_to(m),
            (Self::Meter { acc, acc2, e, val, pw }, Kind::Voltmeter(m) | Kind::Ammeter(m)) => {
                m.acc = *acc;
                m.acc2 = *acc2;
                m.e = *e;
                m.val = *val;
                m.pw = *pw;
            }
            (
                Self::LossSum { e_sw_prev: sp, e_sw_pool: sl, g_sw: sg, p_sw_prev: spp },
                Kind::LossSum { e_sw_prev, e_sw_pool, g_sw, p_sw_prev, .. },
            ) => {
                *e_sw_prev = *sp;
                *e_sw_pool = *sl;
                *g_sw = *sg;
                *p_sw_prev = *spp;
            }
            (Self::Batt(src), Kind::Batt(b)) => src.restore_to(b),
            (Self::P2dCell(src), Kind::P2dCell(c)) => **c = (**src).clone(),
            (Self::FuelCell(src), Kind::FuelCell(fc)) => **fc = (**src).clone(),
            (Self::Tec(src), Kind::Tec(t)) => src.restore_to(t),
            (Self::Pv(src), Kind::Pv(c)) => src.restore_to(c),
            (Self::Mosfet(src), Kind::Mosfet(m)) => *m = (**src).clone(),
            (Self::Bjt(src), Kind::Bjt(b)) => *b = (**src).clone(),
            (Self::Shockley(src), Kind::Shockley(s)) => *s = (**src).clone(),
            (Self::OpAmp(src), Kind::OpAmp(o)) => *o = (**src).clone(),
            (Self::Comparator(src), Kind::Comparator(c)) => *c = (**src).clone(),
            (Self::Schmitt(src), Kind::Schmitt(s)) => *s = (**src).clone(),
            (Self::Gate(src), Kind::Gate(g)) => *g = (**src).clone(),
            (Self::Dff(src), Kind::Dff(d)) => *d = (**src).clone(),
            (Self::DLatch(src), Kind::DLatch(l)) => *l = (**src).clone(),
            (Self::Adc(src), Kind::Adc(a)) => *a = (**src).clone(),
            (Self::Dac(src), Kind::Dac(d)) => *d = (**src).clone(),
            (Self::SatInd(src), Kind::SatInd(s)) => src.restore_to(s),
            (Self::Solenoid(src), Kind::Solenoid(s)) => src.restore_to(s),
            (Self::MagPort { r_th: sr, v_th: sv, i: si, v: svv }, Kind::MagPort { r_th, v_th, i, v, .. }) => {
                *r_th = *sr;
                *v_th = *sv;
                *i = *si;
                *v = *svv;
            }
            (
                Self::ConvHeat {
                    g_loss: sg,
                    p_cond: spc,
                    p_sw: sps,
                    e_cond: sec,
                    e_sw_acc: ses,
                    p_cond_prev: spcp,
                    p_sw_prev: spsp,
                    heat: sh,
                },
                Kind::ConvHeat(ch),
            ) => {
                ch.g_loss = *sg;
                ch.p_cond = *spc;
                ch.p_sw = *sps;
                ch.e_cond = *sec;
                ch.e_sw_acc = *ses;
                ch.p_cond_prev = *spcp;
                ch.p_sw_prev = *spsp;
                ch.heat = *sh;
            }
            (Self::PiezoPort { v_bar_prev: svbp, v_int: svi, v_prev: svp, h: sh }, Kind::PiezoPort(mp)) => {
                mp.v_bar_prev = *svbp;
                mp.v_int = *svi;
                mp.v_prev = *svp;
                mp.h = *sh;
            }
            _ => {}
        }
    }
}

/// State saved at the start of a step so that a rejected step can be repeated.
#[derive(Default)]
pub(super) struct Snap {
    pub(super) t: f64,
    pub(super) x: Vec<f64>,
    pub(super) kinds: Vec<ElemDynState>,
    pub(super) pmsm_luts: Vec<Option<PmsmLutSnap>>,
    pub(super) legs: Vec<Leg>,
    pub(super) gates: Vec<bool>,
    pub(super) ctrls_valid: bool,
    pub(super) ctrls: Vec<Controller>,
    pub(super) restart: bool,
    pub(super) meter_restart: bool,
    pub(super) h_last: f64,
    pub(super) sl_cur: Vec<(f64, f64)>,
    pub(super) sl_prev: Vec<f64>,
    pub(super) prev_valid: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub steps: u64,
    /// steps rejected by the error control or repeated to land on a switching instant
    pub rejected: u64,
    pub iterations: u64,
    pub unconverged: u64,
    pub events: u64,
    /// steps repeated with the switch states iterated to consistency (first-order backward Euler) because a
    /// switching crossing could not be located or a state was wrong at the start (see `Circuit::unfrozen`)
    pub fallbacks: u64,
}
