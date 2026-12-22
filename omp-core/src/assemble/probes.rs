//! Probe evaluation and per-sample `EvalCache` / `ProbeFrameCache` for output channels.

use super::{Channel, Probe, SetRef, qrot, quat_euler};
use crate::chrono::Sim;
use crate::math::{v3_add as add, v3_cross as cross, v3_norm as norm, v3_scale as scale, v3_sub as sub};
use std::cell::RefCell;
use std::collections::HashMap;

/// Upper bound on retained map/vector capacity when recycling a [`ProbeFrameCache`] on thread drop.
const MAX_RETAINED_ENTRIES: usize = 8192;

/// Per-sample snapshot of solver convergence indicators sampled from `Built` domains.
#[derive(Clone, Copy, Debug, Default)]
pub struct SolverConvSnap {
    pub newton_terminated: f64,
    pub step_size: f64,
    pub power_bond_eps: f64,
    pub thermal_step_size: f64,
    pub circuit_iters_per_step: f64,
    pub circuit_rejected_steps: f64,
    pub circuit_unconverged_steps: f64,
    pub cfd_max_lattice_vel: f64,
    pub cfd_coupling_iters: f64,
    pub cfd_coupling_residual: f64,
}

#[derive(Default)]
struct FrameCacheBufs {
    items: HashMap<i32, Vec<f64>>,
    monitors: HashMap<i32, Vec<f64>>,
    nodes: HashMap<i32, [f64; 7]>,
    nodes_pos_all: Option<Vec<f64>>,
    node_kins: HashMap<i32, [f64; 6]>,
    node_fields_all: Option<Vec<f64>>,
    mp_plastic: HashMap<i32, Vec<f64>>,
    mp_heat_flux: HashMap<i32, (f64, f64)>,
    peri: HashMap<i32, [f64; 5]>,
    body_contacts: HashMap<i32, [f64; 5]>,
    stress_all: HashMap<i32, crate::chrono::FeStressAll>,
    body_friction: HashMap<i32, (f64, f64, i32)>,
    fe_contact: HashMap<i32, (f64, f64, f64)>,
    beam_stress_loc: HashMap<usize, (f64, [f64; 3])>,
    funcs: HashMap<i32, f64>,
    func_ders: HashMap<i32, f64>,
    time: Option<f64>,
    elastic_energy: Option<f64>,
    max_violation: Option<f64>,
    batch_body_ids: Vec<i32>,
    batch_body_out: Vec<[f64; 16]>,
}

impl FrameCacheBufs {
    fn clear(&mut self) {
        self.items.clear();
        self.monitors.clear();
        self.nodes.clear();
        self.nodes_pos_all = None;
        self.node_kins.clear();
        self.node_fields_all = None;
        self.mp_plastic.clear();
        self.mp_heat_flux.clear();
        self.peri.clear();
        self.body_contacts.clear();
        self.stress_all.clear();
        self.body_friction.clear();
        self.fe_contact.clear();
        self.beam_stress_loc.clear();
        self.funcs.clear();
        self.func_ders.clear();
        self.time = None;
        self.elastic_energy = None;
        self.max_violation = None;
        self.batch_body_ids.clear();
        self.batch_body_out.clear();
    }

    fn trim_oversized(&mut self) {
        if self.items.capacity() > MAX_RETAINED_ENTRIES {
            self.items = HashMap::new();
        }
        if self.monitors.capacity() > MAX_RETAINED_ENTRIES {
            self.monitors = HashMap::new();
        }
        if self.nodes.capacity() > MAX_RETAINED_ENTRIES {
            self.nodes = HashMap::new();
        }
        if self.node_kins.capacity() > MAX_RETAINED_ENTRIES {
            self.node_kins = HashMap::new();
        }
        if self.mp_plastic.capacity() > MAX_RETAINED_ENTRIES {
            self.mp_plastic = HashMap::new();
        }
        if self.mp_heat_flux.capacity() > MAX_RETAINED_ENTRIES {
            self.mp_heat_flux = HashMap::new();
        }
        if self.peri.capacity() > MAX_RETAINED_ENTRIES {
            self.peri = HashMap::new();
        }
        if self.body_contacts.capacity() > MAX_RETAINED_ENTRIES {
            self.body_contacts = HashMap::new();
        }
        if self.stress_all.capacity() > MAX_RETAINED_ENTRIES {
            self.stress_all = HashMap::new();
        }
        if self.body_friction.capacity() > MAX_RETAINED_ENTRIES {
            self.body_friction = HashMap::new();
        }
        if self.fe_contact.capacity() > MAX_RETAINED_ENTRIES {
            self.fe_contact = HashMap::new();
        }
        if self.beam_stress_loc.capacity() > MAX_RETAINED_ENTRIES {
            self.beam_stress_loc = HashMap::new();
        }
        if self.funcs.capacity() > MAX_RETAINED_ENTRIES {
            self.funcs = HashMap::new();
        }
        if self.func_ders.capacity() > MAX_RETAINED_ENTRIES {
            self.func_ders = HashMap::new();
        }
        if self.batch_body_ids.capacity() > MAX_RETAINED_ENTRIES {
            self.batch_body_ids = Vec::new();
            self.batch_body_out = Vec::new();
        }
    }
}

thread_local! {
    /// Per-thread recycled storage for [`ProbeFrameCache`] so transient output steps reuse
    /// hash-map and batch-query capacities without reallocating every sample.
    static FRAME_CACHE_POOL: RefCell<Option<FrameCacheBufs>> = const { RefCell::new(None) };
}

/// Lightweight per-sample cache of Chrono bridge queries (links/joints/items, monitors, FEA nodes,
/// kinematics, scalar fields, peridynamics, functions, and batch-body scratch buffers).
///
/// Recycled per thread via [`ProbeFrameCache::clear`] on drop so repeated sample evaluations reuse
/// heap allocations without sharing state across threads.
pub struct ProbeFrameCache {
    bufs: FrameCacheBufs,
}

impl ProbeFrameCache {
    /// Clears all cached entries for the next sample step while retaining heap capacity.
    pub fn clear(&mut self) {
        self.bufs.clear();
    }
}

impl Default for ProbeFrameCache {
    fn default() -> Self {
        let bufs = FRAME_CACHE_POOL
            .try_with(|cell| cell.try_borrow_mut().ok().and_then(|mut slot| slot.take()))
            .ok()
            .flatten()
            .unwrap_or_default();
        Self { bufs }
    }
}

impl Drop for ProbeFrameCache {
    fn drop(&mut self) {
        self.bufs.clear();
        self.bufs.trim_oversized();
        let bufs = std::mem::take(&mut self.bufs);
        let _ = FRAME_CACHE_POOL.try_with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut()
                && slot.is_none()
            {
                *slot = Some(bufs);
            }
        });
    }
}

/// Per-sample cache of bulk queries and borrowed domain output slices.
#[derive(Default)]
pub struct EvalCache<'a> {
    /// circuit outputs of the sample (borrowed from `Built::circuit`)
    pub circuit: &'a [f64],
    /// thermal network outputs of the sample (borrowed from `Built::thermal`)
    pub thermal: &'a [f64],
    /// gas network outputs of the sample (borrowed from `Built::gas`)
    pub gas: &'a [f64],
    /// CFD outputs of the sample (borrowed from `Built::cfd`)
    pub cfd: &'a [f64],
    /// SPH outputs of the sample (borrowed from `Built::sph`)
    pub sph: &'a [f64],
    /// refrigerant loop outputs of the sample (borrowed from `Built::refrig`)
    pub refrig: &'a [f64],
    /// liquid hydraulic network outputs of the sample (borrowed from `Built::hyd`)
    pub hyd: &'a [f64],
    /// magnetics solver outputs of the sample (borrowed from `Built::mag`)
    pub mag: &'a [f64],
    /// solver convergence indicators sampled for the current output frame
    pub conv: SolverConvSnap,
    pub(crate) bodies: HashMap<i32, [f64; 16]>,
    pub(crate) bodies_ext: HashMap<i32, [f64; 12]>,
    pub(crate) shafts: HashMap<i32, [f64; 3]>,
    pub(crate) mp: HashMap<i32, Vec<f64>>,
    pub(crate) energy: Option<[f64; 4]>,
    pub(crate) solver: Option<[f64; 5]>,
    pub(crate) contacts: Option<[f64; 5]>,
    pub(crate) veh: HashMap<i32, Vec<f64>>,
    /// section resultants of line parts (`Sim::fe_part_section`)
    pub(crate) section: HashMap<i32, [f64; 7]>,
    /// recycled per-sample cache for items, monitors, FEA nodes, functions, and batch buffers
    pub(crate) frame: ProbeFrameCache,
}

fn collect_probe_bodies(p: &Probe, out: &mut Vec<i32>) {
    match p {
        Probe::Body(id, _) | Probe::Point(id, ..) => {
            if *id >= 0 {
                out.push(*id);
            }
        }
        Probe::Relative(a, _, b, _, _) => {
            if *a >= 0 {
                out.push(*a);
            }
            if *b >= 0 {
                out.push(*b);
            }
        }
        Probe::Bodies(ids, k) if *k != 3 => {
            out.extend(ids.iter().copied().filter(|&id| id >= 0));
        }
        Probe::Scaled(q, _) => collect_probe_bodies(q, out),
        Probe::Sum(v) | Probe::Norm(v) => {
            for q in v.iter() {
                collect_probe_bodies(q, out);
            }
        }
        Probe::Prod(a, b) => {
            collect_probe_bodies(a, out);
            collect_probe_bodies(b, out);
        }
        _ => {}
    }
}

impl<'a> EvalCache<'a> {
    /// Clears all cached Chrono query results for reuse on a new sample step while retaining heap capacity.
    pub fn clear(&mut self) {
        self.bodies.clear();
        self.bodies_ext.clear();
        self.shafts.clear();
        self.mp.clear();
        self.energy = None;
        self.solver = None;
        self.contacts = None;
        self.veh.clear();
        self.section.clear();
        self.frame.clear();
    }

    /// Batches uncached rigid-body state reads (`ids` with `>= 2` unique uncached bodies) into a
    /// single [`Sim::bodies_get_batch`] bridge call.
    pub fn prefetch_bodies(&mut self, sim: &Sim, ids: &[i32]) {
        if sim.is_inert() || ids.len() < 2 {
            return;
        }
        let batch_ids = &mut self.frame.bufs.batch_body_ids;
        batch_ids.clear();
        for &id in ids {
            if id >= 0 && !self.bodies.contains_key(&id) {
                batch_ids.push(id);
            }
        }
        if batch_ids.len() < 2 {
            return;
        }
        batch_ids.sort_unstable();
        batch_ids.dedup();
        if batch_ids.len() < 2 {
            return;
        }
        let batch_out = &mut self.frame.bufs.batch_body_out;
        batch_out.resize(batch_ids.len(), [0.0; 16]);
        if sim.bodies_get_batch(batch_ids, batch_out).is_ok() {
            self.bodies.reserve(batch_ids.len());
            for (&id, &state) in batch_ids.iter().zip(batch_out.iter()) {
                self.bodies.insert(id, state);
            }
        }
    }

    /// Pre-fetches all unique rigid-body kinematics referenced by `channels` (or `selected` subset)
    /// using one [`Sim::bodies_get_batch`] bridge call instead of per-body FFI reads.
    pub fn prefetch_channels(&mut self, sim: &Sim, channels: &[Channel], selected: Option<&[usize]>) {
        if sim.is_inert() {
            return;
        }
        let batch_ids = &mut self.frame.bufs.batch_body_ids;
        batch_ids.clear();
        match selected {
            None => {
                for ch in channels {
                    collect_probe_bodies(&ch.probe, batch_ids);
                }
            }
            Some(indices) => {
                for &idx in indices {
                    if let Some(ch) = channels.get(idx) {
                        collect_probe_bodies(&ch.probe, batch_ids);
                    }
                }
            }
        }
        batch_ids.retain(|id| !self.bodies.contains_key(id));
        if batch_ids.len() < 2 {
            return;
        }
        batch_ids.sort_unstable();
        batch_ids.dedup();
        if batch_ids.len() < 2 {
            return;
        }
        let batch_out = &mut self.frame.bufs.batch_body_out;
        batch_out.resize(batch_ids.len(), [0.0; 16]);
        if sim.bodies_get_batch(batch_ids, batch_out).is_ok() {
            self.bodies.reserve(batch_ids.len());
            for (&id, &state) in batch_ids.iter().zip(batch_out.iter()) {
                self.bodies.insert(id, state);
            }
        }
    }

    #[inline]
    pub fn body(&mut self, sim: &mut Sim, id: i32) -> [f64; 16] {
        *self.bodies.entry(id).or_insert_with(|| sim.body_get(id))
    }

    #[inline]
    pub fn body_ext(&mut self, sim: &mut Sim, id: i32) -> [f64; 12] {
        *self.bodies_ext.entry(id).or_insert_with(|| sim.body_get_ext(id))
    }

    #[inline]
    pub fn shaft(&mut self, sim: &mut Sim, id: i32) -> [f64; 3] {
        *self.shafts.entry(id).or_insert_with(|| sim.shaft_get(id))
    }

    #[inline]
    pub fn item(&mut self, sim: &mut Sim, id: i32) -> &[f64] {
        self.frame.bufs.items.entry(id).or_insert_with(|| sim.item_get(id)).as_slice()
    }

    #[inline]
    pub fn monitor(&mut self, sim: &mut Sim, id: i32) -> &[f64] {
        self.frame.bufs.monitors.entry(id).or_insert_with(|| sim.monitor_get(id)).as_slice()
    }

    #[inline]
    pub fn node(&mut self, sim: &mut Sim, id: i32) -> [f64; 7] {
        *self.frame.bufs.nodes.entry(id).or_insert_with(|| sim.node_get(id))
    }

    #[inline]
    pub fn node_pos(&mut self, sim: &mut Sim, id: i32) -> [f64; 3] {
        if let Some(ref all) = self.frame.bufs.nodes_pos_all
            && id >= 0
        {
            let base = 3 * id as usize;
            if base + 2 < all.len() {
                return [all[base], all[base + 1], all[base + 2]];
            }
        }
        let q = self.node(sim, id);
        [q[0], q[1], q[2]]
    }

    #[inline]
    pub fn ensure_nodes_pos_all(&mut self, sim: &mut Sim) {
        if self.frame.bufs.nodes_pos_all.is_none() {
            let nn = sim.node_count();
            self.frame.bufs.nodes_pos_all = Some(sim.nodes_pos(0, nn));
        }
    }

    #[inline]
    pub fn node_kin(&mut self, sim: &mut Sim, id: i32) -> [f64; 6] {
        *self.frame.bufs.node_kins.entry(id).or_insert_with(|| sim.node_kin(id))
    }

    #[inline]
    pub fn ensure_node_fields_all(&mut self, sim: &mut Sim) {
        if self.frame.bufs.node_fields_all.is_none() {
            let nn = sim.node_count();
            self.frame.bufs.node_fields_all = Some(sim.nodes_field(0, nn));
        }
    }

    #[inline]
    pub fn mp_plastic(&mut self, sim: &mut Sim, solid: i32, ne: usize) -> &[f64] {
        self.frame.bufs.mp_plastic.entry(solid).or_insert_with(|| sim.mp_plastic_strain(solid, ne)).as_slice()
    }

    #[inline]
    pub fn peri(&mut self, sim: &mut Sim, id: i32) -> [f64; 5] {
        *self.frame.bufs.peri.entry(id).or_insert_with(|| sim.peri_get(id))
    }

    #[inline]
    pub fn body_contact_stats(&mut self, sim: &mut Sim, id: i32) -> [f64; 5] {
        if id == -1 {
            *self.contacts.get_or_insert_with(|| sim.contact_stats(-1))
        } else {
            *self.frame.bufs.body_contacts.entry(id).or_insert_with(|| sim.contact_stats(id))
        }
    }

    /// Evaluates and caches all per-element stress invariants (and optional shell section resultants)
    /// for FE part `part` in a single `omp_fe_part_stress_all` FFI call per output frame.
    #[inline]
    pub fn fe_stress_all(
        &mut self,
        sim: &mut Sim,
        part: i32,
        ne: usize,
        want_shell: bool,
    ) -> &crate::chrono::FeStressAll {
        let need_eval = match self.frame.bufs.stress_all.get(&part) {
            Some(existing) => want_shell && existing.shell_res.is_empty(),
            None => true,
        };
        if need_eval {
            let val = sim.fe_part_stress_all(part, ne, false, want_shell);
            self.frame.bufs.stress_all.insert(part, val);
        }
        self.frame.bufs.stress_all.get(&part).expect("stress_all inserted above")
    }

    #[inline]
    pub fn body_friction_stats(&mut self, sim: &mut Sim, body_id: i32) -> (f64, f64, i32) {
        *self.frame.bufs.body_friction.entry(body_id).or_insert_with(|| sim.contact_friction_stats(body_id))
    }

    #[inline]
    pub fn fe_contact_stats(&mut self, sim: &mut Sim, part_id: i32) -> (f64, f64, f64) {
        *self.frame.bufs.fe_contact.entry(part_id).or_insert_with(|| sim.fe_contact_stats(part_id))
    }

    #[inline]
    pub fn beam_stress_loc_eval(
        &mut self,
        sim: &mut Sim,
        parts: &std::sync::Arc<Vec<(i32, f64, f64, f64)>>,
    ) -> (f64, [f64; 3]) {
        let key = std::sync::Arc::as_ptr(parts) as usize;
        *self.frame.bufs.beam_stress_loc.entry(key).or_insert_with(|| {
            let mut best_vm = 0.0f64;
            let mut best_loc = [0.0; 3];
            for &(p, c, a, i) in parts.iter() {
                let (vm, loc) = sim.beam_stress_loc(p, c, a, i);
                if vm.is_finite() && vm > best_vm {
                    best_vm = vm;
                    best_loc = loc;
                }
            }
            (best_vm, best_loc)
        })
    }

    #[inline]
    pub fn time(&mut self, sim: &mut Sim) -> f64 {
        *self.frame.bufs.time.get_or_insert_with(|| sim.time())
    }

    #[inline]
    pub fn elastic_energy(&mut self, sim: &mut Sim) -> f64 {
        *self.frame.bufs.elastic_energy.get_or_insert_with(|| sim.elastic_energy())
    }

    #[inline]
    pub fn max_violation(&mut self, sim: &mut Sim) -> f64 {
        *self.frame.bufs.max_violation.get_or_insert_with(|| sim.max_violation())
    }

    #[inline]
    pub fn func_eval(&mut self, sim: &mut Sim, fid: i32) -> f64 {
        if let Some(&v) = self.frame.bufs.funcs.get(&fid) {
            return v;
        }
        let t = self.time(sim);
        let v = sim.function_eval(fid, t);
        self.frame.bufs.funcs.insert(fid, v);
        v
    }

    #[inline]
    pub fn func_der(&mut self, sim: &mut Sim, fid: i32) -> f64 {
        if let Some(&v) = self.frame.bufs.func_ders.get(&fid) {
            return v;
        }
        let t = self.time(sim);
        let v = sim.function_der(fid, t);
        self.frame.bufs.func_ders.insert(fid, v);
        v
    }

    /// Invalidates cached evaluation and derivative for Chrono function `fid` after an in-step write.
    #[inline]
    pub fn invalidate_func(&mut self, fid: i32) {
        self.frame.bufs.funcs.remove(&fid);
        self.frame.bufs.func_ders.remove(&fid);
    }
}

fn set_pos(sim: &mut Sim, cache: &mut EvalCache<'_>, s: &SetRef, i: usize) -> [f64; 3] {
    match s.mp {
        Some(m) => {
            let v = cache.mp.entry(m).or_insert_with(|| sim.mp_nodes(m));
            let n = s.nodes[i] as usize;
            if 4 * n + 2 < v.len() { [v[4 * n], v[4 * n + 1], v[4 * n + 2]] } else { s.reference[i] }
        }
        None => cache.node_pos(sim, s.nodes[i]),
    }
}

/// Evaluates a probe on the current Chrono state.
pub fn eval_probe(sim: &mut Sim, cache: &mut EvalCache<'_>, p: &Probe) -> f64 {
    match p {
        Probe::Value(v) => *v,
        Probe::Scaled(q, k) => k * eval_probe(sim, cache, q),
        Probe::Sum(v) => v.iter().map(|q| eval_probe(sim, cache, q)).sum(),
        Probe::Norm(v) => v.iter().map(|q| eval_probe(sim, cache, q).powi(2)).sum::<f64>().sqrt(),
        Probe::Prod(a, b) => eval_probe(sim, cache, a) * eval_probe(sim, cache, b),
        Probe::FuncDer(f, k) => k * cache.func_der(sim, *f),
        Probe::ItemSum(ids, k) => ids.iter().map(|i| cache.item(sim, *i).get(*k).copied().unwrap_or(0.0)).sum(),
        Probe::Monitor(m, k) => {
            let v = cache.monitor(sim, *m);
            if *k == 100 { v.iter().map(|x| x * x).sum::<f64>().sqrt() } else { v.get(*k).copied().unwrap_or(f64::NAN) }
        }
        Probe::SurfHeat { set, fid, coef, rad, what } => {
            let t_env = cache.func_eval(sim, *fid);
            if *what == 1 {
                return t_env;
            }
            let ts = eval_probe(sim, cache, &Probe::SetTemp(set.clone(), 2));
            if *rad { coef * (t_env.powi(4) - ts.powi(4)) } else { coef * (t_env - ts) }
        }
        Probe::Circuit(i) => cache.circuit.get(*i).copied().unwrap_or(0.0),
        Probe::Thermal(i) => cache.thermal.get(*i).copied().unwrap_or(0.0),
        Probe::Gas(i) => cache.gas.get(*i).copied().unwrap_or(0.0),
        Probe::Cfd(i) => cache.cfd.get(*i).copied().unwrap_or(0.0),
        Probe::Sph(i) => cache.sph.get(*i).copied().unwrap_or(0.0),
        Probe::Refrig(i) => cache.refrig.get(*i).copied().unwrap_or(0.0),
        Probe::Hyd(i) => cache.hyd.get(*i).copied().unwrap_or(0.0),
        Probe::Mag(i) => cache.mag.get(*i).copied().unwrap_or(0.0),
        Probe::Vt(buf, i) => buf.lock().map(|b| b.get(*i).copied().unwrap_or(0.0)).unwrap_or(0.0),
        Probe::Body(id, k) => {
            let s = cache.body(sim, *id);
            match *k {
                100 => (s[7] * s[7] + s[8] * s[8] + s[9] * s[9]).sqrt(),
                101..=103 => quat_euler([s[3], s[4], s[5], s[6]])[k - 101],
                104 => (s[10] * s[10] + s[11] * s[11] + s[12] * s[12]).sqrt(),
                _ => s[*k],
            }
        }
        Probe::Bodies(ids, k) => {
            if *k != 3 && ids.len() >= 2 && !cache.bodies.contains_key(&ids[0]) {
                cache.prefetch_bodies(sim, ids);
            }
            let n = ids.len().max(1) as f64;
            match *k {
                0 => ids.iter().map(|i| cache.body(sim, *i)[2]).sum::<f64>() / n,
                1 => ids.iter().map(|i| cache.body(sim, *i)[2]).fold(f64::NEG_INFINITY, f64::max),
                2 => ids
                    .iter()
                    .map(|i| {
                        let s = cache.body(sim, *i);
                        norm([s[7], s[8], s[9]])
                    })
                    .fold(0.0, f64::max),
                3 => ids.iter().map(|i| cache.body_ext(sim, *i)[9]).sum(),
                _ => {
                    ids.iter()
                        .map(|i| {
                            let s = cache.body(sim, *i);
                            norm([s[7], s[8], s[9]])
                        })
                        .sum::<f64>()
                        / n
                }
            }
        }
        Probe::BodyExt(id, k) => {
            let e = cache.body_ext(sim, *id);
            if *k == 20 { norm([e[3], e[4], e[5]]) } else { e[*k] }
        }
        Probe::Point(id, lp, k, w0) => {
            let s = cache.body(sim, *id);
            let e = cache.body_ext(sim, *id);
            let q = [s[3], s[4], s[5], s[6]];
            let r = qrot(q, *lp);
            let w = [s[10], s[11], s[12]];
            let pos = add([s[0], s[1], s[2]], r);
            let vel = add([s[7], s[8], s[9]], cross(w, r));
            let acc = add(add([s[13], s[14], s[15]], cross([e[0], e[1], e[2]], r)), cross(w, cross(w, r)));
            match *k {
                0..=2 => pos[*k],
                3..=5 => vel[k - 3],
                6..=8 => acc[k - 6],
                9 => norm(vel),
                _ => pos[k - 10] - w0[k - 10],
            }
        }
        Probe::Relative(a, pa, b, pb, k) => {
            let pt = |sim: &mut Sim, cache: &mut EvalCache<'_>, id: i32, lp: [f64; 3]| -> ([f64; 3], [f64; 3]) {
                if id < 0 {
                    return (lp, [0.0; 3]);
                }
                let s = cache.body(sim, id);
                let r = qrot([s[3], s[4], s[5], s[6]], lp);
                (add([s[0], s[1], s[2]], r), add([s[7], s[8], s[9]], cross([s[10], s[11], s[12]], r)))
            };
            let (xa, va) = pt(sim, cache, *a, *pa);
            let (xb, vb) = pt(sim, cache, *b, *pb);
            let d = sub(xb, xa);
            let v = sub(vb, va);
            let l = norm(d);
            match *k {
                0 => l,
                1 => {
                    if l > 1e-12 {
                        (d[0] * v[0] + d[1] * v[1] + d[2] * v[2]) / l
                    } else {
                        0.0
                    }
                }
                2..=4 => d[k - 2],
                _ => v[k - 5],
            }
        }
        Probe::Shaft(id, k) => {
            let s = cache.shaft(sim, *id);
            if *k == 3 { s[1] * 60.0 / (2.0 * std::f64::consts::PI) } else { s[*k] }
        }
        Probe::Item(id, k) => {
            let v = cache.item(sim, *id);
            match *k {
                100 if v.len() >= 3 => norm([v[0], v[1], v[2]]),
                101 if v.len() >= 6 => norm([v[3], v[4], v[5]]),
                _ => v.get(*k).copied().unwrap_or(f64::NAN),
            }
        }
        Probe::NodeDisp(n, k, r) => {
            let s = cache.node_pos(sim, *n);
            let d = [s[0] - r[0], s[1] - r[1], s[2] - r[2]];
            if *k == 3 { norm(d) } else { d[*k] }
        }
        Probe::SetDisp(s, k) => {
            if s.mp.is_none() && s.nodes.len() > 1 {
                cache.ensure_nodes_pos_all(sim);
            }
            let n = s.nodes.len().max(1) as f64;
            let mut mean = [0.0; 3];
            let mut mx: f64 = 0.0;
            for i in 0..s.nodes.len() {
                let x = set_pos(sim, cache, s, i);
                let d = sub(x, s.reference[i]);
                mean = add(mean, d);
                mx = mx.max(norm(d));
            }
            let mean = scale(mean, 1.0 / n);
            match *k {
                0..=2 => mean[*k],
                3 => norm(mean),
                _ => mx,
            }
        }
        Probe::SetTemp(s, k) => {
            let Some(m) = s.mp else { return f64::NAN };
            let v = cache.mp.entry(m).or_insert_with(|| sim.mp_nodes(m));
            let it = s.nodes.iter().filter_map(|n| v.get(4 * *n as usize + 3).copied());
            match k {
                0 => it.fold(f64::INFINITY, f64::min),
                1 => it.fold(f64::NEG_INFINITY, f64::max),
                _ if s.weights.len() == s.nodes.len() => {
                    // volume mean of the lumped nodal volumes: sum(w T) rho c_p is the stored thermal energy
                    let (mut sum, mut wsum) = (0.0, 0.0);
                    for (n, w) in s.nodes.iter().zip(&s.weights) {
                        if let Some(x) = v.get(4 * *n as usize + 3) {
                            sum += w * x;
                            wsum += w;
                        }
                    }
                    sum / wsum.max(1e-300)
                }
                _ => {
                    let mut sum = 0.0;
                    let mut cnt = 0usize;
                    for x in it {
                        sum += x;
                        cnt += 1;
                    }
                    sum / cnt.max(1) as f64
                }
            }
        }
        Probe::Electro(post, q) => post.eval(sim, *q),
        Probe::Field(nodes, k) => {
            cache.ensure_node_fields_all(sim);
            let all = cache.frame.bufs.node_fields_all.as_deref().unwrap_or(&[]);
            let val_of = |n: i32| if n >= 0 { all.get(n as usize).copied().unwrap_or(0.0) } else { 0.0 };
            match k {
                0 => nodes.iter().map(|&n| val_of(n)).fold(f64::INFINITY, f64::min),
                1 => nodes.iter().map(|&n| val_of(n)).fold(f64::NEG_INFINITY, f64::max),
                _ => nodes.iter().map(|&n| val_of(n)).sum::<f64>() / nodes.len().max(1) as f64,
            }
        }
        Probe::MpPlastic(m, n, what) => {
            let v = cache.mp_plastic(sim, *m, *n);
            if *what == 0 {
                v.iter().cloned().fold(0.0, f64::max)
            } else {
                v.iter().sum::<f64>() / v.len().max(1) as f64
            }
        }
        Probe::MpHeatFlux(m, mesh, k, what) => {
            let (max_q, mean_q) = if let Some(&cached) = cache.frame.bufs.mp_heat_flux.get(m) {
                cached
            } else {
                let v = cache.mp.entry(*m).or_insert_with(|| sim.mp_nodes(*m));
                let elems: Vec<Vec<usize>> =
                    mesh.elems.iter().map(|e| e.iter().map(|&n| n as usize).collect()).collect();
                let q = crate::thermal::compute_fe_heat_flux_from_mp_nodes(v, &elems, *k);
                let pair = (q.max_q_mag, q.mean_q_mag);
                cache.frame.bufs.mp_heat_flux.insert(*m, pair);
                pair
            };
            if *what == 0 { max_q } else { mean_q }
        }
        Probe::Stress(part, ne, k) => {
            let res = cache.fe_stress_all(sim, *part, *ne, false);
            if *k == 0 {
                res.max_vm
            } else {
                res.vm.iter().sum::<f64>() / res.vm.len().max(1) as f64
            }
        }
        Probe::StressKind(part, ne, k) => {
            let res = cache.fe_stress_all(sim, *part, *ne, false);
            match *k {
                1 => {
                    if res.s1.is_empty() {
                        0.0
                    } else {
                        res.s1.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
                    }
                }
                2 => {
                    if res.s3.is_empty() {
                        0.0
                    } else {
                        res.s3.iter().cloned().fold(f64::INFINITY, f64::min)
                    }
                }
                _ => res.hydro.iter().cloned().fold(0.0, |a: f64, x| if x.abs() > a.abs() { x } else { a }),
            }
        }
        Probe::StressAll(part, ne, want_shell, field) => {
            let res = cache.fe_stress_all(sim, *part, *ne, *want_shell);
            match *field {
                0 => res.max_vm,
                1 => res.vm.iter().sum::<f64>() / res.vm.len().max(1) as f64,
                2 => {
                    if res.s1.is_empty() {
                        0.0
                    } else {
                        res.s1.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
                    }
                }
                3 => {
                    if res.s3.is_empty() {
                        0.0
                    } else {
                        res.s3.iter().cloned().fold(f64::INFINITY, f64::min)
                    }
                }
                4 => res.tresca.iter().cloned().fold(0.0, f64::max),
                5 => res.hydro.iter().cloned().fold(0.0, |a: f64, x| if x.abs() > a.abs() { x } else { a }),
                6..=8 => res.max_pos[(*field - 6) as usize],
                10..=17 => {
                    let idx = (*field - 10) as usize;
                    res.shell_res.iter().map(|r| r[idx]).fold(0.0, |a: f64, x| if x.abs() > a.abs() { x } else { a })
                }
                _ => 0.0,
            }
        }
        Probe::Section(part, k) => {
            let v = cache.section.entry(*part).or_insert_with(|| sim.fe_part_section(*part));
            v.get(*k).copied().unwrap_or(f64::NAN)
        }
        Probe::NodeKin(n, k) => {
            let s = cache.node_kin(sim, *n);
            match *k {
                0..=2 => s[*k],
                3 => norm([s[0], s[1], s[2]]),
                4..=6 => s[*k - 1],
                _ => norm([s[3], s[4], s[5]]),
            }
        }
        Probe::BeamStress(parts, t_skip) => {
            if cache.time(sim) < *t_skip {
                return 0.0;
            }
            cache.beam_stress_loc_eval(sim, parts).0
        }
        Probe::BeamStressLoc(parts, t_skip, field) => {
            if cache.time(sim) < *t_skip {
                return 0.0;
            }
            let (vm, loc) = cache.beam_stress_loc_eval(sim, parts);
            match *field {
                0 => vm,
                1..=3 => loc[(*field - 1) as usize],
                _ => 0.0,
            }
        }
        Probe::Func(f, scale) => cache.func_eval(sim, *f) * scale,
        Probe::Energy(k) => {
            let e = *cache.energy.get_or_insert_with(|| sim.energy());
            match *k {
                // kinetic + gravitational + elastic energy of the springs
                4 => e[0] + e[1] + e[2] + cache.elastic_energy(sim),
                5 => cache.elastic_energy(sim),
                _ => e[*k],
            }
        }
        Probe::SysStat(k) => match *k {
            0..=4 => cache.solver.get_or_insert_with(|| sim.solver_stats())[*k],
            5 => cache.max_violation(sim),
            _ => cache.contacts.get_or_insert_with(|| sim.contact_stats(-1))[*k - 5],
        },
        Probe::Conv(k) => match *k {
            0 => cache.solver.get_or_insert_with(|| sim.solver_stats())[0],
            1 => cache.solver.get_or_insert_with(|| sim.solver_stats())[1],
            2 => cache.solver.get_or_insert_with(|| sim.solver_stats())[2],
            3 => cache.max_violation(sim),
            4 => cache.conv.newton_terminated,
            5 => cache.solver.get_or_insert_with(|| sim.solver_stats())[3],
            6 => cache.solver.get_or_insert_with(|| sim.solver_stats())[4],
            7 => cache.conv.step_size,
            8 => cache.conv.power_bond_eps,
            9 => cache.conv.thermal_step_size,
            10 => cache.conv.circuit_iters_per_step,
            11 => cache.conv.circuit_rejected_steps,
            12 => cache.conv.circuit_unconverged_steps,
            13 => cache.conv.cfd_max_lattice_vel,
            14 => cache.conv.cfd_coupling_iters,
            _ => cache.conv.cfd_coupling_residual,
        },
        Probe::BodyContacts(id) => cache.body_contact_stats(sim, *id)[4],
        Probe::BodyFriction(id, field) => {
            let (tang_sum, tang_max, sliding) = cache.body_friction_stats(sim, *id);
            match *field {
                0 => tang_sum,
                1 => tang_max,
                _ => sliding as f64,
            }
        }
        Probe::FeContact(id, field) => {
            let (normal_sum, tang_sum, max_pressure) = cache.fe_contact_stats(sim, *id);
            match *field {
                0 => normal_sum,
                1 => tang_sum,
                _ => max_pressure,
            }
        }
        Probe::Vehicle(v, k) => {
            let d = cache.veh.entry(*v).or_insert_with(|| sim.vehicle_get(*v));
            d.get(*k).copied().unwrap_or(f64::NAN)
        }
        Probe::Peri(i, k) => {
            let d = cache.peri(sim, *i);
            if *k == 5 { if d[1] > 0.0 && d[2] >= 0.0 { d[2] / d[1] } else { 0.0 } } else { d[*k] }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chrono::BodySpec;

    #[test]
    fn frame_cache_reuses_item_func_and_batch_bodies_bit_identically() {
        let mut sim = Sim::new(false).expect("create sim");
        let b0 = sim
            .body_add(&BodySpec {
                pos: [1.0, 2.0, 3.0],
                vel: [0.5, -0.25, 0.75],
                mass: 1.5,
                mass_mode: 2,
                inertia: [0.1, 0.1, 0.1, 0.0, 0.0, 0.0],
                ..Default::default()
            })
            .expect("add b0");
        let b1 = sim
            .body_add(&BodySpec {
                pos: [-4.0, 5.0, 6.0],
                vel: [-0.5, 1.25, -0.75],
                mass: 2.5,
                mass_mode: 2,
                inertia: [0.2, 0.2, 0.2, 0.0, 0.0, 0.0],
                ..Default::default()
            })
            .expect("add b1");
        let fid = sim.function(0, &[42.25]).expect("add const fn");
        sim.initialize().expect("init sim");

        let direct0 = sim.body_get(b0);
        let direct1 = sim.body_get(b1);

        let mut cache = EvalCache::default();
        cache.prefetch_bodies(&sim, &[b0, b1, b0, -1]);
        assert_eq!(cache.bodies.len(), 2);
        assert_eq!(cache.body(&mut sim, b0).map(f64::to_bits), direct0.map(f64::to_bits));
        assert_eq!(cache.body(&mut sim, b1).map(f64::to_bits), direct1.map(f64::to_bits));

        // Function evaluation is cached and invalidated on in-step writes.
        assert_eq!(eval_probe(&mut sim, &mut cache, &Probe::Func(fid, 2.0)), 84.5);
        assert_eq!(cache.frame.bufs.funcs.get(&fid), Some(&42.25));
        sim.function_set_const(fid, -10.5);
        // Without invalidation, cached value persists; after invalidation, new value is read.
        assert_eq!(eval_probe(&mut sim, &mut cache, &Probe::Func(fid, 1.0)), 42.25);
        cache.invalidate_func(fid);
        assert_eq!(eval_probe(&mut sim, &mut cache, &Probe::Func(fid, 1.0)), -10.5);

        // Clearing resets all frame entries for the next sample.
        cache.clear();
        assert!(cache.bodies.is_empty());
        assert!(cache.frame.bufs.funcs.is_empty());
        assert!(cache.frame.bufs.time.is_none());
    }
}
