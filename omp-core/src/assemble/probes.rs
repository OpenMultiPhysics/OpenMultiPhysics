//! Probe evaluation and per-sample `EvalCache` for output channels.

use super::{Probe, SetRef, qrot, quat_euler};
use crate::chrono::Sim;
use crate::math::{v3_add as add, v3_cross as cross, v3_norm as norm, v3_scale as scale, v3_sub as sub};
use std::collections::HashMap;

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
    pub(crate) stress: HashMap<i32, Vec<f64>>,
    pub(crate) energy: Option<[f64; 4]>,
    pub(crate) solver: Option<[f64; 5]>,
    pub(crate) contacts: Option<[f64; 5]>,
    pub(crate) veh: HashMap<i32, Vec<f64>>,
    /// per-element stress scalars by (part, kind) (`Sim::fe_part_stress_kind`)
    pub(crate) stress_kind: HashMap<(i32, usize), Vec<f64>>,
    /// section resultants of line parts (`Sim::fe_part_section`)
    pub(crate) section: HashMap<i32, [f64; 7]>,
}

impl<'a> EvalCache<'a> {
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
}

fn set_pos(sim: &mut Sim, cache: &mut EvalCache<'_>, s: &SetRef, i: usize) -> [f64; 3] {
    match s.mp {
        Some(m) => {
            let v = cache.mp.entry(m).or_insert_with(|| sim.mp_nodes(m));
            let n = s.nodes[i] as usize;
            if 4 * n + 2 < v.len() { [v[4 * n], v[4 * n + 1], v[4 * n + 2]] } else { s.reference[i] }
        }
        None => {
            let q = sim.node_get(s.nodes[i]);
            [q[0], q[1], q[2]]
        }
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
        Probe::FuncDer(f, k) => {
            let t = sim.time();
            k * sim.function_der(*f, t)
        }
        Probe::ItemSum(ids, k) => ids.iter().map(|i| sim.item_get(*i).get(*k).copied().unwrap_or(0.0)).sum(),
        Probe::Monitor(m, k) => {
            let v = sim.monitor_get(*m);
            if *k == 100 { v.iter().map(|x| x * x).sum::<f64>().sqrt() } else { v.get(*k).copied().unwrap_or(f64::NAN) }
        }
        Probe::SurfHeat { set, fid, coef, rad, what } => {
            let t = sim.time();
            let t_env = sim.function_eval(*fid, t);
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
            let v = sim.item_get(*id);
            match *k {
                100 if v.len() >= 3 => norm([v[0], v[1], v[2]]),
                101 if v.len() >= 6 => norm([v[3], v[4], v[5]]),
                _ => v.get(*k).copied().unwrap_or(f64::NAN),
            }
        }
        Probe::NodeDisp(n, k, r) => {
            let s = sim.node_get(*n);
            let d = [s[0] - r[0], s[1] - r[1], s[2] - r[2]];
            if *k == 3 { norm(d) } else { d[*k] }
        }
        Probe::SetDisp(s, k) => {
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
            let t: Vec<f64> = s.nodes.iter().filter_map(|n| v.get(4 * *n as usize + 3).copied()).collect();
            match k {
                0 => t.iter().cloned().fold(f64::INFINITY, f64::min),
                1 => t.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                _ => t.iter().sum::<f64>() / t.len().max(1) as f64,
            }
        }
        Probe::Electro(post, q) => post.eval(sim, *q),
        Probe::Field(nodes, k) => {
            let vals: Vec<f64> = nodes.iter().map(|n| sim.nodes_field(*n, 1)[0]).collect();
            match k {
                0 => vals.iter().cloned().fold(f64::INFINITY, f64::min),
                1 => vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                _ => vals.iter().sum::<f64>() / vals.len().max(1) as f64,
            }
        }
        Probe::MpPlastic(m, n, what) => {
            let v = sim.mp_plastic_strain(*m, *n);
            if *what == 0 {
                v.iter().cloned().fold(0.0, f64::max)
            } else {
                v.iter().sum::<f64>() / v.len().max(1) as f64
            }
        }
        Probe::Stress(part, ne, k) => {
            let v = cache.stress.entry(*part).or_insert_with(|| sim.fe_part_stress(*part, *ne));
            if *k == 0 { v.iter().cloned().fold(0.0, f64::max) } else { v.iter().sum::<f64>() / v.len().max(1) as f64 }
        }
        Probe::StressKind(part, ne, k) => {
            let v =
                cache.stress_kind.entry((*part, *k)).or_insert_with(|| sim.fe_part_stress_kind(*part, *k as i32, *ne));
            match *k {
                1 => v.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                2 => v.iter().cloned().fold(f64::INFINITY, f64::min),
                _ => v.iter().cloned().fold(0.0, |a: f64, x| if x.abs() > a.abs() { x } else { a }),
            }
        }
        Probe::Section(part, k) => {
            let v = cache.section.entry(*part).or_insert_with(|| sim.fe_part_section(*part));
            v.get(*k).copied().unwrap_or(f64::NAN)
        }
        Probe::NodeKin(n, k) => {
            let s = sim.node_kin(*n);
            match *k {
                0..=2 => s[*k],
                3 => norm([s[0], s[1], s[2]]),
                4..=6 => s[*k - 1],
                _ => norm([s[3], s[4], s[5]]),
            }
        }
        Probe::BeamStress(parts, t_skip) => {
            if sim.time() < *t_skip {
                return 0.0;
            }
            parts
                .iter()
                .map(|(p, c, a, i)| sim.beam_stress(*p, *c, *a, *i))
                .filter(|v| v.is_finite())
                .fold(0.0, f64::max)
        }
        Probe::Func(f, scale) => {
            let t = sim.time();
            sim.function_eval(*f, t) * scale
        }
        Probe::Energy(k) => {
            let e = *cache.energy.get_or_insert_with(|| sim.energy());
            match *k {
                // kinetic + gravitational + elastic energy of the springs
                4 => e[0] + e[1] + e[2] + sim.elastic_energy(),
                5 => sim.elastic_energy(),
                _ => e[*k],
            }
        }
        Probe::SysStat(k) => match *k {
            0..=4 => cache.solver.get_or_insert_with(|| sim.solver_stats())[*k],
            5 => sim.max_violation(),
            _ => cache.contacts.get_or_insert_with(|| sim.contact_stats(-1))[*k - 5],
        },
        Probe::Conv(k) => match *k {
            0 => cache.solver.get_or_insert_with(|| sim.solver_stats())[0],
            1 => cache.solver.get_or_insert_with(|| sim.solver_stats())[1],
            2 => cache.solver.get_or_insert_with(|| sim.solver_stats())[2],
            3 => sim.max_violation(),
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
        Probe::BodyContacts(id) => sim.contact_stats(*id)[4],
        Probe::Vehicle(v, k) => {
            let d = cache.veh.entry(*v).or_insert_with(|| sim.vehicle_get(*v));
            d.get(*k).copied().unwrap_or(f64::NAN)
        }
        Probe::Peri(i, k) => {
            let d = sim.peri_get(*i);
            if *k == 5 { if d[1] > 0.0 && d[2] >= 0.0 { d[2] / d[1] } else { 0.0 } } else { d[*k] }
        }
    }
}
