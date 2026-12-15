//! NSGA-II multi-objective evolutionary optimizer (Deb et al. 2002) with Deb constrained
//! domination, Simulated Binary Crossover (SBX), polynomial mutation, and exact 2D/3D + QMC
//! hypervolume calculation.

use crate::opt::samplers::{maximin_lhs, SobolSeq};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// One individual in the NSGA-II population operating on `[0, 1]^d`.
#[derive(Clone, Debug)]
pub struct Individual {
    pub x: Vec<f64>,
    pub obj: Vec<f64>,
    pub con: Vec<f64>,
    pub violation: f64,
    pub rank: usize,
    pub crowding: f64,
}

impl Individual {
    pub fn new(x: Vec<f64>, obj: Vec<f64>, con: Vec<f64>) -> Self {
        let violation = con.iter().map(|&g| g.max(0.0)).sum();
        Self {
            x,
            obj,
            con,
            violation,
            rank: 0,
            crowding: 0.0,
        }
    }

    pub fn is_feasible(&self) -> bool {
        self.con.iter().all(|&g| g <= 0.0)
    }
}

/// Deb (2002) constrained domination: `a` dominates `b` iff:
/// 1. `a` is feasible and `b` is infeasible;
/// 2. both are infeasible and `a.violation < b.violation`;
/// 3. both are feasible and `a` Pareto-dominates `b` (all `<=`, at least one `<`).
pub fn deb_dominates(a: &Individual, b: &Individual) -> bool {
    let fa = a.is_feasible();
    let fb = b.is_feasible();
    if fa && !fb {
        return true;
    }
    if !fa && fb {
        return false;
    }
    if !fa && !fb {
        return a.violation < b.violation;
    }
    let mut strictly_better = false;
    for (&oa, &ob) in a.obj.iter().zip(b.obj.iter()) {
        if oa > ob {
            return false;
        }
        if oa < ob {
            strictly_better = true;
        }
    }
    strictly_better
}

/// Fast non-dominated sorting (`O(M N^2)`), assigning `Individual::rank` and returning front index lists.
pub fn fast_nondominated_sort(pop: &mut [Individual]) -> Vec<Vec<usize>> {
    let n = pop.len();
    if n == 0 {
        return Vec::new();
    }
    let mut s_sets: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut n_dom = vec![0usize; n];
    let mut fronts: Vec<Vec<usize>> = vec![Vec::new()];

    for p in 0..n {
        for q in (p + 1)..n {
            if deb_dominates(&pop[p], &pop[q]) {
                s_sets[p].push(q);
                n_dom[q] += 1;
            } else if deb_dominates(&pop[q], &pop[p]) {
                s_sets[q].push(p);
                n_dom[p] += 1;
            }
        }
        if n_dom[p] == 0 {
            pop[p].rank = 0;
            fronts[0].push(p);
        }
    }

    let mut i = 0usize;
    while i < fronts.len() && !fronts[i].is_empty() {
        let mut next = Vec::new();
        for &p in &fronts[i] {
            for &q in &s_sets[p] {
                n_dom[q] = n_dom[q].saturating_sub(1);
                if n_dom[q] == 0 {
                    pop[q].rank = i + 1;
                    next.push(q);
                }
            }
        }
        if !next.is_empty() {
            fronts.push(next);
        }
        i += 1;
    }
    fronts
}

/// Assigns crowding distance to individuals belonging to `front`.
pub fn assign_crowding_distance(pop: &mut [Individual], front: &[usize]) {
    let k_len = front.len();
    if k_len == 0 {
        return;
    }
    for &idx in front {
        pop[idx].crowding = 0.0;
    }
    if k_len <= 2 {
        for &idx in front {
            pop[idx].crowding = f64::INFINITY;
        }
        return;
    }
    let m_obj = pop[front[0]].obj.len();
    let mut order = front.to_vec();
    for m in 0..m_obj {
        order.sort_by(|&a, &b| pop[a].obj[m].total_cmp(&pop[b].obj[m]));
        let fmin = pop[order[0]].obj[m];
        let fmax = pop[order[k_len - 1]].obj[m];
        pop[order[0]].crowding = f64::INFINITY;
        pop[order[k_len - 1]].crowding = f64::INFINITY;
        let span = fmax - fmin;
        if span <= 1e-30 {
            continue;
        }
        for i in 1..(k_len - 1) {
            if pop[order[i]].crowding.is_finite() {
                pop[order[i]].crowding +=
                    (pop[order[i + 1]].obj[m] - pop[order[i - 1]].obj[m]) / span;
            }
        }
    }
}

fn tournament_select<'a>(pop: &'a [Individual], rng: &mut impl Rng) -> &'a Individual {
    let a = rng.random_range(0..pop.len());
    let b = rng.random_range(0..pop.len());
    let pa = &pop[a];
    let pb = &pop[b];
    if pa.rank < pb.rank {
        pa
    } else if pb.rank < pa.rank {
        pb
    } else if pa.crowding > pb.crowding {
        pa
    } else {
        pb
    }
}

/// Simulated Binary Crossover (SBX, Deb & Agrawal 1995) inside `[0, 1]^d`.
fn sbx_crossover(p1: &[f64], p2: &[f64], eta_c: f64, rng: &mut impl Rng) -> (Vec<f64>, Vec<f64>) {
    let d = p1.len();
    let mut c1 = p1.to_vec();
    let mut c2 = p2.to_vec();
    if rng.random::<f64>() > 0.9 {
        return (c1, c2);
    }
    for i in 0..d {
        if rng.random::<f64>() > 0.5 {
            continue;
        }
        let (y1, y2) = if p1[i] <= p2[i] {
            (p1[i], p2[i])
        } else {
            (p2[i], p1[i])
        };
        if (y2 - y1).abs() < 1e-14 {
            continue;
        }
        let sbx_betaq = |beta: f64, u: f64| -> f64 {
            let alpha = 2.0 - beta.powf(-(eta_c + 1.0));
            if u <= 1.0 / alpha {
                (u * alpha).powf(1.0 / (eta_c + 1.0))
            } else {
                (1.0 / (2.0 - u * alpha).max(1e-30)).powf(1.0 / (eta_c + 1.0))
            }
        };
        let u: f64 = rng.random();
        let span = y2 - y1;
        let beta1 = 1.0 + 2.0 * y1 / span;
        let beta2 = 1.0 + 2.0 * (1.0 - y2) / span;
        let betaq1 = sbx_betaq(beta1, u);
        let betaq2 = sbx_betaq(beta2, u);
        let mut x1 = (0.5 * ((y1 + y2) - betaq1 * span)).clamp(0.0, 1.0);
        let mut x2 = (0.5 * ((y1 + y2) + betaq2 * span)).clamp(0.0, 1.0);
        if rng.random::<f64>() < 0.5 {
            std::mem::swap(&mut x1, &mut x2);
        }
        c1[i] = x1;
        c2[i] = x2;
    }
    (c1, c2)
}

/// Single-coordinate polynomial mutation (Deb & Goyal 1996) inside `[0, 1]`.
fn poly_mutate_coord(y: f64, eta_m: f64, rnd: f64) -> f64 {
    let delta1 = y;
    let delta2 = 1.0 - y;
    let mut_pow = 1.0 / (eta_m + 1.0);
    let deltaq = if rnd < 0.5 {
        let xy = 1.0 - delta1;
        let val = 2.0 * rnd + (1.0 - 2.0 * rnd) * xy.powf(eta_m + 1.0);
        val.powf(mut_pow) - 1.0
    } else {
        let xy = 1.0 - delta2;
        let val = 2.0 * (1.0 - rnd) + 2.0 * (rnd - 0.5) * xy.powf(eta_m + 1.0);
        1.0 - val.powf(mut_pow)
    };
    (y + deltaq).clamp(0.0, 1.0)
}

/// Polynomial mutation (Deb & Goyal 1996) inside `[0, 1]^d`.
fn poly_mutation(x: &mut [f64], eta_m: f64, rng: &mut impl Rng) {
    let d = x.len();
    if d == 0 {
        return;
    }
    let pm = 1.0 / d as f64;
    for xi in x.iter_mut() {
        if rng.random::<f64>() >= pm {
            continue;
        }
        let rnd: f64 = rng.random();
        *xi = poly_mutate_coord(*xi, eta_m, rnd);
    }
}

fn coords_close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= 1e-15)
}

fn force_mutate_if_duplicate(
    child: &mut [f64],
    p1: &[f64],
    p2: &[f64],
    eta_m: f64,
    rng: &mut impl Rng,
) {
    let d = child.len();
    if d == 0 || (!coords_close(child, p1) && !coords_close(child, p2)) {
        return;
    }
    for _ in 0..8 {
        let idx = rng.random_range(0..d);
        let mut rnd: f64 = rng.random();
        if (rnd - 0.5).abs() < 1e-6 {
            rnd = if rnd < 0.5 { 0.25 } else { 0.75 };
        }
        if child[idx] <= 1e-12 && rnd < 0.5 {
            rnd = 1.0 - rnd;
        } else if child[idx] >= 1.0 - 1e-12 && rnd >= 0.5 {
            rnd = 1.0 - rnd;
        }
        let orig = child[idx];
        let mutated = poly_mutate_coord(orig, eta_m, rnd);
        if (mutated - orig).abs() > 1e-12 {
            child[idx] = mutated;
            if !coords_close(child, p1) && !coords_close(child, p2) {
                return;
            }
        }
    }
}

/// Exact 2D hypervolume for minimization points relative to `ref_pt`.
pub fn hypervolume_2d(pts: &[(f64, f64)], ref_pt: (f64, f64)) -> f64 {
    let mut filt: Vec<(f64, f64)> = pts
        .iter()
        .copied()
        .filter(|&(x, y)| x < ref_pt.0 && y < ref_pt.1)
        .collect();
    filt.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut hv = 0.0;
    let mut cur_y = ref_pt.1;
    for (x, y) in filt {
        if y < cur_y {
            hv += (ref_pt.0 - x) * (cur_y - y);
            cur_y = y;
        }
    }
    hv
}

/// Exact 3D hypervolume via ascending z-slice 2D skyline integration.
pub fn hypervolume_3d(pts: &[(f64, f64, f64)], ref_pt: (f64, f64, f64)) -> f64 {
    let mut filt: Vec<(f64, f64, f64)> = pts
        .iter()
        .copied()
        .filter(|&(x, y, z)| x < ref_pt.0 && y < ref_pt.1 && z < ref_pt.2)
        .collect();
    if filt.is_empty() {
        return 0.0;
    }
    filt.sort_by(|a, b| a.2.total_cmp(&b.2));
    let mut hv = 0.0;
    let mut active_2d = Vec::with_capacity(filt.len());
    for i in 0..filt.len() {
        let (x, y, z) = filt[i];
        active_2d.push((x, y));
        let z_next = if i + 1 < filt.len() {
            filt[i + 1].2
        } else {
            ref_pt.2
        };
        let dz = z_next - z;
        if dz > 0.0 {
            hv += dz * hypervolume_2d(&active_2d, (ref_pt.0, ref_pt.1));
        }
    }
    hv
}

/// Computes dominated hypervolume for minimization objective vectors `pts` relative to `ref_pt`.
/// Exact for `K <= 3`, deterministic Sobol QMC integration for `K >= 4`.
pub fn hypervolume(pts: &[Vec<f64>], ref_pt: &[f64]) -> f64 {
    let k = ref_pt.len();
    if k == 0 || pts.is_empty() {
        return 0.0;
    }
    if k == 1 {
        let best = pts
            .iter()
            .filter(|p| p[0] < ref_pt[0])
            .map(|p| p[0])
            .fold(f64::INFINITY, f64::min);
        return if best < ref_pt[0] {
            ref_pt[0] - best
        } else {
            0.0
        };
    }
    if k == 2 {
        let p2: Vec<(f64, f64)> = pts.iter().map(|p| (p[0], p[1])).collect();
        return hypervolume_2d(&p2, (ref_pt[0], ref_pt[1]));
    }
    if k == 3 {
        let p3: Vec<(f64, f64, f64)> = pts.iter().map(|p| (p[0], p[1], p[2])).collect();
        return hypervolume_3d(&p3, (ref_pt[0], ref_pt[1], ref_pt[2]));
    }

    // K >= 4: deterministic Sobol QMC over [min_pts, ref_pt]
    let valid: Vec<&Vec<f64>> = pts
        .iter()
        .filter(|p| (0..k).all(|j| p[j] < ref_pt[j]))
        .collect();
    if valid.is_empty() {
        return 0.0;
    }
    let mut lo = vec![f64::INFINITY; k];
    for p in &valid {
        for j in 0..k {
            lo[j] = lo[j].min(p[j]);
        }
    }
    let mut box_vol = 1.0f64;
    for j in 0..k {
        let span = ref_pt[j] - lo[j];
        if span <= 0.0 {
            return 0.0;
        }
        box_vol *= span;
    }
    let n_qmc = 8192usize;
    let mut sobol = SobolSeq::new(k, false, 1337);
    sobol.skip(1);
    let mut hits = 0usize;
    for _ in 0..n_qmc {
        let u = sobol.next_point();
        let sample: Vec<f64> = (0..k).map(|j| lo[j] + u[j] * (ref_pt[j] - lo[j])).collect();
        if valid
            .iter()
            .any(|p| (0..k).all(|j| p[j] <= sample[j]))
        {
            hits += 1;
        }
    }
    box_vol * (hits as f64 / n_qmc as f64)
}

/// Computes dominated hypervolume improvement `HV(pareto_pts U {y}, ref_pt) - HV(pareto_pts, ref_pt)`
/// for minimization objectives. Exact for `K <= 3`, direct single-box Sobol QMC over `[y, ref_pt]` for `K >= 4`.
pub fn hypervolume_improvement(pareto_pts: &[Vec<f64>], y: &[f64], ref_pt: &[f64]) -> f64 {
    let k = ref_pt.len();
    if k == 0 || y.len() != k {
        return 0.0;
    }
    for j in 0..k {
        if !y[j].is_finite() || !ref_pt[j].is_finite() || y[j] >= ref_pt[j] {
            return 0.0;
        }
    }
    if pareto_pts.iter().any(|p| {
        p.len() >= k && p[..k].iter().all(|v| v.is_finite()) && (0..k).all(|j| p[j] <= y[j])
    }) {
        return 0.0;
    }
    let box_vol: f64 = (0..k).map(|j| ref_pt[j] - y[j]).product();
    if !box_vol.is_finite() || box_vol <= 0.0 {
        return 0.0;
    }

    if k <= 3 {
        let clipped: Vec<Vec<f64>> = pareto_pts
            .iter()
            .filter(|p| {
                p.len() >= k
                    && p[..k].iter().all(|v| v.is_finite())
                    && (0..k).all(|j| p[j] < ref_pt[j])
            })
            .map(|p| (0..k).map(|j| p[j].max(y[j])).collect())
            .collect();
        if clipped.is_empty() {
            return box_vol;
        }
        return (box_vol - hypervolume(&clipped, ref_pt)).max(0.0);
    }

    let has_valid = pareto_pts.iter().any(|p| {
        p.len() >= k && p[..k].iter().all(|v| v.is_finite()) && (0..k).all(|j| p[j] < ref_pt[j])
    });
    if !has_valid {
        return box_vol;
    }
    let mut sobol = SobolSeq::new(k, false, 1337);
    sobol.skip(1);
    let qmc_unit = sobol.draw(8192);
    hypervolume_improvement_with_qmc(pareto_pts, y, ref_pt, &qmc_unit)
}

/// Computes dominated hypervolume improvement using a pre-generated unit `[0, 1)^K` QMC pool for `K >= 4`.
/// Exact for `K <= 3`; for `K >= 4`, integrates directly over `[y, ref_pt]` (`box_vol * undominated_frac`)
/// to avoid box-mismatch cancellation.
pub fn hypervolume_improvement_with_qmc(
    pareto_pts: &[Vec<f64>],
    y: &[f64],
    ref_pt: &[f64],
    qmc_unit: &[Vec<f64>],
) -> f64 {
    let k = ref_pt.len();
    if k <= 3 {
        return hypervolume_improvement(pareto_pts, y, ref_pt);
    }
    if y.len() != k {
        return 0.0;
    }
    for j in 0..k {
        if !y[j].is_finite() || !ref_pt[j].is_finite() || y[j] >= ref_pt[j] {
            return 0.0;
        }
    }
    if pareto_pts.iter().any(|p| {
        p.len() >= k && p[..k].iter().all(|v| v.is_finite()) && (0..k).all(|j| p[j] <= y[j])
    }) {
        return 0.0;
    }
    let box_vol: f64 = (0..k).map(|j| ref_pt[j] - y[j]).product();
    if !box_vol.is_finite() || box_vol <= 0.0 {
        return 0.0;
    }

    let valid: Vec<&Vec<f64>> = pareto_pts
        .iter()
        .filter(|p| {
            p.len() >= k && p[..k].iter().all(|v| v.is_finite()) && (0..k).all(|j| p[j] < ref_pt[j])
        })
        .collect();
    if valid.is_empty() {
        return box_vol;
    }
    if qmc_unit.is_empty() {
        return 0.0;
    }

    let span: Vec<f64> = (0..k).map(|j| ref_pt[j] - y[j]).collect();
    let mut undominated = 0usize;
    let mut used = 0usize;
    for u in qmc_unit {
        if u.len() < k {
            continue;
        }
        used += 1;
        let is_dom = valid
            .iter()
            .any(|p| (0..k).all(|j| p[j] <= y[j] + u[j] * span[j]));
        if !is_dom {
            undominated += 1;
        }
    }
    if used == 0 {
        return 0.0;
    }
    box_vol * (undominated as f64 / used as f64)
}

/// Stateful NSGA-II ask-tell optimizer operating on `[0, 1]^d`.
#[derive(Clone, Debug)]
pub struct Nsga2Solver {
    pub dim: usize,
    pub pop_size: usize,
    population: Vec<Individual>,
    offspring_x: Vec<Vec<f64>>,
    rng: ChaCha8Rng,
    initialized: bool,
}

impl Nsga2Solver {
    pub fn new(dim: usize, pop_size: usize, seed: u64) -> Self {
        let pop_size = pop_size.max(8);
        let init_x = maximin_lhs(pop_size, dim, seed);
        Self {
            dim,
            pop_size,
            population: Vec::new(),
            offspring_x: init_x,
            rng: ChaCha8Rng::seed_from_u64(seed ^ 0x5555_5555_5555_5555),
            initialized: false,
        }
    }

    pub fn ask(&self) -> Vec<Vec<f64>> {
        self.offspring_x.clone()
    }

    pub fn tell(&mut self, objs: Vec<Vec<f64>>, cons: Vec<Vec<f64>>) {
        let mut batch: Vec<Individual> = self
            .offspring_x
            .iter()
            .zip(objs)
            .zip(cons)
            .map(|((x, o), c)| Individual::new(x.clone(), o, c))
            .collect();

        if !self.initialized {
            self.population = batch;
            self.initialized = true;
        } else {
            self.population.append(&mut batch);
        }

        let fronts = fast_nondominated_sort(&mut self.population);
        let mut next_pop = Vec::with_capacity(self.pop_size);
        for front in fronts {
            assign_crowding_distance(&mut self.population, &front);
            if next_pop.len() + front.len() <= self.pop_size {
                for idx in front {
                    next_pop.push(self.population[idx].clone());
                }
            } else {
                let mut sorted_front = front;
                sorted_front.sort_by(|&a, &b| {
                    self.population[b]
                        .crowding
                        .total_cmp(&self.population[a].crowding)
                });
                let rem = self.pop_size - next_pop.len();
                for idx in sorted_front.into_iter().take(rem) {
                    next_pop.push(self.population[idx].clone());
                }
                break;
            }
        }
        self.population = next_pop;
        // Re-sort parent population so tournament selection uses valid ranks & crowding
        let fronts = fast_nondominated_sort(&mut self.population);
        for front in &fronts {
            assign_crowding_distance(&mut self.population, front);
        }

        // Produce offspring via binary tournament + SBX + polynomial mutation
        let mut next_x = Vec::with_capacity(self.pop_size);
        while next_x.len() < self.pop_size {
            let p1 = tournament_select(&self.population, &mut self.rng);
            let p2 = tournament_select(&self.population, &mut self.rng);
            let (mut c1, mut c2) = sbx_crossover(&p1.x, &p2.x, 15.0, &mut self.rng);
            poly_mutation(&mut c1, 20.0, &mut self.rng);
            poly_mutation(&mut c2, 20.0, &mut self.rng);
            force_mutate_if_duplicate(&mut c1, &p1.x, &p2.x, 20.0, &mut self.rng);
            force_mutate_if_duplicate(&mut c2, &p1.x, &p2.x, 20.0, &mut self.rng);
            next_x.push(c1);
            if next_x.len() < self.pop_size {
                next_x.push(c2);
            }
        }
        self.offspring_x = next_x;
    }

    pub fn population(&self) -> &[Individual] {
        &self.population
    }
}
