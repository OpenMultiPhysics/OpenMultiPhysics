//! Deterministic `0..S-1` `f64` cross-subdomain reductions.

/// Reduces per-subdomain `max |u|` in deterministic `0..S-1` order, propagating `NaN` immediately.
pub fn reduce_max_speed(per_domain: &[f32]) -> f32 {
    let mut max_u = 0.0_f32;
    for &v in per_domain {
        if v.is_nan() {
            return f32::NAN;
        }
        if v > max_u {
            max_u = v;
        }
    }
    max_u
}

/// Reduces `(force, torque, sample_count)` for one rigid/posed object across sub-domains.
pub fn reduce_obj_forces(per_domain: &[([f64; 3], [f64; 3], u64)]) -> ([f64; 3], [f64; 3], u64) {
    let mut sum_f = [0.0_f64; 3];
    let mut sum_t = [0.0_f64; 3];
    let mut sum_n = 0_u64;
    for &(f, tq, n) in per_domain {
        for a in 0..3 {
            sum_f[a] += f[a];
            sum_t[a] += tq[a];
        }
        sum_n += n;
    }
    (sum_f, sum_t, sum_n)
}

/// Elementwise `f64` sum of per-subdomain `BUDGET` channel vectors in `0..S-1` order.
pub fn reduce_budget_vals(per_domain: &[Vec<f64>]) -> Vec<f64> {
    let Some(first) = per_domain.first() else {
        return Vec::new();
    };
    let len = per_domain.iter().map(Vec::len).max().unwrap_or(first.len());
    let mut out = vec![0.0_f64; len];
    for vals in per_domain {
        for (dst, &src) in out.iter_mut().zip(vals.iter()) {
            *dst += src;
        }
    }
    out
}

/// Deterministic `0..S-1` `f64` sum of per-subdomain heat totals.
pub fn reduce_heat(per_domain: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for &q in per_domain {
        sum += q;
    }
    sum
}

/// Deterministic `0..S-1` `(min_T, max_T)` reduction across sub-domains (propagates `NaN`).
pub fn reduce_trange(per_domain: &[(f64, f64)]) -> (f64, f64) {
    let Some(&(mut t_min, mut t_max)) = per_domain.first() else {
        return (0.0, 0.0);
    };
    for &(lo, hi) in &per_domain[1..] {
        t_min = if t_min.is_nan() || lo.is_nan() { f64::NAN } else { t_min.min(lo) };
        t_max = if t_max.is_nan() || hi.is_nan() { f64::NAN } else { t_max.max(hi) };
    }
    (t_min, t_max)
}

/// Deterministic `0..S-1` `(rho_min, rho_max, ma_max)` reduction across sub-domains (propagates `NaN`).
pub fn reduce_comp_extrema(per_domain: &[(f64, f64, f64)]) -> (f64, f64, f64) {
    let Some(&(mut r_min, mut r_max, mut ma_max)) = per_domain.first() else {
        return (0.0, 0.0, 0.0);
    };
    for &(lo, hi, ma) in &per_domain[1..] {
        r_min = if r_min.is_nan() || lo.is_nan() { f64::NAN } else { r_min.min(lo) };
        r_max = if r_max.is_nan() || hi.is_nan() { f64::NAN } else { r_max.max(hi) };
        ma_max = if ma_max.is_nan() || ma.is_nan() { f64::NAN } else { ma_max.max(ma) };
    }
    (r_min, r_max, ma_max)
}

/// Reduces scalar `(substeps, fluxes, inflows)` across sub-domains: `max` substeps and
/// deterministic `0..S-1` `f64` sum of boundary fluxes and inflows.
pub fn reduce_scal(per_domain: &[(u32, Vec<f64>, Vec<f64>)]) -> (u32, Vec<f64>, Vec<f64>) {
    if per_domain.is_empty() {
        return (0, Vec::new(), Vec::new());
    }
    let mut max_sub = 0_u32;
    let fl_len = per_domain.iter().map(|v| v.1.len()).max().unwrap_or(0);
    let in_len = per_domain.iter().map(|v| v.2.len()).max().unwrap_or(0);
    let mut fl_sum = vec![0.0_f64; fl_len];
    let mut in_sum = vec![0.0_f64; in_len];
    for (sub, fl, fin) in per_domain {
        max_sub = max_sub.max(*sub);
        for (dst, &src) in fl_sum.iter_mut().zip(fl.iter()) {
            *dst += src;
        }
        for (dst, &src) in in_sum.iter_mut().zip(fin.iter()) {
            *dst += src;
        }
    }
    (max_sub, fl_sum, in_sum)
}

/// Reduces chemistry `(sub_max, burned)` across sub-domains: `max` substeps and deterministic
/// `0..S-1` `f64` sum of burned species masses.
pub fn reduce_chem(per_domain: &[(f32, Vec<f64>)]) -> (f32, Vec<f64>) {
    if per_domain.is_empty() {
        return (0.0, Vec::new());
    }
    let mut max_sub = 0.0_f32;
    let len = per_domain.iter().map(|v| v.1.len()).max().unwrap_or(0);
    let mut burned = vec![0.0_f64; len];
    for (sub, b) in per_domain {
        if sub.is_nan() {
            max_sub = f32::NAN;
        } else if !max_sub.is_nan() && *sub > max_sub {
            max_sub = *sub;
        }
        for (dst, &src) in burned.iter_mut().zip(b.iter()) {
            *dst += src;
        }
    }
    (max_sub, burned)
}

/// Reduces IBM `(force, torque)` contributions across sub-domains in deterministic `0..S-1` order.
pub fn reduce_ibm_force_torque(per_domain: &[([f64; 3], [f64; 3])]) -> ([f64; 3], [f64; 3]) {
    let mut sum_f = [0.0_f64; 3];
    let mut sum_t = [0.0_f64; 3];
    for &(f, tq) in per_domain {
        for a in 0..3 {
            sum_f[a] += f[a];
            sum_t[a] += tq[a];
        }
    }
    (sum_f, sum_t)
}

/// Reduces IBM enclosed fluid `(vol, momentum, angular_momentum)` across sub-domains.
pub fn reduce_ibm_enclosed(per_domain: &[(f64, [f64; 3], [f64; 3])]) -> (f64, [f64; 3], [f64; 3]) {
    let mut vol = 0.0_f64;
    let mut p = [0.0_f64; 3];
    let mut l = [0.0_f64; 3];
    for &(dv, dp, dl) in per_domain {
        vol += dv;
        for a in 0..3 {
            p[a] += dp[a];
            l[a] += dl[a];
        }
    }
    (vol, p, l)
}

/// Deterministically reduces `(liquid_volume, liquid_mass, interface_area)` across sub-domains
/// in `0..S-1` order in `f64`.
pub fn reduce_fs_metrics(per_domain: &[(f64, f64, f64)]) -> (f64, f64, f64) {
    let mut vol = 0.0_f64;
    let mut mass = 0.0_f64;
    let mut area = 0.0_f64;
    for &(dv, dm, da) in per_domain {
        vol += dv;
        mass += dm;
        area += da;
    }
    (vol, mass, area)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_speed_handles_empty_normal_and_nan() {
        assert_eq!(reduce_max_speed(&[]), 0.0);
        assert_eq!(reduce_max_speed(&[0.05, 0.12, 0.09]), 0.12);
        assert!(reduce_max_speed(&[0.05, f32::NAN, 0.2]).is_nan());
    }

    #[test]
    fn trange_handles_empty_and_minmax() {
        assert_eq!(reduce_trange(&[]), (0.0, 0.0));
        assert_eq!(reduce_trange(&[(0.98, 1.05), (0.95, 1.02), (0.99, 1.12)]), (0.95, 1.12));
        let (lo, hi) = reduce_trange(&[(1.0, 1.1), (f64::NAN, 1.2)]);
        assert!(lo.is_nan());
        assert_eq!(hi, 1.2);
    }

    #[test]
    fn deterministic_summations_preserve_order_and_handle_empty() {
        assert_eq!(reduce_budget_vals(&[]), Vec::<f64>::new());
        assert_eq!(reduce_budget_vals(&[vec![1.0, 2.0], vec![3.5, 4.5]]), vec![4.5, 6.5]);
        assert_eq!(reduce_heat(&[]), 0.0);
        assert_eq!(reduce_heat(&[1.25, -0.5, 0.75]), 1.5);

        assert_eq!(reduce_obj_forces(&[]), ([0.0; 3], [0.0; 3], 0));
        assert_eq!(
            reduce_obj_forces(&[([1.0, 2.0, 3.0], [0.1, 0.2, 0.3], 4), ([-0.5, 1.0, 2.0], [0.4, -0.1, 0.2], 6),]),
            ([0.5, 3.0, 5.0], [0.5, 0.1, 0.5], 10)
        );

        assert_eq!(reduce_scal(&[]), (0, Vec::new(), Vec::new()));
        assert_eq!(
            reduce_scal(&[(4, vec![1.0, 2.0], vec![0.5]), (8, vec![2.5, -0.5], vec![1.5]),]),
            (8, vec![3.5, 1.5], vec![2.0])
        );

        assert_eq!(reduce_chem(&[]), (0.0, Vec::new()));
        assert_eq!(reduce_chem(&[(3.0, vec![1.0, 2.0]), (7.0, vec![0.5, 1.5])]), (7.0, vec![1.5, 3.5]));
        assert!(reduce_chem(&[(f32::NAN, vec![1.0]), (2.0, vec![2.0])]).0.is_nan());

        assert_eq!(
            reduce_ibm_force_torque(&[([1.0, -1.0, 0.0], [0.2, 0.3, 0.4]), ([2.0, 1.0, 0.5], [0.1, -0.1, 0.0])]),
            ([3.0, 0.0, 0.5], [0.30000000000000004, 0.19999999999999998, 0.4])
        );
        assert_eq!(
            reduce_ibm_enclosed(&[(10.0, [1.0, 2.0, 3.0], [0.5, 0.5, 0.5]), (5.0, [-1.0, 1.0, 0.0], [0.5, -0.5, 0.0])]),
            (15.0, [0.0, 3.0, 3.0], [1.0, 0.0, 0.5])
        );
        assert_eq!(reduce_fs_metrics(&[(12.5, 12.4, 3.2), (7.5, 7.6, 2.8)]), (20.0, 20.0, 6.0));
    }
}
