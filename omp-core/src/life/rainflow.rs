//! ASTM E1049-85 cycle counting: reversal (peak-valley) extraction with an optional gate, the
//! three-point rainflow algorithm of E1049 section 5.4.4 and the four-point variant of Amzallag et
//! al. (1994), both with the residue counted as half cycles.
//!
//! A cycle is a closed stress-strain hysteresis loop of range $\Delta S$ (peak-to-peak, always
//! positive) and mean $S_m = (S_{max} + S_{min})/2$. A half cycle (count 0.5) is an unclosed branch
//! of the residue. For a sequence of $N_r$ reversals the counts always add up to
//! $\sum n_i = (N_r - 1)/2$.
//!
//! ## Three-point rule (E1049 Fig. 6)
//! Reversals are pushed on a stack. With the three newest points $P_{n-2}, P_{n-1}, P_n$ and the
//! ranges $Y = |P_{n-1} - P_{n-2}|$ (older) and $X = |P_n - P_{n-1}|$ (newer): while $X \ge Y$,
//! range $Y$ is counted. If $Y$ contains the starting point of the stack it is a half cycle and
//! only the first point is discarded; otherwise it is a full cycle and the two points of $Y$ are
//! removed. The residue left on the stack is counted as half cycles, one per consecutive pair.

/// One counted cycle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cycle {
    /// peak-to-peak range, same unit as the signal
    pub range: f64,
    /// mean of the cycle `(max + min) / 2`
    pub mean: f64,
    /// 1.0 for a closed cycle, 0.5 for a half cycle
    pub count: f64,
    /// index into the input signal of the point at which the cycle was closed (half cycles of the
    /// residue: the later point of the branch); damage histories use it
    pub end: usize,
}

impl Cycle {
    /// Stress amplitude `range / 2`.
    pub fn amplitude(&self) -> f64 {
        0.5 * self.range
    }
}

/// Turning points of `x` as `(sample index, value)`. The first and the last sample are always
/// kept (ASTM E1049 counts the start and end of a history as reversals). A change smaller than or
/// equal to `gate` (hysteresis filter, same unit as the signal) is not a reversal; with `gate = 0`
/// every strict change of direction is one and plateaus are ignored. Non-finite samples are skipped.
pub fn reversals(x: &[f64], gate: f64) -> Vec<(usize, f64)> {
    let gate = gate.max(0.0);
    let mut it = x.iter().copied().enumerate().filter(|(_, v)| v.is_finite());
    let Some(first) = it.next() else {
        return vec![];
    };
    let mut out = vec![first];
    let mut ext = first;
    let mut dir = 0i8;
    for (i, v) in it {
        match dir {
            0 => {
                if (v - ext.1).abs() > gate {
                    dir = if v > ext.1 { 1 } else { -1 };
                    ext = (i, v);
                }
            }
            1 => {
                if v > ext.1 {
                    ext = (i, v);
                } else if ext.1 - v > gate {
                    out.push(ext);
                    dir = -1;
                    ext = (i, v);
                }
            }
            _ => {
                if v < ext.1 {
                    ext = (i, v);
                } else if v - ext.1 > gate {
                    out.push(ext);
                    dir = 1;
                    ext = (i, v);
                }
            }
        }
    }
    if dir != 0 {
        out.push(ext);
    }
    out
}

/// Pairs of the residue are half cycles.
fn residue(stack: &[(usize, f64)], out: &mut Vec<Cycle>) {
    for w in stack.windows(2) {
        let range = (w[1].1 - w[0].1).abs();
        if range > 0.0 {
            out.push(Cycle { range, mean: 0.5 * (w[1].1 + w[0].1), count: 0.5, end: w[1].0 });
        }
    }
}

/// ASTM E1049 three-point rainflow count of the signal `x` (gate see [`reversals`]).
pub fn rainflow(x: &[f64], gate: f64) -> Vec<Cycle> {
    rainflow_reversals(&reversals(x, gate))
}

/// Three-point rainflow count of a list of reversals.
pub fn rainflow_reversals(rev: &[(usize, f64)]) -> Vec<Cycle> {
    let mut stack: Vec<(usize, f64)> = Vec::with_capacity(rev.len());
    let mut out = Vec::new();
    for &p in rev {
        stack.push(p);
        while stack.len() >= 3 {
            let n = stack.len();
            let x = (stack[n - 1].1 - stack[n - 2].1).abs();
            let y = (stack[n - 2].1 - stack[n - 3].1).abs();
            if x < y {
                break;
            }
            let mean = 0.5 * (stack[n - 2].1 + stack[n - 3].1);
            let end = stack[n - 1].0;
            if n == 3 {
                // Y contains the starting point: half cycle, drop the starting point
                if y > 0.0 {
                    out.push(Cycle { range: y, mean, count: 0.5, end });
                }
                stack.remove(0);
            } else {
                if y > 0.0 {
                    out.push(Cycle { range: y, mean, count: 1.0, end });
                }
                stack.remove(n - 2);
                stack.remove(n - 3);
            }
        }
    }
    residue(&stack, &mut out);
    out
}

/// Four-point rainflow count (Amzallag et al.): the inner range of four consecutive points that
/// does not exceed both outer ranges is a closed cycle. The remaining stack is the residue.
pub fn rainflow_four_point(x: &[f64], gate: f64) -> Vec<Cycle> {
    let rev = reversals(x, gate);
    let mut stack: Vec<(usize, f64)> = Vec::with_capacity(rev.len());
    let mut out = Vec::new();
    for p in rev {
        stack.push(p);
        while stack.len() >= 4 {
            let n = stack.len();
            let (a, b, c, d) = (stack[n - 4].1, stack[n - 3].1, stack[n - 2].1, stack[n - 1].1);
            let inner = (c - b).abs();
            if inner <= (b - a).abs() && inner <= (d - c).abs() {
                if inner > 0.0 {
                    out.push(Cycle { range: inner, mean: 0.5 * (b + c), count: 1.0, end: stack[n - 1].0 });
                }
                stack.remove(n - 3);
                stack.remove(n - 3);
            } else {
                break;
            }
        }
    }
    residue(&stack, &mut out);
    out
}

/// One counted cycle with timing information (`start`, `end`, heating/loading leg `t_on_s`,
/// cooling/unloading leg `t_off_s`) for pulse-duration-sensitive models such as Bayerer (CIPS 2008).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimedCycle {
    /// peak-to-peak range, same unit as the signal
    pub range: f64,
    /// mean of the cycle `(max + min) / 2`
    pub mean: f64,
    /// 1.0 for a closed cycle, 0.5 for a half cycle
    pub count: f64,
    /// sample index in the input signal where the cycle started
    pub start: usize,
    /// sample index in the input signal where the cycle closed
    pub end: usize,
    /// duration of the rising (heating / loading) branch [s]
    pub t_on_s: f64,
    /// duration of the falling (cooling / unloading) branch [s]
    pub t_off_s: f64,
}

impl TimedCycle {
    /// Amplitude `range / 2`.
    pub fn amplitude(&self) -> f64 {
        0.5 * self.range
    }
    /// Valley (minimum) value `mean - range / 2`.
    pub fn min_val(&self) -> f64 {
        self.mean - 0.5 * self.range
    }
    /// Peak (maximum) value `mean + range / 2`.
    pub fn max_val(&self) -> f64 {
        self.mean + 0.5 * self.range
    }
    /// Plain untimed [`Cycle`] projection.
    pub fn as_cycle(&self) -> Cycle {
        Cycle { range: self.range, mean: self.mean, count: self.count, end: self.end }
    }
}

fn push_timed_half(t: &[f64], a: (usize, f64), b: (usize, f64), end_idx: usize, out: &mut Vec<TimedCycle>) {
    let range = (b.1 - a.1).abs();
    if range <= 0.0 {
        return;
    }
    let dt = (t.get(b.0).copied().unwrap_or(0.0) - t.get(a.0).copied().unwrap_or(0.0)).max(0.0);
    let (t_on_s, t_off_s) = if b.1 >= a.1 { (dt, 0.0) } else { (0.0, dt) };
    out.push(TimedCycle {
        range,
        mean: 0.5 * (a.1 + b.1),
        count: 0.5,
        start: a.0,
        end: end_idx,
        t_on_s,
        t_off_s,
    });
}

fn push_timed_full(
    t_a: f64,
    t_b: f64,
    t_c: f64,
    a: (usize, f64),
    b: (usize, f64),
    c_idx: usize,
    out: &mut Vec<TimedCycle>,
) {
    let range = (b.1 - a.1).abs();
    if range <= 0.0 {
        return;
    }
    let dt01 = (t_b - t_a).max(0.0);
    let dt12 = (t_c - t_b).max(0.0);
    let (t_on_s, t_off_s) = if b.1 >= a.1 { (dt01, dt12) } else { (dt12, dt01) };
    out.push(TimedCycle {
        range,
        mean: 0.5 * (a.1 + b.1),
        count: 1.0,
        start: a.0,
        end: c_idx,
        t_on_s,
        t_off_s,
    });
}

/// ASTM E1049 three-point rainflow count preserving per-cycle heating (`t_on_s`) and cooling
/// (`t_off_s`) leg durations from sample times `t` [s].
pub fn rainflow_timed(t: &[f64], y: &[f64], gate: f64) -> Vec<TimedCycle> {
    let n_sig = t.len().min(y.len());
    if n_sig < 2 {
        return vec![];
    }
    let rev = reversals(&y[..n_sig], gate);
    let mut stack: Vec<(usize, f64)> = Vec::with_capacity(rev.len());
    let mut out = Vec::new();
    for &p in &rev {
        stack.push(p);
        while stack.len() >= 3 {
            let n = stack.len();
            let x = (stack[n - 1].1 - stack[n - 2].1).abs();
            let r_y = (stack[n - 2].1 - stack[n - 3].1).abs();
            if x < r_y {
                break;
            }
            let p0 = stack[n - 3];
            let p1 = stack[n - 2];
            let p2 = stack[n - 1];
            if n == 3 {
                push_timed_half(t, p0, p1, p2.0, &mut out);
                stack.remove(0);
            } else {
                push_timed_full(t[p0.0], t[p1.0], t[p2.0], p0, p1, p2.0, &mut out);
                stack.remove(n - 2);
                stack.remove(n - 3);
            }
        }
    }
    for w in stack.windows(2) {
        push_timed_half(t, w[0], w[1], w[1].0, &mut out);
    }
    out
}

/// Periodic ASTM E1049 / Downing–Socie rainflow count for a steady-state periodic segment:
/// reorders the history to start and end at the global maximum so every hysteresis loop closes
/// cleanly with zero half-cycle truncation artifacts.
pub fn rainflow_timed_periodic(t: &[f64], y: &[f64], gate: f64) -> Vec<TimedCycle> {
    let n_sig = t.len().min(y.len());
    if n_sig < 2 {
        return vec![];
    }
    let mut v_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    for &v in &y[..n_sig] {
        if v.is_finite() {
            v_max = v_max.max(v);
            v_min = v_min.min(v);
        }
    }
    let span_y = v_max - v_min;
    if !(span_y > gate.max(0.0)) || !v_max.is_finite() {
        return vec![];
    }
    // Avoid duplicating the seam sample when the periodic segment already closes y[n-1] == y[0].
    let seam_closed = (y[n_sig - 1] - y[0]).abs() <= 1e-6 * span_y.max(1e-30);
    let m = if seam_closed { n_sig - 1 } else { n_sig };
    if m < 2 {
        return vec![];
    }
    let mut k_max = 0usize;
    let mut v_max_m = f64::NEG_INFINITY;
    for (i, &v) in y[..m].iter().enumerate() {
        if v.is_finite() && v > v_max_m {
            v_max_m = v;
            k_max = i;
        }
    }
    let period_dt = (t[n_sig - 1] - t[0]).max(0.0);
    let wrap_step = if seam_closed {
        (t[n_sig - 1] - t[m - 1]).max(0.0)
    } else if n_sig >= 2 {
        (period_dt / (n_sig - 1) as f64).max(0.0)
    } else {
        0.0
    };
    let mut y_rot = Vec::with_capacity(m + 1);
    let mut t_rot = Vec::with_capacity(m + 1);
    let mut idx_rot = Vec::with_capacity(m + 1);
    let t_base = t[k_max];
    for step in 0..=m {
        let orig = (k_max + step) % m;
        let wrapped = k_max + step >= m;
        let ts = if !wrapped {
            t[orig] - t_base
        } else {
            (t[m - 1] - t_base) + wrap_step + (t[orig] - t[0])
        };
        y_rot.push(y[orig]);
        t_rot.push(ts);
        idx_rot.push(orig);
    }
    let rev = reversals(&y_rot, gate);
    if rev.len() < 2 {
        return vec![];
    }
    // Periodic three-point stack: because the rotated sequence begins and ends at the global
    // maximum, a closure at n == 3 pairs [global_max, min, global_max] into a full closed cycle.
    let mut stack: Vec<(usize, f64)> = Vec::with_capacity(rev.len());
    let mut out = Vec::new();
    for &p in &rev {
        stack.push(p);
        while stack.len() >= 3 {
            let n = stack.len();
            let x = (stack[n - 1].1 - stack[n - 2].1).abs();
            let r_y = (stack[n - 2].1 - stack[n - 3].1).abs();
            if x < r_y {
                break;
            }
            let p0 = stack[n - 3];
            let p1 = stack[n - 2];
            let p2 = stack[n - 1];
            push_timed_full(
                t_rot[p0.0],
                t_rot[p1.0],
                t_rot[p2.0],
                (idx_rot[p0.0], p0.1),
                (idx_rot[p1.0], p1.1),
                idx_rot[p2.0],
                &mut out,
            );
            if n == 3 {
                // Keep global-max anchor at stack[0]; remove closed valley and closing max.
                stack.remove(2);
                stack.remove(1);
            } else {
                stack.remove(n - 2);
                stack.remove(n - 3);
            }
        }
    }
    // Residue should be empty on any clean periodic history; handle any floating-point residual safely.
    for w in stack.windows(2) {
        let range = (w[1].1 - w[0].1).abs();
        if range > 0.0 {
            let dt = (t_rot[w[1].0] - t_rot[w[0].0]).max(0.0);
            let (t_on_s, t_off_s) = if w[1].1 >= w[0].1 { (dt, 0.0) } else { (0.0, dt) };
            out.push(TimedCycle {
                range,
                mean: 0.5 * (w[0].1 + w[1].1),
                count: 0.5,
                start: idx_rot[w[0].0],
                end: idx_rot[w[1].0],
                t_on_s,
                t_off_s,
            });
        }
    }
    out
}

/// Periodic ASTM E1049 / Downing–Socie rainflow count (untimed convenience wrapper).
pub fn rainflow_periodic(y: &[f64], gate: f64) -> Vec<Cycle> {
    let t: Vec<f64> = (0..y.len()).map(|i| i as f64).collect();
    rainflow_timed_periodic(&t, y, gate).into_iter().map(|c| c.as_cycle()).collect()
}

/// Total cycle count `sum(count)`.
pub fn total_count(c: &[Cycle]) -> f64 {
    c.iter().map(|c| c.count).sum()
}

/// Total cycle count of [`TimedCycle`] items.
pub fn total_timed_count(c: &[TimedCycle]) -> f64 {
    c.iter().map(|c| c.count).sum()
}

/// Cycles merged by range (the counts of equal ranges, within a relative `tol`, added), sorted by
/// range; the table form of ASTM E1049 Table 1.
pub fn range_table(c: &[Cycle], tol: f64) -> Vec<(f64, f64)> {
    let mut v: Vec<(f64, f64)> = c.iter().map(|c| (c.range, c.count)).collect();
    v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut out: Vec<(f64, f64)> = vec![];
    for (r, n) in v {
        match out.last_mut() {
            Some(l) if (r - l.0).abs() <= tol * l.0.abs().max(1e-300) => l.1 += n,
            _ => out.push((r, n)),
        }
    }
    out
}
