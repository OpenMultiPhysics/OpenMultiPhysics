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

/// Total cycle count `sum(count)`.
pub fn total_count(c: &[Cycle]) -> f64 {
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
