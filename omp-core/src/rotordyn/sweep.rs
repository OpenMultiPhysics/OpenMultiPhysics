//! Speed sweeps of a [`RotorModel`]: Campbell diagram with mode tracking, whirl direction and
//! logarithmic decrement, damped critical speeds, the stability threshold, and the synchronous
//! unbalance response (Bode plot) with the bearing transmitted forces.
//!
//! * Mode tracking: the complex modal assurance criterion (MAC, Allemang & Brown 1982) of the
//!   translational part of the eigenvectors between consecutive speeds, assigned greedily.
//! * Damped critical speed: a crossing of a tracked damped natural frequency with an excitation
//!   order line f = h N / 60, kept when the log decrement there is below a limit (heavily damped
//!   modes give no resonance peak).
//! * Stability threshold: the first speed at which a tracked mode has a negative log decrement,
//!   interpolated linearly; the whirl frequency ratio there is f / (N / 60) (≈ 0.5 for oil whirl of
//!   plain journal bearings; Newkirk & Taylor 1925, Lund 1974).
//! * Amplification factor by the half-power method, AF = N_peak / (N₂ − N₁).

use super::fem::{BearingState, EigenMode, NDOF, RotorModel, orbit_major};
use crate::rom::linalg::C64;
use std::f64::consts::PI;

/// Rotor speed [rpm] to spin [rad/s].
pub fn rpm_to_rad(n: f64) -> f64 {
    n * PI / 30.0
}

/// One tracked mode over the speed sweep (NaN where it was not found).
#[derive(Clone, Debug, Default)]
pub struct Branch {
    /// damped natural frequency [Hz]
    pub freq: Vec<f64>,
    pub log_dec: Vec<f64>,
    /// whirl ratio, +1 forward, −1 backward
    pub whirl: Vec<f64>,
    /// mode shape at the operating speed (all stations, 4 DOF each)
    pub shape_op: Vec<C64>,
}

impl Branch {
    /// "F", "B" or "M" (mixed) at the speed index `k`.
    pub fn label(&self, k: usize) -> &'static str {
        whirl_label(self.whirl.get(k).copied().unwrap_or(0.0))
    }
}

/// "F" (forward), "B" (backward) or "M" (mixed / planar) from the whirl ratio.
pub fn whirl_label(w: f64) -> &'static str {
    if w > 0.2 {
        "F"
    } else if w < -0.2 {
        "B"
    } else {
        "M"
    }
}

/// A damped critical speed.
#[derive(Clone, Debug, PartialEq)]
pub struct CriticalSpeed {
    pub rpm: f64,
    pub freq_hz: f64,
    /// excitation order h (1 = synchronous)
    pub order: f64,
    pub branch: usize,
    pub whirl: f64,
    pub log_dec: f64,
}

/// The onset of instability.
#[derive(Clone, Debug, PartialEq)]
pub struct Threshold {
    pub rpm: f64,
    pub freq_hz: f64,
    pub branch: usize,
    /// whirl frequency / rotor speed
    pub whirl_freq_ratio: f64,
}

/// Campbell diagram and stability results.
#[derive(Clone, Debug, Default)]
pub struct Campbell {
    pub rpm: Vec<f64>,
    pub branches: Vec<Branch>,
    /// bearing states at every speed
    pub bearings: Vec<Vec<BearingState>>,
    pub critical: Vec<CriticalSpeed>,
    pub threshold: Option<Threshold>,
}

/// Options of the Campbell sweep.
#[derive(Clone, Debug)]
pub struct SweepOptions {
    /// speeds [rpm], increasing
    pub rpm: Vec<f64>,
    /// number of reported modes (more are tracked for the stability check)
    pub n_modes: usize,
    /// excitation orders of the critical-speed search
    pub orders: Vec<f64>,
    /// largest log decrement of a mode that counts as a critical speed
    pub crit_log_dec_max: f64,
    /// speed [rpm] at which the mode shapes are stored
    pub op_rpm: f64,
}

/// Complex MAC of the translational parts of two mode shapes.
pub fn mac(a: &[C64], b: &[C64]) -> f64 {
    let (mut ab, mut aa, mut bb) = (C64::new(0.0, 0.0), 0.0, 0.0);
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        if k % NDOF < 2 {
            ab += x.conj() * y;
            aa += x.norm_sqr();
            bb += y.norm_sqr();
        }
    }
    if aa > 0.0 && bb > 0.0 { ab.norm_sqr() / (aa * bb) } else { 0.0 }
}

/// Campbell diagram of `model` over `opt.rpm`.
pub fn campbell(model: &RotorModel, opt: &SweepOptions) -> Result<Campbell, String> {
    let ns = opt.rpm.len();
    let n_track = opt.n_modes + 4;
    let mut out = Campbell { rpm: opt.rpm.clone(), ..Default::default() };
    let k_op = opt
        .rpm
        .iter()
        .enumerate()
        .min_by(|a, b| (a.1 - opt.op_rpm).abs().total_cmp(&(b.1 - opt.op_rpm).abs()))
        .map(|(k, _)| k)
        .unwrap_or(0);
    let mut last: Vec<Option<Vec<C64>>> = vec![];
    for (k, &n) in opt.rpm.iter().enumerate() {
        let om = rpm_to_rad(n);
        let bs = model.bearing_states(om)?;
        let modes: Vec<EigenMode> = model.eigen(om, &bs)?.into_iter().take(n_track + 4).collect();
        out.bearings.push(bs);
        if k == 0 {
            for m in modes.iter().take(n_track) {
                let mut b = Branch {
                    freq: vec![f64::NAN; ns],
                    log_dec: vec![f64::NAN; ns],
                    whirl: vec![0.0; ns],
                    ..Default::default()
                };
                b.freq[0] = m.freq();
                b.log_dec[0] = m.log_dec();
                b.whirl[0] = m.whirl;
                if k == k_op {
                    b.shape_op = m.shape.clone();
                }
                out.branches.push(b);
                last.push(Some(m.shape.clone()));
            }
            continue;
        }
        // greedy assignment by descending MAC
        let mut pairs: Vec<(f64, usize, usize)> = vec![];
        for (bi, prev) in last.iter().enumerate() {
            if let Some(p) = prev {
                for (mi, m) in modes.iter().enumerate() {
                    // prefer the nearer frequency among equally similar shapes
                    let f_prev = out.branches[bi].freq[k - 1];
                    let df = if f_prev.is_finite() { (m.freq() - f_prev).abs() / f_prev.abs().max(1e-9) } else { 0.0 };
                    pairs.push((mac(p, &m.shape) - 1e-3 * df.min(1.0), bi, mi));
                }
            }
        }
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut b_used, mut m_used) = (vec![false; out.branches.len()], vec![false; modes.len()]);
        for (_, bi, mi) in pairs {
            if b_used[bi] || m_used[mi] {
                continue;
            }
            b_used[bi] = true;
            m_used[mi] = true;
            let m = &modes[mi];
            let b = &mut out.branches[bi];
            b.freq[k] = m.freq();
            b.log_dec[k] = m.log_dec();
            b.whirl[k] = m.whirl;
            if k == k_op {
                b.shape_op = m.shape.clone();
            }
            last[bi] = Some(m.shape.clone());
        }
    }
    // report the branches in the order of their frequency at the operating speed
    out.branches.sort_by(|a, b| {
        let (fa, fb) = (a.freq[k_op], b.freq[k_op]);
        fa.is_nan().cmp(&fb.is_nan()).then(fa.total_cmp(&fb))
    });
    // damped critical speeds of the reported modes
    for (bi, b) in out.branches.iter().enumerate().take(opt.n_modes) {
        for &h in &opt.orders {
            for k in 1..ns {
                let (n0, n1) = (opt.rpm[k - 1], opt.rpm[k]);
                let (f0, f1) = (b.freq[k - 1], b.freq[k]);
                if !(f0.is_finite() && f1.is_finite()) {
                    continue;
                }
                let (g0, g1) = (f0 - h * n0 / 60.0, f1 - h * n1 / 60.0);
                if g0 == 0.0 || g0.signum() == g1.signum() {
                    continue;
                }
                let t = g0 / (g0 - g1);
                let dl = b.log_dec[k - 1] + t * (b.log_dec[k] - b.log_dec[k - 1]);
                if dl > opt.crit_log_dec_max {
                    continue;
                }
                out.critical.push(CriticalSpeed {
                    rpm: n0 + t * (n1 - n0),
                    freq_hz: f0 + t * (f1 - f0),
                    order: h,
                    branch: bi,
                    whirl: b.whirl[k - 1] + t * (b.whirl[k] - b.whirl[k - 1]),
                    log_dec: dl,
                });
            }
        }
    }
    out.critical.sort_by(|a, b| a.rpm.total_cmp(&b.rpm));
    // stability threshold over all tracked modes
    'speeds: for k in 0..ns {
        for (bi, b) in out.branches.iter().enumerate() {
            let d1 = b.log_dec[k];
            if !(d1 < 0.0) {
                continue;
            }
            let (mut n, mut f) = (opt.rpm[k], b.freq[k]);
            if k > 0 && b.log_dec[k - 1] >= 0.0 {
                let d0 = b.log_dec[k - 1];
                let t = d0 / (d0 - d1);
                n = opt.rpm[k - 1] + t * (opt.rpm[k] - opt.rpm[k - 1]);
                f = b.freq[k - 1] + t * (b.freq[k] - b.freq[k - 1]);
            }
            out.threshold = Some(Threshold {
                rpm: n,
                freq_hz: f,
                branch: bi,
                whirl_freq_ratio: if n > 0.0 { f / (n / 60.0) } else { f64::NAN },
            });
            break 'speeds;
        }
    }
    Ok(out)
}

/// Unbalance response over a speed sweep.
#[derive(Clone, Debug, Default)]
pub struct Response {
    pub rpm: Vec<f64>,
    /// orbit major semi-axis [m] per station (index of `stations`) and speed
    pub amp: Vec<Vec<f64>>,
    /// phase of the x response relative to the reference unbalance [deg], unwrapped
    pub phase: Vec<Vec<f64>>,
    /// transmitted force amplitude (orbit major semi-axis) per bearing and speed [N]
    pub bearing_force: Vec<Vec<f64>>,
}

/// Synchronous response at the `stations` to the unbalances `unb` (station, m·e [kg m], phase
/// [rad]) at the speeds `rpm`, with the bearing states `bs` of every speed.
pub fn unbalance_sweep(
    model: &RotorModel,
    rpm: &[f64],
    bs: &[Vec<BearingState>],
    unb: &[(usize, f64, f64)],
    stations: &[usize],
) -> Result<Response, String> {
    let mut r = Response {
        rpm: rpm.to_vec(),
        amp: vec![vec![]; stations.len()],
        phase: vec![vec![]; stations.len()],
        bearing_force: vec![vec![]; model.bearings.len()],
    };
    let ph0 = unb.first().map(|u| u.2).unwrap_or(0.0);
    for (k, &n) in rpm.iter().enumerate() {
        let om = rpm_to_rad(n);
        let q = model.unbalance_response(om, &bs[k], unb)?;
        for (i, &s) in stations.iter().enumerate() {
            let (u, v) = (q[NDOF * s], q[NDOF * s + 1]);
            r.amp[i].push(orbit_major(u, v));
            let mut p = (u.arg() - ph0).to_degrees();
            if let Some(&prev) = r.phase[i].last() {
                while p - prev > 180.0 {
                    p -= 360.0;
                }
                while p - prev < -180.0 {
                    p += 360.0;
                }
            } else if p > 90.0 {
                p -= 360.0;
            }
            r.phase[i].push(p);
        }
        for (j, b) in model.bearings.iter().enumerate() {
            let o = NDOF * b.node;
            let s = &bs[k][j];
            let mut f = [C64::new(0.0, 0.0); 2];
            for (i, fi) in f.iter_mut().enumerate() {
                for c in 0..4 {
                    *fi += C64::new(s.k[i][c], om * s.c[i][c]) * q[o + c];
                }
            }
            r.bearing_force[j].push(orbit_major(f[0], f[1]));
        }
    }
    Ok(r)
}

/// Peak of a response curve: (index, half-power amplification factor N_p / (N₂ − N₁) when both
/// half-power points lie in the sweep).
pub fn peak_and_af(rpm: &[f64], amp: &[f64]) -> Option<(usize, Option<f64>)> {
    let (kp, ap) = amp.iter().enumerate().filter(|(_, a)| a.is_finite()).max_by(|a, b| a.1.total_cmp(b.1))?;
    let half = ap / 2f64.sqrt();
    let cross = |range: Box<dyn Iterator<Item = usize>>| -> Option<f64> {
        for k in range {
            let (a0, a1) = (amp[k], amp[k + 1]);
            if (a0 - half) * (a1 - half) <= 0.0 && a0 != a1 {
                return Some(rpm[k] + (half - a0) / (a1 - a0) * (rpm[k + 1] - rpm[k]));
            }
        }
        None
    };
    let n1 = if kp > 0 { cross(Box::new((0..kp).rev())) } else { None };
    let n2 = if kp + 1 < amp.len() { cross(Box::new(kp..amp.len() - 1)) } else { None };
    let af = match (n1, n2) {
        (Some(a), Some(b)) if b > a => Some(rpm[kp] / (b - a)),
        _ => None,
    };
    Some((kp, af))
}

#[cfg(test)]
mod tests {
    use super::super::fem::{Bearing, BearingLaw, Disk, ShaftElement};
    use super::*;
    use crate::bearing::journal::{Film, JournalBearing};

    const E: f64 = 2.11e11;

    /// Jeffcott rotor (midspan disk on a flexible shaft) in two short journal bearings.
    fn jeffcott_on_journals(d: f64) -> RotorModel {
        let (l, ne, m, rho) = (0.6, 8, 20.0, 7810.0);
        let g = E / 2.6;
        let mut r = RotorModel {
            z: (0..=ne).map(|i| l * i as f64 / ne as f64).collect(),
            gravity: [0.0, -9.81],
            ..Default::default()
        };
        for i in 0..ne {
            r.elems.push(ShaftElement { n1: i, e: E, g, rho, d_out: d, d_in: 0.0, shear: true, beta: 0.0 });
        }
        r.disks.push(Disk { name: "disk".into(), node: ne / 2, m, id: 0.05, ip: 0.1 });
        for (n, name) in [(0, "A"), (ne, "B")] {
            let law = Box::new(JournalBearing::new(0.015, 0.015, 40e-6, 0.02, Film::Short));
            r.bearings.push(Bearing {
                name: name.into(),
                node: n,
                law: BearingLaw::Journal { law, k_tilt: 0.0 },
                load: [0.0; 2],
            });
        }
        r.static_loads().unwrap();
        r
    }

    #[test]
    fn oil_whip_onset_near_twice_the_first_critical() {
        // Classic result (Newkirk & Taylor 1925): a flexible rotor in plain journal bearings becomes
        // unstable near twice its first critical speed, whirling at about half the running speed.
        // Prototype: d = 20 mm: critical 130.67 rad/s, threshold 251.6 rad/s (1.925×), WFR 0.517;
        // d = 25 mm: 198.4 / 375.8 rad/s (1.894×), WFR 0.523.
        for (d, crit_ref, thr_ref) in [(0.02, 130.67, 251.6), (0.025, 198.39, 375.83)] {
            let r = jeffcott_on_journals(d);
            let w = r.bearings[0].load[1] + r.bearings[1].load[1];
            let weight = 20.0 * 9.81 + 7810.0 * PI / 4.0 * d * d * 0.6 * 9.81;
            assert!((w + weight).abs() < 1e-3 * weight, "{w} vs {weight}");
            let to_rpm = |w: f64| w * 30.0 / PI;
            let opt = SweepOptions {
                rpm: (0..=200).map(|k| to_rpm(0.5 * crit_ref) + k as f64 * to_rpm(3.0 * crit_ref) / 200.0).collect(),
                n_modes: 6,
                orders: vec![1.0],
                crit_log_dec_max: 1.0,
                op_rpm: to_rpm(crit_ref),
            };
            let c = campbell(&r, &opt).unwrap();
            let crit = c.critical.iter().find(|cs| cs.whirl > 0.2).expect("forward critical speed");
            let thr = c.threshold.clone().expect("threshold");
            assert!((rpm_to_rad(crit.rpm) / crit_ref - 1.0).abs() < 0.01, "critical {} rad/s", rpm_to_rad(crit.rpm));
            assert!((rpm_to_rad(thr.rpm) / thr_ref - 1.0).abs() < 0.02, "threshold {} rad/s", rpm_to_rad(thr.rpm));
            let ratio = thr.rpm / crit.rpm;
            assert!(ratio > 1.7 && ratio < 2.2, "threshold / critical = {ratio}");
            assert!(thr.whirl_freq_ratio > 0.42 && thr.whirl_freq_ratio < 0.56, "WFR {}", thr.whirl_freq_ratio);
        }
    }

    #[test]
    fn campbell_tracks_gyroscopic_split_and_unbalance_peak() {
        // overhung disk on rigid-ish supports: forward branch rises, backward falls; the
        // unbalance response peaks at the forward critical speed
        let mut r = RotorModel { z: vec![0.0, 0.25, 0.5], ..Default::default() };
        for i in 0..2 {
            r.elems.push(ShaftElement {
                n1: i,
                e: E,
                g: E / 2.6,
                rho: 0.01,
                d_out: 0.04,
                d_in: 0.0,
                shear: false,
                beta: 0.0,
            });
        }
        r.disks.push(Disk { name: "disk".into(), node: 2, m: 10.0, id: 0.15, ip: 0.3 });
        let mut cc = [[0.0; 4]; 4];
        cc[0][0] = 20.0;
        cc[1][1] = 20.0;
        r.clamped = vec![0];
        r.bearings.push(Bearing {
            name: "damper".into(),
            node: 2,
            law: BearingLaw::Linear { k: [[0.0; 4]; 4], c: cc },
            load: [0.0; 2],
        });
        let rpm: Vec<f64> = (0..=120).map(|k| 50.0 * k as f64).collect();
        let c = campbell(
            &r,
            &SweepOptions { rpm: rpm.clone(), n_modes: 4, orders: vec![1.0], crit_log_dec_max: 1.0, op_rpm: 3000.0 },
        )
        .unwrap();
        let first = &c.branches[..2];
        let (b, f) = if first[0].whirl[60] < 0.0 { (&first[0], &first[1]) } else { (&first[1], &first[0]) };
        assert!(f.freq[120] > f.freq[1] && b.freq[120] < b.freq[1]);
        let fc = c.critical.iter().find(|x| x.whirl > 0.2).unwrap();
        let resp = unbalance_sweep(&r, &rpm, &c.bearings, &[(2, 1e-4, 0.0)], &[2]).unwrap();
        let (kp, _) = peak_and_af(&rpm, &resp.amp[0]).unwrap();
        assert!((rpm[kp] - fc.rpm).abs() <= 60.0, "peak {} vs critical {}", rpm[kp], fc.rpm);
        // phase lag passes −90° at the critical speed
        assert!(resp.phase[0][kp.saturating_sub(5)] > -90.0 && resp.phase[0][(kp + 5).min(120)] < -90.0);
    }
}
