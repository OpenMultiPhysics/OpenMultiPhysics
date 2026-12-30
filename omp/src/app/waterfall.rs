//! Interactive 2.5D stacked-ridge waterfall and 2D colormap spectrogram widget shared across
//! results viewers (`Spectra`, `Plots`, `Audio`, `Curves`, `RF`, `Motor`, `Mechanics`, `Engine`,
//! and `Sensors`).
//!
//! Renders back-to-front hidden-line occluded ridges on the CPU `egui::Painter` with zero extra GPU
//! pipelines, plus a fast cached 2D heatmap view, optional RPM order-ray overlays (`1X, 2X, ...`),
//! dB / linear switching, colormap selection, drag-to-tilt perspective, and hover value picking.

use std::f64::consts::PI;

use eframe::egui::{self, Align2, Color32, ColorImage, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, TextureHandle, TextureOptions, Vec2};
use omp::colormap::{self, Colormap};

use crate::app::{theme, viewkit};

/// Display style for the waterfall widget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WaterfallStyle {
    #[default]
    Ridge3d,
    Heatmap2d,
}

/// Optional diagonal order ray (`f = order * rpm / 60`) drawn across RPM–frequency waterfalls.
#[derive(Clone, Debug)]
pub struct OrderRay {
    pub order: f64,
    pub label: String,
}

/// Unified slice-matrix dataset consumed by [`show_waterfall`].
///
/// Each slice `s` in `0..y_values.len()` holds values at `x_values[0..nx]`.
#[derive(Clone, Debug)]
pub struct WaterfallData {
    #[allow(dead_code)]
    pub title: String,
    pub x_label: String,
    pub x_unit: String,
    pub y_label: String,
    pub y_unit: String,
    pub z_label: String,
    pub z_unit: String,
    pub z_db_unit: String,
    pub x_values: Vec<f64>,
    pub y_values: Vec<f64>,
    pub slice_labels: Vec<String>,
    /// Primary values (`[ny][nx]`). If `z_linear` is `Some`, this holds dB values.
    pub z_primary: Vec<Vec<f64>>,
    /// Optional companion linear values (`[ny][nx]`) enabling the `dB | Linear` toggle.
    pub z_linear: Option<Vec<Vec<f64>>>,
    /// True if `z_primary` represents logarithmic dB data.
    pub primary_is_db: bool,
    pub order_rays: Vec<OrderRay>,
    /// Lightweight fingerprint for texture caching.
    pub data_hash: u64,
}

#[derive(Clone, Debug)]
struct WaterfallOpts {
    style: WaterfallStyle,
    cmap: Colormap,
    use_db: bool,
    db_range: f64,
    max_slices: usize,
    persp_x: f32,
    elev_y: f32,
    height_gain: f32,
    fill_under: bool,
    show_orders: bool,
}

impl WaterfallOpts {
    fn for_default(default_style: WaterfallStyle, primary_is_db: bool) -> Self {
        Self {
            style: default_style,
            cmap: Colormap::Viridis,
            use_db: primary_is_db,
            db_range: 60.0,
            max_slices: 32,
            persp_x: 0.20,
            elev_y: 0.34,
            height_gain: 0.36,
            fill_under: true,
            show_orders: true,
        }
    }
}

#[derive(Clone)]
struct TexCache {
    key: u64,
    tex: TextureHandle,
}

fn data_fingerprint(
    x: &[f64],
    y: &[f64],
    z: &[Vec<f64>],
    title: &str,
) -> u64 {
    viewkit::hash_with(|h| {
        use std::hash::Hash;
        title.hash(h);
        x.len().hash(h);
        y.len().hash(h);
        if let Some(a) = x.first() { a.to_bits().hash(h); }
        if let Some(b) = x.last() { b.to_bits().hash(h); }
        if let Some(a) = y.first() { a.to_bits().hash(h); }
        if let Some(b) = y.last() { b.to_bits().hash(h); }
        if let Some(row) = z.first() {
            for v in row.iter().step_by((row.len() / 8).max(1)) {
                v.to_bits().hash(h);
            }
        }
        if let Some(row) = z.last() {
            for v in row.iter().step_by((row.len() / 8).max(1)) {
                v.to_bits().hash(h);
            }
        }
        if let Some(row) = z.get(z.len() / 2) {
            for v in row.iter().step_by((row.len() / 8).max(1)) {
                v.to_bits().hash(h);
            }
        }
    })
}

/// Converts a precomputed acoustic STFT result into a [`WaterfallData`] object.
pub fn from_stft(
    stft: &omp::psychoacoustics::StftResult,
    max_freq_hz: Option<f64>,
) -> Option<WaterfallData> {
    if stft.time_s.len() < 2 || stft.freq_hz.len() < 2 || stft.mag_db_spl.len() < 2 {
        return None;
    }
    let f_cap = max_freq_hz.unwrap_or(f64::INFINITY);
    let mut keep_n = stft.freq_hz.iter().take_while(|&&f| f <= f_cap).count();
    if keep_n < 2 {
        keep_n = stft.freq_hz.len().min(2);
    }
    let x_values: Vec<f64> = stft.freq_hz[..keep_n].to_vec();
    let y_values: Vec<f64> = stft.time_s.clone();
    let slice_labels: Vec<String> = y_values.iter().map(|t| format!("{t:.3} s")).collect();
    let mut z_primary = Vec::with_capacity(y_values.len());
    let mut z_linear = Vec::with_capacity(y_values.len());
    for row in &stft.mag_db_spl {
        if row.len() < keep_n {
            return None;
        }
        let db_row: Vec<f64> = row[..keep_n].iter().map(|&v| if v.is_finite() { v } else { -120.0 }).collect();
        let lin_row: Vec<f64> = db_row.iter().map(|&db| 20e-6 * 10.0_f64.powf((db / 20.0).clamp(-10.0, 12.0))).collect();
        z_primary.push(db_row);
        z_linear.push(lin_row);
    }
    let data_hash = data_fingerprint(&x_values, &y_values, &z_primary, "audio_stft");
    Some(WaterfallData {
        title: "STFT Spectrogram".to_string(),
        x_label: "Frequency".to_string(),
        x_unit: "Hz".to_string(),
        y_label: "Time".to_string(),
        y_unit: "s".to_string(),
        z_label: "SPL".to_string(),
        z_unit: "Pa".to_string(),
        z_db_unit: "dB SPL".to_string(),
        x_values,
        y_values,
        slice_labels,
        z_primary,
        z_linear: Some(z_linear),
        primary_is_db: true,
        order_rays: vec![],
        data_hash,
    })
}

/// Computes an overlapping Hann-windowed STFT waterfall directly from a 1D time-history signal.
///
/// When `rpm_opt` varies noticeably (>15% spread, max > 10 rpm), the slice axis switches to
/// `"Speed"` (`rpm`) and attaches standard rotational order rays (`1X, 2X, 3X, 4X, 6X, 12X`).
pub fn from_signal_stft(
    time: &[f64],
    vals: &[f64],
    z_label: &str,
    z_unit: &str,
    rpm_opt: Option<&[f64]>,
    max_freq_hz: Option<f64>,
) -> Option<WaterfallData> {
    let n_raw = time.len().min(vals.len());
    if n_raw < 64 {
        return None;
    }
    let t0 = *time.first()?;
    let t1 = time[n_raw - 1];
    let span = t1 - t0;
    if !t0.is_finite() || !t1.is_finite() || span <= 0.0 {
        return None;
    }
    // Resample onto a uniform grid so variable-step solver output yields clean spectra.
    let n_uni = n_raw.clamp(64, 16384);
    let dt = span / (n_uni - 1) as f64;
    let fs = 1.0 / dt;
    let mut y_uni = Vec::with_capacity(n_uni);
    let mut rpm_uni: Option<Vec<f64>> = rpm_opt.filter(|r| r.len() >= n_raw).map(|_| Vec::with_capacity(n_uni));
    let mut cursor = 0usize;
    for i in 0..n_uni {
        let ti = t0 + i as f64 * dt;
        while cursor + 2 < n_raw && time[cursor + 1] < ti {
            cursor += 1;
        }
        let ta = time[cursor];
        let tb = time[(cursor + 1).min(n_raw - 1)];
        let f = if (tb - ta).abs() > 1e-30 { ((ti - ta) / (tb - ta)).clamp(0.0, 1.0) } else { 0.0 };
        let va = vals[cursor];
        let vb = vals[(cursor + 1).min(n_raw - 1)];
        let v = va + (vb - va) * f;
        y_uni.push(if v.is_finite() { v } else { 0.0 });
        if let (Some(r_src), Some(r_dst)) = (rpm_opt, rpm_uni.as_mut()) {
            let ra = r_src[cursor];
            let rb = r_src[(cursor + 1).min(n_raw - 1)];
            let rv = ra + (rb - ra) * f;
            r_dst.push(if rv.is_finite() { rv } else { 0.0 });
        }
    }

    // Choose FFT window size balancing frequency resolution vs. slice count (target ~24–40 slices).
    let n_fft = if n_uni >= 4096 {
        512
    } else if n_uni >= 1536 {
        256
    } else if n_uni >= 512 {
        128
    } else {
        64
    }
    .min(n_uni);
    let n_fft = n_fft.next_power_of_two().min(n_uni.prev_power_of_two_safe());
    if n_fft < 32 {
        return None;
    }
    let target_slices = 32usize;
    let avail_span = n_uni.saturating_sub(n_fft);
    let hop = if avail_span == 0 {
        n_fft
    } else {
        (avail_span / target_slices.max(1)).max(n_fft / 4).max(1)
    };
    let mut frame_starts = Vec::new();
    let mut start = 0usize;
    while start + n_fft <= n_uni {
        frame_starts.push(start);
        start += hop;
    }
    if frame_starts.len() < 2 && n_uni >= 64 {
        frame_starts.clear();
        let half = (n_uni - n_fft).max(1);
        frame_starts.push(0);
        frame_starts.push(half);
    }
    if frame_starts.len() < 2 {
        return None;
    }

    // Hann window + coherent gain correction for accurate single-sided amplitude
    let mut win = Vec::with_capacity(n_fft);
    let mut win_sum = 0.0;
    for i in 0..n_fft {
        let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / (n_fft - 1) as f64).cos());
        win.push(w);
        win_sum += w;
    }
    let scale = 2.0 / win_sum.max(1e-12);
    let n_bins = n_fft / 2 + 1;
    let df = fs / n_fft as f64;
    let f_cap = max_freq_hz.unwrap_or(f64::INFINITY);
    let keep_bins = ((f_cap / df).floor() as usize + 1).clamp(2, n_bins);
    let x_values: Vec<f64> = (0..keep_bins).map(|k| k as f64 * df).collect();

    // Remove DC mean per slice so transient offsets don't drown out AC harmonics.
    let mut re = vec![0.0; n_fft];
    let mut im = vec![0.0; n_fft];
    let mut z_lin = Vec::with_capacity(frame_starts.len());
    let mut y_times = Vec::with_capacity(frame_starts.len());
    let mut y_rpms = Vec::with_capacity(frame_starts.len());
    let mut max_amp = 0.0_f64;

    for &s in &frame_starts {
        let seg = &y_uni[s..s + n_fft];
        let mean = seg.iter().sum::<f64>() / n_fft as f64;
        for i in 0..n_fft {
            re[i] = (seg[i] - mean) * win[i];
            im[i] = 0.0;
        }
        fft_in_place(&mut re, &mut im);
        let mut row = Vec::with_capacity(keep_bins);
        for k in 0..keep_bins {
            let mut amp = (re[k] * re[k] + im[k] * im[k]).sqrt() * scale;
            if k == 0 || k == n_fft / 2 {
                amp *= 0.5;
            }
            if amp > max_amp {
                max_amp = amp;
            }
            row.push(amp);
        }
        z_lin.push(row);
        let mid_t = t0 + (s as f64 + 0.5 * n_fft as f64) * dt;
        y_times.push(mid_t);
        if let Some(ref ru) = rpm_uni {
            let avg_r = ru[s..s + n_fft].iter().sum::<f64>() / n_fft as f64;
            y_rpms.push(avg_r.abs());
        }
    }

    // Decide whether Y axis is RPM (run-up/coast-down) or Time.
    let use_rpm = if !y_rpms.is_empty() {
        let rmin = y_rpms.iter().copied().fold(f64::INFINITY, f64::min);
        let rmax = y_rpms.iter().copied().fold(0.0_f64, f64::max);
        rmax > 10.0 && (rmax - rmin) > 0.15 * rmax
    } else {
        false
    };

    let (y_label, y_unit, y_values, slice_labels, order_rays) = if use_rpm {
        let lbls = y_rpms.iter().map(|r| format!("{r:.0} rpm")).collect();
        let rays = [1.0, 2.0, 3.0, 4.0, 6.0, 12.0]
            .into_iter()
            .filter(|&ord| {
                let rmax = y_rpms.iter().copied().fold(0.0_f64, f64::max);
                let f_at_max = ord * rmax / 60.0;
                f_at_max > df && f_at_max <= x_values.last().copied().unwrap_or(0.0) * 1.05
            })
            .map(|ord| OrderRay { order: ord, label: format!("{ord:.0}X") })
            .collect();
        ("Speed".to_string(), "rpm".to_string(), y_rpms, lbls, rays)
    } else {
        let lbls = y_times.iter().map(|t| format!("{t:.3} s")).collect();
        ("Time".to_string(), "s".to_string(), y_times, lbls, vec![])
    };

    let floor_ref = (max_amp * 1e-6).max(1e-12);
    let ref_val = if max_amp > 0.0 { 1.0 } else { floor_ref };
    let z_primary: Vec<Vec<f64>> = z_lin
        .iter()
        .map(|row| row.iter().map(|&a| 20.0 * (a.max(floor_ref) / ref_val).log10()).collect())
        .collect();
    let z_db_unit = if z_unit.is_empty() { "dB".to_string() } else { format!("dB re 1 {z_unit}") };
    let data_hash = data_fingerprint(&x_values, &y_values, &z_primary, z_label);
    Some(WaterfallData {
        title: format!("{z_label} waterfall"),
        x_label: "Frequency".to_string(),
        x_unit: "Hz".to_string(),
        y_label,
        y_unit,
        z_label: z_label.to_string(),
        z_unit: z_unit.to_string(),
        z_db_unit,
        x_values,
        y_values,
        slice_labels,
        z_primary,
        z_linear: Some(z_lin),
        primary_is_db: false,
        order_rays,
        data_hash,
    })
}

/// Resamples a collection of `(slice_label, y_value, xy_points)` series onto a common uniform X
/// grid so multi-case spectra, S-parameters, polar patterns, and parametric curves render as a
/// crisp waterfall.
#[allow(clippy::too_many_arguments)]
pub fn from_slice_series(
    title: &str,
    x_label: &str,
    x_unit: &str,
    y_label: &str,
    y_unit: &str,
    z_label: &str,
    z_unit: &str,
    slices: &[(String, f64, Vec<[f64; 2]>)],
    is_db: bool,
) -> Option<WaterfallData> {
    if slices.len() < 2 {
        return None;
    }
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut max_pts = 0usize;
    for (_, _, pts) in slices {
        for p in pts {
            if p[0].is_finite() && p[1].is_finite() {
                x_min = x_min.min(p[0]);
                x_max = x_max.max(p[0]);
            }
        }
        max_pts = max_pts.max(pts.len());
    }
    if !x_min.is_finite() || !x_max.is_finite() || x_max <= x_min || max_pts < 2 {
        return None;
    }
    let nx = max_pts.clamp(32, 240);
    let dx = (x_max - x_min) / (nx - 1) as f64;
    let x_values: Vec<f64> = (0..nx).map(|i| x_min + i as f64 * dx).collect();
    let mut y_values = Vec::with_capacity(slices.len());
    let mut slice_labels = Vec::with_capacity(slices.len());
    let mut z_primary = Vec::with_capacity(slices.len());

    for (lbl, yv, pts) in slices {
        let mut sorted: Vec<[f64; 2]> = pts.iter().copied().filter(|p| p[0].is_finite() && p[1].is_finite()).collect();
        if sorted.len() < 2 {
            continue;
        }
        sorted.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        let mut row = Vec::with_capacity(nx);
        let mut cursor = 0usize;
        for &xi in &x_values {
            // Peak-preserving max if multiple source points land within half-bin around xi.
            let bin_lo = xi - 0.5 * dx;
            let bin_hi = xi + 0.5 * dx;
            while cursor + 1 < sorted.len() && sorted[cursor + 1][0] < xi {
                cursor += 1;
            }
            let val = if sorted.len() > nx * 2 {
                let mut best: Option<f64> = None;
                let mut j = cursor;
                while j > 0 && sorted[j - 1][0] >= bin_lo {
                    j -= 1;
                }
                while j < sorted.len() && sorted[j][0] <= bin_hi {
                    best = Some(best.map_or(sorted[j][1], |b| b.max(sorted[j][1])));
                    j += 1;
                }
                best.unwrap_or_else(|| interp_sorted(&sorted, cursor, xi))
            } else {
                interp_sorted(&sorted, cursor, xi)
            };
            row.push(val);
        }
        y_values.push(*yv);
        slice_labels.push(lbl.clone());
        z_primary.push(row);
    }
    if z_primary.len() < 2 {
        return None;
    }
    let z_db_unit = if is_db { z_unit.to_string() } else { format!("dB re 1 {z_unit}") };
    let data_hash = data_fingerprint(&x_values, &y_values, &z_primary, title);
    Some(WaterfallData {
        title: title.to_string(),
        x_label: x_label.to_string(),
        x_unit: x_unit.to_string(),
        y_label: y_label.to_string(),
        y_unit: y_unit.to_string(),
        z_label: z_label.to_string(),
        z_unit: z_unit.to_string(),
        z_db_unit,
        x_values,
        y_values,
        slice_labels,
        z_primary,
        z_linear: None,
        primary_is_db: is_db,
        order_rays: vec![],
        data_hash,
    })
}

fn interp_sorted(pts: &[[f64; 2]], cursor: usize, x: f64) -> f64 {
    if x <= pts[0][0] {
        return pts[0][1];
    }
    let last = pts.len() - 1;
    if x >= pts[last][0] {
        return pts[last][1];
    }
    let i = cursor.min(last - 1);
    let a = pts[i];
    let b = pts[i + 1];
    let d = b[0] - a[0];
    if d.abs() <= 1e-30 { a[1] } else { a[1] + (b[1] - a[1]) * ((x - a[0]) / d).clamp(0.0, 1.0) }
}

trait PrevPow2 {
    fn prev_power_of_two_safe(self) -> usize;
}

impl PrevPow2 for usize {
    fn prev_power_of_two_safe(self) -> usize {
        if self <= 1 { 1 } else { 1usize << (usize::BITS - 1 - self.leading_zeros()) }
    }
}

/// Iterative in-place radix-2 Cooley-Tukey FFT (`len` must be a power of two).
fn fft_in_place(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * PI / len as f64;
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let half = len / 2;
        for start in (0..n).step_by(len) {
            let mut wr = 1.0;
            let mut wi = 0.0;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half] * wr - im[start + k + half] * wi;
                let v_im = re[start + k + half] * wi + im[start + k + half] * wr;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                let next_wr = wr * wlen_re - wi * wlen_im;
                wi = wr * wlen_im + wi * wlen_re;
                wr = next_wr;
            }
        }
        len <<= 1;
    }
}

fn color32(cmap: Colormap, t: f64) -> Color32 {
    let [r, g, b] = colormap::eval_rgb(cmap, t.clamp(0.0, 1.0));
    Color32::from_rgb(r, g, b)
}

fn active_matrix<'a>(data: &'a WaterfallData, opts: &WaterfallOpts) -> (&'a [Vec<f64>], bool, &'a str) {
    if opts.use_db {
        let u = if !data.z_db_unit.is_empty() { &data.z_db_unit } else { &data.z_unit };
        (&data.z_primary, true, u)
    } else if let Some(ref lin) = data.z_linear {
        (lin.as_slice(), false, &data.z_unit)
    } else {
        let u = if data.primary_is_db && !data.z_db_unit.is_empty() { &data.z_db_unit } else { &data.z_unit };
        (&data.z_primary, data.primary_is_db, u)
    }
}

fn z_range(mat: &[Vec<f64>], is_db: bool, db_range: f64) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for row in mat {
        for &v in row {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 1.0);
    }
    if is_db {
        let z_max = hi;
        let z_min = (z_max - db_range.max(10.0)).max(lo.min(z_max - 1.0));
        (z_min, z_max.max(z_min + 1e-6))
    } else {
        if (hi - lo).abs() < 1e-12 {
            (lo - 0.5, hi + 0.5)
        } else {
            (lo, hi)
        }
    }
}

fn fmt_tick(v: f64) -> String {
    let a = v.abs();
    if a == 0.0 {
        "0".into()
    } else if a >= 10000.0 || a < 0.01 {
        format!("{v:.1e}")
    } else if a >= 100.0 {
        format!("{v:.0}")
    } else if a >= 10.0 {
        format!("{v:.1}")
    } else {
        format!("{v:.2}")
    }
}

fn select_slice_indices(n: usize, max_slices: usize) -> Vec<usize> {
    if n <= max_slices || max_slices < 2 {
        return (0..n).collect();
    }
    let mut out = Vec::with_capacity(max_slices);
    for i in 0..max_slices {
        let idx = ((i as f64 / (max_slices - 1) as f64) * (n - 1) as f64).round() as usize;
        if out.last().copied() != Some(idx) {
            out.push(idx);
        }
    }
    if out.last().copied() != Some(n - 1) {
        out.push(n - 1);
    }
    out
}

/// Decimates a slice row to at most `max_x` bins while preserving local peaks.
fn decimate_row(xs: &[f64], zs: &[f64], max_x: usize) -> (Vec<f64>, Vec<f64>) {
    let n = xs.len().min(zs.len());
    if n <= max_x || max_x < 4 {
        return (xs[..n].to_vec(), zs[..n].to_vec());
    }
    let mut ox = Vec::with_capacity(max_x);
    let mut oz = Vec::with_capacity(max_x);
    for b in 0..max_x {
        let i0 = b * n / max_x;
        let i1 = ((b + 1) * n / max_x).max(i0 + 1).min(n);
        let mut best_i = i0;
        let mut best_z = zs[i0];
        for i in i0 + 1..i1 {
            if zs[i].is_finite() && (!best_z.is_finite() || zs[i] > best_z) {
                best_z = zs[i];
                best_i = i;
            }
        }
        ox.push(xs[best_i]);
        oz.push(best_z);
    }
    (ox, oz)
}

/// Renders an interactive waterfall plot (`3D Ridge` cascade or `2D Map` heatmap) with toolbar
/// controls persisted in egui session memory under `id_salt`.
pub fn show_waterfall(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    data: &WaterfallData,
    height: f32,
    default_style: WaterfallStyle,
) {
    if data.x_values.len() < 2 || data.y_values.len() < 2 || data.z_primary.len() < 2 {
        ui.label(RichText::new("Waterfall requires at least 2 slices and 2 frequency/axis points.").small().weak());
        return;
    }
    let id = ui.scope_id().with(&id_salt);
    let opts_id = id.with("wf_opts");
    let mut opts = ui
        .ctx()
        .data(|d| d.get_temp::<WaterfallOpts>(opts_id))
        .unwrap_or_else(|| WaterfallOpts::for_default(default_style, data.primary_is_db));
    if data.z_linear.is_none() {
        opts.use_db = data.primary_is_db;
    }

    let dark = ui.visuals().dark_mode;

    // Compact single-row control strip
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 3.0);
        viewkit::segmented(
            ui,
            &mut opts.style,
            &[(WaterfallStyle::Ridge3d, "3D Ridge"), (WaterfallStyle::Heatmap2d, "2D Map")],
        );
        egui::ComboBox::from_id_salt(id.with("cmap"))
            .selected_text(opts.cmap.label())
            .width(96.0)
            .show_ui(ui, |ui| {
                for c in [Colormap::Viridis, Colormap::Plasma, Colormap::Turbo, Colormap::Coolwarm, Colormap::Default] {
                    ui.selectable_value(&mut opts.cmap, c, c.label());
                }
            });
        if data.z_linear.is_some() {
            viewkit::segmented(ui, &mut opts.use_db, &[(true, "dB"), (false, "Linear")]);
        }
        if !data.order_rays.is_empty() {
            viewkit::toggle_chip(ui, &mut opts.show_orders, "Orders", "Overlay rotational order rays (1X, 2X, …)");
        }
        let view_btn = ui.small_button("View ▾").on_hover_text("Adjust perspective tilt, elevation, slice count, and dynamic range");
        egui::Popup::from_toggle_button_response(&view_btn)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .show(|ui| {
                ui.set_min_width(220.0);
                if opts.use_db || data.primary_is_db {
                    ui.label(RichText::new("Dynamic range (dB)").small().weak());
                    ui.add(egui::Slider::new(&mut opts.db_range, 20.0..=110.0).suffix(" dB"));
                }
                if opts.style == WaterfallStyle::Ridge3d {
                    let max_avail = data.y_values.len().max(2).min(96);
                    let mut ms = opts.max_slices.clamp(4, max_avail);
                    ui.label(RichText::new("Slices").small().weak());
                    if ui.add(egui::Slider::new(&mut ms, 4..=max_avail)).changed() {
                        opts.max_slices = ms;
                    }
                    ui.label(RichText::new("Horizontal skew").small().weak());
                    ui.add(egui::Slider::new(&mut opts.persp_x, 0.0..=0.42).fixed_decimals(2));
                    ui.label(RichText::new("Elevation depth").small().weak());
                    ui.add(egui::Slider::new(&mut opts.elev_y, 0.14..=0.58).fixed_decimals(2));
                    ui.label(RichText::new("Ridge height").small().weak());
                    ui.add(egui::Slider::new(&mut opts.height_gain, 0.16..=0.56).fixed_decimals(2));
                    ui.checkbox(&mut opts.fill_under, "Subtle ridge tint");
                    if ui.small_button("Reset angle").clicked() {
                        opts.persp_x = 0.20;
                        opts.elev_y = 0.34;
                        opts.height_gain = 0.36;
                    }
                }
            });
    });
    ui.add_space(3.0);

    let body_h = (height - 28.0).max(120.0);
    let avail_w = ui.available_width().max(200.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(avail_w, body_h), Sense::click_and_drag());
    let bg = theme::card_fill(dark, false);
    ui.painter().rect_filled(rect, CornerRadius::same(theme::r_sm()), bg);
    ui.painter().rect_stroke(rect, CornerRadius::same(theme::r_sm()), Stroke::new(1.0, theme::border_subtle(dark)), egui::StrokeKind::Inside);

    match opts.style {
        WaterfallStyle::Ridge3d => paint_ridge_3d(ui, rect, &resp, data, &mut opts, dark),
        WaterfallStyle::Heatmap2d => paint_heatmap_2d(ui, id, rect, &resp, data, &opts, dark),
    }

    ui.ctx().data_mut(|d| d.insert_temp(opts_id, opts));
}

fn paint_colorbar(painter: &egui::Painter, bar: Rect, cmap: Colormap, z_min: f64, z_max: f64, unit: &str, dark: bool) {
    let steps = 48usize;
    let sh = bar.height() / steps as f32;
    for i in 0..steps {
        let t = 1.0 - (i as f64 + 0.5) / steps as f64;
        let r = Rect::from_min_size(Pos2::new(bar.left(), bar.top() + i as f32 * sh), Vec2::new(bar.width(), sh + 0.8));
        painter.rect_filled(r, CornerRadius::ZERO, color32(cmap, t));
    }
    painter.rect_stroke(bar, CornerRadius::same(2), Stroke::new(1.0, theme::border_subtle(dark)), egui::StrokeKind::Outside);
    let ink = theme::ink_muted(dark);
    let font = FontId::monospace(9.5);
    painter.text(Pos2::new(bar.right() + 4.0, bar.top()), Align2::LEFT_TOP, fmt_tick(z_max), font.clone(), ink);
    painter.text(
        Pos2::new(bar.right() + 4.0, bar.center().y),
        Align2::LEFT_CENTER,
        fmt_tick(0.5 * (z_min + z_max)),
        font.clone(),
        ink,
    );
    painter.text(Pos2::new(bar.right() + 4.0, bar.bottom()), Align2::LEFT_BOTTOM, fmt_tick(z_min), font, ink);
    if !unit.is_empty() {
        painter.text(
            Pos2::new(bar.center().x, bar.top() - 4.0),
            Align2::CENTER_BOTTOM,
            unit,
            FontId::proportional(9.5),
            ink,
        );
    }
}

fn paint_hover_tooltip(ui: &egui::Ui, rect: Rect, pos: Pos2, text: &str, dark: bool) {
    let font = FontId::monospace(10.5);
    let gal = ui.painter().layout_no_wrap(text.to_string(), font, theme::ink_primary(dark));
    let sz = gal.size() + Vec2::new(12.0, 8.0);
    let mut x = pos.x + 12.0;
    let mut y = pos.y - sz.y - 8.0;
    if x + sz.x > rect.right() - 4.0 {
        x = pos.x - sz.x - 12.0;
    }
    if y < rect.top() + 4.0 {
        y = pos.y + 12.0;
    }
    x = x.clamp(rect.left() + 4.0, (rect.right() - sz.x - 4.0).max(rect.left() + 4.0));
    y = y.clamp(rect.top() + 4.0, (rect.bottom() - sz.y - 4.0).max(rect.top() + 4.0));
    let box_r = Rect::from_min_size(Pos2::new(x, y), sz);
    ui.painter().rect_filled(box_r, CornerRadius::same(theme::r_sm()), theme::popover_fill(dark));
    ui.painter().rect_stroke(box_r, CornerRadius::same(theme::r_sm()), Stroke::new(1.0, theme::popover_stroke(dark)), egui::StrokeKind::Inside);
    ui.painter().galley(box_r.min + Vec2::new(6.0, 4.0), gal, theme::ink_primary(dark));
}

fn paint_ridge_3d(
    ui: &egui::Ui,
    rect: Rect,
    resp: &egui::Response,
    data: &WaterfallData,
    opts: &mut WaterfallOpts,
    dark: bool,
) {
    // Allow interactive drag-to-tilt and double-click reset
    if resp.dragged() {
        let d = resp.drag_delta();
        opts.persp_x = (opts.persp_x + d.x * 0.0022).clamp(0.0, 0.42);
        opts.elev_y = (opts.elev_y + d.y * 0.0022).clamp(0.14, 0.58);
    }
    if resp.double_clicked() {
        opts.persp_x = 0.20;
        opts.elev_y = 0.34;
        opts.height_gain = 0.36;
    }

    let (mat, is_db, z_unit) = active_matrix(data, opts);
    let (z_min, z_max) = z_range(mat, is_db, opts.db_range);
    let z_span_val = (z_max - z_min).max(1e-12);
    let x_min = data.x_values.first().copied().unwrap_or(0.0);
    let x_max = data.x_values.last().copied().unwrap_or(1.0);
    let x_span_val = (x_max - x_min).max(1e-12);

    let has_long_labels = data.slice_labels.iter().any(|s| s.len() > 8);
    let label_room = if has_long_labels { (rect.width() * 0.17).clamp(52.0, 96.0) } else { 44.0 };
    let pad_l = 52.0_f32;
    let pad_r = 70.0_f32 + label_room;
    let pad_t = 22.0_f32;
    let pad_b = 34.0_f32;
    let bar_left = rect.right() - 60.0;
    let clip_right = bar_left - 8.0;
    let plot_w = (rect.width() - pad_l - pad_r).max(80.0);
    let plot_h = (rect.height() - pad_t - pad_b).max(60.0);
    let ridge_h = plot_h * opts.height_gain.clamp(0.16, 0.56);
    let depth_y = (plot_h - ridge_h * 0.55).max(30.0) * (opts.elev_y / 0.58).clamp(0.28, 0.92);
    let depth_x = plot_w * opts.persp_x.clamp(0.0, 0.42);
    let front_w = (plot_w - depth_x).max(60.0);
    let origin = Pos2::new(rect.left() + pad_l, rect.bottom() - pad_b);

    let project = |ux: f32, uy: f32, uz: f32| -> Pos2 {
        Pos2::new(origin.x + ux * front_w + uy * depth_x, origin.y - uy * depth_y - uz * ridge_h)
    };

    let painter = ui.painter_at(rect);
    let grid_col = theme::border_subtle(dark).gamma_multiply(0.65);
    let axis_col = theme::border_strong(dark);
    let ink = theme::ink_muted(dark);
    let bg = theme::card_fill(dark, false);

    // Subtle back-wall grid + floor receding lines (Y ticks drawn after ridges for legibility)
    for i in 0..=4 {
        let uz = i as f32 / 4.0;
        painter.line_segment([project(0.0, 1.0, uz), project(1.0, 1.0, uz)], Stroke::new(0.8, grid_col));
    }
    for i in 0..=4 {
        let ux = i as f32 / 4.0;
        painter.line_segment([project(ux, 0.0, 0.0), project(ux, 1.0, 0.0)], Stroke::new(0.8, grid_col));
        painter.line_segment([project(ux, 1.0, 0.0), project(ux, 1.0, 1.0)], Stroke::new(0.8, grid_col));
        let xv = x_min + ux as f64 * x_span_val;
        let fp = project(ux, 0.0, 0.0);
        painter.text(Pos2::new(fp.x, fp.y + 4.0), Align2::CENTER_TOP, fmt_tick(xv), FontId::monospace(9.5), ink);
    }
    // Floor frame
    painter.line_segment([project(0.0, 0.0, 0.0), project(1.0, 0.0, 0.0)], Stroke::new(1.1, axis_col));
    painter.line_segment([project(1.0, 0.0, 0.0), project(1.0, 1.0, 0.0)], Stroke::new(1.0, axis_col));
    painter.line_segment([project(0.0, 0.0, 0.0), project(0.0, 1.0, 0.0)], Stroke::new(1.0, axis_col));

    // Axis titles
    let x_title = if data.x_unit.is_empty() { data.x_label.clone() } else { format!("{} [{}]", data.x_label, data.x_unit) };
    painter.text(
        Pos2::new(origin.x + front_w * 0.5, rect.bottom() - 6.0),
        Align2::CENTER_BOTTOM,
        x_title,
        FontId::proportional(10.5),
        ink,
    );
    let y_mid = project(1.0, 0.5, 0.0);
    let y_title = if data.y_unit.is_empty() { data.y_label.clone() } else { format!("{} [{}]", data.y_label, data.y_unit) };
    let trunc_to_px = |text: &str, font: &FontId, max_w: f32| -> String {
        if max_w <= 12.0 {
            return String::new();
        }
        let full = painter.layout_no_wrap(text.to_string(), font.clone(), ink);
        if full.rect.width() <= max_w {
            return text.to_string();
        }
        let chars: Vec<char> = text.chars().collect();
        let mut lo = 0usize;
        let mut hi = chars.len();
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            let mut s: String = chars[..mid].iter().collect();
            s.push('…');
            let w = painter.layout_no_wrap(s, font.clone(), ink).rect.width();
            if w <= max_w { lo = mid; } else { hi = mid - 1; }
        }
        if lo == 0 {
            "…".to_string()
        } else {
            let mut s: String = chars[..lo].iter().collect();
            s.push('…');
            s
        }
    };
    let y_title_font = FontId::proportional(9.5);
    let y_title_avail = (clip_right - (y_mid.x + 8.0)).max(0.0);
    let y_title_drawn = trunc_to_px(&y_title, &y_title_font, y_title_avail);
    if !y_title_drawn.is_empty() {
        painter.text(Pos2::new(y_mid.x + 8.0, y_mid.y + 12.0), Align2::LEFT_TOP, y_title_drawn, y_title_font, ink);
    }

    // Optional order rays on floor plane
    let slice_idxs = select_slice_indices(data.y_values.len(), opts.max_slices.max(2));
    if opts.show_orders && !data.order_rays.is_empty() && data.y_values.len() >= 2 {
        let y0 = data.y_values.first().copied().unwrap_or(0.0);
        let y1 = data.y_values.last().copied().unwrap_or(1.0);
        let y_span = (y1 - y0).abs().max(1e-9);
        for ray in &data.order_rays {
            let mut pts = Vec::new();
            for i in 0..=24 {
                let t = i as f64 / 24.0;
                let rpm = y0 + (y1 - y0) * t;
                let f = ray.order * rpm / 60.0;
                if f >= x_min && f <= x_max {
                    let ux = ((f - x_min) / x_span_val) as f32;
                    let uy = ((rpm - y0) / (y1 - y0).max(y_span)).clamp(0.0, 1.0) as f32;
                    pts.push(project(ux, uy, 0.0));
                }
            }
            if pts.len() >= 2 {
                let last_pt = *pts.last().unwrap();
                let rc = theme::order_line(dark).gamma_multiply(0.55);
                painter.add(Shape::dashed_line(&pts, Stroke::new(1.0, rc), 4.0, 3.0));
                painter.text(last_pt + Vec2::new(2.0, -2.0), Align2::LEFT_BOTTOM, &ray.label, FontId::monospace(8.5), rc);
            }
        }
    }

    // Back-to-front painter's algorithm for crisp hidden-line occlusion
    let n_sel = slice_idxs.len();
    let hover_pos = resp.hover_pos();
    let mut best_hit: Option<(f32, Pos2, Pos2, String)> = None;

    for pos in (0..n_sel).rev() {
        let s = slice_idxs[pos];
        let uy = if n_sel > 1 { pos as f32 / (n_sel - 1) as f32 } else { 0.0 };
        let (xs, zs) = decimate_row(&data.x_values, &mat[s], 200);
        if xs.len() < 2 {
            continue;
        }
        let mut ridge_pts = Vec::with_capacity(xs.len());
        let mut z_norms = Vec::with_capacity(xs.len());
        let mut peak_norm = 0.0_f64;
        for i in 0..xs.len() {
            let ux = ((xs[i] - x_min) / x_span_val).clamp(0.0, 1.0) as f32;
            let zv = if zs[i].is_finite() { zs[i] } else { z_min };
            let zn = ((zv - z_min) / z_span_val).clamp(0.0, 1.0);
            peak_norm = peak_norm.max(zn);
            z_norms.push(zn);
            ridge_pts.push(project(ux, uy, zn as f32));
        }

        // Opaque baseline occlusion polygon
        let mut poly = Vec::with_capacity(ridge_pts.len() + 2);
        poly.push(project(0.0, uy, 0.0));
        poly.extend_from_slice(&ridge_pts);
        poly.push(project(1.0, uy, 0.0));
        painter.add(Shape::convex_polygon(poly.clone(), bg, Stroke::NONE));
        if opts.fill_under {
            let tint = color32(opts.cmap, peak_norm.max(0.15)).gamma_multiply(if dark { 0.16 } else { 0.12 });
            painter.add(Shape::convex_polygon(poly, tint, Stroke::NONE));
        }
        // Subtle baseline stroke
        painter.line_segment([project(0.0, uy, 0.0), project(1.0, uy, 0.0)], Stroke::new(0.7, grid_col.gamma_multiply(0.5)));

        // Colormapped ridge stroke
        for i in 0..ridge_pts.len() - 1 {
            let zn = 0.5 * (z_norms[i] + z_norms[i + 1]);
            let col = color32(opts.cmap, zn);
            painter.line_segment([ridge_pts[i], ridge_pts[i + 1]], Stroke::new(1.55, col));
        }

        // Slice label on first/middle/last ridges, clipped strictly left of colorbar
        if pos == 0 || pos == n_sel - 1 || (n_sel >= 5 && pos == n_sel / 2) {
            let rp = project(1.0, uy, 0.0);
            let sl = data.slice_labels.get(s).map(String::as_str).unwrap_or("");
            if !sl.is_empty() {
                let sfont = FontId::monospace(8.5);
                let avail_lbl = (clip_right - (rp.x + 6.0)).max(0.0);
                let drawn = trunc_to_px(sl, &sfont, avail_lbl);
                if !drawn.is_empty() {
                    painter.text(Pos2::new(rp.x + 6.0, rp.y), Align2::LEFT_CENTER, drawn, sfont, ink);
                }
            }
        }

        // Hover hit-testing (prefer frontmost close ridge sample)
        if let Some(hp) = hover_pos {
            for i in 0..ridge_pts.len() {
                let d = ridge_pts[i].distance(hp);
                if d < 16.0 && best_hit.as_ref().is_none_or(|b| d < b.0 - 0.5) {
                    let ux = ((xs[i] - x_min) / x_span_val).clamp(0.0, 1.0) as f32;
                    let base = project(ux, uy, 0.0);
                    let sl = data.slice_labels.get(s).cloned().unwrap_or_else(|| format!("{}", fmt_tick(data.y_values[s])));
                    let txt = format!(
                        "{sl}  |  {} {}  |  {}: {} {}",
                        fmt_tick(xs[i]),
                        data.x_unit,
                        data.z_label,
                        fmt_tick(zs[i]),
                        z_unit
                    );
                    best_hit = Some((d, ridge_pts[i], base, txt));
                }
            }
        }
    }

    // Draw Y-axis tick labels over the ridges with a subtle backing pill for clean legibility
    let y_tick_font = FontId::monospace(9.0);
    for i in 0..=4 {
        let uz = i as f32 / 4.0;
        let lbl = fmt_tick(z_min + uz as f64 * z_span_val);
        let p = project(0.0, 1.0, uz);
        let gal = painter.layout_no_wrap(lbl, y_tick_font.clone(), ink);
        let tr = Rect::from_min_size(
            Pos2::new(p.x - 6.0 - gal.rect.width(), p.y - gal.rect.height() * 0.5),
            gal.rect.size(),
        );
        painter.rect_filled(tr.expand2(Vec2::new(3.0, 1.0)), CornerRadius::same(2), bg.gamma_multiply(0.86));
        painter.galley(tr.min, gal, ink);
    }

    // Colorbar on right edge
    let bar = Rect::from_min_max(
        Pos2::new(bar_left, rect.top() + 24.0),
        Pos2::new(rect.right() - 48.0, rect.bottom() - 28.0),
    );
    paint_colorbar(&painter, bar, opts.cmap, z_min, z_max, z_unit, dark);

    if let Some((_, pt, base, txt)) = best_hit {
        let hi_col = theme::accent(dark);
        painter.line_segment([base, pt], Stroke::new(1.0, hi_col.gamma_multiply(0.8)));
        painter.circle_filled(pt, 4.0, bg);
        painter.circle_stroke(pt, 4.0, Stroke::new(1.6, hi_col));
        paint_hover_tooltip(ui, rect, pt, &txt, dark);
    }
}

fn paint_heatmap_2d(
    ui: &egui::Ui,
    id: egui::Id,
    rect: Rect,
    resp: &egui::Response,
    data: &WaterfallData,
    opts: &WaterfallOpts,
    dark: bool,
) {
    let (mat, is_db, z_unit) = active_matrix(data, opts);
    let (z_min, z_max) = z_range(mat, is_db, opts.db_range);
    let z_span_val = (z_max - z_min).max(1e-12);
    let x_min = data.x_values.first().copied().unwrap_or(0.0);
    let x_max = data.x_values.last().copied().unwrap_or(1.0);
    let y_min = data.y_values.first().copied().unwrap_or(0.0);
    let y_max = data.y_values.last().copied().unwrap_or(1.0);

    let pad_l = 58.0_f32;
    let pad_r = 82.0_f32;
    let pad_t = 18.0_f32;
    let pad_b = 34.0_f32;
    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + pad_l, rect.top() + pad_t),
        Pos2::new(rect.right() - pad_r, rect.bottom() - pad_b),
    );
    if plot.width() < 20.0 || plot.height() < 20.0 {
        return;
    }

    let nx_src = data.x_values.len();
    let ny_src = data.y_values.len();
    let tw = nx_src.clamp(32, 320);
    let th = ny_src.clamp(16, 180);
    let tex_key = viewkit::hash_value(&(
        data.data_hash,
        opts.cmap,
        opts.use_db,
        (opts.db_range * 10.0) as i64,
        tw,
        th,
    ));
    let cache_id = id.with("wf_tex");
    let tex = if let Some(hit) = ui.ctx().data(|d| d.get_temp::<TexCache>(cache_id))
        && hit.key == tex_key
    {
        hit.tex
    } else {
        let mut pixels = vec![Color32::BLACK; tw * th];
        for iy in 0..th {
            // Top of image = max Y
            let sy_f = (th - 1 - iy) as f64 / (th - 1).max(1) as f64 * (ny_src - 1) as f64;
            let sy = (sy_f.round() as usize).min(ny_src - 1);
            let row = &mat[sy];
            for ix in 0..tw {
                let sx0 = ix * nx_src / tw;
                let sx1 = ((ix + 1) * nx_src / tw).max(sx0 + 1).min(nx_src);
                let mut v = row[sx0];
                for &rv in &row[sx0 + 1..sx1] {
                    if rv.is_finite() && (!v.is_finite() || rv > v) {
                        v = rv;
                    }
                }
                let zn = ((v - z_min) / z_span_val).clamp(0.0, 1.0);
                pixels[iy * tw + ix] = color32(opts.cmap, zn);
            }
        }
        let img = ColorImage { size: [tw, th], source_size: Vec2::new(tw as f32, th as f32), pixels };
        let tex = ui.ctx().load_texture(format!("wf_{}", tex_key), img, TextureOptions::LINEAR);
        ui.ctx().data_mut(|d| d.insert_temp(cache_id, TexCache { key: tex_key, tex: tex.clone() }));
        tex
    };

    let painter = ui.painter_at(rect);
    painter.image(tex.id(), plot, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
    painter.rect_stroke(plot, CornerRadius::ZERO, Stroke::new(1.0, theme::border_strong(dark)), egui::StrokeKind::Outside);

    let ink = theme::ink_muted(dark);
    for i in 0..=4 {
        let u = i as f32 / 4.0;
        let px = plot.left() + u * plot.width();
        painter.text(
            Pos2::new(px, plot.bottom() + 4.0),
            Align2::CENTER_TOP,
            fmt_tick(x_min + u as f64 * (x_max - x_min)),
            FontId::monospace(9.5),
            ink,
        );
        let py = plot.bottom() - u * plot.height();
        painter.text(
            Pos2::new(plot.left() - 5.0, py),
            Align2::RIGHT_CENTER,
            fmt_tick(y_min + u as f64 * (y_max - y_min)),
            FontId::monospace(9.5),
            ink,
        );
    }
    let x_title = if data.x_unit.is_empty() { data.x_label.clone() } else { format!("{} [{}]", data.x_label, data.x_unit) };
    painter.text(Pos2::new(plot.center().x, rect.bottom() - 6.0), Align2::CENTER_BOTTOM, x_title, FontId::proportional(10.5), ink);
    let y_title = if data.y_unit.is_empty() { data.y_label.clone() } else { format!("{} [{}]", data.y_label, data.y_unit) };
    painter.text(Pos2::new(rect.left() + 6.0, plot.top() - 4.0), Align2::LEFT_BOTTOM, y_title, FontId::proportional(9.5), ink);

    // Optional order rays
    if opts.show_orders && !data.order_rays.is_empty() && (y_max - y_min).abs() > 1e-9 {
        let p_clip = ui.painter_at(plot);
        for ray in &data.order_rays {
            let mut pts = Vec::new();
            for i in 0..=32 {
                let t = i as f64 / 32.0;
                let rpm = y_min + (y_max - y_min) * t;
                let f = ray.order * rpm / 60.0;
                if f >= x_min && f <= x_max {
                    let u = ((f - x_min) / (x_max - x_min).max(1e-12)) as f32;
                    let v = ((rpm - y_min) / (y_max - y_min)) as f32;
                    pts.push(Pos2::new(plot.left() + u * plot.width(), plot.bottom() - v * plot.height()));
                }
            }
            if pts.len() >= 2 {
                p_clip.add(Shape::dashed_line(&pts, Stroke::new(1.1, Color32::from_white_alpha(200)), 4.0, 3.0));
                let last = *pts.last().unwrap();
                p_clip.text(last + Vec2::new(-3.0, 3.0), Align2::RIGHT_TOP, &ray.label, FontId::monospace(8.5), Color32::WHITE);
            }
        }
    }

    let bar = Rect::from_min_max(
        Pos2::new(rect.right() - 60.0, plot.top()),
        Pos2::new(rect.right() - 48.0, plot.bottom()),
    );
    paint_colorbar(&painter, bar, opts.cmap, z_min, z_max, z_unit, dark);

    if let Some(hp) = resp.hover_pos()
        && plot.contains(hp)
    {
        let u = ((hp.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
        let v = ((plot.bottom() - hp.y) / plot.height()).clamp(0.0, 1.0);
        let ix = ((u * (nx_src - 1) as f32).round() as usize).min(nx_src - 1);
        let iy = ((v * (ny_src - 1) as f32).round() as usize).min(ny_src - 1);
        let val = mat[iy][ix];
        let sl = data.slice_labels.get(iy).cloned().unwrap_or_else(|| fmt_tick(data.y_values[iy]));
        let txt = format!(
            "{sl}  |  {} {}  |  {}: {} {}",
            fmt_tick(data.x_values[ix]),
            data.x_unit,
            data.z_label,
            fmt_tick(val),
            z_unit
        );
        painter.line_segment([Pos2::new(hp.x, plot.top()), Pos2::new(hp.x, plot.bottom())], Stroke::new(0.9, Color32::from_white_alpha(150)));
        painter.line_segment([Pos2::new(plot.left(), hp.y), Pos2::new(plot.right(), hp.y)], Stroke::new(0.9, Color32::from_white_alpha(150)));
        paint_hover_tooltip(ui, rect, hp, &txt, dark);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_detects_pure_sine_bin() {
        let n = 256usize;
        let fs = 2560.0_f64;
        let f_sig = 250.0_f64;
        let mut re: Vec<f64> = (0..n).map(|i| 3.0 * (2.0 * PI * f_sig * i as f64 / fs).sin()).collect();
        let mut im = vec![0.0; n];
        fft_in_place(&mut re, &mut im);
        let (peak_k, peak_mag) = (1..n / 2)
            .map(|k| (k, (re[k] * re[k] + im[k] * im[k]).sqrt() * 2.0 / n as f64))
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap();
        let peak_f = peak_k as f64 * fs / n as f64;
        assert!((peak_f - f_sig).abs() < 1e-6, "got {peak_f}");
        assert!((peak_mag - 3.0).abs() < 1e-6, "got {peak_mag}");
    }

    #[test]
    fn signal_stft_extracts_frequency_and_rpm_orders() {
        let n = 1024usize;
        let dt = 0.0005;
        let t: Vec<f64> = (0..n).map(|i| i as f64 * dt).collect();
        let rpm: Vec<f64> = (0..n).map(|i| 1200.0 + 3600.0 * i as f64 / n as f64).collect();
        let mut phase = 0.0;
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let f = 2.0 * rpm[i] / 60.0; // 2X order
                phase += 2.0 * PI * f * dt;
                phase.sin()
            })
            .collect();
        let wf = from_signal_stft(&t, &y, "Torque", "N·m", Some(&rpm), Some(400.0)).expect("waterfall built");
        assert_eq!(wf.y_label, "Speed");
        assert!(!wf.order_rays.is_empty());
        assert!(wf.order_rays.iter().any(|r| r.label == "2X"));
        assert!(wf.z_linear.is_some());
        assert!(wf.y_values.len() >= 2);
    }

    #[test]
    fn slice_series_resamples_and_handles_edges() {
        assert!(from_slice_series("x", "Hz", "Hz", "case", "", "mag", "dB", &[], true).is_none());
        let s1 = ("c1".into(), 1.0, (0..20).map(|i| [i as f64, (i as f64).sin()]).collect());
        let s2 = ("c2".into(), 2.0, (0..30).map(|i| [i as f64 * 0.65, (i as f64 * 0.2).cos()]).collect());
        let wf = from_slice_series("Sweep", "Hz", "Hz", "Case", "", "Gain", "dB", &[s1, s2], true).expect("slice wf");
        assert_eq!(wf.z_primary.len(), 2);
        assert!(wf.x_values.len() >= 30);
    }
}
