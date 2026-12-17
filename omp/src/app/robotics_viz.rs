//! Live 3D robotics TCP trajectory overlays, continuum/contact animation telemetry HUD,
//! and 1-click Results Viewer plot presets for MPM continuum, VBD deformables, spatial
//! tendons, mimic joints, hydroelastic contact, contact force sensors, and robotics control blocks.

use super::theme;
use eframe::egui::{self, Color32};
use omp::run::CaseResult;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// Last observed theme darkness of the active 3D viewport (updated by `view3d::View3D::show` and
/// `anim_controls`), allowing `anim_overlay` to choose WCAG-AA theme-aware trace colors without
/// breaking its signature.
static VIEWPORT_DARK: AtomicBool = AtomicBool::new(true);

pub(super) fn set_viewport_dark(dark: bool) {
    VIEWPORT_DARK.store(dark, Ordering::Relaxed);
}

#[derive(Clone, PartialEq, Eq)]
struct CaseCacheKey {
    ptr: usize,
    name: String,
    n_channels: usize,
    n_time: usize,
    n_frames: usize,
}

#[derive(Clone, PartialEq, Eq)]
struct FrameCacheKey {
    case: CaseCacheKey,
    frame: usize,
    show_tcp_trace: bool,
    show_hud: bool,
    dark: bool,
}

struct ParsedCaseCache {
    key: CaseCacheKey,
    /// Owned component -> (channel_name -> channel_idx), sorted alphabetically.
    comp_map: BTreeMap<String, HashMap<String, usize>>,
    tcp_ch: Option<(Option<usize>, Option<usize>, Option<usize>)>,
    ref_ch: (Option<usize>, Option<usize>, Option<usize>),
    has_ref_trace: bool,
    ref_base: [f64; 3],
    ref_pts: Vec<[f64; 3]>,
    full_tcp_pts: Vec<[f64; 3]>,
}

#[derive(Default)]
struct AnimOverlayCache {
    case: Option<ParsedCaseCache>,
    frame_key: Option<FrameCacheKey>,
    frame_overlay: RoboticsAnimOverlay,
}

static OVERLAY_CACHE: OnceLock<Mutex<AnimOverlayCache>> = OnceLock::new();

fn case_key(r: &CaseResult) -> CaseCacheKey {
    let sk = r.store_key();
    CaseCacheKey {
        ptr: ((sk.store_id() as usize).wrapping_mul(31)) ^ (sk.generation() as usize) ^ (r as *const CaseResult as usize),
        name: r.case_name.clone(),
        n_channels: r.channels.len(),
        n_time: r.sample_count(),
        n_frames: r.frame_count(),
    }
}

fn channel_unit(r: &CaseResult, ch_idx: Option<usize>) -> Option<&str> {
    let k = ch_idx?;
    let u = r.channels.get(k)?.unit.trim();
    (!u.is_empty() && u != "-").then_some(u)
}

/// Per-view display toggles for robotics trajectory overlays and live continuum/contact HUD.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoboticsOverlayState {
    pub show_tcp_trace: bool,
    pub show_hud: bool,
}

impl Default for RoboticsOverlayState {
    fn default() -> Self {
        Self { show_tcp_trace: true, show_hud: true }
    }
}

/// Output of [`anim_overlay`] for one animation frame, ready to merge into `view3d::DrawOpts`.
#[derive(Default, Clone, Debug)]
pub struct RoboticsAnimOverlay {
    /// 3D polylines `(world_points, color, width_px)` (e.g. TCP path & target reference trace).
    pub polylines: Vec<(Vec<[f64; 3]>, Color32, f32)>,
    /// Depth-tested 3D marker dots `(world_pos, color, diameter_px)` (current TCP & target).
    pub dots: Vec<([f64; 3], Color32, f32)>,
    /// Concise single-line telemetry summaries at the active frame for the viewport HUD overlay.
    pub hud_lines: Vec<String>,
}

/// Per-component channel index lookup (`comp_name -> (channel_name -> channel_idx)`), sorted alphabetically.
type CompMap<'a> = BTreeMap<&'a str, HashMap<&'a str, usize>>;

fn group_channels(r: &CaseResult) -> CompMap<'_> {
    let mut map: CompMap<'_> = BTreeMap::new();
    for (idx, ch) in r.channels.iter().enumerate() {
        map.entry(ch.comp.as_str()).or_default().insert(ch.name.as_str(), idx);
    }
    map
}

#[inline]
fn is_mpm_comp(chs: &HashMap<&str, usize>) -> bool {
    chs.contains_key("particle_count") || (chs.contains_key("total_mass") && chs.contains_key("rigid_fx"))
}

#[inline]
fn is_vbd_comp(chs: &HashMap<&str, usize>) -> bool {
    !is_mpm_comp(chs) && (chs.contains_key("vertex_count") || chs.contains_key("elastic_energy"))
}

#[inline]
fn is_tendon_comp(chs: &HashMap<&str, usize>) -> bool {
    chs.contains_key("capstan_ratio")
        || chs.contains_key("wrap_angle")
        || (chs.contains_key("tension_start") && chs.contains_key("tension_end"))
}

#[inline]
fn is_mimic_comp(chs: &HashMap<&str, usize>) -> bool {
    chs.contains_key("master_coord") || chs.contains_key("slave_coord")
}

#[inline]
fn is_hydro_comp(chs: &HashMap<&str, usize>) -> bool {
    chs.contains_key("patch_area") || chs.contains_key("peak_pressure")
}

#[inline]
fn is_contact_sensor_comp(chs: &HashMap<&str, usize>) -> bool {
    chs.contains_key("n_contacts") && (chs.contains_key("fn") || chs.contains_key("ft"))
}

#[inline]
fn is_robotics_ctrl_comp(comp: &str, chs: &HashMap<&str, usize>) -> bool {
    if chs.contains_key("pos_err_norm")
        || chs.contains_key("force_err_norm")
        || chs.contains_key("tcp_x")
        || (chs.contains_key("pos_err") && chs.contains_key("rot_err"))
    {
        return true;
    }
    if chs.contains_key("out1") {
        let low = comp.to_ascii_lowercase();
        if low.contains("policy") || low.contains("onnx") || low.contains("diff_ik") || low.contains("diffik") {
            return true;
        }
    }
    false
}

/// Returns `true` when `r` contains result channels from any MPM, VBD, spatial tendon, mimic joint,
/// hydroelastic contact, contact wrench sensor, or robotics control (`ctl_ik`/`ctl_diff_ik`/`ctl_osc`/`ctl_onnx`) component.
pub fn has_new_components(r: &CaseResult) -> bool {
    let map = group_channels(r);
    map.iter().any(|(&comp, chs)| {
        is_mpm_comp(chs)
            || is_vbd_comp(chs)
            || is_tendon_comp(chs)
            || is_mimic_comp(chs)
            || is_hydro_comp(chs)
            || is_contact_sensor_comp(chs)
            || is_robotics_ctrl_comp(comp, chs)
    })
}

/// Maps an animation frame index (`r.frame_at`) to the nearest time-series sample index (`r.time_cow()`).
fn sample_index(r: &CaseResult, frame: usize) -> usize {
    let n = r.sample_count();
    if n == 0 {
        return 0;
    }
    let nf = r.frame_count();
    if nf == n {
        return frame.min(n - 1);
    }
    if nf > 0
        && let Some(fr) = r.frame_at(frame.min(nf - 1))
    {
        let time = r.time_cow();
        let idx = time.partition_point(|&t| t < fr.t);
        if idx == 0 {
            0
        } else if idx >= time.len() {
            time.len().saturating_sub(1)
        } else if (fr.t - time[idx - 1]) <= (time[idx] - fr.t) {
            idx - 1
        } else {
            idx
        }
    } else {
        frame.min(n - 1)
    }
}

#[inline]
fn val_at(r: &CaseResult, ch_idx: Option<usize>, si: usize) -> Option<f64> {
    let k = ch_idx?;
    let len = r.channel_len(k);
    if len == 0 {
        return None;
    }
    let v = r.channel_at(k, si.min(len - 1))?;
    v.is_finite().then_some(v)
}

#[inline]
fn series_nonzero(r: &CaseResult, k: usize) -> bool {
    if let Some(cs) = r.channel_summary(k) {
        return cs.finite_count > 0 && (cs.min.abs() > 1e-12 || cs.max.abs() > 1e-12);
    }
    let s = r.channel_cow(k);
    s.iter().any(|&v| v.is_finite() && v.abs() > 1e-12)
}

/// Resolves `(ix, iy, iz)` channel indices for an actual 3D TCP trace (`tcp_x/y/z` or
/// `TcpProbe`/`EndEffector`/`Tool` `position x/y/z`).
fn find_tcp_channels(map: &CompMap<'_>) -> Option<(Option<usize>, Option<usize>, Option<usize>)> {
    // 1. Explicit `tcp_x` / `tcp_y` / `tcp_z`
    for chs in map.values() {
        if let (Some(&ix), Some(&iy)) = (chs.get("tcp_x"), chs.get("tcp_y")) {
            return Some((Some(ix), Some(iy), chs.get("tcp_z").copied()));
        }
    }
    // 2. Named end-effector / TCP probe (`position x`, `position y`, `position z`)
    for (&comp, chs) in map {
        let low = comp.to_ascii_lowercase();
        let looks_like_tcp = low.contains("tcp")
            || low.contains("endeffector")
            || low.contains("end_effector")
            || low == "ee"
            || low.starts_with("ee_")
            || low.ends_with("_ee")
            || low == "tool";
        if looks_like_tcp && let (Some(&ix), Some(&iy)) = (chs.get("position x"), chs.get("position y")) {
            return Some((Some(ix), Some(iy), chs.get("position z").copied()));
        }
    }
    None
}

/// Resolves `(rx, ry, rz)` channel indices for reference trajectory generators (`RefX` / `RefY` / `RefZ`).
fn find_ref_channels(map: &CompMap<'_>) -> (Option<usize>, Option<usize>, Option<usize>) {
    let find_axis = |names: &[&str]| -> Option<usize> {
        for (&comp, chs) in map {
            let low = comp.to_ascii_lowercase();
            if names.iter().any(|&n| low == n) {
                if let Some(&k) = chs.get("out").or_else(|| chs.get("out1")) {
                    return Some(k);
                }
                if let Some(&k) = chs.values().next() {
                    return Some(k);
                }
            }
        }
        None
    };
    let rx = find_axis(&["refx", "ref_x", "targetx", "target_x"]);
    let ry = find_axis(&["refy", "ref_y", "targety", "target_y"]);
    let rz = find_axis(&["refz", "ref_z", "targetz", "target_z"]);
    (rx, ry, rz)
}

fn has_tcp_channels(r: &CaseResult) -> bool {
    let map = group_channels(r);
    if find_tcp_channels(&map).is_some() {
        return true;
    }
    let (rx, ry, rz) = find_ref_channels(&map);
    (rx.is_some() as u8 + ry.is_some() as u8 + rz.is_some() as u8) >= 2
}

/// Samples a 3D trajectory over `[0..=end_idx]` with bounded vertex count (preserving `end_idx` exactly).
fn sample_polyline(
    r: &CaseResult,
    chs: (Option<usize>, Option<usize>, Option<usize>),
    fallback: [f64; 3],
    end_idx: usize,
) -> Vec<[f64; 3]> {
    let n_total = r.sample_count();
    if n_total == 0 {
        return Vec::new();
    }
    let sx = chs.0.map(|k| r.channel_cow(k));
    let sy = chs.1.map(|k| r.channel_cow(k));
    let sz = chs.2.map(|k| r.channel_cow(k));
    let get = |s: &Option<std::borrow::Cow<'_, [f64]>>, i: usize, fb: f64| -> f64 {
        s.as_deref()
            .filter(|v| !v.is_empty())
            .map(|v| v[i.min(v.len() - 1)])
            .filter(|v| v.is_finite())
            .unwrap_or(fb)
    };
    let last = end_idx.min(n_total - 1);
    let stride = ((last + 1) / 600).max(1);
    let mut pts = Vec::with_capacity((last / stride) + 2);
    let mut i = 0;
    loop {
        let p = [get(&sx, i, fallback[0]), get(&sy, i, fallback[1]), get(&sz, i, fallback[2])];
        if p.iter().all(|v| v.is_finite()) {
            pts.push(p);
        }
        if i >= last {
            break;
        }
        i = (i + stride).min(last);
    }
    pts
}

fn fmt_pressure(pa: f64) -> String {
    let ap = pa.abs();
    if ap >= 1.0e5 {
        format!("{:.3} MPa", pa * 1e-6)
    } else if ap >= 1.0e3 {
        format!("{:.1} kPa", pa * 1e-3)
    } else {
        format!("{:.1} Pa", pa)
    }
}

fn fmt_pos_err(m: f64) -> String {
    let am = m.abs();
    if am >= 0.1 {
        format!("{:.3} m", m)
    } else if am >= 1e-5 || am == 0.0 {
        format!("{:.2} mm", m * 1e3)
    } else {
        format!("{:.2} µm", m * 1e6)
    }
}

fn build_parsed_case(r: &CaseResult, key: CaseCacheKey) -> ParsedCaseCache {
    let map = group_channels(r);
    let tcp_ch = find_tcp_channels(&map);
    let ref_ch = find_ref_channels(&map);
    let n_ref_axes = ref_ch.0.is_some() as u8 + ref_ch.1.is_some() as u8 + ref_ch.2.is_some() as u8;
    let has_ref_trace = n_ref_axes >= 2 || (n_ref_axes >= 1 && tcp_ch.is_some());
    let n_last = r.sample_count().saturating_sub(1);
    let ref_base = tcp_ch
        .map(|c| [val_at(r, c.0, 0).unwrap_or(0.0), val_at(r, c.1, 0).unwrap_or(0.0), val_at(r, c.2, 0).unwrap_or(0.0)])
        .unwrap_or([0.0; 3]);
    let ref_pts = if has_ref_trace { sample_polyline(r, ref_ch, ref_base, n_last) } else { Vec::new() };
    let full_tcp_pts = match tcp_ch {
        Some(c) => sample_polyline(r, c, [0.0; 3], n_last),
        None => Vec::new(),
    };
    let comp_map: BTreeMap<String, HashMap<String, usize>> = map
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.into_iter().map(|(ck, idx)| (ck.to_string(), idx)).collect()))
        .collect();
    ParsedCaseCache { key, comp_map, tcp_ch, ref_ch, has_ref_trace, ref_base, ref_pts, full_tcp_pts }
}

/// Builds 3D TCP trajectory polylines, current-frame marker dots, and concise live telemetry HUD lines
/// for `frame` based on `state`. Results are cached per `(case, frame, toggles, theme)`.
pub fn anim_overlay(r: &CaseResult, frame: usize, state: &RoboticsOverlayState) -> RoboticsAnimOverlay {
    if r.channels.is_empty() || r.sample_count() == 0 {
        return RoboticsAnimOverlay::default();
    }
    let dark = VIEWPORT_DARK.load(Ordering::Relaxed);
    let ck = case_key(r);
    let fk =
        FrameCacheKey { case: ck.clone(), frame, show_tcp_trace: state.show_tcp_trace, show_hud: state.show_hud, dark };

    let cache_mutex = OVERLAY_CACHE.get_or_init(|| Mutex::new(AnimOverlayCache::default()));
    let mut cache = cache_mutex.lock().unwrap_or_else(|e| e.into_inner());
    if cache.frame_key.as_ref() == Some(&fk) {
        return cache.frame_overlay.clone();
    }
    if cache.case.as_ref().is_none_or(|c| c.key != ck) {
        cache.case = Some(build_parsed_case(r, ck));
    }
    let parsed = cache.case.as_ref().unwrap();

    let mut out = RoboticsAnimOverlay::default();
    let si = sample_index(r, frame);

    // Theme-aware trace colors (WCAG-AA non-text contrast on both dark and light 3D viewports)
    let ref_line_base = theme::series_line(5, dark); // sky cyan
    let ref_line_col = Color32::from_rgba_unmultiplied(ref_line_base.r(), ref_line_base.g(), ref_line_base.b(), 195);
    let act_line_col = theme::series_line(1, dark); // orange
    let act_guide_col = Color32::from_rgba_unmultiplied(act_line_col.r(), act_line_col.g(), act_line_col.b(), 110);
    let act_head_col = theme::iface_active(dark);

    let mut drew_ref = false;
    let mut drew_act = false;

    // 1. 3D TCP actual & reference trajectory traces
    if state.show_tcp_trace {
        let tcp_now = parsed.tcp_ch.map(|c| {
            [val_at(r, c.0, si).unwrap_or(0.0), val_at(r, c.1, si).unwrap_or(0.0), val_at(r, c.2, si).unwrap_or(0.0)]
        });

        // Reference / target path (drawn underneath actual TCP path)
        if parsed.has_ref_trace {
            if parsed.ref_pts.len() >= 2 {
                out.polylines.push((parsed.ref_pts.clone(), ref_line_col, 1.8));
                drew_ref = true;
            }
            let ref_cur = [
                val_at(r, parsed.ref_ch.0, si).unwrap_or(parsed.ref_base[0]),
                val_at(r, parsed.ref_ch.1, si).unwrap_or(parsed.ref_base[1]),
                val_at(r, parsed.ref_ch.2, si).unwrap_or(parsed.ref_base[2]),
            ];
            if ref_cur.iter().all(|v| v.is_finite()) {
                out.dots.push((ref_cur, ref_line_base, 7.0));
                drew_ref = true;
            }
        }

        // Actual TCP path: subtle full-run guide + vivid active trail + bright head marker
        if let Some(c) = parsed.tcp_ch {
            if parsed.full_tcp_pts.len() >= 2 {
                out.polylines.push((parsed.full_tcp_pts.clone(), act_guide_col, 1.5));
                drew_act = true;
            }
            if si > 0 {
                let active_pts = sample_polyline(r, c, [0.0; 3], si);
                if active_pts.len() >= 2 {
                    out.polylines.push((active_pts, act_line_col, 2.8));
                    drew_act = true;
                }
            }
            if let Some(p) = tcp_now
                && p.iter().all(|v| v.is_finite())
            {
                out.dots.push((p, act_head_col, 9.0));
                drew_act = true;
            }
        }
    }

    // 2. Concise single-line telemetry HUD per active new component
    if state.show_hud {
        match (drew_ref, drew_act) {
            (true, true) => out.hud_lines.push("TCP path: cyan = ref · orange = actual".into()),
            (true, false) => out.hud_lines.push("TCP path: cyan = ref".into()),
            (false, true) => out.hud_lines.push("TCP path: orange = actual".into()),
            (false, false) => {}
        }

        let map: BTreeMap<&str, HashMap<&str, usize>> = parsed
            .comp_map
            .iter()
            .map(|(k, v)| (k.as_str(), v.iter().map(|(ck, &idx)| (ck.as_str(), idx)).collect()))
            .collect();

        // MPM continuum domains
        for (&comp, chs) in &map {
            if !is_mpm_comp(chs) {
                continue;
            }
            let mut parts: Vec<String> = Vec::with_capacity(4);
            if let Some(n) = val_at(r, chs.get("particle_count").copied(), si) {
                parts.push(format!("{} pts", n.round() as u64));
            }
            if let Some(m) = val_at(r, chs.get("total_mass").copied(), si) {
                parts.push(format!("M={m:.2} kg"));
            }
            if let (Some(fx), Some(fy), Some(fz)) = (
                val_at(r, chs.get("rigid_fx").copied(), si),
                val_at(r, chs.get("rigid_fy").copied(), si),
                val_at(r, chs.get("rigid_fz").copied(), si),
            ) {
                parts.push(format!("F=({fx:.1}, {fy:.1}, {fz:.1}) N"));
            } else if let Some(ke) = val_at(r, chs.get("kinetic_energy").copied(), si) {
                parts.push(format!("KE={ke:.3} J"));
            }
            if !parts.is_empty() {
                out.hud_lines.push(format!("MPM {comp}: {}", parts.join(" · ")));
            }
        }

        // VBD deformable bodies
        for (&comp, chs) in &map {
            if !is_vbd_comp(chs) {
                continue;
            }
            let mut parts: Vec<String> = Vec::with_capacity(4);
            if let Some(v) = val_at(r, chs.get("vertex_count").copied(), si) {
                parts.push(format!("{} vtx", v.round() as u64));
            }
            if let Some(ke) = val_at(r, chs.get("kinetic_energy").copied(), si) {
                parts.push(format!("KE={ke:.3} J"));
            }
            if let Some(d) = val_at(r, chs.get("max_disp").copied(), si) {
                parts.push(format!("max disp={d:.3} m"));
            } else if let Some(pe) = val_at(r, chs.get("elastic_energy").copied(), si) {
                parts.push(format!("U={pe:.3} J"));
            }
            if !parts.is_empty() {
                out.hud_lines.push(format!("VBD {comp}: {}", parts.join(" · ")));
            }
        }

        // Spatial tendons
        for (&comp, chs) in &map {
            if !is_tendon_comp(chs) {
                continue;
            }
            let mut parts: Vec<String> = Vec::with_capacity(3);
            match (val_at(r, chs.get("tension_start").copied(), si), val_at(r, chs.get("tension_end").copied(), si)) {
                (Some(t0), Some(t1)) => parts.push(format!("T={t0:.1}→{t1:.1} N")),
                (Some(t0), None) => parts.push(format!("T={t0:.1} N")),
                (None, Some(t1)) => parts.push(format!("T={t1:.1} N")),
                (None, None) => {}
            }
            if let Some(rat) = val_at(r, chs.get("capstan_ratio").copied(), si) {
                parts.push(format!("ratio={rat:.3}"));
            }
            if let Some(w) = val_at(r, chs.get("wrap_angle").copied(), si) {
                parts.push(format!("wrap={:.1}°", w.to_degrees()));
            }
            if !parts.is_empty() {
                out.hud_lines.push(format!("Tendon {comp}: {}", parts.join(" · ")));
            }
        }

        // Mimic joints (with explicit channel units)
        for (&comp, chs) in &map {
            if !is_mimic_comp(chs) {
                continue;
            }
            let mut parts: Vec<String> = Vec::with_capacity(3);
            let m_idx = chs.get("master_coord").copied();
            let s_idx = chs.get("slave_coord").copied();
            let q_unit = channel_unit(r, m_idx).or_else(|| channel_unit(r, s_idx)).unwrap_or("rad/m");
            if let (Some(qm), Some(qs)) = (val_at(r, m_idx, si), val_at(r, s_idx, si)) {
                parts.push(format!("q={qm:.4}→{qs:.4} {q_unit}"));
            }
            let e_idx = chs.get("error").copied();
            if let Some(err) = val_at(r, e_idx, si) {
                let eu = channel_unit(r, e_idx).unwrap_or(q_unit);
                parts.push(format!("err={err:.2e} {eu}"));
            }
            let eff_idx = chs.get("effort").copied();
            if let Some(eff) = val_at(r, eff_idx, si) {
                let eff_u = channel_unit(r, eff_idx).unwrap_or("N·m/N");
                parts.push(format!("effort={eff:.2} {eff_u}"));
            }
            if !parts.is_empty() {
                out.hud_lines.push(format!("Mimic {comp}: {}", parts.join(" · ")));
            }
        }

        // Hydroelastic contacts
        for (&comp, chs) in &map {
            if !is_hydro_comp(chs) {
                continue;
            }
            let mut parts: Vec<String> = Vec::with_capacity(3);
            if let Some(fn_v) = val_at(r, chs.get("fn").copied(), si) {
                parts.push(format!("Fn={fn_v:.1} N"));
            }
            if let Some(pmax) = val_at(r, chs.get("peak_pressure").copied(), si) {
                parts.push(format!("p_max={}", fmt_pressure(pmax)));
            }
            if let Some(area) = val_at(r, chs.get("patch_area").copied(), si) {
                parts.push(format!("A={area:.2e} m²"));
            }
            if !parts.is_empty() {
                out.hud_lines.push(format!("Hydro {comp}: {}", parts.join(" · ")));
            }
        }

        // Contact wrench sensors
        for (&comp, chs) in &map {
            if !is_contact_sensor_comp(chs) {
                continue;
            }
            let mut parts: Vec<String> = Vec::with_capacity(3);
            if let Some(fn_v) = val_at(r, chs.get("fn").copied(), si) {
                parts.push(format!("Fn={fn_v:.2} N"));
            }
            if let Some(ft_v) = val_at(r, chs.get("ft").copied(), si) {
                parts.push(format!("Ft={ft_v:.2} N"));
            }
            if let Some(nc) = val_at(r, chs.get("n_contacts").copied(), si) {
                parts.push(format!("n={}", nc.round() as u64));
            }
            if !parts.is_empty() {
                out.hud_lines.push(format!("Contact {comp}: {}", parts.join(" · ")));
            }
        }

        // Robotics controllers (IK, Diff-IK, OSC, ONNX policy)
        for (&comp, chs) in &map {
            if !is_robotics_ctrl_comp(comp, chs) {
                continue;
            }
            let mut parts: Vec<String> = Vec::with_capacity(3);
            let pos_e =
                val_at(r, chs.get("pos_err_norm").copied(), si).or_else(|| val_at(r, chs.get("pos_err").copied(), si));
            if let Some(pe) = pos_e {
                parts.push(format!("pos_err={}", fmt_pos_err(pe)));
            }
            if let Some(fe) = val_at(r, chs.get("force_err_norm").copied(), si) {
                parts.push(format!("force_err={fe:.2} N"));
            } else if let Some(re) = val_at(r, chs.get("rot_err").copied(), si) {
                parts.push(format!("rot_err={:.2}°", re.to_degrees()));
            }
            if parts.is_empty() {
                let mut outs = Vec::new();
                let mut unit_opt: Option<&str> = None;
                for k in 1..=3 {
                    let key = format!("out{k}");
                    let idx = chs.get(key.as_str()).copied();
                    if let Some(v) = val_at(r, idx, si) {
                        if unit_opt.is_none() {
                            unit_opt = channel_unit(r, idx);
                        }
                        outs.push(format!("{v:.2}"));
                    }
                }
                if !outs.is_empty() {
                    let u_str = unit_opt.map(|u| format!(" {u}")).unwrap_or_else(|| " (cmd)".into());
                    parts.push(format!("u=[{}]{u_str}", outs.join(", ")));
                }
            }
            if !parts.is_empty() {
                let tag = if chs.contains_key("force_err_norm") {
                    "OSC"
                } else if chs.contains_key("pos_err") || chs.contains_key("pos_err_norm") {
                    "IK/OSC"
                } else {
                    "Policy"
                };
                out.hud_lines.push(format!("{tag} {comp}: {}", parts.join(" · ")));
            }
        }
    }

    cache.frame_key = Some(fk);
    cache.frame_overlay = out.clone();
    out
}

/// Compact Animation sidebar section ("Robotics & Continuum") toggling TCP path trace & live telemetry HUD.
pub fn anim_controls(state: &mut RoboticsOverlayState, ui: &mut egui::Ui, r: &CaseResult) {
    set_viewport_dark(ui.visuals().dark_mode);
    if !has_new_components(r) {
        return;
    }
    let dark = ui.visuals().dark_mode;
    ui.separator();
    egui::CollapsingHeader::new(theme::semibold("Robotics & continuum").color(theme::ink_primary(dark)))
        .id_salt("robotics_continuum_anim_ctrl")
        .default_open(false)
        .show(ui, |ui| {
            if has_tcp_channels(r) {
                ui.checkbox(&mut state.show_tcp_trace, "TCP trajectory trace").on_hover_text(
                    "Draw 3D end-effector path and reference target trajectory with current-frame markers",
                );
            }
            ui.checkbox(&mut state.show_hud, "Live telemetry HUD").on_hover_text(
                "Show concise MPM, VBD, tendon, hydroelastic, contact, and robotics read-outs in the 3D overlay",
            );
        });
}

/// Returns 1-click preset channel index groups (`r.channels`) for every active domain in `r`:
/// `"MPM Continuum"`, `"VBD Deformable"`, `"Tendons & Mimic"`, `"Hydroelastic Contact"`,
/// `"Contact Sensors"`, and `"Robotics Control"`.
pub fn quick_plot_presets(r: &CaseResult) -> Vec<(&'static str, Vec<usize>)> {
    let map = group_channels(r);
    let mut presets: Vec<(&'static str, Vec<usize>)> = Vec::new();

    let push_unique = |dst: &mut Vec<usize>, idx: usize| {
        if !dst.contains(&idx) {
            dst.push(idx);
        }
    };

    // 1. MPM Continuum
    let mut mpm_idx = Vec::new();
    for chs in map.values().filter(|c| is_mpm_comp(c)) {
        for name in ["rigid_fx", "rigid_fz", "com_z", "kinetic_energy", "max_speed", "total_mass"] {
            if let Some(&k) = chs.get(name) {
                push_unique(&mut mpm_idx, k);
            }
        }
        if let Some(&k) = chs.get("rigid_fy")
            && series_nonzero(r, k)
        {
            push_unique(&mut mpm_idx, k);
        }
    }
    if !mpm_idx.is_empty() {
        presets.push(("MPM continuum", mpm_idx));
    }

    // 2. VBD Deformable
    let mut vbd_idx = Vec::new();
    for chs in map.values().filter(|c| is_vbd_comp(c)) {
        for name in ["com_z", "max_disp", "kinetic_energy", "elastic_energy", "rigid_fz"] {
            if let Some(&k) = chs.get(name) {
                push_unique(&mut vbd_idx, k);
            }
        }
        for name in ["rigid_fx", "rigid_fy"] {
            if let Some(&k) = chs.get(name)
                && series_nonzero(r, k)
            {
                push_unique(&mut vbd_idx, k);
            }
        }
    }
    if !vbd_idx.is_empty() {
        presets.push(("VBD deformable", vbd_idx));
    }

    // 3. Tendons & Mimic
    let mut tm_idx = Vec::new();
    for chs in map.values().filter(|c| is_tendon_comp(c)) {
        for name in ["tension_start", "tension_end", "capstan_ratio", "wrap_angle", "length"] {
            if let Some(&k) = chs.get(name) {
                push_unique(&mut tm_idx, k);
            }
        }
    }
    for chs in map.values().filter(|c| is_mimic_comp(c)) {
        for name in ["master_coord", "slave_coord", "error", "effort"] {
            if let Some(&k) = chs.get(name) {
                push_unique(&mut tm_idx, k);
            }
        }
    }
    if !tm_idx.is_empty() {
        presets.push(("Tendons & mimic", tm_idx));
    }

    // 4. Hydroelastic Contact
    let mut hydro_idx = Vec::new();
    for chs in map.values().filter(|c| is_hydro_comp(c)) {
        for name in ["fn", "ft", "fz", "tz", "peak_pressure", "patch_area", "max_penetration"] {
            if let Some(&k) = chs.get(name) {
                push_unique(&mut hydro_idx, k);
            }
        }
    }
    if !hydro_idx.is_empty() {
        presets.push(("Hydroelastic contact", hydro_idx));
    }

    // 5. Contact Sensors
    let mut cs_idx = Vec::new();
    for chs in map.values().filter(|c| is_contact_sensor_comp(c)) {
        for name in ["fn", "ft", "fz", "fx", "n_contacts"] {
            if let Some(&k) = chs.get(name) {
                push_unique(&mut cs_idx, k);
            }
        }
    }
    if !cs_idx.is_empty() {
        presets.push(("Contact sensors", cs_idx));
    }

    // 6. Robotics Control (controllers + TCP probe + RefX/Y/Z)
    let mut rob_idx = Vec::new();
    for (&comp, chs) in &map {
        if is_robotics_ctrl_comp(comp, chs) {
            for name in [
                "pos_err_norm",
                "pos_err",
                "force_err_norm",
                "rot_err",
                "tcp_x",
                "tcp_y",
                "tcp_z",
                "out1",
                "out2",
                "out3",
            ] {
                if let Some(&k) = chs.get(name) {
                    push_unique(&mut rob_idx, k);
                }
            }
        }
    }
    if !rob_idx.is_empty() {
        if let Some((ix, iy, iz)) = find_tcp_channels(&map) {
            for k in [ix, iy, iz].into_iter().flatten() {
                push_unique(&mut rob_idx, k);
            }
        }
        let (rx, ry, rz) = find_ref_channels(&map);
        for k in [rx, ry, rz].into_iter().flatten() {
            push_unique(&mut rob_idx, k);
        }
        presets.push(("Robotics control", rob_idx));
    }

    presets
}

/// Renders compact 1-click preset chips at the top of `RTab::Plots` for every active new domain in `r`.
/// Clicking a chip selects its curated channel group; Shift-clicking adds those channels to `selected`.
pub fn plot_preset_bar(ui: &mut egui::Ui, r: &CaseResult, selected: &mut BTreeSet<(String, String)>) {
    let presets = quick_plot_presets(r);
    if presets.is_empty() {
        return;
    }
    let dark = ui.visuals().dark_mode;
    let shift = ui.input(|i| i.modifiers.shift);
    ui.horizontal_wrapped(|ui| {
        ui.label(theme::semibold("Quick presets:").size(11.5).color(theme::ink_muted(dark)));
        for (label, idxs) in presets {
            let all_on = !idxs.is_empty()
                && idxs.iter().all(|&k| {
                    r.channels.get(k).is_some_and(|ch| selected.contains(&(ch.comp.clone(), ch.name.clone())))
                });
            let resp = ui
                .selectable_label(all_on, format!("{label} ({})", idxs.len()))
                .on_hover_text("Click to plot this preset group (Shift-click to add to current selection)");
            if resp.clicked() {
                if !shift {
                    selected.clear();
                }
                for k in idxs {
                    if let Some(ch) = r.channels.get(k) {
                        selected.insert((ch.comp.clone(), ch.name.clone()));
                    }
                }
            }
        }
    });
    ui.separator();
}
