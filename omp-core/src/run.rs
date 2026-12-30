//! Runs a study (transient, static, modal) for every active case and collects results,
//! followed by additional analyses (WBM acoustics).

use crate::assemble::{self, Anchor, Built, Visual};
use crate::model::{Project, StudyKind};
use crate::wbm_link::{BodyHistory, Spectrum};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

pub(crate) use crate::exec::with_thread_budget;
pub use crate::exec::{
    CFD_DEVICES_ENV, EvalMode, MAX_PARALLEL_CASES_ENV, STOPPED, assembly_lock, run_with_budget, thread_budget,
};
pub use crate::math::orient_outward;
pub use crate::result::{
    ChannelMeta, Curve, CurveDomain, FatigueMapResult, FeVolumeCells, Harmonic, MAX_FULL_TERRAIN_TILES, Mode,
    RESULTS_FORMAT, Snapshot, SoilAccum, StressTensorFrame, TERRAIN_TILE, TerrainTile, soil_at,
};
use crate::result_store::ResultSink;
pub use crate::result_store::{
    ChannelSummary, DomainResult, DomainSections, FrameRef, ResultStore, StoreKey, StoreStats,
};

/// Cargo profile name (`release`, `dist`, `debug`, ...) that built `omp-core`.
pub const BUILD_PROFILE: &str = env!("OMP_BUILD_PROFILE");
/// Rust optimization level (`0`, `1`, `2`, `3`, `s`, `z`) of `omp-core`.
pub const CORE_OPT_LEVEL: &str = env!("OMP_CORE_OPT_LEVEL");

/// Concise build-profile tag for run startup logs and CLI info, e.g. `[profile=release, omp-core opt-level=1]`.
pub fn build_profile_tag() -> String {
    format!("[profile={BUILD_PROFILE}, omp-core opt-level={CORE_OPT_LEVEL}]")
}

/// Visual state in double precision (differences of tiny response states lose everything in f32).
struct RawState {
    bodies: Vec<[f64; 7]>,
    nodes: Vec<f64>,
    mp: Vec<Vec<f64>>,
    field: Vec<f64>,
    stress: Vec<Vec<f64>>,
    arrows: Vec<[f64; 6]>,
}

fn raw_state(b: &mut Built) -> RawState {
    let mut bodies: Vec<[f64; 7]> = (0..b.n_bodies as i32)
        .map(|i| {
            let s = b.sim.body_get(i);
            [s[0], s[1], s[2], s[3], s[4], s[5], s[6]]
        })
        .collect();
    for drive in &b.gear_preview_drives {
        let p = drive.pose(&bodies, &mut b.sim);
        bodies.push(p);
    }
    let nn = b.sim.node_count();
    let nodes = b.sim.nodes_pos(0, nn);
    let mp = b.mp_solids.clone().iter().map(|s| b.sim.mp_nodes(*s)).collect();
    let field = if b.has_field { b.sim.nodes_field(0, nn) } else { vec![] };
    let stress = b.stress_parts.clone().iter().map(|(p, n)| b.sim.fe_part_stress(*p, *n)).collect();
    let arrows = b
        .arrows
        .clone()
        .iter()
        .map(|a| match a.src {
            assemble::ArrowSrc::Item(i) => {
                let v = b.sim.item_get(i);
                let g = |k: usize| v.get(k).copied().unwrap_or(0.0);
                [g(0), g(1), g(2), g(3), g(4), g(5)]
            }
            assemble::ArrowSrc::Contact(body) => {
                let e = b.sim.body_get_ext(body);
                [e[3], e[4], e[5], e[6], e[7], e[8]]
            }
        })
        .collect();
    RawState { bodies, nodes, mp, field, stress, arrows }
}

/// Exact closed-form maximum von Mises equivalent stress [Pa] over harmonic phase $\theta \in [0, 2\pi)$
/// for a 3D complex Cauchy stress tensor $\tilde{\boldsymbol{\sigma}} = \text{re} + i\,\text{im}$ in
/// Voigt order `[sxx, syy, szz, txy, tyz, txz]`.
pub fn complex_von_mises_max(re: [f64; 6], im: [f64; 6]) -> f64 {
    crate::psd::complex_von_mises_max(re, im)
}

impl Harmonic {
    fn zeros(freq: f64, s: &RawState) -> Harmonic {
        Harmonic {
            freq,
            bodies: vec![[[0.0; 2]; 6]; s.bodies.len()],
            nodes: vec![[[0.0; 2]; 3]; s.nodes.len() / 3],
            mp: s.mp.iter().map(|m| vec![[[0.0; 2]; 4]; m.len() / 4]).collect(),
            field: vec![[0.0; 2]; s.field.len()],
            stress: s.stress.iter().map(|e| vec![[0.0; 2]; e.len()]).collect(),
            arrows: vec![[[0.0; 2]; 6]; s.arrows.len()],
        }
    }

    /// Stores part `part` (0 = Re, 1 = Im) from the state `s` = x0 + sc·X_part.
    fn set(&mut self, part: usize, s: &RawState, x0: &RawState, sc: f64) {
        let d = |a: f64, b: f64| ((a - b) / sc) as f32;
        for (h, (a, b)) in self.bodies.iter_mut().zip(s.bodies.iter().zip(&x0.bodies)) {
            for k in 0..3 {
                h[k][part] = d(a[k], b[k]);
            }
            // absolute rotation dq = q ⊗ q0⁻¹ ≈ (1, θ/2)
            let q0i = [b[3], -b[4], -b[5], -b[6]];
            let mut dq = assemble::qmul([a[3], a[4], a[5], a[6]], q0i);
            if dq[0] < 0.0 {
                dq = dq.map(|x| -x);
            }
            for k in 0..3 {
                h[3 + k][part] = (2.0 * dq[1 + k] / sc) as f32;
            }
        }
        for (i, h) in self.nodes.iter_mut().enumerate() {
            for k in 0..3 {
                h[k][part] = d(s.nodes[3 * i + k], x0.nodes[3 * i + k]);
            }
        }
        for (hm, (a, b)) in self.mp.iter_mut().zip(s.mp.iter().zip(&x0.mp)) {
            for (i, h) in hm.iter_mut().enumerate() {
                for k in 0..4 {
                    h[k][part] = d(a[4 * i + k], b[4 * i + k]);
                }
            }
        }
        for (h, (a, b)) in self.field.iter_mut().zip(s.field.iter().zip(&x0.field)) {
            h[part] = d(*a, *b);
        }
        for (hs, (a, b)) in self.stress.iter_mut().zip(s.stress.iter().zip(&x0.stress)) {
            for (h, (x, y)) in hs.iter_mut().zip(a.iter().zip(b)) {
                h[part] = d(*x, *y);
            }
        }
        for (h, (a, b)) in self.arrows.iter_mut().zip(s.arrows.iter().zip(&x0.arrows)) {
            for k in 0..6 {
                h[k][part] = d(a[k], b[k]);
            }
        }
    }

    /// Replaces `self.stress` for unstressed elements (`x0.stress == 0`) with the exact 3D complex
    /// von Mises phase-maximum amplitude and critical phase angle computed directly from the complex
    /// Cauchy stress tensors `t_re + i * t_im`, avoiding extra `freq_show` phase evaluations.
    fn set_stress_from_tensors(
        &mut self,
        t_re: &[Vec<[f64; 6]>],
        t_im: &[Vec<[f64; 6]>],
        x0_stress: &[Vec<f64>],
        sc: f64,
    ) {
        let inv_sc = 1.0 / sc;
        for (p, hs) in self.stress.iter_mut().enumerate() {
            let Some(tre) = t_re.get(p) else { continue };
            let Some(tim) = t_im.get(p) else { continue };
            let Some(x0p) = x0_stress.get(p) else { continue };
            for (e, h) in hs.iter_mut().enumerate() {
                let b0 = x0p.get(e).copied().unwrap_or(0.0);
                let (Some(&re_e), Some(&im_e)) = (tre.get(e), tim.get(e)) else { continue };
                let a0 = crate::psd::von_mises_bilinear(re_e, re_e).max(0.0).sqrt();
                let a1 = crate::psd::von_mises_bilinear(im_e, im_e).max(0.0).sqrt();
                if b0 <= 1e-12 * a0.max(a1).max(1.0) {
                    let (vm_max, theta_star) = crate::psd::complex_von_mises_max_with_phase(re_e, im_e);
                    h[0] = (vm_max * inv_sc * theta_star.cos()) as f32;
                    h[1] = (-vm_max * inv_sc * theta_star.sin()) as f32;
                }
            }
        }
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CaseResult {
    pub case: usize,
    pub case_name: String,
    pub kind: StudyKind,
    pub channels: Vec<ChannelMeta>,
    pub time: Vec<f64>,
    /// data[channel][sample] (NaN samples are written as null by JSON and read back as NaN)
    #[serde(deserialize_with = "nan_vecs")]
    pub data: Vec<Vec<f64>>,
    pub frames: Vec<Snapshot>,
    pub modes: Vec<Mode>,
    pub spectra: Vec<Spectrum>,
    pub visuals: Vec<Visual>,
    /// force / moment arrows recorded in the frames
    #[serde(default)]
    pub arrows: Vec<assemble::ArrowMeta>,
    /// complex fields (acoustic pressure) for the 3D field viewer
    #[serde(default)]
    pub fields: Vec<crate::wbm_link::FieldResult>,
    /// scalar result metrics: (component, name, value, unit)
    #[serde(default)]
    pub metrics: Vec<(String, String, f64, String)>,
    pub size: f64,
    pub log: Vec<String>,
    pub error: Option<String>,
    pub wall_time: f64,
    /// Pure time-stepping / numerical solve wall-clock duration [s], excluding assembly/init.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver_wall_time: Option<f64>,
    /// Total simulated physical time span `t_end - t_start` [s] for transient studies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_time: Option<f64>,
    pub n_coords: (usize, usize, usize),
    /// name and unit of the scalar node field of `Snapshot::field` ("" if none)
    #[serde(default)]
    pub field_name: String,
    /// frequency-domain study: response amplitudes of the visual state at every frequency of
    /// the sweep (harmonic animation)
    #[serde(default)]
    pub harmonics: Vec<Harmonic>,
    /// gas network on the model map (Flow view)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow: Option<crate::gas::viz::FlowLayout>,
    /// gas network state at every frame (aligned with `time`)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flow_frames: Vec<crate::gas::viz::FlowFrame>,
    /// acoustic signals recorded at every study step (audio clips)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub audio: Vec<crate::audio::Track>,
    /// x–y curves over an arbitrary axis (chemistry, circuit DC sweep, refrigerant, nozzle, valvetrain)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub curves: Vec<Curve>,
    /// reaction-path graphs of a chemistry reactor (Pathways panel of the chemistry view)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pathways: Vec<crate::chem::PathGraph>,
    /// electrical circuit and electric machines on the model map (Circuit and Motor views)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circ: Option<crate::circuit::viz::CircuitViz>,
    /// mechanical system on the model map: power flow and energies (Mechanics view)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mech: Option<crate::mechviz::MechViz>,
    /// heat transfer network and coolant loops on the model map (Thermal view)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub therm: Option<crate::thermviz::ThermViz>,
    /// vehicles with their subsystems and wheels (Vehicle view)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vehicles: Vec<crate::vehicle::VehicleViz>,
    /// flow-field frames of the CFD domains (CFD view)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfd: Option<crate::cfd::viz::CfdViz>,
    /// cell fields of the 2D axisymmetric / 3D rocket nozzles at the result frames
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nozzle_fields: Vec<crate::gas::nozzle_fv::FieldViz>,
    /// node fields of the 2D finite-element PDE components (`pde_field_2d`) at the result frames
    /// (times, modes or frequencies)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pde_fields: Vec<crate::pde::field2d::PdeFieldViz>,
    /// 0D/2D/axisymmetric magnetic fields and hysteresis histories (Magnetics view)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mag: Option<crate::mag::viz::MagViz>,
    /// 3D magnetic fields (View3D)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mag_3d: Option<crate::mag::viz::Mag3dViz>,
    /// Captured raw camera RGBA/depth frames and LiDAR point clouds for sensors with `store_raw = true`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sensor_raw: Vec<crate::sensors::SensorRawCapture>,
    /// Post-run physics conservation and numerical integrity audit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit: Option<crate::audit::PhysicsAudit>,
    /// Topology optimization study archive, Pareto front, and morphing snapshots (`omp::topopt`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topopt: Option<crate::topopt::TopOptStudyResult>,
    /// Full 6-component elemental Cauchy stress tensors (and optional shell section resultants) per FE part and frame.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stress_tensors: Vec<StressTensorFrame>,
    /// 3D solid FE volume-cell connectivity for unstructured VTU / VTKHDF export and volumetric post-processing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fe_volumes: Vec<FeVolumeCells>,
    /// Per-element high-cycle fatigue life and Palmgren–Miner damage maps across FE parts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fatigue_maps: Vec<FatigueMapResult>,
    /// Optional out-of-core / paged result store (`InMemoryStore` or chunked HDF5 `FileBackedStore`).
    #[serde(skip)]
    pub store: Option<Arc<dyn crate::result_store::ResultStore>>,
    /// Stable monotonic `(store_id, generation)` handle replacing raw `.as_ptr()` cache keys.
    #[serde(skip, default = "crate::result_store::StoreKey::fresh")]
    pub store_key: crate::result_store::StoreKey,
    /// Extensible typed per-domain result sections (lazy JSON / HDF5 deserialization).
    #[serde(default, skip_serializing_if = "crate::result_store::DomainSections::is_empty")]
    pub sections: crate::result_store::DomainSections,
}

/// Marks a result that was written while its run was still going (a periodic checkpoint) or that holds only what a
/// stopped run had computed. Stored as the result section `partial`, so a finished result carries nothing of it
/// and files of finished runs are unchanged.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PartialInfo {
    /// time of the last sample [s] (transient) or the number of finished evaluations (studies of candidates)
    pub t_done: f64,
    /// where the run would have ended [s] (transient) or its planned number of evaluations
    pub t_end: f64,
    /// why the file was written: "timer", "cancelled", "time limit"
    pub reason: String,
    /// wall-clock time of the write (UTC, `YYYY-MM-DD HH:MM:SS`)
    pub written_at: String,
}

impl crate::result_store::DomainResult for PartialInfo {
    const SECTION_KEY: &'static str = "partial";
}

impl CaseResult {
    /// The partial-run marker of this result, `None` for a finished run.
    pub fn partial_info(&self) -> Option<PartialInfo> {
        self.sections.get::<PartialInfo>().ok().flatten().map(|p| (*p).clone())
    }

    /// Marks this result as written part-way (see [`PartialInfo`]).
    pub fn set_partial(&mut self, info: PartialInfo) {
        self.sections.insert(info);
    }

    /// Removes the partial-run marker.
    pub fn clear_partial(&mut self) {
        self.sections.remove_key(<PartialInfo as crate::result_store::DomainResult>::SECTION_KEY);
    }
}

thread_local! {
    /// Start time of the clock of the case that runs on this thread (resume of a transient run); 0 otherwise.
    static RESUME_CLOCK: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
}

struct ResumeClockGuard;

impl Drop for ResumeClockGuard {
    fn drop(&mut self) {
        RESUME_CLOCK.with(|c| c.set(0.0));
    }
}

/// Runs one case like [`run_case_live`] with the clock of the model starting at `t_start` [s] instead of 0: time-dependent
/// inputs, controllers and sampling see the true time, and the samples carry it. For a transient whose state was restored
/// from a checkpoint taken at `t_start` (the study then runs for `t_end - t_start`, and the first sample, at the restored
/// state, repeats the checkpoint's last sample). Only models that advance on the pure-Rust clock (circuits, thermal
/// networks, gas volumes, signals) can start late; others stop with an error that says so.
pub fn run_case_from(
    project: &Project,
    case: usize,
    t_start: f64,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    live: &mut dyn FnMut(&str),
    sink: Option<&mut dyn FnMut(LiveMsg)>,
) -> CaseResult {
    RESUME_CLOCK.with(|c| c.set(t_start.max(0.0)));
    let _guard = ResumeClockGuard;
    run_case_live(project, case, cancel, progress, live, sink)
}

/// What a running case has computed since the last live message (appended to its partial result by
/// [`CaseResult::apply`]): new time samples with their frames, new frequencies of a frequency
/// response, and the spectra built from them so far.
#[derive(Default)]
pub struct LiveUpdate {
    pub time: Vec<f64>,
    /// new samples per channel
    pub data: Vec<Vec<f64>>,
    pub frames: Vec<Snapshot>,
    /// reference-counted snapshots shared with the recording sink to avoid duplicate cloning
    pub shared_frames: Vec<Arc<Snapshot>>,
    pub flow_frames: Vec<crate::gas::viz::FlowFrame>,
    pub harmonics: Vec<Harmonic>,
    /// replaces `spectra[keep..]`: (keep, new tail)
    pub spectra: Option<(usize, Vec<Spectrum>)>,
    /// latest magnetics visualization snapshot or incremental frame delta (when present)
    pub mag: Option<crate::mag::viz::MagViz>,
    /// latest 3D magnetics visualization snapshot or incremental frame delta (when present)
    pub mag_3d: Option<crate::mag::viz::Mag3dViz>,
    /// when `true`, `mag` and `mag_3d` carry only newly emitted frames to append incrementally
    pub mag_incremental: bool,
}

/// Live output of a running case: the start (a result without the samples to come) and the updates.
pub enum LiveMsg {
    Begin(Box<CaseResult>),
    Update(LiveUpdate),
}

fn merge_mag_viz_incremental(dst: &mut crate::mag::viz::MagViz, delta: crate::mag::viz::MagViz) {
    for d_src in delta.domains {
        if let Some(d_dst) = dst.domains.iter_mut().find(|d| d.comp == d_src.comp) {
            d_dst.frames.extend(d_src.frames);
        } else {
            dst.domains.push(d_src);
        }
    }
    for c_src in delta.cores {
        if let Some(c_dst) = dst.cores.iter_mut().find(|c| c.comp == c_src.comp) {
            c_dst.history.extend(c_src.history);
        } else {
            dst.cores.push(c_src);
        }
    }
    for i_src in delta.islands {
        if let Some(i_dst) = dst.islands.iter_mut().find(|i| i.name == i_src.name) {
            i_dst.frames.extend(i_src.frames);
        } else {
            dst.islands.push(i_src);
        }
    }
    for dev_src in delta.devices {
        if let Some(dev_dst) = dst.devices.iter_mut().find(|d| d.comp == dev_src.comp) {
            dev_dst.frames.extend(dev_src.frames);
        } else {
            dst.devices.push(dev_src);
        }
    }
    if dst.layout.is_none() {
        dst.layout = delta.layout;
    }
}

fn merge_mag3d_viz_incremental(dst: &mut crate::mag::viz::Mag3dViz, delta: crate::mag::viz::Mag3dViz) {
    for d_src in delta.domains {
        if let Some(d_dst) = dst.domains.iter_mut().find(|d| d.comp == d_src.comp) {
            d_dst.frames.extend(d_src.frames);
        } else {
            dst.domains.push(d_src);
        }
    }
}

/// Formats a real-time speedup ratio (`simulated_time / wall_time`) consistently across CLI, MCP, and GUI.
pub fn format_realtime_speed(speed: f64) -> String {
    if !speed.is_finite() || speed < 0.0 {
        return "n/a".into();
    }
    if speed >= 100.0 {
        format!("{speed:.0}×")
    } else if speed >= 10.0 {
        format!("{speed:.1}×")
    } else if speed >= 0.01 {
        format!("{speed:.2}×")
    } else if speed >= 0.001 {
        format!("{speed:.4}×")
    } else {
        format!("{speed:.2e}×")
    }
}

/// Exact `(min_eigenvalue, max_eigenvalue)` of a real symmetric 3×3 Cauchy stress tensor in Voigt
/// order `[sxx, syy, szz, txy, tyz, txz]` using the closed-form trigonometric cubic formula.
fn sym3_eigen_minmax(t: [f64; 6]) -> (f64, f64) {
    let [sxx, syy, szz, txy, tyz, txz] = t;
    let p1 = txy * txy + tyz * tyz + txz * txz;
    if p1 <= 1e-30 * (sxx * sxx + syy * syy + szz * szz + 1.0) {
        let lo = sxx.min(syy).min(szz);
        let hi = sxx.max(syy).max(szz);
        return (lo, hi);
    }
    let q = (sxx + syy + szz) / 3.0;
    let d0 = sxx - q;
    let d1 = syy - q;
    let d2 = szz - q;
    let p2 = d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();
    let inv_p = 1.0 / p;
    let b00 = d0 * inv_p;
    let b11 = d1 * inv_p;
    let b22 = d2 * inv_p;
    let b01 = txy * inv_p;
    let b12 = tyz * inv_p;
    let b02 = txz * inv_p;
    let det_b = b00 * (b11 * b22 - b12 * b12)
        - b01 * (b01 * b22 - b12 * b02)
        + b02 * (b01 * b12 - b11 * b02);
    let r = (0.5 * det_b).clamp(-1.0, 1.0);
    let phi = r.acos() / 3.0;
    let eig1 = q + 2.0 * p * phi.cos();
    let eig3 = q + 2.0 * p * (phi + 2.0 * std::f64::consts::FRAC_PI_3).cos();
    let eig2 = 3.0 * q - eig1 - eig3;
    (eig1.min(eig2).min(eig3), eig1.max(eig2).max(eig3))
}

impl CaseResult {
    /// Real-time speedup factor `simulated_time / solver_wall_time` (`> 1` means faster than real time).
    pub fn realtime_speedup(&self) -> Option<f64> {
        let sim = self.simulated_time.or_else(|| {
            (self.time.len() >= 2).then(|| self.time.last().unwrap() - self.time[0])
        })?;
        let wall = self.solver_wall_time.unwrap_or(self.wall_time);
        (sim > 0.0 && wall > 1e-12).then_some(sim / wall)
    }

    /// Appends a live update to this partial result.
    pub fn apply(&mut self, u: LiveUpdate) {
        self.time.extend(u.time);
        for (d, n) in self.data.iter_mut().zip(u.data) {
            d.extend(n);
        }
        self.frames.extend(u.frames);
        if !u.shared_frames.is_empty() {
            self.frames.reserve(u.shared_frames.len());
            for arc in u.shared_frames {
                self.frames.push(Arc::try_unwrap(arc).unwrap_or_else(|shared| (*shared).clone()));
            }
        }
        self.flow_frames.extend(u.flow_frames);
        self.harmonics.extend(u.harmonics);
        if let Some((keep, tail)) = u.spectra {
            self.spectra.truncate(keep);
            self.spectra.extend(tail);
        }
        if u.mag_incremental {
            if let Some(delta) = u.mag {
                match &mut self.mag {
                    Some(dst) => merge_mag_viz_incremental(dst, delta),
                    None => self.mag = Some(delta),
                }
            }
            if let Some(delta3) = u.mag_3d {
                match &mut self.mag_3d {
                    Some(dst) => merge_mag3d_viz_incremental(dst, delta3),
                    None => self.mag_3d = Some(delta3),
                }
            }
        } else {
            if u.mag.is_some() {
                self.mag = u.mag;
            }
            if u.mag_3d.is_some() {
                self.mag_3d = u.mag_3d;
            }
        }
        self.bump_store_generation();
    }
}

/// Minimum wall time between two live updates of a case.
const LIVE_EVERY: f64 = 0.4;

/// Incremental staging buffer for transient live updates so only frames/samples recorded since
/// the previous emission are moved into [`LiveUpdate`] (zero re-slicing of previously sent frames).
struct LiveBuffer {
    time: Vec<f64>,
    data: Vec<Vec<f64>>,
    frames: Vec<Arc<Snapshot>>,
    flow_frames: Vec<crate::gas::viz::FlowFrame>,
}

impl LiveBuffer {
    fn new(n_channels: usize) -> Self {
        Self { time: Vec::new(), data: vec![Vec::new(); n_channels], frames: Vec::new(), flow_frames: Vec::new() }
    }

    fn is_empty(&self) -> bool {
        self.time.is_empty()
    }

    fn push_sample(&mut self, t: f64, vals: &[f64]) {
        self.time.push(t);
        if vals.len() > self.data.len() {
            self.data.resize_with(vals.len(), Vec::new);
        }
        for (col, &v) in self.data.iter_mut().zip(vals.iter()) {
            col.push(v);
        }
    }

    fn push_frame(&mut self, snap: Arc<Snapshot>) {
        self.frames.push(snap);
    }

    fn push_flow_frame(&mut self, ff: crate::gas::viz::FlowFrame) {
        self.flow_frames.push(ff);
    }

    fn take_update(&mut self) -> LiveUpdate {
        let data = self.data.iter_mut().map(std::mem::take).collect();
        LiveUpdate {
            time: std::mem::take(&mut self.time),
            data,
            shared_frames: std::mem::take(&mut self.frames),
            flow_frames: std::mem::take(&mut self.flow_frames),
            ..Default::default()
        }
    }
}

/// Amplitude and phase spectra of the linear output channels of a frequency response, from its first
/// `freqs.len()` frequencies (`re` / `im`: real and imaginary parts per channel and frequency).
fn response_spectra(channels: &[ChannelMeta], freqs: &[f64], re: &[Vec<f64>], im: &[Vec<f64>]) -> Vec<Spectrum> {
    let nf = freqs.len();
    let mut out = vec![];
    for (i, c) in channels.iter().enumerate() {
        if !harmonic_channel(c) {
            continue;
        }
        let amp: Vec<f64> = (0..nf).map(|k| re[i][k].hypot(im[i][k])).collect();
        if amp.iter().all(|a| *a < 1e-300) {
            continue;
        }
        let phase: Vec<f64> = (0..nf).map(|k| im[i][k].atan2(re[i][k]).to_degrees()).collect();
        let spec = |name: String, unit: &str, data: Vec<f64>| Spectrum {
            comp: c.comp.clone(),
            name,
            unit: unit.into(),
            freq: freqs.to_vec(),
            data,
        };
        if c.unit == "m" && (c.name.starts_with("position") || c.name.contains("displacement")) {
            let an = if c.name.starts_with("position") {
                c.name.replacen("position", "acceleration", 1)
            } else {
                c.name.replacen("displacement", "acceleration", 1)
            };
            let has_explicit_acc =
                channels.iter().any(|o| o.comp == c.comp && o.name == an && harmonic_channel(o));
            if !has_explicit_acc {
                let acc: Vec<f64> =
                    amp.iter().zip(freqs).map(|(a, f)| a * (2.0 * std::f64::consts::PI * f).powi(2)).collect();
                out.push(spec(format!("{an} amplitude"), "m/s²", acc));
            }
        }
        out.push(spec(format!("{} amplitude", c.name), &c.unit, amp));
        out.push(spec(format!("{} phase", c.name), "deg", phase));
    }
    out
}

/// Channel samples where JSON `null` (a NaN when saved) reads back as NaN.
fn nan_vecs<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<Vec<f64>>, D::Error> {
    let v: Vec<Vec<Option<f64>>> = serde::Deserialize::deserialize(d)?;
    Ok(v.into_iter().map(|c| c.into_iter().map(|x| x.unwrap_or(f64::NAN)).collect()).collect())
}

pub enum RunMsg {
    Progress {
        case: usize,
        frac: f32,
    },
    /// a running case has its first results (channels, geometry, frame 0): the start of its live preview
    Begin(Box<CaseResult>),
    /// samples / frequencies computed since the previous message of the case
    Update {
        case: usize,
        upd: Box<LiveUpdate>,
    },
    /// a log line produced while the case is running (already time-stamped)
    Log {
        case: usize,
        line: String,
    },
    Done(Box<CaseResult>),
    Finished,
}

/// Controls which optional heavyweight fields [`snapshot_masked`] reads from Chrono and coupled solvers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotMask {
    pub fe_stress: bool,
    pub plastic: bool,
    pub contacts: bool,
    pub energy: bool,
    pub flow: bool,
    pub mag: bool,
}

impl SnapshotMask {
    /// Captures all visualization fields (default for offline runs and recorded animations).
    pub const ALL: Self = Self { fe_stress: true, plastic: true, contacts: true, energy: true, flow: true, mag: true };

    /// Minimal pose/geometry snapshot for 60 Hz real-time display with optional overlays disabled.
    pub const MINIMAL_RT: Self =
        Self { fe_stress: false, plastic: false, contacts: false, energy: false, flow: false, mag: false };
}

impl Default for SnapshotMask {
    fn default() -> Self {
        Self::ALL
    }
}

/// Contact vectors kept per frame (the strongest ones).
pub const MAX_CONTACT_VECTORS: usize = 150;

pub fn snapshot(b: &mut Built, t: f64) -> Snapshot {
    snapshot_masked(b, t, SnapshotMask::ALL)
}

/// Captures a visual [`Snapshot`] at time `t` together with full 6-component elemental stress
/// tensor frames in a single FE stress pass per part.
fn snapshot_with_stress_tensors(
    b: &mut Built,
    t: f64,
    store_override: Option<bool>,
) -> (Snapshot, Vec<StressTensorFrame>) {
    if b.stress_parts.is_empty() {
        return (snapshot(b, t), Vec::new());
    }
    let mut snap = snapshot_masked(b, t, SnapshotMask { fe_stress: false, ..SnapshotMask::ALL });
    let (vm, tensors) = b.capture_stress_frame(t, store_override);
    snap.stress = vm;
    (snap, tensors)
}

/// Captures a visual [`Snapshot`] at time `t`, skipping optional expensive fields (`stress`, `plastic`,
/// `contacts`) when their corresponding bit in `mask` is `false`.
pub fn snapshot_masked(b: &mut Built, t: f64, mask: SnapshotMask) -> Snapshot {
    let Built {
        sim,
        n_bodies,
        mp_solids,
        stress_parts,
        plastic_parts,
        has_field,
        electro,
        arrows,
        clouds,
        terrains,
        soil,
        domains,
        gear_preview_drives,
        ..
    } = b;
    let nb = *n_bodies;
    let mut bodies: Vec<[f64; 7]> = if nb > 0 {
        let ids: Vec<i32> = (0..nb as i32).collect();
        let mut raw = vec![[0.0f64; 16]; nb];
        if sim.bodies_get_batch(&ids, &mut raw).is_ok() {
            raw.iter().map(|s| [s[0], s[1], s[2], s[3], s[4], s[5], s[6]]).collect()
        } else {
            (0..nb as i32)
                .map(|i| {
                    let s = sim.body_get(i);
                    [s[0], s[1], s[2], s[3], s[4], s[5], s[6]]
                })
                .collect()
        }
    } else {
        Vec::new()
    };
    if !gear_preview_drives.is_empty() {
        bodies.reserve(gear_preview_drives.len());
        for drive in gear_preview_drives.iter() {
            let p = drive.pose(&bodies, sim);
            bodies.push(p);
        }
    }
    let nn = sim.node_count();
    let pos = sim.nodes_pos(0, nn);
    let nodes = pos.chunks(3).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect();
    let mp: Vec<Vec<[f32; 4]>> = mp_solids
        .iter()
        .map(|s| sim.mp_nodes(*s).chunks(4).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32]).collect())
        .collect();
    let field = if *has_field { sim.nodes_field(0, nn).into_iter().map(|v| v as f32).collect() } else { vec![] };
    let stress = if mask.fe_stress {
        stress_parts.iter().map(|(p, n)| sim.fe_part_stress(*p, *n).into_iter().map(|v| v as f32).collect()).collect()
    } else {
        Vec::new()
    };
    let arrows = arrows
        .iter()
        .map(|a| match a.src {
            assemble::ArrowSrc::Item(i) => {
                let v = sim.item_get(i);
                let g = |k: usize| v.get(k).copied().unwrap_or(0.0) as f32;
                [g(0), g(1), g(2), g(3), g(4), g(5)]
            }
            assemble::ArrowSrc::Contact(body) => {
                let e = sim.body_get_ext(body);
                [e[3] as f32, e[4] as f32, e[5] as f32, e[6] as f32, e[7] as f32, e[8] as f32]
            }
        })
        .collect();
    // particle clouds (id >= 0), peridynamic matter (id = -(peri + 1)), and MPM continuum domains
    let particles: Vec<Vec<[f32; 3]>> =
        clouds.iter().map(|(c, n)| if *c >= 0 { sim.particles_get(*c, *n) } else { sim.peri_nodes(-c - 1) }).collect();
    // deformable terrain: pre-populate the entire patch in memory on frame 0 when the tile count
    // is within `MAX_FULL_TERRAIN_TILES` (sharing one flat `Arc` across undisturbed tiles), then
    // sample only tiles within reach of the vehicle each frame and emit changed tiles as deltas.
    if soil.len() < terrains.len() {
        soil.resize_with(terrains.len(), HashMap::new);
    }
    let mut soil_out = vec![];
    for (k, d) in terrains.iter().enumerate() {
        let c = sim.body_get(d.body);
        let ts = d.dx * TERRAIN_TILE as f64;
        let span = |c: f64, lo: f64, hi: f64| {
            ((c - d.reach).max(lo) / ts).floor() as i32..=((c + d.reach).min(hi) / ts).ceil() as i32 - 1
        };
        let n = TERRAIN_TILE + 1;
        let mut changed = vec![];
        if soil[k].is_empty() {
            let i0 = (d.lo[0] / ts).floor() as i32;
            let i1 = (d.hi[0] / ts).ceil() as i32 - 1;
            let j0 = (d.lo[1] / ts).floor() as i32;
            let j1 = (d.hi[1] / ts).ceil() as i32 - 1;
            let full_tiles = ((i1 - i0 + 1).max(0) as usize).saturating_mul((j1 - j0 + 1).max(0) as usize);
            if full_tiles > 0 && full_tiles <= MAX_FULL_TERRAIN_TILES {
                let base = d.base as f32;
                let flat = Arc::new(vec![base; n * n]);
                let ri = span(c[0], d.lo[0], d.hi[0]);
                let rj = span(c[1], d.lo[1], d.hi[1]);
                for j in j0..=j1 {
                    for i in i0..=i1 {
                        let h = if ri.contains(&i) && rj.contains(&j) {
                            let sampled =
                                sim.terrain_heights(d.vehicle, i as f64 * ts, j as f64 * ts, d.dx, d.dx, n, n);
                            if sampled.len() == n * n && sampled.iter().any(|&z| (z - base).abs() >= 1e-4) {
                                Arc::new(sampled)
                            } else {
                                flat.clone()
                            }
                        } else {
                            flat.clone()
                        };
                        soil[k].insert((i, j), h.clone());
                        changed.push(TerrainTile { i, j, h });
                    }
                }
                soil_out.push(changed);
                continue;
            }
        }
        for j in span(c[1], d.lo[1], d.hi[1]) {
            for i in span(c[0], d.lo[0], d.hi[0]) {
                let h = sim.terrain_heights(d.vehicle, i as f64 * ts, j as f64 * ts, d.dx, d.dx, n, n);
                if h.len() < n * n {
                    continue;
                }
                let same =
                    soil[k].get(&(i, j)).is_some_and(|old| old.iter().zip(&h).all(|(a, b)| (a - b).abs() < 1e-4));
                if same {
                    continue;
                }
                let h = Arc::new(h);
                soil[k].insert((i, j), h.clone());
                changed.push(TerrainTile { i, j, h });
            }
        }
        soil_out.push(changed);
    }
    let contacts = if mask.contacts { sim.contacts(MAX_CONTACT_VECTORS) } else { Vec::new() };
    let efield = electro.iter().map(|p| p.elem_field(sim)).collect();
    let mut plastic: Vec<Vec<f32>> = vec![];
    if mask.plastic && !plastic_parts.is_empty() {
        plastic = vec![vec![]; stress_parts.len()];
        for &(si, solid, ne) in plastic_parts.iter() {
            plastic[si] = sim.mp_plastic_strain(solid, ne).into_iter().map(|v| v as f32).collect();
        }
    }
    let mut snap = Snapshot {
        t,
        bodies,
        nodes,
        mp,
        field,
        stress,
        arrows,
        contacts,
        particles,
        soil: soil_out,
        efield,
        plastic,
        scalars: Vec::new(),
    };
    let sched = &crate::domain_runtime::DEFAULT_COSIM_SCHEDULE;
    domains.append_snapshot_ordered(sched.snapshot_mp_order, sim, &mask, &mut snap);
    domains.append_snapshot_ordered(sched.snapshot_particle_order, sim, &mask, &mut snap);
    domains.append_snapshot_ordered(sched.snapshot_contacts_order, sim, &mask, &mut snap);
    domains.append_snapshot_ordered(sched.snapshot_scalars_order, sim, &mask, &mut snap);
    snap
}

fn solver_conv_snap(b: &mut Built) -> assemble::SolverConvSnap {
    let (circ_ips, circ_rej, circ_unconv) = if let Some(c) = b.domains.get_typed::<crate::circuit::link::Runtime>() {
        let st = c.circuit.stats;
        let d_steps = st.steps.saturating_sub(b.mr.circ_prev_steps);
        let d_iters = st.iterations.saturating_sub(b.mr.circ_prev_iters);
        b.mr.circ_prev_steps = st.steps;
        b.mr.circ_prev_iters = st.iterations;
        let ips = if d_steps > 0 { d_iters as f64 / d_steps as f64 } else { 0.0 };
        (ips, st.rejected as f64, st.unconverged as f64)
    } else {
        (0.0, 0.0, 0.0)
    };
    let (cfd_ulat, cfd_iters, cfd_res) = b.cfd().map_or((0.0, 0.0, 0.0), |c| c.convergence_stats());
    assemble::SolverConvSnap {
        newton_terminated: b.sim.newton_terminated() as f64,
        step_size: if b.mr.mech_dt_cur > 0.0 { b.mr.mech_dt_cur } else { b.mr.last_dt },
        power_bond_eps: b.mr.power_bond_last_eps,
        thermal_step_size: if b.mr.thermal_dt_cur > 0.0 { b.mr.thermal_dt_cur } else { b.mr.last_dt },
        circuit_iters_per_step: circ_ips,
        circuit_rejected_steps: circ_rej,
        circuit_unconverged_steps: circ_unconv,
        cfd_max_lattice_vel: cfd_ulat,
        cfd_coupling_iters: cfd_iters,
        cfd_coupling_residual: cfd_res,
    }
}

/// Evaluates result channels into a vector of length `b.channels.len()`.
///
/// When `selected` is `Some(indices)`, only the listed channel indices are evaluated (leaving
/// unselected entries at `0.0`), avoiding FFI and solver probe reads for unused channels.
/// When `selected` is `None`, every channel is evaluated.
pub fn record_sample_selected(b: &mut Built, selected: Option<&[usize]>) -> Vec<f64> {
    let n_ch = b.channels.len();
    if let Some(indices) = selected
        && indices.is_empty()
    {
        if let Some(c) = b.circuit_mut() {
            c.circuit.reset_holds();
        }
        return vec![0.0; n_ch];
    }
    let conv = solver_conv_snap(b);
    let sample = {
        let Built { sim, channels, domains, .. } = b;
        let mut cache = domains.eval_cache(conv);
        cache.prefetch_channels(sim, channels, selected);
        match selected {
            None => channels.iter().map(|ch| assemble::eval_probe(sim, &mut cache, &ch.probe)).collect(),
            Some(indices) => {
                let mut out = vec![0.0; channels.len()];
                for &idx in indices {
                    if let Some(ch) = channels.get(idx) {
                        out[idx] = assemble::eval_probe(sim, &mut cache, &ch.probe);
                    }
                }
                out
            }
        }
    };
    if let Some(c) = b.circuit_mut() {
        // max-hold channels of the drive controllers ('voltage limited', 'current limited') cover the output interval
        c.circuit.reset_holds();
    }
    sample
}

pub fn record_sample(b: &mut Built) -> Vec<f64> {
    record_sample_selected(b, None)
}

pub(crate) fn record_selected(b: &mut Built, data: &mut [Vec<f64>], selected: Option<&[usize]>) {
    match selected {
        None => {
            let conv = solver_conv_snap(b);
            {
                let Built { sim, channels, domains, .. } = b;
                let mut cache = domains.eval_cache(conv);
                cache.prefetch_channels(sim, channels, None);
                for (ch, col) in channels.iter().zip(data.iter_mut()) {
                    col.push(assemble::eval_probe(sim, &mut cache, &ch.probe));
                }
            }
            if let Some(c) = b.circuit_mut() {
                c.circuit.reset_holds();
            }
        }
        Some(indices) => {
            if indices.is_empty() {
                if let Some(c) = b.circuit_mut() {
                    c.circuit.reset_holds();
                }
                return;
            }
            let conv = solver_conv_snap(b);
            {
                let Built { sim, channels, domains, .. } = b;
                let mut cache = domains.eval_cache(conv);
                cache.prefetch_channels(sim, channels, Some(indices));
                for &idx in indices {
                    if let (Some(ch), Some(col)) = (channels.get(idx), data.get_mut(idx)) {
                        col.push(assemble::eval_probe(sim, &mut cache, &ch.probe));
                    }
                }
            }
            if let Some(c) = b.circuit_mut() {
                c.circuit.reset_holds();
            }
        }
    }
}

pub(crate) fn record_sample_into(b: &mut Built, out: &mut Vec<f64>, selected: Option<&[usize]>) {
    let n_ch = b.channels.len();
    out.resize(n_ch, 0.0);
    if let Some(indices) = selected {
        out.fill(0.0);
        if indices.is_empty() {
            if let Some(c) = b.circuit_mut() {
                c.circuit.reset_holds();
            }
            return;
        }
        let conv = solver_conv_snap(b);
        {
            let Built { sim, channels, domains, .. } = b;
            let mut cache = domains.eval_cache(conv);
            cache.prefetch_channels(sim, channels, Some(indices));
            for &idx in indices {
                if let Some(ch) = channels.get(idx) {
                    out[idx] = assemble::eval_probe(sim, &mut cache, &ch.probe);
                }
            }
        }
        if let Some(c) = b.circuit_mut() {
            c.circuit.reset_holds();
        }
    } else {
        let conv = solver_conv_snap(b);
        {
            let Built { sim, channels, domains, .. } = b;
            let mut cache = domains.eval_cache(conv);
            cache.prefetch_channels(sim, channels, None);
            for (ch, slot) in channels.iter().zip(out.iter_mut()) {
                *slot = assemble::eval_probe(sim, &mut cache, &ch.probe);
            }
        }
        if let Some(c) = b.circuit_mut() {
            c.circuit.reset_holds();
        }
    }
}

pub(crate) fn record(b: &mut Built, data: &mut [Vec<f64>]) {
    record_selected(b, data, None);
}

/// Resolves a list of KPI/tracked channel queries into sorted, deduplicated indices into
/// `b.channels` for selective recording in `EvalMode::KpiOnly`.
///
/// Returns `None` (falling back safely to full channel recording) whenever a post-processor,
/// vehicle derived metrics, life monitor, periodic steady-state detector, WBM transient signal
/// coupling, checkpoint export, or unresolved channel query requires all channels.
fn resolve_selected_channel_indices(project: &Project, b: &Built, queries: &[String]) -> Option<Vec<usize>> {
    if project.study.kind != StudyKind::Transient
        || !b.analyses.is_empty()
        || project.study.auto_stop_periodic
        || !project.study.save_checkpoint_file.trim().is_empty()
    {
        return None;
    }
    if project.components.iter().any(|c| {
        c.kind.starts_with("ctl_life_")
            || crate::vehicle::is_vehicle(&c.kind)
            || c.kind == crate::robotics::localize::CTL_LIDAR_LOCALIZE
    }) {
        return None;
    }
    fn split_q(q: &str) -> Option<(&str, &str)> {
        if let Some((a, b)) = q.split_once(" | ") {
            return Some((a.trim(), b.trim()));
        }
        if let Some((a, b)) = q.split_once(" / ") {
            return Some((a.trim(), b.trim()));
        }
        if let Some((a, b)) = q.split_once('.') {
            return Some((a.trim(), b.trim()));
        }
        if let Some((a, b)) = q.split_once('/') {
            return Some((a.trim(), b.trim()));
        }
        if let Some((a, b)) = q.split_once('|') {
            return Some((a.trim(), b.trim()));
        }
        None
    }

    let mut out = Vec::with_capacity(queries.len());
    for raw_q in queries {
        let q = raw_q.trim();
        if q.is_empty() {
            return None;
        }
        let mut matched = false;
        let parts = split_q(q);
        for (idx, ch) in b.channels.iter().enumerate() {
            let hit = format!("{}.{}", ch.comp, ch.name).eq_ignore_ascii_case(q)
                || format!("{} / {}", ch.comp, ch.name).eq_ignore_ascii_case(q)
                || format!("{}/{}", ch.comp, ch.name).eq_ignore_ascii_case(q)
                || format!("{} | {}", ch.comp, ch.name).eq_ignore_ascii_case(q)
                || ch.name.eq_ignore_ascii_case(q)
                || parts.is_some_and(|(qc, qn)| {
                    ch.comp.trim().eq_ignore_ascii_case(qc) && ch.name.trim().eq_ignore_ascii_case(qn)
                });
            if hit {
                out.push(idx);
                matched = true;
            }
        }
        if !matched {
            // Query may refer to a post-run derived channel or spectrum; fall back safely to all channels.
            return None;
        }
    }
    out.sort_unstable();
    out.dedup();
    Some(out)
}

/// A flexible FE part whose surface vibration feeds an additional analysis.
struct FlexTrack {
    name: String,
    /// global node ids of the surface nodes
    ids: Vec<i32>,
    /// surface triangles (indices into `ids`), outward
    tris: Vec<[u32; 3]>,
    /// initial node positions
    x0: Vec<[f64; 3]>,
    /// transient: output times and node positions
    time: Vec<f64>,
    pos: Vec<Vec<[f64; 3]>>,
    /// frequency-domain: complex node velocity amplitudes per frequency
    harmonic: Option<Vec<Vec<[num_complex::Complex64; 3]>>>,
}

/// Channels eligible for harmonic frequency-response and random-vibration spectra:
/// displacements, velocities, accelerations, angles/rates, forces, torques, pressures, section
/// resultants, stresses, and electromagnetic circuit/field quantities (excluding vector norms `|·|`,
/// quaternions, contact forces, and solver diagnostics).
fn harmonic_channel(c: &ChannelMeta) -> bool {
    matches!(
        c.unit.as_str(),
        "m" | "m/s"
            | "m/s²"
            | "rad"
            | "rad/s"
            | "rad/s²"
            | "deg"
            | "N"
            | "N·m"
            | "Pa"
            | "MPa"
            | "N/m"
            | "N·m/m"
            | "A"
            | "V"
            | "T"
            | "Wb"
    ) && !c.name.contains('|')
        && !c.name.contains("quaternion")
        && !c.name.contains("violation")
        && !c.name.contains("penetration")
        && !c.name.contains("wall time")
        && !c.name.contains("contact force")
        && !c.name.contains("contact torque")
}

/// Classification of an output channel's [`assemble::Probe`] for frequency-response / modal PSD readout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HarmonicProbe {
    /// Linearly updated by `omp_freq_show` (`IntStateScatter` + `Assembly::Update`, `Monitor` internal
    /// forces, `Section` resultants, `Tsda`/`Rsda`/`Bushing`/`BodyLaw`/`TorsionSpring`/`ElasticGear`).
    DirectLinear,
    /// Acceleration probe not written by `omp_freq_show`: derived analytically as $i\omega \tilde{V}$
    /// (frequency response) or $r_{\text{proj}} - \omega^2 \tilde{U}$ (base-excited PSD).
    AccelFromVel,
    /// Nonlinear von Mises invariant (`Probe::Stress` or `Probe::BeamStress`): evaluated via exact
    /// 4-phase quadratic maximum in frequency response or modal-energy PSD in random vibration.
    VonMisesStress,
    /// Nonlinear principal stress (`Probe::StressKind(_, _, 1 | 2)`).
    PrincipalStress,
    /// Un-updated Lagrange constraint multiplier reaction (`ChLink*::GetReaction*`, `ChShaftsCouple::GetReaction*`,
    /// constrained motors, `ItemSum` partial supports) or non-harmonic channel: omitted rather than emitting zeros.
    Omit,
}

fn classify_harmonic_probe(probe: &assemble::Probe, comp_kind: Option<&str>, comp_name: &str) -> HarmonicProbe {
    use assemble::Probe;
    match probe {
        Probe::Body(_, k) => match *k {
            0..=2 | 7..=12 | 101..=103 => HarmonicProbe::DirectLinear,
            13..=15 => HarmonicProbe::AccelFromVel,
            _ => HarmonicProbe::Omit,
        },
        Probe::BodyExt(_, k) => match *k {
            0..=2 => HarmonicProbe::AccelFromVel,
            _ => HarmonicProbe::Omit,
        },
        Probe::Point(_, _, k, _) => match *k {
            0..=5 | 10..=12 => HarmonicProbe::DirectLinear,
            6..=8 => HarmonicProbe::AccelFromVel,
            _ => HarmonicProbe::Omit,
        },
        Probe::Relative(_, _, _, _, k) => {
            if *k >= 2 {
                HarmonicProbe::DirectLinear
            } else {
                HarmonicProbe::Omit
            }
        }
        Probe::Shaft(_, k) => match *k {
            0 | 1 => HarmonicProbe::DirectLinear,
            2 => HarmonicProbe::AccelFromVel,
            _ => HarmonicProbe::Omit,
        },
        Probe::NodeDisp(_, k, _) | Probe::SetDisp(_, k) => {
            if *k < 3 {
                HarmonicProbe::DirectLinear
            } else {
                HarmonicProbe::Omit
            }
        }
        Probe::NodeKin(_, k) => match *k {
            0..=2 => HarmonicProbe::DirectLinear,
            4..=6 => HarmonicProbe::AccelFromVel,
            _ => HarmonicProbe::Omit,
        },
        Probe::Field(_, _) | Probe::Section(_, _) => HarmonicProbe::DirectLinear,
        Probe::Stress(_, _, _) | Probe::BeamStress(_, _) => HarmonicProbe::VonMisesStress,
        Probe::StressKind(_, _, k) => match *k {
            3 => HarmonicProbe::DirectLinear,
            1 | 2 => HarmonicProbe::PrincipalStress,
            _ => HarmonicProbe::Omit,
        },
        Probe::StressAll(_, _, _, field) => match *field {
            0 | 1 | 4 => HarmonicProbe::VonMisesStress,
            2 | 3 => HarmonicProbe::PrincipalStress,
            5 | 10..=17 => HarmonicProbe::DirectLinear,
            _ => HarmonicProbe::Omit,
        },
        Probe::BeamStressLoc(_, _, field) => match *field {
            0 => HarmonicProbe::VonMisesStress,
            _ => HarmonicProbe::Omit,
        },
        Probe::Monitor(_, _) => {
            // Monitor(kind=3) on a shaft aggregates Lagrange shaft-couple reactions, which omp_freq_show does not populate.
            if comp_kind == Some("shaft") || comp_name.is_empty() {
                HarmonicProbe::Omit
            } else {
                HarmonicProbe::DirectLinear
            }
        }
        Probe::Sum(children) => {
            if children.is_empty() {
                return HarmonicProbe::Omit;
            }
            let mut has_direct = false;
            for ch in children.iter() {
                match classify_harmonic_probe(ch, comp_kind, comp_name) {
                    HarmonicProbe::Omit => return HarmonicProbe::Omit,
                    HarmonicProbe::DirectLinear => has_direct = true,
                    _ => return HarmonicProbe::Omit,
                }
            }
            if has_direct { HarmonicProbe::DirectLinear } else { HarmonicProbe::Omit }
        }
        Probe::Scaled(inner, _) => classify_harmonic_probe(inner, comp_kind, comp_name),
        Probe::Item(_, k) => {
            // Force-law items whose constitutive state updates in Assembly::Update:
            if matches!(
                comp_kind,
                Some(
                    "tsda"
                        | "rsda"
                        | "bushing"
                        | "bearing_rolling"
                        | "bearing_journal"
                        | "torsion_spring"
                        | "elastic_gear"
                )
            ) {
                return HarmonicProbe::DirectLinear;
            }
            if matches!(comp_kind, Some("motor_rot" | "motor_lin")) {
                return match *k {
                    0 | 1 => HarmonicProbe::DirectLinear,
                    4 => HarmonicProbe::AccelFromVel,
                    _ => HarmonicProbe::Omit,
                };
            }
            // Joint / 3D coupling relative kinematics (indices 6..=12) update with state;
            // reaction forces/torques (0..=5) read Lagrange multipliers and are NOT updated by omp_freq_show.
            if (6..=12).contains(k) {
                HarmonicProbe::DirectLinear
            } else {
                HarmonicProbe::Omit
            }
        }
        _ => HarmonicProbe::Omit,
    }
}

/// Evaluates the matching velocity probe (`m/s` or `rad/s`) for an [`HarmonicProbe::AccelFromVel`] channel.
fn eval_matching_velocity_probe(sim: &mut crate::chrono::Sim, p: &assemble::Probe) -> Option<f64> {
    use assemble::Probe;
    let mut cache = assemble::EvalCache::default();
    let vp = match p {
        Probe::Body(id, k @ 13..=15) => Probe::Body(*id, k - 6),
        Probe::BodyExt(id, k @ 0..=2) => Probe::Body(*id, 10 + k),
        Probe::NodeKin(n, k @ 4..=6) => Probe::NodeKin(*n, k - 4),
        Probe::Shaft(id, 2) => Probe::Shaft(*id, 1),
        Probe::Point(id, lp, k @ 6..=8, w0) => Probe::Point(*id, *lp, k - 3, *w0),
        Probe::Item(id, 4) => Probe::Item(*id, 1),
        Probe::Scaled(inner, s) => {
            return eval_matching_velocity_probe(sim, inner).map(|v| v * s);
        }
        _ => return None,
    };
    Some(assemble::eval_probe(sim, &mut cache, &vp))
}

/// Evaluates the matching displacement/angle probe (`m` or `rad`) and base-excitation projection
/// `(disp_probe, rigid_accel_proj)` for modal PSD velocity and absolute-acceleration channels.
fn matching_disp_probe_and_proj(p: &assemble::Probe, e_hat: [f64; 3]) -> Option<(assemble::Probe, f64)> {
    use assemble::Probe;
    match p {
        // Translational position/velocity/acceleration along global axis k
        Probe::Body(id, k @ (0..=2 | 7..=9 | 13..=15)) => {
            let ax = match *k {
                0..=2 => *k,
                7..=9 => *k - 7,
                _ => *k - 13,
            };
            Some((Probe::Body(*id, ax), e_hat[ax]))
        }
        // Body rotational rate/acc (in Euler/rot vec deg or rad): pure rotational modes have zero base translation proj
        Probe::Body(id, k @ 10..=12) => Some((Probe::Body(*id, 101 + (*k - 10)), 0.0)), // deg -> scaled below if needed
        Probe::BodyExt(id, k @ 0..=2) => Some((Probe::Body(*id, 101 + *k), 0.0)),
        Probe::NodeKin(n, k @ (0..=2 | 4..=6)) => {
            let ax = if *k <= 2 { *k } else { *k - 4 };
            Some((Probe::NodeDisp(*n, ax, [0.0; 3]), e_hat[ax]))
        }
        Probe::Point(id, lp, k @ (3..=8), w0) => {
            let ax = if *k <= 5 { *k - 3 } else { *k - 6 };
            Some((Probe::Point(*id, *lp, ax, *w0), e_hat[ax]))
        }
        Probe::Relative(a, pa, b, pb, k @ 5..=7) => {
            let ax = *k - 5;
            Some((Probe::Relative(*a, *pa, *b, *pb, 2 + ax), 0.0))
        }
        Probe::Shaft(id, 1 | 2) => Some((Probe::Shaft(*id, 0), 0.0)),
        Probe::Item(id, 1 | 4) => Some((Probe::Item(*id, 0), 0.0)),
        _ => None,
    }
}

#[derive(Clone, Debug)]
enum RvSensSrc {
    Probe(assemble::Probe),
    BodyRotRad { body: i32, axis: usize, scale: f64 },
}

#[derive(Clone, Debug)]
enum RvChannelPlan {
    Linear { src: RvSensSrc },
    Velocity { src: RvSensSrc },
    AbsAccel { src: RvSensSrc, rigid_proj: f64 },
    StressMag,
    Omit,
}

fn rv_sens_for_scaled(p: &assemble::Probe) -> (f64, &assemble::Probe) {
    let mut s = 1.0;
    let mut cur = p;
    while let assemble::Probe::Scaled(inner, factor) = cur {
        s *= *factor;
        cur = inner;
    }
    (s, cur)
}

fn classify_rv_channel(
    probe: &assemble::Probe,
    meta: &ChannelMeta,
    comp_kind: Option<&str>,
    e_hat: [f64; 3],
) -> RvChannelPlan {
    if !harmonic_channel(meta) {
        return RvChannelPlan::Omit;
    }
    let hp = classify_harmonic_probe(probe, comp_kind, &meta.comp);
    if hp == HarmonicProbe::Omit {
        return RvChannelPlan::Omit;
    }
    let (scale, core) = rv_sens_for_scaled(probe);
    let make_probe = |base: assemble::Probe| {
        if (scale - 1.0).abs() <= 1e-15 {
            RvSensSrc::Probe(base)
        } else {
            RvSensSrc::Probe(assemble::Probe::Scaled(std::sync::Arc::new(base), scale))
        }
    };
    match hp {
        HarmonicProbe::Omit => RvChannelPlan::Omit,
        HarmonicProbe::VonMisesStress | HarmonicProbe::PrincipalStress => RvChannelPlan::StressMag,
        HarmonicProbe::AccelFromVel => {
            if let assemble::Probe::BodyExt(id, k @ 0..=2) = core {
                RvChannelPlan::AbsAccel {
                    src: RvSensSrc::BodyRotRad { body: *id, axis: *k, scale },
                    rigid_proj: 0.0,
                }
            } else if let Some((dp, rproj)) = matching_disp_probe_and_proj(core, e_hat) {
                RvChannelPlan::AbsAccel {
                    src: make_probe(dp),
                    rigid_proj: rproj * scale,
                }
            } else {
                RvChannelPlan::Omit
            }
        }
        HarmonicProbe::DirectLinear => {
            if matches!(meta.unit.as_str(), "m/s" | "rad/s") {
                if let assemble::Probe::Body(id, k @ 10..=12) = core {
                    return RvChannelPlan::Velocity {
                        src: RvSensSrc::BodyRotRad { body: *id, axis: *k - 10, scale },
                    };
                }
                if let Some((dp, _)) = matching_disp_probe_and_proj(core, e_hat) {
                    return RvChannelPlan::Velocity { src: make_probe(dp) };
                }
                return RvChannelPlan::Omit;
            }
            if matches!(meta.unit.as_str(), "m/s²" | "rad/s²") {
                if let Some((dp, rproj)) = matching_disp_probe_and_proj(core, e_hat) {
                    return RvChannelPlan::AbsAccel {
                        src: make_probe(dp),
                        rigid_proj: rproj * scale,
                    };
                }
                return RvChannelPlan::Omit;
            }
            RvChannelPlan::Linear { src: RvSensSrc::Probe(probe.clone()) }
        }
    }
}

fn eval_rv_sens_src(
    sim: &mut crate::chrono::Sim,
    src: &RvSensSrc,
    body_rot_delta: &[[f64; 3]],
) -> f64 {
    match src {
        RvSensSrc::Probe(p) => {
            let mut cache = assemble::EvalCache::default();
            assemble::eval_probe(sim, &mut cache, p)
        }
        RvSensSrc::BodyRotRad { body, axis, scale } => {
            if *body >= 0 {
                body_rot_delta
                    .get(*body as usize)
                    .map(|r| r[*axis] * scale)
                    .unwrap_or(0.0)
            } else {
                0.0
            }
        }
    }
}

fn psd_unit_str(unit: &str) -> String {
    match unit {
        "" => "1/Hz".into(),
        u if u.contains('/') || u.contains('·') || u.contains(' ') => format!("({u})²/Hz"),
        u => format!("{u}²/Hz"),
    }
}

fn quat_rot_vec(q0: [f64; 4], q1: [f64; 4]) -> [f64; 3] {
    // dq = q1 * conj(q0) yields the small rotation vector in the global parent frame.
    let mut w = q1[0] * q0[0] + q1[1] * q0[1] + q1[2] * q0[2] + q1[3] * q0[3];
    let mut x = -q1[0] * q0[1] + q1[1] * q0[0] - q1[2] * q0[3] + q1[3] * q0[2];
    let mut y = -q1[0] * q0[2] + q1[1] * q0[3] + q1[2] * q0[0] - q1[3] * q0[1];
    let mut z = -q1[0] * q0[3] - q1[1] * q0[2] + q1[2] * q0[1] + q1[3] * q0[0];
    let n = (w * w + x * x + y * y + z * z).sqrt();
    if n > 0.0 {
        w /= n;
        x /= n;
        y /= n;
        z /= n;
    }
    if w < 0.0 {
        w = -w;
        x = -x;
        y = -y;
        z = -z;
    }
    let v = (x * x + y * y + z * z).sqrt();
    let s = if v > 1e-15 { 2.0 * v.atan2(w) / v } else { 2.0 };
    [x * s, y * s, z * s]
}

fn quat_apply_rot(q0: [f64; 4], dtheta: [f64; 3]) -> [f64; 4] {
    let th = (dtheta[0] * dtheta[0] + dtheta[1] * dtheta[1] + dtheta[2] * dtheta[2]).sqrt();
    let half = 0.5 * th;
    let dw = half.cos();
    let k = if th > 1e-12 { half.sin() / th } else { 0.5 };
    let (dx, dy, dz) = (k * dtheta[0], k * dtheta[1], k * dtheta[2]);
    let mut w = dw * q0[0] - dx * q0[1] - dy * q0[2] - dz * q0[3];
    let mut x = dw * q0[1] + dx * q0[0] + dy * q0[3] - dz * q0[2];
    let mut y = dw * q0[2] - dx * q0[3] + dy * q0[0] + dz * q0[1];
    let mut z = dw * q0[3] + dx * q0[2] - dy * q0[1] + dz * q0[0];
    let n = (w * w + x * x + y * y + z * z).sqrt();
    if n > 0.0 {
        w /= n;
        x /= n;
        y /= n;
        z /= n;
    }
    [w, x, y, z]
}

/// Name (with unit) of the scalar node field of a model's Tetra 4_P parts.
pub fn scalar_field_name(project: &Project) -> String {
    let physics = |c: &crate::model::Component| match c.params.get("physics") {
        Some(crate::model::Value::Choice(s)) => s.clone(),
        _ => String::new(),
    };
    let kinds: Vec<String> = project
        .components
        .iter()
        .filter(|c| c.kind == "fe_solid")
        .map(physics)
        .filter(|s| s.starts_with("Scalar field"))
        .collect();
    let elec = kinds.iter().any(|s| s.contains("electrostatics"));
    let heat = kinds.iter().any(|s| s.contains("heat"));
    match (elec, heat) {
        (true, false) => "electric potential [V]".into(),
        (false, true) => "temperature (heat conduction) [K]".into(),
        (true, true) => "potential [V] / temperature [K]".into(),
        _ => String::new(),
    }
}

/// Runs one case. `progress` receives fractions in [0, 1]. Setting `cancel` stops it: a
/// transient study keeps the steps computed so far, other studies end with [`STOPPED`].
pub fn run_case(project: &Project, case: usize, cancel: &AtomicBool, progress: &mut dyn FnMut(f32)) -> CaseResult {
    if !crate::telemetry::active() {
        return run_case_logged(project, case, cancel, progress, &mut |_| {});
    }
    let r0 = crate::telemetry::sample_resources();
    let t0 = Instant::now();
    let res = run_case_logged(project, case, cancel, progress, &mut |_| {});
    let wall_s = t0.elapsed().as_secs_f64();
    let r1 = crate::telemetry::sample_resources();
    let (nb, nn, ne) = res.n_coords;
    let ps = crate::telemetry::ProblemSize {
        bodies: project.components.len(),
        nodes: nn,
        elements: ne,
        dofs: nb.saturating_add(nn).saturating_add(ne),
        channels: res.channels.len(),
        samples: res.time.len(),
        frames: res.frames.len(),
    };
    let timing = crate::telemetry::TimingMetrics {
        wall_time_s: wall_s,
        solver_wall_time_s: res.solver_wall_time,
        simulated_time_s: res.simulated_time,
        cpu_user_s: Some((r1.user_s - r0.user_s).max(0.0)),
        cpu_system_s: Some((r1.sys_s - r0.sys_s).max(0.0)),
    };
    let resources = crate::telemetry::ResourceMetrics {
        peak_rss_bytes: Some(r1.peak_rss_bytes),
        rss_delta_bytes: Some(r1.peak_rss_bytes as i64 - r0.peak_rss_bytes as i64),
        threads: crate::exec::thread_budget(),
    };
    let desc: String = {
        let para = project.description.split("\n\n").find(|s| !s.trim().is_empty()).unwrap_or("");
        let collapsed = para.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.chars().count() > 280 {
            let cut: String = collapsed.chars().take(277).collect();
            format!("{cut}...")
        } else {
            collapsed
        }
    };
    let gpu = {
        let mut device_name: Option<String> = None;
        let used = res.log.iter().any(|line| {
            let hit = line.contains("running MPM on GPU")
                || line.contains("running VBD on GPU")
                || line.contains("omp-lbm")
                || line.contains("GPU (")
                || line.contains("pde_gpu");
            if hit && device_name.is_none() {
                if let Some(after) = line.split("via ").nth(1) {
                    if let (Some(a), Some(b)) = (after.find('['), after.find(']')) {
                        if b > a + 1 {
                            device_name = Some(after[a + 1..b].trim().to_string());
                        }
                    }
                }
            }
            hit
        });
        used.then(|| crate::telemetry::GpuMetrics {
            used: true,
            device_name,
            peak_vram_bytes: None,
            kernel_time_s: None,
        })
    };
    crate::telemetry::record_run(
        &project.name,
        case,
        res.error.is_none(),
        (!desc.is_empty()).then_some(desc.as_str()),
        ps,
        timing,
        resources,
        gpu,
        res.error.as_deref(),
    );
    res
}

/// Wall-clock part of a log time stamp: "HH:MM:SS.mmm" in local time (UTC on Windows, where std has no
/// local time zone).
pub fn wall_clock() -> String {
    let d = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    #[cfg(unix)]
    {
        let t = d.as_secs() as libc::time_t;
        // SAFETY: `localtime_r` writes only into `tm`, which is zero-initialized and owned here
        let mut tm: libc::tm = unsafe { std::mem::zeroed() };
        if !unsafe { libc::localtime_r(&t, &mut tm) }.is_null() {
            return format!("{:02}:{:02}:{:02}.{:03}", tm.tm_hour, tm.tm_min, tm.tm_sec, d.subsec_millis());
        }
    }
    let s = d.as_secs() % 86400;
    format!("{:02}:{:02}:{:02}.{:03}", s / 3600, s / 60 % 60, s % 60, d.subsec_millis())
}

/// Time-stamped run log: every line is kept for `CaseResult::log` and also handed to `live`
/// right away, so the GUI can show the progress of a running case. A stamp reads
/// "[HH:MM:SS.mmm +   12.34 s] ": local wall clock (see [`wall_clock`]), then seconds since the case started.
struct Logger<'a> {
    t0: Instant,
    live: &'a mut dyn FnMut(&str),
    lines: Vec<String>,
}

impl Logger<'_> {
    fn say(&mut self, s: String) {
        let l = format!("[{} +{:8.2} s] {s}", wall_clock(), self.t0.elapsed().as_secs_f64());
        (self.live)(&l);
        self.lines.push(l);
    }
}

/// Per-step solver diagnostics of a transient run (`Sim::chrono_solver_stats`), summarized in the run log.
#[derive(Default)]
struct SolverLog {
    steps: usize,
    newton_sum: f64,
    newton_max: f64,
    iter_sum: f64,
    iter_max: f64,
    res_max: f64,
}

impl SolverLog {
    fn add(&mut self, s: [f64; 5]) {
        self.steps += 1;
        self.newton_sum += s[0];
        self.newton_max = self.newton_max.max(s[0]);
        self.iter_sum += s[1];
        self.iter_max = self.iter_max.max(s[1]);
        if s[2].is_finite() {
            self.res_max = self.res_max.max(s[2]);
        }
    }

    /// Log lines: Newton / linear solver iterations, residual and whole-step mean real-time factor.
    fn summary(&self, total_wall: f64, total_sim: f64, chrono_wall: f64) -> Vec<String> {
        let n = self.steps.max(1) as f64;
        let mut v = vec![];
        if self.newton_max > 0.0 {
            v.push(format!(
                "solver: Newton iterations per step mean {:.2}, max {}",
                self.newton_sum / n,
                self.newton_max as i64
            ));
        }
        if self.iter_max > 0.0 {
            v.push(format!(
                "solver: linear / VI solver iterations per step mean {:.1}, max {}, max. residual {:.2e}",
                self.iter_sum / n,
                self.iter_max as i64,
                self.res_max
            ));
        }
        if self.steps > 0 && total_sim > 0.0 {
            let fmt_rtf = |v: f64| if v < 0.01 { format!("{v:.2e}") } else { format!("{v:.3}") };
            let mean_rtf = total_wall / total_sim;
            let speed_s = format_realtime_speed(total_sim / total_wall.max(1e-12));
            let rtf_s = fmt_rtf(mean_rtf);
            if chrono_wall > 0.0 {
                let chrono_rtf = chrono_wall / total_sim;
                let chrono_speed = format_realtime_speed(total_sim / chrono_wall.max(1e-12));
                v.push(format!(
                    "solver: {speed_s} real-time (RTF = {rtf_s}; Chrono mechanics only: {chrono_speed} real-time, RTF = {})",
                    fmt_rtf(chrono_rtf)
                ));
            } else {
                v.push(format!("solver: {speed_s} real-time (RTF = {rtf_s})"));
            }
        }
        v
    }
}

fn fmt_timer_secs(secs: f64) -> String {
    if secs >= 0.1 { format!("{secs:.2} s") } else { format!("{secs:.3} s") }
}

/// Formats a concise `"time per domain: ..."` summary sorted descending by wall-time share
/// for all domains exceeding 0.1% of `total_wall`.
fn format_domain_time_summary(t: crate::chrono::DomainTimers, total_wall: f64) -> Option<String> {
    if !(total_wall.is_finite() && total_wall > 0.0) {
        return None;
    }
    let mut items: Vec<(&'static str, f64)> = vec![
        ("chrono", t.chrono),
        ("cfd", t.cfd),
        ("gas", t.gas),
        ("magnetics", t.magnetics),
        ("circuit", t.circuit),
        ("sph", t.sph),
        ("mpm", t.mpm),
        ("vbd", t.vbd),
        ("thermal", t.thermal),
        ("hydraulics", t.hydraulics),
        ("refrig", t.refrig),
        ("rom", t.rom),
        ("control", t.control),
        ("output", t.output),
    ];
    let sum: f64 = items.iter().map(|(_, s)| *s).sum();
    if sum <= 0.0 {
        return None;
    }
    let other = (total_wall - sum).max(0.0);
    if other > 0.0 {
        items.push(("other", other));
    }
    items.sort_by(|a, b| b.1.total_cmp(&a.1));
    let parts: Vec<String> = items
        .into_iter()
        .filter_map(|(name, secs)| {
            let pct = 100.0 * secs / total_wall;
            (pct >= 0.1).then(|| format!("{name} {pct:.1}% ({})", fmt_timer_secs(secs)))
        })
        .collect();
    if parts.is_empty() {
        return None;
    }
    Some(format!("time per domain: {}", parts.join(", ")))
}

/// Formats Chrono's internal timer breakdown and factorization count when Chrono is a significant share.
fn format_chrono_breakdown(ct: crate::chrono::ChronoDetailTimers, total_wall: f64) -> Option<String> {
    if !(ct.step.is_finite() && ct.step > 0.0) {
        return None;
    }
    let share = ct.step / total_wall.max(1e-12);
    if share < 0.05 && ct.step < 0.05 {
        return None;
    }
    let mut subs: Vec<(String, f64)> = Vec::with_capacity(6);
    let push_sub = |subs: &mut Vec<(String, f64)>, label: &str, secs: f64| {
        let pct = 100.0 * secs / ct.step;
        if pct >= 0.1 {
            subs.push((format!("{label} {pct:.1}%"), secs));
        }
    };
    push_sub(&mut subs, "solve", ct.ls_solve);
    push_sub(&mut subs, "ls_setup", ct.ls_setup);
    push_sub(&mut subs, "jacobian", ct.jacobian);
    let coll_pct = 100.0 * ct.collision / ct.step;
    if coll_pct >= 0.1 {
        let b_pct = 100.0 * ct.collision_broad / ct.step;
        let n_pct = 100.0 * ct.collision_narrow / ct.step;
        let label = if b_pct >= 0.1 || n_pct >= 0.1 {
            format!("collision {coll_pct:.1}% (broad {b_pct:.1}%, narrow {n_pct:.1}%)")
        } else {
            format!("collision {coll_pct:.1}%")
        };
        subs.push((label, ct.collision));
    }
    push_sub(&mut subs, "setup", ct.setup);
    push_sub(&mut subs, "update", ct.update);
    let accounted = ct.ls_solve + ct.ls_setup + ct.jacobian + ct.collision + ct.setup + ct.update;
    let rem = (ct.step - accounted).max(0.0);
    let rem_pct = 100.0 * rem / ct.step;
    if rem_pct >= 0.1 {
        subs.push((format!("residual/FE/other {rem_pct:.1}%"), rem));
    }
    subs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let header = format!(
        "Chrono breakdown ({}, {} steps, {} factorizations)",
        fmt_timer_secs(ct.step),
        ct.total_steps,
        ct.factorizations
    );
    if subs.is_empty() {
        Some(header)
    } else {
        let joined = subs.into_iter().map(|(s, _)| s).collect::<Vec<_>>().join(", ");
        Some(format!("{header}: {joined}"))
    }
}

/// Warning text when the links of the model drifted apart: the largest constraint residual relative to the size of the model.
fn violation_warning(max_violation: f64, size: f64) -> Option<String> {
    let tol = 1e-3 * size.max(1e-3);
    (max_violation.is_finite() && max_violation > tol).then(|| format!("warning: constraint drift: the largest joint constraint violation at the end of the run is {max_violation:.3e} (limit {tol:.1e}, 1e-3 of the model size {size:.3} m): reduce the time step"))
}

/// Cumulative CPU time `(user_secs, sys_secs)` consumed by this process across all threads.
fn process_cpu_user_sys_secs() -> (f64, f64) {
    #[cfg(unix)]
    {
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) } == 0 {
            let u = (ru.ru_utime.tv_sec as f64 + ru.ru_utime.tv_usec as f64 * 1e-6).max(0.0);
            let s = (ru.ru_stime.tv_sec as f64 + ru.ru_stime.tv_usec as f64 * 1e-6).max(0.0);
            return (u, s);
        }
        (0.0, 0.0)
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct FileTime {
            low: u32,
            high: u32,
        }
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn GetProcessTimes(
                h: *mut core::ffi::c_void,
                creation: *mut FileTime,
                exit: *mut FileTime,
                kernel: *mut FileTime,
                user: *mut FileTime,
            ) -> i32;
        }
        let mut c = FileTime { low: 0, high: 0 };
        let mut e = FileTime { low: 0, high: 0 };
        let mut k = FileTime { low: 0, high: 0 };
        let mut u = FileTime { low: 0, high: 0 };
        if unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) } != 0 {
            let kt = ((k.high as u64) << 32) | (k.low as u64);
            let ut = ((u.high as u64) << 32) | (u.low as u64);
            return ((ut as f64 * 1e-7).max(0.0), (kt as f64 * 1e-7).max(0.0));
        }
        (0.0, 0.0)
    }
    #[cfg(not(any(unix, windows)))]
    {
        (0.0, 0.0)
    }
}

/// Tracks per-interval CPU (user / sys) and GPU utilization (%) and throughput for simulation progress logs.
struct PerfMonitor {
    wall: Instant,
    cpu_user_secs: f64,
    cpu_sys_secs: f64,
    lbm_gpu_secs: f64,
    sph_gpu_secs: f64,
    mpm_gpu_secs: f64,
    vbd_gpu_secs: f64,
    pde_gpu_secs: f64,
    pde_gpu_solves: u64,
    steps: usize,
    cores: f64,
}

impl PerfMonitor {
    fn new() -> Self {
        let (cpu_user_secs, cpu_sys_secs) = process_cpu_user_sys_secs();
        let (pde_gpu_solves, pde_gpu_secs) = crate::pde::gpu::gpu_telemetry();
        Self {
            wall: Instant::now(),
            cpu_user_secs,
            cpu_sys_secs,
            lbm_gpu_secs: 0.0,
            sph_gpu_secs: 0.0,
            mpm_gpu_secs: 0.0,
            vbd_gpu_secs: 0.0,
            pde_gpu_secs,
            pde_gpu_solves,
            steps: 0,
            cores: std::thread::available_parallelism().map(|n| n.get() as f64).unwrap_or(1.0).max(1.0),
        }
    }

    fn format_interval(&mut self, step_now: usize, b: &Built) -> String {
        let now = Instant::now();
        let d_wall = now.duration_since(self.wall).as_secs_f64().max(1e-9);
        let (u_now, s_now) = process_cpu_user_sys_secs();
        let d_user = (u_now - self.cpu_user_secs).max(0.0);
        let d_sys = (s_now - self.cpu_sys_secs).max(0.0);
        let user_pct = (100.0 * d_user / (d_wall * self.cores)).clamp(0.0, 100.0);
        let sys_pct = (100.0 * d_sys / (d_wall * self.cores)).clamp(0.0, 100.0);
        let d_steps = step_now.saturating_sub(self.steps);
        let sps = d_steps as f64 / d_wall;
        let cpu_perf = if sps >= 1000.0 {
            format!("{:.2}k steps/s", sps * 1e-3)
        } else if sps >= 10.0 {
            format!("{sps:.0} steps/s")
        } else {
            format!("{sps:.2} steps/s")
        };

        let mut any_gpu = false;
        let mut any_timed = false;
        let mut any_untimed = false;
        let mut d_gpu_timed = 0.0_f64;
        let mut lbm_mlups = 0.0_f64;

        if let Some(cfd) = b.cfd() {
            let (mlups, gpu_now) = cfd.gpu_perf();
            let d_gpu = (gpu_now - self.lbm_gpu_secs).max(0.0);
            self.lbm_gpu_secs = gpu_now;
            any_gpu = true;
            any_timed = true;
            d_gpu_timed += d_gpu;
            lbm_mlups = mlups;
        }
        if let Some(mpm) = b.mpm() {
            let (active, timed_opt) = mpm.gpu_telemetry();
            if active {
                any_gpu = true;
                if let Some(gpu_now) = timed_opt {
                    let d_gpu = (gpu_now - self.mpm_gpu_secs).max(0.0);
                    self.mpm_gpu_secs = gpu_now;
                    any_timed = true;
                    d_gpu_timed += d_gpu;
                } else {
                    any_untimed = true;
                }
            }
        }
        if let Some(vbd) = b.vbd() {
            let (active, timed_opt) = vbd.gpu_telemetry();
            if active {
                any_gpu = true;
                if let Some(gpu_now) = timed_opt {
                    let d_gpu = (gpu_now - self.vbd_gpu_secs).max(0.0);
                    self.vbd_gpu_secs = gpu_now;
                    any_timed = true;
                    d_gpu_timed += d_gpu;
                } else {
                    any_untimed = true;
                }
            }
        }
        if let Some(sph) = b.sph() {
            let (active, gpu_now) = sph.gpu_telemetry();
            if active {
                let d_gpu = (gpu_now - self.sph_gpu_secs).max(0.0);
                self.sph_gpu_secs = gpu_now;
                any_gpu = true;
                any_timed = true;
                d_gpu_timed += d_gpu;
            }
        }
        let (pde_solves_now, pde_secs_now) = crate::pde::gpu::gpu_telemetry();
        if pde_solves_now > self.pde_gpu_solves {
            let d_gpu = (pde_secs_now - self.pde_gpu_secs).max(0.0);
            self.pde_gpu_solves = pde_solves_now;
            self.pde_gpu_secs = pde_secs_now;
            any_gpu = true;
            any_timed = true;
            d_gpu_timed += d_gpu;
        }

        self.wall = now;
        self.cpu_user_secs = u_now;
        self.cpu_sys_secs = s_now;
        self.steps = step_now;

        let cpu_str = format!("CPU (user {user_pct:.0}%, sys {sys_pct:.0}%): {cpu_perf}");
        if !any_gpu {
            cpu_str
        } else if any_timed && !any_untimed {
            let gpu_pct = (100.0 * d_gpu_timed / d_wall).clamp(0.0, 100.0);
            let perf = if lbm_mlups > 0.0 { format!("{lbm_mlups:.1} MLUPs") } else { "active".to_string() };
            format!("{cpu_str} | GPU ({gpu_pct:.0}%): {perf}")
        } else if !any_timed && any_untimed {
            format!("{cpu_str} | GPU: active (timing not reported)")
        } else {
            let gpu_pct = (100.0 * d_gpu_timed / d_wall).clamp(0.0, 100.0);
            let perf = if lbm_mlups > 0.0 {
                format!("{lbm_mlups:.1} MLUPs (+ untimed backend)")
            } else {
                "active (+ untimed backend)".to_string()
            };
            format!("{cpu_str} | GPU ({gpu_pct:.0}%+): {perf}")
        }
    }
}

/// Throttle for periodic progress lines: fires when the integer percentage advances or
/// `secs` seconds passed since the last line.
struct Tick {
    pct: i64,
    last: Instant,
    secs: f64,
}

impl Tick {
    fn new(secs: f64) -> Tick {
        Tick { pct: 0, last: Instant::now(), secs }
    }

    fn due(&mut self, frac: f64) -> bool {
        let p = (frac * 10.0).floor() as i64;
        if p > self.pct || self.last.elapsed().as_secs_f64() >= self.secs {
            self.pct = self.pct.max(p);
            self.last = Instant::now();
            true
        } else {
            false
        }
    }
}

/// Estimated remaining wall time as text, from the fraction done.
fn eta(t0: Instant, frac: f64) -> String {
    if frac <= 1e-6 || frac >= 1.0 {
        return String::new();
    }
    let el = t0.elapsed().as_secs_f64();
    format!(", ~{:.1}s remaining", el * (1.0 - frac) / frac)
}

/// [`run_case`] that also streams the log lines to `live` while the case runs.
pub fn run_case_logged(
    project: &Project,
    case: usize,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    live: &mut dyn FnMut(&str),
) -> CaseResult {
    run_case_live(project, case, cancel, progress, live, None)
}

/// A result without data for `case` (filled in by the run).
pub fn empty_result(project: &Project, case: usize) -> CaseResult {
    let case_name =
        project.cases.cases.get(case).map(|c| c.name.clone()).unwrap_or_else(|| format!("Case {}", case + 1));
    CaseResult {
        case,
        case_name,
        kind: project.study.kind,
        channels: vec![],
        time: vec![],
        data: vec![],
        frames: vec![],
        modes: vec![],
        spectra: vec![],
        visuals: vec![],
        arrows: vec![],
        fields: vec![],
        metrics: vec![],
        size: 1.0,
        log: vec![],
        error: None,
        wall_time: 0.0,
        solver_wall_time: None,
        simulated_time: None,
        n_coords: (0, 0, 0),
        field_name: scalar_field_name(project),
        harmonics: vec![],
        flow: None,
        flow_frames: vec![],
        audio: vec![],
        curves: vec![],
        pathways: vec![],
        circ: None,
        mech: None,
        therm: None,
        vehicles: vec![],
        cfd: None,
        nozzle_fields: vec![],
        pde_fields: vec![],
        mag: None,
        mag_3d: None,
        sensor_raw: vec![],
        audit: None,
        topopt: None,
        stress_tensors: vec![],
        fe_volumes: vec![],
        fatigue_maps: vec![],
        store: None,
        store_key: StoreKey::fresh(),
        sections: DomainSections::new(),
    }
}

/// Format version of `.omps` state checkpoint snapshots.
pub const CHECKPOINT_VERSION: u32 = 1;

/// Serializable state checkpoint snapshot (`.omps` JSON) capturing final dynamic states of a run
/// so a subsequent study can warm-start / restart without repeating the initial transient.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SimCheckpoint {
    pub version: u32,
    pub time: f64,
    pub project_name: String,
    pub case_name: String,
    /// Thermal mass temperatures `(component_name, T [K])`.
    #[serde(default)]
    pub thermal_temps: Vec<(String, f64)>,
    /// Circuit dynamic states `(component_name, attr_key, value)`:
    /// capacitor voltage (`"ic"` [V]), inductor current (`"ic"` [A]), battery SOC (`"soc0"` [%]).
    #[serde(default)]
    pub circuit_states: Vec<(String, String, f64)>,
    /// Gas volume states `(component_name, pressure [Pa], temperature [K])`.
    #[serde(default)]
    pub gas_states: Vec<(String, f64, f64)>,
    /// Shaft angular speeds `(component_name, omega [rad/s])`.
    #[serde(default)]
    pub shaft_speeds: Vec<(String, f64)>,
    /// Final finite values of all output channels `(component_name, channel_name, value)`.
    #[serde(default)]
    pub channels_final: Vec<(String, String, f64)>,
}

/// Extracts a [`SimCheckpoint`] from the final state of a completed [`CaseResult`].
pub fn checkpoint_from_result(project: &Project, res: &CaseResult) -> SimCheckpoint {
    let comp_kind: HashMap<&str, &str> =
        project.components.iter().map(|c| (c.name.as_str(), c.kind.as_str())).collect();
    let mut thermal_temps = Vec::new();
    let mut circuit_states = Vec::new();
    let mut shaft_speeds = Vec::new();
    let mut channels_final = Vec::new();
    let mut gas_map: std::collections::BTreeMap<String, (Option<f64>, Option<f64>)> = std::collections::BTreeMap::new();

    for (idx, ch) in res.channels.iter().enumerate() {
        let n = res.channel_len(idx);
        let Some(v) = n.checked_sub(1).and_then(|last| res.channel_at(idx, last)) else { continue };
        if !v.is_finite() {
            continue;
        }
        channels_final.push((ch.comp.clone(), ch.name.clone(), v));
        let Some(&kind) = comp_kind.get(ch.comp.as_str()) else { continue };
        match (kind, ch.name.as_str(), ch.unit.as_str()) {
            ("th_mass", "temperature", "K") => thermal_temps.push((ch.comp.clone(), v)),
            ("el_capacitor", "voltage", "V") => circuit_states.push((ch.comp.clone(), "ic".into(), v)),
            ("el_inductor", "current", "A") => circuit_states.push((ch.comp.clone(), "ic".into(), v)),
            ("el_battery", "state of charge", "%") => circuit_states.push((ch.comp.clone(), "soc0".into(), v)),
            ("gas_volume" | "gas_combustor", "pressure", "Pa") => {
                gas_map.entry(ch.comp.clone()).or_insert((None, None)).0 = Some(v);
            }
            ("gas_volume" | "gas_combustor", "temperature", "K") => {
                gas_map.entry(ch.comp.clone()).or_insert((None, None)).1 = Some(v);
            }
            ("shaft", "speed", "rad/s") => shaft_speeds.push((ch.comp.clone(), v)),
            _ => {}
        }
    }

    let gas_states: Vec<(String, f64, f64)> =
        gas_map.into_iter().filter_map(|(name, (p, t))| Some((name, p?, t?))).collect();

    let t_last = res.sample_count().checked_sub(1).and_then(|i| res.time_at(i)).unwrap_or(0.0);
    SimCheckpoint {
        version: CHECKPOINT_VERSION,
        time: t_last,
        project_name: project.name.clone(),
        case_name: res.case_name.clone(),
        thermal_temps,
        circuit_states,
        gas_states,
        shaft_speeds,
        channels_final,
    }
}

/// Writes a [`SimCheckpoint`] as pretty-printed JSON (`.omps`).
pub fn save_checkpoint(path: &std::path::Path, cp: &SimCheckpoint) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("create directory '{}': {e}", parent.display()))?;
    }
    let text = serde_json::to_string_pretty(cp).map_err(|e| format!("serialize checkpoint: {e}"))?;
    std::fs::write(path, text).map_err(|e| format!("write '{}': {e}", path.display()))
}

/// Reads and parses a [`SimCheckpoint`] JSON snapshot (`.omps`).
pub fn load_checkpoint(path: &std::path::Path) -> Result<SimCheckpoint, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read '{}': {e}", path.display()))?;
    let cp: SimCheckpoint =
        serde_json::from_str(&text).map_err(|e| format!("parse checkpoint '{}': {e}", path.display()))?;
    if cp.version == 0 {
        return Err(format!("checkpoint '{}' has invalid version 0", path.display()));
    }
    Ok(cp)
}

/// Names of dynamic rigid-body, finite-element, granular, or vehicle components whose mechanical
/// states are not stored in `.omps` checkpoints (so they restart from their initial configuration).
pub fn uncheckpointed_mech_components(project: &Project) -> Vec<&str> {
    project
        .components
        .iter()
        .filter(|c| {
            let fixed_body = c.kind == "body" && matches!(c.params.get("fixed"), Some(crate::model::Value::Bool(true)));
            if fixed_body {
                return false;
            }
            matches!(
                c.kind.as_str(),
                "body" | "fe_line" | "fe_shell" | "fe_solid" | "peri_solid" | "granular" | "particle_cloud"
            ) || crate::vehicle::is_vehicle(&c.kind)
        })
        .map(|c| c.name.as_str())
        .collect()
}

/// Returns a cloned [`Project`] with initial-condition attributes updated from `cp`
/// (`th_mass.T0`, `el_capacitor.ic`, `el_inductor.ic`, `el_battery.soc0`,
/// `gas_volume.p0`/`T0`, `shaft.speed0`) ready for warm-started assembly.
pub fn apply_checkpoint_to_project(project: &Project, cp: &SimCheckpoint) -> Project {
    use crate::model::Value;
    let mut out = project.clone();

    for (name, temp) in &cp.thermal_temps {
        if temp.is_finite()
            && *temp > 0.0
            && let Some(c) = out.components.iter_mut().find(|c| c.name == *name && c.kind == "th_mass")
        {
            c.params.insert("T0".into(), Value::Num(*temp));
        }
    }

    let mut applied_circuit_ic = false;
    for (name, key, val) in &cp.circuit_states {
        if !val.is_finite() {
            continue;
        }
        let Some(c) = out.components.iter_mut().find(|c| c.name == *name) else { continue };
        match (c.kind.as_str(), key.as_str()) {
            ("el_capacitor", "ic" | "v0") => {
                c.params.insert("ic".into(), Value::Num(*val));
                applied_circuit_ic = true;
            }
            ("el_inductor", "ic" | "i0") => {
                c.params.insert("ic".into(), Value::Num(*val));
                applied_circuit_ic = true;
            }
            ("el_battery", "soc0") => {
                c.params.insert("soc0".into(), Value::Num(*val));
            }
            _ => {}
        }
    }
    if applied_circuit_ic {
        // Ensure capacitor/inductor initial conditions from the checkpoint are not overwritten by DC operating-point init.
        out.study.circuit.dc_init = false;
    }

    for (name, p, t) in &cp.gas_states {
        if p.is_finite()
            && *p > 0.0
            && t.is_finite()
            && *t > 0.0
            && let Some(c) = out
                .components
                .iter_mut()
                .find(|c| c.name == *name && matches!(c.kind.as_str(), "gas_volume" | "gas_combustor"))
        {
            c.params.insert("p0".into(), Value::Num(*p));
            c.params.insert("T0".into(), Value::Num(*t));
        }
    }

    for (name, omega) in &cp.shaft_speeds {
        if omega.is_finite()
            && let Some(c) = out.components.iter_mut().find(|c| c.name == *name && c.kind == "shaft")
        {
            c.params.insert("speed0".into(), Value::Num(*omega));
        }
    }

    out
}

/// Whether channel `c` represents an instantaneous physical quantity suitable for cycle-to-cycle
/// periodic steady-state comparison (excludes cumulative integrals, solver diagnostics, and quaternions).
fn is_periodic_channel(c: &ChannelMeta) -> bool {
    if c.comp == "Solver" {
        return false;
    }
    let n = c.name.as_str();
    !(n.starts_with("quaternion")
        || n.contains("wall time")
        || n.contains("iteration")
        || n.contains("residual")
        || n.contains("violation")
        || n.contains("switching operations")
        || matches!(
            n,
            "heat transferred"
                | "heat energy"
                | "energy input"
                | "energy delivered"
                | "electrical energy"
                | "charge delivered"
                | "heat released"
        ))
}

/// Tracks per-cycle end values and cycle RMS across output channels to detect periodic steady state
/// at integer multiples $k \cdot T$ of `period`.
struct PeriodicTracker {
    period: f64,
    tol: f64,
    min_cycles: usize,
    indices: Vec<usize>,
    completed_cycles: usize,
    next_t: f64,
    sum_sq: Vec<f64>,
    last_val: Vec<f64>,
    sample_count: usize,
    prev_cycle: Option<(Vec<f64>, Vec<f64>)>,
}

impl PeriodicTracker {
    fn new(channels: &[ChannelMeta], period: f64, tol: f64, min_cycles: usize) -> Option<Self> {
        if !period.is_finite() || period <= 0.0 || channels.is_empty() {
            return None;
        }
        let mut indices: Vec<usize> =
            channels.iter().enumerate().filter(|(_, c)| is_periodic_channel(c)).map(|(i, _)| i).collect();
        if indices.is_empty() {
            indices = (0..channels.len()).collect();
        }
        let m = indices.len();
        Some(PeriodicTracker {
            period,
            tol: tol.max(0.0),
            min_cycles: min_cycles.max(2),
            indices,
            completed_cycles: 0,
            next_t: period,
            sum_sq: vec![0.0; m],
            last_val: vec![0.0; m],
            sample_count: 0,
            prev_cycle: None,
        })
    }

    fn will_cross(&self, t_next: f64) -> bool {
        t_next + 1e-9 * self.period >= self.next_t
    }

    fn observe_slice(&mut self, sample: &[f64]) {
        for (slot, &ch_idx) in self.indices.iter().enumerate() {
            let v = sample.get(ch_idx).copied().unwrap_or(0.0);
            self.last_val[slot] = v;
            self.sum_sq[slot] += v * v;
        }
        self.sample_count += 1;
    }

    /// Completes the cycle ending at simulation time `t_now`. Returns `Some((cycles, max_rel_delta))`
    /// once `completed_cycles >= min_cycles` and max relative cycle-to-cycle change is `<= tol`.
    fn finish_cycle(&mut self, t_now: f64) -> Option<(usize, f64)> {
        while t_now + 1e-9 * self.period >= self.next_t {
            self.completed_cycles += 1;
            self.next_t = (self.completed_cycles + 1) as f64 * self.period;
        }
        let n = self.sample_count.max(1) as f64;
        let cur_end = self.last_val.clone();
        let cur_rms: Vec<f64> = self.sum_sq.iter().map(|s| (s / n).sqrt()).collect();

        let converged = if let Some((prev_end, prev_rms)) = &self.prev_cycle
            && self.completed_cycles >= self.min_cycles
        {
            let mut max_rel = 0.0f64;
            let mut valid = true;
            for ((&a, &b), (&ra, &rb)) in cur_end.iter().zip(prev_end).zip(cur_rms.iter().zip(prev_rms)) {
                if !a.is_finite() || !b.is_finite() || !ra.is_finite() || !rb.is_finite() {
                    valid = false;
                    break;
                }
                let end_scale = a.abs().max(b.abs()).max(ra).max(rb).max(1e-9);
                let de = (a - b).abs() / end_scale;
                let dr = (ra - rb).abs() / ra.abs().max(rb.abs()).max(1e-9);
                max_rel = max_rel.max(de).max(dr);
            }
            if valid && max_rel <= self.tol { Some((self.completed_cycles, max_rel)) } else { None }
        } else {
            None
        };

        self.prev_cycle = Some((cur_end, cur_rms));
        self.sum_sq.fill(0.0);
        self.sample_count = 0;
        converged
    }
}

/// Runs the post-run physics audit on a non-errored case, populates `res.audit`, and appends a
/// compact 1-line summary to the run log.
fn finalize_audit(project: &Project, res: &mut CaseResult, lg: &mut Logger<'_>, compute_cad_kpis: bool, kpi_only: bool) {
    if res.error.is_some() {
        return;
    }
    // life monitors (ctl_life_*): post-processing of the finished run; adds metrics and history channels
    let case = res.case;
    for l in crate::life::finalize(project, case, res) {
        lg.say(l);
    }
    // rotordynamics analyses (rotor_dynamics): Campbell, stability and unbalance response of the wired rotor
    for l in crate::rotordyn::finalize(project, case, res) {
        lg.say(l);
    }
    // Built-in CAD / workcell / DFM KPI metrics (clearance, interference, mass, wall thickness, joint margins)
    if !kpi_only {
        crate::scene::append_static_assembly_visuals(project, res);
    }
    if compute_cad_kpis {
        let cad_metrics = crate::opt::kpi::compute_project_cad_kpi_metrics(project, case, res);
        for m in cad_metrics {
            if !res.metrics.iter().any(|e| e.0 == m.0 && e.1 == m.1) {
                res.metrics.push(m);
            }
        }
    }
    if let Some(stop) = crate::optics::run_stop_post_analysis(project, res) {
        lg.say(format!(
            "STOP optics ({}): deformed WFE = {:.3} λ (Strehl {:.3}), athermalized WFE = {:.3} λ (Strehl {:.3})",
            stop.part_name,
            stop.deformed.rms_wfe_waves,
            stop.deformed.strehl_psf,
            stop.athermalized.rms_wfe_waves,
            stop.athermalized.strehl_psf,
        ));
    }
    if let Some(nvh) = crate::gears::nvh::run_gear_nvh_post_analysis(project, res) {
        for p in &nvh.pairs {
            lg.say(format!(
                "gear NVH ({}): GMF {:.1} Hz, PPTE {:.2} µm, ripple {:.1}%, whine {:.1} dB(A) (Campbell peak {:.1} dB(A) @ {:.0} rpm)",
                p.comp,
                p.gmf_1x_hz,
                p.ppte_m * 1e6,
                p.stiffness_ripple_pct,
                p.overall_whine_spl_dba,
                p.campbell_peak_spl_dba,
                p.campbell_peak_rpm,
            ));
        }
    }
    // wired components whose results did not reach a result viewer (not for KPI-only evaluations of Monte Carlo and
    // optimization samples, which keep no fields or frames for the viewers on purpose)
    for l in if !kpi_only { crate::coupling_lint::result_coverage(project, res) } else { vec![] } {
        lg.say(l);
    }
    res.log = std::mem::take(&mut lg.lines);
    let audit = crate::audit::audit_case(project, res);
    let line = format!("physics audit: {}", audit.summary);
    lg.lines = std::mem::take(&mut res.log);
    lg.say(line);
    res.audit = Some(audit);
}

/// Configures the Chrono solver, integrator, contact model, and cancel flag on `b` from `project.study`.
pub fn apply_study_settings(
    b: &mut Built,
    project: &Project,
    cancel: Option<&AtomicBool>,
    log: &mut dyn FnMut(String),
) {
    if b.sim.is_inert() {
        return;
    }
    let st = &project.study;
    let solver = st.effective_solver();
    if solver != st.linear_solver() {
        log(format!(
            "stiffness matrices: this analysis uses {} instead of {}",
            solver.name(),
            st.linear_solver().name()
        ));
    }
    b.sim.set_solver(solver.code());
    // joint limits are one-sided constraints: only the linearized Euler rule solves them (the Newton
    // integrators iterate on multiplier increments, whose sign says nothing about a stop)
    // (the same holds for non-smooth NSC contacts)
    let one_sided = crate::assemble::needs_linearized_euler(project);
    let integrator =
        if one_sided.is_some() { crate::model::Integrator::EulerImplicitLinearized } else { st.integrator };
    if integrator != st.integrator && st.kind == StudyKind::Transient {
        log(format!(
            "{}: integrating with {} instead of {}",
            one_sided.unwrap_or_default(),
            integrator.name(),
            st.integrator.name()
        ));
    }
    b.sim.set_integrator(integrator.code(), st.max_iters, integrator.newton_abs_tol(st.tol));
    // Honor explicit VI iteration budgets (e.g. `s.max_iters = 80 / 120 / 200 / 400` on APGD/BB/PSOR/ADMM
    // models under linearized Euler, where Newton `max_iters` is unused), without accidentally capping
    // VI solvers to the default `max_iters = 10` or implicit-Newton `max_iters = 15..20`.
    let is_vi = matches!(
        solver,
        crate::model::LinearSolver::BarzilaiBorwein
            | crate::model::LinearSolver::Apgd
            | crate::model::LinearSolver::Psor
            | crate::model::LinearSolver::Admm
    );
    if is_vi && integrator == crate::model::Integrator::EulerImplicitLinearized && st.max_iters > 20 {
        b.sim.set_vi_iteration_cap(st.max_iters);
    }
    if (4..=6).contains(&integrator.code()) && st.explicit_lumping {
        match b.sim.set_explicit_integrator(integrator.code(), true, st.explicit_ck, st.explicit_cr) {
            Ok(()) => log(format!(
                "explicit integrator: diagonal mass lumping (ck {}, cr {})",
                st.explicit_ck, st.explicit_cr
            )),
            Err(e) => log(format!("warning: diagonal mass lumping not applied: {e}")),
        }
    }
    b.sim.set_contact(st.stiff_contact, st.contact_model.code());
    // SAFETY: Every caller passes a `cancel` flag that strictly outlives `b.sim`'s use
    // (or `None`). `run_case_impl` also calls `b.sim.clear_cancel()` before returning, and
    // `Sim::drop` nulls the C++ cancel pointer unconditionally.
    unsafe { b.sim.set_cancel_raw(cancel) };
    log(format!(
        "settings: integrator {}, linear solver {}, up to {} iterations, tolerance {:e}, contact model {}{}",
        integrator.name(),
        solver.name(),
        st.max_iters,
        st.tol,
        st.contact_model.name(),
        if st.stiff_contact { " (stiff contact Jacobians)" } else { "" }
    ));
    if project.components.iter().any(|c| c.kind == "vehicle_tracked")
        && matches!(
            solver,
            crate::model::LinearSolver::BarzilaiBorwein
                | crate::model::LinearSolver::Apgd
                | crate::model::LinearSolver::Psor
        )
    {
        log("tracked vehicle: the iterations of the VI solver are capped at 150 per step (the solver-diagnostics channels report the iterations actually used)".into());
    }
}

/// [`run_case_logged`] that also hands the partial results of a transient run (the samples so far) and of
/// a frequency response (the frequencies so far) to `sink` while the case runs.
pub fn run_case_live(
    project: &Project,
    case: usize,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    live: &mut dyn FnMut(&str),
    sink: Option<&mut dyn FnMut(LiveMsg)>,
) -> CaseResult {
    run_case_with_mode(project, case, EvalMode::Full, cancel, progress, live, sink)
}

/// Runs one case with an explicit [`EvalMode`] controlling whether heavy visualization artifacts are
/// recorded (`EvalMode::Full`) or skipped (`EvalMode::KpiOnly`).
pub fn run_case_with_mode(
    project: &Project,
    case: usize,
    mode: EvalMode,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    live: &mut dyn FnMut(&str),
    sink: Option<&mut dyn FnMut(LiveMsg)>,
) -> CaseResult {
    run_case_impl(project, case, mode, None, true, false, false, cancel, progress, live, sink)
}

/// Like [`run_case_with_mode`], additionally restricting transient `EvalMode::KpiOnly` channel
/// recording to the channel queries in `selected_channels` when safe.
pub fn run_case_with_selected_channels(
    project: &Project,
    case: usize,
    mode: EvalMode,
    selected_channels: Option<&[String]>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    live: &mut dyn FnMut(&str),
    sink: Option<&mut dyn FnMut(LiveMsg)>,
) -> CaseResult {
    run_case_impl(project, case, mode, selected_channels, true, false, false, cancel, progress, live, sink)
}

/// Checks one recorded sample `(t, values)` for any non-finite (`NaN`/`Inf`) time or channel value.
fn latest_non_finite_sample(t: f64, values: &[f64], channels: &[ChannelMeta]) -> Option<(f64, String)> {
    if !t.is_finite() {
        return Some((t, "time".into()));
    }
    for (ch, &v) in channels.iter().zip(values.iter()) {
        if !v.is_finite() {
            return Some((t, format!("{} | {}", ch.comp, ch.name)));
        }
    }
    None
}

/// Scans all recorded samples of `res` for the first non-finite (`NaN`/`Inf`) time or channel value.
fn first_non_finite_channel(res: &CaseResult) -> Option<(f64, String)> {
    let time = res.time_cow();
    for &t in time.iter() {
        if !t.is_finite() {
            return Some((t, "time".into()));
        }
    }
    for (idx, ch) in res.channels.iter().enumerate() {
        let series = res.channel_cow(idx);
        for (i, &v) in series.iter().enumerate() {
            if !v.is_finite() {
                let t = time.get(i).copied().unwrap_or(0.0);
                return Some((t, format!("{} | {}", ch.comp, ch.name)));
            }
        }
    }
    None
}

/// Formats a clear divergence error message, adding step and stability-limit context for explicit integrators.
fn format_divergence_error(
    ch_name: &str,
    t_bad: f64,
    step_idx: Option<usize>,
    dt: f64,
    integrator: crate::model::Integrator,
    log_lines: &[String],
) -> String {
    let where_s = match step_idx {
        Some(k) => format!("at t = {t_bad:.6} s, step {k}"),
        None => format!("at t = {t_bad:.6} s"),
    };
    let explicit = (4..=6).contains(&integrator.code());
    if explicit {
        let limit_note = log_lines
            .iter()
            .find(|l| l.contains("explicit stability limit"))
            .map(|l| l.split_once("] ").map(|(_, b)| b).unwrap_or(l.as_str()))
            .map(|s| format!(" ({s})"))
            .unwrap_or_default();
        format!(
            "simulation diverged (non-finite state in '{ch_name}' {where_s}); step dt = {} s with explicit integrator {} may exceed the explicit stability limit{limit_note}",
            crate::model::fmt_num(dt),
            integrator.name(),
        )
    } else {
        format!(
            "simulation diverged (non-finite state in '{ch_name}' {where_s}); reduce dt or check stiffness/constraints"
        )
    }
}

/// An explicit run whose state has blown up reports a singular matrix (the state-dependent mass matrices are NaN):
/// say so, instead of leaving the hint at a missing support.
fn explicit_divergence_hint(e: String, explicit: bool) -> String {
    if explicit && e.contains("motions the constraints and supports leave free") {
        format!(
            "the state probably diverged (step too large for the explicit integrator, or stiffness-proportional damping β > 0), not a missing support: {e}"
        )
    } else {
        e
    }
}

/// Declarative dispatch entry for standalone physics domains that execute without assembling a Chrono system.
struct StandaloneSolver {
    matches: fn(&Project) -> bool,
    banner: &'static str,
    run: fn(
        &Project,
        usize,
        &mut CaseResult,
        &AtomicBool,
        &mut dyn FnMut(f32),
        bool,
        &mut Logger<'_>,
    ) -> Result<(), String>,
}

const STANDALONE_SOLVERS: &[StandaloneSolver] = &[
    // 2D finite-element PDE fields (pde_field_2d): standalone or wired to parts/BCs on the model map
    StandaloneSolver {
        matches: crate::pde::field2d::pde_only,
        banner: "2D finite-element PDE fields (Lagrange P1 / P2) …",
        run: |project, case, res, cancel, progress, _, lg| {
            res.pde_fields = crate::pde::field2d::run(project, case, res, cancel, progress, &mut |s| lg.say(s))?;
            Ok(())
        },
    },
    // 2D incompressible finite-volume flow (fvm_flow_2d): standalone or wired to cfd_domain/thermal BCs
    StandaloneSolver {
        matches: crate::pde::fvm::model::fvm_only,
        banner: "2D incompressible flow (finite volume, SIMPLEC / PISO) …",
        run: |project, case, res, cancel, progress, _, lg| {
            crate::pde::fvm::model::run(project, case, res, cancel, progress, &mut |s| lg.say(s))
        },
    },
    // two-fluid (Euler-Euler) finite-volume flow with wall boiling (fvm_twofluid_2d)
    StandaloneSolver {
        matches: crate::pde::fvm::twofluid_model::only,
        banner: "two-phase flow (Euler-Euler finite volume) …",
        run: |project, case, res, cancel, progress, _, lg| {
            crate::pde::fvm::twofluid_model::run(project, case, res, cancel, progress, &mut |s| lg.say(s))
        },
    },
    // small-strain solid toolkit (solid_*): standalone or wired to FE parts & BCs on the model map
    StandaloneSolver {
        matches: crate::pde::solid::model::solid_only,
        banner: "2D / RVE solid structural toolkit (contact, fracture, cohesive zone, RVE, draping, cure) …",
        run: |project, case, res, cancel, progress, _, lg| {
            crate::pde::solid::model::run(project, case, res, cancel, progress, &mut |s| lg.say(s))
        },
    },
    // electrochemistry, exhaust aftertreatment & DAC studies (echem_*): standalone or wired to bus/gas/thermal
    StandaloneSolver {
        matches: crate::electrochem::comps::echem_only,
        banner: "electrochemistry / aftertreatment / DAC studies …",
        run: |project, case, res, cancel, progress, _, lg| {
            crate::electrochem::comps::run(project, case, res, cancel, progress, &mut |s| lg.say(s))
        },
    },
    // liquid-metal MHD blanket duct & academic point kinetics (mhd_blanket_duct, th_point_kinetics)
    StandaloneSolver {
        matches: crate::mhd::comps::mhd_only,
        banner: "MHD duct & point-kinetics / thermosyphon studies …",
        run: |project, case, res, cancel, progress, _, lg| {
            crate::mhd::comps::run(project, case, res, cancel, progress, &mut |s| lg.say(s))
        },
    },
    // Topology optimization studies (topopt_simp_2d, topopt_solid_adv, topopt_implicit_housing,
    // topopt_fluid_cht, topopt_ipm_motor, topopt_wave) wired to physics parts/domains on the model map.
    StandaloneSolver {
        matches: crate::validate::analysis_map::is_topopt_only,
        banner: "topology optimization studies (from connected model map) …",
        run: run_topopt_components,
    },
    // 2D RF waveguide standalone study (rf_waveguide_2d without topopt_wave): no Chrono system needed
    StandaloneSolver {
        matches: crate::pde::rf_topopt_comps::rf_topopt_only,
        banner: "RF waveguide studies …",
        run: |project, case, res, cancel, progress, _, lg| {
            crate::pde::rf_topopt_comps::run(project, case, res, cancel, progress, &mut |s| lg.say(s))
        },
    },
    // RF & microwave electromagnetics standalone studies (rf_cavity_3d, rf_fdtd_3d, rf_em_2d, rf_antenna, rf_tline, rf_microwave_heating)
    StandaloneSolver {
        matches: crate::rf::rf_only,
        banner: "RF & microwave electromagnetics studies …",
        run: |project, case, res, cancel, progress, _, lg| {
            crate::rf::run(project, case, res, cancel, progress, &mut |s| lg.say(s))
        },
    },
    // soft pneumatic cavity & superelastic Nitinol stent studies (soft_*): no Chrono system needed
    StandaloneSolver {
        matches: crate::soft::cavity_link::soft_only,
        banner: "soft pneumatic cavity & superelastic Nitinol stent studies …",
        run: |project, case, res, cancel, progress, _, lg| {
            crate::soft::cavity_link::run(project, case, res, cancel, progress, &mut |s| lg.say(s))
        },
    },
    // additive manufacturing & 3D welding (weld_process, am_lpbf, am_quench, standalone heat_source_moving)
    StandaloneSolver {
        matches: crate::am::am_only,
        banner: "additive manufacturing & 3D welding thermomechanics …",
        run: |project, case, res, cancel, progress, _, lg| {
            crate::am::run_am_components(project, case, res, cancel, progress, &mut |s| lg.say(s))
        },
    },
    // chemistry studies (chem_*): Cantera sweeps and reactors, no Chrono system needed
    StandaloneSolver {
        matches: chem_only,
        banner: "chemistry studies (Cantera thermodynamics, equilibrium, transport, kinetics) …",
        run: |project, case, res, cancel, progress, _, lg| {
            if crate::gas::cantera::available() {
                lg.say(format!(
                    "Cantera {} with the mechanism data in {}",
                    crate::gas::cantera::version(),
                    crate::gas::cantera::data_dir()
                ));
            } else {
                lg.say("Cantera is not linked: only the built-in thermodynamics are available".into());
            }
            crate::chem::run(project, case, res, cancel, progress, &mut |s| lg.say(s))
        },
    },
    StandaloneSolver {
        matches: crate::acoustics1d::is_standalone,
        banner: "duct acoustics / Rayleigh radiation (analytic, no Chrono system) …",
        run: |project, case, res, cancel, _, _, lg| {
            crate::acoustics1d::link::run(project, case, res, cancel, &mut |s| lg.say(s))
        },
    },
    StandaloneSolver {
        matches: |p| p.study.kind == StudyKind::DcSweep,
        banner: "",
        run: |project, case, res, cancel, progress, kpi_only, lg| {
            crate::circuit::link::run_dc_sweep(project, case, res, cancel, progress, kpi_only, &mut |s| lg.say(s))
        },
    },
];

/// Records error status, finalizes physics audit, wall time, and logs for a standalone solver run.
fn finish_standalone_case(
    project: &Project,
    res: &mut CaseResult,
    t0: Instant,
    lg: &mut Logger<'_>,
    outcome: Result<(), String>,
    compute_cad_kpis: bool,
    kpi_only: bool,
) {
    if let Err(e) = outcome {
        lg.say(if e == STOPPED { format!("run {STOPPED}") } else { format!("error: {e}") });
        res.error = Some(e);
    }
    finalize_audit(project, res, lg, compute_cad_kpis, kpi_only);
    let wall = t0.elapsed().as_secs_f64();
    res.wall_time = wall;
    if res.kind == StudyKind::Transient {
        if res.solver_wall_time.is_none() {
            res.solver_wall_time = Some(wall);
        }
        if res.simulated_time.is_none() && res.time.len() >= 2 {
            let span = res.time.last().unwrap() - res.time[0];
            if span > 0.0 {
                res.simulated_time = Some(span);
            }
        }
    }
    lg.say(match &res.error {
        Some(e) if e == STOPPED => format!("stopped after {:.2} s", res.wall_time),
        Some(_) => format!("failed after {:.2} s", res.wall_time),
        None => format!("finished in {:.2} s", res.wall_time),
    });
    res.log = std::mem::take(&mut lg.lines);
}

fn chem_only(p: &Project) -> bool {
    if !p.components.iter().any(|c| crate::chem::is_chem(&c.kind)) {
        return false;
    }
    if crate::topopt::map_extract::has_any_topopt_comp(p) {
        return false;
    }
    let has_chem_reactor_heat = p.components.iter().any(|c| {
        c.kind == "chem_reactor"
            && p.connections
                .iter()
                .any(|k| (k.a.comp == c.id && k.a.interface == "heat") || (k.b.comp == c.id && k.b.interface == "heat"))
    });
    p.components.iter().all(|c| {
        crate::chem::is_chem(&c.kind)
            || (has_chem_reactor_heat && crate::thermal_net::is_thermal(&c.kind))
            || crate::validate::analysis_map::is_passive_map_companion(&c.kind)
            || (matches!(c.kind.as_str(), "gas_ambient" | "gas_volume" | "gas_combustor" | "gas_source")
                && p.connections.iter().any(|con| {
                    let other = if con.a.comp == c.id {
                        Some(con.b.comp)
                    } else if con.b.comp == c.id {
                        Some(con.a.comp)
                    } else {
                        None
                    };
                    other.is_some_and(|oid| p.comp(oid).is_some_and(|oc| crate::chem::is_chem(&oc.kind)))
                }))
            || crate::validate::analysis_map::is_dedicated_family_only(
                &Project {
                    components: p
                        .components
                        .iter()
                        .filter(|x| x.id == c.id || crate::chem::is_chem(&x.kind))
                        .cloned()
                        .collect(),
                    connections: p.connections.clone(),
                    ..Default::default()
                },
                crate::chem::is_chem,
            )
    })
}

#[allow(clippy::too_many_arguments)]
fn run_topopt_components(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    _kpi_only: bool,
    lg: &mut Logger<'_>,
) -> Result<(), String> {
    let prog_cell = std::cell::RefCell::new(progress);
    let has_simp = project.components.iter().any(|c| c.kind == crate::pde::rf_topopt_comps::TOPOPT_SIMP_2D);
    let has_platform = crate::topopt::comps::has_topopt_comp(project);
    if has_simp {
        let mut cb = |f: f32| (prog_cell.borrow_mut())(f);
        crate::pde::rf_topopt_comps::run_topopt_only(project, case, res, cancel, &mut cb, &mut |s| lg.say(s))?;
    }
    if has_platform {
        let prog_fn = |f: f64, _msg: &str| (prog_cell.borrow_mut())(f as f32);
        crate::topopt::comps::run(project, case, res, cancel, Some(&prog_fn), &mut |s| lg.say(s.to_string()))?;
    }
    Ok(())
}

/// Merges a companion standalone solver's `CaseResult` into `dst` without overwriting existing
/// channels, time grids, curves, spectra, fields, visuals, CFD data, or PDE fields.
fn merge_case_result(dst: &mut CaseResult, mut src: CaseResult) {
    if dst.time.is_empty() && !src.time.is_empty() {
        dst.time = std::mem::take(&mut src.time);
        dst.channels = std::mem::take(&mut src.channels);
        dst.data = std::mem::take(&mut src.data);
    } else if !src.channels.is_empty() {
        let src_len = src.time.len();
        let dst_len = dst.time.len();
        if src_len == dst_len && src_len > 0 {
            let mut src_data = std::mem::take(&mut src.data);
            for (k, ch) in std::mem::take(&mut src.channels).into_iter().enumerate() {
                if !dst.channels.iter().any(|e| e.comp == ch.comp && e.name == ch.name) {
                    let col = if k < src_data.len() { std::mem::take(&mut src_data[k]) } else { vec![] };
                    dst.channels.push(ch);
                    dst.data.push(col);
                }
            }
        } else if src_len >= 2 {
            // Preserve the companion solver's native x axis as Curves instead of corrupting dst.time.
            let x_vals = std::mem::take(&mut src.time);
            let src_data = std::mem::take(&mut src.data);
            for (k, ch) in std::mem::take(&mut src.channels).into_iter().enumerate() {
                if let Some(y_vals) = src_data.get(k)
                    && y_vals.len() == x_vals.len()
                    && !dst.curves.iter().any(|c| c.comp == ch.comp && c.name == ch.name)
                {
                    dst.curves.push(crate::result::Curve {
                        comp: ch.comp,
                        name: ch.name,
                        x_name: "t / step".into(),
                        x_unit: "s".into(),
                        unit: ch.unit,
                        x: x_vals.clone(),
                        y: y_vals.clone(),
                        log_x: false,
                        log_y: false,
                        domain: crate::result::CurveDomain::Other,
                    });
                }
            }
        } else if src_len == 1 {
            let src_data = std::mem::take(&mut src.data);
            for (k, ch) in std::mem::take(&mut src.channels).into_iter().enumerate() {
                if let Some(y_vals) = src_data.get(k)
                    && let Some(&val) = y_vals.first()
                {
                    if !dst.metrics.iter().any(|m| m.0 == ch.comp && m.1 == ch.name) {
                        dst.metrics.push((ch.comp.clone(), ch.name.clone(), val, ch.unit.clone()));
                    }
                    if dst_len > 0 && !dst.channels.iter().any(|e| e.comp == ch.comp && e.name == ch.name) {
                        dst.channels.push(ch);
                        dst.data.push(vec![val; dst_len]);
                    }
                }
            }
        }
    }
    dst.curves.append(&mut src.curves);
    dst.spectra.append(&mut src.spectra);
    dst.fields.append(&mut src.fields);
    dst.pde_fields.append(&mut src.pde_fields);
    dst.pathways.append(&mut src.pathways);
    if dst.frames.is_empty() && !src.frames.is_empty() {
        dst.frames = src.frames;
        dst.visuals.append(&mut src.visuals);
    } else if src.frames.is_empty() {
        dst.visuals.append(&mut src.visuals);
    }
    dst.modes.append(&mut src.modes);
    dst.harmonics.append(&mut src.harmonics);
    dst.stress_tensors.append(&mut src.stress_tensors);
    dst.fe_volumes.append(&mut src.fe_volumes);
    dst.fatigue_maps.append(&mut src.fatigue_maps);
    for m in src.metrics {
        if !dst.metrics.iter().any(|e| e.0 == m.0 && e.1 == m.1) {
            dst.metrics.push(m);
        }
    }
    match (&mut dst.cfd, src.cfd) {
        (None, sc @ Some(_)) => dst.cfd = sc,
        (Some(dc), Some(mut sc)) => dc.domains.append(&mut sc.domains),
        (_, None) => {}
    }
    if dst.topopt.is_none() {
        dst.topopt = src.topopt;
    }
    if dst.error.is_none() {
        dst.error = src.error;
    }
}

/// Runs any coexisting standalone family components that were not executed by the main solver
/// (because the project also contains active Chrono/circuit/thermal/fluid/magnetic/WBM physics)
/// and merges their outputs into `res` without overwriting existing data.
#[allow(clippy::too_many_arguments)]
fn run_companion_standalones(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    ran_am: bool,
    ran_ducts: bool,
    lg: &mut Logger<'_>,
) {
    if res.error.is_some() || cancel.load(Ordering::Relaxed) {
        return;
    }
    type CompanionFn =
        fn(&Project, usize, &mut CaseResult, &AtomicBool, &mut dyn FnMut(f32), &mut Logger<'_>) -> Result<(), String>;
    let mut jobs: Vec<(&'static str, bool, CompanionFn)> = vec![
        (
            "pde_field_2d",
            crate::pde::field2d::has_pde(project),
            |p, c, r, cancel, prog, lg| {
                r.pde_fields = crate::pde::field2d::run(p, c, r, cancel, prog, &mut |s| lg.say(s))?;
                Ok(())
            },
        ),
        (
            "fvm_flow_2d",
            crate::pde::fvm::model::has_fvm(project),
            |p, c, r, cancel, prog, lg| crate::pde::fvm::model::run(p, c, r, cancel, prog, &mut |s| lg.say(s)),
        ),
        (
            "fvm_twofluid_2d",
            project.components.iter().any(|c| crate::pde::fvm::twofluid_model::is_twofluid(&c.kind)),
            |p, c, r, cancel, prog, lg| {
                crate::pde::fvm::twofluid_model::run(p, c, r, cancel, prog, &mut |s| lg.say(s))
            },
        ),
        (
            "solid_*",
            crate::pde::solid::model::has_solid(project),
            |p, c, r, cancel, prog, lg| crate::pde::solid::model::run(p, c, r, cancel, prog, &mut |s| lg.say(s)),
        ),
        (
            "echem_*",
            project.components.iter().any(|c| {
                crate::electrochem::comps::is_echem(&c.kind) && !crate::electrochem::comps::is_live_echem(project, c)
            }),
            |p, c, r, cancel, prog, lg| {
                crate::electrochem::comps::run(p, c, r, cancel, prog, &mut |s| lg.say(s))
            },
        ),
        (
            "mhd_*",
            crate::mhd::comps::has_mhd(project),
            |p, c, r, cancel, prog, lg| crate::mhd::comps::run(p, c, r, cancel, prog, &mut |s| lg.say(s)),
        ),
        (
            "topopt_*",
            crate::topopt::map_extract::has_any_topopt_comp(project),
            |p, c, r, cancel, prog, lg| run_topopt_components(p, c, r, cancel, prog, false, lg),
        ),
        (
            "rf_waveguide_2d",
            project.components.iter().any(|c| c.kind == crate::pde::rf_topopt_comps::RF_WAVEGUIDE_2D),
            |p, c, r, cancel, prog, lg| {
                crate::pde::rf_topopt_comps::run(p, c, r, cancel, prog, &mut |s| lg.say(s))
            },
        ),
        (
            "rf_*",
            crate::rf::has_rf(project),
            |p, c, r, cancel, prog, lg| {
                crate::rf::run(p, c, r, cancel, prog, &mut |s| lg.say(s))
            },
        ),
        (
            "soft_*",
            project.components.iter().any(|c| crate::soft::cavity_link::is_soft(&c.kind)),
            |p, c, r, cancel, prog, lg| crate::soft::cavity_link::run(p, c, r, cancel, prog, &mut |s| lg.say(s)),
        ),
        (
            "chem_*",
            crate::chem::has_chem(project),
            |p, c, r, cancel, prog, lg| crate::chem::run(p, c, r, cancel, prog, &mut |s| lg.say(s)),
        ),
    ];
    if !ran_am && crate::am::has_standalone_am(project) {
        jobs.push((
            "am_* / weld_process",
            true,
            |p, c, r, cancel, prog, lg| {
                crate::am::run_standalone_am_components(p, c, r, cancel, prog, &mut |s| lg.say(s))
            },
        ));
    }
    if !ran_ducts && project.components.iter().any(|c| crate::acoustics1d::is_duct(&c.kind)) {
        jobs.push((
            "duct_*",
            true,
            |p, c, r, cancel, _prog, lg| crate::acoustics1d::link::run(p, c, r, cancel, &mut |s| lg.say(s)),
        ));
    }
    for (label, needed, func) in jobs {
        if !needed || cancel.load(Ordering::Relaxed) {
            continue;
        }
        lg.say(format!("companion standalone pass ({label}) …"));
        let mut sub = empty_result(project, case);
        let mut noprog = |_f: f32| {};
        match func(project, case, &mut sub, cancel, &mut noprog, lg) {
            Ok(()) => merge_case_result(res, sub),
            Err(e) if e == STOPPED => {
                lg.say(format!("companion solver ({label}) {STOPPED}"));
                return;
            }
            Err(e) => {
                lg.say(format!("warning: companion solver ({label}) failed: {e}"));
            }
        }
    }
}

/// Dispatches `project` to a matching standalone solver in [`STANDALONE_SOLVERS`], returning `true` if handled.
#[allow(clippy::too_many_arguments)]
fn try_run_standalone(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    t0: Instant,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    kpi_only: bool,
    compute_cad_kpis: bool,
    lg: &mut Logger<'_>,
) -> bool {
    for solver in STANDALONE_SOLVERS {
        if (solver.matches)(project) {
            if !solver.banner.is_empty() {
                lg.say(solver.banner.into());
            }
            let outcome = (solver.run)(project, case, res, cancel, progress, kpi_only, lg);
            finish_standalone_case(project, res, t0, lg, outcome, compute_cad_kpis, kpi_only);
            return true;
        }
    }
    let mut reg_lines = Vec::new();
    if let Some(outcome) = crate::domain_registry::try_run_standalone(project, case, cancel, progress, &mut |s| {
        reg_lines.push(s.to_string());
    }) {
        for line in reg_lines {
            lg.say(line);
        }
        match outcome {
            Ok(new_res) => {
                *res = new_res;
                finish_standalone_case(project, res, t0, lg, Ok(()), compute_cad_kpis, kpi_only);
            }
            Err(err) => {
                finish_standalone_case(project, res, t0, lg, Err(err), compute_cad_kpis, kpi_only);
            }
        }
        return true;
    }
    false
}

thread_local! {
    static IN_RUN_CASES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct InRunCasesGuard(bool);

impl InRunCasesGuard {
    fn enter() -> Self {
        let prev = IN_RUN_CASES.with(|c| {
            let old = c.get();
            c.set(true);
            old
        });
        Self(prev)
    }
}

impl Drop for InRunCasesGuard {
    fn drop(&mut self) {
        IN_RUN_CASES.with(|c| c.set(self.0));
    }
}

fn emit_preflight_warnings(project: &Project, cases: &[usize], log: &mut dyn FnMut(String)) {
    let assessment = crate::preflight::assess_run(project, cases, 1);
    let tag = match assessment.severity {
        crate::preflight::PreflightSeverity::HighRisk => "HIGH RISK",
        crate::preflight::PreflightSeverity::Caution => "caution",
        crate::preflight::PreflightSeverity::Ok => return,
    };
    log(format!("preflight ({tag}): {}", assessment.summary));
    for w in &assessment.warnings {
        if w.mitigation.is_empty() {
            log(format!("warning: preflight: {} — {}", w.title, w.detail));
        } else {
            log(format!("warning: preflight: {} — {} ({})", w.title, w.detail, w.mitigation));
        }
    }
}

/// Records one output frame (channels, 3D snapshot, domain viz frames, energies, analysis tracks).
#[allow(clippy::too_many_arguments)]
fn record_transient_frame(
    b_cur: &mut Built,
    t: f64,
    kpi_only: bool,
    store_stress_tensor: Option<bool>,
    selected_ch: Option<&[usize]>,
    has_analysis: bool,
    sample_buf: &mut Vec<f64>,
    transient_sink: &mut crate::result_store::SpillingResultSink,
    spill_logged: &mut bool,
    sink_err: &mut Option<String>,
    mut live_buf: Option<&mut LiveBuffer>,
    res: &mut CaseResult,
    crec: &mut Option<crate::circuit::viz::Recorder>,
    cmag: &mut Option<crate::circuit::link::CircuitMagRecorder>,
    energy: &mut Vec<[f64; 4]>,
    hist: &mut HashMap<i32, BodyHistory>,
    flex: &mut HashMap<u32, FlexTrack>,
    lg: &mut Logger<'_>,
) {
    let t_out = Instant::now();
    b_cur.flush_deferred_outputs();
    record_sample_into(b_cur, sample_buf, selected_ch);
    if let Err(e) = transient_sink.push_sample(t, sample_buf)
        && sink_err.is_none()
    {
        *sink_err = Some(format!("result spill write failed: {e}"));
    }
    if let Some(lb) = live_buf.as_deref_mut() {
        lb.push_sample(t, sample_buf);
    }
    if !kpi_only {
        let (snap, mut tensors) = snapshot_with_stress_tensors(b_cur, t, store_stress_tensor);
        res.stress_tensors.append(&mut tensors);
        if let Some(lb) = live_buf.as_deref_mut() {
            let shared = Arc::new(snap);
            if let Err(e) = transient_sink.push_frame_arc(Arc::clone(&shared))
                && sink_err.is_none()
            {
                *sink_err = Some(format!("result spill write failed: {e}"));
            }
            lb.push_frame(shared);
        } else if let Err(e) = transient_sink.push_frame(snap)
            && sink_err.is_none()
        {
            *sink_err = Some(format!("result spill write failed: {e}"));
        }
        if let Some(g) = b_cur.gas_mut() {
            let mut ff = g.net.flow_frame();
            ff.t = t;
            let ff_bytes = crate::result_store::approx_flow_frame_bytes(&ff);
            if let Some(lb) = live_buf.as_deref_mut() {
                lb.push_flow_frame(ff.clone());
            }
            res.flow_frames.push(ff);
            if let Err(e) = transient_sink.add_external_bytes(ff_bytes)
                && sink_err.is_none()
            {
                *sink_err = Some(format!("result spill write failed: {e}"));
            }
            g.record_fields(t);
        }
        if let Some(m) = b_cur.mag_mut() {
            m.collect_viz_frame(t);
        }
        if let (Some(rec), Some(rt)) = (crec.as_mut(), b_cur.circuit()) {
            rec.sample_at(rt, Some(t));
        }
        if let (Some(cm), Some(rt)) = (cmag.as_mut(), b_cur.circuit()) {
            cm.sample(rt, t, None);
        }
    }
    energy.push(b_cur.sim.energy());
    if !*spill_logged && transient_sink.is_spilled() {
        *spill_logged = true;
        lg.say(format!(
            "result footprint exceeded {} budget; streaming frames and channels to temporary HDF5 on disk (override with OMP_RESULT_SPILL_MB)",
            crate::preflight::format_bytes(transient_sink.threshold_bytes())
        ));
    }
    if has_analysis {
        sample_bodies(b_cur, hist, t);
        sample_flex(b_cur, flex, t);
    }
    b_cur.sim.domain_timers_mut().output += t_out.elapsed().as_secs_f64();
}

fn sample_bodies(b: &mut Built, hist: &mut HashMap<i32, BodyHistory>, t: f64) {
    for (id, h) in hist.iter_mut() {
        let s = b.sim.body_get(*id);
        h.time.push(t);
        h.state.push([s[7], s[8], s[9], s[10], s[11], s[12]]);
    }
}

fn sample_flex(b: &mut Built, flex: &mut HashMap<u32, FlexTrack>, t: f64) {
    if flex.is_empty() {
        return;
    }
    let mut lo = i32::MAX;
    let mut hi = -1i32;
    for f in flex.values() {
        for &id in &f.ids {
            if id >= 0 {
                lo = lo.min(id);
                hi = hi.max(id);
            }
        }
    }
    let all_pos = if hi >= lo { b.sim.nodes_pos(lo, (hi - lo + 1) as usize) } else { Vec::new() };
    for f in flex.values_mut() {
        f.time.push(t);
        let mut pts = Vec::with_capacity(f.ids.len());
        for &id in &f.ids {
            if id >= lo && id <= hi {
                let k = (id - lo) as usize;
                pts.push([all_pos[3 * k], all_pos[3 * k + 1], all_pos[3 * k + 2]]);
            } else {
                pts.push([0.0; 3]);
            }
        }
        f.pos.push(pts);
    }
}

/// Shared post-step epilogue for both adaptive and fixed macro-step transient loops:
/// flushes solver logs/stats, samples audio, logs periodic progress ticks, records macro frames,
/// emits live-stream updates, and checks periodic steady-state early stop.
/// Returns `true` when periodic steady state has been reached, divergence occurs, or spill fails.
#[allow(clippy::too_many_arguments)]
fn transient_post_step(
    b: &mut Built,
    step_idx: usize,
    tick_total: Option<usize>,
    audio_idx: usize,
    frac: f64,
    prog_frac: f32,
    t_now: f64,
    t_step: Instant,
    chrono_frac: f32,
    record_macro: bool,
    advance_next_out: bool,
    cycle_crossed: bool,
    mut recorded_any: bool,
    out_dt: f64,
    out_tol: f64,
    next_out_t: &mut f64,
    kpi_only: bool,
    store_stress_tensor: Option<bool>,
    selected_ch: Option<&[usize]>,
    has_analysis: bool,
    sample_buf: &mut Vec<f64>,
    transient_sink: &mut crate::result_store::SpillingResultSink,
    spill_logged: &mut bool,
    sink_err: &mut Option<String>,
    live_buf: &mut Option<LiveBuffer>,
    mag_live_init: &mut bool,
    mag_live_cursors: &mut [Vec<usize>; 4],
    last_emit: &mut Instant,
    res: &mut CaseResult,
    crec: &mut Option<crate::circuit::viz::Recorder>,
    cmag: &mut Option<crate::circuit::link::CircuitMagRecorder>,
    energy: &mut Vec<[f64; 4]>,
    hist: &mut HashMap<i32, BodyHistory>,
    flex: &mut HashMap<u32, FlexTrack>,
    rec: &mut Option<crate::audio::Recorder>,
    slog: &mut SolverLog,
    tick: &mut Tick,
    perf_mon: &mut PerfMonitor,
    periodic: &mut Option<PeriodicTracker>,
    lg: &mut Logger<'_>,
    progress: &mut dyn FnMut(f32),
    emit: &mut dyn FnMut(LiveMsg),
) -> bool {
    for l in std::mem::take(&mut b.log) {
        lg.say(l);
    }
    slog.add(b.sim.chrono_solver_stats());
    if let Some(rec) = rec.as_mut() {
        let t_out = Instant::now();
        if rec.needs_step_outputs(audio_idx, t_now) {
            b.flush_deferred_outputs();
        }
        rec.sample(b, audio_idx);
        b.sim.domain_timers_mut().output += t_out.elapsed().as_secs_f64();
    }
    if tick.due(frac) {
        let perf = perf_mon.format_interval(step_idx, b);
        match tick_total {
            Some(total) => lg.say(format!(
                "t = {:.4} s, step {step_idx}/{total} ({:.0} %){} — {perf}",
                t_now,
                100.0 * frac,
                eta(t_step, frac),
            )),
            None => lg.say(format!(
                "t = {:.4} s, step {step_idx} ({:.0} %){} — {perf}",
                t_now,
                100.0 * frac,
                eta(t_step, frac),
            )),
        }
    }
    if record_macro {
        record_transient_frame(
            b,
            t_now,
            kpi_only,
            store_stress_tensor,
            selected_ch,
            has_analysis,
            sample_buf,
            transient_sink,
            spill_logged,
            sink_err,
            live_buf.as_mut(),
            res,
            crec,
            cmag,
            energy,
            hist,
            flex,
            lg,
        );
        if advance_next_out {
            while *next_out_t <= t_now + out_tol {
                *next_out_t += out_dt;
            }
        }
        if let Some(pt) = periodic.as_mut() {
            pt.observe_slice(sample_buf);
        }
        recorded_any = true;
    }
    if let Some(err) = sink_err.as_ref() {
        lg.say(format!("error: {err}"));
        res.error = Some(err.clone());
        return true;
    }
    if recorded_any {
        progress(prog_frac);
        if let Some(lb) = live_buf.as_mut()
            && !lb.is_empty()
            && last_emit.elapsed().as_secs_f64() >= LIVE_EVERY
        {
            let mut upd = lb.take_update();
            if !kpi_only {
                let (lmv, lmv3, is_delta) = b
                    .mag()
                    .map(|m| m.live_viz_delta(mag_live_init, mag_live_cursors))
                    .unwrap_or((None, None, false));
                let cm_live = cmag.as_ref().zip(b.circuit()).and_then(|(cm, rt)| cm.snapshot_latest(rt, t_now));
                upd.mag = crate::mag::viz::merge_mag_viz(lmv, cm_live);
                upd.mag_3d = lmv3;
                upd.mag_incremental = is_delta;
            }
            emit(LiveMsg::Update(upd));
            *last_emit = Instant::now();
        }
        if let Some(pt) = periodic.as_mut()
            && cycle_crossed
            && let Some((cycles, rel)) = pt.finish_cycle(t_now)
        {
            lg.say(format!("periodic steady state reached after {cycles} cycles (max rel Δ = {rel:.3e})"));
            res.metrics.push(("Study".into(), "periodic steady state".into(), cycles as f64, "cycles".into()));
            res.metrics.push(("Study".into(), "periodic steady state residual".into(), rel, "-".into()));
            progress(chrono_frac);
            return true;
        }
        if let Some((t_bad, ch_name)) = latest_non_finite_sample(t_now, sample_buf, &res.channels) {
            let msg =
                format!("simulation diverged (non-finite state in '{ch_name}' at t = {t_bad:.6} s, step {step_idx})");
            lg.say(format!("error: {msg}"));
            res.error = Some(msg);
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn run_case_impl(
    project: &Project,
    case: usize,
    mode: EvalMode,
    selected_channels: Option<&[String]>,
    compute_cad_kpis: bool,
    skip_validate: bool,
    already_flat: bool,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    live: &mut dyn FnMut(&str),
    mut sink: Option<&mut dyn FnMut(LiveMsg)>,
) -> CaseResult {
    if !already_flat {
        // subassemblies: the run works on the flat model (components inside instances are named by their path)
        match crate::subassembly::flatten_for_run_case(project, case) {
            Ok(Some(flat)) => {
                return run_case_impl(
                    &flat,
                    case,
                    mode,
                    selected_channels,
                    compute_cad_kpis,
                    skip_validate,
                    true,
                    cancel,
                    progress,
                    live,
                    sink,
                );
            }
            Ok(None) => {}
            Err(e) => {
                let mut res = empty_result(project, case);
                res.error = Some(format!("the model is not valid:\n  • subassembly: {e}"));
                return res;
            }
        }
    }
    let kpi_only = mode == EvalMode::KpiOnly;
    let effective_cad_kpis = compute_cad_kpis || !kpi_only;
    let live_on = sink.is_some();
    let mut emit = |m: LiveMsg| {
        if let Some(s) = sink.as_mut() {
            s(m);
        }
    };
    let t0 = Instant::now();
    let mut lg = Logger { t0, live, lines: vec![] };
    let st = &project.study;
    let mut res = empty_result(project, case);
    if cancel.load(Ordering::Relaxed) {
        lg.say(format!("run {STOPPED}"));
        res.error = Some(STOPPED.to_string());
        res.wall_time = t0.elapsed().as_secs_f64();
        lg.say(format!("stopped after {:.2} s", res.wall_time));
        res.log = std::mem::take(&mut lg.lines);
        return res;
    }
    lg.say(format!(
        "{}: {} study of '{}' started {}",
        res.case_name,
        st.kind.name(),
        project.name,
        build_profile_tag()
    ));
    if !skip_validate {
        lg.say(format!(
            "checking the model ({} components, {} connections) …",
            project.components.len(),
            project.connections.len()
        ));
        let issues = crate::validate::validate(project);
        let errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(project)).collect();
        if !errors.is_empty() {
            res.error = Some(format!("the model is not valid:\n  • {}", errors.join("\n  • ")));
            lg.say(format!("model check failed with {} error(s)", errors.len()));
            res.log = std::mem::take(&mut lg.lines);
            return res;
        }
        let nwarn = issues.iter().filter(|i| !i.error).count();
        lg.say(if nwarn == 0 {
            "model check passed".to_string()
        } else {
            format!("model check passed with {nwarn} warning(s)")
        });
        for w in issues.iter().filter(|i| !i.error) {
            lg.say(format!("warning: {}", w.text(project)));
        }
    }
    if cancel.load(Ordering::Relaxed) {
        lg.say(format!("run {STOPPED}"));
        res.error = Some(STOPPED.to_string());
        res.wall_time = t0.elapsed().as_secs_f64();
        lg.say(format!("stopped after {:.2} s", res.wall_time));
        res.log = std::mem::take(&mut lg.lines);
        return res;
    }
    // resolve any parameterized dropdown (choice) attributes for this case so every downstream solver
    // and helper sees the concrete Value::Choice selected for `case`
    let resolved_choices = project.resolve_choice_params(case);
    let project: &Project = resolved_choices.as_ref();
    // automatic state checkpoint restart when `study.restart_file` is configured
    let restarted_project;
    let project: &Project = if !project.study.restart_file.trim().is_empty() {
        let rpath = std::path::Path::new(project.study.restart_file.trim());
        match load_checkpoint(rpath) {
            Ok(cp) => {
                lg.say(format!(
                    "loaded restart checkpoint '{}' (t = {} s; {} thermal, {} circuit, {} gas, {} shaft states)",
                    rpath.display(),
                    crate::model::fmt_num(cp.time),
                    cp.thermal_temps.len(),
                    cp.circuit_states.len(),
                    cp.gas_states.len(),
                    cp.shaft_speeds.len()
                ));
                let unckpt = uncheckpointed_mech_components(project);
                if !unckpt.is_empty() {
                    lg.say(format!(
                        "warning: restart checkpoint does not store rigid-body or finite-element mechanical states ({}); those components start from their initial configuration",
                        unckpt.join(", ")
                    ));
                }
                restarted_project = apply_checkpoint_to_project(project, &cp);
                &restarted_project
            }
            Err(e) => {
                lg.say(format!("restart checkpoint failed: {e}"));
                res.error = Some(format!("failed to load restart checkpoint '{}': {e}", rpath.display()));
                res.wall_time = t0.elapsed().as_secs_f64();
                res.log = std::mem::take(&mut lg.lines);
                return res;
            }
        }
    } else {
        project
    };
    // Surgical per-case parametric CAD assembly regeneration before assembly/solve.
    let mut synced_project;
    let project: &Project = if !project.assemblies.is_empty() {
        synced_project = project.clone();
        match crate::geom::cad_bridge::sync_assemblies_for_case(&mut synced_project, case) {
            Ok(sync_rep) => {
                if sync_rep.assemblies_synced > 0 {
                    lg.say(format!(
                        "CAD sync: {} assembly(ies), {} geometry(ies), {} component(s) updated, {} interference(s)",
                        sync_rep.assemblies_synced,
                        sync_rep.geometries_updated,
                        sync_rep.components_updated,
                        sync_rep.interference_count,
                    ));
                    for w in &sync_rep.warnings {
                        lg.say(format!("warning: {w}"));
                    }
                    res.metrics.push((
                        "CAD".into(),
                        "interference_count".into(),
                        sync_rep.interference_count as f64,
                        "-".into(),
                    ));
                }
                &synced_project
            }
            Err(e) => {
                lg.say(format!("CAD regeneration failed: {e}"));
                res.error = Some(format!("CAD regeneration failed: {e}"));
                res.wall_time = t0.elapsed().as_secs_f64();
                lg.say(format!("failed after {:.2} s", res.wall_time));
                res.log = std::mem::take(&mut lg.lines);
                return res;
            }
        }
    } else {
        project
    };
    if !kpi_only && !IN_RUN_CASES.with(|c| c.get()) {
        emit_preflight_warnings(project, &[case], &mut |s| lg.say(s));
    }
    let st = &project.study;
    res.field_name = scalar_field_name(project);
    if try_run_standalone(project, case, &mut res, t0, cancel, progress, kpi_only, effective_cad_kpis, &mut lg) {
        return res;
    }
    if assemble::needs_chrono(project) {
        lg.say("assembling the Chrono system (meshing, joints, loads, contacts) …".into());
    } else {
        lg.say("assembling non-mechanical subsystems …".into());
    }
    let t_asm = Instant::now();
    let mut b = match assemble::assemble_with_cancel(project, case, Some(cancel)) {
        Ok(b) => b,
        Err(e) => {
            let stopped = e == STOPPED || cancel.load(Ordering::Relaxed);
            res.wall_time = t0.elapsed().as_secs_f64();
            if stopped {
                lg.say(format!("run {STOPPED}"));
                lg.say(format!("stopped after {:.2} s", res.wall_time));
                res.error = Some(STOPPED.to_string());
            } else {
                lg.say(format!("assembly failed: {e}"));
                lg.say(format!("failed after {:.2} s", res.wall_time));
                res.error = Some(e);
            }
            res.log = std::mem::take(&mut lg.lines);
            return res;
        }
    };
    for l in std::mem::take(&mut b.log) {
        lg.say(l);
    }
    if cancel.load(Ordering::Relaxed) {
        res.wall_time = t0.elapsed().as_secs_f64();
        lg.say(format!("run {STOPPED}"));
        lg.say(format!("stopped after {:.2} s", res.wall_time));
        res.error = Some(STOPPED.to_string());
        res.log = std::mem::take(&mut lg.lines);
        return res;
    }
    // path-follower drivers: the path is lengthened to what the run needs (no model-check warning: this is automatic)
    for c in project.components.iter().filter(|c| c.kind == "vehicle_driver") {
        if let Some((given, need)) = crate::vehicle::path_lengths(project, c)
            && given + 1e-9 < need
        {
            lg.say(format!("{}: the path is {given:.0} m long but the run needs about {need:.0} m (highest target speed, capped at 70 m/s, times the study time, plus 30 m): it is lengthened automatically (longer straight / final run, more laps)", c.name));
        }
    }
    if b.sim.is_inert() {
        lg.say(format!(
            "assembled in {:.2} s: {} output channels, {} visuals (non-mechanical study)",
            t_asm.elapsed().as_secs_f64(),
            b.channels.len(),
            b.visuals.len()
        ));
    } else {
        let n_nodes = b.sim.node_count();
        lg.say(format!(
            "assembled in {:.2} s: {} rigid bodies, {} FE nodes, {} output channels, {} visuals, {} reaction-force vectors",
            t_asm.elapsed().as_secs_f64(),
            b.n_bodies,
            n_nodes,
            b.channels.len(),
            b.visuals.len(),
            b.arrows.len()
        ));
    }
    crate::control::label_units(&mut b, project);
    res.channels = b
        .channels
        .iter()
        .map(|c| ChannelMeta { comp: c.comp.clone(), name: c.name.clone(), unit: c.unit.clone() })
        .collect();
    if !kpi_only {
        res.visuals = b.visuals.clone();
        res.fe_volumes = b.fe_volumes.clone();
        res.arrows = b.arrows.clone();
        res.flow = b.gas().map(|g| g.layout.clone());
    }
    res.vehicles = b.vehicle_viz.clone();
    res.size = b.size;
    res.data = vec![vec![]; b.channels.len()];
    // `cancel` outlives `b` (dropped at the end of this function)
    apply_study_settings(&mut b, project, Some(cancel), &mut |s| lg.say(s));
    let resume_t = RESUME_CLOCK.with(|c| c.get());
    if resume_t > 0.0 {
        if !b.sim.is_pure_clock() {
            let msg = "cannot start the clock late: the model has mechanics that run on the Chrono clock (resume works for circuit, thermal, gas and signal models)".to_string();
            lg.say(format!("error: {msg}"));
            res.error = Some(msg);
            res.wall_time = t0.elapsed().as_secs_f64();
            res.log = std::mem::take(&mut lg.lines);
            return res;
        }
        // the pure-Rust clock only adds the step: the domains read their time from it
        let _ = b.sim.step(resume_t);
        lg.say(format!("clock starts at t = {} s", crate::model::fmt_num(resume_t)));
    }
    let stop = || if cancel.load(Ordering::Relaxed) { Err(STOPPED.to_string()) } else { Ok(()) };
    // bodies whose motion feeds additional analyses
    let tracked: Vec<i32> = b.analyses.iter().filter_map(|a| a.body.map(|x| x.0)).collect();
    let mut hist: HashMap<i32, BodyHistory> = HashMap::new();
    for id in &tracked {
        let s = b.sim.body_get(*id);
        hist.insert(
            *id,
            BodyHistory { time: vec![], state: vec![], pos: [s[0], s[1], s[2]], quat: [s[3], s[4], s[5], s[6]] },
        );
    }
    // flexible FE parts feeding additional analyses: surface (global node ids, triangles over
    // them) and the position history of their nodes
    let mut flex: HashMap<u32, FlexTrack> = HashMap::new();
    for a in &b.analyses {
        let Some(fe) = a.fe else { continue };
        if flex.contains_key(&fe) {
            continue;
        }
        let mesh = b.visuals.iter().find_map(|v| match v {
            assemble::Visual::Mesh { comp, src: assemble::NodeSrc::Global, nodes, tris, .. } if *comp == fe => {
                Some((nodes.clone(), tris.clone()))
            }
            _ => None,
        });
        if let Some((nodes, tris)) = mesh {
            // compact to the surface nodes
            let mut map: HashMap<u32, u32> = HashMap::new();
            let mut ids = vec![];
            let mut t2 = Vec::with_capacity(tris.len());
            for t in tris.iter() {
                let mut q = [0u32; 3];
                for j in 0..3 {
                    let n = map.len() as u32;
                    q[j] = *map.entry(t[j]).or_insert_with(|| {
                        ids.push(nodes[t[j] as usize]);
                        n
                    });
                }
                t2.push(q);
            }
            let x0: Vec<[f64; 3]> = ids
                .iter()
                .map(|i| {
                    let s = b.sim.node_get(*i);
                    [s[0], s[1], s[2]]
                })
                .collect();
            orient_outward(&mut t2, &x0);
            let name = project.comp(fe).map(|c| c.name.clone()).unwrap_or_default();
            flex.insert(fe, FlexTrack { name, ids, tris: t2, x0, time: vec![], pos: vec![], harmonic: None });
        }
    }
    // frequency-domain study: complex velocity amplitudes of the tracked bodies, (freqs, [v; ω])
    let mut harmonic: HashMap<i32, (Vec<f64>, Vec<[num_complex::Complex64; 6]>)> = HashMap::new();
    let mut harmonic_freqs: Vec<f64> = vec![];
    // Modal study: in-vacuo modes of the surfaces of the FE parts wired to two-way vibroacoustic analyses
    let mut modal_surf: HashMap<u32, crate::wbm_link::ModalSurface> = HashMap::new();
    let needs_modal_surface = b.analyses.iter().any(|a| {
        a.fe.is_some()
            && project.comp(a.comp).is_some_and(|c| {
                crate::pde::vibroacoustic_cavity::is_cavity(&c.kind) || crate::acoustics1d::link::fluid_loading(c)
            })
    });
    let has_analysis = !b.analyses.is_empty();
    let chrono_frac = if has_analysis { 0.6 } else { 1.0 };
    // `Sim::energy()` of the frames of a static / modal / frequency study (the schematic views of mechanics)
    let mut base_energy: Vec<[f64; 4]> = vec![];
    let mut ran_am = false;
    let r: Result<(), String> = (|| {
        if b.sim.is_inert() {
            res.n_coords = (0, 0, 0);
        } else {
            lg.say("initializing the system (assembling matrices, collision setup) …".into());
            let t_init = Instant::now();
            b.sim.initialize()?;
            stop()?;
            lg.say(format!("initialized in {:.2} s", t_init.elapsed().as_secs_f64()));
            if let Ok(n) = b.sim.num_coords() {
                res.n_coords = n;
                lg.say(format!("Chrono system: {} position coords, {} velocity coords, {} constraints", n.0, n.1, n.2));
            }
        }
        let has_wbm_or_ac = project
            .components
            .iter()
            .any(|c| crate::wbm_link::is_wbm(&c.kind) || crate::wbm_link::is_acoustic(&c.kind));
        let mut need_mech_freq = b.circuit().is_none() && b.gas().is_none() && b.mag().is_none();
        // electrical circuits: AC sweep of the Steady State study (pure circuits need no Chrono analysis)
        if st.kind == StudyKind::Frequency && b.circuit().is_some() {
            res.time.push(0.0);
            record(&mut b, &mut res.data);
            if !kpi_only {
                res.frames.push(snapshot(&mut b, 0.0));
            }
            let ac_pure = crate::circuit::link::run_ac(&mut b, st, &mut res, &mut |s| lg.say(s))?;
            // schematic with the AC steady state at every frequency (Circuit view)
            if !kpi_only {
                if let Some(rt) = b.circuit() {
                    let freqs = crate::model::sweep_freqs(st.f_min, st.f_max, st.n_freq, st.freq_log);
                    let mut rec = crate::circuit::viz::Recorder::new(project, rt, case);
                    rec.sample_ac(rt, &freqs);
                    res.circ = Some(rec.finish());
                    let mut cmag = crate::circuit::link::CircuitMagRecorder::new(project, rt, case);
                    if cmag.has_devices() {
                        cmag.sample(rt, 0.0, freqs.first().copied());
                        res.mag = crate::mag::viz::merge_mag_viz(res.mag.take(), cmag.finish());
                    }
                }
            }
            if !ac_pure {
                need_mech_freq = true;
            }
            res.time.clear();
            res.frames.clear();
            res.data.iter_mut().for_each(|d| d.clear());
        }
        // gas dynamics: plane-wave acoustics of the network in the Steady State study
        if st.kind == StudyKind::Frequency && b.gas().is_some() {
            if res.time.is_empty() {
                res.time.push(0.0);
                record(&mut b, &mut res.data);
                if !kpi_only {
                    res.frames.push(snapshot(&mut b, 0.0));
                }
            }
            // the state the network is linearized about (Flow view)
            if !kpi_only {
                res.flow_frames = b.gas().into_iter().map(|g| g.net.flow_frame()).collect();
            }
            let pure_gas = crate::gas::link::run_freq(&mut b, st, &mut res, &mut |s| lg.say(s))?;
            if !pure_gas {
                need_mech_freq = true;
            }
            res.time.clear();
            res.frames.clear();
            res.data.iter_mut().for_each(|d| d.clear());
        }
        // magnetics: time-harmonic MQS / 0D AC small-signal sweep
        if st.kind == StudyKind::Frequency && b.mag().is_some() {
            if res.time.is_empty() {
                res.time.push(0.0);
                record(&mut b, &mut res.data);
                if !kpi_only {
                    res.frames.push(snapshot(&mut b, 0.0));
                }
            }
            let prev_mag = res.mag.take();
            let pure_mag = crate::mag::link::run_freq(&mut b, st, &mut res, &mut |s| lg.say(s))?;
            res.mag = crate::mag::viz::merge_mag_viz(res.mag.take(), prev_mag);
            if !pure_mag {
                need_mech_freq = true;
            }
            res.time.clear();
            res.frames.clear();
            res.data.iter_mut().for_each(|d| d.clear());
        }
        if st.kind == StudyKind::Frequency
            && (b.circuit().is_some() || b.gas().is_some() || b.mag().is_some())
            && !need_mech_freq
            && !has_wbm_or_ac
        {
            return Ok(());
        }
        match st.kind {
            StudyKind::DcSweep => unreachable!("handled above"),
            StudyKind::Transient => {
                let min_dt = crate::scope::min_dt_for(project);
                let dt = st.dt.max(min_dt);
                let out_dt = st.out_dt.max(min_dt);
                let nsteps = (st.t_end / dt).ceil().max(1.0) as usize;
                let every = ((out_dt / dt).round() as usize).max(1);
                let sub_output = !b.cfd_strong()
                    && out_dt < dt * (1.0 - 1e-9)
                    && st.substeps.mech_dt > 0.0
                    && st.substeps.mech_dt < dt * (1.0 - 1e-9);
                let dt_sub = if sub_output { dt / (dt / st.substeps.mech_dt).ceil().clamp(1.0, 10_000.0) } else { dt };
                let out_tol = (1e-9 * out_dt).max(1e-12 * st.t_end.abs()).min(0.01 * out_dt.min(dt_sub));
                if sub_output {
                    let eff_out_dt = out_dt.max(dt_sub);
                    let est_frames = ((st.t_end.max(0.0) / eff_out_dt + 1e-9).floor() as usize) + 1;
                    lg.say(format!(
                        "time stepping: dt = {} s (mech substep {} s), t_end = {} s → {nsteps} macro steps, output every {} s (≈ {est_frames} frames)",
                        crate::model::fmt_num(dt),
                        crate::model::fmt_num(st.substeps.mech_dt),
                        crate::model::fmt_num(st.t_end),
                        crate::model::fmt_num(out_dt),
                    ));
                } else {
                    lg.say(format!(
                        "time stepping: dt = {} s, t_end = {} s → {nsteps} steps, a result frame every {every} step(s) (≈ {} frames)",
                        crate::model::fmt_num(dt),
                        crate::model::fmt_num(st.t_end),
                        nsteps / every + 1
                    ));
                }
                let selected_ch: Option<Vec<usize>> = if kpi_only {
                    selected_channels.and_then(|q| resolve_selected_channel_indices(project, &b, q))
                } else {
                    None
                };
                let selected_ch_ref = selected_ch.as_deref();
                let mut transient_sink = crate::result_store::SpillingResultSink::new(b.channels.len());
                let mut sample_buf: Vec<f64> = Vec::with_capacity(b.channels.len());
                let mut spill_logged = false;
                let mut sink_err: Option<String> = None;
                let mut live_buf: Option<LiveBuffer> = live_on.then(|| LiveBuffer::new(b.channels.len()));
                let mut mag_live_init = false;
                let mut mag_live_cursors: [Vec<usize>; 4] = Default::default();
                // controller outputs at t = 0 in the initial frame
                crate::control::sample(&mut b, 0.0)?;
                record_sample_into(&mut b, &mut sample_buf, selected_ch_ref);
                if let Err(e) = transient_sink.push_sample(0.0, &sample_buf) {
                    sink_err = Some(format!("result spill write failed: {e}"));
                }
                let snap0 = (!kpi_only).then(|| {
                    let (s0, mut tensors) = snapshot_with_stress_tensors(&mut b, 0.0, st.store_stress_tensor);
                    res.stress_tensors.append(&mut tensors);
                    s0
                });
                res.flow_frames.clear();
                if !kpi_only {
                    if let Some(g) = b.gas_mut() {
                        let ff = g.net.flow_frame();
                        let ff_bytes = crate::result_store::approx_flow_frame_bytes(&ff);
                        res.flow_frames.push(ff);
                        if let Err(e) = transient_sink.add_external_bytes(ff_bytes)
                            && sink_err.is_none()
                        {
                            sink_err = Some(format!("result spill write failed: {e}"));
                        }
                        g.record_fields(0.0);
                    }
                    if let Some(m) = b.mag_mut() {
                        m.collect_viz_frame(0.0);
                    }
                }
                // circuit schematic states and mechanical energies (Circuit, Motor, Mechanics, Magnetics views)
                let mut crec = (!kpi_only)
                    .then(|| b.circuit().map(|rt| crate::circuit::viz::Recorder::new(project, rt, case)))
                    .flatten();
                let mut cmag = (!kpi_only)
                    .then(|| b.circuit().map(|rt| crate::circuit::link::CircuitMagRecorder::new(project, rt, case)))
                    .flatten();
                if let (Some(rec), Some(rt)) = (crec.as_mut(), b.circuit()) {
                    rec.sample(rt);
                }
                if let (Some(cm), Some(rt)) = (cmag.as_mut(), b.circuit()) {
                    cm.sample(rt, 0.0, None);
                }
                let mut energy: Vec<[f64; 4]> = vec![b.sim.energy()];
                if has_analysis {
                    sample_bodies(&mut b, &mut hist, 0.0);
                }
                // live preview: initial frame in Begin, then incremental updates every LIVE_EVERY s
                let mut last_emit = Instant::now();
                if live_on {
                    let mut begin_res = res.clone();
                    begin_res.time = vec![0.0];
                    begin_res.data = sample_buf
                        .iter()
                        .enumerate()
                        .map(|(idx, &v)| {
                            if selected_ch_ref.is_some_and(|sel| !sel.contains(&idx)) {
                                Vec::new()
                            } else {
                                vec![v]
                            }
                        })
                        .collect();
                    if let Some(s0) = snap0 {
                        let arc0 = Arc::new(s0);
                        begin_res.frames = vec![(*arc0).clone()];
                        if let Err(e) = transient_sink.push_frame_arc(arc0)
                            && sink_err.is_none()
                        {
                            sink_err = Some(format!("result spill write failed: {e}"));
                        }
                    }
                    emit(LiveMsg::Begin(Box::new(begin_res)));
                } else if let Some(s0) = snap0
                    && let Err(e) = transient_sink.push_frame(s0)
                    && sink_err.is_none()
                {
                    sink_err = Some(format!("result spill write failed: {e}"));
                }
                // acoustic signals at every study step (audio clips)
                let mut rec = (!kpi_only).then(|| crate::audio::Recorder::new(&b, dt, out_dt, nsteps));
                if let Some(rec) = rec.as_mut() {
                    rec.sample(&b, 0);
                }
                let t_step = Instant::now();
                let mut tick = Tick::new(5.0);
                let mut slog = SolverLog::default();
                let mut periodic = if st.auto_stop_periodic && st.periodic_period > 0.0 {
                    PeriodicTracker::new(&res.channels, st.periodic_period, st.periodic_tol, st.periodic_min_cycles)
                } else {
                    None
                };
                let mut next_out_t = out_dt;
                let mut perf_mon = PerfMonitor::new();
                let adaptive_macro =
                    st.substeps.mode != crate::model::SteppingMode::Fixed && !b.has_fixed_grid_domain();
                if st.substeps.mode != crate::model::SteppingMode::Fixed && b.has_fixed_grid_domain() {
                    lg.say("multi-rate: fixed-grid domain active (MOC wave pipes or TDPF hydrodynamics) — keeping outer macro dt constant".into());
                }
                let step_outcome: Result<(), String> = (|| {
                if adaptive_macro {
                    let max_macro_steps = (nsteps.saturating_mul(20)).max(10_000);
                    let mut step_idx: usize = 0;
                    let end_tol = (1e-12 * st.t_end.abs()).max(1e-12 * dt);
                    while b.sim.time() < st.t_end - end_tol && step_idx < max_macro_steps {
                        step_idx += 1;
                        if cancel.load(Ordering::Relaxed) {
                            lg.say(format!("cancelled at t = {:.4} s (step {})", b.sim.time(), step_idx - 1));
                            break;
                        }
                        let t_start = b.sim.time();
                        let rem_end = (st.t_end - t_start).max(0.0);
                        if rem_end <= end_tol {
                            break;
                        }
                        let mut h = if rem_end <= dt * (1.0 + 1e-9) {
                            rem_end
                        } else if rem_end < 1.6 * dt {
                            0.5 * rem_end
                        } else {
                            dt
                        };
                        // Scheduled breakpoint alignment (PID steps/pulses/samples, grid faults, FSM time/dwell guards)
                        // with anti-sliver rule: rem <= h -> land on breakpoint; h < rem < 1.6*h -> split evenly.
                        if let Some(tb) = b.control().and_then(|c| c.next_breakpoint(t_start, t_start + 1.6 * h)) {
                            let rem_bp = tb - t_start;
                            if rem_bp > min_dt {
                                if rem_bp <= h * (1.0 + 1e-9) {
                                    h = rem_bp;
                                } else if rem_bp < 1.6 * h {
                                    h = (0.5 * rem_bp).max(min_dt);
                                }
                            }
                        }
                        // Proactive guard-approaching clamp for ctl_state_machine and el_thermostat crossings
                        // (lands cleanly near threshold without rolling back GPU LBM).
                        let min_guard_h = (0.05 * dt).max(min_dt);
                        let mut dt_guard = b.control().and_then(|c| c.guard_time_estimate());
                        if let Some(dt_th_g) = b.thermostat_time_estimate() {
                            dt_guard = Some(dt_guard.map_or(dt_th_g, |g| g.min(dt_th_g)));
                        }
                        if let Some(dt_c) = dt_guard
                            && dt_c > 0.0
                            && dt_c < h
                        {
                            h = if dt_c > min_guard_h {
                                (0.9 * dt_c).clamp(min_guard_h, h)
                            } else {
                                min_guard_h.min(h)
                            };
                        }
                        h = h.clamp(min_dt.min(rem_end), rem_end);

                        let t_macro_end = t_start + h;
                        let pred_cycle = periodic.as_ref().is_some_and(|pt| pt.will_cross(t_macro_end));
                        let at_end = t_macro_end >= st.t_end - end_tol;
                        if let Some(c) = b.cfd_mut() {
                            c.want_field = !kpi_only
                                && (sub_output || t_macro_end >= next_out_t - out_tol || at_end || pred_cycle);
                        }
                        if let Some(s) = b.sph_mut() {
                            s.want_field = !kpi_only
                                && (sub_output || t_macro_end >= next_out_t - out_tol || at_end || pred_cycle);
                        }
                        let mut recorded_any = false;
                        if sub_output {
                            b.step_with(h, |b_sub, t_sub| {
                                if t_sub >= next_out_t - out_tol && t_sub < t_macro_end - out_tol {
                                    record_transient_frame(
                                        b_sub,
                                        t_sub,
                                        kpi_only,
                                        st.store_stress_tensor,
                                        selected_ch_ref,
                                        has_analysis,
                                        &mut sample_buf,
                                        &mut transient_sink,
                                        &mut spill_logged,
                                        &mut sink_err,
                                        live_buf.as_mut(),
                                        &mut res,
                                        &mut crec,
                                        &mut cmag,
                                        &mut energy,
                                        &mut hist,
                                        &mut flex,
                                        &mut lg,
                                    );
                                    if let Some(pt) = periodic.as_mut() {
                                        pt.observe_slice(&sample_buf);
                                    }
                                    recorded_any = true;
                                    while next_out_t <= t_sub + out_tol {
                                        next_out_t += out_dt;
                                    }
                                }
                            })
                            .map_err(|e| {
                                explicit_divergence_hint(e, step_idx > 1 && (4..=6).contains(&st.integrator.code()))
                            })?;
                        } else {
                            let need_outputs = t_macro_end >= next_out_t - out_tol
                                || at_end
                                || pred_cycle
                                || rec.as_ref().is_some_and(|r| r.needs_step_outputs(step_idx.min(nsteps), t_macro_end));
                            b.step_ex(h, need_outputs).map_err(|e| {
                                explicit_divergence_hint(e, step_idx > 1 && (4..=6).contains(&st.integrator.code()))
                            })?;
                        }
                        let t_now = b.sim.time();
                        let frac = (t_now / st.t_end.max(1e-12)).clamp(0.0, 1.0);
                        let cycle_crossed = periodic.as_ref().is_some_and(|pt| pt.will_cross(t_now));
                        let record_macro =
                            t_now >= next_out_t - out_tol || t_now >= st.t_end - end_tol || cycle_crossed;
                        if transient_post_step(
                            &mut b,
                            step_idx,
                            None,
                            step_idx.min(nsteps),
                            frac,
                            chrono_frac * frac as f32,
                            t_now,
                            t_step,
                            chrono_frac,
                            record_macro,
                            true,
                            cycle_crossed,
                            recorded_any,
                            out_dt,
                            out_tol,
                            &mut next_out_t,
                            kpi_only,
                            st.store_stress_tensor,
                            selected_ch_ref,
                            has_analysis,
                            &mut sample_buf,
                            &mut transient_sink,
                            &mut spill_logged,
                            &mut sink_err,
                            &mut live_buf,
                            &mut mag_live_init,
                            &mut mag_live_cursors,
                            &mut last_emit,
                            &mut res,
                            &mut crec,
                            &mut cmag,
                            &mut energy,
                            &mut hist,
                            &mut flex,
                            &mut rec,
                            &mut slog,
                            &mut tick,
                            &mut perf_mon,
                            &mut periodic,
                            &mut lg,
                            progress,
                            &mut emit,
                        ) {
                            break;
                        }
                    }
                } else {
                    for k in 1..=nsteps {
                        if cancel.load(Ordering::Relaxed) {
                            lg.say(format!("cancelled at t = {:.4} s (step {} of {nsteps})", b.sim.time(), k - 1));
                            break;
                        }
                        let t_start = b.sim.time();
                        let t_macro_end = t_start + dt;
                        let pred_cycle = periodic.as_ref().is_some_and(|pt| pt.will_cross(t_macro_end));
                        if let Some(c) = b.cfd_mut() {
                            c.want_field = !kpi_only && (sub_output || k % every == 0 || k == nsteps || pred_cycle);
                        }
                        if let Some(s) = b.sph_mut() {
                            s.want_field = !kpi_only && (sub_output || k % every == 0 || k == nsteps || pred_cycle);
                        }
                        let mut recorded_any = false;
                        if sub_output {
                            b.step_with(dt, |b_sub, t_sub| {
                                if t_sub >= next_out_t - out_tol && t_sub < t_macro_end - out_tol {
                                    record_transient_frame(
                                        b_sub,
                                        t_sub,
                                        kpi_only,
                                        st.store_stress_tensor,
                                        selected_ch_ref,
                                        has_analysis,
                                        &mut sample_buf,
                                        &mut transient_sink,
                                        &mut spill_logged,
                                        &mut sink_err,
                                        live_buf.as_mut(),
                                        &mut res,
                                        &mut crec,
                                        &mut cmag,
                                        &mut energy,
                                        &mut hist,
                                        &mut flex,
                                        &mut lg,
                                    );
                                    if let Some(pt) = periodic.as_mut() {
                                        pt.observe_slice(&sample_buf);
                                    }
                                    recorded_any = true;
                                    while next_out_t <= t_sub + out_tol {
                                        next_out_t += out_dt;
                                    }
                                }
                            })
                            .map_err(|e| {
                                explicit_divergence_hint(e, k > 1 && (4..=6).contains(&st.integrator.code()))
                            })?;
                        } else {
                            let need_outputs = k % every == 0
                                || k == nsteps
                                || pred_cycle
                                || rec.as_ref().is_some_and(|r| r.needs_step_outputs(k, t_macro_end));
                            b.step_ex(dt, need_outputs).map_err(|e| {
                                explicit_divergence_hint(e, k > 1 && (4..=6).contains(&st.integrator.code()))
                            })?;
                        }
                        let t_now = b.sim.time();
                        let frac = k as f64 / nsteps as f64;
                        let cycle_crossed = periodic.as_ref().is_some_and(|pt| pt.will_cross(t_now));
                        let record_macro = if sub_output {
                            t_now >= next_out_t - out_tol || k == nsteps || cycle_crossed
                        } else {
                            k % every == 0 || k == nsteps || cycle_crossed
                        };
                        if transient_post_step(
                            &mut b,
                            k,
                            Some(nsteps),
                            k,
                            frac,
                            chrono_frac * k as f32 / nsteps as f32,
                            t_now,
                            t_step,
                            chrono_frac,
                            record_macro,
                            sub_output,
                            cycle_crossed,
                            recorded_any,
                            out_dt,
                            out_tol,
                            &mut next_out_t,
                            kpi_only,
                            st.store_stress_tensor,
                            selected_ch_ref,
                            has_analysis,
                            &mut sample_buf,
                            &mut transient_sink,
                            &mut spill_logged,
                            &mut sink_err,
                            &mut live_buf,
                            &mut mag_live_init,
                            &mut mag_live_cursors,
                            &mut last_emit,
                            &mut res,
                            &mut crec,
                            &mut cmag,
                            &mut energy,
                            &mut hist,
                            &mut flex,
                            &mut rec,
                            &mut slog,
                            &mut tick,
                            &mut perf_mon,
                            &mut periodic,
                            &mut lg,
                            progress,
                            &mut emit,
                        ) {
                            break;
                        }
                    }
                }
                Ok(())
                })();
                match transient_sink.finalize_for_case() {
                    Ok(crate::result_store::FinalizedSink::InMemory { time, mut channels, frames }) => {
                        if let Some(sel) = selected_ch_ref {
                            for (idx, col) in channels.iter_mut().enumerate() {
                                if !sel.contains(&idx) {
                                    col.clear();
                                }
                            }
                        }
                        res.time = time;
                        res.data = channels;
                        res.frames = frames;
                    }
                    Ok(crate::result_store::FinalizedSink::Spilled(store)) => {
                        const MAX_MATERIALIZE_SCALAR_BYTES: u64 = 64 * 1024 * 1024;
                        let n_s = store.time_len();
                        let n_c = store.channel_count();
                        let scalar_bytes =
                            (n_s.saturating_mul(1 + n_c)).saturating_mul(std::mem::size_of::<f64>()) as u64;
                        if scalar_bytes <= MAX_MATERIALIZE_SCALAR_BYTES && n_s > 0 {
                            res.time = store.time_slice(0..n_s).unwrap_or_default();
                            res.data = (0..n_c)
                                .map(|k| store.channel_slice(k, 0..n_s).unwrap_or_default())
                                .collect();
                            if let Some(sel) = selected_ch_ref {
                                for (idx, col) in res.data.iter_mut().enumerate() {
                                    if !sel.contains(&idx) {
                                        col.clear();
                                    }
                                }
                            }
                        } else {
                            res.time.clear();
                            res.data.iter_mut().for_each(|d| d.clear());
                        }
                        res.frames.clear();
                        res.attach_store(store);
                    }
                    Err(e) => {
                        if res.error.is_none() {
                            res.error = Some(format!("result spill finalize failed: {e}"));
                        }
                    }
                }
                step_outcome?;
                if let Some(err) = sink_err
                    && res.error.is_none()
                {
                    return Err(err);
                }
                b.flush_deferred_outputs();
                if !kpi_only {
                    res.circ = crec.map(|r| r.finish());
                    let (mv, mv3) = b.mag().map(|m| m.finish_viz()).unwrap_or((None, None));
                    if let Some(m) = b.mag_mut() {
                        for n in m.take_notes() {
                            lg.say(n);
                        }
                    }
                    let cm_fin = cmag.and_then(|cm| cm.finish());
                    res.mag = crate::mag::viz::merge_mag_viz(mv, cm_fin);
                    res.mag_3d = mv3;
                    crate::circuit::viz::augment_fe_motors(project, &mut res);
                    res.mech = crate::mechviz::build(project, &res, &energy);
                    res.therm = crate::thermviz::build(project, &res);
                } else {
                    base_energy = energy;
                }
                if let Some(c) = b.cfd_mut() {
                    for l in c.take_console().into_iter().take(20) {
                        lg.say(l);
                    }
                    if !kpi_only {
                        res.cfd = c.viz();
                    }
                    let (mut fwh_tracks, mut fwh_specs) = c.fwh_audio_and_spectra();
                    res.audio.append(&mut fwh_tracks);
                    res.spectra.append(&mut fwh_specs);
                }
                if let Some(s) = b.sph_mut() {
                    for l in s.take_console().into_iter().take(20) {
                        lg.say(l);
                    }
                    if !kpi_only && let Some(mut sv) = s.viz() {
                        match &mut res.cfd {
                            Some(cv) => cv.domains.append(&mut sv.domains),
                            None => res.cfd = Some(sv),
                        }
                    }
                }
                if let Some(rec) = rec {
                    res.audio = rec.finish();
                }
                if let Some(s) = b.sensors_mut() {
                    res.sensor_raw = s.take_raw_captures();
                }
                if !res.sensor_raw.is_empty() {
                    crate::sensors::vision::evaluate_vision_blocks(project, &mut res);
                }
                crate::robotics::localize::evaluate_localize_blocks(project, &mut res);
                if !cancel.load(Ordering::Relaxed) && crate::am::has_standalone_am(project) {
                    ran_am = true;
                    let mut am_prog = |_f: f32| {};
                    if let Err(e) = crate::am::run_standalone_am_components(
                        project,
                        case,
                        &mut res,
                        cancel,
                        &mut am_prog,
                        &mut |s| lg.say(s),
                    ) {
                        res.error = Some(e);
                    }
                }
                if !res.audio.is_empty() {
                    lg.say(format!(
                        "{} acoustic signal(s) recorded at every study step for audio clips (Audio tab)",
                        res.audio.len()
                    ));
                }
                let solver_wall = t_step.elapsed().as_secs_f64();
                let t_sim_end = (b.sim.time() + b.mr.mech_acc).max(0.0);
                res.solver_wall_time = Some(solver_wall);
                res.simulated_time = Some(t_sim_end);
                let chrono_timers = b.sim.chrono_detail_timers();
                let rt_tag = if t_sim_end > 0.0 && solver_wall > 1e-12 {
                    format!(", {} real-time", format_realtime_speed(t_sim_end / solver_wall))
                } else {
                    String::new()
                };
                lg.say(format!(
                    "time stepping done: {} frames stored, {:.2} s of solver time{rt_tag}",
                    res.sample_count(),
                    solver_wall
                ));
                let note = explicit_divergence_hint(b.sim.solver_note(), (4..=6).contains(&st.integrator.code()));
                if !note.is_empty() {
                    lg.say(note);
                }
                // Enrich early-detected divergence error (or catch non-finite samples from unrecorded steps)
                // with explicit step and stability-limit context.
                if let Some((t_bad, ch_name)) = first_non_finite_channel(&res) {
                    let already_div = res.error.as_deref().is_some_and(|e| e.starts_with("simulation diverged"));
                    if res.error.is_none() || already_div {
                        let msg = format_divergence_error(&ch_name, t_bad, None, st.dt, st.integrator, &lg.lines);
                        if !already_div {
                            lg.say(format!("error: {msg}"));
                        }
                        res.error = Some(msg);
                    }
                }
                let chrono_wall_total = if b.sim.is_pure_clock() { 0.0 } else { chrono_timers.step };
                for l in slog.summary(solver_wall, t_sim_end, chrono_wall_total) {
                    lg.say(l);
                }
                if let Some(dom_line) = format_domain_time_summary(b.sim.domain_timers(), solver_wall) {
                    lg.say(dom_line);
                }
                if !b.sim.is_pure_clock()
                    && let Some(ch_line) = format_chrono_breakdown(chrono_timers, solver_wall)
                {
                    lg.say(ch_line);
                }
                if st.substeps.any_active() || b.mr.mech_steps_taken > 0 {
                    let t_sim = b.sim.time().max(1e-12);
                    let hib_pct = (100.0 * b.mr.mech_hibernated_time / t_sim).clamp(0.0, 100.0);
                    let mut parts: Vec<String> = Vec::new();
                    parts.push(format!("mode {}", st.substeps.mode.name()));
                    if st.substeps.mode != crate::model::SteppingMode::Fixed {
                        parts.push(format!("accuracy {}", st.substeps.accuracy.name()));
                    }
                    if b.mr.mech_steps_taken > 0 {
                        let dt_lo = if b.mr.mech_dt_min > 0.0 && b.mr.mech_dt_min.is_finite() {
                            b.mr.mech_dt_min
                        } else {
                            b.mr.mech_dt_cur
                        };
                        let dt_hi = if b.mr.mech_dt_max > 0.0 && b.mr.mech_dt_max.is_finite() {
                            b.mr.mech_dt_max
                        } else {
                            b.mr.mech_dt_cur
                        };
                        parts.push(format!(
                            "mech {} steps (dt {}..{} s, {:.1}% FEA hibernated, {} LU fact. saved)",
                            b.mr.mech_steps_taken,
                            crate::model::fmt_num(dt_lo),
                            crate::model::fmt_num(dt_hi),
                            hib_pct,
                            b.mr.lu_fact_saved,
                        ));
                    } else if b.mr.mech_hibernated_time > 0.0 || b.mr.lu_fact_saved > 0 {
                        parts.push(format!(
                            "mech {:.1}% FEA hibernated, {} LU fact. saved",
                            hib_pct, b.mr.lu_fact_saved,
                        ));
                    }
                    if b.mr.thermal_steps_taken > 0 {
                        let th_lo = if b.mr.thermal_dt_min > 0.0 && b.mr.thermal_dt_min.is_finite() {
                            b.mr.thermal_dt_min
                        } else {
                            b.mr.thermal_dt_cur
                        };
                        let th_hi = if b.mr.thermal_dt_max > 0.0 && b.mr.thermal_dt_max.is_finite() {
                            b.mr.thermal_dt_max
                        } else {
                            b.mr.thermal_dt_cur
                        };
                        parts.push(format!(
                            "thermal {} steps (dt {}..{} s)",
                            b.mr.thermal_steps_taken,
                            crate::model::fmt_num(th_lo),
                            crate::model::fmt_num(th_hi),
                        ));
                    }
                    if b.mr.async_cfd_steps > 0 {
                        parts.push(format!("async CFD {} steps", b.mr.async_cfd_steps));
                    }
                    if b.mr.events_localized > 0 {
                        parts.push(format!("events localized {}", b.mr.events_localized));
                    }
                    if st.substeps.use_power_bond() || b.mr.power_bond_max_eps > 0.0 {
                        if b.mr.power_bond_warn_count > 5 {
                            parts.push(format!(
                                "max power-bond residual {:.3e} ({} step(s) > 5x tol)",
                                b.mr.power_bond_max_eps, b.mr.power_bond_warn_count
                            ));
                        } else {
                            parts.push(format!("max power-bond residual {:.3e}", b.mr.power_bond_max_eps));
                        }
                    }
                    lg.say(format!("multi-rate summary: {}", parts.join("; ")));
                }
                if !b.cosim_energy.is_empty() {
                    for line in b.cosim_energy.summary_lines() {
                        lg.say(line);
                    }
                    b.cosim_energy.push_metrics(&mut res.metrics);
                }
                if let Some(w) = violation_warning(b.sim.max_violation(), b.size) {
                    lg.say(w);
                }
                let n_term = b.sim.newton_terminated();
                if n_term > 0 {
                    lg.say(format!(
                        "warning: {n_term} Newton solve(s) reached the iteration limit without converging and were accepted: raise the iterations, lower the step or loosen the tolerance"
                    ));
                }
            }
            StudyKind::Static if st.static_continuation == crate::model::StaticContinuation::ArcLength => {
                stop()?;
                let fmt = crate::model::fmt_num;
                lg.say(format!(
                    "arc-length continuation: the applied loads and gravity scaled by a load factor from 0 to {} (first increment {}, at most {} steps) …",
                    fmt(st.arc_lambda_end),
                    fmt(st.arc_dlambda),
                    st.arc_steps.max(1)
                ));
                let t_s = Instant::now();
                let solved = b.sim.arclength_solve(st.arc_steps.max(1), st.arc_dlambda, st.arc_lambda_end);
                let note = b.sim.solver_note();
                if !note.is_empty() {
                    lg.say(note);
                }
                let lambdas = solved?;
                stop()?;
                let last = lambdas.last().copied().unwrap_or(0.0);
                lg.say(format!("arc-length continuation: {} converged points of the equilibrium path in {:.2} s, final load factor {}", lambdas.len(), t_s.elapsed().as_secs_f64(), fmt(last)));
                if (last - st.arc_lambda_end).abs() > 1e-9 * st.arc_lambda_end.abs().max(1.0) {
                    lg.say(format!(
                        "warning: the path ended at load factor {} before reaching {}: raise the number of steps or the first increment, or the Newton iterations failed at a turning point",
                        fmt(last),
                        fmt(st.arc_lambda_end)
                    ));
                }
                // first limit point: the load factor stops growing along the path (snap-through)
                let limit = (1..lambdas.len().saturating_sub(1))
                    .find(|&k| lambdas[k] > lambdas[k - 1] && lambdas[k + 1] < lambdas[k])
                    .map(|k| (k, lambdas[k]));
                if let Some((k, l)) = limit {
                    lg.say(format!("limit point (snap-through) near path point {k}: load factor {} (largest converged value before it falls)", fmt(l)));
                    res.metrics.push(("study".into(), "limit load factor".into(), l, String::new()));
                }
                res.metrics.push(("study".into(), "final load factor".into(), last, String::new()));
                for k in 0..lambdas.len() {
                    stop()?;
                    b.sim.arclength_show(k)?;
                    res.time.push(k as f64);
                    record(&mut b, &mut res.data);
                    if !kpi_only {
                        let (snap, mut tensors) =
                            snapshot_with_stress_tensors(&mut b, k as f64, st.store_stress_tensor);
                        res.frames.push(snap);
                        res.stress_tensors.append(&mut tensors);
                        base_energy.push(b.sim.energy());
                    }
                    progress(chrono_frac * (k + 1) as f32 / lambdas.len().max(1) as f32);
                }
                // the time axis counts the converged points of the path; the load factor is a channel and a curve
                res.channels.push(ChannelMeta {
                    comp: "study".into(),
                    name: "load factor".into(),
                    unit: String::new(),
                });
                res.data.push(lambdas.clone());
                res.curves.push(Curve {
                    comp: "study".into(),
                    name: "load factor".into(),
                    x_name: "path point".into(),
                    x_unit: String::new(),
                    unit: String::new(),
                    x: (0..lambdas.len()).map(|k| k as f64).collect(),
                    y: lambdas,
                    log_x: false,
                    log_y: false,
                    domain: CurveDomain::Other,
                });
                lg.say(
                    "arc-length path recorded (frame k: converged point k of the path, channel 'study / load factor')"
                        .into(),
                );
            }
            StudyKind::Static => {
                res.time.push(0.0);
                record(&mut b, &mut res.data);
                if !kpi_only {
                    let (snap, mut tensors) = snapshot_with_stress_tensors(&mut b, 0.0, st.store_stress_tensor);
                    res.frames.push(snap);
                    res.stress_tensors.append(&mut tensors);
                }
                // schematic states (Circuit / Motor / Flow / Magnetics views): frame 0 initial, frame 1 equilibrium
                let mut crec = (!kpi_only)
                    .then(|| b.circuit().map(|rt| crate::circuit::viz::Recorder::new(project, rt, case)))
                    .flatten();
                let mut cmag = (!kpi_only)
                    .then(|| b.circuit().map(|rt| crate::circuit::link::CircuitMagRecorder::new(project, rt, case)))
                    .flatten();
                if let (Some(rec), Some(rt)) = (crec.as_mut(), b.circuit()) {
                    rec.sample_at(rt, Some(0.0));
                }
                if let (Some(cm), Some(rt)) = (cmag.as_mut(), b.circuit()) {
                    cm.sample(rt, 0.0, None);
                }
                if !kpi_only {
                    if let Some(g) = b.gas() {
                        res.flow_frames.push(g.net.flow_frame());
                    }
                    if let Some(m) = b.mag_mut() {
                        m.collect_viz_frame(0.0);
                    }
                    base_energy.push(b.sim.energy());
                }
                stop()?;
                lg.say(format!(
                    "solving the {} static equilibrium …",
                    if st.static_nonlinear { "nonlinear" } else { "linear" }
                ));
                let t_s = Instant::now();
                let solved = b.do_static(st.static_nonlinear);
                let note = b.sim.solver_note();
                if !note.is_empty() {
                    lg.say(note);
                }
                solved?;
                stop()?;
                lg.say(format!("static solve finished in {:.2} s", t_s.elapsed().as_secs_f64()));
                res.time.push(1.0);
                record(&mut b, &mut res.data);
                if !kpi_only {
                    let (snap, mut tensors) = snapshot_with_stress_tensors(&mut b, 1.0, st.store_stress_tensor);
                    res.frames.push(snap);
                    res.stress_tensors.append(&mut tensors);
                }
                if let (Some(rec), Some(rt)) = (crec.as_mut(), b.circuit()) {
                    rec.sample_at(rt, Some(1.0));
                }
                if let (Some(cm), Some(rt)) = (cmag.as_mut(), b.circuit()) {
                    cm.sample(rt, 1.0, None);
                }
                if !kpi_only {
                    res.circ = crec.map(|r| r.finish());
                    if let Some(g) = b.gas() {
                        res.flow_frames.push(g.net.flow_frame());
                    }
                    let (mv, mv3) = if let Some(m) = b.mag_mut() {
                        m.collect_viz_frame(1.0);
                        m.finish_viz()
                    } else {
                        (None, None)
                    };
                    if let Some(m) = b.mag_mut() {
                        for n in m.take_notes() {
                            lg.say(n);
                        }
                    }
                    let cm_fin = cmag.and_then(|cm| cm.finish());
                    res.mag = crate::mag::viz::merge_mag_viz(mv, cm_fin);
                    res.mag_3d = mv3;
                    base_energy.push(b.sim.energy());
                }
                lg.say("static equilibrium reached (frame 0: initial, frame 1: equilibrium)".into());
                if !cancel.load(Ordering::Relaxed) && crate::am::has_standalone_am(project) {
                    ran_am = true;
                    let mut am_prog = |_f: f32| {};
                    if let Err(e) = crate::am::run_standalone_am_components(
                        project,
                        case,
                        &mut res,
                        cancel,
                        &mut am_prog,
                        &mut |s| lg.say(s),
                    ) {
                        res.error = Some(e);
                    }
                }
            }
            StudyKind::Modal => {
                if st.modal_preload {
                    lg.say("computing the static pre-load equilibrium …".into());
                    b.sim.do_static(st.static_nonlinear)?;
                    lg.say("static pre-load equilibrium computed before the modal analysis".into());
                    stop()?;
                }
                res.time.push(0.0);
                record(&mut b, &mut res.data);
                if !kpi_only {
                    res.frames.push(snapshot(&mut b, 0.0));
                    let mut cm_fin = None;
                    if let Some(rt) = b.circuit() {
                        let mut rec = crate::circuit::viz::Recorder::new(project, rt, case);
                        rec.sample_at(rt, Some(0.0));
                        res.circ = Some(rec.finish());
                        let mut cmag = crate::circuit::link::CircuitMagRecorder::new(project, rt, case);
                        if cmag.has_devices() {
                            cmag.sample(rt, 0.0, None);
                            cm_fin = cmag.finish();
                        }
                    }
                    let (mv, mv3) = if let Some(m) = b.mag_mut() {
                        if let Err(e) = m.solve_static(0.0) {
                            lg.say(format!("warning: magnetic static preload failed: {e}"));
                            return Err(format!("magnetic static preload failed: {e}"));
                        }
                        m.collect_viz_frame(0.0);
                        m.finish_viz()
                    } else {
                        (None, None)
                    };
                    if let Some(m) = b.mag_mut() {
                        for n in m.take_notes() {
                            lg.say(n);
                        }
                    }
                    res.mag = crate::mag::viz::merge_mag_viz(mv, cm_fin);
                    res.mag_3d = mv3;
                    base_energy.push(b.sim.energy());
                }
                progress(0.1);
                lg.say(format!(
                    "Chrono::Modal: solving the {} eigenproblem for {} mode(s) …",
                    if st.damped_modal { "damped" } else { "undamped" },
                    st.n_modes.max(1)
                ));
                let t_m = Instant::now();
                let modes = b.sim.modal_solve(st.n_modes.max(1), st.damped_modal)?;
                stop()?;
                // effective modal masses (fractions of the translating mass, and their running sums)
                let eff = b.sim.modal_effective_mass(modes.len());
                let n_fe_parts = b
                    .stress_parts
                    .iter()
                    .filter(|(pid, _)| *pid >= 0)
                    .map(|(pid, _)| *pid as usize + 1)
                    .max()
                    .unwrap_or(0);
                let mass_summary = b.sim.modal_mass_summary(modes.len(), n_fe_parts);
                if let Some(ref ms) = mass_summary {
                    lg.say(format!(
                        "modal mass summary: total free mass x/y/z = {} / {} / {} kg, rotational inertia about COM x/y/z = {} / {} / {} kg·m²",
                        crate::model::fmt_num(ms.total_mass[0]),
                        crate::model::fmt_num(ms.total_mass[1]),
                        crate::model::fmt_num(ms.total_mass[2]),
                        crate::model::fmt_num(ms.total_inertia[0]),
                        crate::model::fmt_num(ms.total_inertia[1]),
                        crate::model::fmt_num(ms.total_inertia[2]),
                    ));
                    for (ax, label) in ["x", "y", "z"].iter().enumerate() {
                        res.metrics.push((
                            "study".into(),
                            format!("modal total mass {label}"),
                            ms.total_mass[ax],
                            "kg".into(),
                        ));
                    }
                    let dof_labels = ["Tx", "Ty", "Tz", "Rx", "Ry", "Rz"];
                    let dof_units = ["√kg", "√kg", "√kg", "√(kg·m²)", "√(kg·m²)", "√(kg·m²)"];
                    for (i, pf) in ms.signed_pf.iter().enumerate() {
                        for j in 0..6 {
                            res.metrics.push((
                                "study".into(),
                                format!("mode {} participation factor {}", i + 1, dof_labels[j]),
                                pf[j],
                                dof_units[j].into(),
                            ));
                        }
                        for j in 0..3 {
                            if ms.total_mass[j] > 0.0 {
                                res.metrics.push((
                                    "study".into(),
                                    format!("mode {} effective mass fraction {}", i + 1, dof_labels[j]),
                                    (pf[j] * pf[j]) / ms.total_mass[j],
                                    "-".into(),
                                ));
                            }
                        }
                    }
                    for (i, se) in ms.part_strain_energy.iter().enumerate() {
                        for (pi, &frac) in se.iter().enumerate() {
                            if frac > 1e-6 {
                                res.metrics.push((
                                    "study".into(),
                                    format!("mode {} part {pi} strain energy fraction", i + 1),
                                    frac,
                                    "-".into(),
                                ));
                            }
                        }
                    }
                }
                lg.say(format!(
                    "Chrono::Modal: {} {} modes found in {:.2} s",
                    modes.len(),
                    if st.damped_modal { "damped" } else { "undamped" },
                    t_m.elapsed().as_secs_f64()
                ));
                let mut cum = [0.0f64; 3];
                for (i, (f, z)) in modes.iter().enumerate().take(30) {
                    let mut line = format!(
                        "  mode {}: {} Hz, damping ratio {}",
                        i + 1,
                        crate::model::fmt_num(*f),
                        crate::model::fmt_num(*z)
                    );
                    if let Some((tot, m)) = &eff {
                        if let Some(me) = m.get(i) {
                            let pct = |j: usize| if tot[j] > 0.0 { 100.0 * me[j] / tot[j] } else { 0.0 };
                            for j in 0..3 {
                                cum[j] += pct(j);
                            }
                            line += &format!(
                                ", effective mass x/y/z {:.1} / {:.1} / {:.1} % (cumulative {:.1} / {:.1} / {:.1} %)",
                                pct(0),
                                pct(1),
                                pct(2),
                                cum[0],
                                cum[1],
                                cum[2]
                            );
                        }
                    }
                    lg.say(line);
                }
                if modes.len() > 30 {
                    lg.say(format!("  … and {} more", modes.len() - 30));
                }
                // surface traces and generalized masses of the modes for the two-way vibroacoustic analyses:
                // every mode is displaced by `amp` (largest coordinate) and the surface vertices are read back
                if needs_modal_surface && !flex.is_empty() && !modes.is_empty() {
                    match b.sim.modal_generalized_mass(modes.len()) {
                        None => lg.say("warning: the generalized modal masses are not available: the vibroacoustic analyses are skipped".into()),
                        Some(gm) => {
                            let nm = gm.len().min(modes.len());
                            let amp = 1.0e-3 * b.size.max(1.0e-6);
                            for (fe, ft) in flex.iter() {
                                let x0: Vec<[f64; 3]> = ft
                                    .ids
                                    .iter()
                                    .map(|i| {
                                        let s = b.sim.node_get(*i);
                                        [s[0], s[1], s[2]]
                                    })
                                    .collect();
                                let mut shapes = Vec::with_capacity(nm);
                                for i in 0..nm {
                                    b.sim.modal_show(i, amp, 0.0)?;
                                    shapes.push(
                                        ft.ids
                                            .iter()
                                            .zip(&x0)
                                            .map(|(id, x)| {
                                                let s = b.sim.node_get(*id);
                                                [(s[0] - x[0]) / amp, (s[1] - x[1]) / amp, (s[2] - x[2]) / amp]
                                            })
                                            .collect::<Vec<[f64; 3]>>(),
                                    );
                                }
                                b.sim.modal_restore();
                                lg.say(format!("{}: {} mode shapes of {} surface vertices exported for the vibroacoustic analyses", ft.name, nm, x0.len()));
                                modal_surf.insert(
                                    *fe,
                                    crate::wbm_link::ModalSurface { name: ft.name.clone(), verts: x0, tris: ft.tris.clone(), freqs: modes.iter().take(nm).map(|m| m.0).collect(), mass: gm[..nm].to_vec(), shapes },
                                );
                            }
                        }
                    }
                }
                if kpi_only {
                    for (i, (f, z)) in modes.iter().enumerate() {
                        let eff_mass = eff.as_ref().and_then(|(_, m)| m.get(i).copied()).unwrap_or([0.0; 3]);
                        res.modes.push(Mode { freq: *f, damping: *z, eff_mass, frames: vec![] });
                    }
                    progress(chrono_frac);
                } else {
                    lg.say("generating mode-shape animations …".into());
                    let amp = 0.08 * b.size;
                    let nph = 24;
                    for (i, (f, z)) in modes.iter().enumerate() {
                        stop()?;
                        let mut frames = Vec::with_capacity(nph);
                        for k in 0..nph {
                            let ph = 2.0 * std::f64::consts::PI * k as f64 / nph as f64;
                            b.sim.modal_show(i, amp, ph)?;
                            frames.push(snapshot(&mut b, ph));
                        }
                        let eff_mass = eff.as_ref().and_then(|(_, m)| m.get(i).copied()).unwrap_or([0.0; 3]);
                        res.modes.push(Mode { freq: *f, damping: *z, eff_mass, frames });
                        progress(chrono_frac * (0.1 + 0.9 * (i + 1) as f32 / modes.len().max(1) as f32));
                    }
                    b.sim.modal_restore();
                }
            }
            StudyKind::Buckling => {
                res.time.push(0.0);
                record(&mut b, &mut res.data);
                if !kpi_only {
                    res.frames.push(snapshot(&mut b, 0.0));
                    base_energy.push(b.sim.energy());
                }
                stop()?;
                progress(0.1);
                let fmt = crate::model::fmt_num;
                lg.say(format!(
                    "linear buckling: pre-buckling static solve under the applied loads, then {} load factor(s) …",
                    st.n_modes.max(1)
                ));
                let t_m = Instant::now();
                let solved = b.sim.buckling_solve(st.n_modes.max(1));
                let note = b.sim.solver_note();
                if !note.is_empty() {
                    lg.say(note);
                }
                let lf = solved?;
                stop()?;
                lg.say(format!(
                    "linear buckling: {} load factors in {:.2} s (critical load = load factor × applied loads, gravity included; negative: reversed loads)",
                    lf.len(),
                    t_m.elapsed().as_secs_f64()
                ));
                for (i, l) in lf.iter().enumerate().take(30) {
                    lg.say(format!("  mode {}: load factor {}", i + 1, fmt(*l)));
                }
                if let Some(crit) = lf.iter().copied().filter(|l| *l > 0.0).reduce(f64::min) {
                    res.metrics.push(("study".into(), "critical load factor".into(), crit, String::new()));
                } else if !lf.is_empty() {
                    lg.say(
                        "warning: no positive load factor: the structure buckles only under the reversed loads".into(),
                    );
                }
                for (i, l) in lf.iter().enumerate() {
                    res.metrics.push(("study".into(), format!("load factor {}", i + 1), *l, String::new()));
                }
                // pre-buckling state (frame 1)
                b.sim.modal_restore();
                res.time.push(1.0);
                record(&mut b, &mut res.data);
                if !kpi_only {
                    res.frames.push(snapshot(&mut b, 1.0));
                    base_energy.push(b.sim.energy());
                }
                if kpi_only {
                    for l in &lf {
                        res.modes.push(Mode { freq: *l, damping: 0.0, eff_mass: [0.0; 3], frames: vec![] });
                    }
                    progress(chrono_frac);
                } else {
                    lg.say("generating buckling-mode animations …".into());
                    let amp = 0.08 * b.size;
                    let nph = 24;
                    for (i, l) in lf.iter().enumerate() {
                        stop()?;
                        let mut frames = Vec::with_capacity(nph);
                        for k in 0..nph {
                            let ph = 2.0 * std::f64::consts::PI * k as f64 / nph as f64;
                            b.sim.modal_show(i, amp, ph)?;
                            frames.push(snapshot(&mut b, ph));
                        }
                        res.modes.push(Mode { freq: *l, damping: 0.0, eff_mass: [0.0; 3], frames });
                        progress(chrono_frac * (0.1 + 0.9 * (i + 1) as f32 / lf.len().max(1) as f32));
                    }
                    b.sim.modal_restore();
                }
            }
            StudyKind::Frequency => {
                if st.modal_preload {
                    lg.say("computing the static pre-load equilibrium …".into());
                    b.sim.do_static(st.static_nonlinear)?;
                    lg.say("static pre-load equilibrium computed before the frequency response".into());
                    stop()?;
                }
                let freqs = crate::model::sweep_freqs(st.f_min, st.f_max, st.n_freq, st.freq_log);
                // radiating surfaces vibrate about the (pre-loaded) equilibrium
                for f in flex.values_mut() {
                    f.x0 = f
                        .ids
                        .iter()
                        .map(|i| {
                            let s = b.sim.node_get(*i);
                            [s[0], s[1], s[2]]
                        })
                        .collect();
                }
                let nch = b.channels.len();
                let mut base = vec![vec![]; nch];
                record(&mut b, &mut base);
                res.time.push(0.0);
                record(&mut b, &mut res.data);
                if !kpi_only {
                    res.frames.push(snapshot(&mut b, 0.0));
                    if res.circ.is_none()
                        && let Some(rt) = b.circuit()
                    {
                        let mut rec = crate::circuit::viz::Recorder::new(project, rt, case);
                        rec.sample_at(rt, Some(0.0));
                        res.circ = Some(rec.finish());
                    }
                    if res.mag.is_none()
                        && let Some(rt) = b.circuit()
                    {
                        let mut cmag = crate::circuit::link::CircuitMagRecorder::new(project, rt, case);
                        if cmag.has_devices() {
                            cmag.sample(rt, 0.0, None);
                            res.mag = cmag.finish();
                        }
                    }
                    if res.mag.is_none()
                        && res.mag_3d.is_none()
                        && let Some(m) = b.mag_mut()
                    {
                        if let Err(e) = m.solve_static(0.0) {
                            lg.say(format!("warning: magnetic static preload failed: {e}"));
                            return Err(format!("magnetic static preload failed: {e}"));
                        }
                        m.collect_viz_frame(0.0);
                        let (mv, mv3) = m.finish_viz();
                        if let Some(m) = b.mag_mut() {
                            for n in m.take_notes() {
                                lg.say(n);
                            }
                        }
                        res.mag = crate::mag::viz::merge_mag_viz(res.mag.take(), mv);
                        res.mag_3d = mv3;
                    }
                    base_energy.push(b.sim.energy());
                }
                progress(chrono_frac * 0.05);
                if res.n_coords.1 == 0 {
                    // acoustic models alone: the analyses run over the study's sweep
                    lg.say(format!("no structural degrees of freedom: only the additional analyses run, at the {} sweep frequencies", freqs.len()));
                    harmonic_freqs = freqs;
                    return Ok(());
                }
                if needs_modal_surface && !flex.is_empty() && modal_surf.is_empty() {
                    let modes = b.sim.modal_solve(st.n_modes.max(12), false)?;
                    if !modes.is_empty() {
                        match b.sim.modal_generalized_mass(modes.len()) {
                            None => lg.say(
                                "warning: the generalized modal masses are not available: the vibroacoustic analyses are skipped"
                                    .into(),
                            ),
                            Some(gm) => {
                                let nm = gm.len().min(modes.len());
                                let amp = 1.0e-3 * b.size.max(1.0e-6);
                                for (fe, ft) in flex.iter() {
                                    let x0: Vec<[f64; 3]> = ft
                                        .ids
                                        .iter()
                                        .map(|i| {
                                            let s = b.sim.node_get(*i);
                                            [s[0], s[1], s[2]]
                                        })
                                        .collect();
                                    let mut shapes = Vec::with_capacity(nm);
                                    for i in 0..nm {
                                        b.sim.modal_show(i, amp, 0.0)?;
                                        shapes.push(
                                            ft.ids
                                                .iter()
                                                .zip(&x0)
                                                .map(|(id, x)| {
                                                    let s = b.sim.node_get(*id);
                                                    [
                                                        (s[0] - x[0]) / amp,
                                                        (s[1] - x[1]) / amp,
                                                        (s[2] - x[2]) / amp,
                                                    ]
                                                })
                                                .collect::<Vec<[f64; 3]>>(),
                                        );
                                    }
                                    b.sim.modal_restore();
                                    lg.say(format!(
                                        "{}: {} in-vacuo mode shapes of {} surface vertices exported for fluid-loaded vibroacoustic analysis",
                                        ft.name,
                                        nm,
                                        x0.len()
                                    ));
                                    modal_surf.insert(
                                        *fe,
                                        crate::wbm_link::ModalSurface {
                                            name: ft.name.clone(),
                                            verts: x0,
                                            tris: ft.tris.clone(),
                                            freqs: modes.iter().take(nm).map(|m| m.0).collect(),
                                            mass: gm[..nm].to_vec(),
                                            shapes,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
                let (f_lo, f_hi) = freq_span(&freqs)?;
                let t1 = Instant::now();
                lg.say(format!(
                    "solving the frequency response at {} frequencies ({}–{} Hz, {} spacing) …",
                    freqs.len(),
                    crate::model::fmt_num(f_lo),
                    crate::model::fmt_num(f_hi),
                    if st.freq_log { "logarithmic" } else { "linear" }
                ));
                let ndof = b.sim.freq_prepare(&freqs, st.loss_factor)?;
                lg.say(format!(
                    "frequency response: {} frequencies {}–{} Hz, {ndof} DOF, loss factor η = {} (matrices assembled in {:.2} s)",
                    freqs.len(),
                    crate::model::fmt_num(f_lo),
                    crate::model::fmt_num(f_hi),
                    st.loss_factor,
                    t1.elapsed().as_secs_f64()
                ));
                let comp_kind_map: HashMap<&str, &str> =
                    project.components.iter().map(|c| (c.name.as_str(), c.kind.as_str())).collect();
                let probe_kinds: Vec<HarmonicProbe> = b
                    .channels
                    .iter()
                    .enumerate()
                    .map(|(i, ch)| {
                        if !harmonic_channel(&res.channels[i]) {
                            HarmonicProbe::Omit
                        } else {
                            classify_harmonic_probe(&ch.probe, comp_kind_map.get(ch.comp.as_str()).copied(), &ch.comp)
                        }
                    })
                    .collect();
                let omitted_reactions: Vec<String> = b
                    .channels
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| harmonic_channel(&res.channels[*i]) && probe_kinds[*i] == HarmonicProbe::Omit)
                    .map(|(i, _)| format!("{} / {}", res.channels[i].comp, res.channels[i].name))
                    .collect();
                if !omitted_reactions.is_empty() {
                    let preview = if omitted_reactions.len() <= 4 {
                        omitted_reactions.join(", ")
                    } else {
                        format!(
                            "{} (+{} more)",
                            omitted_reactions[..4].join(", "),
                            omitted_reactions.len() - 4
                        )
                    };
                    lg.say(format!(
                        "frequency response: {} Lagrange-constraint reaction channel(s) omitted (omp_freq_show does not solve constraint multipliers): {preview}",
                        omitted_reactions.len()
                    ));
                }
                let has_3d = !kpi_only && !res.visuals.is_empty();
                let has_stress_parts = !b.stress_parts.is_empty();
                let active_ch: Vec<usize> = (0..nch)
                    .filter(|&i| {
                        matches!(
                            probe_kinds[i],
                            HarmonicProbe::DirectLinear | HarmonicProbe::VonMisesStress | HarmonicProbe::PrincipalStress
                        )
                    })
                    .collect();
                let need_stress_2p = (has_3d && has_stress_parts)
                    || probe_kinds
                        .iter()
                        .any(|k| matches!(k, HarmonicProbe::VonMisesStress | HarmonicProbe::PrincipalStress));
                let need_extra_4phase = probe_kinds.iter().enumerate().any(|(i, k)| match k {
                    HarmonicProbe::VonMisesStress => matches!(
                        &b.channels[i].probe,
                        assemble::Probe::StressAll(_, _, _, 4)
                            | assemble::Probe::BeamStress(_, _)
                            | assemble::Probe::BeamStressLoc(_, _, 0)
                    ),
                    HarmonicProbe::PrincipalStress => {
                        let pid = match &b.channels[i].probe {
                            assemble::Probe::StressKind(pid, _, _) => Some(*pid),
                            assemble::Probe::StressAll(pid, _, _, 2 | 3) => Some(*pid),
                            _ => None,
                        };
                        pid.is_some_and(|pid| !b.stress_parts.iter().any(|(p, _)| *p == pid))
                    }
                    _ => false,
                });
                let x0_stress_only: Vec<Vec<f64>> = if !has_3d && need_stress_2p && has_stress_parts {
                    b.stress_parts.iter().map(|(p, n)| b.sim.fe_part_stress(*p, *n)).collect()
                } else {
                    Vec::new()
                };
                let x0_tensors: Vec<Vec<[f64; 6]>> = if need_stress_2p && has_stress_parts {
                    b.stress_parts.iter().map(|(p, n)| b.sim.fe_part_stress_all(*p, *n, true, false).tensors).collect()
                } else {
                    Vec::new()
                };
                let mut sample_buf: Vec<f64> = Vec::with_capacity(nch);
                // every output channel that is linear in the state: Re / Im parts from the
                // state x0 + s·Re(X e^{iφ}) at φ = 0 and φ = −π/2 (s small: exact linearization).
                // For solid/shell FE stress parts, exact 6-component complex tensors are fetched
                // during the same two phase passes (eliminating extra ±π/4 and per-probe freq_show calls).
                let mut re = vec![vec![0.0; freqs.len()]; nch];
                let mut im = vec![vec![0.0; freqs.len()]; nch];
                let mut peak = vec![0.0; freqs.len()];
                for f in flex.values_mut() {
                    f.harmonic = Some(vec![vec![[num_complex::Complex64::new(0.0, 0.0); 3]; f.ids.len()]; freqs.len()]);
                }
                lg.say("extracting amplitudes and phases of the output channels and the 3D response …".into());
                let x0 = has_3d.then(|| raw_state(&mut b));
                let mut ftick = Tick::new(5.0);
                let mut body_vel: HashMap<i32, Vec<[num_complex::Complex64; 6]>> = tracked
                    .iter()
                    .map(|id| (*id, vec![[num_complex::Complex64::new(0.0, 0.0); 6]; freqs.len()]))
                    .collect();
                // frequencies are solved in chunks (parallel inside), each one post-processed and shown at once
                // (the solver starts one thread per frequency of a chunk: all cores for a case that runs alone, its
                // share of them while cases run at the same time)
                let threads = thread_budget();
                let nf = freqs.len();
                let n_base_spectra = res.spectra.len();
                let mut chunk = threads.min(nf);
                let mut k0 = 0;
                let mut sent_h = 0;
                let mut solve_s = 0.0;
                if live_on {
                    emit(LiveMsg::Begin(Box::new(res.clone())));
                }
                while k0 < nf {
                    stop()?;
                    let k1 = (k0 + chunk).min(nf);
                    let t_chunk = Instant::now();
                    b.sim.freq_solve(k0, k1)?;
                    solve_s += t_chunk.elapsed().as_secs_f64();
                    for k in k0..k1 {
                        stop()?;
                        let mx = b.sim.freq_maxabs(k);
                        peak[k] = mx;
                        let mut hk = x0.as_ref().map(|x0| Harmonic::zeros(freqs[k], x0));
                        if mx > 0.0 {
                            let sc = 1e-6 * b.size.max(1e-3) / mx;
                            let w = 2.0 * std::f64::consts::PI * freqs[k];
                            let mut s0_tensors: Vec<Vec<[f64; 6]>> = Vec::new();
                            let mut s1_tensors: Vec<Vec<[f64; 6]>> = Vec::new();
                            let mut vel_re = vec![0.0; nch];
                            let mut vel_im = vec![0.0; nch];
                            let mut vm_ch_0 = vec![0.0; nch];
                            let mut vm_ch_1 = vec![0.0; nch];
                            for (part, ph) in [(0usize, 0.0), (1, -std::f64::consts::FRAC_PI_2)] {
                                b.sim.freq_show(k, ph, sc)?;
                                if let (Some(h), Some(x0)) = (hk.as_mut(), x0.as_ref()) {
                                    let s = raw_state(&mut b);
                                    h.set(part, &s, x0, sc);
                                }
                                if need_stress_2p && has_stress_parts {
                                    let tensors: Vec<Vec<[f64; 6]>> = b
                                        .stress_parts
                                        .iter()
                                        .map(|(p, n)| b.sim.fe_part_stress_all(*p, *n, true, false).tensors)
                                        .collect();
                                    if part == 0 {
                                        s0_tensors = tensors;
                                    } else {
                                        s1_tensors = tensors;
                                    }
                                }
                                if !active_ch.is_empty() {
                                    record_sample_into(&mut b, &mut sample_buf, Some(&active_ch));
                                    for &i in &active_ch {
                                        let val = sample_buf[i];
                                        match probe_kinds[i] {
                                            HarmonicProbe::DirectLinear => {
                                                let mut d = val - base[i][0];
                                                if b.channels[i].unit == "deg" && d.abs() > 180.0 {
                                                    d -= 360.0 * d.signum();
                                                }
                                                if part == 0 {
                                                    re[i][k] = d / sc;
                                                } else {
                                                    im[i][k] = d / sc;
                                                }
                                            }
                                            HarmonicProbe::VonMisesStress | HarmonicProbe::PrincipalStress => {
                                                if part == 0 {
                                                    vm_ch_0[i] = val;
                                                    re[i][k] = (val - base[i][0]) / sc;
                                                } else {
                                                    vm_ch_1[i] = val;
                                                    im[i][k] = (val - base[i][0]) / sc;
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                                for i in 0..nch {
                                    if probe_kinds[i] == HarmonicProbe::AccelFromVel
                                        && let Some(vel_v) = eval_matching_velocity_probe(&mut b.sim, &b.channels[i].probe)
                                    {
                                        if part == 0 {
                                            vel_re[i] = vel_v / sc;
                                        } else {
                                            vel_im[i] = vel_v / sc;
                                        }
                                    }
                                }
                                for (id, vel) in body_vel.iter_mut() {
                                    let st6 = b.sim.body_get(*id);
                                    for j in 0..6 {
                                        let x = st6[7 + j] / sc;
                                        if part == 0 { vel[k][j].re = x } else { vel[k][j].im = x }
                                    }
                                }
                                // surface node velocity amplitudes iω·X of flexible radiators
                                for f in flex.values_mut() {
                                    for (ni, id) in f.ids.iter().enumerate() {
                                        let s = b.sim.node_get(*id);
                                        for d in 0..3 {
                                            let x = (s[d] - f.x0[ni][d]) / sc;
                                            let h = &mut f.harmonic.as_mut().unwrap()[k][ni][d];
                                            // V = iω(Re + i Im) → accumulate X first, multiply after
                                            if part == 0 { h.re = x } else { h.im = x }
                                        }
                                    }
                                    if part == 1 {
                                        for v in f.harmonic.as_mut().unwrap()[k].iter_mut() {
                                            for d in 0..3 {
                                                v[d] *= num_complex::Complex64::new(0.0, w);
                                            }
                                        }
                                    }
                                }
                            }
                            for i in 0..nch {
                                if probe_kinds[i] == HarmonicProbe::AccelFromVel {
                                    // A = iω V => A_re = -ω V_im, A_im = +ω V_re
                                    re[i][k] = -w * vel_im[i];
                                    im[i][k] = w * vel_re[i];
                                }
                            }
                            // Exact 2-phase complex stress tensor reconstruction for FE stress parts (0 extra freq_show calls).
                            if need_stress_2p && has_stress_parts {
                                // Subtract static preload tensor (zero for unstressed parts).
                                for (p, (tre, tim)) in s0_tensors.iter_mut().zip(s1_tensors.iter_mut()).enumerate() {
                                    if let Some(t0) = x0_tensors.get(p) {
                                        for ((re_e, im_e), base_e) in tre.iter_mut().zip(tim.iter_mut()).zip(t0.iter()) {
                                            for q in 0..6 {
                                                re_e[q] -= base_e[q];
                                                im_e[q] -= base_e[q];
                                            }
                                        }
                                    }
                                }
                                let x0_s = x0.as_ref().map(|r| r.stress.as_slice()).unwrap_or(&x0_stress_only);
                                if let Some(h) = hk.as_mut() {
                                    h.set_stress_from_tensors(&s0_tensors, &s1_tensors, x0_s, sc);
                                }
                                for i in 0..nch {
                                    match probe_kinds[i] {
                                        HarmonicProbe::VonMisesStress => {
                                            if base[i][0] > 1e-12 * vm_ch_0[i].max(vm_ch_1[i]).max(1.0) {
                                                continue;
                                            }
                                            let vm_part = match &b.channels[i].probe {
                                                assemble::Probe::Stress(pid, _, what) => Some((*pid, *what)),
                                                assemble::Probe::StressAll(pid, _, _, field @ (0 | 1)) => {
                                                    Some((*pid, *field as usize))
                                                }
                                                _ => None,
                                            };
                                            if let Some((pid, what)) = vm_part
                                                && let Some(pi) = b.stress_parts.iter().position(|(p, _)| *p == pid)
                                            {
                                                let (tre, tim, x0p) = (&s0_tensors[pi], &s1_tensors[pi], &x0_s[pi]);
                                                if what == 0 {
                                                    let mut best = (0.0f64, 0.0f64);
                                                    for e in 0..tre.len() {
                                                        let a0 = crate::psd::von_mises_bilinear(tre[e], tre[e]).max(0.0).sqrt();
                                                        let a1 = crate::psd::von_mises_bilinear(tim[e], tim[e]).max(0.0).sqrt();
                                                        if x0p.get(e).copied().unwrap_or(0.0)
                                                            > 1e-12 * a0.max(a1).max(1.0)
                                                        {
                                                            continue;
                                                        }
                                                        let (vmax, th) =
                                                            crate::psd::complex_von_mises_max_with_phase(tre[e], tim[e]);
                                                        let vmax_sc = vmax / sc;
                                                        if vmax_sc > best.0 {
                                                            best = (vmax_sc, th);
                                                        }
                                                    }
                                                    re[i][k] = best.0 * best.1.cos();
                                                    im[i][k] = -best.0 * best.1.sin();
                                                } else {
                                                    let ne = tre.len().max(1) as f64;
                                                    let abc: Vec<(f64, f64, f64)> = (0..tre.len())
                                                        .map(|e| {
                                                            let a = crate::psd::von_mises_bilinear(tre[e], tre[e]).max(0.0) / (sc * sc);
                                                            let b = crate::psd::von_mises_bilinear(tim[e], tim[e]).max(0.0) / (sc * sc);
                                                            let c = -crate::psd::von_mises_bilinear(tre[e], tim[e]) / (sc * sc);
                                                            let c_max = (a * b).sqrt();
                                                            (a, b, c.clamp(-c_max, c_max))
                                                        })
                                                        .collect();
                                                    let mut best = (0.0f64, 0.0f64);
                                                    for step in 0..72 {
                                                        let th = std::f64::consts::PI * (step as f64) / 72.0;
                                                        let (c, s) = (th.cos(), th.sin());
                                                        let mean: f64 = abc
                                                            .iter()
                                                            .map(|&(a, b, cm)| {
                                                                (a * c * c + b * s * s + 2.0 * cm * c * s)
                                                                    .max(0.0)
                                                                    .sqrt()
                                                            })
                                                            .sum::<f64>()
                                                            / ne;
                                                        if mean > best.0 {
                                                            best = (mean, th);
                                                        }
                                                    }
                                                    re[i][k] = best.0 * best.1.cos();
                                                    im[i][k] = -best.0 * best.1.sin();
                                                }
                                            }
                                        }
                                        HarmonicProbe::PrincipalStress => {
                                            let princ = match &b.channels[i].probe {
                                                assemble::Probe::StressKind(pid, _, what) => Some((*pid, *what)),
                                                assemble::Probe::StressAll(pid, _, _, field @ (2 | 3)) => {
                                                    Some((*pid, if *field == 2 { 1 } else { 2 }))
                                                }
                                                _ => None,
                                            };
                                            if base[i][0].abs() <= 1e-12 * vm_ch_0[i].abs().max(vm_ch_1[i].abs()).max(1.0)
                                                && let Some((pid, what)) = princ
                                                && let Some(pi) = b.stress_parts.iter().position(|(p, _)| *p == pid)
                                            {
                                                let (tre, tim) = (&s0_tensors[pi], &s1_tensors[pi]);
                                                let mut best_mag = 0.0f64;
                                                let mut best_th = 0.0f64;
                                                for ph_base in [
                                                    0.0,
                                                    -std::f64::consts::FRAC_PI_2,
                                                    std::f64::consts::FRAC_PI_4,
                                                    -std::f64::consts::FRAC_PI_4,
                                                ] {
                                                    let (c, s) = (ph_base.cos(), ph_base.sin());
                                                    let mut s1_max = f64::NEG_INFINITY;
                                                    let mut s3_min = f64::INFINITY;
                                                    for (re_e, im_e) in tre.iter().zip(tim.iter()) {
                                                        let sig = [
                                                            re_e[0] * c - im_e[0] * s,
                                                            re_e[1] * c - im_e[1] * s,
                                                            re_e[2] * c - im_e[2] * s,
                                                            re_e[3] * c - im_e[3] * s,
                                                            re_e[4] * c - im_e[4] * s,
                                                            re_e[5] * c - im_e[5] * s,
                                                        ];
                                                        let (e_lo, e_hi) = sym3_eigen_minmax(sig);
                                                        s3_min = s3_min.min(e_lo);
                                                        s1_max = s1_max.max(e_hi);
                                                    }
                                                    let (same_ext, opp_ext) = if what == 1 {
                                                        (s1_max, -s3_min)
                                                    } else {
                                                        (s3_min, -s1_max)
                                                    };
                                                    let a_same = same_ext.abs() / sc;
                                                    if same_ext.is_finite() && a_same > best_mag {
                                                        best_mag = a_same;
                                                        best_th = ph_base;
                                                    }
                                                    let a_opp = opp_ext.abs() / sc;
                                                    if opp_ext.is_finite() && a_opp > best_mag {
                                                        best_mag = a_opp;
                                                        best_th = ph_base + std::f64::consts::PI;
                                                    }
                                                }
                                                re[i][k] = best_mag * best_th.cos();
                                                im[i][k] = -best_mag * best_th.sin();
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            // Fallback ±π/4 phase passes only for beam stress probes or parts outside `b.stress_parts`.
                            if need_extra_4phase {
                                let extra_ch: Vec<usize> = active_ch
                                    .iter()
                                    .copied()
                                    .filter(|&i| match probe_kinds[i] {
                                        HarmonicProbe::VonMisesStress => matches!(
                                            &b.channels[i].probe,
                                            assemble::Probe::StressAll(_, _, _, 4)
                                                | assemble::Probe::BeamStress(_, _)
                                                | assemble::Probe::BeamStressLoc(_, _, 0)
                                        ),
                                        HarmonicProbe::PrincipalStress => {
                                            let pid = match &b.channels[i].probe {
                                                assemble::Probe::StressKind(pid, _, _) => Some(*pid),
                                                assemble::Probe::StressAll(pid, _, _, 2 | 3) => Some(*pid),
                                                _ => None,
                                            };
                                            pid.is_some_and(|pid| !b.stress_parts.iter().any(|(p, _)| *p == pid))
                                        }
                                        _ => false,
                                    })
                                    .collect();
                                b.sim.freq_show(k, std::f64::consts::FRAC_PI_4, sc)?;
                                record_sample_into(&mut b, &mut sample_buf, Some(&extra_ch));
                                let vp45 = sample_buf.clone();
                                b.sim.freq_show(k, -std::f64::consts::FRAC_PI_4, sc)?;
                                record_sample_into(&mut b, &mut sample_buf, Some(&extra_ch));
                                let vm45 = &sample_buf;
                                for &i in &extra_ch {
                                    match probe_kinds[i] {
                                        HarmonicProbe::VonMisesStress => {
                                            if base[i][0] > 1e-12 * vm_ch_0[i].max(vm_ch_1[i]).max(1.0) {
                                                continue;
                                            }
                                            let (vmax, th) = crate::psd::complex_von_mises_max_from_phases(
                                                vm_ch_0[i] / sc,
                                                vm_ch_1[i] / sc,
                                                vp45[i] / sc,
                                                vm45[i] / sc,
                                            );
                                            re[i][k] = vmax * th.cos();
                                            im[i][k] = -vmax * th.sin();
                                        }
                                        HarmonicProbe::PrincipalStress => {
                                            let princ = match &b.channels[i].probe {
                                                assemble::Probe::StressKind(pid, ne, what) => Some((*pid, *ne, *what)),
                                                assemble::Probe::StressAll(pid, ne, _, field @ (2 | 3)) => {
                                                    Some((*pid, *ne, if *field == 2 { 1 } else { 2 }))
                                                }
                                                _ => None,
                                            };
                                            if base[i][0].abs() <= 1e-12 * vm_ch_0[i].abs().max(vm_ch_1[i].abs()).max(1.0)
                                                && let Some((pid, ne, what)) = princ
                                            {
                                                let mut best_mag = 0.0f64;
                                                let mut best_th = 0.0f64;
                                                for (ph_base, val_same) in [
                                                    (0.0, vm_ch_0[i]),
                                                    (-std::f64::consts::FRAC_PI_2, vm_ch_1[i]),
                                                    (std::f64::consts::FRAC_PI_4, vp45[i]),
                                                    (-std::f64::consts::FRAC_PI_4, vm45[i]),
                                                ] {
                                                    let a = val_same.abs() / sc;
                                                    if a > best_mag {
                                                        best_mag = a;
                                                        best_th = ph_base;
                                                    }
                                                }
                                                let opp_what = if what == 1 { 2 } else { 1 };
                                                for ph_base in [0.0, -std::f64::consts::FRAC_PI_2] {
                                                    b.sim.freq_show(k, ph_base, sc)?;
                                                    let vals = b.sim.fe_part_stress_kind(pid, opp_what, ne);
                                                    let ext = if opp_what == 2 {
                                                        vals.into_iter().fold(f64::INFINITY, f64::min)
                                                    } else {
                                                        vals.into_iter().fold(f64::NEG_INFINITY, f64::max)
                                                    };
                                                    let a = (-ext).abs() / sc;
                                                    if ext.is_finite() && a > best_mag {
                                                        best_mag = a;
                                                        best_th = ph_base + std::f64::consts::PI;
                                                    }
                                                }
                                                re[i][k] = best_mag * best_th.cos();
                                                im[i][k] = -best_mag * best_th.sin();
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        res.harmonics.extend(hk);
                        if ftick.due((k + 1) as f64 / freqs.len() as f64) {
                            lg.say(format!(
                                "frequency {}/{} ({} Hz) post-processed",
                                k + 1,
                                freqs.len(),
                                crate::model::fmt_num(freqs[k])
                            ));
                        }
                        progress(chrono_frac * (0.05 + 0.75 * (k + 1) as f32 / freqs.len() as f32));
                    }
                    if live_on {
                        let tail = response_spectra(&res.channels, &freqs[..k1], &re, &im);
                        emit(LiveMsg::Update(LiveUpdate {
                            harmonics: res.harmonics[sent_h.min(res.harmonics.len())..].to_vec(),
                            spectra: Some((n_base_spectra, tail)),
                            ..Default::default()
                        }));
                        sent_h = res.harmonics.len();
                    }
                    // the next chunk takes about a second (at most 8 times as many frequencies as the last one)
                    let el = t_chunk.elapsed().as_secs_f64().max(1e-3);
                    chunk = ((chunk as f64 / el).ceil() as usize).clamp(threads, chunk.saturating_mul(8).max(threads));
                    k0 = k1;
                }
                lg.say(format!(
                    "frequency response solved in {solve_s:.2} s ({:.2} s with the post-processing)",
                    t1.elapsed().as_secs_f64()
                ));
                b.sim.modal_restore();
                if !res.harmonics.is_empty() {
                    lg.say(format!(
                        "3D response amplitudes and phases stored at {} frequencies (Animation tab)",
                        res.harmonics.len()
                    ));
                }
                res.spectra.truncate(n_base_spectra);
                let tail = response_spectra(&res.channels, &freqs, &re, &im);
                res.spectra.extend(tail);
                if !kpi_only {
                    // operating deflection shapes at the response peaks (shown like mode shapes)
                    let mut picks: Vec<usize> = (0..freqs.len())
                        .filter(|&k| {
                            peak[k] > 0.0
                                && (k == 0 || peak[k] >= peak[k - 1])
                                && (k + 1 == freqs.len() || peak[k] >= peak[k + 1])
                        })
                        .collect();
                    picks.sort_by(|a, b| peak[*b].partial_cmp(&peak[*a]).unwrap_or(std::cmp::Ordering::Equal));
                    picks.truncate(8);
                    picks.sort();
                    let nph = 24;
                    for k in picks {
                        stop()?;
                        let amp = 0.08 * b.size / peak[k];
                        let mut frames = Vec::with_capacity(nph);
                        for j in 0..nph {
                            let ph = 2.0 * std::f64::consts::PI * j as f64 / nph as f64;
                            b.sim.freq_show(k, ph, amp)?;
                            frames.push(snapshot(&mut b, ph));
                        }
                        res.modes.push(Mode { freq: freqs[k], damping: 0.0, eff_mass: [0.0; 3], frames });
                    }
                    b.sim.modal_restore();
                    lg.say(format!(
                        "{} operating deflection shapes at the response peaks (Modes tab)",
                        res.modes.len()
                    ));
                }
                for (id, v) in body_vel {
                    harmonic.insert(id, (freqs.clone(), v));
                }
                harmonic_freqs = freqs.clone();
            }
            StudyKind::RandomVibration => {
                if st.modal_preload {
                    lg.say("computing the static pre-load equilibrium …".into());
                    b.sim.do_static(st.static_nonlinear)?;
                    lg.say("static pre-load equilibrium computed before random vibration modal extraction".into());
                    stop()?;
                }
                if b.sim.is_inert() || res.n_coords.1 == 0 {
                    return Err("Random Vibration (PSD) requires a mechanical or structural model with active degrees of freedom".into());
                }
                let e_norm = (st.psd_axis[0] * st.psd_axis[0]
                    + st.psd_axis[1] * st.psd_axis[1]
                    + st.psd_axis[2] * st.psd_axis[2])
                    .sqrt();
                if !e_norm.is_finite() || e_norm <= 0.0 {
                    return Err("Random Vibration: psd_axis must be a finite non-zero direction vector".into());
                }
                let e_hat = [st.psd_axis[0] / e_norm, st.psd_axis[1] / e_norm, st.psd_axis[2] / e_norm];
                let psd_curve = crate::psd::PsdCurve::new(&st.psd_points)?;
                let g0 = crate::psd::STANDARD_GRAVITY;
                let unit_scale = match st.psd_unit {
                    crate::model::PsdInputUnit::G2PerHz => g0 * g0,
                    crate::model::PsdInputUnit::AccelSi2PerHz => 1.0,
                };
                let f_lo = st.psd_f_min.max(1e-9);
                let f_hi = st.psd_f_max.max(f_lo);
                if st.psd_f_max < st.psd_f_min {
                    return Err("Random Vibration: upper frequency psd_f_max must be >= psd_f_min".into());
                }

                // Capture preloaded equilibrium baseline (frame 0, t = 0).
                let nch = b.channels.len();
                let base_ch = record_sample(&mut b);
                res.time.push(0.0);
                for i in 0..nch {
                    res.data[i].push(base_ch[i]);
                }
                let base_raw = raw_state(&mut b);
                let base_snap = if !kpi_only {
                    let s0 = snapshot(&mut b, 0.0);
                    res.frames.push(s0.clone());
                    base_energy.push(b.sim.energy());
                    Some(s0)
                } else {
                    None
                };
                progress(chrono_frac * 0.08);
                stop()?;

                let comp_kind_map: HashMap<&str, &str> =
                    project.components.iter().map(|c| (c.name.as_str(), c.kind.as_str())).collect();
                let rv_plans: Vec<RvChannelPlan> = b
                    .channels
                    .iter()
                    .enumerate()
                    .map(|(i, ch)| {
                        classify_rv_channel(
                            &ch.probe,
                            &res.channels[i],
                            comp_kind_map.get(ch.comp.as_str()).copied(),
                            e_hat,
                        )
                    })
                    .collect();
                let omitted_channels: Vec<String> = b
                    .channels
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| harmonic_channel(&res.channels[*i]) && matches!(rv_plans[*i], RvChannelPlan::Omit))
                    .map(|(i, _)| format!("{} / {}", res.channels[i].comp, res.channels[i].name))
                    .collect();
                if !omitted_channels.is_empty() {
                    let preview = if omitted_channels.len() <= 4 {
                        omitted_channels.join(", ")
                    } else {
                        format!(
                            "{} (+{} more)",
                            omitted_channels[..4].join(", "),
                            omitted_channels.len() - 4
                        )
                    };
                    lg.say(format!(
                        "random vibration: {} Lagrange-constraint or non-modal channel(s) omitted (cannot be recovered from modal shapes): {preview}",
                        omitted_channels.len()
                    ));
                }

                // Solve structural eigenproblem for modal superposition PSD.
                lg.say(format!(
                    "Random Vibration: solving {} eigenproblem for {} mode(s), axis [{:.3}, {:.3}, {:.3}] …",
                    if st.damped_modal { "damped" } else { "undamped" },
                    st.n_modes.max(1),
                    e_hat[0],
                    e_hat[1],
                    e_hat[2]
                ));
                let t_m = Instant::now();
                let raw_modes = b.sim.modal_solve(st.n_modes.max(1), st.damped_modal)?;
                stop()?;
                if raw_modes.is_empty() {
                    return Err("Random Vibration: modal extraction returned zero modes".into());
                }
                let eff = b.sim.modal_effective_mass(raw_modes.len());
                let gen_mass = b.sim.modal_generalized_mass(raw_modes.len());
                let mass_summary = b.sim.modal_mass_summary(raw_modes.len(), b.stress_parts.len());
                lg.say(format!(
                    "Random Vibration: {} mode(s) extracted in {:.2} s",
                    raw_modes.len(),
                    t_m.elapsed().as_secs_f64()
                ));

                // Pre-compute baseline values for every modal sensitivity source.
                let base_rot_zero = vec![[0.0; 3]; b.n_bodies];
                let mut base_src_val = vec![0.0; nch];
                for i in 0..nch {
                    match &rv_plans[i] {
                        RvChannelPlan::Linear { src }
                        | RvChannelPlan::Velocity { src }
                        | RvChannelPlan::AbsAccel { src, .. } => {
                            base_src_val[i] = eval_rv_sens_src(&mut b.sim, src, &base_rot_zero);
                        }
                        RvChannelPlan::StressMag => {
                            base_src_val[i] = base_ch[i];
                        }
                        RvChannelPlan::Omit => {}
                    }
                }
                // Distinct fixed-support monitors & body masses for fallback sign of participation factor.
                let mut mon_ids: Vec<i32> = Vec::new();
                for ch in &b.channels {
                    if let assemble::Probe::Monitor(m, 0..=2) = ch.probe
                        && comp_kind_map.get(ch.comp.as_str()).copied() != Some("shaft")
                        && !ch.comp.is_empty()
                        && !mon_ids.contains(&m)
                    {
                        mon_ids.push(m);
                    }
                }
                let base_mon: Vec<(i32, [f64; 3])> = mon_ids
                    .iter()
                    .map(|&m| {
                        let v = b.sim.monitor_get(m);
                        (m, [v.first().copied().unwrap_or(0.0), v.get(1).copied().unwrap_or(0.0), v.get(2).copied().unwrap_or(0.0)])
                    })
                    .collect();
                let body_masses: Vec<f64> = (0..b.n_bodies as i32)
                    .map(|id| b.sim.body_get_ext(id).get(10).copied().unwrap_or(0.0).max(0.0))
                    .collect();

                let amp = 1.0e-5 * b.size.max(1.0e-3);
                let mut active_modes: Vec<crate::psd::ModalMode> = Vec::new();
                let mut active_raw_indices: Vec<usize> = Vec::new();
                let mut mode_eff_dir: Vec<f64> = Vec::new();
                let mut mode_ch_coeff: Vec<Vec<f64>> = Vec::with_capacity(raw_modes.len());
                let mut mode_ch_prestressed: Vec<bool> = vec![false; nch];
                for i in 0..nch {
                    if matches!(rv_plans[i], RvChannelPlan::StressMag) && base_ch[i].abs() > 1e-6 {
                        mode_ch_prestressed[i] = true;
                    }
                }

                // 3D mode shape arrays for RMS and 3σ envelope contours.
                let mut mode_body_pos: Vec<Vec<[f64; 3]>> = Vec::new();
                let mut mode_body_rot: Vec<Vec<[f64; 3]>> = Vec::new();
                let mut mode_nodes: Vec<Vec<f64>> = Vec::new();
                let mut mode_mp: Vec<Vec<Vec<f64>>> = Vec::new();
                let mut mode_stress: Vec<Vec<Vec<f64>>> = Vec::new();

                for (r, &(f_r, z_raw)) in raw_modes.iter().enumerate() {
                    stop()?;
                    let zeta = if st.damped_modal && z_raw.is_finite() && z_raw > 0.0 {
                        z_raw
                    } else {
                        st.psd_damping
                    };
                    let eff3 = mass_summary
                        .as_ref()
                        .and_then(|ms| ms.signed_pf.get(r))
                        .map(|pf| [pf[0] * pf[0], pf[1] * pf[1], pf[2] * pf[2]])
                        .or_else(|| eff.as_ref().and_then(|(_, v)| v.get(r).copied()))
                        .unwrap_or([0.0; 3]);
                    res.modes.push(crate::result::Mode {
                        freq: f_r,
                        damping: zeta,
                        eff_mass: eff3,
                        frames: Vec::new(),
                    });

                    if !f_r.is_finite() || f_r <= 1.0e-6 {
                        lg.say(format!(
                            "warning: mode {} ({} Hz) has near-zero frequency and is excluded from base-excited PSD summation",
                            r + 1,
                            crate::model::fmt_num(f_r)
                        ));
                        continue;
                    }
                    let m_r = gen_mass.as_ref().and_then(|g| g.get(r).copied()).unwrap_or(0.0);
                    if !m_r.is_finite() || m_r <= 1.0e-30 {
                        lg.say(format!(
                            "warning: mode {} ({} Hz) has zero generalized mass and is skipped",
                            r + 1,
                            crate::model::fmt_num(f_r)
                        ));
                        continue;
                    }

                    b.sim.modal_show(r, amp, 0.0)?;
                    let sr = raw_state(&mut b);
                    let mut rot_delta = vec![[0.0; 3]; b.n_bodies];
                    let mut body_pos_r = vec![[0.0; 3]; b.n_bodies];
                    for b_idx in 0..b.n_bodies {
                        let p0 = base_raw.bodies[b_idx];
                        let p1 = sr.bodies[b_idx];
                        body_pos_r[b_idx] = [
                            (p1[0] - p0[0]) / amp,
                            (p1[1] - p0[1]) / amp,
                            (p1[2] - p0[2]) / amp,
                        ];
                        let dth = quat_rot_vec([p0[3], p0[4], p0[5], p0[6]], [p1[3], p1[4], p1[5], p1[6]]);
                        rot_delta[b_idx] = [dth[0] / amp, dth[1] / amp, dth[2] / amp];
                    }

                    // Determine exact directional signed participation factor Gamma_r for omp_modal_show normalization.
                    let (gamma_r, eff_dir) = if let Some(pf6) = mass_summary.as_ref().and_then(|ms| ms.signed_pf.get(r)) {
                        let pf_dir = e_hat[0] * pf6[0] + e_hat[1] * pf6[1] + e_hat[2] * pf6[2];
                        (pf_dir / m_r.sqrt(), pf_dir * pf_dir)
                    } else {
                        let mut reac_proj = 0.0;
                        for (m_id, r0) in &base_mon {
                            let r1 = b.sim.monitor_get(*m_id);
                            for ax in 0..3 {
                                let dr = r1.get(ax).copied().unwrap_or(0.0) - r0[ax];
                                reac_proj += -dr * e_hat[ax];
                            }
                        }
                        let sgn = if reac_proj.abs() > 1e-12 * amp {
                            reac_proj.signum()
                        } else {
                            let mut body_proj = 0.0;
                            for (b_idx, &mb) in body_masses.iter().enumerate() {
                                body_proj += mb
                                    * (body_pos_r[b_idx][0] * e_hat[0]
                                        + body_pos_r[b_idx][1] * e_hat[1]
                                        + body_pos_r[b_idx][2] * e_hat[2]);
                            }
                            if body_proj.abs() > 1e-12 {
                                body_proj.signum()
                            } else {
                                let mut node_proj = 0.0;
                                for c in sr.nodes.chunks_exact(3).zip(base_raw.nodes.chunks_exact(3)) {
                                    let dx = [
                                        (c.0[0] - c.1[0]) / amp,
                                        (c.0[1] - c.1[1]) / amp,
                                        (c.0[2] - c.1[2]) / amp,
                                    ];
                                    node_proj += dx[0] * e_hat[0] + dx[1] * e_hat[1] + dx[2] * e_hat[2];
                                }
                                if node_proj >= 0.0 { 1.0 } else { -1.0 }
                            }
                        };
                        let eff_axis = (eff3[0].sqrt() * e_hat[0].abs()
                            + eff3[1].sqrt() * e_hat[1].abs()
                            + eff3[2].sqrt() * e_hat[2].abs())
                            .powi(2);
                        (sgn * (eff_axis / m_r).sqrt(), eff_axis)
                    };

                    let mut coeffs_r = vec![0.0; nch];
                    let any_stress_ch = rv_plans.iter().any(|p| matches!(p, RvChannelPlan::StressMag));
                    let ch_plus = any_stress_ch.then(|| record_sample(&mut b));
                    for i in 0..nch {
                        match &rv_plans[i] {
                            RvChannelPlan::Linear { src }
                            | RvChannelPlan::Velocity { src }
                            | RvChannelPlan::AbsAccel { src, .. } => {
                                let v1 = eval_rv_sens_src(&mut b.sim, src, &rot_delta);
                                let mut d = v1 - base_src_val[i];
                                if res.channels[i].unit == "deg" && d.abs() > 180.0 {
                                    d -= 360.0 * d.signum();
                                }
                                coeffs_r[i] = d / amp;
                            }
                            RvChannelPlan::StressMag => {
                                if let Some(ref vp) = ch_plus {
                                    if mode_ch_prestressed[i] {
                                        coeffs_r[i] = vp[i];
                                    } else {
                                        coeffs_r[i] = vp[i].abs() / amp;
                                    }
                                }
                            }
                            RvChannelPlan::Omit => {}
                        }
                    }

                    // If pre-stressed channels exist, evaluate phase PI for central finite difference sensitivity.
                    let need_minus_phase = mode_ch_prestressed.iter().any(|&p| p)
                        || (!kpi_only
                            && base_raw
                                .stress
                                .iter()
                                .any(|ps| ps.iter().any(|&v| v.abs() > 1e-6)));
                    let mut stress_r: Vec<Vec<f64>> = Vec::new();
                    if need_minus_phase {
                        b.sim.modal_show(r, amp, std::f64::consts::PI)?;
                        if mode_ch_prestressed.iter().any(|&p| p) {
                            let ch_minus = record_sample(&mut b);
                            for i in 0..nch {
                                if mode_ch_prestressed[i] {
                                    coeffs_r[i] = (coeffs_r[i] - ch_minus[i]) / (2.0 * amp);
                                }
                            }
                        }
                        if !kpi_only {
                            let sr_minus = raw_state(&mut b);
                            stress_r = (0..sr.stress.len())
                                .map(|p| {
                                    sr.stress[p]
                                        .iter()
                                        .enumerate()
                                        .map(|(e, &sp)| {
                                            let b0 = base_raw.stress[p].get(e).copied().unwrap_or(0.0);
                                            if b0.abs() > 1e-6 {
                                                let sm = sr_minus.stress[p].get(e).copied().unwrap_or(sp);
                                                (sp - sm) / (2.0 * amp)
                                            } else {
                                                sp.abs() / amp
                                            }
                                        })
                                        .collect()
                                })
                                .collect();
                        }
                    } else if !kpi_only {
                        stress_r = sr
                            .stress
                            .iter()
                            .map(|ps| ps.iter().map(|&v| v.abs() / amp).collect())
                            .collect();
                    }

                    if !kpi_only {
                        mode_body_pos.push(body_pos_r);
                        mode_body_rot.push(rot_delta);
                        mode_nodes.push(
                            sr.nodes
                                .iter()
                                .zip(base_raw.nodes.iter())
                                .map(|(&v1, &v0)| (v1 - v0) / amp)
                                .collect(),
                        );
                        mode_mp.push(
                            sr.mp
                                .iter()
                                .zip(base_raw.mp.iter())
                                .map(|(v1, v0)| v1.iter().zip(v0.iter()).map(|(&a, &b0)| (a - b0) / amp).collect())
                                .collect(),
                        );
                        mode_stress.push(stress_r);
                    }

                    active_modes.push(crate::psd::ModalMode {
                        freq_hz: f_r,
                        damping: zeta,
                        gamma: gamma_r,
                        eff_mass_kg: eff_dir,
                        gen_mass_kg: m_r,
                    });
                    active_raw_indices.push(r);
                    mode_eff_dir.push(eff_dir);
                    mode_ch_coeff.push(coeffs_r);
                }
                b.sim.modal_restore();

                if active_modes.is_empty() {
                    return Err("Random Vibration: no flexible modes with positive frequency found".into());
                }
                progress(chrono_frac * 0.45);

                // Build resonance-clustered frequency grid, evaluate H_q(f), covariance matrix C_q, and spectra.
                let mode_grid_pairs: Vec<(f64, f64)> =
                    active_modes.iter().map(|m| (m.freq_hz, m.damping)).collect();
                let freqs = crate::psd::build_frequency_grid(
                    f_lo,
                    f_hi,
                    st.psd_n_freqs.max(2),
                    &psd_curve.freqs(),
                    &mode_grid_pairs,
                );
                let s_in_si: Vec<f64> = freqs.iter().map(|&f| psd_curve.eval(f) * unit_scale).collect();
                let s_in_disp: Vec<f64> = s_in_si.iter().map(|&s| s / unit_scale).collect();
                let in_stats = crate::psd::spectral_stats(&freqs, &s_in_si);
                let in_g_rms = in_stats.rms / g0;

                res.spectra.push(Spectrum {
                    comp: "study".into(),
                    name: "base acceleration PSD".into(),
                    unit: match st.psd_unit {
                        crate::model::PsdInputUnit::G2PerHz => "g²/Hz".into(),
                        crate::model::PsdInputUnit::AccelSi2PerHz => "(m/s²)²/Hz".into(),
                    },
                    freq: freqs.clone(),
                    data: s_in_disp,
                });
                res.metrics.push((
                    "study".into(),
                    "input base acceleration RMS".into(),
                    in_g_rms,
                    "g".into(),
                ));
                res.metrics.push((
                    "study".into(),
                    "input base acceleration RMS (SI)".into(),
                    in_stats.rms,
                    "m/s²".into(),
                ));
                if let Some(ref ms) = mass_summary {
                    let tot_dir = e_hat[0].abs() * ms.total_mass[0]
                        + e_hat[1].abs() * ms.total_mass[1]
                        + e_hat[2].abs() * ms.total_mass[2];
                    let sum_eff: f64 = mode_eff_dir.iter().sum();
                    if tot_dir > 0.0 {
                        let ratio = sum_eff / tot_dir;
                        res.metrics.push((
                            "study".into(),
                            "effective mass participation ratio".into(),
                            ratio,
                            "-".into(),
                        ));
                        lg.say(format!(
                            "Random Vibration: {} active mode(s), effective mass participation {:.1}% along excitation axis, input RMS = {} g ({} m/s²)",
                            active_modes.len(),
                            100.0 * ratio,
                            crate::model::fmt_num(in_g_rms),
                            crate::model::fmt_num(in_stats.rms)
                        ));
                    }
                } else {
                    lg.say(format!(
                        "Random Vibration: {} active mode(s), input RMS = {} g ({} m/s²)",
                        active_modes.len(),
                        crate::model::fmt_num(in_g_rms),
                        crate::model::fmt_num(in_stats.rms)
                    ));
                }

                let h_q = crate::psd::eval_modal_frf_table(&freqs, &active_modes);
                let cov_q = crate::psd::cross_modal_cov_matrix(&freqs, &h_q, &s_in_si);

                // Compute channel PSD spectra and statistical metrics.
                res.time = vec![0.0, 1.0, 3.0];
                let nm_act = active_modes.len();
                for i in 0..nch {
                    let coeffs_i: Vec<f64> = (0..nm_act).map(|r| mode_ch_coeff[r][i]).collect();
                    let (psd_i, stats_i) = match &rv_plans[i] {
                        RvChannelPlan::Omit => {
                            res.data[i].push(f64::NAN);
                            res.data[i].push(f64::NAN);
                            continue;
                        }
                        RvChannelPlan::Linear { .. } => crate::psd::eval_channel_psd_and_metrics(
                            &freqs,
                            &s_in_si,
                            &h_q,
                            &coeffs_i,
                            crate::psd::ResponseKind::Linear,
                        ),
                        RvChannelPlan::Velocity { .. } => crate::psd::eval_channel_psd_and_metrics(
                            &freqs,
                            &s_in_si,
                            &h_q,
                            &coeffs_i,
                            crate::psd::ResponseKind::Velocity,
                        ),
                        RvChannelPlan::AbsAccel { rigid_proj, .. } => crate::psd::eval_channel_psd_and_metrics(
                            &freqs,
                            &s_in_si,
                            &h_q,
                            &coeffs_i,
                            crate::psd::ResponseKind::AbsAccel { rigid_proj: *rigid_proj },
                        ),
                        RvChannelPlan::StressMag => {
                            if mode_ch_prestressed[i] {
                                crate::psd::eval_channel_psd_and_metrics(
                                    &freqs,
                                    &s_in_si,
                                    &h_q,
                                    &coeffs_i,
                                    crate::psd::ResponseKind::Linear,
                                )
                            } else {
                                crate::psd::eval_scalar_vm_psd_and_metrics(&freqs, &s_in_si, &h_q, &coeffs_i)
                            }
                        }
                    };
                    res.data[i].push(stats_i.rms);
                    res.data[i].push(stats_i.peak_3sigma);
                    if psd_i.iter().any(|&v| v > 1e-300) {
                        let ch_meta = &res.channels[i];
                        res.spectra.push(Spectrum {
                            comp: ch_meta.comp.clone(),
                            name: format!("{} PSD", ch_meta.name),
                            unit: psd_unit_str(&ch_meta.unit),
                            freq: freqs.clone(),
                            data: psd_i,
                        });
                        res.metrics.push((
                            ch_meta.comp.clone(),
                            format!("{} RMS", ch_meta.name),
                            stats_i.rms,
                            ch_meta.unit.clone(),
                        ));
                        res.metrics.push((
                            ch_meta.comp.clone(),
                            format!("{} 3-sigma peak", ch_meta.name),
                            stats_i.peak_3sigma,
                            ch_meta.unit.clone(),
                        ));
                        if stats_i.zero_crossing_hz > 0.0 {
                            res.metrics.push((
                                ch_meta.comp.clone(),
                                format!("{} zero-crossing rate", ch_meta.name),
                                stats_i.zero_crossing_hz,
                                "Hz".into(),
                            ));
                            res.metrics.push((
                                ch_meta.comp.clone(),
                                format!("{} peak rate", ch_meta.name),
                                stats_i.peak_rate_hz,
                                "Hz".into(),
                            ));
                            res.metrics.push((
                                ch_meta.comp.clone(),
                                format!("{} irregularity factor", ch_meta.name),
                                stats_i.irregularity,
                                "-".into(),
                            ));
                        }
                    }
                }
                progress(chrono_frac * 0.70);

                // Compute 3D 1σ RMS and 3σ peak contours using modal covariance matrix cov_q.
                if let Some(s0) = base_snap {
                    let mut rms_snap = s0.clone();
                    rms_snap.t = 1.0;
                    let mut peak3_snap = s0;
                    peak3_snap.t = 3.0;

                    let rms_vec = |vals: &[f64]| -> (f64, f64) {
                        let mut var = 0.0;
                        let mut dom_val = 0.0;
                        let mut best_contrib = -1.0;
                        for a in 0..nm_act {
                            let ca = vals[a];
                            let c_self = ca * ca * cov_q[a][a];
                            if c_self > best_contrib {
                                best_contrib = c_self;
                                dom_val = ca;
                            }
                            for b_i in 0..nm_act {
                                var += ca * cov_q[a][b_i] * vals[b_i];
                            }
                        }
                        let rms = var.max(0.0).sqrt();
                        let sgn = if dom_val < 0.0 { -1.0 } else { 1.0 };
                        (rms, sgn * rms)
                    };

                    let mut max_disp_rms = 0.0f64;
                    let mut tmp = vec![0.0; nm_act];

                    for b_idx in 0..rms_snap.bodies.len().min(b.n_bodies) {
                        let mut du = [0.0; 3];
                        let mut dr = [0.0; 3];
                        for d in 0..3 {
                            for r in 0..nm_act {
                                tmp[r] = mode_body_pos[r][b_idx][d];
                            }
                            du[d] = rms_vec(&tmp).1;
                            for r in 0..nm_act {
                                tmp[r] = mode_body_rot[r][b_idx][d];
                            }
                            dr[d] = rms_vec(&tmp).1;
                        }
                        let mag = (du[0] * du[0] + du[1] * du[1] + du[2] * du[2]).sqrt();
                        max_disp_rms = max_disp_rms.max(mag);
                        let b0 = base_raw.bodies[b_idx];
                        let q0 = [b0[3], b0[4], b0[5], b0[6]];
                        let q_rms = quat_apply_rot(q0, dr);
                        let q_3s = quat_apply_rot(q0, [3.0 * dr[0], 3.0 * dr[1], 3.0 * dr[2]]);
                        rms_snap.bodies[b_idx] = [
                            b0[0] + du[0],
                            b0[1] + du[1],
                            b0[2] + du[2],
                            q_rms[0],
                            q_rms[1],
                            q_rms[2],
                            q_rms[3],
                        ];
                        peak3_snap.bodies[b_idx] = [
                            b0[0] + 3.0 * du[0],
                            b0[1] + 3.0 * du[1],
                            b0[2] + 3.0 * du[2],
                            q_3s[0],
                            q_3s[1],
                            q_3s[2],
                            q_3s[3],
                        ];
                    }
                    for (i, drive) in b.gear_preview_drives.iter().enumerate() {
                        let idx = b.n_bodies + i;
                        if idx < rms_snap.bodies.len() {
                            let p_rms = drive.rest_pose(&rms_snap.bodies[..b.n_bodies]);
                            rms_snap.bodies[idx] = p_rms;
                        }
                        if idx < peak3_snap.bodies.len() {
                            let p_3s = drive.rest_pose(&peak3_snap.bodies[..b.n_bodies]);
                            peak3_snap.bodies[idx] = p_3s;
                        }
                    }

                    for n_idx in 0..rms_snap.nodes.len() {
                        let mut du = [0.0; 3];
                        for d in 0..3 {
                            let idx = 3 * n_idx + d;
                            for r in 0..nm_act {
                                tmp[r] = mode_nodes[r].get(idx).copied().unwrap_or(0.0);
                            }
                            du[d] = rms_vec(&tmp).1;
                        }
                        let mag = (du[0] * du[0] + du[1] * du[1] + du[2] * du[2]).sqrt();
                        max_disp_rms = max_disp_rms.max(mag);
                        let idx0 = 3 * n_idx;
                        let x0 = [
                            base_raw.nodes.get(idx0).copied().unwrap_or(0.0),
                            base_raw.nodes.get(idx0 + 1).copied().unwrap_or(0.0),
                            base_raw.nodes.get(idx0 + 2).copied().unwrap_or(0.0),
                        ];
                        rms_snap.nodes[n_idx] = [
                            (x0[0] + du[0]) as f32,
                            (x0[1] + du[1]) as f32,
                            (x0[2] + du[2]) as f32,
                        ];
                        peak3_snap.nodes[n_idx] = [
                            (x0[0] + 3.0 * du[0]) as f32,
                            (x0[1] + 3.0 * du[1]) as f32,
                            (x0[2] + 3.0 * du[2]) as f32,
                        ];
                    }

                    for (s_idx, mp_part) in rms_snap.mp.iter_mut().enumerate() {
                        let Some(b_mp) = base_raw.mp.get(s_idx) else { continue };
                        for (n_idx, p1) in mp_part.iter_mut().enumerate() {
                            let mut du = [0.0; 3];
                            for d in 0..3 {
                                let idx = 4 * n_idx + d;
                                for r in 0..nm_act {
                                    tmp[r] = mode_mp[r].get(s_idx).and_then(|v| v.get(idx)).copied().unwrap_or(0.0);
                                }
                                du[d] = rms_vec(&tmp).1;
                            }
                            let idx0 = 4 * n_idx;
                            let x0 = [
                                b_mp.get(idx0).copied().unwrap_or(0.0),
                                b_mp.get(idx0 + 1).copied().unwrap_or(0.0),
                                b_mp.get(idx0 + 2).copied().unwrap_or(0.0),
                                b_mp.get(idx0 + 3).copied().unwrap_or(0.0),
                            ];
                            *p1 = [(x0[0] + du[0]) as f32, (x0[1] + du[1]) as f32, (x0[2] + du[2]) as f32, x0[3] as f32];
                            peak3_snap.mp[s_idx][n_idx] = [
                                (x0[0] + 3.0 * du[0]) as f32,
                                (x0[1] + 3.0 * du[1]) as f32,
                                (x0[2] + 3.0 * du[2]) as f32,
                                x0[3] as f32,
                            ];
                        }
                    }

                    let mut max_vm_rms = 0.0f64;
                    for p in 0..rms_snap.stress.len() {
                        let n_el = rms_snap.stress[p].len();
                        for e in 0..n_el {
                            let b0 = base_raw.stress.get(p).and_then(|v| v.get(e)).copied().unwrap_or(0.0);
                            let vm_rms = if b0.abs() > 1e-6 {
                                for r in 0..nm_act {
                                    tmp[r] = mode_stress[r].get(p).and_then(|v| v.get(e)).copied().unwrap_or(0.0);
                                }
                                rms_vec(&tmp).0
                            } else {
                                let mut var = 0.0;
                                for r in 0..nm_act {
                                    let sv = mode_stress[r].get(p).and_then(|v| v.get(e)).copied().unwrap_or(0.0);
                                    var += sv * sv * cov_q[r][r].max(0.0);
                                }
                                var.max(0.0).sqrt()
                            };
                            max_vm_rms = max_vm_rms.max(vm_rms);
                            rms_snap.stress[p][e] = (b0 + vm_rms) as f32;
                            peak3_snap.stress[p][e] = (b0 + 3.0 * vm_rms) as f32;
                        }
                    }

                    res.frames.push(rms_snap);
                    res.frames.push(peak3_snap);
                    res.metrics.push((
                        "study".into(),
                        "max displacement RMS".into(),
                        max_disp_rms,
                        "m".into(),
                    ));
                    res.metrics.push((
                        "study".into(),
                        "max displacement 3-sigma peak".into(),
                        3.0 * max_disp_rms,
                        "m".into(),
                    ));
                    if !base_raw.stress.is_empty() {
                        res.metrics.push((
                            "study".into(),
                            "max von Mises stress RMS".into(),
                            max_vm_rms,
                            "Pa".into(),
                        ));
                        res.metrics.push((
                            "study".into(),
                            "max von Mises stress 3-sigma peak".into(),
                            3.0 * max_vm_rms,
                            "Pa".into(),
                        ));
                    }

                    // Mode animations for up to 8 highest-effective-mass active modes.
                    let mut mode_picks: Vec<usize> = (0..nm_act).collect();
                    mode_picks.sort_by(|&a, &b_i| {
                        mode_eff_dir[b_i]
                            .partial_cmp(&mode_eff_dir[a])
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    mode_picks.truncate(8);
                    mode_picks.sort();
                    let anim_amp = 0.08 * b.size;
                    let nph = 24;
                    for &act_i in &mode_picks {
                        stop()?;
                        let raw_i = active_raw_indices[act_i];
                        let mut mframes = Vec::with_capacity(nph);
                        for k in 0..nph {
                            let ph = 2.0 * std::f64::consts::PI * k as f64 / nph as f64;
                            b.sim.modal_show(raw_i, anim_amp, ph)?;
                            mframes.push(snapshot(&mut b, ph));
                        }
                        if let Some(m) = res.modes.get_mut(raw_i) {
                            m.frames = mframes;
                        }
                    }
                    b.sim.modal_restore();
                }
                progress(chrono_frac);
            }
        }
        Ok(())
    })();
    if let Err(e) = r {
        lg.say(if e == STOPPED { format!("run {STOPPED}") } else { format!("error: {e}") });
        res.error = Some(e);
    }
    // mechanics and heat network schematics of the other study kinds (a transient run builds them itself)
    if !kpi_only && res.error.is_none() && st.kind != StudyKind::Transient && !res.time.is_empty() && res.mech.is_none()
    {
        if base_energy.len() < res.time.len() {
            let e = base_energy.last().copied().unwrap_or([0.0; 4]);
            base_energy.resize(res.time.len(), e);
        }
        res.mech = crate::mechviz::build(project, &res, &base_energy);
        res.therm = crate::thermviz::build(project, &res);
    }
    if res.error.is_none() && !res.time.is_empty() {
        let drop_mech = if kpi_only && res.mech.is_none() {
            if base_energy.len() < res.time.len() {
                let e = base_energy.last().copied().unwrap_or([0.0; 4]);
                base_energy.resize(res.time.len(), e);
            }
            res.mech = crate::mechviz::build(project, &res, &base_energy);
            true
        } else {
            false
        };
        crate::mechviz::append_energy_balance_channels(project, &mut res);
        if drop_mech {
            res.mech = None;
        }
    }
    // vehicle performance metrics
    if res.error.is_none() {
        let n0 = res.metrics.len();
        crate::vehicle::derived(&mut res);
        crate::vehicle::metrics(project, case, &mut res);
        if let Some(rt) = b.circuit() {
            rt.metrics(&mut res.metrics);
            lg.say(rt.summary());
        }
        if let Some(th) = b.thermal() {
            th.metrics(&mut res.metrics);
            lg.say(th.summary());
        }
        if let Some(g) = b.gas_mut() {
            g.net.metrics(&mut res.metrics);
            g.net.curves(&mut res.curves);
            lg.say(g.net.summary());
            // steady analysis of the rocket nozzles from the final chamber state (curves and metrics)
            for nz in g.nozzles.iter_mut() {
                nz.finish(&g.net, &mut res.metrics, &mut res.curves, &mut |s| lg.say(s));
            }
            for f in g.fv.iter_mut() {
                for m in f.take_msgs() {
                    lg.say(m);
                }
                f.finish(&g.net, &mut res.metrics, &mut res.curves, &mut |s| lg.say(s));
                if !kpi_only {
                    res.nozzle_fields.push(std::mem::take(&mut f.viz));
                }
            }
        }
        if let Some(c) = b.cfd() {
            c.metrics(&mut res.metrics);
        }
        if let Some(s) = b.sph() {
            s.metrics(&mut res.metrics);
        }
        if let Some(r) = b.refrig() {
            r.metrics(&mut res.metrics);
            r.curves(&mut res);
            lg.say(r.summary());
        }
        if let Some(h) = b.hyd() {
            h.metrics(&mut res.metrics);
            lg.say(h.summary());
        }
        if let Some(v) = b.valvetrain() {
            v.metrics(&mut res.metrics);
            v.curves(&mut res.curves);
            lg.say(v.summary());
        }
        if let Some(m) = b.mag() {
            m.metrics(&mut res.metrics);
            lg.say(m.summary_text());
        }
        for (c, n, v, u) in &res.metrics[n0..] {
            lg.say(format!("metric {c} / {n}: {} {u}", crate::model::fmt_num(*v)));
        }
    }
    // additional analyses
    if res.error.is_none() {
        let n = b.analyses.len().max(1) as f32;
        // the CFD rotors as tonal sources of wave based acoustics (loads averaged over the second half of the run)
        let rotor_src = b.cfd().map(|c| c.rotor_tones()).unwrap_or_default();
        for (i, a) in b.analyses.clone().iter().enumerate() {
            let name = project.comp(a.comp).map(|c| c.name.clone()).unwrap_or_default();
            if cancel.load(Ordering::Relaxed) {
                lg.say(format!("{name}: WBM analysis skipped ({STOPPED})"));
                continue;
            }
            // two-way vibroacoustic analyses on the modal surface of the connected part (Modal study)
            if let Some(c) = project.comp(a.comp)
                && (crate::pde::vibroacoustic_cavity::is_cavity(&c.kind) || crate::acoustics1d::link::fluid_loading(c))
            {
                let Some(ms) = a.fe.and_then(|fe| modal_surf.get(&fe)) else {
                    let e = format!(
                        "{name}: needs the Modal study and a connected FE shell or solid part (no mode shapes of the part are available)"
                    );
                    lg.say(format!("error: {e}"));
                    res.error = Some(e);
                    continue;
                };
                progress(chrono_frac + (1.0 - chrono_frac) * i as f32 / n);
                let r = if crate::pde::vibroacoustic_cavity::is_cavity(&c.kind) {
                    crate::pde::vibroacoustic_cavity::run(project, case, a.comp, ms, &mut res, cancel, &mut |s| {
                        lg.say(s)
                    })
                } else {
                    crate::acoustics1d::link::run_fluid_loaded(project, case, a.comp, ms, &mut res, cancel, &mut |s| {
                        lg.say(s)
                    })
                };
                match r {
                    Ok(()) => {}
                    Err(e) if e == STOPPED => lg.say(format!("{name}: vibroacoustic analysis {STOPPED}")),
                    Err(e) => {
                        lg.say(format!("error: {e}"));
                        res.error = Some(e);
                    }
                }
                continue;
            }
            let fs = crate::wbm_link::analysis_freqs(project, case, a.comp);
            lg.say(format!(
                "{name}: starting the acoustic analysis ({} of {}) at {} frequencies {}",
                i + 1,
                b.analyses.len(),
                fs.len(),
                if st.kind == StudyKind::Transient {
                    "(its own range; vibration and excitations Fourier transformed from the transient run)"
                } else {
                    "(the study's frequency sweep)"
                }
            ));
            let wbm_time = res.time_cow();
            if let Some(w) = crate::wbm_link::sampling_warning(project, case, a.comp, &wbm_time) {
                lg.say(format!("warning: {w}"));
            }
            let t_a = Instant::now();
            let mut atick = Tick::new(5.0);
            let mut prog = |f: f32| {
                progress(chrono_frac + (1.0 - chrono_frac) * (i as f32 + f) / n);
                if atick.due(f as f64) {
                    lg.say(format!("{name}: acoustic analysis {:.0} %{}", 100.0 * f, eta(t_a, f as f64)));
                }
            };
            let surface;
            let rad = if let Some(ft) = a.fe.and_then(|fe| flex.get(&fe)) {
                surface = match &ft.harmonic {
                    Some(v) => crate::wbm_link::FlexSurface {
                        name: ft.name.clone(),
                        verts: ft.x0.clone(),
                        tris: ft.tris.clone(),
                        freqs: harmonic_freqs.clone(),
                        vel: v.clone(),
                    },
                    None => crate::wbm_link::FlexSurface::from_history(
                        &ft.name,
                        ft.x0.clone(),
                        ft.tris.clone(),
                        &ft.time,
                        &ft.pos,
                        &fs,
                        &crate::wbm_link::Fourier::of(project, case, a.comp),
                    ),
                };
                crate::wbm_link::Radiator::Flexible(&surface)
            } else if let Some((id, shape, dims)) = a.body {
                let h = hist.get(&id);
                let body_surf = res.visuals.iter().find_map(|v| match v {
                    Visual::Body { id: vid, surf: Some(s), .. } if *vid == id => Some(s.as_ref()),
                    _ => None,
                });
                crate::wbm_link::Radiator::Rigid {
                    shape,
                    dims,
                    pos: h.map(|h| h.pos).unwrap_or([0.0; 3]),
                    quat: h.map(|h| h.quat).unwrap_or([1.0, 0.0, 0.0, 0.0]),
                    surf: body_surf,
                    hist: h.filter(|_| st.kind == StudyKind::Transient),
                    harmonic: harmonic.get(&id),
                }
            } else {
                crate::wbm_link::Radiator::None
            };
            if project.comp(a.comp).is_some_and(|c| crate::acoustics1d::is_rayleigh(&c.kind)) {
                match &rad {
                    crate::wbm_link::Radiator::Flexible(surf) => match crate::acoustics1d::link::run_flex(project, case, a.comp, surf) {
                        Ok(mut s) => {
                            lg.say(format!("{name}: Rayleigh radiation done in {:.2} s ({} spectra)", t_a.elapsed().as_secs_f64(), s.len()));
                            res.spectra.append(&mut s);
                        }
                        Err(e) => lg.say(format!("{name}: Rayleigh radiation failed: {e}")),
                    },
                    _ => lg.say(format!("{name}: the Rayleigh radiator needs its FE source and a connected FE Solid Part (use the analytic sources without a part)")),
                }
                continue;
            }
            // output histories of a transient run: acoustic excitations may be their Fourier transforms
            let wbm_data_owned: Option<Vec<Vec<f64>>> = (st.kind == StudyKind::Transient
                && res.data.iter().all(Vec::is_empty)
                && res.store.is_some())
            .then(|| (0..res.channels.len()).map(|k| res.channel_cow(k).into_owned()).collect());
            let signals = (st.kind == StudyKind::Transient).then(|| crate::wbm_link::TransientSignals {
                time: &wbm_time,
                channels: &res.channels,
                data: wbm_data_owned.as_deref().unwrap_or(&res.data),
                t_end: st.t_end,
                rotors: &rotor_src,
            });
            let _ = crate::wbm_link::take_notes();
            match crate::wbm_link::run_with_options(
                project,
                case,
                a.comp,
                rad,
                signals.as_ref(),
                !kpi_only,
                cancel,
                &mut prog,
            ) {
                Ok((mut s, field)) => {
                    lg.say(format!(
                        "{name}: WBM analysis done in {:.2} s ({} spectra{})",
                        t_a.elapsed().as_secs_f64(),
                        s.len(),
                        if field.is_some() && !kpi_only { ", pressure fields" } else { "" }
                    ));
                    res.spectra.append(&mut s);
                    if let Some(ref f) = field {
                        res.curves.extend(f.directivity_curves());
                    }
                    if !kpi_only {
                        res.fields.extend(field);
                    }
                }
                Err(e) if e == STOPPED => lg.say(format!("{name}: WBM analysis {STOPPED}")),
                Err(e) => lg.say(format!("warning: {name}: WBM analysis failed: {e}")),
            }
            for note in crate::wbm_link::take_notes() {
                lg.say(format!("warning: {name}: {note}"));
            }
        }
    }
    // messages logged while stepping (assembly messages were printed above)
    for l in std::mem::take(&mut b.log) {
        lg.say(l);
    }
    // outputs
    let n_samples = res.sample_count();
    if res.error.is_none() && !res.channels.is_empty() && n_samples > 1 {
        lg.say(format!(
            "outputs ({} channels over {n_samples} frames; final value, range):",
            res.channels.len(),
        ));
        for (k, c) in
            res.channels.iter().enumerate().filter(|(_, c)| !c.name.starts_with("quaternion")).take(24)
        {
            let fin = res.channel_at(k, n_samples - 1).unwrap_or(0.0);
            let (lo, hi) = res
                .channel_summary(k)
                .filter(|cs| cs.finite_count > 0)
                .map_or((f64::INFINITY, f64::NEG_INFINITY), |cs| (cs.min, cs.max));
            lg.say(format!(
                "  {} / {}: {} {} [{} … {}]",
                c.comp,
                c.name,
                crate::model::fmt_num(fin),
                c.unit,
                crate::model::fmt_num(lo),
                crate::model::fmt_num(hi)
            ));
        }
        lg.say("  (all channels are in the Plots tab and the Summary table)".into());
    }
    // save state checkpoint snapshot if requested
    if res.error.is_none() && !st.save_checkpoint_file.trim().is_empty() {
        let cpath = std::path::Path::new(st.save_checkpoint_file.trim());
        let cp = checkpoint_from_result(project, &res);
        match save_checkpoint(cpath, &cp) {
            Ok(()) => lg.say(format!(
                "saved state checkpoint '{}' (t = {} s; {} thermal, {} circuit, {} gas, {} shaft states)",
                cpath.display(),
                crate::model::fmt_num(cp.time),
                cp.thermal_temps.len(),
                cp.circuit_states.len(),
                cp.gas_states.len(),
                cp.shaft_speeds.len()
            )),
            Err(e) => lg.say(format!("warning: failed to save state checkpoint '{}': {e}", cpath.display())),
        }
    }
    if res.error.is_none()
        && st.kind != StudyKind::RandomVibration
        && let Some((t_bad, ch_name)) = first_non_finite_channel(&res)
    {
        let msg = format_divergence_error(&ch_name, t_bad, None, st.dt, st.integrator, &lg.lines);
        lg.say(format!("error: {msg}"));
        res.error = Some(msg);
    }
    run_companion_standalones(project, case, &mut res, cancel, ran_am, false, &mut lg);
    finalize_audit(project, &mut res, &mut lg, effective_cad_kpis, kpi_only);
    if let Err(e) = res.maybe_spill_from_env() {
        lg.say(format!("warning: result spill to HDF5 failed (staying in RAM): {e}"));
    }
    res.wall_time = t0.elapsed().as_secs_f64();
    lg.say(match &res.error {
        Some(e) if e == STOPPED => format!("stopped after {:.2} s", res.wall_time),
        Some(_) => format!("failed after {:.2} s", res.wall_time),
        None => format!("finished in {:.2} s", res.wall_time),
    });
    b.sim.clear_cancel();
    res.log = std::mem::take(&mut lg.lines);
    res
}

fn freq_span(freqs: &[f64]) -> Result<(f64, f64), String> {
    match (freqs.first(), freqs.last()) {
        (Some(&f0), Some(&f1)) => Ok((f0, f1)),
        _ => Err("frequency sweep produced no frequencies: check f_min, f_max and n_freq".into()),
    }
}

/// Runs all active cases in parallel threads, reporting through `tx`.
pub fn run_all(project: Project, cancel: Arc<AtomicBool>, tx: std::sync::mpsc::Sender<RunMsg>) {
    run_all_live(project, cancel, tx, false)
}

/// [`run_all`]; with `stream` the cases also send their partial results ([`RunMsg::Begin`] and
/// [`RunMsg::Update`]) for a live preview.
pub fn run_all_live(project: Project, cancel: Arc<AtomicBool>, tx: std::sync::mpsc::Sender<RunMsg>, stream: bool) {
    let cases: Vec<usize> = project.cases.cases.iter().enumerate().filter(|(_, c)| c.active).map(|(i, _)| i).collect();
    run_cases(&project, &cases, &cancel, &tx, stream);
    let _ = tx.send(RunMsg::Finished);
}

/// Fraction of the memory of a compute device that the lattices of the cases sharing it may fill.
const DEVICE_FILL: f64 = 0.8;

/// How a set of cases shares the machine: `workers` cases run at the same time, each Chrono system with
/// `threads` OpenMP threads (None: as the study says), and the cases with CFD domains are spread over `devices`.
#[derive(Clone, Debug, PartialEq)]
pub struct CasePlan {
    pub workers: usize,
    pub threads: Option<usize>,
    /// Cores of the machine the plan was made for.
    pub cores: usize,
    /// Compute devices (id, memory in bytes) that cases with CFD domains are assigned to, the least loaded one
    /// first (see [`DeviceLedger`]); empty: not planned, the helper picks its device itself.
    pub devices: Vec<(i32, f64)>,
    /// The model has CFD domains but the cases run one after the other: they share a single compute device.
    pub cfd_serial: bool,
    /// True when worker concurrency was reduced to fit estimated per-case RAM inside 75% of available host RAM.
    pub ram_capped: bool,
    /// Estimated peak per-case RAM used for RAM-aware concurrency planning (bytes, 0 when not evaluated).
    pub est_case_ram_bytes: u64,
}

impl CasePlan {
    /// The plan for `ncases` cases of `project` on `cores` cores with one compute device (or none known);
    /// `max_parallel` is the user limit ([`MAX_PARALLEL_CASES_ENV`]). See [`CasePlan::with_devices`].
    pub fn new(project: &Project, ncases: usize, cores: usize, max_parallel: Option<usize>) -> CasePlan {
        CasePlan::with_devices(project, ncases, cores, max_parallel, &[])
    }

    /// The plan for `ncases` cases of `project` on `cores` cores and the compute devices `devices` (id, memory in MB,
    /// as listed by `omp-lbm`, GPUs only); `max_parallel` is the user limit ([`MAX_PARALLEL_CASES_ENV`]).
    ///
    /// * One OpenMP team of the study's thread count (`Study::threads`, else all cores) per running case, so the
    ///   number of cases at a time is the number of cores divided by it, and an automatic thread count is divided
    ///   among the running cases (same rule as `assemble::assemble`: all cores, or 2..8 for Chrono::Multicore,
    ///   but never more than the share of the cores).
    /// * Cases of a model with CFD domains run one after the other unless the limit says otherwise: they share
    ///   the compute device, and the lattices of several helpers may not fit its memory together. With two or more
    ///   devices (and domains that leave the device to the program: attribute -1), the cases run at the same time,
    ///   as many as the devices hold lattices ([`DEVICE_FILL`] of each device's memory over the largest lattice
    ///   of the cases, at least one per device), and each is assigned to the least loaded device when it starts.
    ///   A device the user chose in a domain is never changed.
    /// * When `max_parallel` is `None`, concurrency is also capped so `workers * est_case_ram_bytes <= 75%` of
    ///   available host RAM to avoid OOM paging during multi-case sweeps (override explicitly with
    ///   [`MAX_PARALLEL_CASES_ENV`]).
    pub fn with_devices(
        project: &Project,
        ncases: usize,
        cores: usize,
        max_parallel: Option<usize>,
        devices: &[(i32, u64)],
    ) -> CasePlan {
        let avail_ram = (ncases > 1 && max_parallel.is_none()).then(crate::preflight::available_ram_bytes);
        CasePlan::with_devices_and_ram(project, ncases, cores, max_parallel, devices, avail_ram)
    }

    /// Like [`CasePlan::with_devices`], with an explicit available host RAM budget in bytes (useful for testing
    /// RAM-aware concurrency capping deterministically). Performance/OOM tuning only; `max_parallel`
    /// ([`MAX_PARALLEL_CASES_ENV`]) always overrides the RAM cap.
    pub fn with_devices_and_ram(
        project: &Project,
        ncases: usize,
        cores: usize,
        max_parallel: Option<usize>,
        devices: &[(i32, u64)],
        avail_ram_bytes: Option<u64>,
    ) -> CasePlan {
        let cores = cores.max(1);
        let fixed = project.study.threads;
        let by_cores = if fixed > 0 { (cores / fixed).max(1) } else { cores };
        let has_cfd = project.components.iter().any(|c| c.kind == "cfd_domain");
        // the devices of the pool: with several, domains leaving the device to the program spread across them,
        // while domains naming explicit `device` or `devices` reserve their device set cleanly.
        let mut pool: Vec<(i32, f64)> = vec![];
        let mut slots = 0usize;
        if has_cfd && devices.len() >= 2 {
            let demands: Vec<(f64, Vec<(i32, f64)>)> =
                (0..project.cases.cases.len().max(1)).map(|c| crate::cfd::link::lattice_demand(project, c)).collect();
            let auto_largest = demands.iter().map(|(a, _)| *a).fold(0.0, f64::max);
            if auto_largest > 0.0 {
                let largest =
                    demands.iter().map(|(a, ex)| a.max(ex.iter().map(|x| x.1).fold(0.0, f64::max))).fold(0.0, f64::max);
                pool = devices.iter().map(|d| (d.0, d.1 as f64 * 1048576.0)).collect();
                slots = pool.iter().map(|d| ((DEVICE_FILL * d.1 / largest).floor() as usize).max(1)).sum();
                // If every static case's explicit device set covers all pool devices, concurrent cases would
                // serialize on the overlapping GPU set anyway (even if `auto > 0.0`).
                if demands.iter().all(|(_, ex)| !ex.is_empty() && pool.iter().all(|d| ex.iter().any(|e| e.0 == d.0))) {
                    slots = 1;
                }
            }
        }
        let cfd_serial = has_cfd && pool.is_empty();
        // Anti-oversubscription performance tuning on macOS: sparse direct solvers used by FEA,
        // magnetics, PDE, solid mechanics, and WBM acoustics invoke Apple Accelerate's Grand Central
        // Dispatch thread pool internally, so running one worker per core thrashes GCD during
        // multi-case sweeps. Override explicitly via `OMP_MAX_PARALLEL_CASES`.
        let has_sparse_solver = project.components.iter().any(|c| {
            let k = c.kind.as_str();
            matches!(k, "fe_line" | "fe_shell" | "fe_solid")
                || k.starts_with("mag_domain_")
                || k.starts_with("pde_")
                || k.starts_with("solid_")
                || k.starts_with("wbm_")
        });
        let by_cores_tuned =
            if cfg!(target_os = "macos") && has_sparse_solver { by_cores.min((cores / 3).max(1)) } else { by_cores };
        let workers_before_ram = match max_parallel {
            Some(n) => ncases.min(n),
            None if cfd_serial => 1,
            None if has_cfd => ncases.min(slots).min(by_cores_tuned),
            None => ncases.min(by_cores_tuned),
        }
        .max(1);
        // Anti-OOM performance tuning: cap concurrent cases so `workers * est_case_ram <= 75%` of
        // available RAM unless the user explicitly overrides concurrency via `OMP_MAX_PARALLEL_CASES`.
        let mut est_case_ram_bytes = 0u64;
        let mut workers = workers_before_ram;
        let mut ram_capped = false;
        if max_parallel.is_none()
            && workers_before_ram > 1
            && let Some(avail) = avail_ram_bytes
            && avail > 0
        {
            est_case_ram_bytes = crate::preflight::estimate_case_ram_bytes(project, 0);
            if est_case_ram_bytes > 0 {
                let budget = ((avail as f64) * 0.75) as u64;
                let by_ram = ((budget / est_case_ram_bytes) as usize).max(1);
                if by_ram < workers_before_ram {
                    workers = by_ram;
                    ram_capped = true;
                }
            }
        }
        if workers == 1 {
            // a case that runs alone keeps the helper's own choice of the fastest device
            pool.clear();
        }
        let threads = if fixed == 0 && workers > 1 {
            let share = (cores / workers).max(1);
            let multicore = assemble::use_multicore(project);
            // same rule as assemble::assemble: all cores, or one thread per 250 colliding bodies (2..8) for Chrono::Multicore,
            // strictly bounded by `share = cores / workers` so `workers * threads <= cores` (no oversubscription).
            let auto = if multicore {
                (assemble::multicore_compatible(project).unwrap_or(0) / 250).clamp(2, 8).min(cores)
            } else {
                cores
            };
            Some(auto.min(share))
        } else {
            None
        };
        CasePlan {
            workers,
            threads,
            cores,
            devices: pool,
            cfd_serial: cfd_serial && max_parallel.is_none(),
            ram_capped,
            est_case_ram_bytes,
        }
    }

    /// Threads one running case may use for work of its own outside the Chrono system (the chunks of a
    /// frequency sweep): all cores for a case that runs alone, else its share of them.
    pub fn thread_budget(&self) -> usize {
        if self.workers > 1 { (self.cores / self.workers).max(1) } else { self.cores }
    }

    /// One line for the log that says how the `ncases` cases share the machine.
    pub fn describe(&self, ncases: usize, limit: Option<usize>) -> String {
        let at_once = self.workers.min(ncases);
        let mut s = format!("{ncases} cases, {at_once} at a time");
        s += &match self.threads {
            Some(t) if at_once > 1 => format!(", up to {t} OpenMP thread(s) each"),
            _ if at_once > 1 => ", OpenMP threads as the study says".to_string(),
            _ => String::new(),
        };
        if !self.devices.is_empty() {
            let list: Vec<String> =
                self.devices.iter().map(|d| format!("{} ({} MB)", d.0, (d.1 / 1048576.0).round())).collect();
            s += &format!(", CFD lattices spread over the compute devices {}", list.join(", "));
        } else if self.cfd_serial {
            s += ", one after the other because the CFD domains share one compute device";
        }
        if self.ram_capped && self.est_case_ram_bytes > 0 {
            s += &format!(
                ", capped by available host RAM (~{}/case; override with {MAX_PARALLEL_CASES_ENV})",
                crate::preflight::format_bytes(self.est_case_ram_bytes)
            );
        }
        if let Some(n) = limit {
            s += &format!(" ({MAX_PARALLEL_CASES_ENV} = {n})");
        }
        s
    }
}

/// Device memory booked by the cases that are running: [`CasePlan::devices`] decides which device a case with
/// CFD domains gets, the one with the smallest share of its memory taken once the case's lattices are on it
/// (a device where they fit comes first). Cases that named a device themselves are booked there.
struct LedgerState {
    used: Vec<f64>,
    explicit_active: Vec<usize>,
    auto_active: Vec<usize>,
}

/// Device memory and exclusive explicit/multi-GPU device-set reservations booked by running cases.
struct DeviceLedger {
    state: std::sync::Mutex<LedgerState>,
    cv: std::sync::Condvar,
}

/// The booking of one running case, returned when the case ends.
struct DeviceLease<'a> {
    ledger: &'a DeviceLedger,
    charges: Vec<(usize, f64, bool)>,
    /// Device for the domains of the case that leave the choice to the program (None: no such domain).
    device: Option<i32>,
}

impl DeviceLedger {
    fn new(devices: &[(i32, f64)]) -> DeviceLedger {
        DeviceLedger {
            state: std::sync::Mutex::new(LedgerState {
                used: vec![0.0; devices.len()],
                explicit_active: vec![0; devices.len()],
                auto_active: vec![0; devices.len()],
            }),
            cv: std::sync::Condvar::new(),
        }
    }

    /// Books `auto` bytes on the least loaded device for free-choice domains and reserves every
    /// pool device named in `explicit`. Waits cleanly if any explicitly requested device (e.g.
    /// multi-GPU `devices = "0,1"` or intra-GPU `devices = "0,0"`) overlaps an active reservation,
    /// while disjoint device sets proceed concurrently. Returns `None` if `cancel` is set while waiting.
    fn lease(
        &self,
        devices: &[(i32, f64)],
        auto: f64,
        explicit: &[(i32, f64)],
        cancel: &AtomicBool,
    ) -> Option<DeviceLease<'_>> {
        let mut req_explicit: Vec<(usize, f64)> = vec![];
        for (id, bytes) in explicit {
            if let Some(k) = devices.iter().position(|d| d.0 == *id) {
                if let Some(entry) = req_explicit.iter_mut().find(|(ek, _)| *ek == k) {
                    entry.1 += *bytes;
                } else {
                    req_explicit.push((k, *bytes));
                }
            }
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut charges = vec![];
        let mut device = None;
        loop {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let explicit_free = req_explicit.iter().all(|&(k, _)| st.explicit_active[k] == 0 && st.auto_active[k] == 0);
            let auto_k = if auto > 0.0 {
                let req_bytes = |k: usize| req_explicit.iter().find(|(ek, _)| *ek == k).map_or(0.0, |x| x.1);
                let in_req = |k: usize| req_explicit.iter().any(|(ek, _)| *ek == k);
                let key = |k: usize| {
                    let after = st.used[k] + req_bytes(k) + auto;
                    (u8::from(after > DEVICE_FILL * devices[k].1), u8::from(in_req(k)), after / devices[k].1)
                };
                (0..devices.len())
                    .filter(|&k| st.explicit_active[k] == 0)
                    .min_by(|a, b| key(*a).partial_cmp(&key(*b)).unwrap_or(std::cmp::Ordering::Equal))
            } else {
                None
            };
            if explicit_free && (auto <= 0.0 || auto_k.is_some()) {
                for &(k, bytes) in &req_explicit {
                    st.used[k] += bytes;
                    st.explicit_active[k] += 1;
                    charges.push((k, bytes, true));
                }
                if let Some(k) = auto_k {
                    st.used[k] += auto;
                    st.auto_active[k] += 1;
                    charges.push((k, auto, false));
                    device = Some(devices[k].0);
                }
                return Some(DeviceLease { ledger: self, charges, device });
            }
            let (guard, _) =
                self.cv.wait_timeout(st, std::time::Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner());
            st = guard;
        }
    }
}

impl Drop for DeviceLease<'_> {
    fn drop(&mut self) {
        let mut st = self.ledger.state.lock().unwrap_or_else(|e| e.into_inner());
        for &(k, bytes, is_explicit) in &self.charges {
            st.used[k] = (st.used[k] - bytes).max(0.0);
            if is_explicit {
                st.explicit_active[k] = st.explicit_active[k].saturating_sub(1);
            } else {
                st.auto_active[k] = st.auto_active[k].saturating_sub(1);
            }
        }
        self.ledger.cv.notify_all();
    }
}

/// The user limit of cases at a time ([`MAX_PARALLEL_CASES_ENV`] or [`crate::exec::HardwareSettings`]).
fn max_parallel_cases() -> Option<usize> {
    std::env::var(MAX_PARALLEL_CASES_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|n| *n > 0)
        .or_else(|| {
            let n = crate::exec::hardware_settings().max_parallel_cases;
            (n > 0).then_some(n)
        })
}

/// GPUs the CFD helper finds (id, memory in MB) that cases of `project` can be spread over: empty without CFD
/// domains in a Transient study, without a helper or with a single GPU. `OMP_CFD_DEVICES=0,2` restricts the
/// pool to the listed ids (for machines whose GPUs differ a lot, e.g. an integrated one next to a discrete one);
/// without it the GPUs with at least half the memory of the largest one are used.
fn cfd_devices(project: &Project) -> Vec<(i32, u64)> {
    if project.study.kind != StudyKind::Transient || !project.components.iter().any(|c| c.kind == "cfd_domain") {
        return vec![];
    }
    let Some(all) = crate::cfd::link::device_info_list() else { return vec![] };
    match std::env::var(CFD_DEVICES_ENV)
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.trim().parse::<i32>().ok()).collect::<Vec<_>>())
    {
        Some(ids) if !ids.is_empty() => {
            all.iter().filter(|d| d.is_gpu && ids.contains(&d.id)).map(|d| (d.id, d.mem_mb)).collect()
        }
        _ => {
            let mut gpus = crate::cfd::helper::deduplicate_gpus(all);
            let big = gpus.iter().map(|d| d.1).max().unwrap_or(0);
            gpus.retain(|d| d.1 * 2 >= big);
            gpus
        }
    }
}

/// Runs the given cases, [`CasePlan::workers`] at a time (the others wait in line, in the order given), and
/// sends their progress, log lines, partial results ([`RunMsg::Begin`] and [`RunMsg::Update`] with `stream`)
/// and [`RunMsg::Done`] through `tx`, in the order the cases end. Returns when every case is done; setting
/// `cancel` stops the running cases, and the ones still waiting end as stopped without being assembled.
/// With several cases, the first one's log starts with the plan ([`CasePlan::describe`]), once per run.
///
/// Every case runs on its own thread with its own Chrono system, Cantera handles and CFD helper. All other
/// state shared between cases is either read-only after its creation or behind a lock (the assembly lock
/// in `assemble::assemble`, which a case gives up while its CFD helper starts, the property caches, the Cantera
/// handle table), so a case gives the same results as when it runs alone with the same OpenMP thread count.
/// The entry points of the application and of `omp-cli` all come through here, so they share the plan and the
/// environment variables ([`MAX_PARALLEL_CASES_ENV`], [`CFD_DEVICES_ENV`]).
pub fn run_cases(
    project: &Project,
    cases: &[usize],
    cancel: &AtomicBool,
    tx: &std::sync::mpsc::Sender<RunMsg>,
    stream: bool,
) {
    run_cases_with_mode(project, cases, EvalMode::Full, cancel, tx, stream);
}

/// Like [`run_cases`], executing each case with an explicit [`EvalMode`] (`EvalMode::Full` or
/// `EvalMode::KpiOnly`).
pub fn run_cases_with_mode(
    project: &Project,
    cases: &[usize],
    mode: EvalMode,
    cancel: &AtomicBool,
    tx: &std::sync::mpsc::Sender<RunMsg>,
    stream: bool,
) {
    if cases.is_empty() {
        return;
    }
    // subassemblies: the plan uses case 0's flat model; when swappable-fidelity variants exist,
    // keep `project` unflattened so each case worker resolves its own fidelity variant per case.
    let has_fidelity_variants = project.subs.iter().any(|d| !d.variants.is_empty());
    let flat;
    let plan_project = match crate::subassembly::flatten_for_run_case(project, cases[0]) {
        Ok(Some(f)) => {
            flat = f;
            &flat
        }
        Ok(None) => project,
        Err(e) => {
            for &case in cases {
                let mut r = empty_result(project, case);
                r.error = Some(format!("the model is not valid:\n  • subassembly: {e}"));
                let _ = tx.send(RunMsg::Done(Box::new(r)));
            }
            return;
        }
    };
    let project = if has_fidelity_variants { project } else { plan_project };
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let limit = max_parallel_cases();
    let devices = if cases.len() > 1 { cfd_devices(plan_project) } else { vec![] };
    let plan = CasePlan::with_devices(plan_project, cases.len(), cores, limit, &devices);
    if cases.len() > 1 {
        let _ = tx.send(RunMsg::Log {
            case: cases[0],
            line: format!("[{}] {}", wall_clock(), plan.describe(cases.len(), limit)),
        });
    }
    emit_preflight_warnings(plan_project, cases, &mut |line| {
        let _ = tx.send(RunMsg::Log { case: cases[0], line: format!("[{}] {line}", wall_clock()) });
    });
    let next = std::sync::atomic::AtomicUsize::new(0);
    let remaining = std::sync::atomic::AtomicUsize::new(cases.len());
    let ledger = DeviceLedger::new(&plan.devices);
    let has_mission = cases.len() > 1 && project.components.iter().any(|c| c.kind == "ctl_life_mission");
    if has_mission {
        // Buffer only RunMsg::Done while streaming Progress/Log/Begin/Update live to `tx`,
        // then run multi-case mission aggregation once all active cases finish.
        let (inner_tx, inner_rx) = std::sync::mpsc::channel::<RunMsg>();
        let mut done: Vec<CaseResult> = Vec::with_capacity(cases.len());
        std::thread::scope(|s| {
            let mut spawned = 0usize;
            for w in 0..plan.workers {
                let itx = inner_tx.clone();
                let next = &next;
                let remaining = &remaining;
                let plan = &plan;
                let ledger = &ledger;
                match std::thread::Builder::new()
                    .name(format!("omp-case-worker-{w}"))
                    .stack_size(64 << 20)
                    .spawn_scoped(s, move || {
                        case_worker(project, cases, mode, next, remaining, cancel, &itx, stream, plan, ledger)
                    }) {
                    Ok(_) => spawned += 1,
                    Err(e) => {
                        eprintln!(
                            "warning: failed to spawn omp-case-worker-{w} ({e}); continuing with {spawned} worker(s)"
                        );
                        break;
                    }
                }
            }
            if spawned == 0 {
                case_worker(project, cases, mode, &next, &remaining, cancel, &inner_tx, stream, &plan, &ledger);
            }
            drop(inner_tx);
            while let Ok(msg) = inner_rx.recv() {
                match msg {
                    RunMsg::Done(r) => done.push(*r),
                    other => {
                        let _ = tx.send(other);
                    }
                }
            }
        });
        done.sort_by_key(|r| r.case);
        for line in crate::life::mission::finalize_mission_profiles(project, &mut done) {
            let _ = tx.send(RunMsg::Log { case: cases[0], line });
        }
        for r in done {
            let _ = tx.send(RunMsg::Done(Box::new(r)));
        }
    } else {
        std::thread::scope(|s| {
            let mut spawned = 0usize;
            for w in 0..plan.workers {
                let tx = tx.clone();
                let next = &next;
                let remaining = &remaining;
                let plan = &plan;
                let ledger = &ledger;
                match std::thread::Builder::new()
                    .name(format!("omp-case-worker-{w}"))
                    .stack_size(64 << 20)
                    .spawn_scoped(s, move || {
                        case_worker(project, cases, mode, next, remaining, cancel, &tx, stream, plan, ledger)
                    }) {
                    Ok(_) => spawned += 1,
                    Err(e) => {
                        eprintln!(
                            "warning: failed to spawn omp-case-worker-{w} ({e}); continuing with {spawned} worker(s)"
                        );
                        break;
                    }
                }
            }
            if spawned == 0 {
                case_worker(project, cases, mode, &next, &remaining, cancel, tx, stream, &plan, &ledger);
            }
        });
    }
}

/// Dynamic per-case CPU thread budget when `remaining` unfinished cases share `plan`.
///
/// While at least `plan.workers` cases remain unfinished, each case receives `cores / workers`.
/// As the sweep drains to its final straggler cases (`remaining < plan.workers`), newly starting
/// cases scale up to `cores / remaining` without oversubscribing `cores` because every running
/// case is still counted in `remaining`.
pub(crate) fn dynamic_case_budget(plan: &CasePlan, remaining: usize) -> usize {
    let concurrent = remaining.min(plan.workers).max(1);
    (plan.cores / concurrent).max(1)
}

struct RemainingGuard<'a>(&'a std::sync::atomic::AtomicUsize);

impl Drop for RemainingGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// One worker of [`run_cases`]: takes the next waiting case until none is left.
#[allow(clippy::too_many_arguments)]
fn case_worker(
    project: &Project,
    cases: &[usize],
    mode: EvalMode,
    next: &std::sync::atomic::AtomicUsize,
    remaining: &std::sync::atomic::AtomicUsize,
    cancel: &AtomicBool,
    tx: &std::sync::mpsc::Sender<RunMsg>,
    stream: bool,
    plan: &CasePlan,
    ledger: &DeviceLedger,
) {
    loop {
        let k = next.fetch_add(1, Ordering::Relaxed);
        let Some(&ci) = cases.get(k) else { return };
        let rem_guard = RemainingGuard(remaining);
        let res = if cancel.load(Ordering::Relaxed) {
            let mut r = empty_result(project, ci);
            r.error = Some(STOPPED.to_string());
            r.log = vec![format!("[{}] run {STOPPED} before the case started", wall_clock())];
            r
        } else {
            let budget = dynamic_case_budget(plan, remaining.load(Ordering::Acquire));
            let tx2 = tx.clone();
            let mut prog = move |f: f32| {
                let _ = tx2.send(RunMsg::Progress { case: ci, frac: f });
            };
            let tx3 = tx.clone();
            let mut live = move |l: &str| {
                let _ = tx3.send(RunMsg::Log { case: ci, line: l.to_string() });
            };
            let tx4 = tx.clone();
            let mut sink = move |m: LiveMsg| {
                let _ = tx4.send(match m {
                    LiveMsg::Begin(r) => RunMsg::Begin(r),
                    LiveMsg::Update(u) => RunMsg::Update { case: ci, upd: Box::new(u) },
                });
            };
            // the compute device of the case's CFD domains that name none, booked until the case ends
            let lease = if !plan.devices.is_empty() {
                let (auto, explicit) = crate::cfd::link::lattice_demand(project, ci);
                match ledger.lease(&plan.devices, auto, &explicit, cancel) {
                    Some(l) => Some(l),
                    None => {
                        let mut r = empty_result(project, ci);
                        r.error = Some(STOPPED.to_string());
                        r.log = vec![format!("[{}] run {STOPPED} while waiting for a compute device", wall_clock())];
                        drop(rem_guard);
                        let _ = tx.send(RunMsg::Done(Box::new(r)));
                        continue;
                    }
                }
            } else {
                None
            };
            crate::cfd::link::set_case_device(lease.as_ref().and_then(|l| l.device));
            // a panic of one case must not take the waiting cases down with it
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _in_run_cases = InRunCasesGuard::enter();
                let _blas_guard = (plan.workers > 1 && budget == 1).then(crate::exec::BlasSingleThreadGuard::enter);
                with_thread_budget(Some(budget), || {
                    run_case_with_mode(
                        project,
                        ci,
                        mode,
                        cancel,
                        &mut prog,
                        &mut live,
                        if stream { Some(&mut sink) } else { None },
                    )
                })
            }))
            .unwrap_or_else(|e| {
                let what = e
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| e.downcast_ref::<String>().cloned())
                    .unwrap_or_default();
                let mut r = empty_result(project, ci);
                r.error = Some(format!("the run stopped on an internal error: {what}"));
                r
            });
            crate::cfd::link::set_case_device(None);
            drop(lease);
            r
        };
        drop(rem_guard);
        let _ = tx.send(RunMsg::Done(Box::new(res)));
    }
}

/// Optional per-study hints for dynamic evaluation batches ([`run_eval_single_with_options`],
/// [`run_eval_batch_map_with_options`], [`run_eval_async_map_with_options`]).
#[derive(Clone, Debug)]
pub struct EvalOptions {
    /// When `Some`, transient `EvalMode::KpiOnly` runs evaluate only the named channel queries.
    pub selected_channels: Option<Arc<Vec<String>>>,
    /// When `false` and `req.mode == EvalMode::KpiOnly`, skips unconditional post-run CAD / DFM /
    /// workcell geometry KPI evaluation (still always computed for `EvalMode::Full`).
    pub compute_cad_kpis: bool,
}

impl Default for EvalOptions {
    fn default() -> Self {
        Self { selected_channels: None, compute_cad_kpis: true }
    }
}

/// Request for a dynamic parameter-override evaluation (used by optimization and Monte Carlo UQ).
#[derive(Clone, Debug)]
pub struct EvalRequest {
    pub id: usize,
    pub overrides: Vec<(String, f64)>,
    pub mode: EvalMode,
}

/// Result of one [`EvalRequest`].
#[derive(Clone, Debug)]
pub struct EvalOutcome {
    pub id: usize,
    pub result: CaseResult,
}

/// Live progress and completion messages emitted by [`run_eval_batch`].
pub enum EvalMsg {
    Progress { id: usize, frac: f32 },
    Done(Box<EvalOutcome>),
}

fn error_result(project: &Project, msg: String) -> CaseResult {
    let mut r = empty_result(project, 0);
    r.error = Some(msg);
    r
}

fn stopped_eval_result(project: &Project) -> CaseResult {
    let mut r = error_result(project, STOPPED.to_string());
    r.log = vec![format!("[{}] run {STOPPED} before the case started", wall_clock())];
    r
}

struct CaseDeviceGuard<'a> {
    _lease: Option<DeviceLease<'a>>,
}

impl Drop for CaseDeviceGuard<'_> {
    fn drop(&mut self) {
        crate::cfd::link::set_case_device(None);
    }
}

fn prepare_eval_project(project: &Project) -> Result<Project, String> {
    let has_fidelity_variants = project.subs.iter().any(|d| !d.variants.is_empty());
    let flat = match crate::subassembly::flatten_for_run(project) {
        Ok(Some(flat)) => flat,
        Ok(None) => project.clone(),
        Err(e) => return Err(format!("the model is not valid:\n  • subassembly: {e}")),
    };
    let issues = crate::validate::validate(&flat);
    let errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(&flat)).collect();
    if !errors.is_empty() {
        return Err(format!("the model is not valid:\n  • {}", errors.join("\n  • ")));
    }
    let mut base = if has_fidelity_variants { project.clone() } else { flat };
    // Strip optimization/MC/inverse definitions so worker clones do not deep-copy them per evaluation.
    base.opt = None;
    base.mc = None;
    base.inverse = None;
    Ok(base)
}

#[allow(clippy::too_many_arguments)]
fn eval_one(
    project: &Project,
    req: &EvalRequest,
    selected_channels: Option<&[String]>,
    compute_cad_kpis: bool,
    cancel: &AtomicBool,
    plan: &CasePlan,
    ledger: &DeviceLedger,
    tx: Option<&std::sync::mpsc::Sender<EvalMsg>>,
    skip_validate: bool,
) -> EvalOutcome {
    let result = if cancel.load(Ordering::Relaxed) {
        stopped_eval_result(project)
    } else {
        let req_id = req.id;
        let mode = req.mode;
        // remote workers (OMP_REMOTE_WORKERS or <config>/cloud/workers.json): the worker applies the overrides to case 0
        // of the unmodified project; any transport error falls through to the local run
        if let Some(pool) = crate::cloud::remote_pool()
            && let Ok(r) = pool.eval(project, 0, &req.overrides, mode, cancel)
        {
            return EvalOutcome { id: req.id, result: r };
        }
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut eval_proj = project.clone();
            eval_proj.cases = eval_proj.cases.with_overrides(0, &req.overrides);
            let lease = if !plan.devices.is_empty() {
                let (auto, explicit) = crate::cfd::link::lattice_demand(&eval_proj, 0);
                match ledger.lease(&plan.devices, auto, &explicit, cancel) {
                    Some(l) => Some(l),
                    None => return stopped_eval_result(project),
                }
            } else {
                None
            };
            crate::cfd::link::set_case_device(lease.as_ref().and_then(|l| l.device));
            let _dev_guard = CaseDeviceGuard { _lease: lease };
            let mut prog = |f: f32| {
                if let Some(tx) = tx {
                    let _ = tx.send(EvalMsg::Progress { id: req_id, frac: f });
                }
            };
            let already_flat = !eval_proj.subs.iter().any(|d| !d.variants.is_empty());
            run_case_impl(
                &eval_proj,
                0,
                mode,
                selected_channels,
                compute_cad_kpis,
                skip_validate,
                already_flat,
                cancel,
                &mut prog,
                &mut |_| {},
                None,
            )
        }))
        .unwrap_or_else(|e| {
            let what = e
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| e.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            error_result(project, format!("the run stopped on an internal error: {what}"))
        })
    };
    EvalOutcome { id: req.id, result }
}

/// Number of parallel case workers [`CasePlan`] allocates for `project` up to `max_jobs`
/// concurrent evaluations (respecting `OMP_MAX_PARALLEL_CASES`, OpenMP thread counts, and CFD devices).
pub fn eval_worker_count(project: &Project, max_jobs: usize) -> usize {
    if max_jobs == 0 {
        return 0;
    }
    let flat;
    let project = match crate::subassembly::flatten_for_run(project) {
        Ok(Some(f)) => {
            flat = f;
            &flat
        }
        _ => project,
    };
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let limit = max_parallel_cases();
    let devices = if max_jobs > 1 { cfd_devices(project) } else { vec![] };
    CasePlan::with_devices(project, max_jobs, cores, limit, &devices).workers
}

/// Evaluates a single [`EvalRequest`] on a flattened clone of `project` with case-parameter
/// overrides applied without mutating `project`.
pub fn run_eval_single(project: &Project, req: &EvalRequest, cancel: &AtomicBool) -> CaseResult {
    run_eval_single_with_options(project, req, &EvalOptions::default(), cancel)
}

/// Like [`run_eval_single`], applying [`EvalOptions`] channel and CAD-KPI filters.
pub fn run_eval_single_with_options(
    project: &Project,
    req: &EvalRequest,
    opts: &EvalOptions,
    cancel: &AtomicBool,
) -> CaseResult {
    let base = match prepare_eval_project(project) {
        Ok(b) => b,
        Err(msg) => return error_result(project, msg),
    };
    let plan = CasePlan::new(&base, 1, 1, Some(1));
    let ledger = DeviceLedger::new(&plan.devices);
    let sel_ref = opts.selected_channels.as_deref().map(Vec::as_slice);
    eval_one(&base, req, sel_ref, opts.compute_cad_kpis, cancel, &plan, &ledger, None, true).result
}

/// Evaluation threads: the local case workers, or more when remote workers offer more slots (each thread then
/// mostly waits on a remote job).
fn eval_thread_count(plan: &CasePlan, n_reqs: usize) -> usize {
    let remote = crate::cloud::remote_pool().map(|p| p.capacity()).unwrap_or(0);
    remote.min(n_reqs).max(plan.workers)
}

/// Evaluates a batch of [`EvalRequest`]s in parallel and reduces each [`EvalOutcome`] inside
/// the worker thread before dropping the full [`CaseResult`].
pub fn run_eval_batch_map<T: Send>(
    project: &Project,
    reqs: &[EvalRequest],
    cancel: &AtomicBool,
    tx: Option<&std::sync::mpsc::Sender<EvalMsg>>,
    reduce: impl Fn(usize, &EvalRequest, EvalOutcome) -> T + Sync,
) -> Vec<T> {
    run_eval_batch_map_selected(project, reqs, None, cancel, tx, reduce)
}

/// Like [`run_eval_batch_map`], optionally restricting transient `EvalMode::KpiOnly` channel
/// evaluation to `selected_channels`.
pub fn run_eval_batch_map_selected<T: Send>(
    project: &Project,
    reqs: &[EvalRequest],
    selected_channels: Option<Arc<Vec<String>>>,
    cancel: &AtomicBool,
    tx: Option<&std::sync::mpsc::Sender<EvalMsg>>,
    reduce: impl Fn(usize, &EvalRequest, EvalOutcome) -> T + Sync,
) -> Vec<T> {
    let opts = EvalOptions { selected_channels, compute_cad_kpis: true };
    run_eval_batch_map_with_options(project, reqs, &opts, cancel, tx, reduce)
}

/// Like [`run_eval_batch_map`], applying [`EvalOptions`] channel and CAD-KPI filters.
pub fn run_eval_batch_map_with_options<T: Send>(
    project: &Project,
    reqs: &[EvalRequest],
    opts: &EvalOptions,
    cancel: &AtomicBool,
    tx: Option<&std::sync::mpsc::Sender<EvalMsg>>,
    reduce: impl Fn(usize, &EvalRequest, EvalOutcome) -> T + Sync,
) -> Vec<T> {
    if reqs.is_empty() {
        return vec![];
    }
    let base = match prepare_eval_project(project) {
        Ok(b) => b,
        Err(msg) => {
            return reqs
                .iter()
                .enumerate()
                .map(|(k, req)| {
                    let out = EvalOutcome { id: req.id, result: error_result(project, msg.clone()) };
                    if let Some(tx) = tx {
                        let _ = tx.send(EvalMsg::Done(Box::new(out.clone())));
                    }
                    reduce(k, req, out)
                })
                .collect();
        }
    };
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let limit = max_parallel_cases();
    let devices = if reqs.len() > 1 { cfd_devices(&base) } else { vec![] };
    let plan = CasePlan::with_devices(&base, reqs.len(), cores, limit, &devices);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let remaining = std::sync::atomic::AtomicUsize::new(reqs.len());
    let ledger = DeviceLedger::new(&plan.devices);
    let slots: Vec<Mutex<Option<T>>> = (0..reqs.len()).map(|_| Mutex::new(None)).collect();
    let sel_ref = opts.selected_channels.as_deref().map(Vec::as_slice);
    let compute_cad_kpis = opts.compute_cad_kpis;
    std::thread::scope(|s| {
        let mut spawned = 0usize;
        for w in 0..eval_thread_count(&plan, reqs.len()) {
            let next = &next;
            let remaining = &remaining;
            let base = &base;
            let plan = &plan;
            let ledger = &ledger;
            let slots = &slots;
            let reduce = &reduce;
            let tx = tx.cloned();
            match std::thread::Builder::new().name(format!("omp-eval-worker-{w}")).stack_size(64 << 20).spawn_scoped(
                s,
                move || {
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(req) = reqs.get(k) else { return };
                        let rem_guard = RemainingGuard(remaining);
                        let budget = dynamic_case_budget(plan, remaining.load(Ordering::Acquire));
                        let out = with_thread_budget(Some(budget), || {
                            eval_one(base, req, sel_ref, compute_cad_kpis, cancel, plan, ledger, tx.as_ref(), true)
                        });
                        drop(rem_guard);
                        if let Some(tx) = tx.as_ref() {
                            let _ = tx.send(EvalMsg::Done(Box::new(out.clone())));
                        }
                        let val = reduce(k, req, out);
                        *slots[k].lock().unwrap_or_else(|e| e.into_inner()) = Some(val);
                    }
                },
            ) {
                Ok(_) => spawned += 1,
                Err(e) => {
                    eprintln!(
                        "warning: failed to spawn omp-eval-worker-{w} ({e}); continuing with {spawned} worker(s)"
                    );
                    break;
                }
            }
        }
        if spawned == 0 {
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(req) = reqs.get(k) else { break };
                let rem_guard = RemainingGuard(&remaining);
                let budget = dynamic_case_budget(&plan, remaining.load(Ordering::Acquire));
                let out = with_thread_budget(Some(budget), || {
                    eval_one(&base, req, sel_ref, compute_cad_kpis, cancel, &plan, &ledger, tx, true)
                });
                drop(rem_guard);
                if let Some(tx) = tx {
                    let _ = tx.send(EvalMsg::Done(Box::new(out.clone())));
                }
                let val = reduce(k, req, out);
                *slots[k].lock().unwrap_or_else(|e| e.into_inner()) = Some(val);
            }
        }
    });
    slots
        .into_iter()
        .enumerate()
        .map(|(k, slot)| {
            slot.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap_or_else(|| {
                let out = EvalOutcome {
                    id: reqs[k].id,
                    result: error_result(&base, "the run stopped on an internal error".to_string()),
                };
                reduce(k, &reqs[k], out)
            })
        })
        .collect()
}

/// Evaluates a batch of [`EvalRequest`]s in parallel using [`CasePlan::with_devices`] and
/// [`DeviceLedger`], flattening subassemblies once and returning outcomes in input order.
pub fn run_eval_batch(
    project: &Project,
    reqs: &[EvalRequest],
    cancel: &AtomicBool,
    tx: Option<&std::sync::mpsc::Sender<EvalMsg>>,
) -> Vec<EvalOutcome> {
    run_eval_batch_map(project, reqs, cancel, tx, |_, _, out| out)
}

/// Evaluates `initial` requests dynamically across `workers` scoped threads; each worker
/// applies `reduce(&req, outcome) -> T` before dropping the full [`CaseResult`], and sends `T`
/// to `on_complete` on the driver thread.
pub fn run_eval_async_map<T: Send>(
    project: &Project,
    max_workers: Option<usize>,
    cancel: &AtomicBool,
    initial: Vec<EvalRequest>,
    reduce: impl Fn(&EvalRequest, EvalOutcome) -> T + Sync,
    on_complete: impl FnMut(T) -> Vec<EvalRequest>,
) {
    run_eval_async_map_selected(project, max_workers, None, cancel, initial, reduce, on_complete)
}

/// Like [`run_eval_async_map`], optionally restricting transient `EvalMode::KpiOnly` channel
/// evaluation to `selected_channels`.
pub fn run_eval_async_map_selected<T: Send>(
    project: &Project,
    max_workers: Option<usize>,
    selected_channels: Option<Arc<Vec<String>>>,
    cancel: &AtomicBool,
    initial: Vec<EvalRequest>,
    reduce: impl Fn(&EvalRequest, EvalOutcome) -> T + Sync,
    on_complete: impl FnMut(T) -> Vec<EvalRequest>,
) {
    let opts = EvalOptions { selected_channels, compute_cad_kpis: true };
    run_eval_async_map_with_options(project, max_workers, &opts, cancel, initial, reduce, on_complete);
}

/// Like [`run_eval_async_map`], applying [`EvalOptions`] channel and CAD-KPI filters.
pub fn run_eval_async_map_with_options<T: Send>(
    project: &Project,
    max_workers: Option<usize>,
    opts: &EvalOptions,
    cancel: &AtomicBool,
    initial: Vec<EvalRequest>,
    reduce: impl Fn(&EvalRequest, EvalOutcome) -> T + Sync,
    mut on_complete: impl FnMut(T) -> Vec<EvalRequest>,
) {
    if initial.is_empty() {
        return;
    }
    let base = match prepare_eval_project(project) {
        Ok(b) => b,
        Err(msg) => {
            for req in initial {
                let out = EvalOutcome { id: req.id, result: error_result(project, msg.clone()) };
                let _ = on_complete(reduce(&req, out));
            }
            return;
        }
    };
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let cap = max_workers.map(|w| w.max(1)).unwrap_or(usize::MAX);
    let limit = match (max_workers, max_parallel_cases()) {
        (Some(a), Some(b)) => Some(a.min(b).max(1)),
        (Some(a), None) => Some(a.max(1)),
        (None, b) => b,
    };
    let devices = if cap > 1 { cfd_devices(&base) } else { vec![] };
    let plan = CasePlan::with_devices(&base, cap, cores, limit, &devices);

    struct AsyncQueueState {
        pending: VecDeque<EvalRequest>,
        in_flight: usize,
        shutdown: bool,
    }
    struct ShutdownGuard<'a>(&'a Mutex<AsyncQueueState>, &'a Condvar);
    impl Drop for ShutdownGuard<'_> {
        fn drop(&mut self) {
            let mut st = self.0.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            self.1.notify_all();
        }
    }
    struct InFlightGuard<'a> {
        mu: &'a Mutex<AsyncQueueState>,
        cv: &'a Condvar,
        armed: bool,
    }
    impl Drop for InFlightGuard<'_> {
        fn drop(&mut self) {
            if self.armed {
                let mut st = self.mu.lock().unwrap_or_else(|e| e.into_inner());
                st.in_flight = st.in_flight.saturating_sub(1);
                if st.pending.is_empty() && st.in_flight == 0 {
                    st.shutdown = true;
                    self.cv.notify_all();
                }
            }
        }
    }

    let mu = Mutex::new(AsyncQueueState { pending: VecDeque::from(initial), in_flight: 0, shutdown: false });
    let cv = Condvar::new();
    let ledger = DeviceLedger::new(&plan.devices);
    let (tx, rx) = std::sync::mpsc::channel::<T>();
    let sel_ref = opts.selected_channels.as_deref().map(Vec::as_slice);
    let compute_cad_kpis = opts.compute_cad_kpis;

    std::thread::scope(|s| {
        let _shutdown_guard = ShutdownGuard(&mu, &cv);
        let mut spawned = 0usize;
        for w in 0..eval_thread_count(&plan, cap) {
            let mu = &mu;
            let cv = &cv;
            let base = &base;
            let plan = &plan;
            let ledger = &ledger;
            let reduce = &reduce;
            let tx = tx.clone();
            match std::thread::Builder::new().name(format!("omp-eval-async-{w}")).stack_size(64 << 20).spawn_scoped(
                s,
                move || {
                    loop {
                        let (req, rem_now) = {
                            let mut st = mu.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if st.shutdown || cancel.load(Ordering::Relaxed) {
                                    return;
                                }
                                if let Some(req) = st.pending.pop_front() {
                                    st.in_flight += 1;
                                    let rem = st.pending.len() + st.in_flight;
                                    break (req, rem);
                                }
                                let (guard, _) = cv
                                    .wait_timeout(st, std::time::Duration::from_millis(50))
                                    .unwrap_or_else(|e| e.into_inner());
                                st = guard;
                            }
                        };
                        let mut flight = InFlightGuard { mu, cv, armed: true };
                        let budget = dynamic_case_budget(plan, rem_now);
                        let out = with_thread_budget(Some(budget), || {
                            eval_one(base, &req, sel_ref, compute_cad_kpis, cancel, plan, ledger, None, true)
                        });
                        let mapped = reduce(&req, out);
                        if tx.send(mapped).is_ok() {
                            flight.armed = false;
                        }
                    }
                },
            ) {
                Ok(_) => spawned += 1,
                Err(e) => {
                    eprintln!("warning: failed to spawn omp-eval-async-{w} ({e}); continuing with {spawned} worker(s)");
                    break;
                }
            }
        }
        drop(tx);

        if spawned == 0 {
            loop {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let req = {
                    let mut st = mu.lock().unwrap_or_else(|e| e.into_inner());
                    st.pending.pop_front()
                };
                let Some(req) = req else { break };
                let budget = dynamic_case_budget(&plan, 1);
                let out = with_thread_budget(Some(budget), || {
                    eval_one(&base, &req, sel_ref, compute_cad_kpis, cancel, &plan, &ledger, None, true)
                });
                let mapped = reduce(&req, out);
                let more = on_complete(mapped);
                if !more.is_empty() {
                    let mut st = mu.lock().unwrap_or_else(|e| e.into_inner());
                    st.pending.extend(more);
                }
            }
            return;
        }

        while let Ok(mapped) = rx.recv() {
            let more = on_complete(mapped);
            let mut st = mu.lock().unwrap_or_else(|e| e.into_inner());
            st.in_flight = st.in_flight.saturating_sub(1);
            if cancel.load(Ordering::Relaxed) {
                st.shutdown = true;
                cv.notify_all();
                break;
            }
            if !more.is_empty() {
                st.pending.extend(more);
                cv.notify_all();
            } else if st.pending.is_empty() && st.in_flight == 0 {
                st.shutdown = true;
                cv.notify_all();
                break;
            }
        }
    });
}

/// Evaluates `initial` requests dynamically across `workers` scoped threads; each completed
/// [`EvalOutcome`] is passed to `on_complete` on the driver thread, which may enqueue additional
/// [`EvalRequest`]s until the queue is empty and `in_flight == 0` or `cancel` is set.
pub fn run_eval_async(
    project: &Project,
    max_workers: Option<usize>,
    cancel: &AtomicBool,
    initial: Vec<EvalRequest>,
    on_complete: impl FnMut(EvalOutcome) -> Vec<EvalRequest>,
) {
    run_eval_async_map(project, max_workers, cancel, initial, |_, out| out, on_complete);
}

/// Builds the model at t = 0 without running it (3D preview while editing): visuals,
/// initial snapshot, resolved joint locations and assembly messages.
pub struct Preview {
    pub visuals: Vec<Visual>,
    pub snap: Snapshot,
    pub resolved: Vec<(u32, String, [f64; 3])>,
    pub error: Option<String>,
    pub log: Vec<String>,
    pub size: f64,
    /// CFD domains: box outlines and flow arrows (themed), other lines, shaded wall faces and the extent of the boxes
    pub cfd: crate::cfd::scene::Scene,
}

pub fn preview(project: &Project) -> Preview {
    let flat;
    let project = match crate::subassembly::flatten_for_run(project) {
        Ok(Some(f)) => {
            flat = f;
            &flat
        }
        Ok(None) => project,
        Err(e) => {
            return Preview {
                visuals: vec![],
                snap: Snapshot::default(),
                resolved: vec![],
                error: Some(format!("subassembly: {e}")),
                log: vec![],
                size: 1.0,
                cfd: Default::default(),
            };
        }
    };
    let resolved = project.resolve_choice_params(0);
    let project = resolved.as_ref();
    match crate::cfd::link::without_helper(|| assemble::assemble(project, 0)) {
        Ok(mut b) => {
            // Initial assembly preview runs before `sim.setup()` / `SetupInitial()`; skip FE
            // stress and plasticity queries, which are zero at t = 0 and require initialized FEA state.
            let mut snap = snapshot_masked(
                &mut b,
                0.0,
                SnapshotMask { fe_stress: false, plastic: false, ..SnapshotMask::ALL },
            );
            let mut visuals = b.visuals.clone();
            let mut cfd = crate::cfd::scene::scene(project, 0, &|comp| {
                // the rigid body drawn for a component: its pose in the initial snapshot
                visuals.iter().find_map(|v| match v {
                    Visual::Body { id, comp: c, .. } if *c == comp => {
                        snap.bodies.get(*id as usize).map(|p| ([p[0], p[1], p[2]], [p[3], p[4], p[5], p[6]]))
                    }
                    _ => None,
                })
            });
            // the immersed objects and probes join the scene as extra bodies at their poses
            for sb in std::mem::take(&mut cfd.bodies) {
                let id = snap.bodies.len() as i32;
                snap.bodies.push(sb.pose);
                visuals.push(if sb.probe {
                    Visual::Marker {
                        at: Anchor { body: id, local: [0.0; 3] }, comp: sb.comp, name: sb.name, kind: '⌖'
                    }
                } else {
                    Visual::Body {
                        id,
                        comp: sb.comp,
                        shape: 4,
                        dims: [sb.reach; 3],
                        offset: [0.0; 3],
                        color: crate::cfd::scene::obj_rgb(sb.kind),
                        name: sb.name,
                        surf: sb.surf,
                    }
                });
            }
            let mut size = b.size;
            assemble::connectors::append_standalone_gear_previews(
                project,
                &mut visuals,
                &mut snap.bodies,
                &mut size,
            );
            Preview { visuals, snap, resolved: b.resolved.clone(), error: None, log: b.log.clone(), size, cfd }
        }
        Err(e) => {
            let mut visuals = Vec::new();
            let mut snap = Snapshot::default();
            let mut size = 0.0;
            assemble::connectors::append_standalone_gear_previews(
                project,
                &mut visuals,
                &mut snap.bodies,
                &mut size,
            );
            Preview {
                visuals,
                snap,
                resolved: vec![],
                error: Some(e),
                log: vec![],
                size: if size > 0.0 { size } else { 1.0 },
                cfd: Default::default(),
            }
        }
    }
}

/// A model file with (optionally) its simulation, optimization, and Monte Carlo results.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct SavedModel {
    pub format: String,
    pub project: Project,
    #[serde(default)]
    pub results: Vec<CaseResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opt_result: Option<crate::opt::schema::OptimizationResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mc_result: Option<crate::opt::schema::MonteCarloResult>,
}

fn is_default_axis_z_ref(v: &[f64; 3]) -> bool {
    *v == [0.0, 0.0, 1.0]
}

fn is_zero_v3_ref(v: &[f64; 3]) -> bool {
    *v == [0.0, 0.0, 0.0]
}

fn slice_is_empty<T>(s: &&[T]) -> bool {
    s.is_empty()
}

fn str_ref_is_empty(s: &&str) -> bool {
    s.is_empty()
}

#[derive(serde::Serialize)]
struct MagDomainVizMetaRef<'a> {
    comp: &'a str,
    axisymmetric: bool,
    depth: f64,
    #[serde(skip_serializing_if = "is_default_axis_z_ref")]
    axis: [f64; 3],
    #[serde(skip_serializing_if = "is_zero_v3_ref")]
    origin: [f64; 3],
    #[serde(skip_serializing_if = "is_zero_v3_ref")]
    motion_axis: [f64; 3],
    nodes: &'a [[f32; 2]],
    tris: &'a [[u32; 3]],
    elem_region: &'a [u32],
    region_names: &'a [String],
    region_kinds: &'a [crate::mag::viz::MagRegionKind],
    boundary_edges: &'a [[[f32; 2]; 2]],
    probes: &'a [crate::mag::viz::MagProbeViz],
    frames: &'a [crate::mag::viz::MagFrame],
}

#[derive(serde::Serialize)]
struct MagVizMetaRef<'a> {
    domains: Vec<MagDomainVizMetaRef<'a>>,
    #[serde(skip_serializing_if = "slice_is_empty")]
    cores: &'a [crate::mag::viz::CoreBhViz],
    #[serde(skip_serializing_if = "slice_is_empty")]
    islands: &'a [crate::mag::viz::MagIslandViz],
    #[serde(skip_serializing_if = "Option::is_none")]
    layout: &'a Option<crate::mag::viz::MagNetLayout>,
    #[serde(skip_serializing_if = "slice_is_empty")]
    devices: &'a [crate::mag::viz::MagDeviceViz],
    #[serde(skip_serializing_if = "str_ref_is_empty")]
    sweep_name: &'a str,
    #[serde(skip_serializing_if = "str_ref_is_empty")]
    sweep_unit: &'a str,
}

#[derive(serde::Serialize)]
struct Mag3dDomainVizMetaRef<'a> {
    comp: &'a str,
    verts: &'a [[f32; 3]],
    surf_tris: &'a [[u32; 3]],
    tets: &'a [[u32; 4]],
    elem_region: &'a [u32],
    region_names: &'a [String],
    #[serde(skip_serializing_if = "slice_is_empty")]
    probes: &'a [crate::mag::viz::MagProbe3dViz],
    #[serde(skip_serializing_if = "slice_is_empty")]
    coils: &'a [crate::mag::viz::MagCoil3dViz],
    frames: &'a [crate::mag::viz::Mag3dFrame],
}

#[derive(serde::Serialize)]
struct Mag3dVizMetaRef<'a> {
    domains: Vec<Mag3dDomainVizMetaRef<'a>>,
    #[serde(skip_serializing_if = "str_ref_is_empty")]
    sweep_name: &'a str,
    #[serde(skip_serializing_if = "str_ref_is_empty")]
    sweep_unit: &'a str,
}

/// Borrowed view of [`CaseResult`] with heavy binary payloads (`time`, `data`, `frames`, `flow_frames`,
/// `sensor_raw`, and `mag`/`mag_3d` domain frames) cleared so HDF5 metadata JSON stays compact and
/// never duplicates binary numeric datasets.
#[derive(serde::Serialize)]
struct CaseMetaRef<'a> {
    case: usize,
    case_name: &'a str,
    kind: StudyKind,
    channels: &'a [ChannelMeta],
    time: &'a [f64],
    data: &'a [Vec<f64>],
    frames: &'a [Snapshot],
    modes: &'a [Mode],
    spectra: &'a [Spectrum],
    visuals: &'a [Visual],
    arrows: &'a [assemble::ArrowMeta],
    fields: &'a [crate::wbm_link::FieldResult],
    metrics: &'a [(String, String, f64, String)],
    size: f64,
    log: &'a [String],
    error: &'a Option<String>,
    wall_time: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    solver_wall_time: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    simulated_time: Option<f64>,
    n_coords: (usize, usize, usize),
    field_name: &'a str,
    harmonics: &'a [Harmonic],
    #[serde(skip_serializing_if = "Option::is_none")]
    flow: &'a Option<crate::gas::viz::FlowLayout>,
    #[serde(skip_serializing_if = "slice_is_empty")]
    flow_frames: &'a [crate::gas::viz::FlowFrame],
    #[serde(skip_serializing_if = "slice_is_empty")]
    audio: &'a [crate::audio::Track],
    #[serde(skip_serializing_if = "slice_is_empty")]
    curves: &'a [Curve],
    #[serde(skip_serializing_if = "slice_is_empty")]
    pathways: &'a [crate::chem::PathGraph],
    #[serde(skip_serializing_if = "Option::is_none")]
    circ: &'a Option<crate::circuit::viz::CircuitViz>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mech: &'a Option<crate::mechviz::MechViz>,
    #[serde(skip_serializing_if = "Option::is_none")]
    therm: &'a Option<crate::thermviz::ThermViz>,
    #[serde(skip_serializing_if = "slice_is_empty")]
    vehicles: &'a [crate::vehicle::VehicleViz],
    #[serde(skip_serializing_if = "Option::is_none")]
    cfd: &'a Option<crate::cfd::viz::CfdViz>,
    #[serde(skip_serializing_if = "slice_is_empty")]
    nozzle_fields: &'a [crate::gas::nozzle_fv::FieldViz],
    #[serde(skip_serializing_if = "slice_is_empty")]
    pde_fields: &'a [crate::pde::field2d::PdeFieldViz],
    #[serde(skip_serializing_if = "Option::is_none")]
    mag: Option<MagVizMetaRef<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mag_3d: Option<Mag3dVizMetaRef<'a>>,
    #[serde(skip_serializing_if = "slice_is_empty")]
    sensor_raw: &'a [crate::sensors::SensorRawCapture],
    #[serde(skip_serializing_if = "Option::is_none")]
    audit: &'a Option<crate::audit::PhysicsAudit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    topopt: &'a Option<crate::topopt::TopOptStudyResult>,
    #[serde(skip_serializing_if = "slice_is_empty")]
    stress_tensors: &'a [StressTensorFrame],
    #[serde(skip_serializing_if = "slice_is_empty")]
    fe_volumes: &'a [FeVolumeCells],
    #[serde(skip_serializing_if = "slice_is_empty")]
    fatigue_maps: &'a [FatigueMapResult],
    #[serde(skip_serializing_if = "crate::result_store::DomainSections::is_empty")]
    sections: &'a crate::result_store::DomainSections,
}

pub(crate) fn serialize_case_meta_json(r: &CaseResult) -> Result<Vec<u8>, String> {
    let CaseResult {
        case,
        case_name,
        kind,
        channels,
        time: _,
        data: _,
        frames: _,
        modes,
        spectra,
        visuals,
        arrows,
        fields,
        metrics,
        size,
        log,
        error,
        wall_time,
        n_coords,
        field_name,
        harmonics,
        flow,
        flow_frames: _,
        audio,
        curves,
        pathways,
        circ,
        mech,
        therm,
        vehicles,
        cfd,
        nozzle_fields,
        pde_fields,
        mag,
        mag_3d,
        sensor_raw: _,
        audit,
        topopt,
        stress_tensors,
        fe_volumes,
        fatigue_maps,
        store: _,
        store_key: _,
        sections,
        solver_wall_time,
        simulated_time,
    } = r;
    let mag_meta = mag.as_ref().map(|mv| MagVizMetaRef {
        domains: mv
            .domains
            .iter()
            .map(|d| MagDomainVizMetaRef {
                comp: &d.comp,
                axisymmetric: d.axisymmetric,
                depth: d.depth,
                axis: d.axis,
                origin: d.origin,
                motion_axis: d.motion_axis,
                nodes: &d.nodes,
                tris: &d.tris,
                elem_region: &d.elem_region,
                region_names: &d.region_names,
                region_kinds: &d.region_kinds,
                boundary_edges: &d.boundary_edges,
                probes: &d.probes,
                frames: &[],
            })
            .collect(),
        cores: &mv.cores,
        islands: &mv.islands,
        layout: &mv.layout,
        devices: &mv.devices,
        sweep_name: &mv.sweep_name,
        sweep_unit: &mv.sweep_unit,
    });
    let mag_3d_meta = mag_3d.as_ref().map(|mv3| Mag3dVizMetaRef {
        domains: mv3
            .domains
            .iter()
            .map(|d| Mag3dDomainVizMetaRef {
                comp: &d.comp,
                verts: &d.verts,
                surf_tris: &d.surf_tris,
                tets: &d.tets,
                elem_region: &d.elem_region,
                region_names: &d.region_names,
                probes: &d.probes,
                coils: &d.coils,
                frames: &[],
            })
            .collect(),
        sweep_name: &mv3.sweep_name,
        sweep_unit: &mv3.sweep_unit,
    });
    let m = CaseMetaRef {
        case: *case,
        case_name,
        kind: *kind,
        channels,
        time: &[],
        data: &[],
        frames: &[],
        modes,
        spectra,
        visuals,
        arrows,
        fields,
        metrics,
        size: *size,
        log,
        error,
        wall_time: *wall_time,
        solver_wall_time: *solver_wall_time,
        simulated_time: *simulated_time,
        n_coords: *n_coords,
        field_name,
        harmonics,
        flow,
        flow_frames: &[],
        audio,
        curves,
        pathways,
        circ,
        mech,
        therm,
        vehicles,
        cfd,
        nozzle_fields,
        pde_fields,
        mag: mag_meta,
        mag_3d: mag_3d_meta,
        sensor_raw: &[],
        audit,
        topopt,
        stress_tensors,
        fe_volumes,
        fatigue_maps,
        sections,
    };
    serde_json::to_vec(&m).map_err(|e| format!("serialize case meta: {e}"))
}

/// Saves `project`; with results the file is compressed HDF5 / VTKHDF (`.ompr` / `.vtkhdf` / `.h5`),
/// otherwise plain JSON of the model.
pub fn save_file(path: &std::path::Path, project: &Project, results: Option<&[CaseResult]>) -> Result<(), String> {
    save_file_full(path, project, results, None, None)
}

/// Saves `project` along with optional case, optimization, and Monte Carlo results.
pub fn save_file_full(
    path: &std::path::Path,
    project: &Project,
    results: Option<&[CaseResult]>,
    opt_result: Option<&crate::opt::schema::OptimizationResult>,
    mc_result: Option<&crate::opt::schema::MonteCarloResult>,
) -> Result<(), String> {
    // an open subassembly is written back first: files hold the whole model
    let project = project.rooted();
    let project: &Project = &project;
    if results.is_none() && opt_result.is_none() && mc_result.is_none() {
        let s = serde_json::to_string_pretty(project).map_err(|e| e.to_string())?;
        std::fs::write(path, s).map_err(|e| e.to_string())
    } else {
        crate::hdf5::save_ompr_hdf5(path, project, results.unwrap_or(&[]), opt_result, mc_result)
    }
}

/// Opens a model file: plain model JSON, compressed HDF5 `.ompr`, or legacy gzip JSON `.ompr`.
pub fn load_file(path: &std::path::Path) -> Result<(Project, Vec<CaseResult>), String> {
    let (p, results, _, _) = load_file_full(path)?;
    Ok((p, results))
}

/// Opens a model file lazily without reading multi-GB HDF5 `.ompr` archives into memory:
/// HDF5 files open via [`crate::hdf5::load_ompr_hdf5_paged`], attaching a [`FileBackedStore`]
/// whenever `/omp_store/meta_json` or `/omp/cases/case_N/store/meta_json` is present.
pub fn load_file_paged(
    path: &std::path::Path,
) -> Result<
    (
        Project,
        Vec<CaseResult>,
        Option<crate::opt::schema::OptimizationResult>,
        Option<crate::opt::schema::MonteCarloResult>,
    ),
    String,
> {
    if crate::hdf5::is_hdf5_file(path)? {
        return crate::hdf5::load_ompr_hdf5_paged(path);
    }
    load_file_full_non_hdf5(path)
}

/// Opens a model file, returning any stored case, optimization, and Monte Carlo results.
/// HDF5 `.ompr` files use random-access paging automatically to avoid whole-file `std::fs::read`.
pub fn load_file_full(
    path: &std::path::Path,
) -> Result<
    (
        Project,
        Vec<CaseResult>,
        Option<crate::opt::schema::OptimizationResult>,
        Option<crate::opt::schema::MonteCarloResult>,
    ),
    String,
> {
    load_file_paged(path)
}

fn load_file_full_non_hdf5(
    path: &std::path::Path,
) -> Result<
    (
        Project,
        Vec<CaseResult>,
        Option<crate::opt::schema::OptimizationResult>,
        Option<crate::opt::schema::MonteCarloResult>,
    ),
    String,
> {
    use std::io::Read;
    let raw = std::fs::read(path).map_err(|e| e.to_string())?;
    let is_ompr = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("ompr"));
    if raw.is_empty() {
        return Err(if is_ompr {
            "empty .ompr file (0 bytes)".into()
        } else {
            format!("empty model file '{}' (0 bytes)", path.display())
        });
    }
    if crate::hdf5::is_hdf5_bytes(&raw) {
        return crate::hdf5::load_ompr_hdf5(&raw);
    }
    // Truncated HDF5 signature (1..7 bytes matching the start of \x89HDF\r\n\x1a\n)
    const HDF5_SIG: [u8; 8] = [0x89, b'H', b'D', b'F', b'\r', b'\n', 0x1a, b'\n'];
    if raw.len() < HDF5_SIG.len() && HDF5_SIG.starts_with(&raw) {
        return Err(format!("truncated HDF5 .ompr file ({} bytes; incomplete 8-byte signature)", raw.len()));
    }
    let bytes = if raw.starts_with(&[0x1f, 0x8b]) {
        let mut out = vec![];
        flate2::read::GzDecoder::new(&raw[..])
            .read_to_end(&mut out)
            .map_err(|e| format!("corrupt compressed file: {e}"))?;
        out
    } else if is_ompr && !raw.iter().copied().find(|b| !b.is_ascii_whitespace()).is_some_and(|b| b == b'{') {
        return Err(format!("truncated or corrupt .ompr file ({} bytes; not a valid HDF5 file)", raw.len()));
    } else {
        raw
    };
    let v: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    if v.get("project").is_some() && v.get("format").is_some() {
        let m: SavedModel = serde_json::from_value(v).map_err(|e| e.to_string())?;
        let mut p = m.project;
        crate::subassembly::sync_instances(&mut p);
        Ok((p, m.results, m.opt_result, m.mc_result))
    } else {
        let mut p: Project = serde_json::from_value(v).map_err(|e| e.to_string())?;
        crate::subassembly::sync_instances(&mut p);
        Ok((p, vec![], None, None))
    }
}

#[cfg(test)]
mod tier16_tests {
    use super::*;
    use crate::assemble::EvalCache;
    use crate::model::{Component, Project, Value};
    use std::collections::BTreeMap;

    #[test]
    fn periodic_tracker_converges_after_min_cycles() {
        let chs = vec![
            ChannelMeta { comp: "C1".into(), name: "voltage".into(), unit: "V".into() },
            ChannelMeta { comp: "H1".into(), name: "heat transferred".into(), unit: "J".into() },
        ];
        let mut pt = PeriodicTracker::new(&chs, 1.0, 1e-3, 3).expect("tracker");
        // Decaying transient + periodic sine: should not stop before min_cycles=3, should stop once settled.
        let dt = 0.05;
        let mut stopped = None;
        for step in 1..=200 {
            let t = step as f64 * dt;
            let v = (2.0 * std::f64::consts::PI * t).sin() + 0.5 * (-2.0 * t).exp();
            let q_cum = 10.0 * t; // cumulative integral must be ignored
            pt.observe_slice(&[v, q_cum]);
            if pt.will_cross(t)
                && let Some(hit) = pt.finish_cycle(t)
            {
                stopped = Some(hit);
                break;
            }
        }
        let (cycles, rel) = stopped.expect("should reach periodic steady state");
        assert!(cycles >= 3 && cycles <= 8, "cycles = {cycles}, rel = {rel}");
        assert!(rel <= 1e-3);
    }

    #[test]
    fn checkpoint_extract_save_load_and_apply() {
        let mut p = Project::default();
        p.name = "WarmStart".into();
        p.study.circuit.dc_init = true;
        let add = |p: &mut Project, id: u32, kind: &str, name: &str| {
            p.components.push(Component {
                id,
                kind: kind.into(),
                name: name.into(),
                pos: [0.0, 0.0],
                params: BTreeMap::new(),
                note: String::new(),
                legacy_fe: None,
                interface_places: BTreeMap::new(),
                size: None,
                image: None,
                units: BTreeMap::new(),
                fn_exprs: BTreeMap::new(),
                sub: None,
                geom: None,
                mag_regions: None,
                material: None,
                table_links: Default::default(),
                cad_link: None,
            });
        };
        add(&mut p, 1, "th_mass", "Heatsink");
        add(&mut p, 2, "el_capacitor", "Cap1");
        add(&mut p, 3, "el_inductor", "Ind1");
        add(&mut p, 4, "el_battery", "Batt1");
        add(&mut p, 5, "gas_volume", "Plenum");
        add(&mut p, 6, "shaft", "Rotor");

        let mut res = empty_result(&p, 0);
        res.time = vec![0.0, 2.5];
        let push = |res: &mut CaseResult, c: &str, n: &str, u: &str, v: f64| {
            res.channels.push(ChannelMeta { comp: c.into(), name: n.into(), unit: u.into() });
            res.data.push(vec![0.0, v]);
        };
        push(&mut res, "Heatsink", "temperature", "K", 345.6);
        push(&mut res, "Cap1", "voltage", "V", 11.8);
        push(&mut res, "Ind1", "current", "A", 2.4);
        push(&mut res, "Batt1", "state of charge", "%", 72.5);
        push(&mut res, "Plenum", "pressure", "Pa", 2.1e5);
        push(&mut res, "Plenum", "temperature", "K", 410.0);
        push(&mut res, "Rotor", "speed", "rad/s", 157.0);

        let cp = checkpoint_from_result(&p, &res);
        assert_eq!(cp.version, CHECKPOINT_VERSION);
        assert!((cp.time - 2.5).abs() < 1e-12);
        assert_eq!(cp.thermal_temps, vec![("Heatsink".into(), 345.6)]);
        assert_eq!(cp.gas_states, vec![("Plenum".into(), 2.1e5, 410.0)]);
        assert_eq!(cp.shaft_speeds, vec![("Rotor".into(), 157.0)]);

        let path = std::env::temp_dir().join(format!("omp_cp_test_{}.omps", std::process::id()));
        save_checkpoint(&path, &cp).expect("save");
        let loaded = load_checkpoint(&path).expect("load");
        let _ = std::fs::remove_file(&path);
        assert_eq!(cp, loaded);

        let warm = apply_checkpoint_to_project(&p, &loaded);
        assert!(!warm.study.circuit.dc_init);
        assert_eq!(warm.comp(1).unwrap().params.get("T0"), Some(&Value::Num(345.6)));
        assert_eq!(warm.comp(2).unwrap().params.get("ic"), Some(&Value::Num(11.8)));
        assert_eq!(warm.comp(3).unwrap().params.get("ic"), Some(&Value::Num(2.4)));
        assert_eq!(warm.comp(4).unwrap().params.get("soc0"), Some(&Value::Num(72.5)));
        assert_eq!(warm.comp(5).unwrap().params.get("p0"), Some(&Value::Num(2.1e5)));
        assert_eq!(warm.comp(5).unwrap().params.get("T0"), Some(&Value::Num(410.0)));
        assert_eq!(warm.comp(6).unwrap().params.get("speed0"), Some(&Value::Num(157.0)));
    }

    #[test]
    fn freq_span_rejects_empty_and_accepts_nonempty() {
        assert!(freq_span(&[]).is_err());
        assert_eq!(freq_span(&[42.0]).unwrap(), (42.0, 42.0));
        assert_eq!(freq_span(&[1.0, 10.0, 250.0]).unwrap(), (1.0, 250.0));
    }

    #[test]
    fn eval_cache_zero_copy_slices_match_probe_values() {
        let mut sim = crate::chrono::Sim::new(false).expect("create sim");
        let circuit = [1.1, 2.2];
        let thermal = [300.5];
        let gas = [101_325.0, 310.0];
        let cfd = [4.5];
        let sph = [9.81];
        let refrig = [280.0];
        let hyd = [5.0e5];
        let mag = [1.45];
        let mut cache = EvalCache {
            circuit: &circuit,
            thermal: &thermal,
            gas: &gas,
            cfd: &cfd,
            sph: &sph,
            refrig: &refrig,
            hyd: &hyd,
            mag: &mag,
            ..EvalCache::default()
        };
        assert_eq!(assemble::eval_probe(&mut sim, &mut cache, &assemble::Probe::Circuit(1)), 2.2);
        assert_eq!(assemble::eval_probe(&mut sim, &mut cache, &assemble::Probe::Thermal(0)), 300.5);
        assert_eq!(assemble::eval_probe(&mut sim, &mut cache, &assemble::Probe::Gas(0)), 101_325.0);
        assert_eq!(assemble::eval_probe(&mut sim, &mut cache, &assemble::Probe::Cfd(0)), 4.5);
        assert_eq!(assemble::eval_probe(&mut sim, &mut cache, &assemble::Probe::Sph(0)), 9.81);
        assert_eq!(assemble::eval_probe(&mut sim, &mut cache, &assemble::Probe::Refrig(0)), 280.0);
        assert_eq!(assemble::eval_probe(&mut sim, &mut cache, &assemble::Probe::Hyd(0)), 5.0e5);
        assert_eq!(assemble::eval_probe(&mut sim, &mut cache, &assemble::Probe::Mag(0)), 1.45);
        assert_eq!(assemble::eval_probe(&mut sim, &mut cache, &assemble::Probe::Circuit(99)), 0.0);
    }

    #[test]
    fn run_with_budget_bounds_rayon_threads() {
        use rayon::prelude::*;
        use std::collections::HashSet;

        // Budget = 1: inner par_iter runs strictly single-threaded without using the global pool.
        let (n_pool_1, distinct_1, sum_1) = with_thread_budget(Some(1), || {
            run_with_budget(|| {
                let threads = rayon::current_num_threads();
                let ids: Vec<std::thread::ThreadId> =
                    (0..64).into_par_iter().map(|_| std::thread::current().id()).collect();
                let uniq: HashSet<_> = ids.into_iter().collect();
                let sum: usize = (0..64).into_par_iter().sum();
                (threads, uniq.len(), sum)
            })
        });
        assert_eq!(n_pool_1, 1);
        assert_eq!(distinct_1, 1);
        assert_eq!(sum_1, 63 * 64 / 2);

        // Budget = 2: inner par_iter uses at most 2 threads.
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let (n_pool_2, distinct_2, sum_2) = with_thread_budget(Some(2), || {
            run_with_budget(|| {
                let threads = rayon::current_num_threads();
                let ids: Vec<std::thread::ThreadId> =
                    (0..128).into_par_iter().map(|_| std::thread::current().id()).collect();
                let uniq: HashSet<_> = ids.into_iter().collect();
                let sum: usize = (0..128).into_par_iter().sum();
                (threads, uniq.len(), sum)
            })
        });
        if cores > 2 {
            assert_eq!(n_pool_2, 2);
        }
        assert!(distinct_2 <= 2.min(cores), "distinct threads {distinct_2} exceeded budget");
        assert_eq!(sum_2, 127 * 128 / 2);
    }

    #[test]
    fn case_plan_never_oversubscribes_cores() {
        let mut p = Project::default();
        p.study.threads = 0;

        for cores in [1usize, 2, 4, 8, 14] {
            for ncases in [1usize, 2, 4, 8, 16] {
                let plan = CasePlan::new(&p, ncases, cores, None);
                let per_worker = plan.threads.unwrap_or(cores);
                assert!(
                    plan.workers * per_worker <= cores || plan.workers == 1,
                    "cores={cores} ncases={ncases} -> workers={} threads={:?}",
                    plan.workers,
                    plan.threads
                );
                assert!(plan.workers * plan.thread_budget() <= cores);
            }
        }

        // Multicore-like project (many colliding bodies): must never oversubscribe workers * threads > cores.
        let mut mc = Project::default();
        mc.study.threads = 0;
        mc.study.multicore = crate::model::MulticoreMode::On;
        for _ in 0..600usize {
            let id = mc.add("body", [0.0, 0.0]);
            mc.set(id, "collide", Value::Bool(true));
        }
        for cores in [2usize, 4, 8, 14] {
            let plan = CasePlan::new(&mc, cores, cores, None);
            let per_worker = plan.threads.unwrap_or(cores);
            assert!(
                plan.workers * per_worker <= cores,
                "multicore oversubscribed: cores={cores}, workers={}, threads={:?}",
                plan.workers,
                plan.threads
            );
        }

        // FEA project on macOS caps default workers to (cores / 3).max(1) unless overridden.
        let mut fea = Project::default();
        fea.study.threads = 0;
        fea.components.push(Component {
            id: 1,
            kind: "fe_solid".into(),
            name: "Part1".into(),
            pos: [0.0, 0.0],
            params: BTreeMap::new(),
            note: String::new(),
            legacy_fe: None,
            interface_places: BTreeMap::new(),
            size: None,
            image: None,
            units: BTreeMap::new(),
            fn_exprs: BTreeMap::new(),
            sub: None,
            geom: None,
            mag_regions: None,
            material: None,
            table_links: Default::default(),
            cad_link: None,
        });
        let fea_plan = CasePlan::new(&fea, 12, 12, None);
        if cfg!(target_os = "macos") {
            assert_eq!(fea_plan.workers, 4);
            assert_eq!(fea_plan.threads, Some(3));
        } else {
            assert_eq!(fea_plan.workers, 12);
        }
        // Explicit OMP_MAX_PARALLEL_CASES override still works for FEA projects.
        let override_plan = CasePlan::new(&fea, 12, 12, Some(6));
        assert_eq!(override_plan.workers, 6);
    }

    #[test]
    fn dynamic_case_budget_ramps_up_on_sweep_tail_without_oversubscribing() {
        let mut p = Project::default();
        p.study.threads = 0;
        let plan = CasePlan::new(&p, 10, 12, Some(4));
        assert_eq!(plan.workers, 4);
        assert_eq!(plan.cores, 12);

        // Steady state (>= 4 remaining): each worker gets 12 / 4 = 3 threads.
        assert_eq!(dynamic_case_budget(&plan, 10), 3);
        assert_eq!(dynamic_case_budget(&plan, 4), 3);
        // Draining tail: newly starting cases claim freed cores smoothly up to all 12.
        assert_eq!(dynamic_case_budget(&plan, 3), 4);
        assert_eq!(dynamic_case_budget(&plan, 2), 6);
        assert_eq!(dynamic_case_budget(&plan, 1), 12);
    }

    #[test]
    fn case_plan_caps_workers_by_available_ram_unless_overridden() {
        let mut p = Project::default();
        p.study.threads = 0;
        p.study.t_end = 2.0;
        p.study.dt = 1e-3;
        p.study.out_dt = 1e-3;
        let id = p.add("fe_solid", [0.0, 0.0]);
        p.set(id, "nx", Value::Num(20.0));
        p.set(id, "ny", Value::Num(10.0));
        p.set(id, "nz", Value::Num(10.0));
        let est = crate::preflight::estimate_case_ram_bytes(&p, 0);
        assert!(est > 0, "FE case should produce a positive RAM estimate");

        // Tight available RAM: budget (75%) fits exactly 2 cases.
        let tight_avail = ((est as f64) * 2.2 / 0.75) as u64;
        let capped = CasePlan::with_devices_and_ram(&p, 8, 12, None, &[], Some(tight_avail));
        assert_eq!(capped.workers, 2);
        assert!(capped.ram_capped);
        assert_eq!(capped.est_case_ram_bytes, est);
        assert!(capped.describe(8, None).contains("capped by available host RAM"));

        // Explicit OMP_MAX_PARALLEL_CASES override bypasses the RAM cap.
        let overridden = CasePlan::with_devices_and_ram(&p, 8, 12, Some(6), &[], Some(tight_avail));
        assert_eq!(overridden.workers, 6);
        assert!(!overridden.ram_capped);
    }

    #[test]
    fn case_result_apply_merges_shared_frames_and_incremental_mag_viz() {
        use crate::mag::viz::{BhOperatingSample, CoreBhViz, Mag3dDomainViz, Mag3dFrame, Mag3dViz, MagDomainViz, MagFrame, MagViz};

        let p = Project::default();
        let mut res = empty_result(&p, 0);
        res.channels.push(ChannelMeta { comp: "M".into(), name: "x".into(), unit: "m".into() });
        res.data.push(vec![0.0]);
        res.time.push(0.0);

        let mut lb = LiveBuffer::new(1);
        lb.push_sample(0.1, &[1.5]);
        let mut s1 = Snapshot::default();
        s1.t = 0.1;
        s1.bodies.push([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0]);
        lb.push_frame(Arc::new(s1));

        let mut u1 = lb.take_update();
        u1.mag = Some(MagViz {
            domains: vec![MagDomainViz {
                comp: "D1".into(),
                nodes: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                tris: vec![[0, 1, 2]],
                frames: vec![MagFrame { t: 0.0, bx: vec![0.1], ..Default::default() }],
                ..Default::default()
            }],
            cores: vec![CoreBhViz {
                comp: "C1".into(),
                curve: vec![[0.0, 0.0], [100.0, 1.0]],
                history: vec![BhOperatingSample { t: 0.0, h: 10.0, b: 0.2 }],
            }],
            ..Default::default()
        });
        u1.mag_3d = Some(Mag3dViz {
            domains: vec![Mag3dDomainViz {
                comp: "D3".into(),
                frames: vec![Mag3dFrame { t: 0.0, ..Default::default() }],
                ..Default::default()
            }],
            ..Default::default()
        });
        u1.mag_incremental = false;
        res.apply(u1);

        // Second incremental delta appends frames without losing mesh or prior frames.
        lb.push_sample(0.2, &[2.5]);
        let mut s2 = Snapshot::default();
        s2.t = 0.2;
        lb.push_frame(Arc::new(s2));
        let mut u2 = lb.take_update();
        u2.mag = Some(MagViz {
            domains: vec![MagDomainViz {
                comp: "D1".into(),
                frames: vec![MagFrame { t: 0.1, bx: vec![0.4], ..Default::default() }],
                ..Default::default()
            }],
            cores: vec![CoreBhViz {
                comp: "C1".into(),
                curve: vec![],
                history: vec![BhOperatingSample { t: 0.1, h: 20.0, b: 0.5 }],
            }],
            ..Default::default()
        });
        u2.mag_3d = Some(Mag3dViz {
            domains: vec![Mag3dDomainViz {
                comp: "D3".into(),
                frames: vec![Mag3dFrame { t: 0.1, ..Default::default() }],
                ..Default::default()
            }],
            ..Default::default()
        });
        u2.mag_incremental = true;
        res.apply(u2);

        assert_eq!(res.time, vec![0.0, 0.1, 0.2]);
        assert_eq!(res.data[0], vec![0.0, 1.5, 2.5]);
        assert_eq!(res.frames.len(), 2);
        assert_eq!(res.frames[0].t, 0.1);
        assert_eq!(res.frames[1].t, 0.2);

        let mv = res.mag.as_ref().expect("mag");
        assert_eq!(mv.domains[0].nodes.len(), 3, "mesh preserved across incremental delta");
        assert_eq!(mv.domains[0].frames.len(), 2);
        assert_eq!(mv.domains[0].frames[1].bx, vec![0.4]);
        assert_eq!(mv.cores[0].curve.len(), 2);
        assert_eq!(mv.cores[0].history.len(), 2);
        assert_eq!(res.mag_3d.as_ref().expect("mag3d").domains[0].frames.len(), 2);
    }

    #[test]
    fn complex_von_mises_max_biaxial_90deg_is_exact() {
        // Biaxial sigma_xx = 1, sigma_yy = i => sigma_vM(theta) has exact max sqrt(3/2) at theta = +/- pi/4,
        // whereas naive hypot(vm_re, vm_im) = sqrt(2) over-predicts by 15.5%.
        let vm = crate::run::complex_von_mises_max([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        let exact = 1.5f64.sqrt();
        assert!((vm - exact).abs() < 1e-13, "expected sqrt(3/2) = {exact}, got {vm}");

        // Pure in-phase uniaxial tension reduces to sqrt(re^2 + im^2).
        let uni = crate::run::complex_von_mises_max([3.0, 0.0, 0.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!((uni - 5.0).abs() < 1e-13, "expected 5.0, got {uni}");
    }

    #[test]
    fn harmonic_probe_gates_lagrange_reactions_and_allows_constitutive_forces() {
        use crate::assemble::Probe;

        // Joint Lagrange reactions (indices 0..=5) are omitted; relative motion (6..=12) is direct linear.
        assert_eq!(classify_harmonic_probe(&Probe::Item(0, 0), Some("revolute"), "J1"), HarmonicProbe::Omit);
        assert_eq!(classify_harmonic_probe(&Probe::Item(0, 5), Some("fixed"), "J2"), HarmonicProbe::Omit);
        assert_eq!(classify_harmonic_probe(&Probe::Item(0, 6), Some("revolute"), "J1"), HarmonicProbe::DirectLinear);

        // Constitutive force-law items update in Assembly::Update and are direct linear.
        assert_eq!(classify_harmonic_probe(&Probe::Item(1, 1), Some("tsda"), "Spring1"), HarmonicProbe::DirectLinear);
        assert_eq!(classify_harmonic_probe(&Probe::Item(2, 3), Some("bushing"), "Bush1"), HarmonicProbe::DirectLinear);

        // Monitor internal reactions work for FE supports, omitted for shaft Lagrange couples.
        assert_eq!(classify_harmonic_probe(&Probe::Monitor(0, 0), Some("fixed_support"), "Fix1"), HarmonicProbe::DirectLinear);
        assert_eq!(classify_harmonic_probe(&Probe::Monitor(0, 3), Some("shaft"), "Shaft1"), HarmonicProbe::Omit);

        // Linear acceleration channels map to AccelFromVel so i*omega*V synthesizes acceleration.
        assert_eq!(classify_harmonic_probe(&Probe::Body(0, 14), Some("body"), "Mass"), HarmonicProbe::AccelFromVel);
    }
}
