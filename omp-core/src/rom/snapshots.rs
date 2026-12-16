//! Snapshot collection: run results of transient and parametric studies turned into a snapshot
//! matrix `X = [x_1 … x_m]` (one column per instant and case) with the parameters, times, inputs
//! and the trajectory (case) every column belongs to.
//!
//! Sources ([`FieldSource`]):
//! * a node field of a 2D finite-element PDE component (`CaseResult::pde_fields`, with its mesh),
//! * the scalar node field of the 3D FE parts (`Snapshot::field`, `CaseResult::field_name`),
//! * the temperatures of a multiphysics part (`Snapshot::mp[part][node][3]`),
//! * the element von Mises stress of a stress part (`Snapshot::stress[part]`),
//! * a set of result channels (`"<component> | <channel>"`), for 0D/1D state vectors.
//!
//! Parameters are the numeric case parameters of the model (`CaseSetup::params`) at the case of each
//! result; with [`CollectOptions::time_as_param`] the time of the frame is appended as a last parameter.

use crate::model::Project;
use crate::run::CaseResult;
use serde::{Deserialize, Serialize};

/// Where the values of a field live.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FieldLocation {
    /// one value per mesh node
    #[default]
    Nodes,
    /// one value per element (triangle of the surface mesh, when there is one)
    Elements,
    /// a plain vector of named values (result channels, outputs of a 0D/1D model)
    Values,
}

/// Triangulated surface a field is shown on (positions in m).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FieldMesh {
    pub nodes: Vec<[f64; 3]>,
    pub tris: Vec<[u32; 3]>,
}

/// Name, unit, location and (when known) the mesh of a field.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FieldMeta {
    /// legend label ("T", "von Mises stress", ...)
    pub name: String,
    /// SI unit text of the values ("K", "Pa", ...)
    pub unit: String,
    #[serde(default)]
    pub location: FieldLocation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<FieldMesh>,
    /// names of the individual values (for [`FieldLocation::Values`]: one per entry)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<String>,
}

/// Columns of a snapshot matrix and what each column belongs to.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SnapshotSet {
    /// length of every snapshot (number of degrees of freedom)
    pub n_dof: usize,
    /// snapshot columns, `snapshots[j][i]` = value `i` of snapshot `j`
    pub snapshots: Vec<Vec<f64>>,
    /// time of every snapshot [s] (0 for static results)
    pub times: Vec<f64>,
    /// parameter vector of every snapshot (order of `param_names`)
    pub params: Vec<Vec<f64>>,
    pub param_names: Vec<String>,
    pub param_units: Vec<String>,
    /// trajectory (case index) of every snapshot: consecutive snapshots of the same trajectory are
    /// consecutive instants (time-series methods: DMD, operator inference)
    pub trajectory: Vec<usize>,
    /// input vector of every snapshot (empty vectors when no inputs were collected)
    pub inputs: Vec<Vec<f64>>,
    pub input_names: Vec<String>,
    pub meta: FieldMeta,
}

impl SnapshotSet {
    /// Empty set for snapshots of length `n_dof`.
    pub fn new(n_dof: usize, meta: FieldMeta) -> SnapshotSet {
        SnapshotSet { n_dof, meta, ..Default::default() }
    }

    pub fn len(&self) -> usize {
        self.snapshots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.snapshots.is_empty()
    }

    /// Appends one snapshot.
    pub fn push(
        &mut self,
        x: Vec<f64>,
        t: f64,
        params: Vec<f64>,
        trajectory: usize,
        input: Vec<f64>,
    ) -> Result<(), String> {
        if x.len() != self.n_dof {
            return Err(format!("snapshot has {} values, the set {}", x.len(), self.n_dof));
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(format!("snapshot at t = {t} s (trajectory {trajectory}) has non-finite values"));
        }
        self.snapshots.push(x);
        self.times.push(t);
        self.params.push(params);
        self.trajectory.push(trajectory);
        self.inputs.push(input);
        Ok(())
    }

    /// Indices of the snapshots of every trajectory, in time order, trajectories in first-seen order.
    pub fn trajectories(&self) -> Vec<Vec<usize>> {
        let mut ids: Vec<usize> = vec![];
        let mut groups: Vec<Vec<usize>> = vec![];
        for (j, &tr) in self.trajectory.iter().enumerate() {
            match ids.iter().position(|&x| x == tr) {
                Some(k) => groups[k].push(j),
                None => {
                    ids.push(tr);
                    groups.push(vec![j]);
                }
            }
        }
        for g in groups.iter_mut() {
            g.sort_by(|&a, &b| self.times[a].partial_cmp(&self.times[b]).unwrap_or(std::cmp::Ordering::Equal));
        }
        groups
    }

    /// Lower and upper value of every parameter over the snapshots.
    pub fn param_bounds(&self) -> Vec<(f64, f64)> {
        let d = self.param_names.len();
        let mut b = vec![(f64::INFINITY, f64::NEG_INFINITY); d];
        for p in &self.params {
            for (k, v) in p.iter().enumerate().take(d) {
                b[k].0 = b[k].0.min(*v);
                b[k].1 = b[k].1.max(*v);
            }
        }
        b.into_iter().map(|(lo, hi)| if lo.is_finite() && hi.is_finite() { (lo, hi) } else { (0.0, 1.0) }).collect()
    }
}

/// Which result field becomes the snapshot vector.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum FieldSource {
    /// node field of a `pde_field_2d` component (by component name; empty: the first one)
    PdeField { comp: String },
    /// scalar node field of the 3D FE parts (`Snapshot::field`)
    NodeField,
    /// node temperatures of multiphysics part `part` (`Snapshot::mp`)
    PartTemperature { part: usize },
    /// element von Mises stress of stress part `part` (`Snapshot::stress`)
    Stress { part: usize },
    /// result channels `"<component> | <channel>"` (or the bare channel name when unique)
    Channels { names: Vec<String> },
}

/// Options of [`collect`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CollectOptions {
    /// keep every `every`-th frame (1: all)
    pub every: usize,
    /// keep only frames with `t_min <= t <= t_max`
    pub t_min: f64,
    pub t_max: f64,
    /// one snapshot per case: its last frame (parametric steady / end-of-run fields)
    pub last_only: bool,
    /// append the frame time as a last parameter `t` [s] (parametric transient field ROMs)
    pub time_as_param: bool,
    /// result channels collected as the input vector `u` of every snapshot (operator inference with inputs)
    pub inputs: Vec<String>,
}

impl Default for CollectOptions {
    fn default() -> Self {
        CollectOptions {
            every: 1,
            t_min: f64::NEG_INFINITY,
            t_max: f64::INFINITY,
            last_only: false,
            time_as_param: false,
            inputs: vec![],
        }
    }
}

/// Index of channel `name` (`"<component> | <channel>"` or a bare channel name that is unique).
pub fn channel_index(res: &CaseResult, name: &str) -> Option<usize> {
    let name = name.trim();
    if let Some(i) = res.channels.iter().position(|c| format!("{} | {}", c.comp, c.name) == name) {
        return Some(i);
    }
    let hits: Vec<usize> = res.channels.iter().enumerate().filter(|(_, c)| c.name == name).map(|(i, _)| i).collect();
    if hits.len() == 1 { Some(hits[0]) } else { None }
}

/// Numeric case parameters of `project` at `case`: (names, units, values).
pub fn case_params(project: &Project, case: usize) -> (Vec<String>, Vec<String>, Vec<f64>) {
    let mut names = vec![];
    let mut units = vec![];
    let mut vals = vec![];
    for p in &project.cases.params {
        names.push(p.name.clone());
        units.push(p.unit.clone());
        vals.push(p.values.get(case).or_else(|| p.values.last()).copied().unwrap_or(0.0));
    }
    (names, units, vals)
}

/// One field sample of `res` at frame `k`: values and time, `None` when the frame has no such field.
fn frame_values(res: &CaseResult, src: &FieldSource, k: usize) -> Option<(Vec<f64>, f64)> {
    match src {
        FieldSource::PdeField { comp } => {
            let f = res.pde_fields.iter().find(|f| comp.is_empty() || f.comp == *comp)?;
            let fr = f.frames.get(k)?;
            Some((fr.values.iter().map(|v| *v as f64).collect(), fr.t))
        }
        FieldSource::NodeField => {
            let fr = res.frames.get(k)?;
            if fr.field.is_empty() {
                return None;
            }
            Some((fr.field.iter().map(|v| *v as f64).collect(), fr.t))
        }
        FieldSource::PartTemperature { part } => {
            let fr = res.frames.get(k)?;
            let p = fr.mp.get(*part)?;
            Some((p.iter().map(|n| n[3] as f64).collect(), fr.t))
        }
        FieldSource::Stress { part } => {
            let fr = res.frames.get(k)?;
            let p = fr.stress.get(*part)?;
            Some((p.iter().map(|v| *v as f64).collect(), fr.t))
        }
        FieldSource::Channels { names } => {
            let t = *res.time.get(k)?;
            let mut v = Vec::with_capacity(names.len());
            for n in names {
                let i = channel_index(res, n)?;
                v.push(*res.data.get(i)?.get(k)?);
            }
            Some((v, t))
        }
    }
}

fn frame_count(res: &CaseResult, src: &FieldSource) -> usize {
    match src {
        FieldSource::PdeField { comp } => {
            res.pde_fields.iter().find(|f| comp.is_empty() || f.comp == *comp).map(|f| f.frames.len()).unwrap_or(0)
        }
        FieldSource::Channels { .. } => res.time.len(),
        _ => res.frames.len(),
    }
}

/// Field metadata (name, unit, location, mesh) of `src` in `res`.
pub fn field_meta(res: &CaseResult, src: &FieldSource) -> FieldMeta {
    match src {
        FieldSource::PdeField { comp } => match res.pde_fields.iter().find(|f| comp.is_empty() || f.comp == *comp) {
            Some(f) => FieldMeta {
                name: format!("{} {}", f.comp, f.field).trim().to_string(),
                unit: f.unit.clone(),
                location: FieldLocation::Nodes,
                mesh: Some(FieldMesh {
                    nodes: f.nodes.iter().map(|p| [p[0] as f64, p[1] as f64, 0.0]).collect(),
                    tris: f.tris.clone(),
                }),
                labels: vec![],
            },
            None => FieldMeta::default(),
        },
        FieldSource::NodeField => {
            let (name, unit) = split_name_unit(&res.field_name);
            FieldMeta { name, unit, location: FieldLocation::Nodes, mesh: None, labels: vec![] }
        }
        FieldSource::PartTemperature { part } => FieldMeta {
            name: format!("T (part {part})"),
            unit: "K".into(),
            location: FieldLocation::Nodes,
            mesh: None,
            labels: vec![],
        },
        FieldSource::Stress { part } => FieldMeta {
            name: format!("von Mises stress (part {part})"),
            unit: "Pa".into(),
            location: FieldLocation::Elements,
            mesh: None,
            labels: vec![],
        },
        FieldSource::Channels { names } => {
            let units: Vec<String> = names
                .iter()
                .map(|n| {
                    channel_index(res, n).and_then(|i| res.channels.get(i)).map(|c| c.unit.clone()).unwrap_or_default()
                })
                .collect();
            let unit = if units.iter().all(|u| *u == units[0]) {
                units.first().cloned().unwrap_or_default()
            } else {
                String::new()
            };
            FieldMeta {
                name: "channels".into(),
                unit,
                location: FieldLocation::Values,
                mesh: None,
                labels: names.clone(),
            }
        }
    }
}

/// `"T [K]"` or `"T (K)"` -> (`"T"`, `"K"`).
fn split_name_unit(s: &str) -> (String, String) {
    let s = s.trim();
    for (o, c) in [('[', ']'), ('(', ')')] {
        if let (Some(a), Some(b)) = (s.rfind(o), s.rfind(c))
            && a < b
        {
            return (s[..a].trim().to_string(), s[a + 1..b].trim().to_string());
        }
    }
    (s.to_string(), String::new())
}

/// Collects the snapshot matrix of field `src` from the results of `project` (one [`CaseResult`] per
/// case; results with an error are skipped).
pub fn collect(
    project: &Project,
    results: &[CaseResult],
    src: &FieldSource,
    opts: &CollectOptions,
) -> Result<SnapshotSet, String> {
    let first = results
        .iter()
        .find(|r| r.error.is_none() && frame_count(r, src) > 0)
        .ok_or("no result holds the requested field")?;
    let meta = field_meta(first, src);
    let mut set: Option<SnapshotSet> = None;
    let every = opts.every.max(1);
    for res in results.iter().filter(|r| r.error.is_none()) {
        let n = frame_count(res, src);
        if n == 0 {
            continue;
        }
        let (mut pn, mut pu, pv) = case_params(project, res.case);
        if opts.time_as_param {
            pn.push("t".into());
            pu.push("s".into());
        }
        let in_idx: Vec<usize> = opts
            .inputs
            .iter()
            .map(|nm| channel_index(res, nm).ok_or_else(|| format!("{}: no input channel '{nm}'", res.case_name)))
            .collect::<Result<_, _>>()?;
        let frames: Vec<usize> = if opts.last_only { vec![n - 1] } else { (0..n).step_by(every).collect() };
        for k in frames {
            let Some((x, t)) = frame_values(res, src, k) else { continue };
            if t < opts.t_min || t > opts.t_max {
                continue;
            }
            let s = set.get_or_insert_with(|| {
                let mut s = SnapshotSet::new(x.len(), meta.clone());
                s.param_names = pn.clone();
                s.param_units = pu.clone();
                s.input_names = opts.inputs.clone();
                s
            });
            if x.len() != s.n_dof {
                return Err(format!(
                    "{}: field has {} values at t = {t} s, earlier snapshots {} (the mesh changed between cases?)",
                    res.case_name,
                    x.len(),
                    s.n_dof
                ));
            }
            let mut p = pv.clone();
            if opts.time_as_param {
                p.push(t);
            }
            // input samples: the channel sample nearest in time
            let u: Vec<f64> = if in_idx.is_empty() {
                vec![]
            } else {
                let ki = nearest(&res.time, t);
                in_idx.iter().map(|&i| res.data.get(i).and_then(|d| d.get(ki)).copied().unwrap_or(0.0)).collect()
            };
            s.push(x, t, p, res.case, u)?;
        }
    }
    let s = set.ok_or("no snapshot in the requested time range")?;
    Ok(s)
}

fn nearest(ts: &[f64], t: f64) -> usize {
    let mut best = 0;
    let mut d = f64::INFINITY;
    for (i, &ti) in ts.iter().enumerate() {
        if (ti - t).abs() < d {
            d = (ti - t).abs();
            best = i;
        }
    }
    best
}
