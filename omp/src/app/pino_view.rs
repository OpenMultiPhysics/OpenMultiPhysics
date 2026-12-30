//! Physics-Informed Neural Operator (PINO) training, super-resolution, and Test-Time Optimization
//! workspace view (`Workspace::Rom` -> `RomSubView::Pino`).
//!
//! Wraps [`omp::rom::PinoModel`] (Fourier Neural Operator with physics-informed PDE, IC, and BC
//! residuals) in a non-blocking background training workflow supporting both completed model
//! snapshots (`omp::rom::collect` + `PinoModel::from_snapshots`) and built-in interactive 1D/2D
//! PDE operator presets.

use super::icons::{self, ui as ic, views as vi};
use super::numfield;
use super::rom_explorer;
use super::theme;
use super::view3d::View3D;
use super::viewkit::{self, KpiItem, Severity};
use eframe::egui::{
    self, Align2, Color32, ColorImage, CornerRadius, FontId, Margin, Pos2, Rect, RichText, Sense, Stroke, StrokeKind,
    TextureHandle, TextureOptions, pos2, vec2,
};
use omp::colormap::Colormap;
use omp::model::Project;
use omp::opt::inverse::{
    BcKind, InteractiveFieldEval, InteractivePdePlayground, InversePdeSpec, InverseResult, InverseSetup,
    apply_playground_to_project, build_interactive_playground, eval_interactive_playground,
    train_pino_from_playground,
};
use omp::rom::{
    CollectOptions, DiffMethod, FieldLocation, FieldMeta, FieldSource, PadMode, PinoActivation, PinoBcPoint,
    PinoConfig, PinoGrid, PinoModel, PinoPde, PinoSample, PinoTtoConfig, PinoTtoResult, collect,
};
use omp::run::CaseResult;
use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Navigation action emitted by the PINO view to the main app shell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinoUiAction {
    None,
    OpenInExplorer,
    GoToInverseField,
    GoToInverseSetup,
    ProjectModified,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceMode {
    BcLab,
    Preset,
    ModelResults,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BcFieldLayer {
    Live,
    Baseline,
    Delta,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResultSourceKind {
    PdeField,
    NodeField,
    PartTemperature,
    Stress,
    Channels,
}

impl ResultSourceKind {
    fn label(self) -> &'static str {
        match self {
            Self::PdeField => "2D PDE field",
            Self::NodeField => "3D node field",
            Self::PartTemperature => "Part temperature",
            Self::Stress => "Element von Mises stress",
            Self::Channels => "Result channels",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum QuantityTarget {
    PdeField { comp: String },
    PartTemperature { part: usize },
    Stress { part: usize },
    NodeField,
    Channel { spec: String },
    AllPartChannels { specs: Vec<String> },
}

#[derive(Clone, Debug)]
struct PartQuantityEntry {
    id: String,
    label: String,
    unit: String,
    detail: String,
    available_in_results: bool,
    grid_hint: Option<(usize, usize)>,
    target: QuantityTarget,
}

#[derive(Clone, Debug)]
struct ModelPartEntry {
    name: String,
    kind_label: String,
    has_spatial_field: bool,
    quantities: Vec<PartQuantityEntry>,
}

/// Discovers selectable parts and quantities from the active `project` and completed `results`
/// so users can reference components, spatial fields, and channels already in their model
/// without guessing part indices or typing names manually.
fn discover_model_parts(project: &Project, ok_results: &[&CaseResult]) -> Vec<ModelPartEntry> {
    use omp::assemble::{NodeSrc, Visual};
    use std::collections::BTreeMap;

    let first_res = ok_results.first().copied();
    let first_frame = first_res.and_then(|r| r.frames.first());

    let mut parts: BTreeMap<String, ModelPartEntry> = BTreeMap::new();
    fn ensure_part<'a>(
        parts: &'a mut BTreeMap<String, ModelPartEntry>,
        name: &str,
        kind_label: String,
    ) -> &'a mut ModelPartEntry {
        parts.entry(name.to_string()).or_insert_with(|| ModelPartEntry {
            name: name.to_string(),
            kind_label,
            has_spatial_field: false,
            quantities: Vec::new(),
        })
    }

    // 1. Seed from `project.components` so every part in the model is visible even before running.
    let mut comp_kind_by_name: HashMap<String, String> = HashMap::new();
    for c in &project.components {
        if c.name.trim().is_empty() {
            continue;
        }
        comp_kind_by_name.insert(c.name.clone(), c.kind.clone());
        let kind_label = omp::library::def(&c.kind)
            .map(|d| d.name.to_string())
            .unwrap_or_else(|| c.kind.clone());
        let entry = ensure_part(&mut parts, &c.name, kind_label);

        if c.kind == omp::pde::field2d::KIND {
            let nx_hint = c.params.get("nx").and_then(|v| match v {
                omp::model::Value::Int(i) if *i >= 2 => Some((*i as usize) + 1),
                omp::model::Value::Num(n) if *n >= 2.0 => Some((*n as usize) + 1),
                _ => None,
            });
            let ny_hint = c.params.get("ny").and_then(|v| match v {
                omp::model::Value::Int(i) if *i >= 2 => Some((*i as usize) + 1),
                omp::model::Value::Num(n) if *n >= 2.0 => Some((*n as usize) + 1),
                _ => None,
            });
            let grid_hint = nx_hint.zip(ny_hint);
            let phys_name = match c.params.get("physics") {
                Some(omp::model::Value::Choice(s)) | Some(omp::model::Value::Text(s)) if !s.trim().is_empty() => {
                    s.trim().to_string()
                }
                _ => "Field".to_string(),
            };
            entry.has_spatial_field = true;
            entry.quantities.push(PartQuantityEntry {
                id: format!("pde::{}", c.name),
                label: format!("{phys_name} (2D PDE field)"),
                unit: String::new(),
                detail: grid_hint
                    .map(|(nx, ny)| format!("2D PDE · {nx}x{ny}"))
                    .unwrap_or_else(|| "2D PDE field".into()),
                available_in_results: false,
                grid_hint,
                target: QuantityTarget::PdeField { comp: c.name.clone() },
            });
        }
    }

    // 2. Enrich / populate authoritative spatial fields and channels from completed results.
    if let Some(r) = first_res {
        // 2a. 2D PDE fields in results
        for f in &r.pde_fields {
            if f.frames.is_empty() {
                continue;
            }
            let kind_lbl = comp_kind_by_name
                .get(&f.comp)
                .and_then(|k| omp::library::def(k).map(|d| d.name.to_string()))
                .unwrap_or_else(|| "2D PDE field".into());
            let entry = ensure_part(&mut parts, &f.comp, kind_lbl);
            entry.has_spatial_field = true;
            let n_nodes = f.frames.first().map(|fr| fr.values.len()).unwrap_or(f.nodes.len());
            let field_lbl = if f.field.trim().is_empty() { "PDE field".to_string() } else { f.field.clone() };
            let id = format!("pde::{}", f.comp);
            let inferred_grid = infer_2d_grid_dims(&f.nodes, n_nodes);
            if let Some(existing) = entry.quantities.iter_mut().find(|q| q.id == id) {
                existing.label = format!("{field_lbl} (2D PDE field)");
                existing.unit = f.unit.clone();
                existing.detail = format!("{n_nodes} nodes");
                existing.available_in_results = true;
                if inferred_grid.is_some() {
                    existing.grid_hint = inferred_grid;
                }
            } else {
                entry.quantities.push(PartQuantityEntry {
                    id,
                    label: format!("{field_lbl} (2D PDE field)"),
                    unit: f.unit.clone(),
                    detail: format!("{n_nodes} nodes"),
                    available_in_results: true,
                    grid_hint: inferred_grid,
                    target: QuantityTarget::PdeField { comp: f.comp.clone() },
                });
            }
        }

        // 2b. 3D FE visual meshes (Part temperature, von Mises stress, scalar node field)
        let mut added_node_field = false;
        for v in &r.visuals {
            let Visual::Mesh { name, src, stress, scalar, .. } = v else { continue };
            let part_name = if name.trim().is_empty() { "3D FE Part" } else { name.as_str() };
            let kind_lbl = comp_kind_by_name
                .get(part_name)
                .and_then(|k| omp::library::def(k).map(|d| d.name.to_string()))
                .unwrap_or_else(|| "3D FE part".into());

            if let NodeSrc::Mp(part_idx) = *src
                && let Some(n_nodes) = first_frame.and_then(|fr| fr.mp.get(part_idx)).map(|v| v.len())
                && n_nodes > 0
            {
                let entry = ensure_part(&mut parts, part_name, kind_lbl.clone());
                entry.has_spatial_field = true;
                let id = format!("mp_temp::{part_idx}");
                if !entry.quantities.iter().any(|q| q.id == id) {
                    entry.quantities.push(PartQuantityEntry {
                        id,
                        label: "Temperature (3D node field)".into(),
                        unit: "K".into(),
                        detail: format!("{n_nodes} nodes"),
                        available_in_results: true,
                        grid_hint: None,
                        target: QuantityTarget::PartTemperature { part: part_idx },
                    });
                }
            }

            if let Some(stress_idx) = *stress
                && let Some(n_elems) = first_frame.and_then(|fr| fr.stress.get(stress_idx)).map(|v| v.len())
                && n_elems > 0
            {
                let entry = ensure_part(&mut parts, part_name, kind_lbl.clone());
                entry.has_spatial_field = true;
                let id = format!("stress::{stress_idx}");
                if !entry.quantities.iter().any(|q| q.id == id) {
                    entry.quantities.push(PartQuantityEntry {
                        id,
                        label: "von Mises stress (3D elements)".into(),
                        unit: "Pa".into(),
                        detail: format!("{n_elems} elems"),
                        available_in_results: true,
                        grid_hint: None,
                        target: QuantityTarget::Stress { part: stress_idx },
                    });
                }
            }

            if *scalar
                && let Some(n_nodes) = first_frame.map(|fr| fr.field.len()).filter(|&n| n > 0)
            {
                let entry = ensure_part(&mut parts, part_name, kind_lbl);
                entry.has_spatial_field = true;
                let id = "node_field".to_string();
                let fld = if r.field_name.trim().is_empty() {
                    "3D node field".to_string()
                } else {
                    format!("{} (3D node field)", r.field_name.trim())
                };
                if !entry.quantities.iter().any(|q| q.id == id) {
                    entry.quantities.push(PartQuantityEntry {
                        id,
                        label: fld,
                        unit: String::new(),
                        detail: format!("{n_nodes} nodes"),
                        available_in_results: true,
                        grid_hint: None,
                        target: QuantityTarget::NodeField,
                    });
                    added_node_field = true;
                }
            }
        }
        if !added_node_field
            && let Some(n_nodes) = first_frame.map(|fr| fr.field.len()).filter(|&n| n > 0)
        {
            let entry = ensure_part(&mut parts, "3D FE Domain", "3D FE field".into());
            entry.has_spatial_field = true;
            let fld = if r.field_name.trim().is_empty() {
                "3D node field".to_string()
            } else {
                format!("{} (3D node field)", r.field_name.trim())
            };
            entry.quantities.push(PartQuantityEntry {
                id: "node_field".into(),
                label: fld,
                unit: String::new(),
                detail: format!("{n_nodes} nodes"),
                available_in_results: true,
                grid_hint: None,
                target: QuantityTarget::NodeField,
            });
        }

        // 2c. Recorded result channels grouped by component/part
        let mut chans_by_part: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
        for ch in &r.channels {
            let list = chans_by_part.entry(ch.comp.clone()).or_default();
            if !list.iter().any(|(n, _)| n == &ch.name) {
                list.push((ch.name.clone(), ch.unit.clone()));
            }
        }
        for (cname, mut chs) in chans_by_part {
            chs.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
            let kind_lbl = comp_kind_by_name
                .get(&cname)
                .and_then(|k| omp::library::def(k).map(|d| d.name.to_string()))
                .unwrap_or_else(|| "Model part".into());
            let entry = ensure_part(&mut parts, &cname, kind_lbl);
            if chs.len() >= 2 {
                let specs: Vec<String> = chs.iter().map(|(n, _)| format!("{cname} | {n}")).collect();
                entry.quantities.push(PartQuantityEntry {
                    id: format!("all_ch::{cname}"),
                    label: format!("All channels ({})", chs.len()),
                    unit: String::new(),
                    detail: format!("{} DOFs", chs.len()),
                    available_in_results: true,
                    grid_hint: None,
                    target: QuantityTarget::AllPartChannels { specs },
                });
            }
            for (ch_name, ch_unit) in chs {
                let spec = format!("{cname} | {ch_name}");
                entry.quantities.push(PartQuantityEntry {
                    id: format!("ch::{spec}"),
                    label: ch_name,
                    unit: ch_unit,
                    detail: "Channel".into(),
                    available_in_results: true,
                    grid_hint: None,
                    target: QuantityTarget::Channel { spec },
                });
            }
        }
    } else {
        // 3. Before any run completes, populate declared output channels from component specs
        // so the user can still pick parts and quantities already in their model.
        for c in &project.components {
            if c.name.trim().is_empty() {
                continue;
            }
            let Some(mut chs) = omp::mcp::channels::channels_of(&c.kind) else { continue };
            if chs.is_empty() {
                continue;
            }
            chs.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
            let Some(entry) = parts.get_mut(&c.name) else { continue };
            if chs.len() >= 2 {
                let specs: Vec<String> = chs.iter().map(|(n, _)| format!("{} | {n}", c.name)).collect();
                entry.quantities.push(PartQuantityEntry {
                    id: format!("all_ch::{}", c.name),
                    label: format!("All channels ({})", chs.len()),
                    unit: String::new(),
                    detail: format!("{} channels", chs.len()),
                    available_in_results: false,
                    grid_hint: None,
                    target: QuantityTarget::AllPartChannels { specs },
                });
            }
            for (ch_name, ch_unit) in chs {
                let spec = format!("{} | {ch_name}", c.name);
                let unit = if ch_unit.trim() == "-" { String::new() } else { ch_unit };
                entry.quantities.push(PartQuantityEntry {
                    id: format!("ch::{spec}"),
                    label: ch_name,
                    unit,
                    detail: "Channel".into(),
                    available_in_results: false,
                    grid_hint: None,
                    target: QuantityTarget::Channel { spec },
                });
            }
        }
    }

    let mut out: Vec<ModelPartEntry> = parts.into_values().filter(|p| !p.quantities.is_empty()).collect();
    // Show parts with spatial fields first, then alphabetically by part name.
    out.sort_by(|a, b| {
        b.has_spatial_field
            .cmp(&a.has_spatial_field)
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
    });
    out
}

/// Infers `(nx, ny)` for a structured 2D PDE mesh from its node coordinates when `nx * ny == n_dof`.
fn infer_2d_grid_dims(nodes: &[[f32; 2]], n_dof: usize) -> Option<(usize, usize)> {
    if nodes.len() != n_dof || n_dof < 4 {
        return None;
    }
    let mut xs: Vec<i64> = nodes.iter().map(|p| (p[0] as f64 * 1e6).round() as i64).collect();
    xs.sort_unstable();
    xs.dedup();
    let mut ys: Vec<i64> = nodes.iter().map(|p| (p[1] as f64 * 1e6).round() as i64).collect();
    ys.sort_unstable();
    ys.dedup();
    if xs.len() >= 2 && ys.len() >= 2 && xs.len() * ys.len() == n_dof {
        Some((xs.len(), ys.len()))
    } else {
        None
    }
}

fn apply_quantity_selection(st: &mut PinoState, q: &PartQuantityEntry) {
    st.res_selected_qty = q.id.clone();
    match &q.target {
        QuantityTarget::PdeField { comp } => {
            st.res_kind = ResultSourceKind::PdeField;
            st.res_pde_comp = comp.clone();
            if let Some((nx, ny)) = q.grid_hint {
                st.res_grid_2d = true;
                st.res_nx = nx;
                st.res_ny = ny;
            }
        }
        QuantityTarget::PartTemperature { part } => {
            st.res_kind = ResultSourceKind::PartTemperature;
            st.res_part = *part;
            st.res_grid_2d = false;
        }
        QuantityTarget::Stress { part } => {
            st.res_kind = ResultSourceKind::Stress;
            st.res_part = *part;
            st.res_grid_2d = false;
        }
        QuantityTarget::NodeField => {
            st.res_kind = ResultSourceKind::NodeField;
            st.res_grid_2d = false;
        }
        QuantityTarget::AllPartChannels { specs } => {
            st.res_kind = ResultSourceKind::Channels;
            st.res_channels = specs.clone();
            st.res_grid_2d = false;
        }
        QuantityTarget::Channel { spec } => {
            st.res_kind = ResultSourceKind::Channels;
            st.res_channels = vec![spec.clone()];
            st.res_grid_2d = false;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PinoPreset {
    SteadyHeat1dVarK,
    TransientHeat1d,
    Burgers1d,
    Poisson2d,
    Darcy2d,
}

impl PinoPreset {
    const ALL: [Self; 5] = [
        Self::SteadyHeat1dVarK,
        Self::TransientHeat1d,
        Self::Burgers1d,
        Self::Poisson2d,
        Self::Darcy2d,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::SteadyHeat1dVarK => "1D Steady Heat (variable k(x))",
            Self::TransientHeat1d => "1D Transient Heat (u_t = a u_xx)",
            Self::Burgers1d => "1D Viscous Burgers (periodic)",
            Self::Poisson2d => "2D Poisson (-k Laplacian u = q)",
            Self::Darcy2d => "2D Darcy Flow (-div(a grad u) = f)",
        }
    }

    fn summary(self) -> &'static str {
        match self {
            Self::SteadyHeat1dVarK => "Maps variable conductivity k(x) to steady temperature u(x) on [0, 1] with u(0)=u(1)=0.",
            Self::TransientHeat1d => "Maps initial temperature u0(x) to space-time field u(x, t) on [0, 1] x [0, 0.2] s.",
            Self::Burgers1d => "Maps periodic initial velocity u0(x) to viscous Burgers evolution u(x, t) via exact Cole-Hopf states.",
            Self::Poisson2d => "Maps harmonic boundary distribution to steady 2D Poisson field u(x, y) on [0, 1]^2.",
            Self::Darcy2d => "Maps spatially varying permeability a(x, y) to 2D Darcy pressure u(x, y) on [0, 1]^2.",
        }
    }

    fn default_config(self) -> PinoConfig {
        match self {
            Self::SteadyHeat1dVarK => PinoConfig {
                grid: PinoGrid::Grid1d { n: 32, domain: (0.0, 1.0), periodic: false },
                in_channels: 1,
                out_channels: 1,
                width: 16,
                proj_width: 32,
                n_layers: 3,
                modes_x: 8,
                modes_y: 8,
                pad: 4,
                pad_mode: PadMode::Reflect,
                activation: PinoActivation::Gelu,
                append_grid: true,
                pde: PinoPde::SteadyHeat1d { diffusivity: 1.0, source: 2.0, input_is_diffusivity: true },
                diff_method: DiffMethod::Hybrid,
                epochs: 220,
                lr: 5e-3,
                weight_decay: 1e-5,
                lbfgs_iters: 30,
                lambda_data: 1.0,
                lambda_pde: 0.05,
                lambda_ic: 10.0,
                lambda_bc: 10.0,
                relative_l2_data: true,
                seed: 42,
            },
            Self::TransientHeat1d => PinoConfig {
                grid: PinoGrid::Grid2d {
                    nx: 20,
                    ny: 14,
                    domain_x: (0.0, 1.0),
                    domain_y: (0.0, 0.2),
                    periodic_x: false,
                    periodic_y: false,
                },
                in_channels: 1,
                out_channels: 1,
                width: 16,
                proj_width: 32,
                n_layers: 3,
                modes_x: 6,
                modes_y: 6,
                pad: 3,
                pad_mode: PadMode::Reflect,
                activation: PinoActivation::Gelu,
                append_grid: true,
                pde: PinoPde::TransientHeat1d { alpha: 0.15, source: 0.0 },
                diff_method: DiffMethod::Hybrid,
                epochs: 180,
                lr: 5e-3,
                weight_decay: 1e-5,
                lbfgs_iters: 25,
                lambda_data: 1.0,
                lambda_pde: 0.05,
                lambda_ic: 10.0,
                lambda_bc: 10.0,
                relative_l2_data: true,
                seed: 42,
            },
            Self::Burgers1d => PinoConfig {
                grid: PinoGrid::Grid2d {
                    nx: 24,
                    ny: 12,
                    domain_x: (0.0, 1.0),
                    domain_y: (0.0, 0.15),
                    periodic_x: true,
                    periodic_y: false,
                },
                in_channels: 1,
                out_channels: 1,
                width: 16,
                proj_width: 32,
                n_layers: 3,
                modes_x: 8,
                modes_y: 6,
                pad: 3,
                pad_mode: PadMode::Reflect,
                activation: PinoActivation::Gelu,
                append_grid: true,
                pde: PinoPde::Burgers1d { nu: 0.05 },
                diff_method: DiffMethod::Hybrid,
                epochs: 180,
                lr: 5e-3,
                weight_decay: 1e-5,
                lbfgs_iters: 25,
                lambda_data: 1.0,
                lambda_pde: 0.02,
                lambda_ic: 10.0,
                lambda_bc: 0.0,
                relative_l2_data: true,
                seed: 42,
            },
            Self::Poisson2d => PinoConfig {
                grid: PinoGrid::Grid2d {
                    nx: 16,
                    ny: 16,
                    domain_x: (0.0, 1.0),
                    domain_y: (0.0, 1.0),
                    periodic_x: false,
                    periodic_y: false,
                },
                in_channels: 1,
                out_channels: 1,
                width: 16,
                proj_width: 32,
                n_layers: 3,
                modes_x: 6,
                modes_y: 6,
                pad: 3,
                pad_mode: PadMode::Reflect,
                activation: PinoActivation::Gelu,
                append_grid: true,
                pde: PinoPde::Poisson2d { diffusivity: 1.0, source: 1.0 },
                diff_method: DiffMethod::Hybrid,
                epochs: 180,
                lr: 5e-3,
                weight_decay: 1e-5,
                lbfgs_iters: 25,
                lambda_data: 1.0,
                lambda_pde: 0.05,
                lambda_ic: 0.0,
                lambda_bc: 10.0,
                relative_l2_data: true,
                seed: 42,
            },
            Self::Darcy2d => PinoConfig {
                grid: PinoGrid::Grid2d {
                    nx: 14,
                    ny: 14,
                    domain_x: (0.0, 1.0),
                    domain_y: (0.0, 1.0),
                    periodic_x: false,
                    periodic_y: false,
                },
                in_channels: 1,
                out_channels: 1,
                width: 16,
                proj_width: 32,
                n_layers: 3,
                modes_x: 6,
                modes_y: 6,
                pad: 3,
                pad_mode: PadMode::Reflect,
                activation: PinoActivation::Gelu,
                append_grid: true,
                pde: PinoPde::Darcy2d { forcing: 1.0 },
                diff_method: DiffMethod::Hybrid,
                epochs: 180,
                lr: 5e-3,
                weight_decay: 1e-5,
                lbfgs_iters: 25,
                lambda_data: 1.0,
                lambda_pde: 0.05,
                lambda_ic: 0.0,
                lambda_bc: 10.0,
                relative_l2_data: true,
                seed: 42,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PdeTag {
    None,
    SteadyHeat1d,
    TransientHeat1d,
    Burgers1d,
    Wave1d,
    Darcy2d,
    Poisson2d,
    AdvectionDiffusion2d,
    NavierStokesVorticity2d,
}

impl PdeTag {
    const ALL: [Self; 9] = [
        Self::None,
        Self::SteadyHeat1d,
        Self::TransientHeat1d,
        Self::Burgers1d,
        Self::Wave1d,
        Self::Darcy2d,
        Self::Poisson2d,
        Self::AdvectionDiffusion2d,
        Self::NavierStokesVorticity2d,
    ];

    fn from_pde(p: &PinoPde) -> Self {
        match p {
            PinoPde::None => Self::None,
            PinoPde::SteadyHeat1d { .. } => Self::SteadyHeat1d,
            PinoPde::TransientHeat1d { .. } => Self::TransientHeat1d,
            PinoPde::Burgers1d { .. } => Self::Burgers1d,
            PinoPde::Wave1d { .. } => Self::Wave1d,
            PinoPde::Darcy2d { .. } => Self::Darcy2d,
            PinoPde::Poisson2d { .. } => Self::Poisson2d,
            PinoPde::AdvectionDiffusion2d { .. } => Self::AdvectionDiffusion2d,
            PinoPde::NavierStokesVorticity2d { .. } => Self::NavierStokesVorticity2d,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::None => "None (pure FNO data)",
            Self::SteadyHeat1d => "1D Steady Heat",
            Self::TransientHeat1d => "1D Transient Heat",
            Self::Burgers1d => "1D Viscous Burgers",
            Self::Wave1d => "1D Damped Wave",
            Self::Darcy2d => "2D Darcy Flow",
            Self::Poisson2d => "2D Poisson",
            Self::AdvectionDiffusion2d => "2D Advection-Diffusion",
            Self::NavierStokesVorticity2d => "2D Navier-Stokes Vorticity",
        }
    }

    fn default_pde(self) -> PinoPde {
        match self {
            Self::None => PinoPde::None,
            Self::SteadyHeat1d => PinoPde::SteadyHeat1d { diffusivity: 1.0, source: 2.0, input_is_diffusivity: true },
            Self::TransientHeat1d => PinoPde::TransientHeat1d { alpha: 0.15, source: 0.0 },
            Self::Burgers1d => PinoPde::Burgers1d { nu: 0.05 },
            Self::Wave1d => PinoPde::Wave1d { c: 1.0, damping: 0.0 },
            Self::Darcy2d => PinoPde::Darcy2d { forcing: 1.0 },
            Self::Poisson2d => PinoPde::Poisson2d { diffusivity: 1.0, source: 1.0 },
            Self::AdvectionDiffusion2d => {
                PinoPde::AdvectionDiffusion2d { vx: 1.0, vy: 0.0, alpha: 0.05, reaction: 0.0, source: 0.0 }
            }
            Self::NavierStokesVorticity2d => {
                PinoPde::NavierStokesVorticity2d { nu: 0.01, forcing_amp: 4.0, forcing_k: 4 }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SrFactor {
    X1,
    X2,
    X4,
}

impl SrFactor {
    fn mul(self) -> usize {
        match self {
            Self::X1 => 1,
            Self::X2 => 2,
            Self::X4 => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FieldPreviewLayer {
    Predicted,
    TtoRefined,
    Input,
}

type TrainSlot = Arc<Mutex<Option<Result<(PinoModel, Option<PinoPreset>), String>>>>;
type TtoSlot = Arc<Mutex<Option<Result<PinoTtoResult, String>>>>;

struct TrainJob {
    slot: TrainSlot,
    cancel: Arc<AtomicBool>,
    started: Instant,
    label: String,
}

struct TtoJob {
    slot: TtoSlot,
    started: Instant,
}

struct EvalCache {
    key: u64,
    grid: PinoGrid,
    input: Vec<f64>,
    pred: Vec<f64>,
    exact: Option<Vec<f64>>,
    sample_for_tto: PinoSample,
    pde_rmse: f64,
    tex_key: u64,
    tex: Option<TextureHandle>,
}

struct PinoState {
    source_mode: SourceMode,
    // Interactive BC & Reconstructed Field Lab state
    bc_playground: Option<InteractivePdePlayground>,
    bc_eval: Option<Result<InteractiveFieldEval, String>>,
    bc_eval_key: u64,
    bc_view_layer: BcFieldLayer,
    bc_show_sensors: bool,
    bc_cmap: Colormap,
    bc_tex_key: u64,
    bc_tex: Option<TextureHandle>,
    bc_pino_samples: usize,
    bc_apply_notice: Option<Result<Vec<String>, String>>,
    bc_last_inv_sig: Option<(usize, u64)>,
    bc_initialized: bool,
    bc_is_sample: bool,
    // Model-results source options (driven by Part & Quantity selector)
    res_selected_part: String,
    res_selected_qty: String,
    res_kind: ResultSourceKind,
    res_pde_comp: String,
    res_part: usize,
    res_channels: Vec<String>,
    res_last_only: bool,
    res_time_as_param: bool,
    res_every: usize,
    res_grid_2d: bool,
    res_nx: usize,
    res_ny: usize,
    // Preset options (opt-in only; never preloaded by default)
    preset: Option<PinoPreset>,
    preset_samples: usize,
    // Architecture & training config
    config: PinoConfig,
    // Active jobs & trained model
    train_job: Option<TrainJob>,
    tto_job: Option<TtoJob>,
    model: Option<PinoModel>,
    trained_preset: Option<PinoPreset>,
    model_rev: u64,
    // Post-training inspection controls
    sr_factor: SrFactor,
    test_slider: f64,
    param_vals: Vec<f64>,
    show_input_1d: bool,
    preview_layer: FieldPreviewLayer,
    cmap: Colormap,
    tto_cfg: PinoTtoConfig,
    tto_res: Option<PinoTtoResult>,
    eval_cache: Option<EvalCache>,
    error: Option<String>,
    notice: Option<String>,
}

impl PinoState {
    fn new() -> Self {
        Self {
            source_mode: SourceMode::ModelResults,
            bc_playground: None,
            bc_eval: None,
            bc_eval_key: 0,
            bc_view_layer: BcFieldLayer::Live,
            bc_show_sensors: true,
            bc_cmap: Colormap::Viridis,
            bc_tex_key: 0,
            bc_tex: None,
            bc_pino_samples: 14,
            bc_apply_notice: None,
            bc_last_inv_sig: None,
            bc_initialized: false,
            bc_is_sample: false,
            res_selected_part: String::new(),
            res_selected_qty: String::new(),
            res_kind: ResultSourceKind::PdeField,
            res_pde_comp: String::new(),
            res_part: 0,
            res_channels: Vec::new(),
            res_last_only: true,
            res_time_as_param: false,
            res_every: 1,
            res_grid_2d: false,
            res_nx: 16,
            res_ny: 16,
            preset: None,
            preset_samples: 12,
            config: PinoConfig::default(),
            train_job: None,
            tto_job: None,
            model: None,
            trained_preset: None,
            model_rev: 0,
            sr_factor: SrFactor::X1,
            test_slider: 0.45,
            param_vals: Vec::new(),
            show_input_1d: false,
            preview_layer: FieldPreviewLayer::Predicted,
            cmap: Colormap::Viridis,
            tto_cfg: PinoTtoConfig::default(),
            tto_res: None,
            eval_cache: None,
            error: None,
            notice: None,
        }
    }

    fn set_model(&mut self, model: PinoModel, preset: Option<PinoPreset>) {
        self.param_vals = model.bounds().iter().map(|&(a, b)| 0.5 * (a + b)).collect();
        self.config = model.config().clone();
        self.model = Some(model);
        self.trained_preset = preset;
        self.model_rev = self.model_rev.wrapping_add(1);
        self.sr_factor = SrFactor::X1;
        self.tto_res = None;
        self.preview_layer = FieldPreviewLayer::Predicted;
        self.eval_cache = None;
    }

    fn load_bc_playground(
        &mut self,
        pg: InteractivePdePlayground,
        inv_sig_val: Option<(usize, u64)>,
        is_sample: bool,
    ) {
        self.config = pg.default_pino_config();
        self.bc_playground = Some(pg);
        self.bc_eval = None;
        self.bc_eval_key = 0;
        self.bc_tex_key = 0;
        self.bc_tex = None;
        self.bc_view_layer = BcFieldLayer::Live;
        self.bc_apply_notice = None;
        self.bc_last_inv_sig = inv_sig_val;
        self.bc_initialized = true;
        self.bc_is_sample = is_sample;
    }

    fn clear_bc_playground(&mut self) {
        self.bc_playground = None;
        self.bc_eval = None;
        self.bc_eval_key = 0;
        self.bc_tex_key = 0;
        self.bc_tex = None;
        self.bc_apply_notice = None;
        self.bc_is_sample = false;
    }
}

/// Returns `true` when `project` has its own inverse setup/result or `pde_field_2d` component that
/// can drive the Interactive BC & Field Lab without falling back to a synthetic sample model.
pub fn project_has_bc_lab_source(
    project: &Project,
    setup: Option<&InverseSetup>,
    result: Option<&InverseResult>,
) -> bool {
    if result.is_some() {
        return true;
    }
    if setup
        .or(project.inverse.as_ref())
        .is_some_and(|s| s.pde.is_some() || !s.sensors.is_empty() || !s.unknowns.is_empty())
    {
        return true;
    }
    project.components.iter().any(|c| c.kind == omp::pde::field2d::KIND)
}

fn inv_result_sig(result: Option<&InverseResult>) -> Option<(usize, u64)> {
    result.map(|r| {
        (
            r.estimates.len().wrapping_add(r.field_values.len().wrapping_shl(16)),
            r.wall_time.to_bits(),
        )
    })
}

thread_local! {
    static STATE: RefCell<HashMap<u64, PinoState>> = RefCell::new(HashMap::new());
}

/// Drops cached PINO workbench state for closed document tabs.
pub fn retain_models(open: &[u64]) {
    STATE.with(|s| s.borrow_mut().retain(|k, _| open.contains(k)));
}

/// Seeds the PINO & BC Lab directly from the active document's inverse setup/result (and loads any
/// PINO operator trained during the inverse solve immediately).
pub fn seed_from_inverse(
    doc_id: u64,
    project: &Project,
    setup: Option<&InverseSetup>,
    result: Option<&InverseResult>,
) {
    let has_src = project_has_bc_lab_source(project, setup, result);
    let sig = inv_result_sig(result);
    STATE.with(|s| {
        let mut map = s.borrow_mut();
        let st = map.entry(doc_id).or_insert_with(PinoState::new);
        st.source_mode = SourceMode::BcLab;
        if has_src {
            let pg = build_interactive_playground(project, setup, result);
            st.load_bc_playground(pg, sig, false);
        } else {
            st.clear_bc_playground();
            st.bc_initialized = true;
        }
        st.error = None;
        if let Some(mdl) = result.and_then(|r| r.trained_pino.as_ref()) {
            st.set_model(mdl.as_ref().clone(), None);
            st.notice = Some("Loaded trained PINO operator from inverse solve into PINO & BC Lab.".into());
        }
    });
}

/// Ensures the Interactive BC & Reconstructed Field Lab is initialized from the active model when
/// it has an inverse setup/result or 2D PDE field (without preloading a fallback sample model),
/// and activates `SourceMode::BcLab`.
pub fn open_bc_lab(
    doc_id: u64,
    project: &Project,
    setup: Option<&InverseSetup>,
    result: Option<&InverseResult>,
) {
    let has_src = project_has_bc_lab_source(project, setup, result);
    let sig = inv_result_sig(result);
    STATE.with(|s| {
        let mut map = s.borrow_mut();
        let st = map.entry(doc_id).or_insert_with(PinoState::new);
        if has_src {
            if st.bc_playground.is_none() || st.bc_is_sample || st.bc_last_inv_sig != sig {
                let pg = build_interactive_playground(project, setup, result);
                st.load_bc_playground(pg, sig, false);
            }
        } else if !st.bc_is_sample {
            st.clear_bc_playground();
        }
        if st.model.is_none()
            && let Some(mdl) = result.and_then(|r| r.trained_pino.as_ref())
        {
            st.set_model(mdl.as_ref().clone(), None);
        }
        st.source_mode = SourceMode::BcLab;
        st.bc_initialized = true;
    });
}

/// Renders the PINO operator & Interactive BC Lab workbench inside `Workspace::Rom` -> `RomSubView::Pino`.
pub fn show_contents(
    ui: &mut egui::Ui,
    doc_id: u64,
    project: &mut Project,
    results: &[CaseResult],
    inverse_result: Option<&InverseResult>,
) -> PinoUiAction {
    STATE.with(|s| {
        let mut map = s.borrow_mut();
        let st = map.entry(doc_id).or_insert_with(PinoState::new);
        if !st.bc_initialized && inverse_result.is_some() {
            let pg = build_interactive_playground(project, project.inverse.as_ref(), inverse_result);
            st.load_bc_playground(pg, inv_result_sig(inverse_result), false);
            if st.model.is_none()
                && let Some(mdl) = inverse_result.and_then(|r| r.trained_pino.as_ref())
            {
                st.set_model(mdl.as_ref().clone(), None);
            }
            st.source_mode = SourceMode::BcLab;
        }
        show_body(ui, st, project, results, inverse_result)
    })
}

fn show_body(
    ui: &mut egui::Ui,
    st: &mut PinoState,
    project: &mut Project,
    results: &[CaseResult],
    inverse_result: Option<&InverseResult>,
) -> PinoUiAction {
    let mut action = PinoUiAction::None;
    poll_jobs(ui.ctx(), st);

    egui::ScrollArea::vertical().id_salt("pino_view_scroll").auto_shrink([false, false]).show(ui, |ui| {
        viewkit::page_column(ui, |ui| {
            // Top workflow navigation & hint bar
            let nav_act = show_pino_nav_bar(ui, st, project, inverse_result);
            if nav_act != PinoUiAction::None {
                action = nav_act;
            }

            viewkit::page_header(
                ui,
                "PINO Operator & Interactive BC Lab",
                "Play with boundary/initial conditions on the reconstructed field, compare Live vs. Baseline, train Fourier Neural Operators, and run 2x/4x super-resolution & TTO.",
            );

            let info_text = match st.source_mode {
                SourceMode::ModelResults => {
                    "Pick a model part and spatial field (or 2+ channels) from completed simulation results, configure the Fourier operator, and train a PINO surrogate over your case parameters."
                }
                SourceMode::BcLab => {
                    "Drag boundary/initial condition sliders to explore how the reconstructed field responds, compare Delta vs. recovered baseline, send to the 3D ROM Explorer, or click 'Train PINO on BC family' for 2x/4x super-resolution & TTO."
                }
                SourceMode::Preset => {
                    "Choose a built-in 1D/2D PDE preset to quickly train, inspect, and test Fourier Neural Operators with 2x/4x super-resolution and Test-Time Optimization."
                }
            };
            viewkit::status_banner(ui, Severity::Info, info_text);
            ui.add_space(theme::SP_SM);

            if st.source_mode == SourceMode::BcLab {
                let lab_act = show_bc_lab_section(ui, st, project, inverse_result);
                if lab_act != PinoUiAction::None {
                    action = lab_act;
                }
            } else {
                show_source_card(ui, st, project, results);
                ui.add_space(theme::SP_SM);
                show_architecture_card(ui, st);
                ui.add_space(theme::SP_SM);
                show_train_bar(ui, st, project, results);
            }

            if let Some(err) = &st.error {
                ui.add_space(theme::SP_XS);
                viewkit::status_banner(ui, Severity::Error, err);
            }
            if let Some(msg) = &st.notice {
                ui.add_space(theme::SP_XS);
                viewkit::status_banner(ui, Severity::Success, msg);
            }

            if st.model.is_some() {
                ui.add_space(theme::SP_MD);
                let post_act = show_post_training_section(ui, st);
                if post_act != PinoUiAction::None {
                    action = post_act;
                }
            }
        });
    });

    action
}

fn show_pino_nav_bar(
    ui: &mut egui::Ui,
    st: &mut PinoState,
    project: &Project,
    inverse_result: Option<&InverseResult>,
) -> PinoUiAction {
    let dark = ui.visuals().dark_mode;
    let mut act = PinoUiAction::None;
    let has_inv = project.inverse.is_some() || inverse_result.is_some();

    egui::Frame::new()
        .fill(theme::panel_alt_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_default(dark)))
        .corner_radius(CornerRadius::same(theme::r_md()))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                let prev = st.source_mode;
                viewkit::segmented(
                    ui,
                    &mut st.source_mode,
                    &[
                        (SourceMode::ModelResults, "Model Results"),
                        (SourceMode::BcLab, "BC & Field Lab"),
                        (SourceMode::Preset, "Built-in PDE Presets"),
                    ],
                );
                if st.source_mode == SourceMode::BcLab
                    && prev != SourceMode::BcLab
                    && st.bc_playground.is_none()
                    && project_has_bc_lab_source(project, project.inverse.as_ref(), inverse_result)
                {
                    let pg = build_interactive_playground(project, project.inverse.as_ref(), inverse_result);
                    st.load_bc_playground(pg, inv_result_sig(inverse_result), false);
                }

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(4.0);

                let can_open_explorer = (st.source_mode == SourceMode::BcLab && st.bc_playground.is_some())
                    || st.model.as_ref().is_some_and(|m| !m.param_names().is_empty());
                if ui
                    .add_enabled(can_open_explorer, icons::button(vi::SURFACE, "Open in 3D ROM Explorer →"))
                    .on_hover_text("Explore the current BC playground or trained parametric PINO operator live in 3D")
                    .on_disabled_hover_text(
                        "Train or load a parametric PINO operator (or open a BC Lab playground) first",
                    )
                    .clicked()
                {
                    if st.source_mode == SourceMode::BcLab
                        && let Some(pg) = st.bc_playground.as_ref()
                    {
                        rom_explorer::submit_inverse_playground(pg.clone());
                    } else if let Some(m) = st.model.as_ref()
                        && !m.param_names().is_empty()
                    {
                        rom_explorer::submit(Box::new(m.clone()));
                    }
                    act = PinoUiAction::OpenInExplorer;
                }

                if has_inv {
                    if ui
                        .add(icons::button(vi::FIELD, "← Inverse Reconstructed Field"))
                        .on_hover_text("Jump back to the Inverse Reconstructed Field & cross-section view")
                        .clicked()
                    {
                        act = PinoUiAction::GoToInverseField;
                    }
                } else if ui
                    .add(icons::button(vi::TARGET, "Inverse Setup →"))
                    .on_hover_text("Estimate unknown boundary or initial conditions from sensor measurements")
                    .clicked()
                {
                    act = PinoUiAction::GoToInverseSetup;
                }
            });
        });
    ui.add_space(theme::SP_SM);
    act
}

fn poll_jobs(ctx: &egui::Context, st: &mut PinoState) {
    if let Some(job) = &st.train_job {
        let done = job.slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(res) = done {
            let cancelled = job.cancel.load(Ordering::Relaxed);
            let elapsed = job.started.elapsed().as_secs_f64();
            st.train_job = None;
            if !cancelled {
                match res {
                    Ok((model, preset)) => {
                        let summary = format!(
                            "Trained PINO ({} params) in {:.2} s — rel L2 = {:.3e}, PDE RMSE = {:.3e}",
                            model.n_params(),
                            elapsed,
                            model.train_rel_l2(),
                            model.train_pde_rmse(),
                        );
                        st.set_model(model, preset);
                        st.error = None;
                        st.notice = Some(summary);
                    }
                    Err(e) => {
                        st.error = Some(e);
                        st.notice = None;
                    }
                }
            }
        } else {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
    }

    if let Some(job) = &st.tto_job {
        let done = job.slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(res) = done {
            let elapsed = job.started.elapsed().as_secs_f64();
            st.tto_job = None;
            match res {
                Ok(tto) => {
                    let msg = format!(
                        "TTO complete in {:.2} s — PDE RMSE {:.3e} -> {:.3e}",
                        elapsed, tto.pde_rmse_before, tto.pde_rmse_after
                    );
                    st.tto_res = Some(tto);
                    st.preview_layer = FieldPreviewLayer::TtoRefined;
                    if let Some(c) = &mut st.eval_cache {
                        c.tex_key = 0;
                    }
                    st.error = None;
                    st.notice = Some(msg);
                }
                Err(e) => {
                    st.error = Some(format!("TTO failed: {e}"));
                }
            }
        } else {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
    }
}

fn show_source_card(ui: &mut egui::Ui, st: &mut PinoState, project: &Project, results: &[CaseResult]) {
    let dark = ui.visuals().dark_mode;
    viewkit::card(
        ui,
        "1. Training Data Source",
        Some("Use completed model run snapshots or a built-in PDE operator benchmark"),
        |ui| {
            match st.source_mode {
                SourceMode::BcLab => {}
                SourceMode::Preset => {
                    let prev = st.preset;
                    viewkit::form_row(ui, "PDE operator preset", "Optional built-in parametric PDE benchmark", "", |ui| {
                        egui::ComboBox::from_id_salt("pino_preset_combo")
                            .selected_text(st.preset.map_or("Select a PDE preset…", PinoPreset::label))
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut st.preset, None, "None (select a preset)");
                                for p in PinoPreset::ALL {
                                    ui.selectable_value(&mut st.preset, Some(p), p.label());
                                }
                            });
                    });
                    if st.preset != prev {
                        if let Some(p) = st.preset {
                            st.config = p.default_config();
                        } else {
                            st.config = PinoConfig::default();
                        }
                    }
                    if let Some(p) = st.preset {
                        ui.label(RichText::new(p.summary()).small().color(theme::ink_muted(dark)));
                        ui.add_space(theme::SP_XS);
                        viewkit::form_row(ui, "Training samples", "Number of operator input/output pairs generated", "", |ui| {
                            numfield::bounded_drag(ui, &mut st.preset_samples, 2.0, 64.0, |dv| dv.speed(1.0));
                        });
                        show_grid_editor(ui, &mut st.config.grid, "preset");
                    } else {
                        viewkit::status_banner(
                            ui,
                            Severity::Info,
                            "No preset loaded. Pick a built-in PDE benchmark above to experiment standalone, or use Model Results to train a PINO operator on your active model.",
                        );
                    }
                }
                SourceMode::ModelResults => {
                    let ok_results: Vec<&CaseResult> = results.iter().filter(|r| r.error.is_none()).collect();
                    let parts = discover_model_parts(project, &ok_results);

                    if parts.is_empty() {
                        viewkit::status_banner(
                            ui,
                            Severity::Info,
                            "This model has no components with selectable fields or channels yet. Add parts to the model map, run a study, or pick an optional preset.",
                        );
                    } else {
                        if ok_results.is_empty() {
                            viewkit::status_banner(
                                ui,
                                Severity::Info,
                                "Select a part and quantity from your model below, then run a study (F5) to generate training snapshots.",
                            );
                            ui.add_space(theme::SP_XS);
                        }

                        // Ensure selected part & quantity stay valid for the current model.
                        if !parts.iter().any(|p| p.name == st.res_selected_part) {
                            st.res_selected_part = parts[0].name.clone();
                            st.res_selected_qty.clear();
                            st.res_channels.clear();
                        }
                        let part_idx = parts.iter().position(|p| p.name == st.res_selected_part).unwrap_or(0);
                        let cur_part = &parts[part_idx];
                        if !cur_part.quantities.iter().any(|q| q.id == st.res_selected_qty)
                            && let Some(first_q) = cur_part.quantities.first()
                        {
                            apply_quantity_selection(st, first_q);
                        }

                        // 1. Part selector
                        let prev_part = st.res_selected_part.clone();
                        let part_label = format!("{}  ({})", cur_part.name, cur_part.kind_label);
                        viewkit::form_row(
                            ui,
                            "Part",
                            "Component or part in the active model",
                            "",
                            |ui| {
                                egui::ComboBox::from_id_salt("pino_res_part_combo")
                                    .width(260.0)
                                    .selected_text(part_label)
                                    .show_ui(ui, |ui| {
                                        for p in &parts {
                                            let badge = if p.has_spatial_field {
                                                "field"
                                            } else {
                                                "channels"
                                            };
                                            let txt = format!("{}  ({} · {badge})", p.name, p.kind_label);
                                            ui.selectable_value(&mut st.res_selected_part, p.name.clone(), txt);
                                        }
                                    });
                            },
                        );

                        if st.res_selected_part != prev_part
                            && let Some(np) = parts.iter().find(|p| p.name == st.res_selected_part)
                            && let Some(first_q) = np.quantities.first()
                        {
                            // Preserve multi-channel list when switching parts to add another channel;
                            // otherwise bind directly to the new part's primary quantity.
                            if matches!(first_q.target, QuantityTarget::Channel { .. }) && st.res_kind == ResultSourceKind::Channels {
                                st.res_selected_qty = first_q.id.clone();
                            } else {
                                apply_quantity_selection(st, first_q);
                            }
                        }

                        let part_idx = parts.iter().position(|p| p.name == st.res_selected_part).unwrap_or(0);
                        let cur_part = &parts[part_idx];
                        let cur_qty = cur_part
                            .quantities
                            .iter()
                            .find(|q| q.id == st.res_selected_qty)
                            .or_else(|| cur_part.quantities.first());

                        // 2. Quantity selector (filtered to the chosen Part)
                        let qty_display = |q: &PartQuantityEntry| -> String {
                            if q.unit.is_empty() {
                                format!("{}  —  {}", q.label, q.detail)
                            } else {
                                format!("{} [{}]  —  {}", q.label, q.unit, q.detail)
                            }
                        };
                        let cur_qty_text = cur_qty.map(qty_display).unwrap_or_else(|| "Select a quantity…".into());
                        let mut picked_qty: Option<PartQuantityEntry> = None;
                        viewkit::form_row(
                            ui,
                            "Quantity",
                            "Field or channel belonging to the selected part",
                            "",
                            |ui| {
                                egui::ComboBox::from_id_salt("pino_res_qty_combo")
                                    .width(300.0)
                                    .selected_text(cur_qty_text)
                                    .show_ui(ui, |ui| {
                                        for q in &cur_part.quantities {
                                            let selected = st.res_selected_qty == q.id;
                                            if ui.selectable_label(selected, qty_display(q)).clicked() {
                                                picked_qty = Some(q.clone());
                                            }
                                        }
                                    });
                            },
                        );
                        if let Some(q) = picked_qty {
                            apply_quantity_selection(st, &q);
                        }

                        // Refresh active quantity after any change and sync exact result-side indices
                        let cur_qty = cur_part
                            .quantities
                            .iter()
                            .find(|q| q.id == st.res_selected_qty)
                            .or_else(|| cur_part.quantities.first());
                        if let Some(q) = cur_qty {
                            match &q.target {
                                QuantityTarget::PdeField { comp } => {
                                    st.res_kind = ResultSourceKind::PdeField;
                                    st.res_pde_comp = comp.clone();
                                }
                                QuantityTarget::PartTemperature { part } => {
                                    st.res_kind = ResultSourceKind::PartTemperature;
                                    st.res_part = *part;
                                }
                                QuantityTarget::Stress { part } => {
                                    st.res_kind = ResultSourceKind::Stress;
                                    st.res_part = *part;
                                }
                                QuantityTarget::NodeField => {
                                    st.res_kind = ResultSourceKind::NodeField;
                                }
                                QuantityTarget::AllPartChannels { specs } => {
                                    st.res_kind = ResultSourceKind::Channels;
                                    if st.res_channels.is_empty() {
                                        st.res_channels = specs.clone();
                                    }
                                }
                                QuantityTarget::Channel { .. } => {
                                    st.res_kind = ResultSourceKind::Channels;
                                }
                            }
                        }

                        // Multi-channel vector chips when selecting scalar channel quantities
                        if st.res_kind == ResultSourceKind::Channels {
                            ui.add_space(theme::SP_XS);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(format!("Channel vector ({} selected):", st.res_channels.len()))
                                        .small()
                                        .color(theme::ink_muted(dark)),
                                );
                                if let Some(q) = cur_qty
                                    && let QuantityTarget::Channel { spec } = &q.target
                                    && !st.res_channels.contains(spec)
                                    && ui
                                        .small_button("+ Add selected")
                                        .on_hover_text("Add the currently selected Part & Quantity channel to the snapshot vector")
                                        .clicked()
                                {
                                    st.res_channels.push(spec.clone());
                                }
                                if !st.res_channels.is_empty() && ui.small_button("Clear").clicked() {
                                    st.res_channels.clear();
                                }
                            });
                            if !st.res_channels.is_empty() {
                                let mut remove_spec: Option<String> = None;
                                let row_max_w = ui.available_width().max(120.0);
                                let spacing = 5.0_f32;
                                let chip_font = FontId::proportional(theme::FONT_MIN);
                                let chip_widths: Vec<f32> = st
                                    .res_channels
                                    .iter()
                                    .map(|spec| {
                                        let tw = ui
                                            .painter()
                                            .layout_no_wrap(
                                                spec.clone(),
                                                chip_font.clone(),
                                                theme::ink_primary(dark),
                                            )
                                            .size()
                                            .x;
                                        (tw + 30.0).min(row_max_w)
                                    })
                                    .collect();
                                let mut rows: Vec<Vec<usize>> = Vec::new();
                                let mut cur_row: Vec<usize> = Vec::new();
                                let mut cur_w = 0.0_f32;
                                for (idx, &cw) in chip_widths.iter().enumerate() {
                                    let add_w = if cur_row.is_empty() { cw } else { spacing + cw };
                                    if !cur_row.is_empty() && cur_w + add_w > row_max_w {
                                        rows.push(std::mem::take(&mut cur_row));
                                        cur_w = 0.0;
                                    }
                                    cur_w += if cur_row.is_empty() { cw } else { spacing + cw };
                                    cur_row.push(idx);
                                }
                                if !cur_row.is_empty() {
                                    rows.push(cur_row);
                                }
                                let prev_y = ui.spacing().item_spacing.y;
                                ui.spacing_mut().item_spacing.y = 4.0;
                                for row in rows {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = spacing;
                                        for idx in row {
                                            let spec = &st.res_channels[idx];
                                            let lbl_w = (chip_widths[idx] - 30.0).max(4.0);
                                            egui::Frame::new()
                                                .fill(theme::well_fill(dark))
                                                .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
                                                .corner_radius(CornerRadius::same(theme::r_sm()))
                                                .inner_margin(Margin::symmetric(5, 2))
                                                .show(ui, |ui| {
                                                    ui.horizontal(|ui| {
                                                        ui.spacing_mut().item_spacing.x = 4.0;
                                                        ui.spacing_mut().button_padding = vec2(1.0, 1.0);
                                                        ui.spacing_mut().interact_size = vec2(13.0, 13.0);
                                                        ui.allocate_ui_with_layout(
                                                            vec2(lbl_w, 15.0),
                                                            egui::Layout::left_to_right(egui::Align::Center),
                                                            |ui| {
                                                                ui.add(
                                                                    egui::Label::new(
                                                                        RichText::new(spec).size(theme::FONT_MIN),
                                                                    )
                                                                    .truncate(),
                                                                );
                                                            },
                                                        );
                                                        if ui
                                                            .add(
                                                                egui::Button::new(icons::atom_sized(ic::CLOSE, 11.0))
                                                                    .frame_when_inactive(false),
                                                            )
                                                            .on_hover_text("Remove channel")
                                                            .clicked()
                                                        {
                                                            remove_spec = Some(spec.clone());
                                                        }
                                                    });
                                                });
                                        }
                                    });
                                }
                                ui.spacing_mut().item_spacing.y = prev_y;
                                if let Some(rm) = remove_spec {
                                    st.res_channels.retain(|s| s != &rm);
                                }
                            }
                            if st.res_channels.len() < 2 {
                                ui.label(
                                    RichText::new("Select at least 2 channels (pick 'All channels' or switch Part/Quantity to add more) or choose a spatial field.")
                                        .small()
                                        .color(theme::warn(dark)),
                                );
                            }
                        }

                        ui.add_space(theme::SP_XS);
                        ui.horizontal_wrapped(|ui| {
                            ui.checkbox(&mut st.res_last_only, "Last frame per case");
                            ui.checkbox(&mut st.res_time_as_param, "Include time t as parameter");
                            if !st.res_last_only {
                                ui.label("Stride:");
                                ui.add(egui::DragValue::new(&mut st.res_every).range(1..=100));
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.checkbox(&mut st.res_grid_2d, "Treat snapshots as 2D grid");
                            if st.res_grid_2d {
                                ui.label("nx:");
                                ui.add(egui::DragValue::new(&mut st.res_nx).range(2..=512));
                                ui.label("ny:");
                                ui.add(egui::DragValue::new(&mut st.res_ny).range(2..=512));
                            }
                        });
                        let n_params = project.cases.params.len() + usize::from(st.res_time_as_param);
                        let target_desc = cur_qty
                            .map(|q| format!("{} · {}", cur_part.name, q.label))
                            .unwrap_or_else(|| st.res_kind.label().to_string());
                        ui.label(
                            RichText::new(format!(
                                "Target: {target_desc}  |  Available: {} ({} case parameter(s)).",
                                viewkit::plural(ok_results.len(), "completed case"),
                                n_params
                            ))
                            .small()
                            .color(theme::ink_secondary(dark)),
                        );
                    }
                }
            }
        },
    );
}

fn show_grid_editor(ui: &mut egui::Ui, grid: &mut PinoGrid, salt: &str) {
    match grid {
        PinoGrid::Grid1d { n, domain, periodic } => {
            ui.horizontal_wrapped(|ui| {
                ui.label("1D grid n:");
                ui.add(egui::DragValue::new(n).range(8..=256));
                ui.label("Domain:");
                ui.add(egui::DragValue::new(&mut domain.0).speed(0.05));
                ui.label("..");
                ui.add(egui::DragValue::new(&mut domain.1).speed(0.05));
                ui.checkbox(periodic, "Periodic");
            });
        }
        PinoGrid::Grid2d { nx, ny, domain_x, domain_y, periodic_x, periodic_y } => {
            ui.push_id(salt, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label("2D grid nx:");
                    ui.add(egui::DragValue::new(nx).range(6..=96));
                    ui.label("ny:");
                    ui.add(egui::DragValue::new(ny).range(6..=96));
                    ui.checkbox(periodic_x, "Periodic X");
                    ui.checkbox(periodic_y, "Periodic Y");
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label("X:");
                    ui.add(egui::DragValue::new(&mut domain_x.0).speed(0.05));
                    ui.label("..");
                    ui.add(egui::DragValue::new(&mut domain_x.1).speed(0.05));
                    ui.add_space(8.0);
                    ui.label("Y/t:");
                    ui.add(egui::DragValue::new(&mut domain_y.0).speed(0.05));
                    ui.label("..");
                    ui.add(egui::DragValue::new(&mut domain_y.1).speed(0.05));
                });
            });
        }
    }
}

fn show_architecture_card(ui: &mut egui::Ui, st: &mut PinoState) {
    viewkit::card(
        ui,
        "2. Operator Architecture & Physics Residual",
        Some("Fourier spectral layers, padding, differentiation method, PDE penalty, and optimizer"),
        |ui| show_architecture_inner(ui, st, false),
    );
}

fn show_architecture_inner(ui: &mut egui::Ui, st: &mut PinoState, lock_pde: bool) {
    let is_2d = st.config.grid.dim() == 2 || (st.source_mode == SourceMode::ModelResults && st.res_grid_2d);
    ui.columns(2, |cols| {
                let c0 = &mut cols[0];
                viewkit::form_row(c0, "Fourier modes X", "Spectral modes kept along axis 0", "", |ui| {
                    numfield::bounded_drag(ui, &mut st.config.modes_x, 1.0, 64.0, |dv| dv.speed(1.0));
                });
                if is_2d {
                    viewkit::form_row(c0, "Fourier modes Y", "Spectral modes kept along axis 1", "", |ui| {
                        numfield::bounded_drag(ui, &mut st.config.modes_y, 1.0, 64.0, |dv| dv.speed(1.0));
                    });
                }
                viewkit::form_row(c0, "Latent width", "Channel width inside Fourier integral layers", "", |ui| {
                    numfield::bounded_drag(ui, &mut st.config.width, 4.0, 128.0, |dv| dv.speed(1.0));
                });
                viewkit::form_row(c0, "Fourier layers", "Number of stacked spectral convolution blocks", "", |ui| {
                    numfield::bounded_drag(ui, &mut st.config.n_layers, 1.0, 8.0, |dv| dv.speed(1.0));
                });
                viewkit::form_row(c0, "Domain padding", "Extra non-periodic boundary padding cells", "", |ui| {
                    numfield::bounded_drag(ui, &mut st.config.pad, 0.0, 32.0, |dv| dv.speed(1.0));
                });
                viewkit::form_row(c0, "Pad mode", "Boundary padding strategy for non-periodic axes", "", |ui| {
                    egui::ComboBox::from_id_salt("pino_pad_mode")
                        .selected_text(match st.config.pad_mode {
                            PadMode::None => "None",
                            PadMode::Zero => "Zero",
                            PadMode::Reflect => "Reflect",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut st.config.pad_mode, PadMode::None, "None");
                            ui.selectable_value(&mut st.config.pad_mode, PadMode::Zero, "Zero");
                            ui.selectable_value(&mut st.config.pad_mode, PadMode::Reflect, "Reflect");
                        });
                });
                viewkit::form_row(c0, "Activation", "Smooth pointwise nonlinearity", "", |ui| {
                    egui::ComboBox::from_id_salt("pino_activation")
                        .selected_text(match st.config.activation {
                            PinoActivation::Gelu => "GELU",
                            PinoActivation::Silu => "SiLU",
                            PinoActivation::Tanh => "Tanh",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut st.config.activation, PinoActivation::Gelu, "GELU");
                            ui.selectable_value(&mut st.config.activation, PinoActivation::Silu, "SiLU");
                            ui.selectable_value(&mut st.config.activation, PinoActivation::Tanh, "Tanh");
                        });
                });

                let c1 = &mut cols[1];
                viewkit::form_row(c1, "Diff. method", "Spatial/temporal differentiation operator for PDE residual", "", |ui| {
                    egui::ComboBox::from_id_salt("pino_diff_method")
                        .selected_text(match st.config.diff_method {
                            DiffMethod::Hybrid => "Hybrid (spectral periodic / FD non-periodic)",
                            DiffMethod::Spectral => "Spectral FFT",
                            DiffMethod::FiniteDiff => "Finite Difference (2nd order)",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut st.config.diff_method, DiffMethod::Hybrid, "Hybrid");
                            ui.selectable_value(&mut st.config.diff_method, DiffMethod::Spectral, "Spectral");
                            ui.selectable_value(&mut st.config.diff_method, DiffMethod::FiniteDiff, "Finite Diff");
                        });
                });
                if lock_pde {
                    viewkit::form_row(c1, "PDE residual", "Derived from the active BC Lab equation", "", |ui| {
                        ui.label(
                            RichText::new(format!("{} (locked to BC Lab)", PdeTag::from_pde(&st.config.pde).label()))
                                .small()
                                .color(theme::ink_muted(ui.visuals().dark_mode)),
                        );
                    });
                } else {
                    let mut tag = PdeTag::from_pde(&st.config.pde);
                    let prev_tag = tag;
                    viewkit::form_row(c1, "PDE residual", "Physics residual penalized during training & TTO", "", |ui| {
                        egui::ComboBox::from_id_salt("pino_pde_kind")
                            .selected_text(tag.label())
                            .show_ui(ui, |ui| {
                                for t in PdeTag::ALL {
                                    ui.selectable_value(&mut tag, t, t.label());
                                }
                            });
                    });
                    if tag != prev_tag {
                        st.config.pde = tag.default_pde();
                        if tag != PdeTag::None && st.config.lambda_pde == 0.0 {
                            st.config.lambda_pde = 0.05;
                        }
                    }
                }
                viewkit::form_row(c1, "PDE weight", "Physics residual loss weight (lambda_pde)", "", |ui| {
                    numfield::bounded_sci(ui, &mut st.config.lambda_pde, 0.0, 1e4, 0.01);
                });
                viewkit::form_row(c1, "Data weight", "Supervised data loss weight (lambda_data)", "", |ui| {
                    numfield::bounded_sci(ui, &mut st.config.lambda_data, 0.0, 1e4, 0.05);
                });
                viewkit::form_row(c1, "AdamW epochs", "First-order training iterations", "", |ui| {
                    numfield::bounded_drag(ui, &mut st.config.epochs, 10.0, 5000.0, |dv| dv.speed(10.0));
                });
                viewkit::form_row(c1, "L-BFGS-B iters", "Second-order quasi-Newton polish iterations", "", |ui| {
                    numfield::bounded_drag(ui, &mut st.config.lbfgs_iters, 0.0, 500.0, |dv| dv.speed(2.0));
                });
                viewkit::form_row(c1, "Learning rate", "Initial AdamW step size", "", |ui| {
                    numfield::bounded_sci(ui, &mut st.config.lr, 1e-5, 0.5, 5e-4);
                });
            });

            // Contextual PDE coefficient controls (hidden when locked inside BC Lab)
            if !lock_pde {
                show_pde_params(ui, &mut st.config.pde);
            }
}

fn show_pde_params(ui: &mut egui::Ui, pde: &mut PinoPde) {
    match pde {
        PinoPde::None => {}
        PinoPde::SteadyHeat1d { diffusivity, source, input_is_diffusivity } => {
            ui.add_space(theme::SP_XS);
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(input_is_diffusivity, "Input channel 0 is k(x)");
                if !*input_is_diffusivity {
                    ui.label("k:");
                    ui.add(egui::DragValue::new(diffusivity).speed(0.05).range(1e-6..=1e6));
                }
                ui.label("Source q:");
                ui.add(egui::DragValue::new(source).speed(0.1));
            });
        }
        PinoPde::TransientHeat1d { alpha, source } => {
            ui.add_space(theme::SP_XS);
            ui.horizontal_wrapped(|ui| {
                ui.label("Diffusivity alpha [m^2/s]:");
                ui.add(egui::DragValue::new(alpha).speed(0.01).range(1e-6..=1e4));
                ui.label("Source:");
                ui.add(egui::DragValue::new(source).speed(0.1));
            });
        }
        PinoPde::Burgers1d { nu } => {
            ui.add_space(theme::SP_XS);
            ui.horizontal_wrapped(|ui| {
                ui.label("Viscosity nu [m^2/s]:");
                ui.add(egui::DragValue::new(nu).speed(0.005).range(1e-5..=10.0));
            });
        }
        PinoPde::Wave1d { c, damping } => {
            ui.add_space(theme::SP_XS);
            ui.horizontal_wrapped(|ui| {
                ui.label("Wave speed c [m/s]:");
                ui.add(egui::DragValue::new(c).speed(0.05).range(1e-4..=1e4));
                ui.label("Damping:");
                ui.add(egui::DragValue::new(damping).speed(0.02).range(0.0..=1e3));
            });
        }
        PinoPde::Darcy2d { forcing } => {
            ui.add_space(theme::SP_XS);
            ui.horizontal_wrapped(|ui| {
                ui.label("Forcing f:");
                ui.add(egui::DragValue::new(forcing).speed(0.1));
            });
        }
        PinoPde::Poisson2d { diffusivity, source } => {
            ui.add_space(theme::SP_XS);
            ui.horizontal_wrapped(|ui| {
                ui.label("Diffusivity k:");
                ui.add(egui::DragValue::new(diffusivity).speed(0.05).range(1e-6..=1e6));
                ui.label("Source q:");
                ui.add(egui::DragValue::new(source).speed(0.1));
            });
        }
        PinoPde::AdvectionDiffusion2d { vx, vy, alpha, reaction, source } => {
            ui.add_space(theme::SP_XS);
            ui.horizontal_wrapped(|ui| {
                ui.label("vx:");
                ui.add(egui::DragValue::new(vx).speed(0.05));
                ui.label("vy:");
                ui.add(egui::DragValue::new(vy).speed(0.05));
                ui.label("alpha:");
                ui.add(egui::DragValue::new(alpha).speed(0.01).range(1e-6..=1e4));
                ui.label("reaction:");
                ui.add(egui::DragValue::new(reaction).speed(0.05));
                ui.label("source:");
                ui.add(egui::DragValue::new(source).speed(0.1));
            });
        }
        PinoPde::NavierStokesVorticity2d { nu, forcing_amp, forcing_k } => {
            ui.add_space(theme::SP_XS);
            ui.horizontal_wrapped(|ui| {
                ui.label("Viscosity nu:");
                ui.add(egui::DragValue::new(nu).speed(0.001).range(1e-5..=10.0));
                ui.label("Forcing amp:");
                ui.add(egui::DragValue::new(forcing_amp).speed(0.1));
                ui.label("Forcing k:");
                ui.add(egui::DragValue::new(forcing_k).range(1..=16));
            });
        }
    }
}

fn show_train_bar(ui: &mut egui::Ui, st: &mut PinoState, project: &Project, results: &[CaseResult]) {
    let dark = ui.visuals().dark_mode;
    let training = st.train_job.is_some();
    let ok_results: Vec<&CaseResult> = results.iter().filter(|r| r.error.is_none()).collect();
    let stride = st.res_every.max(1);
    let eff_snapshots: usize = ok_results
        .iter()
        .map(|r| {
            if st.res_last_only {
                1
            } else {
                let n = match st.res_kind {
                    ResultSourceKind::PdeField => r
                        .pde_fields
                        .iter()
                        .find(|f| st.res_pde_comp.is_empty() || f.comp == st.res_pde_comp)
                        .map(|f| f.frames.len())
                        .unwrap_or(0),
                    ResultSourceKind::Channels => r.sample_count(),
                    _ => r.frames.len(),
                };
                if n == 0 { 0 } else { n.div_ceil(stride) }
            }
        })
        .sum();
    let n_params = project.cases.params.len() + usize::from(st.res_time_as_param);
    let qty_ok = st.res_kind != ResultSourceKind::Channels || st.res_channels.len() >= 2;
    let model_source_ready = !ok_results.is_empty() && qty_ok && eff_snapshots >= 2 && n_params >= 1;
    let can_train = !training
        && match st.source_mode {
            SourceMode::Preset => st.preset.is_some(),
            SourceMode::ModelResults => model_source_ready,
            SourceMode::BcLab => st.bc_playground.is_some(),
        };

    viewkit::card(ui, "3. Train or Load Operator", None, |ui| {
        if st.source_mode == SourceMode::ModelResults && !model_source_ready {
            let check_line = |ui: &mut egui::Ui, ok: bool, txt: &str| {
                let (ico, col) = if ok {
                    (ic::CHECK, theme::success(dark))
                } else {
                    (ic::WARNING, theme::warn(dark))
                };
                ui.horizontal(|ui| {
                    icons::show(ui, ico, 13.0, col);
                    ui.label(RichText::new(txt).small().color(if ok { theme::ink_secondary(dark) } else { col }));
                });
            };
            check_line(
                ui,
                !ok_results.is_empty(),
                "At least one completed simulation case",
            );
            check_line(
                ui,
                qty_ok,
                "A spatial field selected, or at least 2 channels in the channel vector",
            );
            check_line(
                ui,
                eff_snapshots >= 2,
                &format!(
                    "At least 2 effective snapshots (currently {eff_snapshots} — run more cases, or uncheck 'Last frame per case')"
                ),
            );
            check_line(
                ui,
                n_params >= 1,
                "At least 1 parameter (add a case parameter or enable 'Include time t as parameter')",
            );
            ui.add_space(theme::SP_XS);
        }
        ui.horizontal_wrapped(|ui| {
            let bg = theme::solid_accent_bg(dark);
            let ink = theme::on_solid(bg);
            let train_btn = egui::Button::new(theme::semibold("Train PINO").color(ink))
                .fill(bg)
                .corner_radius(theme::r_sm());
            if ui
                .add_enabled(can_train, train_btn)
                .on_disabled_hover_text(if training {
                    "PINO training is running"
                } else if st.source_mode == SourceMode::Preset {
                    "Select a PDE preset first or switch to Model Results"
                } else if ok_results.is_empty() {
                    "Run the active model first to generate simulation snapshots, or select a PDE preset"
                } else if !qty_ok {
                    "Select a spatial field or at least 2 channels in the Part & Quantity selector above"
                } else if eff_snapshots < 2 {
                    "Need at least 2 snapshots: add cases or uncheck 'Last frame per case'"
                } else {
                    "Need at least 1 parameter: add a case parameter or check 'Include time t as parameter'"
                })
                .clicked()
            {
                start_training(st, project, results);
            }

            if training {
                if ui.button("Cancel").clicked()
                    && let Some(job) = &st.train_job
                {
                    job.cancel.store(true, Ordering::Relaxed);
                    st.train_job = None;
                    st.notice = Some("Training cancelled (discarded in-flight worker result).".into());
                }
                if let Some(job) = &st.train_job {
                    ui.spinner();
                    ui.label(
                        RichText::new(format!("Training {} ({:.1} s)…", job.label, job.started.elapsed().as_secs_f32()))
                            .small()
                            .color(theme::ink_secondary(dark)),
                    );
                }
            }

            ui.separator();
            if ui
                .add(icons::button(ic::FOLDER_OPEN, "Load .omprom"))
                .on_hover_text("Load a previously saved PINO operator (.omprom)")
                .clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("PINO / ROM file", &["omprom", "json"])
                    .pick_file()
            {
                match PinoModel::load(&path) {
                    Ok(m) => {
                        st.set_model(m, None);
                        st.error = None;
                        st.notice = Some(format!("Loaded PINO operator from {}", path.display()));
                    }
                    Err(e) => {
                        st.error = Some(format!("Failed to load {}: {e}", path.display()));
                    }
                }
            }
        });
    });
}

fn start_training(st: &mut PinoState, project: &Project, results: &[CaseResult]) {
    st.error = None;
    st.notice = None;
    let slot: TrainSlot = Arc::new(Mutex::new(None));
    let slot_bg = Arc::clone(&slot);
    let cancel = Arc::new(AtomicBool::new(false));
    let cfg = st.config.clone();

    match st.source_mode {
        SourceMode::BcLab => {
            if let Some(pg) = st.bc_playground.clone() {
                let n_samples = st.bc_pino_samples.clamp(4, 64);
                let label = format!("BC family ({}, {} samples)", pg.title, n_samples);
                std::thread::Builder::new()
                    .stack_size(32 << 20)
                    .spawn(move || {
                        let res = train_pino_from_playground(&pg, n_samples, Some(cfg)).map(|m| (m, None));
                        *slot_bg.lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                    })
                    .ok();
                st.train_job = Some(TrainJob { slot, cancel, started: Instant::now(), label });
            } else {
                st.error = Some("Interactive BC playground is not initialized.".into());
            }
        }
        SourceMode::Preset => {
            let Some(preset) = st.preset else {
                st.error = Some("Select a built-in PDE preset before training.".into());
                return;
            };
            let n_samples = st.preset_samples.clamp(2, 64);
            let label = preset.label().to_string();
            std::thread::Builder::new()
                .stack_size(32 << 20)
                .spawn(move || {
                    let res = (|| {
                        let (samples, meta) = build_preset_dataset(preset, &cfg, n_samples);
                        let model = PinoModel::train(&samples, cfg, meta)?;
                        Ok((model, Some(preset)))
                    })();
                    *slot_bg.lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                })
                .ok();
            st.train_job = Some(TrainJob { slot, cancel, started: Instant::now(), label });
        }
        SourceMode::ModelResults => {
            let src = match st.res_kind {
                ResultSourceKind::PdeField => FieldSource::PdeField { comp: st.res_pde_comp.clone() },
                ResultSourceKind::NodeField => FieldSource::NodeField,
                ResultSourceKind::PartTemperature => FieldSource::PartTemperature { part: st.res_part },
                ResultSourceKind::Stress => FieldSource::Stress { part: st.res_part },
                ResultSourceKind::Channels => FieldSource::Channels { names: st.res_channels.clone() },
            };
            let opts = CollectOptions {
                every: st.res_every.max(1),
                last_only: st.res_last_only,
                time_as_param: st.res_time_as_param,
                ..Default::default()
            };
            let set = match collect(project, results, &src, &opts) {
                Ok(s) => s,
                Err(e) => {
                    st.error = Some(format!("Could not collect snapshots: {e}"));
                    return;
                }
            };
            let pde_bounds = if st.res_kind == ResultSourceKind::PdeField {
                results
                    .iter()
                    .filter(|r| r.error.is_none())
                    .find_map(|r| {
                        r.pde_fields
                            .iter()
                            .find(|f| st.res_pde_comp.is_empty() || f.comp == st.res_pde_comp)
                    })
                    .and_then(|f| {
                        if f.nodes.is_empty() {
                            return None;
                        }
                        let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
                        let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
                        for p in &f.nodes {
                            let (x, y) = (p[0] as f64, p[1] as f64);
                            if x.is_finite() {
                                x0 = x0.min(x);
                                x1 = x1.max(x);
                            }
                            if y.is_finite() {
                                y0 = y0.min(y);
                                y1 = y1.max(y);
                            }
                        }
                        let dx = (x0.is_finite() && x1.is_finite() && x1 > x0).then_some((x0, x1));
                        let dy = (y0.is_finite() && y1.is_finite() && y1 > y0).then_some((y0, y1));
                        Some((dx, dy))
                    })
            } else {
                None
            };
            let grid = if st.res_grid_2d {
                let nx = st.res_nx.max(2);
                let ny = st.res_ny.max(2);
                if set.n_dof % (nx * ny) != 0 {
                    st.error = Some(format!(
                        "Snapshot DOF ({}) is not a multiple of 2D grid {} x {} ({}). Adjust nx/ny or disable 2D grid.",
                        set.n_dof,
                        nx,
                        ny,
                        nx * ny
                    ));
                    return;
                }
                let domain_x = pde_bounds.and_then(|b| b.0).unwrap_or((0.0, 1.0));
                let domain_y = pde_bounds.and_then(|b| b.1).unwrap_or((0.0, 1.0));
                PinoGrid::Grid2d {
                    nx,
                    ny,
                    domain_x,
                    domain_y,
                    periodic_x: false,
                    periodic_y: false,
                }
            } else {
                let domain = pde_bounds.and_then(|b| b.0).unwrap_or((0.0, 1.0));
                PinoGrid::Grid1d { n: set.n_dof.max(2), domain, periodic: false }
            };
            let label = format!(
                "{} · {} ({} snapshots)",
                if st.res_selected_part.is_empty() { st.res_kind.label() } else { st.res_selected_part.as_str() },
                st.res_kind.label(),
                set.len()
            );
            std::thread::Builder::new()
                .stack_size(32 << 20)
                .spawn(move || {
                    let res = PinoModel::from_snapshots(&set, grid, cfg).map(|m| (m, None));
                    *slot_bg.lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                })
                .ok();
            st.train_job = Some(TrainJob { slot, cancel, started: Instant::now(), label });
        }
    }
}

fn show_post_training_section(ui: &mut egui::Ui, st: &mut PinoState) -> PinoUiAction {
    let dark = ui.visuals().dark_mode;
    let mut action = PinoUiAction::None;

    let (rel_l2, pde_rmse, n_params, grid_desc, pde_label, has_explorer_mesh, has_explorer_params, loss_hist, can_tto) = {
        let m = st.model.as_ref().expect("checked");
        let gd = match *m.grid() {
            PinoGrid::Grid1d { n, .. } => format!("1D ({n})"),
            PinoGrid::Grid2d { nx, ny, .. } => format!("2D ({nx}x{ny})"),
        };
        let pl = PdeTag::from_pde(&m.config().pde).label();
        let has_mesh = m.meta().mesh.is_some()
            || matches!(m.grid(), PinoGrid::Grid2d { .. } | PinoGrid::Grid1d { .. });
        let has_params = !m.param_names().is_empty();
        let can_tto = !matches!(m.config().pde, PinoPde::None);
        (
            m.train_rel_l2(),
            m.train_pde_rmse(),
            m.n_params(),
            gd,
            pl,
            has_mesh,
            has_params,
            m.loss_history().to_vec(),
            can_tto,
        )
    };

    // Summary KPI strip
    viewkit::kpi_strip(
        ui,
        &[
            KpiItem::new("Train Rel. L2", format!("{rel_l2:.3e}"), ""),
            KpiItem::new("Train PDE RMSE", format!("{pde_rmse:.3e}"), ""),
            KpiItem::new("Parameters", format!("{n_params}"), ""),
            KpiItem::new("Grid", grid_desc.as_str(), "").with_note(pde_label, None),
        ],
    );
    ui.add_space(theme::SP_SM);

    // Export & Explorer action bar
    viewkit::card(ui, "Operator Actions & Export", None, |ui| {
        ui.horizontal_wrapped(|ui| {
            if ui
                .add(icons::button(ic::SAVE, "Save .omprom"))
                .on_hover_text("Save trained PINO operator as gzip-compressed .omprom")
                .clicked()
                && let Some(m) = &st.model
            {
                let stem = if m.meta().name.is_empty() {
                    "pino_operator".to_string()
                } else {
                    m.meta().name.replace(['/', '\\', ' '], "_")
                };
                if let Some(path) = viewkit::save_dialog("PINO Reduced-Order Model", &["omprom"], format!("{stem}.omprom"))
                {
                    let path = if path.extension().is_none() { path.with_extension("omprom") } else { path };
                    match m.save(&path) {
                        Ok(()) => {
                            st.error = None;
                            st.notice = Some(format!("Saved PINO operator to {}", path.display()));
                        }
                        Err(e) => st.error = Some(format!("Save failed: {e}")),
                    }
                }
            }

            if ui
                .add(icons::button(ic::EXPORT, "Export C99 .h"))
                .on_hover_text("Export standalone zero-dependency C99 inference header")
                .clicked()
                && let Some(m) = &st.model
            {
                let prefix = if m.meta().name.is_empty() {
                    "pino_op".to_string()
                } else {
                    m.meta().name.replace(['/', '\\', ' ', '-'], "_")
                };
                if let Some(path) = viewkit::save_dialog("C99 Header", &["h"], format!("{prefix}.h")) {
                    let code = m.export_c99(&prefix);
                    match std::fs::write(&path, code) {
                        Ok(()) => {
                            st.error = None;
                            st.notice = Some(format!("Exported C99 PINO header to {}", path.display()));
                        }
                        Err(e) => st.error = Some(format!("C99 export failed: {e}")),
                    }
                }
            }

            if ui
                .add(icons::button(ic::FOLDER_OPEN, "Load .omprom"))
                .on_hover_text("Load a PINO operator file (.omprom)")
                .clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("PINO / ROM file", &["omprom", "json"])
                    .pick_file()
            {
                match PinoModel::load(&path) {
                    Ok(m) => {
                        st.set_model(m, None);
                        st.error = None;
                        st.notice = Some(format!("Loaded PINO operator from {}", path.display()));
                    }
                    Err(e) => st.error = Some(format!("Load failed: {e}")),
                }
            }

            let explorer_btn = icons::button(vi::SURFACE, "Open in ROM Explorer");
            let can_open_explorer = has_explorer_mesh && has_explorer_params;
            let disabled_tip = if !has_explorer_params {
                "Only parametric snapshot-trained PINO models (with design parameters) can be explored with parameter sliders; inspect non-parametric PDE operators using the 1x/2x/4x preview above."
            } else {
                "Requires a 2D grid or 3D surface mesh on the trained PINO model"
            };
            if ui
                .add_enabled(can_open_explorer, explorer_btn)
                .on_disabled_hover_text(disabled_tip)
                .on_hover_text("Send this PINO operator to the interactive 3D ROM Explorer")
                .clicked()
                && let Some(m) = &st.model
            {
                rom_explorer::submit(Box::new(m.clone()));
                action = PinoUiAction::OpenInExplorer;
            }
        });
    });
    ui.add_space(theme::SP_SM);

    // Training loss curve card
    viewkit::card(
        ui,
        "Training Loss History",
        Some("Log-scale composite loss across AdamW epochs and L-BFGS-B polish"),
        |ui| {
            paint_loss_curve(ui, &loss_hist, dark);
        },
    );
    ui.add_space(theme::SP_SM);

    // Zero-shot super-resolution + Test-Time Optimization card
    viewkit::card(
        ui,
        "Zero-Shot Super-Resolution & Test-Time Optimization (TTO)",
        Some("Evaluate the Fourier operator at 1x / 2x / 4x resolution and optionally refine physics residuals"),
        |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("Resolution:");
                let sr_changed = viewkit::segmented(
                    ui,
                    &mut st.sr_factor,
                    &[(SrFactor::X1, "1x"), (SrFactor::X2, "2x"), (SrFactor::X4, "4x")],
                );
                if sr_changed {
                    st.tto_res = None;
                    st.preview_layer = FieldPreviewLayer::Predicted;
                }

                ui.add_space(12.0);
                let has_params = st.model.as_ref().is_some_and(|m| !m.param_names().is_empty());
                if !has_params {
                    ui.label("Test input instance:");
                    if ui.add(egui::Slider::new(&mut st.test_slider, 0.0..=1.0).max_decimals(2)).changed() {
                        st.tto_res = None;
                        st.preview_layer = FieldPreviewLayer::Predicted;
                    }
                }
            });

            // Parametric sliders for snapshot-trained PINO models
            if let Some(m) = st.model.as_ref()
                && !m.param_names().is_empty()
            {
                let pnames = m.param_names().to_vec();
                let pbounds = m.bounds().to_vec();
                if st.param_vals.len() != pnames.len() {
                    st.param_vals = pbounds.iter().map(|&(a, b)| 0.5 * (a + b)).collect();
                }
                ui.add_space(theme::SP_XS);
                for (j, name) in pnames.iter().enumerate() {
                    let (lo, hi) = pbounds.get(j).copied().unwrap_or((0.0, 1.0));
                    let (lo, hi) = if (hi - lo).abs() > 1e-12 { (lo, hi) } else { (lo - 0.5, lo + 0.5) };
                    ui.horizontal(|ui| {
                        ui.label(format!("{name}:"));
                        if ui.add(egui::Slider::new(&mut st.param_vals[j], lo..=hi)).changed() {
                            st.tto_res = None;
                            st.preview_layer = FieldPreviewLayer::Predicted;
                        }
                    });
                }
            }

            // Ensure cached zero-shot evaluation is up to date
            ensure_eval_cache(st);

            // TTO controls row
            ui.add_space(theme::SP_XS);
            ui.horizontal_wrapped(|ui| {
                let tto_running = st.tto_job.is_some();
                let tto_btn = icons::button(vi::OPTIMIZE, "Test-Time Optimize (TTO)");
                if ui
                    .add_enabled(can_tto && !tto_running && st.eval_cache.is_some(), tto_btn)
                    .on_disabled_hover_text(if !can_tto {
                        "Select a non-None PDE residual to enable Test-Time Optimization"
                    } else {
                        "TTO is running"
                    })
                    .on_hover_text("Fine-tune operator weights on this instance to reduce PDE + BC residual")
                    .clicked()
                {
                    start_tto(st);
                }
                if tto_running {
                    ui.spinner();
                    ui.label(RichText::new("Running TTO…").small().color(theme::ink_secondary(dark)));
                }
                ui.label("Steps:");
                ui.add(egui::DragValue::new(&mut st.tto_cfg.steps).range(10..=500));
                ui.label("L-BFGS:");
                ui.add(egui::DragValue::new(&mut st.tto_cfg.lbfgs_iters).range(0..=150));

                if let Some(tto) = &st.tto_res {
                    ui.separator();
                    let ratio = if tto.pde_rmse_before > 1e-15 {
                        (1.0 - tto.pde_rmse_after / tto.pde_rmse_before) * 100.0
                    } else {
                        0.0
                    };
                    let col = if tto.pde_rmse_after <= tto.pde_rmse_before {
                        theme::success(dark)
                    } else {
                        theme::warn(dark)
                    };
                    ui.label(
                        theme::semibold(format!(
                            "PDE RMSE: {:.3e} -> {:.3e} ({:+.1}%)",
                            tto.pde_rmse_before, tto.pde_rmse_after, -ratio
                        ))
                        .size(12.0)
                        .color(col),
                    );
                } else if let Some(cache) = &st.eval_cache
                    && can_tto
                {
                    ui.separator();
                    ui.label(
                        RichText::new(format!("Current PDE RMSE: {:.3e}", cache.pde_rmse))
                            .monospace()
                            .small()
                            .color(theme::ink_secondary(dark)),
                    );
                }
            });

            ui.add_space(theme::SP_SM);

            // Live 1D line plot or 2D heatmap preview
            let is_1d = st.eval_cache.as_ref().is_some_and(|c| c.grid.dim() == 1);
            if is_1d {
                ui.horizontal(|ui| {
                    ui.checkbox(&mut st.show_input_1d, "Overlay input function");
                });
                if let Some(cache) = &st.eval_cache {
                    let tto_field = st.tto_res.as_ref().map(|r| r.field.as_slice());
                    paint_1d_preview(ui, cache, tto_field, st.show_input_1d, dark);
                }
            } else {
                ui.horizontal_wrapped(|ui| {
                    let has_tto = st.tto_res.is_some();
                    if has_tto {
                        viewkit::segmented(
                            ui,
                            &mut st.preview_layer,
                            &[
                                (FieldPreviewLayer::Predicted, "Predicted"),
                                (FieldPreviewLayer::TtoRefined, "TTO refined"),
                                (FieldPreviewLayer::Input, "Input"),
                            ],
                        );
                    } else {
                        viewkit::segmented(
                            ui,
                            &mut st.preview_layer,
                            &[(FieldPreviewLayer::Predicted, "Predicted"), (FieldPreviewLayer::Input, "Input")],
                        );
                    }
                    ui.add_space(8.0);
                    ui.label("Colormap:");
                    egui::ComboBox::from_id_salt("pino_cmap_combo")
                        .selected_text(st.cmap.label())
                        .show_ui(ui, |ui| {
                            for cm in Colormap::ALL {
                                ui.selectable_value(&mut st.cmap, cm, cm.label());
                            }
                        });
                });
                ui.add_space(theme::SP_XS);
                paint_2d_preview(ui, st, dark);
            }
        },
    );

    action
}

fn start_tto(st: &mut PinoState) {
    let Some(model) = st.model.clone() else { return };
    let Some(cache) = &st.eval_cache else { return };
    let sample = cache.sample_for_tto.clone();
    let tto_cfg = st.tto_cfg.clone();
    let slot: TtoSlot = Arc::new(Mutex::new(None));
    let slot_bg = Arc::clone(&slot);
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(move || {
            let res = model.test_time_optimize(&sample, &tto_cfg);
            *slot_bg.lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
        })
        .ok();
    st.tto_job = Some(TtoJob { slot, started: Instant::now() });
}

fn scaled_grid(base: &PinoGrid, factor: usize) -> PinoGrid {
    let f = factor.max(1);
    match *base {
        PinoGrid::Grid1d { n, domain, periodic } => PinoGrid::Grid1d { n: (n * f).min(512), domain, periodic },
        PinoGrid::Grid2d { nx, ny, domain_x, domain_y, periodic_x, periodic_y } => PinoGrid::Grid2d {
            nx: (nx * f).min(160),
            ny: (ny * f).min(160),
            domain_x,
            domain_y,
            periodic_x,
            periodic_y,
        },
    }
}

fn ensure_eval_cache(st: &mut PinoState) {
    let Some(model) = &st.model else { return };
    let key = viewkit::hash_with(|h| {
        use std::hash::Hash;
        st.model_rev.hash(h);
        st.sr_factor.mul().hash(h);
        st.test_slider.to_bits().hash(h);
        for v in &st.param_vals {
            v.to_bits().hash(h);
        }
    });
    if st.eval_cache.as_ref().is_some_and(|c| c.key == key) {
        return;
    }

    let sr_grid = scaled_grid(model.grid(), st.sr_factor.mul());
    let (sample, exact) = if let Some(preset) = st.trained_preset {
        let s = build_preset_sample(preset, &sr_grid, &model.config().pde, st.test_slider);
        let ex = s.target.clone();
        (
            PinoSample {
                input: s.input,
                target: None,
                target_grid: Some(sr_grid.clone()),
                ic_values: s.ic_values,
                bc_constraints: s.bc_constraints,
            },
            ex,
        )
    } else if !model.param_names().is_empty() {
        let n_pts = sr_grid.len();
        let ic = model.config().in_channels.max(1);
        let mut input = vec![0.0; n_pts * ic];
        for c in 0..ic {
            let val = st.param_vals.get(c).copied().unwrap_or(0.0);
            for p in 0..n_pts {
                input[p * ic + c] = val;
            }
        }
        (
            PinoSample {
                input,
                target: None,
                target_grid: Some(sr_grid.clone()),
                ic_values: None,
                bc_constraints: Vec::new(),
            },
            None,
        )
    } else {
        let n_pts = sr_grid.len();
        let ic = model.config().in_channels.max(1);
        let xs = sr_grid.coords_x();
        let ys = sr_grid.coords_y();
        let (nx, ny) = sr_grid.shape();
        let mut input = vec![0.0; n_pts * ic];
        let amp = 0.5 + 1.0 * st.test_slider;
        let phase = st.test_slider * PI;
        for ix in 0..nx {
            let x = xs.get(ix).copied().unwrap_or(0.0);
            for iy in 0..ny {
                let y = ys.get(iy).copied().unwrap_or(0.0);
                let p = ix * ny + iy;
                let v = 1.0 + 0.4 * amp * (2.0 * PI * x + phase).sin() * (PI * y).cos();
                for c in 0..ic {
                    input[p * ic + c] = v;
                }
            }
        }
        (
            PinoSample {
                input,
                target: None,
                target_grid: Some(sr_grid.clone()),
                ic_values: None,
                bc_constraints: Vec::new(),
            },
            None,
        )
    };

    match model.predict_at_resolution(&sample.input, &sr_grid) {
        Ok(pred) => {
            let pde_rmse = model.eval_pde_rmse_at(&sr_grid, &sample.input, &pred);
            st.eval_cache = Some(EvalCache {
                key,
                grid: sr_grid,
                input: sample.input.clone(),
                pred,
                exact,
                sample_for_tto: sample,
                pde_rmse,
                tex_key: 0,
                tex: None,
            });
        }
        Err(e) => {
            st.error = Some(format!("Super-resolution evaluation failed: {e}"));
        }
    }
}

// =================================================================================================
// Interactive Preset Dataset Generators
// =================================================================================================

fn build_preset_dataset(preset: PinoPreset, cfg: &PinoConfig, n_samples: usize) -> (Vec<PinoSample>, FieldMeta) {
    let n = n_samples.max(2);
    let samples: Vec<PinoSample> = (0..n)
        .map(|i| {
            let t = if n > 1 { i as f64 / (n - 1) as f64 } else { 0.5 };
            build_preset_sample(preset, &cfg.grid, &cfg.pde, t)
        })
        .collect();
    let meta = match preset {
        PinoPreset::SteadyHeat1dVarK => FieldMeta {
            name: "1D Steady Temperature".into(),
            unit: "K".into(),
            location: FieldLocation::Nodes,
            mesh: None,
            labels: Vec::new(),
        },
        PinoPreset::TransientHeat1d => FieldMeta {
            name: "1D Transient Temperature".into(),
            unit: "K".into(),
            location: FieldLocation::Nodes,
            mesh: None,
            labels: Vec::new(),
        },
        PinoPreset::Burgers1d => FieldMeta {
            name: "1D Burgers Velocity".into(),
            unit: "m/s".into(),
            location: FieldLocation::Nodes,
            mesh: None,
            labels: Vec::new(),
        },
        PinoPreset::Poisson2d => FieldMeta {
            name: "2D Poisson Field".into(),
            unit: "".into(),
            location: FieldLocation::Nodes,
            mesh: None,
            labels: Vec::new(),
        },
        PinoPreset::Darcy2d => FieldMeta {
            name: "2D Darcy Pressure".into(),
            unit: "Pa".into(),
            location: FieldLocation::Nodes,
            mesh: None,
            labels: Vec::new(),
        },
    };
    (samples, meta)
}

fn build_preset_sample(preset: PinoPreset, grid: &PinoGrid, pde: &PinoPde, t_param: f64) -> PinoSample {
    let t = t_param.clamp(0.0, 1.0);
    match preset {
        PinoPreset::SteadyHeat1dVarK => {
            let xs = grid.coords_x();
            let n = xs.len().max(2);
            let q = match *pde {
                PinoPde::SteadyHeat1d { source, .. } => source,
                _ => 2.0,
            };
            let a1 = 0.65 * (2.0 * t - 1.0);
            let a2 = 0.25 * (PI * t).cos();
            let k: Vec<f64> = xs
                .iter()
                .map(|&x| (1.2 + a1 * (PI * x).sin() + a2 * (2.0 * PI * x).cos()).max(0.35))
                .collect();
            let u = solve_steady_heat_1d_vark(&xs, &k, q);
            let bcs = vec![
                PinoBcPoint { idx: 0, channel: 0, value: 0.0, is_neumann: false, axis: 0, sign: -1.0 },
                PinoBcPoint { idx: n - 1, channel: 0, value: 0.0, is_neumann: false, axis: 0, sign: 1.0 },
            ];
            PinoSample { input: k, target: Some(u), target_grid: None, ic_values: None, bc_constraints: bcs }
        }
        PinoPreset::TransientHeat1d => {
            let xs = grid.coords_x();
            let ts = grid.coords_y();
            let (nx, ny) = grid.shape();
            let alpha = match *pde {
                PinoPde::TransientHeat1d { alpha, .. } => alpha.max(1e-5),
                _ => 0.15,
            };
            let c1 = 0.6 + 0.8 * t;
            let c2 = 0.45 * (2.0 * PI * t).sin();
            let mut input = vec![0.0; nx * ny];
            let mut target = vec![0.0; nx * ny];
            let mut ic = vec![0.0; nx];
            let mut bcs = Vec::with_capacity(2 * ny);
            for ix in 0..nx {
                let x = xs[ix];
                let s1 = (PI * x).sin();
                let s2 = (2.0 * PI * x).sin();
                let u0 = c1 * s1 + c2 * s2;
                ic[ix] = u0;
                for iy in 0..ny {
                    let ti = ts[iy];
                    let idx = ix * ny + iy;
                    input[idx] = u0;
                    target[idx] = c1 * (-alpha * PI * PI * ti).exp() * s1
                        + c2 * (-alpha * 4.0 * PI * PI * ti).exp() * s2;
                }
            }
            for iy in 0..ny {
                bcs.push(PinoBcPoint { idx: iy, channel: 0, value: 0.0, is_neumann: false, axis: 0, sign: -1.0 });
                bcs.push(PinoBcPoint {
                    idx: (nx - 1) * ny + iy,
                    channel: 0,
                    value: 0.0,
                    is_neumann: false,
                    axis: 0,
                    sign: 1.0,
                });
            }
            PinoSample { input, target: Some(target), target_grid: None, ic_values: Some(ic), bc_constraints: bcs }
        }
        PinoPreset::Burgers1d => {
            // Exact periodic Cole-Hopf solution of u_t + u u_x = nu u_xx on x in [0, 1].
            let xs = grid.coords_x();
            let ts = grid.coords_y();
            let (nx, ny) = grid.shape();
            let nu = match *pde {
                PinoPde::Burgers1d { nu } => nu.max(1e-4),
                _ => 0.05,
            };
            let a1 = 0.25 + 0.25 * t;
            let a2 = 0.15 * (2.0 * PI * t).cos();
            let ph1 = 2.0 * PI * t;
            let ph2 = 0.5 * PI * (1.0 - t);
            let k1 = 2.0 * PI;
            let k2 = 4.0 * PI;
            let mut input = vec![0.0; nx * ny];
            let mut target = vec![0.0; nx * ny];
            let mut ic = vec![0.0; nx];
            for ix in 0..nx {
                let x = xs[ix];
                let eval_u = |ti: f64| -> f64 {
                    let e1 = (-nu * k1 * k1 * ti).exp();
                    let e2 = (-nu * k2 * k2 * ti).exp();
                    let phi = 1.0 + a1 * e1 * (k1 * x + ph1).cos() + a2 * e2 * (k2 * x + ph2).cos();
                    let phi_x = -a1 * e1 * k1 * (k1 * x + ph1).sin() - a2 * e2 * k2 * (k2 * x + ph2).sin();
                    -2.0 * nu * phi_x / phi.max(1e-4)
                };
                let u0 = eval_u(0.0);
                ic[ix] = u0;
                for iy in 0..ny {
                    let idx = ix * ny + iy;
                    input[idx] = u0;
                    target[idx] = eval_u(ts[iy]);
                }
            }
            PinoSample {
                input,
                target: Some(target),
                target_grid: None,
                ic_values: Some(ic),
                bc_constraints: Vec::new(),
            }
        }
        PinoPreset::Poisson2d => {
            let xs = grid.coords_x();
            let ys = grid.coords_y();
            let (nx, ny) = grid.shape();
            let (k_diff, q) = match *pde {
                PinoPde::Poisson2d { diffusivity, source } => (diffusivity.max(1e-6), source),
                _ => (1.0, 1.0),
            };
            let b0 = 0.2 + 0.5 * t;
            let bx = 0.4 * (2.0 * t - 1.0);
            let by = 0.35 * (PI * t).sin();
            let bxy = 0.25 * (2.0 * PI * t).cos();
            let mut input = vec![0.0; nx * ny];
            let mut target = vec![0.0; nx * ny];
            let mut bcs = Vec::new();
            for ix in 0..nx {
                let x = xs[ix];
                for iy in 0..ny {
                    let y = ys[iy];
                    let idx = ix * ny + iy;
                    let harm = b0 + bx * x + by * y + bxy * (x * x - y * y);
                    // Navier double-sine particular solution for -k Laplacian u_p = q, u_p|dOmega = 0.
                    let mut u_p = 0.0;
                    for &m in &[1usize, 3, 5, 7] {
                        let sm = (m as f64 * PI * x).sin();
                        for &n_mode in &[1usize, 3, 5, 7] {
                            let sn = (n_mode as f64 * PI * y).sin();
                            let denom = (m * n_mode * (m * m + n_mode * n_mode)) as f64;
                            u_p += sm * sn / denom;
                        }
                    }
                    u_p *= 16.0 * q / (PI.powi(4) * k_diff);
                    input[idx] = harm;
                    target[idx] = harm + u_p;
                    if ix == 0 || ix + 1 == nx || iy == 0 || iy + 1 == ny {
                        bcs.push(PinoBcPoint {
                            idx,
                            channel: 0,
                            value: harm,
                            is_neumann: false,
                            axis: 0,
                            sign: 1.0,
                        });
                    }
                }
            }
            PinoSample { input, target: Some(target), target_grid: None, ic_values: None, bc_constraints: bcs }
        }
        PinoPreset::Darcy2d => {
            let xs = grid.coords_x();
            let ys = grid.coords_y();
            let (nx, ny) = grid.shape();
            let forcing = match *pde {
                PinoPde::Darcy2d { forcing } => forcing,
                _ => 1.0,
            };
            let c1 = 0.65 * (2.0 * t - 1.0);
            let c2 = 0.35 * (2.0 * PI * t).cos();
            let mut a = vec![0.0; nx * ny];
            let mut bcs = Vec::new();
            for ix in 0..nx {
                let x = xs[ix];
                for iy in 0..ny {
                    let y = ys[iy];
                    let idx = ix * ny + iy;
                    a[idx] = (1.25 + c1 * (PI * x).sin() * (PI * y).sin() + c2 * (PI * x).cos() * (PI * y).cos())
                        .max(0.35);
                    if ix == 0 || ix + 1 == nx || iy == 0 || iy + 1 == ny {
                        bcs.push(PinoBcPoint {
                            idx,
                            channel: 0,
                            value: 0.0,
                            is_neumann: false,
                            axis: 0,
                            sign: 1.0,
                        });
                    }
                }
            }
            let u = solve_darcy_2d(&xs, &ys, &a, forcing);
            PinoSample { input: a, target: Some(u), target_grid: None, ic_values: None, bc_constraints: bcs }
        }
    }
}

/// Conservative 1D tridiagonal solver for `-d/dx(k(x) du/dx) = q` with `u(0) = u(L) = 0`.
fn solve_steady_heat_1d_vark(xs: &[f64], k: &[f64], q: f64) -> Vec<f64> {
    let n = xs.len();
    if n < 3 {
        return vec![0.0; n];
    }
    let h = (xs[n - 1] - xs[0]) / (n - 1) as f64;
    let m = n - 2;
    let mut a = vec![0.0; m];
    let mut b = vec![0.0; m];
    let mut c = vec![0.0; m];
    let mut d = vec![q * h * h; m];
    for j in 0..m {
        let i = j + 1;
        let km = 0.5 * (k[i - 1] + k[i]);
        let kp = 0.5 * (k[i] + k[i + 1]);
        a[j] = -km;
        b[j] = km + kp;
        c[j] = -kp;
    }
    // Thomas forward sweep
    for j in 1..m {
        let w = a[j] / b[j - 1];
        b[j] -= w * c[j - 1];
        d[j] -= w * d[j - 1];
    }
    let mut u = vec![0.0; n];
    u[n - 2] = d[m - 1] / b[m - 1];
    for j in (0..(m - 1)).rev() {
        u[j + 1] = (d[j] - c[j] * u[j + 2]) / b[j];
    }
    u
}

/// Conservative 2D SOR solver for `-div(a(x,y) grad u) = f` with `u = 0` on the boundary.
fn solve_darcy_2d(xs: &[f64], ys: &[f64], a: &[f64], forcing: f64) -> Vec<f64> {
    let nx = xs.len();
    let ny = ys.len();
    let mut u = vec![0.0; nx * ny];
    if nx < 3 || ny < 3 {
        return u;
    }
    let hx = (xs[nx - 1] - xs[0]) / (nx - 1) as f64;
    let hy = (ys[ny - 1] - ys[0]) / (ny - 1) as f64;
    let inv_hx2 = 1.0 / (hx * hx);
    let inv_hy2 = 1.0 / (hy * hy);
    let omega = 1.65;
    for _ in 0..220 {
        let mut max_diff = 0.0f64;
        for ix in 1..(nx - 1) {
            for iy in 1..(ny - 1) {
                let c = ix * ny + iy;
                let xp = (ix + 1) * ny + iy;
                let xm = (ix - 1) * ny + iy;
                let yp = ix * ny + (iy + 1);
                let ym = ix * ny + (iy - 1);
                let axp = 0.5 * (a[c] + a[xp]) * inv_hx2;
                let axm = 0.5 * (a[xm] + a[c]) * inv_hx2;
                let ayp = 0.5 * (a[c] + a[yp]) * inv_hy2;
                let aym = 0.5 * (a[ym] + a[c]) * inv_hy2;
                let diag = axp + axm + ayp + aym;
                if diag > 1e-18 {
                    let gs = (forcing + axp * u[xp] + axm * u[xm] + ayp * u[yp] + aym * u[ym]) / diag;
                    let next = u[c] + omega * (gs - u[c]);
                    max_diff = max_diff.max((next - u[c]).abs());
                    u[c] = next;
                }
            }
        }
        if max_diff < 1e-9 {
            break;
        }
    }
    u
}

// =================================================================================================
// Custom egui Painter Charts (Loss Curve, 1D Preview, 2D Heatmap)
// =================================================================================================

fn paint_loss_curve(ui: &mut egui::Ui, history: &[f64], dark: bool) {
    let valid: Vec<(usize, f64)> = history
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v.is_finite() && v > 0.0).then_some((i, v)))
        .collect();
    if valid.len() < 2 {
        ui.label(RichText::new("No loss history recorded.").small().color(theme::ink_muted(dark)));
        return;
    }

    let h = 160.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width().max(200.0), h), Sense::hover());
    let p = ui.painter();
    p.rect(rect, theme::r_sm() as f32, theme::well_fill(dark), Stroke::new(1.0, theme::border_subtle(dark)), StrokeKind::Inside);

    let pad = Margin { left: 54, right: 14, top: 12, bottom: 24 };
    let plot = Rect::from_min_max(
        pos2(rect.left() + pad.left as f32, rect.top() + pad.top as f32),
        pos2(rect.right() - pad.right as f32, rect.bottom() - pad.bottom as f32),
    );
    if plot.width() < 20.0 || plot.height() < 20.0 {
        return;
    }

    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for &(_, v) in &valid {
        let lv = v.log10();
        y_min = y_min.min(lv);
        y_max = y_max.max(lv);
    }
    if (y_max - y_min).abs() < 0.25 {
        y_min -= 0.5;
        y_max += 0.5;
    } else {
        let m = 0.08 * (y_max - y_min);
        y_min -= m;
        y_max += m;
    }
    let x_max = (history.len() - 1).max(1) as f64;

    let to_pos = |idx: usize, val: f64| -> Pos2 {
        let tx = (idx as f64 / x_max) as f32;
        let ty = ((val.log10() - y_min) / (y_max - y_min)) as f32;
        pos2(plot.left() + tx * plot.width(), plot.bottom() - ty * plot.height())
    };

    // Gridlines
    let grid_col = theme::border_subtle(dark);
    let ink_m = theme::ink_muted(dark);
    for k in 0..=3 {
        let frac = k as f32 / 3.0;
        let y = plot.bottom() - frac * plot.height();
        p.hline(plot.x_range(), y, Stroke::new(1.0, grid_col));
        let lv = y_min + frac as f64 * (y_max - y_min);
        p.text(
            pos2(plot.left() - 6.0, y),
            Align2::RIGHT_CENTER,
            format!("{:.1e}", 10.0f64.powf(lv)),
            FontId::monospace(10.0),
            ink_m,
        );
    }
    p.text(pos2(plot.left(), plot.bottom() + 6.0), Align2::LEFT_TOP, "0", FontId::monospace(10.0), ink_m);
    p.text(
        pos2(plot.right(), plot.bottom() + 6.0),
        Align2::RIGHT_TOP,
        format!("iter {}", history.len()),
        FontId::monospace(10.0),
        ink_m,
    );

    // Line segments (decimate if very long)
    let stride = (valid.len() / 400).max(1);
    let pts: Vec<Pos2> = valid.iter().step_by(stride).map(|&(i, v)| to_pos(i, v)).collect();
    if pts.len() >= 2 {
        p.add(egui::Shape::line(pts, Stroke::new(1.8, theme::accent(dark))));
    }

    if let Some(hover) = resp.hover_pos()
        && plot.contains(hover)
    {
        let fx = ((hover.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
        let idx = (fx as f64 * x_max).round() as usize;
        if let Some(&(_, v)) = valid.iter().min_by_key(|&&(i, _)| i.abs_diff(idx)) {
            let pt = to_pos(idx.min(history.len() - 1), v);
            p.vline(pt.x, plot.y_range(), Stroke::new(1.0, ink_m));
            p.circle_filled(pt, 3.5, theme::accent(dark));
            viewkit::tip(p, rect, hover, &format!("step {idx}: loss = {v:.4e}"), dark);
        }
    }
}

fn paint_1d_preview(
    ui: &mut egui::Ui,
    cache: &EvalCache,
    tto_field: Option<&[f64]>,
    show_input: bool,
    dark: bool,
) {
    let xs = cache.grid.coords_x();
    let n = xs.len();
    if n < 2 || cache.pred.len() < n {
        return;
    }
    let pred_ch0: Vec<f64> = {
        let stride = (cache.pred.len() / n).max(1);
        (0..n).map(|i| cache.pred[i * stride]).collect()
    };
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for &v in &pred_ch0 {
        if v.is_finite() {
            y_min = y_min.min(v);
            y_max = y_max.max(v);
        }
    }
    if let Some(ex) = &cache.exact {
        for &v in ex.iter().take(n) {
            if v.is_finite() {
                y_min = y_min.min(v);
                y_max = y_max.max(v);
            }
        }
    }
    if let Some(tf) = tto_field {
        for &v in tf.iter().take(n) {
            if v.is_finite() {
                y_min = y_min.min(v);
                y_max = y_max.max(v);
            }
        }
    }
    if show_input {
        for &v in cache.input.iter().take(n) {
            if v.is_finite() {
                y_min = y_min.min(v);
                y_max = y_max.max(v);
            }
        }
    }
    if !y_min.is_finite() || (y_max - y_min).abs() < 1e-12 {
        y_min = -1.0;
        y_max = 1.0;
    } else {
        let pad = 0.08 * (y_max - y_min);
        y_min -= pad;
        y_max += pad;
    }

    let x0 = xs[0];
    let x1 = xs[n - 1];
    let dx = (x1 - x0).max(1e-12);

    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width().max(220.0), 220.0), Sense::hover());
    let p = ui.painter();
    p.rect(rect, theme::r_sm() as f32, theme::well_fill(dark), Stroke::new(1.0, theme::border_subtle(dark)), StrokeKind::Inside);

    let plot = Rect::from_min_max(pos2(rect.left() + 56.0, rect.top() + 24.0), pos2(rect.right() - 16.0, rect.bottom() - 26.0));
    if plot.width() < 20.0 || plot.height() < 20.0 {
        return;
    }

    let to_pos = |x: f64, y: f64| -> Pos2 {
        let tx = ((x - x0) / dx) as f32;
        let ty = ((y - y_min) / (y_max - y_min)) as f32;
        pos2(plot.left() + tx * plot.width(), plot.bottom() - ty * plot.height())
    };

    let grid_col = theme::border_subtle(dark);
    let ink_m = theme::ink_muted(dark);
    for k in 0..=4 {
        let f = k as f32 / 4.0;
        let y = plot.bottom() - f * plot.height();
        p.hline(plot.x_range(), y, Stroke::new(1.0, grid_col));
        let val = y_min + f as f64 * (y_max - y_min);
        p.text(pos2(plot.left() - 6.0, y), Align2::RIGHT_CENTER, viewkit::fmt2(val), FontId::monospace(10.0), ink_m);
    }
    p.text(pos2(plot.left(), plot.bottom() + 6.0), Align2::LEFT_TOP, viewkit::fmt2(x0), FontId::monospace(10.0), ink_m);
    p.text(pos2(plot.right(), plot.bottom() + 6.0), Align2::RIGHT_TOP, format!("x = {} (n={n})", viewkit::fmt2(x1)), FontId::monospace(10.0), ink_m);

    let col_pred = theme::accent(dark);
    let col_exact = theme::success(dark);
    let col_tto = theme::warn(dark);
    let col_in = theme::ink_muted(dark);

    if show_input && cache.input.len() >= n {
        let pts: Vec<Pos2> = (0..n).map(|i| to_pos(xs[i], cache.input[i])).collect();
        p.add(egui::Shape::line(pts, Stroke::new(1.2, col_in)));
    }
    if let Some(ex) = &cache.exact
        && ex.len() >= n
    {
        let pts: Vec<Pos2> = (0..n).map(|i| to_pos(xs[i], ex[i])).collect();
        p.add(egui::Shape::line(pts, Stroke::new(1.6, col_exact)));
    }
    let pred_pts: Vec<Pos2> = (0..n).map(|i| to_pos(xs[i], pred_ch0[i])).collect();
    p.add(egui::Shape::line(pred_pts, Stroke::new(2.0, col_pred)));
    if let Some(tf) = tto_field
        && tf.len() >= n
    {
        let pts: Vec<Pos2> = (0..n).map(|i| to_pos(xs[i], tf[i])).collect();
        p.add(egui::Shape::line(pts, Stroke::new(2.0, col_tto)));
    }

    // Legend strip along top
    let mut lx = plot.left() + 4.0;
    let ly = rect.top() + 12.0;
    let mut draw_leg = |col: Color32, name: &str| {
        p.line_segment([pos2(lx, ly), pos2(lx + 14.0, ly)], Stroke::new(2.2, col));
        let g = p.layout_no_wrap(name.into(), FontId::proportional(11.0), theme::ink_secondary(dark));
        let w = g.size().x;
        p.galley(pos2(lx + 18.0, ly - g.size().y * 0.5), g, theme::ink_secondary(dark));
        lx += 28.0 + w;
    };
    draw_leg(col_pred, "PINO");
    if cache.exact.is_some() {
        draw_leg(col_exact, "Reference");
    }
    if tto_field.is_some() {
        draw_leg(col_tto, "TTO refined");
    }
    if show_input {
        draw_leg(col_in, "Input");
    }

    if let Some(hover) = resp.hover_pos()
        && plot.contains(hover)
    {
        let fx = ((hover.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
        let idx = ((fx as f64) * (n - 1) as f64).round() as usize;
        let pt = to_pos(xs[idx], pred_ch0[idx]);
        p.vline(pt.x, plot.y_range(), Stroke::new(1.0, ink_m));
        p.circle_filled(pt, 3.5, col_pred);
        let mut txt = format!("x={}  PINO={}", viewkit::fmt2(xs[idx]), viewkit::fmt2(pred_ch0[idx]));
        if let Some(ex) = &cache.exact
            && idx < ex.len()
        {
            txt.push_str(&format!("  ref={}", viewkit::fmt2(ex[idx])));
        }
        if let Some(tf) = tto_field
            && idx < tf.len()
        {
            txt.push_str(&format!("  TTO={}", viewkit::fmt2(tf[idx])));
        }
        viewkit::tip(p, rect, hover, &txt, dark);
    }
}

fn paint_2d_preview(ui: &mut egui::Ui, st: &mut PinoState, dark: bool) {
    let Some(cache) = st.eval_cache.as_mut() else { return };
    let (nx, ny) = cache.grid.shape();
    if nx < 2 || ny < 2 {
        return;
    }
    let field_slice: &[f64] = match st.preview_layer {
        FieldPreviewLayer::Predicted => &cache.pred,
        FieldPreviewLayer::TtoRefined => st.tto_res.as_ref().map(|r| r.field.as_slice()).unwrap_or(&cache.pred),
        FieldPreviewLayer::Input => &cache.input,
    };
    let n_pts = nx * ny;
    let stride = (field_slice.len() / n_pts).max(1);
    if field_slice.len() < n_pts {
        return;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for i in 0..n_pts {
        let v = field_slice[i * stride];
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || (hi - lo).abs() < 1e-12 {
        lo = 0.0;
        hi = 1.0;
    }

    let tex_key = viewkit::hash_with(|h| {
        use std::hash::Hash;
        cache.key.hash(h);
        (st.preview_layer as u8).hash(h);
        st.cmap.hash(h);
        (st.tto_res.is_some()).hash(h);
    });
    if cache.tex_key != tex_key || cache.tex.is_none() {
        let mut rgba = vec![0u8; nx * ny * 4];
        // Image row 0 is top (iy = ny - 1), row ny - 1 is bottom (iy = 0).
        for row in 0..ny {
            let iy = ny - 1 - row;
            for ix in 0..nx {
                let v = field_slice[(ix * ny + iy) * stride];
                let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0) as f32;
                let c = View3D::eval_colormap(st.cmap, t);
                let off = (row * nx + ix) * 4;
                rgba[off] = c.r();
                rgba[off + 1] = c.g();
                rgba[off + 2] = c.b();
                rgba[off + 3] = 255;
            }
        }
        let img = ColorImage::from_rgba_unmultiplied([nx, ny], &rgba);
        let tex = ui.ctx().load_texture(format!("pino_2d_{tex_key}"), img, TextureOptions::LINEAR);
        cache.tex = Some(tex);
        cache.tex_key = tex_key;
    }

    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width().max(260.0), 260.0), Sense::hover());
    let p = ui.painter();
    p.rect(rect, theme::r_sm() as f32, theme::well_fill(dark), Stroke::new(1.0, theme::border_subtle(dark)), StrokeKind::Inside);

    let bar_w = 14.0;
    let plot = Rect::from_min_max(
        pos2(rect.left() + 48.0, rect.top() + 14.0),
        pos2(rect.right() - 78.0, rect.bottom() - 26.0),
    );
    if plot.width() < 24.0 || plot.height() < 24.0 {
        return;
    }

    if let Some(tex) = &cache.tex {
        p.image(tex.id(), plot, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
    }
    p.rect_stroke(plot, 0.0, Stroke::new(1.0, theme::border_default(dark)), StrokeKind::Outside);

    // Axis bounds labels
    let xs = cache.grid.coords_x();
    let ys = cache.grid.coords_y();
    let ink_m = theme::ink_muted(dark);
    p.text(pos2(plot.left(), plot.bottom() + 6.0), Align2::LEFT_TOP, viewkit::fmt2(xs[0]), FontId::monospace(10.0), ink_m);
    p.text(
        pos2(plot.right(), plot.bottom() + 6.0),
        Align2::RIGHT_TOP,
        format!("{} ({nx}x{ny})", viewkit::fmt2(xs[nx - 1])),
        FontId::monospace(10.0),
        ink_m,
    );
    p.text(pos2(plot.left() - 6.0, plot.bottom()), Align2::RIGHT_BOTTOM, viewkit::fmt2(ys[0]), FontId::monospace(10.0), ink_m);
    p.text(pos2(plot.left() - 6.0, plot.top()), Align2::RIGHT_TOP, viewkit::fmt2(ys[ny - 1]), FontId::monospace(10.0), ink_m);

    // Colorbar
    let bar = Rect::from_min_max(pos2(plot.right() + 12.0, plot.top()), pos2(plot.right() + 12.0 + bar_w, plot.bottom()));
    let n_seg = 48;
    for k in 0..n_seg {
        let t0 = k as f32 / n_seg as f32;
        let t1 = (k + 1) as f32 / n_seg as f32;
        let c = View3D::eval_colormap(st.cmap, 0.5 * (t0 + t1));
        let seg = Rect::from_min_max(
            pos2(bar.left(), bar.bottom() - t1 * bar.height()),
            pos2(bar.right(), bar.bottom() - t0 * bar.height()),
        );
        p.rect_filled(seg, 0.0, c);
    }
    p.rect_stroke(bar, 0.0, Stroke::new(1.0, theme::border_default(dark)), StrokeKind::Outside);
    p.text(pos2(bar.right() + 5.0, bar.top()), Align2::LEFT_TOP, viewkit::fmt2(hi), FontId::monospace(10.0), ink_m);
    p.text(
        pos2(bar.right() + 5.0, bar.center().y),
        Align2::LEFT_CENTER,
        viewkit::fmt2(0.5 * (lo + hi)),
        FontId::monospace(10.0),
        ink_m,
    );
    p.text(pos2(bar.right() + 5.0, bar.bottom()), Align2::LEFT_BOTTOM, viewkit::fmt2(lo), FontId::monospace(10.0), ink_m);

    // Hover readout
    if let Some(hover) = resp.hover_pos()
        && plot.contains(hover)
    {
        let fx = ((hover.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
        let fy = ((plot.bottom() - hover.y) / plot.height()).clamp(0.0, 1.0);
        let ix = ((fx as f64) * (nx - 1) as f64).round() as usize;
        let iy = ((fy as f64) * (ny - 1) as f64).round() as usize;
        let v = field_slice[(ix * ny + iy) * stride];
        viewkit::tip(p, rect, hover, &format!("({}, {}) = {}", viewkit::fmt2(xs[ix]), viewkit::fmt2(ys[iy]), viewkit::fmt2(v)), dark);
    }
}

// =================================================================================================
// Interactive Reconstructed Field & BC Lab (`SourceMode::BcLab`)
// =================================================================================================

fn bc_kind_short(k: BcKind) -> &'static str {
    match k {
        BcKind::Dirichlet => "Dirichlet",
        BcKind::Neumann => "Neumann (flux)",
        BcKind::Robin => "Robin (h, u_inf)",
    }
}

const ALL_BC_KINDS: [BcKind; 3] = [BcKind::Dirichlet, BcKind::Neumann, BcKind::Robin];

fn inferred_badge(ui: &mut egui::Ui, dark: bool) {
    let fg = theme::accent(dark);
    let bg = theme::sel_bg(dark);
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, fg.gamma_multiply(0.45)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(6, 1))
        .show(ui, |ui| {
            ui.label(RichText::new("inferred").size(10.0).color(fg));
        });
}

fn playground_hash(pg: &InteractivePdePlayground) -> u64 {
    viewkit::hash_with(|h| {
        use std::hash::Hash;
        pg.nx.hash(h);
        pg.ny.hash(h);
        pg.from_inverse.hash(h);
        pg.baseline_values.len().hash(h);
        pg.ic_base.to_bits().hash(h);
        for bc in &pg.bcs {
            bc.side.hash(h);
            bc.bc_kind.hash(h);
            bc.value.to_bits().hash(h);
            bc.robin_h.to_bits().hash(h);
        }
        for (_, val, _, _, _, _, _) in &pg.ic_modes {
            val.to_bits().hash(h);
        }
        match pg.pde {
            InversePdeSpec::SteadyHeat1d { length, k, q } => {
                0u8.hash(h);
                length.to_bits().hash(h);
                k.to_bits().hash(h);
                q.to_bits().hash(h);
            }
            InversePdeSpec::TransientHeat1d { length, t_end, alpha, k, source } => {
                1u8.hash(h);
                length.to_bits().hash(h);
                t_end.to_bits().hash(h);
                alpha.to_bits().hash(h);
                k.to_bits().hash(h);
                source.to_bits().hash(h);
            }
            InversePdeSpec::Burgers1d { length, t_end, nu } => {
                2u8.hash(h);
                length.to_bits().hash(h);
                t_end.to_bits().hash(h);
                nu.to_bits().hash(h);
            }
            InversePdeSpec::Wave1d { length, t_end, c, damping } => {
                3u8.hash(h);
                length.to_bits().hash(h);
                t_end.to_bits().hash(h);
                c.to_bits().hash(h);
                damping.to_bits().hash(h);
            }
            InversePdeSpec::Poisson2d { lx, ly, k, source } => {
                4u8.hash(h);
                lx.to_bits().hash(h);
                ly.to_bits().hash(h);
                k.to_bits().hash(h);
                source.to_bits().hash(h);
            }
            InversePdeSpec::Darcy2d { lx, ly, forcing } => {
                5u8.hash(h);
                lx.to_bits().hash(h);
                ly.to_bits().hash(h);
                forcing.to_bits().hash(h);
            }
            InversePdeSpec::DampedOscillator { t_end, omega_n, zeta } => {
                6u8.hash(h);
                t_end.to_bits().hash(h);
                omega_n.to_bits().hash(h);
                zeta.to_bits().hash(h);
            }
        }
    })
}

fn show_bc_lab_section(
    ui: &mut egui::Ui,
    st: &mut PinoState,
    project: &mut Project,
    inverse_result: Option<&InverseResult>,
) -> PinoUiAction {
    let dark = ui.visuals().dark_mode;
    let mut action = PinoUiAction::None;

    let has_model_src = project_has_bc_lab_source(project, project.inverse.as_ref(), inverse_result);
    if st.bc_playground.is_none() && has_model_src {
        let pg = build_interactive_playground(project, project.inverse.as_ref(), inverse_result);
        st.load_bc_playground(pg, inv_result_sig(inverse_result), false);
    }

    let Some(mut pg) = st.bc_playground.take() else {
        viewkit::card(
            ui,
            "Reconstructed Field & BC Lab",
            Some("Start from your active model's 2D PDE field or Inverse setup"),
            |ui| {
                viewkit::status_banner(
                    ui,
                    Severity::Info,
                    "The active model has no 2D PDE field component or Inverse problem setup yet, so no example model is preloaded. Configure a PINO operator from your model's simulation results, set up an Inverse problem, or optionally open a standalone sample playground without modifying your model.",
                );
                ui.add_space(theme::SP_SM);
                ui.horizontal_wrapped(|ui| {
                    let bg = theme::solid_accent_bg(dark);
                    let ink = theme::on_solid(bg);
                    if ui
                        .add(
                            egui::Button::new(theme::semibold("Configure from Model Results").color(ink))
                                .fill(bg)
                                .corner_radius(theme::r_sm()),
                        )
                        .clicked()
                    {
                        st.source_mode = SourceMode::ModelResults;
                    }
                    if ui
                        .add(icons::button(vi::TARGET, "Open Inverse Setup →"))
                        .on_hover_text("Define sensors and unknown boundary/initial conditions for this model")
                        .clicked()
                    {
                        action = PinoUiAction::GoToInverseSetup;
                    }
                    if ui
                        .button("Load sample 2D heat wall playground")
                        .on_hover_text("Open a standalone 2D steady heat wall sandbox (does not modify the active model)")
                        .clicked()
                    {
                        let sample = build_interactive_playground(project, None, None);
                        st.load_bc_playground(sample, None, true);
                    }
                });
            },
        );
        return action;
    };

    let subtitle = if st.bc_is_sample {
        format!("{} · standalone sample playground (active model untouched)", pg.title)
    } else if pg.from_inverse {
        format!("{} · seeded from recovered inverse estimate", pg.title)
    } else {
        format!("{} · interactive PDE boundary & initial condition lab", pg.title)
    };

    let mut req_sync = false;
    let mut req_clear_sample = false;
    let mut req_train_bc = false;

    // --- Card 1: BC / IC / PDE Interactive Controls ---
    viewkit::card(ui, "Reconstructed Field & BC Lab", Some(&subtitle), |ui| {
        // Action bar
        ui.horizontal_wrapped(|ui| {
            if has_model_src
                && ui
                    .add(icons::button(ic::RESET, "Sync from Inverse / Model"))
                    .on_hover_text("Rebuild playground BCs, sensors, and baseline from the active model and latest inverse result")
                    .clicked()
            {
                req_sync = true;
            }
            if st.bc_is_sample
                && ui
                    .button("Clear sample")
                    .on_hover_text("Close the standalone sample playground and return to from-scratch setup")
                    .clicked()
            {
                req_clear_sample = true;
            }
            let has_edits = pg.has_edits();
            let reset_lbl = if pg.from_inverse { "Reset to recovered BCs" } else { "Reset to baseline" };
            if ui
                .add_enabled(has_edits, egui::Button::new(reset_lbl))
                .on_disabled_hover_text("All BCs and ICs match the baseline")
                .clicked()
            {
                pg.reset_to_baseline();
            }
            if ui
                .add_enabled(!st.bc_is_sample, icons::button(ic::CHECK, "Apply tweaked BCs to model"))
                .on_hover_text("Write the modified boundary/initial conditions back into the active project")
                .on_disabled_hover_text("Disabled for the standalone sample playground so your active model is never overwritten")
                .clicked()
            {
                let res = apply_playground_to_project(&pg, project);
                if res.is_ok() {
                    action = PinoUiAction::ProjectModified;
                }
                st.bc_apply_notice = Some(res);
            }
            if ui
                .add(icons::button(vi::SURFACE, "Send to 3D ROM Explorer →"))
                .on_hover_text("Morph this field live in 3D with the current BC/IC sliders")
                .clicked()
            {
                rom_explorer::submit_inverse_playground(pg.clone());
                action = PinoUiAction::OpenInExplorer;
            }
        });

        if let Some(res) = &st.bc_apply_notice {
            ui.add_space(theme::SP_XS);
            match res {
                Ok(notes) => {
                    let msg = if notes.is_empty() {
                        "Applied tweaked BCs to model.".to_string()
                    } else {
                        format!("Applied to model: {}", notes.join("  |  "))
                    };
                    viewkit::status_banner(ui, Severity::Success, &msg);
                }
                Err(e) => viewkit::status_banner(ui, Severity::Error, &format!("Apply failed: {e}")),
            }
        }

        ui.add_space(theme::SP_SM);

        // Boundary Conditions
        if !pg.bcs.is_empty() {
            ui.label(theme::semibold("Boundary conditions").size(12.0).color(theme::ink_primary(dark)));
            ui.add_space(4.0);
            for (bi, bc) in pg.bcs.iter_mut().enumerate() {
                ui.push_id(("bc_lab_row", bi), |ui| {
                    egui::Frame::new()
                        .fill(theme::well_fill(dark))
                        .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
                        .corner_radius(CornerRadius::same(theme::r_sm()))
                        .inner_margin(Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                ui.label(theme::medium(bc.label.as_str()).size(12.0));
                                if bc.inferred {
                                    inferred_badge(ui, dark);
                                }
                                egui::ComboBox::from_id_salt("bc_kind")
                                    .width(126.0)
                                    .selected_text(bc_kind_short(bc.bc_kind))
                                    .show_ui(ui, |ui| {
                                        for bk in ALL_BC_KINDS {
                                            ui.selectable_value(&mut bc.bc_kind, bk, bc_kind_short(bk));
                                        }
                                    });
                                let (lo, hi) = if (bc.hi - bc.lo).abs() > 1e-12 {
                                    (bc.lo.min(bc.hi), bc.lo.max(bc.hi))
                                } else {
                                    (bc.value - 1.0, bc.value + 1.0)
                                };
                                ui.add(
                                    egui::Slider::new(&mut bc.value, lo..=hi)
                                        .clamping(egui::SliderClamping::Never)
                                        .smart_aim(false),
                                );
                                if !bc.unit.is_empty() {
                                    ui.label(RichText::new(&bc.unit).small().color(theme::ink_muted(dark)));
                                }
                                if bc.bc_kind == BcKind::Robin {
                                    ui.label(RichText::new("h:").small());
                                    ui.add(egui::DragValue::new(&mut bc.robin_h).speed(0.5).range(0.0..=1e6));
                                }
                                if (bc.value - bc.baseline).abs() > 1e-12
                                    && ui
                                        .small_button("\u{21BA}")
                                        .on_hover_text(format!("Reset to baseline ({})", viewkit::fmt2(bc.baseline)))
                                        .clicked()
                                {
                                    bc.value = bc.baseline;
                                }
                            });
                        });
                });
                ui.add_space(3.0);
            }
        }

        // Initial Condition Modes
        if !pg.ic_modes.is_empty() {
            ui.add_space(theme::SP_XS);
            ui.horizontal_wrapped(|ui| {
                ui.label(theme::semibold("Initial condition modes").size(12.0).color(theme::ink_primary(dark)));
                ui.add_space(8.0);
                ui.label(RichText::new("Base u0:").small().color(theme::ink_secondary(dark)));
                ui.add(egui::DragValue::new(&mut pg.ic_base).speed(0.1));
            });
            ui.add_space(4.0);
            for (mi, (lbl, val, lo, hi, base, unit, inferred)) in pg.ic_modes.iter_mut().enumerate() {
                ui.push_id(("bc_lab_ic", mi), |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(theme::medium(lbl.as_str()).size(12.0));
                        if *inferred {
                            inferred_badge(ui, dark);
                        }
                        let (rlo, rhi) = if (*hi - *lo).abs() > 1e-12 {
                            (lo.min(*hi), lo.max(*hi))
                        } else {
                            (*val - 1.0, *val + 1.0)
                        };
                        ui.add(
                            egui::Slider::new(val, rlo..=rhi)
                                .clamping(egui::SliderClamping::Never)
                                .smart_aim(false),
                        );
                        if !unit.is_empty() {
                            ui.label(RichText::new(unit.as_str()).small().color(theme::ink_muted(dark)));
                        }
                        if (*val - *base).abs() > 1e-12
                            && ui
                                .small_button("\u{21BA}")
                                .on_hover_text(format!("Reset to baseline ({})", viewkit::fmt2(*base)))
                                .clicked()
                        {
                            *val = *base;
                        }
                    });
                });
            }
        }

        // PDE coefficients (diffusivity / source / forcing)
        ui.add_space(theme::SP_XS);
        ui.horizontal_wrapped(|ui| {
            ui.label(theme::semibold("PDE coefficients:").size(12.0).color(theme::ink_primary(dark)));
            match &mut pg.pde {
                InversePdeSpec::SteadyHeat1d { k, q, .. } => {
                    ui.label("k [W/(m K)]:");
                    ui.add(egui::DragValue::new(k).speed(0.05).range(1e-6..=1e6));
                    ui.label("q [W/m^3]:");
                    ui.add(egui::DragValue::new(q).speed(0.5));
                }
                InversePdeSpec::TransientHeat1d { alpha, k, source, .. } => {
                    ui.label("alpha:");
                    ui.add(egui::DragValue::new(alpha).speed(0.01).range(1e-8..=1e4));
                    ui.label("k:");
                    ui.add(egui::DragValue::new(k).speed(0.05).range(1e-6..=1e6));
                    ui.label("source:");
                    ui.add(egui::DragValue::new(source).speed(0.1));
                }
                InversePdeSpec::Burgers1d { nu, .. } => {
                    ui.label("nu:");
                    ui.add(egui::DragValue::new(nu).speed(0.005).range(1e-6..=1e3));
                }
                InversePdeSpec::Wave1d { c, damping, .. } => {
                    ui.label("c:");
                    ui.add(egui::DragValue::new(c).speed(0.05).range(1e-6..=1e5));
                    ui.label("damping:");
                    ui.add(egui::DragValue::new(damping).speed(0.02).range(0.0..=1e4));
                }
                InversePdeSpec::Poisson2d { k, source, .. } => {
                    ui.label("k:");
                    ui.add(egui::DragValue::new(k).speed(0.05).range(1e-6..=1e6));
                    ui.label("source:");
                    ui.add(egui::DragValue::new(source).speed(0.5));
                }
                InversePdeSpec::Darcy2d { forcing, .. } => {
                    ui.label("forcing:");
                    ui.add(egui::DragValue::new(forcing).speed(0.1));
                }
                InversePdeSpec::DampedOscillator { omega_n, zeta, .. } => {
                    ui.label("omega_n:");
                    ui.add(egui::DragValue::new(omega_n).speed(0.05).range(1e-4..=1e6));
                    ui.label("zeta:");
                    ui.add(egui::DragValue::new(zeta).speed(0.01).range(0.0..=10.0));
                }
            }
        });
    });

    if req_clear_sample {
        st.clear_bc_playground();
        return action;
    }

    if req_sync {
        pg = build_interactive_playground(project, project.inverse.as_ref(), inverse_result);
        st.config = pg.default_pino_config();
        st.bc_eval = None;
        st.bc_eval_key = 0;
        st.bc_tex_key = 0;
        st.bc_tex = None;
        st.bc_apply_notice = None;
        st.bc_last_inv_sig = inv_result_sig(inverse_result);
        st.bc_is_sample = false;
    }

    // Re-evaluate live field only when BC / IC / PDE parameters changed (cached per hash)
    let pg_key = playground_hash(&pg);
    if st.bc_eval_key != pg_key || st.bc_eval.is_none() {
        st.bc_eval = Some(eval_interactive_playground(&pg));
        st.bc_eval_key = pg_key;
        st.bc_tex_key = 0;
    }

    // --- Card 2: Live Field Comparison Preview ---
    ui.add_space(theme::SP_SM);
    viewkit::card(
        ui,
        "Live Field Comparison Preview",
        Some("Updates immediately on every slider drag — watch sensor RMSE grow as you move away from the recovered BCs"),
        |ui| match st.bc_eval.as_ref() {
            Some(Ok(ev)) => {
                let has_delta = ev.delta.as_ref().is_some_and(|d| d.len() == ev.values.len());
                let has_baseline = has_delta || (!pg.baseline_values.is_empty() && pg.baseline_values.len() == ev.values.len());
                if !has_baseline && st.bc_view_layer != BcFieldLayer::Live {
                    st.bc_view_layer = BcFieldLayer::Live;
                }
                let is_2d = ev.grid_y.len() >= 2 && ev.grid_x.len() >= 2 && ev.values.len() >= ev.grid_x.len() * ev.grid_y.len();

                ui.horizontal_wrapped(|ui| {
                    if has_baseline {
                        viewkit::segmented(
                            ui,
                            &mut st.bc_view_layer,
                            &[
                                (BcFieldLayer::Live, "Live field"),
                                (BcFieldLayer::Baseline, "Recovered baseline"),
                                (BcFieldLayer::Delta, "Delta (Live - Baseline)"),
                            ],
                        );
                        ui.add_space(8.0);
                    }
                    if is_2d {
                        ui.label("Colormap:");
                        egui::ComboBox::from_id_salt("bc_lab_cmap")
                            .selected_text(st.bc_cmap.label())
                            .show_ui(ui, |ui| {
                                for cm in Colormap::ALL {
                                    ui.selectable_value(&mut st.bc_cmap, cm, cm.label());
                                }
                            });
                        ui.add_space(8.0);
                    }
                    ui.checkbox(&mut st.bc_show_sensors, "Overlay sensors");
                });

                // Compute stats for active layer (deriving baseline on eval grid from `values - delta` when grids differ)
                let derived_base: Option<Vec<f64>> = if st.bc_view_layer == BcFieldLayer::Baseline
                    && pg.baseline_values.len() != ev.values.len()
                {
                    ev.delta
                        .as_ref()
                        .filter(|d| d.len() == ev.values.len())
                        .map(|d| ev.values.iter().zip(d).map(|(v, dv)| v - dv).collect())
                } else {
                    None
                };
                let active_vals: &[f64] = match st.bc_view_layer {
                    BcFieldLayer::Live => &ev.values,
                    BcFieldLayer::Baseline => {
                        if let Some(db) = derived_base.as_deref() {
                            db
                        } else if pg.baseline_values.len() == ev.values.len() {
                            &pg.baseline_values
                        } else {
                            &ev.values
                        }
                    }
                    BcFieldLayer::Delta => ev.delta.as_deref().unwrap_or(&ev.values),
                };
                let (mut lo, mut hi, mut sum, mut cnt) = (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0usize);
                for &v in active_vals {
                    if v.is_finite() {
                        lo = lo.min(v);
                        hi = hi.max(v);
                        sum += v;
                        cnt += 1;
                    }
                }
                let mean = if cnt > 0 { sum / cnt as f64 } else { 0.0 };
                let u_str = pg.field_unit.as_str();
                let mut kpis = vec![
                    KpiItem::new("Min", viewkit::fmt2(lo), u_str),
                    KpiItem::new("Mean", viewkit::fmt2(mean), u_str),
                    KpiItem::new("Max", viewkit::fmt2(hi), u_str),
                ];
                if let Some(rmse) = ev.sensor_rmse {
                    let note_col = if !pg.has_edits() {
                        Some(theme::success(dark))
                    } else {
                        Some(theme::warn(dark))
                    };
                    kpis.push(
                        KpiItem::new("Sensor RMSE", format!("{rmse:.3e}"), u_str)
                            .with_note(if pg.has_edits() { "modified BCs" } else { "at baseline" }, note_col),
                    );
                }
                if let Some(delta) = &ev.delta
                    && pg.has_edits()
                {
                    let max_d = delta.iter().copied().filter(|v| v.is_finite()).map(f64::abs).fold(0.0f64, f64::max);
                    kpis.push(KpiItem::new("Max |Delta|", viewkit::fmt2(max_d), u_str));
                }
                ui.add_space(theme::SP_XS);
                viewkit::kpi_strip(ui, &kpis);
                ui.add_space(theme::SP_SM);

                if !is_2d {
                    paint_bc_1d(ui, &pg, ev, st.bc_view_layer, st.bc_show_sensors, dark);
                } else {
                    paint_bc_2d(
                        ui,
                        &pg,
                        ev,
                        pg_key,
                        st.bc_view_layer,
                        st.bc_cmap,
                        st.bc_show_sensors,
                        &mut st.bc_tex_key,
                        &mut st.bc_tex,
                        dark,
                    );
                }
            }
            Some(Err(e)) => {
                viewkit::status_banner(ui, Severity::Error, &format!("Field evaluation failed: {e}"));
            }
            None => {}
        },
    );

    // --- Card 3: One-click PINO Training over this BC Family ---
    ui.add_space(theme::SP_SM);
    let training = st.train_job.is_some();
    viewkit::card(
        ui,
        "Train PINO Operator on this BC Family",
        Some("Sample across the BC/IC slider ranges above to train a Physics-Informed Neural Operator for 2x/4x super-resolution, TTO, C99 export, and 3D ROM exploration"),
        |ui| {
            ui.horizontal_wrapped(|ui| {
                let bg = theme::solid_accent_bg(dark);
                let ink = theme::on_solid(bg);
                let btn = egui::Button::new((
                    icons::atom_colored(vi::WAVE, 14.0, ink),
                    theme::semibold("Train PINO operator on this BC family").color(ink),
                ))
                .fill(bg)
                .corner_radius(theme::r_sm());
                if ui
                    .add_enabled(!training, btn)
                    .on_disabled_hover_text("PINO training is already running")
                    .clicked()
                {
                    req_train_bc = true;
                }
                ui.label("Samples:");
                numfield::bounded_drag(ui, &mut st.bc_pino_samples, 4.0, 64.0, |dv| dv.speed(1.0));

                if training {
                    if ui.button("Cancel").clicked()
                        && let Some(job) = &st.train_job
                    {
                        job.cancel.store(true, Ordering::Relaxed);
                        st.train_job = None;
                        st.notice = Some("Training cancelled (discarded in-flight worker result).".into());
                    }
                    if let Some(job) = &st.train_job {
                        ui.spinner();
                        ui.label(
                            RichText::new(format!(
                                "Training {} ({:.1} s)…",
                                job.label,
                                job.started.elapsed().as_secs_f32()
                            ))
                            .small()
                            .color(theme::ink_secondary(dark)),
                        );
                    }
                }

                ui.separator();
                if ui
                    .add(icons::button(ic::FOLDER_OPEN, "Load .omprom"))
                    .on_hover_text("Load a previously saved PINO operator (.omprom)")
                    .clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("PINO / ROM file", &["omprom", "json"])
                        .pick_file()
                {
                    match PinoModel::load(&path) {
                        Ok(m) => {
                            st.set_model(m, None);
                            st.error = None;
                            st.notice = Some(format!("Loaded PINO operator from {}", path.display()));
                        }
                        Err(e) => st.error = Some(format!("Failed to load {}: {e}", path.display())),
                    }
                }
            });

            ui.add_space(theme::SP_XS);
            egui::CollapsingHeader::new(RichText::new("Advanced PINO architecture & optimizer settings").small())
                .id_salt("bc_lab_pino_arch")
                .default_open(false)
                .show(ui, |ui| {
                    show_architecture_inner(ui, st, true);
                });
        },
    );

    // Restore playground before spawning training
    st.bc_playground = Some(pg);
    if req_train_bc {
        start_training(st, project, &[]);
    }

    action
}

fn paint_bc_1d(
    ui: &mut egui::Ui,
    pg: &InteractivePdePlayground,
    ev: &InteractiveFieldEval,
    layer: BcFieldLayer,
    show_sensors: bool,
    dark: bool,
) {
    let xs = &ev.grid_x;
    let n = xs.len().min(ev.values.len());
    if n < 2 {
        return;
    }
    let base_buf: Option<Vec<f64>> = if pg.baseline_values.len() == n {
        None
    } else {
        ev.delta
            .as_ref()
            .filter(|d| d.len() >= n)
            .map(|d| (0..n).map(|i| ev.values[i] - d[i]).collect())
    };
    let base_slice: Option<&[f64]> = if let Some(b) = base_buf.as_deref() {
        Some(b)
    } else if pg.baseline_values.len() == n {
        Some(&pg.baseline_values[..n])
    } else {
        None
    };
    let primary: &[f64] = match layer {
        BcFieldLayer::Live => &ev.values[..n],
        BcFieldLayer::Baseline => base_slice.unwrap_or(&ev.values[..n]),
        BcFieldLayer::Delta => ev.delta.as_deref().map(|d| &d[..n.min(d.len())]).unwrap_or(&ev.values[..n]),
    };
    let overlay_base = layer == BcFieldLayer::Live && base_slice.is_some();

    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for &v in primary {
        if v.is_finite() {
            y_min = y_min.min(v);
            y_max = y_max.max(v);
        }
    }
    if overlay_base
        && let Some(bs) = base_slice
    {
        for &v in bs {
            if v.is_finite() {
                y_min = y_min.min(v);
                y_max = y_max.max(v);
            }
        }
    }
    if show_sensors && layer != BcFieldLayer::Delta {
        for (_, _, _, mv, _) in &pg.sensors {
            if let Some(v) = mv
                && v.is_finite()
            {
                y_min = y_min.min(*v);
                y_max = y_max.max(*v);
            }
        }
    }
    if !y_min.is_finite() || (y_max - y_min).abs() < 1e-12 {
        y_min = -1.0;
        y_max = 1.0;
    } else {
        let pad = 0.1 * (y_max - y_min);
        y_min -= pad;
        y_max += pad;
    }

    let x0 = xs[0];
    let x1 = xs[n - 1];
    let dx = (x1 - x0).max(1e-12);

    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width().max(260.0), 250.0), Sense::hover());
    let p = ui.painter();
    p.rect(rect, theme::r_sm() as f32, theme::well_fill(dark), Stroke::new(1.0, theme::border_subtle(dark)), StrokeKind::Inside);

    let plot = Rect::from_min_max(pos2(rect.left() + 58.0, rect.top() + 24.0), pos2(rect.right() - 18.0, rect.bottom() - 28.0));
    if plot.width() < 24.0 || plot.height() < 24.0 {
        return;
    }

    let to_pos = |x: f64, y: f64| -> Pos2 {
        let tx = ((x - x0) / dx) as f32;
        let ty = ((y - y_min) / (y_max - y_min)) as f32;
        pos2(plot.left() + tx * plot.width(), plot.bottom() - ty * plot.height())
    };

    let ink_m = theme::ink_muted(dark);
    for k in 0..=4 {
        let f = k as f32 / 4.0;
        let y = plot.bottom() - f * plot.height();
        p.hline(plot.x_range(), y, Stroke::new(1.0, theme::border_subtle(dark)));
        let v = y_min + f as f64 * (y_max - y_min);
        p.text(pos2(plot.left() - 6.0, y), Align2::RIGHT_CENTER, viewkit::fmt2(v), FontId::monospace(10.0), ink_m);
    }
    if layer == BcFieldLayer::Delta && y_min < 0.0 && y_max > 0.0 {
        let zy = to_pos(x0, 0.0).y;
        p.hline(plot.x_range(), zy, Stroke::new(1.2, ink_m));
    }
    let xl = if pg.x_label.is_empty() { "x" } else { pg.x_label.as_str() };
    p.text(pos2(plot.left(), plot.bottom() + 6.0), Align2::LEFT_TOP, viewkit::fmt2(x0), FontId::monospace(10.0), ink_m);
    p.text(
        pos2(plot.right(), plot.bottom() + 6.0),
        Align2::RIGHT_TOP,
        format!("{xl} = {}", viewkit::fmt2(x1)),
        FontId::monospace(10.0),
        ink_m,
    );

    let col_live = theme::accent(dark);
    let col_base = theme::success(dark);
    let col_delta = theme::warn(dark);

    if overlay_base
        && let Some(bs) = base_slice
    {
        let bpts: Vec<Pos2> = (0..n).map(|i| to_pos(xs[i], bs[i])).collect();
        // Dashed baseline appearance via alternating short segments
        for seg in bpts.windows(2).step_by(2) {
            p.line_segment([seg[0], seg[1]], Stroke::new(1.7, col_base));
        }
    }
    let main_col = match layer {
        BcFieldLayer::Live => col_live,
        BcFieldLayer::Baseline => col_base,
        BcFieldLayer::Delta => col_delta,
    };
    let mlen = primary.len().min(n);
    let mpts: Vec<Pos2> = (0..mlen).map(|i| to_pos(xs[i], primary[i])).collect();
    p.add(egui::Shape::line(mpts, Stroke::new(2.2, main_col)));

    // Sensor overlay
    if show_sensors && layer != BcFieldLayer::Delta {
        for (name, sx, _, mv, _) in &pg.sensors {
            let sy = mv.unwrap_or_else(|| {
                let idx = (0..mlen).min_by(|&a, &b| (xs[a] - *sx).abs().total_cmp(&(xs[b] - *sx).abs())).unwrap_or(0);
                primary[idx]
            });
            let pt = to_pos(*sx, sy);
            if plot.expand(4.0).contains(pt) {
                p.circle_filled(pt, 5.5, Color32::WHITE);
                p.circle_filled(pt, 3.6, theme::error(dark));
                p.text(
                    pos2(pt.x, pt.y - 9.0),
                    Align2::CENTER_BOTTOM,
                    name.as_str(),
                    FontId::proportional(10.5),
                    theme::ink_primary(dark),
                );
            }
        }
    }

    // Legend strip along top
    let mut lx = plot.left() + 4.0;
    let ly = rect.top() + 12.0;
    let mut draw_leg = |col: Color32, name: &str| {
        p.line_segment([pos2(lx, ly), pos2(lx + 14.0, ly)], Stroke::new(2.2, col));
        let g = p.layout_no_wrap(name.into(), FontId::proportional(11.0), theme::ink_secondary(dark));
        let w = g.size().x;
        p.galley(pos2(lx + 18.0, ly - g.size().y * 0.5), g, theme::ink_secondary(dark));
        lx += 28.0 + w;
    };
    match layer {
        BcFieldLayer::Live => {
            draw_leg(col_live, "Live");
            if overlay_base {
                draw_leg(col_base, "Baseline (dashed)");
            }
        }
        BcFieldLayer::Baseline => draw_leg(col_base, "Recovered baseline"),
        BcFieldLayer::Delta => draw_leg(col_delta, "Delta (Live - Baseline)"),
    }
    if show_sensors && !pg.sensors.is_empty() && layer != BcFieldLayer::Delta {
        p.circle_filled(pos2(lx + 5.0, ly), 3.6, theme::error(dark));
        let g = p.layout_no_wrap("Sensors".into(), FontId::proportional(11.0), theme::ink_secondary(dark));
        p.galley(pos2(lx + 13.0, ly - g.size().y * 0.5), g, theme::ink_secondary(dark));
    }

    if let Some(hover) = resp.hover_pos()
        && plot.contains(hover)
    {
        let fx = ((hover.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
        let idx = ((fx as f64) * (mlen - 1) as f64).round() as usize;
        let pt = to_pos(xs[idx], primary[idx]);
        p.vline(pt.x, plot.y_range(), Stroke::new(1.0, ink_m));
        p.circle_filled(pt, 3.5, main_col);
        let mut txt = format!("{xl}={}  val={}", viewkit::fmt2(xs[idx]), viewkit::fmt2(primary[idx]));
        if overlay_base
            && let Some(bs) = base_slice
        {
            let b = bs[idx];
            txt.push_str(&format!("  base={}  Δ={:+.3e}", viewkit::fmt2(b), primary[idx] - b));
        }
        viewkit::tip(p, rect, hover, &txt, dark);
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_bc_2d(
    ui: &mut egui::Ui,
    pg: &InteractivePdePlayground,
    ev: &InteractiveFieldEval,
    pg_key: u64,
    layer: BcFieldLayer,
    cmap: Colormap,
    show_sensors: bool,
    tex_key_slot: &mut u64,
    tex_slot: &mut Option<TextureHandle>,
    dark: bool,
) {
    let xs = &ev.grid_x;
    let ys = &ev.grid_y;
    let nx = xs.len();
    let ny = ys.len();
    let n_pts = nx * ny;
    if nx < 2 || ny < 2 || ev.values.len() < n_pts {
        return;
    }
    let base_buf: Option<Vec<f64>> = if pg.baseline_values.len() == n_pts {
        None
    } else {
        ev.delta
            .as_ref()
            .filter(|d| d.len() >= n_pts)
            .map(|d| (0..n_pts).map(|i| ev.values[i] - d[i]).collect())
    };
    let base_slice: Option<&[f64]> = if let Some(b) = base_buf.as_deref() {
        Some(b)
    } else if pg.baseline_values.len() == n_pts {
        Some(&pg.baseline_values[..n_pts])
    } else {
        None
    };
    let vals: &[f64] = match layer {
        BcFieldLayer::Live => &ev.values[..n_pts],
        BcFieldLayer::Baseline => base_slice.unwrap_or(&ev.values[..n_pts]),
        BcFieldLayer::Delta => ev.delta.as_deref().filter(|d| d.len() >= n_pts).map(|d| &d[..n_pts]).unwrap_or(&ev.values[..n_pts]),
    };

    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || (hi - lo).abs() < 1e-12 {
        lo = 0.0;
        hi = 1.0;
    }
    if layer == BcFieldLayer::Delta {
        let m = lo.abs().max(hi.abs()).max(1e-12);
        lo = -m;
        hi = m;
    }

    let tex_key = viewkit::hash_with(|h| {
        use std::hash::Hash;
        pg_key.hash(h);
        (layer as u8).hash(h);
        cmap.hash(h);
        nx.hash(h);
        ny.hash(h);
        lo.to_bits().hash(h);
        hi.to_bits().hash(h);
    });
    if *tex_key_slot != tex_key || tex_slot.is_none() {
        let mut rgba = vec![0u8; n_pts * 4];
        for row in 0..ny {
            let iy = ny - 1 - row;
            for ix in 0..nx {
                let v = vals[ix * ny + iy];
                let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0) as f32;
                let c = View3D::eval_colormap(cmap, t);
                let off = (row * nx + ix) * 4;
                rgba[off] = c.r();
                rgba[off + 1] = c.g();
                rgba[off + 2] = c.b();
                rgba[off + 3] = 255;
            }
        }
        let img = ColorImage::from_rgba_unmultiplied([nx, ny], &rgba);
        *tex_slot = Some(ui.ctx().load_texture(format!("bc_lab_2d_{tex_key}"), img, TextureOptions::LINEAR));
        *tex_key_slot = tex_key;
    }

    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width().max(280.0), 300.0), Sense::hover());
    let p = ui.painter();
    p.rect(rect, theme::r_sm() as f32, theme::well_fill(dark), Stroke::new(1.0, theme::border_subtle(dark)), StrokeKind::Inside);

    let plot = Rect::from_min_max(pos2(rect.left() + 54.0, rect.top() + 16.0), pos2(rect.right() - 82.0, rect.bottom() - 28.0));
    if plot.width() < 24.0 || plot.height() < 24.0 {
        return;
    }

    if let Some(tex) = tex_slot {
        p.image(tex.id(), plot, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
    }
    p.rect_stroke(plot, 0.0, Stroke::new(1.0, theme::border_default(dark)), StrokeKind::Outside);

    let x0 = xs[0];
    let x1 = xs[nx - 1];
    let y0 = ys[0];
    let y1 = ys[ny - 1];
    let dx = (x1 - x0).max(1e-12);
    let dy = (y1 - y0).max(1e-12);
    let ink_m = theme::ink_muted(dark);
    p.text(pos2(plot.left(), plot.bottom() + 6.0), Align2::LEFT_TOP, viewkit::fmt2(x0), FontId::monospace(10.0), ink_m);
    p.text(pos2(plot.right(), plot.bottom() + 6.0), Align2::RIGHT_TOP, viewkit::fmt2(x1), FontId::monospace(10.0), ink_m);
    p.text(pos2(plot.left() - 6.0, plot.bottom()), Align2::RIGHT_BOTTOM, viewkit::fmt2(y0), FontId::monospace(10.0), ink_m);
    p.text(pos2(plot.left() - 6.0, plot.top()), Align2::RIGHT_TOP, viewkit::fmt2(y1), FontId::monospace(10.0), ink_m);

    if show_sensors {
        for (name, sx, sy_opt, _, _) in &pg.sensors {
            let Some(sy) = sy_opt else { continue };
            let tx = ((*sx - x0) / dx) as f32;
            let ty = ((*sy - y0) / dy) as f32;
            let pt = pos2(plot.left() + tx * plot.width(), plot.bottom() - ty * plot.height());
            if plot.expand(4.0).contains(pt) {
                p.circle_filled(pt, 5.8, Color32::WHITE);
                p.circle_stroke(pt, 5.8, Stroke::new(1.2, Color32::BLACK));
                p.circle_filled(pt, 3.0, Color32::from_rgb(220, 40, 40));
                let g = p.layout_no_wrap(name.clone(), FontId::proportional(10.0), Color32::WHITE);
                let pill = Rect::from_min_size(pos2(pt.x + 8.0, pt.y - g.size().y * 0.5 - 2.0), g.size() + vec2(8.0, 4.0));
                p.rect_filled(pill, 3.0, Color32::from_black_alpha(185));
                p.galley(pos2(pill.left() + 4.0, pill.top() + 2.0), g, Color32::WHITE);
            }
        }
    }

    // Colorbar
    let bar = Rect::from_min_max(pos2(plot.right() + 12.0, plot.top()), pos2(plot.right() + 26.0, plot.bottom()));
    let n_seg = 48;
    for k in 0..n_seg {
        let t0 = k as f32 / n_seg as f32;
        let t1 = (k + 1) as f32 / n_seg as f32;
        let c = View3D::eval_colormap(cmap, 0.5 * (t0 + t1));
        let seg = Rect::from_min_max(
            pos2(bar.left(), bar.bottom() - t1 * bar.height()),
            pos2(bar.right(), bar.bottom() - t0 * bar.height()),
        );
        p.rect_filled(seg, 0.0, c);
    }
    p.rect_stroke(bar, 0.0, Stroke::new(1.0, theme::border_default(dark)), StrokeKind::Outside);
    p.text(pos2(bar.right() + 5.0, bar.top()), Align2::LEFT_TOP, viewkit::fmt2(hi), FontId::monospace(10.0), ink_m);
    p.text(
        pos2(bar.right() + 5.0, bar.center().y),
        Align2::LEFT_CENTER,
        viewkit::fmt2(0.5 * (lo + hi)),
        FontId::monospace(10.0),
        ink_m,
    );
    p.text(pos2(bar.right() + 5.0, bar.bottom()), Align2::LEFT_BOTTOM, viewkit::fmt2(lo), FontId::monospace(10.0), ink_m);

    if let Some(hover) = resp.hover_pos()
        && plot.contains(hover)
    {
        let fx = ((hover.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
        let fy = ((plot.bottom() - hover.y) / plot.height()).clamp(0.0, 1.0);
        let ix = ((fx as f64) * (nx - 1) as f64).round() as usize;
        let iy = ((fy as f64) * (ny - 1) as f64).round() as usize;
        let v = vals[ix * ny + iy];
        let mut txt = format!("({}, {}) = {}", viewkit::fmt2(xs[ix]), viewkit::fmt2(ys[iy]), viewkit::fmt2(v));
        if layer == BcFieldLayer::Live
            && let Some(bs) = base_slice
        {
            let b = bs[ix * ny + iy];
            txt.push_str(&format!("  (base {}, Δ {:+.2e})", viewkit::fmt2(b), v - b));
        }
        viewkit::tip(p, rect, hover, &txt, dark);
    }
}
