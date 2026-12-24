//! Interactive GUI for the wave based method.

mod jobs;
mod plots;
mod view2d;
mod view3d;

use eframe::egui::{self, Color32, RichText};
use jobs::{ConvRow, FarCut, FieldData, FieldRequest, JobMsg};
use num_complex::Complex64 as C64;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, Sender, channel};
use wbm::examples::{self, Example};
use wbm::geom::{Aabb, V3};
use wbm::model::{Model, Prepared};
use wbm::render::{Colormap, Component, Quantity};
use wbm::solver::{Settings, Solution};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tab {
    Field,
    Frf,
    FarField,
    Convergence,
    Model,
    Help,
}

pub(crate) struct SweepState {
    pub fmin: f64,
    pub fmax: f64,
    pub steps: usize,
    pub data: Vec<(f64, Vec<Option<C64>>, Vec<Option<C64>>)>,
    pub running: bool,
    pub generation: u64,
    pub cancel: Arc<AtomicBool>,
    pub err: Option<String>,
    pub show: usize, // 0: SPL, 1: |p|, 2: phase
}

pub(crate) struct ConvState {
    pub rows: Vec<ConvRow>,
    pub running: bool,
    pub generation: u64,
    pub cancel: Arc<AtomicBool>,
    pub err: Option<String>,
}

pub(crate) struct Camera3D {
    pub yaw: f64,
    pub pitch: f64,
    pub zoom: f64,
}

pub struct WbmApp {
    pub(crate) examples: Vec<Example>,
    pub(crate) example_idx: Option<usize>,
    pub(crate) model: Model,
    pub(crate) prep: Option<Arc<Prepared>>,
    pub(crate) prep_error: Option<String>,
    pub(crate) json_text: String,
    pub(crate) json_status: String,

    // analysis settings
    pub(crate) freq: f64,
    pub(crate) n_trunc: f64,
    pub(crate) geo: f64,
    pub(crate) w_min: usize,
    pub(crate) min_ext: usize,
    pub(crate) n_ext_factor: f64,
    pub(crate) z_int: f64,
    pub(crate) quad: f64,
    pub(crate) inc_angle: f64,
    pub(crate) inc_elev: f64,
    pub(crate) auto_solve: bool,
    pub(crate) pending_solve: bool,

    // jobs
    pub(crate) tx: Sender<JobMsg>,
    pub(crate) rx: Receiver<JobMsg>,
    pub(crate) solve_gen: u64,
    pub(crate) solving: bool,
    pub(crate) field_gen: u64,
    pub(crate) field_busy: bool,

    // results
    pub(crate) sol: Option<Arc<Solution>>,
    pub(crate) error: Option<String>,
    pub(crate) field: Option<FieldData>,
    pub(crate) far: Vec<FarCut>,
    pub(crate) bres: Option<Vec<(usize, V3, f64)>>,

    // display
    pub(crate) tab: Tab,
    pub(crate) quantity: Quantity,
    pub(crate) component: Component,
    pub(crate) cmap: Colormap,
    pub(crate) animate: bool,
    pub(crate) phase: f64,
    pub(crate) auto_range: bool,
    pub(crate) range: (f64, f64),
    pub(crate) show_partition: bool,
    pub(crate) show_errors: bool,
    pub(crate) show_probes: bool,
    pub(crate) show_intensity: bool,
    pub(crate) res2d: usize,
    pub(crate) view2d: Option<[f64; 4]>,
    pub(crate) field_view: Option<[f64; 4]>,
    pub(crate) texture: Option<egui::TextureHandle>,
    pub(crate) tex_key: Option<(u64, Quantity, Component, Colormap, i64, i64, i64)>,
    pub(crate) field_version: u64,

    // 3D
    pub(crate) cam: Camera3D,
    pub(crate) slice_pos: [f64; 3],
    pub(crate) slice_on: [bool; 3],
    pub(crate) show_surfaces: bool,
    pub(crate) surface_bc: bool,
    pub(crate) show_wire: bool,
    pub(crate) res3d: usize,
    pub(crate) bounds3d: Aabb,

    pub(crate) sweep: SweepState,
    pub(crate) conv: ConvState,
    pub(crate) far_db: bool,
    pub(crate) dark: bool,
    pub(crate) ctx: egui::Context,
    /// Automated UI smoke test (env `OMP_WBM_SELFTEST`): (example, stage, frames in stage).
    pub(crate) selftest: Option<(usize, usize, usize)>,
}

impl WbmApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let (tx, rx) = channel();
        let exs = examples::all();
        let model = (exs[0].build)();
        let mut app = WbmApp {
            examples: exs,
            example_idx: Some(0),
            model: model.clone(),
            prep: None,
            prep_error: None,
            json_text: String::new(),
            json_status: String::new(),
            freq: 0.0,
            n_trunc: 2.0,
            geo: 2.0,
            w_min: 2,
            min_ext: 8,
            n_ext_factor: 1.0,
            z_int: 1.0,
            quad: 1.0,
            inc_angle: 0.0,
            inc_elev: 0.0,
            auto_solve: true,
            pending_solve: false,
            tx,
            rx,
            solve_gen: 0,
            solving: false,
            field_gen: 0,
            field_busy: false,
            sol: None,
            error: None,
            field: None,
            far: vec![],
            bres: None,
            tab: Tab::Field,
            quantity: Quantity::Real,
            component: Component::Total,
            cmap: Colormap::Diverging,
            animate: false,
            phase: 0.0,
            auto_range: true,
            range: (-1.0, 1.0),
            show_partition: true,
            show_errors: false,
            show_probes: true,
            show_intensity: false,
            res2d: 360,
            view2d: None,
            field_view: None,
            texture: None,
            tex_key: None,
            field_version: 0,
            cam: Camera3D { yaw: -0.6, pitch: 0.45, zoom: 1.0 },
            slice_pos: [0.0; 3],
            slice_on: [false, false, true],
            show_surfaces: true,
            surface_bc: false,
            show_wire: true,
            res3d: 90,
            bounds3d: Aabb { min: V3::ZERO, max: V3::new(1.0, 1.0, 1.0) },
            sweep: SweepState {
                fmin: 20.0,
                fmax: 500.0,
                steps: 100,
                data: vec![],
                running: false,
                generation: 0,
                cancel: Arc::new(AtomicBool::new(false)),
                err: None,
                show: 0,
            },
            conv: ConvState {
                rows: vec![],
                running: false,
                generation: 0,
                cancel: Arc::new(AtomicBool::new(false)),
                err: None,
            },
            far_db: true,
            dark: true,
            ctx: cc.egui_ctx.clone(),
            selftest: omp_env::present("OMP_WBM_SELFTEST").then_some((0, 0, 0)),
        };
        app.load_model(model, true);
        app
    }

    /// Install a new model (from an example, JSON editor or file).
    pub(crate) fn load_model(&mut self, model: Model, reset_settings: bool) {
        if reset_settings {
            let d = &model.defaults;
            self.freq = d.freq;
            self.n_trunc = d.n_trunc;
            self.sweep.fmin = if d.f_min > 0.0 { d.f_min } else { (d.freq * 0.1).max(1.0) };
            self.sweep.fmax = if d.f_max > d.f_min { d.f_max } else { d.freq * 2.0 };
            if let Some(pw) = &model.incident {
                let dv = V3::from_arr(pw.dir).normalized();
                self.inc_angle = dv.y.atan2(dv.x).to_degrees();
                self.inc_elev = dv.z.clamp(-1.0, 1.0).asin().to_degrees();
            }
            self.view2d = None;
            self.field_view = None;
            self.sweep.data.clear();
            self.sweep.err = None;
            self.conv.rows.clear();
            self.conv.err = None;
            self.quantity = Quantity::Real;
            self.component = Component::Total;
            self.cmap = Colormap::Diverging;
            if model.is_3d() {
                let v = &model.defaults.view;
                let bb = if v.len() == 6 {
                    Aabb { min: V3::new(v[0], v[1], v[2]), max: V3::new(v[3], v[4], v[5]) }
                } else {
                    let mut bb = Aabb::empty();
                    if let Ok(p) = model.prepare() {
                        bb = p.extent();
                    }
                    bb
                };
                self.bounds3d = bb;
                let c = bb.center();
                self.slice_pos = [c.x, c.y, c.z];
                let interior = model.all_exteriors().is_empty();
                self.slice_on = if interior { [false, false, true] } else { [false, true, true] };
                self.show_surfaces = !interior;
                self.surface_bc = false;
                if interior && !model.sources.is_empty() {
                    self.slice_pos[2] = model.sources[0].pos[2];
                }
                self.cam = Camera3D { yaw: -0.6, pitch: 0.45, zoom: 1.0 };
            }
        }
        self.json_text = serde_json::to_string_pretty(&model).unwrap_or_default();
        self.json_status.clear();
        self.model = model;
        self.sol = None;
        self.field = None;
        self.far.clear();
        self.bres = None;
        self.texture = None;
        self.tex_key = None;
        self.rebuild_prep();
        if self.prep.is_some() {
            self.request_solve();
        }
    }

    pub(crate) fn rebuild_prep(&mut self) {
        // results of jobs started for the previous model must be discarded
        self.solve_gen += 1;
        self.field_gen += 1;
        self.solving = false;
        self.field_busy = false;
        // apply incident-wave direction from the UI
        let is3d = self.model.is_3d();
        if let Some(pw) = &mut self.model.incident {
            let (a, e) = (self.inc_angle.to_radians(), self.inc_elev.to_radians());
            pw.dir = if is3d { [a.cos() * e.cos(), a.sin() * e.cos(), e.sin()] } else { [a.cos(), a.sin(), 0.0] };
        }
        match self.model.prepare() {
            Ok(p) => {
                self.prep = Some(Arc::new(p));
                self.prep_error = None;
            }
            Err(e) => {
                self.prep = None;
                self.prep_error = Some(e);
            }
        }
    }

    pub(crate) fn settings(&self) -> Settings {
        let mut s = Settings::new(self.freq, self.n_trunc);
        s.geo_factor = self.geo;
        s.w_min = self.w_min;
        s.min_ext_order = self.min_ext;
        s.n_ext = self.n_trunc * self.n_ext_factor;
        s.z_int_factor = self.z_int;
        s.quad_density = self.quad;
        s
    }

    pub(crate) fn default_view2d(&self) -> [f64; 4] {
        let v = &self.model.defaults.view;
        if v.len() == 4 {
            [v[0], v[1], v[2], v[3]]
        } else if let Some(p) = &self.prep {
            let bb = p.extent();
            let pad = 0.15 * bb.size().x.max(bb.size().y);
            [bb.min.x - pad, bb.min.y - pad, bb.max.x + pad, bb.max.y + pad]
        } else {
            [-1.0, -1.0, 1.0, 1.0]
        }
    }

    pub(crate) fn field_request(&self) -> FieldRequest {
        if self.model.is_3d() {
            let mut slices = [None; 3];
            for a in 0..3 {
                if self.slice_on[a] {
                    slices[a] = Some(self.slice_pos[a]);
                }
            }
            FieldRequest::D3 { bounds: self.bounds3d, slices, n: self.res3d, surfaces: true }
        } else {
            let v = self.view2d.unwrap_or_else(|| self.default_view2d());
            let nx = self.res2d;
            let ny = ((v[3] - v[1]) / (v[2] - v[0]) * nx as f64).round().max(2.0) as usize;
            FieldRequest::D2 { view: v, nx, ny }
        }
    }

    pub(crate) fn request_solve(&mut self) {
        if self.solving {
            self.pending_solve = true;
            return;
        }
        let Some(prep) = self.prep.clone() else { return };
        self.solve_gen += 1;
        self.solving = true;
        self.pending_solve = false;
        self.error = None;
        jobs::spawn_solve(
            self.tx.clone(),
            self.ctx.clone(),
            self.solve_gen,
            prep,
            self.settings(),
            self.field_request(),
        );
    }

    pub(crate) fn request_field(&mut self) {
        let Some(sol) = self.sol.clone() else { return };
        self.field_gen += 1;
        self.field_busy = true;
        jobs::spawn_field(self.tx.clone(), self.ctx.clone(), self.field_gen, sol, self.field_request());
    }

    fn poll_jobs(&mut self) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                JobMsg::Solved { generation, result } => {
                    if generation != self.solve_gen {
                        continue;
                    }
                    self.solving = false;
                    match result {
                        Ok((sol, field, far)) => {
                            self.bres = if self.show_errors { Some(sol.boundary_errors(30)) } else { None };
                            self.sol = Some(sol);
                            self.set_field(field);
                            self.far = far;
                            self.error = None;
                        }
                        Err(e) => {
                            self.error = Some(e);
                        }
                    }
                    if self.pending_solve {
                        self.request_solve();
                    }
                }
                JobMsg::Field { generation, data } => {
                    if generation == self.field_gen {
                        self.field_busy = false;
                        self.set_field(data);
                    }
                }
                JobMsg::SweepPoint { generation, f, wbm, exact } => {
                    if generation == self.sweep.generation {
                        self.sweep.data.push((f, wbm, exact));
                    }
                }
                JobMsg::SweepDone { generation, err } => {
                    if generation == self.sweep.generation {
                        self.sweep.running = false;
                        self.sweep.err = err;
                    }
                }
                JobMsg::ConvRow { generation, row } => {
                    if generation == self.conv.generation {
                        self.conv.rows.push(row);
                    }
                }
                JobMsg::ConvDone { generation, err } => {
                    if generation == self.conv.generation {
                        self.conv.running = false;
                        self.conv.err = err;
                    }
                }
            }
        }
    }

    fn set_field(&mut self, data: FieldData) {
        if let FieldData::D2 { view, .. } = &data {
            self.field_view = Some(*view);
        }
        self.field = Some(data);
        self.field_version += 1;
        self.tex_key = None;
    }

    // ------------------------------------------------------------------ left panel

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Wave Based Method");
            ui.label(RichText::new("steady-state acoustics · 2D & 3D").weak());
            ui.separator();

            ui.label(RichText::new("Example problems").strong());
            let mut chosen = None;
            let mut cats: Vec<&str> = self.examples.iter().map(|e| e.category).collect();
            cats.dedup();
            for cat in cats {
                egui::CollapsingHeader::new(cat).default_open(true).show(ui, |ui| {
                    for (i, e) in self.examples.iter().enumerate() {
                        if e.category != cat {
                            continue;
                        }
                        if ui.selectable_label(self.example_idx == Some(i), e.title).clicked() {
                            chosen = Some(i);
                        }
                    }
                });
            }
            if let Some(i) = chosen {
                self.example_idx = Some(i);
                let m = (self.examples[i].build)();
                self.load_model(m, true);
            }
            ui.separator();
            self.analysis_controls(ui);
        });
    }

    fn analysis_controls(&mut self, ui: &mut egui::Ui) {
        let mut changed = false;
        ui.label(RichText::new("Frequency").strong());
        let (fmin, fmax) = (self.sweep.fmin.min(self.freq), self.sweep.fmax.max(self.freq));
        changed |= ui.add(egui::Slider::new(&mut self.freq, fmin..=fmax).logarithmic(true).suffix(" Hz")).changed();
        ui.horizontal(|ui| {
            changed |= ui.add(egui::DragValue::new(&mut self.freq).speed(1.0).range(1.0..=1e5).suffix(" Hz")).changed();
            let c = self.model.fluid.c;
            let k = 2.0 * std::f64::consts::PI * self.freq / c;
            ui.label(RichText::new(format!("k = {:.2} 1/m, λ = {:.3} m", k, c / self.freq)).weak());
        });

        if self.model.incident.is_some() {
            ui.add_space(4.0);
            ui.label(RichText::new("Incident plane wave").strong());
            let mut dir_changed =
                ui.add(egui::Slider::new(&mut self.inc_angle, -180.0..=180.0).suffix("°").text("azimuth")).changed();
            if self.model.is_3d() {
                dir_changed |=
                    ui.add(egui::Slider::new(&mut self.inc_elev, -90.0..=90.0).suffix("°").text("elevation")).changed();
            }
            if dir_changed {
                self.rebuild_prep();
                changed = true;
            }
        }

        ui.add_space(4.0);
        ui.label(RichText::new("Wave model").strong());
        changed |= ui
            .add(egui::Slider::new(&mut self.n_trunc, 0.5..=6.0).step_by(0.25).text("truncation N"))
            .on_hover_text("Frequency dependent truncation factor (Pluymers 2006, §4.2.2): wave functions with wave numbers up to N·k are retained.")
            .changed();
        egui::CollapsingHeader::new("Advanced settings").default_open(false).show(ui, |ui| {
            changed |= ui
                .add(egui::Slider::new(&mut self.geo, 0.0..=8.0).step_by(0.5).text("geometric factor"))
                .on_hover_text("Truncation wave number is at least f_geo·π/h, h = smallest opening/interface/excited face of a subdomain.")
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut self.w_min, 1..=40).text("min. w per axis"))
                .on_hover_text("Minimum number of cosine orders per direction (low frequency floor).")
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut self.n_ext_factor, 0.5..=3.0).step_by(0.25).text("exterior N factor"))
                .on_hover_text("Truncation of the unbounded (Hankel) set relative to N: n_max = N·factor·k·R.")
                .changed();
            changed |= ui.add(egui::Slider::new(&mut self.min_ext, 1..=60).text("min. exterior order")).changed();
            changed |= ui
                .add(egui::Slider::new(&mut self.z_int, 0.1..=10.0).logarithmic(true).text("Z_int / ρc"))
                .on_hover_text("Impedance coupling factor of the subdomain interface conditions (Pluymers 2006, ch. 5).")
                .changed();
            changed |= ui.add(egui::Slider::new(&mut self.quad, 0.5..=3.0).step_by(0.25).text("quadrature density")).changed();
            ui.horizontal(|ui| {
                ui.label("fluid c");
                changed |= ui.add(egui::DragValue::new(&mut self.model.fluid.c).speed(1.0).range(1.0..=1e4).suffix(" m/s")).changed();
                ui.label("ρ");
                changed |= ui.add(egui::DragValue::new(&mut self.model.fluid.rho).speed(0.01).range(0.001..=1e4)).changed();
            });
            ui.horizontal(|ui| {
                ui.label("loss factor η");
                if ui.add(egui::DragValue::new(&mut self.model.fluid.eta).speed(0.001).range(0.0..=0.5)).changed() {
                    self.rebuild_prep();
                    changed = true;
                }
            });
            if ui.button("Reset settings").clicked() {
                self.n_trunc = self.model.defaults.n_trunc;
                self.geo = 2.0;
                self.w_min = 2;
                self.min_ext = 8;
                self.n_ext_factor = 1.0;
                self.z_int = 1.0;
                self.quad = 1.0;
                changed = true;
            }
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let solve = ui.add_enabled(self.prep.is_some(), egui::Button::new(RichText::new("▶ Solve").strong()));
            if solve.clicked() {
                self.request_solve();
            }
            ui.checkbox(&mut self.auto_solve, "auto-solve");
            if self.solving {
                ui.spinner();
            }
        });
        if changed && self.auto_solve {
            self.request_solve();
        }

        if let Some(e) = &self.prep_error {
            ui.colored_label(Color32::from_rgb(255, 120, 100), format!("Model error: {e}"));
        }
        if let Some(e) = &self.error {
            ui.colored_label(Color32::from_rgb(255, 120, 100), format!("Solver error: {e}"));
        }
        if let Some(sol) = &self.sol {
            ui.add_space(4.0);
            ui.label(RichText::new("Last solution").strong());
            let st = &sol.stats;
            egui::Grid::new("stats").num_columns(2).striped(true).show(ui, |ui| {
                ui.label("frequency");
                ui.label(format!("{:.1} Hz", sol.freq));
                ui.end_row();
                ui.label("subdomains");
                ui.label(format!("{}", sol.sets.len()));
                ui.end_row();
                ui.label("wave functions (dofs)");
                ui.label(format!("{}", st.ndof));
                ui.end_row();
                ui.label("quadrature points");
                ui.label(format!("{}", st.n_quad));
                ui.end_row();
                ui.label("assembly / solve");
                ui.label(format!("{:.0} / {:.0} ms", st.t_assembly * 1e3, st.t_solve * 1e3));
                ui.end_row();
                ui.label("linear residual");
                ui.label(format!("{:.1e}", st.residual));
                ui.end_row();
                if let Some(w) = sol.radiated_power() {
                    let label = if sol.prep.model.incident.is_some() { "scattered power" } else { "radiated power" };
                    ui.label(label);
                    ui.label(format!("{:.3e} W{}", w, if sol.prep.is_3d() { "" } else { "/m" }));
                    ui.end_row();
                }
            });
            if !self.model.probes.is_empty() {
                ui.add_space(4.0);
                ui.label(RichText::new("Probes").strong());
                for (i, p) in self.model.probes.iter().enumerate() {
                    if let Some(v) = sol.eval(V3::from_arr(*p)) {
                        ui.label(format!("P{i}: |p| = {:.3e} Pa, {:.1} dB", v.p.norm(), wbm::solver::spl(v.p)));
                    } else {
                        ui.label(format!("P{i}: outside fluid"));
                    }
                }
            }
        }
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                if ui.button("Open model (JSON)…").clicked() {
                    ui.close();
                    if let Some(path) = rfd::FileDialog::new().add_filter("JSON", &["json"]).pick_file() {
                        match std::fs::read_to_string(&path)
                            .map_err(|e| e.to_string())
                            .and_then(|t| serde_json::from_str::<Model>(&t).map_err(|e| e.to_string()))
                        {
                            Ok(m) => {
                                self.example_idx = None;
                                self.load_model(m, true);
                            }
                            Err(e) => self.error = Some(format!("could not load model: {e}")),
                        }
                    }
                }
                if ui.button("Save model (JSON)…").clicked() {
                    ui.close();
                    if let Some(path) =
                        rfd::FileDialog::new().add_filter("JSON", &["json"]).set_file_name("model.json").save_file()
                        && let Err(e) = std::fs::write(&path, serde_json::to_string_pretty(&self.model).unwrap())
                    {
                        self.error = Some(e.to_string());
                    }
                }
                if ui.button("Import surface mesh (OBJ/STL) as FE–WB model…").clicked() {
                    ui.close();
                    if let Some(path) =
                        rfd::FileDialog::new().add_filter("Surface mesh", &["obj", "stl", "OBJ", "STL"]).pick_file()
                    {
                        match wbm::examples::model_from_mesh(&path.to_string_lossy()) {
                            Ok(m) => {
                                self.example_idx = None;
                                self.load_model(m, true);
                                self.tab = Tab::Model;
                            }
                            Err(e) => self.error = Some(format!("mesh import failed: {e}")),
                        }
                    }
                }
                ui.separator();
                if ui.add_enabled(self.field.is_some(), egui::Button::new("Export field (CSV)…")).clicked() {
                    ui.close();
                    self.export_csv();
                }
                if ui
                    .add_enabled(!self.model.is_3d() && self.sol.is_some(), egui::Button::new("Export image (PNG)…"))
                    .clicked()
                {
                    ui.close();
                    self.export_png();
                }
                if ui
                    .add_enabled(!self.sweep.data.is_empty(), egui::Button::new("Export frequency response (CSV)…"))
                    .clicked()
                {
                    ui.close();
                    self.export_frf();
                }
            });
            ui.menu_button("View", |ui| {
                if ui.checkbox(&mut self.dark, "Dark theme").changed() {
                    ui.ctx().set_visuals(if self.dark { egui::Visuals::dark() } else { egui::Visuals::light() });
                }
            });
            ui.separator();
            for (t, name) in [
                (Tab::Field, "Field"),
                (Tab::Frf, "Frequency response"),
                (Tab::FarField, "Far field"),
                (Tab::Convergence, "Convergence"),
                (Tab::Model, "Model"),
                (Tab::Help, "About the WBM"),
            ] {
                ui.selectable_value(&mut self.tab, t, name);
            }
        });
    }

    fn export_csv(&mut self) {
        let Some(field) = &self.field else { return };
        let Some(path) = rfd::FileDialog::new().add_filter("CSV", &["csv"]).set_file_name("field.csv").save_file()
        else {
            return;
        };
        let mut s = String::from("x,y,z,subdomain,p_re,p_im,p_abs,spl_db,p_inc_re,p_inc_im\n");
        let mut write_grid = |g: &wbm::render::FieldGrid| {
            for j in 0..g.ny {
                for i in 0..g.nx {
                    let p = g.point(i, j);
                    if let Some(v) = &g.values[j * g.nx + i] {
                        s += &format!(
                            "{},{},{},{},{},{},{},{},{},{}\n",
                            p.x,
                            p.y,
                            p.z,
                            v.sub,
                            v.p.re,
                            v.p.im,
                            v.p.norm(),
                            wbm::solver::spl(v.p),
                            v.p_inc.re,
                            v.p_inc.im
                        );
                    }
                }
            }
        };
        match field {
            FieldData::D2 { grid, .. } => write_grid(grid),
            FieldData::D3 { slices, .. } => slices.iter().for_each(|(_, _, g)| write_grid(g)),
        }
        if let Err(e) = std::fs::write(path, s) {
            self.error = Some(e.to_string());
        }
    }

    fn export_png(&mut self) {
        let Some(sol) = &self.sol else { return };
        let Some(path) = rfd::FileDialog::new().add_filter("PNG", &["png"]).set_file_name("field.png").save_file()
        else {
            return;
        };
        let view = self.view2d.unwrap_or_else(|| self.default_view2d());
        let (img, w, h) = wbm::render::render_2d(sol, view, 1200, self.quantity, self.component, self.show_partition);
        if let Err(e) = image::save_buffer(path, &img, w as u32, h as u32, image::ColorType::Rgba8) {
            self.error = Some(e.to_string());
        }
    }

    fn export_frf(&mut self) {
        let Some(path) = rfd::FileDialog::new().add_filter("CSV", &["csv"]).set_file_name("frf.csv").save_file() else {
            return;
        };
        let mut s = String::from("freq,probe,re,im,abs,spl_db,exact_re,exact_im\n");
        for (f, w, e) in &self.sweep.data {
            for (i, v) in w.iter().enumerate() {
                if let Some(v) = v {
                    let ex = e.get(i).copied().flatten();
                    s += &format!(
                        "{},{},{},{},{},{},{},{}\n",
                        f,
                        i,
                        v.re,
                        v.im,
                        v.norm(),
                        wbm::solver::spl(*v),
                        ex.map(|x| x.re.to_string()).unwrap_or_default(),
                        ex.map(|x| x.im.to_string()).unwrap_or_default()
                    );
                }
            }
        }
        if let Err(e) = std::fs::write(path, s) {
            self.error = Some(e.to_string());
        }
    }
}

impl eframe::App for WbmApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if self.solve_gen == 0 && self.prep.is_some() && !self.solving {
            self.request_solve();
        }
        self.poll_jobs();
        self.selftest_step(ui.ctx());
        if self.animate {
            let dt = ui.ctx().input(|i| i.stable_dt).min(0.1) as f64;
            self.phase = (self.phase + dt * 2.0 * std::f64::consts::PI * 0.5) % (2.0 * std::f64::consts::PI);
            ui.ctx().request_repaint();
        }
        if self.sweep.running || self.conv.running || self.solving || self.field_busy {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
        }

        egui::Panel::top("top").show(ui, |ui| self.top_bar(ui));
        egui::Panel::left("left").default_size(330.0).resizable(true).show(ui, |ui| self.side_panel(ui));
        egui::CentralPanel::default().show(ui, |ui| match self.tab {
            Tab::Field => {
                if self.model.is_3d() {
                    self.field_tab_3d(ui)
                } else {
                    self.field_tab_2d(ui)
                }
            }
            Tab::Frf => self.frf_tab(ui),
            Tab::FarField => self.far_tab(ui),
            Tab::Convergence => self.conv_tab(ui),
            Tab::Model => self.model_tab(ui),
            Tab::Help => self.help_tab(ui),
        });
    }
}

/// Field display options shared by the 2D and 3D views.
impl WbmApp {
    pub(crate) fn display_options(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            let old_q = self.quantity;
            egui::ComboBox::from_id_salt("qty").selected_text(self.quantity.name()).show_ui(ui, |ui| {
                for q in Quantity::ALL {
                    ui.selectable_value(&mut self.quantity, q, q.name());
                }
            });
            if self.quantity != old_q {
                self.cmap = self.quantity.default_cmap();
                self.auto_range = true;
            }
            if self.model.incident.is_some() {
                egui::ComboBox::from_id_salt("comp")
                    .selected_text(match self.component {
                        Component::Total => "total field",
                        Component::Scattered => "scattered field",
                        Component::Incident => "incident field",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.component, Component::Total, "total field");
                        ui.selectable_value(&mut self.component, Component::Scattered, "scattered field");
                        ui.selectable_value(&mut self.component, Component::Incident, "incident field");
                    });
            }
            egui::ComboBox::from_id_salt("cmap").selected_text(self.cmap.name()).show_ui(ui, |ui| {
                for c in Colormap::ALL {
                    ui.selectable_value(&mut self.cmap, c, c.name());
                }
            });
            if self.quantity == Quantity::Real {
                ui.checkbox(&mut self.animate, "animate");
            }
            ui.checkbox(&mut self.auto_range, "auto range");
            if !self.auto_range {
                let span = (self.range.1 - self.range.0).abs().max(1e-12);
                ui.add(egui::DragValue::new(&mut self.range.0).speed(span * 0.01).prefix("min "));
                ui.add(egui::DragValue::new(&mut self.range.1).speed(span * 0.01).prefix("max "));
            }
        });
    }
}

impl WbmApp {
    /// Drives the UI through every example and tab (used for automated smoke testing).
    fn selftest_step(&mut self, ctx: &egui::Context) {
        let Some((ex, stage, frames)) = self.selftest else { return };
        ctx.request_repaint();
        let idle = !self.solving && !self.field_busy && !self.sweep.running && !self.conv.running;
        let frames = frames + 1;
        let tabs = [Tab::Field, Tab::Frf, Tab::FarField, Tab::Convergence, Tab::Model, Tab::Help];
        let mut next = (ex, stage, frames);
        if stage == 0 {
            if frames == 1 {
                println!("selftest: example {} – {}", ex, self.examples[ex].title);
                self.example_idx = Some(ex);
                let m = (self.examples[ex].build)();
                self.load_model(m, true);
                self.tab = Tab::Field;
            } else if idle && self.sol.is_some() && frames > 5 {
                self.quantity = Quantity::Spl;
                self.show_errors = true;
                self.show_intensity = true;
                next = (ex, 1, 0);
            } else if self.error.is_some() || self.prep_error.is_some() {
                println!("selftest: ERROR {:?} {:?}", self.error, self.prep_error);
                next = (ex, 1, 0);
            }
        } else if stage <= tabs.len() {
            let tab = tabs[stage - 1];
            if frames == 1 {
                self.tab = tab;
                if tab == Tab::Frf && !self.model.probes.is_empty() {
                    self.sweep.steps = 6;
                    self.start_sweep();
                }
                if tab == Tab::Field {
                    self.animate = true;
                    self.quantity = Quantity::Real;
                }
            }
            if frames > 4 && idle {
                println!("selftest:   tab {} ok", stage);
                next = (ex, stage + 1, 0);
            }
        } else {
            self.animate = false;
            if ex + 1 < self.examples.len() {
                next = (ex + 1, 0, 0);
            } else {
                println!("selftest: done");
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
        self.selftest = Some(next);
    }
}
