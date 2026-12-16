//! Frequency response, far field, convergence, model and help tabs.

use super::{Tab, WbmApp, jobs};
use eframe::egui::{self, Color32, RichText};
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints, Points, VLine};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use wbm::model::{Model, SubKind};

const PALETTE: [Color32; 6] = [
    Color32::from_rgb(90, 160, 255),
    Color32::from_rgb(255, 140, 60),
    Color32::from_rgb(110, 210, 110),
    Color32::from_rgb(230, 90, 160),
    Color32::from_rgb(200, 200, 80),
    Color32::from_rgb(150, 120, 255),
];

impl WbmApp {
    pub(crate) fn frf_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("from");
            ui.add(egui::DragValue::new(&mut self.sweep.fmin).speed(1.0).range(1.0..=1e5).suffix(" Hz"));
            ui.label("to");
            ui.add(egui::DragValue::new(&mut self.sweep.fmax).speed(1.0).range(1.0..=1e5).suffix(" Hz"));
            ui.label("steps");
            ui.add(egui::DragValue::new(&mut self.sweep.steps).range(2..=2000));
            let can = self.prep.is_some() && !self.sweep.running && !self.model.probes.is_empty();
            if ui.add_enabled(can, egui::Button::new(RichText::new("▶ Run sweep").strong())).clicked() {
                self.start_sweep();
            }
            if self.sweep.running && ui.button("Cancel").clicked() {
                self.sweep.cancel.store(true, Ordering::Relaxed);
            }
            ui.separator();
            ui.selectable_value(&mut self.sweep.show, 0, "SPL [dB]");
            ui.selectable_value(&mut self.sweep.show, 1, "|p| [Pa]");
            ui.selectable_value(&mut self.sweep.show, 2, "phase [rad]");
        });
        if self.model.probes.is_empty() {
            ui.label(
                "No probes defined: right-click in the 2D field view (or edit the model JSON) to add response points.",
            );
        }
        if self.sweep.running {
            let frac = self.sweep.data.len() as f32 / self.sweep.steps.max(1) as f32;
            ui.add(egui::ProgressBar::new(frac).show_percentage());
        }
        if let Some(e) = &self.sweep.err {
            ui.colored_label(Color32::from_rgb(255, 120, 100), e);
        }
        ui.label(
            RichText::new("Each frequency is an independent wave based model (system matrices are frequency dependent). Click in the plot to analyse that frequency.")
                .weak(),
        );
        let mut data = self.sweep.data.clone();
        data.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let nprobe = self.model.probes.len();
        let show = self.sweep.show;
        let val = |p: num_complex::Complex64| match show {
            0 => wbm::solver::spl(p),
            1 => p.norm(),
            _ => p.arg(),
        };
        let freq = self.freq;
        let resp = Plot::new("frf")
            .legend(Legend::default())
            .x_axis_label("frequency [Hz]")
            .y_axis_label(match show {
                0 => "SPL [dB re 20 µPa]",
                1 => "|p| [Pa]",
                _ => "phase [rad]",
            })
            .show(ui, |pu| {
                for pi in 0..nprobe {
                    let pts: PlotPoints = data
                        .iter()
                        .filter_map(|(f, w, _)| w.get(pi).copied().flatten().map(|p| [*f, val(p)]))
                        .collect();
                    pu.line(Line::new(format!("P{pi} WBM"), pts).color(PALETTE[pi % 6]).width(2.0));
                    let ex: Vec<[f64; 2]> = data
                        .iter()
                        .filter_map(|(f, _, e)| e.get(pi).copied().flatten().map(|p| [*f, val(p)]))
                        .collect();
                    if !ex.is_empty() {
                        pu.line(
                            Line::new(format!("P{pi} exact"), ex)
                                .color(Color32::WHITE)
                                .style(LineStyle::dashed_loose())
                                .width(1.2),
                        );
                    }
                }
                pu.vline(VLine::new("current", freq).color(Color32::from_white_alpha(100)));
                pu.pointer_coordinate()
            });
        if resp.response.clicked()
            && let Some(p) = resp.inner
        {
            self.freq = p.x.max(1.0);
            self.request_solve();
        }
    }

    pub(crate) fn start_sweep(&mut self) {
        let Some(prep) = self.prep.clone() else { return };
        self.sweep.cancel.store(true, Ordering::Relaxed);
        self.sweep.cancel = Arc::new(AtomicBool::new(false));
        self.sweep.generation += 1;
        self.sweep.data.clear();
        self.sweep.err = None;
        self.sweep.running = true;
        let n = self.sweep.steps.max(2);
        let freqs: Vec<f64> =
            (0..n).map(|i| self.sweep.fmin + (self.sweep.fmax - self.sweep.fmin) * i as f64 / (n - 1) as f64).collect();
        jobs::spawn_sweep(
            self.tx.clone(),
            self.ctx.clone(),
            self.sweep.generation,
            prep,
            self.settings(),
            freqs,
            self.sweep.cancel.clone(),
        );
    }

    pub(crate) fn far_tab(&mut self, ui: &mut egui::Ui) {
        if self.far.is_empty() {
            ui.label("The far-field pattern is available for problems with an unbounded subdomain (scattering and radiation problems).");
            return;
        }
        let scattering = self.model.incident.is_some();
        ui.horizontal(|ui| {
            ui.selectable_value(
                &mut self.far_db,
                true,
                if scattering { "scattering cross-section [dB]" } else { "far-field level [dB]" },
            );
            ui.selectable_value(&mut self.far_db, false, "|F| (linear)");
        });
        ui.label(
            RichText::new(
                "Pattern of the scattered/radiated field p ≈ F(θ) e^{−jkr}/√r (2D) or F e^{−jkr}/r (3D), computed from the outgoing wave function contributions of the unbounded subdomain. Dashed: exact solution.",
            )
            .weak(),
        );
        let Some(sol) = self.sol.clone() else { return };
        let is3d = sol.prep.is_3d();
        let amp2 = self.model.incident.as_ref().map(|p| p.amp.norm_sqr()).unwrap_or(1.0);
        let conv = |f: num_complex::Complex64| -> f64 {
            if self.far_db {
                if scattering {
                    let factor = if is3d { 4.0 * std::f64::consts::PI } else { 2.0 * std::f64::consts::PI };
                    10.0 * (factor * f.norm_sqr() / amp2).max(1e-30).log10()
                } else {
                    20.0 * f.norm().max(1e-30).log10()
                }
            } else {
                f.norm()
            }
        };
        let cuts = self.far.clone();
        let mut vmax = f64::MIN;
        for c in &cuts {
            for f in &c.wbm {
                vmax = vmax.max(conv(*f));
            }
        }
        let floor = if self.far_db { vmax - 40.0 } else { 0.0 };
        let span = (vmax - floor).max(1e-30);
        let ncols = cuts.len();
        ui.columns(ncols, |cols| {
            for (ci, cut) in cuts.iter().enumerate() {
                let ui = &mut cols[ci];
                ui.label(RichText::new(&cut.name).strong());
                let to_xy = |t: f64, v: f64| {
                    let r = ((v - floor) / span).max(0.0);
                    [r * t.cos(), r * t.sin()]
                };
                Plot::new(format!("far{ci}"))
                    .data_aspect(1.0)
                    .legend(Legend::default())
                    .show_axes(false)
                    .show_grid(false)
                    .show(ui, |pu| {
                        for ring in 1..=4 {
                            let r = ring as f64 / 4.0;
                            let pts: Vec<[f64; 2]> = (0..=120)
                                .map(|i| {
                                    let t = 2.0 * std::f64::consts::PI * i as f64 / 120.0;
                                    [r * t.cos(), r * t.sin()]
                                })
                                .collect();
                            let lab = floor + span * r;
                            pu.line(
                                Line::new(format!("{lab:.1}"), pts).color(Color32::from_white_alpha(40)).width(1.0),
                            );
                        }
                        for a in 0..12 {
                            let t = a as f64 * std::f64::consts::PI / 6.0;
                            pu.line(
                                Line::new("", vec![[0.0, 0.0], [t.cos(), t.sin()]])
                                    .color(Color32::from_white_alpha(25)),
                            );
                        }
                        let w: Vec<[f64; 2]> =
                            cut.angles.iter().zip(&cut.wbm).map(|(t, f)| to_xy(*t, conv(*f))).collect();
                        pu.line(Line::new("WBM", w).color(PALETTE[0]).width(2.0));
                        if let Some(ex) = &cut.exact {
                            let e: Vec<[f64; 2]> =
                                cut.angles.iter().zip(ex).map(|(t, f)| to_xy(*t, conv(*f))).collect();
                            pu.line(
                                Line::new("exact", e).color(Color32::WHITE).style(LineStyle::dashed_loose()).width(1.2),
                            );
                        }
                    });
            }
        });
        ui.label(format!(
            "outer ring: {:.1} {}, rings every {:.1}",
            vmax,
            if self.far_db { "dB" } else { "" },
            span / 4.0
        ));
    }

    pub(crate) fn conv_tab(&mut self, ui: &mut egui::Ui) {
        ui.label(
            RichText::new(
                "Convergence study at the current frequency: the model is solved for increasing truncation factors N (Pluymers 2006, §4.3.3). \
                 For problems with an exact solution the relative L2 pressure error is shown; otherwise the mean normalised residual of \
                 the boundary and interface conditions and the probe pressure.",
            )
            .weak(),
        );
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    self.prep.is_some() && !self.conv.running,
                    egui::Button::new(RichText::new("▶ Run convergence study").strong()),
                )
                .clicked()
            {
                let Some(prep) = self.prep.clone() else { return };
                self.conv.cancel.store(true, Ordering::Relaxed);
                self.conv.cancel = Arc::new(AtomicBool::new(false));
                self.conv.generation += 1;
                self.conv.rows.clear();
                self.conv.err = None;
                self.conv.running = true;
                let ns = vec![0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0];
                jobs::spawn_convergence(
                    self.tx.clone(),
                    self.ctx.clone(),
                    self.conv.generation,
                    prep,
                    self.settings(),
                    ns,
                    self.conv.cancel.clone(),
                );
            }
            if self.conv.running {
                if ui.button("Cancel").clicked() {
                    self.conv.cancel.store(true, Ordering::Relaxed);
                }
                ui.spinner();
            }
        });
        if let Some(e) = &self.conv.err {
            ui.colored_label(Color32::from_rgb(255, 120, 100), e);
        }
        let rows = self.conv.rows.clone();
        egui::Grid::new("convtable").striped(true).show(ui, |ui| {
            for h in ["N", "dofs", "time [ms]", "error vs exact", "boundary residual", "|p| at P0"] {
                ui.label(RichText::new(h).strong());
            }
            ui.end_row();
            for r in &rows {
                ui.label(format!("{:.2}", r.n));
                ui.label(format!("{}", r.dofs));
                ui.label(format!("{:.1}", r.time * 1e3));
                ui.label(r.err_exact.map(|e| format!("{e:.2e}")).unwrap_or("–".into()));
                ui.label(format!("{:.2e}", r.bres));
                ui.label(r.probe.map(|p| format!("{:.5e}", p.norm())).unwrap_or("–".into()));
                ui.end_row();
            }
        });
        Plot::new("conv")
            .legend(Legend::default())
            .x_axis_label("number of wave functions (dofs)")
            .y_axis_label("log10(error)")
            .show(ui, |pu| {
                let b: Vec<[f64; 2]> = rows.iter().map(|r| [r.dofs as f64, r.bres.max(1e-300).log10()]).collect();
                pu.line(Line::new("boundary residual", b.clone()).color(PALETTE[1]).width(2.0));
                pu.points(Points::new("", b).color(PALETTE[1]).radius(3.0));
                let e: Vec<[f64; 2]> =
                    rows.iter().filter_map(|r| r.err_exact.map(|e| [r.dofs as f64, e.max(1e-300).log10()])).collect();
                if !e.is_empty() {
                    pu.line(Line::new("error vs exact", e.clone()).color(PALETTE[0]).width(2.0));
                    pu.points(Points::new("", e).color(PALETTE[0]).radius(3.0));
                }
                if let Some(last) = rows.last().and_then(|r| r.probe) {
                    let p: Vec<[f64; 2]> = rows
                        .iter()
                        .take(rows.len().saturating_sub(1))
                        .filter_map(|r| {
                            r.probe.map(|p| {
                                [r.dofs as f64, ((p - last).norm() / last.norm().max(1e-300)).max(1e-300).log10()]
                            })
                        })
                        .collect();
                    pu.line(
                        Line::new("P0 change vs finest", p)
                            .color(PALETTE[2])
                            .width(1.5)
                            .style(LineStyle::dashed_dense()),
                    );
                }
            });
    }

    pub(crate) fn model_tab(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading(&self.model.name);
            ui.label(&self.model.description);
            ui.add_space(6.0);
            if let Some(prep) = self.prep.clone() {
                ui.label(RichText::new("Partitioning").strong());
                egui::Grid::new("subs").striped(true).show(ui, |ui| {
                    for h in ["#", "type", "bounding box / truncation boundary", "faces", "feature h [m]", "wave functions"] {
                        ui.label(RichText::new(h).strong());
                    }
                    ui.end_row();
                    for (i, s) in prep.subs.iter().enumerate() {
                        ui.label(format!("{i}"));
                        match &s.kind {
                            SubKind::Bounded { bbox } => {
                                ui.label("bounded, convex");
                                let z = bbox.size();
                                ui.label(if prep.is_3d() { format!("{:.3} × {:.3} × {:.3} m", z.x, z.y, z.z) } else { format!("{:.3} × {:.3} m", z.x, z.y) });
                                ui.label(format!("{}", self.model.subdomains[i].faces.len()));
                            }
                            SubKind::Exterior { radius, half, group, .. } => {
                                ui.label(if half.is_some() { format!("semi-unbounded (level group {group})") } else { format!("unbounded (level group {group})") });
                                ui.label(format!("{} R = {:.3} m", if prep.is_3d() { if half.is_some() { "hemisphere" } else { "sphere" } } else if half.is_some() { "half circle" } else { "circle" }, radius));
                                ui.label("–");
                            }
                            SubKind::Fe => {
                                ui.label("finite elements");
                                let m = prep.fe.as_ref().unwrap();
                                ui.label(format!("{} × {} × {} core voxels, {} shell layers", m.n[0], m.n[1], m.n[2], m.layers));
                                ui.label(format!("{} elements", m.elems.len()));
                            }
                        }
                        ui.label(if s.feature.is_finite() { format!("{:.3}", s.feature) } else { "–".into() });
                        let n = self.sol.as_ref().and_then(|sol| {
                            sol.sets.get(i).map(|w| match w {
                                wbm::wavefun::WaveSet::Fe { nodes } => format!("{nodes} nodal dofs ({})", w.kind_name()),
                                _ => format!("{} ({})", w.len(), w.kind_name()),
                            })
                        });
                        ui.label(n.unwrap_or("–".into()));
                        ui.end_row();
                    }
                });
                ui.add_space(6.0);
                ui.label(RichText::new("Boundary conditions").strong());
                let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
                for f in &prep.faces {
                    *counts.entry(f.bc.label()).or_default() += 1;
                }
                for (k, v) in counts {
                    ui.label(format!("• {k}: {v} face(s)"));
                }
                ui.label(RichText::new("Colours: black = rigid, orange = velocity, green = impedance, magenta = pressure, thin white = subdomain interfaces.").weak());
                if let Some(mesh) = prep.fe.clone() {
                    ui.add_space(8.0);
                    ui.separator();
                    ui.label(RichText::new("Hybrid FE–WB region").strong());
                    ui.label(format!(
                        "{} nodes, {} hexahedra ({} × {} × {} core cells, {} shell layers), {} solid voxels, {} obstacle faces",
                        mesh.n_nodes(),
                        mesh.elems.len(),
                        mesh.n[0],
                        mesh.n[1],
                        mesh.n[2],
                        mesh.layers,
                        mesh.n_solid_voxels,
                        mesh.bfaces.len()
                    ));
                    let mut remesh = false;
                    if let Some(spec) = &mut self.model.fe {
                        ui.horizontal(|ui| {
                            ui.label("element size h");
                            ui.add(egui::DragValue::new(&mut spec.h).speed(0.001).range(0.005..=0.5).suffix(" m"));
                            ui.label("shell layers");
                            ui.add(egui::DragValue::new(&mut spec.layers).range(1..=20));
                            if ui.button("Remesh").clicked() {
                                remesh = true;
                            }
                        });
                        let c = self.model.fluid.c;
                        ui.label(RichText::new(format!("≈ {:.0} Hz for 8 linear elements per wavelength", c / (8.0 * spec.h))).weak());
                        ui.add_space(4.0);
                        ui.label(RichText::new("Patch boundary conditions").strong());
                        egui::Grid::new("patches").striped(true).show(ui, |ui| {
                            for h in ["patch", "faces", "type", "|value|", "phase [°]"] {
                                ui.label(RichText::new(h).strong());
                            }
                            ui.end_row();
                            for (pi, name) in mesh.patch_names.iter().enumerate() {
                                let nfaces = mesh.bfaces.iter().filter(|f| f.patch == pi).count();
                                let idx = match spec.patches.iter().position(|q| &q.name == name) {
                                    Some(i) => i,
                                    None => {
                                        spec.patches.push(wbm::fe::PatchBc { name: name.clone(), bc: wbm::model::Bc::Rigid, vel: None });
                                        spec.patches.len() - 1
                                    }
                                };
                                let bc = &mut spec.patches[idx].bc;
                                ui.label(name);
                                ui.label(format!("{nfaces}"));
                                let kind = match bc {
                                    wbm::model::Bc::Velocity { .. } => 1,
                                    wbm::model::Bc::Impedance { .. } => 2,
                                    wbm::model::Bc::Absorbing => 3,
                                    _ => 0,
                                };
                                let mut k = kind;
                                egui::ComboBox::from_id_salt(("pbc", pi))
                                    .selected_text(["rigid", "velocity [mm/s]", "impedance [ρc]", "absorbing (ρc)"][k])
                                    .show_ui(ui, |ui| {
                                        for (i, n) in ["rigid", "velocity [mm/s]", "impedance [ρc]", "absorbing (ρc)"].iter().enumerate() {
                                            ui.selectable_value(&mut k, i, *n);
                                        }
                                    });
                                let zc = self.model.fluid.rho * self.model.fluid.c;
                                if k != kind {
                                    *bc = match k {
                                        1 => wbm::model::Bc::Velocity { vn: num_complex::Complex64::new(1e-3, 0.0) },
                                        2 => wbm::model::Bc::Impedance { z: num_complex::Complex64::new(2.0 * zc, 0.0) },
                                        3 => wbm::model::Bc::Absorbing,
                                        _ => wbm::model::Bc::Rigid,
                                    };
                                }
                                match bc {
                                    wbm::model::Bc::Velocity { vn } => {
                                        let (mut mag, mut ph) = (vn.norm() * 1e3, vn.arg().to_degrees());
                                        let a = ui.add(egui::DragValue::new(&mut mag).speed(0.01).range(0.0..=1e4)).changed();
                                        let b = ui.add(egui::DragValue::new(&mut ph).speed(1.0).range(-180.0..=180.0)).changed();
                                        if a || b {
                                            *vn = num_complex::Complex64::from_polar(mag * 1e-3, ph.to_radians());
                                        }
                                    }
                                    wbm::model::Bc::Impedance { z } => {
                                        let (mut mag, mut ph) = (z.norm() / zc, z.arg().to_degrees());
                                        let a = ui.add(egui::DragValue::new(&mut mag).speed(0.01).range(0.001..=1e4)).changed();
                                        let b = ui.add(egui::DragValue::new(&mut ph).speed(1.0).range(-90.0..=90.0)).changed();
                                        if a || b {
                                            *z = num_complex::Complex64::from_polar(mag * zc, ph.to_radians());
                                        }
                                    }
                                    _ => {
                                        ui.label("");
                                        ui.label("");
                                    }
                                }
                                ui.end_row();
                            }
                        });
                    }
                    ui.horizontal(|ui| {
                        if ui.button("Apply boundary conditions & solve").clicked() {
                            remesh = true;
                        }
                        ui.label(RichText::new("3D view: tick \"colour by boundary condition\" to inspect the patches").weak());
                    });
                    if remesh {
                        self.json_text = serde_json::to_string_pretty(&self.model).unwrap_or_default();
                        self.rebuild_prep();
                        self.request_solve();
                    }
                }
            }
            ui.add_space(8.0);
            ui.separator();
            ui.label(RichText::new("Model definition (JSON)").strong());
            ui.label(
                RichText::new(
                    "Edit the model and press Apply. Faces: Segment{a,b} / Arc{c,r,t0,t1} (2D), Polygon{verts} / SpherePatch / SectorWall / Sphere (3D). \
                     BCs: Rigid, Velocity{vn:[re,im]}, Impedance{z}, Absorbing, Pressure{p}, Interface (matched automatically). Complex numbers are [re, im].",
                )
                .weak(),
            );
            ui.horizontal(|ui| {
                if ui.button("Apply JSON").clicked() {
                    match serde_json::from_str::<Model>(&self.json_text) {
                        Ok(m) => {
                            self.example_idx = None;
                            let txt = self.json_text.clone();
                            self.load_model(m, false);
                            self.json_text = txt;
                            self.json_status = "applied".into();
                        }
                        Err(e) => self.json_status = format!("JSON error: {e}"),
                    }
                }
                if ui.button("Revert").clicked() {
                    self.json_text = serde_json::to_string_pretty(&self.model).unwrap_or_default();
                    self.json_status.clear();
                }
                ui.label(&self.json_status);
            });
            ui.add(egui::TextEdit::multiline(&mut self.json_text).code_editor().desired_rows(30).desired_width(f32::INFINITY));
        });
    }

    pub(crate) fn help_tab(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("The wave based method");
            let p = |ui: &mut egui::Ui, s: &str| {
                ui.label(s);
                ui.add_space(4.0);
            };
            p(ui, "This application implements the wave based method (WBM) for steady-state acoustics following B. Pluymers, \
                   \"Wave based modelling methods for steady-state vibro-acoustics\" (PhD thesis, KU Leuven, 2006). \
                   The WBM is an indirect Trefftz method: the pressure in every subdomain is expanded in wave functions that satisfy \
                   the Helmholtz equation exactly, so approximation errors only occur on the boundaries and interfaces.");
            ui.label(RichText::new("Modelling steps (Pluymers 2006, §3.2)").strong());
            p(ui, "1. Partition the fluid into convex subdomains (a sufficient condition for convergence). Unbounded problems first \
                   introduce a circular (2D) or spherical (3D) truncation boundary; the region outside it is one unbounded subdomain.");
            p(ui, "2. Select wave functions. Bounded subdomains use the r/s(/t)-sets  cos(k_x x) e^{−j k_y y}, e^{−j k_x x} cos(k_y y), … with \
                   k_x = w₁π/L_x etc. derived from the bounding box and the remaining component from k² = Σ k_i². Evanescent functions are \
                   scaled so that they never exceed 1. The unbounded subdomain uses H_n^(2)(kr)/H_n^(2)(kR)·{cos, sin}(nθ) in 2D and \
                   h_n^(2)(kr)/h_n^(2)(kR)·P_n^m(cosθ){cos, sin}(mφ) in 3D, which satisfy the Sommerfeld radiation condition.");
            p(ui, "3. Enforce boundary conditions (velocity, impedance, pressure) and the subdomain coupling in a Galerkin weighted residual \
                   sense. Subdomains are coupled with the impedance (Robin) continuity conditions of chapter 5, which avoid singular \
                   subdomain problems at their eigenfrequencies. Sources and incident plane waves enter as particular solutions.");
            p(ui, "4. Solve the small, dense, complex system A p_w = b for the wave function contributions.");
            p(ui, "5. Post-process: pressures, velocities (j/ρω ∇p), intensities and far-field patterns follow analytically from the expansions.");
            ui.label(RichText::new("Truncation").strong());
            p(ui, "Wave functions with wave numbers up to N·k are retained (frequency dependent rule, Pluymers 2006, §4.2.2). As noted by Pluymers (2006), \
                   this gives too few functions at low frequencies; the geometric factor additionally resolves the smallest openings and \
                   excited faces of each subdomain (truncation wave number ≥ f_geo·π/h). Use the Convergence tab to check accuracy.");
            ui.label(RichText::new("Conventions").strong());
            p(ui, "Time dependence e^{+jωt}. Velocity BCs give the wall velocity into the fluid; impedance Z = p / v_n with v_n into the wall. \
                   SPL is computed from the RMS pressure re 20 µPa. 2D sources are line sources; 3D sources are monopoles.");
            ui.label(RichText::new("Using the application").strong());
            p(ui, "Pick an example on the left, change frequency, truncation or incidence angle (auto-solve recomputes immediately). In the \
                   field view drag to pan, scroll to zoom, double-click to reset, right-click to add probes. The frequency response tab sweeps \
                   the probes; the far-field tab shows directivity / scattering cross-sections; the model tab shows the partitioning and lets \
                   you edit the model as JSON (File → Save/Open). The command line tool `wbm-cli` offers the same solver headlessly.");
            if ui.button("Back to the field view").clicked() {
                self.tab = Tab::Field;
            }
        });
    }
}
