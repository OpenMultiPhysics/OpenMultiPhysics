//! Run Setup editor: study type, time/frequency/DC sweep, multi-rate stepping, circuit,
//! chemistry, checkpoint/restart, Chrono solver, and global physics settings.

use super::super::{numfield, theme, worker_status};
use super::expr_editor::{
    abs_tol_tag, display_affine, num_edit, num_edit_aff, num_edit_range, num_with_unit, shown_unit, unit_selector,
    vec3_with_unit,
};
use super::label_info;
use eframe::egui::{self, RichText};
use omp::library;
use omp::model::{Integrator, Project, StudyKind};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

type UnitMap = BTreeMap<String, String>;

/// Caches `Path::is_file()` checks for restart checkpoint files (1 s TTL) so disk stat
/// syscalls are not issued on every frame.
fn restart_file_exists_cached(path: &str, force_refresh: bool) -> bool {
    static CACHE: OnceLock<Mutex<HashMap<String, (Instant, bool)>>> = OnceLock::new();
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return true;
    }
    let now = Instant::now();
    let map_lock = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut map) = map_lock.lock() {
        if !force_refresh
            && let Some((ts, exists)) = map.get(trimmed)
            && now.duration_since(*ts) < Duration::from_secs(1)
        {
            return *exists;
        }
        let exists = std::path::Path::new(trimmed).is_file();
        if map.len() > 64 {
            map.clear();
        }
        map.insert(trimmed.to_string(), (now, exists));
        return exists;
    }
    std::path::Path::new(trimmed).is_file()
}

/// Reads the display unit stored under `key` in the run setup (empty = default).
fn unit_get(units: &UnitMap, key: &str) -> String {
    units.get(key).cloned().unwrap_or_default()
}

/// Stores a changed display unit (removing the entry for the default); true when it changed.
fn unit_put(units: &mut UnitMap, key: &str, disp: String, before: &str) -> bool {
    if disp == before {
        return false;
    }
    if disp.is_empty() {
        units.remove(key);
    } else {
        units.insert(key.to_string(), disp);
    }
    true
}

/// Run-setup number input with unit dropdown; true when the value or the unit changed.
fn run_num(ui: &mut egui::Ui, units: &mut UnitMap, key: &str, v: &mut f64, base: &str) -> bool {
    let mut d = unit_get(units, key);
    let before = d.clone();
    let mut c = num_with_unit(ui, format!("rs_u_{key}"), v, base, &mut d).changed();
    c |= unit_put(units, key, d, &before);
    c
}

/// Run-setup time-step input (at least `min`, or 0 = automatic when `allow_zero`; checked on lost focus) with a time-unit dropdown.
fn run_step(ui: &mut egui::Ui, units: &mut UnitMap, key: &str, v: &mut f64, allow_zero: bool, min: f64) -> bool {
    let mut d = unit_get(units, key);
    let before = d.clone();
    let (a, b) = display_affine("s", &d);
    let u = shown_unit("s", &d);
    let mut c = numfield::checked_aff_unit(ui, v, a, b, min, min, f64::INFINITY, allow_zero, &u).changed();
    unit_selector(ui, format!("rs_u_{key}"), "s", &mut d);
    c |= unit_put(units, key, d, &before);
    c
}

/// Frequency range and number / spacing of the frequencies of the study sweep (two grid rows).
fn sweep_rows(ui: &mut egui::Ui, st: &mut omp::model::Study, label: &str) -> bool {
    let mut changed = false;
    label_info(ui, label, omp::docs::study_help("f_range"));
    ui.horizontal_wrapped(|ui| {
        let mut d = unit_get(&st.units, "f_range");
        let before = d.clone();
        let (a, b) = display_affine("Hz", &d);
        changed |= num_edit_aff(ui, &mut st.f_min, a, b).changed();
        ui.label("…");
        changed |= num_edit_aff(ui, &mut st.f_max, a, b).changed();
        unit_selector(ui, "rs_u_f_range", "Hz", &mut d);
        changed |= unit_put(&mut st.units, "f_range", d, &before);
    });
    ui.end_row();
    label_info(ui, "Frequencies", omp::docs::study_help("n_freq"));
    ui.horizontal_wrapped(|ui| {
        changed |= numfield::bounded_drag(ui, &mut st.n_freq, 1.0, 5000.0, |dv| dv).changed();
        changed |= ui.selectable_value(&mut st.freq_log, false, "linear").changed();
        changed |= ui.selectable_value(&mut st.freq_log, true, "logarithmic").changed();
    });
    ui.end_row();
    changed
}

pub fn run_setup_with_status(ui: &mut egui::Ui, project: &mut Project, completed_cases: &BTreeSet<usize>) -> bool {
    let mut changed = false;
    let scope = omp::scope::RunScope::of(project);
    if scope.has_study() && !scope.allows(project.study.kind) {
        if let Some(k) = scope.study_kinds().first() {
            project.study.kind = *k;
            changed = true;
        }
    }
    let mc_status = if !scope.mech {
        String::new()
    } else if !omp::chrono::multicore_available() {
        "this build has no Chrono::Multicore: standard ChSystem (OpenMP-parallel FEA and collision)".to_string()
    } else if omp::assemble::use_multicore(project) {
        "this model runs on ChSystemMulticore (parallel collision detection and solver)".to_string()
    } else {
        match omp::assemble::multicore_compatible(project) {
            Ok(n) => format!(
                "standard ChSystem ({n} colliding bodies; Auto uses Chrono::Multicore from {})",
                omp::assemble::MULTICORE_AUTO_BODIES
            ),
            Err(e) => format!("standard ChSystem: {e}"),
        }
    };
    let min_dt = omp::scope::min_dt_for(project);
    let pardiso_advice = omp::model::LinearSolver::pardiso_advice(project);
    let sweep_comps: Vec<(String, String, Vec<String>)> = project
        .components
        .iter()
        .map(|c| {
            let attrs: Vec<String> = library::def(&c.kind)
                .map(|d| {
                    d.params
                        .iter()
                        .filter(|p| matches!(p.kind, library::ParamKind::Num(_) | library::ParamKind::Func(_, _)))
                        .map(|p| p.key.to_string())
                        .collect()
                })
                .unwrap_or_default();
            (c.name.clone(), c.kind.clone(), attrs)
        })
        .collect();
    let has_cfd = project.components.iter().any(|c| omp::cfd::is_cfd(&c.kind) || omp::sph::is_sph(&c.kind));
    let has_thermal = scope.thermal;
    let has_gas = scope.gas;
    let has_hyd = project.components.iter().any(|c| omp::hyd::is_hyd(&c.kind));
    let has_refrig = project.components.iter().any(|c| omp::refrig::is_refrig(&c.kind));
    let has_mag = scope.magnetic;
    let has_control = project.components.iter().any(|c| omp::control::is_control(&c.kind));
    let has_mech = project.components.iter().any(|c| {
        let k = c.kind.as_str();
        !omp::circuit::is_circuit(k)
            && !library::is_kind_family(k, "mag")
            && !omp::thermal_net::is_thermal(k)
            && !omp::gas::is_gas(k)
            && !omp::cfd::is_cfd(k)
            && !omp::sph::is_sph(k)
            && !omp::hyd::is_hyd(k)
            && !omp::refrig::is_refrig(k)
            && !omp::control::is_control(k)
            && !omp::chem::is_chem(k)
            && !omp::wbm_link::is_wbm(k)
            && !omp::wbm_link::is_acoustic(k)
            && !omp::electrochem::comps::is_echem(k)
            && !omp::mhd::comps::is_mhd(k)
            && !omp::pde::rf_topopt_comps::is_rf_topopt(k)
            && !omp::topopt::comps::is_topopt_comp(k)
            && !omp::soft::cavity_link::is_soft(k)
    });
    let (cases_setup, st) = (&mut project.cases, &mut project.study);
    ui.heading("Run Setup");
    ui.label(RichText::new("Analysis type, solver and physics settings shared by all cases. Only the settings of the physics placed on the model map are shown.").weak());
    ui.add_space(6.0);
    if scope.empty {
        ui.label(
            RichText::new("The model map is empty: place components to see the settings that apply to them.").weak(),
        );
        return changed;
    }
    let families: Vec<&str> = [
        (scope.mech, "mechanics"),
        (scope.circuit, "electrical circuit"),
        (scope.magnetic, "magnetics"),
        (scope.thermal, "heat network"),
        (scope.gas, "gas dynamics"),
        (scope.wbm, "acoustics"),
        (scope.chem, "chemistry"),
    ]
    .into_iter()
    .filter_map(|(on, n)| on.then_some(n))
    .collect();
    egui::ScrollArea::vertical().id_salt("runsetup_scroll").show(ui, |ui| {
        ui.label(RichText::new(format!("Model physics: {}", families.join(", "))).small().weak());
        ui.add_space(4.0);
        if cases_setup.cases.len() > 1 {
            let dark = ui.visuals().dark_mode;
            let total = cases_setup.cases.len();
            let active_n = cases_setup.cases.iter().filter(|c| c.active).count();
            let any_completed = (0..total).any(|i| completed_cases.contains(&i));
            egui::Frame::new()
                .fill(ui.visuals().faint_bg_color)
                .stroke(ui.visuals().widgets.noninteractive.bg_stroke)
                .corner_radius(theme::R_MD)
                .inner_margin(egui::Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Cases to run").strong());
                        ui.label(RichText::new(format!("({active_n}/{total} active)")).small().weak());
                        ui.add_space(6.0);
                        if ui
                            .small_button("All")
                            .on_hover_text("Enable all cases for the next run")
                            .clicked()
                        {
                            for c in &mut cases_setup.cases {
                                if !c.active {
                                    c.active = true;
                                    changed = true;
                                }
                            }
                        }
                        if any_completed
                            && ui
                                .small_button("Only uncomputed")
                                .on_hover_text("Disable cases that already have unmodified results so their results are preserved without re-running")
                                .clicked()
                        {
                            for (i, c) in cases_setup.cases.iter_mut().enumerate() {
                                let want = !completed_cases.contains(&i);
                                if c.active != want {
                                    c.active = want;
                                    changed = true;
                                }
                            }
                        }
                    });
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 12.0;
                        ui.spacing_mut().item_spacing.y = 4.0;
                        for (i, c) in cases_setup.cases.iter_mut().enumerate() {
                            let label = if c.name.trim().is_empty() {
                                format!("Case {}", i + 1)
                            } else {
                                c.name.clone()
                            };
                            let has_res = completed_cases.contains(&i);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                if ui.checkbox(&mut c.active, label).changed() {
                                    changed = true;
                                }
                                if has_res {
                                    egui::Frame::new()
                                        .fill(theme::success_bg(dark))
                                        .corner_radius(theme::R_SM)
                                        .inner_margin(egui::Margin::symmetric(5, 1))
                                        .show(ui, |ui| {
                                            ui.label(RichText::new("has result").small().color(theme::success(dark)))
                                                .on_hover_text("Unmodified result already exists — disable this case to preserve it without re-running");
                                        });
                                }
                            });
                        }
                    });
                });
            ui.add_space(8.0);
        }
        // ------------------------------------------------------------------ study
        if scope.has_study() {
            section(ui, "Study settings", "What is computed: the study type and its time / frequency range or number of modes.", |ui| {
                egui::Grid::new("rs_study").num_columns(2).spacing([12.0, 8.0]).striped(true).show(ui, |ui| {
                    label_info(ui, "Study", omp::docs::study_help("kind"));
                    let combo_w = (ui.available_width() - 8.0).clamp(160.0, 260.0);
                    egui::ComboBox::from_id_salt("study").selected_text(st.kind.name()).width(combo_w).show_ui(ui, |ui| {
                        for k in scope.study_kinds() {
                            changed |= ui.selectable_value(&mut st.kind, k, k.name()).changed();
                        }
                    });
                    ui.end_row();
                    match st.kind {
                        StudyKind::Transient => {
                            for (l, k, v) in [("End time", "t_end", &mut st.t_end), ("Time step", "dt", &mut st.dt), ("Output interval", "out_dt", &mut st.out_dt)] {
                                label_info(ui, l, omp::docs::study_help(k));
                                ui.horizontal_wrapped(|ui| {
                                    changed |= run_step(ui, &mut st.units, k, v, false, min_dt);
                                });
                                ui.end_row();
                            }
                            ui.label("");
                            ui.label(RichText::new(format!("Scientific notation is accepted (1e-6); the smallest time step is {} s.", omp::model::fmt_sci(min_dt))).small().weak());
                            ui.end_row();
                            let dt_macro = st.dt.max(min_dt);
                            let n = (st.t_end / dt_macro).ceil().max(1.0);
                            let sub_mech = st.substeps.mech_dt > 0.0 && st.substeps.mech_dt < dt_macro * (1.0 - 1e-9);
                            let out_eff = if sub_mech {
                                let n_sub = (dt_macro / st.substeps.mech_dt).ceil().clamp(1.0, 10_000.0);
                                st.out_dt.max(dt_macro / n_sub)
                            } else {
                                let every = (st.out_dt / dt_macro).round().max(1.0);
                                every * dt_macro
                            };
                            let n_frames = (st.t_end.max(0.0) / out_eff.max(min_dt) + 1e-9).floor() + 1.0;
                            let summary = if sub_mech && st.out_dt < dt_macro * (1.0 - 1e-9) {
                                format!("{n:.0} macro steps, ≈ {n_frames:.0} output frames (sub-macro via Mechanics/DEM substep)")
                            } else {
                                format!("{n:.0} steps, ≈ {n_frames:.0} output frames")
                            };
                            ui.label("");
                            ui.label(RichText::new(summary).weak());
                            ui.end_row();
                        }
                        StudyKind::Static => {
                            if scope.mech {
                                label_info(ui, "Nonlinear (Newton)", omp::docs::study_help("static_nonlinear"));
                                changed |= ui.checkbox(&mut st.static_nonlinear, "DoStaticNonlinear (else DoStaticLinear)").changed();
                                ui.end_row();
                                label_info(ui, "Continuation", omp::docs::study_help("static_continuation"));
                                egui::ComboBox::from_id_salt("static_continuation").selected_text(st.static_continuation.name()).show_ui(ui, |ui| {
                                    for c in omp::model::StaticContinuation::ALL {
                                        changed |= ui.selectable_value(&mut st.static_continuation, c, c.name()).changed();
                                    }
                                });
                                ui.end_row();
                                if st.static_continuation == omp::model::StaticContinuation::ArcLength {
                                    label_info(ui, "Final load factor", omp::docs::study_help("arc_lambda_end"));
                                    changed |= num_edit(ui, &mut st.arc_lambda_end);
                                    ui.end_row();
                                    label_info(ui, "First load increment", omp::docs::study_help("arc_dlambda"));
                                    changed |= num_edit(ui, &mut st.arc_dlambda);
                                    ui.end_row();
                                    label_info(ui, "Maximum steps", omp::docs::study_help("arc_steps"));
                                    changed |= numfield::bounded_drag(ui, &mut st.arc_steps, 1.0, 10000.0, |dv| dv).changed();
                                    ui.end_row();
                                }
                            }
                            if scope.circuit || scope.thermal {
                                ui.label("");
                                ui.label(RichText::new(match (scope.circuit, scope.thermal) {
                                    (true, true) => "Circuit: DC operating point (capacitors open, inductors shorted); heat network: steady heat balance.",
                                    (true, false) => "Circuit: DC operating point (capacitors open, inductors shorted).",
                                    _ => "Heat network: steady heat balance (without FE coupling).",
                                }).small().weak());
                                ui.end_row();
                            }
                            if scope.sweep(StudyKind::Static) {
                                changed |= sweep_rows(ui, st, "Acoustic frequency range");
                            }
                        }
                        StudyKind::Modal => {
                            label_info(ui, "Number of modes", omp::docs::study_help("n_modes"));
                            changed |= numfield::bounded_drag(ui, &mut st.n_modes, 1.0, 200.0, |dv| dv).changed();
                            ui.end_row();
                            label_info(ui, "Damped modes", omp::docs::study_help("damped_modal"));
                            changed |= ui.checkbox(&mut st.damped_modal, "ChModalSolverDamped (complex modes, damping ratios)").changed();
                            ui.end_row();
                            label_info(ui, "Static pre-load", omp::docs::study_help("modal_preload"));
                            changed |= ui.checkbox(&mut st.modal_preload, "solve static equilibrium first (gravity / loads)").changed();
                            ui.end_row();
                            if scope.sweep(StudyKind::Modal) {
                                changed |= sweep_rows(ui, st, "Acoustic frequency range");
                            }
                        }
                        StudyKind::Buckling => {
                            label_info(ui, "Number of load factors", omp::docs::study_help("n_modes"));
                            changed |= numfield::bounded_drag(ui, &mut st.n_modes, 1.0, 200.0, |dv| dv).changed();
                            ui.end_row();
                        }
                        StudyKind::Frequency => {
                            changed |= sweep_rows(ui, st, "Frequency range");
                            if scope.mech {
                                label_info(ui, "Structural loss factor η", omp::docs::study_help("loss_factor"));
                                ui.horizontal_wrapped(|ui| {
                                    changed |= num_edit(ui, &mut st.loss_factor);
                                    ui.label(RichText::new(format!("(≈ damping ratio {} at resonance)", omp::model::fmt_num(st.loss_factor / 2.0))).weak());
                                });
                                ui.end_row();
                                label_info(ui, "Static pre-load", omp::docs::study_help("modal_preload"));
                                changed |= ui.checkbox(&mut st.modal_preload, "linearize about the static equilibrium (gravity / constant loads)").changed();
                                ui.end_row();
                            }
                        }
                        StudyKind::DcSweep => {
                            let ds = &mut st.dc_sweep;
                            ui.label("Primary component");
                            ui.horizontal_wrapped(|ui| {
                                changed |= ui.add(egui::TextEdit::singleline(&mut ds.primary_comp).desired_width(140.0).hint_text("e.g. Vgs")).changed();
                                egui::ComboBox::from_id_salt("dc_pri_comp")
                                    .selected_text("Pick…")
                                    .width(86.0)
                                    .show_ui(ui, |ui| {
                                        for (name, kind, _) in &sweep_comps {
                                            if library::is_kind_family(kind, "circuit") && ui.selectable_label(ds.primary_comp == *name, name).clicked() {
                                                ds.primary_comp = name.clone();
                                                changed = true;
                                            }
                                        }
                                    });
                            });
                            ui.end_row();
                            ui.label("Primary attribute");
                            ui.horizontal_wrapped(|ui| {
                                changed |= ui.add(egui::TextEdit::singleline(&mut ds.primary_attr).desired_width(140.0).hint_text("dc")).changed();
                                if let Some((_, _, attrs)) = sweep_comps.iter().find(|(n, _, _)| *n == ds.primary_comp) && !attrs.is_empty() {
                                    egui::ComboBox::from_id_salt("dc_pri_attr")
                                        .selected_text("Attr…")
                                        .width(86.0)
                                        .show_ui(ui, |ui| {
                                            for a in attrs {
                                                if ui.selectable_label(ds.primary_attr == *a, a).clicked() {
                                                    ds.primary_attr = a.clone();
                                                    changed = true;
                                                }
                                            }
                                        });
                                }
                            });
                            ui.end_row();
                            ui.label("Sweep range (start … stop)");
                            ui.horizontal_wrapped(|ui| {
                                changed |= num_edit(ui, &mut ds.start);
                                ui.label("…");
                                changed |= num_edit(ui, &mut ds.stop);
                            });
                            ui.end_row();
                            ui.label("Points & spacing");
                            ui.horizontal_wrapped(|ui| {
                                changed |= numfield::bounded_drag(ui, &mut ds.steps, 2.0, 2000.0, |dv| dv).changed();
                                changed |= ui.selectable_value(&mut ds.log, false, "linear").changed();
                                changed |= ui.selectable_value(&mut ds.log, true, "logarithmic").changed();
                            });
                            ui.end_row();
                            ui.label("Secondary parametric sweep");
                            changed |= ui.checkbox(&mut ds.secondary_enabled, "Nested family sweep").changed();
                            ui.end_row();
                            if ds.secondary_enabled {
                                ui.label("Secondary component");
                                ui.horizontal_wrapped(|ui| {
                                    changed |= ui.add(egui::TextEdit::singleline(&mut ds.secondary_comp).desired_width(140.0).hint_text("e.g. Vgs")).changed();
                                    egui::ComboBox::from_id_salt("dc_sec_comp")
                                        .selected_text("Pick…")
                                        .width(86.0)
                                        .show_ui(ui, |ui| {
                                            for (name, kind, _) in &sweep_comps {
                                                if library::is_kind_family(kind, "circuit") && ui.selectable_label(ds.secondary_comp == *name, name).clicked() {
                                                    ds.secondary_comp = name.clone();
                                                    changed = true;
                                                }
                                            }
                                        });
                                });
                                ui.end_row();
                                ui.label("Secondary attribute");
                                ui.horizontal_wrapped(|ui| {
                                    changed |= ui.add(egui::TextEdit::singleline(&mut ds.secondary_attr).desired_width(140.0).hint_text("dc")).changed();
                                    if let Some((_, _, attrs)) = sweep_comps.iter().find(|(n, _, _)| *n == ds.secondary_comp) && !attrs.is_empty() {
                                        egui::ComboBox::from_id_salt("dc_sec_attr")
                                            .selected_text("Attr…")
                                            .width(86.0)
                                            .show_ui(ui, |ui| {
                                                for a in attrs {
                                                    if ui.selectable_label(ds.secondary_attr == *a, a).clicked() {
                                                        ds.secondary_attr = a.clone();
                                                        changed = true;
                                                    }
                                                }
                                            });
                                    }
                                });
                                ui.end_row();
                                ui.label("Secondary values");
                                let buf_id = egui::Id::unique("dc_sec_vals_buf");
                                let mut txt = ui.data(|d| d.get_temp::<String>(buf_id)).unwrap_or_else(|| {
                                    ds.secondary_values.iter().map(|v| omp::model::fmt_num(*v)).collect::<Vec<_>>().join(", ")
                                });
                                let w = (ui.available_width() - 8.0).clamp(140.0, 260.0);
                                let resp = ui.add(egui::TextEdit::singleline(&mut txt).desired_width(w).hint_text("e.g. 0.6, 0.9, 1.2, 1.5, 1.8"));
                                if resp.changed() {
                                    let parsed: Vec<f64> = txt
                                        .split([',', ';', ' '])
                                        .map(str::trim)
                                        .filter(|s| !s.is_empty())
                                        .filter_map(omp::model::parse_sci)
                                        .filter(|v| v.is_finite())
                                        .collect();
                                    if !parsed.is_empty() {
                                        ds.secondary_values = parsed;
                                        changed = true;
                                    }
                                    ui.data_mut(|d| d.insert_temp(buf_id, txt));
                                } else if !resp.has_focus() {
                                    let canonical = ds.secondary_values.iter().map(|v| omp::model::fmt_num(*v)).collect::<Vec<_>>().join(", ");
                                    ui.data_mut(|d| d.insert_temp(buf_id, canonical));
                                }
                                ui.end_row();
                            }
                        }
                    }
                });
                if st.kind == StudyKind::Transient
                    && (has_mech || has_cfd || has_thermal || has_gas || has_hyd || has_refrig || has_mag || has_control || !st.substeps.is_default())
                {
                    ui.add_space(6.0);
                    egui::CollapsingHeader::new(RichText::new("Per-physics time steps (multi-rate)").strong())
                        .id_salt("rs_multirate_hdr")
                        .default_open(!st.substeps.is_default())
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(
                                    "Choose Fixed (legacy), Auto-adaptive (physics-aware multi-rate stepping, FEA hibernation, H211b thermal control, async CFD overlap and power-bond monitoring), or Custom multi-rate with explicit per-physics cadences.",
                                )
                                .small()
                                .weak(),
                            );
                            ui.add_space(4.0);
                            egui::Grid::new("rs_multirate_mode").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                                ui.label("Stepping mode");
                                egui::ComboBox::from_id_salt("rs_stepping_mode")
                                    .selected_text(st.substeps.mode.name())
                                    .show_ui(ui, |ui| {
                                        for m in omp::model::SteppingMode::ALL {
                                            if ui.selectable_label(st.substeps.mode == m, m.name()).clicked() && st.substeps.mode != m {
                                                st.substeps.mode = m;
                                                changed = true;
                                            }
                                        }
                                    });
                                ui.end_row();
                                if st.substeps.mode != omp::model::SteppingMode::Fixed {
                                    ui.label("Accuracy preset");
                                    ui.horizontal_wrapped(|ui| {
                                        egui::ComboBox::from_id_salt("rs_accuracy_preset")
                                            .selected_text(st.substeps.accuracy.name())
                                            .show_ui(ui, |ui| {
                                                for a in omp::model::AccuracyPreset::ALL {
                                                    if ui.selectable_label(st.substeps.accuracy == a, a.name()).clicked() && st.substeps.accuracy != a {
                                                        st.substeps.accuracy = a;
                                                        changed = true;
                                                    }
                                                }
                                            });
                                        let (dt_tol, v_imp, eps_e) = st.substeps.accuracy_tols();
                                        ui.label(
                                            RichText::new(format!("ΔT ≤ {dt_tol} K, v_imp = {v_imp} m/s, ε_E ≤ {:.1}%", eps_e * 100.0))
                                                .small()
                                                .weak(),
                                        );
                                    });
                                    ui.end_row();
                                }
                            });
                            if st.substeps.mode == omp::model::SteppingMode::CustomMultiRate {
                                ui.add_space(4.0);
                                changed |= ui
                                    .checkbox(&mut st.substeps.adaptive_mech, "Adaptive mechanics / hibernation")
                                    .on_hover_text("Activity-aware contact TOI / normal-velocity step adaptation and FEA quiescence hibernation.")
                                    .changed();
                                changed |= ui
                                    .checkbox(&mut st.substeps.adaptive_thermal, "Adaptive thermal (H211b)")
                                    .on_hover_text("Söderlind H211b adaptive thermal substepping for Arrhenius reactions and PCM mushy zones.")
                                    .changed();
                                changed |= ui
                                    .checkbox(&mut st.substeps.async_cfd, "Async CPU/GPU CFD overlap")
                                    .on_hover_text("Pipeline GPU LBM steps concurrently with CPU Chrono substeps when weakly coupled (added-mass ratio < 0.8).")
                                    .changed();
                                changed |= ui
                                    .checkbox(&mut st.substeps.power_bond_monitor, "Power-bond energy monitor")
                                    .on_hover_text("Sadjina (2017) interface energy residual monitor with automatic ZOH order-drop guardrail.")
                                    .changed();
                            }
                            ui.add_space(4.0);
                            let dt_macro = st.dt.max(min_dt);
                            egui::Grid::new("rs_multirate").num_columns(2).spacing([12.0, 6.0]).striped(true).show(ui, |ui| {
                                let rows: [(bool, bool, &str, &mut f64); 8] = [
                                    (has_mech || st.substeps.mech_dt > 0.0, false, "Mechanics / Contact / DEM", &mut st.substeps.mech_dt),
                                    (has_cfd || st.substeps.cfd_dt > 0.0, true, "CFD exchange", &mut st.substeps.cfd_dt),
                                    (has_thermal || st.substeps.thermal_dt > 0.0, true, "Thermal network", &mut st.substeps.thermal_dt),
                                    (has_gas || st.substeps.gas_dt > 0.0, true, "Gas dynamics", &mut st.substeps.gas_dt),
                                    (has_hyd || st.substeps.hyd_dt > 0.0, true, "Hydraulics", &mut st.substeps.hyd_dt),
                                    (has_refrig || st.substeps.refrig_dt > 0.0, true, "Refrigerant", &mut st.substeps.refrig_dt),
                                    (has_mag || st.substeps.mag_dt > 0.0, true, "Magnetics", &mut st.substeps.mag_dt),
                                    (has_control || st.substeps.control_dt > 0.0, true, "Control blocks", &mut st.substeps.control_dt),
                                ];
                                for (show_row, allow_coarse, label, val) in rows {
                                    if !show_row {
                                        continue;
                                    }
                                    ui.label(label);
                                    ui.horizontal_wrapped(|ui| {
                                        let speed = (val.abs() * 0.01).max(1e-4);
                                        changed |= numfield::bounded_drag(ui, val, 0.0, f64::MAX, |dv| {
                                            dv.speed(speed)
                                                .suffix(" s")
                                                .custom_formatter(|n, _| omp::model::fmt_sci(n))
                                                .custom_parser(omp::model::parse_sci)
                                        })
                                        .changed();
                                        let badge = if *val <= 0.0 {
                                            "auto (Study dt)".to_string()
                                        } else if *val < dt_macro * (1.0 - 1e-9) {
                                            let n = (dt_macro / *val).ceil().clamp(1.0, 10_000.0) as usize;
                                            format!("{n} substeps / step")
                                        } else if *val > dt_macro * (1.0 + 1e-9) {
                                            if allow_coarse {
                                                let k = (*val / dt_macro).ceil().max(1.0) as usize;
                                                format!("every {k} steps")
                                            } else {
                                                "follows Study dt (1 step)".to_string()
                                            }
                                        } else {
                                            "1 step / macro step".to_string()
                                        };
                                        ui.label(RichText::new(badge).small().weak());
                                    });
                                    ui.end_row();
                                }
                            });
                            if !st.substeps.is_default() {
                                ui.add_space(4.0);
                                if ui.button("Reset all to Study dt").clicked() {
                                    st.substeps = omp::model::PhysicsSteps::default();
                                    changed = true;
                                }
                            }
                        });
                }
                if st.kind == StudyKind::Frequency {
                    ui.add_space(4.0);
                    let mut hints: Vec<&str> = vec![];
                    if scope.mech {
                        hints.push("Loads are harmonic: Force / Moment, Pressure and torque components take an amplitude and a phase. Results: amplitude and phase spectra of every displacement, velocity and angle output, and operating deflection shapes at the response peaks (Modes tab). The complex frequency response is solved with a sparse LU per frequency, in parallel.");
                    }
                    if scope.circuit {
                        hints.push("Circuit: small-signal AC sweep around the DC operating point from the AC magnitude / phase of the sources (amplitude, phase and dB spectra; impedance probes give |Z|).");
                    }
                    if scope.gas {
                        hints.push("Gas dynamics: plane-wave acoustics of the network linearized about its initial state (needs an Acoustic Source).");
                    }
                    if scope.wbm {
                        hints.push("Acoustics (WBM) analyses run at exactly these frequencies (each frequency of a radiation analysis solves a hybrid FE–wave based model: with many frequencies it dominates the run time).");
                    }
                    ui.label(RichText::new(hints.join(" ")).small().weak());
                }
                if scope.gas {
                    ui.add_space(4.0);
                    ui.label(RichText::new("Gas dynamics settings (mechanism, ambient state, CFL number, kinetics tolerances) are attributes of the Gas Setup component.").small().weak());
                }
            });
        }
        // ------------------------------------------------------------------ electrical circuits
        if scope.circuit {
            section(ui, "Electrical circuit settings", "Numerics of the built-in circuit engine (modified nodal analysis, PESLite-style switches).", |ui| {
                let transient = st.kind == StudyKind::Transient;
                let cs = &mut st.circuit;
                egui::Grid::new("rs_circuit").num_columns(2).spacing([12.0, 8.0]).striped(true).show(ui, |ui| {
                    if transient {
                        label_info(ui, "Integration method", omp::docs::study_help("circuit_method"));
                        ui.horizontal_wrapped(|ui| {
                            for m in omp::model::CircuitMethod::ALL {
                                changed |= ui.selectable_value(&mut cs.method, m, m.name()).changed();
                            }
                        });
                        ui.end_row();
                        label_info(ui, "Step control", omp::docs::study_help("circuit_adaptive"));
                        ui.horizontal_wrapped(|ui| {
                            changed |= ui.selectable_value(&mut cs.adaptive, false, "Fixed step").changed();
                            changed |= ui.selectable_value(&mut cs.adaptive, true, "Adaptive").changed();
                            changed |= ui.checkbox(&mut cs.locate_events, "Locate switching instants").on_hover_text(omp::docs::study_help("circuit_events")).changed();
                        });
                        ui.end_row();
                        label_info(ui, if cs.adaptive { "Initial / nominal step (0 = automatic)" } else { "Circuit time step (0 = automatic)" }, omp::docs::study_help("circuit_step"));
                        ui.horizontal_wrapped(|ui| {
                            changed |= run_step(ui, &mut st.units, "circuit_step", &mut cs.step, true, omp::model::MIN_CIRCUIT_STEP);
                        });
                        ui.end_row();
                        if cs.adaptive {
                            label_info(ui, "Step error tolerance (rel. / abs.)", omp::docs::study_help("circuit_lte"));
                            ui.horizontal_wrapped(|ui| {
                                changed |= num_edit_range(ui, &mut cs.lte_reltol, 1e-9, 1e-1);
                                changed |= num_edit_range(ui, &mut cs.lte_abstol, 1e-18, 1e-1);
                                changed |= abs_tol_tag(ui, &mut cs.lte_abstol, omp::model::CircuitSettings::default().lte_abstol, false, &omp::model::fmt_sci(omp::model::CircuitSettings::default().lte_abstol));
                            });
                            ui.end_row();
                            label_info(ui, "Smallest / largest step (0 = auto)", omp::docs::study_help("circuit_limits"));
                            ui.horizontal_wrapped(|ui| {
                                changed |= run_step(ui, &mut st.units, "circuit_min_step", &mut cs.min_step, true, omp::model::MIN_CIRCUIT_STEP);
                                changed |= run_step(ui, &mut st.units, "circuit_max_step", &mut cs.max_step, true, omp::model::MIN_CIRCUIT_STEP);
                            });
                            ui.end_row();
                        }
                        label_info(ui, "Steps per switching period", omp::docs::study_help("sw_points"));
                        changed |= numfield::bounded_drag(ui, &mut cs.sw_points, 1.0, 2000.0, |dv| dv.speed(1.0).max_decimals(0)).changed();
                        ui.end_row();
                        label_info(ui, "Initial state", omp::docs::study_help("circuit_init"));
                        ui.horizontal_wrapped(|ui| {
                            changed |= ui.selectable_value(&mut cs.dc_init, false, "Initial conditions").changed();
                            changed |= ui.selectable_value(&mut cs.dc_init, true, "DC operating point").changed();
                        });
                        ui.end_row();
                    }
                    label_info(ui, "Max. iterations per step", omp::docs::study_help("circuit_iters"));
                    changed |= numfield::bounded_drag(ui, &mut cs.max_iter, 5.0, 1000.0, |dv| dv).changed();
                    ui.end_row();
                    label_info(ui, "Tolerances (relative / absolute)", omp::docs::study_help("circuit_tol"));
                    ui.horizontal_wrapped(|ui| {
                        changed |= num_edit_range(ui, &mut cs.reltol, 1e-12, 1e-1);
                        changed |= num_edit_range(ui, &mut cs.abstol, 1e-15, 1e-1);
                        changed |= abs_tol_tag(ui, &mut cs.abstol, omp::model::CircuitSettings::default().abstol, false, &omp::model::fmt_sci(omp::model::CircuitSettings::default().abstol));
                    });
                    ui.end_row();
                    label_info(ui, "Ambient temperature", omp::docs::study_help("t_amb"));
                    ui.horizontal_wrapped(|ui| {
                        changed |= run_num(ui, &mut st.units, "t_amb", &mut cs.t_amb, "°C");
                    });
                    ui.end_row();
                    ui.label("Sparse LU threshold (unknowns)");
                    changed |= numfield::bounded_drag(ui, &mut cs.sparse_threshold, 0.0, 10000.0, |dv| dv).on_hover_text("Use faer sparse LU when MNA unknown count >= threshold (0 = always sparse)").changed();
                    ui.end_row();
                    ui.label("DC & transient robustness");
                    ui.horizontal_wrapped(|ui| {
                        changed |= ui.checkbox(&mut cs.continuation, "DC continuation (Gmin / PTC)").on_hover_text("Enable Gmin, source-stepping, and pseudo-transient continuation fallback in DC operating point").changed();
                        changed |= ui.checkbox(&mut cs.step_halving, "Newton step-halving").on_hover_text("Rollback state and halve step on Newton non-convergence in transient runs").changed();
                    });
                    ui.end_row();
                    ui.label("Default logic V_DD [V]");
                    changed |= num_edit_range(ui, &mut cs.logic_vdd_default, 0.1, 100.0);
                    ui.end_row();
                    ui.label("Logic thresholds (V_IL / V_IH frac)");
                    ui.horizontal_wrapped(|ui| {
                        changed |= num_edit_range(ui, &mut cs.logic_vil_frac, 0.05, 0.49);
                        ui.label("…");
                        changed |= num_edit_range(ui, &mut cs.logic_vih_frac, 0.51, 0.95);
                    });
                    ui.end_row();
                });
            });
        }
        // ------------------------------------------------------------------ chemistry
        if scope.chem {
            section(ui, "Chemistry settings", "Numerics of the Cantera studies. Chemistry components carry their own mixture and sweep ranges and ignore the study type.", |ui| {
                let cs = &mut st.chem;
                egui::Grid::new("rs_chem").num_columns(2).spacing([12.0, 8.0]).striped(true).show(ui, |ui| {
                    if scope.chem_reactor {
                        label_info(ui, "Reactor tolerances (rel. / abs.)", omp::docs::study_help("chem_tol"));
                        ui.horizontal_wrapped(|ui| {
                            changed |= num_edit_range(ui, &mut cs.rtol, 0.0, 1e-1);
                            changed |= num_edit_range(ui, &mut cs.atol, 0.0, 1e-1);
                            if cs.rtol == 0.0 && cs.atol == 0.0 {
                                ui.label(RichText::new("(default: Cantera 1e-9 / 1e-15)").small().weak());
                            } else {
                                ui.label(RichText::new("0 = Cantera default (1e-9 / 1e-15)").small().weak());
                            }
                        });
                        ui.end_row();
                    }
                    if scope.chem_ignition {
                        label_info(ui, "Ignition criterion", omp::docs::study_help("ign_rise"));
                        ui.horizontal_wrapped(|ui| {
                            let mut d = unit_get(&st.units, "ign_rise");
                            let before = d.clone();
                            let (a, _) = display_affine("K", &d);
                            let u = shown_unit("K", &d);
                            ui.label("ΔT ≥");
                            changed |= numfield::checked_aff_unit(ui, &mut cs.ign_rise, a, 0.0, 1.0, 10.0, 5000.0, false, &u).changed();
                            unit_selector(ui, "rs_u_ign_rise", "K", &mut d);
                            changed |= unit_put(&mut st.units, "ign_rise", d, &before);
                        });
                        ui.end_row();
                    }
                    if scope.chem_flame {
                        label_info(ui, "Flame transport model", omp::docs::study_help("flame_transport"));
                        let cw = (ui.available_width() - 8.0).clamp(160.0, 300.0);
                        egui::ComboBox::from_id_salt("flame_tr").selected_text(cs.flame_transport.name()).width(cw).show_ui(ui, |ui| {
                            for m in omp::model::FlameTransport::ALL {
                                changed |= ui.selectable_value(&mut cs.flame_transport, m, m.name()).changed();
                            }
                        });
                        ui.end_row();
                        label_info(ui, "Flame grid refinement", omp::docs::study_help("flame_refine"));
                        ui.horizontal_wrapped(|ui| {
                            changed |= numfield::bounded_drag(ui, &mut cs.flame_ratio, 1.5, 100.0, |dv| dv.speed(0.1).prefix("ratio ")).changed();
                            changed |= numfield::bounded_drag(ui, &mut cs.flame_slope, 0.001, 1.0, |dv| dv.speed(0.005).max_decimals(3).prefix("slope ")).changed();
                            changed |= numfield::bounded_drag(ui, &mut cs.flame_curve, 0.001, 1.0, |dv| dv.speed(0.005).max_decimals(3).prefix("curve ")).changed();
                        });
                        ui.end_row();
                    }
                    if !(scope.chem_reactor || scope.chem_flame) {
                        ui.label("");
                        ui.label(RichText::new("The equilibrium, property and transport studies have no numerical settings (Cantera defaults). Ignition delay, reactor and flame studies add theirs here.").small().weak());
                        ui.end_row();
                    }
                });
            });
        }
        // ------------------------------------------------------------------ periodic stop, restart, checkpoint
        if matches!(st.kind, StudyKind::Transient | StudyKind::Static) {
            section(ui, "Periodic stop, restart & checkpoint", "Stop a cyclic run at periodic steady state, start from the final state of an earlier run, and keep the final state of this one.", |ui| {
                egui::Grid::new("rs_restart").num_columns(2).spacing([12.0, 8.0]).striped(true).show(ui, |ui| {
                    if st.kind == StudyKind::Transient {
                        label_info(ui, "Stop at periodic steady state", omp::docs::study_help("auto_stop_periodic"));
                        changed |= ui.checkbox(&mut st.auto_stop_periodic, "end the run once the cycle repeats").changed();
                        ui.end_row();
                        if st.auto_stop_periodic {
                            label_info(ui, "Cycle period T [s]", omp::docs::study_help("periodic_period"));
                            changed |= num_edit(ui, &mut st.periodic_period);
                            ui.end_row();
                            label_info(ui, "Cycle-to-cycle tolerance", omp::docs::study_help("periodic_tol"));
                            changed |= num_edit(ui, &mut st.periodic_tol);
                            ui.end_row();
                            label_info(ui, "Minimum cycles", omp::docs::study_help("periodic_min_cycles"));
                            changed |= numfield::bounded_drag(ui, &mut st.periodic_min_cycles, 1.0, 1000.0, |dv| dv).changed();
                            ui.end_row();
                            if st.periodic_period <= 0.0 {
                                ui.label("");
                                ui.label(RichText::new("Set a cycle period T > 0, otherwise the automatic stop stays off.").small().color(theme::warn(ui.visuals().dark_mode)));
                                ui.end_row();
                            } else if st.t_end < st.periodic_period * st.periodic_min_cycles as f64 {
                                ui.label("");
                                ui.label(RichText::new("The end time is shorter than the minimum number of cycles: the run cannot stop early.").small().color(theme::warn(ui.visuals().dark_mode)));
                                ui.end_row();
                            }
                        }
                    }
                    label_info(ui, "Restart from", omp::docs::study_help("restart_file"));
                    let mut restart_edited = false;
                    ui.horizontal_wrapped(|ui| {
                        let w = (ui.available_width() - 120.0).clamp(140.0, 260.0);
                        if ui.add(egui::TextEdit::singleline(&mut st.restart_file).desired_width(w).hint_text("state checkpoint (.omps), empty = fresh start")).changed() {
                            changed = true;
                            restart_edited = true;
                        }
                        if ui.button("Browse…").clicked()
                            && let Some(p) = rfd::FileDialog::new().add_filter("State checkpoint", &["omps"]).pick_file()
                        {
                            st.restart_file = p.to_string_lossy().into_owned();
                            changed = true;
                            restart_edited = true;
                        }
                        if !st.restart_file.is_empty() && ui.small_button("Clear").clicked() {
                            st.restart_file.clear();
                            changed = true;
                            restart_edited = true;
                        }
                    });
                    ui.end_row();
                    if !st.restart_file.trim().is_empty() && !restart_file_exists_cached(&st.restart_file, restart_edited) {
                        ui.label("");
                        ui.label(RichText::new("The restart file does not exist; the run will fail.").small().color(theme::warn(ui.visuals().dark_mode)));
                        ui.end_row();
                    }
                    label_info(ui, "Save checkpoint to", omp::docs::study_help("save_checkpoint_file"));
                    ui.horizontal_wrapped(|ui| {
                        let w = (ui.available_width() - 120.0).clamp(140.0, 260.0);
                        changed |= ui.add(egui::TextEdit::singleline(&mut st.save_checkpoint_file).desired_width(w).hint_text("state checkpoint (.omps), empty = none")).changed();
                        if ui.button("Browse…").clicked()
                            && let Some(p) = rfd::FileDialog::new().add_filter("State checkpoint", &["omps"]).set_file_name("state.omps").save_file()
                        {
                            st.save_checkpoint_file = p.to_string_lossy().into_owned();
                            changed = true;
                        }
                        if !st.save_checkpoint_file.is_empty() && ui.small_button("Clear").clicked() {
                            st.save_checkpoint_file.clear();
                            changed = true;
                        }
                    });
                    ui.end_row();
                });
            });
        }
        // ------------------------------------------------------------------ integrator / solver
        if scope.mech {
            section(ui, "Integrator & solver settings", "How Chrono advances and solves the system.", |ui| {
                egui::Grid::new("rs_solver").num_columns(2).spacing([12.0, 8.0]).striped(true).show(ui, |ui| {
                    if st.kind == StudyKind::Transient {
                        label_info(ui, "Integrator", omp::docs::study_help("integrator"));
                        egui::ComboBox::from_id_salt("integ").selected_text(st.integrator.name()).show_ui(ui, |ui| {
                            for k in Integrator::ALL {
                                changed |= ui.selectable_value(&mut st.integrator, k, k.name()).changed();
                            }
                        });
                        ui.end_row();
                        if matches!(st.integrator, Integrator::Leapfrog | Integrator::EulerExplicitII | Integrator::EulerSemiImplicit) {
                            label_info(ui, "Diagonal lumping", omp::docs::study_help("explicit_lumping"));
                            changed |= ui.checkbox(&mut st.explicit_lumping, "lump the mass matrix (needed for FE parts)").changed();
                            ui.end_row();
                            if st.explicit_lumping {
                                label_info(ui, "Lumping ck / cr", &format!("ck: {}\n\ncr: {}", omp::docs::study_help("explicit_ck"), omp::docs::study_help("explicit_cr")));
                                ui.horizontal_wrapped(|ui| {
                                    changed |= num_edit(ui, &mut st.explicit_ck);
                                    changed |= num_edit(ui, &mut st.explicit_cr);
                                });
                                ui.end_row();
                            }
                        }
                        label_info(ui, "Max. Newton iterations", omp::docs::study_help("max_iters"));
                        changed |= numfield::bounded_drag(ui, &mut st.max_iters, 1.0, 200.0, |dv| dv).changed();
                        ui.end_row();
                        label_info(ui, "Abs. tolerance (0 = default)", omp::docs::study_help("tol"));
                        ui.horizontal_wrapped(|ui| {
                            changed |= num_edit(ui, &mut st.tol);
                            if matches!(st.integrator, Integrator::Hht | Integrator::Newmark) {
                                changed |= abs_tol_tag(ui, &mut st.tol, 0.0, true, &omp::model::fmt_sci(omp::model::DEFAULT_NEWTON_ABS_TOL));
                            } else if matches!(st.integrator, Integrator::EulerImplicit) {
                                changed |= abs_tol_tag(ui, &mut st.tol, 0.0, true, &omp::model::fmt_sci(omp::model::DEFAULT_EULER_NEWTON_ABS_TOL));
                            } else {
                                changed |= abs_tol_tag(ui, &mut st.tol, 0.0, true, "of the solver");
                            }
                        });
                        ui.end_row();
                    }
                    label_info(ui, "Solver", omp::docs::study_help("solver"));
                    let cur = st.linear_solver();
                    let cw = (ui.available_width() - 8.0).clamp(160.0, 260.0);
                    egui::ComboBox::from_id_salt("lin").selected_text(cur.label()).width(cw).show_ui(ui, |ui| {
                        for k in omp::model::LinearSolver::ALL {
                            let label = if k.available() { k.label().to_string() } else { format!("{} (not in this build)", k.label()) };
                            if ui.selectable_label(cur == k, label).on_hover_text(k.detail()).clicked() {
                                st.solver = Some(k);
                                st.solver_qr = k == omp::model::LinearSolver::SparseQR;
                                changed = true;
                            }
                        }
                    });
                    ui.end_row();
                    ui.label("");
                    let missing = if cur.available() { "" } else { " Not in this build: SparseLU is used instead." };
                    ui.label(RichText::new(format!("{}{missing}", cur.detail())).small().weak());
                    ui.end_row();
                    if let Some(msg) = &pardiso_advice {
                        ui.label("");
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(format!("Recommended: {msg}")).small().color(theme::warn(ui.visuals().dark_mode)));
                            if ui.small_button(format!("Use {}", omp::model::LinearSolver::PardisoMkl.label())).on_hover_text("Switch the solver of this study; the model and its other settings stay as they are").clicked() {
                                st.solver = Some(omp::model::LinearSolver::PardisoMkl);
                                st.solver_qr = false;
                                changed = true;
                            }
                        });
                        ui.end_row();
                    }
                    if st.kind == StudyKind::Transient {
                        label_info(ui, "Multicore (Chrono::Multicore)", omp::docs::study_help("multicore"));
                        ui.horizontal_wrapped(|ui| {
                            let mcw = (ui.available_width() - 8.0).clamp(160.0, 260.0);
                            egui::ComboBox::from_id_salt("mcore").selected_text(st.multicore.name()).width(mcw).show_ui(ui, |ui| {
                                for m in omp::model::MulticoreMode::ALL {
                                    changed |= ui.selectable_value(&mut st.multicore, m, m.name()).changed();
                                }
                            });
                            if !omp::chrono::multicore_available() {
                                ui.label(RichText::new("not in this build").weak());
                            }
                        });
                        ui.end_row();
                        ui.label("");
                        ui.label(RichText::new(&mc_status).small().weak());
                        ui.end_row();
                    }
                    label_info(ui, "Threads (0 = automatic)", omp::docs::study_help("threads"));
                    changed |= numfield::bounded_drag(ui, &mut st.threads, 0.0, 256.0, |dv| dv).changed();
                    ui.end_row();
                });
            });
        }
        if let Some(l) = worker_status::active_line(&ui.ctx().clone()) {
            ui.label(RichText::new(l).small());
        }
        // ------------------------------------------------------------------ global physics
        if scope.bodies || scope.contact {
            section(ui, "Global physics settings", "Settings that apply to the whole model: gravity and contact.", |ui| {
                egui::Grid::new("rs_physics").num_columns(2).spacing([12.0, 8.0]).striped(true).show(ui, |ui| {
                    if scope.bodies {
                        label_info(ui, "Gravity", omp::docs::study_help("gravity"));
                        ui.horizontal_wrapped(|ui| {
                            let mut d = unit_get(&st.units, "gravity");
                            let before = d.clone();
                            changed |= vec3_with_unit(ui, "rs_u_gravity", &mut st.gravity, "m/s²", &mut d);
                            changed |= unit_put(&mut st.units, "gravity", d, &before);
                        });
                        ui.end_row();
                    }
                    if scope.contact {
                        label_info(ui, "Contact method", omp::docs::study_help("contact_method"));
                        let cw = (ui.available_width() - 8.0).clamp(180.0, 360.0);
                        egui::ComboBox::from_id_salt("cmethod").selected_text(st.contact_method.name()).width(cw).show_ui(ui, |ui| {
                            for m in omp::model::ContactMethod::ALL {
                                if ui.selectable_label(st.contact_method == m, m.name()).clicked() {
                                    st.contact_method = m;
                                    changed = true;
                                }
                            }
                        });
                        ui.end_row();
                        let smc = st.contact_method == omp::model::ContactMethod::Smc;
                        label_info(ui, "Contact (SMC)", "Smooth contact model of all contacts. 'Stiff contact' includes the contact Jacobians in the implicit integration (ChSystemSMC::SetContactStiff): stable for stiff contacts at large steps; requires a direct solver; impacts lose restitution through numerical damping at coarse steps. The normal force model is Hertz (default), Hooke (linear), Flores or plain Coulomb. Not used with NSC.");
                        ui.add_enabled_ui(smc, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                changed |= ui.checkbox(&mut st.stiff_contact, "stiff (implicit) contact").changed();
                                egui::ComboBox::from_id_salt("cmodel").selected_text(st.contact_model.name()).show_ui(ui, |ui| {
                                    for m in omp::model::ContactModel::ALL {
                                        if ui.selectable_label(st.contact_model == m, m.name()).clicked() {
                                            st.contact_model = m;
                                            changed = true;
                                        }
                                    }
                                });
                            })
                        });
                        ui.end_row();
                        label_info(ui, "Collision envelope / margin", "Envelope: distance at which contacts are detected before touching; margin: inner rounding of the collision shapes (ChCollisionModel::SetDefaultSuggestedEnvelope / Margin). 0 = automatic: every body gets a margin of 2 % of its smallest half dimension (at most 0.01 m, at least 0.1 mm) and, with NSC, an envelope of half of it (at most 0.03 m, at least 1 mm); SMC has no envelope. A value above 0 is applied to every body as given. Hulls and cylinders are rounded by the margin, which shrinks their supported footprint (the model check warns above 5 % of the half dimension). On Chrono::Multicore the envelope default is 0 (SMC) / 0.005 m (NSC) and the margin is not used. Small parts need small values (e.g. 0.002 m).");
                        ui.horizontal_wrapped(|ui| {
                            let mut d = unit_get(&st.units, "collision");
                            let before = d.clone();
                            let (a, b) = display_affine("m", &d);
                            let u = shown_unit("m", &d);
                            ui.label("env");
                            changed |= numfield::checked_aff_unit(ui, &mut st.collision_envelope, a, b, 1e-4, 0.0, 1.0, false, &u).changed();
                            ui.label("margin");
                            changed |= numfield::checked_aff_unit(ui, &mut st.collision_margin, a, b, 1e-4, 0.0, 1.0, false, &u).changed();
                            unit_selector(ui, "rs_u_collision", "m", &mut d);
                            changed |= unit_put(&mut st.units, "collision", d, &before);
                        });
                        ui.end_row();
                    }
                });
            });
        }
        ui.add_space(10.0);
        let mut foot = String::new();
        if scope.mech {
            foot += "Integrators, linear solvers and eigen solvers are Chrono's own (ChTimestepper, ChDirectSolverLS, Chrono::Modal, Chrono::Multicore). ";
        }
        if scope.wbm {
            foot += "Additional analyses (WBM acoustics) run after the study.";
        }
        if !foot.is_empty() {
            ui.label(RichText::new(foot).small().weak());
        }
    });
    changed
}

/// A titled, collapsible group of settings.
fn section(ui: &mut egui::Ui, title: &str, hint: &str, body: impl FnOnce(&mut egui::Ui)) {
    egui::CollapsingHeader::new(RichText::new(title).strong().size(15.0)).default_open(true).show(ui, |ui| {
        ui.label(RichText::new(hint).small().weak());
        ui.add_space(2.0);
        body(ui);
    });
    ui.add_space(6.0);
}
