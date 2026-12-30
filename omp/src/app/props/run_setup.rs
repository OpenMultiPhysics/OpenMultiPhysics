//! Study setup editors: `Solver and time` (`run_setup_with_status`) and `Outputs` (`outputs_setup`).
//!
//! Organizes study configuration into uniform-width bordered cards (`viewkit::card`) paired with a
//! sticky right summary rail on wide viewports (>= 960 px) and a single stacked column on narrower
//! viewports so 1000 px windows never clip. Help text attaches directly to labels and controls as
//! hover tooltips without trailing inline info icons or zebra-striped grids.

use super::super::{numfield, theme, viewkit, worker_status};
use super::expr_editor::{
    abs_tol_tag, attach_help, display_affine, num_edit, num_edit_aff, num_edit_range, shown_unit,
    unit_selector, vec3_with_unit,
};
use eframe::egui::{self, Color32, FontId, RichText, Stroke};
use omp::library::{self, Domain};
use omp::model::{Integrator, Project, PsdInputUnit, StudyKind};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

type UnitMap = BTreeMap<String, String>;

const RAIL_WIDTH: f32 = 280.0;
const COL_GAP: f32 = 16.0;
const WIDE_BREAKPOINT: f32 = 860.0;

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
    let (a, b) = display_affine(base, &d);
    let mut c = num_edit_aff(ui, v, a, b).changed();
    unit_selector(ui, format!("rs_u_{key}"), base, &mut d);
    c |= unit_put(units, key, d, &before);
    c
}

/// Frequency units supported when specifying a time step as a sampling / stepping rate `f = 1 / dt`.
const STEP_FREQ_UNITS: &[(&str, f64)] = &[("GHz", 1e9), ("MHz", 1e6), ("kHz", 1e3), ("Hz", 1.0)];

fn freq_unit_factor(unit: &str) -> Option<f64> {
    STEP_FREQ_UNITS.iter().find(|(u, _)| u.eq_ignore_ascii_case(unit)).map(|(_, f)| *f)
}

fn best_freq_unit(dt_s: f64) -> &'static str {
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return "kHz";
    }
    let f_hz = 1.0 / dt_s;
    if f_hz >= 1e9 {
        "GHz"
    } else if f_hz >= 1e6 {
        "MHz"
    } else if f_hz >= 1e3 {
        "kHz"
    } else {
        "Hz"
    }
}

fn best_time_unit(dt_s: f64) -> &'static str {
    if !dt_s.is_finite() || dt_s <= 0.0 || dt_s >= 1.0 {
        ""
    } else if dt_s >= 1e-3 {
        "ms"
    } else if dt_s >= 1e-6 {
        "µs"
    } else if dt_s >= 1e-9 {
        "ns"
    } else {
        "ps"
    }
}

/// Run-setup time-duration input (e.g. End time) with a time-unit dropdown.
fn run_time(ui: &mut egui::Ui, units: &mut UnitMap, key: &str, v: &mut f64, allow_zero: bool, min: f64) -> bool {
    let mut d = unit_get(units, key);
    let before = d.clone();
    let (a, b) = display_affine("s", &d);
    let u = shown_unit("s", &d);
    let mut c = numfield::checked_aff_unit(ui, v, a, b, min, min, f64::INFINITY, allow_zero, &u).changed();
    unit_selector(ui, format!("rs_u_{key}"), "s", &mut d);
    c |= unit_put(units, key, d, &before);
    c
}

/// Run-setup time-stepping input (`dt`, `out_dt`, circuit steps, per-physics substeps) that can be
/// specified either as a time step `Δt` (`s`, `ms`, `µs`, `ns`, `ps`, …) or as a sampling/stepping
/// frequency `f = 1 / Δt` (`GHz`, `MHz`, `kHz`, `Hz`), toggled via a button right next to the unit
/// selector. The stored value `*v` always remains in seconds (`0.0` = automatic when `allow_zero`).
fn run_step(ui: &mut egui::Ui, units: &mut UnitMap, key: &str, v: &mut f64, allow_zero: bool, min: f64) -> bool {
    let dark = ui.visuals().dark_mode;
    let mut d = unit_get(units, key);
    let before = d.clone();
    let is_freq = freq_unit_factor(&d).is_some();
    let mut c = false;

    if let Some(scale) = freq_unit_factor(&d) {
        let mut f_hz = if *v > 0.0 && v.is_finite() { 1.0 / *v } else { 0.0 };
        let max_f_hz = (1.0 / min.max(1e-18)).min(1e18);
        let min_f_hz = 1e-12;
        let min_speed_hz = if *v == 0.0 { 1.0 } else { min_f_hz };
        let a = 1.0 / scale;
        let cur_u = STEP_FREQ_UNITS
            .iter()
            .find(|(u, _)| u.eq_ignore_ascii_case(&d))
            .map(|(u, _)| *u)
            .unwrap_or("Hz");
        let resp = numfield::checked_aff_unit(ui, &mut f_hz, a, 0.0, min_speed_hz, min_f_hz, max_f_hz, allow_zero, cur_u);
        if resp.changed() {
            if f_hz <= 0.0 && allow_zero {
                *v = 0.0;
                c = true;
            } else if f_hz > 0.0 && f_hz.is_finite() {
                let next_dt = (1.0 / f_hz).max(min);
                if next_dt.is_finite() {
                    *v = next_dt;
                    c = true;
                }
            }
        }
        let eq_tip = if *v > 0.0 {
            format!("Stepping frequency f = 1/Δt (equivalent Δt = {} s)", omp::model::fmt_sci(*v))
        } else {
            "0 = automatic time step".into()
        };
        resp.on_hover_text(eq_tip);

        // Frequency unit selector: GHz, MHz, kHz, Hz
        egui::ComboBox::from_id_salt(format!("rs_u_{key}_freq"))
            .selected_text(RichText::new(cur_u).weak())
            .width(46.0)
            .show_ui(ui, |ui| {
                for &(u_lbl, _) in STEP_FREQ_UNITS {
                    if ui.selectable_label(cur_u == u_lbl, u_lbl).clicked() && cur_u != u_lbl {
                        d = u_lbl.to_string();
                    }
                }
            })
            .response
            .on_hover_text("Frequency unit (GHz, MHz, kHz, Hz); stored internally as Δt = 1/f [s]");
    } else {
        let (a, b) = display_affine("s", &d);
        let u = shown_unit("s", &d);
        let resp = numfield::checked_aff_unit(ui, v, a, b, min, min, f64::INFINITY, allow_zero, &u);
        if resp.changed() {
            c = true;
        }
        let eq_tip = if *v > 0.0 {
            format!("Time step Δt (equivalent rate f = {})", omp::validate::fmt_freq_hz(1.0 / *v))
        } else {
            "0 = automatic time step".into()
        };
        resp.on_hover_text(eq_tip);
        unit_selector(ui, format!("rs_u_{key}"), "s", &mut d);
    }

    // Toggle button right next to the unit selector: switches between Time (Δt) and Frequency (f = 1/Δt)
    let toggle_lbl = if is_freq { "f" } else { "Δt" };
    let toggle_btn = egui::Button::new(
        RichText::new(toggle_lbl)
            .small()
            .strong()
            .color(if is_freq { theme::accent(dark) } else { theme::ink_secondary(dark) }),
    )
    .fill(if is_freq { theme::sel_bg(dark) } else { theme::well_fill(dark) })
    .stroke(Stroke::new(
        1.0,
        if is_freq { theme::sel_line(dark) } else { theme::border_subtle(dark) },
    ))
    .corner_radius(theme::r_sm())
    .min_size(egui::vec2(26.0, theme::ctl_h() - 2.0));
    let toggle_tip = if is_freq {
        "Editing as frequency (f = 1/Δt). Click to switch back to time step (Δt)."
    } else {
        "Editing as time step (Δt). Click to specify as frequency (f = 1/Δt in GHz, MHz, kHz, Hz)."
    };
    if ui.add(toggle_btn).on_hover_text(toggle_tip).clicked() {
        if is_freq {
            d = best_time_unit(*v).to_string();
        } else {
            d = best_freq_unit(*v).to_string();
        }
    }

    c |= unit_put(units, key, d, &before);
    c
}

/// Width of the label column of [`form_row`].
fn form_label_w(ui: &egui::Ui) -> f32 {
    (ui.available_width() * 0.34).clamp(132.0, theme::W_FORM_LABEL)
}

/// Renders a clean, non-striped aligned form row with hover tooltip on the label (no inline info icon).
fn form_row(ui: &mut egui::Ui, label: &str, help: &str, add_body: impl FnOnce(&mut egui::Ui)) {
    let dark = ui.visuals().dark_mode;
    let label_w = form_label_w(ui);
    let row_h = theme::ctl_h();
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        let (lrect, lresp) = ui.allocate_exact_size(egui::vec2(label_w, row_h), egui::Sense::hover());
        let mut child = ui.new_child(
            egui::UiBuilder::new().max_rect(lrect).layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        let lbl = child.add(
            egui::Label::new(
                RichText::new(label).size(theme::body_size() - 0.5).color(theme::ink_secondary(dark)),
            )
            .truncate(),
        );
        let tip = if help.is_empty() { label } else { help };
        attach_help(lbl, tip);
        attach_help(lresp, tip);

        ui.vertical(|ui| {
            ui.set_min_width((ui.available_width()).max(120.0));
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                // one width for fields and dropdowns, so that the units after them line up
                ui.spacing_mut().combo_width = theme::W_FORM_FIELD;
                ui.spacing_mut().interact_size.x = theme::W_FORM_FIELD;
                add_body(ui);
            });
        });
    });
    ui.add_space(4.0);
}

/// Subtle 1 px horizontal divider inside cards or summary rails.
fn subtle_rule(ui: &mut egui::Ui) {
    let dark = ui.visuals().dark_mode;
    let r = ui.available_rect_before_wrap();
    ui.painter().hline(r.x_range(), r.top(), Stroke::new(1.0, theme::border_subtle(dark)));
    ui.add_space(6.0);
}

/// Renders an indented muted helper or warning note aligned under the value column of [`form_row`].
fn form_note(ui: &mut egui::Ui, text: &str, color: Color32) {
    let label_w = form_label_w(ui);
    ui.horizontal(|ui| {
        ui.add_space(label_w + 12.0);
        ui.add(egui::Label::new(RichText::new(text).small().color(color)).wrap());
    });
    ui.add_space(4.0);
}

/// Key-value summary row for the sticky right summary rail.
fn rail_kv(ui: &mut egui::Ui, key: &str, val: &str, val_color: Option<Color32>) {
    let dark = ui.visuals().dark_mode;
    let h = theme::row_h();
    ui.allocate_ui_with_layout(
        egui::vec2(ui.available_width(), h),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.label(RichText::new(key).size(11.5).color(theme::ink_muted(dark)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let col = val_color.unwrap_or_else(|| theme::ink_primary(dark));
                ui.add(egui::Label::new(RichText::new(val).monospace().size(11.5).color(col)).truncate());
            });
        },
    );
    let r = ui.available_rect_before_wrap();
    ui.painter().hline(r.x_range(), r.top(), Stroke::new(1.0, theme::border_subtle(dark)));
}

/// Domain-color-coded tag chip that measures its intrinsic width so `horizontal_wrapped`
/// stacks chips cleanly across rows instead of squishing narrow trailing frames.
fn domain_chip(ui: &mut egui::Ui, text: &str, domain: Domain) {
    let dark = ui.visuals().dark_mode;
    let accent = theme::domain_color(domain, dark);
    let fill = viewkit::mix(theme::panel_alt_fill(dark), accent, if dark { 0.16 } else { 0.10 });
    let stroke = viewkit::mix(theme::border_subtle(dark), accent, if dark { 0.48 } else { 0.38 });
    let text_col = viewkit::mix(theme::ink_primary(dark), accent, if dark { 0.38 } else { 0.52 });
    let pad_x = 7.0;
    let pad_y = 2.5;
    let dot_r = 2.7;
    let dot_gap = 5.0;
    let max_text_w = (ui.max_rect().width() - pad_x * 2.0 - dot_r * 2.0 - dot_gap).max(40.0);
    let galley = ui.painter().layout(text.to_owned(), FontId::proportional(11.0), text_col, max_text_w);
    let size = egui::vec2(
        galley.size().x + pad_x * 2.0 + dot_r * 2.0 + dot_gap,
        (galley.size().y + pad_y * 2.0).max(20.0),
    );
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        p.rect(rect, theme::r_sm(), fill, Stroke::new(1.0, stroke), egui::StrokeKind::Inside);
        let dot_c = egui::pos2(rect.left() + pad_x + dot_r, rect.center().y);
        p.circle_filled(dot_c, dot_r, accent);
        let text_pos = egui::pos2(
            rect.left() + pad_x + dot_r * 2.0 + dot_gap,
            rect.center().y - galley.size().y * 0.5,
        );
        p.galley(text_pos, galley, text_col);
    }
}

/// Frequency range and number / spacing of the frequencies of the study sweep.
fn sweep_rows(ui: &mut egui::Ui, st: &mut omp::model::Study, label: &str) -> bool {
    let mut changed = false;
    form_row(ui, label, omp::docs::study_help("f_range"), |ui| {
        let mut d = unit_get(&st.units, "f_range");
        let before = d.clone();
        let (a, b) = display_affine("Hz", &d);
        changed |= num_edit_aff(ui, &mut st.f_min, a, b).changed();
        ui.label("…");
        changed |= num_edit_aff(ui, &mut st.f_max, a, b).changed();
        unit_selector(ui, "rs_u_f_range", "Hz", &mut d);
        changed |= unit_put(&mut st.units, "f_range", d, &before);
    });
    form_row(ui, "Frequencies", omp::docs::study_help("n_freq"), |ui| {
        changed |= numfield::bounded_drag(ui, &mut st.n_freq, 1.0, 5000.0, |dv| dv).changed();
        changed |= viewkit::segmented(ui, &mut st.freq_log, &[(false, "Linear"), (true, "Logarithmic")]);
    });
    changed
}

/// Estimates transient macro step count and output frame count from `Study`.
fn estimate_transient_counts(st: &omp::model::Study, min_dt: f64) -> (f64, f64, bool, f64) {
    let dt_macro = st.dt.max(min_dt);
    let n_steps = (st.t_end.max(0.0) / dt_macro).ceil().max(1.0);
    let sub_mech = st.substeps.mech_dt > 0.0 && st.substeps.mech_dt < dt_macro * (1.0 - 1e-9);
    let out_eff = if sub_mech {
        let n_sub = (dt_macro / st.substeps.mech_dt).ceil().clamp(1.0, 10_000.0);
        st.out_dt.max(dt_macro / n_sub)
    } else {
        let every = (st.out_dt / dt_macro).round().max(1.0);
        every * dt_macro
    };
    let n_frames = (st.t_end.max(0.0) / out_eff.max(min_dt) + 1e-9).floor() + 1.0;
    (n_steps, n_frames, sub_mech, out_eff)
}

/// Detected physics family flags shared by Solver and time and Outputs views.
struct DetectedPhysics {
    has_cfd: bool,
    has_thermal: bool,
    has_gas: bool,
    has_hyd: bool,
    has_refrig: bool,
    has_mag: bool,
    has_control: bool,
    has_mech: bool,
    has_fe: bool,
    labels: Vec<(&'static str, Domain)>,
}

fn detect_physics(project: &Project, scope: &omp::scope::RunScope) -> DetectedPhysics {
    let has_cfd = project.components.iter().any(|c| omp::cfd::is_cfd(&c.kind) || omp::sph::is_sph(&c.kind));
    let has_thermal = scope.thermal;
    let has_gas = scope.gas;
    let has_hyd = project.components.iter().any(|c| omp::hyd::is_hyd(&c.kind));
    let has_refrig = project.components.iter().any(|c| omp::refrig::is_refrig(&c.kind));
    let has_mag = scope.magnetic;
    let has_control = project.components.iter().any(|c| omp::control::is_control(&c.kind));
    let has_rf = project
        .components
        .iter()
        .any(|c| omp::rf::comps::is_rf(&c.kind) || omp::pde::rf_topopt_comps::is_rf_topopt(&c.kind));
    let has_am = project.components.iter().any(|c| omp::am::is_am(&c.kind));
    let has_real_chem = project.components.iter().any(|c| omp::chem::is_chem(&c.kind));
    let has_fe = project
        .components
        .iter()
        .any(|c| matches!(c.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid" | "peri_solid"));
    let has_mech = scope.mech
        && project.components.iter().any(|c| {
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
                && !omp::rf::comps::is_rf(k)
                && !omp::pde::rf_topopt_comps::is_rf_topopt(k)
                && !omp::topopt::comps::is_topopt_comp(k)
                && !omp::soft::cavity_link::is_soft(k)
                && !omp::am::is_am(k)
        });
    let labels = [
        (has_mech, "Mechanics", Domain::Mech),
        (scope.circuit, "Electrical circuit", Domain::Electric),
        (scope.magnetic, "Magnetics", Domain::Magnetic),
        (has_rf, "RF / EM", Domain::Magnetic),
        (scope.thermal, "Heat network", Domain::Heat),
        (has_am, "Additive / Weld", Domain::Heat),
        (scope.gas, "Gas dynamics", Domain::Gas),
        (has_cfd, "CFD / SPH", Domain::Fluid),
        (has_hyd, "Hydraulics", Domain::Liquid),
        (has_refrig, "Refrigerant", Domain::Refrigerant),
        (has_control, "Control", Domain::Signal),
        (scope.wbm, "Acoustics", Domain::Acoustic),
        (has_real_chem, "Chemistry", Domain::Vehicle),
    ]
    .into_iter()
    .filter_map(|(on, n, d)| on.then_some((n, d)))
    .collect();
    DetectedPhysics { has_cfd, has_thermal, has_gas, has_hyd, has_refrig, has_mag, has_control, has_mech, has_fe, labels }
}

/// Validates study settings across all study kinds and returns `(color, message)` diagnostics.
/// Used both inline in the main form and in the summary rail so an invalid study never reports green.
fn collect_run_validation_notes(
    project: &Project,
    scope: &omp::scope::RunScope,
    phys: &DetectedPhysics,
    min_dt: f64,
    pardiso_advice: &Option<String>,
    active_cases: usize,
    dark: bool,
) -> Vec<(Color32, String)> {
    let st = &project.study;
    let mut notes: Vec<(Color32, String)> = Vec::new();
    if active_cases == 0 {
        notes.push((theme::warn(dark), "No active cases are enabled; enable at least one case before running.".into()));
    }
    if scope.has_study() && !scope.allows(st.kind) {
        notes.push((
            theme::warn(dark),
            format!("Study type '{}' is not supported by the current components on the map.", st.kind.name()),
        ));
    }
    if scope.has_study() {
        match st.kind {
            StudyKind::Transient => {
                let dt_macro = st.dt.max(min_dt);
                let (n_steps, n_frames, sub_mech, _) = estimate_transient_counts(st, min_dt);
                if st.out_dt < dt_macro * (1.0 - 1e-9) && !sub_mech {
                    notes.push((
                        theme::warn(dark),
                        "Output interval is smaller than macro dt; frames are emitted at macro steps unless mechanics substepping is active.".into(),
                    ));
                }
                if st.t_end > 0.0 && n_frames < 3.0 {
                    notes.push((
                        theme::warn(dark),
                        "Very few output frames (< 3). Decrease output interval or extend end time.".into(),
                    ));
                }
                if n_steps > 50_000.0 {
                    notes.push((
                        theme::info(dark),
                        format!("High step count ({n_steps:.0} steps). Consider multi-rate stepping or a larger macro dt if runtime is long."),
                    ));
                }
                if scope.mech
                    && matches!(
                        st.integrator,
                        Integrator::Leapfrog | Integrator::EulerExplicitII | Integrator::EulerSemiImplicit
                    )
                {
                    if phys.has_fe && !st.explicit_lumping {
                        notes.push((
                            theme::warn(dark),
                            "Explicit integrator with FE parts requires diagonal mass lumping for stability.".into(),
                        ));
                    } else {
                        notes.push((
                            theme::info(dark),
                            "Explicit integration is conditionally stable; verify dt is below the smallest natural period / CFL limit.".into(),
                        ));
                    }
                }
                if scope.contact
                    && st.contact_method == omp::model::ContactMethod::Smc
                    && !st.stiff_contact
                    && st.dt > 1e-3
                {
                    notes.push((
                        theme::info(dark),
                        "Smooth penalty contact (SMC) at dt > 1 ms may need a smaller step or implicit stiff contact.".into(),
                    ));
                }
            }
            StudyKind::DcSweep => {
                let ds = &st.dc_sweep;
                let pri = ds.primary_comp.trim();
                if pri.is_empty() {
                    notes.push((theme::error(dark), "DC sweep: primary component is required.".into()));
                } else if !project.components.iter().any(|c| c.name == pri) {
                    notes.push((
                        theme::error(dark),
                        format!("DC sweep: primary component '{pri}' was not found on the model map."),
                    ));
                }
                if ds.log && (ds.start <= 0.0 || ds.stop <= 0.0) {
                    notes.push((
                        theme::error(dark),
                        "DC sweep: logarithmic spacing requires start > 0 and stop > 0.".into(),
                    ));
                }
                if ds.secondary_enabled {
                    let sec = ds.secondary_comp.trim();
                    if sec.is_empty() {
                        notes.push((
                            theme::error(dark),
                            "DC sweep: secondary component is required when nested family sweep is enabled.".into(),
                        ));
                    } else if !project.components.iter().any(|c| c.name == sec) {
                        notes.push((
                            theme::error(dark),
                            format!("DC sweep: secondary component '{sec}' was not found on the model map."),
                        ));
                    }
                    if ds.secondary_values.is_empty() {
                        notes.push((
                            theme::error(dark),
                            "DC sweep: enter at least one valid secondary sweep value.".into(),
                        ));
                    }
                }
            }
            StudyKind::RandomVibration => {
                if st.psd_points.is_empty() {
                    notes.push((theme::error(dark), "Random vibration: add at least one PSD breakpoint.".into()));
                } else {
                    if st.psd_points.iter().any(|p| p[0] <= 0.0) {
                        notes.push((
                            theme::error(dark),
                            "Random vibration: every PSD breakpoint frequency must be > 0 Hz.".into(),
                        ));
                    }
                    if st.psd_points.windows(2).any(|w| w[1][0] <= w[0][0]) {
                        notes.push((
                            theme::error(dark),
                            "Random vibration: PSD breakpoint frequencies must be strictly increasing.".into(),
                        ));
                    }
                }
                if st.psd_f_min < 0.0 || st.psd_f_max <= st.psd_f_min {
                    notes.push((
                        theme::error(dark),
                        "Random vibration: PSD band must satisfy 0 ≤ f_min < f_max.".into(),
                    ));
                }
                let ax_norm2 = st.psd_axis[0] * st.psd_axis[0]
                    + st.psd_axis[1] * st.psd_axis[1]
                    + st.psd_axis[2] * st.psd_axis[2];
                if ax_norm2 <= 0.0 || !ax_norm2.is_finite() {
                    notes.push((
                        theme::error(dark),
                        "Random vibration: excitation axis vector must be non-zero.".into(),
                    ));
                }
            }
            StudyKind::Frequency => {
                if st.f_min <= 0.0 || st.f_max < st.f_min {
                    notes.push((
                        theme::error(dark),
                        "Frequency sweep: frequency range must satisfy 0 < f_min ≤ f_max.".into(),
                    ));
                }
                if st.loss_factor < 0.0 {
                    notes.push((
                        theme::error(dark),
                        "Frequency sweep: structural loss factor η must be ≥ 0.".into(),
                    ));
                }
            }
            StudyKind::Buckling => {
                let has_load_comp = project.components.iter().any(|c| {
                    matches!(
                        c.kind.as_str(),
                        "force" | "pressure" | "fe_body_load" | "applied_torque" | "torque_source"
                    )
                });
                let g_norm2 = st.gravity[0] * st.gravity[0]
                    + st.gravity[1] * st.gravity[1]
                    + st.gravity[2] * st.gravity[2];
                if !has_load_comp && g_norm2 <= 0.0 {
                    notes.push((
                        theme::warn(dark),
                        "Buckling: no load components and zero gravity found — add an applied load or gravity before running.".into(),
                    ));
                }
            }
            StudyKind::Static => {}
            StudyKind::Modal => {}
        }
    }
    if let Some(msg) = pardiso_advice {
        notes.push((theme::warn(dark), format!("Solver tip: {msg}")));
    }
    if !st.restart_file.trim().is_empty() && !restart_file_exists_cached(&st.restart_file, false) {
        notes.push((theme::error(dark), "Restart checkpoint file is missing on disk.".into()));
    }
    notes
}

/// Renders the `Study → Solver and time` setup page.
pub fn run_setup_with_status(
    ui: &mut egui::Ui,
    project: &mut Project,
    completed_cases: &BTreeSet<usize>,
    doc_id: u64,
) -> bool {
    viewkit::page_column(ui, |ui| run_setup_page(ui, project, completed_cases, doc_id))
}

fn run_setup_page(
    ui: &mut egui::Ui,
    project: &mut Project,
    completed_cases: &BTreeSet<usize>,
    doc_id: u64,
) -> bool {
    let mut changed = false;
    let _dark = ui.visuals().dark_mode;
    let scope = omp::scope::RunScope::of(project);
    let _ = _dark;

    let mc_status = if !scope.mech {
        String::new()
    } else if !omp::chrono::multicore_available() {
        "This build has no Chrono::Multicore; using standard ChSystem (OpenMP-parallel FEA and collision).".to_string()
    } else if omp::assemble::use_multicore(project) {
        "Using ChSystemMulticore (parallel collision detection and solver).".to_string()
    } else {
        match omp::assemble::multicore_compatible(project) {
            Ok(n) => format!(
                "Standard ChSystem ({n} colliding bodies; Auto enables Chrono::Multicore from {}).",
                omp::assemble::MULTICORE_AUTO_BODIES
            ),
            Err(e) => format!("Standard ChSystem: {e}"),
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
    let phys = detect_physics(project, &scope);
    let worker_line = worker_status::active_line(&ui.ctx().clone());

    viewkit::page_header(ui, "Solver and time", "Analysis type, solver, and physics settings shared by all cases.");

    if scope.empty {
        viewkit::status_banner(
            ui,
            viewkit::Severity::Info,
            "Model map is empty — settings will apply once components are added.",
        );
        ui.add_space(8.0);
    } else if scope.has_study() && !scope.allows(project.study.kind) {
        if let Some(&first_allowed) = scope.study_kinds().first() {
            let msg = format!(
                "Study type '{}' is not supported by the current components on the map.",
                project.study.kind.name()
            );
            viewkit::status_banner(ui, viewkit::Severity::Warn, &msg);
            ui.add_space(4.0);
            if ui.button(format!("Switch to {}", first_allowed.name())).clicked() {
                project.study.kind = first_allowed;
                changed = true;
            }
            ui.add_space(8.0);
        }
    }

    let avail_w = ui.available_width();
    let wide = avail_w >= WIDE_BREAKPOINT;

    if wide {
        let main_w = (avail_w - RAIL_WIDTH - COL_GAP).max(520.0);
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = COL_GAP;
            ui.allocate_ui_with_layout(
                egui::vec2(main_w, ui.available_height()),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt(("runsetup_main_scroll", doc_id))
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_width((main_w - 10.0).max(400.0));
                            changed |= run_setup_cards(
                                ui,
                                project,
                                completed_cases,
                                &scope,
                                &phys,
                                min_dt,
                                &mc_status,
                                &pardiso_advice,
                                &sweep_comps,
                                doc_id,
                            );
                        });
                },
            );
            ui.allocate_ui_with_layout(
                egui::vec2(RAIL_WIDTH, ui.available_height()),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt(("runsetup_rail_scroll", doc_id))
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.set_width((RAIL_WIDTH - 4.0).max(200.0));
                            run_summary_rail(
                                ui,
                                project,
                                completed_cases,
                                &scope,
                                &phys,
                                min_dt,
                                &pardiso_advice,
                                worker_line.as_deref(),
                            );
                        });
                },
            );
        });
    } else {
        let col_w = avail_w;
        egui::ScrollArea::vertical()
            .id_salt(("runsetup_scroll_narrow", doc_id))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_width((col_w - 10.0).max(280.0));
                changed |= run_setup_cards(
                    ui,
                    project,
                    completed_cases,
                    &scope,
                    &phys,
                    min_dt,
                    &mc_status,
                    &pardiso_advice,
                    &sweep_comps,
                    doc_id,
                );
                ui.add_space(4.0);
                run_summary_rail(
                    ui,
                    project,
                    completed_cases,
                    &scope,
                    &phys,
                    min_dt,
                    &pardiso_advice,
                    worker_line.as_deref(),
                );
            });
    }

    changed
}

#[allow(clippy::too_many_arguments)]
fn run_setup_cards(
    ui: &mut egui::Ui,
    project: &mut Project,
    completed_cases: &BTreeSet<usize>,
    scope: &omp::scope::RunScope,
    phys: &DetectedPhysics,
    min_dt: f64,
    mc_status: &str,
    pardiso_advice: &Option<String>,
    sweep_comps: &[(String, String, Vec<String>)],
    doc_id: u64,
) -> bool {
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let highest_freq = omp::validate::highest_periodic_frequency(project);
    let active_cases = project.cases.cases.iter().filter(|c| c.active).count();
    let inline_notes = collect_run_validation_notes(project, scope, phys, min_dt, pardiso_advice, active_cases, dark);
    let (cases_setup, st) = (&mut project.cases, &mut project.study);

    // ------------------------------------------------------------------ Active cases card
    if cases_setup.cases.len() > 1 {
        let total = cases_setup.cases.len();
        let active_n = cases_setup.cases.iter().filter(|c| c.active).count();
        let any_completed = (0..total).any(|i| completed_cases.contains(&i));
        let sub = format!("{active_n} of {total} active");
        viewkit::card(ui, "Active cases", Some(&sub), |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui
                    .small_button("Enable all")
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
                        .on_hover_text(
                            "Disable cases that already have unmodified results so they are preserved without re-running",
                        )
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
            ui.add_space(6.0);
            subtle_rule(ui);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                ui.spacing_mut().item_spacing.y = 4.0;
                for (i, c) in cases_setup.cases.iter_mut().enumerate() {
                    let label = if c.name.trim().is_empty() { format!("Case {}", i + 1) } else { c.name.clone() };
                    let has_res = completed_cases.contains(&i);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if ui.checkbox(&mut c.active, label).changed() {
                            changed = true;
                        }
                        if has_res {
                            egui::Frame::new()
                                .fill(theme::success_bg(dark))
                                .corner_radius(theme::r_sm())
                                .inner_margin(egui::Margin::symmetric(5, 1))
                                .show(ui, |ui| {
                                    ui.label(RichText::new("has result").size(11.0).color(theme::success(dark)))
                                        .on_hover_text(
                                            "Unmodified result already exists — disable this case to preserve it without re-running",
                                        );
                                });
                        }
                    });
                }
            });
        });
        ui.add_space(10.0);
    }

    // ------------------------------------------------------------------ Study type & span card
    if scope.has_study() || scope.empty {
        viewkit::card(
            ui,
            "Study type and span",
            Some("Analysis type, time or frequency span, and multi-rate stepping"),
            |ui| {
                form_row(ui, "Study type", omp::docs::study_help("kind"), |ui| {
                    let combo_w = (ui.available_width() - 8.0).clamp(160.0, 260.0);
                    let allowed_kinds: Vec<StudyKind> =
                        if scope.empty { StudyKind::ALL.to_vec() } else { scope.study_kinds() };
                    egui::ComboBox::from_id_salt("study").selected_text(st.kind.name()).width(combo_w).show_ui(
                        ui,
                        |ui| {
                            for k in allowed_kinds {
                                changed |= ui.selectable_value(&mut st.kind, k, k.name()).changed();
                            }
                        },
                    );
                });

                match st.kind {
                    StudyKind::Transient => {
                        form_row(ui, "End time", omp::docs::study_help("t_end"), |ui| {
                            changed |= run_time(ui, &mut st.units, "t_end", &mut st.t_end, false, min_dt);
                        });
                        for (l, k, v) in [
                            ("Time step", "dt", &mut st.dt),
                            ("Output interval", "out_dt", &mut st.out_dt),
                        ] {
                            form_row(ui, l, omp::docs::study_help(k), |ui| {
                                changed |= run_step(ui, &mut st.units, k, v, false, min_dt);
                            });
                        }
                        form_note(
                            ui,
                            &format!(
                                "Scientific notation is accepted (e.g. 1e-6). Toggle Δt / f next to the unit selector to enter as frequency (GHz, MHz, kHz, Hz). Smallest allowed time step: {} s.",
                                omp::model::fmt_sci(min_dt)
                            ),
                            theme::ink_muted(dark),
                        );
                        let (n, n_frames, sub_mech, _) = estimate_transient_counts(st, min_dt);
                        let dt_macro = st.dt.max(min_dt);
                        let summary = if sub_mech && st.out_dt < dt_macro * (1.0 - 1e-9) {
                            format!("{n:.0} macro steps · ≈ {n_frames:.0} output frames (sub-macro via mechanics substep)")
                        } else {
                            format!("{n:.0} steps · ≈ {n_frames:.0} output frames")
                        };
                        form_note(ui, &summary, theme::ink_secondary(dark));
                        if let Some(hf) = &highest_freq {
                            let f_max = hf.freq_hz;
                            let f_nyq = 2.0 * f_max;
                            let f_rec = 10.0 * f_max;
                            let t_out = if st.out_dt > 0.0 { st.out_dt } else { st.dt };
                            let dt_spp = if st.dt > 0.0 { 1.0 / (f_max * st.dt) } else { f64::INFINITY };
                            let out_spp = if t_out > 0.0 { 1.0 / (f_max * t_out) } else { f64::INFINITY };
                            let is_circuit = omp::circuit::is_circuit(&hf.comp_kind);
                            let solver_viol = !is_circuit && dt_spp < 2.0 - 1e-9;
                            let solver_coarse = !is_circuit && !solver_viol && dt_spp < 10.0 - 1e-9;
                            let out_viol = out_spp < 2.0 - 1e-9;
                            if solver_viol || out_viol {
                                form_note(
                                    ui,
                                    &format!(
                                        "⚠ Nyquist warning: highest {} frequency is {} ('{}', Nyquist > {}). Current stepping ({}) aliases — use Δt ≤ {} s (≥ {} for 10 steps/period).",
                                        hf.label,
                                        omp::validate::fmt_freq_hz(f_max),
                                        hf.comp_name,
                                        omp::validate::fmt_freq_hz(f_nyq),
                                        if solver_viol {
                                            format!("dt = {}", omp::validate::fmt_freq_hz(1.0 / st.dt))
                                        } else {
                                            format!("output = {}", omp::validate::fmt_freq_hz(1.0 / t_out))
                                        },
                                        omp::model::fmt_sci(0.1 / f_max),
                                        omp::validate::fmt_freq_hz(f_rec),
                                    ),
                                    theme::warn(dark),
                                );
                            } else if solver_coarse {
                                form_note(
                                    ui,
                                    &format!(
                                        "Nyquist check: highest {} frequency is {} ('{}'). Current dt gives {:.1} steps/period; ≥ 10 steps/period (≤ {} s / ≥ {}) is recommended.",
                                        hf.label,
                                        omp::validate::fmt_freq_hz(f_max),
                                        hf.comp_name,
                                        dt_spp,
                                        omp::model::fmt_sci(0.1 / f_max),
                                        omp::validate::fmt_freq_hz(f_rec),
                                    ),
                                    theme::warn(dark),
                                );
                            } else {
                                form_note(
                                    ui,
                                    &format!(
                                        "Nyquist OK: highest {} frequency {} ('{}', Nyquist {}).",
                                        hf.label,
                                        omp::validate::fmt_freq_hz(f_max),
                                        hf.comp_name,
                                        omp::validate::fmt_freq_hz(f_nyq),
                                    ),
                                    theme::ink_muted(dark),
                                );
                            }
                        }
                    }
                    StudyKind::Static => {
                        if scope.mech {
                            form_row(ui, "Nonlinear (Newton)", omp::docs::study_help("static_nonlinear"), |ui| {
                                changed |= ui
                                    .checkbox(&mut st.static_nonlinear, "Iterate on the nonlinear equations (off: linear solve)")
                                    .changed();
                            });
                            form_row(ui, "Continuation", omp::docs::study_help("static_continuation"), |ui| {
                                egui::ComboBox::from_id_salt("static_continuation")
                                    .selected_text(st.static_continuation.name())
                                    .show_ui(ui, |ui| {
                                        for c in omp::model::StaticContinuation::ALL {
                                            changed |= ui
                                                .selectable_value(&mut st.static_continuation, c, c.name())
                                                .changed();
                                        }
                                    });
                            });
                            if st.static_continuation == omp::model::StaticContinuation::ArcLength {
                                form_row(ui, "Final load factor", omp::docs::study_help("arc_lambda_end"), |ui| {
                                    changed |= num_edit(ui, &mut st.arc_lambda_end);
                                });
                                form_row(ui, "First load increment", omp::docs::study_help("arc_dlambda"), |ui| {
                                    changed |= num_edit_range(ui, &mut st.arc_dlambda, 0.0, f64::INFINITY);
                                });
                                form_row(ui, "Maximum steps", omp::docs::study_help("arc_steps"), |ui| {
                                    changed |= numfield::bounded_drag(ui, &mut st.arc_steps, 1.0, 10000.0, |dv| dv)
                                        .changed();
                                });
                            }
                        }
                        if scope.circuit || scope.thermal {
                            let note = match (scope.circuit, scope.thermal) {
                                (true, true) => {
                                    "Circuit: DC operating point (capacitors open, inductors shorted); heat network: steady heat balance."
                                }
                                (true, false) => "Circuit: DC operating point (capacitors open, inductors shorted).",
                                _ => "Heat network: steady heat balance (without FE coupling).",
                            };
                            form_note(ui, note, theme::ink_muted(dark));
                        }
                        if scope.sweep(StudyKind::Static) {
                            changed |= sweep_rows(ui, st, "Acoustic frequency range");
                        }
                    }
                    StudyKind::Modal => {
                        form_row(ui, "Number of modes", omp::docs::study_help("n_modes"), |ui| {
                            changed |= numfield::bounded_drag(ui, &mut st.n_modes, 1.0, 200.0, |dv| dv).changed();
                        });
                        form_row(ui, "Damped modes", omp::docs::study_help("damped_modal"), |ui| {
                            changed |= ui
                                .checkbox(&mut st.damped_modal, "ChModalSolverDamped (complex modes, damping ratios)")
                                .changed();
                        });
                        form_row(ui, "Static pre-load", omp::docs::study_help("modal_preload"), |ui| {
                            changed |= ui
                                .checkbox(&mut st.modal_preload, "Solve static equilibrium first (gravity and loads)")
                                .changed();
                        });
                        if scope.sweep(StudyKind::Modal) {
                            changed |= sweep_rows(ui, st, "Acoustic frequency range");
                        }
                    }
                    StudyKind::Buckling => {
                        form_row(ui, "Number of load factors", omp::docs::study_help("n_modes"), |ui| {
                            changed |= numfield::bounded_drag(ui, &mut st.n_modes, 1.0, 200.0, |dv| dv).changed();
                        });
                        form_note(
                            ui,
                            "All applied loads (forces, pressures, body loads, torques) and gravity are scaled together by the buckling load factor λ.",
                            theme::ink_muted(dark),
                        );
                    }
                    StudyKind::Frequency => {
                        changed |= sweep_rows(ui, st, "Frequency range");
                        if scope.mech {
                            form_row(ui, "Structural loss factor η", omp::docs::study_help("loss_factor"), |ui| {
                                changed |= num_edit_range(ui, &mut st.loss_factor, 0.0, f64::INFINITY);
                                ui.label(
                                    RichText::new(format!(
                                        "(≈ damping ratio {} at resonance)",
                                        omp::model::fmt_num(st.loss_factor / 2.0)
                                    ))
                                    .small()
                                    .color(theme::ink_muted(dark)),
                                );
                            });
                            form_row(ui, "Static pre-load", omp::docs::study_help("modal_preload"), |ui| {
                                changed |= ui
                                    .checkbox(
                                        &mut st.modal_preload,
                                        "Linearize about static equilibrium (gravity and constant loads)",
                                    )
                                    .changed();
                            });
                        }
                    }
                    StudyKind::RandomVibration => {
                        form_row(ui, "Number of modes", omp::docs::study_help("n_modes"), |ui| {
                            changed |= numfield::bounded_drag(ui, &mut st.n_modes, 1.0, 200.0, |dv| dv).changed();
                        });
                        form_row(ui, "Damped modes", omp::docs::study_help("damped_modal"), |ui| {
                            changed |= ui
                                .checkbox(&mut st.damped_modal, "ChModalSolverDamped (complex modes, damping ratios)")
                                .changed();
                        });
                        form_row(ui, "Static pre-load", omp::docs::study_help("modal_preload"), |ui| {
                            changed |= ui
                                .checkbox(&mut st.modal_preload, "Solve static equilibrium first (gravity and loads)")
                                .changed();
                        });
                        form_row(
                            ui,
                            "PSD frequency range",
                            "Lower and upper frequency bounds [Hz] of the random vibration PSD integration.",
                            |ui| {
                                let mut d = unit_get(&st.units, "psd_f_range");
                                let before = d.clone();
                                let (a, b) = display_affine("Hz", &d);
                                let u = shown_unit("Hz", &d);
                                changed |= numfield::checked_aff_unit(
                                    ui,
                                    &mut st.psd_f_min,
                                    a,
                                    b,
                                    1e-3,
                                    0.0,
                                    f64::INFINITY,
                                    true,
                                    &u,
                                )
                                .changed();
                                ui.label("…");
                                changed |= numfield::checked_aff_unit(
                                    ui,
                                    &mut st.psd_f_max,
                                    a,
                                    b,
                                    1e-3,
                                    1e-6,
                                    f64::INFINITY,
                                    false,
                                    &u,
                                )
                                .changed();
                                unit_selector(ui, "rs_u_psd_f_range", "Hz", &mut d);
                                changed |= unit_put(&mut st.units, "psd_f_range", d, &before);
                            },
                        );
                        form_row(
                            ui,
                            "PSD frequency points",
                            "Baseline frequency grid count (augmented automatically around modal resonances).",
                            |ui| {
                                changed |= numfield::bounded_drag(ui, &mut st.psd_n_freqs, 10.0, 10_000.0, |dv| dv)
                                    .changed();
                            },
                        );
                        form_row(
                            ui,
                            "Modal damping ratio ζ",
                            "Modal viscous damping ratio ζ used when damped modes are disabled or have zero damping.",
                            |ui| {
                                changed |= num_edit_range(ui, &mut st.psd_damping, 0.0, 1.0);
                            },
                        );
                        form_row(
                            ui,
                            "Excitation axis",
                            "Base excitation direction vector [x, y, z] (normalized automatically).",
                            |ui| {
                                for (i, lbl) in ["x", "y", "z"].iter().enumerate() {
                                    ui.label(RichText::new(*lbl).color(theme::ink_muted(dark)));
                                    changed |= num_edit(ui, &mut st.psd_axis[i]);
                                }
                            },
                        );
                        form_row(
                            ui,
                            "Input ASD unit",
                            "Ordinate unit of the base-acceleration PSD breakpoints.",
                            |ui| {
                                changed |= viewkit::segmented(
                                    ui,
                                    &mut st.psd_unit,
                                    &[(PsdInputUnit::G2PerHz, "g²/Hz"), (PsdInputUnit::AccelSi2PerHz, "(m/s²)²/Hz")],
                                );
                            },
                        );
                        form_row(
                            ui,
                            "PSD breakpoints",
                            "Log-log piecewise power-law breakpoints [f (Hz), ASD] defining the base-acceleration spectrum.",
                            |ui| {
                                ui.vertical(|ui| {
                                    let unit_lbl = match st.psd_unit {
                                        PsdInputUnit::G2PerHz => "g²/Hz",
                                        PsdInputUnit::AccelSi2PerHz => "(m/s²)²/Hz",
                                    };
                                    if st.psd_points.is_empty() {
                                        ui.label(
                                            RichText::new("No breakpoints (add at least one [f, ASD] pair).")
                                                .small()
                                                .color(theme::ink_muted(dark)),
                                        );
                                    } else {
                                        let f_lo = st.psd_points.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
                                        let f_hi = st.psd_points.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
                                        ui.label(
                                            RichText::new(format!(
                                                "{}, {}–{} Hz ({unit_lbl})",
                                                viewkit::plural(st.psd_points.len(), "point"),
                                                omp::model::fmt_num(f_lo),
                                                omp::model::fmt_num(f_hi),
                                            ))
                                            .small()
                                            .color(theme::ink_muted(dark)),
                                        );
                                    }
                                    let mut remove_idx: Option<usize> = None;
                                    for (i, pt) in st.psd_points.iter_mut().enumerate() {
                                        ui.push_id(("psd_pt", i), |ui| {
                                            ui.horizontal(|ui| {
                                                ui.label(RichText::new("f").color(theme::ink_muted(dark)));
                                                changed |= num_edit_range(ui, &mut pt[0], 1e-6, f64::INFINITY);
                                                ui.label(RichText::new("Hz").small().color(theme::ink_muted(dark)));
                                                ui.label(RichText::new("ASD").color(theme::ink_muted(dark)));
                                                changed |= num_edit_range(ui, &mut pt[1], 0.0, f64::INFINITY);
                                                if viewkit::row_action(ui, super::super::icons::ui::TRASH, "Remove breakpoint").clicked() {
                                                    remove_idx = Some(i);
                                                }
                                            });
                                        });
                                    }
                                    if let Some(i) = remove_idx {
                                        st.psd_points.remove(i);
                                        changed = true;
                                    }
                                    ui.horizontal(|ui| {
                                        if ui.small_button("+ Add point").clicked() {
                                            let next_pt = match st.psd_points.last() {
                                                Some(&[f, a]) => [(f * 2.0).max(f + 10.0), a],
                                                None => [st.psd_f_min.max(20.0), 0.01],
                                            };
                                            st.psd_points.push(next_pt);
                                            changed = true;
                                        }
                                        if st.psd_points.is_empty()
                                            && ui.small_button("+ Flat PSD preset (0.01 g²/Hz, 20–2000 Hz)").clicked()
                                        {
                                            st.psd_unit = PsdInputUnit::G2PerHz;
                                            st.psd_f_min = 20.0;
                                            st.psd_f_max = 2000.0;
                                            st.psd_points = vec![[20.0, 0.01], [2000.0, 0.01]];
                                            changed = true;
                                        }
                                        if st.psd_points.len() >= 2 && ui.small_button("Sort by f").clicked() {
                                            st.psd_points.sort_by(|a, b| a[0].total_cmp(&b[0]));
                                            changed = true;
                                        }
                                    });
                                });
                            },
                        );
                    }
                    StudyKind::DcSweep => {
                        let ds = &mut st.dc_sweep;
                        let is_sweep_comp = |kind: &str| {
                            library::is_kind_family(kind, "circuit") || matches!(kind, "mag_mmf" | "mag_winding")
                        };
                        form_row(ui, "Primary component", "Circuit or magnetic excitation component whose attribute is swept.", |ui| {
                            changed |= ui
                                .add(egui::TextEdit::singleline(&mut ds.primary_comp).desired_width(140.0).hint_text("e.g. Vgs"))
                                .changed();
                            egui::ComboBox::from_id_salt("dc_pri_comp")
                                .selected_text("Pick…")
                                .width(86.0)
                                .show_ui(ui, |ui| {
                                    for (name, kind, attrs) in sweep_comps {
                                        if is_sweep_comp(kind)
                                            && ui.selectable_label(ds.primary_comp == *name, name).clicked()
                                        {
                                            ds.primary_comp = name.clone();
                                            if let Some(first_attr) = attrs.first() {
                                                ds.primary_attr = first_attr.clone();
                                            }
                                            changed = true;
                                        }
                                    }
                                });
                        });
                        form_row(ui, "Primary attribute", "Numeric attribute key on the primary component.", |ui| {
                            changed |= ui
                                .add(egui::TextEdit::singleline(&mut ds.primary_attr).desired_width(140.0).hint_text("dc"))
                                .changed();
                            if let Some((_, _, attrs)) = sweep_comps.iter().find(|(n, _, _)| *n == ds.primary_comp)
                                && !attrs.is_empty()
                            {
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
                        form_row(ui, "Sweep range", "Start and stop values of the primary DC sweep.", |ui| {
                            changed |= num_edit(ui, &mut ds.start);
                            ui.label("…");
                            changed |= num_edit(ui, &mut ds.stop);
                        });
                        form_row(ui, "Points and spacing", "Number of DC operating points and spacing.", |ui| {
                            changed |= numfield::bounded_drag(ui, &mut ds.steps, 2.0, 2000.0, |dv| dv).changed();
                            changed |= viewkit::segmented(ui, &mut ds.log, &[(false, "Linear"), (true, "Logarithmic")]);
                        });
                        form_row(ui, "Secondary sweep", "Enable a nested parametric family sweep.", |ui| {
                            changed |= ui.checkbox(&mut ds.secondary_enabled, "Nested family sweep").changed();
                        });
                        if ds.secondary_enabled {
                            form_row(ui, "Secondary component", "Circuit or magnetic excitation component stepped for the outer family.", |ui| {
                                changed |= ui
                                    .add(
                                        egui::TextEdit::singleline(&mut ds.secondary_comp)
                                            .desired_width(140.0)
                                            .hint_text("e.g. Vgs"),
                                    )
                                    .changed();
                                egui::ComboBox::from_id_salt("dc_sec_comp")
                                    .selected_text("Pick…")
                                    .width(86.0)
                                    .show_ui(ui, |ui| {
                                        for (name, kind, attrs) in sweep_comps {
                                            if is_sweep_comp(kind)
                                                && ui.selectable_label(ds.secondary_comp == *name, name).clicked()
                                            {
                                                ds.secondary_comp = name.clone();
                                                if let Some(first_attr) = attrs.first() {
                                                    ds.secondary_attr = first_attr.clone();
                                                }
                                                changed = true;
                                            }
                                        }
                                    });
                            });
                            form_row(ui, "Secondary attribute", "Attribute key on the secondary component.", |ui| {
                                changed |= ui
                                    .add(
                                        egui::TextEdit::singleline(&mut ds.secondary_attr)
                                            .desired_width(140.0)
                                            .hint_text("dc"),
                                    )
                                    .changed();
                                if let Some((_, _, attrs)) = sweep_comps.iter().find(|(n, _, _)| *n == ds.secondary_comp)
                                    && !attrs.is_empty()
                                {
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
                            form_row(ui, "Secondary values", "Comma-separated list of values for the outer sweep.", |ui| {
                                let buf_id = egui::Id::unique(("dc_sec_vals_buf", doc_id));
                                let w = (ui.available_width() - 8.0).clamp(140.0, 260.0);
                                let fmt_list = |vals: &[f64]| {
                                    vals.iter()
                                        .map(|v| omp::model::fmt_num(*v))
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                };
                                let (mut text, last_vals): (String, Vec<f64>) = ui
                                    .data(|d| d.get_temp(buf_id))
                                    .unwrap_or_else(|| (fmt_list(&ds.secondary_values), ds.secondary_values.clone()));
                                if last_vals != ds.secondary_values {
                                    text = fmt_list(&ds.secondary_values);
                                }
                                let resp = ui
                                    .add(
                                        egui::TextEdit::singleline(&mut text)
                                            .desired_width(w)
                                            .hint_text("e.g. 0.6, 0.9, 1.2"),
                                    )
                                    .on_hover_text("Comma-separated numbers, e.g. 0.6, 0.9, 1.2, 1.5, 1.8");
                                let parsed = numfield::parse_f64_list(&text);
                                let err_msg = match &parsed {
                                    Ok(vals) if !vals.is_empty() => None,
                                    Ok(_) => Some("Enter at least one number.".to_string()),
                                    Err(bad) => Some(format!("\"{bad}\" is not a valid number.")),
                                };
                                if let Ok(vals) = parsed
                                    && !vals.is_empty()
                                    && (resp.changed() || resp.lost_focus())
                                    && vals != ds.secondary_values
                                {
                                    ds.secondary_values = vals;
                                    changed = true;
                                }
                                if let Some(msg) = err_msg {
                                    let stroke = egui::Stroke::new(1.5, theme::error(dark));
                                    ui.painter().rect_stroke(resp.rect, 2.0, stroke, egui::StrokeKind::Outside);
                                    resp.on_hover_text(msg);
                                }
                                ui.data_mut(|d| d.insert_temp(buf_id, (text, ds.secondary_values.clone())));
                            });
                        }
                    }
                }

                // Time stepping mode & per-physics multi-rate stepping (transient)
                if st.kind == StudyKind::Transient
                    && (phys.has_mech
                        || phys.has_cfd
                        || phys.has_thermal
                        || phys.has_gas
                        || phys.has_hyd
                        || phys.has_refrig
                        || phys.has_mag
                        || phys.has_control
                        || !st.substeps.is_default())
                {
                    ui.add_space(4.0);
                    subtle_rule(ui);
                    form_row(
                        ui,
                        "Time stepping",
                        "Global multi-rate co-simulation scheduler: Auto-adaptive (physics-aware stepping, FEA hibernation, H211b thermal control, async CFD overlap, and power-bond monitoring), Fixed, or Custom multi-rate.",
                        |ui| {
                            egui::ComboBox::from_id_salt("rs_stepping_mode")
                                .selected_text(st.substeps.mode.name())
                                .show_ui(ui, |ui| {
                                    for m in omp::model::SteppingMode::ALL {
                                        if ui.selectable_label(st.substeps.mode == m, m.name()).clicked()
                                            && st.substeps.mode != m
                                        {
                                            st.substeps.mode = m;
                                            changed = true;
                                        }
                                    }
                                });
                        },
                    );
                    if st.substeps.mode != omp::model::SteppingMode::Fixed {
                        form_row(ui, "Accuracy preset", "Tolerance preset for adaptive multi-rate controllers.", |ui| {
                            egui::ComboBox::from_id_salt("rs_accuracy_preset")
                                .selected_text(st.substeps.accuracy.name())
                                .show_ui(ui, |ui| {
                                    for a in omp::model::AccuracyPreset::ALL {
                                        if ui.selectable_label(st.substeps.accuracy == a, a.name()).clicked()
                                            && st.substeps.accuracy != a
                                        {
                                            st.substeps.accuracy = a;
                                            changed = true;
                                        }
                                    }
                                });
                            let (dt_tol, v_imp, eps_e) = st.substeps.accuracy_tols();
                            ui.label(
                                RichText::new(format!(
                                    "ΔT ≤ {dt_tol} K, v_imp = {v_imp} m/s, ε_E ≤ {:.1}%",
                                    eps_e * 100.0
                                ))
                                .small()
                                .color(theme::ink_muted(dark)),
                            );
                        });
                    }
                    let has_custom_per_physics = st.substeps.mode == omp::model::SteppingMode::CustomMultiRate
                        || st.substeps.mech_dt > 0.0
                        || st.substeps.cfd_dt > 0.0
                        || st.substeps.thermal_dt > 0.0
                        || st.substeps.gas_dt > 0.0
                        || st.substeps.hyd_dt > 0.0
                        || st.substeps.refrig_dt > 0.0
                        || st.substeps.mag_dt > 0.0
                        || st.substeps.control_dt > 0.0
                        || st.substeps.sph_dt > 0.0
                        || st.substeps.mpm_dt > 0.0
                        || st.substeps.adaptive_mech
                        || st.substeps.adaptive_thermal
                        || st.substeps.async_cfd
                        || st.substeps.power_bond_monitor;
                    egui::CollapsingHeader::new(theme::semibold("Per-physics time steps (multi-rate)").size(12.5))
                        .id_salt("rs_multirate_hdr")
                        .default_open(has_custom_per_physics)
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(
                                    "Override individual physics domain cadences (0 follows Study dt) or tune per-controller options under Custom multi-rate.",
                                )
                                .small()
                                .color(theme::ink_muted(dark)),
                            );
                            ui.add_space(6.0);
                            if st.substeps.mode == omp::model::SteppingMode::CustomMultiRate {
                                form_row(ui, "Adaptive controllers", "Toggle individual adaptive co-simulation controllers.", |ui| {
                                    ui.vertical(|ui| {
                                        changed |= ui
                                            .checkbox(&mut st.substeps.adaptive_mech, "Adaptive mechanics / hibernation")
                                            .on_hover_text(
                                                "Activity-aware contact TOI / normal-velocity step adaptation and FEA quiescence hibernation.",
                                            )
                                            .changed();
                                        changed |= ui
                                            .checkbox(&mut st.substeps.adaptive_thermal, "Adaptive thermal (H211b)")
                                            .on_hover_text(
                                                "Söderlind H211b adaptive thermal substepping for Arrhenius reactions and PCM mushy zones.",
                                            )
                                            .changed();
                                        changed |= ui
                                            .checkbox(&mut st.substeps.async_cfd, "Async CPU/GPU CFD overlap")
                                            .on_hover_text(
                                                "Pipeline GPU LBM steps concurrently with CPU Chrono substeps when weakly coupled (added-mass ratio < 0.8).",
                                            )
                                            .changed();
                                        changed |= ui
                                            .checkbox(&mut st.substeps.power_bond_monitor, "Power-bond energy monitor")
                                            .on_hover_text(
                                                "Interface energy residual monitor with automatic ZOH order-drop guardrail.",
                                            )
                                            .changed();
                                    });
                                });
                            }
                            let dt_macro = st.dt.max(min_dt);
                            let rows: [(bool, bool, &str, &str, &mut f64); 8] = [
                                (phys.has_mech || st.substeps.mech_dt > 0.0, false, "sub_mech_dt", "Mechanics / Contact / DEM", &mut st.substeps.mech_dt),
                                (phys.has_cfd || st.substeps.cfd_dt > 0.0, true, "sub_cfd_dt", "CFD exchange", &mut st.substeps.cfd_dt),
                                (phys.has_thermal || st.substeps.thermal_dt > 0.0, true, "sub_thermal_dt", "Thermal network", &mut st.substeps.thermal_dt),
                                (phys.has_gas || st.substeps.gas_dt > 0.0, true, "sub_gas_dt", "Gas dynamics", &mut st.substeps.gas_dt),
                                (phys.has_hyd || st.substeps.hyd_dt > 0.0, true, "sub_hyd_dt", "Hydraulics", &mut st.substeps.hyd_dt),
                                (phys.has_refrig || st.substeps.refrig_dt > 0.0, true, "sub_refrig_dt", "Refrigerant", &mut st.substeps.refrig_dt),
                                (phys.has_mag || st.substeps.mag_dt > 0.0, true, "sub_mag_dt", "Magnetics", &mut st.substeps.mag_dt),
                                (phys.has_control || st.substeps.control_dt > 0.0, true, "sub_control_dt", "Control blocks", &mut st.substeps.control_dt),
                            ];
                            for (show_row, allow_coarse, ukey, label, val) in rows {
                                if !show_row {
                                    continue;
                                }
                                form_row(ui, label, "Explicit time step for this physics domain (0 = follow Study dt). Toggle Δt / f to enter as frequency.", |ui| {
                                    changed |= run_step(ui, &mut st.units, ukey, val, true, min_dt);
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
                                    ui.label(RichText::new(badge).small().color(theme::ink_muted(dark)));
                                });
                            }
                            if !st.substeps.is_default() {
                                ui.add_space(4.0);
                                if ui
                                    .small_button("Reset stepping to defaults")
                                    .on_hover_text("Restore Auto-adaptive (Standard) stepping and clear per-physics overrides")
                                    .clicked()
                                {
                                    st.substeps = omp::model::PhysicsSteps::default();
                                    changed = true;
                                }
                            }
                        });
                }

                // Study-specific informational hints
                if st.kind == StudyKind::Frequency {
                    let mut hints: Vec<&str> = vec![];
                    if scope.mech {
                        hints.push("Loads are harmonic: Force / Moment, Pressure and torque components take an amplitude and phase. Results include amplitude and phase spectra and operating deflection shapes at response peaks.");
                    }
                    if scope.circuit {
                        hints.push("Circuit: small-signal AC sweep around the DC operating point from AC magnitude and phase of sources.");
                    }
                    if scope.gas {
                        hints.push("Gas dynamics: plane-wave acoustics of the network linearized about its initial state (requires an Acoustic Source).");
                    }
                    if scope.wbm {
                        hints.push("Acoustics (WBM) analyses run at these frequencies.");
                    }
                    if !hints.is_empty() {
                        ui.add_space(4.0);
                        ui.label(RichText::new(hints.join(" ")).small().color(theme::ink_muted(dark)));
                    }
                }
                if st.kind == StudyKind::RandomVibration {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "Modal base-acceleration random vibration (PSD): extracts constrained modes, integrates response PSD spectra over the frequency band, and reports 1σ RMS displacement, velocity, acceleration, and spectral fatigue metrics.",
                        )
                        .small()
                        .color(theme::ink_muted(dark)),
                    );
                }
                if scope.gas {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "Gas dynamics settings (mechanism, ambient state, CFL number, kinetics tolerances) are attributes of the Gas Setup component.",
                        )
                        .small()
                        .color(theme::ink_muted(dark)),
                    );
                }
            },
        );
        ui.add_space(10.0);
    }

    // ------------------------------------------------------------------ Integrator & tolerances card
    if scope.mech {
        viewkit::card(
            ui,
            "Integrator and tolerances",
            Some("Time integration, Newton convergence, linear solver, and parallelism"),
            |ui| {
                if st.kind == StudyKind::Transient {
                    form_row(ui, "Integrator", omp::docs::study_help("integrator"), |ui| {
                        egui::ComboBox::from_id_salt("integ").selected_text(st.integrator.name()).show_ui(ui, |ui| {
                            for k in Integrator::ALL {
                                changed |= ui.selectable_value(&mut st.integrator, k, k.name()).changed();
                            }
                        });
                    });
                    if matches!(
                        st.integrator,
                        Integrator::Leapfrog | Integrator::EulerExplicitII | Integrator::EulerSemiImplicit
                    ) {
                        form_row(ui, "Diagonal lumping", omp::docs::study_help("explicit_lumping"), |ui| {
                            changed |= ui
                                .checkbox(&mut st.explicit_lumping, "Lump mass matrix (needed for FE parts)")
                                .changed();
                        });
                        if st.explicit_lumping {
                            let lump_help = format!(
                                "ck: {}\n\ncr: {}",
                                omp::docs::study_help("explicit_ck"),
                                omp::docs::study_help("explicit_cr")
                            );
                            form_row(ui, "Lumping ck / cr", &lump_help, |ui| {
                                changed |= num_edit(ui, &mut st.explicit_ck);
                                changed |= num_edit(ui, &mut st.explicit_cr);
                            });
                        }
                    }
                    form_row(ui, "Max. Newton iterations", omp::docs::study_help("max_iters"), |ui| {
                        changed |= numfield::bounded_drag(ui, &mut st.max_iters, 1.0, 200.0, |dv| dv).changed();
                    });
                    form_row(ui, "Abs. tolerance (0 = default)", omp::docs::study_help("tol"), |ui| {
                        changed |= num_edit_range(ui, &mut st.tol, 0.0, f64::INFINITY);
                        if matches!(st.integrator, Integrator::Hht | Integrator::Newmark) {
                            changed |= abs_tol_tag(
                                ui,
                                &mut st.tol,
                                0.0,
                                true,
                                &omp::model::fmt_sci(omp::model::DEFAULT_NEWTON_ABS_TOL),
                            );
                        } else if matches!(st.integrator, Integrator::EulerImplicit) {
                            changed |= abs_tol_tag(
                                ui,
                                &mut st.tol,
                                0.0,
                                true,
                                &omp::model::fmt_sci(omp::model::DEFAULT_EULER_NEWTON_ABS_TOL),
                            );
                        } else {
                            changed |= abs_tol_tag(ui, &mut st.tol, 0.0, true, "of the solver");
                        }
                    });
                }

                let cur = st.linear_solver();
                form_row(ui, "Linear solver", omp::docs::study_help("solver"), |ui| {
                    let cw = (ui.available_width() - 8.0).clamp(160.0, 260.0);
                    egui::ComboBox::from_id_salt("lin").selected_text(cur.label()).width(cw).show_ui(ui, |ui| {
                        for k in omp::model::LinearSolver::ALL {
                            let avail = k.available();
                            let label = if avail {
                                k.label().to_string()
                            } else {
                                format!("{} (not in this build)", k.label())
                            };
                            let resp = ui
                                .add_enabled(avail, egui::Button::selectable(cur == k, label))
                                .on_hover_text(k.detail())
                                .on_disabled_hover_text("This linear solver is not compiled into the current build.");
                            if avail && resp.clicked() {
                                st.solver = Some(k);
                                st.solver_qr = k == omp::model::LinearSolver::SparseQR;
                                changed = true;
                            }
                        }
                    });
                });
                let missing = if cur.available() { "" } else { " Not in this build: SparseLU is used instead." };
                form_note(ui, &format!("{}{missing}", cur.detail()), theme::ink_muted(dark));

                if let Some(msg) = pardiso_advice {
                    let label_w = form_label_w(ui);
                    ui.horizontal_wrapped(|ui| {
                        ui.add_space(label_w + 12.0);
                        ui.label(RichText::new(format!("Recommended: {msg}")).small().color(theme::warn(dark)));
                        if ui
                            .small_button(format!("Use {}", omp::model::LinearSolver::PardisoMkl.label()))
                            .on_hover_text("Switch the linear solver of this study while keeping all other settings")
                            .clicked()
                        {
                            st.solver = Some(omp::model::LinearSolver::PardisoMkl);
                            st.solver_qr = false;
                            changed = true;
                        }
                    });
                    ui.add_space(4.0);
                }

                if st.kind == StudyKind::Transient {
                    form_row(ui, "Multicore", omp::docs::study_help("multicore"), |ui| {
                        let mcw = (ui.available_width() - 8.0).clamp(160.0, 260.0);
                        egui::ComboBox::from_id_salt("mcore").selected_text(st.multicore.name()).width(mcw).show_ui(
                            ui,
                            |ui| {
                                for m in omp::model::MulticoreMode::ALL {
                                    changed |= ui.selectable_value(&mut st.multicore, m, m.name()).changed();
                                }
                            },
                        );
                        if !omp::chrono::multicore_available() {
                            ui.label(RichText::new("not in this build").small().color(theme::ink_muted(dark)));
                        }
                    });
                    if !mc_status.is_empty() {
                        form_note(ui, mc_status, theme::ink_muted(dark));
                    }
                }

                form_row(ui, "Threads (0 = auto)", omp::docs::study_help("threads"), |ui| {
                    changed |= numfield::bounded_drag(ui, &mut st.threads, 0.0, 256.0, |dv| dv).changed();
                });
            },
        );
        ui.add_space(10.0);
    }

    // ------------------------------------------------------------------ Global physics card
    if scope.bodies || scope.contact || scope.empty {
        viewkit::card(ui, "Global physics", Some("Gravity and contact settings applied to the model"), |ui| {
            if scope.bodies || scope.empty {
                form_row(ui, "Gravity", omp::docs::study_help("gravity"), |ui| {
                    let mut d = unit_get(&st.units, "gravity");
                    let before = d.clone();
                    // narrower, so that the three components and the unit stay on one line
                    ui.spacing_mut().interact_size.x = 72.0;
                    changed |= vec3_with_unit(ui, "rs_u_gravity", &mut st.gravity, "m/s²", &mut d);
                    changed |= unit_put(&mut st.units, "gravity", d, &before);
                });
            }
            if scope.contact {
                form_row(ui, "Contact method", omp::docs::study_help("contact_method"), |ui| {
                    let cw = (ui.available_width() - 8.0).clamp(180.0, 340.0);
                    egui::ComboBox::from_id_salt("cmethod")
                        .selected_text(st.contact_method.name())
                        .width(cw)
                        .show_ui(ui, |ui| {
                            for m in omp::model::ContactMethod::ALL {
                                if ui.selectable_label(st.contact_method == m, m.name()).clicked() {
                                    st.contact_method = m;
                                    changed = true;
                                }
                            }
                        });
                });
                let smc = st.contact_method == omp::model::ContactMethod::Smc;
                const SMC_HELP: &str = "Smooth contact model of all contacts. 'Stiff (implicit) contact' includes contact Jacobians in implicit integration: stable for stiff contacts at large steps; requires a direct solver; impacts lose restitution through numerical damping at coarse steps. Normal force model: Hertz, Hooke, Flores, or plain Coulomb. Unused with NSC.";
                form_row(ui, "Contact (SMC)", SMC_HELP, |ui| {
                    let group = ui.add_enabled_ui(smc, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            changed |= ui.checkbox(&mut st.stiff_contact, "Stiff (implicit) contact").changed();
                            egui::ComboBox::from_id_salt("cmodel")
                                .selected_text(st.contact_model.name())
                                .show_ui(ui, |ui| {
                                    for m in omp::model::ContactModel::ALL {
                                        if ui.selectable_label(st.contact_model == m, m.name()).clicked() {
                                            st.contact_model = m;
                                            changed = true;
                                        }
                                    }
                                });
                        });
                    });
                    group.response.on_disabled_hover_text("Set the contact method to SMC to use these");
                });
                const ENV_HELP: &str = "Envelope: distance at which contacts are detected before touching; margin: inner rounding of collision shapes. 0 = automatic (margin 2% of smallest half-dimension, clamped 0.1 mm to 10 mm; NSC envelope half of margin, clamped 1 mm to 30 mm; SMC has no envelope). Positive values apply to all bodies as given.";
                form_row(ui, "Collision envelope / margin", ENV_HELP, |ui| {
                    let mut d = unit_get(&st.units, "collision");
                    let before = d.clone();
                    let (a, b) = display_affine("m", &d);
                    let u = shown_unit("m", &d);
                    ui.label(RichText::new("env").small().color(theme::ink_muted(dark)));
                    changed |= numfield::checked_aff_unit(ui, &mut st.collision_envelope, a, b, 1e-4, 0.0, 1.0, false, &u)
                        .changed();
                    ui.label(RichText::new("margin").small().color(theme::ink_muted(dark)));
                    changed |= numfield::checked_aff_unit(ui, &mut st.collision_margin, a, b, 1e-4, 0.0, 1.0, false, &u)
                        .changed();
                    unit_selector(ui, "rs_u_collision", "m", &mut d);
                    changed |= unit_put(&mut st.units, "collision", d, &before);
                });
            }
        });
        ui.add_space(10.0);
    }

    // ------------------------------------------------------------------ Electrical circuit solver card
    if scope.circuit {
        viewkit::card(
            ui,
            "Electrical circuit solver",
            Some("Modified nodal analysis and switch integration settings"),
            |ui| {
                let transient = st.kind == StudyKind::Transient;
                let cs = &mut st.circuit;
                if transient {
                    form_row(ui, "Integration method", omp::docs::study_help("circuit_method"), |ui| {
                        for m in omp::model::CircuitMethod::ALL {
                            changed |= ui.selectable_value(&mut cs.method, m, m.name()).changed();
                        }
                    });
                    form_row(ui, "Step control", omp::docs::study_help("circuit_adaptive"), |ui| {
                        changed |= viewkit::segmented(ui, &mut cs.adaptive, &[(false, "Fixed step"), (true, "Adaptive")]);
                        changed |= ui
                            .checkbox(&mut cs.locate_events, "Locate switching instants")
                            .on_hover_text(omp::docs::study_help("circuit_events"))
                            .changed();
                    });
                    let step_lbl = if cs.adaptive {
                        "Initial / nominal step (0 = auto)"
                    } else {
                        "Circuit time step (0 = auto)"
                    };
                    form_row(ui, step_lbl, omp::docs::study_help("circuit_step"), |ui| {
                        changed |= run_step(ui, &mut st.units, "circuit_step", &mut cs.step, true, omp::model::MIN_CIRCUIT_STEP);
                    });
                    if cs.adaptive {
                        form_row(ui, "Step error tolerance (rel / abs)", omp::docs::study_help("circuit_lte"), |ui| {
                            changed |= num_edit_range(ui, &mut cs.lte_reltol, 1e-9, 1e-1);
                            changed |= num_edit_range(ui, &mut cs.lte_abstol, 1e-18, 1e-1);
                            let def_abs = omp::model::CircuitSettings::default().lte_abstol;
                            changed |= abs_tol_tag(ui, &mut cs.lte_abstol, def_abs, false, &omp::model::fmt_sci(def_abs));
                        });
                        form_row(ui, "Min / max step (0 = auto)", omp::docs::study_help("circuit_limits"), |ui| {
                            changed |= run_step(ui, &mut st.units, "circuit_min_step", &mut cs.min_step, true, omp::model::MIN_CIRCUIT_STEP);
                            changed |= run_step(ui, &mut st.units, "circuit_max_step", &mut cs.max_step, true, omp::model::MIN_CIRCUIT_STEP);
                        });
                    }
                    form_row(ui, "Steps per switching period", omp::docs::study_help("sw_points"), |ui| {
                        changed |= numfield::bounded_drag(ui, &mut cs.sw_points, 1.0, 2000.0, |dv| {
                            dv.speed(1.0).max_decimals(0)
                        })
                        .changed();
                    });
                    form_row(ui, "Initial state", omp::docs::study_help("circuit_init"), |ui| {
                        changed |= viewkit::segmented(
                            ui,
                            &mut cs.dc_init,
                            &[(false, "Initial conditions"), (true, "DC operating point")],
                        );
                    });
                }
                form_row(ui, "Max. iterations per step", omp::docs::study_help("circuit_iters"), |ui| {
                    changed |= numfield::bounded_drag(ui, &mut cs.max_iter, 5.0, 1000.0, |dv| dv).changed();
                });
                form_row(ui, "Tolerances (rel / abs)", omp::docs::study_help("circuit_tol"), |ui| {
                    changed |= num_edit_range(ui, &mut cs.reltol, 1e-12, 1e-1);
                    changed |= num_edit_range(ui, &mut cs.abstol, 1e-15, 1e-1);
                    let def_abs = omp::model::CircuitSettings::default().abstol;
                    changed |= abs_tol_tag(ui, &mut cs.abstol, def_abs, false, &omp::model::fmt_sci(def_abs));
                });
                form_row(ui, "Ambient temperature", omp::docs::study_help("t_amb"), |ui| {
                    changed |= run_num(ui, &mut st.units, "t_amb", &mut cs.t_amb, "°C");
                });
                form_row(
                    ui,
                    "Sparse LU threshold",
                    "Use faer sparse LU when MNA unknown count >= threshold (0 = always sparse).",
                    |ui| {
                        changed |= numfield::bounded_drag(ui, &mut cs.sparse_threshold, 0.0, 10000.0, |dv| dv).changed();
                    },
                );
                form_row(ui, "DC and transient robustness", "Convergence helpers for nonlinear DC operating points and switching steps.", |ui| {
                    changed |= ui
                        .checkbox(&mut cs.continuation, "DC continuation (Gmin / PTC)")
                        .on_hover_text(
                            "Enable Gmin, source-stepping, and pseudo-transient continuation fallback in DC operating point",
                        )
                        .changed();
                    changed |= ui
                        .checkbox(&mut cs.step_halving, "Newton step-halving")
                        .on_hover_text("Rollback state and halve step on Newton non-convergence in transient runs")
                        .changed();
                });
                form_row(ui, "Default logic V_DD", "Default supply rail voltage for digital logic gates.", |ui| {
                    changed |= num_edit_range(ui, &mut cs.logic_vdd_default, 0.1, 100.0);
                    ui.label("V");
                });
                form_row(ui, "Logic thresholds (V_IL / V_IH)", "Low and high switching threshold fractions of V_DD.", |ui| {
                    changed |= num_edit_range(ui, &mut cs.logic_vil_frac, 0.05, 0.49);
                    ui.label("…");
                    changed |= num_edit_range(ui, &mut cs.logic_vih_frac, 0.51, 0.95);
                });
            },
        );
        ui.add_space(10.0);
    }

    // ------------------------------------------------------------------ Chemistry solver card
    if scope.chem {
        viewkit::card(
            ui,
            "Chemistry solver",
            Some("Cantera reactor, ignition delay, and flame numerics"),
            |ui| {
                let cs = &mut st.chem;
                if scope.chem_reactor {
                    form_row(ui, "Reactor tolerances (rel / abs)", omp::docs::study_help("chem_tol"), |ui| {
                        changed |= num_edit_range(ui, &mut cs.rtol, 0.0, 1e-1);
                        changed |= num_edit_range(ui, &mut cs.atol, 0.0, 1e-1);
                        let hint = if cs.rtol == 0.0 && cs.atol == 0.0 {
                            "(default: Cantera 1e-9 / 1e-15)"
                        } else {
                            "0 = Cantera default (1e-9 / 1e-15)"
                        };
                        ui.label(RichText::new(hint).small().color(theme::ink_muted(dark)));
                    });
                }
                if scope.chem_ignition {
                    form_row(ui, "Ignition criterion", omp::docs::study_help("ign_rise"), |ui| {
                        let mut d = unit_get(&st.units, "ign_rise");
                        let before = d.clone();
                        let (a, _) = display_affine("K", &d);
                        let u = shown_unit("K", &d);
                        ui.label("ΔT ≥");
                        changed |= numfield::checked_aff_unit(ui, &mut cs.ign_rise, a, 0.0, 1.0, 10.0, 5000.0, false, &u)
                            .changed();
                        unit_selector(ui, "rs_u_ign_rise", "K", &mut d);
                        changed |= unit_put(&mut st.units, "ign_rise", d, &before);
                    });
                }
                if scope.chem_flame {
                    form_row(ui, "Flame transport model", omp::docs::study_help("flame_transport"), |ui| {
                        let cw = (ui.available_width() - 8.0).clamp(160.0, 300.0);
                        egui::ComboBox::from_id_salt("flame_tr")
                            .selected_text(cs.flame_transport.name())
                            .width(cw)
                            .show_ui(ui, |ui| {
                                for m in omp::model::FlameTransport::ALL {
                                    changed |= ui.selectable_value(&mut cs.flame_transport, m, m.name()).changed();
                                }
                            });
                    });
                    form_row(ui, "Flame grid refinement", omp::docs::study_help("flame_refine"), |ui| {
                        changed |= numfield::bounded_drag(ui, &mut cs.flame_ratio, 1.5, 100.0, |dv| {
                            dv.speed(0.1).prefix("ratio ")
                        })
                        .changed();
                        changed |= numfield::bounded_drag(ui, &mut cs.flame_slope, 0.001, 1.0, |dv| {
                            dv.speed(0.005).max_decimals(3).prefix("slope ")
                        })
                        .changed();
                        changed |= numfield::bounded_drag(ui, &mut cs.flame_curve, 0.001, 1.0, |dv| {
                            dv.speed(0.005).max_decimals(3).prefix("curve ")
                        })
                        .changed();
                    });
                }
                if !(scope.chem_reactor || scope.chem_flame) {
                    ui.label(
                        RichText::new(
                            "Equilibrium, property, and transport studies use Cantera defaults. Ignition delay, reactor, and flame studies add numerical controls here.",
                        )
                        .small()
                        .color(theme::ink_muted(dark)),
                    );
                }
            },
        );
        ui.add_space(10.0);
    }

    // ------------------------------------------------------------------ Periodic stop & restart card
    if matches!(st.kind, StudyKind::Transient | StudyKind::Static) {
        viewkit::card(
            ui,
            "Periodic stop and checkpoints",
            Some("Stop cyclic runs at steady state or resume from a state snapshot"),
            |ui| {
                if st.kind == StudyKind::Transient {
                    form_row(ui, "Periodic steady state", omp::docs::study_help("auto_stop_periodic"), |ui| {
                        changed |= ui
                            .checkbox(&mut st.auto_stop_periodic, "Stop early once the cycle repeats")
                            .changed();
                    });
                    if st.auto_stop_periodic {
                        form_row(ui, "Cycle period T", omp::docs::study_help("periodic_period"), |ui| {
                            changed |= num_edit_range(ui, &mut st.periodic_period, 0.0, f64::INFINITY);
                            ui.label("s");
                        });
                        form_row(ui, "Cycle-to-cycle tolerance", omp::docs::study_help("periodic_tol"), |ui| {
                            changed |= num_edit_range(ui, &mut st.periodic_tol, 0.0, f64::INFINITY);
                        });
                        form_row(ui, "Minimum cycles", omp::docs::study_help("periodic_min_cycles"), |ui| {
                            changed |= numfield::bounded_drag(ui, &mut st.periodic_min_cycles, 1.0, 1000.0, |dv| dv)
                                .changed();
                        });
                        if st.periodic_period <= 0.0 {
                            form_note(
                                ui,
                                "Set a cycle period T > 0, otherwise automatic periodic stop stays off.",
                                theme::warn(dark),
                            );
                        } else if st.t_end < st.periodic_period * st.periodic_min_cycles as f64 {
                            form_note(
                                ui,
                                "End time is shorter than the minimum number of cycles: the run cannot stop early.",
                                theme::warn(dark),
                            );
                        }
                    }
                }
                let mut restart_edited = false;
                form_row(ui, "Restart from", omp::docs::study_help("restart_file"), |ui| {
                    let w = (ui.available_width() - 120.0).clamp(130.0, 260.0);
                    if ui
                        .add(
                            egui::TextEdit::singleline(&mut st.restart_file)
                                .desired_width(w)
                                .hint_text("checkpoint (.omps), empty = fresh start"),
                        )
                        .changed()
                    {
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
                if !st.restart_file.trim().is_empty() && !restart_file_exists_cached(&st.restart_file, restart_edited) {
                    form_note(ui, "The restart file does not exist; the run will fail.", theme::warn(dark));
                }
                form_row(ui, "Save checkpoint to", omp::docs::study_help("save_checkpoint_file"), |ui| {
                    let w = (ui.available_width() - 120.0).clamp(130.0, 260.0);
                    changed |= ui
                        .add(
                            egui::TextEdit::singleline(&mut st.save_checkpoint_file)
                                .desired_width(w)
                                .hint_text("checkpoint (.omps), empty = none"),
                        )
                        .changed();
                    if ui.button("Browse…").clicked()
                        && let Some(p) = viewkit::save_dialog("State checkpoint", &["omps"], "state.omps")
                    {
                        st.save_checkpoint_file = p.to_string_lossy().into_owned();
                        changed = true;
                    }
                    if !st.save_checkpoint_file.is_empty() && ui.small_button("Clear").clicked() {
                        st.save_checkpoint_file.clear();
                        changed = true;
                    }
                });
            },
        );
        ui.add_space(10.0);
    }

    let mut foot = String::new();
    if scope.mech {
        foot += "Integrators, linear solvers, and eigen solvers are Chrono's native solvers (ChTimestepper, ChDirectSolverLS, Chrono::Modal, Chrono::Multicore). ";
    }
    if scope.wbm {
        foot += "Additional acoustic (WBM) analyses run after the primary study.";
    }
    if !foot.is_empty() {
        ui.label(RichText::new(foot).small().color(theme::ink_muted(dark)));
    }
    let issues: Vec<&(Color32, String)> = inline_notes
        .iter()
        .filter(|(c, _)| *c == theme::error(dark) || *c == theme::warn(dark))
        .collect();
    if !issues.is_empty() {
        ui.add_space(6.0);
        for (col, msg) in issues {
            let sev = if *col == theme::error(dark) {
                viewkit::Severity::Error
            } else {
                viewkit::Severity::Warn
            };
            viewkit::status_banner(ui, sev, msg);
            ui.add_space(3.0);
        }
    }
    changed
}

#[allow(clippy::too_many_arguments)]
fn run_summary_rail(
    ui: &mut egui::Ui,
    project: &Project,
    completed_cases: &BTreeSet<usize>,
    scope: &omp::scope::RunScope,
    phys: &DetectedPhysics,
    min_dt: f64,
    pardiso_advice: &Option<String>,
    worker_line: Option<&str>,
) {
    let dark = ui.visuals().dark_mode;
    let st = &project.study;
    let total_cases = project.cases.cases.len().max(1);
    let active_cases = project.cases.cases.iter().filter(|c| c.active).count();
    let cached_cases = completed_cases.len();

    viewkit::card(ui, "What will run", None, |ui| {
        if scope.has_study() {
            rail_kv(ui, "Study", st.kind.name(), None);
        } else {
            rail_kv(ui, "Study", "Component-driven", None);
        }
        let cases_txt = if cached_cases > 0 {
            format!("{active_cases} / {total_cases} ({cached_cases} cached)")
        } else {
            format!("{active_cases} / {total_cases}")
        };
        let cases_col = if active_cases == 0 { Some(theme::warn(dark)) } else { None };
        rail_kv(ui, "Active cases", &cases_txt, cases_col);

        if scope.has_study() {
            match st.kind {
                StudyKind::Transient => {
                    let (n_steps, n_frames, _, _) = estimate_transient_counts(st, min_dt);
                    let stepping_txt = match st.substeps.mode {
                        omp::model::SteppingMode::AutoAdaptive => {
                            format!("Auto-adaptive ({})", st.substeps.accuracy.name())
                        }
                        omp::model::SteppingMode::Fixed => "Fixed".to_string(),
                        omp::model::SteppingMode::CustomMultiRate => {
                            format!("Custom multi-rate ({})", st.substeps.accuracy.name())
                        }
                    };
                    rail_kv(ui, "Span", &format!("0 … {} s", omp::model::fmt_sci(st.t_end)), None);
                    rail_kv(ui, "Time step", &format!("{} s", omp::model::fmt_sci(st.dt)), None);
                    rail_kv(ui, "Stepping", &stepping_txt, None);
                    rail_kv(ui, "Output interval", &format!("{} s", omp::model::fmt_sci(st.out_dt)), None);
                    rail_kv(ui, "Steps / frames", &format!("{n_steps:.0} / ≈{n_frames:.0}"), None);
                }
                StudyKind::Frequency => {
                    rail_kv(
                        ui,
                        "Band",
                        &format!("{}–{} Hz", omp::model::fmt_num(st.f_min), omp::model::fmt_num(st.f_max)),
                        None,
                    );
                    rail_kv(
                        ui,
                        "Points",
                        &format!("{} ({})", st.n_freq, if st.freq_log { "log" } else { "lin" }),
                        None,
                    );
                }
                StudyKind::Modal | StudyKind::Buckling => {
                    rail_kv(ui, "Modes", &format!("{}", st.n_modes), None);
                }
                StudyKind::RandomVibration => {
                    rail_kv(ui, "Modes", &format!("{}", st.n_modes), None);
                    rail_kv(
                        ui,
                        "PSD band",
                        &format!("{}–{} Hz", omp::model::fmt_num(st.psd_f_min), omp::model::fmt_num(st.psd_f_max)),
                        None,
                    );
                }
                StudyKind::DcSweep => {
                    let n_sec = if st.dc_sweep.secondary_enabled { st.dc_sweep.secondary_values.len().max(1) } else { 1 };
                    rail_kv(ui, "Sweep points", &format!("{} × {}", st.dc_sweep.steps, n_sec), None);
                }
                StudyKind::Static => {
                    if scope.mech {
                        let mode = if st.static_nonlinear { "Nonlinear Newton" } else { "Linear" };
                        rail_kv(ui, "Equilibrium", mode, None);
                    }
                }
            }
        }

        if scope.mech {
            rail_kv(ui, "Linear solver", st.linear_solver().label(), None);
            if st.kind == StudyKind::Transient {
                rail_kv(ui, "Integrator", st.integrator.name(), None);
            }
        }
        if scope.circuit {
            rail_kv(
                ui,
                "Circuit solver",
                if st.circuit.adaptive { "Adaptive MNA" } else { "Fixed-step MNA" },
                None,
            );
        }

        // Detected physics badges
        if !phys.labels.is_empty() {
            ui.add_space(6.0);
            viewkit::section_header(ui, "Detected solvers", Some(&format!("{}", phys.labels.len())));
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(5.0, 5.0);
                for &(lbl, dom) in &phys.labels {
                    domain_chip(ui, lbl, dom);
                }
            });
        }

        if let Some(line) = worker_line {
            ui.add_space(6.0);
            ui.label(RichText::new(line).size(11.0).color(theme::ink_muted(dark)));
        }

        // Time-step and stability guidance
        ui.add_space(8.0);
        viewkit::section_header(ui, "Time-step and stability", None);
        let notes = collect_run_validation_notes(project, scope, phys, min_dt, pardiso_advice, active_cases, dark);
        if notes.is_empty() {
            ui.label(RichText::new("Configuration looks consistent and ready to run.").small().color(theme::success(dark)));
        } else {
            for (col, msg) in notes {
                ui.add(egui::Label::new(RichText::new(msg).small().color(col)).wrap());
                ui.add_space(4.0);
            }
        }
    });
}

/// Renders the `Study → Outputs` setup page: output sampling, decimation, field and 3D snapshot
/// storage options, and channel recording summary.
pub fn outputs_setup(ui: &mut egui::Ui, project: &mut Project) -> bool {
    viewkit::page_column(ui, |ui| outputs_page(ui, project))
}

fn outputs_page(ui: &mut egui::Ui, project: &mut Project) -> bool {
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let scope = omp::scope::RunScope::of(project);
    let min_dt = omp::scope::min_dt_for(project);
    let phys = detect_physics(project, &scope);

    viewkit::page_header(ui, "Outputs", "Sampling cadence, field and 3D snapshot storage, and recorded component channels.");

    if scope.empty {
        viewkit::card(ui, "Model map is empty", None, |ui| {
            ui.label(
                RichText::new("Place components on the model map to configure output sampling and channel storage.")
                    .color(theme::ink_muted(dark)),
            );
        });
        return changed;
    }

    let avail_w = ui.available_width();
    let wide = avail_w >= WIDE_BREAKPOINT;

    if wide {
        let main_w = (avail_w - RAIL_WIDTH - COL_GAP).max(520.0);
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = COL_GAP;
            ui.allocate_ui_with_layout(
                egui::vec2(main_w, ui.available_height()),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("outputs_main_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_width((main_w - 10.0).max(400.0));
                            changed |= outputs_cards(ui, project, &scope, &phys, min_dt);
                        });
                },
            );
            ui.allocate_ui_with_layout(
                egui::vec2(RAIL_WIDTH, ui.available_height()),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("outputs_rail_scroll")
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.set_width((RAIL_WIDTH - 4.0).max(200.0));
                            outputs_summary_rail(ui, project, &scope, &phys, min_dt);
                        });
                },
            );
        });
    } else {
        let col_w = avail_w;
        egui::ScrollArea::vertical()
            .id_salt("outputs_scroll_narrow")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_width((col_w - 10.0).max(280.0));
                changed |= outputs_cards(ui, project, &scope, &phys, min_dt);
                ui.add_space(4.0);
                outputs_summary_rail(ui, project, &scope, &phys, min_dt);
            });
    }

    changed
}

fn outputs_cards(
    ui: &mut egui::Ui,
    project: &mut Project,
    scope: &omp::scope::RunScope,
    phys: &DetectedPhysics,
    min_dt: f64,
) -> bool {
    let mut changed = false;
    let dark = ui.visuals().dark_mode;

    // ------------------------------------------------------------------ Card 1: Output sampling
    {
        let st = &mut project.study;
        viewkit::card(
            ui,
            "Output sampling",
            Some("Recording interval and decimation relative to the solver step"),
            |ui| {
                if !scope.has_study() {
                    ui.label(
                        RichText::new(
                            "This model is driven by self-contained study components; each component records its own sweep or history points.",
                        )
                        .small()
                        .color(theme::ink_muted(dark)),
                    );
                } else if st.kind == StudyKind::Transient {
                    form_row(ui, "Output interval", omp::docs::study_help("out_dt"), |ui| {
                        changed |= run_step(ui, &mut st.units, "out_dt", &mut st.out_dt, false, min_dt);
                    });

                    let dt_macro = st.dt.max(min_dt);
                    let current_ratio = (st.out_dt / dt_macro).round().max(1.0) as usize;
                    form_row(
                        ui,
                        "Step decimation",
                        "Set output interval as an integer multiple of the macro time step dt.",
                        |ui| {
                            for mult in [1usize, 2, 5, 10, 50, 100] {
                                let target = dt_macro * mult as f64;
                                let is_sel = (st.out_dt - target).abs() <= target * 1e-6;
                                let lbl = if mult == 1 { "Every step (1×)".to_string() } else { format!("{mult}×") };
                                if ui.selectable_label(is_sel, lbl).clicked() {
                                    st.out_dt = target;
                                    changed = true;
                                }
                            }
                        },
                    );

                    let (n_steps, n_frames, sub_mech, out_eff) = estimate_transient_counts(st, min_dt);
                    let fs_hz = if out_eff > 0.0 { 1.0 / out_eff } else { 0.0 };
                    let cadence = if sub_mech && st.out_dt < dt_macro * (1.0 - 1e-9) {
                        format!(
                            "Sub-macro sampling via mechanics substep · ≈ {n_frames:.0} frames · f_s ≈ {} Hz",
                            omp::model::fmt_sci(fs_hz)
                        )
                    } else {
                        format!(
                            "Macro steps per frame: {current_ratio}, of {n_steps:.0} · ≈ {n_frames:.0} frames · f_s ≈ {} Hz",
                            omp::model::fmt_sci(fs_hz)
                        )
                    };
                    form_note(ui, &cadence, theme::ink_secondary(dark));
                } else {
                    let desc = match st.kind {
                        StudyKind::Static => "Static studies record a single equilibrium state (or one frame per arc-length continuation step).".to_string(),
                        StudyKind::Modal => format!("Modal analysis stores {} eigenmodes with natural frequencies, damping ratios, and mode shapes.", st.n_modes),
                        StudyKind::Buckling => format!("Buckling analysis stores {} critical load factors and buckling mode shapes.", st.n_modes),
                        StudyKind::Frequency => format!(
                            "Frequency sweep records {} complex spectra points across {}–{} Hz ({}).",
                            st.n_freq,
                            omp::model::fmt_num(st.f_min),
                            omp::model::fmt_num(st.f_max),
                            if st.freq_log { "logarithmic" } else { "linear" }
                        ),
                        StudyKind::RandomVibration => format!(
                            "Random vibration integrates PSD spectra over {} baseline points ({}–{} Hz) using {} modes.",
                            st.psd_n_freqs,
                            omp::model::fmt_num(st.psd_f_min),
                            omp::model::fmt_num(st.psd_f_max),
                            st.n_modes
                        ),
                        StudyKind::DcSweep => format!(
                            "DC sweep records {} operating points per secondary sweep curve.",
                            st.dc_sweep.steps
                        ),
                        StudyKind::Transient => String::new(),
                    };
                    ui.label(RichText::new(desc).color(theme::ink_secondary(dark)));
                }
            },
        );
    }
    ui.add_space(10.0);

    // ------------------------------------------------------------------ Card 2: Field & 3D snapshot storage
    {
        let st = &mut project.study;
        viewkit::card(
            ui,
            "Field and 3D snapshot storage",
            Some("Tensor retention, state checkpoints, and spatial field domains"),
            |ui| {
                const TENSOR_HELP: &str = "Controls whether full 6-component Cauchy stress tensors (σxx, σyy, σzz, τxy, τyz, τxz) are retained on FEA snapshots. Auto stores tensors when needed by fatigue or post-processing; Scalar only keeps von Mises stress to minimize memory.";
                form_row(ui, "FE stress tensor", TENSOR_HELP, |ui| {
                    changed |= viewkit::segmented(
                        ui,
                        &mut st.store_stress_tensor,
                        &[
                            (None, "Auto"),
                            (Some(true), "Full 6-component tensor"),
                            (Some(false), "Scalar only (von Mises)"),
                        ],
                    );
                });

                form_row(ui, "Save checkpoint to", omp::docs::study_help("save_checkpoint_file"), |ui| {
                    let w = (ui.available_width() - 120.0).clamp(130.0, 260.0);
                    changed |= ui
                        .add(
                            egui::TextEdit::singleline(&mut st.save_checkpoint_file)
                                .desired_width(w)
                                .hint_text("state checkpoint (.omps), empty = none"),
                        )
                        .changed();
                    if ui.button("Browse…").clicked()
                        && let Some(p) = viewkit::save_dialog("State checkpoint", &["omps"], "state.omps")
                    {
                        st.save_checkpoint_file = p.to_string_lossy().into_owned();
                        changed = true;
                    }
                    if !st.save_checkpoint_file.is_empty() && ui.small_button("Clear").clicked() {
                        st.save_checkpoint_file.clear();
                        changed = true;
                    }
                });

                let mut spatial_sources: Vec<(&str, Domain)> = Vec::new();
                if scope.bodies {
                    spatial_sources.push(("Rigid bodies (3D pose)", Domain::Mech));
                }
                if phys.has_fe {
                    spatial_sources.push(("Finite elements (nodal displacement & stress)", Domain::Mech));
                }
                if phys.has_cfd {
                    spatial_sources.push(("CFD / SPH (velocity, pressure, particles)", Domain::Fluid));
                }
                if phys.has_mag {
                    spatial_sources.push(("Magnetics (flux density & field maps)", Domain::Magnetic));
                }
                if scope.wbm {
                    spatial_sources.push(("Acoustics (pressure & sound level fields)", Domain::Acoustic));
                }
                form_row(
                    ui,
                    "Spatial snapshots",
                    "Physics domains in this model that emit 2D/3D viewport animation and field frames.",
                    |ui| {
                        if spatial_sources.is_empty() {
                            ui.label(
                                RichText::new("No 2D/3D spatial field domains (time-series channels only).")
                                    .small()
                                    .color(theme::ink_muted(dark)),
                            );
                        } else {
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(5.0, 5.0);
                                for &(src, dom) in &spatial_sources {
                                    domain_chip(ui, src, dom);
                                }
                            });
                        }
                    },
                );
            },
        );
    }
    ui.add_space(10.0);

    // ------------------------------------------------------------------ Card 3: Channel recording summary
    let mut comp_rows: Vec<(String, String, String, usize)> = project
        .components
        .iter()
        .map(|c| {
            let (kind_lbl, solver_lbl) = match library::def(&c.kind) {
                Some(d) => (d.name.to_string(), d.physics_lib().to_string()),
                None if c.sub.is_some() => ("Subassembly".to_string(), "Subassembly".to_string()),
                None => (c.kind.clone(), "Model".to_string()),
            };
            let n_ifaces = project.interfaces(c.id).len();
            (c.name.clone(), kind_lbl, solver_lbl, n_ifaces)
        })
        .collect();
    comp_rows.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()));

    let sub_txt = format!("{} recorded automatically", viewkit::plural(comp_rows.len(), "component"));
    viewkit::card(ui, "Channel recording summary", Some(&sub_txt), |ui| {
        ui.label(
            RichText::new(
                "All primary state, flux, and probe channels of placed components are recorded at the configured output interval and available in Results.",
            )
            .small()
            .color(theme::ink_muted(dark)),
        );
        ui.add_space(6.0);

        let avail = ui.available_width();
        let w_name = (avail * 0.30).clamp(110.0, 210.0);
        let w_type = (avail * 0.34).clamp(110.0, 240.0);
        let w_solv = (avail * 0.22).clamp(80.0, 150.0);
        let w_if = (avail - w_name - w_type - w_solv - 16.0).max(58.0);

        egui::Frame::new()
            .fill(theme::panel_fill(dark))
            .stroke(Stroke::new(1.0, theme::border_default(dark)))
            .corner_radius(theme::r_md())
            .inner_margin(egui::Margin::same(0))
            .show(ui, |ui| {
                viewkit::clean_table_header(
                    ui,
                    &[
                        ("Component", w_name, false),
                        ("Type", w_type, false),
                        ("Solver", w_solv, false),
                        ("Interfaces", w_if, true),
                    ],
                );
                let row_h = theme::row_h();
                let max_visible = 14usize;
                let scroll_h = (comp_rows.len().min(max_visible) as f32) * (row_h + 1.0) + 4.0;
                egui::ScrollArea::vertical()
                    .id_salt("outputs_comp_table_scroll")
                    .max_height(scroll_h.max(row_h + 8.0))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        for (idx, (name, kind_lbl, solver_lbl, n_ifaces)) in comp_rows.iter().enumerate() {
                            let (rect, _) =
                                ui.allocate_exact_size(egui::vec2(ui.available_width(), row_h), egui::Sense::hover());
                            let mut x = rect.left() + 8.0;
                            let draw_cell = |x_pos: f32, text: &str, w: f32, mono: bool, right: bool, col: Color32| {
                                let font = if mono {
                                    egui::FontId::monospace(11.5)
                                } else {
                                    egui::FontId::proportional(12.0)
                                };
                                let mut job = egui::text::LayoutJob::simple_singleline(text.to_string(), font, col);
                                job.wrap = egui::text::TextWrapping::truncate_at_width((w - 8.0).max(20.0));
                                let g = ui.painter().layout_job(job);
                                let tx = if right { (x_pos + w - g.size().x - 6.0).max(x_pos) } else { x_pos };
                                ui.painter().galley(egui::pos2(tx, rect.center().y - g.size().y * 0.5), g, col);
                            };
                            draw_cell(x, name, w_name, false, false, theme::ink_primary(dark));
                            x += w_name;
                            draw_cell(x, kind_lbl, w_type, false, false, theme::ink_secondary(dark));
                            x += w_type;
                            draw_cell(x, solver_lbl, w_solv, false, false, theme::ink_muted(dark));
                            x += w_solv;
                            draw_cell(x, &n_ifaces.to_string(), w_if, true, true, theme::ink_secondary(dark));

                            if idx + 1 < comp_rows.len() {
                                ui.painter().hline(
                                    rect.x_range(),
                                    rect.bottom() - 0.5,
                                    Stroke::new(1.0, theme::border_subtle(dark)),
                                );
                            }
                        }
                    });
            });
    });

    changed
}

fn outputs_summary_rail(
    ui: &mut egui::Ui,
    project: &Project,
    scope: &omp::scope::RunScope,
    phys: &DetectedPhysics,
    min_dt: f64,
) {
    let dark = ui.visuals().dark_mode;
    let st = &project.study;
    let active_cases = project.cases.cases.iter().filter(|c| c.active).count();
    let total_cases = project.cases.cases.len().max(1);

    viewkit::card(ui, "Output summary", None, |ui| {
        rail_kv(ui, "Components", &format!("{}", project.components.len()), None);
        rail_kv(ui, "Active cases", &format!("{active_cases} / {total_cases}"), None);

        let est_frames = if scope.has_study() {
            match st.kind {
                StudyKind::Transient => {
                    let (_, n_frames, _, out_eff) = estimate_transient_counts(st, min_dt);
                    let fs_hz = if out_eff > 0.0 { 1.0 / out_eff } else { 0.0 };
                    rail_kv(ui, "Frames / case", &format!("≈ {n_frames:.0}"), None);
                    rail_kv(ui, "Sample rate", &format!("{} Hz", omp::model::fmt_sci(fs_hz)), None);
                    n_frames
                }
                StudyKind::Frequency => {
                    rail_kv(ui, "Frequency pts", &format!("{}", st.n_freq), None);
                    st.n_freq as f64
                }
                StudyKind::Modal | StudyKind::Buckling => {
                    rail_kv(ui, "Mode shapes", &format!("{}", st.n_modes), None);
                    st.n_modes as f64
                }
                StudyKind::DcSweep => {
                    let n_sec = if st.dc_sweep.secondary_enabled { st.dc_sweep.secondary_values.len().max(1) } else { 1 };
                    let tot = st.dc_sweep.steps * n_sec;
                    rail_kv(ui, "Sweep points", &format!("{tot}"), None);
                    tot as f64
                }
                StudyKind::RandomVibration => {
                    rail_kv(ui, "PSD points", &format!("{}", st.psd_n_freqs), None);
                    st.psd_n_freqs as f64
                }
                StudyKind::Static => {
                    if st.static_continuation == omp::model::StaticContinuation::ArcLength {
                        rail_kv(ui, "States / case", "per continuation step", None);
                        st.arc_steps.max(1) as f64
                    } else {
                        rail_kv(ui, "States / case", "1", None);
                        1.0
                    }
                }
            }
        } else {
            1.0
        };

        let tensor_lbl = match st.store_stress_tensor {
            None => "Auto",
            Some(true) => "6-component",
            Some(false) => "Scalar only",
        };
        rail_kv(ui, "Stress tensor", tensor_lbl, None);
        rail_kv(
            ui,
            "Checkpoint",
            if st.save_checkpoint_file.trim().is_empty() { "Off" } else { "Save .omps" },
            None,
        );

        ui.add_space(8.0);
        viewkit::section_header(ui, "Storage guidance", None);
        if st.kind == StudyKind::Transient && est_frames > 5_000.0 && (phys.has_fe || phys.has_cfd) {
            ui.add(
                egui::Label::new(
                    RichText::new(format!(
                        "≈ {est_frames:.0} spatial frames per case with 3D fields can use substantial RAM. Increase Output interval or choose Scalar only stress if full history is not needed."
                    ))
                    .small()
                    .color(theme::warn(dark)),
                )
                .wrap(),
            );
        } else if st.kind == StudyKind::Transient && st.store_stress_tensor == Some(true) && phys.has_fe {
            ui.add(
                egui::Label::new(
                    RichText::new(
                        "Full 6-component Cauchy stress tensors are retained at each output frame for multiaxial fatigue and principal stress analysis.",
                    )
                    .small()
                    .color(theme::info(dark)),
                )
                .wrap(),
            );
        } else {
            ui.add(
                egui::Label::new(
                    RichText::new("Output volume is lightweight for interactive plotting and 3D playback.")
                        .small()
                        .color(theme::success(dark)),
                )
                .wrap(),
            );
        }
    });
}
