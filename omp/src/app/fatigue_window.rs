//! Fatigue / life page: fatigue damage of any result channel (rainflow + S-N + Palmgren-Miner, spectral
//! methods, Steinberg) through [`omp::life::fatigue_tool`], and quick component-life estimates (bearing L10,
//! Coffin-Manson, Arrhenius) from [`omp::life`]. Reads results only.

use super::{icons, numfield, theme, viewkit};
use eframe::egui::{self, CornerRadius, Margin, RichText, Stroke};
use omp::life::bearing::{self, BearingKind};
use omp::life::monitor::{self, StressAnalysis};
use omp::life::spectral::Steinberg;
use omp::life::thermal;
use omp::model::StudyKind;
use omp::run::CaseResult;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

const METHODS: [(&str, &str); 5] = [
    ("rainflow", "Rainflow + S-N (time history)"),
    ("dirlik", "Spectral: Dirlik"),
    ("narrow_band", "Spectral: narrow band"),
    ("tovo_benasciutti", "Spectral: Tovo-Benasciutti"),
    ("steinberg", "Steinberg 3-band (random vibration)"),
];
const MEAN: [&str; 5] = ["none", "goodman", "gerber", "soderberg", "morrow"];

#[derive(PartialEq, Clone, Copy, Debug)]
pub enum FatigueTab {
    Channel,
    Component,
}

struct St {
    case_ix: usize,
    channel: String,
    filter: String,
    method: usize,
    scale: f64,
    offset: f64,
    t_skip: f64,
    gate: f64,
    sf_mpa: f64,
    b: f64,
    su_mpa: f64,
    sy_mpa: f64,
    se_mpa: f64,
    mean: usize,
    z_allow: f64,
    fn_hz: f64,
    out: Option<Result<String, String>>,
    last_results_ptr: usize,
    // component life
    brg_c: f64,
    brg_p: f64,
    brg_rpm: f64,
    brg_roller: bool,
    brg_rel: f64,
    cm_nref: f64,
    cm_dtref: f64,
    cm_dt: f64,
    cm_n: f64,
    ar_lref: f64,
    ar_tref: f64,
    ar_t: f64,
    ar_ea: f64,
}

impl St {
    fn new() -> Self {
        St {
            case_ix: 0,
            channel: String::new(),
            filter: String::new(),
            method: 0,
            scale: 1.0,
            offset: 0.0,
            t_skip: 0.0,
            gate: 0.0,
            sf_mpa: 900.0,
            b: -0.09,
            su_mpa: 0.0,
            sy_mpa: 0.0,
            se_mpa: 0.0,
            mean: 0,
            z_allow: 1e-3,
            fn_hz: 0.0,
            out: None,
            last_results_ptr: 0,
            brg_c: 30e3,
            brg_p: 5e3,
            brg_rpm: 1500.0,
            brg_roller: false,
            brg_rel: 90.0,
            cm_nref: 1e5,
            cm_dtref: 40.0,
            cm_dt: 80.0,
            cm_n: 2.0,
            ar_lref: 20_000.0,
            ar_tref: 358.15,
            ar_t: 378.15,
            ar_ea: 0.7,
        }
    }
}

thread_local! {
    static STATE: RefCell<HashMap<u64, St>> = RefCell::new(HashMap::new());
}

/// Renders the fatigue (default) or component-life page inside an embedded workspace tab.
pub fn show_contents(ui: &mut egui::Ui, doc_id: u64, results: &Arc<Vec<CaseResult>>, tab: Option<FatigueTab>) {
    let ptr = Arc::as_ptr(results) as usize;
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let st = s.entry(doc_id).or_insert_with(St::new);
        if st.last_results_ptr != ptr {
            st.last_results_ptr = ptr;
            st.out = None;
        }
        viewkit::page_column(ui, |ui| {
            let tab = tab.unwrap_or(FatigueTab::Channel);
            let (title, subtitle) = match tab {
                FatigueTab::Channel => ("Fatigue", "Fatigue damage of a result channel read as a stress history."),
                FatigueTab::Component => ("Component life", "Quick bearing, thermal cycling and aging estimates."),
            };
            viewkit::page_header(ui, title, subtitle);
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| match tab {
                FatigueTab::Channel => channel_tab(ui, st, results),
                FatigueTab::Component => component_tab(ui, st),
            });
        });
    });
}

#[allow(clippy::too_many_arguments)]
fn row(ui: &mut egui::Ui, label: &str, unit: &str, v: &mut f64, lo: f64, hi: f64, speed: f64, tip: &str) {
    viewkit::form_row(ui, label, tip, unit, |ui| {
        numfield::bounded_drag(ui, v, lo, hi, |dv| dv.speed(speed).max_decimals(6));
    });
}

fn channel_tab(ui: &mut egui::Ui, st: &mut St, results: &Arc<Vec<CaseResult>>) {
    let dark = ui.visuals().dark_mode;
    let ok: Vec<usize> = (0..results.len())
        .filter(|&i| {
            let r = &results[i];
            r.error.is_none() && r.kind == StudyKind::Transient && r.time.len() > 1 && !r.channels.is_empty()
        })
        .collect();
    if ok.is_empty() {
        if viewkit::empty_state_cta(
            ui,
            icons::ui::CHART,
            "No transient result histories yet",
            "Run a Transient study (with time history): a result channel is read as the stress or displacement history.",
            Some("Run study"),
        ) {
            viewkit::request_run(ui.ctx());
        }
        return;
    }
    let prev_case_ix = st.case_ix;
    if !ok.contains(&st.case_ix) {
        st.case_ix = ok[0];
    }
    let is_steinberg = st.method == 4;
    let source_sub = if is_steinberg {
        "Displacement [m] = scale · channel + offset"
    } else {
        "Stress [Pa] = scale · channel + offset"
    };
    viewkit::card(ui, "Stress history source", Some(source_sub), |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("Case");
            egui::ComboBox::from_id_salt("fat_case")
                .selected_text(format!("{}: {}", st.case_ix, results[st.case_ix].case_name))
                .show_ui(ui, |ui| {
                    for &i in &ok {
                        ui.selectable_value(&mut st.case_ix, i, format!("{}: {}", i, results[i].case_name));
                    }
                });
        });
        if st.case_ix != prev_case_ix {
            let valid = results[st.case_ix]
                .channels
                .iter()
                .any(|c| format!("{} | {}", c.comp, c.name) == st.channel);
            if !valid {
                st.channel.clear();
            }
            st.out = None;
        }
        let res = &results[st.case_ix];
        let f = st.filter.to_lowercase();
        let total_ch = res.channels.len();
        let mut names: Vec<(String, &str)> = res
            .channels
            .iter()
            .map(|c| (format!("{} | {}", c.comp, c.name), c.unit.as_str()))
            .filter(|(n, _)| f.is_empty() || n.to_lowercase().contains(&f))
            .collect();
        names.sort_by(|a, b| a.0.cmp(&b.0));
        if !st.channel.is_empty()
            && !res.channels.iter().any(|c| format!("{} | {}", c.comp, c.name) == st.channel)
        {
            st.channel.clear();
        }
        let match_lbl = format!("{}/{total_ch}", names.len());
        viewkit::search_box(
            ui,
            ui.scope_id().with("fat_chan_search"),
            &mut st.filter,
            "Filter channels…",
            Some(&match_lbl),
        );
        ui.add_space(theme::SP_XS);
        ui.horizontal_wrapped(|ui| {
            ui.label("Channel");
            egui::ComboBox::from_id_salt("fat_chan")
                .selected_text(if st.channel.is_empty() { "Choose a channel…".to_string() } else { st.channel.clone() })
                .width(320.0)
                .show_ui(ui, |ui| {
                    for (n, u) in &names {
                        ui.selectable_value(&mut st.channel, n.clone(), format!("{n}  [{u}]"));
                    }
                });
        });
    });
    ui.add_space(theme::SP_SM);

    let param_sub = if st.method == 0 {
        "S-N curve, rainflow gate, and mean-stress correction"
    } else if is_steinberg {
        "Steinberg 3-band displacement limit and natural frequency"
    } else {
        "S-N curve and mean-stress correction"
    };
    viewkit::card(ui, "Fatigue parameters", Some(param_sub), |ui| {
        viewkit::form_row(ui, "Method", "How damage is counted", "", |ui| {
            egui::ComboBox::from_id_salt("fat_method").selected_text(METHODS[st.method].1).show_ui(ui, |ui| {
                for (i, (_, l)) in METHODS.iter().enumerate() {
                    ui.selectable_value(&mut st.method, i, *l);
                }
            });
        });
        let mean_name = MEAN[st.mean];
        viewkit::form_row(ui, "Mean-stress rule", "Correction for a non-zero mean stress", "", |ui| {
            egui::ComboBox::from_id_salt("fat_mean").selected_text(mean_name).show_ui(ui, |ui| {
                for (i, m) in MEAN.iter().enumerate() {
                    ui.selectable_value(&mut st.mean, i, *m);
                }
            });
        });
        let any = (f64::NEG_INFINITY, f64::INFINITY);
        let is_steinberg = st.method == 4;
        let (scale_tip, off_unit, off_tip) = if is_steinberg {
            (
                "Channel to displacement [m] (1 when the channel is already a displacement in m)",
                "m",
                "Added to the scaled displacement [m]",
            )
        } else {
            (
                "Channel to stress [Pa] (1 when the channel is already a stress in Pa)",
                "Pa",
                "Added to the scaled channel",
            )
        };
        row(ui, "Scale", "", &mut st.scale, any.0, any.1, 0.1, scale_tip);
        row(ui, "Offset", off_unit, &mut st.offset, any.0, any.1, if is_steinberg { 1e-4 } else { 1e3 }, off_tip);
        row(ui, "Skip start", "s", &mut st.t_skip, 0.0, any.1, 0.01, "Ignore the start-up transient");
        if st.method == 0 {
            row(ui, "Rainflow gate", "Pa", &mut st.gate, 0.0, any.1, 1e3, "Ranges below this are dropped");
        }
        row(ui, "σf'", "MPa", &mut st.sf_mpa, 1e-6, any.1, 10.0, "Basquin fatigue strength coefficient (> 0)");
        row(ui, "Exponent b", "", &mut st.b, -2.0, -1e-6, 0.005, "Basquin exponent (must be negative)");
        let needs_su = matches!(mean_name, "goodman" | "gerber");
        let needs_sy = mean_name == "soderberg";
        let su_tip = if needs_su {
            "Ultimate tensile strength (required > 0 for Goodman/Gerber)"
        } else {
            "For the mean-stress rule (0 = not set)"
        };
        row(ui, "Ultimate su", "MPa", &mut st.su_mpa, 0.0, any.1, 10.0, su_tip);
        if needs_sy {
            row(ui, "Yield strength sy", "MPa", &mut st.sy_mpa, 0.0, any.1, 10.0, "Required > 0 for Soderberg mean-stress correction");
        }
        row(ui, "Endurance limit se", "MPa", &mut st.se_mpa, 0.0, any.1, 5.0, "0: none");
        if is_steinberg {
            row(ui, "z allowed", "m", &mut st.z_allow, 1e-12, any.1, 1e-4, "Steinberg allowed displacement [m] (> 0)");
            row(ui, "Natural frequency", "Hz", &mut st.fn_hz, 0.0, any.1, 1.0, "0: from the PSD");
        }
        let base_valid = st.sf_mpa > 0.0 && st.b < 0.0 && (!is_steinberg || st.z_allow > 0.0);
        let su_ok = !needs_su || st.su_mpa > 0.0;
        let sy_ok = !needs_sy || st.sy_mpa > 0.0;
        let chan_valid = base_valid && su_ok && sy_ok;
        if !base_valid {
            ui.add_space(theme::SP_XS);
            viewkit::status_banner(
                ui,
                viewkit::Severity::Warn,
                "Check inputs: σf' must be > 0, Basquin exponent b must be < 0, and z allowed > 0.",
            );
        }
        if !su_ok {
            ui.add_space(theme::SP_XS);
            viewkit::status_banner(
                ui,
                viewkit::Severity::Warn,
                &format!("Mean-stress rule '{mean_name}' requires ultimate tensile strength su > 0 MPa."),
            );
        }
        if !sy_ok {
            ui.add_space(theme::SP_XS);
            viewkit::status_banner(
                ui,
                viewkit::Severity::Warn,
                "Mean-stress rule 'soderberg' requires yield strength sy > 0 MPa.",
            );
        }
        ui.add_space(theme::SP_XS);
        let bg = theme::solid_accent_bg(dark);
        let ink = theme::on_solid(bg);
        let btn = egui::Button::new(theme::semibold("Analyze").color(ink)).fill(bg).corner_radius(theme::r_sm());
        if ui
            .add_enabled(!st.channel.is_empty() && chan_valid, btn)
            .on_disabled_hover_text("Choose a channel and correct the inputs first")
            .clicked()
        {
            let curve = monitor::curve_from_args_with_sy(
                st.sf_mpa * 1e6,
                st.b,
                st.su_mpa * 1e6,
                st.sy_mpa * 1e6,
                st.se_mpa * 1e6,
                mean_name,
            );
            let sa = StressAnalysis {
                curve,
                gate: if st.method == 0 { st.gate } else { 0.0 },
                nseg: 8,
                f_min: 0.0,
                f_max: 0.0,
                steinberg: Steinberg { z_allow: st.z_allow, n_ref: 2e7, b: 6.4 },
                fn_hz: st.fn_hz,
            };
            let res_case = &results[st.case_ix];
            let method_lbl = monitor::METHODS[st.method];
            st.out = Some(
                monitor::analyze_stress_channel(
                    res_case,
                    &st.channel,
                    st.scale,
                    st.offset,
                    method_lbl,
                    &sa,
                    st.t_skip,
                )
                .map(|r| {
                    let mut s = format!("fatigue of '{}' by {method_lbl} (case {}):\n", st.channel, res_case.case);
                    for (n, v, u) in &r.metrics {
                        s += &format!("  {n}: {v:.4e} {u}\n");
                    }
                    if !r.note.is_empty() {
                        s += &format!("  note: {}\n", r.note);
                    }
                    s
                }),
            );
        }
    });

    match &st.out {
        Some(Ok(t)) => {
            ui.add_space(theme::SP_SM);
            viewkit::card(ui, "Fatigue assessment", None, |ui| {
                egui::Frame::new()
                    .fill(theme::well_fill(dark))
                    .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
                    .corner_radius(CornerRadius::same(theme::r_sm()))
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(RichText::new(t).monospace().small().color(theme::ink_primary(dark)));
                    });
            });
        }
        Some(Err(e)) => {
            ui.add_space(theme::SP_SM);
            viewkit::status_banner(ui, viewkit::Severity::Error, e);
        }
        None => {}
    }
}

fn component_tab(ui: &mut egui::Ui, st: &mut St) {
    let dark = ui.visuals().dark_mode;
    viewkit::card(ui, "Rolling bearing, basic rating life (ISO 281)", None, |ui| {
        row(ui, "Dynamic rating C", "N", &mut st.brg_c, 1e-6, f64::INFINITY, 100.0, "Must be > 0");
        row(ui, "Equivalent load P", "N", &mut st.brg_p, 1e-6, f64::INFINITY, 50.0, "Must be > 0");
        row(ui, "Speed", "rpm", &mut st.brg_rpm, 1e-6, f64::INFINITY, 10.0, "Must be > 0");
        row(ui, "Reliability", "%", &mut st.brg_rel, 90.0, 99.9, 0.5, "90 … 99.9: life factor a1");
        ui.checkbox(&mut st.brg_roller, "Roller bearing (p = 10/3), off: ball (p = 3)");
        ui.add_space(theme::SP_XS);
        if st.brg_c > 0.0 && st.brg_p > 0.0 && st.brg_rpm > 0.0 {
            let kind = if st.brg_roller { BearingKind::Roller } else { BearingKind::Ball };
            let l = bearing::l10_mrev(st.brg_c, st.brg_p, kind);
            let a1 = bearing::a1_reliability(st.brg_rel);
            ui.label(
                RichText::new(format!(
                    "L10 = {l:.4e} million revolutions = {:.4e} h; at {:.0} % reliability (a1 = {a1:.2}): {:.4e} h",
                    bearing::mrev_to_hours(l, st.brg_rpm),
                    st.brg_rel,
                    bearing::mrev_to_hours(l, st.brg_rpm) * a1
                ))
                .monospace()
                .color(theme::ink_primary(dark)),
            );
        } else {
            viewkit::status_banner(
                ui,
                viewkit::Severity::Warn,
                "Bearing life requires dynamic rating C > 0, equivalent load P > 0, and speed > 0 rpm.",
            );
        }
    });
    ui.add_space(theme::SP_SM);

    viewkit::card(ui, "Thermal cycling, Coffin-Manson", Some("N = Nref (ΔTref / ΔT)^n"), |ui| {
        row(ui, "Nref", "cycles", &mut st.cm_nref, 1.0, f64::INFINITY, 1000.0, "Must be > 0");
        row(ui, "ΔTref", "K", &mut st.cm_dtref, 1e-6, f64::INFINITY, 1.0, "Must be > 0");
        row(ui, "ΔT", "K", &mut st.cm_dt, 1e-6, f64::INFINITY, 1.0, "Must be > 0");
        row(ui, "Exponent n", "", &mut st.cm_n, 1e-6, 20.0, 0.05, "Must be > 0");
        ui.add_space(theme::SP_XS);
        if st.cm_nref > 0.0 && st.cm_dtref > 0.0 && st.cm_dt > 0.0 && st.cm_n > 0.0 {
            ui.label(
                RichText::new(format!(
                    "N = {:.4e} cycles",
                    thermal::coffin_manson(st.cm_nref, st.cm_dtref, st.cm_dt, st.cm_n)
                ))
                .monospace()
                .color(theme::ink_primary(dark)),
            );
        } else {
            viewkit::status_banner(
                ui,
                viewkit::Severity::Warn,
                "Coffin-Manson life requires Nref > 0, ΔTref > 0, ΔT > 0, and exponent n > 0.",
            );
        }
    });
    ui.add_space(theme::SP_SM);

    viewkit::card(ui, "Temperature aging, Arrhenius", None, |ui| {
        row(ui, "Lref", "h", &mut st.ar_lref, 1e-6, f64::INFINITY, 100.0, "Must be > 0");
        row(ui, "Tref", "K", &mut st.ar_tref, 1.0, f64::INFINITY, 1.0, "Absolute temperature > 0 K");
        row(ui, "T", "K", &mut st.ar_t, 1.0, f64::INFINITY, 1.0, "Absolute temperature > 0 K");
        row(ui, "Ea", "eV", &mut st.ar_ea, 1e-6, 20.0, 0.01, "Activation energy > 0 eV");
        ui.add_space(theme::SP_XS);
        if st.ar_lref > 0.0 && st.ar_t > 0.0 && st.ar_tref > 0.0 && st.ar_ea > 0.0 {
            ui.label(
                RichText::new(format!(
                    "L = {:.4e} h (10 K rule: {:.4e} h)",
                    thermal::arrhenius_life(st.ar_lref, st.ar_tref, st.ar_t, st.ar_ea),
                    thermal::ten_degree_life(st.ar_lref, st.ar_tref, st.ar_t, 10.0)
                ))
                .monospace()
                .color(theme::ink_primary(dark)),
            );
        } else {
            viewkit::status_banner(
                ui,
                viewkit::Severity::Warn,
                "Arrhenius aging requires Lref > 0, Tref > 0 K, T > 0 K, and activation energy Ea > 0 eV.",
            );
        }
    });
}
