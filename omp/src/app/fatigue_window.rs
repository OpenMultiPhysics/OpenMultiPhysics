//! Fatigue / life window: fatigue damage of any result channel (rainflow + S-N + Palmgren-Miner, spectral
//! methods, Steinberg) through [`omp::life::fatigue_tool`], and quick component-life estimates (bearing L10,
//! Coffin-Manson, Arrhenius) from [`omp::life`]. Reads results only.

use super::{detach, theme};
use eframe::egui::{self, RichText};
use omp::life::bearing::{self, BearingKind};
use omp::life::thermal;
use omp::run::CaseResult;
use serde_json::json;
use std::cell::RefCell;
use std::sync::Arc;

const METHODS: [(&str, &str); 5] = [
    ("rainflow", "Rainflow + S-N (time history)"),
    ("dirlik", "Spectral: Dirlik"),
    ("narrow_band", "Spectral: narrow band"),
    ("tovo_benasciutti", "Spectral: Tovo-Benasciutti"),
    ("steinberg", "Steinberg 3-band (random vibration)"),
];
const MEAN: [&str; 5] = ["none", "goodman", "gerber", "soderberg", "morrow"];

#[derive(PartialEq, Clone, Copy)]
enum Tab {
    Channel,
    Component,
}

struct St {
    tab: Tab,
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
    se_mpa: f64,
    mean: usize,
    z_allow: f64,
    fn_hz: f64,
    out: Option<Result<String, String>>,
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
            tab: Tab::Channel,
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
            se_mpa: 0.0,
            mean: 0,
            z_allow: 1e-3,
            fn_hz: 0.0,
            out: None,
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
    static STATE: RefCell<Option<St>> = const { RefCell::new(None) };
}

fn open_id() -> egui::Id {
    egui::Id::unique("omp_fatigue_window_open")
}

pub fn is_open(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(open_id())).unwrap_or(false)
}

pub fn set_open(ctx: &egui::Context, open: bool) {
    ctx.data_mut(|d| d.insert_temp(open_id(), open));
    ctx.request_repaint();
}

/// Draws the window when open.
pub fn show(ctx: &egui::Context, results: &Arc<Vec<CaseResult>>) {
    let mut open = is_open(ctx);
    if !open {
        return;
    }
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let st = s.get_or_insert_with(St::new);
        detach::native_window(ctx, "fatigue_window", "Fatigue and life", [680.0, 640.0], &mut open, |ui| body(ui, st, results));
    });
    if !open {
        set_open(ctx, false);
    }
}

fn row(ui: &mut egui::Ui, label: &str, v: &mut f64, speed: f64, tip: &str) {
    ui.label(label);
    ui.add(egui::DragValue::new(v).speed(speed).max_decimals(6)).on_hover_text(tip);
    ui.end_row();
}

fn body(ui: &mut egui::Ui, st: &mut St, results: &Arc<Vec<CaseResult>>) {
    ui.horizontal(|ui| {
        ui.selectable_value(&mut st.tab, Tab::Channel, "Result channel");
        ui.selectable_value(&mut st.tab, Tab::Component, "Component life");
    });
    ui.separator();
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| match st.tab {
        Tab::Channel => channel_tab(ui, st, results),
        Tab::Component => component_tab(ui, st),
    });
}

fn channel_tab(ui: &mut egui::Ui, st: &mut St, results: &Arc<Vec<CaseResult>>) {
    let dark = ui.visuals().dark_mode;
    let ok: Vec<usize> = (0..results.len()).filter(|&i| results[i].error.is_none() && !results[i].channels.is_empty()).collect();
    if ok.is_empty() {
        ui.label(RichText::new("Run the model first: the channel of a result is treated as a stress history.").color(theme::warn(dark)));
        return;
    }
    if !ok.contains(&st.case_ix) {
        st.case_ix = ok[0];
    }
    let res = &results[st.case_ix];
    ui.horizontal(|ui| {
        ui.label("Case");
        egui::ComboBox::from_id_salt("fat_case").selected_text(format!("{}: {}", st.case_ix, res.case_name)).show_ui(ui, |ui| {
            for &i in &ok {
                ui.selectable_value(&mut st.case_ix, i, format!("{}: {}", i, results[i].case_name));
            }
        });
    });
    ui.horizontal(|ui| {
        ui.label("Channel");
        ui.add(egui::TextEdit::singleline(&mut st.filter).hint_text("filter …").desired_width(120.0));
    });
    let f = st.filter.to_lowercase();
    let mut names: Vec<(String, &str)> = res.channels.iter().map(|c| (format!("{} | {}", c.comp, c.name), c.unit.as_str())).filter(|(n, _)| f.is_empty() || n.to_lowercase().contains(&f)).collect();
    names.sort_by(|a, b| a.0.cmp(&b.0));
    egui::ComboBox::from_id_salt("fat_chan").selected_text(if st.channel.is_empty() { "choose a channel".to_string() } else { st.channel.clone() }).width(320.0).show_ui(ui, |ui| {
        for (n, u) in &names {
            ui.selectable_value(&mut st.channel, n.clone(), format!("{n}  [{u}]"));
        }
    });
    ui.add_space(4.0);
    ui.label(RichText::new("Stress [Pa] = scale · channel + offset").small().weak());
    ui.horizontal(|ui| {
        ui.label("Method");
        egui::ComboBox::from_id_salt("fat_method").selected_text(METHODS[st.method].1).show_ui(ui, |ui| {
            for (i, (_, l)) in METHODS.iter().enumerate() {
                ui.selectable_value(&mut st.method, i, *l);
            }
        });
    });
    egui::Grid::new("fat_grid").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
        row(ui, "Scale", &mut st.scale, 0.1, "Channel to stress [Pa] (1 when the channel is already a stress in Pa)");
        row(ui, "Offset [Pa]", &mut st.offset, 1e3, "");
        row(ui, "Skip start [s]", &mut st.t_skip, 0.01, "Ignore the start-up transient");
        row(ui, "Rainflow gate [Pa]", &mut st.gate, 1e3, "Ranges below this are dropped");
        row(ui, "σf' [MPa]", &mut st.sf_mpa, 10.0, "Basquin fatigue strength coefficient");
        row(ui, "Exponent b", &mut st.b, 0.005, "Basquin exponent (negative)");
        row(ui, "Ultimate su [MPa]", &mut st.su_mpa, 10.0, "For the mean-stress rule");
        row(ui, "Endurance limit se [MPa]", &mut st.se_mpa, 5.0, "0: none");
        if st.method == 4 {
            row(ui, "z allowed [m]", &mut st.z_allow, 1e-4, "Steinberg allowed displacement");
        }
        if st.method == 4 {
            row(ui, "Natural frequency [Hz]", &mut st.fn_hz, 1.0, "0: from the PSD");
        }
    });
    ui.horizontal(|ui| {
        ui.label("Mean-stress rule");
        egui::ComboBox::from_id_salt("fat_mean").selected_text(MEAN[st.mean]).show_ui(ui, |ui| {
            for (i, m) in MEAN.iter().enumerate() {
                ui.selectable_value(&mut st.mean, i, *m);
            }
        });
    });
    if ui.add_enabled(!st.channel.is_empty(), egui::Button::new(RichText::new("Analyze").strong())).clicked() {
        let a = json!({
            "channel": st.channel, "method": METHODS[st.method].0, "scale": st.scale, "offset": st.offset,
            "t_skip": st.t_skip, "gate": st.gate, "sf": st.sf_mpa * 1e6, "b": st.b, "su": st.su_mpa * 1e6,
            "se": st.se_mpa * 1e6, "mean_correction": MEAN[st.mean], "z_allow": st.z_allow, "natural_frequency": st.fn_hz,
        });
        st.out = Some(omp::life::fatigue_tool(&results[st.case_ix], &a));
    }
    match &st.out {
        Some(Ok(t)) => {
            ui.label(RichText::new(t).monospace().small());
        }
        Some(Err(e)) => {
            ui.colored_label(theme::error(dark), e);
        }
        None => {}
    }
}

fn component_tab(ui: &mut egui::Ui, st: &mut St) {
    ui.label(RichText::new("Rolling bearing, basic rating life (ISO 281)").strong());
    egui::Grid::new("brg").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
        row(ui, "Dynamic rating C [N]", &mut st.brg_c, 100.0, "");
        row(ui, "Equivalent load P [N]", &mut st.brg_p, 50.0, "");
        row(ui, "Speed [rpm]", &mut st.brg_rpm, 10.0, "");
        row(ui, "Reliability [%]", &mut st.brg_rel, 0.5, "90 ... 99: life factor a1");
    });
    ui.checkbox(&mut st.brg_roller, "Roller bearing (p = 10/3), off: ball (p = 3)");
    if st.brg_c > 0.0 && st.brg_p > 0.0 && st.brg_rpm > 0.0 {
        let kind = if st.brg_roller { BearingKind::Roller } else { BearingKind::Ball };
        let l = bearing::l10_mrev(st.brg_c, st.brg_p, kind);
        let a1 = bearing::a1_reliability(st.brg_rel);
        ui.label(format!("L10 = {l:.4e} million revolutions = {:.4e} h; at {:.0} % reliability (a1 = {a1:.2}): {:.4e} h", bearing::mrev_to_hours(l, st.brg_rpm), st.brg_rel, bearing::mrev_to_hours(l, st.brg_rpm) * a1));
    }
    ui.separator();
    ui.label(RichText::new("Thermal cycling, Coffin-Manson  N = Nref (ΔTref / ΔT)^n").strong());
    egui::Grid::new("cm").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
        row(ui, "Nref [cycles]", &mut st.cm_nref, 1000.0, "");
        row(ui, "ΔTref [K]", &mut st.cm_dtref, 1.0, "");
        row(ui, "ΔT [K]", &mut st.cm_dt, 1.0, "");
        row(ui, "Exponent n", &mut st.cm_n, 0.05, "");
    });
    if st.cm_dt > 0.0 {
        ui.label(format!("N = {:.4e} cycles", thermal::coffin_manson(st.cm_nref, st.cm_dtref, st.cm_dt, st.cm_n)));
    }
    ui.separator();
    ui.label(RichText::new("Temperature aging, Arrhenius").strong());
    egui::Grid::new("ar").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
        row(ui, "Lref [h]", &mut st.ar_lref, 100.0, "");
        row(ui, "Tref [K]", &mut st.ar_tref, 1.0, "");
        row(ui, "T [K]", &mut st.ar_t, 1.0, "");
        row(ui, "Ea [eV]", &mut st.ar_ea, 0.01, "");
    });
    if st.ar_t > 0.0 && st.ar_tref > 0.0 {
        ui.label(format!("L = {:.4e} h (10 K rule: {:.4e} h)", thermal::arrhenius_life(st.ar_lref, st.ar_tref, st.ar_t, st.ar_ea), thermal::ten_degree_life(st.ar_lref, st.ar_tref, st.ar_t, 10.0)));
    }
}
