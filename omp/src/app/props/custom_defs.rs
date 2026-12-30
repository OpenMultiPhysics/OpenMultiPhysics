//! Custom definition editors, preset cloning helpers, and JSON import/export studios for
//! physics component inputs that accept custom definitions:
//! - Power semiconductors (`el_mosfet`, `el_igbt`, `el_diode`) and switching converter bridges
//!   (`el_half_bridge`, `el_hbridge`, `el_inverter3`), including inline custom IGBT / MOSFET
//!   datasheet parameter editing and `omp-device/v1` JSON import / template / export.
//! - Analog / logic transistors (`el_nmos`, `el_pmos`, `el_npn`, `el_pnp`) with preset-to-custom
//!   cloning and inline `omp-device/v1` JSON editing.
//! - Electric machines (`el_pmsm`, `el_induction`, `el_dc_motor`) with preset-to-custom cloning
//!   and Machine LUT JSON file browsing.
//! - Lifecycle & reliability monitors (`ctl_life_*`) with persistent user preset library
//!   management (`~/.openmultiphysics/life_presets.json`) and portable inline `preset_json`
//!   editing for Projection, Power Module, S–N Fatigue, Thermal Aging, Capacitor, and Creep.
//! - Structured inline JSON lookup tables (`el_solenoid` 2D LUTs `psi_lut`/`force_lut` and
//!   `ctl_lut3d` `inline_json`) with starter templates, validation, and file load/save.

use super::super::icons::{self, ui as ic};
use super::super::{detach, theme, viewkit};
use super::expr_editor::num_edit;
use super::str_param;
use eframe::egui::{self, RichText};
use omp::circuit::devices::{
    self, BjtJson, DeviceDataJson, DeviceJson, ImportedDevice, LogicMosJson, LossesJson, PowerDiodeJson,
    PowerSwitchJson, SwitchKind, SwitchSpec, ThermalJson,
};
use omp::life::power_module::PM_BONDWIRE_PRESETS;
use omp::life::presets::{
    self as life_presets, AgingCustomPreset, CapacitorCustomPreset, CreepCustomPreset, LifePresetEntry,
    LifePresetLibrary, OPERATING_PRESETS, PowerModulePreset, ProjectionPreset, SnCustomPreset,
};
use omp::model::{Component, Value};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------------------------
// Semiconductor & converter bridge device custom definitions (`omp-device/v1` + inline fields)
// ---------------------------------------------------------------------------------------------

pub(super) fn is_converter_bridge_kind(kind: &str) -> bool {
    matches!(kind, "el_half_bridge" | "el_hbridge" | "el_inverter3")
}

pub(super) fn is_semiconductor_kind(kind: &str) -> bool {
    matches!(
        kind,
        "el_mosfet"
            | "el_igbt"
            | "el_nmos"
            | "el_pmos"
            | "el_npn"
            | "el_pnp"
            | "el_diode"
            | "el_half_bridge"
            | "el_hbridge"
            | "el_inverter3"
    )
}

fn active_bridge_switch_kind(comp: &Component) -> SwitchKind {
    match str_param(comp, "device").as_str() {
        "IGBT" => SwitchKind::Igbt,
        "Ideal switch" => SwitchKind::Ideal,
        _ => SwitchKind::Mosfet,
    }
}

fn tdb_cli_kind_flag(comp: &Component) -> &'static str {
    match comp.kind.as_str() {
        "el_mosfet" => "mosfet",
        "el_igbt" => "igbt",
        "el_diode" => "diode",
        "el_nmos" => "nmos",
        "el_pmos" => "pmos",
        "el_npn" => "npn",
        "el_pnp" => "pnp",
        "el_half_bridge" | "el_hbridge" | "el_inverter3" => match active_bridge_switch_kind(comp) {
            SwitchKind::Igbt => "igbt",
            _ => "mosfet",
        },
        _ => "mosfet",
    }
}

fn looks_like_raw_tdb_json(raw: &str) -> bool {
    let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(raw) else {
        return false;
    };
    !map.contains_key("kind")
        && (map.contains_key("switch")
            || map.contains_key("c_oss")
            || map.contains_key("housing_type")
            || map.contains_key("manufacturer")
            || map.contains_key("v_abs_max"))
}

fn imported_kind_label(dev: &ImportedDevice) -> &'static str {
    match dev {
        ImportedDevice::Switch { spec, .. } => match spec.kind {
            SwitchKind::Mosfet => "power MOSFET",
            SwitchKind::Igbt => "IGBT",
            SwitchKind::Diode => "diode",
            SwitchKind::Ideal => "ideal switch",
        },
        ImportedDevice::LogicMos { spec, .. } => {
            if spec.is_pmos {
                "PMOS"
            } else {
                "NMOS"
            }
        }
        ImportedDevice::Bjt { spec, .. } => {
            if spec.is_pnp {
                "PNP BJT"
            } else {
                "NPN BJT"
            }
        }
    }
}

fn param_num(comp: &Component, key: &str, default: f64) -> f64 {
    match comp.params.get(key) {
        Some(Value::Num(v)) => *v,
        Some(Value::Int(i)) => *i as f64,
        _ => default,
    }
}

fn param_bool(comp: &Component, key: &str, default: bool) -> bool {
    match comp.params.get(key) {
        Some(Value::Bool(b)) => *b,
        _ => default,
    }
}

fn apply_power_switch_params(comp: &mut Component, spec: &SwitchSpec, is_diode: bool) {
    let set_num = |comp: &mut Component, k: &str, v: f64| {
        comp.params.insert(k.to_string(), Value::Num(v));
    };
    let set_bool = |comp: &mut Component, k: &str, v: bool| {
        comp.params.insert(k.to_string(), Value::Bool(v));
    };
    set_num(comp, "eon", if is_diode { 0.0 } else { spec.loss.e_on * 1e3 });
    set_num(comp, "eoff", if is_diode { 0.0 } else { spec.loss.e_off * 1e3 });
    set_num(comp, "err", spec.loss.e_rr * 1e3);
    set_num(comp, "i_ref", spec.loss.i_ref);
    set_num(comp, "v_ref", spec.loss.v_ref);
    set_num(comp, "ke", spec.loss.ke);
    set_num(comp, "kv", spec.loss.kv);
    set_num(comp, "tc_e", spec.loss.tc_e);
    if spec.thermal.r_jc > 0.0 {
        set_bool(comp, "thermal", true);
        set_num(comp, "rth_jc", spec.thermal.r_jc);
        set_num(comp, "tau1", spec.thermal.tau1);
        set_num(comp, "tau2", spec.thermal.tau2);
        if spec.thermal.r_ca > 0.0 {
            set_num(comp, "r_ca", spec.thermal.r_ca);
        }
    } else {
        set_bool(comp, "thermal", false);
    }
}

fn apply_imported_device(comp: &mut Component, imported: ImportedDevice) -> Result<String, String> {
    let set_num = |comp: &mut Component, k: &str, v: f64| {
        comp.params.insert(k.to_string(), Value::Num(v));
    };
    let set_bool = |comp: &mut Component, k: &str, v: bool| {
        comp.params.insert(k.to_string(), Value::Bool(v));
    };
    let set_choice = |comp: &mut Component, k: &str, v: &str| {
        comp.params.insert(k.to_string(), Value::Choice(v.to_string()));
    };

    let comp_kind = comp.kind.clone();
    match (comp_kind.as_str(), imported) {
        ("el_mosfet", ImportedDevice::Switch { name, spec }) if spec.kind == SwitchKind::Mosfet => {
            set_choice(comp, "preset", "Custom");
            set_bool(comp, "use_curve", false);
            set_num(comp, "vth", spec.v_th);
            set_num(comp, "rds_on", spec.r_on);
            set_num(comp, "tc_r", spec.tc_r);
            if let Some(d) = spec.diode {
                set_num(comp, "vf", d.vf);
                set_num(comp, "rd", d.rd);
            }
            apply_power_switch_params(comp, &spec, false);
            Ok(name)
        }
        ("el_igbt", ImportedDevice::Switch { name, spec }) if spec.kind == SwitchKind::Igbt => {
            set_choice(comp, "preset", "Custom");
            set_bool(comp, "use_curve", false);
            set_num(comp, "vth", spec.v_th);
            set_num(comp, "vce0", spec.v_ce0);
            set_num(comp, "rce", spec.r_ce);
            set_num(comp, "tc_vce", spec.tc_vce);
            if let Some(d) = spec.diode {
                set_num(comp, "vf", d.vf);
                set_num(comp, "rd", d.rd);
            }
            apply_power_switch_params(comp, &spec, false);
            Ok(name)
        }
        ("el_half_bridge" | "el_hbridge" | "el_inverter3", ImportedDevice::Switch { name, spec })
            if spec.kind == SwitchKind::Mosfet =>
        {
            set_choice(comp, "model", "Switching (PWM, power devices)");
            set_choice(comp, "device", "MOSFET");
            set_choice(comp, "mosfet", "Custom");
            set_bool(comp, "use_curve", false);
            set_num(comp, "vth", spec.v_th);
            set_num(comp, "rds_on", spec.r_on);
            set_num(comp, "tc_r", spec.tc_r);
            if let Some(d) = spec.diode {
                set_num(comp, "vf", d.vf);
                set_num(comp, "rd", d.rd);
            }
            apply_power_switch_params(comp, &spec, false);
            Ok(name)
        }
        ("el_half_bridge" | "el_hbridge" | "el_inverter3", ImportedDevice::Switch { name, spec })
            if spec.kind == SwitchKind::Igbt =>
        {
            set_choice(comp, "model", "Switching (PWM, power devices)");
            set_choice(comp, "device", "IGBT");
            set_choice(comp, "igbt", "Custom");
            set_bool(comp, "use_curve", false);
            set_num(comp, "vth", spec.v_th);
            set_num(comp, "vce0", spec.v_ce0);
            set_num(comp, "rce", spec.r_ce);
            set_num(comp, "tc_vce", spec.tc_vce);
            if let Some(d) = spec.diode {
                set_num(comp, "vf", d.vf);
                set_num(comp, "rd", d.rd);
            }
            apply_power_switch_params(comp, &spec, false);
            Ok(name)
        }
        ("el_diode", ImportedDevice::Switch { name, spec }) if spec.kind == SwitchKind::Diode => {
            set_choice(comp, "mode", "Piecewise linear (V_f + r_d)");
            set_choice(comp, "preset", "Custom");
            set_bool(comp, "use_curve", false);
            if let Some(d) = spec.diode {
                set_num(comp, "vf", d.vf);
                set_num(comp, "rd", d.rd);
                set_num(comp, "tc_vf", d.tc_vf);
            }
            apply_power_switch_params(comp, &spec, true);
            Ok(name)
        }
        (k @ ("el_nmos" | "el_pmos"), ImportedDevice::LogicMos { name, spec }) => {
            let is_pmos = k == "el_pmos";
            if spec.is_pmos != is_pmos {
                return Err(format!(
                    "device JSON is {}, but this component is {} ({k})",
                    if spec.is_pmos { "PMOS" } else { "NMOS" },
                    if is_pmos { "PMOS" } else { "NMOS" }
                ));
            }
            set_choice(comp, "preset", "Custom");
            comp.params.insert("device_json".to_string(), Value::Text(String::new()));
            set_num(comp, "w", spec.w);
            set_num(comp, "l", spec.l);
            set_num(comp, "vth0", if is_pmos { -spec.vth0.abs() } else { spec.vth0.abs() });
            set_num(comp, "mu0", spec.mu0);
            set_num(comp, "tox", spec.tox);
            set_num(comp, "gamma", spec.gamma);
            set_num(comp, "phi_f", if spec.phi_f < 0.55 { 2.0 * spec.phi_f } else { spec.phi_f });
            set_num(comp, "lambda", spec.lambda);
            set_num(comp, "vsat", spec.vsat);
            set_num(comp, "theta", spec.theta);
            set_num(comp, "dibl", spec.dibl);
            set_num(comp, "alpha_vth", if is_pmos { -spec.alpha_vth } else { spec.alpha_vth });
            set_num(comp, "k_mu", spec.k_mu.abs());
            let cj0_area = if spec.cj0 > 0.0 && spec.cj0 < 1e-8 {
                spec.cj0 / (3.0 * spec.w * spec.l).max(1e-18)
            } else if spec.cj0 >= 1e-8 {
                spec.cj0
            } else {
                1.0e-3
            };
            set_num(comp, "cj0", cj0_area);
            set_num(comp, "cgso", spec.cgso);
            set_num(comp, "cgdo", spec.cgdo);
            set_num(comp, "cgbo", spec.cgbo);
            if spec.thermal.r_jc > 0.0 {
                set_bool(comp, "thermal", true);
                set_num(comp, "rth_jc", spec.thermal.r_jc);
                if spec.thermal.r_ca > 0.0 {
                    set_num(comp, "r_ca", spec.thermal.r_ca);
                }
                if spec.thermal.tau1 > 0.0 {
                    set_num(comp, "c_th", spec.thermal.tau1 / spec.thermal.r_jc);
                }
            } else {
                set_bool(comp, "thermal", false);
            }
            Ok(name)
        }
        (k @ ("el_npn" | "el_pnp"), ImportedDevice::Bjt { name, spec }) => {
            let is_pnp = k == "el_pnp";
            if spec.is_pnp != is_pnp {
                return Err(format!(
                    "device JSON is {}, but this component is {} ({k})",
                    if spec.is_pnp { "PNP" } else { "NPN" },
                    if is_pnp { "PNP" } else { "NPN" }
                ));
            }
            set_choice(comp, "preset", "Custom");
            comp.params.insert("device_json".to_string(), Value::Text(String::new()));
            set_num(comp, "is", spec.is);
            set_num(comp, "bf", spec.bf);
            set_num(comp, "br", spec.br);
            set_num(comp, "nf", spec.nf);
            set_num(comp, "nr", spec.nr);
            set_num(comp, "vaf", spec.vaf);
            set_num(comp, "var", spec.var);
            set_num(comp, "ikf", spec.ikf);
            set_num(comp, "rb", spec.rb);
            set_num(comp, "rc", spec.rc);
            set_num(comp, "re", spec.re);
            set_num(comp, "cje", spec.cje);
            set_num(comp, "cjc", spec.cjc);
            set_num(comp, "tf", spec.tf);
            set_num(comp, "tr", spec.tr);
            set_num(comp, "eg", spec.eg);
            set_num(comp, "xti", spec.xti);
            set_num(comp, "xtb", spec.xtb);
            if spec.thermal.r_jc > 0.0 {
                set_bool(comp, "thermal", true);
                set_num(comp, "rth_jc", spec.thermal.r_jc);
                if spec.thermal.r_ca > 0.0 {
                    set_num(comp, "r_ca", spec.thermal.r_ca);
                }
                if spec.thermal.tau1 > 0.0 {
                    set_num(comp, "c_th", spec.thermal.tau1 / spec.thermal.r_jc);
                }
            } else {
                set_bool(comp, "thermal", false);
            }
            Ok(name)
        }
        (k, other) => {
            Err(format!("device JSON is a {}, incompatible with component kind '{k}'", imported_kind_label(&other)))
        }
    }
}

/// Builds a starter `omp-device/v1` JSON document matching `comp`'s kind and active device type.
fn device_json_template(comp: &Component, from_current: bool) -> String {
    let thermal_block = |comp: &Component, def_rjc: f64, def_t1: f64, def_t2: f64| {
        if from_current && !param_bool(comp, "thermal", true) {
            None
        } else {
            Some(ThermalJson {
                r_jc: Some(if from_current { param_num(comp, "rth_jc", def_rjc) } else { def_rjc }),
                tau1: Some(if from_current { param_num(comp, "tau1", def_t1) } else { def_t1 }),
                tau2: Some(if from_current { param_num(comp, "tau2", def_t2) } else { def_t2 }),
                frac1: Some(0.6),
                r_ca: Some(if from_current { param_num(comp, "r_ca", 0.5) } else { 0.5 }),
                feedback: Some(true),
                ..Default::default()
            })
        }
    };
    let losses_block = |comp: &Component, eon_mj: f64, eoff_mj: f64, err_mj: f64, ir: f64, vr: f64, ke: f64, kv: f64| {
        LossesJson {
            e_on: Some((if from_current { param_num(comp, "eon", eon_mj) } else { eon_mj }) * 1e-3),
            e_off: Some((if from_current { param_num(comp, "eoff", eoff_mj) } else { eoff_mj }) * 1e-3),
            e_rr: Some((if from_current { param_num(comp, "err", err_mj) } else { err_mj }) * 1e-3),
            i_ref: Some(if from_current { param_num(comp, "i_ref", ir) } else { ir }),
            v_ref: Some(if from_current { param_num(comp, "v_ref", vr) } else { vr }),
            ke: Some(if from_current { param_num(comp, "ke", ke) } else { ke }),
            kv: Some(if from_current { param_num(comp, "kv", kv) } else { kv }),
            tc_e: Some(if from_current { param_num(comp, "tc_e", 0.003) } else { 0.003 }),
            t_ref: Some(25.0),
            ..Default::default()
        }
    };

    let is_igbt = comp.kind == "el_igbt"
        || (is_converter_bridge_kind(&comp.kind) && active_bridge_switch_kind(comp) == SwitchKind::Igbt);
    let is_mosfet = comp.kind == "el_mosfet"
        || (is_converter_bridge_kind(&comp.kind) && active_bridge_switch_kind(comp) != SwitchKind::Igbt);

    let data = if is_igbt {
        DeviceDataJson::Igbt(PowerSwitchJson {
            v_max: Some(1200.0),
            i_nom: Some(75.0),
            v_th: Some(if from_current { param_num(comp, "vth", 5.5) } else { 5.5 }),
            v_ce0: Some(if from_current { param_num(comp, "vce0", 1.0) } else { 1.0 }),
            r_ce: Some(if from_current { param_num(comp, "rce", 0.014) } else { 0.014 }),
            tc_vce: Some(if from_current { param_num(comp, "tc_vce", 1e-3) } else { 1e-3 }),
            diode: Some(PowerDiodeJson {
                vf: Some(if from_current { param_num(comp, "vf", 1.1) } else { 1.1 }),
                rd: Some(if from_current { param_num(comp, "rd", 0.010) } else { 0.010 }),
                tc_vf: Some(-1.5e-3),
                tc_rd: Some(0.003),
                ..Default::default()
            }),
            losses: Some(losses_block(comp, 5.5, 6.0, 3.0, 75.0, 600.0, 1.0, 1.3)),
            thermal: thermal_block(comp, 0.35, 5e-3, 0.1),
            ..Default::default()
        })
    } else if is_mosfet {
        DeviceDataJson::Mosfet(PowerSwitchJson {
            v_max: Some(1200.0),
            i_nom: Some(30.0),
            v_th: Some(if from_current { param_num(comp, "vth", 4.0) } else { 4.0 }),
            r_on: Some(if from_current { param_num(comp, "rds_on", 0.08) } else { 0.08 }),
            tc_r: Some(if from_current { param_num(comp, "tc_r", 0.004) } else { 0.004 }),
            diode: Some(PowerDiodeJson {
                vf: Some(if from_current { param_num(comp, "vf", 0.9) } else { 0.9 }),
                rd: Some(if from_current { param_num(comp, "rd", 0.04) } else { 0.04 }),
                tc_vf: Some(-2e-3),
                tc_rd: Some(0.003),
                ..Default::default()
            }),
            losses: Some(losses_block(comp, 0.45, 0.15, 0.02, 20.0, 800.0, 1.1, 1.0)),
            thermal: thermal_block(comp, 0.7, 2e-3, 0.05),
            ..Default::default()
        })
    } else if comp.kind == "el_diode" {
        DeviceDataJson::Diode(PowerDiodeJson {
            v_max: Some(600.0),
            i_nom: Some(15.0),
            vf: Some(if from_current { param_num(comp, "vf", 0.7) } else { 0.7 }),
            rd: Some(if from_current { param_num(comp, "rd", 0.01) } else { 0.01 }),
            tc_vf: Some(if from_current { param_num(comp, "tc_vf", -2e-3) } else { -2e-3 }),
            tc_rd: Some(0.003),
            losses: Some(losses_block(comp, 0.0, 0.0, 0.05, 15.0, 400.0, 1.0, 1.0)),
            thermal: thermal_block(comp, 1.0, 2e-3, 0.05),
            ..Default::default()
        })
    } else if matches!(comp.kind.as_str(), "el_nmos" | "el_pmos") {
        let is_pmos = comp.kind == "el_pmos";
        let j = LogicMosJson {
            is_pmos: Some(is_pmos),
            w: Some(if from_current { param_num(comp, "w", if is_pmos { 2e-6 } else { 1e-6 }) } else if is_pmos { 2e-6 } else { 1e-6 }),
            l: Some(if from_current { param_num(comp, "l", 180e-9) } else { 180e-9 }),
            vth0: Some(if from_current { param_num(comp, "vth0", 0.45).abs() } else { 0.45 }),
            mu0: Some(if from_current { param_num(comp, "mu0", if is_pmos { 0.015 } else { 0.045 }) } else if is_pmos { 0.015 } else { 0.045 }),
            tox: Some(if from_current { param_num(comp, "tox", 4.0e-9) } else { 4.0e-9 }),
            gamma: Some(if from_current { param_num(comp, "gamma", 0.42) } else { 0.42 }),
            phi_f: Some(if from_current { param_num(comp, "phi_f", 0.7) } else { 0.7 }),
            lambda: Some(if from_current { param_num(comp, "lambda", 0.1) } else { 0.1 }),
            vsat: Some(if from_current { param_num(comp, "vsat", if is_pmos { 8e4 } else { 1e5 }) } else if is_pmos { 8e4 } else { 1e5 }),
            theta: Some(if from_current { param_num(comp, "theta", 0.2) } else { 0.2 }),
            dibl: Some(if from_current { param_num(comp, "dibl", 0.05) } else { 0.05 }),
            alpha_vth: Some(if from_current {
                let a_raw = param_num(comp, "alpha_vth", if is_pmos { 1.5e-3 } else { -1.5e-3 });
                if is_pmos { -a_raw } else { a_raw }
            } else {
                -1.5e-3
            }),
            k_mu: Some(if from_current { -param_num(comp, "k_mu", 1.5).abs() } else { -1.5 }),
            cj0: Some(if from_current { param_num(comp, "cj0", 1e-3) } else { 1e-3 }),
            cgso: Some(if from_current { param_num(comp, "cgso", 2e-10) } else { 2e-10 }),
            cgdo: Some(if from_current { param_num(comp, "cgdo", 2e-10) } else { 2e-10 }),
            cgbo: Some(if from_current { param_num(comp, "cgbo", 1e-10) } else { 1e-10 }),
            thermal: None,
        };
        if is_pmos { DeviceDataJson::Pmos(j) } else { DeviceDataJson::Nmos(j) }
    } else {
        let is_pnp = comp.kind == "el_pnp";
        let j = BjtJson {
            is_pnp: Some(is_pnp),
            is: Some(if from_current { param_num(comp, "is", 1e-14) } else { 1e-14 }),
            bf: Some(if from_current { param_num(comp, "bf", 200.0) } else { 200.0 }),
            br: Some(if from_current { param_num(comp, "br", 5.0) } else { 5.0 }),
            nf: Some(if from_current { param_num(comp, "nf", 1.0) } else { 1.0 }),
            nr: Some(if from_current { param_num(comp, "nr", 1.0) } else { 1.0 }),
            vaf: Some(if from_current { param_num(comp, "vaf", 100.0) } else { 100.0 }),
            var: Some(if from_current { param_num(comp, "var", 20.0) } else { 20.0 }),
            ikf: Some(if from_current { param_num(comp, "ikf", 0.2) } else { 0.2 }),
            rb: Some(if from_current { param_num(comp, "rb", 10.0) } else { 10.0 }),
            rc: Some(if from_current { param_num(comp, "rc", 1.0) } else { 1.0 }),
            re: Some(if from_current { param_num(comp, "re", 0.5) } else { 0.5 }),
            cje: Some(if from_current { param_num(comp, "cje", 20e-12) } else { 20e-12 }),
            cjc: Some(if from_current { param_num(comp, "cjc", 8e-12) } else { 8e-12 }),
            tf: Some(if from_current { param_num(comp, "tf", 0.3e-9) } else { 0.3e-9 }),
            tr: Some(if from_current { param_num(comp, "tr", 10e-9) } else { 10e-9 }),
            eg: Some(if from_current { param_num(comp, "eg", 1.11) } else { 1.11 }),
            xti: Some(if from_current { param_num(comp, "xti", 3.0) } else { 3.0 }),
            xtb: Some(if from_current { param_num(comp, "xtb", 1.5) } else { 1.5 }),
            thermal: None,
        };
        if is_pnp { DeviceDataJson::Pnp(j) } else { DeviceDataJson::Npn(j) }
    };

    let doc = DeviceJson {
        schema: "omp-device/v1".to_string(),
        name: format!("{} Custom", comp.name),
        notes: Some("Custom device parameters".to_string()),
        data,
    };
    serde_json::to_string_pretty(&doc).unwrap_or_default()
}

fn clone_preset_options(comp: &Component) -> &'static [&'static str] {
    match comp.kind.as_str() {
        "el_mosfet" => &devices::MOSFET_PRESETS[1..],
        "el_igbt" => &devices::IGBT_PRESETS[1..],
        "el_diode" => &devices::DIODE_PRESETS[1..],
        "el_nmos" => &devices::NMOS_PRESETS[1..],
        "el_pmos" => &devices::PMOS_PRESETS[1..],
        "el_npn" => &devices::NPN_PRESETS[1..],
        "el_pnp" => &devices::PNP_PRESETS[1..],
        "el_half_bridge" | "el_hbridge" | "el_inverter3" => match active_bridge_switch_kind(comp) {
            SwitchKind::Igbt => &devices::IGBT_PRESETS[1..],
            _ => &devices::MOSFET_PRESETS[1..],
        },
        _ => &[],
    }
}

fn clone_builtin_preset_to_custom(comp: &mut Component, preset_name: &str) -> Result<String, String> {
    let imported = match comp.kind.as_str() {
        "el_mosfet" | "el_igbt" | "el_half_bridge" | "el_hbridge" | "el_inverter3" => {
            let spec = devices::preset(preset_name)
                .ok_or_else(|| format!("unknown power device preset '{preset_name}'"))?;
            ImportedDevice::Switch { name: preset_name.to_string(), spec }
        }
        "el_diode" => {
            let spec = devices::diode_preset(preset_name)
                .ok_or_else(|| format!("unknown diode preset '{preset_name}'"))?;
            ImportedDevice::Switch { name: preset_name.to_string(), spec }
        }
        "el_nmos" | "el_pmos" => {
            let is_pmos = comp.kind == "el_pmos";
            let spec = devices::logic_mos_preset(preset_name, is_pmos)
                .ok_or_else(|| format!("unknown MOSFET preset '{preset_name}'"))?;
            ImportedDevice::LogicMos { name: preset_name.to_string(), spec }
        }
        "el_npn" | "el_pnp" => {
            let is_pnp = comp.kind == "el_pnp";
            let spec = devices::bjt_preset(preset_name, is_pnp)
                .ok_or_else(|| format!("unknown BJT preset '{preset_name}'"))?;
            ImportedDevice::Bjt { name: preset_name.to_string(), spec }
        }
        _ => return Err("unsupported component kind for preset cloning".to_string()),
    };
    apply_imported_device(comp, imported)
}

fn device_preview_summary(dev: &ImportedDevice) -> String {
    match dev {
        ImportedDevice::Switch { name, spec } => {
            let label = if name.trim().is_empty() { imported_kind_label(dev) } else { name.trim() };
            match spec.kind {
                SwitchKind::Mosfet => format!(
                    "Valid MOSFET '{label}': R_ds,on = {:.4} Ω, V_th = {:.2} V, E_on/E_off = {:.3}/{:.3} mJ, R_th,jc = {:.3} K/W",
                    spec.r_on, spec.v_th, spec.loss.e_on * 1e3, spec.loss.e_off * 1e3, spec.thermal.r_jc
                ),
                SwitchKind::Igbt => format!(
                    "Valid IGBT '{label}': V_ce0 = {:.2} V, r_ce = {:.4} Ω, E_on/E_off = {:.3}/{:.3} mJ, R_th,jc = {:.3} K/W",
                    spec.v_ce0, spec.r_ce, spec.loss.e_on * 1e3, spec.loss.e_off * 1e3, spec.thermal.r_jc
                ),
                SwitchKind::Diode => {
                    let (vf, rd) = spec.diode.map(|d| (d.vf, d.rd)).unwrap_or((0.7, 0.01));
                    format!(
                        "Valid Diode '{label}': V_f = {:.2} V, r_d = {:.4} Ω, E_rr = {:.3} mJ, R_th,jc = {:.3} K/W",
                        vf, rd, spec.loss.e_rr * 1e3, spec.thermal.r_jc
                    )
                }
                SwitchKind::Ideal => format!("Valid Ideal Switch '{label}': R_on = {:.4} Ω", spec.r_on),
            }
        }
        ImportedDevice::LogicMos { name, spec } => {
            let label = if name.trim().is_empty() { imported_kind_label(dev) } else { name.trim() };
            format!(
                "Valid {} '{label}': W/L = {:.2e}/{:.2e} m, |V_th0| = {:.3} V, μ_0 = {:.4} m²/(V·s)",
                if spec.is_pmos { "PMOS" } else { "NMOS" },
                spec.w,
                spec.l,
                spec.vth0,
                spec.mu0
            )
        }
        ImportedDevice::Bjt { name, spec } => {
            let label = if name.trim().is_empty() { imported_kind_label(dev) } else { name.trim() };
            format!(
                "Valid {} '{label}': β_F = {:.1}, I_S = {:.2e} A, V_AF = {:.1} V",
                if spec.is_pnp { "PNP" } else { "NPN" },
                spec.bf,
                spec.is,
                spec.vaf
            )
        }
    }
}

/// Compact custom-device bar + modal studio for discrete semiconductors and switching converter bridges.
pub(super) fn semiconductor_custom_section(ui: &mut egui::Ui, id: u32, comp: &mut Component) -> bool {
    if !is_semiconductor_kind(&comp.kind) {
        return false;
    }
    let is_bridge = is_converter_bridge_kind(&comp.kind);
    if is_bridge
        && (str_param(comp, "model") != "Switching (PWM, power devices)"
            || str_param(comp, "device") == "Ideal switch")
    {
        return false;
    }
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let msg_id = egui::Id::unique(("semi_device_import_msg", id));
    let open_id = egui::Id::unique(("semi_importer_modal_open", id));
    let buf_id = egui::Id::unique(("semi_device_json_buf", id));
    let mut modal_open = ui.ctx().data(|d| d.get_temp::<bool>(open_id)).unwrap_or(false);
    let tdb_flag = tdb_cli_kind_flag(comp);
    let tdb_cmd = format!("python3 scripts/import_tdb.py <tdb_export.json> --kind {tdb_flag} -o device_omp.json");

    ui.add_space(3.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let btn_lbl = if is_bridge { "Custom device / JSON…" } else { "Custom device / Import…" };
        if ui
            .button(btn_lbl)
            .on_hover_text(
                "Create, edit, import, or export custom semiconductor device parameters (omp-device/v1 JSON)",
            )
            .clicked()
        {
            modal_open = true;
            // refill from the component, so that an old draft cannot overwrite newer values
            ui.ctx().data_mut(|d| {
                d.insert_temp(open_id, true);
                d.insert_temp(buf_id, device_json_template(comp, true));
            });
        }
        let presets = clone_preset_options(comp);
        if !presets.is_empty() {
            ui.menu_button("Copy preset → Custom", |ui| {
                ui.label(RichText::new("Initialize Custom fields from a generic preset:").small().weak());
                ui.separator();
                for &pname in presets {
                    if ui.button(pname).clicked() {
                        match clone_builtin_preset_to_custom(comp, pname) {
                            Ok(_) => {
                                changed = true;
                                ui.ctx().data_mut(|d| {
                                    d.insert_temp(
                                        msg_id,
                                        (true, format!("Copied '{pname}' into Custom parameters.")),
                                    );
                                    d.insert_temp(buf_id, device_json_template(comp, true));
                                });
                            }
                            Err(err) => {
                                ui.ctx().data_mut(|d| d.insert_temp(msg_id, (false, err)));
                            }
                        }
                        ui.close();
                    }
                }
            })
            .response
            .on_hover_text("Switch to Custom and pre-fill datasheet parameters from a built-in generic preset");
        }
    });
    if let Some((ok, text)) = ui.ctx().data(|d| d.get_temp::<(bool, String)>(msg_id)) {
        let col = if ok { theme::success(dark) } else { theme::error(dark) };
        ui.horizontal_wrapped(|ui| {
            icons::show(ui, if ok { ic::CHECK } else { ic::ERROR }, 13.0, col);
            ui.label(RichText::new(&text).small().color(col));
        });
    }

    if modal_open {
        let mut open = true;
        let mut close_clicked = false;
        let mut json_buf: String =
            ui.ctx().data(|d| d.get_temp::<String>(buf_id)).unwrap_or_else(|| device_json_template(comp, true));
        let win_title = format!("Custom semiconductor device — {}", comp.name);
        detach::styled_window(ui.ctx(), ("semi_importer_win", id), &win_title, [560.0, 520.0], &mut open, |ui| {
            ui.label(
                "Define, edit, import, or export custom semiconductor device parameters using the open omp-device/v1 JSON schema (conduction curves, switching energies, Foster thermal network, or compact transistor parameters).",
            );
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if ui
                    .button("Browse JSON file…")
                    .on_hover_text("Load an omp-device/v1 JSON file from disk into the editor and apply it")
                    .clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .set_title("Import device JSON (omp-device/v1)")
                        .add_filter("Device JSON", &["json"])
                        .pick_file()
                {
                    let file_label = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
                    match std::fs::read_to_string(&path) {
                        Ok(raw) => {
                            json_buf = raw.clone();
                            let parsed = devices::import_device_json(&raw).map_err(|e| {
                                if looks_like_raw_tdb_json(&raw) {
                                    format!(
                                        "{e} — looks like a raw transistordatabase export; convert it first with `{tdb_cmd}`."
                                    )
                                } else {
                                    e
                                }
                            });
                            match parsed.and_then(|p| apply_imported_device(comp, p)) {
                                Ok(dev_name) => {
                                    changed = true;
                                    let summary = if dev_name.trim().is_empty() {
                                        format!("Imported device parameters from {file_label} (switched to Custom).")
                                    } else {
                                        format!("Imported '{dev_name}' from {file_label} (switched to Custom).")
                                    };
                                    ui.ctx().data_mut(|d| d.insert_temp(msg_id, (true, summary)));
                                }
                                Err(err) => {
                                    ui.ctx().data_mut(|d| d.insert_temp(msg_id, (false, err)));
                                }
                            }
                        }
                        Err(e) => {
                            ui.ctx().data_mut(|d| {
                                d.insert_temp(msg_id, (false, format!("Could not read {file_label}: {e}")));
                            });
                        }
                    }
                }
                if ui
                    .button("Load template")
                    .on_hover_text("Replace editor contents with a starter omp-device/v1 JSON template")
                    .clicked()
                {
                    json_buf = device_json_template(comp, false);
                }
                if ui
                    .button("From current params")
                    .on_hover_text("Serialize this component's current custom parameters as omp-device/v1 JSON")
                    .clicked()
                {
                    json_buf = device_json_template(comp, true);
                }
                if ui
                    .button("Save JSON…")
                    .on_hover_text("Export the JSON below to a reusable .json file")
                    .clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .set_title("Save device JSON (omp-device/v1)")
                        .set_file_name(format!("{}_device.json", comp.name.replace(' ', "_").to_lowercase()))
                        .add_filter("Device JSON", &["json"])
                        .save_file()
                {
                    match std::fs::write(&path, &json_buf) {
                        Ok(()) => {
                            ui.ctx().data_mut(|d| {
                                d.insert_temp(msg_id, (true, format!("Saved device JSON to {}.", path.display())));
                            });
                        }
                        Err(e) => {
                            ui.ctx().data_mut(|d| {
                                d.insert_temp(msg_id, (false, format!("Failed saving JSON: {e}")));
                            });
                        }
                    }
                }
            });

            ui.add_space(6.0);
            egui::ScrollArea::vertical().id_salt(("semi_json_scroll", id)).max_height(220.0).show(ui, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut json_buf)
                        .code_editor()
                        .desired_rows(12)
                        .desired_width(f32::INFINITY),
                );
            });

            // Live parse / compatibility check
            ui.add_space(4.0);
            let live_parse = devices::import_device_json(&json_buf);
            match &live_parse {
                Ok(dev) => {
                    viewkit::status_banner(ui, viewkit::Severity::Info, &device_preview_summary(dev));
                }
                Err(e) => {
                    viewkit::status_banner(ui, viewkit::Severity::Warn, e);
                }
            }

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let bg = theme::solid_accent_bg(dark);
                let ink = theme::on_solid(bg);
                if ui
                    .add_enabled(
                        live_parse.is_ok(),
                        egui::Button::new(theme::semibold("Apply to component").color(ink)).fill(bg),
                    )
                    .on_hover_text("Parse JSON and write parameters into this component's Custom fields")
                    .on_disabled_hover_text("The JSON above is not a valid device; see the message")
                    .clicked()
                {
                    match devices::import_device_json(&json_buf).and_then(|p| apply_imported_device(comp, p)) {
                        Ok(dev_name) => {
                            changed = true;
                            let summary = if dev_name.trim().is_empty() {
                                "Applied custom device JSON (switched to Custom).".to_string()
                            } else {
                                format!("Applied '{dev_name}' (switched to Custom).")
                            };
                            ui.ctx().data_mut(|d| d.insert_temp(msg_id, (true, summary)));
                            close_clicked = true;
                        }
                        Err(err) => {
                            ui.ctx().data_mut(|d| d.insert_temp(msg_id, (false, err)));
                        }
                    }
                }
                if ui.button("Copy JSON").clicked() {
                    ui.ctx().copy_text(json_buf.clone());
                    ui.ctx().data_mut(|d| d.insert_temp(msg_id, (true, "Copied device JSON to clipboard.".to_string())));
                }
                if ui.button("Cancel").clicked() {
                    close_clicked = true;
                }
            });

            if let Some((ok, text)) = ui.ctx().data(|d| d.get_temp::<(bool, String)>(msg_id)) {
                ui.add_space(6.0);
                viewkit::status_banner(
                    ui,
                    if ok { viewkit::Severity::Success } else { viewkit::Severity::Error },
                    &text,
                );
            }

            ui.add_space(6.0);
            egui::CollapsingHeader::new(RichText::new("Converting transistordatabase exports (CLI)").small().weak())
                .id_salt(("semi_tdb_help", id))
                .default_open(false)
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(
                            "Convert a locally exported transistordatabase JSON file to omp-device/v1 with the standalone Python script, then import it above:",
                        )
                        .small()
                        .weak(),
                    );
                    ui.label(RichText::new(&tdb_cmd).small().monospace().color(theme::info(dark)));
                    if ui.small_button("Copy command").clicked() {
                        ui.ctx().copy_text(tdb_cmd.clone());
                        ui.ctx().data_mut(|d| {
                            d.insert_temp(msg_id, (true, "Copied scripts/import_tdb.py command to clipboard.".to_string()));
                        });
                    }
                });
        });

        ui.ctx().data_mut(|d| d.insert_temp(buf_id, json_buf));
        if !open || close_clicked {
            ui.ctx().data_mut(|d| d.insert_temp(open_id, false));
        }
    }
    ui.add_space(2.0);
    changed
}

// ---------------------------------------------------------------------------------------------
// Electric machine preset-to-custom helper & PMSM Machine LUT file picker
// ---------------------------------------------------------------------------------------------

pub(super) fn is_machine_preset_kind(kind: &str) -> bool {
    matches!(kind, "el_pmsm" | "el_induction" | "el_dc_motor")
}

pub(super) fn machine_custom_section(ui: &mut egui::Ui, _id: u32, comp: &mut Component) -> bool {
    if !is_machine_preset_kind(&comp.kind) {
        return false;
    }
    let mut changed = false;
    let set_num = |comp: &mut Component, k: &str, v: f64| {
        comp.params.insert(k.to_string(), Value::Num(v));
    };
    let set_int = |comp: &mut Component, k: &str, v: i64| {
        comp.params.insert(k.to_string(), Value::Int(v));
    };
    ui.add_space(3.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.menu_button("Copy preset → Custom", |ui| {
            ui.label(RichText::new("Switch to Custom and pre-fill parameters from a generic preset:").small().weak());
            ui.separator();
            match comp.kind.as_str() {
                "el_pmsm" => {
                    for &(name, pp, rs, ld, lq, psif) in &[
                        ("2.2 kW / 400 V interior-magnet (generic)", 3i64, 3.6, 0.036, 0.051, 0.545),
                        ("0.75 kW / 48 V surface-magnet (generic)", 4i64, 0.08, 3e-4, 3e-4, 0.02),
                    ] {
                        if ui.button(name).clicked() {
                            comp.params.insert("preset".into(), Value::Choice("Custom".into()));
                            set_int(comp, "pp", pp);
                            set_num(comp, "rs", rs);
                            set_num(comp, "ld", ld);
                            set_num(comp, "lq", lq);
                            set_num(comp, "psif", psif);
                            changed = true;
                            ui.close();
                        }
                    }
                }
                "el_induction" => {
                    for &(name, pp, rs, rr, lsgm, lm) in &[
                        ("2.2 kW / 400 V / 50 Hz (generic)", 2i64, 3.7, 2.1, 0.021, 0.224),
                        ("0.37 kW / 230 V / 50 Hz (generic)", 2i64, 17.0, 10.0, 0.09, 0.7),
                    ] {
                        if ui.button(name).clicked() {
                            comp.params.insert("preset".into(), Value::Choice("Custom".into()));
                            set_int(comp, "pp", pp);
                            set_num(comp, "rs", rs);
                            set_num(comp, "rr", rr);
                            set_num(comp, "lsgm", lsgm);
                            set_num(comp, "lm", lm);
                            changed = true;
                            ui.close();
                        }
                    }
                }
                "el_dc_motor" => {
                    for &(name, ra, la, k) in &[
                        ("24 V / 100 W permanent magnet (generic)", 0.5, 1.5e-3, 0.06),
                        ("12 V / 20 W permanent magnet (generic)", 1.2, 1e-3, 0.03),
                    ] {
                        if ui.button(name).clicked() {
                            comp.params.insert("preset".into(), Value::Choice("Custom".into()));
                            set_num(comp, "ra", ra);
                            set_num(comp, "la", la);
                            set_num(comp, "k", k);
                            changed = true;
                            ui.close();
                        }
                    }
                }
                _ => {}
            }
        })
        .response
        .on_hover_text("Copy a generic machine preset into Custom parameters for editing");

        if comp.kind == "el_pmsm"
            && ui
                .button("Browse Machine LUT…")
                .on_hover_text("Select an FEA-exported MachineLut JSON file for nonlinear flux/torque/loss maps")
                .clicked()
            && let Some(path) = rfd::FileDialog::new()
                .set_title("Select MachineLut JSON file")
                .add_filter("Machine LUT JSON", &["json"])
                .pick_file()
        {
            comp.params.insert("lut_file".into(), Value::Text(path.display().to_string()));
            changed = true;
        }
    });
    ui.add_space(2.0);
    changed
}

// ---------------------------------------------------------------------------------------------
// Lifecycle & reliability persistent user preset library (`~/.openmultiphysics/life_presets.json`)
// ---------------------------------------------------------------------------------------------

fn cached_life_presets(force_refresh: bool) -> LifePresetLibrary {
    static CACHE: OnceLock<Mutex<Option<(Instant, LifePresetLibrary)>>> = OnceLock::new();
    let lock = CACHE.get_or_init(|| Mutex::new(None));
    let now = Instant::now();
    if let Ok(mut guard) = lock.lock() {
        if !force_refresh
            && let Some((ts, lib)) = guard.as_ref()
            && now.duration_since(*ts) < Duration::from_secs(2)
        {
            return lib.clone();
        }
        let lib = life_presets::load_user_presets();
        *guard = Some((now, lib.clone()));
        return lib;
    }
    life_presets::load_user_presets()
}

fn invalidate_life_presets_cache() {
    let _ = cached_life_presets(true);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LifePresetTab {
    Projection,
    PowerModule,
    Sn,
    Aging,
    Capacitor,
    Creep,
}

impl LifePresetTab {
    fn label(self) -> &'static str {
        match self {
            Self::Projection => "Operating duty",
            Self::PowerModule => "Power module",
            Self::Sn => "S–N fatigue",
            Self::Aging => "Thermal aging",
            Self::Capacitor => "Capacitor",
            Self::Creep => "Creep alloy",
        }
    }

    fn default_for_kind(kind: &str) -> Self {
        match kind {
            "ctl_life_power_module" => Self::PowerModule,
            "ctl_life_fatigue" => Self::Sn,
            "ctl_life_aging" => Self::Aging,
            "ctl_life_capacitor" => Self::Capacitor,
            "ctl_life_creep" => Self::Creep,
            _ => Self::Projection,
        }
    }

    fn all() -> &'static [Self] {
        &[Self::Projection, Self::PowerModule, Self::Sn, Self::Aging, Self::Capacitor, Self::Creep]
    }
}

#[derive(Clone)]
struct LifePresetDraft {
    tab: LifePresetTab,
    proj: ProjectionPreset,
    pm: PowerModulePreset,
    sn: SnCustomPreset,
    aging: AgingCustomPreset,
    cap: CapacitorCustomPreset,
    creep: CreepCustomPreset,
    raw_json_mode: bool,
    raw_json: String,
}

impl LifePresetDraft {
    fn for_kind(kind: &str) -> Self {
        let tab = LifePresetTab::default_for_kind(kind);
        let mut d = Self {
            tab,
            proj: ProjectionPreset {
                name: "Custom EV Duty".into(),
                description: "Custom operating hours and design life".into(),
                op_hours_per_year: 1200.0,
                duty_factor: 1.0,
                design_life_years: 15.0,
                weibull_beta: 0.0,
                ref_quantile: 0.10,
                window_mode: String::new(),
                cycle_period_s: 0.0,
            },
            pm: PowerModulePreset {
                name: "Custom SiC Module".into(),
                description: "Custom Bayerer / solder / DBC parameters".into(),
                k_tech: 1.5,
                ..Default::default()
            },
            sn: SnCustomPreset {
                name: "Custom Alloy S-N".into(),
                description: "Custom Basquin S-N curve".into(),
                sf: 950e6,
                b: -0.09,
                su: 600e6,
                sy: 450e6,
                se: 250e6,
                e_mod: None,
                ef: None,
                c_exp: None,
                k_prime: None,
                n_prime: None,
            },
            aging: AgingCustomPreset {
                name: "Custom Insulation".into(),
                description: "Custom Arrhenius / 10 K aging law".into(),
                l_ref_h: 20000.0,
                t_ref_c: 155.0,
                ea_ev: 1.1,
                doubling_k: 10.0,
                v_exp: 0.0,
            },
            cap: CapacitorCustomPreset {
                name: "Custom DC-Link Cap".into(),
                description: "Custom capacitor aging parameters".into(),
                use_arrhenius: false,
                l_ref_h: 5000.0,
                t_ref_c: 105.0,
                ea_ev: 0.85,
                doubling_k: 10.0,
                v_rated: 900.0,
                v_exp: 3.0,
                esr: None,
                r_th_ca: None,
                rh_exp: None,
            },
            creep: CreepCustomPreset {
                name: "Custom High-T Alloy".into(),
                description: "Custom Larson-Miller / Norton-Bailey alloy".into(),
                c_lm: 20.0,
                lmp_a0: 32700.0,
                lmp_a1: 5600.0,
                norton_a: 5.2e2,
                norton_n: 5.5,
                norton_q: 320e3,
                c_mg: 0.08,
            },
            raw_json_mode: false,
            raw_json: String::new(),
        };
        d.sync_json_from_typed();
        d
    }

    fn current_entry(&self) -> LifePresetEntry {
        match self.tab {
            LifePresetTab::Projection => LifePresetEntry::Projection(self.proj.clone()),
            LifePresetTab::PowerModule => LifePresetEntry::PowerModule(self.pm.clone()),
            LifePresetTab::Sn => LifePresetEntry::Sn(self.sn.clone()),
            LifePresetTab::Aging => LifePresetEntry::Aging(self.aging.clone()),
            LifePresetTab::Capacitor => LifePresetEntry::Capacitor(self.cap.clone()),
            LifePresetTab::Creep => LifePresetEntry::Creep(self.creep.clone()),
        }
    }

    fn current_inline_json(&self) -> String {
        match self.tab {
            LifePresetTab::Projection => serde_json::to_string_pretty(&self.proj).unwrap_or_default(),
            LifePresetTab::PowerModule => serde_json::to_string_pretty(&self.pm).unwrap_or_default(),
            LifePresetTab::Sn => serde_json::to_string_pretty(&self.sn).unwrap_or_default(),
            LifePresetTab::Aging => serde_json::to_string_pretty(&self.aging).unwrap_or_default(),
            LifePresetTab::Capacitor => serde_json::to_string_pretty(&self.cap).unwrap_or_default(),
            LifePresetTab::Creep => serde_json::to_string_pretty(&self.creep).unwrap_or_default(),
        }
    }

    fn sync_json_from_typed(&mut self) {
        self.raw_json = self.current_inline_json();
    }

    fn parse_raw_json(&self) -> Result<(LifePresetEntry, String), String> {
        let raw = self.raw_json.trim();
        if raw.is_empty() {
            return Err("JSON is empty".into());
        }
        match self.tab {
            LifePresetTab::Projection => {
                let p: ProjectionPreset = serde_json::from_str(raw).map_err(|e| format!("Invalid ProjectionPreset JSON: {e}"))?;
                let compact = serde_json::to_string(&p).map_err(|e| e.to_string())?;
                Ok((LifePresetEntry::Projection(p), compact))
            }
            LifePresetTab::PowerModule => {
                let p: PowerModulePreset = serde_json::from_str(raw).map_err(|e| format!("Invalid PowerModulePreset JSON: {e}"))?;
                let compact = serde_json::to_string(&p).map_err(|e| e.to_string())?;
                Ok((LifePresetEntry::PowerModule(p), compact))
            }
            LifePresetTab::Sn => {
                let p: SnCustomPreset = serde_json::from_str(raw).map_err(|e| format!("Invalid SnCustomPreset JSON: {e}"))?;
                let compact = serde_json::to_string(&p).map_err(|e| e.to_string())?;
                Ok((LifePresetEntry::Sn(p), compact))
            }
            LifePresetTab::Aging => {
                let p: AgingCustomPreset = serde_json::from_str(raw).map_err(|e| format!("Invalid AgingCustomPreset JSON: {e}"))?;
                let compact = serde_json::to_string(&p).map_err(|e| e.to_string())?;
                Ok((LifePresetEntry::Aging(p), compact))
            }
            LifePresetTab::Capacitor => {
                let p: CapacitorCustomPreset = serde_json::from_str(raw).map_err(|e| format!("Invalid CapacitorCustomPreset JSON: {e}"))?;
                let compact = serde_json::to_string(&p).map_err(|e| e.to_string())?;
                Ok((LifePresetEntry::Capacitor(p), compact))
            }
            LifePresetTab::Creep => {
                let p: CreepCustomPreset = serde_json::from_str(raw).map_err(|e| format!("Invalid CreepCustomPreset JSON: {e}"))?;
                let compact = serde_json::to_string(&p).map_err(|e| e.to_string())?;
                Ok((LifePresetEntry::Creep(p), compact))
            }
        }
    }
}

fn parse_life_entry_for_tab(tab: LifePresetTab, raw: &str) -> Result<(LifePresetEntry, String), String> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Err("JSON is empty".into());
    }
    match tab {
        LifePresetTab::Projection => {
            let p: ProjectionPreset = serde_json::from_str(raw).map_err(|e| format!("Invalid ProjectionPreset JSON: {e}"))?;
            let compact = serde_json::to_string(&p).map_err(|e| e.to_string())?;
            Ok((LifePresetEntry::Projection(p), compact))
        }
        LifePresetTab::PowerModule => {
            let p: PowerModulePreset = serde_json::from_str(raw).map_err(|e| format!("Invalid PowerModulePreset JSON: {e}"))?;
            let compact = serde_json::to_string(&p).map_err(|e| e.to_string())?;
            Ok((LifePresetEntry::PowerModule(p), compact))
        }
        LifePresetTab::Sn => {
            let p: SnCustomPreset = serde_json::from_str(raw).map_err(|e| format!("Invalid SnCustomPreset JSON: {e}"))?;
            let compact = serde_json::to_string(&p).map_err(|e| e.to_string())?;
            Ok((LifePresetEntry::Sn(p), compact))
        }
        LifePresetTab::Aging => {
            let p: AgingCustomPreset = serde_json::from_str(raw).map_err(|e| format!("Invalid AgingCustomPreset JSON: {e}"))?;
            let compact = serde_json::to_string(&p).map_err(|e| e.to_string())?;
            Ok((LifePresetEntry::Aging(p), compact))
        }
        LifePresetTab::Capacitor => {
            let p: CapacitorCustomPreset = serde_json::from_str(raw).map_err(|e| format!("Invalid CapacitorCustomPreset JSON: {e}"))?;
            let compact = serde_json::to_string(&p).map_err(|e| e.to_string())?;
            Ok((LifePresetEntry::Capacitor(p), compact))
        }
        LifePresetTab::Creep => {
            let p: CreepCustomPreset = serde_json::from_str(raw).map_err(|e| format!("Invalid CreepCustomPreset JSON: {e}"))?;
            let compact = serde_json::to_string(&p).map_err(|e| e.to_string())?;
            Ok((LifePresetEntry::Creep(p), compact))
        }
    }
}

fn parse_existing_life_library(raw: &str) -> Option<LifePresetLibrary> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(lib) = serde_json::from_str::<LifePresetLibrary>(trimmed)
        && (!lib.projection.is_empty()
            || !lib.power_module.is_empty()
            || !lib.sn.is_empty()
            || !lib.aging.is_empty()
            || !lib.capacitor.is_empty()
            || !lib.creep.is_empty())
    {
        return Some(lib);
    }
    let mut lib = LifePresetLibrary::default();
    if let Ok(entry) = serde_json::from_str::<LifePresetEntry>(trimmed) {
        lib.upsert(entry);
        return Some(lib);
    }
    if let Ok(p) = serde_json::from_str::<ProjectionPreset>(trimmed)
        && !p.name.trim().is_empty()
    {
        lib.upsert(LifePresetEntry::Projection(p));
        return Some(lib);
    }
    if let Ok(p) = serde_json::from_str::<PowerModulePreset>(trimmed)
        && !p.name.trim().is_empty()
    {
        lib.upsert(LifePresetEntry::PowerModule(p));
        return Some(lib);
    }
    if let Ok(p) = serde_json::from_str::<SnCustomPreset>(trimmed)
        && !p.name.trim().is_empty()
    {
        lib.upsert(LifePresetEntry::Sn(p));
        return Some(lib);
    }
    if let Ok(p) = serde_json::from_str::<AgingCustomPreset>(trimmed)
        && !p.name.trim().is_empty()
    {
        lib.upsert(LifePresetEntry::Aging(p));
        return Some(lib);
    }
    if let Ok(p) = serde_json::from_str::<CapacitorCustomPreset>(trimmed)
        && !p.name.trim().is_empty()
    {
        lib.upsert(LifePresetEntry::Capacitor(p));
        return Some(lib);
    }
    if let Ok(p) = serde_json::from_str::<CreepCustomPreset>(trimmed)
        && !p.name.trim().is_empty()
    {
        lib.upsert(LifePresetEntry::Creep(p));
        return Some(lib);
    }
    None
}

fn apply_life_preset_to_comp(comp: &mut Component, tab: LifePresetTab, name: &str, inline_json: Option<&str>) {
    if !name.trim().is_empty() {
        comp.params.insert("user_preset".into(), Value::Text(name.trim().to_string()));
    }
    if let Some(json) = inline_json {
        let existing_raw = str_param(comp, "preset_json").to_string();
        let merged = if let (Some(mut lib), Ok((entry, _))) =
            (parse_existing_life_library(&existing_raw), parse_life_entry_for_tab(tab, json))
        {
            lib.upsert(entry);
            serde_json::to_string(&lib).unwrap_or_else(|_| json.to_string())
        } else {
            json.to_string()
        };
        comp.params.insert("preset_json".into(), Value::Text(merged));
    }
    match tab {
        LifePresetTab::Projection => {
            if let Some(user_opt) = OPERATING_PRESETS.last() {
                comp.params.insert("operating_preset".into(), Value::Choice((*user_opt).to_string()));
            }
        }
        LifePresetTab::PowerModule if comp.kind == "ctl_life_power_module" => {
            if let Some(user_opt) = PM_BONDWIRE_PRESETS.last() {
                comp.params.insert("bw_preset".into(), Value::Choice((*user_opt).to_string()));
            }
        }
        _ => {}
    }
}

fn modal_num_row(ui: &mut egui::Ui, label: &str, val: &mut f64, unit: &str, help: &str) {
    let dark = ui.visuals().dark_mode;
    let lbl = if unit.is_empty() || unit == "-" { label.to_string() } else { format!("{label} [{unit}]") };
    ui.label(RichText::new(lbl).size(theme::body_size() - 0.5).color(theme::ink_secondary(dark)))
        .on_hover_text(help);
    ui.scope(|ui| {
        ui.spacing_mut().interact_size.x = ui.available_width().max(80.0);
        num_edit(ui, val);
    });
    ui.add_space(3.0);
}

fn modal_opt_num_row(ui: &mut egui::Ui, label: &str, val: &mut Option<f64>, default: f64, unit: &str, help: &str) {
    let dark = ui.visuals().dark_mode;
    let mut enabled = val.is_some();
    let lbl = if unit.is_empty() || unit == "-" { label.to_string() } else { format!("{label} [{unit}]") };
    ui.horizontal(|ui| {
        if ui
            .checkbox(&mut enabled, RichText::new(&lbl).size(theme::body_size() - 0.5).color(theme::ink_secondary(dark)))
            .on_hover_text(help)
            .changed()
        {
            *val = if enabled { Some(default) } else { None };
        }
    });
    if let Some(v) = val.as_mut() {
        ui.scope(|ui| {
            ui.spacing_mut().interact_size.x = ui.available_width().max(80.0);
            num_edit(ui, v);
        });
    }
    ui.add_space(3.0);
}

/// Custom user preset library picker & editor modal for all `ctl_life_*` components.
pub(super) fn life_custom_presets_section(ui: &mut egui::Ui, id: u32, comp: &mut Component) -> bool {
    if !omp::life::is_life(&comp.kind) {
        return false;
    }
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let open_id = egui::Id::unique(("life_presets_modal_open", id));
    let draft_id = egui::Id::unique(("life_presets_draft", id));
    let msg_id = egui::Id::unique(("life_presets_msg", id));
    let mut modal_open = ui.ctx().data(|d| d.get_temp::<bool>(open_id)).unwrap_or(false);

    let lib = cached_life_presets(false);
    let primary_tab = LifePresetTab::default_for_kind(&comp.kind);

    let domain_names: Vec<(String, String)> = match primary_tab {
        LifePresetTab::PowerModule => lib
            .power_module
            .iter()
            .map(|p| (p.name.clone(), serde_json::to_string(p).unwrap_or_default()))
            .collect(),
        LifePresetTab::Sn => {
            lib.sn.iter().map(|p| (p.name.clone(), serde_json::to_string(p).unwrap_or_default())).collect()
        }
        LifePresetTab::Aging => {
            lib.aging.iter().map(|p| (p.name.clone(), serde_json::to_string(p).unwrap_or_default())).collect()
        }
        LifePresetTab::Capacitor => {
            lib.capacitor.iter().map(|p| (p.name.clone(), serde_json::to_string(p).unwrap_or_default())).collect()
        }
        LifePresetTab::Creep => {
            lib.creep.iter().map(|p| (p.name.clone(), serde_json::to_string(p).unwrap_or_default())).collect()
        }
        LifePresetTab::Projection => Vec::new(),
    };
    let proj_names: Vec<(String, String)> = lib
        .projection
        .iter()
        .map(|p| (p.name.clone(), serde_json::to_string(p).unwrap_or_default()))
        .collect();

    ui.add_space(3.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if ui
            .button("Custom life presets…")
            .on_hover_text(
                "Add, edit, or manage reusable custom lifecycle presets (~/.openmultiphysics/life_presets.json) and portable inline JSON",
            )
            .clicked()
        {
            modal_open = true;
            ui.ctx().data_mut(|d| {
                d.insert_temp(open_id, true);
                if d.get_temp::<LifePresetDraft>(draft_id).is_none() {
                    d.insert_temp(draft_id, LifePresetDraft::for_kind(&comp.kind));
                }
            });
        }
        if !domain_names.is_empty() || !proj_names.is_empty() {
            ui.menu_button("Apply saved preset", |ui| {
                if !domain_names.is_empty() {
                    ui.label(RichText::new(primary_tab.label()).small().weak());
                    for (name, json) in &domain_names {
                        if ui.button(name).clicked() {
                            apply_life_preset_to_comp(comp, primary_tab, name, Some(json));
                            changed = true;
                            ui.ctx().data_mut(|d| {
                                d.insert_temp(msg_id, (true, format!("Applied '{}' (embedded portable JSON).", name)));
                            });
                            ui.close();
                        }
                    }
                    if !proj_names.is_empty() {
                        ui.separator();
                    }
                }
                if !proj_names.is_empty() {
                    ui.label(RichText::new("Operating duty (Projection)").small().weak());
                    for (name, json) in &proj_names {
                        if ui.button(name).clicked() {
                            apply_life_preset_to_comp(comp, LifePresetTab::Projection, name, Some(json));
                            changed = true;
                            ui.ctx().data_mut(|d| {
                                d.insert_temp(msg_id, (true, format!("Applied duty preset '{}'.", name)));
                            });
                            ui.close();
                        }
                    }
                }
            })
            .response
            .on_hover_text("Pick a saved preset from ~/.openmultiphysics/life_presets.json");
        }
    });

    if let Some((ok, text)) = ui.ctx().data(|d| d.get_temp::<(bool, String)>(msg_id)) {
        let col = if ok { theme::success(dark) } else { theme::error(dark) };
        ui.horizontal_wrapped(|ui| {
            icons::show(ui, if ok { ic::CHECK } else { ic::ERROR }, 13.0, col);
            ui.label(RichText::new(&text).small().color(col));
        });
    }

    if modal_open {
        let mut open = true;
        let mut close_clicked = false;
        let mut draft = ui
            .ctx()
            .data(|d| d.get_temp::<LifePresetDraft>(draft_id))
            .unwrap_or_else(|| LifePresetDraft::for_kind(&comp.kind));
        let win_title = format!("Custom lifecycle presets — {}", comp.name);
        detach::styled_window(ui.ctx(), ("life_presets_win", id), &win_title, [600.0, 560.0], &mut open, |ui| {
            if let Some(p) = life_presets::default_presets_path() {
                ui.label(
                    RichText::new(format!("User library: {}", p.display()))
                        .small()
                        .monospace()
                        .weak(),
                );
            }
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                for &t in LifePresetTab::all() {
                    if ui.selectable_label(draft.tab == t, t.label()).clicked() && draft.tab != t {
                        draft.tab = t;
                        draft.sync_json_from_typed();
                    }
                }
            });
            ui.separator();

            // Existing saved presets for the active category
            let tab = draft.tab;
            let cur_lib = cached_life_presets(false);
            let mut to_delete: Option<String> = None;
            egui::CollapsingHeader::new(RichText::new("Saved presets in library").small().strong())
                .id_salt(("life_saved_list", id, tab as u8))
                .default_open(true)
                .show(ui, |ui| {
                    let mut count = 0usize;
                    let mut show_row = |ui: &mut egui::Ui, name: &str, desc: &str, on_load: &mut bool, on_apply: &mut bool| {
                        count += 1;
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(name).strong());
                            if !desc.is_empty() {
                                ui.label(RichText::new(format!("· {desc}")).small().weak());
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if viewkit::confirm_action(
                                    ui,
                                    egui::Id::unique(("life_preset_delete", id, tab as u8, name)),
                                    Some(ic::TRASH),
                                    "",
                                    "Delete preset",
                                    "Delete from library",
                                ) {
                                    to_delete = Some(name.to_string());
                                }
                                if ui.small_button("Apply").clicked() {
                                    *on_apply = true;
                                }
                                if ui.small_button("Edit").clicked() {
                                    *on_load = true;
                                }
                            });
                        });
                    };
                    match draft.tab {
                        LifePresetTab::Projection => {
                            for p in &cur_lib.projection {
                                let (mut load, mut apply) = (false, false);
                                show_row(ui, &p.name, &p.description, &mut load, &mut apply);
                                if load {
                                    draft.proj = p.clone();
                                    draft.sync_json_from_typed();
                                }
                                if apply {
                                    let j = serde_json::to_string(p).unwrap_or_default();
                                    apply_life_preset_to_comp(comp, LifePresetTab::Projection, &p.name, Some(&j));
                                    changed = true;
                                    ui.ctx().data_mut(|d| d.insert_temp(msg_id, (true, format!("Applied '{}'.", p.name))));
                                }
                            }
                        }
                        LifePresetTab::PowerModule => {
                            for p in &cur_lib.power_module {
                                let (mut load, mut apply) = (false, false);
                                show_row(ui, &p.name, &p.description, &mut load, &mut apply);
                                if load {
                                    draft.pm = p.clone();
                                    draft.sync_json_from_typed();
                                }
                                if apply {
                                    let j = serde_json::to_string(p).unwrap_or_default();
                                    apply_life_preset_to_comp(comp, LifePresetTab::PowerModule, &p.name, Some(&j));
                                    changed = true;
                                    ui.ctx().data_mut(|d| d.insert_temp(msg_id, (true, format!("Applied '{}'.", p.name))));
                                }
                            }
                        }
                        LifePresetTab::Sn => {
                            for p in &cur_lib.sn {
                                let (mut load, mut apply) = (false, false);
                                show_row(ui, &p.name, &p.description, &mut load, &mut apply);
                                if load {
                                    draft.sn = p.clone();
                                    draft.sync_json_from_typed();
                                }
                                if apply {
                                    let j = serde_json::to_string(p).unwrap_or_default();
                                    apply_life_preset_to_comp(comp, LifePresetTab::Sn, &p.name, Some(&j));
                                    changed = true;
                                    ui.ctx().data_mut(|d| d.insert_temp(msg_id, (true, format!("Applied '{}'.", p.name))));
                                }
                            }
                        }
                        LifePresetTab::Aging => {
                            for p in &cur_lib.aging {
                                let (mut load, mut apply) = (false, false);
                                show_row(ui, &p.name, &p.description, &mut load, &mut apply);
                                if load {
                                    draft.aging = p.clone();
                                    draft.sync_json_from_typed();
                                }
                                if apply {
                                    let j = serde_json::to_string(p).unwrap_or_default();
                                    apply_life_preset_to_comp(comp, LifePresetTab::Aging, &p.name, Some(&j));
                                    changed = true;
                                    ui.ctx().data_mut(|d| d.insert_temp(msg_id, (true, format!("Applied '{}'.", p.name))));
                                }
                            }
                        }
                        LifePresetTab::Capacitor => {
                            for p in &cur_lib.capacitor {
                                let (mut load, mut apply) = (false, false);
                                show_row(ui, &p.name, &p.description, &mut load, &mut apply);
                                if load {
                                    draft.cap = p.clone();
                                    draft.sync_json_from_typed();
                                }
                                if apply {
                                    let j = serde_json::to_string(p).unwrap_or_default();
                                    apply_life_preset_to_comp(comp, LifePresetTab::Capacitor, &p.name, Some(&j));
                                    changed = true;
                                    ui.ctx().data_mut(|d| d.insert_temp(msg_id, (true, format!("Applied '{}'.", p.name))));
                                }
                            }
                        }
                        LifePresetTab::Creep => {
                            for p in &cur_lib.creep {
                                let (mut load, mut apply) = (false, false);
                                show_row(ui, &p.name, &p.description, &mut load, &mut apply);
                                if load {
                                    draft.creep = p.clone();
                                    draft.sync_json_from_typed();
                                }
                                if apply {
                                    let j = serde_json::to_string(p).unwrap_or_default();
                                    apply_life_preset_to_comp(comp, LifePresetTab::Creep, &p.name, Some(&j));
                                    changed = true;
                                    ui.ctx().data_mut(|d| d.insert_temp(msg_id, (true, format!("Applied '{}'.", p.name))));
                                }
                            }
                        }
                    }
                    if count == 0 {
                        ui.label(
                            RichText::new("No saved presets in this category yet. Define one below and click 'Save to library'.")
                                .small()
                                .weak(),
                        );
                    }
                });
            if let Some(del_name) = to_delete {
                match life_presets::delete_user_preset(&del_name) {
                    Ok(_) => {
                        invalidate_life_presets_cache();
                        ui.ctx().data_mut(|d| d.insert_temp(msg_id, (true, format!("Deleted '{del_name}'."))));
                    }
                    Err(e) => {
                        ui.ctx().data_mut(|d| d.insert_temp(msg_id, (false, e)));
                    }
                }
            }

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(theme::semibold("Create / edit custom preset"));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.checkbox(&mut draft.raw_json_mode, "Edit raw JSON").changed() && draft.raw_json_mode {
                        draft.sync_json_from_typed();
                    }
                });
            });

            egui::ScrollArea::vertical().id_salt(("life_preset_editor_scroll", id)).max_height(260.0).show(ui, |ui| {
                if draft.raw_json_mode {
                    ui.add(
                        egui::TextEdit::multiline(&mut draft.raw_json)
                            .code_editor()
                            .desired_rows(12)
                            .desired_width(f32::INFINITY),
                    );
                } else {
                    match draft.tab {
                        LifePresetTab::Projection => {
                            ui.label(RichText::new("Preset name").size(theme::body_size() - 0.5).color(theme::ink_secondary(dark)));
                            ui.add(egui::TextEdit::singleline(&mut draft.proj.name).desired_width(f32::INFINITY));
                            ui.add_space(3.0);
                            ui.label(RichText::new("Description").size(theme::body_size() - 0.5).color(theme::ink_secondary(dark)));
                            ui.add(egui::TextEdit::singleline(&mut draft.proj.description).desired_width(f32::INFINITY));
                            ui.add_space(3.0);
                            modal_num_row(ui, "Operating hours per year", &mut draft.proj.op_hours_per_year, "h/yr", "Annual active operating hours [h/yr].");
                            modal_num_row(ui, "Active duty factor", &mut draft.proj.duty_factor, "-", "Fraction of operating hours at active duty in (0, 1].");
                            modal_num_row(ui, "Design life target (0: off)", &mut draft.proj.design_life_years, "yr", "Target service life in years.");
                            modal_num_row(ui, "Weibull shape β (0: default)", &mut draft.proj.weibull_beta, "-", "Weibull slope β (0 uses mechanism default).");
                            modal_num_row(ui, "Reference failure quantile", &mut draft.proj.ref_quantile, "-", "Quantile q_ref in (0, 1), e.g. 0.10 for B10.");
                        }
                        LifePresetTab::PowerModule => {
                            ui.label(RichText::new("Preset name").size(theme::body_size() - 0.5).color(theme::ink_secondary(dark)));
                            ui.add(egui::TextEdit::singleline(&mut draft.pm.name).desired_width(f32::INFINITY));
                            ui.add_space(3.0);
                            ui.label(RichText::new("Description").size(theme::body_size() - 0.5).color(theme::ink_secondary(dark)));
                            ui.add(egui::TextEdit::singleline(&mut draft.pm.description).desired_width(f32::INFINITY));
                            ui.add_space(3.0);
                            modal_num_row(ui, "Technology factor K_tech", &mut draft.pm.k_tech, "-", "Multiplier on Bayerer CIPS 2008 bond-wire life.");
                            ui.checkbox(&mut draft.pm.solder_exempt, "Solder fatigue exempt (e.g. press-pack)");
                            ui.add_space(3.0);
                            modal_opt_num_row(ui, "Bayerer pre-factor K", &mut draft.pm.bayerer_k, 9.34e14, "-", "Optional override of Bayerer pre-factor K.");
                            modal_opt_num_row(ui, "Solder N_ref", &mut draft.pm.solder_n_ref, 3000.0, "cycles", "Optional die-attach solder reference life.");
                            modal_opt_num_row(ui, "Solder ΔT_ref", &mut draft.pm.solder_dt_ref, 165.0, "K", "Optional die-attach solder reference ΔT.");
                            modal_opt_num_row(ui, "DBC N_ref", &mut draft.pm.dbc_n_ref, 3000.0, "cycles", "Optional ceramic substrate reference life.");
                            modal_opt_num_row(ui, "DBC ΔT_ref", &mut draft.pm.dbc_dt_ref, 100.0, "K", "Optional ceramic substrate reference ΔT.");
                            modal_opt_num_row(ui, "DBC peel factor", &mut draft.pm.dbc_peel_factor, 0.75, "-", "Multiplier on substrate thermal swing ΔT_c.");
                        }
                        LifePresetTab::Sn => {
                            ui.label(RichText::new("Preset name").size(theme::body_size() - 0.5).color(theme::ink_secondary(dark)));
                            ui.add(egui::TextEdit::singleline(&mut draft.sn.name).desired_width(f32::INFINITY));
                            ui.add_space(3.0);
                            ui.label(RichText::new("Description").size(theme::body_size() - 0.5).color(theme::ink_secondary(dark)));
                            ui.add(egui::TextEdit::singleline(&mut draft.sn.description).desired_width(f32::INFINITY));
                            ui.add_space(3.0);
                            modal_num_row(ui, "Fatigue strength coefficient σf'", &mut draft.sn.sf, "Pa", "Basquin fatigue strength coefficient σf' [Pa].");
                            modal_num_row(ui, "Basquin exponent b", &mut draft.sn.b, "-", "Negative Basquin slope b (e.g. -0.09).");
                            modal_num_row(ui, "Ultimate tensile strength S_u", &mut draft.sn.su, "Pa", "Ultimate strength S_u [Pa] for mean-stress correction.");
                            modal_num_row(ui, "Yield strength S_y", &mut draft.sn.sy, "Pa", "Yield strength S_y [Pa].");
                            modal_num_row(ui, "Endurance limit S_e", &mut draft.sn.se, "Pa", "Endurance limit S_e [Pa] (0: no knee).");
                        }
                        LifePresetTab::Aging => {
                            ui.label(RichText::new("Preset name").size(theme::body_size() - 0.5).color(theme::ink_secondary(dark)));
                            ui.add(egui::TextEdit::singleline(&mut draft.aging.name).desired_width(f32::INFINITY));
                            ui.add_space(3.0);
                            modal_num_row(ui, "Reference life L_ref", &mut draft.aging.l_ref_h, "h", "Rated life [h] at T_ref.");
                            modal_num_row(ui, "Reference temperature T_ref", &mut draft.aging.t_ref_c, "°C", "Reference temperature [°C].");
                            modal_num_row(ui, "Activation energy E_a", &mut draft.aging.ea_ev, "eV", "Arrhenius activation energy [eV].");
                            modal_num_row(ui, "Halving interval ΔT_half", &mut draft.aging.doubling_k, "K", "Temperature rise halving life [K].");
                            modal_num_row(ui, "Voltage exponent n_v", &mut draft.aging.v_exp, "-", "Voltage derating exponent.");
                        }
                        LifePresetTab::Capacitor => {
                            ui.label(RichText::new("Preset name").size(theme::body_size() - 0.5).color(theme::ink_secondary(dark)));
                            ui.add(egui::TextEdit::singleline(&mut draft.cap.name).desired_width(f32::INFINITY));
                            ui.add_space(3.0);
                            ui.checkbox(&mut draft.cap.use_arrhenius, "Use Arrhenius (off: 10 K rule)");
                            ui.add_space(3.0);
                            modal_num_row(ui, "Rated life L_ref", &mut draft.cap.l_ref_h, "h", "Rated capacitor life [h] at T_ref.");
                            modal_num_row(ui, "Rated upper temperature T_ref", &mut draft.cap.t_ref_c, "°C", "Rated upper category temperature [°C].");
                            modal_num_row(ui, "Rated DC voltage V_rated", &mut draft.cap.v_rated, "V", "Rated DC working voltage [V].");
                            modal_num_row(ui, "Voltage exponent n_v", &mut draft.cap.v_exp, "-", "Voltage derating exponent.");
                            modal_num_row(ui, "Activation energy E_a", &mut draft.cap.ea_ev, "eV", "Arrhenius activation energy [eV].");
                            modal_num_row(ui, "Halving interval ΔT_half", &mut draft.cap.doubling_k, "K", "Temperature rise halving life [K].");
                        }
                        LifePresetTab::Creep => {
                            ui.label(RichText::new("Preset name").size(theme::body_size() - 0.5).color(theme::ink_secondary(dark)));
                            ui.add(egui::TextEdit::singleline(&mut draft.creep.name).desired_width(f32::INFINITY));
                            ui.add_space(3.0);
                            modal_num_row(ui, "Larson-Miller constant C_LM", &mut draft.creep.c_lm, "-", "Larson-Miller parameter constant C.");
                            modal_num_row(ui, "LMP intercept a_0", &mut draft.creep.lmp_a0, "K", "Linear LMP fit intercept a_0.");
                            modal_num_row(ui, "LMP slope a_1", &mut draft.creep.lmp_a1, "K", "Linear LMP fit slope a_1.");
                            modal_num_row(ui, "Norton coefficient A_c", &mut draft.creep.norton_a, "1/(h·MPa^n)", "Norton creep rate pre-factor.");
                            modal_num_row(ui, "Norton exponent n_c", &mut draft.creep.norton_n, "-", "Norton stress exponent.");
                            modal_num_row(ui, "Creep activation energy Q_c", &mut draft.creep.norton_q, "J/mol", "Creep activation energy [J/mol].");
                            modal_num_row(ui, "Monkman-Grant C_MG", &mut draft.creep.c_mg, "-", "Monkman-Grant ductility constant.");
                        }
                    }
                }
            });

            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                let bg = theme::solid_accent_bg(dark);
                let ink = theme::on_solid(bg);
                if ui
                    .add(egui::Button::new(theme::semibold("Save to library").color(ink)).fill(bg))
                    .on_hover_text("Save this custom preset to ~/.openmultiphysics/life_presets.json")
                    .clicked()
                {
                    let res = if draft.raw_json_mode {
                        draft.parse_raw_json().and_then(|(entry, _)| {
                            life_presets::save_user_preset(entry).map(|p| p.display().to_string())
                        })
                    } else {
                        let entry = draft.current_entry();
                        life_presets::save_user_preset(entry).map(|p| p.display().to_string())
                    };
                    match res {
                        Ok(path) => {
                            invalidate_life_presets_cache();
                            ui.ctx().data_mut(|d| {
                                d.insert_temp(msg_id, (true, format!("Saved custom preset to {path}.")));
                            });
                        }
                        Err(e) => {
                            ui.ctx().data_mut(|d| d.insert_temp(msg_id, (false, e)));
                        }
                    }
                }
                if ui
                    .button("Embed inline JSON on component")
                    .on_hover_text("Write portable preset JSON directly into this component's preset_json attribute")
                    .clicked()
                {
                    let res = if draft.raw_json_mode {
                        draft.parse_raw_json().map(|(entry, compact)| {
                            let name = match entry {
                                LifePresetEntry::Projection(x) => x.name,
                                LifePresetEntry::PowerModule(x) => x.name,
                                LifePresetEntry::Sn(x) => x.name,
                                LifePresetEntry::Aging(x) => x.name,
                                LifePresetEntry::Capacitor(x) => x.name,
                                LifePresetEntry::Creep(x) => x.name,
                            };
                            (name, compact)
                        })
                    } else {
                        let compact = match draft.tab {
                            LifePresetTab::Projection => serde_json::to_string(&draft.proj).map(|s| (draft.proj.name.clone(), s)),
                            LifePresetTab::PowerModule => serde_json::to_string(&draft.pm).map(|s| (draft.pm.name.clone(), s)),
                            LifePresetTab::Sn => serde_json::to_string(&draft.sn).map(|s| (draft.sn.name.clone(), s)),
                            LifePresetTab::Aging => serde_json::to_string(&draft.aging).map(|s| (draft.aging.name.clone(), s)),
                            LifePresetTab::Capacitor => serde_json::to_string(&draft.cap).map(|s| (draft.cap.name.clone(), s)),
                            LifePresetTab::Creep => serde_json::to_string(&draft.creep).map(|s| (draft.creep.name.clone(), s)),
                        }
                        .map_err(|e| e.to_string());
                        compact
                    };
                    match res {
                        Ok((name, compact)) => {
                            apply_life_preset_to_comp(comp, draft.tab, &name, Some(&compact));
                            changed = true;
                            ui.ctx().data_mut(|d| {
                                d.insert_temp(msg_id, (true, "Embedded inline preset JSON on component.".to_string()));
                            });
                        }
                        Err(e) => {
                            ui.ctx().data_mut(|d| d.insert_temp(msg_id, (false, e)));
                        }
                    }
                }
                if ui.button("Done").clicked() {
                    close_clicked = true;
                }
            });

            if let Some((ok, text)) = ui.ctx().data(|d| d.get_temp::<(bool, String)>(msg_id)) {
                ui.add_space(4.0);
                viewkit::status_banner(
                    ui,
                    if ok { viewkit::Severity::Success } else { viewkit::Severity::Error },
                    &text,
                );
            }
        });

        ui.ctx().data_mut(|d| d.insert_temp(draft_id, draft));
        if !open || close_clicked {
            ui.ctx().data_mut(|d| d.insert_temp(open_id, false));
        }
    }
    ui.add_space(2.0);
    changed
}

// ---------------------------------------------------------------------------------------------
// Structured inline JSON LUT editors (`el_solenoid` 2D LUTs & `ctl_lut3d` 3D table JSON)
// ---------------------------------------------------------------------------------------------

pub(super) fn inline_json_lut_section(ui: &mut egui::Ui, id: u32, comp: &mut Component) -> bool {
    struct JsonSlot {
        key: &'static str,
        button: &'static str,
        title: &'static str,
        template: &'static str,
        help: &'static str,
    }

    let slots: Vec<JsonSlot> = match comp.kind.as_str() {
        "el_solenoid" if str_param(comp, "mag_mode") == "2D LUT" => vec![
            JsonSlot {
                key: "psi_lut",
                button: "Edit ψ(i, x) LUT JSON…",
                title: "2D Flux LUT ψ(i, x) JSON",
                template: "{\n  \"i_grid\": [0.0, 2.0, 5.0, 10.0],\n  \"x_grid\": [0.0, 0.002, 0.005],\n  \"vals\": [\n    0.0, 0.0, 0.0,\n    0.04, 0.025, 0.015,\n    0.09, 0.06, 0.036,\n    0.14, 0.10, 0.065\n  ]\n}",
                help: "2D bicubic Hermite lookup table for flux linkage ψ(i, x) [Wb] with row-major vals[i_idx * x_grid.len() + x_idx].",
            },
            JsonSlot {
                key: "force_lut",
                button: "Edit F(i, x) LUT JSON…",
                title: "2D Force LUT F(i, x) JSON (optional)",
                template: "{\n  \"i_grid\": [0.0, 2.0, 5.0, 10.0],\n  \"x_grid\": [0.0, 0.002, 0.005],\n  \"vals\": [\n    0.0, 0.0, 0.0,\n    -12.0, -5.0, -2.0,\n    -45.0, -20.0, -8.0,\n    -110.0, -55.0, -22.0\n  ]\n}",
                help: "Optional 2D force lookup table F(i, x) [N]; leave empty to derive force from co-energy of ψ(i, x).",
            },
        ],
        "ctl_lut3d" => vec![JsonSlot {
            key: "inline_json",
            button: "Edit 3D Table JSON…",
            title: "Inline 3D Lookup Table JSON",
            template: "{\n  \"name\": \"lut3d\",\n  \"axes\": [\n    [0.0, 1.0],\n    [0.0, 1.0],\n    [0.0, 1.0]\n  ],\n  \"values\": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]\n}",
            help: "3D trilinear table JSON {\"name\": \"...\", \"axes\": [[x...], [y...], [z...]], \"values\": [...]} with strictly increasing axes and nx·ny·nz values in row-major order.",
        }],
        _ => return false,
    };

    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    ui.add_space(3.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for slot in &slots {
            let open_id = egui::Id::unique(("inline_json_lut_open", id, slot.key));
            let buf_id = egui::Id::unique(("inline_json_lut_buf", id, slot.key));
            let cur = str_param(comp, slot.key);
            let has_data = !cur.trim().is_empty();
            let lbl = if has_data { format!("{} (set)", slot.button) } else { slot.button.to_string() };
            if ui.button(lbl).on_hover_text(slot.help).clicked() {
                let start = if cur.trim().is_empty() { slot.template.to_string() } else { cur.clone() };
                ui.ctx().data_mut(|d| {
                    d.insert_temp(open_id, true);
                    d.insert_temp(buf_id.with("start"), start.clone());
                    d.insert_temp(buf_id, start);
                    d.remove_temp::<bool>(buf_id.with("ask"));
                    d.remove_temp::<String>(buf_id.with("error"));
                });
            }
        }
    });

    for slot in &slots {
        let open_id = egui::Id::unique(("inline_json_lut_open", id, slot.key));
        let buf_id = egui::Id::unique(("inline_json_lut_buf", id, slot.key));
        let modal_open = ui.ctx().data(|d| d.get_temp::<bool>(open_id)).unwrap_or(false);
        if !modal_open {
            continue;
        }
        let mut open = true;
        let mut close_clicked = false;
        let mut applied = false;
        let mut buf: String =
            ui.ctx().data(|d| d.get_temp::<String>(buf_id)).unwrap_or_else(|| slot.template.to_string());
        let win_title = format!("{} — {}", slot.title, comp.name);
        let start: String = ui.ctx().data(|d| d.get_temp(buf_id.with("start"))).unwrap_or_default();
        let mut asking = ui.ctx().data(|d| d.get_temp::<bool>(buf_id.with("ask"))).unwrap_or(false);
        // drawn before the window, so that Escape answers the question first
        if asking {
            let ask = detach::Confirm {
                title: "Discard changes?",
                primary: "Discard",
                primary_destructive: true,
                secondary: None,
                secondary_destructive: false,
                enter_primary: false,
            };
            match detach::confirm(ui.ctx(), ("inline_json_lut_discard", id, slot.key), &ask, |ui| {
                ui.label("The edited JSON has not been applied to the component.");
            }) {
                Some(detach::ConfirmChoice::Primary) => {
                    ui.ctx().data_mut(|d| d.insert_temp(open_id, false));
                    continue;
                }
                Some(_) => asking = false,
                None => {}
            }
        }
        let mut load_error: Option<String> = ui.ctx().data(|d| d.get_temp(buf_id.with("error")));
        detach::styled_window(ui.ctx(), ("inline_json_lut_win", id, slot.key), &win_title, [520.0, 420.0], &mut open, |ui| {
            ui.label(RichText::new(slot.help).small().weak());
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                if ui.button("Load template").clicked() {
                    buf = slot.template.to_string();
                    load_error = None;
                }
                if ui.button("Load JSON file…").clicked()
                    && let Some(path) = rfd::FileDialog::new().add_filter("JSON", &["json"]).pick_file()
                {
                    match std::fs::read_to_string(&path) {
                        Ok(raw) => {
                            buf = raw;
                            load_error = None;
                        }
                        Err(e) => load_error = Some(format!("Could not read {}: {e}", path.display())),
                    }
                }
                if ui.button("Clear").clicked() {
                    buf.clear();
                }
            });
            ui.add_space(4.0);
            egui::ScrollArea::vertical().id_salt(("inline_json_lut_scroll", id, slot.key)).max_height(220.0).show(ui, |ui| {
                ui.add(egui::TextEdit::multiline(&mut buf).code_editor().desired_rows(11).desired_width(f32::INFINITY));
            });
            ui.add_space(4.0);
            if let Some(e) = &load_error {
                viewkit::status_banner(ui, viewkit::Severity::Error, e);
            }
            let parse_finite_vec = |v: &serde_json::Value, name: &str| -> Result<Vec<f64>, String> {
                let arr = v.as_array().ok_or_else(|| format!("'{name}' must be a JSON array of numbers."))?;
                let mut out = Vec::with_capacity(arr.len());
                for (idx, item) in arr.iter().enumerate() {
                    let x = item
                        .as_f64()
                        .filter(|x| x.is_finite())
                        .ok_or_else(|| format!("'{name}[{idx}]' must be a finite number."))?;
                    out.push(x);
                }
                Ok(out)
            };
            let check_strict_inc = |grid: &[f64], name: &str| -> Result<(), String> {
                if grid.len() < 2 {
                    return Err(format!("'{name}' must have at least 2 points (got {}).", grid.len()));
                }
                for w in grid.windows(2) {
                    if !(w[1] > w[0]) {
                        return Err(format!(
                            "'{name}' must be strictly increasing (found {} followed by {}).",
                            w[0], w[1]
                        ));
                    }
                }
                Ok(())
            };
            let validation: Result<(), String> = if buf.trim().is_empty() {
                Ok(())
            } else {
                match serde_json::from_str::<serde_json::Value>(&buf) {
                    Err(e) => Err(format!("JSON syntax error: {e}")),
                    Ok(v) => match slot.key {
                        "psi_lut" | "force_lut" => (|| {
                            let obj = v.as_object().ok_or_else(|| "2D LUT must be a JSON object.".to_string())?;
                            let ig = parse_finite_vec(
                                obj.get("i_grid").ok_or_else(|| "Missing 'i_grid' array.".to_string())?,
                                "i_grid",
                            )?;
                            let xg = parse_finite_vec(
                                obj.get("x_grid").ok_or_else(|| "Missing 'x_grid' array.".to_string())?,
                                "x_grid",
                            )?;
                            let vals = parse_finite_vec(
                                obj.get("vals").ok_or_else(|| "Missing 'vals' array.".to_string())?,
                                "vals",
                            )?;
                            check_strict_inc(&ig, "i_grid")?;
                            check_strict_inc(&xg, "x_grid")?;
                            let expected = ig.len() * xg.len();
                            if vals.len() != expected {
                                return Err(format!(
                                    "'vals' length ({}) must equal i_grid.len() * x_grid.len() ({} * {} = {expected}).",
                                    vals.len(),
                                    ig.len(),
                                    xg.len()
                                ));
                            }
                            Ok(())
                        })(),
                        "inline_json" => (|| {
                            let obj = v.as_object().ok_or_else(|| "3D LUT must be a JSON object.".to_string())?;
                            let axes = obj
                                .get("axes")
                                .and_then(|a| a.as_array())
                                .ok_or_else(|| "Missing 'axes' array of 3 axis arrays.".to_string())?;
                            if axes.len() != 3 {
                                return Err(format!("'axes' must contain exactly 3 arrays (got {}).", axes.len()));
                            }
                            let mut expected = 1usize;
                            for (ai, ax_v) in axes.iter().enumerate() {
                                let name = format!("axes[{ai}]");
                                let ax = parse_finite_vec(ax_v, &name)?;
                                check_strict_inc(&ax, &name)?;
                                expected = expected
                                    .checked_mul(ax.len())
                                    .ok_or_else(|| "3D LUT grid size overflows.".to_string())?;
                            }
                            let vals = parse_finite_vec(
                                obj.get("values").ok_or_else(|| "Missing 'values' array.".to_string())?,
                                "values",
                            )?;
                            if vals.len() != expected {
                                return Err(format!(
                                    "'values' length ({}) must equal product of axis lengths ({expected}).",
                                    vals.len()
                                ));
                            }
                            Ok(())
                        })(),
                        _ => Ok(()),
                    },
                }
            };
            let valid = validation.is_ok();
            if let Err(msg) = &validation {
                viewkit::status_banner(ui, viewkit::Severity::Error, msg);
            } else if !buf.trim().is_empty() {
                viewkit::status_banner(ui, viewkit::Severity::Success, "Valid LUT JSON payload.");
            }
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let bg = theme::solid_accent_bg(dark);
                let ink = theme::on_solid(bg);
                if ui
                    .add_enabled(valid, egui::Button::new(theme::semibold("Apply").color(ink)).fill(bg))
                    .on_disabled_hover_text("Fix the JSON syntax or LUT shape error first")
                    .clicked()
                {
                    let compact = if buf.trim().is_empty() {
                        String::new()
                    } else {
                        serde_json::from_str::<serde_json::Value>(&buf)
                            .and_then(|v| serde_json::to_string(&v))
                            .unwrap_or_else(|_| buf.clone())
                    };
                    comp.params.insert(slot.key.to_string(), Value::Text(compact));
                    changed = true;
                    applied = true;
                }
                if ui.button("Cancel").clicked() {
                    close_clicked = true;
                }
            });
        });
        // closing with edits that were not applied asks first
        if !applied && (!open || close_clicked) && buf != start {
            asking = true;
            open = true;
            close_clicked = false;
        }
        ui.ctx().data_mut(|d| {
            d.insert_temp(buf_id, buf);
            d.insert_temp(buf_id.with("ask"), asking);
            match load_error {
                Some(e) => {
                    d.insert_temp(buf_id.with("error"), e);
                }
                None => {
                    d.remove_temp::<String>(buf_id.with("error"));
                }
            }
        });
        if applied || !open || close_clicked {
            ui.ctx().data_mut(|d| d.insert_temp(open_id, false));
        }
    }
    ui.add_space(2.0);
    changed
}
