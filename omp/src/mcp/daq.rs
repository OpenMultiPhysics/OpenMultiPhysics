//! Measurement import, calibration bench, efficiency maps, drive cycles and report templates.
//!
//! `import_daq`, `efficiency_map`, `drive_cycle` and `render_report` run inside `edit_tool`; `calibrate_model` follows the
//! `run_optimization` pattern of `opt.rs` (snapshot inside a brief `acc.edit`, run the model outside it, write back).

use super::tools::{Access, Ctx, Effect, ToolDef, arg, b_arg, bo, f_arg, int, nu, obj, s_arg, st, u_arg};
use crate::model::Project;
use crate::opt::calibrate::{CalChannel, CalMethod, CalParam, CalSetup, MEASURED_TABLE_PREFIX, calibrate_project, daq_from_tables, export_luts, guide_setup, install_tables};
use crate::report::{ReportContext, render_report_opts};
use crate::studies::drive_cycle::{DriveCycle, DriveCycleResult, VehicleSpec, simulate_drive_cycle};
use crate::studies::effmap::{EffMap, EffMapSettings, MotorDrive, compute_map, drive_from_project};
use serde_json::{Value as Json, json};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

const HARD_CAP_CAL_EVALS: usize = 2000;

/// Tool definitions appended to [`super::tools::tool_defs`].
pub(super) fn defs() -> Vec<ToolDef> {
    use Effect::*;
    let t = |name, effect, description, schema| ToolDef { name, effect, description, schema };
    vec![
        t(
            "import_daq",
            Files,
            "Read a measurement file (NI .tdms, ASAM .mf4, HDF5 .h5, oscilloscope / generic .csv; the format is detected from the content) and list its groups and channels with unit, sample count, time span, minimum, maximum and mean. Use it before calibrate_model to see the channel names.",
            obj(json!({"path": st("path of the measurement file")}), &["path"]),
        ),
        t(
            "calibrate_model",
            Runs,
            "Guided calibration: fit case parameters of the open model to measured channels. Without 'params' / 'channels' the bench maps every measured channel to the result channel of the same name and fits every positive case parameter within a factor 'span' of its current value (log scale); give 'params' / 'channels' (or a full 'setup' object) to choose. The objective is the weighted mean of the squared normalized RMS errors; optimizers: auto (Nelder-Mead then L-BFGS-B), lbfgsb, neldermead, bo, adjoint (exact gradients when the model qualifies), lm. Returns the fitted values with 95 % confidence intervals (Jacobian), the correlation and the fit quality per channel. The model is run once per evaluation, so keep max_evals small for slow models.",
            obj(
                json!({
                    "data": st("measurement file path (tdms, mf4, h5, csv) or 'project' for 1-D project tables named meas_<channel> (axis time [s]); default 'project'"),
                    "params": json!({"type": "array", "description": "parameters to fit: [{name, lo, hi, initial?, log_scale?, unit?}] (name = case parameter)", "items": {"type": "object"}}),
                    "channels": json!({"type": "array", "description": "channel map: [{measured, model: 'Component.channel', weight?, scale?, gain?, offset?}]", "items": {"type": "object"}}),
                    "setup": json!({"type": "object", "description": "complete calibration setup (same fields as the CalSetup JSON); overrides the guided setup"}),
                    "method": st("auto | lbfgsb | neldermead | bo | adjoint | lm (default auto)"),
                    "max_evals": int("model evaluation budget (default 400, at most 2000)"),
                    "span": nu("guided setup: fit each case parameter within [v / span, v * span] (default 10)"),
                    "max_time_shift": nu("fit a time offset of the record within +- this value [s] (time-aligned objective)"),
                    "apply": bo("write the fitted values into the case parameters of the model (default false)")
                }),
                &[],
            ),
        ),
        t(
            "efficiency_map",
            ReadOnly,
            "Torque-speed-efficiency map of the first el_pmsm of the model (MTPA below base speed, field weakening above it, MTPV where the voltage ellipse allows it; limits from the inverter dc link and the FOC current limit i_max / k_u; a MachineLut of the machine is used when present). Returns base speed, peak torque, peak power, peak efficiency and an efficiency table. With 'install_prefix' the map is stored as lookup tables <prefix>_eta, _loss_w, _id, _iq, _v_amp, _t_max, _t_min in the model.",
            obj(
                json!({
                    "speed_max_rpm": nu("map range [rpm] (default 12000)"),
                    "n_speed": int("speed grid points (default 49)"),
                    "n_torque": int("torque grid points over -T_peak..T_peak (default 41)"),
                    "install_prefix": st("store the map as project tables with this name prefix")
                }),
                &[],
            ),
        ),
        t(
            "drive_cycle",
            ReadOnly,
            "Energy consumption of a vehicle on a speed trace (WLTP class 3, FTP-75, US06, NEDC) with a road-load model and the efficiency map of the first el_pmsm of the model: battery energy, Wh/km, regenerated and friction-braked energy, machine losses, time at the torque limit. The 'vehicle' object overrides mass_kg, cd_a_m2, c_rr, rho_air, wheel_radius_m, gear_ratio, gear_eff, rotating_mass_kg, motor_inertia, n_motors, aux_power_w, battery_eff_discharge, battery_eff_charge, regen_share.",
            obj(
                json!({
                    "cycle": st("wltp | ftp75 | us06 | nedc (default wltp)"),
                    "vehicle": json!({"type": "object", "description": "vehicle data overrides (defaults: 1650 kg, C_d*A 0.62 m2, c_rr 0.009, 0.32 m wheels, gear 9)"}),
                    "speed_max_rpm": nu("efficiency map range [rpm] (default 12000)"),
                    "n_speed": int("map speed grid points (default 33)"),
                    "n_torque": int("map torque grid points (default 31)")
                }),
                &[],
            ),
        ),
        t(
            "render_report",
            Files,
            "Render a report template into Markdown, HTML and plot images. The template is Markdown with pointers {{kpi: max(\"Comp.channel\") | fmt=.2f unit=K}}, {{channel: Comp.channel | stat=final}}, {{metric: Comp.name}}, {{param: name}}, {{value: scalar}}, {{info: name}}, {{check: expr < limit | label=\"...\"}}, {{plot: A.x; B.y | title=...}}, {{table: A.x | times=0,1,2}}, {{channels}}, {{metrics}} and {{# comment}} that are filled from the stored results of the open model (run_study first) or, with 'cycle', from a drive-cycle simulation of the model's machine. Re-render after every run to refresh the report. Every report ends with the statement that it is a verification & validation benchmark report, not a regulatory certification.",
            obj(
                json!({
                    "template": st("template text"),
                    "template_file": st("path of a template file (used when 'template' is not given)"),
                    "case": int("result index (default 0)"),
                    "cycle": st("render from a drive-cycle simulation (wltp | ftp75 | us06 | nedc) instead of a stored result; its scalars are available as {{value: ...}}"),
                    "out_dir": st("write <name>.md, <name>.html and the plot files into this folder"),
                    "name": st("base name of the written files (default 'report')"),
                    "strict": bo("an unresolved pointer is an error (default false)")
                }),
                &[],
            ),
        ),
    ]
}

/// Dispatch of the tools that run inside `edit_tool`. Returns `None` if `name` is not one of them.
pub(super) fn call(c: &mut Ctx, name: &str, a: &Json) -> Option<Result<String, String>> {
    Some(match name {
        "import_daq" => import_daq(a),
        "efficiency_map" => efficiency_map(c, a),
        "drive_cycle" => drive_cycle(c, a),
        "render_report" => render_report(c, a),
        _ => return None,
    })
}

fn stats(v: &[f64]) -> (f64, f64, f64) {
    let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if f.is_empty() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let (mn, mx) = f.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, &x| (a.0.min(x), a.1.max(x)));
    (mn, mx, f.iter().sum::<f64>() / f.len() as f64)
}

fn import_daq(a: &Json) -> Result<String, String> {
    let path = s_arg(a, "path").ok_or("'path' is required")?;
    let d = crate::daq::read_daq_file(Path::new(path))?;
    let mut s = d.summary();
    s.push_str("channel statistics (min / max / mean):\n");
    for (g, c) in d.channels() {
        let (mn, mx, me) = stats(&c.values);
        s.push_str(&format!("  {}/{} [{}]: {:.6e} / {:.6e} / {:.6e}\n", g.name, c.name, c.unit, mn, mx, me));
    }
    Ok(s)
}

fn map_settings(a: &Json, n_speed: usize, n_torque: usize) -> Result<EffMapSettings, String> {
    let mut s = EffMapSettings { speed_max_rpm: 12000.0, n_speed, n_torque };
    if let Some(v) = f_arg(a, "speed_max_rpm")? {
        if !(v > 0.0) {
            return Err("'speed_max_rpm' must be positive".into());
        }
        s.speed_max_rpm = v;
    }
    if let Some(n) = u_arg(a, "n_speed")? {
        s.n_speed = n.clamp(3, 400);
    }
    if let Some(n) = u_arg(a, "n_torque")? {
        s.n_torque = n.clamp(3, 400);
    }
    Ok(s)
}

fn machine_map(project: &Project, a: &Json, n_speed: usize, n_torque: usize) -> Result<(String, EffMap), String> {
    let root = crate::subassembly::rooted(project);
    let (name, spec, lim) = drive_from_project(&root)?;
    let map = compute_map(&MotorDrive::new(spec, lim), &map_settings(a, n_speed, n_torque)?)?;
    Ok((name, map))
}

fn efficiency_map(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let (name, map) = machine_map(c.project, a, 49, 41)?;
    let mut s = format!("{name}: {}\n", map.summary());
    // efficiency [%] on a coarse grid of speeds (rows) and shaft torques (columns)
    let (ns, nt) = (map.speeds_rad.len(), map.torques.len());
    let rows: Vec<usize> = (0..ns).step_by((ns / 8).max(1)).collect();
    let cols: Vec<usize> = (0..nt).step_by((nt / 8).max(1)).collect();
    s.push_str("efficiency [%] (rows: speed [rpm], columns: shaft torque [N.m], - outside the envelope)\n");
    s.push_str(&format!("{:>9}", ""));
    for &j in &cols {
        s.push_str(&format!("{:>8.0}", map.torques[j]));
    }
    s.push('\n');
    for &i in &rows {
        s.push_str(&format!("{:>9.0}", map.speeds_rad[i] * 60.0 / std::f64::consts::TAU));
        for &j in &cols {
            let e = map.eta[i * nt + j];
            if e.is_finite() { s.push_str(&format!("{:>8.1}", 100.0 * e)) } else { s.push_str(&format!("{:>8}", "-")) }
        }
        s.push('\n');
    }
    if let Some(prefix) = s_arg(a, "install_prefix") {
        let tables = map.to_tables(prefix)?;
        let names: Vec<String> = tables.iter().map(|t| t.name.clone()).collect();
        install_tables(c.project, tables);
        c.touched = true;
        s.push_str(&format!("stored lookup tables: {}\n", names.join(", ")));
    }
    Ok(s)
}

fn vehicle_from(a: &Json) -> Result<VehicleSpec, String> {
    let mut v = VehicleSpec::default();
    if let Some(o) = arg(a, "vehicle") {
        let m = o.as_object().ok_or("'vehicle' must be an object")?;
        for (k, x) in m {
            let val = super::params::num_of(x).ok_or_else(|| format!("vehicle.{k} must be a number"))?;
            v.set(k, val)?;
        }
    }
    Ok(v)
}

fn simulate(project: &Project, a: &Json) -> Result<DriveCycleResult, String> {
    let name = s_arg(a, "cycle").unwrap_or("wltp");
    let cycle = DriveCycle::by_name(name).ok_or_else(|| format!("unknown cycle '{name}' (wltp, ftp75, us06, nedc)"))?;
    let (_, map) = machine_map(project, a, 33, 31)?;
    simulate_drive_cycle(&cycle, &vehicle_from(a)?, &map)
}

fn drive_cycle(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let r = simulate(c.project, a)?;
    let mut s = r.summary();
    s.push('\n');
    s.push_str(&format!(
        "peak battery power {:.1} kW, peak regeneration {:.1} kW, friction brakes {:.0} Wh, auxiliaries {:.0} Wh, time at the torque limit {:.0} s (unmet wheel energy {:.1} Wh)\n",
        r.peak_battery_kw, r.peak_regen_kw, r.friction_brake_wh, r.auxiliary_wh, r.limited_s, r.unmet_wheel_wh
    ));
    Ok(s)
}

fn render_report(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let template = match (s_arg(a, "template"), s_arg(a, "template_file")) {
        (Some(t), _) => t.to_string(),
        (None, Some(p)) => std::fs::read_to_string(p).map_err(|e| format!("cannot read '{p}': {e}"))?,
        (None, None) => return Err("give 'template' or 'template_file'".into()),
    };
    let root = crate::subassembly::rooted(c.project).into_owned();
    let (result, scalars) = if s_arg(a, "cycle").is_some() {
        let r = simulate(&root, a)?;
        (r.to_case_result(), r.scalars())
    } else {
        let k = u_arg(a, "case")?.unwrap_or(0);
        let r = c.results.get(k).cloned().ok_or_else(|| format!("no stored result {k}: run the study first (run_study)"))?;
        (r, Default::default())
    };
    let ctx = ReportContext { project: Some(&root), result: Some(&result), named: Vec::new(), scalars };
    let rep = render_report_opts(&template, &ctx, b_arg(a, "strict")?.unwrap_or(false))?;
    let mut out = rep.markdown.clone();
    if let Some(dir) = s_arg(a, "out_dir") {
        let files = rep.write_to_dir(Path::new(dir), s_arg(a, "name").unwrap_or("report"))?;
        out.push_str(&format!("\n\nwritten: {}\n", files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")));
    }
    for w in &rep.warnings {
        out.push_str(&format!("\nwarning: {w}"));
    }
    if !rep.checks.is_empty() {
        out.push_str(&format!("\nchecks: {}", if rep.all_checks_passed() { "all passed" } else { "FAILED" }));
    }
    Ok(out)
}

/// `calibrate_model` (long running): snapshot, fit outside `acc.edit`, optionally write the fit back.
pub(super) fn calibrate_model(acc: &dyn Access, a: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let snap = acc.edit(
        "calibrate_model",
        Box::new(|c| {
            let root = crate::subassembly::rooted(c.project).into_owned();
            serde_json::to_value(&root).map_err(|e| e.to_string())
        }),
    )?;
    let project: Project = serde_json::from_value(snap).map_err(|e| e.to_string())?;
    let data = match s_arg(a, "data").unwrap_or("project") {
        "project" => daq_from_tables(&project, MEASURED_TABLE_PREFIX)?,
        path => crate::daq::read_daq_file(Path::new(path))?,
    };
    let mut log: Vec<String> = Vec::new();
    let mut setup: CalSetup = if let Some(s) = arg(a, "setup") {
        serde_json::from_value(s.clone()).map_err(|e| format!("'setup': {e}"))?
    } else {
        let first = crate::run::run_case(&project, 0, cancel, &mut |_| {});
        if let Some(e) = &first.error {
            return Err(format!("the model does not run: {e}"));
        }
        let span = f_arg(a, "span")?.unwrap_or(10.0);
        let (s, l) = guide_setup(&project, &data, &first, span)?;
        log = l;
        s
    };
    if let Some(p) = arg(a, "params") {
        setup.params = serde_json::from_value::<Vec<CalParam>>(p.clone()).map_err(|e| format!("'params': {e}"))?;
    }
    if let Some(ch) = arg(a, "channels") {
        setup.channels = serde_json::from_value::<Vec<CalChannel>>(ch.clone()).map_err(|e| format!("'channels': {e}"))?;
    }
    if let Some(m) = s_arg(a, "method") {
        setup.method = CalMethod::parse(m).ok_or_else(|| format!("unknown method '{m}' (auto, lbfgsb, neldermead, bo, adjoint, lm)"))?;
    }
    if let Some(n) = u_arg(a, "max_evals")? {
        if n == 0 || n > HARD_CAP_CAL_EVALS {
            return Err(format!("'max_evals' must be within 1 and {HARD_CAP_CAL_EVALS}"));
        }
        setup.max_evals = n;
    }
    setup.max_evals = setup.max_evals.min(HARD_CAP_CAL_EVALS);
    if let Some(v) = f_arg(a, "max_time_shift")? {
        setup.max_time_shift = Some(v);
    }
    let res = calibrate_project(&project, &data, &setup, cancel)?;
    let mut out = String::new();
    for l in &log {
        out.push_str(&format!("{l}\n"));
    }
    out.push_str(&res.summary());
    let luts = if setup.luts.is_empty() { None } else { Some(export_luts(&setup, &res)?) };
    let apply = b_arg(a, "apply")?.unwrap_or(false);
    if apply || luts.is_some() {
        let res2 = res.clone();
        let n_tables = luts.as_ref().map(|l| l.len()).unwrap_or(0);
        acc.edit(
            "calibrate_model apply",
            Box::new(move |c| {
                if apply {
                    res2.apply_to_project(c.project);
                }
                if let Some(t) = luts {
                    install_tables(c.project, t);
                }
                c.touched = true;
                Ok(Json::Null)
            }),
        )?;
        if apply {
            out.push_str("fitted values written to the case parameters\n");
        }
        if n_tables > 0 {
            out.push_str(&format!("{n_tables} calibrated lookup table(s) stored in the model\n"));
        }
    }
    Ok(out)
}
