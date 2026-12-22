//! End-to-end desktop document workflow test across all seven major physics domains
//! (mechanics, circuit, thermal, hydraulics, gas, FEA, magnetics).
//!
//! Exercises the exact [`omp::mcp::tools::Access`] / [`omp::mcp::tools::Ctx`] editing contract
//! used by the desktop application (`load_example`, `set_param`, `validate_model`, `run_study`,
//! `save_model`, `open_model`) together with an undo/redo snapshot history mirroring `Doc::undo` /
//! `Doc::redo` (`Ctx::touched` / `Ctx::replaced` push snapshots; `Ctx::saved_now` clears dirty):
//!
//! For one representative model per domain:
//! 1. **Open / load** the model via `load_example`, check `Ctx::replaced`, validate zero errors,
//!    and run the baseline study.
//! 2. **Edit** a physically meaningful parameter via `set_param`, check `Ctx::touched`, confirm
//!    the edited simulation output changes in the expected physical direction.
//! 3. **Undo** back to the baseline snapshot, verify bit-exact `Project` restoration, and re-run
//!    to confirm the baseline observable is reproduced identically.
//! 4. **Redo** back to the edited snapshot, verify bit-exact `Project` restoration, and re-run
//!    to confirm the edited observable is reproduced identically.
//! 5. **Save & reload round-trip** in BOTH plain JSON (`.omp.json`, via `save_model` / `open_model`)
//!    and compressed archive with results (`.ompr`, via `save_model(with_results=true)` /
//!    `omp::run::load_file`), confirming `Project` equality, stored `CaseResult` channel fidelity,
//!    and re-run invariance after reload.

use crate::common::*;
use omp::mcp::tools::{Access, Ctx, EditFn, call_tool};
use serde_json::{Value as Json, json};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

struct SessionState {
    project: Project,
    path: Option<PathBuf>,
    results: Vec<CaseResult>,
    results_name: String,
    opt_result: Option<omp::opt::OptimizationResult>,
    mc_result: Option<omp::opt::MonteCarloResult>,
    surrogates: BTreeMap<String, omp::opt::surrogate::SurrogateModel>,
    design_log: Vec<omp::opt::DesignLogEntry>,
    undo_stack: Vec<Project>,
    redo_stack: Vec<Project>,
    dirty: bool,
    last_touched: bool,
    last_replaced: bool,
    last_saved: bool,
}

/// Headless desktop-style document session implementing [`Access`] with snapshot undo/redo
/// driven by `Ctx::touched` / `Ctx::replaced` / `Ctx::saved_now`.
struct DesktopSession(Mutex<SessionState>);

impl DesktopSession {
    fn new() -> Self {
        Self(Mutex::new(SessionState {
            project: Project::default(),
            path: None,
            results: Vec::new(),
            results_name: String::new(),
            opt_result: None,
            mc_result: None,
            surrogates: BTreeMap::new(),
            design_log: Vec::new(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            dirty: false,
            last_touched: false,
            last_replaced: false,
            last_saved: false,
        }))
    }

    fn snapshot(&self) -> Project {
        self.0.lock().unwrap().project.clone()
    }

    fn results_clone(&self) -> Vec<CaseResult> {
        self.0.lock().unwrap().results.clone()
    }

    fn flags(&self) -> (bool, bool, bool, bool) {
        let g = self.0.lock().unwrap();
        (g.last_touched, g.last_replaced, g.last_saved, g.dirty)
    }

    fn undo(&self) -> bool {
        let mut g = self.0.lock().unwrap();
        let Some(prev) = g.undo_stack.pop() else {
            return false;
        };
        let cur = std::mem::replace(&mut g.project, prev);
        g.redo_stack.push(cur);
        g.results.clear();
        g.dirty = true;
        true
    }

    fn redo(&self) -> bool {
        let mut g = self.0.lock().unwrap();
        let Some(next) = g.redo_stack.pop() else {
            return false;
        };
        let cur = std::mem::replace(&mut g.project, next);
        g.undo_stack.push(cur);
        g.results.clear();
        g.dirty = true;
        true
    }
}

impl Access for DesktopSession {
    fn edit(&self, _label: &str, f: EditFn) -> Result<Json, String> {
        let mut g = self.0.lock().unwrap();
        let before = g.project.clone();
        let st = &mut *g;
        let mut c = Ctx::new(
            &mut st.project,
            &mut st.path,
            &mut st.results,
            &mut st.results_name,
            &mut st.opt_result,
            &mut st.mc_result,
            &mut st.surrogates,
            &mut st.design_log,
        );
        let out = f(&mut c);
        let touched = c.touched;
        let replaced = c.replaced;
        let saved_now = c.saved_now;
        drop(c);

        g.last_touched = touched;
        g.last_replaced = replaced;
        g.last_saved = saved_now;

        if out.is_ok() {
            if (touched || replaced) && !saved_now && g.project != before {
                g.undo_stack.push(before);
                g.redo_stack.clear();
                g.dirty = true;
            }
            if saved_now {
                g.dirty = false;
            }
        }
        out
    }
}

enum MetricPick {
    /// Last sample of `(comp, channel)`.
    Last,
    /// Sample at fractional index `num / den` of `(comp, channel)`.
    AtFrac(usize, usize),
    /// Maximum value over the channel.
    Max,
    /// Mean over the second half of the channel.
    SecondHalfMean,
}

struct DomainWorkflowCase {
    domain: &'static str,
    demo_id: &'static str,
    edit_comp: &'static str,
    edit_key: &'static str,
    edit_value: Json,
    obs_comp: &'static str,
    obs_chan: &'static str,
    pick: MetricPick,
    /// Expected sign of `(edited_observable - baseline_observable)`: `+1` increases, `-1` decreases.
    expected_sign: i8,
    /// Closed-form ratio `edited / baseline` of the observable and its relative tolerance, where one exists.
    expected_ratio: Option<(f64, f64)>,
}

/// Steady heat-sink temperature [K] of `th_resistor_heatsink` for the convection coefficient `h` [W/m^2/K]: bisection
/// on the energy balance of the self-heating resistor (4.8 Ohm, +0.004 /K from 293.15 K, 24 V, 0.1 K/W to the sink)
/// against convection and radiation (0.12 m^2, emissivity 0.85) to 293.15 K surroundings.
fn heatsink_steady_k(h: f64) -> f64 {
    let (t_a, sigma) = (293.15_f64, 5.670_374_419e-8_f64);
    let (mut lo, mut hi) = (t_a, 600.0_f64);
    for _ in 0..200 {
        let t = 0.5 * (lo + hi);
        let mut p = 100.0_f64;
        for _ in 0..100 {
            p = 24.0_f64.powi(2) / (4.8 * (1.0 + 0.004 * (t + 0.1 * p - t_a)));
        }
        let loss = h * 0.12 * (t - t_a) + 0.85 * sigma * 0.12 * (t.powi(4) - t_a.powi(4));
        if loss < p {
            lo = t;
        } else {
            hi = t;
        }
    }
    0.5 * (lo + hi)
}

/// Tank pressure [Pa] of `gas_blowdown` after `t` seconds for an orifice of diameter `d` [m] (isentropic choked
/// discharge of air from 10 L at 10 bar and 300 K, C_d = 0.8).
fn blowdown_pressure(d: f64, t: f64) -> f64 {
    let (gamma, r, t0, p0, vol, cd) = (1.4_f64, 287.05_f64, 300.0_f64, 1.0e6_f64, 0.01_f64, 0.8_f64);
    let a_eff = cd * std::f64::consts::PI * d * d / 4.0;
    let a0 = (gamma * r * t0).sqrt();
    let tau = vol / (a_eff * a0) * ((gamma + 1.0) / 2.0).powf((gamma + 1.0) / (2.0 * (gamma - 1.0)));
    p0 * (1.0 + 0.5 * (gamma - 1.0) * t / tau).powf(-2.0 * gamma / (gamma - 1.0))
}

fn extract_observable(res: &CaseResult, comp: &str, chan: &str, pick: &MetricPick) -> f64 {
    let v = channel(res, comp, chan);
    assert!(!v.is_empty(), "empty channel {comp}:{chan}");
    match *pick {
        MetricPick::Last => *v.last().unwrap(),
        MetricPick::AtFrac(num, den) => v[(v.len() - 1) * num / den],
        MetricPick::Max => v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        MetricPick::SecondHalfMean => {
            let start = v.len() / 2;
            v[start..].iter().sum::<f64>() / (v.len() - start) as f64
        }
    }
}

#[test]
fn desktop_workflow_open_edit_undo_redo_run_save_across_all_domains() {
    omp::init_runtime();
    let cancel = Arc::new(AtomicBool::new(false));

    let cases = [
        // 1. Mechanics: doubling spring stiffness k (50 -> 100 N/m) halves the static stretch m g / k of the 1 kg mass
        //    hanging on a spring of rest length 1 m, z_eq = -(1 + m g / k): -1.1962 -> -1.0981 m, ratio
        //    1.0981 / 1.1962 = 0.9180, so mean z rises (expected_sign = +1). The observable is the mean over the second
        //    half of the run, 2.5 .. 5 s, of the damped oscillation (c = 0.5 N s/m decays the amplitude by exp(-0.25 t)):
        //    the unfinished decay leaves +0.27 % (observed), so 0.5 % is the bound.
        DomainWorkflowCase {
            domain: "mechanics",
            demo_id: "spring",
            edit_comp: "LinearSpring",
            edit_key: "k",
            edit_value: json!(100.0),
            obs_comp: "LinearMass",
            obs_chan: "position z",
            pick: MetricPick::SecondHalfMean,
            expected_sign: 1,
            expected_ratio: Some(((1.0 + 9.81 / 100.0) / (1.0 + 9.81 / 50.0), 5e-3)),
        },
        // 2. Circuit: tripling R1 (1 kOhm -> 3 kOhm) triples tau = RC (1 ms -> 3 ms), lowering
        //    capacitor voltage at t = 1 ms (index 1/5 of 5 ms) from ~3.16 V to ~1.42 V (-1). Closed form:
        //    v_C = 5 V (1 - exp(-t/RC)), so the ratio is (1 - e^(-1/3)) / (1 - e^(-1)) = 0.4485; 0.5 % allows the
        //    time-step error of the 50 us output interval.
        DomainWorkflowCase {
            domain: "circuit",
            demo_id: "el_rc_step",
            edit_comp: "R1",
            edit_key: "r",
            edit_value: json!(3000.0),
            obs_comp: "C1",
            obs_chan: "voltage",
            pick: MetricPick::AtFrac(1, 5),
            expected_sign: -1,
            expected_ratio: Some(((1.0 - (-1.0_f64 / 3.0).exp()) / (1.0 - (-1.0_f64).exp()), 5e-3)),
        },
        // 3. Thermal: doubling air convection h (25 -> 50 W/m^2K) lowers steady heat-sink temperature (-1). The steady
        //    state solves the energy balance (24 V)^2 / (4.8 Ohm (1 + 0.004 (T_r - 293.15 K))) = h A (T - T_a) +
        //    eps sigma A (T^4 - T_a^4) with T_r = T + 0.1 K/W P (resistor behind the pad); the ratio of the two
        //    solutions is 0.9627 (`heatsink_steady_k`). The reference temperature of the resistance coefficient is
        //    assumed to be 293.15 K; observed -4.5e-4 relative, so 1e-3 is the bound.
        DomainWorkflowCase {
            domain: "thermal",
            demo_id: "th_resistor_heatsink",
            edit_comp: "AirCooling",
            edit_key: "h",
            edit_value: json!(50.0),
            obs_comp: "HeatSink",
            obs_chan: "temperature",
            pick: MetricPick::Last,
            expected_sign: -1,
            expected_ratio: Some((heatsink_steady_k(50.0) / heatsink_steady_k(25.0), 1e-3)),
        },
        // 4. Hydraulics: halving valve Kvs (100 -> 50) lowers initial pipe velocity and Joukowsky
        //    water-hammer peak pressure (-1).
        DomainWorkflowCase {
            domain: "hydraulics",
            demo_id: "hyd_water_hammer",
            edit_comp: "Valve",
            edit_key: "kvs",
            edit_value: json!(50.0),
            obs_comp: "Pipe",
            obs_chan: "maximum pressure",
            pick: MetricPick::Max,
            expected_sign: -1,
            expected_ratio: None,
        },
        // 5. Gas: enlarging blowdown orifice diameter (5 mm -> 8 mm) empties the tank faster,
        //    lowering mid-run tank pressure at t ~ 1 s (-1). Isentropic choked discharge of a 10 L tank at 10 bar,
        //    300 K, C_d = 0.8: p / p0 = (1 + (gamma - 1) / 2 t / tau)^(-2 gamma / (gamma - 1)) with
        //    tau = V / (C_d A a0) ((gamma + 1) / 2)^((gamma + 1) / (2 (gamma - 1))) (`blowdown_pressure`): the
        //    pressures are 6.515 bar (5 mm) and 3.504 bar (8 mm), ratio 0.5379. Observed 0.5366 (-0.23 %: the
        //    first-order time stepping of the 5 ms step and the real-gas heat capacity), so the bound is 0.5 %.
        DomainWorkflowCase {
            domain: "gas",
            demo_id: "gas_blowdown",
            edit_comp: "Orifice",
            edit_key: "d",
            edit_value: json!(0.008),
            obs_comp: "Tank",
            obs_chan: "pressure",
            pick: MetricPick::AtFrac(1, 10),
            expected_sign: -1,
            expected_ratio: Some((blowdown_pressure(0.008, 1.0) / blowdown_pressure(0.005, 1.0), 5e-3)),
        },
        // 6. FEA: doubling beam Young's modulus E (210 -> 420 GPa) halves downward tip deflection
        //    (from ~-3.05 mm to ~-1.53 mm), so signed z displacement increases (+1). Static deflection is
        //    proportional to 1/E, so the ratio is 0.5 (the linear solve is exact to round-off, 1e-6).
        DomainWorkflowCase {
            domain: "fea",
            demo_id: "beams_static",
            edit_comp: "Cantilever",
            edit_key: "E",
            edit_value: json!(4.2e11),
            obs_comp: "Cantilever",
            obs_chan: "end B displacement z",
            pick: MetricPick::Last,
            expected_sign: 1,
            expected_ratio: Some((0.5, 1e-6)),
        },
        // 7. Magnetics: doubling winding resistance r (2 -> 4 Ohm) halves steady current and lowers
        //    C-core air-gap flux (-1).
        DomainWorkflowCase {
            domain: "magnetics",
            demo_id: "mag_c_core_reluctance",
            edit_comp: "Winding",
            edit_key: "r",
            edit_value: json!(4.0),
            obs_comp: "FluxProbe",
            obs_chan: "flux",
            pick: MetricPick::Last,
            expected_sign: -1,
            expected_ratio: None,
        },
    ];

    let tmp_root = std::env::temp_dir().join(format!("omp_desktop_workflow_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_root).expect("create temp dir");

    for tc in &cases {
        let sess = DesktopSession::new();

        // 1. Open / load representative example via tool layer.
        call_tool(&sess, "load_example", &json!({ "name": tc.demo_id }), &cancel)
            .unwrap_or_else(|e| panic!("[{}] load_example '{}' failed: {e}", tc.domain, tc.demo_id));
        let (_, replaced, _, _) = sess.flags();
        assert!(replaced, "[{}] load_example must set Ctx::replaced", tc.domain);
        let baseline_proj = sess.snapshot();

        let val_out = call_tool(&sess, "validate_model", &json!({}), &cancel)
            .unwrap_or_else(|e| panic!("[{}] validate_model failed: {e}", tc.domain));
        assert!(
            !val_out.contains("ERROR"),
            "[{}] baseline example '{}' had validation errors: {val_out}",
            tc.domain,
            tc.demo_id
        );

        call_tool(&sess, "run_study", &json!({ "cases": [0] }), &cancel)
            .unwrap_or_else(|e| panic!("[{}] baseline run_study failed: {e}", tc.domain));
        let res_base = sess.results_clone();
        assert_eq!(res_base.len(), 1, "[{}] expected 1 baseline CaseResult", tc.domain);
        assert!(res_base[0].error.is_none(), "[{}] baseline run error: {:?}", tc.domain, res_base[0].error);
        let y_base = extract_observable(&res_base[0], tc.obs_comp, tc.obs_chan, &tc.pick);

        // 2. Edit parameter via `set_param`.
        call_tool(
            &sess,
            "set_param",
            &json!({ "component": tc.edit_comp, "key": tc.edit_key, "value": tc.edit_value }),
            &cancel,
        )
        .unwrap_or_else(|e| panic!("[{}] set_param failed: {e}", tc.domain));
        let (touched, _, _, dirty) = sess.flags();
        assert!(touched && dirty, "[{}] set_param must set touched & dirty", tc.domain);
        let edited_proj = sess.snapshot();
        assert_ne!(edited_proj, baseline_proj, "[{}] edit did not modify Project", tc.domain);

        call_tool(&sess, "run_study", &json!({ "cases": [0] }), &cancel)
            .unwrap_or_else(|e| panic!("[{}] edited run_study failed: {e}", tc.domain));
        let res_edit = sess.results_clone();
        assert!(res_edit[0].error.is_none(), "[{}] edited run error: {:?}", tc.domain, res_edit[0].error);
        let y_edit = extract_observable(&res_edit[0], tc.obs_comp, tc.obs_chan, &tc.pick);

        let delta = y_edit - y_base;
        let rel_change = delta.abs() / y_base.abs().max(1e-12);
        assert!(
            rel_change > 0.02,
            "[{}] edit had negligible effect on {}:{} ({y_base:.6e} -> {y_edit:.6e})",
            tc.domain,
            tc.obs_comp,
            tc.obs_chan
        );
        crate::common::measure(&format!("wf_{}_base", tc.domain), y_base, f64::NAN);
        crate::common::measure(
            &format!("wf_{}_ratio", tc.domain),
            y_edit / y_base,
            tc.expected_ratio.map_or(f64::NAN, |r| r.0),
        );
        if let Some((ratio, tol)) = tc.expected_ratio {
            assert!(
                ((y_edit / y_base) - ratio).abs() <= tol * ratio,
                "[{}] edited / baseline = {:.6e}, closed form {ratio:.6e}",
                tc.domain,
                y_edit / y_base
            );
        }
        if tc.expected_sign > 0 {
            assert!(
                delta > 0.0,
                "[{}] expected {}:{} to increase after edit ({y_base:.6e} -> {y_edit:.6e})",
                tc.domain,
                tc.obs_comp,
                tc.obs_chan
            );
        } else {
            assert!(
                delta < 0.0,
                "[{}] expected {}:{} to decrease after edit ({y_base:.6e} -> {y_edit:.6e})",
                tc.domain,
                tc.obs_comp,
                tc.obs_chan
            );
        }

        // 3. Undo -> exact Project restoration & baseline result parity.
        assert!(sess.undo(), "[{}] undo should succeed", tc.domain);
        assert_eq!(sess.snapshot(), baseline_proj, "[{}] undo did not restore baseline Project", tc.domain);
        call_tool(&sess, "run_study", &json!({ "cases": [0] }), &cancel)
            .unwrap_or_else(|e| panic!("[{}] post-undo run_study failed: {e}", tc.domain));
        let y_undo = extract_observable(&sess.results_clone()[0], tc.obs_comp, tc.obs_chan, &tc.pick);
        assert!(
            (y_undo - y_base).abs() <= 1e-12 * y_base.abs().max(1.0),
            "[{}] post-undo observable {y_undo:.12e} != baseline {y_base:.12e}",
            tc.domain
        );

        // 4. Redo -> exact edited Project restoration & edited result parity.
        assert!(sess.redo(), "[{}] redo should succeed", tc.domain);
        assert_eq!(sess.snapshot(), edited_proj, "[{}] redo did not restore edited Project", tc.domain);
        call_tool(&sess, "run_study", &json!({ "cases": [0] }), &cancel)
            .unwrap_or_else(|e| panic!("[{}] post-redo run_study failed: {e}", tc.domain));
        let y_redo = extract_observable(&sess.results_clone()[0], tc.obs_comp, tc.obs_chan, &tc.pick);
        assert!(
            (y_redo - y_edit).abs() <= 1e-12 * y_edit.abs().max(1.0),
            "[{}] post-redo observable {y_redo:.12e} != edited {y_edit:.12e}",
            tc.domain
        );

        // 5a. Save plain JSON via `save_model` and reload into a fresh session via `open_model`.
        let json_path = tmp_root.join(format!("{}.omp.json", tc.domain));
        call_tool(
            &sess,
            "save_model",
            &json!({ "path": json_path.to_string_lossy(), "with_results": false }),
            &cancel,
        )
        .unwrap_or_else(|e| panic!("[{}] save_model (.json) failed: {e}", tc.domain));
        let (_, _, saved_now, dirty_after_save) = sess.flags();
        assert!(saved_now && !dirty_after_save, "[{}] save_model must mark saved_now and clear dirty", tc.domain);

        let reloaded_sess = DesktopSession::new();
        call_tool(
            &reloaded_sess,
            "open_model",
            &json!({ "path": json_path.to_string_lossy() }),
            &cancel,
        )
        .unwrap_or_else(|e| panic!("[{}] open_model (.json) failed: {e}", tc.domain));
        assert_eq!(
            reloaded_sess.snapshot(),
            edited_proj,
            "[{}] reloaded JSON Project differs from saved edited Project",
            tc.domain
        );
        call_tool(&reloaded_sess, "run_study", &json!({ "cases": [0] }), &cancel)
            .unwrap_or_else(|e| panic!("[{}] reloaded run_study failed: {e}", tc.domain));
        let y_reload = extract_observable(&reloaded_sess.results_clone()[0], tc.obs_comp, tc.obs_chan, &tc.pick);
        assert!(
            (y_reload - y_edit).abs() <= 1e-12 * y_edit.abs().max(1.0),
            "[{}] reloaded run observable {y_reload:.12e} != edited {y_edit:.12e}",
            tc.domain
        );

        // 5b. Save archive with results (`.ompr`) via `save_model(with_results=true)` and verify
        //     loaded project + archived results match identically.
        let ompr_path = tmp_root.join(format!("{}.ompr", tc.domain));
        call_tool(
            &sess,
            "save_model",
            &json!({ "path": ompr_path.to_string_lossy(), "with_results": true }),
            &cancel,
        )
        .unwrap_or_else(|e| panic!("[{}] save_model (.ompr) failed: {e}", tc.domain));
        let (ompr_proj, ompr_res) = omp::run::load_file(&ompr_path)
            .unwrap_or_else(|e| panic!("[{}] load_file (.ompr) failed: {e}", tc.domain));
        assert_eq!(ompr_proj, edited_proj, "[{}] .ompr Project round-trip mismatch", tc.domain);
        assert_eq!(ompr_res.len(), 1, "[{}] .ompr expected 1 archived CaseResult", tc.domain);
        let y_arch = extract_observable(&ompr_res[0], tc.obs_comp, tc.obs_chan, &tc.pick);
        assert!(
            (y_arch - y_edit).abs() <= 1e-12 * y_edit.abs().max(1.0),
            "[{}] .ompr archived observable {y_arch:.12e} != edited {y_edit:.12e}",
            tc.domain
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_root);
}
