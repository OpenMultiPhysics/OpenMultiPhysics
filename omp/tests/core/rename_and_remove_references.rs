//! Renaming or removing a component must not leave a silent dangling reference.
//!
//! Several stores of a model hold a component name as text: the `meas` / `target` attributes of a
//! `ctl_pid`, the measurement expressions of optimization objectives and constraints, the output
//! expressions and tracked channels of a Monte Carlo setup, and a design variable that names a case
//! parameter used by a component attribute. A rename or a remove changes the component list only.
//! The criterion, for each store, is that after the edit one of these holds:
//!
//!   1. the stored text follows the rename (it names the new component and no longer the old one) or,
//!      after a remove, the entry is gone;
//!   2. the model check reports the entry and names the missing component.
//!
//! A store that does neither would turn into a failure at run time ("channel not found"), or a
//! control loop that measures nothing, with a model check that says "no issues". That is the defect
//! this test looks for. The stores are exercised one at a time, so a report about one store cannot
//! hide another. Reference: the criterion itself (no numerical tolerance); the thermal plant is the
//! shared PID fan model, whose measured channel is `Mass | temperature`.
//!
//! The final assertion lists every store that neither follows nor is reported, so one failure shows
//! all of them. The MCP route (`rename_component`, `remove_component`) is checked against the same
//! criterion for the controller.

use crate::common::*;
use omp::mcp::tools::{Local, call_tool};
use omp::model::CaseParam;
use omp::opt::schema::{
    CmpOp, Constraint, DesignVar, Distribution, McOutputSpec, McSettings, McSetup, Objective, OptGoal, OptSetup,
    UncertainVar, VarKind,
};
use serde_json::{Value as Json, json};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Store {
    PidMeasured,
    PidTarget,
    OptObjective,
    OptConstraint,
    McOutput,
    McTrackedChannel,
    DesignVarParam,
}

const ALL: [Store; 7] = [
    Store::PidMeasured,
    Store::PidTarget,
    Store::OptObjective,
    Store::OptConstraint,
    Store::McOutput,
    Store::McTrackedChannel,
    Store::DesignVarParam,
];

impl Store {
    /// Component the store refers to.
    fn subject(self) -> &'static str {
        match self {
            Store::PidTarget | Store::DesignVarParam => "Fan",
            _ => "Mass",
        }
    }
}

/// Binds the convection coefficient of the fan to the case parameter `h_fan`.
fn bind_h_fan(p: &mut Project) -> DesignVar {
    p.cases.params.push(CaseParam {
        name: "h_fan".into(),
        unit: "W/m^2/K".into(),
        description: String::new(),
        values: vec![10.0; p.cases.cases.len().max(1)],
    });
    let id = p.components.iter().find(|c| c.name == "Fan").unwrap().id;
    p.comp_mut(id).unwrap().params.insert("h".into(), Value::Param("h_fan".into()));
    DesignVar {
        param: "h_fan".into(),
        kind: VarKind::Continuous { lo: 5.0, hi: 50.0, log_scale: false },
        unit: "W/m^2/K".into(),
        initial: Some(10.0),
    }
}

fn objective() -> Objective {
    Objective {
        name: "Tfinal".into(),
        expr: "final(\"Mass.temperature\")".into(),
        goal: OptGoal::Minimize,
        weight: 1.0,
        unit: "K".into(),
    }
}

/// The PID fan plant with only the store under test installed.
fn model(store: Store) -> Project {
    let mut p = pid_fan_plant(40.0, 100.0);
    if !matches!(store, Store::PidMeasured | Store::PidTarget) {
        let id = p.components.iter().find(|c| c.name == "FanPID").expect("controller").id;
        p.remove(id);
    }
    p.study.t_end = 20.0;
    p.study.out_dt = 5.0;
    match store {
        Store::OptObjective | Store::DesignVarParam => {
            let v = bind_h_fan(&mut p);
            p.opt = Some(OptSetup {
                vars: vec![v],
                objectives: vec![objective()],
                constraints: vec![],
                settings: Default::default(),
            });
        }
        Store::OptConstraint => {
            let v = bind_h_fan(&mut p);
            // the required objective also names Mass; a report counts for the constraint only if it names "Tmax"
            let o = objective();
            let c = Constraint {
                name: "Tmax".into(),
                expr: "max(\"Mass.temperature\")".into(),
                op: CmpOp::Le,
                limit: 400.0,
                tol: 0.0,
            };
            p.opt = Some(OptSetup {
                vars: vec![v],
                objectives: vec![o],
                constraints: vec![c],
                settings: Default::default(),
            });
        }
        Store::McOutput | Store::McTrackedChannel => {
            p.cases.params.push(CaseParam {
                name: "c_mass".into(),
                unit: "J/K".into(),
                description: String::new(),
                values: vec![500.0; p.cases.cases.len().max(1)],
            });
            let id = p.components.iter().find(|c| c.name == "Mass").unwrap().id;
            p.comp_mut(id).unwrap().params.insert("c".into(), Value::Param("c_mass".into()));
            let out = McOutputSpec {
                name: "Tfinal".into(),
                expr: "final(\"Mass.temperature\")".into(),
                unit: "K".into(),
                lsl: None,
                usl: None,
            };
            let tracked = if store == Store::McTrackedChannel { vec!["Mass.temperature".to_string()] } else { vec![] };
            p.mc = Some(McSetup {
                vars: vec![UncertainVar {
                    param: "c_mass".into(),
                    unit: "J/K".into(),
                    dist: Distribution::Uniform { lo: 450.0, hi: 550.0 },
                }],
                outputs: vec![out],
                settings: McSettings { tracked_channels: tracked, ..Default::default() },
                ..Default::default()
            });
        }
        Store::PidMeasured | Store::PidTarget => {}
    }
    p
}

/// Stored text of the store, None when the entry does not exist (any more).
fn stored_text(p: &Project, store: Store) -> Option<String> {
    let attr = |name: &str, key: &str| {
        p.components.iter().find(|c| c.name == name).and_then(|c| c.params.get(key)).map(|v| v.display())
    };
    match store {
        Store::PidMeasured => {
            p.components.iter().find(|c| c.kind == "ctl_pid").and_then(|c| c.params.get("meas")).map(|v| v.display())
        }
        Store::PidTarget => {
            p.components.iter().find(|c| c.kind == "ctl_pid").and_then(|c| c.params.get("target")).map(|v| v.display())
        }
        Store::OptObjective => p.opt.as_ref().and_then(|o| o.objectives.first()).map(|o| o.expr.clone()),
        Store::OptConstraint => p.opt.as_ref().and_then(|o| o.constraints.first()).map(|o| o.expr.clone()),
        Store::McOutput => p.mc.as_ref().and_then(|m| m.outputs.first()).map(|o| o.expr.clone()),
        Store::McTrackedChannel => p.mc.as_ref().and_then(|m| m.settings.tracked_channels.first()).cloned(),
        // the variable keeps naming the case parameter; what it needs is a component attribute that uses it
        Store::DesignVarParam => attr("Fan", "h").or_else(|| {
            p.opt.as_ref().and_then(|o| o.vars.first()).map(|v| format!("{} (no component uses it)", v.param))
        }),
    }
}

#[derive(Debug, PartialEq)]
enum Outcome {
    Followed,
    Reported(String),
    Dangling(String),
}

impl Store {
    /// A report counts for the store only if it names this entry (empty: any report about the component).
    fn entry(self) -> &'static str {
        match self {
            Store::PidMeasured | Store::PidTarget => "FanPID",
            Store::OptObjective | Store::McOutput => "Tfinal",
            Store::OptConstraint => "Tmax",
            Store::McTrackedChannel => "track",
            Store::DesignVarParam => "",
        }
    }
}

fn classify(p: &Project, store: Store, old: &str, new: Option<&str>) -> Outcome {
    let text = stored_text(p, store);
    let named = |t: &str, n: &str| t.contains(n);
    match (&text, new) {
        (None, None) => return Outcome::Followed,
        (Some(t), Some(n)) if store != Store::DesignVarParam && named(t, n) && !named(t, old) => {
            return Outcome::Followed;
        }
        // a rename leaves the case parameter binding of an attribute untouched: nothing to follow
        (Some(_), Some(_)) if store == Store::DesignVarParam => return Outcome::Followed,
        _ => {}
    }
    let msgs = validation_texts(p);
    let hit: Vec<&String> = msgs
        .iter()
        .filter(|m| {
            (m.contains(old) && m.contains(store.entry()))
                || (store == Store::DesignVarParam && m.contains("not referenced"))
        })
        .collect();
    if let Some(m) = hit.first() {
        return Outcome::Reported((*m).clone());
    }
    Outcome::Dangling(format!("stored text {:?}; model check says: {:?}", text.unwrap_or_default(), msgs))
}

fn dangling_report(rows: &[(Store, Outcome)], what: &str) -> String {
    let mut s = String::new();
    for (st, o) in rows {
        match o {
            Outcome::Dangling(d) => s += &format!("  {st:?} (refers to {}): {d}\n", st.subject()),
            Outcome::Reported(m) => s += &format!("  {st:?}: reported ({m})\n"),
            Outcome::Followed => s += &format!("  {st:?}: followed\n"),
        }
    }
    format!("after {what}:\n{s}")
}

#[test]
fn renaming_a_component_updates_or_reports_every_reference() {
    let mut rows = Vec::new();
    for store in ALL {
        let mut p = model(store);
        assert!(stored_text(&p, store).is_some(), "{store:?}: store not installed");
        let before = validation_texts(&p);
        assert!(
            !before.iter().any(|m| m.starts_with("ERROR")),
            "{store:?}: the model is not clean before the edit: {before:?}"
        );
        let id = p.components.iter().find(|c| c.name == store.subject()).unwrap().id;
        // the new name must not contain the old one ("Fan" is part of "FanPID")
        let new = if store.subject() == "Mass" { "Block" } else { "Blower" }.to_string();
        p.rename(id, &new);
        rows.push((store, classify(&p, store, store.subject(), Some(&new))));
    }
    let dangling: Vec<_> = rows.iter().filter(|(_, o)| matches!(o, Outcome::Dangling(_))).map(|(s, _)| *s).collect();
    assert!(
        dangling.is_empty(),
        "stores that neither follow the rename nor are reported: {dangling:?}\n{}",
        dangling_report(&rows, "renaming")
    );
}

#[test]
fn removing_a_component_drops_or_reports_every_reference() {
    let mut rows = Vec::new();
    for store in ALL {
        let mut p = model(store);
        let id = p.components.iter().find(|c| c.name == store.subject()).unwrap().id;
        p.remove(id);
        rows.push((store, classify(&p, store, store.subject(), None)));
    }
    let dangling: Vec<_> = rows.iter().filter(|(_, o)| matches!(o, Outcome::Dangling(_))).map(|(s, _)| *s).collect();
    assert!(
        dangling.is_empty(),
        "stores that keep a removed component silently: {dangling:?}\n{}",
        dangling_report(&rows, "removing")
    );
}

/// A dangling reference must also be visible to a run: the controller that lost its measurement
/// is an error of the model check, so the run is refused instead of controlling nothing.
#[test]
fn controller_with_removed_measurement_blocks_the_run() {
    let mut p = pid_fan_plant(40.0, 100.0);
    p.study.t_end = 10.0;
    let id = p.components.iter().find(|c| c.name == "Mass").unwrap().id;
    p.remove(id);
    let errs = validation_errors(&p);
    assert!(errs.iter().any(|e| e.contains("Mass")), "no error names the removed measured component 'Mass': {errs:?}");
}

// ---- the assistant route ----

fn call(l: &Local, tool: &str, args: Json) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn ok(l: &Local, tool: &str, args: Json) -> String {
    call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
}

#[test]
fn mcp_rename_and_remove_keep_the_controller_consistent() {
    let dir = std::env::temp_dir().join(format!("omp_rename_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("plant.json");
    let out = dir.join("renamed.json");
    let mut p = pid_fan_plant(40.0, 100.0);
    p.study.t_end = 10.0;
    omp::run::save_file(&src, &p, None).unwrap();

    let l = Local::new();
    ok(&l, "open_model", json!({"path": src.display().to_string()}));
    ok(&l, "rename_component", json!({"component": "Mass", "name": "Block"}));
    let check = ok(&l, "validate_model", json!({}));
    ok(&l, "save_model", json!({"path": out.display().to_string()}));
    let (q, _) = omp::run::load_file(&out).unwrap();
    let meas = q
        .components
        .iter()
        .find(|c| c.kind == "ctl_pid")
        .and_then(|c| c.params.get("meas"))
        .map(|v| v.display())
        .unwrap_or_default();
    // clean up before asserting
    let _ = std::fs::remove_dir_all(&dir);
    let follows = meas.contains("Block") && !meas.contains("Mass");
    let reported = check.contains("Mass") || check.contains("measured");
    assert!(
        follows || reported,
        "rename_component Mass -> Block left the controller measuring {meas:?} and validate_model says: {check}"
    );

    let l2 = Local::new();
    ok(&l2, "new_model", json!({"name": "x"}));
    assert!(
        call(&l2, "rename_component", json!({"component": "Nope", "name": "B"})).is_err(),
        "renaming an unknown component must fail"
    );
}

#[test]
fn unique_component_names_are_enforced_on_rename() {
    let mut p = pid_fan_plant(40.0, 100.0);
    let mass_id = p.components.iter().find(|c| c.name == "Mass").unwrap().id;
    let fan_id = p.components.iter().find(|c| c.name == "Fan").unwrap().id;

    // try_rename rejects duplicate and empty names without mutating the model
    assert!(p.try_rename(fan_id, "Mass").is_err(), "try_rename must reject duplicate component name");
    assert!(p.try_rename(fan_id, "   ").is_err(), "try_rename must reject empty component name");
    assert_eq!(p.comp(fan_id).unwrap().name, "Fan");
    // renaming to its own current name is an idempotent no-op
    assert_eq!(p.try_rename(mass_id, "Mass").unwrap(), "Mass");

    // rename() enforces uniqueness by disambiguating collisions and updates references to match
    p.rename(fan_id, "Mass");
    let renamed = p.comp(fan_id).unwrap().name.clone();
    assert_ne!(renamed, "Mass", "rename() must never create a duplicate component name");
    let names: std::collections::HashSet<&str> = p.components.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names.len(), p.components.len(), "all component names must stay unique");
    let target = p
        .components
        .iter()
        .find(|c| c.kind == "ctl_pid")
        .and_then(|c| c.params.get("target"))
        .map(|v| v.display())
        .unwrap_or_default();
    assert!(
        target.starts_with(&renamed) && !target.starts_with("Fan "),
        "controller target should follow disambiguated rename '{renamed}': {target:?}"
    );
    let errs = validation_errors(&p);
    assert!(errs.is_empty(), "model must remain valid after disambiguated rename: {errs:?}");

    // MCP rename_component rejects colliding names
    let dir = std::env::temp_dir().join(format!("omp_unique_rename_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("plant.json");
    omp::run::save_file(&src, &pid_fan_plant(40.0, 100.0), None).unwrap();
    let l = Local::new();
    ok(&l, "open_model", json!({"path": src.display().to_string()}));
    let dup = call(&l, "rename_component", json!({"component": "Fan", "name": "Mass"}));
    let _ = std::fs::remove_dir_all(&dir);
    assert!(dup.is_err(), "MCP rename_component must refuse colliding component name");
}
