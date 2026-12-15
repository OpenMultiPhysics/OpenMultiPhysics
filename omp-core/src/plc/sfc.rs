//! IEC 61131-3 Sequential Function Chart (SFC) step / transition / action state machine
//! compiling directly to unified [`ProgramIr`] with live active-step tracing (`SfcStepMark`).
//!
//! # Execution Semantics (IEC 61131-3 Single-Token SFC)
//!
//! On each scan cycle $k$ with interval $\Delta t_k$:
//! 1. Track step dwell time `step_time` (`__sfc_step_time += __scan_dt` while remaining in the same
//!    step; reset to `0.0` on any transition).
//! 2. Reset all non-stored (`N`, `D`, `L`) boolean action outputs before evaluating the active step
//!    so outputs deactivate cleanly on step exit (stored `S`/`R` outputs remain latched).
//! 3. Evaluate outgoing transitions of the active step in ascending `(priority, declaration order)`.
//!    If a transition guard evaluates `TRUE`:
//!    - Execute `P0` (pulse-on-exit) actions of the leaving step.
//!    - Advance `__sfc_step := to_step`, reset `step_time := 0.0`, set `__sfc_entered := TRUE`.
//! 4. Execute actions of the active step:
//!    - `N`: active while step is active (`tag := val_or_true`)
//!    - `S`: set / latch (`tag := TRUE` or `val`)
//!    - `R`: reset / unlatch (`tag := FALSE` or `0.0`)
//!    - `P1`: pulse on step entry (`IF __sfc_entered THEN ...`)
//!    - `D(t_d)`: delayed (`IF step_time >= t_d THEN ...`)
//!    - `L(t_l)`: time-limited (`IF step_time < t_l THEN ...`)
//!    - `ST`: inline Structured Text statements executed while step is active
//! 5. Emit [`Stmt::SfcStepMark`] so `ScanTrace::active_sfc_step` and `active_sfc_step_name` are
//!    updated for live GUI and HUD monitoring.
//!
//! # Compact Text Format (also accepts JSON [`SfcProgram`])
//! ```text
//! STEP 0 Idle INITIAL:
//!   N idle_lamp
//!   N conveyor_speed = 0.0
//! STEP 1 Run:
//!   N run_lamp
//!   N conveyor_speed = 1.2
//!   D(0.5) diverter_cmd
//! TRANS 0 -> 1 WHEN start_pb AND safety_ok
//! TRANS 1 -> 0 WHEN stop_pb OR NOT safety_ok
//! ```

use crate::plc::ir::{BinaryOp, Expr, PlcType, PlcValue, ProgramIr, Stmt, VarDecl};
use crate::plc::st::{compile_st, parse_st_expr};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// IEC 61131-3 SFC action qualifier.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SfcActionQualifier {
    /// Non-stored: active while the step is active; deactivated when leaving the step.
    N,
    /// Stored (Set): latched when the step is active; stays active until reset (`R`).
    S,
    /// Reset: clears a previously latched tag.
    R,
    /// Pulse on step entry (active on the first scan entering the step).
    P1,
    /// Pulse on step exit (active on the scan leaving the step).
    P0,
    /// Time-delayed: active once `step_time >= delay_s`.
    D { delay_s: f64 },
    /// Time-limited: active while `step_time < limit_s`.
    L { limit_s: f64 },
    /// Inline Structured Text body executed while the step is active.
    St { code: String },
}

/// Single action attached to an [`SfcStep`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SfcAction {
    pub qualifier: SfcActionQualifier,
    #[serde(default)]
    pub tag: String,
    /// Optional numeric value expression (for analog `AO` setpoints); `None` uses boolean `TRUE`/`FALSE`.
    #[serde(default)]
    pub value: Option<f64>,
}

/// Single step in a Sequential Function Chart.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SfcStep {
    pub id: i64,
    pub name: String,
    #[serde(default)]
    pub initial: bool,
    #[serde(default)]
    pub actions: Vec<SfcAction>,
}

/// Guarded directed transition between two SFC steps.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SfcTransition {
    pub from_step: i64,
    pub to_step: i64,
    /// Structured Text boolean guard expression (may reference `step_time`, any I/O tag, or FB fields).
    pub guard_st: String,
    /// Lower integer evaluates first when multiple outgoing transitions are simultaneously true.
    #[serde(default)]
    pub priority: i32,
}

/// Complete Sequential Function Chart program.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SfcProgram {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub steps: Vec<SfcStep>,
    #[serde(default)]
    pub transitions: Vec<SfcTransition>,
}

/// Parse an SFC program from either JSON or compact text notation.
pub fn parse_sfc(src: &str) -> Result<SfcProgram, String> {
    let trimmed = src.trim();
    if trimmed.is_empty() {
        return Ok(SfcProgram::default());
    }
    if trimmed.starts_with('{') {
        return serde_json::from_str(trimmed).map_err(|e| format!("SFC JSON error: {e}"));
    }
    parse_sfc_text(trimmed)
}

/// Parse compact SFC text notation (`STEP ...` and `TRANS ...`).
pub fn parse_sfc_text(src: &str) -> Result<SfcProgram, String> {
    let mut steps: Vec<SfcStep> = Vec::new();
    let mut transitions: Vec<SfcTransition> = Vec::new();
    let mut cur_step: Option<usize> = None;

    for (line_no, raw) in src.lines().enumerate() {
        let mut line = raw.trim();
        if line.is_empty() || line.starts_with("//") || line.starts_with('#') || line.starts_with("(*") {
            continue;
        }
        if let Some((before, _)) = line.split_once("//") {
            line = before.trim();
        }
        if line.is_empty() {
            continue;
        }
        let up = line.to_ascii_uppercase();
        if up.starts_with("STEP ") {
            let header = line[5..].trim().trim_end_matches(':');
            let parts: Vec<&str> = header.split_whitespace().collect();
            if parts.len() < 2 {
                return Err(format!(
                    "SFC line {}: expected 'STEP <id> <name> [INITIAL]'",
                    line_no + 1
                ));
            }
            let id: i64 = parts[0]
                .parse()
                .map_err(|_| format!("SFC line {}: invalid step id '{}'", line_no + 1, parts[0]))?;
            let name = parts[1].to_string();
            let initial = parts[2..].iter().any(|p| p.eq_ignore_ascii_case("INITIAL"));
            steps.push(SfcStep { id, name, initial, actions: Vec::new() });
            cur_step = Some(steps.len() - 1);
        } else if up.starts_with("TRANS ") {
            cur_step = None;
            let body = line[6..].trim();
            let (arrow_part, guard_part) = split_when(body)
                .ok_or_else(|| format!("SFC line {}: missing WHEN guard in TRANS", line_no + 1))?;
            let (from_s, to_s) = arrow_part
                .split_once("->")
                .ok_or_else(|| format!("SFC line {}: missing '->' in TRANS", line_no + 1))?;
            let from_step: i64 = from_s
                .trim()
                .parse()
                .map_err(|_| format!("SFC line {}: invalid from_step '{}'", line_no + 1, from_s.trim()))?;
            let to_step: i64 = to_s
                .trim()
                .parse()
                .map_err(|_| format!("SFC line {}: invalid to_step '{}'", line_no + 1, to_s.trim()))?;
            let (guard_st, priority) = if let Some((g, p)) = guard_part.split_once("PRIORITY") {
                let pr = p.trim().parse::<i32>().unwrap_or(0);
                (g.trim().to_string(), pr)
            } else {
                (guard_part.trim().to_string(), 0)
            };
            transitions.push(SfcTransition { from_step, to_step, guard_st, priority });
        } else if let Some(idx) = cur_step {
            let action = parse_action_line(line)
                .map_err(|e| format!("SFC line {}: {e}", line_no + 1))?;
            steps[idx].actions.push(action);
        } else {
            return Err(format!(
                "SFC line {}: unexpected line outside STEP/TRANS: '{line}'",
                line_no + 1
            ));
        }
    }

    Ok(SfcProgram { name: "SFC".into(), steps, transitions })
}

fn split_when(s: &str) -> Option<(&str, &str)> {
    let up = s.to_ascii_uppercase();
    let idx = up.find(" WHEN ")?;
    Some((&s[..idx], &s[idx + 6..]))
}

fn parse_action_line(line: &str) -> Result<SfcAction, String> {
    let mut parts = line.splitn(2, char::is_whitespace);
    let q_str = parts.next().unwrap_or("").trim();
    let rest = parts.next().unwrap_or("").trim();
    let q_up = q_str.to_ascii_uppercase();

    if q_up == "ST" || q_up == "ST:" {
        return Ok(SfcAction {
            qualifier: SfcActionQualifier::St { code: rest.to_string() },
            tag: String::new(),
            value: None,
        });
    }

    let qualifier = if q_up == "N" {
        SfcActionQualifier::N
    } else if q_up == "S" {
        SfcActionQualifier::S
    } else if q_up == "R" {
        SfcActionQualifier::R
    } else if q_up == "P1" || q_up == "P" {
        SfcActionQualifier::P1
    } else if q_up == "P0" {
        SfcActionQualifier::P0
    } else if let Some(inner) = q_up.strip_prefix("D(").and_then(|x| x.strip_suffix(')')) {
        let delay_s: f64 = inner
            .trim()
            .parse()
            .map_err(|_| format!("invalid delay in qualifier '{q_str}'"))?;
        SfcActionQualifier::D { delay_s }
    } else if let Some(inner) = q_up.strip_prefix("L(").and_then(|x| x.strip_suffix(')')) {
        let limit_s: f64 = inner
            .trim()
            .parse()
            .map_err(|_| format!("invalid limit in qualifier '{q_str}'"))?;
        SfcActionQualifier::L { limit_s }
    } else {
        return Err(format!("unknown SFC action qualifier '{q_str}'"));
    };

    if let Some((tag, val_s)) = rest.split_once(":=").or_else(|| rest.split_once('=')) {
        let val: f64 = val_s
            .trim()
            .trim_end_matches(';')
            .parse()
            .map_err(|_| format!("invalid action numeric value '{}'", val_s.trim()))?;
        Ok(SfcAction { qualifier, tag: tag.trim().to_string(), value: Some(val) })
    } else {
        Ok(SfcAction {
            qualifier,
            tag: rest.trim_end_matches(';').trim().to_string(),
            value: None,
        })
    }
}

/// Compile an SFC source string (JSON or compact text) into unified [`ProgramIr`].
pub fn compile_sfc(src: &str) -> Result<ProgramIr, String> {
    let prog = parse_sfc(src)?;
    compile_sfc_program(&prog)
}

/// Compile a parsed [`SfcProgram`] into unified [`ProgramIr`].
pub fn compile_sfc_program(prog: &SfcProgram) -> Result<ProgramIr, String> {
    if prog.steps.is_empty() {
        return Ok(ProgramIr {
            name: if prog.name.is_empty() { "SFC".into() } else { prog.name.clone() },
            ..ProgramIr::default()
        });
    }

    let init_step = prog
        .steps
        .iter()
        .find(|s| s.initial)
        .unwrap_or(&prog.steps[0])
        .id;

    let mut step_names = BTreeMap::new();
    for s in &prog.steps {
        step_names.insert(s.id, s.name.clone());
    }

    let mut var_decls = vec![
        VarDecl {
            name: "__sfc_step".into(),
            data_type: PlcType::Int,
            initial: PlcValue::Int(init_step),
        },
        VarDecl {
            name: "step_time".into(),
            data_type: PlcType::Real,
            initial: PlcValue::Real(0.0),
        },
        VarDecl {
            name: "__sfc_entered".into(),
            data_type: PlcType::Bool,
            initial: PlcValue::Bool(true),
        },
        VarDecl {
            name: "__sfc_first_scan".into(),
            data_type: PlcType::Bool,
            initial: PlcValue::Bool(true),
        },
    ];
    let mut fb_decls = Vec::new();
    let mut stmts = Vec::new();

    // Advance step dwell timer except on the very first boot scan.
    stmts.push(Stmt::If {
        branches: vec![(
            Expr::Var("__sfc_first_scan".into()),
            vec![
                Stmt::Assign {
                    target: "__sfc_first_scan".into(),
                    expr: Expr::Lit(PlcValue::Bool(false)),
                },
                Stmt::Assign {
                    target: "__sfc_entered".into(),
                    expr: Expr::Lit(PlcValue::Bool(true)),
                },
                Stmt::Assign {
                    target: "step_time".into(),
                    expr: Expr::Lit(PlcValue::Real(0.0)),
                },
            ],
        )],
        else_body: vec![
            Stmt::Assign {
                target: "__sfc_entered".into(),
                expr: Expr::Lit(PlcValue::Bool(false)),
            },
            Stmt::Assign {
                target: "step_time".into(),
                expr: Expr::Binary {
                    op: BinaryOp::Add,
                    lhs: Box::new(Expr::Var("step_time".into())),
                    rhs: Box::new(Expr::Var("__scan_dt".into())),
                },
            },
        ],
    });

    // Clear all non-stored (N, D, L, P1, P0) boolean outputs before evaluating active step.
    let mut non_stored_bool_tags: BTreeSet<String> = BTreeSet::new();
    for step in &prog.steps {
        for act in &step.actions {
            if act.value.is_none()
                && !act.tag.is_empty()
                && matches!(
                    act.qualifier,
                    SfcActionQualifier::N
                        | SfcActionQualifier::D { .. }
                        | SfcActionQualifier::L { .. }
                        | SfcActionQualifier::P1
                        | SfcActionQualifier::P0
                )
            {
                non_stored_bool_tags.insert(act.tag.clone());
            }
        }
    }
    for tag in &non_stored_bool_tags {
        stmts.push(Stmt::Assign {
            target: tag.clone(),
            expr: Expr::Lit(PlcValue::Bool(false)),
        });
    }

    // Phase A: Transition evaluation (grouped by `from_step`, sorted by priority).
    let mut trans_arms = Vec::new();
    for step in &prog.steps {
        let mut outgoing: Vec<&SfcTransition> = prog
            .transitions
            .iter()
            .filter(|t| t.from_step == step.id)
            .collect();
        outgoing.sort_by_key(|t| t.priority);
        if outgoing.is_empty() {
            continue;
        }
        let mut branches = Vec::new();
        for tr in outgoing {
            let guard = parse_st_expr(&tr.guard_st)
                .map_err(|e| format!("SFC transition {} -> {} guard error: {e}", tr.from_step, tr.to_step))?;
            let mut body = Vec::new();
            // P0 exit actions of the leaving step
            for act in &step.actions {
                if matches!(act.qualifier, SfcActionQualifier::P0) && !act.tag.is_empty() {
                    let v = match act.value {
                        Some(x) => PlcValue::Real(x),
                        None => PlcValue::Bool(true),
                    };
                    body.push(Stmt::Assign { target: act.tag.clone(), expr: Expr::Lit(v) });
                }
            }
            body.push(Stmt::Assign {
                target: "__sfc_step".into(),
                expr: Expr::Lit(PlcValue::Int(tr.to_step)),
            });
            body.push(Stmt::Assign {
                target: "step_time".into(),
                expr: Expr::Lit(PlcValue::Real(0.0)),
            });
            body.push(Stmt::Assign {
                target: "__sfc_entered".into(),
                expr: Expr::Lit(PlcValue::Bool(true)),
            });
            branches.push((guard, body));
        }
        trans_arms.push((vec![step.id], vec![Stmt::If { branches, else_body: vec![] }]));
    }
    if !trans_arms.is_empty() {
        stmts.push(Stmt::Case {
            selector: Expr::Var("__sfc_step".into()),
            arms: trans_arms,
            else_body: vec![],
        });
    }

    // Phase B: Active step actions + SfcStepMark emission.
    let mut action_arms = Vec::new();
    for step in &prog.steps {
        let mut body = vec![Stmt::SfcStepMark {
            step_id: step.id,
            step_name: step.name.clone(),
        }];
        for act in &step.actions {
            match &act.qualifier {
                SfcActionQualifier::N => {
                    if !act.tag.is_empty() {
                        let v = match act.value {
                            Some(x) => PlcValue::Real(x),
                            None => PlcValue::Bool(true),
                        };
                        body.push(Stmt::Assign { target: act.tag.clone(), expr: Expr::Lit(v) });
                    }
                }
                SfcActionQualifier::S => {
                    if !act.tag.is_empty() {
                        let v = match act.value {
                            Some(x) => PlcValue::Real(x),
                            None => PlcValue::Bool(true),
                        };
                        body.push(Stmt::Assign { target: act.tag.clone(), expr: Expr::Lit(v) });
                    }
                }
                SfcActionQualifier::R => {
                    if !act.tag.is_empty() {
                        let v = match act.value {
                            Some(x) => PlcValue::Real(x),
                            None => PlcValue::Bool(false),
                        };
                        body.push(Stmt::Assign { target: act.tag.clone(), expr: Expr::Lit(v) });
                    }
                }
                SfcActionQualifier::P1 => {
                    if !act.tag.is_empty() {
                        let v = match act.value {
                            Some(x) => PlcValue::Real(x),
                            None => PlcValue::Bool(true),
                        };
                        body.push(Stmt::If {
                            branches: vec![(
                                Expr::Var("__sfc_entered".into()),
                                vec![Stmt::Assign { target: act.tag.clone(), expr: Expr::Lit(v) }],
                            )],
                            else_body: vec![],
                        });
                    }
                }
                SfcActionQualifier::P0 => {
                    // Handled during transition exit in Phase A.
                }
                SfcActionQualifier::D { delay_s } => {
                    if !act.tag.is_empty() {
                        let v = match act.value {
                            Some(x) => PlcValue::Real(x),
                            None => PlcValue::Bool(true),
                        };
                        body.push(Stmt::If {
                            branches: vec![(
                                Expr::Binary {
                                    op: BinaryOp::Ge,
                                    lhs: Box::new(Expr::Var("step_time".into())),
                                    rhs: Box::new(Expr::Lit(PlcValue::Real(*delay_s - 1e-12))),
                                },
                                vec![Stmt::Assign { target: act.tag.clone(), expr: Expr::Lit(v) }],
                            )],
                            else_body: vec![],
                        });
                    }
                }
                SfcActionQualifier::L { limit_s } => {
                    if !act.tag.is_empty() {
                        let v = match act.value {
                            Some(x) => PlcValue::Real(x),
                            None => PlcValue::Bool(true),
                        };
                        body.push(Stmt::If {
                            branches: vec![(
                                Expr::Binary {
                                    op: BinaryOp::Lt,
                                    lhs: Box::new(Expr::Var("step_time".into())),
                                    rhs: Box::new(Expr::Lit(PlcValue::Real(*limit_s - 1e-12))),
                                },
                                vec![Stmt::Assign { target: act.tag.clone(), expr: Expr::Lit(v) }],
                            )],
                            else_body: vec![],
                        });
                    }
                }
                SfcActionQualifier::St { code } => {
                    let sub = compile_st(code)
                        .map_err(|e| format!("SFC step '{}' ST action error: {e}", step.name))?;
                    var_decls.extend(sub.var_decls);
                    fb_decls.extend(sub.fb_decls);
                    body.extend(sub.stmts);
                }
            }
        }
        action_arms.push((vec![step.id], body));
    }
    stmts.push(Stmt::Case {
        selector: Expr::Var("__sfc_step".into()),
        arms: action_arms,
        else_body: vec![],
    });

    Ok(ProgramIr {
        name: if prog.name.is_empty() { "SFC".into() } else { prog.name.clone() },
        var_decls,
        fb_decls,
        stmts,
        rung_labels: Vec::new(),
        sfc_step_names: step_names,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plc::ir::{IoBinding, IoDir, PlcRuntime};

    #[test]
    fn sfc_step_transitions_dwell_and_qualifiers() {
        let sfc_text = r#"
        STEP 0 Idle INITIAL:
            N idle_lamp
            N belt_speed = 0.0
        STEP 1 Feed:
            N belt_speed = 1.5
            P1 feed_pulse
            D(0.02) diverter_en
        STEP 2 Done:
            S cycle_complete
            N belt_speed = 0.0
        TRANS 0 -> 1 WHEN start_pb AND NOT fault
        TRANS 1 -> 2 WHEN step_time >= 0.03
        TRANS 2 -> 0 WHEN reset_pb
        "#;
        let ir = compile_sfc(sfc_text).expect("valid SFC");
        assert_eq!(ir.sfc_step_names.get(&0).map(String::as_str), Some("Idle"));
        assert_eq!(ir.sfc_step_names.get(&1).map(String::as_str), Some("Feed"));

        let mk = |tag: &str, dir: IoDir, ty: PlcType| IoBinding {
            tag: tag.into(),
            dir,
            data_type: ty,
            unit: "-".into(),
            default_val: 0.0,
            description: String::new(),
            target_component: String::new(),
            target_channel: String::new(),
            scale: 1.0,
            offset: 0.0,
            threshold: 0.5,
        };
        let bindings = vec![
            mk("start_pb", IoDir::Di, PlcType::Bool),
            mk("fault", IoDir::Di, PlcType::Bool),
            mk("reset_pb", IoDir::Di, PlcType::Bool),
            mk("idle_lamp", IoDir::Do, PlcType::Bool),
            mk("feed_pulse", IoDir::Do, PlcType::Bool),
            mk("diverter_en", IoDir::Do, PlcType::Bool),
            mk("cycle_complete", IoDir::Do, PlcType::Bool),
            mk("belt_speed", IoDir::Ao, PlcType::Real),
        ];
        let mut rt = PlcRuntime::new(ir, bindings, vec![], 0.01, 0.05, false).unwrap();
        let mut ext = BTreeMap::new();

        // Boot scan: Idle (step 0)
        let tr0 = rt.scan(0.0, 0.01, &ext);
        assert_eq!(tr0.active_sfc_step, 0);
        assert_eq!(tr0.active_sfc_step_name, "Idle");
        assert_eq!(tr0.io_snapshot["idle_lamp"], PlcValue::Bool(true));

        // Press start_pb -> transitions to Feed (step 1), P1 pulse fires, D(0.02) not yet active
        ext.insert("start_pb".into(), 1.0);
        let tr1 = rt.scan(0.01, 0.01, &ext);
        assert_eq!(tr1.active_sfc_step, 1);
        assert_eq!(tr1.io_snapshot["idle_lamp"], PlcValue::Bool(false));
        assert_eq!(tr1.io_snapshot["feed_pulse"], PlcValue::Bool(true));
        assert_eq!(tr1.io_snapshot["diverter_en"], PlcValue::Bool(false));
        assert_eq!(tr1.io_snapshot["belt_speed"], PlcValue::Real(1.5));

        // Next scan (step_time = 0.01): P1 drops, D(0.02) still false
        ext.insert("start_pb".into(), 0.0);
        let tr2 = rt.scan(0.02, 0.01, &ext);
        assert_eq!(tr2.active_sfc_step, 1);
        assert_eq!(tr2.io_snapshot["feed_pulse"], PlcValue::Bool(false));
        assert_eq!(tr2.io_snapshot["diverter_en"], PlcValue::Bool(false));

        // step_time = 0.02 -> D(0.02) activates
        let tr3 = rt.scan(0.03, 0.01, &ext);
        assert_eq!(tr3.active_sfc_step, 1);
        assert_eq!(tr3.io_snapshot["diverter_en"], PlcValue::Bool(true));

        // step_time = 0.03 -> transitions to Done (step 2), latches cycle_complete via S
        let tr4 = rt.scan(0.04, 0.01, &ext);
        assert_eq!(tr4.active_sfc_step, 2);
        assert_eq!(tr4.active_sfc_step_name, "Done");
        assert_eq!(tr4.io_snapshot["cycle_complete"], PlcValue::Bool(true));
        assert_eq!(tr4.io_snapshot["diverter_en"], PlcValue::Bool(false));
        assert_eq!(tr4.io_snapshot["belt_speed"], PlcValue::Real(0.0));

        // Reset -> returns to Idle, stored `cycle_complete` remains latched
        ext.insert("reset_pb".into(), 1.0);
        let tr5 = rt.scan(0.05, 0.01, &ext);
        assert_eq!(tr5.active_sfc_step, 0);
        assert_eq!(tr5.io_snapshot["cycle_complete"], PlcValue::Bool(true));
    }
}
