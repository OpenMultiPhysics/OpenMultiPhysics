//! IEC 61131-3 Ladder Logic (LD) JSON and ASCII rung representation compiling to [`ProgramIr`],
//! with exact per-rung power-flow tracing (`rung_states` and `rung_mask`) for live visualization.
//!
//! # Supported Elements
//! - Contacts:
//!   - Normally Open (`NO`): `[tag]`
//!   - Normally Closed (`NC`): `[/tag]`
//!   - Positive edge (`|P|`): `[P tag]` (auto-allocates an internal `R_TRIG`)
//!   - Negative edge (`|N|`): `[N tag]` (auto-allocates an internal `F_TRIG`)
//!   - Numeric comparison: `[tag >= 2.5]`
//!   - Parallel OR branch: `( [start_pb] | [motor_run] )`
//!   - Inline Function Block box: `[TON t_dwell PT=1.5]`, `[CTU c_parts PV=10 R=reset_pb]`
//! - Coils (outputs on the right power rail):
//!   - Normal coil `()`: `(motor_run)` -> `motor_run := power`
//!   - Negated coil `(/)`: `(/alarm_lamp)` -> `alarm_lamp := NOT power`
//!   - Set / Latch coil `(S)`: `(S fault_latched)` -> `IF power THEN fault_latched := TRUE END_IF`
//!   - Reset / Unlatch coil `(R)`: `(R fault_latched)` -> `IF power THEN fault_latched := FALSE END_IF`
//!   - Conditional Move `[MOV expr -> tag]`: `IF power THEN tag := expr END_IF`
//!
//! # ASCII Format
//! ```text
//! RUNG StartLatch: ( [start_pb] | [motor_run] ) [/stop_pb] [safety_ok] -> (motor_run)
//! RUNG DwellTimer: [motor_run] [TON t_dwell PT=1.5] -> (valve_open)
//! ```
//! Standard JSON (`serde_json`) encoding [`LadderProgram`] is also accepted transparently by
//! [`compile_ladder`].

use crate::plc::fb::FunctionBlock;
use crate::plc::ir::{BinaryOp, Expr, FbDecl, PlcType, PlcValue, ProgramIr, Stmt, UnaryOp, VarDecl};
use crate::plc::st::{parse_iec_time_literal, parse_st_expr};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Comparison operator inside a Ladder comparison contact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompareOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CompareOp {
    fn to_binary(self) -> BinaryOp {
        match self {
            Self::Eq => BinaryOp::Eq,
            Self::Ne => BinaryOp::Ne,
            Self::Lt => BinaryOp::Lt,
            Self::Le => BinaryOp::Le,
            Self::Gt => BinaryOp::Gt,
            Self::Ge => BinaryOp::Ge,
        }
    }

    pub fn symbol(self) -> &'static str {
        match self {
            Self::Eq => "=",
            Self::Ne => "<>",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }
}

/// Single element along a Ladder rung path.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LadderElement {
    /// Normally Open contact `| |`.
    NoContact { tag: String },
    /// Normally Closed contact `|/|`.
    NcContact { tag: String },
    /// Rising-edge contact `|P|` (one-scan pulse on 0 -> 1).
    PosEdgeContact { tag: String },
    /// Falling-edge contact `|N|` (one-scan pulse on 1 -> 0).
    NegEdgeContact { tag: String },
    /// Comparison contact `[lhs <op> rhs]`.
    Compare {
        lhs: String,
        op: CompareOp,
        rhs: f64,
    },
    /// Parallel OR branch containing one or more series paths.
    Branch { paths: Vec<Vec<LadderElement>> },
    /// Inline IEC 61131-3 function block (`TON`, `TOF`, `TP`, `CTU`, `CTD`, `SafetyRelay`, ...).
    /// Incoming rung power feeds the block's primary input pin (`IN`/`CU`/`CLK`/`CH1`/`EN`),
    /// and the block's primary output pin (`Q`/`Q1`/`SAFE_OK`) continues rung power.
    FbBox {
        instance: String,
        fb_kind: String,
        #[serde(default)]
        params: BTreeMap<String, String>,
    },
}

/// Right-rail output coil driven by a Ladder rung's evaluated power flow.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LadderCoil {
    /// Standard coil `( )`.
    Normal { tag: String },
    /// Negated coil `(/)`.
    Negated { tag: String },
    /// Set / Latch coil `(S)`.
    Set { tag: String },
    /// Reset / Unlatch coil `(R)`.
    Reset { tag: String },
    /// Conditional move executed while rung power is true.
    Move { value_expr: String, tag: String },
}

/// One horizontal Ladder rung from left power rail to output coil(s).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LadderRung {
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub elements: Vec<LadderElement>,
    #[serde(default)]
    pub coils: Vec<LadderCoil>,
}

/// Complete Ladder Logic program consisting of ordered rungs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LadderProgram {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub rungs: Vec<LadderRung>,
}

/// Parse a Ladder program from either JSON or compact ASCII rung notation.
pub fn parse_ladder(src: &str) -> Result<LadderProgram, String> {
    let trimmed = src.trim();
    if trimmed.is_empty() {
        return Ok(LadderProgram::default());
    }
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        if trimmed.starts_with('[') {
            let rungs: Vec<LadderRung> =
                serde_json::from_str(trimmed).map_err(|e| format!("Ladder JSON error: {e}"))?;
            return Ok(LadderProgram { name: "Ladder".into(), rungs });
        }
        return serde_json::from_str(trimmed).map_err(|e| format!("Ladder JSON error: {e}"));
    }
    parse_ascii_ladder(trimmed)
}

/// Parse ASCII Ladder notation (`RUNG <label>: <elements> -> <coils>` or `|--[a]--(b)--|`).
pub fn parse_ascii_ladder(src: &str) -> Result<LadderProgram, String> {
    let mut rungs = Vec::new();
    for (line_no, raw_line) in src.lines().enumerate() {
        let mut line = raw_line.trim();
        if line.is_empty() || line.starts_with("//") || line.starts_with('#') || line.starts_with("(*") {
            continue;
        }
        if let Some((before, _)) = line.split_once("//") {
            line = before.trim();
        }
        if line.is_empty() {
            continue;
        }
        let default_label = format!("Rung {}", rungs.len());
        let (label, body) = if let Some(rest) = line
            .strip_prefix("RUNG ")
            .or_else(|| line.strip_prefix("rung "))
        {
            if let Some((lbl, b)) = rest.split_once(':') {
                (lbl.trim().to_string(), b.trim())
            } else {
                (default_label, rest.trim())
            }
        } else {
            let stripped = line.trim_matches('|').trim_matches('-').trim();
            (default_label, stripped)
        };

        let (lhs_str, rhs_str) = if let Some((l, r)) = body.split_once("->") {
            (l.trim(), r.trim())
        } else {
            // Support classic rail notation `--[a]--[/b]--(coil)--` where last `(...)` is the coil.
            if let Some(pos) = find_trailing_coil_start(body) {
                (body[..pos].trim(), body[pos..].trim())
            } else {
                return Err(format!(
                    "Ladder line {}: missing '->' or output coil '(tag)'",
                    line_no + 1
                ));
            }
        };

        let elements = parse_elem_seq(lhs_str)
            .map_err(|e| format!("Ladder line {}: {e}", line_no + 1))?;
        let coils = parse_coils(rhs_str)
            .map_err(|e| format!("Ladder line {}: {e}", line_no + 1))?;
        rungs.push(LadderRung { label, elements, coils });
    }
    Ok(LadderProgram { name: "Ladder".into(), rungs })
}

fn find_trailing_coil_start(s: &str) -> Option<usize> {
    let trimmed = s.trim_end_matches(|c: char| c == '|' || c == '-' || c.is_whitespace());
    if !trimmed.ends_with(')') {
        return None;
    }
    let mut depth = 0i32;
    for (idx, ch) in trimmed.char_indices().rev() {
        match ch {
            ')' => depth += 1,
            '(' => {
                depth -= 1;
                if depth == 0 {
                    // Only treat as coil if not containing `|` branch separator inside.
                    let inner = &trimmed[idx + 1..trimmed.len() - 1];
                    if !inner.contains('|') && !inner.contains('[') {
                        return Some(idx);
                    }
                    return None;
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_elem_seq(s: &str) -> Result<Vec<LadderElement>, String> {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < n {
        let c = bytes[i];
        if c.is_ascii_whitespace() || c == b'-' || c == b'|' {
            i += 1;
            continue;
        }
        if c == b'[' {
            let start = i + 1;
            let mut end = start;
            while end < n && bytes[end] != b']' {
                end += 1;
            }
            if end >= n {
                return Err("unterminated '[' in ladder element".into());
            }
            let inner = s[start..end].trim();
            out.push(parse_bracket_element(inner)?);
            i = end + 1;
        } else if c == b'(' {
            let start = i + 1;
            let mut depth = 1i32;
            let mut end = start;
            while end < n && depth > 0 {
                if bytes[end] == b'(' {
                    depth += 1;
                } else if bytes[end] == b')' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                end += 1;
            }
            if depth != 0 {
                return Err("unterminated '(' in ladder parallel branch".into());
            }
            let inner = &s[start..end];
            let branch_strs = split_top_level(inner, b'|');
            let mut paths = Vec::new();
            for bs in branch_strs {
                paths.push(parse_elem_seq(bs.trim())?);
            }
            out.push(LadderElement::Branch { paths });
            i = end + 1;
        } else {
            return Err(format!("unexpected character '{}' in rung elements", c as char));
        }
    }
    Ok(out)
}

fn split_top_level(s: &str, sep: u8) -> Vec<&str> {
    let bytes = s.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0;
    let mut p_depth = 0i32;
    let mut b_depth = 0i32;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => p_depth += 1,
            b')' => p_depth -= 1,
            b'[' => b_depth += 1,
            b']' => b_depth -= 1,
            x if x == sep && p_depth == 0 && b_depth == 0 => {
                parts.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(&s[start..]);
    parts
}

fn parse_bracket_element(inner: &str) -> Result<LadderElement, String> {
    if inner.is_empty() {
        return Err("empty contact '[]'".into());
    }
    if let Some(rest) = inner.strip_prefix('/') {
        let tag = rest.trim();
        if tag.is_empty() {
            return Err("empty NC contact '[/]'".into());
        }
        return Ok(LadderElement::NcContact { tag: tag.to_string() });
    }
    if let Some(rest) = inner.strip_prefix("P ").or_else(|| inner.strip_prefix("p ")) {
        return Ok(LadderElement::PosEdgeContact { tag: rest.trim().to_string() });
    }
    if let Some(rest) = inner.strip_prefix("N ").or_else(|| inner.strip_prefix("n ")) {
        return Ok(LadderElement::NegEdgeContact { tag: rest.trim().to_string() });
    }
    // Check comparison operators before FB syntax
    for (sym, op) in [
        (">=", CompareOp::Ge),
        ("<=", CompareOp::Le),
        ("<>", CompareOp::Ne),
        ("!=", CompareOp::Ne),
        ("==", CompareOp::Eq),
        (">", CompareOp::Gt),
        ("<", CompareOp::Lt),
    ] {
        if let Some((lhs, rhs)) = inner.split_once(sym) {
            if let Ok(val) = rhs.trim().parse::<f64>() {
                return Ok(LadderElement::Compare {
                    lhs: lhs.trim().to_string(),
                    op,
                    rhs: val,
                });
            }
        }
    }
    // Check FB box: `[TON t1 PT=1.5]`
    let parts: Vec<&str> = inner.split_whitespace().collect();
    if parts.len() >= 2 && FunctionBlock::from_kind(parts[0]).is_ok() {
        let fb_kind = parts[0].to_string();
        let instance = parts[1].to_string();
        let mut params = BTreeMap::new();
        for p in &parts[2..] {
            if let Some((k, v)) = p.split_once('=') {
                params.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
        return Ok(LadderElement::FbBox { instance, fb_kind, params });
    }
    // Single `=` comparison `[x = 3]`
    if let Some((lhs, rhs)) = inner.split_once('=') {
        if let Ok(val) = rhs.trim().parse::<f64>() {
            return Ok(LadderElement::Compare {
                lhs: lhs.trim().to_string(),
                op: CompareOp::Eq,
                rhs: val,
            });
        }
    }
    Ok(LadderElement::NoContact { tag: inner.trim().to_string() })
}

fn parse_coils(s: &str) -> Result<Vec<LadderCoil>, String> {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    let mut coils = Vec::new();
    while i < n {
        let c = bytes[i];
        if c.is_ascii_whitespace() || c == b',' || c == b'-' || c == b'|' {
            i += 1;
            continue;
        }
        if c == b'(' {
            let start = i + 1;
            let mut end = start;
            while end < n && bytes[end] != b')' {
                end += 1;
            }
            if end >= n {
                return Err("unterminated '(' in ladder coil".into());
            }
            let inner = s[start..end].trim();
            if let Some(rest) = inner.strip_prefix('/') {
                coils.push(LadderCoil::Negated { tag: rest.trim().to_string() });
            } else if let Some(rest) = inner.strip_prefix("S ").or_else(|| inner.strip_prefix("s ")) {
                coils.push(LadderCoil::Set { tag: rest.trim().to_string() });
            } else if let Some(rest) = inner.strip_prefix("R ").or_else(|| inner.strip_prefix("r ")) {
                coils.push(LadderCoil::Reset { tag: rest.trim().to_string() });
            } else {
                coils.push(LadderCoil::Normal { tag: inner.to_string() });
            }
            i = end + 1;
        } else if c == b'[' {
            let start = i + 1;
            let mut end = start;
            while end < n && bytes[end] != b']' {
                end += 1;
            }
            if end >= n {
                return Err("unterminated '[' in ladder MOV coil".into());
            }
            let inner = s[start..end].trim();
            let rest = inner
                .strip_prefix("MOV ")
                .or_else(|| inner.strip_prefix("mov "))
                .ok_or_else(|| format!("expected '[MOV <expr> -> <tag>]', got '[{inner}]'"))?;
            let (expr_str, tag_str) = rest
                .split_once("->")
                .or_else(|| rest.split_once(','))
                .ok_or_else(|| format!("MOV coil missing '->': '[{inner}]'"))?;
            coils.push(LadderCoil::Move {
                value_expr: expr_str.trim().to_string(),
                tag: tag_str.trim().to_string(),
            });
            i = end + 1;
        } else {
            return Err(format!("unexpected character '{}' in ladder coils", c as char));
        }
    }
    if coils.is_empty() {
        return Err("rung has no output coils".into());
    }
    Ok(coils)
}

/// Compile a [`LadderProgram`] (from JSON or ASCII) into unified [`ProgramIr`].
pub fn compile_ladder(src: &str) -> Result<ProgramIr, String> {
    let prog = parse_ladder(src)?;
    compile_ladder_program(&prog)
}

/// Compile an already-parsed [`LadderProgram`] into unified [`ProgramIr`].
pub fn compile_ladder_program(prog: &LadderProgram) -> Result<ProgramIr, String> {
    let mut stmts = Vec::new();
    let mut fb_decls_map: BTreeMap<String, String> = BTreeMap::new();
    let mut var_decls: Vec<VarDecl> = Vec::new();
    let mut declared_vars: BTreeSet<String> = BTreeSet::new();
    let mut rung_labels = Vec::with_capacity(prog.rungs.len());
    let mut edge_counter = 0usize;

    for (r_idx, rung) in prog.rungs.iter().enumerate() {
        let label = if rung.label.trim().is_empty() {
            format!("Rung {r_idx}")
        } else {
            rung.label.clone()
        };
        rung_labels.push(label.clone());

        let pwr_var = format!("__rung_{r_idx}_pwr");
        if declared_vars.insert(pwr_var.clone()) {
            var_decls.push(VarDecl {
                name: pwr_var.clone(),
                data_type: PlcType::Bool,
                initial: PlcValue::Bool(false),
            });
        }

        // Start from left power rail = TRUE
        let mut cur_pwr = Expr::Lit(PlcValue::Bool(true));
        emit_sequence(
            &rung.elements,
            cur_pwr,
            &pwr_var,
            &mut stmts,
            &mut fb_decls_map,
            &mut var_decls,
            &mut declared_vars,
            &mut edge_counter,
        )?;
        cur_pwr = Expr::Var(pwr_var.clone());

        // Emit rung power-flow marker for live Ladder Monitor visualization
        stmts.push(Stmt::RungMark {
            index: r_idx,
            label,
            power_expr: cur_pwr.clone(),
        });

        // Emit output coils
        for coil in &rung.coils {
            match coil {
                LadderCoil::Normal { tag } => {
                    stmts.push(Stmt::Assign { target: tag.clone(), expr: cur_pwr.clone() });
                }
                LadderCoil::Negated { tag } => {
                    stmts.push(Stmt::Assign {
                        target: tag.clone(),
                        expr: Expr::Unary { op: UnaryOp::Not, expr: Box::new(cur_pwr.clone()) },
                    });
                }
                LadderCoil::Set { tag } => {
                    stmts.push(Stmt::If {
                        branches: vec![(
                            cur_pwr.clone(),
                            vec![Stmt::Assign {
                                target: tag.clone(),
                                expr: Expr::Lit(PlcValue::Bool(true)),
                            }],
                        )],
                        else_body: vec![],
                    });
                }
                LadderCoil::Reset { tag } => {
                    stmts.push(Stmt::If {
                        branches: vec![(
                            cur_pwr.clone(),
                            vec![Stmt::Assign {
                                target: tag.clone(),
                                expr: Expr::Lit(PlcValue::Bool(false)),
                            }],
                        )],
                        else_body: vec![],
                    });
                }
                LadderCoil::Move { value_expr, tag } => {
                    let expr = parse_st_expr(value_expr).map_err(|e| e.to_string())?;
                    stmts.push(Stmt::If {
                        branches: vec![(
                            cur_pwr.clone(),
                            vec![Stmt::Assign { target: tag.clone(), expr }],
                        )],
                        else_body: vec![],
                    });
                }
            }
        }
    }

    let fb_decls = fb_decls_map
        .into_iter()
        .map(|(instance, kind)| FbDecl { instance, kind })
        .collect();

    Ok(ProgramIr {
        name: if prog.name.is_empty() { "Ladder".into() } else { prog.name.clone() },
        var_decls,
        fb_decls,
        stmts,
        rung_labels,
        sfc_step_names: BTreeMap::new(),
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_sequence(
    elems: &[LadderElement],
    in_pwr: Expr,
    out_var: &str,
    stmts: &mut Vec<Stmt>,
    fb_decls: &mut BTreeMap<String, String>,
    var_decls: &mut Vec<VarDecl>,
    declared_vars: &mut BTreeSet<String>,
    edge_counter: &mut usize,
) -> Result<(), String> {
    let mut pwr = in_pwr;
    for elem in elems {
        match elem {
            LadderElement::NoContact { tag } => {
                pwr = and_expr(pwr, tag_or_fb_expr(tag));
            }
            LadderElement::NcContact { tag } => {
                pwr = and_expr(
                    pwr,
                    Expr::Unary { op: UnaryOp::Not, expr: Box::new(tag_or_fb_expr(tag)) },
                );
            }
            LadderElement::PosEdgeContact { tag } => {
                let inst = format!("__ld_rtrig_{}", *edge_counter);
                *edge_counter += 1;
                fb_decls.insert(inst.clone(), "R_TRIG".into());
                stmts.push(Stmt::CallFb {
                    instance: inst.clone(),
                    kind: Some("R_TRIG".into()),
                    inputs: vec![("CLK".into(), tag_or_fb_expr(tag))],
                });
                pwr = and_expr(pwr, Expr::FbField { instance: inst, field: "Q".into() });
            }
            LadderElement::NegEdgeContact { tag } => {
                let inst = format!("__ld_ftrig_{}", *edge_counter);
                *edge_counter += 1;
                fb_decls.insert(inst.clone(), "F_TRIG".into());
                stmts.push(Stmt::CallFb {
                    instance: inst.clone(),
                    kind: Some("F_TRIG".into()),
                    inputs: vec![("CLK".into(), tag_or_fb_expr(tag))],
                });
                pwr = and_expr(pwr, Expr::FbField { instance: inst, field: "Q".into() });
            }
            LadderElement::Compare { lhs, op, rhs } => {
                let cmp = Expr::Binary {
                    op: op.to_binary(),
                    lhs: Box::new(tag_or_fb_expr(lhs)),
                    rhs: Box::new(Expr::Lit(PlcValue::Real(*rhs))),
                };
                pwr = and_expr(pwr, cmp);
            }
            LadderElement::Branch { paths } => {
                if paths.is_empty() {
                    continue;
                }
                let mut branch_expr: Option<Expr> = None;
                for (p_idx, path) in paths.iter().enumerate() {
                    let b_var = format!("__ld_br_{}_{}", *edge_counter, p_idx);
                    *edge_counter += 1;
                    if declared_vars.insert(b_var.clone()) {
                        var_decls.push(VarDecl {
                            name: b_var.clone(),
                            data_type: PlcType::Bool,
                            initial: PlcValue::Bool(false),
                        });
                    }
                    emit_sequence(
                        path,
                        pwr.clone(),
                        &b_var,
                        stmts,
                        fb_decls,
                        var_decls,
                        declared_vars,
                        edge_counter,
                    )?;
                    let v = Expr::Var(b_var);
                    branch_expr = Some(match branch_expr {
                        None => v,
                        Some(acc) => Expr::Binary {
                            op: BinaryOp::Or,
                            lhs: Box::new(acc),
                            rhs: Box::new(v),
                        },
                    });
                }
                if let Some(be) = branch_expr {
                    pwr = be;
                }
            }
            LadderElement::FbBox { instance, fb_kind, params } => {
                let proto = FunctionBlock::from_kind(fb_kind)?;
                let in_pin = proto.ladder_in_pin().to_string();
                let out_pin = proto.ladder_out_pin().to_string();
                fb_decls.insert(instance.clone(), fb_kind.clone());

                let mut inputs = vec![(in_pin, pwr)];
                for (k, v_str) in params {
                    let expr = if let Some(rest) = v_str
                        .strip_prefix("T#")
                        .or_else(|| v_str.strip_prefix("t#"))
                        .or_else(|| v_str.strip_prefix("TIME#"))
                    {
                        let secs = parse_iec_time_literal(rest)
                            .ok_or_else(|| format!("invalid time literal '{v_str}'"))?;
                        Expr::Lit(PlcValue::Real(secs))
                    } else {
                        parse_st_expr(v_str).map_err(|e| e.to_string())?
                    };
                    inputs.push((k.clone(), expr));
                }
                stmts.push(Stmt::CallFb {
                    instance: instance.clone(),
                    kind: Some(fb_kind.clone()),
                    inputs,
                });
                pwr = Expr::FbField { instance: instance.clone(), field: out_pin };
            }
        }
    }
    stmts.push(Stmt::Assign { target: out_var.to_string(), expr: pwr });
    Ok(())
}

fn tag_or_fb_expr(tag: &str) -> Expr {
    if let Some((inst, field)) = tag.split_once('.') {
        Expr::FbField {
            instance: inst.trim().to_string(),
            field: field.trim().to_string(),
        }
    } else {
        Expr::Var(tag.trim().to_string())
    }
}

fn and_expr(lhs: Expr, rhs: Expr) -> Expr {
    if matches!(lhs, Expr::Lit(PlcValue::Bool(true))) {
        return rhs;
    }
    Expr::Binary { op: BinaryOp::And, lhs: Box::new(lhs), rhs: Box::new(rhs) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plc::ir::{IoBinding, IoDir, PlcRuntime};

    #[test]
    fn ladder_seal_in_latch_timer_and_rung_energization_mask() {
        let ascii = r#"
        // Rung 0: Classic seal-in start/stop motor latch
        RUNG MotorLatch: ( [start_pb] | [motor_run] ) [/stop_pb] -> (motor_run)
        // Rung 1: On-delay timer energizing downstream solenoid valve
        RUNG ValveDelay: [motor_run] [TON t_valve PT=0.03] -> (valve_open)
        // Rung 2: Rising edge part counter
        RUNG PartCount: [P part_pe] [CTU c_parts PV=2 R=reset_cnt] -> (batch_done)
        "#;
        let ir = compile_ladder(ascii).expect("valid ladder");
        assert_eq!(ir.rung_labels, vec!["MotorLatch", "ValveDelay", "PartCount"]);

        let mk = |tag: &str, dir: IoDir| IoBinding {
            tag: tag.into(),
            dir,
            data_type: PlcType::Bool,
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
            mk("start_pb", IoDir::Di),
            mk("stop_pb", IoDir::Di),
            mk("part_pe", IoDir::Di),
            mk("reset_cnt", IoDir::Di),
            mk("motor_run", IoDir::Do),
            mk("valve_open", IoDir::Do),
            mk("batch_done", IoDir::Do),
        ];
        let mut rt = PlcRuntime::new(ir, bindings, vec![], 0.01, 0.05, false).unwrap();

        let mut ext = BTreeMap::new();
        // Press start_pb momentarily
        ext.insert("start_pb".into(), 1.0);
        let tr1 = rt.scan(0.01, 0.01, &ext);
        assert_eq!(tr1.io_snapshot["motor_run"], PlcValue::Bool(true));
        assert_eq!(tr1.rung_mask & 0b111, 0b001, "only rung 0 energized");

        // Release start_pb -> motor stays latched via parallel branch
        ext.insert("start_pb".into(), 0.0);
        let tr2 = rt.scan(0.02, 0.01, &ext);
        assert_eq!(tr2.io_snapshot["motor_run"], PlcValue::Bool(true));
        assert_eq!(tr2.io_snapshot["valve_open"], PlcValue::Bool(false));

        // 3rd scan reaches PT=0.03 -> rung 1 energizes valve_open
        let tr3 = rt.scan(0.03, 0.01, &ext);
        assert_eq!(tr3.io_snapshot["valve_open"], PlcValue::Bool(true));
        assert_eq!(tr3.rung_mask & 0b111, 0b011, "rungs 0 and 1 energized");

        // Trigger two rising edges on part_pe -> batch_done energizes rung 2
        ext.insert("part_pe".into(), 1.0);
        rt.scan(0.04, 0.01, &ext);
        ext.insert("part_pe".into(), 0.0);
        rt.scan(0.05, 0.01, &ext);
        ext.insert("part_pe".into(), 1.0);
        let tr6 = rt.scan(0.06, 0.01, &ext);
        assert_eq!(tr6.io_snapshot["batch_done"], PlcValue::Bool(true));
        assert_eq!(tr6.rung_mask & 0b111, 0b111);

        // Press stop_pb -> drops latch and valve
        ext.insert("stop_pb".into(), 1.0);
        let tr7 = rt.scan(0.07, 0.01, &ext);
        assert_eq!(tr7.io_snapshot["motor_run"], PlcValue::Bool(false));
        assert_eq!(tr7.io_snapshot["valve_open"], PlcValue::Bool(false));
        assert_eq!(tr7.rung_states[0], false);
    }
}
