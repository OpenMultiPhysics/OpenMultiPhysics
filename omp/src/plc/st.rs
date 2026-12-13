//! Pure-Rust IEC 61131-3 Structured Text (ST) lexer, parser, and compiler to [`ProgramIr`].
//!
//! Supported IEC 61131-3 subset:
//! - Optional `PROGRAM <name> ... END_PROGRAM` wrapper (bare statement lists also accepted).
//! - Variable & function-block declaration sections: `VAR`, `VAR_INPUT`, `VAR_OUTPUT`, `VAR_IN_OUT`,
//!   ending with `END_VAR` (scalar types `BOOL`, `INT`, `DINT`, `REAL`, `LREAL`, `TIME`, and standard
//!   FBs `TON`, `TOF`, `TP`, `CTU`, `CTD`, `CTUD`, `R_TRIG`, `F_TRIG`, `SR`, `RS`, `SafetyRelay`,
//!   `PID`, `Ramp`).
//! - Assignments (`x := expr;`) and FB member input writes (`t1.PT := T#2s;`).
//! - Function-block invocations (`t1(IN := start_pb, PT := T#500ms);`), including implicit FB type
//!   inference if an undeclared instance starts with a standard FB prefix (e.g. `TON_1(...)`).
//! - Control structures: `IF ... THEN ... ELSIF ... THEN ... ELSE ... END_IF;` and
//!   `CASE expr OF 0: ...; 1, 2: ...; ELSE ...; END_CASE;`.
//! - Operators (IEC precedence): `OR`, `XOR`, `AND` / `&`, `=`, `<>`, `<`, `<=`, `>`, `>=`,
//!   `+`, `-`, `*`, `/`, `MOD`, unary `NOT` / `-`.
//! - Literals: `TRUE`, `FALSE`, integers, floating-point numbers, IEC time literals (`T#500ms`,
//!   `T#1.5s`, `TIME#2m`, converted to seconds `REAL`).
//! - Comments: `(* ... *)` (supports nesting) and single-line `// ...`.

use crate::plc::fb::FunctionBlock;
use crate::plc::ir::{BinaryOp, Expr, FbDecl, PlcType, PlcValue, ProgramIr, Stmt, UnaryOp, VarDecl};
use std::collections::{BTreeMap, BTreeSet};

/// Structured Text parse/compile error with 1-based line and column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StError {
    pub line: usize,
    pub col: usize,
    pub msg: String,
}

impl std::fmt::Display for StError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ST syntax error at {}:{}: {}", self.line, self.col, self.msg)
    }
}

#[derive(Clone, Debug, PartialEq)]
enum TokKind {
    Ident(String),
    Int(i64),
    Real(f64),
    Bool(bool),
    Assign,    // :=
    Colon,     // :
    Semi,      // ;
    Comma,     // ,
    Dot,       // .
    LParen,    // (
    RParen,    // )
    Plus,      // +
    Minus,     // -
    Star,      // *
    Slash,     // /
    Eq,        // =
    Ne,        // <>
    Lt,        // <
    Le,        // <=
    Gt,        // >
    Ge,        // >=
    Amp,       // &
    Eof,
}

#[derive(Clone, Debug)]
struct Token {
    kind: TokKind,
    line: usize,
    col: usize,
}

fn lex(src: &str) -> Result<Vec<Token>, StError> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut out = Vec::new();

    let adv = |i: &mut usize, line: &mut usize, col: &mut usize| {
        if *i < n {
            if bytes[*i] == b'\n' {
                *line += 1;
                *col = 1;
            } else {
                *col += 1;
            }
            *i += 1;
        }
    };

    while i < n {
        let c = bytes[i];
        if c.is_ascii_whitespace() {
            adv(&mut i, &mut line, &mut col);
            continue;
        }
        // Single-line comment //
        if c == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            while i < n && bytes[i] != b'\n' {
                adv(&mut i, &mut line, &mut col);
            }
            continue;
        }
        // Block comment (* ... *) with nesting
        if c == b'(' && i + 1 < n && bytes[i + 1] == b'*' {
            let start_line = line;
            let start_col = col;
            adv(&mut i, &mut line, &mut col);
            adv(&mut i, &mut line, &mut col);
            let mut depth = 1usize;
            while i < n && depth > 0 {
                if bytes[i] == b'(' && i + 1 < n && bytes[i + 1] == b'*' {
                    depth += 1;
                    adv(&mut i, &mut line, &mut col);
                    adv(&mut i, &mut line, &mut col);
                } else if bytes[i] == b'*' && i + 1 < n && bytes[i + 1] == b')' {
                    depth -= 1;
                    adv(&mut i, &mut line, &mut col);
                    adv(&mut i, &mut line, &mut col);
                } else {
                    adv(&mut i, &mut line, &mut col);
                }
            }
            if depth > 0 {
                return Err(StError {
                    line: start_line,
                    col: start_col,
                    msg: "unterminated (* ... *) comment".into(),
                });
            }
            continue;
        }

        let start_line = line;
        let start_col = col;

        // Two-character operators
        if c == b':' && i + 1 < n && bytes[i + 1] == b'=' {
            adv(&mut i, &mut line, &mut col);
            adv(&mut i, &mut line, &mut col);
            out.push(Token { kind: TokKind::Assign, line: start_line, col: start_col });
            continue;
        }
        if c == b'<' && i + 1 < n && bytes[i + 1] == b'>' {
            adv(&mut i, &mut line, &mut col);
            adv(&mut i, &mut line, &mut col);
            out.push(Token { kind: TokKind::Ne, line: start_line, col: start_col });
            continue;
        }
        if c == b'!' && i + 1 < n && bytes[i + 1] == b'=' {
            adv(&mut i, &mut line, &mut col);
            adv(&mut i, &mut line, &mut col);
            out.push(Token { kind: TokKind::Ne, line: start_line, col: start_col });
            continue;
        }
        if c == b'<' && i + 1 < n && bytes[i + 1] == b'=' {
            adv(&mut i, &mut line, &mut col);
            adv(&mut i, &mut line, &mut col);
            out.push(Token { kind: TokKind::Le, line: start_line, col: start_col });
            continue;
        }
        if c == b'>' && i + 1 < n && bytes[i + 1] == b'=' {
            adv(&mut i, &mut line, &mut col);
            adv(&mut i, &mut line, &mut col);
            out.push(Token { kind: TokKind::Ge, line: start_line, col: start_col });
            continue;
        }

        // Single-character punctuation/operators
        let single = match c {
            b':' => Some(TokKind::Colon),
            b';' => Some(TokKind::Semi),
            b',' => Some(TokKind::Comma),
            b'.' => Some(TokKind::Dot),
            b'(' => Some(TokKind::LParen),
            b')' => Some(TokKind::RParen),
            b'+' => Some(TokKind::Plus),
            b'-' => Some(TokKind::Minus),
            b'*' => Some(TokKind::Star),
            b'/' => Some(TokKind::Slash),
            b'=' => Some(TokKind::Eq),
            b'<' => Some(TokKind::Lt),
            b'>' => Some(TokKind::Gt),
            b'&' => Some(TokKind::Amp),
            _ => None,
        };
        if let Some(kind) = single {
            adv(&mut i, &mut line, &mut col);
            out.push(Token { kind, line: start_line, col: start_col });
            continue;
        }

        // Numbers (int or float)
        if c.is_ascii_digit() {
            let s0 = i;
            let mut is_float = false;
            while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                adv(&mut i, &mut line, &mut col);
            }
            if i < n && bytes[i] == b'.' && (i + 1 < n && bytes[i + 1].is_ascii_digit()) {
                is_float = true;
                adv(&mut i, &mut line, &mut col);
                while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    adv(&mut i, &mut line, &mut col);
                }
            }
            if i < n && (bytes[i] == b'e' || bytes[i] == b'E') {
                is_float = true;
                adv(&mut i, &mut line, &mut col);
                if i < n && (bytes[i] == b'+' || bytes[i] == b'-') {
                    adv(&mut i, &mut line, &mut col);
                }
                while i < n && bytes[i].is_ascii_digit() {
                    adv(&mut i, &mut line, &mut col);
                }
            }
            let raw = src[s0..i].replace('_', "");
            let kind = if is_float {
                let v = raw.parse::<f64>().map_err(|_| StError {
                    line: start_line,
                    col: start_col,
                    msg: format!("invalid REAL literal '{raw}'"),
                })?;
                TokKind::Real(v)
            } else {
                let v = raw.parse::<i64>().map_err(|_| StError {
                    line: start_line,
                    col: start_col,
                    msg: format!("invalid INT literal '{raw}'"),
                })?;
                TokKind::Int(v)
            };
            out.push(Token { kind, line: start_line, col: start_col });
            continue;
        }

        // Identifiers, keywords, and IEC time literals T#... / TIME#...
        if c.is_ascii_alphabetic() || c == b'_' {
            let s0 = i;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                adv(&mut i, &mut line, &mut col);
            }
            let ident = &src[s0..i];
            if i < n && bytes[i] == b'#' && (ident.eq_ignore_ascii_case("T") || ident.eq_ignore_ascii_case("TIME")) {
                adv(&mut i, &mut line, &mut col); // consume '#'
                let t0 = i;
                while i < n
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_')
                {
                    adv(&mut i, &mut line, &mut col);
                }
                let t_str = &src[t0..i];
                let secs = parse_iec_time_literal(t_str).ok_or_else(|| StError {
                    line: start_line,
                    col: start_col,
                    msg: format!("invalid IEC TIME literal 'T#{t_str}'"),
                })?;
                out.push(Token { kind: TokKind::Real(secs), line: start_line, col: start_col });
                continue;
            }
            let kind = if ident.eq_ignore_ascii_case("TRUE") {
                TokKind::Bool(true)
            } else if ident.eq_ignore_ascii_case("FALSE") {
                TokKind::Bool(false)
            } else {
                TokKind::Ident(ident.to_string())
            };
            out.push(Token { kind, line: start_line, col: start_col });
            continue;
        }

        return Err(StError {
            line: start_line,
            col: start_col,
            msg: format!("unexpected character '{}'", c as char),
        });
    }

    out.push(Token { kind: TokKind::Eof, line, col });
    Ok(out)
}

/// Parses IEC 61131-3 duration suffixes (`ms`, `s`, `m`, `h`, compound like `1m30s` or `500ms`) into seconds.
pub fn parse_iec_time_literal(raw: &str) -> Option<f64> {
    let s = raw.replace('_', "").to_ascii_lowercase();
    if s.is_empty() {
        return None;
    }
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut total = 0.0;
    let mut parsed_any = false;
    while i < bytes.len() {
        let n0 = i;
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
            i += 1;
        }
        if i == n0 {
            return None;
        }
        let val: f64 = s[n0..i].parse().ok()?;
        let u0 = i;
        while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        let mult = match &s[u0..i] {
            "ms" => 1e-3,
            "us" => 1e-6,
            "s" | "" => 1.0,
            "m" => 60.0,
            "h" => 3600.0,
            _ => return None,
        };
        total += val * mult;
        parsed_any = true;
    }
    parsed_any.then_some(total)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    fb_decls: BTreeMap<String, String>,
    var_decls: Vec<VarDecl>,
    declared_vars: BTreeSet<String>,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            fb_decls: BTreeMap::new(),
            var_decls: Vec::new(),
            declared_vars: BTreeSet::new(),
        }
    }

    fn peek(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or_else(|| self.tokens.last().unwrap())
    }

    fn peek_at(&self, offset: usize) -> Option<&Token> {
        self.tokens.get(self.pos + offset)
    }

    fn next(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn is_kw(&self, kw: &str) -> bool {
        matches!(&self.peek().kind, TokKind::Ident(s) if s.eq_ignore_ascii_case(kw))
    }

    fn eat_kw(&mut self, kw: &str) -> bool {
        if self.is_kw(kw) {
            self.next();
            true
        } else {
            false
        }
    }

    fn expect_kw(&mut self, kw: &str) -> Result<(), StError> {
        if self.eat_kw(kw) {
            Ok(())
        } else {
            let t = self.peek();
            Err(StError {
                line: t.line,
                col: t.col,
                msg: format!("expected keyword '{kw}', found {:?}", t.kind),
            })
        }
    }

    fn expect_tok(&mut self, expected: &TokKind) -> Result<(), StError> {
        if &self.peek().kind == expected {
            self.next();
            Ok(())
        } else {
            let t = self.peek();
            Err(StError {
                line: t.line,
                col: t.col,
                msg: format!("expected {expected:?}, found {:?}", t.kind),
            })
        }
    }

    fn expect_ident(&mut self) -> Result<String, StError> {
        let t = self.next();
        match t.kind {
            TokKind::Ident(s) => Ok(s),
            other => Err(StError {
                line: t.line,
                col: t.col,
                msg: format!("expected identifier, found {other:?}"),
            }),
        }
    }

    fn parse_program(&mut self) -> Result<ProgramIr, StError> {
        let mut prog_name = "Main".to_string();
        let has_program_kw = self.eat_kw("PROGRAM");
        if has_program_kw {
            prog_name = self.expect_ident()?;
        }

        // Parse zero or more VAR / VAR_INPUT / VAR_OUTPUT / VAR_IN_OUT sections
        while self.is_kw("VAR")
            || self.is_kw("VAR_INPUT")
            || self.is_kw("VAR_OUTPUT")
            || self.is_kw("VAR_IN_OUT")
            || self.is_kw("VAR_TEMP")
        {
            self.next();
            while !self.is_kw("END_VAR") && self.peek().kind != TokKind::Eof {
                self.parse_var_decl()?;
            }
            self.expect_kw("END_VAR")?;
        }

        let stmts = self.parse_stmt_list(&["END_PROGRAM"])?;
        if has_program_kw {
            self.expect_kw("END_PROGRAM")?;
        }

        let fb_decls = self
            .fb_decls
            .iter()
            .map(|(instance, kind)| FbDecl {
                instance: instance.clone(),
                kind: kind.clone(),
            })
            .collect();

        Ok(ProgramIr {
            name: prog_name,
            var_decls: self.var_decls.clone(),
            fb_decls,
            stmts,
            rung_labels: Vec::new(),
            sfc_step_names: BTreeMap::new(),
        })
    }

    fn parse_var_decl(&mut self) -> Result<(), StError> {
        let mut names = vec![self.expect_ident()?];
        while self.peek().kind == TokKind::Comma {
            self.next();
            names.push(self.expect_ident()?);
        }
        self.expect_tok(&TokKind::Colon)?;
        let ty_name = self.expect_ident()?;
        let init_val = if self.peek().kind == TokKind::Assign {
            self.next();
            Some(self.parse_const_value()?)
        } else {
            None
        };
        if self.peek().kind == TokKind::Semi {
            self.next();
        }
        match ty_name.to_ascii_uppercase().as_str() {
            "BOOL" => {
                for n in names {
                    let initial = init_val.unwrap_or(PlcValue::Bool(false)).coerce(PlcType::Bool);
                    if self.declared_vars.insert(n.clone()) {
                        self.var_decls.push(VarDecl { name: n, data_type: PlcType::Bool, initial });
                    }
                }
            }
            "INT" | "DINT" | "SINT" | "UINT" | "UDINT" | "WORD" | "DWORD" => {
                for n in names {
                    let initial = init_val.unwrap_or(PlcValue::Int(0)).coerce(PlcType::Int);
                    if self.declared_vars.insert(n.clone()) {
                        self.var_decls.push(VarDecl { name: n, data_type: PlcType::Int, initial });
                    }
                }
            }
            "REAL" | "LREAL" | "TIME" => {
                for n in names {
                    let initial = init_val.unwrap_or(PlcValue::Real(0.0)).coerce(PlcType::Real);
                    if self.declared_vars.insert(n.clone()) {
                        self.var_decls.push(VarDecl { name: n, data_type: PlcType::Real, initial });
                    }
                }
            }
            fb_kind => {
                if FunctionBlock::from_kind(fb_kind).is_err() {
                    let t = self.peek();
                    return Err(StError {
                        line: t.line,
                        col: t.col,
                        msg: format!("unknown variable or function-block type '{ty_name}'"),
                    });
                }
                for n in names {
                    self.fb_decls.insert(n, ty_name.clone());
                }
            }
        }
        Ok(())
    }

    fn parse_const_value(&mut self) -> Result<PlcValue, StError> {
        let neg = if self.peek().kind == TokKind::Minus {
            self.next();
            true
        } else {
            false
        };
        let t = self.next();
        match t.kind {
            TokKind::Bool(b) => Ok(PlcValue::Bool(if neg { !b } else { b })),
            TokKind::Int(i) => Ok(PlcValue::Int(if neg { -i } else { i })),
            TokKind::Real(r) => Ok(PlcValue::Real(if neg { -r } else { r })),
            other => Err(StError {
                line: t.line,
                col: t.col,
                msg: format!("expected constant initializer, found {other:?}"),
            }),
        }
    }

    fn parse_stmt_list(&mut self, stop_kws: &[&str]) -> Result<Vec<Stmt>, StError> {
        let mut stmts = Vec::new();
        while self.peek().kind != TokKind::Eof {
            if stop_kws.iter().any(|kw| self.is_kw(kw)) {
                break;
            }
            if self.peek().kind == TokKind::Semi {
                self.next();
                continue;
            }
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, StError> {
        if self.is_kw("IF") {
            return self.parse_if();
        }
        if self.is_kw("CASE") {
            return self.parse_case();
        }
        let t0 = self.peek().clone();
        let ident = self.expect_ident()?;
        match self.peek().kind {
            TokKind::Assign => {
                self.next();
                let expr = self.parse_expr()?;
                if self.peek().kind == TokKind::Semi {
                    self.next();
                }
                Ok(Stmt::Assign { target: ident, expr })
            }
            TokKind::Dot => {
                self.next();
                let field = self.expect_ident()?;
                self.expect_tok(&TokKind::Assign)?;
                let expr = self.parse_expr()?;
                if self.peek().kind == TokKind::Semi {
                    self.next();
                }
                Ok(Stmt::SetFbInput { instance: ident, field, expr })
            }
            TokKind::LParen => {
                self.next();
                let mut inputs = Vec::new();
                if self.peek().kind != TokKind::RParen {
                    loop {
                        let pin = self.expect_ident()?;
                        self.expect_tok(&TokKind::Assign)?;
                        let val = self.parse_expr()?;
                        inputs.push((pin, val));
                        if self.peek().kind == TokKind::Comma {
                            self.next();
                        } else {
                            break;
                        }
                    }
                }
                self.expect_tok(&TokKind::RParen)?;
                if self.peek().kind == TokKind::Semi {
                    self.next();
                }
                let kind = self
                    .fb_decls
                    .get(&ident)
                    .cloned()
                    .or_else(|| infer_fb_kind(&ident));
                if let Some(ref k) = kind {
                    self.fb_decls.entry(ident.clone()).or_insert_with(|| k.clone());
                } else {
                    return Err(StError {
                        line: t0.line,
                        col: t0.col,
                        msg: format!(
                            "undeclared function block '{ident}': declare in VAR section (e.g. '{ident} : TON;')"
                        ),
                    });
                }
                Ok(Stmt::CallFb { instance: ident, kind, inputs })
            }
            ref other => Err(StError {
                line: t0.line,
                col: t0.col,
                msg: format!("expected ':=', '.', or '(' after '{ident}', found {other:?}"),
            }),
        }
    }

    fn parse_if(&mut self) -> Result<Stmt, StError> {
        self.expect_kw("IF")?;
        let cond = self.parse_expr()?;
        self.expect_kw("THEN")?;
        let body = self.parse_stmt_list(&["ELSIF", "ELSE", "END_IF"])?;
        let mut branches = vec![(cond, body)];
        while self.eat_kw("ELSIF") {
            let c = self.parse_expr()?;
            self.expect_kw("THEN")?;
            let b = self.parse_stmt_list(&["ELSIF", "ELSE", "END_IF"])?;
            branches.push((c, b));
        }
        let else_body = if self.eat_kw("ELSE") {
            self.parse_stmt_list(&["END_IF"])?
        } else {
            Vec::new()
        };
        self.expect_kw("END_IF")?;
        if self.peek().kind == TokKind::Semi {
            self.next();
        }
        Ok(Stmt::If { branches, else_body })
    }

    fn parse_case(&mut self) -> Result<Stmt, StError> {
        self.expect_kw("CASE")?;
        let selector = self.parse_expr()?;
        self.expect_kw("OF")?;
        let mut arms = Vec::new();
        let mut else_body = Vec::new();
        while self.peek().kind != TokKind::Eof && !self.is_kw("END_CASE") {
            if self.eat_kw("ELSE") {
                else_body = self.parse_stmt_list(&["END_CASE"])?;
                break;
            }
            let mut labels = vec![self.parse_case_label()?];
            while self.peek().kind == TokKind::Comma {
                self.next();
                labels.push(self.parse_case_label()?);
            }
            self.expect_tok(&TokKind::Colon)?;
            let mut body = Vec::new();
            while self.peek().kind != TokKind::Eof
                && !self.is_kw("END_CASE")
                && !self.is_kw("ELSE")
                && !self.is_case_arm_start()
            {
                if self.peek().kind == TokKind::Semi {
                    self.next();
                    continue;
                }
                body.push(self.parse_stmt()?);
            }
            arms.push((labels, body));
        }
        self.expect_kw("END_CASE")?;
        if self.peek().kind == TokKind::Semi {
            self.next();
        }
        Ok(Stmt::Case { selector, arms, else_body })
    }

    fn parse_case_label(&mut self) -> Result<i64, StError> {
        let neg = if self.peek().kind == TokKind::Minus {
            self.next();
            true
        } else {
            false
        };
        let t = self.next();
        match t.kind {
            TokKind::Int(i) => Ok(if neg { -i } else { i }),
            other => Err(StError {
                line: t.line,
                col: t.col,
                msg: format!("expected integer CASE label, found {other:?}"),
            }),
        }
    }

    fn is_case_arm_start(&self) -> bool {
        let mut k = 0usize;
        if matches!(self.peek_at(k).map(|t| &t.kind), Some(TokKind::Minus)) {
            k += 1;
        }
        if !matches!(self.peek_at(k).map(|t| &t.kind), Some(TokKind::Int(_))) {
            return false;
        }
        k += 1;
        loop {
            match self.peek_at(k).map(|t| &t.kind) {
                Some(TokKind::Colon) => return true,
                Some(TokKind::Comma) => {
                    k += 1;
                    if matches!(self.peek_at(k).map(|t| &t.kind), Some(TokKind::Minus)) {
                        k += 1;
                    }
                    if !matches!(self.peek_at(k).map(|t| &t.kind), Some(TokKind::Int(_))) {
                        return false;
                    }
                    k += 1;
                }
                _ => return false,
            }
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, StError> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, StError> {
        let mut lhs = self.parse_xor()?;
        while self.eat_kw("OR") {
            let rhs = self.parse_xor()?;
            lhs = Expr::Binary { op: BinaryOp::Or, lhs: Box::new(lhs), rhs: Box::new(rhs) };
        }
        Ok(lhs)
    }

    fn parse_xor(&mut self) -> Result<Expr, StError> {
        let mut lhs = self.parse_and()?;
        while self.eat_kw("XOR") {
            let rhs = self.parse_and()?;
            lhs = Expr::Binary { op: BinaryOp::Xor, lhs: Box::new(lhs), rhs: Box::new(rhs) };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, StError> {
        let mut lhs = self.parse_cmp()?;
        while self.eat_kw("AND") || {
            if self.peek().kind == TokKind::Amp {
                self.next();
                true
            } else {
                false
            }
        } {
            let rhs = self.parse_cmp()?;
            lhs = Expr::Binary { op: BinaryOp::And, lhs: Box::new(lhs), rhs: Box::new(rhs) };
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr, StError> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek().kind {
                TokKind::Eq => BinaryOp::Eq,
                TokKind::Ne => BinaryOp::Ne,
                TokKind::Lt => BinaryOp::Lt,
                TokKind::Le => BinaryOp::Le,
                TokKind::Gt => BinaryOp::Gt,
                TokKind::Ge => BinaryOp::Ge,
                _ => break,
            };
            self.next();
            let rhs = self.parse_add()?;
            lhs = Expr::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs) };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, StError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek().kind {
                TokKind::Plus => BinaryOp::Add,
                TokKind::Minus => BinaryOp::Sub,
                _ => break,
            };
            self.next();
            let rhs = self.parse_mul()?;
            lhs = Expr::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs) };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, StError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = if self.peek().kind == TokKind::Star {
                self.next();
                BinaryOp::Mul
            } else if self.peek().kind == TokKind::Slash {
                self.next();
                BinaryOp::Div
            } else if self.eat_kw("MOD") {
                BinaryOp::Mod
            } else {
                break;
            };
            let rhs = self.parse_unary()?;
            lhs = Expr::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs) };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, StError> {
        if self.eat_kw("NOT") {
            let e = self.parse_unary()?;
            return Ok(Expr::Unary { op: UnaryOp::Not, expr: Box::new(e) });
        }
        if self.peek().kind == TokKind::Minus {
            self.next();
            let e = self.parse_unary()?;
            return Ok(Expr::Unary { op: UnaryOp::Neg, expr: Box::new(e) });
        }
        if self.peek().kind == TokKind::Plus {
            self.next();
            return self.parse_unary();
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<Expr, StError> {
        let t = self.next();
        match t.kind {
            TokKind::Bool(b) => Ok(Expr::Lit(PlcValue::Bool(b))),
            TokKind::Int(i) => Ok(Expr::Lit(PlcValue::Int(i))),
            TokKind::Real(r) => Ok(Expr::Lit(PlcValue::Real(r))),
            TokKind::LParen => {
                let e = self.parse_expr()?;
                self.expect_tok(&TokKind::RParen)?;
                Ok(e)
            }
            TokKind::Ident(name) => {
                if self.peek().kind == TokKind::Dot {
                    self.next();
                    let field = self.expect_ident()?;
                    Ok(Expr::FbField { instance: name, field })
                } else if self.peek().kind == TokKind::LParen {
                    self.next();
                    let mut args = Vec::new();
                    if self.peek().kind != TokKind::RParen {
                        loop {
                            args.push(self.parse_expr()?);
                            if self.peek().kind == TokKind::Comma {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect_tok(&TokKind::RParen)?;
                    Ok(Expr::FuncCall { name, args })
                } else {
                    Ok(Expr::Var(name))
                }
            }
            other => Err(StError {
                line: t.line,
                col: t.col,
                msg: format!("unexpected token {other:?} in expression"),
            }),
        }
    }
}

fn infer_fb_kind(instance: &str) -> Option<String> {
    let up = instance.to_ascii_uppercase();
    for k in [
        "SAFETYRELAY",
        "SAFETY_RELAY",
        "SF_ESTOP",
        "R_TRIG",
        "F_TRIG",
        "CTUD",
        "CTU",
        "CTD",
        "TON",
        "TOF",
        "TP",
        "SR",
        "RS",
        "PID",
        "RAMP",
    ] {
        if up == k || up.starts_with(&format!("{k}_")) {
            return Some(k.to_string());
        }
    }
    None
}

/// Compile IEC 61131-3 Structured Text source into [`ProgramIr`].
pub fn compile_st(src: &str) -> Result<ProgramIr, StError> {
    let tokens = lex(src)?;
    let mut parser = Parser::new(tokens);
    parser.parse_program()
}

/// Parse a standalone Structured Text expression (used by SFC transition guards and Ladder MOV boxes).
pub fn parse_st_expr(src: &str) -> Result<Expr, StError> {
    let tokens = lex(src)?;
    let mut parser = Parser::new(tokens);
    let expr = parser.parse_expr()?;
    if parser.peek().kind != TokKind::Eof {
        let t = parser.peek();
        return Err(StError {
            line: t.line,
            col: t.col,
            msg: format!("unexpected trailing token {:?} in expression", t.kind),
        });
    }
    Ok(expr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plc::ir::{IoBinding, IoDir, PlcRuntime};

    #[test]
    fn st_compiles_and_executes_if_case_and_ton() {
        let src = r#"
        (* Conveyor zone control with TON dwell and CASE speed selector *)
        PROGRAM ZoneCtrl
        VAR
            dwell : TON;
            mode : INT := 1;
            speed_cmd : REAL := 0.0;
            latch : BOOL := FALSE;
        END_VAR
        IF start_pb AND NOT stop_pb THEN
            latch := TRUE;
        ELSIF stop_pb THEN
            latch := FALSE;
        END_IF;
        dwell(IN := latch, PT := T#50ms);
        CASE mode OF
            0: speed_cmd := 0.0;
            1, 2:
                IF dwell.Q THEN
                    speed_cmd := LIMIT(0.0, 1.5 * 2.0, 2.5);
                ELSE
                    speed_cmd := 0.5;
                END_IF;
            ELSE
                speed_cmd := 0.0;
        END_CASE;
        END_PROGRAM
        "#;
        let ir = compile_st(src).expect("valid ST");
        let bindings = vec![
            IoBinding {
                tag: "start_pb".into(),
                dir: IoDir::Di,
                data_type: PlcType::Bool,
                unit: "-".into(),
                default_val: 0.0,
                description: String::new(),
                target_component: String::new(),
                target_channel: String::new(),
                scale: 1.0,
                offset: 0.0,
                threshold: 0.5,
            },
            IoBinding {
                tag: "stop_pb".into(),
                dir: IoDir::Di,
                data_type: PlcType::Bool,
                unit: "-".into(),
                default_val: 0.0,
                description: String::new(),
                target_component: String::new(),
                target_channel: String::new(),
                scale: 1.0,
                offset: 0.0,
                threshold: 0.5,
            },
            IoBinding {
                tag: "speed_cmd".into(),
                dir: IoDir::Ao,
                data_type: PlcType::Real,
                unit: "m/s".into(),
                default_val: 0.0,
                description: String::new(),
                target_component: String::new(),
                target_channel: String::new(),
                scale: 1.0,
                offset: 0.0,
                threshold: 0.5,
            },
        ];
        let mut rt = PlcRuntime::new(ir, bindings, vec![], 0.01, 0.05, false).unwrap();

        let mut ext = BTreeMap::new();
        ext.insert("start_pb".into(), 1.0);
        ext.insert("stop_pb".into(), 0.0);

        // Scans 1..4: dwell.ET = 0.01..0.04 < 0.05 -> speed_cmd = 0.5
        for k in 1..=4 {
            let tr = rt.scan(k as f64 * 0.01, 0.01, &ext);
            assert_eq!(tr.io_snapshot["speed_cmd"], PlcValue::Real(0.5));
        }
        // Scan 5: dwell.ET = 0.05 -> dwell.Q = true -> LIMIT(0, 3.0, 2.5) = 2.5
        let tr5 = rt.scan(0.05, 0.01, &ext);
        assert_eq!(tr5.io_snapshot["speed_cmd"], PlcValue::Real(2.5));
    }

    #[test]
    fn st_reports_syntax_error_line_and_col() {
        let err = compile_st("x := 1 + ;").unwrap_err();
        assert_eq!(err.line, 1);
        assert!(err.msg.contains("unexpected token"));
    }
}
