//! Pure-Rust ASCII `.usda` OpenUSD `UsdPhysics` importer (zero C++ OpenUSD SDK dependency).
//!
//! Parses ASCII `.usda` layers (`#usda 1.0`) via a recursive-descent tokenizer and AST parser and
//! converts `UsdPhysics` scenes into an OpenMultiPhysics [`crate::model::Project`].
//!
//! # Supported OpenUSD `UsdPhysics` schema
//!
//! * Stage metadata: `upAxis` (`"Z"`, `"Y"`, `"X"`), `metersPerUnit` (default `1.0` when omitted),
//!   `kilogramsPerUnit` (default `1.0`), `defaultPrim`, `doc`, `customLayerData`.
//! * `PhysicsScene`: `physics:gravityDirection`, `physics:gravityMagnitude` -> `project.study.gravity`.
//! * Rigid bodies: `PhysicsRigidBodyAPI` (`physics:rigidBodyEnabled`, `physics:kinematicEnabled`,
//!   `physics:velocity`, `physics:angularVelocity` [deg/s -> rad/s]), `PhysicsMassAPI`
//!   (`physics:mass`, `physics:density`, `physics:diagonalInertia`, `physics:centerOfMass`,
//!   `physics:principalAxes`).
//! * Colliders: `PhysicsCollisionAPI` and `PhysicsMaterialAPI` (direct or via
//!   `rel material:binding:physics`) on `Cube`, `Sphere`, `Cylinder`, `Capsule`, and `Mesh`
//!   (bounding-box fallback).
//! * Joints: `PhysicsRevoluteJoint`, `PhysicsPrismaticJoint`, `PhysicsSphericalJoint`,
//!   `PhysicsFixedJoint`, `PhysicsDistanceJoint` (`physics:body0`/`body1`,
//!   `physics:localPos0`/`1`, `physics:localRot0`/`1`, `physics:axis`, `physics:lowerLimit`/
//!   `upperLimit`, `physics:minDistance`/`maxDistance`), plus `PhysicsDriveAPI:angular` and
//!   `PhysicsDriveAPI:linear` (`stiffness`, `damping`, `targetPosition`, `targetVelocity`,
//!   `maxForce`) mapped to OMP `motor_rot` and `motor_lin`.
//!
//! # Coordinate-frame and unit conversions
//!
//! OpenMultiPhysics uses right-handed Z-up SI coordinates (`m`, `kg`, `s`, `rad`).
//! * When `upAxis = "Y"`, all world vectors and orientations are rotated by `q_y2z = +90°` about
//!   `+X` (`(x, y, z)_Y -> (x, -z, y)_Z`, right-handed `det = +1`), so `+Y` maps to `+Z` up and
//!   Y-down gravity `(0, -g, 0)` maps to `(0, 0, -g)`. Local body frames, local joint offsets,
//!   and principal inertias remain rigidly attached to each body.
//! * When `upAxis = "X"`, world vectors and orientations are rotated by `-90°` about `+Y`
//!   (`(x, y, z)_X -> (-z, y, x)_Z`, `+X` maps to `+Z` up).
//! * Lengths scale by `s = metersPerUnit`, masses by `m = kilogramsPerUnit`, inertias by
//!   `m * s²`, and densities by `m / s³`.
//! * Per the OpenUSD `UsdPhysics` specification, `physics:angularVelocity` [deg/s], revolute
//!   `physics:lowerLimit`/`upperLimit` [deg], and `PhysicsDriveAPI:angular` targets [deg, deg/s]
//!   are converted to radians / rad/s.
//! * Symmetric body inertia tensor is reconstructed from `diagonalInertia` `I_p` and
//!   `principalAxes` quaternion `q_p` as `J = R(q_p) diag(I_p) R(q_p)^T`.

use crate::assemble::{euler_quat, qmul, qrot, quat_euler};
use crate::geom::convert::{box3d, cylinder, sphere};
use crate::geom::{BoolOpOrMod, GeomDim, GeomFeature, GeomOp, GeometryAsset, ParamNum, v3_num};
use crate::model::{FnSpec, Project, Value};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::FRAC_1_SQRT_2;
use std::path::Path;

// --------------------------------------------------------------------------- AST

/// Parsed value in an ASCII `.usda` layer.
#[derive(Clone, Debug, PartialEq)]
pub enum UsdValue {
    Bool(bool),
    Num(f64),
    Str(String),
    Asset(String),
    Path(String),
    Tuple(Vec<UsdValue>),
    Array(Vec<UsdValue>),
    Dict(BTreeMap<String, UsdValue>),
    NoneVal,
}

impl UsdValue {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            UsdValue::Num(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            UsdValue::Bool(b) => Some(*b),
            UsdValue::Num(v) => Some(*v != 0.0),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            UsdValue::Str(s) | UsdValue::Asset(s) | UsdValue::Path(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_vec3(&self) -> Option<[f64; 3]> {
        match self {
            UsdValue::Tuple(v) if v.len() == 3 => Some([v[0].as_f64()?, v[1].as_f64()?, v[2].as_f64()?]),
            _ => None,
        }
    }

    pub fn as_quat(&self) -> Option<[f64; 4]> {
        match self {
            UsdValue::Tuple(v) if v.len() == 4 => Some([v[0].as_f64()?, v[1].as_f64()?, v[2].as_f64()?, v[3].as_f64()?]),
            _ => None,
        }
    }

    pub fn as_mat4(&self) -> Option<[[f64; 4]; 4]> {
        let UsdValue::Tuple(rows) = self else { return None };
        if rows.len() != 4 {
            return None;
        }
        let mut m = [[0.0; 4]; 4];
        for (i, r) in rows.iter().enumerate() {
            let UsdValue::Tuple(cols) = r else { return None };
            if cols.len() != 4 {
                return None;
            }
            for (j, c) in cols.iter().enumerate() {
                m[i][j] = c.as_f64()?;
            }
        }
        Some(m)
    }

    pub fn as_path(&self) -> Option<&str> {
        match self {
            UsdValue::Path(p) => Some(p.as_str()),
            UsdValue::Array(items) => items.first().and_then(UsdValue::as_path),
            _ => None,
        }
    }

    pub fn as_str_array(&self) -> Vec<String> {
        match self {
            UsdValue::Array(items) => items.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
            UsdValue::Str(s) => vec![s.clone()],
            _ => Vec::new(),
        }
    }
}

/// Parsed attribute or relationship on a [`UsdPrim`].
#[derive(Clone, Debug)]
pub struct UsdAttr {
    pub type_name: String,
    pub is_rel: bool,
    pub value: Option<UsdValue>,
    pub metadata: BTreeMap<String, UsdValue>,
}

/// Parsed prim (`def`, `over`, or `class`) in a [`UsdStage`].
#[derive(Clone, Debug)]
pub struct UsdPrim {
    pub specifier: String,
    pub type_name: String,
    pub name: String,
    pub path: String,
    pub api_schemas: Vec<String>,
    pub metadata: BTreeMap<String, UsdValue>,
    pub attrs: BTreeMap<String, UsdAttr>,
    pub children: Vec<UsdPrim>,
}

impl UsdPrim {
    pub fn has_api(&self, name: &str) -> bool {
        self.api_schemas.iter().any(|s| s == name)
    }

    pub fn attr_val(&self, name: &str) -> Option<&UsdValue> {
        self.attrs.get(name).and_then(|a| a.value.as_ref())
    }

    pub fn custom_data(&self, key: &str) -> Option<&UsdValue> {
        match self.metadata.get("customData") {
            Some(UsdValue::Dict(d)) => d.get(key),
            _ => None,
        }
    }
}

/// Parsed ASCII `.usda` stage root.
#[derive(Clone, Debug)]
pub struct UsdStage {
    pub up_axis: String,
    pub meters_per_unit: f64,
    pub kilograms_per_unit: f64,
    pub default_prim: Option<String>,
    pub doc: Option<String>,
    pub metadata: BTreeMap<String, UsdValue>,
    pub prims: Vec<UsdPrim>,
}

// --------------------------------------------------------------------------- Tokenizer

#[derive(Clone, Debug, PartialEq)]
enum TokKind<'a> {
    Ident(&'a str),
    Str(Cow<'a, str>),
    Asset(&'a str),
    Path(&'a str),
    Num(f64),
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Eq,
    Comma,
    Semi,
    Colon,
}

#[derive(Clone, Debug)]
struct Token<'a> {
    kind: TokKind<'a>,
    line: usize,
}

fn tokenize<'a>(src: &'a str) -> Result<Vec<Token<'a>>, String> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut out = Vec::with_capacity(len / 6 + 16);

    while i < len {
        let b = bytes[i];
        // Whitespace
        if b.is_ascii_whitespace() {
            if b == b'\n' {
                line += 1;
            }
            i += 1;
            continue;
        }
        // Line comment `# ...`
        if b == b'#' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // C-style `//` comment (occasionally seen in hand-edited usda)
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let tok_line = line;
        match b {
            b'(' => {
                out.push(Token { kind: TokKind::LParen, line: tok_line });
                i += 1;
            }
            b')' => {
                out.push(Token { kind: TokKind::RParen, line: tok_line });
                i += 1;
            }
            b'{' => {
                out.push(Token { kind: TokKind::LBrace, line: tok_line });
                i += 1;
            }
            b'}' => {
                out.push(Token { kind: TokKind::RBrace, line: tok_line });
                i += 1;
            }
            b'[' => {
                out.push(Token { kind: TokKind::LBracket, line: tok_line });
                i += 1;
            }
            b']' => {
                out.push(Token { kind: TokKind::RBracket, line: tok_line });
                i += 1;
            }
            b'=' => {
                out.push(Token { kind: TokKind::Eq, line: tok_line });
                i += 1;
            }
            b',' => {
                out.push(Token { kind: TokKind::Comma, line: tok_line });
                i += 1;
            }
            b';' => {
                out.push(Token { kind: TokKind::Semi, line: tok_line });
                i += 1;
            }
            b'<' => {
                i += 1;
                let start = i;
                while i < len && bytes[i] != b'>' {
                    if bytes[i] == b'\n' {
                        return Err(format!("line {tok_line}: unterminated path literal '<...'"));
                    }
                    i += 1;
                }
                if i >= len {
                    return Err(format!("line {tok_line}: unterminated path literal '<...'"));
                }
                let p = src[start..i].trim();
                i += 1;
                out.push(Token { kind: TokKind::Path(p), line: tok_line });
            }
            b'@' => {
                let triple = i + 2 < len && bytes[i + 1] == b'@' && bytes[i + 2] == b'@';
                i += if triple { 3 } else { 1 };
                let start = i;
                if triple {
                    while i + 2 < len && !(bytes[i] == b'@' && bytes[i + 1] == b'@' && bytes[i + 2] == b'@') {
                        if bytes[i] == b'\n' {
                            line += 1;
                        }
                        i += 1;
                    }
                    if i + 2 >= len {
                        return Err(format!("line {tok_line}: unterminated triple asset path '@@@'"));
                    }
                    let a = &src[start..i];
                    i += 3;
                    out.push(Token { kind: TokKind::Asset(a), line: tok_line });
                } else {
                    while i < len && bytes[i] != b'@' {
                        if bytes[i] == b'\n' {
                            return Err(format!("line {tok_line}: unterminated asset path '@'"));
                        }
                        i += 1;
                    }
                    if i >= len {
                        return Err(format!("line {tok_line}: unterminated asset path '@'"));
                    }
                    let a = &src[start..i];
                    i += 1;
                    out.push(Token { kind: TokKind::Asset(a), line: tok_line });
                }
            }
            b'"' | b'\'' => {
                let q = b;
                let triple = i + 2 < len && bytes[i + 1] == q && bytes[i + 2] == q;
                i += if triple { 3 } else { 1 };
                let content_start = i;
                let mut owned: Option<String> = None;
                let mut closed = false;
                let mut content_end = i;
                while i < len {
                    if triple && i + 2 < len && bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q {
                        content_end = i;
                        i += 3;
                        closed = true;
                        break;
                    }
                    if !triple && bytes[i] == q {
                        content_end = i;
                        i += 1;
                        closed = true;
                        break;
                    }
                    if bytes[i] == b'\\' && i + 1 < len {
                        let s = owned.get_or_insert_with(|| src[content_start..i].to_string());
                        i += 1;
                        match bytes[i] {
                            b'n' => s.push('\n'),
                            b'r' => s.push('\r'),
                            b't' => s.push('\t'),
                            b'\\' => s.push('\\'),
                            b'"' => s.push('"'),
                            b'\'' => s.push('\''),
                            other => s.push(other as char),
                        }
                        i += 1;
                    } else if bytes[i] < 0x80 {
                        if bytes[i] == b'\n' {
                            line += 1;
                        }
                        if let Some(s) = owned.as_mut() {
                            s.push(bytes[i] as char);
                        }
                        i += 1;
                    } else {
                        let ch = src[i..].chars().next().unwrap();
                        if let Some(s) = owned.as_mut() {
                            s.push(ch);
                        }
                        i += ch.len_utf8();
                    }
                }
                if !closed {
                    return Err(format!("line {tok_line}: unterminated string literal"));
                }
                let cow = match owned {
                    Some(s) => Cow::Owned(s),
                    None => Cow::Borrowed(&src[content_start..content_end]),
                };
                out.push(Token { kind: TokKind::Str(cow), line: tok_line });
            }
            // Signed or unsigned number, or `-inf` / `+inf`
            b'0'..=b'9'
            | b'-'
            | b'+'
            | b'.'
                if is_number_start(bytes, i) =>
            {
                // Handle `-inf` / `+inf`
                if (b == b'-' || b == b'+') && i + 3 < len && &bytes[i + 1..i + 4] == b"inf" {
                    let after_ok = i + 4 >= len || !(bytes[i + 4].is_ascii_alphanumeric() || bytes[i + 4] == b'_');
                    if after_ok {
                        let v = if b == b'-' { f64::NEG_INFINITY } else { f64::INFINITY };
                        out.push(Token { kind: TokKind::Num(v), line: tok_line });
                        i += 4;
                        continue;
                    }
                }
                let start = i;
                if bytes[i] == b'-' || bytes[i] == b'+' {
                    i += 1;
                }
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < len && bytes[i] == b'.' {
                    i += 1;
                    while i < len && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
                    i += 1;
                    if i < len && (bytes[i] == b'-' || bytes[i] == b'+') {
                        i += 1;
                    }
                    while i < len && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let slice = &src[start..i];
                let v: f64 = slice.parse().map_err(|_| format!("line {tok_line}: invalid number '{slice}'"))?;
                out.push(Token { kind: TokKind::Num(v), line: tok_line });
            }
            b':' => {
                out.push(Token { kind: TokKind::Colon, line: tok_line });
                i += 1;
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' | b'!' => {
                let start = i;
                i += 1;
                while i < len {
                    let c = bytes[i];
                    if c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'!') {
                        i += 1;
                    } else if c == b':' {
                        // A trailing `:` followed by whitespace/value is a dict key-value separator (e.g. `0: (1,2,3)`),
                        // whereas `a:b` is a namespaced USD identifier (`physics:mass`, `drive:angular:physics:stiffness`).
                        if i + 1 < len && (bytes[i + 1].is_ascii_alphanumeric() || bytes[i + 1] == b'_') {
                            i += 1;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                out.push(Token { kind: TokKind::Ident(&src[start..i]), line: tok_line });
            }
            _ => {
                return Err(format!("line {tok_line}: unexpected character '{}'", b as char));
            }
        }
    }
    Ok(out)
}

fn is_number_start(bytes: &[u8], i: usize) -> bool {
    let len = bytes.len();
    let b = bytes[i];
    if b.is_ascii_digit() {
        return true;
    }
    if b == b'.' {
        return i + 1 < len && bytes[i + 1].is_ascii_digit();
    }
    if b == b'-' || b == b'+' {
        if i + 1 >= len {
            return false;
        }
        let next = bytes[i + 1];
        if next.is_ascii_digit() {
            return true;
        }
        if next == b'.' && i + 2 < len && bytes[i + 2].is_ascii_digit() {
            return true;
        }
        if i + 3 < len && &bytes[i + 1..i + 4] == b"inf" {
            return i + 4 >= len || !(bytes[i + 4].is_ascii_alphanumeric() || bytes[i + 4] == b'_');
        }
    }
    false
}

// --------------------------------------------------------------------------- Recursive-descent Parser

fn take_cow(cow: &mut Cow<'_, str>) -> String {
    match cow {
        Cow::Borrowed(s) => (*s).to_string(),
        Cow::Owned(s) => std::mem::take(s),
    }
}

struct Parser<'a> {
    toks: Vec<Token<'a>>,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(toks: Vec<Token<'a>>) -> Self {
        Self { toks, pos: 0 }
    }

    fn peek(&self) -> Option<&Token<'a>> {
        self.toks.get(self.pos)
    }

    fn peek_n(&self, n: usize) -> Option<&Token<'a>> {
        self.toks.get(self.pos + n)
    }

    fn peek_ident(&self) -> Option<&'a str> {
        match self.peek() {
            Some(Token { kind: TokKind::Ident(s), .. }) => Some(*s),
            _ => None,
        }
    }

    fn next(&mut self) -> Option<&Token<'a>> {
        let t = self.toks.get(self.pos);
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn next_ident(&mut self) -> Option<&'a str> {
        if let Some(Token { kind: TokKind::Ident(s), .. }) = self.toks.get(self.pos) {
            let out = *s;
            self.pos += 1;
            Some(out)
        } else {
            None
        }
    }

    fn eat_str(&mut self) -> Option<String> {
        if matches!(self.toks.get(self.pos), Some(Token { kind: TokKind::Str(_), .. })) {
            let pos = self.pos;
            self.pos += 1;
            if let TokKind::Str(cow) = &mut self.toks[pos].kind {
                return Some(take_cow(cow));
            }
        }
        None
    }

    fn next_ident_or_str(&mut self) -> Option<String> {
        let pos = self.pos;
        match self.toks.get_mut(pos).map(|t| &mut t.kind) {
            Some(TokKind::Ident(s)) => {
                let out = (*s).to_string();
                self.pos += 1;
                Some(out)
            }
            Some(TokKind::Str(cow)) => {
                let out = take_cow(cow);
                self.pos += 1;
                Some(out)
            }
            _ => None,
        }
    }

    fn line(&self) -> usize {
        self.peek().or_else(|| self.toks.last()).map_or(1, |t| t.line)
    }

    fn eat(&mut self, kind: &TokKind<'_>) -> bool {
        if self.peek().is_some_and(|t| &t.kind == kind) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokKind<'_>, desc: &str) -> Result<(), String> {
        if self.eat(kind) {
            Ok(())
        } else {
            Err(format!("line {}: expected {desc}, found {:?}", self.line(), self.peek().map(|t| &t.kind)))
        }
    }

    fn skip_semis(&mut self) {
        while self.eat(&TokKind::Semi) {}
    }

    /// Skips tokens inside an already-opened `{` until its matching `}` is consumed.
    fn skip_braced_remainder(&mut self, start_line: usize, what: &str) -> Result<(), String> {
        let mut depth = 1usize;
        while depth > 0 {
            match self.next() {
                Some(Token { kind: TokKind::LBrace, .. }) => depth += 1,
                Some(Token { kind: TokKind::RBrace, .. }) => depth -= 1,
                None => return Err(format!("line {start_line}: unclosed '{{' in {what}")),
                _ => {}
            }
        }
        Ok(())
    }

    fn parse_stage(&mut self) -> Result<UsdStage, String> {
        let mut stage_meta = BTreeMap::new();
        if self.peek().is_some_and(|t| t.kind == TokKind::LParen) {
            stage_meta = self.parse_metadata_block()?;
        }
        let mut prims = Vec::new();
        while self.peek().is_some() {
            self.skip_semis();
            if self.peek().is_none() {
                break;
            }
            prims.push(self.parse_prim("")?);
        }
        let up_axis = stage_meta
            .get("upAxis")
            .and_then(UsdValue::as_str)
            .unwrap_or("Y")
            .to_string();
        let meters_per_unit = stage_meta
            .get("metersPerUnit")
            .and_then(UsdValue::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0);
        let kilograms_per_unit = stage_meta
            .get("kilogramsPerUnit")
            .and_then(UsdValue::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0);
        let default_prim = stage_meta.get("defaultPrim").and_then(UsdValue::as_str).map(str::to_string);
        let doc = stage_meta.get("doc").and_then(UsdValue::as_str).map(str::to_string);
        Ok(UsdStage { up_axis, meters_per_unit, kilograms_per_unit, default_prim, doc, metadata: stage_meta, prims })
    }

    /// Parses a `( ... )` metadata block (stage, prim, or property metadata).
    fn parse_metadata_block(&mut self) -> Result<BTreeMap<String, UsdValue>, String> {
        self.expect(&TokKind::LParen, "'('")?;
        let mut map = BTreeMap::new();
        while !self.eat(&TokKind::RParen) {
            self.skip_semis();
            if self.eat(&TokKind::RParen) {
                break;
            }
            if self.peek().is_none() {
                return Err(format!("line {}: unclosed metadata '('", self.line()));
            }
            // Bare doc string inside metadata block (allowed by OpenUSD)
            if let Some(s) = self.eat_str() {
                map.insert("doc".into(), UsdValue::Str(s));
                self.eat(&TokKind::Comma);
                self.skip_semis();
                continue;
            }
            // Optional list-op qualifier (`prepend`, `append`, `add`, `delete`, `explicit`)
            if let Some(id) = self.peek_ident()
                && matches!(id, "prepend" | "append" | "add" | "delete" | "explicit")
                && matches!(self.peek_n(1).map(|t| &t.kind), Some(TokKind::Ident(_)))
            {
                self.pos += 1;
            }
            let key = self.next_ident_or_str().ok_or_else(|| {
                format!("line {}: expected metadata key, found {:?}", self.line(), self.peek().map(|t| &t.kind))
            })?;
            self.expect(&TokKind::Eq, "'=' in metadata")?;
            let val = self.parse_value()?;
            // Merge list-op `apiSchemas` if specified more than once
            if key == "apiSchemas"
                && let Some(UsdValue::Array(existing)) = map.get_mut("apiSchemas")
                && let UsdValue::Array(more) = val
            {
                existing.extend(more);
            } else {
                map.insert(key, val);
            }
            self.eat(&TokKind::Comma);
            self.skip_semis();
        }
        Ok(map)
    }

    fn parse_prim(&mut self, parent_path: &str) -> Result<UsdPrim, String> {
        let specifier = match self.next_ident() {
            Some(s) if matches!(s, "def" | "over" | "class") => s.to_string(),
            other => {
                return Err(format!(
                    "line {}: expected 'def', 'over', or 'class', found {:?}",
                    self.line(),
                    other.map(TokKind::Ident).or_else(|| self.peek().map(|t| t.kind.clone()))
                ));
            }
        };
        let (type_name, name) = if let Some(n) = self.eat_str() {
            (String::new(), n)
        } else if let Some(ty) = self.next_ident() {
            let n = self.eat_str().ok_or_else(|| {
                format!(
                    "line {}: expected prim name string after '{ty}', found {:?}",
                    self.line(),
                    self.peek().map(|t| &t.kind)
                )
            })?;
            (ty.to_string(), n)
        } else {
            return Err(format!("line {}: expected prim type or name, found {:?}", self.line(), self.peek().map(|t| &t.kind)));
        };
        let metadata = if self.peek().is_some_and(|t| t.kind == TokKind::LParen) {
            self.parse_metadata_block()?
        } else {
            BTreeMap::new()
        };
        let api_schemas = metadata.get("apiSchemas").map(UsdValue::as_str_array).unwrap_or_default();
        let path = format!("{parent_path}/{name}");
        let mut attrs: BTreeMap<String, UsdAttr> = BTreeMap::new();
        let mut children: Vec<UsdPrim> = Vec::new();

        self.expect(&TokKind::LBrace, "'{' for prim body")?;
        while !self.eat(&TokKind::RBrace) {
            self.skip_semis();
            if self.eat(&TokKind::RBrace) {
                break;
            }
            if self.peek().is_none() {
                return Err(format!("line {}: unclosed prim '{path}'", self.line()));
            }
            // Child prim?
            if let Some(id) = self.peek_ident()
                && matches!(id, "def" | "over" | "class")
            {
                children.push(self.parse_prim(&path)?);
                continue;
            }
            // `variantSet "name" = { ... }`
            if self.peek_ident() == Some("variantSet") {
                self.skip_variant_set()?;
                continue;
            }
            // `reorder properties = [...]` / `reorder nameChildren = [...]`
            if self.peek_ident() == Some("reorder") {
                self.pos += 1;
                if self.peek().is_some() {
                    self.pos += 1; // target ident
                }
                if self.eat(&TokKind::Eq) {
                    let _ = self.parse_value()?;
                }
                self.skip_semis();
                continue;
            }
            self.parse_property(&mut attrs)?;
        }

        Ok(UsdPrim { specifier, type_name, name, path, api_schemas, metadata, attrs, children })
    }

    fn skip_variant_set(&mut self) -> Result<(), String> {
        let start_line = self.line();
        self.pos += 1; // variantSet
        let _ = self.next(); // "name"
        self.eat(&TokKind::Eq);
        self.expect(&TokKind::LBrace, "'{' for variantSet")?;
        self.skip_braced_remainder(start_line, "variantSet")
    }

    fn parse_property(&mut self, attrs: &mut BTreeMap<String, UsdAttr>) -> Result<(), String> {
        // Skip optional qualifiers: prepend/append/add/delete/explicit, custom, uniform/varying
        while let Some(id) = self.peek_ident() {
            if matches!(id, "prepend" | "append" | "add" | "delete" | "explicit" | "custom" | "uniform" | "varying") {
                self.pos += 1;
            } else {
                break;
            }
        }
        let first = self.next_ident().ok_or_else(|| {
            format!("line {}: expected property type or 'rel', found {:?}", self.line(), self.peek().map(|t| &t.kind))
        })?;
        let (is_rel, type_name) = if first == "rel" {
            (true, "rel".to_string())
        } else if self.peek().is_some_and(|t| t.kind == TokKind::LBracket)
            && self.peek_n(1).is_some_and(|t| t.kind == TokKind::RBracket)
        {
            self.pos += 2;
            (false, format!("{first}[]"))
        } else {
            (false, first.to_string())
        };

        let raw_name = self.next_ident().ok_or_else(|| {
            format!("line {}: expected property name after '{type_name}', found {:?}", self.line(), self.peek().map(|t| &t.kind))
        })?;
        // Strip `.timeSamples` or `.connect` suffix so attribute lookup uses base property name
        let (name_slice, is_time_samples, is_connect) = if let Some(base) = raw_name.strip_suffix(".timeSamples") {
            (base, true, false)
        } else if let Some(base) = raw_name.strip_suffix(".connect") {
            (base, false, true)
        } else {
            (raw_name, false, false)
        };
        let name = name_slice.to_string();

        let value = if self.eat(&TokKind::Eq) {
            if is_time_samples {
                let keep_first = attrs.get(name_slice).is_none_or(|e| e.value.is_none());
                Some(self.parse_time_samples(keep_first)?)
            } else {
                Some(self.parse_value()?)
            }
        } else {
            None
        };

        let metadata = if self.peek().is_some_and(|t| t.kind == TokKind::LParen) {
            self.parse_metadata_block()?
        } else {
            BTreeMap::new()
        };
        self.skip_semis();

        if is_connect {
            // Keep attribute entry only if none exists yet
            attrs.entry(name).or_insert(UsdAttr { type_name, is_rel, value, metadata });
            return Ok(());
        }
        if is_time_samples {
            // Preserve existing static default if already set; otherwise store first time sample
            let entry = attrs.entry(name).or_insert(UsdAttr { type_name, is_rel, value: None, metadata: BTreeMap::new() });
            if entry.value.is_none() {
                entry.value = value;
            }
            if !metadata.is_empty() {
                entry.metadata.extend(metadata);
            }
            return Ok(());
        }
        attrs.insert(name, UsdAttr { type_name, is_rel, value, metadata });
        Ok(())
    }

    /// Parses `{ time: value, ... }`, keeping only the earliest sample value (when `keep_first` is true)
    /// and skipping frames 1..N via token-level brace balancing without allocating `UsdValue` ASTs.
    fn parse_time_samples(&mut self, keep_first: bool) -> Result<UsdValue, String> {
        let start_line = self.line();
        self.expect(&TokKind::LBrace, "'{' for timeSamples")?;
        if !keep_first {
            self.skip_braced_remainder(start_line, "timeSamples")?;
            return Ok(UsdValue::NoneVal);
        }
        self.skip_semis();
        if self.eat(&TokKind::RBrace) {
            return Ok(UsdValue::NoneVal);
        }
        // Parse frame 0 only: key is a numeric time code (or `default`)
        let _k = self.next();
        self.expect(&TokKind::Colon, "':' in timeSamples")?;
        let first = self.parse_value()?;
        // Skip remaining frames 1..N in O(tokens) with zero AST allocation
        self.skip_braced_remainder(start_line, "timeSamples")?;
        Ok(first)
    }

    fn parse_value(&mut self) -> Result<UsdValue, String> {
        let pos = self.pos;
        if pos >= self.toks.len() {
            return Err(format!("line {}: unexpected end of file expecting value", self.line()));
        }
        let line = self.toks[pos].line;
        enum Step {
            Val(UsdValue),
            LParen,
            LBracket,
            LBrace,
            Unexpected,
        }
        let step = match &mut self.toks[pos].kind {
            TokKind::Num(v) => Step::Val(UsdValue::Num(*v)),
            TokKind::Str(cow) => Step::Val(UsdValue::Str(take_cow(cow))),
            TokKind::Asset(a) => Step::Val(UsdValue::Asset((*a).to_string())),
            TokKind::Path(p) => Step::Val(UsdValue::Path((*p).to_string())),
            TokKind::Ident(id) => Step::Val(match *id {
                "true" => UsdValue::Bool(true),
                "false" => UsdValue::Bool(false),
                "inf" => UsdValue::Num(f64::INFINITY),
                "nan" => UsdValue::Num(f64::NAN),
                "None" => UsdValue::NoneVal,
                other => UsdValue::Str(other.to_string()),
            }),
            TokKind::LParen => Step::LParen,
            TokKind::LBracket => Step::LBracket,
            TokKind::LBrace => Step::LBrace,
            _ => Step::Unexpected,
        };
        match step {
            Step::Val(v) => {
                self.pos += 1;
                Ok(v)
            }
            Step::LParen => {
                self.pos += 1;
                let mut elems = Vec::new();
                while !self.eat(&TokKind::RParen) {
                    if self.peek().is_none() {
                        return Err(format!("line {line}: unclosed '(' tuple"));
                    }
                    elems.push(self.parse_value()?);
                    self.eat(&TokKind::Comma);
                }
                Ok(UsdValue::Tuple(elems))
            }
            Step::LBracket => {
                self.pos += 1;
                let mut elems = Vec::new();
                while !self.eat(&TokKind::RBracket) {
                    if self.peek().is_none() {
                        return Err(format!("line {line}: unclosed '[' array"));
                    }
                    elems.push(self.parse_value()?);
                    self.eat(&TokKind::Comma);
                }
                Ok(UsdValue::Array(elems))
            }
            Step::LBrace => self.parse_dict(),
            Step::Unexpected => Err(format!("line {line}: unexpected token {:?} where value was expected", self.toks[pos].kind)),
        }
    }

    /// Parses a USD dictionary `{ [type] key = value ... }` (supports both `=` and `:` entries).
    fn parse_dict(&mut self) -> Result<UsdValue, String> {
        let start_line = self.line();
        self.expect(&TokKind::LBrace, "'{' for dictionary")?;
        let mut map = BTreeMap::new();
        while !self.eat(&TokKind::RBrace) {
            self.skip_semis();
            if self.eat(&TokKind::RBrace) {
                break;
            }
            if self.peek().is_none() {
                return Err(format!("line {start_line}: unclosed '{{' dictionary"));
            }
            // Dictionary entry can be:
            //   `type key = value`  (e.g. `string omp:kind = "floor"`, `double[] frameTimes = [...]`)
            //   `key = value`       (e.g. `dictionary custom = { ... }`)
            //   `"key": value`
            let key = if let Some(s) = self.eat_str() {
                s
            } else if let Some(id) = self.next_ident() {
                // Check for optional `[]` on type name (`double[] frameTimes = ...`)
                if self.peek().is_some_and(|t| t.kind == TokKind::LBracket)
                    && self.peek_n(1).is_some_and(|t| t.kind == TokKind::RBracket)
                {
                    self.pos += 2;
                }
                // If next token is an identifier or string (not `=` or `:`), `id` was a type prefix
                if let Some(k) = self.next_ident_or_str() {
                    k
                } else {
                    id.to_string()
                }
            } else if let Some(Token { kind: TokKind::Num(n), .. }) = self.peek() {
                let n = *n;
                self.pos += 1;
                format!("{n}")
            } else {
                return Err(format!("line {}: unexpected token {:?} in dictionary", self.line(), self.peek().map(|t| &t.kind)));
            };
            if !self.eat(&TokKind::Eq) && !self.eat(&TokKind::Colon) {
                return Err(format!("line {}: expected '=' or ':' after dictionary key '{key}'", self.line()));
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.eat(&TokKind::Comma);
            self.skip_semis();
        }
        Ok(UsdValue::Dict(map))
    }
}

/// Parses an ASCII `.usda` text document into a [`UsdStage`] AST.
pub fn parse_usda(usda: &str) -> Result<UsdStage, String> {
    let trimmed = usda.trim_start();
    if !trimmed.starts_with("#usda") {
        return Err("not an ASCII .usda file (missing '#usda' header)".to_string());
    }
    let toks = tokenize(usda)?;
    let mut parser = Parser::new(toks);
    parser.parse_stage()
}

// --------------------------------------------------------------------------- Transform & Inertia Math

fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn v3_norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn v3_unit(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let n = v3_norm(a);
    if n > 1e-12 && n.is_finite() { [a[0] / n, a[1] / n, a[2] / n] } else { fallback }
}

fn qnorm(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !(n > 1e-15 && n.is_finite()) {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let s = if q[0] < 0.0 { -1.0 / n } else { 1.0 / n };
    [q[0] * s, q[1] * s, q[2] * s, q[3] * s]
}

fn quat_to_mat3(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = qnorm(q);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

fn mat3_to_quat(r: [[f64; 3]; 3]) -> [f64; 4] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    let q = if tr > 0.0 {
        let s = 2.0 * (tr + 1.0).sqrt();
        [0.25 * s, (r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s]
    } else if r[0][0] >= r[1][1] && r[0][0] >= r[2][2] {
        let s = 2.0 * (1.0 + r[0][0] - r[1][1] - r[2][2]).max(1e-30).sqrt();
        [(r[2][1] - r[1][2]) / s, 0.25 * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s]
    } else if r[1][1] >= r[2][2] {
        let s = 2.0 * (1.0 + r[1][1] - r[0][0] - r[2][2]).max(1e-30).sqrt();
        [(r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s, 0.25 * s, (r[1][2] + r[2][1]) / s]
    } else {
        let s = 2.0 * (1.0 + r[2][2] - r[0][0] - r[1][1]).max(1e-30).sqrt();
        [(r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25 * s]
    };
    qnorm(q)
}

fn mat4_id() -> [[f64; 4]; 4] {
    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
}

fn mat4_mul(a: [[f64; 4]; 4], b: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut c = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + a[i][3] * b[3][j];
        }
    }
    c
}

fn mat4_translate(t: [f64; 3]) -> [[f64; 4]; 4] {
    [[1.0, 0.0, 0.0, t[0]], [0.0, 1.0, 0.0, t[1]], [0.0, 0.0, 1.0, t[2]], [0.0, 0.0, 0.0, 1.0]]
}

fn mat4_scale(s: [f64; 3]) -> [[f64; 4]; 4] {
    [[s[0], 0.0, 0.0, 0.0], [0.0, s[1], 0.0, 0.0], [0.0, 0.0, s[2], 0.0], [0.0, 0.0, 0.0, 1.0]]
}

fn mat4_rot(q: [f64; 4]) -> [[f64; 4]; 4] {
    let r = quat_to_mat3(q);
    [
        [r[0][0], r[0][1], r[0][2], 0.0],
        [r[1][0], r[1][1], r[1][2], 0.0],
        [r[2][0], r[2][1], r[2][2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// General 4x4 matrix inverse via Gauss-Jordan elimination with partial pivoting (`None` if singular).
fn mat4_inv(m: [[f64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let mut a = [[0.0f64; 8]; 4];
    for i in 0..4 {
        for j in 0..4 {
            a[i][j] = m[i][j];
        }
        a[i][4 + i] = 1.0;
    }
    for col in 0..4 {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for row in (col + 1)..4 {
            let v = a[row][col].abs();
            if v > max_v {
                max_v = v;
                piv = row;
            }
        }
        if !(max_v > 1e-15 && max_v.is_finite()) {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
        }
        let diag = a[col][col];
        for j in col..8 {
            a[col][j] /= diag;
        }
        for row in 0..4 {
            if row != col {
                let f = a[row][col];
                if f != 0.0 {
                    for j in col..8 {
                        a[row][j] -= f * a[col][j];
                    }
                }
            }
        }
    }
    let mut inv = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            inv[i][j] = a[i][4 + j];
        }
    }
    Some(inv)
}

/// Evaluates an OpenUSD `rotateABC` Euler xformOp into a unit quaternion.
/// Per OpenUSD `UsdGeomXformOp`, the input vector is always `(angleX, angleY, angleZ)` [deg],
/// applied in axis order `A`, then `B`, then `C` (column-vector product `R_C * R_B * R_A`).
fn euler_order_quat(deg: [f64; 3], kind: &str) -> [f64; 4] {
    let half = |a: f64| (a.to_radians() * 0.5).sin_cos();
    let (sx, cx) = half(deg[0]);
    let (sy, cy) = half(deg[1]);
    let (sz, cz) = half(deg[2]);
    let qx = [cx, sx, 0.0, 0.0];
    let qy = [cy, 0.0, sy, 0.0];
    let qz = [cz, 0.0, 0.0, sz];
    let q = match kind {
        "rotateXYZ" => qmul(qz, qmul(qy, qx)),
        "rotateXZY" => qmul(qy, qmul(qz, qx)),
        "rotateYXZ" => qmul(qz, qmul(qx, qy)),
        "rotateYZX" => qmul(qx, qmul(qz, qy)),
        "rotateZXY" => qmul(qy, qmul(qx, qz)),
        "rotateZYX" => qmul(qx, qmul(qy, qz)),
        _ => euler_quat(deg),
    };
    qnorm(q)
}

fn decompose_mat4(m: [[f64; 4]; 4]) -> ([f64; 3], [f64; 4], [f64; 3]) {
    let pos = [m[0][3], m[1][3], m[2][3]];
    let c0 = [m[0][0], m[1][0], m[2][0]];
    let c1 = [m[0][1], m[1][1], m[2][1]];
    let c2 = [m[0][2], m[1][2], m[2][2]];
    let sx = v3_norm(c0).max(1e-12);
    let sy = v3_norm(c1).max(1e-12);
    let mut sz = v3_norm(c2).max(1e-12);
    if v3_dot(v3_cross(c0, c1), c2) < 0.0 {
        sz = -sz;
    }
    let r = [
        [c0[0] / sx, c1[0] / sy, c2[0] / sz],
        [c0[1] / sx, c1[1] / sy, c2[1] / sz],
        [c0[2] / sx, c1[2] / sy, c2[2] / sz],
    ];
    (pos, mat3_to_quat(r), [sx, sy, sz])
}

/// Evaluates a single `xformOp:*` attribute into a column-vector 4x4 transform matrix.
fn eval_xform_op(prim: &UsdPrim, op_name: &str) -> [[f64; 4]; 4] {
    let (invert, base) = match op_name.strip_prefix("!invert!") {
        Some(b) => (true, b),
        None => (false, op_name),
    };
    let Some(val) = prim.attr_val(base) else {
        return mat4_id();
    };
    let kind = base.strip_prefix("xformOp:").unwrap_or(base);
    let kind = kind.split(':').next().unwrap_or(kind);
    match kind {
        "translate" => {
            let t = val.as_vec3().unwrap_or([0.0; 3]);
            mat4_translate(if invert { [-t[0], -t[1], -t[2]] } else { t })
        }
        "orient" => {
            let mut q = qnorm(val.as_quat().unwrap_or([1.0, 0.0, 0.0, 0.0]));
            if invert {
                q = [q[0], -q[1], -q[2], -q[3]];
            }
            mat4_rot(q)
        }
        "rotateXYZ" | "rotateXZY" | "rotateYXZ" | "rotateYZX" | "rotateZXY" | "rotateZYX" => {
            let d = val.as_vec3().unwrap_or([0.0; 3]);
            let mut q = euler_order_quat(d, kind);
            if invert {
                q = [q[0], -q[1], -q[2], -q[3]];
            }
            mat4_rot(q)
        }
        "rotateX" => {
            let a = val.as_f64().unwrap_or(0.0) * if invert { -1.0 } else { 1.0 };
            mat4_rot(euler_quat([a, 0.0, 0.0]))
        }
        "rotateY" => {
            let a = val.as_f64().unwrap_or(0.0) * if invert { -1.0 } else { 1.0 };
            mat4_rot(euler_quat([0.0, a, 0.0]))
        }
        "rotateZ" => {
            let a = val.as_f64().unwrap_or(0.0) * if invert { -1.0 } else { 1.0 };
            mat4_rot(euler_quat([0.0, 0.0, a]))
        }
        "scale" => {
            let s = val.as_vec3().unwrap_or([1.0; 3]);
            if invert {
                mat4_scale([
                    if s[0].abs() > 1e-12 { 1.0 / s[0] } else { 1.0 },
                    if s[1].abs() > 1e-12 { 1.0 / s[1] } else { 1.0 },
                    if s[2].abs() > 1e-12 { 1.0 / s[2] } else { 1.0 },
                ])
            } else {
                mat4_scale(s)
            }
        }
        "transform" => {
            // OpenUSD `matrix4d` uses row-vector convention; transpose to column-vector form.
            if let Some(rm) = val.as_mat4() {
                let mut cm = [[0.0; 4]; 4];
                for i in 0..4 {
                    for j in 0..4 {
                        cm[i][j] = rm[j][i];
                    }
                }
                if invert {
                    mat4_inv(cm).unwrap_or_else(mat4_id)
                } else {
                    cm
                }
            } else {
                mat4_id()
            }
        }
        _ => mat4_id(),
    }
}

/// Computes `(local_mat, reset_xform_stack)` of `prim` following `xformOpOrder`.
/// When `reset_xform_stack` is `true` (`!resetXformStack!`), ancestor transforms must be skipped.
fn local_xform_mat(prim: &UsdPrim) -> ([[f64; 4]; 4], bool) {
    let order = prim
        .attr_val("xformOpOrder")
        .map(UsdValue::as_str_array)
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| {
            let mut def = Vec::new();
            for cand in [
                "xformOp:transform",
                "xformOp:translate",
                "xformOp:orient",
                "xformOp:rotateXYZ",
                "xformOp:rotateXZY",
                "xformOp:rotateYXZ",
                "xformOp:rotateYZX",
                "xformOp:rotateZXY",
                "xformOp:rotateZYX",
                "xformOp:rotateZ",
                "xformOp:rotateY",
                "xformOp:rotateX",
                "xformOp:scale",
            ] {
                if prim.attrs.contains_key(cand) {
                    def.push(cand.to_string());
                }
            }
            def
        });
    let mut m = mat4_id();
    let mut reset_stack = false;
    for op in &order {
        if op == "!resetXformStack!" {
            reset_stack = true;
            m = mat4_id();
            continue;
        }
        m = mat4_mul(m, eval_xform_op(prim, op));
    }
    (m, reset_stack)
}

/// Reconstructs body-frame inertia `([Ixx, Iyy, Izz], [Ixy, Ixz, Iyz])` from `diagonalInertia` and `principalAxes`.
fn compose_inertia(diag: [f64; 3], principal_q: [f64; 4]) -> ([f64; 3], [f64; 3]) {
    let r = quat_to_mat3(principal_q);
    let mut j = [[0.0; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            j[row][col] = r[row][0] * diag[0] * r[col][0] + r[row][1] * diag[1] * r[col][1] + r[row][2] * diag[2] * r[col][2];
        }
    }
    ([j[0][0], j[1][1], j[2][2]], [j[0][1], j[0][2], j[1][2]])
}

/// Rotation quaternion mapping stage up-axis coordinates to OpenMultiPhysics right-handed Z-up.
fn stage_to_zup_quat(up_axis: &str) -> [f64; 4] {
    match up_axis.trim() {
        // +90° about X: (x, y, z)_Y -> (x, -z, y)_Z
        "Y" | "y" => [FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.0, 0.0],
        // -90° about Y: (x, y, z)_X -> (-z, y, x)_Z
        "X" | "x" => [FRAC_1_SQRT_2, 0.0, -FRAC_1_SQRT_2, 0.0],
        _ => [1.0, 0.0, 0.0, 0.0],
    }
}

fn basis_axis(tok: &str) -> [f64; 3] {
    match tok.trim() {
        "Y" | "y" => [0.0, 1.0, 0.0],
        "Z" | "z" => [0.0, 0.0, 1.0],
        _ => [1.0, 0.0, 0.0],
    }
}

// --------------------------------------------------------------------------- UsdPhysics -> Project Converter

#[derive(Clone, Copy, Debug)]
struct PhysMaterial {
    friction: f64,
    restitution: f64,
}

#[derive(Clone, Debug)]
struct ImportedBody {
    comp_id: u32,
    pos_z: [f64; 3],
    quat_z: [f64; 4],
    scale: [f64; 3],
}

#[derive(Clone, Debug)]
struct ColliderExtract {
    asset: GeometryAsset,
    collide: bool,
    friction: f64,
    restitution: f64,
}

fn collect_materials(prim: &UsdPrim, out: &mut HashMap<String, PhysMaterial>) {
    if prim.has_api("PhysicsMaterialAPI") || prim.type_name == "Material" {
        let df = prim.attr_val("physics:dynamicFriction").and_then(UsdValue::as_f64);
        let sf = prim.attr_val("physics:staticFriction").and_then(UsdValue::as_f64);
        let re = prim.attr_val("physics:restitution").and_then(UsdValue::as_f64);
        if df.is_some() || sf.is_some() || re.is_some() {
            out.insert(
                prim.path.clone(),
                PhysMaterial {
                    friction: df.or(sf).unwrap_or(0.4).max(0.0),
                    restitution: re.unwrap_or(0.5).clamp(0.0, 1.0),
                },
            );
        }
    }
    for c in &prim.children {
        collect_materials(c, out);
    }
}

fn is_geom_shape(ty: &str) -> bool {
    matches!(ty, "Cube" | "Sphere" | "Cylinder" | "Capsule" | "Mesh")
}

/// Builds a capsule `GeometryAsset` as the union of a cylinder and two endcap spheres.
fn capsule_asset(name: &str, a: [f64; 3], b: [f64; 3], radius: f64) -> GeometryAsset {
    if v3_norm(v3_sub(b, a)) <= 1e-12 {
        return sphere(name, a, radius);
    }
    let mut asset = cylinder(name, a, b, radius);
    let id2 = asset.alloc_feature_id();
    asset.features.push(GeomFeature {
        id: id2,
        name: "Cap A".into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Sphere { center: v3_num(a), radius: ParamNum::Num(radius) },
    });
    let id3 = asset.alloc_feature_id();
    asset.features.push(GeomFeature {
        id: id3,
        name: "Cap B".into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Sphere { center: v3_num(b), radius: ParamNum::Num(radius) },
    });
    asset
}

/// Extracts an OMP `GeometryAsset` + contact material from a collider prim relative to its body frame.
fn extract_collider(
    prim: &UsdPrim,
    rel_mat: [[f64; 4]; 4],
    unit_scale: f64,
    materials: &HashMap<String, PhysMaterial>,
    label: &str,
) -> Option<ColliderExtract> {
    if !is_geom_shape(&prim.type_name) {
        return None;
    }
    let (local_pos, local_q, local_scale) = decompose_mat4(rel_mat);
    let center = v3_scale(local_pos, unit_scale);
    let sx = local_scale[0].abs();
    let sy = local_scale[1].abs();
    let sz = local_scale[2].abs();

    let asset = match prim.type_name.as_str() {
        "Cube" => {
            // OpenUSD UsdGeomCube default `size` is 2.0
            let sz_attr = prim.attr_val("size").and_then(UsdValue::as_f64).unwrap_or(2.0).abs();
            let dims = [sz_attr * sx * unit_scale, sz_attr * sy * unit_scale, sz_attr * sz * unit_scale];
            let rot_deg = quat_euler(local_q);
            box3d(label, center, dims, rot_deg)
        }
        "Sphere" => {
            // OpenUSD UsdGeomSphere default `radius` is 1.0
            let r = prim.attr_val("radius").and_then(UsdValue::as_f64).unwrap_or(1.0).abs();
            if (sx - sy).abs() < 1e-6 * sx.max(1.0) && (sx - sz).abs() < 1e-6 * sx.max(1.0) {
                sphere(label, center, r * sx * unit_scale)
            } else {
                let mut a = GeometryAsset {
                    id: 1,
                    name: label.to_string(),
                    dim: GeomDim::D3,
                    ..Default::default()
                };
                let fid = a.alloc_feature_id();
                a.features.push(GeomFeature {
                    id: fid,
                    name: "Ellipsoid".into(),
                    enabled: true,
                    op: BoolOpOrMod::Union,
                    region: None,
                    shape: GeomOp::Ellipsoid {
                        center: v3_num(center),
                        semi: v3_num([r * sx * unit_scale, r * sy * unit_scale, r * sz * unit_scale]),
                    },
                });
                a
            }
        }
        "Cylinder" | "Capsule" => {
            // OpenUSD UsdGeomCylinder defaults: radius = 1, height = 2, axis = "Z"
            // OpenUSD UsdGeomCapsule defaults:  radius = 0.5, height = 1, axis = "Z"
            let is_cap = prim.type_name == "Capsule";
            let r_def = if is_cap { 0.5 } else { 1.0 };
            let h_def = if is_cap { 1.0 } else { 2.0 };
            let r0 = prim.attr_val("radius").and_then(UsdValue::as_f64).unwrap_or(r_def).abs();
            let h0 = prim.attr_val("height").and_then(UsdValue::as_f64).unwrap_or(h_def).abs();
            let ax_tok = prim.attr_val("axis").and_then(UsdValue::as_str).unwrap_or("Z");
            let (ax_vec, r_scale, h_scale) = match ax_tok {
                "X" | "x" => ([1.0, 0.0, 0.0], 0.5 * (sy + sz), sx),
                "Y" | "y" => ([0.0, 1.0, 0.0], 0.5 * (sx + sz), sy),
                _ => ([0.0, 0.0, 1.0], 0.5 * (sx + sy), sz),
            };
            let r = (r0 * r_scale * unit_scale).max(1e-6);
            let h = (h0 * h_scale * unit_scale).max(1e-6);
            let half_dir = v3_scale(qrot(local_q, ax_vec), 0.5 * h);
            let a = v3_sub(center, half_dir);
            let b = v3_add(center, half_dir);
            if is_cap { capsule_asset(label, a, b, r) } else { cylinder(label, a, b, r) }
        }
        "Mesh" => {
            // Axis-aligned bounding-box fallback from `points`
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            if let Some(UsdValue::Array(pts)) = prim.attr_val("points") {
                for p in pts {
                    if let Some(v) = p.as_vec3() {
                        let q = v3_add(center, qrot(local_q, [v[0] * sx * unit_scale, v[1] * sy * unit_scale, v[2] * sz * unit_scale]));
                        for k in 0..3 {
                            lo[k] = lo[k].min(q[k]);
                            hi[k] = hi[k].max(q[k]);
                        }
                    }
                }
            }
            if !lo[0].is_finite() {
                lo = [-0.05; 3];
                hi = [0.05; 3];
            }
            let c = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
            let sz_box = [(hi[0] - lo[0]).max(1e-4), (hi[1] - lo[1]).max(1e-4), (hi[2] - lo[2]).max(1e-4)];
            box3d(label, c, sz_box, [0.0; 3])
        }
        _ => return None,
    };

    let collide = if prim.has_api("PhysicsCollisionAPI") || prim.attrs.contains_key("physics:collisionEnabled") {
        prim.attr_val("physics:collisionEnabled").and_then(UsdValue::as_bool).unwrap_or(true)
    } else {
        false
    };
    let bound_mat = prim
        .attr_val("material:binding:physics")
        .or_else(|| prim.attr_val("material:binding"))
        .and_then(UsdValue::as_path)
        .and_then(|p| materials.get(p))
        .copied();
    let friction = prim
        .attr_val("physics:dynamicFriction")
        .or_else(|| prim.attr_val("physics:staticFriction"))
        .and_then(UsdValue::as_f64)
        .or_else(|| bound_mat.map(|m| m.friction))
        .unwrap_or(0.4)
        .max(0.0);
    let restitution = prim
        .attr_val("physics:restitution")
        .and_then(UsdValue::as_f64)
        .or_else(|| bound_mat.map(|m| m.restitution))
        .unwrap_or(0.5)
        .clamp(0.0, 1.0);

    Some(ColliderExtract { asset, collide, friction, restitution })
}

/// Finds the first collider prim on `body_prim` itself or among its descendants (stopping at nested rigid bodies).
fn find_body_collider<'a>(
    prim: &'a UsdPrim,
    rel_mat: [[f64; 4]; 4],
    is_root: bool,
) -> Option<(&'a UsdPrim, [[f64; 4]; 4])> {
    if !is_root && prim.has_api("PhysicsRigidBodyAPI") {
        return None;
    }
    if is_geom_shape(&prim.type_name) && (prim.has_api("PhysicsCollisionAPI") || prim.attrs.contains_key("physics:collisionEnabled")) {
        return Some((prim, rel_mat));
    }
    for c in &prim.children {
        if c.has_api("PhysicsRigidBodyAPI") {
            continue;
        }
        let (cl, _) = local_xform_mat(c);
        let cm = mat4_mul(rel_mat, cl);
        if let Some(found) = find_body_collider(c, cm, false) {
            return Some(found);
        }
    }
    // Fallback: visual geometry child without explicit PhysicsCollisionAPI
    if is_geom_shape(&prim.type_name) {
        return Some((prim, rel_mat));
    }
    for c in &prim.children {
        if c.has_api("PhysicsRigidBodyAPI") {
            continue;
        }
        let (cl, _) = local_xform_mat(c);
        let cm = mat4_mul(rel_mat, cl);
        if is_geom_shape(&c.type_name) {
            return Some((c, cm));
        }
    }
    None
}

struct ImportCtx<'a> {
    proj: &'a mut Project,
    q_stage: [f64; 4],
    unit_scale: f64,
    mass_scale: f64,
    materials: HashMap<String, PhysMaterial>,
    bodies: HashMap<String, ImportedBody>,
    body_count: usize,
    joint_count: usize,
    up_axis: String,
}

impl<'a> ImportCtx<'a> {
    fn walk_scene_and_bodies(&mut self, prim: &UsdPrim, parent_mat: [[f64; 4]; 4], inside_rigid_body: bool) {
        let (local_mat, reset_stack) = local_xform_mat(prim);
        let world_mat = if reset_stack { local_mat } else { mat4_mul(parent_mat, local_mat) };

        // PhysicsScene -> gravity
        if prim.type_name == "PhysicsScene" {
            let def_dir = match self.up_axis.as_str() {
                "Y" | "y" => [0.0, -1.0, 0.0],
                "X" | "x" => [-1.0, 0.0, 0.0],
                _ => [0.0, 0.0, -1.0],
            };
            let g_dir = prim
                .attr_val("physics:gravityDirection")
                .and_then(UsdValue::as_vec3)
                .map(|d| v3_unit(d, def_dir))
                .unwrap_or(def_dir);
            let g_mag_stage = prim
                .attr_val("physics:gravityMagnitude")
                .and_then(UsdValue::as_f64)
                .unwrap_or(9.81 / self.unit_scale);
            let g_si_stage = v3_scale(g_dir, g_mag_stage * self.unit_scale);
            self.proj.study.gravity = qrot(self.q_stage, g_si_stage);
        }

        let is_rb = prim.has_api("PhysicsRigidBodyAPI");
        let is_static_collider = !inside_rigid_body && !is_rb && prim.has_api("PhysicsCollisionAPI") && is_geom_shape(&prim.type_name);

        if is_rb || is_static_collider {
            self.import_body(prim, world_mat, is_rb);
            // Still traverse children in case of nested articulated rigid bodies (e.g. Xform hierarchies)
            for c in &prim.children {
                self.walk_scene_and_bodies(c, world_mat, true);
            }
            return;
        }

        for c in &prim.children {
            self.walk_scene_and_bodies(c, world_mat, inside_rigid_body);
        }
    }

    fn import_body(&mut self, prim: &UsdPrim, world_mat: [[f64; 4]; 4], is_rb: bool) {
        let (pos_stage, quat_stage, body_scale) = decompose_mat4(world_mat);
        let pos_z = qrot(self.q_stage, v3_scale(pos_stage, self.unit_scale));
        let quat_z = qnorm(qmul(self.q_stage, quat_stage));
        let rot_deg = quat_euler(quat_z);
        let canvas_pos = [100.0 + (self.body_count as f32) * 180.0, 120.0];
        self.body_count += 1;

        // Explicit ground tag
        if prim.custom_data("omp:kind").and_then(UsdValue::as_str) == Some("ground") {
            let cid = self.proj.add("ground", canvas_pos);
            self.proj.rename(cid, &prim.name);
            self.bodies.insert(prim.path.clone(), ImportedBody { comp_id: cid, pos_z, quat_z, scale: body_scale });
            return;
        }

        // Collider extraction (include any scale on the body Xform itself into the local collider transform)
        let root_scale_mat = mat4_scale(body_scale);
        let collider = find_body_collider(prim, root_scale_mat, true)
            .and_then(|(cprim, rmat)| extract_collider(cprim, rmat, self.unit_scale, &self.materials, &format!("{} Geometry", prim.name)));

        // Explicit floor tag
        if prim.custom_data("omp:kind").and_then(UsdValue::as_str) == Some("floor") {
            let cid = self.proj.add("floor", canvas_pos);
            self.proj.rename(cid, &prim.name);
            if let Some(col) = collider {
                self.proj.set(cid, "friction", Value::Num(col.friction));
                self.proj.set(cid, "restitution", Value::Num(col.restitution));
                // Bake floor world translation into its Box geometry asset (matching OMP floor convention)
                let mut asset = col.asset;
                if let Some(f) = asset.features.first_mut()
                    && let GeomOp::Box { center, rot_deg: r, .. } = &mut f.shape
                {
                    let c_old = [center[0].as_f64().unwrap_or(0.0), center[1].as_f64().unwrap_or(0.0), center[2].as_f64().unwrap_or(0.0)];
                    *center = v3_num(v3_add(pos_z, qrot(quat_z, c_old)));
                    *r = v3_num(rot_deg);
                }
                let old_gid = self.proj.comp(cid).and_then(|c| c.geom.as_ref().map(|g| g.asset_id));
                let aid = self.proj.add_geometry(asset);
                self.proj.bind_geometry(cid, aid, None, None);
                if let Some(old) = old_gid {
                    self.proj.geometries.retain(|g| g.id != old);
                }
            }
            self.bodies.insert(prim.path.clone(), ImportedBody { comp_id: cid, pos_z, quat_z, scale: body_scale });
            return;
        }

        // Standard OMP rigid body
        let cid = self.proj.add("body", canvas_pos);
        self.proj.rename(cid, &prim.name);
        self.proj.set(cid, "pos", Value::Vec3(pos_z));
        self.proj.set(cid, "rot", Value::Vec3(rot_deg));

        let rb_enabled = prim.attr_val("physics:rigidBodyEnabled").and_then(UsdValue::as_bool).unwrap_or(true);
        let kinematic = prim.attr_val("physics:kinematicEnabled").and_then(UsdValue::as_bool).unwrap_or(false);
        let fixed = !is_rb || !rb_enabled || kinematic;
        self.proj.set(cid, "fixed", Value::Bool(fixed));

        if let Some(v_stage) = prim.attr_val("physics:velocity").and_then(UsdValue::as_vec3) {
            self.proj.set(cid, "vel", Value::Vec3(qrot(self.q_stage, v3_scale(v_stage, self.unit_scale))));
        }
        if let Some(w_deg_stage) = prim.attr_val("physics:angularVelocity").and_then(UsdValue::as_vec3) {
            let w_rad_stage = [w_deg_stage[0].to_radians(), w_deg_stage[1].to_radians(), w_deg_stage[2].to_radians()];
            self.proj.set(cid, "angvel", Value::Vec3(qrot(self.q_stage, w_rad_stage)));
        }

        // Bind extracted collider geometry (replacing the default asset created by `proj.add`)
        let old_gid = self.proj.comp(cid).and_then(|c| c.geom.as_ref().map(|g| g.asset_id));
        let mut bound_asset_id: Option<u32> = None;
        let has_geom = if let Some(col) = collider {
            self.proj.set(cid, "collide", Value::Bool(col.collide));
            self.proj.set(cid, "friction", Value::Num(col.friction));
            self.proj.set(cid, "restitution", Value::Num(col.restitution));
            let aid = self.proj.add_geometry(col.asset);
            self.proj.bind_geometry(cid, aid, None, None);
            if let Some(old) = old_gid {
                self.proj.geometries.retain(|g| g.id != old);
            }
            bound_asset_id = Some(aid);
            true
        } else {
            if let Some(c) = self.proj.comp_mut(cid) {
                c.geom = None;
            }
            if let Some(old) = old_gid {
                self.proj.geometries.retain(|g| g.id != old);
            }
            false
        };

        // Mass properties from PhysicsMassAPI
        let s = self.unit_scale;
        let ms = self.mass_scale;
        let mass_attr = prim.attr_val("physics:mass").and_then(UsdValue::as_f64).filter(|m| m.is_finite() && *m > 0.0).map(|m| m * ms);
        let density_attr = prim
            .attr_val("physics:density")
            .and_then(UsdValue::as_f64)
            .filter(|d| d.is_finite() && *d > 0.0)
            .map(|d| d * ms / (s * s * s));
        let diag_attr = prim
            .attr_val("physics:diagonalInertia")
            .and_then(UsdValue::as_vec3)
            .filter(|i| i[0] > 0.0 && i[1] > 0.0 && i[2] > 0.0)
            .map(|i| v3_scale(i, ms * s * s));
        // `physics:centerOfMass` is authored in the prim's local space (scaled by body_scale * metersPerUnit).
        let com_attr = prim.attr_val("physics:centerOfMass").and_then(UsdValue::as_vec3).map(|c| {
            [c[0] * body_scale[0] * s, c[1] * body_scale[1] * s, c[2] * body_scale[2] * s]
        });
        let prin_q = prim.attr_val("physics:principalAxes").and_then(UsdValue::as_quat).map(qnorm).unwrap_or([1.0, 0.0, 0.0, 0.0]);

        // Helper to compute unit-density (volume, diag_I, xy_I) from the bound collider asset when an explicit
        // `centerOfMass` is authored without `diagonalInertia`, so `com` is preserved across all mass modes.
        let unit_props_from_geom = |proj: &Project| -> Option<(f64, [f64; 3], [f64; 3])> {
            let aid = bound_asset_id?;
            let asset = proj.geometry(aid)?;
            let env = crate::geom::eval::case_env(&proj.cases, 0);
            let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&proj.geometries)).ok()?;
            let mp = crate::geom::sync::derive_mass_props(&outcome.preview, 1.0)?;
            if mp.volume > 1e-15 {
                Some((
                    mp.volume,
                    [mp.inertia[0].max(1e-12), mp.inertia[1].max(1e-12), mp.inertia[2].max(1e-12)],
                    [mp.inertia[3], mp.inertia[4], mp.inertia[5]],
                ))
            } else {
                None
            }
        };

        match (mass_attr, diag_attr, com_attr, density_attr) {
            (Some(m), Some(diag), Some(com), _) => {
                let (i_diag, i_xy) = compose_inertia(diag, prin_q);
                self.proj.set(cid, "mass_mode", Value::Choice("Given mass, COM and inertia".into()));
                self.proj.set(cid, "mass", Value::Num(m));
                self.proj.set(cid, "com", Value::Vec3(com));
                self.proj.set(cid, "inertia", Value::Vec3(i_diag));
                self.proj.set(cid, "inertia_xy", Value::Vec3(i_xy));
            }
            (Some(m), Some(diag), None, _) => {
                let (i_diag, i_xy) = compose_inertia(diag, prin_q);
                self.proj.set(cid, "mass_mode", Value::Choice("Given mass and inertia".into()));
                self.proj.set(cid, "mass", Value::Num(m));
                self.proj.set(cid, "inertia", Value::Vec3(i_diag));
                self.proj.set(cid, "inertia_xy", Value::Vec3(i_xy));
            }
            (Some(m), None, Some(com), _) => {
                let (i_diag, i_xy) = if let Some((vol, iu_d, iu_xy)) = unit_props_from_geom(self.proj) {
                    let sc = m / vol;
                    (v3_scale(iu_d, sc), v3_scale(iu_xy, sc))
                } else {
                    let i_def = (1e-3 * m).max(1e-6);
                    ([i_def, i_def, i_def], [0.0; 3])
                };
                self.proj.set(cid, "mass_mode", Value::Choice("Given mass, COM and inertia".into()));
                self.proj.set(cid, "mass", Value::Num(m));
                self.proj.set(cid, "com", Value::Vec3(com));
                self.proj.set(cid, "inertia", Value::Vec3(i_diag));
                self.proj.set(cid, "inertia_xy", Value::Vec3(i_xy));
            }
            (Some(m), None, None, _) if has_geom => {
                self.proj.set(cid, "mass_mode", Value::Choice("Given mass (scaled inertia)".into()));
                self.proj.set(cid, "mass", Value::Num(m));
            }
            (Some(m), None, None, _) => {
                self.proj.set(cid, "mass_mode", Value::Choice("Point mass".into()));
                self.proj.set(cid, "mass", Value::Num(m));
            }
            (None, Some(diag), Some(com), rho_opt) => {
                let m = match (rho_opt, unit_props_from_geom(self.proj)) {
                    (Some(rho), Some((vol, _, _))) => (rho * vol).max(1e-6),
                    (None, Some((vol, _, _))) => (1000.0 * vol).max(1e-6),
                    _ => 1.0,
                };
                let (i_diag, i_xy) = compose_inertia(diag, prin_q);
                self.proj.set(cid, "mass_mode", Value::Choice("Given mass, COM and inertia".into()));
                self.proj.set(cid, "mass", Value::Num(m));
                self.proj.set(cid, "com", Value::Vec3(com));
                self.proj.set(cid, "inertia", Value::Vec3(i_diag));
                self.proj.set(cid, "inertia_xy", Value::Vec3(i_xy));
            }
            (None, None, Some(com), rho_opt) => {
                let rho = rho_opt.unwrap_or(1000.0);
                let (m, i_diag, i_xy) = if let Some((vol, iu_d, iu_xy)) = unit_props_from_geom(self.proj) {
                    ((rho * vol).max(1e-6), v3_scale(iu_d, rho), v3_scale(iu_xy, rho))
                } else {
                    (1.0, [1e-3, 1e-3, 1e-3], [0.0; 3])
                };
                self.proj.set(cid, "mass_mode", Value::Choice("Given mass, COM and inertia".into()));
                self.proj.set(cid, "mass", Value::Num(m));
                self.proj.set(cid, "com", Value::Vec3(com));
                self.proj.set(cid, "inertia", Value::Vec3(i_diag));
                self.proj.set(cid, "inertia_xy", Value::Vec3(i_xy));
            }
            (None, _, None, Some(rho)) if has_geom => {
                self.proj.set(cid, "mass_mode", Value::Choice("From density".into()));
                self.proj.set(cid, "density", Value::Num(rho));
            }
            _ if !has_geom => {
                self.proj.set(cid, "mass_mode", Value::Choice("Point mass".into()));
                self.proj.set(cid, "mass", Value::Num(1.0));
            }
            _ => {}
        }

        self.bodies.insert(prim.path.clone(), ImportedBody { comp_id: cid, pos_z, quat_z, scale: body_scale });
    }

    /// Resolves a USD body target path (walking up ancestor paths if targeting a child collider prim).
    fn resolve_body(&self, path: &str) -> Option<&ImportedBody> {
        let mut cur = path;
        loop {
            if let Some(b) = self.bodies.get(cur) {
                return Some(b);
            }
            match cur.rsplit_once('/') {
                Some((parent, _)) if !parent.is_empty() => cur = parent,
                _ => return None,
            }
        }
    }

    fn walk_joints(&mut self, prim: &UsdPrim) {
        if matches!(
            prim.type_name.as_str(),
            "PhysicsRevoluteJoint" | "PhysicsPrismaticJoint" | "PhysicsSphericalJoint" | "PhysicsFixedJoint" | "PhysicsDistanceJoint"
        ) {
            self.import_joint(prim);
        }
        for c in &prim.children {
            self.walk_joints(c);
        }
    }

    fn import_joint(&mut self, prim: &UsdPrim) {
        if prim.attr_val("physics:jointEnabled").and_then(UsdValue::as_bool) == Some(false) {
            return;
        }
        let b0 = prim.attr_val("physics:body0").and_then(UsdValue::as_path).and_then(|p| self.resolve_body(p)).cloned();
        let b1 = prim.attr_val("physics:body1").and_then(UsdValue::as_path).and_then(|p| self.resolve_body(p)).cloned();

        // When a body relationship is omitted, UsdPhysics anchors that side to the world stage frame.
        let (p0_z, q0_z, s0) = b0.as_ref().map_or(([0.0; 3], self.q_stage, [1.0; 3]), |b| (b.pos_z, b.quat_z, b.scale));
        let (p1_z, q1_z, s1) = b1.as_ref().map_or(([0.0; 3], self.q_stage, [1.0; 3]), |b| (b.pos_z, b.quat_z, b.scale));

        let lp0_opt = prim.attr_val("physics:localPos0").and_then(UsdValue::as_vec3).map(|v| {
            [v[0] * s0[0] * self.unit_scale, v[1] * s0[1] * self.unit_scale, v[2] * s0[2] * self.unit_scale]
        });
        let lp1_opt = prim.attr_val("physics:localPos1").and_then(UsdValue::as_vec3).map(|v| {
            [v[0] * s1[0] * self.unit_scale, v[1] * s1[1] * self.unit_scale, v[2] * s1[2] * self.unit_scale]
        });
        let lr0_opt = prim.attr_val("physics:localRot0").and_then(UsdValue::as_quat).map(qnorm);
        let lr1_opt = prim.attr_val("physics:localRot1").and_then(UsdValue::as_quat).map(qnorm);

        let lp0 = lp0_opt.unwrap_or([0.0; 3]);
        let lp1 = lp1_opt.unwrap_or([0.0; 3]);
        let lr0 = lr0_opt.unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let lr1 = lr1_opt.unwrap_or([1.0, 0.0, 0.0, 0.0]);

        let p0_w = v3_add(p0_z, qrot(q0_z, lp0));
        let p1_w = v3_add(p1_z, qrot(q1_z, lp1));
        let joint_pos = if lp0_opt.is_some() || b0.is_some() { p0_w } else { p1_w };

        // OpenUSD UsdPhysics default joint axis is "X"
        let axis_tok = prim.attr_val("physics:axis").and_then(UsdValue::as_str).unwrap_or("X");
        let ax_local = basis_axis(axis_tok);
        let q_joint_z = if lr0_opt.is_some() || b0.is_some() {
            qnorm(qmul(q0_z, lr0))
        } else {
            qnorm(qmul(q1_z, lr1))
        };
        let joint_axis = v3_unit(qrot(q_joint_z, ax_local), [0.0, 0.0, 1.0]);

        let canvas_pos = [140.0 + (self.joint_count as f32) * 180.0, 280.0];
        self.joint_count += 1;

        // Per OpenUSD UsdPhysics specification:
        //   physics:body0 = parent / reference body -> OMP `B` / `stator` / `guide`
        //   physics:body1 = child / moving body     -> OMP `A` / `rotor` / `slider`
        match prim.type_name.as_str() {
            "PhysicsRevoluteJoint" => {
                if let Some((mode, setpoint)) = self.detect_drive(prim, "angular", true) {
                    let lims = self.finite_limits(prim, true);
                    let cid = self.proj.add("motor_rot", canvas_pos);
                    self.proj.rename(cid, &prim.name);
                    self.proj.set(cid, "loc_mode", Value::Choice("Absolute".into()));
                    self.proj.set(cid, "pos", Value::Vec3(joint_pos));
                    self.proj.set(cid, "axis_mode", Value::Choice("Absolute".into()));
                    self.proj.set(cid, "axis", Value::Vec3(joint_axis));
                    self.proj.set(cid, "mode", Value::Choice(mode.into()));
                    self.proj.set(cid, "fn", Value::Func(FnSpec::Const { v: setpoint }));
                    if lims.is_some() {
                        self.proj.set(cid, "guide", Value::Choice("Free".into()));
                    }
                    if let Some(b) = &b1 {
                        self.proj.connect((cid, "rotor"), (b.comp_id, "frame"));
                    }
                    if let Some(b) = &b0 {
                        self.proj.connect((cid, "stator"), (b.comp_id, "frame"));
                    }
                    if let Some((lo, hi)) = lims {
                        let lcid = self.proj.add("revolute", [canvas_pos[0], canvas_pos[1] + 95.0]);
                        self.proj.rename(lcid, &format!("{}_Limits", prim.name));
                        self.proj.set(lcid, "loc_mode", Value::Choice("Absolute".into()));
                        self.proj.set(lcid, "pos", Value::Vec3(joint_pos));
                        self.proj.set(lcid, "axis_mode", Value::Choice("Absolute".into()));
                        self.proj.set(lcid, "axis", Value::Vec3(joint_axis));
                        self.proj.set(lcid, "limits", Value::Bool(true));
                        self.proj.set(lcid, "lim_min", Value::Num(lo));
                        self.proj.set(lcid, "lim_max", Value::Num(hi));
                        if let Some(b) = &b1 {
                            self.proj.connect((lcid, "A"), (b.comp_id, "frame"));
                        }
                        if let Some(b) = &b0 {
                            self.proj.connect((lcid, "B"), (b.comp_id, "frame"));
                        }
                    }
                    return;
                }
                let cid = self.proj.add("revolute", canvas_pos);
                self.proj.rename(cid, &prim.name);
                self.proj.set(cid, "loc_mode", Value::Choice("Absolute".into()));
                self.proj.set(cid, "pos", Value::Vec3(joint_pos));
                self.proj.set(cid, "axis_mode", Value::Choice("Absolute".into()));
                self.proj.set(cid, "axis", Value::Vec3(joint_axis));
                self.apply_limits(prim, cid, true);
                if let Some(b) = &b1 {
                    self.proj.connect((cid, "A"), (b.comp_id, "frame"));
                }
                if let Some(b) = &b0 {
                    self.proj.connect((cid, "B"), (b.comp_id, "frame"));
                }
            }
            "PhysicsPrismaticJoint" => {
                if let Some((mode, setpoint)) = self.detect_drive(prim, "linear", false) {
                    let lims = self.finite_limits(prim, false);
                    let cid = self.proj.add("motor_lin", canvas_pos);
                    self.proj.rename(cid, &prim.name);
                    self.proj.set(cid, "loc_mode", Value::Choice("Absolute".into()));
                    self.proj.set(cid, "pos", Value::Vec3(joint_pos));
                    self.proj.set(cid, "axis_mode", Value::Choice("Absolute".into()));
                    self.proj.set(cid, "axis", Value::Vec3(joint_axis));
                    self.proj.set(cid, "mode", Value::Choice(mode.into()));
                    self.proj.set(cid, "fn", Value::Func(FnSpec::Const { v: setpoint }));
                    if lims.is_some() {
                        self.proj.set(cid, "guide", Value::Choice("Free".into()));
                    }
                    if let Some(b) = &b1 {
                        self.proj.connect((cid, "slider"), (b.comp_id, "frame"));
                    }
                    if let Some(b) = &b0 {
                        self.proj.connect((cid, "guide"), (b.comp_id, "frame"));
                    }
                    if let Some((lo, hi)) = lims {
                        let lcid = self.proj.add("prismatic", [canvas_pos[0], canvas_pos[1] + 95.0]);
                        self.proj.rename(lcid, &format!("{}_Limits", prim.name));
                        self.proj.set(lcid, "loc_mode", Value::Choice("Absolute".into()));
                        self.proj.set(lcid, "pos", Value::Vec3(joint_pos));
                        self.proj.set(lcid, "axis_mode", Value::Choice("Absolute".into()));
                        self.proj.set(lcid, "axis", Value::Vec3(joint_axis));
                        self.proj.set(lcid, "limits", Value::Bool(true));
                        self.proj.set(lcid, "lim_min", Value::Num(lo));
                        self.proj.set(lcid, "lim_max", Value::Num(hi));
                        if let Some(b) = &b1 {
                            self.proj.connect((lcid, "A"), (b.comp_id, "frame"));
                        }
                        if let Some(b) = &b0 {
                            self.proj.connect((lcid, "B"), (b.comp_id, "frame"));
                        }
                    }
                    return;
                }
                let cid = self.proj.add("prismatic", canvas_pos);
                self.proj.rename(cid, &prim.name);
                self.proj.set(cid, "loc_mode", Value::Choice("Absolute".into()));
                self.proj.set(cid, "pos", Value::Vec3(joint_pos));
                self.proj.set(cid, "axis_mode", Value::Choice("Absolute".into()));
                self.proj.set(cid, "axis", Value::Vec3(joint_axis));
                self.apply_limits(prim, cid, false);
                if let Some(b) = &b1 {
                    self.proj.connect((cid, "A"), (b.comp_id, "frame"));
                }
                if let Some(b) = &b0 {
                    self.proj.connect((cid, "B"), (b.comp_id, "frame"));
                }
            }
            "PhysicsSphericalJoint" => {
                let cid = self.proj.add("spherical", canvas_pos);
                self.proj.rename(cid, &prim.name);
                self.proj.set(cid, "loc_mode", Value::Choice("Absolute".into()));
                self.proj.set(cid, "pos", Value::Vec3(joint_pos));
                if let Some(b) = &b1 {
                    self.proj.connect((cid, "A"), (b.comp_id, "frame"));
                }
                if let Some(b) = &b0 {
                    self.proj.connect((cid, "B"), (b.comp_id, "frame"));
                }
            }
            "PhysicsFixedJoint" => {
                let cid = self.proj.add("fixed_joint", canvas_pos);
                self.proj.rename(cid, &prim.name);
                self.proj.set(cid, "loc_mode", Value::Choice("Absolute".into()));
                self.proj.set(cid, "pos", Value::Vec3(joint_pos));
                if let Some(b) = &b1 {
                    self.proj.connect((cid, "A"), (b.comp_id, "frame"));
                }
                if let Some(b) = &b0 {
                    self.proj.connect((cid, "B"), (b.comp_id, "frame"));
                }
            }
            "PhysicsDistanceJoint" => {
                // `body0` <-> `B` (anchor `p0_w` -> `pb`), `body1` <-> `A` (anchor `p1_w` -> `pa`).
                let min_raw = prim.attr_val("physics:minDistance").and_then(UsdValue::as_f64);
                let max_raw = prim.attr_val("physics:maxDistance").and_then(UsdValue::as_f64);
                // Per UsdPhysics spec, negative values disable the corresponding distance limit.
                if min_raw.is_some_and(|v| v < 0.0) && max_raw.is_some_and(|v| v < 0.0) {
                    return;
                }
                let d_min = min_raw.filter(|v| v.is_finite() && *v >= 0.0).map(|v| v * self.unit_scale);
                let d_max = max_raw.filter(|v| v.is_finite() && *v >= 0.0).map(|v| v * self.unit_scale);
                let d_init = v3_norm(v3_sub(p1_w, p0_w));

                let emit_rigid_distance = |proj: &mut Project| {
                    let cid = proj.add("distance", canvas_pos);
                    proj.rename(cid, &prim.name);
                    proj.set(cid, "pt_mode", Value::Choice("Absolute".into()));
                    proj.set(cid, "pa", Value::Vec3(p1_w));
                    proj.set(cid, "pb", Value::Vec3(p0_w));
                    if let Some(b) = &b1 {
                        proj.connect((cid, "A"), (b.comp_id, "frame"));
                    }
                    if let Some(b) = &b0 {
                        proj.connect((cid, "B"), (b.comp_id, "frame"));
                    }
                };

                match (d_min, d_max) {
                    (None, None) => emit_rigid_distance(self.proj),
                    (Some(lo), Some(hi)) if (hi - lo).abs() <= 1e-6 * hi.max(1.0) => {
                        let target = 0.5 * (lo + hi);
                        if target <= 1e-9 {
                            let cid = self.proj.add("spherical", canvas_pos);
                            self.proj.rename(cid, &prim.name);
                            self.proj.set(cid, "loc_mode", Value::Choice("Absolute".into()));
                            self.proj.set(cid, "pos", Value::Vec3(p0_w));
                            if let Some(b) = &b1 {
                                self.proj.connect((cid, "A"), (b.comp_id, "frame"));
                            }
                            if let Some(b) = &b0 {
                                self.proj.connect((cid, "B"), (b.comp_id, "frame"));
                            }
                        } else if (d_init - target).abs() <= 1e-6 * target.max(1.0) {
                            emit_rigid_distance(self.proj);
                        } else {
                            // Imposed distance differs from initial anchor separation: enforce via stiff TSDA rest length.
                            let cid = self.proj.add("tsda", canvas_pos);
                            self.proj.rename(cid, &prim.name);
                            self.proj.set(cid, "pt_mode", Value::Choice("Absolute".into()));
                            self.proj.set(cid, "pa", Value::Vec3(p1_w));
                            self.proj.set(cid, "pb", Value::Vec3(p0_w));
                            self.proj.set(cid, "law", Value::Choice("Linear".into()));
                            self.proj.set(cid, "k", Value::Num(1.0e5));
                            self.proj.set(cid, "c", Value::Num(50.0));
                            self.proj.set(cid, "l0", Value::Num(target));
                            if let Some(b) = &b1 {
                                self.proj.connect((cid, "A"), (b.comp_id, "frame"));
                            }
                            if let Some(b) = &b0 {
                                self.proj.connect((cid, "B"), (b.comp_id, "frame"));
                            }
                        }
                    }
                    (lo_opt, hi_opt) => {
                        // One-sided or finite-interval distance limit [lo, hi]: model via deadband nonlinear TSDA.
                        // `TableSpring` evaluates `F = -f(l - l0) - c*v` where `F > 0` pushes A and B apart, so
                        // `f(l) < 0` for `l < lo` (repulsive) and `f(l) > 0` for `l > hi` (attractive).
                        let k = 1.0e5;
                        let mut pts: Vec<[f64; 2]> = Vec::new();
                        match (lo_opt, hi_opt) {
                            (Some(lo), Some(hi)) if lo < hi => {
                                let span = hi.max(1.0) * 10.0;
                                if lo > 1e-12 {
                                    pts.push([0.0, -k * lo]);
                                    pts.push([lo, 0.0]);
                                } else {
                                    pts.push([0.0, 0.0]);
                                }
                                pts.push([hi, 0.0]);
                                pts.push([hi + span, k * span]);
                            }
                            (None, Some(hi)) => {
                                let span = hi.max(1.0) * 10.0;
                                if hi > 1e-12 {
                                    pts.push([0.0, 0.0]);
                                    pts.push([hi, 0.0]);
                                    pts.push([hi + span, k * span]);
                                } else {
                                    pts.push([0.0, 0.0]);
                                    pts.push([span, k * span]);
                                }
                            }
                            (Some(lo), None) if lo > 1e-12 => {
                                let span = lo.max(1.0) * 10.0;
                                pts.push([0.0, -k * lo]);
                                pts.push([lo, 0.0]);
                                pts.push([lo + span, 0.0]);
                            }
                            _ => return,
                        }
                        let cid = self.proj.add("tsda", canvas_pos);
                        self.proj.rename(cid, &prim.name);
                        self.proj.set(cid, "pt_mode", Value::Choice("Absolute".into()));
                        self.proj.set(cid, "pa", Value::Vec3(p1_w));
                        self.proj.set(cid, "pb", Value::Vec3(p0_w));
                        self.proj.set(cid, "law", Value::Choice("Nonlinear table".into()));
                        self.proj.set(cid, "c", Value::Num(5.0));
                        self.proj.set(cid, "l0", Value::Num(0.0));
                        self.proj.set(cid, "f_defl", Value::Func(FnSpec::Table { pts }));
                        if let Some(b) = &b1 {
                            self.proj.connect((cid, "A"), (b.comp_id, "frame"));
                        }
                        if let Some(b) = &b0 {
                            self.proj.connect((cid, "B"), (b.comp_id, "frame"));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn finite_limits(&self, prim: &UsdPrim, is_angular: bool) -> Option<(f64, f64)> {
        let lo_raw = prim.attr_val("physics:lowerLimit").and_then(UsdValue::as_f64);
        let hi_raw = prim.attr_val("physics:upperLimit").and_then(UsdValue::as_f64);
        let lo_fin = lo_raw.filter(|v| v.is_finite());
        let hi_fin = hi_raw.filter(|v| v.is_finite());
        if lo_fin.is_none() && hi_fin.is_none() {
            return None;
        }
        let conv = |v: f64| if is_angular { v.to_radians() } else { v * self.unit_scale };
        let lo = lo_fin.map(conv).unwrap_or(if is_angular { -std::f64::consts::TAU } else { -1e3 });
        let hi = hi_fin.map(conv).unwrap_or(if is_angular { std::f64::consts::TAU } else { 1e3 });
        (lo <= hi).then_some((lo, hi))
    }

    fn apply_limits(&mut self, prim: &UsdPrim, cid: u32, is_angular: bool) {
        if let Some((lo, hi)) = self.finite_limits(prim, is_angular) {
            self.proj.set(cid, "limits", Value::Bool(true));
            self.proj.set(cid, "lim_min", Value::Num(lo));
            self.proj.set(cid, "lim_max", Value::Num(hi));
        }
    }

    /// Detects `PhysicsDriveAPI:<ns>` and returns `(omp_mode, setpoint_in_SI)` when active.
    fn detect_drive(&self, prim: &UsdPrim, ns: &str, is_angular: bool) -> Option<(&'static str, f64)> {
        let schema = format!("PhysicsDriveAPI:{ns}");
        let prefix = format!("drive:{ns}:physics:");
        let has_drive = prim.has_api(&schema) || prim.attrs.keys().any(|k| k.starts_with(&prefix));
        if !has_drive {
            return None;
        }
        let get = |name: &str| prim.attr_val(&format!("{prefix}{name}")).and_then(UsdValue::as_f64);
        let stiff = get("stiffness").unwrap_or(0.0);
        let damp = get("damping").unwrap_or(0.0);
        let tpos = get("targetPosition").unwrap_or(0.0);
        let tvel = get("targetVelocity").unwrap_or(0.0);
        let max_f = get("maxForce").unwrap_or(0.0);
        let conv = |v: f64| if is_angular { v.to_radians() } else { v * self.unit_scale };

        if stiff > 0.0 {
            return Some((if is_angular { "Angle" } else { "Position" }, conv(tpos)));
        }
        if damp > 0.0 {
            return Some(("Speed", conv(tvel)));
        }
        if let Some(mode_s) = prim.custom_data("omp:motorMode").and_then(UsdValue::as_str) {
            let v = prim.custom_data("omp:motorValue").and_then(UsdValue::as_f64).unwrap_or(max_f);
            if mode_s == "Torque" && is_angular {
                return Some(("Torque", v));
            }
            if mode_s == "Force" && !is_angular {
                return Some(("Force", v));
            }
        }
        if max_f.is_finite() && max_f > 0.0 {
            let f_scale = if is_angular { self.mass_scale * self.unit_scale * self.unit_scale } else { self.mass_scale * self.unit_scale };
            return Some((if is_angular { "Torque" } else { "Force" }, max_f * f_scale));
        }
        None
    }
}

/// Parses an ASCII `.usda` `UsdPhysics` string and converts it into an OMP [`Project`].
pub fn import_usd_physics_str(usda: &str) -> Result<Project, String> {
    let stage = parse_usda(usda)?;
    let mut proj = Project::default();
    if let Some(UsdValue::Dict(d)) = stage.metadata.get("customLayerData")
        && let Some(src) = d.get("source").and_then(UsdValue::as_str)
        && !src.is_empty()
    {
        proj.name = src.to_string();
    } else if let Some(dp) = &stage.default_prim {
        proj.name = dp.clone();
    }
    if let Some(doc) = &stage.doc {
        proj.description = doc.clone();
    }

    let mut materials = HashMap::new();
    for p in &stage.prims {
        collect_materials(p, &mut materials);
    }

    let q_stage = stage_to_zup_quat(&stage.up_axis);
    let mut ctx = ImportCtx {
        proj: &mut proj,
        q_stage,
        unit_scale: stage.meters_per_unit,
        mass_scale: stage.kilograms_per_unit,
        materials,
        bodies: HashMap::new(),
        body_count: 0,
        joint_count: 0,
        up_axis: stage.up_axis.clone(),
    };

    for p in &stage.prims {
        ctx.walk_scene_and_bodies(p, mat4_id(), false);
    }
    for p in &stage.prims {
        ctx.walk_joints(p);
    }

    Ok(proj)
}

/// Reads an ASCII `.usda` `UsdPhysics` file from disk and converts it into an OMP [`Project`].
pub fn import_usd_physics_file(path: &Path) -> Result<Project, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut proj = import_usd_physics_str(&text)?;
    if proj.name == "untitled" || proj.name == "World" {
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            proj.name = stem.to_string();
        }
    }
    Ok(proj)
}

// --------------------------------------------------------------------------- Tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::eval::{EvaluatedPrimitive, case_env};
    use crate::usd_export::write_usd_physics_usda;

    fn get_num(p: &Project, name: &str, key: &str) -> f64 {
        let c = p.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("missing comp '{name}'"));
        match c.params.get(key) {
            Some(Value::Num(v)) => *v,
            other => panic!("{name}.{key} expected Num, got {other:?}"),
        }
    }

    fn get_vec3(p: &Project, name: &str, key: &str) -> [f64; 3] {
        let c = p.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("missing comp '{name}'"));
        match c.params.get(key) {
            Some(Value::Vec3(v)) => *v,
            other => panic!("{name}.{key} expected Vec3, got {other:?}"),
        }
    }

    fn get_bool(p: &Project, name: &str, key: &str) -> bool {
        let c = p.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("missing comp '{name}'"));
        match c.params.get(key) {
            Some(Value::Bool(b)) => *b,
            other => panic!("{name}.{key} expected Bool, got {other:?}"),
        }
    }

    fn get_choice(p: &Project, name: &str, key: &str) -> String {
        let c = p.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("missing comp '{name}'"));
        match c.params.get(key) {
            Some(Value::Choice(s)) => s.clone(),
            other => panic!("{name}.{key} expected Choice, got {other:?}"),
        }
    }

    fn assert_v3_close(a: [f64; 3], b: [f64; 3], tol: f64, label: &str) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() <= tol, "{label}[{k}]: got {}, expected {} (tol {tol})", a[k], b[k]);
        }
    }

    #[test]
    fn roundtrip_pendulum_preserves_bodies_joints_limits_and_gravity() {
        let mut proj = Project::default();
        proj.name = "Pendulum".into();
        proj.study.gravity = [0.0, 0.0, -9.80665];

        let floor = proj.add("floor", [0.0, 0.0]);
        proj.rename(floor, "Floor");
        proj.set(floor, "friction", Value::Num(0.6));
        proj.set(floor, "restitution", Value::Num(0.25));

        let bob = proj.add("body", [180.0, 0.0]);
        proj.rename(bob, "Bob");
        let sph = sphere("BobSphere", [0.0; 3], 0.12);
        let old_gid = proj.comp(bob).and_then(|c| c.geom.as_ref().map(|g| g.asset_id));
        let aid = proj.add_geometry(sph);
        proj.bind_geometry(bob, aid, None, None);
        if let Some(old) = old_gid {
            proj.geometries.retain(|g| g.id != old);
        }
        proj.set(bob, "mass_mode", Value::Choice("Given mass, COM and inertia".into()));
        proj.set(bob, "mass", Value::Num(3.2));
        proj.set(bob, "com", Value::Vec3([0.0, 0.0, -0.02]));
        proj.set(bob, "inertia", Value::Vec3([0.04, 0.05, 0.03]));
        proj.set(bob, "inertia_xy", Value::Vec3([0.002, -0.001, 0.003]));
        proj.set(bob, "pos", Value::Vec3([0.5, 0.0, 0.8]));
        proj.set(bob, "rot", Value::Vec3([10.0, -15.0, 25.0]));
        proj.set(bob, "vel", Value::Vec3([0.2, -0.1, 0.0]));
        proj.set(bob, "angvel", Value::Vec3([0.0, 1.25, 0.0]));
        proj.set(bob, "collide", Value::Bool(true));
        proj.set(bob, "friction", Value::Num(0.35));
        proj.set(bob, "restitution", Value::Num(0.7));

        let pivot = proj.add("revolute", [180.0, 160.0]);
        proj.rename(pivot, "Pivot");
        proj.set(pivot, "loc_mode", Value::Choice("Absolute".into()));
        proj.set(pivot, "pos", Value::Vec3([0.0, 0.0, 0.8]));
        proj.set(pivot, "axis", Value::Vec3([0.0, 1.0, 0.0]));
        proj.set(pivot, "limits", Value::Bool(true));
        proj.set(pivot, "lim_min", Value::Num(-1.0472));
        proj.set(pivot, "lim_max", Value::Num(1.0472));
        proj.connect((pivot, "A"), (bob, "frame"));

        let usda = write_usd_physics_usda(&proj).expect("export pendulum");
        let rt = import_usd_physics_str(&usda).expect("import pendulum");

        assert_eq!(rt.name, "Pendulum");
        assert_v3_close(rt.study.gravity, [0.0, 0.0, -9.80665], 1e-6, "gravity");

        // Floor
        let f_comp = rt.components.iter().find(|c| c.name == "Floor").expect("Floor");
        assert_eq!(f_comp.kind, "floor");
        assert!((get_num(&rt, "Floor", "friction") - 0.6).abs() < 1e-6);
        assert!((get_num(&rt, "Floor", "restitution") - 0.25).abs() < 1e-6);

        // Bob mass, inertia tensor (including off-diagonal products), pose, velocities, collider
        assert!((get_num(&rt, "Bob", "mass") - 3.2).abs() < 1e-6);
        assert_v3_close(get_vec3(&rt, "Bob", "com"), [0.0, 0.0, -0.02], 1e-6, "Bob.com");
        assert_v3_close(get_vec3(&rt, "Bob", "inertia"), [0.04, 0.05, 0.03], 1e-5, "Bob.inertia");
        assert_v3_close(get_vec3(&rt, "Bob", "inertia_xy"), [0.002, -0.001, 0.003], 1e-5, "Bob.inertia_xy");
        assert_v3_close(get_vec3(&rt, "Bob", "pos"), [0.5, 0.0, 0.8], 1e-6, "Bob.pos");
        assert_v3_close(get_vec3(&rt, "Bob", "rot"), [10.0, -15.0, 25.0], 1e-4, "Bob.rot");
        assert_v3_close(get_vec3(&rt, "Bob", "vel"), [0.2, -0.1, 0.0], 1e-6, "Bob.vel");
        assert_v3_close(get_vec3(&rt, "Bob", "angvel"), [0.0, 1.25, 0.0], 1e-6, "Bob.angvel");
        assert!(get_bool(&rt, "Bob", "collide"));
        assert!((get_num(&rt, "Bob", "friction") - 0.35).abs() < 1e-6);
        assert!((get_num(&rt, "Bob", "restitution") - 0.7).abs() < 1e-6);

        // Verify sphere geometry round-tripped
        let bob_c = rt.components.iter().find(|c| c.name == "Bob").unwrap();
        let asset = rt.geometry(bob_c.geom.as_ref().unwrap().asset_id).unwrap();
        let env = case_env(&rt.cases, 0);
        match asset.single_primitive(&env).unwrap() {
            Some(EvaluatedPrimitive::Sphere { radius, .. }) => assert!((radius - 0.12).abs() < 1e-6),
            other => panic!("expected Sphere primitive, got {other:?}"),
        }

        // Pivot joint + limits + connection to Bob
        let piv = rt.components.iter().find(|c| c.name == "Pivot").expect("Pivot");
        assert_eq!(piv.kind, "revolute");
        assert_v3_close(get_vec3(&rt, "Pivot", "pos"), [0.0, 0.0, 0.8], 1e-6, "Pivot.pos");
        assert_v3_close(get_vec3(&rt, "Pivot", "axis"), [0.0, 1.0, 0.0], 1e-6, "Pivot.axis");
        assert!(get_bool(&rt, "Pivot", "limits"));
        assert!((get_num(&rt, "Pivot", "lim_min") - (-1.0472)).abs() < 1e-5);
        assert!((get_num(&rt, "Pivot", "lim_max") - 1.0472).abs() < 1e-5);
        assert!(rt.connections.iter().any(|cn| (cn.a.comp == piv.id && cn.b.comp == bob_c.id) || (cn.b.comp == piv.id && cn.a.comp == bob_c.id)));
    }

    #[test]
    fn roundtrip_two_link_robot_arm_with_drives_and_joints() {
        let mut proj = Project::default();
        proj.name = "TwoLinkArm".into();
        proj.study.gravity = [0.0, 0.0, -9.81];

        // Fixed Base
        let base = proj.add("body", [0.0, 0.0]);
        proj.rename(base, "Base");
        proj.set(base, "fixed", Value::Bool(true));
        proj.set(base, "mass_mode", Value::Choice("Given mass and inertia".into()));
        proj.set(base, "mass", Value::Num(10.0));
        proj.set(base, "inertia", Value::Vec3([0.2, 0.2, 0.2]));
        proj.set(base, "pos", Value::Vec3([0.0, 0.0, 0.05]));

        // Link 1 (cylinder along X)
        let l1 = proj.add("body", [180.0, 0.0]);
        proj.rename(l1, "Link1");
        let cyl = cylinder("Link1Cyl", [-0.25, 0.0, 0.0], [0.25, 0.0, 0.0], 0.03);
        let old1 = proj.comp(l1).and_then(|c| c.geom.as_ref().map(|g| g.asset_id));
        let aid1 = proj.add_geometry(cyl);
        proj.bind_geometry(l1, aid1, None, None);
        if let Some(old) = old1 {
            proj.geometries.retain(|g| g.id != old);
        }
        proj.set(l1, "mass_mode", Value::Choice("Given mass and inertia".into()));
        proj.set(l1, "mass", Value::Num(1.5));
        proj.set(l1, "inertia", Value::Vec3([0.01, 0.035, 0.035]));
        proj.set(l1, "pos", Value::Vec3([0.25, 0.0, 0.1]));

        // Link 2 (box)
        let l2 = proj.add("body", [360.0, 0.0]);
        proj.rename(l2, "Link2");
        proj.set(l2, "mass_mode", Value::Choice("Given mass and inertia".into()));
        proj.set(l2, "mass", Value::Num(1.0));
        proj.set(l2, "inertia", Value::Vec3([0.008, 0.02, 0.02]));
        proj.set(l2, "pos", Value::Vec3([0.75, 0.0, 0.1]));

        // End effector (fixed to Link 2) + slider (prismatic driven)
        let ee = proj.add("body", [540.0, 0.0]);
        proj.rename(ee, "EndEffector");
        proj.set(ee, "mass_mode", Value::Choice("Given mass and inertia".into()));
        proj.set(ee, "mass", Value::Num(0.4));
        proj.set(ee, "inertia", Value::Vec3([0.002, 0.002, 0.002]));
        proj.set(ee, "pos", Value::Vec3([1.0, 0.0, 0.1]));

        let finger = proj.add("body", [720.0, 0.0]);
        proj.rename(finger, "GripperFinger");
        proj.set(finger, "mass_mode", Value::Choice("Given mass and inertia".into()));
        proj.set(finger, "mass", Value::Num(0.15));
        proj.set(finger, "inertia", Value::Vec3([0.001, 0.001, 0.001]));
        proj.set(finger, "pos", Value::Vec3([1.0, 0.05, 0.1]));

        // Shoulder: rotary motor (Angle = 0.75 rad) between Link1 and Base about Z
        let j1 = proj.add("motor_rot", [90.0, 180.0]);
        proj.rename(j1, "ShoulderDrive");
        proj.set(j1, "loc_mode", Value::Choice("Absolute".into()));
        proj.set(j1, "pos", Value::Vec3([0.0, 0.0, 0.1]));
        proj.set(j1, "axis", Value::Vec3([0.0, 0.0, 1.0]));
        proj.set(j1, "mode", Value::Choice("Angle".into()));
        proj.set(j1, "fn", Value::Func(FnSpec::Const { v: 0.75 }));
        proj.connect((j1, "rotor"), (l1, "frame"));
        proj.connect((j1, "stator"), (base, "frame"));

        // Elbow: rotary motor (Speed = -1.2 rad/s) between Link2 and Link1 about Z
        let j2 = proj.add("motor_rot", [270.0, 180.0]);
        proj.rename(j2, "ElbowDrive");
        proj.set(j2, "loc_mode", Value::Choice("Absolute".into()));
        proj.set(j2, "pos", Value::Vec3([0.5, 0.0, 0.1]));
        proj.set(j2, "axis", Value::Vec3([0.0, 0.0, 1.0]));
        proj.set(j2, "mode", Value::Choice("Speed".into()));
        proj.set(j2, "fn", Value::Func(FnSpec::Const { v: -1.2 }));
        proj.connect((j2, "rotor"), (l2, "frame"));
        proj.connect((j2, "stator"), (l1, "frame"));

        // Wrist: fixed joint between EndEffector and Link2
        let j3 = proj.add("fixed_joint", [450.0, 180.0]);
        proj.rename(j3, "WristWeld");
        proj.set(j3, "loc_mode", Value::Choice("Absolute".into()));
        proj.set(j3, "pos", Value::Vec3([0.95, 0.0, 0.1]));
        proj.connect((j3, "A"), (ee, "frame"));
        proj.connect((j3, "B"), (l2, "frame"));

        // Gripper: linear actuator (Position = 0.03 m) between Finger and EndEffector along Y
        let j4 = proj.add("motor_lin", [630.0, 180.0]);
        proj.rename(j4, "GripperDrive");
        proj.set(j4, "loc_mode", Value::Choice("Absolute".into()));
        proj.set(j4, "pos", Value::Vec3([1.0, 0.0, 0.1]));
        proj.set(j4, "axis", Value::Vec3([0.0, 1.0, 0.0]));
        proj.set(j4, "mode", Value::Choice("Position".into()));
        proj.set(j4, "fn", Value::Func(FnSpec::Const { v: 0.03 }));
        proj.connect((j4, "slider"), (finger, "frame"));
        proj.connect((j4, "guide"), (ee, "frame"));

        // Tie rod: distance constraint between Base and Link2
        let tie = proj.add("distance", [270.0, 320.0]);
        proj.rename(tie, "TieRod");
        proj.set(tie, "pt_mode", Value::Choice("Absolute".into()));
        proj.set(tie, "pa", Value::Vec3([0.0, 0.1, 0.05]));
        proj.set(tie, "pb", Value::Vec3([0.75, 0.1, 0.1]));
        proj.connect((tie, "A"), (base, "frame"));
        proj.connect((tie, "B"), (l2, "frame"));

        let usda = write_usd_physics_usda(&proj).expect("export 2-link arm");
        let rt = import_usd_physics_str(&usda).expect("import 2-link arm");

        assert!(get_bool(&rt, "Base", "fixed"));
        assert!(!get_bool(&rt, "Link1", "fixed"));
        assert!((get_num(&rt, "Link1", "mass") - 1.5).abs() < 1e-6);
        assert!((get_num(&rt, "Link2", "mass") - 1.0).abs() < 1e-6);
        assert_v3_close(get_vec3(&rt, "Link1", "pos"), [0.25, 0.0, 0.1], 1e-6, "Link1.pos");
        assert_v3_close(get_vec3(&rt, "Link2", "pos"), [0.75, 0.0, 0.1], 1e-6, "Link2.pos");

        // Shoulder Angle motor (verify rotor -> Link1, stator -> Base per body1/body0 spec)
        let s_comp = rt.components.iter().find(|c| c.name == "ShoulderDrive").expect("ShoulderDrive");
        let base_c = rt.components.iter().find(|c| c.name == "Base").expect("Base");
        let l1_c = rt.components.iter().find(|c| c.name == "Link1").expect("Link1");
        assert!(rt.connections.iter().any(|cn| (cn.a.comp == s_comp.id && cn.a.interface == "rotor" && cn.b.comp == l1_c.id)
            || (cn.b.comp == s_comp.id && cn.b.interface == "rotor" && cn.a.comp == l1_c.id)));
        assert!(rt.connections.iter().any(|cn| (cn.a.comp == s_comp.id && cn.a.interface == "stator" && cn.b.comp == base_c.id)
            || (cn.b.comp == s_comp.id && cn.b.interface == "stator" && cn.a.comp == base_c.id)));
        assert_eq!(s_comp.kind, "motor_rot");
        assert_eq!(get_choice(&rt, "ShoulderDrive", "mode"), "Angle");
        assert_v3_close(get_vec3(&rt, "ShoulderDrive", "pos"), [0.0, 0.0, 0.1], 1e-6, "Shoulder.pos");
        assert_v3_close(get_vec3(&rt, "ShoulderDrive", "axis"), [0.0, 0.0, 1.0], 1e-6, "Shoulder.axis");
        if let Some(Value::Func(f)) = s_comp.params.get("fn") {
            assert!((f.eval(0.0) - 0.75).abs() < 1e-5, "got {}", f.eval(0.0));
        } else {
            panic!("missing fn on ShoulderDrive");
        }

        // Elbow Speed motor
        let e_comp = rt.components.iter().find(|c| c.name == "ElbowDrive").expect("ElbowDrive");
        assert_eq!(e_comp.kind, "motor_rot");
        assert_eq!(get_choice(&rt, "ElbowDrive", "mode"), "Speed");
        if let Some(Value::Func(f)) = e_comp.params.get("fn") {
            assert!((f.eval(0.0) - (-1.2)).abs() < 1e-5, "got {}", f.eval(0.0));
        } else {
            panic!("missing fn on ElbowDrive");
        }

        // Wrist fixed joint
        let w_comp = rt.components.iter().find(|c| c.name == "WristWeld").expect("WristWeld");
        assert_eq!(w_comp.kind, "fixed_joint");
        assert_v3_close(get_vec3(&rt, "WristWeld", "pos"), [0.95, 0.0, 0.1], 1e-6, "Wrist.pos");

        // Gripper linear motor
        let g_comp = rt.components.iter().find(|c| c.name == "GripperDrive").expect("GripperDrive");
        assert_eq!(g_comp.kind, "motor_lin");
        assert_eq!(get_choice(&rt, "GripperDrive", "mode"), "Position");
        assert_v3_close(get_vec3(&rt, "GripperDrive", "axis"), [0.0, 1.0, 0.0], 1e-6, "Gripper.axis");
        if let Some(Value::Func(f)) = g_comp.params.get("fn") {
            assert!((f.eval(0.0) - 0.03).abs() < 1e-5);
        } else {
            panic!("missing fn on GripperDrive");
        }

        // Distance tie rod
        let t_comp = rt.components.iter().find(|c| c.name == "TieRod").expect("TieRod");
        assert_eq!(t_comp.kind, "distance");
        assert_v3_close(get_vec3(&rt, "TieRod", "pa"), [0.0, 0.1, 0.05], 1e-6, "TieRod.pa");
        assert_v3_close(get_vec3(&rt, "TieRod", "pb"), [0.75, 0.1, 0.1], 1e-6, "TieRod.pb");
    }

    #[test]
    fn import_external_yup_usd_physics_scene() {
        let external_usda = r#"#usda 1.0
(
    defaultPrim = "Scene"
    upAxis = "Y"
    metersPerUnit = 1
    doc = "External Y-up UsdPhysics scene"
)

def Xform "Scene"
{
    # Gravity downward along -Y
    def PhysicsScene "PhysScene"
    {
        vector3f physics:gravityDirection = (0, -1, 0)
        float physics:gravityMagnitude = 9.81
    }

    def Material "RubberMat" (
        prepend apiSchemas = ["PhysicsMaterialAPI"]
    )
    {
        float physics:staticFriction = 0.85
        float physics:dynamicFriction = 0.8
        float physics:restitution = 0.4
    }

    def Xform "PendulumBob" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        double3 xformOp:translate = (0, 1.0, 0.5)
        quatf xformOp:orient = (1, 0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]
        float physics:mass = 2.0
        float3 physics:diagonalInertia = (0.02, 0.02, 0.02)
        vector3f physics:velocity = (1.0, 0.0, 0.0)
        vector3f physics:angularVelocity = (0, 0, 180)

        def Capsule "BodyCollider" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.1
            double height = 0.4
            uniform token axis = "Y"
            rel material:binding:physics = </Scene/RubberMat>
        }
    }

    def Mesh "StaticRamp" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        int[] faceVertexCounts = [3, 3]
        int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
        point3f[] points = [(-1, 0, -1), (1, 0, -1), (1, 0.2, 1), (-1, 0.2, 1)]
    }

    def PhysicsRevoluteJoint "Hinge"
    {
        rel physics:body1 = </Scene/PendulumBob>
        point3f physics:localPos0 = (0, 1.5, 0.5)
        quatf physics:localRot0 = (1, 0, 0, 0)
        point3f physics:localPos1 = (0, 0.5, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
        uniform token physics:axis = "X"
        float physics:lowerLimit = -45
        float physics:upperLimit = 45
    }

    def PhysicsPrismaticJoint "Slider"
    {
        rel physics:body1 = </Scene/PendulumBob>
        point3f physics:localPos1 = (0, 0, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
        uniform token physics:axis = "Y"
        float physics:lowerLimit = -0.25
        float physics:upperLimit = 0.75
    }
}
"#;

        let proj = import_usd_physics_str(external_usda).expect("import Y-up scene");
        assert_eq!(proj.name, "Scene");
        // Gravity (0, -9.81, 0) in Y-up -> (0, 0, -9.81) in Z-up
        assert_v3_close(proj.study.gravity, [0.0, 0.0, -9.81], 1e-6, "Y-up gravity -> Z-up");

        // PendulumBob: (0, 1.0, 0.5)_Y -> (0, -0.5, 1.0)_Z
        assert_v3_close(get_vec3(&proj, "PendulumBob", "pos"), [0.0, -0.5, 1.0], 1e-6, "Bob pos Y->Z");
        assert!((get_num(&proj, "PendulumBob", "mass") - 2.0).abs() < 1e-6);
        assert_v3_close(get_vec3(&proj, "PendulumBob", "vel"), [1.0, 0.0, 0.0], 1e-6, "Bob vel");
        // angularVelocity (0, 0, 180 deg/s)_Y -> (0, -pi rad/s, 0)_Z
        assert_v3_close(get_vec3(&proj, "PendulumBob", "angvel"), [0.0, -std::f64::consts::PI, 0.0], 1e-5, "Bob angvel");
        // Bound PhysicsMaterialAPI
        assert!(get_bool(&proj, "PendulumBob", "collide"));
        assert!((get_num(&proj, "PendulumBob", "friction") - 0.8).abs() < 1e-6);
        assert!((get_num(&proj, "PendulumBob", "restitution") - 0.4).abs() < 1e-6);
        // Capsule has 3 union features (cylinder + 2 endcap spheres)
        let bob = proj.components.iter().find(|c| c.name == "PendulumBob").unwrap();
        let bob_asset = proj.geometry(bob.geom.as_ref().unwrap().asset_id).unwrap();
        assert_eq!(bob_asset.features.len(), 3);

        // StaticRamp Mesh bbox fallback -> fixed body with Box asset
        assert!(get_bool(&proj, "StaticRamp", "fixed"));
        let ramp = proj.components.iter().find(|c| c.name == "StaticRamp").unwrap();
        let ramp_asset = proj.geometry(ramp.geom.as_ref().unwrap().asset_id).unwrap();
        let env = case_env(&proj.cases, 0);
        match ramp_asset.single_primitive(&env).unwrap() {
            Some(EvaluatedPrimitive::Box { size, .. }) => assert_v3_close(size, [2.0, 0.2, 2.0], 1e-6, "Mesh bbox size"),
            other => panic!("expected Box bbox fallback, got {other:?}"),
        }

        // Hinge: localPos0 (0, 0.5, 0) in Bob -> (0, 1.5, 0.5)_Y -> (0, -0.5, 1.5)_Z; axis X -> X; limits ±45° -> ±π/4
        assert_v3_close(get_vec3(&proj, "Hinge", "pos"), [0.0, -0.5, 1.5], 1e-6, "Hinge pos");
        assert_v3_close(get_vec3(&proj, "Hinge", "axis"), [1.0, 0.0, 0.0], 1e-6, "Hinge axis");
        assert!(get_bool(&proj, "Hinge", "limits"));
        assert!((get_num(&proj, "Hinge", "lim_min") - (-std::f64::consts::FRAC_PI_4)).abs() < 1e-5);
        assert!((get_num(&proj, "Hinge", "lim_max") - std::f64::consts::FRAC_PI_4).abs() < 1e-5);

        // Slider: axis Y in Y-up -> +Z in Z-up; limits [-0.25, 0.75] m
        assert_v3_close(get_vec3(&proj, "Slider", "axis"), [0.0, 0.0, 1.0], 1e-6, "Slider axis Y->Z");
        assert!((get_num(&proj, "Slider", "lim_min") - (-0.25)).abs() < 1e-6);
        assert!((get_num(&proj, "Slider", "lim_max") - 0.75).abs() < 1e-6);
    }

    #[test]
    fn parser_rejects_non_usda_and_handles_quotes_and_inf() {
        assert!(import_usd_physics_str("not a usd file").is_err());
        let doc = r#"#usda 1.0
(
    upAxis = 'Z'
    metersPerUnit = 0.01
)
def Xform 'World' {
    def PhysicsScene 'S' {
        vector3f physics:gravityDirection = (0, 0, -1)
        float physics:gravityMagnitude = 981.0
    }
    def Cube "BoxCm" (
        prepend apiSchemas = ['PhysicsRigidBodyAPI', "PhysicsMassAPI", "PhysicsCollisionAPI"]
    ) {
        double size = 20.0
        double3 xformOp:translate = (100, 0, 50)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        float physics:mass = 4.0
    }
    def PhysicsRevoluteJoint "FreeJoint" {
        rel physics:body1 = </World/BoxCm>
        float physics:lowerLimit = -inf
        float physics:upperLimit = inf
    }
}
"#;
        let proj = import_usd_physics_str(doc).expect("parse cm scene");
        assert_v3_close(proj.study.gravity, [0.0, 0.0, -9.81], 1e-6, "cm gravity");
        assert_v3_close(get_vec3(&proj, "BoxCm", "pos"), [1.0, 0.0, 0.5], 1e-6, "cm pos");
        assert!(!get_bool(&proj, "FreeJoint", "limits"));
    }

    #[test]
    fn xform_ops_reset_invert_euler_com_driven_limits_distance_and_timesamples() {
        let doc = r#"#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Z"
    metersPerUnit = 1
)
def Xform "World" {
    double3 xformOp:translate = (10, 20, 30)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    # !resetXformStack! ignores parent's (10, 20, 30), !invert!xformOp:transform inverts translation (0, 0, -2) -> (0, 0, 2)
    def Cube "ResetBody" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"]
    ) {
        double size = 0.2
        matrix4d xformOp:transform = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, -2, 1) )
        float3 xformOp:rotateZXY = (90, 0, 90)
        float3 xformOp:scale = (2, 1, 1)
        uniform token[] xformOpOrder = ["!resetXformStack!", "!invert!xformOp:transform", "xformOp:rotateZXY", "xformOp:scale"]
        float physics:mass = 3.0
        point3f physics:centerOfMass = (0.1, 0.05, 0)
        double3 xformOp:translate.timeSamples = {
            0: (0, 0, 0),
            1: (99, 99, 99),
            2: (100, 100, 100),
        }
    }

    def Cube "ChildBody" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"]
    ) {
        double size = 0.2
        double3 xformOp:translate = (1, 0, 2)
        uniform token[] xformOpOrder = ["!resetXformStack!", "xformOp:translate"]
        float physics:mass = 1.0
    }

    # Driven joint WITH limits -> motor_rot (guide = Free) + companion revolute with limits
    def PhysicsRevoluteJoint "DrivenLimited" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    ) {
        rel physics:body0 = </World/ResetBody>
        rel physics:body1 = </World/ChildBody>
        uniform token physics:axis = "Z"
        float physics:lowerLimit = -30
        float physics:upperLimit = 60
        float drive:angular:physics:stiffness = 100
        float drive:angular:physics:targetPosition = 15
    }

    # Distance joint with finite range [0.2, 0.8] -> deadband nonlinear TSDA
    def PhysicsDistanceJoint "Tether" {
        rel physics:body0 = </World/ResetBody>
        rel physics:body1 = </World/ChildBody>
        float physics:minDistance = 0.2
        float physics:maxDistance = 0.8
    }
}
"#;
        let proj = import_usd_physics_str(doc).expect("parse advanced usda");
        assert_v3_close(get_vec3(&proj, "ResetBody", "pos"), [0.0, 0.0, 2.0], 1e-6, "reset+invert pos");
        // centerOfMass (0.1, 0.05, 0) scaled by body_scale (2, 1, 1) -> (0.2, 0.05, 0) and preserved without diagonalInertia
        assert_eq!(get_choice(&proj, "ResetBody", "mass_mode"), "Given mass, COM and inertia");
        assert_v3_close(get_vec3(&proj, "ResetBody", "com"), [0.2, 0.05, 0.0], 1e-6, "scaled com");

        // rotateZXY(90, 0, 90): +X -> (Z+90) +Y -> (X+90) +Z -> (Y 0) +Z
        let rot_deg = get_vec3(&proj, "ResetBody", "rot");
        let q = euler_quat(rot_deg);
        assert_v3_close(qrot(q, [1.0, 0.0, 0.0]), [0.0, 0.0, 1.0], 1e-4, "rotateZXY");

        // Driven limited joint: motor_rot has guide = Free, companion revolute has [-30 deg, +60 deg]
        assert_eq!(get_choice(&proj, "DrivenLimited", "guide"), "Free");
        let lim = proj.components.iter().find(|c| c.name == "DrivenLimited_Limits").expect("companion limits joint");
        assert_eq!(lim.kind, "revolute");
        assert!(get_bool(&proj, "DrivenLimited_Limits", "limits"));
        assert!((get_num(&proj, "DrivenLimited_Limits", "lim_min") - (-30.0_f64.to_radians())).abs() < 1e-5);
        assert!((get_num(&proj, "DrivenLimited_Limits", "lim_max") - 60.0_f64.to_radians()).abs() < 1e-5);

        // Distance range -> nonlinear TSDA
        let tether = proj.components.iter().find(|c| c.name == "Tether").expect("Tether");
        assert_eq!(tether.kind, "tsda");
        assert_eq!(get_choice(&proj, "Tether", "law"), "Nonlinear table");
    }
}
