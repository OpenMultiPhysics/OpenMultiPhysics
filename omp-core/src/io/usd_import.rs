//! Pure-Rust OpenUSD (`.usda`, `.usdc`, `.usdz`) `UsdPhysics`, `UsdGeom`, and `UsdShade` importer
//! (zero C++ OpenUSD SDK dependency).
//!
//! Parses ASCII `.usda` layers (`#usda 1.0`), binary Crate `.usdc` layers (`PXR-USDC`, via
//! [`crate::usd_crate`]), and `.usdz` ZIP archives, resolves `subLayers` and `references` /
//! `payload` composition arcs (with cycle detection and depth cap), and converts scenes into an
//! OpenMultiPhysics [`crate::model::Project`].
//!
//! # Supported OpenUSD schemas
//!
//! * Stage metadata: `upAxis` (`"Z"`, `"Y"`, `"X"`), `metersPerUnit` (default `1.0` when omitted),
//!   `kilogramsPerUnit` (default `1.0`), `defaultPrim`, `doc`, `subLayers`, `customLayerData`.
//! * Composition: `subLayers`, `references` / `prepend references`, `payload` (relative disk paths,
//!   in-archive `.usdz` paths, and internal prim references), cycle-safe up to depth 16.
//! * `PhysicsScene`: `physics:gravityDirection`, `physics:gravityMagnitude` -> `project.study.gravity`.
//! * Rigid bodies: `PhysicsRigidBodyAPI` (`physics:rigidBodyEnabled`, `physics:kinematicEnabled`,
//!   `physics:velocity`, `physics:angularVelocity` [deg/s -> rad/s]), `PhysicsMassAPI`
//!   (`physics:mass`, `physics:density`, `physics:diagonalInertia`, `physics:centerOfMass`,
//!   `physics:principalAxes`).
//! * Geometry & Colliders: `PhysicsCollisionAPI` and `PhysicsMaterialAPI` (direct or via
//!   `rel material:binding:physics`) on `Cube`, `Sphere`, `Cylinder`, `Capsule`, `Cone`,
//!   `Plane` / `Quad`, `BasisCurves` (swept tubular meshes), `Points` (instanced sphere meshes),
//!   and real `UsdGeom::Mesh` polygon geometry (fan-triangulated from `faceVertexCounts` +
//!   `faceVertexIndices` + `points`, emitted as embedded `SurfaceImport` [`GeometryAsset`]s, with
//!   authored `extent` proxy fallback for topology-less meshes or unresolved external arcs).
//! * Shading: `UsdShade::Material` / `UsdPreviewSurface` (`inputs:diffuseColor` linear -> sRGB,
//!   `inputs:metallic`, `inputs:roughness`, `inputs:opacity`, `inputs:ior`, `inputs:emissiveColor`)
//!   bound via `rel material:binding` -> OMP [`crate::materials::MaterialDef`] +
//!   [`crate::materials::MaterialAppearance`].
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
use crate::chrono::cad::CadMassProps;
use crate::fmu_export::zipio::{self, ZipEntry};
use crate::geom::convert::{box3d, cone, cylinder, sphere};
use crate::geom::eval::{format_obj_string, mass_props_from_tris};
use crate::geom::{BoolOpOrMod, GeomDim, GeomFeature, GeomOp, GeometryAsset, ImportSource, ParamNum, v3_num};
use crate::materials::{MaterialAppearance, MaterialCategory, MaterialDef, PropLaw};
use crate::model::{FnSpec, Project, Value};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::{FRAC_1_SQRT_2, TAU};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Maximum recursion depth for OpenUSD `subLayers` and `references` / `payload` composition arcs.
const MAX_COMPOSITION_DEPTH: usize = 16;
/// Maximum prim hierarchy traversal depth (guards against stack overflow on deep or malformed trees).
const MAX_PRIM_TREE_DEPTH: usize = 128;
/// Maximum syntactic nesting depth in ASCII `.usda` parser (prims, dicts, tuples, arrays).
const MAX_PARSE_DEPTH: usize = 128;

/// Options controlling how OpenUSD scenes and asset packs are imported into an OMP [`Project`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UsdImportOptions {
    /// When `Some(dir)`, extracted triangle meshes are written once as binary `.stl` files under
    /// `dir/<safe_body_name>.stl` (atomically via temp file + rename) and referenced via
    /// `ImportSource::from_path` instead of base64-encoding ASCII `.obj` payloads into the `Project`.
    pub mesh_cache_dir: Option<PathBuf>,
    /// When `Some(c)`, overrides the `"collide"` parameter of all imported rigid bodies.
    pub default_collide: Option<bool>,
    /// When `true`, omits companion `*_Limits` passive joints on `PhysicsDriveAPI`-actuated joints.
    pub drop_driven_limits: bool,
}

// --------------------------------------------------------------------------- AST

/// Parsed value in an OpenUSD layer (`.usda` or `.usdc`).
#[derive(Clone, Debug, PartialEq)]
pub enum UsdValue {
    Bool(bool),
    Num(f64),
    Str(String),
    Asset(String),
    /// External asset reference with optional target prim path (`@./part.usda@</Part>`).
    AssetRef {
        asset: String,
        prim_path: Option<String>,
    },
    Path(String),
    Tuple(Vec<UsdValue>),
    Array(Vec<UsdValue>),
    /// Compact flat 32-bit integer array (`int[]` such as `faceVertexCounts` / `faceVertexIndices`).
    IntArray(Vec<i32>),
    /// Compact flat 3D float vector array (`point3f[]` / `color3f[]` such as `points` / `displayColor`).
    Vec3Array(Vec<[f32; 3]>),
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
            UsdValue::AssetRef { asset, .. } => Some(asset.as_str()),
            _ => None,
        }
    }

    /// Extracts `(asset_path, optional_prim_path)` from an `Asset`, `AssetRef`, `Path`, or `Str`.
    pub fn as_asset_ref(&self) -> Option<(&str, Option<&str>)> {
        match self {
            UsdValue::AssetRef { asset, prim_path } => Some((asset.as_str(), prim_path.as_deref())),
            UsdValue::Asset(a) | UsdValue::Str(a) => Some((a.as_str(), None)),
            UsdValue::Path(p) => Some(("", Some(p.as_str()))),
            _ => None,
        }
    }

    /// Collects all `(asset_path, optional_prim_path)` entries from a single value or array.
    pub fn as_asset_refs(&self) -> Vec<(String, Option<String>)> {
        match self {
            UsdValue::Array(items) => items
                .iter()
                .filter_map(|v| v.as_asset_ref().map(|(a, p)| (a.to_string(), p.map(str::to_string))))
                .collect(),
            other => {
                other.as_asset_ref().map(|(a, p)| vec![(a.to_string(), p.map(str::to_string))]).unwrap_or_default()
            }
        }
    }

    pub fn as_vec3(&self) -> Option<[f64; 3]> {
        match self {
            UsdValue::Tuple(v) if v.len() == 3 => Some([v[0].as_f64()?, v[1].as_f64()?, v[2].as_f64()?]),
            UsdValue::Vec3Array(v) if v.len() == 1 => Some([v[0][0] as f64, v[0][1] as f64, v[0][2] as f64]),
            _ => None,
        }
    }

    pub fn as_quat(&self) -> Option<[f64; 4]> {
        match self {
            UsdValue::Tuple(v) if v.len() == 4 => {
                Some([v[0].as_f64()?, v[1].as_f64()?, v[2].as_f64()?, v[3].as_f64()?])
            }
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
    FastIntArray(Vec<i32>),
    FastVec3Array(Vec<[f32; 3]>),
    FastSkippedArray,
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

#[inline]
fn skip_ws_and_comments(bytes: &[u8], i: &mut usize, line: &mut usize) {
    let len = bytes.len();
    while *i < len {
        let b = bytes[*i];
        if b.is_ascii_whitespace() {
            if b == b'\n' {
                *line += 1;
            }
            *i += 1;
        } else if b == b'#' {
            while *i < len && bytes[*i] != b'\n' {
                *i += 1;
            }
        } else if b == b'/' && *i + 1 < len && bytes[*i + 1] == b'/' {
            while *i < len && bytes[*i] != b'\n' {
                *i += 1;
            }
        } else {
            break;
        }
    }
}

/// Skips a bracketed `[ ... ]` slice starting at `bytes[start] == b'['` in O(bytes) with zero heap allocations.
fn skip_bracket_array(bytes: &[u8], start: usize, line: &mut usize) -> Result<usize, String> {
    let start_line = *line;
    let len = bytes.len();
    let mut i = start + 1;
    let mut depth = 1usize;
    while i < len {
        let b = bytes[i];
        match b {
            b'[' => {
                depth += 1;
                i += 1;
            }
            b']' => {
                depth -= 1;
                i += 1;
                if depth == 0 {
                    return Ok(i);
                }
            }
            b'\n' => {
                *line += 1;
                i += 1;
            }
            b'#' => {
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if i + 1 < len && bytes[i + 1] == b'/' => {
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'"' | b'\'' => {
                let q = b;
                i += 1;
                while i < len {
                    let c = bytes[i];
                    if c == b'\\' && i + 1 < len {
                        if bytes[i + 1] == b'\n' {
                            *line += 1;
                        }
                        i += 2;
                    } else if c == q {
                        i += 1;
                        break;
                    } else {
                        if c == b'\n' {
                            *line += 1;
                        }
                        i += 1;
                    }
                }
            }
            _ => i += 1,
        }
    }
    Err(format!("line {start_line}: unclosed '[' array"))
}

/// Parses an integer array `[i32, ...]` directly from `&[u8]` starting at `bytes[start] == b'['`.
/// Returns `None` on unexpected non-integer tokens so the caller can fall back to standard tokenizing.
fn parse_fast_int_array(bytes: &[u8], start: usize, line: &mut usize) -> Option<(Vec<i32>, usize)> {
    let len = bytes.len();
    let mut i = start + 1;
    let mut out: Vec<i32> = Vec::new();
    loop {
        skip_ws_and_comments(bytes, &mut i, line);
        if i >= len {
            return None;
        }
        if bytes[i] == b']' {
            return Some((out, i + 1));
        }
        let mut neg = false;
        if bytes[i] == b'-' {
            neg = true;
            i += 1;
        } else if bytes[i] == b'+' {
            i += 1;
        }
        if i >= len || !bytes[i].is_ascii_digit() {
            return None;
        }
        let mut acc: i64 = 0;
        while i < len && bytes[i].is_ascii_digit() {
            acc = acc.checked_mul(10)?.checked_add((bytes[i] - b'0') as i64)?;
            i += 1;
        }
        // Reject floats / exponents so standard tokenizer handles them
        if i < len && matches!(bytes[i], b'.' | b'e' | b'E') {
            return None;
        }
        let val = if neg { -acc } else { acc };
        if val < i32::MIN as i64 || val > i32::MAX as i64 {
            return None;
        }
        out.push(val as i32);
        skip_ws_and_comments(bytes, &mut i, line);
        if i < len && bytes[i] == b',' {
            i += 1;
        } else if i < len && bytes[i] == b']' {
            return Some((out, i + 1));
        } else {
            return None;
        }
    }
}

#[inline]
fn parse_fast_f32(src: &str, bytes: &[u8], i: &mut usize) -> Option<f32> {
    let len = bytes.len();
    let start = *i;
    if start >= len {
        return None;
    }
    let b = bytes[start];
    if (b == b'-' || b == b'+') && start + 3 < len && &bytes[start + 1..start + 4] == b"inf" {
        *i = start + 4;
        return Some(if b == b'-' { f32::NEG_INFINITY } else { f32::INFINITY });
    }
    if b == b'i' && start + 2 < len && &bytes[start..start + 3] == b"inf" {
        *i = start + 3;
        return Some(f32::INFINITY);
    }
    if b == b'n' && start + 2 < len && &bytes[start..start + 3] == b"nan" {
        *i = start + 3;
        return Some(f32::NAN);
    }
    if b == b'-' || b == b'+' {
        *i += 1;
    }
    let mut any_digit = false;
    while *i < len && bytes[*i].is_ascii_digit() {
        any_digit = true;
        *i += 1;
    }
    if *i < len && bytes[*i] == b'.' {
        *i += 1;
        while *i < len && bytes[*i].is_ascii_digit() {
            any_digit = true;
            *i += 1;
        }
    }
    if !any_digit {
        return None;
    }
    if *i < len && (bytes[*i] == b'e' || bytes[*i] == b'E') {
        *i += 1;
        if *i < len && (bytes[*i] == b'-' || bytes[*i] == b'+') {
            *i += 1;
        }
        let exp_start = *i;
        while *i < len && bytes[*i].is_ascii_digit() {
            *i += 1;
        }
        if *i == exp_start {
            return None;
        }
    }
    src[start..*i].parse::<f32>().ok()
}

/// Parses a `point3f[]` / `color3f[]` array `[(x, y, z), ...]` directly from `&[u8]` into `Vec<[f32; 3]>`.
/// When `first_only` is `true` (used for `primvars:displayColor`), parses the first element and skips the remainder.
/// Returns `None` on unexpected tokens so the caller can fall back cleanly to standard tokenizing.
fn parse_fast_vec3_array(
    src: &str,
    bytes: &[u8],
    start: usize,
    line: &mut usize,
    first_only: bool,
) -> Option<(Vec<[f32; 3]>, usize)> {
    let len = bytes.len();
    let mut i = start + 1;
    let mut out: Vec<[f32; 3]> = Vec::new();
    loop {
        skip_ws_and_comments(bytes, &mut i, line);
        if i >= len {
            return None;
        }
        if bytes[i] == b']' {
            return Some((out, i + 1));
        }
        if bytes[i] != b'(' {
            return None;
        }
        i += 1;
        skip_ws_and_comments(bytes, &mut i, line);
        let x = parse_fast_f32(src, bytes, &mut i)?;
        skip_ws_and_comments(bytes, &mut i, line);
        if i >= len || bytes[i] != b',' {
            return None;
        }
        i += 1;
        skip_ws_and_comments(bytes, &mut i, line);
        let y = parse_fast_f32(src, bytes, &mut i)?;
        skip_ws_and_comments(bytes, &mut i, line);
        if i >= len || bytes[i] != b',' {
            return None;
        }
        i += 1;
        skip_ws_and_comments(bytes, &mut i, line);
        let z = parse_fast_f32(src, bytes, &mut i)?;
        skip_ws_and_comments(bytes, &mut i, line);
        if i < len && bytes[i] == b',' {
            i += 1;
            skip_ws_and_comments(bytes, &mut i, line);
        }
        if i >= len || bytes[i] != b')' {
            return None;
        }
        i += 1;
        out.push([x, y, z]);

        if first_only {
            skip_ws_and_comments(bytes, &mut i, line);
            if i < len && bytes[i] == b']' {
                return Some((out, i + 1));
            }
            // Fast-skip remaining elements inside the already-opened '[' array
            let end = skip_bracket_array(bytes, i.saturating_sub(1), line).ok()?;
            return Some((out, end));
        }

        skip_ws_and_comments(bytes, &mut i, line);
        if i < len && bytes[i] == b',' {
            i += 1;
        } else if i < len && bytes[i] == b']' {
            return Some((out, i + 1));
        } else {
            return None;
        }
    }
}

fn tokenize<'a>(src: &'a str) -> Result<Vec<Token<'a>>, String> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut out = Vec::with_capacity((len / 6 + 16).min(65_536));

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
                // Direct zero-token fast path for large mesh array attributes (`attr = [...]`)
                let prev_attr = if out.len() >= 2 && out[out.len() - 1].kind == TokKind::Eq {
                    match out[out.len() - 2].kind {
                        TokKind::Ident(name) => Some(name),
                        _ => None,
                    }
                } else {
                    None
                };
                match prev_attr {
                    Some("normals" | "primvars:st" | "primvars:st:indices" | "velocities" | "primvars:ial_wear") => {
                        i = skip_bracket_array(bytes, i, &mut line)?;
                        out.push(Token { kind: TokKind::FastSkippedArray, line: tok_line });
                        continue;
                    }
                    Some("faceVertexCounts" | "faceVertexIndices" | "indices" | "curveVertexCounts") => {
                        let saved_line = line;
                        if let Some((vals, next_i)) = parse_fast_int_array(bytes, i, &mut line) {
                            i = next_i;
                            out.push(Token { kind: TokKind::FastIntArray(vals), line: tok_line });
                            continue;
                        }
                        line = saved_line;
                    }
                    Some("points") => {
                        let saved_line = line;
                        if let Some((vals, next_i)) = parse_fast_vec3_array(src, bytes, i, &mut line, false) {
                            i = next_i;
                            out.push(Token { kind: TokKind::FastVec3Array(vals), line: tok_line });
                            continue;
                        }
                        line = saved_line;
                    }
                    Some("primvars:displayColor") => {
                        let saved_line = line;
                        if let Some((vals, next_i)) = parse_fast_vec3_array(src, bytes, i, &mut line, true) {
                            i = next_i;
                            out.push(Token { kind: TokKind::FastVec3Array(vals), line: tok_line });
                            continue;
                        }
                        line = saved_line;
                    }
                    _ => {}
                }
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
                        if bytes[i] >= 0x80 {
                            if let Some(ch) = src[i..].chars().next() {
                                s.push(ch);
                                i += ch.len_utf8();
                            } else {
                                break;
                            }
                        } else {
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
                        }
                    } else if bytes[i] < 0x80 {
                        if bytes[i] == b'\n' {
                            line += 1;
                        }
                        if let Some(s) = owned.as_mut() {
                            s.push(bytes[i] as char);
                        }
                        i += 1;
                    } else {
                        let Some(ch) = src[i..].chars().next() else {
                            break;
                        };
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
            b'0'..=b'9' | b'-' | b'+' | b'.' if is_number_start(bytes, i) => {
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
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(toks: Vec<Token<'a>>) -> Self {
        Self { toks, pos: 0, depth: 0 }
    }

    fn enter_nested(&mut self, what: &str) -> Result<(), String> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(format!("line {}: maximum nesting depth ({MAX_PARSE_DEPTH}) exceeded in {what}", self.line()));
        }
        self.depth += 1;
        Ok(())
    }

    fn leave_nested(&mut self) {
        self.depth = self.depth.saturating_sub(1);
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
        let up_axis = stage_meta.get("upAxis").and_then(UsdValue::as_str).unwrap_or("Y").to_string();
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
            // Merge list-op metadata keys (`apiSchemas`, `references`, `payload`, `subLayers`) if specified more than once
            if matches!(key.as_str(), "apiSchemas" | "references" | "payload" | "subLayers")
                && let Some(existing) = map.get_mut(&key)
            {
                let mut merged = match std::mem::replace(existing, UsdValue::NoneVal) {
                    UsdValue::Array(v) => v,
                    other => vec![other],
                };
                match val {
                    UsdValue::Array(more) => merged.extend(more),
                    other => merged.push(other),
                }
                *existing = UsdValue::Array(merged);
            } else {
                map.insert(key, val);
            }
            self.eat(&TokKind::Comma);
            self.skip_semis();
        }
        Ok(map)
    }

    fn parse_prim(&mut self, parent_path: &str) -> Result<UsdPrim, String> {
        self.enter_nested("prim")?;
        let res = self.parse_prim_inner(parent_path);
        self.leave_nested();
        res
    }

    fn parse_prim_inner(&mut self, parent_path: &str) -> Result<UsdPrim, String> {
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
            return Err(format!(
                "line {}: expected prim type or name, found {:?}",
                self.line(),
                self.peek().map(|t| &t.kind)
            ));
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
            format!(
                "line {}: expected property name after '{type_name}', found {:?}",
                self.line(),
                self.peek().map(|t| &t.kind)
            )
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
            let entry =
                attrs.entry(name).or_insert(UsdAttr { type_name, is_rel, value: None, metadata: BTreeMap::new() });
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
            TokKind::FastIntArray(v) => Step::Val(UsdValue::IntArray(std::mem::take(v))),
            TokKind::FastVec3Array(v) => Step::Val(UsdValue::Vec3Array(std::mem::take(v))),
            TokKind::FastSkippedArray => Step::Val(UsdValue::NoneVal),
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
                // Handle `@./part.usda@</TargetPrim>` reference syntax where a path immediately follows an asset literal
                if let UsdValue::Asset(asset) = v {
                    if let Some(Token { kind: TokKind::Path(p), .. }) = self.peek() {
                        let prim_path = (*p).to_string();
                        self.pos += 1;
                        return Ok(UsdValue::AssetRef { asset, prim_path: Some(prim_path) });
                    }
                    return Ok(UsdValue::Asset(asset));
                }
                Ok(v)
            }
            Step::LParen => {
                self.enter_nested("tuple")?;
                self.pos += 1;
                let mut elems = Vec::new();
                while !self.eat(&TokKind::RParen) {
                    if self.peek().is_none() {
                        self.leave_nested();
                        return Err(format!("line {line}: unclosed '(' tuple"));
                    }
                    match self.parse_value() {
                        Ok(v) => elems.push(v),
                        Err(e) => {
                            self.leave_nested();
                            return Err(e);
                        }
                    }
                    self.eat(&TokKind::Comma);
                }
                self.leave_nested();
                Ok(UsdValue::Tuple(elems))
            }
            Step::LBracket => {
                self.enter_nested("array")?;
                self.pos += 1;
                let mut elems = Vec::new();
                while !self.eat(&TokKind::RBracket) {
                    if self.peek().is_none() {
                        self.leave_nested();
                        return Err(format!("line {line}: unclosed '[' array"));
                    }
                    match self.parse_value() {
                        Ok(v) => elems.push(v),
                        Err(e) => {
                            self.leave_nested();
                            return Err(e);
                        }
                    }
                    self.eat(&TokKind::Comma);
                }
                self.leave_nested();
                Ok(UsdValue::Array(elems))
            }
            Step::LBrace => {
                self.enter_nested("dictionary")?;
                let res = self.parse_dict();
                self.leave_nested();
                res
            }
            Step::Unexpected => {
                Err(format!("line {line}: unexpected token {:?} where value was expected", self.toks[pos].kind))
            }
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
                if let Some(k) = self.next_ident_or_str() { k } else { id.to_string() }
            } else if let Some(Token { kind: TokKind::Num(n), .. }) = self.peek() {
                let n = *n;
                self.pos += 1;
                format!("{n}")
            } else {
                return Err(format!(
                    "line {}: unexpected token {:?} in dictionary",
                    self.line(),
                    self.peek().map(|t| &t.kind)
                ));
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

/// Parses raw OpenUSD layer bytes (either binary Crate `.usdc` or ASCII `.usda`) into a [`UsdStage`].
pub fn parse_usd_bytes(bytes: &[u8]) -> Result<UsdStage, String> {
    if crate::usd_crate::is_usdc_bytes(bytes) {
        return crate::usd_crate::parse_usdc(bytes);
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| "USD layer is neither binary Crate ('PXR-USDC') nor valid UTF-8 ASCII '.usda'".to_string())?;
    parse_usda(text)
}

/// Returns `true` when `bytes` begins with a ZIP local-file-header signature (`PK\x03\x04`).
pub fn is_zip_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && bytes[0..4] == [0x50, 0x4b, 0x03, 0x04]
}

// --------------------------------------------------------------------------- Layer Composition (Sublayers & References)

#[derive(Clone)]
enum LayerSource<'a> {
    None,
    Disk(PathBuf),
    Zip { entries: &'a HashMap<String, &'a [u8]>, cur_dir: String },
}

fn normalize_zip_path(raw: &str) -> String {
    let replaced = raw.replace('\\', "/");
    let mut parts: Vec<&str> = Vec::new();
    for seg in replaced.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

fn zip_parent_dir(entry_name: &str) -> String {
    let norm = normalize_zip_path(entry_name);
    match norm.rsplit_once('/') {
        Some((dir, _)) => dir.to_string(),
        None => String::new(),
    }
}

fn resolve_zip_rel(cur_dir: &str, rel: &str) -> String {
    let cleaned = rel.trim().trim_start_matches("./");
    if cur_dir.is_empty() || cleaned.starts_with('/') {
        normalize_zip_path(cleaned)
    } else {
        normalize_zip_path(&format!("{cur_dir}/{cleaned}"))
    }
}

impl<'a> LayerSource<'a> {
    /// Loads a referenced asset path relative to this layer source, returning
    /// `(canonical_key, bytes, child_source)`.
    fn load(&self, asset_path: &str) -> Option<(String, Cow<'a, [u8]>, LayerSource<'a>)> {
        let trimmed = asset_path.trim();
        if trimmed.is_empty() {
            return None;
        }
        match self {
            LayerSource::None => None,
            LayerSource::Disk(base_dir) => {
                let candidate =
                    if Path::new(trimmed).is_absolute() { PathBuf::from(trimmed) } else { base_dir.join(trimmed) };
                if !candidate.is_file() {
                    return None;
                }
                let canon = candidate.canonicalize().unwrap_or_else(|_| candidate.clone());
                let bytes = std::fs::read(&canon).ok()?;
                let key = format!("disk:{}", canon.display());
                let next_dir = canon.parent().map(Path::to_path_buf).unwrap_or_else(|| base_dir.clone());
                Some((key, Cow::Owned(bytes), LayerSource::Disk(next_dir)))
            }
            LayerSource::Zip { entries, cur_dir } => {
                let key_path = resolve_zip_rel(cur_dir, trimmed);
                let data: &'a [u8] = entries.get(&key_path).copied().or_else(|| {
                    let lc = key_path.to_ascii_lowercase();
                    entries.iter().find(|(k, _)| k.to_ascii_lowercase() == lc).map(|(_, &v)| v)
                })?;
                let next_dir = zip_parent_dir(&key_path);
                Some((format!("zip:{key_path}"), Cow::Borrowed(data), LayerSource::Zip { entries, cur_dir: next_dir }))
            }
        }
    }
}

/// Selects the root USD entry inside a ZIP/USDZ asset pack, preferring shallowest path depth,
/// archive-stem / scene-like filenames, and `.usda` > `.usdc` > `.usd` > `.usdz`.
fn select_pack_root_usd(entries: &[ZipEntry], archive_stem: Option<&str>) -> Option<String> {
    let stem_lc = archive_stem.map(|s| s.to_ascii_lowercase());
    let mut candidates: Vec<(usize, usize, usize, String)> = Vec::new();
    for e in entries {
        let norm = normalize_zip_path(&e.name);
        if norm.is_empty() || norm.ends_with('/') || norm.starts_with("__MACOSX/") {
            continue;
        }
        let fname = norm.rsplit('/').next().unwrap_or(&norm);
        if fname.starts_with("._") {
            continue;
        }
        let lc = fname.to_ascii_lowercase();
        let ext_rank = if lc.ends_with(".usda") {
            0usize
        } else if lc.ends_with(".usdc") {
            1usize
        } else if lc.ends_with(".usd") {
            2usize
        } else if lc.ends_with(".usdz") {
            3usize
        } else {
            continue;
        };
        let depth = norm.matches('/').count();
        let fstem = Path::new(&lc).file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let name_rank = if stem_lc.as_deref() == Some(fstem) {
            0usize
        } else if matches!(fstem, "scene" | "main" | "root" | "physics" | "robot" | "asset" | "model")
            || fstem.contains("physics")
            || fstem.contains("scene")
        {
            1usize
        } else {
            2usize
        };
        candidates.push((depth, name_rank, ext_rank, norm));
    }
    candidates.sort();
    candidates.into_iter().next().map(|(_, _, _, name)| name)
}

/// Finds the default root USD entry inside a ZIP/USDZ archive (shallowest `.usda`/`.usdc`/`.usd` entry).
fn find_usdz_root_entry(entries: &[ZipEntry]) -> Option<String> {
    select_pack_root_usd(entries, None)
}

/// Rewrites `prim.path` and all descendant paths from `old_prefix` to `new_prefix`,
/// also remapping any relationship/attribute `UsdValue::Path` pointing inside `old_prefix`.
fn remap_prim_paths(prim: &mut UsdPrim, old_prefix: &str, new_prefix: &str) {
    remap_prim_paths_rec(prim, old_prefix, new_prefix, 0);
}

fn remap_prim_paths_rec(prim: &mut UsdPrim, old_prefix: &str, new_prefix: &str, depth: usize) {
    if depth >= MAX_PRIM_TREE_DEPTH {
        return;
    }
    fn remap_path_str(p: &str, old_p: &str, new_p: &str) -> String {
        if p == old_p {
            new_p.to_string()
        } else if let Some(rest) = p.strip_prefix(old_p)
            && (rest.starts_with('/') || rest.starts_with('.'))
        {
            format!("{new_p}{rest}")
        } else {
            p.to_string()
        }
    }

    fn remap_val(v: &mut UsdValue, old_p: &str, new_p: &str, vdepth: usize) {
        if vdepth >= 32 {
            return;
        }
        match v {
            UsdValue::Path(p) => *p = remap_path_str(p, old_p, new_p),
            UsdValue::AssetRef { prim_path: Some(p), .. } => *p = remap_path_str(p, old_p, new_p),
            UsdValue::Array(items) | UsdValue::Tuple(items) => {
                for item in items {
                    remap_val(item, old_p, new_p, vdepth + 1);
                }
            }
            UsdValue::Dict(map) => {
                for val in map.values_mut() {
                    remap_val(val, old_p, new_p, vdepth + 1);
                }
            }
            _ => {}
        }
    }

    prim.path = remap_path_str(&prim.path, old_prefix, new_prefix);
    prim.name = prim.path.rsplit('/').next().unwrap_or(&prim.name).to_string();
    for val in prim.metadata.values_mut() {
        remap_val(val, old_prefix, new_prefix, 0);
    }
    for attr in prim.attrs.values_mut() {
        if let Some(ref mut v) = attr.value {
            remap_val(v, old_prefix, new_prefix, 0);
        }
        for val in attr.metadata.values_mut() {
            remap_val(val, old_prefix, new_prefix, 0);
        }
    }
    for c in &mut prim.children {
        remap_prim_paths_rec(c, old_prefix, new_prefix, depth + 1);
    }
}

/// Merges `weaker` prim opinions underneath `stronger` prim (stronger attributes, metadata,
/// and child prim opinions win; missing entries are inherited from `weaker`).
fn merge_prim_under(stronger: &mut UsdPrim, weaker: UsdPrim) {
    merge_prim_under_rec(stronger, weaker, 0);
}

fn merge_prim_under_rec(stronger: &mut UsdPrim, weaker: UsdPrim, depth: usize) {
    if depth >= MAX_PRIM_TREE_DEPTH {
        return;
    }
    if stronger.specifier == "over" && weaker.specifier == "def" {
        stronger.specifier = "def".to_string();
    }
    if stronger.type_name.is_empty() && !weaker.type_name.is_empty() {
        stronger.type_name = weaker.type_name;
    }
    for api in weaker.api_schemas {
        if !stronger.api_schemas.contains(&api) {
            stronger.api_schemas.push(api);
        }
    }
    for (k, v) in weaker.metadata {
        stronger.metadata.entry(k).or_insert(v);
    }
    for (k, v) in weaker.attrs {
        stronger.attrs.entry(k).or_insert(v);
    }
    for wchild in weaker.children {
        if let Some(schild) = stronger.children.iter_mut().find(|c| c.name == wchild.name) {
            merge_prim_under_rec(schild, wchild, depth + 1);
        } else {
            stronger.children.push(wchild);
        }
    }
}

/// Merges a weaker `UsdStage` underneath a stronger `UsdStage` (OpenUSD sublayer composition).
fn merge_stage_under(stronger: &mut UsdStage, weaker: UsdStage) {
    if !stronger.metadata.contains_key("upAxis") && weaker.metadata.contains_key("upAxis") {
        stronger.up_axis = weaker.up_axis;
    }
    if !stronger.metadata.contains_key("metersPerUnit") && weaker.metadata.contains_key("metersPerUnit") {
        stronger.meters_per_unit = weaker.meters_per_unit;
    }
    if !stronger.metadata.contains_key("kilogramsPerUnit") && weaker.metadata.contains_key("kilogramsPerUnit") {
        stronger.kilograms_per_unit = weaker.kilograms_per_unit;
    }
    if stronger.default_prim.is_none() {
        stronger.default_prim = weaker.default_prim;
    }
    if stronger.doc.is_none() {
        stronger.doc = weaker.doc;
    }
    for (k, v) in weaker.metadata {
        stronger.metadata.entry(k).or_insert(v);
    }
    for wprim in weaker.prims {
        if let Some(sprim) = stronger.prims.iter_mut().find(|p| p.name == wprim.name) {
            merge_prim_under(sprim, wprim);
        } else {
            stronger.prims.push(wprim);
        }
    }
}

fn find_prim_by_path<'a>(prims: &'a [UsdPrim], target_path: &str) -> Option<&'a UsdPrim> {
    fn search<'a>(prims: &'a [UsdPrim], clean: &str, depth: usize) -> Option<&'a UsdPrim> {
        if depth >= MAX_PRIM_TREE_DEPTH {
            return None;
        }
        for p in prims {
            if p.path == clean {
                return Some(p);
            }
            if let Some(found) = search(&p.children, clean, depth + 1) {
                return Some(found);
            }
        }
        None
    }
    search(prims, target_path.trim(), 0)
}

fn take_target_prim(mut stage: UsdStage, prim_path: Option<&str>) -> Option<UsdPrim> {
    if let Some(pp) = prim_path.filter(|s| !s.is_empty()) {
        let clean = pp.trim();
        if let Some(idx) = stage.prims.iter().position(|p| p.path == clean) {
            return Some(stage.prims.swap_remove(idx));
        }
        if let Some(found) = find_prim_by_path(&stage.prims, clean) {
            return Some(found.clone());
        }
    }
    if let Some(dp) = &stage.default_prim {
        let dp_path = if dp.starts_with('/') { dp.clone() } else { format!("/{dp}") };
        if let Some(idx) = stage.prims.iter().position(|p| p.path == dp_path) {
            return Some(stage.prims.swap_remove(idx));
        }
        if let Some(found) = find_prim_by_path(&stage.prims, &dp_path) {
            return Some(found.clone());
        }
    }
    if let Some(idx) = stage.prims.iter().position(|p| p.specifier == "def") {
        return Some(stage.prims.swap_remove(idx));
    }
    stage.prims.into_iter().next()
}

fn has_internal_reference(prims: &[UsdPrim]) -> bool {
    fn walk(prims: &[UsdPrim], depth: usize) -> bool {
        if depth >= MAX_PRIM_TREE_DEPTH {
            return false;
        }
        for p in prims {
            for key in ["references", "payload", "inheritPaths"] {
                if let Some(v) = p.metadata.get(key)
                    && v.as_asset_refs().iter().any(|(a, pp)| a.is_empty() && pp.is_some())
                {
                    return true;
                }
            }
            if walk(&p.children, depth + 1) {
                return true;
            }
        }
        false
    }
    walk(prims, 0)
}

/// Loads and composes `subLayers` and prim-level `references` / `payload` / `inheritPaths` arcs
/// recursively with cycle detection and `MAX_COMPOSITION_DEPTH` cap.
fn compose_stage(
    mut stage: UsdStage,
    source: &LayerSource<'_>,
    active_layers: &mut HashSet<String>,
    depth: usize,
) -> Result<UsdStage, String> {
    if depth >= MAX_COMPOSITION_DEPTH {
        return Ok(stage);
    }

    // 1. Sublayers (earlier sublayer is stronger; all sublayers are weaker than local stage)
    if let Some(sub_val) = stage.metadata.remove("subLayers") {
        let sub_refs = sub_val.as_asset_refs();
        for (asset_path, _) in sub_refs {
            if asset_path.is_empty() {
                continue;
            }
            if let Some((canon_key, bytes, child_src)) = source.load(&asset_path) {
                if !active_layers.insert(canon_key.clone()) {
                    continue; // cycle detected
                }
                let loaded = load_and_compose_bytes(&bytes, &child_src, active_layers, depth + 1);
                active_layers.remove(&canon_key);
                if let Ok(sub_stage) = loaded {
                    merge_stage_under(&mut stage, sub_stage);
                }
            }
        }
    }

    // 2. Prim-level `references`, `payload`, and internal `inheritPaths` arcs
    // (avoid cloning large stages when no internal refs exist)
    let stage_mpu = stage.meters_per_unit;
    let stage_snapshot = if has_internal_reference(&stage.prims) { stage.prims.clone() } else { Vec::new() };
    let mut active_internal = HashSet::new();
    for prim in &mut stage.prims {
        resolve_prim_references(prim, &stage_snapshot, stage_mpu, source, active_layers, &mut active_internal, depth, 0)?;
    }

    Ok(stage)
}

fn load_and_compose_bytes(
    bytes: &[u8],
    source: &LayerSource<'_>,
    active_layers: &mut HashSet<String>,
    depth: usize,
) -> Result<UsdStage, String> {
    if is_zip_bytes(bytes) {
        let entries = zipio::read_zip(bytes)?;
        let root_name = find_usdz_root_entry(&entries)
            .ok_or_else(|| "USDZ archive contains no .usda/.usdc/.usd root layer".to_string())?;
        let mut map: HashMap<String, &[u8]> = HashMap::with_capacity(entries.len());
        for e in &entries {
            let norm = normalize_zip_path(&e.name);
            if !norm.is_empty() && !norm.ends_with('/') {
                map.insert(norm, e.data.as_slice());
            }
        }
        let root_bytes =
            map.get(&root_name).copied().ok_or_else(|| format!("missing root layer '{root_name}' in USDZ"))?;
        let raw_stage = parse_usd_bytes(root_bytes)?;
        let zip_src = LayerSource::Zip { entries: &map, cur_dir: zip_parent_dir(&root_name) };
        return compose_stage(raw_stage, &zip_src, active_layers, depth);
    }
    let raw_stage = parse_usd_bytes(bytes)?;
    compose_stage(raw_stage, source, active_layers, depth)
}

#[allow(clippy::too_many_arguments)]
fn resolve_prim_references(
    prim: &mut UsdPrim,
    stage_snapshot: &[UsdPrim],
    stage_mpu: f64,
    source: &LayerSource<'_>,
    active_layers: &mut HashSet<String>,
    active_internal: &mut HashSet<String>,
    comp_depth: usize,
    tree_depth: usize,
) -> Result<(), String> {
    if comp_depth >= MAX_COMPOSITION_DEPTH || tree_depth >= MAX_PRIM_TREE_DEPTH {
        return Ok(());
    }

    let mut refs: Vec<(String, Option<String>)> = Vec::new();
    for key in ["references", "payload", "inheritPaths"] {
        if let Some(v) = prim.metadata.remove(key) {
            refs.extend(v.as_asset_refs());
        }
    }

    let mut any_unresolved = false;
    let mut newly_added_internal: Vec<String> = Vec::new();
    for (asset_path, prim_path) in refs {
        if asset_path.is_empty() {
            // Internal reference / inherit within the same stage
            if let Some(tp) = prim_path.as_deref() {
                if tp == prim.path
                    || prim.path.starts_with(&format!("{tp}/"))
                    || !active_internal.insert(tp.to_string())
                {
                    continue; // prevent self-containment and mutual A->B->A cycles
                }
                newly_added_internal.push(tp.to_string());
                if let Some(target) = find_prim_by_path(stage_snapshot, tp) {
                    let mut cloned = target.clone();
                    let old_p = cloned.path.clone();
                    let new_p = prim.path.clone();
                    remap_prim_paths(&mut cloned, &old_p, &new_p);
                    // Clear already-resolved arcs on cloned target to avoid redundant re-expansion
                    cloned.metadata.remove("references");
                    cloned.metadata.remove("payload");
                    cloned.metadata.remove("inheritPaths");
                    merge_prim_under(prim, cloned);
                }
            }
        } else if let Some((canon_key, bytes, child_src)) = source.load(&asset_path) {
            let visit_key = match &prim_path {
                Some(pp) => format!("{canon_key}#{pp}"),
                None => canon_key.clone(),
            };
            if !active_layers.insert(visit_key.clone()) {
                continue; // cycle detected
            }
            let loaded = load_and_compose_bytes(&bytes, &child_src, active_layers, comp_depth + 1);
            active_layers.remove(&visit_key);
            if let Ok(ref_stage) = loaded {
                let ref_mpu = ref_stage.meters_per_unit;
                if let Some(mut target) = take_target_prim(ref_stage, prim_path.as_deref()) {
                    let old_p = target.path.clone();
                    let new_p = prim.path.clone();
                    if old_p != new_p {
                        remap_prim_paths(&mut target, &old_p, &new_p);
                    }
                    // Preserve unit scale when referenced layer uses different metersPerUnit
                    let unit_ratio = ref_mpu / stage_mpu;
                    if (unit_ratio - 1.0).abs() > 1e-6 && unit_ratio.is_finite() && unit_ratio > 0.0 {
                        let scale_key = "xformOp:scale:ompUnitRef".to_string();
                        target.attrs.insert(
                            scale_key.clone(),
                            UsdAttr {
                                type_name: "float3".into(),
                                is_rel: false,
                                value: Some(UsdValue::Tuple(vec![
                                    UsdValue::Num(unit_ratio),
                                    UsdValue::Num(unit_ratio),
                                    UsdValue::Num(unit_ratio),
                                ])),
                                metadata: BTreeMap::new(),
                            },
                        );
                        let mut ord = target.attr_val("xformOpOrder").map(UsdValue::as_str_array).unwrap_or_default();
                        ord.push(scale_key);
                        target.attrs.insert(
                            "xformOpOrder".into(),
                            UsdAttr {
                                type_name: "token[]".into(),
                                is_rel: false,
                                value: Some(UsdValue::Array(ord.into_iter().map(UsdValue::Str).collect())),
                                metadata: BTreeMap::new(),
                            },
                        );
                    }
                    merge_prim_under(prim, target);
                }
            } else {
                any_unresolved = true;
            }
        } else {
            any_unresolved = true;
        }
    }
    if any_unresolved {
        prim.metadata.insert("__omp_unresolved_arc".into(), UsdValue::Bool(true));
    }

    for c in &mut prim.children {
        resolve_prim_references(
            c,
            stage_snapshot,
            stage_mpu,
            source,
            active_layers,
            active_internal,
            comp_depth,
            tree_depth + 1,
        )?;
    }

    for tp in newly_added_internal {
        active_internal.remove(&tp);
    }
    Ok(())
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

fn qconj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

fn wrap_pi(a: f64) -> f64 {
    if !a.is_finite() {
        return 0.0;
    }
    // O(1) modular wrap — avoids infinite loop when PhysX/USD authors huge finite sentinels (e.g. f32::MAX).
    let pi = std::f64::consts::PI;
    let w = (a + pi).rem_euclid(TAU) - pi;
    if w.is_finite() { w } else { 0.0 }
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

fn sanitize_v3(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    [
        if v[0].is_finite() { v[0] } else { fallback[0] },
        if v[1].is_finite() { v[1] } else { fallback[1] },
        if v[2].is_finite() { v[2] } else { fallback[2] },
    ]
}

fn decompose_mat4(m: [[f64; 4]; 4]) -> ([f64; 3], [f64; 4], [f64; 3]) {
    let pos = sanitize_v3([m[0][3], m[1][3], m[2][3]], [0.0; 3]);
    let c0 = sanitize_v3([m[0][0], m[1][0], m[2][0]], [1.0, 0.0, 0.0]);
    let c1 = sanitize_v3([m[0][1], m[1][1], m[2][1]], [0.0, 1.0, 0.0]);
    let c2 = sanitize_v3([m[0][2], m[1][2], m[2][2]], [0.0, 0.0, 1.0]);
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
            let t = sanitize_v3(val.as_vec3().unwrap_or([0.0; 3]), [0.0; 3]);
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
            let d = sanitize_v3(val.as_vec3().unwrap_or([0.0; 3]), [0.0; 3]);
            let mut q = euler_order_quat(d, kind);
            if invert {
                q = [q[0], -q[1], -q[2], -q[3]];
            }
            mat4_rot(q)
        }
        "rotateX" => {
            let a = val.as_f64().filter(|v| v.is_finite()).unwrap_or(0.0) * if invert { -1.0 } else { 1.0 };
            mat4_rot(euler_quat([a, 0.0, 0.0]))
        }
        "rotateY" => {
            let a = val.as_f64().filter(|v| v.is_finite()).unwrap_or(0.0) * if invert { -1.0 } else { 1.0 };
            mat4_rot(euler_quat([0.0, a, 0.0]))
        }
        "rotateZ" => {
            let a = val.as_f64().filter(|v| v.is_finite()).unwrap_or(0.0) * if invert { -1.0 } else { 1.0 };
            mat4_rot(euler_quat([0.0, 0.0, a]))
        }
        "scale" => {
            let s = sanitize_v3(val.as_vec3().unwrap_or([1.0; 3]), [1.0; 3]);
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
            if let Some(rm) = val.as_mat4()
                && rm.iter().all(|row| row.iter().all(|v| v.is_finite()))
            {
                let mut cm = [[0.0; 4]; 4];
                for i in 0..4 {
                    for j in 0..4 {
                        cm[i][j] = rm[j][i];
                    }
                }
                if invert { mat4_inv(cm).unwrap_or_else(mat4_id) } else { cm }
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
    let order =
        prim.attr_val("xformOpOrder").map(UsdValue::as_str_array).filter(|v| !v.is_empty()).unwrap_or_else(|| {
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
            j[row][col] =
                r[row][0] * diag[0] * r[col][0] + r[row][1] * diag[1] * r[col][1] + r[row][2] * diag[2] * r[col][2];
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

/// Visual PBR surface extracted from `UsdShade::Material` / `UsdPreviewSurface`.
#[derive(Clone, Debug)]
struct ShadeMaterial {
    name: String,
    diffuse_srgb: [u8; 4],
    metallic: f32,
    roughness: f32,
    opacity: f32,
    transmission: f32,
    ior: f32,
    emissive_srgb: [u8; 3],
}

fn is_transparent_shade(shade: &ShadeMaterial) -> bool {
    shade.opacity < 0.99 || shade.transmission > 0.05
}

/// Converts a linear-light RGB channel in `[0, 1]` to 8-bit sRGB (IEC 61966-2-1).
fn linear_to_srgb_u8(c: f64) -> u8 {
    let x = if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 };
    let s = if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn linear_rgb_to_srgb(rgb: [f64; 3], alpha: f64) -> [u8; 4] {
    [
        linear_to_srgb_u8(rgb[0]),
        linear_to_srgb_u8(rgb[1]),
        linear_to_srgb_u8(rgb[2]),
        (alpha.clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

fn sanitize_mat_id(name: &str) -> String {
    let mut s: String =
        name.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
    while s.contains("__") {
        s = s.replace("__", "_");
    }
    let s = s.trim_matches('_').to_string();
    if s.is_empty() { "usd_mat".into() } else { format!("usd_{s}") }
}

fn make_pbr_material_def(id: String, shade: &ShadeMaterial) -> MaterialDef {
    MaterialDef {
        id,
        name: shade.name.clone(),
        category: if shade.metallic > 0.5 {
            MaterialCategory::StructuralAlloy
        } else if is_transparent_shade(shade) {
            MaterialCategory::OpticalGlass
        } else {
            MaterialCategory::Custom
        },
        description: "Imported from OpenUSD UsdShade::UsdPreviewSurface".into(),
        color: shade.diffuse_srgb,
        appearance: Some(MaterialAppearance {
            color: shade.diffuse_srgb,
            metallic: shade.metallic,
            roughness: shade.roughness,
            opacity: shade.opacity,
            transmission: shade.transmission,
            ior: shade.ior,
            emissive: shade.emissive_srgb,
            ..Default::default()
        }),
        rho: PropLaw::Const(1000.0),
        youngs: PropLaw::Const(1.0e9),
        poisson: PropLaw::Const(0.3),
        yield_stress: None,
        hardening_modulus: None,
        orthotropic: None,
        constitutive: None,
        k_th: PropLaw::Const(1.0),
        k_th_ortho: None,
        cp: PropLaw::Const(1000.0),
        alpha_cte: PropLaw::Const(1e-5),
        emissivity: PropLaw::Const(0.8),
        pcm: None,
        sigma_el: PropLaw::Const(1e-12),
        eps_r: PropLaw::Const(1.0),
        tan_delta: PropLaw::Const(0.0),
        mu_r: PropLaw::Const(1.0),
        bh_table: None,
        bh_inline: None,
        curie_temp: None,
        br_remanence: None,
        steinmetz: None,
        n_refractive: None,
        sellmeier: None,
        dn_dt: None,
    }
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
    shade_mat_path: Option<String>,
    display_color: Option<[u8; 4]>,
    /// Unit-density mass properties computed in-memory from mesh triangles (avoids re-reading STL/OBJ).
    in_memory_props: Option<CadMassProps>,
}

fn find_preview_surface_shader<'a>(mat_prim: &'a UsdPrim, all_prims: &'a [UsdPrim]) -> Option<&'a UsdPrim> {
    // 1. Follow `outputs:surface` connection (e.g. `</World/Looks/Steel/Surface.outputs:surface>`)
    if let Some(conn) = mat_prim.attr_val("outputs:surface").and_then(UsdValue::as_path) {
        let shader_path = conn.split('.').next().unwrap_or(conn);
        if let Some(shd) = find_prim_by_path(all_prims, shader_path) {
            return Some(shd);
        }
    }
    // 2. Direct child Shader with `info:id == "UsdPreviewSurface"`
    fn walk_child(p: &UsdPrim) -> Option<&UsdPrim> {
        if p.type_name == "Shader" && p.attr_val("info:id").and_then(UsdValue::as_str) == Some("UsdPreviewSurface") {
            return Some(p);
        }
        for c in &p.children {
            if let Some(found) = walk_child(c) {
                return Some(found);
            }
        }
        None
    }
    if let Some(found) = walk_child(mat_prim) {
        return Some(found);
    }
    // 3. Fallback: any child Shader authoring `inputs:diffuseColor`
    mat_prim.children.iter().find(|c| c.type_name == "Shader" && c.attrs.contains_key("inputs:diffuseColor"))
}

/// Returns `false` when a prim is explicitly deactivated via `active = false` metadata.
fn prim_is_active(prim: &UsdPrim) -> bool {
    prim.metadata.get("active").and_then(UsdValue::as_bool) != Some(false)
}

/// Returns `true` when a prim is explicitly marked as a non-render collision/guide proxy
/// (`purpose = "guide" | "proxy"` or `visibility = "invisible"`).
fn is_hidden_or_guide_prim(prim: &UsdPrim) -> bool {
    let hidden_purpose = prim
        .attr_val("purpose")
        .and_then(UsdValue::as_str)
        .is_some_and(|p| matches!(p, "guide" | "proxy"));
    let hidden_vis = prim.attr_val("visibility").and_then(UsdValue::as_str) == Some("invisible");
    hidden_purpose || hidden_vis
}

fn collect_materials(
    prim: &UsdPrim,
    all_prims: &[UsdPrim],
    phys_out: &mut HashMap<String, PhysMaterial>,
    shade_out: &mut HashMap<String, ShadeMaterial>,
    depth: usize,
) {
    if depth >= MAX_PRIM_TREE_DEPTH || !prim_is_active(prim) {
        return;
    }
    if prim.has_api("PhysicsMaterialAPI") || prim.type_name == "Material" {
        let df = prim.attr_val("physics:dynamicFriction").and_then(UsdValue::as_f64);
        let sf = prim.attr_val("physics:staticFriction").and_then(UsdValue::as_f64);
        let re = prim.attr_val("physics:restitution").and_then(UsdValue::as_f64);
        if df.is_some() || sf.is_some() || re.is_some() {
            phys_out.insert(
                prim.path.clone(),
                PhysMaterial {
                    friction: df.or(sf).unwrap_or(0.4).max(0.0),
                    restitution: re.unwrap_or(0.5).clamp(0.0, 1.0),
                },
            );
        }
    }
    if prim.type_name == "Material" {
        let shd = find_preview_surface_shader(prim, all_prims);
        let ial_look = match prim.custom_data("ial_look") {
            Some(UsdValue::Dict(d)) => Some(d),
            _ => None,
        };
        if shd.is_some() || ial_look.is_some() {
            let diffuse = shd
                .and_then(|s| s.attr_val("inputs:diffuseColor"))
                .and_then(UsdValue::as_vec3)
                .or_else(|| ial_look.and_then(|d| d.get("linear")).and_then(UsdValue::as_vec3))
                .or_else(|| ial_look.and_then(|d| d.get("bare")).and_then(UsdValue::as_vec3))
                .unwrap_or([0.6, 0.6, 0.6]);
            let mut metallic = shd
                .and_then(|s| s.attr_val("inputs:metallic"))
                .and_then(UsdValue::as_f64)
                .or_else(|| ial_look.and_then(|d| d.get("metallic")).and_then(UsdValue::as_f64))
                .unwrap_or(0.0)
                .clamp(0.0, 1.0) as f32;
            let roughness = shd
                .and_then(|s| s.attr_val("inputs:roughness"))
                .and_then(UsdValue::as_f64)
                .or_else(|| ial_look.and_then(|d| d.get("roughness")).and_then(UsdValue::as_f64))
                .or_else(|| ial_look.and_then(|d| d.get("bare_roughness")).and_then(UsdValue::as_f64))
                .unwrap_or(0.5)
                .clamp(0.0, 1.0) as f32;
            let mut opacity = shd
                .and_then(|s| s.attr_val("inputs:opacity"))
                .and_then(UsdValue::as_f64)
                .or_else(|| ial_look.and_then(|d| d.get("opacity")).and_then(UsdValue::as_f64))
                .unwrap_or(1.0)
                .clamp(0.0, 1.0) as f32;
            let mut ior =
                shd.and_then(|s| s.attr_val("inputs:ior")).and_then(UsdValue::as_f64).unwrap_or(1.5).clamp(1.0, 4.0)
                    as f32;
            let name_lc = prim.name.to_ascii_lowercase();
            let ial_kind =
                ial_look.and_then(|d| d.get("kind")).and_then(UsdValue::as_str).unwrap_or("").to_ascii_lowercase();
            // Exclude dark HMI display backgrounds and opaque ruby CMM tips from glass transmission
            let is_opaque_display_or_gem = name_lc.contains("ui_bg")
                || name_lc.contains("ruby")
                || (name_lc.contains("screen") && !name_lc.contains("amber_screen"));
            let transmission = if name_lc.contains("glass_laser_tint") {
                opacity = 0.25;
                ior = 1.52;
                metallic = metallic.min(0.05);
                0.78
            } else if name_lc.contains("amber_screen") {
                opacity = 0.35;
                ior = 1.50;
                metallic = metallic.min(0.05);
                0.65
            } else if name_lc.contains("clear_pc") || name_lc.contains("polycarbonate") {
                opacity = opacity.clamp(0.22, 0.35);
                ior = 1.585;
                metallic = metallic.min(0.05);
                0.85
            } else if name_lc.contains("glass_dark") {
                opacity = if opacity >= 0.99 { 0.32 } else { opacity.clamp(0.22, 0.85) };
                ior = 1.52;
                metallic = metallic.min(0.05);
                (1.0 - opacity).clamp(0.35, 0.92)
            } else if name_lc.contains("wireglass") {
                opacity = if opacity >= 0.99 { 0.35 } else { opacity.clamp(0.22, 0.85) };
                ior = 1.52;
                metallic = metallic.min(0.05);
                (1.0 - opacity).clamp(0.35, 0.92)
            } else if name_lc == "glass" || name_lc.contains("glass") {
                opacity = if opacity >= 0.99 { 0.28 } else { opacity.clamp(0.20, 0.85) };
                ior = 1.52;
                metallic = metallic.min(0.05);
                (1.0 - opacity).clamp(0.35, 0.92)
            } else if ial_kind == "glass" && !is_opaque_display_or_gem {
                opacity = if opacity >= 0.99 { 0.28 } else { opacity.clamp(0.20, 0.90) };
                if (ior - 1.5).abs() < 1e-4 {
                    ior = 1.52;
                }
                metallic = metallic.min(0.05);
                (1.0 - opacity).clamp(0.35, 0.92)
            } else if metallic < 0.2 && opacity < 0.99 {
                (1.0 - opacity).clamp(0.35, 0.92)
            } else {
                0.0
            };
            let emissive = shd
                .and_then(|s| s.attr_val("inputs:emissiveColor"))
                .and_then(UsdValue::as_vec3)
                .map(|e| [linear_to_srgb_u8(e[0]), linear_to_srgb_u8(e[1]), linear_to_srgb_u8(e[2])])
                .or_else(|| {
                    let em = ial_look.and_then(|d| d.get("emissive")).and_then(UsdValue::as_f64)?;
                    if em.is_finite() && em > 0.0 {
                        Some([
                            linear_to_srgb_u8(diffuse[0]),
                            linear_to_srgb_u8(diffuse[1]),
                            linear_to_srgb_u8(diffuse[2]),
                        ])
                    } else {
                        None
                    }
                })
                .unwrap_or([0, 0, 0]);
            shade_out.insert(
                prim.path.clone(),
                ShadeMaterial {
                    name: prim.name.clone(),
                    diffuse_srgb: linear_rgb_to_srgb(diffuse, opacity as f64),
                    metallic,
                    roughness,
                    opacity,
                    transmission,
                    ior,
                    emissive_srgb: emissive,
                },
            );
        }
    }
    for c in &prim.children {
        collect_materials(c, all_prims, phys_out, shade_out, depth + 1);
    }
}

fn is_geom_shape(ty: &str) -> bool {
    matches!(
        ty,
        "Cube" | "Sphere" | "Cylinder" | "Capsule" | "Cone" | "Plane" | "Quad" | "BasisCurves" | "Points" | "Mesh"
    )
}

/// Extracts authored OpenUSD `float3[2] extent = [(xmin, ymin, zmin), (xmax, ymax, zmax)]` in prim-local stage units.
fn extract_prim_extent(prim: &UsdPrim) -> Option<([f64; 3], [f64; 3])> {
    let (a, b) = match prim.attr_val("extent")? {
        UsdValue::Vec3Array(pts) if pts.len() >= 2 => (
            [pts[0][0] as f64, pts[0][1] as f64, pts[0][2] as f64],
            [pts[1][0] as f64, pts[1][1] as f64, pts[1][2] as f64],
        ),
        UsdValue::Array(items) if items.len() >= 2 => (items[0].as_vec3()?, items[1].as_vec3()?),
        _ => return None,
    };
    if !(a.iter().all(|v| v.is_finite()) && b.iter().all(|v| v.is_finite())) {
        return None;
    }
    Some(([a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])], [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]))
}

/// Builds an oriented `box3d` proxy from local-space `[lo, hi]` extent bounds transformed by `rel_mat * unit_scale`.
fn extent_proxy_box(label: &str, lo: [f64; 3], hi: [f64; 3], rel_mat: [[f64; 4]; 4], unit_scale: f64) -> GeometryAsset {
    let lc = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
    let c_body = [
        (rel_mat[0][0] * lc[0] + rel_mat[0][1] * lc[1] + rel_mat[0][2] * lc[2] + rel_mat[0][3]) * unit_scale,
        (rel_mat[1][0] * lc[0] + rel_mat[1][1] * lc[1] + rel_mat[1][2] * lc[2] + rel_mat[1][3]) * unit_scale,
        (rel_mat[2][0] * lc[0] + rel_mat[2][1] * lc[1] + rel_mat[2][2] * lc[2] + rel_mat[2][3]) * unit_scale,
    ];
    let (_, local_q, local_scale) = decompose_mat4(rel_mat);
    let dims = [
        ((hi[0] - lo[0]) * local_scale[0].abs() * unit_scale).max(1e-4),
        ((hi[1] - lo[1]) * local_scale[1].abs() * unit_scale).max(1e-4),
        ((hi[2] - lo[2]) * local_scale[2].abs() * unit_scale).max(1e-4),
    ];
    box3d(label, c_body, dims, quat_euler(local_q))
}

/// Extracts transformed `points` (`point3f[]`) in body-local SI meters from a prim.
fn extract_transformed_points(prim: &UsdPrim, rel_mat: [[f64; 4]; 4], unit_scale: f64) -> Option<Vec<[f64; 3]>> {
    match prim.attr_val("points")? {
        UsdValue::Vec3Array(pts) => {
            if pts.is_empty() {
                return None;
            }
            let mut out = Vec::with_capacity(pts.len());
            for &[vx, vy, vz] in pts {
                let (vx, vy, vz) = (vx as f64, vy as f64, vz as f64);
                let x = (rel_mat[0][0] * vx + rel_mat[0][1] * vy + rel_mat[0][2] * vz + rel_mat[0][3]) * unit_scale;
                let y = (rel_mat[1][0] * vx + rel_mat[1][1] * vy + rel_mat[1][2] * vz + rel_mat[1][3]) * unit_scale;
                let z = (rel_mat[2][0] * vx + rel_mat[2][1] * vy + rel_mat[2][2] * vz + rel_mat[2][3]) * unit_scale;
                if x.is_finite() && y.is_finite() && z.is_finite() {
                    out.push([x, y, z]);
                }
            }
            if out.is_empty() { None } else { Some(out) }
        }
        UsdValue::Array(pts_val) => {
            if pts_val.is_empty() {
                return None;
            }
            let mut out = Vec::with_capacity(pts_val.len());
            for p in pts_val {
                let Some(v) = p.as_vec3() else { continue };
                let x =
                    (rel_mat[0][0] * v[0] + rel_mat[0][1] * v[1] + rel_mat[0][2] * v[2] + rel_mat[0][3]) * unit_scale;
                let y =
                    (rel_mat[1][0] * v[0] + rel_mat[1][1] * v[1] + rel_mat[1][2] * v[2] + rel_mat[1][3]) * unit_scale;
                let z =
                    (rel_mat[2][0] * v[0] + rel_mat[2][1] * v[1] + rel_mat[2][2] * v[2] + rel_mat[2][3]) * unit_scale;
                if x.is_finite() && y.is_finite() && z.is_finite() {
                    out.push([x, y, z]);
                }
            }
            if out.is_empty() { None } else { Some(out) }
        }
        _ => None,
    }
}

/// Extracts optional `widths` (`float[]` or scalar) attribute in stage units.
fn extract_widths(prim: &UsdPrim) -> Vec<f64> {
    match prim.attr_val("widths") {
        Some(UsdValue::Array(items)) => {
            items.iter().filter_map(UsdValue::as_f64).filter(|v| v.is_finite() && *v > 0.0).collect()
        }
        Some(v) => v.as_f64().filter(|x| x.is_finite() && *x > 0.0).map(|x| vec![x]).unwrap_or_default(),
        None => Vec::new(),
    }
}

/// Sweeps closed tubular meshes (8 radial sides with flat end caps) along `UsdGeom::BasisCurves`.
fn extract_basis_curves_mesh(
    prim: &UsdPrim,
    rel_mat: [[f64; 4]; 4],
    unit_scale: f64,
    avg_scale: f64,
) -> Option<(Vec<[f64; 3]>, Vec<[u32; 3]>)> {
    let pts = extract_transformed_points(prim, rel_mat, unit_scale)?;
    if pts.len() < 2 {
        return None;
    }
    let counts: Vec<usize> = prim
        .attr_val("curveVertexCounts")
        .and_then(extract_mesh_ints)
        .map(|c| c.iter().filter_map(|&n| (n > 0).then_some(n as usize)).collect())
        .filter(|v: &Vec<usize>| !v.is_empty())
        .unwrap_or_else(|| vec![pts.len()]);
    let widths = extract_widths(prim);
    let default_r = (0.01 * avg_scale * unit_scale).max(5e-4);
    let segs = 8usize;

    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut cursor = 0usize;
    for (ci, cnt) in counts.into_iter().enumerate() {
        if cursor + cnt > pts.len() {
            break;
        }
        let slice = &pts[cursor..cursor + cnt];
        // Filter consecutive near-coincident control points.
        let mut poly: Vec<([f64; 3], f64)> = Vec::with_capacity(cnt);
        for (k, &p) in slice.iter().enumerate() {
            let w_raw = widths.get(cursor + k).or_else(|| widths.get(ci)).or_else(|| widths.first()).copied();
            let rad = w_raw.map(|w| (0.5 * w * avg_scale * unit_scale).max(5e-4)).unwrap_or(default_r);
            if poly.last().is_none_or(|&(prev, _)| v3_norm(v3_sub(p, prev)) > 1e-6) {
                poly.push((p, rad));
            }
        }
        cursor += cnt;
        let m = poly.len();
        if m < 2 {
            continue;
        }

        // Parallel-transport (Bishop) frames along polyline.
        let mut tangents = Vec::with_capacity(m);
        for i in 0..m {
            let t = if i == 0 {
                v3_sub(poly[1].0, poly[0].0)
            } else if i + 1 == m {
                v3_sub(poly[m - 1].0, poly[m - 2].0)
            } else {
                v3_sub(poly[i + 1].0, poly[i - 1].0)
            };
            tangents.push(v3_unit(t, [0.0, 0.0, 1.0]));
        }
        let ref_v = if tangents[0][2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let mut u = v3_unit(v3_cross(ref_v, tangents[0]), [1.0, 0.0, 0.0]);
        let mut v = v3_unit(v3_cross(tangents[0], u), [0.0, 1.0, 0.0]);

        let mut ring_starts = Vec::with_capacity(m);
        for i in 0..m {
            if i > 0 {
                let t = tangents[i];
                let proj = v3_sub(u, v3_scale(t, v3_dot(u, t)));
                u = if v3_norm(proj) > 1e-8 {
                    v3_unit(proj, u)
                } else {
                    let fb = if t[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                    v3_unit(v3_cross(fb, t), [1.0, 0.0, 0.0])
                };
                v = v3_unit(v3_cross(t, u), [0.0, 1.0, 0.0]);
            }
            let (origin, rad) = poly[i];
            let base = verts.len() as u32;
            for s in 0..segs {
                let th = TAU * (s as f64) / (segs as f64);
                let dir = v3_add(v3_scale(u, th.cos()), v3_scale(v, th.sin()));
                verts.push(v3_add(origin, v3_scale(dir, rad)));
            }
            ring_starts.push(base);
        }

        // Side wall quads.
        for i in 0..(m - 1) {
            let r0 = ring_starts[i];
            let r1 = ring_starts[i + 1];
            for s in 0..segs {
                let next = (s + 1) % segs;
                let a = r0 + s as u32;
                let b = r0 + next as u32;
                let c = r1 + next as u32;
                let d = r1 + s as u32;
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
        // Start & end caps.
        let c0 = verts.len() as u32;
        verts.push(poly[0].0);
        let c1 = verts.len() as u32;
        verts.push(poly[m - 1].0);
        for s in 0..segs {
            let next = (s + 1) % segs;
            tris.push([c0, ring_starts[0] + next as u32, ring_starts[0] + s as u32]);
            tris.push([c1, ring_starts[m - 1] + s as u32, ring_starts[m - 1] + next as u32]);
        }
    }
    if tris.is_empty() { None } else { Some((verts, tris)) }
}

/// Builds an instanced sphere/octahedron triangle mesh for `UsdGeom::Points`.
fn extract_points_mesh(
    prim: &UsdPrim,
    rel_mat: [[f64; 4]; 4],
    unit_scale: f64,
    avg_scale: f64,
) -> Option<(Vec<[f64; 3]>, Vec<[u32; 3]>)> {
    let pts = extract_transformed_points(prim, rel_mat, unit_scale)?;
    if pts.is_empty() {
        return None;
    }
    let widths = extract_widths(prim);
    let default_r = (0.02 * avg_scale * unit_scale).max(1e-3);
    let max_pts = 256usize;
    let stride = (pts.len() / max_pts).max(1);
    let use_uv_sphere = pts.len() / stride <= 48;

    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for idx in (0..pts.len()).step_by(stride).take(max_pts) {
        let c = pts[idx];
        let r = widths
            .get(idx)
            .or_else(|| widths.first())
            .map(|&w| (0.5 * w * avg_scale * unit_scale).max(1e-3))
            .unwrap_or(default_r);
        if use_uv_sphere {
            let stacks = 4usize;
            let slices = 8usize;
            let north = verts.len() as u32;
            verts.push([c[0], c[1], c[2] + r]);
            let south = verts.len() as u32;
            verts.push([c[0], c[1], c[2] - r]);
            let mut rings = Vec::with_capacity(stacks - 1);
            for st in 1..stacks {
                let phi = std::f64::consts::PI * (st as f64) / (stacks as f64);
                let z = c[2] + r * phi.cos();
                let rr = r * phi.sin();
                let rstart = verts.len() as u32;
                for sl in 0..slices {
                    let th = TAU * (sl as f64) / (slices as f64);
                    verts.push([c[0] + rr * th.cos(), c[1] + rr * th.sin(), z]);
                }
                rings.push(rstart);
            }
            if let (Some(&first), Some(&last)) = (rings.first(), rings.last()) {
                for sl in 0..slices {
                    let nxt = (sl + 1) % slices;
                    tris.push([north, first + sl as u32, first + nxt as u32]);
                    tris.push([south, last + nxt as u32, last + sl as u32]);
                }
            }
            for st in 0..(rings.len() - 1) {
                for sl in 0..slices {
                    let nxt = (sl + 1) % slices;
                    let a = rings[st] + sl as u32;
                    let b = rings[st + 1] + sl as u32;
                    let d = rings[st + 1] + nxt as u32;
                    let e = rings[st] + nxt as u32;
                    tris.push([a, b, d]);
                    tris.push([a, d, e]);
                }
            }
        } else {
            // Compact watertight octahedron (6 verts, 8 tris) for denser point clouds.
            let b = verts.len() as u32;
            verts.push([c[0] + r, c[1], c[2]]); // 0 +X
            verts.push([c[0] - r, c[1], c[2]]); // 1 -X
            verts.push([c[0], c[1] + r, c[2]]); // 2 +Y
            verts.push([c[0], c[1] - r, c[2]]); // 3 -Y
            verts.push([c[0], c[1], c[2] + r]); // 4 +Z
            verts.push([c[0], c[1], c[2] - r]); // 5 -Z
            for t in [
                [b + 4, b, b + 2],
                [b + 4, b + 2, b + 1],
                [b + 4, b + 1, b + 3],
                [b + 4, b + 3, b],
                [b + 5, b + 2, b],
                [b + 5, b + 1, b + 2],
                [b + 5, b + 3, b + 1],
                [b + 5, b, b + 3],
            ] {
                tris.push(t);
            }
        }
    }
    if tris.is_empty() { None } else { Some((verts, tris)) }
}

/// Returns true when a prim declares an external `references`/`payload` arc that left it with
/// no resolved geometry children (e.g. missing offline `.usdc`/`.usd` asset).
fn prim_has_unresolved_arc(prim: &UsdPrim) -> bool {
    (prim.metadata.contains_key("references")
        || prim.metadata.contains_key("payload")
        || prim.metadata.contains_key("__omp_unresolved_arc"))
        && prim.children.is_empty()
        && !is_geom_shape(&prim.type_name)
}

/// Searches `prim` and its non-rigid-body descendants for an authored `extent` attribute so
/// unresolved references/payloads can synthesize an accurately sized proxy collider.
fn find_extent_fallback<'a>(
    prim: &'a UsdPrim,
    rel_mat: [[f64; 4]; 4],
    is_root: bool,
    depth: usize,
) -> Option<(&'a UsdPrim, [[f64; 4]; 4], [f64; 3], [f64; 3])> {
    if depth >= MAX_PRIM_TREE_DEPTH || !prim_is_active(prim) {
        return None;
    }
    if !is_root && prim.has_api("PhysicsRigidBodyAPI") {
        return None;
    }
    if let Some((lo, hi)) = extract_prim_extent(prim) {
        return Some((prim, rel_mat, lo, hi));
    }
    for c in &prim.children {
        if c.has_api("PhysicsRigidBodyAPI") || !prim_is_active(c) {
            continue;
        }
        let (cl, _) = local_xform_mat(c);
        if let Some(found) = find_extent_fallback(c, mat4_mul(rel_mat, cl), false, depth + 1) {
            return Some(found);
        }
    }
    None
}

fn extract_mesh_ints(v: &UsdValue) -> Option<Cow<'_, [i32]>> {
    match v {
        UsdValue::IntArray(a) => Some(Cow::Borrowed(a.as_slice())),
        UsdValue::Array(items) => {
            Some(Cow::Owned(items.iter().map(|it| it.as_f64().unwrap_or(-1.0).round() as i32).collect()))
        }
        _ => None,
    }
}

fn prim_direct_shade_mat(prim: &UsdPrim) -> Option<&str> {
    prim.attr_val("material:binding").or_else(|| prim.attr_val("material:binding:preview")).and_then(UsdValue::as_path)
}

/// Compacts a triangle subset of `verts` so only referenced vertices are retained.
fn compact_mesh(verts: &[[f64; 3]], tris: &[[u32; 3]]) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let mut remap = vec![u32::MAX; verts.len()];
    let mut out_v: Vec<[f64; 3]> = Vec::new();
    let mut out_t: Vec<[u32; 3]> = Vec::with_capacity(tris.len());
    for &[a, b, c] in tris {
        if (a as usize) >= verts.len() || (b as usize) >= verts.len() || (c as usize) >= verts.len() {
            continue;
        }
        let mut map_v = |old: u32| -> u32 {
            let idx = old as usize;
            let cur = remap[idx];
            if cur != u32::MAX {
                cur
            } else {
                let ni = out_v.len() as u32;
                out_v.push(verts[idx]);
                remap[idx] = ni;
                ni
            }
        };
        out_t.push([map_v(a), map_v(b), map_v(c)]);
    }
    (out_v, out_t)
}

struct PartitionedMesh {
    verts: Vec<[f64; 3]>,
    opaque_tris: Vec<[u32; 3]>,
    opaque_mat_counts: BTreeMap<String, usize>,
    trans_tris: BTreeMap<String, Vec<[u32; 3]>>,
}

/// Extracts fan-triangulated 3D surface vertices (body-local SI meters) from a `UsdGeom::Mesh`
/// prim and partitions triangles into opaque faces vs transparent/glass faces grouped by USD
/// material path (honoring both mesh-level `material:binding` and `GeomSubset` face bindings).
fn extract_mesh_geometry_partitioned(
    prim: &UsdPrim,
    rel_mat: [[f64; 4]; 4],
    unit_scale: f64,
    inherited_mat: Option<&str>,
    shade_materials: &HashMap<String, ShadeMaterial>,
) -> Option<PartitionedMesh> {
    let verts: Vec<[f64; 3]> = match prim.attr_val("points")? {
        UsdValue::Vec3Array(pts) => {
            if pts.is_empty() {
                return None;
            }
            let mut out = Vec::with_capacity(pts.len());
            for &[vx, vy, vz] in pts {
                let (vx, vy, vz) = (vx as f64, vy as f64, vz as f64);
                let x = (rel_mat[0][0] * vx + rel_mat[0][1] * vy + rel_mat[0][2] * vz + rel_mat[0][3]) * unit_scale;
                let y = (rel_mat[1][0] * vx + rel_mat[1][1] * vy + rel_mat[1][2] * vz + rel_mat[1][3]) * unit_scale;
                let z = (rel_mat[2][0] * vx + rel_mat[2][1] * vy + rel_mat[2][2] * vz + rel_mat[2][3]) * unit_scale;
                if !(x.is_finite() && y.is_finite() && z.is_finite()) {
                    return None;
                }
                out.push([x, y, z]);
            }
            out
        }
        UsdValue::Array(pts_val) => {
            if pts_val.is_empty() {
                return None;
            }
            let mut out = Vec::with_capacity(pts_val.len());
            for p in pts_val {
                let v = p.as_vec3()?;
                let x =
                    (rel_mat[0][0] * v[0] + rel_mat[0][1] * v[1] + rel_mat[0][2] * v[2] + rel_mat[0][3]) * unit_scale;
                let y =
                    (rel_mat[1][0] * v[0] + rel_mat[1][1] * v[1] + rel_mat[1][2] * v[2] + rel_mat[1][3]) * unit_scale;
                let z =
                    (rel_mat[2][0] * v[0] + rel_mat[2][1] * v[1] + rel_mat[2][2] * v[2] + rel_mat[2][3]) * unit_scale;
                if !(x.is_finite() && y.is_finite() && z.is_finite()) {
                    return None;
                }
                out.push([x, y, z]);
            }
            out
        }
        _ => return None,
    };
    if verts.is_empty() {
        return None;
    }

    let c0 = [rel_mat[0][0], rel_mat[1][0], rel_mat[2][0]];
    let c1 = [rel_mat[0][1], rel_mat[1][1], rel_mat[2][1]];
    let c2 = [rel_mat[0][2], rel_mat[1][2], rel_mat[2][2]];
    let neg_det = v3_dot(v3_cross(c0, c1), c2) < 0.0;
    let left_handed = prim.attr_val("orientation").and_then(UsdValue::as_str) == Some("leftHanded");
    let flip = neg_det ^ left_handed;

    let n_verts = verts.len();
    let fvc = extract_mesh_ints(prim.attr_val("faceVertexCounts")?)?;
    let fvi = extract_mesh_ints(prim.attr_val("faceVertexIndices")?)?;

    // Build per-face material assignment from child `GeomSubset` face bindings
    let mut face_mat: Vec<Option<&str>> = vec![None; fvc.len()];
    for c in &prim.children {
        if c.type_name != "GeomSubset" {
            continue;
        }
        if let Some(et) = c.attr_val("elementType").and_then(UsdValue::as_str)
            && et != "face"
        {
            continue;
        }
        let Some(mpath) = prim_direct_shade_mat(c) else { continue };
        let Some(indices) = c.attr_val("indices").and_then(extract_mesh_ints) else { continue };
        for &fi_raw in indices.iter() {
            if fi_raw >= 0 && (fi_raw as usize) < face_mat.len() {
                face_mat[fi_raw as usize] = Some(mpath);
            }
        }
    }
    let mesh_mat = prim_direct_shade_mat(prim).or(inherited_mat);

    let mut opaque_tris: Vec<[u32; 3]> = Vec::new();
    let mut opaque_mat_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut trans_tris: BTreeMap<String, Vec<[u32; 3]>> = BTreeMap::new();

    let mut cursor = 0usize;
    for (fi, &cnt_raw) in fvc.iter().enumerate() {
        if cnt_raw < 0 {
            continue;
        }
        let cnt = cnt_raw as usize;
        let Some(next_cursor) = cursor.checked_add(cnt) else {
            break;
        };
        if next_cursor > fvi.len() {
            break;
        }
        if cnt >= 3 {
            let mat_opt = face_mat[fi].or(mesh_mat);
            let trans_mat = mat_opt.filter(|p| shade_materials.get(*p).is_some_and(is_transparent_shade));
            let idx0 = fvi[cursor];
            if idx0 >= 0 && (idx0 as usize) < n_verts {
                let i0 = idx0 as u32;
                let mut emitted = 0usize;
                for k in 1..(cnt - 1) {
                    let idx1 = fvi[cursor + k];
                    let idx2 = fvi[cursor + k + 1];
                    if idx1 >= 0 && idx2 >= 0 && (idx1 as usize) < n_verts && (idx2 as usize) < n_verts {
                        let (i1, i2) = (idx1 as u32, idx2 as u32);
                        if i0 != i1 && i1 != i2 && i0 != i2 {
                            let tri = if flip { [i0, i2, i1] } else { [i0, i1, i2] };
                            let v0 = verts[tri[0] as usize];
                            let v1 = verts[tri[1] as usize];
                            let v2 = verts[tri[2] as usize];
                            if v3_norm(v3_cross(v3_sub(v1, v0), v3_sub(v2, v0))) <= 1e-18 {
                                continue;
                            }
                            if let Some(mp) = trans_mat {
                                trans_tris.entry(mp.to_string()).or_default().push(tri);
                            } else {
                                opaque_tris.push(tri);
                                emitted += 1;
                            }
                        }
                    }
                }
                if trans_mat.is_none()
                    && emitted > 0
                    && let Some(mp) = mat_opt
                {
                    *opaque_mat_counts.entry(mp.to_string()).or_insert(0) += emitted;
                }
            }
        }
        cursor += cnt;
    }

    if opaque_tris.is_empty() && trans_tris.is_empty() {
        return None;
    }
    Some(PartitionedMesh { verts, opaque_tris, opaque_mat_counts, trans_tris })
}

/// Extracts fan-triangulated 3D surface vertices (body-local SI meters) and triangle indices
/// from a `UsdGeom::Mesh` prim transformed by `rel_mat` and scaled by `unit_scale`.
fn extract_mesh_geometry(
    prim: &UsdPrim,
    rel_mat: [[f64; 4]; 4],
    unit_scale: f64,
) -> Option<(Vec<[f64; 3]>, Vec<[u32; 3]>)> {
    let mut verts: Vec<[f64; 3]> = match prim.attr_val("points")? {
        UsdValue::Vec3Array(pts) => {
            if pts.is_empty() {
                return None;
            }
            let mut out = Vec::with_capacity(pts.len());
            for &[vx, vy, vz] in pts {
                let (vx, vy, vz) = (vx as f64, vy as f64, vz as f64);
                let x = (rel_mat[0][0] * vx + rel_mat[0][1] * vy + rel_mat[0][2] * vz + rel_mat[0][3]) * unit_scale;
                let y = (rel_mat[1][0] * vx + rel_mat[1][1] * vy + rel_mat[1][2] * vz + rel_mat[1][3]) * unit_scale;
                let z = (rel_mat[2][0] * vx + rel_mat[2][1] * vy + rel_mat[2][2] * vz + rel_mat[2][3]) * unit_scale;
                if !(x.is_finite() && y.is_finite() && z.is_finite()) {
                    return None;
                }
                out.push([x, y, z]);
            }
            out
        }
        UsdValue::Array(pts_val) => {
            if pts_val.is_empty() {
                return None;
            }
            let mut out = Vec::with_capacity(pts_val.len());
            for p in pts_val {
                let v = p.as_vec3()?;
                let x =
                    (rel_mat[0][0] * v[0] + rel_mat[0][1] * v[1] + rel_mat[0][2] * v[2] + rel_mat[0][3]) * unit_scale;
                let y =
                    (rel_mat[1][0] * v[0] + rel_mat[1][1] * v[1] + rel_mat[1][2] * v[2] + rel_mat[1][3]) * unit_scale;
                let z =
                    (rel_mat[2][0] * v[0] + rel_mat[2][1] * v[1] + rel_mat[2][2] * v[2] + rel_mat[2][3]) * unit_scale;
                if !(x.is_finite() && y.is_finite() && z.is_finite()) {
                    return None;
                }
                out.push([x, y, z]);
            }
            out
        }
        _ => return None,
    };
    if verts.is_empty() {
        return None;
    }

    let c0 = [rel_mat[0][0], rel_mat[1][0], rel_mat[2][0]];
    let c1 = [rel_mat[0][1], rel_mat[1][1], rel_mat[2][1]];
    let c2 = [rel_mat[0][2], rel_mat[1][2], rel_mat[2][2]];
    let neg_det = v3_dot(v3_cross(c0, c1), c2) < 0.0;
    let left_handed = prim.attr_val("orientation").and_then(UsdValue::as_str) == Some("leftHanded");
    let flip = neg_det ^ left_handed;

    let n_verts = verts.len();
    fn extract_ints(v: &UsdValue) -> Option<Cow<'_, [i32]>> {
        match v {
            UsdValue::IntArray(a) => Some(Cow::Borrowed(a.as_slice())),
            UsdValue::Array(items) => {
                Some(Cow::Owned(items.iter().map(|it| it.as_f64().unwrap_or(-1.0).round() as i32).collect()))
            }
            _ => None,
        }
    }
    let fvc = extract_ints(prim.attr_val("faceVertexCounts")?)?;
    let fvi = extract_ints(prim.attr_val("faceVertexIndices")?)?;
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(fvc.len().saturating_mul(2));
    let mut cursor = 0usize;
    for &cnt_raw in fvc.iter() {
        if cnt_raw < 0 {
            continue;
        }
        let cnt = cnt_raw as usize;
        let Some(next_cursor) = cursor.checked_add(cnt) else {
            break;
        };
        if next_cursor > fvi.len() {
            break;
        }
        if cnt >= 3 {
            let idx0 = fvi[cursor];
            if idx0 >= 0 && (idx0 as usize) < n_verts {
                let i0 = idx0 as u32;
                for k in 1..(cnt - 1) {
                    let idx1 = fvi[cursor + k];
                    let idx2 = fvi[cursor + k + 1];
                    if idx1 >= 0 && idx2 >= 0 && (idx1 as usize) < n_verts && (idx2 as usize) < n_verts {
                        let (i1, i2) = (idx1 as u32, idx2 as u32);
                        if i0 != i1 && i1 != i2 && i0 != i2 {
                            let tri = if flip { [i0, i2, i1] } else { [i0, i1, i2] };
                            let v0 = verts[tri[0] as usize];
                            let v1 = verts[tri[1] as usize];
                            let v2 = verts[tri[2] as usize];
                            if v3_norm(v3_cross(v3_sub(v1, v0), v3_sub(v2, v0))) > 1e-18 {
                                tris.push(tri);
                            }
                        }
                    }
                }
            }
        }
        cursor += cnt;
    }

    verts.shrink_to_fit();
    tris.shrink_to_fit();
    if tris.is_empty() { None } else { Some((verts, tris)) }
}

static STL_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn sanitize_mesh_filename(name: &str) -> String {
    let mut s: String =
        name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect();
    while s.contains("__") {
        s = s.replace("__", "_");
    }
    let s = s.trim_matches('_').to_string();
    if s.is_empty() { "mesh".into() } else { s }
}

/// Writes a triangle mesh as a binary STL file (`80-byte header + u32 count + 50 bytes/tri`)
/// into `dir/<safe_name>.stl` if missing, using an atomic temp-file + rename write.
fn write_binary_stl_cached(
    dir: &Path,
    body_name: &str,
    verts: &[[f64; 3]],
    tris: &[[u32; 3]],
) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create mesh cache dir {}: {e}", dir.display()))?;
    let safe = sanitize_mesh_filename(body_name);
    let mut name_hash: u64 = 0xcbf29ce484222325;
    for b in body_name.as_bytes() {
        name_hash ^= *b as u64;
        name_hash = name_hash.wrapping_mul(0x100000001b3);
    }
    let stl_path = dir.join(format!("{safe}_{:08x}.stl", (name_hash & 0xffff_ffff) as u32));
    let n_tris = tris.len().min(u32::MAX as usize);
    let expected_bytes = 84u64 + (n_tris as u64) * 50u64;
    if std::fs::metadata(&stl_path).is_ok_and(|m| m.is_file() && m.len() == expected_bytes) {
        return Ok(stl_path);
    }
    let mut buf = Vec::with_capacity(84 + n_tris * 50);
    let mut header = [0u8; 80];
    let tag = b"OMP binary STL (OpenUSD)";
    header[..tag.len()].copy_from_slice(tag);
    buf.extend_from_slice(&header);
    buf.extend_from_slice(&(n_tris as u32).to_le_bytes());
    for &[i0, i1, i2] in tris.iter().take(n_tris) {
        let v0 = verts[i0 as usize];
        let v1 = verts[i1 as usize];
        let v2 = verts[i2 as usize];
        let n = v3_unit(v3_cross(v3_sub(v1, v0), v3_sub(v2, v0)), [0.0, 0.0, 1.0]);
        for c in n {
            buf.extend_from_slice(&(c as f32).to_le_bytes());
        }
        for v in [v0, v1, v2] {
            for c in v {
                buf.extend_from_slice(&(c as f32).to_le_bytes());
            }
        }
        buf.extend_from_slice(&0u16.to_le_bytes());
    }

    let seq = STL_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(".{safe}.{}.{seq}.stl.tmp", std::process::id()));
    std::fs::write(&tmp_path, &buf).map_err(|e| format!("cannot write temp STL {}: {e}", tmp_path.display()))?;
    if std::fs::rename(&tmp_path, &stl_path).is_err() {
        let _ = std::fs::remove_file(&tmp_path);
        if !stl_path.is_file() {
            return Err(format!("failed to move STL cache into {}", stl_path.display()));
        }
    }
    Ok(stl_path)
}

/// Computes unit-density [`CadMassProps`] from a triangle mesh in-memory, falling back to a
/// bounding-box approximation if the surface is open or degenerate.
fn compute_in_memory_mesh_props(verts: &[[f64; 3]], tris: &[[u32; 3]]) -> Option<CadMassProps> {
    if verts.is_empty() || tris.is_empty() {
        return None;
    }
    let mp = mass_props_from_tris(verts, tris);
    if mp.volume > 1e-15
        && mp.inertia[0].is_finite()
        && mp.inertia[1].is_finite()
        && mp.inertia[2].is_finite()
        && mp.inertia[0] > 0.0
        && mp.inertia[1] > 0.0
        && mp.inertia[2] > 0.0
    {
        return Some(mp);
    }
    // Fallback for open/thin shells: uniform-density bounding-box inertia
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in verts {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    if !lo[0].is_finite() {
        return None;
    }
    let dx = (hi[0] - lo[0]).max(1e-3);
    let dy = (hi[1] - lo[1]).max(1e-3);
    let dz = (hi[2] - lo[2]).max(1e-3);
    let vol = dx * dy * dz;
    Some(CadMassProps {
        volume: vol,
        area: mp.area,
        centroid: [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])],
        inertia: [
            vol * (dy * dy + dz * dz) / 12.0,
            vol * (dx * dx + dz * dz) / 12.0,
            vol * (dx * dx + dy * dy) / 12.0,
            0.0,
            0.0,
            0.0,
        ],
    })
}

/// Wraps a body-local triangle mesh into a `SurfaceImport` [`GeometryAsset`].
/// When `mesh_cache_dir` is `Some(dir)`, writes a binary STL file once and references it by path;
/// otherwise embeds ASCII OBJ bytes directly in the asset.
fn mesh_surface_asset(
    label: &str,
    body_name: &str,
    verts: &[[f64; 3]],
    tris: &[[u32; 3]],
    mesh_cache_dir: Option<&Path>,
) -> GeometryAsset {
    let src = if let Some(dir) = mesh_cache_dir
        && let Ok(stl_path) = write_binary_stl_cached(dir, body_name, verts, tris)
    {
        ImportSource::from_path(stl_path.to_string_lossy().into_owned())
    } else {
        let obj_text = format_obj_string(verts, tris, &[]);
        let safe_file = sanitize_mesh_filename(label);
        ImportSource::from_embedded(format!("{safe_file}.obj"), obj_text.as_bytes())
    };
    let mut asset = GeometryAsset { id: 1, name: label.to_string(), dim: GeomDim::D3, ..Default::default() };
    let fid = asset.alloc_feature_id();
    asset.features.push(GeomFeature {
        id: fid,
        name: label.to_string(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::SurfaceImport { src },
    });
    asset
}

fn extract_display_color(prim: &UsdPrim) -> Option<[u8; 4]> {
    let col_val = prim.attr_val("primvars:displayColor")?;
    let rgb = match col_val {
        UsdValue::Vec3Array(pts) => pts.first().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])?,
        UsdValue::Array(items) => items.first().and_then(UsdValue::as_vec3)?,
        other => other.as_vec3()?,
    };
    let alpha = match prim.attr_val("primvars:displayOpacity") {
        Some(UsdValue::Array(items)) => items.first().and_then(UsdValue::as_f64).unwrap_or(1.0),
        Some(v) => v.as_f64().unwrap_or(1.0),
        None => 1.0,
    };
    Some(linear_rgb_to_srgb(rgb, alpha))
}

fn bound_shade_material_path(prim: &UsdPrim) -> Option<String> {
    if let Some(p) = prim
        .attr_val("material:binding")
        .or_else(|| prim.attr_val("material:binding:preview"))
        .and_then(UsdValue::as_path)
    {
        return Some(p.to_string());
    }
    for c in &prim.children {
        if c.type_name == "GeomSubset"
            && let Some(p) = c
                .attr_val("material:binding")
                .or_else(|| c.attr_val("material:binding:preview"))
                .and_then(UsdValue::as_path)
        {
            return Some(p.to_string());
        }
    }
    None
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
    body_name: &str,
    mesh_cache_dir: Option<&Path>,
) -> Option<ColliderExtract> {
    if !is_geom_shape(&prim.type_name) {
        return None;
    }
    let (local_pos, local_q, local_scale) = decompose_mat4(rel_mat);
    let center = v3_scale(local_pos, unit_scale);
    let sx = local_scale[0].abs();
    let sy = local_scale[1].abs();
    let sz = local_scale[2].abs();
    let mut in_memory_props: Option<CadMassProps> = None;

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
                let mut a = GeometryAsset { id: 1, name: label.to_string(), dim: GeomDim::D3, ..Default::default() };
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
        "Cone" => {
            // OpenUSD UsdGeomCone defaults: radius = 1, height = 2, axis = "Z" (base at -h/2, apex at +h/2)
            let r0 = prim.attr_val("radius").and_then(UsdValue::as_f64).unwrap_or(1.0).abs();
            let h0 = prim.attr_val("height").and_then(UsdValue::as_f64).unwrap_or(2.0).abs();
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
            cone(label, a, b, r, 0.0)
        }
        "Plane" | "Quad" => {
            // OpenUSD UsdGeomPlane defaults: width = 2.0, length = 2.0, axis = "Z" (normal axis)
            let ax_tok = prim.attr_val("axis").and_then(UsdValue::as_str).unwrap_or("Z");
            let ext = extract_prim_extent(prim);
            let (w_def, l_def) = match (ext, ax_tok) {
                (Some((lo, hi)), "X" | "x") => ((hi[1] - lo[1]).max(1e-4), (hi[2] - lo[2]).max(1e-4)),
                (Some((lo, hi)), "Y" | "y") => ((hi[2] - lo[2]).max(1e-4), (hi[0] - lo[0]).max(1e-4)),
                (Some((lo, hi)), _) => ((hi[0] - lo[0]).max(1e-4), (hi[1] - lo[1]).max(1e-4)),
                (None, _) => (2.0, 2.0),
            };
            let w0 = prim.attr_val("width").and_then(UsdValue::as_f64).unwrap_or(w_def).abs();
            let l0 = prim.attr_val("length").and_then(UsdValue::as_f64).unwrap_or(l_def).abs();
            let thin = (0.004 * unit_scale).max(1e-3);
            let dims = match ax_tok {
                "X" | "x" => [thin, (w0 * sy * unit_scale).max(1e-4), (l0 * sz * unit_scale).max(1e-4)],
                "Y" | "y" => [(l0 * sx * unit_scale).max(1e-4), thin, (w0 * sz * unit_scale).max(1e-4)],
                _ => [(w0 * sx * unit_scale).max(1e-4), (l0 * sy * unit_scale).max(1e-4), thin],
            };
            box3d(label, center, dims, quat_euler(local_q))
        }
        "BasisCurves" => {
            let avg_scale = (sx + sy + sz) / 3.0;
            if let Some((verts, tris)) = extract_basis_curves_mesh(prim, rel_mat, unit_scale, avg_scale) {
                in_memory_props = compute_in_memory_mesh_props(&verts, &tris);
                mesh_surface_asset(label, body_name, &verts, &tris, mesh_cache_dir)
            } else if let Some((lo, hi)) = extract_prim_extent(prim) {
                extent_proxy_box(label, lo, hi, rel_mat, unit_scale)
            } else {
                box3d(label, center, [0.10; 3], [0.0; 3])
            }
        }
        "Points" => {
            let avg_scale = (sx + sy + sz) / 3.0;
            if let Some((verts, tris)) = extract_points_mesh(prim, rel_mat, unit_scale, avg_scale) {
                in_memory_props = compute_in_memory_mesh_props(&verts, &tris);
                mesh_surface_asset(label, body_name, &verts, &tris, mesh_cache_dir)
            } else if let Some((lo, hi)) = extract_prim_extent(prim) {
                extent_proxy_box(label, lo, hi, rel_mat, unit_scale)
            } else {
                box3d(label, center, [0.10; 3], [0.0; 3])
            }
        }
        "Mesh" => {
            if let Some((verts, tris)) = extract_mesh_geometry(prim, rel_mat, unit_scale) {
                in_memory_props = compute_in_memory_mesh_props(&verts, &tris);
                mesh_surface_asset(label, body_name, &verts, &tris, mesh_cache_dir)
            } else {
                // Fallback when a Mesh prim has no valid faces (missing topology, all-degenerate
                // faces, or unresolved external reference): prefer transformed `points` AABB, then
                // authored `extent`, and only lastly a 0.10 m fallback cube centered at `center`.
                let mut lo = [f64::INFINITY; 3];
                let mut hi = [f64::NEG_INFINITY; 3];
                let mut accum = |v: [f64; 3]| {
                    let q = [
                        (rel_mat[0][0] * v[0] + rel_mat[0][1] * v[1] + rel_mat[0][2] * v[2] + rel_mat[0][3])
                            * unit_scale,
                        (rel_mat[1][0] * v[0] + rel_mat[1][1] * v[1] + rel_mat[1][2] * v[2] + rel_mat[1][3])
                            * unit_scale,
                        (rel_mat[2][0] * v[0] + rel_mat[2][1] * v[1] + rel_mat[2][2] * v[2] + rel_mat[2][3])
                            * unit_scale,
                    ];
                    if q.iter().all(|c| c.is_finite()) {
                        for k in 0..3 {
                            lo[k] = lo[k].min(q[k]);
                            hi[k] = hi[k].max(q[k]);
                        }
                    }
                };
                match prim.attr_val("points") {
                    Some(UsdValue::Vec3Array(pts)) => {
                        for &[vx, vy, vz] in pts {
                            accum([vx as f64, vy as f64, vz as f64]);
                        }
                    }
                    Some(UsdValue::Array(pts)) => {
                        for p in pts {
                            if let Some(v) = p.as_vec3() {
                                accum(v);
                            }
                        }
                    }
                    _ => {}
                }
                let has_pts_span =
                    lo[0].is_finite() && (hi[0] - lo[0] > 1e-6 || hi[1] - lo[1] > 1e-6 || hi[2] - lo[2] > 1e-6);
                if has_pts_span {
                    let c = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
                    let sz_box = [(hi[0] - lo[0]).max(1e-4), (hi[1] - lo[1]).max(1e-4), (hi[2] - lo[2]).max(1e-4)];
                    box3d(label, c, sz_box, [0.0; 3])
                } else if let Some((ext_lo, ext_hi)) = extract_prim_extent(prim) {
                    extent_proxy_box(label, ext_lo, ext_hi, rel_mat, unit_scale)
                } else if lo[0].is_finite() {
                    let c = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
                    box3d(label, c, [0.10; 3], [0.0; 3])
                } else {
                    box3d(label, center, [0.10; 3], [0.0; 3])
                }
            }
        }
        _ => return None,
    };

    let (collide, friction, restitution) = extract_collider_contact(prim, materials);
    let shade_mat_path = bound_shade_material_path(prim);
    let display_color = extract_display_color(prim);

    Some(ColliderExtract { asset, collide, friction, restitution, shade_mat_path, display_color, in_memory_props })
}

fn extract_collider_contact(prim: &UsdPrim, materials: &HashMap<String, PhysMaterial>) -> (bool, f64, f64) {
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
    (collide, friction, restitution)
}

/// Collects all descendant `Mesh` prims belonging to one rigid body (stopping at nested rigid bodies),
/// along with any material binding and hidden/guide flag inherited from ancestor Xforms.
fn collect_body_meshes<'a>(
    prim: &'a UsdPrim,
    rel_mat: [[f64; 4]; 4],
    is_root: bool,
    inherited_mat: Option<&'a str>,
    inherited_hidden: bool,
    depth: usize,
    out: &mut Vec<(&'a UsdPrim, [[f64; 4]; 4], Option<&'a str>, bool)>,
) {
    if depth >= MAX_PRIM_TREE_DEPTH || !prim_is_active(prim) {
        return;
    }
    if !is_root && prim.has_api("PhysicsRigidBodyAPI") {
        return;
    }
    let cur_mat = prim_direct_shade_mat(prim).or(inherited_mat);
    let cur_hidden = inherited_hidden || is_hidden_or_guide_prim(prim);
    if prim.type_name == "Mesh" {
        out.push((prim, rel_mat, cur_mat, cur_hidden));
    }
    for c in &prim.children {
        if c.has_api("PhysicsRigidBodyAPI") || !prim_is_active(c) {
            continue;
        }
        let (cl, _) = local_xform_mat(c);
        collect_body_meshes(c, mat4_mul(rel_mat, cl), false, cur_mat, cur_hidden, depth + 1, out);
    }
}

/// Finds the first collider prim on `body_prim` itself or among its descendants (stopping at nested rigid bodies).
fn find_body_collider<'a>(
    prim: &'a UsdPrim,
    rel_mat: [[f64; 4]; 4],
    is_root: bool,
    depth: usize,
) -> Option<(&'a UsdPrim, [[f64; 4]; 4])> {
    if depth >= MAX_PRIM_TREE_DEPTH || !prim_is_active(prim) {
        return None;
    }
    if !is_root && prim.has_api("PhysicsRigidBodyAPI") {
        return None;
    }
    if is_geom_shape(&prim.type_name)
        && (prim.has_api("PhysicsCollisionAPI") || prim.attrs.contains_key("physics:collisionEnabled"))
    {
        return Some((prim, rel_mat));
    }
    for c in &prim.children {
        if c.has_api("PhysicsRigidBodyAPI") || !prim_is_active(c) {
            continue;
        }
        let (cl, _) = local_xform_mat(c);
        let cm = mat4_mul(rel_mat, cl);
        if let Some(found) = find_body_collider(c, cm, false, depth + 1) {
            return Some(found);
        }
    }
    // Fallback: visual geometry child without explicit PhysicsCollisionAPI
    if is_geom_shape(&prim.type_name) {
        return Some((prim, rel_mat));
    }
    for c in &prim.children {
        if c.has_api("PhysicsRigidBodyAPI") || !prim_is_active(c) {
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

struct PendingGlassCompanion {
    parent_cid: u32,
    parent_unique_name: String,
    mat_path: String,
    mat_short: String,
    multiple_for_parent: bool,
    pos_z: [f64; 3],
    rot_deg: [f64; 3],
    asset: GeometryAsset,
    canvas_pos: [f32; 2],
}

struct ImportCtx<'a> {
    proj: &'a mut Project,
    opts: &'a UsdImportOptions,
    q_stage: [f64; 4],
    unit_scale: f64,
    mass_scale: f64,
    materials: HashMap<String, PhysMaterial>,
    shade_materials: HashMap<String, ShadeMaterial>,
    /// USD material path -> OMP `MaterialDef::id` already added to `proj.materials`
    mat_id_map: HashMap<String, String>,
    bodies: HashMap<String, ImportedBody>,
    used_body_names: HashSet<String>,
    pending_companions: Vec<PendingGlassCompanion>,
    world_ground_id: Option<u32>,
    body_count: usize,
    joint_count: usize,
    up_axis: String,
    /// When `true`, import standalone visual geometry prims as fixed rigid bodies (for pure visual USD assets).
    visual_only: bool,
}

impl<'a> ImportCtx<'a> {
    /// Allocates a deterministic unique name starting from `desired` against `self.used_body_names`.
    fn alloc_unique_name(&mut self, desired: &str) -> String {
        if self.used_body_names.insert(desired.to_string()) {
            return desired.to_string();
        }
        let mut k = 2usize;
        loop {
            let cand = format!("{desired}_{k}");
            if self.used_body_names.insert(cand.clone()) {
                return cand;
            }
            k += 1;
        }
    }
    /// Allocates a deterministic unique component name for an imported body prim.
    /// When a leaf `prim.name` is already taken, qualifies it as `<Parent>_<Name>` (or appends `_2`, `_3`, ...).
    fn alloc_unique_body_name(&mut self, prim: &UsdPrim) -> String {
        if self.used_body_names.insert(prim.name.clone()) {
            return prim.name.clone();
        }
        let qualified = prim
            .path
            .rsplit_once('/')
            .and_then(|(parent_path, _)| parent_path.rsplit('/').next())
            .filter(|p| !p.is_empty())
            .map(|parent| format!("{parent}_{}", prim.name))
            .unwrap_or_else(|| prim.name.clone());
        if self.used_body_names.insert(qualified.clone()) {
            return qualified;
        }
        let mut k = 2usize;
        loop {
            let cand = format!("{qualified}_{k}");
            if self.used_body_names.insert(cand.clone()) {
                return cand;
            }
            k += 1;
        }
    }

    /// Lazily creates (or reuses) a single `ground` component (`"UsdWorld"`) for world-anchored joints.
    fn ensure_world_ground(&mut self) -> u32 {
        if let Some(gid) = self.world_ground_id {
            return gid;
        }
        let cid = self.proj.add("ground", [100.0, 20.0]);
        self.proj.rename(cid, "UsdWorld");
        self.used_body_names.insert("UsdWorld".to_string());
        self.world_ground_id = Some(cid);
        cid
    }
    fn ensure_shade_material(&mut self, mat_path: &str) -> Option<String> {
        if let Some(id) = self.mat_id_map.get(mat_path) {
            return Some(id.clone());
        }
        let shade = self.shade_materials.get(mat_path)?.clone();
        let base_id = sanitize_mat_id(&shade.name);
        let mut id = base_id.clone();
        let mut k = 2usize;
        while self.proj.materials.iter().any(|m| m.id == id) {
            id = format!("{base_id}_{k}");
            k += 1;
        }
        self.proj.materials.push(make_pbr_material_def(id.clone(), &shade));
        self.mat_id_map.insert(mat_path.to_string(), id.clone());
        Some(id)
    }

    fn ensure_display_color_material(&mut self, name: &str, rgba: [u8; 4]) -> String {
        let key = format!("__display_{:02x}{:02x}{:02x}{:02x}", rgba[0], rgba[1], rgba[2], rgba[3]);
        if let Some(id) = self.mat_id_map.get(&key) {
            return id.clone();
        }
        let base_id = sanitize_mat_id(&format!("{name}_color"));
        let mut id = base_id.clone();
        let mut k = 2usize;
        while self.proj.materials.iter().any(|m| m.id == id) {
            id = format!("{base_id}_{k}");
            k += 1;
        }
        let opacity = rgba[3] as f32 / 255.0;
        let shade = ShadeMaterial {
            name: format!("{name} Color"),
            diffuse_srgb: rgba,
            metallic: 0.0,
            roughness: 0.6,
            opacity,
            transmission: if opacity < 0.99 { (1.0 - opacity).clamp(0.35, 0.92) } else { 0.0 },
            ior: 1.5,
            emissive_srgb: [0, 0, 0],
        };
        self.proj.materials.push(make_pbr_material_def(id.clone(), &shade));
        self.mat_id_map.insert(key, id.clone());
        id
    }

    fn walk_scene_and_bodies(&mut self, prim: &UsdPrim, parent_mat: [[f64; 4]; 4], inside_rigid_body: bool, depth: usize) {
        if depth >= MAX_PRIM_TREE_DEPTH || !prim_is_active(prim) {
            return;
        }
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
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(9.81 / self.unit_scale);
            let g_si_stage = v3_scale(g_dir, g_mag_stage * self.unit_scale);
            let g_z = qrot(self.q_stage, g_si_stage);
            if g_z.iter().all(|v| v.is_finite()) {
                self.proj.study.gravity = g_z;
            }
        }

        let is_rb = prim.has_api("PhysicsRigidBodyAPI");
        let is_static_collider = !inside_rigid_body
            && !is_rb
            && is_geom_shape(&prim.type_name)
            && (prim.has_api("PhysicsCollisionAPI") || self.visual_only);
        let is_unresolved_extent_proxy = !inside_rigid_body
            && !is_rb
            && self.visual_only
            && prim_has_unresolved_arc(prim)
            && extract_prim_extent(prim).is_some();

        if is_rb || is_static_collider || is_unresolved_extent_proxy {
            self.import_body(prim, world_mat, is_rb);
            // Still traverse children in case of nested articulated rigid bodies (e.g. Xform hierarchies)
            for c in &prim.children {
                self.walk_scene_and_bodies(c, world_mat, true, depth + 1);
            }
            return;
        }

        for c in &prim.children {
            self.walk_scene_and_bodies(c, world_mat, inside_rigid_body, depth + 1);
        }
    }

    fn import_body(&mut self, prim: &UsdPrim, world_mat: [[f64; 4]; 4], is_rb: bool) {
        let (pos_stage, quat_stage, body_scale) = decompose_mat4(world_mat);
        let pos_z = sanitize_v3(qrot(self.q_stage, v3_scale(pos_stage, self.unit_scale)), [0.0; 3]);
        let quat_z = qnorm(qmul(self.q_stage, quat_stage));
        let rot_deg = sanitize_v3(quat_euler(quat_z), [0.0; 3]);
        let canvas_pos = [100.0 + (self.body_count as f32) * 180.0, 120.0];
        self.body_count += 1;

        let unique_name = self.alloc_unique_body_name(prim);

        // Explicit ground tag
        if prim.custom_data("omp:kind").and_then(UsdValue::as_str) == Some("ground") {
            let cid = self.proj.add("ground", canvas_pos);
            self.proj.rename(cid, &unique_name);
            self.bodies.insert(prim.path.clone(), ImportedBody { comp_id: cid, pos_z, quat_z, scale: body_scale });
            return;
        }

        // Collider extraction (include any scale on the body Xform itself into the local collider transform).
        // Partition Mesh faces into opaque faces (for the main body, picking the dominant opaque material
        // by triangle count) vs transparent/glass faces grouped by USD material path (emitted as companion
        // visual-only bodies so steel frames never turn invisible and polycarbonate/glass windows stay clear).
        let root_scale_mat = mat4_scale(body_scale);
        let geom_label = format!("{unique_name} Geometry");
        let cache_dir = self.opts.mesh_cache_dir.as_deref();
        let primary_hit = find_body_collider(prim, root_scale_mat, true, 0);
        let mut pending_trans: Vec<(String, Vec<[f64; 3]>, Vec<[u32; 3]>)> = Vec::new();
        let collider: Option<ColliderExtract> = if let Some((cprim, primary_rmat)) = primary_hit
            && cprim.type_name == "Mesh"
        {
            let mut all_meshes = Vec::new();
            collect_body_meshes(prim, root_scale_mat, true, None, false, 0, &mut all_meshes);
            let has_visible_mesh = all_meshes.iter().any(|&(_, _, _, hidden)| !hidden);
            let mut opaque_verts: Vec<[f64; 3]> = Vec::new();
            let mut opaque_tris: Vec<[u32; 3]> = Vec::new();
            let mut opaque_mat_counts: BTreeMap<String, usize> = BTreeMap::new();
            let mut trans_buckets: BTreeMap<String, (Vec<[f64; 3]>, Vec<[u32; 3]>)> = BTreeMap::new();
            let (mut any_collide, mut friction, mut restitution) = extract_collider_contact(cprim, &self.materials);
            let mut disp_hit: Option<[u8; 4]> = extract_display_color(cprim);
            for (mp, rmat, inh_mat, is_hidden) in all_meshes {
                let (c_on, c_mu, c_e) = extract_collider_contact(mp, &self.materials);
                if c_on {
                    if !any_collide {
                        friction = c_mu;
                        restitution = c_e;
                    }
                    any_collide = true;
                }
                // Skip guide/invisible collision proxy meshes when the body already has visible render meshes
                // (avoids doubling triangle counts on Isaac Sim robot links with separate visuals/ & collisions/).
                if has_visible_mesh && is_hidden {
                    continue;
                }
                if let Some(pm) =
                    extract_mesh_geometry_partitioned(mp, rmat, self.unit_scale, inh_mat, &self.shade_materials)
                {
                    if !pm.opaque_tris.is_empty() {
                        let (cv, ct) = compact_mesh(&pm.verts, &pm.opaque_tris);
                        if let Ok(base) = u32::try_from(opaque_verts.len())
                            && opaque_verts.len().checked_add(cv.len()).is_some_and(|n| n <= u32::MAX as usize)
                        {
                            opaque_verts.extend(cv);
                            opaque_tris.extend(ct.into_iter().map(|t| [t[0] + base, t[1] + base, t[2] + base]));
                            for (mpath, cnt) in pm.opaque_mat_counts {
                                *opaque_mat_counts.entry(mpath).or_insert(0) += cnt;
                            }
                        }
                    }
                    for (mpath, ttris) in pm.trans_tris {
                        if ttris.is_empty() {
                            continue;
                        }
                        let (cv, ct) = compact_mesh(&pm.verts, &ttris);
                        let (bv, bt) = trans_buckets.entry(mpath).or_default();
                        if let Ok(base) = u32::try_from(bv.len())
                            && bv.len().checked_add(cv.len()).is_some_and(|n| n <= u32::MAX as usize)
                        {
                            bv.extend(cv);
                            bt.extend(ct.into_iter().map(|t| [t[0] + base, t[1] + base, t[2] + base]));
                        }
                    }
                    if disp_hit.is_none() {
                        disp_hit = extract_display_color(mp);
                    }
                }
            }
            if !opaque_tris.is_empty() {
                let best_opaque_mat = opaque_mat_counts.into_iter().max_by_key(|(_, cnt)| *cnt).map(|(mpath, _)| mpath);
                let in_memory_props = compute_in_memory_mesh_props(&opaque_verts, &opaque_tris);
                let asset = mesh_surface_asset(&geom_label, &unique_name, &opaque_verts, &opaque_tris, cache_dir);
                for (mpath, (tv, tt)) in trans_buckets {
                    if !tt.is_empty() {
                        pending_trans.push((mpath, tv, tt));
                    }
                }
                Some(ColliderExtract {
                    asset,
                    collide: any_collide,
                    friction,
                    restitution,
                    shade_mat_path: best_opaque_mat,
                    display_color: disp_hit,
                    in_memory_props,
                })
            } else if let Some(best_key) =
                trans_buckets.iter().max_by_key(|(_, (_, tt))| tt.len()).map(|(k, _)| k.clone())
                && let Some((main_v, main_t)) = trans_buckets.remove(&best_key)
            {
                // Entire rigid body is transparent: keep dominant transparent bucket on main body
                let in_memory_props = compute_in_memory_mesh_props(&main_v, &main_t);
                let asset = mesh_surface_asset(&geom_label, &unique_name, &main_v, &main_t, cache_dir);
                for (mpath, (tv, tt)) in trans_buckets {
                    if !tt.is_empty() {
                        pending_trans.push((mpath, tv, tt));
                    }
                }
                Some(ColliderExtract {
                    asset,
                    collide: any_collide,
                    friction,
                    restitution,
                    shade_mat_path: Some(best_key),
                    display_color: disp_hit,
                    in_memory_props,
                })
            } else {
                extract_collider(
                    cprim,
                    primary_rmat,
                    self.unit_scale,
                    &self.materials,
                    &geom_label,
                    &unique_name,
                    cache_dir,
                )
            }
        } else {
            primary_hit
                .and_then(|(cprim, rmat)| {
                    extract_collider(
                        cprim,
                        rmat,
                        self.unit_scale,
                        &self.materials,
                        &geom_label,
                        &unique_name,
                        cache_dir,
                    )
                })
                .or_else(|| {
                    // Fallback proxy when a rigid body or unresolved external reference/payload has
                    // no child UsdGeom shape but carries an authored `extent` bounding box.
                    let (eprim, emat, lo, hi) = find_extent_fallback(prim, root_scale_mat, true, 0)?;
                    let asset = extent_proxy_box(&geom_label, lo, hi, emat, self.unit_scale);
                    let (collide, friction, restitution) = extract_collider_contact(eprim, &self.materials);
                    Some(ColliderExtract {
                        asset,
                        collide,
                        friction,
                        restitution,
                        shade_mat_path: bound_shade_material_path(eprim),
                        display_color: extract_display_color(eprim),
                        in_memory_props: None,
                    })
                })
        };

        // Explicit floor tag
        if prim.custom_data("omp:kind").and_then(UsdValue::as_str) == Some("floor") {
            let cid = self.proj.add("floor", canvas_pos);
            self.proj.rename(cid, &unique_name);
            if let Some(col) = collider {
                self.proj.set(cid, "friction", Value::Num(col.friction));
                self.proj.set(cid, "restitution", Value::Num(col.restitution));
                // Bake floor world translation into its Box geometry asset (matching OMP floor convention)
                let mut asset = col.asset;
                if let Some(f) = asset.features.first_mut()
                    && let GeomOp::Box { center, rot_deg: r, .. } = &mut f.shape
                {
                    let c_old = [
                        center[0].as_f64().unwrap_or(0.0),
                        center[1].as_f64().unwrap_or(0.0),
                        center[2].as_f64().unwrap_or(0.0),
                    ];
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
        self.proj.rename(cid, &unique_name);
        self.proj.set(cid, "pos", Value::Vec3(pos_z));
        self.proj.set(cid, "rot", Value::Vec3(rot_deg));

        let rb_enabled = prim.attr_val("physics:rigidBodyEnabled").and_then(UsdValue::as_bool).unwrap_or(true);
        let kinematic = prim.attr_val("physics:kinematicEnabled").and_then(UsdValue::as_bool).unwrap_or(false);
        let fixed = !is_rb || !rb_enabled || kinematic;
        self.proj.set(cid, "fixed", Value::Bool(fixed));

        if let Some(v_stage) = prim
            .attr_val("physics:velocity")
            .and_then(UsdValue::as_vec3)
            .filter(|v| v.iter().all(|x| x.is_finite()))
        {
            self.proj.set(cid, "vel", Value::Vec3(qrot(self.q_stage, v3_scale(v_stage, self.unit_scale))));
        }
        if let Some(w_deg_stage) = prim
            .attr_val("physics:angularVelocity")
            .and_then(UsdValue::as_vec3)
            .filter(|w| w.iter().all(|x| x.is_finite()))
        {
            let w_rad_stage = [w_deg_stage[0].to_radians(), w_deg_stage[1].to_radians(), w_deg_stage[2].to_radians()];
            self.proj.set(cid, "angvel", Value::Vec3(qrot(self.q_stage, w_rad_stage)));
        }

        // Bind extracted collider geometry (replacing the default asset created by `proj.add`)
        let old_gid = self.proj.comp(cid).and_then(|c| c.geom.as_ref().map(|g| g.asset_id));
        let mut bound_asset_id: Option<u32> = None;
        let shade_mat_path = collider.as_ref().and_then(|c| c.shade_mat_path.clone()).or_else(|| {
            if pending_trans.is_empty() {
                bound_shade_material_path(prim)
            } else {
                bound_shade_material_path(prim)
                    .filter(|p| !self.shade_materials.get(p).is_some_and(is_transparent_shade))
            }
        });
        let display_color = extract_display_color(prim).or_else(|| collider.as_ref().and_then(|c| c.display_color));
        let in_memory_props = collider.as_ref().and_then(|c| c.in_memory_props);
        let has_geom = if let Some(col) = collider {
            let collide = self.opts.default_collide.unwrap_or(col.collide);
            self.proj.set(cid, "collide", Value::Bool(collide));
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
            if let Some(c) = self.opts.default_collide {
                self.proj.set(cid, "collide", Value::Bool(c));
            }
            if let Some(c) = self.proj.comp_mut(cid) {
                c.geom = None;
            }
            if let Some(old) = old_gid {
                self.proj.geometries.retain(|g| g.id != old);
            }
            false
        };

        // Bind UsdShade PBR material (or primvars:displayColor fallback) to the body component
        let assigned_mat_id = shade_mat_path
            .as_deref()
            .and_then(|p| self.ensure_shade_material(p))
            .or_else(|| display_color.map(|rgba| self.ensure_display_color_material(&unique_name, rgba)));
        if let Some(mid) = assigned_mat_id
            && let Some(c) = self.proj.comp_mut(cid)
        {
            c.material = Some(mid);
        }

        // Mass properties from PhysicsMassAPI
        let s = self.unit_scale;
        let ms = self.mass_scale;
        let mass_attr = prim
            .attr_val("physics:mass")
            .and_then(UsdValue::as_f64)
            .filter(|m| m.is_finite() && *m > 0.0)
            .map(|m| m * ms);
        let density_attr = prim
            .attr_val("physics:density")
            .and_then(UsdValue::as_f64)
            .filter(|d| d.is_finite() && *d > 0.0)
            .map(|d| d * ms / (s * s * s));
        let diag_attr = prim
            .attr_val("physics:diagonalInertia")
            .and_then(UsdValue::as_vec3)
            .filter(|i| i.iter().all(|v| v.is_finite() && *v > 0.0))
            .map(|i| v3_scale(i, ms * s * s));
        // `physics:centerOfMass` is authored in the prim's local space (scaled by body_scale * metersPerUnit).
        let com_attr = prim
            .attr_val("physics:centerOfMass")
            .and_then(UsdValue::as_vec3)
            .filter(|c| c.iter().all(|v| v.is_finite()))
            .map(|c| [c[0] * body_scale[0] * s, c[1] * body_scale[1] * s, c[2] * body_scale[2] * s]);
        let prin_q = prim
            .attr_val("physics:principalAxes")
            .and_then(UsdValue::as_quat)
            .map(qnorm)
            .unwrap_or([1.0, 0.0, 0.0, 0.0]);

        // Helper to compute unit-density (volume, diag_I, xy_I) from in-memory mesh props first
        // (zero disk re-read for cached STL meshes) or from the bound primitive collider asset.
        let unit_props_from_geom = |proj: &Project| -> Option<(f64, [f64; 3], [f64; 3])> {
            if let Some(mp) = in_memory_props
                && mp.volume > 1e-15
            {
                return Some((
                    mp.volume,
                    [mp.inertia[0].max(1e-12), mp.inertia[1].max(1e-12), mp.inertia[2].max(1e-12)],
                    [mp.inertia[3], mp.inertia[4], mp.inertia[5]],
                ));
            }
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

        // Queue transparent/glass face buckets for companion visual-only bodies (finalized after
        // `walk_joints` so `PhysicsFixedJoint` FixedToWorld anchors are known before deciding fixed vs welded).
        let multiple_for_parent = pending_trans.len() > 1;
        for (mat_path, tv, tt) in pending_trans {
            let mat_short = mat_path.rsplit('/').next().unwrap_or("Glass").to_string();
            let stl_key =
                if multiple_for_parent { format!("{unique_name}_{mat_short}") } else { format!("{unique_name}_Glass") };
            let glass_label = format!("{stl_key} Geometry");
            let asset = mesh_surface_asset(&glass_label, &stl_key, &tv, &tt, self.opts.mesh_cache_dir.as_deref());
            let comp_canvas = [100.0 + (self.body_count as f32) * 180.0, 120.0];
            self.body_count += 1;
            self.pending_companions.push(PendingGlassCompanion {
                parent_cid: cid,
                parent_unique_name: unique_name.clone(),
                mat_path,
                mat_short,
                multiple_for_parent,
                pos_z,
                rot_deg,
                asset,
                canvas_pos: comp_canvas,
            });
        }
    }

    /// Emits queued companion visual-only transparent/glass rigid bodies after joints have been
    /// imported. Fixed parents get `fixed = true` companions (zero Chrono DOFs); moving parents
    /// get low-inertia companions rigidly welded to the parent via a `fixed_joint`.
    fn finalize_glass_companions(&mut self) {
        let companions = std::mem::take(&mut self.pending_companions);
        for comp in companions {
            let desired = if comp.multiple_for_parent {
                format!("{}_{}", comp.parent_unique_name, comp.mat_short)
            } else {
                format!("{}_Glass", comp.parent_unique_name)
            };
            let glass_name = self.alloc_unique_name(&desired);
            let parent_fixed = self
                .proj
                .comp(comp.parent_cid)
                .and_then(|c| c.params.get("fixed"))
                .is_some_and(|v| matches!(v, Value::Bool(true)));

            let gcid = self.proj.add("body", comp.canvas_pos);
            self.proj.rename(gcid, &glass_name);
            self.proj.set(gcid, "pos", Value::Vec3(comp.pos_z));
            self.proj.set(gcid, "rot", Value::Vec3(comp.rot_deg));
            self.proj.set(gcid, "collide", Value::Bool(false));
            self.proj.set(gcid, "fixed", Value::Bool(parent_fixed));
            self.proj.set(gcid, "mass_mode", Value::Choice("Given mass and inertia".into()));
            self.proj.set(gcid, "mass", Value::Num(0.01));
            self.proj.set(gcid, "inertia", Value::Vec3([1e-4, 1e-4, 1e-4]));
            self.proj.set(gcid, "inertia_xy", Value::Vec3([0.0; 3]));

            let old_gid = self.proj.comp(gcid).and_then(|c| c.geom.as_ref().map(|g| g.asset_id));
            let aid = self.proj.add_geometry(comp.asset);
            self.proj.bind_geometry(gcid, aid, None, None);
            if let Some(old) = old_gid {
                self.proj.geometries.retain(|g| g.id != old);
            }

            let mat_id = self.ensure_shade_material(&comp.mat_path);
            if let Some(c) = self.proj.comp_mut(gcid) {
                c.material = mat_id;
                c.note = "usd_glass_companion".into();
            }

            if !parent_fixed {
                let jpos = [140.0 + (self.joint_count as f32) * 180.0, 280.0];
                self.joint_count += 1;
                let jcid = self.proj.add("fixed_joint", jpos);
                let jname = self.alloc_unique_name(&format!("{glass_name}_Weld"));
                self.proj.rename(jcid, &jname);
                self.proj.set(jcid, "loc_mode", Value::Choice("Absolute".into()));
                self.proj.set(jcid, "pos", Value::Vec3(comp.pos_z));
                if let Some(jc) = self.proj.comp_mut(jcid) {
                    jc.note = "usd_glass_companion".into();
                }
                self.proj.connect((jcid, "A"), (gcid, "frame"));
                self.proj.connect((jcid, "B"), (comp.parent_cid, "frame"));
            }
        }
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

    fn walk_joints(&mut self, prim: &UsdPrim, depth: usize) {
        if depth >= MAX_PRIM_TREE_DEPTH || !prim_is_active(prim) {
            return;
        }
        if matches!(
            prim.type_name.as_str(),
            "PhysicsRevoluteJoint"
                | "PhysicsPrismaticJoint"
                | "PhysicsSphericalJoint"
                | "PhysicsFixedJoint"
                | "PhysicsDistanceJoint"
        ) {
            self.import_joint(prim);
        }
        for c in &prim.children {
            self.walk_joints(c, depth + 1);
        }
    }

    fn import_joint(&mut self, prim: &UsdPrim) {
        if prim.attr_val("physics:jointEnabled").and_then(UsdValue::as_bool) == Some(false) {
            return;
        }
        let b0 = prim.attr_val("physics:body0").and_then(UsdValue::as_path).and_then(|p| self.resolve_body(p)).cloned();
        let b1 = prim.attr_val("physics:body1").and_then(UsdValue::as_path).and_then(|p| self.resolve_body(p)).cloned();
        if b0.is_none() && b1.is_none() {
            return;
        }

        // FixedToWorld (fixed joint anchored to world stage): mark the body fixed directly
        // instead of emitting a dangling fixed_joint with an unconnected port.
        if prim.type_name == "PhysicsFixedJoint" {
            if b0.is_none()
                && let Some(b1_ref) = &b1
            {
                self.proj.set(b1_ref.comp_id, "fixed", Value::Bool(true));
                return;
            }
            if b1.is_none()
                && let Some(b0_ref) = &b0
            {
                self.proj.set(b0_ref.comp_id, "fixed", Value::Bool(true));
                return;
            }
        }

        // When a body relationship is omitted, UsdPhysics anchors that side to the world stage frame.
        let (p0_z, q0_z, s0) = b0.as_ref().map_or(([0.0; 3], self.q_stage, [1.0; 3]), |b| (b.pos_z, b.quat_z, b.scale));
        let (p1_z, q1_z, s1) = b1.as_ref().map_or(([0.0; 3], self.q_stage, [1.0; 3]), |b| (b.pos_z, b.quat_z, b.scale));

        let lp0_opt = prim
            .attr_val("physics:localPos0")
            .and_then(UsdValue::as_vec3)
            .map(|v| [v[0] * s0[0] * self.unit_scale, v[1] * s0[1] * self.unit_scale, v[2] * s0[2] * self.unit_scale]);
        let lp1_opt = prim
            .attr_val("physics:localPos1")
            .and_then(UsdValue::as_vec3)
            .map(|v| [v[0] * s1[0] * self.unit_scale, v[1] * s1[1] * self.unit_scale, v[2] * s1[2] * self.unit_scale]);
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
        let q0_joint = qnorm(qmul(q0_z, lr0));
        let q1_joint = qnorm(qmul(q1_z, lr1));
        let q_joint_z = if lr0_opt.is_some() || b0.is_some() { q0_joint } else { q1_joint };
        let joint_axis = v3_unit(qrot(q_joint_z, ax_local), [0.0, 0.0, 1.0]);

        // Initial relative joint coordinates at t = 0:
        //   Revolute: signed twist angle q0 [rad] of frame1 relative to frame0 about ax_local
        //             (when the two joint frames' hinge axes coincide).
        //   Prismatic: signed offset d0 [m] of frame1 relative to frame0 along joint_axis.
        // OMP motors and joint limits measure relative to the assembled t = 0 pose, so setpoints
        // and limits authored in UsdPhysics absolute joint coordinates are shifted by q0 / d0.
        let q0 = if v3_dot(qrot(q0_joint, ax_local), qrot(q1_joint, ax_local)) > 0.999 {
            let q_rel = qnorm(qmul(qconj(q0_joint), q1_joint));
            wrap_pi(2.0 * v3_dot([q_rel[1], q_rel[2], q_rel[3]], ax_local).atan2(q_rel[0]))
        } else {
            0.0
        };
        let d0 = if (b0.is_none() && lp0_opt.is_none()) || (b1.is_none() && lp1_opt.is_none()) {
            0.0
        } else {
            v3_dot(v3_sub(p1_w, p0_w), joint_axis)
        };

        let b0_cid = b0.as_ref().map(|b| b.comp_id).unwrap_or_else(|| self.ensure_world_ground());
        let b1_cid = b1.as_ref().map(|b| b.comp_id).unwrap_or_else(|| self.ensure_world_ground());
        if b0_cid == b1_cid {
            return;
        }

        let canvas_pos = [140.0 + (self.joint_count as f32) * 180.0, 280.0];
        self.joint_count += 1;

        // Per OpenUSD UsdPhysics specification:
        //   physics:body0 = parent / reference body -> OMP `B` / `stator` / `guide`
        //   physics:body1 = child / moving body     -> OMP `A` / `rotor` / `slider`
        match prim.type_name.as_str() {
            "PhysicsRevoluteJoint" => {
                if let Some((mode, setpoint_raw)) = self.detect_drive(prim, "angular", true) {
                    let setpoint = if mode == "Angle" { wrap_pi(setpoint_raw - q0) } else { setpoint_raw };
                    let lims = if self.opts.drop_driven_limits {
                        None
                    } else {
                        self.finite_limits(prim, true, q0)
                            .filter(|&(lo, hi)| lo < -1e-4 && hi > 1e-4 && (hi - lo) < 359.0_f64.to_radians())
                    };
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
                    self.proj.connect((cid, "rotor"), (b1_cid, "frame"));
                    self.proj.connect((cid, "stator"), (b0_cid, "frame"));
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
                        self.proj.connect((lcid, "A"), (b1_cid, "frame"));
                        self.proj.connect((lcid, "B"), (b0_cid, "frame"));
                    }
                    return;
                }
                let cid = self.proj.add("revolute", canvas_pos);
                self.proj.rename(cid, &prim.name);
                self.proj.set(cid, "loc_mode", Value::Choice("Absolute".into()));
                self.proj.set(cid, "pos", Value::Vec3(joint_pos));
                self.proj.set(cid, "axis_mode", Value::Choice("Absolute".into()));
                self.proj.set(cid, "axis", Value::Vec3(joint_axis));
                self.apply_limits(prim, cid, true, q0);
                self.proj.connect((cid, "A"), (b1_cid, "frame"));
                self.proj.connect((cid, "B"), (b0_cid, "frame"));
            }
            "PhysicsPrismaticJoint" => {
                if let Some((mode, setpoint_raw)) = self.detect_drive(prim, "linear", false) {
                    let setpoint = if mode == "Position" { setpoint_raw - d0 } else { setpoint_raw };
                    let lims = if self.opts.drop_driven_limits {
                        None
                    } else {
                        self.finite_limits(prim, false, d0).filter(|&(lo, hi)| lo < -1e-4 && hi > 1e-4)
                    };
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
                    self.proj.connect((cid, "slider"), (b1_cid, "frame"));
                    self.proj.connect((cid, "guide"), (b0_cid, "frame"));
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
                        self.proj.connect((lcid, "A"), (b1_cid, "frame"));
                        self.proj.connect((lcid, "B"), (b0_cid, "frame"));
                    }
                    return;
                }
                let cid = self.proj.add("prismatic", canvas_pos);
                self.proj.rename(cid, &prim.name);
                self.proj.set(cid, "loc_mode", Value::Choice("Absolute".into()));
                self.proj.set(cid, "pos", Value::Vec3(joint_pos));
                self.proj.set(cid, "axis_mode", Value::Choice("Absolute".into()));
                self.proj.set(cid, "axis", Value::Vec3(joint_axis));
                self.apply_limits(prim, cid, false, d0);
                self.proj.connect((cid, "A"), (b1_cid, "frame"));
                self.proj.connect((cid, "B"), (b0_cid, "frame"));
            }
            "PhysicsSphericalJoint" => {
                let cid = self.proj.add("spherical", canvas_pos);
                self.proj.rename(cid, &prim.name);
                self.proj.set(cid, "loc_mode", Value::Choice("Absolute".into()));
                self.proj.set(cid, "pos", Value::Vec3(joint_pos));
                self.proj.connect((cid, "A"), (b1_cid, "frame"));
                self.proj.connect((cid, "B"), (b0_cid, "frame"));
            }
            "PhysicsFixedJoint" => {
                let cid = self.proj.add("fixed_joint", canvas_pos);
                self.proj.rename(cid, &prim.name);
                self.proj.set(cid, "loc_mode", Value::Choice("Absolute".into()));
                self.proj.set(cid, "pos", Value::Vec3(joint_pos));
                self.proj.connect((cid, "A"), (b1_cid, "frame"));
                self.proj.connect((cid, "B"), (b0_cid, "frame"));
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
                    proj.connect((cid, "A"), (b1_cid, "frame"));
                    proj.connect((cid, "B"), (b0_cid, "frame"));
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
                            self.proj.connect((cid, "A"), (b1_cid, "frame"));
                            self.proj.connect((cid, "B"), (b0_cid, "frame"));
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
                            self.proj.connect((cid, "A"), (b1_cid, "frame"));
                            self.proj.connect((cid, "B"), (b0_cid, "frame"));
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
                        self.proj.connect((cid, "A"), (b1_cid, "frame"));
                        self.proj.connect((cid, "B"), (b0_cid, "frame"));
                    }
                }
            }
            _ => {}
        }
    }

    fn finite_limits(&self, prim: &UsdPrim, is_angular: bool, offset: f64) -> Option<(f64, f64)> {
        let lo_raw = prim.attr_val("physics:lowerLimit").and_then(UsdValue::as_f64);
        let hi_raw = prim.attr_val("physics:upperLimit").and_then(UsdValue::as_f64);
        // PhysX / Isaac Sim uses ±FLT_MAX (~±3.4e38) or huge finite sentinels for unlimited joints.
        let max_sentinel = if is_angular { 1e6 } else { 1e9 };
        let lo_fin = lo_raw.filter(|v| v.is_finite() && v.abs() < max_sentinel);
        let hi_fin = hi_raw.filter(|v| v.is_finite() && v.abs() < max_sentinel);
        if lo_fin.is_none() && hi_fin.is_none() {
            return None;
        }
        let conv = |v: f64| if is_angular { v.to_radians() } else { v * self.unit_scale };
        let mut lo = lo_fin.map(|v| conv(v) - offset).unwrap_or(if is_angular { -std::f64::consts::TAU } else { -1e3 });
        let mut hi = hi_fin.map(|v| conv(v) - offset).unwrap_or(if is_angular { std::f64::consts::TAU } else { 1e3 });
        if is_angular && lo <= hi && (lo > 0.0 || hi < 0.0) {
            let tau = std::f64::consts::TAU;
            if lo - tau <= 0.0 && hi - tau >= 0.0 {
                lo -= tau;
                hi -= tau;
            } else if lo + tau <= 0.0 && hi + tau >= 0.0 {
                lo += tau;
                hi += tau;
            }
        }
        (lo <= hi).then_some((lo, hi))
    }

    fn apply_limits(&mut self, prim: &UsdPrim, cid: u32, is_angular: bool, offset: f64) {
        if let Some((lo, hi)) = self.finite_limits(prim, is_angular, offset) {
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
        let get = |name: &str| {
            prim.attr_val(&format!("{prefix}{name}")).and_then(UsdValue::as_f64).filter(|v| v.is_finite())
        };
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
            let v = prim.custom_data("omp:motorValue").and_then(UsdValue::as_f64).filter(|x| x.is_finite()).unwrap_or(max_f);
            if mode_s == "Torque" && is_angular {
                return Some(("Torque", v));
            }
            if mode_s == "Force" && !is_angular {
                return Some(("Force", v));
            }
        }
        // Ignore PhysX FLT_MAX (~3.4e38) sentinel for unlimited maxForce
        if max_f.is_finite() && max_f > 0.0 && max_f < 1e20 {
            let f_scale = if is_angular {
                self.mass_scale * self.unit_scale * self.unit_scale
            } else {
                self.mass_scale * self.unit_scale
            };
            return Some((if is_angular { "Torque" } else { "Force" }, max_f * f_scale));
        }
        None
    }
}

fn stage_has_physics_bodies(prims: &[UsdPrim]) -> bool {
    fn walk(prims: &[UsdPrim], depth: usize) -> bool {
        if depth >= MAX_PRIM_TREE_DEPTH {
            return false;
        }
        for p in prims {
            if !prim_is_active(p) {
                continue;
            }
            if p.has_api("PhysicsRigidBodyAPI") || p.has_api("PhysicsCollisionAPI") {
                return true;
            }
            if walk(&p.children, depth + 1) {
                return true;
            }
        }
        false
    }
    walk(prims, 0)
}

/// Converts a composed [`UsdStage`] into an OpenMultiPhysics [`Project`] with custom [`UsdImportOptions`].
pub fn stage_to_project_with_options(stage: &UsdStage, opts: &UsdImportOptions) -> Result<Project, String> {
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
    let mut shade_materials = HashMap::new();
    for p in &stage.prims {
        collect_materials(p, &stage.prims, &mut materials, &mut shade_materials, 0);
    }

    let visual_only = !stage_has_physics_bodies(&stage.prims);
    let q_stage = stage_to_zup_quat(&stage.up_axis);
    let mut ctx = ImportCtx {
        proj: &mut proj,
        opts,
        q_stage,
        unit_scale: stage.meters_per_unit,
        mass_scale: stage.kilograms_per_unit,
        materials,
        shade_materials,
        mat_id_map: HashMap::new(),
        bodies: HashMap::new(),
        used_body_names: HashSet::new(),
        pending_companions: Vec::new(),
        world_ground_id: None,
        body_count: 0,
        joint_count: 0,
        up_axis: stage.up_axis.clone(),
        visual_only,
    };

    for p in &stage.prims {
        ctx.walk_scene_and_bodies(p, mat4_id(), false, 0);
    }
    for p in &stage.prims {
        ctx.walk_joints(p, 0);
    }
    ctx.finalize_glass_companions();

    Ok(proj)
}

/// Converts a composed [`UsdStage`] into an OpenMultiPhysics [`Project`].
pub fn stage_to_project(stage: &UsdStage) -> Result<Project, String> {
    stage_to_project_with_options(stage, &UsdImportOptions::default())
}

/// Parses an ASCII `.usda` `UsdPhysics` string (resolving internal references) and converts it
/// into an OMP [`Project`].
pub fn import_usd_physics_str(usda: &str) -> Result<Project, String> {
    let raw = parse_usda(usda)?;
    let mut active = HashSet::new();
    let stage = compose_stage(raw, &LayerSource::None, &mut active, 0)?;
    stage_to_project(&stage)
}

/// Parses raw OpenUSD bytes (`.usda`, `.usdc`, or `.usdz`), composes `subLayers` and
/// `references` relative to `base_dir` (or inside a `.usdz` archive), and converts into a [`Project`].
pub fn import_usd_physics_bytes(bytes: &[u8], base_dir: Option<&Path>) -> Result<Project, String> {
    if is_zip_bytes(bytes) {
        return import_usdz_bytes(bytes);
    }
    let source = match base_dir {
        Some(d) => LayerSource::Disk(d.to_path_buf()),
        None => LayerSource::None,
    };
    let mut active = HashSet::new();
    let stage = load_and_compose_bytes(bytes, &source, &mut active, 0)?;
    stage_to_project(&stage)
}

/// Imports an OpenUSD scene from unpacked ZIP archive entries starting at `root_entry_name`
/// with custom [`UsdImportOptions`], resolving relative `subLayers` and `references` inside the
/// archive without cloning entry payloads, and returning both the built [`Project`] and [`UsdStage`].
pub fn import_usd_from_zip_entries_with_options(
    entries: &[ZipEntry],
    root_entry_name: &str,
    opts: &UsdImportOptions,
) -> Result<(Project, UsdStage), String> {
    let mut map: HashMap<String, &[u8]> = HashMap::with_capacity(entries.len());
    for e in entries {
        let norm = normalize_zip_path(&e.name);
        if !norm.is_empty() && !norm.ends_with('/') {
            map.insert(norm, e.data.as_slice());
        }
    }
    let norm_root = normalize_zip_path(root_entry_name);
    let root_bytes = map
        .get(&norm_root)
        .copied()
        .ok_or_else(|| format!("root USD entry '{root_entry_name}' not found in archive"))?;

    let mut active = HashSet::new();
    active.insert(format!("zip:{norm_root}"));
    let stage = if is_zip_bytes(root_bytes) {
        // Nested .usdz inside a zip asset pack
        load_and_compose_bytes(root_bytes, &LayerSource::None, &mut active, 0)?
    } else {
        let raw = parse_usd_bytes(root_bytes)?;
        let src = LayerSource::Zip { entries: &map, cur_dir: zip_parent_dir(&norm_root) };
        compose_stage(raw, &src, &mut active, 0)?
    };
    let proj = stage_to_project_with_options(&stage, opts)?;
    Ok((proj, stage))
}

/// Imports an OpenUSD scene from unpacked ZIP archive entries starting at `root_entry_name`,
/// resolving relative `subLayers` and `references` inside the archive, and returning both the
/// built [`Project`] and the composed [`UsdStage`] (so callers can inspect root metadata).
pub fn import_usd_from_zip_entries(entries: &[ZipEntry], root_entry_name: &str) -> Result<(Project, UsdStage), String> {
    import_usd_from_zip_entries_with_options(entries, root_entry_name, &UsdImportOptions::default())
}

/// Imports an in-memory OpenUSD asset pack ZIP (or `.usdz`) with custom [`UsdImportOptions`],
/// automatically selecting the shallowest root `.usda`/`.usdc`/`.usd`/`.usdz` entry.
pub fn import_usd_pack_bytes_with_options(
    bytes: &[u8],
    archive_name: Option<&str>,
    opts: &UsdImportOptions,
) -> Result<Project, String> {
    let entries = zipio::read_zip(bytes)?;
    let stem = archive_name.and_then(|n| Path::new(n).file_stem().and_then(|s| s.to_str()));
    let root_entry = select_pack_root_usd(&entries, stem)
        .ok_or_else(|| "USD pack archive contains no .usda, .usdc, .usd, or .usdz scene file".to_string())?;
    let (mut proj, _) = import_usd_from_zip_entries_with_options(&entries, &root_entry, opts)?;
    if proj.name == "untitled" || proj.name == "World" {
        if let Some(s) = stem.filter(|s| !s.trim().is_empty()) {
            proj.name = s.to_string();
        }
    }
    Ok(proj)
}

/// Imports an in-memory `.usdz` ZIP archive into an OMP [`Project`].
pub fn import_usdz_bytes(bytes: &[u8]) -> Result<Project, String> {
    let entries = zipio::read_zip(bytes)?;
    let root_name = find_usdz_root_entry(&entries)
        .ok_or_else(|| "USDZ archive contains no .usda, .usdc, or .usd root layer".to_string())?;
    let (proj, _) = import_usd_from_zip_entries(&entries, &root_name)?;
    Ok(proj)
}

/// Reads a `.usdz` archive from disk and converts it into an OMP [`Project`].
pub fn import_usdz_file(path: &Path) -> Result<Project, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut proj = import_usdz_bytes(&bytes)?;
    if proj.name == "untitled" || proj.name == "World" {
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            proj.name = stem.to_string();
        }
    }
    Ok(proj)
}

/// Reads an OpenUSD file (`.usda`, `.usdc`, or `.usdz`) from disk with custom [`UsdImportOptions`],
/// resolving relative sublayers and references, and converts it into an OMP [`Project`].
pub fn import_usd_physics_file_with_options(path: &Path, opts: &UsdImportOptions) -> Result<Project, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut proj = if is_zip_bytes(&bytes)
        || path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("usdz"))
    {
        let entries = zipio::read_zip(&bytes)?;
        let root_name = find_usdz_root_entry(&entries)
            .ok_or_else(|| "USDZ archive contains no .usda, .usdc, or .usd root layer".to_string())?;
        let (p, _) = import_usd_from_zip_entries_with_options(&entries, &root_name, opts)?;
        p
    } else {
        let base_dir = path.parent();
        let mut active = HashSet::new();
        if let Ok(canon) = path.canonicalize() {
            active.insert(format!("disk:{}", canon.display()));
        }
        let src = match base_dir {
            Some(d) => LayerSource::Disk(d.to_path_buf()),
            None => LayerSource::None,
        };
        let stage = load_and_compose_bytes(&bytes, &src, &mut active, 0)?;
        stage_to_project_with_options(&stage, opts)?
    };
    if proj.name == "untitled" || proj.name == "World" {
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            proj.name = stem.to_string();
        }
    }
    Ok(proj)
}

/// Reads an OpenUSD file (`.usda`, `.usdc`, or `.usdz`) from disk, resolving relative sublayers
/// and references, and converts it into an OMP [`Project`].
pub fn import_usd_physics_file(path: &Path) -> Result<Project, String> {
    import_usd_physics_file_with_options(path, &UsdImportOptions::default())
}

// --------------------------------------------------------------------------- Tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::eval::case_env;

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
        assert_v3_close(
            get_vec3(&proj, "PendulumBob", "angvel"),
            [0.0, -std::f64::consts::PI, 0.0],
            1e-5,
            "Bob angvel",
        );
        // Bound PhysicsMaterialAPI
        assert!(get_bool(&proj, "PendulumBob", "collide"));
        assert!((get_num(&proj, "PendulumBob", "friction") - 0.8).abs() < 1e-6);
        assert!((get_num(&proj, "PendulumBob", "restitution") - 0.4).abs() < 1e-6);
        // Capsule has 3 union features (cylinder + 2 endcap spheres)
        let bob = proj.components.iter().find(|c| c.name == "PendulumBob").unwrap();
        let bob_asset = proj.geometry(bob.geom.as_ref().unwrap().asset_id).unwrap();
        assert_eq!(bob_asset.features.len(), 3);

        // StaticRamp real UsdGeom::Mesh -> fixed body with embedded SurfaceImport GeometryAsset
        assert!(get_bool(&proj, "StaticRamp", "fixed"));
        let ramp = proj.components.iter().find(|c| c.name == "StaticRamp").unwrap();
        let ramp_asset = proj.geometry(ramp.geom.as_ref().unwrap().asset_id).unwrap();
        assert!(matches!(ramp_asset.features.first().map(|f| &f.shape), Some(GeomOp::SurfaceImport { .. })));
        let env = case_env(&proj.cases, 0);
        let outcome =
            crate::geom::eval::eval_asset_cached(ramp_asset, &env, Some(&proj.geometries)).expect("eval ramp mesh");
        assert_eq!(outcome.preview.tris.len(), 2, "2 triangles in StaticRamp Mesh");
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for v in &outcome.preview.verts {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
        assert_v3_close([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]], [2.0, 0.2, 2.0], 1e-5, "Mesh extents");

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

    #[test]
    fn sublayers_references_cycle_guard_pbr_and_usdz_import() {
        // Build an in-memory .usdz with a root layer referencing a sublayer + part layer + cycle back-ref
        let part_usda = r#"#usda 1.0
(
    defaultPrim = "Block"
    upAxis = "Z"
    metersPerUnit = 1
)
def Xform "Block" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{
    float physics:mass = 2.5
    def Mesh "Hull" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [
            0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4,
            2, 3, 7, 6, 0, 4, 7, 3, 1, 2, 6, 5
        ]
        point3f[] points = [
            (-0.1, -0.1, -0.1), (0.1, -0.1, -0.1), (0.1, 0.1, -0.1), (-0.1, 0.1, -0.1),
            (-0.1, -0.1,  0.1), (0.1, -0.1,  0.1), (0.1, 0.1,  0.1), (-0.1, 0.1,  0.1)
        ]
    }
}
"#;
        let mats_usda = r#"#usda 1.0
(
    upAxis = "Z"
    subLayers = [@./root.usda@]
)
def Scope "Looks"
{
    def Material "Copper"
    {
        token outputs:surface.connect = </Looks/Copper/Surface.outputs:surface>
        def Shader "Surface"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.9, 0.35, 0.15)
            float inputs:metallic = 0.92
            float inputs:roughness = 0.22
            float inputs:opacity = 1.0
        }
    }
}
"#;
        let root_usda = r#"#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Z"
    metersPerUnit = 1
    subLayers = [@./mats.usda@]
)
def Xform "World"
{
    def Xform "PartA" (
        prepend references = @./parts/block.usda@</Block>
    )
    {
        double3 xformOp:translate = (0.4, 0.0, 0.2)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </Looks/Copper>
    }
}
"#;
        let mut zw = zipio::ZipWriter::new();
        zw.add("root.usda", root_usda.as_bytes(), 0o644).unwrap();
        zw.add("mats.usda", mats_usda.as_bytes(), 0o644).unwrap();
        zw.add("parts/block.usda", part_usda.as_bytes(), 0o644).unwrap();
        let usdz_bytes = zw.finish().unwrap();

        let proj = import_usdz_bytes(&usdz_bytes).expect("import usdz with sublayers, refs, cycle, and PBR");
        let part = proj.components.iter().find(|c| c.name == "PartA").expect("PartA body");
        assert!((get_num(&proj, "PartA", "mass") - 2.5).abs() < 1e-6);
        assert_v3_close(get_vec3(&proj, "PartA", "pos"), [0.4, 0.0, 0.2], 1e-6, "PartA pos");

        // Verify PBR material from sublayer was created and bound
        let mat_id = part.material.as_deref().expect("Copper material bound");
        let mat = proj.materials.iter().find(|m| m.id == mat_id).expect("Copper MaterialDef");
        let app = mat.appearance.as_ref().expect("MaterialAppearance");
        assert!((app.metallic - 0.92).abs() < 1e-4);
        assert!((app.roughness - 0.22).abs() < 1e-4);
        assert!(app.color[0] > 230 && app.color[2] < 130, "expected warm copper sRGB, got {:?}", app.color);

        // Verify real quad mesh fan-triangulated to 12 triangles
        let asset = proj.geometry(part.geom.as_ref().unwrap().asset_id).unwrap();
        let env = case_env(&proj.cases, 0);
        let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&proj.geometries)).unwrap();
        assert_eq!(outcome.preview.tris.len(), 12);
    }

    #[test]
    fn fast_arrays_ial_look_geomsubset_unique_names_q0_d0_fixed_to_world_and_stl_cache() {
        let visual_usda = r#"#usda 1.0
(
    defaultPrim = "Machine"
    upAxis = "Z"
    metersPerUnit = 1
)
def Xform "Machine" {
    def Xform "ForkA" {
        double3 xformOp:translate = (0.2, 0.0, 0.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Xform "Wheel" {
            float3 xformOp:rotateXYZ = (0, -90, 0)
            double3 xformOp:translate = (0, 0, 0.1)
            double3 xformOp:translate:motion = (0, 0, 0)
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:translate:motion"]
            def Mesh "Geom" {
                int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
                int[] faceVertexIndices = [
                    0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4,
                    2, 3, 7, 6, 0, 4, 7, 3, 1, 2, 6, 5
                ]
                normal3f[] normals = [(0, 0, -1), (0, 0, -1), (0, 0, 1), (0, 0, 1)] (
                    interpolation = "faceVarying"
                )
                point3f[] points = [
                    (-0.05, -0.05, -0.05), (0.05, -0.05, -0.05), (0.05, 0.05, -0.05), (-0.05, 0.05, -0.05),
                    (-0.05, -0.05,  0.05), (0.05, -0.05,  0.05), (0.05, 0.05,  0.05), (-0.05, 0.05,  0.05)
                ]
                color3f[] primvars:displayColor = [(0.1, 0.2, 0.3), (0.1, 0.2, 0.3)] (
                    interpolation = "uniform"
                )
                float[] primvars:ial_wear = [0.5, 0.5, 0.5, 0.5]
                texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)]
                def GeomSubset "painted_blue" {
                    int[] indices = [0, 1, 2, 3, 4, 5]
                    rel material:binding = </Machine/Looks/powder_blue>
                }
            }
        }
    }
    def Xform "ForkB" {
        double3 xformOp:translate = (-0.2, 0.0, 0.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Xform "Wheel" {
            double3 xformOp:translate = (0, 0, -0.2)
            uniform token[] xformOpOrder = ["xformOp:translate"]
            def Mesh "Geom" {
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
                point3f[] points = [(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0)]
            }
        }
    }
    def Scope "Looks" {
        def Material "powder_blue" (
            customData = {
                dictionary ial_look = {
                    float3 bare = (0.3, 0.31, 0.33)
                    double bare_roughness = 0.32
                    double emissive = 0
                    float3 linear = (0.005, 0.08, 0.27)
                    double metallic = 0.15
                    double opacity = 1
                    double roughness = 0.42
                }
            }
        ) {
            token outputs:surface.connect = </Machine/Looks/powder_blue/Preview.outputs:surface>
            def Shader "Preview" {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </Machine/Looks/powder_blue/albedo.outputs:rgb>
                float inputs:metallic = 0.15
                float inputs:roughness.connect = </Machine/Looks/powder_blue/rough.outputs:r>
            }
        }
    }
}
"#;
        let root_usda = r#"#usda 1.0
(
    defaultPrim = "Machine"
    upAxis = "Z"
    metersPerUnit = 1
)
def Xform "Machine" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "SemanticsLabelsAPI:class"]
    customData = {
        string[] ial_linkages = ['{"driver": "A", "driven": "B"}']
    }
    prepend references = @./geometry/machine_visual.usda@
    prepend variantSets = "PhysX"
) {
    float physics:mass = 20.0
    point3f physics:centerOfMass = (0, 0, 0)
    def Scope "Physics" {
        def Scope "Joints" {
            def PhysicsFixedJoint "FixedToWorld" {
                rel physics:body1 = </Machine>
            }
            def PhysicsRevoluteJoint "UpperArm" (
                prepend apiSchemas = ["PhysicsDriveAPI:angular"]
            ) {
                rel physics:body0 = </Machine>
                rel physics:body1 = </Machine/ForkA/Wheel>
                point3f physics:localPos0 = (0.2, 0.0, 0.1)
                point3f physics:localPos1 = (0, 0, 0)
                uniform token physics:axis = "Y"
                float physics:lowerLimit = -360
                float physics:upperLimit = 360
                float drive:angular:physics:stiffness = 50.0
                float drive:angular:physics:targetPosition = -90
            }
            def PhysicsPrismaticJoint "Quill" (
                prepend apiSchemas = ["PhysicsDriveAPI:linear"]
            ) {
                rel physics:body0 = </Machine>
                rel physics:body1 = </Machine/ForkB/Wheel>
                point3f physics:localPos0 = (-0.2, 0.0, 0.0)
                point3f physics:localPos1 = (0, 0, 0)
                uniform token physics:axis = "Z"
                float physics:lowerLimit = -0.6
                float physics:upperLimit = 0.0
                float drive:linear:physics:stiffness = 500.0
                float drive:linear:physics:targetPosition = -0.2
            }
        }
    }
    over "ForkA" {
        over "Wheel" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
        ) {
            float physics:mass = 2.0
            point3f physics:centerOfMass = (0, 0, 0)
            over "Geom" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            ) {}
        }
    }
    over "ForkB" {
        over "Wheel" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
        ) {
            float physics:mass = 1.5
            point3f physics:centerOfMass = (0, 0, 0)
            over "Geom" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            ) {}
        }
    }
    variantSet "PhysX" = {
        "Disabled" {}
    }
}
"#;
        let mut zw = zipio::ZipWriter::new();
        // Put visual.usda BEFORE root.usda alphabetically to verify shallowest-depth root selection
        zw.add("machine_simready/geometry/machine_visual.usda", visual_usda.as_bytes(), 0o644).unwrap();
        zw.add("machine_simready/machine.usda", root_usda.as_bytes(), 0o644).unwrap();
        let zip_bytes = zw.finish().unwrap();

        let tmp_dir = std::env::temp_dir().join(format!("omp_usd_stl_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let opts = UsdImportOptions {
            mesh_cache_dir: Some(tmp_dir.clone()),
            default_collide: Some(false),
            drop_driven_limits: false,
        };
        let proj = import_usd_pack_bytes_with_options(&zip_bytes, Some("machine_simready.zip"), &opts)
            .expect("import fabkit-like zip");

        // FixedToWorld sets Machine.fixed = true directly with no dangling fixed_joint
        assert!(get_bool(&proj, "Machine", "fixed"));
        assert!(!proj.components.iter().any(|c| c.name == "FixedToWorld"));

        // Unique body names: first Wheel keeps "Wheel", second becomes "ForkB_Wheel"
        let w1 = proj.components.iter().find(|c| c.name == "Wheel").expect("Wheel");
        let w2 = proj.components.iter().find(|c| c.name == "ForkB_Wheel").expect("ForkB_Wheel");
        assert!(!get_bool(&proj, "Wheel", "collide"));
        assert!(!get_bool(&proj, "ForkB_Wheel", "collide"));

        // PBR material extracted from ial_look via GeomSubset binding
        let mid = w1.material.as_deref().expect("powder_blue bound via GeomSubset");
        let mat = proj.materials.iter().find(|m| m.id == mid).expect("MaterialDef");
        let app = mat.appearance.as_ref().expect("MaterialAppearance");
        assert!((app.metallic - 0.15).abs() < 1e-4);
        assert!((app.roughness - 0.42).abs() < 1e-4);
        assert!(app.color[2] > app.color[0] + 80, "expected blue sRGB, got {:?}", app.color);

        // Cached binary STL written to disk and referenced by path (not embedded base64)
        let w1_asset = proj.geometry(w1.geom.as_ref().unwrap().asset_id).unwrap();
        let GeomOp::SurfaceImport { src } = &w1_asset.features[0].shape else {
            panic!("expected SurfaceImport");
        };
        assert!(src.embedded_b64.is_none());
        assert!(Path::new(&src.path).is_file());
        let stl_bytes = std::fs::read(&src.path).unwrap();
        assert_eq!(stl_bytes.len(), 84 + 12 * 50);

        // In-memory cube inertia: m=2 kg, side=0.1 m -> I = m * s^2 / 6 = 0.003333...
        let inertia = get_vec3(&proj, "Wheel", "inertia");
        assert!((inertia[0] - 2.0 * 0.01 / 6.0).abs() < 1e-5, "got {inertia:?}");
        let _ = w2;

        // UpperArm starts at -90 deg and targetPosition = -90 deg -> target_delta = 0; continuous [-360,360] -> no _Limits
        let ua = proj.components.iter().find(|c| c.name == "UpperArm").expect("UpperArm");
        if let Some(Value::Func(f)) = ua.params.get("fn") {
            assert!(f.eval(0.0).abs() < 1e-5, "expected 0 target_delta, got {}", f.eval(0.0));
        } else {
            panic!("missing UpperArm.fn");
        }
        assert!(!proj.components.iter().any(|c| c.name == "UpperArm_Limits"));

        // Quill starts at d0 = -0.2 m, targetPosition = -0.2 m -> target_delta = 0; shifted limits [-0.4, +0.2] strictly contain 0
        let quill = proj.components.iter().find(|c| c.name == "Quill").expect("Quill");
        if let Some(Value::Func(f)) = quill.params.get("fn") {
            assert!(f.eval(0.0).abs() < 1e-5, "expected 0 target_delta, got {}", f.eval(0.0));
        } else {
            panic!("missing Quill.fn");
        }
        assert_eq!(get_choice(&proj, "Quill", "guide"), "Free");
        assert!((get_num(&proj, "Quill_Limits", "lim_min") - (-0.4)).abs() < 1e-5);
        assert!((get_num(&proj, "Quill_Limits", "lim_max") - 0.2).abs() < 1e-5);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn multi_material_mesh_partitions_opaque_and_transparent_companions() {
        let usda = r#"#usda 1.0
(
    defaultPrim = "Cell"
    upAxis = "Z"
    metersPerUnit = 1
)
def Xform "Cell" {
    def Xform "BaseFrame" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    ) {
        float physics:mass = 250.0
        # Small polycarbonate guard mesh listed FIRST before the large steel frame mesh
        def Mesh "GuardMesh" {
            int[] faceVertexCounts = [4]
            int[] faceVertexIndices = [0, 1, 2, 3]
            point3f[] points = [(0, 0, 0), (0.4, 0, 0), (0.4, 0, 0.4), (0, 0, 0.4)]
            rel material:binding = </Cell/Looks/ial_clear_pc>
        }
        def Mesh "SteelFrame" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        ) {
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = [
                0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4,
                2, 3, 7, 6, 0, 4, 7, 3, 1, 2, 6, 5
            ]
            point3f[] points = [
                (-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0),
                (-0.5, -0.5, 1.0), (0.5, -0.5, 1.0), (0.5, 0.5, 1.0), (-0.5, 0.5, 1.0)
            ]
            rel material:binding = </Cell/Looks/steel_frame>
        }
    }
    def Xform "SlidingDoor" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    ) {
        double3 xformOp:translate = (0.0, -0.55, 0.5)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        float physics:mass = 18.0
        def Mesh "DoorMesh" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        ) {
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = [
                0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4,
                2, 3, 7, 6, 0, 4, 7, 3, 1, 2, 6, 5
            ]
            point3f[] points = [
                (-0.3, -0.02, -0.4), (0.3, -0.02, -0.4), (0.3, 0.02, -0.4), (-0.3, 0.02, -0.4),
                (-0.3, -0.02,  0.4), (0.3, -0.02,  0.4), (0.3, 0.02,  0.4), (-0.3, 0.02,  0.4)
            ]
            def GeomSubset "frame_metal" {
                uniform token elementType = "face"
                int[] indices = [0, 1, 2, 3]
                rel material:binding = </Cell/Looks/steel_frame>
            }
            def GeomSubset "window_pc" {
                uniform token elementType = "face"
                int[] indices = [4, 5]
                rel material:binding = </Cell/Looks/vmc_polycarbonate>
            }
        }
    }
    def PhysicsFixedJoint "FixedToWorld" {
        rel physics:body1 = </Cell/BaseFrame>
    }
    def PhysicsPrismaticJoint "DoorSlide" {
        rel physics:body0 = </Cell/BaseFrame>
        rel physics:body1 = </Cell/SlidingDoor>
        uniform token physics:axis = "X"
    }
    def Scope "Looks" {
        def Material "steel_frame" (
            customData = {
                dictionary ial_look = {
                    float3 linear = (0.25, 0.28, 0.32)
                    double metallic = 0.75
                    double opacity = 1.0
                    double roughness = 0.38
                }
            }
        ) {}
        def Material "ial_clear_pc" (
            customData = {
                dictionary ial_look = {
                    string kind = "glass"
                    float3 linear = (0.87, 0.91, 0.93)
                    double metallic = 0.0
                    double opacity = 0.05
                    double roughness = 0.08
                }
            }
        ) {}
        def Material "vmc_polycarbonate" (
            customData = {
                dictionary ial_look = {
                    string kind = "pvc"
                    float3 linear = (0.60, 0.71, 0.75)
                    double metallic = 0.0
                    double opacity = 0.12
                    double roughness = 0.10
                }
            }
        ) {}
    }
}
"#;
        let proj = import_usd_physics_str(usda).expect("import multi-material scene");

        // BaseFrame stays opaque steel (not hijacked by first ial_clear_pc mesh)
        let base = proj.components.iter().find(|c| c.name == "BaseFrame").expect("BaseFrame");
        assert!(get_bool(&proj, "BaseFrame", "fixed"));
        let base_mat_id = base.material.as_deref().expect("BaseFrame material");
        let base_mat = proj.materials.iter().find(|m| m.id == base_mat_id).unwrap();
        let base_app = base_mat.appearance.as_ref().unwrap();
        assert!((base_app.opacity - 1.0).abs() < 1e-4, "BaseFrame must remain opaque");
        assert!(base_app.metallic > 0.5);

        // BaseFrame_Glass companion is fixed, non-colliding, and clamped polycarbonate
        let base_glass = proj.components.iter().find(|c| c.name == "BaseFrame_Glass").expect("BaseFrame_Glass");
        assert!(get_bool(&proj, "BaseFrame_Glass", "fixed"));
        assert!(!get_bool(&proj, "BaseFrame_Glass", "collide"));
        let bg_mat = proj.materials.iter().find(|m| Some(m.id.as_str()) == base_glass.material.as_deref()).unwrap();
        let bg_app = bg_mat.appearance.as_ref().unwrap();
        assert!((0.22..=0.35).contains(&bg_app.opacity), "opacity={}", bg_app.opacity);
        assert!((bg_app.transmission - 0.85).abs() < 1e-4);
        assert!((bg_app.ior - 1.585).abs() < 1e-4);

        // SlidingDoor stays opaque steel (8 triangles), SlidingDoor_Glass (4 triangles) is welded & non-fixed
        let door = proj.components.iter().find(|c| c.name == "SlidingDoor").expect("SlidingDoor");
        assert!(!get_bool(&proj, "SlidingDoor", "fixed"));
        let door_glass = proj.components.iter().find(|c| c.name == "SlidingDoor_Glass").expect("SlidingDoor_Glass");
        assert!(!get_bool(&proj, "SlidingDoor_Glass", "fixed"));
        assert!(!get_bool(&proj, "SlidingDoor_Glass", "collide"));
        let weld = proj.components.iter().find(|c| c.name == "SlidingDoor_Glass_Weld").expect("SlidingDoor_Glass_Weld");
        assert_eq!(weld.kind, "fixed_joint");
        assert!(proj.connections.iter().any(|cn| (cn.a.comp == weld.id && cn.b.comp == door_glass.id)
            || (cn.b.comp == weld.id && cn.a.comp == door_glass.id)));
        assert!(
            proj.connections
                .iter()
                .any(|cn| (cn.a.comp == weld.id && cn.b.comp == door.id)
                    || (cn.b.comp == weld.id && cn.a.comp == door.id))
        );
    }

    #[test]
    fn geom_primitives_cone_plane_curves_points_and_extent_fallback() {
        let usda = r#"#usda 1.0
(
    upAxis = "Z"
    metersPerUnit = 1.0
)

def Xform "World"
{
    def Cone "NozzleCone" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
    )
    {
        double radius = 0.15
        double height = 0.40
        uniform token axis = "Z"
    }

    def Plane "WorkDeck" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double width = 1.20
        double length = 0.80
        uniform token axis = "Z"
    }

    def BasisCurves "CableRun" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        int[] curveVertexCounts = [3]
        point3f[] points = [(0.0, 0.0, 0.0), (0.3, 0.0, 0.0), (0.3, 0.3, 0.2)]
        float[] widths = [0.04]
    }

    def Points "SensorDots" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        point3f[] points = [(0.0, 0.0, 0.0), (0.2, 0.0, 0.0)]
        float[] widths = [0.06, 0.06]
    }

    def Mesh "DegenerateMesh" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        float3[] extent = [(-0.4, -0.2, -0.1), (0.4, 0.2, 0.1)]
        point3f[] points = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
    }

    def Xform "MissingPayloadBody" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
        prepend payload = @./nonexistent_offline_part.usdc@
    )
    {
        float3[] extent = [(-0.5, -0.3, 0.0), (0.5, 0.3, 0.6)]
    }
}
"#;
        let proj = import_usd_physics_str(usda).expect("import extended UsdGeom primitives");
        let env = crate::geom::eval::empty_env();

        let eval_bbox = |name: &str| -> ([f64; 3], [f64; 3], usize) {
            let comp = proj
                .components
                .iter()
                .find(|c| c.name == name)
                .unwrap_or_else(|| panic!("missing imported component '{name}'"));
            let aid = comp.geom.as_ref().unwrap_or_else(|| panic!("component '{name}' missing geometry")).asset_id;
            let asset = proj.geometry(aid).expect("geometry asset");
            let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&proj.geometries))
                .unwrap_or_else(|e| panic!("eval_asset('{name}') failed: {e}"));
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for v in &outcome.preview.verts {
                for k in 0..3 {
                    lo[k] = lo[k].min(v[k]);
                    hi[k] = hi[k].max(v[k]);
                }
            }
            (lo, hi, outcome.preview.tris.len())
        };

        // 1. Cone (r=0.15, h=0.40 along Z)
        let (lo, hi, tris) = eval_bbox("NozzleCone");
        assert!(tris > 0);
        assert_v3_close([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]], [0.30, 0.30, 0.40], 0.02, "Cone bbox");

        // 2. Plane (1.20 x 0.80 thin Z-normal slab)
        let (lo, hi, _) = eval_bbox("WorkDeck");
        assert_v3_close([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]], [1.20, 0.80, 0.004], 1e-3, "Plane bbox");

        // 3. BasisCurves swept tube
        let (lo, hi, tris) = eval_bbox("CableRun");
        assert!(tris >= 32, "BasisCurves tube must emit swept triangles, got {tris}");
        assert!(hi[0] - lo[0] > 0.25 && hi[1] - lo[1] > 0.25 && hi[2] - lo[2] > 0.15);

        // 4. Points instanced spheres
        let (lo, hi, tris) = eval_bbox("SensorDots");
        assert!(tris >= 16, "Points must emit instanced sphere triangles, got {tris}");
        assert!(hi[0] - lo[0] > 0.22);

        // 5. Degenerate Mesh falls back to authored `extent` [0.8, 0.4, 0.2] instead of 0.1 m cube
        let (lo, hi, _) = eval_bbox("DegenerateMesh");
        assert_v3_close(
            [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]],
            [0.80, 0.40, 0.20],
            1e-4,
            "DegenerateMesh extent",
        );

        // 6. Unresolved payload rigid body synthesizes authored `extent` [1.0, 0.6, 0.6] proxy box
        let (lo, hi, _) = eval_bbox("MissingPayloadBody");
        assert_v3_close(
            [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]],
            [1.00, 0.60, 0.60],
            1e-4,
            "MissingPayloadBody extent",
        );
        assert_v3_close(
            [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])],
            [0.0, 0.0, 0.30],
            1e-4,
            "MissingPayloadBody center",
        );
    }

    #[test]
    fn isaac_sim_flt_max_sentinels_mutual_ref_cycle_inactive_and_guide_collision_mesh() {
        let usda = r#"#usda 1.0
(
    defaultPrim = "h1"
    upAxis = "Z"
    metersPerUnit = 1
)
def Xform "h1" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
) {
    def Xform "pelvis" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    ) {
        float physics:mass = 5.39
        float3 physics:diagonalInertia = (0.049, 0.047, 0.009)
        def Xform "visuals" {
            def Mesh "pelvis_vis" {
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
                point3f[] points = [(0, 0, 0), (0.2, 0, 0), (0, 0.2, 0)]
            }
        }
        def Xform "collisions" {
            token purpose = "guide"
            def Mesh "pelvis_col" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            ) {
                int[] faceVertexCounts = [3, 3]
                int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
                point3f[] points = [(0, 0, 0), (0.2, 0, 0), (0.2, 0.2, 0), (0, 0.2, 0)]
            }
        }
    }

    def Xform "left_hip_yaw_link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    ) {
        double3 xformOp:translate = (0, 0.0875, -0.1742)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        float physics:mass = 2.244
        float3 physics:diagonalInertia = (0.0029, 0.0024, 0.0014)
    }

    # Deactivated prim must be skipped completely
    def Xform "InactiveSensor" (
        active = false
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    ) {
        float physics:mass = 1.0
    }

    # Mutual internal reference cycle A <-> B must not explode exponentially
    def Xform "CycleA" (
        prepend references = </h1/CycleB>
    ) {}
    def Xform "CycleB" (
        prepend references = </h1/CycleA>
    ) {}

    # Revolute joint with PhysX FLT_MAX sentinels (previously infinite-looped in wrap_pi!)
    def PhysicsRevoluteJoint "left_hip_yaw_joint" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    ) {
        rel physics:body0 = </h1/pelvis>
        rel physics:body1 = </h1/left_hip_yaw_link>
        uniform token physics:axis = "Z"
        float physics:lowerLimit = -3.4028235e38
        float physics:upperLimit = 3.4028235e38
        float drive:angular:physics:stiffness = 200.0
        float drive:angular:physics:damping = 5.0
        float drive:angular:physics:maxForce = 3.4028235e38
        float drive:angular:physics:targetPosition = 3.4028235e38
    }

    # Self-joint (body0 == body1) must be ignored
    def PhysicsFixedJoint "SelfWeld" {
        rel physics:body0 = </h1/pelvis>
        rel physics:body1 = </h1/pelvis/collisions/pelvis_col>
    }
}
"#;
        let proj = import_usd_physics_str(usda).expect("import H1-like Isaac Sim stage");
        assert!(!proj.components.iter().any(|c| c.name == "InactiveSensor"));
        assert!(!proj.components.iter().any(|c| c.name == "SelfWeld"));
        // pelvis keeps collide = true from collisions/pelvis_col while keeping only visible 1-tri visual mesh
        assert!(get_bool(&proj, "pelvis", "collide"));
        let pelvis = proj.components.iter().find(|c| c.name == "pelvis").unwrap();
        let asset = proj.geometry(pelvis.geom.as_ref().unwrap().asset_id).unwrap();
        let outcome = crate::geom::eval::eval_asset_cached(asset, &crate::geom::eval::empty_env(), Some(&proj.geometries))
            .expect("eval pelvis mesh");
        assert_eq!(outcome.preview.tris.len(), 1, "guide collision mesh must not duplicate visual triangles");
        // FLT_MAX limits must be treated as unbounded (no _Limits companion)
        assert!(proj.components.iter().any(|c| c.name == "left_hip_yaw_joint"));
        assert!(!proj.components.iter().any(|c| c.name == "left_hip_yaw_joint_Limits"));
    }
}
