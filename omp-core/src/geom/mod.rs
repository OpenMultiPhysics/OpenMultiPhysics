//! Unified 1D / 2D / 3D parametric geometry representation (`GeometryAsset`), CAD/fallback
//! evaluation, conforming single- and multi-region meshing, conversions from legacy `FePart` /
//! `Geom2D`, and model interface synchronization.

pub mod asset_kit;
pub mod cad_bridge;
pub mod convert;
pub mod dfm;
pub mod eval;
pub use eval::{cad_scripts_allowed, set_allow_cad_scripts};
pub mod export_implicit;
pub mod fabkit;
pub mod implicit;
pub mod kit;
pub mod mesh;
pub mod solidcraft_bridge;
pub mod sync;
pub mod watch;

/// Closed 4-digit NACA airfoil contour (chord `c`, quarter chord at origin), ordered from the
/// trailing edge over the upper surface to the leading edge and back along the lower surface.
pub fn naca4(code: &str, c: f64, n: usize) -> Result<Vec<[f64; 2]>, String> {
    let d: Vec<u32> = code.trim().chars().filter_map(|ch| ch.to_digit(10)).collect();
    if d.len() != 4 {
        return Err(format!("'{code}' is not a NACA 4-digit code"));
    }
    let (mc, pc, t) = (d[0] as f64 / 100.0, d[1] as f64 / 10.0, (d[2] * 10 + d[3]) as f64 / 100.0);
    if t <= 0.0 {
        return Err("the NACA thickness must be positive".into());
    }
    let n = n.max(8);
    let pt = |x: f64, upper: bool| -> [f64; 2] {
        // closed trailing edge
        let yt = 5.0 * t * (0.2969 * x.sqrt() - 0.1260 * x - 0.3516 * x * x + 0.2843 * x.powi(3) - 0.1036 * x.powi(4));
        let (yc, dy) = if mc == 0.0 || pc == 0.0 {
            (0.0, 0.0)
        } else if x < pc {
            (mc / (pc * pc) * (2.0 * pc * x - x * x), 2.0 * mc / (pc * pc) * (pc - x))
        } else {
            (
                mc / ((1.0 - pc) * (1.0 - pc)) * (1.0 - 2.0 * pc + 2.0 * pc * x - x * x),
                2.0 * mc / ((1.0 - pc) * (1.0 - pc)) * (pc - x),
            )
        };
        let th = dy.atan();
        let s = if upper { 1.0 } else { -1.0 };
        [c * (x - s * yt * th.sin() - 0.25), c * (yc + s * yt * th.cos())]
    };
    let xs: Vec<f64> = (0..=n).map(|i| 0.5 * (1.0 - (std::f64::consts::PI * i as f64 / n as f64).cos())).collect();
    let mut v: Vec<[f64; 2]> = xs.iter().rev().map(|x| pt(*x, true)).collect();
    v.extend(xs.iter().skip(1).take(n - 1).map(|x| pt(*x, false)));
    Ok(v)
}

use crate::chrono::cad::CadMassProps;
use crate::expr::{self, Check};
use crate::fe::{BoolOp, ElemShape, PartDim, Plane, select::DEFAULT_CREASE_ANGLE};
use crate::geom2d::Seg;
use crate::library::{Domain, InterfaceDef, Side};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Parameter environment mapping parameter names to `(value, unit_text)`.
pub type ParamEnv = BTreeMap<String, (f64, String)>;

/// Read-only conversion from either [`ParamEnv`] (`BTreeMap`) or `HashMap<String, (f64, String)>`.
pub trait ParamEnvLike {
    fn to_param_env(&self) -> std::borrow::Cow<'_, ParamEnv>;
}

impl ParamEnvLike for ParamEnv {
    fn to_param_env(&self) -> std::borrow::Cow<'_, ParamEnv> {
        std::borrow::Cow::Borrowed(self)
    }
}

impl ParamEnvLike for std::collections::HashMap<String, (f64, String)> {
    fn to_param_env(&self) -> std::borrow::Cow<'_, ParamEnv> {
        std::borrow::Cow::Owned(self.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
    }
}

/// Spatial dimension of a [`GeometryAsset`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GeomDim {
    /// 1D curves / polylines / beams / pipes (`PartDim::Line`).
    D1,
    /// 2D planar profiles and shells (`PartDim::Shell` / `Geom2D`).
    D2,
    /// 3D solids (`PartDim::Solid`).
    #[default]
    D3,
}

impl GeomDim {
    pub fn to_part_dim(self) -> PartDim {
        match self {
            GeomDim::D1 => PartDim::Line,
            GeomDim::D2 => PartDim::Shell,
            GeomDim::D3 => PartDim::Solid,
        }
    }

    pub fn from_part_dim(dim: PartDim) -> Self {
        match dim {
            PartDim::Line => GeomDim::D1,
            PartDim::Shell => GeomDim::D2,
            PartDim::Solid => GeomDim::D3,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            GeomDim::D1 => "1D Curve",
            GeomDim::D2 => "2D Sketch / Shell",
            GeomDim::D3 => "3D Solid",
        }
    }
}

/// Parametric scalar: either a fixed floating-point value or an expression string evaluated via
/// [`crate::expr`] against the active case-setup parameter table.
#[derive(Clone, Debug, PartialEq)]
pub enum ParamNum {
    Num(f64),
    Expr(String),
}

impl Serialize for ParamNum {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            ParamNum::Num(v) => {
                if !v.is_finite() {
                    return Err(serde::ser::Error::custom("non-finite geometry parameter value"));
                }
                serializer.serialize_f64(*v)
            }
            ParamNum::Expr(s) => serializer.serialize_str(s),
        }
    }
}

impl<'de> Deserialize<'de> for ParamNum {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ParamNumVisitor;
        impl<'de> serde::de::Visitor<'de> for ParamNumVisitor {
            type Value = ParamNum;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a finite number or expression string")
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(ParamNum::Num(v as f64))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(ParamNum::Num(v as f64))
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
                if !v.is_finite() {
                    return Err(E::custom("non-finite geometry parameter value"));
                }
                Ok(ParamNum::Num(v))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(ParamNum::Expr(v.to_string()))
            }
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(ParamNum::Expr(v))
            }
        }
        deserializer.deserialize_any(ParamNumVisitor)
    }
}

impl Default for ParamNum {
    fn default() -> Self {
        ParamNum::Num(0.0)
    }
}

impl From<f64> for ParamNum {
    fn from(v: f64) -> Self {
        ParamNum::Num(v)
    }
}

impl From<&str> for ParamNum {
    fn from(s: &str) -> Self {
        if let Ok(v) = s.trim().parse::<f64>()
            && v.is_finite()
        {
            ParamNum::Num(v)
        } else {
            ParamNum::Expr(s.to_string())
        }
    }
}

impl From<String> for ParamNum {
    fn from(s: String) -> Self {
        ParamNum::from(s.as_str())
    }
}

impl ParamNum {
    pub fn num(v: f64) -> Self {
        ParamNum::Num(v)
    }

    pub fn expr(s: impl Into<String>) -> Self {
        ParamNum::Expr(s.into())
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            ParamNum::Num(v) => Some(*v),
            ParamNum::Expr(s) => s.trim().parse::<f64>().ok().filter(|v| v.is_finite()),
        }
    }

    /// Evaluates this scalar in SI / default units (`""` target unit) against `env`.
    pub fn eval(&self, env: &ParamEnv) -> Result<f64, String> {
        self.eval_unit(env, "")
    }

    fn has_explicit_unit_token(text: &str) -> bool {
        text.contains('[') && expr::parse(text.trim()).ok().is_some_and(|n| expr::has_units(&n))
    }

    fn node_has_trig_call(node: &expr::Node) -> bool {
        match node {
            expr::Node::Neg(a) | expr::Node::Unit(a, _, _) => Self::node_has_trig_call(a),
            expr::Node::Bin(_, a, b) => Self::node_has_trig_call(a) || Self::node_has_trig_call(b),
            expr::Node::Call(name, args) => {
                matches!(name.as_str(), "sin" | "cos" | "tan" | "sinh" | "cosh" | "tanh")
                    || args.iter().any(Self::node_has_trig_call)
            }
            _ => false,
        }
    }

    fn has_trig_call(text: &str) -> bool {
        expr::parse(text.trim()).ok().is_some_and(|n| Self::node_has_trig_call(&n))
    }

    fn lookup_converted<'a>(
        env: &'a ParamEnv,
        preconvert: bool,
        allow_deg_preconvert: bool,
    ) -> impl Fn(&str) -> Option<(f64, String)> + 'a {
        move |name: &str| {
            env.get(name).map(|(v, u)| {
                if !preconvert {
                    return (*v, u.clone());
                }
                let ut = u.trim();
                if ut.is_empty() {
                    return (*v, String::new());
                }
                if allow_deg_preconvert && let Some(deg_v) = crate::units::convert(*v, ut, "deg") {
                    return (deg_v, "deg".to_string());
                }
                if let Ok(uv) = crate::units::parse_unit(ut) {
                    return (v * uv.factor + uv.offset, u.clone());
                }
                (*v, u.clone())
            })
        }
    }

    /// Evaluates this scalar into target `unit` (e.g. `"m"`, `"deg"`) against `env`.
    /// When `Expr(text)` contains no explicit `[unit]` token, recognized parameter units in `env`
    /// are pre-converted to SI (or `"deg"` when target is `"deg"`, variable is angular, and the
    /// expression has no forward trig call) so plain parameter references like `radius = "R"`
    /// with `R = 5 [mm]` evaluate to `0.005` m while `45 * sin(theta)` receives SI radians.
    pub fn eval_unit(&self, env: &ParamEnv, unit: &str) -> Result<f64, String> {
        match self {
            ParamNum::Num(v) => {
                if v.is_finite() {
                    Ok(*v)
                } else {
                    Err("non-finite geometry parameter value".into())
                }
            }
            ParamNum::Expr(text) => {
                let preconvert = !Self::has_explicit_unit_token(text);
                let allow_deg_preconvert = preconvert && unit.trim() == "deg" && !Self::has_trig_call(text);
                let lk = Self::lookup_converted(env, preconvert, allow_deg_preconvert);
                expr::eval(text, &lk, unit)
            }
        }
    }

    /// Validates syntax, parameter resolution, and dimensional consistency via [`crate::expr::check`].
    pub fn check(&self, env: &ParamEnv, unit: &str) -> Check {
        match self {
            ParamNum::Num(v) => {
                let lk = |name: &str| env.get(name).map(|(val, u)| (*val, u.clone()));
                expr::check(&crate::model::fmt_num(*v), &lk, unit)
            }
            ParamNum::Expr(text) => {
                let preconvert = !Self::has_explicit_unit_token(text);
                let allow_deg_preconvert = preconvert && unit.trim() == "deg" && !Self::has_trig_call(text);
                let lk = Self::lookup_converted(env, preconvert, allow_deg_preconvert);
                expr::check(text, &lk, unit)
            }
        }
    }

    /// Returns a warning if `self` is a `"deg"` expression calling `atan2`/`asin`/`acos`/`atan`
    /// without an explicit unit conversion (`[rad]` or `* 180 / pi`).
    pub fn inverse_trig_deg_warning(&self, unit: &str) -> Option<String> {
        if unit.trim() != "deg" {
            return None;
        }
        let ParamNum::Expr(text) = self else {
            return None;
        };
        if Self::has_explicit_unit_token(text) || text.contains("180") {
            return None;
        }
        let node = expr::parse(text.trim()).ok()?;
        fn find_inv_trig(n: &expr::Node) -> Option<&'static str> {
            match n {
                expr::Node::Call(f, args) => {
                    match f.as_str() {
                        "atan2" => return Some("atan2"),
                        "asin" => return Some("asin"),
                        "acos" => return Some("acos"),
                        "atan" => return Some("atan"),
                        _ => {}
                    }
                    args.iter().find_map(find_inv_trig)
                }
                expr::Node::Neg(a) | expr::Node::Unit(a, ..) => find_inv_trig(a),
                expr::Node::Bin(_, a, b) => find_inv_trig(a).or_else(|| find_inv_trig(b)),
                _ => None,
            }
        }
        find_inv_trig(&node).map(|fn_name| {
            format!("'{text}' uses {fn_name}() which returns radians in a degree field; append [rad] or convert (* 180 / pi)")
        })
    }

    /// Case-setup parameter names referenced by this scalar expression.
    pub fn param_names(&self) -> Vec<String> {
        match self {
            ParamNum::Num(_) => Vec::new(),
            ParamNum::Expr(text) => expr::names(text),
        }
    }
}

pub type ParamV2 = [ParamNum; 2];
pub type ParamV3 = [ParamNum; 3];

pub fn v2_num(p: [f64; 2]) -> ParamV2 {
    [ParamNum::Num(p[0]), ParamNum::Num(p[1])]
}

pub fn v3_num(p: [f64; 3]) -> ParamV3 {
    [ParamNum::Num(p[0]), ParamNum::Num(p[1]), ParamNum::Num(p[2])]
}

pub fn eval_v2(p: &ParamV2, env: &ParamEnv, unit: &str) -> Result<[f64; 2], String> {
    Ok([p[0].eval_unit(env, unit)?, p[1].eval_unit(env, unit)?])
}

pub fn eval_v3(p: &ParamV3, env: &ParamEnv, unit: &str) -> Result<[f64; 3], String> {
    Ok([p[0].eval_unit(env, unit)?, p[1].eval_unit(env, unit)?, p[2].eval_unit(env, unit)?])
}

fn default_one() -> f64 {
    1.0
}

fn default_true() -> bool {
    true
}

fn default_crease() -> f64 {
    DEFAULT_CREASE_ANGLE
}

fn default_zero_param() -> ParamNum {
    ParamNum::Num(0.0)
}

fn default_one_param() -> ParamNum {
    ParamNum::Num(1.0)
}

fn default_airfoil_samples() -> usize {
    80
}

fn default_spline_samples() -> usize {
    48
}

fn default_gear_kind() -> String {
    "External".to_string()
}

fn default_tooth_form() -> String {
    "Spur".to_string()
}

fn default_gear_teeth() -> u32 {
    20
}

fn default_gear_mate_teeth() -> u32 {
    40
}

fn default_gear_module() -> ParamNum {
    ParamNum::Num(0.005)
}

fn default_gear_pressure_deg() -> ParamNum {
    ParamNum::Num(20.0)
}

fn default_gear_shaft_angle_deg() -> ParamNum {
    ParamNum::Num(90.0)
}

fn default_gear_face_width() -> ParamNum {
    ParamNum::Num(0.020)
}

fn default_gear_hf_star() -> ParamNum {
    ParamNum::Num(1.25)
}

fn default_gear_rho_fp_star() -> ParamNum {
    ParamNum::Num(0.38)
}

fn default_gear_tip_relief_frac() -> ParamNum {
    ParamNum::Num(0.25)
}

fn default_gear_tip_relief_exp() -> ParamNum {
    ParamNum::Num(1.5)
}

fn default_rack_teeth() -> u32 {
    16
}

fn default_rack_backing() -> ParamNum {
    ParamNum::Num(0.015)
}

/// External or embedded geometry file source (STEP/IGES/BREP/STL/OBJ/CSV/volume mesh).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImportSource {
    #[serde(default)]
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedded_b64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default = "default_one")]
    pub scale: f64,
    #[serde(default)]
    pub offset: [f64; 3],
    #[serde(default = "default_crease")]
    pub crease: f64,
}

impl Default for ImportSource {
    fn default() -> Self {
        Self {
            path: String::new(),
            embedded_b64: None,
            sha256: None,
            scale: 1.0,
            offset: [0.0; 3],
            crease: DEFAULT_CREASE_ANGLE,
        }
    }
}

impl ImportSource {
    pub fn from_path(path: impl Into<String>) -> Self {
        Self { path: path.into(), ..Default::default() }
    }

    pub fn from_embedded(name_hint: impl Into<String>, bytes: &[u8]) -> Self {
        let mut s = Self::from_path(name_hint);
        s.embed_bytes(bytes);
        s
    }

    pub fn embed_bytes(&mut self, bytes: &[u8]) {
        self.embedded_b64 = Some(crate::model::base64_encode(bytes));
        self.sha256 = Some(sha256_hex(bytes));
    }

    /// Decodes embedded base64 bytes if present, checking `sha256` if set.
    pub fn embedded_bytes(&self) -> Result<Option<Vec<u8>>, String> {
        self.embedded_bytes_with_hash().map(|opt| opt.map(|(bytes, _)| bytes))
    }

    /// Decodes embedded base64 bytes and returns `(bytes, sha256_hex)` computed in a single pass.
    pub fn embedded_bytes_with_hash(&self) -> Result<Option<(Vec<u8>, String)>, String> {
        let Some(ref b64) = self.embedded_b64 else {
            return Ok(None);
        };
        let bytes = crate::model::base64_decode(b64)
            .ok_or_else(|| format!("invalid base64 payload in embedded geometry '{}'", self.path))?;
        let got = sha256_hex(&bytes);
        if let Some(ref expected) = self.sha256
            && !expected.is_empty()
            && !got.eq_ignore_ascii_case(expected)
        {
            return Err(format!(
                "embedded geometry '{}' SHA-256 mismatch (expected {}, got {})",
                self.path, expected, got
            ));
        }
        Ok(Some((bytes, got)))
    }
}

/// How a feature combines with or modifies the accumulated geometry stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BoolOpOrMod {
    #[default]
    Union,
    Subtract,
    Intersect,
    /// Non-manifold conformal multi-region partition (`BRepAlgoAPI_Splitter` / priority regions).
    Partition,
    /// In-place modifier applied to accumulated geometry (Transform, Fillet, Chamfer, ...).
    Modify,
}

impl BoolOpOrMod {
    pub fn to_bool_op(self) -> Option<BoolOp> {
        match self {
            BoolOpOrMod::Union => Some(BoolOp::Union),
            BoolOpOrMod::Subtract => Some(BoolOp::Subtract),
            BoolOpOrMod::Intersect => Some(BoolOp::Intersect),
            BoolOpOrMod::Partition | BoolOpOrMod::Modify => None,
        }
    }

    pub fn from_bool_op(op: BoolOp) -> Self {
        match op {
            BoolOp::Union => BoolOpOrMod::Union,
            BoolOp::Subtract => BoolOpOrMod::Subtract,
            BoolOp::Intersect => BoolOpOrMod::Intersect,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            BoolOpOrMod::Union => "Union",
            BoolOpOrMod::Subtract => "Subtract",
            BoolOpOrMod::Intersect => "Intersect",
            BoolOpOrMod::Partition => "Partition",
            BoolOpOrMod::Modify => "Modify",
        }
    }
}

/// 2D profile source used by 3D `Extrude2D` and `Revolve2D` operations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum ExtrudeTarget {
    /// Inline 2D feature stack in the local sketch plane.
    Inline { features: Vec<GeomFeature> },
    /// Reference to a separate 2D [`GeometryAsset`] in the same project.
    Profile {
        asset_id: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        profile: Option<String>,
    },
}

/// Primitive, profile, import, or topological modification step in a [`GeometryAsset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
#[allow(clippy::large_enum_variant)]
pub enum GeomOp {
    // ---- 1D curves ----
    Line {
        a: ParamV3,
        b: ParamV3,
    },
    Arc {
        center: ParamV3,
        start: ParamV3,
        axis: ParamV3,
        angle_deg: ParamNum,
    },
    Polyline {
        pts: Vec<ParamV3>,
        #[serde(default)]
        closed: bool,
    },
    Helix {
        center: ParamV3,
        axis: ParamV3,
        radius: ParamNum,
        pitch: ParamNum,
        turns: ParamNum,
    },
    Spline {
        ctrl: Vec<ParamV3>,
        #[serde(default)]
        closed: bool,
        #[serde(default = "default_spline_samples")]
        samples: usize,
    },
    PointsCsv {
        src: ImportSource,
    },

    // ---- 2D planar shapes & profiles ----
    Rect {
        center: ParamV2,
        size: ParamV2,
        #[serde(default = "default_zero_param")]
        angle_deg: ParamNum,
    },
    Circle {
        center: ParamV2,
        radius: ParamNum,
    },
    Ellipse {
        center: ParamV2,
        semi: ParamV2,
        #[serde(default = "default_zero_param")]
        angle_deg: ParamNum,
    },
    Polygon {
        pts: Vec<ParamV2>,
    },
    RegularPolygon {
        center: ParamV2,
        radius: ParamNum,
        sides: usize,
        #[serde(default = "default_zero_param")]
        angle_deg: ParamNum,
    },
    AirfoilNaca {
        code: String,
        chord: ParamNum,
        origin: ParamV2,
        #[serde(default = "default_zero_param")]
        angle_deg: ParamNum,
        #[serde(default = "default_airfoil_samples")]
        n_pts: usize,
    },
    Sketch {
        start: ParamV2,
        segs: Vec<Seg>,
        #[serde(default = "default_true")]
        closed: bool,
    },
    ShellMeshImport {
        src: ImportSource,
    },

    // ---- 3D solids ----
    Box {
        center: ParamV3,
        size: ParamV3,
        #[serde(default)]
        rot_deg: ParamV3,
    },
    Sphere {
        center: ParamV3,
        radius: ParamNum,
    },
    Cylinder {
        a: ParamV3,
        b: ParamV3,
        radius: ParamNum,
    },
    Cone {
        a: ParamV3,
        b: ParamV3,
        ra: ParamNum,
        rb: ParamNum,
    },
    Torus {
        center: ParamV3,
        axis: ParamV3,
        major: ParamNum,
        minor: ParamNum,
    },
    Ellipsoid {
        center: ParamV3,
        semi: ParamV3,
    },
    /// Parametric 3D involute cylindrical (external/internal, spur/helical/herringbone) or
    /// Tredgold bevel gear solid with optional micro-geometry, bore, hub, web, and lightening holes.
    /// For internal gears, a reduced addendum factor such as `ha_star = 0.8` is typical to avoid tip interference.
    Gear {
        #[serde(default = "default_gear_kind")]
        gear_kind: String, // "External" | "Internal" | "Bevel"
        #[serde(default = "default_tooth_form")]
        tooth_form: String, // "Spur" | "Helical" | "Herringbone"
        #[serde(default = "default_gear_teeth")]
        teeth: u32, // default 20
        #[serde(default = "default_gear_mate_teeth")]
        mate_teeth: u32, // default 40
        #[serde(default = "default_gear_module")]
        module_m: ParamNum, // default 0.005
        #[serde(default = "default_gear_pressure_deg")]
        pressure_angle_deg: ParamNum, // default 20.0
        #[serde(default = "default_zero_param")]
        helix_angle_deg: ParamNum, // default 0.0
        #[serde(default = "default_gear_shaft_angle_deg")]
        shaft_angle_deg: ParamNum, // default 90.0
        #[serde(default = "default_gear_face_width")]
        face_width_m: ParamNum, // default 0.020
        #[serde(default = "default_zero_param")]
        profile_shift: ParamNum, // default 0.0
        #[serde(default = "default_one_param")]
        ha_star: ParamNum, // default 1.0
        #[serde(default = "default_gear_hf_star")]
        hf_star: ParamNum, // default 1.25
        #[serde(default = "default_gear_rho_fp_star")]
        rho_fp_star: ParamNum, // default 0.38
        #[serde(default = "default_zero_param")]
        backlash_m: ParamNum,
        #[serde(default = "default_zero_param")]
        tip_relief_m: ParamNum,
        #[serde(default = "default_gear_tip_relief_frac")]
        tip_relief_len_frac: ParamNum, // default 0.25
        #[serde(default = "default_gear_tip_relief_exp")]
        tip_relief_exp: ParamNum, // default 1.5
        #[serde(default = "default_zero_param")]
        root_relief_m: ParamNum,
        #[serde(default = "default_zero_param")]
        profile_crowning_m: ParamNum,
        #[serde(default = "default_zero_param")]
        lead_crowning_m: ParamNum,
        #[serde(default = "default_zero_param")]
        end_relief_m: ParamNum,
        #[serde(default = "default_zero_param")]
        helix_slope_mod_m: ParamNum,
        #[serde(default = "default_zero_param")]
        tip_chamfer_m: ParamNum,
        #[serde(default = "default_zero_param")]
        edge_chamfer_m: ParamNum,
        #[serde(default = "default_zero_param")]
        bore_radius_m: ParamNum,
        #[serde(default = "default_zero_param")]
        rim_thickness_m: ParamNum,
        #[serde(default = "default_zero_param")]
        hub_radius_m: ParamNum,
        #[serde(default = "default_zero_param")]
        hub_length_m: ParamNum,
        #[serde(default = "default_zero_param")]
        web_thickness_m: ParamNum,
        #[serde(default)]
        lightening_holes: u32,
        #[serde(default = "default_zero_param")]
        lightening_hole_radius_m: ParamNum,
        #[serde(default)]
        center: ParamV3,
        #[serde(default)]
        rot_deg: ParamV3,
        #[serde(default = "default_zero_param")]
        phase_deg: ParamNum,
    },
    /// Parametric 3D involute rack solid centered along local X with teeth along +Y and face width along Z.
    GearRack {
        #[serde(default = "default_rack_teeth")]
        n_teeth: u32, // default 16
        #[serde(default = "default_gear_module")]
        module_m: ParamNum, // default 0.005
        #[serde(default = "default_gear_pressure_deg")]
        pressure_angle_deg: ParamNum, // default 20.0
        #[serde(default = "default_zero_param")]
        helix_angle_deg: ParamNum, // default 0.0
        #[serde(default = "default_gear_face_width")]
        face_width_m: ParamNum, // default 0.020
        #[serde(default = "default_rack_backing")]
        backing_height_m: ParamNum, // default 0.015
        #[serde(default = "default_one_param")]
        ha_star: ParamNum,
        #[serde(default = "default_gear_hf_star")]
        hf_star: ParamNum,
        #[serde(default = "default_zero_param")]
        backlash_m: ParamNum,
        #[serde(default = "default_zero_param")]
        tip_relief_m: ParamNum,
        #[serde(default = "default_zero_param")]
        lead_crowning_m: ParamNum,
        #[serde(default = "default_zero_param")]
        edge_chamfer_m: ParamNum,
        #[serde(default)]
        center: ParamV3,
        #[serde(default)]
        rot_deg: ParamV3,
    },
    Extrude2D {
        profile: Box<ExtrudeTarget>,
        #[serde(default)]
        origin: ParamV3,
        #[serde(default)]
        rot_deg: ParamV3,
        dir: ParamV3,
    },
    Revolve2D {
        profile: Box<ExtrudeTarget>,
        #[serde(default)]
        origin: ParamV3,
        #[serde(default)]
        rot_deg: ParamV3,
        axis_origin: ParamV3,
        axis_dir: ParamV3,
        angle_deg: ParamNum,
    },
    SurfaceImport {
        src: ImportSource,
    },
    VolumeImport {
        src: ImportSource,
    },

    // ---- Modifiers ----
    Transform {
        #[serde(default)]
        translate: ParamV3,
        #[serde(default)]
        rot_deg: ParamV3,
        #[serde(default = "default_one_param")]
        scale: ParamNum,
    },
    Fillet {
        edge_ids: Vec<u32>,
        radius: ParamNum,
    },
    Chamfer {
        edge_ids: Vec<u32>,
        dist: ParamNum,
    },
    CompoundPartition {
        targets: Vec<u32>,
    },
    /// Forward-compatibility fallback for operation kinds saved by newer versions.
    #[serde(other)]
    Unknown,
}

impl GeomOp {
    /// Whether this operation is valid inside a [`GeometryAsset`] of dimension `dim`.
    pub fn allowed_in(&self, dim: GeomDim) -> bool {
        match self {
            GeomOp::Line { .. } | GeomOp::Arc { .. } | GeomOp::Helix { .. } | GeomOp::Spline { .. } => {
                dim == GeomDim::D1
            }
            GeomOp::PointsCsv { .. } => matches!(dim, GeomDim::D1 | GeomDim::D3),
            GeomOp::Polyline { .. } => matches!(dim, GeomDim::D1 | GeomDim::D2),
            GeomOp::Rect { .. }
            | GeomOp::Circle { .. }
            | GeomOp::Ellipse { .. }
            | GeomOp::Polygon { .. }
            | GeomOp::RegularPolygon { .. }
            | GeomOp::AirfoilNaca { .. }
            | GeomOp::Sketch { .. }
            | GeomOp::ShellMeshImport { .. } => dim == GeomDim::D2,
            GeomOp::Box { .. }
            | GeomOp::Sphere { .. }
            | GeomOp::Cylinder { .. }
            | GeomOp::Cone { .. }
            | GeomOp::Torus { .. }
            | GeomOp::Ellipsoid { .. }
            | GeomOp::Gear { .. }
            | GeomOp::GearRack { .. }
            | GeomOp::Extrude2D { .. }
            | GeomOp::Revolve2D { .. }
            | GeomOp::SurfaceImport { .. }
            | GeomOp::VolumeImport { .. }
            | GeomOp::Fillet { .. }
            | GeomOp::Chamfer { .. }
            | GeomOp::CompoundPartition { .. } => dim == GeomDim::D3,
            GeomOp::Transform { .. } => true,
            GeomOp::Unknown => false,
        }
    }
}

/// Ordered parametric construction step in a [`GeometryAsset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeomFeature {
    pub id: u32,
    #[serde(default)]
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub op: BoolOpOrMod,
    /// Multi-region assignment tag (elements generated inside this region get its region index).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    pub shape: GeomOp,
}

/// Named sub-region metadata for multi-material or fluid/solid partitioned geometries.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegionTag {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<[u8; 3]>,
    #[serde(default)]
    pub note: String,
}

/// Topological dimension of an interface entity on a [`GeometryAsset`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GeomEntityKind {
    #[default]
    Face,
    Line,
    Point,
    Volume,
}

/// Topological or geometric selection rule for a [`GeomInterfaceDef`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum GeomSelector {
    CadFace {
        feature: u32,
        face: u32,
    },
    CadEdge {
        feature: u32,
        edge: u32,
    },
    CadVertex {
        feature: u32,
        vertex: u32,
    },
    Tangent {
        seed: [f64; 3],
        angle_deg: f64,
    },
    TangentEdge {
        seed: [f64; 3],
        angle_deg: f64,
        #[serde(default = "default_crease")]
        crease: f64,
    },
    Plane {
        point: [f64; 3],
        normal: [f64; 3],
        tol: f64,
    },
    Box {
        min: [f64; 3],
        max: [f64; 3],
    },
    Sphere {
        center: [f64; 3],
        radius: f64,
    },
    Paint {
        pts: Vec<[f64; 3]>,
        radius: f64,
    },
    Nearest {
        point: [f64; 3],
    },
    Region {
        name: String,
    },
    /// Persistent topological face selector matched strictly by exact SolidCraft face name.
    FaceName {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        body: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hint_point: Option<[f64; 3]>,
    },
    All,
}

/// Named interface definition attached to a [`GeometryAsset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeomInterfaceDef {
    pub name: String,
    #[serde(default)]
    pub entity_kind: GeomEntityKind,
    #[serde(default)]
    pub selectors: Vec<GeomSelector>,
    #[serde(default = "default_true")]
    pub surface_only: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_axis: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none", with = "domain_opt_serde")]
    pub default_domain: Option<Domain>,
}

/// Preset mesh density levels with automatic geometry-aware element sizing and growth rate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MeshPreset {
    VeryCoarse,
    Coarse,
    #[default]
    Medium,
    Fine,
    VeryFine,
}

impl MeshPreset {
    pub const ALL: [MeshPreset; 5] =
        [MeshPreset::VeryCoarse, MeshPreset::Coarse, MeshPreset::Medium, MeshPreset::Fine, MeshPreset::VeryFine];

    pub fn label(self) -> &'static str {
        match self {
            MeshPreset::VeryCoarse => "Very Coarse",
            MeshPreset::Coarse => "Coarse",
            MeshPreset::Medium => "Medium",
            MeshPreset::Fine => "Fine",
            MeshPreset::VeryFine => "Very Fine",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        let k: String = s.chars().filter(|c| c.is_ascii_alphanumeric()).map(|c| c.to_ascii_lowercase()).collect();
        match k.as_str() {
            "verycoarse" | "vc" | "1" => Some(MeshPreset::VeryCoarse),
            "coarse" | "c" | "2" => Some(MeshPreset::Coarse),
            "medium" | "med" | "normal" | "default" | "m" | "3" => Some(MeshPreset::Medium),
            "fine" | "f" | "4" => Some(MeshPreset::Fine),
            "veryfine" | "vf" | "5" => Some(MeshPreset::VeryFine),
            _ => None,
        }
    }
}

fn default_mesh_size() -> f64 {
    0.05
}

fn default_mesh_min_size() -> f64 {
    0.01
}

fn default_mesh_growth() -> f64 {
    1.65
}

/// Per-asset override selecting whether meshing uses the global Preferences backend,
/// the built-in OMP mesher, or an out-of-process external mesher.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MeshBackendOverride {
    #[default]
    Default,
    BuiltIn,
    External,
}

impl MeshBackendOverride {
    pub const ALL: [Self; 3] = [Self::Default, Self::BuiltIn, Self::External];

    pub fn is_default(&self) -> bool {
        matches!(self, Self::Default)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "Default (Preferences)",
            Self::BuiltIn => "Built-in (OMP)",
            Self::External => "External mesher",
        }
    }
}

/// FE meshing specification stored directly on a [`GeometryAsset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshSpec {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub shape: ElemShape,
    /// When `Some(level)`, element `size`, `min_size`, and `growth` are auto-selected from the
    /// evaluated geometry dimensions and thin-wall thickness. `None` uses the explicit fields below.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<MeshPreset>,
    #[serde(default = "default_mesh_size")]
    pub size: f64,
    #[serde(default = "default_mesh_min_size")]
    pub min_size: f64,
    #[serde(default = "default_mesh_growth")]
    pub growth: f64,
    #[serde(default = "default_true")]
    pub auto_refine: bool,
    #[serde(default = "default_crease")]
    pub crease_angle: f64,
    /// Extended meshing options (curvature / proximity sizing, boundary-layer inflation, virtual
    /// topology, periodic pairs, swept meshing); omitted from files when unset.
    #[serde(default, skip_serializing_if = "crate::fe::meshops::MeshExt::is_default")]
    pub ext: crate::fe::meshops::MeshExt,
    /// Per-asset mesher backend override (uses global Preferences when `Default`).
    #[serde(default, skip_serializing_if = "MeshBackendOverride::is_default")]
    pub backend: MeshBackendOverride,
}

impl MeshSpec {
    pub fn default_for(dim: GeomDim) -> Self {
        let shape = match dim {
            GeomDim::D1 => ElemShape::Seg2,
            GeomDim::D2 => ElemShape::Tri3,
            GeomDim::D3 => ElemShape::Tet4,
        };
        Self { shape, ..Self::default() }
    }
}

impl Default for MeshSpec {
    fn default() -> Self {
        Self {
            enabled: true,
            shape: ElemShape::Tet4,
            preset: None,
            size: default_mesh_size(),
            min_size: default_mesh_min_size(),
            growth: default_mesh_growth(),
            auto_refine: true,
            crease_angle: DEFAULT_CREASE_ANGLE,
            ext: Default::default(),
            backend: MeshBackendOverride::Default,
        }
    }
}

/// Persistent user node additions/removals for an interface; restores by exact node ID when mesh
/// topology matches, or falls back to spatial re-snapping (`add_positions` / `remove_positions`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NodeOverride {
    pub interface_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology_hash: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub add_nodes: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remove_nodes: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub add_positions: Vec<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remove_positions: Vec<[f64; 3]>,
}

/// Output exchange format produced by an opt-in [`ExternalScriptSource`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExternalCadFormat {
    Step,
    Usda,
}

/// Opt-in external parametric CAD script source producing STEP or USDA geometry.
///
/// Subprocess execution is disabled by default unless explicitly opted in via
/// `--allow-cad-scripts` or `OMP_ALLOW_CAD_SCRIPTS=1`. Inline code strings are never
/// executed; `script_path` must resolve to an existing file on disk. When disabled,
/// evaluation falls back cleanly to `cached_bytes_b64`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExternalScriptSource {
    pub script_path: String,
    #[serde(default)]
    pub params: BTreeMap<String, String>,
    pub format: ExternalCadFormat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_bytes_b64: Option<String>,
}

/// Physics settings of one body of a [`CadDocument`]. `None` means "use the default", so a body without settings
/// of its own has no entry in [`CadDocument::body_physics`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BodyPhysics {
    /// Material of this body; `None` uses [`CadDocument::default_material_id`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material_id: Option<String>,
    /// `None`: FE shell for a surface body, rigid body otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physics_role: Option<omp_cad::PhysicsRole>,
    /// `None`: as in the design, where the first body stands still if nothing is grounded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed: Option<bool>,
}

/// First-class embedded SolidCraft parametric CAD document stored directly on [`crate::model::Project`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CadDocument {
    pub id: String,
    pub name: String,
    pub design_json: String,
    /// Physics settings by body name. The names of a design's placed bodies are unique (a body of a component that is
    /// placed twice has one name per placement), while every body outside a component has the same occurrence ID 0.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub body_physics: BTreeMap<String, BodyPhysics>,
    /// Motors by the ID of the CAD joint that they drive.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub joint_motors: BTreeMap<u64, omp_cad::JointMotorSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_material_id: Option<String>,
}

impl CadDocument {
    /// Material of `body`: its own, or the default material of the document.
    pub fn body_material(&self, body: &str) -> Option<&str> {
        self.body_physics.get(body).and_then(|p| p.material_id.as_deref()).or(self.default_material_id.as_deref())
    }

    /// Physics role of `body` (see [`BodyPhysics::physics_role`] for the default).
    pub fn body_role(&self, body: &str, is_surface: bool) -> omp_cad::PhysicsRole {
        self.body_physics.get(body).and_then(|p| p.physics_role).unwrap_or(if is_surface {
            omp_cad::PhysicsRole::FeShell
        } else {
            omp_cad::PhysicsRole::RigidBody
        })
    }

    /// Whether `body` is fixed to the ground. `grounded`: the design holds it still.
    pub fn body_fixed(&self, body: &str, grounded: bool) -> bool {
        self.body_physics.get(body).and_then(|p| p.fixed).unwrap_or(grounded)
    }

    /// Changes the physics settings of `body`; an entry left without any setting is removed.
    pub fn edit_body_physics(&mut self, body: &str, edit: impl FnOnce(&mut BodyPhysics)) {
        let mut phys = self.body_physics.remove(body).unwrap_or_default();
        edit(&mut phys);
        if phys != BodyPhysics::default() {
            self.body_physics.insert(body.to_string(), phys);
        }
    }
}

/// Entity inside a [`CadDocument`] from which a [`GeometryAsset`] is derived.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CadSourceTarget {
    Body {
        name: String,
        #[serde(default)]
        occurrence_id: u64,
    },
    SketchProfile {
        sketch_feature_id: u64,
        #[serde(default)]
        profile_index: usize,
    },
    SketchWire {
        sketch_feature_id: u64,
        #[serde(default)]
        wire_index: usize,
    },
}

/// Provenance link binding a [`GeometryAsset`] to a [`CadDocument`] entity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CadSourceRef {
    pub doc_id: String,
    pub target: CadSourceTarget,
}

/// Diagnostic record for a [`GeomSelector::FaceName`] interface whose persistent face name is
/// missing after a CAD rebuild. `suggested_face_id` / `suggested_face_name` are advisory hints
/// computed from `hint_point` for explicit user repair in UI only — never auto-applied.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnresolvedInterface {
    pub interface_name: String,
    pub missing_face_name: String,
    pub suggested_face_id: Option<u32>,
    pub suggested_face_name: Option<String>,
}

impl UnresolvedInterface {
    /// Human-readable repair hint suffix for validation diagnostics.
    pub fn rebind_hint(&self) -> String {
        match (&self.suggested_face_name, self.suggested_face_id) {
            (Some(sn), Some(fid)) => {
                format!(" (nearest candidate face: '{sn}' [#{fid}]; re-bind explicitly in Geometry Editor)")
            }
            (None, Some(fid)) => format!(" (nearest candidate face: #{fid}; re-bind explicitly in Geometry Editor)"),
            _ => " (re-bind or delete the broken interface in Geometry Editor)".to_string(),
        }
    }
}

/// Project-level parametric geometry shared across mechanical, FE, thermal, EM, acoustic, and CFD components.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeometryAsset {
    pub id: u32,
    pub name: String,
    #[serde(default)]
    pub dim: GeomDim,
    #[serde(default)]
    pub plane: Plane,
    #[serde(default)]
    pub features: Vec<GeomFeature>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<RegionTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interfaces: Vec<GeomInterfaceDef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_spec: Option<MeshSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub node_overrides: Vec<NodeOverride>,
    #[serde(default)]
    pub next_feature_id: u32,
    /// Optional provenance link back to a parametric CAD assembly instance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cad_link: Option<crate::model::CadLink>,
    /// Optional provenance link binding this geometry asset to a first-class [`CadDocument`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cad_source: Option<CadSourceRef>,
    /// Persistent SolidCraft B-rep face names indexed by `face_id`, retained across reloads/caches.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub persistent_face_names: Vec<String>,
    /// Optional opt-in external parametric CAD script source (STEP or USDA).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_script: Option<ExternalScriptSource>,
}

impl Default for GeometryAsset {
    fn default() -> Self {
        Self {
            id: 1,
            name: "Geometry".into(),
            dim: GeomDim::D3,
            plane: Plane::default(),
            features: Vec::new(),
            regions: Vec::new(),
            interfaces: Vec::new(),
            mesh_spec: None,
            node_overrides: Vec::new(),
            next_feature_id: 0,
            cad_link: None,
            cad_source: None,
            persistent_face_names: Vec::new(),
            external_script: None,
        }
    }
}

impl GeometryAsset {
    /// Allocates a monotonic feature ID that is never reused after deletions.
    pub fn alloc_feature_id(&mut self) -> u32 {
        let max_existing = self.features.iter().map(|f| f.id).max().unwrap_or(0);
        let id = self.next_feature_id.max(max_existing.saturating_add(1)).max(1);
        self.next_feature_id = id.saturating_add(1);
        id
    }

    /// Returns the effective [`MeshSpec`] for this asset, ensuring `shape` matches `self.dim`.
    pub fn effective_mesh_spec(&self) -> MeshSpec {
        let expected_dim = match self.dim {
            GeomDim::D1 => 1,
            GeomDim::D2 => 2,
            GeomDim::D3 => 3,
        };
        let mut spec = self.mesh_spec.clone().unwrap_or_else(|| MeshSpec::default_for(self.dim));
        if spec.shape.dim() != expected_dim {
            spec.shape = MeshSpec::default_for(self.dim).shape;
        }
        spec
    }

    fn normalized_region_names(&self) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        for r in &self.regions {
            let s = r.name.trim();
            if !s.is_empty() && !names.iter().any(|x| x == s) {
                names.push(s.to_string());
            }
        }
        for f in &self.features {
            if let Some(ref rn) = f.region {
                let s = rn.trim();
                if !s.is_empty() && !names.iter().any(|x| x == s) {
                    names.push(s.to_string());
                }
            }
        }
        names
    }

    /// Returns the 0-based region index for an optional region tag name (`Some(0)` for `None` /
    /// whitespace-only, `None` when a non-empty region name does not exist in this asset).
    pub fn region_index(&self, name: Option<&str>) -> Option<u32> {
        let Some(name) = name.map(str::trim).filter(|s| !s.is_empty()) else {
            return Some(0);
        };
        self.normalized_region_names().iter().position(|n| n == name).map(|pos| pos as u32)
    }

    /// Ordered `(region_id, name)` list defined by `regions` and any `feature.region` tags.
    pub fn effective_regions(&self) -> Vec<(u32, String)> {
        let mut names = self.normalized_region_names();
        if names.is_empty() {
            names.push("default".to_string());
        }
        names.into_iter().enumerate().map(|(i, n)| (i as u32, n)).collect()
    }

    /// Returns the smallest positive normal module [m] across all enabled [`GeomOp::Gear`] and
    /// [`GeomOp::GearRack`] features in this asset, or `None` if no gear features are enabled.
    pub fn gear_min_module_m<E: ParamEnvLike>(&self, env: &E) -> Option<f64> {
        let env_ref = env.to_param_env();
        let mut best = f64::INFINITY;
        for f in self.features.iter().filter(|f| f.enabled) {
            let m_param = match &f.shape {
                GeomOp::Gear { module_m, .. } | GeomOp::GearRack { module_m, .. } => module_m,
                _ => continue,
            };
            if let Ok(m) = m_param.eval_unit(&env_ref, "m")
                && m.is_finite()
                && m > 0.0
            {
                best = best.min(m);
            }
        }
        best.is_finite().then_some(best)
    }
}

/// Reference from a physics `Component` to a project-level [`GeometryAsset`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GeomRef {
    pub asset_id: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty", with = "iface_vec_serde")]
    pub interfaces: Vec<InterfaceDef>,
}

/// Evaluated surface tessellation, topological B-rep/crease edges, open 2D profiles, and mass props.
#[derive(Clone, Debug, Default)]
pub struct PreviewMesh {
    pub verts: Vec<[f64; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub face_ids: Vec<u32>,
    /// Persistent B-rep face names indexed by `face_id` (populated for SolidCraft bodies; empty otherwise).
    pub face_names: Vec<String>,
    pub edge_pts: Vec<[f64; 3]>,
    pub edge_segs: Vec<[u32; 2]>,
    pub edge_ids: Vec<u32>,
    pub vertices: Vec<[f64; 3]>,
    pub open_profiles: BTreeMap<String, Vec<[f64; 3]>>,
    pub props: CadMassProps,
    pub used_occt: bool,
}

/// Element quality summary produced alongside mesh generation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshQuality {
    pub n_nodes: usize,
    pub n_elems: usize,
    pub min_jacobian: f64,
    pub mean_jacobian: f64,
    pub min_dihedral_deg: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

// ------------------------------------------------------------------ custom serde for library types

fn domain_to_str(d: Domain) -> &'static str {
    match d {
        Domain::Mech => "Mech",
        Domain::Shaft => "Shaft",
        Domain::Vehicle => "Vehicle",
        Domain::Acoustic => "Acoustic",
        Domain::Electric => "Electric",
        Domain::Magnetic => "Magnetic",
        Domain::Signal => "Signal",
        Domain::Heat => "Heat",
        Domain::Gas => "Gas",
        Domain::Fluid => "Fluid",
        Domain::Refrigerant => "Refrigerant",
        Domain::Valvetrain => "Valvetrain",
        Domain::Liquid => "Liquid",
        Domain::Duct => "Duct",
    }
}

fn str_to_domain(s: &str) -> Result<Domain, String> {
    match s {
        "Mech" => Ok(Domain::Mech),
        "Shaft" => Ok(Domain::Shaft),
        "Vehicle" => Ok(Domain::Vehicle),
        "Acoustic" => Ok(Domain::Acoustic),
        "Electric" => Ok(Domain::Electric),
        "Magnetic" => Ok(Domain::Magnetic),
        "Signal" => Ok(Domain::Signal),
        "Heat" => Ok(Domain::Heat),
        "Gas" => Ok(Domain::Gas),
        "Fluid" => Ok(Domain::Fluid),
        "Refrigerant" => Ok(Domain::Refrigerant),
        "Valvetrain" => Ok(Domain::Valvetrain),
        "Liquid" => Ok(Domain::Liquid),
        "Duct" => Ok(Domain::Duct),
        other => Err(format!("unknown domain '{other}'")),
    }
}

mod domain_opt_serde {
    use super::{Domain, domain_to_str, str_to_domain};
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(val: &Option<Domain>, ser: S) -> Result<S::Ok, S::Error> {
        match val {
            Some(d) => ser.serialize_some(domain_to_str(*d)),
            None => ser.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<Option<Domain>, D::Error> {
        let opt = Option::<String>::deserialize(de)?;
        match opt {
            Some(s) => str_to_domain(&s).map(Some).map_err(serde::de::Error::custom),
            None => Ok(None),
        }
    }
}

mod iface_vec_serde {
    use super::{InterfaceDef, Side, domain_to_str, str_to_domain};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct InterfaceDefRepr {
        name: String,
        domain: String,
        owner: bool,
        side: Side,
    }

    pub fn serialize<S: Serializer>(val: &[InterfaceDef], ser: S) -> Result<S::Ok, S::Error> {
        let reprs: Vec<InterfaceDefRepr> = val
            .iter()
            .map(|d| InterfaceDefRepr {
                name: d.name.clone(),
                domain: domain_to_str(d.domain).to_string(),
                owner: d.owner,
                side: d.side,
            })
            .collect();
        reprs.serialize(ser)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<Vec<InterfaceDef>, D::Error> {
        let reprs = Vec::<InterfaceDefRepr>::deserialize(de)?;
        reprs
            .into_iter()
            .map(|r| {
                Ok(InterfaceDef {
                    name: r.name,
                    domain: str_to_domain(&r.domain).map_err(serde::de::Error::custom)?,
                    owner: r.owner,
                    side: r.side,
                })
            })
            .collect()
    }
}

// ------------------------------------------------------------------ pure-Rust SHA-256 (FIPS 180-4)

/// Streaming pure-Rust SHA-256 hasher (FIPS 180-4).
pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    pub fn new() -> Self {
        Self {
            h: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(h: &mut [u32; 8], chunk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(Self::K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, val) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(val);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.h, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.h, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finish_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = 64 - self.buf_len;
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.h, &block);
            self.buf_len = 0;
            let _ = pad;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.h, &block);
        let mut hex = String::with_capacity(64);
        for word in self.h {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{word:08x}");
        }
        hex
    }
}

/// Computes lowercase hex SHA-256 digest without external crates.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut s = Sha256::new();
    s.update(data);
    s.finish_hex()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn param_num_round_trip_and_eval() {
        let mut env = ParamEnv::new();
        env.insert("L".to_string(), (0.5, "m".to_string()));
        env.insert("R".to_string(), (5.0, "mm".to_string()));
        env.insert("theta".to_string(), (0.5, "rad".to_string()));
        let p = ParamNum::expr("2 * L + 10[mm]");
        let v = p.eval_unit(&env, "m").unwrap();
        assert!((v - 1.01).abs() < 1e-12);
        assert_eq!(p.param_names(), vec!["L".to_string()]);
        assert!((ParamNum::expr("R").eval_unit(&env, "m").unwrap() - 0.005).abs() < 1e-12);
        assert!((ParamNum::expr("[R]").eval_unit(&env, "m").unwrap() - 0.005).abs() < 1e-12);
        assert!((ParamNum::expr("R + 10[mm]").eval_unit(&env, "m").unwrap() - 0.015).abs() < 1e-12);
        assert!((ParamNum::expr("theta").eval_unit(&env, "deg").unwrap() - 0.5_f64.to_degrees()).abs() < 1e-10);
        env.insert("phi_deg".to_string(), (30.0, "deg".to_string()));
        assert!((ParamNum::expr("45 * sin(phi_deg)").eval_unit(&env, "deg").unwrap() - 22.5).abs() < 1e-12);
        let json = serde_json::to_string(&p).unwrap();
        assert_eq!(json, "\"2 * L + 10[mm]\"");
        let num = ParamNum::Num(0.25);
        assert_eq!(serde_json::to_string(&num).unwrap(), "0.25");
        assert!(serde_json::to_string(&ParamNum::Num(f64::NAN)).is_err());
        assert!(serde_json::from_str::<ParamNum>("null").is_err());
    }

    #[test]
    fn geom_op_unknown_and_region_index() {
        let op: GeomOp = serde_json::from_str(r#"{"type":"FutureSuperOp","x":42}"#).unwrap();
        assert_eq!(op, GeomOp::Unknown);
        assert!(!op.allowed_in(GeomDim::D3));
        let mut asset = GeometryAsset::default();
        asset.regions.push(RegionTag { name: " core ".into(), ..Default::default() });
        assert_eq!(asset.region_index(None), Some(0));
        assert_eq!(asset.region_index(Some("  ")), Some(0));
        assert_eq!(asset.region_index(Some("core")), Some(0));
        assert_eq!(asset.region_index(Some("missing")), None);
        let id1 = asset.alloc_feature_id();
        asset.features.push(GeomFeature {
            id: id1,
            name: "f".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Unknown,
        });
        asset.features.clear();
        let id2 = asset.alloc_feature_id();
        assert!(id2 > id1);
    }

    #[test]
    fn geom_ref_serde_roundtrip() {
        let gr = GeomRef {
            asset_id: 3,
            region: Some("rotor".into()),
            profile: None,
            interfaces: vec![InterfaceDef {
                name: "mount".into(),
                domain: Domain::Mech,
                owner: true,
                side: Side::Left,
            }],
        };
        let s = serde_json::to_string(&gr).unwrap();
        let back: GeomRef = serde_json::from_str(&s).unwrap();
        assert_eq!(gr, back);
    }

    #[test]
    fn geom_op_gear_and_rack_defaults_and_min_module() {
        let gear: GeomOp = serde_json::from_str(r#"{"type":"Gear"}"#).unwrap();
        assert!(gear.allowed_in(GeomDim::D3));
        assert!(!gear.allowed_in(GeomDim::D2));
        let rack: GeomOp = serde_json::from_str(r#"{"type":"GearRack","module_m":"mn"}"#).unwrap();
        assert!(rack.allowed_in(GeomDim::D3));

        let mut asset = GeometryAsset::default();
        asset.features.push(GeomFeature {
            id: 1,
            name: "g".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: gear,
        });
        asset.features.push(GeomFeature {
            id: 2,
            name: "r".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: rack,
        });
        let mut penv = ParamEnv::new();
        penv.insert("mn".to_string(), (3.0, "mm".to_string()));
        assert!((asset.gear_min_module_m(&penv).unwrap() - 0.003).abs() < 1e-12);

        let mut hmap = std::collections::HashMap::new();
        hmap.insert("mn".to_string(), (2.5, "mm".to_string()));
        assert!((asset.gear_min_module_m(&hmap).unwrap() - 0.0025).abs() < 1e-12);
    }
}
