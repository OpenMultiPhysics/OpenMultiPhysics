//! Declarative typed parameter schema & accessor macro ([`define_params!`]).
//!
//! Declares a component's parameters in a single place (field name, optional explicit attribute
//! key, label, group, type/unit/default, and optional `.when(...)` / `.help(...)` modifiers) and
//! generates:
//!
//! 1. A strongly-typed parameter struct (`f64`, `i64`, `[f64; 3]`, `bool`, `String`, `FnSpec`) so
//!    typos in parameter keys become compile-time field errors instead of runtime lookups.
//! 2. `Self::param_defs() -> Vec<ParamDef>` feeding directly into [`crate::comp_def::CompDef`].
//! 3. `Self::try_read(p: &P<'_>) -> Result<Self, String>` for strict case-parameter-aware reads
//!    during assembly.
//! 4. `Self::read(p: &P<'_>) -> Self` for infallible reads (falling back to declared defaults on
//!    evaluation failure), convenient for validation and inspection.
//!
//! `schema` layer: depends only on `crate::comp_def`, `crate::model`, and `crate::params`
//! (zero upward layer edges).

use crate::model::{FnSpec, Value};
use crate::params::P;

/// Strict numeric parameter read with case-parameter substitution; falls back to `default` only
/// when the key is absent from both `comp.params` and the registered library definition.
pub fn try_read_num(p: &P<'_>, key: &str, default: f64) -> Result<f64, String> {
    if p.get_opt(key).is_none() {
        return Ok(default);
    }
    p.num(key)
}

/// Strict integer parameter read returning `i64` without precision loss on `Value::Int`.
pub fn try_read_i64(p: &P<'_>, key: &str, default: i64) -> Result<i64, String> {
    match p.get_opt(key) {
        None => Ok(default),
        Some(Value::Int(i)) => Ok(i),
        Some(_) => Ok(p.num(key)?.round() as i64),
    }
}

/// Strict 3-vector parameter read with case-parameter substitution.
pub fn try_read_vec3(p: &P<'_>, key: &str, default: [f64; 3]) -> Result<[f64; 3], String> {
    if p.get_opt(key).is_none() {
        return Ok(default);
    }
    p.vec3(key)
}

/// Boolean parameter read, falling back to `default` when absent from `comp.params` and library.
pub fn read_bool(p: &P<'_>, key: &str, default: bool) -> bool {
    match p.get_opt(key) {
        None => default,
        Some(_) => p.boolean(key),
    }
}

/// Choice parameter read with case-parameter substitution, falling back to `default` when absent.
pub fn read_choice(p: &P<'_>, key: &str, default: &str) -> String {
    if p.get_opt(key).is_none() {
        return default.to_string();
    }
    p.choice(key)
}

/// Text / file parameter read, falling back to `default` when absent.
pub fn read_text(p: &P<'_>, key: &str, default: &str) -> String {
    if p.get_opt(key).is_none() {
        return default.to_string();
    }
    p.text(key)
}

/// Time-function parameter read, lazily constructing `default` only when absent.
pub fn read_func(p: &P<'_>, key: &str, default: impl FnOnce() -> FnSpec) -> FnSpec {
    if p.get_opt(key).is_none() {
        return default();
    }
    p.func(key)
}

/// Declares a component's parameter schema and typed accessor struct in one definition.
///
/// # Supported parameter kinds
/// * `num(label, group, unit, default)` -> `f64`
/// * `int(label, group, default)` -> `i64`
/// * `vec3(label, group, unit, default)` -> `[f64; 3]`
/// * `boolean(label, group, default)` (alias `bool`) -> `bool`
/// * `choice(label, group, options, default)` -> `String`
/// * `func(label, group, x_unit, y_unit, default)` -> [`crate::model::FnSpec`]
/// * `text(label, group, default)` -> `String`
/// * `file(label, group, desc, extensions)` -> `String`
///
/// Each field uses its identifier as the attribute key by default; supply an explicit key string
/// in parentheses after the field name when the attribute key is a Rust keyword or differs from
/// the field name (e.g. `spring_type("type"): choice(...)`).
///
/// Any sequence of `.when(key, values)` and `.help(text)` modifiers may follow a field.
///
/// # Example
/// ```ignore
/// crate::define_params! {
///     pub struct PushrodParams {
///         mass: num("Mass", "Main", "g", 55.0)
///             .help("Mass of the rod including the cups (half moves with each end)."),
///         length: num("Length", "Main", "mm", 200.0)
///             .help("Overall length L [mm] of the pushrod between cup centers."),
///     }
/// }
/// ```
#[macro_export]
macro_rules! define_params {
    (
        $(#[$meta:meta])*
        $vis:vis struct $Name:ident {
            $(
                $(#[$fmeta:meta])*
                $field:ident $(($key:literal))? : $kind:ident ( $($args:tt)* )
                $( . $mod_fn:ident ( $($mod_args:tt)* ) )*
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug)]
        $vis struct $Name {
            $(
                $(#[$fmeta])*
                pub $field: $crate::define_params!(@ty $kind),
            )*
        }

        impl $Name {
            /// Builds the [`crate::comp_def::ParamDef`] list for [`crate::comp_def::CompDef::params`].
            #[allow(dead_code)]
            pub fn param_defs() -> ::std::vec::Vec<$crate::comp_def::ParamDef> {
                ::std::vec![
                    $(
                        $crate::define_params!(
                            @def $kind,
                            $crate::define_params!(@key $field $(, $key)?),
                            $($args)*
                        )
                        $( . $mod_fn ( $($mod_args)* ) )*
                    ),*
                ]
            }

            /// Strictly reads all parameters through [`crate::params::P`], returning `Err` if any
            /// numeric, integer, or 3-vector parameter expression fails to evaluate.
            #[allow(dead_code)]
            pub fn try_read(p: &$crate::params::P<'_>) -> ::std::result::Result<Self, ::std::string::String> {
                ::std::result::Result::Ok(Self {
                    $(
                        $field: $crate::define_params!(
                            @try_read $kind,
                            p,
                            $crate::define_params!(@key $field $(, $key)?),
                            $($args)*
                        ),
                    )*
                })
            }

            /// Infallibly reads all parameters through [`crate::params::P`], falling back to each
            /// field's declared default value if evaluation fails.
            #[allow(dead_code)]
            pub fn read(p: &$crate::params::P<'_>) -> Self {
                Self {
                    $(
                        $field: $crate::define_params!(
                            @read $kind,
                            p,
                            $crate::define_params!(@key $field $(, $key)?),
                            $($args)*
                        ),
                    )*
                }
            }
        }
    };

    // --- internal: attribute key resolution ---
    (@key $field:ident) => { ::core::stringify!($field) };
    (@key $field:ident, $key:literal) => { $key };

    // --- internal: Rust field types ---
    (@ty num) => { f64 };
    (@ty int) => { i64 };
    (@ty vec3) => { [f64; 3] };
    (@ty boolean) => { bool };
    (@ty bool) => { bool };
    (@ty choice) => { ::std::string::String };
    (@ty func) => { $crate::model::FnSpec };
    (@ty text) => { ::std::string::String };
    (@ty file) => { ::std::string::String };

    // --- internal: ParamDef builders ---
    (@def num, $key:expr, $label:expr, $group:expr, $unit:expr, $default:expr) => {
        $crate::comp_def::num($key, $label, $group, $unit, $default)
    };
    (@def int, $key:expr, $label:expr, $group:expr, $default:expr) => {
        $crate::comp_def::int($key, $label, $group, $default)
    };
    (@def vec3, $key:expr, $label:expr, $group:expr, $unit:expr, $default:expr) => {
        $crate::comp_def::vec3($key, $label, $group, $unit, $default)
    };
    (@def boolean, $key:expr, $label:expr, $group:expr, $default:expr) => {
        $crate::comp_def::boolean($key, $label, $group, $default)
    };
    (@def bool, $key:expr, $label:expr, $group:expr, $default:expr) => {
        $crate::comp_def::boolean($key, $label, $group, $default)
    };
    (@def choice, $key:expr, $label:expr, $group:expr, $opts:expr, $default:expr) => {
        $crate::comp_def::choice($key, $label, $group, $opts, $default)
    };
    (@def func, $key:expr, $label:expr, $group:expr, $x:expr, $y:expr, $default:expr) => {
        $crate::comp_def::func($key, $label, $group, $x, $y, $default)
    };
    (@def text, $key:expr, $label:expr, $group:expr, $default:expr) => {
        $crate::comp_def::text($key, $label, $group, $default)
    };
    (@def file, $key:expr, $label:expr, $group:expr, $desc:expr, $ext:expr) => {
        $crate::comp_def::file($key, $label, $group, $desc, $ext)
    };

    // --- internal: strict try_read ---
    (@try_read num, $p:expr, $key:expr, $label:expr, $group:expr, $unit:expr, $default:expr) => {
        $crate::typed_params::try_read_num($p, $key, $default)?
    };
    (@try_read int, $p:expr, $key:expr, $label:expr, $group:expr, $default:expr) => {
        $crate::typed_params::try_read_i64($p, $key, $default)?
    };
    (@try_read vec3, $p:expr, $key:expr, $label:expr, $group:expr, $unit:expr, $default:expr) => {
        $crate::typed_params::try_read_vec3($p, $key, $default)?
    };
    (@try_read boolean, $p:expr, $key:expr, $label:expr, $group:expr, $default:expr) => {
        $crate::typed_params::read_bool($p, $key, $default)
    };
    (@try_read bool, $p:expr, $key:expr, $label:expr, $group:expr, $default:expr) => {
        $crate::typed_params::read_bool($p, $key, $default)
    };
    (@try_read choice, $p:expr, $key:expr, $label:expr, $group:expr, $opts:expr, $default:expr) => {
        $crate::typed_params::read_choice($p, $key, $default)
    };
    (@try_read func, $p:expr, $key:expr, $label:expr, $group:expr, $x:expr, $y:expr, $default:expr) => {
        $crate::typed_params::read_func($p, $key, || $default)
    };
    (@try_read text, $p:expr, $key:expr, $label:expr, $group:expr, $default:expr) => {
        $crate::typed_params::read_text($p, $key, $default)
    };
    (@try_read file, $p:expr, $key:expr, $label:expr, $group:expr, $desc:expr, $ext:expr) => {
        $crate::typed_params::read_text($p, $key, "")
    };

    // --- internal: infallible read ---
    (@read num, $p:expr, $key:expr, $label:expr, $group:expr, $unit:expr, $default:expr) => {
        $crate::typed_params::try_read_num($p, $key, $default).unwrap_or($default)
    };
    (@read int, $p:expr, $key:expr, $label:expr, $group:expr, $default:expr) => {
        $crate::typed_params::try_read_i64($p, $key, $default).unwrap_or($default)
    };
    (@read vec3, $p:expr, $key:expr, $label:expr, $group:expr, $unit:expr, $default:expr) => {
        $crate::typed_params::try_read_vec3($p, $key, $default).unwrap_or($default)
    };
    (@read boolean, $p:expr, $key:expr, $label:expr, $group:expr, $default:expr) => {
        $crate::typed_params::read_bool($p, $key, $default)
    };
    (@read bool, $p:expr, $key:expr, $label:expr, $group:expr, $default:expr) => {
        $crate::typed_params::read_bool($p, $key, $default)
    };
    (@read choice, $p:expr, $key:expr, $label:expr, $group:expr, $opts:expr, $default:expr) => {
        $crate::typed_params::read_choice($p, $key, $default)
    };
    (@read func, $p:expr, $key:expr, $label:expr, $group:expr, $x:expr, $y:expr, $default:expr) => {
        $crate::typed_params::read_func($p, $key, || $default)
    };
    (@read text, $p:expr, $key:expr, $label:expr, $group:expr, $default:expr) => {
        $crate::typed_params::read_text($p, $key, $default)
    };
    (@read file, $p:expr, $key:expr, $label:expr, $group:expr, $desc:expr, $ext:expr) => {
        $crate::typed_params::read_text($p, $key, "")
    };
}

pub use crate::define_params;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::comp_def::ParamKind;
    use crate::model::Project;

    const MODES: &[&str] = &["Linear", "Nonlinear"];

    define_params! {
        struct SampleParams {
            kind_mode("type"): choice("Mode", "Main", MODES, MODES[0])
                .help("Operating mode."),
            stiffness: num("Stiffness", "Main", "N/m", 1000.0)
                .when("type", &["Linear"])
                .help("Spring rate."),
            samples: int("Samples", "Numericals", 16),
            offset: vec3("Offset", "Placement", "m", [0.0, 1.0, 2.0]),
            enabled: boolean("Enabled", "Main", true),
            label: text("Label", "Main", "default"),
            profile: func("Profile", "Main", "t [s]", "N", FnSpec::Const { v: 5.0 }),
        }
    }

    #[test]
    fn param_defs_and_typed_read_roundtrip() {
        let defs = SampleParams::param_defs();
        assert_eq!(defs.len(), 7);
        assert_eq!(defs[0].key, "type");
        assert_eq!(defs[0].help, "Operating mode.");
        assert_eq!(defs[1].key, "stiffness");
        assert_eq!(defs[1].show, Some(("type", &["Linear"][..])));
        assert!(matches!(defs[1].kind, ParamKind::Num("N/m")));
        assert_eq!(defs[2].key, "samples");
        assert!(matches!(defs[2].kind, ParamKind::Int));

        let mut proj = Project::default();
        let id = proj.add("sample_dummy", [0.0, 0.0]);
        let defaults = {
            let comp = proj.comp(id).unwrap();
            let p = P { comp, project: &proj, case: 0 };
            SampleParams::try_read(&p).expect("default read")
        };
        assert_eq!(defaults.kind_mode, "Linear");
        assert_eq!(defaults.stiffness, 1000.0);
        assert_eq!(defaults.samples, 16);
        assert_eq!(defaults.offset, [0.0, 1.0, 2.0]);
        assert!(defaults.enabled);
        assert_eq!(defaults.label, "default");

        {
            let comp = proj.comp_mut(id).unwrap();
            comp.params.insert("type".into(), Value::Choice("Nonlinear".into()));
            comp.params.insert("stiffness".into(), Value::Num(2500.0));
            comp.params.insert("samples".into(), Value::Int(32));
            comp.params.insert("offset".into(), Value::Vec3([1.0, 2.0, 3.0]));
            comp.params.insert("enabled".into(), Value::Bool(false));
            comp.params.insert("label".into(), Value::Text("custom".into()));
        }

        let edited = {
            let comp = proj.comp(id).unwrap();
            let p2 = P { comp, project: &proj, case: 0 };
            SampleParams::try_read(&p2).expect("edited read")
        };
        assert_eq!(edited.kind_mode, "Nonlinear");
        assert_eq!(edited.stiffness, 2500.0);
        assert_eq!(edited.samples, 32);
        assert_eq!(edited.offset, [1.0, 2.0, 3.0]);
        assert!(!edited.enabled);
        assert_eq!(edited.label, "custom");

        // Infallible read falls back to declared default on invalid Case Setup expression
        proj.comp_mut(id).unwrap().params.insert("stiffness".into(), Value::Param("undefined_case_param".into()));
        let comp = proj.comp(id).unwrap();
        let p3 = P { comp, project: &proj, case: 0 };
        assert!(SampleParams::try_read(&p3).is_err());
        let fallback = SampleParams::read(&p3);
        assert_eq!(fallback.stiffness, 1000.0);
    }
}
