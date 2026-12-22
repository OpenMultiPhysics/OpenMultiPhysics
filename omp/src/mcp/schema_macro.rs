//! Declarative JSON Schema builder ([`ToolSchema`]) and [`crate::mcp_tool_args!`] macro for MCP
//! tool input schemas.
//!
//! Emits the exact same JSON Schema object format as [`super::tools::obj`] (`type: "object"`,
//! `properties: {...}`, `required: [...]`, `additionalProperties: false`) while using flat
//! sequential builder calls so even large schemas like `set_study` avoid deep `json!` macro
//! recursion.

use serde_json::{Map, Value as Json, json};

/// Fluent builder for an MCP tool's JSON Schema `inputSchema` object.
///
/// Defaults to `additionalProperties: false` and an empty `required` array, matching the contract
/// enforced by [`super::tools::obj`] and [`super::tools::check_args`].
#[derive(Clone, Debug)]
pub struct ToolSchema {
    props: Map<String, Json>,
    required: Vec<String>,
    additional_properties: bool,
}

impl Default for ToolSchema {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolSchema {
    /// Creates an empty object schema with `additionalProperties: false`.
    pub fn new() -> Self {
        Self { props: Map::new(), required: Vec::new(), additional_properties: false }
    }

    /// Inserts a `string` property.
    pub fn string(mut self, name: &str, desc: &str) -> Self {
        self.props.insert(name.to_string(), json!({"type": "string", "description": desc}));
        self
    }

    /// Inserts a `string` property constrained to an explicit `enum` list.
    pub fn string_enum(mut self, name: &str, desc: &str, values: &[&str]) -> Self {
        self.props.insert(name.to_string(), json!({"type": "string", "enum": values, "description": desc}));
        self
    }

    /// Inserts a `number` property.
    pub fn number(mut self, name: &str, desc: &str) -> Self {
        self.props.insert(name.to_string(), json!({"type": "number", "description": desc}));
        self
    }

    /// Inserts an `integer` property.
    pub fn integer(mut self, name: &str, desc: &str) -> Self {
        self.props.insert(name.to_string(), json!({"type": "integer", "description": desc}));
        self
    }

    /// Inserts a `boolean` property.
    pub fn boolean(mut self, name: &str, desc: &str) -> Self {
        self.props.insert(name.to_string(), json!({"type": "boolean", "description": desc}));
        self
    }

    /// Inserts an untyped property with a description only (accepts any JSON value).
    pub fn any(mut self, name: &str, desc: &str) -> Self {
        self.props.insert(name.to_string(), json!({"description": desc}));
        self
    }

    /// Inserts a component reference property (`string` name or `integer` id).
    pub fn comp_ref(mut self, name: &str, desc: &str) -> Self {
        self.props.insert(name.to_string(), json!({"type": ["string", "integer"], "description": desc}));
        self
    }

    /// Inserts a geometry asset reference property (`string` name or `integer` id).
    pub fn geom_ref(mut self, name: &str, desc: &str) -> Self {
        self.props.insert(name.to_string(), json!({"type": ["string", "integer"], "description": desc}));
        self
    }

    /// Inserts a free-form `object` property.
    pub fn object(mut self, name: &str, desc: &str) -> Self {
        self.props.insert(name.to_string(), json!({"type": "object", "description": desc}));
        self
    }

    /// Inserts an `array` property without an `items` constraint.
    pub fn array(mut self, name: &str, desc: &str) -> Self {
        self.props.insert(name.to_string(), json!({"type": "array", "description": desc}));
        self
    }

    /// Inserts an `array` property with an explicit element schema `items`.
    pub fn array_of(mut self, name: &str, items: Json, desc: &str) -> Self {
        self.props.insert(name.to_string(), json!({"type": "array", "items": items, "description": desc}));
        self
    }

    /// Inserts a property using a pre-built JSON Schema value.
    pub fn raw(mut self, name: &str, schema: Json) -> Self {
        self.props.insert(name.to_string(), schema);
        self
    }

    /// Attaches a JSON Schema `default` field to an existing property.
    pub fn with_default(mut self, name: &str, value: Json) -> Self {
        if let Some(obj) = self.props.get_mut(name).and_then(Json::as_object_mut) {
            obj.insert("default".to_string(), value);
        }
        self
    }

    /// Marks `name` as required (preserving insertion order without duplicates).
    pub fn required(mut self, name: &str) -> Self {
        if !self.required.iter().any(|k| k == name) {
            self.required.push(name.to_string());
        }
        self
    }

    /// Marks all listed property names as required.
    pub fn required_all(mut self, names: &[&str]) -> Self {
        for name in names {
            self = self.required(name);
        }
        self
    }

    /// Merges properties from either a JSON object mapping `key -> schema` or an object schema
    /// containing a `"properties"` map.
    pub fn merge(mut self, extra: &Json) -> Self {
        let src = extra
            .get("properties")
            .and_then(Json::as_object)
            .or_else(|| extra.as_object());
        if let Some(map) = src {
            for (k, v) in map {
                self.props.insert(k.clone(), v.clone());
            }
        }
        self
    }

    /// Overrides `additionalProperties` (defaults to `false`).
    pub fn additional_properties(mut self, allow: bool) -> Self {
        self.additional_properties = allow;
        self
    }

    /// Consumes the builder and produces the JSON Schema `Value`.
    pub fn build(self) -> Json {
        json!({
            "type": "object",
            "properties": Json::Object(self.props),
            "required": self.required,
            "additionalProperties": self.additional_properties,
        })
    }
}

/// Declaratively builds an MCP tool input JSON Schema object using [`ToolSchema`].
///
/// Supported field types: `string`, `number`, `integer`, `boolean`, `array`, `array(<item>)`,
/// `object`, `any`, `comp_ref`, `geom_ref`, `enum ["a", "b"]`, `enum(slice_expr)`, and
/// `raw(<json_expr>)`. Prefix a field with `req` to add it to `required`. Append
/// `default(<json_expr>)` before `=>` to attach a JSON Schema `"default"` value.
#[macro_export]
macro_rules! mcp_tool_args {
    (@step $s:ident;) => {};
    (@step $s:ident; , $($rest:tt)*) => {
        $crate::mcp_tool_args!(@step $s; $($rest)*);
    };

    (@step $s:ident; req $k:ident : $($rest:tt)*) => {
        $crate::mcp_tool_args!(@add $s, true, stringify!($k); $($rest)*);
    };
    (@step $s:ident; req $k:literal : $($rest:tt)*) => {
        $crate::mcp_tool_args!(@add $s, true, $k; $($rest)*);
    };
    (@step $s:ident; $k:ident : $($rest:tt)*) => {
        $crate::mcp_tool_args!(@add $s, false, stringify!($k); $($rest)*);
    };
    (@step $s:ident; $k:literal : $($rest:tt)*) => {
        $crate::mcp_tool_args!(@add $s, false, $k; $($rest)*);
    };

    (@maybe_req $s:ident, true, $k:expr) => {
        $s = $s.required($k);
    };
    (@maybe_req $s:ident, false, $k:expr) => {};

    // string
    (@add $s:ident, $req:tt, $k:expr; string default($def:expr) => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.string($k, $d).with_default($k, serde_json::json!($def));
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; string => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.string($k, $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };

    // enum (literal list or slice expression)
    (@add $s:ident, $req:tt, $k:expr; enum [$($v:expr),* $(,)?] default($def:expr) => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.string_enum($k, $d, &[$($v),*]).with_default($k, serde_json::json!($def));
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; enum [$($v:expr),* $(,)?] => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.string_enum($k, $d, &[$($v),*]);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; enum($vals:expr) default($def:expr) => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.string_enum($k, $d, $vals).with_default($k, serde_json::json!($def));
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; enum($vals:expr) => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.string_enum($k, $d, $vals);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };

    // number
    (@add $s:ident, $req:tt, $k:expr; number default($def:expr) => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.number($k, $d).with_default($k, serde_json::json!($def));
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; number => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.number($k, $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };

    // integer
    (@add $s:ident, $req:tt, $k:expr; integer default($def:expr) => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.integer($k, $d).with_default($k, serde_json::json!($def));
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; integer => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.integer($k, $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };

    // boolean
    (@add $s:ident, $req:tt, $k:expr; boolean default($def:expr) => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.boolean($k, $d).with_default($k, serde_json::json!($def));
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; boolean => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.boolean($k, $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };

    // array variants
    (@add $s:ident, $req:tt, $k:expr; array(string) => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.array_of($k, serde_json::json!({"type": "string"}), $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; array(number) => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.array_of($k, serde_json::json!({"type": "number"}), $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; array(integer) => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.array_of($k, serde_json::json!({"type": "integer"}), $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; array(boolean) => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.array_of($k, serde_json::json!({"type": "boolean"}), $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; array(object) => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.array_of($k, serde_json::json!({"type": "object"}), $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; array(array(number)) => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.array_of($k, serde_json::json!({"type": "array", "items": {"type": "number"}}), $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; array($items:expr) => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.array_of($k, $items, $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; array => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.array($k, $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };

    // object / any / refs / raw
    (@add $s:ident, $req:tt, $k:expr; object => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.object($k, $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; any => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.any($k, $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; comp_ref => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.comp_ref($k, $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; geom_ref => $d:expr $(, $($rest:tt)*)?) => {
        $s = $s.geom_ref($k, $d);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };
    (@add $s:ident, $req:tt, $k:expr; raw($schema:expr) $(, $($rest:tt)*)?) => {
        $s = $s.raw($k, $schema);
        $crate::mcp_tool_args!(@maybe_req $s, $req, $k);
        $($crate::mcp_tool_args!(@step $s; $($rest)*);)?
    };

    ($($body:tt)*) => {{
        #[allow(unused_mut)]
        let mut _schema = $crate::mcp::schema_macro::ToolSchema::new();
        $crate::mcp_tool_args!(@step _schema; $($body)*);
        _schema.build()
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn macro_matches_obj_helper_output() {
        let built = crate::mcp_tool_args! {
            req path: string => "file path",
            limit: integer => "max items",
            tol: number => "tolerance [m]",
            dry_run: boolean => "preview only",
            mode: enum ["fast", "full"] => "run mode",
            tags: array(string) => "filter tags",
            pts: array(array(number)) => "coordinate pairs",
            extra: object => "extra options",
            comp: comp_ref => "component ref",
            any_val: any => "any value",
            multi: raw(json!({"type": ["string", "integer"], "description": "id or name"})),
        };
        let expected = json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "file path"},
                "limit": {"type": "integer", "description": "max items"},
                "tol": {"type": "number", "description": "tolerance [m]"},
                "dry_run": {"type": "boolean", "description": "preview only"},
                "mode": {"type": "string", "enum": ["fast", "full"], "description": "run mode"},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "filter tags"},
                "pts": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "coordinate pairs"},
                "extra": {"type": "object", "description": "extra options"},
                "comp": {"type": ["string", "integer"], "description": "component ref"},
                "any_val": {"description": "any value"},
                "multi": {"type": ["string", "integer"], "description": "id or name"}
            },
            "required": ["path"],
            "additionalProperties": false
        });
        assert_eq!(built, expected);
    }

    #[test]
    fn builder_supports_defaults_and_merge() {
        let s = ToolSchema::new()
            .string("name", "item name")
            .required("name")
            .integer("count", "iterations")
            .with_default("count", json!(10))
            .merge(&json!({"flag": {"type": "boolean", "description": "enable"}}))
            .build();
        assert_eq!(s["required"], json!(["name"]));
        assert_eq!(s["additionalProperties"], json!(false));
        assert_eq!(s["properties"]["count"]["default"], json!(10));
        assert_eq!(s["properties"]["flag"]["type"], json!("boolean"));
    }

    #[test]
    fn empty_macro_matches_empty_object_schema() {
        assert_eq!(
            crate::mcp_tool_args! {},
            json!({
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": false
            })
        );
    }
}
