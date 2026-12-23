//! The `mcp_tool_args!` macro and [`ToolSchema`] builder for the input schemas of tools. Both live in
//! `omp_core::ops::schema` (one definition for every front end); this module keeps the old paths.

pub use omp_core::ops::schema::ToolSchema;

/// Builds a tool input JSON Schema object (see `omp_core::mcp_tool_args!`).
#[macro_export]
macro_rules! mcp_tool_args {
    ($($body:tt)*) => {
        ::omp_core::mcp_tool_args!($($body)*)
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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

