//! Every example source file in `src/demos` (and `src/demos/wbm`) is registered in `demos/mod.rs` under its file stem,
//! apart from the helper modules (`mod`, `layout*`, `engine_kit`). Structural check, no numerical reference.

use crate::common::*;
use std::collections::HashSet;

#[test]
fn every_example_file_is_registered() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/demos");
    let ids: HashSet<&str> = demos().iter().map(|d| d.id).collect();
    for sub in ["", "wbm"] {
        for e in std::fs::read_dir(dir.join(sub)).expect("demos folder") {
            let path = e.expect("entry").path();
            if path.extension().and_then(|x| x.to_str()) != Some("rs") {
                continue;
            }
            let stem = path.file_stem().and_then(|x| x.to_str()).unwrap_or("").to_string();
            if matches!(stem.as_str(), "mod" | "layout" | "layout_flow" | "layout_hand" | "engine_kit") {
                continue;
            }
            assert!(ids.contains(stem.as_str()), "src/demos/{sub}/{stem}.rs is not registered in demos/mod.rs");
        }
    }
}
