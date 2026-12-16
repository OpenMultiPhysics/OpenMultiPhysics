//! Every example source file under `omp-demos/src/<domain>/` is registered in its domain `mod.rs`
//! (and wired into `omp-demos/src/lib.rs`) under its file stem, apart from helper modules without a
//! `pub fn build()` entry point. Structural check, no numerical reference.

use crate::common::*;
use std::collections::HashSet;

#[test]
fn every_example_file_is_registered() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../omp-demos/src");
    let ids: HashSet<&str> = demos().iter().map(|d| d.id).collect();
    let mut stack = vec![dir.clone()];
    while let Some(cur) = stack.pop() {
        for e in std::fs::read_dir(&cur).expect("omp-demos/src folder") {
            let path = e.expect("entry").path();
            if path.is_dir() {
                if path.file_name().and_then(|x| x.to_str()) == Some("expected") {
                    continue;
                }
                stack.push(path);
                continue;
            }
            if path.extension().and_then(|x| x.to_str()) != Some("rs") {
                continue;
            }
            let stem = path.file_stem().and_then(|x| x.to_str()).unwrap_or("").to_string();
            if matches!(
                stem.as_str(),
                "lib"
                    | "mod"
                    | "prelude"
                    | "layout"
                    | "layout_flow"
                    | "layout_hand"
                    | "engine_kit"
                    | "rom_kit"
                    | "expected"
            ) {
                continue;
            }
            let src = std::fs::read_to_string(&path).unwrap_or_default();
            if !src.contains("pub fn build()") {
                continue;
            }
            let rel = path.strip_prefix(&dir).unwrap_or(&path);
            assert!(
                ids.contains(stem.as_str()),
                "omp-demos/src/{} is not registered in omp-demos/src/lib.rs",
                rel.display()
            );
        }
    }
}
