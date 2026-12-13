//! `describe_component` answers for the newer component kinds: it lists the result channels (or says why none can be listed
//! before a run) with the names the solvers use. Structural check of the tool layer, no numerical reference: the strings
//! asserted are the channel names of the solvers in `omp/src/mcp/channels.rs`, so a renamed channel or a kind that fell back
//! to the generic "channels appear after the first run" hint fails here.

use omp::mcp::tools::{Local, call_tool};
use serde_json::json;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

#[test]
fn describe_component_new_kinds_channels() {
    let l = Local::new();
    // (kind, text its result-channel line must contain)
    let cases = [
        ("solid_crack_2d", "J integral"),
        ("fvm_twofluid_2d", "dispersed volume fraction mean"),
        ("vibroacoustic_cavity", "SPL at probe"),
        ("rom_thermal", "heat flow"),
        ("fe_rbe2", "reaction Fx"),
        ("bolt_pretension", "bolt force"),
        ("ctl_life_fatigue", "damage"),
        ("th_pcm", "liquid fraction"),
        ("sens_camera", "store_raw=true"),
        ("sens_radar", "detections"),
    ];
    let mut fails = vec![];
    for (kind, needle) in cases {
        match call_tool(&l, "describe_component", &json!({ "kind": kind }), &Arc::new(AtomicBool::new(false))) {
            Err(e) => fails.push(format!("{kind}: describe_component failed: {e}")),
            Ok(d) => {
                let line = d.lines().find(|ln| ln.starts_with("result channels")).unwrap_or("");
                if !line.contains(needle) {
                    fails.push(format!("{kind}: result channels line lacks '{needle}': {line}"));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
