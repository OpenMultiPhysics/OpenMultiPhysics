//! wbm examples are built from components.

mod common;
use common::*;

#[test]
fn wbm_examples_are_built_from_components() {
    // no WBM example is a single Acoustics (WBM) component running a hardcoded model of the WBM
    // application: each one is a model map of physics components (an acoustic fluid domain with
    // obstacles, blocks, walls, a baffle, sources, an incident wave and microphones; or a structure
    // wired to the Acoustics analysis)
    let mut count = 0;
    for d in demos().into_iter().filter(|d| d.id.starts_with("wbm_")) {
        count += 1;
        let p = (d.build)();
        assert!(p.components.len() >= 4, "{}: only {} components on the model map", d.id, p.components.len());
        for c in p.components.iter().filter(|c| c.kind == "wbm_acoustics") {
            let mode = match c.params.get("mode") {
                Some(Value::Choice(m)) => m.as_str(),
                _ => "",
            };
            assert!(!mode.contains("example") && !mode.contains("file"), "{}: Acoustics (WBM) runs a hardcoded model ('{mode}')", d.id);
        }
        // acoustic models: the domain is wired to the analysis and every other acoustic part to something
        if p.components.iter().any(|c| c.kind == "ac_domain") {
            for c in p.components.iter().filter(|c| c.kind.starts_with("ac_") && c.kind != "ac_domain") {
                let wired = p.connections.iter().any(|x| x.a.comp == c.id || x.b.comp == c.id);
                assert!(wired, "{}: {} is not wired", d.id, c.name);
            }
            let mics = p.components.iter().filter(|c| c.kind == "ac_mic").count();
            assert!(mics >= 1, "{}: no microphone", d.id);
        }
    }
    assert!(count >= 36, "{count} WBM examples");
}
