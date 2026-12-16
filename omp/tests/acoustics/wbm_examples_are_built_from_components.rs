//! wbm examples are built from components.

use crate::common::*;

#[test]
fn wbm_examples_are_built_from_components() {
    // Every WBM example except the dedicated `wbm_example_models_cases` case-sweep demo (which
    // explicitly demonstrates the built-in 'WBM example model' mode) is a model map of physics
    // components (an acoustic fluid domain with obstacles, blocks, walls, a baffle, sources, an
    // incident wave and microphones; or a structure wired to the Acoustics analysis).
    let mut count = 0;
    let mut saw_cases_demo = false;
    for d in demos().into_iter().filter(|d| d.id.starts_with("wbm_")) {
        let p = (d.build)();
        if d.id == "wbm_example_models_cases" {
            saw_cases_demo = true;
            let ac = p
                .components
                .iter()
                .find(|c| c.kind == "wbm_acoustics")
                .expect("wbm_acoustics in wbm_example_models_cases");
            assert_eq!(ac.params.get("mode"), Some(&Value::Choice("WBM example model".into())));
            continue;
        }
        count += 1;
        assert!(p.components.len() >= 4, "{}: only {} components on the model map", d.id, p.components.len());
        for c in p.components.iter().filter(|c| c.kind == "wbm_acoustics") {
            let mode = match c.params.get("mode") {
                Some(Value::Choice(m)) => m.as_str(),
                _ => "",
            };
            assert!(
                !mode.contains("example") && !mode.contains("file"),
                "{}: Acoustics (WBM) runs a hardcoded model ('{mode}')",
                d.id
            );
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
    assert!(saw_cases_demo, "wbm_example_models_cases demo not registered");
    assert!(count >= 36, "{count} component-built WBM examples");
}
