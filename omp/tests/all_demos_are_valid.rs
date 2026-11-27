//! all demos are valid: no errors, and no warnings other than the known, intended ones.

mod common;
use common::*;

/// Warnings an example may show on purpose (a part of the message). A new warning on an example is
/// either a model mistake to fix or an intended note to add here with its reason.
const EXPECTED_WARNINGS: &[(&str, &str)] = &[
    // ANCF elements are only accurate on regular meshes: the examples use rectangular / brick geometry on purpose
    ("shells_ancf", "ANCF shells assume rectangular elements"),
    ("shells_ancf_3833", "ANCF shells assume rectangular elements"),
    ("hexa_ancf", "ANCF hexahedra assume brick-shaped elements"),
    ("hexa_ancf_plastic", "ANCF hexahedra assume brick-shaped elements"),
    // the JSON vehicle runs with its default direct solver; its brakes are not the point (the tracked M113 runs with the
    // Barzilai-Borwein solver at dt = 0.5 ms, so it validates without warnings)
    ("json_vehicle", "direct solvers treat clutch / brake friction limits as rigid"),
    // bearings of the scooter act on FE nodes through a rigid connector frame
    ("nami_scooter", "acts on FEA nodes through an automatic rigid connector frame"),
];

#[test]
fn all_demos_are_valid() {
    let mut problems: Vec<String> = vec![];
    for d in demos() {
        let p = (d.build)();
        let issues = omp::validate::validate(&p);
        let errs: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(&p)).collect();
        if !errs.is_empty() {
            problems.push(format!("{}: errors {:?}", d.id, errs));
        }
        let unexpected: Vec<String> = issues
            .iter()
            .filter(|i| !i.error)
            .map(|i| i.text(&p))
            .filter(|t| !EXPECTED_WARNINGS.iter().any(|(id, part)| *id == d.id && t.contains(part)))
            .collect();
        if !unexpected.is_empty() {
            problems.push(format!("{}: unexpected model-check warnings {:?}", d.id, unexpected));
        }
    }
    assert!(problems.is_empty(), "fix the examples, or list intended warnings in EXPECTED_WARNINGS with the reason:\n{}", problems.join("\n"));
}
