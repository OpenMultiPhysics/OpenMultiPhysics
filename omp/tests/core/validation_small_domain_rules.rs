//! The model check names the problem for the smaller solver domains (material point method, welding / additive
//! process, magnetohydrodynamic duct, electrochemistry and aftertreatment, particle hydrodynamics, hydroelastic
//! contact): a wrong study kind, an attribute outside its range, a seed or domain box that does not fit, a reference to
//! a body that does not exist, and an analysis component mixed with other components that are not wired to it. Each bad
//! model must produce an issue (error or warning, as stated) containing the quoted fragment. Structural check of
//! `omp::validate::validate`, no numerical reference. The fragments are the messages of `mpm/mod.rs`, `am/mod.rs`,
//! `mhd/comps.rs`, `electrochem/comps.rs`, `sph/link.rs` and `hydroelastic/mod.rs`.

use crate::common::*;
use omp::demos::txt;
use omp::validate::validate;

fn listing(p: &Project) -> Vec<String> {
    validate(p).iter().map(|i| format!("{}{}", if i.error { "[error] " } else { "[warning] " }, i.msg)).collect()
}

/// Fails unless the check of `p` has an issue (an error when `error`, else a warning) containing `needle`.
fn expect(what: &str, p: &Project, error: bool, needle: &str) {
    let issues = validate(p);
    assert!(
        issues.iter().any(|i| i.error == error && i.msg.contains(needle)),
        "{what}: expected {} containing '{needle}', got {:#?}",
        if error { "an error" } else { "a warning" },
        listing(p)
    );
}

/// Fails when any issue of the check of `p` contains `needle`.
fn expect_absent(what: &str, p: &Project, needle: &str) {
    assert!(!validate(p).iter().any(|i| i.msg.contains(needle)), "{what}: unexpected '{needle}' in {:#?}", listing(p));
}

/// One component of `kind` with the attributes, in the given study.
fn single(kind: &str, params: &[(&str, Value)], study: StudyKind) -> Project {
    let mut b = B::new("small domain", "");
    b.add(kind, "Part", 0.0, 0.0, params);
    b.p.study.kind = study;
    b.p
}

/// The same component next to a rigid body that is not wired to it.
fn with_unwired_body(kind: &str) -> Project {
    let mut b = B::new("small domain with a body", "");
    b.add(kind, "Part", 0.0, 0.0, &[]);
    b.add("body", "Body", 0.0, 200.0, &[("mass_mode", ch("Point mass"))]);
    b.p.study.kind = StudyKind::Transient;
    b.p
}

#[test]
fn mpm_domain_rules() {
    let mpm = |params: &[(&str, Value)]| single("mpm_domain", params, StudyKind::Transient);
    expect(
        "MPM in a Static study",
        &single("mpm_domain", &[], StudyKind::Static),
        true,
        "MPM simulation requires a Transient study",
    );
    expect_absent("default MPM domain, Transient study", &mpm(&[]), "MPM simulation requires");
    for (what, key, value, needle) in [
        ("zero cell size", "dx", n(0.0), "grid cell spacing dx must be > 0 m"),
        ("negative density", "rho", n(-1.0), "density rho must be > 0 kg/m³"),
        ("zero Young's modulus", "young", n(0.0), "Young's modulus must be > 0 Pa"),
        ("Poisson ratio 0.6", "nu", n(0.6), "Poisson's ratio nu must lie in [0, 0.499)"),
        ("friction angle 95 deg", "friction_angle", n(95.0), "friction_angle must lie in [0, 89) deg"),
        ("negative hardening", "hardening", n(-1.0), "hardening must be >= 0"),
        ("negative viscosity", "viscosity", n(-1.0), "viscosity must be finite and >= 0"),
        ("CFL factor 2", "cfl", n(2.0), "CFL factor must lie in (0, 1]"),
        ("no particles per cell", "ppc", i(0), "particles per cell (ppc) must be >= 1"),
    ] {
        expect(&format!("MPM with {what}"), &mpm(&[(key, value)]), true, needle);
    }
    // seed box outside the domain box, domain box with an inverted axis
    expect(
        "MPM seed box outside the domain",
        &mpm(&[("seed_min", v3(5.0, 5.0, 5.0)), ("seed_max", v3(6.0, 6.0, 6.0))]),
        true,
        "seed box has zero overlap with domain box along x",
    );
    expect(
        "MPM domain box with an inverted x axis",
        &mpm(&[("box_max", v3(-1.0, 1.0, 1.0))]),
        true,
        "box_max[x] must be > box_min[x]",
    );
    // a grid of a billion nodes: the check refuses and asks for a larger dx
    expect(
        "MPM grid beyond the node cap",
        &mpm(&[("box_min", v3(0.0, 0.0, 0.0)), ("box_max", v3(100.0, 100.0, 100.0)), ("dx", n(0.1))]),
        true,
        "background grid exceeds 50M node cap",
    );
    expect(
        "MPM grid beyond the node cap",
        &mpm(&[("box_max", v3(100.0, 100.0, 100.0)), ("dx", n(0.1))]),
        true,
        "increase dx",
    );
    // a coupled body that does not exist
    expect(
        "MPM coupled to a missing body",
        &mpm(&[("coupled_bodies", txt("Ghost"))]),
        true,
        "coupled_bodies references unknown component 'Ghost'",
    );
}

#[test]
fn process_models_report_bad_attributes() {
    let t = StudyKind::Transient;
    expect(
        "weld with negative power",
        &single("weld_process", &[("power", n(-5.0))], t),
        true,
        "'power' must be positive (is -5)",
    );
    expect(
        "weld with efficiency 1.5",
        &single("weld_process", &[("eta", n(1.5))], t),
        true,
        "'eta' must lie in (0, 1] (is 1.5)",
    );
    expect(
        "weld with a garbled waypoint list",
        &single("weld_process", &[("waypoints", txt("garbage"))], t),
        true,
        "invalid numeric value in waypoint 'garbage'",
    );
    expect(
        "powder-bed model with no layers",
        &single("am_lpbf", &[("n_layers", i(0))], t),
        true,
        "'n_layers' must be >= 1 (is 0)",
    );
    expect(
        "powder-bed model with zero layer thickness",
        &single("am_lpbf", &[("layer_thickness", n(0.0))], t),
        true,
        "'layer_thickness' must be positive (is 0)",
    );
    expect(
        "quench model with zero radius",
        &single("am_quench", &[("radius", n(0.0))], t),
        true,
        "'radius' must be positive (is 0)",
    );
    expect(
        "moving heat source with zero speed",
        &single("heat_source_moving", &[("speed", n(0.0))], t),
        true,
        "'speed' must be positive (is 0)",
    );
}

#[test]
fn mhd_duct_rules() {
    let duct = |params: &[(&str, Value)]| single("mhd_blanket_duct", params, StudyKind::Transient);
    expect("duct with zero mass flow", &duct(&[("mass_flow", n(0.0))]), true, "'mass_flow' must be positive (got 0)");
    expect(
        "duct with a negative field",
        &duct(&[("b_field", n(-1.0))]),
        true,
        "'b_field' must not be negative (got -1)",
    );
    expect("duct with 2 axial cells", &duct(&[("n_axial", i(2))]), true, "'n_axial' must be at least 4");
    expect(
        "duct next to an unwired body",
        &with_unwired_body("mhd_blanket_duct"),
        true,
        "must either run standalone or have all other model components wired to them on the model map",
    );
}

#[test]
fn electrochemistry_rules() {
    let t = StudyKind::Transient;
    let cell = |params: &[(&str, Value)]| single("echem_fuel_cell", params, t);
    expect("fuel cell without cells", &cell(&[("n_cells", i(0))]), true, "'n_cells' must be at least 1");
    expect(
        "fuel cell with water activity 2",
        &cell(&[("water_activity", n(2.0))]),
        true,
        "'water_activity' must lie in (0, 1]",
    );
    expect(
        "fuel cell with a 99 % parasitic load",
        &cell(&[("bop_parasitic", n(0.99))]),
        true,
        "'bop_parasitic' must lie in [0, 0.95)",
    );
    expect(
        "fuel cell with j_max below j_min",
        &cell(&[("j_max", n(0.5)), ("j_min", n(1.0))]),
        true,
        "'j_max' must exceed 'j_min'",
    );
    expect(
        "fuel cell with j_max above the limit",
        &cell(&[("j_max", n(2.0)), ("j_lim", n(1.0))]),
        true,
        "'j_max' must be strictly below limiting current density 'j_lim'",
    );
    expect(
        "catalyst brick with t_max below t_min",
        &single("echem_catalyst_brick", &[("t_min", n(500.0)), ("t_max", n(400.0))], t),
        true,
        "'t_max' must exceed 't_min'",
    );
    expect(
        "sorbent with endothermic adsorption",
        &single("echem_dac_sorbent", &[("dh_ads", n(10.0))], t),
        true,
        "'dh_ads' must be negative (exothermic adsorption, J/mol)",
    );
    expect(
        "sorbent with t_des below t_ads",
        &single("echem_dac_sorbent", &[("t_ads", n(400.0)), ("t_des", n(300.0))], t),
        true,
        "desorption temperature 't_des' must exceed adsorption temperature 't_ads'",
    );
    expect(
        "cell model with dt above the duration",
        &single("echem_p2d_cell", &[("dt", n(1.0e5)), ("duration", n(10.0))], t),
        true,
        "time step 'dt' must not exceed 'duration'",
    );
    expect(
        "fuel cell next to an unwired body",
        &with_unwired_body("echem_fuel_cell"),
        true,
        "must either run standalone or have all other model components wired to them on the model map",
    );
}

#[test]
fn particle_hydrodynamics_rules() {
    let t = StudyKind::Transient;
    let domain = |params: &[(&str, Value)]| single("sph_domain", params, t);
    expect(
        "SPH smoothing ratio 0.8",
        &domain(&[("h_ratio", n(0.8))]),
        true,
        "smoothing length ratio h / Δx must lie in (1.0, 2.5]",
    );
    expect("SPH smoothing ratio 2.2", &domain(&[("h_ratio", n(2.2))]), false, "will be clamped to [1.05, 2.0]");
    expect(
        "SPH with 9 wall layers",
        &domain(&[("boundary_layers", i(9))]),
        true,
        "wall boundary layers must lie in 1..=4",
    );
    expect("SPH with CFL 2", &domain(&[("cfl", n(2.0))]), true, "CFL number must lie in (0, 1]");
    expect(
        "SPH with stride 0",
        &domain(&[("particle_stride", i(0))]),
        true,
        "stored particle stride must lie in 1..=64",
    );
    expect(
        "SPH domain with nothing in it",
        &domain(&[]),
        false,
        "no liquid region, body, inlet, or probe wired to 'objects'",
    );
    expect(
        "SPH liquid with no domain",
        &single("sph_liquid", &[], t),
        true,
        "'domain' must be wired to an SPH Fluid Domain",
    );
    // a liquid region wired to its domain removes both messages
    let mut b = B::new("sph wired", "");
    let dom = b.add("sph_domain", "Domain", 0.0, 0.0, &[]);
    let liquid = b.add("sph_liquid", "Liquid", 200.0, 0.0, &[]);
    b.con(liquid, "domain", dom, "objects");
    b.p.study.kind = t;
    expect_absent("SPH liquid wired to its domain", &b.p, "must be wired to an SPH Fluid Domain");
    expect_absent("SPH liquid wired to its domain", &b.p, "no liquid region, body, inlet, or probe wired to 'objects'");
}

#[test]
fn hydroelastic_contact_rules() {
    let contact = |params: &[(&str, Value)], study: StudyKind| single("hydroelastic_contact", params, study);
    let t = StudyKind::Transient;
    expect("contact in a Static study", &contact(&[], StudyKind::Static), false, "only active in Transient studies");
    expect(
        "contact of two missing bodies",
        &contact(&[("body_a", txt("Ghost")), ("body_b", txt("Phantom"))], t),
        true,
        "body_a 'Ghost' was not found in the model",
    );
    expect(
        "contact of two missing bodies",
        &contact(&[("body_a", txt("Ghost")), ("body_b", txt("Phantom"))], t),
        true,
        "body_b 'Phantom' was not found in the model",
    );
    expect(
        "contact of a body with itself",
        &contact(&[("body_a", txt("Ghost")), ("body_b", txt("Ghost"))], t),
        true,
        "body_a and body_b cannot be the same body 'Ghost'",
    );
    expect(
        "contact of ground with ground",
        &contact(&[("body_a", txt("ground")), ("body_b", txt("ground"))], t),
        false,
        "both body_a and body_b are ground: contact exerts no load on any moving body",
    );
    expect(
        "contact of two planes",
        &contact(&[("shape_a", ch("Plane")), ("shape_b", ch("Plane"))], t),
        false,
        "both shape_a and shape_b are infinite Planes: contact pair produces zero force",
    );
    expect(
        "contact with zero modulus",
        &contact(&[("hydro_modulus", n(0.0))], t),
        true,
        "hydro_modulus must be > 0 Pa",
    );
    expect("contact with negative friction", &contact(&[("friction", n(-1.0))], t), true, "friction must be >= 0");
}
