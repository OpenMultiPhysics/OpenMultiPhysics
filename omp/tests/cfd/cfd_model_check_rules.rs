//! Model-check rules of the CFD components: each bad model must produce an issue (an error or a warning, as stated) whose
//! text contains the quoted fragment, and the neighbouring valid model must not. Structural check of
//! `omp::validate::validate` (the CFD rules live in `cfd/link.rs`); no lattice is run, so it needs no helper and no GPU.
//!
//! The rules guard against a run that would silently drop a physics: a fluid domain outside a Transient study, a free
//! surface mixed with temperature or species (not implemented in the VOF lattice), resolved heat transfer in a fluid
//! without a temperature field or with the detailed coupling (no voxelized wall), a heat interface on an adiabatic
//! body, a far-field acoustic surface in a 2D lattice, rotors in 2D, wave makers without a free surface, objects not
//! wired to a domain, and strong coupling combined with features it does not support.

use crate::common::*;
use omp::cfd::defs::{BODY_SOURCES, FSI_MODES, HEAT_MODES, INLET_MODES, PROBE_MODES};
use omp::demos::txt;
use omp::validate::validate;

const D2: &str = "2D (D2Q9, x–y plane)";
const FS: &str = "Free surface (VOF)";

fn texts(p: &Project) -> Vec<String> {
    validate(p).iter().map(|i| format!("{}{}", if i.error { "[error] " } else { "[warning] " }, i.msg)).collect()
}

/// Fails unless the check of `p` has an issue (an error when `error`, else a warning) containing `needle`.
fn expect(what: &str, p: &Project, error: bool, needle: &str) {
    let issues = validate(p);
    assert!(
        issues.iter().any(|i| i.error == error && i.msg.contains(needle)),
        "{what}: expected {} containing '{needle}', got {:#?}",
        if error { "an error" } else { "a warning" },
        texts(p)
    );
}

/// Fails if the check of `p` has any issue (error or warning) containing `needle`.
fn expect_none(what: &str, p: &Project, needle: &str) {
    assert!(
        !validate(p).iter().any(|i| i.msg.contains(needle)),
        "{what}: unexpected issue containing '{needle}', got {:#?}",
        texts(p)
    );
}

/// A fluid domain with a point probe wired to it (so that the domain is not empty), in a Transient study.
fn domain(params: &[(&str, Value)]) -> (B, u32) {
    let mut b = B::new("bad CFD model", "");
    let d = b.add("cfd_domain", "Box", 300.0, 200.0, params);
    let probe = b.add("cfd_probe", "Probe", 100.0, 200.0, &[]);
    b.con(probe, "domain", d, "objects");
    b.p.study.kind = StudyKind::Transient;
    b.p.study.t_end = 0.1;
    b.p.study.dt = 1e-3;
    (b, d)
}

fn domain_p(params: &[(&str, Value)]) -> Project {
    domain(params).0.p
}

#[test]
fn domain_runs_in_transient_studies_only() {
    let mut p = domain_p(&[]);
    expect_none("Transient study", &p, "CFD runs in the Transient study only");
    for kind in [StudyKind::Static, StudyKind::Modal] {
        p.study.kind = kind;
        expect("CFD domain outside a Transient study", &p, false, "CFD runs in the Transient study only");
    }
}

#[test]
fn free_surface_excludes_temperature_species_and_strong_coupling() {
    let vof = ("free_surface", Value::Bool(true));
    expect(
        "VOF with heat transfer",
        &domain_p(&[vof.clone(), ("thermal", Value::Bool(true))]),
        true,
        "cannot be combined with 'Heat transfer and buoyancy'",
    );
    expect(
        "VOF with a passive temperature",
        &domain_p(&[vof.clone(), ("passive_t", Value::Bool(true))]),
        true,
        "cannot be combined with 'Passive temperature field'",
    );
    expect(
        "VOF with species",
        &domain_p(&[vof.clone(), ("species", txt("N2"))]),
        true,
        "cannot be combined with 'Transported species'",
    );
    expect(
        "VOF with strong coupling",
        &domain_p(&[vof.clone(), ("fsi_iter", i(4))]),
        true,
        "cannot be combined with strong fluid–structure coupling",
    );
    expect(
        "VOF with detailed coupling for every object",
        &domain_p(&[vof.clone(), ("fsi", ch("Detailed for every object"))]),
        true,
        "cannot be combined with 'Detailed for every object'",
    );
    expect_none(
        "VOF with simplified coupling for every object and FP16S precision",
        &domain_p(&[vof.clone(), ("fsi", ch("Simplified for every object")), ("precision", ch("FP16S"))]),
        "cannot be combined",
    );
    expect(
        "VOF with an impossible contact angle",
        &domain_p(&[vof.clone(), ("contact_angle", n(200.0))]),
        true,
        "contact angle",
    );
    // the same domain without the features that clash is accepted
    let ok = domain_p(&[vof]);
    expect_none("plain VOF domain", &ok, "cannot be combined");
    expect_none("plain VOF domain", &ok, "contact angle");
    let no_vof_thermal = domain_p(&[("thermal", Value::Bool(true))]);
    expect_none(&format!("heat transfer without {FS}"), &no_vof_thermal, "cannot be combined");
}

#[test]
fn free_stream_against_no_slip_faces_and_lattice_mach_number() {
    // flow along x through x faces that are no-slip walls: the free stream cannot enter
    let walls =
        domain_p(&[("u_inf", f(FnSpec::Const { v: 1.0 })), ("dir", v3(1.0, 0.0, 0.0)), ("bc_x", ch("No-slip walls"))]);
    expect("free stream into a wall", &walls, false, "the x faces are no-slip walls");
    let open = domain_p(&[("u_inf", f(FnSpec::Const { v: 1.0 })), ("dir", v3(1.0, 0.0, 0.0))]);
    expect_none("free stream through far-field faces", &open, "no-slip walls: the flow cannot enter");
    // a reversing free stream swaps inflow and outflow faces: U(t) = sin(2 pi t / 0.1) over the 0.1 s study
    let rev = domain_p(&[("u_inf", f(FnSpec::Sine { amp: 1.0, freq: 10.0, phase: 0.0, offset: 0.0 }))]);
    expect("reversing free stream", &rev, false, "reverses");
    // lattice Mach number: the 'lattice velocity' above 0.15 loses accuracy
    expect("lattice velocity 0.25", &domain_p(&[("u_lat", n(0.25))]), false, "exceeds 0.15");
    expect_none("lattice velocity 0.1", &domain_p(&[("u_lat", n(0.1))]), "exceeds 0.15");
}

#[test]
fn objects_must_be_wired_to_a_domain() {
    let mut b = B::new("loose objects", "");
    b.add("cfd_body", "Loose body", 0.0, 0.0, &[("source", ch(BODY_SOURCES[1]))]);
    b.add("cfd_rotor", "Loose rotor", 0.0, 200.0, &[]);
    b.p.study.kind = StudyKind::Transient;
    let issues = validate(&b.p);
    let n_loose = issues
        .iter()
        .filter(|i| i.error && i.msg.contains("wire its domain interface to the objects interface"))
        .count();
    assert_eq!(n_loose, 2, "one error for the body and one for the rotor: {:#?}", texts(&b.p));
    // a domain without objects says so
    let mut e = B::new("empty domain", "");
    e.add("cfd_domain", "Box", 0.0, 0.0, &[]);
    e.p.study.kind = StudyKind::Transient;
    expect("domain with no objects", &e.p, false, "no bodies, rotors or probes are wired to the objects interface");
}

#[test]
fn body_heat_rules() {
    let body = |dom: &[(&str, Value)], heat: &str, wire_heat: bool, extra: &[(&str, Value)]| -> Project {
        let (mut b, d) = domain(dom);
        let mut params = vec![("source", ch(BODY_SOURCES[1])), ("heat", ch(heat))];
        params.extend(extra.iter().cloned());
        let body = b.add("cfd_body", "Body", 100.0, 100.0, &params);
        b.con(body, "domain", d, "objects");
        if wire_heat {
            let node = b.add("th_mass", "Node", 100.0, 0.0, &[("c", n(10.0))]);
            b.con(body, "heat", node, "node");
        }
        b.p
    };
    // resolved heat needs the temperature field of the lattice
    expect(
        "resolved heat without a temperature field",
        &body(&[], HEAT_MODES[2], false, &[]),
        true,
        "resolved heat transfer needs 'Heat transfer and buoyancy' on",
    );
    expect_none(
        "resolved heat with a temperature field",
        &body(&[("thermal", Value::Bool(true))], HEAT_MODES[2], false, &[]),
        "resolved heat transfer needs 'Heat transfer and buoyancy'",
    );
    // and the voxelized wall of the simplified coupling
    expect(
        "resolved heat with the detailed coupling",
        &body(&[("thermal", Value::Bool(true)), ("fsi", ch(FSI_MODES[2]))], HEAT_MODES[2], false, &[]),
        true,
        "resolved heat transfer needs the simplified coupling",
    );
    // a heat interface on an adiabatic body is ignored: the model check says so
    expect(
        "heat interface wired to an adiabatic body",
        &body(&[("thermal", Value::Bool(true))], HEAT_MODES[0], true, &[]),
        false,
        "the heat interface is wired but heat transfer is 'Adiabatic'",
    );
    expect_none(
        "heat interface wired to a correlation body",
        &body(&[("thermal", Value::Bool(true))], HEAT_MODES[1], true, &[]),
        "the heat interface is wired but heat transfer is 'Adiabatic'",
    );
    // a correlation body in a fluid without a temperature field: the heat leaves with the free stream at T0
    expect(
        "correlation heat in a fluid without a temperature field",
        &body(&[], HEAT_MODES[1], true, &[]),
        false,
        "its fluid has no temperature field",
    );
    expect_none(
        "correlation heat with a passive temperature",
        &body(&[("passive_t", Value::Bool(true))], HEAT_MODES[1], true, &[]),
        "its fluid has no temperature field",
    );
}

#[test]
fn far_field_surface_rotor_and_wave_maker_need_their_lattice() {
    // FW-H far-field surface in a 2D lattice
    let (mut b, d) = domain(&[("dim", ch(D2))]);
    let fwh = b.add("cfd_probe", "FW-H", 100.0, 300.0, &[("mode", ch(PROBE_MODES[1]))]);
    b.con(fwh, "domain", d, "objects");
    expect("FW-H surface in a 2D domain", &b.p, true, "the FW-H surface needs a 3D domain");
    // 3D, but a non-positive radius
    let (mut b, d) = domain(&[]);
    let fwh = b.add("cfd_probe", "FW-H", 100.0, 300.0, &[("mode", ch(PROBE_MODES[1])), ("fwh_radius", n(0.0))]);
    b.con(fwh, "domain", d, "objects");
    expect("FW-H surface of zero radius", &b.p, true, "the FW-H surface radius must be positive");
    // an observer inside the integration surface
    let (mut b, d) = domain(&[]);
    let fwh = b.add(
        "cfd_probe",
        "FW-H",
        100.0,
        300.0,
        &[
            ("pos", Value::Vec3([0.0, 0.0, 0.0])),
            ("mode", ch(PROBE_MODES[1])),
            ("fwh_radius", n(0.1)),
            ("fwh_observers", txt("0.05, 0, 0")),
        ],
    );
    b.con(fwh, "domain", d, "objects");
    expect("FW-H observer inside the surface", &b.p, true, "lies inside the surface");
    // a rotor needs a 3D lattice
    let (mut b, d) = domain(&[("dim", ch(D2))]);
    let r = b.add("cfd_rotor", "Rotor", 100.0, 300.0, &[]);
    b.con(r, "domain", d, "objects");
    expect("rotor in a 2D domain", &b.p, true, "a rotor needs a 3D CFD domain");
    // a wave maker needs the free surface
    let (mut b, d) = domain(&[]);
    let w = b.add("cfd_inlet", "Wave maker", 100.0, 300.0, &[("mode", ch(INLET_MODES[1]))]);
    b.con(w, "domain", d, "objects");
    expect("wave maker without a free surface", &b.p, true, "wave-maker mode needs 'Free surface (VOF)' enabled");
    // a liquid region needs the free surface
    let (mut b, d) = domain(&[]);
    let l = b.add("cfd_liquid", "Water", 100.0, 300.0, &[]);
    b.con(l, "domain", d, "objects");
    expect("liquid region without a free surface", &b.p, true, "does not have 'Free surface (VOF)' switched on");
    // the VOF wall-pressure loads need the free surface, an FE solid and a 3D lattice
    let (mut b, d) = domain(&[("dim", ch(D2))]);
    let body =
        b.add("cfd_body", "Wall", 100.0, 300.0, &[("source", ch(BODY_SOURCES[0])), ("vof_loads", Value::Bool(true))]);
    b.con(body, "domain", d, "objects");
    expect("VOF loads without a free surface", &b.p, true, "needs 'Free surface (VOF)' on");
    expect("VOF loads without an FE solid", &b.p, true, "needs an FE solid wired to the 'body' interface");
    expect("VOF loads in a 2D domain", &b.p, true, "needs a 3D domain");
}

#[test]
fn strong_coupling_refuses_unsupported_features() {
    let strong = |extra: &[(&str, Value)]| -> Project {
        let mut params = vec![("fsi_iter", i(4))];
        params.extend(extra.iter().cloned());
        domain_p(&params)
    };
    expect(
        "strong coupling with species",
        &strong(&[("species", txt("N2"))]),
        true,
        "does not support transported species",
    );
    expect(
        "strong coupling with a passive temperature",
        &strong(&[("passive_t", Value::Bool(true))]),
        true,
        "does not support transported species, a passive temperature or reactions",
    );
    expect_none("strong coupling of a plain domain", &strong(&[]), "does not support transported species");
    // heat transfer of a body
    let (mut b, d) = domain(&[("fsi_iter", i(4)), ("thermal", Value::Bool(true))]);
    let body = b.add("cfd_body", "Body", 100.0, 300.0, &[("source", ch(BODY_SOURCES[1])), ("heat", ch(HEAT_MODES[1]))]);
    b.con(body, "domain", d, "objects");
    expect("strong coupling with body heat transfer", &b.p, true, "does not support heat transfer of bodies");
    // the model check of a valid shipped example has none of these errors
    let ok = demo_id("cfd_cylinder_2d");
    expect_none("cfd_cylinder_2d", &ok, "cannot be combined");
    expect_none("cfd_cylinder_2d", &ok, "does not support");
    // 3D duct with parabolic inlet / pressure outlet on z-axis validates cleanly
    let duct_z = domain_p(&[
        ("dim", ch("3D (D3Q19)")),
        ("bc_x", ch("No-slip walls")),
        ("bc_y", ch("No-slip walls")),
        ("bc_z", ch("Parabolic inlet / pressure outlet")),
    ]);
    expect_none("3D duct with parabolic z faces", &duct_z, "cannot be combined");
}
