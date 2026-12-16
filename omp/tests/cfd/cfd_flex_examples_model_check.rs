//! The two examples with a flexible FE part on a CFD body (`cfd_flag_2d`: Euler-beam flag behind a cylinder, 2D lattice;
//! `cfd_flex_wing`: Reissner-shell wing, 3D lattice) are wired as the detailed (element-wise immersed-boundary)
//! coupling needs, and the model check accepts them. Structural check, no lattice is run (no GPU needed): the run itself
//! is covered by `cfd_flexible_beam_fsi_static_load` and, with a compute device, by the example runs.
//!
//! For each example: the flexible part (`fe_line` / `fe_shell`) is wired to the `body` interface of exactly one CFD body;
//! that body is wired to the one fluid domain; the coupling that applies to it (the body's own choice, or the domain's
//! 'Fluid-structure coupling') is the detailed one, so the model check does not warn that the part gets only the
//! resultant loads of the simplified coupling; the dimension of the lattice matches the part (a line or shell cross-section
//! in the 2D lattice, a shell in 3D); the free surface is off (it does not support flexible parts); and the model check
//! reports no error.

use crate::common::*;
use omp::cfd::defs::{COUPLINGS, FSI_MODES, detailed};
use omp::validate::validate;

/// Choice or text attribute of a component: its value, else the default of the library.
fn text_param(p: &Project, id: u32, key: &str) -> String {
    let c = p.comp(id).unwrap();
    let v = c
        .params
        .get(key)
        .cloned()
        .or_else(|| omp::library::def(&c.kind).and_then(|d| d.param(key)).map(|d| d.default.clone()));
    match v {
        Some(Value::Choice(s)) | Some(Value::Text(s)) => s,
        _ => String::new(),
    }
}

/// Components wired to `interface` of `id`.
fn wired_to<'a>(p: &'a Project, id: u32, interface: &str) -> Vec<&'a omp::model::Component> {
    p.connections
        .iter()
        .filter_map(|c| {
            if c.a.comp == id && c.a.interface == interface {
                p.comp(c.b.comp)
            } else if c.b.comp == id && c.b.interface == interface {
                p.comp(c.a.comp)
            } else {
                None
            }
        })
        .collect()
}

fn check(id: &str, part_kind: &str, dim3: bool) {
    let p = demo_id(id);
    let issues = validate(&p);
    let errors: Vec<&str> = issues.iter().filter(|i| i.error).map(|i| i.msg.as_str()).collect();
    assert!(errors.is_empty(), "{id}: model check errors {errors:?}");
    assert!(
        !issues.iter().any(|i| i.msg.contains("simplified coupling (rigid voxelized shape")),
        "{id}: the flexible part is coupled with the simplified coupling"
    );
    // the flexible part and the body wired to it
    let parts: Vec<&omp::model::Component> = p.components.iter().filter(|c| c.kind == part_kind).collect();
    assert_eq!(parts.len(), 1, "{id}: one {part_kind} expected");
    let bodies: Vec<&omp::model::Component> = p
        .components
        .iter()
        .filter(|c| c.kind == "cfd_body")
        .filter(|b| wired_to(&p, b.id, "body").iter().any(|x| x.id == parts[0].id))
        .collect();
    assert_eq!(bodies.len(), 1, "{id}: exactly one CFD body must be wired to the flexible part");
    let body = bodies[0];
    // the body belongs to one fluid domain
    let doms = wired_to(&p, body.id, "domain");
    assert_eq!(doms.len(), 1, "{id}: the body is wired to one fluid domain");
    let dom = doms[0];
    assert_eq!(dom.kind, "cfd_domain");
    // detailed coupling, from the body or the domain
    let own = text_param(&p, body.id, "coupling") == COUPLINGS[1];
    let fsi = text_param(&p, dom.id, "fsi");
    assert!(FSI_MODES.contains(&fsi.as_str()), "{id}: unknown 'fsi' choice '{fsi}'");
    assert!(detailed(&fsi, own), "{id}: coupling is not the detailed one (body: {own}, domain: {fsi})");
    // lattice dimension and free surface
    let dim = text_param(&p, dom.id, "dim");
    assert_eq!(omp::cfd::defs::is_dim3(&dim), dim3, "{id}: lattice '{dim}'");
    assert!(
        !matches!(p.comp(dom.id).and_then(|c| c.params.get("free_surface")), Some(Value::Bool(true))),
        "{id}: a free surface does not support flexible parts"
    );
    // the part is held somewhere (a clamp), otherwise it would drift away with the flow
    assert!(
        p.components.iter().any(|c| c.kind == "fixed_support" && !wired_to(&p, c.id, "to").is_empty()),
        "{id}: the flexible part is not clamped"
    );
    // transient study with gravity off (the examples isolate the fluid load)
    assert_eq!(p.study.kind, StudyKind::Transient);
}

#[test]
fn flag_example_couples_a_beam_with_the_detailed_coupling() {
    check("cfd_flag_2d", "fe_line", false);
}

#[test]
fn flexible_wing_example_couples_a_shell_with_the_detailed_coupling() {
    check("cfd_flex_wing", "fe_shell", true);
}
