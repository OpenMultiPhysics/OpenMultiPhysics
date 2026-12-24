//! Per-object wall option of the lattice Boltzmann solver (`omp-lbm`): `cfd_body` and `cfd_rotor` carry a `wall`
//! choice ("Domain setting", "Precise (interpolated)", "Voxel staircase") next to the domain switch `precise_walls`.
//! The rule (Bouzidi, Firdaouss and Lallemand, Phys. Fluids 13, 2001, for the interpolated link; the half-way wall
//! otherwise) is: an object gets interpolated walls when the domain switch is on and the object does not ask for the
//! staircase. A domain switch that is off wins over an object that asks for "Precise (interpolated)" (the run warns).
//!
//! Observables: the domain channel "precise wall links" (the number of fluid-solid links with an interpolated wall,
//! 0 when every object is a staircase; the channel is hidden while the domain switch is off) and, on the fixed
//! cylinders, the drag. The runs are deterministic: two identical runs agree to six digits, so a model that must
//! reproduce another is compared to 1e-3 relative, while the wall treatment itself moves the drag by 3 to 4 %.
//! Only link counts are asserted for the rotor: forces on moving curved walls are not pinned here.
//!
//! Cases (all fixed 2D cylinder D = 10 mm at 16 cells/D, Re = 100, 2.5 s, mean over t >= 1.5 s, except the rotor):
//! 1. domain precise + body "Voxel staircase" reproduces the domain-staircase drag (1.3041, links 0) and not the
//!    precise one (1.2496, 156 links, 4.2 % lower);
//! 2. domain staircase + body "Precise (interpolated)" is overridden by the domain: staircase drag, 0 links, warning;
//! 3. domain precise + body "Precise (interpolated)" is the default: same drag, same 156 links;
//! 4. two identical cylinders in one domain, one staircase and one precise: 156 of the 312 links, each cylinder's
//!    drag follows its own wall mode (within 0.5 % of the run where both have that mode, observed) and differs by
//!    4 % from the other mode;
//! 5. the resolved-blade rotor (coarse 50-cell lattice, 0.02 s): 7535 links by default, 0 with the rotor's own
//!    "Voxel staircase", 0 and a warning with the domain switch off and the rotor asking for "Precise (interpolated)".
//!
//! Skipped when `omp-lbm` is not installed or finds no compute device.

use crate::common::*;

/// "precise wall links" of the domain at the end of the run; 0 when the channel is hidden (domain switch off).
fn links(r: &CaseResult, dom: &str) -> f64 {
    r.channels
        .iter()
        .position(|c| c.comp == dom && c.name == "precise wall links")
        .map(|k| *r.data[k].last().unwrap())
        .unwrap_or(0.0)
}

/// Mean of a channel over t >= t0.
fn mean_from_t(r: &CaseResult, comp: &str, name: &str, t0: f64) -> f64 {
    let v = channel(r, comp, name);
    let k0 = r.time.iter().position(|t| *t >= t0).unwrap();
    v[k0..].iter().sum::<f64>() / (v.len() - k0) as f64
}

fn warned_overridden(r: &CaseResult) -> bool {
    r.log.iter().any(|l| l.contains("'Wall' = Precise (interpolated) is overridden by the domain's 'Precise walls'"))
}

/// The fixed cylinder of the example `cfd_cylinder_2d` (Re = 100, 16 cells/D), a short run.
fn cylinder() -> Project {
    let mut p = demo_id("cfd_cylinder_2d");
    set_attr(&mut p, "cfd_domain", "frame_px", i(32));
    p.study.t_end = 2.5;
    p
}

#[test]
fn body_wall_option_overrides_the_domain_setting() {
    if !crate::common::require_lbm() {
        return;
    }
    let cd = |r: &CaseResult| mean_from_t(r, "Cylinder", "drag coefficient C_d", 1.5);

    // the domain switch alone: precise (the default) and staircase
    let r_precise = run(&cylinder(), 0);
    let mut p = cylinder();
    set_attr(&mut p, "cfd_domain", "precise_walls", b(false));
    let r_stair = run(&p, 0);
    let (cd_precise, cd_stair) = (cd(&r_precise), cd(&r_stair));
    let n_precise = links(&r_precise, "Wind tunnel");
    measure("domain_precise_cd", cd_precise, cd_stair);
    assert!(n_precise > 100.0, "precise domain: {n_precise} precise wall links");
    assert_eq!(links(&r_stair, "Wind tunnel"), 0.0, "staircase domain: precise wall links");
    // the wall treatment is a visible effect on this drag (observed 4.2 % at 2.5 s: 1.2496 against 1.3041)
    assert!(rel(cd_precise, cd_stair) > 0.02, "precise {cd_precise} vs staircase {cd_stair}: no wall effect to override");

    // 1. domain precise, the body asks for the staircase: the staircase result of the domain switch
    let mut p = cylinder();
    set_attr(&mut p, "cfd_body", "wall", ch("Voxel staircase"));
    let r = run(&p, 0);
    measure("body_staircase_in_precise_domain_cd", cd(&r), cd_stair);
    assert_eq!(links(&r, "Wind tunnel"), 0.0, "body 'Voxel staircase' in a precise domain: precise wall links");
    assert_rel_below(cd(&r), cd_stair, 1e-3, "body 'Voxel staircase' in a precise domain vs domain staircase");
    assert!(rel(cd(&r), cd_precise) > 0.02, "the staircase body still gives the precise drag {}", cd(&r));

    // 2. domain staircase, the body asks for interpolated walls: the domain switch wins and the run says so
    let mut p = cylinder();
    set_attr(&mut p, "cfd_domain", "precise_walls", b(false));
    set_attr(&mut p, "cfd_body", "wall", ch("Precise (interpolated)"));
    let r = run(&p, 0);
    measure("body_precise_in_staircase_domain_cd", cd(&r), cd_stair);
    assert_eq!(links(&r, "Wind tunnel"), 0.0, "body 'Precise (interpolated)' in a staircase domain: precise wall links");
    assert_rel_below(cd(&r), cd_stair, 1e-3, "body 'Precise (interpolated)' in a staircase domain vs domain staircase");
    assert!(warned_overridden(&r), "no warning that the domain switch overrides the body: {:?}", r.log);

    // 3. domain precise, the body asks for interpolated walls: the default
    let mut p = cylinder();
    set_attr(&mut p, "cfd_body", "wall", ch("Precise (interpolated)"));
    let r = run(&p, 0);
    measure("body_precise_in_precise_domain_cd", cd(&r), cd_precise);
    assert_eq!(links(&r, "Wind tunnel"), n_precise, "body 'Precise (interpolated)': precise wall links");
    assert_rel_below(cd(&r), cd_precise, 1e-3, "body 'Precise (interpolated)' in a precise domain vs default");
    assert!(!warned_overridden(&r), "warning without a conflict: {:?}", r.log);
}

/// Two identical cylinders at y = ±30 mm of one 400 × 160 mm tunnel (16 cells/D), each with its own wall option.
fn two_cylinders(wall_a: &str, wall_b: &str) -> Project {
    let mut bld = B::new("Two cylinders, one wall option each", "");
    let dom = bld.add(
        "cfd_domain",
        "Wind tunnel",
        320.0,
        260.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(640)),
            ("u_inf", f(FnSpec::Const { v: 0.15 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("frame_px", i(32)),
            // 16 cells/D at the walls: a refinement box would halve the difference between the two wall kinds
            ("refine", b(false)),
        ],
    );
    bld.set_geom(dom, rect_asset("Wind tunnel", [0.0, 0.0], [0.4, 0.16], 0.0));
    for (name, y, wall) in [("Cylinder A", 0.03, wall_a), ("Cylinder B", -0.03, wall_b)] {
        let c = bld.add(
            "cfd_body",
            name,
            120.0,
            if y > 0.0 { 60.0 } else { 160.0 },
            &[("source", ch("Geometry asset")), ("wall", ch(wall))],
        );
        bld.set_geom(c, circle_asset(name, [-0.1, y], 0.005));
        bld.con(c, "domain", dom, "objects");
    }
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 2.5;
    p.study.dt = 5e-3;
    p.study.out_dt = 0.02;
    p
}

#[test]
fn bodies_of_one_domain_take_their_own_wall_option() {
    if !crate::common::require_lbm() {
        return;
    }
    let fx = |r: &CaseResult, c: &str| mean_from_t(r, c, "force x", 1.5);
    let both_default = run(&two_cylinders("Domain setting", "Domain setting"), 0);
    let both_stair = run(&two_cylinders("Voxel staircase", "Voxel staircase"), 0);
    // A asks for the staircase, B for interpolated walls
    let mixed = run(&two_cylinders("Voxel staircase", "Precise (interpolated)"), 0);

    // one cylinder has half of the interpolated links of the pair (the two are mirror images in the lattice)
    let n_both = links(&both_default, "Wind tunnel");
    let n_mixed = links(&mixed, "Wind tunnel");
    assert!(n_both > 200.0, "two precise cylinders: {n_both} links");
    assert_rel_below(n_mixed, 0.5 * n_both, 0.02, "links with one staircase cylinder vs half of the pair");
    assert_eq!(links(&both_stair, "Wind tunnel"), 0.0, "two staircase cylinders: links");

    // each cylinder's drag follows its own wall mode, up to the 0.5 % of the other cylinder's wake (observed)
    let (a_mixed, b_mixed) = (fx(&mixed, "Cylinder A"), fx(&mixed, "Cylinder B"));
    let (a_stair, b_precise) = (fx(&both_stair, "Cylinder A"), fx(&both_default, "Cylinder B"));
    let (a_precise, b_stair) = (fx(&both_default, "Cylinder A"), fx(&both_stair, "Cylinder B"));
    measure("mixed_a_staircase_force", a_mixed, a_stair);
    measure("mixed_b_precise_force", b_mixed, b_precise);
    assert_rel_below(a_mixed, a_stair, 0.015, "cylinder A (staircase) beside a precise one vs both staircase");
    assert_rel_below(b_mixed, b_precise, 0.015, "cylinder B (precise) beside a staircase one vs both precise");
    // and the wall mode matters: 3.7 % and 4.1 % observed
    assert!(rel(a_mixed, a_precise) > 0.02, "cylinder A force {a_mixed} N is that of a precise wall ({a_precise} N)");
    assert!(rel(b_mixed, b_stair) > 0.02, "cylinder B force {b_mixed} N is that of a staircase wall ({b_stair} N)");
}

/// The resolved-blade propeller of `cfd_rotor_models_cases` on a coarse lattice (50 cells across the diameter, 0.02 s).
/// The loads of such a lattice are not meaningful; the test reads the wall links only.
fn propeller() -> Project {
    let mut p = demo_id("cfd_rotor_models_cases");
    set_attr(&mut p, "cfd_rotor", "model", ch("Resolved blades (re-voxelized mesh)"));
    set_attr(&mut p, "cfd_domain", "cells", i(101));
    set_attr(&mut p, "cfd_domain", "frame_px", i(32));
    set_attr(&mut p, "cfd_domain", "vol_cells", i(0));
    p.study.t_end = 0.02;
    p
}

#[test]
fn rotor_wall_option_overrides_the_domain_setting() {
    if !crate::common::require_lbm() {
        return;
    }
    let dom = "Test section";
    let r_default = run(&propeller(), 0);
    let n_default = links(&r_default, dom);
    // 7535 observed at this lattice
    assert!(n_default > 1000.0, "precise domain: {n_default} precise wall links on the blades");

    // the rotor asks for the staircase in a precise domain
    let mut p = propeller();
    set_attr(&mut p, "cfd_rotor", "wall", ch("Voxel staircase"));
    let r = run(&p, 0);
    assert_eq!(links(&r, dom), 0.0, "rotor 'Voxel staircase' in a precise domain: precise wall links");

    // the rotor asks for interpolated walls in a precise domain: the default
    let mut p = propeller();
    set_attr(&mut p, "cfd_rotor", "wall", ch("Precise (interpolated)"));
    let r = run(&p, 0);
    assert_eq!(links(&r, dom), n_default, "rotor 'Precise (interpolated)': precise wall links");
    assert!(!warned_overridden(&r), "warning without a conflict: {:?}", r.log);

    // the domain switch is off and wins over the rotor
    let mut p = propeller();
    set_attr(&mut p, "cfd_domain", "precise_walls", b(false));
    set_attr(&mut p, "cfd_rotor", "wall", ch("Precise (interpolated)"));
    let r = run(&p, 0);
    assert_eq!(links(&r, dom), 0.0, "rotor 'Precise (interpolated)' in a staircase domain: precise wall links");
    assert!(warned_overridden(&r), "no warning that the domain switch overrides the rotor: {:?}", r.log);
}
