//! Grid refinement around a body that moves (2D lattice, `omp-lbm`): the refinement box is fixed in the lattice and
//! sized for the path of the body, which moves on the level inside it. A cylinder of D = 10 mm (16 cells) coasts at
//! 0.06 m/s through still air.
//! 1. Size of the box. With 'Refinement travel' L the box holds the circle the body can turn in (radius 8 cells), L on
//!    every side and the margin of the domain (half a diameter, 8 cells): 2·(8 + L/Δx + 8) cells in each direction,
//!    rounded outwards to the cells of the lattice. L = 30 mm (48 cells) gives 128 cells; the automatic value is one
//!    diameter (16 cells), which gives 64 cells. A body set to 'No refinement' gets no box.
//! 2. A body that stays inside its box keeps the level to the end of the run (0.4 s, 24 mm of path with L = 30 mm).
//! 3. A body that leaves its box (L = 5 mm: the box is 48 cells wide and the body is 3 cells from its face after 13
//!    cells of path, 0.135 s) turns the refinement off: the run log says so once, with the time and the object, and
//!    the result channel 'refinement levels' falls from 1 to 0. The run goes on on the base lattice.
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;

const U: f64 = 0.06;
const D: f64 = 0.01;
const DX: f64 = 0.2 / 320.0;

/// The cylinder moving at −U through still air (domain 0.2 m × 0.16 m, 320 × 256 cells) for `t_end`, with the given
/// attributes of the `cfd_body`.
fn coasting(body: &[(&'static str, Value)], t_end: f64) -> CaseResult {
    let mut b = B::new("Moving cylinder in a refinement box", "");
    let dom = b.add(
        "cfd_domain",
        "Still air",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(320)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("u_ref", n(U)),
            ("frame_px", i(16)),
        ],
    );
    b.set_geom(dom, rect_asset("Still air", [0.0, 0.0], [0.2, 0.16], 0.0));
    let mover = b.add("body", "Mover", 0.0, 200.0, &[("mass", n(1e6)), ("pos", v3(0.04, 0.0, 0.0)), ("vel", v3(-U, 0.0, 0.0))]);
    b.set_geom(mover, cyl_asset("Mover", [0.0, 0.0, -0.5], [0.0, 0.0, 0.5], 0.5 * D));
    let mut attrs = vec![("source", ch("Wired body")), ("u_max", n(U))];
    attrs.extend_from_slice(body);
    let cyl = b.add("cfd_body", "Moving", 0.0, 100.0, &attrs);
    b.con(cyl, "body", mover, "frame");
    b.con(cyl, "domain", dom, "objects");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = 5e-3;
    run(&p, 0)
}

/// Width of the refinement box in x and y (base cells), from the line of the run log `refinement box [l, h) × [l, h)`.
fn box_cells(r: &CaseResult) -> Option<[f64; 2]> {
    let line = r.log.iter().find(|l| l.contains("refinement box ["))?;
    let mut w = line.split('[').skip(1).filter_map(|s| {
        let mut it = s.split(')').next()?.split(',').map(|x| x.trim().parse::<f64>());
        Some(it.nth(1)?.ok()? - s.split(',').next()?.trim().parse::<f64>().ok()?)
    });
    Some([w.next()?, w.next()?])
}

fn switch_off_lines(r: &CaseResult) -> Vec<&String> {
    r.log.iter().filter(|l| l.contains("refinement turned off") || l.contains("refinement off")).collect()
}

#[test]
fn refinement_box_holds_the_travel_of_a_moving_body() {
    if !crate::common::require_lbm() {
        return;
    }
    let half = 0.5 * D / DX; // 8 cells: radius, and the margin of half a diameter
    for (what, travel, travel_cells) in [("travel 30 mm", Some(0.03), 48.0), ("automatic travel", None, D / DX)] {
        let attrs: Vec<(&'static str, Value)> = travel.map(|l| vec![("refine_travel", n(l))]).unwrap_or_default();
        let r = coasting(&attrs, if travel.is_some() { 0.4 } else { 0.02 });
        let w = box_cells(&r).unwrap_or_else(|| panic!("{what}: no refinement box in the run log: {:#?}", r.log));
        let expect = 2.0 * (half + travel_cells + half);
        measure(&format!("box_cells_x_{}", what.replace(' ', "_")), w[0], expect);
        for (axis, wk) in ["x", "y"].iter().zip(w) {
            // the box is rounded outwards to whole cells on both sides
            assert!(wk >= expect && wk <= expect + 4.0, "{what}: box of {wk} cells in {axis}, expected {expect} to {}", expect + 4.0);
        }
        if travel.is_none() {
            assert!(r.log.iter().any(|l| l.contains("of travel") && l.contains("automatic")), "{what}: the log does not name the automatic travel");
        }
        // the body stays inside: one level to the end, and no switch-off
        let levels = channel(&r, "Still air", "refinement levels");
        assert_eq!(*levels.last().unwrap(), 1.0, "{what}: refinement levels at the end");
        assert!(switch_off_lines(&r).is_empty(), "{what}: refinement turned off: {:?}", switch_off_lines(&r));
    }
    let r = coasting(&[("refine", ch("No refinement"))], 0.02);
    assert!(box_cells(&r).is_none(), "'No refinement': a box was sent");
    assert!(!r.log.iter().any(|l| l.contains("level(s)")), "'No refinement': the helper runs a level");
}

#[test]
fn body_that_leaves_its_box_turns_the_refinement_off_with_one_warning() {
    if !crate::common::require_lbm() {
        return;
    }
    let r = coasting(&[("refine_travel", n(0.005))], 0.4);
    let w = box_cells(&r).unwrap_or_else(|| panic!("no refinement box in the run log: {:#?}", r.log));
    assert!(w[0] >= 48.0 && w[0] <= 52.0, "box of {} cells in x, expected 48 to 52", w[0]);
    let levels = channel(&r, "Still air", "refinement levels");
    assert_eq!(levels[1], 1.0, "refinement levels at the start");
    assert_eq!(*levels.last().unwrap(), 0.0, "refinement levels at the end");
    let off = switch_off_lines(&r);
    assert_eq!(off.len(), 1, "switch-off lines in the run log: {off:#?}");
    let line = off[0];
    assert!(line.contains("warning") && line.contains("Moving") && line.contains("Refinement travel"), "{line}");
    // the body is 3 cells from the face of its box after (24 - 8 - 3) cells of path, up to 2 more with the rounding of
    // the box: 0.135 to 0.16 s, noticed at the end of that coupling step
    let t_off = line
        .split("t = ")
        .nth(1)
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or_else(|| panic!("no time in: {line}"));
    measure("switch_off_time", t_off, 13.0 * DX / U);
    assert!((0.12..0.2).contains(&t_off), "refinement turned off at t = {t_off} s, expected about 0.14 s");
    // the run goes on to its end on the base lattice
    assert!((r.time.last().unwrap() - 0.4).abs() < 1e-9, "the run stopped at t = {}", r.time.last().unwrap());
    let fx = channel(&r, "Moving", "force x");
    assert!(fx.iter().all(|x| x.is_finite()) && *fx.last().unwrap() > 0.0, "drag on the moving body at the end: {:?}", fx.last());
}
