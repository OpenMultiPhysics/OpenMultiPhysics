//! Grid refinement around a body that moves (2D lattice, `omp-lbm`). A cylinder of D = 10 mm (16 cells) coasts at
//! 0.06 m/s (96 cells/s) through still air in a box of 320 × 256 cells and moves on the refinement level.
//! 1. Fixed box. With an explicit 'Refinement travel' L the box is fixed in the lattice and holds the circle the body
//!    can turn in (radius 8 cells), L on every side and the margin of the domain (half a diameter, 8 cells):
//!    2·(8 + L/Δx + 8) cells in each direction, rounded outwards to the cells of the lattice. L = 30 mm (48 cells)
//!    gives 128 cells, and the body keeps its level over 0.4 s (24 mm of path). A body set to 'No refinement' gets no
//!    box.
//! 2. A body that leaves its fixed box (L = 5 mm: the box is 48 cells wide and the body is 3 cells from its face after
//!    13 cells of path, 0.135 s) turns the refinement off: the run log says so once, with the time and the object, and
//!    the result channel 'refinement levels' falls from 1 to 0. The run goes on on the base lattice.
//! 3. Following box. With the automatic travel the box has no travel (2·(8 + 8) = 32 cells) and follows the body by
//!    whole cells: over 1.5 s the body covers 144 cells, four and a half box widths, the level stays to the end, and
//!    the run log counts the shifts (144, one per cell of path, within 2).
//! 4. A following box stops at the lattice: it keeps 4 cells from the far-field face, so it stops when the body is
//!    20 cells from the face (2.125 s), and the refinement turns off when the body is 3 cells from the face of the
//!    stopped box, 5 cells of path later (2.18 s). The run log has one line for each.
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
    let r = coasting(&[("refine_travel", n(0.03))], 0.4);
    let w = box_cells(&r).unwrap_or_else(|| panic!("no refinement box in the run log: {:#?}", r.log));
    let expect = 2.0 * (half + 48.0 + half);
    measure("box_cells_x_travel_30_mm", w[0], expect);
    for (axis, wk) in ["x", "y"].iter().zip(w) {
        // the box is rounded outwards to whole cells on both sides
        assert!(wk >= expect && wk <= expect + 4.0, "box of {wk} cells in {axis}, expected {expect} to {}", expect + 4.0);
    }
    assert!(!r.log.iter().any(|l| l.contains("the box follows")), "a box with an explicit travel follows the body");
    // the body stays inside: one level to the end, and no switch-off
    let levels = channel(&r, "Still air", "refinement levels");
    assert_eq!(*levels.last().unwrap(), 1.0, "refinement levels at the end");
    assert!(switch_off_lines(&r).is_empty(), "refinement turned off: {:?}", switch_off_lines(&r));

    let r = coasting(&[("refine", ch("No refinement"))], 0.02);
    assert!(box_cells(&r).is_none(), "'No refinement': a box was sent");
    assert!(!r.log.iter().any(|l| l.contains("level(s)")), "'No refinement': the helper runs a level");
}

/// Number of shifts of a following box, from the line of the run log `the box shifted N time(s) with ...`.
fn shifts(r: &CaseResult) -> Option<f64> {
    let line = r.log.iter().find(|l| l.contains("the box shifted "))?;
    line.split("the box shifted ").nth(1)?.split_whitespace().next()?.parse().ok()
}

#[test]
fn refinement_box_follows_a_body_with_automatic_travel() {
    if !crate::common::require_lbm() {
        return;
    }
    let half = 0.5 * D / DX;
    let r = coasting(&[], 1.5);
    let w = box_cells(&r).unwrap_or_else(|| panic!("no refinement box in the run log: {:#?}", r.log));
    let expect = 2.0 * (half + half);
    measure("following_box_cells_x", w[0], expect);
    for (axis, wk) in ["x", "y"].iter().zip(w) {
        assert!(wk >= expect && wk <= expect + 4.0, "following box of {wk} cells in {axis}, expected {expect} to {}", expect + 4.0);
    }
    assert!(r.log.iter().any(|l| l.contains("the box follows Moving")), "the run log does not say that the box follows: {:#?}", r.log);
    // 1.5 s at 96 cells/s: 144 cells of path, with the level to the end
    let levels = channel(&r, "Still air", "refinement levels");
    assert_eq!(*levels.last().unwrap(), 1.0, "refinement levels at the end");
    assert!(switch_off_lines(&r).is_empty(), "refinement turned off: {:?}", switch_off_lines(&r));
    assert!(!r.log.iter().any(|l| l.contains("stopped following")), "the box stopped following");
    let n_shifts = shifts(&r).unwrap_or_else(|| panic!("no shift count in the run log: {:#?}", r.log));
    measure("following_box_shifts", n_shifts, 144.0);
    assert!((n_shifts - 144.0).abs() <= 2.0, "{n_shifts} shifts for 144 cells of path");
    let fx = channel(&r, "Moving", "force x");
    assert!(fx.iter().all(|x| x.is_finite()) && *fx.last().unwrap() > 0.0, "drag on the moving body at the end: {:?}", fx.last());
}

#[test]
fn following_box_stops_at_the_lattice_face_and_the_log_says_so() {
    if !crate::common::require_lbm() {
        return;
    }
    // the body starts 224 cells from the face it moves towards and ends 5 cells (centre: 13 cells) from it
    let r = coasting(&[], 2.2);
    let time_of = |line: &str| {
        line.split("t = ").nth(1).and_then(|s| s.split_whitespace().next()).and_then(|s| s.parse::<f64>().ok()).unwrap_or_else(|| panic!("no time in: {line}"))
    };
    let stopped: Vec<&String> = r.log.iter().filter(|l| l.contains("the refinement box stopped following")).collect();
    assert_eq!(stopped.len(), 1, "lines about the box that stops following: {stopped:#?}");
    assert!(stopped[0].contains("warning") && stopped[0].contains("Moving"), "{}", stopped[0]);
    let t_stop = time_of(stopped[0]);
    measure("following_stops_at", t_stop, (224.0 - 20.0) / 96.0);
    assert!((2.0..2.2).contains(&t_stop), "the box stopped following at t = {t_stop} s, expected about 2.125 s");
    let off = switch_off_lines(&r);
    assert_eq!(off.len(), 1, "switch-off lines in the run log: {off:#?}");
    let t_off = time_of(off[0]);
    assert!(t_off >= t_stop && t_off <= 2.2 + 1e-9, "refinement off at t = {t_off} s, after the stop at {t_stop} s");
    assert!(!off[0].contains("Increase 'Refinement travel'"), "the remedy of a fixed box on a following box: {}", off[0]);
    assert_eq!(*channel(&r, "Still air", "refinement levels").last().unwrap(), 0.0, "refinement levels at the end");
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
