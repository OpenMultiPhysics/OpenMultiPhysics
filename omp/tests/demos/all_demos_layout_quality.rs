//! Layout quality of the example model maps. A map must be easy to follow: no box covers another box, no line runs
//! through a box it does not connect, and no name label sits on a box or another label.
//!
//! The measures are those of `layout_flow::quality`, which mirror the geometry the canvas draws (box rectangles, name
//! labels under the boxes, the polyline of every connection). Every example, as the library builds it (arranged and
//! hand-tuned), must show zero box overlaps. Lines through boxes and label collisions are held by a ratchet: the lists
//! below name the examples that still have some, with the exact count. A new example (or an edit) that adds a line
//! through a box fails the test, and so does fixing an offender without lowering or removing its entry, so the lists can
//! only shrink. Run time: building the library takes about a minute in release mode (all examples are built once).
//!
//! A second test arranges a 20-component RC ladder that starts as a pile of overlapping boxes and checks the quality
//! report of the arranged map: no overlaps, no lines through boxes, no label collisions, only right-angle segments.

use crate::common::*;
use omp::layout_flow::quality;

/// Examples with lines through boxes: (id, count of connection-and-box pairs). Fix the layout of an entry and lower or
/// delete it; never raise a number or add an id.
const KNOWN_LINE_THROUGH_BOX: &[(&str, usize)] =
    &[("cfd_drone", 1), ("gas_engine_v8_ecu", 14), ("mfg_virtual_welding_cell_flagship", 2)];

/// Examples with name-label collisions (a label on a box or on another label): (id, count). Same rule.
const KNOWN_LABEL_COLLISION: &[(&str, usize)] = &[("el_cmos_adder_4bit", 2)];

fn allowed(list: &[(&str, usize)], id: &str) -> usize {
    list.iter().find(|(i, _)| *i == id).map(|(_, n)| *n).unwrap_or(0)
}

#[test]
fn every_example_map_has_no_overlaps_and_no_new_lines_through_boxes() {
    let all = demos();
    let mut problems: Vec<String> = vec![];
    let mut seen_lb = 0usize;
    let mut seen_label = 0usize;
    for d in &all {
        let p = (d.build)();
        let q = quality(&p);
        if q.overlap != 0 {
            problems.push(format!("{}: {} overlapping box pair(s)", d.id, q.overlap));
        }
        for (what, got, list, seen) in [
            ("lines through boxes", q.line_box, KNOWN_LINE_THROUGH_BOX, &mut seen_lb),
            ("label collisions", q.label, KNOWN_LABEL_COLLISION, &mut seen_label),
        ] {
            let ok = allowed(list, d.id);
            if got > ok {
                problems.push(format!(
                    "{}: {got} {what}, at most {ok} allowed (fix the layout; do not raise the list)",
                    d.id
                ));
            } else if got < ok {
                problems.push(format!(
                    "{}: {got} {what}, the ratchet list still allows {ok}: lower or remove its entry",
                    d.id
                ));
            }
            if got > 0 {
                *seen += 1;
            }
        }
    }
    // an entry whose example no longer exists is a stale entry
    for (id, _) in KNOWN_LINE_THROUGH_BOX.iter().chain(KNOWN_LABEL_COLLISION) {
        if !all.iter().any(|d| d.id == *id) {
            problems.push(format!("{id}: listed in the layout ratchet but not in the library"));
        }
    }
    eprintln!(
        "layout quality of {} examples: {seen_lb} with lines through boxes, {seen_label} with label collisions",
        all.len()
    );
    assert!(problems.is_empty(), "layout quality problems:\n{}", problems.join("\n"));
}

/// RC ladder with 20 components: source, ground, 9 series resistors and 9 shunt capacitors. All boxes start on top of
/// each other (a 5 x 4 grid with a 40 / 30 pitch, boxes are 76 x 60), the way a model built without positions looks.
fn ladder20() -> Project {
    let mut b =
        B::new("RC ladder (20 components)", "Nine-section RC ladder driven by a voltage source, for the layout check.");
    let pos = |k: usize| ((k % 5) as f32 * 40.0, (k / 5) as f32 * 30.0);
    let mut k = 0usize;
    let mut next = || {
        let p = pos(k);
        k += 1;
        p
    };
    let (x, y) = next();
    let v = b.add(
        "el_vsource",
        "V1",
        x,
        y,
        &[("wave", ch("Pulse")), ("v1", n(0.0)), ("v2", n(5.0)), ("width", n(1.0)), ("period", n(0.0))],
    );
    let (x, y) = next();
    let g = b.add("el_ground", "GND", x, y, &[]);
    b.con(v, "n", g, "p");
    let mut prev = v;
    let mut prev_if = "p";
    for s in 1..=9 {
        let (x, y) = next();
        let r = b.add("el_resistor", &format!("R{s}"), x, y, &[("r", n(1e3))]);
        let (x, y) = next();
        let c = b.add("el_capacitor", &format!("C{s}"), x, y, &[("c", n(1e-6))]);
        b.con(prev, prev_if, r, "p");
        b.con(r, "n", c, "p");
        b.con(c, "n", g, "p");
        prev = r;
        prev_if = "n";
    }
    assert_eq!(b.p.components.len(), 20);
    b.p
}

#[test]
fn arrange_layout_of_a_20_component_model_is_clean() {
    let p = ladder20();
    let before = quality(&p);
    assert!(before.overlap > 10, "the start layout should be a pile of overlapping boxes: {before:?}");

    let arranged = omp::demos::layout::arrange(p);
    assert_eq!(arranged.components.len(), 20);
    let q = quality(&arranged);
    assert_eq!(q.overlap, 0, "box overlaps after arranging: {q:?}");
    assert_eq!(q.line_box, 0, "lines through boxes after arranging: {q:?}");
    assert_eq!(q.label, 0, "label collisions after arranging: {q:?}");
    assert_eq!(q.diagonal, 0, "non-orthogonal line segments after arranging: {q:?}");

    // every box has its own spot: no two components share a centre
    for (i, a) in arranged.components.iter().enumerate() {
        for c in &arranged.components[i + 1..] {
            assert!(a.pos != c.pos, "{} and {} share the position {:?}", a.name, c.name, a.pos);
        }
    }
    // the map is a left-to-right flow: the source sits left of the last resistor
    let x_of = |name: &str| arranged.components.iter().find(|c| c.name == name).unwrap().pos[0];
    assert!(x_of("V1") < x_of("R9"), "source at {} should be left of R9 at {}", x_of("V1"), x_of("R9"));
}
