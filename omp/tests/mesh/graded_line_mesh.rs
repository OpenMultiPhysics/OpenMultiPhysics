//! Mesher check: graded line mesh. A line of 1 m meshed with `size` 0.1, `min_size` 0.01 and `growth` 1.5 starts with
//! segments of the minimum size at both ends, and each segment is at most `growth` times its neighbour, up to `size`
//! (geometric grading from both ends towards the middle). The segments tile the line exactly and are mirror
//! symmetric about its middle.

use crate::common::*;

#[test]
fn graded_line_mesh() {
    let p = part(PartDim::Line, vec![u(Shape::Line { a: [0.0; 3], b: [1.0, 0.0, 0.0] })]);
    let m = fe::mesh(&p, &MeshParams { shape: ElemShape::Seg2, size: 0.1, min_size: 0.01, growth: 1.5 }).unwrap();
    let lens: Vec<f64> =
        m.elems.iter().map(|e| (m.nodes[e[1] as usize][0] - m.nodes[e[0] as usize][0]).abs()).collect();
    // The elements tile the unit segment exactly: lengths are positive and sum to 1 m.
    assert!(lens.iter().all(|&l| l > 0.0), "zero-length line element");
    let total: f64 = lens.iter().sum();
    assert!((total - 1.0).abs() < 1e-9, "line elements cover {total} m instead of 1 m");
    // Order the segments along the line (the element order of the mesher is not part of the contract).
    let mut seg: Vec<(f64, f64)> = m
        .elems
        .iter()
        .map(|e| {
            let (x0, x1) = (m.nodes[e[0] as usize][0], m.nodes[e[1] as usize][0]);
            (0.5 * (x0 + x1), (x1 - x0).abs())
        })
        .collect();
    seg.sort_by(|a, b| a.0.total_cmp(&b.0));
    let l: Vec<f64> = seg.iter().map(|s| s.1).collect();
    let n = l.len();
    // Minimum size at both ends (to rounding of the final normalisation to the exact length).
    assert!(
        (l[0] - 0.01).abs() < 1e-9 && (l[n - 1] - 0.01).abs() < 1e-9,
        "end segments {} and {} m, expected 0.01 m",
        l[0],
        l[n - 1]
    );
    // No segment above `size`, and the grading ratio between neighbours never exceeds `growth`.
    assert!(l.iter().cloned().fold(0.0, f64::max) <= 0.1 + 1e-9, "segment above the maximum size 0.1 m");
    let worst = l.windows(2).map(|w| (w[1] / w[0]).max(w[0] / w[1])).fold(1.0_f64, f64::max);
    measure("graded_line_worst_neighbour_ratio", worst, 1.5);
    assert!(worst <= 1.5 + 1e-9, "neighbouring segments differ by a factor {worst}, more than the growth rate 1.5");
    // The grading is geometric at the start: until 1.5^k x 0.01 m reaches the maximum size 0.1 m (k = 5 gives 0.0759 m,
    // the next 0.114 m is capped), the first five ratios equal the growth rate.
    for k in 0..5 {
        assert!((l[k + 1] / l[k] - 1.5).abs() < 1e-9, "growth ratio {} at segment {k}, expected 1.5", l[k + 1] / l[k]);
    }
    // Mirror symmetry about the middle of the line.
    for k in 0..n {
        assert!((l[k] - l[n - 1 - k]).abs() < 1e-9, "segment {k} = {} m but its mirror is {} m", l[k], l[n - 1 - k]);
    }
}
