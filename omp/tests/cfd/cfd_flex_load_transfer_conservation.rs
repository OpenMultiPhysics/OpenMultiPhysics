//! Immersed-boundary marker forces to the nodes of a flexible FE part: force and moment are preserved (no GPU).
//!
//! The detailed coupling of a `cfd_body` on an FE part samples the wetted surface with markers. A marker sits at a
//! barycentric point of a surface triangle (solids, shells) or at a section point of a line element (beams). Its fluid
//! force goes to the corner nodes with the weights that place it, so the nodal loads are consistent with the element
//! interpolation. Because the marker position is the same weighted mean of the node positions, the first moment of the
//! force is carried over exactly:
//!
//!   sum_k F_k = sum_m f_m,    sum_k (x_k - c) x F_k + sum_k T_k = sum_m (x_m - c) x f_m
//!
//! (T_k: nodal torques of marker forces that act off the axis of a line element; the marker position includes the
//! section offset). Both are algebraic identities, so the tolerance is round-off (1e-10 relative to the largest term).
//!
//! * Closed cube in a hydrostatic pressure field p = rho g (z_s - z), loaded through markers: net force
//!   F = rho g V upwards (Archimedes), no horizontal force, zero moment about the centroid (the centre of buoyancy of
//!   a cube is its centroid); again after the cube has moved and turned, and equal to the closed-form nodal buoyancy
//!   of the part. A uniform pressure gives no net force.
//! * An arbitrary (non-uniform, non-symmetric) traction field keeps the resultant force and the moment about the
//!   centroid, in the reference and in a turned configuration.
//! * A rectangular-section beam with rotational nodes loaded on the section markers: force and moment (nodal forces
//!   plus nodal torques) are those of the marker forces. Without rotational nodes the nodal torques are zero by
//!   definition.
//! * `distribute` (the resultant of the simplified coupling spread over the nodes) returns the resultant it was given.

use crate::common::assert_abs_below;
use omp::assemble::NodeSet;
use omp::cfd::fsi::{Anchor, Flex, FlexKind, Markers};
use omp::cfd::geom::{V3, add, cross, norm, qaxis, qrot, scale, sub};

const RHO: f64 = 1000.0;
const G: f64 = 9.81;
const A: f64 = 0.2;
const C0: V3 = [1.0, 2.0, 3.0];

fn state(p: V3, v: V3) -> [f64; 13] {
    [p[0], p[1], p[2], v[0], v[1], v[2], 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
}

fn empty_set(label: &str, nodes: Vec<i32>, pos: Vec<V3>, part_dim: u8) -> NodeSet {
    NodeSet {
        label: label.into(),
        nodes,
        pos,
        mp: None,
        rot: false,
        scalar: false,
        facets: vec![],
        facet_elems: vec![],
        elems: vec![],
        node_vol: vec![],
        thermal: false,
        center: [0.0; 3],
        part_dim,
        segs: vec![],
        section: None,
    }
}

/// Cube of edge `A` centred at `C0`: node i = ix + 2 iy + 4 iz, six outward facets.
fn cube() -> (NodeSet, Vec<V3>) {
    let pos: Vec<V3> = (0..8)
        .map(|i| {
            [
                C0[0] + A * ((i & 1) as f64 - 0.5),
                C0[1] + A * (((i >> 1) & 1) as f64 - 0.5),
                C0[2] + A * (((i >> 2) & 1) as f64 - 0.5),
            ]
        })
        .collect();
    let a2 = A * A;
    let faces: [([i32; 4], V3); 6] = [
        ([0, 2, 6, 4], [-a2, 0.0, 0.0]),
        ([1, 3, 7, 5], [a2, 0.0, 0.0]),
        ([0, 1, 5, 4], [0.0, -a2, 0.0]),
        ([2, 3, 7, 6], [0.0, a2, 0.0]),
        ([0, 1, 3, 2], [0.0, 0.0, -a2]),
        ([4, 5, 7, 6], [0.0, 0.0, a2]),
    ];
    let mut set = empty_set("cube", (0..8).collect(), pos.clone(), 3);
    set.facets = faces.iter().map(|(n, av)| (n.to_vec(), *av)).collect();
    (set, pos)
}

fn cube_flex() -> (Flex, Markers) {
    let (set, pos) = cube();
    let st: Vec<[f64; 13]> = pos.iter().map(|p| state(*p, [0.0; 3])).collect();
    let f = Flex::new(&set, &st).unwrap();
    assert_eq!(f.kind, FlexKind::Solid);
    let m = f.markers(0.02, true, 0.01, 0.0);
    (f, m)
}

/// Moves the cube rigidly: rotation by `ang` about `axis` through its centroid, then a translation.
fn move_cube(f: &mut Flex, ang: f64, axis: V3, shift: V3) {
    let (_, pos) = cube();
    let q = qaxis(axis, ang);
    let st: Vec<[f64; 13]> = pos.iter().map(|p| state(add(add(C0, qrot(q, sub(*p, C0))), shift), [0.0; 3])).collect();
    f.update(&st);
}

/// Marker forces from a pressure field p(x) acting against the current normal: f = -p n A.
fn pressure_forces(f: &Flex, m: &Markers, p_of: impl Fn(V3) -> f64) -> Vec<V3> {
    (0..m.len())
        .map(|k| {
            let x = f.marker_state(&m.at[k]).0;
            let n = f.marker_normal(&m.at[k], m.normal[k], true);
            scale(n, -p_of(x) * m.area[k])
        })
        .collect()
}

/// Sum of the marker forces and their moment about `c`.
fn marker_resultant(f: &Flex, m: &Markers, forces: &[V3], c: V3) -> (V3, V3) {
    let (mut fs, mut ts) = ([0.0; 3], [0.0; 3]);
    for k in 0..m.len() {
        let x = f.marker_state(&m.at[k]).0;
        fs = add(fs, forces[k]);
        ts = add(ts, cross(sub(x, c), forces[k]));
    }
    (fs, ts)
}

fn assert_vec(got: V3, want: V3, tol: f64, label: &str) {
    let d = norm(sub(got, want));
    assert!(d <= tol, "{label}: got {got:?}, want {want:?}, |diff| = {d:.3e} > {tol:.1e}");
}

#[test]
fn markers_cover_the_cube_surface() {
    let (_, m) = cube_flex();
    let area: f64 = m.area.iter().sum();
    assert_abs_below(area, 6.0 * A * A, 1e-12, "marker area");
}

#[test]
fn hydrostatic_cube_gets_archimedes_force_and_no_moment() {
    let (mut f, m) = cube_flex();
    let vol = A * A * A;
    let archimedes = RHO * G * vol;
    let z_s = C0[2] + 0.5;
    for (label, ang, axis, shift) in
        [("reference", 0.0, [0.0, 0.0, 1.0], [0.0; 3]), ("turned and moved", 0.7, [1.0, 1.0, 0.0], [0.3, -0.2, 0.1])]
    {
        move_cube(&mut f, ang, axis, shift);
        let forces = pressure_forces(&f, &m, |x| RHO * G * (z_s - x[2]));
        // marker forces to the nodes: the part sees the same resultant
        let nodal = f.gather(&m, &forces);
        let (fr, tr) = f.resultant(&nodal);
        assert_vec(fr, [0.0, 0.0, archimedes], 1e-9 * archimedes, &format!("{label}: force of the gathered loads"));
        // the moment of the fluid load about the centroid is zero: the centre of buoyancy of a cube is its centroid.
        // The marker rule is exact for the force (linear pressure) but only second order for the moment (pressure times
        // lever arm is quadratic), hence 1 % of F A.
        assert!(norm(tr) < 1e-2 * archimedes * A, "{label}: moment {tr:?}");
        // the closed-form nodal buoyancy of the part has the same resultant
        let b = f.buoyancy(RHO, [0.0, 0.0, -G]);
        let (fb, tb) = f.resultant(&b);
        assert_vec(fb, [0.0, 0.0, archimedes], 1e-9 * archimedes, &format!("{label}: nodal buoyancy"));
        assert!(norm(tb) < 1e-9 * archimedes * A, "{label}: buoyancy moment {tb:?}");
        // a uniform pressure presses on every side equally: no net force, no moment
        let uni = pressure_forces(&f, &m, |_| 5.0e4);
        let (fu, tu) = f.resultant(&f.gather(&m, &uni));
        assert!(norm(fu) < 1e-9 * 5.0e4 * A * A, "{label}: net force of a uniform pressure {fu:?}");
        assert!(norm(tu) < 1e-9 * 5.0e4 * A * A * A, "{label}: net moment of a uniform pressure {tu:?}");
    }
}

#[test]
fn arbitrary_traction_keeps_force_and_moment_on_the_nodes() {
    let (mut f, m) = cube_flex();
    // not symmetric: varies linearly and with a swirl, different on every marker
    let traction =
        |x: V3| -> V3 { [200.0 + 50.0 * x[1] - 30.0 * x[2], -120.0 + 80.0 * x[0], 75.0 * x[0] - 40.0 * x[1] + 10.0] };
    for (label, ang, axis, shift) in
        [("reference", 0.0, [0.0, 0.0, 1.0], [0.0; 3]), ("turned and moved", 1.1, [0.3, -1.0, 0.5], [1.0, 0.5, -0.7])]
    {
        move_cube(&mut f, ang, axis, shift);
        let forces: Vec<V3> = (0..m.len()).map(|k| scale(traction(f.marker_state(&m.at[k]).0), m.area[k])).collect();
        let (fm, tm) = marker_resultant(&f, &m, &forces, f.c);
        let nodal = f.gather(&m, &forces);
        let (fn_, tn) = f.resultant(&nodal);
        let big = norm(fm).max(norm(tm) / A);
        assert!(big > 1.0, "{label}: test load too small");
        assert_vec(fn_, fm, 1e-10 * big, &format!("{label}: force"));
        assert_vec(tn, tm, 1e-10 * big * A, &format!("{label}: moment about the centroid"));
        // solid parts carry no nodal torques
        assert!(f.gather_torque(&m, &forces).iter().all(|t| *t == [0.0; 3]));
    }
}

#[test]
fn simplified_coupling_resultant_is_spread_exactly() {
    let (mut f, _) = cube_flex();
    move_cube(&mut f, 0.4, [0.0, 1.0, 0.0], [0.1, 0.2, 0.3]);
    let (force, torque) = ([12.0, -7.0, 30.0], [0.8, -1.5, 0.4]);
    let (fr, tr) = f.resultant(&f.distribute(force, torque));
    assert_vec(fr, force, 1e-9, "distributed force");
    // the torque is spread through the (regularised) inertia-like tensor of the nodes; the cube is well conditioned
    assert_vec(tr, torque, 1e-6, "distributed torque");
}

/// Cantilever of four equal elements along x with a rectangular section and rotational nodes.
fn beam(rot: bool) -> (Flex, Markers) {
    let (n, l) = (5usize, 1.0);
    let pos: Vec<V3> = (0..n).map(|i| [l * i as f64 / (n - 1) as f64, 0.3, -0.2]).collect();
    let mut set = empty_set("beam", (0..n as i32).collect(), pos.clone(), 1);
    set.rot = rot;
    set.segs = (0..n as i32 - 1).map(|i| [i, i + 1]).collect();
    set.section = Some((false, 0.04, 0.06, [0.0, 1.0, 0.0]));
    // node frames slightly different from each other so that the section turns along the span
    let st: Vec<[f64; 13]> = pos
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let q = qaxis([1.0, 0.0, 0.0], 0.1 * i as f64);
            [p[0], p[1], p[2], 0.0, 0.0, 0.0, q[0], q[1], q[2], q[3], 0.0, 0.0, 0.0]
        })
        .collect();
    let f = Flex::new(&set, &st).unwrap();
    assert_eq!(f.kind, FlexKind::Line);
    let m = f.markers(0.02, true, 0.01, 0.0);
    assert!(m.at.iter().any(|a| matches!(a, Anchor::Seg(_, _, off) if *off != [0.0; 2])), "section markers expected");
    (f, m)
}

#[test]
fn beam_section_loads_keep_force_and_moment_with_rotational_nodes() {
    let (f, m) = beam(true);
    // a side load that grows along the span plus a swirl around the beam axis (a twisting load): the moment about the
    // beam axis and about the centroid both matter
    let forces: Vec<V3> = (0..m.len())
        .map(|k| {
            let x = f.marker_state(&m.at[k]).0;
            let r = [0.0, x[1] - 0.3, x[2] + 0.2];
            let swirl = scale(cross([1.0, 0.0, 0.0], r), 400.0);
            let side = [20.0 * x[0], 150.0 + 40.0 * x[1], -60.0 + 90.0 * x[0] - 30.0 * x[2]];
            scale(add(side, swirl), m.area[k])
        })
        .collect();
    let (fm, tm) = marker_resultant(&f, &m, &forces, f.c);
    let nodal = f.gather(&m, &forces);
    let torque = f.gather_torque(&m, &forces);
    let (fn_, mut tn) = f.resultant(&nodal);
    for t in &torque {
        tn = add(tn, *t);
    }
    let big = norm(fm).max(norm(tm));
    assert!(big > 1.0, "test load too small");
    assert_vec(fn_, fm, 1e-10 * big, "beam force");
    assert_vec(tn, tm, 1e-10 * big, "beam moment about the centroid (forces plus nodal torques)");
    // the markers do sit off the axis: dropping the nodal torques loses part of the moment
    let lost = norm(sub(f.resultant(&nodal).1, tm));
    assert!(lost > 1e-3 * big, "the off-axis moment should not vanish (lost = {lost:.3e}, moment = {:.3e})", norm(tm));
}

#[test]
fn beam_without_rotational_nodes_has_no_nodal_torques() {
    let (f, m) = beam(false);
    let forces: Vec<V3> = (0..m.len()).map(|k| [0.0, 100.0 * m.area[k], 0.0]).collect();
    assert!(f.gather_torque(&m, &forces).iter().all(|t| *t == [0.0; 3]));
    // the force still reaches the nodes unchanged
    let (fr, _) = f.resultant(&f.gather(&m, &forces));
    let want: f64 = forces.iter().map(|x| x[1]).sum();
    assert!((fr[1] - want).abs() < 1e-10 * want.abs(), "force {} vs {want}", fr[1]);
}
