//! Free-slip faces of the fluid domain ('Free-slip walls': symmetry planes, no flow through the face and no shear;
//! `omp-lbm` reflects the populations specularly on the plane half a cell outside the last fluid layer).
//! 1. A uniform stream between two free-slip faces stays uniform (2D, air at 0.1 m/s, 160 × 40 cells): the speed two
//!    and a half cells from the face and on the centreline is the free-stream speed, where no-slip walls give a
//!    boundary layer (δ ≈ 5·√(ν·x/U) = 19 mm at the probe, more than the half height: the near-wall speed is well
//!    below the stream). Observed 1.000005 U and 1.000001 U with free-slip faces, 0.28 U near the no-slip wall; limits
//!    0.1 % of U and below 0.8 U.
//! 2. The same in 3D with free-slip faces on two axes (flow along y, faces in x and z, 32³ cells): the speed next to
//!    the edge where two free-slip faces meet is the free-stream speed within 0.1 % (observed -0.02 %), and the
//!    cross-flow components stay below 0.1 % of U.
//! 3. A cylinder at Re = 20 in a box 16 D high with free-slip lateral faces against the same box with far-field
//!    lateral faces: the far field holds the free-stream velocity at the face and the free-slip face only turns the
//!    flow, so the two confine the flow differently by a fraction of the blockage (D/H = 1/16). Observed C_d 2.208 (free slip) and 2.201 (far
//!    field), 0.28 % apart; limit 1 % between the two drag coefficients, both inside 1.9 to 2.4 (C_d ≈ 2.0 to 2.1 at Re = 20
//!    in an unbounded stream, Tritton 1959; Dennis & Chang 1970; more with the blockage).
//! 4. A cylinder whose axis lies on a free-slip plane, in the half box, against the whole cylinder in the whole box
//!    between two free-slip faces (no refinement box, which keeps 4 cells from the face): the half domain is the
//!    mirror problem, so the half body has half the drag. Observed C_d 2.215721 (whole) and 1.107860 (half), twice
//!    the half 3.8e-8 above the whole; limit 1e-4.
//! 5. Model check: free-slip faces with a free surface, or on a lattice split over several devices, are errors that
//!    name the faces; a plain domain with free-slip faces has none.
//! Skipped without `omp-lbm` or a compute device (legs 1 to 4).

use crate::common::*;
use omp::validate::validate;

/// The option under test on each axis, as (kind, key, option) rows.
const SLIP_X: (&str, &str, &str) = ("cfd_domain", "bc_x", "Free-slip walls");
const SLIP_Y: (&str, &str, &str) = ("cfd_domain", "bc_y", "Free-slip walls");
const SLIP_Z: (&str, &str, &str) = ("cfd_domain", "bc_z", "Free-slip walls");
const NU_AIR: f64 = 1.516e-5;

fn stream_2d(bc_y: &str) -> Project {
    let mut bld = B::new("Stream between lateral faces", "");
    let dom = bld.add(
        "cfd_domain",
        "Duct",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(160)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: 0.1 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("bc_y", ch(bc_y)),
            ("frame_px", i(16)),
        ],
    );
    bld.set_geom(dom, rect_asset("Duct", [0.0, 0.0], [0.2, 0.05], 0.0));
    let dx = 0.2 / 160.0;
    for (name, y) in [("Near", -0.025 + 2.5 * dx), ("Mid", 0.0)] {
        let pr = bld.add("cfd_probe", name, 200.0, 0.0, &[("pos", v3(0.05, y, 0.0))]);
        bld.con(pr, "domain", dom, "objects");
    }
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 6.0;
    p.study.dt = 0.02;
    p
}

fn last(r: &CaseResult, comp: &str, ch_name: &str) -> f64 {
    *channel(r, comp, ch_name).last().unwrap()
}

#[test]
fn uniform_stream_between_free_slip_faces_stays_uniform() {
    if !crate::common::require_lbm() {
        return;
    }
    let u = 0.1;
    let slip = run(&stream_2d(SLIP_Y.2), 0);
    let (near, mid) = (last(&slip, "Near", "velocity x"), last(&slip, "Mid", "velocity x"));
    measure("slip_near_face_speed_over_u", near / u, 1.0);
    measure("slip_centreline_speed_over_u", mid / u, 1.0);
    assert_rel_below(near, u, 0.001, "speed 2.5 cells from a free-slip face");
    assert_rel_below(mid, u, 0.001, "centreline speed between free-slip faces");
    let wall = run(&stream_2d("No-slip walls"), 0);
    let near_wall = last(&wall, "Near", "velocity x");
    measure("no_slip_near_wall_speed_over_u", near_wall / u, 1.0);
    assert!(near_wall < 0.8 * u, "no boundary layer on the no-slip wall: {near_wall} m/s 2.5 cells from it");
}

#[test]
fn free_slip_faces_on_two_axes_keep_a_uniform_stream_at_their_edge() {
    if !crate::common::require_lbm() {
        return;
    }
    let u = 0.1;
    let mut bld = B::new("Stream along an edge of two free-slip faces", "");
    let dom = bld.add(
        "cfd_domain",
        "Box",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(32)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: u })),
            ("dir", v3(0.0, 1.0, 0.0)),
            (SLIP_X.1, ch(SLIP_X.2)),
            (SLIP_Z.1, ch(SLIP_Z.2)),
            ("frame_px", i(16)),
            ("vol_cells", i(0)),
        ],
    );
    bld.set_geom(dom, box_asset("Box", [0.0; 3], [0.04, 0.04, 0.04], [0.0; 3]));
    let dx = 0.04 / 32.0;
    let c = -0.02 + 2.5 * dx;
    let pr = bld.add("cfd_probe", "Edge", 200.0, 0.0, &[("pos", v3(c, 0.0, c))]);
    bld.con(pr, "domain", dom, "objects");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0;
    p.study.dt = 0.02;
    let r = run(&p, 0);
    let (vx, vy, vz) = (last(&r, "Edge", "velocity x"), last(&r, "Edge", "velocity y"), last(&r, "Edge", "velocity z"));
    measure("edge_speed_over_u", vy / u, 1.0);
    assert_rel_below(vy, u, 0.001, "speed along the edge of two free-slip faces");
    assert!(vx.abs() < 1e-3 * u && vz.abs() < 1e-3 * u, "cross flow at the edge: {vx} and {vz} m/s");
}

/// Mean drag coefficient over the last 3 s of a cylinder (D = 10 mm, axis at y = 0) at Re = 20 in a box 40 D long
/// between y = `y[0]` and `y[1]` (16 cells across the cylinder), with or without the refinement box of the domain.
fn cylinder_cd_in(bc_y: &str, y: [f64; 2], refine: bool) -> f64 {
    let (d, u) = (0.01, 20.0 * NU_AIR / 0.01);
    let mut bld = B::new("Cylinder between lateral faces", "");
    let dom = bld.add(
        "cfd_domain",
        "Tunnel",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(640)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: u })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("bc_y", ch(bc_y)),
            ("refine", b(refine)),
            ("frame_px", i(16)),
        ],
    );
    bld.set_geom(dom, rect_asset("Tunnel", [0.0, 0.5 * (y[0] + y[1])], [40.0 * d, y[1] - y[0]], 0.0));
    let cyl = bld.add("cfd_body", "Cylinder", 0.0, 100.0, &[("source", ch("Geometry asset"))]);
    bld.set_geom(cyl, circle_asset("Cylinder", [-10.0 * d, 0.0], 0.5 * d));
    bld.con(cyl, "domain", dom, "objects");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 15.0;
    p.study.dt = 0.02;
    let r = run(&p, 0);
    let cd = channel(&r, "Cylinder", "drag coefficient C_d");
    let k0 = r.time.iter().position(|t| *t >= 12.0).unwrap();
    cd[k0..].iter().sum::<f64>() / (cd.len() - k0) as f64
}

/// The same in the box 16 D high that the other legs use.
fn cylinder_cd(bc_y: &str) -> f64 {
    cylinder_cd_in(bc_y, [-0.08, 0.08], true)
}

#[test]
fn cylinder_drag_with_free_slip_and_with_far_field_lateral_faces() {
    if !crate::common::require_lbm() {
        return;
    }
    let (slip, far) = (cylinder_cd(SLIP_Y.2), cylinder_cd("Far field (free stream)"));
    println!("C_d at Re = 20: free-slip lateral faces {slip:.4}, far-field lateral faces {far:.4}");
    measure("cd_free_slip_vs_far_field", slip, far);
    assert!((1.9..2.4).contains(&slip) && (1.9..2.4).contains(&far), "C_d {slip} (free slip), {far} (far field)");
    assert_rel_below(slip, far, 0.01, "C_d with free-slip vs far-field lateral faces");
}

#[test]
fn cylinder_cut_by_a_free_slip_face_has_half_the_drag() {
    if !crate::common::require_lbm() {
        return;
    }
    // The free-slip plane lies one cell inside the face of the domain box (the outer cell layer is solid), so the half
    // box starts one cell below the axis of the cylinder and has the 127 fluid layers of one half of the whole box.
    let (d, dx) = (0.01, 0.4 / 640.0);
    let whole = cylinder_cd_in(SLIP_Y.2, [-8.0 * d, 8.0 * d], false);
    let half = cylinder_cd_in(SLIP_Y.2, [-dx, 8.0 * d], false);
    println!("C_d at Re = 20 between free-slip faces: whole cylinder {whole:.6}, its half on the face {half:.6}");
    measure("twice_half_cd_vs_whole", 2.0 * half, whole);
    assert!((1.9..2.4).contains(&whole), "C_d {whole} of the whole cylinder");
    assert_rel_below(2.0 * half, whole, 1e-4, "twice the drag of the half cylinder on a free-slip face vs the whole cylinder");
}

#[test]
fn free_slip_faces_with_a_free_surface_or_several_devices_are_errors() {
    let slip_errors = |p: &Project| validate(p).iter().filter(|w| w.error && w.msg.contains(SLIP_Y.2)).count();
    let plain = stream_2d(SLIP_Y.2);
    assert_eq!(slip_errors(&plain), 0, "{:?}", validate(&plain).iter().map(|w| w.msg.clone()).collect::<Vec<_>>());
    let dom = plain.components.iter().find(|c| c.kind == "cfd_domain").unwrap().id;
    let mut fs = plain.clone();
    fs.set(dom, "free_surface", b(true));
    assert_eq!(slip_errors(&fs), 1, "free surface with free-slip faces");
    let mut multi = plain.clone();
    multi.set(dom, "devices", Value::Text("0,1".into()));
    assert_eq!(slip_errors(&multi), 1, "several devices with free-slip faces");
}
