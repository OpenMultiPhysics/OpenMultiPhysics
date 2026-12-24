//! Shared helpers for articulated robot arm examples built on FabKit OpenUSD hierarchies.

use crate::prelude::*;
use omp_core::geom::fabkit::{FabKitMergeOpts, MergedFabKit, merge_fabkit_into_project};

/// Merges a `cobot_6axis` FabKit OpenUSD hierarchy with a fixed base at `(pos, rot_deg)`.
pub fn merge_fabkit_cobot(
    b: &mut B,
    prefix: &str,
    pos: [f64; 3],
    rot_deg: [f64; 3],
    canvas_origin: [f32; 2],
    disable_unconnected_aux_bodies: bool,
) -> Option<MergedFabKit> {
    merge_fabkit_into_project(
        &mut b.p,
        "cobot_6axis",
        &FabKitMergeOpts {
            prefix: prefix.into(),
            pos,
            rot_deg,
            canvas_origin,
            fix_root: Some(true),
            collide_bodies: Vec::new(),
            disable_unconnected_aux_bodies,
        },
    )
}

/// Adds a fixed box riser pedestal body (e.g. supporting a robot arm base) with material `mat_id`.
#[allow(clippy::too_many_arguments)]
pub fn add_pedestal(
    b: &mut B,
    name: &str,
    canvas_pos: [f32; 2],
    pos: [f64; 3],
    size: [f64; 3],
    mass: f64,
    inertia: [f64; 3],
    mat_id: &str,
) -> u32 {
    let id = b.add(
        "body",
        name,
        canvas_pos[0],
        canvas_pos[1],
        &[
            ("fixed", yes()),
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(mass)),
            ("inertia", v3(inertia[0], inertia[1], inertia[2])),
            ("pos", v3(pos[0], pos[1], pos[2])),
        ],
    );
    b.set_geom(id, box_asset(name, [0.0; 3], size, [0.0; 3]));
    if let Some(c) = b.p.comp_mut(id) {
        c.material = Some(mat_id.into());
    }
    id
}

/// Locks a slice of named joints in a [`MergedFabKit`] hierarchy.
pub fn lock_fabkit_joints(b: &mut B, fk: &MergedFabKit, joints: &[&str]) {
    for j in joints {
        fk.lock_joint(&mut b.p, j);
    }
}

/// Inertia about the centre of a solid box of mass `m` and edge lengths `size`.
pub fn box_inertia(m: f64, size: [f64; 3]) -> Value {
    let [x, y, z] = size;
    v3(m * (y * y + z * z) / 12.0, m * (x * x + z * z) / 12.0, m * (x * x + y * y) / 12.0)
}

/// Gives a free frame its mass and inertia about the frame origin, so that its shape is only drawn.
pub fn frame_only(b: &mut B, frame: u32) {
    b.p.set(frame, "mass_mode", ch("Given mass, COM and inertia"));
}
