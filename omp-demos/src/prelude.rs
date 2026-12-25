//! Common imports shared by example models.
//!
//! Example files import `use crate::prelude::*;` so they receive the builder, geometry helpers,
//! and core model types without per-file `#![allow(unused_imports)]`, while any unused explicit
//! import in an example is still caught by the compiler.

pub use crate::mag_kit::{mag_region, mag_region_id, mag_region_id_bh, mag_region_opt, mag_region_sigma};
pub use crate::parts::{import_step, shared_part};
pub use crate::robot_kit::{box_inertia, frame_only};
pub use crate::{
    B, all_iface, b, box_asset, box_iface, cad_csg, cad_union, ch, circle_asset, compound_asset, cone_asset, cyl_asset,
    f, fc, fe_circle, fe_circle_op, fe_circle_sub, fe_rect, fe_rect_op, fe_torus_z, geom_iface, geom_sub, geom_union,
    geom_union_box, geom_union_cyl, i, line_asset, min_jerk, n, near_iface, no, plane_iface, pnum, poly_asset, pv2, pv3,
    reaction_frame, rect_asset, set_comp_size, shell_asset, solid_box_asset, sphere_asset, txt, v3, volume_box_iface,
    yes,
};
pub use omp_core::fe::ElemShape;
pub use omp_core::geom::{
    BoolOpOrMod, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset, MeshSpec,
    ParamNum,
};
pub use omp_core::model::{
    Case, CaseParam, ChoiceCaseParam, ContactMethod, ContactModel, DcSweepSettings, FnSpec, Integrator, LinearSolver,
    MulticoreMode, Project, StudyKind, Value,
};
