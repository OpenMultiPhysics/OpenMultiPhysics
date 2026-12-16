//! Common imports shared by example models.
//!
//! Example files import `use crate::prelude::*;` so they receive the builder, geometry helpers,
//! and core model types without per-file `#![allow(unused_imports)]`, while any unused explicit
//! import in an example is still caught by the compiler.

pub use crate::{
    B, all_iface, b, box_asset, box_iface, ch, circle_asset, cone_asset, cyl_asset, f, fc, geom_iface, geom_sub,
    geom_union, i, line_asset, min_jerk, n, near_iface, no, plane_iface, pnum, poly_asset, pv2, pv3, rect_asset,
    shell_asset, solid_box_asset, sphere_asset, txt, v3, yes,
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
