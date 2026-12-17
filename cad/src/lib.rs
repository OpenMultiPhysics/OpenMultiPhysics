//! `omp-cad`: Pure-Rust Shared CAD Mesh/Topology Types, Multi-Part Assemblies,
//! Neutral I/O (URDF/MJCF/3MF/STL/OBJ), Mate-to-Chrono Joint Migration, Cable Routing,
//! SimReady Metadata, and Simulation Prep.
//!
//! # Architecture
//! - [`mesh_types`]: Shared CAD mesh, persistent topological face/edge/vertex tables,
//!   exact signed-tetrahedron mass/inertia properties, [`CadPart`] mesh storage, parameter-hash
//!   caching, and lightweight analytic triangle-mesh tessellators.
//! - [`assembly`]: Multi-part [`assembly::AssemblyAsset`], pure-Rust URDF import/export, 3MF
//!   ZIP/XML import, binary & ASCII STL and OBJ import, and exact broad-phase AABB + narrow-phase
//!   Möller triangle-triangle interference & clearance checking.
//! - [`mjcf`]: Pure-Rust MJCF (MuJoCo XML) importer (`import_mjcf_str`, `import_mjcf_file`) and
//!   [`AssemblyAsset`] converter (`mjcf_to_assembly`) covering defaults, assets, recursive bodies,
//!   geom inertia synthesis, joints, sites, actuators, tendons, and equality constraints.
//! - [`mates`]: Kinematic joint mapping across all 17 OMP/Chrono constraint families plus spatial
//!   Grübler–Kutzbach mobility, closed-loop over-constraint diagnostics, and auto-fix suggestions.
//! - [`prep`]: CAD defeaturing, vertex-welding mesh healing & watertightness audit,
//!   solid-to-midsurface shell extraction, PCA + sliced 1D beam centerline/inertia extraction,
//!   and external CFD enclosure / internal fluid cavity extraction.
//! - [`routing`]: Obstacle-avoiding 3D cable, wire-harness, and hose auto-router with Bishop-frame
//!   watertight tube sweeping.
//! - [`simready`]: SimReady & PLC-Ready parametric asset metadata and automated physics verification.

pub mod assembly;
pub mod mates;
pub mod mesh_types;
pub mod mjcf;
pub mod prep;
pub mod routing;
pub mod simready;

pub use assembly::{
    AssemblyAsset, ExposedCadParam, InterferencePair, PartInstance, PhysicsRole, Transform3D, export_urdf, import_3mf,
    import_obj, import_stl, import_urdf, measure_interference, moller_tri_tri_intersect,
};
pub use mates::{
    AssemblyJoint, DetectedRelation, JointKind, JointMotorKind, JointMotorSpec, MateMigrationReport, MateSuggestion,
    OmpJointMapping, RelationKind, detect_assembly_relations, migrate_joints,
};
pub use mesh_types::{
    CadEdge, CadEntityId, CadEntityKind, CadFace, CadParam, CadPart, CadVertex, EvaluatedSolid, MassProps,
    PartEvalCache, add3, build_evaluated_solid, compute_mass_props, cross3, dot3, evaluate_part_solid, len3,
    merge_solids, mesh_box, mesh_capsule, mesh_cone, mesh_cylinder, mesh_extrude_polygon, mesh_loft_polygons,
    mesh_revolve_polygon, mesh_sphere, norm3, ortho_basis, param_hash, polygon_signed_area, scale3, solid_face_ids,
    sub3,
};
pub use mjcf::{MjcfModel, import_mjcf_file, import_mjcf_str, is_mjcf_xml, mjcf_to_assembly};
pub use prep::{
    BeamExtractResult, BeamProfile, DefeatureReport, FluidVolumeMode, HealReport, MidsurfaceResult, defeature_solid,
    extract_beam_centerline, extract_fluid_volume, extract_midsurface, heal_mesh,
};
pub use routing::*;
pub use simready::*;
