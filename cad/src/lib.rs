//! `omp-cad`: Pure-Rust Parametric CAD, 2D Constraint Sketcher, B-Rep Feature
//! Timeline, Multi-Part Assemblies, Mate-to-Chrono Joint Migration, and Simulation Prep.
//!
//! # Architecture
//! - [`sketch`]: 2D parametric constraint-based sketcher with Levenberg–Marquardt damped
//!   Gauss–Newton solver, QR-rank DOF/over-constraint classification, closed-profile loop
//!   extractor, and ASCII DXF importer.
//! - [`brep`]: 3D parametric feature timeline (`Extrude`, `Revolve`, `Sweep`, `Loft`, primitives,
//!   `Shell`, `Fillet`, `Chamfer`, linear/circular patterns, `Mirror`, `Hole`, BSP `Boolean`),
//!   persistent topological face/edge/vertex IDs, exact signed-tetrahedron mass/inertia
//!   properties, and parameter-hash rebuild caching.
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

pub mod assembly;
pub mod brep;
pub mod mates;
pub mod mjcf;
pub mod prep;
pub mod routing;
pub mod simready;
pub mod sketch;

pub use assembly::{
    AssemblyAsset, ExposedCadParam, InterferencePair, PartInstance, PhysicsRole, Transform3D,
    export_urdf, import_3mf, import_obj, import_stl, import_urdf, measure_interference,
    moller_tri_tri_intersect,
};
pub use brep::{
    BoolOp, BooleanTarget, CadEdge, CadEntityId, CadEntityKind, CadFace, CadFeature,
    CadFeatureKind, CadParam, CadPart, CadVertex, EvaluatedSolid, FeatureOp, MassProps,
    PartEvalCache, build_evaluated_solid, compute_mass_props, evaluate_part, param_hash,
};
pub use mates::{
    AssemblyJoint, DetectedRelation, JointKind, JointMotorKind, JointMotorSpec,
    MateMigrationReport, MateSuggestion, OmpJointMapping, RelationKind, detect_assembly_relations,
    migrate_joints,
};
pub use mjcf::{
    MjcfModel, import_mjcf_file, import_mjcf_str, is_mjcf_xml, mjcf_to_assembly,
};
pub use prep::{
    BeamExtractResult, BeamProfile, DefeatureReport, FluidVolumeMode, HealReport,
    MidsurfaceResult, defeature_solid, extract_beam_centerline, extract_fluid_volume,
    extract_midsurface, heal_mesh,
};
pub use routing::*;
pub use simready::*;
pub use sketch::{
    ConstraintStatus, DimValue, EntityId, PointAnchor, PointRef, Sketch2D, SketchConstraint,
    SketchEntity, SketchEntityKind, SketchPlane, SolveReport, eval_expr, extract_closed_loops,
    import_dxf_sketch, solve_sketch,
};
