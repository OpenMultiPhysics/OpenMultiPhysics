//! Parametric CAD, 2D sketcher, assemblies, mate migration, and simulation-prep MCP tools.

use super::params::{self, num_of};
use super::tools::{Effect, ToolEntry, arg, b_arg, bo, f_arg, geom_ref, int, norm, nu, obj, s_arg, st, u_arg};
use crate::geom::cad_bridge::ConvertOptions;
use crate::model::{CaseParam, Project, Value};
use omp_cad::{
    AssemblyAsset, AssemblyJoint, BoolOp, BooleanTarget, CableRouteSpec, CadEntityId, CadFeatureKind, CadParam,
    CadPart, DetectedRelation, DimValue, EntityId, EvaluatedSolid, ExposedCadParam, FeatureOp, FluidVolumeMode,
    JointKind, JointMotorKind, JointMotorSpec, PartInstance, PhysicsRole, PointAnchor, PointRef, RelationKind,
    Sketch2D, SketchConstraint, SketchPlane, Transform3D, compute_mass_props, defeature_solid,
    detect_assembly_relations, evaluate_part, export_urdf, extract_beam_centerline, extract_closed_loops,
    extract_fluid_volume, extract_midsurface, heal_mesh, import_3mf, import_dxf_sketch, import_mjcf_str, import_obj,
    import_stl, import_urdf, is_mjcf_xml, measure_interference, migrate_joints, mjcf_to_assembly,
    route_cable_around_assembly, route_to_cad_part, route_to_tendon_waypoints, solve_sketch,
};
use serde_json::{Map, Value as Json, json};
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::Path;

/// Tool registrations contributed to [`super::tools::tool_defs`].
pub(super) fn entries() -> Vec<ToolEntry> {
    use Effect::*;
    vec![
        ToolEntry::edit_project(
            "cad_create_sketch",
            Edits,
            "Create a 2D parametric Sketch2D on a CAD part inside a project AssemblyAsset (creating the assembly/part if needed) with initial entities (point, line, circle, arc, rect, polygon, spline) or imported ASCII DXF.",
            obj(
                json!({
                    "assembly": st("assembly name (optional: defaults to existing single assembly or creates 'Assembly')"),
                    "part": st("part id or name (optional: defaults to existing single part or creates 'part_1')"),
                    "name": st("sketch name (default: 'Sketch_<id>')"),
                    "plane": st("embedding plane: XY | XZ | YZ | Custom (default XY)"),
                    "offset": nu("plane offset along normal [m] (default 0)"),
                    "origin": json!({"type": "array", "items": {"type": "number"}, "description": "Custom plane origin [x, y, z] [m]"}),
                    "x_axis": json!({"type": "array", "items": {"type": "number"}, "description": "Custom plane local X axis"}),
                    "y_axis": json!({"type": "array", "items": {"type": "number"}, "description": "Custom plane local Y axis"}),
                    "params": json!({"type": "object", "description": "optional initial named sketch parameters {name: value}"}),
                    "entities": json!({"type": "array", "items": {"type": "object"}, "description": "initial 2D entities: {type: 'point'|'line'|'circle'|'arc'|'rect'|'polygon'|'spline', construction?: bool, ...} in meters (arc angles in rad or start_deg/end_deg)"}),
                    "dxf": st("optional inline ASCII DXF text to import entities from"),
                    "dxf_path": st("optional path to an ASCII DXF file on disk")
                }),
                &[],
            ),
            cad_create_sketch,
        ),
        ToolEntry::edit_project(
            "cad_sketch_constraint",
            Edits,
            "Add geometric/dimensional constraints (Fixed, Coincident, Horizontal, Vertical, Parallel, Perpendicular, Tangent, Concentric, Equal, Midpoint, Symmetric, Distance, HorizontalDist, VerticalDist, Length, Radius, Diameter, AngleDeg) to a CAD sketch and run the Levenberg-Marquardt solver, returning DOF, status, and residual.",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)"),
                    "part": st("part id or name (optional if only one part exists)"),
                    "sketch_id": int("sketch id (optional if part has only one sketch)"),
                    "params": json!({"type": "object", "description": "optional named sketch parameter updates {name: value} before solving"}),
                    "constraints": json!({"type": "array", "items": {"type": "object"}, "description": "constraints to add: [{type: 'Fixed'|'Coincident'|'Horizontal'|'Vertical'|'Parallel'|'Perpendicular'|'Tangent'|'Concentric'|'Equal'|'Midpoint'|'Symmetric'|'Distance'|'HorizontalDist'|'VerticalDist'|'Length'|'Radius'|'Diameter'|'AngleDeg', ...}]"}),
                    "constraint": json!({"type": "object", "description": "single constraint object (same schema as constraints items)"}),
                    "max_iters": int("maximum LM solver iterations (default 100)"),
                    "tol": nu("residual convergence tolerance (default 1e-9)")
                }),
                &[],
            ),
            cad_sketch_constraint,
        ),
        ToolEntry::edit_project(
            "cad_add_feature",
            Edits,
            "Add a 3D parametric CAD feature (Extrude, Revolve, Sweep, Loft, Box, Cylinder, Sphere, Cone, Shell, Fillet, Chamfer, LinearPattern, CircularPattern, Mirror, Hole, Boolean) to a part timeline and evaluate persistent topological faces/edges and exact polyhedral mass properties.",
            obj(
                json!({
                    "assembly": st("assembly name (optional: defaults to existing single assembly or creates 'Assembly')"),
                    "part": st("part id or name (optional: defaults to existing single part or creates 'part_1')"),
                    "name": st("optional feature name"),
                    "kind": st("feature kind: Extrude | Revolve | Sweep | Loft | Box | Cylinder | Sphere | Cone | Shell | Fillet | Chamfer | LinearPattern | CircularPattern | Mirror | Hole | Boolean"),
                    "op": st("combination op for generative features: Add | Cut | Intersect | NewBody (default Add if solid exists, else NewBody)"),
                    "params": json!({"type": "object", "description": "feature parameters (SI meters, degrees for angles; DimValue fields accept numbers, parameter names, or arithmetic expressions)"}),
                    "part_params": json!({"type": "object", "description": "optional part parameter updates {name: value} before evaluating"}),
                    "density": nu("density [kg/m³] for mass properties when no material is assigned (default 7850)")
                }),
                &["kind"],
            ),
            cad_add_feature,
        ),
        ToolEntry::edit_project(
            "cad_import_assembly",
            Files,
            "Import a URDF, 3MF, STL, or OBJ file from disk into project.assemblies, returning parts, instances, joints, and assembly bounding box.",
            obj(
                json!({
                    "path": st("path to .urdf, .xml, .3mf, .stl, or .obj file on disk"),
                    "name": st("optional override name for the imported assembly"),
                    "format": st("optional format override: urdf | 3mf | stl | obj (inferred from file extension)"),
                    "fixed": bo("for single-part STL/OBJ imports, mark the placed instance fixed in space (default false)")
                }),
                &["path"],
            ),
            cad_import_assembly,
        ),
        ToolEntry::edit_project(
            "cad_define_joint",
            Edits,
            "Add or update a kinematic AssemblyJoint (any of the 17 OMP/Chrono joint families plus optional limits and motor) between two part instances (or ground) in a CAD assembly.",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)"),
                    "id": st("optional unique joint id (default: generated)"),
                    "name": st("optional display name (default: id)"),
                    "kind": st("joint kind: Fixed | Revolute | Prismatic | Cylindrical | Spherical | Planar | RevPrismatic | PointOnLine | PointOnPlane | Parallel | Orthogonal | Distance | Universal | Screw | Gear | RackPinion | Generic6Dof"),
                    "part_a": st("parent part instance id (omit or pass 'ground'/'world' to attach to world ground)"),
                    "part_b": st("child/moving part instance id"),
                    "frame_origin": json!({"type": "array", "items": {"type": "number"}, "description": "world-space joint origin [x, y, z] [m] (default [0, 0, 0])"}),
                    "axis": json!({"type": "array", "items": {"type": "number"}, "description": "world-space primary joint axis [x, y, z] (default [0, 0, 1])"}),
                    "axis_b": json!({"type": "array", "items": {"type": "number"}, "description": "optional secondary axis (Universal shaft B or RackPinion rack direction)"}),
                    "distance": nu("Distance joint separation along Z [m]"),
                    "pitch": nu("Screw joint thread pitch [m/rev]"),
                    "ratio": nu("Gear kinematic ratio omega_A / omega_B"),
                    "radius_a": nu("Gear primitive radius A [m]"),
                    "radius_b": nu("Gear primitive radius B [m]"),
                    "radius": nu("RackPinion pinion pitch radius [m]"),
                    "lock_t": json!({"type": "array", "items": {"type": "boolean"}, "description": "Generic6Dof translational lock flags [cx, cy, cz]"}),
                    "lock_r": json!({"type": "array", "items": {"type": "boolean"}, "description": "Generic6Dof rotational lock flags [crx, cry, crz]"}),
                    "limits": json!({"type": "array", "items": {"type": "number"}, "description": "optional [min, max] limits [rad] (revolute) or [m] (prismatic)"}),
                    "motor": json!({"type": "object", "description": "optional joint motor: {kind: 'rotational'|'linear', mode: 'Angle'|'Speed'|'Torque'|'Position'|'Force', value: number}"}),
                    "offset_param": st("optional named parameter driving the joint offset")
                }),
                &["kind", "part_b"],
            ),
            cad_define_joint,
        ),
        ToolEntry::read_project(
            "cad_migrate_assembly_joints",
            ReadOnly,
            "Run the Mate-to-Chrono Migration Wizard on a CAD assembly, returning OMP joint mappings, spatial Grübler-Kutzbach mobility DOF M, over-constraint/free-floating diagnostics, warnings, and auto-fix suggestions.",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)")
                }),
                &[],
            ),
            cad_migrate_assembly_joints,
        ),
        ToolEntry::edit_project(
            "cad_expose_parameter",
            Edits,
            "Expose a CAD part or sketch parameter into AssemblyAsset::exposed_params and Project::cases.params (CaseParam) for sweeps, optimization, and UQ.",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)"),
                    "part": st("part id or name"),
                    "param_name": st("parameter name on the CAD part or one of its sketches"),
                    "exposed_name": st("optional case parameter name (default: param_name)"),
                    "value": nu("optional parameter value (defaults to existing part/sketch value)"),
                    "unit": st("unit text (default: existing unit or 'm')"),
                    "min": nu("optional lower bound"),
                    "max": nu("optional upper bound")
                }),
                &["part", "param_name"],
            ),
            cad_expose_parameter,
        ),
        ToolEntry::edit_project(
            "cad_assign_material",
            Edits,
            "Assign a MaterialDef (project material or a library material: built-in preset or installed package) to a CAD part and/or instance, and optionally sync resolved properties to matching project components.",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)"),
                    "material": st("material id or name (searches project materials, then the library of built-in presets and installed material packages, e.g. 'steel_s355', 'al_6061_t6', 'ti_6al_4v')"),
                    "part": st("CAD part id or name to assign material_id on"),
                    "instance": st("optional CAD part instance id to set material_override on"),
                    "sync_components": bo("also apply resolved material properties to matching components in the project (default true)"),
                    "temperature_k": nu("evaluation temperature [K] for synced properties (default 293.15)")
                }),
                &["material"],
            ),
            cad_assign_material,
        ),
        ToolEntry::edit_project(
            "cad_convert_to_model",
            Edits,
            "Convert a CAD AssemblyAsset in project.assemblies into live OMP components (body, fe_solid, fe_shell, th_mass, cfd_body + cfd_domain, joints, and motor_* actuators) preserving real CAD meshes, PhysicsRoles, library materials, exposed CaseSetup parameters, and CAD provenance links, then arrange the model map.",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)"),
                    "default_density": nu("fallback density [kg/m³] for parts without an assigned material (default 7850)"),
                    "clear_existing": bo("clear existing project components, connections, and geometries before converting (default false)"),
                    "arrange": bo("run arrange_layout on the model map after conversion (default true)"),
                    "use_fe_for_tagged": bo("honor FeSolid and FeShell physics roles instead of falling back to rigid body (default true)"),
                    "include_ground": bo("emit a ground reference component for ground-attached joints (default true)"),
                    "expose_case_params": bo("mirror exposed CAD parameters into project.cases.params (default true)")
                }),
                &[],
            ),
            cad_convert_to_model,
        ),
        ToolEntry::read_project(
            "cad_measure_interference",
            ReadOnly,
            "Evaluate all part instances in a CAD assembly and run exact broad-phase AABB + Möller triangle-triangle interference and surface clearance analysis.",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)"),
                    "only_intersecting": bo("return only intersecting pairs (default false)")
                }),
                &[],
            ),
            cad_measure_interference,
        ),
        ToolEntry::edit_project(
            "cad_prep",
            Edits,
            "Run CAD simulation-prep operations on a part solid: heal_mesh (vertex welding & watertightness), defeature_solid (small faces/fillets/slivers), extract_midsurface (thin-wall 2D shell), extract_beam_centerline (1D beam PCA + section inertia), or extract_fluid_volume (CFD enclosure / internal cavity). Set apply=true to materialize extracted 2D shell / 1D beam / CFD fluid GeometryAssets into project.geometries (or overwrite healed/defeatured part meshes).",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)"),
                    "part": st("part id or name"),
                    "op": st("prep operation: heal_mesh | defeature_solid | extract_midsurface | extract_beam_centerline | extract_fluid_volume"),
                    "weld_tol": nu("heal_mesh: vertex weld tolerance [m] (default 1e-6)"),
                    "min_face_area": nu("defeature_solid: minimum face area threshold [m²] (default 1e-6)"),
                    "max_fillet_radius": nu("defeature_solid: maximum fillet radius to remove [m] (default 0.002)"),
                    "sliver_aspect": nu("defeature_solid: maximum triangle aspect ratio before collapsing (default 20)"),
                    "max_thickness": nu("extract_midsurface: maximum wall thickness [m] (default 0.02)"),
                    "fluid_mode": st("extract_fluid_volume: enclosure | internal_cavity (default enclosure)"),
                    "pad_neg": json!({"type": "array", "items": {"type": "number"}, "description": "extract_fluid_volume (enclosure): negative XYZ padding [m] (default [0.2, 0.2, 0.2])"}),
                    "pad_pos": json!({"type": "array", "items": {"type": "number"}, "description": "extract_fluid_volume (enclosure): positive XYZ padding [m] (default [0.5, 0.2, 0.2])"}),
                    "cap_faces": json!({"type": "array", "items": {"description": "extract_fluid_volume (internal_cavity): face IDs [{feature_id, tag}] or 'feature_id:tag'"}}),
                    "apply": bo("materialize results: writes healed/defeatured mesh back to the part, or adds extracted 2D midsurface / 1D beam / 3D fluid GeometryAsset into project.geometries (default false)")
                }),
                &["part", "op"],
            ),
            cad_prep,
        ),
        ToolEntry::edit_project(
            "cad_brep_command",
            Edits,
            "Execute a single parametric B-rep CAD command (solid.box, solid.cylinder, solid.sphere, sketch.create, sketch.rect, sketch.finish, solid.extrude, solid.fillet, solid.chamfer, solid.shell, parameters.add, parameters.change, file.export_step, etc.) on an assembly's embedded B-rep CAD document. For multi-step modeling, prefer cad_brep_batch.",
            obj(
                json!({
                    "assembly": st("assembly name (created if missing)"),
                    "command": st("CAD command id (e.g. solid.box, parameters.add, file.export_step)"),
                    "params": json!({"type": "object", "description": "JSON parameters object passed to the CAD session"})
                }),
                &["assembly", "command"],
            ),
            cad_brep_command,
        ),
        ToolEntry::edit_project(
            "cad_brep_batch",
            Edits,
            "Execute a transactional code-first batch of parametric B-rep CAD steps on an assembly's embedded B-rep document with variables (vars), {{var}}/arithmetic substitution, repeat loops, live $select semantic topology queries, post-batch SI assertions, and automatic rollback on error.",
            obj(
                json!({
                    "assembly": st("assembly name (optional: defaults to existing single assembly or creates 'Assembly')"),
                    "steps": json!({"type": "array", "items": {"type": "object"}, "description": "ordered batch steps, e.g. [{cmd: 'solid.box', params: {...}}, {repeat: N, var: 'i', steps: [...]}]"}),
                    "commands": json!({"type": "array", "items": {"type": "object"}, "description": "alias for 'steps'"}),
                    "vars": json!({"type": "object", "description": "optional batch variable map available via {{var}} substitution"}),
                    "assertions": json!({"type": "array", "items": {"type": "object"}, "description": "optional post-batch SI assertions checked against measure_si (volume_m3, area_m2, bbox_m, body_count, etc.)"}),
                    "rollback_on_error": bo("roll back the document if any step or assertion fails (default true)"),
                    "dry_run": bo("execute, measure, and check assertions, then roll back without committing (default false)"),
                    "batch": json!({"type": "object", "description": "optional full raw batch JSON object {steps, vars?, assertions?, rollback_on_error?, dry_run?} (overrides top-level fields)"})
                }),
                &[],
            ),
            cad_brep_batch,
        ),
        ToolEntry::read_project(
            "cad_brep_measure",
            ReadOnly,
            "Compute aggregate SI measurements (volume [m³], surface area [m²], centroid [m], bounding box [m], per-body breakdown, watertightness) on an assembly's embedded B-rep CAD document.",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)")
                }),
                &[],
            ),
            cad_brep_measure,
        ),
        ToolEntry::read_project(
            "cad_brep_topology",
            ReadOnly,
            "Inspect per-body SI face and feature-edge topology on an assembly's embedded B-rep CAD document, or run a semantic topology query (top_face, bottom_face, largest_planar_face, coplanar_with, cylindrical_faces, edges_along_axis, nearest_face, nearest_edge).",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)"),
                    "query": json!({"type": "object", "description": "optional semantic topology query {kind: 'top_face'|'bottom_face'|'largest_planar_face'|'coplanar_with'|'cylindrical_faces'|'edges_along_axis'|'nearest_face'|'nearest_edge', body?, axis?, point?, normal?, tol_m?, r_min_m?, r_max_m?}; omit to return full per-body topology"})
                }),
                &[],
            ),
            cad_brep_topology,
        ),
        ToolEntry::edit_args(
            "cad_brep_help",
            ReadOnly,
            "List registered parametric B-rep CAD commands (id, label, tab, panel, and parameter syntax) with an optional case-insensitive substring filter (e.g. 'solid', 'sketch', 'fillet', 'joint', 'sheet').",
            obj(
                json!({
                    "filter": st("optional substring filter across command id, label, tab, panel, and parameter docs")
                }),
                &[],
            ),
            cad_brep_help,
        ),
        ToolEntry::edit_args(
            "cad_brep_skill",
            ReadOnly,
            "Read built-in parametric B-rep CAD modeling guides and reference notes (omit 'name' to list available skill topics such as 'modeling', 'editing', 'checking', 'mechanisms', 'sheetmetal').",
            obj(
                json!({
                    "name": st("optional skill topic name (e.g. 'modeling', 'modeling/reference', 'editing', 'checking', 'mechanisms', 'sheetmetal'); omit to list available topics")
                }),
                &[],
            ),
            cad_brep_skill,
        ),
        ToolEntry::read_project(
            "cad_list_assemblies",
            ReadOnly,
            "List all CAD AssemblyAssets in project.assemblies with part/instance/joint/parameter counts, physics roles, embedded B-rep document status, and overall bounding box [m].",
            obj(json!({}), &[]),
            cad_list_assemblies_tool,
        ),
        ToolEntry::read_project(
            "cad_get_assembly",
            ReadOnly,
            "Inspect a CAD AssemblyAsset in detail: parts, parameters, sketches (including 2D entity IDs and construction flags), feature tree, placed instances (transforms, fixed flag, PhysicsRole, material overrides), kinematic joints, exposed parameters, and optional mass properties.",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)"),
                    "include_sketch_entities": bo("include individual 2D sketch entity IDs and geometry (default true)"),
                    "include_mass_props": bo("evaluate each part and include polyhedral mass properties, face/edge counts, and bbox (default false)")
                }),
                &[],
            ),
            cad_get_assembly,
        ),
        ToolEntry::edit_project(
            "cad_edit_feature",
            Edits,
            "Edit an existing parametric feature on a CAD part timeline by feature_id (rename, suppress/enable, patch parameter fields, or replace feature kind/params) and re-evaluate mass properties and bounds.",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)"),
                    "part": st("part id or name (optional if only one part exists)"),
                    "feature_id": int("id of the feature to edit (inspect with cad_get_assembly)"),
                    "name": st("optional new feature name"),
                    "suppressed": bo("set feature suppression flag (true = suppressed)"),
                    "enabled": bo("convenience inverse of suppressed (true = active, false = suppressed)"),
                    "kind": st("optional replacement feature kind (same kinds as cad_add_feature)"),
                    "op": st("optional replacement combination op when 'kind' is given: Add | Cut | Intersect | NewBody"),
                    "params": json!({"type": "object", "description": "parameter patch object for existing feature fields, or full parameters when replacing 'kind'"}),
                    "part_params": json!({"type": "object", "description": "optional part-level parameter updates {name: value} before evaluating"}),
                    "density": nu("fallback density [kg/m³] for reported mass properties (default 7850)")
                }),
                &["feature_id"],
            ),
            cad_edit_feature,
        ),
        ToolEntry::edit_project(
            "cad_delete_feature",
            Edits,
            "Delete a feature by feature_id from a CAD part timeline and re-evaluate the remaining solid.",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)"),
                    "part": st("part id or name (optional if only one part exists)"),
                    "feature_id": int("id of the feature to delete (inspect with cad_get_assembly)")
                }),
                &["feature_id"],
            ),
            cad_delete_feature,
        ),
        ToolEntry::edit_project(
            "cad_set_instance_transform",
            Edits,
            "Set or compose the 3D rigid transform (position [m], orientation via rot_deg [rx, ry, rz deg] or quat [w, x, y, z]) and optional fixed flag of a placed PartInstance in a CAD assembly.",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)"),
                    "instance": st("part instance id or name"),
                    "pos": json!({"type": "array", "items": {"type": "number"}, "description": "translation [x, y, z] [m]"}),
                    "rot_deg": json!({"type": "array", "items": {"type": "number"}, "description": "extrinsic XYZ Euler angles [roll, pitch, yaw] [deg]"}),
                    "rpy_deg": json!({"type": "array", "items": {"type": "number"}, "description": "alias for rot_deg [deg]"}),
                    "quat": json!({"type": "array", "items": {"type": "number"}, "description": "unit quaternion [w, x, y, z] (overrides rot_deg)"}),
                    "fixed": bo("optional flag marking the instance grounded/fixed in space"),
                    "relative": bo("compose pos/rot onto the existing instance transform instead of replacing it (default false)")
                }),
                &["instance"],
            ),
            cad_set_instance_transform,
        ),
        ToolEntry::edit_project(
            "cad_set_physics_role",
            Edits,
            "Assign the target OMP PhysicsRole (RigidBody, FeSolid, FeShell, ThermalSolid, CfdSolid, CfdFluid, Ignore) on one or all ('*') part instances in a CAD assembly before cad_convert_to_model.",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)"),
                    "instance": st("part instance id or name, or '*' / 'all' to update every instance in the assembly"),
                    "role": json!({
                        "type": "string",
                        "enum": ["RigidBody", "FeSolid", "FeShell", "ThermalSolid", "CfdSolid", "CfdFluid", "Ignore"],
                        "description": "target OMP physics role"
                    })
                }),
                &["instance", "role"],
            ),
            cad_set_physics_role,
        ),
        ToolEntry::read_project(
            "cad_export",
            Files,
            "Export a CAD AssemblyAsset or GeometryAsset to disk in STEP (embedded B-rep assemblies), STL (binary/ASCII), 3MF, OBJ, URDF, or OpenUSD USDA format.",
            obj(
                json!({
                    "path": st("destination file path on disk (parent folder must exist)"),
                    "format": st("optional format override: step | stl | 3mf | obj | urdf | usda (inferred from file extension when omitted)"),
                    "assembly": st("assembly name to export (optional if only one assembly exists and 'asset' is omitted)"),
                    "asset": geom_ref("optional GeometryAsset id or name to export instead of an assembly"),
                    "part": st("optional part/instance id or name filter when exporting a single part from an assembly"),
                    "binary": bo("STL: write binary STL (default true; false for ASCII STL)"),
                    "unit": st("3MF: length unit 'mm' (default) or 'm'")
                }),
                &["path"],
            ),
            cad_export,
        ),
        ToolEntry::edit_project(
            "cad_detect_contacts_and_mates",
            Edits,
            "Automatically detect touching planar contacts (BondedContact, WeldSeam, BoltedFlange) and coaxial cylindrical interfaces (RevoluteJoint, CylindricalJoint) across part instances of a CAD assembly within tolerance [m], and optionally apply deduplicated AssemblyJoints when apply=true.",
            obj(
                json!({
                    "assembly": st("assembly name (optional if only one assembly exists)"),
                    "tolerance": nu("geometric contact/coaxial detection tolerance [m] (default 1e-3)"),
                    "apply": bo("create deduplicated AssemblyJoints on the assembly for each detected relation (default false)"),
                    "contact_joint_kind": st("joint kind created for planar/weld/flange contacts when apply=true: Fixed (default) | Planar"),
                    "coaxial_joint_kind": st("joint kind created for CylindricalJoint relations when apply=true: Cylindrical (default) | Revolute")
                }),
                &[],
            ),
            cad_detect_contacts_and_mates,
        ),
        ToolEntry::edit_args(
            "cad_list_kit_assets",
            ReadOnly,
            "List available clean-room parametric SimReady & PLC-Ready assemblies in the OMP Industrial & Mechanisms Kit, optionally filtered by category (machine_tools, additive, welding, automation, battery, components) or plc_ready_only.",
            obj(
                json!({
                    "category": st("optional category filter: machine_tools | additive | welding | automation | battery | components"),
                    "plc_ready_only": bo("return only PLC-ready assets with IEC 61131-3 I/O signal profiles (default false)")
                }),
                &[],
            ),
            cad_list_kit_assets,
        ),
        ToolEntry::edit_project(
            "cad_insert_parametric_asset",
            Edits,
            "Instantiate a parametric SimReady & PLC-Ready asset from the OMP Industrial & Mechanisms Kit into project.assemblies with Small/Default/Large preset, parameter overrides, and 3D pose, returning SimReadyMetadata and an automated physics verification report.",
            obj(
                json!({
                    "asset_id": st("kit asset identifier (discover via cad_list_kit_assets, e.g. 'cnc_vmc_3axis', 'cobot_6axis', 'mdr_accumulation_conveyor')"),
                    "name": st("optional custom assembly name in project.assemblies"),
                    "preset": st("optional sizing preset: Small | Default | Large (default Default)"),
                    "params": json!({"type": "object", "description": "optional parameter overrides {name: value} in SI units (clamped to cited engineering bounds)"}),
                    "pos": json!({"type": "array", "items": {"type": "number"}, "description": "world placement origin [x, y, z] [m] (default [0, 0, 0])"}),
                    "rot_deg": json!({"type": "array", "items": {"type": "number"}, "description": "extrinsic XYZ Euler rotation [roll, pitch, yaw] [deg] (default [0, 0, 0])"}),
                    "verify": bo("run verify_asset_physics_report after insertion (default true)"),
                    "include_hookup_markdown": bo("include generated engineering & PLC hook-up markdown guide (default false)")
                }),
                &["asset_id"],
            ),
            cad_insert_parametric_asset,
        ),
        ToolEntry::edit_project(
            "cad_connect_ports",
            Edits,
            "Rigidly transform assembly_b so that its named connection port_b mates flush and anti-parallel against port_a on assembly_a with aligned reference up vectors (e.g. conveyor_out -> conveyor_in, payload_mount -> base_mount).",
            obj(
                json!({
                    "assembly_a": st("fixed reference assembly name in project.assemblies"),
                    "port_a": st("port name on assembly_a (e.g. 'conveyor_out', 'payload_mount')"),
                    "assembly_b": st("assembly name in project.assemblies to transform into mated alignment"),
                    "port_b": st("port name on assembly_b (e.g. 'conveyor_in', 'base_mount')"),
                    "meta_a": json!({"type": "object", "description": "optional SimReadyMetadata JSON for assembly_a (inferred from kit asset_id_a when omitted)"}),
                    "meta_b": json!({"type": "object", "description": "optional SimReadyMetadata JSON for assembly_b (inferred from kit asset_id_b when omitted)"}),
                    "asset_id_a": st("optional kit asset id for assembly_a if meta_a is omitted"),
                    "asset_id_b": st("optional kit asset id for assembly_b if meta_b is omitted"),
                    "preset_a": st("optional preset for assembly_a when inferring meta_a"),
                    "preset_b": st("optional preset for assembly_b when inferring meta_b")
                }),
                &["assembly_a", "port_a", "assembly_b", "port_b"],
            ),
            cad_connect_ports,
        ),
        ToolEntry::read_project(
            "cad_asset_physics_report",
            ReadOnly,
            "Evaluate polyhedral mass, center of mass, bounding box, lowest-Z plane, kinematic joint limits, and Moller triangle-triangle solid interference for a SimReady kit asset or project assembly, plus a generated engineering & PLC hook-up markdown guide.",
            obj(
                json!({
                    "asset_id": st("optional kit asset id to build and verify directly"),
                    "preset": st("optional sizing preset when verifying by asset_id: Small | Default | Large"),
                    "params": json!({"type": "object", "description": "optional parameter overrides when verifying by asset_id"}),
                    "assembly": st("existing assembly name in project.assemblies (used when asset_id is omitted)"),
                    "metadata": json!({"type": "object", "description": "optional SimReadyMetadata JSON matching 'assembly'"}),
                    "include_hookup_markdown": bo("include generated context.md-style engineering & PLC hook-up guide (default true)")
                }),
                &[],
            ),
            cad_asset_physics_report,
        ),
        ToolEntry::edit_project(
            "cad_route_cable",
            Edits,
            "Auto-route an obstacle-avoiding 3D cable or hose around all solids in a CAD assembly using adaptive 3D grid A*, tangent-matched spline smoothing, minimum bend-radius and clearance verification, and watertight Bishop-frame tube sweeping.",
            obj(
                json!({
                    "assembly": st("target assembly name in project.assemblies (optional when project has one assembly)"),
                    "name": st("cable or hose identifier (default 'routed_cable')"),
                    "start_pos": json!({"type": "array", "items": {"type": "number"}, "description": "start anchor position [x, y, z] in m"}),
                    "start_dir": json!({"type": "array", "items": {"type": "number"}, "description": "outward start port unit normal [dx, dy, dz]"}),
                    "end_pos": json!({"type": "array", "items": {"type": "number"}, "description": "end anchor position [x, y, z] in m"}),
                    "end_dir": json!({"type": "array", "items": {"type": "number"}, "description": "outward end port unit normal [dx, dy, dz]"}),
                    "diameter_m": nu("outer cable/hose diameter [m] (default 0.016)"),
                    "min_bend_radius_m": nu("minimum permissible bend radius [m] (default 0.060)"),
                    "clearance_m": nu("minimum surface-to-surface obstacle clearance [m] (default 0.010)"),
                    "waypoints_hint": json!({"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "optional intermediate 3D guide waypoints [[x,y,z], ...] in m"}),
                    "color_rgba": json!({"type": "array", "items": {"type": "number"}, "description": "optional display color [r, g, b, a] in 0..1"}),
                    "add_to_assembly": bo("insert swept cable CadPart + instance into the assembly (default true)"),
                    "max_tendon_waypoints": int("maximum simplified waypoints returned for spatial_tendon binding (default 12)")
                }),
                &["start_pos", "end_pos"],
            ),
            cad_route_cable,
        ),
    ]
}

fn cad_list_assemblies_tool(p: &Project, _a: &Json) -> Result<String, String> {
    cad_list_assemblies(p)
}

fn unique_comp_name(p: &Project, base: &str) -> String {
    let stem = base.trim();
    let stem = if stem.is_empty() { "Part" } else { stem };
    if !p.components.iter().any(|c| c.name == stem) {
        return stem.to_string();
    }
    let mut n = 2usize;
    loop {
        let cand = format!("{stem}_{n}");
        if !p.components.iter().any(|c| c.name == cand) {
            return cand;
        }
        n += 1;
    }
}

fn unique_asm_name(p: &Project, base: &str) -> String {
    let stem = base.trim();
    let stem = if stem.is_empty() { "Assembly" } else { stem };
    if !p.assemblies.iter().any(|a| a.name == stem) {
        return stem.to_string();
    }
    let mut n = 2usize;
    loop {
        let cand = format!("{stem}_{n}");
        if !p.assemblies.iter().any(|a| a.name == cand) {
            return cand;
        }
        n += 1;
    }
}

fn find_assembly_idx(p: &Project, name: Option<&str>) -> Result<usize, String> {
    if let Some(q) = name.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(i) = p.assemblies.iter().position(|a| a.name == q) {
            return Ok(i);
        }
        if let Some(i) = p.assemblies.iter().position(|a| a.name.eq_ignore_ascii_case(q)) {
            return Ok(i);
        }
        if let Ok(idx) = q.parse::<usize>()
            && idx < p.assemblies.len()
        {
            return Ok(idx);
        }
        let avail: Vec<&str> = p.assemblies.iter().map(|a| a.name.as_str()).collect();
        return Err(format!(
            "no assembly '{q}' (available: {})",
            if avail.is_empty() { "(none)".into() } else { avail.join(", ") }
        ));
    }
    match p.assemblies.len() {
        0 => Err(
            "project has no CAD assemblies; create one with cad_create_sketch, cad_add_feature, or cad_import_assembly"
                .into(),
        ),
        1 => Ok(0),
        _ => {
            let avail: Vec<&str> = p.assemblies.iter().map(|a| a.name.as_str()).collect();
            Err(format!("multiple assemblies exist ({}); specify 'assembly'", avail.join(", ")))
        }
    }
}

fn find_or_create_assembly_idx(p: &mut Project, name: Option<&str>) -> Result<usize, String> {
    if let Some(q) = name.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(i) = p.assemblies.iter().position(|a| a.name == q || a.name.eq_ignore_ascii_case(q)) {
            return Ok(i);
        }
        p.assemblies.push(AssemblyAsset::new(q));
        return Ok(p.assemblies.len() - 1);
    }
    if p.assemblies.is_empty() {
        p.assemblies.push(AssemblyAsset::new("Assembly"));
        Ok(0)
    } else if p.assemblies.len() == 1 {
        Ok(0)
    } else {
        let avail: Vec<&str> = p.assemblies.iter().map(|a| a.name.as_str()).collect();
        Err(format!("multiple assemblies exist ({}); specify 'assembly'", avail.join(", ")))
    }
}

fn find_part_idx(asm: &AssemblyAsset, part_q: Option<&str>) -> Result<usize, String> {
    if let Some(q) = part_q.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(i) = asm.parts.iter().position(|pt| pt.id == q || pt.name == q) {
            return Ok(i);
        }
        if let Some(i) =
            asm.parts.iter().position(|pt| pt.id.eq_ignore_ascii_case(q) || pt.name.eq_ignore_ascii_case(q))
        {
            return Ok(i);
        }
        let avail: Vec<String> = asm.parts.iter().map(|pt| format!("{} ({})", pt.id, pt.name)).collect();
        return Err(format!(
            "assembly '{}' has no part '{q}' (parts: {})",
            asm.name,
            if avail.is_empty() { "(none)".into() } else { avail.join(", ") }
        ));
    }
    match asm.parts.len() {
        0 => Err(format!("assembly '{}' has no parts", asm.name)),
        1 => Ok(0),
        _ => {
            let avail: Vec<&str> = asm.parts.iter().map(|pt| pt.id.as_str()).collect();
            Err(format!("assembly '{}' has multiple parts ({}); specify 'part'", asm.name, avail.join(", ")))
        }
    }
}

fn find_or_create_part_idx(asm: &mut AssemblyAsset, part_q: Option<&str>) -> Result<usize, String> {
    if let Some(q) = part_q.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(i) = asm.parts.iter().position(|pt| {
            pt.id == q || pt.name == q || pt.id.eq_ignore_ascii_case(q) || pt.name.eq_ignore_ascii_case(q)
        }) {
            return Ok(i);
        }
        asm.parts.push(CadPart::new(q, q));
        if !asm.instances.iter().any(|inst| inst.part_id == q) {
            asm.instances.push(PartInstance {
                id: q.to_string(),
                name: q.to_string(),
                part_id: q.to_string(),
                transform: Transform3D::identity(),
                fixed: false,
                material_override: None,
                physics_role: PhysicsRole::RigidBody,
            });
        }
        return Ok(asm.parts.len() - 1);
    }
    if asm.parts.is_empty() {
        let pid = "part_1".to_string();
        asm.parts.push(CadPart::new(&pid, &pid));
        asm.instances.push(PartInstance {
            id: pid.clone(),
            name: pid.clone(),
            part_id: pid,
            transform: Transform3D::identity(),
            fixed: false,
            material_override: None,
            physics_role: PhysicsRole::RigidBody,
        });
        Ok(0)
    } else if asm.parts.len() == 1 {
        Ok(0)
    } else {
        let avail: Vec<&str> = asm.parts.iter().map(|pt| pt.id.as_str()).collect();
        Err(format!("assembly '{}' has multiple parts ({}); specify 'part'", asm.name, avail.join(", ")))
    }
}

fn parse_vec3_opt(obj: &Map<String, Json>, key: &str, default: [f64; 3]) -> Result<[f64; 3], String> {
    match obj.get(key).filter(|v| !v.is_null()) {
        None => Ok(default),
        Some(v) => params::vec3_of(v).ok_or_else(|| format!("'{key}' must be [x, y, z]")),
    }
}

fn parse_dim_value(v: &Json, known_params: &BTreeMap<String, f64>) -> Result<DimValue, String> {
    if let Some(n) = num_of(v) {
        return Ok(DimValue::Value(n));
    }
    if let Some(s) = v.as_str() {
        let t = s.trim();
        if t.is_empty() {
            return Err("dimension value string is empty".into());
        }
        if known_params.contains_key(t) {
            return Ok(DimValue::Param(t.to_string()));
        }
        if let Some(n) = params::num_in(v, "m") {
            return Ok(DimValue::Value(n));
        }
        return Ok(DimValue::from(t));
    }
    Err(format!("invalid dimension value: {v}"))
}

fn parse_dim_opt(
    obj: &Map<String, Json>,
    key: &str,
    default: f64,
    known_params: &BTreeMap<String, f64>,
) -> Result<DimValue, String> {
    match obj.get(key).filter(|v| !v.is_null()) {
        None => Ok(DimValue::Value(default)),
        Some(v) => parse_dim_value(v, known_params),
    }
}

fn parse_point_ref(v: &Json) -> Result<PointRef, String> {
    let o = v.as_object().ok_or("PointRef must be an object {entity, anchor}")?;
    let eid = o
        .get("entity")
        .and_then(num_of)
        .filter(|x| *x >= 0.0 && x.fract() == 0.0)
        .map(|x| EntityId(x as u32))
        .ok_or("PointRef missing integer 'entity'")?;
    if let Some(c) = o.get("corner").and_then(num_of) {
        return Ok(PointRef::corner(eid, (c as u8) % 4));
    }
    if let Some(ci) = o.get("control").and_then(num_of) {
        return Ok(PointRef { entity: eid, anchor: PointAnchor::Control(ci.max(0.0) as usize) });
    }
    let anchor_str = o.get("anchor").and_then(|x| x.as_str()).unwrap_or("origin");
    let n = norm(anchor_str);
    let anchor = match n.as_str() {
        "origin" | "point" => PointAnchor::Origin,
        "start" | "p1" => PointAnchor::Start,
        "end" | "p2" => PointAnchor::End,
        "center" | "centre" => PointAnchor::Center,
        "midpoint" | "mid" => PointAnchor::Midpoint,
        "corner0" => PointAnchor::Corner(0),
        "corner1" => PointAnchor::Corner(1),
        "corner2" => PointAnchor::Corner(2),
        "corner3" => PointAnchor::Corner(3),
        s if s.starts_with("corner") => {
            let idx = s[6..].parse::<u8>().map_err(|_| format!("invalid corner anchor '{anchor_str}'"))?;
            PointAnchor::Corner(idx % 4)
        }
        s if s.starts_with("control") => {
            let idx = s[7..].parse::<usize>().map_err(|_| format!("invalid control anchor '{anchor_str}'"))?;
            PointAnchor::Control(idx)
        }
        _ => {
            return Err(format!(
                "unknown PointAnchor '{anchor_str}'; use origin, start, end, center, midpoint, corner0..corner3, or control_N"
            ));
        }
    };
    Ok(PointRef { entity: eid, anchor })
}

fn parse_cad_entity_id(v: &Json, default_kind: omp_cad::CadEntityKind) -> Result<CadEntityId, String> {
    if let Some(s) = v.as_str() {
        let (fid_s, tag) =
            s.split_once(':').ok_or_else(|| format!("entity id string '{s}' must be 'feature_id:tag'"))?;
        let fid = fid_s.trim().parse::<u32>().map_err(|_| format!("invalid feature_id in '{s}'"))?;
        return Ok(CadEntityId { feature_id: fid, kind: default_kind, tag: tag.trim().to_string() });
    }
    let o = v.as_object().ok_or("CadEntityId must be 'feature_id:tag' or {feature_id, tag}")?;
    let fid = o.get("feature_id").and_then(num_of).map(|x| x as u32).ok_or("CadEntityId missing 'feature_id'")?;
    let tag = o.get("tag").and_then(|x| x.as_str()).ok_or("CadEntityId missing 'tag'")?.to_string();
    Ok(CadEntityId { feature_id: fid, kind: default_kind, tag })
}

fn parse_entity_id_list(
    obj: &Map<String, Json>,
    key: &str,
    kind: omp_cad::CadEntityKind,
) -> Result<Vec<CadEntityId>, String> {
    let Some(arr) = obj.get(key).and_then(|v| v.as_array()) else {
        return Ok(Vec::new());
    };
    arr.iter().map(|v| parse_cad_entity_id(v, kind)).collect()
}

pub(super) fn cad_create_sketch(p: &mut Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_or_create_assembly_idx(p, s_arg(a, "assembly"))?;
    let part_idx = find_or_create_part_idx(&mut p.assemblies[asm_idx], s_arg(a, "part"))?;
    let asm_name = p.assemblies[asm_idx].name.clone();
    let part = &mut p.assemblies[asm_idx].parts[part_idx];
    let part_id = part.id.clone();

    let next_sk_id = part.sketches.iter().map(|s| s.id).max().unwrap_or(0) + 1;
    let sk_name = s_arg(a, "name")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("Sketch_{next_sk_id}"));

    let offset = f_arg(a, "offset")?.unwrap_or(0.0);
    let plane = match norm(s_arg(a, "plane").unwrap_or("xy")).as_str() {
        "xy" => SketchPlane::XY { z: offset },
        "xz" => SketchPlane::XZ { y: offset },
        "yz" => SketchPlane::YZ { x: offset },
        "custom" => {
            let origin = arg(a, "origin").and_then(params::vec3_of).unwrap_or([0.0; 3]);
            let x_axis = arg(a, "x_axis").and_then(params::vec3_of).unwrap_or([1.0, 0.0, 0.0]);
            let y_axis = arg(a, "y_axis").and_then(params::vec3_of).unwrap_or([0.0, 1.0, 0.0]);
            SketchPlane::Custom { origin, x_axis, y_axis }
        }
        other => return Err(format!("unknown plane '{other}'; use XY, XZ, YZ, or Custom")),
    };

    let mut sk = if let Some(dxf_text) = s_arg(a, "dxf") {
        let mut imported = import_dxf_sketch(dxf_text)?;
        imported.id = next_sk_id;
        imported.name = sk_name.clone();
        imported.plane = plane;
        imported
    } else if let Some(dxf_path) = s_arg(a, "dxf_path") {
        let text = std::fs::read_to_string(dxf_path).map_err(|e| format!("cannot read DXF '{}': {e}", dxf_path))?;
        let mut imported = import_dxf_sketch(&text)?;
        imported.id = next_sk_id;
        imported.name = sk_name.clone();
        imported.plane = plane;
        imported
    } else {
        Sketch2D::new(next_sk_id, sk_name.clone(), plane)
    };

    if let Some(pmap) = arg(a, "params").and_then(|v| v.as_object()) {
        for (k, v) in pmap {
            let val = num_of(v).ok_or_else(|| format!("sketch param '{k}' must be a finite number"))?;
            sk.set_param(k.clone(), val);
        }
    }

    if let Some(ents) = arg(a, "entities").and_then(|v| v.as_array()) {
        for (ei, ev) in ents.iter().enumerate() {
            let o = ev.as_object().ok_or_else(|| format!("entities[{ei}] must be an object with 'type'"))?;
            let ty = o
                .get("type")
                .or_else(|| o.get("kind"))
                .and_then(|x| x.as_str())
                .ok_or_else(|| format!("entities[{ei}] missing 'type'"))?;
            let cons = o.get("construction").and_then(params::bool_of).unwrap_or(false);
            let num_k = |k: &str, def: f64| -> Result<f64, String> {
                match o.get(k) {
                    None => Ok(def),
                    Some(v) => num_of(v).ok_or_else(|| format!("entities[{ei}].{k} must be a number")),
                }
            };
            match norm(ty).as_str() {
                "point" | "pt" => {
                    sk.add_point(num_k("x", 0.0)?, num_k("y", 0.0)?, cons);
                }
                "line" | "segment" => {
                    sk.add_line(num_k("x1", 0.0)?, num_k("y1", 0.0)?, num_k("x2", 0.1)?, num_k("y2", 0.0)?, cons);
                }
                "circle" => {
                    let r = num_k("r", num_k("radius", 0.05)?)?;
                    sk.add_circle(num_k("cx", 0.0)?, num_k("cy", 0.0)?, r, cons);
                }
                "arc" => {
                    let r = num_k("r", num_k("radius", 0.05)?)?;
                    let sa = if let Some(v) = o.get("start_deg").and_then(num_of) {
                        v.to_radians()
                    } else {
                        num_k("start_angle", 0.0)?
                    };
                    let ea = if let Some(v) = o.get("end_deg").and_then(num_of) {
                        v.to_radians()
                    } else {
                        num_k("end_angle", std::f64::consts::FRAC_PI_2)?
                    };
                    sk.add_arc(num_k("cx", 0.0)?, num_k("cy", 0.0)?, r, sa, ea, cons);
                }
                "rect" | "rectangle" => {
                    sk.add_rect(
                        num_k("x", 0.0)?,
                        num_k("y", 0.0)?,
                        num_k("w", num_k("width", 0.1)?)?,
                        num_k("h", num_k("height", 0.1)?)?,
                        cons,
                    );
                }
                "polygon" | "regularpolygon" => {
                    let r = num_k("r", num_k("radius", 0.05)?)?;
                    let sides = o.get("sides").and_then(num_of).map(|x| x.max(3.0) as u32).unwrap_or(6);
                    let rot = if let Some(d) = o.get("rotation_deg").and_then(num_of) {
                        d.to_radians()
                    } else {
                        num_k("rotation", 0.0)?
                    };
                    sk.add_regular_polygon(num_k("cx", 0.0)?, num_k("cy", 0.0)?, r, sides, rot, cons);
                }
                "spline" => {
                    let pts_arr = o
                        .get("points")
                        .and_then(|x| x.as_array())
                        .ok_or_else(|| format!("entities[{ei}] spline requires 'points' [[x, y], ...]"))?;
                    let mut pts = Vec::with_capacity(pts_arr.len());
                    for pt in pts_arr {
                        let pa = pt.as_array().ok_or("spline point must be [x, y]")?;
                        if pa.len() < 2 {
                            return Err("spline point must have [x, y]".into());
                        }
                        pts.push([
                            num_of(&pa[0]).ok_or("spline x must be a number")?,
                            num_of(&pa[1]).ok_or("spline y must be a number")?,
                        ]);
                    }
                    let closed = o.get("closed").and_then(params::bool_of).unwrap_or(false);
                    sk.add_spline(pts, closed, cons);
                }
                other => {
                    return Err(format!(
                        "unknown sketch entity type '{other}'; use point, line, circle, arc, rect, polygon, or spline"
                    ));
                }
            }
        }
    }

    let entity_ids: Vec<u32> = sk.entities.iter().map(|e| e.id.0).collect();
    let closed_loops = extract_closed_loops(&sk, 24).len();
    let sk_id = part.add_sketch(sk);

    let out = json!({
        "assembly": asm_name,
        "part_id": part_id,
        "sketch_id": sk_id,
        "name": sk_name,
        "entity_count": entity_ids.len(),
        "entity_ids": entity_ids,
        "closed_loops": closed_loops,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_sketch_constraint(p: &mut Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let part_idx = find_part_idx(&p.assemblies[asm_idx], s_arg(a, "part"))?;
    let asm_name = p.assemblies[asm_idx].name.clone();
    let part = &mut p.assemblies[asm_idx].parts[part_idx];
    let part_id = part.id.clone();

    let sk_id = match u_arg(a, "sketch_id")? {
        Some(id) => id as u32,
        None => match part.sketches.len() {
            0 => return Err(format!("part '{part_id}' has no sketches; call cad_create_sketch first")),
            1 => part.sketches[0].id,
            _ => {
                let ids: Vec<String> = part.sketches.iter().map(|s| s.id.to_string()).collect();
                return Err(format!(
                    "part '{part_id}' has multiple sketches ({}); specify 'sketch_id'",
                    ids.join(", ")
                ));
            }
        },
    };

    let sk = part
        .sketches
        .iter_mut()
        .find(|s| s.id == sk_id)
        .ok_or_else(|| format!("part '{part_id}' has no sketch_id {sk_id}"))?;

    if let Some(pmap) = arg(a, "params").and_then(|v| v.as_object()) {
        for (k, v) in pmap {
            let val = num_of(v).ok_or_else(|| format!("sketch param '{k}' must be a finite number"))?;
            sk.set_param(k.clone(), val);
        }
    }

    let mut raw_list: Vec<&Json> = Vec::new();
    if let Some(arr) = arg(a, "constraints").and_then(|v| v.as_array()) {
        raw_list.extend(arr.iter());
    }
    if let Some(single) = arg(a, "constraint") {
        raw_list.push(single);
    }

    let mut added = 0usize;
    for (ci, cv) in raw_list.iter().enumerate() {
        let o = cv.as_object().ok_or_else(|| format!("constraints[{ci}] must be an object with 'type'"))?;
        let ty = o
            .get("type")
            .or_else(|| o.get("kind"))
            .and_then(|x| x.as_str())
            .ok_or_else(|| format!("constraints[{ci}] missing 'type'"))?;
        let ent_k = |k: &str| -> Result<EntityId, String> {
            o.get(k)
                .and_then(num_of)
                .filter(|x| *x >= 0.0 && x.fract() == 0.0)
                .map(|x| EntityId(x as u32))
                .ok_or_else(|| format!("constraints[{ci}] ({ty}) missing integer '{k}'"))
        };
        let pt_k = |k: &str| -> Result<PointRef, String> {
            parse_point_ref(o.get(k).ok_or_else(|| format!("constraints[{ci}] ({ty}) missing PointRef '{k}'"))?)
        };
        let dim_k = |k: &str| -> Result<DimValue, String> {
            let v = o.get(k).ok_or_else(|| format!("constraints[{ci}] ({ty}) missing '{k}'"))?;
            parse_dim_value(v, &sk.params)
        };

        let c = match norm(ty).as_str() {
            "fixed" => SketchConstraint::Fixed {
                target: pt_k("target")?,
                x: o.get("x").and_then(num_of).ok_or("Fixed missing number 'x'")?,
                y: o.get("y").and_then(num_of).ok_or("Fixed missing number 'y'")?,
            },
            "coincident" => SketchConstraint::Coincident { a: pt_k("a")?, b: pt_k("b")? },
            "horizontal" => SketchConstraint::Horizontal { entity: ent_k("entity")? },
            "vertical" => SketchConstraint::Vertical { entity: ent_k("entity")? },
            "parallel" => SketchConstraint::Parallel { a: ent_k("a")?, b: ent_k("b")? },
            "perpendicular" => SketchConstraint::Perpendicular { a: ent_k("a")?, b: ent_k("b")? },
            "tangent" => SketchConstraint::Tangent { a: ent_k("a")?, b: ent_k("b")? },
            "concentric" => SketchConstraint::Concentric { a: ent_k("a")?, b: ent_k("b")? },
            "equal" => SketchConstraint::Equal { a: ent_k("a")?, b: ent_k("b")? },
            "midpoint" => SketchConstraint::Midpoint { point: pt_k("point")?, line: ent_k("line")? },
            "symmetric" => SketchConstraint::Symmetric { a: pt_k("a")?, b: pt_k("b")?, axis_line: ent_k("axis_line")? },
            "distance" => SketchConstraint::Distance { a: pt_k("a")?, b: pt_k("b")?, value: dim_k("value")? },
            "horizontaldist" | "hdist" => {
                SketchConstraint::HorizontalDist { a: pt_k("a")?, b: pt_k("b")?, value: dim_k("value")? }
            }
            "verticaldist" | "vdist" => {
                SketchConstraint::VerticalDist { a: pt_k("a")?, b: pt_k("b")?, value: dim_k("value")? }
            }
            "length" => SketchConstraint::Length { entity: ent_k("entity")?, value: dim_k("value")? },
            "radius" => SketchConstraint::Radius { entity: ent_k("entity")?, value: dim_k("value")? },
            "diameter" => SketchConstraint::Diameter { entity: ent_k("entity")?, value: dim_k("value")? },
            "angledeg" | "angle" => {
                SketchConstraint::AngleDeg { a: ent_k("a")?, b: ent_k("b")?, value: dim_k("value")? }
            }
            other => {
                return Err(format!(
                    "unknown constraint type '{other}'; valid: Fixed, Coincident, Horizontal, Vertical, Parallel, Perpendicular, Tangent, Concentric, Equal, Midpoint, Symmetric, Distance, HorizontalDist, VerticalDist, Length, Radius, Diameter, AngleDeg"
                ));
            }
        };
        sk.add_constraint(c);
        added += 1;
    }

    let max_iters = u_arg(a, "max_iters")?.unwrap_or(100).max(1);
    let tol = f_arg(a, "tol")?.unwrap_or(1e-9).max(1e-15);
    let report = solve_sketch(sk, max_iters, tol);

    let out = json!({
        "assembly": asm_name,
        "part_id": part_id,
        "sketch_id": sk_id,
        "constraints_added": added,
        "total_constraints": sk.constraints.len(),
        "solve_report": report,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_add_feature(p: &mut Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_or_create_assembly_idx(p, s_arg(a, "assembly"))?;
    let part_idx = find_or_create_part_idx(&mut p.assemblies[asm_idx], s_arg(a, "part"))?;
    let asm_name = p.assemblies[asm_idx].name.clone();
    let kind_str = s_arg(a, "kind").ok_or("missing 'kind'")?;
    let empty_map = Map::new();
    let po = arg(a, "params").and_then(|v| v.as_object()).unwrap_or(&empty_map);

    // Pre-clone boolean target part if Boolean feature references another part in same assembly.
    let bool_target_part: Option<CadPart> = if norm(kind_str) == "boolean" {
        let tname = po
            .get("target_part")
            .and_then(|v| v.as_str())
            .ok_or("Boolean feature requires params.target_part (part id in same assembly)")?;
        let tidx = find_part_idx(&p.assemblies[asm_idx], Some(tname))?;
        Some(p.assemblies[asm_idx].parts[tidx].clone())
    } else {
        None
    };

    // Resolve density from material before mutably borrowing assembly.
    let mat_id_opt = p.assemblies[asm_idx].parts[part_idx].material_id.clone();
    let mat_density = mat_id_opt
        .as_deref()
        .and_then(|id| crate::materials::find_material(&p.materials, id))
        .map(|m| m.rho.eval(&crate::materials::MaterialState::default(), &p.tables))
        .filter(|r| r.is_finite() && *r > 0.0);
    let density = f_arg(a, "density")?.or(mat_density).unwrap_or(7850.0);

    let part = &mut p.assemblies[asm_idx].parts[part_idx];
    let part_id = part.id.clone();

    if let Some(pp) = arg(a, "part_params").and_then(|v| v.as_object()) {
        for (k, v) in pp {
            let val = num_of(v).ok_or_else(|| format!("part_params.{k} must be a finite number"))?;
            part.add_param(CadParam::new(k.clone(), val, "m"));
        }
    }

    let known_params: BTreeMap<String, f64> = part.parameters.iter().map(|(k, pr)| (k.clone(), pr.value)).collect();

    let default_op = if part.features.is_empty() { FeatureOp::NewBody } else { FeatureOp::Add };
    let op = match s_arg(a, "op") {
        None => default_op,
        Some(s) => match norm(s).as_str() {
            "add" | "union" => FeatureOp::Add,
            "cut" | "subtract" => FeatureOp::Cut,
            "intersect" => FeatureOp::Intersect,
            "newbody" | "new" => FeatureOp::NewBody,
            _ => return Err(format!("unknown op '{s}'; use Add, Cut, Intersect, or NewBody")),
        },
    };

    let feat_kind = parse_feature_kind_for_part(part, kind_str, po, op, &known_params, bool_target_part)?;

    let feat_name = s_arg(a, "name")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("{kind_str}_{}", part.features.len() + 1));

    let feat_id = part.add_feature(feat_name.clone(), feat_kind);
    let solid = evaluate_part(part, &BTreeMap::new())?;
    let mp = compute_mass_props(&solid, density);

    let faces: Vec<Json> = solid
        .faces
        .iter()
        .take(24)
        .map(|f| {
            json!({
                "id": format!("{}:{}", f.id.feature_id, f.id.tag),
                "area_m2": f.area,
                "normal": f.normal,
                "centroid": f.centroid,
            })
        })
        .collect();
    let edges: Vec<Json> = solid
        .edges
        .iter()
        .take(16)
        .map(|e| {
            json!({
                "id": format!("{}:{}", e.id.feature_id, e.id.tag),
                "length_m": e.length,
            })
        })
        .collect();

    let out = json!({
        "assembly": asm_name,
        "part_id": part_id,
        "feature_id": feat_id,
        "feature_name": feat_name,
        "verts": solid.verts.len(),
        "tris": solid.tris.len(),
        "face_count": solid.faces.len(),
        "edge_count": solid.edges.len(),
        "faces": faces,
        "edges": edges,
        "bbox": {"min": solid.bbox.0, "max": solid.bbox.1},
        "density_kg_m3": density,
        "mass_props": mp,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_import_assembly(p: &mut Project, a: &Json) -> Result<String, String> {
    let path_str = s_arg(a, "path").ok_or("missing 'path'")?;
    let path = Path::new(path_str);
    if !path.is_file() {
        return Err(format!("file not found: {}", path.display()));
    }
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Imported");
    let ext = s_arg(a, "format")
        .map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase())
        .unwrap_or_else(|| path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase());
    let fixed_single = b_arg(a, "fixed")?.unwrap_or(false);

    let mut asm = match ext.as_str() {
        "urdf" => {
            let text = std::fs::read_to_string(path).map_err(|e| format!("read error: {e}"))?;
            import_urdf(&text)?
        }
        "mjcf" => {
            let text = std::fs::read_to_string(path).map_err(|e| format!("read error: {e}"))?;
            mjcf_to_assembly(&import_mjcf_str(&text)?)
        }
        "xml" => {
            let text = std::fs::read_to_string(path).map_err(|e| format!("read error: {e}"))?;
            if is_mjcf_xml(&text) { mjcf_to_assembly(&import_mjcf_str(&text)?) } else { import_urdf(&text)? }
        }
        "3mf" => {
            let bytes = std::fs::read(path).map_err(|e| format!("read error: {e}"))?;
            import_3mf(&bytes)?
        }
        "stl" => {
            let bytes = std::fs::read(path).map_err(|e| format!("read error: {e}"))?;
            let solid = import_stl(&bytes)?;
            wrap_solid_as_assembly(stem, solid, "stl_mesh", fixed_single)
        }
        "step" | "stp" => crate::geom::solidcraft_bridge::import_step_to_assembly(&path.to_string_lossy(), stem, None)?,
        "obj" => {
            let text = std::fs::read_to_string(path).map_err(|e| format!("read error: {e}"))?;
            let solid = import_obj(&text)?;
            wrap_solid_as_assembly(stem, solid, "obj_mesh", fixed_single)
        }
        other => {
            return Err(format!(
                "unsupported CAD assembly format '{other}'; supported: step, stp, urdf, 3mf, stl, obj"
            ));
        }
    };

    let wanted_name = s_arg(a, "name").unwrap_or(&asm.name);
    asm.name = unique_asm_name(p, wanted_name);

    let (bmin, bmax) = assembly_bbox(&asm);
    let parts_summary: Vec<Json> =
        asm.parts.iter().map(|pt| json!({"id": pt.id, "name": pt.name, "features": pt.features.len()})).collect();
    let inst_summary: Vec<Json> = asm
        .instances
        .iter()
        .map(|i| json!({"id": i.id, "part_id": i.part_id, "fixed": i.fixed, "pos": i.transform.pos}))
        .collect();
    let joint_summary: Vec<Json> = asm
        .joints
        .iter()
        .map(|j| json!({"id": j.id, "kind": j.kind.omp_kind(), "part_a": j.part_a, "part_b": j.part_b}))
        .collect();
    let asm_name = asm.name.clone();
    p.assemblies.push(asm);

    let out = json!({
        "assembly": asm_name,
        "format": ext,
        "parts": parts_summary,
        "instances": inst_summary,
        "joints": joint_summary,
        "bbox": {"min": bmin, "max": bmax},
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

fn face_ids_of_solid(solid: &EvaluatedSolid) -> Vec<u32> {
    if solid.faces.is_empty() || solid.tris.is_empty() {
        return Vec::new();
    }
    let mut ids = vec![0u32; solid.tris.len()];
    for (fi, f) in solid.faces.iter().enumerate() {
        for &ti in &f.tri_indices {
            if ti < ids.len() {
                ids[ti] = fi as u32;
            }
        }
    }
    ids
}

fn wrap_solid_as_assembly(stem: &str, solid: EvaluatedSolid, tag: &str, fixed: bool) -> AssemblyAsset {
    let mut asm = AssemblyAsset::new(stem);
    let mut part = CadPart::new(stem, stem);
    let face_ids = face_ids_of_solid(&solid);
    part.add_feature(
        tag,
        CadFeatureKind::ImportedMesh { verts: solid.verts, tris: solid.tris, tag: tag.to_string(), face_ids },
    );
    asm.parts.push(part);
    asm.instances.push(PartInstance {
        id: stem.to_string(),
        name: stem.to_string(),
        part_id: stem.to_string(),
        transform: Transform3D::identity(),
        fixed,
        material_override: None,
        physics_role: PhysicsRole::RigidBody,
    });
    asm
}

fn assembly_bbox(asm: &AssemblyAsset) -> ([f64; 3], [f64; 3]) {
    let mut solids: HashMap<&str, EvaluatedSolid> = HashMap::new();
    for pt in &asm.parts {
        if let Ok(s) = evaluate_part(pt, &BTreeMap::new()) {
            solids.insert(pt.id.as_str(), s);
        }
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut any = false;
    for inst in &asm.instances {
        if let Some(s) = solids.get(inst.part_id.as_str()) {
            for &v in &s.verts {
                let w = inst.transform.transform_point(v);
                any = true;
                for k in 0..3 {
                    lo[k] = lo[k].min(w[k]);
                    hi[k] = hi[k].max(w[k]);
                }
            }
        }
    }
    if any { (lo, hi) } else { ([0.0; 3], [0.0; 3]) }
}

pub(super) fn cad_define_joint(p: &mut Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let asm = &mut p.assemblies[asm_idx];

    let part_b = s_arg(a, "part_b").ok_or("missing 'part_b'")?.trim().to_string();
    if !asm.instances.iter().any(|i| i.id == part_b) {
        let ids: Vec<&str> = asm.instances.iter().map(|i| i.id.as_str()).collect();
        return Err(format!("unknown instance part_b '{part_b}' (instances: {})", ids.join(", ")));
    }
    let part_a = s_arg(a, "part_a")
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("ground") && !s.eq_ignore_ascii_case("world"))
        .map(str::to_string);
    if let Some(ref pa) = part_a
        && !asm.instances.iter().any(|i| i.id == *pa)
    {
        let ids: Vec<&str> = asm.instances.iter().map(|i| i.id.as_str()).collect();
        return Err(format!("unknown instance part_a '{pa}' (instances: {})", ids.join(", ")));
    }

    let kind_s = s_arg(a, "kind").ok_or("missing 'kind'")?;
    let kind = match norm(kind_s).as_str() {
        "fixed" | "fixedjoint" => JointKind::Fixed,
        "revolute" | "hinge" => JointKind::Revolute,
        "prismatic" | "slider" => JointKind::Prismatic,
        "cylindrical" => JointKind::Cylindrical,
        "spherical" | "ball" => JointKind::Spherical,
        "planar" => JointKind::Planar,
        "revprismatic" | "revoluteprismatic" => JointKind::RevPrismatic,
        "pointonline" | "pointline" => JointKind::PointOnLine,
        "pointonplane" | "pointplane" => JointKind::PointOnPlane,
        "parallel" => JointKind::Parallel,
        "orthogonal" => JointKind::Orthogonal,
        "distance" | "distancez" => JointKind::Distance { distance: f_arg(a, "distance")?.unwrap_or(0.0) },
        "universal" | "cardan" => JointKind::Universal,
        "screw" => JointKind::Screw { pitch: f_arg(a, "pitch")?.unwrap_or(0.01) },
        "gear" | "gear3d" => JointKind::Gear {
            ratio: f_arg(a, "ratio")?.unwrap_or(1.0),
            radius_a: f_arg(a, "radius_a")?,
            radius_b: f_arg(a, "radius_b")?,
        },
        "rackpinion" => JointKind::RackPinion { radius: f_arg(a, "radius")?.unwrap_or(0.05) },
        "generic6dof" | "generic" | "genericjoint" => {
            let parse_b3 = |k: &str, def: [bool; 3]| -> Result<[bool; 3], String> {
                match arg(a, k) {
                    None => Ok(def),
                    Some(v) => {
                        let arr = v.as_array().ok_or_else(|| format!("'{k}' must be [bool, bool, bool]"))?;
                        if arr.len() != 3 {
                            return Err(format!("'{k}' must have 3 booleans"));
                        }
                        Ok([
                            params::bool_of(&arr[0]).ok_or("expected bool")?,
                            params::bool_of(&arr[1]).ok_or("expected bool")?,
                            params::bool_of(&arr[2]).ok_or("expected bool")?,
                        ])
                    }
                }
            };
            JointKind::Generic6Dof {
                lock_t: parse_b3("lock_t", [true, true, true])?,
                lock_r: parse_b3("lock_r", [false, false, false])?,
            }
        }
        other => {
            return Err(format!(
                "unknown joint kind '{other}'; valid: Fixed, Revolute, Prismatic, Cylindrical, Spherical, Planar, RevPrismatic, PointOnLine, PointOnPlane, Parallel, Orthogonal, Distance, Universal, Screw, Gear, RackPinion, Generic6Dof"
            ));
        }
    };

    let frame_origin = arg(a, "frame_origin").and_then(params::vec3_of).unwrap_or([0.0; 3]);
    let axis = arg(a, "axis").and_then(params::vec3_of).unwrap_or([0.0, 0.0, 1.0]);
    let axis_b = arg(a, "axis_b").and_then(params::vec3_of);
    let limits = match arg(a, "limits") {
        None => None,
        Some(v) => {
            let arr = v.as_array().ok_or("'limits' must be [min, max]")?;
            if arr.len() != 2 {
                return Err("'limits' must have 2 numbers [min, max]".into());
            }
            let lo = num_of(&arr[0]).ok_or("limits[0] must be a number")?;
            let hi = num_of(&arr[1]).ok_or("limits[1] must be a number")?;
            Some([lo, hi])
        }
    };
    let motor = match arg(a, "motor") {
        None => None,
        Some(v) => {
            let mo = v.as_object().ok_or("'motor' must be an object {kind, mode, value}")?;
            let mk_s = mo.get("kind").and_then(|x| x.as_str()).unwrap_or("rotational");
            let mk = match norm(mk_s).as_str() {
                "rotational" | "rot" | "motorrot" => JointMotorKind::Rotational,
                "linear" | "lin" | "motorlin" => JointMotorKind::Linear,
                _ => return Err(format!("unknown motor.kind '{mk_s}'; use rotational or linear")),
            };
            let mode = mo
                .get("mode")
                .and_then(|x| x.as_str())
                .unwrap_or(if mk == JointMotorKind::Rotational { "Speed" } else { "Position" })
                .to_string();
            let value = mo.get("value").and_then(num_of).unwrap_or(0.0);
            Some(JointMotorSpec { kind: mk, mode, value })
        }
    };

    let jid = s_arg(a, "id")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("joint_{}", asm.joints.len() + 1));
    let jname =
        s_arg(a, "name").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| jid.clone());

    let dof_removed = kind.dof_removed();
    let omp_kind = kind.omp_kind();
    let joint = AssemblyJoint {
        id: jid.clone(),
        name: jname.clone(),
        kind,
        part_a,
        part_b,
        frame_origin,
        axis,
        axis_b,
        limits,
        motor,
        offset_param: s_arg(a, "offset_param").map(str::to_string),
        source_mate: format!("mcp:{kind_s}"),
    };

    if let Some(existing) = asm.joints.iter_mut().find(|j| j.id == jid) {
        *existing = joint;
    } else {
        asm.joints.push(joint);
    }

    let out = json!({
        "assembly": asm.name,
        "joint_id": jid,
        "name": jname,
        "omp_kind": omp_kind,
        "dof_removed": dof_removed,
        "total_joints": asm.joints.len(),
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_migrate_assembly_joints(p: &Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let asm = &p.assemblies[asm_idx];
    let report = migrate_joints(asm);
    serde_json::to_string_pretty(&report).map_err(|e| e.to_string())
}

pub(super) fn cad_expose_parameter(p: &mut Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let part_idx = find_part_idx(&p.assemblies[asm_idx], s_arg(a, "part"))?;
    let param_name = s_arg(a, "param_name").ok_or("missing 'param_name'")?.trim().to_string();
    let exposed_name =
        s_arg(a, "exposed_name").map(str::trim).filter(|s| !s.is_empty()).unwrap_or(&param_name).to_string();

    let (part_id, val, unit, min_v, max_v) = {
        let part = &mut p.assemblies[asm_idx].parts[part_idx];
        let existing_p = part.parameters.get(&param_name).cloned();
        let sketch_val = part.sketches.iter().find_map(|s| s.params.get(&param_name).copied());
        let val = match f_arg(a, "value")? {
            Some(v) => v,
            None => existing_p.as_ref().map(|pr| pr.value).or(sketch_val).ok_or_else(|| {
                format!("parameter '{param_name}' not found on part '{}' or its sketches; pass 'value'", part.id)
            })?,
        };
        let unit = s_arg(a, "unit")
            .map(str::to_string)
            .or_else(|| existing_p.as_ref().map(|pr| pr.unit.clone()))
            .unwrap_or_else(|| "m".into());
        let min_v = f_arg(a, "min")?.or_else(|| existing_p.as_ref().and_then(|pr| pr.min));
        let max_v = f_arg(a, "max")?.or_else(|| existing_p.as_ref().and_then(|pr| pr.max));

        part.parameters.insert(
            param_name.clone(),
            CadParam {
                name: param_name.clone(),
                value: val,
                unit: unit.clone(),
                min: min_v,
                max: max_v,
                exposed_to_omp: true,
            },
        );
        (part.id.clone(), val, unit, min_v, max_v)
    };

    let exposed = ExposedCadParam {
        name: exposed_name.clone(),
        part_id: part_id.clone(),
        param_name: param_name.clone(),
        value: val,
        unit: unit.clone(),
        min: min_v,
        max: max_v,
    };
    let asm = &mut p.assemblies[asm_idx];
    if let Some(ex) = asm.exposed_params.iter_mut().find(|e| e.name == exposed_name) {
        *ex = exposed;
    } else {
        asm.exposed_params.push(exposed);
    }
    let asm_name = asm.name.clone();

    // Mirror into Project::cases.params so sweeps, opt, and UQ can drive it directly.
    let n_cases = p.cases.cases.len().max(1);
    if let Some(cp) = p.cases.params.iter_mut().find(|cp| cp.name == exposed_name) {
        cp.unit = unit.clone();
        if cp.values.is_empty() {
            cp.values = vec![val; n_cases];
        } else {
            cp.values[0] = val;
        }
    } else {
        p.cases.params.push(CaseParam {
            name: exposed_name.clone(),
            unit: unit.clone(),
            description: format!("CAD {asm_name}/{part_id}.{param_name}"),
            values: vec![val; n_cases],
        });
    }

    let out = json!({
        "assembly": asm_name,
        "part_id": part_id,
        "param_name": param_name,
        "exposed_name": exposed_name,
        "value": val,
        "unit": unit,
        "min": min_v,
        "max": max_v,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_assign_material(p: &mut Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let mat_q = s_arg(a, "material").ok_or("missing 'material'")?;
    let mat = crate::materials::find_material(&p.materials, mat_q).ok_or_else(|| {
        let sample: Vec<String> = crate::materials::library_materials().iter().take(10).map(|m| m.id.clone()).collect();
        format!("unknown material '{mat_q}'; examples: {}", sample.join(", "))
    })?;
    // Ensure material is registered in Project::materials so project stays self-contained.
    // (a material of an installed package brings the tables it refers to)
    crate::materials::adopt_library_material(&mut p.materials, &mut p.tables, &mat);

    let part_q = s_arg(a, "part");
    let inst_q = s_arg(a, "instance");
    if part_q.is_none() && inst_q.is_none() {
        return Err("specify 'part' and/or 'instance' to assign material to".into());
    }

    let mut target_names: Vec<String> = Vec::new();
    let asm_name = p.assemblies[asm_idx].name.clone();

    if let Some(pq) = part_q {
        let pidx = find_part_idx(&p.assemblies[asm_idx], Some(pq))?;
        let part = &mut p.assemblies[asm_idx].parts[pidx];
        part.material_id = Some(mat.id.clone());
        target_names.push(part.id.clone());
        target_names.push(part.name.clone());
    }
    if let Some(iq) = inst_q {
        let inst = p.assemblies[asm_idx]
            .instances
            .iter_mut()
            .find(|i| i.id == iq || i.name.eq_ignore_ascii_case(iq))
            .ok_or_else(|| format!("assembly '{asm_name}' has no instance '{iq}'"))?;
        inst.material_override = Some(mat.id.clone());
        target_names.push(inst.id.clone());
        target_names.push(inst.name.clone());
    }

    let t_k = f_arg(a, "temperature_k")?.unwrap_or(crate::materials::T_REF_K);
    let state = crate::materials::MaterialState::at_temp_k(t_k);
    let resolved = mat.resolve(&state, &p.tables);

    let mut synced = Vec::new();
    if b_arg(a, "sync_components")?.unwrap_or(true) {
        let tables_clone = p.tables.clone();
        for comp in &mut p.components {
            if target_names.iter().any(|tn| comp.name.eq_ignore_ascii_case(tn)) {
                crate::materials::apply_material_to_component_params(
                    &mat,
                    &state,
                    &tables_clone,
                    &comp.kind,
                    &mut comp.params,
                );
                synced.push(comp.name.clone());
            }
        }
    }

    let out = json!({
        "assembly": asm_name,
        "material_id": mat.id,
        "material_name": mat.name,
        "temperature_k": t_k,
        "rho_kg_m3": resolved.rho,
        "youngs_pa": resolved.youngs,
        "poisson": resolved.poisson,
        "k_th_w_mk": resolved.k_th,
        "synced_components": synced,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

fn convert_assembly_to_project_with_opts(
    asm: &AssemblyAsset,
    p: &mut Project,
    default_density: f64,
    clear_existing: bool,
    arrange: bool,
    opts: &ConvertOptions,
) -> Result<Json, String> {
    let mut report = crate::geom::cad_bridge::convert_assembly_to_project(asm, &p.materials, opts)?;

    // Honor a non-default fallback density for parts/instances that have no assigned material.
    let def_rho = crate::geom::cad_bridge::DEFAULT_CAD_DENSITY;
    if default_density.is_finite() && default_density > 0.0 && (default_density - def_rho).abs() > 1e-6 {
        let ratio = default_density / def_rho;
        let unmarked_inst_tags: Vec<String> = asm
            .instances
            .iter()
            .filter(|inst| {
                inst.material_override.is_none()
                    && asm.part(&inst.part_id).and_then(|pt| pt.material_id.as_ref()).is_none()
            })
            .map(|inst| format!("instance '{}'", inst.id))
            .collect();
        for comp in &mut report.project.components {
            if !unmarked_inst_tags.iter().any(|t| comp.note.contains(t)) {
                continue;
            }
            for k in ["density", "rho", "mass", "m"] {
                if let Some(Value::Num(v)) = comp.params.get_mut(k) {
                    *v *= ratio;
                }
            }
            for k in ["inertia", "inertia_xy"] {
                if let Some(Value::Vec3(v)) = comp.params.get_mut(k) {
                    v[0] *= ratio;
                    v[1] *= ratio;
                    v[2] *= ratio;
                }
            }
        }
    }

    // Merge referenced E1 materials, tables, and exposed case parameters into the target project.
    for mat in report.project.materials {
        if !p.materials.iter().any(|m| m.id == mat.id) {
            p.materials.push(mat);
        }
    }
    for tbl in report.project.tables {
        if !p.tables.iter().any(|t| t.name == tbl.name) {
            p.tables.push(tbl);
        }
    }
    let n_cases = p.cases.cases.len().max(1);
    for mut cp in report.project.cases.params {
        if !p.cases.has_param(&cp.name) {
            if cp.values.len() < n_cases {
                let fill = cp.values.first().copied().unwrap_or(0.0);
                cp.values.resize(n_cases, fill);
            }
            p.cases.params.push(cp);
        }
    }

    if clear_existing {
        p.components.clear();
        p.connections.clear();
        p.geometries.clear();
        p.next_id = 1;
        p.next_geom_id = 1;
    }

    // Remap and add GeometryAssets produced by cad_bridge.
    let mut gid_map: HashMap<u32, u32> = HashMap::new();
    for g in report.project.geometries {
        let old_id = g.id;
        let new_id = p.add_geometry(g);
        gid_map.insert(old_id, new_id);
    }

    // Remap and add Components (preserving real meshes, PhysicsRoles, materials, and cad_link).
    let existing_ground = p.components.iter().find(|c| c.kind == "ground").map(|c| c.id);
    let mut cid_map: HashMap<u32, u32> = HashMap::new();
    let mut bodies_out: Vec<Json> = Vec::new();
    let mut joints_out: Vec<Json> = Vec::new();
    let mut motors_out: Vec<Json> = Vec::new();

    for mut comp in report.project.components {
        let old_id = comp.id;
        if comp.kind == "ground"
            && let Some(egid) = existing_ground
        {
            cid_map.insert(old_id, egid);
            continue;
        }
        let new_id = p.next_id.max(1);
        p.next_id = new_id.saturating_add(1);
        comp.id = new_id;
        comp.name = unique_comp_name(p, &comp.name);
        if let Some(ref mut gr) = comp.geom
            && let Some(&ngid) = gid_map.get(&gr.asset_id)
        {
            gr.asset_id = ngid;
        }
        let summary = json!({
            "comp_id": new_id,
            "name": comp.name,
            "kind": comp.kind,
            "asset_id": comp.geom.as_ref().map(|g| g.asset_id),
        });
        if matches!(comp.kind.as_str(), "body" | "fe_solid" | "fe_shell" | "th_mass" | "cfd_body" | "cfd_domain") {
            bodies_out.push(summary);
        } else if comp.kind.starts_with("motor_") {
            motors_out.push(summary);
        } else if comp.kind != "ground" {
            joints_out.push(summary);
        }
        cid_map.insert(old_id, new_id);
        p.components.push(comp);
    }

    // Remap and add Connections.
    let mut connections_created = 0usize;
    for mut conn in report.project.connections {
        if let (Some(&na), Some(&nb)) = (cid_map.get(&conn.a.comp), cid_map.get(&conn.b.comp)) {
            conn.a.comp = na;
            conn.b.comp = nb;
            p.connections.push(conn);
            connections_created += 1;
        }
    }

    if arrange && !p.components.is_empty() {
        *p = crate::demos::layout::arrange(p.clone());
    }

    let issues = crate::subassembly::validate(p);
    let validation_errors = issues.iter().filter(|i| i.error).count();
    let interference_hits = report.interference.iter().filter(|pr| pr.intersects).count();

    Ok(json!({
        "assembly": asm.name,
        "bodies_created": report.bodies_created,
        "joints_created": report.joints_created,
        "motors_created": report.motors_created,
        "geometries_created": gid_map.len(),
        "connections_created": connections_created,
        "grubler_dof": report.migration.grubler_dof,
        "over_constrained": report.migration.over_constrained,
        "interference_pairs": interference_hits,
        "validation_errors": validation_errors,
        "bodies": bodies_out,
        "joints": joints_out,
        "motors": motors_out,
        "notes": report.notes,
        "warnings": report.migration.warnings,
    }))
}

pub(super) fn convert_assembly_to_project_inner(
    asm: &AssemblyAsset,
    p: &mut Project,
    default_density: f64,
    clear_existing: bool,
    arrange: bool,
) -> Result<Json, String> {
    convert_assembly_to_project_with_opts(asm, p, default_density, clear_existing, arrange, &ConvertOptions::default())
}

pub(super) fn cad_convert_to_model(p: &mut Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let asm = p.assemblies[asm_idx].clone();
    let default_density = f_arg(a, "default_density")?.unwrap_or(crate::geom::cad_bridge::DEFAULT_CAD_DENSITY);
    let clear_existing = b_arg(a, "clear_existing")?.unwrap_or(false);
    let arrange = b_arg(a, "arrange")?.unwrap_or(true);
    let opts = ConvertOptions {
        include_ground: b_arg(a, "include_ground")?.unwrap_or(true),
        use_fe_for_tagged: b_arg(a, "use_fe_for_tagged")?.unwrap_or(true),
        expose_case_params: b_arg(a, "expose_case_params")?.unwrap_or(true),
        ..ConvertOptions::default()
    };
    let out = convert_assembly_to_project_with_opts(&asm, p, default_density, clear_existing, arrange, &opts)?;
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_measure_interference(p: &Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let asm = &p.assemblies[asm_idx];
    let only_hit = b_arg(a, "only_intersecting")?.unwrap_or(false);

    let mut solids: BTreeMap<String, EvaluatedSolid> = BTreeMap::new();
    for part in &asm.parts {
        let s = evaluate_part(part, &BTreeMap::new())?;
        solids.insert(part.id.clone(), s);
    }
    let pairs = measure_interference(asm, &solids);
    let intersecting_count = pairs.iter().filter(|pr| pr.intersects).count();
    let min_clearance = pairs.iter().map(|pr| pr.min_clearance).fold(f64::INFINITY, f64::min);
    let shown: Vec<_> = pairs.into_iter().filter(|pr| !only_hit || pr.intersects).collect();

    let out = json!({
        "assembly": asm.name,
        "total_pairs": shown.len(),
        "intersecting_count": intersecting_count,
        "min_clearance_m": if min_clearance.is_finite() { json!(min_clearance) } else { Json::Null },
        "pairs": shown,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_prep(p: &mut Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let part_idx = find_part_idx(&p.assemblies[asm_idx], s_arg(a, "part"))?;
    let asm_name = p.assemblies[asm_idx].name.clone();
    let part_id = p.assemblies[asm_idx].parts[part_idx].id.clone();
    let solid = evaluate_part(&p.assemblies[asm_idx].parts[part_idx], &BTreeMap::new())?;
    let op_s = s_arg(a, "op").ok_or("missing 'op'")?;
    let apply = b_arg(a, "apply")?.unwrap_or(false);

    match norm(op_s).as_str() {
        "healmesh" | "heal" => {
            let weld_tol = f_arg(a, "weld_tol")?.unwrap_or(1e-6);
            let (healed, report) = heal_mesh(&solid, weld_tol);
            let (nv, nt) = (healed.verts.len(), healed.tris.len());
            if apply {
                let fids = face_ids_of_solid(&healed);
                let part = &mut p.assemblies[asm_idx].parts[part_idx];
                part.features.clear();
                part.add_feature(
                    "healed_mesh",
                    CadFeatureKind::ImportedMesh {
                        verts: healed.verts,
                        tris: healed.tris,
                        tag: "healed_surface".into(),
                        face_ids: fids,
                    },
                );
            }
            let out = json!({
                "assembly": asm_name,
                "part_id": part_id,
                "op": "heal_mesh",
                "applied": apply,
                "result_verts": nv,
                "result_tris": nt,
                "report": report,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "defeaturesolid" | "defeature" => {
            let min_face_area = f_arg(a, "min_face_area")?.unwrap_or(1e-6);
            let max_fillet_radius = f_arg(a, "max_fillet_radius")?.unwrap_or(0.002);
            let sliver_aspect = f_arg(a, "sliver_aspect")?.unwrap_or(20.0);
            let (defeat, report) = defeature_solid(&solid, min_face_area, max_fillet_radius, sliver_aspect);
            let (nv, nt) = (defeat.verts.len(), defeat.tris.len());
            if apply {
                let fids = face_ids_of_solid(&defeat);
                let part = &mut p.assemblies[asm_idx].parts[part_idx];
                part.features.clear();
                part.add_feature(
                    "defeatured_mesh",
                    CadFeatureKind::ImportedMesh {
                        verts: defeat.verts,
                        tris: defeat.tris,
                        tag: "defeatured_surface".into(),
                        face_ids: fids,
                    },
                );
            }
            let out = json!({
                "assembly": asm_name,
                "part_id": part_id,
                "op": "defeature_solid",
                "applied": apply,
                "result_verts": nv,
                "result_tris": nt,
                "report": report,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "extractmidsurface" | "midsurface" => {
            let max_thickness = f_arg(a, "max_thickness")?.unwrap_or(0.02);
            let mid = extract_midsurface(&solid, max_thickness)?;
            let mut created_asset_id: Option<u32> = None;
            if apply {
                let part_clone = p.assemblies[asm_idx].parts[part_idx].clone();
                let asset = crate::geom::cad_bridge::midsurface_to_geometry_asset(
                    &part_clone,
                    &mid,
                    part_clone.material_id.as_deref(),
                );
                created_asset_id = Some(p.add_geometry(asset));
            }
            let out = json!({
                "assembly": asm_name,
                "part_id": part_id,
                "op": "extract_midsurface",
                "applied": apply,
                "created_asset_id": created_asset_id,
                "verts": mid.verts.len(),
                "tris": mid.tris.len(),
                "pair_count": mid.pair_count,
                "mean_thickness_m": mid.mean_thickness,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "extractbeamcenterline" | "beamcenterline" | "beam" => {
            let beam = extract_beam_centerline(&solid)?;
            let mut created_asset_id: Option<u32> = None;
            if apply && beam.centerline.len() >= 2 {
                let (Some(&p_start), Some(&p_end)) = (beam.centerline.first(), beam.centerline.last()) else {
                    return Err("extracted beam centerline has fewer than 2 points".into());
                };
                let pts: Vec<crate::geom::ParamV3> =
                    beam.centerline.iter().map(|&pt| crate::geom::v3_num(pt)).collect();
                let asset_name = format!("{part_id} Beam Centerline");
                let asset = crate::geom::GeometryAsset {
                    id: 1,
                    name: asset_name.clone(),
                    dim: crate::geom::GeomDim::D1,
                    features: vec![crate::geom::GeomFeature {
                        id: 1,
                        name: asset_name,
                        enabled: true,
                        op: crate::geom::BoolOpOrMod::Union,
                        region: None,
                        shape: crate::geom::GeomOp::Polyline { pts, closed: false },
                    }],
                    interfaces: vec![
                        crate::geom::GeomInterfaceDef {
                            name: "start".into(),
                            entity_kind: crate::geom::GeomEntityKind::Point,
                            selectors: vec![crate::geom::GeomSelector::Nearest { point: p_start }],
                            surface_only: true,
                            frame_axis: Some(beam.principal_axis),
                            default_domain: None,
                        },
                        crate::geom::GeomInterfaceDef {
                            name: "end".into(),
                            entity_kind: crate::geom::GeomEntityKind::Point,
                            selectors: vec![crate::geom::GeomSelector::Nearest { point: p_end }],
                            surface_only: true,
                            frame_axis: Some(beam.principal_axis),
                            default_domain: None,
                        },
                    ],
                    mesh_spec: Some(crate::geom::MeshSpec {
                        size: (beam.length / 10.0).clamp(1e-3, 0.2),
                        ..crate::geom::MeshSpec::default_for(crate::geom::GeomDim::D1)
                    }),
                    next_feature_id: 2,
                    ..Default::default()
                };
                created_asset_id = Some(p.add_geometry(asset));
            }
            let out = json!({
                "assembly": asm_name,
                "part_id": part_id,
                "op": "extract_beam_centerline",
                "applied": apply,
                "created_asset_id": created_asset_id,
                "beam": beam,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "extractfluidvolume" | "fluidvolume" | "fluid" => {
            let mode_s = s_arg(a, "fluid_mode").unwrap_or("enclosure");
            let mode = match norm(mode_s).as_str() {
                "enclosure" | "external" => FluidVolumeMode::Enclosure {
                    pad_neg: arg(a, "pad_neg").and_then(params::vec3_of).unwrap_or([0.2, 0.2, 0.2]),
                    pad_pos: arg(a, "pad_pos").and_then(params::vec3_of).unwrap_or([0.5, 0.2, 0.2]),
                },
                "internalcavity" | "cavity" | "internal" => {
                    let empty = Map::new();
                    let obj_map = a.as_object().unwrap_or(&empty);
                    FluidVolumeMode::InternalCavity {
                        cap_faces: parse_entity_id_list(obj_map, "cap_faces", omp_cad::CadEntityKind::Face)?,
                    }
                }
                _ => return Err(format!("unknown fluid_mode '{mode_s}'; use enclosure or internal_cavity")),
            };
            let fluid = extract_fluid_volume(&solid, mode)?;
            let mp = compute_mass_props(&fluid, 1.0);
            let face_tags: Vec<String> = fluid.faces.iter().map(|f| f.id.tag.clone()).collect();
            let (nv, nt, bbox) = (fluid.verts.len(), fluid.tris.len(), fluid.bbox);
            let mut created_part_id: Option<String> = None;
            let mut created_asset_id: Option<u32> = None;
            if apply {
                let fpid = format!("{part_id}_fluid");
                let fids = face_ids_of_solid(&fluid);
                let mut fpart = CadPart::new(&fpid, format!("{part_id} Fluid"));
                let fluid_asset = crate::geom::cad_bridge::solid_to_geometry_asset(&fpart, &fluid, None);
                created_asset_id = Some(p.add_geometry(fluid_asset));
                fpart.add_feature(
                    "fluid_volume",
                    CadFeatureKind::ImportedMesh {
                        verts: fluid.verts,
                        tris: fluid.tris,
                        tag: "fluid_volume".into(),
                        face_ids: fids,
                    },
                );
                let asm = &mut p.assemblies[asm_idx];
                asm.parts.retain(|pt| pt.id != fpid);
                asm.parts.push(fpart);
                if !asm.instances.iter().any(|i| i.id == fpid) {
                    asm.instances.push(PartInstance {
                        id: fpid.clone(),
                        name: format!("{part_id} Fluid"),
                        part_id: fpid.clone(),
                        transform: Transform3D::identity(),
                        fixed: true,
                        material_override: None,
                        physics_role: PhysicsRole::CfdFluid,
                    });
                }
                created_part_id = Some(fpid);
            }
            let out = json!({
                "assembly": asm_name,
                "part_id": part_id,
                "op": "extract_fluid_volume",
                "applied": apply,
                "created_part_id": created_part_id,
                "created_asset_id": created_asset_id,
                "verts": nv,
                "tris": nt,
                "fluid_volume_m3": mp.volume,
                "surface_area_m2": mp.surface_area,
                "faces": face_tags,
                "bbox": {"min": bbox.0, "max": bbox.1},
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        other => Err(format!(
            "unknown cad_prep op '{other}'; valid: heal_mesh, defeature_solid, extract_midsurface, extract_beam_centerline, extract_fluid_volume"
        )),
    }
}

pub(super) fn cad_brep_command(p: &mut Project, a: &Json) -> Result<String, String> {
    let asm_name = s_arg(a, "assembly").ok_or("missing 'assembly'")?;
    let command = s_arg(a, "command").ok_or("missing 'command'")?;
    let params = a.get("params").cloned().unwrap_or_else(|| json!({}));

    let idx = if let Some(i) = p.assemblies.iter().position(|x| x.name == asm_name) {
        i
    } else {
        p.assemblies.push(AssemblyAsset::new(asm_name));
        p.assemblies.len() - 1
    };

    let (reply, bodies) =
        crate::geom::solidcraft_bridge::run_solidcraft_command_on_assembly(&mut p.assemblies[idx], command, params)?;
    let bodies_json: Vec<Json> = bodies
        .iter()
        .map(|b| {
            json!({
                "name": b.name,
                "volume_m3": b.volume_m3,
                "area_m2": b.area_m2,
                "centroid_m": b.centroid_m,
                "faces": b.faces_count,
                "edges": b.edges_count,
                "verts": b.verts_m.len(),
                "tris": b.tris.len(),
            })
        })
        .collect();
    let out = json!({
        "assembly": asm_name,
        "command": command,
        "reply": reply,
        "bodies": bodies_json,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

// =========================================================================
// Code-First SolidCraft B-rep & Assembly CRUD / Export / Relation Tools
// =========================================================================

pub(super) fn cad_brep_batch(p: &mut Project, a: &Json) -> Result<String, String> {
    let batch_json = if let Some(b) = arg(a, "batch") {
        b.clone()
    } else {
        let steps = arg(a, "steps")
            .or_else(|| arg(a, "commands"))
            .ok_or("cad_brep_batch requires 'steps' array (or 'batch' object)")?;
        let mut obj = Map::new();
        obj.insert("steps".into(), steps.clone());
        if let Some(v) = arg(a, "vars") {
            obj.insert("vars".into(), v.clone());
        }
        if let Some(asrt) = arg(a, "assertions") {
            obj.insert("assertions".into(), asrt.clone());
        }
        if let Some(rb) = b_arg(a, "rollback_on_error")? {
            obj.insert("rollback_on_error".into(), json!(rb));
        }
        if let Some(dr) = b_arg(a, "dry_run")? {
            obj.insert("dry_run".into(), json!(dr));
        }
        Json::Object(obj)
    };

    let asm_idx = find_or_create_assembly_idx(p, s_arg(a, "assembly"))?;
    let asm_name = p.assemblies[asm_idx].name.clone();

    let report =
        crate::geom::solidcraft_bridge::run_solidcraft_batch_on_assembly(&mut p.assemblies[asm_idx], &batch_json)?;
    let out = json!({
        "assembly": asm_name,
        "report": report,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_brep_measure(p: &Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let asm = &p.assemblies[asm_idx];
    let summary = crate::geom::solidcraft_bridge::measure_solidcraft_assembly(asm)?;
    let out = json!({
        "assembly": asm.name,
        "measure": summary,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_brep_topology(p: &Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let asm = &p.assemblies[asm_idx];
    if let Some(q) = arg(a, "query") {
        let res = crate::geom::solidcraft_bridge::query_solidcraft_topology(asm, q)?;
        let out = json!({
            "assembly": asm.name,
            "query": q,
            "result": res,
        });
        return serde_json::to_string_pretty(&out).map_err(|e| e.to_string());
    }
    let topo = crate::geom::solidcraft_bridge::topology_solidcraft_assembly(asm)?;
    let out = json!({
        "assembly": asm.name,
        "bodies": topo,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_brep_help(a: &Json) -> Result<String, String> {
    let filter = s_arg(a, "filter");
    let host = solidcraft_embed::SolidCraftHost::default();
    let catalog = host.command_catalog(filter);
    let out = json!({
        "filter": filter,
        "count": catalog.len(),
        "commands": catalog,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_brep_skill(a: &Json) -> Result<String, String> {
    let name = s_arg(a, "name");
    let val = solidcraft_embed::SolidCraftHost::skill_reference(name)?;
    serde_json::to_string_pretty(&val).map_err(|e| e.to_string())
}

fn physics_role_name(role: PhysicsRole) -> &'static str {
    match role {
        PhysicsRole::RigidBody => "RigidBody",
        PhysicsRole::FeSolid => "FeSolid",
        PhysicsRole::FeShell => "FeShell",
        PhysicsRole::ThermalSolid => "ThermalSolid",
        PhysicsRole::CfdSolid => "CfdSolid",
        PhysicsRole::CfdFluid => "CfdFluid",
        PhysicsRole::Ignore => "Ignore",
    }
}

fn parse_physics_role(s: &str) -> Result<PhysicsRole, String> {
    match norm(s).as_str() {
        "rigidbody" | "rigid" | "body" => Ok(PhysicsRole::RigidBody),
        "fesolid" | "solid" | "fe" | "fem" => Ok(PhysicsRole::FeSolid),
        "feshell" | "shell" => Ok(PhysicsRole::FeShell),
        "thermalsolid" | "thermal" | "heat" => Ok(PhysicsRole::ThermalSolid),
        "cfdsolid" | "cfdbody" => Ok(PhysicsRole::CfdSolid),
        "cfdfluid" | "fluid" => Ok(PhysicsRole::CfdFluid),
        "ignore" | "none" | "skip" => Ok(PhysicsRole::Ignore),
        _ => Err(format!(
            "unknown physics role '{s}'; valid: RigidBody, FeSolid, FeShell, ThermalSolid, CfdSolid, CfdFluid, Ignore"
        )),
    }
}

pub(super) fn cad_list_assemblies(p: &Project) -> Result<String, String> {
    let items: Vec<Json> = p
        .assemblies
        .iter()
        .enumerate()
        .map(|(i, asm)| {
            let (bmin, bmax) = assembly_bbox(asm);
            let roles: Vec<Json> = asm
                .instances
                .iter()
                .map(|inst| {
                    json!({
                        "id": inst.id,
                        "part_id": inst.part_id,
                        "role": physics_role_name(inst.physics_role),
                        "fixed": inst.fixed,
                    })
                })
                .collect();
            json!({
                "index": i,
                "name": asm.name,
                "has_brep_doc": asm.solidcraft_json.is_some(),
                "part_count": asm.parts.len(),
                "instance_count": asm.instances.len(),
                "joint_count": asm.joints.len(),
                "exposed_param_count": asm.exposed_params.len(),
                "instances": roles,
                "bbox": {"min": bmin, "max": bmax},
            })
        })
        .collect();
    let out = json!({
        "count": items.len(),
        "assemblies": items,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_get_assembly(p: &Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let asm = &p.assemblies[asm_idx];
    let include_sketches = b_arg(a, "include_sketch_entities")?.unwrap_or(true);
    let include_mass = b_arg(a, "include_mass_props")?.unwrap_or(false);
    let (bmin, bmax) = assembly_bbox(asm);

    let parts_json: Vec<Json> = asm
        .parts
        .iter()
        .map(|pt| {
            let sketches: Vec<Json> = pt
                .sketches
                .iter()
                .map(|sk| {
                    let ents: Vec<Json> = if include_sketches {
                        sk.entities
                            .iter()
                            .map(|e| {
                                json!({
                                    "id": e.id.0,
                                    "construction": e.construction,
                                    "kind": e.kind,
                                })
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                    json!({
                        "id": sk.id,
                        "name": sk.name,
                        "plane": sk.plane,
                        "params": sk.params,
                        "entity_count": sk.entities.len(),
                        "constraint_count": sk.constraints.len(),
                        "entities": ents,
                    })
                })
                .collect();
            let features: Vec<Json> = pt
                .features
                .iter()
                .map(|f| {
                    let kind_summary = match &f.kind {
                        CadFeatureKind::ImportedMesh { verts, tris, tag, face_ids } => json!({
                            "ImportedMesh": {
                                "tag": tag,
                                "verts": verts.len(),
                                "tris": tris.len(),
                                "has_face_ids": !face_ids.is_empty(),
                            }
                        }),
                        other => serde_json::to_value(other).unwrap_or(Json::Null),
                    };
                    json!({
                        "id": f.id,
                        "name": f.name,
                        "suppressed": f.suppressed,
                        "kind": kind_summary,
                    })
                })
                .collect();
            let mut po = json!({
                "id": pt.id,
                "name": pt.name,
                "material_id": pt.material_id,
                "parameters": pt.parameters,
                "sketches": sketches,
                "features": features,
            });
            if include_mass && let Ok(solid) = evaluate_part(pt, &BTreeMap::new()) {
                let rho = pt
                    .material_id
                    .as_deref()
                    .and_then(|id| crate::materials::find_material(&p.materials, id))
                    .map(|m| m.rho.eval(&crate::materials::MaterialState::default(), &p.tables))
                    .filter(|r| r.is_finite() && *r > 0.0)
                    .unwrap_or(crate::geom::cad_bridge::DEFAULT_CAD_DENSITY);
                po["mass_props"] = serde_json::to_value(compute_mass_props(&solid, rho)).unwrap_or(Json::Null);
                po["face_count"] = json!(solid.faces.len());
                po["edge_count"] = json!(solid.edges.len());
                po["bbox"] = json!({"min": solid.bbox.0, "max": solid.bbox.1});
            }
            po
        })
        .collect();

    let instances_json: Vec<Json> = asm
        .instances
        .iter()
        .map(|inst| {
            let rpy = inst.transform.to_rpy();
            json!({
                "id": inst.id,
                "name": inst.name,
                "part_id": inst.part_id,
                "fixed": inst.fixed,
                "physics_role": physics_role_name(inst.physics_role),
                "material_override": inst.material_override,
                "pos": inst.transform.pos,
                "quat": inst.transform.quat,
                "rpy_deg": [rpy[0].to_degrees(), rpy[1].to_degrees(), rpy[2].to_degrees()],
            })
        })
        .collect();

    let joints_json: Vec<Json> = asm
        .joints
        .iter()
        .map(|j| {
            json!({
                "id": j.id,
                "name": j.name,
                "kind": j.kind,
                "omp_kind": j.kind.omp_kind(),
                "part_a": j.part_a,
                "part_b": j.part_b,
                "frame_origin": j.frame_origin,
                "axis": j.axis,
                "axis_b": j.axis_b,
                "limits": j.limits,
                "motor": j.motor,
                "offset_param": j.offset_param,
                "source_mate": j.source_mate,
            })
        })
        .collect();

    let out = json!({
        "assembly": asm.name,
        "has_brep_doc": asm.solidcraft_json.is_some(),
        "bbox": {"min": bmin, "max": bmax},
        "parts": parts_json,
        "instances": instances_json,
        "joints": joints_json,
        "exposed_params": asm.exposed_params,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

fn check_feature_params(kind: &str, po: &Map<String, Json>, allowed: &[&str]) -> Result<(), String> {
    let mut unknown: Vec<&str> = po.keys().map(String::as_str).filter(|k| !allowed.contains(k)).collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        let plural = if unknown.len() == 1 { "parameter" } else { "parameters" };
        return Err(format!(
            "{kind} feature: unknown {plural} {}; accepted params: {}",
            unknown.iter().map(|k| format!("'{k}'")).collect::<Vec<_>>().join(", "),
            allowed.join(", ")
        ));
    }
    Ok(())
}

fn parse_feature_kind_for_part(
    part: &CadPart,
    kind_str: &str,
    po: &Map<String, Json>,
    op: FeatureOp,
    known_params: &BTreeMap<String, f64>,
    bool_target_part: Option<CadPart>,
) -> Result<CadFeatureKind, String> {
    let sketch_id_arg = || -> Result<u32, String> {
        if let Some(v) = po.get("sketch_id").or_else(|| po.get("profile_sketch_id")).and_then(num_of) {
            return Ok(v as u32);
        }
        if part.sketches.len() == 1 {
            return Ok(part.sketches[0].id);
        }
        Err("missing params.sketch_id".into())
    };
    match norm(kind_str).as_str() {
        "extrude" => {
            check_feature_params(
                "Extrude",
                po,
                &["sketch_id", "profile_sketch_id", "depth", "symmetric", "draft_deg"],
            )?;
            Ok(CadFeatureKind::Extrude {
                sketch_id: sketch_id_arg()?,
                depth: parse_dim_opt(po, "depth", 0.05, known_params)?,
                symmetric: po.get("symmetric").and_then(params::bool_of).unwrap_or(false),
                draft_deg: po.get("draft_deg").and_then(num_of).unwrap_or(0.0),
                op,
            })
        }
        "revolve" => {
            check_feature_params(
                "Revolve",
                po,
                &["sketch_id", "profile_sketch_id", "axis_origin", "axis_dir", "angle_deg", "segments"],
            )?;
            Ok(CadFeatureKind::Revolve {
                sketch_id: sketch_id_arg()?,
                axis_origin: parse_vec3_opt(po, "axis_origin", [0.0; 3])?,
                axis_dir: parse_vec3_opt(po, "axis_dir", [0.0, 1.0, 0.0])?,
                angle_deg: parse_dim_opt(po, "angle_deg", 360.0, known_params)?,
                segments: po.get("segments").and_then(num_of).map(|x| x.max(12.0) as usize).unwrap_or(32),
                op,
            })
        }
        "sweep" => {
            check_feature_params("Sweep", po, &["sketch_id", "profile_sketch_id", "path_pts"])?;
            let pts_arr = po
                .get("path_pts")
                .and_then(|v| v.as_array())
                .ok_or("Sweep requires params.path_pts [[x, y, z], ...]")?;
            let mut path_pts = Vec::with_capacity(pts_arr.len());
            for pt in pts_arr {
                path_pts.push(params::vec3_of(pt).ok_or("Sweep path_pts entry must be [x, y, z]")?);
            }
            Ok(CadFeatureKind::Sweep { profile_sketch_id: sketch_id_arg()?, path_pts, op })
        }
        "loft" => {
            check_feature_params("Loft", po, &["profiles"])?;
            let prof_arr = po
                .get("profiles")
                .and_then(|v| v.as_array())
                .ok_or("Loft requires params.profiles [[offset_m, sketch_id], ...]")?;
            let mut profiles = Vec::with_capacity(prof_arr.len());
            for item in prof_arr {
                if let Some(pair) = item.as_array()
                    && pair.len() >= 2
                {
                    let off = num_of(&pair[0]).ok_or("Loft profile offset must be a number")?;
                    let sid = num_of(&pair[1]).ok_or("Loft profile sketch_id must be an integer")? as u32;
                    profiles.push((off, sid));
                } else if let Some(mo) = item.as_object() {
                    let off = mo.get("offset").and_then(num_of).ok_or("Loft profile missing 'offset'")?;
                    let sid = mo.get("sketch_id").and_then(num_of).ok_or("Loft profile missing 'sketch_id'")? as u32;
                    profiles.push((off, sid));
                } else {
                    return Err("Loft profiles item must be [offset_m, sketch_id] or {offset, sketch_id}".into());
                }
            }
            Ok(CadFeatureKind::Loft { profiles, op })
        }
        "box" | "primitivebox" => {
            check_feature_params("Box", po, &["center", "size", "sx", "sy", "sz"])?;
            let size = match po.get("size").and_then(|v| v.as_array()) {
                Some(arr) if arr.len() == 3 => [
                    parse_dim_value(&arr[0], known_params)?,
                    parse_dim_value(&arr[1], known_params)?,
                    parse_dim_value(&arr[2], known_params)?,
                ],
                None => [
                    parse_dim_opt(po, "sx", 0.1, known_params)?,
                    parse_dim_opt(po, "sy", 0.1, known_params)?,
                    parse_dim_opt(po, "sz", 0.1, known_params)?,
                ],
                _ => return Err("Box params.size must be a 3-element array [sx, sy, sz]".into()),
            };
            Ok(CadFeatureKind::PrimitiveBox { center: parse_vec3_opt(po, "center", [0.0; 3])?, size, op })
        }
        "cylinder" | "primitivecylinder" => {
            check_feature_params("Cylinder", po, &["center", "axis", "radius", "height", "segments"])?;
            Ok(CadFeatureKind::PrimitiveCylinder {
                center: parse_vec3_opt(po, "center", [0.0; 3])?,
                axis: parse_vec3_opt(po, "axis", [0.0, 0.0, 1.0])?,
                radius: parse_dim_opt(po, "radius", 0.05, known_params)?,
                height: parse_dim_opt(po, "height", 0.1, known_params)?,
                segments: po.get("segments").and_then(num_of).map(|x| x.max(12.0) as usize).unwrap_or(32),
                op,
            })
        }
        "sphere" | "primitivesphere" => {
            check_feature_params("Sphere", po, &["center", "radius", "segments"])?;
            Ok(CadFeatureKind::PrimitiveSphere {
                center: parse_vec3_opt(po, "center", [0.0; 3])?,
                radius: parse_dim_opt(po, "radius", 0.05, known_params)?,
                segments: po.get("segments").and_then(num_of).map(|x| x.max(12.0) as usize).unwrap_or(24),
                op,
            })
        }
        "cone" | "primitivecone" => {
            check_feature_params("Cone", po, &["center", "axis", "radius_bottom", "radius_top", "height", "segments"])?;
            Ok(CadFeatureKind::PrimitiveCone {
                center: parse_vec3_opt(po, "center", [0.0; 3])?,
                axis: parse_vec3_opt(po, "axis", [0.0, 0.0, 1.0])?,
                radius_bottom: parse_dim_opt(po, "radius_bottom", 0.05, known_params)?,
                radius_top: parse_dim_opt(po, "radius_top", 0.02, known_params)?,
                height: parse_dim_opt(po, "height", 0.1, known_params)?,
                segments: po.get("segments").and_then(num_of).map(|x| x.max(12.0) as usize).unwrap_or(32),
                op,
            })
        }
        "shell" => {
            check_feature_params("Shell", po, &["thickness", "open_faces"])?;
            Ok(CadFeatureKind::Shell {
                thickness: parse_dim_opt(po, "thickness", 0.005, known_params)?,
                open_faces: parse_entity_id_list(po, "open_faces", omp_cad::CadEntityKind::Face)?,
            })
        }
        "fillet" => {
            check_feature_params("Fillet", po, &["edge_ids", "radius"])?;
            Ok(CadFeatureKind::Fillet {
                edge_ids: parse_entity_id_list(po, "edge_ids", omp_cad::CadEntityKind::Edge)?,
                radius: parse_dim_opt(po, "radius", 0.003, known_params)?,
            })
        }
        "chamfer" => {
            check_feature_params("Chamfer", po, &["edge_ids", "distance"])?;
            Ok(CadFeatureKind::Chamfer {
                edge_ids: parse_entity_id_list(po, "edge_ids", omp_cad::CadEntityKind::Edge)?,
                distance: parse_dim_opt(po, "distance", 0.003, known_params)?,
            })
        }
        "linearpattern" => {
            check_feature_params("LinearPattern", po, &["dir", "count", "spacing"])?;
            Ok(CadFeatureKind::LinearPattern {
                dir: parse_vec3_opt(po, "dir", [1.0, 0.0, 0.0])?,
                count: po.get("count").and_then(num_of).map(|x| x.max(1.0) as usize).unwrap_or(2),
                spacing: parse_dim_opt(po, "spacing", 0.1, known_params)?,
            })
        }
        "circularpattern" => {
            check_feature_params("CircularPattern", po, &["axis_origin", "axis_dir", "count", "total_angle_deg"])?;
            Ok(CadFeatureKind::CircularPattern {
                axis_origin: parse_vec3_opt(po, "axis_origin", [0.0; 3])?,
                axis_dir: parse_vec3_opt(po, "axis_dir", [0.0, 0.0, 1.0])?,
                count: po.get("count").and_then(num_of).map(|x| x.max(1.0) as usize).unwrap_or(4),
                total_angle_deg: po.get("total_angle_deg").and_then(num_of).unwrap_or(360.0),
            })
        }
        "mirror" => {
            check_feature_params("Mirror", po, &["plane_origin", "plane_normal"])?;
            Ok(CadFeatureKind::Mirror {
                plane_origin: parse_vec3_opt(po, "plane_origin", [0.0; 3])?,
                plane_normal: parse_vec3_opt(po, "plane_normal", [1.0, 0.0, 0.0])?,
            })
        }
        "hole" => {
            check_feature_params("Hole", po, &["center", "axis", "diameter", "depth"])?;
            Ok(CadFeatureKind::Hole {
                center: parse_vec3_opt(po, "center", [0.0; 3])?,
                axis: parse_vec3_opt(po, "axis", [0.0, 0.0, -1.0])?,
                diameter: parse_dim_opt(po, "diameter", 0.01, known_params)?,
                depth: parse_dim_opt(po, "depth", 0.05, known_params)?,
            })
        }
        "boolean" => {
            check_feature_params("Boolean", po, &["target_part", "bool_op", "op"])?;
            let bop_s = po.get("bool_op").or_else(|| po.get("op")).and_then(|v| v.as_str()).unwrap_or("subtract");
            let bop = match norm(bop_s).as_str() {
                "union" | "add" => BoolOp::Union,
                "subtract" | "cut" | "difference" => BoolOp::Subtract,
                "intersect" => BoolOp::Intersect,
                _ => return Err(format!("unknown bool_op '{bop_s}'; use Union, Subtract, or Intersect")),
            };
            let target_p = bool_target_part.ok_or("Boolean missing target_part")?;
            Ok(CadFeatureKind::Boolean { op: bop, target: BooleanTarget::Part(Box::new(target_p)) })
        }
        other => Err(format!(
            "unknown CAD feature kind '{other}'; valid: Extrude, Revolve, Sweep, Loft, Box, Cylinder, Sphere, Cone, Shell, Fillet, Chamfer, LinearPattern, CircularPattern, Mirror, Hole, Boolean"
        )),
    }
}

pub(super) fn cad_edit_feature(p: &mut Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let part_idx = find_part_idx(&p.assemblies[asm_idx], s_arg(a, "part"))?;
    let feat_id = u_arg(a, "feature_id")?.ok_or("missing 'feature_id'")? as u32;
    let asm_name = p.assemblies[asm_idx].name.clone();

    let empty_map = Map::new();
    let po = arg(a, "params").and_then(|v| v.as_object()).unwrap_or(&empty_map);
    let kind_opt = s_arg(a, "kind");
    let bool_target_part: Option<CadPart> = if kind_opt.is_some_and(|k| norm(k) == "boolean") {
        let tname = po
            .get("target_part")
            .and_then(|v| v.as_str())
            .ok_or("Boolean feature requires params.target_part (part id in same assembly)")?;
        let tidx = find_part_idx(&p.assemblies[asm_idx], Some(tname))?;
        Some(p.assemblies[asm_idx].parts[tidx].clone())
    } else {
        None
    };

    let mat_id_opt = p.assemblies[asm_idx].parts[part_idx].material_id.clone();
    let mat_density = mat_id_opt
        .as_deref()
        .and_then(|id| crate::materials::find_material(&p.materials, id))
        .map(|m| m.rho.eval(&crate::materials::MaterialState::default(), &p.tables))
        .filter(|r| r.is_finite() && *r > 0.0);
    let density = f_arg(a, "density")?.or(mat_density).unwrap_or(crate::geom::cad_bridge::DEFAULT_CAD_DENSITY);

    let part = &mut p.assemblies[asm_idx].parts[part_idx];
    let part_id = part.id.clone();

    if let Some(pp) = arg(a, "part_params").and_then(|v| v.as_object()) {
        for (k, v) in pp {
            let val = num_of(v).ok_or_else(|| format!("part_params.{k} must be a finite number"))?;
            part.add_param(CadParam::new(k.clone(), val, "m"));
        }
    }
    let known_params: BTreeMap<String, f64> = part.parameters.iter().map(|(k, pr)| (k.clone(), pr.value)).collect();

    let fidx = part.features.iter().position(|f| f.id == feat_id).ok_or_else(|| {
        let ids: Vec<String> = part.features.iter().map(|f| format!("#{} ({})", f.id, f.name)).collect();
        format!(
            "part '{part_id}' has no feature #{feat_id}; features: {}",
            if ids.is_empty() { "(none)".into() } else { ids.join(", ") }
        )
    })?;

    if let Some(kstr) = kind_opt {
        let op = match s_arg(a, "op") {
            None => {
                if fidx == 0 {
                    FeatureOp::NewBody
                } else {
                    FeatureOp::Add
                }
            }
            Some(s) => match norm(s).as_str() {
                "add" | "union" => FeatureOp::Add,
                "cut" | "subtract" => FeatureOp::Cut,
                "intersect" => FeatureOp::Intersect,
                "newbody" | "new" => FeatureOp::NewBody,
                _ => return Err(format!("unknown op '{s}'; use Add, Cut, Intersect, or NewBody")),
            },
        };
        let new_kind = parse_feature_kind_for_part(part, kstr, po, op, &known_params, bool_target_part)?;
        part.features[fidx].kind = new_kind;
    } else if !po.is_empty() {
        // Patch fields directly onto the existing CadFeatureKind variant JSON representation.
        let mut kind_val =
            serde_json::to_value(&part.features[fidx].kind).map_err(|e| format!("serialize feature kind: {e}"))?;
        if let Some(outer) = kind_val.as_object_mut()
            && let Some((variant_name, inner)) = outer.iter_mut().next()
            && let Some(inner_obj) = inner.as_object_mut()
        {
            let allowed: Vec<String> = inner_obj.keys().cloned().collect();
            let allowed_refs: Vec<&str> = allowed.iter().map(String::as_str).collect();
            check_feature_params(variant_name, po, &allowed_refs)?;
            for (k, v) in po {
                if inner_obj.get(k).is_some_and(|existing| {
                    existing.is_object()
                        && (existing.get("Value").is_some()
                            || existing.get("Param").is_some()
                            || existing.get("Expr").is_some())
                }) {
                    let dv = parse_dim_value(v, &known_params)?;
                    inner_obj.insert(k.clone(), serde_json::to_value(dv).unwrap_or_else(|_| v.clone()));
                } else {
                    inner_obj.insert(k.clone(), v.clone());
                }
            }
        }
        part.features[fidx].kind = serde_json::from_value(kind_val)
            .map_err(|e| format!("invalid parameter patch for feature #{feat_id}: {e} (or pass 'kind' to replace)"))?;
    }

    if let Some(nm) = s_arg(a, "name").map(str::trim).filter(|s| !s.is_empty()) {
        part.features[fidx].name = nm.to_string();
    }
    if let Some(sup) = b_arg(a, "suppressed")? {
        part.features[fidx].suppressed = sup;
    } else if let Some(en) = b_arg(a, "enabled")? {
        part.features[fidx].suppressed = !en;
    }

    let feat_name = part.features[fidx].name.clone();
    let suppressed = part.features[fidx].suppressed;
    let solid = evaluate_part(part, &BTreeMap::new())?;
    let mp = compute_mass_props(&solid, density);

    let out = json!({
        "assembly": asm_name,
        "part_id": part_id,
        "feature_id": feat_id,
        "feature_name": feat_name,
        "suppressed": suppressed,
        "verts": solid.verts.len(),
        "tris": solid.tris.len(),
        "face_count": solid.faces.len(),
        "edge_count": solid.edges.len(),
        "bbox": {"min": solid.bbox.0, "max": solid.bbox.1},
        "mass_props": mp,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_delete_feature(p: &mut Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let part_idx = find_part_idx(&p.assemblies[asm_idx], s_arg(a, "part"))?;
    let feat_id = u_arg(a, "feature_id")?.ok_or("missing 'feature_id'")? as u32;
    let asm_name = p.assemblies[asm_idx].name.clone();
    let part = &mut p.assemblies[asm_idx].parts[part_idx];
    let part_id = part.id.clone();

    let pos = part.features.iter().position(|f| f.id == feat_id).ok_or_else(|| {
        let ids: Vec<String> = part.features.iter().map(|f| format!("#{} ({})", f.id, f.name)).collect();
        format!(
            "part '{part_id}' has no feature #{feat_id}; features: {}",
            if ids.is_empty() { "(none)".into() } else { ids.join(", ") }
        )
    })?;
    let removed = part.features.remove(pos);
    let eval_ok = evaluate_part(part, &BTreeMap::new()).ok();
    let out = json!({
        "assembly": asm_name,
        "part_id": part_id,
        "deleted_feature_id": removed.id,
        "deleted_feature_name": removed.name,
        "remaining_features": part.features.len(),
        "verts": eval_ok.as_ref().map(|s| s.verts.len()).unwrap_or(0),
        "tris": eval_ok.as_ref().map(|s| s.tris.len()).unwrap_or(0),
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_set_instance_transform(p: &mut Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let inst_q = s_arg(a, "instance").ok_or("missing 'instance'")?.trim();
    let asm = &mut p.assemblies[asm_idx];
    let asm_name = asm.name.clone();
    let inst_idx =
        asm.instances.iter().position(|i| i.id == inst_q || i.name.eq_ignore_ascii_case(inst_q)).ok_or_else(|| {
            let avail: Vec<&str> = asm.instances.iter().map(|i| i.id.as_str()).collect();
            format!("assembly '{asm_name}' has no instance '{inst_q}' (instances: {})", avail.join(", "))
        })?;
    let inst = &mut asm.instances[inst_idx];

    let relative = b_arg(a, "relative")?.unwrap_or(false);
    let pos_opt = match arg(a, "pos") {
        Some(v) => Some(params::vec3_of(v).ok_or("'pos' must be [x, y, z] [m]")?),
        None => None,
    };
    let quat_opt = if let Some(qv) = arg(a, "quat") {
        let arr = qv.as_array().ok_or("'quat' must be [w, x, y, z]")?;
        if arr.len() != 4 {
            return Err("'quat' must have 4 numbers [w, x, y, z]".into());
        }
        let q = [
            num_of(&arr[0]).ok_or("quat[0] must be a number")?,
            num_of(&arr[1]).ok_or("quat[1] must be a number")?,
            num_of(&arr[2]).ok_or("quat[2] must be a number")?,
            num_of(&arr[3]).ok_or("quat[3] must be a number")?,
        ];
        let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        if n < 1e-12 {
            return Err("'quat' has zero length".into());
        }
        Some([q[0] / n, q[1] / n, q[2] / n, q[3] / n])
    } else if let Some(rv) = arg(a, "rot_deg").or_else(|| arg(a, "rpy_deg")) {
        let r = params::vec3_of(rv).ok_or("'rot_deg' must be [rx, ry, rz] [deg]")?;
        Some(Transform3D::from_pos_rpy([0.0; 3], [r[0].to_radians(), r[1].to_radians(), r[2].to_radians()]).quat)
    } else {
        None
    };

    if relative {
        let delta = Transform3D { pos: pos_opt.unwrap_or([0.0; 3]), quat: quat_opt.unwrap_or([1.0, 0.0, 0.0, 0.0]) };
        inst.transform = inst.transform.compose(&delta);
    } else {
        if let Some(pos) = pos_opt {
            inst.transform.pos = pos;
        }
        if let Some(q) = quat_opt {
            inst.transform.quat = q;
        }
    }
    if let Some(fx) = b_arg(a, "fixed")? {
        inst.fixed = fx;
    }

    let rpy = inst.transform.to_rpy();
    let out = json!({
        "assembly": asm_name,
        "instance": inst.id,
        "name": inst.name,
        "pos": inst.transform.pos,
        "quat": inst.transform.quat,
        "rpy_deg": [rpy[0].to_degrees(), rpy[1].to_degrees(), rpy[2].to_degrees()],
        "fixed": inst.fixed,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_set_physics_role(p: &mut Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let inst_q = s_arg(a, "instance").ok_or("missing 'instance'")?.trim();
    let role_s = s_arg(a, "role").ok_or("missing 'role'")?;
    let role = parse_physics_role(role_s)?;
    let asm = &mut p.assemblies[asm_idx];
    let asm_name = asm.name.clone();

    let mut updated = Vec::new();
    if inst_q == "*" || inst_q.eq_ignore_ascii_case("all") {
        for inst in &mut asm.instances {
            inst.physics_role = role;
            updated.push(inst.id.clone());
        }
    } else {
        let inst_idx =
            asm.instances.iter().position(|i| i.id == inst_q || i.name.eq_ignore_ascii_case(inst_q)).ok_or_else(
                || {
                    let avail: Vec<&str> = asm.instances.iter().map(|i| i.id.as_str()).collect();
                    format!("assembly '{asm_name}' has no instance '{inst_q}' (instances: {})", avail.join(", "))
                },
            )?;
        let inst = &mut asm.instances[inst_idx];
        inst.physics_role = role;
        updated.push(inst.id.clone());
    }

    let out = json!({
        "assembly": asm_name,
        "role": physics_role_name(role),
        "updated_instances": updated,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_detect_contacts_and_mates(p: &mut Project, a: &Json) -> Result<String, String> {
    let asm_idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let tol = f_arg(a, "tolerance")?.unwrap_or(1e-3).max(1e-6);
    let apply = b_arg(a, "apply")?.unwrap_or(false);
    let contact_kind = match s_arg(a, "contact_joint_kind").map(norm).as_deref() {
        None | Some("fixed") | Some("tie") | Some("weld") => JointKind::Fixed,
        Some("planar") => JointKind::Planar,
        Some(other) => return Err(format!("unknown contact_joint_kind '{other}'; use Fixed or Planar")),
    };
    let cyl_kind = match s_arg(a, "coaxial_joint_kind").map(norm).as_deref() {
        None | Some("cylindrical") => JointKind::Cylindrical,
        Some("revolute") => JointKind::Revolute,
        Some(other) => return Err(format!("unknown coaxial_joint_kind '{other}'; use Cylindrical or Revolute")),
    };

    let relations: Vec<DetectedRelation> = detect_assembly_relations(&p.assemblies[asm_idx], tol);
    let mut applied_joints: Vec<Json> = Vec::new();
    let asm_name = p.assemblies[asm_idx].name.clone();

    if apply {
        let asm = &mut p.assemblies[asm_idx];
        for (ri, rel) in relations.iter().enumerate() {
            let pair_exists = asm.joints.iter().any(|j| {
                matches!(j.part_a.as_deref(), Some(pa) if (pa == rel.instance_a && j.part_b == rel.instance_b) || (pa == rel.instance_b && j.part_b == rel.instance_a))
            });
            if pair_exists {
                continue;
            }
            let (jkind, tag) = match rel.kind {
                RelationKind::BondedContact => (contact_kind.clone(), "auto_bonded"),
                RelationKind::WeldSeam => (contact_kind.clone(), "auto_weld"),
                RelationKind::BoltedFlange => (contact_kind.clone(), "auto_flange"),
                RelationKind::RevoluteJoint => (JointKind::Revolute, "auto_revolute"),
                RelationKind::CylindricalJoint => (cyl_kind.clone(), "auto_cylindrical"),
            };
            let jid = format!("{tag}_{}_{}", ri + 1, asm.joints.len() + 1);
            let omp_kind = jkind.omp_kind();
            asm.joints.push(AssemblyJoint {
                id: jid.clone(),
                name: jid.clone(),
                kind: jkind,
                part_a: Some(rel.instance_a.clone()),
                part_b: rel.instance_b.clone(),
                frame_origin: rel.origin_m,
                axis: rel.axis,
                axis_b: None,
                limits: None,
                motor: None,
                offset_param: None,
                source_mate: format!("detected:{:?}", rel.kind),
            });
            applied_joints.push(json!({
                "joint_id": jid,
                "omp_kind": omp_kind,
                "part_a": rel.instance_a,
                "part_b": rel.instance_b,
                "relation": rel.kind,
            }));
        }
    }

    let out = json!({
        "assembly": asm_name,
        "tolerance_m": tol,
        "count": relations.len(),
        "applied": apply,
        "joints_added": applied_joints.len(),
        "added_joints": applied_joints,
        "relations": relations,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

/// Builds a standards-compliant 3MF ZIP archive (with `[Content_Types].xml`, `_rels/.rels`, and `3D/3dmodel.model`).
fn build_3mf_zip_bytes(model_xml: &[u8]) -> Result<Vec<u8>, String> {
    let content_types = br#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>"#;
    let rels = br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"#;

    let entries: &[(&str, &[u8])] =
        &[("[Content_Types].xml", content_types), ("_rels/.rels", rels), ("3D/3dmodel.model", model_xml)];

    let mut out = Vec::new();
    let mut cd: Vec<(String, u32, u32, u32, u32)> = Vec::new();

    for &(name, data) in entries {
        let offset = out.len() as u32;
        let crc = crc32_ieee(data);
        let mut enc = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(data).map_err(|e| format!("3MF deflate error: {e}"))?;
        let comp = enc.finish().map_err(|e| format!("3MF deflate finish: {e}"))?;
        let nb = name.as_bytes();

        out.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(&comp);

        cd.push((name.to_string(), crc, comp.len() as u32, data.len() as u32, offset));
    }

    let cd_offset = out.len() as u32;
    for (name, crc, comp_len, raw_len, local_off) in &cd {
        let nb = name.as_bytes();
        out.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&comp_len.to_le_bytes());
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&local_off.to_le_bytes());
        out.extend_from_slice(nb);
    }
    let cd_size = (out.len() as u32) - cd_offset;
    let count = cd.len() as u16;
    out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    Ok(out)
}

fn collect_world_mesh(
    p: &Project,
    asm_opt: Option<&str>,
    asset_arg: Option<&Json>,
    part_filter: Option<&str>,
) -> Result<(String, Vec<(String, Vec<[f64; 3]>, Vec<[u32; 3]>)>, Option<usize>), String> {
    if let Some(av) = asset_arg {
        let aid = super::geom_tools::find_geometry(p, av)?;
        let asset = p.geometry(aid).ok_or_else(|| format!("no geometry asset #{aid}"))?;
        let prev =
            crate::geom::eval::eval_preview(asset, &crate::geom::eval::case_env(&p.cases, 0), Some(&p.geometries))?;
        if prev.verts.is_empty() || prev.tris.is_empty() {
            return Err(format!("geometry asset #{} '{}' has no triangles to export", asset.id, asset.name));
        }
        return Ok((asset.name.clone(), vec![(asset.name.clone(), prev.verts, prev.tris)], None));
    }
    let asm_idx = find_assembly_idx(p, asm_opt)?;
    let asm = &p.assemblies[asm_idx];
    let mut parts_meshes = Vec::new();
    let mut solids = HashMap::new();
    for pt in &asm.parts {
        if let Ok(s) = evaluate_part(pt, &BTreeMap::new()) {
            solids.insert(pt.id.clone(), s);
        }
    }
    for inst in &asm.instances {
        if inst.physics_role == PhysicsRole::Ignore {
            continue;
        }
        if let Some(pf) = part_filter
            && !inst.id.eq_ignore_ascii_case(pf)
            && !inst.part_id.eq_ignore_ascii_case(pf)
            && !inst.name.eq_ignore_ascii_case(pf)
        {
            continue;
        }
        let Some(solid) = solids.get(&inst.part_id) else { continue };
        if solid.verts.is_empty() || solid.tris.is_empty() {
            continue;
        }
        let wverts: Vec<[f64; 3]> = solid.verts.iter().map(|&v| inst.transform.transform_point(v)).collect();
        parts_meshes.push((inst.name.clone(), wverts, solid.tris.clone()));
    }
    if parts_meshes.is_empty()
        && let Some(js) = asm.solidcraft_json.as_deref()
        && let Ok(mut host) = solidcraft_embed::SolidCraftHost::from_design_json(js)
    {
        for b in host.bodies_si() {
            if !b.verts_m.is_empty() && !b.tris.is_empty() {
                parts_meshes.push((b.name, b.verts_m, b.tris));
            }
        }
    }
    if parts_meshes.is_empty() {
        return Err(format!("assembly '{}' has no evaluable triangle geometry to export", asm.name));
    }
    Ok((asm.name.clone(), parts_meshes, Some(asm_idx)))
}

fn merge_surface_mesh(parts: &[(String, Vec<[f64; 3]>, Vec<[u32; 3]>)]) -> crate::geom::export_implicit::SurfaceMesh3D {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    for (_, vs, ts) in parts {
        let base = verts.len() as u32;
        verts.extend_from_slice(vs);
        for &[a, b, c] in ts {
            tris.push([a + base, b + base, c + base]);
        }
    }
    crate::geom::export_implicit::SurfaceMesh3D { verts, tris, normals: Vec::new() }
}

pub(super) fn cad_export(p: &Project, a: &Json) -> Result<String, String> {
    let path_str = s_arg(a, "path").ok_or("missing required 'path'")?;
    let path = Path::new(path_str);
    if let Some(parent) = path.parent().filter(|d| !d.as_os_str().is_empty())
        && !parent.is_dir()
    {
        return Err(format!("folder {} does not exist", parent.display()));
    }
    let fmt = s_arg(a, "format")
        .map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase())
        .unwrap_or_else(|| path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase());
    let asm_opt = s_arg(a, "assembly");
    let asset_opt = arg(a, "asset").or_else(|| arg(a, "asset_id"));
    let part_filter = s_arg(a, "part");
    let binary = b_arg(a, "binary")?.unwrap_or(true);

    match fmt.as_str() {
        "step" | "stp" => {
            if asset_opt.is_some() {
                return Err("STEP export requires an AssemblyAsset with an embedded B-rep CAD document (built via cad_brep_batch / cad_brep_command or imported from STEP); use stl, 3mf, obj, or usda for GeometryAsset export".into());
            }
            let asm_idx = find_assembly_idx(p, asm_opt)?;
            let asm = &p.assemblies[asm_idx];
            let js = asm.solidcraft_json.as_deref().ok_or_else(|| {
                format!(
                    "assembly '{}' has no embedded B-rep CAD document for STEP export; build with cad_brep_batch/cad_brep_command or export as stl/3mf/urdf/usda",
                    asm.name
                )
            })?;
            let mut host = solidcraft_embed::SolidCraftHost::from_design_json(js)?;
            host.export_step(path_str)?;
            let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            let out = json!({
                "path": path_str,
                "format": "step",
                "source": asm.name,
                "bytes": bytes,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "stl" => {
            if asset_opt.is_none()
                && part_filter.is_none()
                && binary
                && let Ok(asm_idx) = find_assembly_idx(p, asm_opt)
                && let Some(js) = p.assemblies[asm_idx].solidcraft_json.as_deref()
            {
                let mut host = solidcraft_embed::SolidCraftHost::from_design_json(js)?;
                host.export_stl(path_str)?;
                let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                let out = json!({
                    "path": path_str,
                    "format": "stl",
                    "source": p.assemblies[asm_idx].name,
                    "bytes": bytes,
                });
                return serde_json::to_string_pretty(&out).map_err(|e| e.to_string());
            }
            let (src_name, parts, _) = collect_world_mesh(p, asm_opt, asset_opt, part_filter)?;
            let mesh = merge_surface_mesh(&parts);
            let bytes_vec = crate::geom::export_implicit::export_stl_3d(&mesh, &src_name, binary);
            std::fs::write(path, &bytes_vec).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
            let out = json!({
                "path": path_str,
                "format": if binary { "stl_binary" } else { "stl_ascii" },
                "source": src_name,
                "verts": mesh.verts.len(),
                "tris": mesh.tris.len(),
                "bytes": bytes_vec.len(),
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "3mf" => {
            if asset_opt.is_none()
                && part_filter.is_none()
                && let Ok(asm_idx) = find_assembly_idx(p, asm_opt)
                && let Some(js) = p.assemblies[asm_idx].solidcraft_json.as_deref()
            {
                let mut host = solidcraft_embed::SolidCraftHost::from_design_json(js)?;
                host.export_3mf(path_str)?;
                let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                let out = json!({
                    "path": path_str,
                    "format": "3mf",
                    "source": p.assemblies[asm_idx].name,
                    "bytes": bytes,
                });
                return serde_json::to_string_pretty(&out).map_err(|e| e.to_string());
            }
            let (src_name, parts, _) = collect_world_mesh(p, asm_opt, asset_opt, part_filter)?;
            let mesh = merge_surface_mesh(&parts);
            let unit = match s_arg(a, "unit").map(|s| s.to_ascii_lowercase()).as_deref() {
                Some("m") | Some("meter") | Some("metre") => crate::geom::export_implicit::ThreeMfUnit::Meter,
                _ => crate::geom::export_implicit::ThreeMfUnit::Millimeter,
            };
            let xml = crate::geom::export_implicit::export_3mf_model_xml(&mesh, &src_name, unit);
            let zip = build_3mf_zip_bytes(xml.as_bytes())?;
            std::fs::write(path, &zip).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
            let out = json!({
                "path": path_str,
                "format": "3mf",
                "source": src_name,
                "verts": mesh.verts.len(),
                "tris": mesh.tris.len(),
                "bytes": zip.len(),
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "obj" => {
            let (src_name, parts, _) = collect_world_mesh(p, asm_opt, asset_opt, part_filter)?;
            let mut txt = String::new();
            let mut vbase = 1u32;
            for (gname, verts, tris) in &parts {
                txt += &format!("g {gname}\n");
                for v in verts {
                    txt += &format!("v {:.9} {:.9} {:.9}\n", v[0], v[1], v[2]);
                }
                for &[a, b, c] in tris {
                    txt += &format!("f {} {} {}\n", a + vbase, b + vbase, c + vbase);
                }
                vbase += verts.len() as u32;
            }
            std::fs::write(path, txt.as_bytes()).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
            let out = json!({
                "path": path_str,
                "format": "obj",
                "source": src_name,
                "parts": parts.len(),
                "bytes": txt.len(),
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "urdf" => {
            let (src_name, xml) = if let Some(av) = asset_opt {
                let aid = super::geom_tools::find_geometry(p, av)?;
                let asset = p.geometry(aid).ok_or_else(|| format!("no geometry asset #{aid}"))?;
                let prev = crate::geom::eval::eval_preview(
                    asset,
                    &crate::geom::eval::case_env(&p.cases, 0),
                    Some(&p.geometries),
                )?;
                let solid = omp_cad::build_evaluated_solid(prev.verts, prev.tris, Vec::new(), 0);
                let tmp = wrap_solid_as_assembly(&asset.name, solid, "geometry", true);
                (asset.name.clone(), export_urdf(&tmp))
            } else {
                let asm_idx = find_assembly_idx(p, asm_opt)?;
                let asm = &p.assemblies[asm_idx];
                (asm.name.clone(), export_urdf(asm))
            };
            std::fs::write(path, xml.as_bytes()).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
            let out = json!({
                "path": path_str,
                "format": "urdf",
                "source": src_name,
                "bytes": xml.len(),
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "usda" | "usd" => {
            let (src_name, parts, _) = collect_world_mesh(p, asm_opt, asset_opt, part_filter)?;
            const PALETTE: [[u8; 3]; 6] =
                [[110, 148, 186], [176, 186, 196], [196, 142, 92], [92, 164, 152], [154, 134, 178], [196, 118, 108]];
            let colored: Vec<_> = parts
                .into_iter()
                .enumerate()
                .map(|(i, (nm, vs, ts))| (nm, vs, ts, PALETTE[i % PALETTE.len()]))
                .collect();
            let src = crate::render::export::StillSource::from_meshes(&src_name, colored);
            let req = crate::render::export::StillRequest::default();
            let opts = crate::usd_export::UsdOptions::default();
            let rep = crate::usd_export::export_usda_with(
                &src,
                &crate::render::export::FrameSel::All,
                &req,
                path,
                &opts,
                &mut |_, _| true,
            )?;
            let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            let out = json!({
                "path": path_str,
                "format": "usda",
                "source": src_name,
                "prims": rep.prims,
                "bytes": bytes,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        other => Err(format!("unsupported cad_export format '{other}'; valid: step, stl, 3mf, obj, urdf, usda")),
    }
}

pub(super) fn cad_list_kit_assets(a: &Json) -> Result<String, String> {
    let category = s_arg(a, "category");
    let plc_ready_only = b_arg(a, "plc_ready_only")?.unwrap_or(false);
    let items = crate::geom::asset_kit::list_kit_assets(category, plc_ready_only);
    let plc_count = items.iter().filter(|e| e.plc_ready).count();
    let out = json!({
        "count": items.len(),
        "plc_ready_count": plc_count,
        "assets": items,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_insert_parametric_asset(p: &mut Project, a: &Json) -> Result<String, String> {
    let asset_id =
        s_arg(a, "asset_id").or_else(|| s_arg(a, "id")).ok_or_else(|| "missing required 'asset_id'".to_string())?;
    let preset = match s_arg(a, "preset") {
        Some(s) => omp_cad::SizePreset::parse(s)?,
        None => omp_cad::SizePreset::Default,
    };
    let mut overrides = BTreeMap::new();
    if let Some(obj) = arg(a, "params").or_else(|| arg(a, "overrides")).and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(n) = v.as_f64().filter(|x| x.is_finite()) {
                overrides.insert(k.clone(), n);
            } else if let Some(b) = v.as_bool() {
                overrides.insert(k.clone(), if b { 1.0 } else { 0.0 });
            }
        }
    }
    let pos =
        if let Some(v) = arg(a, "pos") { params::vec3_of(v).ok_or("'pos' must be [x, y, z] [m]")? } else { [0.0; 3] };
    let rot_deg = if let Some(v) = arg(a, "rot_deg") {
        params::vec3_of(v).ok_or("'rot_deg' must be [rx, ry, rz] [deg]")?
    } else {
        [0.0; 3]
    };
    let pose =
        Transform3D::from_pos_rpy(pos, [rot_deg[0].to_radians(), rot_deg[1].to_radians(), rot_deg[2].to_radians()]);

    let (mut asm, meta) = crate::geom::asset_kit::build_kit_asset(asset_id, preset, &overrides, pose)?;
    let desired_name = s_arg(a, "name").unwrap_or(&asm.name);
    asm.name = unique_asm_name(p, desired_name);

    let run_verify = b_arg(a, "verify")?.unwrap_or(true);
    let include_md = b_arg(a, "include_hookup_markdown")?.unwrap_or(false);
    let report = if run_verify || include_md { Some(omp_cad::verify_asset_physics_report(&asm, &meta)) } else { None };
    let hookup_md =
        if include_md { report.as_ref().map(|r| omp_cad::generate_hookup_markdown(&meta, r)) } else { None };

    let asm_name = asm.name.clone();
    let part_count = asm.parts.len();
    let inst_count = asm.instances.len();
    let joint_count = asm.joints.len();
    p.assemblies.push(asm);

    let out = json!({
        "assembly": asm_name,
        "asset_id": meta.asset_id,
        "preset": preset.as_str(),
        "parts": part_count,
        "instances": inst_count,
        "joints": joint_count,
        "metadata": meta,
        "physics_report": report,
        "hookup_markdown": hookup_md,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_connect_ports(p: &mut Project, a: &Json) -> Result<String, String> {
    let asm_a_name = s_arg(a, "assembly_a").ok_or_else(|| "missing required 'assembly_a'".to_string())?;
    let asm_b_name = s_arg(a, "assembly_b").ok_or_else(|| "missing required 'assembly_b'".to_string())?;
    let port_a = s_arg(a, "port_a").ok_or_else(|| "missing required 'port_a'".to_string())?;
    let port_b = s_arg(a, "port_b").ok_or_else(|| "missing required 'port_b'".to_string())?;

    let idx_a = find_assembly_idx(p, Some(asm_a_name))?;
    let idx_b = find_assembly_idx(p, Some(asm_b_name))?;
    if idx_a == idx_b {
        return Err("assembly_a and assembly_b must be distinct assemblies".into());
    }

    let meta_a: omp_cad::SimReadyMetadata = match arg(a, "meta_a") {
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| format!("invalid meta_a: {e}"))?,
        None => {
            let aid = s_arg(a, "asset_id_a").unwrap_or(&p.assemblies[idx_a].name);
            let preset = match s_arg(a, "preset_a") {
                Some(s) => omp_cad::SizePreset::parse(s)?,
                None => omp_cad::SizePreset::Default,
            };
            crate::geom::asset_kit::build_kit_asset(aid, preset, &BTreeMap::new(), Transform3D::identity())?.1
        }
    };
    let meta_b: omp_cad::SimReadyMetadata = match arg(a, "meta_b") {
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| format!("invalid meta_b: {e}"))?,
        None => {
            let bid = s_arg(a, "asset_id_b").unwrap_or(&p.assemblies[idx_b].name);
            let preset = match s_arg(a, "preset_b") {
                Some(s) => omp_cad::SizePreset::parse(s)?,
                None => omp_cad::SizePreset::Default,
            };
            crate::geom::asset_kit::build_kit_asset(bid, preset, &BTreeMap::new(), Transform3D::identity())?.1
        }
    };

    let asm_a_clone = p.assemblies[idx_a].clone();
    let delta = crate::geom::asset_kit::connect_assembly_ports(
        &asm_a_clone,
        &meta_a,
        port_a,
        &mut p.assemblies[idx_b],
        &meta_b,
        port_b,
    )?;
    let updated_meta_b = meta_b.transformed(&delta);

    let out = json!({
        "assembly_a": p.assemblies[idx_a].name,
        "port_a": port_a,
        "assembly_b": p.assemblies[idx_b].name,
        "port_b": port_b,
        "applied_transform": delta,
        "updated_meta_b": updated_meta_b,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_asset_physics_report(p: &Project, a: &Json) -> Result<String, String> {
    let include_md = b_arg(a, "include_hookup_markdown")?.unwrap_or(true);
    let (asm, meta) = if let Some(asset_id) = s_arg(a, "asset_id") {
        let preset = match s_arg(a, "preset") {
            Some(s) => omp_cad::SizePreset::parse(s)?,
            None => omp_cad::SizePreset::Default,
        };
        let mut overrides = BTreeMap::new();
        if let Some(obj) = arg(a, "params").or_else(|| arg(a, "overrides")).and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let Some(n) = v.as_f64().filter(|x| x.is_finite()) {
                    overrides.insert(k.clone(), n);
                }
            }
        }
        crate::geom::asset_kit::build_kit_asset(asset_id, preset, &overrides, Transform3D::identity())?
    } else {
        let idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
        let asm = p.assemblies[idx].clone();
        let meta: omp_cad::SimReadyMetadata = match arg(a, "metadata") {
            Some(v) => serde_json::from_value(v.clone()).map_err(|e| format!("invalid metadata: {e}"))?,
            None => {
                crate::geom::asset_kit::build_kit_asset(
                    &asm.name,
                    omp_cad::SizePreset::Default,
                    &BTreeMap::new(),
                    Transform3D::identity(),
                )?
                .1
            }
        };
        (asm, meta)
    };

    let report = omp_cad::verify_asset_physics_report(&asm, &meta);
    let hookup_md = if include_md { Some(omp_cad::generate_hookup_markdown(&meta, &report)) } else { None };

    let out = json!({
        "report": report,
        "hookup_markdown": hookup_md,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

pub(super) fn cad_route_cable(p: &mut Project, a: &Json) -> Result<String, String> {
    let idx = find_assembly_idx(p, s_arg(a, "assembly"))?;
    let name = s_arg(a, "name").unwrap_or("routed_cable").to_string();
    let start_pos =
        arg(a, "start_pos").and_then(params::vec3_of).ok_or("missing or invalid 'start_pos' [x, y, z] [m]")?;
    let start_dir = arg(a, "start_dir").and_then(params::vec3_of).unwrap_or([1.0, 0.0, 0.0]);
    let end_pos = arg(a, "end_pos").and_then(params::vec3_of).ok_or("missing or invalid 'end_pos' [x, y, z] [m]")?;
    let end_dir = arg(a, "end_dir").and_then(params::vec3_of).unwrap_or([-1.0, 0.0, 0.0]);
    let diameter_m = f_arg(a, "diameter_m")?.unwrap_or(0.016);
    let min_bend_radius_m = f_arg(a, "min_bend_radius_m")?.unwrap_or(0.060);
    let clearance_m = f_arg(a, "clearance_m")?.unwrap_or(0.010);
    let add_to_assembly = b_arg(a, "add_to_assembly")?.unwrap_or(true);
    let max_tendon_wps = u_arg(a, "max_tendon_waypoints")?.unwrap_or(12) as usize;

    let mut waypoints_hint = Vec::new();
    if let Some(arr) = arg(a, "waypoints_hint").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(pt) = params::vec3_of(item) {
                waypoints_hint.push(pt);
            }
        }
    }
    let color_rgba = match arg(a, "color_rgba").and_then(|v| v.as_array()) {
        Some(c) if c.len() == 4 => [
            c[0].as_f64().unwrap_or(0.95) as f32,
            c[1].as_f64().unwrap_or(0.55) as f32,
            c[2].as_f64().unwrap_or(0.10) as f32,
            c[3].as_f64().unwrap_or(1.0) as f32,
        ],
        _ => [0.95, 0.55, 0.10, 1.0],
    };

    let spec = CableRouteSpec {
        name: name.clone(),
        start_pos,
        start_dir,
        end_pos,
        end_dir,
        diameter_m,
        min_bend_radius_m,
        clearance_m,
        color_rgba,
        waypoints_hint,
    };
    let res = route_cable_around_assembly(&p.assemblies[idx], &spec)?;
    let tendon_waypoints = route_to_tendon_waypoints(&res, max_tendon_wps);

    let mut inserted_part_id = None;
    if add_to_assembly {
        let part_id = format!("cable_{}", name.replace(' ', "_").to_lowercase());
        let part = route_to_cad_part(&res, &part_id);
        let asm = &mut p.assemblies[idx];
        asm.parts.retain(|pt| pt.id != part_id);
        asm.instances.retain(|inst| inst.part_id != part_id);
        asm.parts.push(part);
        asm.instances.push(PartInstance {
            id: format!("{part_id}_inst"),
            name: name.clone(),
            part_id: part_id.clone(),
            transform: Transform3D::identity(),
            fixed: true,
            material_override: None,
            physics_role: PhysicsRole::Ignore,
        });
        inserted_part_id = Some(part_id);
    }

    let out = json!({
        "assembly": p.assemblies[idx].name,
        "name": res.name,
        "length_m": res.length_m,
        "min_achieved_bend_radius_m": res.min_achieved_bend_radius_m,
        "min_obstacle_clearance_m": res.min_obstacle_clearance_m,
        "bend_radius_ok": res.bend_radius_ok,
        "clearance_ok": res.clearance_ok,
        "centerline_points": res.centerline.len(),
        "mesh_verts": res.swept_verts.len(),
        "mesh_tris": res.swept_tris.len(),
        "inserted_part_id": inserted_part_id,
        "tendon_waypoints": tendon_waypoints,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}
