//! Parametric geometry and meshing MCP tools.

use super::params;
use super::tools::{
    Access, Effect, ToolEntry, arg, b_arg, bo, comp_ref, f_arg, find_arg, geom_ref, int, interfaces_str, name_of, norm,
    nu, obj, resolve_comp_name, s_arg, st, u_arg,
};
use crate::fe::{DEFAULT_CREASE_ANGLE, ElemShape, Mesh, Plane, elem_info};
use crate::geom::eval::{case_env, eval_asset_cached, eval_preview};
use crate::geom::mesh::{
    ResolvedInterface, compute_mesh_quality, mesh_asset_ready_with_assets, mesh_asset_with_assets, mesh_topology_hash,
    record_node_override, resolve_interfaces, resolve_mesh_params,
};
use crate::geom::sync::{allowed_geom_dims, prune_dangling_geom_connections};
use crate::geom::{
    BoolOpOrMod, ExtrudeTarget, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeomSelector,
    GeometryAsset, ImportSource, MeshPreset, MeshQuality, MeshSpec, NodeOverride, ParamNum, ParamV2, ParamV3,
    PreviewMesh, RegionTag, v2_num, v3_num,
};
use crate::geom2d::Seg;
use crate::library::{self, Domain};
use crate::model::{Component, Project, Value, fmt_num};
use serde_json::{Map, Value as Json, json};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use omp_core::math::{v3_cross, v3_dot, v3_norm as v3_len, v3_sub};

/// Tool registrations contributed to [`super::tools::tool_defs`].
pub(super) fn entries() -> Vec<ToolEntry> {
    use Effect::*;
    vec![
        ToolEntry::read_project(
            "list_geometries",
            ReadOnly,
            "List every shared GeometryAsset in the model (id, name, dimension, feature summary, regions, interfaces, meshing settings, and which components bind each asset). Use get_geometry for all features, selector details, and node IDs.",
            obj(json!({}), &[]),
            list_geometries_tool,
        ),
        ToolEntry::read_project(
            "get_geometry",
            ReadOnly,
            "Inspect a GeometryAsset in full: every feature (#id, op, name, enabled, region, parameters), regions, interfaces (selectors and node overrides), MeshSpec, bound components, optional B-rep face/edge topology summary (include_topology=true), and optional mesh node IDs and [x, y, z] m coordinates (with optional near/radius spatial filter for add_nodes/remove_nodes).",
            obj(
                json!({
                    "asset": geom_ref("geometry asset id or name (list_geometries)"),
                    "include_nodes": bo("include mesh node IDs and [x, y, z] m coordinates (default false; automatically true when 'near' is given)"),
                    "include_topology": bo("include evaluated PreviewMesh B-rep face/edge topology summary (default false)"),
                    "near": json!({"type": "array", "items": {"type": "number"}, "description": "optional [x, y, z] m point to filter/sort mesh nodes by distance"}),
                    "radius": nu("optional radius [m] around 'near' to filter nodes"),
                    "max_nodes": int("maximum mesh nodes to return when include_nodes or near is given (default 50, max 200)"),
                    "case": int("case index for evaluating parametric preview/mesh (default 0)")
                }),
                &["asset"],
            ),
            get_geometry,
        ),
        ToolEntry::read_project(
            "inspect_geometry_topology",
            ReadOnly,
            "Inspect topological faces and edges of a GeometryAsset PreviewMesh: groups triangles by face_ids and feature segments by edge_ids, classifies surfaces (planar / cylindrical / curved), computes area [m²], length [m], centroid [m], outward normal, cylinder axis/radius, and bbox, and supports spatial filter queries (top_face, bottom_face, largest_planar_face, coplanar_with, cylindrical_faces, edges_along_axis, nearest_face, nearest_edge, normal_aligned_with).",
            obj(
                json!({
                    "asset": geom_ref("geometry asset id or name (list_geometries)"),
                    "kind": json!({
                        "type": "string",
                        "enum": ["all", "top_face", "bottom_face", "largest_planar_face", "coplanar_with", "cylindrical_faces", "edges_along_axis", "nearest_face", "nearest_edge", "normal_aligned_with"],
                        "description": "spatial filter kind (default 'all')"
                    }),
                    "axis": json!({"type": "array", "items": {"type": "number"}, "description": "direction axis [ax, ay, az] for top_face, bottom_face, cylindrical_faces, or edges_along_axis (default [0, 0, 1])"}),
                    "normal": json!({"type": "array", "items": {"type": "number"}, "description": "target unit normal [nx, ny, nz] for coplanar_with or normal_aligned_with"}),
                    "point": json!({"type": "array", "items": {"type": "number"}, "description": "3D reference point [x, y, z] [m] for coplanar_with, nearest_face, or nearest_edge"}),
                    "face_id": int("existing face_id to match against in coplanar_with (alternative to point + normal)"),
                    "tol": nu("distance tolerance [m] for top_face, bottom_face, and coplanar_with (default 1e-4)"),
                    "angle_tol_deg": nu("angular alignment tolerance [deg] for coplanar_with, cylindrical_faces, edges_along_axis, and normal_aligned_with (default 5.0)"),
                    "allow_opposite": bo("match anti-parallel normals in coplanar_with (default true) or normal_aligned_with (default false)"),
                    "min_radius_m": nu("cylindrical_faces: optional minimum radius filter [m]"),
                    "max_radius_m": nu("cylindrical_faces: optional maximum radius filter [m]"),
                    "limit": int("maximum faces/edges to return (default 64 for all, 1 for largest_planar_face, 5 for nearest_*, max 256)"),
                    "case": int("case index for evaluating parametric geometry (default 0)")
                }),
                &["asset"],
            ),
            inspect_geometry_topology,
        ),
        ToolEntry::edit_project(
            "create_geometry",
            Edits,
            "Create a 1D, 2D, or 3D GeometryAsset (empty or from a parametric preset primitive, or with embedded_b64 import bytes) and return its asset_id. For file-path imports from disk, use import_geometry.",
            obj(
                json!({
                    "name": st("unique asset name (default: generated)"),
                    "dim": st("1D | 2D | 3D (default: inferred from preset, else 3D)"),
                    "preset": st("optional initial shape: 3D (Box, Sphere, Cylinder, Cone, Torus, Ellipsoid, Gear, GearRack), 2D (Rect, Circle, Ellipse, Polygon, RegularPolygon, AirfoilNaca), 1D (Line, Arc, Polyline, Helix, Spline)"),
                    "params": json!({"type": "object", "description": "optional preset fields (numbers, unit strings like '20 mm', or '[param]' expressions). 3D: Box {center [m], size [m], rot_deg [deg]}, Sphere {center [m], radius [m]}, Cylinder {a [m], b [m], radius [m]}, Cone {a [m], b [m], ra [m], rb [m]}, Torus {center [m], axis, major [m], minor [m]}, Ellipsoid {center [m], semi [m]}, Gear {gear_kind? (external|internal|bevel), tooth_form? (spur|helical|herringbone|straight|spiral), teeth?, mate_teeth?, module_m? [m], pressure_angle_deg? [deg], helix_angle_deg? [deg], shaft_angle_deg? [deg], face_width_m? [m], profile_shift?, ha_star?, hf_star?, rho_fp_star?, backlash_m? [m], tip_relief_m? [m], tip_relief_len_frac?, tip_relief_exp?, root_relief_m? [m], profile_crowning_m? [m], lead_crowning_m? [m], end_relief_m? [m], helix_slope_mod_m? [m], tip_chamfer_m? [m], edge_chamfer_m? [m], bore_radius_m? [m], rim_thickness_m? [m], hub_radius_m? [m], hub_length_m? [m], web_thickness_m? [m], lightening_holes?, lightening_hole_radius_m? [m], center? [m], rot_deg? [deg], phase_deg? [deg]}, GearRack {n_teeth?, module_m? [m], pressure_angle_deg? [deg], helix_angle_deg? [deg], face_width_m? [m], backing_height_m? [m], ha_star?, hf_star?, backlash_m? [m], tip_relief_m? [m], lead_crowning_m? [m], edge_chamfer_m? [m], center? [m], rot_deg? [deg]}. 2D: Rect {center [m], size [m], angle_deg [deg]}, Circle {center [m], radius [m]}, Ellipse {center [m], semi [m], angle_deg [deg]}, Polygon {pts [[x,y] m]}, RegularPolygon {center [m], radius [m], sides, angle_deg [deg]}, AirfoilNaca {code, chord [m], origin [m], angle_deg [deg], n_pts}. 1D: Line {a [m], b [m]}, Arc {center [m], start [m], axis, angle_deg [deg]}, Polyline {pts [[x,y,z] m], closed}, Helix {center [m], axis, radius [m], pitch [m], turns}, Spline {ctrl [[x,y,z] m], closed, samples}"}),
                    "plane_origin": json!({"type": "array", "items": {"type": "number"}, "description": "2D plane origin [x, y, z] m (default [0, 0, 0])"}),
                    "plane_rot": json!({"type": "array", "items": {"type": "number"}, "description": "2D plane Euler angles [rx, ry, rz] deg (default [0, 0, 0])"})
                }),
                &[],
            ),
            create_geometry,
        ),
        ToolEntry::edit_project(
            "import_geometry",
            Files,
            "Import a CAD, mesh, or points file from disk into a new GeometryAsset (or append an import feature to an existing asset when 'asset' is given). Supports STEP/IGES/BREP/STL/OBJ (SurfaceImport / ShellMeshImport), volume meshes and FE decks .msh (Gmsh), .inp (Abaqus / CalculiX), .bdf / .nas (Nastran), .dat (Abaqus / generic deck), .node / .ele (TetGen) and .vtk / .vtu (VolumeImport), and .csv (PointsCsv).",
            obj(
                json!({
                    "path": st("file path on disk to import (alias: import_path)"),
                    "asset": geom_ref("optional existing geometry asset id or name to append the import feature to (omit to create a new asset)"),
                    "apply_deck": bo("Nastran / Abaqus deck: also create the fixed supports and forces of the deck and set the material of the FE part named in 'part'"),
                    "part": st("FE part (name or id) the deck is applied to; it is bound to the imported geometry if it has none"),
                    "name": st("unique asset name (when creating a new asset) or feature name (when appending to 'asset')"),
                    "dim": st("1D | 2D | 3D (for new asset; default inferred from file extension or import_kind)"),
                    "import_kind": st("optional import kind override: surface | volume | shell | points"),
                    "op": st("boolean op when appending to an existing asset: Union | Subtract | Intersect | Partition (default Union)"),
                    "region": st("optional multi-region tag name when appending to an existing asset"),
                    "scale": nu("import scale factor (default 1)"),
                    "offset": json!({"type": "array", "items": {"type": "number"}, "description": "import offset [x, y, z] m (default [0, 0, 0])"}),
                    "crease": nu("import crease angle [deg] (default 30)"),
                    "embed": bo("embed the imported bytes as base64 in the model so it is portable without the external file (default false)"),
                    "plane_origin": json!({"type": "array", "items": {"type": "number"}, "description": "2D plane origin [x, y, z] m for a new 2D asset (default [0, 0, 0])"}),
                    "plane_rot": json!({"type": "array", "items": {"type": "number"}, "description": "2D plane Euler angles [rx, ry, rz] deg for a new 2D asset (default [0, 0, 0])"})
                }),
                &["path"],
            ),
            import_geometry,
        ),
        ToolEntry::edit_project(
            "delete_geometry",
            Edits,
            "Delete a GeometryAsset, unbinding any components using it, disabling/clearing Profile references in other assets, and pruning dangling connections.",
            obj(json!({"asset": geom_ref("geometry asset id or name (list_geometries)")}), &["asset"]),
            delete_geometry,
        ),
        ToolEntry::edit_project(
            "rename_geometry",
            Edits,
            "Rename a GeometryAsset (names are unique across project geometries).",
            obj(
                json!({"asset": geom_ref("geometry asset id or name (list_geometries)"), "name": st("new unique geometry asset name")}),
                &["asset", "name"],
            ),
            rename_geometry,
        ),
        ToolEntry::edit_project(
            "duplicate_geometry",
            Edits,
            "Deep-clone an existing GeometryAsset with a new unique name and return its asset_id.",
            obj(
                json!({"asset": geom_ref("geometry asset id or name to clone"), "name": st("optional new name (default: '<source name> Copy' made unique)")}),
                &["asset"],
            ),
            duplicate_geometry,
        ),
        ToolEntry::edit_project(
            "add_geometry_feature",
            Edits,
            "Append, update, or remove a GeomFeature on a GeometryAsset (numeric fields support literal values, unit strings like '20 mm', or '[param]' expressions; for file-path imports from disk, use import_geometry) and evaluate preview bounds and mass properties.",
            obj(
                json!({
                    "asset": geom_ref("geometry asset id or name (list_geometries)"),
                    "action": st("append | update | remove (default append)"),
                    "feature_id": int("feature id (required for update / remove; optional for append)"),
                    "name": st("feature name"),
                    "enabled": bo("whether feature is enabled (default true)"),
                    "op": st("Union | Subtract | Intersect | Partition | Modify (default Union for shapes, Modify for Transform/Fillet/Chamfer, Partition for CompoundPartition)"),
                    "region": st("optional multi-region tag name"),
                    "shape": json!({"type": "object", "description": "shape/modifier object with 'type' (strictly rejects unknown fields). 1D: Line {a [m], b [m]}, Arc {center [m], start [m], axis, angle_deg [deg]}, Polyline {pts [[x,y,z] m], closed?}, Helix {center [m], axis, radius [m], pitch [m], turns?}, Spline {ctrl [[x,y,z] m], closed?, samples?}, PointsCsv {embedded_b64, path?, sha256?, scale?, offset? [m], crease? [deg]}. 2D: Rect {center [m], size [m], angle_deg? [deg]}, Circle {center [m], radius [m]}, Ellipse {center [m], semi [m], angle_deg? [deg]}, Polygon {pts [[x,y] m]}, RegularPolygon {center [m], radius [m], sides?, angle_deg? [deg]}, AirfoilNaca {code?, chord [m], origin [m], angle_deg? [deg], n_pts?}, Sketch {start [m], segs [{type: Line{to}|Arc{mid,to}|Quad{c,to}|Cubic{c1,c2,to}|Spline{through}}], closed?}, ShellMeshImport {embedded_b64, ...}. 3D: Box {center [m], size [m], rot_deg? [deg]}, Sphere {center [m], radius [m]}, Cylinder {a [m], b [m], radius [m]}, Cone {a [m], b [m], ra [m], rb [m]}, Torus {center [m], axis, major [m], minor [m]}, Ellipsoid {center [m], semi [m]}, Gear {gear_kind? (external|internal|bevel), tooth_form? (spur|helical|herringbone|straight|spiral), teeth?, mate_teeth?, module_m? [m], pressure_angle_deg? [deg], helix_angle_deg? [deg], shaft_angle_deg? [deg], face_width_m? [m], profile_shift?, ha_star?, hf_star?, rho_fp_star?, backlash_m? [m], tip_relief_m? [m], tip_relief_len_frac?, tip_relief_exp?, root_relief_m? [m], profile_crowning_m? [m], lead_crowning_m? [m], end_relief_m? [m], helix_slope_mod_m? [m], tip_chamfer_m? [m], edge_chamfer_m? [m], bore_radius_m? [m], rim_thickness_m? [m], hub_radius_m? [m], hub_length_m? [m], web_thickness_m? [m], lightening_holes?, lightening_hole_radius_m? [m], center? [m], rot_deg? [deg], phase_deg? [deg]}, GearRack {n_teeth?, module_m? [m], pressure_angle_deg? [deg], helix_angle_deg? [deg], face_width_m? [m], backing_height_m? [m], ha_star?, hf_star?, backlash_m? [m], tip_relief_m? [m], lead_crowning_m? [m], edge_chamfer_m? [m], center? [m], rot_deg? [deg]}, Extrude2D {profile ({asset_id, profile?} or {features:[...]}), origin? [m], rot_deg? [deg], dir [m]}, Revolve2D {profile, origin? [m], rot_deg? [deg], axis_origin? [m], axis_dir?, angle_deg? [deg]}, SurfaceImport {embedded_b64, ...}, VolumeImport {embedded_b64, ...}. Modifiers: Transform {translate? [m], rot_deg? [deg], scale?}, Fillet {edge_ids, radius [m]}, Chamfer {edge_ids, dist [m]}, CompoundPartition {targets}"})
                }),
                &["asset"],
            ),
            add_geometry_feature,
        ),
        ToolEntry::edit_project(
            "define_geometry_interface",
            Edits,
            "Add, update, or remove a named Face/Line/Point/Volume interface on a GeometryAsset via GeomSelector rules and optional NodeOverride node IDs or spatial points, then synchronize component interfaces.",
            obj(
                json!({
                    "asset": geom_ref("geometry asset id or name (list_geometries)"),
                    "name": st("interface name (creates or updates by name)"),
                    "remove": bo("remove this named interface (default false)"),
                    "entity_kind": st("Face | Line | Point | Volume (default: Face for 3D, Line for 2D, Point for 1D)"),
                    "selectors": json!({"type": "array", "items": {"type": "object"}, "description": "list of selector objects with 'type' (strictly rejects unknown fields): Plane {point [m], normal, tol? [m]}, Box {min [m], max [m]}, Sphere {center [m], radius [m]}, Nearest {point [m]}, CadFace {feature?, face}, CadEdge {feature?, edge}, CadVertex {feature?, vertex}, Tangent {seed [m], angle_deg? [deg]}, TangentEdge {seed [m], angle_deg? [deg], crease? [deg]}, Region {name}, All {}"}),
                    "selector": json!({"type": "object", "description": "single selector object (same schema as 'selectors' items)"}),
                    "surface_only": bo("restrict selection to boundary surface (default true, false for Volume)"),
                    "frame_axis": json!({"type": "array", "items": {"type": "number"}, "description": "optional [x, y, z] frame axis direction"}),
                    "domain": st("optional default domain: Mech | Heat | Fluid | Acoustic | Electric | Gas | Shaft | Vehicle | Signal | Refrigerant | Valvetrain | Liquid | Duct"),
                    "add_nodes": json!({"type": "array", "items": {"type": "integer"}, "description": "optional mesh node IDs to force-include via NodeOverride (inspect IDs with get_geometry)"}),
                    "remove_nodes": json!({"type": "array", "items": {"type": "integer"}, "description": "optional mesh node IDs to exclude via NodeOverride"}),
                    "add_points": json!({"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "optional [[x, y, z], ...] m points snapped to nearest boundary node and added via NodeOverride"}),
                    "remove_points": json!({"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "optional [[x, y, z], ...] m points snapped to nearest boundary node and excluded via NodeOverride"})
                }),
                &["asset", "name"],
            ),
            define_geometry_interface,
        ),
        ToolEntry::direct(
            "mesh_geometry",
            Edits,
            "Configure MeshSpec (enabled, shape, preset, size, min_size, growth) on a GeometryAsset and run meshing on a bounded worker thread; defaults shape from bound FE components and rejects mismatched explicit shape; returns node/element counts, MeshQuality metrics, and resolved interface node counts.",
            obj(
                json!({
                    "asset": geom_ref("geometry asset id or name (list_geometries)"),
                    "enabled": bo("enable meshing (default true)"),
                    "shape": st("element shape: 1D (Seg2, Seg3), 2D (Tri3, Tri6, Quad4, Quad8), 3D (Tet4, Tet10, Hex8, Hex20); defaults from bound FE component if omitted"),
                    "preset": st("auto-sizing density preset: very_coarse | coarse | medium | fine | very_fine | custom"),
                    "size": nu("target element size [m] (sets preset to custom; cannot be combined with a non-custom 'preset')"),
                    "min_size": nu("minimum element size [m]"),
                    "growth": nu("mesh size growth rate (>= 1.0)"),
                    "auto_refine": bo("automatic curvature/feature refinement and adaptive retry"),
                    "crease_angle": nu("surface crease angle [deg]"),
                    "ext": json!({"type": "object", "description": "extended mesh options (replaces the stored ones; {} clears them). Keys, all optional: sizing {h_max [m], h_min [m], growth, curvature_angle_deg (one element per this normal angle), crease_deg, proximity_cells (elements across a gap), singular_corners (grade towards re-entrant corners/edges as r^(1-mu/2)), singular_h_tip [m], max_passes} - Tri3/Tet4 meshes, refined by longest-edge bisection; inflation {first_height [m], total_thickness [m], growth, layers, collision_fraction, wall [selectors on the boundary; empty = whole boundary]} - Tri3/Quad4/Tet4/Hex8; vtopo {min_size, groups [[selectors]]}; periodic [{name, src [selectors], dst [selectors], transform {type: Translation, d} or {type: Rotation, point, axis, angle_deg}, tol}]; sweep {profile_asset, path {type: Line, dir} | {type: Revolve, point, axis, angle_deg} | {type: Polyline, pts}, layers, grading}. Selectors: {type: Plane, point, normal, tol}, {type: Box, min, max}, {type: Sphere, center, r}, {type: All}, ..."}),
                    "case": int("case index for evaluating parametric dimensions (default 0)"),
                    "timeout_s": nu("stop meshing after this many seconds (default 60)")
                }),
                &["asset"],
            ),
            mesh_geometry,
        ),
        ToolEntry::edit_project(
            "bind_component_geometry",
            Edits,
            "Bind a component to a compatible GeometryAsset (validating component kind/dimension, optional region, and optional 2D open profile), synchronize geometry interfaces, prune dangling connections, and return updated interfaces.",
            obj(
                json!({
                    "component": comp_ref("component id or name"),
                    "asset": geom_ref("geometry asset id or name (list_geometries)"),
                    "region": st("optional multi-region tag name on the asset"),
                    "profile": st("optional 2D open profile name on the asset (e.g. 'wall')")
                }),
                &["component", "asset"],
            ),
            bind_component_geometry,
        ),
    ]
}

fn list_geometries_tool(p: &Project, _a: &Json) -> Result<String, String> {
    Ok(list_geometries(p))
}

pub(super) fn dim_label(d: GeomDim) -> &'static str {
    match d {
        GeomDim::D1 => "1D",
        GeomDim::D2 => "2D",
        GeomDim::D3 => "3D",
    }
}

fn parse_dim(s: &str) -> Result<GeomDim, String> {
    match norm(s).as_str() {
        "1d" | "d1" | "1" | "line" | "curve" => Ok(GeomDim::D1),
        "2d" | "d2" | "2" | "shell" | "sketch" | "planar" => Ok(GeomDim::D2),
        "3d" | "d3" | "3" | "solid" => Ok(GeomDim::D3),
        _ => Err(format!("unknown dim '{s}'; use 1D, 2D, or 3D")),
    }
}

fn infer_dim_from_preset(preset: &str) -> Option<GeomDim> {
    match norm(preset).as_str() {
        "line" | "arc" | "polyline" | "helix" | "spline" | "pointscsv" | "pointsfile" => Some(GeomDim::D1),
        "rect" | "rectangle" | "circle" | "ellipse" | "polygon" | "regularpolygon" | "regpoly" | "airfoil"
        | "airfoilnaca" | "naca" | "sketch" | "shellmeshimport" | "shellmesh" => Some(GeomDim::D2),
        "box" | "sphere" | "cylinder" | "cone" | "torus" | "ellipsoid" | "gear" | "gearrack" | "rack" | "extrude"
        | "extrude2d" | "revolve" | "revolve2d" | "surfaceimport" | "surfacemesh" | "volumeimport" | "volumemesh" => {
            Some(GeomDim::D3)
        }
        _ => None,
    }
}

fn infer_import_kind(
    path: &str,
    dim_hint: Option<GeomDim>,
    kind_override: Option<&str>,
) -> Result<(GeomDim, &'static str), String> {
    if let Some(k) = kind_override {
        return match norm(k).as_str() {
            "surface" | "surfaceimport" | "cad" => Ok((GeomDim::D3, "SurfaceImport")),
            "volume" | "volumeimport" | "volumemesh" => Ok((GeomDim::D3, "VolumeImport")),
            "shell" | "shellmesh" | "shellmeshimport" => Ok((GeomDim::D2, "ShellMeshImport")),
            "points" | "pointscsv" | "csv" => Ok((GeomDim::D1, "PointsCsv")),
            _ => Err(format!("unknown import_kind '{k}'; use surface, volume, shell, or points")),
        };
    }
    let ext = std::path::Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    if matches!(ext.as_str(), "msh" | "inp" | "ele" | "node" | "vtk" | "vtu" | "bdf" | "nas" | "dat") {
        return Ok((GeomDim::D3, "VolumeImport"));
    }
    if matches!(ext.as_str(), "csv" | "txt" | "pts") || dim_hint == Some(GeomDim::D1) {
        return Ok((GeomDim::D1, "PointsCsv"));
    }
    if dim_hint == Some(GeomDim::D2) {
        return Ok((GeomDim::D2, "ShellMeshImport"));
    }
    Ok((GeomDim::D3, "SurfaceImport"))
}

pub(super) fn find_geometry(p: &Project, v: &Json) -> Result<u32, String> {
    let miss = |what: String| {
        let names: Vec<String> = p.geometries.iter().take(14).map(|g| format!("#{} '{}'", g.id, g.name)).collect();
        format!(
            "no geometry asset {what}; geometries: {}{}",
            if names.is_empty() { "(none)".into() } else { names.join(", ") },
            if p.geometries.len() > 14 { ", …" } else { "" }
        )
    };
    match v {
        Json::Number(n) => {
            let id = n.as_u64().unwrap_or(u64::MAX);
            p.geometries.iter().find(|g| g.id as u64 == id).map(|g| g.id).ok_or_else(|| miss(format!("#{id}")))
        }
        Json::String(s) => {
            let t = s.trim();
            if let Some(g) = p.geometries.iter().find(|g| g.name == t) {
                return Ok(g.id);
            }
            let low = t.to_lowercase();
            let ci: Vec<&GeometryAsset> = p.geometries.iter().filter(|g| g.name.to_lowercase() == low).collect();
            if ci.len() == 1 {
                return Ok(ci[0].id);
            }
            if let Ok(id) = t.trim_start_matches('#').parse::<u32>()
                && let Some(g) = p.geometry(id)
            {
                return Ok(g.id);
            }
            let n = norm(t);
            let hits: Vec<&GeometryAsset> = p.geometries.iter().filter(|g| norm(&g.name) == n).collect();
            if hits.len() == 1 {
                return Ok(hits[0].id);
            }
            Err(miss(format!("'{t}'")))
        }
        _ => Err("a geometry asset is given by its id or name".into()),
    }
}

pub(super) fn find_geometry_arg(p: &Project, a: &Json, k: &str) -> Result<u32, String> {
    let v = arg(a, k)
        .or_else(|| if k == "asset" { arg(a, "asset_id") } else { None })
        .ok_or_else(|| format!("missing '{k}'"))?;
    find_geometry(p, v)
}

fn reject_unknown_keys(o: &Map<String, Json>, allowed: &[&str], op: &str) -> Result<(), String> {
    for k in o.keys() {
        if !allowed.contains(&k.as_str()) {
            return Err(format!("{op}: unknown field '{k}'; valid fields: {}", allowed.join(", ")));
        }
    }
    Ok(())
}

fn parse_param_num(v: &Json, unit: &str, field: &str) -> Result<ParamNum, String> {
    if let Some(inner) = params::param_ref(v) {
        if inner.contains(';') {
            return Err(format!("'{field}': expected a scalar expression, got '{inner}'"));
        }
        let text = if !inner.contains(|c: char| "+-*/^(),[]".contains(c)) && inner.contains(char::is_whitespace) {
            format!("[{inner}]")
        } else {
            inner
        };
        crate::expr::parse(&text).map_err(|e| format!("'{field}': expression '{text}': {}", e.msg))?;
        return Ok(ParamNum::Expr(text));
    }
    if let Some(x) = params::num_in(v, unit) {
        return Ok(ParamNum::Num(x));
    }
    if let Json::String(s) = v {
        let t = s.trim();
        if !t.is_empty() {
            crate::expr::parse(t).map_err(|e| format!("'{field}': invalid value '{t}' ({})", e.msg))?;
            return Ok(ParamNum::Expr(t.to_string()));
        }
    }
    Err(format!(
        "'{field}' must be a number{} or a \"[param]\" expression",
        if unit.is_empty() { String::new() } else { format!(" [{unit}]") }
    ))
}

fn parse_param_v2(v: &Json, unit: &str, field: &str) -> Result<ParamV2, String> {
    match v {
        Json::Array(a) if a.len() == 2 => {
            Ok([parse_param_num(&a[0], unit, field)?, parse_param_num(&a[1], unit, field)?])
        }
        Json::Object(o) => {
            let x = o.get("x").or_else(|| o.get("u")).ok_or_else(|| format!("'{field}' object needs 'x' and 'y'"))?;
            let y = o.get("y").or_else(|| o.get("v")).ok_or_else(|| format!("'{field}' object needs 'x' and 'y'"))?;
            Ok([parse_param_num(x, unit, field)?, parse_param_num(y, unit, field)?])
        }
        Json::String(s) => {
            let inner = params::param_ref(v).unwrap_or_else(|| s.trim().to_string());
            if inner.contains(';') {
                let parts: Vec<&str> = inner.split(';').map(str::trim).collect();
                if parts.len() != 2 {
                    return Err(format!("'{field}' needs 2 components separated by ';'"));
                }
                return Ok([
                    parse_param_num(&Json::String(parts[0].into()), unit, field)?,
                    parse_param_num(&Json::String(parts[1].into()), unit, field)?,
                ]);
            }
            let nums: Vec<f64> = s
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|x| !x.is_empty())
                .map(|x| x.parse::<f64>())
                .collect::<Result<_, _>>()
                .map_err(|_| format!("'{field}' must be [x, y]"))?;
            if nums.len() == 2 && nums.iter().all(|x| x.is_finite()) {
                Ok(v2_num([nums[0], nums[1]]))
            } else {
                Err(format!("'{field}' must be [x, y]"))
            }
        }
        _ => Err(format!("'{field}' must be [x, y]")),
    }
}

fn parse_param_v3(v: &Json, unit: &str, field: &str) -> Result<ParamV3, String> {
    match v {
        Json::Array(a) if a.len() == 3 => Ok([
            parse_param_num(&a[0], unit, field)?,
            parse_param_num(&a[1], unit, field)?,
            parse_param_num(&a[2], unit, field)?,
        ]),
        Json::Object(o) => {
            let x = o.get("x").ok_or_else(|| format!("'{field}' object needs 'x', 'y', 'z'"))?;
            let y = o.get("y").ok_or_else(|| format!("'{field}' object needs 'x', 'y', 'z'"))?;
            let z = o.get("z").ok_or_else(|| format!("'{field}' object needs 'x', 'y', 'z'"))?;
            Ok([parse_param_num(x, unit, field)?, parse_param_num(y, unit, field)?, parse_param_num(z, unit, field)?])
        }
        Json::String(s) => {
            let inner = params::param_ref(v).unwrap_or_else(|| s.trim().to_string());
            if inner.contains(';') {
                let parts: Vec<&str> = inner.split(';').map(str::trim).collect();
                if parts.len() != 3 {
                    return Err(format!("'{field}' needs 3 expressions separated by ';'"));
                }
                return Ok([
                    parse_param_num(&Json::String(parts[0].into()), unit, field)?,
                    parse_param_num(&Json::String(parts[1].into()), unit, field)?,
                    parse_param_num(&Json::String(parts[2].into()), unit, field)?,
                ]);
            }
            params::vec3_of(v).map(v3_num).ok_or_else(|| format!("'{field}' must be [x, y, z]"))
        }
        _ => Err(format!("'{field}' must be [x, y, z]")),
    }
}

fn req_field<'a>(o: &'a Map<String, Json>, keys: &[&str], op: &str) -> Result<&'a Json, String> {
    for k in keys {
        if let Some(v) = o.get(*k).filter(|v| !v.is_null()) {
            return Ok(v);
        }
    }
    Err(format!("{op}: missing required field '{}'", keys[0]))
}

fn opt_field<'a>(o: &'a Map<String, Json>, keys: &[&str]) -> Option<&'a Json> {
    keys.iter().find_map(|k| o.get(*k).filter(|v| !v.is_null()))
}

fn req_num(o: &Map<String, Json>, keys: &[&str], unit: &str, op: &str) -> Result<ParamNum, String> {
    parse_param_num(req_field(o, keys, op)?, unit, keys[0])
}

fn opt_num(o: &Map<String, Json>, keys: &[&str], unit: &str, default: f64) -> Result<ParamNum, String> {
    match opt_field(o, keys) {
        Some(v) => parse_param_num(v, unit, keys[0]),
        None => Ok(ParamNum::Num(default)),
    }
}

fn req_v2(o: &Map<String, Json>, keys: &[&str], unit: &str, op: &str) -> Result<ParamV2, String> {
    parse_param_v2(req_field(o, keys, op)?, unit, keys[0])
}

fn opt_v2(o: &Map<String, Json>, keys: &[&str], unit: &str, default: [f64; 2]) -> Result<ParamV2, String> {
    match opt_field(o, keys) {
        Some(v) => parse_param_v2(v, unit, keys[0]),
        None => Ok(v2_num(default)),
    }
}

fn req_v3(o: &Map<String, Json>, keys: &[&str], unit: &str, op: &str) -> Result<ParamV3, String> {
    parse_param_v3(req_field(o, keys, op)?, unit, keys[0])
}

fn opt_v3(o: &Map<String, Json>, keys: &[&str], unit: &str, default: [f64; 3]) -> Result<ParamV3, String> {
    match opt_field(o, keys) {
        Some(v) => parse_param_v3(v, unit, keys[0]),
        None => Ok(v3_num(default)),
    }
}

fn f64_v2(v: &Json, field: &str) -> Result<[f64; 2], String> {
    match v {
        Json::Array(a) if a.len() == 2 => {
            let x = params::num_in(&a[0], "m").ok_or_else(|| format!("'{field}[0]' must be a number"))?;
            let y = params::num_in(&a[1], "m").ok_or_else(|| format!("'{field}[1]' must be a number"))?;
            Ok([x, y])
        }
        _ => Err(format!("'{field}' must be [x, y]")),
    }
}

fn f64_v3(v: &Json, field: &str) -> Result<[f64; 3], String> {
    params::vec3_of(v).ok_or_else(|| format!("'{field}' must be [x, y, z]"))
}

fn parse_seg(v: &Json) -> Result<Seg, String> {
    let o = v.as_object().ok_or("each sketch segment must be an object")?;
    if let Some(ty) = o.get("type").or_else(|| o.get("kind")).and_then(|x| x.as_str()) {
        return match norm(ty).as_str() {
            "line" => {
                reject_unknown_keys(o, &["type", "kind", "to"], "Sketch.Line")?;
                Ok(Seg::Line { to: f64_v2(req_field(o, &["to"], "Line")?, "to")? })
            }
            "arc" => {
                reject_unknown_keys(o, &["type", "kind", "mid", "to"], "Sketch.Arc")?;
                Ok(Seg::Arc {
                    mid: f64_v2(req_field(o, &["mid"], "Arc")?, "mid")?,
                    to: f64_v2(req_field(o, &["to"], "Arc")?, "to")?,
                })
            }
            "quad" | "quadratic" | "quadraticbezier" => {
                reject_unknown_keys(o, &["type", "kind", "c", "to"], "Sketch.Quad")?;
                Ok(Seg::Quad {
                    c: f64_v2(req_field(o, &["c"], "Quad")?, "c")?,
                    to: f64_v2(req_field(o, &["to"], "Quad")?, "to")?,
                })
            }
            "cubic" | "cubicbezier" => {
                reject_unknown_keys(o, &["type", "kind", "c1", "c2", "to"], "Sketch.Cubic")?;
                Ok(Seg::Cubic {
                    c1: f64_v2(req_field(o, &["c1"], "Cubic")?, "c1")?,
                    c2: f64_v2(req_field(o, &["c2"], "Cubic")?, "c2")?,
                    to: f64_v2(req_field(o, &["to"], "Cubic")?, "to")?,
                })
            }
            "spline" => {
                reject_unknown_keys(o, &["type", "kind", "through", "pts"], "Sketch.Spline")?;
                let arr = req_field(o, &["through", "pts"], "Spline")?
                    .as_array()
                    .ok_or("Spline 'through' must be an array of [x, y]")?;
                let through = arr.iter().map(|p| f64_v2(p, "through")).collect::<Result<Vec<_>, _>>()?;
                Ok(Seg::Spline { through })
            }
            _ => Err(format!("unknown sketch segment type '{ty}'; use Line, Arc, Quad, Cubic, or Spline")),
        };
    }
    serde_json::from_value::<Seg>(v.clone())
        .map_err(|_| "sketch segment needs 'type' (Line, Arc, Quad, Cubic, or Spline)".into())
}

/// Parses embedded base64 import data for `Effect::Edits` tools. Path-only filesystem imports are
/// rejected here and redirected to `import_geometry` (`Effect::Files`).
fn parse_import_source(o: &Map<String, Json>, op: &str) -> Result<ImportSource, String> {
    let src_obj = if let Some(src_val) = o.get("src") {
        reject_unknown_keys(o, &["type", "kind", "src"], op)?;
        let inner = src_val.as_object().ok_or_else(|| format!("{op}: 'src' must be an object"))?;
        reject_unknown_keys(inner, &["path", "embedded_b64", "sha256", "scale", "offset", "crease"], op)?;
        inner
    } else {
        reject_unknown_keys(o, &["type", "kind", "path", "embedded_b64", "sha256", "scale", "offset", "crease"], op)?;
        o
    };
    let path =
        src_obj.get("path").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let embedded_b64 = src_obj
        .get("embedded_b64")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if embedded_b64.is_none() {
        if path.is_some() {
            return Err(format!(
                "{op}: path-based file imports cannot run inside Effect::Edits tools; use import_geometry (or pass 'embedded_b64' bytes)"
            ));
        }
        return Err(format!("{op}: missing 'embedded_b64' (or use import_geometry to import a file path from disk)"));
    }
    let sha256 =
        src_obj.get("sha256").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let scale = src_obj
        .get("scale")
        .map(|v| params::num_of(v).ok_or("import 'scale' must be a number"))
        .transpose()?
        .unwrap_or(1.0);
    let offset = src_obj.get("offset").map(|v| f64_v3(v, "offset")).transpose()?.unwrap_or([0.0; 3]);
    let crease = src_obj
        .get("crease")
        .map(|v| params::num_in(v, "deg").ok_or("import 'crease' must be a number [deg]"))
        .transpose()?
        .unwrap_or(DEFAULT_CREASE_ANGLE);
    let src = ImportSource { path: path.unwrap_or_default(), embedded_b64, sha256, scale, offset, crease };
    let _ = src.embedded_bytes_with_hash()?;
    Ok(src)
}

fn parse_bool_op(s: &str) -> Result<BoolOpOrMod, String> {
    match norm(s).as_str() {
        "union" | "add" | "or" => Ok(BoolOpOrMod::Union),
        "subtract" | "sub" | "diff" | "difference" | "cut" => Ok(BoolOpOrMod::Subtract),
        "intersect" | "and" | "common" => Ok(BoolOpOrMod::Intersect),
        "partition" | "split" => Ok(BoolOpOrMod::Partition),
        "modify" | "mod" => Ok(BoolOpOrMod::Modify),
        _ => Err(format!("unknown op '{s}'; use Union, Subtract, Intersect, Partition, or Modify")),
    }
}

fn parse_extrude_target(p: Option<&Project>, v: &Json, op_name: &str) -> Result<ExtrudeTarget, String> {
    if let Some(aid) = params::num_of(v).filter(|x| *x >= 0.0 && x.fract() == 0.0) {
        return Ok(ExtrudeTarget::Profile { asset_id: aid as u32, profile: None });
    }
    if let Some(name) = v.as_str()
        && let Some(proj) = p
    {
        let aid = find_geometry(proj, &Json::String(name.to_string()))?;
        return Ok(ExtrudeTarget::Profile { asset_id: aid, profile: None });
    }
    let o = v
        .as_object()
        .ok_or_else(|| format!("{op_name} 'profile' must be {{asset_id, profile?}} or {{features: [...]}}"))?;
    let kind = o.get("kind").or_else(|| o.get("type")).and_then(|x| x.as_str()).map(norm);
    if kind.as_deref() == Some("profile") || o.contains_key("asset_id") || o.contains_key("asset") {
        reject_unknown_keys(o, &["kind", "type", "asset_id", "asset", "profile"], &format!("{op_name}.Profile"))?;
        let asset_val = o
            .get("asset")
            .or_else(|| o.get("asset_id"))
            .ok_or_else(|| format!("{op_name} Profile target needs 'asset_id' (or 'asset')"))?;
        let aid = if let Some(proj) = p {
            find_geometry(proj, asset_val)?
        } else {
            params::num_of(asset_val)
                .filter(|x| *x >= 0.0 && x.fract() == 0.0)
                .map(|x| x as u32)
                .ok_or_else(|| format!("{op_name} Profile target needs integer 'asset_id'"))?
        };
        let profile =
            o.get("profile").and_then(|x| x.as_str()).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        return Ok(ExtrudeTarget::Profile { asset_id: aid, profile });
    }
    reject_unknown_keys(o, &["kind", "type", "features"], &format!("{op_name}.Inline"))?;
    let arr = o
        .get("features")
        .and_then(|x| x.as_array())
        .ok_or_else(|| format!("{op_name} Inline target needs 'features' array"))?;
    let mut features = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let fo = item.as_object().ok_or("each inline 2D feature must be an object")?;
        let shape_val = if let Some(v) = fo.get("shape") {
            reject_unknown_keys(fo, &["shape", "op", "name", "enabled", "id"], &format!("{op_name}.Inline.feature"))?;
            v
        } else {
            item
        };
        let (shape, def_op) = parse_geom_op(p, GeomDim::D2, shape_val)?;
        let op = match fo.get("op").and_then(|x| x.as_str()) {
            Some(s) => parse_bool_op(s)?,
            None => def_op,
        };
        let name = fo.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let enabled = fo.get("enabled").and_then(params::bool_of).unwrap_or(true);
        features.push(GeomFeature { id: (i + 1) as u32, name, enabled, op, region: None, shape });
    }
    Ok(ExtrudeTarget::Inline { features })
}

fn parse_geom_op(p: Option<&Project>, dim: GeomDim, v: &Json) -> Result<(GeomOp, BoolOpOrMod), String> {
    let o = v.as_object().ok_or("shape must be an object with 'type'")?;
    let ty = o.get("type").or_else(|| o.get("kind")).and_then(|x| x.as_str()).ok_or("shape object needs 'type'")?;
    let n = norm(ty);
    let u32_vec = |key: &str| -> Result<Vec<u32>, String> {
        let arr = o
            .get(key)
            .and_then(|x| x.as_array())
            .ok_or_else(|| format!("{ty}: '{key}' must be an array of integers"))?;
        arr.iter()
            .map(|x| {
                params::num_of(x)
                    .filter(|n| *n >= 0.0 && n.fract() == 0.0)
                    .map(|n| n as u32)
                    .ok_or_else(|| format!("{ty}: '{key}' entries must be non-negative integers"))
            })
            .collect()
    };
    let opt_u32 = |keys: &[&str], default: u32, min: u32, op_name: &str| -> Result<u32, String> {
        match opt_field(o, keys) {
            None => Ok(default),
            Some(v) => {
                let val = params::num_of(v)
                    .filter(|n| *n >= 0.0 && n.fract() == 0.0 && *n <= u32::MAX as f64)
                    .map(|n| n as u32)
                    .ok_or_else(|| format!("{op_name}: '{}' must be a non-negative integer", keys[0]))?;
                if val < min {
                    return Err(format!("{op_name}: '{}' must be >= {min}", keys[0]));
                }
                Ok(val)
            }
        }
    };
    let (shape, def_op) = match n.as_str() {
        // ---- 1D
        "line" => {
            reject_unknown_keys(o, &["type", "kind", "a", "b"], "Line")?;
            (
                GeomOp::Line {
                    a: opt_v3(o, &["a"], "m", [0.0, 0.0, 0.0])?,
                    b: opt_v3(o, &["b"], "m", [1.0, 0.0, 0.0])?,
                },
                BoolOpOrMod::Union,
            )
        }
        "arc" => {
            reject_unknown_keys(o, &["type", "kind", "center", "start", "axis", "angle_deg", "angle"], "Arc")?;
            (
                GeomOp::Arc {
                    center: opt_v3(o, &["center"], "m", [0.0; 3])?,
                    start: req_v3(o, &["start"], "m", "Arc")?,
                    axis: opt_v3(o, &["axis"], "", [0.0, 0.0, 1.0])?,
                    angle_deg: req_num(o, &["angle_deg", "angle"], "deg", "Arc")?,
                },
                BoolOpOrMod::Union,
            )
        }
        "polyline" => {
            reject_unknown_keys(o, &["type", "kind", "pts", "points", "closed"], "Polyline")?;
            let arr =
                req_field(o, &["pts", "points"], "Polyline")?.as_array().ok_or("Polyline 'pts' must be an array")?;
            let closed = o.get("closed").and_then(params::bool_of).unwrap_or(false);
            let pts = arr
                .iter()
                .map(|p| {
                    if let Ok(v3) = parse_param_v3(p, "m", "pts") {
                        Ok(v3)
                    } else {
                        let v2 = parse_param_v2(p, "m", "pts")?;
                        Ok([v2[0].clone(), v2[1].clone(), ParamNum::Num(0.0)])
                    }
                })
                .collect::<Result<Vec<_>, String>>()?;
            (GeomOp::Polyline { pts, closed }, BoolOpOrMod::Union)
        }
        "helix" => {
            reject_unknown_keys(o, &["type", "kind", "center", "axis", "radius", "r", "pitch", "turns"], "Helix")?;
            (
                GeomOp::Helix {
                    center: opt_v3(o, &["center"], "m", [0.0; 3])?,
                    axis: opt_v3(o, &["axis"], "", [0.0, 0.0, 1.0])?,
                    radius: req_num(o, &["radius", "r"], "m", "Helix")?,
                    pitch: req_num(o, &["pitch"], "m", "Helix")?,
                    turns: opt_num(o, &["turns"], "", 5.0)?,
                },
                BoolOpOrMod::Union,
            )
        }
        "spline" => {
            reject_unknown_keys(o, &["type", "kind", "ctrl", "pts", "points", "closed", "samples"], "Spline")?;
            let arr = req_field(o, &["ctrl", "pts", "points"], "Spline")?
                .as_array()
                .ok_or("Spline 'ctrl' must be an array of [x, y, z]")?;
            let ctrl = arr.iter().map(|p| parse_param_v3(p, "m", "ctrl")).collect::<Result<Vec<_>, _>>()?;
            let closed = o.get("closed").and_then(params::bool_of).unwrap_or(false);
            let samples = o.get("samples").and_then(params::num_of).map(|x| x.max(8.0) as usize).unwrap_or(48);
            (GeomOp::Spline { ctrl, closed, samples }, BoolOpOrMod::Union)
        }
        "pointscsv" | "pointsfile" => {
            (GeomOp::PointsCsv { src: parse_import_source(o, "PointsCsv")? }, BoolOpOrMod::Union)
        }

        // ---- 2D
        "rect" | "rectangle" => {
            reject_unknown_keys(o, &["type", "kind", "center", "size", "angle_deg", "angle"], "Rect")?;
            (
                GeomOp::Rect {
                    center: opt_v2(o, &["center"], "m", [0.0, 0.0])?,
                    size: opt_v2(o, &["size"], "m", [1.0, 0.5])?,
                    angle_deg: opt_num(o, &["angle_deg", "angle"], "deg", 0.0)?,
                },
                BoolOpOrMod::Union,
            )
        }
        "circle" => {
            reject_unknown_keys(o, &["type", "kind", "center", "radius", "r"], "Circle")?;
            (
                GeomOp::Circle {
                    center: opt_v2(o, &["center"], "m", [0.0, 0.0])?,
                    radius: opt_num(o, &["radius", "r"], "m", 0.1)?,
                },
                BoolOpOrMod::Union,
            )
        }
        "ellipse" => {
            reject_unknown_keys(o, &["type", "kind", "center", "semi", "angle_deg", "angle"], "Ellipse")?;
            (
                GeomOp::Ellipse {
                    center: opt_v2(o, &["center"], "m", [0.0, 0.0])?,
                    semi: opt_v2(o, &["semi"], "m", [0.2, 0.1])?,
                    angle_deg: opt_num(o, &["angle_deg", "angle"], "deg", 0.0)?,
                },
                BoolOpOrMod::Union,
            )
        }
        "polygon" => {
            reject_unknown_keys(o, &["type", "kind", "pts", "points"], "Polygon")?;
            let arr = req_field(o, &["pts", "points"], "Polygon")?
                .as_array()
                .ok_or("Polygon 'pts' must be an array of [x, y]")?;
            let pts = arr.iter().map(|p| parse_param_v2(p, "m", "pts")).collect::<Result<Vec<_>, _>>()?;
            (GeomOp::Polygon { pts }, BoolOpOrMod::Union)
        }
        "regularpolygon" | "regpoly" => {
            reject_unknown_keys(
                o,
                &["type", "kind", "center", "radius", "r", "sides", "angle_deg", "angle"],
                "RegularPolygon",
            )?;
            (
                GeomOp::RegularPolygon {
                    center: opt_v2(o, &["center"], "m", [0.0, 0.0])?,
                    radius: opt_num(o, &["radius", "r"], "m", 0.1)?,
                    sides: o.get("sides").and_then(params::num_of).map(|x| x.max(3.0) as usize).unwrap_or(6),
                    angle_deg: opt_num(o, &["angle_deg", "angle"], "deg", 0.0)?,
                },
                BoolOpOrMod::Union,
            )
        }
        "airfoilnaca" | "airfoil" | "naca" => {
            reject_unknown_keys(
                o,
                &["type", "kind", "code", "chord", "origin", "angle_deg", "angle", "n_pts"],
                "AirfoilNaca",
            )?;
            let code = o.get("code").and_then(|x| x.as_str()).unwrap_or("0012").trim().to_string();
            let n_pts = o.get("n_pts").and_then(params::num_of).map(|x| x.max(16.0) as usize).unwrap_or(80);
            (
                GeomOp::AirfoilNaca {
                    code,
                    chord: opt_num(o, &["chord"], "m", 1.0)?,
                    origin: opt_v2(o, &["origin"], "m", [0.0, 0.0])?,
                    angle_deg: opt_num(o, &["angle_deg", "angle"], "deg", 0.0)?,
                    n_pts,
                },
                BoolOpOrMod::Union,
            )
        }
        "sketch" => {
            reject_unknown_keys(o, &["type", "kind", "start", "segs", "segments", "closed"], "Sketch")?;
            let start = req_v2(o, &["start"], "m", "Sketch")?;
            let arr =
                req_field(o, &["segs", "segments"], "Sketch")?.as_array().ok_or("Sketch 'segs' must be an array")?;
            let segs = arr.iter().map(parse_seg).collect::<Result<Vec<_>, _>>()?;
            let closed = o.get("closed").and_then(params::bool_of).unwrap_or(true);
            (GeomOp::Sketch { start, segs, closed }, BoolOpOrMod::Union)
        }
        "shellmeshimport" | "shellmesh" => {
            (GeomOp::ShellMeshImport { src: parse_import_source(o, "ShellMeshImport")? }, BoolOpOrMod::Union)
        }

        // ---- 3D
        "box" => {
            reject_unknown_keys(o, &["type", "kind", "center", "size", "rot_deg", "rot"], "Box")?;
            (
                GeomOp::Box {
                    center: opt_v3(o, &["center"], "m", [0.0, 0.0, 0.0])?,
                    size: opt_v3(o, &["size"], "m", [0.2, 0.1, 0.1])?,
                    rot_deg: opt_v3(o, &["rot_deg", "rot"], "deg", [0.0, 0.0, 0.0])?,
                },
                BoolOpOrMod::Union,
            )
        }
        "sphere" => {
            reject_unknown_keys(o, &["type", "kind", "center", "radius", "r"], "Sphere")?;
            (
                GeomOp::Sphere {
                    center: opt_v3(o, &["center"], "m", [0.0, 0.0, 0.0])?,
                    radius: opt_num(o, &["radius", "r"], "m", 0.05)?,
                },
                BoolOpOrMod::Union,
            )
        }
        "cylinder" => {
            reject_unknown_keys(o, &["type", "kind", "a", "b", "radius", "r"], "Cylinder")?;
            (
                GeomOp::Cylinder {
                    a: opt_v3(o, &["a"], "m", [0.0, 0.0, -0.05])?,
                    b: opt_v3(o, &["b"], "m", [0.0, 0.0, 0.05])?,
                    radius: opt_num(o, &["radius", "r"], "m", 0.03)?,
                },
                BoolOpOrMod::Union,
            )
        }
        "cone" => {
            reject_unknown_keys(o, &["type", "kind", "a", "b", "ra", "r1", "rb", "r2"], "Cone")?;
            (
                GeomOp::Cone {
                    a: opt_v3(o, &["a"], "m", [0.0, 0.0, 0.0])?,
                    b: opt_v3(o, &["b"], "m", [0.0, 0.0, 0.1])?,
                    ra: opt_num(o, &["ra", "r1"], "m", 0.05)?,
                    rb: opt_num(o, &["rb", "r2"], "m", 0.02)?,
                },
                BoolOpOrMod::Union,
            )
        }
        "torus" => {
            reject_unknown_keys(o, &["type", "kind", "center", "axis", "major", "minor"], "Torus")?;
            (
                GeomOp::Torus {
                    center: opt_v3(o, &["center"], "m", [0.0, 0.0, 0.0])?,
                    axis: opt_v3(o, &["axis"], "", [0.0, 0.0, 1.0])?,
                    major: opt_num(o, &["major"], "m", 0.1)?,
                    minor: opt_num(o, &["minor"], "m", 0.02)?,
                },
                BoolOpOrMod::Union,
            )
        }
        "ellipsoid" => {
            reject_unknown_keys(o, &["type", "kind", "center", "semi"], "Ellipsoid")?;
            (
                GeomOp::Ellipsoid {
                    center: opt_v3(o, &["center"], "m", [0.0, 0.0, 0.0])?,
                    semi: opt_v3(o, &["semi"], "m", [0.1, 0.05, 0.03])?,
                },
                BoolOpOrMod::Union,
            )
        }
        "gear" => {
            reject_unknown_keys(
                o,
                &[
                    "type",
                    "kind",
                    "gear_kind",
                    "tooth_form",
                    "teeth",
                    "z",
                    "mate_teeth",
                    "z_mate",
                    "module_m",
                    "module",
                    "pressure_angle_deg",
                    "helix_angle_deg",
                    "shaft_angle_deg",
                    "face_width_m",
                    "face_width",
                    "profile_shift",
                    "ha_star",
                    "hf_star",
                    "rho_fp_star",
                    "backlash_m",
                    "tip_relief_m",
                    "tip_relief_len_frac",
                    "tip_relief_exp",
                    "root_relief_m",
                    "profile_crowning_m",
                    "lead_crowning_m",
                    "end_relief_m",
                    "helix_slope_mod_m",
                    "tip_chamfer_m",
                    "edge_chamfer_m",
                    "bore_radius_m",
                    "rim_thickness_m",
                    "hub_radius_m",
                    "hub_length_m",
                    "web_thickness_m",
                    "lightening_holes",
                    "lightening_hole_radius_m",
                    "center",
                    "rot_deg",
                    "rot",
                    "phase_deg",
                ],
                "Gear",
            )?;
            let gear_kind = match opt_field(o, &["gear_kind"]) {
                None => "External".to_string(),
                Some(v) => {
                    let s = v.as_str().ok_or("Gear: 'gear_kind' must be a string (External, Internal, or Bevel)")?;
                    match norm(s).as_str() {
                        "external" | "ext" | "cylindrical" => "External".to_string(),
                        "internal" | "int" | "ring" => "Internal".to_string(),
                        "bevel" => "Bevel".to_string(),
                        _ => return Err(format!("Gear: unknown gear_kind '{s}'; use External, Internal, or Bevel")),
                    }
                }
            };
            let tooth_form = match opt_field(o, &["tooth_form"]) {
                None => "Spur".to_string(),
                Some(v) => {
                    let s = v
                        .as_str()
                        .ok_or("Gear: 'tooth_form' must be a string (Spur, Helical, or Herringbone)")?;
                    match norm(s).as_str() {
                        "spur" | "straight" => "Spur".to_string(),
                        "helical" | "spiral" => "Helical".to_string(),
                        "herringbone" | "doublehelical" => "Herringbone".to_string(),
                        _ => {
                            return Err(format!(
                                "Gear: unknown tooth_form '{s}'; use Spur, Helical, or Herringbone"
                            ));
                        }
                    }
                }
            };
            let (default_teeth, min_teeth) = if gear_kind == "Internal" { (40, 12) } else { (20, 6) };
            let default_ha_star = if gear_kind == "Internal" { 0.8 } else { 1.0 };
            let teeth = opt_u32(&["teeth", "z"], default_teeth, min_teeth, "Gear")?;
            let min_mate = if gear_kind == "Bevel" { 6 } else { 0 };
            let mate_teeth = opt_u32(&["mate_teeth", "z_mate"], 36, min_mate, "Gear")?;
            let lightening_holes = opt_u32(&["lightening_holes"], 0, 0, "Gear")?;
            (
                GeomOp::Gear {
                    gear_kind,
                    tooth_form,
                    teeth,
                    mate_teeth,
                    module_m: opt_num(o, &["module_m", "module"], "m", 0.003)?,
                    pressure_angle_deg: opt_num(o, &["pressure_angle_deg"], "deg", 20.0)?,
                    helix_angle_deg: opt_num(o, &["helix_angle_deg"], "deg", 0.0)?,
                    shaft_angle_deg: opt_num(o, &["shaft_angle_deg"], "deg", 90.0)?,
                    face_width_m: opt_num(o, &["face_width_m", "face_width"], "m", 0.02)?,
                    profile_shift: opt_num(o, &["profile_shift"], "", 0.0)?,
                    ha_star: opt_num(o, &["ha_star"], "", default_ha_star)?,
                    hf_star: opt_num(o, &["hf_star"], "", 1.25)?,
                    rho_fp_star: opt_num(o, &["rho_fp_star"], "", 0.38)?,
                    backlash_m: opt_num(o, &["backlash_m"], "m", 0.0)?,
                    tip_relief_m: opt_num(o, &["tip_relief_m"], "m", 0.0)?,
                    tip_relief_len_frac: opt_num(o, &["tip_relief_len_frac"], "", 0.25)?,
                    tip_relief_exp: opt_num(o, &["tip_relief_exp"], "", 1.5)?,
                    root_relief_m: opt_num(o, &["root_relief_m"], "m", 0.0)?,
                    profile_crowning_m: opt_num(o, &["profile_crowning_m"], "m", 0.0)?,
                    lead_crowning_m: opt_num(o, &["lead_crowning_m"], "m", 0.0)?,
                    end_relief_m: opt_num(o, &["end_relief_m"], "m", 0.0)?,
                    helix_slope_mod_m: opt_num(o, &["helix_slope_mod_m"], "m", 0.0)?,
                    tip_chamfer_m: opt_num(o, &["tip_chamfer_m"], "m", 0.0)?,
                    edge_chamfer_m: opt_num(o, &["edge_chamfer_m"], "m", 0.0)?,
                    bore_radius_m: opt_num(o, &["bore_radius_m"], "m", 0.0)?,
                    rim_thickness_m: opt_num(o, &["rim_thickness_m"], "m", 0.0)?,
                    hub_radius_m: opt_num(o, &["hub_radius_m"], "m", 0.0)?,
                    hub_length_m: opt_num(o, &["hub_length_m"], "m", 0.0)?,
                    web_thickness_m: opt_num(o, &["web_thickness_m"], "m", 0.0)?,
                    lightening_holes,
                    lightening_hole_radius_m: opt_num(o, &["lightening_hole_radius_m"], "m", 0.0)?,
                    center: opt_v3(o, &["center"], "m", [0.0, 0.0, 0.0])?,
                    rot_deg: opt_v3(o, &["rot_deg", "rot"], "deg", [0.0, 0.0, 0.0])?,
                    phase_deg: opt_num(o, &["phase_deg"], "deg", 0.0)?,
                },
                BoolOpOrMod::Union,
            )
        }
        "gearrack" | "rack" => {
            reject_unknown_keys(
                o,
                &[
                    "type",
                    "kind",
                    "n_teeth",
                    "teeth",
                    "module_m",
                    "module",
                    "pressure_angle_deg",
                    "helix_angle_deg",
                    "face_width_m",
                    "face_width",
                    "backing_height_m",
                    "ha_star",
                    "hf_star",
                    "backlash_m",
                    "tip_relief_m",
                    "lead_crowning_m",
                    "edge_chamfer_m",
                    "center",
                    "rot_deg",
                    "rot",
                ],
                "GearRack",
            )?;
            let n_teeth = opt_u32(&["n_teeth", "teeth"], 12, 1, "GearRack")?;
            (
                GeomOp::GearRack {
                    n_teeth,
                    module_m: opt_num(o, &["module_m", "module"], "m", 0.003)?,
                    pressure_angle_deg: opt_num(o, &["pressure_angle_deg"], "deg", 20.0)?,
                    helix_angle_deg: opt_num(o, &["helix_angle_deg"], "deg", 0.0)?,
                    face_width_m: opt_num(o, &["face_width_m", "face_width"], "m", 0.02)?,
                    backing_height_m: opt_num(o, &["backing_height_m"], "m", 0.01)?,
                    ha_star: opt_num(o, &["ha_star"], "", 1.0)?,
                    hf_star: opt_num(o, &["hf_star"], "", 1.25)?,
                    backlash_m: opt_num(o, &["backlash_m"], "m", 0.0)?,
                    tip_relief_m: opt_num(o, &["tip_relief_m"], "m", 0.0)?,
                    lead_crowning_m: opt_num(o, &["lead_crowning_m"], "m", 0.0)?,
                    edge_chamfer_m: opt_num(o, &["edge_chamfer_m"], "m", 0.0)?,
                    center: opt_v3(o, &["center"], "m", [0.0, 0.0, 0.0])?,
                    rot_deg: opt_v3(o, &["rot_deg", "rot"], "deg", [0.0, 0.0, 0.0])?,
                },
                BoolOpOrMod::Union,
            )
        }
        "extrude2d" | "extrude" => {
            reject_unknown_keys(o, &["type", "kind", "profile", "origin", "rot_deg", "rot", "dir"], "Extrude2D")?;
            (
                GeomOp::Extrude2D {
                    profile: Box::new(parse_extrude_target(p, req_field(o, &["profile"], "Extrude2D")?, "Extrude2D")?),
                    origin: opt_v3(o, &["origin"], "m", [0.0, 0.0, 0.0])?,
                    rot_deg: opt_v3(o, &["rot_deg", "rot"], "deg", [0.0, 0.0, 0.0])?,
                    dir: req_v3(o, &["dir"], "m", "Extrude2D")?,
                },
                BoolOpOrMod::Union,
            )
        }
        "revolve2d" | "revolve" => {
            reject_unknown_keys(
                o,
                &[
                    "type",
                    "kind",
                    "profile",
                    "origin",
                    "rot_deg",
                    "rot",
                    "axis_origin",
                    "axis_dir",
                    "angle_deg",
                    "angle",
                ],
                "Revolve2D",
            )?;
            (
                GeomOp::Revolve2D {
                    profile: Box::new(parse_extrude_target(p, req_field(o, &["profile"], "Revolve2D")?, "Revolve2D")?),
                    origin: opt_v3(o, &["origin"], "m", [0.0, 0.0, 0.0])?,
                    rot_deg: opt_v3(o, &["rot_deg", "rot"], "deg", [0.0, 0.0, 0.0])?,
                    axis_origin: opt_v3(o, &["axis_origin"], "m", [0.0, 0.0, 0.0])?,
                    axis_dir: opt_v3(o, &["axis_dir"], "", [0.0, 1.0, 0.0])?,
                    angle_deg: opt_num(o, &["angle_deg", "angle"], "deg", 360.0)?,
                },
                BoolOpOrMod::Union,
            )
        }
        "surfaceimport" | "surfacemesh" => {
            (GeomOp::SurfaceImport { src: parse_import_source(o, "SurfaceImport")? }, BoolOpOrMod::Union)
        }
        "volumeimport" | "volumemesh" => {
            (GeomOp::VolumeImport { src: parse_import_source(o, "VolumeImport")? }, BoolOpOrMod::Union)
        }
        "import" => {
            let src = parse_import_source(o, "Import")?;
            match dim {
                GeomDim::D1 => (GeomOp::PointsCsv { src }, BoolOpOrMod::Union),
                GeomDim::D2 => (GeomOp::ShellMeshImport { src }, BoolOpOrMod::Union),
                GeomDim::D3 => {
                    let (_, k) = infer_import_kind(&src.path, Some(GeomDim::D3), None)?;
                    if k == "VolumeImport" {
                        (GeomOp::VolumeImport { src }, BoolOpOrMod::Union)
                    } else {
                        (GeomOp::SurfaceImport { src }, BoolOpOrMod::Union)
                    }
                }
            }
        }

        // ---- Modifiers
        "transform" => {
            reject_unknown_keys(o, &["type", "kind", "translate", "rot_deg", "rot", "scale"], "Transform")?;
            (
                GeomOp::Transform {
                    translate: opt_v3(o, &["translate"], "m", [0.0, 0.0, 0.0])?,
                    rot_deg: opt_v3(o, &["rot_deg", "rot"], "deg", [0.0, 0.0, 0.0])?,
                    scale: opt_num(o, &["scale"], "", 1.0)?,
                },
                BoolOpOrMod::Modify,
            )
        }
        "fillet" => {
            reject_unknown_keys(o, &["type", "kind", "edge_ids", "radius", "r"], "Fillet")?;
            (
                GeomOp::Fillet { edge_ids: u32_vec("edge_ids")?, radius: req_num(o, &["radius", "r"], "m", "Fillet")? },
                BoolOpOrMod::Modify,
            )
        }
        "chamfer" => {
            reject_unknown_keys(o, &["type", "kind", "edge_ids", "dist", "d"], "Chamfer")?;
            (
                GeomOp::Chamfer { edge_ids: u32_vec("edge_ids")?, dist: req_num(o, &["dist", "d"], "m", "Chamfer")? },
                BoolOpOrMod::Modify,
            )
        }
        "compoundpartition" | "partition" => {
            reject_unknown_keys(o, &["type", "kind", "targets"], "CompoundPartition")?;
            (GeomOp::CompoundPartition { targets: u32_vec("targets")? }, BoolOpOrMod::Partition)
        }
        _ => {
            let valid = match dim {
                GeomDim::D1 => "Line, Arc, Polyline, Helix, Spline, PointsCsv, Transform",
                GeomDim::D2 => {
                    "Rect, Circle, Ellipse, Polygon, RegularPolygon, AirfoilNaca, Sketch, Polyline, ShellMeshImport, Transform"
                }
                GeomDim::D3 => {
                    "Box, Sphere, Cylinder, Cone, Torus, Ellipsoid, Gear, GearRack, Extrude2D, Revolve2D, SurfaceImport, VolumeImport, PointsCsv, Transform, Fillet, Chamfer, CompoundPartition"
                }
            };
            return Err(format!("unknown shape type '{ty}' for {} geometry; valid types: {valid}", dim_label(dim)));
        }
    };
    if !shape.allowed_in(dim) {
        return Err(format!("shape '{ty}' is not supported in a {} GeometryAsset", dim_label(dim)));
    }
    Ok((shape, def_op))
}

fn fmt_pnum(n: &ParamNum) -> String {
    match n {
        ParamNum::Num(v) => fmt_num(*v),
        ParamNum::Expr(s) => format!("\"{s}\""),
    }
}

fn fmt_pv2(v: &ParamV2) -> String {
    format!("[{}, {}]", fmt_pnum(&v[0]), fmt_pnum(&v[1]))
}

fn fmt_pv3(v: &ParamV3) -> String {
    format!("[{}, {}, {}]", fmt_pnum(&v[0]), fmt_pnum(&v[1]), fmt_pnum(&v[2]))
}

fn fmt_f3(v: [f64; 3]) -> String {
    format!("[{}, {}, {}]", fmt_num(v[0]), fmt_num(v[1]), fmt_num(v[2]))
}

fn fmt_import_src(src: &ImportSource) -> String {
    let mut s = format!(
        "path={:?}, scale={}, offset={}, crease={}",
        src.path,
        fmt_num(src.scale),
        fmt_f3(src.offset),
        fmt_num(src.crease)
    );
    if src.embedded_b64.is_some() {
        s += ", embedded=true";
    }
    s
}

fn fmt_extrude_target(t: &ExtrudeTarget) -> String {
    match t {
        ExtrudeTarget::Inline { features } => format!("Inline({} feature(s))", features.len()),
        ExtrudeTarget::Profile { asset_id, profile } => match profile {
            Some(pr) => format!("Profile(asset=#{asset_id}, profile='{pr}')"),
            None => format!("Profile(asset=#{asset_id})"),
        },
    }
}

fn is_pnum_default(n: &ParamNum, def: f64) -> bool {
    matches!(n, ParamNum::Num(v) if (*v - def).abs() <= 1e-12)
}

fn is_pv3_zero(v: &ParamV3) -> bool {
    v.iter().all(|c| is_pnum_default(c, 0.0))
}

fn fmt_geom_op(op: &GeomOp) -> String {
    match op {
        GeomOp::Line { a, b } => format!("Line {{a={}, b={}}}", fmt_pv3(a), fmt_pv3(b)),
        GeomOp::Arc { center, start, axis, angle_deg } => format!(
            "Arc {{center={}, start={}, axis={}, angle_deg={}}}",
            fmt_pv3(center),
            fmt_pv3(start),
            fmt_pv3(axis),
            fmt_pnum(angle_deg)
        ),
        GeomOp::Polyline { pts, closed } => format!("Polyline {{{} pts, closed={closed}}}", pts.len()),
        GeomOp::Helix { center, axis, radius, pitch, turns } => format!(
            "Helix {{center={}, axis={}, radius={}, pitch={}, turns={}}}",
            fmt_pv3(center),
            fmt_pv3(axis),
            fmt_pnum(radius),
            fmt_pnum(pitch),
            fmt_pnum(turns)
        ),
        GeomOp::Spline { ctrl, closed, samples } => {
            format!("Spline {{{} ctrl, closed={closed}, samples={samples}}}", ctrl.len())
        }
        GeomOp::PointsCsv { src } => format!("PointsCsv {{{}}}", fmt_import_src(src)),
        GeomOp::Rect { center, size, angle_deg } => {
            format!("Rect {{center={}, size={}, angle_deg={}}}", fmt_pv2(center), fmt_pv2(size), fmt_pnum(angle_deg))
        }
        GeomOp::Circle { center, radius } => {
            format!("Circle {{center={}, radius={}}}", fmt_pv2(center), fmt_pnum(radius))
        }
        GeomOp::Ellipse { center, semi, angle_deg } => {
            format!("Ellipse {{center={}, semi={}, angle_deg={}}}", fmt_pv2(center), fmt_pv2(semi), fmt_pnum(angle_deg))
        }
        GeomOp::Polygon { pts } => format!("Polygon {{{} pts}}", pts.len()),
        GeomOp::RegularPolygon { center, radius, sides, angle_deg } => format!(
            "RegularPolygon {{center={}, radius={}, sides={sides}, angle_deg={}}}",
            fmt_pv2(center),
            fmt_pnum(radius),
            fmt_pnum(angle_deg)
        ),
        GeomOp::AirfoilNaca { code, chord, origin, angle_deg, n_pts } => format!(
            "AirfoilNaca {{code='{code}', chord={}, origin={}, angle_deg={}, n_pts={n_pts}}}",
            fmt_pnum(chord),
            fmt_pv2(origin),
            fmt_pnum(angle_deg)
        ),
        GeomOp::Sketch { start, segs, closed } => {
            format!("Sketch {{start={}, {} segs, closed={closed}}}", fmt_pv2(start), segs.len())
        }
        GeomOp::ShellMeshImport { src } => format!("ShellMeshImport {{{}}}", fmt_import_src(src)),
        GeomOp::Box { center, size, rot_deg } => {
            format!("Box {{center={}, size={}, rot_deg={}}}", fmt_pv3(center), fmt_pv3(size), fmt_pv3(rot_deg))
        }
        GeomOp::Sphere { center, radius } => {
            format!("Sphere {{center={}, radius={}}}", fmt_pv3(center), fmt_pnum(radius))
        }
        GeomOp::Cylinder { a, b, radius } => {
            format!("Cylinder {{a={}, b={}, radius={}}}", fmt_pv3(a), fmt_pv3(b), fmt_pnum(radius))
        }
        GeomOp::Cone { a, b, ra, rb } => {
            format!("Cone {{a={}, b={}, ra={}, rb={}}}", fmt_pv3(a), fmt_pv3(b), fmt_pnum(ra), fmt_pnum(rb))
        }
        GeomOp::Torus { center, axis, major, minor } => format!(
            "Torus {{center={}, axis={}, major={}, minor={}}}",
            fmt_pv3(center),
            fmt_pv3(axis),
            fmt_pnum(major),
            fmt_pnum(minor)
        ),
        GeomOp::Ellipsoid { center, semi } => {
            format!("Ellipsoid {{center={}, semi={}}}", fmt_pv3(center), fmt_pv3(semi))
        }
        GeomOp::Gear {
            gear_kind,
            tooth_form,
            teeth,
            mate_teeth,
            module_m,
            pressure_angle_deg,
            helix_angle_deg,
            shaft_angle_deg,
            face_width_m,
            profile_shift,
            ha_star,
            hf_star,
            rho_fp_star,
            backlash_m,
            tip_relief_m,
            tip_relief_len_frac,
            tip_relief_exp,
            root_relief_m,
            profile_crowning_m,
            lead_crowning_m,
            end_relief_m,
            helix_slope_mod_m,
            tip_chamfer_m,
            edge_chamfer_m,
            bore_radius_m,
            rim_thickness_m,
            hub_radius_m,
            hub_length_m,
            web_thickness_m,
            lightening_holes,
            lightening_hole_radius_m,
            center,
            rot_deg,
            phase_deg,
        } => {
            let mut parts = vec![
                format!("gear_kind='{gear_kind}'"),
                format!("tooth_form='{tooth_form}'"),
                format!("teeth={teeth}"),
                format!("module_m={}", fmt_pnum(module_m)),
                format!("face_width_m={}", fmt_pnum(face_width_m)),
                format!("pressure_angle_deg={}", fmt_pnum(pressure_angle_deg)),
            ];
            if gear_kind.eq_ignore_ascii_case("bevel") {
                parts.push(format!("mate_teeth={mate_teeth}"));
                parts.push(format!("shaft_angle_deg={}", fmt_pnum(shaft_angle_deg)));
            }
            for (k, v, def) in [
                ("helix_angle_deg", helix_angle_deg, 0.0),
                ("profile_shift", profile_shift, 0.0),
                ("ha_star", ha_star, 1.0),
                ("hf_star", hf_star, 1.25),
                ("rho_fp_star", rho_fp_star, 0.38),
                ("backlash_m", backlash_m, 0.0),
                ("tip_relief_m", tip_relief_m, 0.0),
                ("tip_relief_len_frac", tip_relief_len_frac, 0.25),
                ("tip_relief_exp", tip_relief_exp, 1.5),
                ("root_relief_m", root_relief_m, 0.0),
                ("profile_crowning_m", profile_crowning_m, 0.0),
                ("lead_crowning_m", lead_crowning_m, 0.0),
                ("end_relief_m", end_relief_m, 0.0),
                ("helix_slope_mod_m", helix_slope_mod_m, 0.0),
                ("tip_chamfer_m", tip_chamfer_m, 0.0),
                ("edge_chamfer_m", edge_chamfer_m, 0.0),
                ("bore_radius_m", bore_radius_m, 0.0),
                ("rim_thickness_m", rim_thickness_m, 0.0),
                ("hub_radius_m", hub_radius_m, 0.0),
                ("hub_length_m", hub_length_m, 0.0),
                ("web_thickness_m", web_thickness_m, 0.0),
                ("lightening_hole_radius_m", lightening_hole_radius_m, 0.0),
                ("phase_deg", phase_deg, 0.0),
            ] {
                if !is_pnum_default(v, def) {
                    parts.push(format!("{k}={}", fmt_pnum(v)));
                }
            }
            if *lightening_holes > 0 {
                parts.push(format!("lightening_holes={lightening_holes}"));
            }
            if !is_pv3_zero(center) {
                parts.push(format!("center={}", fmt_pv3(center)));
            }
            if !is_pv3_zero(rot_deg) {
                parts.push(format!("rot_deg={}", fmt_pv3(rot_deg)));
            }
            format!("Gear {{{}}}", parts.join(", "))
        }
        GeomOp::GearRack {
            n_teeth,
            module_m,
            pressure_angle_deg,
            helix_angle_deg,
            face_width_m,
            backing_height_m,
            ha_star,
            hf_star,
            backlash_m,
            tip_relief_m,
            lead_crowning_m,
            edge_chamfer_m,
            center,
            rot_deg,
        } => {
            let mut parts = vec![
                format!("n_teeth={n_teeth}"),
                format!("module_m={}", fmt_pnum(module_m)),
                format!("face_width_m={}", fmt_pnum(face_width_m)),
                format!("backing_height_m={}", fmt_pnum(backing_height_m)),
                format!("pressure_angle_deg={}", fmt_pnum(pressure_angle_deg)),
            ];
            for (k, v, def) in [
                ("helix_angle_deg", helix_angle_deg, 0.0),
                ("ha_star", ha_star, 1.0),
                ("hf_star", hf_star, 1.25),
                ("backlash_m", backlash_m, 0.0),
                ("tip_relief_m", tip_relief_m, 0.0),
                ("lead_crowning_m", lead_crowning_m, 0.0),
                ("edge_chamfer_m", edge_chamfer_m, 0.0),
            ] {
                if !is_pnum_default(v, def) {
                    parts.push(format!("{k}={}", fmt_pnum(v)));
                }
            }
            if !is_pv3_zero(center) {
                parts.push(format!("center={}", fmt_pv3(center)));
            }
            if !is_pv3_zero(rot_deg) {
                parts.push(format!("rot_deg={}", fmt_pv3(rot_deg)));
            }
            format!("GearRack {{{}}}", parts.join(", "))
        }
        GeomOp::Extrude2D { profile, origin, rot_deg, dir } => format!(
            "Extrude2D {{profile={}, origin={}, rot_deg={}, dir={}}}",
            fmt_extrude_target(profile),
            fmt_pv3(origin),
            fmt_pv3(rot_deg),
            fmt_pv3(dir)
        ),
        GeomOp::Revolve2D { profile, origin, rot_deg, axis_origin, axis_dir, angle_deg } => format!(
            "Revolve2D {{profile={}, origin={}, rot_deg={}, axis_origin={}, axis_dir={}, angle_deg={}}}",
            fmt_extrude_target(profile),
            fmt_pv3(origin),
            fmt_pv3(rot_deg),
            fmt_pv3(axis_origin),
            fmt_pv3(axis_dir),
            fmt_pnum(angle_deg)
        ),
        GeomOp::SurfaceImport { src } => format!("SurfaceImport {{{}}}", fmt_import_src(src)),
        GeomOp::VolumeImport { src } => format!("VolumeImport {{{}}}", fmt_import_src(src)),
        GeomOp::Transform { translate, rot_deg, scale } => format!(
            "Transform {{translate={}, rot_deg={}, scale={}}}",
            fmt_pv3(translate),
            fmt_pv3(rot_deg),
            fmt_pnum(scale)
        ),
        GeomOp::Fillet { edge_ids, radius } => format!("Fillet {{edge_ids={edge_ids:?}, radius={}}}", fmt_pnum(radius)),
        GeomOp::Chamfer { edge_ids, dist } => format!("Chamfer {{edge_ids={edge_ids:?}, dist={}}}", fmt_pnum(dist)),
        GeomOp::CompoundPartition { targets } => format!("CompoundPartition {{targets={targets:?}}}"),
        GeomOp::Unknown => "Unknown {}".into(),
    }
}

fn fmt_selector(sel: &GeomSelector) -> String {
    match sel {
        GeomSelector::CadFace { feature, face } => format!("CadFace {{feature={feature}, face={face}}}"),
        GeomSelector::CadEdge { feature, edge } => format!("CadEdge {{feature={feature}, edge={edge}}}"),
        GeomSelector::CadVertex { feature, vertex } => format!("CadVertex {{feature={feature}, vertex={vertex}}}"),
        GeomSelector::Tangent { seed, angle_deg } => {
            format!("Tangent {{seed={}, angle_deg={}}}", fmt_f3(*seed), fmt_num(*angle_deg))
        }
        GeomSelector::TangentEdge { seed, angle_deg, crease } => format!(
            "TangentEdge {{seed={}, angle_deg={}, crease={}}}",
            fmt_f3(*seed),
            fmt_num(*angle_deg),
            fmt_num(*crease)
        ),
        GeomSelector::Plane { point, normal, tol } => {
            format!("Plane {{point={}, normal={}, tol={}}}", fmt_f3(*point), fmt_f3(*normal), fmt_num(*tol))
        }
        GeomSelector::Box { min, max } => format!("Box {{min={}, max={}}}", fmt_f3(*min), fmt_f3(*max)),
        GeomSelector::Sphere { center, radius } => {
            format!("Sphere {{center={}, radius={}}}", fmt_f3(*center), fmt_num(*radius))
        }
        GeomSelector::Paint { pts, radius } => format!("Paint {{{} pts, radius={}}}", pts.len(), fmt_num(*radius)),
        GeomSelector::Nearest { point } => format!("Nearest {{point={}}}", fmt_f3(*point)),
        GeomSelector::Region { name } => format!("Region {{name='{name}'}}"),
        GeomSelector::FaceName { name, body, .. } => match body {
            Some(b) => format!("FaceName {{body='{b}', name='{name}'}}"),
            None => format!("FaceName {{name='{name}'}}"),
        },
        GeomSelector::All => "All {}".into(),
    }
}

fn preview_bounds(prev: &PreviewMesh) -> Option<([f64; 3], [f64; 3])> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut any = false;
    for p in prev.verts.iter().chain(&prev.edge_pts).chain(&prev.vertices) {
        any = true;
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    any.then_some((lo, hi))
}

fn preview_text(asset: &GeometryAsset, p: &Project) -> String {
    let env = case_env(&p.cases, 0);
    match eval_preview(asset, &env, Some(&p.geometries)) {
        Ok(prev) => {
            let mut parts = vec![];
            if let Some((lo, hi)) = preview_bounds(&prev) {
                parts.push(format!(
                    "bounds=[{}..{}, {}..{}, {}..{}] m",
                    fmt_num(lo[0]),
                    fmt_num(hi[0]),
                    fmt_num(lo[1]),
                    fmt_num(hi[1]),
                    fmt_num(lo[2]),
                    fmt_num(hi[2])
                ));
            }
            if prev.props.volume > 0.0 {
                parts.push(format!("volume={} m³", fmt_num(prev.props.volume)));
            }
            if prev.props.area > 0.0 {
                parts.push(format!("area={} m²", fmt_num(prev.props.area)));
            }
            if prev.props.volume > 0.0 || prev.props.area > 0.0 {
                let c = prev.props.centroid;
                parts.push(format!("centroid=({}, {}, {}) m", fmt_num(c[0]), fmt_num(c[1]), fmt_num(c[2])));
            }
            if !prev.open_profiles.is_empty() {
                let names: Vec<&str> = prev.open_profiles.keys().map(String::as_str).collect();
                parts.push(format!("profiles=[{}]", names.join(", ")));
            }
            if parts.is_empty() { "preview: empty".into() } else { format!("preview: {}", parts.join(", ")) }
        }
        Err(e) => format!("preview warning: {e}"),
    }
}

fn parse_entity_kind(s: &str) -> Result<GeomEntityKind, String> {
    match norm(s).as_str() {
        "face" | "surface" | "patch" => Ok(GeomEntityKind::Face),
        "line" | "edge" | "curve" => Ok(GeomEntityKind::Line),
        "point" | "vertex" | "node" => Ok(GeomEntityKind::Point),
        "volume" | "region" | "solid" => Ok(GeomEntityKind::Volume),
        _ => Err(format!("unknown entity_kind '{s}'; use Face, Line, Point, or Volume")),
    }
}

fn parse_domain(s: &str) -> Result<Domain, String> {
    match norm(s).as_str() {
        "mech" | "3d" | "3dmechanical" | "mechanical" => Ok(Domain::Mech),
        "shaft" | "1dshaft" => Ok(Domain::Shaft),
        "vehicle" => Ok(Domain::Vehicle),
        "acoustic" | "acoustics" => Ok(Domain::Acoustic),
        "electric" | "electrical" | "electricalpin" => Ok(Domain::Electric),
        "signal" | "control" | "controlsignal" => Ok(Domain::Signal),
        "heat" | "thermal" => Ok(Domain::Heat),
        "gas" | "gasflow" => Ok(Domain::Gas),
        "fluid" | "cfd" | "cfdflow" => Ok(Domain::Fluid),
        "refrigerant" | "refrig" => Ok(Domain::Refrigerant),
        "valvetrain" => Ok(Domain::Valvetrain),
        "liquid" | "hydraulic" | "hyd" | "coolant" => Ok(Domain::Liquid),
        "duct" | "ductacoustic" | "ductacoustics" => Ok(Domain::Duct),
        _ => Err(format!(
            "unknown domain '{s}'; use Mech, Heat, Fluid, Acoustic, Electric, Gas, Shaft, Vehicle, Signal, Refrigerant, Valvetrain, Liquid, or Duct"
        )),
    }
}

fn parse_selector(v: &Json) -> Result<GeomSelector, String> {
    let o = v.as_object().ok_or("each selector must be an object with 'type'")?;
    let ty = o.get("type").or_else(|| o.get("kind")).and_then(|x| x.as_str()).ok_or("selector needs 'type'")?;
    let u32_f = |k: &str, def: Option<u32>| -> Result<u32, String> {
        match o.get(k) {
            Some(val) => params::num_of(val)
                .filter(|x| *x >= 0.0 && x.fract() == 0.0)
                .map(|x| x as u32)
                .ok_or_else(|| format!("{ty}: '{k}' must be a non-negative integer")),
            None => def.ok_or_else(|| format!("{ty}: missing '{k}'")),
        }
    };
    match norm(ty).as_str() {
        "plane" => {
            reject_unknown_keys(o, &["type", "kind", "point", "normal", "tol"], "Plane")?;
            Ok(GeomSelector::Plane {
                point: f64_v3(req_field(o, &["point"], "Plane")?, "point")?,
                normal: f64_v3(req_field(o, &["normal"], "Plane")?, "normal")?,
                tol: o
                    .get("tol")
                    .map(|x| params::num_in(x, "m").ok_or("Plane 'tol' must be a number [m]"))
                    .transpose()?
                    .unwrap_or(1e-4),
            })
        }
        "box" => {
            reject_unknown_keys(o, &["type", "kind", "min", "max"], "Box")?;
            Ok(GeomSelector::Box {
                min: f64_v3(req_field(o, &["min"], "Box")?, "min")?,
                max: f64_v3(req_field(o, &["max"], "Box")?, "max")?,
            })
        }
        "sphere" => {
            reject_unknown_keys(o, &["type", "kind", "center", "radius", "r"], "Sphere")?;
            Ok(GeomSelector::Sphere {
                center: f64_v3(req_field(o, &["center"], "Sphere")?, "center")?,
                radius: params::num_in(req_field(o, &["radius", "r"], "Sphere")?, "m")
                    .ok_or("Sphere 'radius' must be a number [m]")?,
            })
        }
        "nearest" => {
            reject_unknown_keys(o, &["type", "kind", "point"], "Nearest")?;
            Ok(GeomSelector::Nearest { point: f64_v3(req_field(o, &["point"], "Nearest")?, "point")? })
        }
        "cadface" => {
            reject_unknown_keys(o, &["type", "kind", "feature", "face"], "CadFace")?;
            Ok(GeomSelector::CadFace { feature: u32_f("feature", Some(0))?, face: u32_f("face", None)? })
        }
        "cadedge" => {
            reject_unknown_keys(o, &["type", "kind", "feature", "edge"], "CadEdge")?;
            Ok(GeomSelector::CadEdge { feature: u32_f("feature", Some(0))?, edge: u32_f("edge", None)? })
        }
        "cadvertex" => {
            reject_unknown_keys(o, &["type", "kind", "feature", "vertex"], "CadVertex")?;
            Ok(GeomSelector::CadVertex { feature: u32_f("feature", Some(0))?, vertex: u32_f("vertex", None)? })
        }
        "tangent" => {
            reject_unknown_keys(o, &["type", "kind", "seed", "angle_deg", "angle"], "Tangent")?;
            Ok(GeomSelector::Tangent {
                seed: f64_v3(req_field(o, &["seed"], "Tangent")?, "seed")?,
                angle_deg: o
                    .get("angle_deg")
                    .or_else(|| o.get("angle"))
                    .map(|x| params::num_in(x, "deg").ok_or("Tangent 'angle_deg' must be a number [deg]"))
                    .transpose()?
                    .unwrap_or(30.0),
            })
        }
        "tangentedge" => {
            reject_unknown_keys(o, &["type", "kind", "seed", "angle_deg", "angle", "crease"], "TangentEdge")?;
            Ok(GeomSelector::TangentEdge {
                seed: f64_v3(req_field(o, &["seed"], "TangentEdge")?, "seed")?,
                angle_deg: o
                    .get("angle_deg")
                    .or_else(|| o.get("angle"))
                    .map(|x| params::num_in(x, "deg").ok_or("TangentEdge 'angle_deg' must be a number [deg]"))
                    .transpose()?
                    .unwrap_or(30.0),
                crease: o
                    .get("crease")
                    .map(|x| params::num_in(x, "deg").ok_or("TangentEdge 'crease' must be a number [deg]"))
                    .transpose()?
                    .unwrap_or(DEFAULT_CREASE_ANGLE),
            })
        }
        "region" => {
            reject_unknown_keys(o, &["type", "kind", "name"], "Region")?;
            Ok(GeomSelector::Region {
                name: req_field(o, &["name"], "Region")?.as_str().ok_or("Region 'name' must be a string")?.to_string(),
            })
        }
        "all" => {
            reject_unknown_keys(o, &["type", "kind"], "All")?;
            Ok(GeomSelector::All)
        }
        _ => Err(format!(
            "unknown selector type '{ty}'; use Plane, Box, Sphere, Nearest, CadFace, CadEdge, CadVertex, Tangent, TangentEdge, Region, or All"
        )),
    }
}

fn parse_elem_shape(s: &str, dim: GeomDim) -> Result<ElemShape, String> {
    let shape = match norm(s).as_str() {
        "seg2" => ElemShape::Seg2,
        "seg3" => ElemShape::Seg3,
        "tri3" => ElemShape::Tri3,
        "tri6" => ElemShape::Tri6,
        "quad4" => ElemShape::Quad4,
        "quad8" => ElemShape::Quad8,
        "tet4" => ElemShape::Tet4,
        "tet10" => ElemShape::Tet10,
        "hex8" => ElemShape::Hex8,
        "hex20" => ElemShape::Hex20,
        _ => {
            return Err(format!(
                "unknown element shape '{s}'; use Seg2/Seg3 (1D), Tri3/Tri6/Quad4/Quad8 (2D), or Tet4/Tet10/Hex8/Hex20 (3D)"
            ));
        }
    };
    let want = match dim {
        GeomDim::D1 => 1,
        GeomDim::D2 => 2,
        GeomDim::D3 => 3,
    };
    if shape.dim() != want {
        let valid = match dim {
            GeomDim::D1 => "Seg2, Seg3",
            GeomDim::D2 => "Tri3, Tri6, Quad4, Quad8",
            GeomDim::D3 => "Tet4, Tet10, Hex8, Hex20",
        };
        return Err(format!(
            "element shape '{s}' is {}D, incompatible with {} GeometryAsset (valid: {valid})",
            shape.dim(),
            dim_label(dim)
        ));
    }
    Ok(shape)
}

fn asset_missing(p: &Project, id: u32) -> String {
    let ids: Vec<String> = p.geometries.iter().take(12).map(|g| format!("#{} '{}'", g.id, g.name)).collect();
    format!("no geometry asset #{id}; geometries: {}", if ids.is_empty() { "(none)".into() } else { ids.join(", ") })
}

fn bound_labels(p: &Project, asset_id: u32) -> Vec<String> {
    let mut bound: Vec<String> = p
        .components
        .iter()
        .filter_map(|c| {
            let gr = c.geom.as_ref().filter(|g| g.asset_id == asset_id)?;
            let mut t = format!("#{} {}", c.id, c.name);
            if let Some(r) = &gr.region {
                t += &format!("(region={r})");
            }
            if let Some(pr) = &gr.profile {
                t += &format!("[profile={pr}]");
            }
            Some(t)
        })
        .collect();
    for f in &p.nav {
        for c in &f.components {
            if c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id) {
                bound.push(format!("{}:#{} {}", f.def, c.id, c.name));
            }
        }
    }
    let open: BTreeSet<&str> = p.nav.iter().map(|f| f.def.as_str()).collect();
    for sub in &p.subs {
        if open.contains(sub.name.as_str()) {
            continue;
        }
        for c in &sub.components {
            if c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id) {
                bound.push(format!("{}:{}", sub.name, c.name));
            }
        }
    }
    bound
}

fn format_capped_bound(bound: &[String], empty_label: &str) -> String {
    if bound.is_empty() {
        return empty_label.to_string();
    }
    let shown: Vec<&str> = bound.iter().take(6).map(String::as_str).collect();
    let more = bound.len().saturating_sub(6);
    if more > 0 { format!("{}, … +{more}", shown.join(", ")) } else { shown.join(", ") }
}

pub(super) fn list_geometries(p: &Project) -> String {
    if p.geometries.is_empty() {
        return "(no geometry assets in the model; use create_geometry, import_geometry, or add a geometry-bearing component)".into();
    }
    let mut s = format!("{} geometry asset(s):\n", p.geometries.len());
    for a in &p.geometries {
        let feats = if a.features.is_empty() {
            "0 features".into()
        } else if a.features.len() <= 6 {
            let list: Vec<String> = a
                .features
                .iter()
                .map(|f| format!("#{} {}({})", f.id, f.op.name(), if f.name.is_empty() { "feat" } else { &f.name }))
                .collect();
            format!("{} feature(s) [{}]", a.features.len(), list.join(", "))
        } else {
            format!("{} feature(s) (use get_geometry for all {} features)", a.features.len(), a.features.len())
        };
        let regs: Vec<String> = a.effective_regions().into_iter().map(|(i, n)| format!("{i}:{n}")).collect();
        let ifaces = if a.interfaces.is_empty() {
            "none".into()
        } else {
            a.interfaces
                .iter()
                .map(|i| format!("{} ({:?}, {} sel)", i.name, i.entity_kind, i.selectors.len()))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let mesh = match &a.mesh_spec {
            Some(ms) => format!(
                "{}, {:?}, size={} m, min={} m, growth={}",
                if ms.enabled { "enabled" } else { "disabled" },
                ms.shape,
                fmt_num(ms.size),
                fmt_num(ms.min_size),
                fmt_num(ms.growth)
            ),
            None => "none".into(),
        };
        let bound = bound_labels(p, a.id);
        s += &format!(
            "  #{} '{}' ({}): {feats}\n    regions: {}\n    interfaces: {ifaces}\n    mesh: {mesh}\n    bound: {}\n",
            a.id,
            a.name,
            dim_label(a.dim),
            regs.join(", "),
            format_capped_bound(&bound, "(none)")
        );
    }
    s
}

pub(super) fn get_geometry(p: &Project, a: &Json) -> Result<String, String> {
    let asset_id = find_geometry_arg(p, a, "asset")?;
    let asset = p.geometry(asset_id).ok_or_else(|| asset_missing(p, asset_id))?;
    let case_idx = u_arg(a, "case")?.unwrap_or(0);
    if case_idx >= p.cases.cases.len() {
        return Err(format!("no case {case_idx} (cases 0..{})", p.cases.cases.len().saturating_sub(1)));
    }
    let near = arg(a, "near").map(|v| f64_v3(v, "near")).transpose()?;
    let radius = f_arg(a, "radius")?;
    if let Some(r) = radius {
        if near.is_none() {
            return Err("'radius' requires 'near'".into());
        }
        if !r.is_finite() || r <= 0.0 {
            return Err("'radius' must be positive".into());
        }
    }
    let include_nodes = b_arg(a, "include_nodes")?.unwrap_or(false) || near.is_some();
    let include_topology = b_arg(a, "include_topology")?.unwrap_or(false);
    let max_nodes = u_arg(a, "max_nodes")?.unwrap_or(50).clamp(1, 200);

    let mut s =
        format!("#{} '{}' ({}, {} feature(s))\n", asset.id, asset.name, dim_label(asset.dim), asset.features.len());
    if asset.dim == GeomDim::D2 && (asset.plane.origin != [0.0; 3] || asset.plane.rot != [0.0; 3]) {
        s += &format!("plane: origin={} m, rot={} deg\n", fmt_f3(asset.plane.origin), fmt_f3(asset.plane.rot));
    }

    s += "features:\n";
    if asset.features.is_empty() {
        s += "  (none)\n";
    } else {
        for f in &asset.features {
            let nm = if f.name.is_empty() { "(unnamed)" } else { f.name.as_str() };
            let state = if f.enabled { "enabled" } else { "disabled" };
            let reg = f.region.as_deref().map(|r| format!(", region={r}")).unwrap_or_default();
            s += &format!("  #{} {} '{}' ({state}{reg}) {}\n", f.id, f.op.name(), nm, fmt_geom_op(&f.shape));
        }
    }

    let regs: Vec<String> = asset
        .effective_regions()
        .into_iter()
        .map(|(i, n)| {
            let note = asset
                .regions
                .iter()
                .find(|r| r.name.trim() == n && !r.note.trim().is_empty())
                .map(|r| format!(" ({})", r.note.trim()))
                .unwrap_or_default();
            format!("{i}:{n}{note}")
        })
        .collect();
    s += &format!("regions: {}\n", regs.join(", "));

    s += "interfaces:\n";
    if asset.interfaces.is_empty() {
        s += "  (none)\n";
    } else {
        for iface in &asset.interfaces {
            let mut extras = format!("surface_only={}", iface.surface_only);
            if let Some(ax) = iface.frame_axis {
                extras += &format!(", frame_axis={}", fmt_f3(ax));
            }
            if let Some(dom) = iface.default_domain {
                extras += &format!(", domain={dom:?}");
            }
            let sels: Vec<String> = iface.selectors.iter().map(fmt_selector).collect();
            s += &format!("  '{}' ({:?}, {extras}): [{}]\n", iface.name, iface.entity_kind, sels.join(", "));
            if let Some(ov) = asset.node_overrides.iter().find(|o| o.interface_name == iface.name) {
                let cap_ids = |ids: &[u32]| -> String {
                    let shown: Vec<String> = ids.iter().take(20).map(u32::to_string).collect();
                    let more = ids.len().saturating_sub(20);
                    if more > 0 {
                        format!("[{}, … +{more}]", shown.join(", "))
                    } else {
                        format!("[{}]", shown.join(", "))
                    }
                };
                s += &format!(
                    "    node_overrides: +{} nodes {} / -{} nodes {} (+{} pts, -{} pts)\n",
                    ov.add_nodes.len(),
                    cap_ids(&ov.add_nodes),
                    ov.remove_nodes.len(),
                    cap_ids(&ov.remove_nodes),
                    ov.add_positions.len(),
                    ov.remove_positions.len()
                );
            }
        }
    }

    let spec = asset.effective_mesh_spec();
    let preset_str = spec.preset.map(|pr| pr.label()).unwrap_or("Custom");
    let default_note = if asset.mesh_spec.is_none() { " (default)" } else { "" };
    s += &format!(
        "mesh_spec{default_note}: enabled={}, shape={:?}, preset={preset_str}, size={} m, min_size={} m, growth={}, auto_refine={}, crease_angle={}°\n",
        spec.enabled,
        spec.shape,
        fmt_num(spec.size),
        fmt_num(spec.min_size),
        fmt_num(spec.growth),
        spec.auto_refine,
        fmt_num(spec.crease_angle),
    );
    if !spec.ext.is_default() {
        s += &format!("mesh options (ext): {}\n", serde_json::to_string(&spec.ext).unwrap_or_default());
    }

    let bound = bound_labels(p, asset.id);
    s += &format!("bound: {}\n", format_capped_bound(&bound, "(none)"));
    let usage = p.geometry_usage(asset.id);
    if !usage.profile_assets.is_empty() {
        let profs: Vec<String> = usage.profile_assets.iter().take(6).map(|(id, nm)| format!("#{id} '{nm}'")).collect();
        let more = usage.profile_assets.len().saturating_sub(6);
        s += &format!(
            "referenced as profile by: {}{}\n",
            profs.join(", "),
            if more > 0 { format!(", … +{more}") } else { String::new() }
        );
    }

    if include_nodes {
        let env = case_env(&p.cases, case_idx);
        let mesh_opt = mesh_asset_ready_with_assets(asset, &env, Some(&p.geometries)).or_else(|| {
            if spec.enabled { mesh_asset_with_assets(asset, &env, Some(&p.geometries), None).ok() } else { None }
        });
        match mesh_opt {
            None => {
                s += "nodes: meshing is disabled or unavailable on this asset (enable with mesh_geometry first)\n";
            }
            Some(mesh) => {
                let mut rows: Vec<(usize, f64, bool)> = mesh
                    .nodes
                    .iter()
                    .enumerate()
                    .filter_map(|(i, pos)| {
                        let is_b = mesh.boundary.get(i).copied().unwrap_or(false);
                        let d = if let Some(tgt) = near {
                            let dx = pos[0] - tgt[0];
                            let dy = pos[1] - tgt[1];
                            let dz = pos[2] - tgt[2];
                            (dx * dx + dy * dy + dz * dz).sqrt()
                        } else {
                            0.0
                        };
                        if let Some(rad) = radius
                            && d > rad
                        {
                            return None;
                        }
                        Some((i, d, is_b))
                    })
                    .collect();
                if near.is_some() {
                    rows.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
                }
                let total_matching = rows.len();
                let shown = total_matching.min(max_nodes);
                s += &format!(
                    "nodes (showing {shown} of {total_matching} matching, total {} in mesh, topology_hash={:#x}):\n",
                    mesh.nodes.len(),
                    mesh_topology_hash(&mesh)
                );
                for (i, d, is_b) in rows.into_iter().take(max_nodes) {
                    let pos = mesh.nodes[i];
                    let suffix = match (near.is_some(), is_b) {
                        (true, true) => format!(" (d={} m, boundary)", fmt_num(d)),
                        (true, false) => format!(" (d={} m)", fmt_num(d)),
                        (false, true) => " (boundary)".into(),
                        (false, false) => String::new(),
                    };
                    s += &format!(
                        "  node #{i}: [{}, {}, {}] m{suffix}\n",
                        fmt_num(pos[0]),
                        fmt_num(pos[1]),
                        fmt_num(pos[2])
                    );
                }
            }
        }
    }

    if include_topology {
        let env = case_env(&p.cases, case_idx);
        match eval_preview(asset, &env, Some(&p.geometries)) {
            Ok(prev) => {
                let (faces, edges) = extract_preview_topology(&prev);
                s += &format!(
                    "topology: {} face(s), {} edge(s), {} vertex(es)\n",
                    faces.len(),
                    edges.len(),
                    prev.vertices.len()
                );
                for f in faces.iter().take(24) {
                    let extra = match (f.axis, f.radius_m) {
                        (Some(ax), Some(r)) => format!(", axis={}, r={} m", fmt_f3(ax), fmt_num(r)),
                        _ => String::new(),
                    };
                    s += &format!(
                        "  face #{}: {} area={} m², centroid={} m, normal={}{extra}\n",
                        f.face_id,
                        f.surface_kind,
                        fmt_num(f.area_m2),
                        fmt_f3(f.centroid),
                        fmt_f3(f.normal)
                    );
                }
                if faces.len() > 24 {
                    s += &format!(
                        "  … +{} more face(s) (use inspect_geometry_topology for full/filtered query)\n",
                        faces.len() - 24
                    );
                }
                for e in edges.iter().take(16) {
                    s += &format!(
                        "  edge #{}: {} len={} m, start={} m, end={} m\n",
                        e.edge_id,
                        if e.is_linear { "linear" } else { "curved" },
                        fmt_num(e.length_m),
                        fmt_f3(e.start),
                        fmt_f3(e.end)
                    );
                }
                if edges.len() > 16 {
                    s += &format!("  … +{} more edge(s)\n", edges.len() - 16);
                }
            }
            Err(e) => {
                s += &format!("topology: preview unavailable ({e})\n");
            }
        }
    }
    Ok(s)
}

pub(super) fn create_geometry(p: &mut Project, a: &Json) -> Result<String, String> {
    if arg(a, "import_path").is_some() || arg(a, "import_kind").is_some() {
        return Err("create_geometry does not read files from disk; use import_geometry instead".into());
    }
    let preset =
        s_arg(a, "preset").map(|s| s.trim().to_string()).filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("empty"));
    let explicit_dim = s_arg(a, "dim").map(parse_dim).transpose()?;

    let dim = match (&preset, explicit_dim) {
        (Some(pr), Some(d)) => {
            if let Some(pd) = infer_dim_from_preset(pr)
                && pd != d
            {
                return Err(format!("preset '{pr}' is {} but dim is {}", dim_label(pd), dim_label(d)));
            }
            d
        }
        (Some(pr), None) => infer_dim_from_preset(pr).ok_or_else(|| format!("unknown preset '{pr}'"))?,
        (None, Some(d)) => d,
        (None, None) => GeomDim::D3,
    };

    let plane_origin = match arg(a, "plane_origin") {
        Some(v) => f64_v3(v, "plane_origin")?,
        None => [0.0; 3],
    };
    let plane_rot = match arg(a, "plane_rot") {
        Some(v) => f64_v3(v, "plane_rot")?,
        None => [0.0; 3],
    };
    let name = s_arg(a, "name").map(str::trim).unwrap_or("").to_string();
    let mut asset =
        GeometryAsset { id: 0, name, dim, plane: Plane { origin: plane_origin, rot: plane_rot }, ..Default::default() };
    if let Some(pr) = &preset {
        let mut obj = match arg(a, "params") {
            Some(v) => v.as_object().ok_or("'params' must be an object")?.clone(),
            None => Map::new(),
        };
        obj.insert("type".into(), Json::String(pr.clone()));
        let (shape, op) = parse_geom_op(Some(p), dim, &Json::Object(obj))?;
        let fid = asset.alloc_feature_id();
        asset.features.push(GeomFeature { id: fid, name: pr.clone(), enabled: true, op, region: None, shape });
    }

    let id = p.add_geometry(asset);
    let stored = p.geometry(id).ok_or("geometry not created")?;
    let extra = if stored.features.is_empty() { "empty".into() } else { preview_text(stored, p) };
    Ok(format!(
        "created geometry asset_id={id} '{}' ({}, {} feature(s)); {extra}",
        stored.name,
        dim_label(stored.dim),
        stored.features.len()
    ))
}

pub(super) fn import_geometry(p: &mut Project, a: &Json) -> Result<String, String> {
    let path = s_arg(a, "path")
        .or_else(|| s_arg(a, "import_path"))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("missing required 'path'")?;
    let pth = std::path::Path::new(path);
    if !pth.is_file() {
        return Err(format!("import_geometry: file '{}' does not exist", pth.display()));
    }
    let import_kind = s_arg(a, "import_kind");
    let scale = f_arg(a, "scale")?.unwrap_or(1.0);
    let offset = match arg(a, "offset") {
        Some(v) => f64_v3(v, "offset")?,
        None => [0.0; 3],
    };
    let crease = f_arg(a, "crease")?.unwrap_or(DEFAULT_CREASE_ANGLE);
    let embed = b_arg(a, "embed")?.unwrap_or(false);
    let mut src = ImportSource { path: path.to_string(), scale, offset, crease, ..Default::default() };
    if embed {
        let bytes = std::fs::read(pth).map_err(|e| format!("{}: {e}", pth.display()))?;
        src.embed_bytes(&bytes);
    }

    let make_shape = |ty: &str, src: ImportSource| -> GeomOp {
        match ty {
            "VolumeImport" => GeomOp::VolumeImport { src },
            "ShellMeshImport" => GeomOp::ShellMeshImport { src },
            "PointsCsv" => GeomOp::PointsCsv { src },
            _ => GeomOp::SurfaceImport { src },
        }
    };

    if arg(a, "asset").is_some() || arg(a, "asset_id").is_some() {
        let asset_id = find_geometry_arg(p, a, "asset")?;
        let mut asset = p.geometry(asset_id).cloned().ok_or_else(|| asset_missing(p, asset_id))?;
        let (_, ty) = infer_import_kind(path, Some(asset.dim), import_kind)?;
        let shape = make_shape(ty, src);
        if !shape.allowed_in(asset.dim) {
            return Err(format!("import kind '{ty}' is not supported in a {} GeometryAsset", dim_label(asset.dim)));
        }
        let op = match s_arg(a, "op") {
            Some(s) => parse_bool_op(s)?,
            None => BoolOpOrMod::Union,
        };
        let region = s_arg(a, "region").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        if let Some(ref rn) = region
            && !asset.regions.iter().any(|r| &r.name == rn)
        {
            asset.regions.push(RegionTag { name: rn.clone(), ..Default::default() });
        }
        let feat_name = s_arg(a, "name").map(str::trim).filter(|s| !s.is_empty()).unwrap_or(ty).to_string();
        let fid = asset.alloc_feature_id();
        asset.features.push(GeomFeature { id: fid, name: feat_name, enabled: true, op, region, shape });
        eval_preview(&asset, &case_env(&p.cases, 0), Some(&p.geometries))?;
        if let Some(slot) = p.geometry_mut(asset_id) {
            *slot = asset;
        }
        let deck = apply_deck_arg(p, a, path, asset_id)?;
        let stored = p.geometry(asset_id).ok_or("geometry missing")?;
        let prev = preview_text(stored, p);
        return Ok(format!(
            "imported '{}' as feature #{fid} ({ty}) into geometry #{asset_id} '{}' ({} feature(s){}){deck}; {prev}",
            path,
            stored.name,
            stored.features.len(),
            if embed { ", embedded" } else { "" }
        ));
    }

    let explicit_dim = s_arg(a, "dim").map(parse_dim).transpose()?;
    let (inferred, ty) = infer_import_kind(path, explicit_dim, import_kind)?;
    let dim = match explicit_dim {
        Some(d) if import_kind.is_none() && d != inferred => {
            return Err(format!(
                "import '{path}' inferred as {}, incompatible with dim {}",
                dim_label(inferred),
                dim_label(d)
            ));
        }
        Some(d) => d,
        None => inferred,
    };
    let shape = make_shape(ty, src);
    if !shape.allowed_in(dim) {
        return Err(format!("import kind '{ty}' is not supported in a {} GeometryAsset", dim_label(dim)));
    }
    let plane_origin = match arg(a, "plane_origin") {
        Some(v) => f64_v3(v, "plane_origin")?,
        None => [0.0; 3],
    };
    let plane_rot = match arg(a, "plane_rot") {
        Some(v) => f64_v3(v, "plane_rot")?,
        None => [0.0; 3],
    };
    let name = s_arg(a, "name").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| {
        pth.file_stem()
            .and_then(|s| s.to_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Imported Geometry")
            .to_string()
    });
    let mut asset =
        GeometryAsset { id: 0, name, dim, plane: Plane { origin: plane_origin, rot: plane_rot }, ..Default::default() };
    let fid = asset.alloc_feature_id();
    asset.features.push(GeomFeature {
        id: fid,
        name: ty.into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape,
    });
    eval_preview(&asset, &case_env(&p.cases, 0), Some(&p.geometries))?;
    let id = p.add_geometry(asset);
    let deck = apply_deck_arg(p, a, path, id)?;
    let stored = p.geometry(id).ok_or("geometry not created")?;
    let prev = preview_text(stored, p);
    Ok(format!(
        "imported '{}' -> geometry asset_id={id} '{}' ({}, {ty}{}){deck}; {prev}",
        path,
        stored.name,
        dim_label(stored.dim),
        if embed { ", embedded" } else { "" }
    ))
}

/// `import_geometry` with `apply_deck`: the supports, loads and material of a Nastran / Abaqus deck on the FE part `part`
fn apply_deck_arg(p: &mut Project, a: &Json, path: &str, asset_id: u32) -> Result<String, String> {
    if !b_arg(a, "apply_deck")?.unwrap_or(false) {
        return Ok(String::new());
    }
    let name = resolve_comp_name(p, arg(a, "part").ok_or("apply_deck needs 'part'")?)?;
    let part =
        p.components.iter().find(|c| c.name == name).map(|c| c.id).ok_or_else(|| format!("no component '{name}'"))?;
    if p.comp(part).and_then(|c| c.geom.as_ref()).map(|g| g.asset_id) != Some(asset_id) {
        p.bind_geometry(part, asset_id, None, None);
    }
    let r = crate::fe::deck::apply_deck(p, part, &crate::fe::deck::read(path)?)?;
    Ok(format!(
        "; deck applied to '{name}': {} support(s), {} load(s){}{}",
        r.supports,
        r.loads,
        if r.material { ", material" } else { "" },
        r.warnings.first().map(|w| format!(" (note: {w})")).unwrap_or_default()
    ))
}

pub(super) fn delete_geometry(p: &mut Project, a: &Json) -> Result<String, String> {
    let asset_id = find_geometry_arg(p, a, "asset")?;
    let report = p.remove_geometry(asset_id).ok_or_else(|| asset_missing(p, asset_id))?;
    Ok(format!(
        "deleted geometry #{asset_id} '{}': unbound {} component(s), updated {} profile-referencing asset(s), pruned {} dangling connection(s)",
        report.name, report.unbound_components, report.affected_assets, report.pruned_connections
    ))
}

pub(super) fn rename_geometry(p: &mut Project, a: &Json) -> Result<String, String> {
    let asset_id = find_geometry_arg(p, a, "asset")?;
    let new_name = s_arg(a, "name").unwrap_or("").trim().to_string();
    if new_name.is_empty() {
        return Err("'name' must not be empty".into());
    }
    let old_name = p.geometry(asset_id).ok_or_else(|| asset_missing(p, asset_id))?.name.clone();
    if old_name == new_name {
        return Ok(format!("geometry #{asset_id} is already named '{new_name}'"));
    }
    if p.geometries.iter().any(|g| g.id != asset_id && g.name == new_name) {
        let suggestion = p.unique_geometry_name(&new_name);
        return Err(format!("a geometry asset named '{new_name}' already exists (try '{suggestion}')"));
    }
    if let Some(slot) = p.geometry_mut(asset_id) {
        slot.name = new_name.clone();
    }
    Ok(format!("renamed geometry #{asset_id} '{old_name}' -> '{new_name}'"))
}

pub(super) fn duplicate_geometry(p: &mut Project, a: &Json) -> Result<String, String> {
    let src_id = find_geometry_arg(p, a, "asset")?;
    let mut clone = p.geometry(src_id).cloned().ok_or_else(|| asset_missing(p, src_id))?;
    let src_name = clone.name.clone();
    let base_name = s_arg(a, "name")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("{src_name} Copy"));
    clone.name = p.unique_geometry_name(&base_name);
    let new_id = p.add_geometry(clone);
    let stored = p.geometry(new_id).ok_or("geometry not created")?;
    Ok(format!(
        "duplicated geometry #{src_id} '{src_name}' -> asset_id={new_id} '{}' ({}, {} feature(s))",
        stored.name,
        dim_label(stored.dim),
        stored.features.len()
    ))
}

pub(super) fn add_geometry_feature(p: &mut Project, a: &Json) -> Result<String, String> {
    let asset_id = find_geometry_arg(p, a, "asset")?;
    let mut asset = p.geometry(asset_id).cloned().ok_or_else(|| asset_missing(p, asset_id))?;
    let action = s_arg(a, "action").unwrap_or("append");
    let msg = match norm(action).as_str() {
        "remove" | "delete" => {
            let fid = u_arg(a, "feature_id")?.ok_or("'feature_id' is required for action='remove'")? as u32;
            let before = asset.features.len();
            asset.features.retain(|f| f.id != fid);
            if asset.features.len() == before {
                let ids: Vec<String> = asset.features.iter().map(|f| format!("#{}", f.id)).collect();
                return Err(format!(
                    "geometry #{asset_id} has no feature #{fid}; features: {}",
                    if ids.is_empty() { "(none)".into() } else { ids.join(", ") }
                ));
            }
            format!("removed feature #{fid} from geometry #{asset_id} '{}'", asset.name)
        }
        "update" => {
            let fid = u_arg(a, "feature_id")?.ok_or("'feature_id' is required for action='update'")? as u32;
            let dim = asset.dim;
            let idx = asset
                .features
                .iter()
                .position(|f| f.id == fid)
                .ok_or_else(|| format!("geometry #{asset_id} has no feature #{fid}"))?;
            let mut f = asset.features[idx].clone();
            if let Some(sv) = arg(a, "shape") {
                let (shape, _) = parse_geom_op(Some(p), dim, sv)?;
                f.shape = shape;
            } else if !f.shape.allowed_in(dim) {
                return Err(format!("feature #{fid} shape is not supported in a {} GeometryAsset", dim_label(dim)));
            }
            if let Some(op_s) = s_arg(a, "op") {
                f.op = parse_bool_op(op_s)?;
            }
            if let Some(nm) = s_arg(a, "name") {
                f.name = nm.to_string();
            }
            if let Some(en) = b_arg(a, "enabled")? {
                f.enabled = en;
            }
            if let Some(rg) = s_arg(a, "region") {
                let t = rg.trim();
                f.region = (!t.is_empty()).then(|| t.to_string());
                if let Some(ref rn) = f.region
                    && !asset.regions.iter().any(|r| &r.name == rn)
                {
                    asset.regions.push(RegionTag { name: rn.clone(), ..Default::default() });
                }
            }
            asset.features[idx] = f;
            format!("updated feature #{fid} on geometry #{asset_id} '{}'", asset.name)
        }
        "append" | "add" => {
            let sv = arg(a, "shape").ok_or("'shape' is required for action='append'")?;
            let (shape, def_op) = parse_geom_op(Some(p), asset.dim, sv)?;
            let op = match s_arg(a, "op") {
                Some(s) => parse_bool_op(s)?,
                None => def_op,
            };
            let fid = match u_arg(a, "feature_id")? {
                Some(id) if id > 0 && !asset.features.iter().any(|f| f.id == id as u32) => {
                    let id = id as u32;
                    asset.next_feature_id = asset.next_feature_id.max(id.saturating_add(1));
                    id
                }
                Some(id) => return Err(format!("feature_id #{id} is invalid or already in use")),
                None => asset.alloc_feature_id(),
            };
            let name = s_arg(a, "name").unwrap_or("").to_string();
            let enabled = b_arg(a, "enabled")?.unwrap_or(true);
            let region = s_arg(a, "region").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
            if let Some(ref rn) = region
                && !asset.regions.iter().any(|r| &r.name == rn)
            {
                asset.regions.push(RegionTag { name: rn.clone(), ..Default::default() });
            }
            let op_name = op.name();
            asset.features.push(GeomFeature { id: fid, name, enabled, op, region, shape });
            format!("added feature #{fid} ({op_name}) to geometry #{asset_id} '{}'", asset.name)
        }
        other => return Err(format!("unknown action '{other}'; use append, update, or remove")),
    };

    if let Some(slot) = p.geometry_mut(asset_id) {
        *slot = asset;
    }
    let preview = p.geometry(asset_id).map(|g| preview_text(g, p)).unwrap_or_default();
    Ok(format!("{msg} ({} feature(s)); {preview}", p.geometry(asset_id).map(|g| g.features.len()).unwrap_or(0)))
}

fn nearest_boundary_node(mesh: &Mesh, pt: [f64; 3]) -> Option<u32> {
    let mut candidates: Vec<u32> =
        mesh.boundary.iter().enumerate().filter_map(|(i, &is_b)| is_b.then_some(i as u32)).collect();
    if candidates.is_empty() {
        let mut seen = BTreeSet::new();
        for f in mesh.region_boundary_facets() {
            for &ni in &f.nodes {
                if seen.insert(ni) {
                    candidates.push(ni);
                }
            }
        }
    }
    if candidates.is_empty() {
        candidates.extend(0..mesh.nodes.len() as u32);
    }
    candidates
        .into_iter()
        .filter_map(|ni| {
            let p = mesh.nodes.get(ni as usize)?;
            let dx = p[0] - pt[0];
            let dy = p[1] - pt[1];
            let dz = p[2] - pt[2];
            Some((dx * dx + dy * dy + dz * dz, ni))
        })
        .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)))
        .map(|(_, ni)| ni)
}

pub(super) fn define_geometry_interface(p: &mut Project, a: &Json) -> Result<String, String> {
    let asset_id = find_geometry_arg(p, a, "asset")?;
    let name = s_arg(a, "name").unwrap_or("").trim().to_string();
    if name.is_empty() {
        return Err("'name' must not be empty".into());
    }
    let mut asset = p.geometry(asset_id).cloned().ok_or_else(|| asset_missing(p, asset_id))?;
    if b_arg(a, "remove")?.unwrap_or(false) {
        let before = asset.interfaces.len();
        asset.interfaces.retain(|i| i.name != name);
        if asset.interfaces.len() == before {
            return Err(format!("geometry #{asset_id} has no interface '{name}'"));
        }
        asset.node_overrides.retain(|o| o.interface_name != name);
        if let Some(slot) = p.geometry_mut(asset_id) {
            *slot = asset;
        }
        let pruned = prune_dangling_geom_connections(p);
        let pruned_note = if pruned > 0 { format!("; removed {pruned} dangling connection(s)") } else { String::new() };
        return Ok(format!(
            "removed interface '{name}' from geometry #{asset_id} and synchronized model connections{pruned_note}"
        ));
    }

    let existing = asset.interfaces.iter().position(|i| i.name == name);
    let default_ek = match asset.dim {
        GeomDim::D1 => GeomEntityKind::Point,
        GeomDim::D2 => GeomEntityKind::Line,
        GeomDim::D3 => GeomEntityKind::Face,
    };
    let entity_kind = match s_arg(a, "entity_kind") {
        Some(s) => parse_entity_kind(s)?,
        None => existing.map(|i| asset.interfaces[i].entity_kind).unwrap_or(default_ek),
    };
    let mut selectors = match arg(a, "selectors") {
        Some(v) => {
            let arr = v.as_array().ok_or("'selectors' must be an array of selector objects")?;
            arr.iter().map(parse_selector).collect::<Result<Vec<_>, _>>()?
        }
        None => Vec::new(),
    };
    if let Some(sel_v) = arg(a, "selector") {
        selectors.push(parse_selector(sel_v)?);
    }
    if selectors.is_empty() {
        if let Some(idx) = existing {
            selectors = asset.interfaces[idx].selectors.clone();
        } else if arg(a, "add_nodes").is_none() && arg(a, "add_points").is_none() {
            return Err("give 'selectors' (or 'selector') for a new interface".into());
        }
    }
    let surface_only = match b_arg(a, "surface_only")? {
        Some(b) => b,
        None => existing.map(|i| asset.interfaces[i].surface_only).unwrap_or(entity_kind != GeomEntityKind::Volume),
    };
    let frame_axis = match arg(a, "frame_axis") {
        Some(v) => Some(f64_v3(v, "frame_axis")?),
        None => existing.and_then(|i| asset.interfaces[i].frame_axis),
    };
    let default_domain = match s_arg(a, "domain") {
        Some(s) => Some(parse_domain(s)?),
        None => existing.and_then(|i| asset.interfaces[i].default_domain),
    };
    let iface =
        GeomInterfaceDef { name: name.clone(), entity_kind, selectors, surface_only, frame_axis, default_domain };
    let sel_count = iface.selectors.len();
    if let Some(idx) = existing {
        asset.interfaces[idx] = iface;
    } else {
        asset.interfaces.push(iface);
    }

    let parse_ids = |key: &str| -> Result<Option<Vec<u32>>, String> {
        match arg(a, key) {
            None => Ok(None),
            Some(v) => {
                let arr = v.as_array().ok_or_else(|| format!("'{key}' must be an array of node integers"))?;
                let ids = arr
                    .iter()
                    .map(|x| {
                        params::num_of(x)
                            .filter(|n| *n >= 0.0 && n.fract() == 0.0)
                            .map(|n| n as u32)
                            .ok_or_else(|| format!("'{key}' entries must be non-negative integers"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Some(ids))
            }
        }
    };
    let parse_pts = |key: &str| -> Result<Option<Vec<[f64; 3]>>, String> {
        match arg(a, key) {
            None => Ok(None),
            Some(v) => {
                let arr = v.as_array().ok_or_else(|| format!("'{key}' must be an array of [x, y, z] m points"))?;
                let pts = arr.iter().map(|p| f64_v3(p, key)).collect::<Result<Vec<_>, _>>()?;
                Ok(Some(pts))
            }
        }
    };
    let add_ids = parse_ids("add_nodes")?;
    let rem_ids = parse_ids("remove_nodes")?;
    let add_pts = parse_pts("add_points")?;
    let rem_pts = parse_pts("remove_points")?;
    let mut ov_note = String::new();
    if add_ids.is_some() || rem_ids.is_some() || add_pts.is_some() || rem_pts.is_some() {
        let prev_ov = asset.node_overrides.iter().find(|o| o.interface_name == name).cloned();
        let mut add_nodes =
            add_ids.unwrap_or_else(|| prev_ov.as_ref().map(|o| o.add_nodes.clone()).unwrap_or_default());
        let mut remove_nodes =
            rem_ids.unwrap_or_else(|| prev_ov.as_ref().map(|o| o.remove_nodes.clone()).unwrap_or_default());
        let env = case_env(&p.cases, 0);
        let mesh_opt = mesh_asset_ready_with_assets(&asset, &env, Some(&p.geometries)).or_else(|| {
            if asset.effective_mesh_spec().enabled {
                mesh_asset_with_assets(&asset, &env, Some(&p.geometries), None).ok()
            } else {
                None
            }
        });
        if add_pts.as_ref().is_some_and(|v| !v.is_empty()) || rem_pts.as_ref().is_some_and(|v| !v.is_empty()) {
            let mesh = mesh_opt.as_ref().ok_or_else(|| {
                format!("cannot snap 'add_points'/'remove_points': geometry #{asset_id} '{}' has no mesh (enable meshing or call mesh_geometry first)", asset.name)
            })?;
            if let Some(pts) = add_pts {
                for pt in pts {
                    let nid = nearest_boundary_node(mesh, pt).ok_or("mesh has no nodes to snap 'add_points'")?;
                    if !add_nodes.contains(&nid) {
                        add_nodes.push(nid);
                    }
                }
            }
            if let Some(pts) = rem_pts {
                for pt in pts {
                    let nid = nearest_boundary_node(mesh, pt).ok_or("mesh has no nodes to snap 'remove_points'")?;
                    if !remove_nodes.contains(&nid) {
                        remove_nodes.push(nid);
                    }
                }
            }
        }
        if let Some(ref mesh) = mesh_opt {
            for &nid in add_nodes.iter().chain(&remove_nodes) {
                if (nid as usize) >= mesh.nodes.len() {
                    return Err(format!(
                        "node #{nid} is out of range (mesh has {} nodes; inspect valid IDs with get_geometry include_nodes=true)",
                        mesh.nodes.len()
                    ));
                }
            }
        }
        let ov = match mesh_opt {
            Some(ref mesh) => record_node_override(mesh, &name, add_nodes, remove_nodes),
            None => NodeOverride { interface_name: name.clone(), add_nodes, remove_nodes, ..Default::default() },
        };
        ov_note = format!(", override (+{} / -{} nodes)", ov.add_nodes.len(), ov.remove_nodes.len());
        asset.node_overrides.retain(|o| o.interface_name != name);
        if !ov.add_nodes.is_empty() || !ov.remove_nodes.is_empty() {
            asset.node_overrides.push(ov);
        }
    }

    if let Some(slot) = p.geometry_mut(asset_id) {
        *slot = asset;
    }
    let pruned = prune_dangling_geom_connections(p);
    let pruned_note = if pruned > 0 { format!("; removed {pruned} dangling connection(s)") } else { String::new() };

    let env = case_env(&p.cases, 0);
    let resolved_note = if let Some(stored) = p.geometry(asset_id)
        && let Some(mesh) = mesh_asset_ready_with_assets(stored, &env, Some(&p.geometries))
        && let Ok(res) = resolve_interfaces(&mesh, stored, None)
        && let Some(r) = res.into_iter().find(|r| r.name == name)
    {
        format!("; resolved on cached mesh: {} node(s), {} facet(s)", r.nodes.len(), r.facets.len())
    } else {
        String::new()
    };
    Ok(format!(
        "{} interface '{name}' ({entity_kind:?}, {sel_count} selector(s){ov_note}) on geometry #{asset_id} and synchronized components{pruned_note}{resolved_note}",
        if existing.is_some() { "updated" } else { "added" }
    ))
}

fn comp_choice(comp: &Component, key: &str) -> String {
    if let Some(v) = comp.params.get(key) {
        match v {
            Value::Choice(s) | Value::Text(s) => return s.clone(),
            _ => {}
        }
    }
    if let Some(def) = library::def(&comp.kind)
        && let Some(pd) = def.param(key)
    {
        match &pd.default {
            Value::Choice(s) | Value::Text(s) => return s.clone(),
            _ => {}
        }
    }
    String::new()
}

fn bound_fe_shapes(p: &Project, asset_id: u32) -> Vec<(u32, String, String, ElemShape)> {
    let mut out = Vec::new();
    let mut scan = |comps: &[Component]| {
        for c in comps {
            if c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id)
                && matches!(c.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid")
            {
                let label = comp_choice(c, "element");
                if let Some(info) = elem_info(&label) {
                    let mut sh = info.shape;
                    if c.kind == "fe_solid" {
                        let physics = comp_choice(c, "physics");
                        let mp = matches!(
                            physics.as_str(),
                            "Thermal (multiphysics)"
                                | "Thermo-elastic (multiphysics)"
                                | "Hyperelastic Neo-Hookean (multiphysics)"
                                | "Hyperelastic Mooney-Rivlin (multiphysics)"
                                | "Hyperelastic Ogden (multiphysics)"
                                | "Elastoplastic J2 (multiphysics)"
                        );
                        if physics.starts_with("Scalar field") {
                            sh = ElemShape::Tet4;
                        } else if mp {
                            sh = sh.linear();
                        }
                    }
                    out.push((c.id, c.name.clone(), label, sh));
                }
            }
        }
    };
    scan(&p.components);
    for f in &p.nav {
        scan(&f.components);
    }
    let open: BTreeSet<&str> = p.nav.iter().map(|f| f.def.as_str()).collect();
    for sub in &p.subs {
        if !open.contains(sub.name.as_str()) {
            scan(&sub.components);
        }
    }
    out
}

enum MeshPrep {
    Disabled(String),
    Ready {
        asset_id: u32,
        asset_name: String,
        stored: GeometryAsset,
        spec: MeshSpec,
        env: BTreeMap<String, (f64, String)>,
        all_assets: Vec<GeometryAsset>,
        shape_note: String,
    },
}

fn prepare_mesh_geometry(p: &mut Project, a: &Json) -> Result<MeshPrep, String> {
    let asset_id = find_geometry_arg(p, a, "asset")?;
    let case_idx = u_arg(a, "case")?.unwrap_or(0);
    if case_idx >= p.cases.cases.len() {
        return Err(format!("no case {case_idx} (cases 0..{})", p.cases.cases.len().saturating_sub(1)));
    }
    let mut asset = p.geometry(asset_id).cloned().ok_or_else(|| asset_missing(p, asset_id))?;
    let fe_shapes = bound_fe_shapes(p, asset_id);
    let explicit_shape = s_arg(a, "shape").map(|s| parse_elem_shape(s, asset.dim)).transpose()?;

    let mut spec = asset.effective_mesh_spec();
    let mut shape_note = String::new();
    if let Some(sh) = explicit_shape {
        if let Some((cid, cname, label, comp_sh)) = fe_shapes.iter().find(|(_, _, _, cs)| *cs != sh) {
            return Err(format!(
                "requested shape {:?} disagrees with bound FE component #{} '{}' element '{}' ({:?}); omit 'shape' to use the component's element shape or update the component's 'element' attribute with set_params",
                sh, cid, cname, label, comp_sh
            ));
        }
        spec.shape = sh;
    } else if let Some((_, _, _, first_sh)) = fe_shapes.first() {
        spec.shape = *first_sh;
        if fe_shapes.iter().any(|(_, _, _, s)| s != first_sh) {
            let desc: Vec<String> = fe_shapes.iter().map(|(id, nm, _, s)| format!("#{id} '{nm}'={s:?}")).collect();
            shape_note = format!(
                "; warning: bound FE components use differing element shapes ({}), using {:?}",
                desc.join(", "),
                first_sh
            );
        }
    }

    if let Some(en) = b_arg(a, "enabled")? {
        spec.enabled = en;
    }
    let explicit_preset = s_arg(a, "preset");
    if let Some(pr) = explicit_preset {
        if norm(pr) == "custom" {
            spec.preset = None;
        } else if let Some(level) = MeshPreset::from_str_opt(pr) {
            spec.preset = Some(level);
        } else {
            return Err(format!("unknown preset '{pr}'; use very_coarse, coarse, medium, fine, very_fine, or custom"));
        }
    }
    let mut custom_sizing = false;
    if let Some(sz) = f_arg(a, "size")? {
        if !sz.is_finite() || sz <= 0.0 {
            return Err("'size' must be positive".into());
        }
        spec.size = sz;
        custom_sizing = true;
    }
    if let Some(msz) = f_arg(a, "min_size")? {
        if !msz.is_finite() || msz <= 0.0 {
            return Err("'min_size' must be positive".into());
        }
        spec.min_size = msz;
        custom_sizing = true;
    }
    if let Some(gr) = f_arg(a, "growth")? {
        if gr < 1.0 {
            return Err("'growth' must be at least 1.0".into());
        }
        spec.growth = gr;
        custom_sizing = true;
    }
    if custom_sizing {
        if explicit_preset.is_some_and(|p| norm(p) != "custom") {
            return Err("cannot combine 'preset' with explicit 'size'/'min_size'/'growth'; omit 'preset' or set preset=\"custom\"".into());
        }
        spec.preset = None;
    }
    if let Some(ar) = b_arg(a, "auto_refine")? {
        spec.auto_refine = ar;
    }
    if let Some(ca) = f_arg(a, "crease_angle")? {
        spec.crease_angle = ca.clamp(0.0, 180.0);
    }
    if let Some(v) = a.get("ext") {
        spec.ext = serde_json::from_value(v.clone()).map_err(|e| format!("invalid 'ext' mesh options: {e}"))?;
    }
    let env = case_env(&p.cases, case_idx);
    if spec.preset.is_some()
        && let Ok(outcome) = eval_asset_cached(&asset, &env, Some(&p.geometries))
    {
        let eff = resolve_mesh_params(asset.dim, &outcome, &spec);
        spec.size = eff.size;
        spec.min_size = eff.min_size;
        spec.growth = eff.growth;
    }
    asset.mesh_spec = Some(spec.clone());
    let asset_name = asset.name.clone();
    if let Some(slot) = p.geometry_mut(asset_id) {
        *slot = asset;
    }
    if !spec.enabled {
        return Ok(MeshPrep::Disabled(format!(
            "geometry #{asset_id}: meshing disabled ({:?}, size={} m){shape_note}",
            spec.shape,
            fmt_num(spec.size)
        )));
    }
    let stored = p.geometry(asset_id).ok_or("geometry missing")?.clone();
    let all_assets = p.geometries.clone();
    Ok(MeshPrep::Ready { asset_id, asset_name, stored, spec, env, all_assets, shape_note })
}

fn format_mesh_output(
    stored: &GeometryAsset,
    spec: &MeshSpec,
    mesh: &Mesh,
    qual: &MeshQuality,
    resolved: Vec<ResolvedInterface>,
    shape_note: &str,
) -> String {
    let dih_str = if stored.dim == GeomDim::D3 {
        format!(", min_dihedral={}°", fmt_num(qual.min_dihedral_deg))
    } else {
        String::new()
    };
    let preset_str = match spec.preset {
        Some(pr) => format!(", preset={}", pr.label()),
        None => String::new(),
    };
    let mut s = format!(
        "meshed geometry #{} '{}' ({:?}{preset_str}, size={} m, min_size={} m, growth={}): {} nodes, {} elements; quality: min_jacobian={}, mean_jacobian={}{}{shape_note}",
        stored.id,
        stored.name,
        mesh.shape,
        fmt_num(spec.size),
        fmt_num(spec.min_size),
        fmt_num(spec.growth),
        qual.n_nodes,
        qual.n_elems,
        fmt_num(qual.min_jacobian),
        fmt_num(qual.mean_jacobian),
        dih_str,
    );
    if !qual.warnings.is_empty() {
        s += &format!("\n  quality warnings: {}", qual.warnings.join("; "));
    }
    for l in crate::fe::quality::mesh_report(mesh).log_lines() {
        s += "\n  ";
        s += &l;
    }
    for w in mesh.warnings.iter().filter(|w| {
        w.starts_with("sizing:")
            || w.starts_with("inflation:")
            || w.starts_with("periodic")
            || w.starts_with("virtual topology")
            || w.starts_with("mesh options:")
    }) {
        s += &format!("\n  {w}");
    }
    if !resolved.is_empty() {
        s += "\n  resolved interfaces:";
        for r in resolved {
            s += &format!("\n    {}: {} node(s), {} facet(s)", r.name, r.nodes.len(), r.facets.len());
            if !r.unmapped_overrides.is_empty() {
                s += &format!(" [unmapped overrides: {}]", r.unmapped_overrides.join("; "));
            }
        }
    }
    s
}

pub(super) fn mesh_geometry(acc: &dyn Access, a: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let timeout = f_arg(a, "timeout_s")?.unwrap_or(60.0);
    if !timeout.is_finite() || timeout <= 0.0 {
        return Err("'timeout_s' must be positive".into());
    }
    let prep_slot = Arc::new(Mutex::new(None));
    let prep_out = prep_slot.clone();
    let a_clone = a.clone();
    acc.edit(
        "mesh_geometry",
        Box::new(move |c| {
            let prep = prepare_mesh_geometry(c.project, &a_clone)?;
            c.touched = true;
            *prep_out.lock().unwrap_or_else(|e| e.into_inner()) = Some(prep);
            Ok(Json::Null)
        }),
    )?;
    let prep = prep_slot.lock().unwrap_or_else(|e| e.into_inner()).take().ok_or("mesh_geometry: missing prep state")?;
    let MeshPrep::Ready { asset_id, asset_name, stored, spec, env, all_assets, shape_note } = prep else {
        return match prep {
            MeshPrep::Disabled(msg) => Ok(msg),
            MeshPrep::Ready { .. } => unreachable!(),
        };
    };

    let (tx, rx) = std::sync::mpsc::channel();
    let job_cancel = Arc::new(AtomicBool::new(cancel.load(Ordering::Relaxed)));
    let jc = job_cancel.clone();
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(move || {
            let res = (|| -> Result<String, String> {
                let mesh = mesh_asset_with_assets(&stored, &env, Some(&all_assets), Some(&jc))?;
                let qual = compute_mesh_quality(&mesh);
                let preview = eval_preview(&stored, &env, Some(&all_assets)).ok();
                let resolved = resolve_interfaces(&mesh, &stored, preview.as_ref())?;
                Ok(format_mesh_output(&stored, &spec, &mesh, &qual, resolved, &shape_note))
            })();
            let _ = tx.send(res);
        })
        .map_err(|e| e.to_string())?;
    let t0 = std::time::Instant::now();
    let mut timed_out = false;
    loop {
        match rx.recv_timeout(std::time::Duration::from_millis(50)) {
            Ok(res) => {
                if timed_out && res.as_ref().is_err_and(|e| e == crate::fe::CANCELLED) {
                    return Err(format!(
                        "meshing geometry #{asset_id} '{asset_name}' timed out after {} s",
                        fmt_num(timeout)
                    ));
                }
                return res;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if cancel.load(Ordering::Relaxed) {
                    job_cancel.store(true, Ordering::Relaxed);
                } else if !timed_out && t0.elapsed().as_secs_f64() > timeout {
                    timed_out = true;
                    job_cancel.store(true, Ordering::Relaxed);
                }
                if timed_out && t0.elapsed().as_secs_f64() > timeout + 0.5 {
                    return Err(format!(
                        "meshing geometry #{asset_id} '{asset_name}' timed out after {} s",
                        fmt_num(timeout)
                    ));
                }
            }
            Err(_) => {
                return Err(format!("meshing geometry #{asset_id} '{asset_name}' worker terminated unexpectedly"));
            }
        }
    }
}

pub(super) fn bind_component_geometry(p: &mut Project, a: &Json) -> Result<String, String> {
    let comp_id = find_arg(p, a, "component")?;
    let asset_id = find_geometry_arg(p, a, "asset")?;
    let comp = p.comp(comp_id).cloned().ok_or("no such component")?;
    let asset = p.geometry(asset_id).cloned().ok_or_else(|| asset_missing(p, asset_id))?;

    let Some(allowed_dims) = allowed_geom_dims(&comp) else {
        return Err(format!(
            "component #{} '{}' [{}] does not support geometry asset binding",
            comp.id, comp.name, comp.kind
        ));
    };
    if !allowed_dims.contains(&asset.dim) {
        let allowed_str: Vec<&str> = allowed_dims.iter().map(|d| dim_label(*d)).collect();
        return Err(format!(
            "geometry #{} '{}' is {}, incompatible with component #{} '{}' [{}] (allowed: {})",
            asset.id,
            asset.name,
            dim_label(asset.dim),
            comp.id,
            comp.name,
            comp.kind,
            allowed_str.join(" or ")
        ));
    }

    let region = s_arg(a, "region").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    if let Some(ref reg) = region {
        let regs = asset.effective_regions();
        if !regs.iter().any(|(_, rn)| rn == reg) {
            let valid: Vec<&str> = regs.iter().map(|(_, n)| n.as_str()).collect();
            return Err(format!(
                "geometry #{} '{}' has no region '{reg}'; valid regions: {}",
                asset.id,
                asset.name,
                valid.join(", ")
            ));
        }
    }

    let profile = s_arg(a, "profile").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    if let Some(ref prof) = profile {
        let has_feat_or_iface = asset.features.iter().any(|f| {
            f.enabled
                && f.name == *prof
                && matches!(&f.shape, GeomOp::Sketch { closed: false, .. } | GeomOp::Polyline { closed: false, .. })
        }) || asset.interfaces.iter().any(|i| i.name == *prof);
        let preview_profiles = eval_preview(&asset, &case_env(&p.cases, 0), Some(&p.geometries))
            .map(|pm| pm.open_profiles)
            .unwrap_or_default();
        if !has_feat_or_iface && !preview_profiles.contains_key(prof) {
            let mut valid: BTreeSet<String> = preview_profiles.keys().cloned().collect();
            for f in &asset.features {
                if f.enabled
                    && !f.name.trim().is_empty()
                    && matches!(&f.shape, GeomOp::Sketch { closed: false, .. } | GeomOp::Polyline { closed: false, .. })
                {
                    valid.insert(f.name.clone());
                }
            }
            for i in &asset.interfaces {
                valid.insert(i.name.clone());
            }
            let valid_str =
                if valid.is_empty() { "(none)".into() } else { valid.into_iter().collect::<Vec<_>>().join(", ") };
            return Err(format!(
                "geometry #{} '{}' has no open profile '{prof}'; valid profiles: {valid_str}",
                asset.id, asset.name
            ));
        }
    }

    p.bind_geometry(comp_id, asset_id, region.clone(), profile.clone());
    let pruned = prune_dangling_geom_connections(p);
    let pruned_note = if pruned > 0 { format!("; removed {pruned} dangling connection(s)") } else { String::new() };
    let asset_info = format!("'{}' ({})", asset.name, dim_label(asset.dim));
    let scope = match (&region, &profile) {
        (Some(r), Some(pr)) => format!(" (region='{r}', profile='{pr}')"),
        (Some(r), None) => format!(" (region='{r}')"),
        (None, Some(pr)) => format!(" (profile='{pr}')"),
        (None, None) => String::new(),
    };
    Ok(format!(
        "bound #{} '{}' to geometry #{asset_id} {asset_info}{scope}; interfaces: {}{pruned_note}",
        comp_id,
        name_of(p, comp_id),
        interfaces_str(&p.interfaces(comp_id))
    ))
}

// =========================================================================
// B-rep PreviewMesh Topology Extraction & Spatial Querying
// =========================================================================

#[derive(Clone, Debug)]
pub(super) struct FaceTopologySummary {
    pub face_id: u32,
    pub surface_kind: &'static str,
    pub tri_count: usize,
    pub area_m2: f64,
    pub centroid: [f64; 3],
    pub normal: [f64; 3],
    pub axis: Option<[f64; 3]>,
    pub radius_m: Option<f64>,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
}

#[derive(Clone, Debug)]
pub(super) struct EdgeTopologySummary {
    pub edge_id: u32,
    pub seg_count: usize,
    pub length_m: f64,
    pub start: [f64; 3],
    pub end: [f64; 3],
    pub centroid: [f64; 3],
    pub direction: [f64; 3],
    pub is_linear: bool,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
}

#[inline]
fn v3_norm(a: [f64; 3]) -> [f64; 3] {
    let l = v3_len(a);
    if l > 1e-15 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 0.0, 1.0] }
}

/// Jacobi eigensolver for a 3x3 symmetric matrix; returns `(eigenvalues, eigenvectors)` sorted ascending by eigenvalue.
fn sym_eig3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = a[0][1].abs();
        for (i, j) in [(0, 2), (1, 2)] {
            if a[i][j].abs() > max_off {
                max_off = a[i][j].abs();
                p = i;
                q = j;
            }
        }
        if max_off < 1e-15 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t =
            if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) } else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }
    let mut pairs = [
        (a[0][0], [v[0][0], v[1][0], v[2][0]]),
        (a[1][1], [v[0][1], v[1][1], v[2][1]]),
        (a[2][2], [v[0][2], v[1][2], v[2][2]]),
    ];
    pairs.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
    ([pairs[0].0, pairs[1].0, pairs[2].0], [v3_norm(pairs[0].1), v3_norm(pairs[1].1), v3_norm(pairs[2].1)])
}

fn ortho_pair(axis: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_v = if axis[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u = v3_norm(v3_cross(axis, ref_v));
    let v = v3_norm(v3_cross(axis, u));
    (u, v)
}

/// Checks whether face vertices projected perpendicular to `axis` lie on a consistent circle, returning estimated radius [m].
fn fit_cylinder_radius(verts: &[[f64; 3]], axis: [f64; 3]) -> Option<f64> {
    if verts.len() < 4 {
        return None;
    }
    let (bu, bv) = ortho_pair(axis);
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(verts.len());
    let mut mu = 0.0;
    let mut mv = 0.0;
    for &p in verts {
        let u = v3_dot(p, bu);
        let v = v3_dot(p, bv);
        pts.push([u, v]);
        mu += u;
        mv += v;
    }
    let n = pts.len() as f64;
    mu /= n;
    mv /= n;

    let (mut suu, mut suv, mut svv) = (0.0, 0.0, 0.0);
    let (mut suuu, mut svvv, mut suvv, mut suuv) = (0.0, 0.0, 0.0, 0.0);
    for &[u, v] in &pts {
        let x = u - mu;
        let y = v - mv;
        let x2 = x * x;
        let y2 = y * y;
        suu += x2;
        suv += x * y;
        svv += y2;
        suuu += x2 * x;
        svvv += y2 * y;
        suvv += x * y2;
        suuv += x2 * y;
    }
    let det = suu * svv - suv * suv;
    let trace = suu + svv;
    if trace <= 1e-18 || det.abs() <= 1e-12 * trace * trace {
        return None;
    }
    let rhs_u = 0.5 * (suuu + suvv);
    let rhs_v = 0.5 * (svvv + suuv);
    let du = (rhs_u * svv - rhs_v * suv) / det;
    let dv = (suu * rhs_v - suv * rhs_u) / det;
    let cu = mu + du;
    let cv = mv + dv;
    let r = (du * du + dv * dv + trace / n).max(0.0).sqrt();
    if !r.is_finite() || r < 1e-7 {
        return None;
    }
    let mut max_rel_err = 0.0_f64;
    for &[u, v] in &pts {
        let ri = ((u - cu).powi(2) + (v - cv).powi(2)).sqrt();
        max_rel_err = max_rel_err.max((ri - r).abs() / r);
    }
    if max_rel_err <= 0.08 { Some(r) } else { None }
}

fn point_to_segment_dist(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = v3_sub(b, a);
    let denom = v3_dot(ab, ab);
    if denom <= 1e-24 {
        return v3_len(v3_sub(p, a));
    }
    let t = (v3_dot(v3_sub(p, a), ab) / denom).clamp(0.0, 1.0);
    let q = [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]];
    v3_len(v3_sub(p, q))
}

fn point_to_triangle_dist(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = v3_sub(b, a);
    let ac = v3_sub(c, a);
    let ap = v3_sub(p, a);
    let d1 = v3_dot(ab, ap);
    let d2 = v3_dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return v3_len(ap);
    }
    let bp = v3_sub(p, b);
    let d3 = v3_dot(ab, bp);
    let d4 = v3_dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return v3_len(bp);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
        return v3_len(v3_sub(p, q));
    }
    let cp = v3_sub(p, c);
    let d5 = v3_dot(ab, cp);
    let d6 = v3_dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return v3_len(cp);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
        return v3_len(v3_sub(p, q));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = v3_sub(c, b);
        let q = [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]];
        return v3_len(v3_sub(p, q));
    }
    let denom = 1.0 / (va + vb + vc).max(1e-30);
    let v = vb * denom;
    let w = vc * denom;
    let q = [a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w];
    v3_len(v3_sub(p, q))
}

/// Groups a [`PreviewMesh`]'s triangles by `face_ids` and feature segments by `edge_ids`,
/// computing surface classification (`planar` / `cylindrical` / `curved`), area/length,
/// centroids, outward normals, cylinder axes/radii, and bounding boxes.
pub(super) fn extract_preview_topology(prev: &PreviewMesh) -> (Vec<FaceTopologySummary>, Vec<EdgeTopologySummary>) {
    let mut face_tris: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (ti, _) in prev.tris.iter().enumerate() {
        let fid = prev.face_ids.get(ti).copied().unwrap_or(0);
        face_tris.entry(fid).or_default().push(ti);
    }

    let mut faces = Vec::with_capacity(face_tris.len());
    for (fid, tri_indices) in face_tris {
        let mut area_sum = 0.0;
        let mut cent_num = [0.0; 3];
        let mut norm_num = [0.0; 3];
        let mut cov = [[0.0; 3]; 3];
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut tri_normals: Vec<[f64; 3]> = Vec::with_capacity(tri_indices.len());
        let mut unique_vids: BTreeSet<u32> = BTreeSet::new();

        for &ti in &tri_indices {
            let [ia, ib, ic] = prev.tris[ti];
            let (Some(&va), Some(&vb), Some(&vc)) =
                (prev.verts.get(ia as usize), prev.verts.get(ib as usize), prev.verts.get(ic as usize))
            else {
                continue;
            };
            unique_vids.insert(ia);
            unique_vids.insert(ib);
            unique_vids.insert(ic);
            for v in [va, vb, vc] {
                for k in 0..3 {
                    lo[k] = lo[k].min(v[k]);
                    hi[k] = hi[k].max(v[k]);
                }
            }
            let cr = v3_cross(v3_sub(vb, va), v3_sub(vc, va));
            let twice_area = v3_len(cr);
            let a = 0.5 * twice_area;
            if a <= 1e-18 {
                continue;
            }
            let n = [cr[0] / twice_area, cr[1] / twice_area, cr[2] / twice_area];
            let tc = [(va[0] + vb[0] + vc[0]) / 3.0, (va[1] + vb[1] + vc[1]) / 3.0, (va[2] + vb[2] + vc[2]) / 3.0];
            area_sum += a;
            for k in 0..3 {
                cent_num[k] += a * tc[k];
                norm_num[k] += a * n[k];
                for j in 0..3 {
                    cov[k][j] += a * n[k] * n[j];
                }
            }
            tri_normals.push(n);
        }

        if !lo[0].is_finite() {
            lo = [0.0; 3];
            hi = [0.0; 3];
        }
        let centroid = if area_sum > 1e-18 {
            [cent_num[0] / area_sum, cent_num[1] / area_sum, cent_num[2] / area_sum]
        } else {
            [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])]
        };
        let norm_mag = v3_len(norm_num);
        let mean_normal = if norm_mag > 1e-15 {
            [norm_num[0] / norm_mag, norm_num[1] / norm_mag, norm_num[2] / norm_mag]
        } else {
            tri_normals.first().copied().unwrap_or([0.0, 0.0, 1.0])
        };

        let diag = v3_len(v3_sub(hi, lo));
        let face_verts: Vec<[f64; 3]> =
            unique_vids.iter().filter_map(|&vi| prev.verts.get(vi as usize).copied()).collect();

        // Classify planar vs cylindrical vs curved.
        let is_planar = !tri_normals.is_empty()
            && norm_mag > 0.5 * area_sum
            && tri_normals.iter().all(|&n| v3_dot(n, mean_normal) >= 0.9990)
            && face_verts.iter().all(|&v| v3_dot(v3_sub(v, centroid), mean_normal).abs() <= 1e-3 * diag + 1e-6);

        let mut axis = None;
        let mut radius_m = None;
        let surface_kind = if is_planar {
            "planar"
        } else if tri_normals.len() >= 2 && area_sum > 1e-18 {
            let (evals, evecs) = sym_eig3(cov);
            let tr = evals[0] + evals[1] + evals[2];
            let cand_axis = evecs[0];
            let normals_perp_to_axis = tr > 1e-18
                && (evals[0].max(0.0) / tr) < 5e-3
                && tri_normals.iter().all(|&n| v3_dot(n, cand_axis).abs() < 0.05);
            if normals_perp_to_axis && let Some(r) = fit_cylinder_radius(&face_verts, cand_axis) {
                axis = Some(cand_axis);
                radius_m = Some(r);
                "cylindrical"
            } else {
                "curved"
            }
        } else {
            "curved"
        };

        faces.push(FaceTopologySummary {
            face_id: fid,
            surface_kind,
            tri_count: tri_indices.len(),
            area_m2: area_sum,
            centroid,
            normal: mean_normal,
            axis,
            radius_m,
            bbox_min: lo,
            bbox_max: hi,
        });
    }

    let mut edge_groups: BTreeMap<u32, Vec<([f64; 3], [f64; 3])>> = BTreeMap::new();
    for (si, &[ia, ib]) in prev.edge_segs.iter().enumerate() {
        let (Some(&pa), Some(&pb)) = (prev.edge_pts.get(ia as usize), prev.edge_pts.get(ib as usize)) else {
            continue;
        };
        let eid = prev.edge_ids.get(si).copied().unwrap_or(0);
        edge_groups.entry(eid).or_default().push((pa, pb));
    }

    let mut edges = Vec::with_capacity(edge_groups.len());
    for (eid, segs) in edge_groups {
        let mut length_sum = 0.0;
        let mut cent_num = [0.0; 3];
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let start = segs.first().map(|s| s.0).unwrap_or([0.0; 3]);
        let end = segs.last().map(|s| s.1).unwrap_or([0.0; 3]);
        let mut first_dir: Option<[f64; 3]> = None;
        let mut all_collinear = true;

        for &(pa, pb) in &segs {
            for p in [pa, pb] {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            let d = v3_sub(pb, pa);
            let l = v3_len(d);
            if l <= 1e-15 {
                continue;
            }
            let u = [d[0] / l, d[1] / l, d[2] / l];
            if let Some(fd) = first_dir {
                if v3_dot(u, fd).abs() < 0.998 {
                    all_collinear = false;
                }
            } else {
                first_dir = Some(u);
            }
            length_sum += l;
            for k in 0..3 {
                cent_num[k] += l * 0.5 * (pa[k] + pb[k]);
            }
        }
        if !lo[0].is_finite() {
            lo = [0.0; 3];
            hi = [0.0; 3];
        }
        let centroid = if length_sum > 1e-15 {
            [cent_num[0] / length_sum, cent_num[1] / length_sum, cent_num[2] / length_sum]
        } else {
            start
        };
        let chord = v3_sub(end, start);
        let direction = if v3_len(chord) > 1e-12 { v3_norm(chord) } else { first_dir.unwrap_or([1.0, 0.0, 0.0]) };
        edges.push(EdgeTopologySummary {
            edge_id: eid,
            seg_count: segs.len(),
            length_m: length_sum,
            start,
            end,
            centroid,
            direction,
            is_linear: all_collinear && first_dir.is_some(),
            bbox_min: lo,
            bbox_max: hi,
        });
    }

    (faces, edges)
}

fn face_to_json(f: &FaceTopologySummary, dist_m: Option<f64>) -> Json {
    let mut o = Map::new();
    o.insert("face_id".into(), json!(f.face_id));
    o.insert("surface_kind".into(), json!(f.surface_kind));
    o.insert("tri_count".into(), json!(f.tri_count));
    o.insert("area_m2".into(), json!(f.area_m2));
    o.insert("centroid".into(), json!(f.centroid));
    o.insert("normal".into(), json!(f.normal));
    if let Some(ax) = f.axis {
        o.insert("axis".into(), json!(ax));
    }
    if let Some(r) = f.radius_m {
        o.insert("radius_m".into(), json!(r));
    }
    o.insert("bbox".into(), json!({"min": f.bbox_min, "max": f.bbox_max}));
    if let Some(d) = dist_m {
        o.insert("distance_m".into(), json!(d));
    }
    Json::Object(o)
}

fn edge_to_json(e: &EdgeTopologySummary, dist_m: Option<f64>) -> Json {
    let mut o = Map::new();
    o.insert("edge_id".into(), json!(e.edge_id));
    o.insert("is_linear".into(), json!(e.is_linear));
    o.insert("seg_count".into(), json!(e.seg_count));
    o.insert("length_m".into(), json!(e.length_m));
    o.insert("start".into(), json!(e.start));
    o.insert("end".into(), json!(e.end));
    o.insert("centroid".into(), json!(e.centroid));
    o.insert("direction".into(), json!(e.direction));
    o.insert("bbox".into(), json!({"min": e.bbox_min, "max": e.bbox_max}));
    if let Some(d) = dist_m {
        o.insert("distance_m".into(), json!(d));
    }
    Json::Object(o)
}

/// Inspects topological faces and edges of a [`GeometryAsset`]'s evaluated [`PreviewMesh`],
/// supporting spatial filter queries (`top_face`, `bottom_face`, `largest_planar_face`,
/// `coplanar_with`, `cylindrical_faces`, `edges_along_axis`, `nearest_face`, `nearest_edge`,
/// `normal_aligned_with`).
pub(super) fn inspect_geometry_topology(p: &Project, a: &Json) -> Result<String, String> {
    let asset_id = find_geometry_arg(p, a, "asset")?;
    let asset = p.geometry(asset_id).ok_or_else(|| asset_missing(p, asset_id))?;
    let case_idx = u_arg(a, "case")?.unwrap_or(0);
    if case_idx >= p.cases.cases.len() {
        return Err(format!("no case {case_idx} (cases 0..{})", p.cases.cases.len().saturating_sub(1)));
    }
    let env = case_env(&p.cases, case_idx);
    let prev = eval_preview(asset, &env, Some(&p.geometries))?;
    let (faces, edges) = extract_preview_topology(&prev);
    let bounds = preview_bounds(&prev).unwrap_or(([0.0; 3], [0.0; 3]));
    let kind = s_arg(a, "kind").unwrap_or("all");
    let limit = u_arg(a, "limit")?.unwrap_or(64).clamp(1, 256);
    let tol = f_arg(a, "tol")?.unwrap_or(1e-4).max(1e-9);
    let angle_tol_deg = f_arg(a, "angle_tol_deg")?.unwrap_or(5.0).clamp(0.01, 90.0);
    let cos_tol = angle_tol_deg.to_radians().cos();

    let axis_opt = match arg(a, "axis") {
        Some(v) => Some(v3_norm(f64_v3(v, "axis")?)),
        None => None,
    };
    let normal_opt = match arg(a, "normal") {
        Some(v) => Some(v3_norm(f64_v3(v, "normal")?)),
        None => None,
    };
    let point_opt = match arg(a, "point") {
        Some(v) => Some(f64_v3(v, "point")?),
        None => None,
    };

    match norm(kind).as_str() {
        "" | "all" => {
            let faces_j: Vec<Json> = faces.iter().take(limit).map(|f| face_to_json(f, None)).collect();
            let edges_j: Vec<Json> = edges.iter().take(limit).map(|e| edge_to_json(e, None)).collect();
            let out = json!({
                "asset_id": asset.id,
                "name": asset.name,
                "dim": dim_label(asset.dim),
                "kind": "all",
                "total_faces": faces.len(),
                "total_edges": edges.len(),
                "total_vertices": prev.vertices.len(),
                "bbox": {"min": bounds.0, "max": bounds.1},
                "faces": faces_j,
                "edges": edges_j,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "topface" | "top" | "bottomface" | "bottom" => {
            let is_top = norm(kind).starts_with("top");
            let ax = axis_opt.unwrap_or([0.0, 0.0, 1.0]);
            let sign = if is_top { 1.0 } else { -1.0 };
            let dir = [ax[0] * sign, ax[1] * sign, ax[2] * sign];
            let aligned: Vec<&FaceTopologySummary> = faces.iter().filter(|f| v3_dot(f.normal, dir) > 0.5).collect();
            let pool: Vec<&FaceTopologySummary> = if !aligned.is_empty() { aligned } else { faces.iter().collect() };
            let max_proj = pool.iter().map(|f| v3_dot(f.centroid, dir)).fold(f64::NEG_INFINITY, f64::max);
            let mut hits: Vec<&FaceTopologySummary> =
                pool.into_iter().filter(|f| (max_proj - v3_dot(f.centroid, dir)) <= tol).collect();
            hits.sort_by(|x, y| y.area_m2.partial_cmp(&x.area_m2).unwrap_or(std::cmp::Ordering::Equal));
            let faces_j: Vec<Json> = hits.into_iter().take(limit).map(|f| face_to_json(f, None)).collect();
            let out = json!({
                "asset_id": asset.id,
                "name": asset.name,
                "kind": if is_top { "top_face" } else { "bottom_face" },
                "axis": ax,
                "matches": faces_j.len(),
                "faces": faces_j,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "largestplanarface" | "largestplanar" => {
            let mut planar: Vec<&FaceTopologySummary> = faces.iter().filter(|f| f.surface_kind == "planar").collect();
            planar.sort_by(|x, y| y.area_m2.partial_cmp(&x.area_m2).unwrap_or(std::cmp::Ordering::Equal));
            let max_n = u_arg(a, "limit")?.unwrap_or(1).clamp(1, 256);
            let faces_j: Vec<Json> = planar.into_iter().take(max_n).map(|f| face_to_json(f, None)).collect();
            let out = json!({
                "asset_id": asset.id,
                "name": asset.name,
                "kind": "largest_planar_face",
                "matches": faces_j.len(),
                "faces": faces_j,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "coplanarwith" | "coplanar" => {
            let (pt, nrm) = if let Some(fid) = u_arg(a, "face_id")? {
                let f = faces
                    .iter()
                    .find(|x| x.face_id as usize == fid)
                    .ok_or_else(|| format!("face_id {fid} not found in geometry #{}", asset.id))?;
                (f.centroid, f.normal)
            } else {
                let pt = point_opt.ok_or("coplanar_with requires 'point' and 'normal' (or 'face_id')")?;
                let nrm = normal_opt.or(axis_opt).ok_or("coplanar_with requires 'normal' (or 'face_id')")?;
                (pt, nrm)
            };
            let allow_opp = b_arg(a, "allow_opposite")?.unwrap_or(true);
            let hits: Vec<Json> = faces
                .iter()
                .filter(|f| {
                    if f.surface_kind != "planar" {
                        return false;
                    }
                    let d = v3_dot(f.normal, nrm);
                    let ang_ok = if allow_opp { d.abs() >= cos_tol } else { d >= cos_tol };
                    let dist = v3_dot(v3_sub(f.centroid, pt), nrm).abs();
                    ang_ok && dist <= tol
                })
                .take(limit)
                .map(|f| face_to_json(f, Some(v3_dot(v3_sub(f.centroid, pt), nrm).abs())))
                .collect();
            let out = json!({
                "asset_id": asset.id,
                "name": asset.name,
                "kind": "coplanar_with",
                "point": pt,
                "normal": nrm,
                "tol_m": tol,
                "matches": hits.len(),
                "faces": hits,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "cylindricalfaces" | "cylindrical" | "cylinders" => {
            let min_r = f_arg(a, "min_radius_m")?;
            let max_r = f_arg(a, "max_radius_m")?;
            let hits: Vec<Json> = faces
                .iter()
                .filter(|f| {
                    if f.surface_kind != "cylindrical" {
                        return false;
                    }
                    if let (Some(ax_want), Some(ax_got)) = (axis_opt, f.axis)
                        && v3_dot(ax_got, ax_want).abs() < cos_tol
                    {
                        return false;
                    }
                    if let (Some(lo_r), Some(r)) = (min_r, f.radius_m)
                        && r < lo_r
                    {
                        return false;
                    }
                    if let (Some(hi_r), Some(r)) = (max_r, f.radius_m)
                        && r > hi_r
                    {
                        return false;
                    }
                    true
                })
                .take(limit)
                .map(|f| face_to_json(f, None))
                .collect();
            let out = json!({
                "asset_id": asset.id,
                "name": asset.name,
                "kind": "cylindrical_faces",
                "matches": hits.len(),
                "faces": hits,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "edgesalongaxis" | "edgesaxis" => {
            let ax = axis_opt.ok_or("edges_along_axis requires 'axis' [ax, ay, az]")?;
            let hits: Vec<Json> = edges
                .iter()
                .filter(|e| e.is_linear && v3_dot(e.direction, ax).abs() >= cos_tol)
                .take(limit)
                .map(|e| edge_to_json(e, None))
                .collect();
            let out = json!({
                "asset_id": asset.id,
                "name": asset.name,
                "kind": "edges_along_axis",
                "axis": ax,
                "matches": hits.len(),
                "edges": hits,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "nearestface" => {
            let pt = point_opt.ok_or("nearest_face requires 'point' [x, y, z] m")?;
            let mut face_dists: BTreeMap<u32, f64> = BTreeMap::new();
            for (ti, &[ia, ib, ic]) in prev.tris.iter().enumerate() {
                let (Some(&va), Some(&vb), Some(&vc)) =
                    (prev.verts.get(ia as usize), prev.verts.get(ib as usize), prev.verts.get(ic as usize))
                else {
                    continue;
                };
                let fid = prev.face_ids.get(ti).copied().unwrap_or(0);
                let d = point_to_triangle_dist(pt, va, vb, vc);
                let entry = face_dists.entry(fid).or_insert(f64::INFINITY);
                if d < *entry {
                    *entry = d;
                }
            }
            let mut ranked: Vec<(&FaceTopologySummary, f64)> = faces
                .iter()
                .map(|f| {
                    let d = face_dists.get(&f.face_id).copied().unwrap_or_else(|| v3_len(v3_sub(f.centroid, pt)));
                    (f, d)
                })
                .collect();
            ranked.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap_or(std::cmp::Ordering::Equal));
            let max_n = u_arg(a, "limit")?.unwrap_or(5).clamp(1, 256);
            let faces_j: Vec<Json> = ranked.into_iter().take(max_n).map(|(f, d)| face_to_json(f, Some(d))).collect();
            let out = json!({
                "asset_id": asset.id,
                "name": asset.name,
                "kind": "nearest_face",
                "point": pt,
                "matches": faces_j.len(),
                "faces": faces_j,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "nearestedge" => {
            let pt = point_opt.ok_or("nearest_edge requires 'point' [x, y, z] m")?;
            let mut edge_dists: BTreeMap<u32, f64> = BTreeMap::new();
            for (si, &[ia, ib]) in prev.edge_segs.iter().enumerate() {
                let (Some(&pa), Some(&pb)) = (prev.edge_pts.get(ia as usize), prev.edge_pts.get(ib as usize)) else {
                    continue;
                };
                let eid = prev.edge_ids.get(si).copied().unwrap_or(0);
                let d = point_to_segment_dist(pt, pa, pb);
                let entry = edge_dists.entry(eid).or_insert(f64::INFINITY);
                if d < *entry {
                    *entry = d;
                }
            }
            let mut ranked: Vec<(&EdgeTopologySummary, f64)> = edges
                .iter()
                .map(|e| {
                    let d = edge_dists.get(&e.edge_id).copied().unwrap_or_else(|| v3_len(v3_sub(e.centroid, pt)));
                    (e, d)
                })
                .collect();
            ranked.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap_or(std::cmp::Ordering::Equal));
            let max_n = u_arg(a, "limit")?.unwrap_or(5).clamp(1, 256);
            let edges_j: Vec<Json> = ranked.into_iter().take(max_n).map(|(e, d)| edge_to_json(e, Some(d))).collect();
            let out = json!({
                "asset_id": asset.id,
                "name": asset.name,
                "kind": "nearest_edge",
                "point": pt,
                "matches": edges_j.len(),
                "edges": edges_j,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "normalalignedwith" | "normalaligned" | "alignedwith" => {
            let nrm =
                normal_opt.or(axis_opt).ok_or("normal_aligned_with requires 'normal' (or 'axis') [nx, ny, nz]")?;
            let allow_opp = b_arg(a, "allow_opposite")?.unwrap_or(false);
            let mut hits: Vec<&FaceTopologySummary> = faces
                .iter()
                .filter(|f| {
                    let d = v3_dot(f.normal, nrm);
                    if allow_opp { d.abs() >= cos_tol } else { d >= cos_tol }
                })
                .collect();
            hits.sort_by(|x, y| y.area_m2.partial_cmp(&x.area_m2).unwrap_or(std::cmp::Ordering::Equal));
            let faces_j: Vec<Json> = hits.into_iter().take(limit).map(|f| face_to_json(f, None)).collect();
            let out = json!({
                "asset_id": asset.id,
                "name": asset.name,
                "kind": "normal_aligned_with",
                "normal": nrm,
                "angle_tol_deg": angle_tol_deg,
                "matches": faces_j.len(),
                "faces": faces_j,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        other => Err(format!(
            "unknown topology query kind '{other}'; valid: all, top_face, bottom_face, largest_planar_face, coplanar_with, cylindrical_faces, edges_along_axis, nearest_face, nearest_edge, normal_aligned_with"
        )),
    }
}

#[cfg(test)]
mod topology_tests {
    use super::*;

    #[test]
    fn preview_topology_classifies_box_and_filters() {
        let mut p = Project::default();
        let asset = GeometryAsset {
            id: 0,
            name: "Block".into(),
            dim: GeomDim::D3,
            features: vec![GeomFeature {
                id: 1,
                name: "Box".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Box {
                    center: v3_num([0.0, 0.0, 0.05]),
                    size: v3_num([0.2, 0.1, 0.1]),
                    rot_deg: v3_num([0.0; 3]),
                },
            }],
            next_feature_id: 2,
            ..Default::default()
        };
        let aid = p.add_geometry(asset);
        let res = inspect_geometry_topology(&p, &json!({"asset": aid, "kind": "top_face"})).unwrap();
        let v: Json = serde_json::from_str(&res).unwrap();
        let faces = v["faces"].as_array().unwrap();
        assert!(!faces.is_empty(), "top_face should return at least one face");
        assert_eq!(faces[0]["surface_kind"], "planar");
        assert!((faces[0]["centroid"][2].as_f64().unwrap() - 0.1).abs() < 1e-4);

        let res_near =
            inspect_geometry_topology(&p, &json!({"asset": aid, "kind": "nearest_face", "point": [0.0, 0.0, 0.0]}))
                .unwrap();
        let vn: Json = serde_json::from_str(&res_near).unwrap();
        assert!(vn["faces"][0]["distance_m"].as_f64().unwrap() < 1e-5);
    }

    #[test]
    fn preview_topology_classifies_cylinder_side_face() {
        let mut p = Project::default();
        let asset = GeometryAsset {
            id: 0,
            name: "Pin".into(),
            dim: GeomDim::D3,
            features: vec![GeomFeature {
                id: 1,
                name: "Cyl".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Cylinder {
                    a: v3_num([0.0, 0.0, 0.0]),
                    b: v3_num([0.0, 0.0, 0.1]),
                    radius: ParamNum::Num(0.025),
                },
            }],
            next_feature_id: 2,
            ..Default::default()
        };
        let aid = p.add_geometry(asset);
        let res = inspect_geometry_topology(&p, &json!({"asset": aid, "kind": "cylindrical_faces"})).unwrap();
        let v: Json = serde_json::from_str(&res).unwrap();
        let faces = v["faces"].as_array().unwrap();
        assert!(!faces.is_empty(), "cylinder should yield at least one cylindrical face: {res}");
        assert!((faces[0]["radius_m"].as_f64().unwrap() - 0.025).abs() < 2e-3);
    }
}
