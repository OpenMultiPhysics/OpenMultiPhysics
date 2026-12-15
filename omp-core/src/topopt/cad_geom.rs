//! Parametric CAD <-> Topology Optimization Geometry Bridge (`omp::topopt::cad_geom`).
//!
//! Connects OpenMultiPhysics' parametric CAD assemblies ([`omp_cad::AssemblyAsset`],
//! [`SolidCraftHost`], [`crate::geom::GeometryAsset`]) with 2D and 3D topology optimization:
//!
//! - **CAD -> TopOpt Domain Import:**
//!   - [`cad_assembly_to_domain_2d`]: Evaluates a project [`AssemblyAsset`] or [`GeometryAsset`]
//!     and builds a column-major (`ix * ny + iy`) [`CadDomainMask2D`] classifying design zones,
//!     keep-in solids, keep-out voids, fixed support cells, and load cells from semantic part/interface
//!     names (with automatic leftmost-fixed / rightmost-load fallback).
//!   - [`cad_assembly_to_multiregion_sdf_3d`]: Evaluates a 3D CAD assembly/geometry and converts
//!     each body into a BVH-sampled [`ImplicitRegion3D`] in a painter's-order
//!     [`MultiRegionImplicit3D`] (`DesignZone` -> `PassiveSolid` -> `PassiveVoid`).
//! - **TopOpt -> Parametric B-Rep CAD & STEP Export:**
//!   - [`contours_2d_to_solidcraft_host`] and [`export_contours_2d_to_step`]: Simplifies closed 2D
//!     iso-contours via Ramer–Douglas–Peucker and extrudes CCW outer boundaries and CW hole cutouts
//!     through SolidCraft's real `solidcore` NURBS/B-Rep kernel (`sketch.create` -> `sketch.line` ->
//!     `sketch.finish` -> `solid.extrude`) for true AP214/AP242 `.step` export.
//!   - [`gearbox_params_to_solidcraft_host`]: Builds a parametric SolidCraft B-Rep gearbox housing
//!     twin matching [`GearboxHousingParams`] with twin cylindrical gear pockets, bearing bosses and
//!     bores, mounting flange with bolt holes, external stiffening ribs, and sump boss.
//! - **Snapshot Promotion & Preview:**
//!   - [`snapshot_to_surface_mesh_3d`], [`build_surface_mesh_preview`], and
//!     [`promote_snapshot_to_assembly`]: Converts any 2D or 3D [`TopologySnapshot`] into a
//!     watertight [`SurfaceMesh3D`], smooth-shaded [`SurfaceMeshPreview`], or SimReady
//!     [`AssemblyAsset`] + [`SimReadyMetadata`] (preserving SolidCraft B-Rep JSON when available,
//!     or crease-clustered persistent `face_ids` on `CadFeatureKind::ImportedMesh`).
//!
//! # Units & Sign Conventions
//! - All OMP public interfaces use SI units: lengths in meters `[m]`, areas in `[m^2]`, volumes
//!   in `[m^3]`, densities in `[kg/m^3]`, and masses in `[kg]`.
//! - SolidCraft commands operate internally in millimeters (`mm = m * 1000.0`).
//! - Signed distance functions satisfy $\phi(\mathbf{x}) < 0$ inside solid material and $> 0$ outside.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt::Write as FmtWrite;
use std::path::Path;

use omp_cad::{
    AssemblyAsset, CadFeatureKind, CadPart, ConnectionPort, PartEvalCache, PartInstance,
    PhysicsRole, PlcIoProfile, PortKind, SimReadyMetadata, Transform3D, compute_mass_props,
    evaluate_part, material_density_kg_m3,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use solidcraft_embed::{M_TO_MM, SolidCraftHost};

use super::{SurfaceMeshPreview, TopologySnapshot, VolumeField3D};
use crate::fe::geom::{V2, V3};
use crate::geom::cad_bridge::evaluate_assembly_for_case;
use crate::geom::eval::{case_env, eval_asset};
use crate::geom::export_implicit::{
    Contour2D, SurfaceMesh3D, compute_smooth_vertex_normals, export_vtu_scalar_field,
    extrude_contours_2d_to_mesh, mesh_to_implicit_3d, mesh_to_sdf_grid_3d, simplify_contour_rdp,
};
use crate::geom::implicit::{
    DomainRole, GearboxHousingParams, Implicit3D, ImplicitRegion3D, MultiRegionImplicit3D,
};
use crate::geom::solidcraft_bridge::{
    evaluate_solidcraft_assembly_for_case, host_to_assembly_asset,
};
use crate::geom::{GeomInterfaceDef, GeomSelector};
use crate::model::Project;

// ============================================================================
// Public Domain Transfer Structs
// ============================================================================

/// 2D structured design-domain mask extracted from a CAD [`AssemblyAsset`] or [`GeometryAsset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CadDomainMask2D {
    /// 2D bounding box `([xmin, ymin], [xmax, ymax])` [m].
    pub bbox: ([f64; 2], [f64; 2]),
    /// Number of grid cells along X.
    pub nx: usize,
    /// Number of grid cells along Y.
    pub ny: usize,
    /// Passive cell classification in **column-major** `ix * ny + iy` order (matching
    /// `TopOptProblem::elem_idx_2d(ix, iy)` and `extract_density_contours_2d`):
    /// - `None`: active optimizable design zone
    /// - `Some(true)`: passive solid keep-in region (boss, mount, flange, lug, pin, fixed/load pad)
    /// - `Some(false)`: passive void region (outside CAD envelope or keep-out/hole/cutout)
    pub passive: Vec<Option<bool>>,
    /// Grid cell indices `(ix, iy)` tagged as fixed/support boundary conditions.
    pub fixed_cells: Vec<(usize, usize)>,
    /// Grid cell indices `(ix, iy)` tagged as applied load regions.
    pub load_cells: Vec<(usize, usize)>,
    /// Fraction of grid cells inside the CAD solid envelope (`passive != Some(false)`).
    pub solid_frac: f64,
    /// Human-readable diagnostic summary of imported CAD regions and cell counts.
    pub summary: String,
}

/// 3D multi-region implicit signed distance field domain extracted from a CAD assembly/geometry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CadDomainSdf3D {
    /// Painter's-order multi-region SDF (`DesignZone` -> `PassiveSolid` -> `PassiveVoid`).
    pub sdf: MultiRegionImplicit3D,
    /// Overall padded 3D bounding box `[min, max]` [m].
    pub bbox: [V3; 2],
    /// Estimated net solid volume [m^3].
    pub volume_m3: f64,
    /// Evaluated CAD part/instance names included in the domain.
    pub part_names: Vec<String>,
}

// ============================================================================
// Semantic Classification & Project CAD Resolution Helpers
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SemanticTag {
    DesignZone,
    PassiveSolid,
    PassiveVoid,
}

fn classify_part_name(name: &str) -> SemanticTag {
    let k = name.to_ascii_lowercase();
    if k.contains("keep_out")
        || k.contains("keepout")
        || k.contains("void")
        || k.contains("hole")
        || k.contains("cutout")
        || k.contains("clearance")
    {
        return SemanticTag::PassiveVoid;
    }
    if k.contains("keep_in")
        || k.contains("keepin")
        || k.contains("boss")
        || k.contains("mount")
        || k.contains("flange")
        || k.contains("pin")
        || k.contains("lug")
        || k.contains("fixed")
    {
        return SemanticTag::PassiveSolid;
    }
    SemanticTag::DesignZone
}

fn is_fixed_tag(name: &str) -> bool {
    let k = name.to_ascii_lowercase();
    !matches!(classify_part_name(&k), SemanticTag::PassiveVoid)
        && (k.contains("fixed")
            || k.contains("mount")
            || k.contains("base")
            || k.contains("clamp")
            || k.contains("support"))
}

fn is_load_tag(name: &str) -> bool {
    let k = name.to_ascii_lowercase();
    !matches!(classify_part_name(&k), SemanticTag::PassiveVoid)
        && (k.contains("load") || k.contains("tip") || k.contains("force"))
}

struct EvaluatedCadPartMesh {
    name: String,
    verts: Vec<V3>,
    tris: Vec<[u32; 3]>,
    volume_m3: f64,
}

struct ResolvedCadSource<'a> {
    label: String,
    parts: Vec<EvaluatedCadPartMesh>,
    interfaces: &'a [GeomInterfaceDef],
}

fn mesh_bbox_3d(verts: &[V3]) -> Option<[V3; 2]> {
    if verts.is_empty() {
        return None;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in verts {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    if lo[0].is_finite() {
        Some([lo, hi])
    } else {
        None
    }
}

fn mesh_signed_volume(verts: &[V3], tris: &[[u32; 3]]) -> f64 {
    let mut s = 0.0;
    for t in tris {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
            continue;
        }
        let a = verts[i0];
        let b = verts[i1];
        let c = verts[i2];
        let cr = [
            b[1] * c[2] - b[2] * c[1],
            b[2] * c[0] - b[0] * c[2],
            b[0] * c[1] - b[1] * c[0],
        ];
        s += a[0] * cr[0] + a[1] * cr[1] + a[2] * cr[2];
    }
    s / 6.0
}

fn resolve_cad_source<'a>(
    project: &'a Project,
    assembly_or_geom_id: &str,
) -> Result<ResolvedCadSource<'a>, String> {
    let query = assembly_or_geom_id.trim();

    // 1. Search `project.assemblies` by name, part id, or instance id (or pick first when empty).
    let matched_asm = if query.is_empty() {
        project.assemblies.first()
    } else {
        project.assemblies.iter().find(|a| {
            a.name.eq_ignore_ascii_case(query)
                || a.parts.iter().any(|p| p.id.eq_ignore_ascii_case(query) || p.name.eq_ignore_ascii_case(query))
                || a.instances.iter().any(|i| i.id.eq_ignore_ascii_case(query) || i.name.eq_ignore_ascii_case(query))
        })
    };

    if let Some(asm) = matched_asm {
        let mut cache = PartEvalCache::default();
        let mut parts = Vec::new();
        if let Ok(eval) = evaluate_assembly_for_case(asm, &project.cases, 0, &project.materials, &mut cache) {
            for inst in &eval.instances {
                if inst.physics_role == PhysicsRole::Ignore {
                    continue;
                }
                let Some(solid) = eval.solids.get(&inst.part_id) else {
                    continue;
                };
                if solid.verts.is_empty() || solid.tris.is_empty() {
                    continue;
                }
                let world_verts: Vec<V3> = solid
                    .verts
                    .iter()
                    .map(|&v| inst.transform.transform_point(v))
                    .collect();
                let vol = if inst.local_mass_props.volume.is_finite() && inst.local_mass_props.volume.abs() > 0.0 {
                    inst.local_mass_props.volume.abs()
                } else {
                    mesh_signed_volume(&world_verts, &solid.tris).abs()
                };
                parts.push(EvaluatedCadPartMesh {
                    name: if inst.name.is_empty() {
                        inst.instance_id.clone()
                    } else {
                        inst.name.clone()
                    },
                    verts: world_verts,
                    tris: solid.tris.clone(),
                    volume_m3: vol,
                });
            }
        }
        // Fallback to embedded SolidCraft JSON document if native part timeline yielded no meshes.
        if parts.is_empty() && asm.solidcraft_json.is_some() {
            let sc_eval = evaluate_solidcraft_assembly_for_case(asm, &BTreeMap::new())?;
            for (k, pm) in sc_eval.instances {
                if pm.verts.is_empty() || pm.tris.is_empty() {
                    continue;
                }
                let vol = if pm.props.volume.is_finite() && pm.props.volume.abs() > 0.0 {
                    pm.props.volume.abs()
                } else {
                    mesh_signed_volume(&pm.verts, &pm.tris).abs()
                };
                parts.push(EvaluatedCadPartMesh {
                    name: k,
                    verts: pm.verts,
                    tris: pm.tris,
                    volume_m3: vol,
                });
            }
        }
        if parts.is_empty() {
            return Err(format!("CAD assembly '{}' evaluated to zero triangle meshes", asm.name));
        }
        return Ok(ResolvedCadSource {
            label: asm.name.clone(),
            parts,
            interfaces: &[],
        });
    }

    // 2. Search `project.geometries` by numeric ID or name (or pick first when empty).
    let matched_geom = if query.is_empty() {
        project.geometries.first()
    } else {
        project.geometries.iter().find(|g| {
            g.name.eq_ignore_ascii_case(query) || g.id.to_string() == query
        })
    };

    if let Some(geom) = matched_geom {
        let env = case_env(&project.cases, 0);
        let outcome = eval_asset(geom, &env, Some(&project.geometries))?;
        if outcome.preview.verts.is_empty() || outcome.preview.tris.is_empty() {
            return Err(format!("geometry asset '{}' evaluated to an empty surface mesh", geom.name));
        }
        let vol = if outcome.preview.props.volume.is_finite() && outcome.preview.props.volume.abs() > 0.0 {
            outcome.preview.props.volume.abs()
        } else {
            mesh_signed_volume(&outcome.preview.verts, &outcome.preview.tris).abs()
        };
        return Ok(ResolvedCadSource {
            label: geom.name.clone(),
            parts: vec![EvaluatedCadPartMesh {
                name: geom.name.clone(),
                verts: outcome.preview.verts,
                tris: outcome.preview.tris,
                volume_m3: vol,
            }],
            interfaces: &geom.interfaces,
        });
    }

    if query.is_empty() {
        Err("project contains no CAD assemblies or geometry assets".to_string())
    } else {
        Err(format!(
            "no CAD assembly or geometry asset matching '{query}' found in project"
        ))
    }
}

#[inline]
fn point_in_tri_xy(px: f64, py: f64, a: V3, b: V3, c: V3) -> bool {
    let d1 = (px - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (py - b[1]);
    let d2 = (px - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (py - c[1]);
    let d3 = (px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1]);
    let has_neg = (d1 < -1e-12) || (d2 < -1e-12) || (d3 < -1e-12);
    let has_pos = (d1 > 1e-12) || (d2 > 1e-12) || (d3 > 1e-12);
    !(has_neg && has_pos)
}

/// Evaluates whether each `(ix, iy)` cell center lies inside `part` on its XY mid-plane slice
/// (`z_mid = 0.5 * (zmin + zmax)`), using BVH-accelerated [`mesh_to_sdf_grid_3d`] for 3D solids
/// and direct 2D XY triangle containment for planar 2D meshes.
fn sample_part_xy_mask(
    part: &EvaluatedCadPartMesh,
    bbox_2d: ([f64; 2], [f64; 2]),
    nx: usize,
    ny: usize,
) -> Vec<bool> {
    let mut inside = vec![false; nx * ny];
    let Some([pmin, pmax]) = mesh_bbox_3d(&part.verts) else {
        return inside;
    };
    let dx = (bbox_2d.1[0] - bbox_2d.0[0]) / nx as f64;
    let dy = (bbox_2d.1[1] - bbox_2d.0[1]) / ny as f64;
    let z_span = pmax[2] - pmin[2];
    let z_mid = 0.5 * (pmin[2] + pmax[2]);

    if z_span <= 1e-9 {
        // Planar 2D mesh: direct XY triangle containment test.
        for ix in 0..nx {
            let cx = bbox_2d.0[0] + (ix as f64 + 0.5) * dx;
            if cx < pmin[0] - 1e-9 || cx > pmax[0] + 1e-9 {
                continue;
            }
            for iy in 0..ny {
                let cy = bbox_2d.0[1] + (iy as f64 + 0.5) * dy;
                if cy < pmin[1] - 1e-9 || cy > pmax[1] + 1e-9 {
                    continue;
                }
                for t in &part.tris {
                    let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
                    if i0 < part.verts.len()
                        && i1 < part.verts.len()
                        && i2 < part.verts.len()
                        && point_in_tri_xy(cx, cy, part.verts[i0], part.verts[i1], part.verts[i2])
                    {
                        inside[ix * ny + iy] = true;
                        break;
                    }
                }
            }
        }
        return inside;
    }

    // 3D solid mesh: slice at z_mid using BVH-accelerated mesh_to_sdf_grid_3d.
    let dz_half = (0.5 * z_span).max(1e-4);
    if nx >= 3 && ny >= 3 {
        // Place grid nodes directly at cell centers (ix + 0.5)*dx, (iy + 0.5)*dy, and z_mid at k = 1.
        let sample_bbox = [
            [bbox_2d.0[0] + 0.5 * dx, bbox_2d.0[1] + 0.5 * dy, z_mid - dz_half],
            [bbox_2d.1[0] - 0.5 * dx, bbox_2d.1[1] - 0.5 * dy, z_mid + dz_half],
        ];
        let grid = mesh_to_sdf_grid_3d(&part.verts, &part.tris, sample_bbox, nx, ny, 3);
        for ix in 0..nx {
            for iy in 0..ny {
                if grid.phi[grid.idx(ix, iy, 1)] <= 0.0 {
                    inside[ix * ny + iy] = true;
                }
            }
        }
    } else {
        let sample_bbox = [
            [bbox_2d.0[0], bbox_2d.0[1], z_mid - dz_half],
            [bbox_2d.1[0], bbox_2d.1[1], z_mid + dz_half],
        ];
        let imp = mesh_to_implicit_3d(&part.verts, &part.tris, sample_bbox, [nx.max(3), ny.max(3), 3]);
        for ix in 0..nx {
            let cx = bbox_2d.0[0] + (ix as f64 + 0.5) * dx;
            for iy in 0..ny {
                let cy = bbox_2d.0[1] + (iy as f64 + 0.5) * dy;
                if imp.eval([cx, cy, z_mid]) <= 0.0 {
                    inside[ix * ny + iy] = true;
                }
            }
        }
    }
    inside
}

fn selector_matches_cell_2d(
    sel: &GeomSelector,
    cx: f64,
    cy: f64,
    z_mid: f64,
    dx: f64,
    dy: f64,
) -> bool {
    let cell_r = 0.75 * dx.hypot(dy);
    match sel {
        GeomSelector::Box { min, max } => {
            cx >= min[0].min(max[0]) - 0.5 * dx
                && cx <= min[0].max(max[0]) + 0.5 * dx
                && cy >= min[1].min(max[1]) - 0.5 * dy
                && cy <= min[1].max(max[1]) + 0.5 * dy
        }
        GeomSelector::Sphere { center, radius } => {
            let r = radius.abs() + cell_r;
            (cx - center[0]).powi(2) + (cy - center[1]).powi(2) <= r * r
        }
        GeomSelector::Plane { point, normal, tol } => {
            let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
            if len < 1e-12 {
                return false;
            }
            let d = ((cx - point[0]) * normal[0]
                + (cy - point[1]) * normal[1]
                + (z_mid - point[2]) * normal[2])
                .abs()
                / len;
            d <= tol.abs().max(cell_r)
        }
        GeomSelector::Nearest { point } => {
            (cx - point[0]).powi(2) + (cy - point[1]).powi(2) <= (1.5 * cell_r).powi(2)
        }
        GeomSelector::Paint { pts, radius } => {
            let r = radius.abs().max(cell_r);
            let r2 = r * r;
            pts.iter()
                .any(|p| (cx - p[0]).powi(2) + (cy - p[1]).powi(2) <= r2)
        }
        _ => false,
    }
}

// ============================================================================
// 1. CAD -> 2D Structured Domain Mask & 3D Multi-Region SDF
// ============================================================================

/// Evaluates a CAD [`AssemblyAsset`] or [`GeometryAsset`] from `project` and builds a structured
/// `nx x ny` 2D topology optimization domain mask ([`CadDomainMask2D`]) in column-major
/// `ix * ny + iy` order.
///
/// If `assembly_or_geom_id` is empty, selects the first assembly or geometry in `project`.
/// Semantic part names classify keep-in solids (`keep_in`, `boss`, `mount`, `flange`, `pin`,
/// `lug`, `fixed`), keep-out voids (`keep_out`, `void`, `hole`, `cutout`, `clearance`),
/// fixed supports (`fixed`, `mount`, `base`), and load zones (`load`, `tip`, `force`).
/// Named [`GeomInterfaceDef`] selectors on [`crate::geom::GeometryAsset`] are also applied, with
/// automatic leftmost-solid (`fixed_cells`) and rightmost-solid (`load_cells`) fallbacks.
pub fn cad_assembly_to_domain_2d(
    project: &Project,
    assembly_or_geom_id: &str,
    nx: usize,
    ny: usize,
) -> Result<CadDomainMask2D, String> {
    let nx = nx.max(2);
    let ny = ny.max(2);
    let source = resolve_cad_source(project, assembly_or_geom_id)?;

    // Compute overall 3D bounding box across all evaluated parts.
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &source.parts {
        if let Some([pmin, pmax]) = mesh_bbox_3d(&p.verts) {
            for k in 0..3 {
                lo[k] = lo[k].min(pmin[k]);
                hi[k] = hi[k].max(pmax[k]);
            }
        }
    }
    if !lo[0].is_finite() || (hi[0] - lo[0]) <= 1e-12 || (hi[1] - lo[1]) <= 1e-12 {
        return Err(format!(
            "CAD source '{}' has degenerate XY bounding box",
            source.label
        ));
    }
    let bbox = ([lo[0], lo[1]], [hi[0], hi[1]]);
    let dx = (bbox.1[0] - bbox.0[0]) / nx as f64;
    let dy = (bbox.1[1] - bbox.0[1]) / ny as f64;
    let z_mid = 0.5 * (lo[2] + hi[2]);

    // Default all cells outside the CAD solid envelope to PassiveVoid (`Some(false)`).
    let mut passive: Vec<Option<bool>> = vec![Some(false); nx * ny];
    let mut fixed_cells: Vec<(usize, usize)> = Vec::new();
    let mut load_cells: Vec<(usize, usize)> = Vec::new();

    // Process parts in painter's priority order: DesignZone -> PassiveSolid -> PassiveVoid.
    let mut ordered_indices: Vec<usize> = (0..source.parts.len()).collect();
    ordered_indices.sort_by_key(|&i| match classify_part_name(&source.parts[i].name) {
        SemanticTag::DesignZone => 0u8,
        SemanticTag::PassiveSolid => 1u8,
        SemanticTag::PassiveVoid => 2u8,
    });

    for idx in ordered_indices {
        let part = &source.parts[idx];
        let tag = classify_part_name(&part.name);
        let mark_fixed = is_fixed_tag(&part.name);
        let mark_load = is_load_tag(&part.name);
        let mask = sample_part_xy_mask(part, bbox, nx, ny);

        for ix in 0..nx {
            for iy in 0..ny {
                let ci = ix * ny + iy;
                if !mask[ci] {
                    continue;
                }
                match tag {
                    SemanticTag::DesignZone => {
                        passive[ci] = None;
                        if mark_fixed {
                            fixed_cells.push((ix, iy));
                        }
                        if mark_load {
                            load_cells.push((ix, iy));
                        }
                    }
                    SemanticTag::PassiveSolid => {
                        passive[ci] = Some(true);
                        if mark_fixed {
                            fixed_cells.push((ix, iy));
                        }
                        if mark_load {
                            load_cells.push((ix, iy));
                        }
                    }
                    SemanticTag::PassiveVoid => {
                        passive[ci] = Some(false);
                    }
                }
            }
        }
    }

    // Inspect GeometryAsset named interfaces for fixed/load/keep-in/keep-out selectors.
    for iface in source.interfaces {
        let itag = classify_part_name(&iface.name);
        let ifixed = is_fixed_tag(&iface.name);
        let iload = is_load_tag(&iface.name);
        if !ifixed && !iload && matches!(itag, SemanticTag::DesignZone) {
            continue;
        }
        for ix in 0..nx {
            let cx = bbox.0[0] + (ix as f64 + 0.5) * dx;
            for iy in 0..ny {
                let cy = bbox.0[1] + (iy as f64 + 0.5) * dy;
                let hit = iface
                    .selectors
                    .iter()
                    .any(|s| selector_matches_cell_2d(s, cx, cy, z_mid, dx, dy));
                if !hit {
                    continue;
                }
                let ci = ix * ny + iy;
                if matches!(itag, SemanticTag::PassiveVoid) {
                    passive[ci] = Some(false);
                } else if passive[ci] != Some(false) {
                    if matches!(itag, SemanticTag::PassiveSolid) {
                        passive[ci] = Some(true);
                    }
                    if ifixed {
                        fixed_cells.push((ix, iy));
                    }
                    if iload {
                        load_cells.push((ix, iy));
                    }
                }
            }
        }
    }

    // Remove any cells carved away by later PassiveVoid parts and deduplicate.
    fixed_cells.retain(|&(ix, iy)| passive[ix * ny + iy] != Some(false));
    load_cells.retain(|&(ix, iy)| passive[ix * ny + iy] != Some(false));
    fixed_cells.sort_unstable();
    fixed_cells.dedup();
    load_cells.sort_unstable();
    load_cells.dedup();

    // Fallback boundary conditions when no semantic tags matched.
    if fixed_cells.is_empty() {
        'outer_l: for ix in 0..nx {
            for iy in 0..ny {
                if passive[ix * ny + iy] != Some(false) {
                    fixed_cells.push((ix, iy));
                }
            }
            if !fixed_cells.is_empty() {
                break 'outer_l;
            }
        }
    }
    if load_cells.is_empty() {
        'outer_r: for ix in (0..nx).rev() {
            let col_solid: Vec<usize> = (0..ny)
                .filter(|&iy| passive[ix * ny + iy] != Some(false))
                .collect();
            if !col_solid.is_empty() {
                let mid = col_solid[col_solid.len() / 2];
                load_cells.push((ix, mid));
                break 'outer_r;
            }
        }
    }

    let mut n_design = 0usize;
    let mut n_keep_in = 0usize;
    let mut n_void = 0usize;
    for &cell in &passive {
        match cell {
            None => n_design += 1,
            Some(true) => n_keep_in += 1,
            Some(false) => n_void += 1,
        }
    }
    let solid_frac = (n_design + n_keep_in) as f64 / (nx * ny) as f64;
    let summary = format!(
        "CAD '{}' -> {}x{} grid (solid {:.1}%: {} design, {} keep-in, {} void; {} fixed, {} load cells)",
        source.label,
        nx,
        ny,
        solid_frac * 100.0,
        n_design,
        n_keep_in,
        n_void,
        fixed_cells.len(),
        load_cells.len(),
    );

    Ok(CadDomainMask2D {
        bbox,
        nx,
        ny,
        passive,
        fixed_cells,
        load_cells,
        solid_frac,
        summary,
    })
}

/// Evaluates a CAD [`AssemblyAsset`] or [`GeometryAsset`] from `project` and converts every part
/// into a BVH-sampled [`ImplicitRegion3D`] inside a painter's-order [`MultiRegionImplicit3D`].
///
/// Regions are ordered `DesignZone` -> `PassiveSolid` -> `PassiveVoid` so keep-in bosses override
/// design zones and keep-out cutouts subtract cleanly from both.
pub fn cad_assembly_to_multiregion_sdf_3d(
    project: &Project,
    assembly_or_geom_id: &str,
    grid_res: [usize; 3],
) -> Result<CadDomainSdf3D, String> {
    let source = resolve_cad_source(project, assembly_or_geom_id)?;
    let res = [grid_res[0].max(3), grid_res[1].max(3), grid_res[2].max(3)];

    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &source.parts {
        if let Some([pmin, pmax]) = mesh_bbox_3d(&p.verts) {
            for k in 0..3 {
                lo[k] = lo[k].min(pmin[k]);
                hi[k] = hi[k].max(pmax[k]);
            }
        }
    }
    if !lo[0].is_finite() {
        return Err(format!("CAD source '{}' has empty bounding box", source.label));
    }

    let max_span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]).max(1e-4);
    let pad = (0.05 * max_span).max(1e-4);
    let overall_bbox = [
        [lo[0] - pad, lo[1] - pad, lo[2] - pad],
        [hi[0] + pad, hi[1] + pad, hi[2] + pad],
    ];

    // Order parts: DesignZone -> PassiveSolid -> PassiveVoid.
    let mut order: Vec<usize> = (0..source.parts.len()).collect();
    order.sort_by_key(|&i| match classify_part_name(&source.parts[i].name) {
        SemanticTag::DesignZone => 0u8,
        SemanticTag::PassiveSolid => 1u8,
        SemanticTag::PassiveVoid => 2u8,
    });

    let mut regions = Vec::with_capacity(order.len());
    let mut part_names = Vec::with_capacity(order.len());
    let mut net_vol = 0.0;

    for (reg_idx, part_i) in order.into_iter().enumerate() {
        let part = &source.parts[part_i];
        let Some([pmin, pmax]) = mesh_bbox_3d(&part.verts) else {
            continue;
        };
        let pspan = (pmax[0] - pmin[0])
            .max(pmax[1] - pmin[1])
            .max(pmax[2] - pmin[2])
            .max(1e-4);
        let ppad = (0.05 * pspan).max(1e-4);
        let pbbox = [
            [pmin[0] - ppad, pmin[1] - ppad, pmin[2] - ppad],
            [pmax[0] + ppad, pmax[1] + ppad, pmax[2] + ppad],
        ];
        let role = match classify_part_name(&part.name) {
            SemanticTag::DesignZone => DomainRole::DesignZone,
            SemanticTag::PassiveSolid => DomainRole::PassiveSolid,
            SemanticTag::PassiveVoid => DomainRole::PassiveVoid,
        };
        match role {
            DomainRole::PassiveVoid => net_vol -= part.volume_m3,
            _ => net_vol += part.volume_m3,
        }
        // Prefer exact BVH + angle-weighted pseudonormal `TriSurfaceSdf` for closed CAD solids
        // to eliminate coarse voxel blurring; fall back to sampled grid for open/huge meshes.
        let use_exact_tri = !part.tris.is_empty()
            && part.tris.len() <= 20_000
            && mesh_signed_volume(&part.verts, &part.tris).abs() > 1e-18;
        let sdf = if use_exact_tri {
            Implicit3D::from_tri_surface(part.verts.clone(), part.tris.clone())
        } else {
            mesh_to_implicit_3d(&part.verts, &part.tris, pbbox, res)
        };
        regions.push(ImplicitRegion3D {
            id: (reg_idx + 1) as u32,
            name: part.name.clone(),
            role,
            sdf,
            bbox: pbbox,
        });
        part_names.push(part.name.clone());
    }

    if regions.is_empty() {
        return Err(format!(
            "CAD source '{}' produced zero valid 3D SDF regions",
            source.label
        ));
    }

    Ok(CadDomainSdf3D {
        sdf: MultiRegionImplicit3D::new(regions),
        bbox: overall_bbox,
        volume_m3: net_vol.max(0.0),
        part_names,
    })
}

// ============================================================================
// 2. 2D Contours & Parametric Gearbox -> SolidCraft B-Rep & STEP Export
// ============================================================================

fn sanitize_ident(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

fn point_in_poly_2d(p: V2, poly: &[V2]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x_int = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

/// Adaptively simplifies a closed 2D contour into a crisp polygon (targeting `<= max_pts` vertices
/// while preserving `>= 4` vertices) and converts coordinates from SI meters to SolidCraft mm,
/// removing any near-duplicate vertices (`< 1e-3` mm).
fn prepare_sketch_loop_mm(contour: &Contour2D, max_pts: usize) -> Vec<[f64; 2]> {
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for p in &contour.points {
        lo[0] = lo[0].min(p[0]);
        lo[1] = lo[1].min(p[1]);
        hi[0] = hi[0].max(p[0]);
        hi[1] = hi[1].max(p[1]);
    }
    let diag = (hi[0] - lo[0]).hypot(hi[1] - lo[1]).max(1e-6);

    let mut cur = contour.clone();
    cur.closed = true;
    if cur.points.len() > max_pts {
        let mut eps = 0.0015 * diag;
        for _ in 0..10 {
            let cand = simplify_contour_rdp(&cur, eps);
            if cand.points.len() <= max_pts {
                cur = cand;
                break;
            }
            cur = cand;
            eps *= 1.6;
        }
    } else if cur.points.len() > 24 {
        cur = simplify_contour_rdp(&cur, 0.001 * diag);
    }

    let diag_mm = (diag * M_TO_MM).max(1e-3);
    let dedup_tol_mm = (1e-5 * diag_mm).clamp(1e-4, 1e-2);
    let mut pts_mm: Vec<[f64; 2]> = Vec::with_capacity(cur.points.len());
    for p in &cur.points {
        let q = [p[0] * M_TO_MM, p[1] * M_TO_MM];
        if !q[0].is_finite() || !q[1].is_finite() {
            continue;
        }
        if let Some(&last) = pts_mm.last() {
            if (q[0] - last[0]).hypot(q[1] - last[1]) < dedup_tol_mm {
                continue;
            }
        }
        pts_mm.push(q);
    }
    while pts_mm.len() > 1 {
        let a = pts_mm[0];
        let b = pts_mm[pts_mm.len() - 1];
        if (a[0] - b[0]).hypot(a[1] - b[1]) < dedup_tol_mm {
            pts_mm.pop();
        } else {
            break;
        }
    }
    // Remove nearly collinear vertices scaled to loop diagonal so SolidCraft never sees degenerate edges.
    let col_tol_mm = (1e-6 * diag_mm).clamp(1e-5, 1e-3);
    if pts_mm.len() > 3 {
        let mut filtered = Vec::with_capacity(pts_mm.len());
        let n = pts_mm.len();
        for i in 0..n {
            let prev = pts_mm[(i + n - 1) % n];
            let cur = pts_mm[i];
            let next = pts_mm[(i + 1) % n];
            let chord = (next[0] - prev[0]).hypot(next[1] - prev[1]);
            let cross = ((cur[0] - prev[0]) * (next[1] - prev[1])
                - (cur[1] - prev[1]) * (next[0] - prev[0]))
                .abs();
            let perp = if chord > 1e-12 { cross / chord } else { 0.0 };
            if perp > col_tol_mm || n - (i - filtered.len()) <= 3 {
                filtered.push(cur);
            }
        }
        if filtered.len() >= 3 {
            pts_mm = filtered;
        }
    }
    pts_mm
}

fn extrude_sketch_loop(
    host: &mut SolidCraftHost,
    pts_mm: &[[f64; 2]],
    thickness_mm: f64,
    operation: &str,
    sketch_name: &str,
    body_name: Option<&str>,
    target_body: Option<&str>,
) -> Result<(), String> {
    if pts_mm.len() < 3 {
        return Err("sketch loop has fewer than 3 unique points".to_string());
    }
    host.execute(
        "sketch.create",
        json!({ "plane": "XY", "name": sketch_name }),
    )?;
    if let Err(e) = host.execute(
        "sketch.line",
        json!({ "points": pts_mm, "closed": true, "infer": false }),
    ) {
        let _ = host.execute("sketch.cancel", json!({}));
        return Err(e);
    }
    if let Err(e) = host.execute("sketch.finish", json!({})) {
        let _ = host.execute("sketch.cancel", json!({}));
        return Err(e);
    }
    let mut extrude_params = json!({
        "sketch": sketch_name,
        "distance": thickness_mm,
        "operation": operation,
    });
    if let Some(bn) = body_name {
        extrude_params["body_name"] = json!(bn);
    }
    if let Some(tb) = target_body {
        extrude_params["targets"] = json!([tb]);
    }
    host.execute("solid.extrude", extrude_params)?;
    Ok(())
}

/// Converts closed 2D topology iso-contours into a live SolidCraft B-Rep [`SolidCraftHost`] by
/// simplifying loops with [`simplify_contour_rdp`] and extruding loops level-by-level in ascending
/// nesting depth (even-depth outer/island loops via `operation: "new"` immediately followed by
/// their direct odd-depth child holes via `operation: "cut"` targeting the parent body) along `+Z`
/// by `thickness_m` [m] through `solidcore`.
///
/// Returns an `Err(...)` if contour dimensions or `thickness_m` are below SolidCraft B-Rep kernel
/// precision (`< 1e-5` m) or if all sketch extrusions fail to produce a valid solid body.
pub fn contours_2d_to_solidcraft_host(
    contours: &[Contour2D],
    thickness_m: f64,
    part_name: &str,
) -> Result<SolidCraftHost, String> {
    const MIN_BREP_DIM_M: f64 = 1e-5;
    if !thickness_m.is_finite() || thickness_m.abs() < MIN_BREP_DIM_M {
        return Err(format!(
            "extrusion thickness {thickness_m:.3e} m is below SolidCraft B-Rep kernel precision ({MIN_BREP_DIM_M:.1e} m)"
        ));
    }
    let clean_name = sanitize_ident(part_name, "TopOptPart");
    let thickness_mm = thickness_m.abs() * M_TO_MM;

    // Measure overall closed-contour span to validate B-Rep precision and scale area thresholds.
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for c in contours {
        if !c.closed || c.points.len() < 3 {
            continue;
        }
        for &p in &c.points {
            if p[0].is_finite() && p[1].is_finite() {
                lo[0] = lo[0].min(p[0]);
                lo[1] = lo[1].min(p[1]);
                hi[0] = hi[0].max(p[0]);
                hi[1] = hi[1].max(p[1]);
            }
        }
    }
    if !lo[0].is_finite() {
        return Err("no valid closed 2D contours available for SolidCraft B-Rep extrusion".to_string());
    }
    let diag_m = (hi[0] - lo[0]).hypot(hi[1] - lo[1]);
    if !diag_m.is_finite() || diag_m < MIN_BREP_DIM_M {
        return Err(format!(
            "2D contour span {diag_m:.3e} m is below SolidCraft B-Rep kernel precision ({MIN_BREP_DIM_M:.1e} m)"
        ));
    }

    let min_area = 1e-10 * diag_m * diag_m;
    let valid: Vec<&Contour2D> = contours
        .iter()
        .filter(|c| c.closed && c.points.len() >= 3 && c.signed_area().abs() > min_area)
        .collect();
    if valid.is_empty() {
        return Err("no valid closed 2D contours available for SolidCraft B-Rep extrusion".to_string());
    }

    // Compute exact nesting depth and direct parent for every loop.
    let n = valid.len();
    let areas: Vec<f64> = valid.iter().map(|c| c.signed_area().abs()).collect();
    let mut depth = vec![0usize; n];
    let mut parent: Vec<Option<usize>> = vec![None; n];
    for i in 0..n {
        let rep = valid[i].points[0];
        let mut enc_count = 0usize;
        let mut best_parent: Option<(usize, f64)> = None;
        for j in 0..n {
            if i == j || areas[j] <= areas[i] {
                continue;
            }
            if point_in_poly_2d(rep, &valid[j].points) {
                enc_count += 1;
                if best_parent.is_none_or(|(_, ba)| areas[j] < ba) {
                    best_parent = Some((j, areas[j]));
                }
            }
        }
        depth[i] = enc_count;
        parent[i] = best_parent.map(|(j, _)| j);
    }

    let mut child_holes: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        if depth[i] % 2 == 1 {
            if let Some(p) = parent[i] {
                child_holes.entry(p).or_default().push(i);
            }
        }
    }
    for holes in child_holes.values_mut() {
        holes.sort_by(|&a, &b| areas[b].total_cmp(&areas[a]));
    }

    let max_depth = depth.iter().copied().max().unwrap_or(0);
    let mut host = SolidCraftHost::new(&clean_name);
    let _ = host.add_parameter(
        "thickness",
        &format!("{thickness_mm:.4} mm"),
        "mm",
        "Extrusion thickness",
    );

    let mut warnings: Vec<String> = Vec::new();
    let mut body_counter = 0usize;
    let mut hole_counter = 0usize;

    // Process level-by-level in ascending even nesting depth:
    // extrude depth 2k solids ("new"), immediately cut their direct depth 2k+1 child holes
    // targeting that parent body, then advance to depth 2k+2 nested islands.
    let mut cur_depth = 0usize;
    while cur_depth <= max_depth {
        let mut level_loops: Vec<usize> = (0..n).filter(|&i| depth[i] == cur_depth).collect();
        level_loops.sort_by(|&a, &b| areas[b].total_cmp(&areas[a]));

        for i in level_loops {
            body_counter += 1;
            let pts_mm = prepare_sketch_loop_mm(valid[i], 96);
            let sk_name = format!("OuterProfile_{body_counter}");
            let bname = if body_counter == 1 {
                clean_name.clone()
            } else {
                format!("{clean_name}_{body_counter}")
            };
            let ok = match extrude_sketch_loop(
                &mut host,
                &pts_mm,
                thickness_mm,
                "new",
                &sk_name,
                Some(&bname),
                None,
            ) {
                Ok(()) => true,
                Err(err) => {
                    let coarse_mm = prepare_sketch_loop_mm(valid[i], 32);
                    let sk_retry = format!("OuterProfileCoarse_{body_counter}");
                    match extrude_sketch_loop(
                        &mut host,
                        &coarse_mm,
                        thickness_mm,
                        "new",
                        &sk_retry,
                        Some(&bname),
                        None,
                    ) {
                        Ok(()) => true,
                        Err(err2) => {
                            warnings.push(format!(
                                "depth-{cur_depth} loop {body_counter} skipped ({err}; coarse retry: {err2})"
                            ));
                            false
                        }
                    }
                }
            };
            if !ok {
                continue;
            }

            if let Some(holes) = child_holes.get(&i) {
                for &hi in holes {
                    hole_counter += 1;
                    let h_mm = prepare_sketch_loop_mm(valid[hi], 64);
                    let h_sk = format!("HoleCut_{hole_counter}");
                    if let Err(err) = extrude_sketch_loop(
                        &mut host,
                        &h_mm,
                        thickness_mm,
                        "cut",
                        &h_sk,
                        None,
                        Some(&bname),
                    ) {
                        let coarse_mm = prepare_sketch_loop_mm(valid[hi], 24);
                        let h_retry = format!("HoleCutCoarse_{hole_counter}");
                        if let Err(err2) = extrude_sketch_loop(
                            &mut host,
                            &coarse_mm,
                            thickness_mm,
                            "cut",
                            &h_retry,
                            None,
                            Some(&bname),
                        ) {
                            warnings.push(format!(
                                "hole {hole_counter} cut on '{bname}' skipped ({err}; coarse retry: {err2})"
                            ));
                        }
                    }
                }
            }
        }
        cur_depth += 2;
    }

    // Verify at least one valid B-Rep solid body was produced; never silently substitute a fake box.
    let min_vol_m3 = (min_area * thickness_m.abs()).max(1e-18);
    let has_valid_body = host
        .bodies_si()
        .iter()
        .any(|b| b.volume_m3 > min_vol_m3 && !b.tris.is_empty());
    if !has_valid_body {
        let detail = if warnings.is_empty() {
            "solidcore produced zero non-empty solid bodies".to_string()
        } else {
            warnings.join("; ")
        };
        return Err(format!(
            "SolidCraft B-Rep sketch extrusion failed for '{clean_name}': {detail}"
        ));
    }

    if !warnings.is_empty() {
        host.last_output = Some(format!("SolidCraft B-Rep warnings: {}", warnings.join("; ")));
    }
    Ok(host)
}

/// Exports closed 2D topology contours to an AP214/AP242 B-Rep `.step` file via SolidCraft.
pub fn export_contours_2d_to_step(
    contours: &[Contour2D],
    thickness_m: f64,
    part_name: &str,
    path: &Path,
) -> Result<String, String> {
    let mut host = contours_2d_to_solidcraft_host(contours, thickness_m, part_name)?;
    let path_str = path.to_string_lossy().to_string();
    host.export_step(&path_str)?;
    Ok(path_str)
}

/// Builds a parametric SolidCraft B-Rep gearbox housing twin matching [`GearboxHousingParams`],
/// ready for interactive editing or AP214/AP242 STEP export.
///
/// Features (all dimensions clamped for 100% rebuild safety and registered as SolidCraft user
/// parameters in millimeters):
/// - Outer box shell with best-effort vertical corner fillets.
/// - Bottom mounting flange (`operation: "join"`).
/// - Dual parallel-shaft cylindrical bearing bosses along X (`operation: "join"`).
/// - External stiffening ribs on the `+/-Y` side walls and `+Z` top wall.
/// - Lower `+Y` cylindrical sump drain boss.
/// - Twin internal cylindrical gear pockets hollowed inside the housing (`operation: "cut"`).
/// - Through-going machined cylindrical bearing bores (`operation: "cut"`).
/// - Mounting flange bolt holes (`2 * bolt_count_per_side`, default 6, `operation: "cut"`).
pub fn gearbox_params_to_solidcraft_host(
    p: &GearboxHousingParams,
    name: &str,
) -> Result<SolidCraftHost, String> {
    let body_name = sanitize_ident(name, "GearboxHousing");

    // Clamp dimensions in SI meters (matching ribbed_gearbox_housing_3d), then convert to mm.
    let lx = p.outer_size[0].abs().max(0.04) * M_TO_MM;
    let ly = p.outer_size[1].abs().max(0.04) * M_TO_MM;
    let lz = p.outer_size[2].abs().max(0.04) * M_TO_MM;
    let hx = 0.5 * lx;
    let hy = 0.5 * ly;
    let hz = 0.5 * lz;
    let min_h = hx.min(hy).min(hz);

    let wall = (p.wall_thickness.abs() * M_TO_MM).clamp(1.0, 0.35 * min_h);
    let fillet = (p.outer_fillet.abs() * M_TO_MM).clamp(0.0, 0.30 * min_h);
    let inner_hx = (hx - wall).max(3.0);
    let inner_hy = (hy - wall).max(3.0);
    let inner_hz = (hz - wall).max(3.0);

    let fl_w = (p.flange_width.abs() * M_TO_MM).clamp(4.0, 0.6 * min_h);
    let fl_t = (p.flange_thickness.abs() * M_TO_MM).clamp(2.0, 0.40 * hz);
    let bore_r = (p.bearing_bore_radius.abs() * M_TO_MM).clamp(2.0, 0.42 * hy.min(hz));
    let boss_r = (p.bearing_boss_radius.abs() * M_TO_MM)
        .max(bore_r + 2.5)
        .min(0.75 * hy.min(hz));
    let boss_ext = (p.bearing_boss_protrusion.abs() * M_TO_MM).clamp(1.0, 0.5 * hx);
    let rib_t = (p.rib_thickness.abs() * M_TO_MM).clamp(1.5, 0.25 * min_h);
    let rib_h = (p.rib_height.abs() * M_TO_MM).clamp(0.0, 0.45 * min_h);
    let bolt_r = (p.bolt_hole_radius.abs() * M_TO_MM).clamp(1.0, 0.35 * fl_w);
    let n_bolts = p.bolt_count_per_side.clamp(1, 12);

    let mut host = SolidCraftHost::new(&body_name);
    let _ = host.add_parameter("outer_lx", &format!("{lx:.3} mm"), "mm", "Housing length X");
    let _ = host.add_parameter("outer_ly", &format!("{ly:.3} mm"), "mm", "Housing width Y");
    let _ = host.add_parameter("outer_lz", &format!("{lz:.3} mm"), "mm", "Housing height Z");
    let _ = host.add_parameter("wall_t", &format!("{wall:.3} mm"), "mm", "Nominal wall thickness");
    let _ = host.add_parameter("flange_w", &format!("{fl_w:.3} mm"), "mm", "Base flange width");
    let _ = host.add_parameter("flange_t", &format!("{fl_t:.3} mm"), "mm", "Base flange thickness");
    let _ = host.add_parameter("bore_r", &format!("{bore_r:.3} mm"), "mm", "Bearing bore radius");
    let _ = host.add_parameter("boss_r", &format!("{boss_r:.3} mm"), "mm", "Bearing boss radius");

    // 1. Outer housing block centered at origin.
    host.execute(
        "solid.box",
        json!({
            "length": lx,
            "width": ly,
            "height": lz,
            "center": [0.0, 0.0, 0.0],
            "operation": "new",
            "body_name": body_name,
        }),
    )?;

    // 2. Best-effort vertical corner fillet on the outer housing block.
    if fillet >= 1.0 {
        let _ = host.execute(
            "solid.fillet",
            json!({
                "edges": [
                    [hx, hy, 0.0],
                    [-hx, hy, 0.0],
                    [-hx, -hy, 0.0],
                    [hx, -hy, 0.0]
                ],
                "radius": fillet,
                "tangent_chain": false,
                "name": "OuterCornerFillet"
            }),
        );
    }

    // 3. Bottom mounting flange (`operation: "join"`).
    let fl_lx = lx + 2.0 * fl_w;
    let fl_ly = ly + 2.0 * fl_w;
    host.execute(
        "solid.box",
        json!({
            "length": fl_lx,
            "width": fl_ly,
            "height": fl_t,
            "center": [0.0, 0.0, -hz + 0.5 * fl_t],
            "operation": "join",
            "name": "MountingFlange",
        }),
    )?;

    // 4. Dual parallel-shaft cylindrical bearing bosses along X.
    let y_lim = (hy - boss_r * 0.6).max(0.0);
    let bearing_ys: [f64; 2] = [
        (p.bearing_offsets_y[0] * M_TO_MM).clamp(-y_lim, y_lim),
        (p.bearing_offsets_y[1] * M_TO_MM).clamp(-y_lim, y_lim),
    ];
    let boss_len = lx + 2.0 * boss_ext;
    for (bi, &yc) in bearing_ys.iter().enumerate() {
        host.execute(
            "solid.cylinder",
            json!({
                "radius": boss_r,
                "height": boss_len,
                "base": [-0.5 * boss_len, yc, 0.0],
                "axis": "X",
                "operation": "join",
                "name": format!("BearingBoss_{}", bi + 1),
            }),
        )?;
    }

    // 5. External stiffening ribs on +/-Y side walls and +Z top wall.
    if rib_h >= 0.5 && p.rib_count_x > 0 {
        let nx = p.rib_count_x.min(12);
        let span_x = (lx - 2.0 * fillet - 2.0 * rib_t).max(0.0);
        let rib_z = (lz - fl_t - 0.5 * fillet).max(5.0);
        let rib_zc = -hz + fl_t + 0.5 * rib_z;
        for i in 0..nx {
            let u = if nx == 1 {
                0.5
            } else {
                i as f64 / (nx - 1) as f64
            };
            let rx = (u - 0.5) * span_x;
            let _ = host.execute(
                "solid.box",
                json!({
                    "length": rib_t,
                    "width": ly + 2.0 * rib_h,
                    "height": rib_z,
                    "center": [rx, 0.0, rib_zc],
                    "operation": "join",
                    "name": format!("SideRib_{}", i + 1),
                }),
            );
        }
    }
    if rib_h >= 0.5 && p.rib_count_y > 0 {
        let ny = p.rib_count_y.min(12);
        let span_y = (ly - 2.0 * fillet - 2.0 * rib_t).max(0.0);
        let rib_x = (lx - 2.0 * fillet).max(5.0);
        for j in 0..ny {
            let v = if ny == 1 {
                0.5
            } else {
                j as f64 / (ny - 1) as f64
            };
            let ry = (v - 0.5) * span_y;
            let _ = host.execute(
                "solid.box",
                json!({
                    "length": rib_x,
                    "width": rib_t,
                    "height": rib_h + 0.5 * wall,
                    "center": [0.0, ry, hz - 0.25 * wall + 0.5 * rib_h],
                    "operation": "join",
                    "name": format!("TopRib_{}", j + 1),
                }),
            );
        }
    }

    // 6. Sump drain boss on lower +Y side wall (keeping bottom mounting plane z = -hz flat).
    let sump_r = (0.14 * lz).clamp(4.0, 14.0);
    let sump_protrusion = (0.5 * fl_w).clamp(3.0, 12.0);
    let sump_z = (-hz + fl_t + sump_r + 2.0).min(0.0);
    let _ = host.execute(
        "solid.cylinder",
        json!({
            "radius": sump_r,
            "height": sump_protrusion + 0.5 * wall,
            "base": [0.0, hy - 0.5 * wall, sump_z],
            "axis": "Y",
            "operation": "join",
            "name": "SumpBoss",
        }),
    );

    // 7. Cut twin internal cylindrical gear pockets inside the housing cavity along X,
    //    strictly respecting `|yc| + pocket_r <= inner_hy` so +/-Y exterior sidewalls stay intact.
    for (pi, &yc) in bearing_ys.iter().enumerate() {
        let wall_clear_r = (inner_hy - yc.abs()).max(0.0);
        let pocket_r = (0.90 * inner_hz).min(wall_clear_r);
        if pocket_r <= bore_r + 0.5 {
            continue;
        }
        let _ = host.execute(
            "solid.cylinder",
            json!({
                "radius": pocket_r,
                "height": 2.0 * inner_hx,
                "base": [-inner_hx, yc, 0.0],
                "axis": "X",
                "operation": "cut",
                "name": format!("GearPocket_{}", pi + 1),
            }),
        );
    }

    // 8. Cut through-going machined bearing bores along X.
    let bore_len = lx + 2.0 * boss_ext + 20.0;
    for (bi, &yc) in bearing_ys.iter().enumerate() {
        host.execute(
            "solid.cylinder",
            json!({
                "radius": bore_r,
                "height": bore_len,
                "base": [-0.5 * bore_len, yc, 0.0],
                "axis": "X",
                "operation": "cut",
                "name": format!("BearingBore_{}", bi + 1),
            }),
        )?;
    }

    // 9. Cut mounting flange bolt holes (2 * n_bolts around +/-Y flange edges).
    let bolt_y = hy + 0.5 * fl_w;
    let bolt_span_x = lx.max(10.0);
    let mut hole_idx = 0usize;
    for i in 0..n_bolts {
        let u = if n_bolts == 1 {
            0.5
        } else {
            i as f64 / (n_bolts - 1) as f64
        };
        let bx = (u - 0.5) * bolt_span_x;
        for &sy in &[-1.0_f64, 1.0_f64] {
            hole_idx += 1;
            let _ = host.execute(
                "solid.cylinder",
                json!({
                    "radius": bolt_r,
                    "height": fl_t + 10.0,
                    "base": [bx, sy * bolt_y, -hz - 5.0],
                    "axis": "Z",
                    "operation": "cut",
                    "name": format!("FlangeBoltHole_{hole_idx}"),
                }),
            );
        }
    }

    let bodies = host.bodies_si();
    if bodies.is_empty() || bodies.iter().all(|b| b.volume_m3 <= 1e-12) {
        return Err(format!(
            "SolidCraft gearbox housing '{body_name}' produced no valid solid body"
        ));
    }
    Ok(host)
}

// ============================================================================
// 3. Snapshot <-> 3D Surface Mesh, Preview & SimReady Assembly Promotion
// ============================================================================

/// Converts a [`TopologySnapshot`] into a 3D [`SurfaceMesh3D`] with outward per-triangle unit
/// normals.
///
/// Uses `snap.mesh_3d` directly when present and non-empty; otherwise extrudes closed 2D
/// `snap.contours` via [`extrude_contours_2d_to_mesh`] from `z0 = 0.0` to
/// `z1 = snap.extrusion_thickness_m.unwrap_or(0.01).max(1e-4)` [m].
pub fn snapshot_to_surface_mesh_3d(snap: &TopologySnapshot) -> Option<SurfaceMesh3D> {
    if let Some(ref preview) = snap.mesh_3d
        && !preview.verts.is_empty()
        && !preview.tris.is_empty()
    {
        let verts: Vec<V3> = preview
            .verts
            .iter()
            .map(|v| [v[0] as f64, v[1] as f64, v[2] as f64])
            .collect();
        let tris = preview.tris.clone();
        let normals: Vec<V3> = tris
            .iter()
            .map(|t| {
                let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
                if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
                    return [0.0, 0.0, 1.0];
                }
                let a = verts[i0];
                let b = verts[i1];
                let c = verts[i2];
                let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                let n = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                if l.is_finite() && l > 1e-30 {
                    [n[0] / l, n[1] / l, n[2] / l]
                } else {
                    [0.0, 0.0, 1.0]
                }
            })
            .collect();
        return Some(SurfaceMesh3D {
            verts,
            tris,
            normals,
        });
    }

    if !snap.contours.is_empty() {
        let contours_2d: Vec<Contour2D> = snap
            .contours
            .iter()
            .filter(|c| c.closed && c.pts.len() >= 3)
            .map(|c| Contour2D {
                points: c.pts.clone(),
                closed: true,
            })
            .collect();
        if !contours_2d.is_empty() {
            let z1 = snap
                .extrusion_thickness_m
                .filter(|&t| t.is_finite() && t > 0.0)
                .unwrap_or(0.01);
            let mesh = extrude_contours_2d_to_mesh(&contours_2d, 0.0, z1);
            if !mesh.tris.is_empty() {
                return Some(mesh);
            }
        }
    }

    None
}

/// Builds a smooth-shaded [`SurfaceMeshPreview`] from a [`SurfaceMesh3D`] using area-weighted
/// smooth vertex normals ([`compute_smooth_vertex_normals`]) and optional per-vertex physics
/// scalars `(values, label, unit)`.
pub fn build_surface_mesh_preview(
    mesh: &SurfaceMesh3D,
    color: [u8; 4],
    label: impl Into<String>,
    vertex_scalars: Option<(Vec<f32>, &str, &str)>,
) -> SurfaceMeshPreview {
    let verts: Vec<[f32; 3]> = mesh
        .verts
        .iter()
        .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
        .collect();
    let vertex_normals = compute_smooth_vertex_normals(&mesh.verts, &mesh.tris);
    let (scalars, scalar_label, scalar_unit) = match vertex_scalars {
        Some((vals, sl, su)) if vals.len() == verts.len() => (vals, sl.to_string(), su.to_string()),
        _ => (Vec::new(), String::new(), String::new()),
    };
    let mut vertex_fields = BTreeMap::new();
    if !scalars.is_empty() && !scalar_label.is_empty() {
        vertex_fields.insert(scalar_label.clone(), (scalars.clone(), scalar_unit.clone()));
    }

    SurfaceMeshPreview {
        verts,
        tris: mesh.tris.clone(),
        color,
        label: label.into(),
        vertex_normals,
        vertex_scalars: scalars,
        scalar_label,
        scalar_unit,
        vertex_fields,
    }
}

/// Builds a smooth-shaded [`SurfaceMeshPreview`] populated with multiple named per-vertex scalar
/// fields (`vertex_fields`) while mirroring the primary field into legacy `vertex_scalars` for
/// backward compatibility.
pub fn build_surface_mesh_preview_multi(
    mesh: &SurfaceMesh3D,
    color: [u8; 4],
    label: impl Into<String>,
    fields: BTreeMap<String, (Vec<f32>, String)>,
    primary_key: Option<&str>,
) -> SurfaceMeshPreview {
    let verts: Vec<[f32; 3]> = mesh
        .verts
        .iter()
        .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
        .collect();
    let nv = verts.len();
    let vertex_normals = compute_smooth_vertex_normals(&mesh.verts, &mesh.tris);
    let vertex_fields: BTreeMap<String, (Vec<f32>, String)> = fields
        .into_iter()
        .filter(|(_, (vals, _))| vals.len() == nv)
        .collect();

    let chosen = primary_key
        .and_then(|k| vertex_fields.get_key_value(k))
        .or_else(|| vertex_fields.iter().next());
    let (vertex_scalars, scalar_label, scalar_unit) = match chosen {
        Some((k, (vals, unit))) => (vals.clone(), k.clone(), unit.clone()),
        None => (Vec::new(), String::new(), String::new()),
    };

    SurfaceMeshPreview {
        verts,
        tris: mesh.tris.clone(),
        color,
        label: label.into(),
        vertex_normals,
        vertex_scalars,
        scalar_label,
        scalar_unit,
        vertex_fields,
    }
}

// ============================================================================
// 4. General 3D Faceted B-Rep STEP (ISO-10303-21 AP242) & 3D Volume VTU Export
// ============================================================================

fn step_escape_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        match ch {
            '\'' => out.push_str("''"),
            '\\' => out.push_str("\\\\"),
            c if c.is_ascii() && !c.is_ascii_control() => out.push(c),
            _ => out.push('_'),
        }
    }
    out.push('\'');
    out
}

fn step_fmt_real(x: f64, out: &mut String) {
    if !x.is_finite() {
        out.push_str("0.");
        return;
    }
    let val = if x == 0.0 { 0.0 } else { x };
    let s = format!("{val:.9}");
    let trimmed = s.trim_end_matches('0');
    if trimmed.ends_with('.') {
        out.push_str(trimmed);
    } else if !trimmed.contains('.') {
        out.push_str(trimmed);
        out.push('.');
    } else {
        out.push_str(trimmed);
    }
}

/// Formats any 3D [`SurfaceMesh3D`] (3D continuum brackets, TPMS lattices, organic implicit
/// designs) as an ISO-10303-21 AP242 faceted B-Rep STEP text payload (millimeter units).
///
/// Shares canonical `VERTEX_POINT` and `EDGE_CURVE` entities across adjacent planar
/// `ADVANCED_FACE` triangles via `ORIENTED_EDGE` / `EDGE_LOOP` / `FACE_OUTER_BOUND` topology,
/// emitting a `CLOSED_SHELL` + `MANIFOLD_SOLID_BREP` when `mesh.is_watertight_manifold()` holds
/// (or an `OPEN_SHELL` + `SHELL_BASED_SURFACE_MODEL` otherwise).
pub fn export_surface_mesh_3d_to_step_string(
    mesh: &SurfaceMesh3D,
    name: &str,
) -> Result<String, String> {
    if mesh.verts.is_empty() || mesh.tris.is_empty() {
        return Err("cannot export empty SurfaceMesh3D to STEP".to_string());
    }
    let part_name = sanitize_ident(name, "TopOptSolid3D");
    let part_esc = step_escape_string(&part_name);
    let file_esc = step_escape_string(&format!("{part_name}.step"));

    let mut data = String::with_capacity(mesh.verts.len() * 80 + mesh.tris.len() * 380 + 2048);
    let mut next_id = 1u64;
    let mut emit = |body: &str, buf: &mut String| -> u64 {
        let id = next_id;
        next_id += 1;
        let _ = writeln!(buf, "#{id}={body};");
        id
    };

    // AP242 product, unit (mm / rad / sr), and 3D geometric representation context preamble.
    let app = emit(
        "APPLICATION_CONTEXT('managed model based 3d engineering')",
        &mut data,
    );
    let _ = emit(
        &format!(
            "APPLICATION_PROTOCOL_DEFINITION('international standard','ap242_managed_model_based_3d_engineering',2014,#{app})"
        ),
        &mut data,
    );
    let pctx = emit(&format!("PRODUCT_CONTEXT('',#{app},'mechanical')"), &mut data);
    let pdctx = emit(
        &format!("PRODUCT_DEFINITION_CONTEXT('part definition',#{app},'design')"),
        &mut data,
    );
    let mm = emit(
        "(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))",
        &mut data,
    );
    let rad = emit(
        "(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))",
        &mut data,
    );
    let sr = emit(
        "(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())",
        &mut data,
    );
    let unc = emit(
        &format!(
            "UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-5),#{mm},'distance_accuracy_value','confusion accuracy')"
        ),
        &mut data,
    );
    let ctx = emit(
        &format!(
            "(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))GLOBAL_UNIT_ASSIGNED_CONTEXT((#{mm},#{rad},#{sr}))REPRESENTATION_CONTEXT('Context #1','3D Context with UNIT and UNCERTAINTY'))"
        ),
        &mut data,
    );

    let orig_pt = emit("CARTESIAN_POINT('',(0.,0.,0.))", &mut data);
    let orig_z = emit("DIRECTION('',(0.,0.,1.))", &mut data);
    let orig_x = emit("DIRECTION('',(1.,0.,0.))", &mut data);
    let origin = emit(
        &format!("AXIS2_PLACEMENT_3D('',#{orig_pt},#{orig_z},#{orig_x})"),
        &mut data,
    );

    let prod = emit(
        &format!("PRODUCT({part_esc},{part_esc},'',(#{pctx}))"),
        &mut data,
    );
    let pdf = emit(
        &format!("PRODUCT_DEFINITION_FORMATION('','',#{prod})"),
        &mut data,
    );
    let pd = emit(
        &format!("PRODUCT_DEFINITION('design','',#{pdf},#{pdctx})"),
        &mut data,
    );
    let pds = emit(
        &format!("PRODUCT_DEFINITION_SHAPE('','',#{pd})"),
        &mut data,
    );
    let srep = emit(
        &format!("SHAPE_REPRESENTATION({part_esc},(#{origin}),#{ctx})"),
        &mut data,
    );
    let _ = emit(
        &format!("SHAPE_DEFINITION_REPRESENTATION(#{pds},#{srep})"),
        &mut data,
    );
    let _ = emit(
        &format!("PRODUCT_RELATED_PRODUCT_CATEGORY('part','',(#{prod}))"),
        &mut data,
    );

    // Filter valid non-degenerate triangles and collect referenced vertices.
    let nv = mesh.verts.len();
    let mut vert_used = vec![false; nv];
    let mut valid_tris: Vec<[u32; 3]> = Vec::with_capacity(mesh.tris.len());
    for &t in &mesh.tris {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if i0 >= nv || i1 >= nv || i2 >= nv || i0 == i1 || i1 == i2 || i2 == i0 {
            continue;
        }
        let a = mesh.verts[i0];
        let b = mesh.verts[i1];
        let c = mesh.verts[i2];
        if !a.iter().chain(&b).chain(&c).all(|v| v.is_finite()) {
            continue;
        }
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        if cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2] <= 1e-28 {
            continue;
        }
        vert_used[i0] = true;
        vert_used[i1] = true;
        vert_used[i2] = true;
        valid_tris.push(t);
    }
    if valid_tris.is_empty() {
        return Err("SurfaceMesh3D has zero non-degenerate triangles for STEP export".to_string());
    }

    // Shared CARTESIAN_POINT (mm) & VERTEX_POINT per referenced vertex.
    let mut pt_ids = vec![0u64; nv];
    let mut vp_ids = vec![0u64; nv];
    let mut coord_buf = String::with_capacity(64);
    for (vi, &used) in vert_used.iter().enumerate() {
        if !used {
            continue;
        }
        let p = mesh.verts[vi];
        coord_buf.clear();
        coord_buf.push_str("CARTESIAN_POINT('',(");
        step_fmt_real(p[0] * M_TO_MM, &mut coord_buf);
        coord_buf.push(',');
        step_fmt_real(p[1] * M_TO_MM, &mut coord_buf);
        coord_buf.push(',');
        step_fmt_real(p[2] * M_TO_MM, &mut coord_buf);
        coord_buf.push_str("))");
        let pid = emit(&coord_buf, &mut data);
        let vid = emit(&format!("VERTEX_POINT('',#{pid})"), &mut data);
        pt_ids[vi] = pid;
        vp_ids[vi] = vid;
    }

    // Shared EDGE_CURVE per canonical undirected edge `(min(u,v), max(u,v))`.
    let mut edge_curves: HashMap<(u32, u32), u64> = HashMap::with_capacity(valid_tris.len() * 3 / 2);
    for &t in &valid_tris {
        for &(a, b) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (u, v) = if a < b { (a, b) } else { (b, a) };
            if edge_curves.contains_key(&(u, v)) {
                continue;
            }
            let pu = mesh.verts[u as usize];
            let pv = mesh.verts[v as usize];
            let dx = pv[0] - pu[0];
            let dy = pv[1] - pu[1];
            let dz = pv[2] - pu[2];
            let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-30);
            coord_buf.clear();
            coord_buf.push_str("DIRECTION('',(");
            step_fmt_real(dx / len, &mut coord_buf);
            coord_buf.push(',');
            step_fmt_real(dy / len, &mut coord_buf);
            coord_buf.push(',');
            step_fmt_real(dz / len, &mut coord_buf);
            coord_buf.push_str("))");
            let dir_id = emit(&coord_buf, &mut data);
            let vec_id = emit(&format!("VECTOR('',#{dir_id},1.)"), &mut data);
            let line_id = emit(
                &format!("LINE('',#{},#{vec_id})", pt_ids[u as usize]),
                &mut data,
            );
            let ec_id = emit(
                &format!(
                    "EDGE_CURVE('',#{},#{},#{line_id},.T.)",
                    vp_ids[u as usize], vp_ids[v as usize]
                ),
                &mut data,
            );
            edge_curves.insert((u, v), ec_id);
        }
    }

    // Emit one planar ADVANCED_FACE per triangle referencing shared vertices and edges.
    let mut face_ids: Vec<u64> = Vec::with_capacity(valid_tris.len());
    for &t in &valid_tris {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let a = mesh.verts[i0];
        let b = mesh.verts[i1];
        let c = mesh.verts[i2];
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let n_len = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt().max(1e-30);
        let n = [cr[0] / n_len, cr[1] / n_len, cr[2] / n_len];
        let r_len = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt().max(1e-30);
        let r_dir = [e1[0] / r_len, e1[1] / r_len, e1[2] / r_len];

        coord_buf.clear();
        coord_buf.push_str("DIRECTION('',(");
        step_fmt_real(n[0], &mut coord_buf);
        coord_buf.push(',');
        step_fmt_real(n[1], &mut coord_buf);
        coord_buf.push(',');
        step_fmt_real(n[2], &mut coord_buf);
        coord_buf.push_str("))");
        let dn_id = emit(&coord_buf, &mut data);

        coord_buf.clear();
        coord_buf.push_str("DIRECTION('',(");
        step_fmt_real(r_dir[0], &mut coord_buf);
        coord_buf.push(',');
        step_fmt_real(r_dir[1], &mut coord_buf);
        coord_buf.push(',');
        step_fmt_real(r_dir[2], &mut coord_buf);
        coord_buf.push_str("))");
        let dr_id = emit(&coord_buf, &mut data);

        let ax_id = emit(
            &format!("AXIS2_PLACEMENT_3D('',#{},#{dn_id},#{dr_id})", pt_ids[i0]),
            &mut data,
        );
        let pl_id = emit(&format!("PLANE('',#{ax_id})"), &mut data);

        let mut oe_ids = [0u64; 3];
        for (ei, &(ea, eb)) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])].iter().enumerate() {
            let (u, v, sense) = if ea < eb {
                (ea, eb, ".T.")
            } else {
                (eb, ea, ".F.")
            };
            let ec_id = edge_curves[&(u, v)];
            oe_ids[ei] = emit(
                &format!("ORIENTED_EDGE('',*,*,#{ec_id},{sense})"),
                &mut data,
            );
        }
        let loop_id = emit(
            &format!("EDGE_LOOP('',(#{},#{},#{}))", oe_ids[0], oe_ids[1], oe_ids[2]),
            &mut data,
        );
        let fob_id = emit(&format!("FACE_OUTER_BOUND('',#{loop_id},.T.)"), &mut data);
        let af_id = emit(
            &format!("ADVANCED_FACE('',(#{fob_id}),#{pl_id},.T.)"),
            &mut data,
        );
        face_ids.push(af_id);
    }

    let mut face_list = String::with_capacity(face_ids.len() * 10);
    for (idx, fid) in face_ids.iter().enumerate() {
        if idx > 0 {
            face_list.push(',');
        }
        let _ = write!(face_list, "#{fid}");
    }

    if mesh.is_watertight_manifold() && mesh.volume() > 0.0 {
        let shell_id = emit(&format!("CLOSED_SHELL({part_esc},({face_list}))"), &mut data);
        let brep_id = emit(
            &format!("MANIFOLD_SOLID_BREP({part_esc},#{shell_id})"),
            &mut data,
        );
        let abrep_id = emit(
            &format!(
                "ADVANCED_BREP_SHAPE_REPRESENTATION({part_esc},(#{brep_id},#{origin}),#{ctx})"
            ),
            &mut data,
        );
        let _ = emit(
            &format!("SHAPE_REPRESENTATION_RELATIONSHIP('','',#{srep},#{abrep_id})"),
            &mut data,
        );
    } else {
        let shell_id = emit(&format!("OPEN_SHELL({part_esc},({face_list}))"), &mut data);
        let sbsm_id = emit(
            &format!("SHELL_BASED_SURFACE_MODEL({part_esc},(#{shell_id}))"),
            &mut data,
        );
        let mssr_id = emit(
            &format!(
                "MANIFOLD_SURFACE_SHAPE_REPRESENTATION({part_esc},(#{sbsm_id},#{origin}),#{ctx})"
            ),
            &mut data,
        );
        let _ = emit(
            &format!("SHAPE_REPRESENTATION_RELATIONSHIP('','',#{srep},#{mssr_id})"),
            &mut data,
        );
    }

    let mut out = String::with_capacity(data.len() + 384);
    out.push_str("ISO-10303-21;\nHEADER;\n");
    out.push_str("FILE_DESCRIPTION(('OpenMultiPhysics Faceted B-Rep 3D Solid'),'2;1');\n");
    let _ = writeln!(
        out,
        "FILE_NAME({file_esc},'2026-01-01T00:00:00',('OpenMultiPhysics'),('OpenMultiPhysics'),'OpenMultiPhysics STEP Writer','OpenMultiPhysics','');"
    );
    out.push_str("FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF { 1 0 10303 442 1 1 4 }'));\n");
    out.push_str("ENDSEC;\nDATA;\n");
    out.push_str(&data);
    out.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
    Ok(out)
}

/// Exports any 3D [`SurfaceMesh3D`] as an ISO-10303-21 AP242 faceted B-Rep `.step` file at `path`.
pub fn export_surface_mesh_3d_to_step(
    mesh: &SurfaceMesh3D,
    path: &Path,
    name: &str,
) -> Result<String, String> {
    let step_txt = export_surface_mesh_3d_to_step_string(mesh, name)?;
    std::fs::write(path, step_txt)
        .map_err(|e| format!("failed writing STEP file '{}': {e}", path.display()))?;
    Ok(path.to_string_lossy().to_string())
}

/// Formats a structured 3D volumetric [`VolumeField3D`] (density + all `extra_fields`) as a
/// standard ParaView `.vtu` XML `UnstructuredGrid` of hexahedral cells (`VTK_HEXAHEDRON = 12`),
/// reusing [`export_vtu_scalar_field`].
pub fn export_volume_field_3d_vtu_string(field: &VolumeField3D) -> Result<String, String> {
    if field.nx < 2 || field.ny < 2 || field.nz < 2 {
        return Err(format!(
            "VolumeField3D requires nx, ny, nz >= 2 (got {}x{}x{})",
            field.nx, field.ny, field.nz
        ));
    }
    let n_pts = field.nx * field.ny * field.nz;
    if field.density.len() != n_pts {
        return Err(format!(
            "VolumeField3D density length {} != nx*ny*nz ({n_pts})",
            field.density.len()
        ));
    }
    let o = [
        field.origin[0] as f64,
        field.origin[1] as f64,
        field.origin[2] as f64,
    ];
    let sp = [
        (field.spacing[0] as f64).abs().max(1e-9),
        (field.spacing[1] as f64).abs().max(1e-9),
        (field.spacing[2] as f64).abs().max(1e-9),
    ];
    let bbox = [
        o,
        [
            o[0] + (field.nx - 1) as f64 * sp[0],
            o[1] + (field.ny - 1) as f64 * sp[1],
            o[2] + (field.nz - 1) as f64 * sp[2],
        ],
    ];

    let extra_owned: Vec<(String, Vec<f64>)> = field
        .extra_fields
        .iter()
        .filter(|(_, (vals, _))| vals.len() == n_pts)
        .map(|(k, (vals, _))| {
            let v64: Vec<f64> = vals
                .iter()
                .map(|&v| if v.is_finite() { v as f64 } else { 0.0 })
                .collect();
            (k.clone(), v64)
        })
        .collect();
    let extra_refs: Vec<(&str, &[f64])> = extra_owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();

    // `export_vtu_scalar_field` traverses `(i in 0..=nx-1, j in 0..=ny-1, k in 0..=nz-1)` in
    // exact `(i * ny + j) * nz + k` order matching `VolumeField3D::density`.
    let cursor = Cell::new(0usize);
    let vtu = export_vtu_scalar_field(
        bbox,
        field.nx - 1,
        field.ny - 1,
        field.nz - 1,
        "density",
        |_p| {
            let idx = cursor.get();
            cursor.set(idx + 1);
            let v = field.density.get(idx).copied().unwrap_or(0.0);
            if v.is_finite() { v as f64 } else { 0.0 }
        },
        &extra_refs,
    );
    Ok(vtu)
}

/// Exports a structured 3D volumetric [`VolumeField3D`] (density + all `extra_fields`) as a
/// ParaView `.vtu` file at `path`.
pub fn export_volume_field_3d_vtu(field: &VolumeField3D, path: &Path) -> Result<String, String> {
    let vtu = export_volume_field_3d_vtu_string(field)?;
    std::fs::write(path, vtu)
        .map_err(|e| format!("failed writing 3D VTU file '{}': {e}", path.display()))?;
    Ok(path.to_string_lossy().to_string())
}

/// Clusters triangles of `mesh` into smooth surface patches separated by dihedral crease edges
/// (`dot(n_a, n_b) < cos(crease_deg)`), returning persistent per-triangle `face_ids`.
fn cluster_faces_by_crease(mesh: &SurfaceMesh3D, crease_deg: f64) -> Vec<u32> {
    let nt = mesh.tris.len();
    if nt == 0 {
        return Vec::new();
    }
    let cos_thresh = crease_deg.to_radians().cos();

    // Ensure unit normals for every triangle.
    let face_n: Vec<V3> = mesh
        .tris
        .iter()
        .enumerate()
        .map(|(ti, t)| {
            if let Some(&n) = mesh.normals.get(ti) {
                let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                if l.is_finite() && l > 1e-12 {
                    return [n[0] / l, n[1] / l, n[2] / l];
                }
            }
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            if i0 >= mesh.verts.len() || i1 >= mesh.verts.len() || i2 >= mesh.verts.len() {
                return [0.0, 0.0, 1.0];
            }
            let a = mesh.verts[i0];
            let b = mesh.verts[i1];
            let c = mesh.verts[i2];
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if l.is_finite() && l > 1e-30 {
                [n[0] / l, n[1] / l, n[2] / l]
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect();

    // Build edge-adjacent triangle graph.
    let mut edge_tris: HashMap<(u32, u32), Vec<usize>> = HashMap::with_capacity(nt * 3 / 2);
    for (ti, t) in mesh.tris.iter().enumerate() {
        for &(u, v) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let key = (u.min(v), u.max(v));
            edge_tris.entry(key).or_default().push(ti);
        }
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nt];
    for inc in edge_tris.values() {
        if inc.len() == 2 {
            let (a, b) = (inc[0], inc[1]);
            let dot = face_n[a][0] * face_n[b][0]
                + face_n[a][1] * face_n[b][1]
                + face_n[a][2] * face_n[b][2];
            if dot >= cos_thresh {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
    }

    let mut face_ids = vec![u32::MAX; nt];
    let mut next_id = 0u32;
    let mut queue = VecDeque::new();
    for start in 0..nt {
        if face_ids[start] != u32::MAX {
            continue;
        }
        face_ids[start] = next_id;
        queue.push_back(start);
        while let Some(cur) = queue.pop_front() {
            for &nb in &adj[cur] {
                if face_ids[nb] == u32::MAX {
                    face_ids[nb] = next_id;
                    queue.push_back(nb);
                }
            }
        }
        next_id += 1;
    }
    face_ids
}

/// Promotes a [`TopologySnapshot`] into a SimReady parametric [`AssemblyAsset`] and matching
/// [`SimReadyMetadata`].
///
/// - When closed 2D contours are authoritative (either `extrusion_thickness_m` is set or `mesh_3d`
///   is absent) and [`contours_2d_to_solidcraft_host`] succeeds, embeds the full SolidCraft
///   parametric B-Rep document (`solidcraft_json`) via [`host_to_assembly_asset`] so downstream
///   CAD editing and AP214/AP242 STEP export work directly.
/// - Otherwise takes [`snapshot_to_surface_mesh_3d`], clusters triangles by a 35-degree normal
///   crease angle into persistent `face_ids`, and constructs an [`AssemblyAsset`] backed by
///   [`CadFeatureKind::ImportedMesh`].
/// - Attaches a [`PortKind::BaseMount`] connection port at the bottom-center of the assembly
///   bounding box and computes `target_mass_kg` from the evaluated volume and material density so
///   [`omp_cad::verify_asset_physics_report`] verifies cleanly.
pub fn promote_snapshot_to_assembly(
    snap: &TopologySnapshot,
    name: &str,
    material_id: Option<&str>,
) -> Result<(AssemblyAsset, SimReadyMetadata), String> {
    let display_name = if name.trim().is_empty() {
        "TopOptPart".to_string()
    } else {
        name.trim().to_string()
    };
    let asset_id = sanitize_ident(&display_name, "topopt_part").to_ascii_lowercase();

    // When a multi-region motor snapshot contains `"rotor_iron"` alongside stator/winding/magnet
    // overlays, restrict B-Rep contour extrusion to `"rotor_iron"` so regions do not overwrite each
    // other.
    let mut distinct_regions: Vec<&str> = snap
        .contours
        .iter()
        .filter(|c| c.closed && c.pts.len() >= 3 && !c.region.trim().is_empty())
        .map(|c| c.region.trim())
        .collect();
    distinct_regions.sort_unstable();
    distinct_regions.dedup();
    let filter_rotor_iron = distinct_regions.len() > 1
        && distinct_regions
            .iter()
            .any(|r| r.eq_ignore_ascii_case("rotor_iron"));

    let closed_contours: Vec<Contour2D> = snap
        .contours
        .iter()
        .filter(|c| {
            c.closed
                && c.pts.len() >= 3
                && (!filter_rotor_iron || c.region.trim().eq_ignore_ascii_case("rotor_iron"))
        })
        .map(|c| Contour2D {
            points: c.pts.clone(),
            closed: true,
        })
        .collect();

    let prefer_2d_brep =
        !closed_contours.is_empty() && (snap.extrusion_thickness_m.is_some() || snap.mesh_3d.is_none());

    let mut asm_opt: Option<AssemblyAsset> = None;
    if prefer_2d_brep {
        let thickness = snap.extrusion_thickness_m.unwrap_or(0.01);
        if let Ok(mut host) = contours_2d_to_solidcraft_host(&closed_contours, thickness, &display_name) {
            let asm = host_to_assembly_asset(&mut host, &display_name, material_id);
            if !asm.parts.is_empty() {
                asm_opt = Some(asm);
            }
        }
    }

    let asm = match asm_opt {
        Some(a) => a,
        None => {
            let mesh = snapshot_to_surface_mesh_3d(snap).ok_or_else(|| {
                "snapshot contains neither a 3D surface mesh nor closed 2D contours".to_string()
            })?;
            let face_ids = cluster_faces_by_crease(&mesh, 35.0);
            let mut part = CadPart::new(&asset_id, &display_name);
            part.material_id = material_id.map(str::to_string);
            part.add_feature(
                &display_name,
                CadFeatureKind::ImportedMesh {
                    verts: mesh.verts,
                    tris: mesh.tris,
                    tag: display_name.clone(),
                    face_ids,
                },
            );
            let mut a = AssemblyAsset::new(&display_name);
            a.parts.push(part);
            a.instances.push(PartInstance {
                id: asset_id.clone(),
                name: display_name.clone(),
                part_id: asset_id.clone(),
                transform: Transform3D::identity(),
                fixed: true,
                material_override: material_id.map(str::to_string),
                physics_role: PhysicsRole::FeSolid,
            });
            a
        }
    };

    // Evaluate assembly parts to compute exact bounding box and target mass for SimReadyMetadata.
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut total_mass_kg = 0.0;
    let mut any_vert = false;

    for inst in &asm.instances {
        if inst.physics_role == PhysicsRole::Ignore {
            continue;
        }
        let Some(part) = asm.part(&inst.part_id) else {
            continue;
        };
        if let Ok(solid) = evaluate_part(part, &BTreeMap::new()) {
            let rho = material_density_kg_m3(
                inst.material_override
                    .as_deref()
                    .or(part.material_id.as_deref())
                    .or(material_id),
            );
            let mp = compute_mass_props(&solid, rho);
            total_mass_kg += mp.mass.abs();
            for &v in &solid.verts {
                let w = inst.transform.transform_point(v);
                for k in 0..3 {
                    bmin[k] = bmin[k].min(w[k]);
                    bmax[k] = bmax[k].max(w[k]);
                }
                any_vert = true;
            }
        }
    }
    if !any_vert {
        bmin = [0.0; 3];
        bmax = [0.0; 3];
    }

    let base_port = ConnectionPort {
        name: "base_mount".to_string(),
        kind: PortKind::BaseMount,
        pos_m: [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), bmin[2]],
        normal: [0.0, 0.0, -1.0],
        up: [0.0, 1.0, 0.0],
        mating_diameter_m: None,
    };

    let mut pbr_materials = BTreeMap::new();
    if let Some(mid) = material_id.map(str::trim).filter(|s| !s.is_empty()) {
        pbr_materials.insert(mid.to_string(), [0.68, 0.72, 0.78, 1.0]);
    }

    let meta = SimReadyMetadata {
        asset_id,
        display_name,
        category: "Topology Optimization".to_string(),
        version: "1.0.0".to_string(),
        presets: vec!["Default".to_string()],
        cited_params: Vec::new(),
        ports: vec![base_port],
        plc_io: PlcIoProfile::default(),
        target_mass_kg: total_mass_kg,
        mass_source: "Computed from evaluated topology volume and material density".to_string(),
        pbr_materials,
    };

    Ok((asm, meta))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topopt::ContourPoly;
    use omp_cad::{DimValue, FeatureOp, verify_asset_physics_report};

    fn make_plate_with_hole_contours() -> Vec<Contour2D> {
        vec![
            Contour2D {
                points: vec![[0.0, 0.0], [0.08, 0.0], [0.08, 0.05], [0.0, 0.05]],
                closed: true,
            },
            Contour2D {
                points: vec![[0.03, 0.015], [0.03, 0.035], [0.05, 0.035], [0.05, 0.015]],
                closed: true,
            },
        ]
    }

    #[test]
    fn solidcraft_step_roundtrip_and_gearbox_host() {
        let contours = make_plate_with_hole_contours();
        let tmp = std::env::temp_dir().join("omp_topopt_cad_geom_test_plate.step");
        let step_path = export_contours_2d_to_step(&contours, 0.012, "TestBracket", &tmp)
            .expect("export_contours_2d_to_step should succeed");
        let step_bytes = std::fs::read(&step_path).expect("STEP file must exist on disk");
        let step_txt = String::from_utf8_lossy(&step_bytes);
        assert!(
            step_txt.contains("ISO-10303-21"),
            "STEP output must contain ISO-10303-21 header"
        );
        let _ = std::fs::remove_file(&tmp);

        // Parametric gearbox SolidCraft host twin
        let gb_params = GearboxHousingParams::default();
        let mut gb_host = gearbox_params_to_solidcraft_host(&gb_params, "GearboxTwin")
            .expect("gearbox_params_to_solidcraft_host should succeed");
        let bodies = gb_host.bodies_si();
        assert!(!bodies.is_empty());
        assert!(bodies.iter().map(|b| b.volume_m3).sum::<f64>() > 1e-5);

        // Verify outer +/-Y sidewalls are intact (unpunctured by internal gear pockets):
        // default outer_size[1] = 0.18 m (hy = 0.09 m), wall = 0.008 m -> sidewall midpoint y = +/-0.086 m.
        let main_body = &bodies[0];
        let sdf_bbox = [
            [
                main_body.bbox_min_m[0] - 0.01,
                main_body.bbox_min_m[1] - 0.01,
                main_body.bbox_min_m[2] - 0.01,
            ],
            [
                main_body.bbox_max_m[0] + 0.01,
                main_body.bbox_max_m[1] + 0.01,
                main_body.bbox_max_m[2] + 0.01,
            ],
        ];
        let gb_sdf = mesh_to_implicit_3d(&main_body.verts_m, &main_body.tris, sdf_bbox, [15, 25, 15]);
        assert!(
            gb_sdf.eval([0.0, 0.086, 0.0]) < 0.0,
            "+Y exterior sidewall must remain solid and unpunctured"
        );
        assert!(
            gb_sdf.eval([0.0, -0.086, 0.0]) < 0.0,
            "-Y exterior sidewall must remain solid and unpunctured"
        );
        assert!(
            gb_sdf.eval([0.0, 0.036, 0.0]) > 0.0,
            "interior gear pocket center must be hollow"
        );

        // Micrometer-scale contours below B-Rep precision must return a clear Err rather than silently clamping.
        let micro_contour = vec![Contour2D {
            points: vec![[0.0, 0.0], [4e-6, 0.0], [4e-6, 2e-6], [0.0, 2e-6]],
            closed: true,
        }];
        assert!(
            contours_2d_to_solidcraft_host(&micro_contour, 0.22e-6, "Waveguide").is_err(),
            "sub-10um photonics contours should return Err instead of clamping 100x"
        );
    }

    #[test]
    fn promote_snapshot_2d_and_3d_pass_simready_verification() {
        // 1. 2D contour snapshot -> SolidCraft B-Rep AssemblyAsset + SimReadyMetadata
        let contours = make_plate_with_hole_contours();
        let snap_2d = TopologySnapshot {
            bbox_2d: ([0.0, 0.0], [0.08, 0.05]),
            contours: contours
                .iter()
                .map(|c| ContourPoly {
                    region: "solid".to_string(),
                    closed: true,
                    pts: c.points.clone(),
                })
                .collect(),
            extrusion_thickness_m: Some(0.010),
            ..TopologySnapshot::default()
        };
        let (asm_2d, meta_2d) =
            promote_snapshot_to_assembly(&snap_2d, "PlateTopOpt", Some("al_6061_t6"))
                .expect("promote 2D snapshot");
        assert!(
            asm_2d.solidcraft_json.is_some(),
            "2D promotion should preserve SolidCraft B-Rep JSON"
        );
        assert_eq!(meta_2d.ports.len(), 1);
        assert_eq!(meta_2d.ports[0].kind, PortKind::BaseMount);
        let rep_2d = verify_asset_physics_report(&asm_2d, &meta_2d);
        assert!(rep_2d.meets_criteria, "2D promoted assembly failed verification: {:?}", rep_2d.notes);

        // 2. 3D mesh snapshot -> ImportedMesh with crease-clustered face_ids
        let mesh_3d = extrude_contours_2d_to_mesh(&contours, 0.0, 0.015);
        let preview = build_surface_mesh_preview(
            &mesh_3d,
            [90, 150, 220, 255],
            "Plate3D",
            Some((vec![10.0; mesh_3d.verts.len()], "von Mises", "MPa")),
        );
        assert_eq!(preview.vertex_normals.len(), preview.verts.len());
        assert_eq!(preview.vertex_scalars.len(), preview.verts.len());

        let snap_3d = TopologySnapshot {
            mesh_3d: Some(preview),
            ..TopologySnapshot::default()
        };
        let (asm_3d, meta_3d) =
            promote_snapshot_to_assembly(&snap_3d, "MeshTopOpt", Some("steel_s355"))
                .expect("promote 3D snapshot");
        assert_eq!(asm_3d.parts.len(), 1);
        match &asm_3d.parts[0].features[0].kind {
            CadFeatureKind::ImportedMesh { face_ids, tris, .. } => {
                assert_eq!(face_ids.len(), tris.len());
                let max_fid = face_ids.iter().copied().max().unwrap_or(0);
                assert!(max_fid >= 5, "plate with hole should cluster into >= 6 crease faces");
            }
            other => panic!("expected ImportedMesh, got {other:?}"),
        }
        let rep_3d = verify_asset_physics_report(&asm_3d, &meta_3d);
        assert!(rep_3d.meets_criteria, "3D promoted assembly failed verification: {:?}", rep_3d.notes);
    }

    #[test]
    fn cad_assembly_to_2d_mask_and_3d_sdf_classification() {
        let mut proj = Project::default();
        let mut asm = AssemblyAsset::new("BracketAsm");

        let mut design_part = CadPart::new("design_body", "design_body");
        design_part.add_feature(
            "main_block",
            CadFeatureKind::PrimitiveBox {
                center: [0.05, 0.025, 0.01],
                size: [DimValue::Value(0.10), DimValue::Value(0.05), DimValue::Value(0.02)],
                op: FeatureOp::NewBody,
            },
        );
        let mut boss_part = CadPart::new("fixed_mount_boss", "fixed_mount_boss");
        boss_part.add_feature(
            "boss",
            CadFeatureKind::PrimitiveBox {
                center: [0.01, 0.025, 0.01],
                size: [DimValue::Value(0.02), DimValue::Value(0.05), DimValue::Value(0.02)],
                op: FeatureOp::NewBody,
            },
        );
        let mut hole_part = CadPart::new("keep_out_hole", "keep_out_hole");
        hole_part.add_feature(
            "hole",
            CadFeatureKind::PrimitiveBox {
                center: [0.05, 0.025, 0.01],
                size: [DimValue::Value(0.02), DimValue::Value(0.02), DimValue::Value(0.02)],
                op: FeatureOp::NewBody,
            },
        );
        asm.parts.extend([design_part, boss_part, hole_part]);
        for pid in ["design_body", "fixed_mount_boss", "keep_out_hole"] {
            asm.instances.push(PartInstance {
                id: pid.to_string(),
                name: pid.to_string(),
                part_id: pid.to_string(),
                transform: Transform3D::identity(),
                fixed: pid == "fixed_mount_boss",
                material_override: None,
                physics_role: PhysicsRole::FeSolid,
            });
        }
        proj.assemblies.push(asm);

        let mask = cad_assembly_to_domain_2d(&proj, "BracketAsm", 20, 10)
            .expect("cad_assembly_to_domain_2d should succeed");
        assert_eq!(mask.passive.len(), 200);
        // Column-major index ix * ny + iy: left boss at ix=1, iy=5 -> PassiveSolid
        assert_eq!(mask.passive[1 * 10 + 5], Some(true));
        // Center keep-out hole at ix=10, iy=5 -> PassiveVoid
        assert_eq!(mask.passive[10 * 10 + 5], Some(false));
        // Right design zone at ix=17, iy=5 -> DesignZone (`None`)
        assert_eq!(mask.passive[17 * 10 + 5], None);
        assert!(!mask.fixed_cells.is_empty());
        assert!(!mask.load_cells.is_empty());

        let sdf3 = cad_assembly_to_multiregion_sdf_3d(&proj, "BracketAsm", [11, 7, 5])
            .expect("cad_assembly_to_multiregion_sdf_3d should succeed");
        assert_eq!(sdf3.sdf.regions.len(), 3);
        assert!(sdf3.sdf.union_sdf([0.05, 0.025, 0.01]) > 0.0, "center keep-out must be void");
        assert!(sdf3.sdf.union_sdf([0.08, 0.025, 0.01]) < 0.0, "right design zone must be solid");
    }

    #[test]
    fn faceted_step_3d_and_volume_field_vtu_export_are_well_formed() {
        let contours = make_plate_with_hole_contours();
        let mesh_3d = extrude_contours_2d_to_mesh(&contours, 0.0, 0.015);
        assert!(mesh_3d.is_watertight_manifold());

        let step_txt = export_surface_mesh_3d_to_step_string(&mesh_3d, "OrganicBracket3D")
            .expect("faceted B-Rep STEP string");
        assert!(step_txt.starts_with("ISO-10303-21;"));
        assert!(step_txt.contains("MANIFOLD_SOLID_BREP"));
        assert!(step_txt.contains("CLOSED_SHELL"));
        assert!(step_txt.contains("ADVANCED_FACE"));
        assert!(step_txt.contains("EDGE_CURVE"));
        assert!(step_txt.contains("ORIENTED_EDGE"));
        assert!(step_txt.contains("VERTEX_POINT"));
        assert!(step_txt.trim_end().ends_with("END-ISO-10303-21;"));

        let mut extra = BTreeMap::new();
        extra.insert("Von Mises Stress".to_string(), (vec![120.0_f32; 27], "MPa".to_string()));
        let vf = VolumeField3D {
            nx: 3,
            ny: 3,
            nz: 3,
            origin: [0.0, 0.0, 0.0],
            spacing: [0.01, 0.01, 0.01],
            density: vec![0.8_f32; 27],
            extra_fields: extra,
        };
        let vtu = export_volume_field_3d_vtu_string(&vf).expect("3D volume VTU string");
        assert!(vtu.contains("<VTKFile type=\"UnstructuredGrid\""));
        assert!(vtu.contains("Name=\"density\""));
        assert!(vtu.contains("Name=\"Von Mises Stress\""));
        assert!(vtu.contains("NumberOfPoints=\"27\" NumberOfCells=\"8\""));
        assert!(vtu.contains("</VTKFile>"));
    }
}
