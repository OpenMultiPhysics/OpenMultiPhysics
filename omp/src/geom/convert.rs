//! Conversions between legacy `fe::FePart` / `geom2d::Geom2D` and [`GeometryAsset`],
//! plus ergonomic builders for tests, demos, and migration.
//!
//! Note: some conversions (`to_fe_part*`, `to_geom2d*`) are lossy when an asset uses
//! multi-region partitioning, modifiers, shell imports, or unsupported selectors; use
//! [`to_fe_part_env_checked`] / [`to_geom2d_env_checked`] to inspect explicit loss warnings.

use super::eval::{
    EvaluatedOp, apply_transform_2d_fe_features, apply_transform_3d_fe_features, eval_2d_features,
    format_obj_string, lower_geom_op, materialize_import_file,
};
use super::{
    BoolOpOrMod, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeomSelector,
    GeometryAsset, ImportSource, MeshSpec, NodeOverride, ParamEnv, ParamNum, v2_num, v3_num,
};
use crate::fe::geom::{add, mat_vec, rot_matrix, scale, unit};
use crate::fe::select::DEFAULT_CREASE_ANGLE;
use crate::fe::{
    Area, BoolOp as FeBoolOp, ElemShape, FePart, Feature as FeFeature, MeshParams, PartDim, Plane,
    Selector as FeSelector, Shape as FeShape,
};
use crate::geom2d::{BoolOp as G2BoolOp, Geom2D, Shape as G2Shape};
use crate::library::Domain;

/// Converts a legacy [`FePart`] and [`MeshParams`] into a unified [`GeometryAsset`].
pub fn from_fe_part(part: &FePart, mp: &MeshParams, name: impl Into<String>) -> GeometryAsset {
    let dim = GeomDim::from_part_dim(part.dim);
    let mut features = Vec::with_capacity(part.features.len());
    for (idx, f) in part.features.iter().enumerate() {
        let shape = fe_shape_to_geom_op(&f.shape);
        features.push(GeomFeature {
            id: (idx + 1) as u32,
            name: f.shape.name().to_string(),
            enabled: true,
            op: BoolOpOrMod::from_bool_op(f.op),
            region: None,
            shape,
        });
    }

    let mut interfaces = Vec::with_capacity(part.areas.len());
    let mut node_overrides = Vec::new();
    for area in &part.areas {
        let mut selectors = Vec::new();
        let mut add_nodes = Vec::new();
        for sel in &area.sel {
            match sel {
                FeSelector::Paint { pts, radius } => {
                    selectors.push(GeomSelector::Paint { pts: pts.clone(), radius: *radius });
                }
                FeSelector::Nodes { ids } => {
                    add_nodes.extend_from_slice(ids);
                }
                FeSelector::Box { min, max } => {
                    selectors.push(GeomSelector::Box { min: *min, max: *max });
                }
                FeSelector::Sphere { center, r } => {
                    selectors.push(GeomSelector::Sphere { center: *center, radius: *r });
                }
                FeSelector::Plane { point, normal, tol } => {
                    selectors.push(GeomSelector::Plane { point: *point, normal: *normal, tol: *tol });
                }
                FeSelector::Nearest { point } => {
                    selectors.push(GeomSelector::Nearest { point: *point });
                }
                FeSelector::All => selectors.push(GeomSelector::All),
                FeSelector::Tangent { seed, angle } => {
                    selectors.push(GeomSelector::Tangent { seed: *seed, angle_deg: *angle });
                }
                FeSelector::TangentEdge { seed, angle, crease } => {
                    selectors.push(GeomSelector::TangentEdge {
                        seed: *seed,
                        angle_deg: *angle,
                        crease: *crease,
                    });
                }
                FeSelector::CadFace { feature, face } => {
                    selectors.push(GeomSelector::CadFace { feature: *feature, face: *face });
                }
            }
        }
        if !add_nodes.is_empty() {
            node_overrides.push(NodeOverride {
                interface_name: area.name.clone(),
                topology_hash: None,
                add_nodes,
                remove_nodes: Vec::new(),
                add_positions: Vec::new(),
                remove_positions: Vec::new(),
            });
        }
        let entity_kind = match part.dim {
            PartDim::Line => GeomEntityKind::Point,
            PartDim::Shell => GeomEntityKind::Line,
            PartDim::Solid => GeomEntityKind::Face,
        };
        interfaces.push(GeomInterfaceDef {
            name: area.name.clone(),
            entity_kind,
            selectors,
            surface_only: area.surface_only,
            frame_axis: None,
            default_domain: None,
        });
    }

    GeometryAsset {
        id: 1,
        name: name.into(),
        dim,
        plane: part.plane,
        features,
        regions: Vec::new(),
        interfaces,
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: mp.shape,
            preset: None,
            size: mp.size,
            min_size: mp.min_size,
            growth: mp.growth,
            auto_refine: true,
            crease_angle: DEFAULT_CREASE_ANGLE,
            ext: Default::default(),
        }),
        node_overrides,
        next_feature_id: 0,
        cad_link: None,
        external_script: None,
    }
}

fn fe_shape_to_geom_op(s: &FeShape) -> GeomOp {
    match s {
        FeShape::Box { center, size, rot } => GeomOp::Box {
            center: v3_num(*center),
            size: v3_num(*size),
            rot_deg: v3_num(*rot),
        },
        FeShape::Sphere { center, r } => GeomOp::Sphere {
            center: v3_num(*center),
            radius: ParamNum::Num(*r),
        },
        FeShape::Cylinder { a, b, r } => GeomOp::Cylinder {
            a: v3_num(*a),
            b: v3_num(*b),
            radius: ParamNum::Num(*r),
        },
        FeShape::Cone { a, b, ra, rb } => GeomOp::Cone {
            a: v3_num(*a),
            b: v3_num(*b),
            ra: ParamNum::Num(*ra),
            rb: ParamNum::Num(*rb),
        },
        FeShape::Torus { center, axis, major, minor } => GeomOp::Torus {
            center: v3_num(*center),
            axis: v3_num(*axis),
            major: ParamNum::Num(*major),
            minor: ParamNum::Num(*minor),
        },
        FeShape::Ellipsoid { center, semi } => GeomOp::Ellipsoid {
            center: v3_num(*center),
            semi: v3_num(*semi),
        },
        FeShape::SurfaceMesh { path, scale, offset, crease } => GeomOp::SurfaceImport {
            src: ImportSource {
                path: path.clone(),
                scale: *scale,
                offset: *offset,
                crease: *crease,
                ..Default::default()
            },
        },
        FeShape::VolumeMesh { path, scale, offset } => GeomOp::VolumeImport {
            src: ImportSource {
                path: path.clone(),
                scale: *scale,
                offset: *offset,
                ..Default::default()
            },
        },
        FeShape::Rect { center, size, angle } => GeomOp::Rect {
            center: v2_num(*center),
            size: v2_num(*size),
            angle_deg: ParamNum::Num(*angle),
        },
        FeShape::Circle { center, r } => GeomOp::Circle {
            center: v2_num(*center),
            radius: ParamNum::Num(*r),
        },
        FeShape::Ellipse { center, semi, angle } => GeomOp::Ellipse {
            center: v2_num(*center),
            semi: v2_num(*semi),
            angle_deg: ParamNum::Num(*angle),
        },
        FeShape::Polygon { pts } => GeomOp::Polygon {
            pts: pts.iter().copied().map(v2_num).collect(),
        },
        FeShape::ShellMesh { path, scale, offset } => GeomOp::ShellMeshImport {
            src: ImportSource {
                path: path.clone(),
                scale: *scale,
                offset: *offset,
                ..Default::default()
            },
        },
        FeShape::Line { a, b } => GeomOp::Line {
            a: v3_num(*a),
            b: v3_num(*b),
        },
        FeShape::Arc { center, start, axis, angle } => GeomOp::Arc {
            center: v3_num(*center),
            start: v3_num(*start),
            axis: v3_num(*axis),
            angle_deg: ParamNum::Num(*angle),
        },
        FeShape::Polyline { pts } => GeomOp::Polyline {
            pts: pts.iter().copied().map(v3_num).collect(),
            closed: false,
        },
        FeShape::Helix { center, axis, radius, pitch, turns } => GeomOp::Helix {
            center: v3_num(*center),
            axis: v3_num(*axis),
            radius: ParamNum::Num(*radius),
            pitch: ParamNum::Num(*pitch),
            turns: ParamNum::Num(*turns),
        },
        FeShape::PointsFile { path, scale, offset } => GeomOp::PointsCsv {
            src: ImportSource {
                path: path.clone(),
                scale: *scale,
                offset: *offset,
                ..Default::default()
            },
        },
    }
}

/// Converts a [`GeometryAsset`] back to a concrete [`FePart`] (with an empty parameter environment),
/// returning `None` if it uses multi-region partitioning, modifiers, or unbound expressions.
pub fn to_fe_part(asset: &GeometryAsset) -> Option<FePart> {
    let empty = ParamEnv::new();
    to_fe_part_env(asset, &empty)
}

/// Converts a single-region [`GeometryAsset`] back to a concrete [`FePart`] evaluated against `env`.
pub fn to_fe_part_env(asset: &GeometryAsset, env: &ParamEnv) -> Option<FePart> {
    to_fe_part_env_checked(asset, env).ok().map(|(p, _)| p)
}

/// Checked conversion from a single-region [`GeometryAsset`] to [`FePart`], returning explicit
/// error messages when conversion is impossible and warnings for any dropped/approximated items.
pub fn to_fe_part_env_checked(
    asset: &GeometryAsset,
    env: &ParamEnv,
) -> Result<(FePart, Vec<String>), String> {
    if asset.effective_regions().len() > 1 {
        return Err(format!(
            "cannot convert multi-region GeometryAsset '{}' to single-region FePart",
            asset.name
        ));
    }
    let mut warnings = Vec::new();
    let mut features = Vec::new();
    for feat in &asset.features {
        if !feat.enabled {
            warnings.push(format!(
                "feature #{} ('{}') is disabled and was omitted from FePart",
                feat.id, feat.name
            ));
            continue;
        }
        if feat.op == BoolOpOrMod::Partition {
            return Err(format!(
                "feature #{} ('{}') uses {} which cannot be represented in FePart",
                feat.id,
                feat.name,
                feat.op.name()
            ));
        }
        let ctx = if feat.name.trim().is_empty() {
            format!("feature #{}", feat.id)
        } else {
            format!("feature #{} ('{}')", feat.id, feat.name.trim())
        };
        let lowered = lower_geom_op(&ctx, &feat.shape, env, &mut warnings)?;
        if let EvaluatedOp::Transform { translate, rot_deg, scale: sc } = lowered {
            if features.is_empty() {
                return Err(format!("{ctx}: Transform before any feature in FePart"));
            }
            match asset.dim {
                GeomDim::D3 => apply_transform_3d_fe_features(&mut features, translate, rot_deg, sc)?,
                GeomDim::D2 => {
                    for f in &mut features {
                        if let FeShape::ShellMesh { scale: s0, offset, .. } = &mut f.shape {
                            if rot_deg.iter().any(|&a| a.abs() > 1e-8) {
                                return Err(format!("{ctx}: rotated ShellMesh cannot be represented in FePart"));
                            }
                            *offset = add(scale(*offset, sc), translate);
                            *s0 *= sc;
                        }
                    }
                    apply_transform_2d_fe_features(&mut features, [translate[0], translate[1]], rot_deg[2], sc);
                }
                GeomDim::D1 => apply_transform_1d_fe_features(&mut features, translate, rot_deg, sc)?,
            }
            continue;
        }
        let op = match feat.op {
            BoolOpOrMod::Union => FeBoolOp::Union,
            BoolOpOrMod::Subtract => FeBoolOp::Subtract,
            BoolOpOrMod::Intersect => FeBoolOp::Intersect,
            BoolOpOrMod::Partition | BoolOpOrMod::Modify => {
                return Err(format!(
                    "feature #{} ('{}') uses {} which cannot be represented in FePart",
                    feat.id,
                    feat.name,
                    feat.op.name()
                ));
            }
        };
        let shape = evaluated_op_to_fe_shape(asset.dim, &ctx, lowered)?;
        features.push(FeFeature { op, shape });
    }
    if features.is_empty() {
        return Err(format!(
            "GeometryAsset '{}' has no enabled features to convert to FePart",
            asset.name
        ));
    }
    if features[0].op != FeBoolOp::Union {
        warnings.push("first feature started with Subtract/Intersect; coerced to Union in FePart".into());
        features[0].op = FeBoolOp::Union;
    }
    let mut areas = Vec::with_capacity(asset.interfaces.len());
    for iface in &asset.interfaces {
        let mut sel = Vec::new();
        for s in &iface.selectors {
            match geom_sel_to_fe_sel(s) {
                Some(fs) => sel.push(fs),
                None => warnings.push(format!(
                    "interface '{}': selector {:?} is not supported by FePart and was dropped",
                    iface.name, s
                )),
            }
        }
        if let Some(ov) = asset.node_overrides.iter().find(|o| o.interface_name == iface.name) {
            if !ov.add_nodes.is_empty() {
                sel.push(FeSelector::Nodes { ids: ov.add_nodes.clone() });
            }
            if !ov.remove_nodes.is_empty()
                || !ov.add_positions.is_empty()
                || !ov.remove_positions.is_empty()
            {
                warnings.push(format!(
                    "interface '{}': node removals / positional overrides cannot be represented in FePart and were dropped",
                    iface.name
                ));
            }
        }
        areas.push(Area {
            name: iface.name.clone(),
            sel,
            surface_only: iface.surface_only,
        });
    }
    Ok((
        FePart {
            dim: asset.dim.to_part_dim(),
            features,
            plane: asset.plane,
            areas,
        },
        warnings,
    ))
}

fn apply_transform_1d_fe_features(
    feats: &mut [FeFeature],
    tr: [f64; 3],
    rot_deg: [f64; 3],
    sc: f64,
) -> Result<(), String> {
    let rm = rot_matrix(rot_deg);
    let xform_pt = |p: [f64; 3]| add(mat_vec(rm, scale(p, sc)), tr);
    for f in feats.iter_mut() {
        match &mut f.shape {
            FeShape::Line { a, b } => {
                *a = xform_pt(*a);
                *b = xform_pt(*b);
            }
            FeShape::Arc { center, start, axis, .. } => {
                *center = xform_pt(*center);
                *start = xform_pt(*start);
                *axis = unit(mat_vec(rm, *axis));
            }
            FeShape::Polyline { pts } => {
                for p in pts.iter_mut() {
                    *p = xform_pt(*p);
                }
            }
            FeShape::Helix { center, axis, radius, pitch, .. } => {
                *center = xform_pt(*center);
                *axis = unit(mat_vec(rm, *axis));
                *radius *= sc;
                *pitch *= sc;
            }
            FeShape::PointsFile { scale: s0, offset, .. } => {
                if rot_deg.iter().any(|&a| a.abs() > 1e-8) {
                    return Err("rotated PointsFile cannot be represented in FePart".into());
                }
                *offset = xform_pt(*offset);
                *s0 *= sc;
            }
            _ => {}
        }
    }
    Ok(())
}

fn evaluated_op_to_fe_shape(
    dim: GeomDim,
    ctx: &str,
    lowered: EvaluatedOp,
) -> Result<FeShape, String> {
    match lowered {
        EvaluatedOp::Box { center, size, rot_deg } => Ok(FeShape::Box {
            center,
            size,
            rot: rot_deg,
        }),
        EvaluatedOp::Sphere { center, radius } => Ok(FeShape::Sphere {
            center,
            r: radius,
        }),
        EvaluatedOp::Cylinder { a, b, radius } => Ok(FeShape::Cylinder {
            a,
            b,
            r: radius,
        }),
        EvaluatedOp::Cone { a, b, ra, rb } => Ok(FeShape::Cone { a, b, ra, rb }),
        EvaluatedOp::Torus { center, axis, major, minor } => Ok(FeShape::Torus {
            center,
            axis,
            major,
            minor,
        }),
        EvaluatedOp::Ellipsoid { center, semi } => Ok(FeShape::Ellipsoid { center, semi }),
        EvaluatedOp::SurfaceImport { src } => {
            let path = materialize_import_file(&src)?;
            Ok(FeShape::SurfaceMesh {
                path,
                scale: src.scale,
                offset: src.offset,
                crease: src.crease,
            })
        }
        EvaluatedOp::VolumeImport { src } => {
            let path = materialize_import_file(&src)?;
            Ok(FeShape::VolumeMesh {
                path,
                scale: src.scale,
                offset: src.offset,
            })
        }
        EvaluatedOp::Rect { center, size, angle_deg } => Ok(FeShape::Rect {
            center,
            size,
            angle: angle_deg,
        }),
        EvaluatedOp::Circle { center, radius } => Ok(FeShape::Circle { center, r: radius }),
        EvaluatedOp::Ellipse { center, semi, angle_deg } => Ok(FeShape::Ellipse {
            center,
            semi,
            angle: angle_deg,
        }),
        EvaluatedOp::Polygon { pts } => Ok(FeShape::Polygon { pts }),
        EvaluatedOp::RegularPolygon { center, radius, sides, angle_deg } => {
            let g2s = G2Shape::RegularPolygon { center, radius, sides, angle_deg };
            let pts = g2s
                .sample(radius * 1e-3)
                .into_iter()
                .next()
                .map(|x| x.0)
                .ok_or_else(|| format!("{ctx}: RegularPolygon produced no points"))?;
            Ok(FeShape::Polygon { pts })
        }
        EvaluatedOp::ShellMeshImport { src } => {
            let path = materialize_import_file(&src)?;
            Ok(FeShape::ShellMesh {
                path,
                scale: src.scale,
                offset: src.offset,
            })
        }
        EvaluatedOp::Line { a, b } => Ok(FeShape::Line { a, b }),
        EvaluatedOp::Arc { center, start, axis, angle_deg } => Ok(FeShape::Arc {
            center,
            start,
            axis,
            angle: angle_deg,
        }),
        EvaluatedOp::Polyline { mut pts, closed } if dim == GeomDim::D1 => {
            if closed && pts.len() >= 2 {
                pts.push(pts[0]);
            }
            Ok(FeShape::Polyline { pts })
        }
        EvaluatedOp::Helix { center, axis, radius, pitch, turns } => Ok(FeShape::Helix {
            center,
            axis,
            radius,
            pitch,
            turns,
        }),
        EvaluatedOp::PointsCsv { src } if dim == GeomDim::D1 => {
            let path = materialize_import_file(&src)?;
            Ok(FeShape::PointsFile {
                path,
                scale: src.scale,
                offset: src.offset,
            })
        }
        _ => Err(format!("{ctx}: operation cannot be represented directly in FePart")),
    }
}

fn geom_sel_to_fe_sel(s: &GeomSelector) -> Option<FeSelector> {
    match s {
        GeomSelector::CadFace { feature, face } => Some(FeSelector::CadFace { feature: *feature, face: *face }),
        GeomSelector::Tangent { seed, angle_deg } => Some(FeSelector::Tangent { seed: *seed, angle: *angle_deg }),
        GeomSelector::TangentEdge { seed, angle_deg, crease } => Some(FeSelector::TangentEdge {
            seed: *seed,
            angle: *angle_deg,
            crease: *crease,
        }),
        GeomSelector::Plane { point, normal, tol } => Some(FeSelector::Plane {
            point: *point,
            normal: *normal,
            tol: *tol,
        }),
        GeomSelector::Box { min, max } => Some(FeSelector::Box { min: *min, max: *max }),
        GeomSelector::Sphere { center, radius } => Some(FeSelector::Sphere { center: *center, r: *radius }),
        GeomSelector::Paint { pts, radius } => Some(FeSelector::Paint {
            pts: pts.clone(),
            radius: *radius,
        }),
        GeomSelector::Nearest { point } => Some(FeSelector::Nearest { point: *point }),
        GeomSelector::All => Some(FeSelector::All),
        GeomSelector::CadEdge { .. } | GeomSelector::CadVertex { .. } | GeomSelector::Region { .. } => None,
    }
}

/// Converts a legacy [`Geom2D`] sketch into a 2D [`GeometryAsset`].
pub fn from_geom2d(g: &Geom2D, name: impl Into<String>) -> GeometryAsset {
    let mut features = Vec::with_capacity(g.features.len());
    for (idx, f) in g.features.iter().enumerate() {
        let op = match f.op {
            G2BoolOp::Add => BoolOpOrMod::Union,
            G2BoolOp::Subtract => BoolOpOrMod::Subtract,
            G2BoolOp::Intersect => BoolOpOrMod::Intersect,
        };
        let shape = match &f.shape {
            G2Shape::Rect { center, size, angle_deg } => GeomOp::Rect {
                center: v2_num(*center),
                size: v2_num(*size),
                angle_deg: ParamNum::Num(*angle_deg),
            },
            G2Shape::Circle { center, radius } => GeomOp::Circle {
                center: v2_num(*center),
                radius: ParamNum::Num(*radius),
            },
            G2Shape::Polygon { pts } => GeomOp::Polygon {
                pts: pts.iter().copied().map(v2_num).collect(),
            },
            G2Shape::RegularPolygon { center, radius, sides, angle_deg } => GeomOp::RegularPolygon {
                center: v2_num(*center),
                radius: ParamNum::Num(*radius),
                sides: *sides,
                angle_deg: ParamNum::Num(*angle_deg),
            },
            G2Shape::Sketch { start, segs, closed } => GeomOp::Sketch {
                start: v2_num(*start),
                segs: segs.clone(),
                closed: *closed,
            },
            G2Shape::Polyline { pts, closed } => GeomOp::Polyline {
                pts: pts.iter().map(|&p| v3_num([p[0], p[1], 0.0])).collect(),
                closed: *closed,
            },
            G2Shape::TriMesh { pts, tris } => {
                let verts3: Vec<[f64; 3]> = pts.iter().map(|&p| [p[0], p[1], 0.0]).collect();
                let tris32: Vec<[u32; 3]> = tris
                    .iter()
                    .map(|t| [t[0] as u32, t[1] as u32, t[2] as u32])
                    .collect();
                let obj = format_obj_string(&verts3, &tris32, &[]);
                GeomOp::ShellMeshImport {
                    src: ImportSource::from_embedded("trimesh.obj", obj.as_bytes()),
                }
            }
        };
        features.push(GeomFeature {
            id: (idx + 1) as u32,
            name: f.name.clone(),
            enabled: f.enabled,
            op,
            region: None,
            shape,
        });
    }
    GeometryAsset {
        id: 1,
        name: name.into(),
        dim: GeomDim::D2,
        plane: Plane::default(),
        features,
        regions: Vec::new(),
        interfaces: Vec::new(),
        mesh_spec: Some(MeshSpec::default_for(GeomDim::D2)),
        node_overrides: Vec::new(),
        next_feature_id: 0,
        cad_link: None,
        external_script: None,
    }
}

/// Converts a 2D [`GeometryAsset`] back to a [`Geom2D`] (empty parameter environment).
pub fn to_geom2d(asset: &GeometryAsset) -> Option<Geom2D> {
    let empty = ParamEnv::new();
    to_geom2d_env(asset, &empty)
}

/// Converts a 2D [`GeometryAsset`] back to a [`Geom2D`] evaluated against `env`.
pub fn to_geom2d_env(asset: &GeometryAsset, env: &ParamEnv) -> Option<Geom2D> {
    to_geom2d_env_checked(asset, env).ok().map(|(g2, _)| g2)
}

/// Checked conversion from a 2D [`GeometryAsset`] to [`Geom2D`], propagating evaluation errors
/// and returning explicit warnings for any dropped or approximated features.
pub fn to_geom2d_env_checked(
    asset: &GeometryAsset,
    env: &ParamEnv,
) -> Result<(Geom2D, Vec<String>), String> {
    if asset.dim != GeomDim::D2 {
        return Err(format!(
            "cannot convert {:?} GeometryAsset '{}' to Geom2D (expected D2)",
            asset.dim, asset.name
        ));
    }
    let (g2, _, shell_import, mut warnings) = eval_2d_features(asset, env)?;
    for f in &asset.features {
        if !f.enabled {
            warnings.push(format!(
                "feature #{} ('{}') is disabled and was omitted from Geom2D",
                f.id, f.name
            ));
        } else if matches!(f.shape, GeomOp::Ellipse { .. }) {
            warnings.push(format!(
                "feature #{} ('{}'): Ellipse was approximated as a 64-gon in Geom2D",
                f.id, f.name
            ));
        }
    }
    if shell_import.is_some() {
        warnings.push("ShellMeshImport feature cannot be represented in Geom2D and was dropped".into());
    }
    Ok((g2, warnings))
}

// ------------------------------------------------------------------ ergonomic constructors

fn single_feature_asset(
    dim: GeomDim,
    name: impl Into<String>,
    op: GeomOp,
    default_shape: crate::fe::ElemShape,
    default_size: f64,
) -> GeometryAsset {
    let n: String = name.into();
    GeometryAsset {
        id: 1,
        name: n.clone(),
        dim,
        plane: Plane::default(),
        features: vec![GeomFeature {
            id: 1,
            name: n,
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: op,
        }],
        regions: Vec::new(),
        interfaces: Vec::new(),
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: default_shape,
            preset: None,
            size: default_size,
            min_size: default_size * 0.25,
            growth: 1.4,
            auto_refine: true,
            crease_angle: DEFAULT_CREASE_ANGLE,
            ext: Default::default(),
        }),
        node_overrides: Vec::new(),
        next_feature_id: 0,
        cad_link: None,
        external_script: None,
    }
}

pub fn box3d(name: impl Into<String>, center: [f64; 3], size: [f64; 3], rot_deg: [f64; 3]) -> GeometryAsset {
    let min_dim = size[0].abs().min(size[1].abs()).min(size[2].abs());
    let max_dim = size[0].abs().max(size[1].abs()).max(size[2].abs());
    let h = (min_dim * 0.25).max(max_dim * 0.02).max(1e-9);
    single_feature_asset(
        GeomDim::D3,
        name,
        GeomOp::Box {
            center: v3_num(center),
            size: v3_num(size),
            rot_deg: v3_num(rot_deg),
        },
        crate::fe::ElemShape::Tet4,
        h,
    )
}

pub fn sphere(name: impl Into<String>, center: [f64; 3], radius: f64) -> GeometryAsset {
    let h = (radius.abs() * 0.25).max(1e-9);
    single_feature_asset(
        GeomDim::D3,
        name,
        GeomOp::Sphere {
            center: v3_num(center),
            radius: ParamNum::Num(radius),
        },
        crate::fe::ElemShape::Tet4,
        h,
    )
}

pub fn cylinder(name: impl Into<String>, a: [f64; 3], b: [f64; 3], radius: f64) -> GeometryAsset {
    let len = crate::fe::geom::dist(a, b);
    let h = (radius.abs() * 0.3).max(len * 0.05).max(1e-9);
    single_feature_asset(
        GeomDim::D3,
        name,
        GeomOp::Cylinder {
            a: v3_num(a),
            b: v3_num(b),
            radius: ParamNum::Num(radius),
        },
        crate::fe::ElemShape::Tet4,
        h,
    )
}

pub fn cone(name: impl Into<String>, a: [f64; 3], b: [f64; 3], ra: f64, rb: f64) -> GeometryAsset {
    let len = crate::fe::geom::dist(a, b);
    let h = (ra.abs().max(rb.abs()) * 0.3).max(len * 0.05).max(1e-9);
    single_feature_asset(
        GeomDim::D3,
        name,
        GeomOp::Cone {
            a: v3_num(a),
            b: v3_num(b),
            ra: ParamNum::Num(ra),
            rb: ParamNum::Num(rb),
        },
        crate::fe::ElemShape::Tet4,
        h,
    )
}

pub fn torus(name: impl Into<String>, center: [f64; 3], axis: [f64; 3], major: f64, minor: f64) -> GeometryAsset {
    let h = (minor.abs() * 0.4).max(major.abs() * 0.05).max(1e-9);
    single_feature_asset(
        GeomDim::D3,
        name,
        GeomOp::Torus {
            center: v3_num(center),
            axis: v3_num(axis),
            major: ParamNum::Num(major),
            minor: ParamNum::Num(minor),
        },
        crate::fe::ElemShape::Tet4,
        h,
    )
}

pub fn rect2d(name: impl Into<String>, center: [f64; 2], size: [f64; 2], angle_deg: f64) -> GeometryAsset {
    let min_dim = size[0].abs().min(size[1].abs());
    let max_dim = size[0].abs().max(size[1].abs());
    let h = (min_dim * 0.2).max(max_dim * 0.04).max(1e-9);
    single_feature_asset(
        GeomDim::D2,
        name,
        GeomOp::Rect {
            center: v2_num(center),
            size: v2_num(size),
            angle_deg: ParamNum::Num(angle_deg),
        },
        crate::fe::ElemShape::Tri3,
        h,
    )
}

pub fn circle2d(name: impl Into<String>, center: [f64; 2], radius: f64) -> GeometryAsset {
    let h = (radius.abs() * 0.2).max(1e-9);
    single_feature_asset(
        GeomDim::D2,
        name,
        GeomOp::Circle {
            center: v2_num(center),
            radius: ParamNum::Num(radius),
        },
        crate::fe::ElemShape::Tri3,
        h,
    )
}

pub fn polygon2d(name: impl Into<String>, pts: &[[f64; 2]]) -> GeometryAsset {
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in pts {
        lo[0] = lo[0].min(p[0]);
        lo[1] = lo[1].min(p[1]);
        hi[0] = hi[0].max(p[0]);
        hi[1] = hi[1].max(p[1]);
    }
    let diag = if lo[0].is_finite() { (hi[0] - lo[0]).hypot(hi[1] - lo[1]) } else { 0.5 };
    let h = if diag > 1e-12 { (diag * 0.1).max(1e-9) } else { 0.05 };
    single_feature_asset(
        GeomDim::D2,
        name,
        GeomOp::Polygon {
            pts: pts.iter().copied().map(v2_num).collect(),
        },
        crate::fe::ElemShape::Tri3,
        h,
    )
}

pub fn line1d(name: impl Into<String>, a: [f64; 3], b: [f64; 3]) -> GeometryAsset {
    let len = crate::fe::geom::dist(a, b);
    let h = (len * 0.1).max(1e-9);
    single_feature_asset(
        GeomDim::D1,
        name,
        GeomOp::Line {
            a: v3_num(a),
            b: v3_num(b),
        },
        crate::fe::ElemShape::Seg2,
        h,
    )
}

pub fn polyline1d(name: impl Into<String>, pts: &[[f64; 3]], closed: bool) -> GeometryAsset {
    let len: f64 = pts.windows(2).map(|w| crate::fe::geom::dist(w[0], w[1])).sum();
    let h = if len > 1e-12 { (len * 0.1).max(1e-9) } else { 0.05 };
    single_feature_asset(
        GeomDim::D1,
        name,
        GeomOp::Polyline {
            pts: pts.iter().copied().map(v3_num).collect(),
            closed,
        },
        crate::fe::ElemShape::Seg2,
        h,
    )
}

/// Builds 6 face [`GeomInterfaceDef`]s (`"face x0"`..`"face z1"`, or custom names) for an axis-aligned box.
pub fn box_face_interfaces(
    center: [f64; 3],
    size: [f64; 3],
    names: [&str; 6],
    domain: Option<Domain>,
) -> Vec<GeomInterfaceDef> {
    let mut out = Vec::with_capacity(6);
    for (fi, &name) in names.iter().enumerate() {
        let ax = fi / 2;
        let sign = if fi % 2 == 0 { -0.5 } else { 0.5 };
        let mut pt = center;
        pt[ax] += sign * size[ax];
        let mut nrm = [0.0; 3];
        nrm[ax] = 1.0;
        out.push(GeomInterfaceDef {
            name: name.to_string(),
            entity_kind: GeomEntityKind::Face,
            selectors: vec![GeomSelector::Plane {
                point: pt,
                normal: nrm,
                tol: 1e-6 * (1.0 + size[ax].abs()),
            }],
            surface_only: true,
            frame_axis: None,
            default_domain: domain,
        });
    }
    out
}

/// Builds 4 edge [`GeomInterfaceDef`]s (`names`: `[x0, x1, y0, y1]`) for a 2D rectangle in the XY plane.
pub fn rect_edge_interfaces(
    center: [f64; 2],
    size: [f64; 2],
    z: f64,
    names: [&str; 4],
    domain: Option<Domain>,
) -> Vec<GeomInterfaceDef> {
    let pts = [
        ([center[0] - 0.5 * size[0], center[1], z], [1.0, 0.0, 0.0], size[0]),
        ([center[0] + 0.5 * size[0], center[1], z], [1.0, 0.0, 0.0], size[0]),
        ([center[0], center[1] - 0.5 * size[1], z], [0.0, 1.0, 0.0], size[1]),
        ([center[0], center[1] + 0.5 * size[1], z], [0.0, 1.0, 0.0], size[1]),
    ];
    names
        .iter()
        .zip(pts)
        .map(|(&name, (point, normal, span))| GeomInterfaceDef {
            name: name.to_string(),
            entity_kind: GeomEntityKind::Line,
            selectors: vec![GeomSelector::Plane {
                point,
                normal,
                tol: 1e-6 * (1.0 + span.abs()),
            }],
            surface_only: true,
            frame_axis: None,
            default_domain: domain,
        })
        .collect()
}

/// Default [`GeometryAsset`] and optional open-profile name for newly placed components of `kind`
/// (`None` for 0D/non-geometric components and optional-geometry components like `vehicle_terrain`).
pub fn default_asset_for(kind: &str) -> Option<(GeometryAsset, Option<String>)> {
    let pt_iface = |name: &str, point: [f64; 3], domain: Option<Domain>| GeomInterfaceDef {
        name: name.to_string(),
        entity_kind: GeomEntityKind::Point,
        selectors: vec![GeomSelector::Nearest { point }],
        surface_only: true,
        frame_axis: None,
        default_domain: domain,
    };
    let all_iface = |name: &str, entity_kind: GeomEntityKind, surface_only: bool, domain: Option<Domain>| GeomInterfaceDef {
        name: name.to_string(),
        entity_kind,
        selectors: vec![GeomSelector::All],
        surface_only,
        frame_axis: None,
        default_domain: domain,
    };
    let mut frame_iface = pt_iface("frame", [0.0; 3], Some(Domain::Mech));
    frame_iface.frame_axis = Some([0.0, 0.0, 1.0]);

    match kind {
        "fe_line" => {
            let mut a = line1d("Line", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
            a.mesh_spec = Some(MeshSpec {
                enabled: true,
                shape: ElemShape::Seg2,
                preset: None,
                size: 0.1,
                min_size: 0.1,
                growth: 1.3,
                auto_refine: true,
                crease_angle: DEFAULT_CREASE_ANGLE,
                ext: Default::default(),
            });
            a.interfaces = vec![
                pt_iface("end A", [0.0, 0.0, 0.0], Some(Domain::Mech)),
                pt_iface("end B", [1.0, 0.0, 0.0], Some(Domain::Mech)),
                all_iface("all nodes", GeomEntityKind::Point, true, Some(Domain::Mech)),
            ];
            Some((a, None))
        }
        "fe_shell" => {
            let mut a = rect2d("Shell", [0.5, 0.25], [1.0, 0.5], 0.0);
            a.mesh_spec = Some(MeshSpec {
                enabled: true,
                shape: ElemShape::Quad4,
                preset: None,
                size: 0.05,
                min_size: 0.05,
                growth: 1.3,
                auto_refine: true,
                crease_angle: DEFAULT_CREASE_ANGLE,
                ext: Default::default(),
            });
            a.interfaces = rect_edge_interfaces(
                [0.5, 0.25],
                [1.0, 0.5],
                0.0,
                ["edge x0", "edge x1", "edge y0", "edge y1"],
                Some(Domain::Mech),
            );
            a.interfaces.push(all_iface("surface", GeomEntityKind::Face, true, Some(Domain::Mech)));
            Some((a, None))
        }
        "fe_solid" => {
            let mut a = box3d("Solid", [0.0, 0.0, 0.0], [0.2, 0.1, 0.1], [0.0; 3]);
            a.mesh_spec = Some(MeshSpec {
                enabled: true,
                shape: ElemShape::Tet4,
                preset: None,
                size: 0.02,
                min_size: 0.02,
                growth: 1.3,
                auto_refine: true,
                crease_angle: DEFAULT_CREASE_ANGLE,
                ext: Default::default(),
            });
            a.interfaces = box_face_interfaces(
                [0.0, 0.0, 0.0],
                [0.2, 0.1, 0.1],
                ["face x0", "face x1", "face y0", "face y1", "face z0", "face z1"],
                Some(Domain::Mech),
            );
            Some((a, None))
        }
        "body" => {
            let mut a = box3d("Body", [0.0, 0.0, 0.0], [0.2, 0.1, 0.1], [0.0; 3]);
            a.mesh_spec = None;
            a.interfaces = vec![frame_iface];
            Some((a, None))
        }
        "floor" => {
            let mut a = box3d("Floor", [0.0, 0.0, -0.1], [10.0, 10.0, 0.2], [0.0; 3]);
            a.mesh_spec = None;
            let mut f = frame_iface;
            f.selectors = vec![GeomSelector::Nearest { point: [0.0, 0.0, 0.0] }];
            a.interfaces = vec![f];
            Some((a, None))
        }
        "conveyor" => {
            let mut a = box3d("Conveyor", [0.0, 0.0, 0.0], [2.0, 0.05, 0.5], [0.0; 3]);
            a.mesh_spec = None;
            a.interfaces = vec![frame_iface];
            Some((a, None))
        }
        "peri_solid" => {
            let mut a = box3d("Peridynamic Solid", [0.0, 0.0, 0.0], [0.2, 0.1, 0.1], [0.0; 3]);
            a.mesh_spec = None;
            a.interfaces = vec![GeomInterfaceDef {
                name: "region".into(),
                entity_kind: GeomEntityKind::Volume,
                selectors: vec![GeomSelector::Box {
                    min: [-0.15, -0.1, -0.1],
                    max: [-0.05, 0.1, 0.1],
                }],
                surface_only: false,
                frame_axis: None,
                default_domain: Some(Domain::Mech),
            }];
            Some((a, None))
        }
        "particle_cloud" => {
            let mut a = box3d("Particle Cloud Volume", [0.0, 0.0, 0.55], [0.4, 0.4, 0.5], [0.0; 3]);
            a.mesh_spec = None;
            Some((a, None))
        }
        "granular" => {
            let mut a = box3d("Granular Fill Volume", [0.0, 0.0, 0.2], [0.4, 0.4, 0.4], [0.0; 3]);
            a.mesh_spec = None;
            Some((a, None))
        }
        "ac_obstacle" => {
            let mut a = sphere("Acoustic Obstacle", [0.0, 0.0, 0.0], 0.5);
            a.mesh_spec = None;
            a.interfaces = vec![all_iface("surface", GeomEntityKind::Face, true, Some(Domain::Acoustic))];
            Some((a, None))
        }
        "ac_block" => {
            let mut a = box3d("Acoustic Block", [0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [0.0; 3]);
            a.mesh_spec = None;
            a.interfaces = box_face_interfaces(
                [0.5, 0.5, 0.5],
                [1.0, 1.0, 1.0],
                ["x min", "x max", "y min", "y max", "z min", "z max"],
                Some(Domain::Acoustic),
            );
            Some((a, None))
        }
        "cfd_domain" => {
            let mut a = box3d("CFD Domain", [0.0, 0.0, 0.0], [2.0, 1.0, 1.0], [0.0; 3]);
            a.mesh_spec = None;
            a.interfaces = box_face_interfaces(
                [0.0, 0.0, 0.0],
                [2.0, 1.0, 1.0],
                ["face x0", "face x1", "face y0", "face y1", "face z0", "face z1"],
                Some(Domain::Fluid),
            );
            Some((a, None))
        }
        "cfd_body" => {
            let mut a = box3d("CFD Body", [0.0, 0.0, 0.0], [0.2, 0.1, 0.1], [0.0; 3]);
            a.mesh_spec = None;
            Some((a, None))
        }
        "gas_rocket_nozzle" => {
            let mut a = if let Ok(g2) = crate::gas::nozzle::bell_geom(&crate::gas::nozzle::BellSpec::default()) {
                from_geom2d(&g2, "NozzleWall")
            } else {
                GeometryAsset {
                    id: 1,
                    name: "NozzleWall".into(),
                    dim: GeomDim::D2,
                    ..Default::default()
                }
            };
            a.mesh_spec = None;
            Some((a, Some("wall".into())))
        }
        _ => None,
    }
}
