//! Mechanical restraint of the `weld_process` workpiece from wired `fixed_support` components.
//!
//! The standalone weld solver meshes its own structured plate (`x in [0, Lx]`, `y in [-Ly/2, Ly/2]`,
//! `z in [-Lz, 0]`, plus bead layers above `z = 0`). A `fixed_support` wired to the workpiece part
//! restrains the nodes selected by the geometry interface it is wired to (plane, box, sphere,
//! brush, nearest-node and whole-body selectors), as a homogeneous Dirichlet condition
//! `u_i = 0` on the flagged translational components (`cx`, `cy`, `cz`) of the mechanical step.
//!
//! Frames: interface selectors are expressed in the frame of the part's geometry asset. The plate
//! mesh is aligned to that frame by its bounding box minimum corner,
//! `x_mesh = x_geom - lo_geom + lo_plate`, so a plate modelled anywhere in the geometry frame
//! maps onto the solver mesh.
//!
//! A restraint must remove all six rigid-body modes of the plate: the constraint matrix of the
//! pinned translations is checked against the rigid-body displacement field
//! `u(x) = t + omega x (x - c)` (the Gram matrix `G = sum r_k r_k^T` over pinned components must
//! have rank 6).

use crate::geom::{GeomSelector, ParamEnv};
use crate::model::{Component, Project, Value};
use crate::params::P;
use crate::topopt::map_extract::{find_wired_bcs, geom_asset_bounds_3d};
use crate::validate::analysis_map;
use std::collections::BTreeMap;

/// Result of resolving the `fixed_support` components wired to the workpiece.
#[derive(Default, Debug)]
pub(super) struct SupportScan {
    /// Names of every `fixed_support` wired to a workpiece part (resolved or not).
    pub wired: Vec<String>,
    /// Dirichlet components `(3 * node + axis, 0.0)` merged over all supports, sorted.
    pub dofs: Vec<(usize, f64)>,
    /// Number of distinct mesh nodes with at least one restrained component.
    pub n_nodes: usize,
    /// Problems found while resolving (unsupported selectors, empty selections, ...).
    pub notes: Vec<String>,
}

/// Node selector in the frame of the part geometry, independent of the source model type.
#[derive(Clone, Debug, PartialEq)]
enum Sel {
    Plane { point: [f64; 3], normal: [f64; 3], tol: f64 },
    Box { min: [f64; 3], max: [f64; 3] },
    Sphere { center: [f64; 3], r: f64 },
    Paint { pts: Vec<[f64; 3]>, r: f64 },
    Nearest([f64; 3]),
    All,
    /// Topology selector that has no meaning on the solver's own structured mesh.
    Unsupported(&'static str),
}

fn from_geom(s: &GeomSelector) -> Sel {
    match s {
        GeomSelector::Plane { point, normal, tol } => Sel::Plane { point: *point, normal: *normal, tol: *tol },
        GeomSelector::Box { min, max } => Sel::Box { min: *min, max: *max },
        GeomSelector::Sphere { center, radius } => Sel::Sphere { center: *center, r: radius.abs() },
        GeomSelector::Paint { pts, radius } => Sel::Paint { pts: pts.clone(), r: radius.abs() },
        GeomSelector::Nearest { point } => Sel::Nearest(*point),
        GeomSelector::All => Sel::All,
        GeomSelector::CadFace { .. } => Sel::Unsupported("CAD face"),
        GeomSelector::CadEdge { .. } => Sel::Unsupported("CAD edge"),
        GeomSelector::CadVertex { .. } => Sel::Unsupported("CAD vertex"),
        GeomSelector::Tangent { .. } | GeomSelector::TangentEdge { .. } => Sel::Unsupported("tangent chain"),
        GeomSelector::Region { .. } => Sel::Unsupported("region"),
        GeomSelector::FaceName { .. } => Sel::Unsupported("named face"),
    }
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Nodes of `pos` (positions already in the selector frame) picked by the union of `sels`.
/// `boundary`, when given, restricts the selection to flagged nodes (`surface_only` interfaces).
/// `diag` is the plate diagonal [m] used for the floating-point tolerances.
fn select_nodes(sels: &[Sel], pos: &[[f64; 3]], boundary: Option<&[bool]>, diag: f64) -> Vec<bool> {
    let eps = 1e-6 * diag.max(1e-9);
    let ok = |i: usize| boundary.is_none_or(|b| b[i]);
    let mut out = vec![false; pos.len()];
    for s in sels {
        match s {
            Sel::Plane { point, normal, tol } => {
                let nl = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
                if nl < 1e-12 {
                    continue;
                }
                let n = [normal[0] / nl, normal[1] / nl, normal[2] / nl];
                let tol = tol.abs().max(eps);
                for (i, p) in pos.iter().enumerate() {
                    let d = (p[0] - point[0]) * n[0] + (p[1] - point[1]) * n[1] + (p[2] - point[2]) * n[2];
                    if ok(i) && d.abs() <= tol {
                        out[i] = true;
                    }
                }
            }
            Sel::Box { min, max } => {
                for (i, p) in pos.iter().enumerate() {
                    let inside = (0..3).all(|k| p[k] >= min[k].min(max[k]) - eps && p[k] <= min[k].max(max[k]) + eps);
                    if ok(i) && inside {
                        out[i] = true;
                    }
                }
            }
            Sel::Sphere { center, r } => {
                for (i, p) in pos.iter().enumerate() {
                    if ok(i) && dist3(*p, *center) <= r + eps {
                        out[i] = true;
                    }
                }
            }
            Sel::Paint { pts, r } => {
                for (i, p) in pos.iter().enumerate() {
                    if ok(i) && pts.iter().any(|q| dist3(*p, *q) <= r + eps) {
                        out[i] = true;
                    }
                }
            }
            Sel::Nearest(q) => {
                let best = pos
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| ok(*i))
                    .min_by(|a, b| dist3(*a.1, *q).total_cmp(&dist3(*b.1, *q)));
                if let Some((i, _)) = best {
                    out[i] = true;
                }
            }
            Sel::All => {
                for (i, o) in out.iter_mut().enumerate() {
                    if ok(i) {
                        *o = true;
                    }
                }
            }
            Sel::Unsupported(_) => {}
        }
    }
    out
}

/// Nodes on the outer surface of the plate-and-bead mesh: on a face of the plate box
/// `[lo, hi]`, or above its top face (bead layers).
fn boundary_nodes(nodes: &[[f64; 3]], lo: [f64; 3], hi: [f64; 3], diag: f64) -> Vec<bool> {
    let eps = 1e-6 * diag.max(1e-9);
    nodes
        .iter()
        .map(|p| (0..3).any(|k| p[k] <= lo[k] + eps || p[k] >= hi[k] - eps) || p[2] > hi[2] + eps)
        .collect()
}

/// Value of a boolean attribute that may be driven by a case parameter (non-zero = true).
fn flag(p: &P<'_>, key: &str) -> bool {
    match p.get_opt(key) {
        Some(Value::Bool(b)) => b,
        Some(Value::Param(_) | Value::Num(_) | Value::Int(_)) => p.num(key).map(|v| v > 0.5).unwrap_or(false),
        _ => true,
    }
}

/// Collects the `fixed_support` components wired to `parts` and resolves them on the plate mesh.
///
/// `plate_lo` / `plate_hi` are the corners of the plate box of the solver mesh (without beads).
pub(super) fn collect(
    project: &Project,
    case: usize,
    parts: &[&Component],
    nodes: &[[f64; 3]],
    plate_lo: [f64; 3],
    plate_hi: [f64; 3],
) -> SupportScan {
    let mut scan = SupportScan::default();
    let diag = dist3(plate_lo, plate_hi).max(1e-9);
    let surface = boundary_nodes(nodes, plate_lo, plate_hi, diag);
    let env: ParamEnv = analysis_map::param_env(project, case);
    let mut fixed: BTreeMap<usize, [bool; 3]> = BTreeMap::new();

    for part in parts {
        let asset = part.geom.as_ref().and_then(|g| project.geometry(g.asset_id));
        let off = asset
            .and_then(|a| geom_asset_bounds_3d(a, &env))
            .map(|(lo, _)| [plate_lo[0] - lo[0], plate_lo[1] - lo[1], plate_lo[2] - lo[2]])
            .unwrap_or([0.0; 3]);
        let pos: Vec<[f64; 3]> = nodes.iter().map(|q| [q[0] - off[0], q[1] - off[1], q[2] - off[2]]).collect();

        for w in find_wired_bcs(project, part.id) {
            if w.comp.kind != "fixed_support" {
                continue;
            }
            let name = w.comp.name.clone();
            if !scan.wired.contains(&name) {
                scan.wired.push(name.clone());
            }
            let Some(gi) = &w.geom_iface else {
                scan.notes.push(format!(
                    "'{name}' is wired to '{}' of part '{}', which has no geometry-asset face selector (bind the part to a geometry with that interface); the support is not applied",
                    w.part_iface, part.name
                ));
                continue;
            };
            let sels: Vec<Sel> = gi.selectors.iter().map(from_geom).collect();
            if let Some(Sel::Unsupported(what)) = sels.iter().find(|s| matches!(s, Sel::Unsupported(_))) {
                scan.notes.push(format!(
                    "'{name}': {what} selectors of interface '{}' cannot be resolved on the weld solver mesh; use a plane, box, sphere, brush, nearest or all selector",
                    w.part_iface
                ));
            }
            let picked = select_nodes(&sels, &pos, gi.surface_only.then_some(surface.as_slice()), diag);
            let n_picked = picked.iter().filter(|&&b| b).count();
            if n_picked == 0 {
                scan.notes.push(format!(
                    "'{name}': interface '{}' of part '{}' selects no node of the weld mesh (check the selector against the plate geometry)",
                    w.part_iface, part.name
                ));
                continue;
            }
            let sp = P { comp: w.comp, project, case };
            let mask = [flag(&sp, "cx"), flag(&sp, "cy"), flag(&sp, "cz")];
            for (i, _) in picked.iter().enumerate().filter(|(_, b)| **b) {
                let e = fixed.entry(i).or_insert([false; 3]);
                for k in 0..3 {
                    e[k] |= mask[k];
                }
            }
        }
    }

    scan.n_nodes = fixed.values().filter(|m| m.iter().any(|&b| b)).count();
    for (&nid, m) in &fixed {
        for (k, &on) in m.iter().enumerate() {
            if on {
                scan.dofs.push((3 * nid + k, 0.0));
            }
        }
    }
    scan
}

/// Number of rigid-body modes (0..=6) of the plate that the restrained components `dofs`
/// (`3 * node + axis`) leave free.
pub(super) fn free_rigid_modes(nodes: &[[f64; 3]], dofs: &[(usize, f64)]) -> usize {
    if nodes.is_empty() {
        return 6;
    }
    let n = nodes.len() as f64;
    let c = nodes.iter().fold([0.0; 3], |a, p| [a[0] + p[0] / n, a[1] + p[1] / n, a[2] + p[2] / n]);
    let mut l = 0.0_f64;
    for p in nodes {
        l = l.max(dist3(*p, c));
    }
    let l = l.max(1e-9);
    // Rows of the pinned components over the six modes: three translations and three rotations
    // (rotation angles scaled by the plate half-size so every column is O(1)).
    let mut g = [[0.0_f64; 6]; 6];
    for &(dof, _) in dofs {
        let (nid, a) = (dof / 3, dof % 3);
        let Some(p) = nodes.get(nid) else { continue };
        let d = [(p[0] - c[0]) / l, (p[1] - c[1]) / l, (p[2] - c[2]) / l];
        let mut r = [0.0_f64; 6];
        r[a] = 1.0;
        // component a of (e_k x d), k != a, with (a, i, j) cyclic: (e_i x d)_a = +d_j, (e_j x d)_a = -d_i
        let (i, j) = ((a + 1) % 3, (a + 2) % 3);
        r[3 + i] = d[j];
        r[3 + j] = -d[i];
        for (x, row) in g.iter_mut().enumerate() {
            for (y, v) in row.iter_mut().enumerate() {
                *v += r[x] * r[y];
            }
        }
    }
    // Symmetric Gaussian elimination with a relative pivot threshold gives the rank of G.
    let scale = (0..6).map(|k| g[k][k]).fold(0.0_f64, f64::max);
    if scale <= 0.0 {
        return 6;
    }
    let tol = 1e-10 * scale;
    let mut rank = 0;
    let mut used = [false; 6];
    for _ in 0..6 {
        let mut piv = None;
        let mut best = tol;
        for k in 0..6 {
            if !used[k] && g[k][k].abs() > best {
                best = g[k][k].abs();
                piv = Some(k);
            }
        }
        let Some(k) = piv else { break };
        used[k] = true;
        rank += 1;
        let pk = g[k][k];
        for x in 0..6 {
            if x == k {
                continue;
            }
            let f = g[x][k] / pk;
            for y in 0..6 {
                g[x][y] -= f * g[k][y];
            }
        }
    }
    6 - rank
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(nx: usize, ny: usize, nz: usize, lx: f64, ly: f64, lz: f64) -> Vec<[f64; 3]> {
        let mut v = Vec::new();
        for k in 0..=nz {
            for j in 0..=ny {
                for i in 0..=nx {
                    v.push([
                        lx * i as f64 / nx as f64,
                        -0.5 * ly + ly * j as f64 / ny as f64,
                        -lz + lz * k as f64 / nz as f64,
                    ]);
                }
            }
        }
        v
    }

    #[test]
    fn plane_selector_picks_the_end_face() {
        let nodes = grid(4, 2, 1, 0.08, 0.04, 0.006);
        let sel = [Sel::Plane { point: [0.0, 0.0, 0.0], normal: [-1.0, 0.0, 0.0], tol: 1e-6 }];
        let m = select_nodes(&sel, &nodes, None, 0.09);
        assert_eq!(m.iter().filter(|&&b| b).count(), 3 * 2);
        assert!(nodes.iter().zip(&m).all(|(p, &b)| b == (p[0].abs() < 1e-12)));
    }

    #[test]
    fn surface_only_box_skips_interior_nodes() {
        let nodes = grid(4, 4, 4, 0.08, 0.04, 0.04);
        let lo = [-1.0; 3];
        let hi = [1.0; 3];
        let surf = boundary_nodes(&nodes, [0.0, -0.02, -0.04], [0.08, 0.02, 0.0], 0.1);
        let all = select_nodes(&[Sel::Box { min: lo, max: hi }], &nodes, None, 0.1);
        let sfc = select_nodes(&[Sel::Box { min: lo, max: hi }], &nodes, Some(&surf), 0.1);
        assert_eq!(all.iter().filter(|&&b| b).count(), 125);
        assert_eq!(sfc.iter().filter(|&&b| b).count(), 125 - 27);
    }

    #[test]
    fn rigid_body_modes_counted() {
        let nodes = grid(4, 2, 1, 0.08, 0.04, 0.006);
        let pin = |idx: &[usize], axes: &[usize]| -> Vec<(usize, f64)> {
            idx.iter().flat_map(|&i| axes.iter().map(move |&a| (3 * i + a, 0.0))).collect()
        };
        // clamped end face: all six modes removed
        let face: Vec<usize> = (0..nodes.len()).filter(|&i| nodes[i][0].abs() < 1e-12).collect();
        assert_eq!(free_rigid_modes(&nodes, &pin(&face, &[0, 1, 2])), 0);
        // a single pinned node leaves the three rotations
        assert_eq!(free_rigid_modes(&nodes, &pin(&[0], &[0, 1, 2])), 3);
        // end face pinned in x only: translation x and rotations about y and z are removed (the face spans y and
        // z), translations y, z and the rotation about x stay free
        let free = free_rigid_modes(&nodes, &pin(&face, &[0]));
        assert_eq!(free, 3);
        // nothing pinned
        assert_eq!(free_rigid_modes(&nodes, &[]), 6);
    }

    // ---------------------------------------------------------------------------------------------
    // End-to-end: a wired fixed_support restrains the weld plate and takes precedence over clamp_mode
    // ---------------------------------------------------------------------------------------------

    use crate::am::{WELD_PROCESS, run_am_components};
    use crate::geom::{
        BoolOpOrMod, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeometryAsset, ParamNum,
    };
    use crate::model::StudyKind;
    use std::sync::atomic::AtomicBool;

    const LX: f64 = 0.060;
    const LY: f64 = 0.030;
    const LZ: f64 = 0.006;
    /// The plate is modelled away from the origin: selectors live in this geometry frame.
    const GEOM_LO: [f64; 3] = [0.100, 0.020, 0.050];

    fn num3(v: [f64; 3]) -> [ParamNum; 3] {
        v.map(ParamNum::Num)
    }

    fn plane_iface(name: &str, point: [f64; 3], normal: [f64; 3]) -> GeomInterfaceDef {
        GeomInterfaceDef {
            name: name.into(),
            entity_kind: GeomEntityKind::Face,
            selectors: vec![GeomSelector::Plane { point, normal, tol: 1e-6 }],
            surface_only: true,
            frame_axis: None,
            default_domain: None,
        }
    }

    /// Plate part + `weld_process` (+ one `fixed_support` per entry of `supports`, wired to the named plate
    /// interface), returning the project and the weld component name.
    fn weld_project(clamp: &str, supports: &[&str]) -> Project {
        let mut p = Project::default();
        p.study.kind = StudyKind::Transient;
        let plate = p.add("fe_solid", [0.0, 0.0]);
        let asset = GeometryAsset {
            name: "WeldCoupon".into(),
            dim: GeomDim::D3,
            features: vec![GeomFeature {
                id: 0,
                name: String::new(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Box {
                    center: num3([GEOM_LO[0] + 0.5 * LX, GEOM_LO[1] + 0.5 * LY, GEOM_LO[2] + 0.5 * LZ]),
                    size: num3([LX, LY, LZ]),
                    rot_deg: num3([0.0; 3]),
                },
            }],
            interfaces: vec![
                GeomInterfaceDef {
                    name: "plate".into(),
                    entity_kind: GeomEntityKind::Volume,
                    selectors: vec![GeomSelector::All],
                    surface_only: false,
                    frame_axis: None,
                    default_domain: None,
                },
                plane_iface("x_min", [GEOM_LO[0], 0.0, 0.0], [-1.0, 0.0, 0.0]),
                plane_iface("x_max", [GEOM_LO[0] + LX, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
            ..Default::default()
        };
        let aid = p.add_geometry(asset);
        p.bind_geometry(plate, aid, None, None);
        let weld = p.add(WELD_PROCESS, [200.0, 0.0]);
        {
            let c = p.comp_mut(weld).unwrap();
            c.name = "Weld".into();
            for (k, v) in [
                ("material", Value::Choice("S355 structural steel".into())),
                ("elem_kind", Value::Choice("Hex8".into())),
                ("bead_birth", Value::Bool(false)),
                ("nx", Value::Int(8)),
                ("ny", Value::Int(4)),
                ("nz", Value::Int(2)),
                ("power", Value::Num(1800.0)),
                ("eta", Value::Num(0.80)),
                ("speed", Value::Num(0.015)),
                ("clamp_mode", Value::Choice(clamp.into())),
                ("t_cool", Value::Num(1.0)),
                ("dt", Value::Num(0.5)),
                ("record_frames", Value::Bool(false)),
            ] {
                c.params.insert(k.into(), v);
            }
        }
        assert!(p.connect((plate, "plate"), (weld, "part")));
        for (i, iface) in supports.iter().enumerate() {
            let s = p.add("fixed_support", [-100.0, 100.0 * i as f32]);
            assert!(p.connect((s, "to"), (plate, iface)), "support must connect to plate interface {iface}");
        }
        p
    }

    fn run_weld(p: &Project) -> (f64, Vec<String>) {
        let mut res = crate::run::empty_result(p, 0);
        let mut log = Vec::new();
        run_am_components(p, 0, &mut res, &AtomicBool::new(false), &mut |_| {}, &mut |s| log.push(s)).unwrap();
        let d = res.metrics.iter().find(|m| m.0 == "Weld" && m.1 == "max_distortion").map(|m| m.2).unwrap();
        (d, log)
    }

    #[test]
    fn wired_fixed_support_restrains_the_weld_plate() {
        let cant = "Cantilever (x=0 fixed)";
        let ends = "Ends clamped";

        // nodes of the supported faces: unit-test the resolver on the solver mesh (geometry frame offset included)
        let p = weld_project(cant, &["x_min", "x_max"]);
        let plate = p.components.iter().find(|c| c.kind == "fe_solid").unwrap();
        let mesh = crate::am::WeldMesh3d::structured_hex8_plate(LX, LY, LZ, 8, 4, 2);
        let scan = collect(&p, 0, &[plate], &mesh.nodes, [0.0, -0.5 * LY, -LZ], [LX, 0.5 * LY, 0.0]);
        assert_eq!(scan.wired.len(), 2);
        assert!(scan.notes.is_empty(), "{:?}", scan.notes);
        assert_eq!(scan.n_nodes, 2 * 5 * 3, "two end faces of 5 x 3 nodes");
        assert_eq!(scan.dofs.len(), 3 * scan.n_nodes);
        for &(dof, v) in &scan.dofs {
            let x = mesh.nodes[dof / 3][0];
            assert!(x.abs() < 1e-12 || (x - LX).abs() < 1e-12, "supported node off the end faces: x = {x}");
            assert_eq!(v, 0.0);
        }
        assert_eq!(free_rigid_modes(&mesh.nodes, &scan.dofs), 0);

        // the support takes precedence over clamp_mode: one end support behaves as the cantilever
        let (d_cant, _) = run_weld(&weld_project(cant, &[]));
        let (d_ends, _) = run_weld(&weld_project(ends, &[]));
        let (d_one, log_one) = run_weld(&weld_project(ends, &["x_min"]));
        let (d_two, _) = run_weld(&weld_project(cant, &["x_min", "x_max"]));
        assert!(d_ends > 0.0 && d_ends < d_cant, "legacy: ends clamped {d_ends:.3e} vs cantilever {d_cant:.3e}");
        assert!((d_one - d_cant).abs() <= 1e-9 * d_cant, "x_min support {d_one:.6e} vs cantilever {d_cant:.6e}");
        assert!(log_one.iter().any(|l| l.contains("clamp_mode") && l.contains("ignored")), "{log_one:?}");
        // supports on both end faces reproduce the legacy "Ends clamped" restraint and distort less than one end
        assert!((d_two - d_ends).abs() <= 1e-9 * d_ends, "two supports {d_two:.6e} vs ends clamped {d_ends:.6e}");
        assert!(d_two < d_one);
    }
}
