//! Finite element parts: geometry (primitives with boolean operations, imported surface or
//! volume meshes), meshing (element type, order, size, growth rate) and connection areas
//! (painted or explicitly selected node sets) that become interfaces on the model map.
//!
//! * [`geom`] — CSG signed distance functions and triangle surfaces
//! * [`mesh1d`], [`mesh2d`], [`mesh3d`] — meshers for lines, planar shells and solids
//! * [`external`] — out-of-process external CLI meshers (Gmsh, TetGen, custom CLI)
//! * [`io`] — STL / OBJ / Gmsh / Abaqus / TetGen import
//! * [`select`] — tangent-chain and surface-patch selection of connection areas
//! * [`patch`] — surface patches of imported solids (B-rep faces, groups, smooth regions)
//! * [`cache`] — per-key lazily computed caches
//! * [`quality`] — element quality metrics and histograms (aspect ratio, skewness, orthogonal quality, Jacobian, ...)
//! * [`sizing`], [`amr`] — curvature / proximity / singularity size fields, Rivara bisection and error indicators
//! * [`inflation`], [`sweep`] — boundary-layer prism / quad layers and swept hexahedral meshes
//! * [`periodic`], [`vtopo`] — periodic face matching and virtual topology (merged faces)
//! * [`meshops`] — the options of the above stored with the mesh settings and applied to a finished mesh

pub mod abaqus;
pub mod amr;
pub mod cache;
pub mod deck;
pub mod defs;
pub mod electro;
pub mod external;
pub mod geom;
pub mod implicit_mesh;
pub mod inflation;
pub mod io;
pub mod mesh1d;
pub mod mesh2d;
pub mod mesh3d;
pub mod meshops;
pub mod nastran;
pub mod params;
pub mod patch;
pub mod periodic;
pub mod quality;
pub mod select;
pub mod sizing;
pub mod sweep;
pub mod vtopo;

pub use defs::{channel_notes, defs, specific_help};
pub use patch::{PatchInfo, PatchOrigin, SurfKind};
pub use select::{
    CadFaceId, DEFAULT_CREASE_ANGLE, DEFAULT_TANGENT_ANGLE, IMPORT_PATCH_BASE, Picked, SelCache, SurfaceGraph,
    WHOLE_PATCH_COVER,
};

use geom::{V3, add, cross, dist, dot, scale, sub, unit};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PartDim {
    /// beams, cables, trusses, springs
    Line,
    /// shells
    Shell,
    /// solids
    Solid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoolOp {
    Union,
    Subtract,
    Intersect,
}

impl BoolOp {
    pub const ALL: [BoolOp; 3] = [BoolOp::Union, BoolOp::Subtract, BoolOp::Intersect];
    pub fn name(self) -> &'static str {
        match self {
            BoolOp::Union => "∪ add",
            BoolOp::Subtract => "∖ subtract",
            BoolOp::Intersect => "∩ intersect",
        }
    }
}

/// Geometric primitive (or imported geometry) of a part.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum Shape {
    // ---- solids (3D)
    Box {
        center: V3,
        size: V3,
        rot: V3,
    },
    Sphere {
        center: V3,
        r: f64,
    },
    Cylinder {
        a: V3,
        b: V3,
        r: f64,
    },
    Cone {
        a: V3,
        b: V3,
        ra: f64,
        rb: f64,
    },
    Torus {
        center: V3,
        axis: V3,
        major: f64,
        minor: f64,
    },
    Ellipsoid {
        center: V3,
        semi: V3,
    },
    /// Closed triangle surface (STL / OBJ export of a CAD model, or a STEP / IGES / BREP file),
    /// usable in booleans. Its surface is divided into patches that areas can select by number
    /// ([`Selector::CadFace`]): the B-rep faces of a CAD file, the groups of an OBJ / STL file, or
    /// for other STL / OBJ the smooth regions bounded by edges that turn by more than `crease`
    /// degrees (see [`patch`]).
    SurfaceMesh {
        path: String,
        scale: f64,
        offset: V3,
        #[serde(default = "default_crease")]
        crease: f64,
    },
    /// Ready-made volume mesh (Gmsh .msh, Abaqus .inp, TetGen); replaces the mesher.
    VolumeMesh {
        path: String,
        scale: f64,
        offset: V3,
    },
    // ---- planar regions (2D, in the part plane's u-v coordinates)
    Rect {
        center: [f64; 2],
        size: [f64; 2],
        angle: f64,
    },
    Circle {
        center: [f64; 2],
        r: f64,
    },
    Ellipse {
        center: [f64; 2],
        semi: [f64; 2],
        angle: f64,
    },
    Polygon {
        pts: Vec<[f64; 2]>,
    },
    /// Triangulated (possibly curved) shell surface from STL / OBJ.
    ShellMesh {
        path: String,
        scale: f64,
        offset: V3,
    },
    // ---- curves (1D)
    Line {
        a: V3,
        b: V3,
    },
    /// Circular arc around `axis` through `center`, starting at `start`, sweeping `angle` degrees.
    Arc {
        center: V3,
        start: V3,
        axis: V3,
        angle: f64,
    },
    Polyline {
        pts: Vec<V3>,
    },
    Helix {
        center: V3,
        axis: V3,
        radius: f64,
        pitch: f64,
        turns: f64,
    },
    /// Polyline read from a CSV / text file of x, y, z rows.
    PointsFile {
        path: String,
        scale: f64,
        offset: V3,
    },
}

impl Shape {
    pub fn name(&self) -> &'static str {
        match self {
            Shape::Box { .. } => "Box",
            Shape::Sphere { .. } => "Sphere",
            Shape::Cylinder { .. } => "Cylinder",
            Shape::Cone { .. } => "Cone / frustum",
            Shape::Torus { .. } => "Torus",
            Shape::Ellipsoid { .. } => "Ellipsoid",
            Shape::SurfaceMesh { .. } => "Imported surface (STL / OBJ / STEP / IGES)",
            Shape::VolumeMesh { .. } => "Imported volume mesh",
            Shape::Rect { .. } => "Rectangle",
            Shape::Circle { .. } => "Circle",
            Shape::Ellipse { .. } => "Ellipse",
            Shape::Polygon { .. } => "Polygon",
            Shape::ShellMesh { .. } => "Imported shell surface (STL/OBJ)",
            Shape::Line { .. } => "Line",
            Shape::Arc { .. } => "Arc",
            Shape::Polyline { .. } => "Polyline",
            Shape::Helix { .. } => "Helix",
            Shape::PointsFile { .. } => "Points from file (CSV)",
        }
    }

    /// Default shapes that can be added to a part of the given dimension.
    pub fn templates(dim: PartDim) -> Vec<Shape> {
        match dim {
            PartDim::Solid => vec![
                Shape::Box { center: [0.0; 3], size: [0.2, 0.1, 0.1], rot: [0.0; 3] },
                Shape::Sphere { center: [0.0; 3], r: 0.05 },
                Shape::Cylinder { a: [0.0, 0.0, -0.05], b: [0.0, 0.0, 0.05], r: 0.03 },
                Shape::Cone { a: [0.0, 0.0, 0.0], b: [0.0, 0.0, 0.1], ra: 0.05, rb: 0.02 },
                Shape::Torus { center: [0.0; 3], axis: [0.0, 0.0, 1.0], major: 0.1, minor: 0.02 },
                Shape::Ellipsoid { center: [0.0; 3], semi: [0.1, 0.05, 0.03] },
                Shape::SurfaceMesh { path: String::new(), scale: 1.0, offset: [0.0; 3], crease: DEFAULT_CREASE_ANGLE },
                Shape::VolumeMesh { path: String::new(), scale: 1.0, offset: [0.0; 3] },
            ],
            PartDim::Shell => vec![
                Shape::Rect { center: [0.0; 2], size: [1.0, 0.5], angle: 0.0 },
                Shape::Circle { center: [0.0; 2], r: 0.1 },
                Shape::Ellipse { center: [0.0; 2], semi: [0.2, 0.1], angle: 0.0 },
                Shape::Polygon { pts: vec![[0.0, 0.0], [0.5, 0.0], [0.5, 0.3], [0.0, 0.5]] },
                Shape::ShellMesh { path: String::new(), scale: 1.0, offset: [0.0; 3] },
            ],
            PartDim::Line => vec![
                Shape::Line { a: [0.0; 3], b: [1.0, 0.0, 0.0] },
                Shape::Arc { center: [0.0; 3], start: [0.5, 0.0, 0.0], axis: [0.0, 0.0, 1.0], angle: 90.0 },
                Shape::Polyline { pts: vec![[0.0; 3], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]] },
                Shape::Helix { center: [0.0; 3], axis: [0.0, 0.0, 1.0], radius: 0.05, pitch: 0.02, turns: 5.0 },
                Shape::PointsFile { path: String::new(), scale: 1.0, offset: [0.0; 3] },
            ],
        }
    }

    pub fn is_import(&self) -> bool {
        matches!(
            self,
            Shape::SurfaceMesh { .. } | Shape::VolumeMesh { .. } | Shape::ShellMesh { .. } | Shape::PointsFile { .. }
        )
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Feature {
    pub op: BoolOp,
    pub shape: Shape,
}

/// Placement of a planar shell: u-v coordinates map to origin + R·(u, v, 0).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plane {
    pub origin: V3,
    /// Euler angles (deg, X then Y then Z)
    pub rot: V3,
}

impl Default for Plane {
    fn default() -> Self {
        Plane { origin: [0.0; 3], rot: [0.0; 3] }
    }
}

impl Plane {
    pub fn to_world(&self, uv: [f64; 2]) -> V3 {
        let r = geom::rot_matrix(self.rot);
        add(self.origin, geom::mat_vec(r, [uv[0], uv[1], 0.0]))
    }
    pub fn normal(&self) -> V3 {
        geom::mat_vec(geom::rot_matrix(self.rot), [0.0, 0.0, 1.0])
    }
}

/// How the nodes of a connection area are chosen.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum Selector {
    /// Nodes within `radius` of painted points (brush strokes on the mesh).
    Paint {
        pts: Vec<V3>,
        radius: f64,
    },
    /// Explicit node numbers of the current mesh.
    Nodes {
        ids: Vec<u32>,
    },
    Box {
        min: V3,
        max: V3,
    },
    Sphere {
        center: V3,
        r: f64,
    },
    /// Nodes within `tol` of the plane through `point` with `normal`.
    Plane {
        point: V3,
        normal: V3,
        tol: f64,
    },
    /// The node nearest to a point.
    Nearest {
        point: V3,
    },
    /// Every node (or every boundary node of a solid).
    All,
    /// Tangent chain on the surface: the facets (solids: boundary facets, shells: elements)
    /// reachable from the facet nearest to `seed` across shared edges, while neighbouring facet
    /// normals differ by less than `angle` degrees. Evaluated on every mesh, so it survives
    /// remeshing (see [`select`]).
    Tangent {
        seed: V3,
        angle: f64,
    },
    /// Tangent chain of edges from the edge nearest to `seed`, turning by less than `angle`
    /// degrees at every node. Solids follow crease edges (dihedral angle above `crease` degrees),
    /// shells their outline, lines their elements.
    TangentEdge {
        seed: V3,
        angle: f64,
        #[serde(default = "default_crease")]
        crease: f64,
    },
    /// One surface patch of an imported solid (or shell): `feature` is the index of the
    /// imported-surface feature in the part, `face` the patch number of the import: the B-rep face
    /// of a STEP / IGES / BREP file, the group of an OBJ / STL file, or the smooth region of other
    /// STL / OBJ files (see [`patch`]; [`select::import_patches`] lists them). Parts without an
    /// imported surface select nothing. (The name is from the CAD-only first version; stored files
    /// keep it.)
    CadFace {
        feature: u32,
        face: u32,
    },
}

fn default_crease() -> f64 {
    DEFAULT_CREASE_ANGLE
}

impl Selector {
    pub fn name(&self) -> &'static str {
        match self {
            Selector::Paint { .. } => "Painted",
            Selector::Nodes { .. } => "Node list",
            Selector::Box { .. } => "Inside box",
            Selector::Sphere { .. } => "Inside sphere",
            Selector::Plane { .. } => "On plane",
            Selector::Nearest { .. } => "Nearest node to point",
            Selector::All => "All nodes",
            Selector::Tangent { .. } => "Tangent chain",
            Selector::TangentEdge { .. } => "Edge chain",
            Selector::CadFace { .. } => "Surface patch",
        }
    }
}

/// Named node set through which the part connects to other objects (one interface per area).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Area {
    pub name: String,
    pub sel: Vec<Selector>,
    /// solids: restrict to nodes on the outer surface
    #[serde(default = "yes")]
    pub surface_only: bool,
}

fn yes() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FePart {
    pub dim: PartDim,
    pub features: Vec<Feature>,
    #[serde(default)]
    pub plane: Plane,
    #[serde(default)]
    pub areas: Vec<Area>,
}

// ------------------------------------------------------------------ element catalog

/// Element shapes produced by the meshers (Chrono node ordering).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ElemShape {
    #[default]
    Seg2,
    /// 3-node segment: end, end, middle
    Seg3,
    Tri3,
    /// 3 corners then mid-edges 01 12 20
    Tri6,
    Quad4,
    /// 4 corners then mid-edges 01 12 23 30
    Quad8,
    Tet4,
    /// corners then mid-edges 01 12 20 03 13 23
    Tet10,
    Hex8,
    /// corners then mid-edges 01 12 23 30 45 56 67 74 04 15 26 37
    Hex20,
}

impl ElemShape {
    pub fn n_nodes(self) -> usize {
        match self {
            ElemShape::Seg2 => 2,
            ElemShape::Seg3 => 3,
            ElemShape::Tri3 => 3,
            ElemShape::Tri6 => 6,
            ElemShape::Quad4 => 4,
            ElemShape::Quad8 => 8,
            ElemShape::Tet4 => 4,
            ElemShape::Tet10 => 10,
            ElemShape::Hex8 => 8,
            ElemShape::Hex20 => 20,
        }
    }
    pub fn n_corners(self) -> usize {
        match self {
            ElemShape::Seg2 | ElemShape::Seg3 => 2,
            ElemShape::Tri3 | ElemShape::Tri6 => 3,
            ElemShape::Quad4 | ElemShape::Quad8 | ElemShape::Tet4 | ElemShape::Tet10 => 4,
            ElemShape::Hex8 | ElemShape::Hex20 => 8,
        }
    }
    pub fn dim(self) -> usize {
        match self {
            ElemShape::Seg2 | ElemShape::Seg3 => 1,
            ElemShape::Tri3 | ElemShape::Tri6 | ElemShape::Quad4 | ElemShape::Quad8 => 2,
            _ => 3,
        }
    }
    pub fn linear(self) -> ElemShape {
        match self {
            ElemShape::Seg3 => ElemShape::Seg2,
            ElemShape::Tri6 => ElemShape::Tri3,
            ElemShape::Quad8 => ElemShape::Quad4,
            ElemShape::Tet10 => ElemShape::Tet4,
            ElemShape::Hex20 => ElemShape::Hex8,
            s => s,
        }
    }
    /// Corner-node faces (3D) or edges (2D), outward for positively oriented elements.
    pub fn faces(self) -> &'static [&'static [usize]] {
        match self.linear() {
            ElemShape::Tet4 => &[&[1, 2, 3], &[0, 3, 2], &[0, 1, 3], &[0, 2, 1]],
            ElemShape::Hex8 => {
                &[&[0, 3, 2, 1], &[4, 5, 6, 7], &[0, 1, 5, 4], &[1, 2, 6, 5], &[2, 3, 7, 6], &[3, 0, 4, 7]]
            }
            ElemShape::Tri3 => &[&[0, 1], &[1, 2], &[2, 0]],
            ElemShape::Quad4 => &[&[0, 1], &[1, 2], &[2, 3], &[3, 0]],
            _ => &[&[0], &[1]],
        }
    }
    /// Corner-index pairs of the edges carrying mid nodes, in mid-node order.
    pub fn mid_edges(self) -> &'static [[usize; 2]] {
        match self {
            ElemShape::Seg3 => &[[0, 1]],
            ElemShape::Tri6 => &[[0, 1], [1, 2], [2, 0]],
            ElemShape::Quad8 => &[[0, 1], [1, 2], [2, 3], [3, 0]],
            ElemShape::Tet10 => &[[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]],
            ElemShape::Hex20 => {
                &[[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]]
            }
            _ => &[],
        }
    }
}

/// One finite element type of Chrono::FEA that a part can be meshed with.
#[derive(Clone, Copy, Debug)]
pub struct ElemInfo {
    /// label used in the attribute editor
    pub label: &'static str,
    pub chrono: &'static str,
    pub dim: PartDim,
    pub shape: ElemShape,
    /// element code passed to the bridge (`omp_fe_part_add`)
    pub code: i32,
}

pub const ELEMENTS: &[ElemInfo] = &[
    ElemInfo { label: "Euler beam", chrono: "ChElementBeamEuler", dim: PartDim::Line, shape: ElemShape::Seg2, code: 0 },
    ElemInfo {
        label: "IGA beam (Cosserat rod)",
        chrono: "ChElementBeamIGA",
        dim: PartDim::Line,
        shape: ElemShape::Seg2,
        code: 1,
    },
    ElemInfo {
        label: "Tapered Timoshenko beam",
        chrono: "ChElementBeamTaperedTimoshenko",
        dim: PartDim::Line,
        shape: ElemShape::Seg2,
        code: 2,
    },
    ElemInfo {
        label: "Tapered Timoshenko beam (FPM)",
        chrono: "ChElementBeamTaperedTimoshenkoFPM",
        dim: PartDim::Line,
        shape: ElemShape::Seg2,
        code: 3,
    },
    ElemInfo {
        label: "ANCF beam 3243",
        chrono: "ChElementBeamANCF_3243",
        dim: PartDim::Line,
        shape: ElemShape::Seg2,
        code: 4,
    },
    ElemInfo {
        label: "ANCF beam 3333",
        chrono: "ChElementBeamANCF_3333",
        dim: PartDim::Line,
        shape: ElemShape::Seg3,
        code: 5,
    },
    ElemInfo { label: "ANCF cable", chrono: "ChElementCableANCF", dim: PartDim::Line, shape: ElemShape::Seg2, code: 6 },
    ElemInfo { label: "Truss bar", chrono: "ChElementBar", dim: PartDim::Line, shape: ElemShape::Seg2, code: 7 },
    ElemInfo { label: "Spring-damper", chrono: "ChElementSpring", dim: PartDim::Line, shape: ElemShape::Seg2, code: 8 },
    ElemInfo {
        label: "Reissner shell (4-node)",
        chrono: "ChElementShellReissner4",
        dim: PartDim::Shell,
        shape: ElemShape::Quad4,
        code: 20,
    },
    ElemInfo {
        label: "ANCF shell 3423 (4-node)",
        chrono: "ChElementShellANCF_3423",
        dim: PartDim::Shell,
        shape: ElemShape::Quad4,
        code: 21,
    },
    ElemInfo {
        label: "ANCF shell 3443 (4-node)",
        chrono: "ChElementShellANCF_3443",
        dim: PartDim::Shell,
        shape: ElemShape::Quad4,
        code: 22,
    },
    ElemInfo {
        label: "ANCF shell 3833 (8-node)",
        chrono: "ChElementShellANCF_3833",
        dim: PartDim::Shell,
        shape: ElemShape::Quad8,
        code: 23,
    },
    ElemInfo {
        label: "BST thin shell (triangle)",
        chrono: "ChElementShellBST",
        dim: PartDim::Shell,
        shape: ElemShape::Tri3,
        code: 24,
    },
    ElemInfo {
        label: "Tetra 4 (corotational)",
        chrono: "ChElementTetraCorot_4",
        dim: PartDim::Solid,
        shape: ElemShape::Tet4,
        code: 40,
    },
    ElemInfo {
        label: "Tetra 10 (corotational)",
        chrono: "ChElementTetraCorot_10",
        dim: PartDim::Solid,
        shape: ElemShape::Tet10,
        code: 41,
    },
    ElemInfo {
        label: "Hexa 8 (corotational)",
        chrono: "ChElementHexaCorot_8",
        dim: PartDim::Solid,
        shape: ElemShape::Hex8,
        code: 42,
    },
    ElemInfo {
        label: "Hexa 20 (corotational)",
        chrono: "ChElementHexaCorot_20",
        dim: PartDim::Solid,
        shape: ElemShape::Hex20,
        code: 43,
    },
    ElemInfo {
        label: "Hexa ANCF 3813",
        chrono: "ChElementHexaANCF_3813",
        dim: PartDim::Solid,
        shape: ElemShape::Hex8,
        code: 44,
    },
    ElemInfo {
        label: "Hexa ANCF 3813_9",
        chrono: "ChElementHexaANCF_3813_9",
        dim: PartDim::Solid,
        shape: ElemShape::Hex8,
        code: 45,
    },
    ElemInfo {
        label: "Hexa ANCF 3843",
        chrono: "ChElementHexaANCF_3843",
        dim: PartDim::Solid,
        shape: ElemShape::Hex8,
        code: 46,
    },
    ElemInfo {
        label: "Tetra 4_P (scalar field)",
        chrono: "ChElementTetraCorot_4_P",
        dim: PartDim::Solid,
        shape: ElemShape::Tet4,
        code: 47,
    },
];

pub fn elem_info(label: &str) -> Option<&'static ElemInfo> {
    ELEMENTS.iter().find(|e| e.label == label)
}

pub fn element_labels(dim: PartDim) -> Vec<&'static str> {
    ELEMENTS.iter().filter(|e| e.dim == dim).map(|e| e.label).collect()
}

// ------------------------------------------------------------------ mesh

/// Boundary facet: face of a solid element, edge of a shell element, or end of a line.
#[derive(Clone, Debug, PartialEq)]
pub struct BFace {
    pub elem: u32,
    pub face: u8,
    /// all nodes of the facet (corners first)
    pub nodes: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub nodes: Vec<V3>,
    pub elems: Vec<Vec<u32>>,
    pub shape: ElemShape,
    pub bfaces: Vec<BFace>,
    pub boundary: Vec<bool>,
    /// shells: unit normal per node; lines: unit tangent per node
    pub normals: Vec<V3>,
    pub tris: Vec<[u32; 3]>,
    pub lines: Vec<[u32; 2]>,
    pub warnings: Vec<String>,
    /// fraction of surface nodes off the true surface (jagged boundary; 0 for exact meshes)
    pub jagged: f64,
    /// surface patch of each boundary facet (in `bfaces` order; `u32::MAX` where unknown): solids: a
    /// face, side or cap of a CSG primitive (`geom::Solid` patches); shells: a side, arc or circle of
    /// the outline. Set by the meshers after the last `finalize`, which clears it.
    pub face_patch: Vec<u32>,
    /// Patch of the imported surface each surface facet lies on (solids: in `bfaces` order, shells:
    /// in `elems` order), see [`patch`]; empty if the part has no imported surface, `None` for
    /// facets on no patch of the import (e.g. a hole cut by a primitive). Set by [`mesh`].
    pub cad_face: Vec<Option<CadFaceId>>,
    /// cached surface graph and topological selections (see [`select`])
    pub cache: SelCache,
    /// Multi-region ID per element (0 for single-region parts; length matches `elems`).
    pub elem_region: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshParams {
    pub shape: ElemShape,
    pub size: f64,
    pub min_size: f64,
    pub growth: f64,
}

#[derive(Clone, Copy)]
enum RegionFacetFilter {
    All,
    ForRegion(u32),
    Between(u32, u32),
}

impl Mesh {
    /// Number of mesh nodes.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of finite elements in the mesh.
    #[inline]
    pub fn elem_count(&self) -> usize {
        self.elems.len()
    }

    /// Borrowed node-index slice of element `idx` (panics if `idx >= self.elem_count()`).
    #[inline]
    pub fn elem_nodes(&self, idx: usize) -> &[u32] {
        &self.elems[idx]
    }

    /// Checked borrowed node-index slice of element `idx`.
    #[inline]
    pub fn get_elem_nodes(&self, idx: usize) -> Option<&[u32]> {
        self.elems.get(idx).map(Vec::as_slice)
    }

    /// Exact-size iterator over element node-index slices without exposing `Vec<Vec<u32>>`.
    #[inline]
    pub fn elem_nodes_iter(&self) -> impl ExactSizeIterator<Item = &[u32]> + '_ {
        self.elems.iter().map(Vec::as_slice)
    }

    /// Number of boundary facets.
    #[inline]
    pub fn bface_count(&self) -> usize {
        self.bfaces.len()
    }

    /// Borrowed node-index slice of boundary facet `idx`.
    #[inline]
    pub fn bface_nodes(&self, idx: usize) -> &[u32] {
        &self.bfaces[idx].nodes
    }

    /// Packs element connectivity into a flat CSR `(offsets, indices)` view (`offsets.len() == elem_count() + 1`).
    pub fn elems_csr(&self) -> (Vec<usize>, Vec<u32>) {
        let total: usize = self.elems.iter().map(Vec::len).sum();
        let mut offsets = Vec::with_capacity(self.elems.len() + 1);
        let mut indices = Vec::with_capacity(total);
        offsets.push(0);
        for e in &self.elems {
            indices.extend_from_slice(e);
            offsets.push(indices.len());
        }
        (offsets, indices)
    }

    /// Approximate heap byte footprint of this mesh (used by the byte-budgeted mesh cache).
    pub fn approx_bytes(&self) -> usize {
        let elems_inner: usize = self.elems.iter().map(|e| e.capacity() * std::mem::size_of::<u32>()).sum();
        let bfaces_inner: usize = self.bfaces.iter().map(|b| b.nodes.capacity() * std::mem::size_of::<u32>()).sum();
        let warnings_inner: usize = self.warnings.iter().map(String::capacity).sum();
        std::mem::size_of::<Mesh>()
            + self.nodes.capacity() * std::mem::size_of::<V3>()
            + self.elems.capacity() * std::mem::size_of::<Vec<u32>>()
            + elems_inner
            + self.bfaces.capacity() * std::mem::size_of::<BFace>()
            + bfaces_inner
            + self.boundary.capacity() * std::mem::size_of::<bool>()
            + self.normals.capacity() * std::mem::size_of::<V3>()
            + self.tris.capacity() * std::mem::size_of::<[u32; 3]>()
            + self.lines.capacity() * std::mem::size_of::<[u32; 2]>()
            + self.warnings.capacity() * std::mem::size_of::<String>()
            + warnings_inner
            + self.face_patch.capacity() * std::mem::size_of::<u32>()
            + self.cad_face.capacity() * std::mem::size_of::<Option<CadFaceId>>()
            + self.elem_region.capacity() * std::mem::size_of::<u32>()
            + self.cache.approx_bytes()
    }

    /// Removes unreferenced nodes and renumbers.
    pub fn compact(&mut self) {
        let mut used = vec![u32::MAX; self.nodes.len()];
        let mut nodes = vec![];
        for e in self.elems.iter_mut() {
            for n in e.iter_mut() {
                let i = *n as usize;
                if used[i] == u32::MAX {
                    used[i] = nodes.len() as u32;
                    nodes.push(self.nodes[i]);
                }
                *n = used[i];
            }
        }
        self.nodes = nodes;
    }

    /// Computes boundary facets, boundary flags, normals and display primitives.
    pub fn finalize(&mut self) {
        let n = self.nodes.len();
        self.face_patch.clear();
        self.cad_face.clear();
        self.reset_selection_cache();
        self.boundary = vec![false; n];
        self.bfaces.clear();
        self.tris.clear();
        self.lines.clear();
        let lin = self.shape.linear();
        let mids = self.shape.mid_edges();
        // facets keyed by sorted corner nodes (stack array, zero heap allocations per facet)
        let mut count: HashMap<[u32; 4], (usize, u32, u8)> = HashMap::new();
        for (ei, e) in self.elems.iter().enumerate() {
            for (fi, f) in lin.faces().iter().enumerate() {
                let mut key = [u32::MAX; 4];
                for (i, &k) in f.iter().enumerate() {
                    key[i] = e[k];
                }
                key[..f.len()].sort_unstable();
                let ent = count.entry(key).or_insert((0, ei as u32, fi as u8));
                ent.0 += 1;
            }
        }
        let mut bf: Vec<(u32, u8)> = count.values().filter(|v| v.0 == 1).map(|v| (v.1, v.2)).collect();
        bf.sort();
        for (ei, fi) in bf {
            let e = &self.elems[ei as usize];
            let corners: Vec<usize> = lin.faces()[fi as usize].to_vec();
            let mut nodes: Vec<u32> = corners.iter().map(|k| e[*k]).collect();
            push_ordered_face_mids(&corners, e, lin.n_nodes(), mids, &mut nodes);
            for nd in &nodes {
                self.boundary[*nd as usize] = true;
            }
            self.bfaces.push(BFace { elem: ei, face: fi, nodes });
        }
        match self.shape.dim() {
            3 => {
                for f in &self.bfaces {
                    let c = &f.nodes;
                    if lin == ElemShape::Tet4 {
                        self.tris.push([c[0], c[1], c[2]]);
                    } else {
                        self.tris.push([c[0], c[1], c[2]]);
                        self.tris.push([c[0], c[2], c[3]]);
                    }
                }
            }
            2 => {
                for e in &self.elems {
                    if lin == ElemShape::Tri3 {
                        self.tris.push([e[0], e[1], e[2]]);
                    } else {
                        self.tris.push([e[0], e[1], e[2]]);
                        self.tris.push([e[0], e[2], e[3]]);
                    }
                }
                for f in &self.bfaces {
                    self.lines.push([f.nodes[0], f.nodes[1]]);
                }
            }
            _ => {
                for e in &self.elems {
                    self.lines.push([e[0], e[1]]);
                }
            }
        }
        // normals (shells) / tangents (lines)
        let mut nrm = vec![[0.0; 3]; n];
        match self.shape.dim() {
            2 => {
                for e in &self.elems {
                    let c: Vec<V3> = (0..lin.n_nodes()).map(|k| self.nodes[e[k] as usize]).collect();
                    let a = if c.len() == 3 {
                        cross(sub(c[1], c[0]), sub(c[2], c[0]))
                    } else {
                        cross(sub(c[2], c[0]), sub(c[3], c[1]))
                    };
                    for k in e {
                        nrm[*k as usize] = add(nrm[*k as usize], a);
                    }
                }
            }
            1 => {
                for e in &self.elems {
                    let t = sub(self.nodes[e[1] as usize], self.nodes[e[0] as usize]);
                    for k in e {
                        nrm[*k as usize] = add(nrm[*k as usize], t);
                    }
                }
            }
            _ => {}
        }
        self.normals = nrm.into_iter().map(unit).collect();
    }

    /// Adds mid-edge nodes, turning a linear mesh into the quadratic `target` shape.
    /// `project` may move boundary mid nodes onto the true geometry.
    pub fn to_quadratic(&mut self, target: ElemShape, project: &dyn Fn(V3) -> Option<V3>) {
        if target == self.shape || target.linear() != self.shape {
            return;
        }
        self.finalize();
        let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
        let boundary = self.boundary.clone();
        let mut nodes = self.nodes.clone();
        for e in self.elems.iter_mut() {
            let corners: Vec<u32> = e.clone();
            for me in target.mid_edges() {
                let (a, b) = (corners[me[0]], corners[me[1]]);
                let key = (a.min(b), a.max(b));
                let id = *mid.entry(key).or_insert_with(|| {
                    let mut p = scale(add(nodes[a as usize], nodes[b as usize]), 0.5);
                    if boundary[a as usize]
                        && boundary[b as usize]
                        && let Some(q) = project(p)
                        && dist(p, q) < 0.25 * dist(nodes[a as usize], nodes[b as usize])
                    {
                        p = q;
                    }
                    nodes.push(p);
                    (nodes.len() - 1) as u32
                });
                e.push(id);
            }
        }
        self.nodes = nodes;
        self.shape = target;
        self.finalize();
    }

    pub fn stats(&self) -> String {
        let base = format!(
            "{} nodes, {} elements ({:?}), {} boundary facets",
            self.nodes.len(),
            self.elems.len(),
            self.shape,
            self.bfaces.len()
        );
        // quality line for the run log (skipped for very large meshes: see `quality_report` for the full report)
        if self.elems.is_empty() || self.elems.len() > 300_000 || quality::CellKind::of(self.shape).is_none() {
            return base;
        }
        format!("{base}; {}", quality::mesh_report(self).summary_line())
    }

    /// Region ID of element `ei` (defaults to 0 when `elem_region` is empty/unpopulated).
    pub fn elem_region_of(&self, ei: usize) -> u32 {
        self.elem_region.get(ei).copied().unwrap_or(0)
    }

    /// Sorted unique region IDs present in this mesh.
    pub fn regions_present(&self) -> Vec<u32> {
        if self.elems.is_empty() {
            return vec![];
        }
        if self.elem_region.len() != self.elems.len() {
            return vec![0];
        }
        let mut out: Vec<u32> = self.elem_region.clone();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Sorted unique node IDs belonging to any element in region `r`.
    pub fn nodes_in_region(&self, r: u32) -> Vec<u32> {
        let mut nodes = Vec::new();
        for (ei, e) in self.elems.iter().enumerate() {
            if self.elem_region_of(ei) == r {
                nodes.extend_from_slice(e);
            }
        }
        nodes.sort_unstable();
        nodes.dedup();
        nodes
    }

    /// Element indices belonging to region `r`.
    pub fn elems_in_region(&self, r: u32) -> Vec<usize> {
        self.elems.iter().enumerate().filter_map(|(ei, _)| (self.elem_region_of(ei) == r).then_some(ei)).collect()
    }

    /// All boundary facets of individual regions: outer mesh boundary facets once plus BOTH sides
    /// of internal facets shared between two elements with distinct `elem_region` values. Each
    /// `BFace` is oriented outward from its `elem`'s region, sorted deterministically by
    /// `(elem, face)`.
    pub fn region_boundary_facets(&self) -> Vec<BFace> {
        if self.elems.is_empty() {
            return vec![];
        }
        if self.elem_region.len() != self.elems.len() || self.regions_present().len() <= 1 {
            return self.bfaces.clone();
        }
        self.collect_region_facets(RegionFacetFilter::All)
    }

    /// All boundary facets belonging to `region`: outer boundary facets of `region` plus internal
    /// interface facets on `region`'s side (each `BFace` oriented outward from `region`, sorted
    /// deterministically by `(elem, face)`).
    pub fn region_own_facets(&self, region: u32) -> Vec<BFace> {
        self.collect_region_facets(RegionFacetFilter::ForRegion(region))
    }

    /// Boundary facets strictly between region `a` and region `b` (or outer boundary of `a` if `b == u32::MAX`).
    pub fn region_interface_facets(&self, a: u32, b: u32) -> Vec<BFace> {
        self.collect_region_facets(RegionFacetFilter::Between(a, b))
    }

    fn collect_region_facets(&self, filter: RegionFacetFilter) -> Vec<BFace> {
        if self.elems.is_empty() {
            return vec![];
        }
        let lin = self.shape.linear();
        let mids = self.shape.mid_edges();
        let faces = lin.faces();
        let mut map: HashMap<Vec<u32>, Vec<(u32, u8, u32)>> = HashMap::new();
        for (ei, e) in self.elems.iter().enumerate() {
            let reg = self.elem_region_of(ei);
            for (fi, f) in faces.iter().enumerate() {
                let mut key: Vec<u32> = f.iter().map(|k| e[*k]).collect();
                key.sort_unstable();
                map.entry(key).or_default().push((ei as u32, fi as u8, reg));
            }
        }
        let mut picked: Vec<(u32, u8)> = Vec::new();
        for entries in map.values() {
            match filter {
                RegionFacetFilter::All => {
                    if entries.len() == 1 {
                        picked.push((entries[0].0, entries[0].1));
                    } else if entries.len() == 2 && entries[0].2 != entries[1].2 {
                        picked.push((entries[0].0, entries[0].1));
                        picked.push((entries[1].0, entries[1].1));
                    }
                }
                RegionFacetFilter::ForRegion(r) => {
                    if entries.len() == 1 && entries[0].2 == r {
                        picked.push((entries[0].0, entries[0].1));
                    } else if entries.len() == 2 && entries[0].2 != entries[1].2 {
                        if entries[0].2 == r {
                            picked.push((entries[0].0, entries[0].1));
                        } else if entries[1].2 == r {
                            picked.push((entries[1].0, entries[1].1));
                        }
                    }
                }
                RegionFacetFilter::Between(a, b) => {
                    if b == u32::MAX {
                        if entries.len() == 1 && entries[0].2 == a {
                            picked.push((entries[0].0, entries[0].1));
                        }
                    } else if entries.len() == 2 && entries[0].2 != entries[1].2 {
                        let (r0, r1) = (entries[0].2, entries[1].2);
                        if r0 == a && r1 == b {
                            picked.push((entries[0].0, entries[0].1));
                        } else if r0 == b && r1 == a {
                            picked.push((entries[1].0, entries[1].1));
                        }
                    }
                }
            }
        }
        picked.sort_unstable();
        picked
            .into_iter()
            .map(|(ei, fi)| {
                let e = &self.elems[ei as usize];
                let corners: &[usize] = faces[fi as usize];
                let mut nodes: Vec<u32> = corners.iter().map(|k| e[*k]).collect();
                push_ordered_face_mids(corners, e, lin.n_nodes(), mids, &mut nodes);
                BFace { elem: ei, face: fi, nodes }
            })
            .collect()
    }

    pub fn bbox(&self) -> geom::Aabb {
        let mut b = geom::Aabb::empty();
        for p in &self.nodes {
            b.add(*p);
        }
        b
    }

    /// Characteristic element size (mean corner-edge length).
    pub fn mean_edge(&self) -> f64 {
        let mut s = 0.0;
        let mut k = 0;
        for e in self.elems.iter().take(500) {
            s += dist(self.nodes[e[0] as usize], self.nodes[e[1] as usize]);
            k += 1;
        }
        if k == 0 { 1.0 } else { s / k as f64 }
    }

    /// Nodes picked by one selector, by position alone (`surf`: boundary nodes only).
    fn selector_nodes(&self, s: &Selector, surf: bool) -> Vec<u32> {
        let ok = |i: usize| !surf || self.boundary.get(i).copied().unwrap_or(false);
        let mut out = vec![false; self.nodes.len()];
        match s {
            Selector::Paint { pts, radius } => {
                let near = brush(pts, *radius);
                for (i, p) in self.nodes.iter().enumerate() {
                    if ok(i) && near(*p) {
                        out[i] = true;
                    }
                }
            }
            Selector::Nodes { ids } => {
                for i in ids {
                    if (*i as usize) < out.len() {
                        out[*i as usize] = true;
                    }
                }
            }
            Selector::Box { min, max } => {
                for (i, p) in self.nodes.iter().enumerate() {
                    if ok(i) && (0..3).all(|k| p[k] >= min[k] - 1e-12 && p[k] <= max[k] + 1e-12) {
                        out[i] = true;
                    }
                }
            }
            Selector::Sphere { center, r } => {
                for (i, p) in self.nodes.iter().enumerate() {
                    if ok(i) && dist(*p, *center) <= *r {
                        out[i] = true;
                    }
                }
            }
            Selector::Plane { point, normal, tol } => {
                let nn = unit(*normal);
                let tol = tol.max(1e-9 * (1.0 + self.bbox().diag()));
                for (i, p) in self.nodes.iter().enumerate() {
                    if ok(i) && dot(sub(*p, *point), nn).abs() <= tol {
                        out[i] = true;
                    }
                }
            }
            Selector::Nearest { point } => {
                if let Some((i, _)) = self
                    .nodes
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| ok(*i))
                    .min_by(|a, b| dist(*a.1, *point).partial_cmp(&dist(*b.1, *point)).unwrap())
                {
                    out[i] = true;
                }
            }
            Selector::All => {
                for (i, o) in out.iter_mut().enumerate() {
                    if ok(i) {
                        *o = true;
                    }
                }
            }
            Selector::Tangent { .. } | Selector::TangentEdge { .. } | Selector::CadFace { .. } => {
                for n in self.topology_select(s).map(|p| p.nodes.clone()).unwrap_or_default() {
                    out[n as usize] = true;
                }
            }
        }
        out.iter().enumerate().filter(|(_, v)| **v).map(|(i, _)| i as u32).collect()
    }

    /// Corner nodes per boundary facet (triangle or quad of a solid, edge of a shell, end of a line).
    pub fn facet_corners(&self) -> usize {
        match self.shape.linear() {
            ElemShape::Tet4 => 3,
            ElemShape::Hex8 => 4,
            ElemShape::Tri3 | ElemShape::Quad4 => 2,
            _ => 1,
        }
    }

    fn facet_centroid(&self, f: &BFace) -> V3 {
        let nc = self.facet_corners();
        scale(f.nodes[..nc].iter().fold([0.0; 3], |a, k| add(a, self.nodes[*k as usize])), 1.0 / nc as f64)
    }

    /// Distance of `x` from the (straight-sided) facet.
    fn facet_dist(&self, f: &BFace, x: V3) -> f64 {
        let p = |k: usize| self.nodes[f.nodes[k] as usize];
        match self.facet_corners() {
            3 => dist(x, geom::closest_on_tri(x, p(0), p(1), p(2))),
            4 => dist(x, geom::closest_on_tri(x, p(0), p(1), p(2)))
                .min(dist(x, geom::closest_on_tri(x, p(0), p(2), p(3)))),
            2 => {
                let (a, b) = (p(0), p(1));
                let ab = sub(b, a);
                let t = (dot(sub(x, a), ab) / dot(ab, ab).max(1e-300)).clamp(0.0, 1.0);
                dist(x, add(a, scale(ab, t)))
            }
            _ => dist(x, p(0)),
        }
    }

    /// Nodes of a connection area.
    pub fn select(&self, area: &Area, dim: PartDim) -> Vec<u32> {
        self.select_area(area, dim).0
    }

    /// Nodes and boundary facets (indices into `bfaces`) of a connection area. With the surface
    /// patch of every facet known (`face_patch`: CSG solids and shell outlines), a brush or a box /
    /// sphere selects whole facets of the patches it covers: a facet belongs to the area if it lies
    /// on a patch the selector hits and its centre is inside the selector. A brush hits the patches
    /// its points lie on (the patch of the facet nearest to each point on the surface; patches
    /// under fewer than 5 % of the points, e.g. on an edge, do not count); a box or sphere hits the
    /// patches of the facets it contains entirely, if they cover at least a fifth of the largest
    /// such patch area. The nodes are then those of the selected facets, so a generous brush on a
    /// bore selects exactly the bore and no thin facet of a neighbouring face. For an imported
    /// solid the patches are those of the import (`Mesh::cad_face`, see [`patch`]) and a patch the
    /// selector covers by at least [`WHOLE_PATCH_COVER`] of its area is selected whole. On a shell this
    /// applies to outline selections (a brush with at least half of its points on the outline, a
    /// box or sphere around outline nodes only). Other selectors, and meshes without patches, pick
    /// nodes by position, and the facets are those whose corner nodes are all picked.
    pub fn select_area(&self, area: &Area, dim: PartDim) -> (Vec<u32>, Vec<usize>) {
        let surf = area.surface_only && dim == PartDim::Solid;
        let nc = self.facet_corners();
        let patches = self.face_patch.len() == self.bfaces.len() && !self.bfaces.is_empty() && dim != PartDim::Line;
        let mut nodes = vec![false; self.nodes.len()];
        let mut facets = vec![false; self.bfaces.len()];
        let mut by_position: Vec<u32> = vec![];
        let size = |f: &BFace| {
            let mut s = 0.0f64;
            for i in 0..nc {
                for j in i + 1..nc {
                    s = s.max(dist(self.nodes[f.nodes[i] as usize], self.nodes[f.nodes[j] as usize]));
                }
            }
            s
        };
        for s in &area.sel {
            // tangent chains and CAD faces: whole surface facets found by topology
            if let Some(p) = self.topology_select(s) {
                for n in &p.nodes {
                    nodes[*n as usize] = true;
                }
                for f in &p.facets {
                    facets[*f] = true;
                }
                continue;
            }
            let picked = self.selector_nodes(s, surf);
            // shells: a brush along the outline (decided below), a box or sphere around outline nodes only
            let face_aware = patches
                && match s {
                    Selector::Paint { .. } => (dim == PartDim::Solid && surf) || dim == PartDim::Shell,
                    Selector::Box { .. } | Selector::Sphere { .. } => {
                        (dim == PartDim::Solid && surf)
                            || (dim == PartDim::Shell
                                && !picked.is_empty()
                                && picked.iter().all(|i| self.boundary[*i as usize]))
                    }
                    _ => false,
                };
            if !face_aware {
                by_position.extend(picked);
                continue;
            }
            let near = match s {
                Selector::Paint { pts, radius } => Some(brush(pts, *radius)),
                _ => None,
            };
            let inside = |x: V3| -> bool {
                match s {
                    Selector::Paint { .. } => near.as_ref().is_some_and(|f| f(x)),
                    Selector::Box { min, max } => (0..3).all(|k| x[k] >= min[k] - 1e-12 && x[k] <= max[k] + 1e-12),
                    Selector::Sphere { center, r } => dist(x, *center) <= *r,
                    _ => false,
                }
            };
            let set: std::collections::HashSet<u32> = picked.iter().copied().collect();
            let mut along = true;
            let hit: std::collections::HashSet<u32> = if let Selector::Paint { pts, .. } = s {
                // the patch each brush point lies on: that of the nearest facet (a grid of facet
                // centres with cells of twice the largest facet)
                let cell = self.bfaces.iter().map(|f| size(f)).fold(0.0f64, f64::max).max(1e-12) * 2.0;
                let key = |x: V3| x.map(|c| (c / cell).floor() as i64);
                let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
                for (i, f) in self.bfaces.iter().enumerate() {
                    grid.entry(key(self.facet_centroid(f))).or_default().push(i);
                }
                let mut count: HashMap<u32, usize> = HashMap::new();
                for q in pts {
                    let c = key(*q);
                    let mut best = (f64::INFINITY, u32::MAX, 0.0);
                    for i in -1..=1 {
                        for j in -1..=1 {
                            for k in -1..=1 {
                                for fi in grid.get(&[c[0] + i, c[1] + j, c[2] + k]).into_iter().flatten() {
                                    let d = self.facet_dist(&self.bfaces[*fi], *q);
                                    if d < best.0 {
                                        best = (d, self.face_patch[*fi], size(&self.bfaces[*fi]));
                                    }
                                }
                            }
                        }
                    }
                    // points not on the surface (beyond the part) say nothing about the patch
                    if best.1 != u32::MAX && best.0 <= 0.1 * best.2 + 1e-12 {
                        *count.entry(best.1).or_insert(0) += 1;
                    }
                }
                let need = (0.05 * pts.len() as f64).ceil().max(1.0) as usize;
                along = count.values().sum::<usize>() * 2 >= pts.len();
                count.into_iter().filter(|(_, n)| *n >= need).map(|(k, _)| k).collect()
            } else {
                let mut area_of: HashMap<u32, f64> = HashMap::new();
                for (i, f) in self.bfaces.iter().enumerate() {
                    if self.face_patch[i] != u32::MAX && f.nodes[..nc].iter().all(|n| set.contains(n)) {
                        *area_of.entry(self.face_patch[i]).or_insert(0.0) += size(f).powi(2);
                    }
                }
                let top = area_of.values().fold(0.0f64, |a, b| a.max(*b));
                area_of.into_iter().filter(|(_, a)| *a >= 0.2 * top).map(|(k, _)| k).collect()
            };
            if dim == PartDim::Shell && !along {
                // a brush on the shell surface, not along its outline: nodes by position
                by_position.extend(picked);
                continue;
            }
            // patches of an imported surface (CAD faces, groups, smooth regions) that the selector
            // covers to the greater part are taken whole: painting a face of an imported part
            // selects that face, not the ragged strip the brush happened to leave out at its edge
            let mut cover: HashMap<u32, (f64, f64)> = HashMap::new();
            for (i, f) in self.bfaces.iter().enumerate() {
                let k = self.face_patch[i];
                if k != u32::MAX && k >= IMPORT_PATCH_BASE && hit.contains(&k) {
                    let e = cover.entry(k).or_insert((0.0, 0.0));
                    e.1 += size(f).powi(2);
                    if inside(self.facet_centroid(f)) {
                        e.0 += size(f).powi(2);
                    }
                }
            }
            let whole: std::collections::HashSet<u32> =
                cover.into_iter().filter(|(_, (got, all))| *got >= WHOLE_PATCH_COVER * *all).map(|(k, _)| k).collect();
            let mut any = false;
            for (i, f) in self.bfaces.iter().enumerate() {
                let k = self.face_patch[i];
                let take = if k == u32::MAX {
                    f.nodes[..nc].iter().all(|n| set.contains(n))
                } else {
                    hit.contains(&k) && (whole.contains(&k) || inside(self.facet_centroid(f)))
                };
                if take {
                    facets[i] = true;
                    any = true;
                    for n in &f.nodes {
                        nodes[*n as usize] = true;
                    }
                }
            }
            if !any {
                // nothing facet-like (a single node, a point load): the nodes by position
                by_position.extend(picked);
            }
        }
        for n in &by_position {
            nodes[*n as usize] = true;
        }
        let pos: std::collections::HashSet<u32> = by_position.iter().copied().collect();
        for (i, f) in self.bfaces.iter().enumerate() {
            if !facets[i] && !pos.is_empty() && f.nodes[..nc].iter().all(|n| pos.contains(n)) {
                facets[i] = true;
            }
        }
        (
            nodes.iter().enumerate().filter(|(_, v)| **v).map(|(i, _)| i as u32).collect(),
            facets.iter().enumerate().filter(|(_, v)| **v).map(|(i, _)| i).collect(),
        )
    }

    /// `finalize` keeping the surface patches of the boundary facets (after a change of the
    /// elements that leaves the boundary as it is, e.g. re-oriented diagonals).
    pub fn finalize_keep_patches(&mut self) {
        let nc = self.facet_corners();
        let key = |f: &BFace| -> [u32; 4] {
            let mut k = [u32::MAX; 4];
            let m = nc.min(4).min(f.nodes.len());
            k[..m].copy_from_slice(&f.nodes[..m]);
            k[..m].sort_unstable();
            k
        };
        let old: HashMap<[u32; 4], u32> = if self.face_patch.len() == self.bfaces.len() {
            self.bfaces.iter().zip(&self.face_patch).map(|(f, p)| (key(f), *p)).collect()
        } else {
            HashMap::new()
        };
        self.finalize();
        if !old.is_empty() {
            self.face_patch = self.bfaces.iter().map(|f| old.get(&key(f)).copied().unwrap_or(u32::MAX)).collect();
        }
    }

    /// Boundary facets whose nodes all belong to `nodes`.
    pub fn facets_in(&self, nodes: &[u32]) -> Vec<&BFace> {
        let set: std::collections::HashSet<u32> = nodes.iter().copied().collect();
        let nc = match self.shape.linear() {
            ElemShape::Tet4 => 3,
            ElemShape::Hex8 => 4,
            ElemShape::Tri3 | ElemShape::Quad4 => 2,
            _ => 1,
        };
        self.bfaces.iter().filter(|f| f.nodes[..nc].iter().all(|n| set.contains(n))).collect()
    }

    /// Consistent nodal vector areas `A_a = \int_{\Gamma_e} N_a(\xi,\eta) (x_{,\xi} \times x_{,\eta}) d\xi d\eta`
    /// of a boundary facet (outward normal × area contribution per node). For a uniform pressure `p`
    /// (positive inward), the consistent nodal force is `f_a = -p * A_a`, exact on curved quadratic
    /// `Tri6` and `Quad8` surfaces.
    pub fn facet_nodal_areas(&self, f: &BFace) -> Vec<V3> {
        let pts: Vec<V3> = f.nodes.iter().map(|&n| self.nodes[n as usize]).collect();
        curved_facet_nodal_areas(&pts)
    }

    /// Area vector of a boundary facet (outward normal × area) of a solid.
    /// Uses exact curved Gauss integration for quadratic `Tri6`/`Quad8` facets and exact linear
    /// corner cross products for `Tri3`/`Quad4`.
    pub fn facet_area(&self, f: &BFace) -> V3 {
        if f.nodes.len() == 6 || f.nodes.len() == 8 {
            return self.facet_nodal_areas(f).into_iter().fold([0.0; 3], add);
        }
        let p = |k: usize| self.nodes[f.nodes[k] as usize];
        match self.shape.linear() {
            ElemShape::Tet4 => scale(cross(sub(p(1), p(0)), sub(p(2), p(0))), 0.5),
            ElemShape::Hex8 => scale(cross(sub(p(2), p(0)), sub(p(3), p(1))), 0.5),
            _ => [0.0; 3],
        }
    }

    /// Area of a shell element (corner nodes).
    pub fn elem_area(&self, e: usize) -> f64 {
        let el = &self.elems[e];
        let p = |k: usize| self.nodes[el[k] as usize];
        match self.shape.linear() {
            ElemShape::Tri3 => 0.5 * geom::norm(cross(sub(p(1), p(0)), sub(p(2), p(0)))),
            ElemShape::Quad4 => 0.5 * geom::norm(cross(sub(p(2), p(0)), sub(p(3), p(1)))),
            _ => 0.0,
        }
    }
}

/// Appends the element mid-edge nodes lying on `corners` in canonical cyclic edge order
/// (`(c0, c1), (c1, c2), ..., (c_{nc-1}, c0)` for surface facets, `(c0, c1)` for 2-node edges)
/// so that quadratic `Tri6` (`0,1,2, m01,m12,m20`) and `Quad8` (`0,1,2,3, m01,m12,m23,m30`)
/// facets match standard serendipity/Lagrange surface shape function numbering.
fn push_ordered_face_mids(corners: &[usize], elem: &[u32], lin_n: usize, mids: &[[usize; 2]], out: &mut Vec<u32>) {
    if mids.is_empty() || corners.len() < 2 {
        return;
    }
    let n_edges = if corners.len() == 2 { 1 } else { corners.len() };
    for k in 0..n_edges {
        let (a, b) = (corners[k], corners[(k + 1) % corners.len()]);
        if let Some((mi, _)) =
            mids.iter().enumerate().find(|(_, me)| (me[0] == a && me[1] == b) || (me[0] == b && me[1] == a))
        {
            out.push(elem[lin_n + mi]);
        }
    }
}

/// Consistent nodal surface area vectors
/// `A_a = \int_{\Gamma_e} N_a(\xi,\eta) (x_{,\xi} \times x_{,\eta}) d\xi d\eta`
/// for a surface facet given in canonical node order:
/// - `Tri3` (3): corners `[0, 1, 2]`
/// - `Quad4` (4): corners `[0, 1, 2, 3]` (2×2 Gauss-Legendre, exact on bilinear/warped quads)
/// - `Tri6` (6): corners `[0, 1, 2]` + mid-edges `[m01, m12, m20]` (6-point Dunavant degree-4 rule,
///   exact for degree-4 `N_a (x_{,r} × x_{,s})` on curved quadratic triangles; Dunavant 1985)
/// - `Quad8` (8): corners `[0, 1, 2, 3]` + mid-edges `[m01, m12, m23, m30]` (3×3 Gauss-Legendre,
///   exact for degree-5 `N_a (x_{,\xi} × x_{,\eta})` in each coordinate on curved serendipity quads)
///
/// Orientation matches `Mesh::facet_area` identically on flat facets (`0.5 * (p1-p0)x(p2-p0)` for
/// triangles and `0.5 * (p2-p0)x(p3-p1)` for quads).
pub fn curved_facet_nodal_areas(pts: &[V3]) -> Vec<V3> {
    match pts.len() {
        3 => {
            let a = scale(cross(sub(pts[1], pts[0]), sub(pts[2], pts[0])), 0.5 / 3.0);
            vec![a; 3]
        }
        4 => {
            // 2×2 Gauss-Legendre on [-1, 1]^2
            let g = 1.0 / 3.0_f64.sqrt();
            let gp = [-g, g];
            let mut out = vec![[0.0; 3]; 4];
            for &xi in &gp {
                for &eta in &gp {
                    let n = [
                        0.25 * (1.0 - xi) * (1.0 - eta),
                        0.25 * (1.0 + xi) * (1.0 - eta),
                        0.25 * (1.0 + xi) * (1.0 + eta),
                        0.25 * (1.0 - xi) * (1.0 + eta),
                    ];
                    let dxi = [-0.25 * (1.0 - eta), 0.25 * (1.0 - eta), 0.25 * (1.0 + eta), -0.25 * (1.0 + eta)];
                    let deta = [-0.25 * (1.0 - xi), -0.25 * (1.0 + xi), 0.25 * (1.0 + xi), 0.25 * (1.0 - xi)];
                    let mut x_xi = [0.0; 3];
                    let mut x_eta = [0.0; 3];
                    for i in 0..4 {
                        x_xi = add(x_xi, scale(pts[i], dxi[i]));
                        x_eta = add(x_eta, scale(pts[i], deta[i]));
                    }
                    let c = cross(x_xi, x_eta);
                    for i in 0..4 {
                        out[i] = add(out[i], scale(c, n[i]));
                    }
                }
            }
            out
        }
        6 => {
            // 6-point symmetric Dunavant degree-4 quadrature on reference triangle (area = 0.5)
            const A1: f64 = 0.8168475729804585;
            const B1: f64 = 0.09157621350977074;
            const W1: f64 = 0.10995174365532187 * 0.5;
            const A2: f64 = 0.10810301816807023;
            const B2: f64 = 0.4459484909159649;
            const W2: f64 = 0.22338158967801147 * 0.5;
            const QP: [(f64, f64, f64); 6] =
                [(A1, B1, W1), (B1, A1, W1), (B1, B1, W1), (A2, B2, W2), (B2, A2, W2), (B2, B2, W2)];
            let mut out = vec![[0.0; 3]; 6];
            for &(r, s, w) in &QP {
                let l0 = 1.0 - r - s;
                let l1 = r;
                let l2 = s;
                let n = [
                    l0 * (2.0 * l0 - 1.0),
                    l1 * (2.0 * l1 - 1.0),
                    l2 * (2.0 * l2 - 1.0),
                    4.0 * l0 * l1,
                    4.0 * l1 * l2,
                    4.0 * l2 * l0,
                ];
                let dr = [1.0 - 4.0 * l0, 4.0 * l1 - 1.0, 0.0, 4.0 * (l0 - l1), 4.0 * l2, -4.0 * l2];
                let ds = [1.0 - 4.0 * l0, 0.0, 4.0 * l2 - 1.0, -4.0 * l1, 4.0 * l1, 4.0 * (l0 - l2)];
                let mut x_r = [0.0; 3];
                let mut x_s = [0.0; 3];
                for i in 0..6 {
                    x_r = add(x_r, scale(pts[i], dr[i]));
                    x_s = add(x_s, scale(pts[i], ds[i]));
                }
                let c = scale(cross(x_r, x_s), w);
                for i in 0..6 {
                    out[i] = add(out[i], scale(c, n[i]));
                }
            }
            out
        }
        8 => {
            // 3×3 Gauss-Legendre on [-1, 1]^2 (exact up to degree 5 in xi and eta)
            let g = (3.0_f64 / 5.0).sqrt();
            let gp = [(-g, 5.0 / 9.0), (0.0, 8.0 / 9.0), (g, 5.0 / 9.0)];
            let mut out = vec![[0.0; 3]; 8];
            for &(xi, wx) in &gp {
                for &(eta, we) in &gp {
                    let n = [
                        0.25 * (1.0 - xi) * (1.0 - eta) * (-xi - eta - 1.0),
                        0.25 * (1.0 + xi) * (1.0 - eta) * (xi - eta - 1.0),
                        0.25 * (1.0 + xi) * (1.0 + eta) * (xi + eta - 1.0),
                        0.25 * (1.0 - xi) * (1.0 + eta) * (-xi + eta - 1.0),
                        0.5 * (1.0 - xi * xi) * (1.0 - eta),
                        0.5 * (1.0 + xi) * (1.0 - eta * eta),
                        0.5 * (1.0 - xi * xi) * (1.0 + eta),
                        0.5 * (1.0 - xi) * (1.0 - eta * eta),
                    ];
                    let dxi = [
                        0.25 * (1.0 - eta) * (2.0 * xi + eta),
                        0.25 * (1.0 - eta) * (2.0 * xi - eta),
                        0.25 * (1.0 + eta) * (2.0 * xi + eta),
                        0.25 * (1.0 + eta) * (2.0 * xi - eta),
                        -xi * (1.0 - eta),
                        0.5 * (1.0 - eta * eta),
                        -xi * (1.0 + eta),
                        -0.5 * (1.0 - eta * eta),
                    ];
                    let deta = [
                        0.25 * (1.0 - xi) * (xi + 2.0 * eta),
                        0.25 * (1.0 + xi) * (-xi + 2.0 * eta),
                        0.25 * (1.0 + xi) * (xi + 2.0 * eta),
                        0.25 * (1.0 - xi) * (-xi + 2.0 * eta),
                        -0.5 * (1.0 - xi * xi),
                        -eta * (1.0 + xi),
                        0.5 * (1.0 - xi * xi),
                        -eta * (1.0 - xi),
                    ];
                    let mut x_xi = [0.0; 3];
                    let mut x_eta = [0.0; 3];
                    for i in 0..8 {
                        x_xi = add(x_xi, scale(pts[i], dxi[i]));
                        x_eta = add(x_eta, scale(pts[i], deta[i]));
                    }
                    let c = scale(cross(x_xi, x_eta), wx * we);
                    for i in 0..8 {
                        out[i] = add(out[i], scale(c, n[i]));
                    }
                }
            }
            out
        }
        n => vec![[0.0; 3]; n],
    }
}

/// Warnings of the most recent mesh of each geometry (see [`mesh_warnings`]).
fn last_warnings() -> &'static Mutex<HashMap<String, Vec<String>>> {
    static W: OnceLock<Mutex<HashMap<String, Vec<String>>>> = OnceLock::new();
    W.get_or_init(|| Mutex::new(HashMap::new()))
}

fn geometry_key(part: &FePart) -> String {
    serde_json::to_string(&(&part.dim, &part.features, &part.plane)).unwrap_or_default()
}

/// Warnings (jagged boundary, automatic refinement) of the most recent mesh of this geometry,
/// without meshing; empty if it was not meshed yet.
pub fn mesh_warnings(part: &FePart) -> Vec<String> {
    last_warnings().lock().unwrap().get(&geometry_key(part)).cloned().unwrap_or_default()
}

/// Environment variable overriding the FE mesh / imported-surface cache byte budget (in MiB; `0` = unlimited).
pub const MESH_CACHE_MB_ENV: &str = "OMP_MESH_CACHE_MB";
/// Default byte budget for the FE mesh cache (256 MiB).
pub const DEFAULT_MESH_CACHE_MB: usize = 256;
const MAX_LAST_WARNINGS_ENTRIES: usize = 256;

pub(crate) fn mesh_cache_byte_budget() -> usize {
    let mb = std::env::var(MESH_CACHE_MB_ENV)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_MESH_CACHE_MB);
    mb.saturating_mul(1024 * 1024)
}

fn mesh_cache() -> &'static cache::KeyedOnce<Arc<Mesh>> {
    static CACHE: OnceLock<cache::KeyedOnce<Arc<Mesh>>> = OnceLock::new();
    CACHE.get_or_init(|| cache::KeyedOnce::with_byte_budget(64, mesh_cache_byte_budget(), |m: &Arc<Mesh>| m.approx_bytes()))
}

fn fe_import_stamps(features: &[Feature]) -> Vec<(String, u64, u64, u32)> {
    let mut out = Vec::new();
    for f in features {
        let p = match &f.shape {
            Shape::SurfaceMesh { path, .. }
            | Shape::VolumeMesh { path, .. }
            | Shape::ShellMesh { path, .. }
            | Shape::PointsFile { path, .. }
                if !path.is_empty() =>
            {
                path
            }
            _ => continue,
        };
        let (len, s, ns) = std::fs::metadata(p)
            .map(|m| {
                let (s, ns) = m
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| (d.as_secs(), d.subsec_nanos()))
                    .unwrap_or((0, 0));
                (m.len(), s, ns)
            })
            .unwrap_or((u64::MAX, 0, 0));
        out.push((p.clone(), len, s, ns));
    }
    out
}

/// Key of the mesh cache: geometry, external import timestamps, and settings.
pub fn mesh_key(part: &FePart, p: &MeshParams) -> String {
    let stamps = fe_import_stamps(&part.features);
    format!(
        "{}|{:?}|{:?}",
        serde_json::to_string(&(&part.dim, &part.features, &part.plane)).unwrap_or_default(),
        stamps,
        p
    )
}

/// The mesh of a part if [`mesh`] has computed it already, without meshing or waiting (for a
/// window that meshes on a worker thread).
pub fn mesh_ready(part: &FePart, p: &MeshParams) -> Option<Arc<Mesh>> {
    mesh_cache().peek(&mesh_key(part, p))
}

thread_local! {
    /// Cancel flag of the meshing running on this thread (see [`mesh_cancellable`]).
    static CANCEL: std::cell::RefCell<Option<Arc<std::sync::atomic::AtomicBool>>> = const { std::cell::RefCell::new(None) };
    /// Scoped borrowed cancel flag pointer for [`mesh_with_cancel`]; always restored on drop
    /// before the borrowed `&AtomicBool` can end.
    static CANCEL_PTR: std::cell::Cell<Option<*const std::sync::atomic::AtomicBool>> = const { std::cell::Cell::new(None) };
}

/// Has the meshing running on this thread been cancelled? The meshers ask between their passes.
pub(crate) fn cancelled() -> bool {
    if CANCEL.with(|c| c.borrow().as_ref().is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))) {
        return true;
    }
    CANCEL_PTR.with(|p| {
        p.get().is_some_and(|ptr| {
            // SAFETY: `CANCEL_PTR` is set only by [`mesh_with_cancel`] for the synchronous extent
            // of `mesh(...)` and restored by its RAII drop guard before the borrow ends.
            unsafe { (&*ptr).load(std::sync::atomic::Ordering::Relaxed) }
        })
    })
}

/// Runs `f` with the active thread-local cancel flag (if any) so scoped worker threads
/// (e.g. `par_map` in `mesh3d`) can poll cancellation without touching thread-local storage.
pub(crate) fn with_cancel<R>(f: impl FnOnce(Option<&std::sync::atomic::AtomicBool>) -> R) -> R {
    let arc = CANCEL.with(|c| c.borrow().clone());
    if let Some(ref flag) = arc {
        return f(Some(flag.as_ref()));
    }
    let ptr = CANCEL_PTR.with(|p| p.get());
    match ptr {
        // SAFETY: `ptr` comes from an active [`mesh_with_cancel`] frame on this thread and
        // outlives `f` (which is synchronous and completes before the drop guard runs).
        Some(p) => f(Some(unsafe { &*p })),
        None => f(None),
    }
}

/// The error of a cancelled meshing (never kept by the mesh cache).
pub const CANCELLED: &str = "meshing cancelled";

/// [`mesh`] that stops with the error [`CANCELLED`] soon after `cancel` is set (the meshers check it
/// between passes and attempts; results are unchanged when it is not set).
pub fn mesh_cancellable(
    part: &FePart,
    p: &MeshParams,
    cancel: &Arc<std::sync::atomic::AtomicBool>,
) -> Result<Arc<Mesh>, String> {
    struct Reset(Option<Arc<std::sync::atomic::AtomicBool>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            CANCEL.with(|c| *c.borrow_mut() = self.0.take());
        }
    }
    let prev = CANCEL.with(|c| c.borrow_mut().replace(cancel.clone()));
    let _reset = Reset(prev);
    mesh(part, p)
}

/// [`mesh`] that accepts an optional borrowed [`AtomicBool`] cancel flag (used by study runs and
/// assembly, which carry `&AtomicBool` rather than `Arc<AtomicBool>`).
pub fn mesh_with_cancel(
    part: &FePart,
    p: &MeshParams,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<Arc<Mesh>, String> {
    let Some(flag) = cancel else {
        return mesh(part, p);
    };
    struct Reset(Option<*const std::sync::atomic::AtomicBool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            CANCEL_PTR.with(|p| p.set(self.0));
        }
    }
    let prev = CANCEL_PTR.with(|p| p.replace(Some(flag as *const std::sync::atomic::AtomicBool)));
    let _reset = Reset(prev);
    mesh(part, p)
}

/// Meshes a part (cached by geometry and settings). The cache has one slot per key
/// ([`cache::KeyedOnce`]) and is locked only to find the slot, so cases that mesh different parts
/// run in parallel and cases that need the same mesh wait for one meshing and share it. If a
/// concurrent caller cancels while sharing a slot, a non-cancelled caller retries up to 8 times.
pub fn mesh(part: &FePart, p: &MeshParams) -> Result<Arc<Mesh>, String> {
    let key = mesh_key(part, p);
    for attempt in 0..8 {
        let r = mesh_cache().try_get(&key, || {
            if !(p.size > 0.0) {
                return Err("element size must be positive".into());
            }
            if cancelled() {
                return Err(CANCELLED.into());
            }
            let mut m = match part.dim {
                PartDim::Line => mesh1d::mesh(part, p)?,
                PartDim::Shell => mesh2d::mesh(part, p)?,
                PartDim::Solid => mesh3d::mesh(part, p)?,
            };
            if m.elem_region.len() != m.elems.len() {
                m.elem_region = vec![0; m.elems.len()];
            }
            if m.elems.is_empty() {
                return Err("meshing produced no elements (geometry smaller than the element size?)".into());
            }
            select::tag_cad_faces(&mut m, part);
            let m = Arc::new(m);
            {
                let mut w = last_warnings().lock().unwrap_or_else(|e| e.into_inner());
                if w.len() >= MAX_LAST_WARNINGS_ENTRIES {
                    w.clear();
                }
                w.insert(geometry_key(part), m.warnings.clone());
            }
            Ok(m)
        });
        match r {
            Err(ref e) if e == CANCELLED && !cancelled() && attempt + 1 < 8 => {
                std::thread::yield_now();
                continue;
            }
            other => return other,
        }
    }
    Err(CANCELLED.into())
}

/// Signed volume of a tetrahedron.
pub fn tet_volume(a: V3, b: V3, c: V3, d: V3) -> f64 {
    dot(sub(b, a), cross(sub(c, a), sub(d, a))) / 6.0
}

/// Test "within `radius` of one of the brush points" (a grid of the points with cells of the
/// radius).
fn brush(pts: &[V3], radius: f64) -> impl Fn(V3) -> bool + '_ {
    let cell = radius.max(1e-12);
    let key = move |x: V3| x.map(|c| (c / cell).floor() as i64);
    let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    for (i, p) in pts.iter().enumerate() {
        grid.entry(key(*p)).or_default().push(i);
    }
    move |x: V3| {
        let c = key(x);
        (-1..=1).any(|i| {
            (-1..=1).any(|j| {
                (-1..=1).any(|k| {
                    grid.get(&[c[0] + i, c[1] + j, c[2] + k])
                        .is_some_and(|l| l.iter().any(|q| dist(x, pts[*q]) <= radius))
                })
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_accessors_csr_and_approx_bytes() {
        let m = Mesh {
            nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            elems: vec![vec![0, 1, 2, 3], vec![1, 2, 3, 0]],
            bfaces: vec![BFace { elem: 0, face: 0, nodes: vec![0, 1, 2] }],
            ..Default::default()
        };
        assert_eq!(m.node_count(), 4);
        assert_eq!(m.elem_count(), 2);
        assert_eq!(m.elem_nodes(0), &[0, 1, 2, 3]);
        assert_eq!(m.get_elem_nodes(1), Some(&[1, 2, 3, 0][..]));
        assert_eq!(m.get_elem_nodes(2), None);
        let collected: Vec<&[u32]> = m.elem_nodes_iter().collect();
        assert_eq!(collected, vec![&[0, 1, 2, 3][..], &[1, 2, 3, 0][..]]);
        assert_eq!(m.bface_count(), 1);
        assert_eq!(m.bface_nodes(0), &[0, 1, 2]);
        let (offsets, indices) = m.elems_csr();
        assert_eq!(offsets, vec![0, 4, 8]);
        assert_eq!(indices, vec![0, 1, 2, 3, 1, 2, 3, 0]);
        assert!(m.approx_bytes() >= 4 * std::mem::size_of::<V3>() + 8 * std::mem::size_of::<u32>());
    }
}
