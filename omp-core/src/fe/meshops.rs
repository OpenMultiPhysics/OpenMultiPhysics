//! Meshing options on top of the meshers: size-field refinement (curvature, proximity, corner
//! singularities), virtual topology, boundary-layer inflation, periodic checks, swept meshes, and
//! the quality report, applied to a finished mesh in this order. The options are stored with the
//! mesh settings (`MeshSpec::ext`, serde-default so older files load unchanged).
//!
//! 1. virtual topology ([`vtopo`](super::vtopo)): relabels surface patches;
//! 2. size field ([`sizing`](super::sizing)) and bisection towards it ([`amr`](super::amr)), triangles and tetrahedra;
//! 3. inflation ([`inflation`](super::inflation)) on the wall facets, quadrilaterals / hexahedra / triangles / tetrahedra;
//! 4. periodic matching ([`periodic`](super::periodic)): a failure is a warning of the mesh.
//!
//! Quadratic meshes are reduced to their corner nodes for steps 2 and 3 and converted back
//! (mid nodes on boundaries are no longer projected onto curved geometry, which is noted as a warning).

use super::amr;
use super::inflation::{self, InflationSpec};
use super::periodic::{self, PeriodicSpec};
use super::quality;
use super::sizing::{self, SizingSpec};
use super::sweep::{self, SweepPath};
use super::vtopo::{self, VtopoSpec};
use super::{ElemShape, Mesh};
use serde::{Deserialize, Serialize};

/// Longest edge, relative to the size field, above which an element is bisected (the diagonal of
/// a lattice cell of the size `h` is `1.414 h`, so a mesh of the size `h` is left as it is).
pub const LONGEST_EDGE_RATIO: f64 = 1.5;

/// Swept hexahedral meshing of a solid from a 2D profile asset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SweepSpec {
    /// id of the 2D `GeometryAsset` (meshed with quadrilaterals or triangles) that is swept
    pub profile_asset: u32,
    pub path: SweepPath,
    pub layers: u32,
    /// ratio of the heights of successive layers (1: uniform)
    #[serde(default = "one")]
    pub grading: f64,
}

fn one() -> f64 {
    1.0
}

/// Extended meshing options of a mesh specification.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshExt {
    /// curvature / proximity / corner-singularity sizing by bisection (tri / tet meshes)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sizing: Option<SizingSpec>,
    /// boundary-layer inflation on wall facets
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inflation: Option<InflationSpec>,
    /// virtual topology (merging of small patches and selected faces)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vtopo: Option<VtopoSpec>,
    /// periodic face pairs to verify
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub periodic: Vec<PeriodicSpec>,
    /// swept meshing from a profile asset (replaces the volume mesher; see [`apply_sweep`])
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sweep: Option<SweepSpec>,
}

impl MeshExt {
    /// No option set (the serialized form omits it).
    pub fn is_default(&self) -> bool {
        *self == MeshExt::default()
    }

    /// Does any option change the mesh produced by the regular mesher?
    pub fn is_active(&self) -> bool {
        self.sizing.is_some() || self.inflation.is_some() || self.vtopo.is_some() || !self.periodic.is_empty()
    }
}

/// Applies the options of `ext` to a finished mesh (see the module description). `h_default` is
/// the element size of the mesh settings (the largest size of the size field unless it sets one).
pub fn apply_ext(mut m: Mesh, ext: &MeshExt, h_default: f64) -> Result<Mesh, String> {
    if !ext.is_active() {
        return Ok(m);
    }
    if let Some(v) = &ext.vtopo
        && let Some(line) = vtopo::apply(&mut m, v)
    {
        m.warnings.push(line);
    }
    let target = m.shape;
    let lin = target.linear();
    let quadratic = target != lin;
    if quadratic && (ext.sizing.is_some() || ext.inflation.is_some()) {
        for e in m.elems.iter_mut() {
            e.truncate(lin.n_nodes());
        }
        m.shape = lin;
        m.face_patch.clear();
        m.cad_face.clear();
        m.compact();
        m.finalize();
        m.warnings.push("mesh options: mid-side nodes rebuilt after refinement / inflation (boundary mid nodes are not projected onto curved geometry)".into());
    }
    if let Some(sz) = &ext.sizing {
        if matches!(m.shape, ElemShape::Tri3 | ElemShape::Tet4) {
            if let Some(bg) = sizing::BoundaryGeom::from_mesh(&m) {
                let field = sizing::build_size_field(&bg, sz, h_default);
                if field.n_sources() > 0 {
                    let st = amr::refine_to_size(
                        &mut m,
                        &|x| field.eval(x),
                        LONGEST_EDGE_RATIO,
                        sz.max_passes.max(1) as usize,
                        None,
                    )?;
                    if st.passes > 0 {
                        m.warnings.push(format!(
                            "sizing: refined {} -> {} elements in {} pass(es) ({} source(s))",
                            st.n_before,
                            st.n_after,
                            st.passes,
                            field.n_sources()
                        ));
                    }
                }
            }
        } else {
            m.warnings.push(format!(
                "sizing: refinement by bisection needs triangles or tetrahedra, not {:?}; skipped",
                m.shape
            ));
        }
    }
    if let Some(inf) = &ext.inflation {
        let rep = inflation::inflate(&mut m, inf)?;
        m.warnings.push(rep.summary());
    }
    if quadratic && (ext.sizing.is_some() || ext.inflation.is_some()) {
        m.to_quadratic(target, &|_| None);
        m.elem_region.resize(m.elems.len(), 0);
    }
    for p in &ext.periodic {
        match periodic::match_periodic(&m, p) {
            Ok(pairs) => m.warnings.push(format!(
                "periodic '{}': {} node pair(s), {} facet pair(s) matched (max error {:.2e} m)",
                p.name,
                pairs.nodes.len(),
                pairs.facets.len(),
                pairs.max_error
            )),
            Err(e) => m.warnings.push(format!("periodic '{}': {e}", p.name)),
        }
    }
    let rep = quality::mesh_report(&m);
    if rep.n_inverted > 0 {
        m.warnings
            .push(format!("quality: {} inverted or degenerate element(s) after the mesh options", rep.n_inverted));
    }
    Ok(m)
}

/// Sweeps a meshed 2D profile (Quad4 → hexahedra, Tri3 → tetrahedra) as the options of a
/// [`SweepSpec`] say.
pub fn apply_sweep(profile: &Mesh, s: &SweepSpec) -> Result<Mesh, String> {
    sweep::sweep(profile, &s.path, s.layers as usize, s.grading)
}
