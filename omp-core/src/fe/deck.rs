//! Solver input decks as finite element parts: the mesh of a Nastran bulk data file
//! (`.bdf`, `.nas`, `.dat`, [`super::nastran`]) or an Abaqus input file (`.inp`, [`super::abaqus`])
//! together with its material, shell thickness, constrained node sets and nodal loads.
//!
//! The deck's coordinates are in the deck's length unit (omp works in SI: a deck in mm needs the
//! import scale 0.001, and its moduli in MPa a factor 1e6). The part keeps one element type, the one
//! of the highest dimension present (as for the other mesh formats); the material is the one of the
//! property / section of the first element of that type.

use super::geom::V3;
use super::{ElemShape, Mesh};
use crate::geom::{GeomEntityKind, GeomInterfaceDef, GeomOp, NodeOverride};
use crate::model::{Project, Value};
use std::collections::HashMap;

/// Linear elastic isotropic material and section data of a deck.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PartMaterial {
    pub name: String,
    /// Young's modulus [deck units]
    pub e: f64,
    pub nu: f64,
    /// density [deck units]
    pub rho: f64,
    /// thermal expansion coefficient
    pub alpha: f64,
    /// shell thickness (PSHELL, *SHELL SECTION)
    pub thickness: Option<f64>,
    /// bar / beam cross-section area
    pub area: Option<f64>,
}

/// Constrained degrees of freedom of a node set (`dofs`: the digits 1–6, Nastran / Abaqus numbering:
/// 1–3 translations, 4–6 rotations), with the enforced value.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Constraint {
    pub name: String,
    /// mesh node indices
    pub nodes: Vec<u32>,
    pub dofs: String,
    pub value: f64,
}

/// Concentrated nodal load (in the global frame).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NodalLoad {
    pub name: String,
    /// mesh node index
    pub node: u32,
    pub force: V3,
    pub moment: V3,
}

/// A deck as a part: mesh, the deck id of every mesh node, material, constraints and loads.
#[derive(Clone, Debug, Default)]
pub struct DeckModel {
    pub mesh: Mesh,
    /// deck node (GRID / *NODE) id of each mesh node
    pub ids: Vec<i64>,
    pub material: Option<PartMaterial>,
    pub constraints: Vec<Constraint>,
    pub loads: Vec<NodalLoad>,
    pub warnings: Vec<String>,
}

impl DeckModel {
    /// Mesh node index of the deck node `id`.
    pub fn node_of(&self, id: i64) -> Option<u32> {
        self.ids.iter().position(|&i| i == id).map(|k| k as u32)
    }

    /// Sum of the nodal forces [deck units].
    pub fn total_force(&self) -> V3 {
        let mut f = [0.0f64; 3];
        for l in &self.loads {
            for k in 0..3 {
                f[k] += l.force[k];
            }
        }
        f
    }
}

/// Whether `path` is a Nastran bulk data file (by extension).
pub fn is_nastran(path: &str) -> bool {
    let l = path.to_lowercase();
    [".bdf", ".nas", ".dat", ".blk", ".bulk"].iter().any(|e| l.ends_with(e))
}

/// Reads a Nastran or Abaqus deck as a part.
pub fn read(path: &str) -> Result<DeckModel, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    if is_nastran(path) {
        super::nastran::parse(&text)?.to_model()
    } else if path.to_lowercase().ends_with(".inp") {
        super::abaqus::parse(&text)?.to_model()
    } else {
        Err(format!("{path}: not a Nastran (.bdf, .nas, .dat) or Abaqus (.inp) deck"))
    }
}

/// Builds the mesh of the element type with the highest dimension (then the most elements) from
/// deck nodes and elements, renumbering the used nodes in order of first use. Returns the mesh and
/// the deck id of every mesh node.
pub(crate) fn build_mesh(
    nodes: &HashMap<i64, V3>,
    elems: &[(ElemShape, Vec<i64>)],
    warnings: &mut Vec<String>,
) -> Result<(Mesh, Vec<i64>), String> {
    let order = [
        ElemShape::Hex20,
        ElemShape::Tet10,
        ElemShape::Hex8,
        ElemShape::Tet4,
        ElemShape::Quad8,
        ElemShape::Tri6,
        ElemShape::Quad4,
        ElemShape::Tri3,
        ElemShape::Seg3,
        ElemShape::Seg2,
    ];
    let count = |s: ElemShape| elems.iter().filter(|e| e.0 == s).count();
    let best = order
        .into_iter()
        .filter(|s| count(*s) > 0)
        .max_by_key(|s| (s.dim(), count(*s)))
        .ok_or("no supported elements in the deck")?;
    let others: usize = elems.iter().filter(|e| e.0 != best).count();
    if others > 0 {
        warnings.push(format!(
            "{others} elements of other types than {best:?} are not part of the mesh (one element type per part)"
        ));
    }
    let mut index: HashMap<i64, u32> = HashMap::new();
    let mut ids: Vec<i64> = vec![];
    let mut xyz: Vec<V3> = vec![];
    let mut el: Vec<Vec<u32>> = vec![];
    for (_, conn) in elems.iter().filter(|e| e.0 == best) {
        let mut e = Vec::with_capacity(conn.len());
        for id in conn {
            let k = match index.get(id) {
                Some(k) => *k,
                None => {
                    let p = nodes.get(id).ok_or_else(|| format!("element references the undefined node {id}"))?;
                    let k = xyz.len() as u32;
                    index.insert(*id, k);
                    ids.push(*id);
                    xyz.push(*p);
                    k
                }
            };
            e.push(k);
        }
        el.push(e);
    }
    let mut m = Mesh { nodes: xyz, elems: el, shape: best, ..Default::default() };
    m.finalize();
    m.warnings.extend(warnings.iter().cloned());
    Ok((m, ids))
}

/// Unit system of a deck relative to SI (factors that convert a deck quantity to SI).
///
/// A deck carries no units. The length factor is the import scale of the geometry (an Abaqus or
/// Nastran deck in mm has 1e-3), the others follow from the consistent system the length implies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeckUnits {
    /// length [m per deck length]
    pub length: f64,
    /// force [N per deck force]
    pub force: f64,
    /// stress and modulus [Pa per deck pressure]
    pub pressure: f64,
    /// density [kg/m^3 per deck density]
    pub density: f64,
}

impl DeckUnits {
    /// SI: m, N, Pa, kg/m^3.
    pub const SI: DeckUnits = DeckUnits { length: 1.0, force: 1.0, pressure: 1.0, density: 1.0 };
    /// The usual consistent system of finite element decks in millimetres: mm, N, MPa, tonne/mm^3.
    pub const MM_N_MPA: DeckUnits = DeckUnits { length: 1e-3, force: 1.0, pressure: 1e6, density: 1e12 };

    /// The system of a deck imported with length scale `scale`: 1 is SI, 1e-3 the mm system. Any
    /// other scale keeps SI for force, pressure and density, and is reported by [`apply_deck`].
    pub fn from_length_scale(scale: f64) -> Option<DeckUnits> {
        if (scale - 1.0).abs() < 1e-12 {
            Some(Self::SI)
        } else if (scale - 1e-3).abs() < 1e-12 {
            Some(Self::MM_N_MPA)
        } else {
            None
        }
    }
}

/// What [`apply_deck`] created on the model.
#[derive(Clone, Debug, Default)]
pub struct DeckApplied {
    /// `fixed_support` components created
    pub supports: usize,
    /// `force` components created (forces and moments)
    pub loads: usize,
    /// the material and section of the deck were written to the part
    pub material: bool,
    /// deck data that could not be represented
    pub warnings: Vec<String>,
}

/// Longest list of distinct nodal load vectors turned into components.
const MAX_LOAD_GROUPS: usize = 64;

fn iface_name(prefix: &str, name: &str, taken: &[String]) -> String {
    let mut s = String::new();
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            s.push(ch.to_ascii_lowercase());
        } else if !s.ends_with('_') {
            s.push('_');
        }
    }
    let base = format!("{prefix}_{}", s.trim_matches('_'));
    let base = base.trim_end_matches('_').to_string();
    let mut cand = base.clone();
    let mut k = 2;
    while taken.contains(&cand) {
        cand = format!("{base}_{k}");
        k += 1;
    }
    cand
}

/// Applies the constraints, loads, material and section of `deck` to the FE part `part`, which must be
/// bound to the geometry asset that imports the deck's mesh (a `VolumeImport` / mesh import of the same
/// file), so that the node indices of the deck's mesh are those of the part's mesh.
///
/// * every constrained node set becomes a connection area of the geometry (an interface whose nodes
///   are listed, `NodeOverride`) wired to a `fixed_support` whose `cx..crz` flags are the DOFs of the
///   set (1-3 translations, 4-6 rotations), so partial sets give roller, symmetry and pinned supports;
/// * every distinct nodal force (and moment) vector on a node set becomes a `force` component on its
///   connection area, with the vector times the number of nodes as the total (split equally); more than
///   64 distinct vectors are reported and left out;
/// * the deck's material (E, nu, rho, alpha) and the shell thickness or bar area are written to the
///   part's attributes.
///
/// Quantities are converted to SI with the unit system implied by the import scale of the part's
/// geometry ([`DeckUnits::from_length_scale`]); use [`apply_deck_with_units`] for another system.
/// Applying a deck again replaces the connection areas and components of the previous application
/// (those whose interface names start with `deck_`).
pub fn apply_deck(project: &mut Project, part: u32, deck: &DeckModel) -> Result<DeckApplied, String> {
    let scale = deck_import_scale(project, part);
    let mut warnings = vec![];
    let units = match scale.and_then(DeckUnits::from_length_scale) {
        Some(u) => u,
        None => {
            if let Some(s) = scale {
                warnings.push(format!("import scale {s} has no matching unit system: force, pressure and density of the deck are taken as SI (use apply_deck_with_units)"));
            }
            DeckUnits { length: scale.unwrap_or(1.0), ..DeckUnits::SI }
        }
    };
    let mut r = apply_deck_with_units(project, part, deck, &units)?;
    warnings.append(&mut r.warnings);
    r.warnings = warnings;
    Ok(r)
}

/// Import scale and offset of the mesh import of the geometry bound to `part`.
fn deck_import_frame(project: &Project, part: u32) -> Option<(f64, [f64; 3])> {
    let aid = project.comp(part)?.geom.as_ref()?.asset_id;
    project.geometry(aid)?.features.iter().find_map(|f| match &f.shape {
        GeomOp::VolumeImport { src } | GeomOp::ShellMeshImport { src } => Some((src.scale, src.offset)),
        _ => None,
    })
}

/// Import scale of the mesh import of the geometry bound to `part`.
fn deck_import_scale(project: &Project, part: u32) -> Option<f64> {
    deck_import_frame(project, part).map(|f| f.0)
}

/// [`apply_deck`] with an explicit unit system.
pub fn apply_deck_with_units(
    project: &mut Project,
    part: u32,
    deck: &DeckModel,
    units: &DeckUnits,
) -> Result<DeckApplied, String> {
    let (asset_id, pos) = {
        let c = project.comp(part).ok_or_else(|| format!("no component with id {part}"))?;
        if !matches!(c.kind.as_str(), "fe_solid" | "fe_shell" | "fe_line") {
            return Err(format!(
                "a deck is applied to an FE part (fe_solid, fe_shell, fe_line), not to a '{}'",
                c.kind
            ));
        }
        let asset_id = c.geom.as_ref().map(|g| g.asset_id).ok_or_else(|| {
            format!("'{}' is not bound to a geometry asset: bind the geometry that imports the deck first", c.name)
        })?;
        (asset_id, c.pos)
    };
    let dim =
        project.geometry(asset_id).ok_or_else(|| format!("geometry asset {asset_id} of the part is missing"))?.dim;
    let mut out = DeckApplied { warnings: deck.warnings.clone(), ..Default::default() };
    let n_nodes = deck.mesh.nodes.len();

    // previous application
    let old: Vec<String> = project
        .geometry(asset_id)
        .map(|a| a.interfaces.iter().filter(|i| i.name.starts_with("deck_")).map(|i| i.name.clone()).collect())
        .unwrap_or_default();
    if !old.is_empty() {
        let stale: Vec<u32> = project
            .connections
            .iter()
            .filter_map(|c| {
                if c.a.comp == part && old.contains(&c.a.interface) {
                    Some(c.b.comp)
                } else if c.b.comp == part && old.contains(&c.b.interface) {
                    Some(c.a.comp)
                } else {
                    None
                }
            })
            .collect();
        for id in stale {
            if matches!(project.comp(id).map(|c| c.kind.as_str()), Some("fixed_support" | "force")) {
                project.remove(id);
            }
        }
        project.connections.retain(|c| {
            !((c.a.comp == part && old.contains(&c.a.interface)) || (c.b.comp == part && old.contains(&c.b.interface)))
        });
        if let Some(a) = project.geometry_mut(asset_id) {
            a.interfaces.retain(|i| !old.contains(&i.name));
            a.node_overrides.retain(|o| !old.contains(&o.interface_name));
        }
    }

    let entity_kind = match dim {
        crate::geom::GeomDim::D3 => GeomEntityKind::Face,
        crate::geom::GeomDim::D2 => GeomEntityKind::Line,
        crate::geom::GeomDim::D1 => GeomEntityKind::Point,
    };
    let mut taken: Vec<String> =
        project.geometry(asset_id).map(|a| a.interfaces.iter().map(|i| i.name.clone()).collect()).unwrap_or_default();
    // (interface, kind, params, label) of the components to create
    struct New {
        iface: String,
        kind: &'static str,
        name: String,
        params: Vec<(&'static str, Value)>,
    }
    let mut news: Vec<New> = vec![];
    let mut areas: Vec<(String, Vec<u32>)> = vec![];
    let mut add_area = |prefix: &str, label: &str, nodes: &[u32], taken: &mut Vec<String>| -> Option<String> {
        let nodes: Vec<u32> = nodes.iter().copied().filter(|&k| (k as usize) < n_nodes).collect();
        if nodes.is_empty() {
            return None;
        }
        let name = iface_name(prefix, label, taken);
        taken.push(name.clone());
        areas.push((name.clone(), nodes));
        Some(name)
    };

    for c in &deck.constraints {
        let Some(name) = add_area("deck_spc", &c.name, &c.nodes, &mut taken) else {
            out.warnings.push(format!("constraint '{}' has no node on the part", c.name));
            continue;
        };
        if c.value != 0.0 {
            out.warnings.push(format!("constraint '{}' enforces the value {}: a fixed support holds the DOFs at zero, use a prescribed motion for the displacement", c.name, c.value));
        }
        let has = |d: char| c.dofs.contains(d);
        news.push(New {
            iface: name,
            kind: "fixed_support",
            name: format!("Deck {}", c.name),
            params: vec![
                ("cx", Value::Bool(has('1'))),
                ("cy", Value::Bool(has('2'))),
                ("cz", Value::Bool(has('3'))),
                ("crx", Value::Bool(has('4'))),
                ("cry", Value::Bool(has('5'))),
                ("crz", Value::Bool(has('6'))),
            ],
        });
    }

    // nodal loads: one component per (load name, force, moment) vector, on the nodes that carry it
    let mut groups: Vec<(String, [u64; 6], V3, V3, Vec<u32>)> = vec![];
    for l in &deck.loads {
        let key = [
            l.force[0].to_bits(),
            l.force[1].to_bits(),
            l.force[2].to_bits(),
            l.moment[0].to_bits(),
            l.moment[1].to_bits(),
            l.moment[2].to_bits(),
        ];
        match groups.iter_mut().find(|g| g.0 == l.name && g.1 == key) {
            Some(g) => g.4.push(l.node),
            None => groups.push((l.name.clone(), key, l.force, l.moment, vec![l.node])),
        }
    }
    if groups.len() > MAX_LOAD_GROUPS {
        let nodes: usize = groups[MAX_LOAD_GROUPS..].iter().map(|g| g.4.len()).sum();
        out.warnings.push(format!("{} distinct nodal load vectors: only the first {MAX_LOAD_GROUPS} are applied ({nodes} nodal loads left out)", groups.len()));
        groups.truncate(MAX_LOAD_GROUPS);
    }
    for (name, _, force, moment, nodes) in groups {
        let cnt = nodes.len() as f64;
        let Some(iface) = add_area("deck_load", &name, &nodes, &mut taken) else { continue };
        let mut emit = |ty: &str, v: V3, f: f64| {
            if v.iter().all(|x| *x == 0.0) {
                return;
            }
            news.push(New {
                iface: iface.clone(),
                kind: "force",
                name: format!("Deck {name}{}", if ty == "Moment" { " moment" } else { "" }),
                params: vec![
                    ("type", Value::Choice(ty.into())),
                    ("mode", Value::Choice("Direction × f(t)".into())),
                    ("dir", Value::Vec3([v[0] * cnt * f, v[1] * cnt * f, v[2] * cnt * f])),
                    ("distribute", Value::Choice("Total (split equally)".into())),
                ],
            });
        };
        emit("Force", force, units.force);
        emit("Moment", moment, units.force * units.length);
    }

    // connection areas on the geometry; the node positions are scaled by the import scale of the part's mesh import
    let (length, offset) = deck_import_frame(project, part).unwrap_or((units.length, [0.0; 3]));
    if let Some(a) = project.geometry_mut(asset_id) {
        for (name, nodes) in &areas {
            a.interfaces.push(GeomInterfaceDef {
                name: name.clone(),
                entity_kind,
                selectors: vec![],
                surface_only: false,
                frame_axis: None,
                default_domain: None,
            });
            // The override carries the node positions (part frame, SI), not a topology hash: the interface
            // resolver snaps stored positions onto the part's mesh, which holds for any remesh or re-import of the
            // deck, whereas ids alone are only trusted when the mesh hash matches exactly (and "had no stored
            // position" is reported otherwise).
            let add_positions: Vec<[f64; 3]> = nodes
                .iter()
                .map(|&k| deck.mesh.nodes[k as usize])
                .map(|p| [p[0] * length + offset[0], p[1] * length + offset[1], p[2] * length + offset[2]])
                .collect();
            a.node_overrides.push(NodeOverride {
                interface_name: name.clone(),
                topology_hash: None,
                add_nodes: nodes.clone(),
                remove_nodes: vec![],
                add_positions,
                remove_positions: vec![],
            });
        }
    }
    crate::geom::sync::sync_geometries(project);

    // supports and loads, stacked at the sides of the part
    let (mut ys, mut yl) = (pos[1], pos[1]);
    for nw in news {
        let left = nw.kind == "fixed_support";
        let y = if left { &mut ys } else { &mut yl };
        let at = [pos[0] + if left { -260.0 } else { 260.0 }, *y];
        *y += 110.0;
        let id = project.add(nw.kind, at);
        if let Some(c) = project.comp_mut(id) {
            c.name = nw.name.clone();
            for (k, v) in nw.params {
                c.params.insert(k.into(), v);
            }
        }
        project.connect((id, "to"), (part, &nw.iface));
        if left {
            out.supports += 1;
        } else {
            out.loads += 1;
        }
    }

    // material and section
    if let Some(m) = &deck.material {
        let put = |c: &mut crate::model::Component, key: &str, v: f64| {
            if v.is_finite() && c.params.contains_key(key) {
                c.params.insert(key.into(), Value::Num(v));
            }
        };
        if let Some(c) = project.comp_mut(part) {
            put(c, "E", m.e * units.pressure);
            put(c, "nu", m.nu);
            put(c, "rho", m.rho * units.density);
            if m.alpha > 0.0 {
                put(c, "alpha", m.alpha);
            }
            if let Some(t) = m.thickness {
                put(c, "t", t * units.length);
            }
            if let Some(a) = m.area
                && a > 0.0
            {
                put(c, "d", (4.0 * a / std::f64::consts::PI).sqrt() * units.length);
            }
            c.material = None;
            out.material = true;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_mesh_keeps_highest_dimension_and_maps_ids() {
        let nodes: HashMap<i64, V3> =
            [(10, [0.0, 0.0, 0.0]), (20, [1.0, 0.0, 0.0]), (30, [0.0, 1.0, 0.0]), (40, [0.0, 0.0, 1.0])]
                .into_iter()
                .collect();
        let elems = vec![(ElemShape::Seg2, vec![10, 20]), (ElemShape::Tet4, vec![40, 10, 20, 30])];
        let mut w = vec![];
        let (m, ids) = build_mesh(&nodes, &elems, &mut w).unwrap();
        assert_eq!(m.shape, ElemShape::Tet4);
        assert_eq!(ids, vec![40, 10, 20, 30]);
        assert_eq!(m.elems, vec![vec![0, 1, 2, 3]]);
        assert_eq!(m.nodes[0], [0.0, 0.0, 1.0]);
        assert_eq!(w.len(), 1);
        let bad = vec![(ElemShape::Tet4, vec![1, 2, 3, 99])];
        assert!(build_mesh(&nodes, &bad, &mut w).is_err());
    }
}
