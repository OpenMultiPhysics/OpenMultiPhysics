//! Subassemblies: named groups of components and their internal connections that appear on the
//! model map as one block with exposed ports.
//!
//! # Model
//! * A definition ([`SubDef`]) is a small model map of its own (components, connections, notes) plus
//!   * **ports**: selected interfaces of its components promoted to the boundary, each with a port name
//!     ([`SubPort`]); the domain, role (owner / connector) and default side of a port are those of the
//!     interface it exposes, so a port works for any domain (3D mechanical, shaft, electrical pin, heat, gas,
//!     refrigerant, control signal, CFD, ...);
//!   * **exposed parameters**: a name, a default value and the attributes of inner components it sets
//!     ([`SubParam`]), so one definition can be instanced several times with different values. The value of
//!     an instance may be a case-setup reference (`[name]`) like any attribute.
//! * An instance is a component of kind [`KIND`] (`Component::sub`). Its box carries the ports; its
//!   `params` hold the values of the exposed parameters. Definitions may contain instances of other
//!   definitions (nesting).
//! * Definitions are stored in `Project::subs` (format 2). Models without subassemblies are unchanged.
//!
//! # Running
//! [`flatten`] turns the hierarchy into the ordinary flat model before the model check, the assembly and the
//! run, so the solvers do not know about subassemblies. Top-level components keep their ids; the components
//! inside instances get new ids and the path of instance names as name (`engine/cyl1/piston`), so result
//! channels and error messages name the full path. Every connection of a port is rewired to the inner
//! interface the port exposes (through nested ports), parameter values are written to the attributes they
//! are tied to. References by name between components (`Component | channel` of control blocks, the
//! `same_as` pump reference) are rewritten to the paths.
//!
//! # Editing
//! The model map shows one level at a time. [`enter`] swaps the contents of the current level for those of
//! a definition (the parent level is kept in `Project::nav`), [`exit`] writes them back. Everything that
//! edits `Project::components` / `connections` therefore also edits the inside of a subassembly. Saving and
//! running use [`rooted`] (all levels written back).

use crate::library::{self, InterfaceDef, ParamKind, Side};
use crate::model::{CaseParam, ChoiceCaseParam, Component, Connection, InterfaceRef, Note, Project, Value};
use crate::validate::Issue;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Component kind of an instance.
pub const KIND: &str = "subassembly";
/// Separator of the instance path in the names of flattened components.
pub const SEP: char = '/';
/// `SubFile::format` of a subassembly file.
pub const FILE_FORMAT: &str = "omp-subassembly-1";
/// File name ending of a subassembly file.
pub const FILE_EXT: &str = "ompsub.json";
/// Deepest nesting accepted.
const MAX_DEPTH: usize = 16;

/// An interface of an inner component promoted to the boundary of a subassembly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubPort {
    /// port name (unique in the definition); shown on the block and used in connections
    pub name: String,
    /// inner component (id inside the definition) and its interface; the interface may itself be a port
    /// of a nested instance
    pub comp: u32,
    pub interface: String,
    /// side of the block (None: the side the inner interface has on its component)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side: Option<Side>,
}

/// An attribute of an inner component set by an exposed parameter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubTarget {
    pub comp: u32,
    /// attribute key; for an inner instance the name of one of its exposed parameters
    pub key: String,
}

/// An exposed parameter of a subassembly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubParam {
    pub name: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub help: String,
    /// value of an instance that does not set it
    pub default: Value,
    pub targets: Vec<SubTarget>,
}

pub use crate::control_blocks::{SubVariant, SwappableFidelitySpec};

/// Definition of a subassembly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubDef {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// components of the inside; ids are local to the definition
    pub components: Vec<Component>,
    #[serde(default)]
    pub connections: Vec<Connection>,
    #[serde(default)]
    pub notes: Vec<Note>,
    pub next_id: u32,
    #[serde(default)]
    pub ports: Vec<SubPort>,
    #[serde(default)]
    pub params: Vec<SubParam>,
    /// Default fidelity variant name (empty / "default" uses the base `SubDef` contents).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub default_fidelity: String,
    /// Named swappable-fidelity variants (e.g. "detailed", "map", "rt") sharing the same boundary ports.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub variants: BTreeMap<String, SubVariant>,
}

/// What an instance component refers to.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SubRef {
    /// name of the definition in `Project::subs`
    pub def: String,
    /// interfaces of the block (the ports of the definition), kept up to date by [`sync_instances`]; not stored
    #[serde(skip)]
    pub ports: Vec<InterfaceDef>,
}

impl PartialEq for SubRef {
    fn eq(&self, o: &SubRef) -> bool {
        self.def == o.def
    }
}

/// A level of the model map that is not shown while a subassembly is open ([`enter`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    /// definition that was entered
    pub def: String,
    /// instance it was entered through (id in this level)
    pub inst: Option<u32>,
    /// name shown in the breadcrumb (instance name, else definition name)
    pub label: String,
    pub components: Vec<Component>,
    pub connections: Vec<Connection>,
    pub notes: Vec<Note>,
    pub next_id: u32,
}

// ---------------------------------------------------------------------------------------------
// queries
// ---------------------------------------------------------------------------------------------

pub fn is_instance(c: &Component) -> bool {
    c.sub.is_some()
}

/// Interfaces of an instance block (empty for other components).
pub fn interfaces(c: &Component) -> Vec<InterfaceDef> {
    c.sub.as_ref().map(|s| s.ports.clone()).unwrap_or_default()
}

/// Resolves an exposed port on a subassembly instance recursively down to the leaf component and
/// its interface name. Returns `None` if `c` is not a subassembly instance or the port cannot be
/// resolved.
pub fn resolve_port<'a>(p: &'a Project, c: &'a Component, port: &str) -> Option<(&'a Component, String)> {
    fn walk<'a>(subs: &'a [SubDef], def_name: &str, port: &str, depth: usize) -> Option<(&'a Component, String)> {
        if depth > MAX_DEPTH {
            return None;
        }
        let d = subs.iter().find(|d| d.name == def_name)?;
        let pt = d.ports.iter().find(|x| x.name == port)?;
        let inner = d.components.iter().find(|c| c.id == pt.comp)?;
        if let Some(sub) = &inner.sub {
            walk(subs, &sub.def, &pt.interface, depth + 1)
        } else {
            Some((inner, pt.interface.clone()))
        }
    }
    let sub = c.sub.as_ref()?;
    walk(&p.subs, &sub.def, port, 0)
}

/// The model contains instances (at any level that is open or stored).
pub fn has_instances(p: &Project) -> bool {
    p.components.iter().any(is_instance) || p.nav.iter().any(|f| f.components.iter().any(is_instance))
}

/// The model must be flattened for the model check and the run.
pub fn needs_flatten(p: &Project) -> bool {
    !p.nav.is_empty() || has_instances(p)
}

pub fn def<'a>(p: &'a Project, name: &str) -> Option<&'a SubDef> {
    p.subs.iter().find(|d| d.name == name)
}

/// Ids of the instances of definition `name` at the open level.
pub fn instances_of(p: &Project, name: &str) -> Vec<u32> {
    p.components.iter().filter(|c| c.sub.as_ref().is_some_and(|s| s.def == name)).map(|c| c.id).collect()
}

/// Definition the model map shows the inside of (None: the top level).
pub fn current_def(p: &Project) -> Option<&str> {
    p.nav.last().map(|f| f.def.as_str())
}

/// Names of the open levels, top first: the model name, then the instances entered.
pub fn breadcrumb(p: &Project) -> Vec<String> {
    let mut v = vec![p.name.clone()];
    v.extend(p.nav.iter().map(|f| f.label.clone()));
    v
}

/// Whether definition `outer` contains, at any depth, an instance of `inner`.
pub fn contains(subs: &[SubDef], outer: &str, inner: &str) -> bool {
    fn walk(subs: &[SubDef], outer: &str, inner: &str, depth: usize) -> bool {
        if depth > MAX_DEPTH {
            return true;
        }
        let Some(d) = subs.iter().find(|d| d.name == outer) else { return false };
        d.components
            .iter()
            .filter_map(|c| c.sub.as_ref())
            .any(|s| s.def == inner || walk(subs, &s.def, inner, depth + 1))
    }
    walk(subs, outer, inner, 0)
}

/// The model without the levels that are open: every definition holds its current contents, the top
/// level is shown. Borrowed when no definition is open.
pub fn rooted(p: &Project) -> Cow<'_, Project> {
    if p.nav.is_empty() {
        return Cow::Borrowed(p);
    }
    let mut q = p.clone();
    while exit(&mut q) {}
    Cow::Owned(q)
}

/// The two models describe the same model (open levels are written back before comparing; the cached
/// interfaces of instance blocks do not count).
pub fn same_model(a: &Project, b: &Project) -> bool {
    if a.nav.is_empty() && b.nav.is_empty() { a == b } else { rooted(a).as_ref() == rooted(b).as_ref() }
}

/// Interfaces of the ports of a definition, computed from its inner components.
fn port_defs(subs: &[SubDef], name: &str, depth: usize) -> Vec<InterfaceDef> {
    let Some(d) = subs.iter().find(|d| d.name == name) else { return vec![] };
    if depth > MAX_DEPTH {
        return vec![];
    }
    d.ports
        .iter()
        .filter_map(|pt| {
            let comp = d.components.iter().find(|c| c.id == pt.comp)?;
            let inner = match &comp.sub {
                Some(r) => port_defs(subs, &r.def, depth + 1),
                None => library::interfaces_of(comp),
            };
            let i = inner.into_iter().find(|x| x.name == pt.interface)?;
            Some(InterfaceDef {
                name: pt.name.clone(),
                domain: i.domain,
                owner: i.owner,
                side: pt.side.unwrap_or(i.side),
            })
        })
        .collect()
}

/// Interfaces of the ports of definition `def` (in the order of its ports; a port whose inner interface is gone is left out).
pub fn ports_of(p: &Project, def: &str) -> Vec<InterfaceDef> {
    port_defs(&p.subs, def, 0)
}

fn instance_ports(subs: &[SubDef], comps: &[Component]) -> Vec<(usize, Vec<InterfaceDef>)> {
    comps.iter().enumerate().filter_map(|(i, c)| c.sub.as_ref().map(|r| (i, port_defs(subs, &r.def, 0)))).collect()
}

fn apply_ports(comps: &mut [Component], up: Vec<(usize, Vec<InterfaceDef>)>) {
    for (i, v) in up {
        if let Some(r) = comps[i].sub.as_mut() {
            r.ports = v;
        }
    }
}

/// Recomputes the interfaces of every instance block (open level, stored levels, nested instances in the
/// definitions) from the ports of its definition. Call after loading a model and after editing ports.
pub fn sync_instances(p: &mut Project) {
    let up = instance_ports(&p.subs, &p.components);
    apply_ports(&mut p.components, up);
    for i in 0..p.nav.len() {
        let up = instance_ports(&p.subs, &p.nav[i].components);
        apply_ports(&mut p.nav[i].components, up);
    }
    for i in 0..p.subs.len() {
        let up = instance_ports(&p.subs, &p.subs[i].components);
        apply_ports(&mut p.subs[i].components, up);
    }
}

/// Mutable access to every level that can hold instances: the open level, the stored levels and the
/// definitions that are not open (the contents of an open definition are in the open level / a stored one).
fn scopes_mut(p: &mut Project) -> Vec<(&mut Vec<Component>, &mut Vec<Connection>)> {
    let Project { components, connections, nav, subs, .. } = p;
    let open: BTreeSet<String> = nav.iter().map(|f| f.def.clone()).collect();
    let mut v: Vec<(&mut Vec<Component>, &mut Vec<Connection>)> = vec![(components, connections)];
    for f in nav.iter_mut() {
        v.push((&mut f.components, &mut f.connections));
    }
    for d in subs.iter_mut().filter(|d| !open.contains(&d.name)) {
        v.push((&mut d.components, &mut d.connections));
    }
    v
}

/// Removes the connections that end at an interface that does not exist (a port that was deleted or renamed).
fn prune_connections(p: &mut Project) {
    let ports: BTreeMap<String, BTreeSet<String>> = p
        .subs
        .iter()
        .map(|d| (d.name.clone(), port_defs(&p.subs, &d.name, 0).into_iter().map(|x| x.name).collect()))
        .collect();
    for (comps, conns) in scopes_mut(p) {
        let bad: BTreeMap<u32, &BTreeSet<String>> = comps
            .iter()
            .filter_map(|c| c.sub.as_ref().and_then(|s| ports.get(&s.def)).map(|set| (c.id, set)))
            .collect();
        conns.retain(|cn| [&cn.a, &cn.b].iter().all(|r| bad.get(&r.comp).is_none_or(|set| set.contains(&r.interface))));
    }
}

// ---------------------------------------------------------------------------------------------
// names
// ---------------------------------------------------------------------------------------------

/// A name usable in a path: no separator, no `|` (references of control blocks), trimmed.
pub fn clean_name(s: &str) -> String {
    let t: String = s.chars().map(|c| if c == SEP || c == '|' { '-' } else { c }).collect();
    let t = t.trim().to_string();
    if t.is_empty() { "Subassembly".into() } else { t }
}

fn unique_in(taken: impl Fn(&str) -> bool, base: &str) -> String {
    if !taken(base) {
        return base.to_string();
    }
    let mut n = 2;
    loop {
        let cand = format!("{base}-{n}");
        if !taken(&cand) {
            return cand;
        }
        n += 1;
    }
}

fn unique_comp_name(comps: &[Component], base: &str) -> String {
    unique_in(|n| comps.iter().any(|c| c.name == n), base)
}

fn unique_def_name(subs: &[SubDef], base: &str) -> String {
    unique_in(|n| subs.iter().any(|d| d.name == n), base)
}

// ---------------------------------------------------------------------------------------------
// references by name between components
// ---------------------------------------------------------------------------------------------

/// Attribute keys whose text names another component: `Component | channel` (control blocks) or the bare name
/// (`same_as` of a pump).
const REF_KEYS: [&str; 3] = ["meas", "target", "same_as"];

/// Rewrites the component names in the reference texts of `c`; `f` maps a name to its new name (None: leave).
/// Returns the number of references changed.
fn rewrite_refs(c: &mut Component, f: &dyn Fn(&str) -> Option<String>) -> usize {
    let mut n = 0;
    for key in REF_KEYS {
        let Some(Value::Text(t)) = c.params.get_mut(key) else { continue };
        if key == "same_as" {
            if let Some(new) = f(t.trim()) {
                *t = new;
                n += 1;
            }
        } else if let Some((a, b)) = t.split_once('|')
            && let Some(new) = f(a.trim())
        {
            *t = format!("{new} | {}", b.trim());
            n += 1;
        }
    }
    n
}

// ---------------------------------------------------------------------------------------------
// flattening
// ---------------------------------------------------------------------------------------------

/// The flat model of a hierarchical one, with where each flat component and connection came from.
pub struct Flat {
    pub project: Project,
    /// flat component id -> (ids of the instances it is inside of, outermost first; its id in its own level)
    pub comp_trace: BTreeMap<u32, (Vec<u32>, u32)>,
    /// per flat connection: (ids of the instances it is inside of; index in its own level)
    pub conn_trace: Vec<(Vec<u32>, usize)>,
}

#[derive(Default)]
struct ScopeMap {
    /// local id -> flat id of the plain components
    ids: BTreeMap<u32, u32>,
    /// local id of an instance -> port name -> flat interface
    ports: BTreeMap<u32, BTreeMap<String, InterfaceRef>>,
    /// local id -> full path name (messages)
    names: BTreeMap<u32, String>,
    /// name relative to this level (`cyl1/piston`) -> flat name
    rel: BTreeMap<String, String>,
}

impl ScopeMap {
    fn resolve(&self, r: &InterfaceRef) -> Result<InterfaceRef, String> {
        if let Some(&id) = self.ids.get(&r.comp) {
            return Ok(InterfaceRef { comp: id, interface: r.interface.clone() });
        }
        if let Some(pm) = self.ports.get(&r.comp) {
            return pm.get(&r.interface).cloned().ok_or_else(|| {
                format!("'{}' has no port '{}'", self.names.get(&r.comp).cloned().unwrap_or_default(), r.interface)
            });
        }
        // an unknown component stays as it is: the model check reports it
        Ok(r.clone())
    }
}

struct Flattener<'a> {
    subs: &'a [SubDef],
    out: Project,
    comp_trace: BTreeMap<u32, (Vec<u32>, u32)>,
    conn_trace: Vec<(Vec<u32>, usize)>,
    stack: Vec<String>,
    case: usize,
}

/// 2D affine placement mapping a subassembly's local editor coordinates onto the flattened
/// model map around the parent instance's position.
#[derive(Clone, Copy)]
struct LayoutXform {
    origin: [f32; 2],
    src_center: [f32; 2],
    scale: f32,
}

impl LayoutXform {
    fn identity() -> Self {
        Self { origin: [0.0, 0.0], src_center: [0.0, 0.0], scale: 1.0 }
    }

    fn apply(self, p: [f32; 2]) -> [f32; 2] {
        [
            self.origin[0] + self.scale * (p[0] - self.src_center[0]),
            self.origin[1] + self.scale * (p[1] - self.src_center[1]),
        ]
    }
}

fn scope_bounds(comps: &[Component]) -> ([f32; 2], [f32; 2]) {
    if comps.is_empty() {
        return ([0.0, 0.0], [1.0, 1.0]);
    }
    let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
    for c in comps {
        let s = c.size.unwrap_or(library::MAP_BOX);
        for k in 0..2 {
            lo[k] = lo[k].min(c.pos[k] - 0.5 * s[k]);
            hi[k] = hi[k].max(c.pos[k] + 0.5 * s[k]);
        }
    }
    ([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])], [(hi[0] - lo[0]).max(1.0), (hi[1] - lo[1]).max(1.0)])
}

/// Collects `GeometryAsset` IDs referenced by `asset` (e.g. `Extrude2D`/`Revolve2D` profiles).
fn collect_nested_asset_ids(asset: &crate::geom::GeometryAsset, out: &mut Vec<u32>) {
    fn walk_feats(feats: &[crate::geom::GeomFeature], out: &mut Vec<u32>) {
        for f in feats {
            match &f.shape {
                crate::geom::GeomOp::Extrude2D { profile, .. } | crate::geom::GeomOp::Revolve2D { profile, .. } => {
                    match profile.as_ref() {
                        crate::geom::ExtrudeTarget::Inline { features } => walk_feats(features, out),
                        crate::geom::ExtrudeTarget::Profile { asset_id, .. } => out.push(*asset_id),
                    }
                }
                _ => {}
            }
        }
    }
    walk_feats(&asset.features, out);
}

fn remap_nested_asset_ids(asset: &mut crate::geom::GeometryAsset, map: &BTreeMap<u32, u32>) {
    fn walk_feats(feats: &mut [crate::geom::GeomFeature], map: &BTreeMap<u32, u32>) {
        for f in feats {
            match &mut f.shape {
                crate::geom::GeomOp::Extrude2D { profile, .. } | crate::geom::GeomOp::Revolve2D { profile, .. } => {
                    match profile.as_mut() {
                        crate::geom::ExtrudeTarget::Inline { features } => walk_feats(features, map),
                        crate::geom::ExtrudeTarget::Profile { asset_id, .. } => {
                            if let Some(&nid) = map.get(asset_id) {
                                *asset_id = nid;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    walk_feats(&mut asset.features, map);
}

fn subst_expr_text(text: &str, subs: &BTreeMap<String, Value>) -> Option<String> {
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut out = String::with_capacity(text.len());
    let mut changed = false;
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let format_val = |v: &Value| -> Option<String> {
        match v {
            Value::Num(x) => Some(crate::model::fmt_num(*x)),
            Value::Int(x) => Some(x.to_string()),
            Value::Param(p) => Some(format!("({})", p.trim())),
            _ => None,
        }
    };
    while i < bytes.len() {
        if bytes[i] == b'['
            && let Some(end) = text[i + 1..].find(']')
        {
            let inner = text[i + 1..i + 1 + end].trim();
            if let Some(v) = subs.get(inner)
                && let Some(rep) = format_val(v)
            {
                if text.trim() == &text[i..i + 2 + end]
                    && let Value::Param(p) = v
                {
                    return Some(p.trim().to_string());
                }
                out.push_str(&format!("({rep})"));
                i += 2 + end;
                changed = true;
                continue;
            }
        }
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident(bytes[i]) {
                i += 1;
            }
            let ident = &text[start..i];
            if let Some(v) = subs.get(ident)
                && let Some(rep) = format_val(v)
            {
                if text.trim() == ident {
                    if let Value::Param(p) = v {
                        return Some(p.trim().to_string());
                    }
                    return Some(rep);
                }
                out.push_str(&format!("({rep})"));
                changed = true;
                continue;
            }
            out.push_str(ident);
            continue;
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    changed.then_some(out)
}

fn subst_param_num(p: &mut crate::geom::ParamNum, subs: &BTreeMap<String, Value>) -> bool {
    let crate::geom::ParamNum::Expr(text) = p else { return false };
    let Some(rep) = subst_expr_text(text, subs) else { return false };
    if let Ok(v) = rep.trim().parse::<f64>()
        && v.is_finite()
    {
        *p = crate::geom::ParamNum::Num(v);
    } else {
        *p = crate::geom::ParamNum::Expr(rep);
    }
    true
}

fn subst_v2(v: &mut [crate::geom::ParamNum; 2], subs: &BTreeMap<String, Value>) -> bool {
    let mut c = subst_param_num(&mut v[0], subs);
    c |= subst_param_num(&mut v[1], subs);
    c
}

fn subst_v3(v: &mut [crate::geom::ParamNum; 3], subs: &BTreeMap<String, Value>) -> bool {
    let mut c = subst_param_num(&mut v[0], subs);
    c |= subst_param_num(&mut v[1], subs);
    c |= subst_param_num(&mut v[2], subs);
    c
}

fn subst_features_params(feats: &mut [crate::geom::GeomFeature], subs: &BTreeMap<String, Value>) -> bool {
    use crate::geom::{ExtrudeTarget, GeomOp};
    let mut changed = false;
    for feat in feats {
        if !feat.enabled {
            continue;
        }
        match &mut feat.shape {
            GeomOp::Line { a, b } => {
                changed |= subst_v3(a, subs);
                changed |= subst_v3(b, subs);
            }
            GeomOp::Arc { center, start, axis, angle_deg } => {
                changed |= subst_v3(center, subs);
                changed |= subst_v3(start, subs);
                changed |= subst_v3(axis, subs);
                changed |= subst_param_num(angle_deg, subs);
            }
            GeomOp::Polyline { pts, .. } => {
                for p in pts {
                    changed |= subst_v3(p, subs);
                }
            }
            GeomOp::Helix { center, axis, radius, pitch, turns } => {
                changed |= subst_v3(center, subs);
                changed |= subst_v3(axis, subs);
                changed |= subst_param_num(radius, subs);
                changed |= subst_param_num(pitch, subs);
                changed |= subst_param_num(turns, subs);
            }
            GeomOp::Spline { ctrl, .. } => {
                for p in ctrl {
                    changed |= subst_v3(p, subs);
                }
            }
            GeomOp::Rect { center, size, angle_deg } => {
                changed |= subst_v2(center, subs);
                changed |= subst_v2(size, subs);
                changed |= subst_param_num(angle_deg, subs);
            }
            GeomOp::Circle { center, radius } => {
                changed |= subst_v2(center, subs);
                changed |= subst_param_num(radius, subs);
            }
            GeomOp::Ellipse { center, semi, angle_deg } => {
                changed |= subst_v2(center, subs);
                changed |= subst_v2(semi, subs);
                changed |= subst_param_num(angle_deg, subs);
            }
            GeomOp::Polygon { pts } => {
                for p in pts {
                    changed |= subst_v2(p, subs);
                }
            }
            GeomOp::RegularPolygon { center, radius, angle_deg, .. } => {
                changed |= subst_v2(center, subs);
                changed |= subst_param_num(radius, subs);
                changed |= subst_param_num(angle_deg, subs);
            }
            GeomOp::AirfoilNaca { chord, origin, angle_deg, .. } => {
                changed |= subst_param_num(chord, subs);
                changed |= subst_v2(origin, subs);
                changed |= subst_param_num(angle_deg, subs);
            }
            GeomOp::Sketch { start, .. } => {
                changed |= subst_v2(start, subs);
            }
            GeomOp::Box { center, size, rot_deg } => {
                changed |= subst_v3(center, subs);
                changed |= subst_v3(size, subs);
                changed |= subst_v3(rot_deg, subs);
            }
            GeomOp::Sphere { center, radius } => {
                changed |= subst_v3(center, subs);
                changed |= subst_param_num(radius, subs);
            }
            GeomOp::Cylinder { a, b, radius } => {
                changed |= subst_v3(a, subs);
                changed |= subst_v3(b, subs);
                changed |= subst_param_num(radius, subs);
            }
            GeomOp::Cone { a, b, ra, rb } => {
                changed |= subst_v3(a, subs);
                changed |= subst_v3(b, subs);
                changed |= subst_param_num(ra, subs);
                changed |= subst_param_num(rb, subs);
            }
            GeomOp::Torus { center, axis, major, minor } => {
                changed |= subst_v3(center, subs);
                changed |= subst_v3(axis, subs);
                changed |= subst_param_num(major, subs);
                changed |= subst_param_num(minor, subs);
            }
            GeomOp::Ellipsoid { center, semi } => {
                changed |= subst_v3(center, subs);
                changed |= subst_v3(semi, subs);
            }
            GeomOp::Gear {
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
                lightening_hole_radius_m,
                center,
                rot_deg,
                phase_deg,
                ..
            } => {
                changed |= subst_param_num(module_m, subs);
                changed |= subst_param_num(pressure_angle_deg, subs);
                changed |= subst_param_num(helix_angle_deg, subs);
                changed |= subst_param_num(shaft_angle_deg, subs);
                changed |= subst_param_num(face_width_m, subs);
                changed |= subst_param_num(profile_shift, subs);
                changed |= subst_param_num(ha_star, subs);
                changed |= subst_param_num(hf_star, subs);
                changed |= subst_param_num(rho_fp_star, subs);
                changed |= subst_param_num(backlash_m, subs);
                changed |= subst_param_num(tip_relief_m, subs);
                changed |= subst_param_num(tip_relief_len_frac, subs);
                changed |= subst_param_num(tip_relief_exp, subs);
                changed |= subst_param_num(root_relief_m, subs);
                changed |= subst_param_num(profile_crowning_m, subs);
                changed |= subst_param_num(lead_crowning_m, subs);
                changed |= subst_param_num(end_relief_m, subs);
                changed |= subst_param_num(helix_slope_mod_m, subs);
                changed |= subst_param_num(tip_chamfer_m, subs);
                changed |= subst_param_num(edge_chamfer_m, subs);
                changed |= subst_param_num(bore_radius_m, subs);
                changed |= subst_param_num(rim_thickness_m, subs);
                changed |= subst_param_num(hub_radius_m, subs);
                changed |= subst_param_num(hub_length_m, subs);
                changed |= subst_param_num(web_thickness_m, subs);
                changed |= subst_param_num(lightening_hole_radius_m, subs);
                changed |= subst_v3(center, subs);
                changed |= subst_v3(rot_deg, subs);
                changed |= subst_param_num(phase_deg, subs);
            }
            GeomOp::GearRack {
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
                ..
            } => {
                changed |= subst_param_num(module_m, subs);
                changed |= subst_param_num(pressure_angle_deg, subs);
                changed |= subst_param_num(helix_angle_deg, subs);
                changed |= subst_param_num(face_width_m, subs);
                changed |= subst_param_num(backing_height_m, subs);
                changed |= subst_param_num(ha_star, subs);
                changed |= subst_param_num(hf_star, subs);
                changed |= subst_param_num(backlash_m, subs);
                changed |= subst_param_num(tip_relief_m, subs);
                changed |= subst_param_num(lead_crowning_m, subs);
                changed |= subst_param_num(edge_chamfer_m, subs);
                changed |= subst_v3(center, subs);
                changed |= subst_v3(rot_deg, subs);
            }
            GeomOp::Extrude2D { profile, origin, rot_deg, dir } => {
                changed |= subst_v3(origin, subs);
                changed |= subst_v3(rot_deg, subs);
                changed |= subst_v3(dir, subs);
                if let ExtrudeTarget::Inline { features } = profile.as_mut() {
                    changed |= subst_features_params(features, subs);
                }
            }
            GeomOp::Revolve2D { profile, origin, rot_deg, axis_origin, axis_dir, angle_deg } => {
                changed |= subst_v3(origin, subs);
                changed |= subst_v3(rot_deg, subs);
                changed |= subst_v3(axis_origin, subs);
                changed |= subst_v3(axis_dir, subs);
                changed |= subst_param_num(angle_deg, subs);
                if let ExtrudeTarget::Inline { features } = profile.as_mut() {
                    changed |= subst_features_params(features, subs);
                }
            }
            GeomOp::Transform { translate, rot_deg, scale } => {
                changed |= subst_v3(translate, subs);
                changed |= subst_v3(rot_deg, subs);
                changed |= subst_param_num(scale, subs);
            }
            GeomOp::Fillet { radius, .. } => changed |= subst_param_num(radius, subs),
            GeomOp::Chamfer { dist, .. } => changed |= subst_param_num(dist, subs),
            GeomOp::PointsCsv { .. }
            | GeomOp::ShellMeshImport { .. }
            | GeomOp::SurfaceImport { .. }
            | GeomOp::VolumeImport { .. }
            | GeomOp::CompoundPartition { .. }
            | GeomOp::Unknown => {}
        }
    }
    changed
}

/// Clone-on-write specialization of `asset_id` in `proj.geometries` when `subs` overrides parameters
/// referenced in `ParamNum`/`ParamV3` expressions (recursing into `ExtrudeTarget::Profile` references).
fn specialize_asset(proj: &mut Project, asset_id: u32, subs: &BTreeMap<String, Value>, label: &str) -> u32 {
    if subs.is_empty() {
        return asset_id;
    }
    let Some(mut cloned) = proj.geometry(asset_id).cloned() else {
        return asset_id;
    };
    let mut nested_ids = Vec::new();
    collect_nested_asset_ids(&cloned, &mut nested_ids);
    let mut nested_map = BTreeMap::new();
    for nid in nested_ids {
        let new_nid = specialize_asset(proj, nid, subs, label);
        if new_nid != nid {
            nested_map.insert(nid, new_nid);
        }
    }
    let nested_changed = !nested_map.is_empty();
    if nested_changed {
        remap_nested_asset_ids(&mut cloned, &nested_map);
    }
    let self_changed = subst_features_params(&mut cloned.features, subs);
    if !self_changed && !nested_changed {
        return asset_id;
    }
    cloned.name = format!("{} ({label})", cloned.name);
    proj.add_geometry(cloned)
}

/// Writes the exposed parameter values of instance `inst` into the components of its definition.
fn apply_params(def: &SubDef, inst: &Component, comps: &mut [Component]) -> BTreeMap<String, Value> {
    let mut map = BTreeMap::new();
    for sp in &def.params {
        let v = inst.params.get(&sp.name).cloned().unwrap_or_else(|| sp.default.clone());
        map.insert(sp.name.clone(), v.clone());
        let unit = inst.units.get(&sp.name);
        let prefix = format!("{}.", sp.name);
        let exprs: Vec<(String, String)> = inst
            .fn_exprs
            .iter()
            .filter_map(|(k, t)| k.strip_prefix(&prefix).map(|rest| (rest.to_string(), t.clone())))
            .collect();
        for t in &sp.targets {
            let Some(c) = comps.iter_mut().find(|c| c.id == t.comp) else { continue };
            c.params.insert(t.key.clone(), v.clone());
            if let Some(u) = unit {
                c.units.insert(t.key.clone(), u.clone());
            }
            if !exprs.is_empty() {
                let own = format!("{}.", t.key);
                c.fn_exprs.retain(|k, _| !k.starts_with(&own));
                for (rest, tx) in &exprs {
                    c.fn_exprs.insert(format!("{own}{rest}"), tx.clone());
                }
            }
        }
    }
    map
}

impl Flattener<'_> {
    fn scope(
        &mut self,
        comps: &[Component],
        conns: &[Connection],
        prefix: &str,
        chain: &[u32],
        active_params: &BTreeMap<String, Value>,
        xform: LayoutXform,
    ) -> Result<ScopeMap, String> {
        let subs = self.subs;
        let top = chain.is_empty();
        let mut map = ScopeMap::default();
        let mut emitted: Vec<usize> = vec![];
        for c in comps {
            let path = format!("{prefix}{}", c.name);
            map.names.insert(c.id, path.clone());
            let Some(r) = &c.sub else {
                let fid = if top {
                    c.id
                } else {
                    let id = self.out.next_id;
                    self.out.next_id += 1;
                    id
                };
                let mut n = c.clone();
                n.id = fid;
                n.name = path.clone();
                if !top {
                    n.pos = xform.apply(c.pos);
                    if xform.scale < 1.0 {
                        let s = n.size.unwrap_or(library::MAP_BOX);
                        n.size = Some([
                            (s[0] * xform.scale).max(44.0_f32.min(s[0])),
                            (s[1] * xform.scale).max(34.0_f32.min(s[1])),
                        ]);
                    }
                }
                if let Some(gr) = n.geom.as_mut() {
                    gr.asset_id = specialize_asset(&mut self.out, gr.asset_id, active_params, &path);
                }
                map.ids.insert(c.id, fid);
                map.rel.insert(c.name.clone(), path);
                self.comp_trace.insert(fid, (chain.to_vec(), c.id));
                self.out.components.push(n);
                emitted.push(self.out.components.len() - 1);
                continue;
            };
            if self.stack.len() >= MAX_DEPTH || self.stack.contains(&r.def) {
                return Err(format!("{path}: subassembly '{}' contains itself", r.def));
            }
            let def = subs
                .iter()
                .find(|d| d.name == r.def)
                .ok_or_else(|| format!("{path}: unknown subassembly '{}'", r.def))?;
            let fid_spec = SwappableFidelitySpec {
                default_fidelity: def.default_fidelity.clone(),
                variants: def.variants.clone(),
            };
            let (_, active_var) = fid_spec.resolve_fidelity(c, &self.out.cases, self.case)?;
            let (base_comps, base_conns, base_ports) = match active_var {
                Some(v) => (&v.components, &v.connections, &v.ports),
                None => (&def.components, &def.connections, &def.ports),
            };
            let mut inner = base_comps.clone();
            let inst_map = apply_params(def, c, &mut inner);
            let mut merged_params = active_params.clone();
            merged_params.extend(inst_map);
            let inst_world = if top { c.pos } else { xform.apply(c.pos) };
            let inst_box = c.size.unwrap_or_else(|| block_size(&port_defs(subs, &r.def, 0)));
            let (src_center, src_span) = scope_bounds(&inner);
            let target_box = [inst_box[0] * xform.scale * 1.2, inst_box[1] * xform.scale * 1.2];
            let fit = (target_box[0] / src_span[0]).min(target_box[1] / src_span[1]);
            let local_scale = fit.clamp(0.55, 1.0);
            let child_xform =
                LayoutXform { origin: inst_world, src_center, scale: (xform.scale * local_scale).clamp(0.45, 1.0) };
            let mut ch = chain.to_vec();
            ch.push(c.id);
            self.stack.push(def.name.clone());
            let m = self.scope(&inner, base_conns, &format!("{path}{SEP}"), &ch, &merged_params, child_xform);
            self.stack.pop();
            let m = m?;
            let mut pm = BTreeMap::new();
            for pt in base_ports {
                let tgt = InterfaceRef { comp: pt.comp, interface: pt.interface.clone() };
                let fr = m.resolve(&tgt).map_err(|e| format!("{path}: port '{}': {e}", pt.name))?;
                pm.insert(pt.name.clone(), fr);
            }
            map.ports.insert(c.id, pm);
            for (k, v) in m.rel {
                map.rel.insert(format!("{}{SEP}{k}", c.name), v);
            }
        }
        for (i, cn) in conns.iter().enumerate() {
            let mut n = cn.clone();
            n.a = map.resolve(&cn.a).map_err(|e| format!("{prefix}connection {i}: {e}"))?;
            n.b = map.resolve(&cn.b).map_err(|e| format!("{prefix}connection {i}: {e}"))?;
            if !top {
                for pt in &mut n.pts {
                    *pt = xform.apply(*pt);
                }
            }
            self.out.connections.push(n);
            self.conn_trace.push((chain.to_vec(), i));
        }
        if !top {
            let rel = &map.rel;
            for idx in emitted {
                rewrite_refs(&mut self.out.components[idx], &|name| rel.get(name).cloned());
            }
        }
        Ok(map)
    }
}

/// Flattens the hierarchical model `p` (its levels are written back first): see the module documentation.
pub fn flatten(p: &Project) -> Result<Flat, String> {
    flatten_for_case(p, 0)
}

/// Flattens the hierarchical model `p` for a specific Case Setup index `case`, resolving swappable-fidelity subassemblies.
pub fn flatten_for_case(p: &Project, case: usize) -> Result<Flat, String> {
    let root = rooted(p);
    let root: &Project = &root;
    let top_next = root.components.iter().map(|c| c.id + 1).max().unwrap_or(1);
    let out = Project {
        name: root.name.clone(),
        description: root.description.clone(),
        components: vec![],
        connections: vec![],
        notes: root.notes.clone(),
        study: root.study.clone(),
        cases: root.cases.clone(),
        next_id: root.next_id.max(top_next),
        format: root.format,
        subs: vec![],
        nav: vec![],
        geometries: root.geometries.clone(),
        next_geom_id: root.next_geom_id,
        opt: root.opt.clone(),
        mc: root.mc.clone(),
        inverse: root.inverse.clone(),
        physics_flags: root.physics_flags.clone(),
        materials: root.materials.clone(),
        tables: root.tables.clone(),
        scripts: root.scripts.clone(),
        assemblies: root.assemblies.clone(),
        cad_documents: root.cad_documents.clone(),
        workflow: root.workflow,
    };
    let mut fx =
        Flattener { subs: &root.subs, out, comp_trace: BTreeMap::new(), conn_trace: vec![], stack: vec![], case };
    let empty_params = BTreeMap::new();
    fx.scope(&root.components, &root.connections, "", &[], &empty_params, LayoutXform::identity())?;
    let mut used: BTreeSet<u32> = BTreeSet::new();
    let mut stack: Vec<u32> = fx.out.components.iter().filter_map(|c| c.geom.as_ref().map(|g| g.asset_id)).collect();
    while let Some(aid) = stack.pop() {
        if !used.insert(aid) {
            continue;
        }
        if let Some(asset) = fx.out.geometry(aid) {
            let mut nested = Vec::new();
            collect_nested_asset_ids(asset, &mut nested);
            stack.extend(nested);
        }
    }
    fx.out.geometries.retain(|a| used.contains(&a.id));
    crate::geom::sync::sync_geometries(&mut fx.out);
    Ok(Flat { project: fx.out, comp_trace: fx.comp_trace, conn_trace: fx.conn_trace })
}

/// The flat model a run, preview or assembly works on: None when the model has no subassemblies (use `p` as it is).
pub fn flatten_for_run(p: &Project) -> Result<Option<Project>, String> {
    flatten_for_run_case(p, 0)
}

/// Case-aware variant of [`flatten_for_run`] resolving swappable-fidelity subassemblies for `case`.
pub fn flatten_for_run_case(p: &Project, case: usize) -> Result<Option<Project>, String> {
    if !needs_flatten(p) {
        return Ok(None);
    }
    flatten_for_case(p, case).map(|f| Some(f.project))
}

/// Model check of a hierarchical model: the issues of the flat model, attached to what the model map shows
/// (the block of the instance when the problem is inside it; messages name the full path).
pub fn validate(p: &Project) -> Vec<Issue> {
    if !needs_flatten(p) {
        return crate::validate::validate(p);
    }
    let flat = match flatten(p) {
        Ok(f) => f,
        Err(e) => return vec![Issue { error: true, comp: None, conn: None, msg: format!("subassembly: {e}") }],
    };
    let nav: Option<Vec<u32>> = p.nav.iter().map(|f| f.inst).collect();
    let mut issues = crate::validate::validate(&flat.project);
    for i in &mut issues {
        if let Some(c) = i.comp {
            let name = flat.project.comp(c).map(|x| x.name.clone()).unwrap_or_default();
            match (flat.comp_trace.get(&c), &nav) {
                (Some((chain, local)), Some(n)) if chain == n => i.comp = Some(*local),
                (Some((chain, _)), Some(n)) if chain.len() > n.len() && chain[..n.len()] == n[..] => {
                    i.comp = Some(chain[n.len()]);
                    let rel = name.splitn(n.len() + 2, SEP).nth(n.len() + 1).unwrap_or(&name).to_string();
                    i.msg = format!("{rel}: {}", i.msg);
                }
                _ => {
                    i.comp = None;
                    i.msg = format!("{name}: {}", i.msg);
                }
            }
        }
        if let Some(ci) = i.conn {
            i.conn = match (flat.conn_trace.get(ci), &nav) {
                (Some((chain, idx)), Some(n)) if chain == n => Some(*idx),
                _ => None,
            };
        }
    }
    issues
}

// ---------------------------------------------------------------------------------------------
// instances
// ---------------------------------------------------------------------------------------------

/// Default box size of an instance block for its ports.
fn block_size(ports: &[InterfaceDef]) -> [f32; 2] {
    let n = |s: Side| ports.iter().filter(|p| p.side == s).count() as f32;
    let (l, r, t, b) = (n(Side::Left), n(Side::Right), n(Side::Top), n(Side::Bottom));
    [(36.0 * t.max(b) + 60.0).max(130.0), (24.0 * l.max(r) + 40.0).max(90.0)]
}

/// Initial exposed-parameter values of an instance of `def`.
fn default_values(d: &SubDef) -> BTreeMap<String, Value> {
    d.params.iter().map(|sp| (sp.name.clone(), sp.default.clone())).collect()
}

fn make_instance(p: &mut Project, def: &str, pos: [f32; 2], name: &str) -> Result<u32, String> {
    let d = self::def(p, def).ok_or_else(|| format!("no subassembly '{def}'"))?;
    if p.nav.iter().any(|f| f.def == def || contains(&p.subs, def, &f.def)) {
        return Err(format!("'{def}' cannot be placed inside itself (the subassembly you are editing contains it)"));
    }
    let ports = port_defs(&p.subs, def, 0);
    let params = default_values(d);
    let id = p.next_id;
    p.next_id += 1;
    let name = unique_comp_name(&p.components, &clean_name(name));
    p.components.push(Component {
        id,
        kind: KIND.into(),
        name,
        pos,
        params,
        note: String::new(),
        legacy_fe: None,
        interface_places: BTreeMap::new(),
        size: Some(block_size(&ports)),
        image: None,
        units: BTreeMap::new(),
        fn_exprs: BTreeMap::new(),
        sub: Some(SubRef { def: def.to_string(), ports }),
        geom: None,
        mag_regions: None,
        material: None,
        table_links: Default::default(),
        cad_link: None,
    });
    Ok(id)
}

/// Places an instance of definition `def` on the open level; returns its id.
pub fn add_instance(p: &mut Project, def: &str, pos: [f32; 2], name: Option<&str>) -> Result<u32, String> {
    make_instance(p, def, pos, name.unwrap_or(def))
}

// ---------------------------------------------------------------------------------------------
// entering and leaving
// ---------------------------------------------------------------------------------------------

/// Opens definition `def` on the model map; `inst` is the instance it is entered through (if any).
pub fn enter_def(p: &mut Project, def: &str, inst: Option<u32>) -> Result<(), String> {
    let d = self::def(p, def).ok_or_else(|| format!("no subassembly '{def}'"))?.clone();
    if p.nav.iter().any(|f| f.def == def) {
        return Err(format!("'{def}' is open already"));
    }
    let label = inst.and_then(|i| p.comp(i)).map(|c| c.name.clone()).unwrap_or_else(|| def.to_string());
    let frame = Frame {
        def: def.to_string(),
        inst,
        label,
        components: std::mem::replace(&mut p.components, d.components),
        connections: std::mem::replace(&mut p.connections, d.connections),
        notes: std::mem::replace(&mut p.notes, d.notes),
        next_id: std::mem::replace(&mut p.next_id, d.next_id),
    };
    p.nav.push(frame);
    Ok(())
}

/// Opens the inside of an instance.
pub fn enter(p: &mut Project, inst: u32) -> Result<String, String> {
    let def = p.comp(inst).and_then(|c| c.sub.as_ref()).map(|s| s.def.clone()).ok_or("not a subassembly instance")?;
    enter_def(p, &def, Some(inst))?;
    Ok(def)
}

/// Closes the open definition (its contents are written back); false at the top level.
pub fn exit(p: &mut Project) -> bool {
    let Some(f) = p.nav.pop() else { return false };
    let comps = std::mem::replace(&mut p.components, f.components);
    let conns = std::mem::replace(&mut p.connections, f.connections);
    let notes = std::mem::replace(&mut p.notes, f.notes);
    let next = std::mem::replace(&mut p.next_id, f.next_id);
    if let Some(d) = p.subs.iter_mut().find(|d| d.name == f.def) {
        d.components = comps;
        d.connections = conns;
        d.notes = notes;
        d.next_id = next;
    }
    sync_instances(p);
    prune_connections(p);
    true
}

/// Closes definitions until `depth` levels are open.
pub fn exit_to(p: &mut Project, depth: usize) {
    while p.nav.len() > depth && exit(p) {}
}

// ---------------------------------------------------------------------------------------------
// ports and exposed parameters
// ---------------------------------------------------------------------------------------------

fn open_def_index(p: &Project) -> Result<usize, String> {
    let name = current_def(p)
        .ok_or("open a subassembly first (enter it): ports and parameters belong to the subassembly being edited")?;
    p.subs.iter().position(|d| d.name == name).ok_or_else(|| format!("no subassembly '{name}'"))
}

/// Interfaces of component `id` of the open level (instances: their ports).
pub fn comp_interfaces(p: &Project, id: u32) -> Vec<InterfaceDef> {
    match p.comp(id) {
        Some(c) if c.sub.is_some() => interfaces(c),
        Some(c) => library::interfaces_of(c),
        None => vec![],
    }
}

/// Promotes `interface` of component `comp` (open level) to a port of the open definition. Returns the port name.
pub fn expose_port(p: &mut Project, comp: u32, interface: &str, name: Option<&str>) -> Result<String, String> {
    let di = open_def_index(p)?;
    let c = p.comp(comp).ok_or("no such component")?;
    if !comp_interfaces(p, comp).iter().any(|x| x.name == interface) {
        return Err(format!("{} has no interface '{interface}'", c.name));
    }
    if let Some(pt) = p.subs[di].ports.iter().find(|pt| pt.comp == comp && pt.interface == interface) {
        return Err(format!("{}.{interface} is already the port '{}'", c.name, pt.name));
    }
    let base = clean_name(&name.map(str::to_string).unwrap_or_else(|| format!("{}.{interface}", c.name)));
    let pname = unique_in(|n| p.subs[di].ports.iter().any(|x| x.name == n), &base);
    p.subs[di].ports.push(SubPort { name: pname.clone(), comp, interface: interface.to_string(), side: None });
    Ok(pname)
}

/// Rewrites the connections and box places of every instance of `def` for a renamed (`new`: Some) or removed port.
fn retarget_port(p: &mut Project, def: &str, old: &str, new: Option<&str>) {
    for (comps, conns) in scopes_mut(p) {
        let ids: BTreeSet<u32> =
            comps.iter().filter(|c| c.sub.as_ref().is_some_and(|s| s.def == def)).map(|c| c.id).collect();
        if ids.is_empty() {
            continue;
        }
        match new {
            Some(n) => {
                for cn in conns.iter_mut() {
                    for r in [&mut cn.a, &mut cn.b] {
                        if ids.contains(&r.comp) && r.interface == old {
                            r.interface = n.to_string();
                        }
                    }
                }
                for c in comps.iter_mut().filter(|c| ids.contains(&c.id)) {
                    if let Some(pl) = c.interface_places.remove(old) {
                        c.interface_places.insert(n.to_string(), pl);
                    }
                }
            }
            None => {
                conns.retain(|cn| {
                    !((ids.contains(&cn.a.comp) && cn.a.interface == old)
                        || (ids.contains(&cn.b.comp) && cn.b.interface == old))
                });
                for c in comps.iter_mut().filter(|c| ids.contains(&c.id)) {
                    c.interface_places.remove(old);
                }
            }
        }
    }
}

/// Removes port `name` of definition `def`; the connections to it in every level are deleted.
pub fn remove_port(p: &mut Project, def: &str, name: &str) -> Result<(), String> {
    let d = p.subs.iter_mut().find(|d| d.name == def).ok_or_else(|| format!("no subassembly '{def}'"))?;
    let n = d.ports.len();
    d.ports.retain(|x| x.name != name);
    if d.ports.len() == n {
        return Err(format!("'{def}' has no port '{name}'"));
    }
    retarget_port(p, def, name, None);
    sync_instances(p);
    Ok(())
}

/// Renames port `old` of definition `def`; connections follow.
pub fn rename_port(p: &mut Project, def: &str, old: &str, new: &str) -> Result<(), String> {
    let new = clean_name(new);
    if new == old {
        return Ok(());
    }
    let d = p.subs.iter_mut().find(|d| d.name == def).ok_or_else(|| format!("no subassembly '{def}'"))?;
    if d.ports.iter().any(|x| x.name == new) {
        return Err(format!("'{def}' has a port '{new}' already"));
    }
    let pt = d.ports.iter_mut().find(|x| x.name == old).ok_or_else(|| format!("'{def}' has no port '{old}'"))?;
    pt.name = new.clone();
    retarget_port(p, def, old, Some(&new));
    sync_instances(p);
    Ok(())
}

/// Moves a port to another side of the block (None: the side of the inner interface).
pub fn set_port_side(p: &mut Project, def: &str, port: &str, side: Option<Side>) -> Result<(), String> {
    let d = p.subs.iter_mut().find(|d| d.name == def).ok_or_else(|| format!("no subassembly '{def}'"))?;
    d.ports.iter_mut().find(|x| x.name == port).ok_or_else(|| format!("'{def}' has no port '{port}'"))?.side = side;
    sync_instances(p);
    Ok(())
}

/// The library attribute a target stands for (to edit and read exposed parameters like attributes).
fn target_def(subs: &[SubDef], comps: &[Component], t: &SubTarget, depth: usize) -> Option<&'static library::ParamDef> {
    if depth > MAX_DEPTH {
        return None;
    }
    let c = comps.iter().find(|c| c.id == t.comp)?;
    match &c.sub {
        Some(r) => {
            let d = subs.iter().find(|d| d.name == r.def)?;
            let sp = d.params.iter().find(|x| x.name == t.key)?;
            target_def(subs, &d.components, sp.targets.first()?, depth + 1)
        }
        None => library::def(&c.kind)?.param(&t.key),
    }
}

/// The library attribute an exposed parameter of `def` stands for (that of its first target).
pub fn param_def(p: &Project, def: &str, param: &str) -> Option<&'static library::ParamDef> {
    let d = self::def(p, def)?;
    let sp = d.params.iter().find(|x| x.name == param)?;
    target_def(&p.subs, &d.components, sp.targets.first()?, 0)
}

/// Kind of attribute an exposed parameter of `def` is (that of its first target).
pub fn param_kind(p: &Project, def: &str, param: &str) -> Option<&'static ParamKind> {
    param_def(p, def, param).map(|pd| &pd.kind)
}

/// Unit text of an attribute kind (empty when it has none).
pub fn kind_unit(k: &ParamKind) -> String {
    match k {
        ParamKind::Num(u) | ParamKind::Vec3(u) => u.to_string(),
        ParamKind::Func(_, y) => y.to_string(),
        _ => String::new(),
    }
}

/// The attribute behind a target of the open level: (kind, current value).
fn target_value(p: &Project, t: &SubTarget) -> Result<(Value, Option<&'static ParamKind>), String> {
    let c = p.comp(t.comp).ok_or("no such component")?;
    match &c.sub {
        Some(r) => {
            let d = self::def(p, &r.def).ok_or_else(|| format!("no subassembly '{}'", r.def))?;
            let sp = d.params.iter().find(|x| x.name == t.key).ok_or_else(|| {
                format!(
                    "{} has no exposed parameter '{}'; parameters: {}",
                    c.name,
                    t.key,
                    d.params.iter().map(|x| x.name.as_str()).collect::<Vec<_>>().join(", ")
                )
            })?;
            let v = c.params.get(&t.key).cloned().unwrap_or_else(|| sp.default.clone());
            Ok((
                v,
                target_def(&p.subs, &d.components, sp.targets.first().ok_or("parameter without target")?, 0)
                    .map(|pd| &pd.kind),
            ))
        }
        None => {
            let def = library::def(&c.kind).ok_or_else(|| format!("{}: unknown component type", c.name))?;
            let pd =
                def.param(&t.key).ok_or_else(|| format!("{} ({}) has no attribute '{}'", c.name, c.kind, t.key))?;
            Ok((c.params.get(&t.key).cloned().unwrap_or_else(|| pd.default.clone()), Some(&pd.kind)))
        }
    }
}

fn same_variant(a: &Value, b: &Value) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b)
        || matches!(
            (a, b),
            (Value::Num(_) | Value::Param(_), Value::Num(_) | Value::Param(_))
                | (Value::Choice(_) | Value::Param(_), Value::Choice(_) | Value::Param(_))
        )
}

/// Exposes attribute `key` of component `comp` (open level) as a parameter of the open definition. Several attributes
/// of the same kind can share one parameter name. Returns the parameter name.
pub fn expose_param(
    p: &mut Project,
    comp: u32,
    key: &str,
    name: Option<&str>,
    label: Option<&str>,
) -> Result<String, String> {
    let di = open_def_index(p)?;
    let t = SubTarget { comp, key: key.to_string() };
    let (value, _) = target_value(p, &t)?;
    let cname = p.comp(comp).map(|c| c.name.clone()).unwrap_or_default();
    if p.subs[di].params.iter().any(|x| x.targets.contains(&t)) {
        return Err(format!("{cname}.{key} is exposed already"));
    }
    let pname = clean_name(name.unwrap_or(key));
    let params = &mut p.subs[di].params;
    if let Some(sp) = params.iter_mut().find(|x| x.name == pname) {
        if !same_variant(&sp.default, &value) {
            return Err(format!(
                "parameter '{pname}' holds a different kind of value than {cname}.{key}: choose another name"
            ));
        }
        sp.targets.push(t);
        return Ok(pname);
    }
    // a name taken by another attribute's parameter is not reused silently when it came from the key
    params.push(SubParam {
        name: pname.clone(),
        label: label.unwrap_or("").to_string(),
        help: String::new(),
        default: value,
        targets: vec![t],
    });
    // existing instances take the default
    let def = p.subs[di].name.clone();
    let dv = p.subs[di].params.last().map(|x| x.default.clone()).unwrap_or(Value::Num(0.0));
    for (comps, _) in scopes_mut(p) {
        for c in comps.iter_mut().filter(|c| c.sub.as_ref().is_some_and(|s| s.def == def)) {
            c.params.entry(pname.clone()).or_insert_with(|| dv.clone());
        }
    }
    Ok(pname)
}

/// Stops exposing attribute `key` of component `comp` of the open level; a parameter left without attributes is removed.
pub fn unexpose_param(p: &mut Project, comp: u32, key: &str) -> Result<(), String> {
    let di = open_def_index(p)?;
    let def = p.subs[di].name.clone();
    let mut empty = None;
    let mut found = false;
    for sp in p.subs[di].params.iter_mut() {
        let n = sp.targets.len();
        sp.targets.retain(|t| !(t.comp == comp && t.key == key));
        if sp.targets.len() != n {
            found = true;
            if sp.targets.is_empty() {
                empty = Some(sp.name.clone());
            }
        }
    }
    if !found {
        return Err("that attribute is not exposed".into());
    }
    if let Some(n) = empty {
        remove_param(p, &def, &n)?;
    }
    Ok(())
}

/// Sets the default value of exposed parameter `name` of definition `def`.
pub fn set_param_default(p: &mut Project, def: &str, name: &str, v: Value) -> Result<(), String> {
    let d = p.subs.iter_mut().find(|d| d.name == def).ok_or_else(|| format!("no subassembly '{def}'"))?;
    d.params.iter_mut().find(|x| x.name == name).ok_or_else(|| format!("'{def}' has no parameter '{name}'"))?.default =
        v;
    Ok(())
}

/// Removes exposed parameter `name` of definition `def` (instances forget their values).
pub fn remove_param(p: &mut Project, def: &str, name: &str) -> Result<(), String> {
    let d = p.subs.iter_mut().find(|d| d.name == def).ok_or_else(|| format!("no subassembly '{def}'"))?;
    let n = d.params.len();
    d.params.retain(|x| x.name != name);
    if d.params.len() == n {
        return Err(format!("'{def}' has no parameter '{name}'"));
    }
    drop_instance_param(p, def, name);
    Ok(())
}

fn drop_instance_param(p: &mut Project, def: &str, name: &str) {
    let prefix = format!("{name}.");
    for (comps, _) in scopes_mut(p) {
        for c in comps.iter_mut().filter(|c| c.sub.as_ref().is_some_and(|s| s.def == def)) {
            c.params.remove(name);
            c.units.remove(name);
            c.fn_exprs.retain(|k, _| !k.starts_with(&prefix));
        }
    }
}

/// Renames exposed parameter `old` of definition `def`; the values of the instances follow.
pub fn rename_param(p: &mut Project, def: &str, old: &str, new: &str) -> Result<(), String> {
    let new = clean_name(new);
    if new == old {
        return Ok(());
    }
    let d = p.subs.iter_mut().find(|d| d.name == def).ok_or_else(|| format!("no subassembly '{def}'"))?;
    if d.params.iter().any(|x| x.name == new) {
        return Err(format!("'{def}' has a parameter '{new}' already"));
    }
    d.params.iter_mut().find(|x| x.name == old).ok_or_else(|| format!("'{def}' has no parameter '{old}'"))?.name =
        new.clone();
    let (po, pn) = (format!("{old}."), format!("{new}."));
    // targets that are instances of definitions use their parameter names as keys: unaffected here (they name the
    // parameters of another definition)
    for (comps, _) in scopes_mut(p) {
        for c in comps.iter_mut().filter(|c| c.sub.as_ref().is_some_and(|s| s.def == def)) {
            if let Some(v) = c.params.remove(old) {
                c.params.insert(new.clone(), v);
            }
            if let Some(u) = c.units.remove(old) {
                c.units.insert(new.clone(), u);
            }
            let moved: Vec<(String, String)> =
                c.fn_exprs.iter().filter(|(k, _)| k.starts_with(&po)).map(|(k, v)| (k.clone(), v.clone())).collect();
            for (k, v) in moved {
                c.fn_exprs.remove(&k);
                c.fn_exprs.insert(format!("{pn}{}", &k[po.len()..]), v);
            }
        }
    }
    Ok(())
}

/// Removes what refers to the deleted component `id` of the open level from the open definition: ports and
/// parameter targets (call from [`Project::remove`]).
pub fn scrub_component(p: &mut Project, id: u32) {
    let Ok(di) = open_def_index(p) else { return };
    let def = p.subs[di].name.clone();
    let gone: Vec<String> = p.subs[di].ports.iter().filter(|pt| pt.comp == id).map(|pt| pt.name.clone()).collect();
    for n in gone {
        let _ = remove_port(p, &def, &n);
    }
    let mut empty = vec![];
    for sp in p.subs[di].params.iter_mut() {
        sp.targets.retain(|t| t.comp != id);
        if sp.targets.is_empty() {
            empty.push(sp.name.clone());
        }
    }
    for n in empty {
        let _ = remove_param(p, &def, &n);
    }
}

// ---------------------------------------------------------------------------------------------
// grouping and ungrouping
// ---------------------------------------------------------------------------------------------

/// What [`group`] made.
#[derive(Clone, Debug)]
pub struct Grouped {
    pub def: String,
    pub instance: u32,
    pub ports: Vec<String>,
    pub notes: Vec<String>,
}

fn ensure_port(ports: &mut Vec<SubPort>, members: &[Component], comp: u32, interface: &str) -> String {
    if let Some(pt) = ports.iter().find(|x| x.comp == comp && x.interface == interface) {
        return pt.name.clone();
    }
    let cname = members.iter().find(|c| c.id == comp).map(|c| c.name.clone()).unwrap_or_default();
    let name = unique_in(|n| ports.iter().any(|x| x.name == n), &clean_name(&format!("{cname}.{interface}")));
    ports.push(SubPort { name: name.clone(), comp, interface: interface.to_string(), side: None });
    name
}

/// Moves the components `ids` of the open level into a new subassembly definition and puts an instance in their
/// place. Connections inside the group go into the definition; connections that leave it become ports of the
/// definition, and the connection lines are rewired to them. When a definition is open, its own ports and
/// parameters that referred to the grouped components follow into the new one.
pub fn group(p: &mut Project, ids: &[u32], name: Option<&str>) -> Result<Grouped, String> {
    let sel: BTreeSet<u32> = ids.iter().copied().collect();
    if sel.is_empty() {
        return Err("select the components to group first".into());
    }
    for id in &sel {
        if p.comp(*id).is_none() {
            return Err(format!("no component #{id} on the open level"));
        }
    }
    let def_name = unique_def_name(&p.subs, &clean_name(name.unwrap_or("Subassembly")));
    let members: Vec<Component> = p.components.iter().filter(|c| sel.contains(&c.id)).cloned().collect();
    let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
    for c in &members {
        let s = c.size.unwrap_or(library::MAP_BOX);
        for k in 0..2 {
            lo[k] = lo[k].min(c.pos[k] - s[k] / 2.0);
            hi[k] = hi[k].max(c.pos[k] + s[k] / 2.0);
        }
    }
    let center = [((lo[0] + hi[0]) / 2.0 / 10.0).round() * 10.0, ((lo[1] + hi[1]) / 2.0 / 10.0).round() * 10.0];
    let inst_id = p.next_id;
    p.next_id += 1;
    let inst_name =
        unique_comp_name(&p.components.iter().filter(|c| !sel.contains(&c.id)).cloned().collect::<Vec<_>>(), &def_name);

    // connections: inside -> definition, crossing -> ports, outside -> unchanged
    let mut ports: Vec<SubPort> = vec![];
    let mut internal: Vec<Connection> = vec![];
    let mut keep: Vec<Connection> = vec![];
    for mut cn in std::mem::take(&mut p.connections) {
        match (sel.contains(&cn.a.comp), sel.contains(&cn.b.comp)) {
            (true, true) => internal.push(cn),
            (false, false) => keep.push(cn),
            (ia, _) => {
                let end = if ia { &mut cn.a } else { &mut cn.b };
                let port = ensure_port(&mut ports, &members, end.comp, &end.interface);
                *end = InterfaceRef { comp: inst_id, interface: port };
                cn.ends = None;
                cn.pts.clear();
                cn.free_segs.clear();
                keep.push(cn);
            }
        }
    }
    p.connections = keep;

    // the open definition's own ports and parameters that referred to grouped components
    let mut params: Vec<SubParam> = vec![];
    if let Ok(di) = open_def_index(p) {
        let moved: Vec<usize> =
            p.subs[di].ports.iter().enumerate().filter(|(_, pt)| sel.contains(&pt.comp)).map(|(i, _)| i).collect();
        for i in moved {
            let (c, iface) = (p.subs[di].ports[i].comp, p.subs[di].ports[i].interface.clone());
            let port = ensure_port(&mut ports, &members, c, &iface);
            p.subs[di].ports[i].comp = inst_id;
            p.subs[di].ports[i].interface = port;
        }
        for sp in p.subs[di].params.iter_mut() {
            let moved: Vec<SubTarget> = sp.targets.iter().filter(|t| sel.contains(&t.comp)).cloned().collect();
            if moved.is_empty() {
                continue;
            }
            sp.targets.retain(|t| !sel.contains(&t.comp));
            sp.targets.push(SubTarget { comp: inst_id, key: sp.name.clone() });
            params.push(SubParam {
                name: sp.name.clone(),
                label: sp.label.clone(),
                help: sp.help.clone(),
                default: sp.default.clone(),
                targets: moved,
            });
        }
    }

    // references by name from the rest of the model to the grouped components
    let inner_names: BTreeSet<String> = members.iter().map(|c| c.name.clone()).collect();
    let mut notes = vec![];
    let mut renamed = 0;
    for c in p.components.iter_mut().filter(|c| !sel.contains(&c.id)) {
        renamed += rewrite_refs(c, &|n| inner_names.contains(n).then(|| format!("{inst_name}{SEP}{n}")));
    }
    if renamed > 0 {
        notes.push(format!(
            "{renamed} reference(s) by name from other components now name the path inside '{inst_name}'"
        ));
    }
    p.components.retain(|c| !sel.contains(&c.id));

    let next_id = members.iter().map(|c| c.id + 1).max().unwrap_or(1);
    let port_names: Vec<String> = ports.iter().map(|x| x.name.clone()).collect();
    let values: BTreeMap<String, Value> = params.iter().map(|sp| (sp.name.clone(), sp.default.clone())).collect();
    p.subs.push(SubDef {
        name: def_name.clone(),
        description: String::new(),
        components: members,
        connections: internal,
        notes: vec![],
        next_id,
        ports,
        params,
        default_fidelity: String::new(),
        variants: BTreeMap::new(),
    });
    let size = block_size(&port_defs(&p.subs, &def_name, 0));
    p.components.push(Component {
        id: inst_id,
        kind: KIND.into(),
        name: inst_name,
        pos: center,
        params: values,
        note: String::new(),
        legacy_fe: None,
        interface_places: BTreeMap::new(),
        size: Some(size),
        image: None,
        units: BTreeMap::new(),
        fn_exprs: BTreeMap::new(),
        sub: Some(SubRef { def: def_name.clone(), ports: vec![] }),
        geom: None,
        mag_regions: None,
        material: None,
        table_links: Default::default(),
        cad_link: None,
    });
    sync_instances(p);
    Ok(Grouped { def: def_name, instance: inst_id, ports: port_names, notes })
}

/// Replaces instance `inst` of the open level by copies of the components of its definition (exposed parameter values
/// applied, ports rewired to the inner interfaces). Returns the ids of the new components.
pub fn explode(p: &mut Project, inst: u32) -> Result<Vec<u32>, String> {
    let ic = p.comp(inst).cloned().ok_or("no such component")?;
    let r = ic.sub.as_ref().ok_or_else(|| format!("{} is not a subassembly instance", ic.name))?;
    let d = def(p, &r.def).ok_or_else(|| format!("no subassembly '{}'", r.def))?.clone();
    let mut comps = d.components.clone();
    let inst_map = apply_params(&d, &ic, &mut comps);
    for c in comps.iter_mut() {
        if let Some(gr) = c.geom.as_mut() {
            gr.asset_id = specialize_asset(p, gr.asset_id, &inst_map, &ic.name);
        }
    }
    // new ids and names
    let others: Vec<Component> = p.components.iter().filter(|c| c.id != inst).cloned().collect();
    let mut idmap: BTreeMap<u32, u32> = BTreeMap::new();
    let mut namemap: BTreeMap<String, String> = BTreeMap::new();
    let mut taken: Vec<String> = others.iter().map(|c| c.name.clone()).collect();
    let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
    for c in &comps {
        let s = c.size.unwrap_or(library::MAP_BOX);
        for k in 0..2 {
            lo[k] = lo[k].min(c.pos[k] - s[k] / 2.0);
            hi[k] = hi[k].max(c.pos[k] + s[k] / 2.0);
        }
    }
    let shift = if comps.is_empty() {
        [0.0; 2]
    } else {
        [ic.pos[0] - (lo[0] + hi[0]) / 2.0, ic.pos[1] - (lo[1] + hi[1]) / 2.0]
    };
    for c in comps.iter_mut() {
        let id = p.next_id;
        p.next_id += 1;
        idmap.insert(c.id, id);
        let old = c.name.clone();
        let new = unique_in(|n| taken.iter().any(|t| t == n), &format!("{}{SEP}{old}", ic.name));
        taken.push(new.clone());
        namemap.insert(old, new.clone());
        c.id = id;
        c.name = new;
        c.pos = [c.pos[0] + shift[0], c.pos[1] + shift[1]];
    }
    for c in comps.iter_mut() {
        rewrite_refs(c, &|n| namemap.get(n).filter(|new| new.as_str() != n).cloned());
    }
    // references from the rest of the model into the instance ('inst/piston | x')
    let prefix = format!("{}{SEP}", ic.name);
    for c in p.components.iter_mut().filter(|c| c.id != inst) {
        rewrite_refs(c, &|n| n.strip_prefix(&prefix).and_then(|rest| namemap.get(rest).cloned()));
    }
    let map = |c: u32| idmap.get(&c).copied().unwrap_or(c);
    // connections: the instance's ports -> inner interfaces
    let port_of = |port: &str| {
        d.ports
            .iter()
            .find(|x| x.name == port)
            .map(|pt| InterfaceRef { comp: map(pt.comp), interface: pt.interface.clone() })
    };
    let mut conns: Vec<Connection> = vec![];
    for mut cn in std::mem::take(&mut p.connections) {
        let mut dead = false;
        for e in [&mut cn.a, &mut cn.b] {
            if e.comp == inst {
                match port_of(&e.interface) {
                    Some(r) => *e = r,
                    None => dead = true,
                }
                cn.ends = None;
                cn.pts.clear();
                cn.free_segs.clear();
            }
        }
        if !dead {
            conns.push(cn);
        }
    }
    for mut cn in d.connections.iter().cloned() {
        cn.a.comp = map(cn.a.comp);
        cn.b.comp = map(cn.b.comp);
        for pt in cn.pts.iter_mut() {
            *pt = [pt[0] + shift[0], pt[1] + shift[1]];
        }
        conns.push(cn);
    }
    p.connections = conns;
    p.components.retain(|c| c.id != inst);
    let new_ids: Vec<u32> = comps.iter().map(|c| c.id).collect();
    p.components.extend(comps);
    // a definition that is open loses what referred to the instance
    if let Ok(di) = open_def_index(p) {
        let ports: Vec<(usize, SubPort)> =
            p.subs[di].ports.iter().cloned().enumerate().filter(|(_, pt)| pt.comp == inst).collect();
        for (i, pt) in ports {
            match d.ports.iter().find(|x| x.name == pt.interface) {
                Some(inner) => {
                    p.subs[di].ports[i].comp = map(inner.comp);
                    p.subs[di].ports[i].interface = inner.interface.clone();
                }
                None => p.subs[di].ports[i].comp = u32::MAX,
            }
        }
        p.subs[di].ports.retain(|pt| pt.comp != u32::MAX);
        for sp in p.subs[di].params.iter_mut() {
            let mut add = vec![];
            for t in sp.targets.iter().filter(|t| t.comp == inst) {
                if let Some(inner) = d.params.iter().find(|x| x.name == t.key) {
                    add.extend(inner.targets.iter().map(|it| SubTarget { comp: map(it.comp), key: it.key.clone() }));
                }
            }
            sp.targets.retain(|t| t.comp != inst);
            sp.targets.extend(add);
        }
        p.subs[di].params.retain(|sp| !sp.targets.is_empty());
    }
    crate::geom::sync::sync_geometries(p);
    sync_instances(p);
    prune_connections(p);
    Ok(new_ids)
}

/// Deletes definition `name`, which no instance may use.
pub fn delete_def(p: &mut Project, name: &str) -> Result<(), String> {
    if p.nav.iter().any(|f| f.def == name) {
        return Err(format!("'{name}' is open"));
    }
    let root = rooted(p);
    let used = root.components.iter().any(|c| c.sub.as_ref().is_some_and(|s| s.def == name))
        || root
            .subs
            .iter()
            .filter(|d| d.name != name)
            .any(|d| d.components.iter().any(|c| c.sub.as_ref().is_some_and(|s| s.def == name)));
    if used {
        return Err(format!("'{name}' is still used by instances; explode or delete them first"));
    }
    let n = p.subs.len();
    p.subs.retain(|d| d.name != name);
    if p.subs.len() == n { Err(format!("no subassembly '{name}'")) } else { Ok(()) }
}

/// Definitions nothing uses (reachable from the top level or an open level).
pub fn unused_defs(p: &Project) -> Vec<String> {
    let root = rooted(p);
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut work: Vec<String> = root.components.iter().filter_map(|c| c.sub.as_ref().map(|s| s.def.clone())).collect();
    while let Some(n) = work.pop() {
        if !used.insert(n.clone()) {
            continue;
        }
        if let Some(d) = root.subs.iter().find(|d| d.name == n) {
            work.extend(d.components.iter().filter_map(|c| c.sub.as_ref().map(|s| s.def.clone())));
        }
    }
    root.subs.iter().filter(|d| !used.contains(&d.name)).map(|d| d.name.clone()).collect()
}

// ---------------------------------------------------------------------------------------------
// subassembly files and the user library
// ---------------------------------------------------------------------------------------------

/// A case parameter a definition refers to (stored with the file so an inserted copy finds it).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FileCaseParam {
    pub name: String,
    #[serde(default)]
    pub unit: String,
    #[serde(default)]
    pub description: String,
    pub value: f64,
}

/// A dropdown (choice) case parameter a definition refers to (stored with the file).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FileChoiceCaseParam {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub options: Vec<String>,
    pub value: String,
}

/// A subassembly on its own: the definition, the definitions it nests, and bundled geometry assets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubFile {
    pub format: String,
    /// Model format version (`crate::model::FORMAT`) when exported (0 for legacy files).
    #[serde(default)]
    pub model_format: u32,
    /// the definition to place
    pub main: String,
    /// `main` and what it uses, used definitions first
    pub defs: Vec<SubDef>,
    #[serde(default)]
    pub case_params: Vec<FileCaseParam>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choice_case_params: Vec<FileChoiceCaseParam>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub geometries: Vec<crate::geom::GeometryAsset>,
}

fn param_names(
    v: &Value,
    fn_exprs: &BTreeMap<String, String>,
    cases: &crate::model::CaseSetup,
    out: &mut BTreeSet<String>,
) {
    let mut add = |text: &str| {
        let t = text.trim();
        if cases.has_param(t) {
            out.insert(t.to_string());
        } else {
            out.extend(crate::model::expr_params(text));
        }
    };
    if let Value::Param(n) = v {
        add(n);
    }
    for t in fn_exprs.values() {
        add(t);
    }
}

/// The definition `name` with the definitions it nests, as a file.
pub fn export_def(p: &Project, name: &str) -> Result<SubFile, String> {
    let root = rooted(p);
    root.subs.iter().find(|d| d.name == name).ok_or_else(|| format!("no subassembly '{name}'"))?;
    let mut order: Vec<String> = vec![];
    fn visit(subs: &[SubDef], n: &str, order: &mut Vec<String>, depth: usize) {
        if order.iter().any(|x| x == n) || depth > MAX_DEPTH {
            return;
        }
        if let Some(d) = subs.iter().find(|d| d.name == n) {
            for r in d.components.iter().filter_map(|c| c.sub.as_ref()) {
                visit(subs, &r.def, order, depth + 1);
            }
            order.push(n.to_string());
        }
    }
    visit(&root.subs, name, &mut order, 0);
    let defs: Vec<SubDef> = order.iter().filter_map(|n| root.subs.iter().find(|d| &d.name == n).cloned()).collect();
    fn visit_geom(root: &Project, aid: u32, seen: &mut BTreeSet<u32>, order: &mut Vec<u32>, depth: usize) {
        if depth > MAX_DEPTH || !seen.insert(aid) {
            return;
        }
        if let Some(asset) = root.geometry(aid) {
            let mut nested = Vec::new();
            collect_nested_asset_ids(asset, &mut nested);
            for nid in nested {
                visit_geom(root, nid, seen, order, depth + 1);
            }
            order.push(aid);
        }
    }
    let mut geom_ids: Vec<u32> = Vec::new();
    let mut seen_geom: BTreeSet<u32> = BTreeSet::new();
    for d in &defs {
        for c in &d.components {
            if let Some(gr) = &c.geom {
                visit_geom(&root, gr.asset_id, &mut seen_geom, &mut geom_ids, 0);
            }
        }
    }
    let geometries: Vec<crate::geom::GeometryAsset> =
        geom_ids.iter().filter_map(|&aid| root.geometry(aid).cloned()).collect();
    let mut names = BTreeSet::new();
    for d in &defs {
        let sub_param_names: BTreeSet<&str> = d.params.iter().map(|sp| sp.name.as_str()).collect();
        for c in &d.components {
            for v in c.params.values() {
                param_names(v, &BTreeMap::new(), &root.cases, &mut names);
            }
            param_names(&Value::Num(0.0), &c.fn_exprs, &root.cases, &mut names);
            if let Some(gr) = &c.geom
                && let Some(asset) = root.geometry(gr.asset_id)
            {
                for pname in crate::geom::eval::referenced_params(asset) {
                    if !sub_param_names.contains(pname.as_str()) {
                        names.insert(pname);
                    }
                }
            }
        }
        for sp in &d.params {
            param_names(&sp.default, &BTreeMap::new(), &root.cases, &mut names);
        }
    }
    for asset in &geometries {
        for pname in crate::geom::eval::referenced_params(asset) {
            if root.cases.params.iter().any(|x| x.name == pname) {
                names.insert(pname);
            }
        }
    }
    let case_params = root
        .cases
        .params
        .iter()
        .filter(|x| names.contains(&x.name))
        .map(|x| FileCaseParam {
            name: x.name.clone(),
            unit: x.unit.clone(),
            description: x.description.clone(),
            value: x.values.first().copied().unwrap_or(0.0),
        })
        .collect();
    let choice_case_params = root
        .cases
        .choice_params
        .iter()
        .filter(|x| names.contains(&x.name))
        .map(|x| FileChoiceCaseParam {
            name: x.name.clone(),
            description: x.description.clone(),
            options: x.options.clone(),
            value: x.values.first().cloned().unwrap_or_default(),
        })
        .collect();
    Ok(SubFile {
        format: FILE_FORMAT.into(),
        model_format: crate::model::FORMAT,
        main: name.to_string(),
        defs,
        case_params,
        choice_case_params,
        geometries,
    })
}

/// Writes definition `name` (and what it nests) to `path`.
pub fn save_def(p: &Project, name: &str, path: &Path) -> Result<(), String> {
    let f = export_def(p, name)?;
    let s = serde_json::to_string_pretty(&f).map_err(|e| e.to_string())?;
    if let Some(d) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    std::fs::write(path, s).map_err(|e| format!("{}: {e}", path.display()))
}

/// Reads a subassembly file.
pub fn read_file(path: &Path) -> Result<SubFile, String> {
    let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut f: SubFile =
        serde_json::from_str(&s).map_err(|e| format!("{}: not a subassembly file ({e})", path.display()))?;
    if !f.format.starts_with("omp-subassembly") {
        return Err(format!("{}: not a subassembly file", path.display()));
    }
    if !f.defs.iter().any(|d| d.name == f.main) {
        return Err(format!("{}: the file has no subassembly '{}'", path.display(), f.main));
    }
    if f.model_format != crate::model::FORMAT {
        let _ = crate::migrate::migrate_subfile(&mut f);
    }
    Ok(f)
}

/// Adds the definitions of a file to the model (a definition of the same name with other contents is kept: the new
/// one gets a numbered name) and the case parameters it needs. Returns the name of the main definition.
pub fn import(p: &mut Project, mut f: SubFile) -> Result<String, String> {
    if f.model_format != crate::model::FORMAT {
        let _ = crate::migrate::migrate_subfile(&mut f);
    }
    // Process imported geometries in dependency order so nested IDs are remapped before deduplication.
    let mut geom_order: Vec<usize> = Vec::with_capacity(f.geometries.len());
    let mut seen_idx: BTreeSet<u32> = BTreeSet::new();
    fn visit_file_geom(
        geoms: &[crate::geom::GeometryAsset],
        aid: u32,
        seen: &mut BTreeSet<u32>,
        order: &mut Vec<usize>,
        depth: usize,
    ) {
        if depth > MAX_DEPTH || !seen.insert(aid) {
            return;
        }
        if let Some((idx, asset)) = geoms.iter().enumerate().find(|(_, a)| a.id == aid) {
            let mut nested = Vec::new();
            collect_nested_asset_ids(asset, &mut nested);
            for nid in nested {
                visit_file_geom(geoms, nid, seen, order, depth + 1);
            }
            order.push(idx);
        }
    }
    for asset in &f.geometries {
        visit_file_geom(&f.geometries, asset.id, &mut seen_idx, &mut geom_order, 0);
    }

    let mut geom_map: BTreeMap<u32, u32> = BTreeMap::new();
    for idx in geom_order {
        let mut asset = f.geometries[idx].clone();
        let old_id = asset.id;
        remap_nested_asset_ids(&mut asset, &geom_map);
        let existing_id = p.geometries.iter().find_map(|ex| {
            let mut cmp = ex.clone();
            cmp.id = old_id;
            (cmp == asset).then_some(ex.id)
        });
        let new_id = if let Some(eid) = existing_id { eid } else { p.add_geometry(asset) };
        geom_map.insert(old_id, new_id);
    }
    let mut map: BTreeMap<String, String> = BTreeMap::new();
    for mut d in f.defs {
        for c in d.components.iter_mut() {
            if let Some(s) = c.sub.as_mut()
                && let Some(n) = map.get(&s.def)
            {
                s.def = n.clone();
            }
            if let Some(gr) = c.geom.as_mut()
                && let Some(&nid) = geom_map.get(&gr.asset_id)
            {
                gr.asset_id = nid;
            }
        }
        let old = d.name.clone();
        // None: no definition of that name; Some(true): the same one is there already
        let existing: Option<bool> = p.subs.iter().find(|x| x.name == old).map(|ex| ex == &d);
        match existing {
            Some(true) => {
                map.insert(old.clone(), old);
            }
            Some(false) => {
                d.name = unique_def_name(&p.subs, &old);
                map.insert(old, d.name.clone());
                p.subs.push(d);
            }
            None => {
                map.insert(old, d.name.clone());
                p.subs.push(d);
            }
        }
    }
    for cp in f.case_params {
        if !p.cases.has_param(&cp.name) {
            let n = p.cases.cases.len();
            p.cases.params.push(CaseParam {
                name: cp.name,
                unit: cp.unit,
                description: cp.description,
                values: vec![cp.value; n],
            });
        }
    }
    for cp in f.choice_case_params {
        if !p.cases.has_param(&cp.name) {
            let n = p.cases.cases.len();
            p.cases.choice_params.push(ChoiceCaseParam {
                name: cp.name,
                description: cp.description,
                options: cp.options,
                values: vec![cp.value; n],
            });
        }
    }
    crate::geom::sync::sync_geometries(p);
    sync_instances(p);
    map.get(&f.main).cloned().ok_or_else(|| "the file has no main subassembly".to_string())
}

/// The folder of the user's subassembly library (next to the assistant settings).
pub fn user_dir() -> PathBuf {
    crate::platform::config_dir().join("subassemblies")
}

/// File name (without folder) a subassembly is stored under.
fn file_name_of(name: &str) -> String {
    let safe: String =
        name.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    format!("{safe}.{FILE_EXT}")
}

/// Stores definition `name` in the user library; returns the file.
pub fn save_to_user_library(p: &Project, name: &str) -> Result<PathBuf, String> {
    let path = user_dir().join(file_name_of(name));
    save_def(p, name, &path)?;
    Ok(path)
}

/// The subassemblies of the user library: (name, file), by name.
pub fn user_library() -> Vec<(String, PathBuf)> {
    let mut v: Vec<(String, PathBuf)> = match std::fs::read_dir(user_dir()) {
        Ok(rd) => rd
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|f| f.file_name().is_some_and(|n| n.to_string_lossy().ends_with(FILE_EXT)))
            .filter_map(|f| read_file(&f).ok().map(|s| (s.main, f)))
            .collect(),
        Err(_) => vec![],
    };
    // subassemblies of installed packages (`omp-cli pkg install`); a local file of the same name wins
    for (name, f) in crate::pkg::installed_subassemblies() {
        if !v.iter().any(|(n, _)| *n == name) {
            v.push((name, f));
        }
    }
    v.sort();
    v
}

/// One-line description of a definition for lists.
pub fn describe(p: &Project, d: &SubDef) -> String {
    let n_inst = {
        let root = rooted(p);
        root.components.iter().filter(|c| c.sub.as_ref().is_some_and(|s| s.def == d.name)).count()
    };
    let nested = d.components.iter().filter(|c| c.sub.is_some()).count();
    format!(
        "{}: {} components{}, {} connections, {} ports, {} parameters, {} instance(s) at the top level",
        d.name,
        d.components.len(),
        if nested > 0 { format!(" ({nested} nested subassemblies)") } else { String::new() },
        d.connections.len(),
        d.ports.len(),
        d.params.len(),
        n_inst
    )
}
