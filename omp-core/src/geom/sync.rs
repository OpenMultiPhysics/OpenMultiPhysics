//! Projects [`GeometryAsset`] interfaces and derived geometric properties onto component references,
//! and keeps cached `GeomRef::interfaces` and connections synchronized across the model and subassemblies.

use super::{ExtrudeTarget, GeomDim, GeomInterfaceDef, GeomOp, GeomRef, GeomSelector, GeometryAsset, PreviewMesh};
use crate::library::{Cat, Domain, InterfaceDef, Physics, Side};
use crate::model::{Component, Connection, Project, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Mass, center of mass, and inertia tensor derived from a [`PreviewMesh`] and uniform material density.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DerivedMassProps {
    pub volume: f64,
    pub surface_area: f64,
    pub mass: f64,
    pub centroid: [f64; 3],
    /// `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` about `centroid` in kg·m² (Chrono/OCCT sign convention).
    pub inertia: [f64; 6],
}

/// Computes `DerivedMassProps` from an evaluated `PreviewMesh` (`unit density`) scaled by `density` [kg/m³].
pub fn derive_mass_props(preview: &PreviewMesh, density: f64) -> Option<DerivedMassProps> {
    let v = preview.props.volume;
    if !(v > 0.0 && density > 0.0) {
        return None;
    }
    let scale = density;
    let i = preview.props.inertia;
    Some(DerivedMassProps {
        volume: v,
        surface_area: preview.props.area,
        mass: v * density,
        centroid: preview.props.centroid,
        inertia: [i[0] * scale, i[1] * scale, i[2] * scale, i[3] * scale, i[4] * scale, i[5] * scale],
    })
}

/// Selects the appropriate connection [`Domain`] for a geometry interface attached to a component of `comp_kind`.
pub fn interface_domain_for_component(
    comp_kind: &str,
    _params: &BTreeMap<String, Value>,
    iface: &GeomInterfaceDef,
) -> Domain {
    if let Some(d) = iface.default_domain {
        return d;
    }
    // Mechanical / structural FE and body kinds keep `Domain::Mech` so thermal, electrostatic,
    // and mechanical couplings share the expected `Mech` interface domain.
    if matches!(
        comp_kind,
        "fe_solid"
            | "fe_shell"
            | "fe_line"
            | "body"
            | "floor"
            | "conveyor"
            | "peri_solid"
            | "particle_cloud"
            | "granular"
            | "vehicle_terrain"
    ) {
        return Domain::Mech;
    }
    if let Some(def) = crate::library::def(comp_kind) {
        match def.cat {
            Cat::Cfd => return Domain::Fluid,
            Cat::Gas => return Domain::Gas,
            Cat::Thermal => return Domain::Heat,
            Cat::Electric => return Domain::Electric,
            _ => {}
        }
        let phys = def.physics();
        if phys.contains(&Physics::Cfd) {
            return Domain::Fluid;
        }
        if phys.contains(&Physics::Acoustics) {
            return Domain::Acoustic;
        }
        if phys.contains(&Physics::Thermal) {
            return Domain::Heat;
        }
        if phys.contains(&Physics::Electric) {
            return Domain::Electric;
        }
        if phys.contains(&Physics::Fluids) {
            return Domain::Gas;
        }
        if let Some(first) = def.interfaces.first() {
            return first.domain;
        }
        return Domain::Mech;
    }
    if comp_kind.starts_with("cfd_") {
        Domain::Fluid
    } else if comp_kind.starts_with("ac_") || comp_kind.starts_with("wbm_") {
        Domain::Acoustic
    } else if comp_kind.starts_with("gas_") {
        Domain::Gas
    } else if comp_kind.starts_with("therm_") || comp_kind.starts_with("heat_") || comp_kind.starts_with("th_") {
        Domain::Heat
    } else if comp_kind.starts_with("el_") {
        Domain::Electric
    } else {
        Domain::Mech
    }
}

fn comp_str_param<'a>(comp: &'a Component, k: &str) -> &'a str {
    if let Some(v) = comp.params.get(k) {
        match v {
            Value::Choice(s) | Value::Text(s) => return s.as_str(),
            _ => {}
        }
    }
    if let Some(def) = crate::library::def(&comp.kind)
        && let Some(p) = def.params.iter().find(|p| p.key == k)
    {
        match &p.default {
            Value::Choice(s) | Value::Text(s) => return s.as_str(),
            _ => {}
        }
    }
    ""
}

/// Allowed [`GeomDim`]s for a component's bound geometry (mirroring property-editor binding rules),
/// or `None` when `comp.kind` does not accept a geometry asset.
pub fn allowed_geom_dims(comp: &Component) -> Option<&'static [GeomDim]> {
    match comp.kind.as_str() {
        "fe_line" => Some(&[GeomDim::D1]),
        "fe_shell" | "gas_rocket_nozzle" | "pde_field_2d" | "fvm_flow_2d" | "mag_domain_2d" | "mag_domain_axi" => {
            Some(&[GeomDim::D2])
        }
        "fe_solid" | "conveyor" | "peri_solid" | "particle_cloud" | "granular" | "body" | "floor"
        | "vehicle_terrain" | "cfd_rotor" | "mag_domain_3d" => Some(&[GeomDim::D3]),
        "ac_domain" => {
            if comp_str_param(comp, "adim") == "3D" {
                Some(&[GeomDim::D3])
            } else {
                Some(&[GeomDim::D2])
            }
        }
        "ac_obstacle" | "ac_block" | "cfd_body" | "cfd_liquid" | "cfd_particles" | "sph_liquid" | "sph_body" => {
            Some(&[GeomDim::D3, GeomDim::D2])
        }
        "cfd_domain" | "sph_domain" => {
            if comp_str_param(comp, "dim").starts_with("2D") {
                Some(&[GeomDim::D2])
            } else {
                Some(&[GeomDim::D3])
            }
        }
        "cfd_inlet" => Some(&[GeomDim::D2, GeomDim::D1]),
        _ => None,
    }
}

/// Returns `true` when `comp` accepts a geometry asset of dimension `dim` under its current mode
/// parameters (`dim`, `adim`, `region`, `source`, `wall_mode`, `shape`, `geom_src`, `mass_mode`,
/// `type`). Non-geometry kinds (such as `cfd_wall`, `cfd_outlet`, `ac_baffle`, `ac_level`) always
/// return `false`.
pub fn comp_accepts_geom_dim(comp: &Component, dim: GeomDim) -> bool {
    let Some(allowed) = allowed_geom_dims(comp) else {
        return false;
    };
    if !allowed.contains(&dim) {
        return false;
    }
    match comp.kind.as_str() {
        "gas_rocket_nozzle" => comp_str_param(comp, "geom_src") == "2D geometry (profile 'wall')",
        "pde_field_2d" | "fvm_flow_2d" => comp_str_param(comp, "shape") == "Geometry",
        "body" => comp_str_param(comp, "mass_mode") != "Point mass",
        "vehicle_terrain" => comp_str_param(comp, "type") == "Rigid mesh (OBJ)",
        "ac_domain" => comp_str_param(comp, "region") == "Bounded (cavity)",
        "cfd_body" | "cfd_liquid" | "sph_liquid" | "sph_body" => comp_str_param(comp, "source") == "Geometry asset",
        "cfd_particles" => comp_str_param(comp, "region") == "Geometry asset",
        "sph_domain" => comp_str_param(comp, "wall_mode") == "Geometry asset",
        _ => true,
    }
}

/// Projects the interfaces of `asset` into map-renderable [`InterfaceDef`] connectors for `comp_kind`.
pub fn project_interfaces(
    asset: &GeometryAsset,
    comp_kind: &str,
    params: &BTreeMap<String, Value>,
) -> Vec<InterfaceDef> {
    let sides = [Side::Left, Side::Right, Side::Bottom, Side::Top];
    asset
        .interfaces
        .iter()
        .enumerate()
        .map(|(i, iface)| InterfaceDef {
            name: iface.name.clone(),
            domain: interface_domain_for_component(comp_kind, params, iface),
            owner: true,
            side: sides[i % sides.len()],
        })
        .collect()
}

/// Refreshes cached interface definitions on a [`GeomRef`] from its referenced [`GeometryAsset`].
pub fn sync_geom_ref(asset: &GeometryAsset, comp_kind: &str, params: &BTreeMap<String, Value>, geom_ref: &mut GeomRef) {
    geom_ref.interfaces = project_interfaces(asset, comp_kind, params);
}

/// Refreshes cached [`GeomRef::interfaces`] on every geometry-bound component across `p.components`,
/// `p.nav`, and `p.subs` from `p.geometries`. Call after loading, migrating, binding geometry, or
/// editing a [`GeometryAsset`]'s interface definitions.
pub fn sync_geometries(p: &mut Project) {
    let Project { geometries, components, nav, subs, .. } = p;
    let sync_list = |comps: &mut [Component]| {
        for c in comps {
            if let Some(gr) = &mut c.geom {
                if let Some(asset) = find_asset(geometries, gr.asset_id) {
                    sync_geom_ref(asset, &c.kind, &c.params, gr);
                } else {
                    gr.interfaces.clear();
                }
            }
        }
    };
    sync_list(components);
    for f in nav.iter_mut() {
        sync_list(&mut f.components);
    }
    for d in subs.iter_mut() {
        sync_list(&mut d.components);
    }
}

/// Propagates an interface rename `old -> new` on `asset_id` across `p.geometries`
/// (interfaces + node overrides), bound components (`geom.interfaces`, `interface_places`),
/// connections, and subassembly ports.
pub fn rename_interface(p: &mut Project, asset_id: u32, old: &str, new: &str) {
    if old == new || new.is_empty() {
        return;
    }
    if let Some(asset) = p.geometries.iter_mut().find(|a| a.id == asset_id) {
        for iface in &mut asset.interfaces {
            if iface.name == old {
                iface.name = new.to_string();
            }
        }
        for ov in &mut asset.node_overrides {
            if ov.interface_name == old {
                ov.interface_name = new.to_string();
            }
        }
    }
    let rewrite_scope = |comps: &mut [Component], conns: &mut [Connection]| -> BTreeSet<u32> {
        let mut bound = BTreeSet::new();
        for c in comps.iter_mut() {
            if let Some(gr) = &mut c.geom
                && gr.asset_id == asset_id
            {
                bound.insert(c.id);
                for iface in &mut gr.interfaces {
                    if iface.name == old {
                        iface.name = new.to_string();
                    }
                }
                if let Some(place) = c.interface_places.remove(old) {
                    c.interface_places.entry(new.to_string()).or_insert(place);
                }
            }
        }
        for cn in conns.iter_mut() {
            if bound.contains(&cn.a.comp) && cn.a.interface == old {
                cn.a.interface = new.to_string();
            }
            if bound.contains(&cn.b.comp) && cn.b.interface == old {
                cn.b.interface = new.to_string();
            }
        }
        bound
    };
    rewrite_scope(&mut p.components, &mut p.connections);
    for f in &mut p.nav {
        rewrite_scope(&mut f.components, &mut f.connections);
    }
    for d in &mut p.subs {
        let bound = rewrite_scope(&mut d.components, &mut d.connections);
        for port in &mut d.ports {
            if bound.contains(&port.comp) && port.interface == old {
                port.interface = new.to_string();
            }
        }
    }
}

/// Propagates a region rename `old -> new` on `asset_id` across `p.geometries`
/// (region list, feature region tags, `Region` interface selectors) and bound component
/// `GeomRef::region` references.
pub fn rename_region(p: &mut Project, asset_id: u32, old: &str, new: &str) {
    if old == new || new.is_empty() {
        return;
    }
    if let Some(asset) = p.geometries.iter_mut().find(|a| a.id == asset_id) {
        for reg in &mut asset.regions {
            if reg.name == old {
                reg.name = new.to_string();
            }
        }
        for feat in &mut asset.features {
            if feat.region.as_deref() == Some(old) {
                feat.region = Some(new.to_string());
            }
        }
        for iface in &mut asset.interfaces {
            for sel in &mut iface.selectors {
                if let GeomSelector::Region { name } = sel
                    && name == old
                {
                    *name = new.to_string();
                }
            }
        }
    }
    let rewrite_comps = |comps: &mut [Component]| {
        for c in comps {
            if let Some(gr) = &mut c.geom
                && gr.asset_id == asset_id
                && gr.region.as_deref() == Some(old)
            {
                gr.region = Some(new.to_string());
            }
        }
    };
    rewrite_comps(&mut p.components);
    for f in &mut p.nav {
        rewrite_comps(&mut f.components);
    }
    for d in &mut p.subs {
        rewrite_comps(&mut d.components);
    }
}

/// Propagates a feature name rename `old -> new` on `asset_id` across `p.geometries`
/// (feature name and cross-asset `ExtrudeTarget::Profile { profile }`) and bound `GeomRef::profile`.
pub fn rename_feature(p: &mut Project, asset_id: u32, old: &str, new: &str) {
    if old == new || new.is_empty() {
        return;
    }
    for asset in &mut p.geometries {
        if asset.id == asset_id {
            for feat in &mut asset.features {
                if feat.name == old {
                    feat.name = new.to_string();
                }
            }
        }
        for feat in &mut asset.features {
            match &mut feat.shape {
                GeomOp::Extrude2D { profile: target, .. } | GeomOp::Revolve2D { profile: target, .. } => {
                    if let ExtrudeTarget::Profile { asset_id: pid, profile } = target.as_mut()
                        && *pid == asset_id
                        && profile.as_deref() == Some(old)
                    {
                        *profile = Some(new.to_string());
                    }
                }
                _ => {}
            }
        }
    }
    let rewrite_comps = |comps: &mut [Component]| {
        for c in comps {
            if let Some(gr) = &mut c.geom
                && gr.asset_id == asset_id
                && gr.profile.as_deref() == Some(old)
            {
                gr.profile = Some(new.to_string());
            }
        }
    };
    rewrite_comps(&mut p.components);
    for f in &mut p.nav {
        rewrite_comps(&mut f.components);
    }
    for d in &mut p.subs {
        rewrite_comps(&mut d.components);
    }
}

/// Removes connections whose endpoints reference geometry interfaces that no longer exist on a
/// geometry-bound (or geometry-bearing) component after an asset edit or unbind, returning the
/// number of removed connections.
pub fn prune_dangling_geom_connections(p: &mut Project) -> usize {
    sync_geometries(p);
    let prune_scope = |comps: &[Component], conns: &mut Vec<Connection>| -> usize {
        let valid: BTreeMap<u32, BTreeSet<String>> = comps
            .iter()
            .filter(|c| c.sub.is_none() && (c.geom.is_some() || super::convert::default_asset_for(&c.kind).is_some()))
            .map(|c| {
                let names = crate::library::interfaces_of(c).into_iter().map(|i| i.name).collect();
                (c.id, names)
            })
            .collect();
        let before = conns.len();
        conns.retain(|cn| {
            [&cn.a, &cn.b].iter().all(|r| valid.get(&r.comp).is_none_or(|set| set.contains(&r.interface)))
        });
        before - conns.len()
    };
    let mut removed = prune_scope(&p.components, &mut p.connections);
    for f in &mut p.nav {
        removed += prune_scope(&f.components, &mut f.connections);
    }
    let open: BTreeSet<String> = p.nav.iter().map(|f| f.def.clone()).collect();
    for d in &mut p.subs {
        if !open.contains(&d.name) {
            removed += prune_scope(&d.components, &mut d.connections);
        }
    }
    removed
}

/// Finds a [`GeometryAsset`] by ID inside an asset slice (returning `None` if orphaned).
pub fn find_asset(assets: &[GeometryAsset], asset_id: u32) -> Option<&GeometryAsset> {
    assets.iter().find(|a| a.id == asset_id)
}

/// Builds the active case parameter environment for `case_idx` auto-linked with named user
/// parameters from every [`super::CadDocument`] in `project.cad_documents`.
///
/// Explicit `CaseSetup` values take precedence over CAD defaults; un-overridden CAD parameters
/// are injected automatically (bare `<param>` when unique, `<doc_slug>.<param>` on collision).
pub fn case_env_with_cad_params(project: &Project, case_idx: usize) -> super::ParamEnv {
    let mut env = super::eval::case_env(&project.cases, case_idx);
    for (name, val_si, unit_si, _) in super::solidcraft_bridge::collect_cad_document_params(project) {
        env.entry(name).or_insert((val_si, unit_si));
    }
    env
}

/// Rebuilds any [`super::CadDocument`] whose named parameters are overridden in `project.cases`
/// for `case_idx` and surgically refreshes its `cad_source`-linked [`GeometryAsset`]s, rigid/thermal
/// mass properties, and linked joint frames.
pub fn sync_cad_documents_for_case(
    project: &mut Project,
    case_idx: usize,
) -> Result<super::cad_bridge::AssemblySyncReport, String> {
    super::cad_bridge::sync_assemblies_for_case(project, case_idx)
}
