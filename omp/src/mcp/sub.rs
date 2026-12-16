//! Tools for subassemblies: named groups of components with exposed ports and parameters, placed as one block (an
//! instance) on the model map. The model operations are in [`crate::subassembly`]; the tools are thin wrappers that
//! check the arguments and describe the result.
//!
//! Editing works on the open level, as in the app: `enter_subassembly` opens the inside of an instance (the other tools
//! then act on its components), `exit_subassembly` goes back. Ports and exposed parameters are defined while a
//! subassembly is open.

use super::params::{parse_value, show};
use super::tools::{
    Effect, ToolEntry, arg, b_arg, comp_ref, f_arg, find, find_arg, free_slot, interfaces_str, name_of, nu, obj, s_arg,
    st, u_arg,
};
use crate::library::Side;
use crate::model::{Project, Value};
use crate::subassembly as sub;
use serde_json::{Map, Value as Json, json};
use std::path::PathBuf;

/// Tool registrations contributed to [`super::tools::tool_defs`].
pub(super) fn entries() -> Vec<ToolEntry> {
    use Effect::*;
    vec![
        ToolEntry::read_project(
            "list_subassemblies",
            ReadOnly,
            "The subassemblies (groups of components shown as one block) of the model with their ports and exposed parameters, the instances of each, the subassemblies in the user's library, and the level of the model map that is open.",
            obj(json!({}), &[]),
            list_tool,
        ),
        ToolEntry::edit_project(
            "create_subassembly",
            Edits,
            "Group components of the open level into a new subassembly and replace them by one block (an instance). Connections inside the group move into the subassembly; every connection that leaves the group becomes a port of the block (named 'component.interface' unless renamed with expose_port later). Attributes are not exposed automatically: enter the subassembly and use expose_param. Returns the instance, the ports and what was not carried over.",
            obj(
                json!({"components": json!({"type": "array", "items": {}, "description": "ids or names of the components to group (at least one)"}), "name": st("name of the subassembly (default 'Subassembly'; made unique)")}),
                &["components"],
            ),
            create,
        ),
        ToolEntry::edit_project(
            "add_subassembly_instance",
            Edits,
            "Place another instance of an existing subassembly on the open level (several instances with different exposed parameter values, e.g. the cylinders of an engine). Use set_params on the instance to give its exposed parameters; connect wires its ports like any interface.",
            obj(
                json!({"subassembly": st("name of the subassembly (list_subassemblies)"), "name": st("instance name (default: the subassembly name, made unique)"), "params": json!({"type": "object", "description": "values of exposed parameters, name -> value (same formats as set_params; \"[case_param]\" links it to a case parameter)"}), "x": nu("map x of the block centre"), "y": nu("map y of the block centre")}),
                &["subassembly"],
            ),
            add_instance,
        ),
        ToolEntry::edit_project(
            "enter_subassembly",
            Edits,
            "Open the inside of a subassembly instance on the model map: the other tools (add_component, connect, set_params, expose_port, ...) then work on its components, and component names / ids are those inside. Changes apply to the subassembly, so to every instance of it.",
            obj(
                json!({"component": comp_ref("instance (id or name) on the open level"), "subassembly": st("or the name of a subassembly to open without an instance")}),
                &[],
            ),
            enter,
        ),
        ToolEntry::edit_project(
            "exit_subassembly",
            Edits,
            "Close the open subassembly and go back to the level that contains it (several levels with 'levels', all with 'all').",
            obj(
                json!({"levels": json!({"type": "integer", "description": "how many levels to go back (default 1)"}), "all": json!({"type": "boolean", "description": "go back to the top level of the model"})}),
                &[],
            ),
            exit,
        ),
        ToolEntry::edit_project(
            "expose_port",
            Edits,
            "Make an interface of a component inside the open subassembly a port of its block, so that other components can connect to it from outside. The port takes the domain of the interface; any domain works.",
            obj(
                json!({"component": comp_ref("component inside the open subassembly"), "interface": st("its interface (get_component)"), "name": st("port name (default 'component.interface')"), "side": st("left | right | top | bottom: side of the block (default: the side of the interface on its component)")}),
                &["component", "interface"],
            ),
            expose_port,
        ),
        ToolEntry::edit_project(
            "expose_param",
            Edits,
            "Make an attribute of a component inside the open subassembly an exposed parameter of the subassembly: every instance has its own value (set with set_params on the instance, or \"[case_param]\"). Exposing several attributes under one name sets them all together (same kind of value). The current value becomes the default.",
            obj(
                json!({"component": comp_ref("component inside the open subassembly (an inner instance exposes one of its own parameters)"), "key": st("attribute key (get_component)"), "name": st("parameter name (default the attribute key)"), "label": st("label shown in the properties panel")}),
                &["component", "key"],
            ),
            expose_param,
        ),
        ToolEntry::edit_project(
            "unexpose",
            Edits,
            "Remove an exposed port (by name) or an exposed attribute (component and key) of the open subassembly. A removed port loses its connections in every level; instances keep the values they had only for parameters that stay.",
            obj(
                json!({"port_name": st("port name"), "component": comp_ref("component of the attribute"), "key": st("attribute key")}),
                &[],
            ),
            unexpose,
        ),
        ToolEntry::edit_project(
            "explode_subassembly",
            Edits,
            "Replace an instance by the components it contains (ungroup): the inner components get the names 'instance/inner' and its exposed parameter values are written into them. Other instances stay.",
            obj(json!({"component": comp_ref("instance (id or name) on the open level")}), &["component"]),
            explode,
        ),
        ToolEntry::edit_project(
            "save_subassembly",
            Files,
            "Store a subassembly of the model (with the subassemblies it contains) in a file, or in the user's library when no path is given, so that other models can insert it with load_subassembly.",
            obj(
                json!({"subassembly": st("name of the subassembly"), "path": st("file path (default: the user's subassembly library)")}),
                &["subassembly"],
            ),
            save,
        ),
        ToolEntry::edit_project(
            "load_subassembly",
            Files,
            "Add a subassembly from a file or from the user's library to the model (a name already in use by a different subassembly is made unique), optionally placing an instance on the open level.",
            obj(
                json!({"path": st("file path"), "library_name": st("or the name of a subassembly of the user's library"), "place": json!({"type": "boolean", "description": "also place an instance on the open level (default true)"}), "x": nu("map x of the instance"), "y": nu("map y of the instance")}),
                &[],
            ),
            load,
        ),
        ToolEntry::edit_project(
            "delete_subassembly",
            Edits,
            "Delete a subassembly definition that no instance uses.",
            obj(json!({"subassembly": st("name of the subassembly")}), &["subassembly"]),
            delete,
        ),
    ]
}

fn list_tool(p: &Project, _a: &Json) -> Result<String, String> {
    Ok(list(p))
}

/// The values of exposed parameters given for an instance: checked against the kind of the attribute they set, then stored.
pub(super) fn set_instance_params(p: &mut Project, id: u32, m: &Map<String, Json>) -> Result<String, String> {
    let def = p.comp(id).and_then(|c| c.sub.as_ref()).map(|s| s.def.clone()).ok_or("not a subassembly instance")?;
    let mut vals: Vec<(String, Value)> = vec![];
    for (k, v) in m {
        let d = sub::def(p, &def).ok_or_else(|| format!("no subassembly '{def}'"))?;
        let Some(sp) =
            d.params.iter().find(|x| x.name == *k || (!x.label.is_empty() && x.label.eq_ignore_ascii_case(k)))
        else {
            let names: Vec<&str> = d.params.iter().map(|x| x.name.as_str()).collect();
            return Err(format!(
                "'{def}' has no exposed parameter '{k}'; parameters: {}",
                if names.is_empty() {
                    "(none: enter the subassembly and use expose_param)".to_string()
                } else {
                    names.join(", ")
                }
            ));
        };
        let pname = sp.name.clone();
        let pd =
            sub::param_def(p, &def, &pname).ok_or_else(|| format!("parameter '{pname}' has no attribute behind it"))?;
        vals.push((pname, parse_value(pd, v)?));
    }
    let mut s = String::new();
    let comp = p.comp_mut(id).ok_or("no such component")?;
    for (k, v) in vals {
        s += &format!("{}.{k} = {}\n", comp.name, show(&v));
        comp.params.insert(k, v);
    }
    Ok(s.trim_end().to_string())
}

// ---------------------------------------------------------------------------------------------

fn list(p: &Project) -> String {
    let root = sub::rooted(p);
    let mut s = String::new();
    let crumbs = sub::breadcrumb(p);
    if crumbs.len() > 1 {
        s += &format!("open level: {} (inside a subassembly; exit_subassembly goes back)\n", crumbs.join(" > "));
    } else {
        s += "open level: the top level of the model\n";
    }
    if root.subs.is_empty() {
        s += "no subassemblies in this model (create_subassembly groups components into one)\n";
    }
    for d in &root.subs {
        s += &format!("- {}\n", sub::describe(p, d));
        if !d.description.is_empty() {
            s += &format!("    {}\n", d.description);
        }
        let ports = sub::ports_of(&root, &d.name);
        for pt in &d.ports {
            let Some(i) = ports.iter().find(|x| x.name == pt.name) else { continue };
            let inner = d.components.iter().find(|c| c.id == pt.comp).map(|c| c.name.as_str()).unwrap_or("?");
            s += &format!(
                "    port {} = {inner}.{} ({}, {})\n",
                pt.name,
                pt.interface,
                i.domain.name(),
                if i.owner { "owner" } else { "connector" }
            );
        }
        for sp in &d.params {
            let targets: Vec<String> = sp
                .targets
                .iter()
                .map(|t| {
                    format!(
                        "{}.{}",
                        d.components.iter().find(|c| c.id == t.comp).map(|c| c.name.as_str()).unwrap_or("?"),
                        t.key
                    )
                })
                .collect();
            s += &format!("    parameter {} = {} (sets {})\n", sp.name, show(&sp.default), targets.join(", "));
        }
        let inst: Vec<String> =
            sub::instances_of(&root, &d.name).iter().filter_map(|id| root.comp(*id)).map(|c| c.name.clone()).collect();
        if !inst.is_empty() {
            s += &format!("    top-level instances: {}\n", inst.join(", "));
        }
    }
    let lib = sub::user_library();
    if !lib.is_empty() {
        s += &format!("user library: {}\n", lib.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", "));
    }
    s
}

fn comp_list(p: &Project, a: &Json, k: &str) -> Result<Vec<u32>, String> {
    let arr = arg(a, k)
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("'{k}' must be a list of component ids or names"))?;
    let mut ids = vec![];
    for v in arr {
        let id = find(p, v)?;
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    Ok(ids)
}

fn create(p: &mut Project, a: &Json) -> Result<String, String> {
    let ids = comp_list(p, a, "components")?;
    let g = sub::group(p, &ids, s_arg(a, "name"))?;
    let mut s = format!(
        "created subassembly '{}' from {} components; instance #{} '{}'",
        g.def,
        ids.len(),
        g.instance,
        name_of(p, g.instance)
    );
    if g.ports.is_empty() {
        s += "\nno ports (nothing was connected to the outside)";
    } else {
        s += &format!("\nports: {}", g.ports.join(", "));
    }
    for n in &g.notes {
        s += &format!("\nnote: {n}");
    }
    s += "\nenter_subassembly to expose parameters (expose_param) or more ports (expose_port).";
    Ok(s)
}

fn add_instance(p: &mut Project, a: &Json) -> Result<String, String> {
    let def = s_arg(a, "subassembly").ok_or("missing 'subassembly'")?.to_string();
    let def = sub::def(p, &def)
        .map(|d| d.name.clone())
        .or_else(|| p.subs.iter().find(|d| d.name.eq_ignore_ascii_case(&def)).map(|d| d.name.clone()))
        .ok_or_else(|| {
            format!(
                "no subassembly '{def}'; subassemblies: {}",
                p.subs.iter().map(|d| d.name.as_str()).collect::<Vec<_>>().join(", ")
            )
        })?;
    let pos = match (f_arg(a, "x")?, f_arg(a, "y")?) {
        (Some(x), Some(y)) => [x as f32, y as f32],
        (x, y) => {
            let f = free_slot(p);
            [x.map(|v| v as f32).unwrap_or(f[0]), y.map(|v| v as f32).unwrap_or(f[1])]
        }
    };
    // check the values before anything is placed
    let values = match arg(a, "params") {
        Some(Json::Object(m)) => Some(m.clone()),
        Some(_) => return Err("'params' must be an object".into()),
        None => None,
    };
    let id = sub::add_instance(p, &def, pos, s_arg(a, "name"))?;
    if let Some(m) = values
        && !m.is_empty()
        && let Err(e) = set_instance_params(p, id, &m)
    {
        p.remove(id);
        return Err(e);
    }
    Ok(format!("added instance #{id} '{}' of '{def}'; ports: {}", name_of(p, id), interfaces_str(&p.interfaces(id))))
}

fn enter(p: &mut Project, a: &Json) -> Result<String, String> {
    if let Some(d) = s_arg(a, "subassembly") {
        let name = sub::def(p, d).map(|x| x.name.clone()).ok_or_else(|| format!("no subassembly '{d}'"))?;
        sub::enter_def(p, &name, None)?;
        return Ok(format!("inside '{name}': {} components", p.components.len()));
    }
    let id = find_arg(p, a, "component")?;
    let def = sub::enter(p, id)?;
    Ok(format!(
        "inside '{def}' ({}): {} components, {} connections. The model map now shows the inside; exit_subassembly goes back.",
        sub::breadcrumb(p).join(" > "),
        p.components.len(),
        p.connections.len()
    ))
}

fn exit(p: &mut Project, a: &Json) -> Result<String, String> {
    if p.nav.is_empty() {
        return Err("no subassembly is open (already at the top level)".into());
    }
    let to = if b_arg(a, "all")?.unwrap_or(false) {
        0
    } else {
        p.nav.len().saturating_sub(u_arg(a, "levels")?.unwrap_or(1).max(1))
    };
    sub::exit_to(p, to);
    Ok(format!("open level: {}", sub::breadcrumb(p).join(" > ")))
}

fn expose_port(p: &mut Project, a: &Json) -> Result<String, String> {
    let id = find_arg(p, a, "component")?;
    let iface = s_arg(a, "interface").ok_or("missing 'interface'")?;
    let side = match s_arg(a, "side") {
        None => None,
        Some(s) => Some(match s.to_lowercase().as_str() {
            "left" => Side::Left,
            "right" => Side::Right,
            "top" => Side::Top,
            "bottom" => Side::Bottom,
            _ => return Err("'side' is left, right, top or bottom".into()),
        }),
    };
    // interface names are matched case-insensitively
    let iname = sub::comp_interfaces(p, id)
        .into_iter()
        .find(|x| x.name.eq_ignore_ascii_case(iface))
        .map(|x| x.name)
        .unwrap_or_else(|| iface.to_string());
    let port = sub::expose_port(p, id, &iname, s_arg(a, "name"))?;
    if let (Some(side), Some(def)) = (side, sub::current_def(p).map(str::to_string)) {
        sub::set_port_side(p, &def, &port, Some(side))?;
    }
    Ok(format!("{}.{iname} is now the port '{port}' of '{}'", name_of(p, id), sub::current_def(p).unwrap_or("")))
}

fn expose_param(p: &mut Project, a: &Json) -> Result<String, String> {
    let id = find_arg(p, a, "component")?;
    let key = s_arg(a, "key").ok_or("missing 'key'")?;
    let name = sub::expose_param(p, id, key, s_arg(a, "name"), s_arg(a, "label"))?;
    let def = sub::current_def(p).unwrap_or("").to_string();
    let kind = sub::param_kind(p, &def, &name).map(sub::kind_unit).unwrap_or_default();
    Ok(format!(
        "{}.{key} is now the parameter '{name}' of '{def}'{}",
        name_of(p, id),
        if kind.is_empty() { String::new() } else { format!(" [{kind}]") }
    ))
}

fn unexpose(p: &mut Project, a: &Json) -> Result<String, String> {
    let def = sub::current_def(p).ok_or("open a subassembly first (enter_subassembly)")?.to_string();
    if let Some(port) = s_arg(a, "port_name") {
        sub::remove_port(p, &def, port)?;
        return Ok(format!("removed the port '{port}' of '{def}'"));
    }
    let id = find_arg(p, a, "component").map_err(|_| "give a 'port_name', or a 'component' and 'key'".to_string())?;
    let key = s_arg(a, "key").ok_or("missing 'key'")?;
    sub::unexpose_param(p, id, key)?;
    Ok(format!("{}.{key} is no longer exposed", name_of(p, id)))
}

fn explode(p: &mut Project, a: &Json) -> Result<String, String> {
    let id = find_arg(p, a, "component")?;
    let name = name_of(p, id);
    let ids = sub::explode(p, id)?;
    Ok(format!(
        "exploded '{name}' into {} components: {}",
        ids.len(),
        ids.iter().map(|i| format!("#{i} {}", name_of(p, *i))).collect::<Vec<_>>().join(", ")
    ))
}

fn save(p: &mut Project, a: &Json) -> Result<String, String> {
    let name = s_arg(a, "subassembly").ok_or("missing 'subassembly'")?;
    let name =
        sub::def(&sub::rooted(p), name).map(|d| d.name.clone()).ok_or_else(|| format!("no subassembly '{name}'"))?;
    let path = match s_arg(a, "path") {
        Some(f) => {
            let f = PathBuf::from(f);
            sub::save_def(p, &name, &f)?;
            f
        }
        None => sub::save_to_user_library(p, &name)?,
    };
    Ok(format!("saved '{name}' to {}", path.display()))
}

fn load(p: &mut Project, a: &Json) -> Result<String, String> {
    let path = match (s_arg(a, "path"), s_arg(a, "library_name")) {
        (Some(f), _) => PathBuf::from(f),
        (None, Some(n)) => sub::user_library()
            .into_iter()
            .find(|(x, _)| x.eq_ignore_ascii_case(n))
            .map(|(_, f)| f)
            .ok_or_else(|| format!("no subassembly '{n}' in the user library"))?,
        (None, None) => return Err("give a 'path' or a 'library_name'".into()),
    };
    let file = sub::read_file(&path)?;
    let name = sub::import(p, file)?;
    let mut s = format!("added subassembly '{name}' from {}", path.display());
    if b_arg(a, "place")?.unwrap_or(true) {
        let pos = match (f_arg(a, "x")?, f_arg(a, "y")?) {
            (Some(x), Some(y)) => [x as f32, y as f32],
            _ => free_slot(p),
        };
        let id = sub::add_instance(p, &name, pos, None)?;
        s += &format!("; instance #{id} '{}', ports: {}", name_of(p, id), interfaces_str(&p.interfaces(id)));
    }
    Ok(s)
}

fn delete(p: &mut Project, a: &Json) -> Result<String, String> {
    let name = s_arg(a, "subassembly").ok_or("missing 'subassembly'")?;
    sub::delete_def(p, name)?;
    Ok(format!("deleted subassembly '{name}'"))
}
