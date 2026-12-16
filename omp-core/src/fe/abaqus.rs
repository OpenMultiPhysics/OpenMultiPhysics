//! Abaqus input file reader (`.inp`, flat input without parts and instances): nodes, elements,
//! node and element sets, materials, sections, boundary conditions and concentrated loads.
//!
//! Keywords read: `*NODE` (NSET=), `*ELEMENT` (TYPE=, ELSET=), `*NSET` / `*ELSET` (GENERATE),
//! `*MATERIAL` (NAME=), `*ELASTIC` (isotropic: E, ν), `*DENSITY`, `*EXPANSION`, `*SOLID SECTION`,
//! `*SHELL SECTION` (thickness), `*BEAM SECTION` / `*TRUSS SECTION` (RECT, CIRC, area), `*BOUNDARY`
//! (node or set, first and last dof, value; the ENCASTRE / PINNED / XSYMM ... shorthands),
//! `*CLOAD`. Other keywords (`*STEP`, `*STATIC`, `*OUTPUT`, ...) carry no part data and are
//! skipped; `*INCLUDE`, `*PART` and `*INSTANCE` are reported as warnings.
//!
//! Element types as in `fe::io` (C3D4, C3D10, C3D8, C3D20, S4, S8, S3, STRI6, B31, T3D2, B32, T3D3
//! and their reduced / hybrid variants); the Abaqus node order equals Chrono's.

use super::ElemShape;
use super::deck::{Constraint, DeckModel, NodalLoad, PartMaterial, build_mesh};
use super::geom::V3;
use std::collections::{BTreeMap, HashMap};

/// Isotropic elastic material.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Material {
    pub name: String,
    pub e: f64,
    pub nu: f64,
    pub rho: f64,
    pub alpha: f64,
}

/// Section assignment of an element set.
#[derive(Clone, Debug, PartialEq)]
pub struct Section {
    /// SOLID, SHELL, BEAM or TRUSS
    pub kind: String,
    pub elset: String,
    pub material: String,
    pub thickness: Option<f64>,
    pub area: Option<f64>,
}

/// `*BOUNDARY` line.
#[derive(Clone, Debug, PartialEq)]
pub struct Boundary {
    /// node label or node set name
    pub target: String,
    pub first: u32,
    pub last: u32,
    pub value: f64,
}

/// `*CLOAD` line.
#[derive(Clone, Debug, PartialEq)]
pub struct CLoad {
    pub target: String,
    pub dof: u32,
    pub value: f64,
}

/// Parsed input file. Set and material names are upper case (Abaqus names are case insensitive).
#[derive(Clone, Debug, Default)]
pub struct InpDeck {
    pub nodes: HashMap<i64, V3>,
    /// (label, shape, node labels)
    pub elements: Vec<(i64, ElemShape, Vec<i64>)>,
    pub nsets: BTreeMap<String, Vec<i64>>,
    pub elsets: BTreeMap<String, Vec<i64>>,
    pub materials: Vec<Material>,
    pub sections: Vec<Section>,
    pub boundaries: Vec<Boundary>,
    pub cloads: Vec<CLoad>,
    pub warnings: Vec<String>,
}

/// Element shape of an Abaqus element type.
pub fn shape_of_type(t: &str) -> Option<ElemShape> {
    let t = t.trim().to_uppercase();
    Some(match t.as_str() {
        t if t.starts_with("C3D4") => ElemShape::Tet4,
        t if t.starts_with("C3D10") => ElemShape::Tet10,
        t if t.starts_with("C3D8") => ElemShape::Hex8,
        t if t.starts_with("C3D20") => ElemShape::Hex20,
        t if t.starts_with("S4") => ElemShape::Quad4,
        t if t.starts_with("S8") => ElemShape::Quad8,
        t if t.starts_with("S3") || t.starts_with("STRI3") => ElemShape::Tri3,
        t if t.starts_with("STRI6") || t.starts_with("S6") => ElemShape::Tri6,
        t if t.starts_with("B31") || t.starts_with("T3D2") => ElemShape::Seg2,
        t if t.starts_with("B32") || t.starts_with("T3D3") => ElemShape::Seg3,
        _ => return None,
    })
}

/// Keyword and its parameters (upper-case keys, values as written) of a keyword line.
fn keyword(line: &str) -> (String, HashMap<String, String>) {
    let mut parts = line[1..].split(',');
    let kw = parts.next().unwrap_or("").trim().to_uppercase();
    let mut params = HashMap::new();
    for p in parts {
        let (k, v) = match p.split_once('=') {
            Some((k, v)) => (k.trim().to_uppercase(), v.trim().to_string()),
            None => (p.trim().to_uppercase(), String::new()),
        };
        if !k.is_empty() {
            params.insert(k, v);
        }
    }
    (kw, params)
}

fn up(s: &str) -> String {
    s.trim().to_uppercase()
}

fn num(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() { None } else { t.replace(['D', 'd'], "E").parse().ok() }
}

/// Reads an input file.
pub fn read(path: &str) -> Result<InpDeck, String> {
    parse(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)
}

/// Parses input file text.
pub fn parse(text: &str) -> Result<InpDeck, String> {
    let mut d = InpDeck::default();
    let mut kw = String::new();
    let mut params: HashMap<String, String> = HashMap::new();
    let mut shape: Option<ElemShape> = None;
    let mut pending: Vec<i64> = vec![];
    let mut skipped: Vec<String> = vec![];
    // the first data line of a section keyword gives its thickness / dimensions
    let mut section_data = false;
    for raw in text.lines() {
        let l = raw.trim();
        if l.is_empty() || l.starts_with("**") {
            continue;
        }
        if l.starts_with('*') {
            (kw, params) = keyword(l);
            pending.clear();
            match kw.as_str() {
                "ELEMENT" => {
                    let t = params.get("TYPE").cloned().unwrap_or_default();
                    shape = shape_of_type(&t);
                    if shape.is_none() {
                        d.warnings.push(format!("element type '{t}' is not supported"));
                    }
                }
                "MATERIAL" => d.materials.push(Material {
                    name: up(params.get("NAME").map(|s| s.as_str()).unwrap_or("")),
                    ..Default::default()
                }),
                "INCLUDE" | "PART" | "INSTANCE" | "ASSEMBLY" => {
                    if !skipped.contains(&kw) {
                        d.warnings.push(format!(
                            "*{kw} is not supported: give a flat input file (no parts, instances or include files)"
                        ));
                        skipped.push(kw.clone());
                    }
                }
                "ELASTIC" => {
                    let ty = params.get("TYPE").map(|s| up(s)).unwrap_or_else(|| "ISOTROPIC".into());
                    if ty != "ISOTROPIC" {
                        d.warnings.push(format!("*ELASTIC, TYPE={ty} is read as isotropic (first two constants)"));
                    }
                }
                "SOLID SECTION" | "SHELL SECTION" | "BEAM SECTION" | "TRUSS SECTION" => {
                    let kind = kw.split(' ').next().unwrap_or("").to_string();
                    let elset = up(params.get("ELSET").map(|s| s.as_str()).unwrap_or(""));
                    let material = up(params.get("MATERIAL").map(|s| s.as_str()).unwrap_or(""));
                    d.sections.push(Section { kind, elset, material, thickness: None, area: None });
                    section_data = true;
                }
                "BOUNDARY" | "CLOAD" => {
                    if params.contains_key("OP") || params.contains_key("AMPLITUDE") {
                        d.warnings.push(format!("*{kw}: OP / AMPLITUDE parameters are ignored"));
                    }
                }
                _ => {}
            }
            continue;
        }
        let f: Vec<&str> = l.split(',').map(|s| s.trim()).collect();
        match kw.as_str() {
            "NODE" => {
                if let (Some(id), Some(x)) =
                    (f.first().and_then(|s| s.parse::<i64>().ok()), f.get(1).and_then(|s| num(s)))
                {
                    let p =
                        [x, f.get(2).and_then(|s| num(s)).unwrap_or(0.0), f.get(3).and_then(|s| num(s)).unwrap_or(0.0)];
                    d.nodes.insert(id, p);
                    if let Some(set) = params.get("NSET") {
                        d.nsets.entry(up(set)).or_default().push(id);
                    }
                }
            }
            "ELEMENT" => {
                if let Some(s) = shape {
                    pending.extend(f.iter().filter_map(|x| x.parse::<i64>().ok()));
                    if pending.len() > s.n_nodes() {
                        let id = pending[0];
                        d.elements.push((id, s, pending[1..=s.n_nodes()].to_vec()));
                        if let Some(set) = params.get("ELSET") {
                            d.elsets.entry(up(set)).or_default().push(id);
                        }
                        pending.clear();
                    }
                }
            }
            "NSET" | "ELSET" => {
                let name = up(params.get(kw.as_str()).map(|s| s.as_str()).unwrap_or(""));
                let mut ids: Vec<i64> = vec![];
                if params.contains_key("GENERATE") {
                    let v: Vec<i64> = f.iter().filter_map(|x| x.parse().ok()).collect();
                    if v.len() >= 2 {
                        let step = v.get(2).copied().unwrap_or(1).max(1);
                        ids.extend((v[0]..=v[1]).step_by(step as usize));
                    }
                } else {
                    for x in f.iter().filter(|x| !x.is_empty()) {
                        match x.parse::<i64>() {
                            Ok(i) => ids.push(i),
                            // a set of sets
                            Err(_) => {
                                let src = if kw == "NSET" { &d.nsets } else { &d.elsets };
                                ids.extend(src.get(&up(x)).cloned().unwrap_or_default());
                            }
                        }
                    }
                }
                let target = if kw == "NSET" { &mut d.nsets } else { &mut d.elsets };
                target.entry(name).or_default().extend(ids);
            }
            "ELASTIC" => {
                if let (Some(m), Some(e)) = (d.materials.last_mut(), f.first().and_then(|s| num(s))) {
                    m.e = e;
                    m.nu = f.get(1).and_then(|s| num(s)).unwrap_or(0.0);
                }
            }
            "DENSITY" => {
                if let (Some(m), Some(r)) = (d.materials.last_mut(), f.first().and_then(|s| num(s))) {
                    m.rho = r;
                }
            }
            "EXPANSION" => {
                if let (Some(m), Some(a)) = (d.materials.last_mut(), f.first().and_then(|s| num(s))) {
                    m.alpha = a;
                }
            }
            "SOLID SECTION" | "SHELL SECTION" | "BEAM SECTION" | "TRUSS SECTION" if section_data => {
                section_data = false;
                let first = f.first().and_then(|s| num(s));
                let sec_type = params.get("SECTION").map(|s| up(s)).unwrap_or_default();
                if let Some(sec) = d.sections.last_mut() {
                    match sec.kind.as_str() {
                        "SHELL" => sec.thickness = first,
                        "TRUSS" => sec.area = first,
                        "BEAM" => {
                            sec.area = match sec_type.as_str() {
                                "RECT" => first.zip(f.get(1).and_then(|s| num(s))).map(|(a, b)| a * b),
                                "CIRC" => first.map(|r| std::f64::consts::PI * r * r),
                                _ => None,
                            }
                        }
                        _ => {}
                    }
                }
            }
            "BOUNDARY" => {
                let target = up(f.first().copied().unwrap_or(""));
                let second = f.get(1).copied().unwrap_or("");
                let (first, last, value) = match up(second).as_str() {
                    "ENCASTRE" => (1, 6, 0.0),
                    "PINNED" => (1, 3, 0.0),
                    "XSYMM" | "YSYMM" | "ZSYMM" | "XASYMM" | "YASYMM" | "ZASYMM" => {
                        d.warnings.push(format!(
                            "*BOUNDARY {target}, {second}: symmetry shorthand read as the translation of its axis only"
                        ));
                        let k = match up(second).chars().next() {
                            Some('Y') => 2,
                            Some('Z') => 3,
                            _ => 1,
                        };
                        (k, k, 0.0)
                    }
                    _ => {
                        let a = second.parse::<u32>().unwrap_or(1);
                        let b = f.get(2).and_then(|s| s.parse::<u32>().ok()).unwrap_or(a);
                        (a, b, f.get(3).and_then(|s| num(s)).unwrap_or(0.0))
                    }
                };
                d.boundaries.push(Boundary { target, first, last, value });
            }
            "CLOAD" => {
                if let (Some(t), Some(dof), Some(v)) =
                    (f.first(), f.get(1).and_then(|s| s.parse::<u32>().ok()), f.get(2).and_then(|s| num(s)))
                {
                    d.cloads.push(CLoad { target: up(t), dof, value: v });
                }
            }
            _ => {}
        }
    }
    Ok(d)
}

impl InpDeck {
    /// Node labels of a node label or node set name.
    pub fn nodes_of(&self, target: &str) -> Vec<i64> {
        match target.trim().parse::<i64>() {
            Ok(i) => vec![i],
            Err(_) => self.nsets.get(&target.trim().to_uppercase()).cloned().unwrap_or_default(),
        }
    }

    /// Material and section of the element `label`.
    pub fn material_of(&self, label: i64) -> Option<PartMaterial> {
        let sec =
            self.sections.iter().find(|s| self.elsets.get(&s.elset).map(|v| v.contains(&label)).unwrap_or(false))?;
        let m = self.materials.iter().find(|m| m.name == sec.material)?;
        Some(PartMaterial {
            name: m.name.clone(),
            e: m.e,
            nu: m.nu,
            rho: m.rho,
            alpha: m.alpha,
            thickness: sec.thickness,
            area: sec.area,
        })
    }

    /// The input file as a part: mesh, material of the first element, boundary sets and loads.
    pub fn to_model(&self) -> Result<DeckModel, String> {
        let mut warnings = self.warnings.clone();
        let elems: Vec<(ElemShape, Vec<i64>)> = self.elements.iter().map(|e| (e.1, e.2.clone())).collect();
        let (mesh, ids) = build_mesh(&self.nodes, &elems, &mut warnings)?;
        let mut model = DeckModel { mesh, ids, ..Default::default() };
        let used: Vec<i64> = self.elements.iter().filter(|e| e.1 == model.mesh.shape).map(|e| e.0).collect();
        model.material = used.first().and_then(|l| self.material_of(*l));
        if model.material.is_none() {
            warnings.push("no *SOLID / *SHELL SECTION with an *ELASTIC material found for the elements: the part keeps its own material".into());
        }
        let index: HashMap<i64, u32> = model.ids.iter().enumerate().map(|(k, id)| (*id, k as u32)).collect();
        for b in &self.boundaries {
            let labels = self.nodes_of(&b.target);
            let nodes: Vec<u32> = labels.iter().filter_map(|l| index.get(l).copied()).collect();
            if nodes.is_empty() {
                warnings.push(format!("*BOUNDARY {}: no node of the part", b.target));
                continue;
            }
            let dofs: String = (b.first.max(1)..=b.last.min(6)).map(|k| char::from(b'0' + k as u8)).collect();
            model.constraints.push(Constraint { name: b.target.clone(), nodes, dofs, value: b.value });
        }
        for c in &self.cloads {
            for l in self.nodes_of(&c.target) {
                let Some(&node) = index.get(&l) else {
                    warnings.push(format!("*CLOAD on node {l} that is not on the part"));
                    continue;
                };
                let (mut force, mut moment) = ([0.0f64; 3], [0.0f64; 3]);
                match c.dof {
                    1..=3 => force[c.dof as usize - 1] = c.value,
                    4..=6 => moment[c.dof as usize - 4] = c.value,
                    _ => continue,
                }
                model.loads.push(NodalLoad { name: c.target.clone(), node, force, moment });
            }
        }
        model.mesh.warnings = warnings.clone();
        model.warnings = warnings;
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DECK: &str = "\
*HEADING
cantilever, two C3D8
*NODE, NSET=ALL
1, 0., 0., 0.
2, 0.5, 0., 0.
3, 1., 0., 0.
4, 0., 0.1, 0.
5, 0.5, 0.1, 0.
6, 1., 0.1, 0.
7, 0., 0., 0.1
8, 0.5, 0., 0.1
9, 1., 0., 0.1
10, 0., 0.1, 0.1
11, 0.5, 0.1, 0.1
12, 1., 0.1, 0.1
*ELEMENT, TYPE=C3D8R, ELSET=BAR
1, 1, 2, 5, 4, 7, 8, 11,
10
2, 2, 3, 6, 5, 8, 9, 12, 11
*NSET, NSET=ROOT, GENERATE
1, 10, 3
*NSET, NSET=TIP
3, 6, 9, 12
*MATERIAL, NAME=Steel
*ELASTIC
210e9, 0.3
*DENSITY
7850.
*SOLID SECTION, ELSET=bar, MATERIAL=STEEL
,
*BOUNDARY
ROOT, ENCASTRE
*STEP
*STATIC
*CLOAD
TIP, 3, -25.
*END STEP
";

    #[test]
    fn cantilever_input_file() {
        let d = parse(DECK).unwrap();
        assert_eq!(d.nodes.len(), 12);
        assert_eq!(d.elements.len(), 2);
        assert_eq!(d.elements[0].2, vec![1, 2, 5, 4, 7, 8, 11, 10]);
        assert_eq!(d.nsets["ROOT"], vec![1, 4, 7, 10]);
        assert_eq!(d.elsets["BAR"], vec![1, 2]);
        let model = d.to_model().unwrap();
        assert_eq!(model.mesh.shape, ElemShape::Hex8);
        let m = model.material.clone().unwrap();
        assert_eq!((m.name.as_str(), m.e, m.nu, m.rho), ("STEEL", 210e9, 0.3, 7850.0));
        assert_eq!(model.constraints.len(), 1);
        assert_eq!(model.constraints[0].dofs, "123456");
        assert_eq!(model.constraints[0].nodes.len(), 4);
        assert_eq!(model.total_force(), [0.0, 0.0, -100.0]);
        assert!(model.warnings.is_empty(), "{:?}", model.warnings);
    }

    #[test]
    fn shell_section_and_dof_ranges() {
        let deck = "\
*NODE
1, 0, 0, 0
2, 1, 0, 0
3, 1, 1, 0
4, 0, 1, 0
*ELEMENT, TYPE=S4R, ELSET=PLATE
1, 1, 2, 3, 4
*MATERIAL, NAME=AL
*ELASTIC
70.e9, 0.33
*SHELL SECTION, ELSET=PLATE, MATERIAL=AL
0.002, 5
*BOUNDARY
1, 1, 3
2, 3, , 0.001
*INCLUDE, INPUT=more.inp
";
        let d = parse(deck).unwrap();
        let model = d.to_model().unwrap();
        assert_eq!(model.mesh.shape, ElemShape::Quad4);
        assert_eq!(model.material.as_ref().unwrap().thickness, Some(0.002));
        assert_eq!(model.constraints[0].dofs, "123");
        assert_eq!((model.constraints[1].dofs.as_str(), model.constraints[1].value), ("3", 0.001));
        assert!(model.warnings.iter().any(|w| w.contains("INCLUDE")));
    }
}
