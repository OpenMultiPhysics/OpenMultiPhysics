//! Nastran bulk data reader (`.bdf`, `.nas`, `.dat`): small field, large field (`GRID*`) and free
//! field (comma separated) cards with continuations.
//!
//! Cards read: `GRID` (also in `CORD2R` / `CORD2C` / `CORD2S` systems), `CTETRA` (4 / 10 nodes),
//! `CHEXA` (8 / 20), `CQUAD4` / `CQUADR`, `CQUAD8`, `CTRIA3` / `CTRIAR`, `CTRIA6`, `CBAR`, `CBEAM`,
//! `CROD`, `CONROD`, `MAT1`, `PSOLID`, `PSHELL`, `PROD`, `PBAR`, `PBEAM`, `SPC1`, `SPC`, `FORCE`,
//! `MOMENT`. Other cards (`CPENTA`, `RBE2`, `RBE3`, `INCLUDE`, ...) are reported as warnings. When
//! the file has a `BEGIN BULK` line only the bulk section up to `ENDDATA` is read.
//!
//! Node order: Nastran's corner-then-midside order equals Chrono's for TETRA10, QUAD8 and TRIA6; the
//! 20-node CHEXA lists the vertical edges (G13–G16) before the top edges (G17–G20) and is reordered.
//! Real fields accept the Nastran short exponent forms (`1.-3`, `2.5+4`, `1.0D3`).

use super::ElemShape;
use super::deck::{Constraint, DeckModel, NodalLoad, PartMaterial, build_mesh};
use super::geom::{V3, add, cross, scale, sub, unit};
use std::collections::{BTreeSet, HashMap};

/// A coordinate system card.
#[derive(Clone, Debug, PartialEq)]
pub struct Coord {
    pub id: i64,
    /// 'R' rectangular, 'C' cylindrical, 'S' spherical
    pub kind: char,
    /// reference system of the points a, b, c
    pub rid: i64,
    pub a: V3,
    pub b: V3,
    pub c: V3,
}

/// An element card.
#[derive(Clone, Debug, PartialEq)]
pub struct Element {
    pub id: i64,
    /// property id (CONROD: 0, its material in `mid`)
    pub pid: i64,
    pub shape: ElemShape,
    /// grid ids in Chrono's node order
    pub nodes: Vec<i64>,
    /// CONROD: material id and area
    pub mid: i64,
    pub area: f64,
}

/// MAT1 isotropic material.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mat1 {
    pub id: i64,
    pub e: f64,
    pub g: f64,
    pub nu: f64,
    pub rho: f64,
    pub alpha: f64,
}

/// Property card (PSOLID, PSHELL, PROD, PBAR, PBEAM).
#[derive(Clone, Debug, PartialEq)]
pub struct Property {
    pub id: i64,
    pub kind: String,
    pub mid: i64,
    /// PSHELL thickness
    pub t: Option<f64>,
    /// PROD / PBAR / PBEAM area
    pub area: Option<f64>,
}

/// SPC1 / SPC constraint of a set of grids.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spc {
    pub sid: i64,
    pub dofs: String,
    pub grids: Vec<i64>,
    pub value: f64,
}

/// FORCE / MOMENT card.
#[derive(Clone, Debug, PartialEq)]
pub struct Load {
    pub sid: i64,
    pub grid: i64,
    pub cid: i64,
    pub moment: bool,
    /// scale · direction
    pub v: V3,
}

/// Parsed bulk data.
#[derive(Clone, Debug, Default)]
pub struct BulkDeck {
    /// grid id -> position in the basic system
    pub grids: HashMap<i64, V3>,
    pub elements: Vec<Element>,
    pub materials: Vec<Mat1>,
    pub properties: Vec<Property>,
    pub coords: Vec<Coord>,
    pub spcs: Vec<Spc>,
    pub loads: Vec<Load>,
    pub warnings: Vec<String>,
}

/// Cards that carry no information for a part and are skipped silently.
const IGNORED: &[&str] = &[
    "PARAM", "EIGRL", "EIGR", "ENDDATA", "SPCADD", "LOAD", "MAT4", "TEMPD", "NSM", "DTI", "ASET", "ASET1", "SUPORT",
    "LSEQ", "GRAV",
];

/// Reads a bulk data file.
pub fn read(path: &str) -> Result<BulkDeck, String> {
    parse(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)
}

/// Reads the mesh of a bulk data file (for `fe::io::read_volume_mesh`); deck warnings go to
/// `Mesh::warnings`.
pub fn read_mesh(path: &str) -> Result<super::Mesh, String> {
    Ok(read(path)?.to_model()?.mesh)
}

/// Splits the bulk data into cards: the card name and its data fields (field 2 onward, eight per
/// small-field line, four per large-field line, the continuation fields dropped).
pub fn cards(text: &str) -> Vec<(String, Vec<String>)> {
    let upper_has_bulk = text.lines().any(|l| {
        l.trim_start().to_uppercase().starts_with("BEGIN BULK")
            || l.trim_start().to_uppercase().starts_with("BEGIN SUPER")
    });
    let mut in_bulk = !upper_has_bulk;
    let mut out: Vec<(String, Vec<String>)> = vec![];
    for raw in text.lines() {
        let line = raw.split('$').next().unwrap_or("");
        let line = expand_tabs(line.trim_end());
        let up = line.trim_start().to_uppercase();
        if !in_bulk {
            if up.starts_with("BEGIN BULK") || up.starts_with("BEGIN SUPER") {
                in_bulk = true;
            }
            continue;
        }
        if up.starts_with("ENDDATA") {
            break;
        }
        if line.trim().is_empty() {
            continue;
        }
        let first_char = line.chars().next().unwrap_or(' ');
        let continuation = first_char == '+' || first_char == '*' || first_char == ' ' || first_char == ',';
        let (name, fields) = if line.contains(',') {
            let toks: Vec<String> = line.split(',').map(|s| s.trim().to_string()).collect();
            let name = toks[0].to_uppercase();
            let large = name.ends_with('*');
            let width = if large { 4 } else { 8 };
            let mut f: Vec<String> = toks.iter().skip(1).take(width).cloned().collect();
            f.resize(width, String::new());
            (name, f)
        } else {
            let head: String = line.chars().take(8).collect();
            let name = head.trim().to_uppercase();
            let large = name.ends_with('*') || (continuation && first_char == '*');
            let (width, n) = if large { (16, 4) } else { (8, 8) };
            let chars: Vec<char> = line.chars().collect();
            let mut f = Vec::with_capacity(n);
            for k in 0..n {
                let s = 8 + k * width;
                let e = (s + width).min(chars.len());
                f.push(if s < chars.len() {
                    chars[s..e].iter().collect::<String>().trim().to_string()
                } else {
                    String::new()
                });
            }
            (name, f)
        };
        if continuation && !out.is_empty() {
            out.last_mut().unwrap().1.extend(fields);
        } else if !continuation {
            out.push((name.trim_end_matches('*').to_string(), fields));
        }
    }
    // trailing blank fields are not data
    for c in out.iter_mut() {
        while c.1.last().map(|s| s.is_empty()).unwrap_or(false) {
            c.1.pop();
        }
    }
    out
}

fn expand_tabs(s: &str) -> String {
    if !s.contains('\t') {
        return s.to_string();
    }
    let mut o = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        if ch == '\t' {
            let n = 8 - o.chars().count() % 8;
            o.extend(std::iter::repeat_n(' ', n));
        } else {
            o.push(ch);
        }
    }
    o
}

/// Parses a Nastran real field (`1.5`, `1.5E3`, `1.5+3`, `1.5-3`, `1.5D3`, `7`); None if blank.
pub fn real(s: &str) -> Option<f64> {
    let t = s.trim().replace(['D', 'd'], "E");
    if t.is_empty() {
        return None;
    }
    if let Ok(v) = t.parse::<f64>() {
        return Some(v);
    }
    // implicit exponent: the last sign that does not follow 'E' and is not the leading sign
    let b = t.as_bytes();
    let k = (1..b.len()).rev().find(|&i| (b[i] == b'+' || b[i] == b'-') && b[i - 1] != b'E' && b[i - 1] != b'e')?;
    format!("{}E{}", &t[..k], &t[k..]).parse().ok()
}

fn int(s: &str) -> Option<i64> {
    let t = s.trim();
    if t.is_empty() { None } else { t.parse().ok().or_else(|| real(t).filter(|v| v.fract() == 0.0).map(|v| v as i64)) }
}

/// Parses bulk data text.
pub fn parse(text: &str) -> Result<BulkDeck, String> {
    let mut d = BulkDeck::default();
    let mut local_grids: Vec<(i64, i64, V3)> = vec![];
    let mut unknown: BTreeSet<String> = BTreeSet::new();
    for (name, f) in cards(text) {
        let g = |k: usize| -> &str { f.get(k).map(|s| s.as_str()).unwrap_or("") };
        let gi = |k: usize| -> i64 { int(g(k)).unwrap_or(0) };
        let gr = |k: usize| -> f64 { real(g(k)).unwrap_or(0.0) };
        match name.as_str() {
            "GRID" => {
                let id = int(g(0)).ok_or_else(|| format!("GRID without id: {f:?}"))?;
                local_grids.push((id, gi(1), [gr(2), gr(3), gr(4)]));
            }
            "CORD2R" | "CORD2C" | "CORD2S" => {
                let kind = name.chars().nth(5).unwrap_or('R');
                d.coords.push(Coord {
                    id: gi(0),
                    kind,
                    rid: gi(1),
                    a: [gr(2), gr(3), gr(4)],
                    b: [gr(5), gr(6), gr(7)],
                    c: [gr(8), gr(9), gr(10)],
                });
            }
            "CTETRA" | "CHEXA" | "CQUAD4" | "CQUADR" | "CQUAD8" | "CTRIA3" | "CTRIAR" | "CTRIA6" | "CBAR" | "CBEAM"
            | "CROD" => {
                let (eid, pid) = (gi(0), gi(1));
                let ids: Vec<Option<i64>> = (2..f.len()).map(|k| int(g(k))).collect();
                let given = |n: usize| -> Option<Vec<i64>> {
                    if ids.len() >= n && ids[..n].iter().all(|v| v.is_some()) {
                        Some(ids[..n].iter().map(|v| v.unwrap()).collect())
                    } else {
                        None
                    }
                };
                let (shape, nodes) = match name.as_str() {
                    "CTETRA" => match (given(10), given(4)) {
                        (Some(v), _) => (ElemShape::Tet10, v),
                        (None, Some(v)) => (ElemShape::Tet4, v),
                        _ => return Err(format!("CTETRA {eid}: needs 4 or 10 grids")),
                    },
                    "CHEXA" => match (given(20), given(8)) {
                        (Some(v), _) => {
                            let mut o = v[..12].to_vec();
                            o.extend_from_slice(&v[16..20]);
                            o.extend_from_slice(&v[12..16]);
                            (ElemShape::Hex20, o)
                        }
                        (None, Some(v)) => (ElemShape::Hex8, v),
                        _ => return Err(format!("CHEXA {eid}: needs 8 or 20 grids")),
                    },
                    "CQUAD8" => match (given(8), given(4)) {
                        (Some(v), _) => (ElemShape::Quad8, v),
                        (None, Some(v)) => (ElemShape::Quad4, v),
                        _ => return Err(format!("CQUAD8 {eid}: needs 8 grids")),
                    },
                    "CTRIA6" => match (given(6), given(3)) {
                        (Some(v), _) => (ElemShape::Tri6, v),
                        (None, Some(v)) => (ElemShape::Tri3, v),
                        _ => return Err(format!("CTRIA6 {eid}: needs 6 grids")),
                    },
                    "CQUAD4" | "CQUADR" => {
                        (ElemShape::Quad4, given(4).ok_or_else(|| format!("{name} {eid}: needs 4 grids"))?)
                    }
                    "CTRIA3" | "CTRIAR" => {
                        (ElemShape::Tri3, given(3).ok_or_else(|| format!("{name} {eid}: needs 3 grids"))?)
                    }
                    _ => (ElemShape::Seg2, given(2).ok_or_else(|| format!("{name} {eid}: needs 2 grids"))?),
                };
                if (name == "CTETRA" && shape == ElemShape::Tet4 && ids.iter().skip(4).any(|v| v.is_some()))
                    || (name == "CHEXA" && shape == ElemShape::Hex8 && ids.iter().skip(8).any(|v| v.is_some()))
                {
                    d.warnings.push(format!("{name} {eid}: incomplete mid-side grids ignored (linear element)"));
                }
                d.elements.push(Element { id: eid, pid, shape, nodes, mid: 0, area: 0.0 });
            }
            "CONROD" => {
                d.elements.push(Element {
                    id: gi(0),
                    pid: 0,
                    shape: ElemShape::Seg2,
                    nodes: vec![gi(1), gi(2)],
                    mid: gi(3),
                    area: gr(4),
                });
            }
            "MAT1" => {
                let (e, gm, nu) = (real(g(1)), real(g(2)), real(g(3)));
                // two of E, G, ν given: the third from G = E / (2 (1 + ν))
                let (e, gm, nu) = match (e, gm, nu) {
                    (Some(e), Some(gm), None) => (e, gm, e / (2.0 * gm) - 1.0),
                    (Some(e), None, Some(nu)) => (e, e / (2.0 * (1.0 + nu)), nu),
                    (None, Some(gm), Some(nu)) => (2.0 * gm * (1.0 + nu), gm, nu),
                    (Some(e), Some(gm), Some(nu)) => (e, gm, nu),
                    (Some(e), None, None) => (e, e / 2.0, 0.0),
                    _ => return Err(format!("MAT1 {}: E or G must be given", gi(0))),
                };
                d.materials.push(Mat1 { id: gi(0), e, g: gm, nu, rho: gr(4), alpha: gr(5) });
            }
            "PSOLID" => d.properties.push(Property { id: gi(0), kind: name.clone(), mid: gi(1), t: None, area: None }),
            "PSHELL" => {
                d.properties.push(Property { id: gi(0), kind: name.clone(), mid: gi(1), t: real(g(2)), area: None })
            }
            "PROD" | "PBAR" | "PBEAM" => {
                d.properties.push(Property { id: gi(0), kind: name.clone(), mid: gi(1), t: None, area: real(g(2)) })
            }
            "SPC1" => {
                let (sid, dofs) = (gi(0), g(1).to_string());
                let rest: Vec<&str> = f.iter().skip(2).map(|s| s.as_str()).collect();
                let mut grids = vec![];
                if rest.len() >= 3 && rest[1].eq_ignore_ascii_case("THRU") {
                    let (a, b) = (int(rest[0]).unwrap_or(0), int(rest[2]).unwrap_or(-1));
                    grids.extend(a..=b);
                } else {
                    grids.extend(rest.iter().filter_map(|s| int(s)));
                }
                d.spcs.push(Spc { sid, dofs, grids, value: 0.0 });
            }
            "SPC" => {
                // SID G1 C1 D1 G2 C2 D2
                let sid = gi(0);
                for k in [1usize, 4] {
                    if let Some(gid) = int(g(k)) {
                        d.spcs.push(Spc { sid, dofs: g(k + 1).to_string(), grids: vec![gid], value: gr(k + 2) });
                    }
                }
            }
            "FORCE" | "MOMENT" => {
                let s = gr(3);
                d.loads.push(Load {
                    sid: gi(0),
                    grid: gi(1),
                    cid: gi(2),
                    moment: name == "MOMENT",
                    v: [s * gr(4), s * gr(5), s * gr(6)],
                });
            }
            n if IGNORED.contains(&n) => {}
            n => {
                unknown.insert(n.to_string());
            }
        }
    }
    if !unknown.is_empty() {
        d.warnings.push(format!("cards not read: {}", unknown.into_iter().collect::<Vec<_>>().join(", ")));
    }
    // grids into the basic system
    for (id, cp, x) in local_grids {
        let p = to_basic(&d.coords, cp, x, 0)?;
        d.grids.insert(id, p);
    }
    for l in d.loads.iter_mut() {
        if l.cid != 0 {
            // the direction of FORCE / MOMENT is given in the axes of the system CID
            let (_, e) = axes(&d.coords, l.cid, 0)?;
            l.v = add(add(scale(e[0], l.v[0]), scale(e[1], l.v[1])), scale(e[2], l.v[2]));
        }
    }
    Ok(d)
}

/// Origin and unit axes of the coordinate system `cid` in the basic system.
fn axes(coords: &[Coord], cid: i64, depth: usize) -> Result<(V3, [V3; 3]), String> {
    if cid == 0 {
        return Ok(([0.0; 3], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]));
    }
    if depth > 32 {
        return Err(format!("coordinate system {cid}: circular reference"));
    }
    let c = coords
        .iter()
        .find(|c| c.id == cid)
        .ok_or_else(|| format!("coordinate system {cid} is not defined (CORD1* cards are not read)"))?;
    let (a, b, cc) = if c.rid == 0 {
        (c.a, c.b, c.c)
    } else {
        (
            to_basic(coords, c.rid, c.a, depth + 1)?,
            to_basic(coords, c.rid, c.b, depth + 1)?,
            to_basic(coords, c.rid, c.c, depth + 1)?,
        )
    };
    let e3 = unit(sub(b, a));
    let e2 = unit(cross(e3, sub(cc, a)));
    let e1 = cross(e2, e3);
    Ok((a, [e1, e2, e3]))
}

/// Position of the point `x` given in the system `cid` (R: x, y, z; C: r, θ [deg], z;
/// S: r, θ [deg], φ [deg]) in the basic system.
fn to_basic(coords: &[Coord], cid: i64, x: V3, depth: usize) -> Result<V3, String> {
    if cid == 0 {
        return Ok(x);
    }
    let kind = coords.iter().find(|c| c.id == cid).map(|c| c.kind).unwrap_or('R');
    let (o, e) = axes(coords, cid, depth)?;
    let l = match kind {
        'C' => {
            let t = x[1].to_radians();
            [x[0] * t.cos(), x[0] * t.sin(), x[2]]
        }
        'S' => {
            let (t, p) = (x[1].to_radians(), x[2].to_radians());
            [x[0] * t.sin() * p.cos(), x[0] * t.sin() * p.sin(), x[0] * t.cos()]
        }
        _ => x,
    };
    Ok(add(o, add(add(scale(e[0], l[0]), scale(e[1], l[1])), scale(e[2], l[2]))))
}

impl BulkDeck {
    /// Position of the point `x` given in the coordinate system `cid` in the basic system.
    pub fn to_basic(&self, cid: i64, x: V3) -> Result<V3, String> {
        to_basic(&self.coords, cid, x, 0)
    }

    /// Material and section of the property `pid` (CONROD: its own material).
    pub fn material_of(&self, el: &Element) -> Option<PartMaterial> {
        let (mid, prop) = if el.pid == 0 {
            (el.mid, None)
        } else {
            let p = self.properties.iter().find(|p| p.id == el.pid)?;
            (p.mid, Some(p))
        };
        let m = self.materials.iter().find(|m| m.id == mid)?;
        Some(PartMaterial {
            name: format!("MAT1 {}", m.id),
            e: m.e,
            nu: m.nu,
            rho: m.rho,
            alpha: m.alpha,
            thickness: prop.and_then(|p| p.t),
            area: if el.pid == 0 { Some(el.area) } else { prop.and_then(|p| p.area) },
        })
    }

    /// The deck as a part: mesh, material, SPC sets (one per set id and dof string) and loads.
    pub fn to_model(&self) -> Result<DeckModel, String> {
        let mut warnings = self.warnings.clone();
        let elems: Vec<(ElemShape, Vec<i64>)> = self.elements.iter().map(|e| (e.shape, e.nodes.clone())).collect();
        let (mesh, ids) = build_mesh(&self.grids, &elems, &mut warnings)?;
        let mut model = DeckModel { mesh, ids, ..Default::default() };
        let used: Vec<&Element> = self.elements.iter().filter(|e| e.shape == model.mesh.shape).collect();
        model.material = used.first().and_then(|e| self.material_of(e));
        if model.material.is_none() {
            warnings.push("no MAT1 material found for the elements: the part keeps its own material".into());
        }
        let pids: BTreeSet<i64> = used.iter().map(|e| e.pid).collect();
        if pids.len() > 1 {
            warnings.push(format!(
                "{} properties on the part: the material and section of property {} are used",
                pids.len(),
                used[0].pid
            ));
        }
        let index: HashMap<i64, u32> = model.ids.iter().enumerate().map(|(k, id)| (*id, k as u32)).collect();
        let mut groups: Vec<((i64, String, u64), Vec<u32>)> = vec![];
        for s in &self.spcs {
            let key = (s.sid, s.dofs.clone(), s.value.to_bits());
            let nodes: Vec<u32> = s.grids.iter().filter_map(|g| index.get(g).copied()).collect();
            if nodes.len() < s.grids.len() {
                warnings.push(format!("SPC set {}: {} grids are not on the part", s.sid, s.grids.len() - nodes.len()));
            }
            match groups.iter_mut().find(|g| g.0 == key) {
                Some(g) => g.1.extend(nodes),
                None => groups.push((key, nodes)),
            }
        }
        for ((sid, dofs, v), mut nodes) in groups {
            nodes.sort_unstable();
            nodes.dedup();
            model.constraints.push(Constraint {
                name: format!("SPC {sid} ({dofs})"),
                nodes,
                dofs,
                value: f64::from_bits(v),
            });
        }
        for l in &self.loads {
            match index.get(&l.grid) {
                Some(&node) => model.loads.push(NodalLoad {
                    name: format!("{} {}", if l.moment { "MOMENT" } else { "FORCE" }, l.sid),
                    node,
                    force: if l.moment { [0.0; 3] } else { l.v },
                    moment: if l.moment { l.v } else { [0.0; 3] },
                }),
                None => warnings.push(format!("load on grid {} that is not on the part", l.grid)),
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

    /// Cantilever 1 × 0.1 × 0.1 of two CHEXA in small field, free field and large field, with a
    /// clamped root, a tip load and a material with G omitted.
    const DECK: &str = "\
SOL 101
CEND
BEGIN BULK
$ grids: small field
GRID           1       0      0.      0.      0.
GRID           2       0      .5      0.      0.
GRID           3       0     1.0      0.      0.
GRID,4,,0.,.1,0.
GRID,5,,.5,.1,0.
GRID,6,,1.,.1,0.
GRID*                  7               0              0.              .1
*                     0.
GRID*                  8               0              .5              .1
*                     0.
GRID           9       0      1.      .1      .0
GRID          10       0      0.      0.    1.-1
GRID          11       0      .5      0.      .1
GRID          12       0      1.      0.      .1
GRID          13       0      0.      .1      .1
GRID          14       0      .5      .1      .1
GRID          15       0      1.      .1      .1
CHEXA          1      10       1       2       5       4      10      11+
+             14      13
CHEXA,2,10,2,3,6,5,11,12,+
+,15,14
CPENTA         3      10       1       2       3      10      11      12
PSOLID        10     100
MAT1         100  2.1+11              .3  7850.0  1.2-5
SPC1           1  123456       1       4      10      13
SPC1           1  123456       7
FORCE          2       3       0    100.      0.      0.     -1.
FORCE          2       6       0    100.      0.      0.     -1.
ENDDATA
GRID          99       0      9.      9.      9.
";

    #[test]
    fn real_fields() {
        assert_eq!(real("1.-3"), Some(1e-3));
        assert_eq!(real("-2.5+4"), Some(-2.5e4));
        assert_eq!(real("1.0D3"), Some(1e3));
        assert_eq!(real(".5"), Some(0.5));
        assert_eq!(real("7"), Some(7.0));
        assert_eq!(real("2.1E+11"), Some(2.1e11));
        assert_eq!(real(""), None);
        assert_eq!(real("abc"), None);
    }

    #[test]
    fn cantilever_deck() {
        let d = parse(DECK).unwrap();
        assert_eq!(d.grids.len(), 15, "GRID 99 after ENDDATA is not read");
        assert_eq!(d.grids[&7], [0.0, 0.1, 0.0]);
        assert_eq!(d.grids[&10], [0.0, 0.0, 0.1]);
        assert_eq!(d.elements.len(), 2);
        assert_eq!(d.elements[1].nodes, vec![2, 3, 6, 5, 11, 12, 15, 14]);
        assert!(d.warnings.iter().any(|w| w.contains("CPENTA")));
        let m = &d.materials[0];
        assert_eq!(m.e, 2.1e11);
        assert!((m.g - 2.1e11 / 2.6).abs() < 1.0 && m.rho == 7850.0 && m.alpha == 1.2e-5);
        let model = d.to_model().unwrap();
        assert_eq!(model.mesh.shape, ElemShape::Hex8);
        assert_eq!(model.mesh.elems.len(), 2);
        assert_eq!(model.mesh.nodes.len(), 12);
        let mat = model.material.clone().unwrap();
        assert_eq!((mat.e, mat.nu, mat.rho), (2.1e11, 0.3, 7850.0));
        // one SPC set of the four root grids
        assert_eq!(model.constraints.len(), 1);
        assert_eq!(model.constraints[0].nodes.len(), 4);
        assert_eq!(model.constraints[0].dofs, "123456");
        for &n in &model.constraints[0].nodes {
            assert_eq!(model.mesh.nodes[n as usize][0], 0.0);
        }
        assert_eq!(model.total_force(), [0.0, 0.0, -200.0]);
        assert_eq!(model.mesh.nodes[model.node_of(6).unwrap() as usize], [1.0, 0.1, 0.0]);
    }

    #[test]
    fn coordinate_systems_and_quadratic_elements() {
        // system 5: origin (1, 0, 0), x axis along basic y, y axis along basic -x; system 6 is cylindrical
        // in system 5 with the same axes: GRID 1 at r = 2, θ = 90 deg lies at 2·(-x) + (1, 0, 0) = (-1, 0, 0)
        let deck = "\
CORD2R,5,,1.,0.,0.,1.,0.,1.,
,1.,1.,0.
CORD2C,6,5,0.,0.,0.,0.,0.,1.,
,1.,0.,0.
GRID,1,6,2.,90.,0.
GRID,2,5,1.,0.,0.
";
        let d = parse(deck).unwrap();
        let p1 = d.grids[&1];
        let p2 = d.grids[&2];
        assert!((p2[0] - 1.0).abs() < 1e-12 && (p2[1] - 1.0).abs() < 1e-12 && p2[2].abs() < 1e-12, "{p2:?}");
        assert!((p1[0] - (1.0 - 2.0)).abs() < 1e-12 && p1[1].abs() < 1e-12 && p1[2].abs() < 1e-12, "{p1:?}");

        // CHEXA20: G13-G16 (vertical edges) move behind G17-G20 (top edges)
        let mut s = String::new();
        for k in 1..=20 {
            s.push_str(&format!("GRID,{k},,{}.,0.,0.\n", k));
        }
        s.push_str("CHEXA,1,1,1,2,3,4,5,6,+\n+,7,8,9,10,11,12,13,14,+\n+,15,16,17,18,19,20\n");
        let d = parse(&s).unwrap();
        assert_eq!(d.elements[0].shape, ElemShape::Hex20);
        assert_eq!(d.elements[0].nodes, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 17, 18, 19, 20, 13, 14, 15, 16]);
        // shells with PSHELL thickness and SPC1 THRU
        let deck = "\
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
CQUAD4,1,7,1,2,3,4
PSHELL,7,3,0.002
MAT1,3,70.+9,,0.33,2700.
SPC1,9,123,1,THRU,4
";
        let model = parse(deck).unwrap().to_model().unwrap();
        assert_eq!(model.mesh.shape, ElemShape::Quad4);
        let m = model.material.unwrap();
        assert_eq!((m.e, m.thickness), (70e9, Some(0.002)));
        assert_eq!(model.constraints[0].nodes.len(), 4);
    }
}
