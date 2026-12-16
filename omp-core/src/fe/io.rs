//! Mesh file import: triangle surfaces (STL ASCII/binary, Wavefront OBJ) and volume / shell
//! meshes (Gmsh .msh v2 and v4 ASCII, Abaqus .inp, VTK legacy ASCII .vtk, VTK XML ASCII .vtu,
//! TetGen .node/.ele).

use super::geom::V3;
use super::patch::{MIN_PATCH_AREA_FRACTION, PatchOrigin, segment_triangles};
use super::{ElemShape, Mesh};
use std::collections::HashMap;

/// CAD formats read through OpenCASCADE.
pub const CAD_EXT: &[&str] = &["step", "stp", "iges", "igs", "brep", "brp"];

pub fn is_cad(path: &str) -> bool {
    let l = path.to_lowercase();
    CAD_EXT.iter().any(|e| l.ends_with(&format!(".{e}")))
}

/// Triangle surface as read from a file, with the groups of the file and, for a CAD file, the
/// B-rep face of each triangle.
struct RawSurface {
    verts: Vec<V3>,
    tris: Vec<[u32; 3]>,
    /// B-rep face of each triangle (CAD files)
    cad_faces: Option<Vec<u32>>,
    /// group names and the group of each triangle (OBJ `g` / `o`, ASCII STL `solid` blocks)
    groups: Option<(Vec<String>, Vec<u32>)>,
}

fn read_raw(path: &str) -> Result<RawSurface, String> {
    let lower = path.to_lowercase();
    if is_cad(path) {
        // coarse pass for the size, then the final deflection
        let (v0, _) = crate::chrono::cad_load(path, 0.01)?;
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &v0 {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
        let (v, t) = crate::chrono::cad_load(path, (diag * 1e-3).max(1e-6))?;
        let faces = cad_face_ids(&t, v.len());
        return Ok(RawSurface { verts: v, tris: t, cad_faces: Some(faces), groups: None });
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let (v, t, g) = if lower.ends_with(".obj") {
        parse_obj_groups(&String::from_utf8_lossy(&bytes))?
    } else if lower.ends_with(".stl") {
        parse_stl_groups(&bytes)?
    } else {
        return Err(format!(
            "{path}: unsupported surface format (use .stl, .obj, or .step / .iges / .brep with OpenCASCADE)"
        ));
    };
    Ok(RawSurface { verts: v, tris: t, cad_faces: None, groups: Some(g) })
}

/// Reads a triangle surface: STL or OBJ, or a CAD file (STEP / IGES / BREP, triangulated by
/// OpenCASCADE with a chord deflection of 0.1 % of the model size), chosen by extension.
pub fn read_surface(path: &str) -> Result<(Vec<V3>, Vec<[u32; 3]>), String> {
    read_raw(path).map(|r| (r.verts, r.tris))
}

/// A triangle surface with its surface patches (see [`patch`](super::patch)).
pub struct ImportedSurface {
    pub verts: Vec<V3>,
    pub tris: Vec<[u32; 3]>,
    /// patch number of each triangle
    pub patch_of: Vec<u32>,
    pub origin: PatchOrigin,
}

/// [`read_surface`] and the surface patch of each triangle: the B-rep faces of a CAD file; the
/// groups of an OBJ / STL file with at least two of them (named `g` / `o` / `solid` blocks, in file
/// order); otherwise the smooth regions of the surface, cut at edges that turn by more than
/// `crease` degrees ([`segment_triangles`]).
pub fn read_surface_patches(path: &str, crease: f64) -> Result<ImportedSurface, String> {
    let r = read_raw(path)?;
    if let Some(f) = r.cad_faces {
        return Ok(ImportedSurface { verts: r.verts, tris: r.tris, patch_of: f, origin: PatchOrigin::Cad });
    }
    if let Some((names, of)) = r.groups
        && names.len() >= 2
    {
        return Ok(ImportedSurface { verts: r.verts, tris: r.tris, patch_of: of, origin: PatchOrigin::Groups(names) });
    }
    let of = segment_triangles(&r.verts, &r.tris, crease, MIN_PATCH_AREA_FRACTION);
    Ok(ImportedSurface { verts: r.verts, tris: r.tris, patch_of: of, origin: PatchOrigin::Segmented })
}

/// B-rep face of each triangle of a CAD triangulation. The bridge (`omp_cad_load`) triangulates
/// every face on vertices of its own, so the triangles of one face are exactly a connected
/// component of the vertex-sharing graph. Faces are numbered by their first triangle, which is the
/// order OpenCASCADE returns them in (`TopExp_Explorer`) and does not change between imports of the
/// same file or with the chord deflection. (A face whose triangulation falls apart into pieces
/// without shared vertices would count as several.)
pub fn cad_face_ids(tris: &[[u32; 3]], nverts: usize) -> Vec<u32> {
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    }
    let mut parent: Vec<u32> = (0..nverts as u32).collect();
    for t in tris {
        let (a, b, c) = (find(&mut parent, t[0]), find(&mut parent, t[1]), find(&mut parent, t[2]));
        parent[b as usize] = a;
        let c = find(&mut parent, c);
        let a = find(&mut parent, a);
        parent[c as usize] = a;
    }
    let mut label: HashMap<u32, u32> = HashMap::new();
    tris.iter()
        .map(|t| {
            let r = find(&mut parent, t[0]);
            let n = label.len() as u32;
            *label.entry(r).or_insert(n)
        })
        .collect()
}

/// Path of an OBJ version of a surface file (Chrono's mesh bodies read Wavefront OBJ): OBJ
/// files are returned as they are, other formats are converted into the per-user atomic cache.
pub fn surface_as_obj(path: &str) -> Result<String, String> {
    if path.to_lowercase().ends_with(".obj") {
        return Ok(path.to_string());
    }
    let (v, t) = read_surface(path)?;
    crate::geom::eval::write_cached_obj(&v, &t, &[])
}

/// Group names of a surface file and the group of every triangle (indices into the names, in order
/// of first appearance; triangles outside any group form a group with an empty name).
type Groups = (Vec<String>, Vec<u32>);

/// Group of `name` (added on first use).
fn group_index(names: &mut Vec<String>, name: &str) -> u32 {
    match names.iter().position(|n| n == name) {
        Some(i) => i as u32,
        None => {
            names.push(name.to_string());
            (names.len() - 1) as u32
        }
    }
}

/// Keeps the groups that have triangles, numbered in order of first appearance.
fn used_groups(names: Vec<String>, of: Vec<u32>) -> Groups {
    let mut map: HashMap<u32, u32> = HashMap::new();
    let mut out = vec![];
    let of = of
        .iter()
        .map(|g| {
            let n = map.len() as u32;
            let k = *map.entry(*g).or_insert(n);
            if k == n {
                out.push(names[*g as usize].clone());
            }
            k
        })
        .collect();
    (out, of)
}

pub fn parse_obj(text: &str) -> Result<(Vec<V3>, Vec<[u32; 3]>), String> {
    parse_obj_groups(text).map(|(v, t, _)| (v, t))
}

/// [`parse_obj`] with the groups (`g` and `o` lines) of the faces.
pub fn parse_obj_groups(text: &str) -> Result<(Vec<V3>, Vec<[u32; 3]>, Groups), String> {
    let mut v = vec![];
    let mut t = vec![];
    let mut names: Vec<String> = vec![];
    let mut of: Vec<u32> = vec![];
    let mut cur: Option<u32> = None;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => {
                let c: Vec<f64> = it.take(3).filter_map(|s| s.parse().ok()).collect();
                if c.len() == 3 {
                    v.push([c[0], c[1], c[2]]);
                }
            }
            Some("g") | Some("o") => {
                let name = it.collect::<Vec<_>>().join(" ");
                cur = Some(group_index(&mut names, &name));
            }
            Some("f") => {
                let idx: Vec<i64> =
                    it.filter_map(|s| s.split('/').next().and_then(|x| x.parse::<i64>().ok())).collect();
                let n = v.len() as i64;
                let idx: Vec<u32> = idx.iter().map(|&i| if i < 0 { (n + i) as u32 } else { (i - 1) as u32 }).collect();
                for k in 1..idx.len().saturating_sub(1) {
                    t.push([idx[0], idx[k], idx[k + 1]]);
                    let g = match cur {
                        Some(g) => g,
                        None => {
                            let g = group_index(&mut names, "");
                            cur = Some(g);
                            g
                        }
                    };
                    of.push(g);
                }
            }
            _ => {}
        }
    }
    if t.is_empty() {
        return Err("OBJ file has no faces".into());
    }
    let (names, of) = used_groups(names, of);
    Ok((v, t, (names, of)))
}

pub fn parse_stl(bytes: &[u8]) -> Result<(Vec<V3>, Vec<[u32; 3]>), String> {
    parse_stl_groups(bytes).map(|(v, t, _)| (v, t))
}

/// [`parse_stl`] with the `solid` blocks of an ASCII file as groups (a binary file is one group).
pub fn parse_stl_groups(bytes: &[u8]) -> Result<(Vec<V3>, Vec<[u32; 3]>, Groups), String> {
    let mut map: HashMap<[i64; 3], u32> = HashMap::new();
    let mut v: Vec<V3> = vec![];
    let mut t = vec![];
    let mut names: Vec<String> = vec![String::new()];
    let mut of: Vec<u32> = vec![];
    let mut push = |p: V3, v: &mut Vec<V3>| -> u32 {
        let key = [(p[0] * 1e9).round() as i64, (p[1] * 1e9).round() as i64, (p[2] * 1e9).round() as i64];
        *map.entry(key).or_insert_with(|| {
            v.push(p);
            (v.len() - 1) as u32
        })
    };
    let is_ascii =
        bytes.starts_with(b"solid") && String::from_utf8_lossy(&bytes[..bytes.len().min(1000)]).contains("facet");
    if is_ascii {
        let text = String::from_utf8_lossy(bytes);
        let mut cur: Vec<u32> = vec![];
        let mut group = 0u32;
        for line in text.lines() {
            let mut it = line.split_whitespace();
            match it.next() {
                Some("solid") => group = group_index(&mut names, &it.collect::<Vec<_>>().join(" ")),
                Some("vertex") => {
                    let c: Vec<f64> = it.take(3).filter_map(|s| s.parse().ok()).collect();
                    if c.len() == 3 {
                        cur.push(push([c[0], c[1], c[2]], &mut v));
                    }
                    if cur.len() == 3 {
                        t.push([cur[0], cur[1], cur[2]]);
                        of.push(group);
                        cur.clear();
                    }
                }
                _ => {}
            }
        }
    } else {
        if bytes.len() < 84 {
            return Err("STL file too short".into());
        }
        let n = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if bytes.len() < 84 + n * 50 {
            return Err("truncated binary STL".into());
        }
        let f = |o: usize| f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) as f64;
        for i in 0..n {
            let o = 84 + i * 50 + 12;
            let mut tri = [0u32; 3];
            for k in 0..3 {
                let q = o + k * 12;
                tri[k] = push([f(q), f(q + 4), f(q + 8)], &mut v);
            }
            t.push(tri);
            of.push(0);
        }
    }
    if t.is_empty() {
        return Err("STL file has no triangles".into());
    }
    let (names, of) = used_groups(names, of);
    Ok((v, t, (names, of)))
}

/// Reads a CSV / text file of points (x, y, z per row).
pub fn read_points(path: &str) -> Result<Vec<V3>, String> {
    let (_, rows) = crate::model::read_table(path)?;
    let pts: Vec<V3> =
        rows.iter().filter(|r| r.len() >= 2).map(|r| [r[0], r[1], r.get(2).copied().unwrap_or(0.0)]).collect();
    if pts.len() < 2 {
        return Err(format!("{path}: need at least two points"));
    }
    Ok(pts)
}

/// Reads a volume (or shell) mesh. Supported: Gmsh .msh (v2 / v4 ASCII), Abaqus .inp,
/// VTK legacy ASCII (.vtk UNSTRUCTURED_GRID), VTK XML ASCII (.vtu UnstructuredGrid), and
/// TetGen (.node + .ele, given either file). The element type with the highest dimension
/// present is kept.
pub fn read_volume_mesh(path: &str) -> Result<Mesh, String> {
    let lower = path.to_lowercase();
    let mesh = if lower.ends_with(".msh") {
        parse_gmsh(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)?
    } else if lower.ends_with(".inp") {
        // the deck reader numbers the nodes in order of first use, as the node sets of
        // `fe::deck::DeckModel` (supports, loads) refer to them; the plain reader is the fallback
        match super::deck::read(path) {
            Ok(d) => d.mesh,
            Err(_) => parse_inp(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)?,
        }
    } else if lower.ends_with(".vtk") {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let head = String::from_utf8_lossy(&bytes[..bytes.len().min(512)]);
        if head.lines().take(6).any(|l| l.trim().eq_ignore_ascii_case("BINARY")) {
            return Err(format!("{path}: binary legacy VTK is not supported; export as ASCII .vtk or ASCII .vtu"));
        }
        let text = String::from_utf8(bytes)
            .map_err(|e| format!("{path}: invalid UTF-8 (binary VTK is not supported): {e}"))?;
        parse_vtk(&text)?
    } else if lower.ends_with(".vtu") {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let text = match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => {
                let head = String::from_utf8_lossy(&e.as_bytes()[..e.as_bytes().len().min(1024)]).to_lowercase();
                if head.contains("appended") || head.contains("binary") {
                    return Err(format!("{path}: binary/appended .vtu is not supported; export as ASCII .vtu"));
                }
                return Err(format!("{path}: invalid UTF-8: {e}"));
            }
        };
        parse_vtu(&text)?
    } else if lower.ends_with(".node") || lower.ends_with(".ele") {
        let base = path.trim_end_matches(".node").trim_end_matches(".ele");
        parse_tetgen(
            &std::fs::read_to_string(format!("{base}.node")).map_err(|e| format!("{base}.node: {e}"))?,
            &std::fs::read_to_string(format!("{base}.ele")).map_err(|e| format!("{base}.ele: {e}"))?,
        )?
    } else if super::deck::is_nastran(&lower) {
        super::nastran::read_mesh(path)?
    } else {
        return Err(format!(
            "{path}: unsupported volume mesh format (use Gmsh .msh, Abaqus .inp, Nastran .bdf/.nas/.dat, VTK .vtk/.vtu, or TetGen .node/.ele)"
        ));
    };
    Ok(mesh)
}

fn finish(nodes: Vec<V3>, elems: Vec<(ElemShape, Vec<u32>)>) -> Result<Mesh, String> {
    let best = [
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
    ]
    .into_iter()
    .max_by_key(|s| {
        (s.dim() * 1000 + elems.iter().filter(|e| e.0 == *s).count().min(999))
            * elems.iter().any(|e| e.0 == *s) as usize
    })
    .unwrap();
    let el: Vec<Vec<u32>> = elems.into_iter().filter(|e| e.0 == best).map(|e| e.1).collect();
    if el.is_empty() {
        return Err("no supported elements in the mesh file".into());
    }
    let mut m = Mesh { nodes, elems: el, shape: best, ..Default::default() };
    m.compact();
    m.finalize();
    Ok(m)
}

fn parse_gmsh(text: &str) -> Result<Mesh, String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0;
    let mut version = 2.2;
    let mut id_map: HashMap<i64, u32> = HashMap::new();
    let mut nodes: Vec<V3> = vec![];
    let mut elems: Vec<(ElemShape, Vec<u32>)> = vec![];
    // gmsh type -> shape and node reordering into Chrono's conventions
    let shape_of = |t: i64| -> Option<ElemShape> {
        Some(match t {
            1 => ElemShape::Seg2,
            8 => ElemShape::Seg3,
            2 => ElemShape::Tri3,
            9 => ElemShape::Tri6,
            3 => ElemShape::Quad4,
            16 => ElemShape::Quad8,
            4 => ElemShape::Tet4,
            11 => ElemShape::Tet10,
            5 => ElemShape::Hex8,
            17 => ElemShape::Hex20,
            _ => return None,
        })
    };
    // gmsh tet10 edge order: 01 12 20 03 23 13  -> chrono: 01 12 20 03 13 23
    // gmsh hex20 edges: 01 03 04 12 15 23 26 37 45 47 56 67 -> chrono: 01 12 23 30 45 56 67 74 04 15 26 37
    let reorder = |s: ElemShape, v: Vec<u32>| -> Vec<u32> {
        match s {
            ElemShape::Tet10 => vec![v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[9], v[8]],
            ElemShape::Hex20 => vec![
                v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[11], v[13], v[9], v[16], v[18], v[19], v[17],
                v[10], v[12], v[14], v[15],
            ],
            _ => v,
        }
    };
    while i < lines.len() {
        match lines[i].trim() {
            "$MeshFormat" => {
                version = lines
                    .get(i + 1)
                    .and_then(|l| l.split_whitespace().next())
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(2.2);
                i += 2;
            }
            "$Nodes" => {
                if version < 4.0 {
                    let n: usize = lines[i + 1].trim().parse().map_err(|_| "bad $Nodes")?;
                    for k in 0..n {
                        let f: Vec<f64> = lines[i + 2 + k].split_whitespace().filter_map(|s| s.parse().ok()).collect();
                        id_map.insert(f[0] as i64, nodes.len() as u32);
                        nodes.push([f[1], f[2], f[3]]);
                    }
                    i += 2 + n;
                } else {
                    let h: Vec<usize> = lines[i + 1].split_whitespace().filter_map(|s| s.parse().ok()).collect();
                    let nblocks = h[0];
                    let mut j = i + 2;
                    for _ in 0..nblocks {
                        let b: Vec<i64> = lines[j].split_whitespace().filter_map(|s| s.parse().ok()).collect();
                        let n = b[3] as usize;
                        let tags: Vec<i64> = (0..n).map(|k| lines[j + 1 + k].trim().parse().unwrap_or(0)).collect();
                        for k in 0..n {
                            let f: Vec<f64> =
                                lines[j + 1 + n + k].split_whitespace().filter_map(|s| s.parse().ok()).collect();
                            id_map.insert(tags[k], nodes.len() as u32);
                            nodes.push([f[0], f[1], f[2]]);
                        }
                        j += 1 + 2 * n;
                    }
                    i = j;
                }
            }
            "$Elements" => {
                if version < 4.0 {
                    let n: usize = lines[i + 1].trim().parse().map_err(|_| "bad $Elements")?;
                    for k in 0..n {
                        let f: Vec<i64> = lines[i + 2 + k].split_whitespace().filter_map(|s| s.parse().ok()).collect();
                        if let Some(s) = shape_of(f[1]) {
                            let ntags = f[2] as usize;
                            let v: Vec<u32> = f[3 + ntags..].iter().map(|t| *id_map.get(t).unwrap_or(&0)).collect();
                            elems.push((s, reorder(s, v)));
                        }
                    }
                    i += 2 + n;
                } else {
                    let h: Vec<usize> = lines[i + 1].split_whitespace().filter_map(|s| s.parse().ok()).collect();
                    let mut j = i + 2;
                    for _ in 0..h[0] {
                        let b: Vec<i64> = lines[j].split_whitespace().filter_map(|s| s.parse().ok()).collect();
                        let n = b[3] as usize;
                        let s = shape_of(b[2]);
                        for k in 0..n {
                            if let Some(s) = s {
                                let f: Vec<i64> =
                                    lines[j + 1 + k].split_whitespace().filter_map(|x| x.parse().ok()).collect();
                                let v: Vec<u32> = f[1..].iter().map(|t| *id_map.get(t).unwrap_or(&0)).collect();
                                elems.push((s, reorder(s, v)));
                            }
                        }
                        j += 1 + n;
                    }
                    i = j;
                }
            }
            _ => i += 1,
        }
    }
    finish(nodes, elems)
}

fn parse_inp(text: &str) -> Result<Mesh, String> {
    let mut nodes = vec![];
    let mut id_map: HashMap<i64, u32> = HashMap::new();
    let mut elems: Vec<(ElemShape, Vec<u32>)> = vec![];
    let mut mode = 0; // 1 nodes, 2 elements
    let mut shape = None;
    let mut pending: Vec<i64> = vec![];
    for line in text.lines() {
        let l = line.trim();
        if l.starts_with("**") || l.is_empty() {
            continue;
        }
        if l.starts_with('*') {
            let up = l.to_uppercase();
            if up.starts_with("*NODE") && !up.starts_with("*NODE OUTPUT") {
                mode = 1;
            } else if up.starts_with("*ELEMENT") && !up.starts_with("*ELEMENT OUTPUT") {
                mode = 2;
                let ty = up
                    .split("TYPE=")
                    .nth(1)
                    .map(|s| s.split(',').next().unwrap_or("").trim().to_string())
                    .unwrap_or_default();
                shape = match ty.as_str() {
                    t if t.starts_with("C3D4") => Some(ElemShape::Tet4),
                    t if t.starts_with("C3D10") => Some(ElemShape::Tet10),
                    t if t.starts_with("C3D8") => Some(ElemShape::Hex8),
                    t if t.starts_with("C3D20") => Some(ElemShape::Hex20),
                    t if t.starts_with("S4") => Some(ElemShape::Quad4),
                    t if t.starts_with("S8") => Some(ElemShape::Quad8),
                    t if t.starts_with("S3") || t.starts_with("STRI3") => Some(ElemShape::Tri3),
                    t if t.starts_with("STRI6") || t.starts_with("S6") => Some(ElemShape::Tri6),
                    t if t.starts_with("B31") || t.starts_with("T3D2") => Some(ElemShape::Seg2),
                    t if t.starts_with("B32") || t.starts_with("T3D3") => Some(ElemShape::Seg3),
                    _ => None,
                };
            } else {
                mode = 0;
            }
            continue;
        }
        let f: Vec<&str> = l.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
        match mode {
            1 => {
                let v: Vec<f64> = f.iter().filter_map(|s| s.parse().ok()).collect();
                if v.len() >= 4 {
                    id_map.insert(v[0] as i64, nodes.len() as u32);
                    nodes.push([v[1], v[2], v[3]]);
                }
            }
            2 => {
                if let Some(s) = shape {
                    pending.extend(f.iter().filter_map(|x| x.parse::<i64>().ok()));
                    if pending.len() > s.n_nodes() {
                        let v: Vec<u32> =
                            pending[1..=s.n_nodes()].iter().map(|t| *id_map.get(t).unwrap_or(&0)).collect();
                        // Abaqus C3D10 edges: 01 12 20 03 13 23 (same as Chrono); C3D20: 01 12 23 30 45 56 67 74 04 15 26 37 (same)
                        elems.push((s, v));
                        pending.clear();
                    }
                }
            }
            _ => {}
        }
    }
    finish(nodes, elems)
}

fn parse_tetgen(node: &str, ele: &str) -> Result<Mesh, String> {
    let mut id_map: HashMap<i64, u32> = HashMap::new();
    let mut nodes = vec![];
    for (k, l) in node.lines().filter(|l| !l.trim().starts_with('#') && !l.trim().is_empty()).enumerate() {
        let f: Vec<f64> = l.split_whitespace().filter_map(|s| s.parse().ok()).collect();
        if k == 0 || f.len() < 4 {
            continue;
        }
        id_map.insert(f[0] as i64, nodes.len() as u32);
        nodes.push([f[1], f[2], f[3]]);
    }
    let mut elems = vec![];
    for (k, l) in ele.lines().filter(|l| !l.trim().starts_with('#') && !l.trim().is_empty()).enumerate() {
        let f: Vec<i64> = l.split_whitespace().filter_map(|s| s.parse().ok()).collect();
        if k == 0 || f.len() < 5 {
            continue;
        }
        // second-order TetGen meshes (-o2) are read as linear tetrahedra (corner nodes only)
        elems.push((ElemShape::Tet4, f[1..5].iter().map(|t| *id_map.get(t).unwrap_or(&0)).collect()));
    }
    finish(nodes, elems)
}

/// Maps a VTK cell type code to an OMP element shape. VTK's node ordering for all listed
/// linear and quadratic cell types matches Chrono / OMP's [`ElemShape`] conventions directly.
fn vtk_shape(cell_type: u32) -> Option<ElemShape> {
    Some(match cell_type {
        3 => ElemShape::Seg2,
        21 => ElemShape::Seg3,
        5 => ElemShape::Tri3,
        22 => ElemShape::Tri6,
        9 => ElemShape::Quad4,
        23 => ElemShape::Quad8,
        10 => ElemShape::Tet4,
        24 => ElemShape::Tet10,
        12 => ElemShape::Hex8,
        25 => ElemShape::Hex20,
        _ => return None,
    })
}

/// Parses a legacy ASCII VTK `UNSTRUCTURED_GRID` (`.vtk`) file (both VTK 4.2 `CELLS` count-prefixed
/// rows and VTK 5.1 `OFFSETS`/`CONNECTIVITY` sub-blocks).
pub fn parse_vtk(text: &str) -> Result<Mesh, String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    // Consume the legacy header (comment, title, ASCII/BINARY) line-by-line so arbitrary words in
    // the title line never collide with VTK section keywords.
    let mut body_start: Option<usize> = None;
    let mut saw_header_comment = false;
    let mut title_skipped = false;
    let mut offset = 0usize;
    for raw_line in text.split_inclusive('\n') {
        let trimmed = raw_line.trim();
        offset += raw_line.len();
        if !saw_header_comment && trimmed.is_empty() {
            continue;
        }
        if !saw_header_comment && trimmed.starts_with('#') {
            saw_header_comment = true;
            continue;
        }
        if saw_header_comment && !title_skipped {
            title_skipped = true;
            continue;
        }
        if trimmed.eq_ignore_ascii_case("ASCII") {
            body_start = Some(offset);
            break;
        }
        if trimmed.eq_ignore_ascii_case("BINARY") {
            return Err("binary legacy VTK is not supported; export as ASCII .vtk or ASCII .vtu".into());
        }
        if !saw_header_comment && !trimmed.is_empty() {
            // Header without leading `# vtk` comment: treat first non-empty line as title.
            saw_header_comment = true;
            title_skipped = true;
        }
    }
    let rest = match body_start {
        Some(start) => &text[start..],
        None => return Err("VTK: missing ASCII header declaration".into()),
    };

    let tokens: Vec<&str> = rest.split_whitespace().collect();
    let mut pos = 0usize;
    fn next_tok<'a>(tokens: &[&'a str], pos: &mut usize, ctx: &str) -> Result<&'a str, String> {
        let t = tokens.get(*pos).copied().ok_or_else(|| format!("VTK: unexpected end of file while reading {ctx}"))?;
        *pos += 1;
        Ok(t)
    }
    fn parse_tok<T: std::str::FromStr>(tokens: &[&str], pos: &mut usize, ctx: &str) -> Result<T, String> {
        let t = tokens.get(*pos).copied().ok_or_else(|| format!("VTK: unexpected end of file while reading {ctx}"))?;
        *pos += 1;
        t.parse::<T>().map_err(|_| format!("VTK: invalid token '{t}' while reading {ctx}"))
    }

    let mut dataset_ok = false;
    let mut nodes: Vec<V3> = Vec::new();
    let mut raw_cells: Vec<Vec<u32>> = Vec::new();
    let mut cell_types: Vec<u32> = Vec::new();
    let mut seen_cells = false;
    let mut seen_types = false;

    while pos < tokens.len() {
        let tok = tokens[pos];
        pos += 1;
        if tok.eq_ignore_ascii_case("DATASET") {
            let kind = next_tok(&tokens, &mut pos, "DATASET type")?;
            if !kind.eq_ignore_ascii_case("UNSTRUCTURED_GRID") {
                return Err(format!("VTK: unsupported DATASET '{kind}' (only UNSTRUCTURED_GRID is supported)"));
            }
            dataset_ok = true;
        } else if tok.eq_ignore_ascii_case("POINTS") {
            let n: usize = parse_tok(&tokens, &mut pos, "POINTS count")?;
            let _dtype = next_tok(&tokens, &mut pos, "POINTS data type")?;
            nodes.clear();
            nodes.reserve(n);
            for k in 0..n {
                let x: f64 = parse_tok(&tokens, &mut pos, &format!("point {k} x"))?;
                let y: f64 = parse_tok(&tokens, &mut pos, &format!("point {k} y"))?;
                let z: f64 = parse_tok(&tokens, &mut pos, &format!("point {k} z"))?;
                nodes.push([x, y, z]);
            }
        } else if tok.eq_ignore_ascii_case("CELLS") {
            let a: usize = parse_tok(&tokens, &mut pos, "CELLS count")?;
            let b: usize = parse_tok(&tokens, &mut pos, "CELLS size")?;
            raw_cells.clear();
            if tokens.get(pos).is_some_and(|t| t.eq_ignore_ascii_case("OFFSETS")) {
                // VTK 5.1 legacy format: CELLS n_offsets n_conn / OFFSETS <type> ... / CONNECTIVITY <type> ...
                pos += 1;
                let _off_ty = next_tok(&tokens, &mut pos, "CELLS OFFSETS type")?;
                let mut offsets = Vec::with_capacity(a);
                for k in 0..a {
                    offsets.push(parse_tok::<usize>(&tokens, &mut pos, &format!("CELLS offset {k}"))?);
                }
                let conn_kw = next_tok(&tokens, &mut pos, "CELLS CONNECTIVITY keyword")?;
                if !conn_kw.eq_ignore_ascii_case("CONNECTIVITY") {
                    return Err(format!("VTK: expected CONNECTIVITY after OFFSETS, found '{conn_kw}'"));
                }
                let _conn_ty = next_tok(&tokens, &mut pos, "CELLS CONNECTIVITY type")?;
                let mut conn = Vec::with_capacity(b);
                for k in 0..b {
                    conn.push(parse_tok::<u32>(&tokens, &mut pos, &format!("CELLS connectivity {k}"))?);
                }
                for (ci, w) in offsets.windows(2).enumerate() {
                    if w[0] > w[1] || w[1] > conn.len() {
                        return Err(format!(
                            "VTK: invalid OFFSETS range {}..{} at cell {ci} (connectivity len {})",
                            w[0],
                            w[1],
                            conn.len()
                        ));
                    }
                    raw_cells.push(conn[w[0]..w[1]].to_vec());
                }
            } else {
                // Standard VTK 4.2 legacy format: a cells, each prefixed by its vertex count k
                raw_cells.reserve(a);
                for ci in 0..a {
                    let k: usize = parse_tok(&tokens, &mut pos, &format!("cell {ci} node count"))?;
                    let mut cell = Vec::with_capacity(k);
                    for j in 0..k {
                        cell.push(parse_tok::<u32>(&tokens, &mut pos, &format!("cell {ci} node {j}"))?);
                    }
                    raw_cells.push(cell);
                }
            }
            seen_cells = true;
        } else if tok.eq_ignore_ascii_case("CELL_TYPES") {
            let n: usize = parse_tok(&tokens, &mut pos, "CELL_TYPES count")?;
            cell_types.clear();
            cell_types.reserve(n);
            for ci in 0..n {
                cell_types.push(parse_tok::<u32>(&tokens, &mut pos, &format!("cell type {ci}"))?);
            }
            seen_types = true;
        } else if tok.eq_ignore_ascii_case("POINT_DATA") || tok.eq_ignore_ascii_case("CELL_DATA") {
            // Geometry and topology always precede data attributes in legacy VTK.
            break;
        }
    }

    if !dataset_ok {
        return Err("VTK: missing 'DATASET UNSTRUCTURED_GRID' declaration".into());
    }
    if nodes.is_empty() {
        return Err("VTK: mesh has no POINTS".into());
    }
    if !seen_cells || !seen_types {
        return Err("VTK: missing CELLS or CELL_TYPES section".into());
    }
    if raw_cells.len() != cell_types.len() {
        return Err(format!(
            "VTK: CELLS count ({}) does not match CELL_TYPES count ({})",
            raw_cells.len(),
            cell_types.len()
        ));
    }

    let mut elems: Vec<(ElemShape, Vec<u32>)> = Vec::with_capacity(raw_cells.len());
    for (ci, (cell, &ty)) in raw_cells.into_iter().zip(&cell_types).enumerate() {
        let Some(shape) = vtk_shape(ty) else { continue };
        if cell.len() != shape.n_nodes() {
            return Err(format!("VTK: cell {ci} (type {ty}) has {} nodes, expected {}", cell.len(), shape.n_nodes()));
        }
        if let Some(&bad) = cell.iter().find(|&&idx| (idx as usize) >= nodes.len()) {
            return Err(format!("VTK: cell {ci} references out-of-range point {bad} (n_points = {})", nodes.len()));
        }
        elems.push((shape, cell));
    }
    finish(nodes, elems)
}

/// Removes `<!-- ... -->` comments from an XML document.
fn strip_xml_comments(xml: &str) -> String {
    let mut out = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(start) = rest.find("<!--") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 4..];
        match after.find("-->") {
            Some(end) => rest = &after[end + 3..],
            None => return out,
        }
    }
    out.push_str(rest);
    out
}

/// Parses `key="value"` or `key='value'` attributes from the interior of an XML opening tag
/// (after the tag name).
fn parse_xml_attrs(s: &str) -> Vec<(String, String)> {
    let mut attrs = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
            i += 1;
        }
        let k_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'/'
            && bytes[i] != b'>'
        {
            i += 1;
        }
        if i == k_start {
            break;
        }
        let key = s[k_start..i].to_string();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let quote = bytes[i];
        if quote == b'"' || quote == b'\'' {
            i += 1;
            let v_start = i;
            while i < bytes.len() && bytes[i] != quote {
                i += 1;
            }
            let val = s[v_start..i].to_string();
            if i < bytes.len() {
                i += 1;
            }
            attrs.push((key, val));
        } else {
            let v_start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'/' && bytes[i] != b'>' {
                i += 1;
            }
            attrs.push((key, s[v_start..i].to_string()));
        }
    }
    attrs
}

fn xml_attr_ci<'a>(attrs: &'a [(String, String)], name: &str) -> Option<&'a str> {
    attrs.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
}

/// Finds the end index (`>`) of an XML tag starting at `<` (`start`), ignoring `>` inside quotes.
fn find_tag_end(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = start + 1;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'>' {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Extracts all top-level `<tag ...>...</tag>` (or self-closing `<tag .../>`) blocks matching `tag`
/// (case-insensitive) inside `xml`, returning `(attributes, inner_body)` pairs.
fn find_xml_blocks<'a>(xml: &'a str, tag: &str) -> Result<Vec<(Vec<(String, String)>, &'a str)>, String> {
    let bytes = xml.as_bytes();
    let tag_len = tag.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let Some(rel) = xml[i..].find('<') else { break };
        let open = i + rel;
        let Some(end) = find_tag_end(xml, open) else {
            return Err(format!("VTU: unclosed XML tag near offset {open}"));
        };
        let inside = &xml[open + 1..end];
        let trimmed = inside.trim_start();
        if trimmed.len() >= tag_len
            && trimmed[..tag_len].eq_ignore_ascii_case(tag)
            && trimmed.as_bytes().get(tag_len).is_none_or(|b| b.is_ascii_whitespace() || *b == b'/')
        {
            let self_closing = inside.trim_end().ends_with('/');
            let attr_slice = inside.trim_start()[tag_len..].trim_end().trim_end_matches('/');
            let attrs = parse_xml_attrs(attr_slice);
            if self_closing {
                out.push((attrs, ""));
                i = end + 1;
                continue;
            }
            // Scan forward for the matching `</tag>` while tracking nested `<tag>` elements.
            let body_start = end + 1;
            let mut depth = 1usize;
            let mut j = body_start;
            let mut close_start = None;
            while j < bytes.len() {
                let Some(r2) = xml[j..].find('<') else { break };
                let t_open = j + r2;
                let Some(t_end) = find_tag_end(xml, t_open) else {
                    return Err(format!("VTU: unclosed XML tag inside <{tag}>"));
                };
                let t_in = xml[t_open + 1..t_end].trim();
                if let Some(after_slash) = t_in.strip_prefix('/') {
                    let cname = after_slash.trim();
                    if cname.eq_ignore_ascii_case(tag) {
                        depth -= 1;
                        if depth == 0 {
                            close_start = Some((t_open, t_end + 1));
                            break;
                        }
                    }
                } else if !t_in.starts_with('?') && !t_in.starts_with('!') && !t_in.ends_with('/') {
                    if t_in.len() >= tag_len
                        && t_in[..tag_len].eq_ignore_ascii_case(tag)
                        && t_in.as_bytes().get(tag_len).is_none_or(|b| b.is_ascii_whitespace())
                    {
                        depth += 1;
                    }
                }
                j = t_end + 1;
            }
            let Some((c_start, next_i)) = close_start else {
                return Err(format!("VTU: missing closing </{tag}> tag"));
            };
            out.push((attrs, &xml[body_start..c_start]));
            i = next_i;
        } else {
            i = end + 1;
        }
    }
    Ok(out)
}

/// Parses a VTK XML ASCII `UnstructuredGrid` (`.vtu`) file, including files exported by OMP.
pub fn parse_vtu(text: &str) -> Result<Mesh, String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let clean = strip_xml_comments(text);

    let vtk_files = find_xml_blocks(&clean, "VTKFile")?;
    if let Some((attrs, _)) = vtk_files.first()
        && let Some(ty) = xml_attr_ci(attrs, "type")
        && !ty.eq_ignore_ascii_case("UnstructuredGrid")
    {
        return Err(format!("VTU: unsupported VTKFile type='{ty}' (expected 'UnstructuredGrid')"));
    }

    let grids = find_xml_blocks(&clean, "UnstructuredGrid")?;
    if grids.is_empty() {
        return Err("VTU: missing <UnstructuredGrid> element".into());
    }

    let mut nodes: Vec<V3> = Vec::new();
    let mut elems: Vec<(ElemShape, Vec<u32>)> = Vec::new();
    let mut total_pieces = 0usize;

    for (_, grid_body) in grids {
        let pieces = find_xml_blocks(grid_body, "Piece")?;
        for (piece_attrs, piece_body) in pieces {
            total_pieces += 1;
            let expected_pts: Option<usize> = xml_attr_ci(&piece_attrs, "NumberOfPoints").and_then(|s| s.parse().ok());
            let expected_cells: Option<usize> = xml_attr_ci(&piece_attrs, "NumberOfCells").and_then(|s| s.parse().ok());

            let points_blocks = find_xml_blocks(piece_body, "Points")?;
            let (_, points_body) = points_blocks.first().ok_or("VTU: Piece missing <Points> section")?;
            let pts_arrays = find_xml_blocks(points_body, "DataArray")?;
            let (pts_attrs, pts_text) = pts_arrays.first().ok_or("VTU: <Points> missing <DataArray>")?;
            if let Some(fmt) = xml_attr_ci(pts_attrs, "format")
                && !fmt.eq_ignore_ascii_case("ascii")
            {
                return Err(format!("VTU: unsupported Points format '{fmt}' (only ASCII is supported)"));
            }
            if let Some(nc) = xml_attr_ci(pts_attrs, "NumberOfComponents")
                && nc.trim() != "3"
            {
                return Err(format!("VTU: Points NumberOfComponents='{nc}' (expected 3)"));
            }
            let coords: Vec<f64> = pts_text
                .split_whitespace()
                .enumerate()
                .map(|(k, s)| {
                    s.parse::<f64>().map_err(|_| format!("VTU: invalid Points coordinate '{s}' at index {k}"))
                })
                .collect::<Result<_, _>>()?;
            if coords.len() % 3 != 0 {
                return Err(format!("VTU: Points coordinate count ({}) is not a multiple of 3", coords.len()));
            }
            let piece_n_pts = coords.len() / 3;
            if let Some(ep) = expected_pts
                && ep != piece_n_pts
            {
                return Err(format!("VTU: Piece declares NumberOfPoints={ep}, but found {piece_n_pts}"));
            }
            let node_base = nodes.len() as u32;
            nodes.reserve(piece_n_pts);
            for chunk in coords.chunks_exact(3) {
                nodes.push([chunk[0], chunk[1], chunk[2]]);
            }

            let cells_blocks = find_xml_blocks(piece_body, "Cells")?;
            let (_, cells_body) = cells_blocks.first().ok_or("VTU: Piece missing <Cells> section")?;
            let cell_arrays = find_xml_blocks(cells_body, "DataArray")?;

            let mut connectivity: Option<Vec<u32>> = None;
            let mut offsets: Option<Vec<usize>> = None;
            let mut types: Option<Vec<u32>> = None;

            for (arr_attrs, arr_text) in cell_arrays {
                let Some(name) = xml_attr_ci(&arr_attrs, "Name") else { continue };
                let check_ascii = || -> Result<(), String> {
                    if let Some(fmt) = xml_attr_ci(&arr_attrs, "format")
                        && !fmt.eq_ignore_ascii_case("ascii")
                    {
                        return Err(format!(
                            "VTU: unsupported Cells '{name}' format '{fmt}' (only ASCII is supported)"
                        ));
                    }
                    Ok(())
                };
                if name.eq_ignore_ascii_case("connectivity") {
                    check_ascii()?;
                    let v: Vec<u32> = arr_text
                        .split_whitespace()
                        .enumerate()
                        .map(|(k, s)| {
                            s.parse::<u32>().map_err(|_| format!("VTU: invalid connectivity '{s}' at index {k}"))
                        })
                        .collect::<Result<_, _>>()?;
                    connectivity = Some(v);
                } else if name.eq_ignore_ascii_case("offsets") {
                    check_ascii()?;
                    let v: Vec<usize> = arr_text
                        .split_whitespace()
                        .enumerate()
                        .map(|(k, s)| s.parse::<usize>().map_err(|_| format!("VTU: invalid offset '{s}' at index {k}")))
                        .collect::<Result<_, _>>()?;
                    offsets = Some(v);
                } else if name.eq_ignore_ascii_case("types") {
                    check_ascii()?;
                    let v: Vec<u32> = arr_text
                        .split_whitespace()
                        .enumerate()
                        .map(|(k, s)| {
                            s.parse::<u32>().map_err(|_| format!("VTU: invalid cell type '{s}' at index {k}"))
                        })
                        .collect::<Result<_, _>>()?;
                    types = Some(v);
                }
            }

            let connectivity = connectivity.ok_or("VTU: <Cells> missing 'connectivity' DataArray")?;
            let offsets = offsets.ok_or("VTU: <Cells> missing 'offsets' DataArray")?;
            let types = types.ok_or("VTU: <Cells> missing 'types' DataArray")?;
            if offsets.len() != types.len() {
                return Err(format!("VTU: offsets length ({}) != types length ({})", offsets.len(), types.len()));
            }
            if let Some(ec) = expected_cells
                && ec != types.len()
            {
                return Err(format!("VTU: Piece declares NumberOfCells={ec}, but found {}", types.len()));
            }

            let mut prev = 0usize;
            for (ci, (&end, &ty)) in offsets.iter().zip(&types).enumerate() {
                if end < prev || end > connectivity.len() {
                    return Err(format!(
                        "VTU: invalid offset {end} at cell {ci} (prev={prev}, connectivity len={})",
                        connectivity.len()
                    ));
                }
                let slice = &connectivity[prev..end];
                prev = end;
                let Some(shape) = vtk_shape(ty) else { continue };
                if slice.len() != shape.n_nodes() {
                    return Err(format!(
                        "VTU: cell {ci} (type {ty}) has {} nodes, expected {}",
                        slice.len(),
                        shape.n_nodes()
                    ));
                }
                if let Some(&bad) = slice.iter().find(|&&idx| (idx as usize) >= piece_n_pts) {
                    return Err(format!(
                        "VTU: cell {ci} references out-of-range point {bad} (piece n_points = {piece_n_pts})"
                    ));
                }
                elems.push((shape, slice.iter().map(|&idx| idx + node_base).collect()));
            }
        }
    }

    if total_pieces == 0 {
        return Err("VTU: <UnstructuredGrid> has no <Piece> elements".into());
    }
    if nodes.is_empty() {
        return Err("VTU: mesh has no points".into());
    }
    finish(nodes, elems)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fe::patch::describe;
    use crate::fe::patch::fixtures::{circle, cube, prism, stl_solid, tmp_file};

    fn patches(path: &str, crease: f64) -> (ImportedSurface, Vec<crate::fe::PatchInfo>) {
        let s = read_surface_patches(path, crease).unwrap();
        let info = describe(&s.verts, &s.tris, &s.patch_of, &s.origin);
        (s, info)
    }

    #[test]
    fn cube_stl_has_six_patches() {
        let (v, t) = cube();
        let path = tmp_file("cube", "stl", stl_solid("cube", &v, &t).as_bytes());
        let (s, info) = patches(&path, 30.0);
        assert_eq!(s.origin, PatchOrigin::Segmented);
        assert_eq!(info.len(), 6);
        assert!(info.iter().all(|p| p.tris == 2 && p.name.ends_with("(plane)")));
        assert!((info.iter().map(|p| p.area).sum::<f64>() - 6.0).abs() < 1e-12);
    }

    #[test]
    fn cylinder_stl_has_three_patches() {
        let (v, t) = prism(&circle(32, 0.5), 2.0);
        let path = tmp_file("cyl", "stl", stl_solid("cyl", &v, &t).as_bytes());
        let (_, info) = patches(&path, 30.0);
        assert_eq!(info.len(), 3);
        assert!(info[0].name.ends_with("(cylinder)"), "{}", info[0].name);
        assert!(info[1].name.ends_with("(plane)") && info[2].name.ends_with("(plane)"));
        // a crease angle below the 11.25 degrees between the facets of the side cuts it apart
        let (_, fine) = patches(&path, 5.0);
        assert_eq!(fine.len(), 2 + 32);
    }

    #[test]
    fn binary_stl_is_segmented_too() {
        let (v, t) = cube();
        let mut b = vec![0u8; 80];
        b.extend((t.len() as u32).to_le_bytes());
        for tr in &t {
            b.extend([0u8; 12]);
            for k in tr {
                for c in v[*k as usize] {
                    b.extend((c as f32).to_le_bytes());
                }
            }
            b.extend([0u8; 2]);
        }
        let path = tmp_file("cube_bin", "stl", &b);
        let (_, info) = patches(&path, 30.0);
        assert_eq!(info.len(), 6);
    }

    #[test]
    fn patch_numbers_do_not_depend_on_vertex_and_triangle_order() {
        let (v, t) = prism(&circle(16, 1.0), 1.0);
        let a = tmp_file("ord_a", "stl", stl_solid("a", &v, &t).as_bytes());
        // other vertex numbering (the STL reader numbers by first use) and reversed triangle order
        let t2: Vec<[u32; 3]> = t.iter().rev().map(|tr| [tr[1], tr[2], tr[0]]).collect();
        let b = tmp_file("ord_b", "stl", stl_solid("b", &v, &t2).as_bytes());
        let (_, ia) = patches(&a, 30.0);
        let (_, ib) = patches(&b, 30.0);
        assert_eq!(ia.len(), ib.len());
        for (p, q) in ia.iter().zip(&ib) {
            assert_eq!((p.tris, &p.name), (q.tris, &q.name));
            assert!((p.area - q.area).abs() < 1e-9);
            assert!((0..3).all(|k| (p.centroid[k] - q.centroid[k]).abs() < 1e-9));
        }
    }

    #[test]
    fn obj_groups_are_the_patches() {
        let obj = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n\
                   g bottom\nf 1 3 2\nf 1 4 3\ng top\nf 5 6 7 8\ng bottom\nf 1 2 6 5\n";
        let (_, _, (names, of)) = parse_obj_groups(obj).unwrap();
        assert_eq!(names, vec!["bottom".to_string(), "top".to_string()]);
        // 2 + 2 + 2 triangles (the quads are split); the repeated group joins "bottom"
        assert_eq!(of, vec![0, 0, 1, 1, 0, 0]);
        let path = tmp_file("groups", "obj", obj.as_bytes());
        let (s, info) = patches(&path, 30.0);
        assert!(matches!(s.origin, PatchOrigin::Groups(_)));
        assert_eq!(info.len(), 2);
        assert!(info[0].name.starts_with("bottom") && info[1].name.starts_with("top"));
        // a single group is segmented instead
        let one = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\ng only\nf 1 2 3 4\nf 1 2 5\n";
        let (_, _, (names, _)) = parse_obj_groups(one).unwrap();
        assert_eq!(names.len(), 1);
    }

    #[test]
    fn stl_solid_blocks_are_the_patches() {
        let (v, t) = cube();
        let (lo, hi) = t.split_at(6);
        let text = format!("{}{}", stl_solid("left half", &v, lo), stl_solid("right half", &v, hi));
        let (_, _, (names, of)) = parse_stl_groups(text.as_bytes()).unwrap();
        assert_eq!(names, vec!["left half".to_string(), "right half".to_string()]);
        assert_eq!(of.iter().filter(|g| **g == 0).count(), 6);
        assert_eq!(of.iter().filter(|g| **g == 1).count(), 6);
        let path = tmp_file("solids", "stl", text.as_bytes());
        let (s, info) = patches(&path, 30.0);
        assert!(matches!(s.origin, PatchOrigin::Groups(_)));
        assert_eq!(info.len(), 2);
    }

    #[test]
    fn vtk_legacy_tet4_and_mixed_cells() {
        // One Tet4 plus one boundary Tri3; highest dimension (Tet4) must be selected.
        let vtk = "\
# vtk DataFile Version 3.0
Unit tet with boundary face and POINTS keyword in title
ASCII
DATASET UNSTRUCTURED_GRID
POINTS 4 double
0 0 0  1 0 0
0 1 0  0 0 1
CELLS 2 9
4 0 1 2 3
3 0 1 2
CELL_TYPES 2
10
5
POINT_DATA 4
SCALARS T float 1
LOOKUP_TABLE default
300 301 302 303
";
        let path = tmp_file("unit_tet", "vtk", vtk.as_bytes());
        let m = read_volume_mesh(&path).unwrap();
        assert_eq!(m.shape, ElemShape::Tet4);
        assert_eq!(m.nodes.len(), 4);
        assert_eq!(m.elems.len(), 1);
        assert_eq!(m.elems[0], vec![0, 1, 2, 3]);
    }

    #[test]
    fn vtk_legacy_tet10_hex8_hex20_and_shells() {
        // Tet10 (type 24)
        let vtk_tet10 = "\
# vtk DataFile Version 4.2
Tet10 mesh
ASCII
DATASET UNSTRUCTURED_GRID
POINTS 10 float
0 0 0  1 0 0  0 1 0  0 0 1
0.5 0 0  0.5 0.5 0  0 0.5 0
0 0 0.5  0.5 0 0.5  0 0.5 0.5
CELLS 1 11
10 0 1 2 3 4 5 6 7 8 9
CELL_TYPES 1
24
";
        let m10 = parse_vtk(vtk_tet10).unwrap();
        assert_eq!(m10.shape, ElemShape::Tet10);
        assert_eq!(m10.nodes.len(), 10);
        assert_eq!(m10.elems[0], vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);

        // Hex8 (type 12)
        let vtk_hex8 = "\
# vtk DataFile Version 4.2
Hex8 mesh
ASCII
DATASET UNSTRUCTURED_GRID
POINTS 8 double
0 0 0  1 0 0  1 1 0  0 1 0
0 0 1  1 0 1  1 1 1  0 1 1
CELLS 1 9
8 0 1 2 3 4 5 6 7
CELL_TYPES 1
12
";
        let mh8 = parse_vtk(vtk_hex8).unwrap();
        assert_eq!(mh8.shape, ElemShape::Hex8);
        assert_eq!(mh8.nodes.len(), 8);
        assert_eq!(mh8.elems.len(), 1);

        // Hex20 (type 25)
        let mut pts = String::new();
        let corners = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        for p in corners {
            pts.push_str(&format!("{} {} {}\n", p[0], p[1], p[2]));
        }
        for &[a, b] in ElemShape::Hex20.mid_edges() {
            pts.push_str(&format!(
                "{} {} {}\n",
                0.5 * (corners[a][0] + corners[b][0]),
                0.5 * (corners[a][1] + corners[b][1]),
                0.5 * (corners[a][2] + corners[b][2])
            ));
        }
        let vtk_hex20 = format!(
            "# vtk DataFile Version 4.2\nHex20\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 20 double\n{pts}\
             CELLS 1 21\n20 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19\nCELL_TYPES 1\n25\n"
        );
        let mh20 = parse_vtk(&vtk_hex20).unwrap();
        assert_eq!(mh20.shape, ElemShape::Hex20);
        assert_eq!(mh20.nodes.len(), 20);
        assert_eq!(mh20.elems[0].len(), 20);

        // Quad4 (type 9) and Seg2 (type 3)
        let vtk_quad = "# vtk DataFile Version 3.0\nQuad\nASCII\nDATASET UNSTRUCTURED_GRID\n\
                        POINTS 4 float\n0 0 0  1 0 0  1 1 0  0 1 0\nCELLS 1 5\n4 0 1 2 3\nCELL_TYPES 1\n9\n";
        assert_eq!(parse_vtk(vtk_quad).unwrap().shape, ElemShape::Quad4);

        let vtk_seg = "# vtk DataFile Version 3.0\nBeam\nASCII\nDATASET UNSTRUCTURED_GRID\n\
                       POINTS 3 float\n0 0 0  1 0 0  2 0 0\nCELLS 2 6\n2 0 1\n2 1 2\nCELL_TYPES 2\n3 3\n";
        let ms = parse_vtk(vtk_seg).unwrap();
        assert_eq!(ms.shape, ElemShape::Seg2);
        assert_eq!(ms.elems.len(), 2);
    }

    #[test]
    fn vtk_legacy_v51_offsets_connectivity_and_errors() {
        let vtk51 = "\
# vtk DataFile Version 5.1
VTK 5.1 offsets format
ASCII
DATASET UNSTRUCTURED_GRID
POINTS 4 double
0 0 0 1 0 0 0 1 0 0 0 1
CELLS 2 4
OFFSETS vtktypeint64
0 4
CONNECTIVITY vtktypeint64
0 1 2 3
CELL_TYPES 1
10
";
        let m = parse_vtk(vtk51).unwrap();
        assert_eq!(m.shape, ElemShape::Tet4);
        assert_eq!(m.elems, vec![vec![0, 1, 2, 3]]);

        let bin = "# vtk DataFile Version 4.2\nBin\nBINARY\nDATASET UNSTRUCTURED_GRID\n";
        assert!(parse_vtk(bin).unwrap_err().contains("binary"));
        let poly = "# vtk DataFile Version 4.2\nPoly\nASCII\nDATASET POLYDATA\n";
        assert!(parse_vtk(poly).unwrap_err().contains("UNSTRUCTURED_GRID"));
    }

    #[test]
    fn vtu_xml_ascii_roundtrip_and_multipiece() {
        // Matches OMP's own VTU exporter layout (PointData + CellData + Points + Cells).
        let vtu = r#"<?xml version="1.0"?>
<!-- exported by OMP -->
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="8" NumberOfCells="2">
      <PointData>
        <DataArray type="Float32" Name="temperature" format="ascii">
          300 301 302 303 304 305 306 307
        </DataArray>
      </PointData>
      <CellData>
        <DataArray type="Int32" Name="material" format="ascii">
          1 1
        </DataArray>
      </CellData>
      <Points>
        <DataArray type="Float32" NumberOfComponents="3" format="ascii">
          0 0 0  1 0 0  1 1 0  0 1 0
          0 0 1  1 0 1  1 1 1  0 1 1
        </DataArray>
      </Points>
      <Cells>
        <DataArray type="Int32" Name="connectivity" format="ascii">
          0 1 2 3 4 5 6 7
          0 1 2
        </DataArray>
        <DataArray type="Int32" Name="offsets" format="ascii">
          8 11
        </DataArray>
        <DataArray type="UInt8" Name="types" format="ascii">
          12 5
        </DataArray>
      </Cells>
    </Piece>
  </UnstructuredGrid>
</VTKFile>
"#;
        let path = tmp_file("omp_export", "vtu", vtu.as_bytes());
        let m = read_volume_mesh(&path).unwrap();
        assert_eq!(m.shape, ElemShape::Hex8);
        assert_eq!(m.nodes.len(), 8);
        assert_eq!(m.elems.len(), 1);
        assert_eq!(m.elems[0], vec![0, 1, 2, 3, 4, 5, 6, 7]);

        // Multi-piece VTU merges pieces with remapped node indices
        let vtu_multi = r#"<?xml version="1.0"?>
<VTKFile type='UnstructuredGrid' version='0.1'>
  <UnstructuredGrid>
    <Piece NumberOfPoints='3' NumberOfCells='1'>
      <Points><DataArray type='Float64' NumberOfComponents='3' format='ascii'>0 0 0 1 0 0 0 1 0</DataArray></Points>
      <Cells>
        <DataArray type='Int32' Name='connectivity' format='ascii'>0 1 2</DataArray>
        <DataArray type='Int32' Name='offsets' format='ascii'>3</DataArray>
        <DataArray type='UInt8' Name='types' format='ascii'>5</DataArray>
      </Cells>
    </Piece>
    <Piece NumberOfPoints='3' NumberOfCells='1'>
      <Points><DataArray type='Float64' NumberOfComponents='3' format='ascii'>1 0 0 1 1 0 0 1 0</DataArray></Points>
      <Cells>
        <DataArray type='Int32' Name='connectivity' format='ascii'>0 1 2</DataArray>
        <DataArray type='Int32' Name='offsets' format='ascii'>3</DataArray>
        <DataArray type='UInt8' Name='types' format='ascii'>5</DataArray>
      </Cells>
    </Piece>
  </UnstructuredGrid>
</VTKFile>
"#;
        let mm = parse_vtu(vtu_multi).unwrap();
        assert_eq!(mm.shape, ElemShape::Tri3);
        assert_eq!(mm.elems.len(), 2);
        assert_eq!(mm.nodes.len(), 6);

        // Binary / appended format rejected cleanly
        let vtu_bin = r#"<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece NumberOfPoints="1" NumberOfCells="1">
          <Points><DataArray type="Float32" NumberOfComponents="3" format="binary">AAAA</DataArray></Points>
          <Cells><DataArray Name="connectivity" format="ascii">0</DataArray><DataArray Name="offsets" format="ascii">1</DataArray><DataArray Name="types" format="ascii">1</DataArray></Cells>
        </Piece></UnstructuredGrid></VTKFile>"#;
        assert!(parse_vtu(vtu_bin).unwrap_err().contains("only ASCII"));
    }
}
