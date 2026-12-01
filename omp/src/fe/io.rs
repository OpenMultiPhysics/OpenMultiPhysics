//! Mesh file import: triangle surfaces (STL ASCII/binary, Wavefront OBJ) and volume / shell
//! meshes (Gmsh .msh v2 and v4 ASCII, Abaqus .inp, TetGen .node/.ele).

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
        return Err(format!("{path}: unsupported surface format (use .stl, .obj, or .step / .iges / .brep with OpenCASCADE)"));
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
/// files are returned as they are, other formats are converted into the temp directory.
pub fn surface_as_obj(path: &str) -> Result<String, String> {
    if path.to_lowercase().ends_with(".obj") {
        return Ok(path.to_string());
    }
    let (v, t) = read_surface(path)?;
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    path.hash(&mut h);
    std::fs::metadata(path).and_then(|m| m.modified()).ok().hash(&mut h);
    let out = std::env::temp_dir().join(format!("omp_surface_{:016x}.obj", h.finish()));
    let mut s = String::with_capacity(v.len() * 40 + t.len() * 24);
    for p in &v {
        s.push_str(&format!("v {} {} {}\n", p[0], p[1], p[2]));
    }
    for f in &t {
        s.push_str(&format!("f {} {} {}\n", f[0] + 1, f[1] + 1, f[2] + 1));
    }
    std::fs::write(&out, s).map_err(|e| e.to_string())?;
    Ok(out.to_string_lossy().to_string())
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
                let idx: Vec<i64> = it.filter_map(|s| s.split('/').next().and_then(|x| x.parse::<i64>().ok())).collect();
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
    let is_ascii = bytes.starts_with(b"solid") && String::from_utf8_lossy(&bytes[..bytes.len().min(1000)]).contains("facet");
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
    let pts: Vec<V3> = rows.iter().filter(|r| r.len() >= 2).map(|r| [r[0], r[1], r.get(2).copied().unwrap_or(0.0)]).collect();
    if pts.len() < 2 {
        return Err(format!("{path}: need at least two points"));
    }
    Ok(pts)
}

/// Reads a volume (or shell) mesh. Supported: Gmsh .msh (v2 / v4 ASCII), Abaqus .inp,
/// TetGen (.node + .ele, given either file). The element type with the highest dimension
/// present is kept.
pub fn read_volume_mesh(path: &str) -> Result<Mesh, String> {
    let lower = path.to_lowercase();
    let mesh = if lower.ends_with(".msh") {
        parse_gmsh(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)?
    } else if lower.ends_with(".inp") {
        parse_inp(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)?
    } else if lower.ends_with(".node") || lower.ends_with(".ele") {
        let base = path.trim_end_matches(".node").trim_end_matches(".ele");
        parse_tetgen(
            &std::fs::read_to_string(format!("{base}.node")).map_err(|e| format!("{base}.node: {e}"))?,
            &std::fs::read_to_string(format!("{base}.ele")).map_err(|e| format!("{base}.ele: {e}"))?,
        )?
    } else {
        return Err(format!("{path}: unsupported volume mesh format (use Gmsh .msh, Abaqus .inp or TetGen .node/.ele)"));
    };
    Ok(mesh)
}

fn finish(nodes: Vec<V3>, elems: Vec<(ElemShape, Vec<u32>)>) -> Result<Mesh, String> {
    let best = [ElemShape::Hex20, ElemShape::Tet10, ElemShape::Hex8, ElemShape::Tet4, ElemShape::Quad8, ElemShape::Quad4, ElemShape::Tri3, ElemShape::Seg3, ElemShape::Seg2]
        .into_iter()
        .max_by_key(|s| (s.dim() * 1000 + elems.iter().filter(|e| e.0 == *s).count().min(999)) * elems.iter().any(|e| e.0 == *s) as usize)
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
            ElemShape::Hex20 => vec![v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[11], v[13], v[9], v[16], v[18], v[19], v[17], v[10], v[12], v[14], v[15]],
            _ => v,
        }
    };
    while i < lines.len() {
        match lines[i].trim() {
            "$MeshFormat" => {
                version = lines.get(i + 1).and_then(|l| l.split_whitespace().next()).and_then(|v| v.parse().ok()).unwrap_or(2.2);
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
                            let f: Vec<f64> = lines[j + 1 + n + k].split_whitespace().filter_map(|s| s.parse().ok()).collect();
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
                                let f: Vec<i64> = lines[j + 1 + k].split_whitespace().filter_map(|x| x.parse().ok()).collect();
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
                let ty = up.split("TYPE=").nth(1).map(|s| s.split(',').next().unwrap_or("").trim().to_string()).unwrap_or_default();
                shape = match ty.as_str() {
                    t if t.starts_with("C3D4") => Some(ElemShape::Tet4),
                    t if t.starts_with("C3D10") => Some(ElemShape::Tet10),
                    t if t.starts_with("C3D8") => Some(ElemShape::Hex8),
                    t if t.starts_with("C3D20") => Some(ElemShape::Hex20),
                    t if t.starts_with("S4") => Some(ElemShape::Quad4),
                    t if t.starts_with("S8") => Some(ElemShape::Quad8),
                    t if t.starts_with("S3") => Some(ElemShape::Tri3),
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
                        let v: Vec<u32> = pending[1..=s.n_nodes()].iter().map(|t| *id_map.get(t).unwrap_or(&0)).collect();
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
}
