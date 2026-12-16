//! Minimal ASCII VTK UnstructuredGrid (`.vtu`) reader and writer for tetrahedral / hexahedral
//! solids with point and cell data, as written by the omp exporter (`format="ascii"`).
//!
//! Cell types read: tetrahedron (10), quadratic tetrahedron (24, corner nodes), hexahedron (12) and
//! quadratic hexahedron (25, corner nodes; split into 6 tetrahedra). Other cells are counted in
//! `skipped_cells`. Binary / appended data is rejected with a clear error.

use super::{TetMesh, V3};
use std::collections::BTreeMap;

/// A data array with `ncomp` components per entity (flat, entity-major).
#[derive(Clone, Debug, Default)]
pub struct DataArray {
    pub ncomp: usize,
    pub values: Vec<f64>,
}

impl DataArray {
    pub fn len(&self) -> usize {
        if self.ncomp == 0 { 0 } else { self.values.len() / self.ncomp }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn scalar(&self) -> Option<Vec<f64>> {
        if self.ncomp == 1 { Some(self.values.clone()) } else { None }
    }
    pub fn vector(&self) -> Option<Vec<V3>> {
        if self.ncomp == 3 { Some(self.values.chunks(3).map(|c| [c[0], c[1], c[2]]).collect()) } else { None }
    }
    /// 9 components row-major, or 6 components in Voigt order `[xx, yy, zz, xy, yz, xz]`.
    pub fn tensor(&self) -> Option<Vec<[f64; 9]>> {
        match self.ncomp {
            9 => Some(self.values.chunks(9).map(|c| std::array::from_fn(|k| c[k])).collect()),
            6 => Some(self.values.chunks(6).map(|c| [c[0], c[3], c[5], c[3], c[1], c[4], c[5], c[4], c[2]]).collect()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct VtuData {
    pub mesh: TetMesh,
    pub point_data: BTreeMap<String, DataArray>,
    pub cell_data: BTreeMap<String, DataArray>,
    /// the file cell each tetrahedron came from
    pub tet_cell: Vec<u32>,
    pub skipped_cells: usize,
}

impl VtuData {
    /// A cell array expanded to one value per tetrahedron.
    pub fn cell_scalar_per_tet(&self, name: &str) -> Option<Vec<f64>> {
        let a = self.cell_data.get(name)?;
        if a.ncomp != 1 {
            return None;
        }
        Some(self.tet_cell.iter().map(|c| a.values.get(*c as usize).copied().unwrap_or(0.0)).collect())
    }
}

/// `(attributes, body)` of every `<tag ...>body</tag>` (or self-closing `<tag .../>`) in `text`.
fn blocks<'a>(text: &'a str, tag: &str) -> Vec<(&'a str, &'a str)> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(rel) = text[pos..].find(&open) {
        let start = pos + rel;
        let after = start + open.len();
        let next = text[after..].chars().next().unwrap_or('>');
        if !(next.is_whitespace() || next == '>' || next == '/') {
            pos = after;
            continue;
        }
        let Some(gt_rel) = text[after..].find('>') else { break };
        let gt = after + gt_rel;
        let attrs = &text[after..gt];
        if attrs.trim_end().ends_with('/') {
            out.push((attrs, ""));
            pos = gt + 1;
            continue;
        }
        let body_start = gt + 1;
        let Some(c_rel) = text[body_start..].find(&close) else { break };
        out.push((attrs, &text[body_start..body_start + c_rel]));
        pos = body_start + c_rel + close.len();
    }
    out
}

fn attr(attrs: &str, key: &str) -> Option<String> {
    let pat = format!("{key}=");
    let mut from = 0;
    while let Some(rel) = attrs[from..].find(&pat) {
        let at = from + rel;
        let preceded_ok = at == 0 || attrs[..at].ends_with(|c: char| c.is_whitespace());
        let rest = &attrs[at + pat.len()..];
        if preceded_ok {
            let q = rest.chars().next()?;
            if q == '"' || q == '\'' {
                let inner = &rest[1..];
                let end = inner.find(q)?;
                return Some(inner[..end].to_string());
            }
        }
        from = at + pat.len();
    }
    None
}

fn parse_numbers(body: &str) -> Result<Vec<f64>, String> {
    body.split_whitespace().map(|t| t.parse::<f64>().map_err(|_| format!("bad number '{t}' in VTU data"))).collect()
}

fn array_values(attrs: &str, body: &str) -> Result<Vec<f64>, String> {
    let fmt = attr(attrs, "format").unwrap_or_else(|| "ascii".into());
    if fmt != "ascii" {
        return Err(format!("VTU: DataArray format '{fmt}' is not supported; export ASCII .vtu"));
    }
    parse_numbers(body)
}

/// Reads an ASCII `.vtu` text.
pub fn read_vtu(text: &str) -> Result<VtuData, String> {
    let piece = blocks(text, "Piece");
    let (pattrs, pbody) = piece.first().ok_or("VTU: no <Piece>")?;
    let n_points: usize =
        attr(pattrs, "NumberOfPoints").and_then(|s| s.parse().ok()).ok_or("VTU: Piece without NumberOfPoints")?;
    let n_cells: usize = attr(pattrs, "NumberOfCells").and_then(|s| s.parse().ok()).unwrap_or(0);

    let points_body = blocks(pbody, "Points");
    let (_, pb) = points_body.first().ok_or("VTU: no <Points>")?;
    let pa = blocks(pb, "DataArray");
    let (pat, pbody2) = pa.first().ok_or("VTU: <Points> without DataArray")?;
    let coords = array_values(pat, pbody2)?;
    if coords.len() != 3 * n_points {
        return Err(format!("VTU: {} coordinates for {n_points} points", coords.len()));
    }
    let nodes: Vec<V3> = coords.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();

    let cells_body = blocks(pbody, "Cells");
    let (_, cb) = cells_body.first().ok_or("VTU: no <Cells>")?;
    let mut conn: Option<Vec<f64>> = None;
    let mut offs: Option<Vec<f64>> = None;
    let mut types: Option<Vec<f64>> = None;
    for (a, b) in blocks(cb, "DataArray") {
        match attr(a, "Name").as_deref() {
            Some("connectivity") => conn = Some(array_values(a, b)?),
            Some("offsets") => offs = Some(array_values(a, b)?),
            Some("types") => types = Some(array_values(a, b)?),
            _ => {}
        }
    }
    let conn = conn.ok_or("VTU: no connectivity array")?;
    let offs = offs.ok_or("VTU: no offsets array")?;
    let types = types.ok_or("VTU: no types array")?;
    if offs.len() != types.len() || (n_cells != 0 && offs.len() != n_cells) {
        return Err("VTU: cell arrays have inconsistent sizes".into());
    }
    const SPLIT: [[usize; 4]; 6] = [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]];
    let mut tets: Vec<[u32; 4]> = Vec::new();
    let mut tet_cell: Vec<u32> = Vec::new();
    let mut skipped = 0usize;
    let mut start = 0usize;
    for c in 0..offs.len() {
        let end = offs[c] as usize;
        if end > conn.len() || end < start {
            return Err("VTU: offsets exceed the connectivity".into());
        }
        let ids: Vec<u32> = conn[start..end].iter().map(|v| *v as u32).collect();
        if ids.iter().any(|i| (*i as usize) >= n_points) {
            return Err(format!("VTU: cell {c} references a point beyond the {n_points} points"));
        }
        match types[c] as i64 {
            10 | 24 if ids.len() >= 4 => {
                tets.push([ids[0], ids[1], ids[2], ids[3]]);
                tet_cell.push(c as u32);
            }
            12 | 25 if ids.len() >= 8 => {
                for s in SPLIT.iter() {
                    tets.push([ids[s[0]], ids[s[1]], ids[s[2]], ids[s[3]]]);
                    tet_cell.push(c as u32);
                }
            }
            _ => skipped += 1,
        }
        start = end;
    }
    if tets.is_empty() {
        return Err("VTU: the file has no tetrahedral or hexahedral cells".into());
    }
    let mesh = TetMesh::new(nodes, tets)?;

    let mut data =
        VtuData { mesh, point_data: BTreeMap::new(), cell_data: BTreeMap::new(), tet_cell, skipped_cells: skipped };
    for (sect, count, is_point) in [("PointData", n_points, true), ("CellData", offs.len(), false)] {
        for (_, body) in blocks(pbody, sect) {
            for (k, (a, b)) in blocks(body, "DataArray").into_iter().enumerate() {
                let name = attr(a, "Name").unwrap_or_else(|| format!("unnamed{k}"));
                let ncomp: usize = attr(a, "NumberOfComponents").and_then(|s| s.parse().ok()).unwrap_or(1);
                let ty = attr(a, "type").unwrap_or_default();
                if ty.starts_with("String") {
                    continue;
                }
                let values = array_values(a, b)?;
                if ncomp == 0 || values.len() != count * ncomp {
                    continue;
                }
                let arr = DataArray { ncomp, values };
                if is_point {
                    data.point_data.insert(name, arr);
                } else {
                    data.cell_data.insert(name, arr);
                }
            }
        }
    }
    Ok(data)
}

pub fn read_vtu_file(path: &str) -> Result<VtuData, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let text = String::from_utf8(bytes).map_err(|_| format!("{path}: not a text (ASCII) VTU file"))?;
    read_vtu(&text).map_err(|e| format!("{path}: {e}"))
}

/// Writes an ASCII `.vtu` with tetrahedra, point scalars / vectors and cell scalars.
pub fn write_vtu(
    mesh: &TetMesh,
    point_scalars: &[(String, Vec<f64>)],
    point_vectors: &[(String, Vec<V3>)],
    cell_scalars: &[(String, Vec<f64>)],
) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = writeln!(s, "<?xml version=\"1.0\"?>");
    let _ = writeln!(s, "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">");
    let _ = writeln!(s, "  <UnstructuredGrid>");
    let _ = writeln!(s, "    <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">", mesh.n_nodes(), mesh.n_tets());
    if !point_scalars.is_empty() || !point_vectors.is_empty() {
        let _ = writeln!(s, "      <PointData>");
        for (name, v) in point_scalars {
            let _ = writeln!(
                s,
                "        <DataArray type=\"Float64\" Name=\"{name}\" NumberOfComponents=\"1\" format=\"ascii\">"
            );
            for x in v {
                let _ = write!(s, "{x} ");
            }
            let _ = writeln!(s, "\n        </DataArray>");
        }
        for (name, v) in point_vectors {
            let _ = writeln!(
                s,
                "        <DataArray type=\"Float64\" Name=\"{name}\" NumberOfComponents=\"3\" format=\"ascii\">"
            );
            for x in v {
                let _ = write!(s, "{} {} {} ", x[0], x[1], x[2]);
            }
            let _ = writeln!(s, "\n        </DataArray>");
        }
        let _ = writeln!(s, "      </PointData>");
    }
    if !cell_scalars.is_empty() {
        let _ = writeln!(s, "      <CellData>");
        for (name, v) in cell_scalars {
            let _ = writeln!(
                s,
                "        <DataArray type=\"Float64\" Name=\"{name}\" NumberOfComponents=\"1\" format=\"ascii\">"
            );
            for x in v {
                let _ = write!(s, "{x} ");
            }
            let _ = writeln!(s, "\n        </DataArray>");
        }
        let _ = writeln!(s, "      </CellData>");
    }
    let _ = writeln!(s, "      <Points>");
    let _ = writeln!(s, "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">");
    for p in &mesh.nodes {
        let _ = write!(s, "{} {} {} ", p[0], p[1], p[2]);
    }
    let _ = writeln!(s, "\n        </DataArray>");
    let _ = writeln!(s, "      </Points>");
    let _ = writeln!(s, "      <Cells>");
    let _ = writeln!(s, "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">");
    for t in &mesh.tets {
        let _ = write!(s, "{} {} {} {} ", t[0], t[1], t[2], t[3]);
    }
    let _ = writeln!(s, "\n        </DataArray>");
    let _ = writeln!(s, "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">");
    for e in 0..mesh.n_tets() {
        let _ = write!(s, "{} ", 4 * (e + 1));
    }
    let _ = writeln!(s, "\n        </DataArray>");
    let _ = writeln!(s, "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">");
    for _ in 0..mesh.n_tets() {
        let _ = write!(s, "10 ");
    }
    let _ = writeln!(s, "\n        </DataArray>");
    let _ = writeln!(s, "      </Cells>");
    let _ = writeln!(s, "    </Piece>");
    let _ = writeln!(s, "  </UnstructuredGrid>");
    let _ = writeln!(s, "</VTKFile>");
    s
}
