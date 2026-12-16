//! Headless scientific and EDA data exporters (pure Rust, zero extra dependencies):
//!
//! * **CSV** ([`export_csv`], [`export_csv_to_string`]) — time-series, static, modal, DC-sweep /
//!   parametric curves, scalar metrics, and frequency spectra in UTF-8 RFC-4180 CSV (SI base units,
//!   matching the GUI CSV layout in `app/results.rs`).
//! * **VTK Unstructured Grid `.vtu`** ([`export_vtk`], [`export_vtu_to_string`]) and **ParaView
//!   VTKHDF 2.1 `.vtkhdf` / `.h5`** ([`export_vtkhdf`]) — XML ASCII `.vtu` and pure-Rust compressed
//!   HDF5 (zlib deflate + byte shuffle) export for ParaView and PyVista covering 3D/2D finite-element
//!   meshes (displacements, von Mises stress, temperature, electric potential, electric field magnitude),
//!   3D/2D/axisymmetric magnetic fields ($\mathbf{B}$, $\mathbf{H}$, $A_z$/$\phi$, $|\mathbf{J}|$,
//!   loss/energy density), CFD 3D volume and 2D slice fields ($\mathbf{u}$, $p$, $T$, vorticity, solid
//!   fraction, extra scalars), complex harmonic 3D fields (WBM acoustics / harmonic magnetics), and
//!   `/VTKHDF/FieldData` time-series / curves / spectra. Multi-frame `.vtu` exports also emit a `.pvd`
//!   collection file, while `.vtkhdf` stores all steps inside one compressed HDF5 archive (`/VTKHDF/Steps`).
//! * **Touchstone v1.1 `.s1p` / `.s2p`** ([`export_touchstone`], [`export_touchstone_to_string`]) —
//!   RF / signal-integrity / power-integrity network parameter export (`S`, `Z`, `Y` in `RI`, `MA`,
//!   or `DB` format) from `el_zprobe` impedance sweeps and/or AC frequency-domain transfer functions.
//! * **SPICE netlist `.cir`** ([`export_spice`], [`export_spice_to_string`]) — standard SPICE3 /
//!   ngspice / LTspice netlist generated directly from OpenMultiPhysics electrical components
//!   (`el_*`) using the circuit engine's connectivity graph ([`crate::circuit::link::Nets`]),
//!   preserving ground (`0`), passive sign conventions, device `.MODEL` / `.SUBCKT` definitions,
//!   and study analysis directives (`.OP`, `.TRAN`, `.AC`, `.DC`).
//!
//! # Governing equations and sign conventions
//!
//! * **Touchstone network conversions** (reference impedance $Z_0 > 0$ [Ω], default $50\,\Omega$):
//!   * 1-port impedance $Z(f) = |Z(f)| e^{j\phi(f)}$ to reflection coefficient:
//!     $$S_{11}(f) = \frac{Z(f) - Z_0}{Z(f) + Z_0}$$
//!   * Touchstone v1.1 normalizes $Z$ and $Y$ data lines by $R = Z_0$:
//!     $$z = Z / Z_0, \qquad y = Y \cdot Z_0$$
//!   * For 2-port matrices, $z = (I + S)(I - S)^{-1}$ and $y = (I - S)(I + S)^{-1}$.
//!   * Data formats: `RI` writes $(\operatorname{Re} X, \operatorname{Im} X)$; `MA` writes
//!     $(|X|, \arg(X)\,[^\circ])$; `DB` writes $(20\log_{10}|X|, \arg(X)\,[^\circ])$.
//! * **SPICE current-source polarity**:
//!   In OpenMultiPhysics, `el_isource`, `el_vccs`, and `el_cccs` deliver positive current **out of**
//!   pin `p` into the circuit (returning into `n`). Standard SPICE `I`, `G`, and `F` cards define
//!   positive current flowing from `n+` to `n-` **inside** the source (entering `n+`, exiting `n-`),
//!   so exported cards wire `(n, p)` to preserve exact KCL signs.
//! * **SPICE ideal transformer** (`el_ideal_transformer`, turns ratio $n = N_1 / N_2$):
//!   $v_1 = n v_2$, $i_2 = -n i_1$, satisfying exact power conservation $v_1 i_1 + v_2 i_2 = 0$.

use crate::assemble::{NodeSrc, P, Visual};
use crate::cfd::viz::{DomainViz, FieldFrame, VolFrame};
use crate::circuit::devices::{self, SwitchSpec};
use crate::circuit::link::Nets;
use crate::circuit::semi::{BjtParams, EPS_OX, EkvmosParams};
use crate::mag::viz::{Mag3dDomainViz, Mag3dFrame, MagDomainViz, MagFrame};
use crate::model::{Component, FnSpec, Project, StudyKind};
use crate::run::{CaseResult, Snapshot};
use crate::wbm_link::{FieldResult, Spectrum};
use num_complex::Complex64;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

// --------------------------------------------------------------------------- common types

/// Supported headless export formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportFormat {
    Csv,
    Vtu,
    VtkHdf,
    Touchstone,
    Spice,
    Glb,
    Html3d,
}

impl ExportFormat {
    /// Parses a format string (case-insensitive, accepts common aliases and extensions).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().trim_start_matches('.').to_ascii_lowercase().as_str() {
            "csv" => Some(Self::Csv),
            "vtu" | "vtk" | "pvd" => Some(Self::Vtu),
            "hdf5" | "vtkhdf" | "h5" => Some(Self::VtkHdf),
            "touchstone" | "ts" | "s1p" | "s2p" | "snp" => Some(Self::Touchstone),
            "spice" | "cir" | "sp" | "net" | "netlist" => Some(Self::Spice),
            "glb" | "gltf" => Some(Self::Glb),
            "html" | "html3d" | "viewer" => Some(Self::Html3d),
            _ => None,
        }
    }

    /// Infers an export format from a file path's extension.
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_string_lossy();
        Self::parse(&ext)
    }

    /// Canonical short name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Csv => "csv",
            Self::Vtu => "vtu",
            Self::VtkHdf => "hdf5",
            Self::Touchstone => "touchstone",
            Self::Spice => "spice",
            Self::Glb => "glb",
            Self::Html3d => "html3d",
        }
    }

    /// Default file extension (without leading dot).
    pub fn default_extension(self) -> &'static str {
        match self {
            Self::Csv => "csv",
            Self::Vtu => "vtu",
            Self::VtkHdf => "vtkhdf",
            Self::Touchstone => "s1p",
            Self::Spice => "cir",
            Self::Glb => "glb",
            Self::Html3d => "html",
        }
    }

    /// Whether exporting this format requires simulation results (`CaseResult`).
    pub fn needs_results(self) -> bool {
        !matches!(self, Self::Spice)
    }
}

/// Summary returned by file-writing export functions.
#[derive(Clone, Debug)]
pub struct ExportSummary {
    pub path: PathBuf,
    pub format: ExportFormat,
    pub bytes: usize,
    pub records: usize,
    pub note: String,
    pub extra_files: Vec<PathBuf>,
}

/// Picks a single [`CaseResult`] by `case` id (defaulting to the first available case).
pub fn select_case<'a>(results: &'a [CaseResult], case: Option<usize>) -> Result<&'a CaseResult, String> {
    if results.is_empty() {
        return Err("no simulation results available; run the study first or load a .ompr file with results".into());
    }
    match case {
        None => Ok(&results[0]),
        Some(idx) => results.iter().find(|r| r.case == idx).ok_or_else(|| {
            let avail = results.iter().map(|r| r.case.to_string()).collect::<Vec<_>>().join(", ");
            format!("no results for case {idx} (available cases: {avail})")
        }),
    }
}

fn write_text_file(path: &Path, text: &str) -> Result<usize, String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create directory {}: {e}", parent.display()))?;
    }
    std::fs::write(path, text.as_bytes()).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(text.len())
}

// --------------------------------------------------------------------------- 1. CSV exporter

/// Options for [`export_csv`] and [`export_csv_to_string`].
#[derive(Clone, Debug)]
pub struct CsvOptions {
    /// Optional case-insensitive filter list matched against component name, channel/curve/spectrum
    /// name, or `"comp: name"`. `None` or empty exports all items.
    pub channels: Option<Vec<String>>,
    /// Include scalar metrics section (`# metrics`).
    pub include_metrics: bool,
    /// Include modal frequencies/damping/effective masses (`# modes`).
    pub include_modes: bool,
    /// Include x–y curves (DC sweeps, chemistry sweeps, refrigerant cycles, etc.).
    pub include_curves: bool,
    /// Include frequency spectra (AC sweeps, WBM acoustics, FRFs).
    pub include_spectra: bool,
    /// Include leading `# ...` metadata comments matching the GUI CSV convention.
    pub include_header_comments: bool,
}

impl Default for CsvOptions {
    fn default() -> Self {
        Self {
            channels: None,
            include_metrics: true,
            include_modes: true,
            include_curves: true,
            include_spectra: true,
            include_header_comments: true,
        }
    }
}

fn csv_cell(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) { format!("\"{}\"", s.replace('"', "\"\"")) } else { s.to_string() }
}

fn fmt_unit_hdr(label: &str, unit: &str) -> String {
    if unit.is_empty() { label.to_string() } else { format!("{label} [{unit}]") }
}

fn matches_channel_filters(filters: &Option<Vec<String>>, comp: &str, name: &str) -> bool {
    let Some(list) = filters else { return true };
    if list.is_empty() {
        return true;
    }
    let comp_l = comp.to_lowercase();
    let name_l = name.to_lowercase();
    let full_l = format!("{comp_l}: {name_l}");
    let pipe_l = format!("{comp_l} | {name_l}");
    list.iter().any(|raw| {
        let q = raw.trim().to_lowercase();
        q.is_empty() || comp_l.contains(&q) || name_l.contains(&q) || full_l.contains(&q) || pipe_l.contains(&q)
    })
}

/// Renders one or all [`CaseResult`] entries to a UTF-8 RFC-4180 CSV string in SI units.
///
/// Matches the GUI CSV conventions (`app/results.rs`):
/// * `# case: <name>` section per case
/// * Time-series / static table with `time [s]` (or `step` for static studies) and
///   `<comp>: <channel> [<unit>]` columns
/// * Optional `# metrics`, `# modes`, `# curve: ...`, and `# spectrum: ...` blocks
pub fn export_csv_to_string(results: &[CaseResult], case: Option<usize>, opts: &CsvOptions) -> Result<String, String> {
    if results.is_empty() {
        return Err("no simulation results to export".into());
    }
    let selected: Vec<&CaseResult> = match case {
        None => results.iter().collect(),
        Some(idx) => {
            let v: Vec<&CaseResult> = results.iter().filter(|r| r.case == idx).collect();
            if v.is_empty() {
                let avail = results.iter().map(|r| r.case.to_string()).collect::<Vec<_>>().join(", ");
                return Err(format!("no results for case {idx} (available cases: {avail})"));
            }
            v
        }
    };

    let mut out = String::new();
    if opts.include_header_comments {
        out.push_str("# OpenMultiPhysics CSV export (SI units; unit of every column in its header)\n");
    }

    let mut wrote_any = false;
    for r in selected {
        // 1. Time-series / static channels
        let ch_idx: Vec<usize> = r
            .channels
            .iter()
            .enumerate()
            .filter(|(i, ch)| r.channel_len(*i) > 0 && matches_channel_filters(&opts.channels, &ch.comp, &ch.name))
            .map(|(i, _)| i)
            .collect();
        let n_samples = r.sample_count();
        let has_time_table = n_samples > 0 && !ch_idx.is_empty();
        if opts.include_header_comments {
            let _ = writeln!(out, "# case: {}", r.case_name);
            // When no time-series table immediately follows `# case:`, separate the case header
            // from the first named section (`# metrics`, `# modes`, `# curve:`, `# spectrum:`)
            // with a blank line so each named section forms its own CSV block.
            if !has_time_table {
                out.push('\n');
            }
        }
        if has_time_table {
            let is_static = r.kind == StudyKind::Static;
            let x_hdr = if is_static { "step" } else { "time [s]" };
            out.push_str(&csv_cell(x_hdr));
            for &k in &ch_idx {
                let ch = &r.channels[k];
                let hdr = fmt_unit_hdr(&format!("{}: {}", ch.comp, ch.name), &ch.unit);
                let _ = write!(out, ",{}", csv_cell(&hdr));
            }
            out.push('\n');
            const CHUNK: usize = 4096;
            for start in (0..n_samples).step_by(CHUNK) {
                let end = (start + CHUNK).min(n_samples);
                let ts = r.time_slice(start..end);
                let cols: Vec<Vec<f64>> = ch_idx.iter().map(|&k| r.channel_slice(k, start..end)).collect();
                for (i, &t) in ts.iter().enumerate() {
                    let _ = write!(out, "{t}");
                    for col in &cols {
                        let v = col.get(i).copied().unwrap_or(f64::NAN);
                        let _ = write!(out, ",{v}");
                    }
                    out.push('\n');
                }
            }
            out.push('\n');
            wrote_any = true;
        }

        // 2. Scalar metrics
        if opts.include_metrics && !r.metrics.is_empty() {
            let ms: Vec<_> = r
                .metrics
                .iter()
                .filter(|(comp, name, _, _)| matches_channel_filters(&opts.channels, comp, name))
                .collect();
            if !ms.is_empty() {
                if opts.include_header_comments {
                    out.push_str("# metrics\n");
                }
                out.push_str("component,metric,value,unit\n");
                for (comp, name, val, unit) in ms {
                    let _ = writeln!(out, "{},{},{},{}", csv_cell(comp), csv_cell(name), val, csv_cell(unit));
                }
                out.push('\n');
                wrote_any = true;
            }
        }

        // 3. Modal table (buckling: the load factor λ, dimensionless, without damping or effective mass)
        if opts.include_modes && !r.modes.is_empty() {
            let buck = r.kind == StudyKind::Buckling;
            if opts.include_header_comments {
                out.push_str(if buck { "# buckling modes\n" } else { "# modes\n" });
            }
            if buck {
                out.push_str("mode,load factor λ\n");
                for (mi, m) in r.modes.iter().enumerate() {
                    let _ = writeln!(out, "{},{}", mi + 1, m.freq);
                }
            } else {
                out.push_str("mode,frequency [Hz],damping,eff_mass_x [kg],eff_mass_y [kg],eff_mass_z [kg]\n");
                for (mi, m) in r.modes.iter().enumerate() {
                    let _ = writeln!(
                        out,
                        "{},{},{},{},{},{}",
                        mi + 1,
                        m.freq,
                        m.damping,
                        m.eff_mass[0],
                        m.eff_mass[1],
                        m.eff_mass[2]
                    );
                }
            }
            out.push('\n');
            wrote_any = true;
        }

        // 4. X–Y curves (DC sweeps, chemistry sweeps, refrigerant cycles, etc.)
        if opts.include_curves {
            for cv in r
                .curves
                .iter()
                .filter(|cv| !cv.x.is_empty() && matches_channel_filters(&opts.channels, &cv.comp, &cv.name))
            {
                if opts.include_header_comments {
                    let _ = writeln!(
                        out,
                        "# curve: {}: {} over {}",
                        cv.comp,
                        fmt_unit_hdr(&cv.name, &cv.unit),
                        fmt_unit_hdr(&cv.x_name, &cv.x_unit),
                    );
                }
                let _ = writeln!(
                    out,
                    "{},{}",
                    csv_cell(&fmt_unit_hdr(&cv.x_name, &cv.x_unit)),
                    csv_cell(&fmt_unit_hdr(&cv.name, &cv.unit)),
                );
                for (&x, &y) in cv.x.iter().zip(&cv.y) {
                    let _ = writeln!(out, "{x},{y}");
                }
                out.push('\n');
                wrote_any = true;
            }
        }

        // 5. Frequency spectra (AC sweeps, WBM acoustics, FRFs)
        if opts.include_spectra {
            for sp in r
                .spectra
                .iter()
                .filter(|sp| !sp.freq.is_empty() && matches_channel_filters(&opts.channels, &sp.comp, &sp.name))
            {
                if opts.include_header_comments {
                    let _ = writeln!(out, "# spectrum: {}: {}", sp.comp, fmt_unit_hdr(&sp.name, &sp.unit));
                }
                let _ = writeln!(out, "frequency [Hz],{}", csv_cell(&fmt_unit_hdr(&sp.name, &sp.unit)),);
                for (&f, &v) in sp.freq.iter().zip(&sp.data) {
                    let _ = writeln!(out, "{f},{v}");
                }
                out.push('\n');
                wrote_any = true;
            }
        }
    }

    if !wrote_any {
        return Err("no matching channels, metrics, modes, curves, or spectra found to export as CSV".into());
    }
    Ok(out)
}

/// Writes simulation results to a CSV file at `path`.
pub fn export_csv(
    path: &Path,
    results: &[CaseResult],
    case: Option<usize>,
    opts: &CsvOptions,
) -> Result<ExportSummary, String> {
    let text = export_csv_to_string(results, case, opts)?;
    let rows = text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).count();
    let bytes = write_text_file(path, &text)?;
    let n_cases = match case {
        Some(_) => 1,
        None => results.len(),
    };
    Ok(ExportSummary {
        path: path.to_path_buf(),
        format: ExportFormat::Csv,
        bytes,
        records: rows,
        note: format!("{n_cases} case(s), {rows} CSV rows"),
        extra_files: vec![],
    })
}

// --------------------------------------------------------------------------- 2. VTK (.vtu) exporter

/// Which field source inside a [`CaseResult`] to export to VTK `.vtu`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VtkSource {
    /// Automatically pick the richest available spatial field (`Fe` -> `Mag3d` -> `Mag2d` -> `Cfd` -> `Field` -> `Pde`).
    #[default]
    Auto,
    /// Structural / multiphysics / thermal / electrostatic FE meshes (`CaseResult::visuals` + `frames`).
    Fe,
    /// 3D magnetic tetrahedral / surface fields (`CaseResult::mag_3d`).
    Mag3d,
    /// 2D planar or axisymmetric magnetic triangle fields (`CaseResult::mag`).
    Mag2d,
    /// CFD 3D volume or 2D slice fields (`CaseResult::cfd`).
    Cfd,
    /// Generic 3D complex harmonic fields (WBM acoustics / harmonic magnetics, `CaseResult::fields`).
    Field,
    /// 2D finite-element PDE node fields (`pde_field_2d`, `CaseResult::pde_fields`): one frame per time step, mode or frequency.
    Pde,
}

impl VtkSource {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "fe" | "fea" | "mesh" | "structural" | "thermal" | "electro" => Some(Self::Fe),
            "mag3d" | "magnetics3d" => Some(Self::Mag3d),
            "mag2d" | "mag" | "magnetics" | "axi" => Some(Self::Mag2d),
            "cfd" | "flow" | "lbm" => Some(Self::Cfd),
            "field" | "fields" | "wbm" | "acoustics" => Some(Self::Field),
            "pde" | "pde_field" | "pde2d" | "pde_field_2d" => Some(Self::Pde),
            _ => None,
        }
    }
}

/// Options for [`export_vtk`] and [`export_vtu_to_string`].
#[derive(Clone, Debug, Default)]
pub struct VtkOptions {
    /// Spatial field source to export (`VtkSource::Auto` selects automatically).
    pub source: VtkSource,
    /// Frame / frequency index (`None` selects the last frame for transient/static studies, or 0 for fields).
    pub frame: Option<usize>,
    /// Optional component / domain name filter (case-insensitive substring).
    pub domain: Option<String>,
    /// When `true` and multiple frames exist, write `<stem>_0000.vtu`, ... plus a ParaView `.pvd` collection.
    pub all_frames: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct VtkArrayF32 {
    pub(crate) name: String,
    pub(crate) n_comp: usize,
    pub(crate) data: Vec<f32>,
}

#[derive(Clone, Debug)]
pub(crate) struct VtkArrayI32 {
    pub(crate) name: String,
    pub(crate) n_comp: usize,
    pub(crate) data: Vec<i32>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct VtkGrid {
    pub(crate) points: Vec<[f32; 3]>,
    pub(crate) connectivity: Vec<i32>,
    pub(crate) offsets: Vec<i32>,
    pub(crate) types: Vec<u8>,
    pub(crate) point_f32: Vec<VtkArrayF32>,
    pub(crate) point_i32: Vec<VtkArrayI32>,
    pub(crate) cell_f32: Vec<VtkArrayF32>,
    pub(crate) cell_i32: Vec<VtkArrayI32>,
}

const VTK_LINE: u8 = 3;
const VTK_TRIANGLE: u8 = 5;
const VTK_QUAD: u8 = 9;
const VTK_TETRA: u8 = 10;
const VTK_HEXAHEDRON: u8 = 12;

pub(crate) fn sanitize_vtk_name(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_us = false;
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c);
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() { "field".into() } else { out }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&apos;")
}

fn write_f32_ascii(out: &mut String, data: &[f32], per_line: usize) {
    let per_line = per_line.max(1);
    for (i, &v) in data.iter().enumerate() {
        if i % per_line == 0 {
            out.push_str("          ");
        } else {
            out.push(' ');
        }
        if v.is_finite() {
            let _ = write!(out, "{v:.7e}");
        } else {
            out.push_str("nan");
        }
        if (i + 1) % per_line == 0 || i + 1 == data.len() {
            out.push('\n');
        }
    }
}

fn write_i32_ascii(out: &mut String, data: &[i32], per_line: usize) {
    let per_line = per_line.max(1);
    for (i, &v) in data.iter().enumerate() {
        if i % per_line == 0 {
            out.push_str("          ");
        } else {
            out.push(' ');
        }
        let _ = write!(out, "{v}");
        if (i + 1) % per_line == 0 || i + 1 == data.len() {
            out.push('\n');
        }
    }
}

fn write_u8_ascii(out: &mut String, data: &[u8], per_line: usize) {
    let per_line = per_line.max(1);
    for (i, &v) in data.iter().enumerate() {
        if i % per_line == 0 {
            out.push_str("          ");
        } else {
            out.push(' ');
        }
        let _ = write!(out, "{v}");
        if (i + 1) % per_line == 0 || i + 1 == data.len() {
            out.push('\n');
        }
    }
}

impl VtkGrid {
    fn to_vtu_xml(&self) -> Result<String, String> {
        let n_pts = self.points.len();
        let n_cells = self.types.len();
        if n_pts == 0 || n_cells == 0 {
            return Err("VTK grid is empty (0 points or 0 cells)".into());
        }
        let mut out = String::with_capacity(n_pts * 36 + n_cells * 24 + 1024);
        out.push_str("<?xml version=\"1.0\"?>\n");
        out.push_str("<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
        out.push_str("  <UnstructuredGrid>\n");
        let _ = writeln!(out, "    <Piece NumberOfPoints=\"{n_pts}\" NumberOfCells=\"{n_cells}\">");

        // PointData
        if !self.point_f32.is_empty() || !self.point_i32.is_empty() {
            out.push_str("      <PointData>\n");
            for arr in &self.point_f32 {
                if arr.data.len() != n_pts * arr.n_comp {
                    continue;
                }
                let name = xml_escape(&arr.name);
                if arr.n_comp > 1 {
                    let _ = writeln!(
                        out,
                        "        <DataArray type=\"Float32\" Name=\"{name}\" NumberOfComponents=\"{}\" format=\"ascii\">",
                        arr.n_comp
                    );
                } else {
                    let _ = writeln!(out, "        <DataArray type=\"Float32\" Name=\"{name}\" format=\"ascii\">");
                }
                write_f32_ascii(&mut out, &arr.data, if arr.n_comp == 3 { 6 } else { 8 });
                out.push_str("        </DataArray>\n");
            }
            for arr in &self.point_i32 {
                if arr.data.len() != n_pts * arr.n_comp {
                    continue;
                }
                let name = xml_escape(&arr.name);
                if arr.n_comp > 1 {
                    let _ = writeln!(
                        out,
                        "        <DataArray type=\"Int32\" Name=\"{name}\" NumberOfComponents=\"{}\" format=\"ascii\">",
                        arr.n_comp
                    );
                } else {
                    let _ = writeln!(out, "        <DataArray type=\"Int32\" Name=\"{name}\" format=\"ascii\">");
                }
                write_i32_ascii(&mut out, &arr.data, 12);
                out.push_str("        </DataArray>\n");
            }
            out.push_str("      </PointData>\n");
        }

        // CellData
        if !self.cell_f32.is_empty() || !self.cell_i32.is_empty() {
            out.push_str("      <CellData>\n");
            for arr in &self.cell_f32 {
                if arr.data.len() != n_cells * arr.n_comp {
                    continue;
                }
                let name = xml_escape(&arr.name);
                if arr.n_comp > 1 {
                    let _ = writeln!(
                        out,
                        "        <DataArray type=\"Float32\" Name=\"{name}\" NumberOfComponents=\"{}\" format=\"ascii\">",
                        arr.n_comp
                    );
                } else {
                    let _ = writeln!(out, "        <DataArray type=\"Float32\" Name=\"{name}\" format=\"ascii\">");
                }
                write_f32_ascii(&mut out, &arr.data, if arr.n_comp == 3 { 6 } else { 8 });
                out.push_str("        </DataArray>\n");
            }
            for arr in &self.cell_i32 {
                if arr.data.len() != n_cells * arr.n_comp {
                    continue;
                }
                let name = xml_escape(&arr.name);
                if arr.n_comp > 1 {
                    let _ = writeln!(
                        out,
                        "        <DataArray type=\"Int32\" Name=\"{name}\" NumberOfComponents=\"{}\" format=\"ascii\">",
                        arr.n_comp
                    );
                } else {
                    let _ = writeln!(out, "        <DataArray type=\"Int32\" Name=\"{name}\" format=\"ascii\">");
                }
                write_i32_ascii(&mut out, &arr.data, 12);
                out.push_str("        </DataArray>\n");
            }
            out.push_str("      </CellData>\n");
        }

        // Points
        out.push_str("      <Points>\n");
        out.push_str("        <DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">\n");
        let flat_pts: Vec<f32> = self.points.iter().flat_map(|p| *p).collect();
        write_f32_ascii(&mut out, &flat_pts, 6);
        out.push_str("        </DataArray>\n");
        out.push_str("      </Points>\n");

        // Cells
        out.push_str("      <Cells>\n");
        out.push_str("        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n");
        write_i32_ascii(&mut out, &self.connectivity, 12);
        out.push_str("        </DataArray>\n");
        out.push_str("        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n");
        write_i32_ascii(&mut out, &self.offsets, 12);
        out.push_str("        </DataArray>\n");
        out.push_str("        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n");
        write_u8_ascii(&mut out, &self.types, 16);
        out.push_str("        </DataArray>\n");
        out.push_str("      </Cells>\n");

        out.push_str("    </Piece>\n");
        out.push_str("  </UnstructuredGrid>\n");
        out.push_str("</VTKFile>\n");
        Ok(out)
    }
}

fn domain_matches(filter: &Option<String>, name: &str) -> bool {
    match filter {
        None => true,
        Some(q) if q.trim().is_empty() => true,
        Some(q) => name.to_lowercase().contains(&q.trim().to_lowercase()),
    }
}

fn fe_node_pos(snap: &Snapshot, src: NodeSrc, nodes: &[i32], local: usize) -> [f32; 3] {
    let id = nodes.get(local).copied().unwrap_or(0).max(0) as usize;
    match src {
        NodeSrc::Global => snap.nodes.get(id).copied().unwrap_or([0.0; 3]),
        NodeSrc::Mp(m) => snap.mp.get(m).and_then(|v| v.get(id)).map(|p| [p[0], p[1], p[2]]).unwrap_or([0.0; 3]),
    }
}

fn fe_frame_count(res: &CaseResult) -> usize {
    let n = res.frame_count();
    if n > 0 { n } else { res.modes.first().map_or(0, |m| m.frames.len()) }
}

fn fe_frame_at(res: &CaseResult, idx: usize) -> Option<crate::result_store::FrameRef<'_>> {
    if res.frame_count() > 0 {
        res.frame_at(idx)
    } else {
        res.modes.first().and_then(|m| m.frames.get(idx)).map(crate::result_store::FrameRef::Borrowed)
    }
}

fn has_fe_meshes(res: &CaseResult, domain: &Option<String>) -> bool {
    fe_frame_count(res) > 0
        && res.visuals.iter().any(|v| match v {
            Visual::Mesh { nodes, tris, lines, name, .. } => {
                !nodes.is_empty() && (!tris.is_empty() || !lines.is_empty()) && domain_matches(domain, name)
            }
            _ => false,
        })
}

fn build_fe_vtk(
    res: &CaseResult,
    frame_opt: Option<usize>,
    domain: &Option<String>,
) -> Result<(VtkGrid, f64, String), String> {
    let n_frames = fe_frame_count(res);
    if n_frames == 0 {
        return Err("no FE frames stored in this case result".into());
    }
    let fi = frame_opt.unwrap_or(n_frames - 1).min(n_frames - 1);
    let snap_ref = fe_frame_at(res, fi).ok_or_else(|| format!("FE frame {fi} unavailable"))?;
    let ref_snap_ref = fe_frame_at(res, 0).ok_or_else(|| "FE reference frame 0 unavailable".to_string())?;
    let snap: &Snapshot = &snap_ref;
    let ref_snap: &Snapshot = &ref_snap_ref;

    struct MeshPart<'a> {
        src: NodeSrc,
        nodes: &'a [i32],
        tris: &'a [[u32; 3]],
        tri_elem: &'a [u32],
        lines: &'a [[u32; 2]],
        stress: Option<usize>,
        scalar: bool,
        efield: Option<usize>,
    }

    let mut parts: Vec<MeshPart<'_>> = vec![];
    for v in &res.visuals {
        if let Visual::Mesh { src, nodes, tris, tri_elem, lines, name, stress, scalar, efield, .. } = v
            && !nodes.is_empty()
            && (!tris.is_empty() || !lines.is_empty())
            && domain_matches(domain, name)
        {
            parts.push(MeshPart {
                src: *src,
                nodes: nodes.as_slice(),
                tris: tris.as_slice(),
                tri_elem: tri_elem.as_slice(),
                lines: lines.as_slice(),
                stress: *stress,
                scalar: *scalar,
                efield: *efield,
            });
        }
    }
    if parts.is_empty() {
        return Err("no matching FE mesh visuals in this case result".into());
    }

    let has_temp =
        parts.iter().any(|p| matches!(p.src, NodeSrc::Mp(m) if snap.mp.get(m).is_some_and(|v| !v.is_empty())));
    let has_scalar = !snap.field.is_empty() && parts.iter().any(|p| matches!(p.src, NodeSrc::Global) && p.scalar);
    let has_stress = parts.iter().any(|p| p.stress.and_then(|si| snap.stress.get(si)).is_some_and(|v| !v.is_empty()));
    let has_efield = parts.iter().any(|p| p.efield.and_then(|ei| snap.efield.get(ei)).is_some_and(|v| !v.is_empty()));
    let has_plastic = parts.iter().any(|p| p.stress.and_then(|si| snap.plastic.get(si)).is_some_and(|v| !v.is_empty()));

    let mut grid = VtkGrid::default();
    let mut disp_vec: Vec<f32> = vec![];
    let mut disp_mag: Vec<f32> = vec![];
    let mut temp_vals: Vec<f32> = vec![];
    let mut scalar_vals: Vec<f32> = vec![];
    let mut stress_vals: Vec<f32> = vec![];
    let mut efield_vals: Vec<f32> = vec![];
    let mut plastic_vals: Vec<f32> = vec![];
    let mut part_ids: Vec<i32> = vec![];
    let mut offset: i32 = 0;

    for (pi, part) in parts.iter().enumerate() {
        let base_pt = grid.points.len() as i32;
        for local in 0..part.nodes.len() {
            let p = fe_node_pos(snap, part.src, part.nodes, local);
            let p0 = fe_node_pos(ref_snap, part.src, part.nodes, local);
            let u = [p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]];
            grid.points.push(p);
            disp_vec.extend_from_slice(&u);
            disp_mag.push((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt());

            let id = part.nodes[local].max(0) as usize;
            if has_temp {
                let t = match part.src {
                    NodeSrc::Mp(m) => snap.mp.get(m).and_then(|v| v.get(id)).map(|v| v[3]).unwrap_or(f32::NAN),
                    NodeSrc::Global => f32::NAN,
                };
                temp_vals.push(t);
            }
            if has_scalar {
                let s = if matches!(part.src, NodeSrc::Global) && part.scalar {
                    snap.field.get(id).copied().unwrap_or(f32::NAN)
                } else {
                    f32::NAN
                };
                scalar_vals.push(s);
            }
        }

        let part_stress = part.stress.and_then(|si| snap.stress.get(si));
        let part_efield = part.efield.and_then(|ei| snap.efield.get(ei));
        let n_local = part.nodes.len() as u32;

        if !part.tris.is_empty() {
            for (ti, tri) in part.tris.iter().enumerate() {
                if tri[0] >= n_local || tri[1] >= n_local || tri[2] >= n_local {
                    continue;
                }
                grid.connectivity.push(base_pt + tri[0] as i32);
                grid.connectivity.push(base_pt + tri[1] as i32);
                grid.connectivity.push(base_pt + tri[2] as i32);
                offset += 3;
                grid.offsets.push(offset);
                grid.types.push(VTK_TRIANGLE);
                part_ids.push(pi as i32);
                let ei = part.tri_elem.get(ti).copied().unwrap_or(ti as u32) as usize;
                if has_stress {
                    stress_vals.push(part_stress.and_then(|s| s.get(ei).copied()).unwrap_or(0.0));
                }
                if has_efield {
                    efield_vals.push(part_efield.and_then(|e| e.get(ei).copied()).unwrap_or(0.0));
                }
                if has_plastic {
                    plastic_vals.push(
                        part.stress.and_then(|si| snap.plastic.get(si)).and_then(|e| e.get(ei).copied()).unwrap_or(0.0),
                    );
                }
            }
        } else {
            for seg in part.lines {
                if seg[0] >= n_local || seg[1] >= n_local {
                    continue;
                }
                grid.connectivity.push(base_pt + seg[0] as i32);
                grid.connectivity.push(base_pt + seg[1] as i32);
                offset += 2;
                grid.offsets.push(offset);
                grid.types.push(VTK_LINE);
                part_ids.push(pi as i32);
                if has_stress {
                    stress_vals.push(0.0);
                }
                if has_efield {
                    efield_vals.push(0.0);
                }
                if has_plastic {
                    plastic_vals.push(0.0);
                }
            }
        }
    }

    grid.point_f32.push(VtkArrayF32 { name: "displacement".into(), n_comp: 3, data: disp_vec });
    grid.point_f32.push(VtkArrayF32 { name: "displacement_mag".into(), n_comp: 1, data: disp_mag });
    if has_temp {
        grid.point_f32.push(VtkArrayF32 { name: "temperature".into(), n_comp: 1, data: temp_vals });
    }
    if has_scalar {
        let sname =
            if res.field_name.trim().is_empty() { "scalar_field".into() } else { sanitize_vtk_name(&res.field_name) };
        grid.point_f32.push(VtkArrayF32 { name: sname, n_comp: 1, data: scalar_vals });
    }
    if has_stress {
        grid.cell_f32.push(VtkArrayF32 { name: "von_mises_stress_Pa".into(), n_comp: 1, data: stress_vals });
    }
    if has_plastic {
        grid.cell_f32.push(VtkArrayF32 { name: "equivalent_plastic_strain".into(), n_comp: 1, data: plastic_vals });
    }
    if has_efield {
        grid.cell_f32.push(VtkArrayF32 { name: "electric_field_mag_Vm".into(), n_comp: 1, data: efield_vals });
    }
    grid.cell_i32.push(VtkArrayI32 { name: "part_id".into(), n_comp: 1, data: part_ids });

    let note = format!(
        "FE mesh ({} part(s), {} pts, {} cells, frame {}/{}, t = {} s)",
        parts.len(),
        grid.points.len(),
        grid.types.len(),
        fi,
        n_frames,
        crate::model::fmt_num(snap.t)
    );
    Ok((grid, snap.t, note))
}

fn build_mag3d_vtk(dom: &Mag3dDomainViz, frame_opt: Option<usize>) -> Result<(VtkGrid, f64, String), String> {
    if dom.frames.is_empty() {
        return Err(format!("3D magnetic domain '{}' has no frames", dom.comp));
    }
    let fi = frame_opt.unwrap_or(dom.frames.len() - 1).min(dom.frames.len() - 1);
    let fr: &Mag3dFrame = &dom.frames[fi];

    let mut grid = VtkGrid { points: dom.verts.clone(), ..Default::default() };
    let mut offset = 0i32;
    let use_tets = !dom.tets.is_empty();
    if use_tets {
        for tet in &dom.tets {
            for &v in tet {
                grid.connectivity.push(v as i32);
            }
            offset += 4;
            grid.offsets.push(offset);
            grid.types.push(VTK_TETRA);
        }
    } else {
        for tri in &dom.surf_tris {
            for &v in tri {
                grid.connectivity.push(v as i32);
            }
            offset += 3;
            grid.offsets.push(offset);
            grid.types.push(VTK_TRIANGLE);
        }
    }
    let n_pts = grid.points.len();
    let n_cells = grid.types.len();

    let push_scalar = |grid: &mut VtkGrid, name: &str, vals: Vec<f32>| {
        if vals.len() == n_pts {
            grid.point_f32.push(VtkArrayF32 { name: name.into(), n_comp: 1, data: vals });
        } else if vals.len() == n_cells {
            grid.cell_f32.push(VtkArrayF32 { name: name.into(), n_comp: 1, data: vals });
        }
    };
    let push_vec3 = |grid: &mut VtkGrid, name: &str, vx: &[f32], vy: &[f32], vz: &[f32]| {
        if vx.len() != vy.len() || vx.len() != vz.len() || vx.is_empty() {
            return;
        }
        let mut data = Vec::with_capacity(vx.len() * 3);
        for i in 0..vx.len() {
            data.push(vx[i]);
            data.push(vy[i]);
            data.push(vz[i]);
        }
        if vx.len() == n_pts {
            grid.point_f32.push(VtkArrayF32 { name: name.into(), n_comp: 3, data });
        } else if vx.len() == n_cells {
            grid.cell_f32.push(VtkArrayF32 { name: name.into(), n_comp: 3, data });
        }
    };

    if !fr.phi.is_empty() {
        push_scalar(&mut grid, "magnetic_scalar_potential_A", fr.phi.decode());
    }
    let bx = fr.bx.decode();
    let by = fr.by.decode();
    let bz = fr.bz.decode();
    push_vec3(&mut grid, "B_T", &bx, &by, &bz);
    if !fr.bx_im.is_empty() && !fr.by_im.is_empty() && !fr.bz_im.is_empty() {
        let bxi = fr.bx_im.decode();
        let byi = fr.by_im.decode();
        let bzi = fr.bz_im.decode();
        push_vec3(&mut grid, "B_im_T", &bxi, &byi, &bzi);
    }
    if !fr.b_mag.is_empty() {
        push_scalar(&mut grid, "B_mag_T", fr.b_mag.decode());
    }
    if !fr.j_mag.is_empty() {
        push_scalar(&mut grid, "J_mag_Am2", fr.j_mag.decode());
    }
    if !fr.loss_density.is_empty() {
        push_scalar(&mut grid, "loss_density_Wm3", fr.loss_density.decode());
    }
    if dom.elem_region.len() == n_cells {
        grid.cell_i32.push(VtkArrayI32 {
            name: "region_id".into(),
            n_comp: 1,
            data: dom.elem_region.iter().map(|&r| r as i32).collect(),
        });
    }

    let coord = fr.freq.unwrap_or(fr.t);
    let note = format!(
        "3D magnetics '{}' ({} pts, {} {}, frame {}/{})",
        dom.comp,
        n_pts,
        n_cells,
        if use_tets { "tets" } else { "tris" },
        fi,
        dom.frames.len()
    );
    Ok((grid, coord, note))
}

fn build_mag2d_vtk(dom: &MagDomainViz, frame_opt: Option<usize>) -> Result<(VtkGrid, f64, String), String> {
    if dom.frames.is_empty() {
        return Err(format!("2D magnetic domain '{}' has no frames", dom.comp));
    }
    let fi = frame_opt.unwrap_or(dom.frames.len() - 1).min(dom.frames.len() - 1);
    let fr: &MagFrame = &dom.frames[fi];

    let mut grid = VtkGrid { points: dom.nodes.iter().map(|p| [p[0], p[1], 0.0]).collect(), ..Default::default() };
    let mut offset = 0i32;
    for tri in &dom.tris {
        grid.connectivity.push(tri[0] as i32);
        grid.connectivity.push(tri[1] as i32);
        grid.connectivity.push(tri[2] as i32);
        offset += 3;
        grid.offsets.push(offset);
        grid.types.push(VTK_TRIANGLE);
    }
    let n_pts = grid.points.len();
    let n_cells = grid.types.len();

    let pot_name = if dom.axisymmetric { "flux_potential_rAphi" } else { "vector_potential_Az" };
    if fr.potential.len() == n_pts {
        grid.point_f32.push(VtkArrayF32 { name: pot_name.into(), n_comp: 1, data: fr.potential.clone() });
    }
    if fr.potential_im.len() == n_pts {
        grid.point_f32.push(VtkArrayF32 { name: format!("{pot_name}_im"), n_comp: 1, data: fr.potential_im.clone() });
    }
    if fr.bx.len() == n_cells && fr.by.len() == n_cells {
        let mut bvec = Vec::with_capacity(n_cells * 3);
        let mut bmag = Vec::with_capacity(n_cells);
        for i in 0..n_cells {
            bvec.push(fr.bx[i]);
            bvec.push(fr.by[i]);
            bvec.push(0.0);
            bmag.push(fr.bx[i].hypot(fr.by[i]));
        }
        grid.cell_f32.push(VtkArrayF32 { name: "B_T".into(), n_comp: 3, data: bvec });
        let bmag_final = if fr.b_mag.len() == n_cells { fr.b_mag.clone() } else { bmag };
        grid.cell_f32.push(VtkArrayF32 { name: "B_mag_T".into(), n_comp: 1, data: bmag_final });
    }
    if fr.bx_im.len() == n_cells && fr.by_im.len() == n_cells {
        let mut bvec = Vec::with_capacity(n_cells * 3);
        for i in 0..n_cells {
            bvec.push(fr.bx_im[i]);
            bvec.push(fr.by_im[i]);
            bvec.push(0.0);
        }
        grid.cell_f32.push(VtkArrayF32 { name: "B_im_T".into(), n_comp: 3, data: bvec });
    }
    if fr.hx.len() == n_cells && fr.hy.len() == n_cells {
        let mut hvec = Vec::with_capacity(n_cells * 3);
        for i in 0..n_cells {
            hvec.push(fr.hx[i]);
            hvec.push(fr.hy[i]);
            hvec.push(0.0);
        }
        grid.cell_f32.push(VtkArrayF32 { name: "H_Am".into(), n_comp: 3, data: hvec });
    }
    if fr.j_mag.len() == n_cells {
        grid.cell_f32.push(VtkArrayF32 { name: "J_mag_Am2".into(), n_comp: 1, data: fr.j_mag.clone() });
    }
    if fr.loss_density.len() == n_cells {
        grid.cell_f32.push(VtkArrayF32 { name: "loss_density_Wm3".into(), n_comp: 1, data: fr.loss_density.clone() });
    }
    if fr.energy_density.len() == n_cells {
        grid.cell_f32.push(VtkArrayF32 {
            name: "energy_density_Jm3".into(),
            n_comp: 1,
            data: fr.energy_density.clone(),
        });
    }
    if dom.elem_region.len() == n_cells {
        grid.cell_i32.push(VtkArrayI32 {
            name: "region_id".into(),
            n_comp: 1,
            data: dom.elem_region.iter().map(|&r| r as i32).collect(),
        });
    }

    let coord = fr.freq.unwrap_or(fr.t);
    let kind = if dom.axisymmetric { "2D axisymmetric magnetics" } else { "2D planar magnetics" };
    let note = format!("{kind} '{}' ({} pts, {} tris, frame {}/{})", dom.comp, n_pts, n_cells, fi, dom.frames.len());
    Ok((grid, coord, note))
}

fn build_cfd_vol_vtk(
    dom: &DomainViz,
    fr: &FieldFrame,
    vol: &VolFrame,
    fi: usize,
) -> Result<(VtkGrid, f64, String), String> {
    let [nx, ny, nz] = vol.n;
    if nx == 0 || ny == 0 || nz == 0 {
        return Err(format!("CFD volume '{}' has zero dimensions", dom.comp));
    }
    let lo = fr.lo(dom.axes);
    let sx = if dom.size[0] > 0.0 { dom.size[0] } else { dom.cells[0] as f64 * dom.dx };
    let sy = if dom.size[1] > 0.0 { dom.size[1] } else { dom.cells[1] as f64 * dom.dx };
    let sz = if dom.size[2] > 0.0 { dom.size[2] } else { dom.cells[2] as f64 * dom.dx };
    let (dx, dy, dz) = (sx / nx as f64, sy / ny as f64, sz / nz as f64);

    let (px, py, pz) = (nx + 1, ny + 1, nz + 1);
    let mut grid = VtkGrid::default();
    grid.points.reserve(px * py * pz);
    for k in 0..pz {
        let z = (lo[2] + k as f64 * dz) as f32;
        for j in 0..py {
            let y = (lo[1] + j as f64 * dy) as f32;
            for i in 0..px {
                let x = (lo[0] + i as f64 * dx) as f32;
                grid.points.push([x, y, z]);
            }
        }
    }

    let vid = |i: usize, j: usize, k: usize| -> i32 { ((k * py + j) * px + i) as i32 };
    let n_cells = nx * ny * nz;
    grid.connectivity.reserve(n_cells * 8);
    grid.offsets.reserve(n_cells);
    grid.types.reserve(n_cells);
    let mut offset = 0i32;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                // VTK_HEXAHEDRON vertex order
                grid.connectivity.push(vid(i, j, k));
                grid.connectivity.push(vid(i + 1, j, k));
                grid.connectivity.push(vid(i + 1, j + 1, k));
                grid.connectivity.push(vid(i, j + 1, k));
                grid.connectivity.push(vid(i, j, k + 1));
                grid.connectivity.push(vid(i + 1, j, k + 1));
                grid.connectivity.push(vid(i + 1, j + 1, k + 1));
                grid.connectivity.push(vid(i, j + 1, k + 1));
                offset += 8;
                grid.offsets.push(offset);
                grid.types.push(VTK_HEXAHEDRON);
            }
        }
    }

    let ux = vol.ux.decode();
    let uy = vol.uy.decode();
    let uz = vol.uz.decode();
    if ux.len() == n_cells && uy.len() == n_cells && uz.len() == n_cells {
        let mut vel = Vec::with_capacity(n_cells * 3);
        let mut spd = Vec::with_capacity(n_cells);
        for i in 0..n_cells {
            vel.push(ux[i]);
            vel.push(uy[i]);
            vel.push(uz[i]);
            spd.push((ux[i] * ux[i] + uy[i] * uy[i] + uz[i] * uz[i]).sqrt());
        }
        grid.cell_f32.push(VtkArrayF32 { name: "velocity_ms".into(), n_comp: 3, data: vel });
        grid.cell_f32.push(VtkArrayF32 { name: "speed_ms".into(), n_comp: 1, data: spd });
    }
    let p = vol.p.decode();
    if p.len() == n_cells {
        grid.cell_f32.push(VtkArrayF32 { name: "pressure_Pa".into(), n_comp: 1, data: p });
    }
    if !vol.temp.is_empty() {
        let t = vol.temp.decode();
        if t.len() == n_cells {
            grid.cell_f32.push(VtkArrayF32 { name: "temperature_K".into(), n_comp: 1, data: t });
        }
    }
    if vol.solid.len() == n_cells {
        grid.cell_f32.push(VtkArrayF32 {
            name: "solid_fraction".into(),
            n_comp: 1,
            data: vol.solid.iter().map(|&s| s as f32 / 255.0).collect(),
        });
    }
    for (ei, qf) in vol.extra.iter().enumerate() {
        let vals = qf.decode();
        if vals.len() == n_cells {
            let name = dom.extras.get(ei).map(|m| sanitize_vtk_name(&m.name)).unwrap_or_else(|| format!("extra_{ei}"));
            grid.cell_f32.push(VtkArrayF32 { name, n_comp: 1, data: vals });
        }
    }

    let note = format!(
        "CFD 3D volume '{}' ({nx}x{ny}x{nz} hex cells, frame {}/{}, t = {} s)",
        dom.comp,
        fi,
        dom.frames.len(),
        crate::model::fmt_num(fr.t)
    );
    Ok((grid, fr.t, note))
}

fn build_cfd_vtk(dom: &DomainViz, frame_opt: Option<usize>) -> Result<(VtkGrid, f64, String), String> {
    if dom.frames.is_empty() {
        return Err(format!("CFD domain '{}' has no frames", dom.comp));
    }
    let fi = frame_opt.unwrap_or(dom.frames.len() - 1).min(dom.frames.len() - 1);
    let fr: &FieldFrame = &dom.frames[fi];

    if let Some(vol) = fr.vol.as_deref()
        && vol.n[0] > 0
        && vol.n[1] > 0
        && vol.n[2] > 0
    {
        return build_cfd_vol_vtk(dom, fr, vol, fi);
    }

    let (w, h) = (fr.w, fr.h);
    if w == 0 || h == 0 {
        return Err(format!("CFD plane '{}' frame {fi} is empty", dom.comp));
    }
    let (da, db) = (dom.extent[0] / w as f64, dom.extent[1] / h as f64);
    let plane_n = fr.lo_n + dom.plane_at;
    let [ax_a, ax_b, ax_n] = dom.axes;

    let mut grid = VtkGrid::default();
    grid.points.reserve((w + 1) * (h + 1));
    for j in 0..=h {
        let vb = fr.origin[1] + j as f64 * db;
        for i in 0..=w {
            let va = fr.origin[0] + i as f64 * da;
            let mut pt = [0.0f32; 3];
            pt[ax_a.min(2)] = va as f32;
            pt[ax_b.min(2)] = vb as f32;
            pt[ax_n.min(2)] = plane_n as f32;
            grid.points.push(pt);
        }
    }

    let n_cells = w * h;
    let stride = (w + 1) as i32;
    let mut offset = 0i32;
    for j in 0..h as i32 {
        for i in 0..w as i32 {
            let p0 = j * stride + i;
            let p1 = p0 + 1;
            let p2 = p1 + stride;
            let p3 = p0 + stride;
            grid.connectivity.extend_from_slice(&[p0, p1, p2, p3]);
            offset += 4;
            grid.offsets.push(offset);
            grid.types.push(VTK_QUAD);
        }
    }

    if fr.ua.len() == n_cells && fr.ub.len() == n_cells {
        let un = fr.normal();
        let mut vel = Vec::with_capacity(n_cells * 3);
        for i in 0..n_cells {
            let mut v = [0.0f32; 3];
            v[ax_a.min(2)] = fr.ua[i];
            v[ax_b.min(2)] = fr.ub[i];
            v[ax_n.min(2)] = un[i];
            vel.extend_from_slice(&v);
        }
        grid.cell_f32.push(VtkArrayF32 { name: "velocity_ms".into(), n_comp: 3, data: vel });
        grid.cell_f32.push(VtkArrayF32 { name: "speed_ms".into(), n_comp: 1, data: fr.speed() });
        grid.cell_f32.push(VtkArrayF32 { name: "vorticity_1s".into(), n_comp: 1, data: fr.vorticity(dom.extent) });
    }
    if fr.p.len() == n_cells {
        grid.cell_f32.push(VtkArrayF32 { name: "pressure_Pa".into(), n_comp: 1, data: fr.p.clone() });
    }
    if fr.temp.len() == n_cells {
        grid.cell_f32.push(VtkArrayF32 { name: "temperature_K".into(), n_comp: 1, data: fr.temp.clone() });
    }
    if fr.solid.len() == n_cells {
        grid.cell_f32.push(VtkArrayF32 {
            name: "solid_fraction".into(),
            n_comp: 1,
            data: fr.solid.iter().map(|&s| s as f32 / 255.0).collect(),
        });
    }
    for (ei, ep) in fr.extra.iter().enumerate() {
        if ep.v.len() == n_cells {
            let name = dom.extras.get(ei).map(|m| sanitize_vtk_name(&m.name)).unwrap_or_else(|| format!("extra_{ei}"));
            grid.cell_f32.push(VtkArrayF32 { name, n_comp: 1, data: ep.v.clone() });
        }
    }

    let note = format!(
        "CFD 2D slice '{}' ({w}x{h} quad cells, frame {}/{}, t = {} s)",
        dom.comp,
        fi,
        dom.frames.len(),
        crate::model::fmt_num(fr.t)
    );
    Ok((grid, fr.t, note))
}

fn pde_usable(f: &crate::pde::field2d::PdeFieldViz) -> bool {
    !f.frames.is_empty()
        && !f.tris.is_empty()
        && f.nodes.len() >= 3
        && f.frames.iter().all(|fr| fr.values.len() == f.nodes.len())
}

/// One frame (time step, mode or frequency) of a 2D PDE node field on its display triangles; the
/// frame value is the time [s], the mode number or the frequency [Hz] by `PdeFieldViz::axis`.
fn build_pde_vtk(
    fld: &crate::pde::field2d::PdeFieldViz,
    frame: Option<usize>,
) -> Result<(VtkGrid, f64, String), String> {
    if !pde_usable(fld) {
        return Err(format!("PDE field '{}' has no mesh or values", fld.comp));
    }
    let fi = frame.unwrap_or(0).min(fld.frames.len() - 1);
    let fr = &fld.frames[fi];
    let mut grid = VtkGrid { points: fld.nodes.iter().map(|p| [p[0], p[1], 0.0]).collect(), ..Default::default() };
    let n = fld.nodes.len() as u32;
    let mut offset = 0i32;
    for tri in fld.tris.iter().filter(|t| t.iter().all(|&i| i < n)) {
        for &i in tri {
            grid.connectivity.push(i as i32);
        }
        offset += 3;
        grid.offsets.push(offset);
        grid.types.push(VTK_TRIANGLE);
    }
    let name = if fld.field.is_empty() { "u".to_string() } else { sanitize_vtk_name(&fld.field) };
    grid.point_f32.push(VtkArrayF32 { name, n_comp: 1, data: fr.values.clone() });
    let what = match fld.axis.as_str() {
        "t" => format!("t = {} s", crate::model::fmt_num(fr.t)),
        "mode" => format!("mode {}", fr.t as i64),
        "f" => format!("f = {} Hz", crate::model::fmt_num(fr.t)),
        _ => "static".to_string(),
    };
    let note = format!(
        "2D PDE field '{}: {}' [{}] ({} nodes, {} tris, frame {}/{}, {})",
        fld.comp,
        fld.field,
        fld.unit,
        grid.points.len(),
        grid.types.len(),
        fi + 1,
        fld.frames.len(),
        what
    );
    Ok((grid, fr.t, note))
}

fn build_field_result_vtk(fld: &FieldResult, freq_opt: Option<usize>) -> Result<(VtkGrid, f64, String), String> {
    if fld.verts.is_empty() || fld.tris.is_empty() || fld.values.is_empty() {
        return Err(format!("field '{}' has no mesh or values", fld.name));
    }
    let fi = freq_opt.unwrap_or(0).min(fld.values.len() - 1);
    let freq = fld.freqs.get(fi).copied().unwrap_or(fi as f64);
    let vals = &fld.values[fi];

    let mut grid = VtkGrid { points: fld.verts.clone(), ..Default::default() };
    let mut offset = 0i32;
    for tri in &fld.tris {
        grid.connectivity.push(tri[0] as i32);
        grid.connectivity.push(tri[1] as i32);
        grid.connectivity.push(tri[2] as i32);
        offset += 3;
        grid.offsets.push(offset);
        grid.types.push(VTK_TRIANGLE);
    }
    let base = sanitize_vtk_name(&fld.name);
    if vals.len() == grid.points.len() {
        grid.point_f32.push(VtkArrayF32 {
            name: format!("{base}_re"),
            n_comp: 1,
            data: vals.iter().map(|v| v[0]).collect(),
        });
        grid.point_f32.push(VtkArrayF32 {
            name: format!("{base}_im"),
            n_comp: 1,
            data: vals.iter().map(|v| v[1]).collect(),
        });
        grid.point_f32.push(VtkArrayF32 {
            name: format!("{base}_mag"),
            n_comp: 1,
            data: vals.iter().map(|v| v[0].hypot(v[1])).collect(),
        });
        grid.point_f32.push(VtkArrayF32 {
            name: format!("{base}_phase_deg"),
            n_comp: 1,
            data: vals.iter().map(|v| v[1].atan2(v[0]).to_degrees()).collect(),
        });
    }
    if fld.kinds.len() == grid.types.len() {
        grid.cell_i32.push(VtkArrayI32 {
            name: "surface_kind".into(),
            n_comp: 1,
            data: fld.kinds.iter().map(|&k| k as i32).collect(),
        });
    }

    let note = format!(
        "3D field '{}: {}' ({} pts, {} tris, freq index {}/{}, f = {} Hz)",
        fld.comp,
        fld.name,
        grid.points.len(),
        grid.types.len(),
        fi,
        fld.values.len(),
        crate::model::fmt_num(freq)
    );
    Ok((grid, freq, note))
}

pub(crate) fn resolve_vtk_source(res: &CaseResult, opts: &VtkOptions) -> Result<VtkSource, String> {
    if opts.source != VtkSource::Auto {
        return Ok(opts.source);
    }
    if has_fe_meshes(res, &opts.domain) {
        return Ok(VtkSource::Fe);
    }
    if res
        .mag_3d
        .as_ref()
        .is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty() && domain_matches(&opts.domain, &d.comp)))
    {
        return Ok(VtkSource::Mag3d);
    }
    if res
        .mag
        .as_ref()
        .is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty() && domain_matches(&opts.domain, &d.comp)))
    {
        return Ok(VtkSource::Mag2d);
    }
    if res
        .cfd
        .as_ref()
        .is_some_and(|c| c.domains.iter().any(|d| !d.frames.is_empty() && domain_matches(&opts.domain, &d.comp)))
    {
        return Ok(VtkSource::Cfd);
    }
    if res.fields.iter().any(|f| {
        !f.values.is_empty()
            && !f.tris.is_empty()
            && (domain_matches(&opts.domain, &f.comp) || domain_matches(&opts.domain, &f.name))
    }) {
        return Ok(VtkSource::Field);
    }
    if res.pde_fields.iter().any(|f| pde_usable(f) && domain_matches(&opts.domain, &f.comp)) {
        return Ok(VtkSource::Pde);
    }
    Err("this case result contains no spatial FE, magnetics, CFD, PDE, or 3D acoustic/harmonic fields to export as VTK"
        .into())
}

pub(crate) fn vtk_frame_count(res: &CaseResult, src: VtkSource, domain: &Option<String>) -> usize {
    match src {
        VtkSource::Fe => fe_frame_count(res),
        VtkSource::Mag3d => res
            .mag_3d
            .as_ref()
            .and_then(|m| m.domains.iter().find(|d| !d.frames.is_empty() && domain_matches(domain, &d.comp)))
            .map(|d| d.frames.len())
            .unwrap_or(0),
        VtkSource::Mag2d => res
            .mag
            .as_ref()
            .and_then(|m| m.domains.iter().find(|d| !d.frames.is_empty() && domain_matches(domain, &d.comp)))
            .map(|d| d.frames.len())
            .unwrap_or(0),
        VtkSource::Cfd => res
            .cfd
            .as_ref()
            .and_then(|c| c.domains.iter().find(|d| !d.frames.is_empty() && domain_matches(domain, &d.comp)))
            .map(|d| d.frames.len())
            .unwrap_or(0),
        VtkSource::Field => res
            .fields
            .iter()
            .find(|f| {
                !f.values.is_empty()
                    && !f.tris.is_empty()
                    && (domain_matches(domain, &f.comp) || domain_matches(domain, &f.name))
            })
            .map(|f| f.values.len())
            .unwrap_or(0),
        VtkSource::Pde => res
            .pde_fields
            .iter()
            .find(|f| pde_usable(f) && domain_matches(domain, &f.comp))
            .map(|f| f.frames.len())
            .unwrap_or(0),
        VtkSource::Auto => 0,
    }
}

pub(crate) fn build_vtk_grid_for(
    res: &CaseResult,
    src: VtkSource,
    frame: Option<usize>,
    domain: &Option<String>,
) -> Result<(VtkGrid, f64, String), String> {
    match src {
        VtkSource::Fe => build_fe_vtk(res, frame, domain),
        VtkSource::Mag3d => {
            let dom = res
                .mag_3d
                .as_ref()
                .and_then(|m| m.domains.iter().find(|d| !d.frames.is_empty() && domain_matches(domain, &d.comp)))
                .ok_or_else(|| "no matching 3D magnetic domain in this case result".to_string())?;
            build_mag3d_vtk(dom, frame)
        }
        VtkSource::Mag2d => {
            let dom = res
                .mag
                .as_ref()
                .and_then(|m| m.domains.iter().find(|d| !d.frames.is_empty() && domain_matches(domain, &d.comp)))
                .ok_or_else(|| "no matching 2D / axisymmetric magnetic domain in this case result".to_string())?;
            build_mag2d_vtk(dom, frame)
        }
        VtkSource::Cfd => {
            let dom = res
                .cfd
                .as_ref()
                .and_then(|c| c.domains.iter().find(|d| !d.frames.is_empty() && domain_matches(domain, &d.comp)))
                .ok_or_else(|| "no matching CFD domain in this case result".to_string())?;
            build_cfd_vtk(dom, frame)
        }
        VtkSource::Field => {
            let fld = res
                .fields
                .iter()
                .find(|f| {
                    !f.values.is_empty()
                        && !f.tris.is_empty()
                        && (domain_matches(domain, &f.comp) || domain_matches(domain, &f.name))
                })
                .ok_or_else(|| "no matching 3D complex field in this case result".to_string())?;
            build_field_result_vtk(fld, frame)
        }
        VtkSource::Pde => {
            let fld = res
                .pde_fields
                .iter()
                .find(|f| pde_usable(f) && domain_matches(domain, &f.comp))
                .ok_or_else(|| "no matching 2D PDE field in this case result".to_string())?;
            build_pde_vtk(fld, frame)
        }
        VtkSource::Auto => unreachable!(),
    }
}

/// Renders one frame of a [`CaseResult`]'s spatial fields to a VTK XML UnstructuredGrid (`.vtu`)
/// string, returning `(xml, description)`.
pub fn export_vtu_to_string(result: &CaseResult, opts: &VtkOptions) -> Result<(String, String), String> {
    let src = resolve_vtk_source(result, opts)?;
    let (grid, _, note) = build_vtk_grid_for(result, src, opts.frame, &opts.domain)?;
    let xml = grid.to_vtu_xml()?;
    Ok((xml, note))
}

/// Writes spatial fields from a [`CaseResult`] to a VTK XML UnstructuredGrid `.vtu` file.
///
/// When `opts.all_frames` is `true` and multiple frames exist, writes `<stem>_0000.vtu`,
/// `<stem>_0001.vtu`, ... alongside a ParaView `.pvd` collection file at `<stem>.pvd` (or `path`
/// if `path` ends with `.pvd`).
pub fn export_vtk(path: &Path, result: &CaseResult, opts: &VtkOptions) -> Result<ExportSummary, String> {
    let src = resolve_vtk_source(result, opts)?;
    let n_frames = vtk_frame_count(result, src, &opts.domain);
    if opts.all_frames && n_frames > 1 {
        let dir = path.parent().unwrap_or_else(|| Path::new(""));
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("field");
        let pvd_path = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pvd")) {
            path.to_path_buf()
        } else {
            dir.join(format!("{stem}.pvd"))
        };
        let mut pvd = String::new();
        pvd.push_str("<?xml version=\"1.0\"?>\n");
        pvd.push_str("<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
        pvd.push_str("  <Collection>\n");
        let mut total_bytes = 0usize;
        let mut extra_files = Vec::with_capacity(n_frames);
        for fi in 0..n_frames {
            let (grid, coord, _) = build_vtk_grid_for(result, src, Some(fi), &opts.domain)?;
            let xml = grid.to_vtu_xml()?;
            let fname = format!("{stem}_{fi:04}.vtu");
            let fpath = dir.join(&fname);
            total_bytes += write_text_file(&fpath, &xml)?;
            extra_files.push(fpath);
            let _ = writeln!(pvd, "    <DataSet timestep=\"{coord:.9e}\" part=\"0\" file=\"{}\"/>", xml_escape(&fname));
        }
        pvd.push_str("  </Collection>\n");
        pvd.push_str("</VTKFile>\n");
        total_bytes += write_text_file(&pvd_path, &pvd)?;
        return Ok(ExportSummary {
            path: pvd_path,
            format: ExportFormat::Vtu,
            bytes: total_bytes,
            records: n_frames,
            note: format!("ParaView collection ({n_frames} .vtu frames)"),
            extra_files,
        });
    }

    let (grid, _, note) = build_vtk_grid_for(result, src, opts.frame, &opts.domain)?;
    let n_cells = grid.types.len();
    let xml = grid.to_vtu_xml()?;
    let bytes = write_text_file(path, &xml)?;
    Ok(ExportSummary {
        path: path.to_path_buf(),
        format: ExportFormat::Vtu,
        bytes,
        records: n_cells,
        note,
        extra_files: vec![],
    })
}

/// Writes spatial fields and `FieldData` from a [`CaseResult`] to a compressed ParaView VTKHDF 2.1 file (`.vtkhdf`, `.h5`, `.hdf5`).
pub fn export_vtkhdf(path: &Path, result: &CaseResult, opts: &VtkOptions) -> Result<ExportSummary, String> {
    crate::hdf5::export_vtkhdf(path, result, opts)
}

// --------------------------------------------------------------------------- 3. Touchstone (.s1p / .s2p) exporter

/// Network parameter kind in a Touchstone v1.1 option line (`S`, `Z`, `Y`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TouchstoneParam {
    #[default]
    S,
    Z,
    Y,
}

impl TouchstoneParam {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "S" => Some(Self::S),
            "Z" => Some(Self::Z),
            "Y" => Some(Self::Y),
            _ => None,
        }
    }
    pub fn code(self) -> &'static str {
        match self {
            Self::S => "S",
            Self::Z => "Z",
            Self::Y => "Y",
        }
    }
}

/// Complex number representation in a Touchstone v1.1 file (`RI`, `MA`, `DB`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TouchstoneFormat {
    /// Real and imaginary parts.
    #[default]
    Ri,
    /// Magnitude and angle in degrees.
    Ma,
    /// Magnitude in dB (`20 log10 |x|`) and angle in degrees.
    Db,
}

impl TouchstoneFormat {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "RI" => Some(Self::Ri),
            "MA" => Some(Self::Ma),
            "DB" => Some(Self::Db),
            _ => None,
        }
    }
    pub fn code(self) -> &'static str {
        match self {
            Self::Ri => "RI",
            Self::Ma => "MA",
            Self::Db => "DB",
        }
    }
    fn pair(self, c: Complex64) -> (f64, f64) {
        match self {
            Self::Ri => (c.re, c.im),
            Self::Ma => (c.norm(), c.arg().to_degrees()),
            Self::Db => (20.0 * c.norm().max(1e-300).log10(), c.arg().to_degrees()),
        }
    }
}

/// Frequency multiplier in a Touchstone v1.1 option line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TouchstoneFreqUnit {
    #[default]
    Hz,
    Khz,
    Mhz,
    Ghz,
}

impl TouchstoneFreqUnit {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "HZ" => Some(Self::Hz),
            "KHZ" => Some(Self::Khz),
            "MHZ" => Some(Self::Mhz),
            "GHZ" => Some(Self::Ghz),
            _ => None,
        }
    }
    pub fn code(self) -> &'static str {
        match self {
            Self::Hz => "HZ",
            Self::Khz => "KHZ",
            Self::Mhz => "MHZ",
            Self::Ghz => "GHZ",
        }
    }
    pub fn scale(self) -> f64 {
        match self {
            Self::Hz => 1.0,
            Self::Khz => 1e3,
            Self::Mhz => 1e6,
            Self::Ghz => 1e9,
        }
    }
}

/// Options for [`export_touchstone`] and [`export_touchstone_to_string`].
#[derive(Clone, Debug)]
pub struct TouchstoneOptions {
    /// Reference impedance $Z_0$ [Ω] (default `50.0`).
    pub z0: f64,
    /// Parameter type: `S` (default), `Z` (normalized to `z0`), or `Y` (normalized to `1/z0`).
    pub param: TouchstoneParam,
    /// Value format: `RI` (default), `MA`, or `DB`.
    pub format: TouchstoneFormat,
    /// Frequency unit in option line (`HZ`, `KHZ`, `MHZ`, `GHZ`).
    pub freq_unit: TouchstoneFreqUnit,
    /// Force 1-port (`.s1p`) or 2-port (`.s2p`); `None` chooses automatically from available probes/channels.
    pub ports: Option<usize>,
    /// Optional component name filter for Port 1 impedance probe (`el_zprobe`) or 1-port response channel.
    pub probe: Option<String>,
    /// Optional component name filter for Port 2 impedance probe (`el_zprobe`) in 2-port export.
    pub port2_probe: Option<String>,
    /// Optional component/channel name for $S_{21}$ forward transfer function in 2-port export.
    pub s21_channel: Option<String>,
    /// Optional reference component/channel name so transfer function is formed as $H(f) = X_{\text{out}}(f) / X_{\text{ref}}(f)$.
    pub ref_channel: Option<String>,
    /// When `true` in 2-port mode and $S_{12}$ is not separately available, assume reciprocity ($S_{12} = S_{21}$).
    pub reciprocal: bool,
}

impl Default for TouchstoneOptions {
    fn default() -> Self {
        Self {
            z0: 50.0,
            param: TouchstoneParam::S,
            format: TouchstoneFormat::Ri,
            freq_unit: TouchstoneFreqUnit::Hz,
            ports: None,
            probe: None,
            port2_probe: None,
            s21_channel: None,
            ref_channel: None,
            reciprocal: false,
        }
    }
}

#[derive(Clone)]
struct ComplexSpectrum {
    comp: String,
    label: String,
    unit: String,
    is_impedance: bool,
    freq: Vec<f64>,
    vals: Vec<Complex64>,
}

/// Reconstructs complex spectra from amplitude + phase pairs in `res.spectra`.
///
/// Handles both:
/// * `el_zprobe` impedance pairs: `"|Z|"` [Ω] + `"Z phase"` [deg]
/// * AC sweep / FRF pairs: `"<label> amplitude"` + `"<label> phase"` [deg]
fn extract_complex_spectra(spectra: &[Spectrum]) -> Vec<ComplexSpectrum> {
    let mut out = vec![];
    // 1. Impedance probes (`|Z|` + `Z phase`)
    for sp in spectra {
        if sp.name == "|Z|" && !sp.freq.is_empty() {
            let ph = spectra.iter().find(|q| q.comp == sp.comp && q.name == "Z phase" && q.freq.len() == sp.freq.len());
            let vals: Vec<Complex64> = sp
                .data
                .iter()
                .enumerate()
                .map(|(i, &mag)| {
                    let deg = ph.and_then(|p| p.data.get(i).copied()).unwrap_or(0.0);
                    Complex64::from_polar(mag, deg.to_radians())
                })
                .collect();
            out.push(ComplexSpectrum {
                comp: sp.comp.clone(),
                label: "Z".into(),
                unit: sp.unit.clone(),
                is_impedance: true,
                freq: sp.freq.clone(),
                vals,
            });
        }
    }
    // 2. General `<base> amplitude` + `<base> phase` pairs
    for sp in spectra {
        if let Some(base) = sp.name.strip_suffix(" amplitude")
            && !sp.freq.is_empty()
        {
            let ph_name = format!("{base} phase");
            if let Some(ph) =
                spectra.iter().find(|q| q.comp == sp.comp && q.name == ph_name && q.freq.len() == sp.freq.len())
            {
                let vals: Vec<Complex64> = sp
                    .data
                    .iter()
                    .zip(&ph.data)
                    .map(|(&mag, &deg)| Complex64::from_polar(mag, deg.to_radians()))
                    .collect();
                out.push(ComplexSpectrum {
                    comp: sp.comp.clone(),
                    label: base.to_string(),
                    unit: sp.unit.clone(),
                    is_impedance: false,
                    freq: sp.freq.clone(),
                    vals,
                });
            }
        }
    }
    out
}

fn match_cspec<'a>(list: &'a [ComplexSpectrum], query: &str) -> Option<&'a ComplexSpectrum> {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return None;
    }
    // Exact component name match first, then substring on comp / full label
    list.iter()
        .find(|s| s.comp.to_lowercase() == q)
        .or_else(|| list.iter().find(|s| format!("{}: {}", s.comp, s.label).to_lowercase() == q))
        .or_else(|| {
            list.iter().find(|s| {
                s.comp.to_lowercase().contains(&q) || format!("{}: {}", s.comp, s.label).to_lowercase().contains(&q)
            })
        })
}

fn z_to_s11(z: Complex64, z0: f64) -> Complex64 {
    let z0c = Complex64::new(z0, 0.0);
    let denom = z + z0c;
    if denom.norm() < 1e-30 { Complex64::new(1.0, 0.0) } else { (z - z0c) / denom }
}

/// Converts a 2x2 S-parameter matrix `[s11, s21, s12, s22]` to Touchstone-normalized Z or Y
/// parameters (`z = (I + S)(I - S)^-1`, `y = (I - S)(I + S)^-1`).
fn s2x2_convert(s: [Complex64; 4], param: TouchstoneParam) -> [Complex64; 4] {
    let [s11, s21, s12, s22] = s;
    let one = Complex64::new(1.0, 0.0);
    let two = Complex64::new(2.0, 0.0);
    match param {
        TouchstoneParam::S => s,
        TouchstoneParam::Z => {
            let det = (one - s11) * (one - s22) - s12 * s21;
            if det.norm() < 1e-30 {
                return [
                    Complex64::new(1e12, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(1e12, 0.0),
                ];
            }
            let z11 = ((one + s11) * (one - s22) + s12 * s21) / det;
            let z21 = (two * s21) / det;
            let z12 = (two * s12) / det;
            let z22 = ((one - s11) * (one + s22) + s12 * s21) / det;
            [z11, z21, z12, z22]
        }
        TouchstoneParam::Y => {
            let det = (one + s11) * (one + s22) - s12 * s21;
            if det.norm() < 1e-30 {
                return [
                    Complex64::new(1e12, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(1e12, 0.0),
                ];
            }
            let y11 = ((one - s11) * (one + s22) + s12 * s21) / det;
            let y21 = (-two * s21) / det;
            let y12 = (-two * s12) / det;
            let y22 = ((one + s11) * (one - s22) + s12 * s21) / det;
            [y11, y21, y12, y22]
        }
    }
}

/// Formats frequency-domain impedance (`el_zprobe`) or AC transfer/reflection spectra from a
/// [`CaseResult`] into a standard Touchstone v1.1 (`.s1p` or `.s2p`) string.
///
/// Returns `(touchstone_text, n_ports, n_frequencies)`.
pub fn export_touchstone_to_string(
    result: &CaseResult,
    opts: &TouchstoneOptions,
) -> Result<(String, usize, usize), String> {
    if !(opts.z0.is_finite() && opts.z0 > 0.0) {
        return Err(format!("Touchstone reference impedance Z0 must be positive (got {})", opts.z0));
    }
    let all = extract_complex_spectra(&result.spectra);
    if all.is_empty() {
        return Err("no frequency-domain impedance (el_zprobe) or complex amplitude/phase spectra found in this case result; run a Steady State (Frequency) study first".into());
    }
    let zprobes: Vec<&ComplexSpectrum> = all.iter().filter(|s| s.is_impedance).collect();
    let others: Vec<&ComplexSpectrum> = all.iter().filter(|s| !s.is_impedance).collect();

    let n_ports = match opts.ports {
        Some(1) => 1,
        Some(2) => 2,
        Some(p) => return Err(format!("Touchstone exporter supports 1-port (.s1p) and 2-port (.s2p) files (got {p})")),
        None => {
            if opts.port2_probe.is_some() || opts.s21_channel.is_some() || zprobes.len() >= 2 {
                2
            } else {
                1
            }
        }
    };

    let ref_spec: Option<&ComplexSpectrum> = opts.ref_channel.as_deref().and_then(|q| match_cspec(&all, q));
    if opts.ref_channel.is_some() && ref_spec.is_none() {
        return Err(format!(
            "Touchstone reference channel '{}' not found in spectra",
            opts.ref_channel.as_deref().unwrap_or("")
        ));
    }

    let mut out = String::new();
    let _ = writeln!(out, "! OpenMultiPhysics Touchstone v1.1 export");
    let _ = writeln!(out, "! Case: {}", result.case_name);
    let _ = writeln!(
        out,
        "! Ports: {n_ports}, Parameter: {}, Format: {}, R = {} Ohm",
        opts.param.code(),
        opts.format.code(),
        opts.z0
    );
    if matches!(opts.param, TouchstoneParam::Z | TouchstoneParam::Y) {
        let _ = writeln!(out, "! Note: per Touchstone v1.1, Z and Y values are normalized to R = {} Ohm", opts.z0);
    }

    let f_scale = opts.freq_unit.scale();
    let opt_line = format!("# {} {} {} R {}", opts.freq_unit.code(), opts.param.code(), opts.format.code(), opts.z0);

    if n_ports == 1 {
        let p1 = if let Some(q) = opts.probe.as_deref() {
            match_cspec(&all, q).ok_or_else(|| format!("Touchstone probe/channel '{q}' not found in spectra"))?
        } else if let Some(&zp) = zprobes.first() {
            zp
        } else {
            others[0]
        };

        let _ = writeln!(
            out,
            "! Port 1 source: {}: {} [{}]{}",
            p1.comp,
            p1.label,
            p1.unit,
            if p1.is_impedance { " (el_zprobe impedance)" } else { " (AC complex response)" }
        );
        if let Some(rf) = ref_spec {
            let _ = writeln!(out, "! Reference denominator: {}: {} [{}]", rf.comp, rf.label, rf.unit);
        }
        let _ = writeln!(out, "{opt_line}");

        let mut rows: Vec<(f64, Complex64)> = Vec::with_capacity(p1.freq.len());
        for (i, &f) in p1.freq.iter().enumerate() {
            if !f.is_finite() || f < 0.0 {
                continue;
            }
            let raw = p1.vals[i];
            let val = if p1.is_impedance {
                match opts.param {
                    TouchstoneParam::S => z_to_s11(raw, opts.z0),
                    TouchstoneParam::Z => raw / opts.z0,
                    TouchstoneParam::Y => {
                        if raw.norm() < 1e-30 {
                            Complex64::new(1e12, 0.0)
                        } else {
                            Complex64::new(opts.z0, 0.0) / raw
                        }
                    }
                }
            } else {
                let h = if let Some(rf) = ref_spec {
                    let denom = rf.vals.get(i).copied().unwrap_or(Complex64::new(1.0, 0.0));
                    if denom.norm() < 1e-30 { Complex64::new(0.0, 0.0) } else { raw / denom }
                } else {
                    raw
                };
                match opts.param {
                    TouchstoneParam::S => h,
                    TouchstoneParam::Z => {
                        let one = Complex64::new(1.0, 0.0);
                        let d = one - h;
                        if d.norm() < 1e-30 { Complex64::new(1e12, 0.0) } else { (one + h) / d }
                    }
                    TouchstoneParam::Y => {
                        let one = Complex64::new(1.0, 0.0);
                        let d = one + h;
                        if d.norm() < 1e-30 { Complex64::new(1e12, 0.0) } else { (one - h) / d }
                    }
                }
            };
            rows.push((f, val));
        }
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        if rows.is_empty() {
            return Err("no valid frequency points for Touchstone export".into());
        }
        for &(f, v) in &rows {
            let (a, b) = opts.format.pair(v);
            let _ = writeln!(out, "{:.10e} {:.10e} {:.10e}", f / f_scale, a, b);
        }
        return Ok((out, 1, rows.len()));
    }

    // 2-port (.s2p): freq S11_a S11_b S21_a S21_b S12_a S12_b S22_a S22_b
    let p1_z: Option<&ComplexSpectrum> = if let Some(q) = opts.probe.as_deref() {
        Some(match_cspec(&all, q).ok_or_else(|| format!("Touchstone Port 1 probe '{q}' not found in spectra"))?)
    } else {
        zprobes.first().copied()
    };
    let p2_z: Option<&ComplexSpectrum> = if let Some(q) = opts.port2_probe.as_deref() {
        Some(match_cspec(&all, q).ok_or_else(|| format!("Touchstone Port 2 probe '{q}' not found in spectra"))?)
    } else if zprobes.len() >= 2 {
        Some(zprobes[1])
    } else {
        None
    };
    let s21_sp: Option<&ComplexSpectrum> = if let Some(q) = opts.s21_channel.as_deref() {
        Some(match_cspec(&all, q).ok_or_else(|| format!("Touchstone S21 channel '{q}' not found in spectra"))?)
    } else {
        others
            .iter()
            .copied()
            .find(|s| s.unit == "V" && ref_spec.is_none_or(|rf| !(rf.comp == s.comp && rf.label == s.label)))
            .or_else(|| others.first().copied())
    };

    let freqs: &[f64] = p1_z
        .map(|s| s.freq.as_slice())
        .or_else(|| s21_sp.map(|s| s.freq.as_slice()))
        .or_else(|| p2_z.map(|s| s.freq.as_slice()))
        .ok_or_else(|| "no spectra available for 2-port Touchstone export".to_string())?;

    if let Some(s) = p1_z {
        let _ = writeln!(out, "! S11 from: {}: {} [{}]", s.comp, s.label, s.unit);
    } else {
        out.push_str("! S11: 0 (no Port 1 impedance probe)\n");
    }
    if let Some(s) = s21_sp {
        let _ = writeln!(
            out,
            "! S21 from: {}: {} [{}]{}",
            s.comp,
            s.label,
            s.unit,
            ref_spec.map(|r| format!(" / ({}: {})", r.comp, r.label)).unwrap_or_default()
        );
    } else {
        out.push_str("! S21: 0 (no transfer channel selected)\n");
    }
    if opts.reciprocal && s21_sp.is_some() {
        out.push_str("! S12: assumed reciprocal (S12 = S21)\n");
    } else {
        out.push_str("! S12: 0 (not separately measured; pass reciprocal=true to mirror S21)\n");
    }
    if let Some(s) = p2_z {
        let _ = writeln!(out, "! S22 from: {}: {} [{}]", s.comp, s.label, s.unit);
    } else {
        out.push_str("! S22: 0 (no Port 2 impedance probe)\n");
    }
    let _ = writeln!(out, "{opt_line}");

    let mut rows: Vec<(f64, [Complex64; 4])> = Vec::with_capacity(freqs.len());
    for (i, &f) in freqs.iter().enumerate() {
        if !f.is_finite() || f < 0.0 {
            continue;
        }
        let s11 = p1_z
            .and_then(|s| s.vals.get(i).copied().map(|v| if s.is_impedance { z_to_s11(v, opts.z0) } else { v }))
            .unwrap_or_else(|| Complex64::new(0.0, 0.0));
        let s22 = p2_z
            .and_then(|s| s.vals.get(i).copied().map(|v| if s.is_impedance { z_to_s11(v, opts.z0) } else { v }))
            .unwrap_or_else(|| Complex64::new(0.0, 0.0));
        let s21 = s21_sp
            .and_then(|s| s.vals.get(i).copied())
            .map(|v| {
                if let Some(rf) = ref_spec {
                    let denom = rf.vals.get(i).copied().unwrap_or(Complex64::new(1.0, 0.0));
                    if denom.norm() < 1e-30 { Complex64::new(0.0, 0.0) } else { v / denom }
                } else {
                    v
                }
            })
            .unwrap_or_else(|| Complex64::new(0.0, 0.0));
        let s12 = if opts.reciprocal { s21 } else { Complex64::new(0.0, 0.0) };
        let mat = s2x2_convert([s11, s21, s12, s22], opts.param);
        rows.push((f, mat));
    }
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    if rows.is_empty() {
        return Err("no valid frequency points for 2-port Touchstone export".into());
    }
    for &(f, mat) in &rows {
        let (a11, b11) = opts.format.pair(mat[0]);
        let (a21, b21) = opts.format.pair(mat[1]);
        let (a12, b12) = opts.format.pair(mat[2]);
        let (a22, b22) = opts.format.pair(mat[3]);
        let _ = writeln!(
            out,
            "{:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e} {:.10e}",
            f / f_scale,
            a11,
            b11,
            a21,
            b21,
            a12,
            b12,
            a22,
            b22
        );
    }
    Ok((out, 2, rows.len()))
}

/// Writes Touchstone v1.1 (`.s1p` or `.s2p`) network parameters from a [`CaseResult`] to `path`.
///
/// If `opts.ports` is `None` and `path` ends with `.s1p` or `.s2p`, the port count is inferred
/// from the filename extension.
pub fn export_touchstone(path: &Path, result: &CaseResult, opts: &TouchstoneOptions) -> Result<ExportSummary, String> {
    let mut effective = opts.clone();
    if effective.ports.is_none()
        && let Some(ext) = path.extension().and_then(|e| e.to_str())
    {
        if ext.eq_ignore_ascii_case("s1p") {
            effective.ports = Some(1);
        } else if ext.eq_ignore_ascii_case("s2p") {
            effective.ports = Some(2);
        }
    }
    let (text, n_ports, n_freqs) = export_touchstone_to_string(result, &effective)?;
    let bytes = write_text_file(path, &text)?;
    Ok(ExportSummary {
        path: path.to_path_buf(),
        format: ExportFormat::Touchstone,
        bytes,
        records: n_freqs,
        note: format!(
            "Touchstone v1.1 .s{n_ports}p ({} {} R={}, {n_freqs} freq pts)",
            effective.param.code(),
            effective.format.code(),
            effective.z0
        ),
        extra_files: vec![],
    })
}

// --------------------------------------------------------------------------- 4. SPICE (.cir) exporter

/// Options for [`export_spice`] and [`export_spice_to_string`].
#[derive(Clone, Debug)]
pub struct SpiceOptions {
    /// Case index for evaluating parametric expressions (`Value::Param`).
    pub case: usize,
    /// Emit study analysis directives (`.OP`, `.TRAN`, `.AC`, `.DC`).
    pub include_analysis: bool,
    /// Emit header comment table mapping SPICE node names (`0`, `n1`, ...) to OMP component pins.
    pub include_node_map: bool,
}

impl Default for SpiceOptions {
    fn default() -> Self {
        Self { case: 0, include_analysis: true, include_node_map: true }
    }
}

fn spice_ident(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            out.push(c);
        } else if !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() { "X".into() } else { out }
}

fn alloc_spice_name(prefix: char, comp_name: &str, used: &mut HashSet<String>) -> String {
    let clean = spice_ident(comp_name);
    let base = if clean.chars().next().is_some_and(|c| c.eq_ignore_ascii_case(&prefix)) {
        clean
    } else {
        format!("{prefix}_{clean}")
    };
    let key = base.to_ascii_uppercase();
    if used.insert(key) {
        return base;
    }
    let mut k = 2usize;
    loop {
        let cand = format!("{base}_{k}");
        if used.insert(cand.to_ascii_uppercase()) {
            return cand;
        }
        k += 1;
    }
}

fn node_label(n: usize) -> String {
    if n == 0 { "0".into() } else { format!("n{n}") }
}

fn fmt_spice_num(v: f64) -> String {
    if !v.is_finite() || v == 0.0 {
        return "0".into();
    }
    let a = v.abs();
    if (1e-3..1e6).contains(&a) {
        format!("{v}")
    } else {
        // Full IEEE-754 f64 shortest round-trip scientific notation (preserves full double precision)
        format!("{v:e}")
    }
}

fn spice_source_spec(p: &P<'_>, t_end: f64) -> Result<String, String> {
    let wave = p.choice("wave");
    let mut spec = match wave.as_str() {
        "Sine" => {
            let offset = p.num("offset")?;
            let amp = p.num("amp")?;
            let freq = p.num("freq")?;
            let delay = p.num("delay")?;
            let damp = p.num("damping")?;
            let phase = p.num("phase")?;
            format!(
                "SIN({} {} {} {} {} {})",
                fmt_spice_num(offset),
                fmt_spice_num(amp),
                fmt_spice_num(freq),
                fmt_spice_num(delay),
                fmt_spice_num(damp),
                fmt_spice_num(phase)
            )
        }
        "Pulse" => {
            let v1 = p.num("v1")?;
            let v2 = p.num("v2")?;
            let delay = p.num("delay")?;
            let rise = p.num("rise")?.max(1e-12);
            let fall = p.num("fall")?.max(1e-12);
            let width = p.num("width")?;
            let period = p.num("period")?;
            let per = if period > 0.0 { period } else { (delay + rise + width + fall + t_end.max(1.0)) * 10.0 };
            format!(
                "PULSE({} {} {} {} {} {} {})",
                fmt_spice_num(v1),
                fmt_spice_num(v2),
                fmt_spice_num(delay),
                fmt_spice_num(rise),
                fmt_spice_num(fall),
                fmt_spice_num(width),
                fmt_spice_num(per)
            )
        }
        "Function" => match p.func("fn") {
            FnSpec::Const { v } => format!("DC {}", fmt_spice_num(v)),
            FnSpec::Sine { amp, freq, phase, offset } => format!(
                "SIN({} {} {} 0 0 {})",
                fmt_spice_num(offset),
                fmt_spice_num(amp),
                fmt_spice_num(freq),
                fmt_spice_num(phase.to_degrees())
            ),
            FnSpec::Pulse { t_on, t_off, value } => {
                let w = (t_off - t_on).max(1e-12);
                let per = (t_off + t_end.max(1.0)) * 10.0;
                format!(
                    "PULSE(0 {} {} 1e-12 1e-12 {} {})",
                    fmt_spice_num(value),
                    fmt_spice_num(t_on),
                    fmt_spice_num(w),
                    fmt_spice_num(per)
                )
            }
            FnSpec::Step { t0, y0, t1, y1 } => {
                let ts = t0.max(0.0);
                let te = t1.max(ts + 1e-12);
                if ts > 0.0 {
                    format!(
                        "PWL(0 {} {} {} {} {})",
                        fmt_spice_num(y0),
                        fmt_spice_num(ts),
                        fmt_spice_num(y0),
                        fmt_spice_num(te),
                        fmt_spice_num(y1)
                    )
                } else {
                    format!("PWL(0 {} {} {})", fmt_spice_num(y0), fmt_spice_num(te), fmt_spice_num(y1))
                }
            }
            FnSpec::Ramp { y0, slope } => {
                let te = t_end.max(1.0);
                format!("PWL(0 {} {} {})", fmt_spice_num(y0), fmt_spice_num(te), fmt_spice_num(y0 + slope * te))
            }
            FnSpec::Table { pts } | FnSpec::File { pts, .. } => {
                if pts.is_empty() {
                    "DC 0".into()
                } else {
                    let body: String = pts
                        .iter()
                        .map(|pt| format!("{} {}", fmt_spice_num(pt[0]), fmt_spice_num(pt[1])))
                        .collect::<Vec<_>>()
                        .join(" ");
                    format!("PWL({body})")
                }
            }
            FnSpec::Poly { c } => format!("DC {}", fmt_spice_num(c.first().copied().unwrap_or(0.0))),
        },
        _ => format!("DC {}", fmt_spice_num(p.num("dc")?)),
    };

    let ac_mag = p.num("ac_mag").unwrap_or(0.0);
    let ac_phase = p.num("ac_phase").unwrap_or(0.0);
    if ac_mag != 0.0 {
        let _ = write!(spec, " AC {} {}", fmt_spice_num(ac_mag), fmt_spice_num(ac_phase));
    }
    Ok(spec)
}

fn resolve_ekvmos_for_spice(c: &Component, p: &P<'_>, is_pmos: bool) -> EkvmosParams {
    let preset = p.choice("preset");
    if preset != "Custom"
        && let Some(mut base) = EkvmosParams::preset(&preset)
    {
        if c.params.contains_key("w")
            && let Ok(v) = p.num("w")
        {
            base.w = v;
        }
        if c.params.contains_key("l")
            && let Ok(v) = p.num("l")
        {
            base.l = v;
        }
        if c.params.contains_key("mult")
            && let Ok(v) = p.num("mult")
        {
            base.mult = v;
        }
        if c.params.contains_key("vth0")
            && let Ok(v) = p.num("vth0")
        {
            base.vth0 = if is_pmos { -v.abs() } else { v.abs() };
        }
        base.is_pmos = is_pmos;
        base.ad = 3.0 * base.w * base.l;
        base.as_ = 3.0 * base.w * base.l;
        return base;
    }
    let mut base = if is_pmos { EkvmosParams::pmos_180nm() } else { EkvmosParams::nmos_180nm() };
    base.w = p.num("w").unwrap_or(base.w);
    base.l = p.num("l").unwrap_or(base.l);
    base.mult = p.num("mult").unwrap_or(base.mult);
    let vth_raw = p.num("vth0").unwrap_or(base.vth0);
    base.vth0 = if is_pmos { -vth_raw.abs() } else { vth_raw.abs() };
    base.tox = p.num("tox").unwrap_or(base.tox);
    base.gamma = p.num("gamma").unwrap_or(base.gamma);
    base.phi_f = p.num("phi_f").unwrap_or(base.phi_f);
    base.mu0 = p.num("mu0").unwrap_or(base.mu0);
    base.lambda = p.num("lambda").unwrap_or(base.lambda);
    base.cgso = p.num("cgso").unwrap_or(base.cgso);
    base.cgdo = p.num("cgdo").unwrap_or(base.cgdo);
    base.cgbo = p.num("cgbo").unwrap_or(base.cgbo);
    base.cj0 = p.num("cj0").unwrap_or(base.cj0);
    base.ad = 3.0 * base.w * base.l;
    base.as_ = 3.0 * base.w * base.l;
    base
}

fn resolve_bjt_for_spice(p: &P<'_>, is_pnp: bool) -> BjtParams {
    let preset = p.choice("preset");
    if preset != "Custom" {
        if let Some(mut bp) = BjtParams::preset(&preset) {
            bp.is_pnp = is_pnp;
            return bp;
        }
        if let Some(spec) = devices::bjt_preset(&preset, is_pnp) {
            return BjtParams {
                is_pnp,
                is0: spec.is,
                bf: spec.bf,
                br: spec.br,
                nf: spec.nf,
                nr: spec.nr,
                vaf: spec.vaf,
                var: spec.var,
                ikf: spec.ikf,
                rb: spec.rb,
                rc: spec.rc,
                re: spec.re,
                cje: spec.cje,
                cjc: spec.cjc,
                tf: spec.tf,
                tr: spec.tr,
                eg: spec.eg,
                xti: spec.xti,
                xtb: spec.xtb,
                ..BjtParams::small_signal_npn()
            };
        }
    }
    BjtParams {
        is_pnp,
        is0: p.num("is").unwrap_or(1e-14),
        bf: p.num("bf").unwrap_or(if is_pnp { 120.0 } else { 150.0 }),
        br: p.num("br").unwrap_or(2.0),
        nf: p.num("nf").unwrap_or(1.0),
        nr: p.num("nr").unwrap_or(1.0),
        vaf: p.num("vaf").unwrap_or(100.0),
        var: p.num("var").unwrap_or(0.0),
        ikf: p.num("ikf").unwrap_or(0.1),
        rb: p.num("rb").unwrap_or(10.0),
        rc: p.num("rc").unwrap_or(1.0),
        re: p.num("re").unwrap_or(0.5),
        cje: p.num("cje").unwrap_or(4e-12),
        cjc: p.num("cjc").unwrap_or(2e-12),
        tf: p.num("tf").unwrap_or(2e-10),
        tr: p.num("tr").unwrap_or(5e-9),
        eg: p.num("eg").unwrap_or(1.11),
        xti: p.num("xti").unwrap_or(3.0),
        xtb: p.num("xtb").unwrap_or(1.5),
        ..BjtParams::small_signal_npn()
    }
}

fn resolve_power_spec(p: &P<'_>, kind: &str) -> SwitchSpec {
    let preset = p.choice("preset");
    if preset != "Custom"
        && let Some(spec) = devices::preset(&preset).or_else(|| devices::diode_preset(&preset))
    {
        return spec;
    }
    let mut s = SwitchSpec::ideal();
    match kind {
        "el_mosfet" => {
            s.v_th = p.num("vth").unwrap_or(4.0);
            s.r_on = p.num("rds_on").unwrap_or(0.05);
            s.diode = Some(devices::DiodeSpec {
                vf: p.num("vf").unwrap_or(0.9),
                rd: p.num("rd").unwrap_or(0.02),
                tc_vf: 0.0,
                tc_rd: 0.0,
            });
        }
        "el_igbt" => {
            s.v_th = p.num("vth").unwrap_or(5.5);
            s.v_ce0 = p.num("vce0").unwrap_or(0.9);
            s.r_ce = p.num("rce").unwrap_or(0.02);
            s.diode = Some(devices::DiodeSpec {
                vf: p.num("vf").unwrap_or(0.9),
                rd: p.num("rd").unwrap_or(0.02),
                tc_vf: 0.0,
                tc_rd: 0.0,
            });
        }
        _ => {
            s.diode = Some(devices::DiodeSpec {
                vf: p.num("vf").unwrap_or(0.7),
                rd: p.num("rd").unwrap_or(0.01),
                tc_vf: 0.0,
                tc_rd: 0.0,
            });
        }
    }
    s
}

/// Exports the electrical circuit components (`el_*`) of a [`Project`] as a standard SPICE3
/// netlist (`.cir`). Automatically flattens subassemblies when present.
///
/// Returns `(netlist_text, n_exported_devices)`.
pub fn export_spice_to_string(project: &Project, opts: &SpiceOptions) -> Result<(String, usize), String> {
    let flat_owned = crate::subassembly::flatten_for_run(project)?;
    let proj: &Project = flat_owned.as_ref().unwrap_or(project);
    let comps: Vec<&Component> = proj.components.iter().filter(|c| crate::circuit::is_circuit(&c.kind)).collect();
    if comps.is_empty() {
        return Err("project contains no electrical circuit components (el_*) to export as SPICE".into());
    }

    let nets = Nets::new(proj);
    let case = opts.case.min(proj.cases.cases.len().saturating_sub(1));
    let t_end = proj.study.t_end;

    let mut used_names: HashSet<String> = HashSet::new();
    let mut comp_spice_name: HashMap<String, String> = HashMap::new();
    let mut body = String::new();
    let mut models: Vec<String> = vec![];
    let mut subckts: Vec<String> = vec![];
    let mut n_devices = 0usize;

    for c in &comps {
        let p = P { comp: c, project: proj, case };
        let nd = |pin: &str| node_label(nets.n(c.id, pin));
        match c.kind.as_str() {
            "el_ground" => {
                // Ground defines SPICE reference node 0
            }
            "el_resistor" => {
                let name = alloc_spice_name('R', &c.name, &mut used_names);
                let r = p.num("r")?;
                let _ = writeln!(body, "{name} {} {} {}", nd("p"), nd("n"), fmt_spice_num(r));
                comp_spice_name.insert(c.name.clone(), name);
                n_devices += 1;
            }
            "el_capacitor" => {
                let name = alloc_spice_name('C', &c.name, &mut used_names);
                let cap = p.num("c")?;
                let ic = p.num("ic").unwrap_or(0.0);
                if ic != 0.0 {
                    let _ = writeln!(
                        body,
                        "{name} {} {} {} IC={}",
                        nd("p"),
                        nd("n"),
                        fmt_spice_num(cap),
                        fmt_spice_num(ic)
                    );
                } else {
                    let _ = writeln!(body, "{name} {} {} {}", nd("p"), nd("n"), fmt_spice_num(cap));
                }
                comp_spice_name.insert(c.name.clone(), name);
                n_devices += 1;
            }
            "el_inductor" => {
                let name = alloc_spice_name('L', &c.name, &mut used_names);
                let l = p.num("l")?;
                let r = p.num("r").unwrap_or(0.0);
                let ic = p.num("ic").unwrap_or(0.0);
                let ic_s = if ic != 0.0 { format!(" IC={}", fmt_spice_num(ic)) } else { String::new() };
                if r > 0.0 {
                    let mid = format!("n_{name}_esr");
                    let rname = alloc_spice_name('R', &format!("{name}_esr"), &mut used_names);
                    let _ = writeln!(body, "{name} {} {mid} {}{ic_s}", nd("p"), fmt_spice_num(l));
                    let _ = writeln!(body, "{rname} {mid} {} {}", nd("n"), fmt_spice_num(r));
                } else {
                    let _ = writeln!(body, "{name} {} {} {}{ic_s}", nd("p"), nd("n"), fmt_spice_num(l));
                }
                comp_spice_name.insert(c.name.clone(), name);
                n_devices += 1;
            }
            "el_coupled_inductors" | "el_transformer" => {
                let (l1, l2, k, pol) = if c.kind == "el_transformer" {
                    let l1 = p.num("l1")?;
                    let ratio = p.num("ratio")?;
                    if ratio == 0.0 {
                        return Err(format!("{}: transformer turns ratio must not be zero", c.name));
                    }
                    (l1, l1 / (ratio * ratio), p.num("k")?, if ratio < 0.0 { -1.0 } else { 1.0 })
                } else {
                    let k_raw = p.num("k")?;
                    (p.num("l1")?, p.num("l2")?, k_raw.abs(), if k_raw < 0.0 { -1.0 } else { 1.0 })
                };
                let r1 = p.num("r1").unwrap_or(0.0);
                let r2 = p.num("r2").unwrap_or(0.0);
                let l1_name = alloc_spice_name('L', &format!("{}_1", c.name), &mut used_names);
                let l2_name = alloc_spice_name('L', &format!("{}_2", c.name), &mut used_names);
                let k_name = alloc_spice_name('K', &c.name, &mut used_names);

                let (p1, n1) = (nd("p1"), nd("n1"));
                let (p2, n2) = if pol < 0.0 { (nd("n2"), nd("p2")) } else { (nd("p2"), nd("n2")) };
                if r1 > 0.0 {
                    let m1 = format!("n_{l1_name}_esr");
                    let r1_name = alloc_spice_name('R', &format!("{}_r1", c.name), &mut used_names);
                    let _ = writeln!(body, "{r1_name} {p1} {m1} {}", fmt_spice_num(r1));
                    let _ = writeln!(body, "{l1_name} {m1} {n1} {}", fmt_spice_num(l1));
                } else {
                    let _ = writeln!(body, "{l1_name} {p1} {n1} {}", fmt_spice_num(l1));
                }
                if r2 > 0.0 {
                    let m2 = format!("n_{l2_name}_esr");
                    let r2_name = alloc_spice_name('R', &format!("{}_r2", c.name), &mut used_names);
                    let _ = writeln!(body, "{r2_name} {p2} {m2} {}", fmt_spice_num(r2));
                    let _ = writeln!(body, "{l2_name} {m2} {n2} {}", fmt_spice_num(l2));
                } else {
                    let _ = writeln!(body, "{l2_name} {p2} {n2} {}", fmt_spice_num(l2));
                }
                let k_clamped = k.abs().clamp(1e-9, 0.999_999);
                let _ = writeln!(body, "{k_name} {l1_name} {l2_name} {}", fmt_spice_num(k_clamped));
                comp_spice_name.insert(c.name.clone(), k_name);
                n_devices += 1;
            }
            "el_ideal_transformer" => {
                let ratio = p.num("ratio")?;
                let e_name = alloc_spice_name('E', &c.name, &mut used_names);
                let f_name = alloc_spice_name('F', &c.name, &mut used_names);
                let vs_name = alloc_spice_name('V', &format!("{}_sense", c.name), &mut used_names);
                let mid = format!("n_{e_name}_s");
                let _ = writeln!(body, "* Ideal transformer {} (N1/N2 = {})", c.name, fmt_spice_num(ratio));
                let _ =
                    writeln!(body, "{e_name} {} {mid} {} {} {}", nd("p1"), nd("p2"), nd("n2"), fmt_spice_num(ratio));
                let _ = writeln!(body, "{vs_name} {mid} {} 0", nd("n1"));
                let _ = writeln!(body, "{f_name} {} {} {vs_name} {}", nd("n2"), nd("p2"), fmt_spice_num(ratio));
                n_devices += 1;
            }
            "el_vsource" => {
                let name = alloc_spice_name('V', &c.name, &mut used_names);
                let spec = spice_source_spec(&p, t_end)?;
                let _ = writeln!(body, "{name} {} {} {spec}", nd("p"), nd("n"));
                comp_spice_name.insert(c.name.clone(), name);
                n_devices += 1;
            }
            "el_isource" => {
                let name = alloc_spice_name('I', &c.name, &mut used_names);
                let spec = spice_source_spec(&p, t_end)?;
                // OMP current exits p into circuit; SPICE I-source flows n+ -> n- internally, so wire (n, p)
                let _ = writeln!(body, "{name} {} {} {spec}", nd("n"), nd("p"));
                comp_spice_name.insert(c.name.clone(), name);
                n_devices += 1;
            }
            "el_pwm" => {
                let name = alloc_spice_name('V', &c.name, &mut used_names);
                let lo = p.num("lo")?;
                let hi = p.num("hi")?;
                let fsw = p.num("fsw")?.max(1e-9);
                let per = 1.0 / fsw;
                let duty = p.func("duty").eval(0.0).clamp(0.0, 1.0);
                let phase = p.num("phase").unwrap_or(0.0);
                let delay = (phase.rem_euclid(1.0)) * per;
                let tr = (per * 1e-4).clamp(1e-12, 1e-9);
                let pw = (duty * per - tr).max(1e-12);
                let ac_mag = p.num("ac_mag").unwrap_or(0.0);
                let ac_s = if ac_mag != 0.0 { format!(" AC {} 0", fmt_spice_num(ac_mag)) } else { String::new() };
                let _ = writeln!(
                    body,
                    "{name} {} {} PULSE({} {} {} {} {} {} {}){ac_s}",
                    nd("p"),
                    nd("n"),
                    fmt_spice_num(lo),
                    fmt_spice_num(hi),
                    fmt_spice_num(delay),
                    fmt_spice_num(tr),
                    fmt_spice_num(tr),
                    fmt_spice_num(pw),
                    fmt_spice_num(per),
                );
                comp_spice_name.insert(c.name.clone(), name);
                n_devices += 1;
            }
            "el_vcvs" => {
                let name = alloc_spice_name('E', &c.name, &mut used_names);
                let _ = writeln!(
                    body,
                    "{name} {} {} {} {} {}",
                    nd("p"),
                    nd("n"),
                    nd("cp"),
                    nd("cn"),
                    fmt_spice_num(p.num("mu")?)
                );
                n_devices += 1;
            }
            "el_vccs" => {
                let name = alloc_spice_name('G', &c.name, &mut used_names);
                // Current delivered out of p into circuit => SPICE nodes (n, p)
                let _ = writeln!(
                    body,
                    "{name} {} {} {} {} {}",
                    nd("n"),
                    nd("p"),
                    nd("cp"),
                    nd("cn"),
                    fmt_spice_num(p.num("gm")?)
                );
                n_devices += 1;
            }
            "el_ccvs" => {
                let vs = alloc_spice_name('V', &format!("{}_sense", c.name), &mut used_names);
                let name = alloc_spice_name('H', &c.name, &mut used_names);
                let _ = writeln!(body, "{vs} {} {} 0", nd("cp"), nd("cn"));
                let _ = writeln!(body, "{name} {} {} {vs} {}", nd("p"), nd("n"), fmt_spice_num(p.num("rm")?));
                n_devices += 1;
            }
            "el_cccs" => {
                let vs = alloc_spice_name('V', &format!("{}_sense", c.name), &mut used_names);
                let name = alloc_spice_name('F', &c.name, &mut used_names);
                let _ = writeln!(body, "{vs} {} {} 0", nd("cp"), nd("cn"));
                let _ = writeln!(body, "{name} {} {} {vs} {}", nd("n"), nd("p"), fmt_spice_num(p.num("beta")?));
                n_devices += 1;
            }
            "el_diode" => {
                let name = alloc_spice_name('D', &c.name, &mut used_names);
                let mname = format!("MOD_{name}");
                let _ = writeln!(body, "{name} {} {} {mname}", nd("p"), nd("n"));
                if p.choice("mode").starts_with("Shockley") {
                    let is = p.num("is").unwrap_or(1e-12);
                    let n_id = p.num("n").unwrap_or(1.0);
                    let rs = p.num("rs").unwrap_or(0.0);
                    let cj0 = p.num("cj0").unwrap_or(0.0);
                    let vj = p.num("vj").unwrap_or(0.7);
                    let m = p.num("m").unwrap_or(0.5);
                    let tt = p.num("tt").unwrap_or(0.0);
                    let eg = p.num("eg").unwrap_or(1.11);
                    let xti = p.num("xti").unwrap_or(3.0);
                    models.push(format!(
                        ".MODEL {mname} D(IS={} N={} RS={} CJO={} VJ={} M={} TT={} EG={} XTI={})",
                        fmt_spice_num(is),
                        fmt_spice_num(n_id),
                        fmt_spice_num(rs),
                        fmt_spice_num(cj0),
                        fmt_spice_num(vj),
                        fmt_spice_num(m),
                        fmt_spice_num(tt),
                        fmt_spice_num(eg),
                        fmt_spice_num(xti),
                    ));
                } else {
                    let spec = resolve_power_spec(&p, "el_diode");
                    let d = spec.diode.unwrap_or(devices::DiodeSpec { vf: 0.7, rd: 0.01, tc_vf: 0.0, tc_rd: 0.0 });
                    // Fit IS so v_D(1 A) ≈ vf + rd: IS = exp(-vf / V_t)
                    let vt = 0.025_851_99;
                    let is_eq = (-d.vf.max(0.05) / vt).exp().max(1e-30);
                    models.push(format!(
                        ".MODEL {mname} D(IS={} N=1 RS={})",
                        fmt_spice_num(is_eq),
                        fmt_spice_num(d.rd.max(1e-6)),
                    ));
                }
                n_devices += 1;
            }
            "el_switch" => {
                let name = alloc_spice_name('S', &c.name, &mut used_names);
                let mname = format!("MOD_{name}");
                let r_on = p.num("r_on").unwrap_or(1e-3).max(1e-9);
                let g_off = p.num("g_off").unwrap_or(1e-9).max(1e-15);
                let vth = p.num("vth").unwrap_or(2.5);
                let _ = writeln!(body, "{name} {} {} {} {} {mname}", nd("d"), nd("s"), nd("g"), nd("s"));
                models.push(format!(
                    ".MODEL {mname} SW(VT={} RON={} ROFF={})",
                    fmt_spice_num(vth),
                    fmt_spice_num(r_on),
                    fmt_spice_num(1.0 / g_off),
                ));
                if p.boolean("diode") {
                    let dname = alloc_spice_name('D', &format!("{}_body", c.name), &mut used_names);
                    let dmname = format!("MOD_{dname}");
                    let vf = p.num("vf").unwrap_or(0.7);
                    let rd = p.num("rd").unwrap_or(1e-3);
                    let is_eq = (-vf.max(0.05) / 0.025_851_99).exp().max(1e-30);
                    let _ = writeln!(body, "{dname} {} {} {dmname}", nd("s"), nd("d"));
                    models.push(format!(
                        ".MODEL {dmname} D(IS={} N=1 RS={})",
                        fmt_spice_num(is_eq),
                        fmt_spice_num(rd.max(1e-6))
                    ));
                }
                n_devices += 1;
            }
            "el_mosfet" => {
                let spec = resolve_power_spec(&p, "el_mosfet");
                let name = alloc_spice_name('M', &c.name, &mut used_names);
                let mname = format!("MOD_{name}");
                // Power MOSFET mapped to SPICE Level-1 NMOS (drain-source channel + body diode)
                let r_on = spec.r_on.max(1e-6);
                let kp = 1.0 / (r_on * 5.0);
                let _ = writeln!(body, "{name} {} {} {} {} {mname} W=1 L=1", nd("d"), nd("g"), nd("s"), nd("s"));
                models.push(format!(
                    ".MODEL {mname} NMOS(LEVEL=1 VTO={} KP={} RD={} RS={})",
                    fmt_spice_num(spec.v_th),
                    fmt_spice_num(kp),
                    fmt_spice_num(0.5 * r_on),
                    fmt_spice_num(0.5 * r_on),
                ));
                if let Some(d) = spec.diode {
                    let dname = alloc_spice_name('D', &format!("{}_body", c.name), &mut used_names);
                    let dmname = format!("MOD_{dname}");
                    let is_eq = (-d.vf.max(0.05) / 0.025_851_99).exp().max(1e-30);
                    let _ = writeln!(body, "{dname} {} {} {dmname}", nd("s"), nd("d"));
                    models.push(format!(
                        ".MODEL {dmname} D(IS={} N=1 RS={})",
                        fmt_spice_num(is_eq),
                        fmt_spice_num(d.rd.max(1e-6))
                    ));
                }
                n_devices += 1;
            }
            "el_igbt" => {
                let spec = resolve_power_spec(&p, "el_igbt");
                let sname = alloc_spice_name('S', &c.name, &mut used_names);
                let mname = format!("MOD_{sname}");
                let mid = format!("n_{sname}_ce");
                let d_ch = alloc_spice_name('D', &format!("{}_ch", c.name), &mut used_names);
                let dm_ch = format!("MOD_{d_ch}");
                let is_ch = (-spec.v_ce0.max(0.05) / 0.025_851_99).exp().max(1e-30);
                let _ = writeln!(body, "* Power IGBT {} (unidirectional switch + freewheeling diode)", c.name);
                let _ = writeln!(body, "{sname} {} {mid} {} {} {mname}", nd("c"), nd("g"), nd("e"));
                let _ = writeln!(body, "{d_ch} {mid} {} {dm_ch}", nd("e"));
                models.push(format!(
                    ".MODEL {mname} SW(VT={} RON={} ROFF={})",
                    fmt_spice_num(spec.v_th),
                    fmt_spice_num(spec.r_ce.max(1e-6)),
                    fmt_spice_num(1.0 / spec.g_off.max(1e-12)),
                ));
                models.push(format!(".MODEL {dm_ch} D(IS={} N=1 RS=1e-6)", fmt_spice_num(is_ch)));
                if let Some(d) = spec.diode {
                    let d_fw = alloc_spice_name('D', &format!("{}_fw", c.name), &mut used_names);
                    let dm_fw = format!("MOD_{d_fw}");
                    let is_fw = (-d.vf.max(0.05) / 0.025_851_99).exp().max(1e-30);
                    let _ = writeln!(body, "{d_fw} {} {} {dm_fw}", nd("e"), nd("c"));
                    models.push(format!(
                        ".MODEL {dm_fw} D(IS={} N=1 RS={})",
                        fmt_spice_num(is_fw),
                        fmt_spice_num(d.rd.max(1e-6))
                    ));
                }
                n_devices += 1;
            }
            "el_nmos" | "el_pmos" => {
                let is_pmos = c.kind == "el_pmos";
                let ep = resolve_ekvmos_for_spice(c, &p, is_pmos);
                let name = alloc_spice_name('M', &c.name, &mut used_names);
                let mname = format!("MOD_{name}");
                let cox = EPS_OX / ep.tox.max(1e-12);
                let kp = ep.mu0 * cox;
                let _ = writeln!(
                    body,
                    "{name} {} {} {} {} {mname} W={} L={} M={} AD={} AS={}",
                    nd("d"),
                    nd("g"),
                    nd("s"),
                    nd("b"),
                    fmt_spice_num(ep.w),
                    fmt_spice_num(ep.l),
                    fmt_spice_num(ep.mult),
                    fmt_spice_num(ep.ad),
                    fmt_spice_num(ep.as_),
                );
                let mtype = if is_pmos { "PMOS" } else { "NMOS" };
                models.push(format!(
                    ".MODEL {mname} {mtype}(LEVEL=1 VTO={} KP={} GAMMA={} PHI={} LAMBDA={} TOX={} CGSO={} CGDO={} CGBO={} CJ={} PB={} MJ={})",
                    fmt_spice_num(ep.vth0),
                    fmt_spice_num(kp),
                    fmt_spice_num(ep.gamma),
                    fmt_spice_num(ep.phi_f),
                    fmt_spice_num(ep.lambda),
                    fmt_spice_num(ep.tox),
                    fmt_spice_num(ep.cgso),
                    fmt_spice_num(ep.cgdo),
                    fmt_spice_num(ep.cgbo),
                    fmt_spice_num(ep.cj0),
                    fmt_spice_num(ep.vj_b),
                    fmt_spice_num(ep.mj_b),
                ));
                n_devices += 1;
            }
            "el_npn" | "el_pnp" => {
                let is_pnp = c.kind == "el_pnp";
                let bp = resolve_bjt_for_spice(&p, is_pnp);
                let name = alloc_spice_name('Q', &c.name, &mut used_names);
                let mname = format!("MOD_{name}");
                let _ = writeln!(body, "{name} {} {} {} {mname}", nd("c"), nd("b"), nd("e"));
                let mtype = if is_pnp { "PNP" } else { "NPN" };
                let mut mcard = format!(
                    ".MODEL {mname} {mtype}(IS={} BF={} BR={} NF={} NR={} RB={} RC={} RE={} CJE={} VJE={} MJE={} CJC={} VJC={} MJC={} TF={} TR={} EG={} XTI={} XTB={}",
                    fmt_spice_num(bp.is0),
                    fmt_spice_num(bp.bf),
                    fmt_spice_num(bp.br),
                    fmt_spice_num(bp.nf),
                    fmt_spice_num(bp.nr),
                    fmt_spice_num(bp.rb),
                    fmt_spice_num(bp.rc),
                    fmt_spice_num(bp.re),
                    fmt_spice_num(bp.cje),
                    fmt_spice_num(bp.vje),
                    fmt_spice_num(bp.mje),
                    fmt_spice_num(bp.cjc),
                    fmt_spice_num(bp.vjc),
                    fmt_spice_num(bp.mjc),
                    fmt_spice_num(bp.tf),
                    fmt_spice_num(bp.tr),
                    fmt_spice_num(bp.eg),
                    fmt_spice_num(bp.xti),
                    fmt_spice_num(bp.xtb),
                );
                if bp.vaf > 0.0 {
                    let _ = write!(mcard, " VAF={}", fmt_spice_num(bp.vaf));
                }
                if bp.var > 0.0 {
                    let _ = write!(mcard, " VAR={}", fmt_spice_num(bp.var));
                }
                if bp.ikf > 0.0 {
                    let _ = write!(mcard, " IKF={}", fmt_spice_num(bp.ikf));
                }
                mcard.push(')');
                models.push(mcard);
                n_devices += 1;
            }
            "el_opamp" => {
                let name = alloc_spice_name('X', &c.name, &mut used_names);
                let sname = format!("OMP_OPAMP_{name}");
                let a0 = p.num("a0").unwrap_or(1e5).max(1.0);
                let gbw = p.num("gbw").unwrap_or(10e6).max(1.0);
                let rin = p.num("rin").unwrap_or(1e12).max(1.0);
                let cin = p.num("cin").unwrap_or(2e-12).max(0.0);
                let rout = p.num("rout").unwrap_or(50.0).max(1e-3);
                let vos = p.num("vos").unwrap_or(0.0);
                // Dominant pole at fp = GBW / A0 with Rp = 1e6 Ohm => Cp = A0 / (2*pi*GBW*Rp)
                let rp = 1e6;
                let gm_p = a0 / rp;
                let cp = a0 / (std::f64::consts::TAU * gbw * rp);
                let _ = writeln!(
                    body,
                    "{name} {} {} {} {} {} {sname}",
                    nd("inp"),
                    nd("inm"),
                    nd("out"),
                    nd("vdd"),
                    nd("vss")
                );
                let mut sc = String::new();
                let _ = writeln!(sc, ".SUBCKT {sname} inp inm out vdd vss");
                let _ = writeln!(sc, "V_os inp inp_eff DC {}", fmt_spice_num(vos));
                let _ = writeln!(sc, "R_in inp_eff inm {}", fmt_spice_num(rin));
                if cin > 0.0 {
                    let _ = writeln!(sc, "C_in inp_eff inm {}", fmt_spice_num(cin));
                }
                let _ = writeln!(sc, "G_p 0 n_pole inp_eff inm {}", fmt_spice_num(gm_p));
                let _ = writeln!(sc, "R_p n_pole 0 {}", fmt_spice_num(rp));
                let _ = writeln!(sc, "C_p n_pole 0 {}", fmt_spice_num(cp));
                let _ = writeln!(sc, "E_buf n_buf 0 n_pole 0 1");
                let _ = writeln!(sc, "R_out n_buf out {}", fmt_spice_num(rout));
                let _ = writeln!(sc, ".ENDS {sname}");
                subckts.push(sc);
                n_devices += 1;
            }
            "el_ammeter" => {
                let name = alloc_spice_name('V', &c.name, &mut used_names);
                let _ = writeln!(body, "{name} {} {} 0 ; Ammeter '{}'", nd("p"), nd("n"), c.name);
                n_devices += 1;
            }
            "el_voltmeter" => {
                let nn = if nets.pins.get(&nets.n(c.id, "n")).copied().unwrap_or(0) <= 1 && nets.n(c.id, "n") != 0 {
                    "0".to_string()
                } else {
                    nd("n")
                };
                let _ = writeln!(body, "* Voltmeter '{}' across {} and {}", c.name, nd("p"), nn);
            }
            "el_zprobe" => {
                let _ = writeln!(body, "* Impedance Probe '{}' across {} and {}", c.name, nd("p"), nd("n"));
                let _ = writeln!(
                    body,
                    "* (For SPICE AC impedance: add I_ztest_{} {} {} AC 1 and plot V({}, {}) )",
                    spice_ident(&c.name),
                    nd("n"),
                    nd("p"),
                    nd("p"),
                    nd("n")
                );
            }
            other => {
                let pins: Vec<String> = crate::library::interfaces_of(c)
                    .into_iter()
                    .filter(|pt| matches!(pt.domain, crate::library::Domain::Electric))
                    .map(|pt| format!("{}={}", pt.name, nd(&pt.name)))
                    .collect();
                let _ = writeln!(body, "* [not exported to SPICE] {other} '{}' ({})", c.name, pins.join(", "));
            }
        }
    }

    let mut out = String::new();
    let _ = writeln!(out, "* OpenMultiPhysics SPICE netlist: {}", proj.name);
    let _ = writeln!(
        out,
        "* Generated from {} circuit component(s), {} electrical node(s) (0 = ground)",
        comps.len(),
        nets.n_nodes
    );
    let _ = writeln!(out, ".OPTIONS TEMP={}", fmt_spice_num(proj.study.circuit.t_amb));

    if opts.include_node_map {
        let mut by_node: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
        for c in &comps {
            for pt in crate::library::interfaces_of(c) {
                if matches!(pt.domain, crate::library::Domain::Electric) {
                    let n = nets.n(c.id, &pt.name);
                    by_node.entry(n).or_default().insert(format!("{}.{}", c.name, pt.name));
                }
            }
        }
        out.push_str("* --- Node connectivity map ---\n");
        for (n, pins) in by_node {
            let list: Vec<String> = pins.into_iter().collect();
            let _ = writeln!(out, "* {:<6} : {}", node_label(n), list.join(", "));
        }
    }

    out.push('\n');
    out.push_str(&body);

    if !models.is_empty() {
        out.push_str("\n* --- Device models ---\n");
        for m in &models {
            out.push_str(m);
            out.push('\n');
        }
    }
    if !subckts.is_empty() {
        out.push_str("\n* --- Behavioral subcircuits ---\n");
        for sc in &subckts {
            out.push_str(sc);
        }
    }

    if opts.include_analysis {
        out.push_str("\n* --- Study analysis ---\n");
        match proj.study.kind {
            StudyKind::Static | StudyKind::Modal | StudyKind::Buckling => {
                out.push_str(".OP\n");
            }
            StudyKind::Transient => {
                let dt = if proj.study.circuit.step > 0.0 { proj.study.circuit.step } else { proj.study.dt.max(1e-12) };
                let te = proj.study.t_end.max(dt);
                let uic = if proj.study.circuit.dc_init { "" } else { " UIC" };
                let _ = writeln!(out, ".TRAN {} {}{uic}", fmt_spice_num(dt), fmt_spice_num(te));
            }
            StudyKind::Frequency => {
                let f1 = proj.study.f_min.max(1e-9);
                let f2 = proj.study.f_max.max(f1);
                let nf = proj.study.n_freq.max(2);
                if proj.study.freq_log && f2 > f1 {
                    let decades = (f2 / f1).log10().max(1e-6);
                    let pts_per_dec = ((nf as f64 / decades).round() as usize).max(1);
                    let _ = writeln!(out, ".AC DEC {pts_per_dec} {} {}", fmt_spice_num(f1), fmt_spice_num(f2));
                } else {
                    let _ = writeln!(out, ".AC LIN {nf} {} {}", fmt_spice_num(f1), fmt_spice_num(f2));
                }
            }
            StudyKind::DcSweep => {
                let dc = &proj.study.dc_sweep;
                if let Some(sname) = comp_spice_name.get(&dc.primary_comp) {
                    let step =
                        if dc.steps > 1 { (dc.stop - dc.start) / (dc.steps - 1) as f64 } else { dc.stop - dc.start };
                    let step = if step == 0.0 { 1.0 } else { step };
                    let _ = writeln!(
                        out,
                        ".DC {sname} {} {} {}",
                        fmt_spice_num(dc.start),
                        fmt_spice_num(dc.stop),
                        fmt_spice_num(step)
                    );
                } else {
                    out.push_str(".OP\n");
                }
            }
        }
    }

    out.push_str("\n.END\n");
    Ok((out, n_devices))
}

/// Writes a SPICE netlist (`.cir`) of the project's electrical circuit to `path`.
pub fn export_spice(path: &Path, project: &Project, opts: &SpiceOptions) -> Result<ExportSummary, String> {
    let (text, n_devices) = export_spice_to_string(project, opts)?;
    let bytes = write_text_file(path, &text)?;
    Ok(ExportSummary {
        path: path.to_path_buf(),
        format: ExportFormat::Spice,
        bytes,
        records: n_devices,
        note: format!("SPICE netlist ({n_devices} device(s))"),
        extra_files: vec![],
    })
}

/// Writes a binary glTF 2.0 (`.glb`) 3D scene for one case result.
pub fn export_glb(
    path: &Path,
    results: &[CaseResult],
    case: Option<usize>,
    opts: &crate::gltf_export::GlbOptions,
) -> Result<ExportSummary, String> {
    let r = select_case(results, case)?;
    let bytes = crate::gltf_export::export_glb_file(path, r, opts)?;
    Ok(ExportSummary {
        path: path.to_path_buf(),
        format: ExportFormat::Glb,
        bytes,
        records: 1,
        note: format!("glTF 2.0 binary 3D scene ({bytes} bytes)"),
        extra_files: vec![],
    })
}

/// Writes an interactive Three.js + MuTracer (or offline WebGL2) HTML 3D results viewer for one case.
pub fn export_html3d(
    path: &Path,
    title: &str,
    results: &[CaseResult],
    case: Option<usize>,
    opts: &crate::html3d::Html3dOptions,
) -> Result<ExportSummary, String> {
    let r = select_case(results, case)?;
    let bytes = crate::html3d::export_html3d_file(path, title, r, opts)?;
    let label = match opts.mode {
        crate::html3d::HtmlViewerMode::Interactive => "Interactive Three.js + MuTracer HTML 3D viewer",
        crate::html3d::HtmlViewerMode::RayTraced => "Ray-traced MuTracer HTML 3D viewer",
        crate::html3d::HtmlViewerMode::Offline => "Offline WebGL2 HTML 3D viewer",
    };
    let qty_note = match &opts.include_quantities {
        None => String::new(),
        Some(set) if set.is_empty() => ", geometry only".to_string(),
        Some(set) => format!(", {} quantity/ies", set.len()),
    };
    Ok(ExportSummary {
        path: path.to_path_buf(),
        format: ExportFormat::Html3d,
        bytes,
        records: 1,
        note: format!("{label} ({bytes} bytes{qty_note})"),
        extra_files: vec![],
    })
}

// --------------------------------------------------------------------------- 6. OpenUSD .usdz archive exporter

/// Summary returned by [`export_usdz`].
#[derive(Clone, Debug)]
pub struct UsdzExportReport {
    pub path: PathBuf,
    pub bytes: usize,
    pub entries: usize,
    pub prims: usize,
    pub warnings: Vec<String>,
}

/// Packages files into a valid OpenUSD `.usdz` ZIP archive:
/// uncompressed (`Stored`, method 0) with every file payload aligned to a 64-byte boundary via
/// local-header extra-field padding per the OpenUSD USDZ specification.
pub fn write_usdz_zip(entries: &[(&str, &[u8])]) -> Result<Vec<u8>, String> {
    const DOS_TIME: u16 = 0;
    const DOS_DATE: u16 = (1 << 5) | 1;
    struct CentralRec<'a> {
        name: &'a str,
        crc: u32,
        size: u32,
        offset: u32,
    }
    let mut buf: Vec<u8> = Vec::with_capacity(entries.iter().map(|(_, d)| d.len() + 128).sum());
    let mut central: Vec<CentralRec<'_>> = Vec::with_capacity(entries.len());

    for &(name, data) in entries {
        if data.len() > u32::MAX as usize / 2 || buf.len() > u32::MAX as usize / 2 {
            return Err("USDZ archive exceeds 2 GiB ZIP32 limit".into());
        }
        let offset = buf.len() as u32;
        let name_bytes = name.as_bytes();
        // Compute padding so `buf.len() + 30 + name_len + extra_len` is a multiple of 64.
        // Whenever padding is needed, ensure `extra_len >= 4` so the 0x1986 ZIP extra header is valid.
        let unaligned = buf.len() + 30 + name_bytes.len();
        let rem = unaligned % 64;
        let extra_len = match rem {
            0 => 0,
            r if 64 - r < 4 => (64 - r) + 64,
            r => 64 - r,
        };
        let crc = crate::fmu_export::zipio::crc32(data);
        let size = data.len() as u32;

        buf.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        buf.extend_from_slice(&20u16.to_le_bytes()); // version needed
        buf.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 names
        buf.extend_from_slice(&0u16.to_le_bytes()); // method 0 = Stored (uncompressed)
        buf.extend_from_slice(&DOS_TIME.to_le_bytes());
        buf.extend_from_slice(&DOS_DATE.to_le_bytes());
        buf.extend_from_slice(&crc.to_le_bytes());
        buf.extend_from_slice(&size.to_le_bytes());
        buf.extend_from_slice(&size.to_le_bytes());
        buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(extra_len as u16).to_le_bytes());
        buf.extend_from_slice(name_bytes);
        if extra_len >= 4 {
            // Standard OpenUSD USDZ extra-field alignment header (tag 0x1986, payload zeros)
            buf.extend_from_slice(&0x1986u16.to_le_bytes());
            buf.extend_from_slice(&((extra_len - 4) as u16).to_le_bytes());
            buf.resize(buf.len() + extra_len - 4, 0u8);
        } else if extra_len > 0 {
            buf.resize(buf.len() + extra_len, 0u8);
        }
        debug_assert_eq!(buf.len() % 64, 0);
        buf.extend_from_slice(data);
        central.push(CentralRec { name, crc, size, offset });
    }

    let cd_start = buf.len();
    for c in &central {
        let name_bytes = c.name.as_bytes();
        buf.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        buf.extend_from_slice(&((3u16 << 8) | 20u16).to_le_bytes());
        buf.extend_from_slice(&20u16.to_le_bytes());
        buf.extend_from_slice(&0x0800u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&DOS_TIME.to_le_bytes());
        buf.extend_from_slice(&DOS_DATE.to_le_bytes());
        buf.extend_from_slice(&c.crc.to_le_bytes());
        buf.extend_from_slice(&c.size.to_le_bytes());
        buf.extend_from_slice(&c.size.to_le_bytes());
        buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes()); // extra len
        buf.extend_from_slice(&0u16.to_le_bytes()); // comment len
        buf.extend_from_slice(&0u16.to_le_bytes()); // disk start
        buf.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        buf.extend_from_slice(&((0o100644u32) << 16).to_le_bytes());
        buf.extend_from_slice(&c.offset.to_le_bytes());
        buf.extend_from_slice(name_bytes);
    }
    let cd_size = buf.len() - cd_start;
    if central.len() > u16::MAX as usize {
        return Err("USDZ archive has too many entries".into());
    }
    buf.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&(central.len() as u16).to_le_bytes());
    buf.extend_from_slice(&(central.len() as u16).to_le_bytes());
    buf.extend_from_slice(&(cd_size as u32).to_le_bytes());
    buf.extend_from_slice(&(cd_start as u32).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    Ok(buf)
}

fn usd_safe_ident(s: &str) -> String {
    let mut o: String = s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect();
    if o.is_empty() || o.as_bytes()[0].is_ascii_digit() {
        o.insert(0, '_');
    }
    o
}

/// Injects `/World/Looks` (`UsdShade::Material` + `UsdPreviewSurface`) and `rel material:binding`
/// entries into a `write_usd_physics_usda` document for components carrying material appearances.
fn enrich_physics_usda_with_looks(project: &Project, base_usda: String) -> (String, usize) {
    let apps = crate::materials::component_appearances(project);
    if apps.is_empty() {
        return (base_usda, 0);
    }
    let mut looks = String::from("    def Scope \"Looks\"\n    {\n");
    let mut used_names: HashSet<String> = HashSet::new();
    let mut mat_path_by_comp: HashMap<String, String> = HashMap::new();
    let mut added_prims = 1usize;

    // Deduplicate identical appearance names by component material id / component name
    let mut mat_names_by_id: HashMap<String, String> = HashMap::new();
    for c in &project.components {
        let Some(app) = apps.get(&c.id) else { continue };
        let key = c.material.clone().unwrap_or_else(|| format!("comp_{}", c.id));
        let mname = if let Some(existing) = mat_names_by_id.get(&key) {
            existing.clone()
        } else {
            let base = usd_safe_ident(c.material.as_deref().unwrap_or(&c.name));
            let mut n = base.clone();
            let mut k = 2usize;
            while !used_names.insert(n.clone()) {
                n = format!("{base}_{k}");
                k += 1;
            }
            let r = crate::colormap::srgb_to_linear(app.color[0] as f32 / 255.0);
            let g = crate::colormap::srgb_to_linear(app.color[1] as f32 / 255.0);
            let b = crate::colormap::srgb_to_linear(app.color[2] as f32 / 255.0);
            let p = format!("/World/Looks/{n}");
            let _ = writeln!(looks, "        def Material \"{n}\"");
            let _ = writeln!(looks, "        {{");
            let _ = writeln!(looks, "            token outputs:surface.connect = <{p}/Surface.outputs:surface>");
            let _ = writeln!(looks, "            def Shader \"Surface\"");
            let _ = writeln!(looks, "            {{");
            let _ = writeln!(looks, "                uniform token info:id = \"UsdPreviewSurface\"");
            let _ = writeln!(looks, "                color3f inputs:diffuseColor = ({r:.6}, {g:.6}, {b:.6})");
            let _ = writeln!(looks, "                float inputs:metallic = {:.6}", app.metallic.clamp(0.0, 1.0));
            let _ = writeln!(looks, "                float inputs:roughness = {:.6}", app.roughness.clamp(0.0, 1.0));
            let _ = writeln!(looks, "                float inputs:opacity = {:.6}", app.opacity.clamp(0.0, 1.0));
            let _ = writeln!(looks, "                float inputs:ior = {:.6}", app.ior.clamp(1.0, 4.0));
            let _ = writeln!(looks, "            }}");
            let _ = writeln!(looks, "        }}");
            added_prims += 2;
            mat_names_by_id.insert(key, n.clone());
            n
        };
        mat_path_by_comp.insert(usd_safe_ident(&c.name), format!("/World/Looks/{mname}"));
    }
    looks.push_str("    }\n\n");

    let mut out = if let Some(idx) = base_usda.find("def Xform \"World\"\n{\n") {
        let ins = idx + "def Xform \"World\"\n{\n".len();
        let mut s = String::with_capacity(base_usda.len() + looks.len() + 256);
        s.push_str(&base_usda[..ins]);
        s.push_str(&looks);
        s.push_str(&base_usda[ins..]);
        s
    } else {
        base_usda
    };

    // Inject `rel material:binding = </World/Looks/...>` inside each matching rigid-body prim
    for (body_ident, mat_path) in mat_path_by_comp {
        let needle = format!("def Xform \"{body_ident}\" (");
        if let Some(pos) = out.find(&needle)
            && let Some(brace_rel) = out[pos..].find(")\n            {\n")
        {
            let ins = pos + brace_rel + ")\n            {\n".len();
            let bind_line = format!("                rel material:binding = <{mat_path}>\n");
            out.insert_str(ins, &bind_line);
        }
    }
    (out, added_prims)
}

/// Builds an in-memory `.usdz` archive containing the generated `.usda` scene (`UsdGeom::Mesh` +
/// `UsdShade::UsdPreviewSurface` + `UsdPhysics` bodies/joints) plus any referenced textures.
pub fn export_usdz_bytes(
    project: &Project,
    result: Option<&CaseResult>,
) -> Result<(Vec<u8>, UsdzExportReport), String> {
    let mut warnings: Vec<String> = Vec::new();
    let mut archive_entries: Vec<(String, Vec<u8>)> = Vec::new();
    let mut prim_count = 0usize;

    #[cfg(not(target_arch = "wasm32"))]
    let used_visual_export = if let Some(res) = result
        && res.frame_count() > 0
        && !res.visuals.is_empty()
    {
        if let Some(res_hook) = crate::demo_registry::run_usdz_scene_hook(project, res) {
            match res_hook {
                Ok((pcount, warns, entries)) => {
                    prim_count = pcount;
                    warnings.extend(warns);
                    archive_entries.extend(entries);
                    true
                }
                Err(e) => {
                    warnings.push(format!("visual USD capture fallback to UsdPhysics-only scene: {e}"));
                    archive_entries.clear();
                    false
                }
            }
        } else {
            false
        }
    } else {
        false
    };

    #[cfg(target_arch = "wasm32")]
    let used_visual_export = {
        let _ = result;
        false
    };

    if !used_visual_export {
        let base_usda = crate::demo_registry::run_usdz_physics_usda(project)?;
        let (usda, extra_prims) = enrich_physics_usda_with_looks(project, base_usda);
        prim_count = usda.matches("def ").count().max(extra_prims);
        archive_entries.push(("scene.usda".to_string(), usda.into_bytes()));
    }

    let refs: Vec<(&str, &[u8])> = archive_entries.iter().map(|(n, b)| (n.as_str(), b.as_slice())).collect();
    let zip_bytes = write_usdz_zip(&refs)?;
    let report = UsdzExportReport {
        path: PathBuf::new(),
        bytes: zip_bytes.len(),
        entries: archive_entries.len(),
        prims: prim_count,
        warnings,
    };
    Ok((zip_bytes, report))
}

/// Exports an OpenMultiPhysics [`Project`] (and optional simulation [`CaseResult`]) to a valid
/// uncompressed, 64-byte-aligned OpenUSD `.usdz` archive at `path`.
pub fn export_usdz(path: &Path, project: &Project, result: Option<&CaseResult>) -> Result<UsdzExportReport, String> {
    let (bytes, mut report) = export_usdz_bytes(project, result)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create directory {}: {e}", parent.display()))?;
    }
    std::fs::write(path, &bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    report.path = path.to_path_buf();
    Ok(report)
}

// --------------------------------------------------------------------------- unit tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Value;
    use crate::run::{ChannelMeta, Curve, CurveDomain};
    use std::sync::Arc;

    fn sample_case_result() -> CaseResult {
        CaseResult {
            case: 0,
            case_name: "Nominal".into(),
            kind: StudyKind::Transient,
            channels: vec![
                ChannelMeta { comp: "R1".into(), name: "voltage".into(), unit: "V".into() },
                ChannelMeta { comp: "R1".into(), name: "current".into(), unit: "A".into() },
            ],
            time: vec![0.0, 1e-3, 2e-3],
            data: vec![vec![0.0, 2.5, 5.0], vec![0.0, 2.5e-3, 5e-3]],
            frames: vec![],
            modes: vec![],
            spectra: vec![],
            visuals: vec![],
            arrows: vec![],
            fields: vec![],
            metrics: vec![("R1".into(), "power".into(), 0.025, "W".into())],
            size: 1.0,
            log: vec![],
            error: None,
            wall_time: 0.01,
            n_coords: (0, 0, 0),
            field_name: String::new(),
            harmonics: vec![],
            flow: None,
            flow_frames: vec![],
            audio: vec![],
            curves: vec![Curve {
                comp: "M1".into(),
                name: "drain current".into(),
                x_name: "Vds".into(),
                x_unit: "V".into(),
                unit: "A".into(),
                x: vec![0.0, 1.0, 2.0],
                y: vec![0.0, 1e-3, 2e-3],
                log_x: false,
                log_y: false,
                domain: CurveDomain::Circuit,
            }],
            pathways: vec![],
            circ: None,
            mech: None,
            therm: None,
            vehicles: vec![],
            cfd: None,
            nozzle_fields: vec![],
            pde_fields: vec![],
            mag: None,
            mag_3d: None,
            sensor_raw: vec![],
            audit: None,
            topopt: None,
            store: None,
            store_key: crate::result_store::StoreKey::fresh(),
            sections: Default::default(),
        }
    }

    #[test]
    fn csv_export_matches_layout_and_filters() {
        let res = vec![sample_case_result()];
        let csv = export_csv_to_string(&res, Some(0), &CsvOptions::default()).unwrap();
        assert!(csv.contains("time [s],R1: voltage [V],R1: current [A]"));
        assert!(csv.contains("0.002,5,0.005"));
        assert!(csv.contains("# metrics"));
        assert!(csv.contains("# curve: M1: drain current [A] over Vds [V]"));

        let filtered = export_csv_to_string(
            &res,
            Some(0),
            &CsvOptions {
                channels: Some(vec!["voltage".into()]),
                include_metrics: false,
                include_curves: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(filtered.contains("R1: voltage [V]"));
        assert!(!filtered.contains("R1: current [A]"));
    }

    #[test]
    fn touchstone_s1p_from_zprobe() {
        let mut res = sample_case_result();
        res.kind = StudyKind::Frequency;
        // Pure 50 Ohm => S11 = 0 + 0j; 150 Ohm => S11 = (150-50)/(150+50) = 0.5 + 0j
        res.spectra = vec![
            Spectrum {
                comp: "Z1".into(),
                name: "|Z|".into(),
                unit: "Ω".into(),
                freq: vec![1e3, 1e6],
                data: vec![50.0, 150.0],
            },
            Spectrum {
                comp: "Z1".into(),
                name: "Z phase".into(),
                unit: "deg".into(),
                freq: vec![1e3, 1e6],
                data: vec![0.0, 0.0],
            },
        ];
        let (ts, ports, nf) = export_touchstone_to_string(&res, &TouchstoneOptions::default()).unwrap();
        assert_eq!(ports, 1);
        assert_eq!(nf, 2);
        assert!(ts.contains("# HZ S RI R 50"));
        let data_lines: Vec<&str> =
            ts.lines().filter(|l| !l.starts_with('!') && !l.starts_with('#') && !l.is_empty()).collect();
        assert_eq!(data_lines.len(), 2);
        let r0: Vec<f64> = data_lines[0].split_whitespace().map(|s| s.parse().unwrap()).collect();
        let r1: Vec<f64> = data_lines[1].split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert!((r0[1]).abs() < 1e-12 && (r0[2]).abs() < 1e-12);
        assert!((r1[1] - 0.5).abs() < 1e-12 && (r1[2]).abs() < 1e-12);
    }

    #[test]
    fn vtk_fe_mesh_xml_structure() {
        let mut res = sample_case_result();
        res.visuals.push(Visual::Mesh {
            comp: 1,
            src: NodeSrc::Global,
            nodes: Arc::new(vec![0, 1, 2]),
            tris: Arc::new(vec![[0, 1, 2]]),
            tri_elem: Arc::new(vec![0]),
            lines: Arc::new(vec![]),
            color: [100, 150, 200],
            name: "Plate".into(),
            stress: Some(0),
            scalar: false,
            efield: None,
            line_radius: 0.0,
        });
        res.frames.push(Snapshot {
            t: 0.0,
            nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            stress: vec![vec![0.0]],
            ..Default::default()
        });
        res.frames.push(Snapshot {
            t: 0.1,
            nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.01], [0.0, 1.0, 0.02]],
            stress: vec![vec![1.5e7]],
            ..Default::default()
        });
        let (xml, _) = export_vtu_to_string(&res, &VtkOptions::default()).unwrap();
        assert!(xml.contains("<VTKFile type=\"UnstructuredGrid\""));
        assert!(xml.contains("NumberOfPoints=\"3\" NumberOfCells=\"1\""));
        assert!(xml.contains("Name=\"displacement\""));
        assert!(xml.contains("Name=\"von_mises_stress_Pa\""));
    }

    #[test]
    fn spice_rc_lowpass_netlist() {
        let mut proj = Project::default();
        proj.name = "RC Filter".into();
        proj.study.kind = StudyKind::Frequency;
        proj.study.f_min = 10.0;
        proj.study.f_max = 1e6;
        proj.study.n_freq = 50;
        proj.study.freq_log = true;

        let gnd = proj.add("el_ground", [0.0, 0.0]);
        let vin = proj.add("el_vsource", [0.0, 100.0]);
        let r1 = proj.add("el_resistor", [100.0, 100.0]);
        let c1 = proj.add("el_capacitor", [200.0, 100.0]);
        proj.comp_mut(vin).unwrap().name = "Vin".into();
        proj.comp_mut(r1).unwrap().name = "R1".into();
        proj.comp_mut(c1).unwrap().name = "C1".into();
        proj.comp_mut(r1).unwrap().params.insert("r".into(), Value::Num(1e3));
        proj.comp_mut(c1).unwrap().params.insert("c".into(), Value::Num(1e-6));
        proj.connect((vin, "n"), (gnd, "p"));
        proj.connect((c1, "n"), (gnd, "p"));
        proj.connect((vin, "p"), (r1, "p"));
        proj.connect((r1, "n"), (c1, "p"));

        let (net, n_dev) = export_spice_to_string(&proj, &SpiceOptions::default()).unwrap();
        assert_eq!(n_dev, 3);
        assert!(net.contains("Vin "));
        assert!(net.contains("R1 "));
        assert!(net.contains("C1 "));
        assert!(net.contains(".AC DEC "));
        assert!(net.contains(".END"));
    }

    /// Splits one CSV record (RFC 4180: quoted cells, doubled quotes) without any line breaks inside.
    fn split_csv_record(line: &str) -> Vec<String> {
        let (mut out, mut cell, mut quoted) = (vec![], String::new(), false);
        let mut it = line.chars().peekable();
        while let Some(c) = it.next() {
            match (quoted, c) {
                (true, '"') if it.peek() == Some(&'"') => {
                    cell.push('"');
                    it.next();
                }
                (true, '"') => quoted = false,
                (true, _) => cell.push(c),
                (false, '"') if cell.is_empty() => quoted = true,
                (false, ',') => out.push(std::mem::take(&mut cell)),
                (false, _) => cell.push(c),
            }
        }
        out.push(cell);
        out
    }

    /// Every printed value reads back as the same f64 (shortest round-trip digits), and names with
    /// commas and quotes survive the quoting. Reference: the stored numbers themselves, so the
    /// expected difference is exactly zero (bit equality, NaN equal to NaN).
    #[test]
    fn csv_round_trips_awkward_names_and_values() {
        let mut res = sample_case_result();
        res.channels = vec![
            ChannelMeta { comp: "Stage, 1".into(), name: "say \"hi\"".into(), unit: "m/s".into() },
            ChannelMeta { comp: "A".into(), name: "b".into(), unit: String::new() },
        ];
        res.time = vec![0.0, 1.0 / 3.0, 1e-300];
        res.data = vec![vec![1.0 / 3.0, -0.0, f64::NAN], vec![1e300, 2f64.sqrt(), -1e-7]];
        res.metrics.clear();
        res.curves.clear();
        res.spectra.clear();
        let opts = CsvOptions { include_header_comments: false, ..Default::default() };
        let text = export_csv_to_string(std::slice::from_ref(&res), None, &opts).unwrap();
        let mut lines = text.lines();
        let hdr = split_csv_record(lines.next().unwrap());
        assert_eq!(hdr, vec!["time [s]", "Stage, 1: say \"hi\" [m/s]", "A: b"], "header cells");
        for i in 0..res.time.len() {
            let row = split_csv_record(lines.next().unwrap());
            assert_eq!(row.len(), 3, "row {i}: {row:?}");
            let want = [res.time[i], res.data[0][i], res.data[1][i]];
            for (cell, w) in row.iter().zip(want) {
                let got: f64 = cell.parse().unwrap_or_else(|e| panic!("row {i}: cell {cell:?}: {e}"));
                assert!(
                    got.to_bits() == w.to_bits() || (got.is_nan() && w.is_nan()),
                    "row {i}: parsed {got:e}, stored {w:e}"
                );
            }
        }
    }

    /// SPICE cards carry the component attributes with full f64 round-trip precision (both in
    /// [1e-3, 1e6) and outside). The node names follow the topology: V - R1 - L1 - C1 in series,
    /// both ends of the chain on the ground node "0".
    #[test]
    fn spice_cards_carry_the_attribute_values() {
        let mut proj = Project::default();
        proj.name = "Series chain".into();
        proj.study.kind = StudyKind::Transient;
        let gnd = proj.add("el_ground", [0.0, 0.0]);
        let vin = proj.add("el_vsource", [0.0, 100.0]);
        let r1 = proj.add("el_resistor", [100.0, 100.0]);
        let l1 = proj.add("el_inductor", [200.0, 100.0]);
        let c1 = proj.add("el_capacitor", [300.0, 100.0]);
        for (id, nm) in [(vin, "Vin"), (r1, "R1"), (l1, "L1"), (c1, "C1")] {
            proj.comp_mut(id).unwrap().name = nm.into();
        }
        let (r, l, c, v) = (1.234567890123e7, 2.2e-3, 4.71234567890123e-9, 12.0);
        proj.comp_mut(r1).unwrap().params.insert("r".into(), Value::Num(r));
        proj.comp_mut(l1).unwrap().params.insert("l".into(), Value::Num(l));
        proj.comp_mut(l1).unwrap().params.insert("r".into(), Value::Num(0.0));
        proj.comp_mut(c1).unwrap().params.insert("c".into(), Value::Num(c));
        proj.comp_mut(vin).unwrap().params.insert("wave".into(), Value::Choice("Function".into()));
        proj.comp_mut(vin).unwrap().params.insert("fn".into(), Value::Func(FnSpec::Const { v }));
        proj.connect((vin, "n"), (gnd, "p"));
        proj.connect((c1, "n"), (gnd, "p"));
        proj.connect((vin, "p"), (r1, "p"));
        proj.connect((r1, "n"), (l1, "p"));
        proj.connect((l1, "n"), (c1, "p"));
        let (net, n_dev) = export_spice_to_string(&proj, &SpiceOptions::default()).unwrap();
        assert_eq!(n_dev, 4, "devices exported");
        let card = |name: &str| -> Vec<String> {
            net.lines()
                .find(|ln| ln.starts_with(&format!("{name} ")))
                .unwrap_or_else(|| panic!("no card {name} in\n{net}"))
                .split_whitespace()
                .map(String::from)
                .collect()
        };
        let val = |tok: &str, want: f64, what: &str| {
            let got: f64 = tok.parse().unwrap_or_else(|e| panic!("{what}: {tok:?}: {e}"));
            assert!(((got - want) / want).abs() <= 1e-15, "{what}: card says {got:e}, attribute is {want:e}");
        };
        let (cv, cr, cl, cc) = (card("Vin"), card("R1"), card("L1"), card("C1"));
        assert_eq!(cv[3], "DC", "source card: {cv:?}");
        val(&cv[4], v, "Vin DC");
        val(&cr[3], r, "R1");
        val(&cl[3], l, "L1");
        val(&cc[3], c, "C1");
        // topology: V+ = R1.p, R1.n = L1.p, L1.n = C1.p, V- = C1.n = ground
        assert_eq!(cv[2], "0", "source minus on ground: {cv:?}");
        assert_eq!(cc[2], "0", "capacitor minus on ground: {cc:?}");
        assert_eq!(cv[1], cr[1], "V+ and R1 first node");
        assert_eq!(cr[2], cl[1], "R1 second node and L1 first node");
        assert_eq!(cl[2], cc[1], "L1 second node and C1 first node");
        assert_ne!(cv[1], "0", "the supply node must not be ground");

        // Step source with t0 = 0 must not emit duplicate PWL points at t = 0
        proj.comp_mut(vin)
            .unwrap()
            .params
            .insert("fn".into(), Value::Func(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1e-6, y1: 5.0 }));
        let (net0, _) = export_spice_to_string(&proj, &SpiceOptions::default()).unwrap();
        let line0 = net0.lines().find(|ln| ln.starts_with("Vin ")).unwrap();
        assert!(line0.contains("PWL(0 0 1e-6 5)"), "Step with t0=0 must not duplicate t=0: {line0}");

        // Step source with t0 > 0 keeps strictly increasing PWL breakpoints 0 < t0 < t1
        proj.comp_mut(vin)
            .unwrap()
            .params
            .insert("fn".into(), Value::Func(FnSpec::Step { t0: 2e-6, y0: 1.0, t1: 3e-6, y1: 5.0 }));
        let (net1, _) = export_spice_to_string(&proj, &SpiceOptions::default()).unwrap();
        let line1 = net1.lines().find(|ln| ln.starts_with("Vin ")).unwrap();
        assert!(
            line1.contains("PWL(0 1 2e-6 1 3e-6 5)"),
            "Step with t0>0 should emit 3 strictly increasing breakpoints: {line1}"
        );
    }
}
