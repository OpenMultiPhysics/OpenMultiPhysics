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
use std::io::Write as _;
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
            "touchstone" | "ts" | "s1p" | "s2p" | "s3p" | "s4p" | "s5p" | "s6p" | "s7p" | "s8p" | "s9p" | "snp" => {
                Some(Self::Touchstone)
            }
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
    /// Non-fatal warnings (for example, additional spatial domains skipped by single-domain VTU/VTKHDF export).
    pub warnings: Vec<String>,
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

const STREAM_BUF_CAPACITY: usize = 64 * 1024;

struct CountingWriter<W> {
    inner: W,
    bytes: usize,
}

impl<W: std::io::Write> CountingWriter<W> {
    fn new(inner: W) -> Self {
        Self { inner, bytes: 0 }
    }
}

impl<W: std::io::Write> std::io::Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.bytes += n;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create directory {}: {e}", parent.display()))?;
    }
    Ok(())
}

fn open_buffered_writer(path: &Path) -> Result<CountingWriter<std::io::BufWriter<std::fs::File>>, String> {
    ensure_parent_dir(path)?;
    let file = std::fs::File::create(path).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(CountingWriter::new(std::io::BufWriter::with_capacity(STREAM_BUF_CAPACITY, file)))
}

fn write_text_file(path: &Path, text: &str) -> Result<usize, String> {
    ensure_parent_dir(path)?;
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
    /// Include named circuit net voltage tables from `CaseResult::circ` (`# circuit net voltages`).
    pub include_circuit_nets: bool,
    /// Include 1D gas pipe spatial pressure / temperature / velocity / Mach profiles from
    /// `CaseResult::flow` and `CaseResult::flow_frames` (`# pipe profile: ...`).
    pub include_pipe_profiles: bool,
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
            include_circuit_nets: false,
            include_pipe_profiles: false,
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

fn select_csv_cases<'a>(results: &'a [CaseResult], case: Option<usize>) -> Result<Vec<&'a CaseResult>, String> {
    if results.is_empty() {
        return Err("no simulation results to export".into());
    }
    match case {
        None => Ok(results.iter().collect()),
        Some(idx) => {
            let v: Vec<&CaseResult> = results.iter().filter(|r| r.case == idx).collect();
            if v.is_empty() {
                let avail = results.iter().map(|r| r.case.to_string()).collect::<Vec<_>>().join(", ");
                return Err(format!("no results for case {idx} (available cases: {avail})"));
            }
            Ok(v)
        }
    }
}

/// Builds human-readable circuit net labels `(node_index, label)` for non-ground nets (`1..n_nodes`)
/// from a [`crate::circuit::viz::CircuitLayout`].
fn circuit_net_labels(layout: &crate::circuit::viz::CircuitLayout, n_v: usize) -> Vec<(usize, String)> {
    let n_nodes = layout.n_nodes.max(n_v);
    let mut pins_by_node: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for comp in &layout.comps {
        for pin in &comp.pins {
            if pin.node > 0 {
                pins_by_node.entry(pin.node as usize).or_default().push(format!("{}.{}", comp.name, pin.name));
            }
        }
    }
    let mut out = Vec::new();
    for node in 1..n_nodes {
        let label = match pins_by_node.get_mut(&node) {
            Some(list) if !list.is_empty() => {
                list.sort();
                list.dedup();
                let shown: Vec<&str> = list.iter().take(3).map(String::as_str).collect();
                let extra = list.len().saturating_sub(3);
                if extra > 0 {
                    format!("net_{node} ({} +{extra})", shown.join(" / "))
                } else {
                    format!("net_{node} ({})", shown.join(" / "))
                }
            }
            _ => format!("net_{node}"),
        };
        out.push((node, label));
    }
    out
}

fn has_circuit_nets(r: &CaseResult, filters: &Option<Vec<String>>) -> bool {
    let Some(circ) = &r.circ else { return false };
    let n_v = circ
        .frames
        .first()
        .map(|f| f.v.len())
        .or_else(|| circ.ac.first().map(|f| f.v.len()))
        .unwrap_or(0);
    if (circ.frames.is_empty() && circ.ac.is_empty()) || n_v <= 1 {
        return false;
    }
    circuit_net_labels(&circ.layout, n_v)
        .iter()
        .any(|(_, lbl)| matches_channel_filters(filters, "circuit", lbl))
}

fn has_pipe_profiles(r: &CaseResult, filters: &Option<Vec<String>>) -> bool {
    let Some(flow) = &r.flow else { return false };
    if flow.pipes.is_empty() || r.flow_frames.is_empty() {
        return false;
    }
    flow.pipes.iter().any(|p| p.n > 0 && matches_channel_filters(filters, &p.comp, "pipe profile"))
}

fn write_circuit_nets_section<W: std::io::Write>(
    w: &mut W,
    r: &CaseResult,
    filters: &Option<Vec<String>>,
    include_comments: bool,
    map_io: &impl Fn(std::io::Error) -> String,
) -> Result<usize, String> {
    let Some(circ) = &r.circ else { return Ok(0) };
    let mut rows = 0usize;

    if !circ.frames.is_empty() {
        let n_v = circ.frames.iter().map(|f| f.v.len()).max().unwrap_or(0);
        let nets: Vec<(usize, String)> = circuit_net_labels(&circ.layout, n_v)
            .into_iter()
            .filter(|(_, lbl)| matches_channel_filters(filters, "circuit", lbl))
            .collect();
        if !nets.is_empty() {
            if include_comments {
                w.write_all(b"# circuit net voltages\n").map_err(map_io)?;
            }
            w.write_all(b"time [s]").map_err(map_io)?;
            for (_, lbl) in &nets {
                write!(w, ",{}", csv_cell(&fmt_unit_hdr(lbl, "V"))).map_err(map_io)?;
            }
            w.write_all(b"\n").map_err(map_io)?;
            rows += 1;
            for fr in &circ.frames {
                write!(w, "{}", fr.t).map_err(map_io)?;
                for (node, _) in &nets {
                    let v = fr.v.get(*node).copied().unwrap_or(f32::NAN);
                    write!(w, ",{v}").map_err(map_io)?;
                }
                w.write_all(b"\n").map_err(map_io)?;
                rows += 1;
            }
            w.write_all(b"\n").map_err(map_io)?;
        }
    }

    if !circ.ac.is_empty() {
        let n_v = circ.ac.iter().map(|f| f.v.len()).max().unwrap_or(0);
        let nets: Vec<(usize, String)> = circuit_net_labels(&circ.layout, n_v)
            .into_iter()
            .filter(|(_, lbl)| matches_channel_filters(filters, "circuit", lbl))
            .collect();
        if !nets.is_empty() {
            if include_comments {
                w.write_all(b"# circuit net AC voltages\n").map_err(map_io)?;
            }
            w.write_all(b"frequency [Hz]").map_err(map_io)?;
            for (_, lbl) in &nets {
                write!(
                    w,
                    ",{},{},{},{}",
                    csv_cell(&format!("{lbl} Re [V]")),
                    csv_cell(&format!("{lbl} Im [V]")),
                    csv_cell(&format!("{lbl} |V| [V]")),
                    csv_cell(&format!("{lbl} phase [deg]")),
                )
                .map_err(map_io)?;
            }
            w.write_all(b"\n").map_err(map_io)?;
            rows += 1;
            for fr in &circ.ac {
                write!(w, "{}", fr.f).map_err(map_io)?;
                for (node, _) in &nets {
                    let [re, im] = fr.v.get(*node).copied().unwrap_or([f32::NAN, f32::NAN]);
                    let mag = (re as f64).hypot(im as f64);
                    let ph = (im as f64).atan2(re as f64).to_degrees();
                    write!(w, ",{re},{im},{mag},{ph}").map_err(map_io)?;
                }
                w.write_all(b"\n").map_err(map_io)?;
                rows += 1;
            }
            w.write_all(b"\n").map_err(map_io)?;
        }
    }
    Ok(rows)
}

fn write_pipe_profiles_section<W: std::io::Write>(
    w: &mut W,
    r: &CaseResult,
    frame_opt: Option<usize>,
    filters: &Option<Vec<String>>,
    include_comments: bool,
    map_io: &impl Fn(std::io::Error) -> String,
) -> Result<usize, String> {
    let Some(flow) = &r.flow else { return Ok(0) };
    if flow.pipes.is_empty() || r.flow_frames.is_empty() {
        return Ok(0);
    }
    let fi = frame_opt.unwrap_or(r.flow_frames.len() - 1).min(r.flow_frames.len() - 1);
    let fr = &r.flow_frames[fi];
    let stride = crate::gas::viz::CELL_STRIDE;
    let n_sp = flow.species.len();
    let mut rows = 0usize;

    for (pi, pipe) in flow.pipes.iter().enumerate() {
        if pipe.n == 0 || !matches_channel_filters(filters, &pipe.comp, "pipe profile") {
            continue;
        }
        let Some(cells) = fr.pipes.get(pi) else { continue };
        let n_cells = (cells.len() / stride).min(pipe.n);
        if n_cells == 0 {
            continue;
        }
        let sp_buf = fr.pipe_x.get(pi);
        let has_species = n_sp > 0 && sp_buf.is_some_and(|v| v.len() >= n_cells * n_sp);
        if include_comments {
            writeln!(w, "# pipe profile: {} (t = {} s, frame {}/{})", pipe.comp, fr.t, fi, r.flow_frames.len())
                .map_err(map_io)?;
        }
        w.write_all(b"x [m],pressure [Pa],temperature [K],velocity [m/s],density [kg/m^3],speed_of_sound [m/s],Mach [-]")
            .map_err(map_io)?;
        if has_species {
            for sp in &flow.species {
                write!(w, ",{}", csv_cell(&format!("X_{sp} [-]"))).map_err(map_io)?;
            }
        }
        w.write_all(b"\n").map_err(map_io)?;
        rows += 1;

        let stations = pipe.outline.as_ref().map(|o| o.stations.as_slice()).unwrap_or(&[]);
        for ci in 0..n_cells {
            let x = if stations.len() == pipe.n + 1 {
                0.5 * (stations[ci] as f64 + stations[ci + 1] as f64)
            } else {
                (ci as f64 + 0.5) * pipe.len / (pipe.n as f64)
            };
            let base = ci * stride;
            let p = cells[base];
            let temp = cells[base + 1];
            let vel = cells[base + 2];
            let rho = cells[base + 3];
            let a = cells[base + 4];
            let mach = if (a as f64).is_finite() && (a as f64) > 1e-12 { (vel as f64).abs() / (a as f64) } else { 0.0 };
            write!(w, "{x},{p},{temp},{vel},{rho},{a},{mach}").map_err(map_io)?;
            if has_species && let Some(sbuf) = sp_buf {
                for si in 0..n_sp {
                    write!(w, ",{}", sbuf[ci * n_sp + si]).map_err(map_io)?;
                }
            }
            w.write_all(b"\n").map_err(map_io)?;
            rows += 1;
        }
        w.write_all(b"\n").map_err(map_io)?;
    }
    Ok(rows)
}

fn has_csv_content(selected: &[&CaseResult], opts: &CsvOptions) -> bool {
    selected.iter().any(|r| {
        let has_time = r.sample_count() > 0
            && r.channels
                .iter()
                .enumerate()
                .any(|(i, ch)| r.channel_len(i) > 0 && matches_channel_filters(&opts.channels, &ch.comp, &ch.name));
        let has_metrics = opts.include_metrics
            && r.metrics
                .iter()
                .any(|(comp, name, _, _)| matches_channel_filters(&opts.channels, comp, name));
        let has_modes = opts.include_modes && !r.modes.is_empty();
        let has_curves = opts.include_curves
            && r.curves
                .iter()
                .any(|cv| !cv.x.is_empty() && matches_channel_filters(&opts.channels, &cv.comp, &cv.name));
        let has_spectra = opts.include_spectra
            && r.spectra
                .iter()
                .any(|sp| !sp.freq.is_empty() && matches_channel_filters(&opts.channels, &sp.comp, &sp.name));
        let has_circ = opts.include_circuit_nets && has_circuit_nets(r, &opts.channels);
        let has_pipes = opts.include_pipe_profiles && has_pipe_profiles(r, &opts.channels);
        has_time || has_metrics || has_modes || has_curves || has_spectra || has_circ || has_pipes
    })
}

/// Streams CSV output directly into `w` in fixed-size sample chunks without materializing the full
/// file in memory. Returns the number of non-empty, non-comment CSV rows written.
fn write_csv<W: std::io::Write>(
    w: &mut W,
    selected: &[&CaseResult],
    opts: &CsvOptions,
    err_ctx: &str,
) -> Result<usize, String> {
    let map_io = |e: std::io::Error| format!("cannot write {err_ctx}: {e}");
    if opts.include_header_comments {
        w.write_all(b"# OpenMultiPhysics CSV export (SI units; unit of every column in its header)\n")
            .map_err(&map_io)?;
    }

    let mut wrote_any = false;
    let mut rows = 0usize;
    for &r in selected {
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
            writeln!(w, "# case: {}", r.case_name).map_err(&map_io)?;
            // When no time-series table immediately follows `# case:`, separate the case header
            // from the first named section (`# metrics`, `# modes`, `# curve:`, `# spectrum:`)
            // with a blank line so each named section forms its own CSV block.
            if !has_time_table {
                w.write_all(b"\n").map_err(&map_io)?;
            }
        }
        if has_time_table {
            let is_static = r.kind == StudyKind::Static;
            let x_hdr = if is_static { "step" } else { "time [s]" };
            w.write_all(csv_cell(x_hdr).as_bytes()).map_err(&map_io)?;
            for &k in &ch_idx {
                let ch = &r.channels[k];
                let hdr = fmt_unit_hdr(&format!("{}: {}", ch.comp, ch.name), &ch.unit);
                write!(w, ",{}", csv_cell(&hdr)).map_err(&map_io)?;
            }
            w.write_all(b"\n").map_err(&map_io)?;
            rows += 1;
            const CHUNK: usize = 4096;
            for start in (0..n_samples).step_by(CHUNK) {
                let end = (start + CHUNK).min(n_samples);
                let ts = r.time_slice(start..end);
                let cols: Vec<Vec<f64>> = ch_idx.iter().map(|&k| r.channel_slice(k, start..end)).collect();
                for (i, &t) in ts.iter().enumerate() {
                    write!(w, "{t}").map_err(&map_io)?;
                    for col in &cols {
                        let v = col.get(i).copied().unwrap_or(f64::NAN);
                        write!(w, ",{v}").map_err(&map_io)?;
                    }
                    w.write_all(b"\n").map_err(&map_io)?;
                    rows += 1;
                }
            }
            w.write_all(b"\n").map_err(&map_io)?;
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
                    w.write_all(b"# metrics\n").map_err(&map_io)?;
                }
                w.write_all(b"component,metric,value,unit\n").map_err(&map_io)?;
                rows += 1;
                for (comp, name, val, unit) in ms {
                    let c_cell = csv_cell(comp);
                    if !c_cell.starts_with('#') {
                        rows += 1;
                    }
                    writeln!(w, "{},{},{},{}", c_cell, csv_cell(name), val, csv_cell(unit)).map_err(&map_io)?;
                }
                w.write_all(b"\n").map_err(&map_io)?;
                wrote_any = true;
            }
        }

        // 3. Modal table (buckling: the load factor λ, dimensionless, without damping or effective mass)
        if opts.include_modes && !r.modes.is_empty() {
            let buck = r.kind == StudyKind::Buckling;
            if opts.include_header_comments {
                w.write_all(if buck { b"# buckling modes\n" } else { b"# modes\n" }).map_err(&map_io)?;
            }
            if buck {
                w.write_all("mode,load factor λ\n".as_bytes()).map_err(&map_io)?;
                rows += 1;
                for (mi, m) in r.modes.iter().enumerate() {
                    writeln!(w, "{},{}", mi + 1, m.freq).map_err(&map_io)?;
                    rows += 1;
                }
            } else {
                w.write_all(b"mode,frequency [Hz],damping,eff_mass_x [kg],eff_mass_y [kg],eff_mass_z [kg]\n")
                    .map_err(&map_io)?;
                rows += 1;
                for (mi, m) in r.modes.iter().enumerate() {
                    writeln!(
                        w,
                        "{},{},{},{},{},{}",
                        mi + 1,
                        m.freq,
                        m.damping,
                        m.eff_mass[0],
                        m.eff_mass[1],
                        m.eff_mass[2]
                    )
                    .map_err(&map_io)?;
                    rows += 1;
                }
            }
            w.write_all(b"\n").map_err(&map_io)?;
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
                    writeln!(
                        w,
                        "# curve: {}: {} over {}",
                        cv.comp,
                        fmt_unit_hdr(&cv.name, &cv.unit),
                        fmt_unit_hdr(&cv.x_name, &cv.x_unit),
                    )
                    .map_err(&map_io)?;
                }
                let x_hdr = csv_cell(&fmt_unit_hdr(&cv.x_name, &cv.x_unit));
                let y_hdr = csv_cell(&fmt_unit_hdr(&cv.name, &cv.unit));
                if !x_hdr.starts_with('#') {
                    rows += 1;
                }
                writeln!(w, "{x_hdr},{y_hdr}").map_err(&map_io)?;
                for (&x, &y) in cv.x.iter().zip(&cv.y) {
                    writeln!(w, "{x},{y}").map_err(&map_io)?;
                    rows += 1;
                }
                w.write_all(b"\n").map_err(&map_io)?;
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
                    writeln!(w, "# spectrum: {}: {}", sp.comp, fmt_unit_hdr(&sp.name, &sp.unit)).map_err(&map_io)?;
                }
                writeln!(w, "frequency [Hz],{}", csv_cell(&fmt_unit_hdr(&sp.name, &sp.unit))).map_err(&map_io)?;
                rows += 1;
                for (&f, &v) in sp.freq.iter().zip(&sp.data) {
                    writeln!(w, "{f},{v}").map_err(&map_io)?;
                    rows += 1;
                }
                w.write_all(b"\n").map_err(&map_io)?;
                wrote_any = true;
            }
        }

        // 6. Named circuit net voltages (from CaseResult::circ)
        if opts.include_circuit_nets {
            let n = write_circuit_nets_section(w, r, &opts.channels, opts.include_header_comments, &map_io)?;
            if n > 0 {
                rows += n;
                wrote_any = true;
            }
        }

        // 7. Gas pipe spatial pressure / temperature / velocity / Mach profiles (from CaseResult::flow_frames)
        if opts.include_pipe_profiles {
            let n = write_pipe_profiles_section(w, r, None, &opts.channels, opts.include_header_comments, &map_io)?;
            if n > 0 {
                rows += n;
                wrote_any = true;
            }
        }
    }

    if !wrote_any {
        return Err("no matching channels, metrics, modes, curves, spectra, circuit nets, or pipe profiles found to export as CSV".into());
    }
    Ok(rows)
}

/// Companion CSV writer exporting named circuit net voltages (`CaseResult::circ`) to a UTF-8 CSV string.
pub fn export_circuit_nets_csv_to_string(results: &[CaseResult], case: Option<usize>) -> Result<String, String> {
    let selected = select_csv_cases(results, case)?;
    let mut buf = Vec::new();
    let map_io = |e: std::io::Error| format!("cannot write circuit net CSV buffer: {e}");
    buf.write_all(b"# OpenMultiPhysics Circuit Net Voltages CSV export (SI units)\n").map_err(&map_io)?;
    let mut rows = 0usize;
    for &r in &selected {
        writeln!(buf, "# case: {}", r.case_name).map_err(&map_io)?;
        rows += write_circuit_nets_section(&mut buf, r, &None, true, &map_io)?;
    }
    if rows == 0 {
        return Err("no circuit net voltage frames (CaseResult::circ) found to export as CSV".into());
    }
    String::from_utf8(buf).map_err(|e| format!("invalid UTF-8 in circuit net CSV export: {e}"))
}

/// Writes named circuit net voltages (`CaseResult::circ`) directly to a CSV file at `path`.
pub fn export_circuit_nets_csv(
    path: &Path,
    results: &[CaseResult],
    case: Option<usize>,
) -> Result<ExportSummary, String> {
    let text = export_circuit_nets_csv_to_string(results, case)?;
    let rows = text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).count();
    let bytes = write_text_file(path, &text)?;
    Ok(ExportSummary {
        path: path.to_path_buf(),
        format: ExportFormat::Csv,
        bytes,
        records: rows,
        note: format!("circuit net voltages CSV ({rows} rows)"),
        extra_files: vec![],
        warnings: vec![],
    })
}

/// Companion CSV writer exporting 1D gas pipe spatial pressure / temperature / velocity / Mach
/// profiles (`CaseResult::flow` + `CaseResult::flow_frames`) to a UTF-8 CSV string.
pub fn export_pipe_profiles_csv_to_string(
    results: &[CaseResult],
    case: Option<usize>,
    frame: Option<usize>,
) -> Result<String, String> {
    let selected = select_csv_cases(results, case)?;
    let mut buf = Vec::new();
    let map_io = |e: std::io::Error| format!("cannot write pipe profile CSV buffer: {e}");
    buf.write_all(b"# OpenMultiPhysics Gas Pipe Spatial Profiles CSV export (SI units)\n").map_err(&map_io)?;
    let mut rows = 0usize;
    for &r in &selected {
        writeln!(buf, "# case: {}", r.case_name).map_err(&map_io)?;
        rows += write_pipe_profiles_section(&mut buf, r, frame, &None, true, &map_io)?;
    }
    if rows == 0 {
        return Err("no gas pipe spatial frames (CaseResult::flow_frames) found to export as CSV".into());
    }
    String::from_utf8(buf).map_err(|e| format!("invalid UTF-8 in pipe profile CSV export: {e}"))
}

/// Writes 1D gas pipe spatial pressure / temperature / velocity / Mach profiles to a CSV file at `path`.
pub fn export_pipe_profiles_csv(
    path: &Path,
    results: &[CaseResult],
    case: Option<usize>,
    frame: Option<usize>,
) -> Result<ExportSummary, String> {
    let text = export_pipe_profiles_csv_to_string(results, case, frame)?;
    let rows = text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).count();
    let bytes = write_text_file(path, &text)?;
    Ok(ExportSummary {
        path: path.to_path_buf(),
        format: ExportFormat::Csv,
        bytes,
        records: rows,
        note: format!("gas pipe spatial profiles CSV ({rows} rows)"),
        extra_files: vec![],
        warnings: vec![],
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
    let selected = select_csv_cases(results, case)?;
    let mut buf = Vec::new();
    write_csv(&mut buf, &selected, opts, "CSV buffer")?;
    String::from_utf8(buf).map_err(|e| format!("invalid UTF-8 in CSV export: {e}"))
}

/// Writes simulation results directly to a CSV file at `path` using a chunked buffered writer.
pub fn export_csv(
    path: &Path,
    results: &[CaseResult],
    case: Option<usize>,
    opts: &CsvOptions,
) -> Result<ExportSummary, String> {
    let selected = select_csv_cases(results, case)?;
    if !has_csv_content(&selected, opts) {
        return Err("no matching channels, metrics, modes, curves, or spectra found to export as CSV".into());
    }
    let ctx = path.display().to_string();
    let mut w = open_buffered_writer(path)?;
    let rows = write_csv(&mut w, &selected, opts, &ctx)?;
    w.flush().map_err(|e| format!("cannot flush {}: {e}", path.display()))?;
    let bytes = w.bytes;
    let n_cases = selected.len();
    Ok(ExportSummary {
        path: path.to_path_buf(),
        format: ExportFormat::Csv,
        bytes,
        records: rows,
        note: format!("{n_cases} case(s), {rows} CSV rows"),
        extra_files: vec![],
        warnings: vec![],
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

/// Extended spatial field source selector covering all OpenMultiPhysics spatial result payloads,
/// including particles, multi-dimensional rocket nozzle fields, and complex frequency-response shapes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VtkExtendedSource {
    /// Automatically pick the richest available spatial field
    /// (`Fe` -> `Mag3d` -> `Mag2d` -> `Cfd` -> `Field` -> `Pde` -> `Nozzle` -> `Harmonics` -> `Particles`).
    #[default]
    Auto,
    Fe,
    Mag3d,
    Mag2d,
    Cfd,
    Field,
    Pde,
    /// Lagrangian particles (`Snapshot::particles`, SPH fluid particles, passive CFD particles) as `VTK_VERTEX`.
    Particles,
    /// Multi-dimensional 2D axisymmetric / 3D finite-volume rocket nozzle fields (`CaseResult::nozzle_fields`).
    Nozzle,
    /// Frequency-response complex displacement / temperature / stress shapes (`CaseResult::harmonics`).
    Harmonics,
}

impl From<VtkSource> for VtkExtendedSource {
    fn from(s: VtkSource) -> Self {
        match s {
            VtkSource::Auto => Self::Auto,
            VtkSource::Fe => Self::Fe,
            VtkSource::Mag3d => Self::Mag3d,
            VtkSource::Mag2d => Self::Mag2d,
            VtkSource::Cfd => Self::Cfd,
            VtkSource::Field => Self::Field,
            VtkSource::Pde => Self::Pde,
        }
    }
}

impl VtkExtendedSource {
    pub fn parse(s: &str) -> Option<Self> {
        if let Some(base) = VtkSource::parse(s) {
            return Some(base.into());
        }
        match s.trim().to_ascii_lowercase().as_str() {
            "particles" | "particle" | "sph" | "points" | "cloud" => Some(Self::Particles),
            "nozzle" | "nozzle_fv" | "nozzle_fields" => Some(Self::Nozzle),
            "harmonics" | "harmonic" | "frf" | "freq_response" => Some(Self::Harmonics),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fe => "fe",
            Self::Mag3d => "mag3d",
            Self::Mag2d => "mag2d",
            Self::Cfd => "cfd",
            Self::Field => "field",
            Self::Pde => "pde",
            Self::Particles => "particles",
            Self::Nozzle => "nozzle",
            Self::Harmonics => "harmonics",
        }
    }
}

/// Extended options for [`export_vtk_ext`], [`export_vtu_ext_to_string`], and [`export_vtkhdf_ext`],
/// adding explicit `mode_index` selection and extended sources (`Particles`, `Nozzle`, `Harmonics`)
/// while keeping [`VtkOptions`] source-compatible for all existing callers.
#[derive(Clone, Debug, Default)]
pub struct VtkExtendedOptions {
    pub vtk: VtkOptions,
    /// Optional extended source override (takes precedence over `vtk.source` when `Some`).
    pub source_ext: Option<VtkExtendedSource>,
    /// Optional 0-based modal shape index (`0..res.modes.len()`) when exporting modal FE shapes.
    /// `None` preserves default behavior (transient/static frames if present, otherwise mode `0`).
    pub mode_index: Option<usize>,
}

impl VtkExtendedOptions {
    pub fn from_vtk(vtk: VtkOptions) -> Self {
        Self { vtk, source_ext: None, mode_index: None }
    }

    pub fn effective_source(&self) -> VtkExtendedSource {
        self.source_ext.unwrap_or_else(|| VtkExtendedSource::from(self.vtk.source))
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

const VTK_VERTEX: u8 = 1;
const VTK_LINE: u8 = 3;
const VTK_TRIANGLE: u8 = 5;
const VTK_QUAD: u8 = 9;
const VTK_TETRA: u8 = 10;
const VTK_HEXAHEDRON: u8 = 12;
const VTK_WEDGE: u8 = 13;
const VTK_PYRAMID: u8 = 14;
const VTK_QUADRATIC_TETRA: u8 = 24;
const VTK_QUADRATIC_HEXAHEDRON: u8 = 25;

fn vtk_cell_node_count(vtk_type: u8) -> Option<usize> {
    match vtk_type {
        VTK_VERTEX => Some(1),
        VTK_LINE => Some(2),
        VTK_TRIANGLE => Some(3),
        VTK_QUAD | VTK_TETRA => Some(4),
        VTK_PYRAMID => Some(5),
        VTK_WEDGE => Some(6),
        VTK_HEXAHEDRON => Some(8),
        VTK_QUADRATIC_TETRA => Some(10),
        VTK_QUADRATIC_HEXAHEDRON => Some(20),
        _ => None,
    }
}

/// 3D solid FE volume-cell view resolved for one part during VTU / VTKHDF export.
///
/// Wraps [`crate::result::FeVolumeCells`] with VTK-ordered 3D cell connectivity (`VTK_TETRA = 10`,
/// `VTK_HEXAHEDRON = 12`, `VTK_WEDGE = 13`, `VTK_PYRAMID = 14`, `VTK_QUADRATIC_TETRA = 24`,
/// `VTK_QUADRATIC_HEXAHEDRON = 25`) and solver element-ID mapping (`elem_ids`), supporting both
/// VTU cumulative end-offsets (`offsets.len() == cell_count()`) and CSR offsets
/// (`offsets.len() == cell_count() + 1` with leading `0`).
#[derive(Clone, Debug)]
pub struct VtkVolumeMesh {
    pub comp: u32,
    pub name: String,
    pub src: NodeSrc,
    pub nodes: std::sync::Arc<Vec<i32>>,
    pub conn: std::sync::Arc<Vec<u32>>,
    pub offsets: std::sync::Arc<Vec<u32>>,
    pub vtk_types: std::sync::Arc<Vec<u8>>,
    pub elem_ids: std::sync::Arc<Vec<u32>>,
}

impl VtkVolumeMesh {
    /// Creates a [`VtkVolumeMesh`] from a [`crate::result::FeVolumeCells`] record (cheap `Arc` clones).
    pub fn from_fe_volume(vol: &crate::result::FeVolumeCells) -> Self {
        Self {
            comp: vol.comp,
            name: vol.name.clone(),
            src: vol.src,
            nodes: vol.nodes.clone(),
            conn: vol.conn.clone(),
            offsets: vol.offsets.clone(),
            vtk_types: vol.vtk_types.clone(),
            elem_ids: vol.elem_ids.clone(),
        }
    }

    /// Number of volume cells in this part.
    #[inline]
    pub fn cell_count(&self) -> usize {
        self.vtk_types.len()
    }

    /// Local node-index slice of volume cell `ci`, handling both VTU end-offsets and CSR offsets.
    #[inline]
    pub fn cell_conn(&self, ci: usize) -> Option<&[u32]> {
        let n_cells = self.vtk_types.len();
        if ci >= n_cells {
            return None;
        }
        let (s, e) = if self.offsets.len() == n_cells + 1 {
            (self.offsets[ci] as usize, self.offsets[ci + 1] as usize)
        } else if self.offsets.len() == n_cells {
            let s = if ci == 0 { 0 } else { self.offsets[ci - 1] as usize };
            (s, self.offsets[ci] as usize)
        } else {
            return None;
        };
        (s < e && e <= self.conn.len()).then(|| &self.conn[s..e])
    }
}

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

fn write_f32_ascii<W: std::io::Write>(out: &mut W, data: &[f32], per_line: usize) -> std::io::Result<()> {
    let per_line = per_line.max(1);
    for (i, &v) in data.iter().enumerate() {
        if i % per_line == 0 {
            out.write_all(b"          ")?;
        } else {
            out.write_all(b" ")?;
        }
        if v.is_finite() {
            write!(out, "{v:.7e}")?;
        } else {
            out.write_all(b"nan")?;
        }
        if (i + 1) % per_line == 0 || i + 1 == data.len() {
            out.write_all(b"\n")?;
        }
    }
    Ok(())
}

fn write_points_f32_ascii<W: std::io::Write>(out: &mut W, points: &[[f32; 3]], per_line: usize) -> std::io::Result<()> {
    let per_line = per_line.max(1);
    let total = points.len() * 3;
    for (pi, p) in points.iter().enumerate() {
        for (c, &v) in p.iter().enumerate() {
            let i = pi * 3 + c;
            if i % per_line == 0 {
                out.write_all(b"          ")?;
            } else {
                out.write_all(b" ")?;
            }
            if v.is_finite() {
                write!(out, "{v:.7e}")?;
            } else {
                out.write_all(b"nan")?;
            }
            if (i + 1) % per_line == 0 || i + 1 == total {
                out.write_all(b"\n")?;
            }
        }
    }
    Ok(())
}

fn write_i32_ascii<W: std::io::Write>(out: &mut W, data: &[i32], per_line: usize) -> std::io::Result<()> {
    let per_line = per_line.max(1);
    for (i, &v) in data.iter().enumerate() {
        if i % per_line == 0 {
            out.write_all(b"          ")?;
        } else {
            out.write_all(b" ")?;
        }
        write!(out, "{v}")?;
        if (i + 1) % per_line == 0 || i + 1 == data.len() {
            out.write_all(b"\n")?;
        }
    }
    Ok(())
}

fn write_u8_ascii<W: std::io::Write>(out: &mut W, data: &[u8], per_line: usize) -> std::io::Result<()> {
    let per_line = per_line.max(1);
    for (i, &v) in data.iter().enumerate() {
        if i % per_line == 0 {
            out.write_all(b"          ")?;
        } else {
            out.write_all(b" ")?;
        }
        write!(out, "{v}")?;
        if (i + 1) % per_line == 0 || i + 1 == data.len() {
            out.write_all(b"\n")?;
        }
    }
    Ok(())
}

impl VtkGrid {
    fn write_vtu_xml<W: std::io::Write>(&self, out: &mut W, err_ctx: &str) -> Result<(), String> {
        let n_pts = self.points.len();
        let n_cells = self.types.len();
        if n_pts == 0 || n_cells == 0 {
            return Err("VTK grid is empty (0 points or 0 cells)".into());
        }
        let map_io = |e: std::io::Error| format!("cannot write {err_ctx}: {e}");
        out.write_all(b"<?xml version=\"1.0\"?>\n").map_err(&map_io)?;
        out.write_all(b"<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n")
            .map_err(&map_io)?;
        out.write_all(b"  <UnstructuredGrid>\n").map_err(&map_io)?;
        writeln!(out, "    <Piece NumberOfPoints=\"{n_pts}\" NumberOfCells=\"{n_cells}\">").map_err(&map_io)?;

        // PointData
        if !self.point_f32.is_empty() || !self.point_i32.is_empty() {
            out.write_all(b"      <PointData>\n").map_err(&map_io)?;
            for arr in &self.point_f32 {
                if arr.data.len() != n_pts * arr.n_comp {
                    continue;
                }
                let name = xml_escape(&arr.name);
                if arr.n_comp > 1 {
                    writeln!(
                        out,
                        "        <DataArray type=\"Float32\" Name=\"{name}\" NumberOfComponents=\"{}\" format=\"ascii\">",
                        arr.n_comp
                    )
                    .map_err(&map_io)?;
                } else {
                    writeln!(out, "        <DataArray type=\"Float32\" Name=\"{name}\" format=\"ascii\">")
                        .map_err(&map_io)?;
                }
                write_f32_ascii(out, &arr.data, if arr.n_comp == 3 || arr.n_comp == 6 { 6 } else { 8 }).map_err(&map_io)?;
                out.write_all(b"        </DataArray>\n").map_err(&map_io)?;
            }
            for arr in &self.point_i32 {
                if arr.data.len() != n_pts * arr.n_comp {
                    continue;
                }
                let name = xml_escape(&arr.name);
                if arr.n_comp > 1 {
                    writeln!(
                        out,
                        "        <DataArray type=\"Int32\" Name=\"{name}\" NumberOfComponents=\"{}\" format=\"ascii\">",
                        arr.n_comp
                    )
                    .map_err(&map_io)?;
                } else {
                    writeln!(out, "        <DataArray type=\"Int32\" Name=\"{name}\" format=\"ascii\">")
                        .map_err(&map_io)?;
                }
                write_i32_ascii(out, &arr.data, 12).map_err(&map_io)?;
                out.write_all(b"        </DataArray>\n").map_err(&map_io)?;
            }
            out.write_all(b"      </PointData>\n").map_err(&map_io)?;
        }

        // CellData
        if !self.cell_f32.is_empty() || !self.cell_i32.is_empty() {
            out.write_all(b"      <CellData>\n").map_err(&map_io)?;
            for arr in &self.cell_f32 {
                if arr.data.len() != n_cells * arr.n_comp {
                    continue;
                }
                let name = xml_escape(&arr.name);
                if arr.n_comp > 1 {
                    writeln!(
                        out,
                        "        <DataArray type=\"Float32\" Name=\"{name}\" NumberOfComponents=\"{}\" format=\"ascii\">",
                        arr.n_comp
                    )
                    .map_err(&map_io)?;
                } else {
                    writeln!(out, "        <DataArray type=\"Float32\" Name=\"{name}\" format=\"ascii\">")
                        .map_err(&map_io)?;
                }
                write_f32_ascii(out, &arr.data, if arr.n_comp == 3 || arr.n_comp == 6 { 6 } else { 8 }).map_err(&map_io)?;
                out.write_all(b"        </DataArray>\n").map_err(&map_io)?;
            }
            for arr in &self.cell_i32 {
                if arr.data.len() != n_cells * arr.n_comp {
                    continue;
                }
                let name = xml_escape(&arr.name);
                if arr.n_comp > 1 {
                    writeln!(
                        out,
                        "        <DataArray type=\"Int32\" Name=\"{name}\" NumberOfComponents=\"{}\" format=\"ascii\">",
                        arr.n_comp
                    )
                    .map_err(&map_io)?;
                } else {
                    writeln!(out, "        <DataArray type=\"Int32\" Name=\"{name}\" format=\"ascii\">")
                        .map_err(&map_io)?;
                }
                write_i32_ascii(out, &arr.data, 12).map_err(&map_io)?;
                out.write_all(b"        </DataArray>\n").map_err(&map_io)?;
            }
            out.write_all(b"      </CellData>\n").map_err(&map_io)?;
        }

        // Points (streamed directly without flattening into a temporary Vec<f32>)
        out.write_all(b"      <Points>\n").map_err(&map_io)?;
        out.write_all(b"        <DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">\n")
            .map_err(&map_io)?;
        write_points_f32_ascii(out, &self.points, 6).map_err(&map_io)?;
        out.write_all(b"        </DataArray>\n").map_err(&map_io)?;
        out.write_all(b"      </Points>\n").map_err(&map_io)?;

        // Cells
        out.write_all(b"      <Cells>\n").map_err(&map_io)?;
        out.write_all(b"        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n")
            .map_err(&map_io)?;
        write_i32_ascii(out, &self.connectivity, 12).map_err(&map_io)?;
        out.write_all(b"        </DataArray>\n").map_err(&map_io)?;
        out.write_all(b"        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n")
            .map_err(&map_io)?;
        write_i32_ascii(out, &self.offsets, 12).map_err(&map_io)?;
        out.write_all(b"        </DataArray>\n").map_err(&map_io)?;
        out.write_all(b"        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n")
            .map_err(&map_io)?;
        write_u8_ascii(out, &self.types, 16).map_err(&map_io)?;
        out.write_all(b"        </DataArray>\n").map_err(&map_io)?;
        out.write_all(b"      </Cells>\n").map_err(&map_io)?;

        out.write_all(b"    </Piece>\n").map_err(&map_io)?;
        out.write_all(b"  </UnstructuredGrid>\n").map_err(&map_io)?;
        out.write_all(b"</VTKFile>\n").map_err(&map_io)?;
        Ok(())
    }

    fn write_vtu_file(&self, path: &Path) -> Result<usize, String> {
        if self.points.is_empty() || self.types.is_empty() {
            return Err("VTK grid is empty (0 points or 0 cells)".into());
        }
        let ctx = path.display().to_string();
        let mut w = open_buffered_writer(path)?;
        self.write_vtu_xml(&mut w, &ctx)?;
        w.flush().map_err(|e| format!("cannot flush {}: {e}", path.display()))?;
        Ok(w.bytes)
    }

    fn to_vtu_xml(&self) -> Result<String, String> {
        let mut buf = Vec::with_capacity(self.points.len() * 36 + self.types.len() * 24 + 1024);
        self.write_vtu_xml(&mut buf, "VTU buffer")?;
        String::from_utf8(buf).map_err(|e| format!("invalid UTF-8 in VTU export: {e}"))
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

fn fe_frame_count_mode(res: &CaseResult, mode_index: Option<usize>) -> usize {
    if let Some(mi) = mode_index {
        res.modes.get(mi).map_or(0, |m| m.frames.len())
    } else {
        let n = res.frame_count();
        if n > 0 { n } else { res.modes.first().map_or(0, |m| m.frames.len()) }
    }
}

fn fe_frame_at_mode(
    res: &CaseResult,
    idx: usize,
    mode_index: Option<usize>,
) -> Option<crate::result_store::FrameRef<'_>> {
    if let Some(mi) = mode_index {
        res.modes.get(mi).and_then(|m| m.frames.get(idx)).map(crate::result_store::FrameRef::Borrowed)
    } else if res.frame_count() > 0 {
        res.frame_at(idx)
    } else {
        res.modes.first().and_then(|m| m.frames.get(idx)).map(crate::result_store::FrameRef::Borrowed)
    }
}

fn fe_frame_count(res: &CaseResult) -> usize {
    fe_frame_count_mode(res, None)
}

fn find_stress_tensor_frame<'a>(
    res: &'a CaseResult,
    part_name: &str,
    t: f64,
) -> Option<&'a crate::result::StressTensorFrame> {
    res.stress_tensors
        .iter()
        .filter(|f| f.part == part_name && !f.tensors.is_empty())
        .min_by(|a, b| (a.t - t).abs().total_cmp(&(b.t - t).abs()))
}

fn find_matching_fe_volume(
    volumes: &[crate::result::FeVolumeCells],
    used: &[bool],
    comp: u32,
    name: &str,
) -> Option<usize> {
    let valid = |i: usize, fv: &crate::result::FeVolumeCells| {
        !used[i] && !fv.nodes.is_empty() && !fv.vtk_types.is_empty()
    };
    volumes
        .iter()
        .enumerate()
        .find(|&(i, fv)| valid(i, fv) && fv.comp == comp && fv.name == name)
        .or_else(|| {
            if comp != 0 {
                volumes.iter().enumerate().find(|&(i, fv)| valid(i, fv) && fv.comp == comp)
            } else {
                None
            }
        })
        .or_else(|| {
            if !name.is_empty() {
                volumes.iter().enumerate().find(|&(i, fv)| valid(i, fv) && fv.name == name)
            } else {
                None
            }
        })
        .map(|(i, _)| i)
}

fn has_fe_meshes_mode(res: &CaseResult, domain: &Option<String>, mode_index: Option<usize>) -> bool {
    fe_frame_count_mode(res, mode_index) > 0
        && (res.visuals.iter().any(|v| match v {
            Visual::Mesh { comp, nodes, tris, lines, name, .. } => {
                let has_vol = res.fe_volumes.iter().any(|fv| {
                    !fv.nodes.is_empty()
                        && !fv.vtk_types.is_empty()
                        && ((fv.comp == *comp && *comp != 0) || (!name.is_empty() && fv.name == *name))
                });
                !nodes.is_empty() && (!tris.is_empty() || !lines.is_empty() || has_vol) && domain_matches(domain, name)
            }
            _ => false,
        }) || res
            .fe_volumes
            .iter()
            .any(|fv| !fv.nodes.is_empty() && !fv.vtk_types.is_empty() && domain_matches(domain, &fv.name)))
}

fn has_fe_meshes(res: &CaseResult, domain: &Option<String>) -> bool {
    has_fe_meshes_mode(res, domain, None)
}

fn build_fe_vtk_mode(
    res: &CaseResult,
    frame_opt: Option<usize>,
    domain: &Option<String>,
    mode_index: Option<usize>,
) -> Result<(VtkGrid, f64, String), String> {
    if let Some(mi) = mode_index
        && mi >= res.modes.len()
    {
        return Err(format!("requested mode_index {mi} out of range (case has {} mode(s))", res.modes.len()));
    }
    let n_frames = fe_frame_count_mode(res, mode_index);
    if n_frames == 0 {
        return Err(match mode_index {
            Some(mi) => format!("mode {mi} contains no stored FE shape frames"),
            None => "no FE frames stored in this case result".into(),
        });
    }
    let fi = frame_opt.unwrap_or(n_frames - 1).min(n_frames - 1);
    let snap_ref = fe_frame_at_mode(res, fi, mode_index).ok_or_else(|| format!("FE frame {fi} unavailable"))?;
    let ref_snap_ref =
        fe_frame_at_mode(res, 0, mode_index).ok_or_else(|| "FE reference frame 0 unavailable".to_string())?;
    let last_snap_ref =
        (n_frames > 1 && fi != n_frames - 1).then(|| fe_frame_at_mode(res, n_frames - 1, mode_index)).flatten();
    let snap: &Snapshot = &snap_ref;
    let ref_snap: &Snapshot = &ref_snap_ref;
    let last_snap: Option<&Snapshot> = last_snap_ref.as_deref();

    struct MeshPart<'a> {
        src: NodeSrc,
        nodes: &'a [i32],
        tris: &'a [[u32; 3]],
        tri_elem: &'a [u32],
        lines: &'a [[u32; 2]],
        volume: Option<VtkVolumeMesh>,
        stress: Option<usize>,
        scalar: bool,
        efield: Option<usize>,
        tensor_frame: Option<&'a crate::result::StressTensorFrame>,
    }

    let mut used_vols = vec![false; res.fe_volumes.len()];
    let mut parts: Vec<MeshPart<'_>> = vec![];
    for v in &res.visuals {
        if let Visual::Mesh { comp, src, nodes, tris, tri_elem, lines, name, stress, scalar, efield, .. } = v
            && domain_matches(domain, name)
        {
            if let Some(vi) = find_matching_fe_volume(&res.fe_volumes, &used_vols, *comp, name) {
                used_vols[vi] = true;
                let fv = &res.fe_volumes[vi];
                parts.push(MeshPart {
                    src: fv.src,
                    nodes: fv.nodes.as_slice(),
                    tris: tris.as_slice(),
                    tri_elem: tri_elem.as_slice(),
                    lines: lines.as_slice(),
                    volume: Some(VtkVolumeMesh::from_fe_volume(fv)),
                    stress: *stress,
                    scalar: *scalar,
                    efield: *efield,
                    tensor_frame: find_stress_tensor_frame(res, name, snap.t),
                });
            } else if !nodes.is_empty() && (!tris.is_empty() || !lines.is_empty()) {
                parts.push(MeshPart {
                    src: *src,
                    nodes: nodes.as_slice(),
                    tris: tris.as_slice(),
                    tri_elem: tri_elem.as_slice(),
                    lines: lines.as_slice(),
                    volume: None,
                    stress: *stress,
                    scalar: *scalar,
                    efield: *efield,
                    tensor_frame: find_stress_tensor_frame(res, name, snap.t),
                });
            }
        }
    }
    for (vi, fv) in res.fe_volumes.iter().enumerate() {
        if !used_vols[vi] && !fv.nodes.is_empty() && !fv.vtk_types.is_empty() && domain_matches(domain, &fv.name) {
            parts.push(MeshPart {
                src: fv.src,
                nodes: fv.nodes.as_slice(),
                tris: &[],
                tri_elem: &[],
                lines: &[],
                volume: Some(VtkVolumeMesh::from_fe_volume(fv)),
                stress: None,
                scalar: false,
                efield: None,
                tensor_frame: find_stress_tensor_frame(res, &fv.name, snap.t),
            });
        }
    }
    if parts.is_empty() {
        return Err("no matching FE mesh visuals in this case result".into());
    }

    let probe_snaps = [Some(snap), Some(ref_snap), last_snap];
    let has_temp = parts.iter().any(|p| {
        matches!(p.src, NodeSrc::Mp(m) if probe_snaps.iter().flatten().any(|s| s.mp.get(m).is_some_and(|v| !v.is_empty())))
    });
    let has_scalar = probe_snaps.iter().flatten().any(|s| !s.field.is_empty())
        && parts.iter().any(|p| matches!(p.src, NodeSrc::Global) && p.scalar);
    let has_stress_tensors = parts.iter().any(|p| p.tensor_frame.is_some());
    let has_stress = has_stress_tensors
        || parts.iter().any(|p| {
            p.stress.is_some_and(|si| probe_snaps.iter().flatten().any(|s| s.stress.get(si).is_some_and(|v| !v.is_empty())))
        });
    let has_efield = parts.iter().any(|p| {
        p.efield.is_some_and(|ei| probe_snaps.iter().flatten().any(|s| s.efield.get(ei).is_some_and(|v| !v.is_empty())))
    });
    let has_plastic = parts.iter().any(|p| {
        p.stress.is_some_and(|si| probe_snaps.iter().flatten().any(|s| s.plastic.get(si).is_some_and(|v| !v.is_empty())))
    });

    let mut grid = VtkGrid::default();
    let mut disp_vec: Vec<f32> = vec![];
    let mut disp_mag: Vec<f32> = vec![];
    let mut temp_vals: Vec<f32> = vec![];
    let mut cell_temp_vals: Vec<f32> = vec![];
    let mut scalar_vals: Vec<f32> = vec![];
    let mut stress_vals: Vec<f32> = vec![];
    let mut stress_tensor_vals: Vec<f32> = vec![];
    let mut stress_xx: Vec<f32> = vec![];
    let mut stress_yy: Vec<f32> = vec![];
    let mut stress_zz: Vec<f32> = vec![];
    let mut stress_xy: Vec<f32> = vec![];
    let mut stress_yz: Vec<f32> = vec![];
    let mut stress_xz: Vec<f32> = vec![];
    let mut sigma_1: Vec<f32> = vec![];
    let mut sigma_2: Vec<f32> = vec![];
    let mut sigma_3: Vec<f32> = vec![];
    let mut tresca: Vec<f32> = vec![];
    let mut efield_vals: Vec<f32> = vec![];
    let mut plastic_vals: Vec<f32> = vec![];
    let mut part_ids: Vec<i32> = vec![];
    let mut offset: i32 = 0;
    let mut volume_cells: usize = 0;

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
        let part_plastic = part.stress.and_then(|si| snap.plastic.get(si));
        let n_local = part.nodes.len() as u32;

        let mut push_cell_data = |elem_idx: Option<usize>, cell_nodes: &[u32]| {
            part_ids.push(pi as i32);
            if has_temp {
                let (mut sum, mut cnt) = (0.0f64, 0usize);
                for &ln in cell_nodes {
                    if let Some(&tv) = temp_vals.get(base_pt as usize + ln as usize)
                        && tv.is_finite()
                    {
                        sum += tv as f64;
                        cnt += 1;
                    }
                }
                cell_temp_vals.push(if cnt > 0 { (sum / cnt as f64) as f32 } else { f32::NAN });
            }
            if has_stress {
                let vm = elem_idx
                    .and_then(|ei| {
                        part_stress.and_then(|s| s.get(ei).copied()).or_else(|| {
                            part.tensor_frame
                                .and_then(|tf| tf.tensors.get(ei))
                                .map(|t| crate::post::von_mises_stress(t.map(f64::from)) as f32)
                        })
                    })
                    .unwrap_or(0.0);
                stress_vals.push(vm);
            }
            if has_stress_tensors {
                let t = elem_idx
                    .and_then(|ei| part.tensor_frame.and_then(|tf| tf.tensors.get(ei).copied()))
                    .unwrap_or([0.0; 6]);
                stress_tensor_vals.extend_from_slice(&t);
                stress_xx.push(t[0]);
                stress_yy.push(t[1]);
                stress_zz.push(t[2]);
                stress_xy.push(t[3]);
                stress_yz.push(t[4]);
                stress_xz.push(t[5]);
                let [s1, s2, s3] = crate::post::principal_stresses(t.map(f64::from));
                sigma_1.push(s1 as f32);
                sigma_2.push(s2 as f32);
                sigma_3.push(s3 as f32);
                tresca.push((s1 - s3) as f32);
            }
            if has_efield {
                efield_vals.push(elem_idx.and_then(|ei| part_efield.and_then(|e| e.get(ei).copied())).unwrap_or(0.0));
            }
            if has_plastic {
                plastic_vals.push(elem_idx.and_then(|ei| part_plastic.and_then(|e| e.get(ei).copied())).unwrap_or(0.0));
            }
        };

        if let Some(vol) = &part.volume {
            for ci in 0..vol.cell_count() {
                let vtk_ty = vol.vtk_types[ci];
                let Some(cell_nodes) = vol.cell_conn(ci) else {
                    continue;
                };
                if let Some(expected) = vtk_cell_node_count(vtk_ty)
                    && cell_nodes.len() != expected
                {
                    continue;
                }
                if cell_nodes.iter().any(|&ln| ln >= n_local) {
                    continue;
                }
                for &ln in cell_nodes {
                    grid.connectivity.push(base_pt + ln as i32);
                }
                offset += cell_nodes.len() as i32;
                grid.offsets.push(offset);
                grid.types.push(vtk_ty);
                volume_cells += 1;
                let ei = vol.elem_ids.get(ci).copied().unwrap_or(ci as u32) as usize;
                push_cell_data(Some(ei), cell_nodes);
            }
        } else if !part.tris.is_empty() {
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
                let ei = part.tri_elem.get(ti).copied().unwrap_or(ti as u32) as usize;
                push_cell_data(Some(ei), &tri[..]);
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
                push_cell_data(None, &seg[..]);
            }
        }
    }

    grid.point_f32.push(VtkArrayF32 { name: "displacement".into(), n_comp: 3, data: disp_vec });
    grid.point_f32.push(VtkArrayF32 { name: "displacement_mag".into(), n_comp: 1, data: disp_mag });
    if has_temp {
        grid.point_f32.push(VtkArrayF32 { name: "temperature".into(), n_comp: 1, data: temp_vals });
        grid.cell_f32.push(VtkArrayF32 { name: "temperature".into(), n_comp: 1, data: cell_temp_vals });
    }
    if has_scalar {
        let sname =
            if res.field_name.trim().is_empty() { "scalar_field".into() } else { sanitize_vtk_name(&res.field_name) };
        grid.point_f32.push(VtkArrayF32 { name: sname, n_comp: 1, data: scalar_vals });
    }
    if has_stress {
        grid.cell_f32.push(VtkArrayF32 { name: "von_mises_stress_Pa".into(), n_comp: 1, data: stress_vals });
    }
    if has_stress_tensors {
        grid.cell_f32.push(VtkArrayF32 { name: "stress_tensor_Pa".into(), n_comp: 6, data: stress_tensor_vals });
        grid.cell_f32.push(VtkArrayF32 { name: "stress_xx".into(), n_comp: 1, data: stress_xx });
        grid.cell_f32.push(VtkArrayF32 { name: "stress_yy".into(), n_comp: 1, data: stress_yy });
        grid.cell_f32.push(VtkArrayF32 { name: "stress_zz".into(), n_comp: 1, data: stress_zz });
        grid.cell_f32.push(VtkArrayF32 { name: "stress_xy".into(), n_comp: 1, data: stress_xy });
        grid.cell_f32.push(VtkArrayF32 { name: "stress_yz".into(), n_comp: 1, data: stress_yz });
        grid.cell_f32.push(VtkArrayF32 { name: "stress_xz".into(), n_comp: 1, data: stress_xz });
        grid.cell_f32.push(VtkArrayF32 { name: "sigma_1".into(), n_comp: 1, data: sigma_1 });
        grid.cell_f32.push(VtkArrayF32 { name: "sigma_2".into(), n_comp: 1, data: sigma_2 });
        grid.cell_f32.push(VtkArrayF32 { name: "sigma_3".into(), n_comp: 1, data: sigma_3 });
        grid.cell_f32.push(VtkArrayF32 { name: "tresca".into(), n_comp: 1, data: tresca });
    }
    if has_plastic {
        grid.cell_f32.push(VtkArrayF32 { name: "equivalent_plastic_strain".into(), n_comp: 1, data: plastic_vals });
    }
    if has_efield {
        grid.cell_f32.push(VtkArrayF32 { name: "electric_field_mag_Vm".into(), n_comp: 1, data: efield_vals });
    }
    grid.cell_i32.push(VtkArrayI32 { name: "part_id".into(), n_comp: 1, data: part_ids });

    let kind_label = if volume_cells > 0 && volume_cells == grid.types.len() {
        "FE volume mesh"
    } else {
        "FE mesh"
    };
    let note = format!(
        "{kind_label} ({} part(s), {} pts, {} cells, frame {}/{}, t = {} s)",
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

fn mag2d_is_moving_elem(dom: &MagDomainViz, ei: usize) -> bool {
    if dom.comp.ends_with(" (rotor)") {
        return true;
    }
    let rid = dom.elem_region.get(ei).copied().unwrap_or(0) as usize;
    dom.region_names.get(rid).is_some_and(|n| {
        let ln = n.to_ascii_lowercase();
        ln.contains("rotor") || ln.contains("mover") || ln.contains("plunger") || ln.contains("armature")
    })
}

pub(crate) fn mag2d_domain_has_motion(dom: &MagDomainViz) -> bool {
    dom.frames.iter().any(|f| f.rotor_angle.abs() > 1e-12 || f.translation.abs() > 1e-12)
}

fn mag2d_motion_dir(dom: &MagDomainViz) -> [f64; 2] {
    let mx = dom.motion_axis[0];
    let my = dom.motion_axis[1];
    let len = mx.hypot(my);
    if len > 1e-9 && len.is_finite() {
        [mx / len, my / len]
    } else if dom.axisymmetric {
        [0.0, 1.0]
    } else {
        [1.0, 0.0]
    }
}

/// Right-handed orthonormal basis `(u, v, w)` with `w` aligned to `axis`
/// (exact identity `([1,0,0], [0,1,0], [0,0,1])` when `axis == [0, 0, 1]`).
fn mag2d_ortho_basis(axis: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let norm_or = |a: [f64; 3], fb: [f64; 3]| {
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        if l > 1e-12 && l.is_finite() { [a[0] / l, a[1] / l, a[2] / l] } else { fb }
    };
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    let w = norm_or(axis, [0.0, 0.0, 1.0]);
    if w[0].abs() < 0.9 {
        let v = norm_or(cross(w, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0]);
        let u = cross(v, w);
        (u, v, w)
    } else {
        let u = norm_or(cross([0.0, 1.0, 0.0], w), [0.0, 0.0, -1.0]);
        let v = cross(w, u);
        (u, v, w)
    }
}

/// Builds a VTK unstructured triangle grid for one 2D planar or 2D axisymmetric magnetic domain frame.
///
/// # Rotating / translating mesh transform (SI units)
/// For planar domains (`!axisymmetric`), moving rotor / mover nodes $(x, y)$ [m] undergo rigid
/// rotation by $\theta = \text{rotor\_angle}$ [rad] followed by translation $s = \text{translation}$ [m]
/// along unit in-plane direction $\hat{\mathbf{m}}$:
/// $$x' = x\cos\theta - y\sin\theta + s\,m_x, \qquad y' = x\sin\theta + y\cos\theta + s\,m_y$$
/// and project into 3D world space via the domain origin $\mathbf{o}$ and orthonormal basis $(\mathbf{u}, \mathbf{v}, \mathbf{w})$
/// ($\mathbf{w} \parallel \text{axis}$):
/// $$\mathbf{p}_{3\text{D}} = \mathbf{o} + x'\mathbf{u} + y'\mathbf{v}$$
/// Element field vectors ($\mathbf{B}$, $\mathbf{B}_{\text{im}}$, $\mathbf{H}$, $\mathbf{H}_{\text{im}}$)
/// on moving triangles are rotated by the same angle $\theta$ and projected onto $(\mathbf{u}, \mathbf{v})$.
/// When a single domain mixes stationary and moving elements sharing boundary nodes, shared nodes
/// are duplicated deterministically across all frames so rotor rotation never distorts stationary
/// air-gap / stator elements while preserving constant point count for temporal VTKHDF steps.
fn build_mag2d_vtk(dom: &MagDomainViz, frame_opt: Option<usize>) -> Result<(VtkGrid, f64, String), String> {
    if dom.frames.is_empty() {
        return Err(format!("2D magnetic domain '{}' has no frames", dom.comp));
    }
    let fi = frame_opt.unwrap_or(dom.frames.len() - 1).min(dom.frames.len() - 1);
    let fr: &MagFrame = &dom.frames[fi];

    let n_orig_pts = dom.nodes.len();
    let n_cells = dom.tris.len();
    let any_motion = mag2d_domain_has_motion(dom);
    let moving_elem: Vec<bool> = (0..n_cells).map(|ei| mag2d_is_moving_elem(dom, ei)).collect();

    // Determine whether any node is shared between stationary and moving elements.
    let mut touched_stat = vec![false; n_orig_pts];
    let mut touched_mov = vec![false; n_orig_pts];
    for (ei, tri) in dom.tris.iter().enumerate() {
        for &v in tri {
            let vi = v as usize;
            if vi < n_orig_pts {
                if moving_elem[ei] {
                    touched_mov[vi] = true;
                } else {
                    touched_stat[vi] = true;
                }
            }
        }
    }

    // Map (orig_node, is_moving) -> output point index.
    // Pure rotor sub-domains (touched_stat all false) and pure stationary domains keep exact 1:1 indexing.
    let mut mov_dup_idx: Vec<Option<usize>> = vec![None; n_orig_pts];
    let mut out_src_node: Vec<(usize, bool)> = Vec::with_capacity(n_orig_pts);
    for vi in 0..n_orig_pts {
        let is_pure_mov = touched_mov[vi] && !touched_stat[vi];
        out_src_node.push((vi, is_pure_mov));
    }
    if any_motion {
        for vi in 0..n_orig_pts {
            if touched_mov[vi] && touched_stat[vi] {
                let dup = out_src_node.len();
                out_src_node.push((vi, true));
                mov_dup_idx[vi] = Some(dup);
            }
        }
    }

    let (u, v, w) = mag2d_ortho_basis(dom.axis);
    let origin = dom.origin;
    let mdir = mag2d_motion_dir(dom);
    let ang = fr.rotor_angle;
    let tr = fr.translation;
    let (sn, cs) = ang.sin_cos();
    let non_default_frame = dom.origin != [0.0, 0.0, 0.0] || dom.axis != [0.0, 0.0, 1.0];

    let map_pt = |p: [f32; 2], moving: bool| -> [f32; 3] {
        let (x0, y0) = (p[0] as f64, p[1] as f64);
        if dom.axisymmetric {
            let (r, z) = if moving && tr.abs() > 1e-12 {
                (x0 + tr * mdir[0], y0 + tr * mdir[1])
            } else {
                (x0, y0)
            };
            if non_default_frame {
                [
                    (origin[0] + r * u[0] + z * w[0]) as f32,
                    (origin[1] + r * u[1] + z * w[1]) as f32,
                    (origin[2] + r * u[2] + z * w[2]) as f32,
                ]
            } else {
                [r as f32, z as f32, 0.0]
            }
        } else {
            let (x2, y2) = if moving && (ang.abs() > 1e-12 || tr.abs() > 1e-12) {
                let (rx, ry) = if ang.abs() > 1e-12 { (x0 * cs - y0 * sn, x0 * sn + y0 * cs) } else { (x0, y0) };
                (rx + tr * mdir[0], ry + tr * mdir[1])
            } else {
                (x0, y0)
            };
            [
                (origin[0] + x2 * u[0] + y2 * v[0]) as f32,
                (origin[1] + x2 * u[1] + y2 * v[1]) as f32,
                (origin[2] + x2 * u[2] + y2 * v[2]) as f32,
            ]
        }
    };

    let map_vec = |vx0: f32, vy0: f32, moving: bool| -> [f32; 3] {
        let (x0, y0) = (vx0 as f64, vy0 as f64);
        if dom.axisymmetric {
            if non_default_frame {
                [
                    (x0 * u[0] + y0 * w[0]) as f32,
                    (x0 * u[1] + y0 * w[1]) as f32,
                    (x0 * u[2] + y0 * w[2]) as f32,
                ]
            } else {
                [vx0, vy0, 0.0]
            }
        } else {
            let (vx, vy) = if moving && ang.abs() > 1e-12 {
                (x0 * cs - y0 * sn, x0 * sn + y0 * cs)
            } else {
                (x0, y0)
            };
            [
                (vx * u[0] + vy * v[0]) as f32,
                (vx * u[1] + vy * v[1]) as f32,
                (vx * u[2] + vy * v[2]) as f32,
            ]
        }
    };

    let mut grid = VtkGrid {
        points: out_src_node.iter().map(|&(vi, mov)| map_pt(dom.nodes[vi], mov)).collect(),
        ..Default::default()
    };
    let mut offset = 0i32;
    for (ei, tri) in dom.tris.iter().enumerate() {
        let mov = moving_elem[ei];
        for &raw_v in tri {
            let vi = raw_v as usize;
            let mapped = if mov { mov_dup_idx.get(vi).copied().flatten().unwrap_or(vi) } else { vi };
            grid.connectivity.push(mapped as i32);
        }
        offset += 3;
        grid.offsets.push(offset);
        grid.types.push(VTK_TRIANGLE);
    }
    let n_pts = grid.points.len();

    let pot_name = if dom.axisymmetric { "flux_potential_rAphi" } else { "vector_potential_Az" };
    if fr.potential.len() == n_orig_pts {
        let data: Vec<f32> = out_src_node.iter().map(|&(vi, _)| fr.potential[vi]).collect();
        grid.point_f32.push(VtkArrayF32 { name: pot_name.into(), n_comp: 1, data });
    }
    if fr.potential_im.len() == n_orig_pts {
        let data: Vec<f32> = out_src_node.iter().map(|&(vi, _)| fr.potential_im[vi]).collect();
        grid.point_f32.push(VtkArrayF32 { name: format!("{pot_name}_im"), n_comp: 1, data });
    }
    if fr.bx.len() == n_cells && fr.by.len() == n_cells {
        let mut bvec = Vec::with_capacity(n_cells * 3);
        let mut bmag = Vec::with_capacity(n_cells);
        for i in 0..n_cells {
            let mv = map_vec(fr.bx[i], fr.by[i], moving_elem[i]);
            bvec.extend_from_slice(&mv);
            bmag.push(fr.bx[i].hypot(fr.by[i]));
        }
        grid.cell_f32.push(VtkArrayF32 { name: "B_T".into(), n_comp: 3, data: bvec });
        let bmag_final = if fr.b_mag.len() == n_cells { fr.b_mag.clone() } else { bmag };
        grid.cell_f32.push(VtkArrayF32 { name: "B_mag_T".into(), n_comp: 1, data: bmag_final });
    }
    if fr.bx_im.len() == n_cells && fr.by_im.len() == n_cells {
        let mut bvec = Vec::with_capacity(n_cells * 3);
        for i in 0..n_cells {
            let mv = map_vec(fr.bx_im[i], fr.by_im[i], moving_elem[i]);
            bvec.extend_from_slice(&mv);
        }
        grid.cell_f32.push(VtkArrayF32 { name: "B_im_T".into(), n_comp: 3, data: bvec });
    }
    let has_h_im = fr.hx_im.len() == n_cells && fr.hy_im.len() == n_cells;
    if fr.hx.len() == n_cells && fr.hy.len() == n_cells {
        let mut hvec = Vec::with_capacity(n_cells * 3);
        let mut hmag = Vec::with_capacity(n_cells);
        for i in 0..n_cells {
            let mv = map_vec(fr.hx[i], fr.hy[i], moving_elem[i]);
            hvec.extend_from_slice(&mv);
            let m = if has_h_im {
                (fr.hx[i] * fr.hx[i] + fr.hx_im[i] * fr.hx_im[i] + fr.hy[i] * fr.hy[i] + fr.hy_im[i] * fr.hy_im[i])
                    .sqrt()
            } else {
                fr.hx[i].hypot(fr.hy[i])
            };
            hmag.push(m);
        }
        grid.cell_f32.push(VtkArrayF32 { name: "H_Am".into(), n_comp: 3, data: hvec });
        grid.cell_f32.push(VtkArrayF32 { name: "H_mag_Am".into(), n_comp: 1, data: hmag });
    }
    if has_h_im {
        let mut hvec = Vec::with_capacity(n_cells * 3);
        for i in 0..n_cells {
            let mv = map_vec(fr.hx_im[i], fr.hy_im[i], moving_elem[i]);
            hvec.extend_from_slice(&mv);
        }
        grid.cell_f32.push(VtkArrayF32 { name: "H_im_Am".into(), n_comp: 3, data: hvec });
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

// --------------------------------------------------------------------------- H8: Particles, Nozzle, Harmonics VTK builders

fn has_cfd_particles(res: &CaseResult, domain: &Option<String>) -> bool {
    res.cfd.as_ref().is_some_and(|c| {
        c.domains.iter().any(|d| {
            d.frames.iter().any(|fr| !fr.particles.is_empty())
                && (domain_matches(domain, &d.comp)
                    || d.part_sets.iter().any(|ps| domain_matches(domain, &ps.comp)))
        })
    })
}

fn has_snapshot_particles(res: &CaseResult, domain: &Option<String>) -> bool {
    let n = res.frame_count();
    if n == 0 {
        return false;
    }
    let has_vis = res.visuals.iter().any(|v| match v {
        Visual::Particles { name, .. } => domain_matches(domain, name),
        _ => false,
    });
    if !has_vis && domain.is_some() {
        return false;
    }
    let check_frame = |fi: usize| {
        res.frame_at(fi).is_some_and(|s| s.particles.iter().any(|cloud| !cloud.is_empty()))
    };
    check_frame(n - 1) || (n > 1 && check_frame(0))
}

fn has_particles(res: &CaseResult, domain: &Option<String>) -> bool {
    has_cfd_particles(res, domain) || has_snapshot_particles(res, domain)
}

fn particles_frame_count(res: &CaseResult, domain: &Option<String>) -> usize {
    if let Some(cfd) = &res.cfd {
        if let Some(d) = cfd.domains.iter().find(|d| {
            d.frames.iter().any(|fr| !fr.particles.is_empty())
                && (domain_matches(domain, &d.comp) || d.part_sets.iter().any(|ps| domain_matches(domain, &ps.comp)))
        }) {
            return d.frames.len();
        }
    }
    if has_snapshot_particles(res, domain) { res.frame_count() } else { 0 }
}

/// Builds a `VTK_VERTEX` (cell type 1) unstructured grid for Lagrangian particles from either
/// CFD/SPH `DomainViz::frames[fi].particles` or Chrono `Snapshot::particles`.
fn build_particles_vtk(
    res: &CaseResult,
    frame_opt: Option<usize>,
    domain: &Option<String>,
) -> Result<(VtkGrid, f64, String), String> {
    // 1. Prefer CFD/SPH particle sets (which carry velocity, pressure, temperature, radius, splash).
    if let Some(cfd) = &res.cfd
        && let Some(dom) = cfd.domains.iter().find(|d| {
            d.frames.iter().any(|fr| !fr.particles.is_empty())
                && (domain_matches(domain, &d.comp) || d.part_sets.iter().any(|ps| domain_matches(domain, &ps.comp)))
        })
    {
        let n_frames = dom.frames.len();
        let fi = frame_opt.unwrap_or(n_frames - 1).min(n_frames - 1);
        let fr = &dom.frames[fi];
        let mut grid = VtkGrid::default();
        let mut vel_all: Vec<f32> = Vec::new();
        let mut spd_all: Vec<f32> = Vec::new();
        let mut temp_all: Vec<f32> = Vec::new();
        let mut pres_all: Vec<f32> = Vec::new();
        let mut splash_all: Vec<f32> = Vec::new();
        let mut radius_all: Vec<f32> = Vec::new();
        let mut set_id_all: Vec<i32> = Vec::new();

        let has_vel = fr.particles.iter().any(|pf| pf.vel.len() == pf.pos.len() && !pf.pos.is_empty());
        let has_temp = fr.particles.iter().any(|pf| pf.temp.len() == pf.pos.len() && !pf.pos.is_empty());
        let has_pres = fr.particles.iter().any(|pf| pf.pressure.len() == pf.pos.len() && !pf.pos.is_empty());
        let has_splash = fr.particles.iter().any(|pf| pf.splash.len() == pf.pos.len() && !pf.pos.is_empty());

        for pf in &fr.particles {
            let ps_meta = dom.part_sets.iter().find(|ps| ps.id == pf.set_id);
            if !domain_matches(domain, &dom.comp) && !ps_meta.is_some_and(|ps| domain_matches(domain, &ps.comp)) {
                continue;
            }
            let rad = if pf.eff_dx > 0.0 {
                0.5 * pf.eff_dx
            } else {
                ps_meta.map(|ps| 0.5 * ps.diameter as f32).unwrap_or(0.0)
            };
            for (i, &p) in pf.pos.iter().enumerate() {
                let idx = grid.points.len() as i32;
                grid.points.push(p);
                grid.connectivity.push(idx);
                grid.offsets.push(idx + 1);
                grid.types.push(VTK_VERTEX);
                set_id_all.push(pf.set_id as i32);
                radius_all.push(rad);
                if has_vel {
                    let v = pf.vel.get(i).copied().unwrap_or([0.0; 3]);
                    vel_all.extend_from_slice(&v);
                    spd_all.push((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
                }
                if has_temp {
                    temp_all.push(pf.temp.get(i).copied().unwrap_or(f32::NAN));
                }
                if has_pres {
                    pres_all.push(pf.pressure.get(i).copied().unwrap_or(f32::NAN));
                }
                if has_splash {
                    splash_all.push(pf.splash.get(i).copied().unwrap_or(0.0));
                }
            }
        }
        if grid.points.is_empty() {
            return Err(format!("CFD/SPH domain '{}' frame {fi} contains 0 active particles", dom.comp));
        }
        if has_vel {
            grid.point_f32.push(VtkArrayF32 { name: "velocity_ms".into(), n_comp: 3, data: vel_all });
            grid.point_f32.push(VtkArrayF32 { name: "speed_ms".into(), n_comp: 1, data: spd_all });
        }
        if has_temp {
            grid.point_f32.push(VtkArrayF32 { name: "temperature_K".into(), n_comp: 1, data: temp_all });
        }
        if has_pres {
            grid.point_f32.push(VtkArrayF32 { name: "pressure_Pa".into(), n_comp: 1, data: pres_all });
        }
        if has_splash {
            grid.point_f32.push(VtkArrayF32 { name: "splash".into(), n_comp: 1, data: splash_all });
        }
        grid.point_f32.push(VtkArrayF32 { name: "radius_m".into(), n_comp: 1, data: radius_all });
        grid.point_i32.push(VtkArrayI32 { name: "set_id".into(), n_comp: 1, data: set_id_all });

        let note = format!(
            "particles '{}' ({} pts, frame {}/{}, t = {} s)",
            dom.comp,
            grid.points.len(),
            fi,
            n_frames,
            crate::model::fmt_num(fr.t)
        );
        return Ok((grid, fr.t, note));
    }

    // 2. Fallback: Chrono Snapshot::particles clouds.
    let n_frames = res.frame_count();
    if n_frames == 0 {
        return Err("no particle frames stored in this case result".into());
    }
    let fi = frame_opt.unwrap_or(n_frames - 1).min(n_frames - 1);
    let snap = res.frame_at(fi).ok_or_else(|| format!("frame {fi} unavailable"))?;
    let prev_snap = (fi > 0).then(|| res.frame_at(fi - 1)).flatten();

    let mut cloud_meta: HashMap<usize, (String, f32)> = HashMap::new();
    for v in &res.visuals {
        if let Visual::Particles { cloud, radius, name, .. } = v {
            cloud_meta.insert(*cloud, (name.clone(), *radius as f32));
        }
    }

    let mut grid = VtkGrid::default();
    let mut vel_all: Vec<f32> = Vec::new();
    let mut spd_all: Vec<f32> = Vec::new();
    let mut radius_all: Vec<f32> = Vec::new();
    let mut cloud_id_all: Vec<i32> = Vec::new();
    let dt = prev_snap.as_deref().map(|p| snap.t - p.t).filter(|&d| d.is_finite() && d > 1e-12);

    for (ci, pts) in snap.particles.iter().enumerate() {
        let cname = cloud_meta.get(&ci).map(|(n, _)| n.as_str()).unwrap_or("particles");
        if !domain_matches(domain, cname) {
            continue;
        }
        let rad = cloud_meta.get(&ci).map(|(_, r)| *r).unwrap_or(0.0);
        let prev_pts = prev_snap.as_deref().and_then(|ps| ps.particles.get(ci)).filter(|pp| pp.len() == pts.len());
        for (i, &p) in pts.iter().enumerate() {
            let idx = grid.points.len() as i32;
            grid.points.push(p);
            grid.connectivity.push(idx);
            grid.offsets.push(idx + 1);
            grid.types.push(VTK_VERTEX);
            radius_all.push(rad);
            cloud_id_all.push(ci as i32);
            let v = if let (Some(dt_s), Some(pp)) = (dt, prev_pts) {
                let p0 = pp[i];
                let inv = (1.0 / dt_s) as f32;
                [(p[0] - p0[0]) * inv, (p[1] - p0[1]) * inv, (p[2] - p0[2]) * inv]
            } else {
                [0.0; 3]
            };
            vel_all.extend_from_slice(&v);
            spd_all.push((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
        }
    }
    if grid.points.is_empty() {
        return Err(format!("snapshot frame {fi} contains 0 matching particles"));
    }
    grid.point_f32.push(VtkArrayF32 { name: "velocity_ms".into(), n_comp: 3, data: vel_all });
    grid.point_f32.push(VtkArrayF32 { name: "speed_ms".into(), n_comp: 1, data: spd_all });
    grid.point_f32.push(VtkArrayF32 { name: "radius_m".into(), n_comp: 1, data: radius_all });
    grid.point_i32.push(VtkArrayI32 { name: "cloud_id".into(), n_comp: 1, data: cloud_id_all });

    let note = format!(
        "particles ({} pts, frame {}/{}, t = {} s)",
        grid.points.len(),
        fi,
        n_frames,
        crate::model::fmt_num(snap.t)
    );
    Ok((grid, snap.t, note))
}

fn nozzle_usable(nf: &crate::gas::nozzle_fv::FieldViz) -> bool {
    let ni_tot = nf.ni + nf.ni_ext;
    let nj_tot = nf.nj + nf.nj_ext;
    nf.ni > 0
        && nf.nj > 0
        && !nf.frames.is_empty()
        && !nf.fields.is_empty()
        && nf.x.len() >= ni_tot + 1
        && nf.r_wall.len() >= ni_tot + 1
        && nf.eta.len() >= nj_tot + 1
        && nf.nth.len() >= nj_tot
}

/// Builds a VTK unstructured grid (`VTK_QUAD` for 2D axisymmetric, `VTK_HEXAHEDRON` / `VTK_WEDGE`
/// for 3D) from a finite-volume rocket nozzle [`crate::gas::nozzle_fv::FieldViz`].
fn build_nozzle_vtk(
    nf: &crate::gas::nozzle_fv::FieldViz,
    frame_opt: Option<usize>,
) -> Result<(VtkGrid, f64, String), String> {
    if !nozzle_usable(nf) {
        return Err(format!("nozzle field '{}' has incomplete grid or no frames", nf.comp));
    }
    let fi = frame_opt.unwrap_or(nf.frames.len() - 1).min(nf.frames.len() - 1);
    let fr = &nf.frames[fi];

    let norm3 = |a: [f64; 3], fb: [f64; 3]| -> [f64; 3] {
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        if l > 1e-12 && l.is_finite() { [a[0] / l, a[1] / l, a[2] / l] } else { fb }
    };
    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross3 = |a: [f64; 3], b: [f64; 3]| {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };

    let ax = norm3([nf.axis[0] as f64, nf.axis[1] as f64, nf.axis[2] as f64], [1.0, 0.0, 0.0]);
    let ref_raw = [nf.ref_dir[0] as f64, nf.ref_dir[1] as f64, nf.ref_dir[2] as f64];
    let d_ar = dot3(ref_raw, ax);
    let ey_cand = [ref_raw[0] - d_ar * ax[0], ref_raw[1] - d_ar * ax[1], ref_raw[2] - d_ar * ax[2]];
    let ey_fb = if ax[1].abs() < 0.9 {
        norm3(cross3([0.0, 1.0, 0.0], ax), [0.0, 1.0, 0.0])
    } else {
        norm3(cross3([0.0, 0.0, 1.0], ax), [0.0, 0.0, 1.0])
    };
    let ey = norm3(ey_cand, ey_fb);
    let ez = norm3(cross3(ax, ey), [0.0, 0.0, 1.0]);
    let tp = [nf.throat_pos[0] as f64, nf.throat_pos[1] as f64, nf.throat_pos[2] as f64];

    let pt_cyl = |i: usize, r: f64, theta: f64| -> [f32; 3] {
        let s = (nf.x[i] - nf.x_throat) as f64;
        let (st, ct) = theta.sin_cos();
        let ry = r * ct;
        let rz = r * st;
        [
            (tp[0] + s * ax[0] + ry * ey[0] + rz * ez[0]) as f32,
            (tp[1] + s * ax[1] + ry * ey[1] + rz * ez[1]) as f32,
            (tp[2] + s * ax[2] + ry * ey[2] + rz * ez[2]) as f32,
        ]
    };

    let ni_tot = nf.ni + nf.ni_ext;
    let nj_tot = nf.nj + nf.nj_ext;
    let mut grid = VtkGrid::default();
    let mut offset = 0i32;

    if !nf.dim3 {
        // 2D axisymmetric meridional quad mesh (i in 0..=ni_tot, j in 0..=nj_tot)
        let stride_j = nj_tot + 1;
        grid.points.reserve((ni_tot + 1) * stride_j);
        for i in 0..=ni_tot {
            for j in 0..=nj_tot {
                let r = (nf.eta[j] * nf.r_wall[i]) as f64;
                grid.points.push(pt_cyl(i, r, 0.0));
            }
        }
        let pid = |i: usize, j: usize| -> i32 { (i * stride_j + j) as i32 };
        for i in 0..ni_tot {
            let nj_slab = if i < nf.ni { nf.nj } else { nj_tot };
            for j in 0..nj_slab {
                let n_k = nf.nth[j].max(1);
                for _k in 0..n_k {
                    grid.connectivity.extend_from_slice(&[
                        pid(i, j),
                        pid(i + 1, j),
                        pid(i + 1, j + 1),
                        pid(i, j + 1),
                    ]);
                    offset += 4;
                    grid.offsets.push(offset);
                    grid.types.push(VTK_QUAD);
                }
            }
        }
    } else {
        // 3D nozzle mesh: VTK_WEDGE along the axis (eta[j] == 0) and VTK_HEXAHEDRON for radial shells.
        let mut add_pt = |p: [f32; 3]| -> i32 {
            let id = grid.points.len() as i32;
            grid.points.push(p);
            id
        };
        for i in 0..ni_tot {
            let nj_slab = if i < nf.ni { nf.nj } else { nj_tot };
            for j in 0..nj_slab {
                let n_k = nf.nth[j].max(1);
                let r0_in = (nf.eta[j] * nf.r_wall[i]) as f64;
                let r1_in = (nf.eta[j] * nf.r_wall[i + 1]) as f64;
                let r0_out = (nf.eta[j + 1] * nf.r_wall[i]) as f64;
                let r1_out = (nf.eta[j + 1] * nf.r_wall[i + 1]) as f64;
                let on_axis = r0_in.abs() < 1e-12 && r1_in.abs() < 1e-12;
                for k in 0..n_k {
                    let th0 = std::f64::consts::TAU * (k as f64) / (n_k as f64);
                    let th1 = std::f64::consts::TAU * ((k + 1) as f64) / (n_k as f64);
                    if on_axis {
                        // VTK_WEDGE (6 nodes): triangle at i (axis, out@th0, out@th1), triangle at i+1
                        let a0 = add_pt(pt_cyl(i, 0.0, 0.0));
                        let b0 = add_pt(pt_cyl(i, r0_out, th0));
                        let c0 = add_pt(pt_cyl(i, r0_out, th1));
                        let a1 = add_pt(pt_cyl(i + 1, 0.0, 0.0));
                        let b1 = add_pt(pt_cyl(i + 1, r1_out, th0));
                        let c1 = add_pt(pt_cyl(i + 1, r1_out, th1));
                        grid.connectivity.extend_from_slice(&[a0, b0, c0, a1, b1, c1]);
                        offset += 6;
                        grid.offsets.push(offset);
                        grid.types.push(VTK_WEDGE);
                    } else {
                        let p0 = add_pt(pt_cyl(i, r0_in, th0));
                        let p1 = add_pt(pt_cyl(i + 1, r1_in, th0));
                        let p2 = add_pt(pt_cyl(i + 1, r1_out, th0));
                        let p3 = add_pt(pt_cyl(i, r0_out, th0));
                        let p4 = add_pt(pt_cyl(i, r0_in, th1));
                        let p5 = add_pt(pt_cyl(i + 1, r1_in, th1));
                        let p6 = add_pt(pt_cyl(i + 1, r1_out, th1));
                        let p7 = add_pt(pt_cyl(i, r0_out, th1));
                        grid.connectivity.extend_from_slice(&[p0, p1, p2, p3, p4, p5, p6, p7]);
                        offset += 8;
                        grid.offsets.push(offset);
                        grid.types.push(VTK_HEXAHEDRON);
                    }
                }
            }
        }
    }

    let n_cells = grid.types.len();
    let mut used_names: HashSet<String> = HashSet::new();
    let mut vx_opt: Option<Vec<f32>> = None;
    let mut vy_opt: Option<Vec<f32>> = None;
    let mut vz_opt: Option<Vec<f32>> = None;

    for (k, meta) in nf.fields.iter().enumerate() {
        let Some(qf) = fr.v.get(k) else { continue };
        let vals = qf.decode();
        if vals.len() != n_cells {
            continue;
        }
        let lname = meta.name.to_ascii_lowercase();
        if lname.contains("axial velocity") || lname == "ux" {
            vx_opt = Some(vals.clone());
        } else if lname.contains("velocity y") || lname == "uy" || lname.contains("radial velocity") {
            vy_opt = Some(vals.clone());
        } else if lname.contains("velocity z") || lname == "uz" {
            vz_opt = Some(vals.clone());
        }
        let mut fname = sanitize_vtk_name(&meta.name);
        if !used_names.insert(fname.clone()) {
            fname = format!("{fname}_{k}");
            used_names.insert(fname.clone());
        }
        grid.cell_f32.push(VtkArrayF32 { name: fname, n_comp: 1, data: vals });
    }

    if let Some(vx) = vx_opt {
        let mut vel = Vec::with_capacity(n_cells * 3);
        let mut spd = Vec::with_capacity(n_cells);
        for i in 0..n_cells {
            let ux = vx[i] as f64;
            let uy = vy_opt.as_ref().and_then(|v| v.get(i).copied()).unwrap_or(0.0) as f64;
            let uz = vz_opt.as_ref().and_then(|v| v.get(i).copied()).unwrap_or(0.0) as f64;
            let wv = [
                (ux * ax[0] + uy * ey[0] + uz * ez[0]) as f32,
                (ux * ax[1] + uy * ey[1] + uz * ez[1]) as f32,
                (ux * ax[2] + uy * ey[2] + uz * ez[2]) as f32,
            ];
            vel.extend_from_slice(&wv);
            spd.push((ux * ux + uy * uy + uz * uz).sqrt() as f32);
        }
        grid.cell_f32.push(VtkArrayF32 { name: "velocity_ms".into(), n_comp: 3, data: vel });
        grid.cell_f32.push(VtkArrayF32 { name: "speed_ms".into(), n_comp: 1, data: spd });
    }

    let dim_lbl = if nf.dim3 { "3D" } else { "2D axisymmetric" };
    let note = format!(
        "{dim_lbl} nozzle '{}' ({} pts, {} cells, frame {}/{}, t = {} s)",
        nf.comp,
        grid.points.len(),
        n_cells,
        fi,
        nf.frames.len(),
        crate::model::fmt_num(fr.t)
    );
    Ok((grid, fr.t, note))
}

fn has_harmonics(res: &CaseResult, domain: &Option<String>) -> bool {
    !res.harmonics.is_empty()
        && res.frame_count() > 0
        && (res.visuals.iter().any(|v| match v {
            Visual::Mesh { comp, nodes, tris, lines, name, .. } => {
                let has_vol = res.fe_volumes.iter().any(|fv| {
                    !fv.nodes.is_empty()
                        && !fv.vtk_types.is_empty()
                        && ((fv.comp == *comp && *comp != 0) || (!name.is_empty() && fv.name == *name))
                });
                !nodes.is_empty() && (!tris.is_empty() || !lines.is_empty() || has_vol) && domain_matches(domain, name)
            }
            _ => false,
        }) || res
            .fe_volumes
            .iter()
            .any(|fv| !fv.nodes.is_empty() && !fv.vtk_types.is_empty() && domain_matches(domain, &fv.name)))
}

/// Builds a VTK unstructured grid for one frequency step of [`CaseResult::harmonics`] on the
/// reference FE mesh, exporting complex displacement vectors (`displacement_re`, `displacement_im`,
/// `displacement_amp`, `displacement_mag`, `displacement_phase_deg`), complex temperature / scalar
/// field, and complex elemental von Mises stress when present.
fn build_harmonics_vtk(
    res: &CaseResult,
    freq_opt: Option<usize>,
    domain: &Option<String>,
) -> Result<(VtkGrid, f64, String), String> {
    if res.harmonics.is_empty() {
        return Err("no frequency-response harmonic shapes stored in this case result".into());
    }
    let fi = freq_opt.unwrap_or(0).min(res.harmonics.len() - 1);
    let h = &res.harmonics[fi];
    let ref_snap_ref = res.frame_at(0).ok_or_else(|| "reference frame 0 unavailable for harmonics export".to_string())?;
    let ref_snap: &Snapshot = &ref_snap_ref;

    struct HarmPart<'a> {
        src: NodeSrc,
        nodes: &'a [i32],
        tris: &'a [[u32; 3]],
        tri_elem: &'a [u32],
        lines: &'a [[u32; 2]],
        volume: Option<VtkVolumeMesh>,
        stress: Option<usize>,
        scalar: bool,
    }

    let mut used_vols = vec![false; res.fe_volumes.len()];
    let mut parts: Vec<HarmPart<'_>> = Vec::new();
    for v in &res.visuals {
        if let Visual::Mesh { comp, src, nodes, tris, tri_elem, lines, name, stress, scalar, .. } = v
            && domain_matches(domain, name)
        {
            if let Some(vi) = find_matching_fe_volume(&res.fe_volumes, &used_vols, *comp, name) {
                used_vols[vi] = true;
                let fv = &res.fe_volumes[vi];
                parts.push(HarmPart {
                    src: fv.src,
                    nodes: fv.nodes.as_slice(),
                    tris: tris.as_slice(),
                    tri_elem: tri_elem.as_slice(),
                    lines: lines.as_slice(),
                    volume: Some(VtkVolumeMesh::from_fe_volume(fv)),
                    stress: *stress,
                    scalar: *scalar,
                });
            } else if !nodes.is_empty() && (!tris.is_empty() || !lines.is_empty()) {
                parts.push(HarmPart {
                    src: *src,
                    nodes: nodes.as_slice(),
                    tris: tris.as_slice(),
                    tri_elem: tri_elem.as_slice(),
                    lines: lines.as_slice(),
                    volume: None,
                    stress: *stress,
                    scalar: *scalar,
                });
            }
        }
    }
    for (vi, fv) in res.fe_volumes.iter().enumerate() {
        if !used_vols[vi] && !fv.nodes.is_empty() && !fv.vtk_types.is_empty() && domain_matches(domain, &fv.name) {
            parts.push(HarmPart {
                src: fv.src,
                nodes: fv.nodes.as_slice(),
                tris: &[],
                tri_elem: &[],
                lines: &[],
                volume: Some(VtkVolumeMesh::from_fe_volume(fv)),
                stress: None,
                scalar: false,
            });
        }
    }
    if parts.is_empty() {
        return Err("no matching FE mesh visuals for harmonic shape export".into());
    }

    let has_temp = parts.iter().any(|p| matches!(p.src, NodeSrc::Mp(m) if h.mp.get(m).is_some_and(|v| !v.is_empty())));
    let has_scalar = !h.field.is_empty() && parts.iter().any(|p| matches!(p.src, NodeSrc::Global) && p.scalar);
    let has_stress = parts.iter().any(|p| p.stress.is_some_and(|si| h.stress.get(si).is_some_and(|v| !v.is_empty())));

    let mut grid = VtkGrid::default();
    let mut disp_re: Vec<f32> = Vec::new();
    let mut disp_im: Vec<f32> = Vec::new();
    let mut disp_amp: Vec<f32> = Vec::new();
    let mut disp_mag: Vec<f32> = Vec::new();
    let mut disp_phase: Vec<f32> = Vec::new();
    let mut temp_re: Vec<f32> = Vec::new();
    let mut temp_im: Vec<f32> = Vec::new();
    let mut temp_amp: Vec<f32> = Vec::new();
    let mut temp_phase: Vec<f32> = Vec::new();
    let mut sc_re: Vec<f32> = Vec::new();
    let mut sc_im: Vec<f32> = Vec::new();
    let mut sc_amp: Vec<f32> = Vec::new();
    let mut sc_phase: Vec<f32> = Vec::new();
    let mut st_re: Vec<f32> = Vec::new();
    let mut st_im: Vec<f32> = Vec::new();
    let mut st_amp: Vec<f32> = Vec::new();
    let mut st_phase: Vec<f32> = Vec::new();
    let mut part_ids: Vec<i32> = Vec::new();
    let mut offset = 0i32;

    for (pi, part) in parts.iter().enumerate() {
        let base_pt = grid.points.len() as i32;
        for local in 0..part.nodes.len() {
            let p0 = fe_node_pos(ref_snap, part.src, part.nodes, local);
            grid.points.push(p0);
            let id = part.nodes[local].max(0) as usize;
            let c_disp: [[f32; 2]; 3] = match part.src {
                NodeSrc::Global => h.nodes.get(id).copied().unwrap_or([[0.0; 2]; 3]),
                NodeSrc::Mp(m) => h
                    .mp
                    .get(m)
                    .and_then(|v| v.get(id))
                    .map(|q| [q[0], q[1], q[2]])
                    .unwrap_or([[0.0; 2]; 3]),
            };
            let mut m2 = 0.0f32;
            for c in 0..3 {
                let (re, im) = (c_disp[c][0], c_disp[c][1]);
                let a = re.hypot(im);
                disp_re.push(re);
                disp_im.push(im);
                disp_amp.push(a);
                disp_phase.push(im.atan2(re).to_degrees());
                m2 += re * re + im * im;
            }
            disp_mag.push(m2.sqrt());

            if has_temp {
                let [tr, ti] = match part.src {
                    NodeSrc::Mp(m) => h.mp.get(m).and_then(|v| v.get(id)).map(|q| q[3]).unwrap_or([0.0, 0.0]),
                    NodeSrc::Global => [f32::NAN, f32::NAN],
                };
                temp_re.push(tr);
                temp_im.push(ti);
                temp_amp.push(tr.hypot(ti));
                temp_phase.push(ti.atan2(tr).to_degrees());
            }
            if has_scalar {
                let [sr, si] = if matches!(part.src, NodeSrc::Global) && part.scalar {
                    h.field.get(id).copied().unwrap_or([0.0, 0.0])
                } else {
                    [f32::NAN, f32::NAN]
                };
                sc_re.push(sr);
                sc_im.push(si);
                sc_amp.push(sr.hypot(si));
                sc_phase.push(si.atan2(sr).to_degrees());
            }
        }

        let part_stress = part.stress.and_then(|si| h.stress.get(si));
        let n_local = part.nodes.len() as u32;
        let mut push_cell = |elem_idx: Option<usize>| {
            part_ids.push(pi as i32);
            if has_stress {
                let [sr, si] = elem_idx.and_then(|ei| part_stress.and_then(|s| s.get(ei).copied())).unwrap_or([0.0, 0.0]);
                st_re.push(sr);
                st_im.push(si);
                st_amp.push(sr.hypot(si));
                st_phase.push(si.atan2(sr).to_degrees());
            }
        };

        if let Some(vol) = &part.volume {
            for ci in 0..vol.cell_count() {
                let vtk_ty = vol.vtk_types[ci];
                let Some(cell_nodes) = vol.cell_conn(ci) else { continue };
                if let Some(exp) = vtk_cell_node_count(vtk_ty)
                    && cell_nodes.len() != exp
                {
                    continue;
                }
                if cell_nodes.iter().any(|&ln| ln >= n_local) {
                    continue;
                }
                for &ln in cell_nodes {
                    grid.connectivity.push(base_pt + ln as i32);
                }
                offset += cell_nodes.len() as i32;
                grid.offsets.push(offset);
                grid.types.push(vtk_ty);
                let ei = vol.elem_ids.get(ci).copied().unwrap_or(ci as u32) as usize;
                push_cell(Some(ei));
            }
        } else if !part.tris.is_empty() {
            for (ti, tri) in part.tris.iter().enumerate() {
                if tri[0] >= n_local || tri[1] >= n_local || tri[2] >= n_local {
                    continue;
                }
                grid.connectivity.extend_from_slice(&[
                    base_pt + tri[0] as i32,
                    base_pt + tri[1] as i32,
                    base_pt + tri[2] as i32,
                ]);
                offset += 3;
                grid.offsets.push(offset);
                grid.types.push(VTK_TRIANGLE);
                let ei = part.tri_elem.get(ti).copied().unwrap_or(ti as u32) as usize;
                push_cell(Some(ei));
            }
        } else {
            for seg in part.lines {
                if seg[0] >= n_local || seg[1] >= n_local {
                    continue;
                }
                grid.connectivity.extend_from_slice(&[base_pt + seg[0] as i32, base_pt + seg[1] as i32]);
                offset += 2;
                grid.offsets.push(offset);
                grid.types.push(VTK_LINE);
                push_cell(None);
            }
        }
    }

    grid.point_f32.push(VtkArrayF32 { name: "displacement_re".into(), n_comp: 3, data: disp_re });
    grid.point_f32.push(VtkArrayF32 { name: "displacement_im".into(), n_comp: 3, data: disp_im });
    grid.point_f32.push(VtkArrayF32 { name: "displacement_amp".into(), n_comp: 3, data: disp_amp });
    grid.point_f32.push(VtkArrayF32 { name: "displacement_mag".into(), n_comp: 1, data: disp_mag });
    grid.point_f32.push(VtkArrayF32 { name: "displacement_phase_deg".into(), n_comp: 3, data: disp_phase });
    if has_temp {
        grid.point_f32.push(VtkArrayF32 { name: "temperature_re".into(), n_comp: 1, data: temp_re });
        grid.point_f32.push(VtkArrayF32 { name: "temperature_im".into(), n_comp: 1, data: temp_im });
        grid.point_f32.push(VtkArrayF32 { name: "temperature_amp".into(), n_comp: 1, data: temp_amp });
        grid.point_f32.push(VtkArrayF32 { name: "temperature_phase_deg".into(), n_comp: 1, data: temp_phase });
    }
    if has_scalar {
        let base = if res.field_name.trim().is_empty() { "scalar_field".into() } else { sanitize_vtk_name(&res.field_name) };
        grid.point_f32.push(VtkArrayF32 { name: format!("{base}_re"), n_comp: 1, data: sc_re });
        grid.point_f32.push(VtkArrayF32 { name: format!("{base}_im"), n_comp: 1, data: sc_im });
        grid.point_f32.push(VtkArrayF32 { name: format!("{base}_amp"), n_comp: 1, data: sc_amp });
        grid.point_f32.push(VtkArrayF32 { name: format!("{base}_phase_deg"), n_comp: 1, data: sc_phase });
    }
    if has_stress {
        grid.cell_f32.push(VtkArrayF32 { name: "von_mises_stress_re_Pa".into(), n_comp: 1, data: st_re });
        grid.cell_f32.push(VtkArrayF32 { name: "von_mises_stress_im_Pa".into(), n_comp: 1, data: st_im });
        grid.cell_f32.push(VtkArrayF32 { name: "von_mises_stress_amp_Pa".into(), n_comp: 1, data: st_amp });
        grid.cell_f32.push(VtkArrayF32 { name: "von_mises_stress_phase_deg".into(), n_comp: 1, data: st_phase });
    }
    grid.cell_i32.push(VtkArrayI32 { name: "part_id".into(), n_comp: 1, data: part_ids });

    let note = format!(
        "harmonic response ({} pts, {} cells, freq {}/{}, f = {} Hz)",
        grid.points.len(),
        grid.types.len(),
        fi,
        res.harmonics.len(),
        crate::model::fmt_num(h.freq)
    );
    Ok((grid, h.freq, note))
}

pub(crate) fn resolve_vtk_source_ext(
    res: &CaseResult,
    opts: &VtkExtendedOptions,
) -> Result<VtkExtendedSource, String> {
    let req = opts.effective_source();
    if req != VtkExtendedSource::Auto {
        return Ok(req);
    }
    if opts.mode_index.is_some() {
        return Ok(VtkExtendedSource::Fe);
    }
    if has_fe_meshes_mode(res, &opts.vtk.domain, opts.mode_index) {
        return Ok(VtkExtendedSource::Fe);
    }
    if res
        .mag_3d
        .as_ref()
        .is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty() && domain_matches(&opts.vtk.domain, &d.comp)))
    {
        return Ok(VtkExtendedSource::Mag3d);
    }
    if res
        .mag
        .as_ref()
        .is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty() && domain_matches(&opts.vtk.domain, &d.comp)))
    {
        return Ok(VtkExtendedSource::Mag2d);
    }
    if res
        .cfd
        .as_ref()
        .is_some_and(|c| c.domains.iter().any(|d| !d.frames.is_empty() && domain_matches(&opts.vtk.domain, &d.comp)))
    {
        return Ok(VtkExtendedSource::Cfd);
    }
    if res.fields.iter().any(|f| {
        !f.values.is_empty()
            && !f.tris.is_empty()
            && (domain_matches(&opts.vtk.domain, &f.comp) || domain_matches(&opts.vtk.domain, &f.name))
    }) {
        return Ok(VtkExtendedSource::Field);
    }
    if res.pde_fields.iter().any(|f| pde_usable(f) && domain_matches(&opts.vtk.domain, &f.comp)) {
        return Ok(VtkExtendedSource::Pde);
    }
    if res.nozzle_fields.iter().any(|f| nozzle_usable(f) && domain_matches(&opts.vtk.domain, &f.comp)) {
        return Ok(VtkExtendedSource::Nozzle);
    }
    if has_harmonics(res, &opts.vtk.domain) {
        return Ok(VtkExtendedSource::Harmonics);
    }
    if has_particles(res, &opts.vtk.domain) {
        return Ok(VtkExtendedSource::Particles);
    }
    Err("this case result contains no spatial FE, magnetics, CFD, PDE, nozzle, harmonic, particle, or 3D acoustic fields to export as VTK"
        .into())
}

pub(crate) fn vtk_frame_count_ext(
    res: &CaseResult,
    src: VtkExtendedSource,
    domain: &Option<String>,
    mode_index: Option<usize>,
) -> usize {
    match src {
        VtkExtendedSource::Fe => fe_frame_count_mode(res, mode_index),
        VtkExtendedSource::Mag3d => res
            .mag_3d
            .as_ref()
            .and_then(|m| m.domains.iter().find(|d| !d.frames.is_empty() && domain_matches(domain, &d.comp)))
            .map(|d| d.frames.len())
            .unwrap_or(0),
        VtkExtendedSource::Mag2d => res
            .mag
            .as_ref()
            .and_then(|m| m.domains.iter().find(|d| !d.frames.is_empty() && domain_matches(domain, &d.comp)))
            .map(|d| d.frames.len())
            .unwrap_or(0),
        VtkExtendedSource::Cfd => res
            .cfd
            .as_ref()
            .and_then(|c| c.domains.iter().find(|d| !d.frames.is_empty() && domain_matches(domain, &d.comp)))
            .map(|d| d.frames.len())
            .unwrap_or(0),
        VtkExtendedSource::Field => res
            .fields
            .iter()
            .find(|f| {
                !f.values.is_empty()
                    && !f.tris.is_empty()
                    && (domain_matches(domain, &f.comp) || domain_matches(domain, &f.name))
            })
            .map(|f| f.values.len())
            .unwrap_or(0),
        VtkExtendedSource::Pde => res
            .pde_fields
            .iter()
            .find(|f| pde_usable(f) && domain_matches(domain, &f.comp))
            .map(|f| f.frames.len())
            .unwrap_or(0),
        VtkExtendedSource::Particles => particles_frame_count(res, domain),
        VtkExtendedSource::Nozzle => res
            .nozzle_fields
            .iter()
            .find(|f| nozzle_usable(f) && domain_matches(domain, &f.comp))
            .map(|f| f.frames.len())
            .unwrap_or(0),
        VtkExtendedSource::Harmonics => {
            if has_harmonics(res, domain) { res.harmonics.len() } else { 0 }
        }
        VtkExtendedSource::Auto => 0,
    }
}

pub(crate) fn build_vtk_grid_ext(
    res: &CaseResult,
    src: VtkExtendedSource,
    frame: Option<usize>,
    domain: &Option<String>,
    mode_index: Option<usize>,
) -> Result<(VtkGrid, f64, String), String> {
    match src {
        VtkExtendedSource::Fe => build_fe_vtk_mode(res, frame, domain, mode_index),
        VtkExtendedSource::Mag3d => {
            let dom = res
                .mag_3d
                .as_ref()
                .and_then(|m| m.domains.iter().find(|d| !d.frames.is_empty() && domain_matches(domain, &d.comp)))
                .ok_or_else(|| "no matching 3D magnetic domain in this case result".to_string())?;
            build_mag3d_vtk(dom, frame)
        }
        VtkExtendedSource::Mag2d => {
            let dom = res
                .mag
                .as_ref()
                .and_then(|m| m.domains.iter().find(|d| !d.frames.is_empty() && domain_matches(domain, &d.comp)))
                .ok_or_else(|| "no matching 2D / axisymmetric magnetic domain in this case result".to_string())?;
            build_mag2d_vtk(dom, frame)
        }
        VtkExtendedSource::Cfd => {
            let dom = res
                .cfd
                .as_ref()
                .and_then(|c| c.domains.iter().find(|d| !d.frames.is_empty() && domain_matches(domain, &d.comp)))
                .ok_or_else(|| "no matching CFD domain in this case result".to_string())?;
            build_cfd_vtk(dom, frame)
        }
        VtkExtendedSource::Field => {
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
        VtkExtendedSource::Pde => {
            let fld = res
                .pde_fields
                .iter()
                .find(|f| pde_usable(f) && domain_matches(domain, &f.comp))
                .ok_or_else(|| "no matching 2D PDE field in this case result".to_string())?;
            build_pde_vtk(fld, frame)
        }
        VtkExtendedSource::Particles => build_particles_vtk(res, frame, domain),
        VtkExtendedSource::Nozzle => {
            let nf = res
                .nozzle_fields
                .iter()
                .find(|f| nozzle_usable(f) && domain_matches(domain, &f.comp))
                .ok_or_else(|| "no matching multi-dimensional nozzle field in this case result".to_string())?;
            build_nozzle_vtk(nf, frame)
        }
        VtkExtendedSource::Harmonics => build_harmonics_vtk(res, frame, domain),
        VtkExtendedSource::Auto => unreachable!(),
    }
}

/// Returns explicit warning strings for any spatial sources or sibling domains inside `res` that
/// were NOT exported by a single-domain export of `chosen_src`.
pub(crate) fn collect_skipped_vtk_warnings(
    res: &CaseResult,
    chosen_src: VtkExtendedSource,
    domain_filter: &Option<String>,
) -> Vec<String> {
    let mut warnings = Vec::new();
    let mag3d_doms: Vec<&str> = res
        .mag_3d
        .as_ref()
        .map(|m| {
            m.domains
                .iter()
                .filter(|d| !d.frames.is_empty() && domain_matches(domain_filter, &d.comp))
                .map(|d| d.comp.as_str())
                .collect()
        })
        .unwrap_or_default();
    let mag2d_doms: Vec<&str> = res
        .mag
        .as_ref()
        .map(|m| {
            m.domains
                .iter()
                .filter(|d| !d.frames.is_empty() && domain_matches(domain_filter, &d.comp))
                .map(|d| d.comp.as_str())
                .collect()
        })
        .unwrap_or_default();
    let cfd_doms: Vec<&str> = res
        .cfd
        .as_ref()
        .map(|c| {
            c.domains
                .iter()
                .filter(|d| !d.frames.is_empty() && domain_matches(domain_filter, &d.comp))
                .map(|d| d.comp.as_str())
                .collect()
        })
        .unwrap_or_default();
    let field_doms: Vec<String> = res
        .fields
        .iter()
        .filter(|f| {
            !f.values.is_empty()
                && !f.tris.is_empty()
                && (domain_matches(domain_filter, &f.comp) || domain_matches(domain_filter, &f.name))
        })
        .map(|f| format!("{}: {}", f.comp, f.name))
        .collect();
    let pde_doms: Vec<&str> = res
        .pde_fields
        .iter()
        .filter(|f| pde_usable(f) && domain_matches(domain_filter, &f.comp))
        .map(|f| f.comp.as_str())
        .collect();
    let nozzle_doms: Vec<&str> = res
        .nozzle_fields
        .iter()
        .filter(|f| nozzle_usable(f) && domain_matches(domain_filter, &f.comp))
        .map(|f| f.comp.as_str())
        .collect();

    if chosen_src != VtkExtendedSource::Fe && has_fe_meshes(res, domain_filter) {
        warnings.push("skipped spatial source 'fe' (use export_vtk_all_domains or --source fe)".into());
    }
    if chosen_src != VtkExtendedSource::Mag3d && !mag3d_doms.is_empty() {
        warnings.push(format!(
            "skipped spatial source 'mag3d' ({} domain(s): {}; use export_vtk_all_domains or --source mag3d)",
            mag3d_doms.len(),
            mag3d_doms.join(", ")
        ));
    } else if chosen_src == VtkExtendedSource::Mag3d && mag3d_doms.len() > 1 {
        warnings.push(format!(
            "skipped {} additional mag3d domain(s): {} (use export_vtk_all_domains or --domain)",
            mag3d_doms.len() - 1,
            mag3d_doms[1..].join(", ")
        ));
    }
    if chosen_src != VtkExtendedSource::Mag2d && !mag2d_doms.is_empty() {
        warnings.push(format!(
            "skipped spatial source 'mag2d' ({} domain(s): {}; use export_vtk_all_domains or --source mag2d)",
            mag2d_doms.len(),
            mag2d_doms.join(", ")
        ));
    } else if chosen_src == VtkExtendedSource::Mag2d && mag2d_doms.len() > 1 {
        warnings.push(format!(
            "skipped {} additional mag2d domain(s): {} (use export_vtk_all_domains or --domain)",
            mag2d_doms.len() - 1,
            mag2d_doms[1..].join(", ")
        ));
    }
    if chosen_src != VtkExtendedSource::Cfd && !cfd_doms.is_empty() {
        warnings.push(format!(
            "skipped spatial source 'cfd' ({} domain(s): {}; use export_vtk_all_domains or --source cfd)",
            cfd_doms.len(),
            cfd_doms.join(", ")
        ));
    } else if chosen_src == VtkExtendedSource::Cfd && cfd_doms.len() > 1 {
        warnings.push(format!(
            "skipped {} additional cfd domain(s): {} (use export_vtk_all_domains or --domain)",
            cfd_doms.len() - 1,
            cfd_doms[1..].join(", ")
        ));
    }
    if chosen_src != VtkExtendedSource::Field && !field_doms.is_empty() {
        warnings.push(format!(
            "skipped spatial source 'field' ({} field(s): {}; use export_vtk_all_domains or --source field)",
            field_doms.len(),
            field_doms.join(", ")
        ));
    } else if chosen_src == VtkExtendedSource::Field && field_doms.len() > 1 {
        warnings.push(format!(
            "skipped {} additional 3D field(s): {} (use export_vtk_all_domains or --domain)",
            field_doms.len() - 1,
            field_doms[1..].join(", ")
        ));
    }
    if chosen_src != VtkExtendedSource::Pde && !pde_doms.is_empty() {
        warnings.push(format!(
            "skipped spatial source 'pde' ({} domain(s): {}; use export_vtk_all_domains or --source pde)",
            pde_doms.len(),
            pde_doms.join(", ")
        ));
    } else if chosen_src == VtkExtendedSource::Pde && pde_doms.len() > 1 {
        warnings.push(format!(
            "skipped {} additional pde domain(s): {} (use export_vtk_all_domains or --domain)",
            pde_doms.len() - 1,
            pde_doms[1..].join(", ")
        ));
    }
    if chosen_src != VtkExtendedSource::Nozzle && !nozzle_doms.is_empty() {
        warnings.push(format!(
            "skipped spatial source 'nozzle' ({} domain(s): {}; use export_vtk_all_domains or --source nozzle)",
            nozzle_doms.len(),
            nozzle_doms.join(", ")
        ));
    } else if chosen_src == VtkExtendedSource::Nozzle && nozzle_doms.len() > 1 {
        warnings.push(format!(
            "skipped {} additional nozzle domain(s): {} (use export_vtk_all_domains or --domain)",
            nozzle_doms.len() - 1,
            nozzle_doms[1..].join(", ")
        ));
    }
    if chosen_src != VtkExtendedSource::Harmonics && has_harmonics(res, domain_filter) {
        warnings.push(format!(
            "skipped spatial source 'harmonics' ({} frequency step(s); use export_vtk_all_domains or --source harmonics)",
            res.harmonics.len()
        ));
    }
    if chosen_src != VtkExtendedSource::Particles && has_particles(res, domain_filter) {
        warnings.push("skipped spatial source 'particles' (use export_vtk_all_domains or --source particles)".into());
    }
    warnings
}

/// Descriptor for one discrete exportable spatial domain inside a [`CaseResult`], used by
/// [`export_vtk_all_domains`] and [`crate::hdf5::export_vtkhdf_all_domains`].
#[derive(Clone, Debug)]
pub(crate) struct VtkDomainEntry {
    pub(crate) source: VtkExtendedSource,
    pub(crate) index: usize,
    pub(crate) label: String,
    pub(crate) tag: String,
    pub(crate) n_frames: usize,
}

pub(crate) fn enumerate_vtk_domains(res: &CaseResult, domain_filter: &Option<String>) -> Vec<VtkDomainEntry> {
    let mut out = Vec::new();
    let mut used_tags: HashSet<String> = HashSet::new();
    let mut alloc_tag = |raw: &str| -> String {
        let base = sanitize_vtk_name(raw);
        if used_tags.insert(base.clone()) {
            return base;
        }
        let mut k = 2usize;
        loop {
            let cand = format!("{base}_{k}");
            if used_tags.insert(cand.clone()) {
                return cand;
            }
            k += 1;
        }
    };

    if has_fe_meshes(res, domain_filter) {
        out.push(VtkDomainEntry {
            source: VtkExtendedSource::Fe,
            index: 0,
            label: "FE mesh".into(),
            tag: alloc_tag("fe"),
            n_frames: fe_frame_count(res),
        });
    }
    if let Some(m3) = &res.mag_3d {
        for (i, d) in m3.domains.iter().enumerate() {
            if !d.frames.is_empty() && domain_matches(domain_filter, &d.comp) {
                out.push(VtkDomainEntry {
                    source: VtkExtendedSource::Mag3d,
                    index: i,
                    label: format!("Mag3D: {}", d.comp),
                    tag: alloc_tag(&format!("mag3d_{}", d.comp)),
                    n_frames: d.frames.len(),
                });
            }
        }
    }
    if let Some(m2) = &res.mag {
        for (i, d) in m2.domains.iter().enumerate() {
            if !d.frames.is_empty() && domain_matches(domain_filter, &d.comp) {
                out.push(VtkDomainEntry {
                    source: VtkExtendedSource::Mag2d,
                    index: i,
                    label: format!("Mag2D: {}", d.comp),
                    tag: alloc_tag(&format!("mag2d_{}", d.comp)),
                    n_frames: d.frames.len(),
                });
            }
        }
    }
    if let Some(cfd) = &res.cfd {
        for (i, d) in cfd.domains.iter().enumerate() {
            if !d.frames.is_empty() && domain_matches(domain_filter, &d.comp) {
                out.push(VtkDomainEntry {
                    source: VtkExtendedSource::Cfd,
                    index: i,
                    label: format!("CFD: {}", d.comp),
                    tag: alloc_tag(&format!("cfd_{}", d.comp)),
                    n_frames: d.frames.len(),
                });
            }
        }
    }
    for (i, f) in res.fields.iter().enumerate() {
        if !f.values.is_empty()
            && !f.tris.is_empty()
            && (domain_matches(domain_filter, &f.comp) || domain_matches(domain_filter, &f.name))
        {
            out.push(VtkDomainEntry {
                source: VtkExtendedSource::Field,
                index: i,
                label: format!("Field: {}: {}", f.comp, f.name),
                tag: alloc_tag(&format!("field_{}_{}", f.comp, f.name)),
                n_frames: f.values.len(),
            });
        }
    }
    for (i, f) in res.pde_fields.iter().enumerate() {
        if pde_usable(f) && domain_matches(domain_filter, &f.comp) {
            out.push(VtkDomainEntry {
                source: VtkExtendedSource::Pde,
                index: i,
                label: format!("PDE: {}", f.comp),
                tag: alloc_tag(&format!("pde_{}", f.comp)),
                n_frames: f.frames.len(),
            });
        }
    }
    for (i, nf) in res.nozzle_fields.iter().enumerate() {
        if nozzle_usable(nf) && domain_matches(domain_filter, &nf.comp) {
            out.push(VtkDomainEntry {
                source: VtkExtendedSource::Nozzle,
                index: i,
                label: format!("Nozzle: {}", nf.comp),
                tag: alloc_tag(&format!("nozzle_{}", nf.comp)),
                n_frames: nf.frames.len(),
            });
        }
    }
    if has_harmonics(res, domain_filter) {
        out.push(VtkDomainEntry {
            source: VtkExtendedSource::Harmonics,
            index: 0,
            label: "Harmonics".into(),
            tag: alloc_tag("harmonics"),
            n_frames: res.harmonics.len(),
        });
    }
    if has_particles(res, domain_filter) {
        out.push(VtkDomainEntry {
            source: VtkExtendedSource::Particles,
            index: 0,
            label: "Particles".into(),
            tag: alloc_tag("particles"),
            n_frames: particles_frame_count(res, domain_filter),
        });
    }
    out
}

pub(crate) fn build_vtk_grid_for_entry(
    res: &CaseResult,
    entry: &VtkDomainEntry,
    frame: Option<usize>,
    domain_filter: &Option<String>,
    mode_index: Option<usize>,
) -> Result<(VtkGrid, f64, String), String> {
    match entry.source {
        VtkExtendedSource::Fe => build_fe_vtk_mode(res, frame, domain_filter, mode_index),
        VtkExtendedSource::Mag3d => {
            let dom = res
                .mag_3d
                .as_ref()
                .and_then(|m| m.domains.get(entry.index))
                .ok_or_else(|| format!("Mag3d domain #{} missing", entry.index))?;
            build_mag3d_vtk(dom, frame)
        }
        VtkExtendedSource::Mag2d => {
            let dom = res
                .mag
                .as_ref()
                .and_then(|m| m.domains.get(entry.index))
                .ok_or_else(|| format!("Mag2d domain #{} missing", entry.index))?;
            build_mag2d_vtk(dom, frame)
        }
        VtkExtendedSource::Cfd => {
            let dom = res
                .cfd
                .as_ref()
                .and_then(|c| c.domains.get(entry.index))
                .ok_or_else(|| format!("CFD domain #{} missing", entry.index))?;
            build_cfd_vtk(dom, frame)
        }
        VtkExtendedSource::Field => {
            let fld = res.fields.get(entry.index).ok_or_else(|| format!("Field #{} missing", entry.index))?;
            build_field_result_vtk(fld, frame)
        }
        VtkExtendedSource::Pde => {
            let fld = res.pde_fields.get(entry.index).ok_or_else(|| format!("PDE field #{} missing", entry.index))?;
            build_pde_vtk(fld, frame)
        }
        VtkExtendedSource::Nozzle => {
            let nf = res.nozzle_fields.get(entry.index).ok_or_else(|| format!("Nozzle #{} missing", entry.index))?;
            build_nozzle_vtk(nf, frame)
        }
        VtkExtendedSource::Harmonics => build_harmonics_vtk(res, frame, domain_filter),
        VtkExtendedSource::Particles => build_particles_vtk(res, frame, domain_filter),
        VtkExtendedSource::Auto => unreachable!(),
    }
}

/// Returns `true` when `entry` has time-varying point coordinates across frames (deforming FE,
/// rotating/translating 2D magnetics, or moving particles).
pub(crate) fn vtk_entry_has_deforming_points(res: &CaseResult, entry: &VtkDomainEntry) -> bool {
    match entry.source {
        VtkExtendedSource::Fe | VtkExtendedSource::Particles => true,
        VtkExtendedSource::Mag2d => res
            .mag
            .as_ref()
            .and_then(|m| m.domains.get(entry.index))
            .is_some_and(mag2d_domain_has_motion),
        _ => false,
    }
}

pub(crate) fn vtk_source_has_deforming_points(
    res: &CaseResult,
    src: VtkExtendedSource,
    domain: &Option<String>,
) -> bool {
    match src {
        VtkExtendedSource::Fe | VtkExtendedSource::Particles => true,
        VtkExtendedSource::Mag2d => res
            .mag
            .as_ref()
            .and_then(|m| m.domains.iter().find(|d| !d.frames.is_empty() && domain_matches(domain, &d.comp)))
            .is_some_and(mag2d_domain_has_motion),
        _ => false,
    }
}

/// Renders one frame of a [`CaseResult`]'s spatial fields to a VTK XML UnstructuredGrid (`.vtu`)
/// string, returning `(xml, description)`.
pub fn export_vtu_to_string(result: &CaseResult, opts: &VtkOptions) -> Result<(String, String), String> {
    export_vtu_ext_to_string(result, &VtkExtendedOptions::from_vtk(opts.clone()))
}

/// Renders one frame of a modal FE shape (`mode_index`, defaulting to `0`) to a `.vtu` XML string.
pub fn export_vtu_mode_to_string(
    result: &CaseResult,
    opts: &VtkOptions,
    mode_index: Option<usize>,
) -> Result<(String, String), String> {
    export_vtu_ext_to_string(result, &VtkExtendedOptions { vtk: opts.clone(), source_ext: None, mode_index })
}

/// Renders one frame using [`VtkExtendedOptions`] (supporting `mode_index`, `Particles`, `Nozzle`,
/// and `Harmonics`) to a `.vtu` XML string.
pub fn export_vtu_ext_to_string(result: &CaseResult, opts: &VtkExtendedOptions) -> Result<(String, String), String> {
    let src = resolve_vtk_source_ext(result, opts)?;
    let (grid, _, note) = build_vtk_grid_ext(result, src, opts.vtk.frame, &opts.vtk.domain, opts.mode_index)?;
    let xml = grid.to_vtu_xml()?;
    Ok((xml, note))
}

/// Writes spatial fields from a [`CaseResult`] to a VTK XML UnstructuredGrid `.vtu` file.
///
/// When `opts.all_frames` is `true` and multiple frames exist, writes `<stem>_0000.vtu`,
/// `<stem>_0001.vtu`, ... alongside a ParaView `.pvd` collection file at `<stem>.pvd` (or `path`
/// if `path` ends with `.pvd`). Any additional spatial sources or domains in `result` that were
/// not included in the single-domain export are explicitly reported in [`ExportSummary::warnings`].
pub fn export_vtk(path: &Path, result: &CaseResult, opts: &VtkOptions) -> Result<ExportSummary, String> {
    export_vtk_ext(path, result, &VtkExtendedOptions::from_vtk(opts.clone()))
}

/// Writes a specific modal shape (`mode_index`, defaulting to `0`) to a `.vtu` (or `.pvd` series).
pub fn export_vtk_mode(
    path: &Path,
    result: &CaseResult,
    opts: &VtkOptions,
    mode_index: Option<usize>,
) -> Result<ExportSummary, String> {
    export_vtk_ext(path, result, &VtkExtendedOptions { vtk: opts.clone(), source_ext: None, mode_index })
}

/// Writes spatial fields using [`VtkExtendedOptions`] (supporting `mode_index`, `Particles`,
/// `Nozzle`, and `Harmonics`) to `.vtu` (or `.pvd` series), populating [`ExportSummary::warnings`]
/// if additional domains or sources exist in `result`.
pub fn export_vtk_ext(path: &Path, result: &CaseResult, opts: &VtkExtendedOptions) -> Result<ExportSummary, String> {
    let src = resolve_vtk_source_ext(result, opts)?;
    let warnings = collect_skipped_vtk_warnings(result, src, &opts.vtk.domain);
    let warn_suffix = if warnings.is_empty() {
        String::new()
    } else {
        format!("; warning: {} skipped source/domain(s)", warnings.len())
    };
    let n_frames = vtk_frame_count_ext(result, src, &opts.vtk.domain, opts.mode_index);
    if opts.vtk.all_frames && n_frames > 1 {
        let dir = path.parent().unwrap_or_else(|| Path::new(""));
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("field");
        let pvd_path = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pvd")) {
            path.to_path_buf()
        } else {
            dir.join(format!("{stem}.pvd"))
        };
        let mut total_bytes = 0usize;
        let mut extra_files = Vec::with_capacity(n_frames);
        let mut pvd_w = open_buffered_writer(&pvd_path)?;
        let pvd_err = |e: std::io::Error| format!("cannot write {}: {e}", pvd_path.display());
        pvd_w.write_all(b"<?xml version=\"1.0\"?>\n").map_err(&pvd_err)?;
        pvd_w
            .write_all(b"<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n")
            .map_err(&pvd_err)?;
        pvd_w.write_all(b"  <Collection>\n").map_err(&pvd_err)?;
        for fi in 0..n_frames {
            let (grid, coord, _) = build_vtk_grid_ext(result, src, Some(fi), &opts.vtk.domain, opts.mode_index)?;
            let fname = format!("{stem}_{fi:04}.vtu");
            let fpath = dir.join(&fname);
            total_bytes += grid.write_vtu_file(&fpath)?;
            extra_files.push(fpath);
            writeln!(pvd_w, "    <DataSet timestep=\"{coord:.9e}\" part=\"0\" file=\"{}\"/>", xml_escape(&fname))
                .map_err(&pvd_err)?;
        }
        pvd_w.write_all(b"  </Collection>\n").map_err(&pvd_err)?;
        pvd_w.write_all(b"</VTKFile>\n").map_err(&pvd_err)?;
        pvd_w.flush().map_err(&pvd_err)?;
        total_bytes += pvd_w.bytes;
        return Ok(ExportSummary {
            path: pvd_path,
            format: ExportFormat::Vtu,
            bytes: total_bytes,
            records: n_frames,
            note: format!("ParaView collection ({n_frames} .vtu frames){warn_suffix}"),
            extra_files,
            warnings,
        });
    }

    let (grid, _, note) = build_vtk_grid_ext(result, src, opts.vtk.frame, &opts.vtk.domain, opts.mode_index)?;
    let n_cells = grid.types.len();
    let bytes = grid.write_vtu_file(path)?;
    Ok(ExportSummary {
        path: path.to_path_buf(),
        format: ExportFormat::Vtu,
        bytes,
        records: n_cells,
        note: format!("{note}{warn_suffix}"),
        extra_files: vec![],
        warnings,
    })
}

/// Exports ALL spatial domains across every physics source inside `result` (FE, 3D/2D magnetics,
/// CFD, 3D harmonic fields, 2D PDE fields, nozzles, frequency-response shapes, and particles),
/// writing one `.vtu` file per domain (or per frame when `opts.all_frames` is `true`) alongside a
/// ParaView MultiBlock (`.vtm`) or Collection (`.pvd`) manifest so nothing is silently omitted.
pub fn export_vtk_all_domains(path: &Path, result: &CaseResult, opts: &VtkOptions) -> Result<ExportSummary, String> {
    let entries = enumerate_vtk_domains(result, &opts.domain);
    if entries.is_empty() {
        return Err("this case result contains no spatial domains to export as VTK".into());
    }

    let dir = path.parent().unwrap_or_else(|| Path::new(""));
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let want_pvd = opts.all_frames || path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pvd"));
    let manifest_path = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("vtm") || e.eq_ignore_ascii_case("pvd")) {
        path.to_path_buf()
    } else if want_pvd {
        dir.join(format!("{stem}.pvd"))
    } else {
        dir.join(format!("{stem}.vtm"))
    };

    let mut total_bytes = 0usize;
    let mut total_cells = 0usize;
    let mut extra_files: Vec<PathBuf> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    if want_pvd {
        let mut pvd_w = open_buffered_writer(&manifest_path)?;
        let pvd_err = |e: std::io::Error| format!("cannot write {}: {e}", manifest_path.display());
        pvd_w.write_all(b"<?xml version=\"1.0\"?>\n").map_err(&pvd_err)?;
        pvd_w
            .write_all(b"<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n")
            .map_err(&pvd_err)?;
        pvd_w.write_all(b"  <Collection>\n").map_err(&pvd_err)?;
        for (part_idx, entry) in entries.iter().enumerate() {
            let frames: Vec<usize> = if opts.all_frames && entry.n_frames > 1 {
                (0..entry.n_frames).collect()
            } else {
                vec![opts.frame.unwrap_or(entry.n_frames.saturating_sub(1)).min(entry.n_frames.saturating_sub(1))]
            };
            for &fi in &frames {
                match build_vtk_grid_for_entry(result, entry, Some(fi), &opts.domain, None) {
                    Ok((grid, coord, _)) => {
                        let fname = if frames.len() > 1 {
                            format!("{stem}_{}_{fi:04}.vtu", entry.tag)
                        } else {
                            format!("{stem}_{}.vtu", entry.tag)
                        };
                        let fpath = dir.join(&fname);
                        total_cells += grid.types.len();
                        total_bytes += grid.write_vtu_file(&fpath)?;
                        extra_files.push(fpath);
                        writeln!(
                            pvd_w,
                            "    <DataSet timestep=\"{coord:.9e}\" group=\"{}\" part=\"{part_idx}\" file=\"{}\"/>",
                            xml_escape(&entry.label),
                            xml_escape(&fname)
                        )
                        .map_err(&pvd_err)?;
                    }
                    Err(e) => warnings.push(format!("skipped '{}' frame {fi}: {e}", entry.label)),
                }
            }
        }
        pvd_w.write_all(b"  </Collection>\n").map_err(&pvd_err)?;
        pvd_w.write_all(b"</VTKFile>\n").map_err(&pvd_err)?;
        pvd_w.flush().map_err(&pvd_err)?;
        total_bytes += pvd_w.bytes;
    } else {
        let mut vtm_w = open_buffered_writer(&manifest_path)?;
        let vtm_err = |e: std::io::Error| format!("cannot write {}: {e}", manifest_path.display());
        vtm_w.write_all(b"<?xml version=\"1.0\"?>\n").map_err(&vtm_err)?;
        vtm_w
            .write_all(b"<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\" byte_order=\"LittleEndian\">\n")
            .map_err(&vtm_err)?;
        vtm_w.write_all(b"  <vtkMultiBlockDataSet>\n").map_err(&vtm_err)?;
        for (block_idx, entry) in entries.iter().enumerate() {
            match build_vtk_grid_for_entry(result, entry, opts.frame, &opts.domain, None) {
                Ok((grid, _, _)) => {
                    let fname = format!("{stem}_{}.vtu", entry.tag);
                    let fpath = dir.join(&fname);
                    total_cells += grid.types.len();
                    total_bytes += grid.write_vtu_file(&fpath)?;
                    extra_files.push(fpath);
                    writeln!(
                        vtm_w,
                        "    <DataSet index=\"{block_idx}\" name=\"{}\" file=\"{}\"/>",
                        xml_escape(&entry.label),
                        xml_escape(&fname)
                    )
                    .map_err(&vtm_err)?;
                }
                Err(e) => warnings.push(format!("skipped '{}': {e}", entry.label)),
            }
        }
        vtm_w.write_all(b"  </vtkMultiBlockDataSet>\n").map_err(&vtm_err)?;
        vtm_w.write_all(b"</VTKFile>\n").map_err(&vtm_err)?;
        vtm_w.flush().map_err(&vtm_err)?;
        total_bytes += vtm_w.bytes;
    }

    if extra_files.is_empty() {
        return Err(format!("all {} spatial domain(s) failed to export: {}", entries.len(), warnings.join("; ")));
    }

    Ok(ExportSummary {
        path: manifest_path,
        format: ExportFormat::Vtu,
        bytes: total_bytes,
        records: total_cells,
        note: format!("all-domains ParaView export ({} domain(s), {} .vtu file(s))", entries.len(), extra_files.len()),
        extra_files,
        warnings,
    })
}

/// Multi-case VTK exporter writing one `.vtu` per case (or all domains per case) with a ParaView
/// `.vtm` MultiBlock manifest, recording explicit warnings if any sources/domains are skipped.
pub fn export_vtk_multi(path: &Path, results: &[CaseResult], opts: &VtkOptions) -> Result<ExportSummary, String> {
    if results.is_empty() {
        return Err("no simulation results available for multi-case VTK export".into());
    }
    if results.len() == 1 {
        return export_vtk(path, &results[0], opts);
    }
    let dir = path.parent().unwrap_or_else(|| Path::new(""));
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("cases");
    let vtm_path = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("vtm")) {
        path.to_path_buf()
    } else {
        dir.join(format!("{stem}.vtm"))
    };

    let ext_opts = VtkExtendedOptions::from_vtk(opts.clone());
    let mut total_bytes = 0usize;
    let mut total_cells = 0usize;
    let mut extra_files = Vec::new();
    let mut warnings = Vec::new();

    let mut vtm_w = open_buffered_writer(&vtm_path)?;
    let vtm_err = |e: std::io::Error| format!("cannot write {}: {e}", vtm_path.display());
    vtm_w.write_all(b"<?xml version=\"1.0\"?>\n").map_err(&vtm_err)?;
    vtm_w
        .write_all(b"<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\" byte_order=\"LittleEndian\">\n")
        .map_err(&vtm_err)?;
    vtm_w.write_all(b"  <vtkMultiBlockDataSet>\n").map_err(&vtm_err)?;

    for (ci, res) in results.iter().enumerate() {
        let src = match resolve_vtk_source_ext(res, &ext_opts) {
            Ok(s) => s,
            Err(e) => {
                warnings.push(format!("case {} ('{}'): skipped ({e})", res.case, res.case_name));
                continue;
            }
        };
        for w in collect_skipped_vtk_warnings(res, src, &opts.domain) {
            warnings.push(format!("case {} ('{}'): {w}", res.case, res.case_name));
        }
        let (grid, _, _) = build_vtk_grid_ext(res, src, opts.frame, &opts.domain, None)?;
        let fname = format!("{stem}_case_{}.vtu", res.case);
        let fpath = dir.join(&fname);
        total_cells += grid.types.len();
        total_bytes += grid.write_vtu_file(&fpath)?;
        extra_files.push(fpath);
        writeln!(
            vtm_w,
            "    <DataSet index=\"{ci}\" name=\"{}\" file=\"{}\"/>",
            xml_escape(&res.case_name),
            xml_escape(&fname)
        )
        .map_err(&vtm_err)?;
    }

    vtm_w.write_all(b"  </vtkMultiBlockDataSet>\n").map_err(&vtm_err)?;
    vtm_w.write_all(b"</VTKFile>\n").map_err(&vtm_err)?;
    vtm_w.flush().map_err(&vtm_err)?;
    total_bytes += vtm_w.bytes;

    if extra_files.is_empty() {
        return Err("no cases contained exportable spatial fields".into());
    }
    Ok(ExportSummary {
        path: vtm_path,
        format: ExportFormat::Vtu,
        bytes: total_bytes,
        records: total_cells,
        note: format!("multi-case ParaView export ({} case file(s))", extra_files.len()),
        extra_files,
        warnings,
    })
}

/// Writes spatial fields and `FieldData` from a [`CaseResult`] to a compressed ParaView VTKHDF 2.1 file (`.vtkhdf`, `.h5`, `.hdf5`).
pub fn export_vtkhdf(path: &Path, result: &CaseResult, opts: &VtkOptions) -> Result<ExportSummary, String> {
    crate::hdf5::export_vtkhdf(path, result, opts)
}

/// Writes spatial fields using [`VtkExtendedOptions`] (supporting `mode_index`, `Particles`,
/// `Nozzle`, and `Harmonics`) to a compressed ParaView VTKHDF 2.1 file.
pub fn export_vtkhdf_ext(path: &Path, result: &CaseResult, opts: &VtkExtendedOptions) -> Result<ExportSummary, String> {
    crate::hdf5::export_vtkhdf_ext(path, result, opts)
}

/// Writes ALL cases to a compressed ParaView VTKHDF 2.1 archive: case 0 under `/VTKHDF` (direct
/// ParaView compatibility) and, when `results.len() > 1`, every case under `/omp_cases/case_N/VTKHDF`.
pub fn export_vtkhdf_cases(path: &Path, results: &[CaseResult], opts: &VtkOptions) -> Result<ExportSummary, String> {
    crate::hdf5::export_vtkhdf_cases(path, results, opts)
}

/// Writes ALL spatial domains of `result` to a compressed VTKHDF 2.1 archive: the primary domain
/// under `/VTKHDF` and every additional domain under `/omp_domains/<tag>/VTKHDF`.
pub fn export_vtkhdf_all_domains(path: &Path, result: &CaseResult, opts: &VtkOptions) -> Result<ExportSummary, String> {
    crate::hdf5::export_vtkhdf_all_domains(path, result, opts)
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

/// Detects a complete square multi-port S-parameter matrix stored as `|S{r}{c}|` [dB] and
/// `arg(S{r}{c})` [deg] spectrum pairs (`1 <= r, c <= N <= 9`) in `result.spectra`.
///
/// When `preferred_ports` is `Some(n)`, prefers a component with exactly `n` ports.
/// Returns `(comp_name, n_ports, freqs_hz, s_matrices, z0_ohm)`.
fn extract_s_matrix_spectra(
    result: &CaseResult,
    default_z0: f64,
    preferred_ports: Option<usize>,
) -> Option<(String, usize, Vec<f64>, Vec<crate::rf::network::NPortMatrix>, f64)> {
    use std::collections::BTreeMap;

    // Collect `(comp -> ((r0, c0) -> (&mag_spec, &phase_spec)))` with 0-based indices.
    let mut by_comp: BTreeMap<&str, BTreeMap<(usize, usize), (&Spectrum, &Spectrum)>> = BTreeMap::new();
    for sp in &result.spectra {
        let bytes = sp.name.as_bytes();
        if bytes.len() != 5 || bytes[0] != b'|' || bytes[1] != b'S' || bytes[4] != b'|' {
            continue;
        }
        if !bytes[2].is_ascii_digit() || !bytes[3].is_ascii_digit() || bytes[2] == b'0' || bytes[3] == b'0' {
            continue;
        }
        if !sp.unit.eq_ignore_ascii_case("dB") || sp.freq.is_empty() || sp.data.len() != sp.freq.len() {
            continue;
        }
        let r = (bytes[2] - b'0') as usize;
        let c = (bytes[3] - b'0') as usize;
        let ph_name = format!("arg(S{r}{c})");
        let Some(ph) = result.spectra.iter().find(|q| {
            q.comp == sp.comp
                && q.name == ph_name
                && q.freq.len() == sp.freq.len()
                && q.data.len() == sp.freq.len()
        }) else {
            continue;
        };
        by_comp
            .entry(sp.comp.as_str())
            .or_default()
            .entry((r - 1, c - 1))
            .or_insert((sp, ph));
    }

    let mut fallback: Option<(String, usize, Vec<f64>, Vec<crate::rf::network::NPortMatrix>, f64)> = None;
    for (comp, entries) in by_comp {
        let max_idx = entries.keys().flat_map(|&(r, c)| [r, c]).max()?;
        let n_ports = max_idx + 1;
        if entries.len() != n_ports * n_ports {
            continue;
        }
        let Some(&(first_mag, _)) = entries.get(&(0, 0)) else {
            continue;
        };
        let n_f = first_mag.freq.len();
        let mut consistent = true;
        for r in 0..n_ports {
            for c in 0..n_ports {
                let Some(&(mag, ph)) = entries.get(&(r, c)) else {
                    consistent = false;
                    break;
                };
                if mag.freq.len() != n_f || ph.freq.len() != n_f {
                    consistent = false;
                    break;
                }
                if mag
                    .freq
                    .iter()
                    .zip(&first_mag.freq)
                    .any(|(&a, &b)| (a - b).abs() > 1e-6 * b.abs().max(1.0))
                {
                    consistent = false;
                    break;
                }
            }
            if !consistent {
                break;
            }
        }
        if !consistent {
            continue;
        }

        // Keep native Z0 from component metric "Z0" unconditionally so S-parameters carry their true
        // reference impedance; any explicit opts.z0 override renormalizes via Kurokawa power waves.
        let z0_native = result
            .metrics
            .iter()
            .find(|(mc, mn, v, _)| mc == comp && mn == "Z0" && v.is_finite() && *v > 0.0)
            .map(|(_, _, v, _)| *v)
            .unwrap_or(default_z0);

        let mut order: Vec<usize> = (0..n_f)
            .filter(|&i| first_mag.freq[i].is_finite() && first_mag.freq[i] >= 0.0)
            .collect();
        order.sort_by(|&a, &b| first_mag.freq[a].total_cmp(&first_mag.freq[b]));
        if order.is_empty() {
            continue;
        }

        let mut freqs_hz = Vec::with_capacity(order.len());
        let mut mats = Vec::with_capacity(order.len());
        let z0_vec = vec![z0_native; n_ports];
        for i in order {
            freqs_hz.push(first_mag.freq[i]);
            let mut data = Vec::with_capacity(n_ports * n_ports);
            for r in 0..n_ports {
                for c in 0..n_ports {
                    let (mag, ph) = entries[&(r, c)];
                    let mag_lin = 10.0_f64.powf(mag.data[i] / 20.0);
                    data.push(Complex64::from_polar(mag_lin, ph.data[i].to_radians()));
                }
            }
            mats.push(crate::rf::network::NPortMatrix {
                n_ports,
                data,
                z0: z0_vec.clone(),
            });
        }

        let cand = (comp.to_string(), n_ports, freqs_hz, mats, z0_native);
        if preferred_ports == Some(n_ports) {
            return Some(cand);
        }
        if fallback.is_none() {
            fallback = Some(cand);
        }
    }
    fallback
}

/// Formats multi-port S-parameter spectra (`|S{r}{c}|` [dB] + `arg(S{r}{c})` [deg]), frequency-domain
/// impedance (`el_zprobe`), or AC transfer/reflection spectra from a [`CaseResult`] into a standard
/// Touchstone v1.1/v2.0 (`.sNp`) string.
///
/// Returns `(touchstone_text, n_ports, n_frequencies)`.
pub fn export_touchstone_to_string(
    result: &CaseResult,
    opts: &TouchstoneOptions,
) -> Result<(String, usize, usize), String> {
    if !(opts.z0.is_finite() && opts.z0 > 0.0) {
        return Err(format!("Touchstone reference impedance Z0 must be positive (got {})", opts.z0));
    }

    // Fast path: complete square complex S-parameter spectra (`|S{r}{c}|` [dB] + `arg(S{r}{c})` [deg])
    // when the user has not explicitly selected el_zprobe / AC channels.
    if opts.probe.is_none()
        && opts.port2_probe.is_none()
        && opts.s21_channel.is_none()
        && opts.ref_channel.is_none()
        && let Some((comp, n_ports, freqs_hz, s_mats, z0_native)) =
            extract_s_matrix_spectra(result, opts.z0, opts.ports)
        && opts.ports.is_none_or(|p| p == n_ports)
    {
        // Renormalize S-parameters via exact Kurokawa power-wave conversion (S -> Z -> S') when
        // the caller requests a non-default opts.z0 that differs from the solved native Z0.
        let do_renorm = (opts.z0 - 50.0).abs() > 1e-9 && (opts.z0 - z0_native).abs() > 1e-6 * z0_native.max(1.0);
        let z0 = if do_renorm { opts.z0 } else { z0_native };
        let mut matrices = Vec::with_capacity(s_mats.len());
        for s_mat in s_mats {
            let s_eff = if do_renorm {
                let z_abs = s_mat.s_to_z().map_err(|e| {
                    format!("cannot renormalize Touchstone S-parameters from Z0={z0_native} to {} Ohm: {e}", opts.z0)
                })?;
                let z_new = crate::rf::network::NPortMatrix {
                    n_ports,
                    data: z_abs.data,
                    z0: vec![opts.z0; n_ports],
                };
                z_new.z_to_s().map_err(|e| {
                    format!("cannot renormalize Touchstone S-parameters from Z0={z0_native} to {} Ohm: {e}", opts.z0)
                })?
            } else {
                s_mat
            };
            let m = match opts.param {
                TouchstoneParam::S => s_eff,
                TouchstoneParam::Z => {
                    let mut z = s_eff.s_to_z()?;
                    for r in 0..n_ports {
                        for c in 0..n_ports {
                            let norm_f = (z.z0[r] * z.z0[c]).sqrt();
                            z.set(r, c, z.get(r, c) / norm_f);
                        }
                    }
                    z
                }
                TouchstoneParam::Y => {
                    let mut y = s_eff.s_to_y()?;
                    for r in 0..n_ports {
                        for c in 0..n_ports {
                            let norm_f = (y.z0[r] * y.z0[c]).sqrt();
                            y.set(r, c, y.get(r, c) * norm_f);
                        }
                    }
                    y
                }
            };
            matrices.push(m);
        }
        let param_kind = match opts.param {
            TouchstoneParam::S => crate::rf::network::TouchstoneParamKind::S,
            TouchstoneParam::Z => crate::rf::network::TouchstoneParamKind::Z,
            TouchstoneParam::Y => crate::rf::network::TouchstoneParamKind::Y,
        };
        let version = if n_ports >= 5 {
            crate::rf::network::TouchstoneVersion::V2_0
        } else {
            crate::rf::network::TouchstoneVersion::V1_1
        };
        let mut comments = vec![
            format!(
                "OpenMultiPhysics Touchstone {} export",
                if n_ports >= 5 { "v2.0" } else { "v1.1" }
            ),
            format!("Case: {}", result.case_name),
            format!("Source component: {comp}"),
            format!(
                "Ports: {n_ports}, Parameter: {}, Format: {}, R = {z0} Ohm",
                opts.param.code(),
                opts.format.code()
            ),
        ];
        if do_renorm {
            comments.push(format!("Renormalized from native Z0 = {z0_native} Ohm to R = {z0} Ohm"));
        }
        if matches!(opts.param, TouchstoneParam::Z | TouchstoneParam::Y) {
            comments.push(format!(
                "Note: per Touchstone spec, Z and Y values are normalized to R = {z0} Ohm"
            ));
        }
        let ts = crate::rf::network::TouchstoneData {
            version,
            n_ports,
            param: param_kind,
            format: opts.format,
            freq_unit: opts.freq_unit,
            z0: vec![z0; n_ports],
            freqs_hz,
            matrices,
            comments,
        };
        let n_freqs = ts.freqs_hz.len();
        let text = crate::rf::network::format_touchstone_snp(&ts)?;
        return Ok((text, n_ports, n_freqs));
    }

    let all = extract_complex_spectra(&result.spectra);
    if all.is_empty() {
        return Err("no frequency-domain S-parameter, impedance (el_zprobe), or complex amplitude/phase spectra found in this case result; run a Steady State (Frequency) study first".into());
    }
    let zprobes: Vec<&ComplexSpectrum> = all.iter().filter(|s| s.is_impedance).collect();
    let others: Vec<&ComplexSpectrum> = all.iter().filter(|s| !s.is_impedance).collect();

    let n_ports = match opts.ports {
        Some(1) => 1,
        Some(2) => 2,
        Some(p) => {
            return Err(format!(
                "Touchstone exporter supports 1-port (.s1p) and 2-port (.s2p) for el_zprobe/AC spectra, and arbitrary N-port (.sNp) for S-parameter spectra (got {p})"
            ));
        }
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

/// Writes Touchstone v1.1 / v2.0 (`.s1p` .. `.s9p`) network parameters from a [`CaseResult`] to `path`.
///
/// If `opts.ports` is `None` and `path` ends with `.sNp` (`N in 1..=9`), the port count is inferred
/// from the filename extension.
pub fn export_touchstone(path: &Path, result: &CaseResult, opts: &TouchstoneOptions) -> Result<ExportSummary, String> {
    let mut effective = opts.clone();
    if effective.ports.is_none()
        && let Some(ext) = path.extension().and_then(|e| e.to_str())
    {
        let lower = ext.to_ascii_lowercase();
        let bytes = lower.as_bytes();
        if bytes.len() == 3 && bytes[0] == b's' && bytes[2] == b'p' && bytes[1].is_ascii_digit() && bytes[1] != b'0' {
            effective.ports = Some((bytes[1] - b'0') as usize);
        }
    }
    let (text, n_ports, n_freqs) = export_touchstone_to_string(result, &effective)?;
    let bytes = write_text_file(path, &text)?;
    let ver = if n_ports >= 5 { "v2.0" } else { "v1.1" };
    Ok(ExportSummary {
        path: path.to_path_buf(),
        format: ExportFormat::Touchstone,
        bytes,
        records: n_freqs,
        note: format!(
            "Touchstone {ver} .s{n_ports}p ({} {} R={}, {n_freqs} freq pts)",
            effective.param.code(),
            effective.format.code(),
            effective.z0
        ),
        extra_files: vec![],
        warnings: vec![],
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

    enum SpicePrintProbe {
        VoltageDiff(usize, usize),
        Current(String),
    }

    let mut used_names: HashSet<String> = HashSet::new();
    let mut comp_spice_name: HashMap<String, String> = HashMap::new();
    let mut exported_nodes: BTreeMap<usize, String> = BTreeMap::new();
    let mut print_probes: Vec<SpicePrintProbe> = vec![];
    let mut body = String::new();
    let mut models: Vec<String> = vec![];
    let mut subckts: Vec<String> = vec![];
    let mut n_devices = 0usize;

    for c in &comps {
        let p = P { comp: c, project: proj, case };
        let nd = |pin: &str| node_label(nets.n(c.id, pin));
        let mut record_nodes = true;
        match c.kind.as_str() {
            "el_ground" => {
                // Ground defines SPICE reference node 0
                record_nodes = false;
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
                print_probes.push(SpicePrintProbe::Current(name));
                n_devices += 1;
            }
            "el_voltmeter" => {
                record_nodes = false;
                let np = nets.n(c.id, "p");
                let nn_raw = nets.n(c.id, "n");
                let nn = if nets.pins.get(&nn_raw).copied().unwrap_or(0) <= 1 && nn_raw != 0 {
                    0
                } else {
                    nn_raw
                };
                let nn_lbl = if nn == 0 { "0".to_string() } else { node_label(nn) };
                let _ = writeln!(body, "* Voltmeter '{}' across {} and {}", c.name, nd("p"), nn_lbl);
                if np != nn {
                    print_probes.push(SpicePrintProbe::VoltageDiff(np, nn));
                }
            }
            "el_zprobe" => {
                record_nodes = false;
                let np = nets.n(c.id, "p");
                let nn = nets.n(c.id, "n");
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
                if np != nn {
                    print_probes.push(SpicePrintProbe::VoltageDiff(np, nn));
                }
            }
            other => {
                record_nodes = false;
                let pins: Vec<String> = crate::library::interfaces_of(c)
                    .into_iter()
                    .filter(|pt| matches!(pt.domain, crate::library::Domain::Electric))
                    .map(|pt| format!("{}={}", pt.name, nd(&pt.name)))
                    .collect();
                let _ = writeln!(body, "* [not exported to SPICE] {other} '{}' ({})", c.name, pins.join(", "));
            }
        }
        if record_nodes {
            for pt in crate::library::interfaces_of(c) {
                if matches!(pt.domain, crate::library::Domain::Electric) {
                    let n = nets.n(c.id, &pt.name);
                    if n != 0 {
                        exported_nodes.insert(n, node_label(n));
                    }
                }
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
    let _ = writeln!(out, ".OPTIONS TEMP={} GMIN=1e-11 RSHUNT=1e12", fmt_spice_num(proj.study.circuit.t_amb));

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
        let mut print_kind: Option<&'static str> = None;
        out.push_str("\n* --- Study analysis ---\n");
        match proj.study.kind {
            StudyKind::Static | StudyKind::Modal | StudyKind::Buckling | StudyKind::RandomVibration => {
                out.push_str(".OP\n");
            }
            StudyKind::Transient => {
                let dt = if proj.study.circuit.step > 0.0 { proj.study.circuit.step } else { proj.study.dt.max(1e-12) };
                let te = proj.study.t_end.max(dt);
                let uic = if proj.study.circuit.dc_init { "" } else { " UIC" };
                let _ = writeln!(out, ".TRAN {} {}{uic}", fmt_spice_num(dt), fmt_spice_num(te));
                print_kind = Some("TRAN");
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
                print_kind = Some("AC");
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
                    print_kind = Some("DC");
                } else {
                    out.push_str(".OP\n");
                }
            }
        }
        if let Some(kind) = print_kind {
            let is_ac = kind == "AC";
            let mut terms: Vec<String> = vec![];
            let mut seen_terms: HashSet<String> = HashSet::new();
            for probe in &print_probes {
                match probe {
                    SpicePrintProbe::VoltageDiff(np, nn) => {
                        let p_ok = *np == 0 || exported_nodes.contains_key(np);
                        let n_ok = *nn == 0 || exported_nodes.contains_key(nn);
                        if !p_ok || !n_ok || np == nn {
                            continue;
                        }
                        // Avoid literal node `0` inside `V(0,n)` / `VM(0,n)`, which ngspice warns on;
                        // negate voltage (and shift AC phase in radians by +pi) to preserve polarity.
                        let exprs = match (is_ac, *np, *nn) {
                            (true, p, 0) => vec![format!("VM({})", node_label(p)), format!("VP({})", node_label(p))],
                            (true, 0, n) => vec![
                                format!("VM({})", node_label(n)),
                                format!("VP({})+3.141592653589793", node_label(n)),
                            ],
                            (true, p, n) => vec![
                                format!("VM({},{})", node_label(p), node_label(n)),
                                format!("VP({},{})", node_label(p), node_label(n)),
                            ],
                            (false, p, 0) => vec![format!("V({})", node_label(p))],
                            (false, 0, n) => vec![format!("-V({})", node_label(n))],
                            (false, p, n) => vec![format!("V({},{})", node_label(p), node_label(n))],
                        };
                        for e in exprs {
                            if seen_terms.insert(e.clone()) {
                                terms.push(e);
                            }
                        }
                    }
                    SpicePrintProbe::Current(vname) => {
                        let e = format!("I({vname})");
                        if seen_terms.insert(e.clone()) {
                            terms.push(e);
                        }
                    }
                }
            }
            if terms.is_empty() {
                for lbl in exported_nodes.values().take(6) {
                    if is_ac {
                        terms.push(format!("VM({lbl})"));
                        terms.push(format!("VP({lbl})"));
                    } else {
                        terms.push(format!("V({lbl})"));
                    }
                }
            }
            if !terms.is_empty() {
                let _ = writeln!(out, ".PRINT {kind} {}", terms.join(" "));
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
        warnings: vec![],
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
        warnings: vec![],
    })
}

/// Writes a binary glTF 2.0 (`.glb`) 3D scene with extended mode and multi-scalar field options.
pub fn export_glb_ext(
    path: &Path,
    results: &[CaseResult],
    case: Option<usize>,
    opts: &crate::gltf_export::GlbExtendedOptions,
) -> Result<ExportSummary, String> {
    let r = select_case(results, case)?;
    let bytes = crate::gltf_export::export_glb_file_ext(path, r, opts)?;
    Ok(ExportSummary {
        path: path.to_path_buf(),
        format: ExportFormat::Glb,
        bytes,
        records: 1,
        note: format!("glTF 2.0 binary 3D scene ({bytes} bytes)"),
        extra_files: vec![],
        warnings: vec![],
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
        warnings: vec![],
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
            solver_wall_time: None,
            simulated_time: None,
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
            fe_volumes: vec![],
            stress_tensors: vec![],
            fatigue_maps: vec![],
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
    fn vtk_and_vtkhdf_fe_volume_tet4_hex8_with_stress_tensors() {
        let mut res = sample_case_result();
        let node_ids: Arc<Vec<i32>> = Arc::new((0..12).collect());
        // Visual::Mesh only carries boundary skin triangles, while FeVolumeCells carries true 3D interior cells.
        res.visuals.push(Visual::Mesh {
            comp: 42,
            src: NodeSrc::Global,
            nodes: node_ids.clone(),
            tris: Arc::new(vec![[0, 1, 2]]),
            tri_elem: Arc::new(vec![0]),
            lines: Arc::new(vec![]),
            color: [170, 170, 200],
            name: "SolidBlock".into(),
            stress: Some(0),
            scalar: false,
            efield: None,
            line_radius: 0.0,
        });
        res.fe_volumes.push(crate::result::FeVolumeCells {
            comp: 42,
            name: "SolidBlock".into(),
            src: NodeSrc::Global,
            nodes: node_ids,
            conn: Arc::new(vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
            offsets: Arc::new(vec![4, 12]),
            vtk_types: Arc::new(vec![VTK_TETRA, VTK_HEXAHEDRON]),
            elem_ids: Arc::new(vec![0, 1]),
        });

        let pts0 = vec![
            // Tet4 (0..4)
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            // Hex8 (4..12)
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [2.0, 0.0, 1.0],
            [3.0, 0.0, 1.0],
            [3.0, 1.0, 1.0],
            [2.0, 1.0, 1.0],
        ];
        let mut pts1 = pts0.clone();
        pts1[3][2] += 0.02;
        pts1[11][0] += 0.05;

        res.frames.push(Snapshot {
            t: 0.0,
            nodes: pts0,
            stress: vec![vec![0.0, 0.0]],
            plastic: vec![vec![0.0, 0.0]],
            ..Default::default()
        });
        res.frames.push(Snapshot {
            t: 0.25,
            nodes: pts1,
            // Tet4: uniaxial 100 MPa (vm = 100 MPa); Hex8: pure shear tau_xy = 50 MPa (vm = sqrt(3)*50 MPa)
            stress: vec![vec![100.0e6, 50.0e6 * 3.0_f32.sqrt()]],
            plastic: vec![vec![0.0, 0.015]],
            ..Default::default()
        });
        res.stress_tensors.push(crate::result::StressTensorFrame {
            part: "SolidBlock".into(),
            t: 0.0,
            tensors: vec![[0.0; 6], [0.0; 6]],
            shell_resultants: vec![],
            max_vm: 0.0,
            max_elem: 0,
            max_pos: [0.0; 3],
            ..Default::default()
        });
        res.stress_tensors.push(crate::result::StressTensorFrame {
            part: "SolidBlock".into(),
            t: 0.25,
            tensors: vec![
                [100.0e6, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 50.0e6, 0.0, 0.0],
            ],
            shell_resultants: vec![],
            max_vm: 100.0e6,
            max_elem: 0,
            max_pos: [0.25, 0.25, 0.25],
            ..Default::default()
        });

        // 1. Direct VtkGrid & VTU XML verification
        let (grid, t, note) = build_fe_vtk_mode(&res, Some(1), &None, None).unwrap();
        assert!((t - 0.25).abs() < 1e-12);
        assert!(note.contains("FE volume mesh"), "note = {note}");
        assert_eq!(grid.points.len(), 12);
        assert_eq!(grid.types, vec![VTK_TETRA, VTK_HEXAHEDRON]);
        assert_eq!(grid.offsets, vec![4, 12]);
        assert_eq!(grid.connectivity, (0..12).collect::<Vec<i32>>());

        let find_cell = |name: &str| -> &VtkArrayF32 {
            grid.cell_f32.iter().find(|a| a.name == name).unwrap_or_else(|| panic!("missing CellData {name}"))
        };
        assert_eq!(find_cell("stress_tensor_Pa").n_comp, 6);
        assert!((find_cell("von_mises_stress_Pa").data[0] - 100.0e6).abs() < 1.0);
        assert!((find_cell("sigma_1").data[0] - 100.0e6).abs() < 10.0);
        assert!(find_cell("sigma_3").data[0].abs() < 10.0);
        assert!((find_cell("tresca").data[0] - 100.0e6).abs() < 10.0);
        // Pure shear tau_xy = 50 MPa => sigma_1 = +50 MPa, sigma_2 = 0, sigma_3 = -50 MPa, tresca = 100 MPa.
        assert!((find_cell("sigma_1").data[1] - 50.0e6).abs() < 10.0);
        assert!(find_cell("sigma_2").data[1].abs() < 10.0);
        assert!((find_cell("sigma_3").data[1] + 50.0e6).abs() < 10.0);
        assert!((find_cell("tresca").data[1] - 100.0e6).abs() < 10.0);
        assert!((find_cell("equivalent_plastic_strain").data[1] - 0.015).abs() < 1e-6);

        let (xml, _) = export_vtu_to_string(&res, &VtkOptions::default()).unwrap();
        assert!(xml.contains("NumberOfPoints=\"12\" NumberOfCells=\"2\""));
        assert!(xml.contains("Name=\"types\""));
        assert!(xml.contains("10 12"));
        assert!(xml.contains("Name=\"offsets\""));
        assert!(xml.contains("4 12"));
        assert!(xml.contains("0 1 2 3 4 5 6 7 8 9 10 11"));
        assert!(xml.contains("Name=\"stress_tensor_Pa\" NumberOfComponents=\"6\""));
        assert!(xml.contains("Name=\"stress_xx\""));
        assert!(xml.contains("Name=\"stress_xz\""));
        assert!(xml.contains("Name=\"sigma_1\""));
        assert!(xml.contains("Name=\"sigma_3\""));
        assert!(xml.contains("Name=\"tresca\""));

        // 2. VTKHDF 2.1 round-trip verification (/VTKHDF/Types, /VTKHDF/Connectivity, /VTKHDF/Offsets, CellData)
        let hdf_path = std::env::temp_dir().join(format!("omp_test_fe_vol_export_{}.vtkhdf", std::process::id()));
        let sum = export_vtkhdf(&hdf_path, &res, &VtkOptions::default()).unwrap();
        assert!(sum.bytes > 0);
        let raw = std::fs::read(&hdf_path).unwrap();
        let _ = std::fs::remove_file(&hdf_path);

        let rd = crate::hdf5::Hdf5Reader::open(&raw).unwrap();
        assert_eq!(rd.read_i64_vec("/VTKHDF/NumberOfPoints").unwrap(), vec![12]);
        assert_eq!(rd.read_i64_vec("/VTKHDF/NumberOfCells").unwrap(), vec![2]);
        assert_eq!(rd.read_i64_vec("/VTKHDF/NumberOfConnectivityIds").unwrap(), vec![12]);
        assert_eq!(rd.read_u8_vec("/VTKHDF/Types").unwrap(), vec![VTK_TETRA, VTK_HEXAHEDRON]);
        assert_eq!(rd.read_i64_vec("/VTKHDF/Connectivity").unwrap(), (0..12i64).collect::<Vec<_>>());
        assert_eq!(rd.read_i64_vec("/VTKHDF/Offsets").unwrap(), vec![0, 4, 12]);
        let s1_all = rd.read_f32_vec("/VTKHDF/CellData/sigma_1").unwrap();
        let s3_all = rd.read_f32_vec("/VTKHDF/CellData/sigma_3").unwrap();
        let tr_all = rd.read_f32_vec("/VTKHDF/CellData/tresca").unwrap();
        let st_all = rd.read_f32_vec("/VTKHDF/CellData/stress_tensor_Pa").unwrap();
        assert_eq!(s1_all.len(), 4); // 2 frames * 2 cells
        assert_eq!(st_all.len(), 24); // 2 frames * 2 cells * 6 components
        assert!((s1_all[2] - 100.0e6).abs() < 10.0);
        assert!((s1_all[3] - 50.0e6).abs() < 10.0);
        assert!((s3_all[3] + 50.0e6).abs() < 10.0);
        assert!((tr_all[3] - 100.0e6).abs() < 10.0);
    }

    #[test]
    fn vtk_fe_volume_wedge_pyramid_quadratic_csr_offsets_and_mp_temp() {
        let mut res = sample_case_result();
        let n_pts = 20;
        let node_ids: Arc<Vec<i32>> = Arc::new((0..n_pts as i32).collect());
        // CSR offsets (len = n_cells + 1, leading 0) covering Pyramid(5) + Wedge(6) + Tet10(10) + Hex20(20).
        let mut conn = Vec::new();
        conn.extend_from_slice(&[0, 1, 2, 3, 4]); // Pyramid
        conn.extend_from_slice(&[0, 2, 1, 4, 6, 5]); // Wedge
        conn.extend_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]); // Tet10
        conn.extend(0..20u32); // Hex20
        res.fe_volumes.push(crate::result::FeVolumeCells {
            comp: 99,
            name: "MpSolid".into(),
            src: NodeSrc::Mp(0),
            nodes: node_ids,
            conn: Arc::new(conn),
            offsets: Arc::new(vec![0, 5, 11, 21, 41]),
            vtk_types: Arc::new(vec![VTK_PYRAMID, VTK_WEDGE, VTK_QUADRATIC_TETRA, VTK_QUADRATIC_HEXAHEDRON]),
            elem_ids: Arc::new(vec![0, 1, 2, 3]),
        });
        let mp_nodes: Vec<[f32; 4]> = (0..n_pts).map(|i| [i as f32, 0.0, 0.0, 300.0 + 10.0 * i as f32]).collect();
        res.frames.push(Snapshot { t: 0.0, mp: vec![mp_nodes], ..Default::default() });

        let (grid, _, _) = build_fe_vtk_mode(&res, Some(0), &None, None).unwrap();
        assert_eq!(grid.types, vec![VTK_PYRAMID, VTK_WEDGE, VTK_QUADRATIC_TETRA, VTK_QUADRATIC_HEXAHEDRON]);
        assert_eq!(grid.offsets, vec![5, 11, 21, 41]);
        let pt_temp = grid.point_f32.iter().find(|a| a.name == "temperature").unwrap();
        let cell_temp = grid.cell_f32.iter().find(|a| a.name == "temperature").unwrap();
        assert_eq!(pt_temp.data.len(), n_pts);
        assert_eq!(cell_temp.data.len(), 4);
        // Pyramid nodes 0..5 have T = 300, 310, 320, 330, 340 -> mean 320 K.
        assert!((cell_temp.data[0] - 320.0).abs() < 1e-4);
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

    #[test]
    fn mag2d_rotor_transform_and_harmonic_h_im_export() {
        let dom = MagDomainViz {
            comp: "PM Motor (rotor)".into(),
            axisymmetric: false,
            depth: 0.1,
            axis: [0.0, 0.0, 1.0],
            origin: [1.0, 2.0, 3.0],
            motion_axis: [1.0, 0.0, 0.0],
            nodes: vec![[1.0, 0.0], [2.0, 0.0], [1.0, 1.0]],
            tris: vec![[0, 1, 2]],
            elem_region: vec![0],
            region_names: vec!["Rotor Iron".into()],
            frames: vec![MagFrame {
                t: 0.01,
                freq: Some(50.0),
                potential: vec![0.1, 0.2, 0.3],
                bx: vec![1.0],
                by: vec![0.0],
                hx: vec![100.0],
                hy: vec![0.0],
                hx_im: vec![0.0],
                hy_im: vec![50.0],
                rotor_angle: std::f64::consts::FRAC_PI_2,
                translation: 0.5,
                ..Default::default()
            }],
            ..Default::default()
        };
        let (grid, coord, _) = build_mag2d_vtk(&dom, Some(0)).unwrap();
        assert!((coord - 50.0).abs() < 1e-12);
        // Node (1, 0) rotated +90 deg -> (0, 1), translated +0.5 along x -> (0.5, 1.0), plus origin (1, 2, 3) -> (1.5, 3.0, 3.0)
        assert!((grid.points[0][0] - 1.5).abs() < 1e-5, "p0 = {:?}", grid.points[0]);
        assert!((grid.points[0][1] - 3.0).abs() < 1e-5, "p0 = {:?}", grid.points[0]);
        assert!((grid.points[0][2] - 3.0).abs() < 1e-5, "p0 = {:?}", grid.points[0]);
        // B = (1, 0) rotated +90 deg -> (0, 1, 0)
        let b = grid.cell_f32.iter().find(|a| a.name == "B_T").unwrap();
        assert!(b.data[0].abs() < 1e-5 && (b.data[1] - 1.0).abs() < 1e-5);
        // H_im = (0, 50) rotated +90 deg -> (-50, 0, 0)
        let him = grid.cell_f32.iter().find(|a| a.name == "H_im_Am").unwrap();
        assert!((him.data[0] + 50.0).abs() < 1e-4 && him.data[1].abs() < 1e-4);
        let hmag = grid.cell_f32.iter().find(|a| a.name == "H_mag_Am").unwrap();
        assert!((hmag.data[0] - (100.0f32).hypot(50.0)).abs() < 1e-3);
    }

    #[test]
    fn vtk_particles_nozzle_harmonics_mode_and_all_domains() {
        let mut res = sample_case_result();
        // Add FE visual + 2 modes
        res.visuals.push(Visual::Mesh {
            comp: 1,
            src: NodeSrc::Global,
            nodes: Arc::new(vec![0, 1, 2]),
            tris: Arc::new(vec![[0, 1, 2]]),
            tri_elem: Arc::new(vec![0]),
            lines: Arc::new(vec![]),
            color: [100, 150, 200],
            name: "Plate".into(),
            stress: None,
            scalar: false,
            efield: None,
            line_radius: 0.0,
        });
        res.frames.push(Snapshot {
            t: 0.0,
            nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            particles: vec![vec![[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]],
            ..Default::default()
        });
        res.modes.push(crate::result::Mode {
            freq: 10.0,
            damping: 0.01,
            eff_mass: [1.0, 0.0, 0.0],
            frames: vec![
                Snapshot { t: 0.0, nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], ..Default::default() },
                Snapshot { t: 0.25, nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.1], [0.0, 1.0, 0.0]], ..Default::default() },
            ],
        });
        res.modes.push(crate::result::Mode {
            freq: 45.0,
            damping: 0.02,
            eff_mass: [0.0, 2.0, 0.0],
            frames: vec![
                Snapshot { t: 0.0, nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], ..Default::default() },
                Snapshot { t: 0.25, nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.5], [0.0, 1.0, 0.0]], ..Default::default() },
            ],
        });
        // Add harmonic shape
        res.harmonics.push(crate::result::Harmonic {
            freq: 120.0,
            nodes: vec![[[0.0, 0.0]; 3], [[0.03, 0.04], [0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0]; 3]],
            ..Default::default()
        });
        // Add 2D nozzle field (2x1 quads)
        res.nozzle_fields.push(crate::gas::nozzle_fv::FieldViz {
            comp: "Noz1".into(),
            dim3: false,
            ni: 2,
            nj: 1,
            ni_ext: 0,
            nj_ext: 0,
            nth: vec![1],
            x: vec![0.0, 0.5, 1.0],
            r_wall: vec![0.1, 0.15, 0.2],
            eta: vec![0.0, 1.0],
            x_throat: 0.0,
            r_throat: 0.1,
            axis: [1.0, 0.0, 0.0],
            ref_dir: [0.0, 1.0, 0.0],
            throat_pos: [0.0, 0.0, 0.0],
            body: None,
            fields: vec![
                crate::cfd::viz::ExtraMeta { name: "pressure".into(), unit: "Pa".into(), group: "Flow".into(), signed: false },
                crate::cfd::viz::ExtraMeta { name: "Mach number (frozen)".into(), unit: "-".into(), group: "Flow".into(), signed: false },
            ],
            frames: vec![crate::gas::nozzle_fv::NozzleFrame {
                t: 0.05,
                v: vec![
                    crate::cfd::viz::QField::new(&[2.0e5, 1.0e5]),
                    crate::cfd::viz::QField::new(&[1.2, 2.4]),
                ],
            }],
        });

        // 1. Mode 1 export selects z=0.5 displacement instead of mode 0 (z=0.1)
        let (xml_m1, _) = export_vtu_mode_to_string(&res, &VtkOptions::default(), Some(1)).unwrap();
        assert!(xml_m1.contains("5.0000000e-1"), "mode 1 displacement missing in VTU");

        // 2. Particles VTU export
        let (p_grid, _, _) = build_particles_vtk(&res, Some(0), &None).unwrap();
        assert_eq!(p_grid.points.len(), 2);
        assert_eq!(p_grid.types, vec![VTK_VERTEX, VTK_VERTEX]);

        // 3. Nozzle VTU export
        let (n_grid, _, _) = build_nozzle_vtk(&res.nozzle_fields[0], Some(0)).unwrap();
        assert_eq!(n_grid.types, vec![VTK_QUAD, VTK_QUAD]);
        assert!(n_grid.cell_f32.iter().any(|a| a.name == "pressure"));
        assert!(n_grid.cell_f32.iter().any(|a| a.name.contains("Mach")));

        // 4. Harmonics VTU export
        let (h_grid, f_hz, _) = build_harmonics_vtk(&res, Some(0), &None).unwrap();
        assert!((f_hz - 120.0).abs() < 1e-12);
        let mag = h_grid.point_f32.iter().find(|a| a.name == "displacement_mag").unwrap();
        assert!((mag.data[1] - 0.05).abs() < 1e-5);

        // 5. Single-domain export_vtk reports warnings for skipped nozzle/harmonics/particles
        let p_single = std::env::temp_dir().join(format!("omp_test_single_{}.vtu", std::process::id()));
        let sum_single = export_vtk(&p_single, &res, &VtkOptions::default()).unwrap();
        assert!(!sum_single.warnings.is_empty(), "expected skipped-source warnings");
        let _ = std::fs::remove_file(&p_single);

        // 6. export_vtk_all_domains writes .vtm + one .vtu per domain
        let dir = std::env::temp_dir().join(format!("omp_test_all_dom_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sum_all = export_vtk_all_domains(&dir.join("scene.vtm"), &res, &VtkOptions::default()).unwrap();
        assert!(sum_all.path.exists());
        assert_eq!(sum_all.extra_files.len(), 4); // fe + nozzle + harmonics + particles
        assert!(sum_all.extra_files.iter().all(|p| p.exists()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn csv_circuit_nets_and_pipe_profiles_sections() {
        let mut res = sample_case_result();
        res.circ = Some(crate::circuit::viz::CircuitViz {
            layout: crate::circuit::viz::CircuitLayout {
                comps: vec![crate::circuit::viz::CircGeo {
                    name: "V1".into(),
                    kind: "el_vsource".into(),
                    pos: [0.0, 0.0],
                    size: [40.0, 40.0],
                    pins: vec![
                        crate::circuit::viz::PinGeo { name: "p".into(), pos: [0.0, 20.0], dir: [0.0, 1.0], node: 1 },
                        crate::circuit::viz::PinGeo { name: "n".into(), pos: [0.0, -20.0], dir: [0.0, -1.0], node: 0 },
                    ],
                    label: "5 V".into(),
                    machine: None,
                    wave: "dc".into(),
                }],
                wires: vec![],
                n_nodes: 2,
                lo: [0.0, 0.0],
                hi: [100.0, 100.0],
            },
            frames: vec![
                crate::circuit::viz::CircFrame { t: 0.0, v: vec![0.0, 5.0], w: vec![], c: vec![] },
                crate::circuit::viz::CircFrame { t: 1e-3, v: vec![0.0, 4.9], w: vec![], c: vec![] },
            ],
            ..Default::default()
        });
        res.flow = Some(crate::gas::viz::FlowLayout {
            pipes: vec![crate::gas::viz::PipeGeo {
                comp: "IntakePipe".into(),
                kind: "gas_pipe".into(),
                len: 1.0,
                n: 2,
                d: vec![0.05, 0.05, 0.05],
                path: vec![[0.0, 0.0], [100.0, 0.0]],
                periodic: false,
                closed: [false, false],
                outline: None,
            }],
            ..Default::default()
        });
        res.flow_frames = vec![crate::gas::viz::FlowFrame {
            t: 0.02,
            pipes: vec![vec![101325.0, 300.0, 173.5, 1.18, 347.0, 100000.0, 298.0, 347.0, 1.16, 347.0]],
            ..Default::default()
        }];

        let opts = CsvOptions { include_circuit_nets: true, include_pipe_profiles: true, ..Default::default() };
        let csv = export_csv_to_string(std::slice::from_ref(&res), Some(0), &opts).unwrap();
        assert!(csv.contains("# circuit net voltages"));
        assert!(csv.contains("net_1 (V1.p) [V]"));
        assert!(csv.contains("# pipe profile: IntakePipe"));
        assert!(csv.contains("x [m],pressure [Pa],temperature [K],velocity [m/s],density [kg/m^3],speed_of_sound [m/s],Mach [-]"));
        assert!(csv.contains("0.25,101325,300,173.5,1.18,347,0.5"));

        let c_only = export_circuit_nets_csv_to_string(std::slice::from_ref(&res), Some(0)).unwrap();
        assert!(c_only.contains("net_1 (V1.p) [V]"));
        let p_only = export_pipe_profiles_csv_to_string(std::slice::from_ref(&res), Some(0), Some(0)).unwrap();
        assert!(p_only.contains("0.75,100000,298,347,1.16,347,1"));
    }
}
