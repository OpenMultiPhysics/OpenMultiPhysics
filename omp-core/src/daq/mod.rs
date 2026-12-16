//! Data-acquisition (DAQ) ingestion: pure-Rust readers for measurement files that feed the
//! calibration bench ([`crate::opt::calibrate`]) and report templates ([`crate::report`]).
//!
//! | Reader | Formats |
//! |---|---|
//! | [`tdms`] | NI LabVIEW / DAQmx `.tdms` (TDMS 2.0: segments, lead-in, raw data index, interleaved and contiguous layout, big-endian segments, DAQmx format-changing scalers) |
//! | [`mdf4`] | ASAM MDF 4.x `.mf4` (HD / DG / CG / CN / CC blocks, DT / DZ / DL / HL data, unsorted data groups, linear / rational / table conversions) |
//! | [`h5`] | HDF5 files read through [`crate::hdf5::Hdf5Reader`] (one group per channel group, 1-D numeric datasets) |
//! | [`csv`] | oscilloscope CSV (Tektronix, Keysight / Agilent, Rigol headers) and generic delimited text |
//!
//! Every reader returns a [`DaqFile`]: groups of [`DaqChannel`]s with values in SI-like physical
//! units and, when the file defines one, a time axis. Times are in seconds; value units are kept
//! as the text found in the file (`unit` of the channel).

pub mod csv;
pub mod h5;
pub mod mdf4;
pub mod tdms;

use std::collections::BTreeMap;
use std::path::Path;

/// File format a [`DaqFile`] was read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DaqFormat {
    Tdms,
    Mdf4,
    Hdf5,
    Csv,
}

impl DaqFormat {
    pub fn label(self) -> &'static str {
        match self {
            DaqFormat::Tdms => "NI TDMS",
            DaqFormat::Mdf4 => "ASAM MDF4",
            DaqFormat::Hdf5 => "HDF5",
            DaqFormat::Csv => "CSV",
        }
    }
}

/// One measured signal: values plus an explicit or uniform time axis.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DaqChannel {
    pub name: String,
    pub unit: String,
    pub values: Vec<f64>,
    /// Explicit sample times [s]; empty means `t0 + k·dt`.
    pub time: Vec<f64>,
    /// Start time [s] of a uniform axis.
    pub t0: f64,
    /// Sample interval [s] of a uniform axis (0 = no time axis known: the index is used).
    pub dt: f64,
    pub props: BTreeMap<String, String>,
}

impl DaqChannel {
    pub fn new(name: impl Into<String>, unit: impl Into<String>, values: Vec<f64>) -> DaqChannel {
        DaqChannel { name: name.into(), unit: unit.into(), values, ..Default::default() }
    }

    /// Sets a uniform time axis `t0 + k·dt`.
    pub fn with_uniform_time(mut self, t0: f64, dt: f64) -> DaqChannel {
        self.t0 = t0;
        self.dt = dt;
        self.time.clear();
        self
    }

    /// Sets explicit sample times.
    pub fn with_time(mut self, time: Vec<f64>) -> DaqChannel {
        self.time = time;
        self
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Sample times [s]: the explicit axis if it matches the values, else `t0 + k·dt` (the sample
    /// index when no interval is known).
    pub fn times(&self) -> Vec<f64> {
        if self.time.len() == self.values.len() {
            return self.time.clone();
        }
        let dt = if self.dt > 0.0 { self.dt } else { 1.0 };
        (0..self.values.len()).map(|k| self.t0 + dt * k as f64).collect()
    }
}

/// A named group of channels (TDMS group, MDF4 channel group, HDF5 group, CSV file).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DaqGroup {
    pub name: String,
    pub channels: Vec<DaqChannel>,
    pub props: BTreeMap<String, String>,
}

/// Parsed measurement file.
#[derive(Clone, Debug, PartialEq)]
pub struct DaqFile {
    pub format: DaqFormat,
    pub source: String,
    pub groups: Vec<DaqGroup>,
    pub props: BTreeMap<String, String>,
    /// Non-fatal findings (unsupported channel types, conversions left raw, truncated data).
    pub warnings: Vec<String>,
}

impl DaqFile {
    pub fn new(format: DaqFormat, source: &str) -> DaqFile {
        DaqFile { format, source: source.to_string(), groups: Vec::new(), props: BTreeMap::new(), warnings: Vec::new() }
    }

    /// All channels with their group.
    pub fn channels(&self) -> Vec<(&DaqGroup, &DaqChannel)> {
        let mut out = Vec::new();
        for g in &self.groups {
            for c in &g.channels {
                out.push((g, c));
            }
        }
        out
    }

    /// Channel names as `group/channel`.
    pub fn channel_names(&self) -> Vec<String> {
        self.channels().iter().map(|(g, c)| format!("{}/{}", g.name, c.name)).collect()
    }

    /// Finds a channel by `group/channel`, `group.channel` or by a channel name that is unique in the
    /// file (case-insensitive fallback).
    pub fn find(&self, query: &str) -> Option<&DaqChannel> {
        let q = query.trim();
        if q.is_empty() {
            return None;
        }
        let all = self.channels();
        for (g, c) in &all {
            if format!("{}/{}", g.name, c.name) == q || format!("{}.{}", g.name, c.name) == q {
                return Some(c);
            }
        }
        for (g, c) in &all {
            let a = format!("{}/{}", g.name, c.name).to_lowercase();
            let b = format!("{}.{}", g.name, c.name).to_lowercase();
            let ql = q.to_lowercase();
            if a == ql || b == ql {
                return Some(c);
            }
        }
        let exact: Vec<&DaqChannel> = all.iter().filter(|(_, c)| c.name == q).map(|(_, c)| *c).collect();
        if exact.len() == 1 {
            return Some(exact[0]);
        }
        let ql = q.to_lowercase();
        let loose: Vec<&DaqChannel> =
            all.iter().filter(|(_, c)| c.name.to_lowercase() == ql).map(|(_, c)| *c).collect();
        if loose.len() == 1 {
            return Some(loose[0]);
        }
        None
    }

    /// One-line-per-channel overview (name, unit, samples, time span).
    pub fn summary(&self) -> String {
        let mut s = format!("{} file '{}': {} group(s)\n", self.format.label(), self.source, self.groups.len());
        for (g, c) in self.channels() {
            let t = c.times();
            let span = match (t.first(), t.last()) {
                (Some(a), Some(b)) => format!("{a:.6e} .. {b:.6e} s"),
                _ => "empty".to_string(),
            };
            s.push_str(&format!("  {}/{} [{}]: {} samples, {}\n", g.name, c.name, c.unit, c.len(), span));
        }
        for w in &self.warnings {
            s.push_str(&format!("  warning: {w}\n"));
        }
        s
    }
}

/// Reads a measurement file from `bytes` choosing the format from the content (TDMS tag `TDSm`, MDF4 id
/// `MDF     `, the HDF5 signature) and otherwise treating it as delimited text. `name` is used for messages and
/// as the CSV group name.
pub fn read_daq_bytes(name: &str, bytes: &[u8]) -> Result<DaqFile, String> {
    if bytes.starts_with(b"TDSm") {
        tdms::read_tdms(name, bytes)
    } else if bytes.starts_with(b"MDF     ") {
        mdf4::read_mdf4(name, bytes)
    } else if crate::hdf5::is_hdf5_bytes(bytes) {
        h5::read_hdf5(name, bytes)
    } else {
        csv::read_csv(name, bytes)
    }
}

/// Reads a measurement file from disk (`.tdms`, `.mf4`, `.h5` / `.hdf5`, `.csv` / `.txt`, detected by content).
pub fn read_daq_file(path: &Path) -> Result<DaqFile, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
    let name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| path.display().to_string());
    read_daq_bytes(&name, &bytes)
}

/// Linear interpolation of `(t, y)` at the query times `tq` (clamped to the end values outside `t`; `t` ascending).
pub fn resample_linear(t: &[f64], y: &[f64], tq: &[f64]) -> Vec<f64> {
    let n = t.len().min(y.len());
    if n == 0 {
        return vec![f64::NAN; tq.len()];
    }
    if n == 1 {
        return vec![y[0]; tq.len()];
    }
    let mut out = Vec::with_capacity(tq.len());
    let mut k = 0usize;
    for &x in tq {
        // queries are usually ascending: advance the bracket, restart when going backwards
        if k + 1 >= n || x < t[k] {
            k = 0;
        }
        while k + 2 < n && t[k + 1] < x {
            k += 1;
        }
        let (t0, t1) = (t[k], t[k + 1]);
        let v = if x <= t[0] {
            y[0]
        } else if x >= t[n - 1] {
            y[n - 1]
        } else if t1 > t0 {
            y[k] + (y[k + 1] - y[k]) * (x - t0) / (t1 - t0)
        } else {
            y[k]
        };
        out.push(v);
    }
    out
}

/// Strips a `unit` from a `name (unit)` / `name [unit]` label: returns `(name, unit)`.
pub(crate) fn split_label_unit(label: &str) -> (String, String) {
    let l = label.trim();
    for (open, close) in [('(', ')'), ('[', ']')] {
        if l.ends_with(close)
            && let Some(i) = l.rfind(open)
        {
            let name = l[..i].trim().to_string();
            let unit = l[i + 1..l.len() - 1].trim().to_string();
            if !name.is_empty() {
                return (name, unit);
            }
        }
    }
    (l.to_string(), String::new())
}
