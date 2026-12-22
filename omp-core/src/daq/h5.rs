//! HDF5 measurement files through the pure-Rust reader of [`crate::hdf5`].
//!
//! Every group becomes a [`DaqGroup`]; every 1-D numeric dataset a channel (floats of 32 / 64 bit, signed and unsigned
//! integers of 8 / 32 / 64 bit as supported by the reader). Dataset attributes `unit` / `units` /
//! `unit_string` give the unit text. Timing, in the order of precedence:
//!
//! 1. the attributes `dt` / `wf_increment` / `sample_interval` (and `t0` / `wf_start_offset` / `start_time`) of the dataset,
//! 2. a sibling dataset named `time` / `t` / `Time` / `time_s` of equal length,
//! 3. the same attributes on the parent group.
//!
//! Datasets of other types (compound, strings) or higher rank are listed as warnings.

use super::{DaqChannel, DaqFile, DaqFormat, DaqGroup};
use crate::hdf5::{AttrValue, DType, Hdf5Reader};

fn attr_f64(a: &std::collections::BTreeMap<String, AttrValue>, keys: &[&str]) -> Option<f64> {
    for k in keys {
        match a.get(*k) {
            Some(AttrValue::F64(v)) => return Some(*v),
            Some(AttrValue::I64(v)) => return Some(*v as f64),
            Some(AttrValue::U64(v)) => return Some(*v as f64),
            Some(AttrValue::U32(v)) => return Some(*v as f64),
            Some(AttrValue::Str(s)) => {
                if let Ok(v) = s.trim().parse::<f64>() {
                    return Some(v);
                }
            }
            _ => {}
        }
    }
    None
}

fn attr_str(a: &std::collections::BTreeMap<String, AttrValue>, keys: &[&str]) -> Option<String> {
    for k in keys {
        if let Some(AttrValue::Str(s)) = a.get(*k) {
            return Some(s.clone());
        }
    }
    None
}

/// Numeric content of a dataset as `f64` (any supported numeric type).
fn dataset_f64(
    rd: &Hdf5Reader,
    path: &str,
) -> Result<(Vec<u64>, Vec<f64>, std::collections::BTreeMap<String, AttrValue>), String> {
    let (dt, dims, raw, attrs) = rd.read_dataset_raw(path)?;
    let vals: Vec<f64> = match dt {
        DType::F64 => {
            raw.chunks_exact(8).map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).collect()
        }
        DType::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect(),
        DType::I64 => raw
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f64)
            .collect(),
        DType::U64 => raw
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f64)
            .collect(),
        DType::I32 => raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect(),
        DType::U32 => raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect(),
        DType::U8 => raw.iter().map(|&b| b as f64).collect(),
        DType::FixedStr { .. } => return Err(format!("dataset '{path}' holds strings")),
    };
    Ok((dims, vals, attrs))
}

fn walk(rd: &Hdf5Reader, path: &str, depth: usize, file: &mut DaqFile) {
    if depth > 8 {
        return;
    }
    let Ok(children) = rd.list_group(path) else { return };
    let mut group = DaqGroup {
        name: if path == "/" { "/".to_string() } else { path.trim_start_matches('/').to_string() },
        ..Default::default()
    };
    if let Ok(a) = rd.read_attrs(path) {
        for (k, v) in &a {
            match v {
                AttrValue::Str(s) => {
                    group.props.insert(k.clone(), s.clone());
                }
                AttrValue::F64(x) => {
                    group.props.insert(k.clone(), x.to_string());
                }
                AttrValue::I64(x) => {
                    group.props.insert(k.clone(), x.to_string());
                }
                _ => {}
            }
        }
    }
    let parent_attrs = rd.read_attrs(path).unwrap_or_default();
    let mut subgroups: Vec<String> = Vec::new();
    let mut loaded: Vec<(String, Vec<f64>, std::collections::BTreeMap<String, AttrValue>)> = Vec::new();
    for child in children {
        let cp = if path == "/" { format!("/{child}") } else { format!("{path}/{child}") };
        if rd.list_group(&cp).is_ok() {
            subgroups.push(cp);
            continue;
        }
        match dataset_f64(rd, &cp) {
            Ok((dims, vals, attrs)) => {
                if dims.len() > 1 && dims.iter().filter(|&&d| d > 1).count() > 1 {
                    file.warnings
                        .push(format!("dataset '{cp}' has rank {}; only 1-D datasets are channels", dims.len()));
                    continue;
                }
                if let Ok(skipped) = rd.skipped_attrs(&cp) {
                    for s in skipped {
                        file.warnings.push(format!("dataset '{cp}': {s}; attribute skipped"));
                    }
                }
                loaded.push((child, vals, attrs));
            }
            Err(e) => file.warnings.push(format!("dataset '{cp}' skipped: {e}")),
        }
    }
    let time_vals: Option<Vec<f64>> = loaded
        .iter()
        .find(|(n, _, _)| matches!(n.to_lowercase().as_str(), "time" | "t" | "time_s"))
        .map(|(_, v, _)| v.clone());
    for (name, vals, attrs) in &loaded {
        let unit = attr_str(attrs, &["unit", "units", "unit_string"]).unwrap_or_default();
        let mut ch = DaqChannel::new(name.clone(), unit, vals.clone());
        let dt = attr_f64(attrs, &["dt", "wf_increment", "sample_interval"])
            .or_else(|| attr_f64(&parent_attrs, &["dt", "wf_increment", "sample_interval"]));
        let t0 = attr_f64(attrs, &["t0", "wf_start_offset", "start_time"])
            .or_else(|| attr_f64(&parent_attrs, &["t0", "wf_start_offset", "start_time"]))
            .unwrap_or(0.0);
        let is_time = matches!(name.to_lowercase().as_str(), "time" | "t" | "time_s");
        if let Some(dt) = dt.filter(|d| *d > 0.0) {
            ch.t0 = t0;
            ch.dt = dt;
        } else if let Some(tv) = &time_vals
            && !is_time
            && tv.len() == vals.len()
        {
            ch.time = tv.clone();
        } else if is_time {
            ch.time = vals.clone();
        }
        group.channels.push(ch);
    }
    if !group.channels.is_empty() || !group.props.is_empty() {
        file.groups.push(group);
    }
    for sg in subgroups {
        walk(rd, &sg, depth + 1, file);
    }
}

/// Reads the numeric 1-D datasets of an HDF5 file.
pub fn read_hdf5(name: &str, bytes: &[u8]) -> Result<DaqFile, String> {
    let rd = Hdf5Reader::open(bytes)?;
    let mut file = DaqFile::new(DaqFormat::Hdf5, name);
    walk(&rd, "/", 0, &mut file);
    if file.groups.iter().all(|g| g.channels.is_empty()) {
        return Err("the HDF5 file holds no 1-D numeric datasets".into());
    }
    Ok(file)
}
