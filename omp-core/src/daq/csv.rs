//! Oscilloscope and generic delimited-text (CSV) reader.
//!
//! Header variants understood (all with `,`, `;`, tab or blanks as delimiter, `#` / `%` / `//` comment lines):
//!
//! * **Tektronix** (`MSO` / `DPO` / `TDS`): `key,value` meta lines (`Record Length`, `Sample Interval`,
//!   `Horizontal Units`, `Trigger Point`, `Vertical Units`, ...), then an optional `TIME,CH1,...` row and
//!   the data. Without a time column the time of sample `k` is `(k − Trigger Point)·Sample Interval`.
//! * **Keysight / Agilent** (`InfiniiVision`, `x-axis,1,2` + `second,Volt,Volt` rows or `Time (s),Channel 1 (V)`).
//! * **Rigol** (`DS1000Z`: `X,CH1,Start,Increment` + `Sequence,Volt,<start>,<increment>`; `DS1000E` / `DS2000`:
//!   `Time(s),CH1(V)`). With a `Start` / `Increment` header the time of row `k` is `Start + Increment·x`.
//! * **Generic**: one header row of names (`name`, `name (unit)`, `name [unit]`), an optional units row, then numbers.
//!
//! The first column is the time axis when its name or unit says so (`time`, `t`, `x`, `x-axis`, `sequence`, a time
//! unit) or when no names exist and its values rise strictly; time columns in `ms` / `us` / `ns` / `ps` are
//! converted to seconds. Meta lines are kept in [`DaqFile::props`].

use super::{DaqChannel, DaqFile, DaqFormat, DaqGroup, split_label_unit};
use std::collections::BTreeMap;

/// Splits a delimited line honouring RFC 4180 quoting: a field that starts with `"` (after optional blanks) runs to
/// the closing quote, may contain the delimiter, and holds `""` for a literal quote. Fields that do not start with a
/// quote are split and stripped exactly like in lines without any quote.
fn split_quoted(line: &str, d: char) -> Vec<String> {
    let chars: Vec<char> = line.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    loop {
        let start = i;
        // blanks in front of the opening quote (the delimiter itself may be a blank, e.g. tab)
        while i < chars.len() && chars[i] != d && chars[i].is_whitespace() {
            i += 1;
        }
        if i < chars.len() && chars[i] == '"' {
            i += 1;
            let mut field = String::new();
            while i < chars.len() {
                if chars[i] == '"' {
                    if chars.get(i + 1) == Some(&'"') {
                        field.push('"');
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                field.push(chars[i]);
                i += 1;
            }
            // text between the closing quote and the delimiter is kept, blanks around it are not
            let tail_start = i;
            while i < chars.len() && chars[i] != d {
                i += 1;
            }
            let tail: String = chars[tail_start..i].iter().collect();
            out.push(format!("{}{}", field.trim(), tail.trim()));
        } else {
            i = start;
            while i < chars.len() && chars[i] != d {
                i += 1;
            }
            let raw: String = chars[start..i].iter().collect();
            out.push(raw.trim().trim_matches('"').trim().to_string());
        }
        if i < chars.len() {
            i += 1; // the delimiter; a trailing one yields a last empty field, as with `split`
        } else {
            break;
        }
    }
    out
}

fn split_fields(line: &str, delim: Option<char>) -> Vec<String> {
    let strip = |s: &str| s.trim().trim_matches('"').trim().to_string();
    match delim {
        Some(d) if line.contains('"') => split_quoted(line, d),
        Some(d) => line.split(d).map(strip).collect(),
        None => line.split_whitespace().map(strip).collect(),
    }
}

fn parse_num(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    let t = t.replace(',', ".");
    // the guard keeps "nan"/"inf" words of names from being data
    match t.to_lowercase().as_str() {
        "nan" | "inf" | "-inf" | "+inf" => return None,
        _ => {}
    }
    t.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// A row counts as data when its non-empty fields are all numbers (and there is at least one).
fn is_numeric_row(f: &[String]) -> bool {
    let non_empty: Vec<&String> = f.iter().filter(|s| !s.trim().is_empty()).collect();
    !non_empty.is_empty() && non_empty.iter().all(|s| parse_num(s).is_some())
}

fn detect_delimiter(lines: &[&str]) -> Option<char> {
    // ';' and tab first: files with a decimal comma use them as the field separator
    for d in [';', '\t', ','] {
        let counts: Vec<usize> = lines.iter().take(40).map(|l| l.matches(d).count()).filter(|&c| c > 0).collect();
        if counts.len() >= 2 {
            return Some(d);
        }
    }
    for d in [',', ';', '\t'] {
        if lines.iter().take(40).any(|l| l.contains(d)) {
            return Some(d);
        }
    }
    None
}

const TEK_KEYS: &[&str] = &[
    "model",
    "firmware version",
    "waveform type",
    "point format",
    "horizontal units",
    "horizontal scale",
    "sample interval",
    "record length",
    "gain",
    "offset",
    "trigger point",
    "source",
    "vertical units",
    "vertical scale",
    "vertical offset",
    "label",
    "probe atten",
    "fastframe count",
    "time",
    "yzero",
    "ymult",
    "yoff",
    "xincr",
    "xzero",
    "pt_off",
    "pt_fmt",
    "nr_pt",
    "wfid",
    "hunit",
    "vunit",
];

fn time_unit_factor(u: &str) -> Option<f64> {
    match u.trim().to_lowercase().as_str() {
        "s" | "sec" | "second" | "seconds" => Some(1.0),
        "ms" | "millisecond" | "milliseconds" => Some(1e-3),
        "us" | "µs" | "μs" | "microsecond" | "microseconds" => Some(1e-6),
        "ns" | "nanosecond" | "nanoseconds" => Some(1e-9),
        "ps" | "picosecond" | "picoseconds" => Some(1e-12),
        _ => None,
    }
}

fn is_time_name(n: &str) -> bool {
    let l = n.trim().to_lowercase();
    matches!(
        l.as_str(),
        "time"
            | "t"
            | "x"
            | "x-axis"
            | "xaxis"
            | "sequence"
            | "index"
            | "second"
            | "seconds"
            | "zeit"
            | "time_s"
            | "timestamp"
    )
}

/// Reads delimited text (see the module documentation for the header variants).
pub fn read_csv(name: &str, bytes: &[u8]) -> Result<DaqFile, String> {
    let text = String::from_utf8_lossy(bytes).to_string();
    let text = text.trim_start_matches('\u{feff}');
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.trim_end_matches('\r'))
        .filter(|l| {
            let t = l.trim();
            !t.is_empty() && !t.starts_with('#') && !t.starts_with('%') && !t.starts_with("//")
        })
        .collect();
    if lines.is_empty() {
        return Err("empty file".into());
    }
    let delim = detect_delimiter(&lines);
    let rows: Vec<Vec<String>> = lines.iter().map(|l| split_fields(l, delim)).collect();

    // first data row: numeric row followed by another numeric row with the same count (or the last row)
    let mut first_data = None;
    for i in 0..rows.len() {
        if !is_numeric_row(&rows[i]) {
            continue;
        }
        let nc = rows[i].iter().filter(|s| !s.is_empty()).count();
        let next_ok = i + 1 >= rows.len()
            || (is_numeric_row(&rows[i + 1]) && rows[i + 1].iter().filter(|s| !s.is_empty()).count() == nc);
        if next_ok {
            first_data = Some(i);
            break;
        }
    }
    let Some(d0) = first_data else {
        return Err("no numeric data rows found".into());
    };
    let ncols = rows[d0].iter().filter(|s| !s.is_empty()).count().max(1);

    // numeric block (rows with the data column count)
    let mut cols: Vec<Vec<f64>> = vec![Vec::new(); ncols];
    for r in &rows[d0..] {
        if !is_numeric_row(r) {
            continue;
        }
        for (c, col) in cols.iter_mut().enumerate() {
            let v = r.get(c).and_then(|s| parse_num(s)).unwrap_or(f64::NAN);
            col.push(v);
        }
    }

    // header region
    let header: &[Vec<String>] = &rows[..d0];
    let mut props: BTreeMap<String, String> = BTreeMap::new();
    let mut names: Vec<String> = Vec::new();
    let mut units: Vec<String> = Vec::new();
    let mut rigol_start_inc: Option<(f64, f64)> = None;

    // header rows: `key,value` meta lines go to the properties, the others are candidates for the names / units rows
    let mut candidates: Vec<usize> = Vec::new();
    for (i, r) in header.iter().enumerate() {
        let nonempty: Vec<&String> = r.iter().filter(|s| !s.is_empty()).collect();
        if nonempty.is_empty() {
            continue;
        }
        let key = nonempty[0].to_lowercase();
        let has_num = nonempty.iter().skip(1).any(|s| parse_num(s).is_some());
        let is_tek = TEK_KEYS.contains(&key.as_str()) && key != "time";
        if is_tek || (has_num && nonempty.len() == 2) {
            // key,value meta line; extra fields are units
            props.insert(nonempty[0].clone(), nonempty.get(1).map(|s| s.to_string()).unwrap_or_default());
        } else {
            candidates.push(i);
        }
    }
    // names row and optional units row: a last candidate that starts with a time unit word / "Sequence" is the units row
    let mut name_row: Option<usize> = None;
    let mut units_idx: Option<usize> = None;
    match candidates.len() {
        0 => {}
        1 => name_row = Some(candidates[0]),
        n => {
            let last = candidates[n - 1];
            let first_cell = header[last].iter().find(|s| !s.is_empty()).cloned().unwrap_or_default();
            if time_unit_factor(&first_cell).is_some() || first_cell.to_lowercase() == "sequence" {
                name_row = Some(candidates[n - 2]);
                units_idx = Some(last);
            } else {
                name_row = Some(last);
            }
        }
    }
    // Rigol DS1000Z: names row "X,CH1,Start,Increment" with a units row holding the numbers
    if let (Some(i), Some(ui)) = (name_row, units_idx) {
        let lower: Vec<String> = header[i].iter().map(|s| s.to_lowercase()).collect();
        let si = lower.iter().position(|s| s == "start");
        let ii = lower.iter().position(|s| s == "increment");
        if let (Some(si), Some(ii)) = (si, ii) {
            let u = &header[ui];
            if let (Some(a), Some(b)) = (u.get(si).and_then(|s| parse_num(s)), u.get(ii).and_then(|s| parse_num(s))) {
                rigol_start_inc = Some((a, b));
            }
        }
    }
    if let Some(i) = name_row {
        let mut raw_names: Vec<String> = header[i].iter().filter(|s| !s.is_empty()).cloned().collect();
        raw_names.truncate(ncols);
        let units_row: Option<&Vec<String>> = units_idx.map(|ui| &header[ui]);
        for (c, rn) in raw_names.iter().enumerate() {
            let (n, u) = split_label_unit(rn);
            let from_row = units_row.and_then(|ur| ur.get(c)).cloned().unwrap_or_default();
            let u = if u.is_empty() && parse_num(&from_row).is_none() { from_row } else { u };
            names.push(n);
            units.push(u);
        }
    }
    while names.len() < ncols {
        names.push(format!("col{}", names.len() + 1));
        units.push(String::new());
    }

    // time axis
    let mut time_col: Option<usize> = None;
    let has_names = name_row.is_some();
    if has_names {
        time_col = (0..ncols).find(|&c| is_time_name(&names[c]) || time_unit_factor(&units[c]).is_some() && c == 0);
        if time_col.is_none() && is_time_name(&names[0]) {
            time_col = Some(0);
        }
    } else if ncols >= 2 && cols[0].windows(2).all(|w| w[1] > w[0]) {
        time_col = Some(0);
    }
    let mut time: Vec<f64> = Vec::new();
    let mut t0 = 0.0;
    let mut dt = 0.0;
    let mut explicit_time = false;
    if let Some(tc) = time_col {
        let unit = units[tc].clone();
        let name_l = names[tc].to_lowercase();
        if let Some((start, inc)) = rigol_start_inc
            && (name_l == "x" || unit.to_lowercase() == "sequence")
        {
            time = cols[tc].iter().map(|x| start + inc * x).collect();
        } else {
            let f = time_unit_factor(&unit).unwrap_or(1.0);
            time = cols[tc].iter().map(|x| x * f).collect();
        }
        explicit_time = true;
    } else {
        // Tektronix: uniform axis from the meta lines
        let get = |k: &str| props.iter().find(|(key, _)| key.to_lowercase() == k).and_then(|(_, v)| parse_num(v));
        if let Some(si) = get("sample interval").or_else(|| get("xincr")) {
            dt = si;
            let trig = get("trigger point").unwrap_or(0.0);
            t0 = -trig * si;
        }
    }

    let mut file = DaqFile::new(DaqFormat::Csv, name);
    let mut group = DaqGroup { name: name.to_string(), ..Default::default() };
    for (k, v) in &props {
        group.props.insert(k.clone(), v.clone());
        file.props.insert(k.clone(), v.clone());
    }
    for c in 0..ncols {
        if Some(c) == time_col {
            continue;
        }
        // drop the Start / Increment helper columns of the Rigol header (they only exist in the name row)
        let mut nm = names[c].clone();
        if nm.parse::<u32>().is_ok() {
            nm = format!("CH{nm}");
        }
        let mut ch = DaqChannel::new(nm, units[c].clone(), cols[c].clone());
        if explicit_time {
            ch.time = time.clone();
        } else if dt > 0.0 {
            ch.t0 = t0;
            ch.dt = dt;
        }
        group.channels.push(ch);
    }
    if time_col.is_some() {
        // keep the time axis itself reachable as a channel (as in TDMS / MDF4 files)
        let tn = names[time_col.unwrap_or(0)].clone();
        group.channels.push(DaqChannel::new(tn, "s", time.clone()).with_time(time.clone()));
    }
    if group.channels.is_empty() {
        return Err("no data columns found".into());
    }
    file.groups.push(group);
    Ok(file)
}
