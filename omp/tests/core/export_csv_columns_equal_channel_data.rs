//! The CSV export carries the result data unchanged.
//!
//! A CSV file is what leaves the program for spreadsheets, scripts and reports, so a column that is
//! shifted, truncated or printed with fewer digits is a wrong engineering result that nothing in the
//! program flags. The reference is the in-memory `CaseResult`. Rust prints an f64 with the shortest
//! digit string that reads back to the same number, so the expected difference between a parsed cell
//! and the stored value is exactly zero (bit equality, NaN equal to NaN); no tolerance is needed.
//!
//! The export is parsed here with an independent RFC-4180 reader (quotes, doubled quotes, embedded
//! commas and line breaks), split into blocks at blank lines, and compared with the result:
//!   * the time table: header `time [s]` and one `comp: name [unit]` column per channel with data, in
//!     channel order, one row per time sample,
//!   * spectra (`# spectrum:` blocks), curves (`# curve:` blocks), modal table (`# modes`) and the
//!     scalar metrics (`# metrics`),
//!   * the channel filter selects exactly the channels it names,
//!   * the file written by `export_csv` equals the string.
//! Examples: `el_rc_step` (time table), `el_rlc_ac` (spectra), `el_cmos_inverter` (curves),
//! `cantilever_modal` (modes), `pde_room_modes_2d` (metrics).

use crate::common::*;
use omp::export::{CsvOptions, export_csv, export_csv_to_string};

/// RFC-4180 records: quoted cells may hold commas, doubled quotes and line breaks.
fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let mut recs: Vec<Vec<String>> = vec![];
    let mut rec: Vec<String> = vec![];
    let mut cell = String::new();
    let mut quoted = false;
    let mut it = text.chars().peekable();
    while let Some(c) = it.next() {
        if quoted {
            if c == '"' {
                if it.peek() == Some(&'"') {
                    cell.push('"');
                    it.next();
                } else {
                    quoted = false;
                }
            } else {
                cell.push(c);
            }
            continue;
        }
        match c {
            '"' if cell.is_empty() => quoted = true,
            ',' => rec.push(std::mem::take(&mut cell)),
            '\r' => {}
            '\n' => {
                rec.push(std::mem::take(&mut cell));
                recs.push(std::mem::take(&mut rec));
            }
            _ => cell.push(c),
        }
    }
    if !cell.is_empty() || !rec.is_empty() {
        rec.push(cell);
        recs.push(rec);
    }
    assert!(!quoted, "unterminated quoted cell in the CSV");
    recs
}

/// Blocks separated by blank records; each block is its records, comment lines included.
fn blocks(recs: Vec<Vec<String>>) -> Vec<Vec<Vec<String>>> {
    let mut out: Vec<Vec<Vec<String>>> = vec![];
    let mut cur: Vec<Vec<String>> = vec![];
    for r in recs {
        if r.len() == 1 && r[0].is_empty() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(r);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn is_comment(r: &[String]) -> bool {
    r.first().is_some_and(|c| c.starts_with('#'))
}

/// Block records without leading `#` comment lines.
fn body(b: &[Vec<String>]) -> &[Vec<String>] {
    let k = b.iter().position(|r| !is_comment(r)).unwrap_or(b.len());
    &b[k..]
}

fn comment(b: &[Vec<String>]) -> String {
    b.iter().take_while(|r| is_comment(r)).map(|r| r.join(",")).collect::<Vec<_>>().join("\n")
}

fn num(cell: &str, what: &str) -> f64 {
    cell.parse::<f64>().unwrap_or_else(|e| panic!("{what}: cell {cell:?} is not a number ({e})"))
}

fn same(got: f64, want: f64, what: &str) {
    assert!(
        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
        "{what}: parsed {got:e} (bits {:#x}), stored {want:e} (bits {:#x})",
        got.to_bits(),
        want.to_bits()
    );
}

fn header(comp: &str, name: &str, unit: &str) -> String {
    if unit.is_empty() { format!("{comp}: {name}") } else { format!("{comp}: {name} [{unit}]") }
}

fn export(results: &[CaseResult]) -> String {
    export_csv_to_string(results, None, &CsvOptions::default()).expect("csv export")
}

#[test]
fn time_table_columns_equal_channel_data() {
    let r = run(&demo_id("el_rc_step"), 0);
    let text = export(std::slice::from_ref(&r));
    let bs = blocks(parse_csv(&text));
    let table = bs
        .iter()
        .find(|b| body(b).first().is_some_and(|h| h.first().map(String::as_str) == Some("time [s]")))
        .expect("no time table in the CSV");
    let rows = body(table);
    let cols: Vec<usize> = (0..r.channels.len()).filter(|&k| r.data.get(k).is_some_and(|d| !d.is_empty())).collect();
    assert!(cols.len() >= 2, "el_rc_step has {} channels with data", cols.len());
    // header: time column first, then the channels in order with their units
    let want_hdr: Vec<String> = std::iter::once("time [s]".to_string())
        .chain(cols.iter().map(|&k| header(&r.channels[k].comp, &r.channels[k].name, &r.channels[k].unit)))
        .collect();
    assert_eq!(rows[0], want_hdr, "CSV header differs from the channel list");
    assert_eq!(rows.len() - 1, r.time.len(), "CSV rows: {}, time samples: {}", rows.len() - 1, r.time.len());
    for (i, row) in rows[1..].iter().enumerate() {
        assert_eq!(row.len(), want_hdr.len(), "row {i} has {} cells, header has {}", row.len(), want_hdr.len());
        same(num(&row[0], "time"), r.time[i], &format!("time[{i}]"));
        for (j, &k) in cols.iter().enumerate() {
            same(num(&row[j + 1], &want_hdr[j + 1]), r.data[k][i], &format!("{}[{i}]", want_hdr[j + 1]));
        }
    }
    // the case header names the case
    assert!(
        comment(&bs[0]).contains(&format!("# case: {}", r.case_name))
            || text.contains(&format!("# case: {}", r.case_name)),
        "no '# case: {}' line",
        r.case_name
    );
}

#[test]
fn spectrum_blocks_equal_stored_spectra() {
    let r = run(&demo_id("el_rlc_ac"), 0);
    assert!(!r.spectra.is_empty(), "el_rlc_ac produced no spectra");
    let bs = blocks(parse_csv(&export(std::slice::from_ref(&r))));
    let found: Vec<&Vec<Vec<String>>> = bs.iter().filter(|b| comment(b).starts_with("# spectrum:")).collect();
    let stored: Vec<_> = r.spectra.iter().filter(|s| !s.freq.is_empty()).collect();
    assert_eq!(
        found.len(),
        stored.len(),
        "spectrum blocks in the CSV: {}, spectra stored: {}",
        found.len(),
        stored.len()
    );
    for (b, sp) in found.iter().zip(&stored) {
        let want = format!(
            "# spectrum: {}: {}",
            sp.comp,
            if sp.unit.is_empty() { sp.name.clone() } else { format!("{} [{}]", sp.name, sp.unit) }
        );
        assert_eq!(comment(b), want, "spectrum comment line");
        let rows = body(b);
        assert_eq!(rows[0][0], "frequency [Hz]", "spectrum x header");
        assert_eq!(rows.len() - 1, sp.freq.len().min(sp.data.len()), "{}: rows", sp.name);
        for (i, row) in rows[1..].iter().enumerate() {
            same(num(&row[0], "frequency"), sp.freq[i], &format!("{} f[{i}]", sp.name));
            same(num(&row[1], "value"), sp.data[i], &format!("{} y[{i}]", sp.name));
        }
    }
}

#[test]
fn curve_blocks_equal_stored_curves() {
    let r = run(&demo_id("el_cmos_inverter"), 0);
    assert!(!r.curves.is_empty(), "el_cmos_inverter produced no curves");
    let bs = blocks(parse_csv(&export(std::slice::from_ref(&r))));
    let found: Vec<&Vec<Vec<String>>> = bs.iter().filter(|b| comment(b).starts_with("# curve:")).collect();
    let stored: Vec<_> = r.curves.iter().filter(|c| !c.x.is_empty()).collect();
    assert_eq!(found.len(), stored.len(), "curve blocks in the CSV: {}, curves stored: {}", found.len(), stored.len());
    for (b, cv) in found.iter().zip(&stored) {
        let rows = body(b);
        let xh = if cv.x_unit.is_empty() { cv.x_name.clone() } else { format!("{} [{}]", cv.x_name, cv.x_unit) };
        let yh = if cv.unit.is_empty() { cv.name.clone() } else { format!("{} [{}]", cv.name, cv.unit) };
        assert_eq!(rows[0], vec![xh, yh], "{}: curve header", cv.name);
        let n = cv.x.len().min(cv.y.len());
        assert_eq!(rows.len() - 1, n, "{}: rows", cv.name);
        for (i, row) in rows[1..].iter().enumerate() {
            same(num(&row[0], "x"), cv.x[i], &format!("{} x[{i}]", cv.name));
            same(num(&row[1], "y"), cv.y[i], &format!("{} y[{i}]", cv.name));
        }
    }
}

#[test]
fn modal_table_equals_stored_modes() {
    let r = run(&demo_id("cantilever_modal"), 0);
    let bs = blocks(parse_csv(&export(std::slice::from_ref(&r))));
    let b = bs.iter().find(|b| comment(b) == "# modes").expect("no '# modes' block");
    let rows = body(b);
    assert_eq!(rows[0][0], "mode");
    assert_eq!(rows.len() - 1, r.modes.len(), "mode rows: {}, modes stored: {}", rows.len() - 1, r.modes.len());
    for (i, (row, m)) in rows[1..].iter().zip(&r.modes).enumerate() {
        assert_eq!(row[0], (i + 1).to_string(), "mode number");
        same(num(&row[1], "frequency"), m.freq, &format!("mode {} frequency", i + 1));
        same(num(&row[2], "damping"), m.damping, &format!("mode {} damping", i + 1));
        for a in 0..3 {
            same(num(&row[3 + a], "eff mass"), m.eff_mass[a], &format!("mode {} eff_mass[{a}]", i + 1));
        }
    }
}

#[test]
fn metrics_block_equals_stored_metrics() {
    let r = run(&demo_id("pde_room_modes_2d"), 0);
    assert!(!r.metrics.is_empty(), "pde_room_modes_2d produced no metrics");
    let bs = blocks(parse_csv(&export(std::slice::from_ref(&r))));
    let b = bs.iter().find(|b| comment(b) == "# metrics").expect("no '# metrics' block");
    let rows = body(b);
    assert_eq!(rows[0], vec!["component", "metric", "value", "unit"]);
    assert_eq!(rows.len() - 1, r.metrics.len(), "metric rows");
    for (row, (comp, name, val, unit)) in rows[1..].iter().zip(&r.metrics) {
        assert_eq!((&row[0], &row[1], &row[3]), (comp, name, unit), "metric labels");
        same(num(&row[2], name), *val, &format!("metric {comp}/{name}"));
    }
}

#[test]
fn channel_filter_selects_exactly_the_named_channels() {
    let r = run(&demo_id("el_rc_step"), 0);
    let first = &r.channels[0];
    let q = first.comp.to_lowercase();
    let opts = CsvOptions {
        channels: Some(vec![q.clone()]),
        include_metrics: false,
        include_modes: false,
        include_curves: false,
        include_spectra: false,
        ..Default::default()
    };
    let text = export_csv_to_string(std::slice::from_ref(&r), None, &opts).expect("filtered export");
    let bs = blocks(parse_csv(&text));
    let rows = body(&bs[0]);
    // documented rule: the query matches the component name, the channel name, or "comp: name" (case-insensitive substring)
    let want: Vec<String> = std::iter::once("time [s]".to_string())
        .chain(
            r.channels
                .iter()
                .enumerate()
                .filter(|(k, c)| {
                    !r.data[*k].is_empty() && (c.comp.to_lowercase().contains(&q) || c.name.to_lowercase().contains(&q))
                })
                .map(|(_, c)| header(&c.comp, &c.name, &c.unit)),
        )
        .collect();
    assert!(want.len() >= 2, "the filter {q:?} selects no channel");
    assert_eq!(rows[0], want, "filtered header");
    let all = export(std::slice::from_ref(&r));
    assert!(parse_csv(&all)[3].len() >= want.len(), "the unfiltered table is not wider than the filtered one");
    // a filter that matches nothing is an error that says so, not an empty file
    let none = CsvOptions { channels: Some(vec!["no such channel".into()]), ..Default::default() };
    let e = export_csv_to_string(std::slice::from_ref(&r), None, &none).unwrap_err();
    assert!(e.contains("no matching"), "{e}");
}

#[test]
fn case_selection_and_file_output_agree_with_the_string() {
    let r = run(&demo_id("el_rc_step"), 0);
    let e = export_csv_to_string(std::slice::from_ref(&r), Some(7), &CsvOptions::default()).unwrap_err();
    assert!(e.contains("no results for case 7") && e.contains("available cases"), "{e}");
    assert!(export_csv_to_string(&[], None, &CsvOptions::default()).is_err(), "an empty result list must not export");
    let want = export_csv_to_string(std::slice::from_ref(&r), Some(r.case), &CsvOptions::default()).unwrap();
    let path = std::env::temp_dir().join(format!("omp_csv_{}.csv", std::process::id()));
    let summary = export_csv(&path, std::slice::from_ref(&r), Some(r.case), &CsvOptions::default()).unwrap();
    let got = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(got, want, "file content differs from the exported string");
    let rows = want.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).count();
    assert_eq!(summary.records, rows, "summary row count");
}
