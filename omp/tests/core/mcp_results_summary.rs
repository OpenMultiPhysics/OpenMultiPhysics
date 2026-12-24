//! The result text an agent reads: `run_study` / `get_results` summaries, time series and CSV export.
//!
//! Model: the RC step example (`el_rc_step`, R = 1 kOhm, C = 1 uF, 5 V step). The capacitor voltage is
//! v_C(t) = 5 (1 - exp(-t / RC)) with RC = 1 ms, so at t_end = 5 ms it is 4.96631 V, the resistor carries the
//! remaining 5 - v_C, the series current is the same in the three elements and the capacitor energy is
//! E = C v_C^2 / 2.
//!
//! Tolerances: the implicit time stepping (dt = 10 us, dt / RC = 0.01) departs from the exponential by less than
//! 5 V * (dt / 2RC) * max(t/RC e^(-t/RC)) = 0.01 V, so 0.02 V is used for every comparison with the closed form.
//! Numbers are printed with 5 to 7 significant digits, so values read back from the text agree with each other to
//! 1e-3 relative (the capacitor energy is compared with C v^2 / 2 at that level).
//! The text checks (unit strings, "constant ones not listed", the truncation note, the series clamp of 60 samples,
//! at most 6 channels) pin what an agent sees; a wrong unit, a swapped min / max or a silently cut list
//! would otherwise produce confident wrong conclusions.

use crate::common::mcp::{call, ok};
use omp::mcp::tools::Local;
use serde_json::json;

const V_STEP: f64 = 5.0;
const RC: f64 = 1e3 * 1e-6;
const C: f64 = 1e-6;
const T_END: f64 = 5e-3;
/// closed-form capacitor voltage
fn v_c(t: f64) -> f64 {
    V_STEP * (1.0 - (-t / RC).exp())
}
/// Absolute tolerance on voltages against the closed form [V] (see the header).
const V_TOL: f64 = 0.02;

fn num(s: &str) -> f64 {
    s.trim().parse().unwrap_or_else(|_| panic!("not a number: '{s}'"))
}

/// (unit, [final, min, max]) of the summary line "comp | name [unit]: final, min, max".
fn channel_line(text: &str, comp: &str, name: &str) -> (String, [f64; 3]) {
    let key = format!("{comp} | {name} [");
    let line = text
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with(&key))
        .unwrap_or_else(|| panic!("no channel line '{key}' in:\n{text}"));
    let (head, vals) = line.split_once("]: ").unwrap_or_else(|| panic!("bad channel line '{line}'"));
    let unit = head.split_once('[').unwrap().1.to_string();
    let v: Vec<f64> = vals.split(", ").map(num).collect();
    assert_eq!(v.len(), 3, "final, min, max expected in '{line}'");
    (unit, [v[0], v[1], v[2]])
}

/// The channel lines of a summary, as (component, channel name) pairs.
fn channel_lines(text: &str) -> Vec<(String, String)> {
    text.lines()
        .map(str::trim)
        .filter(|l| {
            !l.starts_with("channels (") && !l.starts_with("spectra (") && l.contains(" | ") && l.contains("]: ")
        })
        .map(|l| {
            let (c, rest) = l.split_once(" | ").unwrap();
            (c.to_string(), rest.split_once(" [").unwrap().0.to_string())
        })
        .collect()
}

/// (t, value) pairs of "comp | name [unit] (t: value): t0: v0, t1: v1, ..." for one channel.
fn series_of(text: &str, comp: &str, name: &str) -> Vec<(f64, f64)> {
    let key = format!("{comp} | {name} [");
    let line = text
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with(&key))
        .unwrap_or_else(|| panic!("no series for '{key}' in:\n{text}"));
    let body = line.split_once("(t: value): ").unwrap_or_else(|| panic!("bad series line '{line}'")).1;
    body.split(", ")
        .map(|p| {
            let (t, v) = p.split_once(": ").unwrap_or_else(|| panic!("bad sample '{p}'"));
            (num(t), num(v))
        })
        .collect()
}

fn run_rc() -> Local {
    let l = Local::new();
    ok(&l, "load_example", json!({"name": "el_rc_step"}));
    let r = ok(&l, "get_component", json!({"component": "R1"}));
    assert!(r.contains("r = 1000"), "the example changed: R1 should be 1 kOhm\n{r}");
    l
}

#[test]
fn run_summary_gives_final_min_max_and_units_of_the_charging_capacitor() {
    let l = run_rc();
    let s = ok(&l, "run_study", json!({}));
    assert!(s.contains("ok in") && s.contains("101 samples") && s.contains("t = 0 … 0.005 s"), "{s}");

    let (unit, [fin, mn, mx]) = channel_line(&s, "C1", "voltage");
    assert_eq!(unit, "V");
    assert!((fin - v_c(T_END)).abs() < V_TOL, "final v_C {fin} vs {}", v_c(T_END));
    // charging from 0: the final value is the maximum and the minimum is the first sample
    assert!(mn.abs() < 1e-3, "min {mn}");
    assert!((mx - fin).abs() < 1e-9 * fin.abs().max(1.0), "max {mx} must equal final {fin}");

    // the resistor carries the rest of the step: min is the final value, max the first sample (a swap shows here)
    let (u_r, [r_fin, r_min, r_max]) = channel_line(&s, "R1", "voltage");
    assert_eq!(u_r, "V");
    assert!((r_fin + fin - V_STEP).abs() < 1e-3, "Kirchhoff: {r_fin} + {fin} = 5 V");
    assert!((r_min - r_fin).abs() < 1e-9 * V_STEP, "R1 min {r_min} vs final {r_fin}");
    assert!((r_max - V_STEP).abs() < 1e-3, "R1 max {r_max}");

    // series circuit: the same current in source, resistor and capacitor, in amperes
    let (u_i, [i_c, _, i_max]) = channel_line(&s, "C1", "current");
    assert_eq!(u_i, "A");
    let (_, [i_r, _, _]) = channel_line(&s, "R1", "current");
    assert!((i_c - i_r).abs() < 1e-3 * i_max, "series current {i_c} vs {i_r}");
    // first sample: i = 5 V / 1 kOhm
    assert!((i_max - V_STEP / 1e3).abs() < 1e-4, "peak current {i_max}");

    // energy in joules: E = C v^2 / 2
    let (u_e, [e_fin, _, _]) = channel_line(&s, "C1", "energy");
    assert_eq!(u_e, "J");
    let e_ref = 0.5 * C * fin * fin;
    assert!((e_fin - e_ref).abs() < 1e-3 * e_ref, "energy {e_fin} vs {e_ref}");
}

#[test]
fn query_channel_limit_and_truncation_note() {
    let l = Local::new();
    let e = call(&l, "get_results", json!({})).unwrap_err();
    assert!(e.contains("no results yet") && e.contains("run_study"), "{e}");
    let e = call(&l, "export_results", json!({"path": "x.csv"})).unwrap_err();
    assert!(e.contains("no simulation results"), "{e}");

    let l = run_rc();
    ok(&l, "run_study", json!({}));

    // a query keeps one component: three capacitor channels, nothing else
    let q = ok(&l, "get_results", json!({"query": "C1"}));
    let lines = channel_lines(&q);
    assert!(!lines.is_empty() && lines.iter().all(|(c, _)| c == "C1"), "{q}");
    assert!(q.contains(&format!("channels ({} of {})", lines.len(), lines.len())), "{q}");
    assert!(!q.contains("more channels"), "nothing is cut: {q}");

    // a limit lower than the matches is announced with the number cut and the way to narrow the list
    let q2 = ok(&l, "get_results", json!({"query": "C1", "max_channels": 2}));
    assert_eq!(channel_lines(&q2).len(), 2, "{q2}");
    assert!(q2.contains(&format!("channels (2 of {})", lines.len())), "{q2}");
    assert!(
        q2.contains(&format!("… {} more channels (get_results with a query narrows them)", lines.len() - 2)),
        "{q2}"
    );

    // without a query the list is shared between the components, not filled by the first one
    let all = ok(&l, "get_results", json!({"max_channels": 4}));
    let shown = channel_lines(&all);
    assert_eq!(shown.len(), 4, "{all}");
    let mut comps: Vec<&str> = shown.iter().map(|(c, _)| c.as_str()).collect();
    comps.dedup();
    comps.sort();
    comps.dedup();
    assert!(comps.len() >= 3, "channels of at least 3 components expected, got {comps:?}\n{all}");
    let total: usize =
        all.split("(4 of ").nth(1).unwrap().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap();
    assert!(all.contains(&format!("… {} more channels", total - 4)), "{all}");
    // channels that never change are counted, not listed
    assert!(all.contains("constant ones not listed"), "{all}");

    // a case index beyond the cases of the model is named as out of range, with the valid indices
    let e = call(&l, "get_results", json!({"case": 7})).unwrap_err();
    assert!(e.contains("case index 7 is out of range") && e.contains("valid indices are 0..0"), "{e}");
}

#[test]
fn time_series_follows_the_closed_form_and_is_clamped() {
    let l = run_rc();
    ok(&l, "run_study", json!({}));

    // 5 samples evenly spread over the 101 stored ones: indices 0, 25, 50, 75, 100 = every 1.25 ms
    let s = ok(&l, "get_results", json!({"query": "C1", "samples": 5}));
    assert!(s.contains("3 matching channel(s)"), "{s}");
    let v = series_of(&s, "C1", "voltage");
    assert_eq!(v.len(), 5, "{s}");
    for (k, (t, val)) in v.iter().enumerate() {
        assert!((t - 1.25e-3 * k as f64).abs() < 1e-9, "sample {k}: t = {t}");
        assert!((val - v_c(*t)).abs() < V_TOL, "t = {t}: {val} vs {}", v_c(*t));
    }
    // the series is monotone: a charging capacitor never discharges
    assert!(v.windows(2).all(|w| w[1].1 > w[0].1), "{v:?}");
    assert!(s.contains("C1 | voltage [V] (t: value)") && s.contains("C1 | current [A] (t: value)"), "{s}");

    // the query is matched against the component and the channel name separately, so "comp | name" finds
    // nothing, and the text says so
    let s = ok(&l, "get_results", json!({"query": "C1 | voltage", "samples": 5}));
    assert!(s.contains("0 matching channel(s)"), "{s}");
    // more samples than allowed: 60 at most
    let s = ok(&l, "get_results", json!({"query": "voltage", "samples": 1000}));
    for c in ["V1", "R1", "C1"] {
        assert_eq!(series_of(&s, c, "voltage").len(), 60, "{c}: {s}");
    }

    // at most 6 channels come back, and the text says that more matched
    let s = ok(&l, "get_results", json!({"samples": 3}));
    let n: usize = s.split("': ").nth(1).unwrap().split(" matching").next().unwrap().parse().unwrap();
    assert!(n > 6, "the example has more than 6 channels, got {n}");
    assert!(s.contains(&format!("{n} matching channel(s), first 6")), "{s}");
    assert_eq!(s.lines().filter(|l| l.contains("(t: value)")).count(), 6, "{s}");
}

#[test]
fn csv_export_parses_back_to_the_channel_data() {
    let l = run_rc();
    ok(&l, "run_study", json!({}));
    let dir = std::env::temp_dir().join(format!("omp_mcp_results_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rc.csv");
    let r = ok(&l, "export_results", json!({"path": path.display().to_string()}));
    assert!(r.contains("1 case(s)") && r.contains("102 CSV rows"), "{r}");

    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.starts_with("# OpenMultiPhysics CSV export (SI units"), "{text}");
    let rows: Vec<&str> = text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
    let header: Vec<&str> = rows[0].split(',').collect();
    assert_eq!(header[0], "time [s]");
    let col = |name: &str| {
        header.iter().position(|h| *h == name).unwrap_or_else(|| panic!("no column '{name}' in {header:?}"))
    };
    let (ct, cv, ce) = (col("time [s]"), col("C1: voltage [V]"), col("C1: energy [J]"));
    let data: Vec<Vec<f64>> = rows[1..].iter().map(|r| r.split(',').map(num).collect()).collect();
    assert_eq!(data.len(), 101);
    assert!(data[0][ct].abs() < 1e-12 && (data[100][ct] - T_END).abs() < 1e-12);
    for row in &data {
        let (t, v) = (row[ct], row[cv]);
        assert!((v - v_c(t)).abs() < V_TOL, "t = {t}: {v} vs {}", v_c(t));
        let e = 0.5 * C * v * v;
        assert!((row[ce] - e).abs() < 1e-3 * e + 1e-15, "t = {t}: E = {} vs {e}", row[ce]);
    }
    // the exported series is the one the summary reports (the text carries 7 digits)
    let s = ok(&l, "get_results", json!({"query": "C1", "samples": 2}));
    let last = series_of(&s, "C1", "voltage")[1];
    assert!(
        (last.0 - data[100][ct]).abs() < 1e-9 && (last.1 - data[100][cv]).abs() < 1e-5 * last.1,
        "{last:?} vs {:?}",
        data[100]
    );

    // a channel filter keeps the time column and the matching channel only
    let p2 = dir.join("c.csv");
    ok(&l, "export_results", json!({"path": p2.display().to_string(), "channels": ["C1: voltage"]}));
    let t2 = std::fs::read_to_string(&p2).unwrap();
    let h2 = t2.lines().find(|l| l.starts_with("time")).unwrap();
    assert_eq!(h2, "time [s],C1: voltage [V]");

    // errors say what to do
    let e = call(&l, "export_results", json!({"path": dir.join("a.xyz").display().to_string()})).unwrap_err();
    assert!(e.contains("cannot infer export format") && e.contains("csv"), "{e}");
    let e = call(&l, "export_results", json!({"path": path.display().to_string(), "format": "xyz"})).unwrap_err();
    assert!(e.contains("unknown export format 'xyz'"), "{e}");
    let e = call(&l, "export_results", json!({"path": dir.join("no_dir").join("a.csv").display().to_string()}))
        .unwrap_err();
    assert!(e.contains("does not exist"), "{e}");
    let e = call(&l, "export_results", json!({"path": path.display().to_string(), "case": 3})).unwrap_err();
    assert!(e.contains("no results for case 3") && e.contains("available cases: 0"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn get_results_pages_with_offset_and_limit_and_reassembles_the_reply() {
    let l = run_rc();
    ok(&l, "run_study", json!({}));
    let whole = ok(&l, "get_results", json!({"max_channels": 200}));
    assert!(whole.chars().count() > 400, "the summary is too short to page: {whole}");
    assert!(!whole.contains("[... "), "a reply without paging arguments carries no page footer: {whole}");

    // pages of 300 characters, followed through the offset named in the footer
    let mut got = String::new();
    let mut offset = 0usize;
    for _ in 0..200 {
        let page = ok(&l, "get_results", json!({"max_channels": 200, "limit": 300, "offset": offset}));
        match page.rsplit_once("\n[... ") {
            Some((body, foot)) => {
                assert!(foot.contains("get_results again with the same arguments"), "{foot}");
                let next: usize = foot.rsplit_once("offset=").unwrap().1.trim_end_matches(']').parse().unwrap();
                assert_eq!(next, offset + body.chars().count());
                got += body;
                offset = next;
            }
            None => {
                got += page.rsplit_once("\n[end of the reply").map_or(page.as_str(), |(b, _)| b);
                break;
            }
        }
    }
    assert_eq!(got, whole);

    // only a limit: the first page; an offset past the end names the length
    let first = ok(&l, "get_results", json!({"max_channels": 200, "limit": 50}));
    assert!(first.starts_with(&whole.chars().take(50).collect::<String>()) && first.contains("offset=50"), "{first}");
    let e = call(&l, "get_results", json!({"max_channels": 200, "offset": 100000})).unwrap_err();
    assert!(e.contains("past the end of the reply") && e.contains(&whole.chars().count().to_string()), "{e}");
}
