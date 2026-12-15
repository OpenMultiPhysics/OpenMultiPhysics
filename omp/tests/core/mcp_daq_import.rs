//! `import_daq` through the tool layer: a measurement CSV is read, its channels are listed with unit, sample count, time
//! span and the statistics that an agent uses to pick the channel names for `calibrate_model`.
//!
//! The file holds a first-order step response sampled every 10 ms for 1 s,
//! Vout(t) = 5 (1 - exp(-t / tau)) with tau = 0.1 s, and a constant current of 2 A. The statistics follow in closed form:
//! the minimum is Vout(0) = 0, the maximum Vout(1 s) = 5 (1 - e^-10), and the mean of the 101 samples is
//! 5 - 5 (1 - r^101) / (101 (1 - r)) with r = exp(-0.01 / tau). The constant channel has min = max = mean = 2.
//! The text prints 7 significant digits, so the comparisons use 1e-6 relative.

use omp::mcp::tools::{Local, call_tool};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn call(l: &Local, tool: &str, args: Value) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn ok(l: &Local, tool: &str, args: Value) -> String {
    call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
}

fn num(s: &str) -> f64 {
    s.trim().parse().unwrap_or_else(|_| panic!("not a number: '{s}'"))
}

/// (min, max, mean) of the line "  <file>/<channel>: min / max / mean" of the statistics block.
fn stats(text: &str, channel: &str) -> (f64, f64, f64) {
    let key = format!("/{channel}: ");
    let line = text
        .lines()
        .skip_while(|l| !l.starts_with("channel statistics"))
        .find(|l| l.contains(&key))
        .unwrap_or_else(|| panic!("no statistics for '{channel}' in:\n{text}"));
    let v: Vec<f64> = line.split_once(&key).unwrap().1.split(" / ").map(num).collect();
    (v[0], v[1], v[2])
}

#[test]
fn csv_channels_are_listed_with_span_and_statistics() {
    let dir = std::env::temp_dir().join(format!("omp_mcp_daq_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (tau, dt, n) = (0.1f64, 0.01f64, 101usize);
    let mut csv = String::from("time [s],Vout [V],I [A]\n");
    for k in 0..n {
        let t = k as f64 * dt;
        csv += &format!("{t},{},2.0\n", 5.0 * (1.0 - (-t / tau).exp()));
    }
    let path = dir.join("meas.csv");
    std::fs::write(&path, csv).unwrap();

    let l = Local::new();
    let t = ok(&l, "import_daq", json!({"path": path.display().to_string()}));
    assert!(t.starts_with("CSV file 'meas.csv': 1 group(s)"), "{t}");
    // every column is a channel with the unit of its header, 101 samples and the span 0 .. 1 s
    for ch in ["Vout [V]", "I [A]", "time [s]"] {
        assert!(t.contains(&format!("meas.csv/{ch}: 101 samples, 0.000000e0 .. 1.000000e0 s")), "{ch}\n{t}");
    }

    let r = (-dt / tau).exp();
    let mean = 5.0 - 5.0 * (1.0 - r.powi(n as i32)) / (n as f64 * (1.0 - r));
    let (mn, mx, me) = stats(&t, "Vout [V]");
    assert!(mn.abs() < 1e-12, "min {mn}");
    assert!((mx - 5.0 * (1.0 - (-1.0 / tau).exp())).abs() < 1e-6 * 5.0, "max {mx}");
    assert!((me - mean).abs() < 1e-6 * 5.0, "mean {me} vs {mean}");
    let (mn, mx, me) = stats(&t, "I [A]");
    assert_eq!((mn, mx, me), (2.0, 2.0, 2.0));
    let (mn, mx, me) = stats(&t, "time [s]");
    assert!(mn == 0.0 && (mx - 1.0).abs() < 1e-12 && (me - 0.5).abs() < 1e-12, "{mn} {mx} {me}");

    // bad files say what is wrong
    std::fs::write(dir.join("empty.csv"), "a,b\n").unwrap();
    let e = call(&l, "import_daq", json!({"path": dir.join("empty.csv").display().to_string()})).unwrap_err();
    assert!(e.contains("no numeric data rows"), "{e}");
    std::fs::write(dir.join("junk.dat"), "not a measurement file").unwrap();
    let e = call(&l, "import_daq", json!({"path": dir.join("junk.dat").display().to_string()})).unwrap_err();
    assert!(e.contains("no numeric data rows"), "{e}");
    let e = call(&l, "import_daq", json!({"path": dir.join("absent.csv").display().to_string()})).unwrap_err();
    assert!(e.contains("cannot read") && e.contains("absent.csv"), "{e}");
    let e = call(&l, "import_daq", json!({})).unwrap_err();
    assert!(e.contains("missing required argument 'path'"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}
