//! Files that cannot be read as written give a clear message and never a panic.
//!
//! Two failure families are checked.
//!
//! 1. A model written by a newer release (format number above the one this build writes, plus
//!    fields this build does not know). It must open; migration must say, naming both format
//!    numbers, that features may be lost on saving; the format number must not be silently rewritten
//!    (the user would then save a file that claims a format it was not checked against); the model
//!    must still run, since the content of the fixture is the current RC step.
//! 2. A results file (`.ompr`, HDF5) cut off at various lengths, as left by a full disk or an
//!    interrupted copy. Loading must return an error, never panic, and the message must say what is
//!    wrong with the file: it names the file as truncated / empty / not HDF5, it does not show a raw
//!    JSON parse error from the fallback reader, and it does not claim the signature is missing when
//!    the first eight bytes are the HDF5 signature.
//!
//! Reference: the criterion itself. The expected message classes are the ones the reader already
//! produces for cuts of 96 bytes and more ("truncated HDF5 file"). The shorter cuts are listed
//! together in one assertion so that the failure message shows all of them.

use crate::common::*;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

const RC_FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/core/fixtures/format3_rc_step.json");

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        let d = std::env::temp_dir().join(format!("omp_trunc_{}_{}", tag, std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn model_from_a_newer_format_opens_and_warns() {
    let text = std::fs::read_to_string(RC_FIXTURE).unwrap();
    let future = FORMAT_PLUS_ONE;
    let edited =
        text.replacen("\"format\":3", &format!("\"format\":{future},\"future_field\":{{\"x\":1,\"y\":[1,2,3]}}"), 1);
    assert_ne!(edited, text, "the fixture has no \"format\":3 to replace");
    let dir = Dir::new("future");
    let path = dir.0.join("future.json");
    std::fs::write(&path, edited).unwrap();

    let opened = catch_unwind(AssertUnwindSafe(|| omp::run::load_file(&path)));
    let (mut p, results) = opened
        .expect("reading a newer-format model panicked")
        .expect("a newer-format model with unknown fields must still open");
    assert!(results.is_empty());
    assert_eq!(p.format, future, "the format number was changed on reading");
    let log = catch_unwind(AssertUnwindSafe(|| omp::migrate::migrate(&mut p)))
        .expect("migrating a newer-format model panicked");
    let warn = log
        .iter()
        .find(|l| l.contains("newer"))
        .unwrap_or_else(|| panic!("no warning about the newer format in the migration log: {log:?}"));
    assert!(
        warn.contains(&format!("v{future}")) && warn.contains(&format!("v{}", omp::model::FORMAT)),
        "the warning must name both format numbers: {warn}"
    );
    assert_eq!(p.format, future, "migration relabeled a newer-format model as format {}: {}", p.format, warn);
    // the content is the RC step: it still runs and gives the closed-form result
    let r = run(&p, 0);
    let t = *r.time.last().unwrap();
    close(last(&r, "C1", "voltage"), 5.0 * (1.0 - (-t / 1e-3).exp()), 1e-3, "v_C of the newer-format RC step");
}

/// One format number above the current one.
const FORMAT_PLUS_ONE: u32 = omp::model::FORMAT + 1;

fn load_error(path: &std::path::Path) -> Result<String, String> {
    match catch_unwind(AssertUnwindSafe(|| omp::run::load_file_full(path))) {
        Err(_) => Err("PANIC".into()),
        Ok(Ok(_)) => Ok("loaded without error".into()),
        Ok(Err(e)) => Ok(e),
    }
}

#[test]
fn truncated_results_file_gives_a_clear_error() {
    let p = demo_id("el_rc_step");
    let r = run(&p, 0);
    let dir = Dir::new("cut");
    let full = dir.0.join("full.ompr");
    omp::run::save_file(&full, &p, Some(std::slice::from_ref(&r))).unwrap();
    let bytes = std::fs::read(&full).unwrap();
    assert!(
        bytes.len() > 1000 && bytes.starts_with(b"\x89HDF\r\n\x1a\n"),
        "the saved file is not an HDF5 file of useful size ({} bytes)",
        bytes.len()
    );
    // the untouched file loads
    assert_eq!(load_error(&full).unwrap(), "loaded without error");

    let cuts = [0usize, 1, 4, 8, 50, 95, 96, 200, bytes.len() / 4, bytes.len() / 2, bytes.len() - 1];
    let mut problems = Vec::new();
    for &n in &cuts {
        let cut = dir.0.join(format!("cut_{n}.ompr"));
        std::fs::write(&cut, &bytes[..n]).unwrap();
        let msg = match load_error(&cut) {
            Err(_) => {
                problems.push(format!("{n} bytes: panic"));
                continue;
            }
            Ok(m) => m,
        };
        if msg == "loaded without error" {
            problems.push(format!("{n} bytes: loaded without error"));
            continue;
        }
        let low = msg.to_lowercase();
        let names_problem = low.contains("truncated")
            || low.contains("empty")
            || low.contains("not a valid hdf5")
            || low.contains("corrupt");
        let raw_parse_error = low.contains("expected value") || low.contains("eof while parsing");
        let false_signature_claim = n >= 8 && low.contains("missing signature");
        if !names_problem || raw_parse_error || false_signature_claim {
            problems.push(format!(
                "{n} bytes: {msg:?}{}{}",
                if raw_parse_error { " (raw JSON parse error of the fallback reader)" } else { "" },
                if false_signature_claim { " (the HDF5 signature is present)" } else { "" }
            ));
        }
    }
    assert!(
        problems.is_empty(),
        "unclear or wrong messages for cut files ({} of {} cuts):\n  {}",
        problems.len(),
        cuts.len(),
        problems.join("\n  ")
    );
}
