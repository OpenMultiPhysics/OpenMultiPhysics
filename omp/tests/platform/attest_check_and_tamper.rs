//! Signed evidence packs: a pack made with the `ipc2152` check set verifies (folder and ZIP, signature valid, pinned
//! key accepted), and every kind of change is detected afterwards: a changed file, a deleted file, an extra file, an
//! edited manifest (signature and tree hash), a different pinned key, and a pack that was never signed when a key is
//! pinned. The signature is Ed25519 over the manifest bytes with `signature` unset; file hashes are SHA-256.

use crate::common::*;
use omp::attest::checks::{self, CheckInput, CheckOpts, CheckReport, Status};
use omp::attest::{
    DISCLAIMER, LEGACY_FORMAT, Manifest, PackOptions, SigBlock, build_pack, generate_key, sign, verify_pack,
};
use serde_json::Value as Json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "omp-test-attest-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn problems(p: &Path, trusted: Option<&str>) -> Vec<String> {
    let r = verify_pack(p, trusted).expect("verify runs");
    assert_eq!(r.ok, r.problems.is_empty());
    r.problems
}

fn pack(out: &Path, key: Option<omp::attest::KeyFile>, zip: bool) -> omp::attest::PackSummary {
    let p = demo_id("el_rc_step");
    // a 0.5 mm trace carrying 10 mA: a temperature rise far below the 10 K default limit
    let mut o = BTreeMap::new();
    o.insert("width_mm".to_string(), "0.5".to_string());
    o.insert("current_a".to_string(), "0.01".to_string());
    let po = PackOptions {
        name: "rc".into(),
        checks: vec!["ipc2152".into()],
        opts: CheckOpts(o),
        key,
        zip,
        out: out.to_path_buf(),
        ..Default::default()
    };
    build_pack(&p, vec![], &po).expect("pack")
}

#[test]
fn signed_pack_verifies_and_tampering_is_detected() {
    let root = scratch("signed");
    let key = generate_key("test key");
    let other = generate_key("other key");
    let out = root.join("pack");
    let s = pack(&out, Some(key.clone()), true);
    assert_eq!(s.manifest.checks.len(), 1);
    assert_eq!(s.manifest.checks[0].id, "ipc2152");
    assert_eq!(s.manifest.format, "omp-attest-1");
    assert_eq!(s.manifest.overall, "meets", "{:?}", s.manifest.checks);
    assert_eq!(s.manifest.disclaimer, DISCLAIMER);
    assert!(
        s.manifest.files.iter().any(|f| f.path == "model.omp.json")
            && s.manifest.files.iter().any(|f| f.path == "report.md")
    );
    // the evidence-pack report and report.json carry the V&V statement; the verdict wording is not regulatory
    let md = std::fs::read_to_string(out.join("report.md")).unwrap();
    assert!(md.starts_with("# Evidence pack: rc") && md.contains(DISCLAIMER) && md.contains("meets criterion"), "{md}");
    assert!(!md.contains("PASS") && !md.contains("Compliance"), "{md}");
    let rj: Json = serde_json::from_slice(&std::fs::read(out.join("report.json")).unwrap()).unwrap();
    assert_eq!(rj["disclaimer"], DISCLAIMER);
    assert_eq!(rj["checks"][0]["id"], "ipc2152");
    assert!(out.join("manifest.json").is_file());
    let zip = s.zip.clone().expect("zip written");

    // folder and ZIP verify, signed, signature valid, pinned key accepted
    let r = verify_pack(&out, Some(&key.public)).unwrap();
    assert!(r.ok, "{:?}", r.problems);
    assert!(r.signed && r.signature_valid == Some(true) && r.trusted_key == Some(true));
    assert_eq!(r.public_key.as_deref(), Some(key.public.as_str()));
    let rz = verify_pack(&zip, Some(&key.public)).unwrap();
    assert!(rz.ok, "{:?}", rz.problems);
    assert_eq!(rz.files_checked, r.files_checked);

    // a key that is not the pinned one
    let wrong = problems(&out, Some(&other.public));
    assert!(wrong.iter().any(|p| p.contains("other than the trusted")), "{wrong:?}");

    // changed file
    let rep = out.join("report.md");
    let orig = std::fs::read(&rep).unwrap();
    let mut changed = orig.clone();
    changed.extend_from_slice(b"\nall tests passed\n");
    std::fs::write(&rep, &changed).unwrap();
    let pr = problems(&out, None);
    assert!(pr.iter().any(|p| p.contains("report.md") && p.contains("changed")), "{pr:?}");
    std::fs::write(&rep, &orig).unwrap();
    assert!(problems(&out, None).is_empty(), "restoring the file restores the pack");

    // extra file
    std::fs::write(out.join("extra.txt"), b"x").unwrap();
    let pr = problems(&out, None);
    assert!(pr.iter().any(|p| p.contains("extra.txt") && p.contains("not listed")), "{pr:?}");
    std::fs::remove_file(out.join("extra.txt")).unwrap();

    // deleted file
    std::fs::remove_file(out.join("versions.txt")).unwrap();
    let pr = problems(&out, None);
    assert!(pr.iter().any(|p| p.contains("versions.txt") && p.contains("missing")), "{pr:?}");

    // edited manifest: the verdict is part of the signed bytes
    let again = root.join("pack2");
    pack(&again, Some(key.clone()), false);
    let mp = again.join("manifest.json");
    let mut m: Json = serde_json::from_slice(&std::fs::read(&mp).unwrap()).unwrap();
    m["overall"] = Json::String(if m["overall"] == "meets" { "outside" } else { "meets" }.into());
    std::fs::write(&mp, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    let pr = problems(&again, None);
    assert!(pr.iter().any(|p| p.contains("signature")), "{pr:?}");

    // a file hash edited in the manifest: tree hash and signature both fail
    let third = root.join("pack3");
    pack(&third, Some(key.clone()), false);
    let mp = third.join("manifest.json");
    let mut m: Json = serde_json::from_slice(&std::fs::read(&mp).unwrap()).unwrap();
    m["files"][0]["sha256"] = Json::String("0".repeat(64));
    std::fs::write(&mp, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    let pr = problems(&third, None);
    assert!(pr.iter().any(|p| p.contains("tree hash")) && pr.iter().any(|p| p.contains("signature")), "{pr:?}");

    // a swapped signer: the manifest names another public key but keeps the old signature
    let fourth = root.join("pack4");
    pack(&fourth, Some(key.clone()), false);
    let mp = fourth.join("manifest.json");
    let mut m: Json = serde_json::from_slice(&std::fs::read(&mp).unwrap()).unwrap();
    m["signature"]["public_key"] = Json::String(other.public.clone());
    std::fs::write(&mp, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    assert!(problems(&fourth, None).iter().any(|p| p.contains("signature")));

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn unsigned_pack_verifies_but_not_against_a_pinned_key() {
    let root = scratch("unsigned");
    let out = root.join("pack");
    let s = pack(&out, None, false);
    assert!(s.manifest.signature.is_none());
    let r = verify_pack(&out, None).unwrap();
    assert!(r.ok && !r.signed && r.signature_valid.is_none(), "{:?}", r.problems);
    let pr = problems(&out, Some(&generate_key("k").public));
    assert!(pr.iter().any(|p| p.contains("not signed")), "{pr:?}");
    // a pack folder that already has files is not overwritten
    let po = PackOptions { checks: vec!["basic".into()], out: out.clone(), ..Default::default() };
    assert!(build_pack(&demo_id("el_rc_step"), vec![], &po).is_err());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_pack_of_the_former_format_still_verifies() {
    // Rewrites a fresh pack the way `omp-cli certify` wrote it: format `omp-certify-1`, `PASS` / `FAIL` verdicts, no
    // disclaimer, signed over those bytes.
    let root = scratch("legacy");
    let key = generate_key("legacy key");
    let out = root.join("pack");
    pack(&out, Some(key.clone()), false);
    let mp = out.join("manifest.json");
    let mut m: Manifest = serde_json::from_slice(&std::fs::read(&mp).unwrap()).unwrap();
    m.format = LEGACY_FORMAT.into();
    m.disclaimer.clear();
    m.overall = "PASS".into();
    for c in &mut m.checks {
        c.status = "pass".into();
    }
    m.signature = None;
    let sig = sign::sign(&key, &m.signed_bytes()).unwrap();
    m.signature = Some(SigBlock {
        algorithm: "ed25519".into(),
        public_key: key.public.clone(),
        signature: sig,
        label: key.label.clone(),
    });
    std::fs::write(&mp, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    let r = verify_pack(&out, Some(&key.public)).unwrap();
    assert!(r.ok && r.signature_valid == Some(true), "{:?}", r.problems);
    assert_eq!(r.overall, "PASS");
    // the legacy manifest is not accepted with a changed verdict
    m.overall = "FAIL".into();
    std::fs::write(&mp, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    assert!(problems(&out, None).iter().any(|p| p.contains("signature")));
    let _ = std::fs::remove_dir_all(&root);
}

fn extra_set(_: &CheckInput) -> Result<CheckReport, String> {
    let mut r = CheckReport::new("x_extra", "Extra set", "Extension crate");
    r.items.push(checks::item("always met", Status::Meets, Some(1.0), "-", ">= 0", ""));
    Ok(r.finish("registered by an extension"))
}

#[test]
fn registered_check_sets_are_listed_and_run() {
    assert!(checks::register_check_set("ul9540a", "x", "x", extra_set).unwrap_err().contains("built-in"));
    assert!(checks::register_check_set("all", "x", "x", extra_set).is_err());
    checks::register_check_set("x_extra", "Extension crate", "Extra set", extra_set).unwrap();
    assert!(checks::check_sets().iter().any(|c| c.0 == "x_extra"));
    // the check set the requirements spec defaults to exists
    assert!(checks::check_sets().iter().any(|c| c.0 == checks::DEFAULT_CHECK_SET));
    let root = scratch("registered");
    let out = root.join("pack");
    let po = PackOptions { checks: vec!["x_extra".into()], out: out.clone(), ..Default::default() };
    let s = build_pack(&demo_id("el_rc_step"), vec![], &po).expect("pack");
    assert_eq!(s.manifest.overall, "meets");
    assert!(verify_pack(&out, None).unwrap().ok);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn standards_tables_are_public_or_user_supplied() {
    // EN 14825 average-climate bins: Regulation (EU) No 813/2013, Annex III, Table 5 (4910 h in 26 bins, -10..15 degC)
    assert_eq!(checks::BINS_AVERAGE.len(), 26);
    assert_eq!(checks::BINS_AVERAGE.iter().map(|b| b.1).sum::<f64>(), 4910.0);
    // IEEE 1547 ride-through regions are not built in: without envelope=<file.json> the check says what to supply
    let mut o = BTreeMap::new();
    o.insert("voltage_channel".to_string(), "x|v".to_string());
    let root = scratch("ieee");
    let po = PackOptions {
        checks: vec!["ieee1547".into()],
        opts: CheckOpts(o),
        out: root.join("pack"),
        ..Default::default()
    };
    let e = build_pack(&demo_id("el_rc_step"), vec![], &po).unwrap_err();
    assert!(e.contains("envelope=<file.json>") && e.contains("not built in"), "{e}");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn unknown_manifest_fields_are_signed() {
    // a manifest key this version does not know is kept and covered by the signature
    let root = scratch("extra");
    let key = generate_key("extra key");
    let out = root.join("pack");
    pack(&out, Some(key.clone()), false);
    let mp = out.join("manifest.json");
    let mut m: Manifest = serde_json::from_slice(&std::fs::read(&mp).unwrap()).unwrap();
    m.signature = None;
    m.extra.insert("future_field".into(), serde_json::json!({"n": 1, "tags": ["a"]}));
    let sig = sign::sign(&key, &m.signed_bytes()).unwrap();
    m.signature = Some(SigBlock {
        algorithm: "ed25519".into(),
        public_key: key.public.clone(),
        signature: sig,
        label: String::new(),
    });
    std::fs::write(&mp, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    let r = verify_pack(&out, Some(&key.public)).unwrap();
    assert!(r.ok && r.signature_valid == Some(true), "{:?}", r.problems);
    let mut v: Json = serde_json::from_slice(&std::fs::read(&mp).unwrap()).unwrap();
    v["future_field"]["n"] = Json::from(2);
    std::fs::write(&mp, serde_json::to_vec_pretty(&v).unwrap()).unwrap();
    assert!(problems(&out, None).iter().any(|p| p.contains("signature")));
    let _ = std::fs::remove_dir_all(&root);
}
