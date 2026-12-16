//! Hash-signed evidence packs (`omp-cli attest`): a named check set ([`checks`]: UL 9540A, IPC-2152, EN 14825,
//! IEEE 1547, and sets registered by extension crates) is run on the results of a model, and the model, results, tool
//! versions and check report are bundled into a folder (or a ZIP) with a SHA-256 manifest and an Ed25519 signature
//! ([`sign`]). A pack documents what was computed and how it can be reproduced; it is not a regulatory certification
//! (see [`DISCLAIMER`]).
//!
//! Pack layout:
//!
//! ```text
//! manifest.json          files with SHA-256 and size, tree hash, check verdicts, signature (Ed25519 over the manifest)
//! model.omp.json         the model that was run
//! results.ompr           model and results (HDF5), when the container could be written
//! results/case_N.json    channels, metrics, curves, spectra of each case (no animation frames)
//! report.json, report.md check report (result per criterion, numbers, assumptions, disclaimer)
//! versions.txt           tool versions
//! checks/<id>/...        files a checker produced (SCOP bins, scorecard, ...)
//! evidence/...           files the user attached (test logs, reports)
//! ```
//!
//! `check` recomputes every hash, rejects files that are missing, changed or not listed, recomputes the tree hash
//! and checks the signature; a key can be pinned (`--public-key`) so that a pack signed by anyone else fails.

pub mod checks;
pub mod sign;
pub mod zip;

pub use crate::hash::{hex, sha256_file, sha256_hex};
pub use sign::{KeyFile, generate_key, load_key, save_key};

use crate::cloud::job::{self, ExecSpec};
use crate::model::Project;
use crate::run::CaseResult;
use checks::{CheckInput, CheckOpts, CheckReport, Status};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

/// Manifest format tag.
pub const FORMAT: &str = "omp-attest-1";

/// Manifest format tag of packs made before the rename (`omp-cli certify`); they are still read and checked.
pub const LEGACY_FORMAT: &str = "omp-certify-1";

/// Statement carried by every report that evaluates results against a criterion (packs, scorecard, report, MCP).
pub const DISCLAIMER: &str = "Verification & validation benchmark report only; not a regulatory certification or substitute for independent physical testing and Professional Engineer (PE) sign-off.";

/// The environment variable that names the signing key file (`OMP_CERTIFY_KEY` is still read when it is not set).
fn key_env() -> Option<std::ffi::OsString> {
    std::env::var_os("OMP_ATTEST_KEY").or_else(|| std::env::var_os("OMP_CERTIFY_KEY"))
}

/// Display text of a stored verdict: the keys `meets` / `outside` / `info` / `n/a` of this version and the `PASS` /
/// `FAIL` / `INFO` of packs of format [`LEGACY_FORMAT`].
pub fn verdict_label(stored: &str) -> String {
    match stored {
        "meets" | "pass" | "PASS" => Status::Meets.label().into(),
        "outside" | "fail" | "FAIL" => Status::Outside.label().into(),
        "info" | "INFO" => Status::Info.label().into(),
        "n/a" | "N/A" => Status::NotApplicable.label().into(),
        o => o.into(),
    }
}

/// One file of a pack.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PackFile {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

/// The signature block of a manifest.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SigBlock {
    pub algorithm: String,
    /// Public key, hex.
    pub public_key: String,
    /// Signature over the manifest without this block, hex.
    pub signature: String,
    #[serde(default)]
    pub label: String,
}

/// Result of one check in the manifest.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckVerdict {
    pub id: String,
    pub standard: String,
    /// `meets`, `outside`, `info` or `n/a` (`pass` / `fail` in packs of format [`LEGACY_FORMAT`]); kept as stored so that
    /// the signed bytes of an older manifest are reproduced exactly.
    pub status: String,
    pub summary: String,
}

/// The stored key of a status (see [`CheckVerdict::status`]).
fn status_key(s: Status) -> &'static str {
    match s {
        Status::Meets => "meets",
        Status::Outside => "outside",
        Status::Info => "info",
        Status::NotApplicable => "n/a",
    }
}

/// `manifest.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub format: String,
    pub pack: String,
    pub created_unix: u64,
    pub created_utc: String,
    pub omp_version: String,
    pub model_name: String,
    pub model_sha256: String,
    pub checks: Vec<CheckVerdict>,
    /// `meets`, `outside` or `info` (no criterion with a limit could be evaluated); `PASS` / `FAIL` / `INFO` in packs of
    /// format [`LEGACY_FORMAT`].
    pub overall: String,
    /// [`DISCLAIMER`] (absent in packs of format [`LEGACY_FORMAT`]).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub disclaimer: String,
    pub files: Vec<PackFile>,
    /// SHA-256 over the sorted lines `path NUL sha256 LF` of `files`.
    pub tree_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<SigBlock>,
    /// Fields this version does not know (a manifest written by another version): kept, serialized back and so covered
    /// by the signature.
    #[serde(flatten)]
    pub extra: std::collections::BTreeMap<String, serde_json::Value>,
}

impl Manifest {
    /// True when a check ended outside its criterion.
    pub fn outside(&self) -> bool {
        matches!(self.overall.as_str(), "outside" | "FAIL")
    }

    /// The bytes the signature covers: the manifest without its signature block.
    pub fn signed_bytes(&self) -> Vec<u8> {
        let mut m = self.clone();
        m.signature = None;
        serde_json::to_vec(&m).unwrap_or_default()
    }
}

/// SHA-256 over the file list (see [`Manifest::tree_sha256`]).
pub fn tree_hash(files: &[PackFile]) -> String {
    let mut v: Vec<&PackFile> = files.iter().collect();
    v.sort_by(|a, b| a.path.cmp(&b.path));
    let mut s = Vec::new();
    for f in v {
        s.extend_from_slice(f.path.as_bytes());
        s.push(0);
        s.extend_from_slice(f.sha256.as_bytes());
        s.push(b'\n');
    }
    sha256_hex(&s)
}

/// `2026-12-07T10:20:30Z` for Unix seconds (proleptic Gregorian, UTC).
pub fn utc_string(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, (rem % 3600) / 60, rem % 60)
}

/// Settings of a pack run.
#[derive(Clone, Default)]
pub struct PackOptions {
    pub name: String,
    /// Check sets (`all` for every one).
    pub checks: Vec<String>,
    pub opts: CheckOpts,
    pub key: Option<KeyFile>,
    pub evidence: Vec<PathBuf>,
    /// Use the results stored with the model instead of running it.
    pub no_run: bool,
    /// Also write `<out>.zip`.
    pub zip: bool,
    /// The pack folder (must not exist yet, or be empty).
    pub out: PathBuf,
}

/// What a pack run made.
#[derive(Clone, Debug)]
pub struct PackSummary {
    pub dir: PathBuf,
    pub zip: Option<PathBuf>,
    pub manifest: Manifest,
    pub reports: Vec<CheckReport>,
}

fn write(dir: &Path, rel: &str, data: &[u8]) -> Result<(), String> {
    let p = dir.join(rel);
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    std::fs::write(&p, data).map_err(|e| format!("{}: {e}", p.display()))
}

fn report_md(m: &Manifest, reports: &[CheckReport]) -> String {
    let mut s = format!(
        "# Evidence pack: {}\n\n> {DISCLAIMER}\n\n- model: {} (SHA-256 {})\n- created: {}\n- OpenMultiPhysics {}\n- overall: **{}**\n\n",
        m.pack,
        m.model_name,
        m.model_sha256,
        m.created_utc,
        m.omp_version,
        verdict_label(&m.overall)
    );
    for r in reports {
        s.push_str(&format!(
            "## {} - {} [{}]\n\n{}\n\n| criterion | result | value | limit | note |\n|---|---|---|---|---|\n",
            r.standard,
            r.title,
            r.status.label(),
            r.summary
        ));
        for i in &r.items {
            let v = i.value.map(|v| format!("{v:.5} {}", i.unit)).unwrap_or_default();
            s.push_str(&format!(
                "| {} | {} | {} | {} | {} |\n",
                i.name.replace('|', "/"),
                i.status.label(),
                v,
                i.limit.replace('|', "/"),
                i.note.replace('|', "/").replace('\n', " ")
            ));
        }
        s.push_str("\nAssumptions:\n\n");
        for a in &r.assumptions {
            s.push_str(&format!("- {a}\n"));
        }
        s.push('\n');
    }
    s.push_str(&format!("---\n\n{DISCLAIMER}\n"));
    s
}

/// Runs the checks and writes the signed pack.
pub fn build_pack(project: &Project, stored: Vec<CaseResult>, po: &PackOptions) -> Result<PackSummary, String> {
    let sets = checks::check_sets();
    let ids: Vec<String> = if po.checks.iter().any(|c| c == "all") {
        sets.iter().map(|c| c.0.clone()).collect()
    } else {
        po.checks.clone()
    };
    if ids.is_empty() {
        return Err("name a check set (omp-cli attest list)".into());
    }
    for id in &ids {
        if !sets.iter().any(|c| &c.0 == id) {
            return Err(format!(
                "unknown check set '{id}' (known: {})",
                sets.iter().map(|c| c.0.as_str()).collect::<Vec<_>>().join(", ")
            ));
        }
    }
    if po.out.exists() && std::fs::read_dir(&po.out).map(|mut d| d.next().is_some()).unwrap_or(true) {
        return Err(format!("{} exists and is not empty: choose another --out", po.out.display()));
    }
    let spec = ExecSpec::active(project);
    let cancel = AtomicBool::new(false);
    let run_all = || job::execute(project, &spec, &cancel, &|_, _| {}, &|_, _| {});
    let results = if po.no_run {
        if stored.is_empty() {
            return Err("--no-run needs a results file (.ompr) with stored results".into());
        }
        stored
    } else {
        run_all()
    };
    if results.iter().all(|r| r.error.is_some()) {
        return Err(format!(
            "the model did not run: {}",
            results.first().and_then(|r| r.error.clone()).unwrap_or_default()
        ));
    }
    // evidence files
    let mut evidence: Vec<(String, String)> = vec![];
    let mut evidence_data: Vec<(String, Vec<u8>)> = vec![];
    for f in &po.evidence {
        let data = std::fs::read(f).map_err(|e| format!("{}: {e}", f.display()))?;
        let name = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "evidence".into());
        evidence.push((name.clone(), sha256_hex(&data)));
        evidence_data.push((name, data));
    }
    let rerun: &(dyn Fn() -> Vec<CaseResult> + Sync) = &run_all;
    let inp = CheckInput {
        project,
        results: &results,
        opts: &po.opts,
        rerun: if po.no_run { None } else { Some(rerun) },
        evidence: &evidence,
    };
    let mut reports = vec![];
    for id in &ids {
        match checks::run_check(id, &inp) {
            Ok(r) => reports.push(r),
            Err(e) if ids.len() > 1 => {
                let c = sets.iter().find(|c| &c.0 == id).unwrap();
                reports.push(CheckReport {
                    id: id.clone(),
                    title: c.2.clone(),
                    standard: c.1.clone(),
                    status: Status::NotApplicable,
                    summary: format!("not evaluated: {e}"),
                    items: vec![],
                    assumptions: vec![],
                    attachments: vec![],
                });
            }
            Err(e) => return Err(e),
        }
    }
    // write the folder
    std::fs::create_dir_all(&po.out).map_err(|e| format!("{}: {e}", po.out.display()))?;
    let dir = &po.out;
    let model_bytes = serde_json::to_vec_pretty(project).map_err(|e| e.to_string())?;
    write(dir, "model.omp.json", &model_bytes)?;
    for r in &results {
        write(
            dir,
            &format!("results/case_{}.json", r.case),
            &serde_json::to_vec_pretty(&crate::cloud::summary::light(r)).map_err(|e| e.to_string())?,
        )?;
    }
    if let Ok(b) = crate::cloud::worker::ompr_bytes(project, &results) {
        write(dir, "results.ompr", &b)?;
    }
    write(dir, "versions.txt", format!("{}\n", crate::versions::lines().join("\n")).as_bytes())?;
    for (n, d) in &evidence_data {
        write(dir, &format!("evidence/{n}"), d)?;
    }
    for r in &reports {
        for (n, d) in &r.attachments {
            write(dir, &format!("checks/{}/{n}", r.id), d)?;
        }
    }
    write(
        dir,
        "report.json",
        &serde_json::to_vec_pretty(&serde_json::json!({ "disclaimer": DISCLAIMER, "checks": reports }))
            .map_err(|e| e.to_string())?,
    )?;
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let overall = status_key(if reports.iter().any(|r| r.status == Status::Outside) {
        Status::Outside
    } else if reports.iter().any(|r| r.status == Status::Meets) {
        Status::Meets
    } else {
        Status::Info
    });
    let name = if po.name.is_empty() {
        po.out.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "pack".into())
    } else {
        po.name.clone()
    };
    let mut m = Manifest {
        format: FORMAT.into(),
        pack: name.clone(),
        created_unix: created,
        created_utc: utc_string(created),
        omp_version: crate::VERSION.into(),
        model_name: project.name.clone(),
        model_sha256: sha256_hex(&model_bytes),
        checks: reports
            .iter()
            .map(|r| CheckVerdict {
                id: r.id.clone(),
                standard: r.standard.clone(),
                status: status_key(r.status).into(),
                summary: r.summary.clone(),
            })
            .collect(),
        overall: overall.into(),
        disclaimer: DISCLAIMER.into(),
        files: vec![],
        tree_sha256: String::new(),
        signature: None,
        extra: Default::default(),
    };
    write(dir, "report.md", report_md(&m, &reports).as_bytes())?;
    for (rel, abs) in zip::list_files(dir)? {
        let data_len = std::fs::metadata(&abs).map(|x| x.len()).unwrap_or(0);
        m.files.push(PackFile { path: rel, sha256: sha256_file(&abs)?, bytes: data_len });
    }
    m.tree_sha256 = tree_hash(&m.files);
    if let Some(k) = &po.key {
        m.signature = Some(SigBlock {
            algorithm: "ed25519".into(),
            public_key: k.public.clone(),
            signature: sign::sign(k, &m.signed_bytes())?,
            label: k.label.clone(),
        });
    }
    write(dir, "manifest.json", &serde_json::to_vec_pretty(&m).map_err(|e| e.to_string())?)?;
    let zip_path = if po.zip {
        let zp = PathBuf::from(format!("{}.zip", dir.display()));
        zip::write_zip(dir, &zp, Some(&name))?;
        Some(zp)
    } else {
        None
    };
    Ok(PackSummary { dir: dir.clone(), zip: zip_path, manifest: m, reports })
}

/// Result of [`verify_pack`].
#[derive(Clone, Debug, Serialize)]
pub struct VerifyReport {
    pub ok: bool,
    pub signed: bool,
    pub signature_valid: Option<bool>,
    pub public_key: Option<String>,
    pub trusted_key: Option<bool>,
    pub files_checked: usize,
    pub overall: String,
    pub problems: Vec<String>,
}

/// Verifies a pack folder or ZIP; `trusted` pins the signer's public key (hex).
pub fn verify_pack(path: &Path, trusted: Option<&str>) -> Result<VerifyReport, String> {
    let tmp = std::env::temp_dir().join(format!("omp-verify-{}-{}", std::process::id(), job::nanos()));
    let dir: PathBuf = if path.is_dir() {
        path.to_path_buf()
    } else {
        std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
        let top = zip::extract_zip(path, &tmp);
        match top {
            Ok(Some(t)) => tmp.join(t),
            Ok(None) => tmp.clone(),
            Err(e) => {
                let _ = std::fs::remove_dir_all(&tmp);
                return Err(e);
            }
        }
    };
    let r = verify_dir(&dir, trusted);
    if !path.is_dir() {
        let _ = std::fs::remove_dir_all(&tmp);
    }
    r
}

fn verify_dir(dir: &Path, trusted: Option<&str>) -> Result<VerifyReport, String> {
    let mpath = dir.join("manifest.json");
    let text = std::fs::read_to_string(&mpath).map_err(|e| format!("{}: {e}", mpath.display()))?;
    let m: Manifest = serde_json::from_str(&text).map_err(|e| format!("manifest.json: {e}"))?;
    let mut problems = vec![];
    if m.format != FORMAT && m.format != LEGACY_FORMAT {
        problems.push(format!("unknown manifest format '{}'", m.format));
    }
    let mut listed = std::collections::BTreeSet::new();
    for f in &m.files {
        if f.path.starts_with('/') || f.path.split('/').any(|s| s == ".." || s.is_empty()) {
            problems.push(format!("unsafe path '{}' in the manifest", f.path));
            continue;
        }
        listed.insert(f.path.clone());
        match sha256_file(&dir.join(&f.path)) {
            Ok(h) if h == f.sha256 => {}
            Ok(_) => problems.push(format!("{} was changed (hash differs)", f.path)),
            Err(_) => problems.push(format!("{} is missing", f.path)),
        }
    }
    for (rel, _) in zip::list_files(dir)? {
        if rel != "manifest.json" && !listed.contains(&rel) {
            problems.push(format!("{rel} is not listed in the manifest"));
        }
    }
    if tree_hash(&m.files) != m.tree_sha256 {
        problems.push("the tree hash does not match the file list".into());
    }
    let (mut sig_valid, mut key_trusted) = (None, None);
    match &m.signature {
        Some(sb) => {
            let ok =
                sb.algorithm == "ed25519" && sign::verify(&sb.public_key, &m.signed_bytes(), &sb.signature).is_ok();
            if !ok {
                problems.push("the signature does not match the manifest".into());
            }
            sig_valid = Some(ok);
            if let Some(t) = trusted {
                let same = sb.public_key.eq_ignore_ascii_case(t.trim());
                if !same {
                    problems.push("the pack is signed by a key other than the trusted one".into());
                }
                key_trusted = Some(same);
            }
        }
        None => {
            if trusted.is_some() {
                problems.push("the pack is not signed, but a trusted key was given".into());
            }
        }
    }
    Ok(VerifyReport {
        ok: problems.is_empty(),
        signed: m.signature.is_some(),
        signature_valid: sig_valid,
        public_key: m.signature.as_ref().map(|s| s.public_key.clone()),
        trusted_key: key_trusted,
        files_checked: m.files.len(),
        overall: m.overall,
        problems,
    })
}

/// Runs the check set(s) `check_set` (comma separated, or `all`) on the model at `model` with default options and writes
/// an unsigned pack (signed when `OMP_ATTEST_KEY` names a key file) next to the model as `<stem>.attest-<check>`;
/// returns the pack folder. Checks that need options (`--set`) fail unless `check_set` names several.
pub fn run_pack(model: &Path, check_set: &str) -> Result<PathBuf, String> {
    let (p, stored) = job::load_arg(&model.to_string_lossy())?;
    let stem = model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into());
    let parent = model
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let tag = check_set.replace([',', ' '], "-");
    let mut out = parent.join(format!("{stem}.attest-{tag}"));
    let mut k = 1;
    while out.exists() {
        k += 1;
        out = parent.join(format!("{stem}.attest-{tag}-{k}"));
    }
    let key = match key_env() {
        Some(f) => Some(load_key(Path::new(&f))?),
        None => None,
    };
    let po = PackOptions {
        name: String::new(),
        checks: check_set.split([',', ' ']).filter(|s| !s.is_empty()).map(str::to_string).collect(),
        opts: CheckOpts::default(),
        key,
        evidence: vec![],
        no_run: !stored.is_empty() && stored.iter().all(|r| r.error.is_none()),
        zip: false,
        out: out.clone(),
    };
    build_pack(&p, stored, &po)?;
    Ok(out)
}

// ---------------------------------------------------------------------------------------------- CLI

pub fn usage() -> &'static str {
    "usage: omp-cli attest list                                     the check sets\n\
     \x20      omp-cli attest keygen [--out omp-attest-key.json] [--label text]   new Ed25519 signing key (keep the file private)\n\
     \x20      omp-cli attest run <model|example|results.ompr> --check <set[,set]|all> [--out <dir>] [--zip]\n\
     \x20                [--key key.json] [--set key=value]... [--opts options.json] [--case N] [--evidence file]...\n\
     \x20                [--name text] [--no-run] [--json]\n\
     \x20      omp-cli attest check <pack dir | pack.zip> [--public-key <hex | key file>] [--json]\n\
     \n\
     run: runs the model (or uses the stored results with --no-run), evaluates the check sets and writes an evidence pack with a\n\
     SHA-256 manifest (signed with --key or OMP_ATTEST_KEY). Exit code 2 when a result is outside its criterion. check: exit code\n\
     2 on any change, missing or extra file, or a signature that does not match (or a signer other than --public-key).\n\
     `omp-cli certify` is a deprecated alias of `attest` (`certify verify` = `attest check`).\n\
     \n\
     Every pack and report states: Verification & validation benchmark report only; not a regulatory certification or substitute\n\
     for independent physical testing and Professional Engineer (PE) sign-off.\n\
     \n\
     options of the check sets (--set key=value):\n\
     \x20 ul9540a:  cell_pattern, initiator, tr_temp_c (200), tr_rate_k_s (10), neighbour_limit_c, enclosure_pattern, enclosure_limit_c, case\n\
     \x20 ipc2152:  width_mm (required), copper_oz (1) | thickness_um, layer (external|internal), dt_max_k (10), ambient_c (25),\n\
     \x20           current_channel | current_a, temp_channel\n\
     \x20 en14825:  pdesignh_kw, t_out_param, cop_channel (required), capacity_channel, tdesignh_c (-10), cd (0), min_scop, bins_file\n\
     \x20           (default: Regulation (EU) No 813/2013 average-climate bins), p_off_w/h_off, p_sb_w/h_sb, p_to_w/h_to, p_ck_w/h_ck\n\
     \x20 ieee1547: envelope (required: JSON file of the ride-through regions you design for), voltage_channel, frequency_channel,\n\
     \x20           power_channel | current_channel | connected_channel, v_base, f_nom_hz (60), trip_frac (0.1), restore_s (1)\n\
     check sets registered by extension crates are listed by `attest list`.\n\
     channels are 'Component|name' as listed by `omp-cli run`."
}

/// Output of [`cli`].
pub struct CliOut {
    pub text: String,
    pub code: i32,
}

/// `omp-cli attest ...` (the deprecated alias `certify` maps `verify` to `check` before calling this).
pub fn cli(args: &[String]) -> Result<CliOut, String> {
    let ok = |t: String| Ok(CliOut { text: t, code: 0 });
    match args.first().map(|s| s.as_str()) {
        None | Some("help") | Some("--help") | Some("-h") => ok(usage().to_string()),
        Some("list") => ok(checks::check_sets().iter().map(|c| format!("{:10} {} - {}\n", c.0, c.1, c.2)).collect()),
        Some("keygen") => {
            let mut out = PathBuf::from("omp-attest-key.json");
            let mut label = String::new();
            let mut i = 1;
            while i < args.len() {
                let v = args.get(i + 1).ok_or_else(|| format!("{} needs a value", args[i]))?;
                match args[i].as_str() {
                    "--out" => out = PathBuf::from(v),
                    "--label" => label = v.clone(),
                    o => return Err(format!("unknown option {o}")),
                }
                i += 2;
            }
            if out.exists() {
                return Err(format!("{} exists: not overwritten", out.display()));
            }
            let k = generate_key(&label);
            save_key(&out, &k)?;
            ok(format!("wrote {} (secret key, keep it private)\npublic key: {}\n", out.display(), k.public))
        }
        Some("check") => {
            let target =
                args.get(1).ok_or("usage: omp-cli attest check <pack dir | pack.zip> [--public-key hex|file]")?;
            let mut trusted: Option<String> = None;
            let mut json = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--json" => {
                        json = true;
                        i += 1;
                    }
                    "--public-key" => {
                        let v = args.get(i + 1).ok_or("--public-key needs a value")?;
                        trusted = Some(if Path::new(v).is_file() { load_key(Path::new(v))?.public } else { v.clone() });
                        i += 2;
                    }
                    o => return Err(format!("unknown option {o}")),
                }
            }
            let r = verify_pack(Path::new(target), trusted.as_deref())?;
            let text = if json {
                serde_json::to_string_pretty(&r).unwrap_or_default() + "\n"
            } else {
                let mut s = format!(
                    "{}: {} file(s) checked, overall verdict {}\n",
                    if r.ok { "VERIFIED" } else { "FAILED" },
                    r.files_checked,
                    verdict_label(&r.overall)
                );
                s.push_str(&match (&r.public_key, r.signature_valid) {
                    (Some(k), Some(true)) => format!(
                        "signature valid, public key {k}{}\n",
                        match r.trusted_key {
                            Some(true) => " (trusted)",
                            Some(false) => " (NOT the trusted key)",
                            None => "",
                        }
                    ),
                    (Some(k), _) => format!("signature INVALID, public key {k}\n"),
                    _ => "not signed (hashes only)\n".to_string(),
                });
                for p in &r.problems {
                    s.push_str(&format!("  problem: {p}\n"));
                }
                s.push_str(&format!("{DISCLAIMER}\n"));
                s
            };
            Ok(CliOut { text, code: if r.ok { 0 } else { 2 } })
        }
        Some("run") => {
            let target = args.get(1).ok_or("usage: omp-cli attest run <model> --check <set[,set]|all> [options]")?;
            let mut po = PackOptions::default();
            let mut out: Option<PathBuf> = None;
            let mut json = false;
            let mut i = 2;
            while i < args.len() {
                let flag = args[i].as_str();
                if matches!(flag, "--zip" | "--no-run" | "--json") {
                    match flag {
                        "--zip" => po.zip = true,
                        "--no-run" => po.no_run = true,
                        _ => json = true,
                    }
                    i += 1;
                    continue;
                }
                let v = args.get(i + 1).ok_or_else(|| format!("{flag} needs a value"))?.clone();
                match flag {
                    "--check" => {
                        po.checks = v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
                    }
                    "--out" => out = Some(PathBuf::from(&v)),
                    "--name" => po.name = v,
                    "--key" => po.key = Some(load_key(Path::new(&v))?),
                    "--case" => {
                        po.opts.0.insert("case".into(), v);
                    }
                    "--evidence" => po.evidence.push(PathBuf::from(&v)),
                    "--opts" => {
                        let j: serde_json::Value =
                            serde_json::from_str(&std::fs::read_to_string(&v).map_err(|e| format!("{v}: {e}"))?)
                                .map_err(|e| format!("{v}: {e}"))?;
                        po.opts.0.extend(CheckOpts::from_json(&j)?.0);
                    }
                    "--set" => {
                        let (k, val) = v.split_once('=').ok_or("--set needs key=value")?;
                        po.opts.0.insert(k.trim().to_string(), val.trim().to_string());
                    }
                    o => return Err(format!("unknown option {o}\n{}", usage())),
                }
                i += 2;
            }
            if po.key.is_none()
                && let Some(f) = key_env()
            {
                po.key = Some(load_key(Path::new(&f))?);
            }
            let (project, stored) = job::load_arg(target)?;
            po.out = out.unwrap_or_else(|| {
                PathBuf::from(format!(
                    "{}.attest",
                    project.name.replace(|c: char| !c.is_alphanumeric() && c != '-' && c != '_', "_")
                ))
            });
            let s = build_pack(&project, stored, &po)?;
            let code = if s.manifest.outside() { 2 } else { 0 };
            if json {
                return Ok(CliOut { text: serde_json::to_string_pretty(&s.manifest).unwrap_or_default() + "\n", code });
            }
            let mut t = format!(
                "pack: {}{}\noverall: {}  ({})\n",
                s.dir.display(),
                s.zip.as_ref().map(|z| format!(" and {}", z.display())).unwrap_or_default(),
                verdict_label(&s.manifest.overall),
                if s.manifest.signature.is_some() { "signed" } else { "unsigned: pass --key to sign" }
            );
            for r in &s.reports {
                t.push_str(&format!("\n[{}] {} - {}\n  {}\n", r.status.label(), r.standard, r.title, r.summary));
                for it in &r.items {
                    t.push_str(&format!(
                        "  {:17} {}{}{}\n",
                        it.status.label(),
                        it.name,
                        it.value.map(|v| format!(" = {v:.5} {}", it.unit)).unwrap_or_default(),
                        if it.note.is_empty() { String::new() } else { format!("  ({})", it.note) }
                    ));
                }
            }
            t.push_str(&format!("\n{DISCLAIMER}\n"));
            Ok(CliOut { text: t, code })
        }
        Some(o) => Err(format!("unknown attest command '{o}'\n{}", usage())),
    }
}
