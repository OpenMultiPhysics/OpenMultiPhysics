//! `omp-pkg`: a package registry client for versioned, calibrated subassemblies, devices, materials, assemblies and
//! models. A package is a folder with `omp-pkg.json` (name, semantic version, kind, dependencies, SHA-256 of every
//! file) and its files. Registries are a local folder, a Git repository or an OCI registry ([`registry`]); installed
//! packages live under `<config>/pkg/installed/<name>/<version>/` and feed the subassembly library and the material
//! libraries ([`installed_subassemblies`], [`import_into_project`]).
//!
//! Versions are immutable once published. Installing resolves dependency ranges (`^1.2`, `>=2, <3`, `*`) to the
//! highest version that satisfies every requirement, verifies every file against its hash, and records what it did
//! in `<config>/pkg/installed.json`.

pub mod registry;

use crate::hash::{sha256_file, sha256_hex};
use crate::model::Project;
use registry::Registry;
use semver::{Version, VersionReq};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub fn manifest_file() -> &'static str {
    "omp-pkg.json"
}

/// Kinds of package.
pub const KINDS: &[&str] = &["subassembly", "device", "material", "assembly", "model"];

/// A file of a package.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PkgFile {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

/// `omp-pkg.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PkgManifest {
    /// `name` or `vendor/name`: lower case letters, digits, `.`, `_`, `-`.
    pub name: String,
    /// Semantic version.
    pub version: String,
    /// One of [`KINDS`].
    pub kind: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub license: String,
    #[serde(default)]
    pub authors: Vec<String>,
    /// Dependencies: package name -> version requirement.
    #[serde(default)]
    pub deps: BTreeMap<String, String>,
    /// Model format ([`crate::model::FORMAT`]) the files were written with.
    #[serde(default)]
    pub omp_format: u32,
    /// The files (filled in by publish).
    #[serde(default)]
    pub files: Vec<PkgFile>,
    /// SHA-256 over the sorted lines `path NUL sha256 LF` of `files` (filled in by publish).
    #[serde(default)]
    pub sha256: String,
}

/// Name rule of packages.
pub fn check_name(name: &str) -> Result<(), String> {
    let seg_ok = |s: &str| {
        !s.is_empty()
            && s.len() <= 64
            && s.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-'))
            && !s.starts_with(['.', '-'])
    };
    let parts: Vec<&str> = name.split('/').collect();
    if parts.len() > 2 || !parts.iter().all(|p| seg_ok(p)) {
        return Err(format!(
            "bad package name '{name}': use `name` or `vendor/name` with lower case letters, digits, '.', '_' and '-'"
        ));
    }
    Ok(())
}

/// Hash of a file list.
pub fn files_hash(files: &[PkgFile]) -> String {
    let mut v: Vec<&PkgFile> = files.iter().collect();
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

fn list_files(dir: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    Ok(crate::attest::zip::list_files(dir)?
        .into_iter()
        .filter(|(rel, _)| rel != manifest_file() && !rel.starts_with(".git/") && !rel.ends_with(".DS_Store"))
        .collect())
}

impl PkgManifest {
    /// Checks names, version, kind and requirements.
    pub fn check(&self) -> Result<(), String> {
        check_name(&self.name)?;
        Version::parse(&self.version).map_err(|e| format!("version '{}': {e}", self.version))?;
        if !KINDS.contains(&self.kind.as_str()) {
            return Err(format!("unknown kind '{}' (known: {})", self.kind, KINDS.join(", ")));
        }
        for (n, r) in &self.deps {
            check_name(n)?;
            VersionReq::parse(r).map_err(|e| format!("dependency {n}: requirement '{r}': {e}"))?;
        }
        Ok(())
    }
}

/// Reads the manifest of a package folder and fills in its files and hashes from the folder.
pub fn finalize_manifest(dir: &Path) -> Result<PkgManifest, String> {
    let p = dir.join(manifest_file());
    let mut m: PkgManifest =
        serde_json::from_str(&std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?)
            .map_err(|e| format!("{}: {e}", p.display()))?;
    m.check()?;
    m.files.clear();
    for (rel, abs) in list_files(dir)? {
        let bytes = std::fs::metadata(&abs).map(|x| x.len()).unwrap_or(0);
        m.files.push(PkgFile { path: rel, sha256: sha256_file(&abs)?, bytes });
    }
    if m.files.is_empty() {
        return Err(format!("{} has no files besides {}", dir.display(), manifest_file()));
    }
    if m.omp_format == 0 {
        m.omp_format = crate::model::FORMAT;
    }
    m.sha256 = files_hash(&m.files);
    Ok(m)
}

/// Verifies the files of an unpacked package against its manifest.
pub fn verify_dir(dir: &Path, m: &PkgManifest) -> Result<(), String> {
    if files_hash(&m.files) != m.sha256 {
        return Err(format!("{} {}: the manifest's file hash does not match its file list", m.name, m.version));
    }
    for f in &m.files {
        if f.path.starts_with('/') || f.path.split('/').any(|s| s == ".." || s.is_empty()) {
            return Err(format!("unsafe file name '{}'", f.path));
        }
        let h = sha256_file(&dir.join(&f.path)).map_err(|e| format!("{} {}: {e}", m.name, m.version))?;
        if h != f.sha256 {
            return Err(format!(
                "{} {}: {} does not match its SHA-256 (corrupt or tampered)",
                m.name, m.version, f.path
            ));
        }
    }
    Ok(())
}

/// Publishes the package folder `src` to `reg`.
pub fn publish(src: &Path, reg: &dyn Registry) -> Result<PkgManifest, String> {
    let m = finalize_manifest(src)?;
    reg.publish(src, &m)?;
    Ok(m)
}

// ---------------------------------------------------------------------------------------------- registries

/// Registry specs from `OMP_PKG_REGISTRIES` (separated by `;`), else `<config>/pkg/registries.txt` (one per line,
/// `#` comments), else the local registry folder `<config>/pkg/registry`.
pub fn registry_specs() -> Vec<String> {
    if let Ok(s) = std::env::var("OMP_PKG_REGISTRIES") {
        let v: Vec<String> = s.split(';').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
        if !v.is_empty() {
            return v;
        }
    }
    if let Ok(t) = std::fs::read_to_string(pkg_dir().join("registries.txt")) {
        let v: Vec<String> =
            t.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
        if !v.is_empty() {
            return v;
        }
    }
    vec![format!("dir:{}", pkg_dir().join("registry").display())]
}

fn open_all(specs: &[String]) -> Result<Vec<Box<dyn Registry>>, String> {
    let specs: Vec<String> = if specs.is_empty() { registry_specs() } else { specs.to_vec() };
    specs.iter().map(|s| registry::open(s)).collect()
}

thread_local! {
    static PKG_DIR_OVERRIDE: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

/// Restores the package client's data folder of the current thread when dropped ([`override_pkg_dir`]).
pub struct PkgDirGuard(Option<PathBuf>);

impl Drop for PkgDirGuard {
    fn drop(&mut self) {
        PKG_DIR_OVERRIDE.with(|o| *o.borrow_mut() = self.0.take());
    }
}

/// Uses `dir` as the package client's data folder ([`pkg_dir`]) on the current thread until the guard is dropped,
/// instead of `<config>/pkg`. Other threads are not affected, so tests can install packages into a scratch folder
/// without setting `OMP_CONFIG_DIR` for the whole process. Pass the registries explicitly ([`install`]) or through
/// `<dir>/registries.txt`; `OMP_PKG_REGISTRIES` is a process-wide variable.
pub fn override_pkg_dir(dir: PathBuf) -> PkgDirGuard {
    PkgDirGuard(PKG_DIR_OVERRIDE.with(|o| o.borrow_mut().replace(dir)))
}

/// The folder of the package client's data (registries file, local registry, installed packages).
pub fn pkg_dir() -> PathBuf {
    if let Some(d) = PKG_DIR_OVERRIDE.with(|o| o.borrow().clone()) {
        return d;
    }
    crate::platform::config_dir().join("pkg")
}

fn installed_root() -> PathBuf {
    pkg_dir().join("installed")
}

// ---------------------------------------------------------------------------------------------- resolution

/// A package chosen by [`resolve`].
#[derive(Clone, Debug)]
pub struct Resolved {
    pub manifest: PkgManifest,
    pub version: Version,
    /// Index of the registry it comes from.
    pub registry: usize,
}

fn find_versions(regs: &[Box<dyn Registry>], name: &str) -> Result<Vec<(Version, usize)>, String> {
    let mut out: Vec<(Version, usize)> = vec![];
    for (i, r) in regs.iter().enumerate() {
        for v in r.versions(name)? {
            if !out.iter().any(|(x, _)| *x == v) {
                out.push((v, i));
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Resolves `roots` (name, requirement) and their dependencies to one version per package, the highest that satisfies
/// every requirement. Returns the packages with dependencies before their dependents.
pub fn resolve(roots: &[(String, VersionReq)], regs: &[Box<dyn Registry>]) -> Result<Vec<Resolved>, String> {
    let mut chosen: BTreeMap<String, Resolved> = BTreeMap::new();
    for _pass in 0..64 {
        // requirements of the roots and of the packages chosen so far
        let mut reqs: BTreeMap<String, Vec<(VersionReq, String)>> = BTreeMap::new();
        for (n, r) in roots {
            reqs.entry(n.clone()).or_default().push((r.clone(), "the request".into()));
        }
        for c in chosen.values() {
            for (n, r) in &c.manifest.deps {
                reqs.entry(n.clone()).or_default().push((
                    VersionReq::parse(r).map_err(|e| e.to_string())?,
                    format!("{} {}", c.manifest.name, c.manifest.version),
                ));
            }
        }
        let mut next: BTreeMap<String, Resolved> = BTreeMap::new();
        for (name, rs) in &reqs {
            let versions = find_versions(regs, name)?;
            if versions.is_empty() {
                return Err(format!(
                    "package '{name}' is not in any registry ({})",
                    regs.iter().map(|r| r.describe()).collect::<Vec<_>>().join("; ")
                ));
            }
            let pick = versions.iter().rev().find(|(v, _)| rs.iter().all(|(r, _)| r.matches(v)));
            let Some((v, ri)) = pick else {
                return Err(format!(
                    "no version of '{name}' satisfies {} (available: {})",
                    rs.iter().map(|(r, by)| format!("{r} (from {by})")).collect::<Vec<_>>().join(" and "),
                    versions.iter().map(|(v, _)| v.to_string()).collect::<Vec<_>>().join(", ")
                ));
            };
            let manifest = match chosen.get(name) {
                Some(c) if c.version == *v => c.manifest.clone(),
                _ => regs[*ri].manifest(name, v)?,
            };
            next.insert(name.clone(), Resolved { manifest, version: v.clone(), registry: *ri });
        }
        let same = next.len() == chosen.len()
            && next.iter().all(|(k, v)| chosen.get(k).is_some_and(|c| c.version == v.version));
        chosen = next;
        if same {
            return order(chosen);
        }
    }
    Err("the dependency requirements cannot be satisfied together (no stable choice after 64 rounds)".into())
}

fn order(chosen: BTreeMap<String, Resolved>) -> Result<Vec<Resolved>, String> {
    let mut out: Vec<Resolved> = vec![];
    let mut state: BTreeMap<String, u8> = BTreeMap::new();
    fn visit(
        n: &str,
        chosen: &BTreeMap<String, Resolved>,
        state: &mut BTreeMap<String, u8>,
        out: &mut Vec<Resolved>,
    ) -> Result<(), String> {
        match state.get(n) {
            Some(2) => return Ok(()),
            Some(1) => return Err(format!("dependency cycle through '{n}'")),
            _ => {}
        }
        state.insert(n.to_string(), 1);
        let c = chosen.get(n).ok_or_else(|| format!("'{n}' was not resolved"))?;
        for d in c.manifest.deps.keys() {
            visit(d, chosen, state, out)?;
        }
        state.insert(n.to_string(), 2);
        out.push(c.clone());
        Ok(())
    }
    for n in chosen.keys() {
        visit(n, &chosen, &mut state, &mut out)?;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------- installed packages

/// One entry of `installed.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Installed {
    pub name: String,
    pub version: String,
    pub kind: String,
    pub sha256: String,
    pub registry: String,
    /// Installed because it was asked for (not only as a dependency).
    pub requested: bool,
}

pub fn installed() -> Vec<Installed> {
    std::fs::read_to_string(pkg_dir().join("installed.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_installed(v: &[Installed]) -> Result<(), String> {
    std::fs::create_dir_all(pkg_dir()).map_err(|e| e.to_string())?;
    let r = std::fs::write(pkg_dir().join("installed.json"), serde_json::to_vec_pretty(v).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string());
    INSTALLED_GENERATION.fetch_add(1, Ordering::Release);
    r
}

/// Counts the writes of `installed.json` by this process (install and remove).
static INSTALLED_GENERATION: AtomicU64 = AtomicU64::new(0);

/// State of the installed packages for cache invalidation (the material library, [`crate::materials::library_materials`]):
/// the number of install / remove writes by this process, plus the location, modification time and size of
/// `installed.json`, which also catches changes made by another process (`omp-cli pkg install` next to a running GUI).
pub fn installed_state() -> (u64, PathBuf, Option<std::time::SystemTime>, u64) {
    let generation = INSTALLED_GENERATION.load(Ordering::Acquire);
    let path = pkg_dir().join("installed.json");
    let meta = std::fs::metadata(&path).ok();
    (generation, path, meta.as_ref().and_then(|m| m.modified().ok()), meta.map_or(0, |m| m.len()))
}

/// Folder of an installed package version.
pub fn installed_dir(name: &str, version: &str) -> PathBuf {
    installed_root().join(name).join(version)
}

/// Parses `name`, `name@1.2` or `name@^1.2` (a bare version `1.2.3` means `=1.2.3`, like Cargo's caret: `1.2.3` -> `^1.2.3`).
pub fn parse_spec(s: &str) -> Result<(String, VersionReq), String> {
    let (n, r) = s.split_once('@').unwrap_or((s, "*"));
    check_name(n.trim())?;
    Ok((n.trim().to_string(), VersionReq::parse(r.trim()).map_err(|e| format!("requirement '{r}': {e}"))?))
}

/// Installs `specs` (and their dependencies) from the registries. Returns a report.
pub fn install(specs: &[String], registry_specs: &[String], force: bool) -> Result<String, String> {
    let regs = open_all(registry_specs)?;
    let roots: Vec<(String, VersionReq)> = specs.iter().map(|s| parse_spec(s)).collect::<Result<_, _>>()?;
    let plan = resolve(&roots, &regs)?;
    let mut inst = installed();
    let mut report = String::new();
    for p in &plan {
        let m = &p.manifest;
        let requested = roots.iter().any(|(n, _)| *n == m.name);
        let dest = installed_dir(&m.name, &m.version);
        let have = inst.iter().position(|i| i.name == m.name && i.version == m.version);
        if !force && have.is_some() && dest.join(manifest_file()).is_file() {
            report.push_str(&format!("{} {} already installed\n", m.name, m.version));
            if requested && let Some(i) = have {
                inst[i].requested = true;
            }
            continue;
        }
        let tmp = pkg_dir().join(format!("tmp-{}-{}", std::process::id(), crate::cloud::job::nanos()));
        let fetched = regs[p.registry].fetch(&m.name, &p.version, &tmp).and_then(|_| verify_dir(&tmp, m));
        if let Err(e) = fetched {
            let _ = std::fs::remove_dir_all(&tmp);
            return Err(e);
        }
        if dest.exists() {
            let _ = std::fs::remove_dir_all(&dest);
        }
        if let Some(d) = dest.parent() {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        std::fs::rename(&tmp, &dest)
            .or_else(|_| {
                // another file system: copy
                let r = (|| -> Result<(), String> {
                    for (rel, abs) in list_files(&tmp)? {
                        let to = dest.join(&rel);
                        if let Some(d) = to.parent() {
                            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
                        }
                        std::fs::copy(abs, to).map_err(|e| e.to_string())?;
                    }
                    std::fs::copy(tmp.join(manifest_file()), dest.join(manifest_file())).map_err(|e| e.to_string())?;
                    Ok(())
                })();
                let _ = std::fs::remove_dir_all(&tmp);
                r
            })
            .map_err(|e| format!("installing {}: {e}", m.name))?;
        inst.retain(|i| !(i.name == m.name && i.version == m.version));
        inst.push(Installed {
            name: m.name.clone(),
            version: m.version.clone(),
            kind: m.kind.clone(),
            sha256: m.sha256.clone(),
            registry: regs[p.registry].describe(),
            requested,
        });
        report.push_str(&format!(
            "installed {} {} ({}) from {}\n",
            m.name,
            m.version,
            m.kind,
            regs[p.registry].describe()
        ));
    }
    save_installed(&inst)?;
    Ok(report)
}

/// Removes an installed package (all versions, or `version`).
pub fn remove(name: &str, version: Option<&str>) -> Result<String, String> {
    check_name(name)?;
    let mut inst = installed();
    let before = inst.len();
    let gone: Vec<Installed> =
        inst.iter().filter(|i| i.name == name && version.is_none_or(|v| v == i.version)).cloned().collect();
    inst.retain(|i| !(i.name == name && version.is_none_or(|v| v == i.version)));
    if inst.len() == before {
        return Err(format!("'{name}' is not installed"));
    }
    for g in &gone {
        let _ = std::fs::remove_dir_all(installed_dir(&g.name, &g.version));
    }
    save_installed(&inst)?;
    Ok(format!("removed {} version(s) of {name}\n", gone.len()))
}

/// The newest installed version of `name` that satisfies `req`.
pub fn find_installed(name: &str, req: &VersionReq) -> Option<(Installed, PathBuf)> {
    installed()
        .into_iter()
        .filter(|i| i.name == name)
        .filter_map(|i| Version::parse(&i.version).ok().map(|v| (v, i)))
        .filter(|(v, _)| req.matches(v))
        .max_by(|a, b| a.0.cmp(&b.0))
        .map(|(_, i)| {
            let d = installed_dir(&i.name, &i.version);
            (i, d)
        })
}

/// Files of a package folder with the given file-name ending.
fn files_with(dir: &Path, ends: &str) -> Vec<PathBuf> {
    list_files(dir)
        .map(|v| v.into_iter().filter(|(rel, _)| rel.ends_with(ends)).map(|(_, p)| p).collect())
        .unwrap_or_default()
}

/// Subassembly (and device) files of the installed packages: (package, version, file), for the subassembly library
/// (`crate::subassembly::user_library` lists these too).
pub fn installed_subassembly_files() -> Vec<(String, String, PathBuf)> {
    let mut out = vec![];
    for i in installed().into_iter().filter(|i| i.kind == "subassembly" || i.kind == "device") {
        for f in files_with(&installed_dir(&i.name, &i.version), crate::subassembly::FILE_EXT) {
            out.push((i.name.clone(), i.version.clone(), f));
        }
    }
    out
}

/// The subassemblies of the installed packages: (definition name, file), by name, like `subassembly::user_library`.
pub fn installed_subassemblies() -> Vec<(String, PathBuf)> {
    let mut v: Vec<(String, PathBuf)> = installed_subassembly_files()
        .into_iter()
        .filter_map(|(_, _, f)| crate::subassembly::read_file(&f).ok().map(|s| (s.main, f)))
        .collect();
    v.sort();
    v
}

/// Material libraries (`*.json` files of material packages) of the installed packages.
pub fn installed_material_libraries() -> Vec<(String, crate::materials::MaterialLibraryFile)> {
    let mut out = vec![];
    for i in installed().into_iter().filter(|i| i.kind == "material") {
        for f in files_with(&installed_dir(&i.name, &i.version), ".json") {
            if let Ok(t) = std::fs::read_to_string(&f)
                && let Ok(lib) = crate::materials::parse_library_json(&t)
            {
                out.push((format!("{} {}", i.name, i.version), lib));
            }
        }
    }
    out
}

/// Material libraries of the installed material packages, oldest install first, each with its package tag
/// `name@version`. A library of a newer install comes later, so it overrides the older ones in
/// [`crate::materials::library_materials`].
pub fn installed_material_packages() -> Vec<(String, crate::materials::MaterialLibraryFile)> {
    let mut out = vec![];
    for i in installed().into_iter().filter(|i| i.kind == "material") {
        let mut files = files_with(&installed_dir(&i.name, &i.version), ".json");
        files.sort();
        for f in files {
            if let Ok(t) = std::fs::read_to_string(&f)
                && let Ok(lib) = crate::materials::parse_library_json(&t)
            {
                out.push((format!("{}@{}", i.name, i.version), lib));
            }
        }
    }
    out
}

/// Adds the content of the installed package `name` (newest version matching `req`) to the project: a subassembly /
/// device package imports its definitions, a material package merges its materials and tables (existing ids are kept).
/// Returns what was added.
pub fn import_into_project(p: &mut Project, name: &str, req: &VersionReq) -> Result<String, String> {
    let (i, dir) = find_installed(name, req)
        .ok_or_else(|| format!("'{name}' {req} is not installed (omp-cli pkg install {name})"))?;
    match i.kind.as_str() {
        "subassembly" | "device" => {
            let files = files_with(&dir, crate::subassembly::FILE_EXT);
            if files.is_empty() {
                return Err(format!("{name} has no *.{} file", crate::subassembly::FILE_EXT));
            }
            let mut names = vec![];
            for f in files {
                names.push(crate::subassembly::import(p, crate::subassembly::read_file(&f)?)?);
            }
            Ok(format!("imported subassembly {} from {name} {}", names.join(", "), i.version))
        }
        "material" => {
            let (mut added, mut replaced) = (0, 0);
            for f in files_with(&dir, ".json") {
                let lib =
                    crate::materials::parse_library_json(&std::fs::read_to_string(&f).map_err(|e| e.to_string())?)?;
                let (a, r) = crate::materials::merge_library(&mut p.materials, &mut p.tables, lib, false);
                added += a;
                replaced += r;
            }
            Ok(format!("imported {added} material(s) from {name} {} ({replaced} replaced)", i.version))
        }
        k => Err(format!("a '{k}' package cannot be imported into a model: open its file from {}", dir.display())),
    }
}

// ---------------------------------------------------------------------------------------------- entry points for the assistant

/// Text list of up to `limit` packages matching `query` in the configured registries.
pub fn pkg_search(query: &str, limit: usize) -> Result<String, String> {
    let regs = open_all(&[])?;
    let mut lines = vec![];
    let mut errs = vec![];
    for r in &regs {
        match r.search(query) {
            Ok(v) => {
                for (n, ver, d) in v {
                    lines.push(format!("{n} {ver}  {d}  [{}]", r.describe()));
                }
            }
            Err(e) => errs.push(format!("{}: {e}", r.describe())),
        }
    }
    lines.sort();
    lines.truncate(limit.max(1));
    if lines.is_empty() {
        return Err(if errs.is_empty() { format!("no package matches '{query}'") } else { errs.join("; ") });
    }
    Ok(format!("{}\n", lines.join("\n")))
}

/// Installs `name` (version requirement `req`, `*` when `None`) with its dependencies from the configured registries.
pub fn pkg_install(name: &str, req: Option<&str>, force: bool) -> Result<String, String> {
    let spec = match req.map(str::trim).filter(|r| !r.is_empty()) {
        Some(r) => format!("{name}@{r}"),
        None => name.to_string(),
    };
    install(&[spec], &[], force)
}

// ---------------------------------------------------------------------------------------------- CLI

pub fn usage() -> &'static str {
    "usage: omp-cli pkg init <dir> --name <vendor/name> --version <x.y.z> --kind <subassembly|device|material|assembly|model> --file <path>... [--dep name=req]... [--description t] [--license id]\n\
     \x20      omp-cli pkg publish <dir> [--registry spec]       publish the package folder (versions are immutable)\n\
     \x20      omp-cli pkg install <name[@req]>... [--registry spec]... [--force]\n\
     \x20      omp-cli pkg search [query] [--registry spec]...\n\
     \x20      omp-cli pkg info <name[@req]> [--registry spec]...  versions, dependencies and files\n\
     \x20      omp-cli pkg list | omp-cli pkg remove <name> [--version v] | omp-cli pkg verify [dir]\n\
     \x20      omp-cli pkg import <model.json> <name[@req]> [--out file]   add an installed package to a model\n\
     \x20      omp-cli pkg registries                             the configured registries\n\
     \n\
     registry spec: <folder> | dir:<folder> | git+<url>[#<subfolder>] | oci://host[:port]/<prefix>\n\
     default: $OMP_PKG_REGISTRIES (';' separated), <config>/pkg/registries.txt, else the local folder <config>/pkg/registry.\n\
     OCI credentials: OMP_PKG_OCI_TOKEN, or OMP_PKG_OCI_USER and OMP_PKG_OCI_PASSWORD (OMP_PKG_OCI_INSECURE=1 for plain HTTP)."
}

/// `omp-cli pkg ...`: returns the text to print.
pub fn cli(args: &[String]) -> Result<String, String> {
    let mut regs: Vec<String> = vec![];
    let mut force = false;
    let mut pos: Vec<String> = vec![];
    let mut opts: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut i = 1;
    while i < args.len() {
        let a = &args[i];
        if a == "--force" {
            force = true;
            i += 1;
        } else if let Some(k) = a.strip_prefix("--") {
            let v = args.get(i + 1).ok_or_else(|| format!("--{k} needs a value"))?.clone();
            if k == "registry" {
                regs.push(v);
            } else {
                opts.entry(k.to_string()).or_default().push(v);
            }
            i += 2;
        } else {
            pos.push(a.clone());
            i += 1;
        }
    }
    let opt = |k: &str| opts.get(k).and_then(|v| v.last()).cloned();
    match args.first().map(|s| s.as_str()) {
        None | Some("help") | Some("--help") | Some("-h") => Ok(usage().to_string()),
        Some("registries") => Ok(registry_specs().iter().map(|s| format!("{s}\n")).collect()),
        Some("init") => {
            let dir = PathBuf::from(
                pos.first().ok_or("usage: omp-cli pkg init <dir> --name ... --version ... --kind ... --file <path>")?,
            );
            let m = PkgManifest {
                name: opt("name").ok_or("--name is required")?,
                version: opt("version").unwrap_or_else(|| "0.1.0".into()),
                kind: opt("kind").ok_or("--kind is required")?,
                description: opt("description").unwrap_or_default(),
                license: opt("license").unwrap_or_default(),
                authors: opts.get("author").cloned().unwrap_or_default(),
                deps: opts
                    .get("dep")
                    .into_iter()
                    .flatten()
                    .map(|d| {
                        d.split_once('=')
                            .map(|(n, r)| (n.trim().to_string(), r.trim().to_string()))
                            .ok_or_else(|| format!("--dep needs name=requirement, got '{d}'"))
                    })
                    .collect::<Result<_, _>>()?,
                omp_format: crate::model::FORMAT,
                files: vec![],
                sha256: String::new(),
            };
            m.check()?;
            std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            for f in opts.get("file").into_iter().flatten() {
                let src = Path::new(f);
                let to = dir.join(src.file_name().ok_or("bad --file")?);
                std::fs::copy(src, &to).map_err(|e| format!("{f}: {e}"))?;
            }
            std::fs::write(dir.join(manifest_file()), serde_json::to_vec_pretty(&m).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            let fin = finalize_manifest(&dir)?;
            Ok(format!(
                "wrote {} ({} {}, {} file(s))\n",
                dir.join(manifest_file()).display(),
                fin.name,
                fin.version,
                fin.files.len()
            ))
        }
        Some("publish") => {
            let dir = pos.first().ok_or("usage: omp-cli pkg publish <dir> [--registry spec]")?;
            let regs = open_all(&regs)?;
            let reg = regs.first().ok_or("no registry")?;
            let m = publish(Path::new(dir), reg.as_ref())?;
            Ok(format!(
                "published {} {} ({} file(s), sha256 {}) to {}\n",
                m.name,
                m.version,
                m.files.len(),
                &m.sha256[..16],
                reg.describe()
            ))
        }
        Some("install") => {
            if pos.is_empty() {
                return Err("usage: omp-cli pkg install <name[@req]>... [--registry spec]".into());
            }
            install(&pos, &regs, force)
        }
        Some("search") => {
            let q = pos.first().cloned().unwrap_or_default();
            let regs = open_all(&regs)?;
            let mut out = String::new();
            for r in &regs {
                for (n, v, d) in r.search(&q)? {
                    out.push_str(&format!("{n} {v}  {d}  [{}]\n", r.describe()));
                }
            }
            Ok(if out.is_empty() { format!("no package matches '{q}'\n") } else { out })
        }
        Some("info") => {
            let (n, req) = parse_spec(pos.first().ok_or("usage: omp-cli pkg info <name[@req]>")?)?;
            let regs = open_all(&regs)?;
            let plan = resolve(&[(n.clone(), req)], &regs)?;
            let main = plan.iter().find(|p| p.manifest.name == n).ok_or("not resolved")?;
            let m = &main.manifest;
            let all: Vec<String> = find_versions(&regs, &n)?.iter().map(|(v, _)| v.to_string()).collect();
            let mut s = format!(
                "{} {}  ({})\n{}\nlicense: {}\nversions: {}\nsha256: {}\ndependencies: {}\nfiles:\n",
                m.name,
                m.version,
                m.kind,
                m.description,
                m.license,
                all.join(", "),
                m.sha256,
                if m.deps.is_empty() {
                    "none".to_string()
                } else {
                    m.deps.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", ")
                }
            );
            for f in &m.files {
                s.push_str(&format!("  {} ({} bytes, {})\n", f.path, f.bytes, &f.sha256[..12]));
            }
            Ok(s)
        }
        Some("list") => {
            let v = installed();
            if v.is_empty() {
                return Ok("no packages installed\n".into());
            }
            Ok(v.iter()
                .map(|i| {
                    format!(
                        "{} {} ({}){}  [{}]\n",
                        i.name,
                        i.version,
                        i.kind,
                        if i.requested { "" } else { " dependency" },
                        i.registry
                    )
                })
                .collect())
        }
        Some("remove") => {
            remove(pos.first().ok_or("usage: omp-cli pkg remove <name> [--version v]")?, opt("version").as_deref())
        }
        Some("verify") => {
            if pos.len() > 1 {
                return Err("usage: omp-cli pkg verify [dir]".into());
            }
            if let Some(dir_arg) = pos.first() {
                let d = Path::new(dir_arg);
                if !d.exists() {
                    return Err(format!("package directory '{}' does not exist", d.display()));
                }
                if !d.is_dir() {
                    return Err(format!("'{}' is not a directory", d.display()));
                }
                let mf = d.join(manifest_file());
                if !mf.is_file() {
                    return Err(format!("missing {} in '{}'", manifest_file(), d.display()));
                }
                let m: PkgManifest = std::fs::read_to_string(&mf)
                    .map_err(|e| format!("{}: {e}", mf.display()))
                    .and_then(|t| serde_json::from_str::<PkgManifest>(&t).map_err(|e| format!("{}: {e}", mf.display())))?;
                verify_dir(d, &m)?;
                return Ok(format!("ok      {} {}\n", m.name, m.version));
            }
            let mut out = String::new();
            let mut bad = 0;
            for i in installed() {
                let d = installed_dir(&i.name, &i.version);
                let r = std::fs::read_to_string(d.join(manifest_file()))
                    .map_err(|e| e.to_string())
                    .and_then(|t| serde_json::from_str::<PkgManifest>(&t).map_err(|e| e.to_string()))
                    .and_then(|m| verify_dir(&d, &m));
                match r {
                    Ok(()) => out.push_str(&format!("ok      {} {}\n", i.name, i.version)),
                    Err(e) => {
                        bad += 1;
                        out.push_str(&format!("FAILED  {} {}: {e}\n", i.name, i.version));
                    }
                }
            }
            if bad > 0 {
                return Err(out);
            }
            Ok(out)
        }
        Some("import") => {
            let file = pos.first().ok_or("usage: omp-cli pkg import <model.json> <name[@req]> [--out file]")?;
            let (n, req) = parse_spec(pos.get(1).ok_or("usage: omp-cli pkg import <model.json> <name[@req]>")?)?;
            let (mut p, _, _, _) = crate::run::load_file_full(Path::new(file))?;
            let msg = import_into_project(&mut p, &n, &req)?;
            let out = opt("out").unwrap_or_else(|| file.clone());
            crate::run::save_file(Path::new(&out), &p, None)?;
            Ok(format!("{msg}\nsaved {out}\n"))
        }
        Some(o) => Err(format!("unknown pkg command '{o}'\n{}", usage())),
    }
}
