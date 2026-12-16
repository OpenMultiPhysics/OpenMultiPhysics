//! Registry backends of `omp-pkg`: a local folder, a Git repository (the `git` program is run for clone / pull /
//! push) and an OCI registry spoken to over HTTP in the ORAS layout (one artifact per package version: the manifest as
//! config blob, one layer per file titled with its path).
//!
//! Registry specs: a path or `dir:<path>`; `git+<url>[#<subfolder>]` (or `git:<url>`); `oci://host[:port]/<repository
//! prefix>` (package `vendor/foo` is the repository `<prefix>/vendor/foo`, the version is the tag, `+` written `_`).

use super::{PkgManifest, check_name, manifest_file};
use crate::cloud::client::{HttpReply, agent, http_request};
use crate::hash::sha256_hex;
use semver::Version;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

/// A source of packages.
pub trait Registry: Send + Sync {
    fn describe(&self) -> String;
    /// Published versions of `name` (empty when the package is unknown).
    fn versions(&self, name: &str) -> Result<Vec<Version>, String>;
    fn manifest(&self, name: &str, v: &Version) -> Result<PkgManifest, String>;
    /// Writes the files of the package version (and its manifest) into `dest`.
    fn fetch(&self, name: &str, v: &Version, dest: &Path) -> Result<(), String>;
    /// Publishes the package whose files are in `src` (the manifest `m` lists them).
    fn publish(&self, src: &Path, m: &PkgManifest) -> Result<(), String>;
    /// (name, newest version, description) of the packages matching `query` (all when empty).
    fn search(&self, query: &str) -> Result<Vec<(String, Version, String)>, String>;
}

/// Opens the registry named by `spec`.
pub fn open(spec: &str) -> Result<Box<dyn Registry>, String> {
    let s = spec.trim();
    if let Some(u) = s.strip_prefix("oci://") {
        return Ok(Box::new(OciRegistry::new(u)?));
    }
    if let Some(u) = s.strip_prefix("git+").or_else(|| s.strip_prefix("git:")) {
        return Ok(Box::new(GitRegistry::new(u)?));
    }
    let p = s.strip_prefix("dir:").unwrap_or(s);
    if p.is_empty() {
        return Err("empty registry spec".into());
    }
    Ok(Box::new(DirRegistry { root: PathBuf::from(p) }))
}

fn copy_package_files(src: &Path, m: &PkgManifest, dest: &Path) -> Result<(), String> {
    for f in &m.files {
        let to = dest.join(&f.path);
        if let Some(d) = to.parent() {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        }
        std::fs::copy(src.join(&f.path), &to).map_err(|e| format!("{}: {e}", src.join(&f.path).display()))?;
    }
    std::fs::write(dest.join(manifest_file()), serde_json::to_vec_pretty(m).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------------------------- folder

/// `<root>/<name>/<version>/omp-pkg.json` and the package files next to it.
pub struct DirRegistry {
    pub root: PathBuf,
}

impl DirRegistry {
    fn pkg_dir(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    fn ver_dir(&self, name: &str, v: &Version) -> PathBuf {
        self.pkg_dir(name).join(v.to_string())
    }

    /// Package names found below the root (one or two folder levels).
    fn names(&self) -> Vec<String> {
        let mut out = vec![];
        let Ok(rd) = std::fs::read_dir(&self.root) else { return out };
        for a in rd.filter_map(|e| e.ok()).filter(|e| e.path().is_dir()) {
            let an = a.file_name().to_string_lossy().into_owned();
            if an.starts_with('.') {
                continue;
            }
            let has_versions = |d: &Path| {
                std::fs::read_dir(d)
                    .map(|r| r.filter_map(|e| e.ok()).any(|e| e.path().join(manifest_file()).is_file()))
                    .unwrap_or(false)
            };
            if has_versions(&a.path()) {
                out.push(an.clone());
            } else if let Ok(r2) = std::fs::read_dir(a.path()) {
                for b in r2.filter_map(|e| e.ok()).filter(|e| e.path().is_dir()) {
                    if has_versions(&b.path()) {
                        out.push(format!("{an}/{}", b.file_name().to_string_lossy()));
                    }
                }
            }
        }
        out.sort();
        out
    }
}

impl Registry for DirRegistry {
    fn describe(&self) -> String {
        format!("folder {}", self.root.display())
    }

    fn versions(&self, name: &str) -> Result<Vec<Version>, String> {
        check_name(name)?;
        let Ok(rd) = std::fs::read_dir(self.pkg_dir(name)) else { return Ok(vec![]) };
        let mut v: Vec<Version> = rd
            .filter_map(|e| e.ok())
            .filter(|e| e.path().join(manifest_file()).is_file())
            .filter_map(|e| Version::parse(&e.file_name().to_string_lossy()).ok())
            .collect();
        v.sort();
        Ok(v)
    }

    fn manifest(&self, name: &str, v: &Version) -> Result<PkgManifest, String> {
        check_name(name)?;
        let p = self.ver_dir(name, v).join(manifest_file());
        serde_json::from_str(&std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?)
            .map_err(|e| format!("{}: {e}", p.display()))
    }

    fn fetch(&self, name: &str, v: &Version, dest: &Path) -> Result<(), String> {
        let m = self.manifest(name, v)?;
        std::fs::create_dir_all(dest).map_err(|e| e.to_string())?;
        copy_package_files(&self.ver_dir(name, v), &m, dest)
    }

    fn publish(&self, src: &Path, m: &PkgManifest) -> Result<(), String> {
        check_name(&m.name)?;
        let v = Version::parse(&m.version).map_err(|e| format!("version '{}': {e}", m.version))?;
        let dest = self.ver_dir(&m.name, &v);
        if dest.exists() {
            return Err(format!(
                "{} {} is already published here: versions are immutable, bump the version",
                m.name, m.version
            ));
        }
        std::fs::create_dir_all(&dest).map_err(|e| format!("{}: {e}", dest.display()))?;
        let r = copy_package_files(src, m, &dest);
        if r.is_err() {
            let _ = std::fs::remove_dir_all(&dest);
        }
        r
    }

    fn search(&self, query: &str) -> Result<Vec<(String, Version, String)>, String> {
        let q = query.to_lowercase();
        let mut out = vec![];
        for n in self.names() {
            let vs = self.versions(&n)?;
            let Some(last) = vs.last() else { continue };
            let m = self.manifest(&n, last)?;
            if q.is_empty()
                || n.to_lowercase().contains(&q)
                || m.description.to_lowercase().contains(&q)
                || m.kind.to_lowercase().contains(&q)
            {
                out.push((n, last.clone(), m.description));
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------------- Git

/// A Git repository holding a folder registry; the working copy is cached under the config folder.
pub struct GitRegistry {
    url: String,
    sub: String,
    checkout: PathBuf,
    synced: Mutex<bool>,
}

fn git(dir: Option<&Path>, args: &[&str]) -> Result<String, String> {
    let mut c = std::process::Command::new("git");
    if let Some(d) = dir {
        c.arg("-C").arg(d);
    }
    c.args(args).env("GIT_TERMINAL_PROMPT", "0");
    let o = c.output().map_err(|e| format!("cannot run git: {e}"))?;
    if !o.status.success() {
        return Err(format!(
            "git {} failed: {}",
            args.first().copied().unwrap_or(""),
            String::from_utf8_lossy(&o.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&o.stdout).into_owned())
}

impl GitRegistry {
    pub fn new(spec: &str) -> Result<GitRegistry, String> {
        let (url, sub) = match spec.split_once('#') {
            Some((u, s)) => (u.to_string(), s.trim_matches('/').to_string()),
            None => (spec.to_string(), String::new()),
        };
        if url.is_empty() || url.starts_with('-') {
            return Err(format!("bad git URL '{url}'"));
        }
        if sub.split('/').any(|s| s == "..") {
            return Err("the subfolder may not contain '..'".into());
        }
        let checkout = crate::platform::config_dir().join("pkg").join("git").join(&sha256_hex(url.as_bytes())[..16]);
        Ok(GitRegistry { url, sub, checkout, synced: Mutex::new(false) })
    }

    fn sync(&self) -> Result<(), String> {
        let mut done = self.synced.lock().unwrap_or_else(|e| e.into_inner());
        if *done {
            return Ok(());
        }
        if self.checkout.join(".git").is_dir() {
            // a registry repository without commits yet has nothing to pull
            let _ = git(Some(&self.checkout), &["pull", "--ff-only", "--quiet"]);
        } else {
            if let Some(d) = self.checkout.parent() {
                std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
            }
            git(None, &["clone", "--quiet", "--", &self.url, &self.checkout.to_string_lossy()])?;
        }
        *done = true;
        Ok(())
    }

    fn dir(&self) -> Result<DirRegistry, String> {
        self.sync()?;
        Ok(DirRegistry {
            root: if self.sub.is_empty() { self.checkout.clone() } else { self.checkout.join(&self.sub) },
        })
    }
}

impl Registry for GitRegistry {
    fn describe(&self) -> String {
        format!("git {}{}", self.url, if self.sub.is_empty() { String::new() } else { format!("#{}", self.sub) })
    }

    fn versions(&self, name: &str) -> Result<Vec<Version>, String> {
        self.dir()?.versions(name)
    }

    fn manifest(&self, name: &str, v: &Version) -> Result<PkgManifest, String> {
        self.dir()?.manifest(name, v)
    }

    fn fetch(&self, name: &str, v: &Version, dest: &Path) -> Result<(), String> {
        self.dir()?.fetch(name, v, dest)
    }

    fn publish(&self, src: &Path, m: &PkgManifest) -> Result<(), String> {
        let d = self.dir()?;
        d.publish(src, m)?;
        let rel = if self.sub.is_empty() {
            format!("{}/{}", m.name, m.version)
        } else {
            format!("{}/{}/{}", self.sub, m.name, m.version)
        };
        git(Some(&self.checkout), &["add", "--", &rel])?;
        git(Some(&self.checkout), &["commit", "--quiet", "-m", &format!("publish {} {}", m.name, m.version)])?;
        git(Some(&self.checkout), &["push", "--quiet"])?;
        Ok(())
    }

    fn search(&self, query: &str) -> Result<Vec<(String, Version, String)>, String> {
        self.dir()?.search(query)
    }
}

// ---------------------------------------------------------------------------------------------- OCI

const OCI_MANIFEST: &str = "application/vnd.oci.image.manifest.v1+json";
const OMP_CONFIG: &str = "application/vnd.omp.pkg.config.v1+json";
const OMP_FILE: &str = "application/vnd.omp.pkg.file.v1";
const OMP_ARTIFACT: &str = "application/vnd.omp.pkg.v1";
const TITLE: &str = "org.opencontainers.image.title";

/// An OCI registry (ORAS-compatible artifacts). Credentials: `OMP_PKG_OCI_TOKEN` (bearer) or
/// `OMP_PKG_OCI_USER` / `OMP_PKG_OCI_PASSWORD` (basic, also used to obtain a bearer token on a 401 challenge).
pub struct OciRegistry {
    base: String,
    prefix: String,
    agent: ureq::Agent,
    token: Mutex<Option<String>>,
}

fn b64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::new();
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        s.push(T[(n >> 18) as usize & 63] as char);
        s.push(T[(n >> 12) as usize & 63] as char);
        s.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        s.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    s
}

/// Splits `a="x,y", b="z"` at the commas outside quotes.
fn split_params(s: &str) -> Vec<String> {
    let (mut out, mut cur, mut q) = (vec![], String::new(), false);
    for c in s.chars() {
        match c {
            '"' => {
                q = !q;
                cur.push(c);
            }
            ',' if !q => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

fn tag_of(v: &Version) -> String {
    v.to_string().replace('+', "_")
}

impl OciRegistry {
    /// `host[:port]/prefix`
    pub fn new(spec: &str) -> Result<OciRegistry, String> {
        let spec = spec.trim_matches('/');
        let (host, prefix) = spec.split_once('/').map(|(h, p)| (h, p.trim_matches('/'))).unwrap_or((spec, ""));
        if host.is_empty() || host.contains(char::is_whitespace) {
            return Err(format!("bad OCI registry '{spec}'"));
        }
        let local = host.starts_with("localhost") || host.starts_with("127.") || host.starts_with("[::1]");
        let http = local || std::env::var("OMP_PKG_OCI_INSECURE").is_ok_and(|v| v == "1");
        Ok(OciRegistry {
            base: format!("{}://{host}", if http { "http" } else { "https" }),
            prefix: prefix.to_string(),
            agent: agent(Duration::from_secs(120)),
            token: Mutex::new(std::env::var("OMP_PKG_OCI_TOKEN").ok().filter(|s| !s.is_empty())),
        })
    }

    fn repo(&self, name: &str) -> String {
        if self.prefix.is_empty() { name.to_string() } else { format!("{}/{name}", self.prefix) }
    }

    fn basic(&self) -> Option<String> {
        let u = std::env::var("OMP_PKG_OCI_USER").ok()?;
        let p = std::env::var("OMP_PKG_OCI_PASSWORD").unwrap_or_default();
        Some(format!("Basic {}", b64(format!("{u}:{p}").as_bytes())))
    }

    /// A request with the registry's authentication; a 401 with a Bearer challenge fetches a token and retries once.
    fn req(
        &self,
        method: &str,
        url: &str,
        extra: &[(String, String)],
        body: Option<&[u8]>,
        max: u64,
        scope: &str,
    ) -> Result<HttpReply, String> {
        let mut attempt = 0;
        loop {
            let mut h: Vec<(String, String)> = extra.to_vec();
            if let Some(t) = self.token.lock().unwrap_or_else(|e| e.into_inner()).clone() {
                h.push(("Authorization".into(), format!("Bearer {t}")));
            } else if let Some(b) = self.basic() {
                h.push(("Authorization".into(), b));
            }
            let r = http_request(&self.agent, method, url, &h, body, max)?;
            if r.status != 401 || attempt > 0 {
                return Ok(r);
            }
            attempt += 1;
            let Some(ch) = r.header("www-authenticate") else { return Ok(r) };
            let Some(rest) = ch.strip_prefix("Bearer ").or_else(|| ch.strip_prefix("bearer ")) else { return Ok(r) };
            let field = |k: &str| {
                split_params(rest).iter().find_map(|p| {
                    p.trim().strip_prefix(&format!("{k}=\"")).map(|v| v.trim_end_matches('"').to_string())
                })
            };
            let Some(realm) = field("realm") else { return Ok(r) };
            let mut turl = format!("{realm}?scope={}", field("scope").unwrap_or_else(|| scope.to_string()));
            if let Some(s) = field("service") {
                turl.push_str(&format!("&service={s}"));
            }
            let th: Vec<(String, String)> =
                self.basic().map(|b| vec![("Authorization".to_string(), b)]).unwrap_or_default();
            let tr = http_request(&self.agent, "GET", &turl, &th, None, 1 << 20)?;
            if tr.status != 200 {
                return Ok(r);
            }
            let v: serde_json::Value = serde_json::from_slice(&tr.body).map_err(|e| e.to_string())?;
            let t = v["token"]
                .as_str()
                .or_else(|| v["access_token"].as_str())
                .ok_or("the registry's token reply has no token")?;
            *self.token.lock().unwrap_or_else(|e| e.into_inner()) = Some(t.to_string());
        }
    }

    fn blob(&self, repo: &str, digest: &str) -> Result<Vec<u8>, String> {
        let r = self.req(
            "GET",
            &format!("{}/v2/{repo}/blobs/{digest}", self.base),
            &[],
            None,
            2 << 30,
            &format!("repository:{repo}:pull"),
        )?;
        if r.status != 200 {
            return Err(format!("blob {digest}: HTTP {}", r.status));
        }
        if format!("sha256:{}", sha256_hex(&r.body)) != digest {
            return Err(format!("blob {digest}: the content does not match its digest"));
        }
        Ok(r.body)
    }

    fn put_blob(&self, repo: &str, data: &[u8]) -> Result<String, String> {
        let digest = format!("sha256:{}", sha256_hex(data));
        let scope = format!("repository:{repo}:pull,push");
        let head = self.req("HEAD", &format!("{}/v2/{repo}/blobs/{digest}", self.base), &[], None, 1 << 20, &scope)?;
        if head.status == 200 {
            return Ok(digest);
        }
        let start = self.req("POST", &format!("{}/v2/{repo}/blobs/uploads/", self.base), &[], None, 1 << 20, &scope)?;
        if start.status != 202 {
            return Err(format!("cannot start a blob upload: HTTP {} {}", start.status, start.error_text()));
        }
        let loc = start.header("location").ok_or("the registry sent no upload location")?;
        let loc = if loc.starts_with("http") { loc.to_string() } else { format!("{}{loc}", self.base) };
        let url = format!("{loc}{}digest={digest}", if loc.contains('?') { "&" } else { "?" });
        let put = self.req(
            "PUT",
            &url,
            &[("Content-Type".into(), "application/octet-stream".into())],
            Some(data),
            1 << 20,
            &scope,
        )?;
        if put.status != 201 && put.status != 200 {
            return Err(format!("blob upload failed: HTTP {} {}", put.status, put.error_text()));
        }
        Ok(digest)
    }

    fn manifest_doc(&self, name: &str, v: &Version) -> Result<serde_json::Value, String> {
        let repo = self.repo(name);
        let r = self.req(
            "GET",
            &format!("{}/v2/{repo}/manifests/{}", self.base, tag_of(v)),
            &[("Accept".into(), OCI_MANIFEST.into())],
            None,
            8 << 20,
            &format!("repository:{repo}:pull"),
        )?;
        if r.status != 200 {
            return Err(format!("{name} {v}: HTTP {} {}", r.status, r.error_text()));
        }
        serde_json::from_slice(&r.body).map_err(|e| format!("{name} {v}: bad OCI manifest: {e}"))
    }
}

impl Registry for OciRegistry {
    fn describe(&self) -> String {
        format!("OCI {}/{}", self.base, self.prefix)
    }

    fn versions(&self, name: &str) -> Result<Vec<Version>, String> {
        check_name(name)?;
        let repo = self.repo(name);
        let r = self.req(
            "GET",
            &format!("{}/v2/{repo}/tags/list", self.base),
            &[],
            None,
            8 << 20,
            &format!("repository:{repo}:pull"),
        )?;
        if r.status == 404 {
            return Ok(vec![]);
        }
        if r.status != 200 {
            return Err(format!("{name}: HTTP {} {}", r.status, r.error_text()));
        }
        let v: serde_json::Value = serde_json::from_slice(&r.body).map_err(|e| e.to_string())?;
        let mut out: Vec<Version> = v["tags"]
            .as_array()
            .map(|a| {
                a.iter().filter_map(|t| t.as_str()).filter_map(|t| Version::parse(&t.replace('_', "+")).ok()).collect()
            })
            .unwrap_or_default();
        out.sort();
        Ok(out)
    }

    fn manifest(&self, name: &str, v: &Version) -> Result<PkgManifest, String> {
        let doc = self.manifest_doc(name, v)?;
        let digest = doc["config"]["digest"].as_str().ok_or("the OCI manifest has no config")?;
        let b = self.blob(&self.repo(name), digest)?;
        serde_json::from_slice(&b).map_err(|e| format!("{name} {v}: bad package manifest: {e}"))
    }

    fn fetch(&self, name: &str, v: &Version, dest: &Path) -> Result<(), String> {
        let m = self.manifest(name, v)?;
        let doc = self.manifest_doc(name, v)?;
        let repo = self.repo(name);
        std::fs::create_dir_all(dest).map_err(|e| e.to_string())?;
        for l in doc["layers"].as_array().ok_or("the OCI manifest has no layers")? {
            let title = l["annotations"][TITLE].as_str().ok_or("a layer has no title")?;
            if title.starts_with('/') || title.split('/').any(|s| s == ".." || s.is_empty()) {
                return Err(format!("unsafe file name '{title}' in the package"));
            }
            let data = self.blob(&repo, l["digest"].as_str().ok_or("a layer has no digest")?)?;
            let to = dest.join(title);
            if let Some(d) = to.parent() {
                std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
            }
            std::fs::write(&to, data).map_err(|e| format!("{}: {e}", to.display()))?;
        }
        std::fs::write(dest.join(manifest_file()), serde_json::to_vec_pretty(&m).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())
    }

    fn publish(&self, src: &Path, m: &PkgManifest) -> Result<(), String> {
        check_name(&m.name)?;
        let v = Version::parse(&m.version).map_err(|e| format!("version '{}': {e}", m.version))?;
        if self.versions(&m.name)?.contains(&v) {
            return Err(format!(
                "{} {} is already published: versions are immutable, bump the version",
                m.name, m.version
            ));
        }
        let repo = self.repo(&m.name);
        let mut layers = vec![];
        for f in &m.files {
            let data = std::fs::read(src.join(&f.path)).map_err(|e| format!("{}: {e}", f.path))?;
            let digest = self.put_blob(&repo, &data)?;
            layers.push(serde_json::json!({"mediaType": OMP_FILE, "digest": digest, "size": data.len(), "annotations": {TITLE: f.path}}));
        }
        let cfg = serde_json::to_vec(m).map_err(|e| e.to_string())?;
        let cfg_digest = self.put_blob(&repo, &cfg)?;
        let doc = serde_json::json!({
            "schemaVersion": 2, "mediaType": OCI_MANIFEST, "artifactType": OMP_ARTIFACT,
            "config": {"mediaType": OMP_CONFIG, "digest": cfg_digest, "size": cfg.len()},
            "layers": layers,
            "annotations": {"org.opencontainers.image.title": m.name, "org.opencontainers.image.version": m.version, "org.opencontainers.image.description": m.description},
        });
        let body = serde_json::to_vec(&doc).map_err(|e| e.to_string())?;
        let r = self.req(
            "PUT",
            &format!("{}/v2/{repo}/manifests/{}", self.base, tag_of(&v)),
            &[("Content-Type".into(), OCI_MANIFEST.into())],
            Some(&body),
            1 << 20,
            &format!("repository:{repo}:pull,push"),
        )?;
        if r.status != 201 && r.status != 200 {
            return Err(format!("publishing the manifest failed: HTTP {} {}", r.status, r.error_text()));
        }
        Ok(())
    }

    fn search(&self, query: &str) -> Result<Vec<(String, Version, String)>, String> {
        let r =
            self.req("GET", &format!("{}/v2/_catalog?n=1000", self.base), &[], None, 8 << 20, "registry:catalog:*")?;
        if r.status != 200 {
            return Err(format!(
                "this OCI registry does not list its repositories (HTTP {}): install by exact name",
                r.status
            ));
        }
        let v: serde_json::Value = serde_json::from_slice(&r.body).map_err(|e| e.to_string())?;
        let q = query.to_lowercase();
        let pre = if self.prefix.is_empty() { String::new() } else { format!("{}/", self.prefix) };
        let mut out = vec![];
        for repo in v["repositories"].as_array().into_iter().flatten().filter_map(|x| x.as_str()) {
            let Some(name) = repo.strip_prefix(&pre) else { continue };
            if check_name(name).is_err() || !(q.is_empty() || name.to_lowercase().contains(&q)) {
                continue;
            }
            if let Some(last) = self.versions(name)?.last().cloned() {
                let d = self.manifest(name, &last).map(|m| m.description).unwrap_or_default();
                out.push((name.to_string(), last, d));
            }
        }
        Ok(out)
    }
}
