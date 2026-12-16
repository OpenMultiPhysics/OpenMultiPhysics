//! Package registry (`omp-cli pkg`) on a folder registry: publish, immutable versions, dependency resolution to the
//! highest version that satisfies every requirement (dependencies installed first), conflicting requirements reported,
//! install into the per-user store with hash verification, search, tampered registry files refused, and removal.
//! The store and the registry live in a scratch folder (`OMP_CONFIG_DIR`, `OMP_PKG_REGISTRIES`); this is the only test
//! of the binary that sets them.

use omp::pkg::registry::{self, Registry};
use omp::pkg::{self, PkgManifest};
use semver::VersionReq;
use std::path::{Path, PathBuf};

fn write_pkg(root: &Path, name: &str, version: &str, deps: &[(&str, &str)], body: &str) -> PathBuf {
    let dir = root.join(format!("src-{}-{version}", name.replace('/', "_")));
    std::fs::create_dir_all(dir.join("data")).unwrap();
    std::fs::write(dir.join("data/values.txt"), body).unwrap();
    let deps: serde_json::Map<String, serde_json::Value> =
        deps.iter().map(|(n, r)| (n.to_string(), serde_json::Value::String(r.to_string()))).collect();
    let m = serde_json::json!({"name": name, "version": version, "kind": "model", "description": format!("test package {name}"), "license": "MIT", "deps": deps});
    std::fs::write(dir.join(pkg::manifest_file()), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    dir
}

fn req(s: &str) -> VersionReq {
    VersionReq::parse(s).unwrap()
}

#[test]
fn publish_resolve_install_and_tamper() {
    let root = std::env::temp_dir().join(format!(
        "omp-test-pkg-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    ));
    let (reg_dir, cfg) = (root.join("registry"), root.join("config"));
    std::fs::create_dir_all(&reg_dir).unwrap();
    let spec = format!("dir:{}", reg_dir.display());
    // SAFETY: no other test of this binary reads or writes these variables, and nothing else runs concurrently with them.
    unsafe {
        std::env::set_var("OMP_CONFIG_DIR", &cfg);
        std::env::set_var("OMP_PKG_REGISTRIES", &spec);
    }
    let reg = registry::open(&spec).unwrap();

    // publish: files and hashes are filled in; a version cannot be published twice
    for (v, body) in [("1.0.0", "a=1"), ("1.2.0", "a=2"), ("2.0.0", "a=3")] {
        let m = pkg::publish(&write_pkg(&root, "acme/lib-a", v, &[], body), &*reg).expect("publish");
        assert_eq!(m.files.len(), 1);
        assert_eq!(m.files[0].path, "data/values.txt");
        assert_eq!(m.sha256, pkg::files_hash(&m.files));
    }
    let app = write_pkg(&root, "app", "1.0.0", &[("acme/lib-a", "^1.0")], "app");
    pkg::publish(&app, &*reg).expect("publish app");
    let again = pkg::publish(&app, &*reg);
    assert!(again.as_ref().is_err_and(|e| e.contains("immutable")), "{again:?}");
    assert!(
        pkg::check_name("Bad Name").is_err()
            && pkg::check_name("acme/lib-a").is_ok()
            && pkg::check_name("a/b/c").is_err()
    );

    // resolution: the highest 1.x of the library (2.0.0 does not satisfy ^1.0), dependency before dependent
    let regs: Vec<Box<dyn Registry>> = vec![registry::open(&spec).unwrap()];
    let plan = pkg::resolve(&[("app".to_string(), req("*"))], &regs).expect("resolve");
    let order: Vec<String> = plan.iter().map(|p| format!("{} {}", p.manifest.name, p.version)).collect();
    assert_eq!(order, vec!["acme/lib-a 1.2.0".to_string(), "app 1.0.0".to_string()]);
    // a root requirement beyond what the dependency allows is a conflict that names both requirements
    let e = pkg::resolve(&[("app".to_string(), req("*")), ("acme/lib-a".to_string(), req("^2"))], &regs).unwrap_err();
    assert!(e.contains("acme/lib-a") && e.contains("^2") && e.contains("^1.0"), "{e}");
    assert!(pkg::resolve(&[("missing".to_string(), req("*"))], &regs).unwrap_err().contains("not in any registry"));
    // asking for a library alone takes the newest
    let plan = pkg::resolve(&[("acme/lib-a".to_string(), req("*"))], &regs).unwrap();
    assert_eq!(plan[0].version.to_string(), "2.0.0");

    // install: both packages, only the app counts as requested, files verified and in place
    let report = pkg::install(&["app".to_string()], &[], false).expect("install");
    assert!(report.contains("installed acme/lib-a 1.2.0") && report.contains("installed app 1.0.0"), "{report}");
    let inst = pkg::installed();
    assert_eq!(inst.len(), 2);
    assert!(inst.iter().find(|i| i.name == "app").unwrap().requested);
    assert!(!inst.iter().find(|i| i.name == "acme/lib-a").unwrap().requested);
    assert_eq!(
        std::fs::read_to_string(pkg::installed_dir("acme/lib-a", "1.2.0").join("data/values.txt")).unwrap(),
        "a=2"
    );
    assert!(pkg::install(&["app".to_string()], &[], false).unwrap().contains("already installed"));
    let (i, dir) = pkg::find_installed("acme/lib-a", &req("^1")).expect("found");
    assert_eq!(i.version, "1.2.0");
    assert!(dir.join("data/values.txt").is_file());
    // a model package cannot be imported into a model
    let mut p = omp::model::Project::default();
    assert!(pkg::import_into_project(&mut p, "app", &req("*")).is_err());

    // search and the assistant's entry points read the configured registries
    let s = pkg::pkg_search("lib-a", 10).unwrap();
    assert!(s.contains("acme/lib-a 2.0.0") && !s.contains("app 1.0.0"), "{s}");
    assert!(pkg::pkg_search("nothing-like-this", 10).is_err());
    pkg::remove("app", None).expect("remove");
    pkg::remove("acme/lib-a", None).expect("remove");
    assert!(pkg::installed().is_empty());
    assert!(pkg::remove("app", None).is_err());
    let r = pkg::pkg_install("app", Some("^1"), false).expect("pkg_install");
    assert!(r.contains("app 1.0.0"), "{r}");
    pkg::remove("app", None).unwrap();
    pkg::remove("acme/lib-a", None).unwrap();

    // tampered registry file: the hash check refuses it and nothing is installed
    let bad = reg_dir.join("acme/lib-a/1.2.0/data/values.txt");
    std::fs::write(&bad, "a=666").unwrap();
    let e = pkg::install(&["app".to_string()], &[], false).unwrap_err();
    assert!(e.contains("tampered") && e.contains("values.txt"), "{e}");
    assert!(pkg::installed().is_empty(), "a failed install leaves nothing behind");

    // the manifest of a version is what was published
    let m: PkgManifest = reg.manifest("app", &"1.0.0".parse().unwrap()).unwrap();
    assert_eq!(m.deps.get("acme/lib-a").map(String::as_str), Some("^1.0"));

    unsafe {
        std::env::remove_var("OMP_CONFIG_DIR");
        std::env::remove_var("OMP_PKG_REGISTRIES");
    }
    let _ = std::fs::remove_dir_all(&root);
}
