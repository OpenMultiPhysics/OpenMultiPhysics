//! Materials of installed material packages are part of the global material library: `library_materials()` lists the
//! built-in presets and then the package materials (tagged `name@version`, with the tables they refer to),
//! `find_builtin_material` and `unique_material_id` see them, a preset id is never replaced, between packages the
//! newest install wins, install / remove refresh the cached library, and applying a package material to a project
//! brings its tables (existing table names are kept).
//!
//! The package store lives in a scratch folder that only this test's thread uses (`pkg::override_pkg_dir`) and the
//! registry is passed explicitly, so no process-wide environment variable is set and other tests of the binary, which
//! read the user's own store, are not affected. The library cache is keyed on the store's path, so it follows the
//! thread (it is rebuilt when two threads with different stores alternate).
//!
//! Expected values (no simulation): the package table `pkgtest_k_of_t` is linear, `k(250 K) = 14`, `k(350 K) = 16.5`,
//! `k(500 K) = 20` W/(m·K); a material whose conductivity is that table resolves to 16.5 at 350 K once the project
//! has the table, and to the project's own table when it already has one of that name.

use crate::common::*;
use omp::materials::{
    MaterialCategory, MaterialDef, MaterialState, PropLaw, TableAsset, TableExtrap, TableInterp,
    adopt_library_material, adopt_package_material, builtin_materials, export_library_json, find_builtin_material,
    import_library_tables, library_materials, unique_material_id,
};
use omp::pkg::{self, registry};
use std::path::Path;

const TABLE: &str = "pkgtest_k_of_t";

fn k_table(scale: f64) -> TableAsset {
    TableAsset::new_1d(
        TABLE,
        "T",
        "K",
        vec![250.0, 350.0, 500.0],
        vec![14.0 * scale, 16.5 * scale, 20.0 * scale],
        "W/(m·K)",
        TableInterp::Linear,
        TableExtrap::Clamp,
    )
    .unwrap()
}

/// A material of the package: steel-like, with the conductivity read from the package table.
fn alloy(id: &str, rho: f64) -> MaterialDef {
    let mut m = find_builtin_material("steel_s355").expect("steel_s355 preset");
    m.id = id.into();
    m.name = format!("{id} name");
    m.category = MaterialCategory::Custom;
    m.rho = PropLaw::Const(rho);
    m.k_th = PropLaw::Table1D { table: TABLE.into(), var: "T".into() };
    m
}

/// Publishes a material package (`materials.json` with `mats` and the package table) to the registry.
fn publish_materials(root: &Path, reg: &dyn registry::Registry, name: &str, version: &str, mats: &[MaterialDef]) {
    let dir = root.join(format!("src-{}-{version}", name.replace('/', "_")));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("materials.json"), export_library_json(mats, &[k_table(1.0)], false)).unwrap();
    let m = serde_json::json!({"name": name, "version": version, "kind": "material", "description": "test materials", "license": "MIT"});
    std::fs::write(dir.join(pkg::manifest_file()), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    pkg::publish(&dir, reg).expect("publish");
}

/// Removes the scratch folder, also when the test fails.
struct Scratch(std::path::PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn package_materials_join_the_global_library() {
    let root = std::env::temp_dir().join(format!(
        "omp-test-pkg-materials-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    ));
    let reg_dir = root.join("registry");
    std::fs::create_dir_all(&reg_dir).unwrap();
    let spec = format!("dir:{}", reg_dir.display());
    let _scratch = Scratch(root.clone());
    let _store = pkg::override_pkg_dir(root.join("config/pkg"));
    let reg = registry::open(&spec).unwrap();
    let n_presets = builtin_materials().len();

    // nothing installed: the library is the presets, and the package material is unknown
    let lib = library_materials();
    assert_eq!(lib.entries.len(), n_presets);
    assert!(lib.entries.iter().all(|e| e.package.is_none()));
    assert!(find_builtin_material("pkgtest_alloy").is_none());

    // package A: a new material, and one that has the id of a preset (steel_s355) with another density
    let steel_clash = alloy("steel_s355", 1.0);
    publish_materials(&root, &*reg, "acme/alloys", "1.0.0", &[alloy("pkgtest_alloy", 8000.0), steel_clash]);
    pkg::install(&["acme/alloys".to_string()], std::slice::from_ref(&spec), false).expect("install A");

    // the install shows in the cached library at once: presets first, then the package material with its tag and table
    let lib = library_materials();
    assert_eq!(lib.entries.len(), n_presets + 1, "the clashing id adds no second steel_s355");
    assert!(lib.entries[..n_presets].iter().all(|e| e.package.is_none()));
    let e = lib.entries.last().unwrap();
    assert_eq!(e.material.id, "pkgtest_alloy");
    assert_eq!(e.package.as_deref(), Some("acme/alloys@1.0.0"));
    assert_eq!(e.tables.len(), 1);
    assert_eq!(e.tables[0].name, TABLE);
    assert_eq!(e.label(), "pkgtest_alloy name [acme/alloys@1.0.0]");
    assert_eq!(lib.package_of("PKGTEST_ALLOY"), Some("acme/alloys@1.0.0"));
    assert_eq!(lib.package_of("steel_s355"), None, "a preset id is never replaced by a package");
    assert_eq!(lib.tables().len(), 1);

    // lookups by id and by name (case- and punctuation-insensitive), presets unchanged
    let m = find_builtin_material("pkgtest_alloy").expect("package material by id");
    assert_eq!(m.rho, PropLaw::Const(8000.0));
    assert_eq!(find_builtin_material("PkgTest Alloy Name").map(|m| m.id), Some("pkgtest_alloy".to_string()));
    let steel = find_builtin_material("steel_s355").unwrap();
    assert_eq!(steel, builtin_materials().into_iter().find(|m| m.id == "steel_s355").unwrap());
    assert_ne!(steel.rho, PropLaw::Const(1.0));

    // new ids avoid package ids too
    assert_eq!(unique_material_id(&[], "pkgtest_alloy"), "pkgtest_alloy_2");
    assert_eq!(unique_material_id(&[], "pkgtest_free"), "pkgtest_free");

    // applying it to a project brings the table; k(350 K) = 16.5 W/(m·K)
    let mut p = Project::default();
    assert_eq!(import_library_tables(&steel, &mut p.tables), 0, "a preset has no tables");
    assert!(adopt_library_material(&mut p.materials, &mut p.tables, &m));
    assert_eq!(p.materials.len(), 1);
    assert_eq!(p.tables.len(), 1);
    assert_eq!(p.tables[0].name, TABLE);
    let k = p.materials[0].resolve(&MaterialState::at_temp_k(350.0), &p.tables).k_th;
    assert!((k - 16.5).abs() < 1e-9, "k = {k}");
    assert!(!adopt_library_material(&mut p.materials, &mut p.tables, &m), "a material the project has is left alone");

    // GUI pick: a package material is adopted with its table, a preset is not copied
    let mut p = Project::default();
    assert!(!adopt_package_material(&mut p.materials, &mut p.tables, "steel_s355"));
    assert!(p.materials.is_empty() && p.tables.is_empty());
    assert!(adopt_package_material(&mut p.materials, &mut p.tables, "pkgtest_alloy"));
    assert_eq!((p.materials.len(), p.tables.len()), (1, 1));

    // existing table names are kept: the project's own (twice as conducting) table wins
    let mut p = Project::default();
    p.tables.push(k_table(2.0));
    assert!(adopt_library_material(&mut p.materials, &mut p.tables, &m));
    assert_eq!(p.tables.len(), 1);
    let k = p.materials[0].resolve(&MaterialState::at_temp_k(350.0), &p.tables).k_th;
    assert!((k - 33.0).abs() < 1e-9, "k = {k}");

    // the CAD assignment imports the library material with its table too
    let mut p = Project::default();
    p.assemblies.push(omp_cad::AssemblyAsset::new("asm"));
    p.assemblies[0].parts.push(omp_cad::CadPart::new("part_1", "Part 1"));
    let r =
        omp::geom::cad_bridge::assign_material_to_assembly_part(&mut p, 0, "part_1", "pkgtest_alloy").expect("assign");
    assert!(r.imported_to_project);
    assert_eq!(p.materials.len(), 1);
    assert!(p.tables.iter().any(|t| t.name == TABLE));

    // package B (installed later) has the same material id with another density: the newest install wins
    publish_materials(&root, &*reg, "acme/alloys-b", "1.0.0", &[alloy("pkgtest_alloy", 9000.0)]);
    pkg::install(&["acme/alloys-b".to_string()], std::slice::from_ref(&spec), false).expect("install B");
    let lib = library_materials();
    assert_eq!(lib.entries.len(), n_presets + 1);
    assert_eq!(lib.package_of("pkgtest_alloy"), Some("acme/alloys-b@1.0.0"));
    assert_eq!(find_builtin_material("pkgtest_alloy").unwrap().rho, PropLaw::Const(9000.0));

    // removing the newer package brings the older one back, removing both leaves the presets
    pkg::remove("acme/alloys-b", None).expect("remove B");
    assert_eq!(library_materials().package_of("pkgtest_alloy"), Some("acme/alloys@1.0.0"));
    assert_eq!(find_builtin_material("pkgtest_alloy").unwrap().rho, PropLaw::Const(8000.0));
    pkg::remove("acme/alloys", None).expect("remove A");
    assert_eq!(library_materials().entries.len(), n_presets);
    assert!(find_builtin_material("pkgtest_alloy").is_none());
    assert_eq!(unique_material_id(&[], "pkgtest_alloy"), "pkgtest_alloy");
}
