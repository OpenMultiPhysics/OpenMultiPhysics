//! Materials editor API: physics domains of a material, duplicate / unique ids and table names, new user material,
//! library file export / parse / merge, and the tables a material refers to.
//!
//! References are the defining rules in the documentation of each function (no numerical simulation):
//! * `MaterialDef::physics()`: Mechanical when E (or an orthotropic / constitutive model) is set; Thermal when k or cp is
//!   set; Electrical when σ or tan δ is set or εr ≠ 1; Magnetic when μr ≠ 1, a B(H) curve, Br, Steinmetz data or a Curie
//!   temperature is given; Fluid for coolant / phase-change categories; Acoustic when ρ and (E or fluid); Optical when a
//!   refractive index or Sellmeier set is given. Checked on the built-in presets whose data are in the preset library
//!   (S355: σ = 5.88e6 S/m, μr = 200; water: εr = 80.1, n = 1.333; N-BK7: n_d = 1.5168, μr = 1) and on a material
//!   stripped of all properties.
//! * ids and table names stay unique (also against the built-in presets, case-insensitively) by a `_2`, `_3`, ... suffix.
//! * library files: a bundle, a bare array and a single material object all parse; export followed by parse is the identity.

use omp::materials::PhysicsDomain as D;
use omp::materials::{
    MaterialCategory, MaterialDef, MaterialLibraryFile, PhysicsDomain, PropLaw, TableAsset, TableAxis, TableExtrap,
    TableInterp, builtin_materials, export_library_json, find_builtin_material, merge_library, new_user_material,
    parse_library_json, unique_material_id, unique_table_name,
};

fn preset(id: &str) -> MaterialDef {
    find_builtin_material(id).unwrap_or_else(|| panic!("preset {id}"))
}

/// A material with no property defined.
fn bare() -> MaterialDef {
    let mut m = preset("nbk7");
    m.id = "bare".into();
    m.youngs = PropLaw::Const(0.0);
    m.orthotropic = None;
    m.constitutive = None;
    m.k_th = PropLaw::Const(0.0);
    m.cp = PropLaw::Const(0.0);
    m.sigma_el = PropLaw::Const(0.0);
    m.eps_r = PropLaw::Const(1.0);
    m.tan_delta = PropLaw::Const(0.0);
    m.mu_r = PropLaw::Const(1.0);
    m.bh_table = None;
    m.bh_inline = None;
    m.curie_temp = None;
    m.br_remanence = None;
    m.steinmetz = None;
    m.n_refractive = None;
    m.sellmeier = None;
    m
}

fn tbl1(name: &str) -> TableAsset {
    TableAsset::new_1d(
        name,
        "T",
        "K",
        vec![250.0, 350.0, 500.0],
        vec![14.0, 16.5, 20.0],
        "W/(m·K)",
        TableInterp::Linear,
        TableExtrap::Clamp,
    )
    .unwrap()
}

/// A user material that refers to the tables `k_of_t`, `map2` and `bh_curve`.
fn user_material() -> MaterialDef {
    let mut m = preset("steel_s355");
    m.id = "user_alloy".into();
    m.name = "User alloy".into();
    m.category = MaterialCategory::Custom;
    m.k_th = PropLaw::Table1D { table: "k_of_t".into(), var: "T".into() };
    m.eps_r = PropLaw::Table2D { table: "map2".into(), var_x: "T".into(), var_y: "f".into() };
    m.yield_stress = Some(PropLaw::Table1D { table: "k_of_t".into(), var: "T".into() });
    m.bh_table = Some("bh_curve".into());
    m
}

#[test]
fn physics_domains_follow_the_defined_properties() {
    assert_eq!(
        preset("steel_s355").physics(),
        vec![D::Mechanical, D::Thermal, D::Electrical, D::Magnetic, D::Acoustic]
    );
    assert_eq!(
        preset("water_liquid").physics(),
        vec![D::Mechanical, D::Thermal, D::Electrical, D::Fluid, D::Acoustic, D::Optical]
    );
    assert_eq!(preset("nbk7").physics(), vec![D::Mechanical, D::Thermal, D::Electrical, D::Acoustic, D::Optical]);

    let mut m = bare();
    assert_eq!(m.physics(), Vec::<PhysicsDomain>::new(), "a material with no property has no physics");

    // each property switches on exactly its domain
    m.youngs = PropLaw::Const(70e9);
    assert_eq!(m.physics(), vec![D::Mechanical, D::Acoustic], "E with density gives mechanics and acoustics");
    m.youngs = PropLaw::Const(0.0);
    m.cp = PropLaw::Const(900.0);
    assert_eq!(m.physics(), vec![D::Thermal]);
    m.cp = PropLaw::Const(0.0);
    m.eps_r = PropLaw::Const(4.3);
    assert_eq!(m.physics(), vec![D::Electrical], "εr ≠ 1 is an electrical property, εr = 1 is not");
    m.eps_r = PropLaw::Const(1.0);
    m.curie_temp = Some(900.0);
    assert_eq!(m.physics(), vec![D::Magnetic]);
    m.curie_temp = None;
    m.mu_r = PropLaw::Const(1000.0);
    assert_eq!(m.physics(), vec![D::Magnetic]);
    m.mu_r = PropLaw::Const(1.0);
    m.sellmeier = Some([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(m.physics(), vec![D::Optical]);
    m.sellmeier = None;
    m.category = MaterialCategory::CoolantFluid;
    assert_eq!(m.physics(), vec![D::Fluid, D::Acoustic], "a fluid with density is a fluid and an acoustic medium");
}

#[test]
fn unique_ids_avoid_presets_and_existing_materials_case_insensitively() {
    // a preset id is taken
    assert_eq!(unique_material_id(&[], "steel_s355"), "steel_s355_2");
    assert_eq!(unique_material_id(&[], "STEEL_S355"), "STEEL_S355_2");
    assert_eq!(unique_material_id(&[], "free_name"), "free_name");
    assert_eq!(unique_material_id(&[], "  free_name  "), "free_name", "surrounding blanks are dropped");
    assert_eq!(unique_material_id(&[], "   "), "material", "an empty base falls back to 'material'");

    let mk = |id: &str| {
        let mut m = bare();
        m.id = id.into();
        m
    };
    let existing = vec![mk("free_name"), mk("Free_Name_2")];
    assert_eq!(unique_material_id(&existing, "free_name"), "free_name_3");
    assert_eq!(unique_material_id(&existing, "FREE_NAME"), "FREE_NAME_3");
    assert_eq!(unique_material_id(&existing, "other"), "other");

    // every preset id is taken, whatever the suffix chain
    for p in builtin_materials() {
        let id = unique_material_id(&[], &p.id);
        assert_ne!(id.to_lowercase(), p.id.to_lowercase(), "{}: preset id was reused", p.id);
    }
}

#[test]
fn unique_table_names_avoid_existing_tables_case_insensitively() {
    assert_eq!(unique_table_name(&[], "k_of_t"), "k_of_t");
    assert_eq!(unique_table_name(&[], "  "), "table");
    let tabs = vec![tbl1("k_of_t")];
    assert_eq!(unique_table_name(&tabs, "k_of_t"), "k_of_t_2");
    assert_eq!(unique_table_name(&tabs, "K_OF_T"), "K_OF_T_2");
    assert_eq!(unique_table_name(&tabs, "cp_of_t"), "cp_of_t");
    let tabs = vec![tbl1("k_of_t"), tbl1("k_of_t_2")];
    assert_eq!(unique_table_name(&tabs, "k_of_t"), "k_of_t_3");
}

#[test]
fn new_user_material_is_a_fresh_custom_copy_of_a_preset() {
    let first = builtin_materials().remove(0);
    let m = new_user_material(&[]);
    assert_eq!(m.id, "user_material");
    assert_eq!(m.name, "New material");
    assert_eq!(m.category, MaterialCategory::Custom);
    assert!(m.description.is_empty());
    assert_eq!(m.rho, first.rho, "the properties are those of the first preset");
    assert_eq!(m.youngs, first.youngs);
    assert!(find_builtin_material(&m.id).is_none(), "the id must not collide with a preset");

    let m2 = new_user_material(&[m.clone()]);
    assert_eq!(m2.id, "user_material_2");
    let m3 = new_user_material(&[m, m2]);
    assert_eq!(m3.id, "user_material_3");
}

#[test]
fn duplicate_copies_everything_under_a_new_id_and_name() {
    let s = preset("steel_s355");
    let d = s.duplicate(&[]);
    assert_eq!(d.id, "steel_s355_copy");
    assert_eq!(d.name, "Structural Steel S355 (copy)");
    let mut same = d.clone();
    same.id = s.id.clone();
    same.name = s.name.clone();
    assert_eq!(same, s, "a duplicate differs from the original in id and name only");

    let d2 = s.duplicate(&[d.clone()]);
    assert_eq!(d2.id, "steel_s355_copy_2");
    let d3 = d.duplicate(&[d.clone(), d2.clone()]);
    assert_eq!(d3.id, "steel_s355_copy_copy");
    assert_eq!(d3.name, "Structural Steel S355 (copy) (copy)");
}

#[test]
fn referenced_tables_lists_each_table_once_in_property_order() {
    assert!(preset("steel_s355").referenced_tables().is_empty(), "presets carry their curves inline");
    assert_eq!(user_material().referenced_tables(), vec!["k_of_t".to_string(), "map2".into(), "bh_curve".into()]);
}

#[test]
fn library_export_then_parse_is_the_identity_and_includes_only_used_tables() {
    let m = user_material();
    let tables = vec![tbl1("K_OF_T"), tbl1("unused"), tbl1("bh_curve")];
    let text = export_library_json(&[m.clone()], &tables, false);
    let f = parse_library_json(&text).expect("parse export");
    assert_eq!(f.kind, "omp-material-library");
    assert_eq!(f.format, 5, "library files are written as format 5 (appearance fields)");
    assert_eq!(f.materials, vec![m.clone()]);
    let names: Vec<&str> = f.tables.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(
        names,
        vec!["K_OF_T", "bh_curve"],
        "referenced tables (case-insensitive match), not the unused one; 'map2' does not exist"
    );

    // backup: every table
    let all = parse_library_json(&export_library_json(&[m.clone()], &tables, true)).unwrap();
    assert_eq!(all.tables, tables);
    assert_eq!(all.materials, vec![m]);

    // several materials, none using a table
    let a = preset("steel_s355");
    let b = preset("water_liquid");
    let f = parse_library_json(&export_library_json(&[a.clone(), b.clone()], &tables, false)).unwrap();
    assert_eq!(f.materials, vec![a, b]);
    assert!(f.tables.is_empty());
}

#[test]
fn parse_accepts_bundle_bare_array_single_material_and_table_only_bundle() {
    let a = preset("steel_s355");
    let b = preset("water_liquid");

    let arr = parse_library_json(&serde_json::to_string(&vec![a.clone(), b.clone()]).unwrap()).expect("bare array");
    assert_eq!(arr.materials, vec![a.clone(), b.clone()]);
    assert!(arr.tables.is_empty() && arr.kind.is_empty());

    let one = parse_library_json(&serde_json::to_string(&a).unwrap()).expect("single material");
    assert_eq!(one.materials, vec![a.clone()]);

    let bundle = MaterialLibraryFile { kind: "x".into(), format: 4, materials: vec![a], tables: vec![tbl1("t1")] };
    let back = parse_library_json(&serde_json::to_string(&bundle).unwrap()).expect("bundle");
    assert_eq!(back, bundle);

    let only_tables =
        parse_library_json(&serde_json::json!({ "tables": [tbl1("t1")] }).to_string()).expect("tables only");
    assert!(only_tables.materials.is_empty());
    assert_eq!(only_tables.tables.len(), 1);
}

#[test]
fn parse_rejects_bad_input() {
    assert!(parse_library_json("not json").unwrap_err().starts_with("not valid JSON"));
    assert!(parse_library_json("42").is_err(), "a number is neither a library nor a material");
    assert!(parse_library_json("[]").is_err(), "an empty library has no content");
    assert!(parse_library_json("{\"materials\": [], \"tables\": []}").is_err());
    assert!(parse_library_json("{\"unrelated\": 1}").is_err(), "an object without material fields is not a material");

    // a table with a descending axis fails validation
    let bad = TableAsset {
        name: "bad".into(),
        description: String::new(),
        axes: vec![TableAxis { name: "x".into(), unit: String::new(), coords: vec![1.0, 0.0] }],
        values: vec![1.0, 2.0],
        value_unit: String::new(),
        interp: Default::default(),
        extrap: Default::default(),
    };
    let text = serde_json::json!({ "tables": [bad] }).to_string();
    let e = parse_library_json(&text).unwrap_err();
    assert!(e.contains("ascending"), "{e}");
}

#[test]
fn merge_adds_renames_or_overwrites_materials_and_tables() {
    let mut a = user_material();
    a.name = "original".into();
    let mut a2 = a.clone();
    a2.name = "replacement".into();
    let t_old = tbl1("k_of_t");
    let mut t_new = tbl1("K_OF_T");
    t_new.values = vec![1.0, 2.0, 3.0];

    // into an empty project
    let (mut mats, mut tabs) = (vec![], vec![]);
    let file = MaterialLibraryFile { materials: vec![a.clone()], tables: vec![t_old.clone()], ..Default::default() };
    assert_eq!(merge_library(&mut mats, &mut tabs, file, false), (1, 0));
    assert_eq!(mats, vec![a.clone()]);
    assert_eq!(tabs, vec![t_old.clone()]);

    // same id, no overwrite: kept and the import is added under a new id; the table (same name, other case) is kept
    let file = MaterialLibraryFile { materials: vec![a2.clone()], tables: vec![t_new.clone()], ..Default::default() };
    assert_eq!(merge_library(&mut mats, &mut tabs, file, false), (1, 0));
    assert_eq!(mats.len(), 2);
    assert_eq!(mats[0].name, "original");
    assert_eq!(mats[1].id, "user_alloy_2");
    assert_eq!(mats[1].name, "replacement");
    assert_eq!(tabs, vec![t_old.clone()], "an existing table is not replaced without overwrite");

    // overwrite: replaced in place, no new entry
    let file = MaterialLibraryFile { materials: vec![a2.clone()], tables: vec![t_new.clone()], ..Default::default() };
    assert_eq!(merge_library(&mut mats, &mut tabs, file, true), (0, 1));
    assert_eq!(mats.len(), 2);
    assert_eq!(mats[0], a2);
    assert_eq!(tabs, vec![t_new], "overwrite replaces the table of the same name");
}

#[test]
fn export_import_roundtrip_through_merge_reproduces_the_project_assets() {
    let m = user_material();
    let tables = vec![tbl1("k_of_t"), tbl1("bh_curve")];
    let text = export_library_json(&[m.clone()], &tables, false);
    let file = parse_library_json(&text).unwrap();
    let (mut mats, mut tabs) = (vec![], vec![]);
    let (added, replaced) = merge_library(&mut mats, &mut tabs, file, false);
    assert_eq!((added, replaced), (1, 0));
    assert_eq!(mats, vec![m]);
    assert_eq!(tabs, tables);
}
