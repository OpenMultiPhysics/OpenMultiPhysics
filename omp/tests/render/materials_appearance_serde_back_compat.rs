//! Material appearances (`materials::MaterialAppearance`): files written before transmission, index of refraction, emission and
//! texture maps existed read with the defaults of those features, an appearance that does not use them is written without
//! their keys (so old readers and file diffs do not change), and one that does use them round-trips exactly. Also the texture
//! path resolution, the defaults per material, and the appearances of the components of a project.
//!
//! References:
//! * The serialization contract is the one documented on the type: new keys are optional in files and omitted at their default
//!   (`transmission` 0, `ior` 1.5, `emissive` black, `emissive_strength` 1, no maps, `uv_mode` auto, `uv_scale` 0.1 m).
//! * Index of refraction at 589 nm (sodium D line), the values every optics reference lists: water 1.333 (Hecht, *Optics*, 5th
//!   ed., Table 4.1: 1.333 at 20 C), PMMA 1.49, polycarbonate 1.585, fused silica 1.458, BK7-type crown glass 1.517 (refractiveindex.info),
//!   CaF2 1.434, crystal quartz (ordinary ray) 1.544, ordinary window glass about 1.5, air 1.0003. A clear dielectric has
//!   transmission 1 and a metal has none. The appearance tables hold these numbers to 4 digits, so the tolerance is 1e-6 (the
//!   f32 representation of the table value).
//! * Texture lookup: an absolute path is used only when the file exists, a relative path only against the given folder and
//!   only when that file exists, a blank path never.

use crate::common::demo_id;
use crate::util::*;
use omp::materials::{
    MaterialAppearance, MaterialCategory, TextureMaps, UvMode, component_appearances, default_appearance_for,
    new_user_material, resolve_appearance, resolve_texture,
};
use omp::model::Value;
use serde_json::{Value as Json, json};

fn keys(v: &Json) -> Vec<String> {
    let mut k: Vec<String> = v.as_object().unwrap_or_else(|| panic!("not an object: {v}")).keys().cloned().collect();
    k.sort();
    k
}

fn sorted(list: &[&str]) -> Vec<String> {
    let mut v: Vec<String> = list.iter().map(|s| s.to_string()).collect();
    v.sort();
    v
}

#[test]
fn appearance_files_stay_compatible_and_the_defaults_are_the_physical_ones() {
    // ---- an old file (four keys) reads with the defaults of the new features
    let old: MaterialAppearance =
        serde_json::from_value(json!({"color": [10, 20, 30, 255], "metallic": 0.5, "roughness": 0.2, "opacity": 0.8}))
            .expect("old file");
    assert_eq!((old.color, old.metallic, old.roughness, old.opacity), ([10, 20, 30, 255], 0.5, 0.2, 0.8));
    assert_eq!((old.transmission, old.ior, old.emissive, old.emissive_strength), (0.0, 1.5, [0, 0, 0], 1.0));
    assert!(old.maps.is_empty(), "no maps in an old file");
    assert_eq!((old.uv_mode, old.uv_scale), (UvMode::Auto, 0.1));
    // an empty object is valid too: every key is optional
    let empty: MaterialAppearance = serde_json::from_value(json!({})).expect("empty object");
    assert_eq!(
        (empty.color, empty.roughness, empty.opacity, empty.transmission, empty.ior),
        ([176, 186, 198, 255], 0.45, 1.0, 0.0, 1.5)
    );

    // ---- an appearance without the new features is written with the four old keys only
    let plain = MaterialAppearance::default();
    assert_eq!(
        keys(&serde_json::to_value(&plain).unwrap()),
        sorted(&["color", "metallic", "roughness", "opacity"]),
        "default appearance"
    );
    // writing and reading it again changes nothing
    let again: MaterialAppearance = serde_json::from_str(&serde_json::to_string(&old).unwrap()).unwrap();
    assert_eq!(again, old);

    // each new feature adds its own keys and nothing else
    let with = |f: &dyn Fn(&mut MaterialAppearance)| {
        let mut a = MaterialAppearance::default();
        f(&mut a);
        keys(&serde_json::to_value(&a).unwrap())
    };
    let base = ["color", "metallic", "roughness", "opacity"];
    let plus = |extra: &[&str]| sorted(&[&base[..], extra].concat());
    assert_eq!(with(&|a| a.transmission = 0.5), plus(&["transmission"]));
    assert_eq!(with(&|a| a.ior = 1.333), plus(&["ior"]));
    assert_eq!(with(&|a| a.ior = 1.5), plus(&[]), "ior 1.5 is the default and is omitted");
    assert_eq!(with(&|a| a.emissive = [0, 10, 0]), plus(&["emissive"]));
    assert_eq!(with(&|a| a.emissive_strength = 4.0), plus(&["emissive_strength"]));
    assert_eq!(with(&|a| a.uv_mode = UvMode::Triplanar), plus(&["uv_mode"]));
    assert_eq!(with(&|a| a.uv_scale = 0.25), plus(&["uv_scale"]));
    assert_eq!(with(&|a| a.maps.normal = Some("n.png".into())), plus(&["maps"]));
    let mut mapped = MaterialAppearance::default();
    mapped.maps.base_color = Some("albedo.png".into());
    assert_eq!(
        keys(&serde_json::to_value(&mapped).unwrap()["maps"]),
        sorted(&["base_color"]),
        "only the maps that are set are written"
    );

    // ---- a full appearance round-trips exactly
    let full = MaterialAppearance {
        color: [200, 100, 50, 128],
        metallic: 0.25,
        roughness: 0.125,
        opacity: 0.5,
        transmission: 0.75,
        ior: 1.33,
        emissive: [255, 128, 0],
        emissive_strength: 3.5,
        maps: TextureMaps {
            base_color: Some("a.png".into()),
            normal: Some("sub/n.png".into()),
            roughness_metallic: Some("rm.png".into()),
            opacity: Some("o.png".into()),
        },
        uv_mode: UvMode::Uv,
        uv_scale: 0.5,
        hapke: None,
    };
    let back: MaterialAppearance = serde_json::from_str(&serde_json::to_string_pretty(&full).unwrap()).unwrap();
    assert_eq!(back, full);

    // ---- texture paths
    let dir = out_dir("materials_appearance_serde_back_compat");
    std::fs::create_dir_all(dir.join("maps")).unwrap();
    std::fs::write(dir.join("maps").join("albedo.png"), b"x").unwrap();
    std::fs::write(dir.join("abs.png"), b"x").unwrap();
    let abs = dir.join("abs.png");
    assert_eq!(resolve_texture(abs.to_str().unwrap(), None), Some(abs.clone()), "an absolute path that exists");
    assert_eq!(
        resolve_texture(abs.to_str().unwrap(), Some(&dir.join("elsewhere"))),
        Some(abs.clone()),
        "an absolute path ignores the folder"
    );
    assert_eq!(
        resolve_texture(dir.join("gone.png").to_str().unwrap(), None),
        None,
        "an absolute path that does not exist"
    );
    assert_eq!(
        resolve_texture("maps/albedo.png", Some(&dir)),
        Some(dir.join("maps/albedo.png")),
        "relative to the folder of the model"
    );
    assert_eq!(
        resolve_texture("  maps/albedo.png  ", Some(&dir)),
        Some(dir.join("maps/albedo.png")),
        "surrounding blanks are ignored"
    );
    assert_eq!(resolve_texture("maps/albedo.png", None), None, "a relative path needs the folder");
    assert_eq!(resolve_texture("maps/none.png", Some(&dir)), None, "a relative path to a missing file");
    assert_eq!(resolve_texture("maps", Some(&dir)), None, "a folder is not a texture");
    assert_eq!((resolve_texture("", Some(&dir)), resolve_texture("   ", Some(&dir))), (None, None));

    // ---- defaults per material: clear dielectrics refract with their index, metals do not transmit
    for (id, n) in [
        ("water", 1.333),
        ("glass", 1.5),
        ("pmma", 1.49),
        ("polycarbonate", 1.585),
        ("fused_silica", 1.458),
        ("nbk7", 1.517),
        ("caf2", 1.434),
        ("quartz", 1.544),
        ("air", 1.0003),
    ] {
        let a = default_appearance_for(id, MaterialCategory::Custom);
        assert_eq!(a.transmission, 1.0, "{id}: a clear dielectric transmits");
        assert!((a.ior as f64 - n).abs() < 1e-6, "{id}: index of refraction {} vs {n}", a.ior);
    }
    for id in ["steel_1018", "copper", "aluminum_6061", "titanium_ti64"] {
        let a = default_appearance_for(id, MaterialCategory::Custom);
        assert_eq!(a.transmission, 0.0, "{id}: a metal does not transmit");
        assert!(a.metallic >= 0.8, "{id}: metallic {}", a.metallic);
    }
    // the category decides when the name says nothing
    let optical = default_appearance_for("my_lens", MaterialCategory::OpticalGlass);
    assert_eq!((optical.transmission, optical.ior), (1.0, 1.5));
    let coolant = default_appearance_for("my_fluid", MaterialCategory::CoolantFluid);
    assert!(coolant.transmission == 1.0 && (coolant.ior - 1.35).abs() < 1e-6, "coolant {coolant:?}");
    let alloy = default_appearance_for("my_alloy", MaterialCategory::StructuralAlloy);
    assert!(alloy.transmission == 0.0 && alloy.metallic >= 0.8);

    // ---- the appearances of the components of a project
    let mut p = demo_id("fourbar");
    assert!(p.components.len() >= 4, "the example has {} components", p.components.len());
    for c in &mut p.components {
        c.material = None;
        for key in ["material", "mat", "material_id"] {
            c.params.remove(key);
        }
    }
    let mut slab = new_user_material(&p.materials);
    slab.id = "test_glass_slab".into();
    slab.appearance = Some(MaterialAppearance {
        transmission: 0.7,
        ior: 1.33,
        emissive: [0, 255, 0],
        emissive_strength: 2.5,
        ..Default::default()
    });
    p.materials.push(slab);
    p.components[0].material = Some("test_glass_slab".into());
    p.components[1].params.insert("mat".into(), Value::Text("TEST_GLASS_SLAB".into()));
    p.components[2].material = Some("   ".into());
    let apps = component_appearances(&p);
    let (id0, id1, id2, id3) = (p.components[0].id, p.components[1].id, p.components[2].id, p.components[3].id);
    assert_eq!(
        apps.len(),
        2,
        "only the components that name a material have an appearance: {:?}",
        apps.keys().collect::<Vec<_>>()
    );
    for id in [id0, id1] {
        let a = apps.get(&id).unwrap_or_else(|| panic!("component {id} has no appearance"));
        assert_eq!(
            (a.transmission, a.ior, a.emissive, a.emissive_strength),
            (0.7, 1.33, [0, 255, 0], 2.5),
            "component {id}"
        );
    }
    assert!(!apps.contains_key(&id2) && !apps.contains_key(&id3), "blank or missing material");
    // a name that no material has gives the default appearance, not an error
    assert_eq!(resolve_appearance(&p.materials, "no_such_material_xyz"), MaterialAppearance::default());
    assert_eq!(resolve_appearance(&p.materials, "test_glass_slab").transmission, 0.7);
}
