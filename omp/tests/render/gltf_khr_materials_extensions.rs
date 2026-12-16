//! glTF export of material appearances (`gltf_export::write_glb`): transmission, index of refraction, emission and textures are
//! written with the Khronos extensions, only the extensions a material uses are declared, and the binary container is valid.
//!
//! References (Khronos glTF 2.0 specification and ratified extensions):
//! * `KHR_materials_transmission`: `transmissionFactor`, written when the material transmits; an `alphaMode` BLEND of a
//!   transmissive material is dropped (transmission replaces coverage, writing both would dim the object twice).
//! * `KHR_materials_ior`: `ior`, whose default is 1.5, so it is declared only for a material whose index differs from 1.5.
//! * `KHR_materials_emissive_strength`: `emissiveStrength`, default 1, declared only for an emissive material whose strength is
//!   not 1 (a strength on a black emission does nothing and is not written); `emissiveFactor` holds the emitted color.
//! * `extensionsUsed` lists every extension that appears in the file and nothing else (no duplicates); a default material
//!   uses none, and then the document has no `extensionsUsed`, `images`, `textures` or `samplers` at all.
//! * Container (glTF 2.0 section 4): header magic `glTF` (0x46546C67), version 2, total length, then a JSON chunk (type
//!   0x4E4F534A, length a multiple of 4) and a BIN chunk (type 0x004E4942, a multiple of 4 long, at most 3 bytes longer
//!   than `buffers[0].byteLength`). Every buffer view lies inside the buffer, every accessor's count times element size is the
//!   length of its view, `POSITION` has `min` and `max` equal to the extremes of the positions, an embedded image is the
//!   given PNG bytes at a 4-byte aligned offset, image and texture indices are in range, and one image used twice is stored once.
//! * Textured meshes without texture coordinates get a box projection: for a quad in the plane z = 0 with normal +z the
//!   coordinates are (x, y) / uv_scale (tile size 0.1 m: a 0.2 m quad spans 0 to 2), the vertex count does not change.
//! Numbers are written as f32; tolerance 1e-5 for the projected coordinates (the rounding of 0.2 / 0.1 in single precision).

use crate::util::*;
use image::{ExtendedColorType, ImageEncoder};
use omp::gltf_export::{GlbImage, GlbMaterial, GlbMesh, GlbScene, GlbTextures, write_glb};
use omp::materials::UvMode;
use serde_json::Value as Json;
use std::sync::Arc;

fn png(seed: u8) -> Vec<u8> {
    let px: Vec<u8> = (0..4 * 4 * 4).map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed)).collect();
    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new(&mut out).write_image(&px, 4, 4, ExtendedColorType::Rgba8).expect("encode");
    out
}

fn image_of(name: &str, seed: u8) -> Arc<GlbImage> {
    Arc::new(GlbImage { name: name.to_string(), mime: "image/png", bytes: png(seed) })
}

fn quad(name: &str, uvs: bool, material: GlbMaterial) -> GlbMesh {
    GlbMesh {
        name: name.to_string(),
        positions: vec![[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.2, 0.0], [0.0, 0.2, 0.0]],
        normals: vec![],
        colors: vec![],
        indices: vec![0, 1, 2, 0, 2, 3],
        uvs: if uvs { vec![[0.0, 1.0], [0.5, 1.0], [0.5, 0.0], [0.0, 0.0]] } else { vec![] },
        material,
        morph_frames: vec![],
    }
}

fn mat(name: &str) -> GlbMaterial {
    GlbMaterial { name: name.to_string(), ..Default::default() }
}

fn u32le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// The JSON document and the BIN chunk of a GLB, after checking the container.
fn container(glb: &[u8]) -> (Json, Vec<u8>) {
    assert_eq!(u32le(glb, 0), 0x4654_6C67, "magic 'glTF'");
    assert_eq!(u32le(glb, 4), 2, "version");
    assert_eq!(u32le(glb, 8) as usize, glb.len(), "total length");
    let jl = u32le(glb, 12) as usize;
    assert_eq!(u32le(glb, 16), 0x4E4F_534A, "first chunk is JSON");
    assert_eq!(jl % 4, 0, "JSON chunk length is padded to 4 bytes");
    let json: Json = serde_json::from_slice(&glb[20..20 + jl]).expect("the JSON chunk parses");
    let at = 20 + jl;
    assert_eq!(u32le(glb, at + 4), 0x004E_4942, "second chunk is BIN");
    let bl = u32le(glb, at) as usize;
    assert_eq!(bl % 4, 0, "BIN chunk length is padded to 4 bytes");
    assert_eq!(at + 8 + bl, glb.len(), "no bytes after the BIN chunk");
    let declared = json["buffers"][0]["byteLength"].as_u64().expect("buffer length") as usize;
    assert!(bl >= declared && bl - declared <= 3, "BIN chunk {bl} bytes, buffer {declared}");
    (json, glb[at + 8..at + 8 + bl].to_vec())
}

fn checks_of_views_and_accessors(j: &Json, bin: &[u8]) {
    let views = arr(&j["bufferViews"]);
    for (i, v) in views.iter().enumerate() {
        let (o, l) = (v["byteOffset"].as_u64().unwrap() as usize, v["byteLength"].as_u64().unwrap() as usize);
        assert!(o + l <= bin.len(), "buffer view {i} ({o} + {l}) leaves the buffer of {} bytes", bin.len());
        assert_eq!(o % 4, 0, "buffer view {i} is not 4-byte aligned");
    }
    for (i, a) in arr(&j["accessors"]).iter().enumerate() {
        let v = &views[a["bufferView"].as_u64().unwrap() as usize];
        let n = match a["type"].as_str().unwrap() {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            other => panic!("accessor {i}: type {other}"),
        };
        assert!(matches!(a["componentType"].as_u64(), Some(5126 | 5125)), "accessor {i}: component type");
        assert_eq!(
            a["count"].as_u64().unwrap() as usize * n * 4,
            v["byteLength"].as_u64().unwrap() as usize,
            "accessor {i}: count x element size vs its view"
        );
    }
}

fn floats(j: &Json, bin: &[u8], acc: u64) -> Vec<f32> {
    let a = &j["accessors"][acc as usize];
    let v = &j["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
    let (o, l) = (v["byteOffset"].as_u64().unwrap() as usize, v["byteLength"].as_u64().unwrap() as usize);
    bin[o..o + l].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn ext_names(m: &Json) -> Vec<String> {
    let mut k: Vec<String> =
        m.get("extensions").and_then(|e| e.as_object()).map(|o| o.keys().cloned().collect()).unwrap_or_default();
    k.sort();
    k
}

#[test]
fn glb_declares_only_the_khr_material_extensions_it_uses() {
    // ---- a default material uses none of them
    let plain = GlbScene {
        name: "plain".into(),
        meshes: vec![quad("plain", false, GlbMaterial::default())],
        ..Default::default()
    };
    let glb = write_glb(&plain).expect("write plain");
    let (j, bin) = container(&glb);
    checks_of_views_and_accessors(&j, &bin);
    for key in ["extensionsUsed", "images", "textures", "samplers"] {
        assert!(j.get(key).is_none(), "a default material must not produce '{key}': {}", j[key]);
    }
    let m0 = &j["materials"][0];
    assert!(
        m0.get("extensions").is_none() && m0.get("emissiveFactor").is_none() && m0.get("alphaMode").is_none(),
        "{m0}"
    );

    // ---- five materials: default, clear, lamp, textured with UVs, blended
    let albedo = image_of("albedo.png", 1);
    let normal = image_of("normal.png", 2);
    let glass = GlbMaterial { transmission: 0.8, alpha_blend: true, ..mat("glass") };
    let lamp = GlbMaterial {
        ior: 1.33,
        emissive: [1.0, 0.5, 0.0],
        emissive_strength: 4.0,
        textures: GlbTextures { base_color: Some(albedo.clone()), ..Default::default() },
        uv_mode: UvMode::Auto,
        uv_scale: 0.1,
        ..mat("lamp")
    };
    let painted = GlbMaterial {
        emissive_strength: 7.0,
        textures: GlbTextures { base_color: Some(albedo.clone()), normal: Some(normal.clone()), ..Default::default() },
        ..mat("painted")
    };
    let blended = GlbMaterial { alpha_blend: true, ..mat("blended") };
    let scene = GlbScene {
        name: "materials".into(),
        meshes: vec![
            quad("plain", false, mat("plain")),
            quad("glass", false, glass),
            quad("lamp", false, lamp),
            quad("painted", true, painted),
            quad("blended", false, blended),
        ],
        ..Default::default()
    };
    let glb = write_glb(&scene).expect("write");
    let (j, bin) = container(&glb);
    checks_of_views_and_accessors(&j, &bin);

    let mut used: Vec<String> = arr(&j["extensionsUsed"]).iter().map(|v| v.as_str().unwrap().to_string()).collect();
    used.sort();
    assert_eq!(
        used,
        ["KHR_materials_emissive_strength", "KHR_materials_ior", "KHR_materials_transmission"],
        "extensionsUsed (sorted, without duplicates)"
    );

    let mats = arr(&j["materials"]);
    assert_eq!(mats.len(), 5);
    assert!(ext_names(&mats[0]).is_empty(), "plain: {}", mats[0]);
    // clear: transmission only (index 1.5 is the default; the blend of a transmissive material is dropped)
    assert_eq!(ext_names(&mats[1]), ["KHR_materials_transmission"], "glass: {}", mats[1]);
    assert!(
        (mats[1]["extensions"]["KHR_materials_transmission"]["transmissionFactor"].as_f64().unwrap() - 0.8).abs()
            < 1e-6
    );
    assert!(mats[1].get("alphaMode").is_none(), "a transmissive material must not also be alpha blended: {}", mats[1]);
    // lamp: index 1.33, strength 4 with the emitted color
    assert_eq!(ext_names(&mats[2]), ["KHR_materials_emissive_strength", "KHR_materials_ior"], "lamp: {}", mats[2]);
    assert!((mats[2]["extensions"]["KHR_materials_ior"]["ior"].as_f64().unwrap() - 1.33).abs() < 1e-6);
    assert!(
        (mats[2]["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"].as_f64().unwrap() - 4.0).abs()
            < 1e-6
    );
    let ef: Vec<f64> = arr(&mats[2]["emissiveFactor"]).iter().map(|v| v.as_f64().unwrap()).collect();
    assert_eq!(ef, [1.0, 0.5, 0.0], "emissiveFactor");
    // painted: a strength on a black emission is not written
    assert!(ext_names(&mats[3]).is_empty() && mats[3].get("emissiveFactor").is_none(), "painted: {}", mats[3]);
    assert_eq!(mats[4]["alphaMode"], "BLEND", "blended: {}", mats[4]);
    assert!(ext_names(&mats[4]).is_empty());

    // ---- textures: two distinct images (the shared one is stored once), all indices in range, bytes as given
    let (images, textures) = (arr(&j["images"]), arr(&j["textures"]));
    assert_eq!((images.len(), textures.len()), (2, 2), "one image used by two materials is stored once");
    assert_eq!(arr(&j["samplers"]).len(), 1);
    let expect = [albedo.bytes.clone(), normal.bytes.clone()];
    for (i, im) in images.iter().enumerate() {
        assert_eq!(im["mimeType"], "image/png");
        let v = &j["bufferViews"][im["bufferView"].as_u64().unwrap() as usize];
        let (o, l) = (v["byteOffset"].as_u64().unwrap() as usize, v["byteLength"].as_u64().unwrap() as usize);
        assert_eq!(&bin[o..o + l], &expect[i][..], "image {i}: the embedded bytes are not the PNG that was given");
        assert!(v.get("target").is_none(), "an image view has no target");
    }
    for t in textures {
        assert!(
            (t["source"].as_u64().unwrap() as usize) < images.len() && (t["sampler"].as_u64().unwrap() as usize) < 1
        );
    }
    let tex_of = |m: &Json, path: &[&str]| -> usize {
        let mut v = m;
        for p in path {
            v = &v[*p];
        }
        let t = v["index"].as_u64().unwrap_or_else(|| panic!("no texture at {path:?} in {m}")) as usize;
        assert!(t < textures.len(), "texture index {t} out of range");
        t
    };
    let base_lamp = tex_of(&mats[2], &["pbrMetallicRoughness", "baseColorTexture"]);
    let base_painted = tex_of(&mats[3], &["pbrMetallicRoughness", "baseColorTexture"]);
    assert_eq!(base_lamp, base_painted, "the two materials use the same albedo texture object");
    assert_ne!(tex_of(&mats[3], &["normalTexture"]), base_painted);
    assert!(mats[0]["pbrMetallicRoughness"].get("baseColorTexture").is_none());

    // ---- positions: min and max are the extremes of the vertices
    for (m, mesh) in arr(&j["meshes"]).iter().enumerate() {
        let a = &j["accessors"][mesh["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize];
        let (lo, hi): (Vec<f64>, Vec<f64>) = (
            arr(&a["min"]).iter().map(|v| v.as_f64().unwrap()).collect(),
            arr(&a["max"]).iter().map(|v| v.as_f64().unwrap()).collect(),
        );
        assert_eq!(
            (lo, hi),
            (vec![0.0, 0.0, 0.0], vec![0.2f32 as f64, 0.2f32 as f64, 0.0]),
            "mesh {m}: POSITION bounds"
        );
    }

    // ---- texture coordinates: projected for the textured quad without UVs, the given ones where there are UVs
    let attrs = |m: usize| &j["meshes"][m]["primitives"][0]["attributes"];
    let lamp_pos = floats(&j, &bin, attrs(2)["POSITION"].as_u64().unwrap());
    let lamp_uv = floats(&j, &bin, attrs(2)["TEXCOORD_0"].as_u64().unwrap());
    assert_eq!((lamp_pos.len(), lamp_uv.len()), (12, 8), "four vertices, one coordinate pair each");
    for k in 0..4 {
        let (x, y) = (lamp_pos[3 * k], lamp_pos[3 * k + 1]);
        let (u, v) = (lamp_uv[2 * k], lamp_uv[2 * k + 1]);
        assert!(
            (u - x / 0.1).abs() < 1e-5 && (v - y / 0.1).abs() < 1e-5,
            "vertex {k} at ({x}, {y}) got the coordinates ({u}, {v}), expected ({}, {})",
            x / 0.1,
            y / 0.1
        );
    }
    let painted_uv = floats(&j, &bin, attrs(3)["TEXCOORD_0"].as_u64().unwrap());
    assert_eq!(painted_uv, [0.0, 1.0, 0.5, 1.0, 0.5, 0.0, 0.0, 0.0], "the UVs of a mesh that has them are kept");
    assert!(
        attrs(0).get("TEXCOORD_0").is_none() && attrs(1).get("TEXCOORD_0").is_none(),
        "untextured meshes need no coordinates"
    );
}
