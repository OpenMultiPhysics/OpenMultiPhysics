//! OpenEXR output of the exporter (`render::export::write_exr` / `read_exr`): an image written with 32-bit float channels
//! comes back bit for bit, and the file holds exactly the layers that were asked for.
//!
//! Reference: OpenEXR stores `FLOAT` channels as 4 raw bytes per sample and its ZIP / RLE / PIZ-less lossless compressions
//! are bytewise reversible (OpenEXR technical introduction, "Compression": the lossy methods are PXR24 for 32-bit floats
//! to 24 bits and B44 / DWA for halves; the exporter uses a lossless one), so every sample must survive exactly, including
//! subnormals, negative values, +infinity (a missed pixel's depth) and NaN (a pixel without a field value). NaN is compared
//! as "is NaN" because its payload is not part of the contract. The file starts with the magic number 20000630
//! (`76 2f 31 01`) of the format. The layer names are the ones of the documentation of `Aovs`: `albedo.R/G/B`,
//! `normal.X/Y/Z`, `depth.Z`, `value.V` next to `R G B A`.
//!
//! The test uses a 19 x 37 image of values that a renderer produces (radiance far above 1, tiny values, signed normals)
//! so that the image spans more than one block of scanlines of the compressors. No tolerance: equality of the bits.

use crate::util::*;
use omp::render::export::{Aovs, read_exr, write_exr};
use omp::render::pt::PtAux;

const W: usize = 19;
const H: usize = 37;

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

fn names(chans: &[(String, Vec<f32>)]) -> Vec<String> {
    let mut n: Vec<String> = chans.iter().map(|c| c.0.clone()).collect();
    n.sort();
    n
}

fn sorted(list: &[&str]) -> Vec<String> {
    let mut v: Vec<String> = list.iter().map(|s| s.to_string()).collect();
    v.sort();
    v
}

#[test]
fn exr_round_trip_is_bit_exact_and_holds_only_the_requested_layers() {
    let n = W * H;
    let mut rng = Rng::new(20_000_630);
    let rgba: Vec<f32> = (0..4 * n)
        .map(|i| match i % 4 {
            3 => (rng.f() as f32).round(),
            _ => match i % 17 {
                0 => 1.0e-40, // subnormal
                1 => -(rng.f() as f32) * 3.0,
                2 => (rng.f() * 1.0e5) as f32,
                _ => rng.f() as f32,
            },
        })
        .collect();
    let aux = PtAux {
        width: W as u32,
        height: H as u32,
        albedo: (0..3 * n).map(|_| rng.f() as f32).collect(),
        normal: (0..3 * n).map(|_| rng.range(-1.0, 1.0) as f32).collect(),
        depth: (0..n).map(|i| if i % 9 == 0 { f32::INFINITY } else { rng.range(0.1, 50.0) as f32 }).collect(),
        value: (0..n).map(|i| if i % 4 == 0 { f32::NAN } else { rng.range(-5.0, 5.0) as f32 }).collect(),
    };
    let dir = out_dir("exr_aov_round_trip");
    // a folder that does not exist yet is created by the writer
    let file = dir.join("new_folder").join("all.exr");
    let _ = std::fs::remove_dir_all(dir.join("new_folder"));

    write_exr(&file, W, H, &rgba, Some(&aux), Aovs::ALL).expect("write all layers");
    let head = std::fs::read(&file).expect("the file exists");
    assert_eq!(&head[..4], &[0x76, 0x2f, 0x31, 0x01], "not an OpenEXR file (magic number 20000630)");

    let ((rw, rh), ch) = read_exr(&file).expect("read back");
    assert_eq!((rw, rh), (W, H), "image size");
    assert_eq!(
        names(&ch),
        sorted(&[
            "R", "G", "B", "A", "albedo.R", "albedo.G", "albedo.B", "normal.X", "normal.Y", "normal.Z", "depth.Z",
            "value.V"
        ]),
        "layers of an all-AOV file"
    );
    let get = |name: &str| ch.iter().find(|c| c.0 == name).map(|c| c.1.clone()).unwrap_or_default();
    let plane = |src: &[f32], k: usize, c: usize| -> Vec<f32> { (0..n).map(|i| src[k * i + c]).collect() };
    let mut expect: Vec<(String, Vec<f32>)> = Vec::new();
    for (c, name) in ["R", "G", "B", "A"].into_iter().enumerate() {
        expect.push((name.to_string(), plane(&rgba, 4, c)));
    }
    for (c, name) in ["albedo.R", "albedo.G", "albedo.B"].into_iter().enumerate() {
        expect.push((name.to_string(), plane(&aux.albedo, 3, c)));
    }
    for (c, name) in ["normal.X", "normal.Y", "normal.Z"].into_iter().enumerate() {
        expect.push((name.to_string(), plane(&aux.normal, 3, c)));
    }
    expect.push(("depth.Z".to_string(), aux.depth.clone()));
    expect.push(("value.V".to_string(), aux.value.clone()));
    for (name, want) in &expect {
        let got = get(name);
        assert_eq!(got.len(), n, "{name}: sample count");
        if let Some(i) = (0..n).find(|&i| !same(&got[i..=i], &want[i..=i])) {
            panic!(
                "{name}: sample {i} (x {}, y {}) is {:e} (bits {:#x}), written {:e} (bits {:#x})",
                i % W,
                i / W,
                got[i],
                got[i].to_bits(),
                want[i],
                want[i].to_bits()
            );
        }
    }
    assert!(
        get("depth.Z").iter().any(|d| d.is_infinite()) && get("value.V").iter().any(|v| v.is_nan()),
        "the special values were not exercised"
    );

    // subsets: color plus the chosen layers only
    for (label, aovs, extra) in [
        ("none", Aovs::default(), vec![]),
        (
            "albedo+value",
            Aovs { albedo: true, value: true, ..Default::default() },
            vec!["albedo.R", "albedo.G", "albedo.B", "value.V"],
        ),
        ("normal", Aovs { normal: true, ..Default::default() }, vec!["normal.X", "normal.Y", "normal.Z"]),
        ("depth", Aovs { depth: true, ..Default::default() }, vec!["depth.Z"]),
    ] {
        let f = dir.join(format!("{}.exr", label.replace('+', "_")));
        write_exr(&f, W, H, &rgba, Some(&aux), aovs).unwrap_or_else(|e| panic!("{label}: {e}"));
        let (_, c) = read_exr(&f).unwrap_or_else(|e| panic!("{label}: {e}"));
        let mut want = vec!["R", "G", "B", "A"];
        want.extend(extra);
        assert_eq!(names(&c), sorted(&want), "{label}: layers");
        assert!(same(&c.iter().find(|x| x.0 == "G").unwrap().1, &plane(&rgba, 4, 1)), "{label}: G channel");
    }

    // errors: a layer without the auxiliary images, buffers of the wrong size
    let bad = dir.join("bad.exr");
    let depth = Aovs { depth: true, ..Default::default() };
    assert!(
        write_exr(&bad, W, H, &rgba, None, depth).is_err(),
        "AOV layers without the auxiliary images must be an error"
    );
    assert!(
        write_exr(&bad, W, H, &rgba[..4 * n - 4], None, Aovs::default()).is_err(),
        "a short color buffer must be an error"
    );
    let short = PtAux {
        depth: aux.depth[..n - 1].to_vec(),
        albedo: aux.albedo.clone(),
        normal: aux.normal.clone(),
        value: aux.value.clone(),
        width: W as u32,
        height: H as u32,
    };
    assert!(
        write_exr(&bad, W, H, &rgba, Some(&short), depth).is_err(),
        "auxiliary images of the wrong size must be an error"
    );
}
