//! The zip container of an FMU and the layout the FMI standard prescribes.

use crate::support::*;
use omp::fmu_export::{FmiVersion, FmuOptions, FmuSpec, package_fmu, platform_dir, runtime_from_fmu_bytes, zipio};
use omp::model::Project;

#[test]
fn zip_writer_and_reader_round_trip_stored_and_compressed_entries() {
    assert_eq!(zipio::crc32(b"123456789"), 0xCBF4_3926, "CRC-32 check value");
    let big: Vec<u8> =
        (0..20_000u32).flat_map(|k| format!("line {} of a repetitive text\n", k % 7).into_bytes()).collect();
    let bin: Vec<u8> = (0..=255u8).cycle().take(3000).collect();
    let mut z = zipio::ZipWriter::new();
    z.add("modelDescription.xml", b"<a/>", 0o644).unwrap();
    z.add("resources/big.txt", &big, 0o644).unwrap();
    z.add("binaries/linux64/x.so", &bin, 0o755).unwrap();
    z.add("empty", b"", 0o644).unwrap();
    let bytes = z.finish().unwrap();
    assert_eq!(&bytes[..2], b"PK");
    let entries = zipio::read_zip(&bytes).unwrap();
    let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, vec!["modelDescription.xml", "resources/big.txt", "binaries/linux64/x.so", "empty"]);
    assert_eq!(entries[0].data, b"<a/>");
    assert_eq!(entries[1].data, big);
    assert_eq!(entries[2].data, bin);
    assert!(entries[3].data.is_empty());
    assert_eq!(entries[2].mode & 0o111, 0o111, "the library keeps its execute bits");
}

#[test]
fn zip_reader_rejects_garbage_and_truncated_archives() {
    assert!(zipio::read_zip(b"not a zip file at all").is_err());
    let mut z = zipio::ZipWriter::new();
    z.add("a.txt", b"hello", 0o644).unwrap();
    let bytes = z.finish().unwrap();
    assert!(zipio::read_zip(&bytes[..bytes.len() / 2]).is_err(), "a truncated archive has no central directory");
}

#[test]
fn exported_fmu_has_the_standard_layout_and_resources_that_load_again() {
    let project = thermal_plant(20.0, 0.1, 0.0);
    let dir = scratch("layout");
    let dummy = dir.join("libdummy.bin");
    std::fs::write(&dummy, b"not a real library").unwrap();
    for version in [FmiVersion::V2, FmiVersion::V3] {
        let opts = FmuOptions {
            version,
            model_identifier: Some("rc plant".into()),
            binary: Some(dummy.clone()),
            ..Default::default()
        };
        let spec = FmuSpec::from_project(&project, &opts).unwrap();
        assert_eq!(spec.model_identifier, "rc_plant", "the identifier is made file-system friendly");
        let out = package_fmu(&project, &spec, &opts, Some(&dummy)).unwrap();
        assert!(out.has_binary);
        // a library outside a package or wheel has no license texts to bundle, and the export says so
        assert_eq!(out.notes.len(), 1, "{:?}", out.notes);
        assert!(out.notes[0].contains("THIRD_PARTY_NOTICES.md"), "{:?}", out.notes);
        assert_eq!(out.platform, platform_dir(version));
        let entries = zipio::read_zip(&out.bytes).unwrap();
        let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
        let lib_entry = format!("binaries/{}/rc_plant.{}", platform_dir(version), omp::fmu_export::lib_ext());
        for want in [
            "modelDescription.xml",
            lib_entry.as_str(),
            "resources/model.json",
            "resources/omp_fmu.json",
            "documentation/index.html",
        ] {
            assert!(names.contains(&want), "{version:?}: {want} missing from {names:?}");
        }
        assert_eq!(names[0], "modelDescription.xml", "the description comes first");
        let get = |n: &str| entries.iter().find(|e| e.name == n).unwrap().data.clone();
        assert_eq!(get(&lib_entry), b"not a real library");
        let xml = String::from_utf8(get("modelDescription.xml")).unwrap();
        assert!(xml.contains(&format!("fmiVersion=\"{}\"", version.text())));
        assert!(xml.contains(&out.guid), "the GUID of the export is in the description");
        let model: Project =
            serde_json::from_slice(&get("resources/model.json")).expect("resources/model.json is the model");
        assert_eq!(model.name, project.name);
        let stored: FmuSpec =
            serde_json::from_slice(&get("resources/omp_fmu.json")).expect("resources/omp_fmu.json is the interface");
        assert_eq!(stored, spec);
        // the archive alone is enough to run the model
        let mut rt = runtime_from_fmu_bytes(&out.bytes).expect("runtime from the archive");
        assert_eq!(rt.spec(), &spec);
        rt.exit_initialization().unwrap();
        rt.do_step(1.0).unwrap();
        assert!((rt.time() - 1.0).abs() < 1e-9);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fmu_from_a_package_carries_the_license_texts_of_the_bundled_libraries() {
    let project = thermal_plant(10.0, 0.1, 0.0);
    let dir = scratch("licenses");
    let lib_dir = dir.join("lib");
    std::fs::create_dir_all(lib_dir.clone()).unwrap();
    std::fs::create_dir_all(dir.join("licenses/hdf5")).unwrap();
    std::fs::write(dir.join("THIRD_PARTY_NOTICES.md"), b"notices").unwrap();
    std::fs::write(dir.join("LICENSE-MIT"), b"mit").unwrap();
    std::fs::write(dir.join("licenses/INVENTORY.txt"), b"hdf5 BSD-3-Clause").unwrap();
    std::fs::write(dir.join("licenses/hdf5/COPYING"), b"hdf5 license").unwrap();
    let dummy = lib_dir.join("libdummy.bin");
    std::fs::write(&dummy, b"not a real library").unwrap();
    let opts = FmuOptions { binary: Some(dummy.clone()), ..Default::default() };
    let spec = FmuSpec::from_project(&project, &opts).unwrap();
    let out = package_fmu(&project, &spec, &opts, Some(&dummy)).unwrap();
    assert!(out.notes.iter().any(|n| n.contains("license and notice files")), "{:?}", out.notes);
    let entries = zipio::read_zip(&out.bytes).unwrap();
    let get = |n: &str| entries.iter().find(|e| e.name == n).map(|e| e.data.clone());
    assert_eq!(get("documentation/THIRD_PARTY_NOTICES.md").as_deref(), Some(&b"notices"[..]));
    assert_eq!(get("documentation/LICENSE-MIT").as_deref(), Some(&b"mit"[..]));
    assert_eq!(get("documentation/licenses/hdf5/COPYING").as_deref(), Some(&b"hdf5 license"[..]));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fmu_without_a_library_says_so_and_is_still_a_valid_archive() {
    let project = thermal_plant(10.0, 0.1, 0.0);
    let opts = FmuOptions::default();
    let spec = FmuSpec::from_project(&project, &opts).unwrap();
    let out = package_fmu(&project, &spec, &opts, None).unwrap();
    assert!(!out.has_binary);
    assert!(out.notes.iter().any(|n| n.contains("omp-fmu")), "the note names the library to build: {:?}", out.notes);
    let entries = zipio::read_zip(&out.bytes).unwrap();
    assert!(entries.iter().all(|e| !e.name.starts_with("binaries/")));
    assert!(entries.iter().any(|e| e.name == "modelDescription.xml"));
}
