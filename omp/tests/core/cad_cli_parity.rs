//! `omp-cli cad`: imports an assembly file (URDF, STL, ...) and prints the part, instance and joint counts and the bounding
//! box, optionally with the joint migration summary, the triangle interference check and the conversion to a model file.
//! The tests run the command as a child process on two small files written here: a unit cube as ASCII STL, and a two-link
//! arm as URDF (a 0.2 x 0.2 x 0.1 m base and a 0.05 x 0.05 x 0.4 m upper link on a revolute joint 0.1 m above the base origin; the
//! link boxes overlap in the joint region, which the interference check reports as one clash).
//! Errors print `error: <reason>` on stderr; a bad option or a missing argument exits 2, an unreadable or missing file 3,
//! any other failure 1.

use std::path::{Path, PathBuf};
use std::process::Command;

struct Out {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run(args: &[&str]) -> Out {
    let o = Command::new(env!("CARGO_BIN_EXE_omp-cli")).args(args).output().expect("omp-cli runs");
    Out {
        code: o.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&o.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&o.stderr).into_owned(),
    }
}

/// The twelve triangles of the unit cube, outward normals.
fn cube_stl() -> String {
    let v = |x: u8, y: u8, z: u8| format!("      vertex {x} {y} {z}\n");
    let tris: [([u8; 3], [[u8; 3]; 3]); 12] = [
        ([0, 0, 0], [[0, 0, 0], [1, 1, 0], [1, 0, 0]]),
        ([0, 0, 0], [[0, 0, 0], [0, 1, 0], [1, 1, 0]]),
        ([0, 0, 1], [[0, 0, 1], [1, 0, 1], [1, 1, 1]]),
        ([0, 0, 1], [[0, 0, 1], [1, 1, 1], [0, 1, 1]]),
        ([0, 0, 0], [[0, 0, 0], [1, 0, 0], [1, 0, 1]]),
        ([0, 0, 0], [[0, 0, 0], [1, 0, 1], [0, 0, 1]]),
        ([0, 0, 0], [[0, 1, 0], [1, 1, 1], [1, 1, 0]]),
        ([0, 0, 0], [[0, 1, 0], [0, 1, 1], [1, 1, 1]]),
        ([0, 0, 0], [[0, 0, 0], [0, 1, 1], [0, 1, 0]]),
        ([0, 0, 0], [[0, 0, 0], [0, 0, 1], [0, 1, 1]]),
        ([0, 0, 0], [[1, 0, 0], [1, 1, 0], [1, 1, 1]]),
        ([0, 0, 0], [[1, 0, 0], [1, 1, 1], [1, 0, 1]]),
    ];
    let mut s = String::from("solid box\n");
    for (n, t) in tris {
        s += &format!("  facet normal {} {} {}\n    outer loop\n", n[0], n[1], n[2]);
        for p in t {
            s += &v(p[0], p[1], p[2]);
        }
        s += "    endloop\n  endfacet\n";
    }
    s + "endsolid box\n"
}

const ARM_URDF: &str = r#"<?xml version="1.0"?>
<robot name="arm">
  <link name="base"><inertial><mass value="2.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><box size="0.2 0.2 0.1"/></geometry></visual></link>
  <link name="upper"><inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><box size="0.05 0.05 0.4"/></geometry></visual></link>
  <joint name="shoulder" type="revolute"><parent link="base"/><child link="upper"/><origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 1 0"/><limit lower="-1.5" upper="1.5" effort="10" velocity="1"/></joint>
</robot>
"#;

fn files(tag: &str) -> (PathBuf, PathBuf, PathBuf) {
    let d = std::env::temp_dir().join(format!("omp_cad_cli_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let (stl, urdf) = (d.join("box.stl"), d.join("arm.urdf"));
    std::fs::write(&stl, cube_stl()).unwrap();
    std::fs::write(&urdf, ARM_URDF).unwrap();
    (d, stl, urdf)
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn stl_prints_the_counts_and_the_bounding_box() {
    let (_d, stl, _) = files("stl");
    let o = run(&["cad", s(&stl)]);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert_eq!(
        o.stdout,
        "CAD Assembly 'box' (stl): 1 part(s), 1 instance(s), 0 joint(s)\n  BBox [m]: min=[0.0000, 0.0000, 0.0000], max=[1.0000, 1.0000, 1.0000]\n"
    );
}

#[test]
fn urdf_with_migration_and_interference() {
    let (_d, _, urdf) = files("urdf");
    let o = run(&["cad", s(&urdf), "--migrate", "--interference"]);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let lines: Vec<&str> = o.stdout.lines().collect();
    assert_eq!(lines[0], "CAD Assembly 'arm' (urdf): 2 part(s), 2 instance(s), 1 joint(s)");
    assert_eq!(lines[1], "  BBox [m]: min=[-0.1000, -0.1000, -0.1000], max=[0.1000, 0.1000, 0.3000]");
    assert_eq!(lines[2], "  Mate migration: Grübler DOF M = 1, over_constrained = false, mappings = 1, warnings = 0");
    assert_eq!(lines[3], "  Interference: 1 pair(s) checked, 1 intersecting");
    assert_eq!(lines[4], "    CLASH base <-> upper: penetration = 5.0000e-2 m, intersecting_tri_pairs = 24");
    assert_eq!(lines.len(), 5, "{}", o.stdout);
}

#[test]
fn json_form_carries_the_same_numbers() {
    let (_d, _, urdf) = files("json");
    let o = run(&["cad", s(&urdf), "--json", "--migrate", "--interference"]);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let v: serde_json::Value = serde_json::from_str(&o.stdout).expect("JSON");
    assert_eq!(v["assembly"], "arm");
    assert_eq!(v["parts"], 2);
    assert_eq!(v["instances"], 2);
    assert_eq!(v["joints"], 1);
    assert_eq!(v["bbox"]["min"], serde_json::json!([-0.1, -0.1, -0.1]));
    assert!((v["bbox"]["max"][2].as_f64().unwrap() - 0.3).abs() < 1e-12);
    assert_eq!(v["migration"]["grubler_dof"], 1);
    assert_eq!(v["migration"]["mappings"][0]["omp_kind"], "revolute");
    assert_eq!(v["interference"][0]["instance_a"], "base");
    assert_eq!(v["interference"][0]["intersecting_tri_pairs"], 24);
    assert!((v["interference"][0]["penetration_depth"].as_f64().unwrap() - 0.05).abs() < 1e-12);
}

#[test]
fn convert_out_writes_a_model_with_the_bodies_and_the_joint() {
    let (d, _, urdf) = files("convert");
    let out = d.join("arm.omp.json");
    let o = run(&["cad", s(&urdf), "--convert-out", s(&out), "--density", "2700"]);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let last = o.stdout.lines().last().unwrap();
    assert_eq!(
        last,
        format!("  Converted model written to {}: 2 bodies, 1 joints, 0 motors, 2 connections (validation_errors=0)", out.display())
    );
    let model: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).expect("model JSON");
    assert_eq!(model["name"], "arm");
    assert!(model["components"].as_array().unwrap().len() >= 3, "two bodies and a joint at least");
    // the JSON form names the file and the conversion summary
    let j = run(&["cad", s(&urdf), "--convert-out", s(&out), "--json"]);
    let v: serde_json::Value = serde_json::from_str(&j.stdout).expect("JSON");
    assert_eq!(v["converted_file"], s(&out));
    assert_eq!(v["conversion"]["bodies_created"], 2);
}

#[test]
fn cad_runs_through_an_unlisted_operation_and_the_old_short_flag_still_works() {
    let (d, _, urdf) = files("alias");
    let out = d.join("short.omp.json");
    let o = run(&["cad", s(&urdf), "-o", s(&out)]);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(out.is_file());
    // the same report by operation name, and written to a file by --out
    let txt = d.join("report.txt");
    let by_name = run(&["call", "cad_report", &format!("path={}", s(&urdf)), "--out", s(&txt)]);
    assert_eq!(by_name.code, 0, "{}{}", by_name.stdout, by_name.stderr);
    assert!(std::fs::read_to_string(&txt).unwrap().starts_with("CAD Assembly 'arm' (urdf)"));
}

#[test]
fn bad_input_fails_with_the_reason_on_stderr() {
    let (d, _, urdf) = files("bad");
    std::fs::write(d.join("x.dxf"), "x").unwrap();
    std::fs::write(d.join("bad.urdf"), "<robot").unwrap();
    let dxf = d.join("x.dxf");
    let bad = d.join("bad.urdf");
    let blocked = d.join("no_such_folder").join("x.json");
    let cases: Vec<(Vec<&str>, i32, String)> = vec![
        (vec!["cad"], 2, "missing required argument 'path'".into()),
        (vec!["cad", "nofile.stl"], 3, "file nofile.stl does not exist".into()),
        (vec!["cad", s(&urdf), "--density", "-3"], 1, "density must be a positive finite number [kg/m3] (got -3)".into()),
        (vec!["cad", s(&urdf), "--density"], 2, "--density".into()),
        (vec!["cad", s(&urdf), "--bogus"], 2, "unknown option '--bogus'".into()),
        (vec!["cad", s(&urdf), "b"], 2, "unexpected argument 'b'".into()),
        (vec!["cad", s(&dxf)], 1, "unsupported CAD assembly format 'dxf'; supported: step, stp, urdf, 3mf, stl, obj".into()),
        (vec!["cad", s(&bad)], 1, format!("failed to import '{}': ", bad.display())),
        (vec!["cad", s(&urdf), "--convert-out", s(&blocked)], 3, format!("cannot write '{}'", blocked.display())),
    ];
    for (args, code, needle) in cases {
        let o = run(&args);
        assert_eq!(o.code, code, "{args:?}\n{}{}", o.stdout, o.stderr);
        assert!(o.stderr.contains("error: ") && o.stderr.contains(&needle), "{args:?}\nwanted {needle:?}\n{}", o.stderr);
        assert!(o.stdout.is_empty(), "{args:?}: {}", o.stdout);
    }
}
