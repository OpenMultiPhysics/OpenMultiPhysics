//! `omp-cli export-usd` and the unlisted operation `export_usd` write the same OpenUSD file for the same model and
//! options: the command is the alias of the operation. The operation is callable by name but not on the tool list, so the
//! pinned list does not change. `--run` stays a switch of the operation (it is not the run option of the command line),
//! and the old command's exit codes follow the table (a missing file is 3, a bad option is 2).

use crate::common::demo;
use crate::common::mcp::{call, ok};
use omp::mcp::cli_call;
use omp::mcp::tools::{Local, registry, tool_defs};
use omp_core::ops::cli::{CallOptions, parse_args};
use serde_json::json;
use std::path::PathBuf;

fn words(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// A folder of its own with the slider-crank model saved as JSON.
fn workdir(tag: &str) -> (PathBuf, PathBuf) {
    let d = std::env::temp_dir().join(format!("omp_export_usd_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let model = d.join("model.json");
    std::fs::write(&model, serde_json::to_string(&demo("Slider-crank")).unwrap()).unwrap();
    (d, model)
}

#[test]
fn command_and_operation_write_the_same_scene() {
    let (d, model) = workdir("same");
    let (a, b) = (d.join("cli.usda"), d.join("tool.usda"));
    let o = cli_call::run_alias(
        "export-usd",
        &words(&[model.to_str().unwrap(), "--out", a.to_str().unwrap(), "--frames", "last", "--size", "640x360", "--no-lights"]),
    );
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.starts_with(&format!("wrote {} (", a.display())), "{}", o.stdout);
    assert!(o.stdout.contains(" prims, ") && o.stdout.contains(" time samples)"), "{}", o.stdout);

    let p = demo("Slider-crank");
    let l = Local::with_state(p, Some(model.clone()), vec![], None, None);
    let text = ok(
        &l,
        "export_usd",
        json!({"path": b.to_str().unwrap(), "frames": "last", "size": "640x360", "no_lights": true}),
    );
    assert!(text.starts_with(&format!("wrote {} (", b.display())), "{text}");
    // the file names the model in its header comments only through the path of the model, which is the same here
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap(), "the scenes differ");
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn physics_only_reports_the_physics_prims() {
    let (d, model) = workdir("phys");
    let a = d.join("physics.usda");
    let o = cli_call::run_alias("export-usd", &words(&[model.to_str().unwrap(), "--out", a.to_str().unwrap(), "--physics-only"]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.starts_with(&format!("wrote {} (", a.display())) && o.stdout.contains(" physics prims)"), "{}", o.stdout);
    assert!(a.is_file());
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn the_operation_is_callable_but_not_listed() {
    assert!(!tool_defs().iter().any(|t| t.name == "export_usd"), "export_usd must stay off the tool list");
    assert!(registry().callable_defs().iter().any(|t| t.name == "export_usd"));
    assert!(registry().alias("export-usd").is_some());
}

#[test]
fn run_is_a_switch_of_the_operation_not_of_the_command_line() {
    let reg = registry();
    let (idx, alias) = reg.alias("export-usd").expect("alias");
    let mut opts = CallOptions::default();
    let args = parse_args(&reg.defs()[idx], &words(&["model.json", "--out", "x.usda", "--run", "--physics"]), Some(alias), &mut opts).unwrap();
    assert!(!opts.run, "the command line must not run the study for this command");
    assert_eq!(opts.model.as_deref(), Some("model.json"));
    assert_eq!(args["path"], "x.usda");
    assert_eq!(args["run"], true);
    assert_eq!(args["physics"], true);
}

#[test]
fn bad_input_fails_with_the_table_exit_codes_and_names_the_rule() {
    let (d, model) = workdir("bad");
    let out = d.join("x.usda");
    // missing file: not found
    let o = cli_call::run_alias("export-usd", &words(&[d.join("none.json").to_str().unwrap(), "--out", out.to_str().unwrap()]));
    assert_eq!(o.code, 3, "{}{}", o.stdout, o.stderr);
    // no --out: a usage error that names the argument
    let o = cli_call::run_alias("export-usd", &words(&[model.to_str().unwrap()]));
    assert_ne!(o.code, 0);
    assert!(o.stderr.contains("path"), "{}", o.stderr);
    // a bad size and a bad frame selection
    let l = Local::with_state(demo("Slider-crank"), Some(model), vec![], None, None);
    let e = call(&l, "export_usd", json!({"path": out.to_str().unwrap(), "size": "wide"})).unwrap_err();
    assert!(e.contains("size") && e.contains("WxH"), "{e}");
    let e = call(&l, "export_usd", json!({"path": out.to_str().unwrap(), "frames": "x:y"})).unwrap_err();
    assert!(e.contains("frames"), "{e}");
    let e = call(&l, "export_usd", json!({"path": out.to_str().unwrap(), "fps": 0})).unwrap_err();
    assert!(e.contains("fps"), "{e}");
    assert!(!out.exists(), "a failed export must not leave a file");
    let _ = std::fs::remove_dir_all(d);
}

/// A 1 x 1 RGBA PNG.
const PNG_1X1: &[u8] = &[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0xf0, 0x1f, 0x00, 0x05, 0x00, 0x01, 0xff, 0x89, 0x99, 0x3d, 0x1d, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82];

#[test]
fn texture_files_outside_the_model_folder_are_read_by_the_command_but_refused_for_tool_calls() {
    let (d, _) = workdir("tex");
    let outside = std::env::temp_dir().join(format!("omp_export_usd_tex_outside_{}", std::process::id()));
    std::fs::create_dir_all(&outside).unwrap();
    let tex = outside.join("tex.png");
    std::fs::write(&tex, PNG_1X1).unwrap();

    // every component gets a material whose base color map is the file outside the model folder
    let mut p = demo("Slider-crank");
    let mut mat = omp::materials::find_builtin_material("steel_s355").expect("built-in material");
    mat.id = "tex_mat".to_string();
    let mut look = mat.effective_appearance();
    look.maps.base_color = Some(tex.to_str().unwrap().to_string());
    mat.appearance = Some(look);
    p.materials.push(mat);
    for c in &mut p.components {
        c.material = Some("tex_mat".to_string());
    }
    let model = d.join("textured.json");
    std::fs::write(&model, serde_json::to_string(&p).unwrap()).unwrap();

    // the command is a local user: any path is read and the texture is copied next to the file
    let a = d.join("cli.usda");
    let o = cli_call::run_alias("export-usd", &words(&[model.to_str().unwrap(), "--out", a.to_str().unwrap(), "--frames", "last"]));
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.contains("texture file(s)") && !o.stdout.contains("must lie inside"), "{}", o.stdout);

    // the same file through a tool call: refused with the rule named, the material exported without it
    let b = d.join("tool.usda");
    let l = Local::with_state(p, Some(model), vec![], None, None);
    let text = ok(&l, "export_usd", json!({"path": b.to_str().unwrap(), "frames": "last"}));
    assert!(text.contains("textures must lie inside the model folder") && !text.contains("texture file(s)"), "{text}");
    let _ = std::fs::remove_dir_all(d);
    let _ = std::fs::remove_dir_all(outside);
}
