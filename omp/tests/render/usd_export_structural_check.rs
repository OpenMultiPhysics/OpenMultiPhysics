//! OpenUSD export (`usd_export`): the `.usda` of a small animated scene is structurally valid, carries the units, the frame
//! rate and the material model it documents, and, when the USD tools are installed, is accepted by them.
//!
//! The scene is the one of `usd_export::check`: a moving box with a texture, a sphere with a clear emitting material, a wedge
//! (CAD surface) and a deforming FE patch, three frames at t = 0, 0.1, 0.2 s. Reference (the OpenUSD documentation and the
//! documented layout of the exporter):
//! * header `#usda 1.0` with `metersPerUnit = 1` (SI), `upAxis = "Z"` (the model is Z up), `defaultPrim = "World"`, a frame
//!   rate that is the one of evenly spaced frame times (1 / 0.1 s = 10 time codes per second), `startTimeCode = 0` and
//!   `endTimeCode = 2` for three frames, and the true frame times [0, 0.1, 0.2] in the layer data;
//! * braces, brackets and parentheses balance outside strings and `@...@` asset paths, and moving geometry is time sampled;
//! * one camera, a dome and a distant light, at least three meshes (box, wedge, patch) and one `UsdPreviewSurface` material
//!   per drawn group;
//! * `UsdPreviewSurface` has no transmission, so a clear material gets `opacity = 1 - 0.85 transmission` (0.15 for
//!   transmission 1) and keeps `transmission` and `ior` in `customData`; its `emissiveColor` is the emitted sRGB color
//!   decoded to linear light (IEC 61966-2-1 curve) times the strength: (10, 20, 30) / 255 and strength 2 give (0.00607, 0.01399,
//!   0.02597); tolerance 1e-5 (the f32 text of the numbers);
//! * the texture file is copied next to the `.usda` and is a PNG.
//! When `usdcat` or `usdchecker` is on the PATH, `usd_export::check` runs it and reports `ok`; a failure of a tool fails this test.

use crate::util::*;
use omp::usd_export::check;

/// Braces, brackets and parentheses balance, ignoring `"..."` strings (with escapes), `@...@` asset paths and `#` comments.
fn balanced(text: &str) -> Result<(), String> {
    let (mut stack, mut line) = (Vec::<char>::new(), 1usize);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\n' => line += 1,
            '#' => {
                for d in chars.by_ref() {
                    if d == '\n' {
                        line += 1;
                        break;
                    }
                }
            }
            '"' => {
                while let Some(d) = chars.next() {
                    match d {
                        '\\' => {
                            chars.next();
                        }
                        '"' => break,
                        _ => {}
                    }
                }
            }
            '@' => {
                for d in chars.by_ref() {
                    if d == '@' {
                        break;
                    }
                }
            }
            '(' | '[' | '{' => stack.push(c),
            ')' | ']' | '}' => {
                let want = match c {
                    ')' => '(',
                    ']' => '[',
                    _ => '{',
                };
                if stack.pop() != Some(want) {
                    return Err(format!("unbalanced '{c}' on line {line}"));
                }
            }
            _ => {}
        }
    }
    if stack.is_empty() { Ok(()) } else { Err(format!("{} unclosed brackets at the end", stack.len())) }
}

fn srgb_to_linear(v: f64) -> f64 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

/// The numbers inside the first pair of parentheses after `key` on its line.
fn tuple_after(chunk: &str, key: &str) -> Vec<f64> {
    let line = chunk.lines().find(|l| l.contains(key)).unwrap_or_else(|| panic!("no line with '{key}'"));
    let inner = &line[line.find('(').expect("a tuple") + 1..line.rfind(')').expect("a tuple")];
    inner.split(',').map(|t| t.trim().parse::<f64>().unwrap_or_else(|_| panic!("number '{t}' in {line}"))).collect()
}

#[test]
fn usd_export_of_an_animated_scene_is_structurally_valid() {
    let dir = out_dir("usd_export_structural_check");
    let _ = std::fs::remove_dir_all(&dir);
    let r = check(&dir);
    assert_eq!(r["ok"].as_bool(), Some(true), "the structural check reports errors: {}", r["errors"]);
    assert!(arr(&r["errors"]).is_empty());
    for tool in ["usd_reader", "usd_checker"] {
        if !r[tool].is_null() {
            assert_eq!(
                r[tool]["ok"].as_bool(),
                Some(true),
                "{tool} ({}) rejected the file: {}",
                r[tool]["tool"],
                r[tool]["message"]
            );
        } else {
            crate::common::skip_note(&format!("{tool} is not on the PATH, only the structural check ran"));
        }
    }
    assert!(
        arr(&r["warnings"]).iter().all(|w| !w.as_str().unwrap_or("").contains("texture")),
        "texture warnings: {}",
        r["warnings"]
    );

    let file = r["file"].as_str().expect("file name");
    let text = std::fs::read_to_string(file).expect("the .usda exists");
    assert!(text.starts_with("#usda 1.0"), "header");
    balanced(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
    for needle in
        ["metersPerUnit = 1", "upAxis = \"Z\"", "defaultPrim = \"World\"", "startTimeCode = 0", "endTimeCode = 2"]
    {
        assert!(text.contains(needle), "the header has no '{needle}'");
    }
    let fps = text
        .lines()
        .find(|l| l.contains("timeCodesPerSecond = "))
        .and_then(|l| l.rsplit('=').next())
        .and_then(|v| v.trim().parse::<f64>().ok())
        .expect("timeCodesPerSecond");
    assert!((fps - 10.0).abs() < 1e-9, "frame rate {fps} time codes per second, expected 1 / 0.1 s = 10");
    let times = tuple_like(&text, "double[] frameTimes");
    assert_eq!(times.len(), 3, "frame times {times:?}");
    for (t, want) in times.iter().zip([0.0, 0.1, 0.2]) {
        assert!((t - want).abs() < 1e-12, "frame times {times:?}");
    }
    assert!(text.contains(".timeSamples = {"), "moving geometry must be time sampled");
    for k in 0..3 {
        assert!(text.lines().any(|l| l.trim_start().starts_with(&format!("{k}: "))), "no time sample at time code {k}");
    }
    assert!(text.matches("def Mesh ").count() >= 3, "meshes: {}", text.matches("def Mesh ").count());
    assert_eq!(
        (
            text.matches("def Camera ").count(),
            text.matches("def DomeLight ").count(),
            text.matches("def DistantLight ").count()
        ),
        (1, 1, 1)
    );
    assert_eq!(
        text.matches("def Material ").count() as u64,
        r["materials"].as_u64().unwrap(),
        "materials in the file and in the report"
    );

    // the clear emitting material: opacity 1 - 0.85, customData, emissive in linear light times the strength
    let mats: Vec<&str> = text.split("def Material ").skip(1).collect();
    let clear: Vec<&&str> = mats.iter().filter(|m| m.contains("double transmission")).collect();
    assert_eq!(clear.len(), 1, "exactly one material has a transmission in customData");
    let m = clear[0];
    let num_after = |key: &str| -> f64 {
        m.lines()
            .find(|l| l.contains(key))
            .and_then(|l| l.rsplit('=').next())
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or_else(|| panic!("no number after '{key}' in {m}"))
    };
    assert!(
        (num_after("double transmission") - 1.0).abs() < 1e-6 && (num_after("double ior") - 1.5).abs() < 1e-6,
        "customData"
    );
    assert!((num_after("float inputs:opacity =") - 0.15).abs() < 1e-5, "opacity of a clear material: 1 - 0.85 x 1");
    let want: Vec<f64> = [10.0, 20.0, 30.0].iter().map(|c| 2.0 * srgb_to_linear(c / 255.0)).collect();
    let got = tuple_after(m, "inputs:emissiveColor");
    for k in 0..3 {
        assert!((got[k] - want[k]).abs() < 1e-5, "emissiveColor {got:?} vs {want:?}");
    }

    // the texture is copied next to the file and is a PNG
    let files: Vec<&str> = arr(&r["files"]).iter().map(|f| f.as_str().unwrap()).collect();
    let tex = files.iter().skip(1).find(|f| f.ends_with(".png"));
    let tex = tex.unwrap_or_else(|| panic!("the report lists no copied texture: {files:?}"));
    let bytes = std::fs::read(tex).expect("copied texture");
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "the copied texture is not a PNG");
    assert!(text.contains("UsdUVTexture"), "a textured material needs a UsdUVTexture shader");
}

/// The numbers of the bracketed list on the line that contains `key`.
fn tuple_like(text: &str, key: &str) -> Vec<f64> {
    let line = text.lines().find(|l| l.contains(key)).unwrap_or_else(|| panic!("no line with '{key}'"));
    // the list follows the '=' (the key itself may hold brackets, as in `double[]`)
    let value = &line[line.find('=').map_or(0, |i| i + 1)..];
    let inner = &value[value.find('[').unwrap() + 1..value.rfind(']').unwrap()];
    inner.split(',').map(|t| t.trim().parse::<f64>().unwrap_or_else(|_| panic!("number '{t}'"))).collect()
}
