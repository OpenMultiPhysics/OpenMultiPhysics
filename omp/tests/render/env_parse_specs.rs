//! Lighting environments of the path tracer (`render::env`): the text forms of `--env` and of the MCP tools parse to the
//! settings they name, bad text is an error that says what is wrong, the default settings change nothing, and an HDRI file
//! is read with the convention of the renderer.
//!
//! Reference: the grammar documented on `parse_env`: `default`, `studio`, `hdri:<bundled id or .hdr/.exr path>` (a bundled id
//! alone also works), each followed by `,intensity=<x>`, `,rot=<deg>`, `,sun=on|off`, `,ground=none|plane|catcher`, or the
//! inline JSON of `EnvSettings`. The rotation is a rotation about z and so is taken modulo 360 degrees, an intensity is a
//! finite number >= 0. The map convention is the one documented on the decoder: z up, row 0 at the zenith, `phi = atan2(y, x)`
//! growing with the column, so the columns of an image file are mirrored (the convention of Blender's environment
//! texture): a marker in column j of a map with w columns must land in column w - 1 - j. The maps are stored as Radiance
//! RGBE (8-bit mantissas with a shared exponent), so the file quantizes each texel to steps of 2^(e-8) <= max / 128 of its
//! largest channel (max = the largest channel of the texel, 2^(e-1) <= max < 2^e); the comparison allows that step, and the
//! marker (4, 2, 1) against the background 0.5 is 3.5 apart, 100 times the step, so a map that is not mirrored fails. The
//! bundled maps are 1024 x 512 (their documentation).

use crate::util::*;
use omp::render::env::{EnvPreset, EnvSettings, GroundMode, bundled_hdris, load_map, parse_env};

fn hdri(s: &str) -> EnvPreset {
    EnvPreset::Hdri(s.to_string())
}

#[test]
fn env_text_specs_parse_and_map_files_use_the_renderer_convention() {
    // ---- the default and its predicate
    let d = EnvSettings::default();
    assert!(d.is_default());
    assert_eq!(
        (d.preset.clone(), d.intensity, d.rotation_deg, d.sun, d.ground),
        (EnvPreset::Default, 1.0, 0.0, true, GroundMode::None)
    );
    for text in ["", "default", "  DEFAULT  ", "Default,intensity=1,rot=0,sun=on,ground=none"] {
        assert!(
            parse_env(text).unwrap_or_else(|e| panic!("'{text}': {e}")).is_default(),
            "'{text}' is the default environment"
        );
    }
    for changed in [
        EnvSettings { intensity: 1.0001, ..d.clone() },
        EnvSettings { rotation_deg: 0.5, ..d.clone() },
        EnvSettings { sun: false, ..d.clone() },
        EnvSettings { ground: GroundMode::Plane, ..d.clone() },
        EnvSettings { preset: EnvPreset::Studio, ..d.clone() },
    ] {
        assert!(!changed.is_default(), "{changed:?}");
    }

    // ---- presets
    assert_eq!(parse_env("studio").unwrap().preset, EnvPreset::Studio);
    let maps = bundled_hdris();
    let ids: Vec<&str> = maps.iter().map(|m| m.0).collect();
    assert_eq!(ids, ["studio", "overcast", "sunny", "industrial"], "bundled maps");
    for id in &ids {
        assert_eq!(parse_env(&format!("hdri:{id}")).unwrap().preset, hdri(id), "hdri:{id}");
        assert_eq!(parse_env(&format!("HDRI:{id}")).unwrap().preset, hdri(id), "HDRI:{id}");
    }
    assert_eq!(parse_env("sunny").unwrap().preset, hdri("sunny"), "a bundled id alone");
    assert_eq!(parse_env("studio_small_09").unwrap().preset, hdri("studio_small_09"), "the name of the Poly Haven map");
    assert_eq!(parse_env("hdri:/maps/sky.hdr").unwrap().preset, hdri("/maps/sky.hdr"));
    assert_eq!(parse_env("hdri:relative/sky.EXR").unwrap().preset, hdri("relative/sky.EXR"));
    let comma = parse_env("hdri:/data/a,b/sky.exr,intensity=2").unwrap();
    assert_eq!((comma.preset, comma.intensity), (hdri("/data/a,b/sky.exr"), 2.0), "a comma inside a path");

    // ---- options and their aliases
    let e = parse_env("hdri:sunny,intensity=2.5,rot=90,sun=off,ground=plane").unwrap();
    assert_eq!(
        (e.preset, e.intensity, e.rotation_deg, e.sun, e.ground),
        (hdri("sunny"), 2.5, 90.0, false, GroundMode::Plane)
    );
    assert_eq!(parse_env("studio,i=0.5").unwrap().intensity, 0.5);
    assert_eq!(parse_env("studio,intensity=0").unwrap().intensity, 0.0, "a dark environment is allowed");
    for (text, deg) in
        [("rot=-90", 270.0), ("rotation=450", 90.0), ("rotation_deg=360", 0.0), ("rot=45deg", 45.0), ("rot=725.5", 5.5)]
    {
        let r = parse_env(&format!("studio,{text}")).unwrap().rotation_deg;
        assert_eq!(r, deg, "{text}");
    }
    for (text, on) in [
        ("on", true),
        ("1", true),
        ("true", true),
        ("YES", true),
        ("off", false),
        ("0", false),
        ("false", false),
        ("no", false),
    ] {
        assert_eq!(parse_env(&format!("studio,sun={text}")).unwrap().sun, on, "sun={text}");
    }
    for (text, g) in [
        ("none", GroundMode::None),
        ("off", GroundMode::None),
        ("plane", GroundMode::Plane),
        ("floor", GroundMode::Plane),
        ("catcher", GroundMode::ShadowCatcher),
        ("shadow", GroundMode::ShadowCatcher),
        ("shadow_catcher", GroundMode::ShadowCatcher),
        ("shadowcatcher", GroundMode::ShadowCatcher),
    ] {
        assert_eq!(parse_env(&format!("studio,ground={text}")).unwrap().ground, g, "ground={text}");
    }

    // ---- inline JSON of the settings; omitted keys keep their defaults
    let j = parse_env(r#"{"preset": {"Hdri": "sunny"}, "intensity": 1.5, "rotation_deg": 725.0, "sun": false, "ground": "ShadowCatcher"}"#).unwrap();
    assert_eq!(
        (j.preset, j.intensity, j.rotation_deg, j.sun, j.ground),
        (hdri("sunny"), 1.5, 5.0, false, GroundMode::ShadowCatcher)
    );
    assert!(parse_env("{}").unwrap().is_default());
    assert_eq!(parse_env(r#"{"preset": "Studio"}"#).unwrap().preset, EnvPreset::Studio);

    // ---- errors, with a message that names the problem
    let bad: [(&str, &str); 15] = [
        ("nonsense", "unknown environment"),
        ("hdri:", "needs a bundled map"),
        ("hdri:nope", "not a bundled map"),
        ("hdri:sky.png", "not a bundled map"),
        ("studio,intensity=abc", "intensity"),
        ("studio,intensity=-1", "intensity"),
        ("studio,intensity=inf", "intensity"),
        ("studio,rot=x", "rotation"),
        ("studio,sun=maybe", "sun"),
        ("studio,ground=wall", "ground"),
        ("studio,foo=1", "option"),
        ("studio,intensity=1,foo=2", "option"),
        ("default,extra", "option"),
        ("{", "environment JSON"),
        (r#"{"preset": {"Hdri": "nope"}}"#, "not a bundled map"),
    ];
    for (text, needle) in bad {
        match parse_env(text) {
            Ok(v) => panic!("'{text}' must be an error, got {v:?}"),
            Err(m) => assert!(m.contains(needle), "'{text}': message '{m}' does not mention '{needle}'"),
        }
    }
    assert!(parse_env(r#"{"intensity": -2.0}"#).is_err(), "negative intensity in JSON");

    // ---- an HDRI file: the columns are mirrored, every other texel is kept
    let dir = out_dir("env_parse_specs");
    std::fs::create_dir_all(&dir).unwrap();
    let (w, h) = (8usize, 4usize);
    let mut px = vec![0.5f32; 3 * w * h];
    let (marker_row, marker_col) = (1usize, 1usize);
    px[3 * (marker_row * w + marker_col)..][..3].copy_from_slice(&[4.0, 2.0, 1.0]);
    let file = dir.join("marker.hdr");
    image::ImageBuffer::<image::Rgb<f32>, Vec<f32>>::from_raw(w as u32, h as u32, px.clone())
        .unwrap()
        .save(&file)
        .expect("write the .hdr file");
    let m = load_map(file.to_str().unwrap(), None).expect("load the .hdr file");
    assert_eq!((m.w, m.h, m.rgb.len()), (w, h, 3 * w * h));
    for i in 0..h {
        for j in 0..w {
            let got = &m.rgb[3 * (i * w + j)..][..3];
            let src = &px[3 * (i * w + (w - 1 - j))..][..3];
            let step = src.iter().cloned().fold(0.0f32, f32::max) / 128.0 + 1e-6;
            for c in 0..3 {
                assert!(
                    (got[c] - src[c]).abs() <= step,
                    "texel (row {i}, column {j}) channel {c} is {}, the file's column {} holds {} (RGBE step {step})",
                    got[c],
                    w - 1 - j,
                    src[c]
                );
            }
        }
    }
    let at = |col: usize| m.rgb[3 * (marker_row * w + col)];
    assert!(
        at(w - 1 - marker_col) > 3.5 && at(marker_col) < 0.6,
        "the marker of column {marker_col} must land in column {}: {} and {}",
        w - 1 - marker_col,
        at(w - 1 - marker_col),
        at(marker_col)
    );
    assert!(load_map("missing_map.hdr", Some(&dir)).is_err(), "a missing file");
    // a relative path is read against the given folder
    assert_eq!(load_map("marker.hdr", Some(&dir)).unwrap().rgb, m.rgb);

    // ---- the bundled maps decode: 1024 x 512, finite, not negative, not black
    let sunny = load_map("sunny", None).expect("bundled map");
    assert_eq!((sunny.w, sunny.h), (1024, 512));
    assert!(sunny.rgb.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!(sunny.rgb.iter().any(|v| *v > 1.0), "an outdoor map with the sun must hold radiance above 1");
}
