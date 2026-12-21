//! Lighting environments of the path tracer presets the viewer's key light (`Default`, unchanged), a studio
//! (a bundled studio HDRI plus a soft key light from the viewer's light direction), and image-based lighting from an
//! equirectangular HDRI (four bundled CC0 maps from Poly Haven, or a `.hdr` / `.exr` file), with an intensity, a rotation about
//! the vertical axis, the sun on or off, and a ground plane or a shadow catcher under the scene.
//!
//! The raster preset ignores all of this. [`EnvSettings::default`] gives exactly the lighting the path tracer had before
//! (`PtLighting::key_light`), so images rendered without an environment do not change.

use super::pt_scene::{Environment, HdriMap, PtLighting, Stage, SunLight, lum};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::{Arc, Mutex};

/// Which light surrounds the scene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
pub enum EnvPreset {
    /// The viewer's lighting: a sun from the upper left of the camera and a uniform grey sky (the images of before).
    #[default]
    Default,
    /// A small photo studio (the bundled `studio` map, not seen in the background) and a soft key light from the viewer's light
    /// direction.
    Studio,
    /// Image-based lighting: a bundled map id ([`bundled_hdris`]) or the path of a `.hdr` / `.exr` file (equirectangular,
    /// linear radiance). The map is seen in the background.
    Hdri(String),
    /// Physically based airless solar vacuum (black `0 W/(m²·sr)` sky + physical sun disc, ASTM E490 AM0 `1361 W/m²`, `0.533°`).
    SolarVacuum {
        elevation_deg: f32,
        azimuth_deg: f32,
        irradiance_w_m2: f32,
        angular_diam_deg: f32,
    },
    /// Physically based clear-sky atmosphere (Rayleigh + Mie spectral-derived sky dome + attenuated solar disc, Kasten–Young air mass).
    PhysicalSky {
        elevation_deg: f32,
        azimuth_deg: f32,
        turbidity: f32,
        ground_albedo: f32,
    },
}

/// What lies under the scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum GroundMode {
    #[default]
    None,
    /// A grey diffuse plane (linear albedo 0.5) just below the scene, unbounded: it receives shadows, bounces light and hides
    /// the lower half of the environment.
    Plane,
    /// A plane that only shows the shadows the scene casts on it: the camera sees the background darkened by the ratio of the
    /// light the plane receives with and without the scene (1 where nothing occludes it, exactly). Other rays do not see it.
    ShadowCatcher,
}

/// The environment of a path-traced render.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EnvSettings {
    pub preset: EnvPreset,
    /// Multiplier of the environment's radiance (the sun of `Default` / `Studio` keeps its irradiance). The exposure stays the
    /// one of intensity 1, so the image gets brighter or darker.
    pub intensity: f32,
    /// Rotation of the environment about the vertical (z) axis [deg], counter-clockwise seen from above.
    pub rotation_deg: f32,
    /// `Default` / `Studio`: the key light. `Hdri`: off clamps the map's texels to 100 times its mean luminance, which removes
    /// the sun of an outdoor map (and the cores of the brightest lamps of an indoor one).
    pub sun: bool,
    pub ground: GroundMode,
}

impl Default for EnvSettings {
    fn default() -> Self {
        EnvSettings {
            preset: EnvPreset::Default,
            intensity: 1.0,
            rotation_deg: 0.0,
            sun: true,
            ground: GroundMode::None,
        }
    }
}

impl EnvSettings {
    /// Whether these settings change nothing (the lighting of before).
    pub fn is_default(&self) -> bool {
        *self == EnvSettings::default()
    }

    /// A short label for sidecars and the UI.
    pub fn label(&self) -> String {
        let p = match &self.preset {
            EnvPreset::Default => "default".to_string(),
            EnvPreset::Studio => "studio".to_string(),
            EnvPreset::Hdri(s) => format!("hdri:{s}"),
            EnvPreset::SolarVacuum { elevation_deg, azimuth_deg, irradiance_w_m2, angular_diam_deg } => {
                format!(
                    "vacuum,el={elevation_deg},az={azimuth_deg},irradiance={irradiance_w_m2},diam={angular_diam_deg}"
                )
            }
            EnvPreset::PhysicalSky { elevation_deg, azimuth_deg, turbidity, ground_albedo } => {
                format!("sky,el={elevation_deg},az={azimuth_deg},turbidity={turbidity},albedo={ground_albedo}")
            }
        };
        let g = match self.ground {
            GroundMode::None => "none",
            GroundMode::Plane => "plane",
            GroundMode::ShadowCatcher => "catcher",
        };
        format!(
            "{p},intensity={},rot={},sun={},ground={g}",
            self.intensity,
            self.rotation_deg,
            if self.sun { "on" } else { "off" }
        )
    }
}

// ------------------------------------------------------------------------------------------------ bundled maps

struct Bundled {
    id: &'static str,
    label: &'static str,
    bytes: &'static [u8],
}

/// CC0 maps from Poly Haven (THIRD_PARTY_NOTICES.md), 1024 x 512 Radiance HDR.
static BUNDLED: [Bundled; 4] = [
    Bundled {
        id: "studio",
        label: "Studio (Poly Haven studio_small_09)",
        bytes: include_bytes!("../../assets/hdri/studio_small_09_1k.hdr"),
    },
    Bundled {
        id: "overcast",
        label: "Overcast sky (Poly Haven kloofendal_overcast_puresky)",
        bytes: include_bytes!("../../assets/hdri/kloofendal_overcast_puresky_1k.hdr"),
    },
    Bundled {
        id: "sunny",
        label: "Clear noon sky with sun (Poly Haven qwantani_noon_puresky)",
        bytes: include_bytes!("../../assets/hdri/qwantani_noon_puresky_1k.hdr"),
    },
    Bundled {
        id: "industrial",
        label: "Industrial workshop (Poly Haven industrial_workshop_foundry)",
        bytes: include_bytes!("../../assets/hdri/industrial_workshop_foundry_1k.hdr"),
    },
];

static BUNDLED_LIST: [(&str, &str); 4] = [
    ("studio", "Studio (Poly Haven studio_small_09)"),
    ("overcast", "Overcast sky (Poly Haven kloofendal_overcast_puresky)"),
    ("sunny", "Clear noon sky with sun (Poly Haven qwantani_noon_puresky)"),
    ("industrial", "Industrial workshop (Poly Haven industrial_workshop_foundry)"),
];

/// The bundled maps: id (for `hdri:<id>`) and a label.
pub fn bundled_hdris() -> &'static [(&'static str, &'static str)] {
    debug_assert!(BUNDLED.iter().zip(BUNDLED_LIST.iter()).all(|(b, l)| b.id == l.0 && b.label == l.1));
    &BUNDLED_LIST
}

fn bundled(id: &str) -> Option<&'static Bundled> {
    let k = id.trim().to_ascii_lowercase();
    // the Poly Haven names are accepted too
    BUNDLED.iter().find(|b| b.id == k || b.label.contains(&format!(" {k})")))
}

// ------------------------------------------------------------------------------------------------ parsing

/// Parses an environment for the CLI and the MCP tools: `default`, `studio`, `hdri:<id or path>` (or a bundled id alone), each
/// with optional `,intensity=<x>`, `,rot=<deg>`, `,sun=on|off`, `,ground=none|plane|catcher`; or the inline JSON of
/// [`EnvSettings`] (`{"preset": {"Hdri": "sunny"}, "intensity": 1.5, ...}`).
pub fn parse_env(s: &str) -> Result<EnvSettings, String> {
    let s = s.trim();
    if s.starts_with('{') {
        let e: EnvSettings = serde_json::from_str(s).map_err(|e| format!("environment JSON: {e}"))?;
        return validate(e);
    }
    let mut parts = s.split(',');
    let head = parts.next().unwrap_or("").trim();
    let mut e = EnvSettings::default();
    let mut path_extra: Vec<&str> = vec![];
    let mut opts: Vec<(&str, &str)> = vec![];
    for p in parts {
        match p.split_once('=') {
            Some((k, v))
                if matches!(
                    k.trim().to_ascii_lowercase().as_str(),
                    "intensity"
                        | "i"
                        | "rot"
                        | "rotation"
                        | "rotation_deg"
                        | "sun"
                        | "ground"
                        | "el"
                        | "elevation"
                        | "elevation_deg"
                        | "az"
                        | "azimuth"
                        | "azimuth_deg"
                        | "irradiance"
                        | "irradiance_w_m2"
                        | "diam"
                        | "angular_diam"
                        | "angular_diam_deg"
                        | "turbidity"
                        | "albedo"
                        | "ground_albedo"
                ) =>
            {
                opts.push((k.trim(), v.trim()))
            }
            // a comma inside a file path
            _ if opts.is_empty() => path_extra.push(p),
            _ => {
                return Err(format!(
                    "environment option '{p}' (one of intensity=<x>, rot=<deg>, sun=on|off, ground=none|plane|catcher, el=<deg>, az=<deg>, irradiance=<W/m2>, diam=<deg>, turbidity=<T>, albedo=<r>)"
                ));
            }
        }
    }
    let lower = head.to_ascii_lowercase();
    e.preset = if lower == "default" || lower.is_empty() {
        EnvPreset::Default
    } else if lower == "studio" {
        EnvPreset::Studio
    } else if matches!(lower.as_str(), "vacuum" | "solar_vacuum" | "solar-vacuum") {
        EnvPreset::SolarVacuum {
            elevation_deg: 25.0,
            azimuth_deg: 35.0,
            irradiance_w_m2: 1361.0,
            angular_diam_deg: 0.533,
        }
    } else if matches!(lower.as_str(), "sky" | "physical_sky" | "physical-sky") {
        EnvPreset::PhysicalSky {
            elevation_deg: 35.0,
            azimuth_deg: 35.0,
            turbidity: 2.5,
            ground_albedo: 0.25,
        }
    } else if let Some(rest) = head.strip_prefix("hdri:").or_else(|| head.strip_prefix("HDRI:")) {
        let mut src = rest.trim().to_string();
        for x in &path_extra {
            src.push(',');
            src.push_str(x);
        }
        if src.is_empty() {
            return Err(format!("'hdri:' needs a bundled map ({}) or a .hdr / .exr file", ids()));
        }
        EnvPreset::Hdri(src)
    } else if bundled(head).is_some() {
        EnvPreset::Hdri(head.to_string())
    } else {
        return Err(format!(
            "unknown environment '{head}' (default, studio, vacuum, sky, hdri:<{}> or hdri:<file.hdr|.exr>)",
            ids()
        ));
    };
    if !path_extra.is_empty() && !matches!(e.preset, EnvPreset::Hdri(_)) {
        return Err(format!(
            "environment option '{}' (one of intensity=<x>, rot=<deg>, sun=on|off, ground=none|plane|catcher, el=<deg>, az=<deg>, irradiance=<W/m2>, diam=<deg>, turbidity=<T>, albedo=<r>)",
            path_extra[0]
        ));
    }
    let parse_f = |name: &str, v: &str| -> Result<f32, String> {
        v.trim_end_matches("deg")
            .parse::<f32>()
            .map_err(|_| format!("environment {name} '{v}' is not a number"))
    };
    for (k, v) in opts {
        match k.to_ascii_lowercase().as_str() {
            "intensity" | "i" => e.intensity = parse_f("intensity", v)?,
            "rot" | "rotation" | "rotation_deg" => e.rotation_deg = parse_f("rotation", v)?,
            "sun" => {
                e.sun = match v.to_ascii_lowercase().as_str() {
                    "on" | "1" | "true" | "yes" => true,
                    "off" | "0" | "false" | "no" => false,
                    _ => return Err(format!("environment sun '{v}' (on or off)")),
                }
            }
            "ground" => {
                e.ground = match v.to_ascii_lowercase().as_str() {
                    "none" | "off" => GroundMode::None,
                    "plane" | "floor" => GroundMode::Plane,
                    "catcher" | "shadow" | "shadow_catcher" | "shadowcatcher" => GroundMode::ShadowCatcher,
                    _ => return Err(format!("environment ground '{v}' (none, plane or catcher)")),
                }
            }
            "el" | "elevation" | "elevation_deg" => {
                let val = parse_f("elevation", v)?;
                match &mut e.preset {
                    EnvPreset::SolarVacuum { elevation_deg, .. } | EnvPreset::PhysicalSky { elevation_deg, .. } => {
                        *elevation_deg = val;
                    }
                    _ => return Err("environment 'el' applies only to vacuum or sky presets".to_string()),
                }
            }
            "az" | "azimuth" | "azimuth_deg" => {
                let val = parse_f("azimuth", v)?;
                match &mut e.preset {
                    EnvPreset::SolarVacuum { azimuth_deg, .. } | EnvPreset::PhysicalSky { azimuth_deg, .. } => {
                        *azimuth_deg = val;
                    }
                    _ => return Err("environment 'az' applies only to vacuum or sky presets".to_string()),
                }
            }
            "irradiance" | "irradiance_w_m2" => {
                let val = parse_f("irradiance", v)?;
                match &mut e.preset {
                    EnvPreset::SolarVacuum { irradiance_w_m2, .. } => *irradiance_w_m2 = val,
                    _ => return Err("environment 'irradiance' applies only to vacuum preset".to_string()),
                }
            }
            "diam" | "angular_diam" | "angular_diam_deg" => {
                let val = parse_f("angular_diam", v)?;
                match &mut e.preset {
                    EnvPreset::SolarVacuum { angular_diam_deg, .. } => *angular_diam_deg = val,
                    _ => return Err("environment 'diam' applies only to vacuum preset".to_string()),
                }
            }
            "turbidity" => {
                let val = parse_f("turbidity", v)?;
                match &mut e.preset {
                    EnvPreset::PhysicalSky { turbidity, .. } => *turbidity = val,
                    _ => return Err("environment 'turbidity' applies only to sky preset".to_string()),
                }
            }
            "albedo" | "ground_albedo" => {
                let val = parse_f("albedo", v)?;
                match &mut e.preset {
                    EnvPreset::PhysicalSky { ground_albedo, .. } => *ground_albedo = val,
                    _ => return Err("environment 'albedo' applies only to sky preset".to_string()),
                }
            }
            _ => {}
        }
    }
    validate(e)
}

fn ids() -> String {
    BUNDLED.iter().map(|b| b.id).collect::<Vec<_>>().join("|")
}

fn validate(mut e: EnvSettings) -> Result<EnvSettings, String> {
    if !e.intensity.is_finite() || e.intensity < 0.0 {
        return Err(format!("environment intensity {} must be a finite number >= 0", e.intensity));
    }
    if !e.rotation_deg.is_finite() {
        return Err("environment rotation must be finite".to_string());
    }
    e.rotation_deg = e.rotation_deg.rem_euclid(360.0);
    match &mut e.preset {
        EnvPreset::Hdri(src) if bundled(src).is_none() => {
            let lower = src.to_ascii_lowercase();
            if !(lower.ends_with(".hdr") || lower.ends_with(".exr")) {
                return Err(format!(
                    "environment map '{src}': not a bundled map ({}) and not a .hdr / .exr file",
                    ids()
                ));
            }
        }
        EnvPreset::SolarVacuum { elevation_deg, azimuth_deg, irradiance_w_m2, angular_diam_deg } => {
            if !elevation_deg.is_finite() || !azimuth_deg.is_finite() {
                return Err("vacuum sun elevation and azimuth must be finite".to_string());
            }
            *elevation_deg = elevation_deg.clamp(-89.9, 89.9);
            *azimuth_deg = azimuth_deg.rem_euclid(360.0);
            if !irradiance_w_m2.is_finite() || *irradiance_w_m2 < 0.0 {
                return Err("vacuum sun irradiance must be finite and >= 0 W/m^2".to_string());
            }
            if !angular_diam_deg.is_finite() || *angular_diam_deg <= 0.0 || *angular_diam_deg > 30.0 {
                return Err("vacuum sun angular diameter must be in (0, 30] deg".to_string());
            }
        }
        EnvPreset::PhysicalSky { elevation_deg, azimuth_deg, turbidity, ground_albedo } => {
            if !elevation_deg.is_finite() || !azimuth_deg.is_finite() {
                return Err("physical sky elevation and azimuth must be finite".to_string());
            }
            *elevation_deg = elevation_deg.clamp(-5.0, 89.9);
            *azimuth_deg = azimuth_deg.rem_euclid(360.0);
            if !turbidity.is_finite() || *turbidity < 1.0 {
                return Err("physical sky turbidity must be finite and >= 1.0".to_string());
            }
            if !ground_albedo.is_finite() || !(0.0..=1.0).contains(ground_albedo) {
                return Err("physical sky ground albedo must be in [0, 1]".to_string());
            }
        }
        _ => {}
    }
    Ok(e)
}

// ------------------------------------------------------------------------------------------------ maps

/// Decodes an equirectangular map to the renderer's convention (z up, row 0 at the zenith, `phi = atan2(y, x)` growing with the
/// column). Image files put `phi` the other way round seen from inside (the convention of Blender's environment texture), so the
/// columns are mirrored: text and asymmetric features of a map appear as in other renderers.
fn to_map(w: usize, h: usize, rgb: &[f32]) -> Result<HdriMap, String> {
    if w < 2 || h < 2 || rgb.len() < 3 * w * h {
        return Err(format!("environment map of {w} x {h} texels is empty or truncated"));
    }
    let mut out = vec![0f32; 3 * w * h];
    for i in 0..h {
        for j in 0..w {
            let s = 3 * (i * w + (w - 1 - j));
            let d = 3 * (i * w + j);
            for k in 0..3 {
                let v = rgb[s + k];
                out[d + k] = if v.is_finite() { v.max(0.0) } else { 0.0 };
            }
        }
    }
    Ok(HdriMap { w, h, rgb: out })
}

fn decode_hdr_bytes(bytes: &[u8], what: &str) -> Result<HdriMap, String> {
    // the size from the header first: a huge map is refused before it is decoded
    let (w, h) = image::ImageReader::with_format(std::io::Cursor::new(bytes), image::ImageFormat::Hdr)
        .into_dimensions()
        .map_err(|e| format!("{what}: {e}"))?;
    super::pt_scene::check_image_size(w as u64, h as u64, &format!("environment map {what}"))?;
    let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Hdr)
        .map_err(|e| format!("{what}: {e}"))?
        .to_rgb32f();
    let (w, h) = (img.width() as usize, img.height() as usize);
    to_map(w, h, img.as_raw())
}

fn decode_exr(path: &Path) -> Result<HdriMap, String> {
    use exr::prelude::*;
    let meta = exr::meta::MetaData::read_from_file(path, false).map_err(|e| format!("{}: {e}", path.display()))?;
    for hd in meta.headers.iter() {
        super::pt_scene::check_image_size(
            hd.layer_size.width() as u64,
            hd.layer_size.height() as u64,
            &format!("environment map {}", path.display()),
        )?;
    }
    let img = read_first_rgba_layer_from_file(
        path,
        |res: Vec2<usize>, _: &RgbaChannels| (res.width(), vec![0f32; 3 * res.width() * res.height()]),
        |px: &mut (usize, Vec<f32>), pos: Vec2<usize>, (r, g, b, _a): (f32, f32, f32, f32)| {
            let k = 3 * (pos.y() * px.0 + pos.x());
            px.1[k] = r;
            px.1[k + 1] = g;
            px.1[k + 2] = b;
        },
    )
    .map_err(|e| format!("{}: {e}", path.display()))?;
    let size = img.layer_data.size;
    to_map(size.width(), size.height(), &img.layer_data.channel_data.pixels.1)
}

/// Loads a bundled map or a `.hdr` / `.exr` file (relative paths: to `base_dir` when given, else to the working directory).
pub fn load_map(src: &str, base_dir: Option<&Path>) -> Result<HdriMap, String> {
    if let Some(b) = bundled(src) {
        return decode_hdr_bytes(b.bytes, b.id);
    }
    let p = Path::new(src.trim());
    let path = if p.is_absolute() || base_dir.is_none() {
        p.to_path_buf()
    } else {
        base_dir.map(|d| d.join(p)).unwrap_or_else(|| p.to_path_buf())
    };
    if !path.is_file() {
        return Err(format!("environment map {} not found", path.display()));
    }
    let lower = src.to_ascii_lowercase();
    if lower.ends_with(".exr") {
        decode_exr(&path)
    } else {
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        decode_hdr_bytes(&bytes, &path.display().to_string())
    }
}

/// Clamps every texel's luminance to `k` times the solid-angle mean luminance of the map (keeps the color).
fn clamp_peaks(m: &mut HdriMap, k: f64) {
    let cap = (k * m.mean_luminance()) as f32;
    if !(cap > 0.0) {
        return;
    }
    for px in m.rgb.chunks_exact_mut(3) {
        let l = lum([px[0], px[1], px[2]]);
        if l > cap {
            let s = cap / l;
            px.iter_mut().for_each(|c| *c *= s);
        }
    }
}

/// A prepared map with the constants the lighting needs, cached so that frames of a live view share one map (the scene update
/// then refits instead of rebuilding). The intensity and the rotation are not part of it: they are frame constants
/// (`Stage::env_scale`, `Stage::env_rot`), so that moving their sliders needs no new map, CDF or upload.
struct Prepared {
    key: String,
    map: Arc<HdriMap>,
    /// irradiance of the brightest plane orientation of the map at intensity 1 (luminance; independent of the rotation)
    e_max_unit: f64,
    /// irradiance of the +z plane at intensity 1 (luminance; independent of the rotation about z)
    e_ground_unit: f64,
}

/// The map `src` (bundled id or file, relative to `base_dir`) at intensity 1 and without rotation, with its peaks clamped when
/// `peaks_off`; with the irradiance of its brightest plane and of the +z plane. Cached (6 maps) by source, modification time
/// and `peaks_off`.
fn prepared(src: &str, base_dir: Option<&Path>, peaks_off: bool) -> Result<(Arc<HdriMap>, f64, f64), String> {
    static CACHE: Mutex<Vec<Prepared>> = Mutex::new(Vec::new());
    let resolved = if bundled(src).is_some() {
        format!("bundled:{}", src.trim().to_ascii_lowercase())
    } else {
        base_dir.map_or(src.to_string(), |d| d.join(src).display().to_string())
    };
    let mtime = if resolved.starts_with("bundled:") {
        0
    } else {
        std::fs::metadata(Path::new(&resolved))
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos())
    };
    let key = format!("{resolved}|{mtime}|{peaks_off}");
    if let Ok(c) = CACHE.lock()
        && let Some(p) = c.iter().find(|p| p.key == key)
    {
        return Ok((p.map.clone(), p.e_max_unit, p.e_ground_unit));
    }
    let mut m = load_map(src, base_dir)?;
    if peaks_off {
        clamp_peaks(&mut m, 100.0);
    }
    // the exposure reference of the map (the expensive search of PtLighting::derived, done once here)
    let e_max_unit =
        PtLighting { sun: None, env: Environment::Hdri(Arc::new(m.clone())), stage: Stage::default() }.derived().e_ref;
    let e = m.irradiance_z();
    let e_ground_unit = lum([e[0] as f32, e[1] as f32, e[2] as f32]) as f64;
    let map = Arc::new(m);
    if let Ok(mut c) = CACHE.lock() {
        if c.len() >= 6 {
            c.remove(0);
        }
        c.push(Prepared { key, map: map.clone(), e_max_unit, e_ground_unit });
    }
    Ok((map, e_max_unit, e_ground_unit))
}

// ------------------------------------------------------------------------------------------------ lighting

/// Angular radius of the studio's key light [rad] (a large soft box: soft shadows).
pub const STUDIO_KEY_RADIUS: f64 = 0.15;

/// The lighting of `env` for a scene whose viewer light points to `light_dir` (world, unit; `RenderScene::light`). Relative map
/// paths are resolved against `base_dir`. [`EnvSettings::default`] returns `PtLighting::key_light(light_dir)` unchanged.
pub fn lighting(env: &EnvSettings, light_dir: [f64; 3], base_dir: Option<&Path>) -> Result<PtLighting, String> {
    let env = validate(env.clone())?;
    let mut stage = Stage { ground: env.ground, ..Stage::default() };
    let k = env.intensity;
    match &env.preset {
        EnvPreset::Default => {
            let mut l = PtLighting::key_light(light_dir);
            if !env.sun {
                l.sun = None;
            }
            if k != 1.0 || !env.sun {
                // the exposure of intensity 1 with this sun
                let unit = l.derived().e_ref;
                stage.e_ref = Some(unit);
                if let Environment::Uniform(c) = &mut l.env {
                    *c = c.map(|x| x * k);
                }
                if let Some(sun) = l.sun.as_mut() {
                    sun.irradiance *= k as f64;
                }
            }
            l.stage = stage;
            Ok(l)
        }
        EnvPreset::Studio => {
            let (map, e_max_unit, e_ground_unit) = prepared("studio", None, false)?;
            stage.env_scale = k;
            stage.env_rot = env.rotation_deg.to_radians();
            // a key light as strong as the studio's own brightest orientation, soft (a large box) and from the viewer's light
            // (scaled by the intensity like the map; the exposure stays the one of intensity 1)
            let sun = env.sun.then(|| SunLight {
                dir: light_dir,
                irradiance: e_max_unit * k as f64,
                radius: STUDIO_KEY_RADIUS,
                color: [1.0; 3],
            });
            let e_sun_unit = if env.sun { e_max_unit } else { 0.0 };
            let e_sun_ground = sun.as_ref().map_or(0.0, |s| {
                s.irradiance * s.dir[2].max(0.0) / (s.dir.iter().map(|x| x * x).sum::<f64>()).sqrt().max(1e-300)
            });
            stage.e_ref = Some(e_sun_unit + e_max_unit);
            stage.e_ground = Some(e_ground_unit * k as f64 + e_sun_ground);
            Ok(PtLighting { sun, env: Environment::Hdri(map), stage })
        }
        EnvPreset::Hdri(src) => {
            let (map, e_max_unit, e_ground_unit) = prepared(src, base_dir, !env.sun)?;
            stage.env_scale = k;
            stage.env_rot = env.rotation_deg.to_radians();
            stage.e_ref = Some(e_max_unit);
            stage.e_ground = Some(e_ground_unit * k as f64);
            stage.env_visible = true;
            Ok(PtLighting { sun: None, env: Environment::Hdri(map), stage })
        }
        EnvPreset::SolarVacuum { elevation_deg, azimuth_deg, irradiance_w_m2, angular_diam_deg } => {
            let dir = sun_dir_from_el_az(*elevation_deg, *azimuth_deg + env.rotation_deg);
            let rad = (*angular_diam_deg as f64 * 0.5).to_radians();
            let irr = (*irradiance_w_m2 as f64) * (k as f64);
            let sun = env.sun.then(|| SunLight {
                dir,
                irradiance: irr,
                radius: rad,
                color: [1.0; 3],
            });
            stage.env_visible = true;
            stage.e_ref = Some(irr.max(1e-6));
            stage.e_ground = Some(irr * dir[2].max(0.0));
            Ok(PtLighting { sun, env: Environment::Uniform([0.0; 3]), stage })
        }
        EnvPreset::PhysicalSky { elevation_deg, azimuth_deg, turbidity, ground_albedo } => {
            let (map, sun_rgb, sun_irr, e_max_unit, e_ground_unit) =
                prepared_physical_sky(*elevation_deg, *azimuth_deg, *turbidity, *ground_albedo);
            let dir = sun_dir_from_el_az(*elevation_deg, *azimuth_deg + env.rotation_deg);
            stage.env_scale = k;
            stage.env_rot = env.rotation_deg.to_radians();
            stage.env_visible = true;
            let sun = (env.sun && sun_irr > 0.0).then(|| SunLight {
                dir,
                irradiance: sun_irr * (k as f64),
                radius: 0.533_f64.to_radians() * 0.5,
                color: sun_rgb,
            });
            let e_sun_ground = sun.as_ref().map_or(0.0, |s| s.irradiance * s.dir[2].max(0.0));
            stage.e_ref = Some((e_max_unit + sun_irr).max(1e-6));
            stage.e_ground = Some(e_ground_unit * k as f64 + e_sun_ground);
            Ok(PtLighting { sun, env: Environment::Hdri(map), stage })
        }
    }
}

/// Unit direction pointing toward the sun in Z-up world coordinates.
pub fn sun_dir_from_el_az(elevation_deg: f32, azimuth_deg: f32) -> [f64; 3] {
    let el = (elevation_deg as f64).to_radians();
    let az = (azimuth_deg as f64).to_radians();
    [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
}

/// Generates and caches a physical clear-sky Rayleigh + Mie equirectangular radiance map (`[W/(m²·sr)]`
/// linear Rec.709 RGB) and matching atmospheric-transmitted solar irradiance using Kasten–Young (1989)
/// optical air mass and ASTM E490 AM0 solar constant (`1361 W/m²`).
fn prepared_physical_sky(
    elevation_deg: f32,
    azimuth_deg: f32,
    turbidity: f32,
    ground_albedo: f32,
) -> (Arc<HdriMap>, [f32; 3], f64, f64, f64) {
    struct SkyCache {
        key: (u32, u32, u32, u32),
        map: Arc<HdriMap>,
        sun_rgb: [f32; 3],
        sun_irr: f64,
        e_max_unit: f64,
        e_ground_unit: f64,
    }
    static CACHE: Mutex<Vec<SkyCache>> = Mutex::new(Vec::new());
    let key = (
        elevation_deg.to_bits(),
        azimuth_deg.to_bits(),
        turbidity.to_bits(),
        ground_albedo.to_bits(),
    );
    if let Ok(c) = CACHE.lock()
        && let Some(hit) = c.iter().find(|x| x.key == key)
    {
        return (hit.map.clone(), hit.sun_rgb, hit.sun_irr, hit.e_max_unit, hit.e_ground_unit);
    }

    let sun_dir = sun_dir_from_el_az(elevation_deg, azimuth_deg);
    let mu_s = sun_dir[2].max(0.0);
    // Kasten & Young (1989) relative optical air mass
    let am = if elevation_deg > -2.0 {
        let el_c = (elevation_deg as f64).max(0.2);
        1.0 / (el_c.to_radians().sin() + 0.50572 * (el_c + 6.07995).powf(-1.6364))
    } else {
        40.0
    };
    // Representative Rayleigh (R/G/B ≈ 610/540/460 nm) and Mie aerosol optical depths (Gueymard / Kasten)
    let tau_r = [0.068_f64, 0.112_f64, 0.208_f64];
    let beta_a = (0.04608 * turbidity as f64 - 0.04586).max(0.0);
    let tau_m = [
        beta_a * (0.610_f64).powf(-1.3),
        beta_a * (0.540_f64).powf(-1.3),
        beta_a * (0.460_f64).powf(-1.3),
    ];
    let t_sun = [
        (-(tau_r[0] + tau_m[0]) * am).exp(),
        (-(tau_r[1] + tau_m[1]) * am).exp(),
        (-(tau_r[2] + tau_m[2]) * am).exp(),
    ];
    // ASTM E490 AM0 solar constant integrated over broadband
    const AM0_W_M2: f64 = 1361.0;
    let sun_irr_rgb = [AM0_W_M2 * t_sun[0], AM0_W_M2 * t_sun[1], AM0_W_M2 * t_sun[2]];
    let sun_irr = (0.2126 * sun_irr_rgb[0] + 0.7152 * sun_irr_rgb[1] + 0.0722 * sun_irr_rgb[2]).max(0.0);
    let sun_rgb = if sun_irr > 1e-6 && elevation_deg > -0.5 {
        [
            (sun_irr_rgb[0] / sun_irr) as f32,
            (sun_irr_rgb[1] / sun_irr) as f32,
            (sun_irr_rgb[2] / sun_irr) as f32,
        ]
    } else {
        [1.0; 3]
    };
    let sun_irr_final = if elevation_deg > -0.5 { sun_irr } else { 0.0 };

    // Build 128 x 64 equirectangular sky radiance map [W/(m^2 * sr)]
    let (w, h) = (128usize, 64usize);
    let mut rgb = vec![0.0_f32; 3 * w * h];
    let g_mie = 0.76_f64;
    let g2 = g_mie * g_mie;
    let inv_4pi = 1.0 / (4.0 * std::f64::consts::PI);
    // Diffuse ground bounce radiance from sun + approximate sky dome
    let sky_est = AM0_W_M2 * 0.14 * mu_s.powf(0.6);
    let ground_rad = [
        ((sun_irr_rgb[0] * mu_s + sky_est * 0.85) * ground_albedo as f64 / std::f64::consts::PI) as f32,
        ((sun_irr_rgb[1] * mu_s + sky_est * 0.98) * ground_albedo as f64 / std::f64::consts::PI) as f32,
        ((sun_irr_rgb[2] * mu_s + sky_est * 1.25) * ground_albedo as f64 / std::f64::consts::PI) as f32,
    ];
    for i in 0..h {
        let v = (i as f64 + 0.5) / h as f64;
        let theta = v * std::f64::consts::PI;
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        for j in 0..w {
            let u = (j as f64 + 0.5) / w as f64;
            let phi = u * 2.0 * std::f64::consts::PI;
            let dir = [sin_t * phi.cos(), sin_t * phi.sin(), cos_t];
            let k = 3 * (i * w + j);
            if cos_t <= 0.0 {
                rgb[k] = ground_rad[0].max(0.0);
                rgb[k + 1] = ground_rad[1].max(0.0);
                rgb[k + 2] = ground_rad[2].max(0.0);
                continue;
            }
            let cos_g = (dir[0] * sun_dir[0] + dir[1] * sun_dir[1] + dir[2] * sun_dir[2]).clamp(-1.0, 1.0);
            let p_rayleigh = 0.75 * (1.0 + cos_g * cos_g) * inv_4pi;
            let p_mie = (1.0 - g2) / (4.0 * std::f64::consts::PI * (1.0 + g2 - 2.0 * g_mie * cos_g).powf(1.5));
            let m_view = 1.0 / (cos_t.max(0.04) + 0.50572 * (cos_t.asin().to_degrees() + 6.07995).powf(-1.6364));
            let horizon_lift = (1.0 - cos_t).powi(3);
            let twilight = ((elevation_deg as f64 + 5.0) / 10.0).clamp(0.0, 1.0);
            for ch in 0..3 {
                let ssa_m = 0.90;
                let tau_tot = tau_r[ch] + tau_m[ch];
                let atten_v = (-tau_tot * m_view).exp();
                let scatter = (tau_r[ch] * p_rayleigh + ssa_m * tau_m[ch] * p_mie)
                    * (t_sun[ch] - atten_v).abs().max(1e-4)
                    / (tau_tot * (am - m_view).abs().max(0.25));
                // Include modest multiple-scattering floor so zenith never turns black
                let ms_floor = (tau_r[ch] * 0.55 + tau_m[ch] * 0.45) * (0.35 + 0.65 * horizon_lift) * mu_s * inv_4pi;
                let l_val = AM0_W_M2 * (scatter * (0.85 + 0.4 * mu_s) + ms_floor) * twilight;
                rgb[k + ch] = (l_val.max(0.0)) as f32;
            }
        }
    }
    let map = HdriMap { w, h, rgb };
    let e_max_unit =
        PtLighting { sun: None, env: Environment::Hdri(Arc::new(map.clone())), stage: Stage::default() }.derived().e_ref;
    let e = map.irradiance_z();
    let e_ground_unit = lum([e[0] as f32, e[1] as f32, e[2] as f32]) as f64;
    let map = Arc::new(map);
    if let Ok(mut c) = CACHE.lock() {
        if c.len() >= 8 {
            c.remove(0);
        }
        c.push(SkyCache { key, map: map.clone(), sun_rgb, sun_irr: sun_irr_final, e_max_unit, e_ground_unit });
    }
    (map, sun_rgb, sun_irr_final, e_max_unit, e_ground_unit)
}
