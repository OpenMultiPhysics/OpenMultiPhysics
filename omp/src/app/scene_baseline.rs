//! Scripted check of the 3D scene, without a window (`OMP_SCENE_BASELINE=<dir> omp`).
//!
//! For every example with 3D visuals it builds the model's visuals and initial snapshot (the path of the example
//! thumbnails, no run), builds the projected [`Scene`] for two fixed cameras exactly as the viewer does, and writes into
//! `<dir>`: a stable hash of the scene (every triangle, sphere, segment, overlay marker, label and anchor, as f32 / f64 bit
//! patterns in order), the software z-buffer rendering at 800 x 600 as PNG, and `index.json`. Running it before and after a
//! change of the scene code and comparing the two indexes shows whether the raster output changed.
//!
//! `OMP_SCENE_BASELINE_PART=k/n` handles only the examples with `index % n == k` (the index file is then `index_k_n.json`),
//! `OMP_SCENE_BASELINE_ONLY=id1,id2` only those examples.
//!
//! `OMP_SCENE_BASELINE_MAG=<folder>` adds the 3D magnetics cases (`omp::render::baseline::mag_cases` of the Helmholtz coil
//! pair and of the scratch models kept in the folder, both cameras, entries `<kind>_<case>`) and writes them to
//! `index_mag.json` instead; the folder holds the cached runs (made when they do not exist).

use super::view3d::{Scene, baseline_frame, baseline_mag_frame};
use eframe::egui::Color32;
use std::path::Path;

const W: usize = 800;
const H: usize = 600;

/// FNV-1a over the bytes written.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn u32(&mut self, x: u32) {
        self.bytes(&x.to_le_bytes());
    }
    fn u64(&mut self, x: u64) {
        self.bytes(&x.to_le_bytes());
    }
    fn f32(&mut self, x: f32) {
        self.u32(x.to_bits());
    }
    fn f64(&mut self, x: f64) {
        self.u64(x.to_bits());
    }
    fn col(&mut self, c: Color32) {
        self.bytes(&c.to_array());
    }
    fn pos(&mut self, p: eframe::egui::Pos2) {
        self.f32(p.x);
        self.f32(p.y);
    }
}

/// Hash of the full contents of a projected scene.
pub(super) fn scene_hash(sc: &Scene) -> (u64, [usize; 3]) {
    let mut h = Fnv::new();
    let c = sc.cam;
    for v in [c.eye, c.r, c.u, c.f, sc.light] {
        v.iter().for_each(|x| h.f64(*x));
    }
    for x in [c.focal, c.ortho_scale, c.ortho_inv_far] {
        h.f64(x);
    }
    h.u32(c.ortho as u32);
    h.pos(c.c);
    h.pos(c.view.min);
    h.pos(c.view.max);
    h.u64(sc.tris.len() as u64);
    for t in &sc.tris {
        t.p.iter().for_each(|p| h.pos(*p));
        t.d.iter().for_each(|d| h.f32(*d));
        t.colors.iter().for_each(|c| h.col(*c));
        h.u32(t.comp);
        h.u32(t.blend as u32);
    }
    h.u64(sc.spheres.len() as u64);
    for s in &sc.spheres {
        s.c.iter().for_each(|x| h.f32(*x));
        h.f32(s.r);
        h.pos(s.bounds.min);
        h.pos(s.bounds.max);
        s.axes.iter().flatten().for_each(|x| h.f32(*x));
        s.colors.iter().flatten().for_each(|x| h.f32(*x));
        h.u32(s.comp);
    }
    h.u64(sc.segs.len() as u64);
    for s in &sc.segs {
        h.pos(s.a);
        h.pos(s.b);
        h.f32(s.za);
        h.f32(s.zb);
        h.f32(s.r);
        h.bytes(&s.rgba);
        h.u32(s.id);
    }
    h.u64(sc.overlay.len() as u64);
    for (pts, st) in &sc.overlay {
        h.u64(pts.len() as u64);
        pts.iter().for_each(|p| h.pos(*p));
        h.f32(st.width);
        h.col(st.color);
    }
    h.u64(sc.labels.len() as u64);
    for (p, t, c) in &sc.labels {
        h.pos(*p);
        h.bytes(t.as_bytes());
        h.col(*c);
    }
    h.u64(sc.anchors.len() as u64);
    for (id, p) in &sc.anchors {
        h.u32(*id);
        h.pos(*p);
    }
    (h.0, [sc.tris.len(), sc.spheres.len(), sc.segs.len()])
}

/// Themes requested via `OMP_SCENE_BASELINE_THEME` (`light` [default], `dark`, or `both`).
fn baseline_themes() -> Vec<(bool, &'static str)> {
    match std::env::var("OMP_SCENE_BASELINE_THEME").unwrap_or_default().to_ascii_lowercase().as_str() {
        "dark" => vec![(true, "_dark")],
        "both" => vec![(false, ""), (true, "_dark")],
        _ => vec![(false, "")],
    }
}

/// Writes the baseline into `dir` (called from `main` when `OMP_SCENE_BASELINE` is set).
pub fn run(dir: &Path) -> std::io::Result<()> {
    let themes = baseline_themes();
    if themes.len() == 1 {
        return run_themed(dir, themes[0].0, themes[0].1);
    }
    for (dark, suffix) in themes {
        run_themed(dir, dark, suffix)?;
    }
    Ok(())
}

/// Writes the baseline into `dir` for a specific theme (`dark: false` = light, `dark: true` = dark).
pub fn run_themed(dir: &Path, dark: bool, suffix: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    if let Ok(cache) = std::env::var("OMP_SCENE_BASELINE_MAG") {
        return run_mag_themed(dir, Path::new(&cache), dark, suffix);
    }
    let part = std::env::var("OMP_SCENE_BASELINE_PART").ok().and_then(|s| {
        let (k, n) = s.split_once('/')?;
        Some((k.parse::<usize>().ok()?, n.parse::<usize>().ok()?.max(1)))
    });
    let only: Vec<String> = std::env::var("OMP_SCENE_BASELINE_ONLY")
        .map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
        .unwrap_or_default();
    let demos = omp::demos::demos();
    let mut entries = vec![];
    let mut sweep_hash = Fnv::new();
    let theme_name = if dark { "dark" } else { "light" };
    for (i, d) in demos.iter().enumerate() {
        if part.is_some_and(|(k, n)| i % n != k) || (!only.is_empty() && !only.iter().any(|x| x == d.id)) {
            continue;
        }
        let t0 = std::time::Instant::now();
        let p = (d.build)();
        let pv = omp::run::preview(&p);
        if pv.visuals.is_empty() {
            continue;
        }
        for cam in 0..2u8 {
            let mut hash = (0u64, [0usize; 3]);
            let img = baseline_frame(&pv.visuals, &pv.snap, cam, W, H, dark, &mut |sc| hash = scene_hash(sc));
            let mut px = Fnv::new();
            let bytes: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
            px.bytes(&bytes);
            let name = format!("{}_cam{}{}.png", d.id, cam, suffix);
            if let Some(buf) = image::RgbaImage::from_raw(W as u32, H as u32, bytes) {
                let _ = buf.save(dir.join(&name));
            }
            sweep_hash.u64(hash.0);
            entries.push(format!("    {{\"id\": \"{}\", \"cam\": {}, \"theme\": \"{}\", \"scene_hash\": \"{:016x}\", \"png_hash\": \"{:016x}\", \"tris\": {}, \"spheres\": {}, \"segs\": {}, \"png\": \"{}\"}}", d.id, cam, theme_name, hash.0, px.0, hash.1[0], hash.1[1], hash.1[2], name));
        }
        eprintln!("scene baseline ({theme_name}): {} ({:.1} s)", d.id, t0.elapsed().as_secs_f64());
    }
    let file = match part {
        Some((k, n)) => format!("index_{k}_{n}{suffix}.json"),
        None => format!("index{suffix}.json"),
    };
    let json = format!(
        "{{\n  \"size\": [{W}, {H}],\n  \"theme\": \"{theme_name}\",\n  \"sweep_hash\": \"{:016x}\",\n  \"entries\": [\n{}\n  ]\n}}\n",
        sweep_hash.0,
        entries.join(",\n")
    );
    std::fs::write(dir.join(file), json)
}

/// The 3D magnetics cases of the baseline (`OMP_SCENE_BASELINE_MAG`).
fn run_mag_themed(dir: &Path, cache_dir: &Path, dark: bool, suffix: &str) -> std::io::Result<()> {
    let scenarios = omp::render::baseline::mag_scenarios(cache_dir).map_err(std::io::Error::other)?;
    let mut entries = vec![];
    let mut sweep_hash = Fnv::new();
    let theme_name = if dark { "dark" } else { "light" };
    for sc in &scenarios {
        let Some(viz) = sc.result.mag_3d.as_ref() else { continue };
        for case in omp::render::baseline::mag_cases(sc.kind, viz) {
            for cam in 0..2u8 {
                let mut hash = (0u64, [0usize; 3]);
                let Some(img) = baseline_mag_frame(sc, &case, cam, W, H, dark, &mut |s| hash = scene_hash(s)) else {
                    continue;
                };
                let mut px = Fnv::new();
                let bytes: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
                px.bytes(&bytes);
                let id = format!("{}_{}", sc.kind.id(), case.name);
                let name = format!("{id}_cam{cam}{suffix}.png");
                if let Some(buf) = image::RgbaImage::from_raw(W as u32, H as u32, bytes) {
                    let _ = buf.save(dir.join(&name));
                }
                sweep_hash.u64(hash.0);
                entries.push(format!("    {{\"id\": \"{id}\", \"cam\": {cam}, \"theme\": \"{theme_name}\", \"scene_hash\": \"{:016x}\", \"png_hash\": \"{:016x}\", \"tris\": {}, \"spheres\": {}, \"segs\": {}, \"png\": \"{name}\"}}", hash.0, px.0, hash.1[0], hash.1[1], hash.1[2]));
            }
            eprintln!("scene baseline ({theme_name}): magnetics {} case {}", sc.kind.id(), case.name);
        }
    }
    let json = format!(
        "{{\n  \"size\": [{W}, {H}],\n  \"theme\": \"{theme_name}\",\n  \"sweep_hash\": \"{:016x}\",\n  \"entries\": [\n{}\n  ]\n}}\n",
        sweep_hash.0,
        entries.join(",\n")
    );
    std::fs::write(dir.join(format!("index_mag{suffix}.json")), json)
}
