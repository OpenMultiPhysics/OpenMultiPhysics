//! The check of the geometry stages: the mesh-shader (MS) and the compute (CX) wrapper of every
//! stage must draw the same image, the GPU isosurface must match the CPU one on the same grid, and the frame times of the
//! three paths are reported.
//!
//! [`check_g3m`] needs a device; without one it returns a report that says so. Images and `g3m.json` go to the output
//! directory. A path that the device lacks (mesh shaders) is reported as `skipped`, it does not fail the check.

use super::bench::{self, CLEAR, COLOR_FORMAT, DEPTH_FORMAT, GeoBenchOptions, Target, compare, time_path};
use super::cx::{TriDraw, begin_draw_pass};
use super::expand::{ExpandCx, ExpandGpu, ExpandInput, ExpandMs};
use super::iso::{IsoCx, IsoMs, IsoSpace, compare_meshes, cpu_isosurface};
use super::meshlet::{MeshletCache, MeshletParams};
use super::select::select_path;
use super::{Camera, FrameUniforms, GeoMesh, GeoParams, SPIKE_LIGHT, default_lut, frustum_planes, mvp_of_cam};
use crate::baseline;
use crate::cpu_raster;
use crate::device::RenderDevice;
use crate::export::{StillSource, write_png};
use crate::project::project;
use crate::raster::GpuRaster;
use crate::volume::{VolumeGpu, VolumeGrid};
use serde_json::{Value, json};
use std::path::Path;
use std::time::Instant;

/// The examples of the check: an FE solid, a CSG solid, a vehicle with a ground plane and a particle bed.
pub const EXAMPLES: [&str; 4] = ["fea_basic", "csg_bracket", "hmmwv", "granular_settling"];

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
/// Pixels of an image that may differ by more than 2 levels from another path's (rasterization ties), as a fraction.
const PIXEL_TIE_FRACTION: f64 = 5e-5;
/// The same against the CPU path, whose projection rounds differently from the GPU's (edge pixels of dense meshes).
const PIXEL_TIE_FRACTION_CPU: f64 = 5e-4;
/// Smallest fraction of the image that the CPU path must cover for the comparison to mean anything.
const MIN_FOREGROUND: f64 = 0.002;
/// Largest fraction of pixels whose foreground mask (vs background) may differ between GPU and software raster.
/// Raw RGB differs intentionally because `GpuRaster` uses per-pixel linear studio PBR/AgX shading while `cpu_raster`
/// uses baked per-vertex gamma Lambert shading.
const RASTER_SILHOUETTE_DIFF: f64 = 0.01;
/// Largest synthetic displacement of the mesh stage [fraction of the model radius].
const AMPLITUDE: f32 = 0.02;

/// Runs the whole check and writes the images and `g3m.json` to `out_dir`. The value has `pass` (`true`, `false`, or `null`
/// when the check could not run), the path the engine selects, and one entry per part.
pub fn check_g3m(out_dir: &Path) -> Value {
    let _ = std::fs::create_dir_all(out_dir);
    let rd = match RenderDevice::create(&Default::default()) {
        Ok(rd) => rd,
        Err(e) => return json!({ "pass": null, "skipped": format!("no render device: {e}") }),
    };
    let has_ms = rd.request.mesh_shaders;
    let mut parts = serde_json::Map::new();
    let mut verdicts: Vec<Option<bool>> = Vec::new();

    let mut examples = serde_json::Map::new();
    for id in EXAMPLES {
        if !wanted(id) {
            continue;
        }
        let r = match check_example(&rd, id, out_dir) {
            Ok(v) => v,
            Err(e) => json!({ "pass": false, "error": e }),
        };
        verdicts.push(r["pass"].as_bool());
        examples.insert(id.to_string(), r);
    }
    parts.insert("examples".into(), Value::Object(examples));

    if wanted("iso") {
        let iso = check_iso(&rd, out_dir);
        verdicts.push(iso["pass"].as_bool());
        parts.insert("isosurface".into(), iso);
    }
    if wanted("expand") {
        let expand = check_expand(&rd, out_dir);
        verdicts.push(expand["pass"].as_bool());
        parts.insert("expand".into(), expand);
    }

    let failed = verdicts.iter().any(|v| *v == Some(false));
    let pass = if failed { Some(false) } else { Some(true) };
    let report = json!({
        "pass": pass,
        "adapter": rd.caps.summary_line(),
        "selected_path": select_path(&rd).status(),
        "mesh_shaders": has_ms,
        "parts": Value::Object(parts),
        "device_errors": rd.take_errors(),
    });
    let _ = std::fs::write(out_dir.join("g3m.json"), serde_json::to_string_pretty(&report).unwrap_or_default());
    report
}

/// `OMP_G3M_ONLY=fea_basic,iso` limits the check to the named parts (examples, `iso`, `expand`); unset runs all.
fn wanted(part: &str) -> bool {
    std::env::var("OMP_G3M_ONLY").map_or(true, |v| v.split(',').any(|p| p.trim() == part))
}

fn png(out_dir: &Path, name: &str, w: u32, h: u32, rgba: &[u8]) {
    if let Err(e) = write_png(&out_dir.join(format!("g3m_{name}.png")), w, h, rgba) {
        eprintln!("g3m: {e}");
    }
}

/// Render space of the check: the origin is the eye, the depth range brackets the model.
fn camera_of(g: &GeoMesh, cam: &crate::project::Cam, w: u32, h: u32) -> Camera {
    let n = g.rest.len().max(1) as f32;
    let c = g.rest.iter().fold([0.0f32; 3], |a, r| [a[0] + r[0] / n, a[1] + r[1] / n, a[2] + r[2] / n]);
    let radius = g
        .rest
        .iter()
        .map(|r| ((r[0] - c[0]).powi(2) + (r[1] - c[1]).powi(2) + (r[2] - c[2]).powi(2)).sqrt())
        .fold(1e-3f32, f32::max);
    let d = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
    let near = (0.5 * (d - radius)).max(0.01 * d).max(1e-3);
    let far = 2.0 * (d + radius);
    let view_proj = mvp_of_cam(cam, w as f32, h as f32, near, far);
    Camera { eye: [0.0; 3], view_proj, planes: frustum_planes(&view_proj) }
}

fn path_entry<'a>(report: &'a bench::GeoReport, name: &str) -> Option<&'a bench::PathReport> {
    report.paths.iter().find(|p| p.path == name && p.error.is_none())
}

/// One example: the three paths on the meshlet mesh of its baseline scene, and the GPU raster against the software one.
fn check_example(rd: &RenderDevice, id: &str, out_dir: &Path) -> Result<Value, String> {
    let project_model = omp_core::demo_registry::build_demo(id)?;
    let src = StillSource::from_preview(id, &project_model);
    let snap = src.frames.last().ok_or("the preview has no frame")?;
    let (w, h) = (WIDTH, HEIGHT);
    let b = baseline::baseline_scene(&src.visuals, snap, 0, w as usize, h as usize, true);

    let lim = &rd.caps.mesh_limits;
    let params = if rd.request.mesh_shaders {
        MeshletParams::for_limits(lim.max_mesh_output_vertices, lim.max_mesh_output_primitives)
    } else {
        MeshletParams::default()
    };
    let mut cache = MeshletCache::new(4);
    let t0 = Instant::now();
    let g = GeoMesh::from_render_scene(&b.scene, b.cam.eye, params, AMPLITUDE, Some(&mut cache));
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;
    // the second build of the same topology comes from the cache
    let t1 = Instant::now();
    let _ = GeoMesh::from_render_scene(&b.scene, b.cam.eye, params, AMPLITUDE, Some(&mut cache));
    let cached_ms = t1.elapsed().as_secs_f64() * 1e3;
    if g.triangles.is_empty() {
        return Err("the scene has no opaque triangles".into());
    }

    let cam = camera_of(&g, &b.cam, w, h);
    let opts =
        GeoBenchOptions { width: w, height: h, frames: 20, in_flight: 4, amplitude: AMPLITUDE, camera: Some(cam) };
    let (report, images) = bench::run_geom_bench_mesh(rd, &g, params, build_ms, &opts)?;
    let image = |name: &str| images.iter().find(|(n, _)| n == name).map(|(_, p)| p);
    for (name, rgba) in &images {
        png(out_dir, &format!("{id}_{name}"), w, h, rgba);
    }

    // A match must not be vacuous: the CPU image has to show the model, every path has to draw meshlets, and each image has to
    // agree with the CPU one. Pixels may differ by rasterization ties (coplanar triangles, fused multiply-add in the vertex
    // stage) on a few pixels only.
    let mut problems: Vec<String> = Vec::new();
    let tol = ((w * h) as f64 * PIXEL_TIE_FRACTION).ceil() as u32;
    let tol_cpu = ((w * h) as f64 * PIXEL_TIE_FRACTION_CPU).ceil() as u32;
    let foreground = |img: &[u8]| -> f64 {
        let bg = [(CLEAR.r * 255.0).round() as i32, (CLEAR.g * 255.0).round() as i32, (CLEAR.b * 255.0).round() as i32];
        img.chunks_exact(4).filter(|p| (0..3).any(|c| (p[c] as i32 - bg[c]).abs() > 4)).count() as f64 / (w * h) as f64
    };
    let cpu_fg = image("cpu").map(|i| foreground(i));
    if cpu_fg.is_none_or(|f| f < MIN_FOREGROUND) {
        problems.push(format!("the CPU image shows (almost) nothing: foreground {cpu_fg:?}"));
    }
    let mut vs_cpu = serde_json::Map::new();
    for name in ["cx", "cx_cone", "ms", "ms_cone"] {
        let Some(img) = image(name) else { continue };
        let p = path_entry(&report, name);
        let visible = p.and_then(|p| p.visible_meshlets).unwrap_or(0);
        let fg = foreground(img);
        let (max, over) = image("cpu").map_or((0, u32::MAX), |c| compare(c, img));
        vs_cpu.insert(
            name.into(),
            json!({ "visible_meshlets": visible, "foreground": fg, "max_channel_diff": max, "pixels_over_2": over }),
        );
        if visible == 0 {
            problems.push(format!("{name}: no visible meshlets"));
        }
        // the cone variants cull faces of open or thin parts: only checked against the other path, not the CPU image
        if !name.ends_with("_cone") && over > tol_cpu {
            problems.push(format!("{name}: {over} pixels differ from the CPU image (limit {tol_cpu})"));
        }
    }
    let mut ms_vs_cx = Value::Null;
    match (image("cx"), image("ms")) {
        (Some(cx), Some(ms)) => {
            let (max, over) = compare(cx, ms);
            if over > tol {
                problems.push(format!("ms vs cx: {over} pixels differ (limit {tol})"));
            }
            ms_vs_cx = json!({ "max_channel_diff": max, "pixels_over_2": over, "identical": over == 0 });
        }
        (None, _) => problems.push("no CX image".into()),
        (Some(_), None) => {
            if rd.request.mesh_shaders {
                problems.push("no MS image although the device has mesh shaders".into());
            } else {
                ms_vs_cx = json!({ "skipped": "no mesh shader image on this device" });
            }
        }
    }
    let ms_cone_vs_cx_cone = match (image("cx_cone"), image("ms_cone")) {
        (Some(cx), Some(ms)) => {
            let (max, over) = compare(cx, ms);
            if over > tol {
                problems.push(format!("ms_cone vs cx_cone: {over} pixels differ (limit {tol})"));
            }
            json!({ "max_channel_diff": max, "pixels_over_2": over })
        }
        _ => Value::Null,
    };
    let ms = |name: &str| path_entry(&report, name).map(|p| p.frame_ms_median);
    let times = json!({
        "cpu_ms": ms("cpu"), "cx_ms": ms("cx"), "ms_ms": ms("ms"),
        "cpu_pipelined_ms": path_entry(&report, "cpu").map(|p| p.pipelined_ms_median),
        "cx_pipelined_ms": path_entry(&report, "cx").map(|p| p.pipelined_ms_median),
        "ms_pipelined_ms": path_entry(&report, "ms").map(|p| p.pipelined_ms_median),
    });

    // GPU raster against the software rasterizer: verify non-error rendering, primitive output, and silhouette agreement
    // (raw RGB differs intentionally because GpuRaster uses per-pixel linear studio PBR/AgX while cpu_raster uses baked
    // per-vertex gamma shading; mean_abs_diff and fraction_over_24 are kept informational).
    let raster = (|| -> Result<Value, String> {
        let mut gr = GpuRaster::new(rd)?;
        let _ = gr.render(rd, &b.scene, &b.cam, b.bg, w as usize, h as usize, false)?;
        let out = gr.render(rd, &b.scene, &b.cam, b.bg, w as usize, h as usize, false)?;
        let t = Instant::now();
        let sc = project(&b.scene, &b.cam);
        let soft = cpu_raster::rasterize(&sc, emath::Pos2::ZERO, w as usize, h as usize, 1.0, b.bg, false);
        let soft_ms = t.elapsed().as_secs_f64() * 1e3;
        let (a, s) = (out.raster.rgba_bytes(), soft.rgba_bytes());
        let bg = b.bg.to_array();
        let (mut sum, mut over) = (0u64, 0u64);
        let (mut gpu_fg_px, mut cpu_fg_px, mut sil_diff_px) = (0u64, 0u64, 0u64);
        for (p, q) in a.chunks_exact(4).zip(s.chunks_exact(4)) {
            let d = (0..3).map(|c| (p[c] as i32 - q[c] as i32).unsigned_abs()).max().unwrap_or(0);
            sum += d as u64;
            if d > 24 {
                over += 1;
            }
            let fg_g = (0..3).any(|c| (p[c] as i32 - bg[c] as i32).abs() > 4);
            let fg_c = (0..3).any(|c| (q[c] as i32 - bg[c] as i32).abs() > 4);
            gpu_fg_px += fg_g as u64;
            cpu_fg_px += fg_c as u64;
            sil_diff_px += (fg_g != fg_c) as u64;
        }
        let n = (a.len() / 4).max(1) as f64;
        png(out_dir, &format!("{id}_raster_gpu"), w, h, &a);
        png(out_dir, &format!("{id}_raster_cpu"), w, h, &s);
        Ok(json!({
            "samples": out.samples,
            "gpu_prepare_ms": out.prepare_ms, "gpu_ms": out.gpu_ms, "gpu_readback_ms": out.readback_ms,
            "cpu_project_and_raster_ms": soft_ms,
            "mean_abs_diff": sum as f64 / n, "fraction_over_24": over as f64 / n,
            "gpu_foreground": gpu_fg_px as f64 / n,
            "cpu_foreground": cpu_fg_px as f64 / n,
            "silhouette_diff_fraction": sil_diff_px as f64 / n,
            "shading_note": "mean_abs_diff and fraction_over_24 are informational (GpuRaster uses linear studio PBR/AgX; cpu_raster uses baked per-vertex gamma shading)",
            "triangles": out.triangles, "spheres": out.spheres, "segments": out.segments,
        }))
    })()
    .unwrap_or_else(|e| json!({ "error": e }));
    if !raster["error"].is_null() {
        problems.push(format!("GPU raster failed: {}", raster["error"]));
    } else {
        let prims = raster["triangles"].as_u64().unwrap_or(0)
            + raster["spheres"].as_u64().unwrap_or(0)
            + raster["segments"].as_u64().unwrap_or(0);
        if prims == 0 {
            problems.push("GPU raster rendered no primitives".into());
        }
        match (
            raster["gpu_foreground"].as_f64(),
            raster["cpu_foreground"].as_f64(),
            raster["silhouette_diff_fraction"].as_f64(),
        ) {
            (Some(gf), Some(cf), Some(sd)) => {
                if cf >= MIN_FOREGROUND && gf < MIN_FOREGROUND {
                    problems.push(format!("GPU raster image is nearly blank: gpu_foreground {gf:.4}, cpu_foreground {cf:.4}"));
                }
                if sd > RASTER_SILHOUETTE_DIFF {
                    problems.push(format!(
                        "GPU raster silhouette differs from the software raster: fraction {sd:.4} (limit {RASTER_SILHOUETTE_DIFF})"
                    ));
                }
            }
            _ => problems.push("GPU raster did not produce comparison metrics".into()),
        }
    }

    // the triangles of the selected path as the path tracer BVH would read them
    let engine = super::engine::MeshGeometry::new(rd, &g, COLOR_FORMAT, DEPTH_FORMAT, 1);
    let tri_readback = engine.readback_triangles(rd).map(|t| t.len()).map_err(|e| e.to_string());

    if tri_readback.as_ref().is_ok_and(|n| *n == 0) || tri_readback.is_err() {
        problems.push(format!("readback_triangles: {tri_readback:?}"));
    }

    Ok(json!({
        "pass": problems.is_empty(),
        "problems": problems,
        "cpu_foreground": cpu_fg,
        "vs_cpu": Value::Object(vs_cpu),
        "vertices": report.vertices, "triangles": report.triangles, "meshlets": report.meshlets,
        "meshlet_build_ms": build_ms, "meshlet_cached_build_ms": cached_ms, "cache_hits": cache.hits,
        "ms_vs_cx": ms_vs_cx,
        "ms_cone_vs_cx_cone": ms_cone_vs_cx_cone,
        "paths": report.paths,
        "frame_times": times,
        "selected_path": engine.status(),
        "readback_triangles": tri_readback.as_ref().ok(),
        "readback_error": tri_readback.err(),
        "raster": raster,
        "msl_passthrough": report.msl_passthrough,
        "device_errors": report.device_errors,
    }))
}

// ------------------------------------------------------------------------------------------------ isosurface

/// A distance field of a sphere (radius 0.7) on a 40^3 grid over [-1, 1]^3, optionally with a block of solid (NaN) cells that
/// cuts through the surface.
fn sphere_grid(solid_block: bool) -> VolumeGrid {
    let n = [40u32; 3];
    let h = 2.0 / 40.0;
    let mut values = Vec::with_capacity(40 * 40 * 40);
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                let p = [i, j, k].map(|q| -1.0 + (q as f64 + 0.5) * h);
                let mut v = ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 0.7) as f32;
                if solid_block && (30..36).contains(&i) && (12..24).contains(&j) && (12..28).contains(&k) {
                    v = f32::NAN;
                }
                values.push(v);
            }
        }
    }
    VolumeGrid::new("distance", n, [-1.0; 3], [h; 3], values)
}

fn iso_params(cam: &Camera, level: f32) -> GeoParams {
    GeoParams::new(
        cam.view_proj,
        [cam.eye[0], cam.eye[1], cam.eye[2], 0.0],
        [level - 0.5, 1.0, 0.0, 0.0],
        [0; 4],
        cam.planes,
        SPIKE_LIGHT,
    )
}

/// GPU marching tetrahedra against the CPU `isosurface` on a synthetic sphere grid (also with a solid block), and the MS
/// image of the extraction against the CX one.
fn check_iso(rd: &RenderDevice, out_dir: &Path) -> Value {
    let mut cases = serde_json::Map::new();
    let mut pass = true;
    for (name, solid, level) in
        [("sphere", false, 0.0f32), ("sphere_solid_block", true, 0.0), ("sphere_shell", false, 0.25)]
    {
        let r =
            check_iso_case(rd, out_dir, name, solid, level).unwrap_or_else(|e| json!({ "pass": false, "error": e }));
        pass &= r["pass"].as_bool() == Some(true);
        cases.insert(name.to_string(), r);
    }
    json!({ "pass": pass, "cases": Value::Object(cases) })
}

fn check_iso_case(rd: &RenderDevice, out_dir: &Path, name: &str, solid: bool, level: f32) -> Result<Value, String> {
    let grid = sphere_grid(solid);
    let vol = VolumeGpu::upload(rd, &grid);
    let space = IsoSpace::of_grid(&grid, [0.0; 3]);
    let max_tris = 600_000;
    let cx = IsoCx::new(rd, &vol, space, max_tris)?;

    let t = Instant::now();
    let cpu = cpu_isosurface(&grid, level, [0.0; 3]);
    let cpu_ms = t.elapsed().as_secs_f64() * 1e3;
    let (gpu, stats) = cx.readback_mesh(rd, level)?;
    let cmp = compare_meshes(&gpu, &cpu, 1e-4 * grid.h[0]);
    let matches = !stats.overflow
        && cmp.gpu_triangles == cmp.cpu_triangles
        && cmp.unmatched_cpu == 0
        && cmp.unmatched_gpu == 0
        && cmp.max_position_diff < 1e-5
        && cmp.max_normal_diff < 1e-3
        && cmp.area_rel_diff < 1e-5
        && cmp.cpu_triangles > 0;

    // images
    let (w, h) = (640u32, 480u32);
    let cam = Camera::orbit(w as f32 / h as f32);
    let frame = FrameUniforms::new(rd, &default_lut());
    frame.write(rd, &iso_params(&cam, level));
    let target = Target::new(rd, w, h);
    let draw = TriDraw::new(rd, &frame, COLOR_FORMAT, DEPTH_FORMAT, 1)?;
    let opts = GeoBenchOptions { width: w, height: h, frames: 20, in_flight: 4, ..Default::default() };

    let cx_frame = |_k: u32| {
        let mut enc = rd.device.create_command_encoder(&Default::default());
        cx.extract(rd, &mut enc, level);
        let mut pass = begin_draw_pass(&mut enc, "iso cx", &target.color_view, None, &target.depth_view, CLEAR);
        cx.draw(&draw, &mut pass);
        drop(pass);
        rd.queue.submit([enc.finish()]);
    };
    cx_frame(0);
    let cx_img = target.read(rd, w, h)?;
    let (cx_med, _, cx_pip) = time_path(rd, &opts, cx_frame);
    png(out_dir, &format!("iso_{name}_cx"), w, h, &cx_img);
    let bg = [(CLEAR.r * 255.0).round() as i32, (CLEAR.g * 255.0).round() as i32, (CLEAR.b * 255.0).round() as i32];
    let drawn = cx_img.chunks_exact(4).filter(|p| (0..3).any(|c| (p[c] as i32 - bg[c]).abs() > 4)).count();

    let mut ms_report = json!({ "skipped": "no mesh shaders on this device" });
    let mut images_equal = true;
    if rd.request.mesh_shaders {
        ms_report = match IsoMs::new(rd, &frame, &vol, space, COLOR_FORMAT, DEPTH_FORMAT, 1) {
            Ok(ms) => {
                let ms_frame = |_k: u32| {
                    let mut enc = rd.device.create_command_encoder(&Default::default());
                    ms.record(rd, &mut enc, &target.color_view, None, &target.depth_view, CLEAR, level);
                    rd.queue.submit([enc.finish()]);
                };
                ms_frame(0);
                let ms_img = target.read(rd, w, h)?;
                let (med, _, pip) = time_path(rd, &opts, ms_frame);
                png(out_dir, &format!("iso_{name}_ms"), w, h, &ms_img);
                let (max, over) = compare(&cx_img, &ms_img);
                images_equal = over == 0;
                json!({ "max_channel_diff": max, "pixels_over_2": over, "ms_ms": med, "ms_pipelined_ms": pip, "cells": ms.read_cells(rd).ok() })
            }
            Err(e) => {
                images_equal = false;
                json!({ "error": e })
            }
        };
    }
    Ok(json!({
        "pass": matches && images_equal && drawn > 1000,
        "pixels_drawn": drawn,
        "level": level,
        "compare": cmp,
        "stats": stats,
        "cpu_ms": cpu_ms,
        "cx_ms": cx_med, "cx_pipelined_ms": cx_pip,
        "ms": ms_report,
    }))
}

// ------------------------------------------------------------------------------------------------ expansion

/// Tubes, glyphs and particle quads: MS against CX images and the triangle counts.
fn check_expand(rd: &RenderDevice, out_dir: &Path) -> Value {
    // a helix with a break, a field of vectors and a cloud of points
    let mut helix = Vec::new();
    for i in 0..400 {
        let a = i as f32 * 0.09;
        helix.push([0.55 * a.cos(), 0.55 * a.sin(), -0.8 + 1.6 * i as f32 / 400.0, i as f32 / 400.0]);
    }
    helix[200] = [f32::NAN; 4];
    let (mut pts, mut vecs) = (Vec::new(), Vec::new());
    for k in 0..6 {
        for j in 0..8 {
            for i in 0..8 {
                let p = [-0.7 + 0.2 * i as f32, -0.7 + 0.2 * j as f32, -0.5 + 0.2 * k as f32];
                pts.push([p[0], p[1], p[2], (i + j + k) as f32 / 20.0]);
                vecs.push([-p[1], p[0], 0.3, 0.0]);
            }
        }
    }
    let cam = Camera::orbit(640.0 / 480.0);
    let (right, up) = {
        // camera axes from the matrix rows (clip x and y)
        let m = &cam.view_proj;
        let norm = |v: [f32; 3]| {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
            [v[0] / l, v[1] / l, v[2] / l]
        };
        (norm([m[0][0], m[1][0], m[2][0]]), norm([m[0][1], m[1][1], m[2][1]]))
    };
    let inputs = [
        ("tubes", ExpandInput::tubes(&helix, 0.03)),
        ("glyphs", ExpandInput::glyphs(&pts, &vecs, 0.04, 0.25)),
        ("particles", ExpandInput::particles(&pts, 0.05, right, up)),
    ];
    let mut cases = serde_json::Map::new();
    let mut pass = true;
    for (name, input) in &inputs {
        let r =
            check_expand_case(rd, out_dir, name, input, &cam).unwrap_or_else(|e| json!({ "pass": false, "error": e }));
        pass &= r["pass"].as_bool() == Some(true);
        cases.insert(name.to_string(), r);
    }
    json!({ "pass": pass, "cases": Value::Object(cases) })
}

fn check_expand_case(
    rd: &RenderDevice,
    out_dir: &Path,
    name: &str,
    input: &ExpandInput,
    cam: &Camera,
) -> Result<Value, String> {
    let (w, h) = (640u32, 480u32);
    let frame = FrameUniforms::new(rd, &default_lut());
    // value range 0..1 of the field
    let mut p = iso_params(cam, 0.5);
    p.range = [0.0, 1.0, 0.0, 0.0];
    frame.write(rd, &p);
    let target = Target::new(rd, w, h);
    let draw = TriDraw::new(rd, &frame, COLOR_FORMAT, DEPTH_FORMAT, 1)?;
    let gpu = ExpandGpu::new(rd, input);
    let mut ex = ExpandCx::new(rd)?;
    let opts = GeoBenchOptions { width: w, height: h, frames: 20, in_flight: 4, ..Default::default() };

    let mut cx_frame = |_k: u32| {
        let mut enc = rd.device.create_command_encoder(&Default::default());
        let _ = ex.record(rd, &mut enc, &gpu);
        let mut pass = begin_draw_pass(&mut enc, "expand cx", &target.color_view, None, &target.depth_view, CLEAR);
        ex.draw(&draw, &mut pass);
        drop(pass);
        rd.queue.submit([enc.finish()]);
    };
    cx_frame(0);
    let cx_img = target.read(rd, w, h)?;
    let (cx_med, _, cx_pip) = time_path(rd, &opts, &mut cx_frame);
    png(out_dir, &format!("expand_{name}_cx"), w, h, &cx_img);
    let tris = ex.readback_triangles(rd, &gpu).map(|t| t.len()).ok();
    let non_degenerate =
        ex.readback_triangles(rd, &gpu).map(|t| t.iter().filter(|t| t[0] != t[1] || t[1] != t[2]).count()).ok();
    // something was drawn
    let bg = [(CLEAR.r * 255.0).round() as i32, (CLEAR.g * 255.0).round() as i32, (CLEAR.b * 255.0).round() as i32];
    let drawn = cx_img.chunks_exact(4).filter(|p| (0..3).any(|c| (p[c] as i32 - bg[c]).abs() > 4)).count();

    let mut ms_report = json!({ "skipped": "no mesh shaders on this device" });
    let mut equal = true;
    if rd.request.mesh_shaders {
        ms_report = match ExpandMs::new(rd, COLOR_FORMAT, DEPTH_FORMAT, 1) {
            Ok(ms) => {
                let ms_frame = |_k: u32| {
                    let mut enc = rd.device.create_command_encoder(&Default::default());
                    let _ = ms.record(rd, &mut enc, &frame, &gpu, &target.color_view, None, &target.depth_view, CLEAR);
                    rd.queue.submit([enc.finish()]);
                };
                ms_frame(0);
                let img = target.read(rd, w, h)?;
                let (med, _, pip) = time_path(rd, &opts, ms_frame);
                png(out_dir, &format!("expand_{name}_ms"), w, h, &img);
                let (max, over) = compare(&cx_img, &img);
                equal = over == 0;
                json!({ "max_channel_diff": max, "pixels_over_2": over, "ms_ms": med, "ms_pipelined_ms": pip })
            }
            Err(e) => {
                equal = false;
                json!({ "error": e })
            }
        };
    }
    Ok(json!({
        "pass": equal && drawn > 100,
        "items": gpu.items(), "slots": gpu.triangles(), "triangles_read_back": tris, "non_degenerate_triangles": non_degenerate,
        "pixels_drawn": drawn,
        "cx_ms": cx_med, "cx_pipelined_ms": cx_pip,
        "ms": ms_report,
    }))
}
