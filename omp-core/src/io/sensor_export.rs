//! Raw perception sensor data exporters (`CameraRgba`, `CameraDepth`, `Lidar`) for
//! [`crate::sensors::SensorRawCapture`].
//!
//! # Formats and SI conventions
//! * **Color camera (`CameraRgba`)**: lossless 8-bit RGBA PNG (`ExtendedColorType::Rgba8`), one
//!   image per captured frame.
//! * **Depth camera (`CameraDepth`)**:
//!   * 16-bit grayscale PNG (`ImageLuma16`) linearly scaled over $[0, d_{\max}]$ [m]:
//!     $$q_{i,j} = \operatorname{round}\!\left(\operatorname{clamp}\!\left(\frac{d_{i,j}}{d_{\max}}, 0, 1\right) \cdot 65535\right)$$
//!     with non-finite or negative pixels mapped to `0`.
//!   * Companion UTF-8 CSV depth matrix (`height` rows × `width` columns) preserving full
//!     floating-point depth values in metres [m].
//! * **LiDAR (`Lidar`)**:
//!   * Standard ASCII Polygon File Format (`.ply`, `format ascii 1.0`) point cloud with vertex
//!     properties `float x`, `float y`, `float z` [m] (sensor frame) and `float intensity` [-].
//!   * Companion UTF-8 CSV (`x,y,z,intensity`) with SI coordinates [m] and dimensionless intensity.

use crate::export::sanitize_vtk_name;
use crate::sensors::{CameraDepthFrame, CameraRgbaFrame, LidarPointCloud, SensorRawCapture, SensorRawData};
use image::{DynamicImage, ExtendedColorType, ImageBuffer, ImageEncoder, ImageFormat, Luma};
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::{Path, PathBuf};

/// Summary returned by batch raw sensor export functions.
#[derive(Clone, Debug, Default)]
pub struct SensorExportReport {
    /// Files written to disk in chronological / capture order.
    pub files: Vec<PathBuf>,
    /// Total bytes written across all output files.
    pub bytes: usize,
    /// Number of sensor frames or LiDAR scans exported.
    pub frames_exported: usize,
    /// Non-fatal warnings (e.g. empty captures or skipped invalid frames).
    pub warnings: Vec<String>,
}

fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create directory {}: {e}", parent.display()))?;
    }
    Ok(())
}

fn write_bytes(path: &Path, data: &[u8]) -> Result<usize, String> {
    ensure_parent_dir(path)?;
    std::fs::write(path, data).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(data.len())
}

// --------------------------------------------------------------------------- RGBA camera

/// Encodes one raw RGBA8 camera frame to lossless PNG bytes.
pub fn encode_camera_rgba_png(frame: &CameraRgbaFrame) -> Result<Vec<u8>, String> {
    if frame.width == 0 || frame.height == 0 {
        return Err(format!("camera RGBA frame has zero dimensions ({}x{})", frame.width, frame.height));
    }
    let expected = (frame.width as usize)
        .checked_mul(frame.height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "camera RGBA frame dimensions overflow".to_string())?;
    if frame.rgba.len() != expected {
        return Err(format!(
            "camera RGBA buffer length ({}) does not match {}x{}x4 ({expected})",
            frame.rgba.len(),
            frame.width,
            frame.height
        ));
    }
    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new(&mut out)
        .write_image(&frame.rgba, frame.width, frame.height, ExtendedColorType::Rgba8)
        .map_err(|e| format!("cannot encode camera RGBA frame as PNG: {e}"))?;
    Ok(out)
}

/// Writes one raw RGBA8 camera frame as a PNG file at `path`.
pub fn export_camera_rgba_frame(path: &Path, frame: &CameraRgbaFrame) -> Result<usize, String> {
    let png = encode_camera_rgba_png(frame)?;
    write_bytes(path, &png)
}

// --------------------------------------------------------------------------- Depth camera

/// Encodes one raw depth camera frame as a 16-bit grayscale PNG scaled to `[0, d_max]` [m].
///
/// When `max_depth_m` is `None`, `d_max` is chosen as the maximum finite positive depth value in
/// the frame (or `1.0` m when all pixels are zero/non-finite). Returns `(png_bytes, d_max_m)`.
pub fn encode_camera_depth_png16(
    frame: &CameraDepthFrame,
    max_depth_m: Option<f32>,
) -> Result<(Vec<u8>, f32), String> {
    if frame.width == 0 || frame.height == 0 {
        return Err(format!("camera depth frame has zero dimensions ({}x{})", frame.width, frame.height));
    }
    let expected = (frame.width as usize)
        .checked_mul(frame.height as usize)
        .ok_or_else(|| "camera depth frame dimensions overflow".to_string())?;
    if frame.depth.len() != expected {
        return Err(format!(
            "camera depth buffer length ({}) does not match {}x{} ({expected})",
            frame.depth.len(),
            frame.width,
            frame.height
        ));
    }

    let d_max = match max_depth_m {
        Some(v) if v.is_finite() && v > 0.0 => v,
        Some(v) => return Err(format!("max_depth_m must be finite and positive (got {v})")),
        None => {
            let m = frame.depth.iter().copied().filter(|d| d.is_finite() && *d > 0.0).fold(0.0f32, f32::max);
            if m > 0.0 { m } else { 1.0 }
        }
    };

    let inv = 65535.0 / (d_max as f64);
    let pixels: Vec<u16> = frame
        .depth
        .iter()
        .map(|&d| {
            if d.is_finite() && d > 0.0 {
                ((d as f64) * inv).round().clamp(0.0, 65535.0) as u16
            } else {
                0u16
            }
        })
        .collect();

    let img: ImageBuffer<Luma<u16>, Vec<u16>> = ImageBuffer::from_raw(frame.width, frame.height, pixels)
        .ok_or_else(|| "camera depth 16-bit image buffer size mismatch".to_string())?;
    let mut out = Vec::new();
    DynamicImage::ImageLuma16(img)
        .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
        .map_err(|e| format!("cannot encode depth frame as 16-bit PNG: {e}"))?;
    Ok((out, d_max))
}

/// Formats one raw depth camera frame as a `height` × `width` CSV matrix of depth values [m].
pub fn encode_camera_depth_csv(frame: &CameraDepthFrame) -> Result<String, String> {
    if frame.width == 0 || frame.height == 0 {
        return Err(format!("camera depth frame has zero dimensions ({}x{})", frame.width, frame.height));
    }
    let w = frame.width as usize;
    let h = frame.height as usize;
    let expected = w.checked_mul(h).ok_or_else(|| "camera depth frame dimensions overflow".to_string())?;
    if frame.depth.len() != expected {
        return Err(format!(
            "camera depth buffer length ({}) does not match {}x{} ({expected})",
            frame.depth.len(),
            frame.width,
            frame.height
        ));
    }
    let mut out = String::with_capacity(expected * 10);
    for row in 0..h {
        let base = row * w;
        for col in 0..w {
            if col > 0 {
                out.push(',');
            }
            let v = frame.depth[base + col];
            if v.is_finite() {
                let _ = write!(out, "{v}");
            } else {
                out.push_str("NaN");
            }
        }
        out.push('\n');
    }
    Ok(out)
}

/// Writes one raw depth camera frame as a 16-bit grayscale PNG (`png_path`) and optional CSV matrix
/// (`csv_path`). Returns `(total_bytes_written, d_max_m)`.
pub fn export_camera_depth_frame(
    png_path: &Path,
    csv_path: Option<&Path>,
    frame: &CameraDepthFrame,
    max_depth_m: Option<f32>,
) -> Result<(usize, f32), String> {
    let (png, d_max) = encode_camera_depth_png16(frame, max_depth_m)?;
    let mut bytes = write_bytes(png_path, &png)?;
    if let Some(cp) = csv_path {
        let csv = encode_camera_depth_csv(frame)?;
        bytes += write_bytes(cp, csv.as_bytes())?;
    }
    Ok((bytes, d_max))
}

// --------------------------------------------------------------------------- LiDAR point cloud

/// Formats one LiDAR XYZI point cloud as a standard ASCII PLY 1.0 document (`x y z intensity`).
pub fn encode_lidar_ply(scan: &LidarPointCloud) -> String {
    let n = scan.points.len();
    let mut out = String::with_capacity(256 + n * 40);
    out.push_str("ply\n");
    out.push_str("format ascii 1.0\n");
    let _ = writeln!(
        out,
        "comment OpenMultiPhysics LiDAR scan (t = {:.9e} s; x, y, z [m], intensity [-])",
        scan.t
    );
    let _ = writeln!(out, "element vertex {n}");
    out.push_str("property float x\n");
    out.push_str("property float y\n");
    out.push_str("property float z\n");
    out.push_str("property float intensity\n");
    out.push_str("end_header\n");
    for p in &scan.points {
        let f = |v: f32| if v.is_finite() { v } else { 0.0 };
        let _ = writeln!(out, "{} {} {} {}", f(p[0]), f(p[1]), f(p[2]), f(p[3]));
    }
    out
}

/// Formats one LiDAR XYZI point cloud as UTF-8 CSV (`x,y,z,intensity`).
pub fn encode_lidar_csv(scan: &LidarPointCloud) -> String {
    let mut out = String::with_capacity(20 + scan.points.len() * 40);
    out.push_str("x,y,z,intensity\n");
    for p in &scan.points {
        let _ = writeln!(out, "{},{},{},{}", p[0], p[1], p[2], p[3]);
    }
    out
}

/// Writes one LiDAR point cloud as ASCII `.ply` (`ply_path`) and optional `.csv` (`csv_path`).
pub fn export_lidar_scan(ply_path: &Path, csv_path: Option<&Path>, scan: &LidarPointCloud) -> Result<usize, String> {
    let ply = encode_lidar_ply(scan);
    let mut bytes = write_bytes(ply_path, ply.as_bytes())?;
    if let Some(cp) = csv_path {
        let csv = encode_lidar_csv(scan);
        bytes += write_bytes(cp, csv.as_bytes())?;
    }
    Ok(bytes)
}

// --------------------------------------------------------------------------- Batch SensorRawCapture export

/// Exports every frame or scan in `capture` into `dir`.
///
/// Output naming (using sanitized component name `<comp>`):
/// * `CameraRgba` -> `<comp>_0000.png`, ...
/// * `CameraDepth` -> `<comp>_0000_depth.png` (16-bit grayscale) + `<comp>_0000_depth.csv`
/// * `Lidar` -> `<comp>_0000.ply` (ASCII PLY) + `<comp>_0000.csv`
pub fn export_sensor_capture(dir: &Path, capture: &SensorRawCapture) -> Result<SensorExportReport, String> {
    if !dir.exists() {
        std::fs::create_dir_all(dir).map_err(|e| format!("cannot create directory {}: {e}", dir.display()))?;
    }
    let tag = sanitize_vtk_name(&capture.comp);
    let mut report = SensorExportReport::default();

    match &capture.data {
        SensorRawData::CameraRgba(frames) => {
            if frames.is_empty() {
                report.warnings.push(format!("sensor '{}' has no captured RGBA frames", capture.comp));
            }
            for (fi, fr) in frames.iter().enumerate() {
                let p = dir.join(format!("{tag}_{fi:04}.png"));
                let n = export_camera_rgba_frame(&p, fr)?;
                report.files.push(p);
                report.bytes += n;
                report.frames_exported += 1;
            }
        }
        SensorRawData::CameraDepth(frames) => {
            if frames.is_empty() {
                report.warnings.push(format!("sensor '{}' has no captured depth frames", capture.comp));
            }
            for (fi, fr) in frames.iter().enumerate() {
                let png_p = dir.join(format!("{tag}_{fi:04}_depth.png"));
                let csv_p = dir.join(format!("{tag}_{fi:04}_depth.csv"));
                let (n, _) = export_camera_depth_frame(&png_p, Some(&csv_p), fr, None)?;
                report.files.push(png_p);
                report.files.push(csv_p);
                report.bytes += n;
                report.frames_exported += 1;
            }
        }
        SensorRawData::Lidar(scans) => {
            if scans.is_empty() {
                report.warnings.push(format!("sensor '{}' has no captured LiDAR scans", capture.comp));
            }
            for (si, scan) in scans.iter().enumerate() {
                let ply_p = dir.join(format!("{tag}_{si:04}.ply"));
                let csv_p = dir.join(format!("{tag}_{si:04}.csv"));
                let n = export_lidar_scan(&ply_p, Some(&csv_p), scan)?;
                report.files.push(ply_p);
                report.files.push(csv_p);
                report.bytes += n;
                report.frames_exported += 1;
            }
        }
        SensorRawData::Radar(scans) => {
            if scans.is_empty() {
                report.warnings.push(format!("sensor '{}' has no captured radar scans", capture.comp));
            }
            for (si, scan) in scans.iter().enumerate() {
                let csv_p = dir.join(format!("{tag}_{si:04}_radar.csv"));
                let mut csv = String::from("range_m,azimuth_deg,elevation_deg,radial_speed_m_s,amplitude,wx,wy,wz\n");
                for tgt in &scan.targets {
                    csv.push_str(&format!(
                        "{},{},{},{},{},{},{},{}\n",
                        tgt.range_m,
                        tgt.azimuth_deg,
                        tgt.elevation_deg,
                        tgt.radial_speed_m_s,
                        tgt.amplitude,
                        tgt.world_pos[0],
                        tgt.world_pos[1],
                        tgt.world_pos[2]
                    ));
                }
                let bytes = csv.into_bytes();
                std::fs::write(&csv_p, &bytes)
                    .map_err(|e| format!("cannot write radar CSV {}: {e}", csv_p.display()))?;
                report.files.push(csv_p);
                report.bytes += bytes.len();
                report.frames_exported += 1;
            }
        }
    }
    Ok(report)
}

/// Exports all raw sensor captures in `captures` into `dir`.
pub fn export_all_sensor_captures(dir: &Path, captures: &[SensorRawCapture]) -> Result<SensorExportReport, String> {
    if captures.is_empty() {
        return Err("no raw sensor captures to export (enable store_raw = true on sens_camera / sens_lidar)".into());
    }
    let mut total = SensorExportReport::default();
    for cap in captures {
        let r = export_sensor_capture(dir, cap)?;
        total.files.extend(r.files);
        total.bytes += r.bytes;
        total.frames_exported += r.frames_exported;
        total.warnings.extend(r.warnings);
    }
    Ok(total)
}

// --------------------------------------------------------------------------- unit tests

#[cfg(test)]
mod tests {
    use super::*;

    const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

    #[test]
    fn camera_rgba_png_header_and_pixel_roundtrip() {
        let frame = CameraRgbaFrame {
            t: 0.05,
            width: 2,
            height: 2,
            rgba: vec![
                255, 0, 0, 255, // (0,0) red
                0, 255, 0, 200, // (1,0) green
                0, 0, 255, 128, // (0,1) blue
                10, 20, 30, 255, // (1,1) dark
            ],
        };
        let bytes = encode_camera_rgba_png(&frame).unwrap();
        assert!(bytes.starts_with(&PNG_SIG), "missing PNG magic signature");

        let decoded = image::load_from_memory(&bytes).unwrap().to_rgba8();
        assert_eq!(decoded.dimensions(), (2, 2));
        assert_eq!(decoded.as_raw(), &frame.rgba);
    }

    #[test]
    fn camera_depth_png16_and_csv_roundtrip() {
        let frame = CameraDepthFrame {
            t: 0.1,
            width: 3,
            height: 2,
            depth: vec![0.0, 2.5, 5.0, 1.25, 10.0, 7.5],
        };
        let (png, d_max) = encode_camera_depth_png16(&frame, None).unwrap();
        assert!(png.starts_with(&PNG_SIG), "missing PNG magic signature");
        assert!((d_max - 10.0).abs() < 1e-6);

        let decoded = image::load_from_memory(&png).unwrap().to_luma16();
        assert_eq!(decoded.dimensions(), (3, 2));
        for (i, &orig) in frame.depth.iter().enumerate() {
            let x = (i % 3) as u32;
            let y = (i / 3) as u32;
            let q = decoded.get_pixel(x, y).0[0];
            let recon = (q as f32 / 65535.0) * d_max;
            assert!((recon - orig).abs() <= d_max / 65535.0 + 1e-5, "pixel {i}: recon={recon}, orig={orig}");
        }

        let csv = encode_camera_depth_csv(&frame).unwrap();
        let rows: Vec<Vec<f32>> = csv
            .lines()
            .map(|l| l.split(',').map(|c| c.parse::<f32>().unwrap()).collect())
            .collect();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], vec![0.0, 2.5, 5.0]);
        assert_eq!(rows[1], vec![1.25, 10.0, 7.5]);
    }

    #[test]
    fn lidar_ply_header_vertex_count_and_csv_roundtrip() {
        let scan = LidarPointCloud {
            t: 0.25,
            points: vec![
                [1.5, -2.25, 0.75, 0.9],
                [4.0, 0.0, 1.25, 0.45],
                [-3.5, 2.0, 0.125, 0.8],
            ],
            sensor_pos: [0.0; 3],
            sensor_quat: [1.0, 0.0, 0.0, 0.0],
        };

        let ply = encode_lidar_ply(&scan);
        let lines: Vec<&str> = ply.lines().collect();
        assert_eq!(lines[0], "ply");
        assert_eq!(lines[1], "format ascii 1.0");
        assert!(lines.iter().any(|&l| l == "element vertex 3"));
        assert!(lines.iter().any(|&l| l == "property float x"));
        assert!(lines.iter().any(|&l| l == "property float intensity"));
        let hdr_end = lines.iter().position(|&l| l == "end_header").expect("missing end_header");
        let body = &lines[hdr_end + 1..];
        assert_eq!(body.len(), 3, "PLY vertex line count mismatch");
        for (i, &line) in body.iter().enumerate() {
            let vals: Vec<f32> = line.split_whitespace().map(|s| s.parse::<f32>().unwrap()).collect();
            assert_eq!(vals.len(), 4);
            assert_eq!([vals[0], vals[1], vals[2], vals[3]], scan.points[i]);
        }

        let csv = encode_lidar_csv(&scan);
        let mut csv_lines = csv.lines();
        assert_eq!(csv_lines.next(), Some("x,y,z,intensity"));
        let parsed: Vec<[f32; 4]> = csv_lines
            .map(|l| {
                let v: Vec<f32> = l.split(',').map(|s| s.parse::<f32>().unwrap()).collect();
                [v[0], v[1], v[2], v[3]]
            })
            .collect();
        assert_eq!(parsed, scan.points);
    }

    #[test]
    fn batch_sensor_capture_writes_files_to_dir() {
        let dir = std::env::temp_dir().join(format!("omp_sensor_export_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let captures = vec![
            SensorRawCapture {
                comp: "Front Cam".into(),
                kind: "sens_camera".into(),
                data: SensorRawData::CameraRgba(vec![CameraRgbaFrame {
                    t: 0.0,
                    width: 2,
                    height: 1,
                    rgba: vec![255, 0, 0, 255, 0, 255, 0, 255],
                }]),
                comp_id: 0,
                body_idx: -1,
                mount_offset: [0.0; 3],
                mount_quat: [1.0, 0.0, 0.0, 0.0],
                fov_deg: 0.0,
                aspect: 0.0,
                max_range: 0.0,
                exposure_label: String::new(),
                vision_overlays: Vec::new(),
            },
            SensorRawCapture {
                comp: "Depth Cam".into(),
                kind: "sens_camera".into(),
                data: SensorRawData::CameraDepth(vec![CameraDepthFrame {
                    t: 0.0,
                    width: 2,
                    height: 1,
                    depth: vec![1.0, 2.0],
                }]),
                comp_id: 0,
                body_idx: -1,
                mount_offset: [0.0; 3],
                mount_quat: [1.0, 0.0, 0.0, 0.0],
                fov_deg: 0.0,
                aspect: 0.0,
                max_range: 0.0,
                exposure_label: String::new(),
                vision_overlays: Vec::new(),
            },
            SensorRawCapture {
                comp: "Roof Lidar".into(),
                kind: "sens_lidar".into(),
                data: SensorRawData::Lidar(vec![LidarPointCloud {
                    t: 0.0,
                    points: vec![[1.0, 2.0, 3.0, 0.5]],
                    sensor_pos: [0.0; 3],
                    sensor_quat: [1.0, 0.0, 0.0, 0.0],
                }]),
                comp_id: 0,
                body_idx: -1,
                mount_offset: [0.0; 3],
                mount_quat: [1.0, 0.0, 0.0, 0.0],
                fov_deg: 0.0,
                aspect: 0.0,
                max_range: 0.0,
                exposure_label: String::new(),
                vision_overlays: Vec::new(),
            },
        ];

        let rep = export_all_sensor_captures(&dir, &captures).unwrap();
        assert_eq!(rep.frames_exported, 3);
        assert_eq!(rep.files.len(), 5); // 1 rgba png + 1 depth png + 1 depth csv + 1 lidar ply + 1 lidar csv
        assert!(rep.warnings.is_empty());
        assert!(rep.files.iter().all(|p| p.exists()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
