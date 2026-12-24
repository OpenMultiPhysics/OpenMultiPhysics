//! A short text summary of the capabilities report, for people and agents: what this machine and build can do before a
//! CFD, chemistry or rendering run is planned. One function, shared by every front end that wants it.

use super::{BackendStatus, Capabilities, Group};
use serde_json::Value;

/// The parts of the summary (`section`), in the order they appear.
pub const SUMMARY_SECTIONS: [&str; 7] = ["host", "gpu", "chemistry", "render", "helpers", "versions", "missing"];

/// What is lost when a capability is missing, for the ones a run is planned around.
fn disables(id: &str) -> Option<&'static str> {
    Some(match id {
        "cantera" => "chemistry and gas-reactor components cannot run",
        "omp_lbm" => "CFD (cfd_domain) cannot run",
        "omp_mpm" => "material-point components cannot run",
        "omp_vbd" => "vertex-block-descent components cannot run",
        "omp_gpu" => "GPU helper features are off",
        "oidn" => "render denoising is off (more samples are needed for a clean image)",
        "occt" => "CAD kernel features (B-rep, STEP) are off",
        "ffmpeg" => "mp4 / gif video output is off (image frames still work)",
        "lib" => "FMU import and export need the omp-fmu library",
        "mumps" | "fmi" => "",
        _ => return None,
    })
}

fn clip(s: &str, n: usize) -> String {
    let one: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if one.chars().count() <= n { one } else { format!("{}...", one.chars().take(n).collect::<String>()) }
}

fn gib(bytes: u64) -> String {
    format!("{:.0} GiB", bytes as f64 / (1u64 << 30) as f64)
}

fn entry<'a>(c: &'a Capabilities, group: &str, id: &str) -> Option<&'a BackendStatus> {
    c.groups.get(group)?.entry(id)
}

fn yes_no(e: Option<&BackendStatus>) -> String {
    match e {
        Some(e) if e.available => match &e.version {
            Some(v) => format!("yes ({v})"),
            None => "yes".to_string(),
        },
        Some(e) => format!("no ({})", clip(e.reason.as_deref().unwrap_or("not available"), 110)),
        None => "not in this build".to_string(),
    }
}

impl Capabilities {
    /// The summary of one `section` (see [`SUMMARY_SECTIONS`]) or of all of them, a few lines each. An unknown section
    /// is an error that lists the valid ones.
    pub fn summary(&self, section: Option<&str>) -> Result<String, String> {
        if let Some(s) = section
            && !SUMMARY_SECTIONS.contains(&s)
        {
            return Err(format!("unknown section '{s}'; sections: {}", SUMMARY_SECTIONS.join(", ")));
        }
        let want = |s: &str| section.is_none_or(|w| w == s);
        let mut out = String::new();
        if want("host") {
            out += &self.host_line();
        }
        if want("gpu") {
            out += &self.gpu_lines();
        }
        if want("chemistry") {
            out += &format!("chemistry: Cantera {}\n", yes_no(entry(self, "cantera", "cantera")));
        }
        if want("render") {
            out += &self.render_line();
        }
        if want("helpers") {
            out += &self.helpers_line();
        }
        if want("versions") {
            out += &self.versions_line();
        }
        if want("missing") {
            out += &self.missing_lines();
        }
        Ok(out)
    }

    fn host_line(&self) -> String {
        let h = &self.host;
        let mut s = format!("platform: {} {} {}", h.os, h.os_version.as_deref().unwrap_or(""), h.arch);
        if let Some(b) = &h.cpu_brand {
            s += &format!(", {b}");
        }
        s += &format!(", {} logical cores ({} performance)", h.logical_cores, h.performance_cores);
        if let Some(r) = h.ram_bytes {
            s += &format!(", {} RAM", gib(r));
        }
        s.replace("  ", " ") + "\n"
    }

    fn gpu_lines(&self) -> String {
        let mut adapters = Vec::new();
        for a in &self.gpu_adapters {
            let ad = &a["caps"]["adapter"];
            adapters.push(format!(
                "{} \"{}\" ({}, f64 {}){}",
                ad["backend"].as_str().unwrap_or("?"),
                ad["name"].as_str().unwrap_or("?"),
                ad["device_type"].as_str().unwrap_or("?"),
                if a["f64"].as_bool() == Some(true) { "yes" } else { "no" },
                if a["selected"].as_bool() == Some(true) { " selected" } else { "" },
            ));
        }
        let mut s = if adapters.is_empty() {
            "compute devices: no graphics adapter found (GPU paths use their CPU fallbacks)\n".to_string()
        } else {
            format!("compute devices: {}\n", adapters.join("; "))
        };
        let lbm = entry(self, "helpers", "omp_lbm");
        let gpu = entry(self, "helpers", "omp_gpu");
        let cfd_ok = lbm.is_some_and(|e| e.available) || gpu.is_some_and(|e| e.available);
        s += &format!("cfd: {}", if cfd_ok { "omp-lbm helper found" } else { "omp-lbm helper not found" });
        match self.groups.get("helpers").and_then(|g| g.info.get("devices")) {
            Some(Value::Array(devs)) => {
                let list: Vec<String> = devs
                    .iter()
                    .map(|d| {
                        format!(
                            "{} \"{}\" ({}, {} MB)",
                            d["id"].as_str().unwrap_or("?"),
                            d["name"].as_str().unwrap_or("?"),
                            if d["is_gpu"].as_bool() == Some(true) { "GPU" } else { "CPU" },
                            d["mem_mb"].as_u64().unwrap_or(0)
                        )
                    })
                    .collect();
                s += &format!("; helper devices: {}\n", if list.is_empty() { "none".to_string() } else { list.join(", ") });
            }
            Some(_) => {
                let why = self.groups["helpers"].info.get("devices_error").and_then(Value::as_str).unwrap_or("unknown");
                s += &format!("; helper devices could not be listed ({})\n", clip(why, 100));
            }
            None => s += "; helper devices not listed (environment with probe_helpers: true starts the helper and lists them)\n",
        }
        if let Some(g) = self.groups.get("gpu_pde") {
            let on = g.entries.first().is_some_and(|e| e.selected);
            s += &format!("pde gpu path: {}\n", if on { "on" } else { "off (CPU)" });
        }
        s
    }

    fn render_line(&self) -> String {
        let backends: Vec<String> = self
            .groups
            .get("gpu_render")
            .map(|g| {
                g.entries
                    .iter()
                    .filter(|e| e.available)
                    .map(|e| format!("{}{}", e.id, if e.selected { " (selected)" } else { "" }))
                    .collect()
            })
            .unwrap_or_default();
        format!(
            "render: {}; denoiser oidn {}; video ffmpeg {}\n",
            if backends.is_empty() { "no GPU adapter (CPU raster only)".to_string() } else { backends.join(", ") },
            yes_no(entry(self, "oidn", "oidn")),
            yes_no(entry(self, "ffmpeg", "ffmpeg")),
        )
    }

    fn helpers_line(&self) -> String {
        let Some(g) = self.groups.get("helpers") else { return "helpers: none reported\n".to_string() };
        let list: Vec<String> = g
            .entries
            .iter()
            .map(|e| {
                let text = if e.available {
                    format!("{} {}", e.id, e.version.as_deref().unwrap_or(""))
                } else {
                    format!("{} missing", e.id)
                };
                text.trim().to_string()
            })
            .collect();
        format!("helpers: {}\n", list.join(", "))
    }

    fn versions_line(&self) -> String {
        let mut v = vec![format!("omp {} ({})", self.generated.omp_version, self.generated.build_profile)];
        if let Some(c) = self.groups.get("chrono").and_then(|g| g.info.get("library_version")).and_then(Value::as_str) {
            v.push(format!("Chrono {c}"));
        }
        for (label, group, id) in [("Cantera", "cantera", "cantera"), ("OpenCASCADE", "occt", "occt"), ("FFmpeg", "ffmpeg", "ffmpeg")] {
            if let Some(ver) = entry(self, group, id).filter(|e| e.available).and_then(|e| e.version.as_deref()) {
                v.push(format!("{label} {ver}"));
            }
        }
        if let Some(a) = self.groups.get("sparse_real").and_then(|g| g.info.get("active")).and_then(Value::as_str) {
            v.push(format!("sparse solver {a}"));
        }
        format!("versions: {}\n", v.join("; "))
    }

    /// Entries that are not available and are not just the unselected alternatives of an exclusive group, with what the
    /// loss means.
    fn missing_lines(&self) -> String {
        let mut lines = Vec::new();
        for (gid, g) in &self.groups {
            if matches!(gid.as_str(), "sparse_real" | "sparse_complex" | "dense" | "onnx") {
                continue;
            }
            for e in g.entries.iter().filter(|e| !e.available) {
                lines.push(missing_line(g, e));
            }
        }
        if lines.is_empty() { "missing: nothing\n".to_string() } else { format!("missing:\n{}\n", lines.join("\n")) }
    }
}

fn missing_line(_g: &Group, e: &BackendStatus) -> String {
    let mut s = format!("  {}: {}", e.id, clip(e.reason.as_deref().unwrap_or("not available"), 110));
    match disables(&e.id) {
        Some(d) if !d.is_empty() => s += &format!(" -> {d}"),
        _ => {
            if let Some(f) = &e.fallback {
                s += &format!(" -> falls back to {f}");
            }
        }
    }
    s
}
