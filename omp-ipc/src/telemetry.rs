//! Lightweight GPU device and VRAM telemetry metadata exchanged over helper handshakes.
//!
//! Designed to map directly onto `omp_core::telemetry::GpuMetrics` without creating any crate
//! dependency cycle.

/// Device identity and VRAM metadata reported by a GPU helper during `HELLO`/`DEVICES`/`init`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuDeviceTelemetry {
    pub name: String,
    pub runtime: String,
    pub backend: String,
    pub vram_bytes: Option<u64>,
    pub is_gpu: bool,
}

impl GpuDeviceTelemetry {
    /// Constructs telemetry metadata converting `memory_mb` (MiB) to bytes when non-zero.
    pub fn from_mb(name: String, runtime: String, backend: String, memory_mb: u64, is_gpu: bool) -> Self {
        let vram_bytes = (memory_mb > 0).then(|| memory_mb.saturating_mul(1024 * 1024));
        Self { name, runtime, backend, vram_bytes, is_gpu }
    }

    /// Formats a concise display label such as `"wgpu/metal (Apple M3 Max)"`.
    pub fn display_label(&self) -> String {
        let dev = if self.name.is_empty() { "unknown" } else { self.name.as_str() };
        match (self.runtime.is_empty(), self.backend.is_empty()) {
            (false, false) => format!("{}/{} ({dev})", self.runtime, self.backend),
            (false, true) => format!("{} ({dev})", self.runtime),
            (true, false) => format!("{} ({dev})", self.backend),
            (true, true) => dev.to_string(),
        }
    }
}

/// Aggregated GPU execution telemetry returned by a helper-backed runtime.
///
/// Fields map cleanly to `omp_core::telemetry::GpuMetrics`:
/// - `used` <- `active`
/// - `device_name` <- `device_name`
/// - `peak_vram_bytes` <- `vram_bytes`
/// - `kernel_time_s` <- `busy_secs`
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HelperGpuTelemetry {
    pub active: bool,
    pub device_name: Option<String>,
    pub vram_bytes: Option<u64>,
    pub busy_secs: Option<f64>,
}

impl HelperGpuTelemetry {
    /// Records one active GPU domain/instance sample into this aggregate.
    pub fn record(&mut self, dev: Option<&GpuDeviceTelemetry>, busy_secs: Option<f64>) {
        let prev_active = self.active;
        self.active = true;
        if let Some(d) = dev {
            if self.device_name.is_none() && !d.name.is_empty() {
                self.device_name = Some(d.name.clone());
            }
            if let Some(vram) = d.vram_bytes {
                self.vram_bytes = Some(self.vram_bytes.map_or(vram, |cur| cur.max(vram)));
            }
        }
        match (prev_active, self.busy_secs, busy_secs) {
            (false, _, s) => {
                self.busy_secs = s.filter(|v| v.is_finite() && *v >= 0.0);
            }
            (true, Some(acc), Some(s)) if s.is_finite() && s >= 0.0 => {
                self.busy_secs = Some(acc + s);
            }
            (true, _, _) => {
                self.busy_secs = None;
            }
        }
    }

    /// Merges another runtime's aggregate telemetry into `self`.
    pub fn merge(&mut self, other: &Self) {
        if !other.active {
            return;
        }
        let prev_active = self.active;
        self.active = true;
        if self.device_name.is_none() {
            self.device_name = other.device_name.clone();
        }
        if let Some(vram) = other.vram_bytes {
            self.vram_bytes = Some(self.vram_bytes.map_or(vram, |cur| cur.max(vram)));
        }
        match (prev_active, self.busy_secs, other.busy_secs) {
            (false, _, s) => self.busy_secs = s,
            (true, Some(a), Some(b)) => self.busy_secs = Some(a + b),
            (true, _, _) => self.busy_secs = None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_aggregates_name_vram_and_timing() {
        let d0 = GpuDeviceTelemetry::from_mb("GPU A".into(), "wgpu".into(), "metal".into(), 16384, true);
        let d1 = GpuDeviceTelemetry::from_mb("GPU B".into(), "wgpu".into(), "vulkan".into(), 24576, true);
        let mut agg = HelperGpuTelemetry::default();
        agg.record(Some(&d0), Some(1.5));
        agg.record(Some(&d1), Some(2.25));
        assert!(agg.active);
        assert_eq!(agg.device_name.as_deref(), Some("GPU A"));
        assert_eq!(agg.vram_bytes, Some(24576 * 1024 * 1024));
        assert_eq!(agg.busy_secs, Some(3.75));
        assert_eq!(d0.display_label(), "wgpu/metal (GPU A)");

        // Adding an untimed GPU clears busy_secs rather than reporting a partial sum.
        agg.record(Some(&d1), None);
        assert!(agg.active);
        assert_eq!(agg.busy_secs, None);
    }
}
