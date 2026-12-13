//! Unified scientific colormaps shared across all OpenMultiPhysics renderers, exporters,
//! and post-processing views.
//!
//! Re-exports [`wbm::render::Colormap`] as [`WbmColormap`] and provides a single LUT source of
//! truth for RGB/RGBA byte evaluation, sRGB and linear-light float evaluation (glTF 2.0
//! `COLOR_0`), discrete LUT sampling, CSS colorbar gradients, and JavaScript LUT export for
//! offline HTML3D viewers.
//!
//! # Color-space conversion
//! Linear-light values follow the IEC 61966-2-1 sRGB transfer function:
//! $$c_{\text{lin}} = \begin{cases} c / 12.92 & c \le 0.04045 \\ ((c + 0.055) / 1.055)^{2.4} & c > 0.04045 \end{cases}$$

pub use wbm::render::Colormap as WbmColormap;

/// Scientific colormap identifiers used across 2D/3D renderers, exporters, and viewers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Colormap {
    /// Blue → cyan → green → yellow → red default field ramp.
    #[default]
    Default,
    /// Diverging blue–white–red ramp (ColorBrewer RdBu, Apache-2.0) for signed fields.
    Diverging,
    /// Perceptually uniform sequential ramp (matplotlib Viridis, CC0-1.0).
    Viridis,
    /// High-contrast rainbow ramp (Mikhailov Turbo, Apache-2.0).
    Turbo,
    /// Cyclic ramp for periodic phase angles in $[0, 2\pi)$.
    Phase,
    /// Diverging cool-warm ramp (Moreland 2009, ISVC) with neutral gray midpoint.
    Coolwarm,
    /// Perceptually uniform sequential ramp (matplotlib Plasma, CC0-1.0).
    Plasma,
}

impl Colormap {
    /// All built-in colormaps in canonical order.
    pub const ALL: [Colormap; 7] = [
        Colormap::Default,
        Colormap::Diverging,
        Colormap::Viridis,
        Colormap::Turbo,
        Colormap::Phase,
        Colormap::Coolwarm,
        Colormap::Plasma,
    ];

    /// Canonical lowercase identifier (for serialization, JS LUT keys, and glTF extras).
    pub fn name(self) -> &'static str {
        match self {
            Colormap::Default => "default",
            Colormap::Diverging => "diverging",
            Colormap::Viridis => "viridis",
            Colormap::Turbo => "turbo",
            Colormap::Phase => "phase",
            Colormap::Coolwarm => "coolwarm",
            Colormap::Plasma => "plasma",
        }
    }

    /// Human-readable display label.
    pub fn label(self) -> &'static str {
        match self {
            Colormap::Default => "Default",
            Colormap::Diverging => "Diverging",
            Colormap::Viridis => "Viridis",
            Colormap::Turbo => "Turbo",
            Colormap::Phase => "Phase (cyclic)",
            Colormap::Coolwarm => "Coolwarm",
            Colormap::Plasma => "Plasma",
        }
    }

    /// Parses a colormap name (case-insensitive).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "default" => Some(Colormap::Default),
            "diverging" => Some(Colormap::Diverging),
            "viridis" => Some(Colormap::Viridis),
            "turbo" => Some(Colormap::Turbo),
            "phase" | "phase (cyclic)" => Some(Colormap::Phase),
            "coolwarm" => Some(Colormap::Coolwarm),
            "plasma" => Some(Colormap::Plasma),
            _ => None,
        }
    }

    /// Corresponding [`WbmColormap`] variant when backed directly by `wbm::render::Colormap`.
    pub fn as_wbm(self) -> Option<WbmColormap> {
        match self {
            Colormap::Diverging => Some(WbmColormap::Diverging),
            Colormap::Viridis => Some(WbmColormap::Viridis),
            Colormap::Turbo => Some(WbmColormap::Turbo),
            Colormap::Phase => Some(WbmColormap::Phase),
            Colormap::Default | Colormap::Coolwarm | Colormap::Plasma => None,
        }
    }
}

impl From<WbmColormap> for Colormap {
    fn from(c: WbmColormap) -> Self {
        match c {
            WbmColormap::Diverging => Colormap::Diverging,
            WbmColormap::Viridis => Colormap::Viridis,
            WbmColormap::Turbo => Colormap::Turbo,
            WbmColormap::Phase => Colormap::Phase,
        }
    }
}

impl From<Option<WbmColormap>> for Colormap {
    fn from(c: Option<WbmColormap>) -> Self {
        match c {
            Some(w) => w.into(),
            None => Colormap::Default,
        }
    }
}

// --------------------------------------------------------------------------- canonical stops

/// Blue → cyan → green → yellow → red default ramp.
const STOPS_DEFAULT: &[[f64; 3]] = &[
    [0.19, 0.25, 0.75],
    [0.15, 0.65, 0.85],
    [0.35, 0.80, 0.35],
    [0.95, 0.80, 0.20],
    [0.85, 0.20, 0.15],
];

/// ColorBrewer RdBu diverging ramp (Cynthia Brewer & Mark Harrower, Apache-2.0).
const STOPS_DIVERGING: &[[f64; 3]] = &[
    [0.019, 0.188, 0.380],
    [0.129, 0.400, 0.674],
    [0.403, 0.662, 0.811],
    [0.819, 0.898, 0.941],
    [0.968, 0.968, 0.968],
    [0.992, 0.858, 0.780],
    [0.956, 0.647, 0.509],
    [0.839, 0.376, 0.301],
    [0.403, 0.000, 0.121],
];

/// Eleven samples of matplotlib Viridis (Stefan van der Walt & Nathaniel Smith, 2015, CC0-1.0).
const STOPS_VIRIDIS: &[[f64; 3]] = &[
    [0.267, 0.005, 0.329],
    [0.283, 0.141, 0.458],
    [0.254, 0.265, 0.530],
    [0.207, 0.372, 0.553],
    [0.164, 0.471, 0.558],
    [0.128, 0.567, 0.551],
    [0.135, 0.659, 0.518],
    [0.267, 0.749, 0.441],
    [0.478, 0.821, 0.318],
    [0.741, 0.873, 0.150],
    [0.993, 0.906, 0.144],
];

/// Ten samples of Turbo (Anton Mikhailov, Google AI Blog 2019, Apache-2.0, Copyright 2019 Google LLC).
const STOPS_TURBO: &[[f64; 3]] = &[
    [0.190, 0.072, 0.232],
    [0.276, 0.384, 0.843],
    [0.157, 0.672, 0.973],
    [0.098, 0.886, 0.718],
    [0.420, 0.990, 0.332],
    [0.776, 0.937, 0.208],
    [0.988, 0.733, 0.227],
    [0.957, 0.420, 0.110],
    [0.796, 0.165, 0.016],
    [0.480, 0.016, 0.010],
];

/// Cyclic phase colormap stops.
const STOPS_PHASE: &[[f64; 3]] = &[
    [0.85, 0.20, 0.35],
    [0.90, 0.60, 0.15],
    [0.55, 0.80, 0.20],
    [0.15, 0.70, 0.60],
    [0.25, 0.45, 0.90],
    [0.65, 0.30, 0.85],
    [0.85, 0.20, 0.35],
];

/// Five samples of the Cool-Warm diverging map (K. Moreland, ISVC 2009).
const STOPS_COOLWARM: &[[f64; 3]] = &[
    [0.229805, 0.298717, 0.753683],
    [0.553655, 0.690264, 0.995817],
    [0.865395, 0.865410, 0.865396],
    [0.958852, 0.602842, 0.481776],
    [0.705673, 0.015556, 0.150232],
];

/// Five samples of matplotlib Plasma (Stefan van der Walt & Nathaniel Smith, 2015, CC0-1.0).
const STOPS_PLASMA: &[[f64; 3]] = &[
    [0.050383, 0.029803, 0.527975],
    [0.494877, 0.011990, 0.657865],
    [0.798216, 0.280197, 0.469538],
    [0.973416, 0.585761, 0.251540],
    [0.940015, 0.975158, 0.131326],
];

/// Canonical uniformly spaced sRGB stops in `[0, 1]^3` for `cmap`.
pub fn stops(cmap: Colormap) -> &'static [[f64; 3]] {
    match cmap {
        Colormap::Default => STOPS_DEFAULT,
        Colormap::Diverging => STOPS_DIVERGING,
        Colormap::Viridis => STOPS_VIRIDIS,
        Colormap::Turbo => STOPS_TURBO,
        Colormap::Phase => STOPS_PHASE,
        Colormap::Coolwarm => STOPS_COOLWARM,
        Colormap::Plasma => STOPS_PLASMA,
    }
}

#[inline]
fn lerp_stops_f64(stops: &[[f64; 3]], t: f64) -> [f64; 3] {
    let u = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
    let x = u * (stops.len() - 1) as f64;
    let i = (x.floor() as usize).min(stops.len() - 2);
    let f = x - i as f64;
    let a = stops[i];
    let b = stops[i + 1];
    [
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
    ]
}

// --------------------------------------------------------------------------- evaluation API

/// Evaluates `cmap` at normalized parameter `t` in `[0, 1]`, returning 8-bit sRGB `[r, g, b]`.
///
/// Non-finite values map to `t = 0.0`. Colormaps shared with WBM delegate directly to
/// [`wbm::render::Colormap::eval`].
pub fn eval_rgb(cmap: Colormap, t: f64) -> [u8; 3] {
    if let Some(wbm) = cmap.as_wbm() {
        return wbm.eval(t);
    }
    let c = lerp_stops_f64(stops(cmap), t);
    [(c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8]
}

/// Evaluates `cmap` at normalized parameter `t` in `[0, 1]`, returning opaque 8-bit sRGBA `[r, g, b, 255]`.
pub fn eval_rgba(cmap: Colormap, t: f64) -> [u8; 4] {
    let [r, g, b] = eval_rgb(cmap, t);
    [r, g, b, 255]
}

/// Evaluates `cmap` at normalized parameter `t` in `[0, 1]`, returning continuous sRGB `[r, g, b]` in `[0, 1]`.
pub fn eval_srgb(cmap: Colormap, t: f64) -> [f32; 3] {
    let c = lerp_stops_f64(stops(cmap), t);
    [c[0] as f32, c[1] as f32, c[2] as f32]
}

/// Converts an sRGB channel in `[0, 1]` to linear light space (IEC 61966-2-1 / glTF 2.0 `COLOR_0`).
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 };
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Evaluates `cmap` into linear-light RGBA `[r, g, b, 1.0]` for glTF 2.0 `COLOR_0` attributes and shaders.
pub fn eval_linear(cmap: Colormap, t: f64) -> [f32; 4] {
    let [r, g, b] = eval_srgb(cmap, t);
    [srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), 1.0]
}

/// Samples `n` uniformly spaced 8-bit sRGB entries across `t ∈ [0, 1]`.
pub fn sample_lut(cmap: Colormap, n: usize) -> Vec<[u8; 3]> {
    match n {
        0 => Vec::new(),
        1 => vec![eval_rgb(cmap, 0.0)],
        _ => (0..n).map(|i| eval_rgb(cmap, i as f64 / (n - 1) as f64)).collect(),
    }
}

/// Formats a CSS `linear-gradient(90deg, ...)` string from the canonical stops of `cmap`.
pub fn css_gradient(cmap: Colormap) -> String {
    let mut out = String::from("linear-gradient(90deg");
    for s in stops(cmap) {
        let r = (s[0] * 255.0).round().clamp(0.0, 255.0) as u8;
        let g = (s[1] * 255.0).round().clamp(0.0, 255.0) as u8;
        let b = (s[2] * 255.0).round().clamp(0.0, 255.0) as u8;
        out.push_str(&format!(",#{r:02x}{g:02x}{b:02x}"));
    }
    out.push(')');
    out
}

/// Exports all built-in colormap stop tables as a JavaScript `const COLORMAP_STOPS = { ... };`
/// declaration for offline HTML3D viewers, matching `omp/src/html3d/viewer.js`.
pub fn export_js_luts() -> String {
    let mut out = String::from("const COLORMAP_STOPS = {\n");
    for cmap in Colormap::ALL {
        out.push_str(&format!("  {}: [\n", cmap.name()));
        for s in stops(cmap) {
            out.push_str(&format!("    [{:.6}, {:.6}, {:.6}],\n", s[0], s[1], s[2]));
        }
        out.push_str("  ],\n");
    }
    out.push_str("};\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colormap_endpoints_clamping_and_finiteness() {
        for cmap in Colormap::ALL {
            let s = stops(cmap);
            let first = eval_srgb(cmap, 0.0);
            let last = eval_srgb(cmap, 1.0);
            for c in 0..3 {
                assert!((first[c] - s[0][c] as f32).abs() < 1e-6, "{cmap:?} start channel {c}");
                assert!((last[c] - s[s.len() - 1][c] as f32).abs() < 1e-6, "{cmap:?} end channel {c}");
            }

            // Out-of-range and non-finite inputs clamp cleanly without NaN/Inf.
            assert_eq!(eval_rgb(cmap, -0.5), eval_rgb(cmap, 0.0));
            assert_eq!(eval_rgb(cmap, 1.5), eval_rgb(cmap, 1.0));
            assert_eq!(eval_rgb(cmap, f64::NAN), eval_rgb(cmap, 0.0));
            assert_eq!(eval_rgb(cmap, f64::INFINITY), eval_rgb(cmap, 0.0));
            assert_eq!(eval_rgba(cmap, 0.5)[3], 255);

            for i in 0..=32 {
                let t = i as f64 / 32.0;
                let srgb = eval_srgb(cmap, t);
                let lin = eval_linear(cmap, t);
                assert!(srgb.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
                assert!(lin.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
                assert_eq!(lin[3], 1.0);
            }
        }
    }

    #[test]
    fn colormap_matches_wbm_exact() {
        for wbm in WbmColormap::ALL {
            let cmap = Colormap::from(wbm);
            for i in 0..=100 {
                let t = i as f64 / 100.0;
                assert_eq!(eval_rgb(cmap, t), wbm.eval(t), "mismatch for {wbm:?} at t={t}");
            }
        }
    }

    #[test]
    fn sequential_colormaps_have_monotone_luminance() {
        // ITU-R BT.709 relative luminance rises monotonically for Viridis and Plasma.
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        for cmap in [Colormap::Viridis, Colormap::Plasma] {
            let mut prev = -1.0f32;
            for i in 0..=64 {
                let t = i as f64 / 64.0;
                let y = luma(eval_srgb(cmap, t));
                assert!(y >= prev - 1e-5, "{cmap:?} luminance dropped at t={t}: {y} < {prev}");
                prev = y;
            }
        }
    }

    #[test]
    fn sample_lut_and_js_export_are_well_formed() {
        for cmap in Colormap::ALL {
            assert!(sample_lut(cmap, 0).is_empty());
            assert_eq!(sample_lut(cmap, 1), vec![eval_rgb(cmap, 0.0)]);
            let lut = sample_lut(cmap, 256);
            assert_eq!(lut.len(), 256);
            assert_eq!(lut[0], eval_rgb(cmap, 0.0));
            assert_eq!(lut[255], eval_rgb(cmap, 1.0));
            assert!(css_gradient(cmap).starts_with("linear-gradient(90deg,#"));
        }

        let js = export_js_luts();
        assert!(js.starts_with("const COLORMAP_STOPS = {"));
        for cmap in Colormap::ALL {
            assert!(js.contains(&format!("  {}: [", cmap.name())), "missing {} in JS export", cmap.name());
        }
    }
}
