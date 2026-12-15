//! Unified engineering materials library (`FORMAT = 4`; library files written as format 5 since the optical and texture
//! fields of [`MaterialAppearance`]) and first-class 1D/2D/3D lookup tables.
//!
//! # Architecture
//!
//! 1. **1D/2D/3D Lookup Tables ([`TableAsset`])**:
//!    * Row-major regular-grid tables over 1, 2, or 3 strictly ascending axes ([`TableAxis`]).
//!    * Interpolation modes ([`TableInterp`]):
//!      - `Linear`: multilinear (linear / bilinear / trilinear) interpolation.
//!      - `Akima`: classical Akima (1970) local oscillation-free $C^1$ cubic spline (extended to
//!        bicubic / tricubic Hermite patches in 2D / 3D).
//!      - `MonotonicCubic`: Fritsch–Carlson (1980) shape-preserving monotonic PCHIP cubic Hermite
//!        spline (zero overshoot on monotonic data, extended to bicubic / tricubic Hermite patches).
//!    * Extrapolation modes ([`TableExtrap`]): `Clamp`, `Linear` ($C^1$ boundary tangent), `Error`.
//!    * Exact analytical derivatives ([`TableAsset::deriv_1d`], [`TableAsset::grad`]) suitable for
//!      adjoint sensitivity propagation.
//!    * Delimited text (CSV/TSV) importers/exporter and DOE-to-LUT grid builder
//!      ([`TableAsset::from_doe_cases`], [`TableAsset::from_case_results`]) for `Detailed -> Map`
//!      fidelity swaps, plus [`TableAsset::to_fn_spec_1d`] interop with [`crate::model::FnSpec::Table`].
//!
//! 2. **State-Dependent Property Laws ([`PropLaw`], [`MaterialState`])**:
//!    * Supports `Const`, `Table1D`, `Inline1D`, `Table2D`, `Poly`, `Expr` (via [`crate::expr`]),
//!      and `Arrhenius` laws evaluated at a multiphysics [`MaterialState`] $(T, f, H, \varepsilon,
//!      \dot{\varepsilon}, \lambda, \text{extra})$.
//!
//! 3. **Unified Multiphysics Material Definitions ([`MaterialDef`])**:
//!    * Single source of truth across mechanical (isotropic, orthotropic, Johnson–Cook, Nitinol
//!      superelastic, Mooney–Rivlin, Neo-Hookean), thermal (isotropic & orthotropic $k$, $c_p$,
//!      $\alpha$, $\varepsilon$, latent-heat PCM apparent heat capacity $c_{p,\text{eff}}(T)$),
//!      electrical/dielectric ($\sigma(T), \varepsilon_r(f,T), \tan\delta(f,T)$), magnetic
//!      ($\mu_r$, $B(H,T)$ with smooth Curie transition, $B_r(T)$, Steinmetz core loss), and optical
//!      (3-term Sellmeier dispersion $n(\lambda, T)$ with thermo-optic $dn/dT$).
//!    * Component parameter resolver ([`MaterialDef::resolve`],
//!      [`apply_material_to_component_params`]) and curated engineering preset library
//!      ([`builtin_materials`], [`find_builtin_material`]).
//!
//! # Governing Equations & Units
//!
//! All material properties are stored and returned in SI units unless noted:
//! * Temperature $T$ [K] (reference $T_0 = 293.15\text{ K} = 20\;^\circ\text{C}$), frequency $f$ [Hz],
//!   magnetic field $H$ [A/m], wavelength $\lambda$ [nm] (converted to $\mu\text{m}$ in Sellmeier).
//! * Mechanical: $\rho$ [kg/m³], $E, G, K, \sigma_y, H_p$ [Pa], $\nu$ [-].
//! * Thermal: $k$ [W/(m·K)], $c_p$ [J/(kg·K)], $\alpha$ [1/K], $\varepsilon$ [-], $L_f$ [J/kg].
//! * Electrical: $\sigma$ [S/m], $\varepsilon_r$ [-], $\tan\delta$ [-], $\varepsilon_0 = 8.8541878128\times 10^{-12}$ [F/m].
//! * Magnetic: $\mu_r$ [-], $B$ [T], $H$ [A/m], $B_r$ [T], $\mu_0 = 4\pi \times 10^{-7}$ [H/m],
//!   Steinmetz volumetric core loss $P_v = k_s f^\alpha B_{\text{peak}}^\beta$ [W/m³],
//!   Curie transition $B(H, T) = \mu_0 H + (B(H, T_0) - \mu_0 H)\sqrt{\max(0, 1 - (T/T_C)^2)}$.
//! * Optical Sellmeier:
//!   $$n^2(\lambda, T_0) = 1 + \sum_{k=1}^{3} \frac{B_k \lambda^2}{\lambda^2 - C_k}, \quad
//!     n(\lambda, T) = n(\lambda, T_0) + \frac{dn}{dT}(T - T_0), \quad \lambda\;[\mu\text{m}],\; C_k\;[\mu\text{m}^2].$$
//! * Phase-change apparent heat capacity (smooth $C^1$ cosine liquid fraction on
//!   $[T_m - \Delta T/2, T_m + \Delta T/2]$):
//!   $$f_L(T) = \tfrac{1}{2}\bigl(1 - \cos(\pi \xi)\bigr), \quad
//!     c_{p,\text{eff}}(T) = (1 - f_L) c_{p,s} + f_L c_{p,l} + L_f \frac{df_L}{dT}, \quad
//!     \int_{T_m - \Delta T/2}^{T_m + \Delta T/2} L_f \frac{df_L}{dT}\,dT = L_f.$$

use crate::model::{CaseSetup, FnSpec, Value};
use crate::run::CaseResult;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

/// Vacuum permittivity $\varepsilon_0$ [F/m].
pub const EPS0: f64 = 8.854_187_812_8e-12;
/// Vacuum permeability $\mu_0 = 4\pi \times 10^{-7}$ [H/m].
pub const MU0: f64 = 4.0 * PI * 1e-7;
/// Reference room temperature $T_0 = 20\;^\circ\text{C}$ [K].
pub const T_REF_K: f64 = 293.15;
/// Fraunhofer helium d-line wavelength $\lambda_d = 587.5618\text{ nm}$.
pub const LAMBDA_D_NM: f64 = 587.5618;

// =================================================================================================
// 1. First-Class 1D / 2D / 3D Lookup Tables (TableAsset)
// =================================================================================================

/// Interpolation scheme for [`TableAsset`] and [`PropLaw::Inline1D`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TableInterp {
    /// Multilinear (linear / bilinear / trilinear) interpolation.
    #[default]
    Linear,
    /// Akima (1970) local $C^1$ cubic spline (bicubic / tricubic Hermite in 2D / 3D).
    Akima,
    /// Fritsch–Carlson (1980) shape-preserving monotonic cubic Hermite (PCHIP) spline.
    MonotonicCubic,
}

impl TableInterp {
    pub const ALL: [TableInterp; 3] = [
        TableInterp::Linear,
        TableInterp::Akima,
        TableInterp::MonotonicCubic,
    ];

    pub fn label(self) -> &'static str {
        match self {
            TableInterp::Linear => "Linear",
            TableInterp::Akima => "Akima cubic",
            TableInterp::MonotonicCubic => "Monotonic cubic (PCHIP)",
        }
    }
}

/// Out-of-bounds query handling for [`TableAsset`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TableExtrap {
    /// Hold the nearest boundary value (zero derivative outside the domain).
    #[default]
    Clamp,
    /// Extend linearly along the boundary tangent ($C^1$-continuous for cubic splines).
    Linear,
    /// Return an error when any coordinate lies outside its axis bounds.
    Error,
}

impl TableExtrap {
    pub const ALL: [TableExtrap; 3] = [TableExtrap::Clamp, TableExtrap::Linear, TableExtrap::Error];

    pub fn label(self) -> &'static str {
        match self {
            TableExtrap::Clamp => "Clamp",
            TableExtrap::Linear => "Linear",
            TableExtrap::Error => "Error",
        }
    }
}

/// One coordinate axis of a [`TableAsset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TableAxis {
    pub name: String,
    #[serde(default)]
    pub unit: String,
    /// Strictly ascending finite coordinate breakpoints.
    pub coords: Vec<f64>,
}

/// First-class 1D, 2D, or 3D regular-grid engineering lookup table.
///
/// Values are stored in row-major order:
/// * 1D `(nx)`: `values[i]`
/// * 2D `(nx, ny)`: `values[i * ny + j]`
/// * 3D `(nx, ny, nz)`: `values[(i * ny + j) * nz + k]`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TableAsset {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// 1, 2, or 3 strictly ascending coordinate axes.
    pub axes: Vec<TableAxis>,
    /// Row-major flat value array of length equal to the product of axis lengths.
    pub values: Vec<f64>,
    #[serde(default)]
    pub value_unit: String,
    #[serde(default)]
    pub interp: TableInterp,
    #[serde(default)]
    pub extrap: TableExtrap,
}

impl TableAsset {
    /// Creates and validates a 1D lookup table.
    pub fn new_1d(
        name: impl Into<String>,
        axis_name: impl Into<String>,
        axis_unit: impl Into<String>,
        xs: Vec<f64>,
        values: Vec<f64>,
        value_unit: impl Into<String>,
        interp: TableInterp,
        extrap: TableExtrap,
    ) -> Result<Self, String> {
        let t = Self {
            name: name.into(),
            description: String::new(),
            axes: vec![TableAxis {
                name: axis_name.into(),
                unit: axis_unit.into(),
                coords: xs,
            }],
            values,
            value_unit: value_unit.into(),
            interp,
            extrap,
        };
        t.validate()?;
        Ok(t)
    }

    /// Creates and validates a 2D row-major lookup table (`values[i * ny + j]`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_2d(
        name: impl Into<String>,
        axis0: TableAxis,
        axis1: TableAxis,
        values: Vec<f64>,
        value_unit: impl Into<String>,
        interp: TableInterp,
        extrap: TableExtrap,
    ) -> Result<Self, String> {
        let t = Self {
            name: name.into(),
            description: String::new(),
            axes: vec![axis0, axis1],
            values,
            value_unit: value_unit.into(),
            interp,
            extrap,
        };
        t.validate()?;
        Ok(t)
    }

    /// Creates and validates a 3D row-major lookup table (`values[(i * ny + j) * nz + k]`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_3d(
        name: impl Into<String>,
        axis0: TableAxis,
        axis1: TableAxis,
        axis2: TableAxis,
        values: Vec<f64>,
        value_unit: impl Into<String>,
        interp: TableInterp,
        extrap: TableExtrap,
    ) -> Result<Self, String> {
        let t = Self {
            name: name.into(),
            description: String::new(),
            axes: vec![axis0, axis1, axis2],
            values,
            value_unit: value_unit.into(),
            interp,
            extrap,
        };
        t.validate()?;
        Ok(t)
    }

    /// Number of independent axes (1, 2, or 3).
    pub fn ndim(&self) -> usize {
        self.axes.len()
    }

    /// Validates dimensionality, strictly ascending axes, finiteness, and value buffer length.
    pub fn validate(&self) -> Result<(), String> {
        if self.axes.is_empty() || self.axes.len() > 3 {
            return Err(format!(
                "table '{}': expected 1..=3 axes, got {}",
                self.name,
                self.axes.len()
            ));
        }
        let mut expected_len = 1usize;
        for (ai, ax) in self.axes.iter().enumerate() {
            if ax.coords.is_empty() {
                return Err(format!("table '{}': axis {ai} ('{}') is empty", self.name, ax.name));
            }
            for (k, &v) in ax.coords.iter().enumerate() {
                if !v.is_finite() {
                    return Err(format!(
                        "table '{}': axis {ai} ('{}') coord[{k}] is not finite",
                        self.name, ax.name
                    ));
                }
                if k > 0 && v <= ax.coords[k - 1] {
                    return Err(format!(
                        "table '{}': axis {ai} ('{}') must be strictly ascending ({} <= {} at index {k})",
                        self.name, ax.name, v, ax.coords[k - 1]
                    ));
                }
            }
            expected_len = expected_len
                .checked_mul(ax.coords.len())
                .ok_or_else(|| format!("table '{}': grid size overflow", self.name))?;
        }
        if self.values.len() != expected_len {
            return Err(format!(
                "table '{}': expected {expected_len} values for axes {:?}, got {}",
                self.name,
                self.axes.iter().map(|a| a.coords.len()).collect::<Vec<_>>(),
                self.values.len()
            ));
        }
        if let Some(idx) = self.values.iter().position(|v| !v.is_finite()) {
            return Err(format!("table '{}': value[{idx}] is not finite", self.name));
        }
        Ok(())
    }

    /// Evaluates a 1D table at `x`.
    pub fn eval_1d(&self, x: f64) -> Result<f64, String> {
        self.eval_1d_with_deriv(x).map(|(v, _)| v)
    }

    /// Analytical first derivative $df/dx$ of a 1D table at `x`.
    pub fn deriv_1d(&self, x: f64) -> Result<f64, String> {
        self.eval_1d_with_deriv(x).map(|(_, d)| d)
    }

    /// Evaluates a 1D table and its analytical derivative `(f(x), f'(x))`.
    pub fn eval_1d_with_deriv(&self, x: f64) -> Result<(f64, f64), String> {
        if self.axes.len() != 1 {
            return Err(format!(
                "table '{}': eval_1d requires a 1D table, got {}D",
                self.name,
                self.axes.len()
            ));
        }
        if !x.is_finite() {
            return Err(format!("table '{}': query x is not finite", self.name));
        }
        let xs = &self.axes[0].coords;
        if self.values.len() != xs.len() || xs.is_empty() {
            return Err(format!("table '{}': inconsistent 1D dimensions", self.name));
        }
        eval_1d_slice(xs, &self.values, x, self.interp, self.extrap)
    }

    /// Evaluates a 2D table at `(x, y)`.
    pub fn eval_2d(&self, x: f64, y: f64) -> Result<f64, String> {
        self.eval_2d_with_grad(x, y).map(|(v, _)| v)
    }

    /// Evaluates a 2D table and its analytical gradient `(f(x, y), [∂f/∂x, ∂f/∂y])`.
    pub fn eval_2d_with_grad(&self, x: f64, y: f64) -> Result<(f64, [f64; 2]), String> {
        if self.axes.len() != 2 {
            return Err(format!(
                "table '{}': eval_2d requires a 2D table, got {}D",
                self.name,
                self.axes.len()
            ));
        }
        if !x.is_finite() || !y.is_finite() {
            return Err(format!("table '{}': query (x, y) is not finite", self.name));
        }
        let xs = &self.axes[0].coords;
        let ys = &self.axes[1].coords;
        let (nx, ny) = (xs.len(), ys.len());
        if nx == 0 || ny == 0 || self.values.len() != nx * ny {
            return Err(format!("table '{}': inconsistent 2D dimensions", self.name));
        }
        eval_2d_grid(xs, ys, &self.values, x, y, self.interp, self.extrap)
    }

    /// Evaluates a 3D table at `(x, y, z)`.
    pub fn eval_3d(&self, x: f64, y: f64, z: f64) -> Result<f64, String> {
        self.eval_3d_with_grad(x, y, z).map(|(v, _)| v)
    }

    /// Evaluates a 3D table and its analytical gradient `(f(x, y, z), [∂f/∂x, ∂f/∂y, ∂f/∂z])`.
    pub fn eval_3d_with_grad(&self, x: f64, y: f64, z: f64) -> Result<(f64, [f64; 3]), String> {
        if self.axes.len() != 3 {
            return Err(format!(
                "table '{}': eval_3d requires a 3D table, got {}D",
                self.name,
                self.axes.len()
            ));
        }
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err(format!("table '{}': query (x, y, z) is not finite", self.name));
        }
        let xs = &self.axes[0].coords;
        let ys = &self.axes[1].coords;
        let zs = &self.axes[2].coords;
        let (nx, ny, nz) = (xs.len(), ys.len(), zs.len());
        if nx == 0 || ny == 0 || nz == 0 || self.values.len() != nx * ny * nz {
            return Err(format!("table '{}': inconsistent 3D dimensions", self.name));
        }
        eval_3d_grid(xs, ys, zs, &self.values, x, y, z, self.interp, self.extrap)
    }

    /// Dimension-generic evaluator accepting 1, 2, or 3 coordinates.
    pub fn eval(&self, coords: &[f64]) -> Result<f64, String> {
        if coords.len() != self.axes.len() {
            return Err(format!(
                "table '{}': expected {} coordinate(s), got {}",
                self.name,
                self.axes.len(),
                coords.len()
            ));
        }
        match coords.len() {
            1 => self.eval_1d(coords[0]),
            2 => self.eval_2d(coords[0], coords[1]),
            3 => self.eval_3d(coords[0], coords[1], coords[2]),
            n => Err(format!("table '{}': unsupported dimension {n}", self.name)),
        }
    }

    /// Dimension-generic exact analytical gradient $\nabla f(\mathbf{x})$ for adjoints and optimizers.
    pub fn grad(&self, coords: &[f64]) -> Result<Vec<f64>, String> {
        if coords.len() != self.axes.len() {
            return Err(format!(
                "table '{}': expected {} coordinate(s), got {}",
                self.name,
                self.axes.len(),
                coords.len()
            ));
        }
        match coords.len() {
            1 => self.deriv_1d(coords[0]).map(|d| vec![d]),
            2 => self.eval_2d_with_grad(coords[0], coords[1]).map(|(_, g)| g.to_vec()),
            3 => self.eval_3d_with_grad(coords[0], coords[1], coords[2]).map(|(_, g)| g.to_vec()),
            n => Err(format!("table '{}': unsupported dimension {n}", self.name)),
        }
    }

    /// Converts a 1D [`TableAsset`] to [`FnSpec::Table`] for seamless interop with Chrono and
    /// existing component function attributes. Returns `None` for 2D/3D tables.
    pub fn to_fn_spec_1d(&self) -> Option<FnSpec> {
        if self.axes.len() != 1 || self.values.len() != self.axes[0].coords.len() {
            return None;
        }
        let pts = self.axes[0]
            .coords
            .iter()
            .zip(&self.values)
            .map(|(&x, &y)| [x, y])
            .collect();
        Some(FnSpec::Table { pts })
    }

    /// Parses a 1D table from CSV/TSV/semicolon/whitespace delimited text.
    ///
    /// Automatically extracts optional column headers (including `[unit]` suffixes such as
    /// `"Temperature [K]"`), skips `#` / `//` comments, and sorts rows by `x`.
    pub fn from_csv_1d(
        name: impl Into<String>,
        text: &str,
        x_col: usize,
        y_col: usize,
        interp: TableInterp,
    ) -> Result<Self, String> {
        let (headers, rows) = parse_delimited_numeric(text)?;
        let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(rows.len());
        for (ri, row) in rows.iter().enumerate() {
            let x = *row
                .get(x_col)
                .ok_or_else(|| format!("row {ri}: missing x column {x_col}"))?;
            let y = *row
                .get(y_col)
                .ok_or_else(|| format!("row {ri}: missing y column {y_col}"))?;
            if !x.is_finite() || !y.is_finite() {
                return Err(format!("row {ri}: non-finite number"));
            }
            pairs.push((x, y));
        }
        if pairs.is_empty() {
            return Err("CSV contains no numeric rows".into());
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        for w in pairs.windows(2) {
            if w[1].0 <= w[0].0 {
                return Err(format!("duplicate x coordinate {} in 1D CSV", w[1].0));
            }
        }
        let (ax_name, ax_unit) = headers
            .get(x_col)
            .map(|h| split_header_unit(h))
            .unwrap_or_else(|| ("x".into(), String::new()));
        let (_, val_unit) = headers
            .get(y_col)
            .map(|h| split_header_unit(h))
            .unwrap_or_else(|| (String::new(), String::new()));
        let xs: Vec<f64> = pairs.iter().map(|p| p.0).collect();
        let ys: Vec<f64> = pairs.iter().map(|p| p.1).collect();
        Self::new_1d(name, ax_name, ax_unit, xs, ys, val_unit, interp, TableExtrap::Clamp)
    }

    /// Parses a 2D regular matrix CSV/TSV grid:
    /// * First non-comment row: optional corner label followed by axis-1 (column) coordinates.
    /// * Subsequent rows: axis-0 (row) coordinate followed by row values.
    ///
    /// Rows and columns are automatically sorted in ascending coordinate order.
    #[allow(clippy::too_many_arguments)]
    pub fn from_csv_2d_grid(
        name: impl Into<String>,
        text: &str,
        axis0_name: impl Into<String>,
        axis0_unit: impl Into<String>,
        axis1_name: impl Into<String>,
        axis1_unit: impl Into<String>,
        value_unit: impl Into<String>,
        interp: TableInterp,
    ) -> Result<Self, String> {
        let mut lines = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("//"));
        let header_line = lines.next().ok_or("2D CSV grid is empty")?;
        let header_fields = split_csv_fields(header_line);
        if header_fields.len() < 2 {
            return Err("2D CSV header needs corner cell plus at least one column coordinate".into());
        }
        let raw_y: Vec<f64> = header_fields[1..]
            .iter()
            .enumerate()
            .map(|(j, s)| {
                s.parse::<f64>()
                    .map_err(|_| format!("2D CSV header column {} ('{s}') is not a number", j + 1))
            })
            .collect::<Result<_, _>>()?;
        let ny = raw_y.len();

        let mut raw_rows: Vec<(f64, Vec<f64>)> = Vec::new();
        for (ri, line) in lines.enumerate() {
            let fields = split_csv_fields(line);
            if fields.len() != ny + 1 {
                return Err(format!(
                    "2D CSV row {}: expected {} columns (x + {ny} values), got {}",
                    ri + 1,
                    ny + 1,
                    fields.len()
                ));
            }
            let x = fields[0]
                .parse::<f64>()
                .map_err(|_| format!("2D CSV row {}: bad x coordinate '{}'", ri + 1, fields[0]))?;
            let vals: Vec<f64> = fields[1..]
                .iter()
                .enumerate()
                .map(|(j, s)| {
                    s.parse::<f64>().map_err(|_| {
                        format!("2D CSV row {} col {}: bad number '{s}'", ri + 1, j + 1)
                    })
                })
                .collect::<Result<_, _>>()?;
            raw_rows.push((x, vals));
        }
        if raw_rows.is_empty() {
            return Err("2D CSV grid has no data rows".into());
        }

        // Sort columns (y) and rows (x) ascending
        let mut col_order: Vec<usize> = (0..ny).collect();
        col_order.sort_by(|&a, &b| raw_y[a].total_cmp(&raw_y[b]));
        let ys: Vec<f64> = col_order.iter().map(|&j| raw_y[j]).collect();
        raw_rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        let xs: Vec<f64> = raw_rows.iter().map(|(x, _)| *x).collect();
        let mut values = Vec::with_capacity(xs.len() * ny);
        for (_, row) in &raw_rows {
            for &j in &col_order {
                values.push(row[j]);
            }
        }
        Self::new_2d(
            name,
            TableAxis {
                name: axis0_name.into(),
                unit: axis0_unit.into(),
                coords: xs,
            },
            TableAxis {
                name: axis1_name.into(),
                unit: axis1_unit.into(),
                coords: ys,
            },
            values,
            value_unit,
            interp,
            TableExtrap::Clamp,
        )
    }

    /// Parses scattered (tabular) 1D, 2D, or 3D regular-grid CSV/TSV columns into a [`TableAsset`].
    ///
    /// `axis_cols` selects 1..=3 coordinate columns and `val_col` selects the output value column.
    pub fn from_csv_scattered(
        name: impl Into<String>,
        text: &str,
        axis_cols: &[usize],
        val_col: usize,
        value_unit: impl Into<String>,
        interp: TableInterp,
    ) -> Result<Self, String> {
        if axis_cols.is_empty() || axis_cols.len() > 3 {
            return Err(format!("expected 1..=3 axis columns, got {}", axis_cols.len()));
        }
        let (headers, rows) = parse_delimited_numeric(text)?;
        let mut axis_names = Vec::with_capacity(axis_cols.len());
        let mut axis_units = Vec::with_capacity(axis_cols.len());
        for (k, &col) in axis_cols.iter().enumerate() {
            let (nm, un) = headers
                .get(col)
                .map(|h| split_header_unit(h))
                .unwrap_or_else(|| (format!("x{k}"), String::new()));
            axis_names.push(nm);
            axis_units.push(un);
        }
        let v_unit = {
            let u = value_unit.into();
            if u.is_empty() {
                headers
                    .get(val_col)
                    .map(|h| split_header_unit(h).1)
                    .unwrap_or_default()
            } else {
                u
            }
        };
        let mut samples = Vec::with_capacity(rows.len());
        for (ri, row) in rows.iter().enumerate() {
            let mut coords = Vec::with_capacity(axis_cols.len());
            for &col in axis_cols {
                let c = *row
                    .get(col)
                    .ok_or_else(|| format!("row {ri}: missing axis column {col}"))?;
                coords.push(c);
            }
            let val = *row
                .get(val_col)
                .ok_or_else(|| format!("row {ri}: missing value column {val_col}"))?;
            samples.push((coords, val));
        }
        let name_refs: Vec<&str> = axis_names.iter().map(String::as_str).collect();
        let unit_refs: Vec<&str> = axis_units.iter().map(String::as_str).collect();
        Self::from_doe_cases(name, &name_refs, &unit_refs, v_unit, &samples, interp)
    }

    /// Exports this 1D, 2D, or 3D table to CSV text.
    ///
    /// * 1D: two-column `x,value` CSV (round-trips with [`TableAsset::from_csv_1d`]).
    /// * 2D: matrix CSV with column coordinates in row 0 (round-trips with [`TableAsset::from_csv_2d_grid`]).
    /// * 3D: four-column `x,y,z,value` tabular CSV (round-trips with [`TableAsset::from_csv_scattered`]).
    pub fn to_csv(&self) -> String {
        let mut out = String::new();
        let fmt_hdr = |n: &str, u: &str| {
            if u.is_empty() {
                n.to_string()
            } else {
                format!("{n} [{u}]")
            }
        };
        match self.axes.len() {
            1 => {
                out.push_str(&format!(
                    "{},{}\n",
                    fmt_hdr(&self.axes[0].name, &self.axes[0].unit),
                    fmt_hdr(&self.name, &self.value_unit)
                ));
                for (&x, &v) in self.axes[0].coords.iter().zip(&self.values) {
                    out.push_str(&format!("{x},{v}\n"));
                }
            }
            2 => {
                let (xs, ys) = (&self.axes[0].coords, &self.axes[1].coords);
                out.push_str(&format!("{}/{}", self.axes[0].name, self.axes[1].name));
                for &y in ys {
                    out.push_str(&format!(",{y}"));
                }
                out.push('\n');
                let ny = ys.len();
                for (i, &x) in xs.iter().enumerate() {
                    out.push_str(&format!("{x}"));
                    for j in 0..ny {
                        out.push_str(&format!(",{}", self.values[i * ny + j]));
                    }
                    out.push('\n');
                }
            }
            3 => {
                let (xs, ys, zs) = (&self.axes[0].coords, &self.axes[1].coords, &self.axes[2].coords);
                out.push_str(&format!(
                    "{},{},{},{}\n",
                    fmt_hdr(&self.axes[0].name, &self.axes[0].unit),
                    fmt_hdr(&self.axes[1].name, &self.axes[1].unit),
                    fmt_hdr(&self.axes[2].name, &self.axes[2].unit),
                    fmt_hdr(&self.name, &self.value_unit)
                ));
                let (ny, nz) = (ys.len(), zs.len());
                for (i, &x) in xs.iter().enumerate() {
                    for (j, &y) in ys.iter().enumerate() {
                        for (k, &z) in zs.iter().enumerate() {
                            let v = self.values[(i * ny + j) * nz + k];
                            out.push_str(&format!("{x},{y},{z},{v}\n"));
                        }
                    }
                }
            }
            _ => {}
        }
        out
    }

    /// Builds a 1D, 2D, or 3D regular-grid [`TableAsset`] from DOE / parametric sweep samples
    /// `(coords, output_value)` for `Detailed -> Map` fidelity swapping.
    ///
    /// Floating-point axis coordinates within a relative tolerance of `1e-9` are snapped to unique
    /// sorted breakpoints; duplicate samples at the same grid node are averaged. Returns an error
    /// if the samples do not cover a complete Cartesian grid.
    pub fn from_doe_cases(
        name: impl Into<String>,
        axis_names: &[&str],
        axis_units: &[&str],
        value_unit: impl Into<String>,
        samples: &[(Vec<f64>, f64)],
        interp: TableInterp,
    ) -> Result<Self, String> {
        let name = name.into();
        let ndim = axis_names.len();
        if ndim == 0 || ndim > 3 {
            return Err(format!("DOE table '{name}': expected 1..=3 axes, got {ndim}"));
        }
        if axis_units.len() != ndim {
            return Err(format!(
                "DOE table '{name}': axis_units length {} != axis_names length {ndim}",
                axis_units.len()
            ));
        }
        if samples.is_empty() {
            return Err(format!("DOE table '{name}': no samples provided"));
        }
        for (si, (coords, val)) in samples.iter().enumerate() {
            if coords.len() != ndim {
                return Err(format!(
                    "DOE table '{name}': sample {si} has {} coords, expected {ndim}",
                    coords.len()
                ));
            }
            if !val.is_finite() || coords.iter().any(|c| !c.is_finite()) {
                return Err(format!("DOE table '{name}': sample {si} contains non-finite values"));
            }
        }

        // Cluster unique sorted breakpoints along each axis
        let mut axes = Vec::with_capacity(ndim);
        let mut tols = Vec::with_capacity(ndim);
        for d in 0..ndim {
            let mut vals: Vec<f64> = samples.iter().map(|(c, _)| c[d]).collect();
            vals.sort_by(f64::total_cmp);
            let span = (vals[vals.len() - 1] - vals[0])
                .abs()
                .max(vals[0].abs())
                .max(1.0);
            let tol = 1e-9 * span;
            let mut unique: Vec<f64> = Vec::new();
            for v in vals {
                match unique.last() {
                    Some(&prev) if (v - prev).abs() <= tol => {}
                    _ => unique.push(v),
                }
            }
            tols.push(tol);
            axes.push(TableAxis {
                name: axis_names[d].to_string(),
                unit: axis_units[d].to_string(),
                coords: unique,
            });
        }

        let total: usize = axes.iter().map(|a| a.coords.len()).product();
        let mut sums = vec![0.0; total];
        let mut counts = vec![0usize; total];

        for (coords, val) in samples {
            let mut flat = 0usize;
            for d in 0..ndim {
                let grid = &axes[d].coords;
                let idx = find_nearest_coord(grid, coords[d], tols[d]).ok_or_else(|| {
                    format!(
                        "DOE table '{name}': coord {} on axis '{}' does not match any grid point",
                        coords[d], axes[d].name
                    )
                })?;
                flat = flat * grid.len() + idx;
            }
            sums[flat] += *val;
            counts[flat] += 1;
        }

        let missing: usize = counts.iter().filter(|&&c| c == 0).count();
        if missing > 0 {
            return Err(format!(
                "DOE table '{name}': incomplete Cartesian grid ({missing} of {total} grid cells missing; axis sizes {:?})",
                axes.iter().map(|a| a.coords.len()).collect::<Vec<_>>()
            ));
        }

        let values: Vec<f64> = sums
            .into_iter()
            .zip(counts)
            .map(|(s, c)| s / c as f64)
            .collect();

        let table = Self {
            name,
            description: String::new(),
            axes,
            values,
            value_unit: value_unit.into(),
            interp,
            extrap: TableExtrap::Clamp,
        };
        table.validate()?;
        Ok(table)
    }

    /// Convenience builder extracting a 1D/2D/3D LUT directly from a [`CaseSetup`] and matching
    /// [`CaseResult`] slice (skipping failed cases).
    pub fn from_case_results(
        name: impl Into<String>,
        cases: &CaseSetup,
        results: &[CaseResult],
        axis_params: &[&str],
        value_unit: impl Into<String>,
        extract: impl Fn(&CaseResult) -> Option<f64>,
        interp: TableInterp,
    ) -> Result<Self, String> {
        let mut axis_units_owned = Vec::with_capacity(axis_params.len());
        for &p in axis_params {
            let u = cases
                .params
                .iter()
                .find(|cp| cp.name == p)
                .map(|cp| cp.unit.clone())
                .ok_or_else(|| format!("CaseSetup parameter '{p}' not found"))?;
            axis_units_owned.push(u);
        }
        let mut samples = Vec::new();
        for res in results {
            if res.error.is_some() {
                continue;
            }
            let Some(y) = extract(res) else { continue };
            let mut coords = Vec::with_capacity(axis_params.len());
            let mut ok = true;
            for &p in axis_params {
                match cases.value(p, res.case) {
                    Some(v) => coords.push(v),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                samples.push((coords, y));
            }
        }
        let unit_refs: Vec<&str> = axis_units_owned.iter().map(String::as_str).collect();
        Self::from_doe_cases(name, axis_params, &unit_refs, value_unit, &samples, interp)
    }
}

// -------------------------------------------------------------------------------------------------
// Interpolation & Analytical Derivative Kernels
// -------------------------------------------------------------------------------------------------

fn find_nearest_coord(grid: &[f64], x: f64, tol: f64) -> Option<usize> {
    let pos = grid.partition_point(|&g| g < x);
    let mut best: Option<(usize, f64)> = None;
    for cand in [pos.saturating_sub(1), pos] {
        if let Some(&g) = grid.get(cand) {
            let d = (g - x).abs();
            if d <= tol && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((cand, d));
            }
        }
    }
    best.map(|(i, _)| i)
}

/// Computes 1D tangent slopes `m[0..n]` for `Akima` or `MonotonicCubic` (Fritsch–Carlson PCHIP).
fn compute_1d_slopes(xs: &[f64], ys: &[f64], interp: TableInterp) -> Vec<f64> {
    let n = xs.len();
    if n <= 1 {
        return vec![0.0; n];
    }
    let mut h = Vec::with_capacity(n - 1);
    let mut d = Vec::with_capacity(n - 1);
    for k in 0..n - 1 {
        let hk = xs[k + 1] - xs[k];
        h.push(hk);
        d.push((ys[k + 1] - ys[k]) / hk);
    }
    if n == 2 || interp == TableInterp::Linear {
        return vec![d[0]; n];
    }
    match interp {
        TableInterp::Linear => vec![d[0]; n],
        TableInterp::MonotonicCubic => {
            // Fritsch-Carlson (1980) / Brodlie weighted harmonic mean PCHIP
            let mut m = vec![0.0; n];
            for k in 1..n - 1 {
                if d[k - 1] == 0.0 || d[k] == 0.0 || d[k - 1].signum() != d[k].signum() {
                    m[k] = 0.0;
                } else {
                    let w1 = 2.0 * h[k] + h[k - 1];
                    let w2 = h[k] + 2.0 * h[k - 1];
                    m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k]);
                }
            }
            // Non-centered shape-preserving three-point endpoint slopes
            m[0] = pchip_endpoint_slope(h[0], h[1], d[0], d[1]);
            m[n - 1] = pchip_endpoint_slope(h[n - 2], h[n - 3], d[n - 2], d[n - 3]);
            m
        }
        TableInterp::Akima => {
            // Akima (1970) extended secant array: e[k + 2] = d[k]
            let mut e = vec![0.0; n + 3];
            for k in 0..n - 1 {
                e[k + 2] = d[k];
            }
            e[1] = 2.0 * e[2] - e[3];
            e[0] = 2.0 * e[1] - e[2];
            e[n + 1] = 2.0 * e[n] - e[n - 1];
            e[n + 2] = 2.0 * e[n + 1] - e[n];

            let mut m = vec![0.0; n];
            for k in 0..n {
                let m1 = e[k];
                let m2 = e[k + 1];
                let m3 = e[k + 2];
                let m4 = e[k + 3];
                let w_left = (m4 - m3).abs();
                let w_right = (m2 - m1).abs();
                let w_sum = w_left + w_right;
                let scale = (m1.abs() + m2.abs() + m3.abs() + m4.abs()).max(1.0);
                if w_sum > 1e-30 * scale {
                    m[k] = (w_left * m2 + w_right * m3) / w_sum;
                } else {
                    m[k] = 0.5 * (m2 + m3);
                }
            }
            m
        }
    }
}

fn pchip_endpoint_slope(h0: f64, h1: f64, d0: f64, d1: f64) -> f64 {
    if d0 == 0.0 {
        return 0.0;
    }
    let mut s = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
    if s.signum() != d0.signum() {
        s = 0.0;
    } else if d0.signum() != d1.signum() && s.abs() > 3.0 * d0.abs() {
        s = 3.0 * d0;
    }
    s
}

/// Linear 1D basis `(cell_i, [w0, w1], [dw0/dx, dw1/dx])`.
fn axis_linear_basis(
    coords: &[f64],
    x: f64,
    extrap: TableExtrap,
) -> Result<(usize, usize, [f64; 2], [f64; 2]), String> {
    let n = coords.len();
    if n == 0 {
        return Err("empty axis".into());
    }
    if n == 1 {
        if extrap == TableExtrap::Error && (x - coords[0]).abs() > 1e-12 * coords[0].abs().max(1.0)
        {
            return Err(format!("coordinate {x} outside single-point axis [{}]", coords[0]));
        }
        return Ok((0, 0, [1.0, 0.0], [0.0, 0.0]));
    }
    if x < coords[0] {
        return match extrap {
            TableExtrap::Error => Err(format!(
                "coordinate {x} below table minimum {}",
                coords[0]
            )),
            TableExtrap::Clamp => Ok((0, 1, [1.0, 0.0], [0.0, 0.0])),
            TableExtrap::Linear => {
                let h = coords[1] - coords[0];
                let t = (x - coords[0]) / h;
                Ok((0, 1, [1.0 - t, t], [-1.0 / h, 1.0 / h]))
            }
        };
    }
    if x > coords[n - 1] {
        return match extrap {
            TableExtrap::Error => Err(format!(
                "coordinate {x} above table maximum {}",
                coords[n - 1]
            )),
            TableExtrap::Clamp => Ok((n - 2, n - 1, [0.0, 1.0], [0.0, 0.0])),
            TableExtrap::Linear => {
                let h = coords[n - 1] - coords[n - 2];
                let t = (x - coords[n - 2]) / h;
                Ok((n - 2, n - 1, [1.0 - t, t], [-1.0 / h, 1.0 / h]))
            }
        };
    }
    let idx = coords.partition_point(|&c| c <= x).clamp(1, n - 1);
    let i = idx - 1;
    let h = coords[i + 1] - coords[i];
    let t = (x - coords[i]) / h;
    Ok((i, i + 1, [1.0 - t, t], [-1.0 / h, 1.0 / h]))
}

/// Cubic Hermite 1D basis `(cell_i, cell_i1, H, dH/dx)` ordered as `[v0, v1, dv0, dv1]`.
fn axis_hermite_basis(
    coords: &[f64],
    x: f64,
    extrap: TableExtrap,
) -> Result<(usize, usize, [f64; 4], [f64; 4]), String> {
    let n = coords.len();
    if n == 0 {
        return Err("empty axis".into());
    }
    if n == 1 {
        if extrap == TableExtrap::Error && (x - coords[0]).abs() > 1e-12 * coords[0].abs().max(1.0)
        {
            return Err(format!("coordinate {x} outside single-point axis [{}]", coords[0]));
        }
        return Ok((0, 0, [1.0, 0.0, 0.0, 0.0], [0.0; 4]));
    }
    if x < coords[0] {
        return match extrap {
            TableExtrap::Error => Err(format!(
                "coordinate {x} below table minimum {}",
                coords[0]
            )),
            TableExtrap::Clamp => Ok((0, 1, [1.0, 0.0, 0.0, 0.0], [0.0; 4])),
            TableExtrap::Linear => Ok((
                0,
                1,
                [1.0, 0.0, x - coords[0], 0.0],
                [0.0, 0.0, 1.0, 0.0],
            )),
        };
    }
    if x > coords[n - 1] {
        return match extrap {
            TableExtrap::Error => Err(format!(
                "coordinate {x} above table maximum {}",
                coords[n - 1]
            )),
            TableExtrap::Clamp => Ok((n - 2, n - 1, [0.0, 1.0, 0.0, 0.0], [0.0; 4])),
            TableExtrap::Linear => Ok((
                n - 2,
                n - 1,
                [0.0, 1.0, 0.0, x - coords[n - 1]],
                [0.0, 0.0, 0.0, 1.0],
            )),
        };
    }
    let idx = coords.partition_point(|&c| c <= x).clamp(1, n - 1);
    let i = idx - 1;
    let h = coords[i + 1] - coords[i];
    let t = (x - coords[i]) / h;
    let om = 1.0 - t;
    let h00 = (1.0 + 2.0 * t) * om * om;
    let h01 = t * t * (3.0 - 2.0 * t);
    let h10 = t * om * om;
    let h11 = t * t * (t - 1.0);
    let dh00 = 6.0 * t * (t - 1.0);
    let dh01 = 6.0 * t * om;
    let dh10 = (3.0 * t - 1.0) * (t - 1.0);
    let dh11 = t * (3.0 * t - 2.0);
    Ok((
        i,
        i + 1,
        [h00, h01, h * h10, h * h11],
        [dh00 / h, dh01 / h, dh10, dh11],
    ))
}

/// Evaluates a 1D slice with exact analytical derivative.
pub(crate) fn eval_1d_slice(
    xs: &[f64],
    ys: &[f64],
    x: f64,
    interp: TableInterp,
    extrap: TableExtrap,
) -> Result<(f64, f64), String> {
    if interp == TableInterp::Linear || xs.len() <= 2 {
        let (i0, i1, w, dw) = axis_linear_basis(xs, x, extrap)?;
        let val = w[0] * ys[i0] + w[1] * ys[i1];
        let deriv = dw[0] * ys[i0] + dw[1] * ys[i1];
        return Ok((val, deriv));
    }
    let (i0, i1, h, dh) = axis_hermite_basis(xs, x, extrap)?;
    let lo = i0.saturating_sub(2);
    let hi = (i1 + 2).min(xs.len() - 1);
    let slopes = compute_1d_slopes(&xs[lo..=hi], &ys[lo..=hi], interp);
    let m0 = slopes[i0 - lo];
    let m1 = slopes[i1 - lo];
    let c = [ys[i0], ys[i1], m0, m1];
    let val = h[0] * c[0] + h[1] * c[1] + h[2] * c[2] + h[3] * c[3];
    let deriv = dh[0] * c[0] + dh[1] * c[1] + dh[2] * c[2] + dh[3] * c[3];
    Ok((val, deriv))
}

/// Evaluates a 2D row-major grid with exact analytical gradient `[∂f/∂x, ∂f/∂y]`.
fn eval_2d_grid(
    xs: &[f64],
    ys: &[f64],
    values: &[f64],
    x: f64,
    y: f64,
    interp: TableInterp,
    extrap: TableExtrap,
) -> Result<(f64, [f64; 2]), String> {
    let ny = ys.len();
    if interp == TableInterp::Linear {
        let (ix0, ix1, wx, dwx) = axis_linear_basis(xs, x, extrap)?;
        let (iy0, iy1, wy, dwy) = axis_linear_basis(ys, y, extrap)?;
        let f00 = values[ix0 * ny + iy0];
        let f01 = values[ix0 * ny + iy1];
        let f10 = values[ix1 * ny + iy0];
        let f11 = values[ix1 * ny + iy1];
        let v = wx[0] * (wy[0] * f00 + wy[1] * f01) + wx[1] * (wy[0] * f10 + wy[1] * f11);
        let dx = dwx[0] * (wy[0] * f00 + wy[1] * f01) + dwx[1] * (wy[0] * f10 + wy[1] * f11);
        let dy = wx[0] * (dwy[0] * f00 + dwy[1] * f01) + wx[1] * (dwy[0] * f10 + dwy[1] * f11);
        return Ok((v, [dx, dy]));
    }

    let (ix0, ix1, hx, dhx) = axis_hermite_basis(xs, x, extrap)?;
    let (iy0, iy1, hy, dhy) = axis_hermite_basis(ys, y, extrap)?;
    let x_lo = ix0.saturating_sub(2);
    let x_hi = (ix1 + 2).min(xs.len() - 1);
    let y_lo = iy0.saturating_sub(2);
    let y_hi = (iy1 + 2).min(ys.len() - 1);
    let sub_x = &xs[x_lo..=x_hi];
    let sub_y = &ys[y_lo..=y_hi];
    let (snx, sny) = (sub_x.len(), sub_y.len());

    let mut f = vec![0.0; snx * sny];
    for i in 0..snx {
        for j in 0..sny {
            f[i * sny + j] = values[(x_lo + i) * ny + (y_lo + j)];
        }
    }

    // fx along axis 0
    let mut fx = vec![0.0; snx * sny];
    let mut col_buf = vec![0.0; snx];
    for j in 0..sny {
        for i in 0..snx {
            col_buf[i] = f[i * sny + j];
        }
        let s = compute_1d_slopes(sub_x, &col_buf, interp);
        for i in 0..snx {
            fx[i * sny + j] = s[i];
        }
    }

    // fy along axis 1
    let mut fy = vec![0.0; snx * sny];
    for i in 0..snx {
        let s = compute_1d_slopes(sub_y, &f[i * sny..(i + 1) * sny], interp);
        fy[i * sny..(i + 1) * sny].copy_from_slice(&s);
    }

    // Symmetrized cross-derivative fxy = 0.5 * (∂(fx)/∂y + ∂(fy)/∂x)
    let mut fxy = vec![0.0; snx * sny];
    for i in 0..snx {
        let s = compute_1d_slopes(sub_y, &fx[i * sny..(i + 1) * sny], interp);
        for j in 0..sny {
            fxy[i * sny + j] = 0.5 * s[j];
        }
    }
    for j in 0..sny {
        for i in 0..snx {
            col_buf[i] = fy[i * sny + j];
        }
        let s = compute_1d_slopes(sub_x, &col_buf, interp);
        for i in 0..snx {
            fxy[i * sny + j] += 0.5 * s[i];
        }
    }

    let ci = [ix0 - x_lo, ix1 - x_lo];
    let cj = [iy0 - y_lo, iy1 - y_lo];
    let (mut val, mut gx, mut gy) = (0.0, 0.0, 0.0);
    for a in 0..4 {
        let i = ci[a % 2];
        for b in 0..4 {
            let j = cj[b % 2];
            let idx = i * sny + j;
            let coeff = match (a >= 2, b >= 2) {
                (false, false) => f[idx],
                (true, false) => fx[idx],
                (false, true) => fy[idx],
                (true, true) => fxy[idx],
            };
            val += hx[a] * hy[b] * coeff;
            gx += dhx[a] * hy[b] * coeff;
            gy += hx[a] * dhy[b] * coeff;
        }
    }
    Ok((val, [gx, gy]))
}

/// Evaluates a 3D row-major grid with exact analytical gradient `[∂f/∂x, ∂f/∂y, ∂f/∂z]`.
#[allow(clippy::too_many_arguments)]
fn eval_3d_grid(
    xs: &[f64],
    ys: &[f64],
    zs: &[f64],
    values: &[f64],
    x: f64,
    y: f64,
    z: f64,
    interp: TableInterp,
    extrap: TableExtrap,
) -> Result<(f64, [f64; 3]), String> {
    let (ny, nz) = (ys.len(), zs.len());
    if interp == TableInterp::Linear {
        let (ix0, ix1, wx, dwx) = axis_linear_basis(xs, x, extrap)?;
        let (iy0, iy1, wy, dwy) = axis_linear_basis(ys, y, extrap)?;
        let (iz0, iz1, wz, dwz) = axis_linear_basis(zs, z, extrap)?;
        let ixs = [ix0, ix1];
        let iys = [iy0, iy1];
        let izs = [iz0, iz1];
        let (mut val, mut gx, mut gy, mut gz) = (0.0, 0.0, 0.0, 0.0);
        for a in 0..2 {
            for b in 0..2 {
                for c in 0..2 {
                    let f = values[(ixs[a] * ny + iys[b]) * nz + izs[c]];
                    val += wx[a] * wy[b] * wz[c] * f;
                    gx += dwx[a] * wy[b] * wz[c] * f;
                    gy += wx[a] * dwy[b] * wz[c] * f;
                    gz += wx[a] * wy[b] * dwz[c] * f;
                }
            }
        }
        return Ok((val, [gx, gy, gz]));
    }

    let (ix0, ix1, hx, dhx) = axis_hermite_basis(xs, x, extrap)?;
    let (iy0, iy1, hy, dhy) = axis_hermite_basis(ys, y, extrap)?;
    let (iz0, iz1, hz, dhz) = axis_hermite_basis(zs, z, extrap)?;
    let x_lo = ix0.saturating_sub(2);
    let x_hi = (ix1 + 2).min(xs.len() - 1);
    let y_lo = iy0.saturating_sub(2);
    let y_hi = (iy1 + 2).min(ys.len() - 1);
    let z_lo = iz0.saturating_sub(2);
    let z_hi = (iz1 + 2).min(zs.len() - 1);
    let sub_x = &xs[x_lo..=x_hi];
    let sub_y = &ys[y_lo..=y_hi];
    let sub_z = &zs[z_lo..=z_hi];
    let (snx, sny, snz) = (sub_x.len(), sub_y.len(), sub_z.len());
    let at = |i: usize, j: usize, k: usize| (i * sny + j) * snz + k;
    let total = snx * sny * snz;

    let mut f = vec![0.0; total];
    for i in 0..snx {
        for j in 0..sny {
            for k in 0..snz {
                f[at(i, j, k)] = values[((x_lo + i) * ny + (y_lo + j)) * nz + (z_lo + k)];
            }
        }
    }

    let deriv_x = |arr: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; total];
        let mut buf = vec![0.0; snx];
        for j in 0..sny {
            for k in 0..snz {
                for i in 0..snx {
                    buf[i] = arr[at(i, j, k)];
                }
                let s = compute_1d_slopes(sub_x, &buf, interp);
                for i in 0..snx {
                    out[at(i, j, k)] = s[i];
                }
            }
        }
        out
    };
    let deriv_y = |arr: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; total];
        let mut buf = vec![0.0; sny];
        for i in 0..snx {
            for k in 0..snz {
                for j in 0..sny {
                    buf[j] = arr[at(i, j, k)];
                }
                let s = compute_1d_slopes(sub_y, &buf, interp);
                for j in 0..sny {
                    out[at(i, j, k)] = s[j];
                }
            }
        }
        out
    };
    let deriv_z = |arr: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; total];
        for i in 0..snx {
            for j in 0..sny {
                let start = at(i, j, 0);
                let s = compute_1d_slopes(sub_z, &arr[start..start + snz], interp);
                out[start..start + snz].copy_from_slice(&s);
            }
        }
        out
    };
    let avg2 = |a: &[f64], b: &[f64]| -> Vec<f64> {
        a.iter().zip(b).map(|(&u, &v)| 0.5 * (u + v)).collect()
    };

    let fx = deriv_x(&f);
    let fy = deriv_y(&f);
    let fz = deriv_z(&f);
    let fxy = avg2(&deriv_y(&fx), &deriv_x(&fy));
    let fxz = avg2(&deriv_z(&fx), &deriv_x(&fz));
    let fyz = avg2(&deriv_z(&fy), &deriv_y(&fz));
    let fxyz_a = deriv_z(&fxy);
    let fxyz_b = deriv_y(&fxz);
    let fxyz_c = deriv_x(&fyz);

    let ci = [ix0 - x_lo, ix1 - x_lo];
    let cj = [iy0 - y_lo, iy1 - y_lo];
    let ck = [iz0 - z_lo, iz1 - z_lo];
    let (mut val, mut gx, mut gy, mut gz) = (0.0, 0.0, 0.0, 0.0);
    for a in 0..4 {
        let i = ci[a % 2];
        for b in 0..4 {
            let j = cj[b % 2];
            for c in 0..4 {
                let k = ck[c % 2];
                let idx = at(i, j, k);
                let mask = ((a >= 2) as u8) | (((b >= 2) as u8) << 1) | (((c >= 2) as u8) << 2);
                let coeff = match mask {
                    0b000 => f[idx],
                    0b001 => fx[idx],
                    0b010 => fy[idx],
                    0b100 => fz[idx],
                    0b011 => fxy[idx],
                    0b101 => fxz[idx],
                    0b110 => fyz[idx],
                    _ => (fxyz_a[idx] + fxyz_b[idx] + fxyz_c[idx]) / 3.0,
                };
                val += hx[a] * hy[b] * hz[c] * coeff;
                gx += dhx[a] * hy[b] * hz[c] * coeff;
                gy += hx[a] * dhy[b] * hz[c] * coeff;
                gz += hx[a] * hy[b] * dhz[c] * coeff;
            }
        }
    }
    Ok((val, [gx, gy, gz]))
}

// -------------------------------------------------------------------------------------------------
// Delimited Text Parsing Helpers
// -------------------------------------------------------------------------------------------------

fn split_csv_fields(line: &str) -> Vec<&str> {
    let has_delim = line.contains(',') || line.contains(';') || line.contains('\t');
    let raw: Vec<&str> = if has_delim {
        line.split([',', ';', '\t']).collect()
    } else {
        line.split_whitespace().collect()
    };
    raw.into_iter()
        .map(|s| s.trim().trim_matches('"'))
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse_delimited_numeric(text: &str) -> Result<(Vec<String>, Vec<Vec<f64>>), String> {
    let mut header: Vec<String> = Vec::new();
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') || l.starts_with("//") {
            continue;
        }
        let fields = split_csv_fields(l);
        if fields.is_empty() {
            continue;
        }
        let parsed: Vec<Option<f64>> = fields.iter().map(|f| f.parse::<f64>().ok()).collect();
        if parsed.iter().all(Option::is_some) {
            rows.push(parsed.into_iter().map(Option::unwrap).collect());
        } else if rows.is_empty() {
            header = fields.into_iter().map(String::from).collect();
        }
    }
    if rows.is_empty() {
        return Err("no numeric rows found".into());
    }
    let min_cols = rows.iter().map(Vec::len).min().unwrap_or(0);
    if min_cols == 0 {
        return Err("empty numeric rows".into());
    }
    for r in &mut rows {
        r.truncate(min_cols);
    }
    Ok((header, rows))
}

fn split_header_unit(hdr: &str) -> (String, String) {
    let t = hdr.trim();
    if let (Some(a), Some(b)) = (t.find('['), t.rfind(']'))
        && b > a
    {
        return (t[..a].trim().to_string(), t[a + 1..b].trim().to_string());
    }
    (t.to_string(), String::new())
}

// =================================================================================================
// 2. MaterialState & State-Dependent Property Laws (PropLaw)
// =================================================================================================

/// Operating state at which temperature- and field-dependent material properties are evaluated.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialState {
    /// Temperature [K] (default: `293.15` K = 20 °C).
    pub t: f64,
    /// Excitation / electromagnetic / acoustic frequency [Hz].
    pub freq: f64,
    /// Magnetic field magnitude $|H|$ [A/m].
    pub h_field: f64,
    /// Equivalent strain [-].
    pub strain: f64,
    /// Equivalent strain rate [1/s].
    pub strain_rate: f64,
    /// Optical wavelength [nm] (default: Fraunhofer d-line `587.5618` nm).
    pub wavelength_nm: f64,
    /// Extra named state variables (e.g. pressure `"p"`, `"soc"`, `"humidity"`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, f64>,
}

impl Default for MaterialState {
    fn default() -> Self {
        Self {
            t: T_REF_K,
            freq: 0.0,
            h_field: 0.0,
            strain: 0.0,
            strain_rate: 0.0,
            wavelength_nm: LAMBDA_D_NM,
            extra: BTreeMap::new(),
        }
    }
}

impl MaterialState {
    /// Room-temperature state overridden to temperature `t_k` [K].
    pub fn at_temp_k(t_k: f64) -> Self {
        Self {
            t: t_k,
            ..Self::default()
        }
    }

    /// Room-temperature state overridden to temperature `t_c` [°C].
    pub fn at_temp_c(t_c: f64) -> Self {
        Self::at_temp_k(t_c + 273.15)
    }

    /// Looks up a named state variable (case-insensitive for canonical physical states).
    pub fn get_var(&self, var: &str) -> Option<f64> {
        let key = var.trim();
        if let Some(&v) = self.extra.get(key) {
            return Some(v);
        }
        match key.to_ascii_lowercase().as_str() {
            "t" | "temp" | "temperature" | "t_k" => Some(self.t),
            "t_c" | "tc" | "temp_c" => Some(self.t - 273.15),
            "f" | "freq" | "frequency" => Some(self.freq),
            "h" | "h_field" => Some(self.h_field),
            "eps" | "strain" => Some(self.strain),
            "eps_dot" | "strain_rate" => Some(self.strain_rate),
            "lambda" | "wavelength" | "wavelength_nm" => Some(self.wavelength_nm),
            "lambda_um" | "wavelength_um" => Some(self.wavelength_nm * 1e-3),
            _ => None,
        }
    }
}

/// Evaluation law for a scalar material property.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PropLaw {
    /// Constant value in the property's SI unit.
    Const(f64),
    /// Reference to a project-level 1D [`TableAsset`] by name, queried at state variable `var`.
    Table1D { table: String, var: String },
    /// Inline 1D `[T_K, value]` lookup points evaluated with `interp` and clamped at the ends.
    Inline1D {
        pts: Vec<[f64; 2]>,
        #[serde(default)]
        interp: TableInterp,
    },
    /// Reference to a project-level 2D [`TableAsset`] by name, queried at `(var_x, var_y)`.
    Table2D {
        table: String,
        var_x: String,
        var_y: String,
    },
    /// Polynomial in temperature: $\sum_{k=0}^{n} c_k (T - T_{\text{ref}})^k$ ($T, T_{\text{ref}}$ in [K]).
    Poly { coeffs: Vec<f64>, t_ref: f64 },
    /// Expression evaluated via [`crate::expr::eval`] with [`MaterialState`] variables bound.
    Expr {
        expr: String,
        #[serde(default)]
        unit: String,
    },
    /// Arrhenius law $A \exp(-E_a / (R T))$ where `pre` $= A$ and `ea_over_r` $= E_a / R$ [K].
    Arrhenius { pre: f64, ea_over_r: f64 },
    /// Value computed by a user-code module (`omp_property`, see [`crate::usercode`]): `module` is a module
    /// specification (`builtin:<name>`, a `.wasm` / `.wat` path, or a native plugin when enabled) and `params` go to the
    /// module's `omp_init`. The module gets `[T, f, H, strain, strain_rate, wavelength_nm]` of the
    /// [`MaterialState`] and returns the value in the property's SI unit.
    UserCode {
        module: String,
        #[serde(default)]
        params: Vec<f64>,
    },
}

impl Default for PropLaw {
    fn default() -> Self {
        PropLaw::Const(0.0)
    }
}

impl PropLaw {
    /// Evaluates the property law at `state`, returning `f64::NAN` if a referenced table or
    /// expression cannot be evaluated.
    pub fn eval(&self, state: &MaterialState, tables: &[TableAsset]) -> f64 {
        self.eval_checked(state, tables).unwrap_or(f64::NAN)
    }

    /// Evaluates the property law at `state`, returning a descriptive error on failure.
    pub fn eval_checked(
        &self,
        state: &MaterialState,
        tables: &[TableAsset],
    ) -> Result<f64, String> {
        match self {
            PropLaw::Const(v) => Ok(*v),
            PropLaw::Table1D { table, var } => {
                let tbl = find_table(tables, table)
                    .ok_or_else(|| format!("table '{table}' not found"))?;
                let x = state
                    .get_var(var)
                    .ok_or_else(|| format!("state variable '{var}' not found"))?;
                tbl.eval_1d(x)
            }
            PropLaw::Inline1D { pts, interp } => {
                if pts.is_empty() {
                    return Err("inline 1D property table is empty".into());
                }
                let xs: Vec<f64> = pts.iter().map(|p| p[0]).collect();
                let ys: Vec<f64> = pts.iter().map(|p| p[1]).collect();
                eval_1d_slice(&xs, &ys, state.t, *interp, TableExtrap::Clamp).map(|(v, _)| v)
            }
            PropLaw::Table2D {
                table,
                var_x,
                var_y,
            } => {
                let tbl = find_table(tables, table)
                    .ok_or_else(|| format!("table '{table}' not found"))?;
                let x = state
                    .get_var(var_x)
                    .ok_or_else(|| format!("state variable '{var_x}' not found"))?;
                let y = state
                    .get_var(var_y)
                    .ok_or_else(|| format!("state variable '{var_y}' not found"))?;
                tbl.eval_2d(x, y)
            }
            PropLaw::Poly { coeffs, t_ref } => {
                let dt = state.t - *t_ref;
                Ok(coeffs.iter().rev().fold(0.0, |acc, &c| acc * dt + c))
            }
            PropLaw::Expr { expr, unit } => {
                let lk = |name: &str| -> Option<(f64, String)> {
                    if let Some(&v) = state.extra.get(name) {
                        return Some((v, String::new()));
                    }
                    match name {
                        "T" | "t" | "T_K" => Some((state.t, "K".into())),
                        "T_C" | "Tc" => Some((state.t - 273.15, "°C".into())),
                        "f" | "freq" => Some((state.freq, "Hz".into())),
                        "H" | "h_field" => Some((state.h_field, "A/m".into())),
                        "strain" | "eps" => Some((state.strain, "-".into())),
                        "strain_rate" | "eps_dot" => Some((state.strain_rate, "1/s".into())),
                        "lambda" | "wavelength_nm" => Some((state.wavelength_nm, "nm".into())),
                        _ => None,
                    }
                };
                crate::expr::eval(expr, &lk, unit)
            }
            PropLaw::Arrhenius { pre, ea_over_r } => {
                let t = state.t.max(1e-6);
                Ok(pre * (-ea_over_r / t).exp())
            }
            PropLaw::UserCode { module, params } => crate::usercode::PropertyHook::new(module, params)
                .and_then(|h| h.eval(state))
                .map_err(|e| e.to_string()),
        }
    }
}

/// Finds a [`TableAsset`] by exact or case-insensitive name.
pub fn find_table<'a>(tables: &'a [TableAsset], name: &str) -> Option<&'a TableAsset> {
    let trimmed = name.trim();
    tables
        .iter()
        .find(|t| t.name == trimmed)
        .or_else(|| tables.iter().find(|t| t.name.eq_ignore_ascii_case(trimmed)))
}

// =================================================================================================
// 3. Unified Engineering Material Definition (MaterialDef)
// =================================================================================================

/// High-level engineering category for filtering and UI organization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MaterialCategory {
    StructuralAlloy,
    Polymer,
    PcbPackaging,
    OpticalGlass,
    CoolantFluid,
    PhaseChange,
    Magnetic,
    Semiconductor,
    Composite,
    #[default]
    Custom,
}

impl MaterialCategory {
    pub const ALL: [MaterialCategory; 10] = [
        MaterialCategory::StructuralAlloy,
        MaterialCategory::Polymer,
        MaterialCategory::PcbPackaging,
        MaterialCategory::OpticalGlass,
        MaterialCategory::CoolantFluid,
        MaterialCategory::PhaseChange,
        MaterialCategory::Magnetic,
        MaterialCategory::Semiconductor,
        MaterialCategory::Composite,
        MaterialCategory::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            MaterialCategory::StructuralAlloy => "Structural Alloy",
            MaterialCategory::Polymer => "Polymer & Elastomer",
            MaterialCategory::PcbPackaging => "PCB & Packaging",
            MaterialCategory::OpticalGlass => "Optical Glass",
            MaterialCategory::CoolantFluid => "Coolant & Fluid",
            MaterialCategory::PhaseChange => "Phase-Change (PCM)",
            MaterialCategory::Magnetic => "Magnetic",
            MaterialCategory::Semiconductor => "Semiconductor",
            MaterialCategory::Composite => "Composite",
            MaterialCategory::Custom => "Custom",
        }
    }
}

/// Orthotropic linear-elastic mechanical properties along material principal axes `(1, 2, 3)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrthotropicMech {
    pub e1: PropLaw,
    pub e2: PropLaw,
    pub e3: PropLaw,
    pub g12: PropLaw,
    pub g23: PropLaw,
    pub g13: PropLaw,
    pub nu12: PropLaw,
    pub nu23: PropLaw,
    pub nu13: PropLaw,
}

/// Evaluated orthotropic mechanical properties at a specific [`MaterialState`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedOrthotropicMech {
    pub e1: f64,
    pub e2: f64,
    pub e3: f64,
    pub g12: f64,
    pub g23: f64,
    pub g13: f64,
    pub nu12: f64,
    pub nu23: f64,
    pub nu13: f64,
}

impl ResolvedOrthotropicMech {
    /// Checks thermodynamic positive-definiteness of the 3D orthotropic compliance tensor.
    pub fn is_positive_definite(&self) -> bool {
        if self.e1 <= 0.0
            || self.e2 <= 0.0
            || self.e3 <= 0.0
            || self.g12 <= 0.0
            || self.g23 <= 0.0
            || self.g13 <= 0.0
        {
            return false;
        }
        let nu21 = self.nu12 * self.e2 / self.e1;
        let nu32 = self.nu23 * self.e3 / self.e2;
        let nu31 = self.nu13 * self.e3 / self.e1;
        let c12 = 1.0 - self.nu12 * nu21;
        let c23 = 1.0 - self.nu23 * nu32;
        let c13 = 1.0 - self.nu13 * nu31;
        let det = 1.0
            - self.nu12 * nu21
            - self.nu23 * nu32
            - self.nu13 * nu31
            - 2.0 * nu21 * nu32 * self.nu13;
        c12 > 0.0 && c23 > 0.0 && c13 > 0.0 && det > 0.0
    }
}

/// Advanced nonlinear mechanical constitutive models.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ConstitutiveParams {
    /// Johnson–Cook viscoplastic flow stress model:
    /// $\sigma_y = (A + B \varepsilon_p^n)(1 + C \ln(\dot{\varepsilon}_p/\dot{\varepsilon}_0))(1 - (T^*)^m)$.
    JohnsonCook {
        /// Initial yield stress $A$ [Pa].
        a: f64,
        /// Hardening modulus $B$ [Pa].
        b: f64,
        /// Hardening exponent $n$ [-].
        n: f64,
        /// Strain-rate sensitivity $C$ [-].
        c: f64,
        /// Thermal softening exponent $m$ [-].
        m: f64,
        /// Reference temperature $T_{\text{ref}}$ [K].
        t_ref: f64,
        /// Melting temperature $T_{\text{melt}}$ [K].
        t_melt: f64,
        /// Reference strain rate $\dot{\varepsilon}_0$ [1/s].
        eps0_dot: f64,
    },
    /// Superelastic Nitinol (Auricchio–Taylor / SMA) constitutive parameters.
    NitinolSuperelastic {
        /// Austenite Young's modulus $E_A$ [Pa].
        e_a: f64,
        /// Martensite Young's modulus $E_M$ [Pa].
        e_m: f64,
        /// Start of forward transformation $\sigma_{Ms}$ at $T_0$ [Pa].
        sigma_ms: f64,
        /// Finish of forward transformation $\sigma_{Mf}$ at $T_0$ [Pa].
        sigma_mf: f64,
        /// Start of reverse transformation $\sigma_{As}$ at $T_0$ [Pa].
        sigma_as: f64,
        /// Finish of reverse transformation $\sigma_{Af}$ at $T_0$ [Pa].
        sigma_af: f64,
        /// Maximum transformation strain $\varepsilon_L$ [-].
        eps_l: f64,
        /// Clausius–Clapeyron stress-temperature slope $C_M$ [Pa/K].
        c_m: f64,
        /// Reference temperature $T_0$ [K].
        t0: f64,
    },
    /// Two-parameter compressible Mooney–Rivlin hyperelastic energy:
    /// $W = C_{10}(\bar{I}_1 - 3) + C_{01}(\bar{I}_2 - 3) + \frac{1}{D_1}(J - 1)^2$.
    MooneyRivlin {
        /// $C_{10}$ [Pa].
        c10: f64,
        /// $C_{01}$ [Pa].
        c01: f64,
        /// Compressibility parameter $D_1 = 2/K_0$ [1/Pa].
        d1: f64,
    },
    /// Compressible Neo-Hookean hyperelastic model with shear modulus $\mu$ [Pa] and bulk modulus $K$ [Pa].
    NeoHookean { mu: f64, k_bulk: f64 },
    /// Ogden hyperelastic energy of up to three terms,
    /// $W = \sum_i \frac{\mu_i}{\alpha_i}(\bar\lambda_1^{\alpha_i} + \bar\lambda_2^{\alpha_i} + \bar\lambda_3^{\alpha_i} - 3) + \frac{K}{2}(J - 1)^2$.
    /// A term with $\mu_i = 0$ is unused; every used term needs $\mu_i\alpha_i > 0$.
    Ogden {
        /// $\mu_i$ [Pa].
        mu: [f64; 3],
        /// $\alpha_i$ [-].
        alpha: [f64; 3],
        /// Bulk modulus $K$ [Pa].
        k_bulk: f64,
    },
}

impl ConstitutiveParams {
    /// Evaluates Johnson–Cook flow stress [Pa] if this is `JohnsonCook`.
    pub fn eval_johnson_cook(&self, eps_p: f64, eps_dot: f64, t_k: f64) -> Option<f64> {
        let ConstitutiveParams::JohnsonCook {
            a,
            b,
            n,
            c,
            m,
            t_ref,
            t_melt,
            eps0_dot,
        } = *self
        else {
            return None;
        };
        let ep = eps_p.max(0.0);
        let strain_term = a + b * if ep == 0.0 { 0.0 } else { ep.powf(n) };
        let rate_ratio = (eps_dot / eps0_dot.max(1e-30)).max(1.0);
        let rate_term = 1.0 + c * rate_ratio.ln();
        let denom = (t_melt - t_ref).max(1e-6);
        let t_star = ((t_k - t_ref) / denom).clamp(0.0, 1.0);
        let temp_term = 1.0 - if t_star == 0.0 { 0.0 } else { t_star.powf(m) };
        Some((strain_term * rate_term * temp_term).max(0.0))
    }

    /// Evaluates Clausius–Clapeyron shifted Nitinol transformation stresses
    /// `(sigma_ms, sigma_mf, sigma_as, sigma_af)` [Pa] at temperature `t_k` [K].
    pub fn eval_nitinol_thresholds(&self, t_k: f64) -> Option<[f64; 4]> {
        let ConstitutiveParams::NitinolSuperelastic {
            sigma_ms,
            sigma_mf,
            sigma_as,
            sigma_af,
            c_m,
            t0,
            ..
        } = *self
        else {
            return None;
        };
        let d = c_m * (t_k - t0);
        Some([
            (sigma_ms + d).max(0.0),
            (sigma_mf + d).max(0.0),
            (sigma_as + d).max(0.0),
            (sigma_af + d).max(0.0),
        ])
    }

    /// Small-strain shear modulus $\mu_0$ [Pa] for hyperelastic variants.
    pub fn initial_shear_modulus(&self) -> Option<f64> {
        match *self {
            ConstitutiveParams::MooneyRivlin { c10, c01, .. } => Some(2.0 * (c10 + c01)),
            ConstitutiveParams::NeoHookean { mu, .. } => Some(mu),
            ConstitutiveParams::Ogden { mu, alpha, .. } => {
                Some(0.5 * (0..3).map(|i| mu[i] * alpha[i]).sum::<f64>())
            }
            _ => None,
        }
    }

    /// Ogden terms `[(mu_i, alpha_i)]` and bulk modulus [Pa] of the hyperelastic variants, as the
    /// `ogden_mu1..3` / `ogden_a1..3` / `kappa` attributes of a multiphysics solid expect them.
    ///
    /// Mooney-Rivlin is the Ogden energy with $(\mu_1, \alpha_1) = (2C_{10}, 2)$ and
    /// $(\mu_2, \alpha_2) = (-2C_{01}, -2)$ (for $\lambda_1\lambda_2\lambda_3 = 1$ the sums of
    /// $\lambda^2$ and $\lambda^{-2}$ are $I_1$ and $I_2$); Neo-Hookean is $(\mu, 2)$.
    pub fn ogden_terms(&self) -> Option<([[f64; 2]; 3], f64)> {
        match *self {
            ConstitutiveParams::Ogden { mu, alpha, k_bulk } => {
                Some(([[mu[0], alpha[0]], [mu[1], alpha[1]], [mu[2], alpha[2]]], k_bulk))
            }
            ConstitutiveParams::MooneyRivlin { c10, c01, d1 } => Some((
                [[2.0 * c10, 2.0], [-2.0 * c01, -2.0], [0.0, 1.0]],
                if d1 > 0.0 { 2.0 / d1 } else { f64::NAN },
            )),
            ConstitutiveParams::NeoHookean { mu, k_bulk } => {
                Some(([[mu, 2.0], [0.0, 1.0], [0.0, 1.0]], k_bulk))
            }
            _ => None,
        }
    }

    /// Mooney-Rivlin `(C10, C01, K)` [Pa] of the hyperelastic variants. An Ogden material gives its
    /// initial shear modulus as Neo-Hookean ($C_{10} = \mu_0 / 2$, $C_{01} = 0$).
    pub fn mooney_rivlin_terms(&self) -> Option<(f64, f64, f64)> {
        match *self {
            ConstitutiveParams::MooneyRivlin { c10, c01, d1 } => {
                Some((c10, c01, if d1 > 0.0 { 2.0 / d1 } else { f64::NAN }))
            }
            ConstitutiveParams::NeoHookean { mu, k_bulk } => Some((0.5 * mu, 0.0, k_bulk)),
            ConstitutiveParams::Ogden { k_bulk, .. } => {
                self.initial_shear_modulus().map(|g| (0.5 * g, 0.0, k_bulk))
            }
            _ => None,
        }
    }

    /// Fits the J2 flow stress of a multiphysics solid (linear isotropic hardening plus Voce
    /// saturation, `sigma_y(e) = sy + h_iso e + (sigma_inf - sy)(1 - exp(-delta e))`) to the
    /// Johnson-Cook curve at temperature `t_k` [K] and the reference strain rate (the quasi-static
    /// curve), over the equivalent plastic strain `0 ..= 0.3`. Returns `(sy, h_iso, sigma_inf, delta)`
    /// [Pa, Pa, Pa, -].
    ///
    /// The initial yield stress is the Johnson-Cook value at zero plastic strain. The linear and the
    /// saturating terms are fitted together: for a given `delta` the two amplitudes follow from a
    /// non-negative linear least-squares problem, and `delta` minimizes that residual (logarithmic
    /// scan, then golden-section refinement). The residual is the relative error of the flow
    /// stress, sampled quadratically in strain so that the steep start of the Johnson-Cook curve
    /// (exponent n < 1) is resolved. For the preset metals the largest error between plastic
    /// strains 0.002 and 0.3 is 0.5-8 % (S355: 5.8 %, copper: 7.9 %, 304L: 2.4 %).
    pub fn fit_j2_hardening(&self, t_k: f64) -> Option<(f64, f64, f64, f64)> {
        const E_MAX: f64 = 0.3;
        const N: usize = 121;
        let ConstitutiveParams::JohnsonCook { eps0_dot, .. } = *self else {
            return None;
        };
        let e: Vec<f64> = (0..N).map(|i| E_MAX * (i as f64 / (N - 1) as f64).powi(2)).collect();
        let f: Vec<f64> = e.iter().map(|&x| self.eval_johnson_cook(x, eps0_dot, t_k)).collect::<Option<_>>()?;
        let sy = f[0];
        if !(sy > 0.0) || f.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return None;
        }
        // weighted rows: relative error of sy + h e + q (1 - exp(-delta e)) against the curve
        let w: Vec<f64> = f.iter().map(|v| 1.0 / v).collect();
        let d: Vec<f64> = f.iter().zip(&w).map(|(v, wi)| (v - sy) * wi).collect();
        // non-negative least squares in (h, q) for a given delta: the best of the four active sets
        let solve = |delta: f64| -> (f64, f64, f64) {
            let a: Vec<f64> = e.iter().zip(&w).map(|(x, wi)| x * wi).collect();
            let b: Vec<f64> = e.iter().zip(&w).map(|(x, wi)| (1.0 - (-delta * x).exp()) * wi).collect();
            let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(x, y)| x * y).sum::<f64>();
            let (aa, ab, bb, ad, bd, dd) = (dot(&a, &a), dot(&a, &b), dot(&b, &b), dot(&a, &d), dot(&b, &d), dot(&d, &d));
            // residual |h a + q b - d|^2 from the normal-equation sums
            let res = |h: f64, q: f64| dd - 2.0 * (h * ad + q * bd) + h * h * aa + 2.0 * h * q * ab + q * q * bb;
            let mut best = (res(0.0, 0.0), 0.0, 0.0);
            let det = aa * bb - ab * ab;
            if det > 1e-14 * aa * bb {
                let h = (bb * ad - ab * bd) / det;
                let q = (aa * bd - ab * ad) / det;
                if h >= 0.0 && q >= 0.0 && res(h, q) < best.0 {
                    best = (res(h, q), h, q);
                }
            }
            if aa > 0.0 && ad > 0.0 && res(ad / aa, 0.0) < best.0 {
                best = (res(ad / aa, 0.0), ad / aa, 0.0);
            }
            if bb > 0.0 && bd > 0.0 && res(0.0, bd / bb) < best.0 {
                best = (res(0.0, bd / bb), 0.0, bd / bb);
            }
            best
        };
        // log-spaced scan of delta, then golden-section refinement around the best scan point
        let (l_min, l_max, n_scan) = (0.5f64.ln(), 5000.0f64.ln(), 120usize);
        let l_at = |k: usize| l_min + (l_max - l_min) * k as f64 / (n_scan - 1) as f64;
        let k_best = (0..n_scan).min_by(|&i, &j| solve(l_at(i).exp()).0.total_cmp(&solve(l_at(j).exp()).0))?;
        let (mut lo, mut hi) = (l_at(k_best.saturating_sub(1)), l_at((k_best + 1).min(n_scan - 1)));
        let g = 0.5 * (5f64.sqrt() - 1.0);
        for _ in 0..60 {
            let (m1, m2) = (hi - g * (hi - lo), lo + g * (hi - lo));
            if solve(m1.exp()).0 < solve(m2.exp()).0 {
                hi = m2;
            } else {
                lo = m1;
            }
        }
        let delta = (0.5 * (lo + hi)).exp();
        let (_, h, q) = solve(delta);
        if q <= 1e-9 * sy {
            // no saturating part: pure linear hardening
            return Some((sy, h, sy, 0.0));
        }
        Some((sy, h, sy + q, delta))
    }
}

/// Phase-change material (PCM) latent-heat melting/solidification parameters.
///
/// Uses a smooth $C^1$ cosine liquid fraction $f_L(T)$ across $[T_m - \Delta T/2, T_m + \Delta T/2]$
/// whose apparent heat capacity integrates to exact latent heat $L_f$:
/// $$\int_{T_m - \Delta T/2}^{T_m + \Delta T/2} L_f \frac{df_L}{dT}\,dT = L_f.$$
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PcmParams {
    /// Melting / solidification center temperature $T_m$ [K].
    pub t_melt: f64,
    /// Full mushy-zone temperature width $\Delta T_{\text{mushy}}$ [K] ($> 0$).
    pub dt_mushy: f64,
    /// Specific latent heat of fusion $L_f$ [J/kg].
    pub latent_heat: f64,
    /// Liquid-phase thermal conductivity $k_l$ [W/(m·K)].
    pub k_liquid: f64,
    /// Liquid-phase specific heat capacity $c_{p,l}$ [J/(kg·K)].
    pub cp_liquid: f64,
}

impl PcmParams {
    /// Smooth $C^1$ liquid fraction $f_L(T) \in [0, 1]$ and its derivative $df_L/dT$ [1/K].
    pub fn liquid_fraction_and_deriv(&self, t_k: f64) -> (f64, f64) {
        let dt = self.dt_mushy.max(1e-6);
        let t_sol = self.t_melt - 0.5 * dt;
        let t_liq = self.t_melt + 0.5 * dt;
        if t_k <= t_sol {
            (0.0, 0.0)
        } else if t_k >= t_liq {
            (1.0, 0.0)
        } else {
            let xi = (t_k - t_sol) / dt;
            let fl = 0.5 * (1.0 - (PI * xi).cos());
            let dfl_dt = 0.5 * (PI / dt) * (PI * xi).sin();
            (fl, dfl_dt)
        }
    }

    /// Liquid fraction $f_L(T) \in [0, 1]$.
    pub fn liquid_fraction(&self, t_k: f64) -> f64 {
        self.liquid_fraction_and_deriv(t_k).0
    }

    /// Effective apparent specific heat $c_{p,\text{eff}}(T)$ [J/(kg·K)] including latent heat.
    pub fn cp_eff(&self, t_k: f64, cp_solid: f64) -> f64 {
        let (fl, dfl_dt) = self.liquid_fraction_and_deriv(t_k);
        (1.0 - fl) * cp_solid + fl * self.cp_liquid + self.latent_heat * dfl_dt
    }

    /// Effective phase-blended thermal conductivity $k_{\text{eff}}(T)$ [W/(m·K)].
    pub fn k_eff(&self, t_k: f64, k_solid: f64) -> f64 {
        let fl = self.liquid_fraction(t_k);
        (1.0 - fl) * k_solid + fl * self.k_liquid
    }

    /// Exact analytical specific enthalpy $h(T) - h(T_{\text{ref}})$ [J/kg] satisfying
    /// $dh/dT = c_{p,\text{eff}}(T)$ (assuming constant solid $c_{p,s}$).
    pub fn enthalpy_diff(&self, t_k: f64, t_ref_k: f64, cp_solid: f64) -> f64 {
        self.enthalpy_antideriv(t_k, cp_solid) - self.enthalpy_antideriv(t_ref_k, cp_solid)
    }

    fn enthalpy_antideriv(&self, t_k: f64, cp_solid: f64) -> f64 {
        let dt = self.dt_mushy.max(1e-6);
        let t_sol = self.t_melt - 0.5 * dt;
        let t_liq = self.t_melt + 0.5 * dt;
        let dcp = self.cp_liquid - cp_solid;
        if t_k <= t_sol {
            cp_solid * (t_k - t_sol)
        } else if t_k >= t_liq {
            let mushy_sensible = cp_solid * dt + 0.5 * dcp * dt;
            mushy_sensible + self.latent_heat + self.cp_liquid * (t_k - t_liq)
        } else {
            let xi = (t_k - t_sol) / dt;
            let int_fl = 0.5 * dt * (xi - (PI * xi).sin() / PI);
            let fl = 0.5 * (1.0 - (PI * xi).cos());
            cp_solid * (t_k - t_sol) + dcp * int_fl + self.latent_heat * fl
        }
    }
}

/// Smooth Curie transition factor $\sqrt{\max(0, 1 - (T / T_C)^2)}$.
pub fn curie_factor(t_k: f64, curie_temp_k: f64) -> f64 {
    if !curie_temp_k.is_finite() || curie_temp_k <= 0.0 {
        return 1.0;
    }
    let ratio = (t_k.max(0.0)) / curie_temp_k;
    (1.0 - ratio * ratio).max(0.0).sqrt()
}

/// Unified multiphysics engineering material definition (`FORMAT = 4`).
///
/// Serves as the single source of truth for mechanics, FEA, thermal, PCB/packaging, magnetics,
/// optics, coolants/PCM, and CAD/geometry mass properties.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialDef {
    /// Stable machine-readable identifier (e.g. `"steel_s355"`, `"fr4_tg170"`, `"nbk7"`).
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    #[serde(default)]
    pub category: MaterialCategory,
    #[serde(default)]
    pub description: String,
    /// Display RGBA color `[r, g, b, a]` for 3D CAD / geometry / FEA rendering.
    #[serde(default = "default_color")]
    pub color: [u8; 4],
    /// Optional visual appearance override (color, metallic, roughness, opacity) for CAD & animations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appearance: Option<MaterialAppearance>,

    // ---- Mechanical ----
    /// Mass density $\rho$ [kg/m³].
    pub rho: PropLaw,
    /// Isotropic Young's modulus $E(T)$ [Pa].
    pub youngs: PropLaw,
    /// Isotropic Poisson's ratio $\nu(T)$ [-].
    pub poisson: PropLaw,
    /// Optional yield stress $\sigma_y(T)$ [Pa].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yield_stress: Option<PropLaw>,
    /// Optional plastic hardening tangent modulus $H_p(T)$ [Pa].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardening_modulus: Option<PropLaw>,
    /// Optional 3D orthotropic elastic tensor parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orthotropic: Option<OrthotropicMech>,
    /// Optional nonlinear viscoplastic / superelastic / hyperelastic constitutive model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constitutive: Option<ConstitutiveParams>,

    // ---- Thermal ----
    /// Isotropic thermal conductivity $k(T)$ [W/(m·K)].
    pub k_th: PropLaw,
    /// Optional orthotropic thermal conductivity `[k_x, k_y, k_z]` [W/(m·K)].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_th_ortho: Option<[PropLaw; 3]>,
    /// Specific heat capacity $c_p(T)$ [J/(kg·K)] (solid phase when `pcm` is present).
    pub cp: PropLaw,
    /// Linear coefficient of thermal expansion $\alpha(T)$ [1/K].
    pub alpha_cte: PropLaw,
    /// Surface thermal emissivity $\varepsilon(T) \in [0, 1]$ [-].
    pub emissivity: PropLaw,
    /// Optional latent-heat phase-change parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pcm: Option<PcmParams>,

    // ---- Electrical / Dielectric ----
    /// Electrical conductivity $\sigma(T)$ [S/m].
    pub sigma_el: PropLaw,
    /// Relative permittivity $\varepsilon_r(f, T)$ [-].
    pub eps_r: PropLaw,
    /// Dielectric loss tangent $\tan\delta(f, T)$ [-].
    pub tan_delta: PropLaw,

    // ---- Magnetic ----
    /// Low-field / recoil relative magnetic permeability $\mu_r$ [-].
    pub mu_r: PropLaw,
    /// Optional reference to a 1D $B(H)$ or 2D $B(H, T)$ [`TableAsset`] by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bh_table: Option<String>,
    /// Optional inline $B(H)$ curve points `[H [A/m], B [T]]` (used when `bh_table` is absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bh_inline: Option<Vec<[f64; 2]>>,
    /// Optional Curie temperature $T_C$ [K] for ferromagnetic-to-paramagnetic transition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curie_temp: Option<f64>,
    /// Optional permanent-magnet remanence $B_r(T)$ [T].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub br_remanence: Option<PropLaw>,
    /// Optional Steinmetz core-loss coefficients `[k_s, alpha, beta]` ($P_v = k_s f^\alpha B^\beta$ [W/m³]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steinmetz: Option<[f64; 3]>,

    // ---- Optical ----
    /// Optional scalar/tabulated refractive index $n(\lambda, T)$ [-].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_refractive: Option<PropLaw>,
    /// Optional 3-term Sellmeier coefficients `[B1, B2, B3, C1, C2, C3]` ($C_k$ in $\mu\text{m}^2$).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sellmeier: Option<[f64; 6]>,
    /// Optional thermo-optic coefficient $dn/dT$ [1/K] relative to $T_0 = 293.15\text{ K}$.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dn_dt: Option<f64>,
}

fn default_color() -> [u8; 4] {
    [160, 168, 178, 255]
}

fn default_appearance_color() -> [u8; 4] {
    [176, 186, 198, 255]
}

fn default_appearance_roughness() -> f32 {
    0.45
}

fn default_appearance_opacity() -> f32 {
    1.0
}

/// Visual appearance of a material in 3D CAD viewports and simulation animations.
///
/// Uses metallic-roughness PBR parameters:
/// * `color`: base sRGB RGBA color `[r, g, b, a]` in `0..=255`.
/// * `metallic`: conductor factor in `[0.0, 1.0]` (`0.0` = dielectric, `1.0` = bare metal).
/// * `roughness`: microfacet roughness in `[0.0, 1.0]` (`0.0` = mirror-smooth, `1.0` = matte diffuse).
/// * `opacity`: coverage opacity in `[0.0, 1.0]` (`1.0` = opaque, `< 1.0` = translucent, alpha blended).
///
/// Optical extensions (all optional in files; omitted when at their default, so files written before they
/// existed read and write unchanged):
/// * `transmission`: fraction of light that passes through a clear dielectric volume/surface instead of being
///   diffusely reflected, `0` = none, `1` = clear glass or water (glTF `KHR_materials_transmission`, USD
///   `UsdPreviewSurface` opacity 1 + `opacityThreshold` 0). A transmissive material is rendered by refraction, so
///   exporters ignore `opacity` / color alpha for it (they would dim the object twice).
/// * `ior`: index of refraction $n$ of the dielectric (glTF `KHR_materials_ior`, default 1.5).
/// * `emissive`, `emissive_strength`: emitted sRGB color and a scalar multiplier (glTF
///   `KHR_materials_emissive_strength`; `1.0` = the color as is).
/// * `maps`, `uv_mode`, `uv_scale`: texture maps and how a mesh without texture coordinates gets them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialAppearance {
    #[serde(default = "default_appearance_color")]
    pub color: [u8; 4],
    #[serde(default)]
    pub metallic: f32,
    #[serde(default = "default_appearance_roughness")]
    pub roughness: f32,
    #[serde(default = "default_appearance_opacity")]
    pub opacity: f32,
    /// Transmission in `[0, 1]` (`1` = clear dielectric).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub transmission: f32,
    /// Index of refraction (`1.5` unless given).
    #[serde(default = "default_ior", skip_serializing_if = "is_default_ior")]
    pub ior: f32,
    /// Emissive color (sRGB); black = not emissive.
    #[serde(default, skip_serializing_if = "is_black")]
    pub emissive: [u8; 3],
    /// Multiplier of `emissive` (`1.0` = as is).
    #[serde(default = "default_one", skip_serializing_if = "is_one_f32")]
    pub emissive_strength: f32,
    /// Texture maps (paths, see [`resolve_texture`]).
    #[serde(default, skip_serializing_if = "TextureMaps::is_empty")]
    pub maps: TextureMaps,
    /// How a mesh without UVs gets texture coordinates.
    #[serde(default, skip_serializing_if = "is_uv_auto")]
    pub uv_mode: UvMode,
    /// Edge length of one texture tile for generated (triplanar) coordinates [m].
    #[serde(default = "default_uv_scale", skip_serializing_if = "is_default_uv_scale")]
    pub uv_scale: f32,
}

/// Texture maps of a [`MaterialAppearance`]: file paths (absolute, or relative to the model / material file; resolved with
/// [`resolve_texture`]). Formats: PNG and JPEG are embedded as they are, other formats are re-encoded to PNG by exporters.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TextureMaps {
    /// sRGB base color (RGB), alpha multiplies the opacity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_color: Option<String>,
    /// Tangent-space normal map (linear RGB).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal: Option<String>,
    /// glTF packing: G = roughness, B = metallic (linear); multiplies the scalar factors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness_metallic: Option<String>,
    /// Opacity (alpha) map: red channel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<String>,
}

impl TextureMaps {
    /// True when no map is set.
    pub fn is_empty(&self) -> bool {
        self.base_color.is_none() && self.normal.is_none() && self.roughness_metallic.is_none() && self.opacity.is_none()
    }
}

/// Source of texture coordinates for meshes without UVs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum UvMode {
    /// Use the UVs of the mesh when it has them, else triplanar projection.
    #[default]
    Auto,
    /// Always project from the position (box mapping along the dominant normal axis, tile size `uv_scale`).
    Triplanar,
    /// Use the UVs of the mesh only (no texture where it has none).
    Uv,
}

const DEFAULT_IOR: f32 = 1.5;
const DEFAULT_UV_SCALE: f32 = 0.1;

fn default_ior() -> f32 {
    DEFAULT_IOR
}
fn default_one() -> f32 {
    1.0
}
fn default_uv_scale() -> f32 {
    DEFAULT_UV_SCALE
}
fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}
fn is_one_f32(v: &f32) -> bool {
    *v == 1.0
}
fn is_default_ior(v: &f32) -> bool {
    *v == DEFAULT_IOR
}
fn is_default_uv_scale(v: &f32) -> bool {
    *v == DEFAULT_UV_SCALE
}
fn is_black(c: &[u8; 3]) -> bool {
    *c == [0, 0, 0]
}
fn is_uv_auto(m: &UvMode) -> bool {
    *m == UvMode::Auto
}

impl Default for MaterialAppearance {
    fn default() -> Self {
        Self {
            color: default_appearance_color(),
            metallic: 0.3,
            roughness: default_appearance_roughness(),
            opacity: default_appearance_opacity(),
            transmission: 0.0,
            ior: DEFAULT_IOR,
            emissive: [0, 0, 0],
            emissive_strength: 1.0,
            maps: TextureMaps::default(),
            uv_mode: UvMode::Auto,
            uv_scale: DEFAULT_UV_SCALE,
        }
    }
}

/// Resolves a texture path of a [`TextureMaps`]: `path` itself when it is absolute and the file exists, else `path` relative
/// to `base_dir` (the folder of the model or material file) when that file exists, else `None`.
pub fn resolve_texture(path: &str, base_dir: Option<&std::path::Path>) -> Option<std::path::PathBuf> {
    let p = std::path::Path::new(path.trim());
    if p.as_os_str().is_empty() {
        return None;
    }
    if p.is_absolute() {
        return p.is_file().then(|| p.to_path_buf());
    }
    let q = base_dir?.join(p);
    q.is_file().then_some(q)
}

/// As [`resolve_texture`], but the file must lie inside `base_dir` after symbolic links and `..` are resolved (`None` when there
/// is no `base_dir`). For models whose texture paths come from outside the user's own files (tool calls), where a path must not
/// embed an arbitrary readable image into an export.
pub fn resolve_texture_within(path: &str, base_dir: Option<&std::path::Path>) -> Option<std::path::PathBuf> {
    let base = base_dir?.canonicalize().ok()?;
    let p = std::path::Path::new(path.trim());
    if p.as_os_str().is_empty() {
        return None;
    }
    let joined = if p.is_absolute() { p.to_path_buf() } else { base.join(p) };
    let file = joined.canonicalize().ok()?;
    (file.starts_with(&base) && file.is_file()).then_some(file)
}

/// Returns a physically plausible default visual appearance for a material ID and category.
pub fn default_appearance_for(id: &str, category: MaterialCategory) -> MaterialAppearance {
    let k = id.trim().to_ascii_lowercase();
    let mk = |r: u8, g: u8, b: u8, metallic: f32, roughness: f32, opacity: f32| {
        let a = (opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
        MaterialAppearance {
            color: [r, g, b, a],
            metallic,
            roughness,
            opacity,
            ..Default::default()
        }
    };
    // a clear dielectric: refracts (transmission 1) with the index of refraction `ior`
    let clear = |mut a: MaterialAppearance, ior: f32| {
        a.transmission = 1.0;
        a.ior = ior;
        a
    };

    // Exact / keyword matches ordered from most specific to general.
    if k.contains("copper") || k == "cu_c11000" || k == "pcb_cu_ed" || k.starts_with("cu_") {
        return mk(214, 128, 86, 0.95, 0.24, 1.0);
    }
    if k.contains("brass") {
        return mk(212, 180, 92, 0.92, 0.26, 1.0);
    }
    if k.contains("bronze") {
        return mk(188, 138, 78, 0.90, 0.30, 1.0);
    }
    if k.contains("gold") || k == "au" {
        return mk(232, 194, 84, 0.96, 0.18, 1.0);
    }
    if k.contains("alumin") || k.starts_with("al_") || k == "al6061" || k == "al7075" {
        return mk(212, 218, 224, 0.90, 0.28, 1.0);
    }
    if k.contains("stainless") || k.contains("304") || k.contains("316") {
        return mk(188, 194, 200, 0.92, 0.24, 1.0);
    }
    if k.contains("silicon_steel") || k.contains("m19") {
        return mk(106, 114, 126, 0.80, 0.42, 1.0);
    }
    if k.contains("steel") || k.contains("iron") || k.contains("fe_") {
        return mk(132, 142, 154, 0.85, 0.36, 1.0);
    }
    if k.contains("titanium") || k.starts_with("ti_") || k == "ti64" {
        return mk(148, 144, 138, 0.86, 0.34, 1.0);
    }
    if k.contains("inconel") || k.contains("nickel") {
        return mk(164, 168, 174, 0.88, 0.32, 1.0);
    }
    if k.contains("nitinol") {
        return mk(174, 180, 188, 0.88, 0.28, 1.0);
    }
    if k.contains("solder") || k.contains("sac305") || k.contains("tin") {
        return mk(198, 202, 208, 0.90, 0.25, 1.0);
    }
    if k.contains("ndfeb") || k.contains("neodymium") {
        return mk(140, 146, 156, 0.90, 0.22, 1.0);
    }
    if k.contains("ferrite") {
        return mk(68, 70, 76, 0.15, 0.62, 1.0);
    }
    if k.contains("tim_") || k.contains("thermal_pad") {
        return mk(124, 156, 188, 0.0, 0.72, 1.0);
    }
    if k.contains("rubber") || k.contains("elastomer") || k.contains("silicone") || k.contains("epdm") || k.contains("viton") {
        return mk(54, 58, 64, 0.0, 0.82, 1.0);
    }
    // clear plastics (indices at 589 nm: PMMA 1.49, polycarbonate 1.585)
    if k.contains("pmma") || k.contains("acrylic") || k.contains("plexiglas") {
        return clear(mk(226, 238, 244, 0.0, 0.05, 0.40), 1.49);
    }
    if k.contains("polycarbonate") {
        return clear(mk(228, 236, 240, 0.0, 0.06, 0.40), 1.585);
    }
    // optical glasses (589 nm): fused silica 1.458, N-BK7 1.517, CaF2 1.434, crystal quartz 1.544, window glass 1.5
    if k.contains("fused_silica") {
        return clear(mk(202, 234, 246, 0.05, 0.02, 0.45), 1.458);
    }
    if k.contains("nbk7") || k.contains("bk7") {
        return clear(mk(202, 234, 246, 0.05, 0.02, 0.45), 1.517);
    }
    if k.contains("caf2") {
        return clear(mk(202, 234, 246, 0.05, 0.02, 0.45), 1.434);
    }
    if k.contains("quartz") {
        return clear(mk(202, 234, 246, 0.05, 0.02, 0.45), 1.544);
    }
    if k.contains("glass") || k.contains("optical") {
        return clear(mk(202, 234, 246, 0.05, 0.02, 0.45), 1.5);
    }
    if k.contains("peek") {
        return mk(196, 172, 134, 0.0, 0.42, 1.0);
    }
    if k.contains("ptfe") || k.contains("teflon") {
        return mk(242, 244, 246, 0.0, 0.35, 1.0);
    }
    if k.contains("nylon") || k.contains("pa6") || k.contains("pa12") {
        return mk(234, 230, 218, 0.0, 0.46, 1.0);
    }
    if k.contains("abs") {
        return mk(226, 224, 218, 0.0, 0.45, 1.0);
    }
    if k.contains("pla") {
        return mk(220, 228, 222, 0.0, 0.48, 1.0);
    }
    if k.contains("fr4") {
        return mk(62, 136, 86, 0.05, 0.40, 1.0);
    }
    if k.contains("rogers") {
        return mk(208, 200, 184, 0.02, 0.48, 1.0);
    }
    if k.contains("sic") {
        return mk(84, 112, 114, 0.35, 0.16, 0.90);
    }
    if k.contains("silicon") {
        return mk(92, 102, 118, 0.72, 0.18, 1.0);
    }
    if k.contains("aln") || k.contains("ceramic") || k.contains("alumina") || k.contains("zirconia") {
        return mk(214, 216, 212, 0.0, 0.55, 1.0);
    }
    if k.contains("cfrp") || k.contains("carbon") {
        return mk(48, 52, 58, 0.25, 0.38, 1.0);
    }
    if k.contains("water") {
        return clear(mk(96, 178, 236, 0.0, 0.02, 0.50), 1.333);
    }
    if k.contains("eg_") || k.contains("pg_") || k.contains("glycol") || k.contains("coolant") {
        return clear(mk(82, 198, 178, 0.0, 0.05, 0.55), 1.38);
    }
    if k.contains("oil") || k.contains("pao") || k.contains("dielectric") {
        return clear(mk(218, 172, 76, 0.0, 0.08, 0.60), 1.47);
    }
    if k == "air" || k.contains("air_") || k.contains("_air") || k.contains("gas") {
        return clear(mk(214, 232, 246, 0.0, 0.15, 0.20), 1.0003);
    }
    if k.contains("paraffin") || k.contains("pcm") || k.contains("wax") {
        return mk(238, 232, 208, 0.0, 0.52, 0.85);
    }

    match category {
        MaterialCategory::StructuralAlloy => mk(168, 176, 186, 0.85, 0.34, 1.0),
        MaterialCategory::Polymer => mk(206, 208, 212, 0.0, 0.50, 1.0),
        MaterialCategory::PcbPackaging => mk(76, 142, 96, 0.08, 0.42, 1.0),
        MaterialCategory::OpticalGlass => clear(mk(202, 234, 246, 0.05, 0.02, 0.45), 1.5),
        MaterialCategory::CoolantFluid => clear(mk(102, 182, 234, 0.0, 0.05, 0.50), 1.35),
        MaterialCategory::PhaseChange => mk(234, 224, 198, 0.0, 0.50, 0.85),
        MaterialCategory::Magnetic => mk(112, 118, 130, 0.65, 0.35, 1.0),
        MaterialCategory::Semiconductor => mk(96, 106, 122, 0.65, 0.20, 1.0),
        MaterialCategory::Composite => mk(60, 64, 70, 0.20, 0.42, 1.0),
        MaterialCategory::Custom => MaterialAppearance::default(),
    }
}

/// Resolves the visual appearance for a material ID or name against `project_materials`,
/// falling back to the built-in material library and finally keyword-based [`default_appearance_for`].
pub fn resolve_appearance(project_materials: &[MaterialDef], mat_id: &str) -> MaterialAppearance {
    if let Some(m) = find_material(project_materials, mat_id) {
        return m.effective_appearance();
    }
    if let Some(m) = find_builtin_material(mat_id) {
        return m.effective_appearance();
    }
    default_appearance_for(mat_id, MaterialCategory::Custom)
}

/// The visual appearance of every component of `project` that names a material (its `material` field, or the text / choice
/// parameter `material`, `mat` or `material_id`), by `Component::id`, resolved with [`resolve_appearance`]. This is what the 3D
/// viewer and the exporters (glTF, USD) draw with.
pub fn component_appearances(project: &crate::model::Project) -> std::collections::HashMap<u32, MaterialAppearance> {
    let mut out = std::collections::HashMap::new();
    for c in &project.components {
        let mat_id = c.material.as_deref().filter(|s| !s.trim().is_empty()).or_else(|| {
            ["material", "mat", "material_id"].iter().find_map(|key| match c.params.get(*key) {
                Some(Value::Text(s) | Value::Choice(s)) if !s.trim().is_empty() => Some(s.as_str()),
                _ => None,
            })
        });
        if let Some(id) = mat_id {
            out.insert(c.id, resolve_appearance(&project.materials, id));
        }
    }
    out
}

/// All scalar material properties evaluated at a concrete [`MaterialState`].
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedProps {
    pub rho: f64,
    pub youngs: f64,
    pub poisson: f64,
    pub shear_modulus: f64,
    pub bulk_modulus: f64,
    pub yield_stress: Option<f64>,
    pub hardening_modulus: Option<f64>,
    pub orthotropic: Option<ResolvedOrthotropicMech>,
    pub k_th: f64,
    pub k_th_ortho: Option<[f64; 3]>,
    pub cp: f64,
    pub alpha_cte: f64,
    pub emissivity: f64,
    pub sigma_el: f64,
    pub eps_r: f64,
    pub eps_abs: f64,
    pub tan_delta: f64,
    pub mu_r: f64,
    pub br_remanence: Option<f64>,
    pub n_refractive: Option<f64>,
}

impl MaterialDef {
    /// Returns the explicit appearance override if set, otherwise the default appearance
    /// derived from this material's ID and category.
    pub fn effective_appearance(&self) -> MaterialAppearance {
        self.appearance
            .clone()
            .unwrap_or_else(|| default_appearance_for(&self.id, self.category))
    }

    /// Evaluates the optical refractive index $n(\lambda, T)$ at `wavelength_nm` [nm] and `t_k` [K].
    ///
    /// Uses the 3-term Sellmeier dispersion equation when `sellmeier` is populated, falling back to
    /// `n_refractive`, and applies `dn_dt * (t_k - 293.15)` when present.
    pub fn eval_refractive_index(
        &self,
        wavelength_nm: f64,
        t_k: f64,
        tables: &[TableAsset],
    ) -> Option<f64> {
        if !wavelength_nm.is_finite() || wavelength_nm <= 0.0 || !t_k.is_finite() {
            return None;
        }
        let dt = t_k - T_REF_K;
        if let Some([b1, b2, b3, c1, c2, c3]) = self.sellmeier {
            let lam_um = wavelength_nm * 1e-3;
            let l2 = lam_um * lam_um;
            let d1 = l2 - c1;
            let d2 = l2 - c2;
            let d3 = l2 - c3;
            if d1.abs() < 1e-18 || d2.abs() < 1e-18 || d3.abs() < 1e-18 {
                return None;
            }
            let n2 = 1.0 + (b1 * l2) / d1 + (b2 * l2) / d2 + (b3 * l2) / d3;
            if n2 <= 0.0 || !n2.is_finite() {
                return None;
            }
            return Some(n2.sqrt() + self.dn_dt.unwrap_or(0.0) * dt);
        }
        if let Some(law) = &self.n_refractive {
            let st = MaterialState {
                t: t_k,
                wavelength_nm,
                ..MaterialState::default()
            };
            let base = law.eval(&st, tables);
            if !base.is_finite() {
                return None;
            }
            // Apply linear dn/dT only when base law is constant (avoid double-counting T-tables)
            let shift = if matches!(law, PropLaw::Const(_)) {
                self.dn_dt.unwrap_or(0.0) * dt
            } else {
                0.0
            };
            return Some(base + shift);
        }
        None
    }

    /// Evaluates magnetic flux density $B(H, T)$ [T] including nonlinear $B(H)$ lookup (PCHIP) and
    /// smooth Curie transition $B(H, T) = \mu_0 H + (B(H, T_0) - \mu_0 H)\sqrt{\max(0, 1 - (T/T_C)^2)}$.
    pub fn eval_bh(&self, h_field: f64, t_k: f64, tables: &[TableAsset]) -> f64 {
        let sign = if h_field < 0.0 { -1.0 } else { 1.0 };
        let h_abs = h_field.abs();

        // 1. Project TableAsset (2D B(H,T) or 1D B(H))
        if let Some(tname) = &self.bh_table
            && let Some(tbl) = find_table(tables, tname)
        {
            if tbl.ndim() == 2
                && let Ok(b_val) = tbl.eval_2d(h_abs, t_k)
            {
                let b_mag = if let Some(tc) = self.curie_temp
                    && t_k >= tc
                {
                    MU0 * h_abs
                } else {
                    b_val
                };
                return sign * b_mag;
            } else if tbl.ndim() == 1
                && let Ok(b0) = tbl.eval_1d(h_abs)
            {
                return sign * self.apply_curie_bh(h_abs, b0, t_k);
            }
        }

        // 2. Inline B(H) PCHIP curve
        if let Some(pts) = &self.bh_inline
            && pts.len() >= 2
        {
            let xs: Vec<f64> = pts.iter().map(|p| p[0]).collect();
            let ys: Vec<f64> = pts.iter().map(|p| p[1]).collect();
            let b0 = if h_abs > *xs.last().unwrap_or(&0.0) {
                // Asymptotic vacuum-slope saturation above last tabulated H
                ys[ys.len() - 1] + MU0 * (h_abs - xs[xs.len() - 1])
            } else {
                eval_1d_slice(&xs, &ys, h_abs, TableInterp::MonotonicCubic, TableExtrap::Clamp)
                    .map(|(v, _)| v)
                    .unwrap_or(MU0 * h_abs)
            };
            return sign * self.apply_curie_bh(h_abs, b0, t_k);
        }

        // 3. Linear permeability fallback with Curie roll-off
        let mr = self.mu_r.eval(&MaterialState::at_temp_k(t_k), tables).max(1.0);
        let b0 = MU0 * mr * h_abs;
        sign * self.apply_curie_bh(h_abs, b0, t_k)
    }

    fn apply_curie_bh(&self, h_abs: f64, b0: f64, t_k: f64) -> f64 {
        match self.curie_temp {
            Some(tc) => {
                let s = curie_factor(t_k, tc);
                let mu0_h = MU0 * h_abs;
                let mag_b = (b0 - mu0_h).max(0.0);
                mu0_h + mag_b * s
            }
            None => b0,
        }
    }

    /// Evaluates Steinmetz volumetric core loss $P_v = k_s f^\alpha B_{\text{peak}}^\beta$ [W/m³].
    pub fn eval_steinmetz_loss(&self, freq_hz: f64, b_peak_t: f64) -> Option<f64> {
        let [ks, alpha, beta] = self.steinmetz?;
        if freq_hz <= 0.0 || b_peak_t <= 0.0 {
            return Some(0.0);
        }
        Some(ks * freq_hz.powf(alpha) * b_peak_t.powf(beta))
    }

    /// Evaluates effective specific heat capacity $c_{p,\text{eff}}(T)$ [J/(kg·K)], incorporating
    /// smooth latent-heat fusion energy when `pcm` is defined.
    pub fn eval_cp_eff(&self, state: &MaterialState, tables: &[TableAsset]) -> f64 {
        let cp_s = self.cp.eval(state, tables);
        match &self.pcm {
            Some(pcm) => pcm.cp_eff(state.t, cp_s),
            None => cp_s,
        }
    }

    /// Evaluates effective thermal conductivity $k_{\text{eff}}(T)$ [W/(m·K)], blending solid and
    /// liquid conductivity across the mushy zone when `pcm` is defined.
    pub fn eval_k_eff(&self, state: &MaterialState, tables: &[TableAsset]) -> f64 {
        let k_s = self.k_th.eval(state, tables);
        match &self.pcm {
            Some(pcm) => pcm.k_eff(state.t, k_s),
            None => k_s,
        }
    }

    /// Resolves all material properties at `state`.
    pub fn resolve(&self, state: &MaterialState, tables: &[TableAsset]) -> ResolvedProps {
        let rho = self.rho.eval(state, tables);
        let youngs = self.youngs.eval(state, tables);
        let poisson = self.poisson.eval(state, tables);
        let shear_modulus = if (1.0 + poisson).abs() > 1e-12 {
            youngs / (2.0 * (1.0 + poisson))
        } else {
            f64::NAN
        };
        let bulk_modulus = if (1.0 - 2.0 * poisson).abs() > 1e-12 {
            youngs / (3.0 * (1.0 - 2.0 * poisson))
        } else {
            f64::INFINITY
        };
        let yield_stress = self.yield_stress.as_ref().map(|l| l.eval(state, tables));
        let hardening_modulus = self.hardening_modulus.as_ref().map(|l| l.eval(state, tables));
        let orthotropic = self.orthotropic.as_ref().map(|o| ResolvedOrthotropicMech {
            e1: o.e1.eval(state, tables),
            e2: o.e2.eval(state, tables),
            e3: o.e3.eval(state, tables),
            g12: o.g12.eval(state, tables),
            g23: o.g23.eval(state, tables),
            g13: o.g13.eval(state, tables),
            nu12: o.nu12.eval(state, tables),
            nu23: o.nu23.eval(state, tables),
            nu13: o.nu13.eval(state, tables),
        });
        let k_th = self.eval_k_eff(state, tables);
        let k_th_ortho = self.k_th_ortho.as_ref().map(|arr| {
            [
                arr[0].eval(state, tables),
                arr[1].eval(state, tables),
                arr[2].eval(state, tables),
            ]
        });
        let cp = self.eval_cp_eff(state, tables);
        let alpha_cte = self.alpha_cte.eval(state, tables);
        let emissivity = self.emissivity.eval(state, tables);
        let sigma_el = self.sigma_el.eval(state, tables);
        let eps_r = self.eps_r.eval(state, tables);
        let eps_abs = EPS0 * eps_r;
        let tan_delta = self.tan_delta.eval(state, tables);
        let mu_r_base = self.mu_r.eval(state, tables);
        let mu_r = match self.curie_temp {
            Some(tc) => 1.0 + (mu_r_base - 1.0).max(0.0) * curie_factor(state.t, tc),
            None => mu_r_base,
        };
        let br_remanence = self.br_remanence.as_ref().map(|l| {
            let b0 = l.eval(state, tables);
            match self.curie_temp {
                Some(tc) => {
                    if state.t >= tc {
                        0.0
                    } else {
                        b0.max(0.0)
                    }
                }
                None => b0,
            }
        });
        let n_refractive = self.eval_refractive_index(state.wavelength_nm, state.t, tables);
        ResolvedProps {
            rho,
            youngs,
            poisson,
            shear_modulus,
            bulk_modulus,
            yield_stress,
            hardening_modulus,
            orthotropic,
            k_th,
            k_th_ortho,
            cp,
            alpha_cte,
            emissivity,
            sigma_el,
            eps_r,
            eps_abs,
            tan_delta,
            mu_r,
            br_remanence,
            n_refractive,
        }
    }

    /// Evaluates a single named property at `state` (backing `mat("name", "prop", T)` in expressions).
    pub fn eval_prop(
        &self,
        prop: &str,
        state: &MaterialState,
        tables: &[TableAsset],
    ) -> Result<f64, String> {
        let p = self.resolve(state, tables);
        let key = prop.trim().to_ascii_lowercase();
        let val = match key.as_str() {
            "rho" | "density" => p.rho,
            "e" | "youngs" | "youngs_modulus" | "young" => p.youngs,
            "nu" | "poisson" | "poisson_ratio" => p.poisson,
            "g" | "shear_modulus" => p.shear_modulus,
            "k_bulk" | "bulk_modulus" => p.bulk_modulus,
            "yield" | "yield_stress" | "sigma_y" => p
                .yield_stress
                .ok_or_else(|| format!("material '{}' has no yield_stress", self.id))?,
            "hardening" | "hardening_modulus" => p
                .hardening_modulus
                .ok_or_else(|| format!("material '{}' has no hardening_modulus", self.id))?,
            "k" | "k_th" | "thermal_conductivity" => p.k_th,
            "kx" | "k1" | "k_xy" => p.k_th_ortho.map(|k| k[0]).unwrap_or(p.k_th),
            "ky" | "k2" => p.k_th_ortho.map(|k| k[1]).unwrap_or(p.k_th),
            "kz" | "k3" => p.k_th_ortho.map(|k| k[2]).unwrap_or(p.k_th),
            "cp" | "specific_heat" => p.cp,
            "alpha" | "alpha_cte" | "cte" => p.alpha_cte,
            "emissivity" | "eps_th" => p.emissivity,
            "sigma" | "sigma_el" | "conductivity" => p.sigma_el,
            "resistivity" | "rho_el" => {
                if p.sigma_el > 0.0 {
                    1.0 / p.sigma_el
                } else {
                    f64::INFINITY
                }
            }
            "eps_r" | "permittivity_rel" | "dk" => p.eps_r,
            "eps" | "permittivity" => p.eps_abs,
            "tan_delta" | "df" | "loss_tangent" => p.tan_delta,
            "mu_r" | "permeability_rel" => p.mu_r,
            "b" | "bh" => self.eval_bh(state.h_field, state.t, tables),
            "br" | "br_remanence" | "remanence" => p
                .br_remanence
                .ok_or_else(|| format!("material '{}' has no remanence Br", self.id))?,
            "n" | "n_refractive" | "refractive_index" => p
                .n_refractive
                .ok_or_else(|| format!("material '{}' has no optical refractive index", self.id))?,
            "e1" | "ex" => p.orthotropic.map(|o| o.e1).unwrap_or(p.youngs),
            "e2" | "ey" => p.orthotropic.map(|o| o.e2).unwrap_or(p.youngs),
            "e3" | "ez" => p.orthotropic.map(|o| o.e3).unwrap_or(p.youngs),
            "g12" | "gxy" => p.orthotropic.map(|o| o.g12).unwrap_or(p.shear_modulus),
            "g23" | "gyz" => p.orthotropic.map(|o| o.g23).unwrap_or(p.shear_modulus),
            "g13" | "gxz" => p.orthotropic.map(|o| o.g13).unwrap_or(p.shear_modulus),
            "nu12" | "nuxy" => p.orthotropic.map(|o| o.nu12).unwrap_or(p.poisson),
            _ => {
                return Err(format!(
                    "unknown material property '{prop}' on material '{}'",
                    self.id
                ));
            }
        };
        if !val.is_finite() {
            return Err(format!(
                "property '{prop}' on material '{}' evaluated to non-finite value",
                self.id
            ));
        }
        Ok(val)
    }

    /// Returns the SI unit string for a canonical material property name (used by `expr` unit checks).
    pub fn prop_unit(prop: &str) -> &'static str {
        match prop.trim().to_ascii_lowercase().as_str() {
            "rho" | "density" => "kg/m³",
            "e" | "youngs" | "youngs_modulus" | "young" | "g" | "shear_modulus" | "k_bulk"
            | "bulk_modulus" | "yield" | "yield_stress" | "sigma_y" | "hardening"
            | "hardening_modulus" | "e1" | "ex" | "e2" | "ey" | "e3" | "ez" | "g12" | "gxy"
            | "g23" | "gyz" | "g13" | "gxz" => "Pa",
            "nu" | "poisson" | "poisson_ratio" | "nu12" | "nuxy" | "emissivity" | "eps_th"
            | "eps_r" | "permittivity_rel" | "dk" | "tan_delta" | "df" | "loss_tangent"
            | "mu_r" | "permeability_rel" | "n" | "n_refractive" | "refractive_index" => "-",
            "k" | "k_th" | "thermal_conductivity" | "kx" | "k1" | "k_xy" | "ky" | "k2" | "kz"
            | "k3" => "W/(m·K)",
            "cp" | "specific_heat" => "J/(kg·K)",
            "alpha" | "alpha_cte" | "cte" => "1/K",
            "sigma" | "sigma_el" | "conductivity" => "S/m",
            "resistivity" | "rho_el" => "Ω·m",
            "eps" | "permittivity" => "F/m",
            "b" | "bh" | "br" | "br_remanence" | "remanence" => "T",
            _ => "",
        }
    }
}

/// Maps the nonlinear constitutive data of a material onto the attributes of an `fe_solid` whose
/// `physics` is one of the multiphysics material models:
///
/// * `Elastoplastic J2`: `sy`, `h_iso`, `sigma_inf`, `voce_delta` (from a Johnson-Cook curve at the
///   state temperature, linear and Voce hardening fitted together, see
///   [`ConstitutiveParams::fit_j2_hardening`], else from `yield_stress` and
///   the `hardening_modulus` taken as the slope of yield stress over equivalent plastic strain),
///   `h_kin` = 0;
/// * `Hyperelastic Mooney-Rivlin`: `c10`, `c01`, `kappa` (Neo-Hookean and Ogden give their
///   initial-shear-modulus equivalent; a material without hyperelastic data is Neo-Hookean with
///   its shear and bulk modulus);
/// * `Hyperelastic Ogden`: `ogden_mu1..3`, `ogden_a1..3`, `kappa` (Mooney-Rivlin and Neo-Hookean
///   are exact special cases).
///
/// Attributes that cannot be derived keep their value.
fn apply_solid_constitutive(
    mat: &MaterialDef,
    p: &ResolvedProps,
    t_k: f64,
    physics: &str,
    params: &mut BTreeMap<String, Value>,
) {
    let mut set = |key: &str, val: f64| {
        if val.is_finite() {
            params.insert(key.to_string(), Value::Num(val));
        }
    };
    let cp = mat.constitutive.as_ref();
    // bulk modulus from E and nu when the constitutive data has none
    let k_iso = if p.bulk_modulus.is_finite() && p.bulk_modulus > 0.0 { Some(p.bulk_modulus) } else { None };
    if physics.starts_with("Elastoplastic J2") {
        if let Some((sy, h, sinf, delta)) = cp.and_then(|c| c.fit_j2_hardening(t_k)) {
            set("sy", sy);
            set("h_iso", h);
            set("sigma_inf", sinf);
            set("voce_delta", delta);
            set("h_kin", 0.0);
        } else if let Some(sy) = p.yield_stress.filter(|v| *v > 0.0) {
            set("sy", sy);
            set("h_iso", p.hardening_modulus.unwrap_or(0.0));
            set("sigma_inf", sy);
            set("voce_delta", 0.0);
            set("h_kin", 0.0);
        }
    } else if physics.starts_with("Hyperelastic Mooney-Rivlin") {
        let (c10, c01, k) = match cp.and_then(|c| c.mooney_rivlin_terms()) {
            Some(t) => t,
            None if p.shear_modulus.is_finite() && p.shear_modulus > 0.0 => (0.5 * p.shear_modulus, 0.0, k_iso.unwrap_or(f64::NAN)),
            None => return,
        };
        set("c10", c10);
        set("c01", c01);
        set("kappa", if k.is_finite() { k } else { k_iso.unwrap_or(f64::NAN) });
    } else if physics.starts_with("Hyperelastic Ogden") {
        let (terms, k) = match cp.and_then(|c| c.ogden_terms()) {
            Some(t) => t,
            None if p.shear_modulus.is_finite() && p.shear_modulus > 0.0 => ([[p.shear_modulus, 2.0], [0.0, 1.0], [0.0, 1.0]], k_iso.unwrap_or(f64::NAN)),
            None => return,
        };
        for (i, t) in terms.iter().enumerate() {
            set(&format!("ogden_mu{}", i + 1), t[0]);
            if t[0] != 0.0 {
                set(&format!("ogden_a{}", i + 1), t[1]);
            }
        }
        set("kappa", if k.is_finite() { k } else { k_iso.unwrap_or(f64::NAN) });
    }
}

/// Applies resolved material properties onto a component's parameter map (`body`, `fe_solid`,
/// `fe_shell`, `fe_line`, `peri_solid`, `dielectric_region`, `th_mass`, `th_conduction`,
/// `th_radiation`, `radiation_bc`, `mag_core`, `mag_pm`, `mag_magnet`, `mag_winding`).
pub fn apply_material_to_component_params(
    mat: &MaterialDef,
    state: &MaterialState,
    tables: &[TableAsset],
    kind: &str,
    params: &mut BTreeMap<String, Value>,
) {
    let p = mat.resolve(state, tables);
    let set_num = |map: &mut BTreeMap<String, Value>, key: &str, val: f64| {
        if val.is_finite() {
            map.insert(key.to_string(), Value::Num(val));
        }
    };

    match kind {
        "body" => {
            set_num(params, "density", p.rho);
            if p.youngs > 0.0 {
                set_num(params, "young", p.youngs);
            }
        }
        "peri_solid" => {
            set_num(params, "density", p.rho);
            set_num(params, "E", p.youngs);
            set_num(params, "nu", p.poisson);
            if p.youngs > 0.0 {
                set_num(params, "young", p.youngs);
            }
        }
        "fe_line" => {
            set_num(params, "E", p.youngs);
            set_num(params, "nu", p.poisson);
            set_num(params, "rho", p.rho);
        }
        "fe_shell" => {
            set_num(params, "rho", p.rho);
            if let Some(o) = p.orthotropic {
                params.insert("material".into(), Value::Choice("Orthotropic".into()));
                set_num(params, "Ex", o.e1);
                set_num(params, "Ey", o.e2);
                set_num(params, "nuxy", o.nu12);
                set_num(params, "Gxy", o.g12);
                set_num(params, "Gxz", o.g13);
                set_num(params, "Gyz", o.g23);
            } else {
                params.insert("material".into(), Value::Choice("Isotropic".into()));
                set_num(params, "E", p.youngs);
                set_num(params, "nu", p.poisson);
            }
        }
        "fe_solid" => {
            set_num(params, "E", p.youngs);
            set_num(params, "nu", p.poisson);
            set_num(params, "rho", p.rho);
            set_num(params, "k", p.k_th);
            set_num(params, "cp", p.cp);
            set_num(params, "alpha", p.alpha_cte);
            set_num(params, "eps", p.eps_abs);
            set_num(params, "sigma", p.sigma_el);
            if let Some(sy) = p.yield_stress {
                set_num(params, "yield", sy);
            }
            if let Some(hp) = p.hardening_modulus {
                set_num(params, "hardening_slope", hp);
            }
            let physics = match params.get("physics") {
                Some(Value::Choice(c)) => c.clone(),
                _ => String::new(),
            };
            apply_solid_constitutive(mat, &p, state.t, &physics, params);
        }
        "dielectric_region" => {
            set_num(params, "eps", p.eps_abs);
            set_num(params, "sigma", p.sigma_el);
        }
        "th_mass" => {
            set_num(params, "cp", p.cp);
        }
        "th_conduction" => {
            set_num(params, "k", p.k_th);
        }
        "th_radiation" | "radiation_bc" => {
            set_num(params, "emissivity", p.emissivity);
        }
        "mag_core" => {
            if let Some(tname) = &mat.bh_table
                && let Some(tbl) = find_table(tables, tname)
                && let Some(fn_spec) = tbl.to_fn_spec_1d()
            {
                params.insert("material".into(), Value::Choice("Custom".into()));
                params.insert("bh_curve".into(), Value::Func(fn_spec));
            } else if let Some(pts) = &mat.bh_inline
                && pts.len() >= 2
            {
                params.insert("material".into(), Value::Choice("Custom".into()));
                params.insert(
                    "bh_curve".into(),
                    Value::Func(FnSpec::Table { pts: pts.clone() }),
                );
            }
            if let Some([ks, alpha, beta]) = mat.steinmetz {
                set_num(params, "ks", ks);
                set_num(params, "alpha", alpha);
                set_num(params, "beta", beta);
            }
        }
        "mag_pm" | "mag_magnet" => {
            if let Some(br) = p.br_remanence {
                params.insert("grade".into(), Value::Choice("Custom".into()));
                set_num(params, "Br", br);
                set_num(params, "mu_rec", p.mu_r.max(1.0));
            }
        }
        "mag_winding" => {
            set_num(params, "sigma", p.sigma_el);
        }
        _ => {}
    }
}

// =================================================================================================
// Shell laminate layup (ply table of an `fe_shell`)
// =================================================================================================

/// Doubles per ply of the table [`layup_ply_table`] hands to `Sim::fe_shell_laminate_add`
/// (layout of `omp_fe_shell_laminate_add`: thickness, orthotropic flag, E, nu, Ex, Ey, nuxy, Gxy, Gxz, Gyz,
/// density, damping, angle, yield stress, hardening modulus).
pub const LAYUP_STRIDE: usize = 15;

/// Lamina of the built-in ply materials by name (case-insensitive; `-`, `/` and spaces equal `_`):
/// `carbon_epoxy` (AS4/3501-6), `e_glass_epoxy`, `nafems_r0031`; or `custom:E1:E2:G12:nu12:rho`
/// (transversely isotropic, $G_{13} = G_{12}$, $G_{23} = E_2 / (2 (1 + 0.4))$; strengths are nominal and
/// only the stiffness is meaningful).
pub fn ply_material_by_name(name: &str) -> Result<crate::comp::PlyMaterial, String> {
    use crate::comp::{PlasticityKind, PlyMaterial};
    let key: String = name.trim().to_lowercase().chars().map(|c| if matches!(c, '-' | '/' | ' ') { '_' } else { c }).collect();
    match key.as_str() {
        "carbon_epoxy" | "as4_3501_6" | "carbon" => Ok(PlyMaterial::carbon_epoxy_as4_3501_6()),
        "e_glass_epoxy" | "glass_epoxy" | "glass" => Ok(PlyMaterial::e_glass_epoxy()),
        "nafems_r0031" | "nafems" => Ok(PlyMaterial::nafems_r0031()),
        _ => {
            let Some(rest) = key.strip_prefix("custom:") else {
                return Err(format!("unknown ply material '{name}' (carbon_epoxy, e_glass_epoxy, nafems_r0031 or custom:E1:E2:G12:nu12:rho)"));
            };
            let v: Vec<f64> = rest.split(':').map(|t| t.trim().parse::<f64>()).collect::<Result<_, _>>().map_err(|_| format!("ply material '{name}': E1:E2:G12:nu12:rho must be numbers"))?;
            let [e1, e2, g12, nu12, rho] = v[..] else {
                return Err(format!("ply material '{name}': custom needs E1:E2:G12:nu12:rho (Pa, Pa, Pa, -, kg/m3)"));
            };
            let m = PlyMaterial {
                name: format!("custom {e1:.3e}/{e2:.3e}"),
                e1,
                e2,
                g12,
                g13: g12,
                g23: e2 / (2.0 * 1.4),
                nu12,
                rho,
                xt: 0.01 * e1,
                xc: 0.01 * e1,
                yt: 0.01 * e2,
                yc: 0.01 * e2,
                s12: 0.01 * g12,
                s23: None,
                yield_stress: None,
                hardening_modulus: None,
                plasticity_kind: PlasticityKind::None,
            };
            m.validate()?;
            Ok(m)
        }
    }
}

/// Applies the `yield=` / `h=` fields of a layup row to its ply material.
fn ply_plasticity(mat: &mut crate::comp::PlyMaterial, extra: &[&str], row: &str) -> Result<(), String> {
    for t in extra {
        let Some((k, v)) = t.split_once('=') else {
            return Err(format!("layup row '{row}': unexpected field '{t}' (yield=<Pa> or h=<Pa>)"));
        };
        let v: f64 = v.parse().map_err(|_| format!("layup row '{row}': '{t}' is not a number"))?;
        match k {
            "yield" => {
                mat.yield_stress = Some(v);
                mat.plasticity_kind = crate::comp::PlasticityKind::Reissner;
            }
            "h" => mat.hardening_modulus = Some(v),
            _ => return Err(format!("layup row '{row}': unknown field '{k}' (yield, h)")),
        }
    }
    Ok(())
}

/// Parses the `layup` attribute of an `fe_shell` into plies from the bottom ($z = -h/2$) upward.
///
/// Either one ply per line (or separated by `;`): `<material> <thickness> [unit] <angle in deg>`, with
/// the thickness in m or with the unit `mm` / `um`; or a stacking notation of [`crate::comp::parse_stackup_notation`]
/// followed by the material and the ply thickness: `[0/45/-45/90]s carbon_epoxy 0.125 mm`.
/// Fields are separated by blanks or commas. A row may end with `yield=<Pa>` and `h=<Pa>`: the yield
/// stress and hardening modulus of its material (elastoplastic ply, J2). An empty text gives no plies.
pub fn parse_layup(text: &str) -> Result<Vec<crate::comp::PlyLayer>, String> {
    use crate::comp::PlyLayer;
    let unit = |u: &str| match u {
        "mm" => Some(1e-3),
        "um" | "µm" => Some(1e-6),
        "m" => Some(1.0),
        _ => None,
    };
    let mut out = vec![];
    for (k, row) in text.split(['\n', ';']).map(str::trim).filter(|r| !r.is_empty() && !r.starts_with('#')).enumerate() {
        let tok: Vec<&str> = row.split(|c: char| c == ',' || c.is_whitespace()).filter(|t| !t.is_empty()).collect();
        let num = |t: &str, what: &str| t.parse::<f64>().map_err(|_| format!("layup row {} '{row}': {what} '{t}' is not a number", k + 1));
        if row.starts_with('[') {
            // "[0/90]s material thickness [unit]"
            if tok.len() < 3 {
                return Err(format!("layup row {} '{row}': expected '[notation] material thickness [unit]'", k + 1));
            }
            let mut mat = ply_material_by_name(tok[1])?;
            let mut t = num(tok[2], "thickness")?;
            let fu = tok.get(3).and_then(|u| unit(*u));
            t *= fu.unwrap_or(1.0);
            let first_extra = (if fu.is_some() { 4 } else { 3 }).min(tok.len());
            ply_plasticity(&mut mat, &tok[first_extra..], row)?;
            let lay = crate::comp::parse_stackup_notation(tok[0], t, &mat)?;
            out.extend(lay.effective_layers());
            continue;
        }
        if tok.len() < 3 {
            return Err(format!("layup row {} '{row}': expected '<material> <thickness> [unit] <angle>'", k + 1));
        }
        let mut mat = ply_material_by_name(tok[0])?;
        let mut t = num(tok[1], "thickness")?;
        let mut ai = 2;
        if let Some(f) = unit(tok[2]) {
            t *= f;
            ai = 3;
        }
        let angle = num(tok.get(ai).ok_or_else(|| format!("layup row {} '{row}': missing the ply angle", k + 1))?, "angle")?;
        if !(t > 0.0 && t.is_finite()) {
            return Err(format!("layup row {} '{row}': the ply thickness must be positive", k + 1));
        }
        ply_plasticity(&mut mat, &tok[(ai + 1).min(tok.len())..], row)?;
        out.push(PlyLayer { thickness: t, angle_deg: angle, material: mat });
    }
    Ok(out)
}

/// Total thickness of a ply list [m].
pub fn layup_thickness(plies: &[crate::comp::PlyLayer]) -> f64 {
    plies.iter().map(|l| l.thickness).sum()
}

/// The ply table of `plies` for `Sim::fe_shell_laminate_add` ([`LAYUP_STRIDE`] doubles per ply);
/// `damping` is the stiffness-proportional damping of every ply (Reissner / BST) or the ANCF
/// structural damping.
pub fn layup_ply_table(plies: &[crate::comp::PlyLayer], damping: f64) -> Vec<f64> {
    let mut v = Vec::with_capacity(plies.len() * LAYUP_STRIDE);
    for l in plies {
        let m = &l.material;
        v.extend_from_slice(&[l.thickness, 1.0, m.e1, m.nu12, m.e1, m.e2, m.nu12, m.g12, m.g13, m.g23, m.rho, damping, l.angle_deg, m.yield_stress.unwrap_or(0.0), m.hardening_modulus.unwrap_or(0.0)]);
    }
    v
}

// =================================================================================================
// 4. Curated Engineering Material Preset Library (30 Materials)
// =================================================================================================

fn pchip_t(pts: &[[f64; 2]]) -> PropLaw {
    PropLaw::Inline1D {
        pts: pts.to_vec(),
        interp: TableInterp::MonotonicCubic,
    }
}

/// Retention factor of the Young's modulus of structural steel at temperature `theta` [°C]
/// relative to its value at 20 °C, from the closed-form fit of Lie (1992),
/// *Structural Fire Protection*, ASCE Manual of Practice No. 78: valid for 20-1000 °C,
/// `E/E20 = 1 + θ / (2000 ln(θ/1100))` up to 600 °C and `690 (1 - θ/1000) / (θ - 53.5)` above.
fn steel_e_retention(theta: f64) -> f64 {
    let raw = |t: f64| if t <= 600.0 { 1.0 + t / (2000.0 * (t / 1100.0).ln()) } else { 690.0 * (1.0 - t / 1000.0) / (t - 53.5) };
    raw(theta) / raw(20.0)
}

/// Retention factor of the yield strength of structural steel at temperature `theta` [°C]
/// relative to 20 °C, from the closed-form fit of Lie (1992), ASCE Manual of Practice No. 78:
/// `σy/σy20 = 1 + θ / (900 ln(θ/1750))` up to 600 °C and `340 (1 - θ/1000) / (θ - 240)` above.
fn steel_fy_retention(theta: f64) -> f64 {
    let raw = |t: f64| if t <= 600.0 { 1.0 + t / (900.0 * (t / 1750.0).ln()) } else { 340.0 * (1.0 - t / 1000.0) / (t - 240.0) };
    raw(theta) / raw(20.0)
}

/// Temperature table `[T_K, v20 * ratio(θ)]` sampled from a retention-factor equation at
/// 20, 100, 200, ... 900 °C (the equations of [`steel_e_retention`] and [`steel_fy_retention`]
/// reach zero at 1000 °C, so the table stops at 900 °C).
fn steel_retention_table(v20: f64, ratio: fn(f64) -> f64) -> PropLaw {
    let mut pts: Vec<[f64; 2]> = vec![[293.15, v20]];
    for k in 1..=9 {
        let theta = 100.0 * k as f64;
        pts.push([theta + 273.15, v20 * ratio(theta)]);
    }
    pchip_t(&pts)
}

fn c(v: f64) -> PropLaw {
    PropLaw::Const(v)
}

fn normalize_mat_key(s: &str) -> String {
    s.chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .map(|ch| ch.to_ascii_lowercase())
        .collect()
}

/// Finds a material in `project_materials` first, then falls back to [`find_builtin_material`].
pub fn find_material(
    project_materials: &[MaterialDef],
    id_or_name: &str,
) -> Option<MaterialDef> {
    let q = id_or_name.trim();
    if q.is_empty() {
        return None;
    }
    if let Some(m) = project_materials
        .iter()
        .find(|m| m.id.eq_ignore_ascii_case(q) || m.name.eq_ignore_ascii_case(q))
    {
        return Some(m.clone());
    }
    let norm = normalize_mat_key(q);
    if let Some(m) = project_materials
        .iter()
        .find(|m| normalize_mat_key(&m.id) == norm || normalize_mat_key(&m.name) == norm)
    {
        return Some(m.clone());
    }
    find_builtin_material(q)
}

/// Looks up a material of the global library ([`library_materials`]) by `id` or `name` (case- and
/// punctuation-insensitive): a curated built-in preset, else a material of an installed material package.
/// A material of a package refers to tables of its package; [`import_library_tables`] and
/// [`adopt_library_material`] bring them into a project.
pub fn find_builtin_material(id_or_name: &str) -> Option<MaterialDef> {
    library_materials().find(id_or_name).map(|e| e.material.clone())
}

/// One material of the global library ([`library_materials`]).
#[derive(Clone, Debug)]
pub struct LibraryEntry {
    pub material: MaterialDef,
    /// `name@version` of the installed material package the material comes from; `None` for a built-in preset.
    pub package: Option<String>,
    /// The tables the material refers to, from the file of its package (empty for a built-in preset).
    pub tables: Vec<TableAsset>,
}

impl LibraryEntry {
    /// Browsing label: the material's name, followed by its package in brackets when it comes from one.
    pub fn label(&self) -> String {
        match &self.package {
            Some(p) => format!("{} [{p}]", self.material.name),
            None => self.material.name.clone(),
        }
    }
}

/// The global material library: the built-in presets, then the materials of the installed material packages.
#[derive(Clone, Debug, Default)]
pub struct LibraryMaterials {
    pub entries: Vec<LibraryEntry>,
}

impl LibraryMaterials {
    /// All materials, presets first.
    pub fn iter(&self) -> impl Iterator<Item = &MaterialDef> {
        self.entries.iter().map(|e| &e.material)
    }

    /// Copies of all materials, presets first.
    pub fn to_vec(&self) -> Vec<MaterialDef> {
        self.iter().cloned().collect()
    }

    /// The entry with this id or name (case- and punctuation-insensitive; an exact match wins over a normalized one).
    pub fn find(&self, id_or_name: &str) -> Option<&LibraryEntry> {
        let q = id_or_name.trim();
        if q.is_empty() {
            return None;
        }
        if let Some(e) = self
            .entries
            .iter()
            .find(|e| e.material.id.eq_ignore_ascii_case(q) || e.material.name.eq_ignore_ascii_case(q))
        {
            return Some(e);
        }
        let norm = normalize_mat_key(q);
        self.entries
            .iter()
            .find(|e| normalize_mat_key(&e.material.id) == norm || normalize_mat_key(&e.material.name) == norm)
    }

    /// The package (`name@version`) of the material with this id, `None` for a preset or an unknown id.
    pub fn package_of(&self, id: &str) -> Option<&str> {
        self.entries
            .iter()
            .find(|e| e.material.id.eq_ignore_ascii_case(id))
            .and_then(|e| e.package.as_deref())
    }

    /// All tables of the package materials (a table name is listed once, the first one wins).
    pub fn tables(&self) -> Vec<TableAsset> {
        let mut out: Vec<TableAsset> = Vec::new();
        for t in self.entries.iter().flat_map(|e| e.tables.iter()) {
            if find_table(&out, &t.name).is_none() {
                out.push(t.clone());
            }
        }
        out
    }
}

/// The built-in presets, built once.
fn builtin_presets() -> &'static [MaterialDef] {
    static PRESETS: OnceLock<Vec<MaterialDef>> = OnceLock::new();
    PRESETS.get_or_init(builtin_materials)
}

/// Prints a library clash to stderr once per process.
fn report_library_clash(msg: String) {
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&msg) {
        eprintln!("material library: {msg}");
        seen.push(msg);
    }
}

fn build_library() -> LibraryMaterials {
    let mut entries: Vec<LibraryEntry> = builtin_presets()
        .iter()
        .map(|m| LibraryEntry { material: m.clone(), package: None, tables: Vec::new() })
        .collect();
    let n_presets = entries.len();
    // oldest install first: a later package replaces an earlier one with the same id, a preset is never replaced
    for (tag, lib) in crate::pkg::installed_material_packages() {
        for m in lib.materials {
            let tables: Vec<TableAsset> = m
                .referenced_tables()
                .iter()
                .filter_map(|n| find_table(&lib.tables, n).cloned())
                .collect();
            let entry = LibraryEntry { material: m, package: Some(tag.clone()), tables };
            match entries.iter().position(|e| e.material.id.eq_ignore_ascii_case(&entry.material.id)) {
                Some(i) if i < n_presets => report_library_clash(format!(
                    "material '{}' of package {tag} is ignored: a built-in material has that id",
                    entry.material.id
                )),
                Some(i) => {
                    report_library_clash(format!(
                        "material '{}' of package {tag} replaces the one of {} (the newest install wins)",
                        entry.material.id,
                        entries[i].package.as_deref().unwrap_or("?")
                    ));
                    entries[i] = entry;
                }
                None => entries.push(entry),
            }
        }
    }
    LibraryMaterials { entries }
}

/// The global material library everywhere the built-in presets are offered: the presets of
/// [`builtin_materials`], then the materials of the installed material packages
/// ([`crate::pkg::installed_material_packages`]), each with its package tag and the tables it refers to.
///
/// A preset id is never replaced; between packages the newest install wins. Both clashes are reported once
/// to stderr. The result is cached and rebuilt when a package is installed or removed
/// ([`crate::pkg::installed_state`]).
pub fn library_materials() -> Arc<LibraryMaterials> {
    type Key = (u64, PathBuf, Option<SystemTime>, u64);
    static CACHE: Mutex<Option<(Key, Arc<LibraryMaterials>)>> = Mutex::new(None);
    let key = crate::pkg::installed_state();
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((k, lib)) = cache.as_ref()
        && *k == key
    {
        return Arc::clone(lib);
    }
    let lib = Arc::new(build_library());
    *cache = Some((key, Arc::clone(&lib)));
    lib
}

/// Copies the tables that the library material `m` refers to into `tables`, matched by name; a table the project
/// already has is kept (like [`merge_library`] without overwrite). Returns the number of tables added. A built-in
/// preset or a material that is not in the library adds nothing.
pub fn import_library_tables(m: &MaterialDef, tables: &mut Vec<TableAsset>) -> usize {
    let lib = library_materials();
    let Some(entry) = lib.entries.iter().find(|e| e.material.id.eq_ignore_ascii_case(&m.id)) else {
        return 0;
    };
    let mut added = 0;
    for name in m.referenced_tables() {
        if find_table(tables, &name).is_none()
            && let Some(t) = find_table(&entry.tables, &name)
        {
            tables.push(t.clone());
            added += 1;
        }
    }
    added
}

/// Adds the material `m` (found in the library) to a project when it is not there yet, together with the tables
/// it refers to ([`import_library_tables`]). Returns true when the material was added; a material the project has
/// under that id is left as it is.
pub fn adopt_library_material(materials: &mut Vec<MaterialDef>, tables: &mut Vec<TableAsset>, m: &MaterialDef) -> bool {
    if materials.iter().any(|x| x.id.eq_ignore_ascii_case(&m.id)) {
        return false;
    }
    import_library_tables(m, tables);
    materials.push(m.clone());
    true
}

/// For a material picked by `id_or_name` in a browsing list: when it comes from an installed package and the
/// project does not have it, adds it with its tables ([`adopt_library_material`]). Built-in presets are resolved
/// from the library by id and are not copied. Returns true when the project changed.
pub fn adopt_package_material(materials: &mut Vec<MaterialDef>, tables: &mut Vec<TableAsset>, id_or_name: &str) -> bool {
    let lib = library_materials();
    match lib.find(id_or_name) {
        Some(e) if e.package.is_some() => adopt_library_material(materials, tables, &e.material),
        _ => false,
    }
}

/// Curated library of 30 engineering materials with temperature- and physics-accurate
/// multiphysics properties across structural alloys, polymers, PCB/packaging, optical glasses,
/// coolants, phase-change materials, magnetics, semiconductors, and composites.
pub fn builtin_materials() -> Vec<MaterialDef> {
    use MaterialCategory::*;
    vec![
        // =========================================================================
        // Structural Alloys (7)
        // =========================================================================
        MaterialDef {
            id: "steel_s355".into(),
            name: "Structural Steel S355".into(),
            category: StructuralAlloy,
            description: "S355-class structural carbon steel (355 MPa yield) with temperature-dependent modulus and yield strength from the Lie (1992) fire-engineering equations and Johnson-Cook plasticity.".into(),
            color: [148, 156, 166, 255],
            appearance: None,
            rho: c(7850.0),
            youngs: steel_retention_table(210e9, steel_e_retention),
            poisson: c(0.30),
            yield_stress: Some(steel_retention_table(355e6, steel_fy_retention)),
            hardening_modulus: Some(c(1.5e9)),
            orthotropic: None,
            constitutive: Some(ConstitutiveParams::JohnsonCook {
                a: 355e6,
                b: 510e6,
                n: 0.26,
                c: 0.014,
                m: 1.03,
                t_ref: 293.15,
                t_melt: 1793.15,
                eps0_dot: 1.0,
            }),
            k_th: pchip_t(&[
                [293.15, 53.3],
                [473.15, 47.3],
                [673.15, 40.7],
                [873.15, 34.0],
                [1073.15, 27.3],
            ]),
            k_th_ortho: None,
            cp: pchip_t(&[
                [293.15, 440.0],
                [473.15, 530.0],
                [673.15, 606.0],
                [873.15, 760.0],
                [1073.15, 803.0],
            ]),
            alpha_cte: c(1.2e-5),
            emissivity: c(0.70),
            pcm: None,
            sigma_el: c(5.88e6),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(200.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: Some(1043.15),
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "steel_aisi304".into(),
            name: "Stainless Steel AISI 304".into(),
            category: StructuralAlloy,
            description: "Austenitic 18Cr-8Ni stainless steel (non-magnetic, corrosion-resistant, temperature-dependent E, k, cp).".into(),
            color: [188, 194, 200, 255],
            appearance: None,
            rho: c(8000.0),
            youngs: pchip_t(&[
                [293.15, 193e9],
                [473.15, 183e9],
                [673.15, 168e9],
                [873.15, 150e9],
                [1073.15, 128e9],
            ]),
            poisson: c(0.29),
            yield_stress: Some(pchip_t(&[
                [293.15, 215e6],
                [473.15, 165e6],
                [673.15, 140e6],
                [873.15, 122e6],
                [1073.15, 95e6],
            ])),
            hardening_modulus: Some(c(2.1e9)),
            orthotropic: None,
            constitutive: Some(ConstitutiveParams::JohnsonCook {
                a: 310e6,
                b: 1000e6,
                n: 0.65,
                c: 0.07,
                m: 1.0,
                t_ref: 293.15,
                t_melt: 1673.15,
                eps0_dot: 1.0,
            }),
            k_th: pchip_t(&[
                [293.15, 14.9],
                [473.15, 17.5],
                [673.15, 20.4],
                [873.15, 23.2],
                [1073.15, 25.9],
            ]),
            k_th_ortho: None,
            cp: pchip_t(&[
                [293.15, 500.0],
                [473.15, 530.0],
                [673.15, 560.0],
                [873.15, 590.0],
                [1073.15, 620.0],
            ]),
            alpha_cte: c(1.72e-5),
            emissivity: c(0.35),
            pcm: None,
            sigma_el: c(1.39e6),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(1.02),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "al_6061_t6".into(),
            name: "Aluminum 6061-T6".into(),
            category: StructuralAlloy,
            description: "Precipitation-hardened Al-Mg-Si structural alloy with temperature-dependent stiffness and Johnson-Cook flow stress.".into(),
            color: [204, 210, 218, 255],
            appearance: None,
            rho: c(2700.0),
            youngs: pchip_t(&[
                [293.15, 68.9e9],
                [373.15, 66.2e9],
                [473.15, 60.5e9],
                [573.15, 49.0e9],
                [673.15, 31.0e9],
            ]),
            poisson: c(0.33),
            yield_stress: Some(pchip_t(&[
                [293.15, 276e6],
                [373.15, 262e6],
                [473.15, 215e6],
                [533.15, 110e6],
                [644.15, 18e6],
            ])),
            hardening_modulus: Some(c(680e6)),
            orthotropic: None,
            constitutive: Some(ConstitutiveParams::JohnsonCook {
                a: 324e6,
                b: 114e6,
                n: 0.42,
                c: 0.002,
                m: 1.34,
                t_ref: 293.15,
                t_melt: 925.15,
                eps0_dot: 1.0,
            }),
            k_th: pchip_t(&[
                [293.15, 167.0],
                [373.15, 177.0],
                [473.15, 192.0],
                [573.15, 207.0],
            ]),
            k_th_ortho: None,
            cp: pchip_t(&[
                [293.15, 896.0],
                [373.15, 938.0],
                [473.15, 985.0],
                [573.15, 1030.0],
            ]),
            alpha_cte: c(2.36e-5),
            emissivity: c(0.15),
            pcm: None,
            sigma_el: c(2.50e7),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "ti_6al_4v".into(),
            name: "Titanium Ti-6Al-4V (Grade 5)".into(),
            category: StructuralAlloy,
            description: "Aerospace alpha-beta titanium alloy with high strength-to-weight ratio, low thermal conductivity, and Johnson-Cook parameters.".into(),
            color: [168, 166, 162, 255],
            appearance: None,
            rho: c(4430.0),
            youngs: pchip_t(&[
                [293.15, 113.8e9],
                [473.15, 104.0e9],
                [673.15, 91.0e9],
                [873.15, 75.0e9],
            ]),
            poisson: c(0.342),
            yield_stress: Some(pchip_t(&[
                [293.15, 880e6],
                [473.15, 710e6],
                [673.15, 580e6],
                [873.15, 380e6],
            ])),
            hardening_modulus: Some(c(1.25e9)),
            orthotropic: None,
            constitutive: Some(ConstitutiveParams::JohnsonCook {
                a: 862e6,
                b: 331e6,
                n: 0.34,
                c: 0.012,
                m: 0.80,
                t_ref: 293.15,
                t_melt: 1933.15,
                eps0_dot: 1.0,
            }),
            k_th: pchip_t(&[
                [293.15, 6.7],
                [473.15, 8.6],
                [673.15, 11.4],
                [873.15, 14.3],
            ]),
            k_th_ortho: None,
            cp: pchip_t(&[
                [293.15, 526.0],
                [473.15, 584.0],
                [673.15, 651.0],
                [873.15, 730.0],
            ]),
            alpha_cte: c(8.6e-6),
            emissivity: c(0.45),
            pcm: None,
            sigma_el: c(5.62e5),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(1.00005),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "cu_c11000".into(),
            name: "Copper C11000 (ETP)".into(),
            category: StructuralAlloy,
            description: "Electrolytic tough-pitch copper (100% IACS) with temperature-dependent electrical and thermal conductivity.".into(),
            color: [198, 118, 76, 255],
            appearance: None,
            rho: c(8940.0),
            youngs: pchip_t(&[
                [293.15, 117e9],
                [473.15, 110e9],
                [673.15, 98e9],
                [873.15, 82e9],
            ]),
            poisson: c(0.34),
            yield_stress: Some(c(70e6)),
            hardening_modulus: Some(c(900e6)),
            orthotropic: None,
            constitutive: Some(ConstitutiveParams::JohnsonCook {
                a: 90e6,
                b: 292e6,
                n: 0.31,
                c: 0.025,
                m: 1.09,
                t_ref: 293.15,
                t_melt: 1356.15,
                eps0_dot: 1.0,
            }),
            k_th: pchip_t(&[
                [293.15, 398.0],
                [373.15, 393.0],
                [573.15, 381.0],
                [773.15, 368.0],
            ]),
            k_th_ortho: None,
            cp: pchip_t(&[
                [293.15, 385.0],
                [473.15, 402.0],
                [673.15, 419.0],
                [873.15, 437.0],
            ]),
            alpha_cte: c(1.65e-5),
            emissivity: c(0.10),
            pcm: None,
            sigma_el: PropLaw::Expr {
                expr: "5.80e7 / (1 + 0.00393 * (T - 293.15))".into(),
                unit: String::new(),
            },
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(0.99999),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "inconel_718".into(),
            // Rounded, class-typical properties of precipitation-hardened Ni-Cr-Fe superalloys of the
            // 718 type (aged condition; handbook-level values for the alloy class, to be replaced by
            // the user's certified or measured data for design work).
            name: "Precipitation-hardened Ni-Cr superalloy (718-type)".into(),
            category: StructuralAlloy,
            description: "Precipitation-hardened Ni-Cr superalloy (718-type) retaining strength to 973 K for turbines, rockets, and high-temp fasteners. Rounded class-typical handbook values.".into(),
            color: [142, 146, 152, 255],
            appearance: None,
            rho: c(8190.0),
            youngs: pchip_t(&[
                [293.15, 200e9],
                [473.15, 190e9],
                [673.15, 179e9],
                [873.15, 167e9],
                [1073.15, 154e9],
            ]),
            poisson: c(0.29),
            yield_stress: Some(pchip_t(&[
                [293.15, 1035e6],
                [573.15, 960e6],
                [873.15, 895e6],
                [973.15, 760e6],
                [1073.15, 490e6],
            ])),
            hardening_modulus: Some(c(2.4e9)),
            orthotropic: None,
            constitutive: Some(ConstitutiveParams::JohnsonCook {
                a: 1241e6,
                b: 622e6,
                n: 0.6522,
                c: 0.0134,
                m: 1.30,
                t_ref: 293.15,
                t_melt: 1570.15,
                eps0_dot: 1.0,
            }),
            k_th: pchip_t(&[
                [293.15, 11.4],
                [473.15, 14.2],
                [673.15, 17.3],
                [873.15, 20.2],
                [1073.15, 23.1],
            ]),
            k_th_ortho: None,
            cp: pchip_t(&[
                [293.15, 435.0],
                [573.15, 492.0],
                [873.15, 560.0],
                [1073.15, 620.0],
            ]),
            alpha_cte: c(1.30e-5),
            emissivity: c(0.65),
            pcm: None,
            sigma_el: c(8.0e5),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(1.001),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "brass_c360".into(),
            name: "Brass C36000 (Free-Cutting)".into(),
            category: StructuralAlloy,
            description: "Machinable Cu-35Zn-3Pb brass alloy for fittings, bushings, valves, and electrical connectors.".into(),
            color: [214, 184, 96, 255],
            appearance: None,
            rho: c(8500.0),
            youngs: c(97e9),
            poisson: c(0.31),
            yield_stress: Some(c(310e6)),
            hardening_modulus: Some(c(800e6)),
            orthotropic: None,
            constitutive: None,
            k_th: c(115.0),
            k_th_ortho: None,
            cp: c(380.0),
            alpha_cte: c(2.05e-5),
            emissivity: c(0.22),
            pcm: None,
            sigma_el: c(1.50e7),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },

        // =========================================================================
        // Polymers & Elastomers (4)
        // =========================================================================
        MaterialDef {
            id: "peek".into(),
            name: "PEEK (Unfilled)".into(),
            category: Polymer,
            description: "High-performance semi-crystalline thermoplastic (Tg = 143 °C, continuous use to 250 °C).".into(),
            color: [186, 168, 138, 255],
            appearance: None,
            rho: c(1320.0),
            youngs: pchip_t(&[
                [293.15, 3.6e9],
                [373.15, 3.3e9],
                [416.15, 2.4e9],
                [473.15, 0.55e9],
                [523.15, 0.35e9],
            ]),
            poisson: c(0.40),
            yield_stress: Some(c(100e6)),
            hardening_modulus: Some(c(150e6)),
            orthotropic: None,
            constitutive: None,
            k_th: c(0.25),
            k_th_ortho: None,
            cp: c(1340.0),
            alpha_cte: c(4.7e-5),
            emissivity: c(0.90),
            pcm: None,
            sigma_el: c(1.0e-14),
            eps_r: c(3.3),
            tan_delta: c(0.003),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "abs".into(),
            name: "ABS Thermoplastic".into(),
            category: Polymer,
            description: "Acrylonitrile butadiene styrene general-purpose engineering polymer (Tg ≈ 105 °C).".into(),
            color: [224, 224, 218, 255],
            appearance: None,
            rho: c(1050.0),
            youngs: c(2.3e9),
            poisson: c(0.35),
            yield_stress: Some(c(42e6)),
            hardening_modulus: Some(c(100e6)),
            orthotropic: None,
            constitutive: None,
            k_th: c(0.19),
            k_th_ortho: None,
            cp: c(1400.0),
            alpha_cte: c(7.4e-5),
            emissivity: c(0.92),
            pcm: None,
            sigma_el: c(1.0e-13),
            eps_r: c(2.9),
            tan_delta: c(0.008),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "nylon_66".into(),
            name: "Nylon 6/6 (PA66, Dry)".into(),
            category: Polymer,
            description: "Polyamide 6/6 structural thermoplastic for gears, bearings, housings, and clips.".into(),
            color: [232, 226, 210, 255],
            appearance: None,
            rho: c(1140.0),
            youngs: c(2.9e9),
            poisson: c(0.39),
            yield_stress: Some(c(75e6)),
            hardening_modulus: Some(c(120e6)),
            orthotropic: None,
            constitutive: None,
            k_th: c(0.25),
            k_th_ortho: None,
            cp: c(1700.0),
            alpha_cte: c(8.0e-5),
            emissivity: c(0.92),
            pcm: None,
            sigma_el: c(1.0e-12),
            eps_r: c(3.6),
            tan_delta: c(0.020),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "silicone_elastomer".into(),
            name: "Silicone Elastomer (Shore 50A)".into(),
            category: Polymer,
            description: "Hyperelastic polydimethylsiloxane elastomer (Mooney-Rivlin) for soft robotics, seals, and damping pads.".into(),
            color: [210, 96, 86, 255],
            appearance: None,
            rho: c(1150.0),
            youngs: c(2.4e6),
            poisson: c(0.49),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: Some(ConstitutiveParams::MooneyRivlin {
                c10: 0.32e6,
                c01: 0.08e6,
                d1: 2.5e-8,
            }),
            k_th: c(0.20),
            k_th_ortho: None,
            cp: c(1300.0),
            alpha_cte: c(2.5e-4),
            emissivity: c(0.90),
            pcm: None,
            sigma_el: c(1.0e-14),
            eps_r: c(3.1),
            tan_delta: c(0.002),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },

        // =========================================================================
        // PCB & Electronics Packaging (8)
        // =========================================================================
        MaterialDef {
            id: "fr4_tg170".into(),
            name: "FR-4 High-Tg (170 °C) PCB Laminate".into(),
            category: PcbPackaging,
            description: "Woven E-glass/epoxy PCB substrate with orthotropic conductivity (k_xy = 0.8, k_z = 0.3 W/(m·K)), ε_r = 4.2, tan δ = 0.018.".into(),
            color: [44, 118, 68, 255],
            appearance: None,
            rho: c(1850.0),
            youngs: c(22.0e9),
            poisson: c(0.14),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: Some(OrthotropicMech {
                e1: c(22.0e9),
                e2: c(20.0e9),
                e3: c(10.0e9),
                g12: c(4.5e9),
                g23: c(3.5e9),
                g13: c(3.5e9),
                nu12: c(0.14),
                nu23: c(0.38),
                nu13: c(0.38),
            }),
            constitutive: None,
            k_th: c(0.55),
            k_th_ortho: Some([c(0.8), c(0.8), c(0.3)]),
            cp: c(1100.0),
            alpha_cte: c(1.4e-5),
            emissivity: c(0.88),
            pcm: None,
            sigma_el: c(1.0e-13),
            eps_r: c(4.2),
            tan_delta: c(0.018),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "rogers_ro4350b".into(),
            // Generic class values (rounded) for a woven-glass hydrocarbon/ceramic-filled microwave laminate:
            // eps_r ~ 3.5, tan(delta) ~ 0.004 at 10 GHz (Pozar, Microwave Engineering, 4th ed., ch. 3
            // and Coombs, Printed Circuits Handbook, 6th ed., on low-loss laminates). Not copied from a datasheet.
            name: "High-Frequency Hydrocarbon/Ceramic PCB Laminate".into(),
            category: PcbPackaging,
            description: "Hydrocarbon ceramic-filled woven-glass high-frequency PCB laminate (class-typical ε_r = 3.5, tan δ = 0.004 at 10 GHz).".into(),
            color: [226, 222, 206, 255],
            appearance: None,
            rho: c(1850.0),
            youngs: c(17e9),
            poisson: c(0.19),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(0.7),
            k_th_ortho: Some([c(0.7), c(0.7), c(0.7)]),
            cp: c(900.0),
            alpha_cte: c(1.0e-5),
            emissivity: c(0.85),
            pcm: None,
            sigma_el: c(1.0e-14),
            eps_r: c(3.5),
            tan_delta: c(0.004),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "pcb_cu_ed".into(),
            name: "PCB Copper (Electrodeposited)".into(),
            category: PcbPackaging,
            description: "Electrodeposited PCB foil/trace copper with temperature-dependent resistivity (α_R = 0.00393/K).".into(),
            color: [208, 126, 78, 255],
            appearance: None,
            rho: c(8960.0),
            youngs: c(115e9),
            poisson: c(0.34),
            yield_stress: Some(c(200e6)),
            hardening_modulus: Some(c(1.0e9)),
            orthotropic: None,
            constitutive: None,
            k_th: c(385.0),
            k_th_ortho: None,
            cp: c(385.0),
            alpha_cte: c(1.68e-5),
            emissivity: c(0.15),
            pcm: None,
            sigma_el: PropLaw::Expr {
                expr: "5.80e7 / (1 + 0.00393 * (T - 293.15))".into(),
                unit: String::new(),
            },
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "solder_sac305".into(),
            name: "Solder SAC305 (Sn96.5Ag3.0Cu0.5)".into(),
            category: PcbPackaging,
            description: "Lead-free BGA/SMT solder alloy (solidus 217 °C) with temperature-dependent stiffness and yield stress.".into(),
            color: [176, 180, 186, 255],
            appearance: None,
            rho: c(7380.0),
            youngs: pchip_t(&[
                [233.15, 56.0e9],
                [293.15, 51.0e9],
                [348.15, 43.0e9],
                [398.15, 35.0e9],
                [448.15, 26.0e9],
            ]),
            poisson: c(0.36),
            yield_stress: Some(pchip_t(&[
                [233.15, 54e6],
                [293.15, 38e6],
                [348.15, 24e6],
                [398.15, 16e6],
                [448.15, 9e6],
            ])),
            hardening_modulus: Some(c(250e6)),
            orthotropic: None,
            constitutive: None,
            k_th: c(58.7),
            k_th_ortho: None,
            cp: c(232.0),
            alpha_cte: c(2.16e-5),
            emissivity: c(0.25),
            pcm: None,
            sigma_el: c(7.6e6),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "tim_silicone_5w".into(),
            name: "Thermal Interface Pad (Silicone 5 W/m·K)".into(),
            category: PcbPackaging,
            description: "Compliant ceramic-filled silicone gap filler / TIM pad with k = 5.0 W/(m·K).".into(),
            color: [110, 162, 198, 255],
            appearance: None,
            rho: c(3100.0),
            youngs: c(1.5e6),
            poisson: c(0.48),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(5.0),
            k_th_ortho: None,
            cp: c(1000.0),
            alpha_cte: c(1.8e-4),
            emissivity: c(0.90),
            pcm: None,
            sigma_el: c(1.0e-12),
            eps_r: c(5.5),
            tan_delta: c(0.010),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "aln_ceramic".into(),
            name: "Aluminum Nitride (AlN) Ceramic".into(),
            category: PcbPackaging,
            description: "High-conductivity electrically insulating power-module DBC substrate ceramic (k = 180 W/(m·K) at 293 K).".into(),
            color: [214, 212, 206, 255],
            appearance: None,
            rho: c(3260.0),
            youngs: c(330e9),
            poisson: c(0.24),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: pchip_t(&[
                [293.15, 180.0],
                [373.15, 145.0],
                [473.15, 110.0],
                [673.15, 72.0],
            ]),
            k_th_ortho: None,
            cp: c(740.0),
            alpha_cte: c(4.5e-6),
            emissivity: c(0.85),
            pcm: None,
            sigma_el: c(1.0e-12),
            eps_r: c(8.9),
            tan_delta: c(0.0005),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "silicon".into(),
            name: "Silicon (Single-Crystal Die)".into(),
            category: Semiconductor,
            description: "Monocrystalline silicon IC/chiplet die with temperature-dependent thermal conductivity k(T).".into(),
            color: [96, 104, 120, 255],
            appearance: None,
            rho: c(2329.0),
            youngs: c(165e9),
            poisson: c(0.22),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: pchip_t(&[
                [250.0, 191.0],
                [293.15, 148.0],
                [373.15, 105.0],
                [473.15, 80.0],
                [673.15, 51.0],
            ]),
            k_th_ortho: None,
            cp: pchip_t(&[
                [250.0, 650.0],
                [293.15, 712.0],
                [373.15, 765.0],
                [473.15, 815.0],
                [673.15, 868.0],
            ]),
            alpha_cte: c(2.6e-6),
            emissivity: c(0.65),
            pcm: None,
            sigma_el: c(1.0e-3),
            eps_r: c(11.7),
            tan_delta: c(0.001),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(3.48)),
            sellmeier: None,
            dn_dt: Some(1.86e-4),
        },
        MaterialDef {
            id: "sic_4h".into(),
            name: "Silicon Carbide (4H-SiC)".into(),
            category: Semiconductor,
            description: "Wide-bandgap 4H-SiC power semiconductor die with high thermal conductivity k(T) = 370 W/(m·K) at 293 K.".into(),
            color: [86, 114, 108, 255],
            appearance: None,
            rho: c(3210.0),
            youngs: c(450e9),
            poisson: c(0.19),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: pchip_t(&[
                [293.15, 370.0],
                [373.15, 270.0],
                [473.15, 195.0],
                [673.15, 120.0],
            ]),
            k_th_ortho: None,
            cp: pchip_t(&[
                [293.15, 690.0],
                [373.15, 820.0],
                [473.15, 930.0],
                [673.15, 1050.0],
            ]),
            alpha_cte: c(4.0e-6),
            emissivity: c(0.85),
            pcm: None,
            sigma_el: c(100.0),
            eps_r: c(9.7),
            tan_delta: c(0.001),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(2.65)),
            sellmeier: None,
            dn_dt: Some(4.0e-5),
        },

        // =========================================================================
        // Optical Glasses & Crystals (3)
        // =========================================================================
        MaterialDef {
            id: "nbk7".into(),
            // Sellmeier coefficients of borosilicate crown glass of the BK7 type as tabulated in the
            // open refractive-index database refractiveindex.info (CC0, Polyanskiy); handbook-level bulk
            // properties (Hecht, Optics, 5th ed.; Bass, Handbook of Optics).
            name: "Borosilicate Crown Glass (BK7-type)".into(),
            category: OpticalGlass,
            description: "Standard borosilicate crown glass (BK7-type) with 3-term Sellmeier dispersion (n_d = 1.5168 at 587.56 nm, coefficients from refractiveindex.info, CC0) and dn/dT.".into(),
            color: [188, 224, 240, 140],
            appearance: None,
            rho: c(2510.0),
            youngs: c(82.0e9),
            poisson: c(0.206),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(1.114),
            k_th_ortho: None,
            cp: c(858.0),
            alpha_cte: c(7.1e-6),
            emissivity: c(0.90),
            pcm: None,
            sigma_el: c(1.0e-13),
            eps_r: c(6.7),
            tan_delta: c(0.004),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(1.51680)),
            sellmeier: Some([
                1.03961212,
                0.231792344,
                1.01046945,
                0.00600069867,
                0.0200179144,
                103.560653,
            ]),
            dn_dt: Some(3.0e-6),
        },
        MaterialDef {
            id: "fused_silica".into(),
            name: "Fused Silica (UV-Grade SiO2)".into(),
            category: OpticalGlass,
            description: "Synthetic amorphous silica with ultra-low CTE (0.55 ppm/K) and exact Malitson (1965) Sellmeier dispersion (n_d = 1.45846).".into(),
            color: [212, 236, 248, 128],
            appearance: None,
            rho: c(2203.0),
            youngs: c(72.7e9),
            poisson: c(0.165),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(1.38),
            k_th_ortho: None,
            cp: c(740.0),
            alpha_cte: c(5.5e-7),
            emissivity: c(0.88),
            pcm: None,
            sigma_el: c(1.0e-16),
            eps_r: c(3.8),
            tan_delta: c(0.0001),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(1.45846)),
            sellmeier: Some([
                0.6961663,
                0.4079426,
                0.8974794,
                0.00467914826,
                0.0135120631,
                97.9340025,
            ]),
            dn_dt: Some(1.0e-5),
        },
        MaterialDef {
            id: "caf2".into(),
            name: "Calcium Fluoride (CaF2)".into(),
            category: OpticalGlass,
            description: "UV-to-IR low-dispersion crystal with Malitson (1963) Sellmeier (n_d = 1.43385) and negative dn/dT for optical athermalization.".into(),
            color: [218, 232, 250, 140],
            appearance: None,
            rho: c(3180.0),
            youngs: c(75.8e9),
            poisson: c(0.26),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(9.71),
            k_th_ortho: None,
            cp: c(854.0),
            alpha_cte: c(1.89e-5),
            emissivity: c(0.85),
            pcm: None,
            sigma_el: c(1.0e-14),
            eps_r: c(6.76),
            tan_delta: c(0.0002),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(1.43385)),
            sellmeier: Some([
                0.5675888,
                0.4710914,
                3.8484723,
                0.0025264300,
                0.0100783328,
                1200.55597,
            ]),
            dn_dt: Some(-1.06e-5),
        },

        // =========================================================================
        // Coolants & Phase-Change Materials (5)
        // =========================================================================
        MaterialDef {
            id: "water_liquid".into(),
            name: "Liquid Water (1 atm)".into(),
            category: CoolantFluid,
            description: "Pure liquid water (273-373 K) with temperature-dependent density, thermal conductivity, and specific heat.".into(),
            color: [66, 152, 224, 180],
            appearance: None,
            rho: pchip_t(&[
                [273.15, 999.84],
                [293.15, 998.21],
                [313.15, 992.22],
                [333.15, 983.20],
                [353.15, 971.80],
                [373.15, 958.37],
            ]),
            youngs: c(2.15e9),
            poisson: c(0.499),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: pchip_t(&[
                [273.15, 0.561],
                [293.15, 0.598],
                [313.15, 0.631],
                [333.15, 0.654],
                [353.15, 0.670],
                [373.15, 0.679],
            ]),
            k_th_ortho: None,
            cp: pchip_t(&[
                [273.15, 4217.0],
                [293.15, 4184.0],
                [313.15, 4179.0],
                [333.15, 4185.0],
                [353.15, 4196.0],
                [373.15, 4216.0],
            ]),
            alpha_cte: c(2.07e-4),
            emissivity: c(0.95),
            pcm: None,
            sigma_el: c(5.5e-6),
            eps_r: c(80.1),
            tan_delta: c(0.05),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(1.3330)),
            sellmeier: None,
            dn_dt: Some(-9.0e-5),
        },
        MaterialDef {
            id: "eg_50_50".into(),
            name: "50/50 Ethylene Glycol-Water".into(),
            category: CoolantFluid,
            description: "Automotive / EV battery 50 vol% ethylene glycol-water antifreeze coolant (-37 °C freeze point).".into(),
            color: [56, 186, 134, 190],
            appearance: None,
            rho: pchip_t(&[
                [253.15, 1094.0],
                [273.15, 1084.0],
                [293.15, 1072.0],
                [333.15, 1046.0],
                [373.15, 1015.0],
            ]),
            youngs: c(2.2e9),
            poisson: c(0.499),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: pchip_t(&[
                [253.15, 0.365],
                [293.15, 0.382],
                [333.15, 0.405],
                [373.15, 0.420],
            ]),
            k_th_ortho: None,
            cp: pchip_t(&[
                [253.15, 3100.0],
                [293.15, 3280.0],
                [333.15, 3470.0],
                [373.15, 3640.0],
            ]),
            alpha_cte: c(5.5e-4),
            emissivity: c(0.95),
            pcm: None,
            sigma_el: c(1.0e-4),
            eps_r: c(60.0),
            tan_delta: c(0.08),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(1.385)),
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "pg_30".into(),
            name: "30% Propylene Glycol-Water".into(),
            category: CoolantFluid,
            description: "30 vol% propylene glycol-water heat-transfer coolant for liquid cooling loops.".into(),
            color: [108, 178, 228, 190],
            appearance: None,
            rho: pchip_t(&[
                [273.15, 1034.0],
                [293.15, 1028.0],
                [313.15, 1018.0],
                [333.15, 1005.0],
                [353.15, 991.0],
            ]),
            youngs: c(2.1e9),
            poisson: c(0.499),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: pchip_t(&[
                [273.15, 0.425],
                [293.15, 0.440],
                [313.15, 0.460],
                [333.15, 0.478],
                [353.15, 0.490],
            ]),
            k_th_ortho: None,
            cp: pchip_t(&[
                [273.15, 3780.0],
                [293.15, 3850.0],
                [313.15, 3915.0],
                [333.15, 3970.0],
                [353.15, 4020.0],
            ]),
            alpha_cte: c(4.5e-4),
            emissivity: c(0.95),
            pcm: None,
            sigma_el: c(2.0e-5),
            eps_r: c(68.0),
            tan_delta: c(0.06),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(1.366)),
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "paraffin_rt42".into(),
            // Generic paraffin-wax PCM, rounded class values: T_m ~ 42 °C, L_f ~ 165 kJ/kg, c_p ~ 2 kJ/(kg K),
            // k ~ 0.2 W/(m K), rho_s ~ 880 / rho_l ~ 765 kg/m3 (Zalba et al., Appl. Therm. Eng. 23, 251, 2003;
            // Sharma et al., Renew. Sustain. Energy Rev. 13, 318, 2009; Yaws, Handbook of Thermodynamic Diagrams).
            name: "Paraffin PCM (~42 °C melt)".into(),
            category: PhaseChange,
            description: "Organic paraffin phase-change thermal storage wax (T_m = 315.15 K, ΔT = 4 K, L_f = 165 kJ/kg); generic class values.".into(),
            color: [240, 224, 172, 220],
            appearance: None,
            rho: pchip_t(&[
                [293.15, 880.0],
                [313.15, 870.0],
                [317.15, 765.0],
                [353.15, 750.0],
            ]),
            youngs: c(0.15e9),
            poisson: c(0.42),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(0.20),
            k_th_ortho: None,
            cp: c(2000.0),
            alpha_cte: c(1.5e-4),
            emissivity: c(0.90),
            pcm: Some(PcmParams {
                t_melt: 315.15,
                dt_mushy: 4.0,
                latent_heat: 165_000.0,
                k_liquid: 0.20,
                cp_liquid: 2000.0,
            }),
            sigma_el: c(1.0e-14),
            eps_r: c(2.2),
            tan_delta: c(0.0005),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "pao_dielectric".into(),
            name: "PAO Synthetic Dielectric Coolant".into(),
            category: CoolantFluid,
            description: "Polyalphaolefin single-phase dielectric immersion fluid for AI servers, power electronics, and e-motor oil cooling.".into(),
            color: [232, 206, 128, 175],
            appearance: None,
            rho: pchip_t(&[
                [273.15, 824.0],
                [293.15, 810.0],
                [333.15, 784.0],
                [373.15, 758.0],
            ]),
            youngs: c(1.4e9),
            poisson: c(0.499),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: pchip_t(&[
                [273.15, 0.149],
                [293.15, 0.145],
                [333.15, 0.139],
                [373.15, 0.133],
            ]),
            k_th_ortho: None,
            cp: pchip_t(&[
                [273.15, 2070.0],
                [293.15, 2150.0],
                [333.15, 2310.0],
                [373.15, 2470.0],
            ]),
            alpha_cte: c(7.8e-4),
            emissivity: c(0.90),
            pcm: None,
            sigma_el: c(1.0e-12),
            eps_r: c(2.1),
            tan_delta: c(0.0002),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(1.456)),
            sellmeier: None,
            dn_dt: None,
        },

        // =========================================================================
        // Magnetics (3)
        // =========================================================================
        MaterialDef {
            id: "m19_silicon_steel".into(),
            // Class-typical non-oriented electrical steel, 0.35 mm (29-gauge, M19-class) lamination:
            // B-H from the analytic class curve of `mag::materials` (no manufacturer table), Curie
            // point of 3% Si-Fe (Bozorth, Ferromagnetism, 1951; Coey, Magnetism and Magnetic
            // Materials, 2010), Steinmetz constants of the order given by Bertotti (1998).
            // mu_r = 4000 is the typical low-field relative permeability of the class; the B-H curve below is the
            // analytic class curve, which starts at the typical maximum permeability (about 6000) without the
            // low-field rise of real steel.
            name: "Non-Oriented Electrical Steel (0.35 mm)".into(),
            category: Magnetic,
            description: "Non-oriented 3% Si electrical lamination steel (M19-class, 0.35 mm) with class-typical nonlinear B-H curve, Steinmetz core loss, and Curie transition at 1013 K.".into(),
            color: [118, 126, 138, 255],
            appearance: None,
            rho: c(7650.0),
            youngs: c(185e9),
            poisson: c(0.30),
            yield_stress: Some(c(350e6)),
            hardening_modulus: Some(c(1.2e9)),
            orthotropic: None,
            constitutive: None,
            k_th: c(28.0),
            k_th_ortho: Some([c(28.0), c(28.0), c(2.5)]),
            cp: c(460.0),
            alpha_cte: c(1.2e-5),
            emissivity: c(0.55),
            pcm: None,
            sigma_el: c(2.0e6),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(4000.0),
            bh_table: None,
            bh_inline: Some(crate::mag::materials::BhCurve::preset("Non-oriented electrical steel (M19-class)").points()),
            curie_temp: Some(1013.15),
            br_remanence: None,
            steinmetz: Some([12.0, 1.60, 2.00]),
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "ndfeb_n42sh".into(),
            // Class-typical sintered NdFeB (N42 energy-product class, high-temperature variant):
            // B_r ~ 1.3 T, alpha_Br ~ -0.12 %/K, T_C ~ 310 °C (Coey, Magnetism and Magnetic Materials,
            // 2010, ch. 12; Gutfleisch et al., Adv. Mater. 23, 821, 2011). Rounded, not a datasheet.
            name: "Sintered NdFeB Magnet (N42-class)".into(),
            category: Magnetic,
            description: "Sintered NdFeB magnet of the N42 grade class (B_r = 1.30 T at 25 °C, α_Br = -0.12%/K, T_C = 310 °C), e.g. for IPM traction motors; class-typical values.".into(),
            color: [98, 112, 134, 255],
            appearance: None,
            rho: c(7500.0),
            youngs: c(160e9),
            poisson: c(0.24),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(9.0),
            k_th_ortho: None,
            cp: c(440.0),
            alpha_cte: c(5.0e-6),
            emissivity: c(0.30),
            pcm: None,
            sigma_el: c(6.9e5),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(1.05),
            bh_table: None,
            bh_inline: None,
            curie_temp: Some(583.15),
            br_remanence: Some(PropLaw::Poly {
                coeffs: vec![1.30, -1.30 * 0.0012],
                t_ref: 298.15,
            }),
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "ferrite_n87".into(),
            // Class-typical MnZn power ferrite (25-500 kHz): B-H from the analytic class curve of
            // `mag::materials` (B_sat ~ 0.5 T at 25 °C), T_C ~ 210 °C, Steinmetz parameters of the
            // order reported in the open literature (Steinmetz 1892; Albach et al., PESC 1996). No manufacturer table.
            name: "MnZn Power Ferrite".into(),
            category: Magnetic,
            description: "MnZn soft ferrite for power transformers and inductors (25-500 kHz, class-typical nonlinear B-H, Steinmetz loss, T_C = 210 °C).".into(),
            color: [72, 74, 80, 255],
            appearance: None,
            rho: c(4850.0),
            youngs: c(150e9),
            poisson: c(0.25),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(4.0),
            k_th_ortho: None,
            cp: c(750.0),
            alpha_cte: c(1.0e-5),
            emissivity: c(0.85),
            pcm: None,
            sigma_el: c(0.1),
            eps_r: c(12.0),
            tan_delta: c(0.01),
            mu_r: c(2200.0),
            bh_table: None,
            bh_inline: Some(crate::mag::materials::BhCurve::preset("MnZn power ferrite").points()),
            curie_temp: Some(483.15),
            br_remanence: None,
            steinmetz: Some([9.5, 1.25, 2.35]),
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },

        // =========================================================================
        // Composites & Smart Alloys (2)
        // =========================================================================
        MaterialDef {
            id: "cfrp_t300_epoxy".into(),
            // Rounded class-typical ply constants of a unidirectional carbon/epoxy laminate with
            // standard-modulus fiber, ~60 % fiber volume (Daniel & Ishai, Engineering Mechanics of
            // Composite Materials, 2nd ed.; Jones, Mechanics of Composite Materials, 2nd ed.).
            name: "Carbon/Epoxy UD Laminate (standard-modulus fiber)".into(),
            category: Composite,
            description: "Unidirectional standard-modulus carbon-fiber/epoxy composite (E1 = 135 GPa, E2 = 10 GPa, G12 = 5 GPa, ν12 = 0.30, orthotropic thermal conductivity); class-typical values.".into(),
            color: [56, 58, 64, 255],
            appearance: None,
            rho: c(1580.0),
            youngs: c(135e9),
            poisson: c(0.30),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: Some(OrthotropicMech {
                e1: c(135.0e9),
                e2: c(10.0e9),
                e3: c(10.0e9),
                g12: c(5.0e9),
                g23: c(3.5e9),
                g13: c(5.0e9),
                nu12: c(0.30),
                nu23: c(0.40),
                nu13: c(0.30),
            }),
            constitutive: None,
            k_th: c(7.0),
            k_th_ortho: Some([c(7.0), c(0.7), c(0.7)]),
            cp: c(900.0),
            alpha_cte: c(5.0e-7),
            emissivity: c(0.88),
            pcm: None,
            sigma_el: c(2.0e4),
            eps_r: c(4.5),
            tan_delta: c(0.02),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "nitinol_superelastic".into(),
            name: "Nitinol (Superelastic NiTi)".into(),
            category: StructuralAlloy,
            description: "Biomedical / compliant-mechanism superelastic Ni-55.8wt%Ti shape-memory alloy (body-temp T0 = 37 °C).".into(),
            color: [164, 174, 184, 255],
            appearance: None,
            rho: c(6450.0),
            youngs: c(75.0e9),
            poisson: c(0.33),
            yield_stress: Some(c(400e6)),
            hardening_modulus: None,
            orthotropic: None,
            constitutive: Some(ConstitutiveParams::NitinolSuperelastic {
                e_a: 75.0e9,
                e_m: 35.0e9,
                sigma_ms: 400.0e6,
                sigma_mf: 480.0e6,
                sigma_as: 220.0e6,
                sigma_af: 150.0e6,
                eps_l: 0.06,
                c_m: 6.5e6,
                t0: 310.15,
            }),
            k_th: c(18.0),
            k_th_ortho: None,
            cp: c(837.0),
            alpha_cte: c(1.1e-5),
            emissivity: c(0.40),
            pcm: None,
            sigma_el: c(1.22e6),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(1.0002),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "natural_rubber_mr".into(),
            name: "Natural Rubber (Mooney-Rivlin)".into(),
            category: Polymer,
            description: "Vulcanised natural rubber, two-parameter Mooney-Rivlin with initial shear modulus 0.4 MPa (C10 + C01 = 0.2 MPa) and C01/C10 = 0.2, the range of the Rivlin and Saunders (1951) fits to the Treloar (1944) data; nearly incompressible (K = 200 MPa).".into(),
            color: [58, 52, 48, 255],
            appearance: None,
            rho: c(930.0),
            youngs: c(1.267e6),
            poisson: c(0.4995),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: Some(ConstitutiveParams::MooneyRivlin {
                c10: 0.1667e6,
                c01: 0.0333e6,
                d1: 1.0e-8,
            }),
            k_th: c(0.13),
            k_th_ortho: None,
            cp: c(1900.0),
            alpha_cte: c(2.2e-4),
            emissivity: c(0.90),
            pcm: None,
            sigma_el: c(1.0e-14),
            eps_r: c(2.5),
            tan_delta: c(0.01),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "natural_rubber_ogden".into(),
            name: "Natural Rubber (Ogden, Treloar)".into(),
            category: Polymer,
            description: "Vulcanised natural rubber, three-term Ogden fit to the Treloar (1944) uniaxial, equibiaxial and pure shear data with the coefficients of Ogden (1972, Proc. R. Soc. Lond. A 326): mu = 0.63, 0.0012, -0.01 MPa and alpha = 1.3, 5.0, -2.0 (initial shear modulus 0.42 MPa); nearly incompressible (K = 200 MPa).".into(),
            color: [74, 60, 54, 255],
            appearance: None,
            rho: c(930.0),
            youngs: c(1.267e6),
            poisson: c(0.4995),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: Some(ConstitutiveParams::Ogden {
                mu: [0.63e6, 1.2e3, -1.0e4],
                alpha: [1.3, 5.0, -2.0],
                k_bulk: 2.0e8,
            }),
            k_th: c(0.13),
            k_th_ortho: None,
            cp: c(1900.0),
            alpha_cte: c(2.2e-4),
            emissivity: c(0.90),
            pcm: None,
            sigma_el: c(1.0e-14),
            eps_r: c(2.5),
            tan_delta: c(0.01),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },

        // =========================================================================
        // Transparent Glazing, Industrial Kit Structural & Emissive Beacon Presets
        // =========================================================================
        MaterialDef {
            id: "polycarbonate".into(),
            name: "Polycarbonate (PC) Safety Glazing".into(),
            category: OpticalGlass,
            description: "Impact-resistant bisphenol-A polycarbonate glazing (n_d = 1.585, Callister & Rethwisch).".into(),
            color: [173, 214, 240, 82],
            appearance: Some(MaterialAppearance {
                color: [173, 214, 240, 82],
                metallic: 0.0,
                roughness: 0.06,
                opacity: 0.32,
                transmission: 0.88,
                ior: 1.585,
                ..Default::default()
            }),
            rho: c(1200.0),
            youngs: c(2.3e9),
            poisson: c(0.37),
            yield_stress: Some(c(62.0e6)),
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(0.20),
            k_th_ortho: None,
            cp: c(1200.0),
            alpha_cte: c(6.8e-5),
            emissivity: c(0.90),
            pcm: None,
            sigma_el: c(1.0e-15),
            eps_r: c(3.0),
            tan_delta: c(0.001),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(1.585)),
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "pmma_acrylic".into(),
            name: "PMMA Acrylic Sheet".into(),
            category: OpticalGlass,
            description: "Optical-grade poly(methyl methacrylate) acrylic (n_d = 1.490, Callister & Rethwisch).".into(),
            color: [226, 238, 244, 82],
            appearance: Some(MaterialAppearance {
                color: [226, 238, 244, 82],
                metallic: 0.0,
                roughness: 0.05,
                opacity: 0.32,
                transmission: 0.90,
                ior: 1.49,
                ..Default::default()
            }),
            rho: c(1180.0),
            youngs: c(3.1e9),
            poisson: c(0.37),
            yield_stress: Some(c(65.0e6)),
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(0.19),
            k_th_ortho: None,
            cp: c(1470.0),
            alpha_cte: c(7.0e-5),
            emissivity: c(0.92),
            pcm: None,
            sigma_el: c(1.0e-15),
            eps_r: c(3.2),
            tan_delta: c(0.02),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(1.49)),
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "soda_lime_glass".into(),
            name: "Soda-Lime Window Glass".into(),
            category: OpticalGlass,
            description: "Standard soda-lime silicate float glass (n_d = 1.52, E = 70 GPa, Incropera & DeWitt).".into(),
            color: [202, 234, 246, 77],
            appearance: Some(MaterialAppearance {
                color: [202, 234, 246, 77],
                metallic: 0.02,
                roughness: 0.03,
                opacity: 0.30,
                transmission: 0.92,
                ior: 1.52,
                ..Default::default()
            }),
            rho: c(2500.0),
            youngs: c(70.0e9),
            poisson: c(0.23),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(1.05),
            k_th_ortho: None,
            cp: c(840.0),
            alpha_cte: c(8.6e-6),
            emissivity: c(0.92),
            pcm: None,
            sigma_el: c(1.0e-12),
            eps_r: c(7.0),
            tan_delta: c(0.005),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(1.52)),
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "glass".into(),
            name: "Window Glass".into(),
            category: OpticalGlass,
            description: "General clear window glass (soda-lime silicate, n_d = 1.52).".into(),
            color: [202, 234, 246, 77],
            appearance: Some(MaterialAppearance {
                color: [202, 234, 246, 77],
                metallic: 0.02,
                roughness: 0.03,
                opacity: 0.30,
                transmission: 0.92,
                ior: 1.52,
                ..Default::default()
            }),
            rho: c(2500.0),
            youngs: c(70.0e9),
            poisson: c(0.23),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(1.05),
            k_th_ortho: None,
            cp: c(840.0),
            alpha_cte: c(8.6e-6),
            emissivity: c(0.92),
            pcm: None,
            sigma_el: c(1.0e-12),
            eps_r: c(7.0),
            tan_delta: c(0.005),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(1.52)),
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "safety_mesh".into(),
            name: "Safety Guard Wire Mesh".into(),
            category: StructuralAlloy,
            description: "Perforated industrial perimeter-guard steel wire mesh (effective bulk density 620 kg/m³, translucent visual screen).".into(),
            color: [219, 173, 31, 107],
            appearance: Some(MaterialAppearance {
                color: [219, 173, 31, 107],
                metallic: 0.25,
                roughness: 0.45,
                opacity: 0.42,
                transmission: 0.55,
                ior: 1.0,
                ..Default::default()
            }),
            rho: c(620.0),
            youngs: c(40.0e9),
            poisson: c(0.30),
            yield_stress: Some(c(250.0e6)),
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(15.0),
            k_th_ortho: None,
            cp: c(460.0),
            alpha_cte: c(1.2e-5),
            emissivity: c(0.65),
            pcm: None,
            sigma_el: c(1.0e6),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(10.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "cast_iron".into(),
            name: "Gray Cast Iron (EN-GJL-250)".into(),
            category: StructuralAlloy,
            description: "Machine-tool grade gray cast iron for damped bases, beds, and columns (E = 110 GPa, rho = 7200 kg/m³).".into(),
            color: [56, 61, 69, 255],
            appearance: Some(MaterialAppearance {
                color: [56, 61, 69, 255],
                metallic: 0.72,
                roughness: 0.52,
                opacity: 1.0,
                ..Default::default()
            }),
            rho: c(7200.0),
            youngs: c(110.0e9),
            poisson: c(0.26),
            yield_stress: Some(c(250.0e6)),
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(48.0),
            k_th_ortho: None,
            cp: c(460.0),
            alpha_cte: c(1.05e-5),
            emissivity: c(0.75),
            pcm: None,
            sigma_el: c(1.5e6),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(120.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "al_extrusion".into(),
            name: "Aluminum T-Slot Extrusion (6063-T5)".into(),
            category: StructuralAlloy,
            description: "Anodized hollow aluminum structural framing profile (effective bulk density 1150 kg/m³).".into(),
            color: [204, 209, 217, 255],
            appearance: Some(MaterialAppearance {
                color: [204, 209, 217, 255],
                metallic: 0.88,
                roughness: 0.30,
                opacity: 1.0,
                ..Default::default()
            }),
            rho: c(1150.0),
            youngs: c(69.0e9),
            poisson: c(0.33),
            yield_stress: Some(c(145.0e6)),
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(200.0),
            k_th_ortho: None,
            cp: c(900.0),
            alpha_cte: c(2.34e-5),
            emissivity: c(0.25),
            pcm: None,
            sigma_el: c(3.0e7),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "sheet_metal_enclosure".into(),
            name: "Powder-Coated Steel Enclosure".into(),
            category: StructuralAlloy,
            description: "Light-gray powder-coated folded steel cabinet paneling (effective bulk density 1180 kg/m³).".into(),
            color: [222, 227, 232, 255],
            appearance: Some(MaterialAppearance {
                color: [222, 227, 232, 255],
                metallic: 0.20,
                roughness: 0.42,
                opacity: 1.0,
                ..Default::default()
            }),
            rho: c(1180.0),
            youngs: c(200.0e9),
            poisson: c(0.30),
            yield_stress: Some(c(250.0e6)),
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(45.0),
            k_th_ortho: None,
            cp: c(470.0),
            alpha_cte: c(1.2e-5),
            emissivity: c(0.85),
            pcm: None,
            sigma_el: c(5.0e6),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(100.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "sheet_metal_guard".into(),
            name: "Powder-Coated Safety Guard Steel".into(),
            category: StructuralAlloy,
            description: "Industrial blue-slate powder-coated machine guard sheet metal (effective bulk density 950 kg/m³).".into(),
            color: [51, 87, 122, 255],
            appearance: Some(MaterialAppearance {
                color: [51, 87, 122, 255],
                metallic: 0.22,
                roughness: 0.40,
                opacity: 1.0,
                ..Default::default()
            }),
            rho: c(950.0),
            youngs: c(200.0e9),
            poisson: c(0.30),
            yield_stress: Some(c(250.0e6)),
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(45.0),
            k_th_ortho: None,
            cp: c(470.0),
            alpha_cte: c(1.2e-5),
            emissivity: c(0.85),
            pcm: None,
            sigma_el: c(5.0e6),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(100.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "motor_housing".into(),
            name: "Cast Industrial Motor Housing".into(),
            category: StructuralAlloy,
            description: "Dark charcoal painted cast motor/actuator housing (effective bulk density 4200 kg/m³).".into(),
            color: [46, 56, 71, 255],
            appearance: Some(MaterialAppearance {
                color: [46, 56, 71, 255],
                metallic: 0.55,
                roughness: 0.44,
                opacity: 1.0,
                ..Default::default()
            }),
            rho: c(4200.0),
            youngs: c(110.0e9),
            poisson: c(0.28),
            yield_stress: Some(c(220.0e6)),
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(45.0),
            k_th_ortho: None,
            cp: c(480.0),
            alpha_cte: c(1.2e-5),
            emissivity: c(0.82),
            pcm: None,
            sigma_el: c(2.0e6),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(50.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "electronics_bay".into(),
            name: "Anodized Electronics Housing".into(),
            category: PcbPackaging,
            description: "Packaged industrial PLC/drive/sensor electronics module housing (effective bulk density 1450 kg/m³).".into(),
            color: [71, 84, 97, 255],
            appearance: Some(MaterialAppearance {
                color: [71, 84, 97, 255],
                metallic: 0.35,
                roughness: 0.42,
                opacity: 1.0,
                ..Default::default()
            }),
            rho: c(1450.0),
            youngs: c(68.0e9),
            poisson: c(0.33),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(35.0),
            k_th_ortho: None,
            cp: c(850.0),
            alpha_cte: c(1.8e-5),
            emissivity: c(0.84),
            pcm: None,
            sigma_el: c(1.0e5),
            eps_r: c(3.5),
            tan_delta: c(0.01),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "granite".into(),
            name: "Metrology Surface-Plate Granite".into(),
            category: Custom,
            description: "Black diabase metrology granite for CMM surface plates (rho = 2950 kg/m³, E = 60 GPa).".into(),
            color: [41, 43, 48, 255],
            appearance: Some(MaterialAppearance {
                color: [41, 43, 48, 255],
                metallic: 0.0,
                roughness: 0.32,
                opacity: 1.0,
                ..Default::default()
            }),
            rho: c(2950.0),
            youngs: c(60.0e9),
            poisson: c(0.25),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(2.9),
            k_th_ortho: None,
            cp: c(790.0),
            alpha_cte: c(6.5e-6),
            emissivity: c(0.90),
            pcm: None,
            sigma_el: c(1.0e-12),
            eps_r: c(6.0),
            tan_delta: c(0.01),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "belt_pvc".into(),
            name: "PVC Conveyor Belting".into(),
            category: Polymer,
            description: "Matte industrial dark-green PVC conveyor belting (rho = 1150 kg/m³).".into(),
            color: [38, 82, 66, 255],
            appearance: Some(MaterialAppearance {
                color: [38, 82, 66, 255],
                metallic: 0.0,
                roughness: 0.72,
                opacity: 1.0,
                ..Default::default()
            }),
            rho: c(1150.0),
            youngs: c(1.2e9),
            poisson: c(0.42),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(0.18),
            k_th_ortho: None,
            cp: c(1050.0),
            alpha_cte: c(7.0e-5),
            emissivity: c(0.92),
            pcm: None,
            sigma_el: c(1.0e-13),
            eps_r: c(3.2),
            tan_delta: c(0.02),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "safety_yellow".into(),
            name: "Safety Yellow Powder Coat".into(),
            category: StructuralAlloy,
            description: "High-visibility safety yellow powder-coated structural aluminum/steel (ISO 3864).".into(),
            color: [240, 194, 26, 255],
            appearance: Some(MaterialAppearance {
                color: [240, 194, 26, 255],
                metallic: 0.12,
                roughness: 0.38,
                opacity: 1.0,
                ..Default::default()
            }),
            rho: c(2700.0),
            youngs: c(69.0e9),
            poisson: c(0.33),
            yield_stress: Some(c(240.0e6)),
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(160.0),
            k_th_ortho: None,
            cp: c(896.0),
            alpha_cte: c(2.3e-5),
            emissivity: c(0.85),
            pcm: None,
            sigma_el: c(2.5e7),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "safety_orange".into(),
            name: "Safety Orange Powder Coat".into(),
            category: StructuralAlloy,
            description: "High-visibility safety orange powder-coated industrial robot/guard finish.".into(),
            color: [235, 107, 31, 255],
            appearance: Some(MaterialAppearance {
                color: [235, 107, 31, 255],
                metallic: 0.12,
                roughness: 0.38,
                opacity: 1.0,
                ..Default::default()
            }),
            rho: c(2700.0),
            youngs: c(69.0e9),
            poisson: c(0.33),
            yield_stress: Some(c(240.0e6)),
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(160.0),
            k_th_ortho: None,
            cp: c(896.0),
            alpha_cte: c(2.3e-5),
            emissivity: c(0.85),
            pcm: None,
            sigma_el: c(2.5e7),
            eps_r: c(1.0),
            tan_delta: c(0.0),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "battery_cell_nmc".into(),
            name: "NMC Lithium-Ion Cell Pack".into(),
            category: Custom,
            description: "Prismatic aluminum-cased NMC lithium-ion battery module (homogenized bulk properties).".into(),
            color: [56, 122, 173, 255],
            appearance: Some(MaterialAppearance {
                color: [56, 122, 173, 255],
                metallic: 0.45,
                roughness: 0.34,
                opacity: 1.0,
                ..Default::default()
            }),
            rho: c(2150.0),
            youngs: c(15.0e9),
            poisson: c(0.30),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(18.0),
            k_th_ortho: None,
            cp: c(1050.0),
            alpha_cte: c(2.0e-5),
            emissivity: c(0.70),
            pcm: None,
            sigma_el: c(1.0e4),
            eps_r: c(4.0),
            tan_delta: c(0.01),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: None,
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "led_red".into(),
            name: "Andon LED Beacon (Red)".into(),
            category: OpticalGlass,
            description: "Translucent emissive polycarbonate red industrial status beacon lens.".into(),
            color: [235, 36, 36, 166],
            appearance: Some(MaterialAppearance {
                color: [235, 36, 36, 166],
                metallic: 0.0,
                roughness: 0.14,
                opacity: 0.65,
                transmission: 0.45,
                ior: 1.50,
                emissive: [235, 36, 36],
                emissive_strength: 1.8,
                ..Default::default()
            }),
            rho: c(1200.0),
            youngs: c(2.3e9),
            poisson: c(0.37),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(0.20),
            k_th_ortho: None,
            cp: c(1200.0),
            alpha_cte: c(6.8e-5),
            emissivity: c(0.90),
            pcm: None,
            sigma_el: c(1.0e-15),
            eps_r: c(3.0),
            tan_delta: c(0.001),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(1.50)),
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "led_amber".into(),
            name: "Andon LED Beacon (Amber)".into(),
            category: OpticalGlass,
            description: "Translucent emissive polycarbonate amber industrial status beacon lens.".into(),
            color: [245, 173, 26, 166],
            appearance: Some(MaterialAppearance {
                color: [245, 173, 26, 166],
                metallic: 0.0,
                roughness: 0.14,
                opacity: 0.65,
                transmission: 0.45,
                ior: 1.50,
                emissive: [245, 173, 26],
                emissive_strength: 1.8,
                ..Default::default()
            }),
            rho: c(1200.0),
            youngs: c(2.3e9),
            poisson: c(0.37),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(0.20),
            k_th_ortho: None,
            cp: c(1200.0),
            alpha_cte: c(6.8e-5),
            emissivity: c(0.90),
            pcm: None,
            sigma_el: c(1.0e-15),
            eps_r: c(3.0),
            tan_delta: c(0.001),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(1.50)),
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "led_green".into(),
            name: "Andon LED Beacon (Green)".into(),
            category: OpticalGlass,
            description: "Translucent emissive polycarbonate green industrial status beacon lens.".into(),
            color: [36, 209, 71, 166],
            appearance: Some(MaterialAppearance {
                color: [36, 209, 71, 166],
                metallic: 0.0,
                roughness: 0.14,
                opacity: 0.65,
                transmission: 0.45,
                ior: 1.50,
                emissive: [36, 209, 71],
                emissive_strength: 1.8,
                ..Default::default()
            }),
            rho: c(1200.0),
            youngs: c(2.3e9),
            poisson: c(0.37),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(0.20),
            k_th_ortho: None,
            cp: c(1200.0),
            alpha_cte: c(6.8e-5),
            emissivity: c(0.90),
            pcm: None,
            sigma_el: c(1.0e-15),
            eps_r: c(3.0),
            tan_delta: c(0.001),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(1.50)),
            sellmeier: None,
            dn_dt: None,
        },
        MaterialDef {
            id: "led_blue".into(),
            name: "Andon LED Beacon (Blue)".into(),
            category: OpticalGlass,
            description: "Translucent emissive polycarbonate blue industrial status beacon lens.".into(),
            color: [41, 122, 240, 166],
            appearance: Some(MaterialAppearance {
                color: [41, 122, 240, 166],
                metallic: 0.0,
                roughness: 0.14,
                opacity: 0.65,
                transmission: 0.45,
                ior: 1.50,
                emissive: [41, 122, 240],
                emissive_strength: 1.8,
                ..Default::default()
            }),
            rho: c(1200.0),
            youngs: c(2.3e9),
            poisson: c(0.37),
            yield_stress: None,
            hardening_modulus: None,
            orthotropic: None,
            constitutive: None,
            k_th: c(0.20),
            k_th_ortho: None,
            cp: c(1200.0),
            alpha_cte: c(6.8e-5),
            emissivity: c(0.90),
            pcm: None,
            sigma_el: c(1.0e-15),
            eps_r: c(3.0),
            tan_delta: c(0.001),
            mu_r: c(1.0),
            bh_table: None,
            bh_inline: None,
            curie_temp: None,
            br_remanence: None,
            steinmetz: None,
            n_refractive: Some(c(1.50)),
            sellmeier: None,
            dn_dt: None,
        },
    ]
}

// =================================================================================================
// Material classification, property listing and library import / export (materials editor)
// =================================================================================================

/// Physics domain a material has properties defined for (filter in the materials editor).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PhysicsDomain {
    Mechanical,
    Thermal,
    Electrical,
    Magnetic,
    Fluid,
    Acoustic,
    Optical,
}

impl PhysicsDomain {
    pub const ALL: [PhysicsDomain; 7] = [
        PhysicsDomain::Mechanical,
        PhysicsDomain::Thermal,
        PhysicsDomain::Electrical,
        PhysicsDomain::Magnetic,
        PhysicsDomain::Fluid,
        PhysicsDomain::Acoustic,
        PhysicsDomain::Optical,
    ];

    pub fn label(self) -> &'static str {
        match self {
            PhysicsDomain::Mechanical => "Mechanical",
            PhysicsDomain::Thermal => "Thermal",
            PhysicsDomain::Electrical => "Electrical",
            PhysicsDomain::Magnetic => "Magnetic",
            PhysicsDomain::Fluid => "Fluid",
            PhysicsDomain::Acoustic => "Acoustic",
            PhysicsDomain::Optical => "Optical",
        }
    }

    /// Short tag for compact lists.
    pub fn tag(self) -> &'static str {
        match self {
            PhysicsDomain::Mechanical => "M",
            PhysicsDomain::Thermal => "T",
            PhysicsDomain::Electrical => "E",
            PhysicsDomain::Magnetic => "Mg",
            PhysicsDomain::Fluid => "F",
            PhysicsDomain::Acoustic => "A",
            PhysicsDomain::Optical => "O",
        }
    }
}

impl PropLaw {
    /// Short name of the law type.
    pub fn kind_label(&self) -> &'static str {
        match self {
            PropLaw::Const(_) => "Constant",
            PropLaw::Table1D { .. } => "Table (1D)",
            PropLaw::Inline1D { .. } => "Inline T curve",
            PropLaw::Table2D { .. } => "Table (2D)",
            PropLaw::Poly { .. } => "Polynomial in T",
            PropLaw::Expr { .. } => "Expression",
            PropLaw::Arrhenius { .. } => "Arrhenius",
            PropLaw::UserCode { .. } => "User code",
        }
    }

    /// Whether the law carries information (a constant 0 stands for "not defined").
    pub fn is_set(&self) -> bool {
        match self {
            PropLaw::Const(v) => *v != 0.0,
            _ => true,
        }
    }

    /// Appends the name of the project table this law refers to (if any) to `out`.
    pub fn table_refs(&self, out: &mut Vec<String>) {
        if let PropLaw::Table1D { table, .. } | PropLaw::Table2D { table, .. } = self
            && !out.contains(table)
        {
            out.push(table.clone());
        }
    }
}

/// One editable scalar property of a [`MaterialDef`] (see [`MaterialDef::property_slots_mut`]).
pub struct PropSlot<'a> {
    pub group: &'static str,
    pub label: &'static str,
    pub unit: &'static str,
    pub law: &'a mut PropLaw,
}

impl MaterialDef {
    /// Physics domains this material has properties defined for.
    pub fn physics(&self) -> Vec<PhysicsDomain> {
        let mut out = Vec::new();
        let fluid_cat = matches!(self.category, MaterialCategory::CoolantFluid | MaterialCategory::PhaseChange);
        if self.youngs.is_set() || self.orthotropic.is_some() || self.constitutive.is_some() {
            out.push(PhysicsDomain::Mechanical);
        }
        if self.k_th.is_set() || self.cp.is_set() {
            out.push(PhysicsDomain::Thermal);
        }
        let not_unity = |l: &PropLaw| match l {
            PropLaw::Const(v) => *v != 0.0 && (*v - 1.0).abs() > 1e-9,
            _ => true,
        };
        if self.sigma_el.is_set() || not_unity(&self.eps_r) || self.tan_delta.is_set() {
            out.push(PhysicsDomain::Electrical);
        }
        if not_unity(&self.mu_r)
            || self.bh_table.is_some()
            || self.bh_inline.is_some()
            || self.br_remanence.is_some()
            || self.steinmetz.is_some()
            || self.curie_temp.is_some()
        {
            out.push(PhysicsDomain::Magnetic);
        }
        if fluid_cat {
            out.push(PhysicsDomain::Fluid);
        }
        if self.rho.is_set() && (self.youngs.is_set() || fluid_cat) {
            out.push(PhysicsDomain::Acoustic);
        }
        if self.n_refractive.is_some() || self.sellmeier.is_some() {
            out.push(PhysicsDomain::Optical);
        }
        out
    }

    /// The scalar property laws every material carries, grouped by physics, for generic editing.
    pub fn property_slots_mut(&mut self) -> Vec<PropSlot<'_>> {
        fn s<'a>(group: &'static str, label: &'static str, unit: &'static str, law: &'a mut PropLaw) -> PropSlot<'a> {
            PropSlot { group, label, unit, law }
        }
        vec![
            s("Mechanical", "Density ρ", "kg/m³", &mut self.rho),
            s("Mechanical", "Young's modulus E", "Pa", &mut self.youngs),
            s("Mechanical", "Poisson's ratio ν", "-", &mut self.poisson),
            s("Thermal", "Conductivity k", "W/(m·K)", &mut self.k_th),
            s("Thermal", "Specific heat cp", "J/(kg·K)", &mut self.cp),
            s("Thermal", "Expansion α", "1/K", &mut self.alpha_cte),
            s("Thermal", "Emissivity ε", "-", &mut self.emissivity),
            s("Electrical", "Conductivity σ", "S/m", &mut self.sigma_el),
            s("Electrical", "Relative permittivity εr", "-", &mut self.eps_r),
            s("Electrical", "Loss tangent tan δ", "-", &mut self.tan_delta),
            s("Magnetic", "Relative permeability μr", "-", &mut self.mu_r),
        ]
    }

    /// Problems of the user-code laws ([`PropLaw::UserCode`]) of this material: a module that cannot be loaded
    /// or does not export `omp_property`, or that returns an error or a non-finite value at the reference state.
    /// One message per property. Empty when the material has no user-code law.
    pub fn user_code_problems(&self) -> Vec<String> {
        let mut laws: Vec<(&str, &PropLaw)> = vec![
            ("density", &self.rho),
            ("Young's modulus", &self.youngs),
            ("Poisson's ratio", &self.poisson),
            ("conductivity", &self.k_th),
            ("specific heat", &self.cp),
            ("expansion", &self.alpha_cte),
            ("emissivity", &self.emissivity),
            ("electrical conductivity", &self.sigma_el),
            ("relative permittivity", &self.eps_r),
            ("loss tangent", &self.tan_delta),
            ("relative permeability", &self.mu_r),
        ];
        for (n, l) in [("yield stress", &self.yield_stress), ("hardening modulus", &self.hardening_modulus), ("remanence", &self.br_remanence), ("refractive index", &self.n_refractive)] {
            if let Some(l) = l {
                laws.push((n, l));
            }
        }
        let st = MaterialState::default();
        laws.into_iter()
            .filter(|(_, l)| matches!(l, PropLaw::UserCode { .. }))
            .filter_map(|(n, l)| l.eval_checked(&st, &[]).err().map(|e| format!("material '{}', {n}: {e}", self.name)))
            .collect()
    }

    /// Names of the project tables this material refers to (property laws and the B(H) table).
    pub fn referenced_tables(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut laws: Vec<&PropLaw> = vec![
            &self.rho,
            &self.youngs,
            &self.poisson,
            &self.k_th,
            &self.cp,
            &self.alpha_cte,
            &self.emissivity,
            &self.sigma_el,
            &self.eps_r,
            &self.tan_delta,
            &self.mu_r,
        ];
        for l in [&self.yield_stress, &self.hardening_modulus, &self.br_remanence, &self.n_refractive].into_iter().flatten() {
            laws.push(l);
        }
        if let Some(a) = &self.k_th_ortho {
            laws.extend(a.iter());
        }
        if let Some(o) = &self.orthotropic {
            laws.extend([&o.e1, &o.e2, &o.e3, &o.g12, &o.g23, &o.g13, &o.nu12, &o.nu23, &o.nu13]);
        }
        for l in laws {
            l.table_refs(&mut out);
        }
        if let Some(t) = &self.bh_table
            && !out.contains(t)
        {
            out.push(t.clone());
        }
        out
    }

    /// A copy under a new unique id and name (a user material derived from this one).
    pub fn duplicate(&self, existing: &[MaterialDef]) -> MaterialDef {
        let mut m = self.clone();
        m.id = unique_material_id(existing, &format!("{}_copy", self.id));
        m.name = format!("{} (copy)", self.name);
        m
    }
}

/// An id based on `base` that no material in `existing` (or in the global library, [`library_materials`]) uses.
pub fn unique_material_id(existing: &[MaterialDef], base: &str) -> String {
    let base = if base.trim().is_empty() { "material" } else { base.trim() };
    let library = library_materials();
    let taken = |id: &str| existing.iter().chain(library.iter()).any(|m| m.id.eq_ignore_ascii_case(id));
    if !taken(base) {
        return base.to_string();
    }
    (2..)
        .map(|k| format!("{base}_{k}"))
        .find(|id| !taken(id))
        .unwrap_or_else(|| base.to_string())
}

/// A table name based on `base` that no table in `existing` uses.
pub fn unique_table_name(existing: &[TableAsset], base: &str) -> String {
    let base = if base.trim().is_empty() { "table" } else { base.trim() };
    if find_table(existing, base).is_none() {
        return base.to_string();
    }
    (2..)
        .map(|k| format!("{base}_{k}"))
        .find(|n| find_table(existing, n).is_none())
        .unwrap_or_else(|| base.to_string())
}

/// A new user material (a copy of the first preset with a fresh id) for the "New material" button.
pub fn new_user_material(existing: &[MaterialDef]) -> MaterialDef {
    let mut m = builtin_materials().remove(0);
    m.id = unique_material_id(existing, "user_material");
    m.name = "New material".into();
    m.category = MaterialCategory::Custom;
    m.description = String::new();
    m
}

/// A material / table library as exchanged through files (export, import, backup of user libraries).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MaterialLibraryFile {
    /// `"omp-material-library"` in files written by [`export_library_json`].
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub format: u32,
    #[serde(default)]
    pub materials: Vec<MaterialDef>,
    /// Tables the materials refer to (in a backup, every table of the project).
    #[serde(default)]
    pub tables: Vec<TableAsset>,
}

/// JSON text of a library file with `materials` and the tables they refer to; with `all_tables` every
/// table of `tables` is included (backup).
pub fn export_library_json(materials: &[MaterialDef], tables: &[TableAsset], all_tables: bool) -> String {
    let mut used: Vec<String> = Vec::new();
    for m in materials {
        for t in m.referenced_tables() {
            if !used.contains(&t) {
                used.push(t);
            }
        }
    }
    let tabs: Vec<TableAsset> = tables
        .iter()
        .filter(|t| all_tables || used.iter().any(|u| u.eq_ignore_ascii_case(&t.name)))
        .cloned()
        .collect();
    let file = MaterialLibraryFile {
        kind: "omp-material-library".into(),
        format: 5,
        materials: materials.to_vec(),
        tables: tabs,
    };
    serde_json::to_string_pretty(&file).unwrap_or_default()
}

/// Parses a library file: a bundle (`{"materials": [...], "tables": [...]}`), a bare array of
/// materials, or a single material object.
pub fn parse_library_json(text: &str) -> Result<MaterialLibraryFile, String> {
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("not valid JSON: {e}"))?;
    let file = match &v {
        serde_json::Value::Array(_) => MaterialLibraryFile {
            materials: serde_json::from_value(v.clone()).map_err(|e| format!("material list: {e}"))?,
            ..Default::default()
        },
        serde_json::Value::Object(o) if o.contains_key("materials") || o.contains_key("tables") => {
            serde_json::from_value(v.clone()).map_err(|e| format!("library: {e}"))?
        }
        serde_json::Value::Object(_) => MaterialLibraryFile {
            materials: vec![serde_json::from_value(v.clone()).map_err(|e| format!("material: {e}"))?],
            ..Default::default()
        },
        _ => return Err("expected a JSON object or array".into()),
    };
    for t in &file.tables {
        t.validate()?;
    }
    if file.materials.is_empty() && file.tables.is_empty() {
        return Err("the file contains no materials and no tables".into());
    }
    Ok(file)
}

/// Merges a library file into a project. A material with an existing id is replaced when `overwrite`,
/// otherwise it is added under a new id; tables are matched by name (kept when not `overwrite`).
/// Returns `(added, replaced)` counts of materials.
pub fn merge_library(materials: &mut Vec<MaterialDef>, tables: &mut Vec<TableAsset>, file: MaterialLibraryFile, overwrite: bool) -> (usize, usize) {
    for t in file.tables {
        match tables.iter().position(|x| x.name.eq_ignore_ascii_case(&t.name)) {
            Some(i) if overwrite => tables[i] = t,
            Some(_) => {}
            None => tables.push(t),
        }
    }
    let (mut added, mut replaced) = (0, 0);
    for mut m in file.materials {
        match materials.iter().position(|x| x.id.eq_ignore_ascii_case(&m.id)) {
            Some(i) if overwrite => {
                materials[i] = m;
                replaced += 1;
            }
            Some(_) => {
                m.id = unique_material_id(materials, &m.id);
                materials.push(m);
                added += 1;
            }
            None => {
                materials.push(m);
                added += 1;
            }
        }
    }
    (added, replaced)
}

// =================================================================================================
// Unit Tests
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn pchip_preserves_monotonicity_and_zero_overshoot_on_step() {
        let xs = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let ys = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let tbl = TableAsset::new_1d(
            "step",
            "x",
            "-",
            xs,
            ys,
            "-",
            TableInterp::MonotonicCubic,
            TableExtrap::Clamp,
        )
        .unwrap();

        let mut prev = -1.0;
        for k in 0..=500 {
            let x = 5.0 * (k as f64) / 500.0;
            let v = tbl.eval_1d(x).unwrap();
            assert!(v >= -1e-12 && v <= 1.0 + 1e-12, "overshoot at x={x}: {v}");
            assert!(v >= prev - 1e-12, "non-monotonic at x={x}: {v} < {prev}");
            prev = v;
        }
        // Flat plateaus must remain strictly 0 and 1
        assert!(approx(tbl.eval_1d(0.5).unwrap(), 0.0, 1e-12));
        assert!(approx(tbl.eval_1d(1.5).unwrap(), 0.0, 1e-12));
        assert!(approx(tbl.eval_1d(3.5).unwrap(), 1.0, 1e-12));
        assert!(approx(tbl.eval_1d(4.5).unwrap(), 1.0, 1e-12));
    }

    #[test]
    fn akima_and_pchip_cubic_accuracy_and_exact_derivatives() {
        // Smooth cubic polynomial f(x) = 0.2 x^3 - 0.5 x^2 + 1.5 x + 2.0
        let f = |x: f64| 0.2 * x.powi(3) - 0.5 * x.powi(2) + 1.5 * x + 2.0;
        let df = |x: f64| 0.6 * x.powi(2) - x + 1.5;
        let xs: Vec<f64> = (0..=10).map(|i| i as f64 * 0.5).collect();
        let ys: Vec<f64> = xs.iter().map(|&x| f(x)).collect();

        for interp in [TableInterp::Akima, TableInterp::MonotonicCubic] {
            let tbl = TableAsset::new_1d(
                "smooth",
                "x",
                "m",
                xs.clone(),
                ys.clone(),
                "N",
                interp,
                TableExtrap::Linear,
            )
            .unwrap();
            for &xq in &[0.25, 1.13, 2.37, 3.81, 4.75] {
                let (v, dv) = tbl.eval_1d_with_deriv(xq).unwrap();
                assert!(
                    approx(v, f(xq), 0.02),
                    "{interp:?} value error at {xq}: got {v}, exact {}",
                    f(xq)
                );
                // Analytical derivative must match centered finite difference of the spline itself
                let eps = 1e-6;
                let fd = (tbl.eval_1d(xq + eps).unwrap() - tbl.eval_1d(xq - eps).unwrap())
                    / (2.0 * eps);
                assert!(
                    approx(dv, fd, 1e-7),
                    "{interp:?} deriv mismatch vs FD at {xq}: analytic {dv}, fd {fd}"
                );
                assert!(
                    approx(dv, df(xq), 0.15),
                    "{interp:?} deriv vs exact f'({xq}): got {dv}, exact {}",
                    df(xq)
                );
            }
            // Linear extrapolation C^1 continuity at right boundary
            let (v_end, dv_end) = tbl.eval_1d_with_deriv(5.0).unwrap();
            let (v_ext, dv_ext) = tbl.eval_1d_with_deriv(6.0).unwrap();
            assert!(approx(v_ext, v_end + dv_end * 1.0, 1e-12));
            assert!(approx(dv_ext, dv_end, 1e-12));
        }

        // Extrap::Error rejects out-of-bounds
        let err_tbl = TableAsset::new_1d(
            "bounded",
            "x",
            "-",
            vec![0.0, 1.0],
            vec![10.0, 20.0],
            "-",
            TableInterp::Linear,
            TableExtrap::Error,
        )
        .unwrap();
        assert!(err_tbl.eval_1d(-0.01).is_err());
        assert!(err_tbl.eval_1d(1.01).is_err());
    }

    #[test]
    fn eval_2d_and_3d_bilinear_bicubic_trilinear_tricubic_and_gradients() {
        // 2D bilinear & bicubic on f(x, y) = x^2 + 2*x*y - 0.5*y^2 + 3
        let f2 = |x: f64, y: f64| x * x + 2.0 * x * y - 0.5 * y * y + 3.0;
        let xs = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let ys = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
        let mut vals2 = Vec::new();
        for &x in &xs {
            for &y in &ys {
                vals2.push(f2(x, y));
            }
        }
        // Bilinear on linear function g(x, y) = 2x - 3y + 4xy + 5 is exact
        let g2 = |x: f64, y: f64| 2.0 * x - 3.0 * y + 4.0 * x * y + 5.0;
        let mut gvals2 = Vec::new();
        for &x in &xs {
            for &y in &ys {
                gvals2.push(g2(x, y));
            }
        }
        let lin2 = TableAsset::new_2d(
            "lin2",
            TableAxis { name: "x".into(), unit: "".into(), coords: xs.clone() },
            TableAxis { name: "y".into(), unit: "".into(), coords: ys.clone() },
            gvals2,
            "",
            TableInterp::Linear,
            TableExtrap::Clamp,
        )
        .unwrap();
        let (v, g) = lin2.eval_2d_with_grad(1.35, -0.4).unwrap();
        assert!(approx(v, g2(1.35, -0.4), 1e-12));
        assert!(approx(g[0], 2.0 + 4.0 * (-0.4), 1e-12));
        assert!(approx(g[1], -3.0 + 4.0 * 1.35, 1e-12));

        // Akima 2D bicubic reproduces quadratic f2 accurately and has exact analytical gradient
        let ak2 = TableAsset::new_2d(
            "ak2",
            TableAxis { name: "x".into(), unit: "".into(), coords: xs.clone() },
            TableAxis { name: "y".into(), unit: "".into(), coords: ys.clone() },
            vals2,
            "",
            TableInterp::Akima,
            TableExtrap::Clamp,
        )
        .unwrap();
        let (xq, yq) = (1.6, 0.35);
        let (v2, g2_ana) = ak2.eval_2d_with_grad(xq, yq).unwrap();
        assert!(approx(v2, f2(xq, yq), 1e-10));
        let h = 1e-6;
        let gx_fd = (ak2.eval_2d(xq + h, yq).unwrap() - ak2.eval_2d(xq - h, yq).unwrap()) / (2.0 * h);
        let gy_fd = (ak2.eval_2d(xq, yq + h).unwrap() - ak2.eval_2d(xq, yq - h).unwrap()) / (2.0 * h);
        assert!(approx(g2_ana[0], gx_fd, 1e-7));
        assert!(approx(g2_ana[1], gy_fd, 1e-7));
        assert!(approx(g2_ana[0], 2.0 * xq + 2.0 * yq, 1e-9));
        assert!(approx(g2_ana[1], 2.0 * xq - yq, 1e-9));

        // 3D trilinear & tricubic on f(x, y, z) = 1 + 2x - y + 3z + 0.5 x*y*z
        let f3 = |x: f64, y: f64, z: f64| 1.0 + 2.0 * x - y + 3.0 * z + 0.5 * x * y * z;
        let zs = vec![0.0, 2.0, 4.0, 6.0];
        let mut vals3 = Vec::new();
        for &x in &xs {
            for &y in &ys {
                for &z in &zs {
                    vals3.push(f3(x, y, z));
                }
            }
        }
        for interp in [TableInterp::Linear, TableInterp::Akima, TableInterp::MonotonicCubic] {
            let t3 = TableAsset::new_3d(
                "t3",
                TableAxis { name: "x".into(), unit: "".into(), coords: xs.clone() },
                TableAxis { name: "y".into(), unit: "".into(), coords: ys.clone() },
                TableAxis { name: "z".into(), unit: "".into(), coords: zs.clone() },
                vals3.clone(),
                "",
                interp,
                TableExtrap::Clamp,
            )
            .unwrap();
            let q = [1.4, -0.3, 2.7];
            let val = t3.eval(&q).unwrap();
            let gr = t3.grad(&q).unwrap();
            assert!(approx(val, f3(q[0], q[1], q[2]), 1e-9), "3D {interp:?} val mismatch");
            for d in 0..3 {
                let mut qp = q;
                let mut qm = q;
                qp[d] += h;
                qm[d] -= h;
                let fd = (t3.eval(&qp).unwrap() - t3.eval(&qm).unwrap()) / (2.0 * h);
                assert!(
                    approx(gr[d], fd, 1e-6),
                    "3D {interp:?} grad[{d}] analytic={} fd={fd}",
                    gr[d]
                );
            }
        }
    }

    #[test]
    fn doe_to_lut_and_csv_roundtrip() {
        // Build 2D DOE map (speed x torque -> efficiency) in shuffled order with fp jitter
        let speeds: [f64; 3] = [1000.0, 2000.0, 3000.0];
        let torques: [f64; 4] = [20.0, 50.0, 100.0, 150.0];
        let mut samples = Vec::new();
        for &s in speeds.iter().rev() {
            for &tq in torques.iter().rev() {
                let eff = 0.80 + 0.14 * (1.0 - ((s - 2200.0) / 2000.0).powi(2))
                    - 0.04 * ((tq - 90.0) / 100.0).powi(2);
                samples.push((vec![s + 1e-12, tq], eff));
            }
        }
        let map = TableAsset::from_doe_cases(
            "motor_eff",
            &["speed", "torque"],
            &["rpm", "N·m"],
            "-",
            &samples,
            TableInterp::MonotonicCubic,
        )
        .unwrap();
        assert_eq!(map.axes[0].coords.len(), 3);
        assert_eq!(map.axes[1].coords.len(), 4);
        assert!(approx(map.eval_2d(2000.0, 100.0).unwrap(), 0.9382, 1e-12));

        // 2D CSV roundtrip
        let csv2 = map.to_csv();
        let parsed2 = TableAsset::from_csv_2d_grid(
            "motor_eff",
            &csv2,
            "speed",
            "rpm",
            "torque",
            "N·m",
            "-",
            TableInterp::MonotonicCubic,
        )
        .unwrap();
        assert!(approx(
            parsed2.eval_2d(1500.0, 75.0).unwrap(),
            map.eval_2d(1500.0, 75.0).unwrap(),
            1e-12
        ));

        // 1D CSV + FnSpec interop
        let csv1 = "# comment\nTemperature [K],k [W/(m·K)]\n400, 150\n300, 200\n500, 120\n";
        let t1 = TableAsset::from_csv_1d("k_curve", csv1, 0, 1, TableInterp::Linear).unwrap();
        assert_eq!(t1.axes[0].name, "Temperature");
        assert_eq!(t1.axes[0].unit, "K");
        assert_eq!(t1.value_unit, "W/(m·K)");
        assert!(approx(t1.eval_1d(350.0).unwrap(), 175.0, 1e-12));
        let fn_spec = t1.to_fn_spec_1d().unwrap();
        assert!(approx(fn_spec.eval(350.0), 175.0, 1e-12));
    }

    #[test]
    fn sellmeier_nbk7_fused_silica_caf2_accuracy() {
        let nbk7 = find_builtin_material("nbk7").unwrap();
        let n_d = nbk7.eval_refractive_index(587.5618, T_REF_K, &[]).unwrap();
        assert!(approx(n_d, 1.51680, 1e-5), "N-BK7 n_d = {n_d}");
        // Positive thermo-optic coefficient dn/dT = 3.0e-6 / K
        let n_hot = nbk7.eval_refractive_index(587.5618, T_REF_K + 100.0, &[]).unwrap();
        assert!(approx(n_hot - n_d, 3.0e-4, 1e-9));

        let fs = find_builtin_material("fused_silica").unwrap();
        let n_fs = fs.eval_refractive_index(587.5618, T_REF_K, &[]).unwrap();
        assert!(approx(n_fs, 1.45846, 2e-5), "Fused Silica n_d = {n_fs}");

        let caf2 = find_builtin_material("caf2").unwrap();
        let n_caf2 = caf2.eval_refractive_index(587.5618, T_REF_K, &[]).unwrap();
        assert!(approx(n_caf2, 1.43385, 2e-5), "CaF2 n_d = {n_caf2}");
        // Negative dn/dT
        let n_caf2_hot = caf2.eval_refractive_index(587.5618, T_REF_K + 50.0, &[]).unwrap();
        assert!(n_caf2_hot < n_caf2);
    }

    #[test]
    fn curie_transition_drops_magnetization_to_vacuum_at_tc() {
        let m19 = find_builtin_material("m19_silicon_steel").unwrap();
        let tc = m19.curie_temp.unwrap();
        let h = 1000.0;
        let b_cold = m19.eval_bh(h, 293.15, &[]);
        let b_mid = m19.eval_bh(h, 0.8 * tc, &[]);
        let b_tc = m19.eval_bh(h, tc, &[]);
        let b_above = m19.eval_bh(h, tc + 100.0, &[]);

        assert!(b_cold > 1.4 && b_cold < 1.6, "M19 B(1000 A/m, 293K) = {b_cold}");
        assert!(b_mid < b_cold && b_mid > MU0 * h);
        assert!(approx(b_tc, MU0 * h, 1e-12), "at Tc must reach vacuum μ0*H");
        assert!(approx(b_above, MU0 * h, 1e-12), "above Tc must stay vacuum μ0*H");
        // Odd symmetry for negative H
        assert!(approx(m19.eval_bh(-h, 293.15, &[]), -b_cold, 1e-12));
    }

    #[test]
    fn pcm_latent_heat_integral_conserves_energy() {
        let rt42 = find_builtin_material("paraffin_rt42").unwrap();
        let pcm = rt42.pcm.as_ref().unwrap();
        let t_lo = pcm.t_melt - 5.0;
        let t_hi = pcm.t_melt + 5.0;
        let cp_s = 2000.0;

        // Simpson numerical quadrature of c_p,eff(T) across mushy zone
        let n = 400usize;
        let h = (t_hi - t_lo) / n as f64;
        let mut area = 0.0;
        for i in 0..=n {
            let t = t_lo + i as f64 * h;
            let w = if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            let st = MaterialState::at_temp_k(t);
            area += w * rt42.eval_cp_eff(&st, &[]);
        }
        let dh_num = area * h / 3.0;
        let dh_exact = cp_s * (t_hi - t_lo) + pcm.latent_heat;
        let dh_ana = pcm.enthalpy_diff(t_hi, t_lo, cp_s);
        assert!(approx(dh_num, dh_exact, 1.0), "num={dh_num}, exact={dh_exact}");
        assert!(approx(dh_ana, dh_exact, 1e-6), "ana={dh_ana}, exact={dh_exact}");
    }

    #[test]
    fn builtin_library_completeness_component_apply_and_json_roundtrip() {
        let mats = builtin_materials();
        assert!(mats.len() >= 24, "expected >= 24 built-in materials, got {}", mats.len());
        // Verify unique IDs and finite room-temperature evaluation for every preset
        let st = MaterialState::default();
        let mut ids = std::collections::BTreeSet::new();
        for m in &mats {
            assert!(ids.insert(m.id.clone()), "duplicate material id {}", m.id);
            let p = m.resolve(&st, &[]);
            assert!(p.rho > 0.0 && p.rho.is_finite(), "{} rho", m.id);
            assert!(p.k_th > 0.0 && p.k_th.is_finite(), "{} k_th", m.id);
            assert!(p.cp > 0.0 && p.cp.is_finite(), "{} cp", m.id);
            if let Some(o) = p.orthotropic {
                assert!(o.is_positive_definite(), "{} orthotropic compliance not SPD", m.id);
            }
        }

        // Verify component param resolution for FR-4 (orthotropic shell + solid) and Copper (Expr law)
        let fr4 = find_builtin_material("fr4_tg170").unwrap();
        let mut shell_params = BTreeMap::new();
        apply_material_to_component_params(&fr4, &st, &[], "fe_shell", &mut shell_params);
        assert_eq!(shell_params.get("material"), Some(&Value::Choice("Orthotropic".into())));
        assert_eq!(shell_params.get("Ex"), Some(&Value::Num(22.0e9)));

        let cu = find_builtin_material("cu_c11000").unwrap();
        let sigma_hot = cu.eval_prop("sigma_el", &MaterialState::at_temp_k(393.15), &[]).unwrap();
        assert!(approx(sigma_hot, 5.80e7 / (1.0 + 0.00393 * 100.0), 1e2));

        // JSON serde roundtrip for both MaterialDef and TableAsset
        let json_mat = serde_json::to_string(&fr4).unwrap();
        let back_mat: MaterialDef = serde_json::from_str(&json_mat).unwrap();
        assert_eq!(fr4, back_mat);

        let tbl = TableAsset::new_1d(
            "alpha_t",
            "T",
            "K",
            vec![250.0, 300.0, 400.0],
            vec![1.1e-5, 1.2e-5, 1.35e-5],
            "1/K",
            TableInterp::Akima,
            TableExtrap::Clamp,
        )
        .unwrap();
        let json_tbl = serde_json::to_string(&tbl).unwrap();
        let back_tbl: TableAsset = serde_json::from_str(&json_tbl).unwrap();
        assert_eq!(tbl, back_tbl);
    }
}
