//! Multi-ply composite laminate mechanics (Classical Laminate Theory, failure envelopes, and
//! Chrono multi-ply shell layer schema):
//!
//! * **Layup & Material Schema** ([`PlyMaterial`], [`PlyLayer`], [`LaminateLayup`],
//!   [`parse_stackup_notation`], [`ChronoShellLayerSpec`]) — orthotropic ply properties, strength
//!   allowables, optional shell plasticity (`None`, `Reissner`, `Kirchhoff`), standard composite
//!   shorthand parser (`"[0/45/-45/90]s"`, `"[0/±45/90]2s"`, `"[0_2/90_bar]s"`), and conversion
//!   to Chrono `AddLayer` shell layer specifications.
//! * **Classical Laminate Theory (CLT)** ([`compute_abd`], [`solve_clt`]) — plane-stress reduced
//!   stiffness $\mathbf{Q}$, rotated $\bar{\mathbf{Q}}(\theta)$, exact laminate stiffness matrices
//!   $\mathbf{A}, \mathbf{B}, \mathbf{D}$, Mindlin–Reissner transverse shear stiffness $\mathbf{A}_s$
//!   (with $5/6$ shear correction factor), effective laminate engineering moduli
//!   $(E_x, E_y, G_{xy}, \nu_{xy})$, and ply-by-ply top/bottom material-axis stress/strain recovery.
//! * **Composite Failure Envelopes & First-Ply Failure** ([`evaluate_ply_failure`],
//!   [`first_ply_failure`], [`evaluate_shell_frame_laminate`], [`evaluate_case_shell_laminate`]) —
//!   Tsai–Wu (with exact quadratic strength ratio / reserve factor), Tsai–Hill, Hashin 2D (4 distinct
//!   fiber/matrix tension/compression modes), Puck 2D (FF + IFF Modes A/B/C with fracture-plane angle),
//!   Maximum Stress, and Maximum Strain, both standalone and directly from stored shell section
//!   resultants `[Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qx, Qy]` on a [`crate::result::StressTensorFrame`].
//!
//! # Governing equations and sign conventions
//!
//! * **Material axes $(1, 2)$** (1 = fiber direction, 2 = in-plane transverse, 3 = through-thickness):
//!   $$\nu_{21} = \nu_{12}\frac{E_2}{E_1}, \qquad \Delta = 1 - \nu_{12}\nu_{21}$$
//!   $$Q_{11} = \frac{E_1}{\Delta}, \quad Q_{22} = \frac{E_2}{\Delta}, \quad Q_{12} = \frac{\nu_{12}E_2}{\Delta}, \quad Q_{66} = G_{12}$$
//! * **Ply rotation $\theta$** (counter-clockwise from global $x$ to fiber axis $1$,
//!   $c = \cos\theta, s = \sin\theta$, engineering shear $\gamma_{xy} = 2\varepsilon_{xy}$):
//!   $$\mathbf{T}_\varepsilon(\theta) = \begin{bmatrix} c^2 & s^2 & cs \\ s^2 & c^2 & -cs \\ -2cs & 2cs & c^2 - s^2 \end{bmatrix}, \qquad \bar{\mathbf{Q}}(\theta) = \mathbf{T}_\varepsilon(\theta)^T \mathbf{Q}\, \mathbf{T}_\varepsilon(\theta)$$
//! * **Laminate constitutive law** (reference surface offset $z_{\text{off}}$, ply $k$ over $[z_{k-1}, z_k]$):
//!   $$\begin{bmatrix} \mathbf{N} \\ \mathbf{M} \end{bmatrix} = \begin{bmatrix} \mathbf{A} & \mathbf{B} \\ \mathbf{B} & \mathbf{D} \end{bmatrix} \begin{bmatrix} \boldsymbol{\varepsilon}^0 \\ \boldsymbol{\kappa} \end{bmatrix}$$
//!   $$A_{ij} = \sum_k \bar{Q}_{ij}^{(k)}(z_k - z_{k-1}), \quad B_{ij} = \frac{1}{2}\sum_k \bar{Q}_{ij}^{(k)}(z_k^2 - z_{k-1}^2), \quad D_{ij} = \frac{1}{3}\sum_k \bar{Q}_{ij}^{(k)}(z_k^3 - z_{k-1}^3)$$
//!   $$\mathbf{A}_s = \frac{5}{6}\sum_k \begin{bmatrix} G_{13}c^2 + G_{23}s^2 & (G_{13}-G_{23})sc \\ (G_{13}-G_{23})sc & G_{23}c^2 + G_{13}s^2 \end{bmatrix}^{(k)} (z_k - z_{k-1})$$
//!   Units: $N_x, N_y, N_{xy}$ [N/m]; $M_x, M_y, M_{xy}$ [N·m/m = N]; $\varepsilon^0$ [-]; $\kappa$ [1/m];
//!   $A_{ij}, A_{s,ij}$ [N/m]; $B_{ij}$ [N]; $D_{ij}$ [N·m]; stresses [Pa].

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Optional elastoplastic shell layer formulation (maps to Chrono `ChPlasticityReissner` /
/// `ChPlasticityKirchhoff`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlasticityKind {
    #[default]
    None,
    Reissner,
    Kirchhoff,
}

/// Orthotropic composite ply material properties and strength allowables (SI units: Pa, kg/m³).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlyMaterial {
    pub name: String,
    /// Longitudinal (fiber-direction) Young's modulus $E_1$ [Pa].
    pub e1: f64,
    /// Transverse Young's modulus $E_2$ [Pa].
    pub e2: f64,
    /// In-plane shear modulus $G_{12}$ [Pa].
    pub g12: f64,
    /// Out-of-plane (1-3) transverse shear modulus $G_{13}$ [Pa].
    pub g13: f64,
    /// Out-of-plane (2-3) transverse shear modulus $G_{23}$ [Pa].
    pub g23: f64,
    /// Major Poisson's ratio $\nu_{12}$ [-].
    pub nu12: f64,
    /// Mass density $\rho$ [kg/m³].
    pub rho: f64,
    /// Longitudinal tensile strength $X_t > 0$ [Pa].
    pub xt: f64,
    /// Longitudinal compressive strength $X_c > 0$ (positive magnitude) [Pa].
    pub xc: f64,
    /// Transverse tensile strength $Y_t > 0$ [Pa].
    pub yt: f64,
    /// Transverse compressive strength $Y_c > 0$ (positive magnitude) [Pa].
    pub yc: f64,
    /// In-plane shear strength $S_{12} > 0$ [Pa].
    pub s12: f64,
    /// Optional transverse shear strength $S_{23} > 0$ [Pa] (defaults to `s12` if `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s23: Option<f64>,
    /// Optional yield stress for elastoplastic shell layers [Pa].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yield_stress: Option<f64>,
    /// Optional isotropic/kinematic hardening modulus for elastoplastic shell layers [Pa].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardening_modulus: Option<f64>,
    /// Optional shell plasticity formulation.
    #[serde(default)]
    pub plasticity_kind: PlasticityKind,
}

impl PlyMaterial {
    /// Typical carbon/epoxy unidirectional lamina (AS4/3501-6, Daniel & Ishai).
    pub fn carbon_epoxy_as4_3501_6() -> Self {
        Self {
            name: "AS4/3501-6 Carbon/Epoxy".into(),
            e1: 147.0e9,
            e2: 10.3e9,
            g12: 7.0e9,
            g13: 7.0e9,
            g23: 3.7e9,
            nu12: 0.27,
            rho: 1600.0,
            xt: 2280.0e6,
            xc: 1725.0e6,
            yt: 57.0e6,
            yc: 228.0e6,
            s12: 76.0e6,
            s23: Some(76.0e6),
            yield_stress: None,
            hardening_modulus: None,
            plasticity_kind: PlasticityKind::None,
        }
    }

    /// Typical E-glass/epoxy unidirectional lamina.
    pub fn e_glass_epoxy() -> Self {
        Self {
            name: "E-Glass/Epoxy".into(),
            e1: 41.0e9,
            e2: 10.4e9,
            g12: 4.3e9,
            g13: 4.3e9,
            g23: 3.5e9,
            nu12: 0.28,
            rho: 1970.0,
            xt: 1140.0e6,
            xc: 620.0e6,
            yt: 39.0e6,
            yc: 128.0e6,
            s12: 89.0e6,
            s23: Some(64.0e6),
            yield_stress: None,
            hardening_modulus: None,
            plasticity_kind: PlasticityKind::None,
        }
    }

    /// NAFEMS R0031/1 benchmark orthotropic lamina material ($E_1 = 100$ GPa, $E_2 = 5$ GPa,
    /// $G_{12} = G_{13} = 3$ GPa, $G_{23} = 2$ GPa, $\nu_{12} = 0.4$).
    pub fn nafems_r0031() -> Self {
        Self {
            name: "NAFEMS R0031 Lamina".into(),
            e1: 100.0e9,
            e2: 5.0e9,
            g12: 3.0e9,
            g13: 3.0e9,
            g23: 2.0e9,
            nu12: 0.4,
            rho: 1600.0,
            xt: 1500.0e6,
            xc: 1200.0e6,
            yt: 50.0e6,
            yc: 200.0e6,
            s12: 70.0e6,
            s23: Some(50.0e6),
            yield_stress: None,
            hardening_modulus: None,
            plasticity_kind: PlasticityKind::None,
        }
    }

    /// Minor Poisson's ratio $\nu_{21} = \nu_{12} E_2 / E_1$.
    pub fn nu21(&self) -> f64 {
        self.nu12 * self.e2 / self.e1
    }

    /// Validates positive-definiteness of the orthotropic plane-stress stiffness tensor.
    pub fn validate(&self) -> Result<(), String> {
        if !(self.e1 > 0.0 && self.e2 > 0.0 && self.g12 > 0.0 && self.g13 > 0.0 && self.g23 > 0.0) {
            return Err(format!("material '{}': elastic moduli must be positive", self.name));
        }
        let delta = 1.0 - self.nu12 * self.nu21();
        if !(delta > 0.0) {
            return Err(format!(
                "material '{}': thermodynamic stability violated (1 - nu12*nu21 = {delta:.4} <= 0)",
                self.name
            ));
        }
        if !(self.xt > 0.0 && self.xc > 0.0 && self.yt > 0.0 && self.yc > 0.0 && self.s12 > 0.0) {
            return Err(format!("material '{}': strength allowables must be positive", self.name));
        }
        Ok(())
    }

    /// Plane-stress reduced stiffness matrix $\mathbf{Q}$ in material axes $(1, 2, 6)$ [Pa].
    pub fn reduced_stiffness_q(&self) -> Result<[[f64; 3]; 3], String> {
        self.validate()?;
        let delta = 1.0 - self.nu12 * self.nu21();
        let q11 = self.e1 / delta;
        let q22 = self.e2 / delta;
        let q12 = self.nu12 * self.e2 / delta;
        let q66 = self.g12;
        Ok([[q11, q12, 0.0], [q12, q22, 0.0], [0.0, 0.0, q66]])
    }
}

/// Single lamina within a composite laminate layup.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlyLayer {
    /// Ply thickness [m] (must be positive).
    pub thickness: f64,
    /// Fiber orientation angle $\theta$ [deg], measured CCW from global $x$-axis to fiber axis 1.
    pub angle_deg: f64,
    pub material: PlyMaterial,
}

/// Multi-ply composite laminate layup definition (bottom-to-top stacking order).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LaminateLayup {
    /// Base plies from bottom ($z = -h/2$) upward. When `symmetric == true`, this holds the lower
    /// half and is automatically mirrored in reverse order to form the full laminate.
    pub layers: Vec<PlyLayer>,
    /// Mirror `layers` about the midplane (`[l_0, ..., l_{n-1}, l_{n-1}, ..., l_0]`).
    #[serde(default)]
    pub symmetric: bool,
    /// Reference-surface offset from the laminate geometric midplane [m] (`0.0` = midplane).
    #[serde(default)]
    pub offset: f64,
}

/// Flat layer specification ready for Chrono shell `AddLayer` FFI bridging
/// (`ChElementShellANCF_3423::AddLayer` / `ChElementShellReissner4::AddLayer`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChronoShellLayerSpec {
    pub thickness: f64,
    pub fiber_angle_rad: f64,
    pub e1: f64,
    pub e2: f64,
    pub g12: f64,
    pub g13: f64,
    pub g23: f64,
    pub nu12: f64,
    pub rho: f64,
    pub yield_stress: Option<f64>,
    pub hardening_modulus: Option<f64>,
    pub plasticity_kind: PlasticityKind,
}

impl LaminateLayup {
    /// Returns the full bottom-to-top ply sequence (expanding symmetry if `self.symmetric`).
    pub fn effective_layers(&self) -> Vec<PlyLayer> {
        if !self.symmetric {
            return self.layers.clone();
        }
        let mut all = Vec::with_capacity(self.layers.len() * 2);
        all.extend(self.layers.iter().cloned());
        all.extend(self.layers.iter().rev().cloned());
        all
    }

    /// Total laminate thickness $h = \sum_k t_k$ [m].
    pub fn total_thickness(&self) -> f64 {
        let base: f64 = self.layers.iter().map(|l| l.thickness).sum();
        if self.symmetric { 2.0 * base } else { base }
    }

    /// Converts the resolved layup into flat layer specifications for Chrono shell `AddLayer`.
    pub fn to_chrono_layers(&self) -> Vec<ChronoShellLayerSpec> {
        self.effective_layers()
            .into_iter()
            .map(|l| ChronoShellLayerSpec {
                thickness: l.thickness,
                fiber_angle_rad: l.angle_deg.to_radians(),
                e1: l.material.e1,
                e2: l.material.e2,
                g12: l.material.g12,
                g13: l.material.g13,
                g23: l.material.g23,
                nu12: l.material.nu12,
                rho: l.material.rho,
                yield_stress: l.material.yield_stress,
                hardening_modulus: l.material.hardening_modulus,
                plasticity_kind: l.material.plasticity_kind,
            })
            .collect()
    }
}

/// Parses standard composite stackup notation into a [`LaminateLayup`].
///
/// Supported syntax examples:
/// * `"[0/45/-45/90]s"` — 8-ply quasi-isotropic symmetric laminate (`symmetric = true`, 4 base plies)
/// * `"[0/±45/90]s"` or `"[0/+-45/90]s"` — plus/minus ply-pair shorthand
/// * `"[0_2/90]s"` — ply repeat subscript (`0, 0, 90` mirrored)
/// * `"[0/90]2s"` — repeated sub-laminate (`0, 90, 0, 90` mirrored)
/// * `"[0/45/90_bar]s"` — odd-symmetric laminate (center ply `90` is not duplicated)
/// * `"[0/90/0]"` — explicit full stack (`symmetric = false`)
pub fn parse_stackup_notation(notation: &str, ply_t: f64, mat: &PlyMaterial) -> Result<LaminateLayup, String> {
    if !(ply_t > 0.0 && ply_t.is_finite()) {
        return Err("ply thickness must be positive and finite".into());
    }
    let s = notation.trim();
    let Some(open) = s.find('[') else {
        return Err(format!("stackup notation '{notation}' missing opening '['"));
    };
    let Some(close) = s.rfind(']') else {
        return Err(format!("stackup notation '{notation}' missing closing ']'"));
    };
    if close <= open + 1 {
        return Err(format!("stackup notation '{notation}' has empty ply list"));
    }

    let inner = &s[open + 1..close];
    let suffix = s[close + 1..].trim();

    // Parse optional trailing repeat count and 's'/'S' symmetry marker (e.g. "s", "2s", "3", "s2")
    let mut repeat: usize = 1;
    let mut sym = false;
    let mut digits = String::new();
    for ch in suffix.chars() {
        if ch.is_ascii_digit() {
            digits.push(ch);
        } else if ch == 's' || ch == 'S' {
            sym = true;
        } else if ch.is_ascii_whitespace() || ch == '_' || ch == 'T' || ch == 't' {
            // 'T' = total laminate (non-symmetric)
        } else {
            return Err(format!("unexpected suffix character '{ch}' in stackup '{notation}'"));
        }
    }
    if !digits.is_empty() {
        repeat = digits.parse::<usize>().map_err(|_| format!("invalid repeat count '{digits}' in '{notation}'"))?;
        if repeat == 0 {
            return Err(format!("repeat count must be >= 1 in '{notation}'"));
        }
    }

    let mut base_angles: Vec<f64> = Vec::new();
    let mut center_bar = false;

    let tokens: Vec<&str> = inner.split('/').map(str::trim).filter(|t| !t.is_empty()).collect();
    if tokens.is_empty() {
        return Err(format!("no ply angles found in '{notation}'"));
    }

    for (ti, raw_tok) in tokens.iter().enumerate() {
        let mut tok = *raw_tok;
        let is_last = ti + 1 == tokens.len();

        // Detect odd-symmetry center bar marker (e.g. "90_bar", "90bar", "90̄")
        if let Some(stripped) =
            tok.strip_suffix("_bar").or_else(|| tok.strip_suffix("bar")).or_else(|| tok.strip_suffix('\u{0304}'))
        {
            if !is_last {
                return Err(format!("bar marker only allowed on last ply before ']s' in '{notation}'"));
            }
            center_bar = true;
            tok = stripped.trim();
        }

        // Detect optional subscript repeat count (e.g. "0_2", "45_3")
        let (angle_str, ply_rep) = if let Some((a, r)) = tok.split_once('_') {
            let n = r.trim().parse::<usize>().map_err(|_| format!("invalid ply repeat '_{r}' in '{notation}'"))?;
            if n == 0 {
                return Err(format!("ply repeat must be >= 1 in '{notation}'"));
            }
            (a.trim(), n)
        } else {
            (tok, 1usize)
        };

        // Detect plus/minus pair ("±45", "+-45", "-+45")
        if let Some(rest) = angle_str
            .strip_prefix('±')
            .or_else(|| angle_str.strip_prefix("+-"))
            .or_else(|| angle_str.strip_prefix("+/-"))
        {
            let ang: f64 = rest.trim().parse().map_err(|_| format!("invalid angle '{angle_str}' in '{notation}'"))?;
            for _ in 0..ply_rep {
                base_angles.push(ang);
                base_angles.push(-ang);
            }
        } else if let Some(rest) = angle_str.strip_prefix('∓').or_else(|| angle_str.strip_prefix("-+")) {
            let ang: f64 = rest.trim().parse().map_err(|_| format!("invalid angle '{angle_str}' in '{notation}'"))?;
            for _ in 0..ply_rep {
                base_angles.push(-ang);
                base_angles.push(ang);
            }
        } else {
            let ang: f64 = angle_str.parse().map_err(|_| format!("invalid angle '{angle_str}' in '{notation}'"))?;
            for _ in 0..ply_rep {
                base_angles.push(ang);
            }
        }
    }

    let mut repeated = Vec::with_capacity(base_angles.len() * repeat);
    for _ in 0..repeat {
        repeated.extend_from_slice(&base_angles);
    }

    let make_layer = |ang: f64| PlyLayer { thickness: ply_t, angle_deg: ang, material: mat.clone() };

    if sym && center_bar {
        // Odd symmetric: expand explicitly so center ply is not duplicated
        let mut full: Vec<PlyLayer> = repeated.iter().map(|&a| make_layer(a)).collect();
        if repeated.len() > 1 {
            for &a in repeated[..repeated.len() - 1].iter().rev() {
                full.push(make_layer(a));
            }
        }
        Ok(LaminateLayup { layers: full, symmetric: false, offset: 0.0 })
    } else {
        Ok(LaminateLayup { layers: repeated.into_iter().map(make_layer).collect(), symmetric: sym, offset: 0.0 })
    }
}

// --------------------------------------------------------------------------- Classical Laminate Theory (CLT)

/// Strain transformation matrix $\mathbf{T}_\varepsilon(\theta)$ mapping global engineering strains
/// $[\varepsilon_x, \varepsilon_y, \gamma_{xy}]^T$ to ply material-axis strains
/// $[\varepsilon_1, \varepsilon_2, \gamma_{12}]^T$.
pub fn strain_transform_matrix(angle_deg: f64) -> [[f64; 3]; 3] {
    let rad = angle_deg.to_radians();
    let c = rad.cos();
    let s = rad.sin();
    let c2 = c * c;
    let s2 = s * s;
    let cs = c * s;
    [[c2, s2, cs], [s2, c2, -cs], [-2.0 * cs, 2.0 * cs, c2 - s2]]
}

/// Transformed plane-stress reduced stiffness $\bar{\mathbf{Q}}(\theta) = \mathbf{T}_\varepsilon^T \mathbf{Q} \mathbf{T}_\varepsilon$ [Pa].
pub fn transformed_stiffness_qbar(q: &[[f64; 3]; 3], angle_deg: f64) -> [[f64; 3]; 3] {
    let t = strain_transform_matrix(angle_deg);
    let mut qt = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            qt[i][j] = q[i][0] * t[0][j] + q[i][1] * t[1][j] + q[i][2] * t[2][j];
        }
    }
    let mut qbar = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            qbar[i][j] = t[0][i] * qt[0][j] + t[1][i] * qt[1][j] + t[2][i] * qt[2][j];
        }
    }
    qbar
}

fn mat3_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Solves a 6×6 dense linear system $M x = b$ via Gaussian elimination with partial pivoting.
fn solve_6x6(mut m: [[f64; 6]; 6], mut b: [f64; 6]) -> Result<[f64; 6], String> {
    for col in 0..6 {
        let mut piv_row = col;
        let mut piv_val = m[col][col].abs();
        for row in (col + 1)..6 {
            let v = m[row][col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = row;
            }
        }
        if piv_val <= 1e-30 || !piv_val.is_finite() {
            return Err("singular 6x6 ABD stiffness matrix".into());
        }
        if piv_row != col {
            m.swap(col, piv_row);
            b.swap(col, piv_row);
        }
        let diag = m[col][col];
        for row in (col + 1)..6 {
            let factor = m[row][col] / diag;
            if factor == 0.0 {
                continue;
            }
            m[row][col] = 0.0;
            for k in (col + 1)..6 {
                m[row][k] -= factor * m[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; 6];
    for row in (0..6).rev() {
        let mut sum = b[row];
        for k in (row + 1)..6 {
            sum -= m[row][k] * x[k];
        }
        x[row] = sum / m[row][row];
    }
    Ok(x)
}

/// Computes the exact inverse of a 6×6 matrix by solving against the 6 identity basis columns.
fn invert_6x6(m: [[f64; 6]; 6]) -> Result<[[f64; 6]; 6], String> {
    let mut inv = [[0.0; 6]; 6];
    for col in 0..6 {
        let mut e = [0.0; 6];
        e[col] = 1.0;
        let x = solve_6x6(m, e)?;
        for row in 0..6 {
            inv[row][col] = x[row];
        }
    }
    Ok(inv)
}

/// Resolved ply record stored inside [`AbdMatrix`] for direct stress/strain recovery.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedPly {
    /// 0-based ply index (from bottom to top).
    pub index: usize,
    /// Bottom $z$-coordinate relative to the reference surface [m].
    pub z_bot: f64,
    /// Top $z$-coordinate relative to the reference surface [m].
    pub z_top: f64,
    pub angle_deg: f64,
    pub q_local: [[f64; 3]; 3],
    pub q_bar: [[f64; 3]; 3],
    pub material: PlyMaterial,
}

/// Classical Laminate Theory stiffness, compliance, and effective laminate engineering properties.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AbdMatrix {
    /// Extensional (membrane) stiffness $\mathbf{A}$ [N/m].
    pub a: [[f64; 3]; 3],
    /// Bending–extension coupling stiffness $\mathbf{B}$ [N].
    pub b: [[f64; 3]; 3],
    /// Bending (flexural) stiffness $\mathbf{D}$ [N·m].
    pub d: [[f64; 3]; 3],
    /// Transverse shear stiffness $\mathbf{A}_s$ (`[0][0] = xz`, `[1][1] = yz`, with 5/6 factor) [N/m].
    pub a_s: [[f64; 2]; 2],
    /// Full 6×6 stiffness matrix $\begin{bmatrix} A & B \\ B & D \end{bmatrix}$.
    pub abd: [[f64; 6]; 6],
    /// Full 6×6 compliance matrix $\begin{bmatrix} A & B \\ B & D \end{bmatrix}^{-1}$.
    pub compliance: [[f64; 6]; 6],
    /// Total laminate thickness $h$ [m].
    pub total_thickness: f64,
    /// Areal mass density $\sum_k \rho_k t_k$ [kg/m²].
    pub areal_mass: f64,
    /// Effective in-plane laminate Young's modulus $E_x$ [Pa].
    pub ex: f64,
    /// Effective in-plane laminate Young's modulus $E_y$ [Pa].
    pub ey: f64,
    /// Effective in-plane laminate shear modulus $G_{xy}$ [Pa].
    pub gxy: f64,
    /// Effective in-plane laminate major Poisson's ratio $\nu_{xy}$ [-].
    pub nuxy: f64,
    /// Effective in-plane laminate minor Poisson's ratio $\nu_{yx}$ [-].
    pub nuyx: f64,
    /// Effective flexural modulus $E_{x,f} = 12 / (h^3 d_{11})$ [Pa].
    pub ex_flex: f64,
    /// Effective flexural modulus $E_{y,f} = 12 / (h^3 d_{22})$ [Pa].
    pub ey_flex: f64,
    /// Effective flexural shear modulus $G_{xy,f} = 12 / (h^3 d_{66})$ [Pa].
    pub gxy_flex: f64,
    /// Resolved plies with through-thickness $z$ coordinates and stiffness matrices.
    pub plies: Vec<ResolvedPly>,
}

/// Computes the exact Classical Laminate Theory ABD stiffness matrix, transverse shear stiffness
/// $\mathbf{A}_s$ ($k_s = 5/6$), compliance matrix, and effective engineering moduli.
pub fn compute_abd(layup: &LaminateLayup) -> Result<AbdMatrix, String> {
    let eff = layup.effective_layers();
    if eff.is_empty() {
        return Err("laminate layup must contain at least one ply".into());
    }
    let mut total_thickness = 0.0;
    for (k, l) in eff.iter().enumerate() {
        if !(l.thickness > 0.0 && l.thickness.is_finite()) {
            return Err(format!("ply {k} thickness must be positive and finite"));
        }
        l.material.validate()?;
        total_thickness += l.thickness;
    }

    let mut a = [[0.0; 3]; 3];
    let mut b = [[0.0; 3]; 3];
    let mut d = [[0.0; 3]; 3];
    let mut a_s = [[0.0; 2]; 2];
    let mut areal_mass = 0.0;
    let mut plies = Vec::with_capacity(eff.len());

    let mut z = -0.5 * total_thickness + layup.offset;
    for (k, layer) in eff.into_iter().enumerate() {
        let z0 = z;
        let z1 = z + layer.thickness;
        z = z1;

        let q_local = layer.material.reduced_stiffness_q()?;
        let q_bar = transformed_stiffness_qbar(&q_local, layer.angle_deg);

        let dz1 = z1 - z0;
        let dz2 = 0.5 * (z1 * z1 - z0 * z0);
        let dz3 = (z1 * z1 * z1 - z0 * z0 * z0) / 3.0;

        for i in 0..3 {
            for j in 0..3 {
                a[i][j] += q_bar[i][j] * dz1;
                b[i][j] += q_bar[i][j] * dz2;
                d[i][j] += q_bar[i][j] * dz3;
            }
        }

        // Transverse shear stiffness with 5/6 shear correction factor (ordered [xz, yz])
        let rad = layer.angle_deg.to_radians();
        let c = rad.cos();
        let s = rad.sin();
        let q55 = layer.material.g13 * c * c + layer.material.g23 * s * s; // xz
        let q44 = layer.material.g23 * c * c + layer.material.g13 * s * s; // yz
        let q45 = (layer.material.g13 - layer.material.g23) * s * c;
        let ks = 5.0 / 6.0;
        a_s[0][0] += ks * q55 * dz1;
        a_s[0][1] += ks * q45 * dz1;
        a_s[1][0] += ks * q45 * dz1;
        a_s[1][1] += ks * q44 * dz1;

        areal_mass += layer.material.rho * dz1;

        plies.push(ResolvedPly {
            index: k,
            z_bot: z0,
            z_top: z1,
            angle_deg: layer.angle_deg,
            q_local,
            q_bar,
            material: layer.material,
        });
    }

    let mut abd = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            abd[i][j] = a[i][j];
            abd[i][j + 3] = b[i][j];
            abd[i + 3][j] = b[i][j];
            abd[i + 3][j + 3] = d[i][j];
        }
    }

    let compliance = invert_6x6(abd)?;
    let h = total_thickness;
    let h3 = h * h * h;

    let ex = 1.0 / (h * compliance[0][0]);
    let ey = 1.0 / (h * compliance[1][1]);
    let gxy = 1.0 / (h * compliance[2][2]);
    let nuxy = -compliance[0][1] / compliance[0][0];
    let nuyx = -compliance[0][1] / compliance[1][1];
    let ex_flex = 12.0 / (h3 * compliance[3][3]);
    let ey_flex = 12.0 / (h3 * compliance[4][4]);
    let gxy_flex = 12.0 / (h3 * compliance[5][5]);

    Ok(AbdMatrix {
        a,
        b,
        d,
        a_s,
        abd,
        compliance,
        total_thickness,
        areal_mass,
        ex,
        ey,
        gxy,
        nuxy,
        nuyx,
        ex_flex,
        ey_flex,
        gxy_flex,
        plies,
    })
}

/// Ply-level strain and stress state at a single $z$-station (bottom or top of a ply).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlyStationState {
    /// Through-thickness coordinate $z$ [m].
    pub z: f64,
    /// Global laminate strain $[\varepsilon_x, \varepsilon_y, \gamma_{xy}]$ [-].
    pub strain_xy: [f64; 3],
    /// Local material-axis strain $[\varepsilon_1, \varepsilon_2, \gamma_{12}]$ [-].
    pub strain_12: [f64; 3],
    /// Global laminate stress $[\sigma_x, \sigma_y, \tau_{xy}]$ [Pa].
    pub stress_xy: [f64; 3],
    /// Local material-axis stress $[\sigma_1, \sigma_2, \tau_{12}]$ [Pa].
    pub stress_12: [f64; 3],
}

/// Recovered CLT response for one ply (bottom and top surfaces).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlyState {
    pub ply_index: usize,
    pub angle_deg: f64,
    pub bottom: PlyStationState,
    pub top: PlyStationState,
}

/// Complete Classical Laminate Theory response to section loads `(N, M)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CltResponse {
    /// Applied in-plane force resultants $[N_x, N_y, N_{xy}]$ [N/m].
    pub n_force: [f64; 3],
    /// Applied bending/twisting moment resultants $[M_x, M_y, M_{xy}]$ [N·m/m].
    pub m_moment: [f64; 3],
    /// Midplane / reference-surface strains $[\varepsilon_x^0, \varepsilon_y^0, \gamma_{xy}^0]$ [-].
    pub midplane_strain: [f64; 3],
    /// Laminate curvatures $[\kappa_x, \kappa_y, \kappa_{xy}]$ [1/m].
    pub curvature: [f64; 3],
    /// Per-ply bottom and top local/global strains and stresses.
    pub plies: Vec<PlyState>,
}

/// Solves the 6×6 CLT system $\begin{bmatrix} A & B \\ B & D \end{bmatrix} \begin{bmatrix} \varepsilon^0 \\ \kappa \end{bmatrix} = \begin{bmatrix} N \\ M \end{bmatrix}$
/// and recovers bottom and top material-axis stresses and strains for every ply.
pub fn solve_clt(abd: &AbdMatrix, n_force: [f64; 3], m_moment: [f64; 3]) -> Result<CltResponse, String> {
    let rhs = [n_force[0], n_force[1], n_force[2], m_moment[0], m_moment[1], m_moment[2]];
    let sol = solve_6x6(abd.abd, rhs)?;
    let eps0 = [sol[0], sol[1], sol[2]];
    let kappa = [sol[3], sol[4], sol[5]];

    let mut plies = Vec::with_capacity(abd.plies.len());
    for ply in &abd.plies {
        let t_eps = strain_transform_matrix(ply.angle_deg);
        let eval_at = |z: f64| -> PlyStationState {
            let strain_xy = [eps0[0] + z * kappa[0], eps0[1] + z * kappa[1], eps0[2] + z * kappa[2]];
            let strain_12 = mat3_vec(&t_eps, strain_xy);
            let stress_12 = mat3_vec(&ply.q_local, strain_12);
            let stress_xy = mat3_vec(&ply.q_bar, strain_xy);
            PlyStationState { z, strain_xy, strain_12, stress_xy, stress_12 }
        };
        plies.push(PlyState {
            ply_index: ply.index,
            angle_deg: ply.angle_deg,
            bottom: eval_at(ply.z_bot),
            top: eval_at(ply.z_top),
        });
    }

    Ok(CltResponse { n_force, m_moment, midplane_strain: eps0, curvature: kappa, plies })
}

// --------------------------------------------------------------------------- Failure Criteria (Tsai-Wu, Hashin, Puck, Max Stress, Max Strain)

/// Tsai–Wu quadratic failure evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsaiWuResult {
    /// Tsai–Wu failure index $\text{FI} = F_1\sigma_1 + F_2\sigma_2 + F_{11}\sigma_1^2 + F_{22}\sigma_2^2 + F_{66}\tau_{12}^2 + 2 F_{12}\sigma_1\sigma_2$ ($\ge 1$ indicates failure).
    pub fi: f64,
    /// Exact quadratic strength ratio / reserve factor $R$ solving $A R^2 + B R = 1$ ($\le 1$ indicates failure).
    pub strength_ratio: f64,
    /// Inverse reserve factor $1 / R$ (linearly proportional to applied load).
    pub inverse_reserve_factor: f64,
    pub failed: bool,
}

/// Tsai–Hill 2D plane-stress interactive failure evaluation (sign-selected strengths $X, Y$).
///
/// $$\text{FI}_{\text{TH}} = \left(\frac{\sigma_1}{X}\right)^2 - \frac{\sigma_1\sigma_2}{X^2} + \left(\frac{\sigma_2}{Y}\right)^2 + \left(\frac{\tau_{12}}{S_{12}}\right)^2, \qquad R_{\text{TH}} = \frac{1}{\sqrt{\text{FI}_{\text{TH}}}}$$
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TsaiHillResult {
    /// Tsai–Hill failure index ($\ge 1$ indicates failure).
    pub fi: f64,
    /// Reserve factor / strength ratio $1 / \sqrt{\text{FI}_{\text{TH}}}$ ($\le 1$ indicates failure).
    pub reserve_factor: f64,
    pub failed: bool,
}

/// Hashin 2D (1980) 4-mode failure evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HashinResult {
    pub fiber_tension: f64,
    pub fiber_compression: f64,
    pub matrix_tension: f64,
    pub matrix_compression: f64,
    /// Maximum failure index across the 4 modes ($\ge 1$ indicates failure).
    pub max_fi: f64,
    /// Minimum reserve factor across all 4 modes.
    pub reserve_factor: f64,
    pub failed: bool,
}

impl HashinResult {
    /// Name of the active governing Hashin failure mode.
    pub fn dominant_mode(&self) -> &'static str {
        let pairs = [
            (self.fiber_tension, "Fiber Tension"),
            (self.fiber_compression, "Fiber Compression"),
            (self.matrix_tension, "Matrix Tension"),
            (self.matrix_compression, "Matrix Compression"),
        ];
        pairs.into_iter().max_by(|a, b| a.0.total_cmp(&b.0)).map(|x| x.1).unwrap_or("None")
    }
}

/// Inclination parameters for Puck (2002) inter-fiber failure (defaults: standard CFRP values).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PuckParams {
    /// Tensile inclination slope $p_{\perp\parallel}^{(+)}$ (CFRP typical: `0.35`, GFRP: `0.30`).
    pub p_tl_plus: f64,
    /// Compressive inclination slope $p_{\perp\parallel}^{(-)}$ (CFRP typical: `0.30`, GFRP: `0.25`).
    pub p_tl_minus: f64,
}

impl Default for PuckParams {
    fn default() -> Self {
        Self { p_tl_plus: 0.35, p_tl_minus: 0.30 }
    }
}

/// Active Puck inter-fiber failure mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PuckIffMode {
    ModeA,
    ModeB,
    ModeC,
}

/// Puck (2002) 2D plane-stress Fiber Failure (FF) and Inter-Fiber Failure (IFF Modes A/B/C) result.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PuckResult {
    /// Fiber failure stress exposure $f_{E,\text{FF}}$ ($\ge 1$ indicates failure).
    pub fiber_failure: f64,
    /// Active inter-fiber failure mode (A: transverse tension, B: moderate compression+shear, C: compression wedge).
    pub iff_mode: PuckIffMode,
    /// Inter-fiber failure stress exposure $f_{E,\text{IFF}}$ ($\ge 1$ indicates failure).
    pub iff_exposure: f64,
    /// Fracture plane inclination angle $\theta_{fp}$ [deg] (`0` for Modes A/B, $\arccos\sqrt{R_{\perp\perp}^A / (-\sigma_2)}$ for Mode C).
    pub fracture_angle_deg: f64,
    /// Maximum of FF and IFF exposures.
    pub max_exposure: f64,
    /// Reserve factor $1 / \max(f_{E,\text{FF}}, f_{E,\text{IFF}})$.
    pub reserve_factor: f64,
    pub failed: bool,
}

/// Maximum Stress failure evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaxStressResult {
    pub r_fiber: f64,
    pub r_matrix: f64,
    pub r_shear: f64,
    pub max_fi: f64,
    pub reserve_factor: f64,
    pub failed: bool,
}

/// Maximum Strain failure evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaxStrainResult {
    pub r_fiber: f64,
    pub r_matrix: f64,
    pub r_shear: f64,
    pub max_fi: f64,
    pub reserve_factor: f64,
    pub failed: bool,
}

/// Combined ply failure report across all six composite failure criteria.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlyFailureReport {
    pub tsai_wu: TsaiWuResult,
    pub tsai_hill: TsaiHillResult,
    pub hashin: HashinResult,
    pub puck: PuckResult,
    pub max_stress: MaxStressResult,
    pub max_strain: MaxStrainResult,
}

/// Evaluates Tsai–Wu, Hashin 2D, Puck 2D (default CFRP inclination parameters), Max Stress,
/// and Max Strain failure criteria for a material-axis stress `stress_12 = [sigma_1, sigma_2, tau_12]` [Pa]
/// and strain `strain_12 = [eps_1, eps_2, gamma_12]` [-].
pub fn evaluate_ply_failure(stress_12: [f64; 3], strain_12: [f64; 3], mat: &PlyMaterial) -> PlyFailureReport {
    evaluate_ply_failure_with_puck(stress_12, strain_12, mat, PuckParams::default())
}

/// Same as [`evaluate_ply_failure`] with custom [`PuckParams`].
pub fn evaluate_ply_failure_with_puck(
    stress_12: [f64; 3],
    strain_12: [f64; 3],
    mat: &PlyMaterial,
    puck_params: PuckParams,
) -> PlyFailureReport {
    let [s1, s2, t12] = stress_12;
    let [e1, e2, g12] = strain_12;
    let (xt, xc, yt, yc, s12) = (mat.xt, mat.xc, mat.yt, mat.yc, mat.s12);
    let st = mat.s23.unwrap_or(s12);

    // 1. Tsai-Wu
    let f1 = 1.0 / xt - 1.0 / xc;
    let f2 = 1.0 / yt - 1.0 / yc;
    let f11 = 1.0 / (xt * xc);
    let f22 = 1.0 / (yt * yc);
    let f66 = 1.0 / (s12 * s12);
    let f12 = -0.5 * (f11 * f22).sqrt();
    let quad = f11 * s1 * s1 + f22 * s2 * s2 + f66 * t12 * t12 + 2.0 * f12 * s1 * s2;
    let lin = f1 * s1 + f2 * s2;
    let tw_fi = quad + lin;
    let tw_sr = if quad > 1e-30 {
        let disc = (lin * lin + 4.0 * quad).max(0.0).sqrt();
        (-lin + disc) / (2.0 * quad)
    } else if lin > 1e-30 {
        1.0 / lin
    } else {
        f64::INFINITY
    };
    let tsai_wu = TsaiWuResult {
        fi: tw_fi,
        strength_ratio: tw_sr,
        inverse_reserve_factor: if tw_sr.is_finite() && tw_sr > 0.0 { 1.0 / tw_sr } else { 0.0 },
        failed: tw_fi >= 1.0,
    };

    // 1b. Tsai-Hill (sign-selected strengths X, Y)
    let x_th = if s1 >= 0.0 { xt } else { xc };
    let y_th = if s2 >= 0.0 { yt } else { yc };
    let th_fi = (s1 / x_th).powi(2) - (s1 * s2) / (x_th * x_th) + (s2 / y_th).powi(2) + (t12 / s12).powi(2);
    let tsai_hill = TsaiHillResult {
        fi: th_fi,
        reserve_factor: if th_fi > 1e-30 { 1.0 / th_fi.sqrt() } else { f64::INFINITY },
        failed: th_fi >= 1.0,
    };

    // 2. Hashin 2D (1980)
    let h_ft = if s1 >= 0.0 { (s1 / xt).powi(2) + (t12 / s12).powi(2) } else { 0.0 };
    let h_fc = if s1 < 0.0 { (-s1 / xc).powi(2) } else { 0.0 };
    let h_mt = if s2 >= 0.0 { (s2 / yt).powi(2) + (t12 / s12).powi(2) } else { 0.0 };
    let (h_mc, h_mc_rf) = if s2 < 0.0 {
        let q_mc = (s2 / (2.0 * st)).powi(2) + (t12 / s12).powi(2);
        let l_mc = ((yc / (2.0 * st)).powi(2) - 1.0) * (s2 / yc);
        let fi = q_mc + l_mc;
        let rf = if q_mc > 1e-30 {
            (-l_mc + (l_mc * l_mc + 4.0 * q_mc).max(0.0).sqrt()) / (2.0 * q_mc)
        } else if l_mc > 1e-30 {
            1.0 / l_mc
        } else {
            f64::INFINITY
        };
        (fi, rf)
    } else {
        (0.0, f64::INFINITY)
    };
    let quad_rf = |fi: f64| if fi > 1e-30 { 1.0 / fi.sqrt() } else { f64::INFINITY };
    let h_rf = quad_rf(h_ft).min(quad_rf(h_fc)).min(quad_rf(h_mt)).min(h_mc_rf);
    let h_max = h_ft.max(h_fc).max(h_mt).max(h_mc);
    let hashin = HashinResult {
        fiber_tension: h_ft,
        fiber_compression: h_fc,
        matrix_tension: h_mt,
        matrix_compression: h_mc,
        max_fi: h_max,
        reserve_factor: h_rf,
        failed: h_max >= 1.0,
    };

    // 3. Puck 2D (2002)
    let p_ff = if s1 >= 0.0 { s1 / xt } else { -s1 / xc };
    let p_plus = puck_params.p_tl_plus;
    let p_minus = puck_params.p_tl_minus;
    let r_tt_a = (s12 / (2.0 * p_minus)) * ((1.0 + 2.0 * p_minus * yc / s12).sqrt() - 1.0);
    let p_tt_minus = p_minus * r_tt_a / s12;
    let tau_21c = s12 * (1.0 + 2.0 * p_tt_minus).sqrt();

    let (iff_mode, iff_exposure, fracture_angle_deg) = if s2 >= 0.0 {
        let term = (1.0 - p_plus * yt / s12) * (s2 / yt);
        let fe = ((t12 / s12).powi(2) + term * term).sqrt() + p_plus * s2 / s12;
        (PuckIffMode::ModeA, fe, 0.0)
    } else {
        let ratio = if t12.abs() > 1e-30 { (-s2) / t12.abs() } else { f64::INFINITY };
        let boundary = r_tt_a / tau_21c;
        if ratio <= boundary {
            let fe = ((t12 * t12 + (p_minus * s2).powi(2)).sqrt() + p_minus * s2) / s12;
            (PuckIffMode::ModeB, fe.max(0.0), 0.0)
        } else {
            let fe = ((t12 / (2.0 * (1.0 + p_tt_minus) * s12)).powi(2) + (s2 / yc).powi(2)) * (yc / (-s2));
            let cos_th = (r_tt_a / (-s2)).clamp(0.0, 1.0).sqrt();
            (PuckIffMode::ModeC, fe, cos_th.acos().to_degrees())
        }
    };
    let puck_max = p_ff.max(iff_exposure);
    let puck = PuckResult {
        fiber_failure: p_ff,
        iff_mode,
        iff_exposure,
        fracture_angle_deg,
        max_exposure: puck_max,
        reserve_factor: if puck_max > 1e-30 { 1.0 / puck_max } else { f64::INFINITY },
        failed: puck_max >= 1.0,
    };

    // 4. Max Stress
    let ms_1 = if s1 >= 0.0 { s1 / xt } else { -s1 / xc };
    let ms_2 = if s2 >= 0.0 { s2 / yt } else { -s2 / yc };
    let ms_12 = t12.abs() / s12;
    let ms_max = ms_1.max(ms_2).max(ms_12);
    let max_stress = MaxStressResult {
        r_fiber: ms_1,
        r_matrix: ms_2,
        r_shear: ms_12,
        max_fi: ms_max,
        reserve_factor: if ms_max > 1e-30 { 1.0 / ms_max } else { f64::INFINITY },
        failed: ms_max >= 1.0,
    };

    // 5. Max Strain
    let e1t = xt / mat.e1;
    let e1c = xc / mat.e1;
    let e2t = yt / mat.e2;
    let e2c = yc / mat.e2;
    let g12u = s12 / mat.g12;
    let me_1 = if e1 >= 0.0 { e1 / e1t } else { -e1 / e1c };
    let me_2 = if e2 >= 0.0 { e2 / e2t } else { -e2 / e2c };
    let me_12 = g12.abs() / g12u;
    let me_max = me_1.max(me_2).max(me_12);
    let max_strain = MaxStrainResult {
        r_fiber: me_1,
        r_matrix: me_2,
        r_shear: me_12,
        max_fi: me_max,
        reserve_factor: if me_max > 1e-30 { 1.0 / me_max } else { f64::INFINITY },
        failed: me_max >= 1.0,
    };

    PlyFailureReport { tsai_wu, tsai_hill, hashin, puck, max_stress, max_strain }
}

/// Failure criterion selector for First-Ply Failure (FPF) load-factor computation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FailureCriterion {
    TsaiWu,
    TsaiHill,
    Hashin,
    Puck,
    MaxStress,
    MaxStrain,
}

fn criterion_fi_rf_mode(rep: &PlyFailureReport, criterion: FailureCriterion) -> (f64, f64, String) {
    match criterion {
        FailureCriterion::TsaiWu => (rep.tsai_wu.fi, rep.tsai_wu.strength_ratio, "Tsai-Wu".into()),
        FailureCriterion::TsaiHill => (rep.tsai_hill.fi, rep.tsai_hill.reserve_factor, "Tsai-Hill".into()),
        FailureCriterion::Hashin => (
            rep.hashin.max_fi,
            rep.hashin.reserve_factor,
            format!("Hashin {}", rep.hashin.dominant_mode()),
        ),
        FailureCriterion::Puck => {
            let m = if rep.puck.fiber_failure >= rep.puck.iff_exposure {
                "Puck FF".to_string()
            } else {
                format!("Puck IFF {:?}", rep.puck.iff_mode)
            };
            (rep.puck.max_exposure, rep.puck.reserve_factor, m)
        }
        FailureCriterion::MaxStress => (rep.max_stress.max_fi, rep.max_stress.reserve_factor, "Max Stress".into()),
        FailureCriterion::MaxStrain => (rep.max_strain.max_fi, rep.max_strain.reserve_factor, "Max Strain".into()),
    }
}

/// First-Ply Failure (FPF) summary across all plies (both top and bottom surfaces).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FpfSummary {
    pub criterion: FailureCriterion,
    /// Scaling factor applied to `(N, M)` at which the first ply fails (`< 1.0` means already failed).
    pub load_factor: f64,
    /// 0-based index of the critical ply.
    pub critical_ply: usize,
    /// Through-thickness $z$-coordinate of the critical station [m].
    pub critical_z: f64,
    /// Human-readable description of the governing failure mode.
    pub mode: String,
    /// Per-ply `(bottom_report, top_report)` failure evaluations.
    pub ply_reports: Vec<(PlyFailureReport, PlyFailureReport)>,
}

/// Computes the First-Ply Failure (FPF) load factor across every ply's bottom and top surface
/// under the selected [`FailureCriterion`].
pub fn first_ply_failure(
    resp: &CltResponse,
    abd: &AbdMatrix,
    criterion: FailureCriterion,
) -> Result<FpfSummary, String> {
    if resp.plies.len() != abd.plies.len() || resp.plies.is_empty() {
        return Err("CLT response plies do not match ABD matrix".into());
    }

    let mut best_rf = f64::INFINITY;
    let mut crit_ply = 0usize;
    let mut crit_z = 0.0f64;
    let mut crit_mode = String::from("None");
    let mut ply_reports = Vec::with_capacity(resp.plies.len());

    for (ps, rp) in resp.plies.iter().zip(&abd.plies) {
        let rep_bot = evaluate_ply_failure(ps.bottom.stress_12, ps.bottom.strain_12, &rp.material);
        let rep_top = evaluate_ply_failure(ps.top.stress_12, ps.top.strain_12, &rp.material);

        for (st, rep) in [(&ps.bottom, &rep_bot), (&ps.top, &rep_top)] {
            let (_, rf, mode) = criterion_fi_rf_mode(rep, criterion);
            if rf < best_rf {
                best_rf = rf;
                crit_ply = ps.ply_index;
                crit_z = st.z;
                crit_mode = mode;
            }
        }
        ply_reports.push((rep_bot, rep_top));
    }

    Ok(FpfSummary {
        criterion,
        load_factor: best_rf,
        critical_ply: crit_ply,
        critical_z: crit_z,
        mode: crit_mode,
        ply_reports,
    })
}

// --------------------------------------------------------------------------- Shell Section Resultants -> Ply Stress & Failure Evaluation

/// Per-ply stress and failure evaluation for one shell element.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShellPlyEval {
    /// 0-based ply index (bottom to top).
    pub ply_index: usize,
    /// Ply fiber orientation angle [deg].
    pub angle_deg: f64,
    /// Material-axis stress `[\sigma_1, \sigma_2, \tau_{12}]` [Pa] at the bottom of the ply.
    pub bottom_stress_12: [f64; 3],
    /// Material-axis stress `[\sigma_1, \sigma_2, \tau_{12}]` [Pa] at the top of the ply.
    pub top_stress_12: [f64; 3],
    /// Maximum failure index across bottom and top stations of this ply for the selected criterion.
    pub max_fi: f64,
    /// Minimum reserve factor across bottom and top stations of this ply for the selected criterion.
    pub reserve_factor: f64,
    pub failed: bool,
}

/// Complete CLT ply-by-ply evaluation for one shell element given its section resultants
/// `[Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qx, Qy]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShellElementLaminateEval {
    pub elem_index: u32,
    /// Membrane force resultants `[Nxx, Nyy, Nxy]` [N/m].
    pub n_force: [f64; 3],
    /// Bending / twisting moment resultants `[Mxx, Myy, Mxy]` [N·m/m].
    pub m_moment: [f64; 3],
    /// Transverse shear force resultants `[Qx, Qy]` [N/m].
    pub q_shear: [f64; 2],
    /// Maximum failure index across all plies in this element.
    pub max_fi: f64,
    /// Minimum reserve factor (load factor to first-ply failure) across all plies in this element.
    pub reserve_factor: f64,
    /// 0-based index of the governing critical ply.
    pub critical_ply: usize,
    /// Through-thickness coordinate $z$ [m] of the critical station.
    pub critical_z: f64,
    /// Governing failure mode description.
    pub critical_mode: String,
    /// Material-axis stress `[\sigma_1, \sigma_2, \tau_{12}]` [Pa] at the critical ply station.
    pub critical_stress_12: [f64; 3],
    pub failed: bool,
    pub plies: Vec<ShellPlyEval>,
}

/// Part-wide composite laminate failure summary evaluated from stored shell section resultants
/// (`StressTensorFrame::shell_resultants`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShellLaminateFailureResult {
    pub part: String,
    pub t: f64,
    pub criterion: FailureCriterion,
    pub elem_count: usize,
    pub ply_count: usize,
    /// Peak failure index across all shell elements and plies.
    pub max_fi: f64,
    /// Minimum reserve factor across all shell elements and plies (`< 1.0` indicates ply failure).
    pub min_reserve_factor: f64,
    /// Index of the critical shell element.
    pub critical_elem: u32,
    /// 0-based index of the critical ply within `critical_elem`.
    pub critical_ply: usize,
    /// Through-thickness $z$-coordinate [m] of the critical ply station.
    pub critical_z: f64,
    /// Dominant failure mode at the critical element/ply.
    pub critical_mode: String,
    /// Material-axis stress `[\sigma_1, \sigma_2, \tau_{12}]` [Pa] at the critical ply station.
    pub critical_stress_12: [f64; 3],
    /// Number of shell elements exceeding the criterion (`max_fi >= 1.0`).
    pub failed_elem_count: usize,
    /// Per-element maximum failure index (length == `elem_count`).
    pub elem_max_fi: Vec<f64>,
    /// Per-element minimum reserve factor (length == `elem_count`).
    pub elem_reserve_factor: Vec<f64>,
    /// Full ply-by-ply breakdown at the critical element.
    pub critical_element_eval: ShellElementLaminateEval,
    /// Optional per-element ply breakdowns (populated when `store_all_elements == true`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub elements: Vec<ShellElementLaminateEval>,
}

/// Evaluates ply-by-ply material-axis stresses `[\sigma_1, \sigma_2, \tau_{12}]`, failure index,
/// and reserve factor for a single shell element from its stored section resultants
/// `resultant = [Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qx, Qy]` using the precomputed [`AbdMatrix`]
/// compliance inverse.
pub fn evaluate_shell_resultant(
    abd: &AbdMatrix,
    resultant: [f32; 8],
    elem_index: u32,
    criterion: FailureCriterion,
) -> ShellElementLaminateEval {
    let n_force = [resultant[0] as f64, resultant[1] as f64, resultant[2] as f64];
    let m_moment = [resultant[3] as f64, resultant[4] as f64, resultant[5] as f64];
    let q_shear = [resultant[6] as f64, resultant[7] as f64];
    let rhs = [n_force[0], n_force[1], n_force[2], m_moment[0], m_moment[1], m_moment[2]];

    // [eps0; kappa] = compliance * [N; M]
    let mut sol = [0.0f64; 6];
    for row in 0..6 {
        let mut s = 0.0;
        for col in 0..6 {
            s += abd.compliance[row][col] * rhs[col];
        }
        sol[row] = s;
    }
    let eps0 = [sol[0], sol[1], sol[2]];
    let kappa = [sol[3], sol[4], sol[5]];

    let mut plies = Vec::with_capacity(abd.plies.len());
    let mut elem_max_fi = f64::NEG_INFINITY;
    let mut elem_min_rf = f64::INFINITY;
    let mut crit_ply = 0usize;
    let mut crit_z = 0.0f64;
    let mut crit_mode = String::from("None");
    let mut crit_stress_12 = [0.0f64; 3];

    for ply in &abd.plies {
        let t_eps = strain_transform_matrix(ply.angle_deg);
        let eval_z = |z: f64| -> ([f64; 3], [f64; 3], PlyFailureReport) {
            let eps_xy = [eps0[0] + z * kappa[0], eps0[1] + z * kappa[1], eps0[2] + z * kappa[2]];
            let eps_12 = mat3_vec(&t_eps, eps_xy);
            let sig_12 = mat3_vec(&ply.q_local, eps_12);
            let rep = evaluate_ply_failure(sig_12, eps_12, &ply.material);
            (sig_12, eps_12, rep)
        };

        let (bot_s12, _, rep_bot) = eval_z(ply.z_bot);
        let (top_s12, _, rep_top) = eval_z(ply.z_top);
        let (fi_bot, rf_bot, mode_bot) = criterion_fi_rf_mode(&rep_bot, criterion);
        let (fi_top, rf_top, mode_top) = criterion_fi_rf_mode(&rep_top, criterion);

        let ply_fi = fi_bot.max(fi_top);
        let ply_rf = rf_bot.min(rf_top);

        for (z, s12, fi, rf, mode) in [
            (ply.z_bot, bot_s12, fi_bot, rf_bot, mode_bot),
            (ply.z_top, top_s12, fi_top, rf_top, mode_top),
        ] {
            let more_critical = rf < elem_min_rf || ((rf - elem_min_rf).abs() <= 1e-15 && fi > elem_max_fi);
            if more_critical {
                elem_min_rf = rf;
                crit_ply = ply.index;
                crit_z = z;
                crit_mode = mode;
                crit_stress_12 = s12;
            }
            if fi > elem_max_fi {
                elem_max_fi = fi;
            }
        }

        plies.push(ShellPlyEval {
            ply_index: ply.index,
            angle_deg: ply.angle_deg,
            bottom_stress_12: bot_s12,
            top_stress_12: top_s12,
            max_fi: ply_fi,
            reserve_factor: ply_rf,
            failed: ply_fi >= 1.0,
        });
    }

    if elem_max_fi == f64::NEG_INFINITY {
        elem_max_fi = 0.0;
    }

    ShellElementLaminateEval {
        elem_index,
        n_force,
        m_moment,
        q_shear,
        max_fi: elem_max_fi,
        reserve_factor: elem_min_rf,
        critical_ply: crit_ply,
        critical_z: crit_z,
        critical_mode: crit_mode,
        critical_stress_12: crit_stress_12,
        failed: elem_max_fi >= 1.0,
        plies,
    }
}

/// Evaluates ply-by-ply composite stresses and failure indices across all shell elements stored in
/// `frame.shell_resultants` (`[Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qx, Qy]`).
///
/// Uses Rayon parallelism automatically when the shell mesh has at least `1024` elements.
pub fn evaluate_shell_frame_laminate(
    frame: &crate::result::StressTensorFrame,
    layup: &LaminateLayup,
    criterion: FailureCriterion,
    store_all_elements: bool,
) -> Result<ShellLaminateFailureResult, String> {
    if frame.shell_resultants.is_empty() {
        return Err(format!(
            "stress tensor frame for part '{}' contains no shell_resultants [Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qx, Qy]",
            frame.part
        ));
    }
    let abd = compute_abd(layup)?;
    let n_elems = frame.shell_resultants.len();

    let evals: Vec<ShellElementLaminateEval> = if n_elems >= 1024 {
        frame
            .shell_resultants
            .par_iter()
            .enumerate()
            .map(|(ei, &sr)| evaluate_shell_resultant(&abd, sr, ei as u32, criterion))
            .collect()
    } else {
        frame
            .shell_resultants
            .iter()
            .enumerate()
            .map(|(ei, &sr)| evaluate_shell_resultant(&abd, sr, ei as u32, criterion))
            .collect()
    };

    let mut max_fi = f64::NEG_INFINITY;
    let mut min_rf = f64::INFINITY;
    let mut crit_idx = 0usize;
    let mut failed_elem_count = 0usize;
    let mut elem_max_fi = Vec::with_capacity(n_elems);
    let mut elem_reserve_factor = Vec::with_capacity(n_elems);

    for (i, ev) in evals.iter().enumerate() {
        elem_max_fi.push(ev.max_fi);
        elem_reserve_factor.push(ev.reserve_factor);
        if ev.failed {
            failed_elem_count += 1;
        }
        let more_critical = ev.reserve_factor < min_rf
            || ((ev.reserve_factor - min_rf).abs() <= 1e-15 && ev.max_fi > max_fi);
        if more_critical {
            min_rf = ev.reserve_factor;
            crit_idx = i;
        }
        if ev.max_fi > max_fi {
            max_fi = ev.max_fi;
        }
    }

    let crit = evals[crit_idx].clone();
    let elements = if store_all_elements { evals } else { Vec::new() };

    Ok(ShellLaminateFailureResult {
        part: frame.part.clone(),
        t: frame.t,
        criterion,
        elem_count: n_elems,
        ply_count: abd.plies.len(),
        max_fi: if max_fi == f64::NEG_INFINITY { 0.0 } else { max_fi },
        min_reserve_factor: min_rf,
        critical_elem: crit.elem_index,
        critical_ply: crit.critical_ply,
        critical_z: crit.critical_z,
        critical_mode: crit.critical_mode.clone(),
        critical_stress_12: crit.critical_stress_12,
        failed_elem_count,
        elem_max_fi,
        elem_reserve_factor,
        critical_element_eval: crit,
        elements,
    })
}

/// Evaluates ply-by-ply composite stresses and failure indices directly from a stored
/// [`crate::run::CaseResult`]'s shell section resultants (selected by `part` and optional `frame`
/// index, defaulting to the last stored frame).
pub fn evaluate_case_shell_laminate(
    res: &crate::run::CaseResult,
    part: Option<&str>,
    frame: Option<usize>,
    layup: &LaminateLayup,
    criterion: FailureCriterion,
    store_all_elements: bool,
) -> Result<ShellLaminateFailureResult, String> {
    let stf = crate::post::select_stress_tensor_frame(res, part, frame)?;
    evaluate_shell_frame_laminate(stf, layup, criterion, store_all_elements)
}

// --------------------------------------------------------------------------- unit tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stackup_notation_parser() {
        let mat = PlyMaterial::carbon_epoxy_as4_3501_6();
        let layup = parse_stackup_notation("[0/45/-45/90]s", 0.125e-3, &mat).unwrap();
        assert!(layup.symmetric);
        let eff = layup.effective_layers();
        let angles: Vec<f64> = eff.iter().map(|l| l.angle_deg).collect();
        assert_eq!(angles, vec![0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]);
        assert!((layup.total_thickness() - 1.0e-3).abs() < 1e-12);

        // Plus/minus and repeat notation
        let pm = parse_stackup_notation("[0/±45/90]s", 0.125e-3, &mat).unwrap();
        let pm_angles: Vec<f64> = pm.effective_layers().iter().map(|l| l.angle_deg).collect();
        assert_eq!(pm_angles, vec![0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0]);

        // Odd symmetric with center bar
        let odd = parse_stackup_notation("[0/45/90_bar]s", 0.2e-3, &mat).unwrap();
        let odd_angles: Vec<f64> = odd.effective_layers().iter().map(|l| l.angle_deg).collect();
        assert_eq!(odd_angles, vec![0.0, 45.0, 90.0, 45.0, 0.0]);

        // Quasi-isotropic [0/45/-45/90]s must have Ex == Ey and B == 0
        let abd = compute_abd(&layup).unwrap();
        assert!((abd.ex - abd.ey).abs() / abd.ex < 1e-12);
        for i in 0..3 {
            for j in 0..3 {
                assert!(abd.b[i][j].abs() < 1e-9);
            }
        }
    }

    #[test]
    fn clt_nafems_r0031_laminated_strip_benchmark() {
        // NAFEMS R0031/1: 3-ply [0/90/0] simply supported laminated strip
        // Span L = 50 mm, thicknesses 0.4 / 0.2 / 0.4 mm (h = 1.0 mm), central line load q0 = 10 N/mm = 10000 N/m
        let mat = PlyMaterial::nafems_r0031();
        let layup = LaminateLayup {
            layers: vec![
                PlyLayer { thickness: 0.4e-3, angle_deg: 0.0, material: mat.clone() },
                PlyLayer { thickness: 0.2e-3, angle_deg: 90.0, material: mat.clone() },
                PlyLayer { thickness: 0.4e-3, angle_deg: 0.0, material: mat.clone() },
            ],
            symmetric: false,
            offset: 0.0,
        };
        let abd = compute_abd(&layup).unwrap();

        // Symmetric layup => B == 0
        for i in 0..3 {
            for j in 0..3 {
                assert!(abd.b[i][j].abs() < 1e-12);
            }
        }

        // Exact analytic D11, D22, D12:
        let nu21 = 0.4 * 5.0 / 100.0;
        let delta = 1.0 - 0.4 * nu21;
        let q11 = 100.0e9 / delta;
        let q22 = 5.0e9 / delta;
        let q12 = 0.4 * 5.0e9 / delta;
        let d11_exact = (0.248e-9 * q11 + 0.002e-9 * q22) / 3.0;
        let d22_exact = (0.248e-9 * q22 + 0.002e-9 * q11) / 3.0;
        let d12_exact = 0.250e-9 * q12 / 3.0;
        assert!((abd.d[0][0] - d11_exact).abs() / d11_exact < 1e-12);
        assert!((abd.d[1][1] - d22_exact).abs() / d22_exact < 1e-12);
        assert!((abd.d[0][1] - d12_exact).abs() / d12_exact < 1e-12);

        // Central bending moment Mx = q0 * L / 4 = 10000 * 0.05 / 4 = 125 N*m/m
        let q0 = 10_000.0;
        let l_span = 0.05;
        let mx = q0 * l_span / 4.0;
        let resp = solve_clt(&abd, [0.0, 0.0, 0.0], [mx, 0.0, 0.0]).unwrap();

        // Closed-form CLT curvature & midspan deflection (free edges My = 0)
        let d11_inv = d22_exact / (d11_exact * d22_exact - d12_exact * d12_exact);
        let kappa_x_exact = d11_inv * mx;
        assert!((resp.curvature[0] - kappa_x_exact).abs() / kappa_x_exact < 1e-12);

        // CLT simply-supported strip deflection w = q0 * L^3 / 48 * d11_inv
        let w_clt = q0 * l_span.powi(3) / 48.0 * abd.compliance[3][3];
        let w_exact = q0 * l_span.powi(3) / 48.0 * d11_inv;
        assert!((w_clt - w_exact).abs() / w_exact < 1e-12);

        // Equilibrium closure: integral_{-h/2}^{h/2} sigma_xy(z) dz == N and integral sigma_xy(z)*z dz == M
        let mut n_check = [0.0; 3];
        let mut m_check = [0.0; 3];
        for ps in &resp.plies {
            let z0 = ps.bottom.z;
            let z1 = ps.top.z;
            let dz = z1 - z0;
            for c in 0..3 {
                let s0 = ps.bottom.stress_xy[c];
                let s1 = ps.top.stress_xy[c];
                // Exact integral of linear function s(z) = s0 + (s1-s0)*(z-z0)/dz over [z0, z1]
                n_check[c] += 0.5 * (s0 + s1) * dz;
                m_check[c] += dz * (s0 * (2.0 * z0 + z1) + s1 * (z0 + 2.0 * z1)) / 6.0;
            }
        }
        assert!(n_check[0].abs() < 1e-8);
        assert!((m_check[0] - mx).abs() / mx < 1e-12);
        assert!(m_check[1].abs() < 1e-8);

        // Top outer 0-deg ply stress matches analytic Q11*eps_x + Q12*eps_y
        let s1_top = resp.plies[2].top.stress_12[0];
        let kappa_y_exact = -d12_exact / (d11_exact * d22_exact - d12_exact * d12_exact) * mx;
        let s1_exact = q11 * (0.5e-3 * kappa_x_exact) + q12 * (0.5e-3 * kappa_y_exact);
        assert!((s1_top - s1_exact).abs() / s1_exact < 1e-12);
    }

    #[test]
    fn failure_criteria_uniaxial_and_shear_exact_limits() {
        let mat = PlyMaterial::carbon_epoxy_as4_3501_6();

        // Pure fiber tension at exact Xt => FI = 1.0, RF = 1.0 across Tsai-Wu, Hashin, Puck, Max Stress
        let r_xt = evaluate_ply_failure([mat.xt, 0.0, 0.0], [mat.xt / mat.e1, 0.0, 0.0], &mat);
        assert!((r_xt.tsai_wu.fi - 1.0).abs() < 1e-12);
        assert!((r_xt.tsai_wu.strength_ratio - 1.0).abs() < 1e-12);
        assert!((r_xt.hashin.fiber_tension - 1.0).abs() < 1e-12);
        assert!((r_xt.puck.fiber_failure - 1.0).abs() < 1e-12);
        assert!((r_xt.max_stress.max_fi - 1.0).abs() < 1e-12);

        // Pure matrix compression at exact -Yc => FI = 1.0 across Tsai-Wu, Hashin, Puck Mode C
        let r_yc = evaluate_ply_failure([0.0, -mat.yc, 0.0], [0.0, -mat.yc / mat.e2, 0.0], &mat);
        assert!((r_yc.tsai_wu.fi - 1.0).abs() < 1e-12);
        assert!((r_yc.tsai_wu.strength_ratio - 1.0).abs() < 1e-12);
        assert!((r_yc.hashin.matrix_compression - 1.0).abs() < 1e-12);
        assert_eq!(r_yc.puck.iff_mode, PuckIffMode::ModeC);
        assert!((r_yc.puck.iff_exposure - 1.0).abs() < 1e-12);
        assert!(r_yc.puck.fracture_angle_deg > 45.0 && r_yc.puck.fracture_angle_deg < 65.0);

        // Pure in-plane shear at 0.5 * S12 => strength ratio = 2.0 across all criteria
        let r_sh = evaluate_ply_failure([0.0, 0.0, 0.5 * mat.s12], [0.0, 0.0, 0.5 * mat.s12 / mat.g12], &mat);
        assert!((r_sh.tsai_wu.strength_ratio - 2.0).abs() < 1e-12);
        assert!((r_sh.hashin.reserve_factor - 2.0).abs() < 1e-12);
        assert!((r_sh.puck.reserve_factor - 2.0).abs() < 1e-12);
        assert!((r_sh.max_stress.reserve_factor - 2.0).abs() < 1e-12);
        assert!((r_sh.max_strain.reserve_factor - 2.0).abs() < 1e-12);
    }

    #[test]
    fn first_ply_failure_scaling_linearity() {
        let mat = PlyMaterial::carbon_epoxy_as4_3501_6();
        let layup = parse_stackup_notation("[0/90]s", 0.25e-3, &mat).unwrap();
        let abd = compute_abd(&layup).unwrap();
        let resp1 = solve_clt(&abd, [100_000.0, 0.0, 0.0], [0.0; 3]).unwrap();
        let resp2 = solve_clt(&abd, [200_000.0, 0.0, 0.0], [0.0; 3]).unwrap();

        let fpf1 = first_ply_failure(&resp1, &abd, FailureCriterion::TsaiWu).unwrap();
        let fpf2 = first_ply_failure(&resp2, &abd, FailureCriterion::TsaiWu).unwrap();
        assert!((fpf1.load_factor - 2.0 * fpf2.load_factor).abs() / fpf1.load_factor < 1e-10);
        // 90-degree ply fails first in matrix tension under uniaxial Nx
        assert!(fpf1.critical_ply == 1 || fpf1.critical_ply == 2);
    }

    #[test]
    fn shell_resultants_ply_stresses_and_tsai_wu_match_exact_clt() {
        use crate::result::StressTensorFrame;

        // Symmetric cross-ply [0/90]s CFRP laminate (4 plies, 0.25 mm each, total h = 1.0 mm)
        let mat = PlyMaterial::carbon_epoxy_as4_3501_6();
        let layup = parse_stackup_notation("[0/90]s", 0.25e-3, &mat).unwrap();
        let abd = compute_abd(&layup).unwrap();

        // Two shell elements:
        //   Elem 0: mild uniaxial tension Nx = 100 kN/m
        //   Elem 1: stronger combined tension + bending Nx = 200 kN/m, Mx = 25 N*m/m
        let sr0 = [100_000.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let sr1 = [200_000.0f32, 0.0, 0.0, 25.0, 0.0, 0.0, 500.0, 0.0];
        let frame = StressTensorFrame {
            part: "CompositePanel".into(),
            t: 0.5,
            tensors: vec![[0.0; 6]; 2],
            shell_resultants: vec![sr0, sr1],
            ..Default::default()
        };

        // Closed-form CLT reference on Elem 1
        let ref_clt = solve_clt(&abd, [200_000.0, 0.0, 0.0], [25.0, 0.0, 0.0]).unwrap();
        let ref_fpf = first_ply_failure(&ref_clt, &abd, FailureCriterion::TsaiWu).unwrap();

        let eval = evaluate_shell_frame_laminate(&frame, &layup, FailureCriterion::TsaiWu, true).unwrap();
        assert_eq!(eval.elem_count, 2);
        assert_eq!(eval.ply_count, 4);
        assert_eq!(eval.critical_elem, 1);
        assert_eq!(eval.critical_ply, ref_fpf.critical_ply);
        assert!((eval.min_reserve_factor - ref_fpf.load_factor).abs() / ref_fpf.load_factor < 1e-6);

        // Verify every ply's bottom and top [sigma_1, sigma_2, tau_12] and Tsai-Wu FI against exact CLT
        let e1 = &eval.elements[1];
        let mut expected_max_fi = 0.0f64;
        for (p_got, (p_ref, (rep_bot, rep_top))) in
            e1.plies.iter().zip(ref_clt.plies.iter().zip(&ref_fpf.ply_reports))
        {
            for c in 0..3 {
                assert!(
                    (p_got.bottom_stress_12[c] - p_ref.bottom.stress_12[c]).abs()
                        <= 1e-4 * p_ref.bottom.stress_12[c].abs().max(1.0)
                );
                assert!(
                    (p_got.top_stress_12[c] - p_ref.top.stress_12[c]).abs()
                        <= 1e-4 * p_ref.top.stress_12[c].abs().max(1.0)
                );
            }
            let ref_fi = rep_bot.tsai_wu.fi.max(rep_top.tsai_wu.fi);
            expected_max_fi = expected_max_fi.max(ref_fi);
            assert!((p_got.max_fi - ref_fi).abs() < 1e-6);
        }
        assert!((eval.max_fi - expected_max_fi).abs() < 1e-6);

        // Verify Tsai-Hill exact uniaxial and biaxial formula
        let th_uniax = evaluate_ply_failure([mat.xt, 0.0, 0.0], [mat.xt / mat.e1, 0.0, 0.0], &mat).tsai_hill;
        assert!((th_uniax.fi - 1.0).abs() < 1e-12);
        assert!((th_uniax.reserve_factor - 1.0).abs() < 1e-12);
        let th_eval = evaluate_shell_frame_laminate(&frame, &layup, FailureCriterion::TsaiHill, false).unwrap();
        assert_eq!(th_eval.critical_elem, 1);
        assert!(th_eval.max_fi > 0.0 && th_eval.min_reserve_factor.is_finite());
    }
}
