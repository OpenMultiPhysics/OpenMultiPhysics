//! Model-map components for 2D frequency-domain RF waveguides (`rf_waveguide_2d`) and 2D SIMP
//! continuum compliance topology optimization (`topopt_simp_2d`):
//!
//! | Kind | Physics core | Outputs |
//! |---|---|---|
//! | `rf_waveguide_2d` | 2D FEM Helmholtz + UPML + TF/SF wave ports ([`super::rf`]) | `|S11| (dB)`, `|S21| (dB)`, `|S11|^2 + |S21|^2` passivity check, 2D complex field |
//! | `topopt_simp_2d` | 2D Q4 SIMP compliance topology optimization ([`super::topopt`]) | `compliance` iteration history, final `volume fraction`, 2D density field |
//!
//! # Governing equations (SI units)
//!
//! * **2D RF Waveguide (`rf_waveguide_2d`)** — Jin (2014) Ch. 8–9; Gedney (1996) UPML; Pozar (2011):
//!   For $\text{TE}_{m0}$ ($E_z$ polarization, $E_z = 0$ on PEC walls $y = 0, a$) or $\text{TM}_m$
//!   ($H_z$ polarization, $\partial_n H_z = 0$), with $e^{+j\omega t}$ phasor convention:
//!   $$\nabla \cdot \left(\frac{1}{\mu_r}\tilde{\mathbf{A}}\nabla E_z\right) + k_0^2 \varepsilon_{r,\text{eff}} s_x s_y E_z = 0, \qquad
//!     f_c = \frac{m c_0}{2 a \sqrt{\varepsilon_r \mu_r}}.$$
//!   Two-slice directional modal projection extracts $(S_{11}, S_{21})$. For any passive lossless
//!   dielectric discontinuity, power conservation requires $|S_{11}|^2 + |S_{21}|^2 = 1$, and a
//!   full-height slab matches the exact Fabry–Pérot analytical transfer matrix.
//!
//! * **2D SIMP Topology Optimization (`topopt_simp_2d`)** — Sigmund (2001); Andreassen et al. (2011);
//!   Lazarov & Sigmund (2011); Svanberg (1987):
//!   Minimizes structural compliance $c(\mathbf{x}) = \mathbf{F}^T\mathbf{U}(\tilde{\mathbf{x}})$
//!   subject to $\mathbf{K}(\tilde{\mathbf{x}})\mathbf{U} = \mathbf{F}$ and volume fraction
//!   $\frac{1}{N}\sum_e \tilde{x}_e \le V_f$ with modified SIMP stiffness
//!   $E_e(\tilde{x}_e) = E_{\min} + \tilde{x}_e^p (E_0 - E_{\min})$ and exact self-adjoint sensitivity
//!   $\partial c / \partial \tilde{x}_e = -p\tilde{x}_e^{p-1}(E_0 - E_{\min})\mathbf{u}_e^T\hat{\mathbf{K}}_0\mathbf{u}_e$.

use super::rf::{
    Polarization, WR90_WIDTH_M, WaveguideConfig, WaveguideRegion, cutoff_frequency,
    slab_fabry_perot_exact, solve_waveguide_single,
};
use super::topopt::{
    PlaneMode, TopOptFilter, TopOptProblem, TopOptSolver, TopOptUpdater, solve_topopt,
};
use crate::assemble::P;
use crate::library::{Cat, CompDef, Dim, Physics, choice, int, num};
use crate::model::{Component, Project, Value};
use crate::run::{CaseResult, ChannelMeta, Curve, CurveDomain};
use crate::topopt::{
    ConstraintMargin, TopOptCandidate, TopOptStudyResult, TopologySnapshot,
    extract_density_contours_2d,
};
use crate::validate::Issue;
use crate::wbm_link::FieldResult;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const RF_WAVEGUIDE_2D: &str = "rf_waveguide_2d";
pub const TOPOPT_SIMP_2D: &str = "topopt_simp_2d";

/// All RF waveguide and SIMP topology optimization component kinds.
pub const KINDS: &[&str] = &[RF_WAVEGUIDE_2D, TOPOPT_SIMP_2D];

pub const RF_POLS: &[&str] = &["TE (Ez)", "TM (Hz)"];
pub const TOPOPT_CASES: &[&str] = &["MBB Beam (half)", "Cantilever"];
pub const TOPOPT_FILTERS: &[&str] = &[
    "Cone density",
    "Cone sensitivity",
    "Helmholtz PDE density",
];
pub const TOPOPT_UPDATERS: &[&str] = &["OC (Optimality Criteria)", "MMA"];

pub fn is_rf_topopt(kind: &str) -> bool {
    KINDS.contains(&kind)
}

pub fn has_rf_topopt(p: &Project) -> bool {
    p.components.iter().any(|c| is_rf_topopt(&c.kind))
}

/// Whether the model holds only `rf_waveguide_2d` / `topopt_simp_2d` components.
pub fn rf_topopt_only(p: &Project) -> bool {
    has_rf_topopt(p) && p.components.iter().all(|c| is_rf_topopt(&c.kind))
}

/// Physics filter classification for library panels.
pub fn physics(kind: &str) -> Vec<Physics> {
    match kind {
        RF_WAVEGUIDE_2D => vec![Physics::Electric, Physics::Magnetic],
        TOPOPT_SIMP_2D => vec![Physics::Mechanics],
        _ => vec![Physics::Mechanics],
    }
}

/// Model-reference notes for `omp::docs`.
pub fn notes(kind: &str) -> &'static str {
    match kind {
        RF_WAVEGUIDE_2D => "2D frequency-domain electromagnetic rectangular waveguide solver with Uniaxial Perfectly Matched Layers (UPML) and Total-Field / Scattered-Field (TF/SF) wave-port excitation.\n\n\
- Modes: TE_m0 (E_z field, PEC side walls E_z = 0, m >= 1) and TM_m / TEM (H_z field, Neumann side walls, m >= 0).\n\
- Discontinuity: optional centered dielectric / magnetic / lossy slab of permittivity eps_r, permeability mu_r, and conductivity sigma.\n\
- Outputs: frequency-sweep curves of |S11| (dB), |S21| (dB), passivity sum |S11|^2 + |S21|^2, S21 phase (deg), analytical Fabry–Pérot comparison metrics, and a 2D mid-band complex field visualization.\n\
- Runs on its own (standalone study component).",
        TOPOPT_SIMP_2D => "2D continuum structural compliance topology optimization using Solid Isotropic Material with Penalization (SIMP) on structured Q4 finite elements.\n\n\
- Benchmarks: half-MBB beam (symmetry at x = 0, bottom-right roller, top-left downward force) and cantilever bracket (left edge clamped, mid-right downward force).\n\
- Regularization & optimizers: radial cone density filter (Bourdin 2001), cone sensitivity filter (Sigmund 2001), or Helmholtz PDE density filter (Lazarov & Sigmund 2011), updated by Optimality Criteria (OC) or Svanberg (1987) MMA.\n\
- Outputs: compliance iteration history, final volume fraction, compliance reduction ratio, and 2D physical density field x_phys.\n\
- Runs on its own (standalone study component).",
        _ => "",
    }
}

/// Library definitions for `rf_waveguide_2d` and `topopt_simp_2d`.
pub fn defs() -> Vec<CompDef> {
    vec![
        CompDef {
            kind: RF_WAVEGUIDE_2D,
            name: "RF Waveguide 2D (UPML / S-Params)",
            dim: Dim::D2,
            cat: Cat::Analysis,
            also: &[],
            icon: "RF",
            chrono: "PDE RF: 2D Helmholtz FEM + UPML + wave-port S-parameter sweep",
            description: "2D frequency-domain electromagnetic rectangular waveguide solver with UPML absorbing terminations and discrete TF/SF wave ports. Sweeps f_start..f_stop across an empty guide or centered dielectric slab (eps_r, mu_r, sigma) to compute |S11| (dB), |S21| (dB), passivity |S11|^2 + |S21|^2, cutoff frequency, and the 2D complex field distribution. Runs on its own (no connections).",
            interfaces: vec![],
            params: vec![
                num("width_a", "Broad-wall width a", "Waveguide", "m", WR90_WIDTH_M)
                    .help("Default 0.02286 m is standard X-band WR-90 (TE10 cutoff 6.557 GHz)."),
                num("length_l", "Physical length L", "Waveguide", "m", 0.06),
                choice("polarization", "Polarization", "Waveguide", RF_POLS, RF_POLS[0]),
                int("mode", "Transverse mode index m", "Waveguide", 1)
                    .help("m >= 1 for TE (Ez); m >= 0 for TM / TEM (Hz)."),
                num("slab_eps_r", "Dielectric slab ε_r", "Dielectric Slab", "-", 4.0)
                    .help("Relative permittivity of centered full-height slab (1.0 = air-filled guide)."),
                num("slab_mu_r", "Dielectric slab μ_r", "Dielectric Slab", "-", 1.0),
                num("slab_sigma", "Slab conductivity σ", "Dielectric Slab", "S/m", 0.0),
                num("slab_length", "Slab thickness d (0: empty)", "Dielectric Slab", "m", 0.010),
                num("f_start", "Sweep start frequency", "Frequency Sweep", "Hz", 8.0e9),
                num("f_stop", "Sweep stop frequency", "Frequency Sweep", "Hz", 12.0e9),
                int("n_freq", "Frequency points", "Frequency Sweep", 11),
                int("nx_phys", "Axial elements (physical region)", "Mesh & UPML", 48),
                int("ny", "Transverse elements", "Mesh & UPML", 12),
                int("pml_cells", "UPML cells per end", "Mesh & UPML", 10),
            ],
        },
        CompDef {
            kind: TOPOPT_SIMP_2D,
            name: "Topology Optimization 2D (SIMP)",
            dim: Dim::D2,
            cat: Cat::Analysis,
            also: &[],
            icon: "TOP",
            chrono: "PDE TopOpt: 2D Q4 SIMP compliance optimization (OC / MMA)",
            description: "2D continuum compliance topology optimization (SIMP) on structured Q4 elements for MBB beam and cantilever load cases. Supports cone density, cone sensitivity, and Helmholtz PDE filtering with OC or MMA updaters. Outputs compliance iteration history, final volume fraction, and the 2D physical density field. Runs on its own (no connections).",
            interfaces: vec![],
            params: vec![
                choice("load_case", "Benchmark load case", "Problem", TOPOPT_CASES, TOPOPT_CASES[0]),
                int("nx", "Elements along x", "Domain & Mesh", 30),
                int("ny", "Elements along y", "Domain & Mesh", 10),
                num("hx", "Element size hx", "Domain & Mesh", "m", 0.01),
                num("hy", "Element size hy", "Domain & Mesh", "m", 0.01),
                num("thickness", "Out-of-plane thickness", "Domain & Mesh", "m", 0.01),
                num("e0", "Solid Young's modulus E0", "Material & Load", "Pa", 200.0e9),
                num("nu", "Poisson's ratio ν", "Material & Load", "-", 0.30),
                num("load_mag", "Applied force magnitude", "Material & Load", "N", 1000.0),
                num("vol_frac", "Target volume fraction", "SIMP Optimizer", "-", 0.50),
                num("penal", "SIMP penalization p", "SIMP Optimizer", "-", 3.0),
                num("r_min", "Filter radius (elements)", "SIMP Optimizer", "-", 1.5),
                choice("filter", "Regularization filter", "SIMP Optimizer", TOPOPT_FILTERS, TOPOPT_FILTERS[0]),
                choice("updater", "Design updater", "SIMP Optimizer", TOPOPT_UPDATERS, TOPOPT_UPDATERS[0]),
                int("max_iter", "Maximum iterations", "SIMP Optimizer", 40),
            ],
        },
    ]
}

// ------------------------------------------------------------------------------------ param helpers

fn local_default(kind: &str, key: &str) -> Option<Value> {
    defs()
        .into_iter()
        .find(|d| d.kind == kind)
        .and_then(|d| d.param(key).map(|p| p.default.clone()))
}

fn p_num(p: &P<'_>, key: &str) -> Result<f64, String> {
    if p.comp.params.contains_key(key) {
        return p.num(key);
    }
    match local_default(&p.comp.kind, key) {
        Some(Value::Num(v)) => Ok(v),
        Some(Value::Int(i)) => Ok(i as f64),
        _ => p.num(key),
    }
}

fn p_int(p: &P<'_>, key: &str) -> Result<i32, String> {
    Ok(p_num(p, key)?.round() as i32)
}

fn p_choice(p: &P<'_>, key: &str) -> String {
    if p.comp.params.contains_key(key) {
        return p.choice(key);
    }
    local_default(&p.comp.kind, key)
        .map(|v| v.display())
        .unwrap_or_default()
}

// ------------------------------------------------------------------------------------ validation

pub fn validate(project: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_rf_topopt(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let err = |out: &mut Vec<Issue>, id: u32, msg: String| {
        out.push(Issue { error: true, comp: Some(id), conn: None, msg });
    };
    if !rf_topopt_only(project) {
        for c in &comps {
            err(
                out,
                c.id,
                "RF waveguide and SIMP topology optimization components run on their own: place them in a model without other component families".into(),
            );
        }
        return;
    }

    for c in comps {
        let p = P { comp: c, project, case: 0 };
        let check_pos = |out: &mut Vec<Issue>, key: &str| match p_num(&p, key) {
            Ok(v) if v.is_finite() && v > 0.0 => {}
            Ok(v) => err(out, c.id, format!("'{key}' must be positive (got {v})")),
            Err(e) => err(out, c.id, e),
        };
        let check_nonneg = |out: &mut Vec<Issue>, key: &str| match p_num(&p, key) {
            Ok(v) if v.is_finite() && v >= 0.0 => {}
            Ok(v) => err(out, c.id, format!("'{key}' must not be negative (got {v})")),
            Err(e) => err(out, c.id, e),
        };

        match c.kind.as_str() {
            RF_WAVEGUIDE_2D => {
                for k in ["width_a", "length_l", "slab_eps_r", "slab_mu_r", "f_start", "f_stop"] {
                    check_pos(out, k);
                }
                for k in ["slab_sigma", "slab_length"] {
                    check_nonneg(out, k);
                }
                let pol = p_choice(&p, "polarization");
                let mode = p_int(&p, "mode").unwrap_or(-1);
                if pol.starts_with("TE") && mode < 1 {
                    err(out, c.id, "TE (Ez) polarization requires mode index m >= 1".into());
                } else if mode < 0 {
                    err(out, c.id, "TM (Hz) polarization requires mode index m >= 0".into());
                }
                if let (Ok(f0), Ok(f1)) = (p_num(&p, "f_start"), p_num(&p, "f_stop"))
                    && !(f1 > f0)
                {
                    err(out, c.id, "'f_stop' must exceed 'f_start'".into());
                }
                if let (Ok(d), Ok(l)) = (p_num(&p, "slab_length"), p_num(&p, "length_l"))
                    && d >= 0.7 * l
                {
                    err(out, c.id, "'slab_length' must be less than 70% of physical waveguide length 'length_l' to leave wave-port clearance".into());
                }
                if p_int(&p, "n_freq").unwrap_or(0) < 2 {
                    err(out, c.id, "'n_freq' must be at least 2".into());
                }
                if p_int(&p, "nx_phys").unwrap_or(0) < 16 {
                    err(out, c.id, "'nx_phys' must be at least 16".into());
                }
                if p_int(&p, "ny").unwrap_or(0) < 4 {
                    err(out, c.id, "'ny' must be at least 4".into());
                }
                if p_int(&p, "pml_cells").unwrap_or(0) < 4 {
                    err(out, c.id, "'pml_cells' must be at least 4".into());
                }
            }
            TOPOPT_SIMP_2D => {
                for k in ["hx", "hy", "thickness", "e0", "load_mag", "r_min"] {
                    check_pos(out, k);
                }
                if p_int(&p, "nx").unwrap_or(0) < 4 || p_int(&p, "ny").unwrap_or(0) < 2 {
                    err(out, c.id, "grid requires nx >= 4 and ny >= 2".into());
                }
                if let Ok(nu) = p_num(&p, "nu")
                    && !(nu > -1.0 && nu < 0.5)
                {
                    err(out, c.id, "'nu' must lie in (-1, 0.5)".into());
                }
                if let Ok(vf) = p_num(&p, "vol_frac")
                    && !(vf > 0.02 && vf < 0.98)
                {
                    err(out, c.id, "'vol_frac' must lie in (0.02, 0.98)".into());
                }
                if let Ok(pen) = p_num(&p, "penal")
                    && !(pen >= 1.0 && pen <= 10.0)
                {
                    err(out, c.id, "'penal' must lie in [1, 10]".into());
                }
                if p_int(&p, "max_iter").unwrap_or(0) < 2 {
                    err(out, c.id, "'max_iter' must be at least 2".into());
                }
            }
            _ => {}
        }
    }
}

// ------------------------------------------------------------------------------------ execution helpers

fn push_metric(res: &mut CaseResult, comp: &str, name: impl Into<String>, value: f64, unit: &str) {
    res.metrics.push((comp.to_string(), name.into(), value, unit.to_string()));
}

fn push_scalar_channel(res: &mut CaseResult, comp: &str, name: &str, unit: &str, value: f64) {
    if res.time.is_empty() {
        res.time = vec![0.0];
    }
    let n = res.time.len();
    res.channels.push(ChannelMeta { comp: comp.into(), name: name.into(), unit: unit.into() });
    res.data.push(vec![value; n]);
}

fn push_curve(
    res: &mut CaseResult,
    comp: &str,
    name: impl Into<String>,
    x_name: &str,
    x_unit: &str,
    unit: &str,
    x: Vec<f64>,
    y: Vec<f64>,
) {
    if x.len() < 2 {
        return;
    }
    res.curves.push(Curve {
        comp: comp.into(),
        name: name.into(),
        x_name: x_name.into(),
        x_unit: x_unit.into(),
        unit: unit.into(),
        x,
        y,
        log_x: false,
        log_y: false,
        domain: CurveDomain::Other,
    });
}

// ------------------------------------------------------------------------------------ component executors

fn run_rf_waveguide(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let width_a = p_num(p, "width_a")?;
    let length_l = p_num(p, "length_l")?;
    let pol = if p_choice(p, "polarization").starts_with("TM") {
        Polarization::TmHz
    } else {
        Polarization::TeEz
    };
    let mode = p_int(p, "mode")?.max(0) as usize;
    let slab_eps_r = p_num(p, "slab_eps_r")?;
    let slab_mu_r = p_num(p, "slab_mu_r")?;
    let slab_sigma = p_num(p, "slab_sigma")?;
    let slab_len = p_num(p, "slab_length")?;
    let f_start = p_num(p, "f_start")?;
    let f_stop = p_num(p, "f_stop")?;
    let n_freq = p_int(p, "n_freq")?.clamp(2, 200) as usize;
    let nx_phys = p_int(p, "nx_phys")?.clamp(16, 400) as usize;
    let ny = p_int(p, "ny")?.clamp(4, 100) as usize;
    let pml_cells = p_int(p, "pml_cells")?.clamp(4, 32) as usize;

    let mut regions = Vec::new();
    let has_slab = slab_len > 0.0
        && ((slab_eps_r - 1.0).abs() > 1e-12
            || (slab_mu_r - 1.0).abs() > 1e-12
            || slab_sigma > 0.0);
    if has_slab {
        let x0 = 0.5 * (length_l - slab_len);
        let x1 = 0.5 * (length_l + slab_len);
        regions.push(WaveguideRegion {
            x_min: x0,
            x_max: x1,
            y_min: 0.0,
            y_max: width_a,
            eps_r: slab_eps_r,
            mu_r: slab_mu_r,
            sigma_e: slab_sigma,
        });
    }

    let cfg = WaveguideConfig {
        width: width_a,
        length: length_l,
        nx_phys,
        ny,
        pml_cells,
        pml_order: 3,
        pml_kappa: 1.0,
        polarization: pol,
        mode,
        port1_offset_cells: 5.min(nx_phys / 4).max(2),
        port2_offset_cells: 3.min(nx_phys / 4).max(2),
        regions,
    };

    let fc = cutoff_frequency(width_a, mode, 1.0, 1.0);
    let mid_idx = n_freq / 2;

    let mut freqs = Vec::with_capacity(n_freq);
    let mut s11_db = Vec::with_capacity(n_freq);
    let mut s21_db = Vec::with_capacity(n_freq);
    let mut s21_deg = Vec::with_capacity(n_freq);
    let mut passivity = Vec::with_capacity(n_freq);
    let mut mid_field = None;
    let mut mid_s21_mag = 0.0_f64;

    for i in 0..n_freq {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::run::STOPPED.into());
        }
        let f = f_start + (f_stop - f_start) * (i as f64) / ((n_freq - 1) as f64);
        let sol = solve_waveguide_single(&cfg, f)?;
        let m11 = sol.s11.norm();
        let m21 = sol.s21.norm();
        freqs.push(f);
        s11_db.push(20.0 * m11.max(1e-12).log10());
        s21_db.push(20.0 * m21.max(1e-12).log10());
        s21_deg.push(sol.s21.arg().to_degrees());
        passivity.push(m11 * m11 + m21 * m21);
        if i == mid_idx {
            mid_s21_mag = m21;
            mid_field = Some(sol);
        }
        progress((i + 1) as f32 / n_freq as f32);
    }

    let max_pass = passivity.iter().copied().fold(0.0_f64, f64::max);
    let f_mid = freqs[mid_idx];
    let (_, exact_s21) = if has_slab && slab_sigma == 0.0 {
        slab_fabry_perot_exact(f_mid, width_a, mode, slab_len, slab_eps_r, slab_mu_r, pol)
    } else {
        (super::sparse::C64::new(0.0, 0.0), super::sparse::C64::new(1.0, 0.0))
    };
    let s21_err = if slab_sigma == 0.0 {
        (mid_s21_mag - exact_s21.norm()).abs()
    } else {
        0.0
    };

    push_curve(res, comp, "|S11| (dB)", "frequency", "Hz", "dB", freqs.clone(), s11_db.clone());
    push_curve(res, comp, "|S21| (dB)", "frequency", "Hz", "dB", freqs.clone(), s21_db.clone());
    push_curve(res, comp, "|S11|^2 + |S21|^2", "frequency", "Hz", "-", freqs.clone(), passivity.clone());
    push_curve(res, comp, "arg(S21)", "frequency", "Hz", "deg", freqs, s21_deg);

    push_metric(res, comp, "cutoff frequency", fc, "Hz");
    push_metric(res, comp, "mid-band |S11|", s11_db[mid_idx], "dB");
    push_metric(res, comp, "mid-band |S21|", s21_db[mid_idx], "dB");
    push_metric(res, comp, "mid-band passivity |S11|^2+|S21|^2", passivity[mid_idx], "-");
    push_metric(res, comp, "max passivity |S11|^2+|S21|^2", max_pass, "-");
    push_metric(res, comp, "analytic |S21| error (mid-band)", s21_err, "-");

    push_scalar_channel(res, comp, "|S11| mid-band", "dB", s11_db[mid_idx]);
    push_scalar_channel(res, comp, "|S21| mid-band", "dB", s21_db[mid_idx]);
    push_scalar_channel(res, comp, "passivity mid-band", "-", passivity[mid_idx]);

    if let Some(mf) = mid_field {
        let nnx = mf.nx_total + 1;
        let nny = mf.ny + 1;
        let mut verts = Vec::with_capacity(nnx * nny);
        let mut vals = Vec::with_capacity(nnx * nny);
        for ix in 0..nnx {
            for iy in 0..nny {
                verts.push([mf.x_coords[ix] as f32, mf.y_coords[iy] as f32, 0.0]);
                let c = mf.field[ix * nny + iy];
                vals.push([c.re as f32, c.im as f32]);
            }
        }
        let mut tris = Vec::with_capacity(2 * mf.nx_total * mf.ny);
        for ix in 0..mf.nx_total {
            for iy in 0..mf.ny {
                let n00 = (ix * nny + iy) as u32;
                let n10 = ((ix + 1) * nny + iy) as u32;
                let n11 = ((ix + 1) * nny + iy + 1) as u32;
                let n01 = (ix * nny + iy + 1) as u32;
                tris.push([n00, n10, n11]);
                tris.push([n00, n11, n01]);
            }
        }
        let field_name = match pol {
            Polarization::TeEz => "electric field E_z",
            Polarization::TmHz => "magnetic field H_z",
        };
        let unit = match pol {
            Polarization::TeEz => "V/m",
            Polarization::TmHz => "A/m",
        };
        res.fields.push(FieldResult {
            comp: comp.into(),
            name: field_name.into(),
            unit: unit.into(),
            freqs: vec![mf.freq_hz],
            verts,
            tris,
            kinds: vec![0; 2 * mf.nx_total * mf.ny],
            lines: vec![
                [[0.0, 0.0, 0.0], [length_l as f32, 0.0, 0.0]],
                [[length_l as f32, 0.0, 0.0], [length_l as f32, width_a as f32, 0.0]],
                [[length_l as f32, width_a as f32, 0.0], [0.0, width_a as f32, 0.0]],
                [[0.0, width_a as f32, 0.0], [0.0, 0.0, 0.0]],
            ],
            points: vec![],
            values: vec![vals],
            ..Default::default()
        });
    }

    log(format!(
        "{comp}: waveguide a = {:.2} mm (f_c = {:.3} GHz), sweep {:.2}–{:.2} GHz: mid |S11| = {:.2} dB, |S21| = {:.2} dB, |S11|^2+|S21|^2 = {:.4}",
        width_a * 1e3,
        fc * 1e-9,
        f_start * 1e-9,
        f_stop * 1e-9,
        s11_db[mid_idx],
        s21_db[mid_idx],
        passivity[mid_idx]
    ));
    Ok(())
}

fn run_topopt_simp(
    p: &P<'_>,
    res: &mut CaseResult,
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let case_str = p_choice(p, "load_case");
    let nx = p_int(p, "nx")?.clamp(4, 240) as usize;
    let ny = p_int(p, "ny")?.clamp(2, 120) as usize;
    let hx = p_num(p, "hx")?;
    let hy = p_num(p, "hy")?;
    let hz = p_num(p, "thickness")?;
    let e0 = p_num(p, "e0")?;
    let nu = p_num(p, "nu")?;
    let load_mag = p_num(p, "load_mag")?;
    let vol_frac = p_num(p, "vol_frac")?;
    let penal = p_num(p, "penal")?;
    let r_min = p_num(p, "r_min")?;
    let max_iter = p_int(p, "max_iter")?.clamp(2, 300) as usize;

    let filter = match p_choice(p, "filter").as_str() {
        "Cone sensitivity" => TopOptFilter::ConeSensitivity,
        "Helmholtz PDE density" => TopOptFilter::HelmholtzDensity,
        _ => TopOptFilter::ConeDensity,
    };
    let updater = if p_choice(p, "updater").starts_with("MMA") {
        TopOptUpdater::Mma
    } else {
        TopOptUpdater::Oc
    };

    let mut prob = if case_str.starts_with("Cantilever") {
        TopOptProblem::cantilever_2d(nx, ny, vol_frac, r_min)
    } else {
        TopOptProblem::mbb_beam_2d(nx, ny, vol_frac, r_min)
    };
    prob.h = [hx, hy, hz];
    prob.e0 = e0;
    prob.e_min = 1.0e-9 * e0;
    prob.nu = nu;
    prob.plane = PlaneMode::PlaneStress;
    prob.penal = penal;
    prob.filter = filter;
    prob.updater = updater;
    prob.solver = TopOptSolver::Auto;
    prob.max_iter = max_iter;
    for f in &mut prob.loads {
        *f *= load_mag;
    }

    let t0 = Instant::now();
    let sol = solve_topopt(&prob)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let iters: Vec<f64> = sol.history.iter().map(|h| h.0 as f64).collect();
    let comps_hist: Vec<f64> = sol.history.iter().map(|h| h.1).collect();
    let dxs: Vec<f64> = sol.history.iter().map(|h| h.2).collect();

    let reduction = 1.0 - sol.compliance / sol.initial_compliance.max(1e-30);

    push_curve(res, comp, "compliance", "iteration", "-", "J", iters.clone(), comps_hist);
    push_curve(res, comp, "max density change", "iteration", "-", "-", iters, dxs);

    push_metric(res, comp, "initial compliance", sol.initial_compliance, "J");
    push_metric(res, comp, "final compliance", sol.compliance, "J");
    push_metric(res, comp, "compliance reduction ratio", reduction, "-");
    push_metric(res, comp, "volume fraction", sol.volume_fraction, "-");
    push_metric(res, comp, "iterations", sol.iterations as f64, "-");
    push_metric(res, comp, "final max change", sol.max_change, "-");

    push_scalar_channel(res, comp, "final compliance", "J", sol.compliance);
    push_scalar_channel(res, comp, "volume fraction", "-", sol.volume_fraction);

    // 2D element-constant physical density field x_phys on Q4 cells split into 2 triangles each
    let ne = nx * ny;
    let mut verts = Vec::with_capacity(4 * ne);
    let mut tris = Vec::with_capacity(2 * ne);
    let mut vals = Vec::with_capacity(4 * ne);
    let mut rho_rm = vec![0.0_f64; ne];
    let mut rho_col = vec![0.0_f64; ne];
    for ix in 0..nx {
        for iy in 0..ny {
            let x0 = (ix as f64 * hx) as f32;
            let x1 = ((ix + 1) as f64 * hx) as f32;
            let y0 = (iy as f64 * hy) as f32;
            let y1 = ((iy + 1) as f64 * hy) as f32;
            let base = verts.len() as u32;
            verts.extend([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]]);
            tris.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]]);
            let rho = sol.x_phys[prob.elem_idx_2d(ix, iy)];
            rho_rm[iy * nx + ix] = rho;
            rho_col[ix * ny + iy] = rho;
            vals.extend([[rho as f32, 0.0]; 4]);
        }
    }
    let lx_f64 = nx as f64 * hx;
    let ly_f64 = ny as f64 * hy;
    let bbox = ([0.0, 0.0], [lx_f64, ly_f64]);
    let final_contours =
        extract_density_contours_2d(bbox, nx, ny, &rho_col, 0.5, "structural_steel");

    let lx = lx_f64 as f32;
    let ly = ly_f64 as f32;
    let mut lines = vec![
        [[0.0, 0.0, 0.0], [lx, 0.0, 0.0]],
        [[lx, 0.0, 0.0], [lx, ly, 0.0]],
        [[lx, ly, 0.0], [0.0, ly, 0.0]],
        [[0.0, ly, 0.0], [0.0, 0.0, 0.0]],
    ];
    for poly in &final_contours {
        if poly.pts.len() < 2 {
            continue;
        }
        for w in poly.pts.windows(2) {
            lines.push([
                [w[0][0] as f32, w[0][1] as f32, 0.0],
                [w[1][0] as f32, w[1][1] as f32, 0.0],
            ]);
        }
        if poly.closed && poly.pts.len() >= 3 {
            let a = poly.pts[poly.pts.len() - 1];
            let b = poly.pts[0];
            lines.push([[a[0] as f32, a[1] as f32, 0.0], [b[0] as f32, b[1] as f32, 0.0]]);
        }
    }
    res.fields.push(FieldResult {
        comp: comp.into(),
        name: "2D density field".into(),
        unit: "-".into(),
        freqs: vec![0.0],
        verts,
        tris,
        kinds: vec![0; 2 * ne],
        lines,
        points: vec![],
        values: vec![vals],
        ..Default::default()
    });

    // Populate unified TopOptStudyResult so Design Space -> Topology Morph renders SIMP geometry,
    // smooth rho = 0.5 Marching-Squares contours, displacement overlay, and convergence history.
    let mut overlays = BTreeMap::new();
    if sol.displacements.len() == prob.ndof() {
        let mut disp_mag_rm = vec![0.0_f64; ne];
        for ix in 0..nx {
            for iy in 0..ny {
                let nodes = [
                    prob.node_idx_2d(ix, iy),
                    prob.node_idx_2d(ix + 1, iy),
                    prob.node_idx_2d(ix + 1, iy + 1),
                    prob.node_idx_2d(ix, iy + 1),
                ];
                let avg = 0.25
                    * nodes
                        .iter()
                        .map(|&n| sol.displacements[2 * n].hypot(sol.displacements[2 * n + 1]))
                        .sum::<f64>();
                disp_mag_rm[iy * nx + ix] = avg;
            }
        }
        overlays.insert("disp_mag_m".into(), disp_mag_rm);
    }

    let init_rho = vec![vol_frac; ne];
    let init_snap = TopologySnapshot {
        bbox_2d: bbox,
        grid_nx: nx,
        grid_ny: ny,
        primary_field: init_rho.clone(),
        primary_label: "physical_density".into(),
        overlay_fields: BTreeMap::new(),
        contours: extract_density_contours_2d(bbox, nx, ny, &init_rho, 0.5, "structural_steel"),
        summary_metrics: BTreeMap::from([
            ("compliance_j".into(), sol.initial_compliance),
            ("volume_fraction".into(), vol_frac),
        ]),
        mesh_3d: None,
    };
    let final_metrics = BTreeMap::from([
        ("compliance_j".into(), sol.compliance),
        ("volume_fraction".into(), sol.volume_fraction),
        ("compliance_reduction_ratio".into(), reduction),
    ]);
    let final_snap = TopologySnapshot {
        bbox_2d: bbox,
        grid_nx: nx,
        grid_ny: ny,
        primary_field: rho_rm,
        primary_label: "physical_density".into(),
        overlay_fields: overlays,
        contours: final_contours,
        summary_metrics: final_metrics.clone(),
        mesh_3d: None,
    };

    let constraints = vec![ConstraintMargin::le(
        "volume_fraction",
        sol.volume_fraction,
        vol_frac + 1e-3,
        "-",
    )];
    let max_viol = constraints
        .iter()
        .map(|c| c.violation)
        .fold(f64::NEG_INFINITY, f64::max);
    let max_violation = if max_viol.is_finite() { max_viol } else { 0.0 };
    let feasible = constraints.iter().all(ConstraintMargin::is_feasible);

    let init_cand = TopOptCandidate {
        id: 0,
        theta: Vec::new(),
        objectives: vec![sol.initial_compliance],
        constraints: Vec::new(),
        feasible: true,
        max_violation: 0.0,
        highest_stage_reached: 0,
        metrics: BTreeMap::from([
            ("compliance_j".into(), sol.initial_compliance),
            ("volume_fraction".into(), vol_frac),
        ]),
        elapsed_ms: 0.0,
        snapshot: Some(init_snap),
    };
    let final_cand = TopOptCandidate {
        id: sol.iterations.max(1),
        theta: Vec::new(),
        objectives: vec![sol.compliance],
        constraints,
        feasible,
        max_violation,
        highest_stage_reached: 0,
        metrics: final_metrics,
        elapsed_ms,
        snapshot: Some(final_snap),
    };
    let convergence_best_obj0: Vec<(usize, f64)> =
        sol.history.iter().map(|&(it, c, _)| (it, c)).collect();
    let total_evals = sol.history.len().max(2);
    res.topopt = Some(TopOptStudyResult {
        problem_name: format!("SIMP 2D ({case_str})"),
        objective_specs: vec![("compliance".into(), true, "J".into())],
        var_names: Vec::new(),
        baseline_candidate: Some(init_cand.clone()),
        candidates: vec![init_cand, final_cand],
        pareto_indices: if feasible { vec![1] } else { Vec::new() },
        best_feasible_index: feasible.then_some(1),
        convergence_best_obj0,
        stage_eval_counts: vec![total_evals],
        stage_pass_counts: vec![if feasible { total_evals } else { 0 }],
        rebuild_success_count: total_evals,
        total_evals,
        total_elapsed_ms: elapsed_ms,
        uq_report: None,
    });

    log(format!(
        "{comp}: {case_str} ({nx}x{ny}, Vf = {vol_frac:.2}, p = {penal:.1}): compliance {:.4e} -> {:.4e} J ({:.1}% reduction), Vf_end = {:.4}, {} iters",
        sol.initial_compliance,
        sol.compliance,
        100.0 * reduction,
        sol.volume_fraction,
        sol.iterations
    ));
    Ok(())
}

/// Runs every `rf_waveguide_2d` and `topopt_simp_2d` component in `project`.
pub fn run(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_rf_topopt(&c.kind)).collect();
    let n = comps.len().max(1);
    for (i, comp) in comps.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::run::STOPPED.into());
        }
        let p = P { comp, project, case };
        let mut sub = |f: f32| progress((i as f32 + f.clamp(0.0, 1.0)) / n as f32);
        match comp.kind.as_str() {
            RF_WAVEGUIDE_2D => run_rf_waveguide(&p, res, cancel, &mut sub, log)?,
            TOPOPT_SIMP_2D => run_topopt_simp(&p, res, log)?,
            _ => {}
        }
    }
    progress(1.0);
    Ok(())
}

/// Convenience standalone runner constructing an empty `CaseResult` and executing [`run`].
pub fn run_standalone(project: &Project, case: usize) -> Result<CaseResult, String> {
    let mut res = crate::run::empty_result(project, case);
    let cancel = AtomicBool::new(false);
    let mut logs = Vec::new();
    run(project, case, &mut res, &cancel, &mut |_| {}, &mut |s| logs.push(s))?;
    res.log = logs;
    Ok(res)
}
