//! Model-map components for 2D frequency-domain RF waveguides (`rf_waveguide_2d`) and 2D SIMP
//! continuum compliance topology optimization (`topopt_simp_2d`):
//!
//! | Kind | Physics core | Outputs |
//! |---|---|---|
//! | `rf_waveguide_2d` | 2D FEM Helmholtz + UPML + TF/SF wave ports ([`super::rf`]) | `|S11| (dB)`, `|S21| (dB)`, `|S11|^2 + |S21|^2` passivity check, 2D complex field |
//! | `topopt_simp_2d` | 2D Q4 SIMP compliance topology optimization ([`crate::topopt::pde_kernel`]) | `compliance` iteration history, final `volume fraction`, 2D density field |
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
//!   Wang, Lazarov & Sigmund (2011); Lazarov & Sigmund (2011); Svanberg (1987):
//!   Minimizes structural compliance $c(\mathbf{x}) = \mathbf{F}^T\mathbf{U}(\bar{\mathbf{x}})$
//!   subject to $\mathbf{K}(\bar{\mathbf{x}})\mathbf{U} = \mathbf{F}$ and volume fraction
//!   $\frac{1}{|\Omega_{\text{dom}}|}\sum_{e\in\Omega_{\text{dom}}} \bar{x}_e \le V_f$ with modified
//!   SIMP stiffness $E_e(\bar{x}_e) = E_{\min} + \bar{x}_e^p (E_0 - E_{\min})$, smoothed $\tanh$
//!   Heaviside projection continuation ($\beta: 1 \to \dots \to \beta_{\max}$), and exact adjoint
//!   sensitivity $\partial c / \partial \bar{x}_e = -p\bar{x}_e^{p-1}(E_0 - E_{\min})\mathbf{u}_e^T\hat{\mathbf{K}}_0\mathbf{u}_e$.

use super::rf::{
    Polarization, WR90_WIDTH_M, WaveguideConfig, WaveguideRegion, cutoff_frequency, slab_fabry_perot_exact,
    solve_waveguide_single,
};
use crate::topopt::pde_kernel::{
    PlaneMode, TopOptFilter, TopOptProblem, TopOptSolver, TopOptUpdater, elem_strain_energies,
    measure_non_discreteness, solve_topopt,
};
use crate::assemble::Visual;
use crate::comp_def::{Cat, CompDef, Dim, Domain, Physics, Side, interface};
use crate::geom::export_implicit::{Contour2D, extrude_contours_2d_to_mesh};
use crate::issue::Issue;
use crate::model::{Component, Project, Value};
use crate::params::P;
use crate::run::{CaseResult, ChannelMeta, Curve, CurveDomain, Snapshot};
use crate::scene::TriSurf;
use crate::topopt::map_extract::{
    build_simp_problem_from_map, extract_solid_2d_from_map, find_connected_part, is_wired_to_topopt,
};
use crate::topopt::{
    CadDomainMask2D, ConstraintMargin, TopOptAnnotation2D, TopOptCandidate, TopOptStudyResult, TopologySnapshot,
    build_surface_mesh_preview, cad_assembly_to_domain_2d, extract_density_contours_2d,
};
use crate::validate::analysis_map;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const RF_WAVEGUIDE_2D: &str = "rf_waveguide_2d";
pub const TOPOPT_SIMP_2D: &str = "topopt_simp_2d";

/// All RF waveguide and SIMP topology optimization component kinds.
pub const KINDS: &[&str] = &[RF_WAVEGUIDE_2D, TOPOPT_SIMP_2D];

pub const RF_POLS: &[&str] = &["TE (Ez)", "TM (Hz)"];
pub const TOPOPT_CASES: &[&str] = &[
    "Connected Part (from map)",
    "MBB Beam (half)",
    "Cantilever",
    "Pin-loaded Clevis Bracket",
    "L-Bracket",
    "CAD Assembly / Geometry",
];
pub const TOPOPT_FILTERS: &[&str] = &["Cone density", "Cone sensitivity", "Helmholtz PDE density"];
pub const TOPOPT_UPDATERS: &[&str] = &["OC (Optimality Criteria)", "MMA"];

pub fn is_rf_topopt(kind: &str) -> bool {
    KINDS.contains(&kind)
}

pub fn has_rf_topopt(p: &Project) -> bool {
    p.components.iter().any(|c| is_rf_topopt(&c.kind))
}

/// Whether the model is driven exclusively by `rf_waveguide_2d` components (standalone or wired to
/// waveguide/dielectric parts and port sources on the model map, without any TopOpt component).
pub fn rf_topopt_only(p: &Project) -> bool {
    analysis_map::is_dedicated_family_only(p, |k| k == RF_WAVEGUIDE_2D)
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
        RF_WAVEGUIDE_2D => {
            "2D frequency-domain electromagnetic rectangular waveguide solver with Uniaxial Perfectly Matched Layers (UPML) and Total-Field / Scattered-Field (TF/SF) wave-port excitation.\n\n\
- Modes: TE_m0 (E_z field, PEC side walls E_z = 0, m >= 1) and TM_m / TEM (H_z field, Neumann side walls, m >= 0).\n\
- Discontinuity: optional centered dielectric / magnetic / lossy slab of permittivity eps_r, permeability mu_r, and conductivity sigma.\n\
- Outputs: frequency-sweep curves of |S11| (dB), |S21| (dB), passivity sum |S11|^2 + |S21|^2, S21 phase (deg), analytical Fabry–Pérot comparison metrics, and a 2D mid-band complex field visualization.\n\
- Runs standalone or wired via its 'domain' interface to 'topopt_wave' for RF waveguide inverse design."
        }
        TOPOPT_SIMP_2D => {
            "2D continuum structural compliance topology optimization using Solid Isotropic Material with Penalization (SIMP) on structured Q4 finite elements.\n\n\
- Model-map workflow: wire 'part' to an FE Solid Part ('fe_solid') or FE Shell Part ('fe_shell') on the model map that has 'fixed_support' and 'force' (or 'pressure') components wired to its projected interfaces. Material properties (E, nu), part dimensions and out-of-plane thickness, CSG cutouts / CAD masks, supports, and loads are read directly from the connected part and its wired BCs/loads.\n\
- Additional preset/CAD load cases: half-MBB beam (mirrored full-beam preview across x = 0), cantilever bracket, pin-loaded aerospace clevis bracket, L-bracket, and arbitrary CAD Assembly / Geometry domains (`cad_asset` or the connected part's CAD link), all inheriting material, dimensions, and wired load magnitude from the connected part.\n\
- Regularization, projection & optimizers: radial cone density filter (Bourdin 2001), cone sensitivity filter (Sigmund 2001), or Helmholtz PDE density filter (Lazarov & Sigmund 2011), optional smoothed tanh Heaviside beta-continuation (Wang, Lazarov & Sigmund 2011), updated by Optimality Criteria (OC) or Svanberg (1987) MMA.\n\
- Outputs: compliance iteration history, final volume fraction, grayness M_nd, morph timeline frames, 2D engineering annotations, displacement/strain-energy overlays, and watertight 3D extruded preview mesh."
        }
        _ => "",
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `rf_waveguide_2d`.
    pub struct RfWaveguide2dParams {
        width_a: num("Broad-wall width a", "Waveguide", "m", WR90_WIDTH_M)
            .help("Default 0.02286 m is standard X-band WR-90 (TE10 cutoff 6.557 GHz)."),
        length_l: num("Physical length L", "Waveguide", "m", 0.06)
            .help("Axial propagation length L of the physical waveguide region between the UPML absorbing terminations [m]."),
        polarization: choice("Polarization", "Waveguide", RF_POLS, RF_POLS[0])
            .help("Wave polarization: TE (E_z field, PEC side walls E_z = 0, m ≥ 1) or TM / TEM (H_z field, Neumann side walls, m ≥ 0)."),
        mode: int("Transverse mode index m", "Waveguide", 1)
            .help("m >= 1 for TE (Ez); m >= 0 for TM / TEM (Hz)."),
        slab_eps_r: num("Dielectric slab ε_r", "Dielectric Slab", "-", 4.0)
            .help("Relative permittivity of centered full-height slab (1.0 = air-filled guide)."),
        slab_mu_r: num("Dielectric slab μ_r", "Dielectric Slab", "-", 1.0)
            .help("Relative magnetic permeability μ_r of the centered full-height slab (1.0 for non-magnetic dielectrics) [-]."),
        slab_sigma: num("Slab conductivity σ", "Dielectric Slab", "S/m", 0.0)
            .help("Electrical conductivity σ of the centered slab contributing ohmic loss ε_r,eff = ε_r − j σ/(ω ε₀) [S/m]."),
        slab_length: num("Slab thickness d (0: empty)", "Dielectric Slab", "m", 0.010)
            .help("Axial thickness d of the centered full-height dielectric slab (0 gives an empty guide; must be < 0.7 L for wave-port clearance) [m]."),
        f_start: num("Sweep start frequency", "Frequency Sweep", "Hz", 8.0e9)
            .help("Lowest frequency of the linear S-parameter sweep [Hz] (choose above cutoff f_c for propagating modes)."),
        f_stop: num("Sweep stop frequency", "Frequency Sweep", "Hz", 12.0e9)
            .help("Highest frequency of the linear S-parameter sweep (must exceed f_start) [Hz]."),
        n_freq: int("Frequency points", "Frequency Sweep", 11)
            .help("Number of uniformly spaced frequency samples from f_start to f_stop (clamped to [2, 200])."),
        nx_phys: int("Axial elements (physical region)", "Mesh & UPML", 48)
            .help("Number of quadrilateral finite elements along the physical waveguide length L (at least 16; aim for ≥ 10 elements per guided wavelength)."),
        ny: int("Transverse elements", "Mesh & UPML", 12)
            .help("Number of quadrilateral finite elements across the waveguide broad-wall width a (clamped to [4, 100])."),
        pml_cells: int("UPML cells per end", "Mesh & UPML", 10)
            .help("Number of Uniaxial Perfectly Matched Layer cells appended at each waveguide end to absorb outgoing waves (clamped to [4, 32])."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `topopt_simp_2d`.
    pub struct TopoptSimp2dParams {
        load_case: choice("Problem / load case", "Problem", TOPOPT_CASES, TOPOPT_CASES[0])
            .help("'Connected Part (from map)' extracts domain geometry, cutouts, supports, and loads directly from the connected fe_solid/fe_shell part and its wired BCs; other choices run named benchmark or CAD mask cases using the connected part's material, dimensions, and wired load magnitude."),
        cad_asset: text("CAD Assembly / Geometry ID", "Problem", "")
            .help("Optional AssemblyAsset or GeometryAsset name/ID used as the domain when load_case is 'CAD Assembly / Geometry' (falls back to the connected part's CAD link when empty)."),
        nx: int("Elements along x", "Domain & Mesh", 30)
            .help("Number of structured Q4 finite elements along the horizontal x direction of the 2D design domain (at least 4)."),
        ny: int("Elements along y", "Domain & Mesh", 10)
            .help("Number of structured Q4 finite elements along the vertical y direction of the 2D design domain (at least 2)."),
        hx: num("Element size hx", "Domain & Mesh", "m", 0.01)
            .help("Fallback element pitch along x; automatically overridden by Lx / nx from the connected part on the model map."),
        hy: num("Element size hy", "Domain & Mesh", "m", 0.01)
            .help("Fallback element pitch along y; automatically overridden by Ly / ny from the connected part on the model map."),
        thickness: num("Out-of-plane thickness", "Domain & Mesh", "m", 0.01)
            .help("Fallback out-of-plane thickness; automatically overridden by the connected part on the model map."),
        e0: num("Solid Young's modulus E0", "Material & Load", "Pa", 200.0e9)
            .help("Fallback solid Young's modulus; automatically overridden by E from the connected part on the model map."),
        nu: num("Poisson's ratio ν", "Material & Load", "-", 0.30)
            .help("Fallback Poisson's ratio; automatically overridden by nu from the connected part on the model map."),
        load_mag: num("Applied force magnitude", "Material & Load", "N", 1000.0)
            .help("Fallback force magnitude; automatically overridden by wired force/pressure loads on the connected part."),
        vol_frac: num("Target volume fraction", "SIMP Optimizer", "-", 0.50)
            .help("Upper bound on the mean solid material volume fraction over the active design domain, in (0.02, 0.98) [-]."),
        penal: num("SIMP penalization p", "SIMP Optimizer", "-", 3.0)
            .help("Modified SIMP stiffness exponent p in E_e = E_min + x_e^p (E_0 − E_min), in [1, 10] [-]. Standard value p = 3 penalizes intermediate gray densities."),
        r_min: num("Filter radius (elements)", "SIMP Optimizer", "-", 1.5)
            .help("Minimum feature length-scale filter radius measured in element widths to prevent checkerboarding and mesh dependence [-]."),
        heaviside_beta: num("Heaviside sharpness β_max (0: off)", "SIMP Optimizer", "-", 16.0)
            .help("Maximum sharpness β for smoothed tanh Heaviside continuation (0 disables projection; 8–32 yields crisp 0/1 struts)."),
        filter: choice("Regularization filter", "SIMP Optimizer", TOPOPT_FILTERS, TOPOPT_FILTERS[0])
            .help("Spatial regularization scheme: radial cone density filter, cone sensitivity filter, or Helmholtz PDE density filter."),
        updater: choice("Design updater", "SIMP Optimizer", TOPOPT_UPDATERS, TOPOPT_UPDATERS[0])
            .help("Density update algorithm: Optimality Criteria (OC, fast for single-constraint compliance) or Svanberg's Method of Moving Asymptotes (MMA)."),
        max_iter: int("Maximum iterations", "SIMP Optimizer", 40)
            .help("Maximum number of SIMP topology optimization iterations (at least 2)."),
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
            description: "2D frequency-domain electromagnetic rectangular waveguide solver with UPML absorbing terminations and discrete TF/SF wave ports. Sweeps f_start..f_stop across an empty guide or centered dielectric slab (eps_r, mu_r, sigma) to compute |S11| (dB), |S21| (dB), passivity |S11|^2 + |S21|^2, cutoff frequency, and the 2D complex field distribution. Wire 'part' to the waveguide/dielectric slab geometry, 'port' to an electrical excitation source, or 'domain' to a Wave Inverse Design TopOpt ('topopt_wave') study (also runs standalone).",
            interfaces: vec![
                interface("part", Domain::Mech, false, Side::Left),
                interface("port", Domain::Electric, false, Side::Bottom),
                interface("domain", Domain::Magnetic, true, Side::Right),
            ],
            params: RfWaveguide2dParams::param_defs(),
        },
        CompDef {
            kind: TOPOPT_SIMP_2D,
            name: "Topology Optimization 2D (SIMP)",
            dim: Dim::D2,
            cat: Cat::Analysis,
            also: &[],
            icon: "TOP",
            chrono: "PDE TopOpt: 2D Q4 SIMP compliance optimization (OC / MMA + Heaviside)",
            description: "2D continuum compliance topology optimization (SIMP) on structured Q4 elements. Wire 'part' to an FE Solid Part ('fe_solid') or FE Shell Part ('fe_shell') that has 'fixed_support' and 'force' (or 'pressure') components wired to its projected interfaces; material (E, nu), part dimensions/thickness, cutouts/CAD masks, supports, and loads are read directly from the connected part and its wired BCs/loads. Also supports preset benchmark and CAD Assembly / Geometry load cases, cone/Helmholtz filtering, smoothed Heaviside β-continuation, OC or MMA updaters, engineering annotations, and 3D extruded solid output.",
            interfaces: vec![interface("part", Domain::Mech, false, Side::Left)],
            params: TopoptSimp2dParams::param_defs(),
        },
    ]
}

// ------------------------------------------------------------------------------------ param helpers

fn local_default(kind: &str, key: &str) -> Option<Value> {
    defs().into_iter().find(|d| d.kind == kind).and_then(|d| d.param(key).map(|p| p.default.clone()))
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
    local_default(&p.comp.kind, key).map(|v| v.display()).unwrap_or_default()
}

fn p_text(p: &P<'_>, key: &str) -> String {
    if p.comp.params.contains_key(key) {
        return p.text(key).trim().to_string();
    }
    local_default(&p.comp.kind, key).map(|v| v.display().trim().to_string()).unwrap_or_default()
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
                if !is_wired_to_topopt(project, c.id) && !rf_topopt_only(project) {
                    out.push(Issue {
                        error: false,
                        comp: Some(c.id),
                        conn: None,
                        msg: "RF waveguide coexists with other physics and will run as a companion standalone analysis (outputs merged into the case result)".into(),
                    });
                }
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
                let connected_part = find_connected_part(project, c.id, "part", &["fe_solid", "fe_shell"]);
                let case_str = p_choice(&p, "load_case");
                let uses_map_bcs = case_str == TOPOPT_CASES[0] || case_str.starts_with("Connected");
                match connected_part {
                    None => {
                        err(
                            out,
                            c.id,
                            "is not connected: wire its 'part' interface to an FE Solid Part or FE Shell Part on the model map".into(),
                        );
                    }
                    Some(part) => {
                        if uses_map_bcs {
                            let ext = extract_solid_2d_from_map(project, 0, part, 8, 4);
                            if ext.supports.is_empty() {
                                err(
                                    out,
                                    c.id,
                                    format!(
                                        "connected part '{}' has no supports wired to it: wire at least one 'fixed_support' component to its projected interfaces",
                                        part.name
                                    ),
                                );
                            }
                            if ext.forces.is_empty() {
                                err(
                                    out,
                                    c.id,
                                    format!(
                                        "connected part '{}' has no loads wired to it: wire at least one 'force' or 'pressure' component to its projected interfaces",
                                        part.name
                                    ),
                                );
                            }
                        }
                    }
                }
                for k in ["hx", "hy", "thickness", "e0", "load_mag", "r_min"] {
                    check_pos(out, k);
                }
                check_nonneg(out, "heaviside_beta");
                if let Ok(hb) = p_num(&p, "heaviside_beta")
                    && hb > 256.0
                {
                    err(out, c.id, "'heaviside_beta' must lie in [0, 256]".into());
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
                let cad_id = p_text(&p, "cad_asset");
                let part_has_cad = connected_part
                    .is_some_and(|part| part.cad_link.as_ref().is_some_and(|l| !l.assembly_id.is_empty()));
                if case_str.starts_with("CAD") && cad_id.is_empty() && !part_has_cad {
                    err(
                        out,
                        c.id,
                        "load_case 'CAD Assembly / Geometry' requires 'cad_asset' (AssemblyAsset or GeometryAsset name/ID) or a CAD-linked connected part".into(),
                    );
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
    let rp = RfWaveguide2dParams::try_read(p)?;
    let mut width_a = rp.width_a;
    let mut length_l = rp.length_l;
    let pol = if rp.polarization.starts_with("TM") { Polarization::TmHz } else { Polarization::TeEz };
    let mode = rp.mode.max(0) as usize;
    let mut slab_eps_r = rp.slab_eps_r;
    let mut slab_mu_r = rp.slab_mu_r;
    let mut slab_sigma = rp.slab_sigma;
    let mut slab_len = rp.slab_length;

    // Extract waveguide and/or dielectric slab geometry & permittivity from connected parts on 'part'
    let parts = analysis_map::connected_by_kinds(p.project, p.comp.id, &["part"], &["fe_solid", "fe_shell", "body"]);
    // First pass: waveguide cavity geometry so `length_l` is settled before filtering dielectric slabs.
    let mut slab_parts = Vec::new();
    for part in &parts {
        let nm = part.name.to_ascii_lowercase();
        let eps_opt = analysis_map::eval_part_material(p.project, p.case, part, "eps_r").filter(|v| *v > 0.0);
        let is_slab = nm.contains("slab") || nm.contains("dielectric") || eps_opt.is_some_and(|e| e > 1.01);
        if is_slab {
            slab_parts.push((part, eps_opt));
        } else if let Some([bx, by, _]) = analysis_map::part_bbox_dims(p.project, p.case, part) {
            if !analysis_map::is_param_driven(p.comp, "length_l") && bx > 1e-4 {
                length_l = bx;
            }
            if !analysis_map::is_param_driven(p.comp, "width_a") && by > 1e-4 {
                // Hollow metallic waveguide walls (outer Box minus inner bore Box) guide the wave
                // inside the subtracted bore width rather than the outer metal shell width.
                let bore_y = part.geom.as_ref().and_then(|gr| p.project.geometry(gr.asset_id)).and_then(|asset| {
                    let env = analysis_map::param_env(p.project, p.case);
                    asset.features.iter().find_map(|f| {
                        if f.enabled
                            && matches!(f.op, crate::geom::BoolOpOrMod::Subtract)
                            && let crate::geom::GeomOp::Box { size, .. } = &f.shape
                            && let Ok(sy) = size[1].eval_unit(&env, "m")
                            && sy.abs() > 1e-4
                            && sy.abs() < by
                        {
                            Some(sy.abs())
                        } else {
                            None
                        }
                    })
                });
                width_a = bore_y.unwrap_or(by);
            }
        }
    }
    for (part, eps_opt) in slab_parts {
        if let Some(er) = eps_opt
            && !analysis_map::is_param_driven(p.comp, "slab_eps_r")
        {
            slab_eps_r = er;
        }
        if !analysis_map::is_param_driven(p.comp, "slab_mu_r")
            && let Some(mr) = analysis_map::eval_part_material(p.project, p.case, part, "mu_r")
            && mr > 0.0
        {
            slab_mu_r = mr;
        }
        if !analysis_map::is_param_driven(p.comp, "slab_sigma")
            && let Some(sg) = analysis_map::eval_part_material(p.project, p.case, part, "sigma_el")
            && sg >= 0.0
        {
            slab_sigma = sg;
        }
        if !analysis_map::is_param_driven(p.comp, "slab_length")
            && let Some([bx, _, _]) = analysis_map::part_bbox_dims(p.project, p.case, part)
            && bx > 1e-5
            && bx < 0.7 * length_l
        {
            slab_len = bx;
        }
    }
    let f_start = rp.f_start;
    let f_stop = rp.f_stop;
    let n_freq = rp.n_freq.clamp(2, 200) as usize;
    let nx_phys = rp.nx_phys.clamp(16, 400) as usize;
    let ny = rp.ny.clamp(4, 100) as usize;
    let pml_cells = rp.pml_cells.clamp(4, 32) as usize;

    let mut regions = Vec::new();
    let has_slab =
        slab_len > 0.0 && ((slab_eps_r - 1.0).abs() > 1e-12 || (slab_mu_r - 1.0).abs() > 1e-12 || slab_sigma > 0.0);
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

    // Scale PML depth to at least 0.65 * lambda_max so WR-90 passivity ripple stays <= 1.0005.
    let lam_max = crate::rf::materials::C0 / f_start.max(1.0);
    let dx_phys = length_l / nx_phys as f64;
    let min_pml = ((0.65 * lam_max / dx_phys).ceil() as usize).clamp(10, 32);
    let pml_cells_eff = pml_cells.max(min_pml);

    let cfg = WaveguideConfig {
        width: width_a,
        length: length_l,
        nx_phys,
        ny,
        pml_cells: pml_cells_eff,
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
    let max_field_frames = 64usize;
    let frame_stride = (n_freq + max_field_frames - 1) / max_field_frames;

    let mut freqs = Vec::with_capacity(n_freq);
    let mut s11_db = Vec::with_capacity(n_freq);
    let mut s21_db = Vec::with_capacity(n_freq);
    let mut s11_deg = Vec::with_capacity(n_freq);
    let mut s21_deg = Vec::with_capacity(n_freq);
    let mut s_mats = Vec::with_capacity(n_freq);
    let mut passivity = Vec::with_capacity(n_freq);
    let mut field_nodes: Option<Vec<[f32; 2]>> = None;
    let mut field_tris: Option<Vec<[u32; 3]>> = None;
    let mut mag_frames: Vec<crate::pde::field2d::PdeFrame> = Vec::new();
    let mut re_frames: Vec<crate::pde::field2d::PdeFrame> = Vec::new();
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
        s11_deg.push(sol.s11.arg().to_degrees());
        s21_deg.push(sol.s21.arg().to_degrees());
        // Waveguide S-parameters are normalized to the frequency-dependent modal impedance Z_mode(f).
        // Stored z0 = 50.0 is a nominal reference so Touchstone headers emit `R 50` for unitless S-data.
        s_mats.push(crate::rf::network::NPortMatrix {
            n_ports: 2,
            data: vec![sol.s11, sol.s21, sol.s21, sol.s11],
            z0: vec![50.0, 50.0],
        });
        passivity.push(m11 * m11 + m21 * m21);
        if i == mid_idx {
            mid_s21_mag = m21;
        }
        if i % frame_stride == 0 || i == mid_idx || i + 1 == n_freq {
            let nnx = sol.nx_total + 1;
            let nny = sol.ny + 1;
            if field_nodes.is_none() {
                let mut nodes = Vec::with_capacity(nnx * nny);
                for ix in 0..nnx {
                    for iy in 0..nny {
                        nodes.push([sol.x_coords[ix] as f32, sol.y_coords[iy] as f32]);
                    }
                }
                let mut tris = Vec::with_capacity(2 * sol.nx_total * sol.ny);
                for ix in 0..sol.nx_total {
                    for iy in 0..sol.ny {
                        let n00 = (ix * nny + iy) as u32;
                        let n10 = ((ix + 1) * nny + iy) as u32;
                        let n11 = ((ix + 1) * nny + iy + 1) as u32;
                        let n01 = (ix * nny + iy + 1) as u32;
                        tris.push([n00, n10, n11]);
                        tris.push([n00, n11, n01]);
                    }
                }
                field_nodes = Some(nodes);
                field_tris = Some(tris);
            }
            let mut mag_vals = Vec::with_capacity(nnx * nny);
            let mut re_vals = Vec::with_capacity(nnx * nny);
            for ix in 0..nnx {
                for iy in 0..nny {
                    let c = sol.field[ix * nny + iy];
                    mag_vals.push(c.norm() as f32);
                    re_vals.push(c.re as f32);
                }
            }
            let label = format!("{:.3} GHz", f * 1e-9);
            mag_frames.push(crate::pde::field2d::PdeFrame { t: f, label: label.clone(), values: mag_vals });
            re_frames.push(crate::pde::field2d::PdeFrame { t: f, label, values: re_vals });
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
    let s21_err = if slab_sigma == 0.0 { (mid_s21_mag - exact_s21.norm()).abs() } else { 0.0 };

    push_curve(res, comp, "|S11| (dB)", "frequency", "Hz", "dB", freqs.clone(), s11_db.clone());
    push_curve(res, comp, "|S21| (dB)", "frequency", "Hz", "dB", freqs.clone(), s21_db.clone());
    push_curve(res, comp, "|S11|^2 + |S21|^2", "frequency", "Hz", "-", freqs.clone(), passivity.clone());
    push_curve(res, comp, "arg(S11)", "frequency", "Hz", "deg", freqs.clone(), s11_deg.clone());
    push_curve(res, comp, "arg(S21)", "frequency", "Hz", "deg", freqs.clone(), s21_deg.clone());

    crate::rf::comps::push_s_matrix_spectra(res, comp, &freqs, &s_mats, 50.0);
    res.spectra.push(crate::wbm_link::Spectrum {
        comp: comp.into(),
        name: "|S11|^2 + |S21|^2".into(),
        unit: "-".into(),
        freq: freqs,
        data: passivity.clone(),
    });

    push_metric(res, comp, "cutoff frequency", fc, "Hz");
    push_metric(res, comp, "mid-band |S11|", s11_db[mid_idx], "dB");
    push_metric(res, comp, "mid-band |S21|", s21_db[mid_idx], "dB");
    push_metric(res, comp, "mid-band passivity |S11|^2+|S21|^2", passivity[mid_idx], "-");
    push_metric(res, comp, "max passivity |S11|^2+|S21|^2", max_pass, "-");
    push_metric(res, comp, "analytic |S21| error (mid-band)", s21_err, "-");

    if let (Some(nodes), Some(tris)) = (field_nodes, field_tris) {
        let outline = vec![
            [[0.0, 0.0], [length_l as f32, 0.0]],
            [[length_l as f32, 0.0], [length_l as f32, width_a as f32]],
            [[length_l as f32, width_a as f32], [0.0, width_a as f32]],
            [[0.0, width_a as f32], [0.0, 0.0]],
        ];
        let (mag_name, re_name, unit) = match pol {
            Polarization::TeEz => ("|E_z|", "Re(E_z)", "V/m"),
            Polarization::TmHz => ("|H_z|", "Re(H_z)", "A/m"),
        };
        res.pde_fields.push(crate::pde::field2d::PdeFieldViz {
            comp: comp.into(),
            field: mag_name.into(),
            unit: unit.into(),
            axis: "f".into(),
            nodes: nodes.clone(),
            tris: tris.clone(),
            outline: outline.clone(),
            frames: mag_frames,
        });
        res.pde_fields.push(crate::pde::field2d::PdeFieldViz {
            comp: comp.into(),
            field: re_name.into(),
            unit: unit.into(),
            axis: "f".into(),
            nodes,
            tris,
            outline,
            frames: re_frames,
        });
    }

    log(format!(
        "{comp}: waveguide a = {:.2} mm (f_c = {:.3} GHz), sweep {:.2}–{:.2} GHz: mid |S11| = {:.2} dB, |S21| = {:.2} dB, |S11|^2+|S21|^2 = {:.4} (modal-normalized; Touchstone R = 50 Ohm is nominal)",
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

fn col_to_row_major(nx: usize, ny: usize, col: &[f64]) -> Vec<f64> {
    let mut rm = vec![0.0_f64; nx * ny];
    for ix in 0..nx {
        for iy in 0..ny {
            rm[iy * nx + ix] = col[ix * ny + iy];
        }
    }
    rm
}

fn mirror_mbb_col_major(nx: usize, ny: usize, half_col: &[f64]) -> Vec<f64> {
    let mut full = vec![0.0_f64; 2 * nx * ny];
    for ix_full in 0..(2 * nx) {
        let ix_half = if ix_full < nx { nx - 1 - ix_full } else { ix_full - nx };
        for iy in 0..ny {
            full[ix_full * ny + iy] = half_col[ix_half * ny + iy];
        }
    }
    full
}

fn push_static_3d_visual(res: &mut CaseResult, comp_id: u32, mesh: &crate::topopt::SurfaceMeshPreview) {
    if mesh.verts.is_empty() || mesh.tris.is_empty() {
        return;
    }
    let reach =
        mesh.verts.iter().map(|p| ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) as f64).sqrt()).fold(0.02_f64, f64::max);
    if res.frames.is_empty() {
        res.frames.push(Snapshot { t: 0.0, ..Default::default() });
    }
    let body_id = res.frames[0].bodies.len() as i32;
    res.frames[0].bodies.push([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    res.visuals.push(Visual::Body {
        id: body_id,
        comp: comp_id,
        shape: 4,
        dims: [reach; 3],
        offset: [0.0; 3],
        color: [mesh.color[0], mesh.color[1], mesh.color[2]],
        name: mesh.label.clone(),
        surf: Some(Arc::new(TriSurf { verts: mesh.verts.clone(), tris: mesh.tris.clone() })),
    });
    let scene_extent = (2.2 * reach).max(0.05_f64);
    if res.visuals.len() == 1 {
        res.size = scene_extent;
    } else {
        res.size = res.size.max(scene_extent);
    }
}

fn domain_vol_frac(x_phys: &[f64], passive: Option<&[Option<bool>]>) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for (i, &xp) in x_phys.iter().enumerate() {
        if passive.and_then(|m| m.get(i)) != Some(&Some(false)) {
            sum += xp;
            count += 1;
        }
    }
    if count == 0 { 0.0 } else { sum / count as f64 }
}

fn build_annotations_2d(
    case_str: &str,
    is_mbb: bool,
    nx: usize,
    ny: usize,
    hx: f64,
    hy: f64,
    x_orig: f64,
    y_orig: f64,
    load_mag: f64,
    cad_mask: Option<&CadDomainMask2D>,
) -> Vec<TopOptAnnotation2D> {
    let lx = nx as f64 * hx;
    let ly = ny as f64 * hy;
    let h_mean = 0.5 * (hx + hy);
    let mut anns = Vec::new();
    if is_mbb {
        anns.push(TopOptAnnotation2D::SymmetryAxis { a: [0.0, 0.0], b: [0.0, ly], label: "Symmetry x = 0".into() });
        anns.push(TopOptAnnotation2D::ForceArrow {
            origin: [0.0, ly],
            dir: [0.0, -1.0],
            label: format!("F = {load_mag:.0} N"),
        });
        anns.push(TopOptAnnotation2D::FixedEdge {
            a: [-lx, 0.0],
            b: [-lx + 2.0 * hx, 0.0],
            label: "Roller u_y = 0".into(),
        });
        anns.push(TopOptAnnotation2D::FixedEdge {
            a: [lx - 2.0 * hx, 0.0],
            b: [lx, 0.0],
            label: "Roller u_y = 0".into(),
        });
    } else if case_str.starts_with("Cantilever") {
        anns.push(TopOptAnnotation2D::FixedEdge {
            a: [x_orig, y_orig],
            b: [x_orig, y_orig + ly],
            label: "Fixed u_x = u_y = 0".into(),
        });
        anns.push(TopOptAnnotation2D::ForceArrow {
            origin: [x_orig + lx, y_orig + 0.5 * ly],
            dir: [0.0, -1.0],
            label: format!("F = {load_mag:.0} N"),
        });
    } else if case_str.contains("Clevis") {
        let r_bolt = (0.085 * ny as f64).clamp(1.0, 0.14 * ny as f64);
        let r_bolt_ring = (0.19 * ny as f64).max(r_bolt + 1.2);
        let r_pin = (0.135 * ny as f64).clamp(1.2, 0.20 * ny as f64);
        let r_pin_ring = (0.26 * ny as f64).max(r_pin + 1.5);
        anns.push(TopOptAnnotation2D::PinHole {
            center: [x_orig + 0.14 * lx, y_orig + 0.25 * ly],
            radius: r_bolt * h_mean,
            keep_in_radius: Some(r_bolt_ring * h_mean),
            label: "Bolt 1 (fixed)".into(),
        });
        anns.push(TopOptAnnotation2D::PinHole {
            center: [x_orig + 0.14 * lx, y_orig + 0.75 * ly],
            radius: r_bolt * h_mean,
            keep_in_radius: Some(r_bolt_ring * h_mean),
            label: "Bolt 2 (fixed)".into(),
        });
        let pin_c = [x_orig + 0.85 * lx, y_orig + 0.50 * ly];
        anns.push(TopOptAnnotation2D::PinHole {
            center: pin_c,
            radius: r_pin * h_mean,
            keep_in_radius: Some(r_pin_ring * h_mean),
            label: "Load pin".into(),
        });
        anns.push(TopOptAnnotation2D::ForceArrow {
            origin: [pin_c[0], pin_c[1] - r_pin * h_mean],
            dir: [0.0, -1.0],
            label: format!("F = {load_mag:.0} N"),
        });
    } else if case_str.contains("L-Bracket") || case_str.contains("L-bracket") {
        let cut_x = ((0.4 * nx as f64).round() as usize).clamp(2, nx.saturating_sub(2).max(2));
        let cut_y = ((0.4 * ny as f64).round() as usize).clamp(2, ny.saturating_sub(2).max(2));
        let cut_x_m = x_orig + cut_x as f64 * hx;
        let cut_y_m = y_orig + cut_y as f64 * hy;
        anns.push(TopOptAnnotation2D::FixedEdge {
            a: [x_orig, y_orig + ly],
            b: [cut_x_m, y_orig + ly],
            label: "Clamped top".into(),
        });
        anns.push(TopOptAnnotation2D::PortZone {
            min: [cut_x_m, cut_y_m],
            max: [x_orig + lx, y_orig + ly],
            label: "Void cutout".into(),
            color: [125, 135, 150, 72],
        });
        anns.push(TopOptAnnotation2D::ForceArrow {
            origin: [x_orig + lx, y_orig + ((cut_y / 2) as f64 + 0.5) * hy],
            dir: [0.0, -1.0],
            label: format!("F = {load_mag:.0} N"),
        });
    } else if let Some(mask) = cad_mask {
        if !mask.fixed_cells.is_empty() {
            let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for &(ix, iy) in &mask.fixed_cells {
                x0 = x0.min(x_orig + ix as f64 * hx);
                x1 = x1.max(x_orig + (ix + 1) as f64 * hx);
                y0 = y0.min(y_orig + iy as f64 * hy);
                y1 = y1.max(y_orig + (iy + 1) as f64 * hy);
            }
            anns.push(TopOptAnnotation2D::PortZone {
                min: [x0, y0],
                max: [x1, y1],
                label: "CAD fixed mount".into(),
                color: [70, 150, 220, 75],
            });
        }
        if !mask.load_cells.is_empty() {
            let cx = mask.load_cells.iter().map(|&(ix, _)| ix as f64 + 0.5).sum::<f64>() / mask.load_cells.len() as f64;
            let cy = mask.load_cells.iter().map(|&(_, iy)| iy as f64 + 0.5).sum::<f64>() / mask.load_cells.len() as f64;
            anns.push(TopOptAnnotation2D::ForceArrow {
                origin: [x_orig + cx * hx, y_orig + cy * hy],
                dir: [0.0, -1.0],
                label: format!("F = {load_mag:.0} N"),
            });
        }
    }
    anns
}

fn push_quad_scalar_field(
    res: &mut CaseResult,
    comp: &str,
    name: &str,
    unit: &str,
    nx: usize,
    ny: usize,
    x_orig: f64,
    y_orig: f64,
    hx: f64,
    hy: f64,
    col_vals: &[f64],
    lines: Vec<[[f32; 3]; 2]>,
) {
    let ne = nx * ny;
    let mut nodes_2d = Vec::with_capacity(4 * ne);
    let mut tris = Vec::with_capacity(2 * ne);
    let mut vals = Vec::with_capacity(4 * ne);
    for ix in 0..nx {
        for iy in 0..ny {
            let x0 = (x_orig + ix as f64 * hx) as f32;
            let x1 = (x_orig + (ix + 1) as f64 * hx) as f32;
            let y0 = (y_orig + iy as f64 * hy) as f32;
            let y1 = (y_orig + (iy + 1) as f64 * hy) as f32;
            let base = nodes_2d.len() as u32;
            nodes_2d.extend([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]);
            tris.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]]);
            let v = col_vals[ix * ny + iy] as f32;
            vals.extend([v; 4]);
        }
    }
    let outline: Vec<[[f32; 2]; 2]> = lines.iter().map(|l| [[l[0][0], l[0][1]], [l[1][0], l[1][1]]]).collect();
    res.pde_fields.push(crate::pde::field2d::PdeFieldViz {
        comp: comp.into(),
        field: name.into(),
        unit: unit.into(),
        axis: String::new(),
        nodes: nodes_2d,
        tris,
        outline,
        frames: vec![crate::pde::field2d::PdeFrame { t: 0.0, label: String::new(), values: vals }],
    });
}

fn run_topopt_simp(p: &P<'_>, res: &mut CaseResult, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let tp = TopoptSimp2dParams::try_read(p)?;
    let case_str = tp.load_case;
    let cad_id = tp.cad_asset.trim().to_string();
    let nx_req = tp.nx.clamp(4, 240) as usize;
    let ny_req = tp.ny.clamp(2, 120) as usize;
    let mut hx = tp.hx;
    let mut hy = tp.hy;
    let mut hz = tp.thickness;
    let mut e0 = tp.e0;
    let mut nu = tp.nu;
    let mut load_mag = tp.load_mag;
    let vol_frac = tp.vol_frac;
    let penal = tp.penal;
    let r_min = tp.r_min;
    let heaviside_beta = tp.heaviside_beta.max(0.0);
    let max_iter = tp.max_iter.clamp(2, 300) as usize;

    let filter = match tp.filter.as_str() {
        "Cone sensitivity" => TopOptFilter::ConeSensitivity,
        "Helmholtz PDE density" => TopOptFilter::HelmholtzDensity,
        _ => TopOptFilter::ConeDensity,
    };
    let updater = if tp.updater.starts_with("MMA") { TopOptUpdater::Mma } else { TopOptUpdater::Oc };

    let connected_part = find_connected_part(p.project, p.comp.id, "part", &["fe_solid", "fe_shell"]);
    let extracted_opt = connected_part.map(|part| extract_solid_2d_from_map(p.project, p.case, part, nx_req, ny_req));

    if let Some(ext) = &extracted_opt {
        e0 = ext.e0;
        nu = ext.nu;
        hz = ext.thickness;
        hx = ext.lx / nx_req as f64;
        hy = ext.ly / ny_req as f64;
        let wired_force_mag: f64 = ext.forces.iter().map(|f| f.fx.hypot(f.fy)).sum();
        if wired_force_mag > 0.0 {
            load_mag = wired_force_mag;
        }
        let sup_summary = if ext.supports.is_empty() {
            "none".to_string()
        } else {
            ext.supports.iter().map(|s| format!("{}@{}", s.name, s.part_iface)).collect::<Vec<_>>().join(", ")
        };
        let frc_summary = if ext.forces.is_empty() {
            "none".to_string()
        } else {
            ext.forces
                .iter()
                .map(|f| format!("{}@{}({:.1} N)", f.name, f.part_iface, f.fx.hypot(f.fy)))
                .collect::<Vec<_>>()
                .join(", ")
        };
        log(format!(
            "{comp}: connected part '{}' ({:.3}x{:.3}x{:.4} m, E = {:.2} GPa, nu = {:.3}); supports = [{sup_summary}], loads = [{frc_summary}]",
            ext.part_name,
            ext.lx,
            ext.ly,
            ext.thickness,
            ext.e0 * 1e-9,
            ext.nu,
        ));
    }

    let mut mirror_x = false;
    let mut from_map = false;
    let mut cad_mask_opt: Option<CadDomainMask2D> = None;
    let mut cad_asset_resolved: Option<String> = None;

    let (mut prob, x_orig, y_orig, hx_eff, hy_eff) = if case_str == TOPOPT_CASES[0] || case_str.starts_with("Connected")
    {
        let ext = extracted_opt.as_ref().ok_or_else(|| {
                "load_case 'Connected Part (from map)' requires 'part' to be wired to an FE Solid Part or FE Shell Part on the model map".to_string()
            })?;
        let pr = build_simp_problem_from_map(ext, vol_frac, penal, r_min, heaviside_beta, filter, updater, max_iter)?;
        from_map = true;
        mirror_x = ext.has_left_x_symmetry;
        cad_asset_resolved = ext.cad_assembly_name.clone();
        let (hx_m, hy_m) = (pr.h[0], pr.h[1]);
        (pr, 0.0, 0.0, hx_m, hy_m)
    } else if case_str.starts_with("CAD") {
        let cad_eff = if !cad_id.is_empty() {
            cad_id.clone()
        } else {
            extracted_opt.as_ref().and_then(|e| e.cad_assembly_name.clone()).unwrap_or_default()
        };
        if cad_eff.is_empty() {
            return Err(
                "load_case 'CAD Assembly / Geometry' requires 'cad_asset' or a CAD-linked connected part".into()
            );
        }
        let mask = cad_assembly_to_domain_2d(p.project, &cad_eff, nx_req, ny_req)?;
        let mut pr = TopOptProblem::from_cad_mask_2d(&mask, vol_frac, r_min);
        pr.h[2] = hz;
        let (xo, yo, hx_m, hy_m) = (mask.bbox.0[0], mask.bbox.0[1], pr.h[0], pr.h[1]);
        cad_mask_opt = Some(mask);
        cad_asset_resolved = Some(cad_eff);
        (pr, xo, yo, hx_m, hy_m)
    } else if case_str.contains("Clevis") {
        let mut pr = TopOptProblem::clevis_bracket_2d(nx_req, ny_req, vol_frac, r_min);
        pr.h = [hx, hy, hz];
        (pr, 0.0, 0.0, hx, hy)
    } else if case_str.contains("L-Bracket") || case_str.contains("L-bracket") {
        let mut pr = TopOptProblem::l_bracket_2d(nx_req, ny_req, vol_frac, r_min);
        pr.h = [hx, hy, hz];
        (pr, 0.0, 0.0, hx, hy)
    } else if case_str.starts_with("Cantilever") {
        let mut pr = TopOptProblem::cantilever_2d(nx_req, ny_req, vol_frac, r_min);
        pr.h = [hx, hy, hz];
        (pr, 0.0, 0.0, hx, hy)
    } else {
        mirror_x = true;
        let mut pr = TopOptProblem::mbb_beam_2d(nx_req, ny_req, vol_frac, r_min);
        pr.h = [hx, hy, hz];
        (pr, 0.0, 0.0, hx, hy)
    };

    // Attach `cad_assembly_id` only when the active load case consumes the linked CAD domain, so
    // multi-case studies (e.g. MBB + Clevis + L-Bracket + CAD Bracket) keep analytic cases pure.
    let cad_assembly_id = cad_asset_resolved;

    let nx = prob.nx;
    let ny = prob.ny;
    let ne = nx * ny;
    if !from_map {
        prob.e0 = e0;
        prob.e_min = 1.0e-9 * e0;
        prob.nu = nu;
        prob.plane = PlaneMode::PlaneStress;
        prob.penal = penal;
        prob.filter = filter;
        prob.updater = updater;
        prob.solver = TopOptSolver::Auto;
        prob.max_iter = max_iter;
        prob.heaviside_beta_max = (heaviside_beta > 0.0).then_some(heaviside_beta);
        prob.heaviside_eta = 0.5;
        for f in &mut prob.loads {
            *f *= load_mag;
        }
    }

    let t0 = Instant::now();
    let sol = solve_topopt(&prob)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let iters: Vec<f64> = sol.history.iter().map(|h| h.0 as f64).collect();
    let comps_hist: Vec<f64> = sol.history.iter().map(|h| h.1).collect();
    let dxs: Vec<f64> = sol.history.iter().map(|h| h.2).collect();
    let reduction = 1.0 - sol.compliance / sol.initial_compliance.max(1e-30);
    let m_nd = measure_non_discreteness(&sol.x_phys, prob.passive.as_deref());

    push_curve(res, comp, "compliance", "iteration", "-", "J", iters.clone(), comps_hist);
    push_curve(res, comp, "max density change", "iteration", "-", "-", iters, dxs);

    push_metric(res, comp, "initial compliance", sol.initial_compliance, "J");
    push_metric(res, comp, "final compliance", sol.compliance, "J");
    push_metric(res, comp, "compliance reduction ratio", reduction, "-");
    push_metric(res, comp, "volume fraction", sol.volume_fraction, "-");
    push_metric(res, comp, "grayness M_nd", m_nd, "-");
    push_metric(res, comp, "iterations", sol.iterations as f64, "-");
    push_metric(res, comp, "final max change", sol.max_change, "-");

    push_scalar_channel(res, comp, "final compliance", "J", sol.compliance);
    push_scalar_channel(res, comp, "volume fraction", "-", sol.volume_fraction);

    // Preserve nx x ny element field in CaseResult::fields for 2D Fields tab & test compatibility.
    let mut rho_col = vec![0.0_f64; ne];
    for ix in 0..nx {
        for iy in 0..ny {
            rho_col[ix * ny + iy] = sol.x_phys[prob.elem_idx_2d(ix, iy)];
        }
    }
    let lx_f64 = nx as f64 * hx_eff;
    let ly_f64 = ny as f64 * hy_eff;
    let field_bbox = ([x_orig, y_orig], [x_orig + lx_f64, y_orig + ly_f64]);
    let field_contours = extract_density_contours_2d(field_bbox, nx, ny, &rho_col, 0.5, "structural_steel");
    let bx0 = field_bbox.0[0] as f32;
    let by0 = field_bbox.0[1] as f32;
    let bx1 = field_bbox.1[0] as f32;
    let by1 = field_bbox.1[1] as f32;
    let mut field_lines = vec![
        [[bx0, by0, 0.0], [bx1, by0, 0.0]],
        [[bx1, by0, 0.0], [bx1, by1, 0.0]],
        [[bx1, by1, 0.0], [bx0, by1, 0.0]],
        [[bx0, by1, 0.0], [bx0, by0, 0.0]],
    ];
    for poly in &field_contours {
        if poly.pts.len() < 2 {
            continue;
        }
        for w in poly.pts.windows(2) {
            field_lines.push([[w[0][0] as f32, w[0][1] as f32, 0.0], [w[1][0] as f32, w[1][1] as f32, 0.0]]);
        }
        if poly.closed && poly.pts.len() >= 3 {
            let a = poly.pts[poly.pts.len() - 1];
            let b = poly.pts[0];
            field_lines.push([[a[0] as f32, a[1] as f32, 0.0], [b[0] as f32, b[1] as f32, 0.0]]);
        }
    }
    push_quad_scalar_field(
        res,
        comp,
        "2D density field",
        "-",
        nx,
        ny,
        x_orig,
        y_orig,
        hx_eff,
        hy_eff,
        &rho_col,
        field_lines.clone(),
    );

    // Per-element displacement magnitude [mm] and strain energy [J] on FEA mesh
    let has_disp = sol.displacements.len() == prob.ndof();
    let mut disp_col_mm = vec![0.0_f64; ne];
    if has_disp {
        for ix in 0..nx {
            for iy in 0..ny {
                let nodes = [
                    prob.node_idx_2d(ix, iy),
                    prob.node_idx_2d(ix + 1, iy),
                    prob.node_idx_2d(ix + 1, iy + 1),
                    prob.node_idx_2d(ix, iy + 1),
                ];
                let avg_m = 0.25
                    * nodes.iter().map(|&n| sol.displacements[2 * n].hypot(sol.displacements[2 * n + 1])).sum::<f64>();
                disp_col_mm[ix * ny + iy] = 1e3 * avg_m;
            }
        }
        push_quad_scalar_field(
            res,
            comp,
            "2D displacement magnitude",
            "mm",
            nx,
            ny,
            x_orig,
            y_orig,
            hx_eff,
            hy_eff,
            &disp_col_mm,
            field_lines,
        );
    }
    let strain_e_col = if has_disp { elem_strain_energies(&prob, &sol.x_phys, &sol.displacements) } else { Vec::new() };

    // Unified TopOptStudyResult geometry: mirror symmetric half-domains horizontally across x = 0 -> [-L, +L]
    let snap_nx = if mirror_x { 2 * nx } else { nx };
    let snap_ny = ny;
    let snap_bbox = if mirror_x { ([-lx_f64, 0.0], [lx_f64, ly_f64]) } else { field_bbox };
    let to_snap_col =
        |src: &[f64]| -> Vec<f64> { if mirror_x { mirror_mbb_col_major(nx, ny, src) } else { src.to_vec() } };

    let annotations_2d = if from_map {
        extracted_opt.as_ref().map(|e| e.annotations.clone()).unwrap_or_default()
    } else {
        build_annotations_2d(
            &case_str,
            mirror_x,
            nx,
            ny,
            hx_eff,
            hy_eff,
            x_orig,
            y_orig,
            load_mag,
            cad_mask_opt.as_ref(),
        )
    };
    let display_case = if from_map {
        extracted_opt.as_ref().map(|e| e.part_name.as_str()).unwrap_or(case_str.as_str())
    } else {
        case_str.as_str()
    };

    let final_rho_col_snap = to_snap_col(&rho_col);
    let final_rho_rm_snap = col_to_row_major(snap_nx, snap_ny, &final_rho_col_snap);
    let final_contours =
        extract_density_contours_2d(snap_bbox, snap_nx, snap_ny, &final_rho_col_snap, 0.5, "structural_steel");

    let mut overlays = BTreeMap::new();
    let mut max_disp_mm = 0.0_f64;
    if has_disp {
        let disp_col_snap = to_snap_col(&disp_col_mm);
        max_disp_mm = disp_col_snap.iter().copied().fold(0.0_f64, f64::max);
        overlays.insert("displacement_mm".into(), col_to_row_major(snap_nx, snap_ny, &disp_col_snap));
        let se_col_snap = to_snap_col(&strain_e_col);
        overlays.insert("strain_energy_j".into(), col_to_row_major(snap_nx, snap_ny, &se_col_snap));
    }

    // Nodal displacement magnitude [mm] on (snap_nx + 1) x (snap_ny + 1) for 3D vertex coloring
    let mut node_disp_mm = vec![0.0_f64; (snap_nx + 1) * (snap_ny + 1)];
    if has_disp {
        for ix_s in 0..=snap_nx {
            let ix_h = if mirror_x { if ix_s <= nx { nx - ix_s } else { ix_s - nx } } else { ix_s };
            for iy in 0..=snap_ny {
                let n = prob.node_idx_2d(ix_h, iy);
                let umm = 1e3 * sol.displacements[2 * n].hypot(sol.displacements[2 * n + 1]);
                node_disp_mm[ix_s * (snap_ny + 1) + iy] = umm;
                max_disp_mm = max_disp_mm.max(umm);
            }
        }
    }
    push_metric(res, comp, "max displacement", max_disp_mm, "mm");

    // Extrude winning 2D contours into watertight 3D SurfaceMeshPreview + view3d Visual::Body
    let c2d: Vec<Contour2D> = final_contours
        .iter()
        .filter(|c| c.pts.len() >= 3)
        .map(|c| Contour2D { points: c.pts.clone(), closed: c.closed })
        .collect();
    let mut final_metrics = BTreeMap::from([
        ("compliance_j".into(), sol.compliance),
        ("volume_fraction".into(), sol.volume_fraction),
        ("compliance_reduction_ratio".into(), reduction),
        ("grayness_mnd".into(), m_nd),
        ("max_displacement_mm".into(), max_disp_mm),
    ]);

    let mesh_3d = if !c2d.is_empty() {
        let mesh3d_raw = extrude_contours_2d_to_mesh(&c2d, 0.0, hz);
        if !mesh3d_raw.verts.is_empty() && !mesh3d_raw.tris.is_empty() {
            let vol_m3 = mesh3d_raw.volume().abs();
            let area_m2 = mesh3d_raw.surface_area();
            let watertight = mesh3d_raw.is_watertight_manifold();
            final_metrics.insert("volume_m3".into(), vol_m3);
            final_metrics.insert("surface_area_m2".into(), area_m2);
            final_metrics.insert("watertight".into(), if watertight { 1.0 } else { 0.0 });

            let vertex_scalars = if has_disp {
                let mut v_sc = Vec::with_capacity(mesh3d_raw.verts.len());
                for v in &mesh3d_raw.verts {
                    let ux = ((v[0] as f64 - snap_bbox.0[0]) / hx_eff).clamp(0.0, snap_nx as f64);
                    let uy = ((v[1] as f64 - snap_bbox.0[1]) / hy_eff).clamp(0.0, snap_ny as f64);
                    let ix0 = (ux.floor() as usize).min(snap_nx.saturating_sub(1));
                    let iy0 = (uy.floor() as usize).min(snap_ny.saturating_sub(1));
                    let tx = (ux - ix0 as f64).clamp(0.0, 1.0);
                    let ty = (uy - iy0 as f64).clamp(0.0, 1.0);
                    let stride = snap_ny + 1;
                    let s00 = node_disp_mm[ix0 * stride + iy0];
                    let s10 = node_disp_mm[(ix0 + 1) * stride + iy0];
                    let s01 = node_disp_mm[ix0 * stride + iy0 + 1];
                    let s11 = node_disp_mm[(ix0 + 1) * stride + iy0 + 1];
                    let val =
                        (1.0 - tx) * (1.0 - ty) * s00 + tx * (1.0 - ty) * s10 + (1.0 - tx) * ty * s01 + tx * ty * s11;
                    v_sc.push(val as f32);
                }
                Some((v_sc, "Displacement |u|", "mm"))
            } else {
                None
            };

            let preview = build_surface_mesh_preview(
                &mesh3d_raw,
                [82, 138, 214, 255],
                format!("{display_case} (3D extruded)"),
                vertex_scalars,
            );
            push_static_3d_visual(res, p.comp.id, &preview);
            Some(preview)
        } else {
            None
        }
    } else {
        None
    };

    let final_snap = TopologySnapshot {
        bbox_2d: snap_bbox,
        grid_nx: snap_nx,
        grid_ny: snap_ny,
        primary_field: final_rho_rm_snap,
        primary_label: "physical_density".into(),
        overlay_fields: overlays,
        contours: final_contours,
        summary_metrics: final_metrics.clone(),
        mesh_3d,
        annotations_2d: annotations_2d.clone(),
        extrusion_thickness_m: Some(hz),
        cad_assembly_id: cad_assembly_id.clone(),
        volume_field_3d: None,
        annotations_3d: Vec::new(),
    };

    let constraints = vec![ConstraintMargin::le("volume_fraction", sol.volume_fraction, vol_frac + 1e-3, "-")];
    let max_viol = constraints.iter().map(|c| c.violation).fold(f64::NEG_INFINITY, f64::max);
    let max_violation = if max_viol.is_finite() { max_viol } else { 0.0 };
    let feasible = constraints.iter().all(ConstraintMargin::is_feasible);

    // Record up to 12 morph frames from sol.snapshots across the full optimization trajectory.
    let mut morph_snaps: Vec<(usize, f64, Vec<f64>)> = sol.snapshots.clone();
    if morph_snaps.len() > 12 {
        let m = morph_snaps.len();
        let mut keep = Vec::with_capacity(12);
        for k in 0..12 {
            let idx = (k * (m - 1) + 5) / 11;
            if keep.last().copied() != Some(idx) {
                keep.push(idx);
            }
        }
        let mut opts: Vec<Option<(usize, f64, Vec<f64>)>> = morph_snaps.into_iter().map(Some).collect();
        morph_snaps = keep.into_iter().filter_map(|i| opts[i].take()).collect();
    }
    if morph_snaps.is_empty() {
        morph_snaps.push((0, sol.initial_compliance, vec![vol_frac; ne]));
        morph_snaps.push((sol.iterations.max(1), sol.compliance, sol.x_phys.clone()));
    }

    let n_frames = morph_snaps.len();
    let last_frame_idx = n_frames.saturating_sub(1);
    let mut candidates = Vec::with_capacity(n_frames);
    for (idx, (it_id, c_it, x_phys_it)) in morph_snaps.into_iter().enumerate() {
        let is_last = idx == last_frame_idx;
        if is_last {
            candidates.push(TopOptCandidate {
                id: it_id.max(1),
                theta: Vec::new(),
                objectives: vec![sol.compliance],
                constraints: constraints.clone(),
                feasible,
                max_violation,
                highest_stage_reached: 0,
                metrics: final_metrics.clone(),
                elapsed_ms,
                snapshot: Some(final_snap.clone()),
            });
        } else {
            let vf_it = domain_vol_frac(&x_phys_it, prob.passive.as_deref());
            let mnd_it = measure_non_discreteness(&x_phys_it, prob.passive.as_deref());
            let mut half_col = vec![0.0_f64; ne];
            for ix in 0..nx {
                for iy in 0..ny {
                    half_col[ix * ny + iy] = x_phys_it[prob.elem_idx_2d(ix, iy)];
                }
            }
            let snap_col = to_snap_col(&half_col);
            let snap_rm = col_to_row_major(snap_nx, snap_ny, &snap_col);
            let step_metrics = BTreeMap::from([
                ("compliance_j".into(), c_it),
                ("volume_fraction".into(), vf_it),
                ("grayness_mnd".into(), mnd_it),
            ]);
            let step_snap = TopologySnapshot {
                bbox_2d: snap_bbox,
                grid_nx: snap_nx,
                grid_ny: snap_ny,
                primary_field: snap_rm,
                primary_label: "physical_density".into(),
                overlay_fields: BTreeMap::new(),
                contours: extract_density_contours_2d(snap_bbox, snap_nx, snap_ny, &snap_col, 0.5, "structural_steel"),
                summary_metrics: step_metrics.clone(),
                mesh_3d: None,
                annotations_2d: annotations_2d.clone(),
                extrusion_thickness_m: Some(hz),
                cad_assembly_id: cad_assembly_id.clone(),
                volume_field_3d: None,
                annotations_3d: Vec::new(),
            };
            let step_ms = if n_frames > 1 { elapsed_ms * (idx as f64) / ((n_frames - 1) as f64) } else { 0.0 };
            candidates.push(TopOptCandidate {
                id: it_id,
                theta: Vec::new(),
                objectives: vec![c_it],
                constraints: Vec::new(),
                feasible: true,
                max_violation: 0.0,
                highest_stage_reached: 0,
                metrics: step_metrics,
                elapsed_ms: step_ms,
                snapshot: Some(step_snap),
            });
        }
    }

    let baseline_candidate = (candidates.len() >= 2).then(|| candidates[0].clone());
    let best_idx = candidates.len().saturating_sub(1);
    let convergence_best_obj0: Vec<(usize, f64)> = sol.history.iter().map(|&(it, c, _)| (it, c)).collect();
    let total_evals = sol.history.len().max(n_frames);
    res.topopt = Some(TopOptStudyResult {
        problem_name: format!("SIMP 2D ({display_case})"),
        objective_specs: vec![("compliance".into(), true, "J".into())],
        var_names: Vec::new(),
        baseline_candidate,
        candidates,
        pareto_indices: if feasible { vec![best_idx] } else { Vec::new() },
        best_feasible_index: feasible.then_some(best_idx),
        convergence_best_obj0,
        stage_eval_counts: vec![total_evals],
        stage_pass_counts: vec![if feasible { total_evals } else { 0 }],
        rebuild_success_count: total_evals,
        total_evals,
        total_elapsed_ms: elapsed_ms,
        uq_report: None,
    });

    log(format!(
        "{comp}: {display_case} ({nx}x{ny}, Vf = {vol_frac:.2}, p = {penal:.1}, β_max = {heaviside_beta:.0}): compliance {:.4e} -> {:.4e} J ({:.1}% reduction), Vf_end = {:.4}, M_nd = {m_nd:.4}, {} iters",
        sol.initial_compliance,
        sol.compliance,
        100.0 * reduction,
        sol.volume_fraction,
        sol.iterations
    ));
    Ok(())
}

/// Runs only `topopt_simp_2d` components in `project` (invoked by `run.rs` for model-map
/// topology optimization studies).
pub fn run_topopt_only(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comps: Vec<&Component> = project.components.iter().filter(|c| c.kind == TOPOPT_SIMP_2D).collect();
    let n = comps.len().max(1);
    for (i, comp) in comps.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::run::STOPPED.into());
        }
        let p = P { comp, project, case };
        run_topopt_simp(&p, res, log)?;
        progress((i + 1) as f32 / n as f32);
    }
    progress(1.0);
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
