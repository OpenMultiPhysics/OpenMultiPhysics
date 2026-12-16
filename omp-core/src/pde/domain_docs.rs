//! Unified `DomainDescriptor` hooks (`defs`, `validate`, `specific_help`, `channel_notes`)
//! aggregating all six `omp::pde` model-map component submodules:
//! - [`super::field2d`] (`pde_field_2d`)
//! - [`super::vibroacoustic_cavity`] (`vibroacoustic_cavity`)
//! - [`super::fvm::model`] (`fvm_flow_2d`)
//! - [`super::fvm::twofluid_model`] (`fvm_twofluid_2d`)
//! - [`super::solid::model`] (`solid_*`)
//! - [`super::rf_topopt_comps`] (`rf_waveguide_2d`, `topopt_simp_2d`)

use crate::comp_def::CompDef;
use crate::issue::Issue;
use crate::model::Project;

/// Component library definitions contributed by all `omp::pde` submodules.
pub fn defs() -> Vec<CompDef> {
    let mut v = Vec::new();
    v.extend(super::field2d::defs());
    v.extend(super::vibroacoustic_cavity::defs());
    v.extend(super::fvm::model::defs());
    v.extend(super::fvm::twofluid_model::defs());
    v.extend(super::solid::model::defs());
    v.extend(super::rf_topopt_comps::defs());
    v
}

/// Validates all `omp::pde` model-map components in `project`.
pub fn validate(project: &Project, out: &mut Vec<Issue>) {
    super::field2d::validate(project, out);
    super::vibroacoustic_cavity::validate(project, out);
    super::fvm::model::validate(project, out);
    super::fvm::twofluid_model::validate(project, out);
    super::solid::model::validate(project, out);
    super::rf_topopt_comps::validate(project, out);
}

/// Per-attribute help overrides for `omp::pde` (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for all `omp::pde` component kinds.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    if super::rf_topopt_comps::is_rf_topopt(kind) {
        let n = super::rf_topopt_comps::notes(kind);
        return if n.is_empty() { None } else { Some(n) };
    }
    if super::fvm::model::is_fvm(kind) {
        return Some(super::fvm::model::notes());
    }
    if super::fvm::twofluid_model::is_twofluid(kind) {
        return Some(super::fvm::twofluid_model::notes());
    }
    if super::solid::model::is_solid(kind) {
        let n = super::solid::model::notes(kind);
        return if n.is_empty() { None } else { Some(n) };
    }
    match kind {
        "pde_field_2d" => Some(
            "Scalar field on a 2D domain by the finite element method.\n\n\
Equation (coefficient form):\n\n$$ d_a \\frac{\\partial u}{\\partial t} - \\nabla\\cdot(c\\,\\nabla u) + \\beta\\cdot\\nabla u + a\\,u = f $$ {#eq:pde_field}\n\nThe Physics choice fills in the meaning and units: \
heat conduction (u = T [K], c = k [W/(m·K)], d_a = ρ c_p [J/(m³·K)], f = q [W/m³]), electrostatics (u = V, c = ε0 εr, f = ρ [C/m³]), \
acoustics (u = p [Pa], Helmholtz with $a = -(2\\pi f / c_0)^2$) or Generic.\n\n\
- Boundary groups: Zero flux (natural), Dirichlet $u = u_0$, Neumann n·(c∇u) = g (flux into the domain), Robin n·(c∇u) = h (u∞ − u).\n\
- Coefficients and sources are expressions in x, y, r (from the origin), t and the case parameters.\n\
- Studies: Static (stationary), Modal (eigenfrequencies; acoustics: $f = c_0 \\sqrt{\\lambda} / 2\\pi$), Transient (BDF2), Frequency (acoustics sweep).\n\
- P2 (Tri6) elements follow curved annulus boundaries and converge one order faster than P1 (Tri3). \
Reported fluxes are the residual-based boundary flows, which balance the sources exactly.\n\
- Linear solver: Auto (direct below 150 000 unknowns, CG + Ruge–Stüben AMG above), direct, CG + RS-AMG, CG + SA-AMG or CG + Jacobi (GPU when available).\n\
- Discretization (Static): continuous Galerkin, or SIPG discontinuous Galerkin (broken P1/P2, penalty η); dG fluxes are conservative cell by cell.\n\
- Weak form (expression): type the integrand E(u, v) of ∫ E dΩ = 0, e.g. k*dot(grad(u), grad(v)) - f*v; boundary groups add Dirichlet values, −g v (Neumann) and q (u − u∞) v (Robin).\n\
- Source module: a WebAssembly module with omp_source can replace the expression f.\n\
- The component runs on its own: it cannot be mixed with other components in one model.",
        ),
        "vibroacoustic_cavity" => Some(
            "Air-filled box cavity coupled two-way to the vibrating structure wired to its 'body' interface (an FE shell or solid part). It runs after the Chrono modal solve: in-vacuo, rigid-cavity and coupled frequencies with the structural share of each coupled mode, then SPL, pressure, velocity and power spectra under a point force or a cavity point source, with an energy-balance error metric.",
        ),
        _ => None,
    }
}
