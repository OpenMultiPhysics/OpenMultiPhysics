//! Typed parameter schema (`define_params!`) for `pde_field_2d`.

use super::field2d::{BC_TYPES, ELEMENTS, LIN_SOLVERS, PHYSICS, SCHEMES, SHAPES};

const RECT: &[&str] = &["Rectangle"];
const RECT_GEOM: &[&str] = &["Rectangle", "Geometry"];
const ANNULUS: &[&str] = &["Annulus"];
const GEOM: &[&str] = &["Geometry"];
const WITH_VALUE: &[&str] = &["Dirichlet", "Neumann (flux)", "Robin (h, u∞)"];
const ROBIN: &[&str] = &["Robin (h, u∞)"];
const PHYS_COEF: &[&str] = &["Generic", "Heat conduction", "Electrostatics"];
const PHYS_MASS: &[&str] = &["Generic", "Heat conduction"];
const PHYS_GEN: &[&str] = &["Generic"];
const PHYS_AC: &[&str] = &["Acoustics"];
const PHYS_WEAK: &[&str] = &["Weak form (expression)"];
const PHYS_COEF_FORM: &[&str] = &["Generic", "Heat conduction", "Electrostatics", "Acoustics"];
const SIPG: &[&str] = &["SIPG discontinuous Galerkin"];

const BC_TYPE_HELP: &str = "Zero flux: n·(c∇u) = 0 (insulated, rigid wall). Dirichlet: u = value. Neumann: n·(c∇u) = value (flow into the domain, e.g. W/m²). Robin: n·(c∇u) = q (value − u) (convection h(T∞ − T)).";
const BC_VAL_HELP: &str = "Boundary value expression of x, y, r [m], t [s], and case parameters: prescribed field u (Dirichlet), inward flux n·(c∇u) (Neumann), or ambient reference u∞ (Robin).";
const BC_Q_HELP: &str = "Robin transfer coefficient q in n·(c∇u) = q (u∞ − u) (e.g., convective heat transfer coefficient h [W/(m²·K)]); expression of x, y, r, t, and case parameters.";

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `pde_field_2d`.
    pub struct PdeField2dParams {
        shape: choice("Domain shape", "Domain", SHAPES, "Rectangle")
            .help("Rectangle [0, Lx] × [0, Ly]; annulus r_in ≤ r ≤ r_out around the origin; or the bound 2D geometry asset (Geometry: bind one in the property panel)."),
        lx: num("Width Lx", "Domain", "m", 1.0)
            .when("shape", RECT)
            .help("Horizontal width Lx of the rectangular 2D domain [0, Lx] × [0, Ly] [m]."),
        ly: num("Height Ly", "Domain", "m", 1.0)
            .when("shape", RECT)
            .help("Vertical height Ly of the rectangular 2D domain [0, Lx] × [0, Ly] [m]."),
        r_in: num("Inner radius", "Domain", "m", 0.5)
            .when("shape", ANNULUS)
            .help("Inner circular boundary radius r_in of the annular domain centered at the origin (0 < r_in < r_out) [m]."),
        r_out: num("Outer radius", "Domain", "m", 1.0)
            .when("shape", ANNULUS)
            .help("Outer circular boundary radius r_out of the annular domain centered at the origin (must exceed r_in) [m]."),
        element: choice("Element", "Domain", ELEMENTS, "P2 (Tri6)")
            .help("Lagrange P1 (linear triangles, error O(h²) in u) or P2 (quadratic, isoparametric on curved edges, error O(h³))."),
        h: num("Mesh size", "Domain", "m", 0.05)
            .help("Target element edge length. Halving it divides the P2 error by about 8 (P1: 4)."),
        depth: num("Out-of-plane depth", "Domain", "m", 1.0)
            .help("Thickness in z: integrated quantities (heat flows, charges) are per unit depth × depth."),
        physics: choice("Physics", "Equation", PHYSICS, "Generic")
            .help("Reading of the coefficient form d_a ∂u/∂t − ∇·(c∇u) + β·∇u + a u = f. Heat conduction: u = T [K], c = k [W/(m·K)], d_a = ρc_p [J/(m³·K)], f = heat source [W/m³], flux values in W/m². \
             Electrostatics: u = V [V], c = relative permittivity ε_r (×ε₀), f = free charge density [C/m³], inflow = electrode charge. Acoustics: u = p [Pa], Helmholtz −∇²p − (ω/c₀)²p = f."),
        c: text("Diffusion c (k, ε_r)", "Equation", "1")
            .when("physics", PHYS_COEF)
            .help("Expression of x, y, r [m], t [s] and case parameters, e.g. 1 + 0.5*x."),
        a: text("Absorption a", "Equation", "0")
            .when("physics", PHYS_COEF)
            .help("Reaction / absorption coefficient a (a < 0: Helmholtz-type term)."),
        f: text("Source f", "Equation", "0")
            .when("physics", PHYS_COEF_FORM)
            .help("Volume source (heat: W/m³, electrostatics: C/m³)."),
        f_module: file(
            "Source module (user code)",
            "Equation",
            "WebAssembly module with omp_source (e.g. builtin:physics, a .wasm / .wat file); replaces the expression f: S(t, x, y, 0, 0) in the units of f.",
            &["wasm", "wat"]
        )
        .when("physics", PHYS_COEF_FORM)
        .help("Optional WebAssembly user-code module (.wasm / .wat, or builtin:physics) exporting omp_source(t, x, y, 0, 0) to replace the volume source expression f."),
        f_params: text("Source module parameters", "Equation", "")
            .when("physics", PHYS_COEF_FORM)
            .help("Numbers for the module's omp_init, separated by commas."),
        da: text("Mass coefficient d_a (ρc_p)", "Equation", "1")
            .when("physics", PHYS_MASS)
            .help("Coefficient of ∂u/∂t (Transient) and of the eigenvalue (Modal): −∇·(c∇u) + a u = λ d_a u."),
        beta_x: text("Convection β_x", "Equation", "0")
            .when("physics", PHYS_GEN)
            .help("Convection velocity, x component (non-symmetric operator: not in Modal studies)."),
        beta_y: text("Convection β_y", "Equation", "0")
            .when("physics", PHYS_GEN)
            .help("Convection velocity, y component in the β·∇u advection term (non-symmetric operator: not used in Modal studies)."),
        c0: num("Speed of sound c₀", "Equation", "m/s", 343.0)
            .when("physics", PHYS_AC)
            .help("Acoustic phase speed c₀ in the Helmholtz equation −∇²p − (ω/c₀)²p = f [m/s] (air at 20 °C ≈ 343 m/s)."),
        freq: num("Frequency (Static study)", "Equation", "Hz", 100.0)
            .when("physics", PHYS_AC)
            .help("Excitation frequency of the Helmholtz problem solved in a Static study (the Frequency study sweeps its own range)."),
        u0: text("Initial value u(t=0)", "Equation", "0")
            .when("@study", &["Transient"])
            .help("Initial field distribution u(x, y, t = 0) at the start of a Transient study; expression of x, y, r [m] and case parameters."),
        weak_form: text("Weak form: integrand E(u, v)", "Equation", "dot(grad(u), grad(v)) - v")
            .when("physics", PHYS_WEAK)
            .help("Integrand of the Galerkin residual ∫_Ω E dΩ = 0 for every test function v (Static study). Write it linear in the unknown u and in v: \
             u, v, grad(u), grad(v), ux, uy, vx, vy; x, y [m], r = √(x² + y²), t, pi; + − * / ^, dot(a, b), vectors [a, b]; sin cos tan exp ln sqrt tanh abs; \
             case parameters by name (SI values). Terms without u are the load. Examples: dot(grad(u), grad(v)) - 1*v (Poisson −∇²u = 1); \
             k*dot(grad(u), grad(v)) + dot([bx, by], grad(u))*v + s*u*v - f*v (convection–diffusion–reaction). \
             Boundary groups: Dirichlet u = value; Neumann adds −value·v (inflow n·∇u = value for the integrand dot(grad(u), grad(v))); Robin adds q (u − value) v. \
             The values are expressions of the same grammar (no u, v)."),

        // Boundary group: left
        bc_left: choice("Left (x min)", "Boundary conditions", BC_TYPES, "Zero flux")
            .when("shape", RECT_GEOM)
            .help(BC_TYPE_HELP),
        left_val: text("Left: value (u, inflow or u∞)", "Boundary conditions", "0")
            .when("bc_left", WITH_VALUE)
            .when("shape", RECT_GEOM)
            .help(BC_VAL_HELP),
        left_q: text("Left: Robin coefficient q", "Boundary conditions", "10")
            .when("bc_left", ROBIN)
            .when("shape", RECT_GEOM)
            .help(BC_Q_HELP),

        // Boundary group: right
        bc_right: choice("Right (x max)", "Boundary conditions", BC_TYPES, "Zero flux")
            .when("shape", RECT_GEOM)
            .help(BC_TYPE_HELP),
        right_val: text("Right: value (u, inflow or u∞)", "Boundary conditions", "0")
            .when("bc_right", WITH_VALUE)
            .when("shape", RECT_GEOM)
            .help(BC_VAL_HELP),
        right_q: text("Right: Robin coefficient q", "Boundary conditions", "10")
            .when("bc_right", ROBIN)
            .when("shape", RECT_GEOM)
            .help(BC_Q_HELP),

        // Boundary group: bottom
        bc_bottom: choice("Bottom (y min)", "Boundary conditions", BC_TYPES, "Zero flux")
            .when("shape", RECT_GEOM)
            .help(BC_TYPE_HELP),
        bottom_val: text("Bottom: value (u, inflow or u∞)", "Boundary conditions", "0")
            .when("bc_bottom", WITH_VALUE)
            .when("shape", RECT_GEOM)
            .help(BC_VAL_HELP),
        bottom_q: text("Bottom: Robin coefficient q", "Boundary conditions", "10")
            .when("bc_bottom", ROBIN)
            .when("shape", RECT_GEOM)
            .help(BC_Q_HELP),

        // Boundary group: top
        bc_top: choice("Top (y max)", "Boundary conditions", BC_TYPES, "Zero flux")
            .when("shape", RECT_GEOM)
            .help(BC_TYPE_HELP),
        top_val: text("Top: value (u, inflow or u∞)", "Boundary conditions", "0")
            .when("bc_top", WITH_VALUE)
            .when("shape", RECT_GEOM)
            .help(BC_VAL_HELP),
        top_q: text("Top: Robin coefficient q", "Boundary conditions", "10")
            .when("bc_top", ROBIN)
            .when("shape", RECT_GEOM)
            .help(BC_Q_HELP),

        // Boundary group: inner
        bc_inner: choice("Inner circle", "Boundary conditions", BC_TYPES, "Zero flux")
            .when("shape", ANNULUS)
            .help(BC_TYPE_HELP),
        inner_val: text("Inner: value (u, inflow or u∞)", "Boundary conditions", "0")
            .when("bc_inner", WITH_VALUE)
            .when("shape", ANNULUS)
            .help(BC_VAL_HELP),
        inner_q: text("Inner: Robin coefficient q", "Boundary conditions", "10")
            .when("bc_inner", ROBIN)
            .when("shape", ANNULUS)
            .help(BC_Q_HELP),

        // Boundary group: outer
        bc_outer: choice("Outer circle", "Boundary conditions", BC_TYPES, "Zero flux")
            .when("shape", ANNULUS)
            .help(BC_TYPE_HELP),
        outer_val: text("Outer: value (u, inflow or u∞)", "Boundary conditions", "0")
            .when("bc_outer", WITH_VALUE)
            .when("shape", ANNULUS)
            .help(BC_VAL_HELP),
        outer_q: text("Outer: Robin coefficient q", "Boundary conditions", "10")
            .when("bc_outer", ROBIN)
            .when("shape", ANNULUS)
            .help(BC_Q_HELP),

        // Boundary group: other
        bc_other: choice("Other edges (holes, curves)", "Boundary conditions", BC_TYPES, "Zero flux")
            .when("shape", GEOM)
            .help(BC_TYPE_HELP),
        other_val: text("Other: value (u, inflow or u∞)", "Boundary conditions", "0")
            .when("bc_other", WITH_VALUE)
            .when("shape", GEOM)
            .help(BC_VAL_HELP),
        other_q: text("Other: Robin coefficient q", "Boundary conditions", "10")
            .when("bc_other", ROBIN)
            .when("shape", GEOM)
            .help(BC_Q_HELP),

        // Solver & Output
        linear_solver: choice("Linear solver", "Solver", LIN_SOLVERS, "Auto")
            .help("Solver of the Static and Transient (BDF2 step) systems. Auto: sparse direct (Cholesky / LU) below 150 000 DOFs, CG preconditioned by classical Ruge–Stüben AMG above. \
             CG + RS-AMG / CG + SA-AMG: conjugate gradients (GMRES with convection β) with one V-cycle of Ruge–Stüben or smoothed-aggregation algebraic multigrid, relative residual 1e-10; \
             about 10 iterations independent of the mesh size, memory linear in the DOFs. \
             CG + Jacobi (GPU auto): Jacobi-preconditioned CG (BiCGStab with convection β) on the GPU when an adapter exists and the matrix has more than about 4e5 stored entries, on the CPU otherwise; \
             it needs about √(condition number) iterations, so RS-AMG is usually faster for Poisson-type problems. \
             The iterative solvers need a definite operator (c > 0, a ≥ 0): Helmholtz (Acoustics), Modal and Frequency studies always use the direct solver."),
        scheme: choice("Discretization", "Solver", SCHEMES, SCHEMES[0])
            .when("@study", &["Static"])
            .help("Static study only. Continuous Galerkin: Lagrange P1 / P2 elements (the element choice above). \
             SIPG discontinuous Galerkin: symmetric interior penalty on broken P1 / P2 polynomials per cell (Arnold, Brezzi, Cockburn & Marini 2002), \
             upwind fluxes for the convection β, L² error O(h^(p+1)); locally conservative cell by cell, and the field may jump between cells \
             (the jumps shrink with h). Curved annulus edges are replaced by straight chords; about 2 (P1) to 1.7 (P2) times the unknowns of \
             continuous elements, solved by the sparse direct solver. Not for the weak-form physics."),
        dg_eta: num("SIPG penalty factor η", "Solver", "", 3.0)
            .when("scheme", SIPG)
            .when("@study", &["Static"])
            .help("Safety factor of the interior penalty σ = η c (p+1)(p+2)/2 · |F|/|K| (Warburton & Hesthaven 2003 trace bound). \
             η > 1 keeps the scheme coercive on shape-regular triangles; 3 is a robust default, larger values enforce continuity more strongly."),
        probe: vec3("Probe point", "Output", "m", [0.5, 0.5, 0.0])
            .help("Point whose value is recorded (x, y; z ignored); the profile curve runs through it along x."),
    }
}

impl PdeField2dParams {
    /// Returns `(bc_choice, val_expr, q_expr)` for boundary slot `name`.
    pub fn slot(&self, name: &str) -> (&str, &str, &str) {
        match name {
            "left" => (&self.bc_left, &self.left_val, &self.left_q),
            "right" => (&self.bc_right, &self.right_val, &self.right_q),
            "bottom" => (&self.bc_bottom, &self.bottom_val, &self.bottom_q),
            "top" => (&self.bc_top, &self.top_val, &self.top_q),
            "inner" => (&self.bc_inner, &self.inner_val, &self.inner_q),
            "outer" => (&self.bc_outer, &self.outer_val, &self.outer_q),
            _ => (&self.bc_other, &self.other_val, &self.other_q),
        }
    }
}
