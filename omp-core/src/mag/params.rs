//! Typed parameter schemas (`define_params!`) for magnetics components (`mag_*`).
//!
//! Each struct is the single source of truth for both [`crate::comp_def::CompDef::params`]
//! (`param_defs()`) and case-parameter-aware assembly/validation reads (`try_read` / `read`).

use crate::comp_def::FREQ_STUDY;
use crate::mag::defs::{
    AIR_BCS_2D, AIR_BCS_3D, COIL_SHAPES_3D, CORE_PRESETS, DIR_MODES, EDGE_LINEAR_3D, ELEM_2D, ELEM_3D, FORCE_METHODS,
    FORMULATIONS, FRINGING_MODELS, GAUGES_3D, LOSS_MODELS, MMF_MODES, MOTION_TYPES, PM_GRADES, PROBE_COMPONENTS,
    REL_MODELS, SOLVERS_3D, WINDING_TYPES, default_bh_table,
};
use crate::model::FnSpec;

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `mag_mmf`.
    pub struct MagMmfParams {
        mode: choice("Excitation mode", "Main", MMF_MODES, MMF_MODES[0])
            .help("Electrical winding: couples N turns with R(T) and L_end to electrical pins p/n (or i_src when open). Imposed MMF: ideal magnetomotive force source F(t) without electrical pins."),
        turns("N"): num("Turns N", "Main", "-", 100.0)
            .when("mode", &["Electrical winding"])
            .help("Number of winding turns N: produces MMF F = N·i [A·turns] and induces back-EMF N·dΦ/dt [V] across p and n."),
        r: num("Winding resistance R (at T_ref)", "Electrical", "Ω", 0.5)
            .when("mode", &["Electrical winding"])
            .help("DC winding resistance R [Ω] at T_ref; scales with temperature as R(T) = R·(1 + α_r·(T − T_ref)) and generates I²·R copper loss."),
        l_end: num("End-turn leakage inductance L_end", "Electrical", "H", 0.0)
            .when("mode", &["Electrical winding"])
            .help("Series leakage inductance L_end [H] outside the modeled magnetic circuit (end turns and slot leakage), adding L_end·di/dt to terminal voltage."),
        alpha_r: num("Resistance temp coeff α_r", "Thermal", "1/K", 0.00393)
            .when("mode", &["Electrical winding"])
            .help("Linear temperature coefficient of winding resistance [1/K] (≈ 0.00393/K for copper, 0.0043/K for aluminium, 0 for constant R)."),
        t_ref("T_ref"): num("Reference temperature", "Thermal", "°C", 25.0)
            .when("mode", &["Electrical winding"])
            .help("Reference temperature T_ref [°C] at which the winding resistance R is defined."),
        i_src: func("Current i(t) (when p/n open)", "Main", "t [s]", "A", FnSpec::Const { v: 1.0 })
            .when("mode", &["Electrical winding"])
            .help("Used only when p and n are not wired to an electrical circuit."),
        mmf: func("Imposed MMF F(t)", "Main", "t [s]", "A·turns", FnSpec::Const { v: 100.0 })
            .when("mode", &["Imposed MMF"])
            .help("Prescribed magnetomotive force F(t) [A·turns] enforcing U_a − U_b + F(t) = 0 in Imposed MMF mode."),
        ac_mag: num("AC excitation magnitude", "AC analysis", "A / A·turns", 1.0)
            .when("@study", FREQ_STUDY)
            .help("Small-signal harmonic excitation amplitude in Steady State frequency-sweep studies (current [A] in Electrical winding mode with open pins, or MMF [A·turns] in Imposed MMF mode)."),
        ac_phase: num("AC phase", "AC analysis", "deg", 0.0)
            .when("@study", FREQ_STUDY)
            .help("Phase angle [deg] of the small-signal AC excitation in Steady State frequency-sweep studies."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `mag_reluctance`.
    pub struct MagReluctanceParams {
        model: choice("Model", "Main", REL_MODELS, REL_MODELS[0])
            .help("Geometry: computes reluctance R(x) = g(x)/(μ_0·A_eff) from gap and pole area with optional fringing and mechanical coupling. Direct reluctance: constant lump reluctance R_mag without virtual-work force."),
        gap: num("Nominal air gap g_0", "Main", "m", 1e-3)
            .when("model", &["Geometry"])
            .help("Air-gap length g_0 [m] at zero mechanical displacement: g(x) = max(g_0 + stroke_scale·x, gap_min)."),
        area: num("Pole area A", "Main", "m²", 1e-4)
            .when("model", &["Geometry"])
            .help("Nominal pole-face cross-sectional area A [m²] perpendicular to the gap flux (before any fringing correction)."),
        r_mag("R_mag"): num("Reluctance R", "Main", "1/H", 1e6)
            .when("model", &["Direct reluctance"])
            .help("Fixed magnetic reluctance R = (U_a − U_b)/Φ [1/H = A·turns/Wb] in Direct reluctance mode."),
        fringing: boolean("Fringing correction", "Geometry", false)
            .when("model", &["Geometry"])
            .help("Enable an analytic air-gap fringing or slotting correction that adjusts effective reluctance and dR/dg."),
        fringing_model: choice("Fringing model", "Geometry", FRINGING_MODELS, FRINGING_MODELS[0])
            .when("model", &["Geometry"])
            .when("fringing", &["true"])
            .help("Square pole: A_eff = (√A + g)². McLyman: multiplies A by F = 1 + (g/√A)·ln(2G/g) using window length G. Carter: scales reluctance by Carter's slotting factor for slot pitch τ_s and opening b_s."),
        window_len: num("Window length G (McLyman)", "Geometry", "m", 0.02)
            .when("model", &["Geometry"])
            .when("fringing", &["true"])
            .when("fringing_model", &["McLyman"])
            .help("Winding window length G [m] in McLyman's fringing factor F = 1 + (g/√A)·ln(2G/g) (active when G > g/2)."),
        slot_pitch: num("Slot pitch τ_s (Carter)", "Geometry", "m", 0.01)
            .when("model", &["Geometry"])
            .when("fringing", &["true"])
            .when("fringing_model", &["Carter"])
            .help("Center-to-center stator or rotor slot pitch τ_s [m] used in Carter's air-gap slotting factor k_C = τ_s / (τ_s − γ·g)."),
        slot_opening: num("Slot opening b_s (Carter)", "Geometry", "m", 0.003)
            .when("model", &["Geometry"])
            .when("fringing", &["true"])
            .when("fringing_model", &["Carter"])
            .help("Width of the slot opening b_s [m] facing the air gap in Carter's slotting factor (0 disables slotting increase)."),
        axis: vec3("Motion axis (3D mech)", "Motion", "-", [0.0, 0.0, 1.0])
            .when("model", &["Geometry"])
            .help("Unit direction vector along which a wired 3D rigid body's displacement x is projected and along which the virtual-work force is applied."),
        stroke_scale: num("Gap sensitivity dg/dx", "Motion", "m/m or m/rad", 1.0)
            .when("model", &["Geometry"])
            .help("Change in gap per unit displacement along axis (or per rad on a shaft): g(x) = g_0 + stroke_scale·x."),
        gap_min: num("Minimum gap clamp", "Motion", "m", 1e-6)
            .when("model", &["Geometry"])
            .help("Lower floor [m] on effective gap g(x) to prevent zero-gap reluctance singularity and represent non-magnetic pole coatings or residual stop clearance."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `mag_core`.
    pub struct MagCoreParams {
        length: num("Magnetic path length l_c", "Geometry", "m", 0.2)
            .help("Mean magnetic flux path length l_c [m] through this core branch; MMF drop is H·l_c and core volume is l_c·A_c·k_stack."),
        area: num("Gross area A_c", "Geometry", "m²", 4e-4)
            .help("Gross cross-sectional area A_c [m²] of the core stack before multiplying by the lamination stacking factor k_stack."),
        k_stack: num("Stacking factor k_stack", "Geometry", "-", 0.95)
            .help("Fraction of gross core area occupied by magnetic material (0 < k_stack ≤ 1): effective area is A_eff = k_stack·A_c (typically 0.93–0.98 for laminated steel, 1.0 for solid/ferrite cores)."),
        material: choice("Core material", "Material", CORE_PRESETS, CORE_PRESETS[0])
            .help("Built-in generic ferromagnetic B(H) curve preset, or Custom to supply your own monotonic B(H) table."),
        bh_curve: func("B-H table B(H)", "Material", "H [A/m]", "B [T]", default_bh_table())
            .when("material", &["Custom"])
            .help("First-quadrant B(H) magnetization points (H [A/m] → B [T]) interpolated with a C¹ monotone PCHIP spline and extended symmetrically for negative H."),
        loss_model: choice("Core loss / hysteresis", "Loss", LOSS_MODELS, LOSS_MODELS[0])
            .help("Core loss or hysteresis model: None, Steinmetz/iGSE (cycle/waveform loss density), Bertotti (hysteresis + eddy + excess separation), or scalar Jiles-Atherton hysteresis ODE."),
        ks: num("Steinmetz k_s", "Loss", "W/(m³·Hz^α·T^β)", 50.0)
            .when("loss_model", &["Steinmetz"])
            .help("Steinmetz coefficient k_s in volumetric sinusoidal loss density p = k_s·f^α·B_pk^β [W/m³]; internally converted to iGSE for arbitrary transient waveforms."),
        alpha: num("Exponent α", "Loss", "-", 1.6)
            .when("loss_model", &["Steinmetz", "Bertotti"])
            .help("Frequency exponent α in Steinmetz (p = k_s·f^α·B_pk^β), or hysteresis flux-density exponent α in Bertotti (k_h·f·B_pk^α; typically 1.6–2.0)."),
        beta: num("Flux exponent β", "Loss", "-", 2.0)
            .when("loss_model", &["Steinmetz"])
            .help("Peak flux-density exponent β in the Steinmetz/iGSE law p = k_s·f^α·B_pk^β (typically 1.8–2.6 for electrical steels and ferrites)."),
        kh: num("Bertotti hysteresis k_h", "Loss", "W·s/(m³·T^α)", 100.0)
            .when("loss_model", &["Bertotti"])
            .help("Hysteresis loss coefficient k_h in Bertotti's 3-term separation p = k_h·f·B_pk^α + k_c·(f·B_pk)² + k_e·(f·B_pk)^1.5 [W/m³]."),
        kc: num("Bertotti eddy k_c", "Loss", "W·s²/(m³·T²)", 0.2)
            .when("loss_model", &["Bertotti"])
            .help("Classical eddy-current loss coefficient k_c in Bertotti's law (proportional to σ·d² for lamination thickness d and conductivity σ)."),
        ke: num("Bertotti excess k_e", "Loss", "W·s^1.5/(m³·T^1.5)", 1.0)
            .when("loss_model", &["Bertotti"])
            .help("Excess (anomalous) loss coefficient k_e in Bertotti's 3-term separation (scales with (f·B_pk)^1.5)."),
        ms("Ms"): num("Saturation magnetization M_s", "Jiles-Atherton", "A/m", 1.55e6)
            .when("loss_model", &["Jiles-Atherton"])
            .help("Saturation magnetization M_s [A/m] of the Jiles-Atherton anhysteretic curve (B_sat ≈ μ_0·M_s ≈ 1.95 T at 1.55×10⁶ A/m)."),
        a: num("Anhysteretic shape a", "Jiles-Atherton", "A/m", 220.0)
            .when("loss_model", &["Jiles-Atherton"])
            .help("Domain-wall density / Langevin shape parameter a [A/m] controlling the slope of the anhysteretic curve M_an(H_e) = M_s·L(H_e/a)."),
        alpha_ja: num("Mean-field coupling α", "Jiles-Atherton", "-", 5e-4)
            .when("loss_model", &["Jiles-Atherton"])
            .help("Inter-domain Weiss mean-field coupling α in H_e = H + α·M; keep α·M_s/(3a) < 1 to avoid a multi-valued anhysteretic singularity."),
        k_ja: num("Pinning parameter k", "Jiles-Atherton", "A/m", 160.0)
            .when("loss_model", &["Jiles-Atherton"])
            .help("Domain-wall pinning energy parameter k [A/m], setting the coercive field and hysteresis loop width."),
        c_ja: num("Reversibility c", "Jiles-Atherton", "-", 0.20)
            .when("loss_model", &["Jiles-Atherton"])
            .help("Dimensionless reversible magnetization ratio c ∈ [0, 1) representing elastic domain-wall bending relative to irreversible wall displacement."),
        t_ref("T_ref"): num("Reference temperature", "Thermal", "°C", 25.0)
            .help("Reference temperature T_ref [°C] used when the core heat interface is unwired or as the baseline core temperature."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `mag_pm`.
    pub struct MagPmParams {
        grade: choice("Magnet grade", "Material", PM_GRADES, PM_GRADES[0])
            .help("Built-in generic permanent-magnet material preset (remanence B_r, recoil permeability μ_rec, intrinsic coercivity H_cJ), or Custom to enter your own parameters."),
        br("Br"): num("Remanence B_r (at T_ref)", "Material", "T", 1.28)
            .when("grade", &["Custom"])
            .help("Residual flux density along magnetization direction at reference temperature."),
        mu_rec: num("Recoil permeability μ_rec", "Material", "-", 1.05)
            .when("grade", &["Custom"])
            .help("Relative recoil permeability μ_rec = (1/μ_0)·dB/dH along the second-quadrant demagnetization recoil line (typically 1.03–1.10 for NdFeB/SmCo, 1.05–1.2 for ferrite)."),
        hcj("Hcj"): num("Intrinsic coercivity H_cJ (at T_ref)", "Material", "A/m", 9.5e5)
            .when("grade", &["Custom"])
            .help("Demagnetization threshold against reverse field H_parallel < -H_cJ(T)."),
        alpha_br("alpha_Br"): num("Temperature coeff α_Br", "Thermal", "1/K", -0.0012)
            .help("Linear temperature drift B_r(T) = B_r,0·(1 + α_Br·(T − T_ref)); typical −0.0012/K for NdFeB."),
        alpha_hcj("alpha_Hcj"): num("Temperature coeff α_HcJ", "Thermal", "1/K", -0.0055)
            .help("Linear temperature drift H_cJ(T) = H_cJ,0·(1 + α_HcJ·(T − T_ref)); typical −0.0055/K for NdFeB."),
        t_ref("T_ref"): num("Reference temperature", "Thermal", "°C", 25.0)
            .help("Reference temperature T_ref [°C] at which B_r and H_cJ are specified for thermal drift scaling."),
        length: num("Magnet length l_m", "Geometry", "m", 0.01)
            .help("Magnet thickness l_m [m] along the magnetization axis; sets open-circuit MMF F_oc = B_r·l_m/(μ_0·μ_rec) and internal reluctance l_m/(μ_0·μ_rec·A_m)."),
        area: num("Magnet area A_m", "Geometry", "m²", 4e-4)
            .help("Cross-sectional pole area A_m [m²] perpendicular to magnetization; sets short-circuit remanent flux Φ_r = B_r·A_m."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `mag_flux_probe`.
    pub struct MagFluxProbeParams {
        area: num("Effective cross-section A", "Main", "m²", 1e-4)
            .help("Reference area A [m²] used to convert the measured branch flux Φ [Wb] into flux density B = Φ/A [T]."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `mag_domain_2d`.
    pub struct MagDomain2dParams {
        formulation: choice("Formulation", "Solver", FORMULATIONS, FORMULATIONS[0])
            .help("Magnetostatic: DC/steady nonlinear B(H) with no eddy currents. Time-harmonic (MQS): complex phasor eddy-current solve at freq. Transient (MQS): time-stepping eddy-current and circuit-coupled solve."),
        depth: num("Out-of-plane depth L_eff", "Geometry", "m", 0.05)
            .help("Active axial/extrusion length L_eff [m] perpendicular to the 2D plane; scales flux linkage, inductance, losses, stored energy, and forces/torques linearly."),
        elem: choice("Element order", "Mesh", ELEM_2D, ELEM_2D[0])
            .help("2D triangular element order: Tri3 (linear A_z, piecewise-constant B, fastest) or Tri6 (quadratic A_z, linear B within elements, higher accuracy on curved air gaps)."),
        size: num("Target element size", "Mesh", "m", 0.005)
            .help("Target edge length [m] for automatic 2D mesh generation; refine around thin air gaps and eddy-current skin depths."),
        air_bc: choice("Outer boundary", "Boundary", AIR_BCS_2D, AIR_BCS_2D[0])
            .help("Boundary condition on the outer air boundary: Dirichlet A=0 (flux-parallel wall, zero normal B) or Kelvin far-field (open-boundary transformation approximating infinite space)."),
        freq: num("Harmonic frequency", "Solver", "Hz", 50.0)
            .when("formulation", &["Time-harmonic (MQS)"])
            .help("Excitation frequency f [Hz] (ω = 2πf) for Time-harmonic (MQS) complex eddy-current analysis."),
        rt_newton_tol: num("Newton tolerance", "Solver", "-", 1e-11)
            .help("Relative Newton-Raphson residual convergence tolerance for nonlinear B(H) iterations (default 1e-11)."),
        regions: text("Inline regions JSON (fallback)", "Geometry", "")
            .help("Optional JSON array/object of multi-region 2D shapes and materials when no GeometryAsset is bound."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `mag_domain_axi`.
    pub struct MagDomainAxiParams {
        formulation: choice("Formulation", "Solver", FORMULATIONS, FORMULATIONS[0])
            .help("Magnetostatic: DC/steady nonlinear B(H) with no eddy currents. Time-harmonic (MQS): complex phasor eddy-current solve at freq. Transient (MQS): time-stepping eddy-current and circuit-coupled solve."),
        elem: choice("Element order", "Mesh", ELEM_2D, ELEM_2D[0])
            .help("Meridional triangular element order: Tri3 (linear u = r·A_φ) or Tri6 (quadratic u with L'Hôpital axis evaluation of B_z at r = 0)."),
        size: num("Target element size", "Mesh", "m", 0.005)
            .help("Target edge length [m] in the meridional (r, z) mesh; use fine elements across air gaps and conductive skin depths."),
        air_bc: choice("Outer boundary", "Boundary", AIR_BCS_2D, AIR_BCS_2D[0])
            .help("Outer air-box boundary condition: Dirichlet A=0 (u = 0 on outer boundary, flux parallel to boundary) or Kelvin far-field open-boundary mapping."),
        freq: num("Harmonic frequency", "Solver", "Hz", 50.0)
            .when("formulation", &["Time-harmonic (MQS)"])
            .help("Excitation frequency f [Hz] (ω = 2πf) for Time-harmonic (MQS) complex eddy-current analysis."),
        rt_newton_tol: num("Newton tolerance", "Solver", "-", 1e-11)
            .help("Relative Newton-Raphson residual convergence tolerance for nonlinear B(H) iterations (default 1e-11)."),
        regions: text("Inline regions JSON (fallback)", "Geometry", "")
            .help("Optional JSON array/object of meridional (r >= 0, z) shapes and materials when no GeometryAsset is bound."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `mag_domain_3d`.
    pub struct MagDomain3dParams {
        solver: choice("3D solver", "Solver", SOLVERS_3D, SOLVERS_3D[0])
            .help("Scalar potential (φ_m/φ_r): fast magnetostatic nodal solver using analytic Biot-Savart coils (Circular loop, Coaxial solenoid, Rect loop). Edge elements (H(curl) A-V): vector-potential solver supporting Region/Mesh coils and MQS eddy currents."),
        formulation: choice("Formulation", "Solver", FORMULATIONS, FORMULATIONS[0])
            .help("Magnetostatic: steady nonlinear solve without eddy currents. Time-harmonic (MQS) and Transient (MQS): eddy-current formulations (requires Edge elements H(curl) solver)."),
        elem: choice("Element order", "Mesh", ELEM_3D, ELEM_3D[0])
            .help("Tetrahedral element order: Tet4 (linear nodal / lowest-order edge elements) or Tet10 (quadratic nodal elements for Scalar potential)."),
        size: num("Target element size", "Mesh", "m", 0.01)
            .help("Target tetrahedral edge length [m] for automatic 3D meshing; smaller values improve accuracy at higher memory and solve cost."),
        gauge: choice("Edge gauge", "Solver", GAUGES_3D, GAUGES_3D[0])
            .when("solver", &["Edge elements (H(curl) A-V)"])
            .help("Gauge fixing for the static curl-curl nullspace of A: Tree-cotree eliminates spanning-tree edges, Regularized adds small mass penalty ε·(A, A), and Tree-cotree + reg combines both."),
        edge_linear: choice("Edge linear solver", "Solver", EDGE_LINEAR_3D, EDGE_LINEAR_3D[0])
            .when("solver", &["Edge elements (H(curl) A-V)"])
            .when("gauge", &["Regularized"])
            .help(
                "Linear solver of the static Newton steps with the Regularized gauge. Direct (Cholesky / LU): sparse factorization (default). \
                 CG + AMS: conjugate gradients preconditioned by the auxiliary-space Maxwell solver (Hiptmair-Xu), memory linear in the edges, \
                 meant for large Regularized-gauge models where the factorization runs out of memory or time. Not yet benchmarked at the small \
                 regularization used here (1e-6); when CG does not converge, the step falls back to the direct solver and the log says so.",
            ),
        air_bc: choice("Outer boundary", "Boundary", AIR_BCS_3D, AIR_BCS_3D[0])
            .help("Outer boundary condition: Dirichlet (grounded) fixes φ = 0 or tangential A×n = 0 (flux-parallel wall); Natural (Neumann) leaves flux normal to the boundary."),
        freq: num("Harmonic frequency", "Solver", "Hz", 50.0)
            .when("formulation", &["Time-harmonic (MQS)"])
            .help("Excitation frequency f [Hz] (ω = 2πf) for Time-harmonic (MQS) complex eddy-current analysis."),
        rt_newton_tol: num("Newton tolerance", "Solver", "-", 1e-11)
            .help("Relative Newton-Raphson residual convergence tolerance for nonlinear B(H) iterations (default 1e-11)."),
        regions: text("Inline regions JSON (fallback)", "Geometry", "")
            .help("Optional JSON array/object of 3D solid regions and materials when no GeometryAsset is bound."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `mag_winding`.
    pub struct MagWindingParams {
        region: text("Region tag (go)", "Geometry", "coil")
            .help("Name of the forward (+polarity) coil region in the bound magnetic domain mesh or inline regions JSON."),
        return_region: text("Return region tag (optional, -polarity)", "Geometry", "")
            .help("Optional name of the return (−polarity) conductor region carrying equal and opposite current in 2D planar windings; leave empty for single-region or axisymmetric coils."),
        conductor_type("type"): choice("Conductor type", "Main", WINDING_TYPES, WINDING_TYPES[0])
            .help("Stranded: uniform current density J = N·i/A_coil across fine insulated turns (no skin/proximity eddies). Solid conductor: massive single-turn bar solving full eddy-current redistribution using σ."),
        turns: int("Turns N", "Main", 100)
            .help("Number of series turns N in a stranded coil (scales MMF, flux linkage, and back-EMF; solid conductors use 1 turn per region)."),
        fill: num("Copper fill factor", "Main", "-", 0.5)
            .help("Slot/window conductor fill fraction (0 < fill ≤ 1) used when computing effective copper cross-section and automatic DC resistance."),
        polarity: int("Polarity (+1 / -1)", "Main", 1)
            .help("Current orientation sign (+1 or −1) multiplying the winding current in the go region (and inverted in return_region)."),
        r_dc: num("DC resistance (0 = auto/none)", "Electrical", "Ω", 0.0)
            .help("Active-length DC resistance R_dc [Ω] at T_ref for stranded windings (0 uses zero active resistance unless r_end is set; ignored for solid conductors whose active resistance comes from σ)."),
        r_end: num("End-turn resistance R_end", "Electrical", "Ω", 0.0)
            .help("Additional series resistance R_end [Ω] at T_ref representing out-of-plane end turns and leads outside the FE domain."),
        l_end: num("End-turn inductance L_end", "Electrical", "H", 0.0)
            .help("Additional series leakage inductance L_end [H] for out-of-plane end turns not captured by a 2D FE cross-section."),
        sigma: num("Conductivity σ (at T_ref)", "Thermal", "S/m", 5.8e7)
            .help("Electrical conductivity σ [S/m] at T_ref (≈ 5.8×10⁷ S/m for annealed copper, 3.5×10⁷ S/m for aluminium); governs eddy currents in Solid conductor mode."),
        alpha_r: num("Resistance temp coeff α_r", "Thermal", "1/K", 0.00393)
            .help("Linear temperature coefficient of resistance [1/K] (≈ 0.00393/K for copper): scales R(T) = R_ref·(1 + α_r·(T − T_ref)) and σ(T) inversely."),
        t_ref("T_ref"): num("Reference temperature", "Thermal", "°C", 25.0)
            .help("Reference temperature T_ref [°C] at which R_dc, R_end, and σ are specified."),
        i_src: func("Current i(t) (when p/n open)", "Main", "t [s]", "A", FnSpec::Const { v: 1.0 })
            .help("Prescribed current when p and n are not wired to an electrical circuit."),
        ac_mag: num("AC current magnitude", "AC analysis", "A", 1.0)
            .when("@study", FREQ_STUDY)
            .help("Peak/phasor current amplitude [A] driving this winding in Time-harmonic (MQS) or Steady State AC studies when electrical pins are open."),
        ac_phase: num("AC phase", "AC analysis", "deg", 0.0)
            .when("@study", FREQ_STUDY)
            .help("Phase angle [deg] of the harmonic current phasor in Time-harmonic (MQS) or Steady State AC studies."),
        coil_shape: choice("3D Biot-Savart shape", "3D Coil", COIL_SHAPES_3D, COIL_SHAPES_3D[0])
            .help("Region / Mesh: the winding's region(s) carry a solenoidal current (cut-plane potential), which only the 3D edge solver (H(curl)) drives. Circular loop, Coaxial solenoid, Rect loop: analytic Biot-Savart sources, which only the 3D scalar potential solver (φ_r / two-potential) drives. A winding whose shape does not match the 3D solver carries no current and is reported as a model error."),
        center: vec3("Coil center", "3D Coil", "m", [0.0, 0.0, 0.0])
            .help("Analytic shapes: center of the loop or solenoid. Region / Mesh: a point on the cut plane through which the coil current is imposed (the plane contains the axis)."),
        axis: vec3("Coil axis / normal", "3D Coil", "-", [0.0, 0.0, 1.0])
            .help("Analytic shapes: coil axis (loop normal). Region / Mesh: axis the current circulates around; the cut plane contains it."),
        radius: num("Inner / loop radius", "3D Coil", "m", 0.05)
            .when("coil_shape", &["Circular loop", "Coaxial solenoid", "Rect loop"])
            .help("Circular loop: loop radius [m]. Coaxial solenoid: inner radius [m]. Rect loop: half-width [m] along the first in-plane axis (full width = 2·radius)."),
        r_outer: num("Outer radius / span v", "3D Coil", "m", 0.06)
            .when("coil_shape", &["Coaxial solenoid", "Rect loop"])
            .help("Coaxial solenoid: outer winding radius [m] (≥ inner radius). Rect loop: half-height [m] along the second in-plane axis (full span = 2·r_outer)."),
        coil_len: num("Axial length / cross thickness", "3D Coil", "m", 0.02)
            .when("coil_shape", &["Coaxial solenoid", "Rect loop"])
            .help("Coaxial solenoid: axial length [m] along the coil axis. Rect loop: square wire-bundle cross-section side length [m]."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `mag_magnet`.
    pub struct MagMagnetParams {
        region: text("Region tag", "Geometry", "magnet")
            .help("Name of the permanent-magnet sub-domain region in the bound FE domain mesh or inline regions JSON."),
        grade: choice("Magnet grade", "Material", PM_GRADES, PM_GRADES[0])
            .help("Built-in generic permanent-magnet material preset (remanence B_r, recoil permeability μ_rec, intrinsic coercivity H_cJ), or Custom to enter your own parameters."),
        br("Br"): num("Remanence B_r (at T_ref)", "Material", "T", 1.28)
            .when("grade", &["Custom"])
            .help("Residual flux density along magnetization direction at reference temperature."),
        mu_rec: num("Recoil permeability μ_rec", "Material", "-", 1.05)
            .when("grade", &["Custom"])
            .help("Relative recoil permeability μ_rec = (1/μ_0)·dB/dH along the second-quadrant demagnetization recoil line (typically 1.03–1.10 for NdFeB/SmCo, 1.05–1.2 for ferrite)."),
        hcj("Hcj"): num("Intrinsic coercivity H_cJ (at T_ref)", "Material", "A/m", 9.5e5)
            .when("grade", &["Custom"])
            .help("Demagnetization threshold against reverse field H_parallel < -H_cJ(T)."),
        alpha_br("alpha_Br"): num("Temperature coeff α_Br", "Thermal", "1/K", -0.0012)
            .help("Linear temperature drift B_r(T) = B_r,0·(1 + α_Br·(T − T_ref)); typical −0.0012/K for NdFeB."),
        alpha_hcj("alpha_Hcj"): num("Temperature coeff α_HcJ", "Thermal", "1/K", -0.0055)
            .help("Linear temperature drift H_cJ(T) = H_cJ,0·(1 + α_HcJ·(T − T_ref)); typical −0.0055/K for NdFeB."),
        t_ref("T_ref"): num("Reference temperature", "Thermal", "°C", 25.0)
            .help("Reference temperature T_ref [°C] at which B_r and H_cJ are specified for thermal drift scaling."),
        dir_mode: choice("Magnetization pattern", "Orientation", DIR_MODES, DIR_MODES[0])
            .help("Spatial orientation of the remanent magnetization vector: Uniform along dir, Radial outward/alternating from origin, or continuous Halbach array around origin."),
        dir: vec3("Magnetization direction", "Orientation", "-", [0.0, 1.0, 0.0])
            .when("dir_mode", &["Uniform"])
            .help("Direction vector of uniform remanent magnetization B_r (normalized automatically to unit length)."),
        pole_pairs: int("Pole pairs (Halbach / radial)", "Orientation", 4)
            .when("dir_mode", &["Radial", "Halbach"])
            .help("Number of magnetic pole pairs p around a full 360° circle for Radial or Halbach magnetization patterns."),
        origin: vec3("Pattern center", "Orientation", "m", [0.0, 0.0, 0.0])
            .when("dir_mode", &["Radial", "Halbach"])
            .help("Center point [m] from which the azimuthal angle θ is measured for Radial and Halbach magnetization patterns."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `mag_motion_link`.
    pub struct MagMotionLinkParams {
        region: text("Moving region(s) (comma-sep)", "Geometry", "rotor")
            .help("Comma-separated names of the FE domain regions that move with the coupled body/shaft and on which electromagnetic force/torque is integrated."),
        air_regions: text("Air/gap regions (optional)", "Geometry", "air,gap")
            .help("Comma-separated names of surrounding air-gap regions whose elements adjacent to the moving body are used for Arkkio, MST, or virtual-work force evaluation."),
        motion: choice("Motion type", "Motion", MOTION_TYPES, MOTION_TYPES[0])
            .help("Rotation: couples angular position and electromagnetic torque about axis through origin. Translation: couples linear displacement and force along axis."),
        axis: vec3("Motion / rotation axis", "Motion", "-", [0.0, 0.0, 1.0])
            .help("Unit vector defining the rotation axis (Rotation) or linear translation direction (Translation); for 2D planar domains, use (0, 0, 1) for rotation."),
        origin: vec3("Torque / gap origin", "Motion", "m", [0.0, 0.0, 0.0])
            .help("Fixed world point [m] about which the electromagnetic torque r × F is computed and at which the force acts (it does not follow the body), and the center of the circular sliding band. The lever arm to the center of mass of the body is evaluated with the current pose, so any offset and any body orientation are handled. The reaction on the stator uses the same point."),
        sliding_band: boolean("Sliding-band mortar interface (2D)", "Motion", false)
            .help("Enable a non-conforming circular sliding-band mortar interface in a 2D planar domain so the rotor mesh rotates smoothly without remeshing."),
        gap_radius: num("Air-gap sliding radius", "Motion", "m", 0.03)
            .when("sliding_band", &["true"])
            .help("Radius [m] of the circular sliding-band interface centered at origin inside the air gap."),
        rotor_region: text("Rotor side regions (comma-sep)", "Motion", "rotor")
            .when("sliding_band", &["true"])
            .help("Comma-separated FE regions belonging to the rotating side of the 2D sliding-band interface."),
        stator_region: text("Stator air-gap region (optional)", "Motion", "air")
            .when("sliding_band", &["true"])
            .help("Optional stator-side air-gap region name bordering the outer side of the 2D sliding band."),
        sym_mult: num("Sector symmetry multiplier", "Motion", "-", 1.0)
            .help("Periodic sector count (≥ 1) multiplying computed torque/force to full-machine values and setting the sliding-band periodic sector angle 2π/sym_mult."),
        force_method: choice("Force / torque method", "Force", FORCE_METHODS, FORCE_METHODS[0])
            .help("Arkkio / MST: integrates the Maxwell stress tensor (or Arkkio's radial air-gap formula for rotating machines) over air-gap elements. Virtual work: Coulomb-Eggs virtual-work shell integral over adjacent air elements."),
        map_fe_loads: boolean("Map nodal Maxwell/Lorentz forces to FE part", "Force", false)
            .help("Project distributed electromagnetic surface/volume forces onto the mesh nodes of a wired structural FE part (fe_part) for coupled magneto-structural deformation or NVH."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `mag_field_probe`.
    pub struct MagFieldProbeParams {
        pos: vec3("Sample coordinates (x, y, z)", "Main", "m", [0.0, 0.0, 0.0])
            .help("Spatial location [m] inside the FE domain where the magnetic field is sampled (in 2D planar use (x, y, 0); in 2D axisymmetric use (r, z, 0) with r ≥ 0)."),
        component: choice("Signal component", "Main", PROBE_COMPONENTS, PROBE_COMPONENTS[0])
            .help("Field quantity routed to the signal output pin 'out': |B|, Bx, By, Bz [T], |H| [A/m], Az (2D A_z [Wb/m] or axi r·A_φ [Wb], unavailable in 3D), or Jz [A/m²]."),
        radius: num("Averaging radius (0 = point)", "Main", "m", 0.0)
            .help("Radius [m] of a circular (2D) or spherical (3D) region over which element field values are averaged; 0 samples directly at pos."),
    }
}
