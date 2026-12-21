//! Component library definitions and documentation hooks for the finite element (`fe`) domain:
//! `fe_line`, `fe_shell`, and `fe_solid` (plus documentation notes for `fe_rbe2` and `fe_rbe3`).
//!
//! `numerics` layer: depends only on `crate::comp_def` (`schema`), `crate::model` (`schema`),
//! and `super` (`fe`).

use super::params::{
    FeContactParams, FeLineParams, FeReductionParams, FeShellParams, FeSolidModeParams, FeSolidParams, LINE_MODAL,
    PH_ELASTIC, SHELL_MODAL, SOLID_MODAL,
};
use super::{PartDim, element_labels};
use crate::comp_def::{Cat, CompDef, Dim, Domain, ParamDef, ParamKind, Side, interface, pd};
use crate::model::Value;

fn elems_1d() -> Vec<&'static str> {
    element_labels(PartDim::Line)
}

fn elems_2d() -> Vec<&'static str> {
    element_labels(PartDim::Shell)
}

fn elems_3d() -> Vec<&'static str> {
    element_labels(PartDim::Solid)
}

/// Library component definitions for 1D, 2D, and 3D finite element parts (`fe_line`, `fe_shell`,
/// `fe_solid`).
pub fn defs() -> Vec<CompDef> {
    let mut v = Vec::with_capacity(3);

    // ------------------------------------------------------------------ 1D part
    let mut p = vec![pd(
        "element",
        "Element type",
        "Elements",
        ParamKind::DynChoice(elems_1d),
        Value::Choice("Euler beam".into()),
    )];
    p.extend(FeLineParams::param_defs());
    p.extend(FeContactParams::param_defs());
    p.extend(FeReductionParams::param_defs().into_iter().map(|r| r.when("element", LINE_MODAL)));
    v.push(CompDef {
        kind: "fe_line",
        name: "FE Line Part",
        dim: Dim::D1,
        cat: Cat::Flexible,
        also: &[],
        icon: "〰",
        chrono: "ChMesh + ChElementBeam* / ChElementCableANCF / ChElementBar / ChElementSpring",
        description: "General 1D finite element part: lines, arcs, polylines, helices or imported points, meshed with beam, cable, truss or spring elements. Connection areas (ends, painted or listed nodes) become interfaces. Results include the peak section forces and moments (N, Vy, Vz, T, My, Mz): evaluated in the Euler / Timoshenko / cable elements, recovered by equilibrium of the internal nodal forces for IGA and ANCF beams.",
        interfaces: vec![],
        params: p,
    });

    // ------------------------------------------------------------------ 2D part
    let mut p = vec![pd(
        "element",
        "Element type",
        "Elements",
        ParamKind::DynChoice(elems_2d),
        Value::Choice("Reissner shell (4-node)".into()),
    )];
    p.extend(FeShellParams::param_defs());
    p.extend(FeContactParams::param_defs());
    p.extend(FeReductionParams::param_defs().into_iter().map(|r| r.when("element", SHELL_MODAL)));
    v.push(CompDef {
        kind: "fe_shell",
        name: "FE Shell Part",
        dim: Dim::D2,
        cat: Cat::Flexible,
        also: &[],
        icon: "▱",
        chrono: "ChMesh + ChElementShellReissner4 / ChElementShellANCF_3423|3443|3833 / ChElementShellBST",
        description: "General shell part: rectangles, circles, ellipses and polygons combined with boolean operations in a plane, or an imported STL/OBJ surface, meshed with any shell element.",
        interfaces: vec![],
        params: p,
    });

    // ------------------------------------------------------------------ 3D part
    let mut p = FeSolidModeParams::param_defs();
    p.push(pd(
        "element",
        "Element type",
        "Elements",
        ParamKind::DynChoice(elems_3d),
        Value::Choice("Tetra 4 (corotational)".into()),
    ));
    p.extend(FeSolidParams::param_defs());
    p.extend(FeContactParams::param_defs());
    let red: Vec<ParamDef> = FeReductionParams::param_defs()
        .into_iter()
        .map(|r| r.when("physics", PH_ELASTIC).when("element", SOLID_MODAL))
        .collect();
    p.extend(red);
    v.push(CompDef {
        kind: "fe_solid",
        name: "FE Solid Part",
        dim: Dim::D3,
        cat: Cat::Flexible,
        also: &[],
        icon: "◭",
        chrono: "ChMesh + ChElementTetraCorot_4|10 / ChElementHexaCorot_8|20 / ChElementHexaANCF_3813|3813_9|3843 / ChElementTetraCorot_4_P; ChFEModel* (multiphysics)",
        description: "General solid part: boxes, spheres, cylinders, cones, tori and ellipsoids combined with boolean operations, imported STL/OBJ surfaces (CAD exports) or imported volume meshes; meshed with tetrahedra or hexahedra of order 1 or 2. Physics: elastic, thermal, thermo-elastic, hyperelastic (Neo-Hookean, Mooney-Rivlin, Ogden), elastoplastic (J2 with isotropic / kinematic hardening) or electrostatic. For conducting electrostatics parts (σ > 0), wire the optional 'heat' interface to a thermal network node to transfer volumetric Joule heat P_J = ∫σ(T)|E|² dV and feed temperature back into σ(T). Enable 'electro_force' and wire electrode 'mech' interfaces to mechanical structures for two-way Maxwell surface traction and ALE dielectric mesh-morphing feedback.",
        interfaces: vec![interface("heat", Domain::Heat, false, Side::Bottom)],
        params: p,
    });

    v
}

/// Per-attribute documentation help overrides for finite element part kinds (`fe_*`).
pub fn specific_help(kind: &str, key: &str) -> Option<&'static str> {
    Some(match (kind, key) {
        ("fe_line", "alpha") => {
            "Rayleigh mass-proportional damping α: damping matrix C = α·M + β·K. Damps low frequencies."
        }
        ("fe_line" | "fe_shell" | "fe_solid", "beta") => {
            "Rayleigh stiffness-proportional damping β: C = α·M + β·K. Damps high frequencies; the modal damping ratio of mode i is ζ ≈ β·ω_i / 2."
        }
        ("fe_solid", "eps") => {
            "Electric permittivity ε of the part (F/m), ε = ε_r·ε0 with ε0 = 8.854e-12 F/m. Electrostatics: the default material of the part; a Dielectric Region overrides it in its elements."
        }
        ("fe_solid", "sigma") => {
            "Electric conductivity σ (S/m) of an electrostatics part; 0 is a perfect insulator. With σ > 0 free charge relaxes with the time ε/σ (leaky dielectric), electrodes carry a conduction current, and Joule heat q''' = σ(T)|E|² is generated."
        }
        ("fe_solid", "sigma_tc") => {
            "Linear resistivity temperature coefficient α_T [1/K] in σ(T) = σ_0 / (1 + α_T·(T − T_ref)); 0 disables temperature dependence (default)."
        }
        ("fe_solid", "t_ref") => {
            "Reference temperature T_ref [K] at which the nominal conductivity σ_0 is defined (default 293.15 K)."
        }
        ("fe_solid", "electro_force") => {
            "Enable two-way Maxwell electrostatic surface traction and ALE dielectric mesh morphing when electrode 'mech' interfaces are wired to rigid bodies or structural FE parts (default false)."
        }
        ("fe_shell", "t") => "Shell thickness.",
        ("fe_line", "plastic") | ("fe_line", "yield_n") | ("fe_line", "yield_m") | ("fe_line", "hardening") => {
            "Lumped elastoplasticity of the isogeometric analysis (IGA) Cosserat section with yield forces / moments and linear hardening."
        }
        ("fe_solid", "yield") => {
            "Initial yield stress of the elastoplastic ANCF 3813_9 brick (J2: the uniaxial yield stress) or the cohesion-like strength c of the Drucker-Prager models (its meaning is set by 'Meaning of the yield stress')."
        }
        ("fe_solid", "hardening_slope") => {
            "Linear isotropic hardening modulus (0 = perfectly plastic). J2: the slope of the yield stress against the equivalent plastic strain. Drucker-Prager: the slope of c against the accumulated plastic multiplier (scaled by the cone coefficient ξ)."
        }
        ("fe_solid", "friction_angle") => {
            "Friction angle φ of the linear Drucker-Prager cone √J2 + η p = ξ c with η = tan φ / √3 (p = tr σ / 3, positive in tension). This is the linear Drucker-Prager cone (a circular cone in stress space), not a Mohr-Coulomb match."
        }
        ("fe_solid", "dilatancy") => {
            "Dilatancy angle ψ of the non-associated flow rule (plastic volume change per plastic shear, tan ψ / √3); 0 gives isochoric plastic flow, ψ = φ the associated rule."
        }
        ("fe_solid", "dp_match") => {
            "Which test the Yield stress c is: pure shear (cone intercept), uniaxial compression or uniaxial tension (ξ = 1/√3, (1 − tan φ / 3)/√3 or (1 + tan φ / 3)/√3). With 'Compression', a uniaxial compression test yields at exactly the Yield stress; a confining pressure s raises the axial strength to c + s (3 + 2 tan φ)/(3 − tan φ). Reference: de Souza Neto, Peric, Owen, Computational Methods for Plasticity, 2008, chapters 6 and 8."
        }
        ("fe_solid", "cap_beta") => {
            "Eccentricity of the elliptical cap of the Drucker-Prager cap model (0 selects 0.5 tan φ). The cap closes the cone in hydrostatic compression and moves outward as the soil compacts (see the hardening table)."
        }
        ("fe_solid", "cap_hardening") => {
            "Cap hardening: hydrostatic compression strength p_b [Pa] versus the plastic volumetric compaction α, as 'α:p_b' pairs (commas or lines, α increasing, p_b non-decreasing, at least two pairs). The element's hardening distance is a = (p_b + p_t)/(1 + β) with the cone apex pressure p_t = ξ c / η."
        }
        _ => return None,
    })
}

/// Reference-page component documentation notes for finite element component kinds (`fe_*`).
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "fe_line" | "fe_shell" | "fe_solid" => {
            "Finite element (FE) part defining physics type, element formulation, material and contact behavior independently of geometry.\n\nBind a 1D, 2D or 3D Geometry Asset in the component's Geometry selector and open the [[manual:Geometry Editor|Geometry workspace]] (the top bar 'Geometry' tab or 'Edit geometry…') to design it in CAD or import it, define its interfaces, and make the mesh. Each defined interface becomes an owner interface on the component for joints, supports and loads. You can enable contact per part (surface mesh, node cloud or segment set). See [[manual:Finite element parts]] for element types, materials and meshing and [[manual:Contact]] for contact."
        }
        "fe_rbe2" => {
            "Rigid (RBE2) coupling: the nodes of the wired face move with the reference body as points of it (translations; rotations too for beam / shell nodes), restricted to the CM components in the body axes. Stiffens the face, unlike RBE3. Channels: reaction forces and moments on the reference body (about its origin)."
        }
        "fe_rbe3" => {
            "Distributing (RBE3) coupling: the reference body follows the mean motion of the nodes of the wired face, which stays free to deform. Needs translational FE nodes (corotational / ANCF solids). Channels: reaction forces and moments on the reference body."
        }
        _ => return None,
    })
}
