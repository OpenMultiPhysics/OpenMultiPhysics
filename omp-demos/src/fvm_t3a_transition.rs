#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Bypass transition on the ERCOFTAC T3A flat plate: two `fvm_flow_2d` components on the same
/// "Flat plate" mesh, k-ω SST alone and k-ω SST with Menter's one-equation γ transition model (2015).
///
/// Reference: T3A (Roach & Brierley 1992; Savill 1993): U = 5.4 m/s, Tu ≈ 3.3 % at the leading edge,
/// μ_t/μ ≈ 12; transition starts at Re_x ≈ 1.4·10⁵ and is complete by Re_x ≈ 3·10⁵. Inlet ℓ from
/// ν_t/ν = 12: ℓ = 12 ν / (C_μ^¼ √k) = 1.46 mm with k = 1.5 (0.034 U)². Prototype with the same closure
/// (boundary-layer marching): C_f minimum at Re_x 1.45·10⁵, 1.3 × Blasius at 1.67·10⁵, 0.95-0.97
/// C_f,Schlichting from Re_x 3·10⁵ (validation test `fvm_t3a_transition` on this mesh: onset 1.0-2.5·10⁵,
/// C_f ≥ 0.8 Schlichting downstream).
pub fn build() -> Project {
    let mut bld = B::new(
        "Flat-plate bypass transition (ERCOFTAC T3A) - k-omega SST with and without the gamma transition model",
        "Air at 5.4 m/s over a 1.5 m flat plate with 3.3 % free-stream turbulence at the leading edge (ERCOFTAC T3A, Re_L = 5.4e5), solved \
twice on the same 7 800-cell mesh resolved to the wall (first-cell y+ below 1, Low-Re wall treatment): k-omega SST alone, and SST with \
Menter's one-equation intermittency (gamma) model. Inlet: Tu = 3.4 % 0.05 m upstream of the leading edge and length scale 1.46 mm \
(nu_t/nu = 12 at the plate). Check against the experiment: compare the curve 'skin friction C_f along the plate' of each component with \
the laminar 'C_f laminar (Blasius 0.664/sqrt(Re_x))' and turbulent 'C_f turbulent (Schlichting)' curves. SST alone is turbulent from the \
leading edge (C_f well above Blasius from the start). With the gamma model C_f stays near the Blasius curve (about 1.1-1.2 times it, the \
free-stream turbulence raises laminar C_f slightly) up to the measured start of transition at Re_x = 1.4e5, rises to the turbulent curve \
by Re_x = 3e5 and then follows Schlichting within about 5-10 %. The metric 'transition onset Re_x (C_f > 1.3 Blasius)' should be about \
1.4-1.7e5 (measured start 1.4e5). Fields: intermittency gamma (0 in the laminar boundary layer, 1 in the free stream and the turbulent \
boundary layer) and turbulent kinetic energy.",
    );
    let params = |transition: bool| -> Vec<(&'static str, Value)> {
        vec![
            ("shape", ch("Flat plate")),
            ("length", n(1.5)),
            ("height", n(0.15)),
            ("l_up", n(0.05)),
            ("nx", i(120)),
            ("ny", i(60)),
            ("y1", n(5e-5)),
            ("rho", n(1.2)),
            ("mu", n(1.8e-5)),
            ("turbulence", ch("k-ω SST")),
            ("wall_treat", ch("Low-Re (resolve to y⁺ ≈ 1)")),
            ("transition", b(transition)),
            ("u_in", n(5.4)),
            ("profile", ch("Uniform")),
            ("tu", n(0.034)),
            ("l_turb", n(1.46e-3)),
            ("p_out", n(0.0)),
            ("alpha_u", n(0.9)),
            ("max_iter", i(5000)),
            ("tol", n(1e-5)),
            ("probe", v3(0.5, 0.002, 0.0)),
            ("profile_x", n(1.0)),
        ]
    };
    let dom = bld.add(
        "cfd_domain",
        "FlatPlateDomain",
        240.0,
        200.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("fluid", ch("Custom")),
            ("rho", n(1.2)),
            ("nu", n(1.8e-5 / 1.2)),
            ("u_inf", f(FnSpec::Const { v: 5.4 })),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("Far field (free stream)")),
        ],
    );
    bld.set_geom(dom, rect_asset("FlatPlateDomain", [0.725, 0.075], [1.55, 0.15], 0.0));
    let inlet = bld.add(
        "cfd_inlet",
        "AirInlet",
        80.0,
        200.0,
        &[
            ("mode", ch("Gas jet")),
            ("flow", f(FnSpec::Const { v: 1.2 * 5.4 * 0.15 })),
            ("T", f(FnSpec::Const { v: 293.15 })),
        ],
    );
    let sst = bld.add("fvm_flow_2d", "Plate SST", 480.0, 120.0, &params(false));
    let sst_g = bld.add("fvm_flow_2d", "Plate SST + gamma", 480.0, 280.0, &params(true));
    bld.con(inlet, "domain", dom, "objects");
    bld.con(sst, "fluid", dom, "objects");
    bld.con(sst_g, "fluid", dom, "objects");
    bld.note(280.0, 40.0, "Same plate and inlet; compare C_f(Re_x) of both with the Blasius and Schlichting curves (T3A onset Re_x = 1.4e5).");
    let s = &mut bld.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    bld.p
}
