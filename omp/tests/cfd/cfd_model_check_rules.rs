//! Model-check rules of the CFD components: each bad model must produce an issue (an error or a warning, as stated) whose
//! text contains the quoted fragment, and the neighbouring valid model must not. Structural check of
//! `omp::validate::validate` (the CFD rules live in `cfd/link.rs`); no lattice is run, so it needs no helper and no GPU.
//!
//! The rules guard against a run that would silently drop a physics: a fluid domain outside a Transient study, a free
//! surface mixed with temperature or species (not implemented in the VOF lattice), resolved heat transfer in a fluid
//! without a temperature field or with the detailed coupling (no voxelized wall), a heat interface on an adiabatic
//! body, a far-field acoustic surface in a 2D lattice, rotors in 2D, wave makers without a free surface, objects not
//! wired to a domain, and strong coupling combined with features it does not support.

use crate::common::*;
use omp::cfd::defs::{
    BCS, BODY_SOURCES, COMPRESSIBILITY_MODES, DIMS, FLUIDS, FSI_MODES, HEAT_MODES, PRECISIONS,
    PROBE_MODES, RHEOLOGIES,
};
use omp::demos::txt;
use omp::validate::validate;

const D2: &str = "2D (D2Q9, x–y plane)";
const FS: &str = "Free surface (VOF)";

fn texts(p: &Project) -> Vec<String> {
    validate(p).iter().map(|i| format!("{}{}", if i.error { "[error] " } else { "[warning] " }, i.msg)).collect()
}

/// Fails unless the check of `p` has an issue (an error when `error`, else a warning) containing `needle`.
fn expect(what: &str, p: &Project, error: bool, needle: &str) {
    let issues = validate(p);
    assert!(
        issues.iter().any(|i| i.error == error && i.msg.contains(needle)),
        "{what}: expected {} containing '{needle}', got {:#?}",
        if error { "an error" } else { "a warning" },
        texts(p)
    );
}

/// Fails if the check of `p` has any issue (error or warning) containing `needle`.
fn expect_none(what: &str, p: &Project, needle: &str) {
    assert!(
        !validate(p).iter().any(|i| i.msg.contains(needle)),
        "{what}: unexpected issue containing '{needle}', got {:#?}",
        texts(p)
    );
}

/// A fluid domain with a point probe wired to it (so that the domain is not empty), in a Transient study.
fn domain(params: &[(&str, Value)]) -> (B, u32) {
    let mut b = B::new("bad CFD model", "");
    let d = b.add("cfd_domain", "Box", 300.0, 200.0, params);
    let probe = b.add("cfd_probe", "Probe", 100.0, 200.0, &[]);
    b.con(probe, "domain", d, "objects");
    b.p.study.kind = StudyKind::Transient;
    b.p.study.t_end = 0.1;
    b.p.study.dt = 1e-3;
    (b, d)
}

fn domain_p(params: &[(&str, Value)]) -> Project {
    domain(params).0.p
}

#[test]
fn domain_runs_in_transient_studies_only() {
    let mut p = domain_p(&[]);
    expect_none("Transient study", &p, "CFD runs in the Transient study only");
    for kind in [StudyKind::Static, StudyKind::Modal] {
        p.study.kind = kind;
        expect("CFD domain outside a Transient study", &p, false, "CFD runs in the Transient study only");
    }
}

#[test]
fn free_surface_excludes_temperature_species_and_strong_coupling() {
    let vof = ("free_surface", Value::Bool(true));
    expect(
        "VOF with heat transfer",
        &domain_p(&[vof.clone(), ("thermal", Value::Bool(true))]),
        true,
        "cannot be combined with 'Heat transfer and buoyancy'",
    );
    expect(
        "VOF with a passive temperature",
        &domain_p(&[vof.clone(), ("passive_t", Value::Bool(true))]),
        true,
        "cannot be combined with 'Passive temperature field'",
    );
    expect(
        "VOF with species",
        &domain_p(&[vof.clone(), ("species", txt("N2"))]),
        true,
        "cannot be combined with 'Transported species'",
    );
    expect(
        "VOF with strong coupling",
        &domain_p(&[vof.clone(), ("fsi_iter", i(4))]),
        true,
        "cannot be combined with strong fluid–structure coupling",
    );
    let (kind, key, option) = ("cfd_domain", "fsi", "Detailed for every object");
    assert_eq!(kind, "cfd_domain");
    expect(
        "VOF with detailed coupling for every object",
        &domain_p(&[vof.clone(), (key, ch(option))]),
        true,
        "cannot be combined with 'Detailed for every object'",
    );
    let simplified = ("cfd_domain", "fsi", "Simplified for every object");
    let fp16s = ("cfd_domain", "precision", "FP16S");
    expect_none(
        "VOF with simplified coupling for every object and FP16S precision",
        &domain_p(&[vof.clone(), (simplified.1, ch(simplified.2)), (fp16s.1, ch(fp16s.2))]),
        "cannot be combined",
    );
    expect(
        "VOF with an impossible contact angle",
        &domain_p(&[vof.clone(), ("contact_angle", n(200.0))]),
        true,
        "contact angle",
    );
    // the same domain without the features that clash is accepted
    let ok = domain_p(&[vof]);
    expect_none("plain VOF domain", &ok, "cannot be combined");
    expect_none("plain VOF domain", &ok, "contact angle");
    let no_vof_thermal = domain_p(&[("thermal", Value::Bool(true))]);
    expect_none(&format!("heat transfer without {FS}"), &no_vof_thermal, "cannot be combined");
}

#[test]
fn free_stream_against_no_slip_faces_and_lattice_mach_number() {
    // flow along x through x faces that are no-slip walls: the free stream cannot enter
    let walls =
        domain_p(&[("u_inf", f(FnSpec::Const { v: 1.0 })), ("dir", v3(1.0, 0.0, 0.0)), ("bc_x", ch("No-slip walls"))]);
    expect("free stream into a wall", &walls, false, "the x faces are no-slip walls");
    let open = domain_p(&[("u_inf", f(FnSpec::Const { v: 1.0 })), ("dir", v3(1.0, 0.0, 0.0))]);
    expect_none("free stream through far-field faces", &open, "no-slip walls: the flow cannot enter");
    // a reversing free stream swaps inflow and outflow faces: U(t) = sin(2 pi t / 0.1) over the 0.1 s study
    let rev = domain_p(&[("u_inf", f(FnSpec::Sine { amp: 1.0, freq: 10.0, phase: 0.0, offset: 0.0 }))]);
    expect("reversing free stream", &rev, false, "reverses");
    // lattice Mach number: the 'lattice velocity' above 0.15 loses accuracy
    expect("lattice velocity 0.25", &domain_p(&[("u_lat", n(0.25))]), false, "exceeds 0.15");
    expect_none("lattice velocity 0.1", &domain_p(&[("u_lat", n(0.1))]), "exceeds 0.15");
}

#[test]
fn objects_must_be_wired_to_a_domain() {
    let mut b = B::new("loose objects", "");
    b.add("cfd_body", "Loose body", 0.0, 0.0, &[("source", ch(BODY_SOURCES[1]))]);
    b.add("cfd_rotor", "Loose rotor", 0.0, 200.0, &[]);
    b.p.study.kind = StudyKind::Transient;
    let issues = validate(&b.p);
    let n_loose = issues
        .iter()
        .filter(|i| i.error && i.msg.contains("wire its domain interface to the objects interface"))
        .count();
    assert_eq!(n_loose, 2, "one error for the body and one for the rotor: {:#?}", texts(&b.p));
    // a domain without objects says so
    let mut e = B::new("empty domain", "");
    e.add("cfd_domain", "Box", 0.0, 0.0, &[]);
    e.p.study.kind = StudyKind::Transient;
    expect("domain with no objects", &e.p, false, "no bodies, rotors or probes are wired to the objects interface");
}

#[test]
fn body_heat_rules() {
    let body = |dom: &[(&str, Value)], heat: &str, wire_heat: bool, extra: &[(&str, Value)]| -> Project {
        let (mut b, d) = domain(dom);
        let mut params = vec![("source", ch(BODY_SOURCES[1])), ("heat", ch(heat))];
        params.extend(extra.iter().cloned());
        let body = b.add("cfd_body", "Body", 100.0, 100.0, &params);
        b.con(body, "domain", d, "objects");
        if wire_heat {
            let node = b.add("th_mass", "Node", 100.0, 0.0, &[("c", n(10.0))]);
            b.con(body, "heat", node, "node");
        }
        b.p
    };
    // resolved heat needs the temperature field of the lattice
    expect(
        "resolved heat without a temperature field",
        &body(&[], HEAT_MODES[2], false, &[]),
        true,
        "resolved heat transfer needs 'Heat transfer and buoyancy' on",
    );
    expect_none(
        "resolved heat with a temperature field",
        &body(&[("thermal", Value::Bool(true))], HEAT_MODES[2], false, &[]),
        "resolved heat transfer needs 'Heat transfer and buoyancy'",
    );
    // and the voxelized wall of the simplified coupling
    expect(
        "resolved heat with the detailed coupling",
        &body(&[("thermal", Value::Bool(true)), ("fsi", ch(FSI_MODES[2]))], HEAT_MODES[2], false, &[]),
        true,
        "resolved heat transfer needs the simplified coupling",
    );
    // a heat interface on an adiabatic body is ignored: the model check says so
    expect(
        "heat interface wired to an adiabatic body",
        &body(&[("thermal", Value::Bool(true))], HEAT_MODES[0], true, &[]),
        false,
        "the heat interface is wired but heat transfer is 'Adiabatic'",
    );
    expect_none(
        "heat interface wired to a correlation body",
        &body(&[("thermal", Value::Bool(true))], HEAT_MODES[1], true, &[]),
        "the heat interface is wired but heat transfer is 'Adiabatic'",
    );
    // a correlation body in a fluid without a temperature field: the heat leaves with the free stream at T0
    expect(
        "correlation heat in a fluid without a temperature field",
        &body(&[], HEAT_MODES[1], true, &[]),
        false,
        "its fluid has no temperature field",
    );
    expect_none(
        "correlation heat with a passive temperature",
        &body(&[("passive_t", Value::Bool(true))], HEAT_MODES[1], true, &[]),
        "its fluid has no temperature field",
    );
}

#[test]
fn far_field_surface_rotor_and_wave_maker_need_their_lattice() {
    // FW-H far-field surface in a 2D lattice
    let (mut b, d) = domain(&[("dim", ch(D2))]);
    let fwh = b.add("cfd_probe", "FW-H", 100.0, 300.0, &[("mode", ch(PROBE_MODES[1]))]);
    b.con(fwh, "domain", d, "objects");
    expect("FW-H surface in a 2D domain", &b.p, true, "the FW-H surface needs a 3D domain");
    // 3D, but a non-positive radius
    let (mut b, d) = domain(&[]);
    let fwh = b.add("cfd_probe", "FW-H", 100.0, 300.0, &[("mode", ch(PROBE_MODES[1])), ("fwh_radius", n(0.0))]);
    b.con(fwh, "domain", d, "objects");
    expect("FW-H surface of zero radius", &b.p, true, "the FW-H surface radius must be positive");
    // an observer inside the integration surface
    let (mut b, d) = domain(&[]);
    let fwh = b.add(
        "cfd_probe",
        "FW-H",
        100.0,
        300.0,
        &[
            ("pos", Value::Vec3([0.0, 0.0, 0.0])),
            ("mode", ch(PROBE_MODES[1])),
            ("fwh_radius", n(0.1)),
            ("fwh_observers", txt("0.05, 0, 0")),
        ],
    );
    b.con(fwh, "domain", d, "objects");
    expect("FW-H observer inside the surface", &b.p, true, "lies inside the surface");
    // a rotor needs a 3D lattice
    let (mut b, d) = domain(&[("dim", ch(D2))]);
    let r = b.add("cfd_rotor", "Rotor", 100.0, 300.0, &[]);
    b.con(r, "domain", d, "objects");
    expect("rotor in a 2D domain", &b.p, true, "a rotor needs a 3D CFD domain");
    // a wave maker needs the free surface
    let (mut b, d) = domain(&[]);
    let wave = ("cfd_inlet", "mode", "Wave maker (regular / JONSWAP)");
    let w = b.add(wave.0, "Wave maker", 100.0, 300.0, &[(wave.1, ch(wave.2))]);
    b.con(w, "domain", d, "objects");
    expect("wave maker without a free surface", &b.p, true, "wave-maker mode needs 'Free surface (VOF)' enabled");
    // a liquid region needs the free surface
    let (mut b, d) = domain(&[]);
    let l = b.add("cfd_liquid", "Water", 100.0, 300.0, &[]);
    b.con(l, "domain", d, "objects");
    expect("liquid region without a free surface", &b.p, true, "does not have 'Free surface (VOF)' switched on");
    // the VOF wall-pressure loads need the free surface, an FE solid and a 3D lattice
    let (mut b, d) = domain(&[("dim", ch(D2))]);
    let body =
        b.add("cfd_body", "Wall", 100.0, 300.0, &[("source", ch(BODY_SOURCES[0])), ("vof_loads", Value::Bool(true))]);
    b.con(body, "domain", d, "objects");
    expect("VOF loads without a free surface", &b.p, true, "needs 'Free surface (VOF)' on");
    expect("VOF loads without an FE solid", &b.p, true, "needs an FE solid wired to the 'body' interface");
    expect("VOF loads in a 2D domain", &b.p, true, "needs a 3D domain");
}

#[test]
fn strong_coupling_refuses_unsupported_features() {
    let strong = |extra: &[(&str, Value)]| -> Project {
        let mut params = vec![("fsi_iter", i(4))];
        params.extend(extra.iter().cloned());
        domain_p(&params)
    };
    expect(
        "strong coupling with species",
        &strong(&[("species", txt("N2"))]),
        true,
        "does not support transported species",
    );
    expect(
        "strong coupling with a passive temperature",
        &strong(&[("passive_t", Value::Bool(true))]),
        true,
        "does not support transported species, a passive temperature or reactions",
    );
    expect_none("strong coupling of a plain domain", &strong(&[]), "does not support transported species");
    // heat transfer of a body
    let (mut b, d) = domain(&[("fsi_iter", i(4)), ("thermal", Value::Bool(true))]);
    let body = b.add("cfd_body", "Body", 100.0, 300.0, &[("source", ch(BODY_SOURCES[1])), ("heat", ch(HEAT_MODES[1]))]);
    b.con(body, "domain", d, "objects");
    expect("strong coupling with body heat transfer", &b.p, true, "does not support heat transfer of bodies");
    // the model check of a valid shipped example has none of these errors
    let ok = demo_id("cfd_cylinder_2d");
    expect_none("cfd_cylinder_2d", &ok, "cannot be combined");
    expect_none("cfd_cylinder_2d", &ok, "does not support");
    // 3D duct with parabolic inlet / pressure outlet on z-axis validates cleanly
    // (the x and y faces take the parabolic inlet the same way)
    let ducts = [
        [("cfd_domain", "bc_x", "Parabolic inlet / pressure outlet"), ("cfd_domain", "bc_y", "No-slip walls"), ("cfd_domain", "bc_z", "No-slip walls")],
        [("cfd_domain", "bc_x", "No-slip walls"), ("cfd_domain", "bc_y", "Parabolic inlet / pressure outlet"), ("cfd_domain", "bc_z", "No-slip walls")],
        [("cfd_domain", "bc_x", "No-slip walls"), ("cfd_domain", "bc_y", "No-slip walls"), ("cfd_domain", "bc_z", "Parabolic inlet / pressure outlet")],
    ];
    for duct in ducts {
        let mut params = vec![("dim", ch("3D (D3Q19)"))];
        params.extend(duct.iter().map(|&(_, key, option)| (key, ch(option))));
        let p = domain_p(&params);
        expect_none("3D duct with parabolic faces", &p, "cannot be combined");
        expect_none("3D duct with parabolic faces", &p, "nothing drives the flow");
    }
}

// Reference gas sound speed at default cfd_domain parameters (Air, T0 = 293.15 K, γ = 1.4, c_p = 1005 J/(kg·K)):
// R = c_p (1 - 1/γ) = 287.143 J/(kg·K), c0 = sqrt(γ R T0) ≈ 343.29 m/s.
// Isentropic stagnation temperature: T0,stag = T0 (1 + ((γ - 1)/2) Ma^2).

/// Builds a domain with one immersed body wired to `objects` using the given `heat` mode.
fn domain_with_body(dom: &[(&str, Value)], heat: &str) -> Project {
    let (mut b, d) = domain(dom);
    let body = b.add("cfd_body", "Body", 100.0, 100.0, &[("source", ch(BODY_SOURCES[1])), ("heat", ch(heat))]);
    b.con(body, "domain", d, "objects");
    b.p
}

#[test]
fn low_speed_air_automatic_has_no_compressibility_warnings() {
    // U_ref = 10 m/s -> Ma_ref ≈ 0.0291 (< 0.30): low-Mach incompressible regime.
    let p = domain_p(&[("compressibility", ch(COMPRESSIBILITY_MODES[0])), ("u_ref", n(10.0))]);
    for needle in [
        "forced incompressible mode",
        "precision 'FP16S'",
        "3D D3Q19 lattice",
        "transonic flow",
        "supersonic flow",
        "high-enthalpy / hypersonic flow",
        "high-Mach flow",
        "high-speed liquid flow",
    ] {
        expect_none("low-speed air in Automatic mode", &p, needle);
    }
    // Same check when speed comes only from u_inf with automatic u_ref = 0.
    let p_inf = domain_p(&[
        ("compressibility", ch(COMPRESSIBILITY_MODES[0])),
        ("u_inf", f(FnSpec::Const { v: 10.0 })),
    ]);
    expect_none("low-speed u_inf air in Automatic mode", &p_inf, "high-enthalpy / hypersonic flow");
    expect_none("low-speed u_inf air in Automatic mode", &p_inf, "3D D3Q19 lattice");
}

#[test]
fn forced_incompressible_warns_at_compressible_mach() {
    // U_ref = 250 m/s -> Ma_ref ≈ 0.728 (>= 0.30).
    let p = domain_p(&[("compressibility", ch(COMPRESSIBILITY_MODES[1])), ("u_ref", n(250.0))]);
    expect("forced incompressible at Ma ≈ 0.73", &p, false, "forced incompressible mode at Ma_ref = ");
    expect("forced incompressible omits shocks", &p, false, "shocks, choking, and stagnation heating");
    // Neighboring low-Mach case emits no warning.
    let ok = domain_p(&[("compressibility", ch(COMPRESSIBILITY_MODES[1])), ("u_ref", n(10.0))]);
    expect_none("forced incompressible at Ma ≈ 0.029", &ok, "forced incompressible mode at Ma_ref = ");
}

#[test]
fn forced_compressible_excludes_water_vof_rheology_and_bad_gas_params() {
    let comp = ("compressibility", ch(COMPRESSIBILITY_MODES[2]));
    expect(
        "forced compressible with Water",
        &domain_p(&[comp.clone(), ("fluid", ch(FLUIDS[1]))]),
        true,
        "compressible ideal-gas mode cannot be combined with 'Water (20 °C)'",
    );
    expect(
        "forced compressible with VOF",
        &domain_p(&[comp.clone(), ("free_surface", Value::Bool(true))]),
        true,
        "compressible ideal-gas mode cannot be combined with 'Free surface (VOF)'",
    );
    expect(
        "forced compressible with Carreau-Yasuda",
        &domain_p(&[comp.clone(), ("rheology", ch(RHEOLOGIES[1]))]),
        true,
        "compressible ideal-gas mode cannot be combined with non-Newtonian Carreau-Yasuda rheology",
    );
    for bad_gamma in [1.01, 1.80] {
        let p = domain_p(&[comp.clone(), ("gamma", n(bad_gamma))]);
        expect("out-of-range gamma", &p, true, "specific heat ratio γ = ");
        expect("out-of-range gamma bounds", &p, true, "must lie in [1.02, 1.67]");
    }
    for bad_p_amb in [0.0, -100.0] {
        expect(
            "non-positive p_amb in compressible mode",
            &domain_p(&[comp.clone(), ("p_amb", n(bad_p_amb))]),
            true,
            "ambient static pressure p_amb must be > 0 Pa in compressible mode",
        );
    }
    let ok = domain_p(&[comp, ("gamma", n(1.4)), ("p_amb", n(101_325.0)), ("sutherland", Value::Bool(true))]);
    expect_none("valid forced compressible air", &ok, "cannot be combined");
    expect_none("valid forced compressible air", &ok, "specific heat ratio γ = ");
    expect_none("valid forced compressible air", &ok, "p_amb must be > 0");
}

#[test]
fn fp16s_warns_at_supersonic_mach() {
    // U_ref = 500 m/s -> Ma_ref ≈ 1.46 (>= 0.30).
    let fp16s = ("cfd_domain", "precision", "FP16S");
    let p = domain_p(&[(fp16s.1, ch(fp16s.2)), ("u_ref", n(500.0))]);
    expect("FP16S at Ma ≈ 1.46", &p, false, "precision 'FP16S' selected at Ma_ref = ");
    expect("FP16S auto-FP32 note", &p, false, "FP32 is enforced automatically");
    expect_none(
        "FP32 at Ma ≈ 1.46",
        &domain_p(&[("precision", ch(PRECISIONS[1])), ("u_ref", n(500.0))]),
        "precision 'FP16S' selected at Ma_ref = ",
    );
    expect_none(
        "FP16S at low Mach",
        &domain_p(&[(fp16s.1, ch(fp16s.2)), ("u_ref", n(10.0))]),
        "precision 'FP16S' selected at Ma_ref = ",
    );
}

#[test]
fn d3q19_warns_at_high_mach_and_recommends_d3q27() {
    // U_ref = 700 m/s -> Ma_ref ≈ 2.04 (>= 0.70).
    let q19 = domain_p(&[("dim", ch(DIMS[1])), ("u_ref", n(700.0))]);
    expect("D3Q19 at Ma ≈ 2.04", &q19, false, "3D D3Q19 lattice at Ma_ref = ");
    expect("D3Q19 recommends D3Q27", &q19, false, "recommend D3Q27");
    expect_none(
        "D3Q27 at Ma ≈ 2.04",
        &domain_p(&[("dim", ch(DIMS[2])), ("u_ref", n(700.0))]),
        "3D D3Q19 lattice at Ma_ref = ",
    );
    expect_none(
        "D3Q19 at Ma ≈ 0.44",
        &domain_p(&[("dim", ch(DIMS[1])), ("u_ref", n(150.0))]),
        "3D D3Q19 lattice at Ma_ref = ",
    );
}

#[test]
fn hypersonic_air_warns_about_real_gas_and_adiabatic_bodies() {
    // U_ref = 2100 m/s -> Ma_ref ≈ 6.12 (>= 5.00), T0,stag ≈ 2487 K.
    let p = domain_with_body(&[("u_ref", n(2100.0)), ("T0", n(293.15)), ("gamma", n(1.4))], HEAT_MODES[0]);
    expect("hypersonic air real-gas warning", &p, false, "high-enthalpy / hypersonic flow (Ma_ref = ");
    expect("hypersonic air constant-gamma note", &p, false, "γ = const");
    expect(
        "high-Mach adiabatic body recovery warning",
        &p,
        false,
        "with adiabatic immersed bodies: surface temperature approaches recovery temperature T_aw",
    );
    // U_ref = 1500 m/s -> Ma_ref ≈ 4.37 (< 5.00), T0,stag ≈ 1413 K (>= 1000 K) also warns.
    let hot = domain_p(&[("u_ref", n(1500.0)), ("T0", n(293.15)), ("gamma", n(1.4))]);
    expect("high-enthalpy stagnation temperature >= 1000 K", &hot, false, "high-enthalpy / hypersonic flow (Ma_ref = ");
    // U_ref = 500 m/s -> Ma_ref ≈ 1.46, T0,stag ≈ 418 K (< 1000 K): no hypersonic warning.
    let mod_sup = domain_p(&[("u_ref", n(500.0)), ("T0", n(293.15)), ("gamma", n(1.4))]);
    expect_none("moderate supersonic air", &mod_sup, "high-enthalpy / hypersonic flow (Ma_ref = ");
}

#[test]
fn high_speed_water_and_vof_warn_about_cavitation() {
    let w_fast = domain_p(&[("fluid", ch(FLUIDS[1])), ("u_ref", n(60.0))]);
    expect("high-speed water U_ref = 60 m/s", &w_fast, false, "high-speed liquid flow (U_ref = ");
    let w_slow = domain_p(&[("fluid", ch(FLUIDS[1])), ("u_ref", n(10.0))]);
    expect_none("low-speed water U_ref = 10 m/s", &w_slow, "high-speed liquid flow (U_ref = ");
    let vof_fast = domain_p(&[("free_surface", Value::Bool(true)), ("u_ref", n(60.0))]);
    expect("high-speed VOF U_ref = 60 m/s", &vof_fast, false, "high-speed liquid flow (U_ref = ");
}

#[test]
fn shock_reflection_and_fwh_mach_warnings() {
    // Supersonic (U_ref = 700 m/s -> Ma ≈ 2.04 >= 1.20) with immersed body and downstream wall / periodic x faces.
    let sup_wall =
        domain_with_body(&[("u_ref", n(700.0)), ("dir", v3(1.0, 0.0, 0.0)), ("bc_x", ch(BCS[2]))], HEAT_MODES[0]);
    expect("supersonic downstream no-slip wall", &sup_wall, false, "supersonic flow (Ma_ref = ");
    let sup_per =
        domain_with_body(&[("u_ref", n(700.0)), ("dir", v3(1.0, 0.0, 0.0)), ("bc_x", ch(BCS[1]))], HEAT_MODES[0]);
    expect("supersonic downstream periodic face", &sup_per, false, "supersonic flow (Ma_ref = ");
    let sup_ff =
        domain_with_body(&[("u_ref", n(700.0)), ("dir", v3(1.0, 0.0, 0.0)), ("bc_x", ch(BCS[0]))], HEAT_MODES[0]);
    expect_none("supersonic far-field x faces", &sup_ff, "supersonic flow (Ma_ref = ");

    // Transonic (U_ref = 310 m/s -> Ma ≈ 0.90 in [0.75, 1.20)) with tight lateral y walls.
    let tr_wall =
        domain_with_body(&[("u_ref", n(310.0)), ("dir", v3(1.0, 0.0, 0.0)), ("bc_y", ch(BCS[2]))], HEAT_MODES[0]);
    expect("transonic tight lateral y walls", &tr_wall, false, "transonic flow (Ma_ref = ");
    let tr_ff =
        domain_with_body(&[("u_ref", n(310.0)), ("dir", v3(1.0, 0.0, 0.0)), ("bc_y", ch(BCS[0]))], HEAT_MODES[0]);
    expect_none("transonic far-field lateral y faces", &tr_ff, "transonic flow (Ma_ref = ");

    // FW-H probe in compressible flow (Ma ≈ 0.73 >= 0.30).
    let (mut b, d) = domain(&[("u_ref", n(250.0))]);
    let fwh = b.add("cfd_probe", "FW-H", 100.0, 300.0, &[("mode", ch(PROBE_MODES[1]))]);
    b.con(fwh, "domain", d, "objects");
    expect("FW-H probe at Ma ≈ 0.73", &b.p, false, "quiescent Farassat 1A FW-H omits");
}
