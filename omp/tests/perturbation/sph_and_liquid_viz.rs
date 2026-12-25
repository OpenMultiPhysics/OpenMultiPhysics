//! Perturbation and parameter-sensitivity suite for Lagrangian SPH fluids (`sph_domain`,
//! `sph_liquid`, `sph_body`, `sph_inlet`, `sph_probe`), two-way rigid-body FSI, thermal
//! multi-rate coupling, per-component LOD, curved CAD containers, and liquid surface
//! reconstruction (`omp::render::volume`).
//!
//! Open-literature physics and numerical references checked:
//! - 2D dam-break surge front (Martin & Moyce 1952, Phil. Trans. R. Soc. A 244(882):312–324):
//!   for column `a = 0.050 m`, `H = 2a = 0.100 m`, depth `d = 0.06 m`, water mass
//!   `M0 = rho0 * a * H * d = 0.29946 kg` and gravitational potential energy
//!   `PE0 = M0 * g * (H / 2) = 0.1469 J`; the surge crosses `x = 0.15 m` (`X/a = 3.0`) near
//!   `t ≈ 0.115 s` (`T* = t * sqrt(g/a) ≈ 1.61`), bounded above by `KE(t) <= PE0`.
//! - Pressure solvers & kernels: DFSPH (Bender & Koschier 2017, IEEE TVCG 23(3):1193–1206) and
//!   delta-WCSPH (Molteni & Colagrossi 2009, CPC 180(6):861–872; Antuono et al. 2010, CPC
//!   181(3):532–549) with Wendland C2 (Dehnen & Aly 2012) and Cubic Spline M4 (Monaghan 1992).
//! - 3D dam break impacting a rigid obstacle (Kleefsman et al. 2005, J. Comput. Phys.
//!   206(1):363–393): column mass `M0 = 998.2 * 0.25 * 0.30 * 0.30 = 22.4595 kg`, potential
//!   energy `PE0 = M0 * g * (0.30 / 2) = 33.049 J`, gravity-scaled kinetic energy and impact load
//!   (`F_x ~ 0.5 * rho0 * u_f^2 * A_front`, scaling monotonically with `g`), and Akinci et al.
//!   (2012) / Adami et al. (2012) static vs. wired rigid-body FSI consistency.
//! - 3D gearbox oil-bath churning & splash cooling: exact closed-sump mass conservation
//!   (`1.154931 kg`, `776` particles after the gear-wheel displacement), monotonic churning kinetic energy and torque growth with
//!   rotor angular speed `omega`, linear Cleary & Monaghan (1999) wall heat transfer scaling
//!   `Q ∝ Delta T`, and energy-conserving multi-rate SPH–ThermalNet coupling.
//! - Continuous inflow emitters, open-boundary particle draining, 2D coordinate-plane parity
//!   (`x–y`, `x–z`, `y–z`), and Continuum Surface Stress (CSS) surface tension (Lafaurie et al.
//!   1994, J. Comput. Phys. 113(1):134–147; Hu & Adams 2006, J. Comput. Phys. 213(2):844–861;
//!   2D Young–Laplace `Delta p = sigma / R`).
//! - Light vs. heavy rigid-body buoyancy FSI (Archimedes' principle and added-mass stability,
//!   Causin, Gerbeau & Nobile 2005, CMAME 194(42–44):4506–4527) and watertight curved 3D
//!   `WallMode::GeometryAsset` cylinder containment.
//! - Liquid free-surface reconstruction: SPH color-field splatting with `eff_dx` striding
//!   compensation (Müller et al. 2003; Monaghan 1992), conservative thin-baffle NaN clamping,
//!   closed 2-manifold Kuhn Marching Tetrahedra topology, volume-preserving Taubin (1995)
//!   fairing, and 2D-to-3D liquid slab extrusion.

use std::collections::HashMap;

use crate::common::*;
use crate::{assert_all_finite, assert_audit_not_fail, assert_audit_pass, max_abs, set_comp_attr};
use omp::cfd::viz::LiquidAppearance;
use omp::model::SteppingMode;
use omp::render::volume::{LiquidMesh, VolumeGrid, build_2d_liquid_grids, liquid_surface_with, sph_color_field};
use omp::sph::defs::{
    BODY_DETAIL_LEVELS, BODY_SHAPES, BODY_SOURCES, DETAIL_LEVELS, DIMS, FLUIDS, INLET_OPENINGS, KERNELS,
    LIQUID_SOURCES, OUTPUT_DETAILS, PLANES, REGION_DETAIL_LEVELS, RHEOLOGIES, SOLVERS, WALL_MODES,
};

/// Checks exact Lagrangian mass invariance `|M(t) - M(0)| / M(0) < tol` across all frames and
/// returns `(M(0), M_final)`.
fn assert_mass_conserved(label: &str, r: &CaseResult, dom: &str, tol: f64) -> (f64, f64) {
    let masses = channel(r, dom, "liquid mass");
    assert!(!masses.is_empty(), "{label}: empty liquid mass channel on '{dom}'");
    let m0 = masses[0];
    assert!(m0 > 0.0, "{label}: expected positive initial liquid mass, got {m0}");
    let drift = masses.iter().map(|&m| (m - m0).abs() / m0.max(1e-12)).fold(0.0_f64, f64::max);
    assert!(
        drift < tol,
        "{label}: Lagrangian mass drift {drift:.3e} >= {tol:.3e} (M0={m0:.6}, M_end={:.6})",
        *masses.last().unwrap()
    );
    (m0, *masses.last().unwrap())
}

/// Signed volume `V = (1/6) sum_t v0 · (v1 × v2)` of an outward-oriented closed triangle mesh.
fn mesh_signed_volume(mesh: &LiquidMesh) -> f64 {
    mesh.tris
        .iter()
        .map(|&[i0, i1, i2]| {
            let a = mesh.verts[i0 as usize];
            let b = mesh.verts[i1 as usize];
            let c = mesh.verts[i2 as usize];
            let cross = [b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]];
            (a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2]) / 6.0
        })
        .sum()
}

/// Asserts that every undirected edge of `mesh` has incidence count exactly 2 (watertight closed
/// 2-manifold) and that all vertices and normals are finite.
fn assert_closed_2_manifold(label: &str, mesh: &LiquidMesh) {
    assert!(!mesh.verts.is_empty() && !mesh.tris.is_empty(), "{label}: empty liquid mesh");
    assert!(mesh.verts.iter().all(|v| v.iter().all(|c| c.is_finite())), "{label}: non-finite vertex coordinate");
    assert!(mesh.normals.iter().all(|nm| nm.iter().all(|c| c.is_finite())), "{label}: non-finite vertex normal");
    let mut edge_counts: HashMap<(u32, u32), usize> = HashMap::with_capacity(mesh.tris.len() * 2);
    for &[a, b, c] in &mesh.tris {
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            assert_ne!(u, v, "{label}: degenerate zero-length triangle edge");
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }
    let bad = edge_counts.values().filter(|&&cnt| cnt != 2).count();
    assert_eq!(
        bad,
        0,
        "{label}: expected closed 2-manifold (edge incidence == 2), found {bad} bad edges out of {}",
        edge_counts.len()
    );
}

/// 1. 2D dam break (`sph_dam_break_2d`) solver, kernel, stepping, viscosity/rheology, per-component
/// LOD, `h_ratio`, and `cfl` sensitivity.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn sph_dam_break_2d_solver_kernel_viscosity_and_cfl_sensitivity() {
    // Analytic water column initial state: a = 0.050 m, H = 0.100 m, d = 0.06 m, rho0 = 998.2 kg/m^3.
    let m0_water = 998.2 * 0.050 * 0.100 * 0.06; // 0.29946 kg
    let pe0_water = m0_water * 9.81 * 0.050; // 0.146885 J (~0.147 J)
    let pe0_bound = 0.147_f64;

    // 1a. Physical viscosity / fluid preset sensitivity + Carreau-Yasuda rheology FIRST (at nominal DFSPH/Wendland/dt).
    // FLUIDS[0] = Water (20 °C, nu = 1.004e-6 m^2/s), FLUIDS[1] = SAE 5W-30 Oil (80 °C, nu = 1.60e-5 m^2/s),
    // FLUIDS[4] = Honey / Viscous (nu = 5.60e-3 m^2/s).
    let mut ke_by_fluid = Vec::new();
    let mut specific_ke_by_fluid = Vec::new();
    for &(tag, fluid_preset) in &[("water", FLUIDS[0]), ("oil", FLUIDS[1]), ("honey", FLUIDS[4])] {
        let mut p = demo_id("sph_dam_break_2d");
        p.study.t_end = 0.14;
        set_comp_attr(&mut p, "Dam tank", "fluid", ch(fluid_preset));
        let r = run(&p, 0);
        let label = format!("sph_dam_break_2d/fluid_{tag}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        let (m0, _) = assert_mass_conserved(&label, &r, "Dam tank", 1.0e-10);
        let ke_peak = max_abs(&channel(&r, "Dam tank", "kinetic energy"));
        ke_by_fluid.push(ke_peak);
        specific_ke_by_fluid.push(ke_peak / m0);
    }
    assert!(
        ke_by_fluid[0] > ke_by_fluid[1] && ke_by_fluid[1] > ke_by_fluid[2],
        "sph_dam_break_2d: peak KE must drop monotonically with viscosity (Water/Oil/Honey = {ke_by_fluid:?} J)"
    );
    assert!(
        specific_ke_by_fluid[0] > specific_ke_by_fluid[1] && specific_ke_by_fluid[1] > specific_ke_by_fluid[2],
        "sph_dam_break_2d: specific peak KE (KE/M) must drop monotonically with viscosity (Water/Oil/Honey = {specific_ke_by_fluid:?} J/kg)"
    );

    // Carreau-Yasuda shear-thinning (nu0 = 5e-3 -> nu_inf = 1e-5, lambda = 0.5 s, n = 0.4, a = 2.0):
    // must conserve mass, remain bounded by PE0, and flow faster than the high-viscosity honey regime
    // while slower than inviscid-like water.
    {
        let mut p = demo_id("sph_dam_break_2d");
        p.study.t_end = 0.14;
        set_comp_attr(&mut p, "Dam tank", "rheology", ch(RHEOLOGIES[1]));
        set_comp_attr(&mut p, "Dam tank", "cy_nu0", n(5.0e-3));
        set_comp_attr(&mut p, "Dam tank", "cy_nu_inf", n(1.0e-5));
        set_comp_attr(&mut p, "Dam tank", "cy_lambda", n(0.5));
        set_comp_attr(&mut p, "Dam tank", "cy_n", n(0.4));
        set_comp_attr(&mut p, "Dam tank", "cy_a", n(2.0));
        let r = run(&p, 0);
        let label = "sph_dam_break_2d/carreau_yasuda";
        assert_all_finite(label, &r);
        assert_audit_pass(label, &p, &r);
        let (m0, _) = assert_mass_conserved(label, &r, "Dam tank", 1.0e-10);
        let ke_cy = max_abs(&channel(&r, "Dam tank", "kinetic energy"));
        assert!(
            ke_cy > ke_by_fluid[2] && ke_cy < ke_by_fluid[0] && ke_cy <= pe0_bound,
            "{label}: shear-thinning KE_peak={ke_cy:.5} J should lie between Honey ({:.5} J) and Water ({:.5} J), M0={m0:.5} kg",
            ke_by_fluid[2],
            ke_by_fluid[0]
        );
    }

    // 1b. Numerical solver / kernel / stepping sweep SECOND at t_end = 0.14 s.
    let solver_cases: [(&str, &str, &str, f64, bool); 5] = [
        ("dfsph_wendland", SOLVERS[0], KERNELS[0], 1.0, false),
        ("dfsph_cubic", SOLVERS[0], KERNELS[1], 1.0, false),
        ("wcsph_wendland", SOLVERS[1], KERNELS[0], 1.0, false),
        ("dfsph_dt_half", SOLVERS[0], KERNELS[0], 0.5, false),
        ("dfsph_adaptive", SOLVERS[0], KERNELS[0], 1.0, true),
    ];
    let mut ke_peak_dfsph_ref = 0.0_f64;
    for &(tag, solver, kernel, dt_scale, adaptive) in &solver_cases {
        let mut p = demo_id("sph_dam_break_2d");
        p.study.t_end = 0.14;
        p.study.dt *= dt_scale;
        if adaptive {
            p.study.substeps.mode = SteppingMode::AutoAdaptive;
        }
        set_comp_attr(&mut p, "Dam tank", "solver", ch(solver));
        set_comp_attr(&mut p, "Dam tank", "kernel", ch(kernel));

        let r = run(&p, 0);
        let label = format!("sph_dam_break_2d/{tag}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        let (m0, _) = assert_mass_conserved(&label, &r, "Dam tank", 1.0e-10);
        assert!(rel(m0, m0_water) < 1.0e-5, "{label}: initial liquid mass {m0:.6} kg vs exact {m0_water:.6} kg");
        let n_part = channel(&r, "Dam tank", "active particles");
        assert!(
            n_part.iter().all(|&np| (np - 800.0).abs() < 1e-6),
            "{label}: active particles drifted from 800 (min={}, max={})",
            n_part.iter().copied().fold(f64::INFINITY, f64::min),
            n_part.iter().copied().fold(0.0_f64, f64::max)
        );
        let ke_peak = max_abs(&channel(&r, "Dam tank", "kinetic energy"));
        assert!(
            ke_peak > 0.04 && ke_peak <= pe0_bound,
            "{label}: peak KE = {ke_peak:.5} J outside physical (0.04, {pe0_bound:.3}] J (PE0 = {pe0_water:.5} J)"
        );
        if tag == "dfsph_wendland" {
            ke_peak_dfsph_ref = ke_peak;
        } else {
            assert!(
                rel(ke_peak, ke_peak_dfsph_ref) < 0.10,
                "{label}: peak KE = {ke_peak:.5} J deviates >10% from DFSPH/Wendland ref {ke_peak_dfsph_ref:.5} J"
            );
        }

        // Martin & Moyce (1952) surge arrival at Floor probe (x = 0.15 m, X/a = 3.0) by t = 0.14 s.
        let p_spd = max_abs(&channel(&r, "Floor probe", "speed"));
        let p_phi = max_abs(&channel(&r, "Floor probe", "fill fraction φ"));
        assert!(
            p_spd > 0.5 && p_phi > 0.2,
            "{label}: expected surge arrival at Floor probe (x=0.15 m) by t=0.14 s, got speed={p_spd:.3} m/s, phi={p_phi:.3}"
        );
    }

    // 1c. Per-component LOD on 'Water column' (Draft, Standard, Fine) + h_ratio + CFL sweeps.
    let mut n_by_lod = Vec::new();
    for &(tag, lod) in &[
        ("lod_draft", REGION_DETAIL_LEVELS[1]),
        ("lod_standard", REGION_DETAIL_LEVELS[2]),
        ("lod_fine", REGION_DETAIL_LEVELS[3]),
    ] {
        let mut p = demo_id("sph_dam_break_2d");
        p.study.t_end = 0.14;
        set_comp_attr(&mut p, "Water column", "detail", ch(lod));
        let r = run(&p, 0);
        let label = format!("sph_dam_break_2d/{tag}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        let (m0, _) = assert_mass_conserved(&label, &r, "Dam tank", 1.0e-10);
        // Discrete lattice volume matches exact 0.05 x 0.10 x 0.06 m^3 within 1 particle row (< 5%).
        assert!(rel(m0, m0_water) < 0.05, "{label}: discretized mass {m0:.6} kg vs continuum {m0_water:.6} kg");
        let ke_peak = max_abs(&channel(&r, "Dam tank", "kinetic energy"));
        assert!(
            ke_peak > 0.04 && ke_peak <= pe0_bound,
            "{label}: peak KE = {ke_peak:.5} J exceeded PE0 = {pe0_bound:.3} J (init explosion check)"
        );
        n_by_lod.push(last(&r, "Dam tank", "active particles"));
    }
    assert!(
        n_by_lod[0] < n_by_lod[1] && n_by_lod[1] < n_by_lod[2],
        "sph_dam_break_2d: LOD particle counts must grow strictly Draft < Standard < Fine ({n_by_lod:?})"
    );

    // h_ratio (1.2, 1.3, 1.5) and cfl (0.15, 0.25) stability & conservation sweeps.
    for &(tag, hr, cfl) in &[
        ("h_1.2", 1.2_f64, 0.20_f64),
        ("h_1.3", 1.3, 0.20),
        ("h_1.5", 1.5, 0.20),
        ("cfl_0.15", 1.3, 0.15),
        ("cfl_0.25", 1.3, 0.25),
    ] {
        let mut p = demo_id("sph_dam_break_2d");
        p.study.t_end = 0.14;
        set_comp_attr(&mut p, "Dam tank", "h_ratio", n(hr));
        set_comp_attr(&mut p, "Dam tank", "cfl", n(cfl));
        let r = run(&p, 0);
        let label = format!("sph_dam_break_2d/{tag}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        assert_mass_conserved(&label, &r, "Dam tank", 1.0e-10);
        let ke_peak = max_abs(&channel(&r, "Dam tank", "kinetic energy"));
        assert!(
            ke_peak > 0.04 && ke_peak <= pe0_bound,
            "{label}: peak KE = {ke_peak:.5} J exceeded PE0 = {pe0_bound:.3} J"
        );
    }
}

/// 2. 3D dam break (`sph_dam_break_3d`) per-component LOD, mixed-resolution stacked column,
/// gravity scaling, and static/wired/one-way obstacle FSI sensitivity.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn sph_dam_break_3d_lod_mixed_resolution_and_obstacle_fsi_sensitivity() {
    // Analytic 3D water column: 0.25 x 0.30 x 0.30 m^3, rho0 = 998.2 kg/m^3 -> M0 = 22.4595 kg,
    // PE0 = M0 * g * (0.30 / 2) = 33.049 J.
    let m0_exact = 998.2 * 0.25 * 0.30 * 0.30; // 22.4595 kg
    let pe0_bound = 33.1_f64;

    // 2a. Physical gravity scaling sweep (g = 4.905, 9.81, 19.62 m/s^2, t_end = 0.35 s) FIRST.
    let mut ke_by_g = Vec::new();
    let mut fx_by_g = Vec::new();
    for g_mag in [4.905_f64, 9.81, 19.62] {
        let mut p = demo_id("sph_dam_break_3d");
        p.study.t_end = 0.35;
        p.study.gravity = [0.0, 0.0, -g_mag];
        let r = run(&p, 0);
        let label = format!("sph_dam_break_3d/g_{g_mag:.3}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);
        ke_by_g.push(max_abs(&channel(&r, "3D tank", "kinetic energy")));
        let fx_max = channel(&r, "Obstacle FSI", "fluid force x").into_iter().fold(f64::NEG_INFINITY, f64::max);
        fx_by_g.push(fx_max);
    }
    assert!(
        ke_by_g[0] < ke_by_g[1] && ke_by_g[1] < ke_by_g[2],
        "sph_dam_break_3d: peak KE must grow strictly with gravity ({ke_by_g:?} J)"
    );
    // Froude kinetic-energy scaling: KE ~ PE_0 = M * g * H/2 => doubling g doubles peak KE (ratio in [1.7, 2.3]).
    let ke_ratio_lo = ke_by_g[1] / ke_by_g[0];
    let ke_ratio_hi = ke_by_g[2] / ke_by_g[1];
    assert!(
        (1.7..=2.3).contains(&ke_ratio_lo) && (1.7..=2.3).contains(&ke_ratio_hi),
        "sph_dam_break_3d: Froude KE scaling ratios ({ke_ratio_lo:.3}, {ke_ratio_hi:.3}) outside [1.7, 2.3]"
    );
    assert!(
        fx_by_g[0] < fx_by_g[1] && fx_by_g[1] < fx_by_g[2],
        "sph_dam_break_3d: peak obstacle fluid force x must grow strictly with gravity ({fx_by_g:?} N)"
    );

    // 2b. Physical 2-way vs 1-way FSI obstacle coupling FIRST.
    let fx_wired_loads_on = fx_by_g[1];
    let fx_wired_loads_off = {
        let mut p = demo_id("sph_dam_break_3d");
        p.study.t_end = 0.35;
        set_comp_attr(&mut p, "Obstacle FSI", "loads", b(false));
        let r = run(&p, 0);
        assert_all_finite("sph_dam_break_3d/wired_loads_off", &r);
        assert_audit_not_fail("sph_dam_break_3d/wired_loads_off", &p, &r);
        channel(&r, "Obstacle FSI", "fluid force x").into_iter().fold(f64::NEG_INFINITY, f64::max)
    };
    assert!(
        fx_wired_loads_on > 10.0 && fx_wired_loads_off > 10.0,
        "sph_dam_break_3d: expected positive obstacle impact force > 10 N (loads_on={fx_wired_loads_on:.3}, loads_off={fx_wired_loads_off:.3})"
    );
    assert!(
        rel(fx_wired_loads_on, fx_wired_loads_off) < 0.01,
        "sph_dam_break_3d: fixed obstacle loads=true ({fx_wired_loads_on:.3} N) vs loads=false ({fx_wired_loads_off:.3} N) mismatch"
    );

    let fx_unwired_static = {
        let mut p = demo_id("sph_dam_break_3d");
        p.study.t_end = 0.35;
        let obs_id = p.components.iter().find(|c| c.name == "Obstacle block").unwrap().id;
        p.components.retain(|c| c.id != obs_id);
        p.connections.retain(|cn| cn.a.comp != obs_id && cn.b.comp != obs_id);
        set_comp_attr(&mut p, "Obstacle FSI", "source", ch(BODY_SOURCES[0]));
        set_comp_attr(&mut p, "Obstacle FSI", "shape", ch(BODY_SHAPES[0]));
        set_comp_attr(&mut p, "Obstacle FSI", "pos", v3(0.52, 0.15, 0.05));
        set_comp_attr(&mut p, "Obstacle FSI", "size", v3(0.08, 0.12, 0.10));
        set_comp_attr(&mut p, "Obstacle FSI", "loads", b(false));
        let r = run(&p, 0);
        assert_all_finite("sph_dam_break_3d/unwired_static", &r);
        assert_audit_not_fail("sph_dam_break_3d/unwired_static", &p, &r);
        channel(&r, "Obstacle FSI", "fluid force x").into_iter().fold(f64::NEG_INFINITY, f64::max)
    };
    let mut fx_asset_wired = [0.0_f64; 2];
    for (idx, loads_flag) in [true, false].into_iter().enumerate() {
        let mut p = demo_id("sph_dam_break_3d");
        p.study.t_end = 0.35;
        let asset_id = p.add_geometry(box_asset("Obstacle FSI box", [0.52, 0.15, 0.05], [0.08, 0.12, 0.10], [0.0; 3]));
        let fsi_id = p.components.iter().find(|c| c.name == "Obstacle FSI").unwrap().id;
        p.bind_geometry(fsi_id, asset_id, None, None);
        set_comp_attr(&mut p, "Obstacle FSI", "source", ch(BODY_SOURCES[1]));
        set_comp_attr(&mut p, "Obstacle FSI", "loads", b(loads_flag));
        let r = run(&p, 0);
        let label = format!("sph_dam_break_3d/wired_asset_loads_{loads_flag}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);
        fx_asset_wired[idx] =
            channel(&r, "Obstacle FSI", "fluid force x").into_iter().fold(f64::NEG_INFINITY, f64::max);
    }
    assert!(
        fx_unwired_static > 10.0 && fx_asset_wired[0] > 10.0 && fx_asset_wired[1] > 10.0,
        "sph_dam_break_3d: all obstacle modes must exceed 10 N (unwired={fx_unwired_static:.3}, wired_on={:.3}, wired_off={:.3})",
        fx_asset_wired[0],
        fx_asset_wired[1]
    );
    assert!(
        rel(fx_unwired_static, fx_asset_wired[0]) < 0.05 && rel(fx_unwired_static, fx_asset_wired[1]) < 0.05,
        "sph_dam_break_3d: unwired static ({fx_unwired_static:.3} N) vs wired fixed loads=true ({:.3} N) / loads=false ({:.3} N) exceeded 5%",
        fx_asset_wired[0],
        fx_asset_wired[1]
    );

    // 2c. Discretization / LOD sweep SECOND: Standard, Fine, Ultra.
    let mut n_by_lod = Vec::new();
    for &(tag, lod, t_end, exact_div) in &[
        ("lod_standard", REGION_DETAIL_LEVELS[2], 0.12_f64, false),
        ("lod_fine", REGION_DETAIL_LEVELS[3], 0.10, true),
        ("lod_ultra", REGION_DETAIL_LEVELS[4], 0.04, true),
    ] {
        let mut p = demo_id("sph_dam_break_3d");
        p.study.t_end = t_end;
        set_comp_attr(&mut p, "Water column", "detail", ch(lod));
        let r = run(&p, 0);
        let label = format!("sph_dam_break_3d/{tag}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);

        let (m0, _) = assert_mass_conserved(&label, &r, "3D tank", 1.0e-10);
        let m_tol = if exact_div { 1.0e-4 } else { 0.03 };
        assert!(
            rel(m0, m0_exact) < m_tol,
            "{label}: initial mass {m0:.4} kg vs continuum {m0_exact:.4} kg (tol {m_tol:.3})"
        );
        let n_part = channel(&r, "3D tank", "active particles");
        let n0 = n_part[0];
        assert!(
            n_part.iter().all(|&np| (np - n0).abs() < 1e-6),
            "{label}: lost particles during early collapse (n0={n0}, min={})",
            n_part.iter().copied().fold(f64::INFINITY, f64::min)
        );
        let ke_peak = max_abs(&channel(&r, "3D tank", "kinetic energy"));
        assert!(
            ke_peak > 0.2 && ke_peak <= pe0_bound,
            "{label}: peak KE = {ke_peak:.4} J outside (0.2, {pe0_bound:.1}] J (init explosion check)"
        );
        n_by_lod.push(n0);
    }
    assert!(
        n_by_lod[0] < n_by_lod[1] && n_by_lod[1] < n_by_lod[2],
        "sph_dam_break_3d: LOD particle counts must grow Standard < Fine < Ultra ({n_by_lod:?})"
    );

    // 2d. Mixed-resolution 3D discretization SECOND: lower Fine (dx = 0.0125 m) + upper Standard (dx = 0.025 m).
    {
        let mut p = demo_id("sph_dam_break_3d");
        p.study.t_end = 0.16;
        let dom_id = p.components.iter().find(|c| c.kind == "sph_domain").unwrap().id;
        let lower_id = p.components.iter().find(|c| c.name == "Water column").unwrap().id;
        {
            let lower = p.comp_mut(lower_id).unwrap();
            lower.params.insert("center".into(), v3(0.125, 0.15, 0.075));
            lower.params.insert("size".into(), v3(0.25, 0.30, 0.15));
            lower.params.insert("detail".into(), ch(REGION_DETAIL_LEVELS[6]));
            lower.params.insert("dx".into(), n(0.0125));
        }
        let upper_id = p.add("sph_liquid", [140.0, 60.0]);
        {
            let upper = p.comp_mut(upper_id).unwrap();
            upper.name = "Water upper".into();
            upper.params.insert("source".into(), ch(LIQUID_SOURCES[0]));
            upper.params.insert("center".into(), v3(0.125, 0.15, 0.225));
            upper.params.insert("size".into(), v3(0.25, 0.30, 0.15));
            upper.params.insert("detail".into(), ch(REGION_DETAIL_LEVELS[6]));
            upper.params.insert("dx".into(), n(0.025));
        }
        p.connect((upper_id, "domain"), (dom_id, "objects"));

        let r = run(&p, 0);
        let label = "sph_dam_break_3d/mixed_resolution";
        assert_all_finite(label, &r);
        assert_audit_not_fail(label, &p, &r);
        let (m0, _) = assert_mass_conserved(label, &r, "3D tank", 1.0e-10);
        assert!(rel(m0, m0_exact) < 1.0e-4, "{label}: mixed-resolution mass {m0:.5} kg vs exact {m0_exact:.5} kg");
        let n_part = channel(&r, "3D tank", "active particles");
        assert!(
            n_part.iter().all(|&np| (np - 6480.0).abs() < 1e-6),
            "{label}: expected constant 6480 mixed-resolution particles, final={}",
            *n_part.last().unwrap()
        );
        let ke_peak = max_abs(&channel(&r, "3D tank", "kinetic energy"));
        assert!(
            ke_peak > 2.0 && ke_peak <= pe0_bound,
            "{label}: peak KE = {ke_peak:.4} J outside (2.0, {pe0_bound:.1}] J"
        );
    }
}

/// 3. 3D gearbox oil-bath splash churning and cooling (`sph_gearbox_splash_3d`):
/// rotor speed sweep, thermal `Delta T` linearity, multi-rate thermal stepping, and body surface
/// boundary sampling detail perturbation.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn sph_gearbox_splash_3d_speed_thermal_and_multirate_sensitivity() {
    let m0_oil = 835.0 * (0.22 * 0.10 * 0.07 / 864.0) * 776.0; // 1.154931 kg (776 box-fitted oil particles after the gear-wheel displacement)

    // 3a. Rotor angular velocity sweep (omega = 3.0, 6.0, 12.0 rad/s, t_end = 0.25 s).
    let mut ke_churn_by_w = Vec::new();
    let mut torque_peak_by_w = Vec::new();
    let mut t_final_ref_393 = 0.0_f64;
    let mut q_peak_ref_393 = 0.0_f64;

    for omega in [3.0_f64, 6.0, 12.0] {
        let mut p = demo_id("sph_gearbox_splash_3d");
        p.study.t_end = 0.30;
        set_comp_attr(&mut p, "Shaft drive", "fn", f(FnSpec::Const { v: omega }));
        let r = run(&p, 0);
        let label = format!("sph_gearbox/omega_{omega:.1}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        let (m0, _) = assert_mass_conserved(&label, &r, "Oil sump", 1.0e-10);
        assert!(rel(m0, m0_oil) < 1.0e-4, "{label}: oil mass {m0:.6} kg vs exact {m0_oil:.6} kg");
        let n_part = channel(&r, "Oil sump", "active particles");
        assert!(n_part.iter().all(|&np| (np - 776.0).abs() < 1e-6), "{label}: oil particle count drifted from 776");

        // Post-settling mean churning kinetic energy (t >= 0.20 s, after the initial 10 mm gravity bath drop
        // and rebound slosh have subsided and the dipping paddle actively shears the oil sump).
        let ke = channel(&r, "Oil sump", "kinetic energy");
        let i_settled = index_at_time(&r.time, 0.20);
        let tail = &ke[i_settled..];
        let ke_post = tail.iter().sum::<f64>() / tail.len().max(1) as f64;
        let tq_peak = max_abs(&channel(&r, "Paddle FSI & cooling", "fluid torque y"));
        ke_churn_by_w.push(ke_post);
        torque_peak_by_w.push(tq_peak);

        if (omega - 6.0).abs() < 1e-9 {
            let i_025 = index_at_time(&r.time, 0.25);
            t_final_ref_393 = channel(&r, "Heated rotor", "temperature")[i_025];
            q_peak_ref_393 = max_abs(&channel(&r, "Paddle FSI & cooling", "heat transfer to fluid")[..=i_025]);
        }
    }
    assert!(
        ke_churn_by_w[0] < ke_churn_by_w[1] && ke_churn_by_w[1] < ke_churn_by_w[2],
        "sph_gearbox: post-settling oil churning KE must grow monotonically with omega ({ke_churn_by_w:?} J)"
    );
    assert!(
        torque_peak_by_w[0] < torque_peak_by_w[1] && torque_peak_by_w[1] < torque_peak_by_w[2],
        "sph_gearbox: peak churning torque |Ty| must grow monotonically with omega ({torque_peak_by_w:?} N*m)"
    );

    // 3b. Thermal Delta T sensitivity: T0 = 353.15 K (isothermal with 80 °C oil) vs 393.15 K vs 433.15 K.
    let mut q_peak_by_t = Vec::new();
    for t_init in [353.15_f64, 393.15, 433.15] {
        let mut p = demo_id("sph_gearbox_splash_3d");
        p.study.t_end = 0.25;
        set_comp_attr(&mut p, "Heated rotor", "T0", n(t_init));
        let r = run(&p, 0);
        let label = format!("sph_gearbox/T0_{t_init:.2}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        let q_ch = channel(&r, "Paddle FSI & cooling", "heat transfer to fluid");
        let q_peak = max_abs(&q_ch);
        let t_end = last(&r, "Heated rotor", "temperature");
        if (t_init - 353.15).abs() < 1e-6 {
            // Isothermal equilibrium: zero temperature difference -> negligible heat transfer.
            assert!(q_peak < 1.0e-3, "{label}: isothermal heat transfer should vanish, got peak {q_peak:.3e} W");
            assert!(
                (t_end - t_init).abs() < 1.0e-4,
                "{label}: isothermal rotor temperature drifted ({t_init:.4} -> {t_end:.4} K)"
            );
        } else {
            assert!(t_end < t_init, "{label}: heated rotor must cool monotonically ({t_init:.4} -> {t_end:.4} K)");
        }
        q_peak_by_t.push(q_peak);
    }
    assert!(
        q_peak_by_t[0] < q_peak_by_t[1] && q_peak_by_t[1] < q_peak_by_t[2],
        "sph_gearbox: peak heat transfer must grow monotonically with Delta T ({q_peak_by_t:?} W)"
    );
    // Linear Cleary-Monaghan conduction: doubling Delta T (40 K -> 80 K) doubles peak Q within 2%.
    assert!(
        rel(q_peak_by_t[2], 2.0 * q_peak_by_t[1]) < 0.02,
        "sph_gearbox: expected Q(433K) ~= 2 * Q(393K), got {:.4} W vs {:.4} W",
        q_peak_by_t[2],
        2.0 * q_peak_by_t[1]
    );

    // 3c. Multi-rate thermal stepping (thermal_dt = 0.00025 s = dt / 4) vs the single-rate cooling of 3a at 6 rad/s.
    {
        let mut p = demo_id("sph_gearbox_splash_3d");
        p.study.t_end = 0.25;
        p.study.substeps.mode = SteppingMode::CustomMultiRate;
        p.study.substeps.thermal_dt = 0.00025;
        set_comp_attr(&mut p, "Shaft drive", "fn", f(FnSpec::Const { v: 6.0 }));
        let r = run(&p, 0);
        let label = "sph_gearbox/multirate_thermal";
        assert_all_finite(label, &r);
        assert_audit_pass(label, &p, &r);
        let t_mr = last(&r, "Heated rotor", "temperature");
        let q_mr = max_abs(&channel(&r, "Paddle FSI & cooling", "heat transfer to fluid"));
        assert!(
            (t_mr - t_final_ref_393).abs() < 5.0e-3,
            "{label}: multi-rate final rotor T={t_mr:.5} K diverged from single-rate {t_final_ref_393:.5} K"
        );
        assert!(
            rel(q_mr, q_peak_ref_393) < 0.02,
            "{label}: multi-rate peak Q={q_mr:.4} W vs single-rate {q_peak_ref_393:.4} W"
        );
    }

    // 3d. Body surface boundary detail perturbation: Match domain vs Fine (1.5x).
    for &(tag, b_detail) in &[("body_match", BODY_DETAIL_LEVELS[0]), ("body_fine_1.5x", BODY_DETAIL_LEVELS[2])] {
        let mut p = demo_id("sph_gearbox_splash_3d");
        p.study.t_end = 0.25;
        set_comp_attr(&mut p, "Paddle FSI & cooling", "detail", ch(b_detail));
        let r = run(&p, 0);
        let label = format!("sph_gearbox/{tag}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        assert_mass_conserved(&label, &r, "Oil sump", 1.0e-10);
        let tq_peak = max_abs(&channel(&r, "Paddle FSI & cooling", "fluid torque y"));
        let q_peak = max_abs(&channel(&r, "Paddle FSI & cooling", "heat transfer to fluid"));
        assert!(
            tq_peak > 1.0e-3 && q_peak > 0.5,
            "{label}: expected positive churning torque ({tq_peak:.4} N*m) and wall heat transfer ({q_peak:.3} W)"
        );
    }
}

/// 4. Continuous SPH inflow emitter + open-boundary draining, 2D coordinate-plane parity
/// (`x–y`, `x–z`, `y–z`), and Continuum Surface Stress (CSS) surface tension sensitivity.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn sph_inlet_emitter_drain_2d_planes_and_surface_tension_sensitivity() {
    // 4a. Emitter speed (1.0 vs 2.0 m/s) & layer_spacing (0.8, 1.0, 1.2) in Open all (free) 2D domain.
    let build_emitter_case = |speed: f64, layer_spacing: f64, t_end: f64| -> Project {
        let mut bld = B::new("sph_emitter_drain", "2D open-domain SPH emitter and drain check");
        let dom = bld.add(
            "sph_domain",
            "Open domain",
            360.0,
            200.0,
            &[
                ("dim", ch(DIMS[0])),
                ("plane", ch(PLANES[0])),
                ("solver", ch(SOLVERS[0])),
                ("fluid", ch(FLUIDS[0])),
                ("wall_mode", ch(WALL_MODES[2])), // Open all (free)
                ("center", v3(0.20, 0.15, 0.0)),
                ("size", v3(0.40, 0.30, 0.05)),
                ("detail", ch(DETAIL_LEVELS[5])),
                ("dx", n(0.01)),
                ("surface_tension", n(0.0)),
                ("gravity", b(false)),
            ],
        );
        let pool = bld.add(
            "sph_liquid",
            "Probe patch",
            120.0,
            280.0,
            &[("source", ch(LIQUID_SOURCES[0])), ("center", v3(0.10, 0.08, 0.0)), ("size", v3(0.08, 0.06, 0.05))],
        );
        let nozzle = bld.add(
            "sph_inlet",
            "Nozzle",
            120.0,
            120.0,
            &[
                ("opening", ch(INLET_OPENINGS[0])),
                ("pos", v3(0.04, 0.22, 0.0)),
                ("dir", v3(1.0, 0.0, 0.0)),
                ("size_a", n(0.04)),
                ("layer_spacing", n(layer_spacing)),
                ("speed", f(FnSpec::Const { v: speed })),
                ("t_start", n(0.0)),
                ("t_end", n(1.0)),
                ("max_particles", i(5000)),
            ],
        );
        let sub_probe = bld.add("sph_probe", "Submerged probe", 580.0, 280.0, &[("pos", v3(0.10, 0.08, 0.0))]);
        let jet_probe = bld.add("sph_probe", "Jet probe", 580.0, 120.0, &[("pos", v3(0.12, 0.22, 0.0))]);
        bld.con(pool, "domain", dom, "objects");
        bld.con(nozzle, "domain", dom, "objects");
        bld.con(sub_probe, "domain", dom, "objects");
        bld.con(jet_probe, "domain", dom, "objects");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0, 0.0, 0.0];
        p.study.t_end = t_end;
        p.study.dt = 0.005;
        p.study.out_dt = 0.005;
        p
    };

    // Before jet exits domain (t_end = 0.12 s, travel <= 0.24 m < 0.36 m): compare injected mass for u = 1 vs 2 m/s.
    let mut dm_by_speed = Vec::new();
    for speed in [1.0_f64, 2.0] {
        let p = build_emitter_case(speed, 1.0, 0.12);
        let r = run(&p, 0);
        let label = format!("sph_emitter/speed_{speed:.1}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        let phi0 = channel(&r, "Submerged probe", "fill fraction φ")[0];
        assert!(phi0 > 0.8, "{label}: t=0 submerged probe fill fraction must be non-zero (>0.8), got {phi0:.4}");
        let masses = channel(&r, "Open domain", "liquid mass");
        let dm = *masses.last().unwrap() - masses[0];
        assert!(dm > 0.1, "{label}: emitter failed to inject mass (dm={dm:.4} kg)");
        dm_by_speed.push(dm);
    }
    // Twice the nozzle speed injects ~2x the mass (within 15% for discrete emission layers).
    let mass_ratio = dm_by_speed[1] / dm_by_speed[0];
    assert!(
        (mass_ratio - 2.0).abs() < 0.15,
        "sph_emitter: doubling nozzle speed should ~double injected mass (ratio={mass_ratio:.3}, dm={dm_by_speed:?})"
    );

    // Simultaneous emission and out-of-bounds draining (u = 2.0 m/s, t_end = 0.28 s -> travel 0.56 m > 0.36 m).
    {
        let p = build_emitter_case(2.0, 1.0, 0.28);
        let r = run(&p, 0);
        assert_all_finite("sph_emitter/simultaneous_drain", &r);
        assert_audit_pass("sph_emitter/simultaneous_drain", &p, &r);
        let n_part = channel(&r, "Open domain", "active particles");
        // Without draining, 0.28 s at u = 2 m/s (4 particles/layer, dx = 0.01) would exceed 270 active particles;
        // draining bounds active particles cleanly without panic.
        let n_end = *n_part.last().unwrap();
        assert!(
            n_end > 100.0 && n_end < 260.0,
            "sph_emitter/simultaneous_drain: unexpected active particle count {n_end} during emit+drain"
        );
    }

    // layer_spacing sweep (0.8, 1.0, 1.2): stable finite flow, no artificial pressure spikes in free jet.
    for ls in [0.8_f64, 1.0, 1.2] {
        let p = build_emitter_case(1.5, ls, 0.14);
        let r = run(&p, 0);
        let label = format!("sph_emitter/layer_spacing_{ls:.1}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        let jet_p_peak = max_abs(&channel(&r, "Jet probe", "pressure"));
        let jet_spd_peak = max_abs(&channel(&r, "Jet probe", "speed"));
        assert!(
            jet_spd_peak > 1.0 && jet_spd_peak < 2.5,
            "{label}: jet speed at probe {jet_spd_peak:.3} m/s outside expected [1.0, 2.5] m/s"
        );
        assert!(jet_p_peak < 5.0e3, "{label}: unphysical free-jet pressure spike {jet_p_peak:.1} Pa");
    }

    // 4b. 2D plane parity across x-y (z normal), x-z (y normal), and y-z (x normal) at t_end = 0.10 s.
    let plane_configs: [(&str, &str, [f64; 3], [f64; 3], [f64; 3], [f64; 3], [f64; 3], [f64; 3]); 3] = [
        (
            "xy",
            PLANES[0],
            [0.0, -9.81, 0.0],
            [0.12, 0.07, 0.0],
            [0.24, 0.14, 0.06],
            [0.025, 0.050, 0.0],
            [0.05, 0.10, 0.06],
            [0.10, 0.012, 0.0],
        ),
        (
            "xz",
            PLANES[1],
            [0.0, 0.0, -9.81],
            [0.12, 0.0, 0.07],
            [0.24, 0.06, 0.14],
            [0.025, 0.0, 0.050],
            [0.05, 0.06, 0.10],
            [0.10, 0.0, 0.012],
        ),
        (
            "yz",
            PLANES[2],
            [0.0, 0.0, -9.81],
            [0.0, 0.12, 0.07],
            [0.06, 0.24, 0.14],
            [0.0, 0.025, 0.050],
            [0.06, 0.05, 0.10],
            [0.0, 0.10, 0.012],
        ),
    ];
    let mut plane_obs: Vec<(f64, f64, f64)> = Vec::new();
    for &(tag, plane, grav, dom_c, dom_s, liq_c, liq_s, ppos) in &plane_configs {
        let mut bld = B::new("sph_plane_parity", "2D plane parity dam break");
        let dom = bld.add(
            "sph_domain",
            "Tank",
            360.0,
            200.0,
            &[
                ("dim", ch(DIMS[0])),
                ("plane", ch(plane)),
                ("solver", ch(SOLVERS[0])),
                ("fluid", ch(FLUIDS[0])),
                ("wall_mode", ch(WALL_MODES[0])),
                ("center", v3(dom_c[0], dom_c[1], dom_c[2])),
                ("size", v3(dom_s[0], dom_s[1], dom_s[2])),
                ("detail", ch(DETAIL_LEVELS[5])),
                ("dx", n(0.005)),
                ("surface_tension", n(0.0)),
                ("gravity", b(true)),
            ],
        );
        let col = bld.add(
            "sph_liquid",
            "Column",
            140.0,
            200.0,
            &[
                ("source", ch(LIQUID_SOURCES[0])),
                ("center", v3(liq_c[0], liq_c[1], liq_c[2])),
                ("size", v3(liq_s[0], liq_s[1], liq_s[2])),
            ],
        );
        let probe = bld.add("sph_probe", "Probe", 580.0, 200.0, &[("pos", v3(ppos[0], ppos[1], ppos[2]))]);
        bld.con(col, "domain", dom, "objects");
        bld.con(probe, "domain", dom, "objects");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.gravity = grav;
        p.study.t_end = 0.10;
        p.study.dt = 0.005;
        p.study.out_dt = 0.005;

        let r = run(&p, 0);
        let label = format!("sph_plane_parity/{tag}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        let m_end = last(&r, "Tank", "liquid mass");
        let ke_end = last(&r, "Tank", "kinetic energy");
        let phi_end = last(&r, "Probe", "fill fraction φ");
        assert!(
            ke_end > 0.02 && phi_end > 0.5,
            "{label}: surge did not reach probe (ke={ke_end:.5}, phi={phi_end:.4})"
        );
        plane_obs.push((m_end, ke_end, phi_end));
    }
    let (m_ref, ke_ref, phi_ref) = plane_obs[0];
    for (idx, tag) in [(1, "x-z"), (2, "y-z")] {
        let (m, ke, phi) = plane_obs[idx];
        assert!(
            rel(m, m_ref) < 1.0e-6 && rel(ke, ke_ref) < 1.0e-6 && rel(phi, phi_ref) < 1.0e-6,
            "sph_plane_parity: {tag} ({m:.8}, {ke:.8}, {phi:.8}) != x-y ({m_ref:.8}, {ke_ref:.8}, {phi_ref:.8})"
        );
    }

    // 4c. CSS surface tension sensitivity (sigma = 0.0, 0.0728, 0.30 N/m) on a zero-g 2D square
    // water patch (0.06 x 0.06 m, equivalent radius R = 0.06 / sqrt(pi) = 0.03385 m).
    let mut ke_by_sigma = Vec::new();
    let mut p_by_sigma = Vec::new();
    for sigma in [0.0_f64, 0.0728, 0.30] {
        let mut bld = B::new("sph_css_patch", "Zero-gravity 2D square droplet CSS surface tension");
        let dom = bld.add(
            "sph_domain",
            "Box",
            360.0,
            200.0,
            &[
                ("dim", ch(DIMS[0])),
                ("plane", ch(PLANES[0])),
                ("solver", ch(SOLVERS[0])),
                ("fluid", ch(FLUIDS[0])),
                ("wall_mode", ch(WALL_MODES[0])),
                ("center", v3(0.08, 0.08, 0.0)),
                ("size", v3(0.16, 0.16, 0.05)),
                ("detail", ch(DETAIL_LEVELS[5])),
                ("dx", n(0.004)),
                ("surface_tension", n(sigma)),
                ("alpha_visc", n(0.0)),
                ("gravity", b(false)),
            ],
        );
        let patch = bld.add(
            "sph_liquid",
            "Patch",
            140.0,
            200.0,
            &[("source", ch(LIQUID_SOURCES[0])), ("center", v3(0.08, 0.08, 0.0)), ("size", v3(0.06, 0.06, 0.05))],
        );
        let center_probe = bld.add("sph_probe", "Center probe", 580.0, 200.0, &[("pos", v3(0.08, 0.08, 0.0))]);
        bld.con(patch, "domain", dom, "objects");
        bld.con(center_probe, "domain", dom, "objects");
        // Sample at equal dimensionless capillary time t* = t * sqrt(sigma / (rho * R^3)) so the
        // inviscid oscillating square patch (2D Lamb n=4 mode period T_4 ~ 1/sqrt(sigma)) is
        // compared at the exact same oscillation phase across sigma = 0.0728 and 0.30 N/m.
        let t_scale = if sigma > 0.0 { (0.30_f64 / sigma).sqrt() } else { 1.0 };
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0, 0.0, 0.0];
        p.study.t_end = 0.08 * t_scale;
        p.study.dt = 0.004 * t_scale;
        p.study.out_dt = 0.004 * t_scale;

        let r = run(&p, 0);
        let label = format!("sph_css/sigma_{sigma:.4}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        assert_mass_conserved(&label, &r, "Box", 1.0e-10);

        let ke_peak = max_abs(&channel(&r, "Box", "kinetic energy"));
        let p_final = last(&r, "Center probe", "pressure");
        if sigma == 0.0 {
            assert!(
                ke_peak < 1.0e-12 && max_abs(&channel(&r, "Box", "max speed")) < 1.0e-12,
                "{label}: zero-g patch with sigma=0 must stay at rest (ke_peak={ke_peak:.3e} J)"
            );
        } else {
            assert!(
                ke_peak > 1.0e-6 && p_final > 0.5,
                "{label}: expected positive capillary motion & Laplace interior pressure (ke={ke_peak:.3e} J, p={p_final:.3} Pa)"
            );
        }
        ke_by_sigma.push(ke_peak);
        p_by_sigma.push(p_final);
    }
    let dp_007 = p_by_sigma[1] - p_by_sigma[0];
    let dp_030 = p_by_sigma[2] - p_by_sigma[0];
    assert!(
        ke_by_sigma[2] > ke_by_sigma[1] && dp_030 > dp_007,
        "sph_css: sigma=0.30 N/m must produce higher capillary KE & interior pressure than 0.0728 N/m (KE={ke_by_sigma:?}, P={p_by_sigma:?})"
    );
    // Young-Laplace self-similar scaling at equal t*: dp(0.30) / dp(0.0728) = 4.12 within 25%.
    let dp_ratio = dp_030 / dp_007;
    let dp_ratio_exact = 0.30 / 0.0728;
    assert!(
        rel(dp_ratio, dp_ratio_exact) < 0.25,
        "sph_css: Young-Laplace pressure ratio {dp_ratio:.3} vs exact {dp_ratio_exact:.3} (>25%)"
    );
}

/// 5. Light-body vs. heavy-body two-way rigid-body FSI (Archimedes buoyancy ordering without
/// added-mass blow-up) and watertight curved 3D `WallMode::GeometryAsset` cylinder containment.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn sph_light_body_fsi_and_curved_geometry_asset_sensitivity() {
    // 5a. Light floating (400, 700 kg/m^3) vs. heavy sinking (1500 kg/m^3) rigid body in water
    // (rho0 = 998.2 kg/m^3). Block 0.06 x 0.06 x 0.10 m starts submerged at y = 0.10 m inside
    // a 0.30 x 0.16 m water pool (Closed box 0.30 x 0.24 m, t_end = 0.25 s).
    let mut y_final_by_rho = Vec::new();
    for rho_body in [400.0_f64, 700.0, 1500.0] {
        let mut bld = B::new("sph_buoyancy_fsi", "Light/heavy rigid body FSI buoyancy");
        let dom = bld.add(
            "sph_domain",
            "Pool tank",
            520.0,
            200.0,
            &[
                ("dim", ch(DIMS[0])),
                ("plane", ch(PLANES[0])),
                ("solver", ch(SOLVERS[0])),
                ("fluid", ch(FLUIDS[0])),
                ("wall_mode", ch(WALL_MODES[0])),
                ("center", v3(0.15, 0.12, 0.0)),
                ("size", v3(0.30, 0.24, 0.10)),
                ("detail", ch(DETAIL_LEVELS[5])),
                ("dx", n(0.008)),
                ("surface_tension", n(0.0)),
                ("gravity", b(true)),
            ],
        );
        let water = bld.add(
            "sph_liquid",
            "Water pool",
            300.0,
            120.0,
            &[("source", ch(LIQUID_SOURCES[0])), ("center", v3(0.15, 0.08, 0.0)), ("size", v3(0.30, 0.16, 0.10))],
        );
        let blk = bld.add(
            "body",
            "Float block",
            120.0,
            280.0,
            &[("density", n(rho_body)), ("pos", v3(0.15, 0.10, 0.0)), ("fixed", b(false))],
        );
        bld.set_geom(blk, box_asset("Float block", [0.0; 3], [0.06, 0.06, 0.10], [0.0; 3]));
        let fsi =
            bld.add("sph_body", "Float FSI", 300.0, 280.0, &[("source", ch(BODY_SOURCES[0])), ("loads", b(true))]);
        bld.con(water, "domain", dom, "objects");
        bld.con(fsi, "body", blk, "frame");
        bld.con(fsi, "domain", dom, "objects");

        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0, -9.81, 0.0];
        p.study.t_end = 0.25;
        p.study.dt = 0.005;
        p.study.out_dt = 0.005;

        let r = run(&p, 0);
        let label = format!("sph_buoyancy_fsi/rho_{rho_body:.0}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        assert_mass_conserved(&label, &r, "Pool tank", 1.0e-10);

        let y_ch = channel(&r, "Float block", "position y");
        let vy_peak = max_abs(&channel(&r, "Float block", "velocity y"));
        assert!(vy_peak < 3.0, "{label}: added-mass instability suspected (peak |vy| = {vy_peak:.3} m/s)");
        let y_end = *y_ch.last().unwrap();
        if rho_body < 998.2 {
            assert!(
                y_end > 0.105,
                "{label}: buoyant body (rho={rho_body}) must rise above initial y=0.10 m, got {y_end:.4} m"
            );
        } else {
            assert!(
                y_end < 0.095,
                "{label}: heavy body (rho={rho_body}) must sink below initial y=0.10 m, got {y_end:.4} m"
            );
        }
        y_final_by_rho.push(y_end);
    }
    assert!(
        y_final_by_rho[0] > y_final_by_rho[1] && y_final_by_rho[1] > y_final_by_rho[2],
        "sph_buoyancy_fsi: Archimedes ordering y_final(400) > y_final(700) > y_final(1500) violated ({y_final_by_rho:?})"
    );

    // 5b. Curved 3D WallMode::GeometryAsset cylinder container filled with a 3D cylindrical water
    // column collapsing radially under gravity (t_end = 0.08 s): assert 100% watertight containment.
    {
        let mut bld = B::new("sph_curved_cylinder", "3D cylindrical GeometryAsset SPH container");
        let dom = bld.add(
            "sph_domain",
            "Cylinder tank",
            360.0,
            200.0,
            &[
                ("dim", ch(DIMS[1])),
                ("plane", ch(PLANES[1])),
                ("solver", ch(SOLVERS[0])),
                ("fluid", ch(FLUIDS[0])),
                ("wall_mode", ch(WALL_MODES[3])), // Geometry asset
                ("detail", ch(DETAIL_LEVELS[5])),
                ("dx", n(0.02)),
                ("boundary_layers", i(3)),
                ("surface_tension", n(0.0)),
                ("output_detail", ch(OUTPUT_DETAILS[1])),
                ("vol_cells", i(24)),
                ("frame_px", i(80)),
                ("gravity", b(true)),
            ],
        );
        bld.set_geom(dom, cyl_asset("Cylinder tank", [0.0, 0.0, 0.0], [0.0, 0.0, 0.24], 0.12));
        let col = bld.add(
            "sph_liquid",
            "Water column",
            140.0,
            200.0,
            &[
                ("source", ch(LIQUID_SOURCES[2])), // Cylinder
                ("center", v3(0.0, 0.0, 0.07)),
                ("radius", n(0.09)),
                ("height", n(0.10)),
            ],
        );
        bld.con(col, "domain", dom, "objects");

        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0, 0.0, -9.81];
        p.study.t_end = 0.08;
        p.study.dt = 0.005;
        p.study.out_dt = 0.005;

        let r = run(&p, 0);
        let label = "sph_curved_cylinder";
        assert_all_finite(label, &r);
        assert_audit_pass(label, &p, &r);
        let (m0, _) = assert_mass_conserved(label, &r, "Cylinder tank", 1.0e-10);
        let n_part = channel(&r, "Cylinder tank", "active particles");
        let n0 = n_part[0];
        assert!(
            n0 >= 200.0 && n_part.iter().all(|&np| (np - n0).abs() < 1e-6),
            "{label}: cylinder container leaked particles (n0={n0}, final={}, M0={m0:.4} kg)",
            *n_part.last().unwrap()
        );
        let ke_peak = max_abs(&channel(&r, "Cylinder tank", "kinetic energy"));
        assert!(
            ke_peak > 0.05,
            "{label}: water column inside cylinder did not collapse dynamically (ke_peak={ke_peak:.4} J)"
        );
    }
}

/// 6. Liquid free-surface reconstruction sensitivity: strided SPH color-field `eff_dx` and voxel
/// cap invariance on `sph_dam_break_3d`, synthetic thin-baffle NaN clamping + isolated droplet
/// manifold & Taubin volume preservation, and 2D slab extrusion across `sph_surface_res`.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn liquid_surface_reconstruction_stride_cap_baffle_and_2d_export_sensitivity() {
    // 6a. sph_dam_break_3d at particle_stride = 1, 2, 4 and sph_color_field max_cells = 48, 72, 96.
    let mut vol_stride1_ref = 0.0_f64;
    let mut eff_dx_by_stride = Vec::new();
    for stride in [1_i64, 2, 4] {
        let mut p = demo_id("sph_dam_break_3d");
        p.study.t_end = 0.15;
        set_comp_attr(&mut p, "3D tank", "particle_stride", i(stride));
        let r = run(&p, 0);
        let label = format!("liquid_viz_3d/stride_{stride}");
        assert_all_finite(&label, &r);
        let cfd = r.cfd.as_ref().expect("sph_dam_break_3d must emit CfdViz");
        let dom = &cfd.domains[0];
        let fi = dom.frames.len() - 1;
        let pf = &dom.frames[fi].particles[0];
        if stride > 1 {
            assert!(
                pf.eff_dx.is_finite() && pf.eff_dx as f64 > dom.dx,
                "{label}: strided frame must populate eff_dx > dx (eff_dx={}, dx={})",
                pf.eff_dx,
                dom.dx
            );
            eff_dx_by_stride.push(pf.eff_dx as f64);
        }

        let caps: &[u32] = if stride == 1 { &[72, 48, 96] } else { &[72] };
        for &max_cells in caps {
            let (phi, spd) = sph_color_field(dom, fi, max_cells)
                .unwrap_or_else(|| panic!("{label}/cap_{max_cells}: sph_color_field returned None"));
            let mesh = liquid_surface_with(&phi, 0.5, 500_000, 4, Some(&spd), LiquidAppearance::Water);
            let mlabel = format!("{label}/cap_{max_cells}");
            assert_closed_2_manifold(&mlabel, &mesh);
            let vol = mesh_signed_volume(&mesh);
            assert!(vol > 0.0, "{mlabel}: expected strictly positive signed volume, got {vol:.6}");
            // Midpoint-rule volume of the region {phi >= 0.5} of the very field that was meshed: the independent
            // reference for the surface reconstruction (the iso-surface mesh must enclose this volume up to the
            // interpolation error of the marching tetrahedra and the volume-preserving smoothing), as opposed to
            // the continuum column volume, which also contains the kernel smoothing bias of the color field.
            let v_quad = phi.values.iter().filter(|v| v.is_finite() && **v >= 0.5).count() as f64
                * phi.h[0]
                * phi.h[1]
                * phi.h[2];
            measure(&format!("liquid_mesh_vs_quadrature_{mlabel}"), vol, v_quad);
            measure(&format!("liquid_mesh_vs_true_column_{mlabel}"), vol, 0.0225);
            // The mesh is the marching-tetrahedra surface of the same field that the voxel count integrates; observed
            // -1.4 % to -2.7 % (stride 1, 2, 4), so the bound is 5 %.
            assert!(
                rel(vol, v_quad) < 0.05,
                "{mlabel}: mesh volume {vol:.5} m^3 vs voxel quadrature {v_quad:.5} m^3 of the same field"
            );
            if vol_stride1_ref > 0.0 {
                measure(&format!("liquid_mesh_vs_stride1_cap72_{mlabel}"), vol, vol_stride1_ref);
            }
            if stride == 1 && max_cells == 72 {
                vol_stride1_ref = vol;
                // True column volume is 0.0225 m^3; observed -2.2 % (kernel smoothing bias of the color field), bound 4.5 %.
                assert!(
                    rel(vol, 0.0225) < 0.045,
                    "{mlabel}: reconstructed volume {vol:.5} m^3 far from true liquid volume 0.0225 m^3"
                );
            } else if vol_stride1_ref > 0.0 {
                // Strided / coarse-cap meshes must preserve bulk volume (within 45%, never vanishing).
                assert!(
                    vol > 0.55 * vol_stride1_ref && vol < 1.45 * vol_stride1_ref,
                    "{mlabel}: volume {vol:.5} m^3 diverged from stride-1/cap-72 ref {vol_stride1_ref:.5} m^3"
                );
            }
        }
    }
    assert!(
        eff_dx_by_stride[1] > eff_dx_by_stride[0],
        "liquid_viz_3d: eff_dx must increase with particle_stride (stride 2 vs 4 = {eff_dx_by_stride:?})"
    );

    // 6b. Synthetic 1-voxel thin-baffle test on a 24 x 16 x 16 VolumeGrid:
    // liquid (phi = 1.0) for i < 11, solid baffle (NaN) at i == 11, air (phi = 0.0) for i > 11.
    {
        let n_grid = [24u32, 16, 16];
        let h = 0.01_f64;
        let lo = [0.0; 3];
        let mut vals = vec![0.0_f32; (n_grid[0] * n_grid[1] * n_grid[2]) as usize];
        for iz in 0..n_grid[2] {
            for iy in 0..n_grid[1] {
                for ix in 0..n_grid[0] {
                    let idx = ((iz * n_grid[1] + iy) * n_grid[0] + ix) as usize;
                    vals[idx] = if ix < 11 {
                        1.0
                    } else if ix == 11 {
                        f32::NAN
                    } else {
                        0.0
                    };
                }
            }
        }
        let phi = VolumeGrid::new("baffle test", n_grid, lo, [h; 3], vals);
        let mesh = liquid_surface_with(&phi, 0.5, 500_000, 4, None, LiquidAppearance::Water);
        assert_closed_2_manifold("liquid_viz/thin_baffle", &mesh);
        let vol = mesh_signed_volume(&mesh);
        assert!(vol > 0.0, "liquid_viz/thin_baffle: expected positive signed volume, got {vol:.6}");
        // Baffle cell center sits at x_baffle = lo[0] + (11 + 0.5) * h; dry face is x_baffle + 0.5 * h.
        let x_baffle = lo[0] + 11.5 * h;
        let bleed_tris = mesh
            .tris
            .iter()
            .filter(|&&[a, b, c]| {
                let xc = (mesh.verts[a as usize][0] + mesh.verts[b as usize][0] + mesh.verts[c as usize][0]) / 3.0;
                xc > x_baffle + 0.5 * h
            })
            .count();
        assert_eq!(
            bleed_tris,
            0,
            "liquid_viz/thin_baffle: {bleed_tris} triangles bled across 1-voxel baffle onto dry side x > {:.4} m",
            x_baffle + 0.5 * h
        );
    }

    // 6c. Isolated spherical droplet (r = 3 h) closed 2-manifold & 5-pass Taubin volume preservation.
    {
        let n_grid = [24u32, 24, 24];
        let h = 0.01_f64;
        let lo = [0.0; 3];
        let center = [0.12_f64, 0.12, 0.12];
        let r_drop = 3.0 * h;
        let mut vals = vec![0.0_f32; (n_grid[0] * n_grid[1] * n_grid[2]) as usize];
        for iz in 0..n_grid[2] {
            let z = lo[2] + (iz as f64 + 0.5) * h;
            for iy in 0..n_grid[1] {
                let y = lo[1] + (iy as f64 + 0.5) * h;
                for ix in 0..n_grid[0] {
                    let x = lo[0] + (ix as f64 + 0.5) * h;
                    let d = ((x - center[0]).powi(2) + (y - center[1]).powi(2) + (z - center[2]).powi(2)).sqrt();
                    let idx = ((iz * n_grid[1] + iy) * n_grid[0] + ix) as usize;
                    vals[idx] = (0.5 + (r_drop - d) / h).clamp(0.0, 1.0) as f32;
                }
            }
        }
        let phi = VolumeGrid::new("droplet test", n_grid, lo, [h; 3], vals);
        let mesh_raw = liquid_surface_with(&phi, 0.5, 500_000, 0, None, LiquidAppearance::Water);
        let mesh_fair = liquid_surface_with(&phi, 0.5, 500_000, 5, None, LiquidAppearance::Water);
        assert_closed_2_manifold("liquid_viz/droplet_raw", &mesh_raw);
        assert_closed_2_manifold("liquid_viz/droplet_taubin5", &mesh_fair);

        let v_exact = (4.0 / 3.0) * std::f64::consts::PI * r_drop.powi(3);
        let v_raw = mesh_signed_volume(&mesh_raw);
        let v_fair = mesh_signed_volume(&mesh_fair);
        assert!(
            v_raw > 0.0 && v_fair > 0.0,
            "liquid_viz/droplet: expected positive signed volumes (raw={v_raw:.3e}, fair={v_fair:.3e})"
        );
        measure("liquid_droplet_raw_vs_analytic", v_raw, v_exact);
        measure("liquid_droplet_taubin_vs_raw", v_fair, v_raw);
        // Raw marching-tetrahedra volume of r = 3h sphere matches analytic (4/3)*pi*r^3 within 8 % (observed -4.1 %).
        assert!(
            rel(v_raw, v_exact) < 0.08,
            "liquid_viz/droplet: raw volume {v_raw:.3e} m^3 vs analytic {v_exact:.3e} m^3"
        );
        // 5-pass Taubin fairing (lambda=0.33, mu=-0.34, symmetric pair cap) preserves droplet volume < 1 % (observed 0.37 %).
        assert!(
            rel(v_fair, v_raw) < 0.01,
            "liquid_viz/droplet: 5-pass Taubin fairing drifted volume by {:.2}% (raw={v_raw:.3e}, fair={v_fair:.3e})",
            100.0 * rel(v_fair, v_raw)
        );
    }

    // 6d. 2D slab extrusion sensitivity on sph_dam_break_2d at sph_surface_res = 0, 48, 96.
    {
        let mut p = demo_id("sph_dam_break_2d");
        p.study.t_end = 0.14;
        let r = run(&p, 0);
        assert_all_finite("liquid_viz_2d/run", &r);
        let cfd = r.cfd.as_ref().expect("sph_dam_break_2d must emit CfdViz");
        let dom = &cfd.domains[0];
        let fi = dom.frames.len() - 1;

        let mut vols = Vec::new();
        for res in [0_u32, 48, 96] {
            let (phi, spd) = build_2d_liquid_grids(dom, fi, res)
                .unwrap_or_else(|| panic!("liquid_viz_2d/res_{res}: build_2d_liquid_grids returned None"));
            let mesh = liquid_surface_with(&phi, 0.5, 500_000, 4, Some(&spd), LiquidAppearance::Water);
            let label = format!("liquid_viz_2d/res_{res}");
            assert_closed_2_manifold(&label, &mesh);
            let vol = mesh_signed_volume(&mesh);
            assert!(vol > 0.0, "{label}: expected strictly positive slab signed volume, got {vol:.6}");
            let v_quad = phi.values.iter().filter(|v| v.is_finite() && **v >= 0.5).count() as f64
                * phi.h[0]
                * phi.h[1]
                * phi.h[2];
            measure(&format!("liquid_slab_mesh_vs_quadrature_res_{res}"), vol, v_quad);
            // Observed -3.8 % (res 0), -9.0 % (res 48), -3.7 % (res 96): the particle-splatted 2D grids are coarse; bound 15 %.
            assert!(
                rel(vol, v_quad) < 0.15,
                "{label}: slab mesh volume {vol:.6e} m^3 vs voxel quadrature {v_quad:.6e} m^3 of the same field"
            );
            vols.push(vol);
        }
        // Particle-splatted 2D slabs (48, 96) should stay consistent with the field-plane slab (0).
        for (idx, res) in [(1, 48_u32), (2, 96_u32)] {
            measure(&format!("liquid_slab_res_{res}_vs_res0"), vols[idx], vols[0]);
            assert!(
                vols[idx] > 0.85 * vols[0] && vols[idx] < 1.15 * vols[0],
                "liquid_viz_2d/res_{res}: slab volume {:.6} m^3 diverged from res=0 ref {:.6} m^3",
                vols[idx],
                vols[0]
            );
        }
    }
}
