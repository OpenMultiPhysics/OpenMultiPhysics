#![allow(unused_imports)]
use super::*;
use omp_core::cfd::defs::{EROSION_MODES, EVAP_MODES, FACES, PARTICLE_MODES, PARTICLE_REGIONS};
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Evaporating droplets (d²-law) and a shot-blasted wall (Finnie erosion) in a still-air chamber.
///
/// Chamber `0.2 m` cube of still air (`ρ = 1.204 kg/m³`, `ν = 1 × 10⁻³ m²/s` so that the lattice stays well resolved; the
/// gas viscosity enters the drag only), no-slip walls, gravity off.
/// - 'Water droplets': one droplet of `d0 = 30 µm` at `350 K` (isothermal) in dry air at 1 atm: Spalding number
///   `B_M = (Y_s − Y_∞)/(1 − Y_s)` with `Y_s` from the Clausius–Clapeyron vapor pressure (`p_sat(350 K) = 41.5 kPa`),
///   `K = 8 ρ_g D_v ln(1 + B_M)/ρ_l ≈ 8.6e-8 m²/s`, lifetime `d0²/K ≈ 10.5 ms`; 'mean d²' falls linearly with slope `−K`.
/// - 'Steel shot': 8 parcels of `d = 5 mm`, `ρ = 7800 kg/m³` shot at `10 m/s` under `30°` to the floor; Finnie
///   (`p = 1 GPa`, `ψ = K = 2`, `tan α = 0.577 > K/6`): `V = m v² cos²α/(6 p ψ) = 3.2e-12 m³` per parcel.
pub fn build() -> Project {
    let mut b = B::new(
        "Droplet evaporation (d²-law) and wall erosion (Finnie) in a still chamber",
        "A 0.2 m cube of still air (ρ = 1.204 kg/m³, no-slip walls, gravity off, 16³ cells; ν is set to 1×10⁻³ m²/s to keep the lattice relaxation time at 0.58, it enters only the Schiller-Naumann drag) holds two sets of one-way host-side parcels \
         that move with the gas velocity of the lattice. 'Water droplets': one droplet d0 = 30 µm at 350 K (isothermal) in dry air at 101325 Pa evaporates by the d²-law of Spalding mass transfer, d(d²)/dt = −K with K = 8·ρ_g·D_v·ln(1 + B_M)/ρ_l (still gas, Sh = 2; ρ_g = 1.204 kg/m³, D_v = 2.5e-5 m²/s, \
         ρ_l = 997 kg/m³, L_v = 2.26 MJ/kg, M_v = 18.015 g/mol, T_boil = 373.15 K, B_M = 0.43 at 350 K): K ≈ 8.6e-8 m²/s, lifetime d0²/K ≈ 10.5 ms. \
         'Steel shot': 8 parcels of d = 5 mm, ρ = 7800 kg/m³ start 5 cm above the floor at the same point and are shot at 10 m/s under 30° towards the floor (v = (8.66, −5, 0) m/s); the floor is the eroding wall (Finnie, flow stress 1 GPa, ψ = K = 2). Since tan 30° = 0.577 > K/6 the \
         eroded volume per parcel is V = m·v²·cos²α/(6·p·ψ) with m = 5.1e-4 kg, v = 10 m/s (the drag of the gas takes 0.4 % of the speed over the 10 ms flight): 3.2e-12 m³, 2.6e-11 m³ for the 8 parcels. \
         Analytic checks: (1) 'mean d²' of 'Water droplets' = d0² − K·t (linear), 'airborne parcels' drops to 0 at t ≈ d0²/K; 'evaporated mass fraction' → 1; (2) 'eroded volume' of 'Steel shot' = 8·3.2e-12 m³ (±3 %), 'wall impacts' ≥ 8 (the parcels rebound with e = 0.8 and hit the non-eroding walls afterwards). \
         One-way: the vapor and the droplets do not act on the fluid. Plots: mean d², airborne parcels, evaporated mass fraction, eroded volume and peak erosion depth.",
    );
    let dom = b.add(
        "cfd_domain",
        "Chamber",
        360.0,
        260.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(16)),
            ("fluid", ch("Custom")),
            ("rho", n(1.204)),
            ("nu", n(1.0e-3)),
            ("k", n(0.0257)),
            ("cp", n(1005.0)),
            ("beta", n(3.43e-3)),
            ("gravity", no()),
            ("u_inf", fc(0.0)),
            ("init_flow", no()),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("u_ref", n(0.625)),
            ("u_lat", n(0.1)),
            ("precision", ch("FP32")),
            ("frame_px", i(64)),
            ("vol_cells", i(4096)),
        ],
    );
    b.set_geom(dom, box_asset("Chamber", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let water = b.add(
        "cfd_particles",
        "Water droplets",
        120.0,
        120.0,
        &[
            ("mode", ch(PARTICLE_MODES[2])),
            ("count", i(1)),
            ("rho_p", n(997.0)),
            ("diameter", n(30e-6)),
            ("v0", v3(0.0, 0.0, 0.0)),
            ("region", ch(PARTICLE_REGIONS[1])),
            ("center", v3(0.0, 0.0, 0.0)),
            ("evaporation", ch(EVAP_MODES[1])),
            ("t_drop", n(350.0)),
            ("erosion", ch(EROSION_MODES[0])),
        ],
    );
    let shot = b.add(
        "cfd_particles",
        "Steel shot",
        120.0,
        400.0,
        &[
            ("mode", ch(PARTICLE_MODES[2])),
            ("count", i(8)),
            ("rho_p", n(7800.0)),
            ("diameter", n(5e-3)),
            ("v0", v3(8.66, -5.0, 0.0)),
            ("restitution", n(0.8)),
            ("seed", i(3)),
            ("region", ch(PARTICLE_REGIONS[0])),
            ("center", v3(-0.09, -0.05, 0.0)),
            ("size", v3(0.01, 0.01, 0.01)),
            ("evaporation", ch(EVAP_MODES[0])),
            ("erosion", ch(EROSION_MODES[1])),
            ("erosion_wall", ch(FACES[2])),
            ("flow_stress", n(1.0e9)),
            ("fin_psi", n(2.0)),
            ("fin_k", n(2.0)),
        ],
    );
    b.con(water, "domain", dom, "objects");
    b.con(shot, "domain", dom, "objects");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.03;
    s.dt = 0.001;
    s.out_dt = 0.001;
    b.p
}
