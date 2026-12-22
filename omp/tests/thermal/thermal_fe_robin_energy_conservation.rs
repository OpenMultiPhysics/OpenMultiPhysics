//! Lumped thermal mass coupled to a thermal FE solid through a conductance: the pair conserves energy at coarse steps.
//!
//! A Thermal Mass C1 = 486 J/K at 400 K is joined by a conductance G = 0.5 W/K to the top face of a 0.1 × 0.1 × 0.02 m
//! aluminium-like block (ρ = 2700 kg/m³, c_p = 900 J/(kg·K), k = 200 W/(m·K), 293.15 K, Hexa 8). Its heat capacity is
//! C2 = ρ·c_p·V = 2700·900·2e-4 = 486 J/K, there is no other exchange, so both settle (block diffusion time ≈ 12 s,
//! coupling time constant C1·C2/((C1 + C2)·G) = 486 s) at the energy-weighted mean
//! T_f = (C1·400 + C2·293.15)/(C1 + C2) = 346.575 K.
//! The FE surface load takes the network node temperature at the start of the step; without a reconciliation of
//! the energy that the staggered step mis-books (the 'debt', G·(T_env − T_s)·dt per step, repaid in the next step) the
//! total energy drifts by O(dt/τ) of the exchanged energy (several K at dt = 600 s). With the debt the final state
//! is off by only the single open debt of the last step.
//! Tolerances: dt = 100 s (τ/5): 0.01 K; dt = 600 s (> τ): the last open debt G·ΔT·dt/C ≈ 0.1 K, so 0.15 K.

use crate::common::*;

fn final_temperatures(dt: f64) -> (f64, f64) {
    let mut b = B::new("lumped to FE", "");
    let hot = b.add("th_mass", "Hot", 0.0, 0.0, &[("c", n(486.0)), ("T0", n(400.0))]);
    let link = b.add("th_conduction", "Link", 150.0, 0.0, &[("mode", ch("Thermal conductance")), ("g", n(0.5))]);
    let blk = b.add(
        "fe_solid",
        "Block",
        300.0,
        0.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(0.02)),
            ("min_size", n(0.02)),
            ("rho", n(2700.0)),
            ("k", n(200.0)),
            ("cp", n(900.0)),
            ("T0", n(293.15)),
        ],
    );
    b.set_fe(blk, solid_box([0.0; 3], [0.1, 0.1, 0.02], vec![plane_area("top", [0.0, 0.0, 0.02], [0.0, 0.0, 1.0])]));
    b.con(link, "a", hot, "node");
    b.con(link, "b", blk, "top");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 6000.0;
    s.dt = dt;
    s.out_dt = dt;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    let r = run(&b.p, 0);
    (last(&r, "Hot", "temperature"), last(&r, "Block", "part temperature mean"))
}

#[test]
fn lumped_fe_pair_conserves_energy() {
    let tf = (486.0 * 400.0 + 486.0 * 293.15) / 972.0;
    for (dt, tol) in [(100.0, 0.01), (600.0, 0.15)] {
        let (th, tb) = final_temperatures(dt);
        measure(&format!("lumped_settled_error_k_dt{dt}"), (th - tf).abs().max((tb - tf).abs()), 0.0);
        assert!(
            (th - tf).abs() < tol && (tb - tf).abs() < tol,
            "dt = {dt} s: lumped {th} K, FE mean {tb} K vs energy balance {tf} K (tolerance {tol} K)"
        );
    }
}
