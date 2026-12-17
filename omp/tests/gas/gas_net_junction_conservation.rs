//! Direct kernel conservation checks for `omp::gas::net` at multi-branch and pipe-to-pipe junctions:
//!
//! 1. **Three-branch junction volume (`End::Vol` with `junction = true`):**
//!    An isolated adiabatic Y-junction connects three 1D finite-volume pipes of distinct cross-sectional
//!    areas and cell sizes (`P0`, `P1`, `P2`) to three closed end volumes (`V0`, `V1`, `V2`) initially
//!    at distinct pressures, temperatures, and compositions (N2, O2, and H2O/N2 from the embedded
//!    `h2o2.yaml` thermo deck). Across acoustic wave reflections and multi-species mixing:
//!    - Total mass $M_{\text{tot}} = \sum_v m_v + \sum_{p,i} \rho_i A_i \Delta x_p$ is conserved to
//!      $< 10^{-10}$ relative drift.
//!    - Every species mass $M_k = \sum_v m_v Y_{v,k} + \sum_{p,i} \rho_i Y_{i,k} A_i \Delta x_p$ is
//!      conserved to $< 10^{-10}$ relative drift.
//!    - Total energy $E_{\text{tot}} = \sum_v U_v + \sum_{p,i} \rho_i (e_i + \tfrac{1}{2} u_i^2) A_i \Delta x_p$
//!      is conserved to $< 10^{-10}$ relative to the sensible energy scale $M_{\text{tot}} c_v T_0$.
//!    - Per-step junction mass-flux closure holds to machine precision ($< 10^{-12}$):
//!      $$\bar{\dot{m}}_J = \sum_{b=0}^{2} s_b\,\bar{\dot{m}}_{\text{pipe},b}.$$
//!    - With identical twin outlet branches, mass and enthalpy split symmetrically to $< 10^{-12}$.
//!
//! 2. **Collinear multi-pipe junction ring (`End::Pipe` with flux-buffered LTS):**
//!    Three frictionless pipes of identical cross-sectional area $A = 4 \times 10^{-4}\text{ m}^2$
//!    and graded cell counts (`12`, `6`, `24` cells over $L = 0.30\text{ m}$ each, triggering 2:1
//!    power-of-2 local time stepping across `End::Pipe` HLLC joins) are connected in a closed
//!    periodic ring with no external walls. Across multiple acoustic crossings of all three joins,
//!    total mass, per-species mass, total axial momentum $P_x = \sum_{p,i} \rho_i u_i A \Delta x_p$,
//!    and total energy are all conserved to $< 10^{-10}$ relative error.
//!
//! # References
//! * E. F. Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed., Springer, 2009
//!   (Chapter 10, HLLC conservative flux; discrete conservation on non-uniform grids).
//! * R. S. Benson, *The Thermodynamics and Gas Dynamics of Internal-Combustion Engines*, Vol. 1,
//!   Clarendon Press, Oxford, 1982 (constant-pressure multi-branch junction closure).

use omp::gas::chem::Chem;
use omp::gas::net::{End, Friction, Runtime};
use omp::gas::thermo;

struct Budget {
    mass: f64,
    species: Vec<f64>,
    momentum: f64,
    energy: f64,
    mom_scale: f64,
    sensible_scale: f64,
}

fn network_budget(rt: &Runtime) -> Budget {
    let ns = rt.ns;
    let mut mass = 0.0;
    let mut species = vec![0.0; ns];
    let mut momentum = 0.0;
    let mut energy = 0.0;
    let mut mom_scale = 0.0;

    for v in &rt.vols {
        assert!(v.fixed.is_none(), "closed-system conservation test expects no fixed reservoirs");
        mass += v.m;
        for (k, &yk) in v.y.iter().enumerate() {
            species[k] += v.m * yk;
        }
        energy += rt.x[v.off];
    }

    for p in &rt.pipes {
        for i in 0..p.n {
            let vol = p.ac[i] * p.dx;
            let q = p.prim[i];
            let dm = q.rho * vol;
            mass += dm;
            for k in 0..ns {
                species[k] += dm * p.y[i * ns + k];
            }
            momentum += dm * q.u;
            mom_scale += dm * (q.u.abs() + q.c);
            energy += dm * (p.mixes[i].e(q.t) + 0.5 * q.u * q.u);
        }
    }

    let sensible_scale = (mass * 750.0 * 300.0).max(1.0);
    Budget { mass, species, momentum, energy, mom_scale: mom_scale.max(1.0), sensible_scale }
}

#[test]
fn three_branch_junction_conserves_mass_species_energy_and_flux_closure() {
    let mech = thermo::load("h2o2.yaml", "").expect("embedded h2o2 mechanism");
    let chem = Chem::new(mech.clone(), false).expect("chem init");
    let y_n2 = mech.y_of_x("N2:1").expect("N2");
    let y_o2 = mech.y_of_x("O2:1").expect("O2");
    let y_mix = mech.y_of_x("H2O:0.2, N2:0.8").expect("H2O/N2");
    let i_n2 = mech.index("N2").expect("N2 idx");
    let i_o2 = mech.index("O2").expect("O2 idx");
    let i_h2o = mech.index("H2O").expect("H2O idx");

    let mut rt = Runtime::new(mech, chem);
    let v0 = rt.add_vol("V0", "", 1.2e-3, 3.2e5, 420.0, y_n2.clone(), None);
    let v1 = rt.add_vol("V1", "", 1.0e-3, 1.1e5, 300.0, y_o2.clone(), None);
    let v2 = rt.add_vol("V2", "", 1.5e-3, 1.4e5, 360.0, y_mix.clone(), None);
    let vj = rt.add_vol("Junction", "", 2.0e-4, 1.8e5, 340.0, y_n2.clone(), None);
    rt.vols[vj].junction = true;

    // Distinct areas and cell lengths across the 3 branches.
    let p0 = rt.add_pipe("P0", 0.30, vec![6.0e-4; 13], 2.4e5, 380.0, 0.0, &y_n2);
    let p1 = rt.add_pipe("P1", 0.25, vec![3.5e-4; 11], 1.3e5, 315.0, 0.0, &y_o2);
    let p2 = rt.add_pipe("P2", 0.36, vec![2.5e-4; 9], 1.6e5, 350.0, 0.0, &y_mix);

    rt.pipes[p0].ends = [End::Vol(v0), End::Vol(vj)]; // end 1 enters Junction (+mdot_mean[1])
    rt.pipes[p1].ends = [End::Vol(vj), End::Vol(v1)]; // end 0 leaves Junction (-mdot_mean[0] enters Junction)
    rt.pipes[p2].ends = [End::Vol(vj), End::Vol(v2)]; // end 0 leaves Junction (-mdot_mean[0] enters Junction)

    let b0 = network_budget(&rt);
    let dt = 2.5e-4;
    let mut max_flux_err = 0.0_f64;

    for step in 0..16 {
        rt.advance(dt).expect("advance 3-branch junction");

        // Exact step-mean mass flux closure at the 3-branch junction node.
        let mdot_j = rt.vols[vj].mdot_mean;
        let mdot_branches = rt.pipes[p0].mdot_mean[1] - rt.pipes[p1].mdot_mean[0] - rt.pipes[p2].mdot_mean[0];
        let flux_scale = rt.pipes[p0].mdot_mean[1].abs()
            + rt.pipes[p1].mdot_mean[0].abs()
            + rt.pipes[p2].mdot_mean[0].abs()
            + 1e-12;
        let ferr = (mdot_j - mdot_branches).abs() / flux_scale;
        max_flux_err = max_flux_err.max(ferr);
        assert!(
            ferr < 1e-12,
            "step {step}: junction mass-flux closure error {ferr:.3e} (mdot_J={mdot_j:.6e}, sum_branches={mdot_branches:.6e})"
        );
    }

    assert!(rt.substeps >= 16, "expected >= 16 substeps, got {}", rt.substeps);
    // Confirm significant flow occurred out of high-pressure V0 into lower-pressure branches.
    assert!(rt.vols[v0].p < 3.0e5, "expected V0 to blow down from 3.2 bar, got {:.1} Pa", rt.vols[v0].p);
    assert!(rt.vols[v1].p > 1.2e5, "expected V1 to pressurize above 1.2 bar, got {:.1} Pa", rt.vols[v1].p);

    let b1 = network_budget(&rt);
    let m_rel = (b1.mass - b0.mass).abs() / b0.mass;
    let e_rel = (b1.energy - b0.energy).abs() / b0.sensible_scale;
    assert!(m_rel < 1e-10, "3-branch total mass drift {m_rel:.3e} ({} vs {})", b1.mass, b0.mass);
    assert!(e_rel < 1e-10, "3-branch total energy drift {e_rel:.3e} ({} vs {})", b1.energy, b0.energy);

    for (name, idx) in [("N2", i_n2), ("O2", i_o2), ("H2O", i_h2o)] {
        let s_rel = (b1.species[idx] - b0.species[idx]).abs() / b0.species[idx];
        assert!(
            s_rel < 1e-10,
            "3-branch species {name} mass drift {s_rel:.3e} ({:.6e} vs {:.6e})",
            b1.species[idx],
            b0.species[idx]
        );
    }
    assert!(max_flux_err < 1e-12);
}

#[test]
fn symmetric_twin_branch_junction_splits_flow_identically() {
    let mech = thermo::load("h2o2.yaml", "").expect("embedded h2o2 mechanism");
    let chem = Chem::new(mech.clone(), false).expect("chem init");
    let y_n2 = mech.y_of_x("N2:1").expect("N2");

    let mut rt = Runtime::new(mech, chem);
    let v_in = rt.add_vol("Inlet", "", 1.0e-3, 3.0e5, 380.0, y_n2.clone(), None);
    let v_a = rt.add_vol("OutA", "", 1.0e-3, 1.0e5, 300.0, y_n2.clone(), None);
    let v_b = rt.add_vol("OutB", "", 1.0e-3, 1.0e5, 300.0, y_n2.clone(), None);
    let vj = rt.add_vol("Tee", "", 1.5e-4, 1.5e5, 320.0, y_n2.clone(), None);
    rt.vols[vj].junction = true;

    let p_in = rt.add_pipe("Feed", 0.24, vec![5.0e-4; 13], 2.2e5, 350.0, 0.0, &y_n2);
    let p_a = rt.add_pipe("BranchA", 0.24, vec![2.5e-4; 13], 1.2e5, 305.0, 0.0, &y_n2);
    let p_b = rt.add_pipe("BranchB", 0.24, vec![2.5e-4; 13], 1.2e5, 305.0, 0.0, &y_n2);
    rt.pipes[p_in].ends = [End::Vol(v_in), End::Vol(vj)];
    rt.pipes[p_a].ends = [End::Vol(vj), End::Vol(v_a)];
    rt.pipes[p_b].ends = [End::Vol(vj), End::Vol(v_b)];

    for _ in 0..10 {
        rt.advance(2.0e-4).expect("advance symmetric tee");
    }

    let ma = rt.pipes[p_a].mdot_mean[0];
    let mb = rt.pipes[p_b].mdot_mean[0];
    assert!(ma > 1e-3, "expected nonzero branch outflow, got {ma:.6e} kg/s");
    let sym_err = (ma - mb).abs() / ma.abs();
    assert!(sym_err < 1e-12, "twin branch mass flow asymmetry {sym_err:.3e} ({ma:.6e} vs {mb:.6e})");
    let p_asym = (rt.vols[v_a].p - rt.vols[v_b].p).abs() / rt.vols[v_a].p;
    assert!(p_asym < 1e-12, "twin outlet volume pressure asymmetry {p_asym:.3e}");
}

#[test]
fn collinear_pipe_junction_ring_conserves_mass_momentum_and_energy() {
    let mech = thermo::load("h2o2.yaml", "").expect("embedded h2o2 mechanism");
    let chem = Chem::new(mech.clone(), false).expect("chem init");
    let y_n2 = mech.y_of_x("N2:1").expect("N2");
    let y_o2 = mech.y_of_x("O2:1").expect("O2");
    let y_half = mech.y_of_x("N2:0.5, O2:0.5").expect("N2/O2");
    let i_n2 = mech.index("N2").expect("N2 idx");
    let i_o2 = mech.index("O2").expect("O2 idx");

    let mut rt = Runtime::new(mech, chem);
    let area = 4.0e-4;
    // Graded cell sizes (12, 6, 24 cells over 0.30 m each) exercise 2:1 flux-buffered LTS across
    // direct HLLC pipe-to-pipe joins with zero wall friction and no external boundaries.
    let p0 = rt.add_pipe("P0", 0.30, vec![area; 13], 2.5e5, 380.0, 60.0, &y_n2);
    let p1 = rt.add_pipe("P1", 0.30, vec![area; 7], 1.2e5, 310.0, 15.0, &y_o2);
    let p2 = rt.add_pipe("P2", 0.30, vec![area; 25], 1.6e5, 340.0, -20.0, &y_half);

    for &pi in &[p0, p1, p2] {
        rt.pipes[pi].friction = Friction::None;
    }
    // Closed periodic ring: P0[1] <-> P1[0], P1[1] <-> P2[0], P2[1] <-> P0[0].
    rt.pipes[p0].ends = [End::Pipe(p2, 1), End::Pipe(p1, 0)];
    rt.pipes[p1].ends = [End::Pipe(p0, 1), End::Pipe(p2, 0)];
    rt.pipes[p2].ends = [End::Pipe(p1, 1), End::Pipe(p0, 0)];

    let b0 = network_budget(&rt);
    assert!(b0.momentum.abs() > 1e-4, "expected nonzero initial ring momentum, got {:.6e}", b0.momentum);

    // Advance 4 ms (~1.4 m acoustic travel across the 0.90 m ring -> waves cross every join).
    for _ in 0..20 {
        rt.advance(2.0e-4).expect("advance periodic pipe ring");
    }

    let b1 = network_budget(&rt);
    let m_rel = (b1.mass - b0.mass).abs() / b0.mass;
    let mom_rel = (b1.momentum - b0.momentum).abs() / b0.mom_scale;
    let mom_rel_init = (b1.momentum - b0.momentum).abs() / b0.momentum.abs();
    let e_rel = (b1.energy - b0.energy).abs() / b0.sensible_scale;

    assert!(m_rel < 1e-11, "pipe-ring mass drift {m_rel:.3e} ({:.6e} vs {:.6e})", b1.mass, b0.mass);
    assert!(
        mom_rel < 1e-11 && mom_rel_init < 1e-10,
        "pipe-ring axial momentum drift {mom_rel:.3e} (rel to P0: {mom_rel_init:.3e}, {:.6e} vs {:.6e})",
        b1.momentum,
        b0.momentum
    );
    assert!(e_rel < 1e-11, "pipe-ring total energy drift {e_rel:.3e} ({:.6e} vs {:.6e})", b1.energy, b0.energy);

    for (name, idx) in [("N2", i_n2), ("O2", i_o2)] {
        let s_rel = (b1.species[idx] - b0.species[idx]).abs() / b0.species[idx];
        assert!(
            s_rel < 1e-11,
            "pipe-ring species {name} drift {s_rel:.3e} ({:.6e} vs {:.6e})",
            b1.species[idx],
            b0.species[idx]
        );
    }
}
