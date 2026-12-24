//! VOF wall pressure → FE nodal loads (`cfd_body` option 'VOF wall pressure → FE loads'), hydrostatic column: a water
//! column of `h = 0.10 m` rests on an aluminium FE slab of `0.2 × 0.2 m` that forms the floor of a free-surface tank
//! (demo `cfd_vof_fe_hydrostatic_slab_3d`: `ρ = 998.2 kg/m³`, `g = 9.81 m/s²`, cells of 10 mm). The pressure on the slab is
//! `ρ g h = 979 Pa`, the load `ρ g h A = 39.2 N` downwards (the lattice sets the free surface in the middle of its
//! interface cell and starts in hydrostatic equilibrium: ±6 % for 10 cells), and the clamp must react with the
//! same force once the slab has stopped ringing (±10 %: the dynamic FE slab under a step-wise start). The
//! peak wall pressure is `ρ g h` within 8 %. Skipped without `omp-lbm` or a compute device.

use crate::common::*;

#[test]
fn vof_hydrostatic_load_on_fe_slab() {
    if !crate::common::require_lbm() {
        return;
    }
    let (rho, g, h, area) = (998.2, 9.81, 0.10, 0.04);
    let p_exact = rho * g * h;
    let f_exact = p_exact * area;
    let p = demo_id("cfd_vof_fe_hydrostatic_slab_3d");
    let r = run(&p, 0);
    let fy = channel(&r, "Slab flow", "wall pressure force y");
    let n_last = fy.len();
    let tail = &fy[n_last - n_last / 5..];
    let mean = tail.iter().sum::<f64>() / tail.len() as f64;
    assert_rel_below(mean, -f_exact, 0.06, "wall pressure force y vs −ρ g h A");
    let pmax = last(&r, "Slab flow", "max. wall pressure");
    assert_rel_below(pmax, p_exact, 0.08, "peak wall pressure vs ρ g h");
    let ry = channel(&r, "Base support", "reaction Fy");
    let tail = &ry[ry.len() - ry.len() / 5..];
    let reaction = tail.iter().sum::<f64>() / tail.len() as f64;
    assert_rel_below(reaction, f_exact, 0.10, "support reaction Fy vs ρ g h A");
}
