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
    if omp::cfd::helper::locate_lbm().is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no omp-lbm helper or no compute device");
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
    assert!(rel(mean, -f_exact) < 0.06, "wall pressure force y = {mean:.3} N vs −ρ g h A = {:.3} N", -f_exact);
    let pmax = last(&r, "Slab flow", "max. wall pressure");
    assert!(rel(pmax, p_exact) < 0.08, "peak wall pressure {pmax:.1} Pa vs ρ g h = {p_exact:.1} Pa");
    let ry = channel(&r, "Base support", "reaction Fy");
    let tail = &ry[ry.len() - ry.len() / 5..];
    let reaction = tail.iter().sum::<f64>() / tail.len() as f64;
    assert!(rel(reaction, f_exact) < 0.10, "support reaction Fy = {reaction:.3} N vs ρ g h A = {f_exact:.3} N");
}
