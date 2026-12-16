//! 2D MAC Darcy-Brinkman flow residual, analytical Jacobian, Newton primal flow, and CHT energy solve.

use faer::sparse::Triplet;
use faer::sparse::linalg::solvers::Lu;

use crate::topopt::driver::{LuCache, lu_solve_col};

use super::types::{
    FlowBoundaryBc, FluidChtObjective, FluidChtProblem, FluidChtSolverCache, LU_ERR_MSG, MacLayout, ThermalBoundaryBc,
    ddn_outlet_vel_and_deriv, l2_norm, smooth_abs_and_deriv,
};

// =================================================================================================
// Flow Residual & Exact Analytical Sparse Jacobian
// =================================================================================================

pub(super) fn eval_flow_residual_and_jac(
    prob: &FluidChtProblem,
    lay: &MacLayout,
    w: &[f64],
    au: &[f64],
    av: &[f64],
    conv_scale: f64,
    need_jac: bool,
) -> (Vec<f64>, Vec<Triplet<usize, usize, f64>>) {
    let nx = lay.nx;
    let ny = lay.ny;
    let dx = prob.dx();
    let dy = prob.dy();
    let inv_dx = 1.0 / dx;
    let inv_dy = 1.0 / dy;
    let inv_dx2 = inv_dx * inv_dx;
    let inv_dy2 = inv_dy * inv_dy;
    let mu = prob.mu_pa_s;
    let rho_f = if prob.include_convection { prob.rho_fluid_kg_m3 * conv_scale } else { 0.0 };
    let eps_u = prob.solver_opts.smooth_upwind_eps * prob.u_scale_ref();
    let use_quad_wall = prob.solver_opts.use_quadratic_wall;

    let sb = mu * (inv_dx2 + inv_dy2) + prob.alpha_min + inv_dx.max(inv_dy);
    let pin_pressure = !prob.has_outlet();

    let mut res = vec![0.0; lay.nw];
    let mut trips = if need_jac { Vec::with_capacity(lay.nw * 9) } else { Vec::new() };

    #[inline]
    fn push_j(need_jac: bool, trips: &mut Vec<Triplet<usize, usize, f64>>, r: usize, c: usize, v: f64) {
        if need_jac {
            trips.push(Triplet::new(r, c, v));
        }
    }

    #[inline]
    fn add_tang_diff_side(
        res: &mut [f64],
        trips: &mut Vec<Triplet<usize, usize, f64>>,
        need_jac: bool,
        mu: f64,
        use_quad_wall: bool,
        bc_a: FlowBoundaryBc,
        bc_b: FlowBoundaryBc,
        u0: f64,
        u1: f64,
        idx0: usize,
        idx1: usize,
        row: usize,
        h_step: f64,
        n_cells: usize,
    ) {
        let inv_h2 = 1.0 / (h_step * h_step);
        for bc in [bc_a, bc_b] {
            match bc {
                FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                    let u_wall = match bc {
                        FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                        _ => 0.0,
                    };
                    let c = 0.5 * mu * inv_h2;
                    if use_quad_wall && n_cells >= 2 {
                        res[row] += c * (3.0 * u0 - (1.0 / 3.0) * u1 - (8.0 / 3.0) * u_wall);
                        push_j(need_jac, trips, row, idx0, 3.0 * c);
                        push_j(need_jac, trips, row, idx1, -(1.0 / 3.0) * c);
                    } else {
                        res[row] += c * 2.0 * (u0 - u_wall);
                        push_j(need_jac, trips, row, idx0, 2.0 * c);
                    }
                }
                FlowBoundaryBc::Outlet { .. } | FlowBoundaryBc::Symmetry => {}
            }
        }
    }

    // 1. U-momentum equations
    for i in 0..=nx {
        for j in 0..ny {
            let row = lay.uid(i, j);
            let u_c = w[row];
            let au_ij = au[i * ny + j];

            if i == 0 || i == nx {
                let bc = if i == 0 { prob.west_bc[j] } else { prob.east_bc[j] };
                match bc {
                    FlowBoundaryBc::Wall | FlowBoundaryBc::Symmetry => {
                        res[row] = sb * u_c;
                        push_j(need_jac, &mut trips, row, row, sb);
                    }
                    FlowBoundaryBc::Inlet { u_n, .. } => {
                        let u_target = if i == 0 { u_n } else { -u_n };
                        res[row] = sb * (u_c - u_target);
                        push_j(need_jac, &mut trips, row, row, sb);
                    }
                    FlowBoundaryBc::Outlet { p_out_pa, .. } => {
                        let ci = if i == 0 { 0 } else { nx - 1 };
                        let p_cell_idx = lay.pid(ci, j);
                        let p_cell = w[p_cell_idx];
                        let u_nbr_idx = lay.uid(if i == 0 { 1 } else { nx - 1 }, j);
                        let u_nbr = w[u_nbr_idx];

                        if i == nx {
                            res[row] += (p_out_pa - p_cell) / (0.5 * dx);
                            push_j(need_jac, &mut trips, row, p_cell_idx, -1.0 / (0.5 * dx));
                        } else {
                            res[row] += (p_cell - p_out_pa) / (0.5 * dx);
                            push_j(need_jac, &mut trips, row, p_cell_idx, 1.0 / (0.5 * dx));
                        }
                        let cx = mu / (0.5 * dx * dx);
                        res[row] += cx * (u_c - u_nbr) + au_ij * u_c;
                        push_j(need_jac, &mut trips, row, row, cx + au_ij);
                        push_j(need_jac, &mut trips, row, u_nbr_idx, -cx);

                        let cy = mu * inv_dy2;
                        if j < ny - 1 {
                            let u_n_idx = lay.uid(i, j + 1);
                            res[row] += cy * (u_c - w[u_n_idx]);
                            push_j(need_jac, &mut trips, row, row, cy);
                            push_j(need_jac, &mut trips, row, u_n_idx, -cy);
                        } else {
                            let n_bc = prob.north_bc[ci];
                            let u_s_idx = lay.uid(i, j - 1);
                            add_tang_diff_side(
                                &mut res,
                                &mut trips,
                                need_jac,
                                mu,
                                use_quad_wall,
                                n_bc,
                                n_bc,
                                u_c,
                                w[u_s_idx],
                                row,
                                u_s_idx,
                                row,
                                dy,
                                ny,
                            );
                        }
                        if j > 0 {
                            let u_s_idx = lay.uid(i, j - 1);
                            res[row] += cy * (u_c - w[u_s_idx]);
                            push_j(need_jac, &mut trips, row, row, cy);
                            push_j(need_jac, &mut trips, row, u_s_idx, -cy);
                        } else {
                            let s_bc = prob.south_bc[ci];
                            let u_n_idx = lay.uid(i, j + 1);
                            add_tang_diff_side(
                                &mut res,
                                &mut trips,
                                need_jac,
                                mu,
                                use_quad_wall,
                                s_bc,
                                s_bc,
                                u_c,
                                w[u_n_idx],
                                row,
                                u_n_idx,
                                row,
                                dy,
                                ny,
                            );
                        }

                        if rho_f > 0.0 {
                            let u_mid = 0.5 * (u_nbr + u_c);
                            let (s_m, ds_m) = smooth_abs_and_deriv(u_mid, eps_u);
                            let up_m = 0.5 * (u_mid + s_m);
                            let um_m = 0.5 * (u_mid - s_m);
                            let dup_m = 0.5 * (1.0 + ds_m);
                            let dum_m = 0.5 * (1.0 - ds_m);
                            let inv_h = 1.0 / (0.5 * dx);
                            if i == nx {
                                let fm = rho_f * (up_m * u_nbr + um_m * u_c);
                                let dfm_dnbr = rho_f * (up_m + 0.5 * (dup_m * u_nbr + dum_m * u_c));
                                let dfm_dc = rho_f * (um_m + 0.5 * (dup_m * u_nbr + dum_m * u_c));
                                let (u_eff, du_eff) = ddn_outlet_vel_and_deriv(u_c, 1.0, eps_u);
                                let fe = rho_f * u_eff * u_c;
                                let dfe_dc = rho_f * (du_eff * u_c + u_eff);
                                res[row] += inv_h * (fe - fm);
                                push_j(need_jac, &mut trips, row, row, inv_h * (dfe_dc - dfm_dc));
                                push_j(need_jac, &mut trips, row, u_nbr_idx, -inv_h * dfm_dnbr);
                            } else {
                                let fm = rho_f * (up_m * u_c + um_m * u_nbr);
                                let dfm_dc = rho_f * (up_m + 0.5 * (dup_m * u_c + dum_m * u_nbr));
                                let dfm_dnbr = rho_f * (um_m + 0.5 * (dup_m * u_c + dum_m * u_nbr));
                                let (u_eff, du_eff) = ddn_outlet_vel_and_deriv(u_c, -1.0, eps_u);
                                let fw = rho_f * u_eff * u_c;
                                let dfw_dc = rho_f * (du_eff * u_c + u_eff);
                                res[row] += inv_h * (fm - fw);
                                push_j(need_jac, &mut trips, row, row, inv_h * (dfm_dc - dfw_dc));
                                push_j(need_jac, &mut trips, row, u_nbr_idx, inv_h * dfm_dnbr);
                            }
                        }
                    }
                }
                continue;
            }

            // Interior u(i, j): 1 <= i <= nx - 1
            let p_r_idx = lay.pid(i, j);
            let p_l_idx = lay.pid(i - 1, j);
            res[row] += (w[p_r_idx] - w[p_l_idx]) * inv_dx + au_ij * u_c;
            push_j(need_jac, &mut trips, row, p_r_idx, inv_dx);
            push_j(need_jac, &mut trips, row, p_l_idx, -inv_dx);
            push_j(need_jac, &mut trips, row, row, au_ij);

            let u_e_idx = lay.uid(i + 1, j);
            let u_w_idx = lay.uid(i - 1, j);
            let cx = mu * inv_dx2;
            res[row] += cx * (2.0 * u_c - w[u_e_idx] - w[u_w_idx]);
            push_j(need_jac, &mut trips, row, row, 2.0 * cx);
            push_j(need_jac, &mut trips, row, u_e_idx, -cx);
            push_j(need_jac, &mut trips, row, u_w_idx, -cx);

            let cy = mu * inv_dy2;
            if j < ny - 1 {
                let u_n_idx = lay.uid(i, j + 1);
                res[row] += cy * (u_c - w[u_n_idx]);
                push_j(need_jac, &mut trips, row, row, cy);
                push_j(need_jac, &mut trips, row, u_n_idx, -cy);
            } else {
                let u_s_idx = lay.uid(i, j - 1);
                add_tang_diff_side(
                    &mut res,
                    &mut trips,
                    need_jac,
                    mu,
                    use_quad_wall,
                    prob.north_bc[i - 1],
                    prob.north_bc[i],
                    u_c,
                    w[u_s_idx],
                    row,
                    u_s_idx,
                    row,
                    dy,
                    ny,
                );
            }
            if j > 0 {
                let u_s_idx = lay.uid(i, j - 1);
                res[row] += cy * (u_c - w[u_s_idx]);
                push_j(need_jac, &mut trips, row, row, cy);
                push_j(need_jac, &mut trips, row, u_s_idx, -cy);
            } else {
                let u_n_idx = lay.uid(i, j + 1);
                add_tang_diff_side(
                    &mut res,
                    &mut trips,
                    need_jac,
                    mu,
                    use_quad_wall,
                    prob.south_bc[i - 1],
                    prob.south_bc[i],
                    u_c,
                    w[u_n_idx],
                    row,
                    u_n_idx,
                    row,
                    dy,
                    ny,
                );
            }

            if rho_f > 0.0 {
                let u_e = w[u_e_idx];
                let ue_avg = 0.5 * (u_c + u_e);
                let (se, dse) = smooth_abs_and_deriv(ue_avg, eps_u);
                let uep = 0.5 * (ue_avg + se);
                let uem = 0.5 * (ue_avg - se);
                let duep = 0.5 * (1.0 + dse);
                let duem = 0.5 * (1.0 - dse);
                let fe = rho_f * (uep * u_c + uem * u_e);
                let dfe_dc = rho_f * (uep + 0.5 * (duep * u_c + duem * u_e));
                let dfe_de = rho_f * (uem + 0.5 * (duep * u_c + duem * u_e));

                let u_w = w[u_w_idx];
                let uw_avg = 0.5 * (u_w + u_c);
                let (sw, dsw) = smooth_abs_and_deriv(uw_avg, eps_u);
                let uwp = 0.5 * (uw_avg + sw);
                let uwm = 0.5 * (uw_avg - sw);
                let duwp = 0.5 * (1.0 + dsw);
                let duwm = 0.5 * (1.0 - dsw);
                let fw = rho_f * (uwp * u_w + uwm * u_c);
                let dfw_dw = rho_f * (uwp + 0.5 * (duwp * u_w + duwm * u_c));
                let dfw_dc = rho_f * (uwm + 0.5 * (duwp * u_w + duwm * u_c));

                res[row] += inv_dx * (fe - fw);
                push_j(need_jac, &mut trips, row, row, inv_dx * (dfe_dc - dfw_dc));
                push_j(need_jac, &mut trips, row, u_e_idx, inv_dx * dfe_de);
                push_j(need_jac, &mut trips, row, u_w_idx, -inv_dx * dfw_dw);

                let vl_n_idx = lay.vid(i - 1, j + 1);
                let vr_n_idx = lay.vid(i, j + 1);
                let vn_avg = 0.5 * (w[vl_n_idx] + w[vr_n_idx]);
                if j < ny - 1 {
                    let u_n_idx = lay.uid(i, j + 1);
                    let u_n = w[u_n_idx];
                    let (sn, dsn) = smooth_abs_and_deriv(vn_avg, eps_u);
                    let vnp = 0.5 * (vn_avg + sn);
                    let vnm = 0.5 * (vn_avg - sn);
                    let dvnp = 0.5 * (1.0 + dsn);
                    let dvnm = 0.5 * (1.0 - dsn);
                    let fn_v = rho_f * (vnp * u_c + vnm * u_n);
                    res[row] += inv_dy * fn_v;
                    push_j(need_jac, &mut trips, row, row, inv_dy * rho_f * vnp);
                    push_j(need_jac, &mut trips, row, u_n_idx, inv_dy * rho_f * vnm);
                    let dfn_dv = rho_f * 0.5 * (dvnp * u_c + dvnm * u_n);
                    push_j(need_jac, &mut trips, row, vl_n_idx, inv_dy * dfn_dv);
                    push_j(need_jac, &mut trips, row, vr_n_idx, inv_dy * dfn_dv);
                } else {
                    for bc_s in [prob.north_bc[i - 1], prob.north_bc[i]] {
                        match bc_s {
                            FlowBoundaryBc::Outlet { .. } => {
                                let (v_eff, dv_eff) = ddn_outlet_vel_and_deriv(vn_avg, 1.0, eps_u);
                                let fn_v = 0.5 * rho_f * v_eff * u_c;
                                res[row] += inv_dy * fn_v;
                                push_j(need_jac, &mut trips, row, row, inv_dy * 0.5 * rho_f * v_eff);
                                let dfn_dv = inv_dy * 0.25 * rho_f * dv_eff * u_c;
                                push_j(need_jac, &mut trips, row, vl_n_idx, dfn_dv);
                                push_j(need_jac, &mut trips, row, vr_n_idx, dfn_dv);
                            }
                            FlowBoundaryBc::Symmetry => {
                                let fn_v = 0.5 * rho_f * vn_avg * u_c;
                                res[row] += inv_dy * fn_v;
                                push_j(need_jac, &mut trips, row, row, inv_dy * 0.5 * rho_f * vn_avg);
                                push_j(need_jac, &mut trips, row, vl_n_idx, inv_dy * 0.25 * rho_f * u_c);
                                push_j(need_jac, &mut trips, row, vr_n_idx, inv_dy * 0.25 * rho_f * u_c);
                            }
                            FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                                let u_b = match bc_s {
                                    FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                    _ => 0.0,
                                };
                                let fn_v = 0.5 * rho_f * vn_avg * u_b;
                                res[row] += inv_dy * fn_v;
                                push_j(need_jac, &mut trips, row, vl_n_idx, inv_dy * 0.25 * rho_f * u_b);
                                push_j(need_jac, &mut trips, row, vr_n_idx, inv_dy * 0.25 * rho_f * u_b);
                            }
                        }
                    }
                }

                let vl_s_idx = lay.vid(i - 1, j);
                let vr_s_idx = lay.vid(i, j);
                let vs_avg = 0.5 * (w[vl_s_idx] + w[vr_s_idx]);
                if j > 0 {
                    let u_s_idx = lay.uid(i, j - 1);
                    let u_s = w[u_s_idx];
                    let (ss, dss) = smooth_abs_and_deriv(vs_avg, eps_u);
                    let vsp = 0.5 * (vs_avg + ss);
                    let vsm = 0.5 * (vs_avg - ss);
                    let dvsp = 0.5 * (1.0 + dss);
                    let dvsm = 0.5 * (1.0 - dss);
                    let fs_v = rho_f * (vsp * u_s + vsm * u_c);
                    res[row] -= inv_dy * fs_v;
                    push_j(need_jac, &mut trips, row, row, -inv_dy * rho_f * vsm);
                    push_j(need_jac, &mut trips, row, u_s_idx, -inv_dy * rho_f * vsp);
                    let dfs_dv = rho_f * 0.5 * (dvsp * u_s + dvsm * u_c);
                    push_j(need_jac, &mut trips, row, vl_s_idx, -inv_dy * dfs_dv);
                    push_j(need_jac, &mut trips, row, vr_s_idx, -inv_dy * dfs_dv);
                } else {
                    for bc_s in [prob.south_bc[i - 1], prob.south_bc[i]] {
                        match bc_s {
                            FlowBoundaryBc::Outlet { .. } => {
                                let (v_eff, dv_eff) = ddn_outlet_vel_and_deriv(vs_avg, -1.0, eps_u);
                                let fs_v = 0.5 * rho_f * v_eff * u_c;
                                res[row] -= inv_dy * fs_v;
                                push_j(need_jac, &mut trips, row, row, -inv_dy * 0.5 * rho_f * v_eff);
                                let dfs_dv = -inv_dy * 0.25 * rho_f * dv_eff * u_c;
                                push_j(need_jac, &mut trips, row, vl_s_idx, dfs_dv);
                                push_j(need_jac, &mut trips, row, vr_s_idx, dfs_dv);
                            }
                            FlowBoundaryBc::Symmetry => {
                                let fs_v = 0.5 * rho_f * vs_avg * u_c;
                                res[row] -= inv_dy * fs_v;
                                push_j(need_jac, &mut trips, row, row, -inv_dy * 0.5 * rho_f * vs_avg);
                                push_j(need_jac, &mut trips, row, vl_s_idx, -inv_dy * 0.25 * rho_f * u_c);
                                push_j(need_jac, &mut trips, row, vr_s_idx, -inv_dy * 0.25 * rho_f * u_c);
                            }
                            FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                                let u_b = match bc_s {
                                    FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                    _ => 0.0,
                                };
                                let fs_v = 0.5 * rho_f * vs_avg * u_b;
                                res[row] -= inv_dy * fs_v;
                                push_j(need_jac, &mut trips, row, vl_s_idx, -inv_dy * 0.25 * rho_f * u_b);
                                push_j(need_jac, &mut trips, row, vr_s_idx, -inv_dy * 0.25 * rho_f * u_b);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. V-momentum equations
    for i in 0..nx {
        for j in 0..=ny {
            let row = lay.vid(i, j);
            let v_c = w[row];
            let av_ij = av[i * (ny + 1) + j];

            if j == 0 || j == ny {
                let bc = if j == 0 { prob.south_bc[i] } else { prob.north_bc[i] };
                match bc {
                    FlowBoundaryBc::Wall | FlowBoundaryBc::Symmetry => {
                        res[row] = sb * v_c;
                        push_j(need_jac, &mut trips, row, row, sb);
                    }
                    FlowBoundaryBc::Inlet { u_n, .. } => {
                        let v_target = if j == 0 { u_n } else { -u_n };
                        res[row] = sb * (v_c - v_target);
                        push_j(need_jac, &mut trips, row, row, sb);
                    }
                    FlowBoundaryBc::Outlet { p_out_pa, .. } => {
                        let cj = if j == 0 { 0 } else { ny - 1 };
                        let p_cell_idx = lay.pid(i, cj);
                        let p_cell = w[p_cell_idx];
                        let v_nbr_idx = lay.vid(i, if j == 0 { 1 } else { ny - 1 });
                        let v_nbr = w[v_nbr_idx];

                        if j == ny {
                            res[row] += (p_out_pa - p_cell) / (0.5 * dy);
                            push_j(need_jac, &mut trips, row, p_cell_idx, -1.0 / (0.5 * dy));
                        } else {
                            res[row] += (p_cell - p_out_pa) / (0.5 * dy);
                            push_j(need_jac, &mut trips, row, p_cell_idx, 1.0 / (0.5 * dy));
                        }
                        let cy = mu / (0.5 * dy * dy);
                        res[row] += cy * (v_c - v_nbr) + av_ij * v_c;
                        push_j(need_jac, &mut trips, row, row, cy + av_ij);
                        push_j(need_jac, &mut trips, row, v_nbr_idx, -cy);

                        let cx = mu * inv_dx2;
                        if i < nx - 1 {
                            let v_e_idx = lay.vid(i + 1, j);
                            res[row] += cx * (v_c - w[v_e_idx]);
                            push_j(need_jac, &mut trips, row, row, cx);
                            push_j(need_jac, &mut trips, row, v_e_idx, -cx);
                        } else {
                            let e_bc = prob.east_bc[cj];
                            let v_w_idx = lay.vid(i - 1, j);
                            add_tang_diff_side(
                                &mut res,
                                &mut trips,
                                need_jac,
                                mu,
                                use_quad_wall,
                                e_bc,
                                e_bc,
                                v_c,
                                w[v_w_idx],
                                row,
                                v_w_idx,
                                row,
                                dx,
                                nx,
                            );
                        }
                        if i > 0 {
                            let v_w_idx = lay.vid(i - 1, j);
                            res[row] += cx * (v_c - w[v_w_idx]);
                            push_j(need_jac, &mut trips, row, row, cx);
                            push_j(need_jac, &mut trips, row, v_w_idx, -cx);
                        } else {
                            let w_bc = prob.west_bc[cj];
                            let v_e_idx = lay.vid(i + 1, j);
                            add_tang_diff_side(
                                &mut res,
                                &mut trips,
                                need_jac,
                                mu,
                                use_quad_wall,
                                w_bc,
                                w_bc,
                                v_c,
                                w[v_e_idx],
                                row,
                                v_e_idx,
                                row,
                                dx,
                                nx,
                            );
                        }

                        if rho_f > 0.0 {
                            let v_mid = 0.5 * (v_nbr + v_c);
                            let (s_m, ds_m) = smooth_abs_and_deriv(v_mid, eps_u);
                            let vp_m = 0.5 * (v_mid + s_m);
                            let vm_m = 0.5 * (v_mid - s_m);
                            let dvp_m = 0.5 * (1.0 + ds_m);
                            let dvm_m = 0.5 * (1.0 - ds_m);
                            let inv_h = 1.0 / (0.5 * dy);
                            if j == ny {
                                let fm = rho_f * (vp_m * v_nbr + vm_m * v_c);
                                let dfm_dnbr = rho_f * (vp_m + 0.5 * (dvp_m * v_nbr + dvm_m * v_c));
                                let dfm_dc = rho_f * (vm_m + 0.5 * (dvp_m * v_nbr + dvm_m * v_c));
                                let (v_eff, dv_eff) = ddn_outlet_vel_and_deriv(v_c, 1.0, eps_u);
                                let fn_v = rho_f * v_eff * v_c;
                                let dfn_dc = rho_f * (dv_eff * v_c + v_eff);
                                res[row] += inv_h * (fn_v - fm);
                                push_j(need_jac, &mut trips, row, row, inv_h * (dfn_dc - dfm_dc));
                                push_j(need_jac, &mut trips, row, v_nbr_idx, -inv_h * dfm_dnbr);
                            } else {
                                let fm = rho_f * (vp_m * v_c + vm_m * v_nbr);
                                let dfm_dc = rho_f * (vp_m + 0.5 * (dvp_m * v_c + dvm_m * v_nbr));
                                let dfm_dnbr = rho_f * (vm_m + 0.5 * (dvp_m * v_c + dvm_m * v_nbr));
                                let (v_eff, dv_eff) = ddn_outlet_vel_and_deriv(v_c, -1.0, eps_u);
                                let fs_v = rho_f * v_eff * v_c;
                                let dfs_dc = rho_f * (dv_eff * v_c + v_eff);
                                res[row] += inv_h * (fm - fs_v);
                                push_j(need_jac, &mut trips, row, row, inv_h * (dfm_dc - dfs_dc));
                                push_j(need_jac, &mut trips, row, v_nbr_idx, inv_h * dfm_dnbr);
                            }
                        }
                    }
                }
                continue;
            }

            // Interior v(i, j): 1 <= j <= ny - 1
            let p_n_idx = lay.pid(i, j);
            let p_s_idx = lay.pid(i, j - 1);
            res[row] += (w[p_n_idx] - w[p_s_idx]) * inv_dy + av_ij * v_c;
            push_j(need_jac, &mut trips, row, p_n_idx, inv_dy);
            push_j(need_jac, &mut trips, row, p_s_idx, -inv_dy);
            push_j(need_jac, &mut trips, row, row, av_ij);

            let v_n_idx = lay.vid(i, j + 1);
            let v_s_idx = lay.vid(i, j - 1);
            let cy = mu * inv_dy2;
            res[row] += cy * (2.0 * v_c - w[v_n_idx] - w[v_s_idx]);
            push_j(need_jac, &mut trips, row, row, 2.0 * cy);
            push_j(need_jac, &mut trips, row, v_n_idx, -cy);
            push_j(need_jac, &mut trips, row, v_s_idx, -cy);

            let cx = mu * inv_dx2;
            if i < nx - 1 {
                let v_e_idx = lay.vid(i + 1, j);
                res[row] += cx * (v_c - w[v_e_idx]);
                push_j(need_jac, &mut trips, row, row, cx);
                push_j(need_jac, &mut trips, row, v_e_idx, -cx);
            } else {
                let v_w_idx = lay.vid(i - 1, j);
                add_tang_diff_side(
                    &mut res,
                    &mut trips,
                    need_jac,
                    mu,
                    use_quad_wall,
                    prob.east_bc[j - 1],
                    prob.east_bc[j],
                    v_c,
                    w[v_w_idx],
                    row,
                    v_w_idx,
                    row,
                    dx,
                    nx,
                );
            }
            if i > 0 {
                let v_w_idx = lay.vid(i - 1, j);
                res[row] += cx * (v_c - w[v_w_idx]);
                push_j(need_jac, &mut trips, row, row, cx);
                push_j(need_jac, &mut trips, row, v_w_idx, -cx);
            } else {
                let v_e_idx = lay.vid(i + 1, j);
                add_tang_diff_side(
                    &mut res,
                    &mut trips,
                    need_jac,
                    mu,
                    use_quad_wall,
                    prob.west_bc[j - 1],
                    prob.west_bc[j],
                    v_c,
                    w[v_e_idx],
                    row,
                    v_e_idx,
                    row,
                    dx,
                    nx,
                );
            }

            if rho_f > 0.0 {
                let v_n = w[v_n_idx];
                let vn_avg = 0.5 * (v_c + v_n);
                let (sn, dsn) = smooth_abs_and_deriv(vn_avg, eps_u);
                let vnp = 0.5 * (vn_avg + sn);
                let vnm = 0.5 * (vn_avg - sn);
                let dvnp = 0.5 * (1.0 + dsn);
                let dvnm = 0.5 * (1.0 - dsn);
                let fn_v = rho_f * (vnp * v_c + vnm * v_n);
                let dfn_dc = rho_f * (vnp + 0.5 * (dvnp * v_c + dvnm * v_n));
                let dfn_dn = rho_f * (vnm + 0.5 * (dvnp * v_c + dvnm * v_n));

                let v_s = w[v_s_idx];
                let vs_avg = 0.5 * (v_s + v_c);
                let (ss, dss) = smooth_abs_and_deriv(vs_avg, eps_u);
                let vsp = 0.5 * (vs_avg + ss);
                let vsm = 0.5 * (vs_avg - ss);
                let dvsp = 0.5 * (1.0 + dss);
                let dvsm = 0.5 * (1.0 - dss);
                let fs_v = rho_f * (vsp * v_s + vsm * v_c);
                let dfs_ds = rho_f * (vsp + 0.5 * (dvsp * v_s + dvsm * v_c));
                let dfs_dc = rho_f * (vsm + 0.5 * (dvsp * v_s + dvsm * v_c));

                res[row] += inv_dy * (fn_v - fs_v);
                push_j(need_jac, &mut trips, row, row, inv_dy * (dfn_dc - dfs_dc));
                push_j(need_jac, &mut trips, row, v_n_idx, inv_dy * dfn_dn);
                push_j(need_jac, &mut trips, row, v_s_idx, -inv_dy * dfs_ds);

                let ub_e_idx = lay.uid(i + 1, j - 1);
                let ut_e_idx = lay.uid(i + 1, j);
                let ue_avg = 0.5 * (w[ub_e_idx] + w[ut_e_idx]);
                if i < nx - 1 {
                    let v_e_idx = lay.vid(i + 1, j);
                    let v_e = w[v_e_idx];
                    let (se, dse) = smooth_abs_and_deriv(ue_avg, eps_u);
                    let uep = 0.5 * (ue_avg + se);
                    let uem = 0.5 * (ue_avg - se);
                    let duep = 0.5 * (1.0 + dse);
                    let duem = 0.5 * (1.0 - dse);
                    let fe = rho_f * (uep * v_c + uem * v_e);
                    res[row] += inv_dx * fe;
                    push_j(need_jac, &mut trips, row, row, inv_dx * rho_f * uep);
                    push_j(need_jac, &mut trips, row, v_e_idx, inv_dx * rho_f * uem);
                    let dfe_du = rho_f * 0.5 * (duep * v_c + duem * v_e);
                    push_j(need_jac, &mut trips, row, ub_e_idx, inv_dx * dfe_du);
                    push_j(need_jac, &mut trips, row, ut_e_idx, inv_dx * dfe_du);
                } else {
                    for bc_s in [prob.east_bc[j - 1], prob.east_bc[j]] {
                        match bc_s {
                            FlowBoundaryBc::Outlet { .. } => {
                                let (u_eff, du_eff) = ddn_outlet_vel_and_deriv(ue_avg, 1.0, eps_u);
                                let fe = 0.5 * rho_f * u_eff * v_c;
                                res[row] += inv_dx * fe;
                                push_j(need_jac, &mut trips, row, row, inv_dx * 0.5 * rho_f * u_eff);
                                let dfe_du = inv_dx * 0.25 * rho_f * du_eff * v_c;
                                push_j(need_jac, &mut trips, row, ub_e_idx, dfe_du);
                                push_j(need_jac, &mut trips, row, ut_e_idx, dfe_du);
                            }
                            FlowBoundaryBc::Symmetry => {
                                let fe = 0.5 * rho_f * ue_avg * v_c;
                                res[row] += inv_dx * fe;
                                push_j(need_jac, &mut trips, row, row, inv_dx * 0.5 * rho_f * ue_avg);
                                push_j(need_jac, &mut trips, row, ub_e_idx, inv_dx * 0.25 * rho_f * v_c);
                                push_j(need_jac, &mut trips, row, ut_e_idx, inv_dx * 0.25 * rho_f * v_c);
                            }
                            FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                                let v_b = match bc_s {
                                    FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                    _ => 0.0,
                                };
                                let fe = 0.5 * rho_f * ue_avg * v_b;
                                res[row] += inv_dx * fe;
                                push_j(need_jac, &mut trips, row, ub_e_idx, inv_dx * 0.25 * rho_f * v_b);
                                push_j(need_jac, &mut trips, row, ut_e_idx, inv_dx * 0.25 * rho_f * v_b);
                            }
                        }
                    }
                }

                let ub_w_idx = lay.uid(i, j - 1);
                let ut_w_idx = lay.uid(i, j);
                let uw_avg = 0.5 * (w[ub_w_idx] + w[ut_w_idx]);
                if i > 0 {
                    let v_w_idx = lay.vid(i - 1, j);
                    let v_w = w[v_w_idx];
                    let (sw, dsw) = smooth_abs_and_deriv(uw_avg, eps_u);
                    let uwp = 0.5 * (uw_avg + sw);
                    let uwm = 0.5 * (uw_avg - sw);
                    let duwp = 0.5 * (1.0 + dsw);
                    let duwm = 0.5 * (1.0 - dsw);
                    let fw = rho_f * (uwp * v_w + uwm * v_c);
                    res[row] -= inv_dx * fw;
                    push_j(need_jac, &mut trips, row, row, -inv_dx * rho_f * uwm);
                    push_j(need_jac, &mut trips, row, v_w_idx, -inv_dx * rho_f * uwp);
                    let dfw_du = rho_f * 0.5 * (duwp * v_w + duwm * v_c);
                    push_j(need_jac, &mut trips, row, ub_w_idx, -inv_dx * dfw_du);
                    push_j(need_jac, &mut trips, row, ut_w_idx, -inv_dx * dfw_du);
                } else {
                    for bc_s in [prob.west_bc[j - 1], prob.west_bc[j]] {
                        match bc_s {
                            FlowBoundaryBc::Outlet { .. } => {
                                let (u_eff, du_eff) = ddn_outlet_vel_and_deriv(uw_avg, -1.0, eps_u);
                                let fw = 0.5 * rho_f * u_eff * v_c;
                                res[row] -= inv_dx * fw;
                                push_j(need_jac, &mut trips, row, row, -inv_dx * 0.5 * rho_f * u_eff);
                                let dfw_du = -inv_dx * 0.25 * rho_f * du_eff * v_c;
                                push_j(need_jac, &mut trips, row, ub_w_idx, dfw_du);
                                push_j(need_jac, &mut trips, row, ut_w_idx, dfw_du);
                            }
                            FlowBoundaryBc::Symmetry => {
                                let fw = 0.5 * rho_f * uw_avg * v_c;
                                res[row] -= inv_dx * fw;
                                push_j(need_jac, &mut trips, row, row, -inv_dx * 0.5 * rho_f * uw_avg);
                                push_j(need_jac, &mut trips, row, ub_w_idx, -inv_dx * 0.25 * rho_f * v_c);
                                push_j(need_jac, &mut trips, row, ut_w_idx, -inv_dx * 0.25 * rho_f * v_c);
                            }
                            FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                                let v_b = match bc_s {
                                    FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                    _ => 0.0,
                                };
                                let fw = 0.5 * rho_f * uw_avg * v_b;
                                res[row] -= inv_dx * fw;
                                push_j(need_jac, &mut trips, row, ub_w_idx, -inv_dx * 0.25 * rho_f * v_b);
                                push_j(need_jac, &mut trips, row, ut_w_idx, -inv_dx * 0.25 * rho_f * v_b);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Continuity equations (-div u = 0)
    for i in 0..nx {
        for j in 0..ny {
            let row = lay.pid(i, j);
            if pin_pressure && i == 0 && j == 0 {
                res[row] = inv_dx * w[row];
                push_j(need_jac, &mut trips, row, row, inv_dx);
                continue;
            }
            let ue = lay.uid(i + 1, j);
            let uw = lay.uid(i, j);
            let vn = lay.vid(i, j + 1);
            let vs = lay.vid(i, j);
            res[row] = -(w[ue] - w[uw]) * inv_dx - (w[vn] - w[vs]) * inv_dy;
            push_j(need_jac, &mut trips, row, ue, -inv_dx);
            push_j(need_jac, &mut trips, row, uw, inv_dx);
            push_j(need_jac, &mut trips, row, vn, -inv_dy);
            push_j(need_jac, &mut trips, row, vs, inv_dy);
        }
    }

    (res, trips)
}

fn run_newton_at(
    prob: &FluidChtProblem,
    lay: &MacLayout,
    au: &[f64],
    av: &[f64],
    w_init: &[f64],
    conv_scale: f64,
    tol: f64,
    max_iter: usize,
    max_ls: usize,
    r_base: f64,
    need_final_lu: bool,
    sym_ns: &mut LuCache<f64>,
    total_iters: &mut usize,
) -> Result<(Vec<f64>, Option<Lu<usize, f64>>, f64, bool, usize), String> {
    let mut wk = w_init.to_vec();
    let (rk0, _) = eval_flow_residual_and_jac(prob, lay, &wk, au, av, conv_scale, false);
    let mut nr = l2_norm(&rk0);
    let r_ref = nr.max(r_base);
    if r_ref == 0.0 {
        let lu_opt = if need_final_lu {
            let (_, jk) = eval_flow_residual_and_jac(prob, lay, &wk, au, av, conv_scale, true);
            Some(sym_ns.factor_triplets(lay.nw, 0, &jk)?)
        } else {
            None
        };
        return Ok((wk, lu_opt, nr, true, 0));
    }
    let abs_cap = if tol <= 1e-10 { 1e-10_f64.max(1e-14 * r_ref) } else { f64::INFINITY };
    let target = (tol * r_ref).min(abs_cap);
    let mut iters_used = 0usize;
    for _ in 0..max_iter {
        if nr <= target || nr <= 1e-14 * r_ref {
            let lu_opt = if need_final_lu {
                let (_, jk) = eval_flow_residual_and_jac(prob, lay, &wk, au, av, conv_scale, true);
                Some(sym_ns.factor_triplets(lay.nw, 0, &jk)?)
            } else {
                None
            };
            return Ok((wk, lu_opt, nr, true, iters_used));
        }
        let (rk_j, jk) = eval_flow_residual_and_jac(prob, lay, &wk, au, av, conv_scale, true);
        let lu_k = sym_ns.factor_triplets(lay.nw, 0, &jk)?;
        let dw = lu_solve_col(&lu_k, &rk_j, false, LU_ERR_MSG)?;
        *total_iters += 1;
        iters_used += 1;

        let mut step = 1.0_f64;
        let mut accepted = false;
        let mut w_cand = vec![0.0; lay.nw];
        for _ls in 0..max_ls.max(1) {
            for k in 0..lay.nw {
                w_cand[k] = wk[k] - step * dw[k];
            }
            let (rc, _) = eval_flow_residual_and_jac(prob, lay, &w_cand, au, av, conv_scale, false);
            let nrc = l2_norm(&rc);
            if nrc.is_finite() && nrc < (1.0 - 1e-4 * step) * nr {
                wk.copy_from_slice(&w_cand);
                nr = nrc;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            let ok_stall = if (conv_scale - 1.0).abs() < 1e-12 {
                nr <= (tol * 10.0).max(1e-9) * r_ref
            } else {
                nr <= 1e-7 * r_ref
            };
            let lu_opt = if need_final_lu && ok_stall {
                let (_, jk) = eval_flow_residual_and_jac(prob, lay, &wk, au, av, conv_scale, true);
                Some(sym_ns.factor_triplets(lay.nw, 0, &jk)?)
            } else {
                None
            };
            return Ok((wk, lu_opt, nr, ok_stall, iters_used));
        }
    }
    let ok_fin =
        if (conv_scale - 1.0).abs() < 1e-12 { nr <= target || nr <= 1e-10 * r_ref } else { nr <= 1e-7 * r_ref };
    let lu_opt = if need_final_lu && ok_fin {
        let (_, jk) = eval_flow_residual_and_jac(prob, lay, &wk, au, av, conv_scale, true);
        Some(sym_ns.factor_triplets(lay.nw, 0, &jk)?)
    } else {
        None
    };
    Ok((wk, lu_opt, nr, ok_fin, iters_used))
}

pub(super) fn solve_primal_flow(
    prob: &FluidChtProblem,
    lay: &MacLayout,
    au: &[f64],
    av: &[f64],
    need_flow_lu: bool,
    cache: &mut FluidChtSolverCache,
) -> Result<(Vec<f64>, Option<Lu<usize, f64>>, usize, f64), String> {
    let zeros = vec![0.0; lay.nw];

    if !prob.include_convection || prob.rho_fluid_kg_m3 <= 0.0 {
        let mut w = zeros;
        let (r0, j0) = eval_flow_residual_and_jac(prob, lay, &w, au, av, 0.0, true);
        let lu0 = cache.sym_stokes.factor_triplets(lay.nw, 0, &j0)?;
        let dw0 = lu_solve_col(&lu0, &r0, false, LU_ERR_MSG)?;
        for k in 0..lay.nw {
            w[k] -= dw0[k];
        }
        let (r_fin, _) = eval_flow_residual_and_jac(prob, lay, &w, au, av, 0.0, false);
        cache.warm_w = Some(w.clone());
        return Ok((w, need_flow_lu.then_some(lu0), 1, l2_norm(&r_fin)));
    }

    let (r_zero, _) = eval_flow_residual_and_jac(prob, lay, &zeros, au, av, 0.0, false);
    let r_base = l2_norm(&r_zero);
    let tol = prob.solver_opts.newton_tol.max(1e-13);
    let max_iter = prob.solver_opts.newton_max_iter.max(5);
    let mut total_iters = 0usize;

    // Try warm-start first before assembling/factoring Stokes.
    if let Some(warm_w) = cache.warm_w.clone()
        && warm_w.len() == lay.nw
    {
        if let Ok((w_ok, lu_ok, nr, true, _)) = run_newton_at(
            prob,
            lay,
            au,
            av,
            &warm_w,
            1.0,
            tol,
            max_iter,
            8,
            r_base,
            need_flow_lu,
            &mut cache.sym_ns,
            &mut total_iters,
        ) {
            cache.warm_w = Some(w_ok.clone());
            return Ok((w_ok, lu_ok, total_iters, nr));
        }
    }

    let mut w = zeros;
    let (r0, j0) = eval_flow_residual_and_jac(prob, lay, &w, au, av, 0.0, true);
    let lu0 = cache.sym_stokes.factor_triplets(lay.nw, 0, &j0)?;
    let dw0 = lu_solve_col(&lu0, &r0, false, LU_ERR_MSG)?;
    for k in 0..lay.nw {
        w[k] -= dw0[k];
    }
    total_iters += 1;

    let (w_st, lu_st, nr_st, ok_st, _) = run_newton_at(
        prob,
        lay,
        au,
        av,
        &w,
        1.0,
        tol,
        max_iter,
        8,
        r_base,
        need_flow_lu,
        &mut cache.sym_ns,
        &mut total_iters,
    )?;
    if ok_st {
        cache.warm_w = Some(w_st.clone());
        return Ok((w_st, lu_st, total_iters, nr_st));
    }

    // Adaptive continuation step-halving from Stokes solution (rollback to w_prev on failure).
    let mut w_prev = w;
    let mut cs_cur = 0.0_f64;
    let mut step = 0.25_f64;
    let min_step = 1e-3_f64;
    while cs_cur < 1.0 - 1e-12 {
        let cs_next = (cs_cur + step).min(1.0);
        let is_final_stage = (cs_next - 1.0).abs() < 1e-12;
        // Use compact backtracking [1, 0.5, 0.25, 0.125, 0.0625] for continuation steps,
        // expanding line-search depth only when already at min_step.
        let max_ls = if step > 1.5 * min_step { 5 } else { 14 };
        let (wn, lun, nr, ok, iters_used) = run_newton_at(
            prob,
            lay,
            au,
            av,
            &w_prev,
            cs_next,
            tol,
            max_iter,
            max_ls,
            r_base,
            need_flow_lu && is_final_stage,
            &mut cache.sym_ns,
            &mut total_iters,
        )?;
        if ok {
            w_prev = wn;
            cs_cur = cs_next;
            if is_final_stage {
                cache.warm_w = Some(w_prev.clone());
                return Ok((w_prev, lun, total_iters, nr));
            }
            if iters_used <= 6 && step < 0.25 {
                step = (step * 2.0).min(0.5);
            }
        } else {
            step *= 0.5;
            if step < min_step {
                return Err(format!(
                    "Navier-Stokes Newton continuation failed at conv_scale={cs_next:.4} (res={nr:.3e})"
                ));
            }
        }
    }
    unreachable!()
}

// =================================================================================================
// Energy Equation Assembly & Primal Solve
// =================================================================================================

pub(super) struct EnergyAssembly {
    pub(super) t_cell: Vec<f64>,
    pub(super) theta_t: Vec<f64>,
    pub(super) lu_t: Option<Lu<usize, f64>>,
    pub(super) kc: Vec<f64>,
    pub(super) dkc: Vec<f64>,
    pub(super) dq_vol: Vec<f64>,
    pub(super) energy_imbalance_rel: f64,
}

#[inline]
pub(super) fn objective_depends_on_temp(obj: FluidChtObjective) -> bool {
    match obj {
        FluidChtObjective::PowerDissipation | FluidChtObjective::PressureDrop | FluidChtObjective::OutletUniformity => {
            false
        }
        FluidChtObjective::WeightedPareto { w_tks, .. } => w_tks != 0.0,
        FluidChtObjective::MeanHeatedTemp | FluidChtObjective::KsPeakTemp | FluidChtObjective::ThermalCompliance => {
            true
        }
    }
}

pub(super) fn is_problem_isothermal(prob: &FluidChtProblem) -> bool {
    let t_ref = prob.t_inlet_ref_k;
    let no_sources = prob.q_base_w_m2.iter().all(|&q| q == 0.0)
        && prob.q_solid_w_m3.iter().all(|&q| q == 0.0)
        && prob.q_fluid_w_m3.iter().all(|&q| q == 0.0);
    if !no_sources {
        return false;
    }
    prob.west_tbc.iter().chain(&prob.east_tbc).chain(&prob.south_tbc).chain(&prob.north_tbc).all(|&tbc| match tbc {
        ThermalBoundaryBc::Adiabatic => true,
        ThermalBoundaryBc::FixedTemp { temp_k } => temp_k == t_ref,
        ThermalBoundaryBc::HeatFlux { q_in_w_m2 } => q_in_w_m2 == 0.0,
        ThermalBoundaryBc::Robin { h_w_m2k, t_amb_k } => h_w_m2k <= 0.0 || t_amb_k == t_ref,
    })
}

pub(super) fn solve_primal_energy(
    prob: &FluidChtProblem,
    lay: &MacLayout,
    w: &[f64],
    rho_bar: &[f64],
    cache: &mut FluidChtSolverCache,
) -> Result<EnergyAssembly, String> {
    let nx = lay.nx;
    let ny = lay.ny;
    let nc = lay.nc;
    let dx = prob.dx();
    let dy = prob.dy();
    let tz = prob.depth_m;
    let ax = dy * tz;
    let ay = dx * tz;
    let vcell = dx * dy * tz;
    let rcp = if prob.include_convection { prob.rho_fluid_kg_m3 * prob.cp_j_kgk } else { 0.0 };
    let eps_u = prob.solver_opts.smooth_upwind_eps * prob.u_scale_ref();
    let t_shift = prob.t_inlet_ref_k;

    let mut kc = Vec::with_capacity(nc);
    let mut dkc = Vec::with_capacity(nc);
    for &r in rho_bar {
        let (k, dk) = prob.k_law.eval(r, prob.k_solid_w_mk, prob.k_fluid_w_mk);
        kc.push(k);
        dkc.push(dk);
    }

    let mut diag = vec![0.0; nc];
    let mut rhs = vec![0.0; nc];
    let mut dq_vol = Vec::with_capacity(nc);
    let mut q_gen_total = 0.0;
    for c in 0..nc {
        let r = rho_bar[c];
        let qv = prob.q_solid_w_m3[c] + (prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]) * r;
        dq_vol.push(prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]);
        let q_c = qv * vcell + prob.q_base_w_m2[c] * (dx * dy);
        rhs[c] += q_c;
        q_gen_total += q_c;
    }

    let mut trips = Vec::with_capacity(nc * 5);

    // Interior x-faces
    for i in 1..nx {
        for j in 0..ny {
            let cl = lay.cid(i - 1, j);
            let cr = lay.cid(i, j);
            let u = w[lay.uid(i, j)];
            let c_adv = rcp * ax * u;
            let eps_c = rcp * ax * eps_u;
            let (sc, _) = smooth_abs_and_deriv(c_adv, eps_c);
            let cp = 0.5 * (c_adv + sc);
            let cm = 0.5 * (c_adv - sc);
            let kf = 2.0 * kc[cl] * kc[cr] / (kc[cl] + kc[cr]).max(1e-30);
            let g = kf * ax / dx;

            diag[cl] += cp + g;
            trips.push(Triplet::new(cl, cr, cm - g));
            diag[cr] += -cm + g;
            trips.push(Triplet::new(cr, cl, -cp - g));
        }
    }

    // Interior y-faces
    for i in 0..nx {
        for j in 1..ny {
            let cb = lay.cid(i, j - 1);
            let ct = lay.cid(i, j);
            let v = w[lay.vid(i, j)];
            let c_adv = rcp * ay * v;
            let eps_c = rcp * ay * eps_u;
            let (sc, _) = smooth_abs_and_deriv(c_adv, eps_c);
            let cp = 0.5 * (c_adv + sc);
            let cm = 0.5 * (c_adv - sc);
            let kf = 2.0 * kc[cb] * kc[ct] / (kc[cb] + kc[ct]).max(1e-30);
            let g = kf * ay / dy;

            diag[cb] += cp + g;
            trips.push(Triplet::new(cb, ct, cm - g));
            diag[ct] += -cm + g;
            trips.push(Triplet::new(ct, cb, -cp - g));
        }
    }

    // Boundary thermal faces (using shifted temperature theta_T = T - t_shift)
    let mut add_bface = |c: usize, tbc: ThermalBoundaryBc, vel_out: f64, area_f: f64, dn: f64| {
        let c_adv = rcp * area_f * vel_out;
        let eps_c = rcp * area_f * eps_u;
        let (sc, _) = smooth_abs_and_deriv(c_adv, eps_c);
        let cp = 0.5 * (c_adv + sc);
        let cm = 0.5 * (c_adv - sc);
        match tbc {
            ThermalBoundaryBc::FixedTemp { temp_k } => {
                let dtheta = temp_k - t_shift;
                let gb = 2.0 * kc[c] * area_f / dn;
                diag[c] += cp + gb;
                rhs[c] += -cm * dtheta + gb * dtheta;
            }
            ThermalBoundaryBc::Adiabatic => {
                diag[c] += cp;
                // Backflow temperature assumed at t_inlet_ref_k (dtheta = 0.0)
            }
            ThermalBoundaryBc::HeatFlux { q_in_w_m2 } => {
                diag[c] += cp;
                rhs[c] += q_in_w_m2 * area_f;
            }
            ThermalBoundaryBc::Robin { h_w_m2k, t_amb_k } => {
                let gw = 2.0 * kc[c] / dn;
                let u_eff = if h_w_m2k <= 0.0 { 0.0 } else { (h_w_m2k * gw) / (h_w_m2k + gw).max(1e-30) };
                diag[c] += cp + u_eff * area_f;
                rhs[c] += u_eff * area_f * (t_amb_k - t_shift);
            }
        }
    };

    for j in 0..ny {
        add_bface(lay.cid(0, j), prob.west_tbc[j], -w[lay.uid(0, j)], ax, dx);
        add_bface(lay.cid(nx - 1, j), prob.east_tbc[j], w[lay.uid(nx, j)], ax, dx);
    }
    for i in 0..nx {
        add_bface(lay.cid(i, 0), prob.south_tbc[i], -w[lay.vid(i, 0)], ay, dy);
        add_bface(lay.cid(i, ny - 1), prob.north_tbc[i], w[lay.vid(i, ny)], ay, dy);
    }

    // Add tiny diagonal floor only if the thermal system is completely isolated (pure Neumann/adiabatic)
    let has_thermal_anchor = prob
        .west_tbc
        .iter()
        .chain(&prob.east_tbc)
        .chain(&prob.south_tbc)
        .chain(&prob.north_tbc)
        .any(|tbc| matches!(tbc, ThermalBoundaryBc::FixedTemp { .. } | ThermalBoundaryBc::Robin { .. }))
        || (rcp > 0.0 && prob.has_outlet());

    if !has_thermal_anchor {
        diag[0] += 1e-9;
    }

    for c in 0..nc {
        trips.push(Triplet::new(c, c, diag[c]));
    }

    let lu_t = cache.sym_temp.factor_triplets(nc, 0, &trips)?;
    let theta_t = lu_solve_col(&lu_t, &rhs, false, LU_ERR_MSG)?;
    let t_cell: Vec<f64> = theta_t.iter().map(|&d| d + t_shift).collect();

    // First-law energy conservation audit
    let mut net_out_e = 0.0;
    let mut flux_in_b = 0.0;
    let mut audit_bface = |c: usize, tbc: ThermalBoundaryBc, vel_out: f64, area_f: f64, dn: f64| {
        let c_adv = rcp * area_f * vel_out;
        let eps_c = rcp * area_f * eps_u;
        let (sc, _) = smooth_abs_and_deriv(c_adv, eps_c);
        let cp = 0.5 * (c_adv + sc);
        let cm = 0.5 * (c_adv - sc);
        let tc = theta_t[c];
        match tbc {
            ThermalBoundaryBc::FixedTemp { temp_k } => {
                let dth = temp_k - t_shift;
                let gb = 2.0 * kc[c] * area_f / dn;
                net_out_e += cp * tc + cm * dth + gb * (tc - dth);
            }
            ThermalBoundaryBc::Adiabatic => {
                net_out_e += cp * tc;
            }
            ThermalBoundaryBc::HeatFlux { q_in_w_m2 } => {
                net_out_e += cp * tc;
                flux_in_b += q_in_w_m2 * area_f;
            }
            ThermalBoundaryBc::Robin { h_w_m2k, t_amb_k } => {
                let gw = 2.0 * kc[c] / dn;
                let u_eff = if h_w_m2k <= 0.0 { 0.0 } else { (h_w_m2k * gw) / (h_w_m2k + gw).max(1e-30) };
                net_out_e += cp * tc + u_eff * area_f * (tc - (t_amb_k - t_shift));
            }
        }
    };
    for j in 0..ny {
        audit_bface(lay.cid(0, j), prob.west_tbc[j], -w[lay.uid(0, j)], ax, dx);
        audit_bface(lay.cid(nx - 1, j), prob.east_tbc[j], w[lay.uid(nx, j)], ax, dx);
    }
    for i in 0..nx {
        audit_bface(lay.cid(i, 0), prob.south_tbc[i], -w[lay.vid(i, 0)], ay, dy);
        audit_bface(lay.cid(i, ny - 1), prob.north_tbc[i], w[lay.vid(i, ny)], ay, dy);
    }
    let q_total_in = q_gen_total + flux_in_b;
    let energy_scale = q_total_in.abs().max(net_out_e.abs()).max(1e-12);
    let energy_imbalance_rel = (net_out_e - q_total_in).abs() / energy_scale;

    Ok(EnergyAssembly { t_cell, theta_t, lu_t: Some(lu_t), kc, dkc, dq_vol, energy_imbalance_rel })
}
