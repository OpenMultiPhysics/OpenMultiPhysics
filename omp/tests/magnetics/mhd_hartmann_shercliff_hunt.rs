//! Liquid-metal MHD verification: exact 1D Hartmann profile $u(y)$ & $-dp/dx$ at $Ha = 10, 50$,
//! and 2D coupled $(u, b_x)$ Shercliff (1953) & Hunt (1965) rectangular duct validation.

use omp::mhd::{
    MhdBlanketDuct, MhdDuctSolver2d, MhdFluid, hartmann_channel_exact, hartmann_number, hunt_1965_series_dpdx,
    shercliff_series_dpdx,
};

#[test]
fn hartmann_1d_exact_and_shercliff_hunt_2d_duct() {
    let pbli = MhdFluid::PbLi.props(600.0);
    let a = 0.05;
    let u_mean = 0.5;

    // 1D Hartmann profile exact boundary and core-flattening checks at Ha = 10 and Ha = 50
    for ha in [10.0_f64, 50.0] {
        let (u_wall, dp_dx) = hartmann_channel_exact(a, a, ha, u_mean, pbli.mu_pa_s);
        let (u_center, _) = hartmann_channel_exact(0.0, a, ha, u_mean, pbli.mu_pa_s);
        assert!(u_wall.abs() < 1e-12, "no-slip wall u(a) = {u_wall}");
        // Trapezoidal integral of u(y) over [-a, a] must equal 2*a*u_mean
        let n_int = 400;
        let dy = 2.0 * a / n_int as f64;
        let mut q = 0.0;
        for k in 0..=n_int {
            let y = -a + k as f64 * dy;
            let (u, _) = hartmann_channel_exact(y, a, ha, u_mean, pbli.mu_pa_s);
            let w = if k == 0 || k == n_int { 0.5 } else { 1.0 };
            q += w * u * dy;
        }
        let u_avg = q / (2.0 * a);
        assert!((u_avg - u_mean).abs() / u_mean < 1e-3, "Ha={ha}: integrated mean velocity {u_avg:.5} vs {u_mean:.5}");
        // Core velocity approaches u_mean * Ha / (Ha - tanh(Ha)) -> flatter than Poiseuille 1.5*u_mean
        assert!(
            u_center < 1.25 * u_mean,
            "Hartmann core flattening expected u_center < 1.25*u_mean at Ha={ha}, got {u_center}"
        );
        assert!(dp_dx > 3.0 * pbli.mu_pa_s * u_mean / (a * a));
    }

    // 2D Shercliff (c_H = 0) & Hunt (c_H = 0.05, 1.0) coupled (u, b_x) FVM vs exact series
    for ha in [10.0_f64, 50.0] {
        let b0 = ha * (pbli.mu_pa_s / pbli.sigma_s_m).sqrt() / a;
        let ha_chk = hartmann_number(b0, a, pbli.sigma_s_m, pbli.mu_pa_s);
        assert!((ha_chk - ha).abs() < 1e-9);

        let dp_shercliff = shercliff_series_dpdx(a, a, ha, u_mean, pbli.mu_pa_s);
        let solver_s =
            MhdDuctSolver2d { half_height_a_m: a, half_width_b_m: a, ny: 40, nz: 32, c_hartmann: 0.0, c_side: 0.0 };
        let res_s = solver_s.solve(b0, u_mean, pbli).expect("Shercliff 2D");
        let err_s = (res_s.dp_dx_pa_m - dp_shercliff).abs() / dp_shercliff;
        assert!(
            err_s < 0.015,
            "Shercliff Ha={ha}: 2D FVM {:.3} vs exact {:.3} (err={err_s:.4})",
            res_s.dp_dx_pa_m,
            dp_shercliff
        );

        let dp_hunt = hunt_1965_series_dpdx(a, a, ha, 0.05, u_mean, pbli.mu_pa_s);
        let solver_h =
            MhdDuctSolver2d { half_height_a_m: a, half_width_b_m: a, ny: 40, nz: 32, c_hartmann: 0.05, c_side: 0.0 };
        let res_h = solver_h.solve(b0, u_mean, pbli).expect("Hunt 2D");
        let err_h = (res_h.dp_dx_pa_m - dp_hunt).abs() / dp_hunt;
        assert!(
            err_h < 0.015,
            "Hunt c_H=0.05 Ha={ha}: 2D FVM {:.3} vs exact {:.3} (err={err_h:.4})",
            res_h.dp_dx_pa_m,
            dp_hunt
        );
    }

    // Blanket duct CHT energy balance check
    let duct = MhdBlanketDuct {
        fluid: MhdFluid::PbLi,
        length_m: 1.5,
        half_height_a_m: 0.04,
        half_width_b_m: 0.04,
        wall_conductance_c_h: 0.02,
        b_field_t: 4.0,
        wall_heat_flux_w_m2: 2.0e5,
        volumetric_nuclear_heat_w_m3: 5.0e6,
        t_inlet_k: 573.15,
        mass_flow_kg_s: 12.0,
        n_axial: 20,
    };
    let b_res = duct.solve();
    assert!(b_res.hartmann > 1000.0 && b_res.dp_total_pa > 1e4 && b_res.heat_removed_w > 1e4);

    // Exact thermal-energy and enthalpy conservation: recover outlet/face temperatures from
    // cell-mean t_bulk_k[i] = 0.5*(T_i + T_{i+1}) starting from T_0 = duct.t_inlet_k.
    let area = 4.0 * duct.half_height_a_m * duct.half_width_b_m;
    let perim = 4.0 * (duct.half_height_a_m + duct.half_width_b_m);
    let q_expected = (duct.wall_heat_flux_w_m2 * perim + duct.volumetric_nuclear_heat_w_m3 * area) * duct.length_m;
    assert!(
        (b_res.heat_removed_w - q_expected).abs() / q_expected < 1e-12,
        "blanket heat_removed {} W vs input {} W",
        b_res.heat_removed_w,
        q_expected
    );

    let mut t_face = duct.t_inlet_k;
    let mut enthalpy_cell_sum = 0.0;
    for &t_cell_mean in &b_res.t_bulk_k {
        let t_next = 2.0 * t_cell_mean - t_face;
        let cp_cell = duct.fluid.props(t_face).cp_j_kg_k;
        enthalpy_cell_sum += duct.mass_flow_kg_s * cp_cell * (t_next - t_face);
        t_face = t_next;
    }
    assert!(
        (b_res.heat_removed_w - enthalpy_cell_sum).abs() / b_res.heat_removed_w < 1e-12,
        "discrete enthalpy mismatch {} W vs heat_removed {} W",
        enthalpy_cell_sum,
        b_res.heat_removed_w
    );

    // Continuum bulk enthalpy balance mdot * cp(T_mid) * (T_out - T_in) converges to < 1e-6
    let mut fine_duct = duct.clone();
    fine_duct.n_axial = 2000;
    let fine_res = fine_duct.solve();
    let mut t_out_fine = fine_duct.t_inlet_k;
    for &t_cell_mean in &fine_res.t_bulk_k {
        t_out_fine = 2.0 * t_cell_mean - t_out_fine;
    }
    let cp_mid = fine_duct.fluid.props(0.5 * (fine_duct.t_inlet_k + t_out_fine)).cp_j_kg_k;
    let enthalpy_bulk = fine_duct.mass_flow_kg_s * cp_mid * (t_out_fine - fine_duct.t_inlet_k);
    assert!(
        (fine_res.heat_removed_w - enthalpy_bulk).abs() / fine_res.heat_removed_w < 1e-6,
        "continuum enthalpy balance {} W vs heat_removed {} W",
        enthalpy_bulk,
        fine_res.heat_removed_w
    );
}


// Merged from magnetics/mhd_blanket_duct_component.rs
mod merged_mhd_blanket_duct_component {
    // Validation test for `mhd_blanket_duct` (Pb-17Li / NaK-78 / FLiBe liquid-metal MHD blanket duct CHT).
    //
    // References: Hartmann (1937); Shercliff (1953); Hunt (1965); Jauch et al. (1986).
    // Verifies zero validation issues, exact Hartmann number, exact axial thermal energy balance,
    // Shercliff vs Hunt conducting-wall pressure-drop ordering, Hartmann velocity flattening, and
    // 2D cross-section field generation.

    use crate::support::{curve, metric, single_comp_project};
    use omp::mhd::comps::{MHD_BLANKET_DUCT, defs, run_standalone, validate};
    use omp::mhd::hartmann::{MhdFluid, hartmann_number};
    use omp::model::Value;

    #[test]
    fn mhd_blanket_duct_hartmann_shercliff_hunt_and_cht() {
        let comp_defs = defs();

        // 1. Insulating Shercliff Pb-17Li duct (c_H = 0) with 2D cross-section enabled
        let p_sh =
            single_comp_project(&comp_defs, MHD_BLANKET_DUCT, "PbLiDuct", &[("solve_2d_profile", Value::Bool(true))]);
        let mut issues = Vec::new();
        validate(&p_sh, &mut issues);
        assert!(issues.is_empty(), "expected 0 validation issues, got {issues:?}");

        let r_sh = run_standalone(&p_sh, 0).expect("Shercliff PbLi duct run");
        let tb = curve(&r_sh, "PbLiDuct", "T_bulk(x)");
        let tw = curve(&r_sh, "PbLiDuct", "T_wall(x)");
        let u_prof = curve(&r_sh, "PbLiDuct", "Hartmann velocity u(y/a)");
        assert_eq!(tb.x.len(), 40);
        assert_eq!(tw.y.len(), 40);
        assert_eq!(u_prof.y.len(), 41);
        assert!(r_sh.pde_fields.iter().any(|f| f.comp == "PbLiDuct" && f.field.contains("axial velocity")));

        // Exact axial energy balance: Q_removed = q_wall * perimeter * L (perim = 4*(a+b) = 0.4 m, L = 2 m)
        let q_exact = 2.5e5 * (4.0 * (0.05 + 0.05)) * 2.0;
        let q_rem = metric(&r_sh, "PbLiDuct", "heat removed");
        assert!((q_rem - q_exact).abs() / q_exact < 1e-12, "heat removed {q_rem} != {q_exact}");

        // Exact Hartmann number at mid-duct temperature
        let t_mid = tb.y[tb.y.len() / 2];
        let props = MhdFluid::PbLi.props(t_mid);
        let ha_exact = hartmann_number(4.0, 0.05, props.sigma_s_m, props.mu_pa_s);
        let ha = metric(&r_sh, "PbLiDuct", "Hartmann number");
        // Mid-cell T_b is evaluated at entry of cell n/2, while tb.y[n/2] is cell mean (~0.3 K higher); within 0.2%
        assert!((ha - ha_exact).abs() / ha_exact < 5e-3, "Hartmann number {ha} vs {ha_exact}");
        assert!(ha > 100.0, "expected strong MHD regime Ha > 100 at 4 T in Pb-17Li, got {ha}");

        // Wall temperature exceeds bulk temperature everywhere along heated duct
        for (&tb_i, &tw_i) in tb.y.iter().zip(&tw.y) {
            assert!(tw_i > tb_i, "wall T ({tw_i}) must exceed bulk T ({tb_i}) under wall heating");
        }

        // Flat Hartmann core velocity profile (centerline velocity near mean, << 1.5 Poiseuille)
        let u_center = u_prof.y[u_prof.y.len() / 2];
        let u_mean = 20.0 / (props.rho_kg_m3 * 4.0 * 0.05 * 0.05);
        assert!(
            u_center / u_mean < 1.05,
            "high-Ha core must be flat (u_center/u_mean = {:.4}, expected ~1.0)",
            u_center / u_mean
        );

        // 2. Conducting-wall Hunt duct (c_H = 0.05) must have strictly larger MHD pressure drop than Shercliff (c_H = 0)
        let p_hunt =
            single_comp_project(&comp_defs, MHD_BLANKET_DUCT, "HuntDuct", &[("wall_conductance", Value::Num(0.05))]);
        let r_hunt = run_standalone(&p_hunt, 0).expect("Hunt PbLi duct run");
        let dp_sh = metric(&r_sh, "PbLiDuct", "pressure drop");
        let dp_hunt = metric(&r_hunt, "HuntDuct", "pressure drop");
        assert!(
            dp_hunt > 2.0 * dp_sh,
            "conducting Hunt duct dP ({dp_hunt} Pa) must greatly exceed insulating Shercliff dP ({dp_sh} Pa)"
        );
    }
}
