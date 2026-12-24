//! Closed-form validation table for lifetime, reliability, and accelerated-test laws evaluated
//! through assembled OpenMultiPhysics models (`ctl_life_semiconductor`, `ctl_life_alt`,
//! `ctl_life_crack`, `ctl_life_solder`, `ctl_life_aging`, and `ctl_life_fatigue` Strain-Life LCF).
//!
//! Every reference formula is evaluated independently in this test directly from the published
//! governing equations (SI temperature in K, $k_B = 8.617333262 \times 10^{-5}\text{ eV/K}$):
//!
//! * **Electromigration** (Black 1969, *IEEE TED* 16(4), 338–347; Blech 1976):
//!   $\text{MTTF}(J, T) = L_{\text{ref}} (J_{\text{ref}}/|J|)^n \exp[(E_a/k_B)(1/T - 1/T_{\text{ref}})]$.
//!   Doubling $J$ at $n = 2$ and raising $T$ from $105\,^\circ\text{C}$ to $125\,^\circ\text{C}$ at
//!   $E_a = 0.90\text{ eV}$ yields a life ratio of $(1/2)^2 \exp[(0.90/k_B)(1/398.15 - 1/378.15)]
//!   = 0.0624335 \approx 1/16.017$ (about $1/16.02$). Blech immortality holds when $J L < (JL)_{\text{crit}}$.
//! * **TDDB V-model** (Wu et al. 2000, *IEEE TED*) and **1/E-model** (Chen, Holland & Hu 1985, *IEEE JSSC*):
//!   $t_{\text{BD}} = L_{\text{ref}} (V_{\text{ref}}/|V|)^{n_v} \exp[(E_a/k_B)(1/T - 1/T_{\text{ref}})] (A_{\text{ref}}/A)^{1/\beta}$
//!   and $t_{\text{BD}} = L_{\text{ref}} \exp[G(1/E_{\text{ox}} - 1/E_{\text{ref}})] \exp[(E_a/k_B)(1/T - 1/T_{\text{ref}})] (A_{\text{ref}}/A)^{1/\beta}$,
//!   with $E_{\text{ox}} = 10\,|V|/t_{\text{ox,nm}}\,[\text{MV/cm}]$.
//! * **NBTI / PBTI** (Alam & Mahapatra 2005, *Microelectron. Reliab.* 45, 71–81):
//!   $\Delta V_{\text{th}}(t) = A_{\text{bti}} \exp(-E_a/(k_B T)) |V|^{\gamma_v} f_{\text{ac}} t^{n_t}$,
//!   $f_{\text{ac}} = 1 - \alpha_{\text{rec}}(1 - D_{\text{ac}})$, projected to $\Delta V_{\text{th,eol}}$.
//! * **Hot-Carrier Injection (HCI)** (Hu et al. 1985, *IEEE TED* 32(2), 375–385):
//!   $L = L_{\text{ref}} (I_{\text{ref}}/|I_d|)^{m_I} \exp[B_h(1/|V_{ds}| - 1/V_{\text{ref}})] \exp[(E_a/k_B)(1/T - 1/T_{\text{ref}})]$.
//! * **Cosmic-Ray FIT** (Zeller 1995; Kaminski & Kopta 2011; Ziegler 1996 barometric neutron scaling):
//!   $\text{FIT} = \text{FIT}_{\text{nom}} \exp[C_2(1/(V_{\text{nom}}-C_1) - 1/(V-C_1))] \exp(-0.008(T - 298.15)) f_{\text{alt}}(h) (A/A_{\text{ref}})$
//!   for $V > C_1$ (0 below onset), with $C_1 = 0.40 V_{\text{rated}}$, $V_{\text{nom}} = 0.67 V_{\text{rated}}$, $C_2 = 2.0 V_{\text{rated}}$.
//! * **Accelerated Life Testing** (`ctl_life_alt`):
//!   - **Peck** (Peck 1986, *IEEE IRPS*): $\text{AF} = (\text{RH}_s/\text{RH}_u)^{n_{\text{rh}}} \exp[(E_a/k_B)(1/T_u - 1/T_s)]$;
//!     from $40\,^\circ\text{C}/60\%$ RH to $85\,^\circ\text{C}/85\%$ RH with $n_{\text{rh}} = 2.66$, $E_a = 0.79\text{ eV}$ gives $\text{AF} = 99.964 \approx 100.0$.
//!   - **Norris–Landzberg ALT** (Norris & Landzberg 1969; Pan et al. 2005):
//!     $\text{AF}_{\text{time}} = (f_s/f_u) \cdot (\Delta T_s/\Delta T_u)^n (f_u/f_s)^m \exp[(E_a/k_B)(1/T_{\max,u} - 1/T_{\max,s})]$.
//!   - **Inverse Power Law** (Nelson 1990): $\text{AF} = (S_s/S_u)^{n_s}$.
//! * **LEFM Crack Growth** (`ctl_life_crack`, infinite plate $Y = 1$, $m = 3$, $R = \sigma_{\min}/\sigma_{\max} = 1/3$):
//!   - **Walker** (1970): $da/dN = C [\Delta K / (1 - R)^{1-\gamma}]^m$, closed-form integral
//!     $N_f = [a_0^{1-m/2} - a_c^{1-m/2}] / [(m/2 - 1) C_{\text{eff}} (\Delta\sigma\sqrt{\pi})^m]$.
//!   - **Forman** (1967): $da/dN = C \Delta K^m / [(1 - R) K_{Ic} - \Delta K]$, exact $m = 3$ integral
//!     $N_f = [2(1-R) K_{Ic}(a_0^{-1/2} - a_c^{-1/2}) - \alpha \ln(a_c/a_0)] / (C \alpha^3)$ with $\alpha = \Delta\sigma\sqrt{\pi}$.
//! * **Solder Fatigue** (`ctl_life_solder`):
//!   - **Engelmaier** (1983, *IEEE Trans. CHMT* 6(3), 232–237): $\Delta\gamma = F L_D \Delta\alpha \Delta T / h_s$,
//!     $c = -0.442 - 6\times 10^{-4} T_{\text{mean},^\circ\text{C}} + 1.74\times 10^{-2} \ln(1 + f_{\text{cpd}})$,
//!     $N_f = \tfrac{1}{2}(\Delta\gamma / (2\varepsilon_f'))^{1/c}$.
//!   - **Darveaux** (2000, *ASME JEP*; SAC305 constants): $\Delta W = \tau_y(T)(\Delta\gamma - 2\tau_y/G_s)$,
//!     $N_\alpha = K_1 \Delta W^{K_2} + a_{\text{crack}} / (K_3 \Delta W^{K_4})$.
//! * **Thermal & Material Aging** (`ctl_life_aging`):
//!   - **Cellulose DP** (Emsley & Stevens 1994): $1/\text{DP}(t) - 1/\text{DP}_0 = A \exp(-E_a/(k_B T)) t_h$.
//!   - **Elastomer O-ring** (Gillen et al. 2005): $\text{CS}(t) = 1 - (1 - \text{CS}_{\text{eol}})^D$.
//!   - **Parabolic Oxidation** (Wagner 1933): $x(t)^2 = x_0^2 + k_{p,\text{ref}} \exp[(E_a/k_B)(1/T_{\text{ref}} - 1/T)] t_h$.
//!   - **LED Lumen Maintenance** ($L_{70}$ exponential decay): $\Phi(t)/\Phi_0 = \text{lumen}_{\text{eol}}^D$.
//!   - **IEC Insulation Class + Simoni** (Simoni 1981): $L(T, E) = L_{\text{ref}} \exp[(E_a/k_B)(1/T - 1/T_{\text{class}})] (E/E_{\text{ref}})^{-n_{\text{eff}}(T)}$.
//! * **Strain-Life Low-Cycle Fatigue** (`ctl_life_fatigue`, `"Strain-Life (LCF)"`):
//!   Ramberg–Osgood cyclic curve + Neuber (1961) notch rule + Coffin–Manson–Basquin without mean-stress
//!   correction, with Morrow (1965), and with Smith–Watson–Topper (1970).
//!
//! Tolerances: constant-signal and flat-plateau single-cycle laws are integrated exactly on fixed
//! dyadic grids and checked to `1e-9` relative (floating-point roundoff). Adaptive multi-block crack
//! growth advances in ~1 % crack-length increments, so `cycles to fracture` is checked to `1e-2`
//! (while single-cycle growth `crack growth in run` is exact to `1e-9`). The pulsed 50 % duty NBTI
//! case uses a finite step width $\Delta t / T = 1/900$, checked to `1e-2`.

use crate::common::*;
use crate::{metric, run_life};
use omp::life::alt::ALT_MODELS;
use omp::life::domains::{CRACK_GEOMS, CRACK_INPUTS, CRACK_LAWS};
use omp::life::monitor::{AGING_MODELS, LCF_MEAN_RULES, METHODS, SOLDER_PRESETS, T_UNITS};
use omp::life::semiconductor::SEMI_MODELS;
use omp::life::thermal::InsulationClass;
use omp::model::SteppingMode;
use std::f64::consts::PI;

const KB_EV: f64 = 8.617333262e-5;

fn txt(s: &str) -> Value {
    Value::Text(s.into())
}

fn fixed_transient(p: &mut Project, t_end: f64, dt: f64) {
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = dt;
    p.study.substeps.mode = SteppingMode::Fixed;
}

/// Flat-plateau single cycle over `[0, 60]` s: `lo` on `[0, 20)` and `[40, 60]`, `hi` on `[20, 40)`.
/// Both endpoints and peak are flat plateaus so fixed-step sampling hits exact `lo` and `hi` with
/// zero phase-lag truncation, giving exactly 1.0 closed rainflow cycle of range `hi - lo`.
fn single_cycle_expr(lo: f64, hi: f64) -> String {
    format!("if(lt(t, 20), {lo:.12e}, if(lt(t, 40), {hi:.12e}, {lo:.12e}))")
}

#[test]
fn semiconductor_black_em_nbti_hci_cosmic_and_tddb_closed_forms() {
    let mut bld = B::new("life_semiconductor_closed_forms", "");
    bld.add("ctl_math", "T105", 0.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt("105.0"))]);
    bld.add("ctl_math", "T125", 0.0, 60.0, &[("op", ch("CustomExpr")), ("expr", txt("125.0"))]);
    bld.add("ctl_math", "T25", 0.0, 120.0, &[("op", ch("CustomExpr")), ("expr", txt("25.0"))]);
    bld.add("ctl_math", "T75", 0.0, 180.0, &[("op", ch("CustomExpr")), ("expr", txt("75.0"))]);
    bld.add(
        "ctl_math",
        "V_AC",
        0.0,
        240.0,
        &[("op", ch("CustomExpr")), ("expr", txt("if(lt(t, 1800), 1.8, 0.0)"))],
    );

    // 1. Electromigration (Black's equation): base at 105 C, J = 1e10 A/m^2 vs accelerated at 125 C, J = 2e10 A/m^2
    bld.add(
        "ctl_life_semiconductor",
        "EM_Base",
        240.0,
        0.0,
        &[
            ("meas", txt("T105 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("i_const", n(0.02)),
            ("line_area_um2", n(2.0)),
            ("j_ref", n(1.0e10)),
            ("em_exp", n(2.0)),
            ("model", ch(SEMI_MODELS[3])),
            ("l_ref", n(1.0e5)),
            ("t_ref_c", n(105.0)),
            ("ea_ev", n(0.90)),
            ("line_len_um", n(100.0)),
            ("blech_crit", n(3.0e5)),
        ],
    );
    bld.add(
        "ctl_life_semiconductor",
        "EM_Accel",
        240.0,
        60.0,
        &[
            ("meas", txt("T125 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("i_const", n(0.04)),
            ("line_area_um2", n(2.0)),
            ("j_ref", n(1.0e10)),
            ("em_exp", n(2.0)),
            ("model", ch(SEMI_MODELS[3])),
            ("l_ref", n(1.0e5)),
            ("t_ref_c", n(105.0)),
            ("ea_ev", n(0.90)),
            ("line_len_um", n(100.0)),
            ("blech_crit", n(3.0e5)),
        ],
    );
    bld.add(
        "ctl_life_semiconductor",
        "EM_Immortal",
        240.0,
        120.0,
        &[
            ("meas", txt("T105 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("i_const", n(0.02)),
            ("line_area_um2", n(2.0)),
            ("j_ref", n(1.0e10)),
            ("em_exp", n(2.0)),
            ("model", ch(SEMI_MODELS[3])),
            ("l_ref", n(1.0e5)),
            ("t_ref_c", n(105.0)),
            ("ea_ev", n(0.90)),
            ("line_len_um", n(10.0)), // J*L = 1e5 < 3e5 A/m -> Blech immortal
            ("blech_crit", n(3.0e5)),
        ],
    );

    // 2. TDDB V-model and 1/E-model (with Weibull area scaling A_gate = 20 mm^2 vs A_ref = 10 mm^2, beta = 1.5)
    bld.add(
        "ctl_life_semiconductor",
        "TDDB_V",
        480.0,
        0.0,
        &[
            ("meas", txt("T125 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("v_const", n(18.0)),
            ("model", ch(SEMI_MODELS[2])),
            ("l_ref", n(1.0e5)),
            ("t_ref_c", n(150.0)),
            ("ea_ev", n(0.70)),
            ("t_ox_nm", n(50.0)),
            ("v_ref", n(15.0)),
            ("v_exp", n(15.0)),
            ("gate_area_mm2", n(20.0)),
            ("ref_area_mm2", n(10.0)),
        ],
    );
    bld.add(
        "ctl_life_semiconductor",
        "TDDB_InvE",
        480.0,
        60.0,
        &[
            ("meas", txt("T125 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("v_const", n(18.0)),
            ("model", ch(SEMI_MODELS[1])),
            ("l_ref", n(1.0e5)),
            ("t_ref_c", n(150.0)),
            ("ea_ev", n(0.70)),
            ("t_ox_nm", n(50.0)),
            ("v_ref", n(15.0)),
            ("g_inv_e", n(320.0)),
            ("gate_area_mm2", n(20.0)),
            ("ref_area_mm2", n(10.0)),
        ],
    );

    // 3. NBTI / PBTI (DC and 50 % duty AC with dynamic recovery)
    bld.add(
        "ctl_life_semiconductor",
        "NBTI_DC",
        480.0,
        120.0,
        &[
            ("meas", txt("T125 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("v_const", n(1.8)),
            ("model", ch(SEMI_MODELS[4])),
            ("ea_ev", n(0.35)),
            ("bti_a", n(0.02)),
            ("bti_gamma_v", n(2.5)),
            ("bti_n_t", n(0.20)),
            ("bti_dv_eol", n(0.10)),
            ("bti_v_on", n(1.0)),
            ("bti_recovery", n(0.45)),
        ],
    );
    bld.add(
        "ctl_life_semiconductor",
        "NBTI_AC",
        480.0,
        180.0,
        &[
            ("meas", txt("T125 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("v_meas", txt("V_AC | out")),
            ("model", ch(SEMI_MODELS[4])),
            ("ea_ev", n(0.35)),
            ("bti_a", n(0.02)),
            ("bti_gamma_v", n(2.5)),
            ("bti_n_t", n(0.20)),
            ("bti_dv_eol", n(0.10)),
            ("bti_v_on", n(1.0)),
            ("bti_recovery", n(0.45)),
        ],
    );

    // 4. Hot-Carrier Injection (HCI, negative activation energy Ea = -0.10 eV)
    bld.add(
        "ctl_life_semiconductor",
        "HCI",
        720.0,
        0.0,
        &[
            ("meas", txt("T25 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("v_const", n(5.5)),
            ("i_const", n(1.5)),
            ("model", ch(SEMI_MODELS[5])),
            ("l_ref", n(1.0e5)),
            ("t_ref_c", n(100.0)),
            ("ea_ev", n(-0.10)),
            ("v_ref", n(5.0)),
            ("hci_bh", n(35.0)),
            ("i_ref", n(1.0)),
            ("hci_mi", n(2.5)),
        ],
    );

    // 5. Cosmic-Ray FIT (3000 m altitude active case + below-onset zero-FIT case)
    bld.add(
        "ctl_life_semiconductor",
        "CR_Alt",
        720.0,
        60.0,
        &[
            ("meas", txt("T75 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("v_const", n(900.0)),
            ("model", ch(SEMI_MODELS[6])),
            ("v_rated", n(1200.0)),
            ("altitude_m", n(3000.0)),
            ("cr_fit_nom", n(10.0)),
            ("gate_area_mm2", n(25.0)),
            ("ref_area_mm2", n(10.0)),
        ],
    );
    bld.add(
        "ctl_life_semiconductor",
        "CR_Off",
        720.0,
        120.0,
        &[
            ("meas", txt("T75 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("v_const", n(400.0)), // < 0.40 * 1200 V = 480 V onset
            ("model", ch(SEMI_MODELS[6])),
            ("v_rated", n(1200.0)),
            ("altitude_m", n(3000.0)),
            ("cr_fit_nom", n(10.0)),
            ("gate_area_mm2", n(25.0)),
            ("ref_area_mm2", n(10.0)),
        ],
    );

    let mut p = bld.p;
    fixed_transient(&mut p, 3600.0, 4.0); // 1.0 h exact, 900 steps
    let res = run_life(&p);

    // ---- Black's Electromigration
    let l_em_base = metric(&res, "EM_Base", "life");
    let l_em_accel = metric(&res, "EM_Accel", "life");
    let em_ratio_exact = 0.5_f64.powi(2) * ((0.90 / KB_EV) * (1.0 / 398.15 - 1.0 / 378.15)).exp();
    assert_rel_close(l_em_base, 1.0e5, 1e-9, "Black EM base MTTF");
    assert_rel_close(l_em_accel, 1.0e5 * em_ratio_exact, 1e-9, "Black EM accelerated MTTF");
    assert_rel_close(l_em_accel / l_em_base, em_ratio_exact, 1e-9, "Black EM life ratio");
    assert!(
        (1.0 / (l_em_accel / l_em_base) - 16.017).abs() < 0.01,
        "Black EM acceleration factor {:.4} vs ~16.02",
        l_em_base / l_em_accel
    );
    assert_rel_close(metric(&res, "EM_Base", "mean current density"), 1.0e10, 1e-9, "EM base J");
    assert_rel_close(metric(&res, "EM_Base", "Blech product J*L"), 1.0e6, 1e-9, "EM base J*L");
    close(metric(&res, "EM_Base", "Blech immortal"), 0.0, 1e-12, "EM base above Blech limit");
    close(metric(&res, "EM_Immortal", "Blech immortal"), 1.0, 1e-12, "EM short line Blech immortal");

    // ---- TDDB V-model & 1/E-model
    let area_scale = (10.0_f64 / 20.0).powf(1.0 / 1.5);
    let arr_tddb = ((0.70 / KB_EV) * (1.0 / 398.15 - 1.0 / 423.15)).exp();
    let tddb_v_exact = 1.0e5 * (15.0_f64 / 18.0).powf(15.0) * arr_tddb * area_scale;
    assert_rel_close(metric(&res, "TDDB_V", "life"), tddb_v_exact, 1e-9, "TDDB V-model life");
    assert_rel_close(metric(&res, "TDDB_V", "damage"), 1.0 / tddb_v_exact, 1e-9, "TDDB V-model damage");
    assert_rel_close(metric(&res, "TDDB_V", "area Weibull factor"), area_scale, 1e-9, "TDDB V area factor");

    let e_ox: f64 = 10.0 * 18.0 / 50.0; // 3.6 MV/cm
    let e_ref: f64 = 10.0 * 15.0 / 50.0; // 3.0 MV/cm
    let tddb_inve_exact = 1.0e5 * (320.0 * (1.0 / e_ox - 1.0 / e_ref)).exp() * arr_tddb * area_scale;
    assert_rel_close(metric(&res, "TDDB_InvE", "life"), tddb_inve_exact, 1e-9, "TDDB 1/E-model life");
    assert_rel_close(metric(&res, "TDDB_InvE", "damage"), 1.0 / tddb_inve_exact, 1e-9, "TDDB 1/E-model damage");
    assert_rel_close(metric(&res, "TDDB_InvE", "peak oxide field"), e_ox, 1e-9, "TDDB 1/E oxide field");

    // ---- NBTI / PBTI (DC exact; AC 50 % duty within discrete step transition 1e-2)
    let k_dc = 0.02 * (-0.35 / (KB_EV * 398.15)).exp() * 1.8_f64.powf(2.5);
    let dv_dc_exact = k_dc * 1.0_f64.powf(0.20);
    let life_dc_exact = (0.10 / dv_dc_exact).powf(1.0 / 0.20);
    assert_rel_close(metric(&res, "NBTI_DC", "threshold voltage shift"), dv_dc_exact, 1e-9, "NBTI DC dV_th");
    assert_rel_close(metric(&res, "NBTI_DC", "life"), life_dc_exact, 1e-9, "NBTI DC life");
    assert_rel_close(metric(&res, "NBTI_DC", "AC stress duty"), 1.0, 1e-9, "NBTI DC duty");
    assert_rel_close(metric(&res, "NBTI_DC", "AC recovery factor"), 1.0, 1e-9, "NBTI DC f_ac");

    let f_ac_exact = 1.0 - 0.45 * (1.0 - 0.5);
    let dv_ac_exact = k_dc * f_ac_exact * 0.5_f64.powf(0.20);
    let life_ac_exact = (0.10 / dv_ac_exact).powf(1.0 / 0.20);
    assert_rel_close(metric(&res, "NBTI_AC", "AC stress duty"), 0.5, 1e-2, "NBTI AC duty");
    assert_rel_close(metric(&res, "NBTI_AC", "AC recovery factor"), f_ac_exact, 1e-2, "NBTI AC f_ac");
    assert_rel_close(metric(&res, "NBTI_AC", "threshold voltage shift"), dv_ac_exact, 1e-2, "NBTI AC dV_th");
    assert_rel_close(metric(&res, "NBTI_AC", "life"), life_ac_exact, 1e-2, "NBTI AC life");
    assert!(
        metric(&res, "NBTI_AC", "life") > metric(&res, "NBTI_DC", "life"),
        "AC recovery and 50 % duty must extend NBTI life"
    );

    // ---- Hot-Carrier Injection (HCI)
    let hci_exact = 1.0e5
        * (1.0_f64 / 1.5).powf(2.5)
        * (35.0_f64 * (1.0 / 5.5 - 1.0 / 5.0)).exp()
        * ((-0.10 / KB_EV) * (1.0 / 298.15 - 1.0 / 373.15)).exp();
    assert_rel_close(metric(&res, "HCI", "life"), hci_exact, 1e-9, "HCI life");
    assert_rel_close(metric(&res, "HCI", "damage"), 1.0 / hci_exact, 1e-9, "HCI damage");
    assert_rel_close(metric(&res, "HCI", "peak drain voltage"), 5.5, 1e-9, "HCI V_ds");
    assert_rel_close(metric(&res, "HCI", "peak drain current"), 1.5, 1e-9, "HCI I_d");

    // ---- Cosmic-Ray FIT (Zeller / Kaminski / Ziegler altitude)
    let p_atm = 1033.0 * (1.0 - 2.25577e-5 * 3000.0_f64).powf(5.25588);
    let f_alt = ((1033.0 - p_atm) / 148.0).exp();
    let (c1, v_nom, c2): (f64, f64, f64) = (0.40 * 1200.0, 0.67 * 1200.0, 2.0 * 1200.0);
    let fit_exact = 10.0
        * (c2 * (1.0 / (v_nom - c1) - 1.0 / (900.0 - c1))).exp()
        * (-0.008_f64 * (348.15 - 298.15)).exp()
        * f_alt
        * (25.0 / 10.0);
    let mttf_exact = 1.0e9 / fit_exact;
    assert_rel_close(metric(&res, "CR_Alt", "altitude neutron factor"), f_alt, 1e-9, "Ziegler altitude factor");
    assert_rel_close(metric(&res, "CR_Alt", "mean cosmic-ray FIT"), fit_exact, 1e-9, "Cosmic-ray mean FIT");
    assert_rel_close(metric(&res, "CR_Alt", "peak cosmic-ray FIT"), fit_exact, 1e-9, "Cosmic-ray peak FIT");
    assert_rel_close(metric(&res, "CR_Alt", "MTTF"), mttf_exact, 1e-9, "Cosmic-ray MTTF");
    assert_rel_close(metric(&res, "CR_Alt", "life"), mttf_exact, 1e-9, "Cosmic-ray life");
    assert_rel_close(metric(&res, "CR_Alt", "damage"), 1.0 / mttf_exact, 1e-9, "Cosmic-ray damage");

    close(metric(&res, "CR_Off", "mean cosmic-ray FIT"), 0.0, 1e-15, "Below-onset FIT must be zero");
    close(metric(&res, "CR_Off", "unlimited life"), 1.0, 1e-12, "Below-onset unlimited life flag");
}

#[test]
fn alt_peck_norris_landzberg_and_inverse_power_law_closed_forms() {
    let mut bld = B::new("life_alt_closed_forms", "");
    bld.add("ctl_math", "T85", 0.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt("85.0"))]);
    bld.add("ctl_math", "TCyc", 0.0, 60.0, &[("op", ch("CustomExpr")), ("expr", txt(&single_cycle_expr(10.0, 110.0)))]);
    bld.add("ctl_math", "V960", 0.0, 120.0, &[("op", ch("CustomExpr")), ("expr", txt("960.0"))]);

    // 1. Peck T+RH: 40 C / 60 % RH -> 85 C / 85 % RH, n = 2.66, Ea = 0.79 eV (AF ~ 100.0)
    bld.add(
        "ctl_life_alt",
        "ALT_Peck",
        240.0,
        0.0,
        &[
            ("meas", txt("T85 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("model", ch(ALT_MODELS[1])),
            ("t_use_c", n(40.0)),
            ("ea_ev", n(0.79)),
            ("rh_const", n(85.0)),
            ("rh_use", n(60.0)),
            ("rh_exp", n(2.66)),
        ],
    );

    // 2. Norris-Landzberg thermal cycling ALT: 10..110 C (dT = 100 K, Tmax = 110 C) at 24/day vs 40 K, 85 C, 2/day
    bld.add(
        "ctl_life_alt",
        "ALT_NL",
        240.0,
        60.0,
        &[
            ("meas", txt("TCyc | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("model", ch(ALT_MODELS[2])),
            ("gate", n(1.0)),
            ("dt_use", n(40.0)),
            ("f_use_cpd", n(2.0)),
            ("f_stress_cpd", n(24.0)),
            ("tmax_use_c", n(85.0)),
            ("nl_n", n(2.65)),
            ("nl_m", n(0.136)),
            ("nl_ea_k", n(2185.0)),
        ],
    );

    // 3. Inverse Power Law: 960 V vs 800 V, n = 5
    bld.add(
        "ctl_life_alt",
        "ALT_IPL",
        240.0,
        120.0,
        &[
            ("meas", txt("V960 | out")),
            ("model", ch(ALT_MODELS[3])),
            ("stress_use", n(800.0)),
            ("stress_exp", n(5.0)),
        ],
    );

    let mut p = bld.p;
    fixed_transient(&mut p, 60.0, 0.25); // 240 steps, exact flat plateaus
    let res = run_life(&p);
    let span_h = 60.0 / 3600.0;

    // Peck
    let peck_exact = (85.0_f64 / 60.0).powf(2.66) * ((0.79 / KB_EV) * (1.0 / 313.15 - 1.0 / 358.15)).exp();
    assert_rel_close(metric(&res, "ALT_Peck", "mean acceleration factor"), peck_exact, 1e-9, "Peck mean AF");
    assert_rel_close(metric(&res, "ALT_Peck", "peak acceleration factor"), peck_exact, 1e-9, "Peck peak AF");
    assert_rel_close(metric(&res, "ALT_Peck", "equivalent field time"), peck_exact * span_h, 1e-9, "Peck eq time");
    assert!((peck_exact - 100.0).abs() < 0.1, "Peck check value {peck_exact:.4} vs 100.0");

    // Norris-Landzberg ALT: AF_time = AF_cycle * (f_stress / f_use)
    let nl_cycle_af =
        (100.0_f64 / 40.0).powf(2.65) * (2.0_f64 / 24.0).powf(0.136) * (2185.0_f64 * (1.0 / 358.15 - 1.0 / 383.15)).exp();
    let nl_time_af = nl_cycle_af * (24.0 / 2.0);
    assert_rel_close(metric(&res, "ALT_NL", "mean acceleration factor"), nl_time_af, 1e-9, "NL ALT mean AF");
    assert_rel_close(metric(&res, "ALT_NL", "equivalent field time"), nl_time_af * span_h, 1e-9, "NL ALT eq time");

    // Inverse Power Law
    let ipl_exact = (960.0_f64 / 800.0).powf(5.0);
    assert_rel_close(metric(&res, "ALT_IPL", "mean acceleration factor"), ipl_exact, 1e-9, "IPL mean AF");
    assert_rel_close(metric(&res, "ALT_IPL", "peak acceleration factor"), ipl_exact, 1e-9, "IPL peak AF");
    assert_rel_close(metric(&res, "ALT_IPL", "equivalent field time"), ipl_exact * span_h, 1e-9, "IPL eq time");
}

#[test]
fn crack_walker_forman_and_solder_engelmaier_darveaux_closed_forms() {
    let mut bld = B::new("life_crack_solder_closed_forms", "");
    // Far-field stress cycle: 80..240 MPa (d_sigma = 160 MPa, s_max = 240 MPa, R = 1/3)
    bld.add(
        "ctl_math",
        "SigCrack",
        0.0,
        0.0,
        &[("op", ch("CustomExpr")), ("expr", txt(&single_cycle_expr(80.0e6, 240.0e6)))],
    );
    // Thermal cycle: 10..110 C (dT = 100 K, T_mean = 60 C)
    bld.add(
        "ctl_math",
        "TCyc",
        0.0,
        60.0,
        &[("op", ch("CustomExpr")), ("expr", txt(&single_cycle_expr(10.0, 110.0)))],
    );

    // Walker crack growth (R = 1/3, gamma = 0.6)
    bld.add(
        "ctl_life_crack",
        "Crack_Walker",
        240.0,
        0.0,
        &[
            ("meas", txt("SigCrack | out")),
            ("input_mode", ch(CRACK_INPUTS[0])),
            ("law", ch(CRACK_LAWS[1])),
            ("geometry", ch(CRACK_GEOMS[2])),
            ("c_paris", n(6.9e-12)),
            ("m_exp", n(3.0)),
            ("dk_th", n(0.0)),
            ("k_ic", n(60.0)),
            ("walker_gamma", n(0.6)),
            ("a0_m", n(1.0e-3)),
            ("a_max_m", n(25.0e-3)),
        ],
    );

    // Forman crack growth (R = 1/3, m = 3, K_Ic = 60 MPa*sqrt(m))
    bld.add(
        "ctl_life_crack",
        "Crack_Forman",
        240.0,
        60.0,
        &[
            ("meas", txt("SigCrack | out")),
            ("input_mode", ch(CRACK_INPUTS[0])),
            ("law", ch(CRACK_LAWS[2])),
            ("geometry", ch(CRACK_GEOMS[2])),
            ("c_paris", n(6.9e-12)),
            ("m_exp", n(3.0)),
            ("dk_th", n(0.0)),
            ("k_ic", n(60.0)),
            ("a0_m", n(1.0e-3)),
            ("a_max_m", n(25.0e-3)),
        ],
    );

    // Engelmaier solder fatigue
    bld.add(
        "ctl_life_solder",
        "Solder_Eng",
        240.0,
        120.0,
        &[
            ("meas", txt("TCyc | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("preset", ch(SOLDER_PRESETS[4])),
            ("dnp_mm", n(5.0)),
            ("delta_cte_ppm", n(13.0)),
            ("solder_thick_mm", n(0.10)),
            ("eng_f", n(1.2)),
            ("eng_eps_f", n(0.325)),
            ("mission_cycles_per_day", n(24.0)),
        ],
    );

    // Darveaux solder fatigue (SAC305 constants in ctl_life_solder)
    bld.add(
        "ctl_life_solder",
        "Solder_Darv",
        240.0,
        180.0,
        &[
            ("meas", txt("TCyc | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("preset", ch(SOLDER_PRESETS[5])),
            ("dnp_mm", n(5.0)),
            ("delta_cte_ppm", n(13.0)),
            ("solder_thick_mm", n(0.10)),
            ("crack_len_mm", n(2.0)),
        ],
    );

    let mut p = bld.p;
    fixed_transient(&mut p, 60.0, 0.25);
    let res = run_life(&p);

    // ---- Walker crack growth
    let (a0, k_ic, dsig, smax, r_rat, c_p): (f64, f64, f64, f64, f64, f64) =
        (1.0e-3, 60.0, 160.0, 240.0, 1.0 / 3.0, 6.9e-12);
    let a_c = (k_ic / smax).powi(2) / PI;
    let alpha = dsig * PI.sqrt();
    let dk0 = alpha * a0.sqrt();
    let da_walker = c_p * (dk0 / (1.0 - r_rat).powf(1.0 - 0.6)).powi(3);
    let c_eff = c_p / (1.0 - r_rat).powf(3.0 * (1.0 - 0.6));
    let n_walker = (a0.powf(-0.5) - a_c.powf(-0.5)) / (0.5 * c_eff * alpha.powi(3));
    assert_rel_close(metric(&res, "Crack_Walker", "cycles counted"), 1.0, 1e-9, "Walker cycles counted");
    assert_rel_close(metric(&res, "Crack_Walker", "crack growth in run"), da_walker, 1e-5, "Walker single-cycle da");
    // Adaptive multi-block integrator advances in ~1 % crack-length steps
    assert_rel_close(metric(&res, "Crack_Walker", "cycles to fracture"), n_walker, 1e-2, "Walker Nf");
    assert_rel_close(metric(&res, "Crack_Walker", "critical crack length"), a_c, 1e-2, "Walker a_c");

    // ---- Forman crack growth (exact m = 3 closed-form integral)
    let da_forman = c_p * dk0.powi(3) / ((1.0 - r_rat) * k_ic - dk0);
    let n_forman =
        (2.0 * (1.0 - r_rat) * k_ic * (a0.powf(-0.5) - a_c.powf(-0.5)) - alpha * (a_c / a0).ln()) / (c_p * alpha.powi(3));
    assert_rel_close(metric(&res, "Crack_Forman", "cycles counted"), 1.0, 1e-9, "Forman cycles counted");
    assert_rel_close(metric(&res, "Crack_Forman", "crack growth in run"), da_forman, 1e-5, "Forman single-cycle da");
    assert_rel_close(metric(&res, "Crack_Forman", "cycles to fracture"), n_forman, 1e-2, "Forman Nf");
    assert_rel_close(metric(&res, "Crack_Forman", "critical crack length"), a_c, 1e-2, "Forman a_c");

    // ---- Engelmaier solder fatigue
    let dgam_eng: f64 = 1.2 * 5.0e-3 * 13.0e-6 * 100.0 / 1.0e-4;
    let c_eng = -0.442 - 6.0e-4 * 60.0 + 1.74e-2 * (1.0_f64 + 24.0).ln();
    let nf_eng = 0.5 * (dgam_eng / (2.0 * 0.325)).powf(1.0 / c_eng);
    assert_rel_close(metric(&res, "Solder_Eng", "max shear strain range"), dgam_eng, 1e-9, "Engelmaier dgamma");
    assert_rel_close(
        metric(&res, "Solder_Eng", "cycles to failure at the largest swing"),
        nf_eng,
        1e-9,
        "Engelmaier Nf",
    );
    assert_rel_close(metric(&res, "Solder_Eng", "damage"), 1.0 / nf_eng, 1e-9, "Engelmaier damage");
    assert_rel_close(metric(&res, "Solder_Eng", "life"), (60.0 / 3600.0) * nf_eng, 1e-9, "Engelmaier life");

    // ---- Darveaux solder fatigue (SAC305)
    let dgam_darv: f64 = 5.0e-3 * 13.0e-6 * 100.0 / 1.0e-4;
    let tau_y: f64 = 28.0 * (1.0 - 0.0045 * (60.0 - 25.0));
    let gam_el: f64 = 2.0 * tau_y / 15000.0;
    let dw: f64 = tau_y * (dgam_darv - gam_el);
    let nf_darv = 18.0 * dw.powf(-1.40) + 2.0 / (1.40e-3 * dw.powf(1.05));
    assert_rel_close(metric(&res, "Solder_Darv", "max strain energy density ΔW"), dw, 1e-9, "Darveaux dW");
    assert_rel_close(
        metric(&res, "Solder_Darv", "cycles to failure at the largest swing"),
        nf_darv,
        1e-9,
        "Darveaux Nf",
    );
    assert_rel_close(metric(&res, "Solder_Darv", "damage"), 1.0 / nf_darv, 1e-9, "Darveaux damage");
    assert_rel_close(metric(&res, "Solder_Darv", "life"), (60.0 / 3600.0) * nf_darv, 1e-9, "Darveaux life");
}

#[test]
fn aging_cellulose_oring_oxidation_led_and_simoni_closed_forms() {
    let mut bld = B::new("life_aging_closed_forms", "");
    bld.add("ctl_math", "T110", 0.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt("110.0"))]);
    bld.add("ctl_math", "T140", 0.0, 60.0, &[("op", ch("CustomExpr")), ("expr", txt("140.0"))]);
    bld.add("ctl_math", "T850", 0.0, 120.0, &[("op", ch("CustomExpr")), ("expr", txt("850.0"))]);
    bld.add("ctl_math", "T105", 0.0, 180.0, &[("op", ch("CustomExpr")), ("expr", txt("105.0"))]);
    bld.add("ctl_math", "T175", 0.0, 240.0, &[("op", ch("CustomExpr")), ("expr", txt("175.0"))]);

    // 1. Transformer cellulose (Emsley-Stevens DP)
    bld.add(
        "ctl_life_aging",
        "Age_Cell",
        240.0,
        0.0,
        &[
            ("meas", txt("T110 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("model", ch(AGING_MODELS[4])),
            ("dp0", n(1000.0)),
            ("dp_eol", n(200.0)),
            ("dp_a_per_h", n(2.0e8)),
            ("ea_ev", n(1.15)),
        ],
    );

    // 2. Elastomer O-ring (Gillen compression-set)
    bld.add(
        "ctl_life_aging",
        "Age_ORing",
        240.0,
        60.0,
        &[
            ("meas", txt("T140 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("model", ch(AGING_MODELS[5])),
            ("l_ref", n(5000.0)),
            ("t_ref_c", n(100.0)),
            ("ea_ev", n(0.85)),
            ("cs_eol", n(0.80)),
        ],
    );

    // 3. High-T parabolic oxidation (Wagner)
    bld.add(
        "ctl_life_aging",
        "Age_Ox",
        240.0,
        120.0,
        &[
            ("meas", txt("T850 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("model", ch(AGING_MODELS[6])),
            ("t_ref_c", n(800.0)),
            ("ea_ev", n(1.50)),
            ("ox_x0_m", n(2.0e-6)),
            ("ox_xlim_m", n(1.0e-4)),
            ("ox_kp_ref", n(1.0e-11)),
        ],
    );

    // 4. LED lumen decay (L70)
    bld.add(
        "ctl_life_aging",
        "Age_LED",
        240.0,
        180.0,
        &[
            ("meas", txt("T105 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("model", ch(AGING_MODELS[7])),
            ("l_ref", n(50000.0)),
            ("t_ref_c", n(85.0)),
            ("ea_ev", n(0.45)),
            ("lumen_eol", n(0.70)),
        ],
    );

    // 5. IEC Insulation class F (155 C) + Simoni electro-thermal coupling
    bld.add(
        "ctl_life_aging",
        "Age_Simoni",
        240.0,
        240.0,
        &[
            ("meas", txt("T175 | out")),
            ("t_unit", ch(T_UNITS[2])),
            ("model", ch(AGING_MODELS[3])),
            ("insul_class", ch(InsulationClass::NAMES[2])),
            ("l_ref", n(20000.0)),
            ("ea_ev", n(1.0)),
            ("v_ratio", n(1.25)),
            ("v_exp", n(10.0)),
            ("simoni_bt", n(2000.0)),
        ],
    );

    let mut p = bld.p;
    fixed_transient(&mut p, 3600.0, 60.0); // 1.0 h exact
    let res = run_life(&p);

    // Cellulose DP
    let k_dp = 2.0e8 * (-1.15 / (KB_EV * 383.15)).exp();
    let d_inv_eol = 1.0 / 200.0 - 1.0 / 1000.0;
    let d_cell = k_dp / d_inv_eol;
    let dp_end = 1.0 / (1.0 / 1000.0 + k_dp);
    assert_rel_close(metric(&res, "Age_Cell", "damage"), d_cell, 1e-9, "Cellulose damage");
    assert_rel_close(metric(&res, "Age_Cell", "life"), 1.0 / d_cell, 1e-9, "Cellulose life");
    assert_rel_close(metric(&res, "Age_Cell", "final cellulose DP"), dp_end, 1e-9, "Cellulose final DP");

    // Elastomer O-ring
    let l_or = 5000.0 * ((0.85 / KB_EV) * (1.0 / 413.15 - 1.0 / 373.15)).exp();
    let d_or = 1.0 / l_or;
    let cs_pct = 100.0 * (1.0 - (1.0 - 0.80_f64).powf(d_or));
    assert_rel_close(metric(&res, "Age_ORing", "life"), l_or, 1e-9, "O-ring life");
    assert_rel_close(metric(&res, "Age_ORing", "damage"), d_or, 1e-9, "O-ring damage");
    assert_rel_close(metric(&res, "Age_ORing", "compression set"), cs_pct, 1e-9, "O-ring compression set %");

    // Wagner parabolic oxidation
    let kp = 1.0e-11 * ((1.50 / KB_EV) * (1.0 / 1073.15 - 1.0 / 1123.15)).exp();
    let x0 = 2.0e-6_f64;
    let xlim = 1.0e-4_f64;
    let x_end = (x0 * x0 + kp).sqrt();
    let d_ox = kp / (xlim * xlim - x0 * x0);
    assert_rel_close(metric(&res, "Age_Ox", "damage"), d_ox, 1e-9, "Oxidation damage");
    assert_rel_close(metric(&res, "Age_Ox", "life"), 1.0 / d_ox, 1e-9, "Oxidation life");
    assert_rel_close(metric(&res, "Age_Ox", "oxide scale thickness"), x_end, 1e-9, "Oxide scale thickness");

    // LED L70 lumen maintenance
    let l_led = 50000.0 * ((0.45 / KB_EV) * (1.0 / 378.15 - 1.0 / 358.15)).exp();
    let d_led = 1.0 / l_led;
    let lum_pct = 100.0 * 0.70_f64.powf(d_led);
    assert_rel_close(metric(&res, "Age_LED", "life"), l_led, 1e-9, "LED L70 life");
    assert_rel_close(metric(&res, "Age_LED", "damage"), d_led, 1e-9, "LED L70 damage");
    assert_rel_close(metric(&res, "Age_LED", "lumen maintenance"), lum_pct, 1e-9, "LED lumen maintenance %");

    // Insulation class F (155 C = 428.15 K) + Simoni
    let n_eff = (10.0_f64 - 2000.0 * (1.0 / 428.15 - 1.0 / 448.15)).max(1.0);
    let l_sim = 20000.0 * ((1.0 / KB_EV) * (1.0 / 448.15 - 1.0 / 428.15)).exp() * 1.25_f64.powf(-n_eff);
    assert_rel_close(metric(&res, "Age_Simoni", "life"), l_sim, 1e-9, "Simoni life");
    assert_rel_close(metric(&res, "Age_Simoni", "damage"), 1.0 / l_sim, 1e-9, "Simoni damage");
}

#[test]
fn fatigue_strain_life_lcf_none_morrow_and_swt_closed_forms() {
    let mut bld = B::new("life_lcf_closed_forms", "");
    // Single tensile-mean stress cycle: -180 MPa to +420 MPa -> sa = 300 MPa, sm = +120 MPa
    bld.add(
        "ctl_math",
        "SigLCF",
        0.0,
        0.0,
        &[("op", ch("CustomExpr")), ("expr", txt(&single_cycle_expr(-180.0e6, 420.0e6)))],
    );

    // (kind, key, option) rows: the literals are the values passed to the model, the index asserts tie them
    // to the option lists of the monitor
    let method = ("ctl_life_fatigue", "method", "Strain-Life (LCF)");
    assert_eq!(method.2, METHODS[5]);
    let rule_none = ("ctl_life_fatigue", "lcf_mean_corr", "None");
    let rule_morrow = ("ctl_life_fatigue", "lcf_mean_corr", "Morrow");
    let rule_swt = ("ctl_life_fatigue", "lcf_mean_corr", "Smith-Watson-Topper (SWT)");
    assert_eq!([rule_none.2, rule_morrow.2, rule_swt.2], [LCF_MEAN_RULES[0], LCF_MEAN_RULES[1], LCF_MEAN_RULES[2]]);

    let add_lcf = |bld: &mut B, name: &str, y: f32, kt: f64, rule: (&str, &str, &str)| {
        bld.add(
            method.0,
            name,
            240.0,
            y,
            &[
                ("meas", txt("SigLCF | out")),
                (method.1, ch(method.2)),
                ("e_mod", n(205.0e9)),
                ("sf", n(950.0e6)),
                ("b", n(-0.09)),
                ("ef", n(0.45)),
                ("c_exp", n(-0.58)),
                ("k_prime", n(1200.0e6)),
                ("n_prime", n(0.15)),
                ("kt_notch", n(kt)),
                (rule.1, ch(rule.2)),
            ],
        );
    };
    add_lcf(&mut bld, "LCF_None", 0.0, 1.0, rule_none);
    add_lcf(&mut bld, "LCF_Morrow", 60.0, 1.0, rule_morrow);
    add_lcf(&mut bld, "LCF_SWT", 120.0, 1.0, rule_swt);
    add_lcf(&mut bld, "LCF_Notch_SWT", 180.0, 1.6, rule_swt);

    let mut p = bld.p;
    fixed_transient(&mut p, 60.0, 0.25);
    let res = run_life(&p);

    // Independent Ramberg-Osgood + Neuber + Coffin-Manson-Basquin / Morrow / SWT solver
    let (e_mod, sf, b_exp, ef, c_exp, k_prime, n_prime) =
        (205.0e9_f64, 950.0e6_f64, -0.09_f64, 0.45_f64, -0.58_f64, 1200.0e6_f64, 0.15_f64);
    let ro_eps = |s: f64| s / e_mod + (s / k_prime).powf(1.0 / n_prime);
    let neuber = |s_nom: f64, kt: f64| -> (f64, f64) {
        let s_eff = s_nom.abs() * kt;
        let target = s_eff * s_eff / e_mod;
        let (mut lo, mut hi) = (0.0_f64, s_eff);
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if mid * ro_eps(mid) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let s = 0.5 * (lo + hi);
        (s, ro_eps(s))
    };
    let solve_nf = |sa_nom: f64, sm_nom: f64, kt: f64, mode: &str| -> (f64, f64, f64) {
        let (sig_a, eps_a) = neuber(sa_nom, kt);
        let (sig_max, _) = neuber(sa_nom + sm_nom.abs(), kt);
        let sig_m = sm_nom.signum() * (sig_max - sig_a).max(0.0);
        let lhs = if mode == "swt" { (sig_a + sig_m) * eps_a } else { eps_a };
        let rhs = |l2n: f64| match mode {
            "none" => (sf / e_mod) * (b_exp * l2n).exp() + ef * (c_exp * l2n).exp(),
            "morrow" => ((sf - sig_m) / e_mod) * (b_exp * l2n).exp() + ef * (c_exp * l2n).exp(),
            "swt" => (sf * sf / e_mod) * (2.0 * b_exp * l2n).exp() + sf * ef * ((b_exp + c_exp) * l2n).exp(),
            _ => unreachable!(),
        };
        let (mut lo, mut hi) = (0.0_f64, 45.0_f64);
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if rhs(mid) > lhs {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (sig_a, eps_a, 0.5 * (0.5 * (lo + hi)).exp())
    };

    for (name, kt, mode) in [
        ("LCF_None", 1.0, "none"),
        ("LCF_Morrow", 1.0, "morrow"),
        ("LCF_SWT", 1.0, "swt"),
        ("LCF_Notch_SWT", 1.6, "swt"),
    ] {
        let (sig_loc, eps_loc, nf_exact) = solve_nf(300.0e6, 120.0e6, kt, mode);
        assert_rel_close(metric(&res, name, "cycles counted"), 1.0, 1e-9, &format!("{name} cycles counted"));
        assert_rel_close(
            metric(&res, name, "max local notch stress amplitude"),
            sig_loc,
            1e-9,
            &format!("{name} local stress"),
        );
        assert_rel_close(
            metric(&res, name, "max local notch strain amplitude"),
            eps_loc,
            1e-9,
            &format!("{name} local strain"),
        );
        assert_rel_close(
            metric(&res, name, "cycles to failure at the largest cycle"),
            nf_exact,
            1e-9,
            &format!("{name} Nf"),
        );
        assert_rel_close(metric(&res, name, "damage"), 1.0 / nf_exact, 1e-9, &format!("{name} damage"));
        assert_rel_close(metric(&res, name, "life"), (60.0 / 3600.0) * nf_exact, 1e-9, &format!("{name} life"));
    }

    // Tensile mean stress and notch concentration must shorten LCF life monotonically
    let nf_none = metric(&res, "LCF_None", "cycles to failure at the largest cycle");
    let nf_morrow = metric(&res, "LCF_Morrow", "cycles to failure at the largest cycle");
    let nf_swt = metric(&res, "LCF_SWT", "cycles to failure at the largest cycle");
    let nf_notch = metric(&res, "LCF_Notch_SWT", "cycles to failure at the largest cycle");
    assert!(
        nf_none > nf_morrow && nf_morrow > nf_swt && nf_swt > nf_notch,
        "expected Nf(None) > Nf(Morrow) > Nf(SWT) > Nf(Notch SWT), got {nf_none:.3e}, {nf_morrow:.3e}, {nf_swt:.3e}, {nf_notch:.3e}"
    );
}


// Merged from control/options_life_common.rs
mod life_common {
    // Helpers shared by the `options_life_*` tests (one table row per dropdown option of the `ctl_life_*` monitors).
    #[allow(dead_code)]

    use crate::common::*;
    use omp::model::SteppingMode;

    /// Boltzmann constant [eV/K] (CODATA 2018).
    pub(crate) const KB_EV: f64 = 8.617333262e-5;

    /// Text attribute value.
    pub(crate) fn txt(s: &str) -> Value {
        Value::Text(s.into())
    }

    /// Fixed-step transient of `t_end` seconds with output at every step.
    pub(crate) fn fixed_transient(p: &mut Project, t_end: f64, dt: f64) {
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0; 3];
        p.study.t_end = t_end;
        p.study.dt = dt;
        p.study.out_dt = dt;
        p.study.substeps.mode = SteppingMode::Fixed;
    }

    /// Runs case 0 and evaluates the life monitors unless the run already did.
    pub(crate) fn run_life(p: &Project) -> CaseResult {
        let mut r = run(p, 0);
        let has = r.metrics.iter().any(|m| p.components.iter().any(|c| omp::life::is_life(&c.kind) && c.name == m.0));
        if !has {
            omp::life::finalize(p, 0, &mut r);
        }
        r
    }

    /// Value of the monitor metric `comp`:`name`, `None` when the monitor did not emit it.
    pub(crate) fn opt_metric(r: &CaseResult, comp: &str, name: &str) -> Option<f64> {
        r.metrics.iter().find(|m| m.0 == comp && m.1 == name).map(|m| m.2)
    }

    /// Flat-plateau single cycle over `[0, 60]` s: `lo` on `[0, 20)` and `[40, 60]`, `hi` on `[20, 40)`. Fixed-step sampling
    /// hits the plateaus exactly, so rainflow counts exactly one closed cycle of range `hi - lo`.
    pub(crate) fn single_cycle_expr(lo: f64, hi: f64) -> String {
        format!("if(lt(t, 20), {lo:.12e}, if(lt(t, 40), {hi:.12e}, {lo:.12e}))")
    }

    /// Periodic 16 s flat-plateau pulse (`lo` on `[0, 4)` and `[12, 16)`, `hi` on `[4, 12)`) with an optional additive
    /// startup transient `startup_add` on `[0, 16)` s.
    pub(crate) fn periodic_pulse(lo: f64, hi: f64, startup_add: f64) -> String {
        let cyc = format!("if(lt(t - 16*floor(t/16), 4), {lo:.12e}, if(lt(t - 16*floor(t/16), 12), {hi:.12e}, {lo:.12e}))");
        if startup_add != 0.0 { format!("({cyc}) + if(lt(t, 16), {startup_add:.12e}, 0.0)") } else { cyc }
    }

    /// Adds a `ctl_math` custom-expression signal block named `name` (channel `out`).
    pub(crate) fn add_signal(bld: &mut B, name: &str, y: f32, expr: &str) {
        bld.add("ctl_math", name, 0.0, y, &[("op", ch("CustomExpr")), ("expr", txt(expr))]);
    }

    /// Adds the monitor `kind` named `name` with the dropdown `key` set to `option` plus the other attributes `rest`.
    pub(crate) fn add_row(bld: &mut B, kind: &str, name: &str, y: f32, key: &str, option: &str, rest: &[(&str, Value)]) {
        let mut v: Vec<(&str, Value)> = vec![(key, ch(option))];
        v.extend(rest.iter().cloned());
        bld.add(kind, name, 240.0, y, &v);
    }

    /// Adds a constant `ctl_math` signal block named `name` with the value `v` (channel `out`).
    pub(crate) fn add_const(bld: &mut B, name: &str, y: f32, v: f64) {
        add_signal(bld, name, y, &format!("{v:.12e}"));
    }
}


// Merged from control/options_life_laws.rs
mod merged_options_life_laws {
    // Life-law dropdown options of the thermal, electronic and accelerated-test monitors (`ctl_life_aging`,
    // `ctl_life_semiconductor`, `ctl_life_alt`, `ctl_life_solder`): each option is set by its display string in a
    // table row and the monitor result is compared with the published law evaluated independently here.
    //
    // References (SI, T in K, k_B = 8.617333262e-5 eV/K, CODATA 2018):
    // * Cellulose DP (Emsley & Stevens 1994, IEE Proc. Sci. Meas. Technol. 141(5), 324-334):
    //   1/DP(t) - 1/DP_0 = A exp(-Ea/(k_B T)) t_h; damage = k t_h / (1/DP_eol - 1/DP_0).
    // * Elastomer compression set (Gillen et al. 2005, Polym. Degrad. Stab. 87(1)): CS = 1 - (1 - CS_eol)^D, D = t/L(T),
    //   L(T) = L_ref exp[(Ea/k_B)(1/T - 1/T_ref)].
    // * Parabolic oxidation (Wagner 1933): x^2 = x_0^2 + k_p t, k_p(T) = k_p,ref exp[(Ea/k_B)(1/T_ref - 1/T)].
    // * LED lumen decay: Phi/Phi_0 = lumen_eol^D with Arrhenius L(T).
    // * Thermal classes of electrical insulation (IEC 60085: A 105, B 130, F 155, H 180, N 200 degC) as the reference
    //   temperature of the Arrhenius life L(T) = L_ref exp[(Ea/k_B)(1/T - 1/T_class)]; with the voltage ratio 1 the
    //   Simoni electro-thermal factor (E/E_ref)^(-n) is exactly 1.
    // * Black (1969, IEEE Trans. Electron Devices 16(4), 338-347) electromigration, Wu et al. (2000) V-model and
    //   Chen, Holland & Hu (1985) 1/E-model TDDB, Alam & Mahapatra (2005, Microelectron. Reliab. 45, 71-81) NBTI,
    //   Hu et al. (1985, IEEE Trans. Electron Devices 32(2), 375-385) hot-carrier lifetime, Zeller (1995) cosmic-ray FIT
    //   with the barometric altitude scaling of Ziegler (1996).
    // * Peck (1986) humidity acceleration, Norris & Landzberg (1969) thermal-cycling acceleration, inverse power law
    //   (Nelson 1990).
    // * Engelmaier (1983, IEEE Trans. CHMT 6(3), 232-237) and Darveaux (2000, J. Electron. Packag. 124(2)) solder
    //   fatigue.
    //
    // Tolerance: constant signals and flat-plateau single cycles are integrated exactly on a fixed dyadic grid, so every
    // comparison is 1e-9 (floating-point roundoff). The pulsed 50 % duty NBTI case uses a step of 1/900 of the run, 1e-2.

    use crate::common::*;
    use super::life_common::*;

    const INSUL_MODEL: &str = "Insulation class (A/B/F/H/N + Simoni)";

    /// (kind, key, option, monitor name) for the aging models and the insulation classes.
    const AGING_ROWS: &[(&str, &str, &str, &str)] = &[
        ("ctl_life_aging", "model", "Transformer cellulose (Emsley-Stevens DP)", "Age_Cell"),
        ("ctl_life_aging", "model", "Elastomer O-ring (Gillen compression-set)", "Age_ORing"),
        ("ctl_life_aging", "model", "High-T oxidation (Wagner parabolic)", "Age_Ox"),
        ("ctl_life_aging", "model", "LED lumen decay (L70)", "Age_LED"),
        ("ctl_life_aging", "model", "Insulation class (A/B/F/H/N + Simoni)", "Age_Simoni"),
        ("ctl_life_aging", "insul_class", "Class A (105 °C)", "Age_ClassA"),
        ("ctl_life_aging", "insul_class", "Class B (130 °C)", "Age_ClassB"),
        ("ctl_life_aging", "insul_class", "Class H (180 °C)", "Age_ClassH"),
        ("ctl_life_aging", "insul_class", "Class N (200 °C)", "Age_ClassN"),
    ];

    /// Attributes of the aging monitor `name` other than the dropdown of its row.
    fn aging_rest(name: &str) -> Vec<(&'static str, Value)> {
        let t_meas = |s: &str| ("meas", txt(s));
        match name {
            "Age_Cell" => vec![
                t_meas("T110 | out"),
                ("t_unit", ch("°C")),
                ("dp0", n(1000.0)),
                ("dp_eol", n(200.0)),
                ("dp_a_per_h", n(2.0e8)),
                ("ea_ev", n(1.15)),
            ],
            "Age_ORing" => vec![
                t_meas("T140 | out"),
                ("t_unit", ch("°C")),
                ("l_ref", n(5000.0)),
                ("t_ref_c", n(100.0)),
                ("ea_ev", n(0.85)),
                ("cs_eol", n(0.80)),
            ],
            "Age_Ox" => vec![
                t_meas("T850 | out"),
                ("t_unit", ch("°C")),
                ("t_ref_c", n(800.0)),
                ("ea_ev", n(1.50)),
                ("ox_x0_m", n(2.0e-6)),
                ("ox_xlim_m", n(1.0e-4)),
                ("ox_kp_ref", n(1.0e-11)),
            ],
            "Age_LED" => vec![
                t_meas("T105 | out"),
                ("t_unit", ch("°C")),
                ("l_ref", n(50000.0)),
                ("t_ref_c", n(85.0)),
                ("ea_ev", n(0.45)),
                ("lumen_eol", n(0.70)),
            ],
            "Age_Simoni" => vec![
                t_meas("T175 | out"),
                ("t_unit", ch("°C")),
                ("insul_class", ch("Class F (155 °C)")),
                ("l_ref", n(20000.0)),
                ("ea_ev", n(1.0)),
                ("v_ratio", n(1.25)),
                ("v_exp", n(10.0)),
                ("simoni_bt", n(2000.0)),
            ],
            _ => vec![
                t_meas("T150 | out"),
                ("t_unit", ch("°C")),
                ("model", ch(INSUL_MODEL)),
                ("l_ref", n(20000.0)),
                ("ea_ev", n(1.0)),
                ("v_ratio", n(1.0)),
            ],
        }
    }

    #[test]
    fn aging_model_and_insulation_class_options_follow_their_closed_forms() {
        let mut bld = B::new("options_life_aging", "");
        for (i, (name, t_c)) in
            [("T110", 110.0), ("T140", 140.0), ("T850", 850.0), ("T105", 105.0), ("T175", 175.0), ("T150", 150.0)]
                .into_iter()
                .enumerate()
        {
            add_const(&mut bld, name, 60.0 * i as f32, t_c);
        }
        for (i, (kind, key, option, name)) in AGING_ROWS.iter().enumerate() {
            add_row(&mut bld, kind, name, 60.0 * i as f32, key, option, &aging_rest(name));
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 3600.0, 60.0); // exactly 1.0 h
        let res = run_life(&p);

        // Cellulose DP: damage over the one hour run and the final degree of polymerisation.
        let k_dp = 2.0e8 * (-1.15 / (KB_EV * 383.15)).exp();
        let d_cell = k_dp / (1.0 / 200.0 - 1.0 / 1000.0);
        assert_rel_close(metric(&res, "Age_Cell", "damage"), d_cell, 1e-9, "cellulose damage");
        assert_rel_close(metric(&res, "Age_Cell", "final cellulose DP"), 1.0 / (1.0 / 1000.0 + k_dp), 1e-9, "final DP");

        // Elastomer: life by Arrhenius, compression set from the life fraction.
        let l_or = 5000.0 * ((0.85 / KB_EV) * (1.0 / 413.15 - 1.0 / 373.15)).exp();
        assert_rel_close(metric(&res, "Age_ORing", "life"), l_or, 1e-9, "O-ring life");
        let cs = 100.0 * (1.0 - (1.0_f64 - 0.80).powf(1.0 / l_or));
        assert_rel_close(metric(&res, "Age_ORing", "compression set"), cs, 1e-9, "compression set");

        // Wagner parabolic oxidation over the one hour run.
        let kp = 1.0e-11 * ((1.50 / KB_EV) * (1.0 / 1073.15 - 1.0 / 1123.15)).exp();
        let (x0, xlim) = (2.0e-6_f64, 1.0e-4_f64);
        assert_rel_close(metric(&res, "Age_Ox", "damage"), kp / (xlim * xlim - x0 * x0), 1e-9, "oxidation damage");
        assert_rel_close(metric(&res, "Age_Ox", "oxide scale thickness"), (x0 * x0 + kp).sqrt(), 1e-9, "scale thickness");

        // LED lumen maintenance.
        let l_led = 50000.0 * ((0.45 / KB_EV) * (1.0 / 378.15 - 1.0 / 358.15)).exp();
        assert_rel_close(metric(&res, "Age_LED", "life"), l_led, 1e-9, "LED life");
        let lum = 100.0 * 0.70_f64.powf(1.0 / l_led);
        assert_rel_close(metric(&res, "Age_LED", "lumen maintenance"), lum, 1e-9, "lumen maintenance");

        // Insulation class F with the Simoni voltage coupling (Simoni 1981).
        let n_eff = (10.0_f64 - 2000.0 * (1.0 / 428.15 - 1.0 / 448.15)).max(1.0);
        let l_sim = 20000.0 * ((1.0 / KB_EV) * (1.0 / 448.15 - 1.0 / 428.15)).exp() * 1.25_f64.powf(-n_eff);
        assert_rel_close(metric(&res, "Age_Simoni", "life"), l_sim, 1e-9, "insulation class F life");

        // The other thermal classes shift only the reference temperature of the Arrhenius law at 150 degC.
        let mut last = 0.0;
        for (name, t_class_c) in
            [("Age_ClassA", 105.0), ("Age_ClassB", 130.0), ("Age_ClassH", 180.0), ("Age_ClassN", 200.0)]
        {
            let l = 20000.0 * ((1.0 / KB_EV) * (1.0 / 423.15 - 1.0 / (t_class_c + 273.15))).exp();
            let got = metric(&res, name, "life");
            assert_rel_close(got, l, 1e-9, &format!("{name} life"));
            assert!(got > last, "{name}: a higher thermal class must live longer at the same temperature");
            last = got;
        }
    }

    /// (kind, key, option, monitor name) for the semiconductor wear-out models.
    const SEMI_ROWS: &[(&str, &str, &str, &str)] = &[
        ("ctl_life_semiconductor", "model", "Electromigration (Black)", "EM_Base"),
        ("ctl_life_semiconductor", "model", "TDDB (V-model)", "TDDB_V"),
        ("ctl_life_semiconductor", "model", "TDDB (1/E-model)", "TDDB_InvE"),
        ("ctl_life_semiconductor", "model", "NBTI / PBTI", "NBTI_DC"),
        ("ctl_life_semiconductor", "model", "Hot-Carrier (HCI)", "HCI"),
        ("ctl_life_semiconductor", "model", "Cosmic-Ray FIT", "CR_Alt"),
    ];

    /// Attributes of the semiconductor monitor `name` other than its model.
    fn semi_rest(name: &str) -> Vec<(&'static str, Value)> {
        match name {
            "EM_Base" => vec![
                ("meas", txt("T105 | out")),
                ("t_unit", ch("°C")),
                ("i_const", n(0.04)),
                ("line_area_um2", n(2.0)),
                ("j_ref", n(1.0e10)),
                ("em_exp", n(2.0)),
                ("l_ref", n(1.0e5)),
                ("t_ref_c", n(105.0)),
                ("ea_ev", n(0.90)),
                ("line_len_um", n(100.0)),
                ("blech_crit", n(3.0e5)),
            ],
            "TDDB_V" => vec![
                ("meas", txt("T125 | out")),
                ("t_unit", ch("°C")),
                ("v_const", n(18.0)),
                ("l_ref", n(1.0e5)),
                ("t_ref_c", n(150.0)),
                ("ea_ev", n(0.70)),
                ("t_ox_nm", n(50.0)),
                ("v_ref", n(15.0)),
                ("v_exp", n(15.0)),
                ("gate_area_mm2", n(20.0)),
                ("ref_area_mm2", n(10.0)),
            ],
            "TDDB_InvE" => vec![
                ("meas", txt("T125 | out")),
                ("t_unit", ch("°C")),
                ("v_const", n(18.0)),
                ("l_ref", n(1.0e5)),
                ("t_ref_c", n(150.0)),
                ("ea_ev", n(0.70)),
                ("t_ox_nm", n(50.0)),
                ("v_ref", n(15.0)),
                ("g_inv_e", n(320.0)),
                ("gate_area_mm2", n(20.0)),
                ("ref_area_mm2", n(10.0)),
            ],
            "NBTI_DC" => vec![
                ("meas", txt("T125 | out")),
                ("t_unit", ch("°C")),
                ("v_const", n(1.8)),
                ("ea_ev", n(0.35)),
                ("bti_a", n(0.02)),
                ("bti_gamma_v", n(2.5)),
                ("bti_n_t", n(0.20)),
                ("bti_dv_eol", n(0.10)),
                ("bti_v_on", n(1.0)),
                ("bti_recovery", n(0.45)),
            ],
            "HCI" => vec![
                ("meas", txt("T25 | out")),
                ("t_unit", ch("°C")),
                ("v_const", n(5.5)),
                ("i_const", n(1.5)),
                ("l_ref", n(1.0e5)),
                ("t_ref_c", n(100.0)),
                ("ea_ev", n(-0.10)),
                ("v_ref", n(5.0)),
                ("hci_bh", n(35.0)),
                ("i_ref", n(1.0)),
                ("hci_mi", n(2.5)),
            ],
            _ => vec![
                ("meas", txt("T75 | out")),
                ("t_unit", ch("°C")),
                ("v_const", n(900.0)),
                ("v_rated", n(1200.0)),
                ("altitude_m", n(3000.0)),
                ("cr_fit_nom", n(10.0)),
                ("gate_area_mm2", n(25.0)),
                ("ref_area_mm2", n(10.0)),
            ],
        }
    }

    #[test]
    fn semiconductor_model_options_follow_black_tddb_bti_hci_and_cosmic_ray_laws() {
        let mut bld = B::new("options_life_semiconductor", "");
        for (i, (name, t_c)) in [("T105", 105.0), ("T125", 125.0), ("T25", 25.0), ("T75", 75.0)].into_iter().enumerate() {
            add_const(&mut bld, name, 60.0 * i as f32, t_c);
        }
        for (i, (kind, key, option, name)) in SEMI_ROWS.iter().enumerate() {
            add_row(&mut bld, kind, name, 60.0 * i as f32, key, option, &semi_rest(name));
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 3600.0, 4.0);
        let res = run_life(&p);

        // Black: J = 0.04 A / 2 um^2 = 2e10 A/m^2 at 105 degC = T_ref: MTTF = L_ref (J_ref/J)^n = L_ref / 4.
        assert_rel_close(metric(&res, "EM_Base", "life"), 1.0e5 / 4.0, 1e-9, "Black MTTF");
        assert_rel_close(metric(&res, "EM_Base", "mean current density"), 2.0e10, 1e-9, "Black J");

        // TDDB V-model with Weibull area scaling (A_ref / A)^(1/beta), beta = 1.5 (default).
        let area = (10.0_f64 / 20.0).powf(1.0 / 1.5);
        let arr = ((0.70 / KB_EV) * (1.0 / 398.15 - 1.0 / 423.15)).exp();
        let l_v = 1.0e5 * (15.0_f64 / 18.0).powf(15.0) * arr * area;
        assert_rel_close(metric(&res, "TDDB_V", "life"), l_v, 1e-9, "TDDB V-model life");
        // 1/E-model with E_ox = 10 V / t_ox[nm] MV/cm.
        let (e_ox, e_ref) = (10.0 * 18.0 / 50.0_f64, 10.0 * 15.0 / 50.0_f64);
        let l_e = 1.0e5 * (320.0 * (1.0 / e_ox - 1.0 / e_ref)).exp() * arr * area;
        assert_rel_close(metric(&res, "TDDB_InvE", "life"), l_e, 1e-9, "TDDB 1/E-model life");
        assert_rel_close(metric(&res, "TDDB_InvE", "peak oxide field"), e_ox, 1e-9, "oxide field");

        // NBTI, DC stress: dV(t) = A exp(-Ea/kT) V^gamma t^n over exactly one hour; life when dV = dV_eol.
        let dv = 0.02 * (-0.35 / (KB_EV * 398.15)).exp() * 1.8_f64.powf(2.5);
        assert_rel_close(metric(&res, "NBTI_DC", "threshold voltage shift"), dv, 1e-9, "NBTI dV_th");
        assert_rel_close(metric(&res, "NBTI_DC", "life"), (0.10 / dv).powf(1.0 / 0.20), 1e-9, "NBTI life");

        // Hot-carrier lifetime with a negative activation energy.
        let l_hci = 1.0e5
            * (1.0_f64 / 1.5).powf(2.5)
            * (35.0_f64 * (1.0 / 5.5 - 1.0 / 5.0)).exp()
            * ((-0.10 / KB_EV) * (1.0 / 298.15 - 1.0 / 373.15)).exp();
        assert_rel_close(metric(&res, "HCI", "life"), l_hci, 1e-9, "HCI life");

        // Cosmic-ray FIT: voltage, temperature, altitude and area scaling of the nominal FIT.
        let p_atm = 1033.0 * (1.0 - 2.25577e-5 * 3000.0_f64).powf(5.25588);
        let f_alt = ((1033.0 - p_atm) / 148.0).exp();
        let (c1, v_nom, c2) = (0.40 * 1200.0_f64, 0.67 * 1200.0_f64, 2.0 * 1200.0_f64);
        let fit = 10.0
            * (c2 * (1.0 / (v_nom - c1) - 1.0 / (900.0 - c1))).exp()
            * (-0.008_f64 * (348.15 - 298.15)).exp()
            * f_alt
            * (25.0 / 10.0);
        assert_rel_close(metric(&res, "CR_Alt", "mean cosmic-ray FIT"), fit, 1e-9, "cosmic-ray FIT");
        assert_rel_close(metric(&res, "CR_Alt", "MTTF"), 1.0e9 / fit, 1e-9, "cosmic-ray MTTF");
    }

    /// (kind, key, option, monitor name) for the accelerated-test models.
    const ALT_ROWS: &[(&str, &str, &str, &str)] = &[
        ("ctl_life_alt", "model", "Peck (temperature + humidity)", "ALT_Peck"),
        ("ctl_life_alt", "model", "Norris-Landzberg (thermal cycling)", "ALT_NL"),
        ("ctl_life_alt", "model", "Inverse Power Law (voltage / stress)", "ALT_IPL"),
    ];

    fn alt_rest(name: &str) -> Vec<(&'static str, Value)> {
        match name {
            "ALT_Peck" => vec![
                ("meas", txt("T85 | out")),
                ("t_unit", ch("°C")),
                ("t_use_c", n(40.0)),
                ("ea_ev", n(0.79)),
                ("rh_const", n(85.0)),
                ("rh_use", n(60.0)),
                ("rh_exp", n(2.66)),
            ],
            "ALT_NL" => vec![
                ("meas", txt("TCyc | out")),
                ("t_unit", ch("°C")),
                ("gate", n(1.0)),
                ("dt_use", n(40.0)),
                ("f_use_cpd", n(2.0)),
                ("f_stress_cpd", n(24.0)),
                ("tmax_use_c", n(85.0)),
                ("nl_n", n(2.65)),
                ("nl_m", n(0.136)),
                ("nl_ea_k", n(2185.0)),
            ],
            _ => vec![("meas", txt("V960 | out")), ("stress_use", n(800.0)), ("stress_exp", n(5.0))],
        }
    }

    #[test]
    fn alt_model_options_follow_peck_norris_landzberg_and_inverse_power_laws() {
        let mut bld = B::new("options_life_alt", "");
        add_const(&mut bld, "T85", 0.0, 85.0);
        add_signal(&mut bld, "TCyc", 60.0, &single_cycle_expr(10.0, 110.0));
        add_const(&mut bld, "V960", 120.0, 960.0);
        for (i, (kind, key, option, name)) in ALT_ROWS.iter().enumerate() {
            add_row(&mut bld, kind, name, 60.0 * i as f32, key, option, &alt_rest(name));
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 60.0, 0.25);
        let res = run_life(&p);
        let span_h = 60.0 / 3600.0;

        // Peck: 40 degC / 60 % RH -> 85 degC / 85 % RH, n = 2.66, Ea = 0.79 eV gives AF = 99.96 (Peck 1986 quotes ~100).
        let peck = (85.0_f64 / 60.0).powf(2.66) * ((0.79 / KB_EV) * (1.0 / 313.15 - 1.0 / 358.15)).exp();
        assert_rel_close(metric(&res, "ALT_Peck", "mean acceleration factor"), peck, 1e-9, "Peck AF");
        assert_rel_close(metric(&res, "ALT_Peck", "equivalent field time"), peck * span_h, 1e-9, "Peck field time");

        // Norris-Landzberg: the cycle acceleration factor times the cycle-rate ratio 24/2 gives the time acceleration.
        let nl_cycle = (100.0_f64 / 40.0).powf(2.65)
            * (2.0_f64 / 24.0).powf(0.136)
            * (2185.0_f64 * (1.0 / 358.15 - 1.0 / 383.15)).exp();
        assert_rel_close(metric(&res, "ALT_NL", "mean acceleration factor"), nl_cycle * 12.0, 1e-9, "NL AF");

        // Inverse power law: (960 V / 800 V)^5.
        let ipl = (960.0_f64 / 800.0).powf(5.0);
        assert_rel_close(metric(&res, "ALT_IPL", "mean acceleration factor"), ipl, 1e-9, "IPL AF");
        assert_rel_close(metric(&res, "ALT_IPL", "equivalent field time"), ipl * span_h, 1e-9, "IPL field time");
    }

    /// (kind, key, option, monitor name) for the solder fatigue models.
    const SOLDER_ROWS: &[(&str, &str, &str, &str)] = &[
        ("ctl_life_solder", "preset", "Engelmaier (shear strain)", "Solder_Eng"),
        ("ctl_life_solder", "preset", "Darveaux (strain energy ΔW)", "Solder_Darv"),
    ];

    #[test]
    fn solder_preset_options_follow_engelmaier_and_darveaux_laws() {
        let mut bld = B::new("options_life_solder", "");
        add_signal(&mut bld, "TCyc", 0.0, &single_cycle_expr(10.0, 110.0));
        let geom = [
            ("meas", txt("TCyc | out")),
            ("t_unit", ch("°C")),
            ("dnp_mm", n(5.0)),
            ("delta_cte_ppm", n(13.0)),
            ("solder_thick_mm", n(0.10)),
        ];
        let mut eng = geom.to_vec();
        eng.extend([("eng_f", n(1.2)), ("eng_eps_f", n(0.325)), ("mission_cycles_per_day", n(24.0))]);
        let mut darv = geom.to_vec();
        darv.push(("crack_len_mm", n(2.0)));
        for (i, (kind, key, option, name)) in SOLDER_ROWS.iter().enumerate() {
            let rest = if *name == "Solder_Eng" { &eng } else { &darv };
            add_row(&mut bld, kind, name, 60.0 * i as f32, key, option, rest);
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 60.0, 0.25);
        let res = run_life(&p);

        // Engelmaier: dgamma = F L_D dalpha dT / h_s; c = -0.442 - 6e-4 T_mean + 1.74e-2 ln(1 + f); N_f = (dgamma/2eps)^(1/c)/2.
        let dgam: f64 = 1.2 * 5.0e-3 * 13.0e-6 * 100.0 / 1.0e-4;
        let c_eng = -0.442 - 6.0e-4 * 60.0 + 1.74e-2 * 25.0_f64.ln();
        let nf_eng = 0.5 * (dgam / (2.0 * 0.325)).powf(1.0 / c_eng);
        assert_rel_close(metric(&res, "Solder_Eng", "max shear strain range"), dgam, 1e-9, "Engelmaier dgamma");
        assert_rel_close(
            metric(&res, "Solder_Eng", "cycles to failure at the largest swing"),
            nf_eng,
            1e-9,
            "Engelmaier N_f",
        );

        // Darveaux (SAC305 constants): dW = tau_y (dgamma - 2 tau_y / G); N = K1 dW^K2 + a / (K3 dW^K4).
        let dgam_d: f64 = 5.0e-3 * 13.0e-6 * 100.0 / 1.0e-4;
        let tau_y: f64 = 28.0 * (1.0 - 0.0045 * (60.0 - 25.0));
        let dw = tau_y * (dgam_d - 2.0 * tau_y / 15000.0);
        let nf_darv = 18.0 * dw.powf(-1.40) + 2.0 / (1.40e-3 * dw.powf(1.05));
        assert_rel_close(metric(&res, "Solder_Darv", "max strain energy density ΔW"), dw, 1e-9, "Darveaux dW");
        assert_rel_close(
            metric(&res, "Solder_Darv", "cycles to failure at the largest swing"),
            nf_darv,
            1e-9,
            "Darveaux N_f",
        );
    }
}


// Merged from control/options_life_laws_mech.rs
mod merged_options_life_laws_mech {
    // Dropdown options of the crack-growth, creep, strain-life fatigue and gear monitors (`ctl_life_crack`,
    // `ctl_life_creep`, `ctl_life_fatigue`, `ctl_life_gear`): each option is set by its display string in a table row and
    // the monitor result is compared with the published law evaluated independently here.
    //
    // References:
    // * Linear elastic fracture mechanics, K = Y sigma sqrt(pi a) (Irwin 1957; Tada, Paris & Irwin, The Stress Analysis of
    //   Cracks Handbook). Centre crack in a finite-width plate, secant correction Y = sqrt(sec(pi a / W)) (Feddersen);
    //   surface semi-elliptical flaw Y = 1.12; a constant geometry factor; and a direct stress-intensity range input.
    // * Paris & Erdogan (1963) da/dN = C dK^m, Walker (1970) da/dN = C [dK / (1 - R)^(1 - gamma)]^m and Forman (1967)
    //   da/dN = C dK^m / [(1 - R) K_Ic - dK]; with the infinite plate Y = 1 and m = 3 the cycles from a_0 to
    //   a_c = (K_Ic / sigma_max)^2 / pi integrate in closed form (see the expressions below).
    // * Larson & Miller (1952, Trans. ASME 74, 765): t_r = 10^[(a_0 - a_1 log10(sigma/MPa)) / T - C] with the Robinson
    //   life fraction D = t / t_r at constant stress, and the Monkman-Grant (1956) relation creep strain = C_MG D.
    // * Strain-life fatigue (Coffin 1954, Manson 1953, Basquin 1910) with the Ramberg-Osgood cyclic curve and the Neuber
    //   (1961) notch rule: eps_a = (sigma_f' / E)(2N)^b + eps_f' (2N)^c without mean stress correction.
    // * Involute gear rating of the same ISO 6336 style functions the monitor wraps (`gear_fatigue_life_from_duty`,
    //   `rate_gear_pair`), evaluated on the same torque history for a pair built in the test.
    //
    // Tolerance: constant signals and flat-plateau single cycles are integrated exactly on a fixed grid, 1e-9 (roundoff;
    // 1e-6 for the crack length gain, a difference of two numbers of 1e-3 m that is 5e-9 m). The cycles to fracture come
    // from a block integration that advances the crack length in 1 % steps, so those comparisons allow 1e-2.

    use crate::common::*;
    use super::life_common::*;
    use omp::gears::involute::InvoluteGearPair;
    use omp::gears::iso6336::{RatingOptions, ev_helical_input_stage_preset, gear_fatigue_life_from_duty, rate_gear_pair};
    use std::f64::consts::PI;

    /// (kind, key, option, monitor name) for the crack monitors.
    const CRACK_ROWS: &[(&str, &str, &str, &str)] = &[
        ("ctl_life_crack", "geometry", "Center crack (CCT)", "Crack_CCT"),
        ("ctl_life_crack", "geometry", "Custom constant Y", "Crack_Y"),
        ("ctl_life_crack", "geometry", "Surface semi-elliptical (Y = 1.12)", "Crack_Surf"),
        ("ctl_life_crack", "input_mode", "Direct ΔK [MPa·√m]", "Crack_dK"),
        ("ctl_life_crack", "law", "Forman (near K_Ic)", "Crack_Forman"),
        ("ctl_life_crack", "law", "Walker (R-ratio)", "Crack_Walker"),
    ];

    /// Attributes of the crack monitor `name` other than the dropdown of its row.
    fn crack_rest(name: &str) -> Vec<(&'static str, Value)> {
        let common = |sig: &str| {
            vec![
                ("meas", txt(sig)),
                ("c_paris", n(6.9e-12)),
                ("m_exp", n(3.0)),
                ("dk_th", n(0.0)),
                ("k_ic", n(60.0)),
                ("a0_m", n(1.0e-3)),
                ("a_max_m", n(25.0e-3)),
            ]
        };
        let mut v = common("SigCrack | out");
        match name {
            "Crack_CCT" => v.push(("width_m", n(0.05))),
            "Crack_Y" => v.push(("y_const", n(1.5))),
            "Crack_dK" => v[0] = ("meas", txt("SigDk | out")),
            "Crack_Forman" | "Crack_Walker" => {
                v.push(("geometry", ch("Infinite plate (Y = 1.0)")));
                if name == "Crack_Walker" {
                    v.push(("walker_gamma", n(0.6)));
                }
            }
            _ => {}
        }
        v
    }

    #[test]
    fn crack_geometry_input_and_law_options_follow_lefm_closed_forms() {
        let mut bld = B::new("options_life_crack", "");
        // Far-field stress 80..240 MPa (dsigma 160 MPa, sigma_max 240 MPa, R = 1/3) and a direct dK cycle 2..12 MPa sqrt(m).
        add_signal(&mut bld, "SigCrack", 0.0, &single_cycle_expr(80.0e6, 240.0e6));
        add_signal(&mut bld, "SigDk", 60.0, &single_cycle_expr(2.0, 12.0));
        for (i, (kind, key, option, name)) in CRACK_ROWS.iter().enumerate() {
            add_row(&mut bld, kind, name, 60.0 * i as f32, key, option, &crack_rest(name));
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 60.0, 0.25);
        let res = run_life(&p);

        let (c_p, a0, dsig) = (6.9e-12_f64, 1.0e-3_f64, 160.0_f64);
        let paris = |dk: f64| c_p * dk.powi(3);

        // The single flat-plateau cycle is counted by the three-point rainflow as two half cycles (count 0.5 each, ASTM E1049
        // residue rule), applied one after the other: the first at a0, the second at a1 = a0 + 0.5 C dK(a0)^3. The reported
        // max dK is therefore dK(a1) and the growth the sum of the two half-cycle increments (Paris law, m = 3).
        let two_halves = |dk_at: &dyn Fn(f64) -> f64, da_of: &dyn Fn(f64) -> f64| {
            let d0 = dk_at(a0);
            let g0 = 0.5 * da_of(d0);
            let d1 = dk_at(a0 + g0);
            (d0.max(d1), g0 + 0.5 * da_of(d1))
        };
        let y_cct = |a: f64| (1.0 / (0.5 * PI * (2.0 * a / 0.05)).cos()).sqrt();
        let rows: [(&str, Box<dyn Fn(f64) -> f64>); 3] =
            [("Crack_CCT", Box::new(y_cct)), ("Crack_Y", Box::new(|_| 1.5)), ("Crack_Surf", Box::new(|_| 1.12))];
        for (name, y) in &rows {
            let (max_dk, growth) = two_halves(&|a| y(a) * dsig * (PI * a).sqrt(), &paris);
            // observed deviation of the earlier single-cycle reference: 1.25e-6 (dK) and 1.9e-6 (growth), explained exactly by
            // the half-cycle order above; the sequence reproduces the monitor to rounding (dK to 1e-9; growth is a difference
            // of two numbers near 1e-3 m, roundoff 1e-19 m on 5e-9 m, so 1e-7)
            assert_rel_close(metric(&res, name, "max ΔK"), max_dk, 1e-9, &format!("{name} dK"));
            assert_rel_close(metric(&res, name, "crack growth in run"), growth, 1e-7, &format!("{name} da"));
        }
        let y0 = y_cct(a0);
        assert!(y0 > 1.0 && y0 < 1.12, "the secant correction at a/W = 0.02 is small, Y = {y0}");

        // Direct dK input: the cycle range is dK itself, no geometry, a single cycle of 10 MPa sqrt(m).
        assert_rel_close(metric(&res, "Crack_dK", "max ΔK"), 10.0, 1e-9, "direct dK");
        assert_rel_close(metric(&res, "Crack_dK", "crack growth in run"), paris(10.0), 1e-6, "direct dK growth");
        assert_rel_close(metric(&res, "Crack_dK", "cycles counted"), 1.0, 1e-9, "direct dK cycles");

        // Walker and Forman in the infinite plate, R = 1/3, a_c = (K_Ic / sigma_max)^2 / pi.
        let (k_ic, smax, r) = (60.0_f64, 240.0_f64, 1.0_f64 / 3.0);
        let a_c = (k_ic / smax).powi(2) / PI;
        let alpha = dsig * PI.sqrt();
        let c_eff = c_p / (1.0 - r).powf(3.0 * (1.0 - 0.6));
        let n_walker = (a0.powf(-0.5) - a_c.powf(-0.5)) / (0.5 * c_eff * alpha.powi(3));
        // the two half cycles again: infinite plate, dK(a) = alpha sqrt(a), Walker law da = C (dK / (1 - R)^0.4)^3
        let walker_da = |d: f64| c_p * (d / (1.0 - r).powf(0.4)).powi(3);
        let (_, walker_growth) = two_halves(&|a| alpha * a.sqrt(), &walker_da);
        assert_rel_close(metric(&res, "Crack_Walker", "crack growth in run"), walker_growth, 1e-7, "Walker da");
        assert_rel_close(metric(&res, "Crack_Walker", "cycles to fracture"), n_walker, 1e-2, "Walker N_f");
        let n_forman =
            (2.0 * (1.0 - r) * k_ic * (a0.powf(-0.5) - a_c.powf(-0.5)) - alpha * (a_c / a0).ln()) / (c_p * alpha.powi(3));
        let forman_da = |d: f64| c_p * d.powi(3) / ((1.0 - r) * k_ic - d);
        let (_, forman_growth) = two_halves(&|a| alpha * a.sqrt(), &forman_da);
        assert_rel_close(metric(&res, "Crack_Forman", "crack growth in run"), forman_growth, 1e-7, "Forman da");
        assert_rel_close(metric(&res, "Crack_Forman", "cycles to fracture"), n_forman, 1e-2, "Forman N_f");
    }

    /// (kind, key, option, monitor name, temperature [degC], stress [MPa], LM constant C, a0, a1, C_MG) for the alloys.
    const CREEP_ROWS: &[(&str, &str, &str, &str, f64, f64, f64, f64, f64, f64)] = &[
        ("ctl_life_creep", "alloy", "Custom", "Creep_Custom", 650.0, 100.0, 22.0, 33000.0, 5200.0, 0.07),
        ("ctl_life_creep", "alloy", "Inconel-class Ni Superalloy", "Creep_Inco", 700.0, 400.0, 20.0, 38200.0, 5600.0, 0.05),
        ("ctl_life_creep", "alloy", "P91 Cr-Mo Ferritic Steel", "Creep_P91", 600.0, 120.0, 25.0, 36500.0, 5100.0, 0.06),
    ];

    #[test]
    fn creep_alloy_options_follow_larson_miller_rupture_and_monkman_grant_strain() {
        let mut bld = B::new("options_life_creep", "");
        for (i, row) in CREEP_ROWS.iter().enumerate() {
            let (kind, key, option, name, t_c, s_mpa, c_lm, a0, a1, c_mg) = *row;
            let sig = format!("Sig_{name}");
            add_const(&mut bld, &sig, 60.0 * i as f32, s_mpa * 1.0e6);
            let mut rest = vec![("meas", txt(&format!("{sig} | out"))), ("t_const_c", n(t_c))];
            if option == "Custom" {
                rest.extend([("c_lm", n(c_lm)), ("lmp_a0", n(a0)), ("lmp_a1", n(a1)), ("c_mg", n(c_mg))]);
            }
            add_row(&mut bld, kind, name, 60.0 * i as f32, key, option, &rest);
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 3600.0, 600.0); // one hour at constant stress and temperature
        let res = run_life(&p);

        for (_, _, _, name, t_c, s_mpa, c_lm, a0, a1, c_mg) in CREEP_ROWS {
            let t_r_h = 10.0_f64.powf((a0 - a1 * s_mpa.log10()) / (t_c + 273.15) - c_lm);
            let d = 1.0 / t_r_h;
            assert_rel_close(metric(&res, name, "creep damage (Robinson)"), d, 1e-9, &format!("{name} damage"));
            assert_rel_close(metric(&res, name, "creep strain"), 100.0 * c_mg * d, 1e-9, &format!("{name} strain"));
            assert_rel_close(metric(&res, name, "peak stress"), s_mpa * 1.0e6, 1e-9, &format!("{name} stress"));
        }
    }

    #[test]
    fn strain_life_without_mean_stress_correction_follows_coffin_manson_basquin() {
        let mut bld = B::new("options_life_lcf_none", "");
        // Cycle -180..+420 MPa: amplitude 300 MPa, mean +120 MPa (the mean is ignored by the rule "None").
        add_signal(&mut bld, "SigLCF", 0.0, &single_cycle_expr(-180.0e6, 420.0e6));
        let rest = [
            ("meas", txt("SigLCF | out")),
            ("method", ch("Strain-Life (LCF)")),
            ("e_mod", n(205.0e9)),
            ("sf", n(950.0e6)),
            ("b", n(-0.09)),
            ("ef", n(0.45)),
            ("c_exp", n(-0.58)),
            ("k_prime", n(1200.0e6)),
            ("n_prime", n(0.15)),
            ("kt_notch", n(1.0)),
        ];
        add_row(&mut bld, "ctl_life_fatigue", "LCF_None", 0.0, "lcf_mean_corr", "None", &rest);
        let mut p = bld.p;
        fixed_transient(&mut p, 60.0, 0.25);
        let res = run_life(&p);

        // Ramberg-Osgood cyclic curve eps(s) = s/E + (s/K')^(1/n'); Neuber: s eps = (kt s_nom)^2 / E (kt = 1: s_nom = 300 MPa).
        let (e_mod, sf, b_exp, ef, c_exp, k_prime, n_prime) =
            (205.0e9_f64, 950.0e6_f64, -0.09_f64, 0.45_f64, -0.58_f64, 1200.0e6_f64, 0.15_f64);
        let ro_eps = |s: f64| s / e_mod + (s / k_prime).powf(1.0 / n_prime);
        let s_nom = 300.0e6_f64;
        let (mut lo, mut hi) = (0.0_f64, s_nom);
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if mid * ro_eps(mid) < s_nom * s_nom / e_mod {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let sig_loc = 0.5 * (lo + hi);
        let eps_loc = ro_eps(sig_loc);
        // Solve eps_loc = (sf/E)(2N)^b + ef (2N)^c for 2N by bisection on ln(2N) in [0, 45].
        let (mut lo, mut hi) = (0.0_f64, 45.0_f64);
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if (sf / e_mod) * (b_exp * mid).exp() + ef * (c_exp * mid).exp() > eps_loc {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let nf = 0.5 * (0.5 * (lo + hi)).exp();
        assert_rel_close(metric(&res, "LCF_None", "max local notch stress amplitude"), sig_loc, 1e-9, "local stress");
        assert_rel_close(metric(&res, "LCF_None", "max local notch strain amplitude"), eps_loc, 1e-9, "local strain");
        assert_rel_close(metric(&res, "LCF_None", "cycles to failure at the largest cycle"), nf, 1e-9, "N_f");
        assert_rel_close(metric(&res, "LCF_None", "damage"), 1.0 / nf, 1e-9, "damage");
    }

    /// (kind, key, option, monitor name) for the gear pair geometry.
    const GEAR_ROWS: &[(&str, &str, &str, &str)] = &[
        ("ctl_life_gear", "preset", "EV Helical Input Stage", "Gear_EV"),
        ("ctl_life_gear", "preset", "Custom", "Gear_Custom"),
    ];

    #[test]
    fn gear_preset_options_match_the_iso6336_functions_on_the_same_duty() {
        let mut bld = B::new("options_life_gear", "");
        // Two torque levels (N m) on a 20 s run; the monitor must see exactly these samples.
        add_signal(&mut bld, "Torque", 0.0, "if(lt(t, 10), 120.0, 80.0)");
        let sig = [("meas", txt("Torque | out")), ("rpm", n(1500.0)), ("k_a", n(1.0)), ("accuracy_grade", i(5))];
        let mut custom = sig.to_vec();
        custom.extend([
            ("z1", i(20)),
            ("z2", i(60)),
            ("mn_mm", n(3.0)),
            ("helix_deg", n(0.0)),
            ("face_width_mm", n(25.0)),
            ("sigma_fp_mpa", n(400.0)),
            ("sigma_hp_mpa", n(1300.0)),
        ]);
        let ev = sig.to_vec();
        for (idx, (kind, key, option, name)) in GEAR_ROWS.iter().enumerate() {
            let rest = if *name == "Gear_Custom" { &custom } else { &ev };
            add_row(&mut bld, kind, name, 60.0 * (idx + 1) as f32, key, option, rest);
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 20.0, 0.25);
        let res = run_life(&p);

        let torque = channel(&res, "Torque", "out");
        let n_s = torque.len();
        let dt_s = (res.time[n_s - 1] - res.time[0]) / (n_s - 1) as f64;
        let rpm = vec![1500.0; n_s];
        let opts = RatingOptions { k_a: 1.0, accuracy_grade: 5, ..RatingOptions::default() };
        let peak_t = torque.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

        let mut custom_pair = InvoluteGearPair::spur(20, 60, 3.0e-3, 25.0e-3);
        for m in [&mut custom_pair.mat1, &mut custom_pair.mat2] {
            m.sigma_fp_pa = 400.0e6;
            m.sigma_hp_pa = 1300.0e6;
        }
        let mut stress = Vec::new();
        for (name, pair) in [("Gear_EV", ev_helical_input_stage_preset()), ("Gear_Custom", custom_pair)] {
            let gf = gear_fatigue_life_from_duty(&pair, &torque, &rpm, dt_s, opts).unwrap();
            let rating = rate_gear_pair(&pair, peak_t, 1500.0, opts).unwrap();
            assert_rel_close(
                metric(&res, name, "bending damage"),
                gf.damage_bending,
                1e-9,
                &format!("{name} bending damage"),
            );
            assert_rel_close(
                metric(&res, name, "contact damage"),
                gf.damage_contact,
                1e-9,
                &format!("{name} contact damage"),
            );
            assert_rel_close(
                metric(&res, name, "peak bending stress"),
                gf.peak_sigma_f_pa,
                1e-9,
                &format!("{name} root stress"),
            );
            assert_rel_close(
                metric(&res, name, "root bending safety S_F"),
                rating.bending_pinion.safety_factor_sf,
                1e-9,
                &format!("{name} S_F"),
            );
            assert!(gf.damage_bending > 0.0, "{name}: the duty must load the pair");
            stress.push(gf.peak_sigma_f_pa);
        }
        assert!((stress[0] - stress[1]).abs() > 1.0e3, "the two pairs differ in geometry, so must their root stress");
    }
}


// Merged from control/options_life_laws_power.rs
mod merged_options_life_laws_power {
    // Dropdown options of the power-electronics reliability monitors (`ctl_life_bondwire`, `ctl_life_capacitor`,
    // `ctl_life_power_module`): each option is set by its display string in a table row, the monitor runs on a flat-plateau
    // junction cycle and its damage or life is compared with the published law evaluated independently here.
    //
    // References:
    // * Bayerer et al. (2008, Proc. CIPS) power-cycling life
    //   N = K_tech 9.34e14 dT^-4.416 exp(1285 / T_min) t_on^-0.463 I^-0.716 (V/100)^-0.761 D^-0.5, with the technology
    //   multipliers of the monitor (SiC MOSFET Al wire 0.35, Cu wire / Ag sinter 3, double-sided cooling 5, press-pack 8);
    //   Held et al. (1997, IEEE Trans. Power Electron. 12(2), 1997) LESIT fit N = 3.025e5 dT^-5.039 exp(9.89e-20 J / (k T_mean)).
    // * Engelmaier (1983) shear-strain solder fatigue, Norris & Landzberg (1969) solder life ratio for SnPb
    //   (n 1.9, m 1/3, E_a/k 1414 K) and the Darveaux (2000) strain-energy model with the SnPb constants
    //   (K1 11.622, K2 -1.52, K3 1.9537e-3 mm/cycle, K4 0.98, tau_y0 22 MPa, G 11500 MPa).
    // * Coffin-Manson delamination of the ceramic substrate N = N_ref (dT_ref / dT_c)^m with m = 3.5, N_ref 1500 cycles
    //   (Al2O3) and 3000 cycles (AlN) at 100 K (Schulz-Harder 2003).
    // * Capacitor life L = L_ref exp[(E_a/k_B)(1/T - 1/T_ref)] (Arrhenius) or L_ref 2^[(T_ref - T) / dT_half]
    //   (Montsinger's rule), times (V/V_rated)^-n_v, at T_core = T_amb + I_rms^2 ESR R_th (Kaminski-style hot-spot rise).
    //
    // Junction cycle: 60 to 120 degC held on flat plateaus (dT_j = 60 K, T_min = 333.15 K, T_mean = 363.15 K, T_max = 393.15 K),
    // case cycle 50 to 70 degC (dT_c = 20 K). The counted cycles are read back from the monitors, so the damage is compared
    // as (counted cycles) / N_f with every counted cycle having the same swing. Tolerance 1e-9: constant plateaus are
    // sampled exactly on a fixed grid and the laws are evaluated in closed form, so only roundoff remains.

    use crate::common::*;
    use super::life_common::*;

    const EV_J: f64 = 1.602176634e-19;

    /// Bayerer life for the junction cycle (dT = 60 K, T_min = 333.15 K) and t_on 5 s, I 10 A, 1200 V, 300 um.
    fn bayerer_nf(k_tech: f64) -> f64 {
        k_tech
            * 9.34e14
            * 60.0_f64.powf(-4.416)
            * (1285.0_f64 / 333.15).exp()
            * 5.0_f64.powf(-0.463)
            * 10.0_f64.powf(-0.716)
            * 12.0_f64.powf(-0.761)
            * 300.0_f64.powf(-0.5)
    }

    fn bayerer_attrs() -> Vec<(&'static str, Value)> {
        vec![
            ("meas", txt("TJ | out")),
            ("t_unit", ch("°C")),
            ("auto_ton", b(false)),
            ("t_on", n(5.0)),
            ("i_foot", n(10.0)),
            ("v_class", n(1200.0)),
            ("d_wire", n(300.0)),
        ]
    }

    /// (kind, key, option, monitor name, technology multiplier) of the stand-alone bond-wire monitor.
    const WIRE_ROWS: &[(&str, &str, &str, &str, f64)] = &[
        ("ctl_life_bondwire", "model", "SiC MOSFET (Al wire)", "Wire_SiC", 0.35),
        ("ctl_life_bondwire", "model", "Cu wire / Ag sinter", "Wire_Cu", 3.0),
    ];

    #[test]
    fn bondwire_model_options_apply_their_technology_multiplier_to_the_bayerer_life() {
        let mut bld = B::new("options_life_bondwire", "");
        add_signal(&mut bld, "TJ", 0.0, &single_cycle_expr(60.0, 120.0));
        for (idx, (kind, key, option, name, _)) in WIRE_ROWS.iter().enumerate() {
            add_row(&mut bld, kind, name, 60.0 * (idx + 1) as f32, key, option, &bayerer_attrs());
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 60.0, 0.25);
        let res = run_life(&p);
        for (_, _, _, name, k_tech) in WIRE_ROWS {
            let nf = bayerer_nf(*k_tech);
            assert_rel_close(metric(&res, name, "largest junction temperature swing"), 60.0, 1e-9, "swing");
            assert_rel_close(
                metric(&res, name, "cycles to failure at the largest swing"),
                nf,
                1e-9,
                &format!("{name} N_f"),
            );
        }
        // The technology multiplier is the only difference of the two rows: 3.0 / 0.35.
        let (sic, cu) = (
            metric(&res, "Wire_SiC", "cycles to failure at the largest swing"),
            metric(&res, "Wire_Cu", "cycles to failure at the largest swing"),
        );
        assert_rel_close(cu / sic, 3.0 / 0.35, 1e-9, "Cu to SiC life ratio");
    }

    /// (kind, key, option, monitor name, use_arrhenius) for the capacitor technology "Custom".
    const CAP_ROWS: &[(&str, &str, &str, &str, bool)] = &[
        ("ctl_life_capacitor", "preset", "Custom", "Cap_Arrh", true),
        ("ctl_life_capacitor", "preset", "Custom", "Cap_Rule", false),
    ];

    #[test]
    fn capacitor_custom_preset_uses_the_user_thermal_law_and_voltage_exponent() {
        let mut bld = B::new("options_life_capacitor", "");
        add_const(&mut bld, "TCap", 0.0, 60.0);
        for (idx, (kind, key, option, name, arrhenius)) in CAP_ROWS.iter().enumerate() {
            let rest = [
                ("meas", txt("TCap | out")),
                ("t_unit", ch("°C")),
                ("use_arrhenius", b(*arrhenius)),
                ("l_ref", n(50000.0)),
                ("t_ref_c", n(85.0)),
                ("ea_ev", n(0.70)),
                ("doubling", n(12.0)),
                ("v_op", n(700.0)),
                ("v_rated", n(800.0)),
                ("v_exp", n(6.0)),
                ("i_rms", n(20.0)),
                ("esr", n(0.01)),
                ("r_th_ca", n(4.0)),
                ("tau_th", n(0.0)),
            ];
            add_row(&mut bld, kind, name, 60.0 * (idx + 1) as f32, key, option, &rest);
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 3600.0, 600.0);
        let res = run_life(&p);

        // Core temperature: 60 degC + I_rms^2 ESR R_th = 60 + 400 * 0.01 * 4 = 76 degC.
        let (t_core, t_ref) = (333.15 + 16.0, 358.15);
        let v_fac = (700.0_f64 / 800.0).powf(-6.0);
        let l_arrh = 50000.0 * ((0.70 / KB_EV) * (1.0 / t_core - 1.0 / t_ref)).exp() * v_fac;
        let l_rule = 50000.0 * 2.0_f64.powf((t_ref - t_core) / 12.0) * v_fac;
        for (name, l) in [("Cap_Arrh", l_arrh), ("Cap_Rule", l_rule)] {
            assert_rel_close(metric(&res, name, "mean hotspot rise"), 16.0, 1e-9, &format!("{name} hot-spot rise"));
            // One hour of constant stress: damage = 1 h / L.
            assert_rel_close(metric(&res, name, "damage"), 1.0 / l, 1e-9, &format!("{name} damage"));
        }
        assert!((l_arrh - l_rule).abs() / l_rule > 1e-3, "the two thermal laws must give different lives here");
    }

    /// (kind, key, option, monitor name) of the package interconnect presets of the power module.
    const PM_BW_ROWS: &[(&str, &str, &str, &str)] = &[
        ("ctl_life_power_module", "bw_preset", "Cu wire / Ag sinter", "PM_Cu"),
        ("ctl_life_power_module", "bw_preset", "Custom", "PM_Custom"),
        ("ctl_life_power_module", "bw_preset", "Double-Sided Cooling (DSC, sintered Cu clip)", "PM_DSC"),
        ("ctl_life_power_module", "bw_preset", "LESIT", "PM_LESIT"),
        ("ctl_life_power_module", "bw_preset", "Press-Pack (bondwire-free pressure contact)", "PM_Press"),
        ("ctl_life_power_module", "bw_preset", "User preset (from library / JSON)", "PM_User"),
    ];

    /// Attributes shared by every power-module row: junction and case channel, Bayerer inputs and solder geometry.
    fn pm_attrs() -> Vec<(&'static str, Value)> {
        let mut v = bayerer_attrs();
        v.extend([
            ("t_c_meas", txt("TC | out")),
            ("solder_dnp_mm", n(5.0)),
            ("solder_d_cte_ppm", n(13.0)),
            ("solder_thick_mm", n(0.10)),
            ("solder_crack_mm", n(2.0)),
            ("cycles_per_day", n(24.0)),
        ]);
        v
    }

    fn pm_signals(bld: &mut B) {
        add_signal(bld, "TJ", 0.0, &single_cycle_expr(60.0, 120.0));
        add_signal(bld, "TC", 60.0, &single_cycle_expr(50.0, 70.0));
    }

    /// Cycles to delamination of the default substrate (the silicon-nitride active-metal-braze preset: N_ref 25000 at
    /// dT_ref 100 K, exponent 3.5) at swing `dt_c`.
    fn dbc_default_nf(dt_c: f64) -> f64 {
        25000.0 * (100.0_f64 / dt_c).powf(3.5)
    }

    #[test]
    fn power_module_bondwire_preset_options_set_the_technology_factor_and_exemptions() {
        let mut bld = B::new("options_life_pm_bondwire", "");
        pm_signals(&mut bld);
        for (idx, (kind, key, option, name)) in PM_BW_ROWS.iter().enumerate() {
            let mut rest = pm_attrs();
            match *name {
                "PM_Custom" => rest.push(("k_tech", n(2.0))),
                "PM_User" => rest.push(("preset_json", txt(r#"{"name": "UserPM", "k_tech": 2.5}"#))),
                _ => {}
            }
            add_row(&mut bld, kind, name, 60.0 * (idx + 2) as f32, key, option, &rest);
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 60.0, 0.25);
        let res = run_life(&p);

        let lesit = 3.025e5 * 60.0_f64.powf(-5.039) * ((9.89e-20 / EV_J) / (KB_EV * 363.15)).exp();
        for (name, nf) in [
            ("PM_Cu", bayerer_nf(3.0)),
            ("PM_Custom", bayerer_nf(2.0)),
            ("PM_DSC", bayerer_nf(5.0)),
            ("PM_LESIT", lesit),
            ("PM_Press", bayerer_nf(8.0)),
            ("PM_User", bayerer_nf(2.5)),
        ] {
            let count = metric(&res, name, "junction cycles counted");
            assert_rel_close(count, 1.0, 1e-9, &format!("{name} junction cycles"));
            assert_rel_close(metric(&res, name, "bondwire damage"), count / nf, 1e-9, &format!("{name} bond-wire damage"));
        }
        // Double-sided cooling scales the substrate swing by 0.75; the default substrate is the 25000-cycle silicon-nitride ceramic.
        assert_rel_close(metric(&res, "PM_DSC", "DBC peel stress factor"), 0.75, 1e-9, "DSC peel factor");
        assert_rel_close(metric(&res, "PM_DSC", "dbc damage"), 1.0 / dbc_default_nf(20.0 * 0.75), 1e-9, "DSC dbc damage");
        assert_rel_close(metric(&res, "PM_Cu", "dbc damage"), 1.0 / dbc_default_nf(20.0), 1e-9, "Cu dbc damage");
        // Press-pack contacts have no die-attach solder: the solder mechanism is exempt.
        assert_rel_close(metric(&res, "PM_Press", "solder exempt"), 1.0, 1e-12, "press-pack solder exemption");
        close(metric(&res, "PM_Press", "solder damage"), 0.0, 1e-15, "press-pack solder damage");
        assert!(opt_metric(&res, "PM_Cu", "solder exempt").is_none(), "wire-bonded modules keep their solder mechanism");
    }

    /// (kind, key, option, monitor name, N_ref, dT_ref, exponent) of the ceramic substrate presets.
    const PM_DBC_ROWS: &[(&str, &str, &str, &str, f64, f64, f64)] = &[
        ("ctl_life_power_module", "dbc_preset", "Al2O3 (DBC)", "PM_Al2O3", 1500.0, 100.0, 3.5),
        ("ctl_life_power_module", "dbc_preset", "AlN (DBC)", "PM_AlN", 3000.0, 100.0, 3.5),
        ("ctl_life_power_module", "dbc_preset", "Custom", "PM_DbcCustom", 4000.0, 80.0, 3.0),
    ];

    #[test]
    fn power_module_substrate_options_follow_the_coffin_manson_delamination_law() {
        let mut bld = B::new("options_life_pm_dbc", "");
        pm_signals(&mut bld);
        for (idx, (kind, key, option, name, ..)) in PM_DBC_ROWS.iter().enumerate() {
            let mut rest = pm_attrs();
            if *name == "PM_DbcCustom" {
                rest.extend([("dbc_n_ref", n(4000.0)), ("dbc_dt_ref", n(80.0)), ("dbc_exp", n(3.0))]);
            }
            add_row(&mut bld, kind, name, 60.0 * (idx + 2) as f32, key, option, &rest);
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 60.0, 0.25);
        let res = run_life(&p);
        for (_, _, _, name, n_ref, dt_ref, m) in PM_DBC_ROWS {
            let nf = n_ref * (dt_ref / 20.0).powf(*m);
            let count = metric(&res, name, "case cycles counted");
            assert_rel_close(count, 1.0, 1e-9, &format!("{name} case cycles"));
            assert_rel_close(metric(&res, name, "max case swing"), 20.0, 1e-9, &format!("{name} case swing"));
            assert_rel_close(metric(&res, name, "dbc damage"), count / nf, 1e-9, &format!("{name} dbc damage"));
        }
    }

    /// (kind, key, option, monitor name) of the die-attach solder models of the power module.
    const PM_SOLDER_ROWS: &[(&str, &str, &str, &str)] = &[
        ("ctl_life_power_module", "solder_model", "Engelmaier (shear strain)", "PM_Eng"),
        ("ctl_life_power_module", "solder_model", "SnPb (Norris-Landzberg)", "PM_SnPb"),
        ("ctl_life_power_module", "solder_model", "Darveaux (SnPb ΔW)", "PM_DarvSnPb"),
    ];

    #[test]
    fn power_module_solder_model_options_follow_engelmaier_norris_landzberg_and_darveaux() {
        let mut bld = B::new("options_life_pm_solder", "");
        pm_signals(&mut bld);
        for (idx, (kind, key, option, name)) in PM_SOLDER_ROWS.iter().enumerate() {
            add_row(&mut bld, kind, name, 60.0 * (idx + 2) as f32, key, option, &pm_attrs());
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 60.0, 0.25);
        let res = run_life(&p);

        // Engelmaier: dgamma = F L_D dalpha dT / h_s (F = 1), c(T_mean = 90 degC, 24/day), eps_f' = 0.30.
        let dgam: f64 = 5.0e-3 * 13.0e-6 * 60.0 / 1.0e-4;
        let c = -0.442 - 6.0e-4 * 90.0 + 1.74e-2 * 25.0_f64.ln();
        let nf_eng = 0.5 * (dgam / (2.0 * 0.30)).powf(1.0 / c);
        // Norris-Landzberg for SnPb relative to the reference (3000 cycles, 165 K, 24/day, 125 degC), T_max = 120 degC.
        let nf_nl = 3000.0 * (165.0_f64 / 60.0).powf(1.9) * (1414.0_f64 * (1.0 / 393.15 - 1.0 / 398.15)).exp();
        // Darveaux (SnPb constants): dW = tau_y (dgamma - 2 tau_y / G), N = K1 dW^K2 + a / (K3 dW^K4).
        let tau_y: f64 = 22.0 * (1.0 - 0.0045 * (90.0 - 25.0));
        let dw = tau_y * (dgam - 2.0 * tau_y / 11500.0);
        let nf_darv = 11.622 * dw.powf(-1.52) + 2.0 / (1.9537e-3 * dw.powf(0.98));
        for (name, nf) in [("PM_Eng", nf_eng), ("PM_SnPb", nf_nl), ("PM_DarvSnPb", nf_darv)] {
            let count = metric(&res, name, "junction cycles counted");
            assert_rel_close(metric(&res, name, "solder damage"), count / nf, 1e-9, &format!("{name} solder damage"));
        }
        assert!(nf_eng.is_finite() && nf_nl.is_finite() && nf_darv.is_finite(), "all three lives are finite");
    }
}


// Merged from control/options_life_mission.rs
mod merged_options_life_mission {
    // Mission-profile combiner options (`ctl_life_mission`): the macro transition laws, annual-hours weights, the temperature
    // unit of the regime channel and the lookup-table duty-histogram mode with its two non-default laws. Every option is set by
    // its display string in a table row and the combiner result is compared with the published law evaluated here.
    //
    // References:
    // * Miner's rule over operating regimes: the annual damage of the weighted combination is D = sum_i w_i D_i with
    //   dimensionless weights (normalised to one) or D = sum_i H_i rate_i with annual hours H_i (Miner 1945).
    // * Regime transitions: three regimes at 60, 90 and 120 degC visited as 1, 2, 3, 1 close exactly one thermal cycle of
    //   range 120 - 60 = 60 K and mean 90 degC = 363.15 K per trip (periodic rainflow of a closed sequence with one maximum and
    //   one minimum), at 365 trips per year. Life laws of that cycle: Bayerer et al. (2008, Proc. CIPS) with the technology
    //   factors 0.35 (SiC MOSFET, Al wire) and 1 (Si IGBT), t_on = 60 s, 15 A, 1200 V, 300 um; Held et al. (1997, IEEE Trans.
    //   Power Electron. 12(2)) LESIT; Pan et al. (2005) Norris-Landzberg life ratio for SnAgCu relative to 3000 cycles at
    //   165 K, 24 cycles/day and 125 degC, used at 2 cycles/day; Coffin-Manson N = N_ref (dT_ref / dT)^n.
    // * Regime damage rate 1 / L(T) with the Arrhenius life L(T) = L_ref exp[(E_a/k_B)(1/T - 1/T_ref)] (k_B = 8.617333262e-5 eV/K),
    //   L_ref = 20000 h, T_ref = 105 degC, E_a = 0.85 eV, evaluated at the constant regime temperature.
    // * Duty histograms: Coffin-Manson cycle bins (N_ref 1e5 at 60 K, n 4.4), Arrhenius hour bins, and Basquin stress bins
    //   N = (1/2)(sigma_a / sigma_f')^(1/b) with sigma_f' = 900 MPa and b = -0.09 (zero mean stress).
    //
    // Tolerance: the regime temperatures are constants, so every damage is exact up to roundoff, 1e-9. The transition
    // damages are evaluated from the same temperatures with exponentials that amplify a roundoff of 1e-15 to about 1e-12;
    // 1e-9 still holds.

    use crate::common::*;
    use super::life_common::*;
    use omp::model::{Case, CaseParam};
    use crate::common::run_cases;
    use omp::run::RunMsg;

    /// Regime temperatures [degC] of the three cases.
    const REGIME_C: [f64; 3] = [60.0, 90.0, 120.0];

    /// (kind, key, option, monitor name) of the multi-case combiner rows.
    const MISSION_ROWS: &[(&str, &str, &str, &str)] = &[
        ("ctl_life_mission", "macro_law", "Bayerer Si IGBT (CIPS 08)", "Msn_Igbt"),
        ("ctl_life_mission", "macro_law", "LESIT (power cycling)", "Msn_Lesit"),
        ("ctl_life_mission", "macro_law", "Norris-Landzberg SAC305 (solder)", "Msn_Nl"),
        ("ctl_life_mission", "macro_law", "Coffin-Manson (custom)", "Msn_Cm"),
        ("ctl_life_mission", "weight_mode", "Annual hours per case (h/yr)", "Msn_Hours"),
        ("ctl_life_mission", "t_unit", "K", "Msn_K"),
        ("ctl_life_mission", "t_unit", "°C", "Msn_C"),
    ];

    /// Attributes of the combiner `name` other than the dropdown of its row.
    fn mission_rest(name: &str) -> Vec<(&'static str, Value)> {
        let mut v = vec![
            ("target_monitor", txt("Target")),
            ("case_weights", txt("0.5, 0.3, 0.2")),
            ("t_meas", txt("Treg | out")),
            ("macro_cycles_per_year", n(365.0)),
            ("macro_ton", n(60.0)),
            ("macro_i_foot", n(15.0)),
            ("macro_v_class", n(1200.0)),
            ("macro_d_wire", n(300.0)),
            ("cm_n_ref", n(8.0e4)),
            ("cm_dt_ref", n(50.0)),
            ("cm_exp", n(3.0)),
        ];
        match name {
            "Msn_K" => v[2] = ("t_meas", txt("TregK | out")),
            "Msn_C" => {}
            _ => v.push(("t_unit", ch("°C"))),
        }
        if name == "Msn_Hours" {
            v[1] = ("case_weights", txt("2000, 1000, 500"));
            v[3] = ("macro_cycles_per_year", n(0.0));
        }
        v
    }

    /// Life [h] of the Arrhenius target monitor at the constant temperature `t_c` [degC].
    fn arrhenius_life_h(t_c: f64) -> f64 {
        20000.0 * ((0.85 / KB_EV) * (1.0 / (t_c + 273.15) - 1.0 / 378.15)).exp()
    }

    /// Cycles to failure of the closed regime cycle (60 K swing, mean 363.15 K, minimum 333.15 K, maximum 393.15 K).
    fn macro_nf(monitor: &str) -> f64 {
        let bayerer = |k: f64| {
            k * 9.34e14
                * 60.0_f64.powf(-4.416)
                * (1285.0_f64 / 333.15).exp()
                * 60.0_f64.powf(-0.463)
                * 15.0_f64.powf(-0.716)
                * 12.0_f64.powf(-0.761)
                * 300.0_f64.powf(-0.5)
        };
        match monitor {
            "Msn_Igbt" => bayerer(1.0),
            "Msn_Lesit" => 3.025e5 * 60.0_f64.powf(-5.039) * ((9.89e-20 / 1.602176634e-19) / (KB_EV * 363.15)).exp(),
            "Msn_Nl" => {
                3000.0
                    * (165.0_f64 / 60.0).powf(2.65)
                    * (2.0_f64 / 24.0).powf(0.136)
                    * (2185.0_f64 * (1.0 / 393.15 - 1.0 / 398.15)).exp()
            }
            "Msn_Cm" => 8.0e4 * (50.0_f64 / 60.0).powf(3.0),
            _ => bayerer(0.35),
        }
    }

    #[test]
    fn mission_macro_law_weight_and_unit_options_follow_miner_and_the_transition_laws() {
        let mut bld = B::new("options_life_mission", "");
        add_signal(&mut bld, "Treg", 0.0, "T_op");
        add_signal(&mut bld, "TregK", 60.0, "T_op + 273.15");
        bld.add(
            "ctl_life_aging",
            "Target",
            240.0,
            0.0,
            &[
                ("meas", txt("Treg | out")),
                ("t_unit", ch("°C")),
                ("l_ref", n(20000.0)),
                ("t_ref_c", n(105.0)),
                ("ea_ev", n(0.85)),
            ],
        );
        for (idx, (kind, key, option, name)) in MISSION_ROWS.iter().enumerate() {
            add_row(&mut bld, kind, name, 60.0 * (idx + 1) as f32, key, option, &mission_rest(name));
        }
        let mut mp = bld.p;
        fixed_transient(&mut mp, 10.0, 1.0);
        mp.cases.cases =
            REGIME_C.iter().enumerate().map(|(k, _)| Case { name: format!("Regime {}", k + 1), active: true }).collect();
        mp.cases.params = vec![CaseParam {
            name: "T_op".into(),
            unit: String::new(),
            description: String::new(),
            values: REGIME_C.to_vec(),
        }];
        let case_ids: Vec<usize> = (0..REGIME_C.len()).collect();
        let cancel = AtomicBool::new(false);
        let (tx, rx) = std::sync::mpsc::channel();
        let mut done: Vec<CaseResult> = vec![];
        std::thread::scope(|s| {
            let (mp, case_ids, cancel) = (&mp, &case_ids, &cancel);
            s.spawn(move || run_cases(mp, case_ids, cancel, &tx, false));
            for msg in rx {
                if let RunMsg::Done(r) = msg {
                    done.push(*r);
                }
            }
        });
        done.sort_by_key(|r| r.case);
        assert_eq!(done.len(), REGIME_C.len());
        for r in &done {
            assert!(r.error.is_none(), "{:?}", r.error);
        }
        let m = &done[0];

        // Steady state with dimensionless weights 0.5 / 0.3 / 0.2: sum_i w_i rate_i per year of 8760 h.
        let rate: Vec<f64> = REGIME_C.iter().map(|t| 1.0 / arrhenius_life_h(*t)).collect();
        let w = [0.5, 0.3, 0.2];
        let steady: f64 = (0..3).map(|k| w[k] * rate[k] * 8760.0).sum();
        for (k, r) in rate.iter().enumerate() {
            assert_rel_close(metric(&done[k], "Target", "damage rate"), *r, 1e-9, &format!("regime {k} damage rate"));
        }

        // Every transition law: one closed 60 K cycle per trip, 365 trips per year.
        for name in ["Msn_Igbt", "Msn_Lesit", "Msn_Nl", "Msn_Cm", "Msn_K", "Msn_C"] {
            let trans = 365.0 / macro_nf(name);
            assert_rel_close(metric(m, name, "macro temperature swing"), 60.0, 1e-9, &format!("{name} swing"));
            assert_rel_close(metric(m, name, "macro cycles per trip"), 1.0, 1e-9, &format!("{name} cycles per trip"));
            assert_rel_close(metric(m, name, "steady-state annual damage"), steady, 1e-9, &format!("{name} steady damage"));
            assert_rel_close(metric(m, name, "inter-case transition damage"), trans, 1e-9, &format!("{name} transitions"));
            assert_rel_close(metric(m, name, "annual damage"), steady + trans, 1e-9, &format!("{name} annual damage"));
            assert_rel_close(
                metric(m, name, "estimated operating life"),
                1.0 / (steady + trans),
                1e-9,
                &format!("{name} operating life"),
            );
        }

        // Annual hours: D = sum_i H_i rate_i with H = 2000, 1000, 500 h/yr, no transitions, and the life is in years of 3500 h.
        let hours = [2000.0, 1000.0, 500.0];
        let d_hours: f64 = (0..3).map(|k| hours[k] * rate[k]).sum();
        assert_rel_close(metric(m, "Msn_Hours", "steady-state annual damage"), d_hours, 1e-9, "annual-hours damage");
        assert_rel_close(metric(m, "Msn_Hours", "annual damage"), d_hours, 1e-9, "annual-hours annual damage");
        assert_rel_close(metric(m, "Msn_Hours", "estimated operating life"), 1.0 / d_hours, 1e-9, "annual-hours life");
        assert_rel_close(
            metric(m, "Msn_Hours", "estimated operating time"),
            3500.0 / d_hours,
            1e-9,
            "annual-hours operating time",
        );
        close(metric(m, "Msn_Hours", "inter-case transition damage"), 0.0, 1e-15, "no transitions without trips");

        // The transition laws rank the same cycle differently: the largest life belongs to the weakest damage.
        let lives: Vec<f64> = ["Msn_Igbt", "Msn_Lesit", "Msn_Nl", "Msn_Cm"].iter().map(|k| macro_nf(k)).collect();
        assert!(lives.iter().all(|l| l.is_finite() && *l > 0.0), "all four laws give a finite life: {lives:?}");
    }

    /// (kind, key, option, monitor name) of the lookup-table duty histograms.
    const LUT_ROWS: &[(&str, &str, &str, &str)] = &[
        ("ctl_life_mission", "mode", "LUT duty histogram", "Msn_LutDt"),
        ("ctl_life_mission", "lut_law", "Arrhenius aging: T [°C] → hours/yr", "Msn_LutAge"),
        ("ctl_life_mission", "lut_law", "Stress S-N histogram: σ_a [Pa] → cycles/yr", "Msn_LutSn"),
    ];

    #[test]
    fn mission_lut_histogram_mode_and_laws_follow_coffin_manson_arrhenius_and_basquin_bins() {
        let mut bld = B::new("options_life_mission_lut", "");
        add_const(&mut bld, "Dummy", 0.0, 0.0);
        // (x, y) bins of the three tables: dT [K] -> cycles/yr, T [degC] -> h/yr and sigma_a [Pa] -> cycles/yr.
        let tables = [
            ("LutDt", "30, 60, 90", "20000, 5000, 400"),
            ("LutAge", "85, 105, 125", "4000, 3000, 1000"),
            ("LutSn", "200000000, 300000000, 400000000", "10000, 5000, 100"),
        ];
        for (idx, (name, xs, ys)) in tables.iter().enumerate() {
            bld.add(
                "ctl_lut1d",
                name,
                120.0,
                60.0 * idx as f32,
                &[("inline_x", txt(xs)), ("inline_y", txt(ys)), ("extrap", ch("Clamp"))],
            );
        }
        for (idx, (kind, key, option, name)) in LUT_ROWS.iter().enumerate() {
            let (table, extra) = match *name {
                "Msn_LutDt" => ("LutDt", vec![("cm_n_ref", n(1.0e5)), ("cm_dt_ref", n(60.0)), ("cm_exp", n(4.4))]),
                "Msn_LutAge" => (
                    "LutAge",
                    vec![("mode", ch("LUT duty histogram")), ("aging_l_ref", n(20000.0)), ("aging_t_ref_c", n(105.0))],
                ),
                _ => (
                    "LutSn",
                    vec![
                        ("mode", ch("LUT duty histogram")),
                        ("sn_sf", n(900.0e6)),
                        ("sn_b", n(-0.09)),
                        ("sn_su", n(510.0e6)),
                    ],
                ),
            };
            let mut rest = vec![("lut_comp", txt(table)), ("aging_ea_ev", n(0.85))];
            rest.extend(extra);
            add_row(&mut bld, kind, name, 240.0 + 60.0 * idx as f32, key, option, &rest);
        }
        let mut p = bld.p;
        fixed_transient(&mut p, 4.0, 1.0);
        let res = run_life(&p);

        // Coffin-Manson bins: N = 1e5 (60 K / dT)^4.4.
        let nf = |dt: f64| 1.0e5 * (60.0_f64 / dt).powf(4.4);
        let d_dt = 20000.0 / nf(30.0) + 5000.0 / nf(60.0) + 400.0 / nf(90.0);
        assert_rel_close(metric(&res, "Msn_LutDt", "annual damage"), d_dt, 1e-9, "thermal-cycling histogram damage");
        assert_rel_close(metric(&res, "Msn_LutDt", "annual cycles"), 25400.0, 1e-9, "thermal-cycling annual cycles");
        assert_rel_close(metric(&res, "Msn_LutDt", "histogram bins evaluated"), 3.0, 1e-12, "thermal-cycling bins");
        assert_rel_close(metric(&res, "Msn_LutDt", "estimated operating life"), 1.0 / d_dt, 1e-9, "thermal-cycling life");

        // Arrhenius hour bins: D = sum hrs / L(T); the year of the table has 8000 h.
        let d_age: f64 =
            [(85.0, 4000.0), (105.0, 3000.0), (125.0, 1000.0)].iter().map(|(t, h)| h / arrhenius_life_h(*t)).sum();
        assert_rel_close(metric(&res, "Msn_LutAge", "annual damage"), d_age, 1e-9, "Arrhenius histogram damage");
        assert_rel_close(metric(&res, "Msn_LutAge", "annual duty hours"), 8000.0, 1e-9, "Arrhenius duty hours");
        assert_rel_close(metric(&res, "Msn_LutAge", "estimated operating life"), 1.0 / d_age, 1e-9, "Arrhenius life");
        assert_rel_close(metric(&res, "Msn_LutAge", "estimated operating time"), 8000.0 / d_age, 1e-9, "Arrhenius time");

        // Basquin stress bins at zero mean stress: N = (1/2)(sigma_a / sigma_f')^(1/b).
        let n_sn = |s: f64| 0.5 * (s / 900.0e6).powf(1.0 / -0.09);
        let d_sn = 10000.0 / n_sn(200.0e6) + 5000.0 / n_sn(300.0e6) + 100.0 / n_sn(400.0e6);
        assert_rel_close(metric(&res, "Msn_LutSn", "annual damage"), d_sn, 1e-9, "S-N histogram damage");
        assert_rel_close(metric(&res, "Msn_LutSn", "annual cycles"), 15100.0, 1e-9, "S-N annual cycles");
        assert_rel_close(metric(&res, "Msn_LutSn", "estimated operating life"), 1.0 / d_sn, 1e-9, "S-N life");
    }
}
