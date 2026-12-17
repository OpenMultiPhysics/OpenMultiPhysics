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

    let add_lcf = |bld: &mut B, name: &str, y: f32, kt: f64, rule: &str| {
        bld.add(
            "ctl_life_fatigue",
            name,
            240.0,
            y,
            &[
                ("meas", txt("SigLCF | out")),
                ("method", ch(METHODS[5])),
                ("e_mod", n(205.0e9)),
                ("sf", n(950.0e6)),
                ("b", n(-0.09)),
                ("ef", n(0.45)),
                ("c_exp", n(-0.58)),
                ("k_prime", n(1200.0e6)),
                ("n_prime", n(0.15)),
                ("kt_notch", n(kt)),
                ("lcf_mean_corr", ch(rule)),
            ],
        );
    };
    add_lcf(&mut bld, "LCF_None", 0.0, 1.0, LCF_MEAN_RULES[0]);
    add_lcf(&mut bld, "LCF_Morrow", 60.0, 1.0, LCF_MEAN_RULES[1]);
    add_lcf(&mut bld, "LCF_SWT", 120.0, 1.0, LCF_MEAN_RULES[2]);
    add_lcf(&mut bld, "LCF_Notch_SWT", 180.0, 1.6, LCF_MEAN_RULES[2]);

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
