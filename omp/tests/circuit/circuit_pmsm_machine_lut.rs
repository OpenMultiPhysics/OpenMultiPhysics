//! Mapped-PMSM (`el_pmsm` + `MachineLut`) validation:
//!
//! 1. **Linear-LUT equivalence**: builds a [`MachineLut`] directly from the linear dq relations
//!    $$\psi_d(i_d, i_q) = \psi_f + L_d i_d, \quad \psi_q(i_d, i_q) = L_q i_q, \quad
//!      T_e(i_d, i_q) = \frac{3}{2} p (\psi_d i_q - \psi_q i_d)$$
//!    matching the preset 2.2 kW / 400 V IPM (`p = 3`, `R_s = 3.6 Ω`, `L_d = 36 mH`, `L_q = 51 mH`,
//!    `ψ_f = 0.545 Wb`) of `el_pmsm_torque_flywheel` (5 N·m step for 0.29 s on a 0.05 kg·m² flywheel,
//!    analytic coasting speed $\omega = T \Delta t / J = 29.0\text{ rad/s}$). Because $(1, i_d, i_q, i_d i_q)$
//!    lies in the bilinear interpolation space $Q_1$, the mapped-machine runtime reproduces the constant-parameter
//!    PMSM on speed, $i_d$, $i_q$, and electromagnetic torque across the full transient (relative diff < 1e-3).
//!
//! 2. **Saturating LUT + component-resolved thermal loss balance**: configures `el_pmsm` with a
//!    smoothly saturating flux map
//!    $$\psi_d(i_d, i_q) = \psi_f + L_d i_{\text{sat}} \tanh(i_d / i_{\text{sat}})
//!      - k_{\text{cross}} \frac{i_q^2}{i_{\text{sat}}^2 + i_q^2}, \quad
//!      \psi_q(i_d, i_q) = L_q i_{\text{sat}} \tanh(i_q / i_{\text{sat}})$$
//!    ($i_{\text{sat}} = 6\text{ A}$, $k_{\text{cross}} = 0.015\text{ Wb}$) and nonzero speed-scaled
//!    `stator_core_loss_w` ($\propto (\omega/\omega_{\text{ref}})^{1.6}$), `rotor_loss_w` and
//!    `winding_ac_loss_w` ($\propto (\omega/\omega_{\text{ref}})^2$) at $\omega_{\text{ref}} = 30\text{ rad/s}$,
//!    wired through its `heat` interface to an adiabatic `th_mass` ($m = 0.5\text{ kg}$,
//!    $c_p = 400\text{ J/(kg·K)}$, $C_{\text{th}} = 200\text{ J/K}$, $T_0 = 300\text{ K}$).
//!    Verifies emission of all 6 mapped-PMSM channels (`flux linkage psi_d`, `flux linkage psi_q`,
//!    `stator core loss`, `rotor loss`, `winding AC loss`, `total loss`), saturation of $\psi_q$
//!    below $L_q i_q$, exact speed-law scaling during coasting, component-loss additivity, and
//!    adiabatic first-law energy conservation $C_{\text{th}} \Delta T = \int P_{\text{total}}\,dt$
//!    within 1% (trapezoidal output quadrature across the step edges; exact sub-step integral matches
//!    within 1e-4).

use crate::common::*;
use omp::mag::link::MachineLut;

#[test]
fn pmsm_linear_lut_matches_constant_parameters() {
    // 2.2 kW / 400 V interior-magnet (generic) preset used by `el_pmsm_torque_flywheel`
    let (pp, ld, lq, psif) = (3_i32, 0.036_f64, 0.051_f64, 0.545_f64);
    let id_grid = vec![-15.0, -7.5, 0.0, 7.5, 15.0];
    let iq_grid = vec![-15.0, -7.5, 0.0, 7.5, 15.0];
    let angles_rad = vec![0.0];

    let psi_d: Vec<Vec<Vec<f64>>> = id_grid
        .iter()
        .map(|&id| iq_grid.iter().map(|_| vec![psif + ld * id]).collect())
        .collect();
    let psi_q: Vec<Vec<Vec<f64>>> = id_grid
        .iter()
        .map(|_| iq_grid.iter().map(|&iq| vec![lq * iq]).collect())
        .collect();
    let torque: Vec<Vec<Vec<f64>>> = id_grid
        .iter()
        .map(|&id| {
            iq_grid
                .iter()
                .map(|&iq| {
                    let pd = psif + ld * id;
                    let pq = lq * iq;
                    vec![1.5 * pp as f64 * (pd * iq - pq * id)]
                })
                .collect()
        })
        .collect();

    let lut = MachineLut {
        domain: "analytic_linear_pmsm".into(),
        pole_pairs: pp,
        angles_rad,
        id_grid,
        iq_grid,
        psi_d,
        psi_q,
        torque,
        stator_core_loss_w: Vec::new(),
        rotor_loss_w: Vec::new(),
        winding_ac_loss_w: Vec::new(),
        loss_ref_speed_rad_s: 0.0,
        core_loss_speed_exp: 1.6,
    };
    let lut_json = serde_json::to_string(&lut).unwrap();

    let p_const = demo_id("el_pmsm_torque_flywheel");
    let mut p_lut = p_const.clone();
    let motor_id = p_lut
        .components
        .iter()
        .find(|c| c.name == "Motor")
        .expect("Motor component")
        .id;
    p_lut.set(motor_id, "machine_lut", Value::Text(lut_json));

    let r_const = run(&p_const, 0);
    let r_lut = run(&p_lut, 0);

    // Analytic flywheel coast speed: alpha = T / J = 5 / 0.05 = 100 rad/s^2 for 0.29 s -> 29 rad/s
    let w_const = last(&r_const, "Motor", "speed");
    let w_lut = last(&r_lut, "Motor", "speed");
    assert!(rel(w_const, 29.0) < 0.01, "const speed {w_const} rad/s vs 29.0");
    assert!(rel(w_lut, 29.0) < 0.01, "LUT speed {w_lut} rad/s vs 29.0");

    // Frame-by-frame equivalence on speed, id, iq, and electromagnetic torque (< 1e-3 relative)
    for name in ["speed", "id", "iq", "electromagnetic torque"] {
        let a = channel(&r_const, "Motor", name);
        let b = channel(&r_lut, "Motor", name);
        assert_eq!(a.len(), b.len(), "channel {name} sample count mismatch");
        let peak = a.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())).max(1e-12);
        let max_abs = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        let max_rel = max_abs / peak;
        assert!(
            max_rel < 1e-3,
            "Motor | {name}: max_abs={max_abs:.3e}, peak={peak:.3e}, rel={max_rel:.3e} >= 1e-3"
        );
    }

    // Verify mapped flux-linkage channels match linear relations everywhere
    let id_ch = channel(&r_lut, "Motor", "id");
    let iq_ch = channel(&r_lut, "Motor", "iq");
    let pd_ch = channel(&r_lut, "Motor", "flux linkage psi_d");
    let pq_ch = channel(&r_lut, "Motor", "flux linkage psi_q");
    for k in 0..id_ch.len() {
        let pd_ref = psif + ld * id_ch[k];
        let pq_ref = lq * iq_ch[k];
        assert!(
            (pd_ch[k] - pd_ref).abs() < 1e-6,
            "frame {k}: psi_d={} vs {pd_ref}",
            pd_ch[k]
        );
        assert!(
            (pq_ch[k] - pq_ref).abs() < 1e-6,
            "frame {k}: psi_q={} vs {pq_ref}",
            pq_ch[k]
        );
    }
}

#[test]
fn pmsm_saturating_lut_losses_conserve_thermal_energy() {
    let (pp, ld, lq, psif) = (3_i32, 0.036_f64, 0.051_f64, 0.545_f64);
    let (i_sat, k_cross) = (6.0_f64, 0.015_f64);
    let (w_ref, alpha_core) = (30.0_f64, 1.6_f64);
    let (p_core0, p_rot0, p_ac0) = (18.0_f64, 6.0_f64, 2.0_f64);

    let grid: Vec<f64> = (0..17).map(|k| -12.0 + 1.5 * k as f64).collect();
    let id_grid = grid.clone();
    let iq_grid = grid;
    let angles_rad = vec![0.0];

    let psi_d: Vec<Vec<Vec<f64>>> = id_grid
        .iter()
        .map(|&id| {
            iq_grid
                .iter()
                .map(|&iq| {
                    let pd = psif + ld * i_sat * (id / i_sat).tanh()
                        - k_cross * (iq * iq) / (i_sat * i_sat + iq * iq);
                    vec![pd]
                })
                .collect()
        })
        .collect();
    let psi_q: Vec<Vec<Vec<f64>>> = id_grid
        .iter()
        .map(|_| {
            iq_grid
                .iter()
                .map(|&iq| vec![lq * i_sat * (iq / i_sat).tanh()])
                .collect()
        })
        .collect();
    let torque: Vec<Vec<Vec<f64>>> = id_grid
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            iq_grid
                .iter()
                .enumerate()
                .map(|(j, &iq)| vec![1.5 * pp as f64 * (psi_d[i][j][0] * iq - psi_q[i][j][0] * id)])
                .collect()
        })
        .collect();

    let stator_core_loss_w: Vec<Vec<f64>> = id_grid
        .iter()
        .map(|&id| {
            iq_grid
                .iter()
                .map(|&iq| p_core0 + 0.4 * (id * id + iq * iq))
                .collect()
        })
        .collect();
    let rotor_loss_w: Vec<Vec<f64>> = id_grid
        .iter()
        .map(|&id| {
            iq_grid
                .iter()
                .map(|&iq| p_rot0 + 0.15 * (id * id + iq * iq))
                .collect()
        })
        .collect();
    let winding_ac_loss_w: Vec<Vec<f64>> = id_grid
        .iter()
        .map(|&id| {
            iq_grid
                .iter()
                .map(|&iq| p_ac0 + 0.35 * (id * id + iq * iq))
                .collect()
        })
        .collect();

    let lut = MachineLut {
        domain: "analytic_saturating_pmsm".into(),
        pole_pairs: pp,
        angles_rad,
        id_grid,
        iq_grid,
        psi_d,
        psi_q,
        torque,
        stator_core_loss_w,
        rotor_loss_w,
        winding_ac_loss_w,
        loss_ref_speed_rad_s: w_ref,
        core_loss_speed_exp: alpha_core,
    };
    let lut_json = serde_json::to_string(&lut).unwrap();

    let mut p = demo_id("el_pmsm_torque_flywheel");
    let motor_id = p.components.iter().find(|c| c.name == "Motor").unwrap().id;
    let foc_id = p.components.iter().find(|c| c.name == "FOC").unwrap().id;

    // 12 N·m pulse drives iq ~ 4.8 A well into the saturation knee (i_sat = 6 A)
    p.set(
        foc_id,
        "ref",
        f(FnSpec::Table {
            pts: vec![
                [0.0, 0.0],
                [0.01, 0.0],
                [0.0101, 12.0],
                [0.3, 12.0],
                [0.3001, 0.0],
                [0.5, 0.0],
            ],
        }),
    );
    p.set(motor_id, "machine_lut", Value::Text(lut_json));
    p.set(motor_id, "alpha_r", n(0.0039));
    p.set(motor_id, "T_ref", n(25.0));

    // Adiabatic thermal mass: C_th = m * cp = 0.5 * 400 = 200 J/K, starting at T0 = 300 K
    let (m_th, cp_th, t0_k) = (0.5_f64, 400.0_f64, 300.0_f64);
    let c_th = m_th * cp_th;
    let mass_id = p.add("th_mass", [440.0, 280.0]);
    p.rename(mass_id, "StatorMass");
    p.set(mass_id, "mode", ch("Mass × specific heat"));
    p.set(mass_id, "m", n(m_th));
    p.set(mass_id, "cp", n(cp_th));
    p.set(mass_id, "T0", n(t0_k));
    assert!(p.connect((motor_id, "heat"), (mass_id, "node")));

    let r = run(&p, 0);

    // 1. All mapped-PMSM channels emitted and finite
    let pd = channel(&r, "Motor", "flux linkage psi_d");
    let pq = channel(&r, "Motor", "flux linkage psi_q");
    let p_cu = channel(&r, "Motor", "copper loss");
    let p_core = channel(&r, "Motor", "stator core loss");
    let p_rot = channel(&r, "Motor", "rotor loss");
    let p_ac = channel(&r, "Motor", "winding AC loss");
    let p_tot = channel(&r, "Motor", "total loss");
    let id = channel(&r, "Motor", "id");
    let iq = channel(&r, "Motor", "iq");
    let speed = channel(&r, "Motor", "speed");
    let temp = channel(&r, "StatorMass", "temperature");

    assert!(p_core.iter().cloned().fold(0.0, f64::max) > 50.0, "stator core loss too small");
    assert!(p_rot.iter().cloned().fold(0.0, f64::max) > 20.0, "rotor loss too small");
    assert!(p_ac.iter().cloned().fold(0.0, f64::max) > 10.0, "winding AC loss too small");

    // 2. Component loss additivity at every frame
    for k in 0..p_tot.len() {
        let sum = p_cu[k] + p_core[k] + p_rot[k] + p_ac[k];
        assert!(
            (p_tot[k] - sum).abs() < 1e-9,
            "frame {k}: total loss {} != sum {sum}",
            p_tot[k]
        );
    }

    // 3. Magnetic saturation under load (t = 0.2 s): psi_q noticeably below linear L_q * iq
    let k_load = index_at_time(&r.time, 0.2);
    assert!(iq[k_load] > 4.0, "expected load iq > 4 A, got {}", iq[k_load]);
    let pq_linear = lq * iq[k_load];
    assert!(
        pq[k_load] < 0.90 * pq_linear,
        "expected saturated psi_q={} < 0.90 * L_q*iq={pq_linear}",
        pq[k_load]
    );
    let samp_load = lut.eval(id[k_load], iq[k_load], 0.0);
    assert!(
        (pd[k_load] - samp_load.psi[0]).abs() < 1e-6,
        "psi_d at t=0.2 s: {} vs LUT {}",
        pd[k_load],
        samp_load.psi[0]
    );
    assert!(
        (pq[k_load] - samp_load.psi[1]).abs() < 1e-6,
        "psi_q at t=0.2 s: {} vs LUT {}",
        pq[k_load],
        samp_load.psi[1]
    );

    // 4. Analytic speed-law scaling during no-load coasting (t = 0.5 s, id ~ iq ~ 0)
    let w_end = *speed.last().unwrap();
    let ratio = w_end.abs() / w_ref;
    let core_ref = p_core0 * ratio.powf(alpha_core);
    let rot_ref = p_rot0 * ratio * ratio;
    let ac_ref = p_ac0 * ratio * ratio;
    assert!(
        rel(*p_core.last().unwrap(), core_ref) < 1e-4,
        "coasting core loss {} vs {core_ref} W",
        p_core.last().unwrap()
    );
    assert!(
        rel(*p_rot.last().unwrap(), rot_ref) < 1e-4,
        "coasting rotor loss {} vs {rot_ref} W",
        p_rot.last().unwrap()
    );
    assert!(
        rel(*p_ac.last().unwrap(), ac_ref) < 1e-4,
        "coasting winding AC loss {} vs {ac_ref} W",
        p_ac.last().unwrap()
    );

    // 5. Adiabatic thermal energy balance: C_th * (T_end - T_0) = integral P_total dt
    let e_trap: f64 = r
        .time
        .windows(2)
        .zip(p_tot.windows(2))
        .map(|(tw, pw)| 0.5 * (pw[0] + pw[1]) * (tw[1] - tw[0]))
        .sum();
    let e_mass = c_th * (temp.last().unwrap() - temp[0]);
    assert!(e_mass > 50.0, "expected substantial thermal energy rise, got {e_mass} J");
    // Trapezoidal quadrature over out_dt = 2 ms across the 0.1 ms torque step edges contributes ~0.15% error
    assert!(
        rel(e_mass, e_trap) < 0.01,
        "adiabatic energy balance: C_th*dT={e_mass:.4} J vs int P_total dt={e_trap:.4} J (rel={:.4})",
        rel(e_mass, e_trap)
    );
    // Exact sub-step energy accumulation reported via average heat dissipation matches C_th * dT
    let e_substep = metric(&r, "Motor", "average heat dissipation") * (*r.time.last().unwrap());
    assert!(
        rel(e_mass, e_substep) < 1e-4,
        "sub-step heat conservation: C_th*dT={e_mass:.6} J vs avg_heat*t_end={e_substep:.6} J"
    );
}
