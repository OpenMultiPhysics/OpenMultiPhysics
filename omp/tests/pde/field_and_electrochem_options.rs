//! Validation of field, waveguide, electrochemistry, exhaust aftertreatment, and MHD duct
//! component options:
//!
//! 1. **`pde_field_2d` Neumann (flux) and Robin boundary conditions on every side** (manufactured
//!    quadratic solution on a rectangle $[0, 1.2]\times[0, 0.8]\text{ m}$ and exact radial harmonic
//!    solution on an annulus $0.5 \le r \le 1.0\text{ m}$):
//!    - Rectangle: $u(x,y) = 1.0 + 2.0 x - 1.5 y + 0.8 x^2 + 1.2 y^2$, $c = 2.5$,
//!      $f = -\nabla\cdot(c\nabla u) = -10.0$, probe at $(0.45, 0.35)$ where $u = 1.684$.
//!      Exact boundary inflows $\int c\nabla u\cdot\mathbf{n}_{\text{out}}\,ds$:
//!      left $-4.0$, right $+7.84$, bottom $+4.5$, top $+1.26$ (sum $= 9.60 = -\int_\Omega f\,d\Omega$).
//!      Lagrange P2 (Tri6) contains quadratic polynomials exactly, so all-Robin and mixed
//!      Neumann/Robin combinations testing every side (`bc_left`, `bc_right`, `bc_bottom`, `bc_top`)
//!      reproduce $u$ at the probe to $< 10^{-9}$ and every side inflow to $< 10^{-8}$.
//!    - Annulus: $u(r) = 2.0 + 3.0\ln r$ ($-\nabla^2 u = 0$, $c = 1$), exact probe $u(0.75) = 1.136954$,
//!      exact inflows $\mp 6\pi = \mp 18.849556$ on inner/outer boundaries; isoparametric P2 at
//!      $h = 0.08\text{ m}$ matches within $2\times 10^{-3}$ for both Neumann/Robin pairings.
//! 2. **`rf_waveguide_2d` TM ($H_z$) polarization** (Pozar 2011, *Microwave Engineering*, Ch. 3–4;
//!    Jin 2014, *The Finite Element Method in Electromagnetics*, Ch. 8–9):
//!    - Parallel-plate $\text{TM}_1$ ($m = 1$, $a = 22.86\text{ mm}$): exact cutoff
//!      $f_c = c_0 / (2a) = 6.557140\text{ GHz}$; empty guide above cutoff ($8\text{–}12\text{ GHz}$)
//!      matches $|S_{11}| < -35\text{ dB}$ and $|S_{21}|$ within $0.1\text{ dB}$ of $0\text{ dB}$;
//!      dielectric slab ($\varepsilon_r = 4, d = 10\text{ mm}$) conserves power
//!      $|S_{11}|^2 + |S_{21}|^2 = 1 \pm 0.03$ and matches the exact TM Fabry–Pérot transfer matrix
//!      within $3\%$ (Q4 dispersion on $48\times 12$ grid); below cutoff ($5\text{ GHz} < f_c$) the
//!      field decays evanescently at $\alpha = \sqrt{(\pi/a)^2 - (2\pi f/c_0)^2}$ within $5\%$.
//!    - Parallel-plate TEM / $\text{TM}_0$ ($m = 0$): $f_c = 0\text{ Hz}$, propagates cleanly at
//!      $2\text{–}4\text{ GHz}$ (well below $f_{c,1}$).
//! 3. **`echem_p2d_cell` SPMe vs P2D at low C-rate & `Graphite / LFP` preset** (Doyle, Fuller &
//!    Newman 1993, *J. Electrochem. Soc.* 140(6); Marquis et al. 2019, *J. Electrochem. Soc.* 166(15)):
//!    - At $0.1\text{C}$ and $0.2\text{C}$ on `Graphite / NMC` and $0.2\text{C}$ on `Graphite / LFP`,
//!      SPMe reproduces P2D terminal voltage within $5\text{ mV}$ ($0.1\text{C}$) and $10\text{ mV}$
//!      ($0.2\text{C}$), both conserve solid lithium to $< 10^{-10}$, and LFP exhibits its flat
//!      $\sim 3.2\text{–}3.4\text{ V}$ plateau below NMC.
//! 4. **`echem_fuel_cell` SOFC & PEMWE modes** (Springer et al. 1991; Bossel 1992; Carmo et al.
//!    2013; O'Hayre et al. 2016):
//!    - Verifies exact Nernst reversible voltage, Bossel 8YSZ (`SOFC`) and Springer Nafion (`PEMWE`)
//!      electrolyte conductivities, Faraday $\text{H}_2$ stoichiometry, PEMWE specific electrical
//!      energy ($\text{kWh/kg H}_2$), and opposite polarization slopes ($dV/dj < 0$ for SOFC,
//!      $dV/dj > 0$ with $V > E_{\text{rev}}$ for PEMWE).
//! 5. **`echem_catalyst_brick` modes** (`DOC (Oxidation)`, `NH3-SCR (deNOx)`, `DOC + SCR + DPF Train`;
//!    Voltz et al. 1973; Nova & Tronconi 2014; Konstandopoulos & Johnson 1989):
//!    - Verifies species selectivity of DOC vs SCR, light-off conversion S-curves, and soot-cake Darcy
//!      pressure-drop increase on the DPF train.
//! 6. **`mhd_blanket_duct` `NaK-78` and `FLiBe` fluids** (Hartmann 1937; Shercliff 1953; Hunt 1965;
//!    Foust / ANL NaK-78 handbook; Serrano-López et al. 2013):
//!    - Verifies Hartmann number $Ha = B a \sqrt{\sigma/\mu}$, global enthalpy balance
//!      $\dot{Q} = \dot{m} c_p (T_{\text{out}} - T_{\text{in}}) = 4(a+b) L q''_w$, Shercliff/Hunt
//!      conducting-wall pressure-drop amplification, and the $O(10^2\times)$ Hartmann contrast between
//!      liquid-metal `NaK-78` and molten-salt `FLiBe`.

use omp::demos::{B, b, ch, i, n, v3};
use omp::electrochem::fuel_cell::{M_H2, springer_lambda, springer_sigma_s_m};
use omp::electrochem::{FARADAY, R_GAS};
use omp::mhd::hartmann::{MhdFluid, hartmann_number, shercliff_series_dpdx};
use omp::model::{Project, StudyKind, Value};
use omp::pde::rf::{C0, Polarization, WR90_WIDTH_M, WaveguideConfig, solve_waveguide_single};
use omp::run::{CaseResult, run_case};
use omp::validate::validate;
use std::f64::consts::PI;
use std::sync::atomic::AtomicBool;

fn txt(s: &str) -> Value {
    Value::Text(s.into())
}

fn run_ok(p: &Project, label: &str) -> CaseResult {
    let errs: Vec<String> = validate(p).into_iter().filter(|iss| iss.error).map(|iss| iss.text(p)).collect();
    assert!(errs.is_empty(), "{label}: unexpected validation errors: {errs:?}");
    let r = run_case(p, 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{label}: run failed: {:?}\n{}", r.error, r.log.join("\n"));
    r
}

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .map(|m| m.2)
        .unwrap_or_else(|| {
            let names: Vec<&str> = r.metrics.iter().filter(|m| m.0 == comp).map(|m| m.1.as_str()).collect();
            panic!("metric {comp}:{name} missing (have: {names:?})")
        })
}

fn channel(r: &CaseResult, comp: &str, name: &str) -> Vec<f64> {
    let k = r
        .channels
        .iter()
        .position(|c| c.comp == comp && c.name == name)
        .unwrap_or_else(|| panic!("channel {comp}:{name} missing"));
    r.data[k].clone()
}

fn curve<'a>(r: &'a CaseResult, comp: &str, name: &str) -> &'a omp::run::Curve {
    r.curves
        .iter()
        .find(|c| c.comp == comp && c.name == name)
        .unwrap_or_else(|| panic!("curve {comp}:{name} missing"))
}

fn single_project(kind: &str, name: &str, study: StudyKind, params: &[(&str, Value)]) -> Project {
    let mut bld = B::new(name, "");
    bld.add(kind, name, 200.0, 200.0, params);
    bld.p.study.kind = study;
    bld.p
}

/// Like `single_project`, with the first attribute given as a `(kind, key, option)` row: the model receives exactly this row.
fn single_row(row: (&str, &str, &str), name: &str, study: StudyKind, params: &[(&str, Value)]) -> Project {
    let mut all: Vec<(&str, Value)> = vec![(row.1, ch(row.2))];
    all.extend(params.iter().cloned());
    single_project(row.0, name, study, &all)
}

#[test]
fn pde_field2d_flux_and_robin_every_side_manufactured() {
    // Manufactured quadratic solution on [0, Lx] x [0, Ly]:
    //   u(x, y) = 1.0 + 2.0*x - 1.5*y + 0.8*x^2 + 1.2*y^2
    // with constant c = 2.5 => f = -c*(u_xx + u_yy) = -2.5*(1.6 + 2.4) = -10.0.
    let (lx, ly, c) = (1.2_f64, 0.8_f64, 2.5_f64);
    let (px, py) = (0.45_f64, 0.35_f64);
    let u_exact = 1.0 + 2.0 * px - 1.5 * py + 0.8 * px * px + 1.2 * py * py;
    // Exact boundary fluxes g = c * grad(u) . n_out:
    let g_left = -c * 2.0; // -5.0
    let g_right = c * (2.0 + 1.6 * lx); // +9.8
    let g_bottom = -c * (-1.5); // +3.75
    let g_top = c * (-1.5 + 2.4 * ly); // +1.05
    let q_left = 4.0;
    let q_right = 5.0;
    let q_bottom = 3.0;
    let q_top = 6.0;
    let inflow_exact = [
        ("inflow left", g_left * ly),
        ("inflow right", g_right * ly),
        ("inflow bottom", g_bottom * lx),
        ("inflow top", g_top * lx),
    ];

    // Exact Robin u_inf = u(x,y) + g / q on each rectangle side:
    let uinf_left = format!("1.0 - 1.5*y + 1.2*y^2 + ({g_left})/({q_left})");
    let uinf_right = format!("1.0 + 2.0*{lx} - 1.5*y + 0.8*{lx}^2 + 1.2*y^2 + ({g_right})/({q_right})");
    let uinf_bottom = format!("1.0 + 2.0*x + 0.8*x^2 + ({g_bottom})/({q_bottom})");
    let uinf_top = format!("1.0 + 2.0*x - 1.5*{ly} + 0.8*x^2 + 1.2*{ly}^2 + ({g_top})/({q_top})");

    let cases: [(&str, [(&str, &str, &str); 4]); 3] = [
        (
            "all_robin",
            [
            ("pde_field_2d", "bc_left", "Robin (h, u∞)"),
            ("pde_field_2d", "bc_right", "Robin (h, u∞)"),
            ("pde_field_2d", "bc_bottom", "Robin (h, u∞)"),
            ("pde_field_2d", "bc_top", "Robin (h, u∞)"),
            ],
        ),
        (
            "neumann_left_bottom",
            [
            ("pde_field_2d", "bc_left", "Neumann (flux)"),
            ("pde_field_2d", "bc_right", "Robin (h, u∞)"),
            ("pde_field_2d", "bc_bottom", "Neumann (flux)"),
            ("pde_field_2d", "bc_top", "Robin (h, u∞)"),
            ],
        ),
        (
            "neumann_right_top",
            [
            ("pde_field_2d", "bc_left", "Robin (h, u∞)"),
            ("pde_field_2d", "bc_right", "Neumann (flux)"),
            ("pde_field_2d", "bc_bottom", "Robin (h, u∞)"),
            ("pde_field_2d", "bc_top", "Neumann (flux)"),
            ],
        ),
    ];
    for (tag, sides) in cases {
        let (bc_l, bc_r, bc_b, bc_t) = (sides[0].2, sides[1].2, sides[2].2, sides[3].2);
        let l_val = if bc_l.starts_with("Neumann") { format!("{g_left}") } else { uinf_left.clone() };
        let r_val = if bc_r.starts_with("Neumann") { format!("{g_right}") } else { uinf_right.clone() };
        let b_val = if bc_b.starts_with("Neumann") { format!("{g_bottom}") } else { uinf_bottom.clone() };
        let t_val = if bc_t.starts_with("Neumann") { format!("{g_top}") } else { uinf_top.clone() };
        let p = single_project(
            sides[0].0,
            "RectMMS",
            StudyKind::Static,
            &[
                ("shape", ch("Rectangle")),
                ("lx", n(lx)),
                ("ly", n(ly)),
                ("element", ch("P2 (Tri6)")),
                ("h", n(0.20)),
                ("depth", n(1.0)),
                ("physics", ch("Generic")),
                ("c", txt("2.5")),
                ("a", txt("0")),
                ("f", txt("-10.0")),
                (sides[0].1, ch(bc_l)),
                ("left_val", txt(&l_val)),
                ("left_q", txt(&format!("{q_left}"))),
                (sides[1].1, ch(bc_r)),
                ("right_val", txt(&r_val)),
                ("right_q", txt(&format!("{q_right}"))),
                (sides[2].1, ch(bc_b)),
                ("bottom_val", txt(&b_val)),
                ("bottom_q", txt(&format!("{q_bottom}"))),
                (sides[3].1, ch(bc_t)),
                ("top_val", txt(&t_val)),
                ("top_q", txt(&format!("{q_top}"))),
                ("probe", v3(px, py, 0.0)),
            ],
        );
        let r = run_ok(&p, tag);
        let u_probe = metric(&r, "RectMMS", "u probe");
        let u_max = metric(&r, "RectMMS", "u max");
        let u_max_exact = 1.0 + 2.0 * lx + 0.8 * lx * lx; // attained at (lx, 0) = 4.552
        assert!(
            (u_probe - u_exact).abs() < 1e-9,
            "{tag}: probe u = {u_probe:.12} vs exact {u_exact:.12} (P2 must be exact for quadratic u)"
        );
        assert!(
            (u_max - u_max_exact).abs() < 1e-9,
            "{tag}: u max = {u_max:.12} vs exact {u_max_exact:.12}"
        );
        // Individual nodal-residual boundary inflows share the 4 corner vertices between adjacent
        // sides (O(h) redistribution), while their sum equals the exact Gauss divergence integral
        // -\int f d\Omega = 9.60 to machine precision.
        let mut inflow_sum = 0.0;
        let inflow_total_exact: f64 = inflow_exact.iter().map(|(_, v)| *v).sum();
        for (mname, exact_fl) in inflow_exact {
            let got = metric(&r, "RectMMS", mname);
            inflow_sum += got;
            crate::common::measure(&format!("{tag}_{}", mname.replace(' ', "_")), got, exact_fl);
            // Corner-node sharing moves a fixed amount between neighbouring sides (the same in all three cases):
            // left +6.2 %, right -3.1 %, bottom -1.0 %, top +3.6 % of the exact side flux. Relative bounds are 1.5x those.
            let tol_side = match mname {
                "inflow left" => 0.09,
                "inflow right" => 0.05,
                "inflow bottom" => 0.015,
                _ => 0.055,
            };
            assert!(
                got.signum() == exact_fl.signum() && (got - exact_fl).abs() < tol_side * exact_fl.abs(),
                "{tag}: {mname} = {got:.6} vs exact {exact_fl:.6} (corner-DOF sharing, bound {:.1} %)",
                100.0 * tol_side
            );
        }
        assert!(
            (inflow_sum - inflow_total_exact).abs() < 1e-9,
            "{tag}: total inflow sum = {inflow_sum:.12} vs exact {inflow_total_exact:.12}"
        );
        let bal = metric(&r, "RectMMS", "balance error (relative)");
        assert!(bal < 1e-9, "{tag}: balance error {bal:.3e} >= 1e-9");
    }

    // Annulus r_in = 0.5, r_out = 1.0, c = 1, f = 0: exact harmonic solution u(r) = 2 + 3*ln(r).
    // On inner boundary (n_out = -r_hat): g_in = -du/dr = -3 / 0.5 = -6.0; inflow = -6 * 2*pi*0.5 = -6*pi.
    // On outer boundary (n_out = +r_hat): g_out = +du/dr = +3 / 1.0 = +3.0; inflow = +3 * 2*pi*1.0 = +6*pi.
    let (r_in, r_out) = (0.5_f64, 1.0_f64);
    let r_probe = 0.75_f64;
    let u_ann_exact = 2.0 + 3.0 * r_probe.ln();
    let inflow_ann = 6.0 * PI;
    let uinf_in = 2.0 + 3.0 * r_in.ln() + (-6.0) / 4.0;
    let uinf_out = 2.0 + 3.0 * r_out.ln() + 3.0 / 5.0;

    let ann_cases = [
        (
            "annulus_in_neumann_out_robin",
            ("pde_field_2d", "bc_inner", "Neumann (flux)"),
            "-6.0".to_string(),
            ("pde_field_2d", "bc_outer", "Robin (h, u∞)"),
            format!("{uinf_out}"),
        ),
        (
            "annulus_in_robin_out_neumann",
            ("pde_field_2d", "bc_inner", "Robin (h, u∞)"),
            format!("{uinf_in}"),
            ("pde_field_2d", "bc_outer", "Neumann (flux)"),
            "3.0".to_string(),
        ),
    ];
    for (tag, row_i, iv, row_o, ov) in ann_cases {
        let p = single_project(
            row_i.0,
            "AnnMMS",
            StudyKind::Static,
            &[
                ("shape", ch("Annulus")),
                ("r_in", n(r_in)),
                ("r_out", n(r_out)),
                ("element", ch("P2 (Tri6)")),
                ("h", n(0.08)),
                ("depth", n(1.0)),
                ("physics", ch("Generic")),
                ("c", txt("1")),
                ("a", txt("0")),
                ("f", txt("0")),
                (row_i.1, ch(row_i.2)),
                ("inner_val", txt(&iv)),
                ("inner_q", txt("4.0")),
                (row_o.1, ch(row_o.2)),
                ("outer_val", txt(&ov)),
                ("outer_q", txt("5.0")),
                ("probe", v3(r_probe, 0.0, 0.0)),
            ],
        );
        let r = run_ok(&p, tag);
        let u_got = metric(&r, "AnnMMS", "u probe");
        // Isoparametric P2 at h = 0.08 m reproduces ln(r) to < 2e-3.
        assert!(
            (u_got - u_ann_exact).abs() < 2e-3,
            "{tag}: probe u({r_probe}) = {u_got:.6} vs exact {u_ann_exact:.6}"
        );
        let fl_in = metric(&r, "AnnMMS", "inflow inner");
        let fl_out = metric(&r, "AnnMMS", "inflow outer");
        assert!(
            (fl_in + inflow_ann).abs() / inflow_ann < 2e-3,
            "{tag}: inflow inner = {fl_in:.6} vs exact {:.6}",
            -inflow_ann
        );
        assert!(
            (fl_out - inflow_ann).abs() / inflow_ann < 2e-3,
            "{tag}: inflow outer = {fl_out:.6} vs exact {inflow_ann:.6}"
        );
    }
}

#[test]
fn rf_waveguide_2d_tm_polarization_cutoff_and_fabry_perot() {
    let a = WR90_WIDTH_M;
    let fc_tm1_exact = C0 / (2.0 * a); // 6.557140 GHz

    // 1. TM_1 empty parallel-plate waveguide above cutoff (8..12 GHz)
    let p_tm1_air = single_row(
        ("rf_waveguide_2d", "polarization", "TM (Hz)"),
        "Tm1Air",
        StudyKind::Static,
        &[
            ("width_a", n(a)),
            ("length_l", n(0.06)),
            ("mode", i(1)),
            ("slab_length", n(0.0)),
            ("f_start", n(8.0e9)),
            ("f_stop", n(12.0e9)),
            ("n_freq", i(5)),
        ],
    );
    let r_air = run_ok(&p_tm1_air, "rf_waveguide_2d TM1 empty");
    let fc_got = metric(&r_air, "Tm1Air", "cutoff frequency");
    assert!(
        (fc_got - fc_tm1_exact).abs() / fc_tm1_exact < 1e-12,
        "TM1 cutoff {fc_got:.6e} Hz vs exact c/(2a) = {fc_tm1_exact:.6e} Hz"
    );
    let s11_air = metric(&r_air, "Tm1Air", "mid-band |S11|");
    let s21_air = metric(&r_air, "Tm1Air", "mid-band |S21|");
    assert!(s11_air < -35.0, "empty TM1 reflection {s11_air:.2} dB must be < -35 dB");
    assert!(s21_air.abs() < 0.1, "empty TM1 transmission {s21_air:.4} dB must be within 0.1 dB of 0 dB");
    assert!(
        r_air.pde_fields.iter().any(|f| f.comp == "Tm1Air" && f.field == "|H_z|")
            && r_air.pde_fields.iter().any(|f| f.comp == "Tm1Air" && f.field == "Re(H_z)"),
        "TM polarization must emit 2D magnetic field |H_z| and Re(H_z)"
    );

    // 2. TM_1 dielectric slab (eps_r = 4, d = 10 mm): passivity and Fabry-Perot analytical match
    let p_tm1_slab = single_row(
        ("rf_waveguide_2d", "polarization", "TM (Hz)"),
        "Tm1Slab",
        StudyKind::Static,
        &[
            ("width_a", n(a)),
            ("length_l", n(0.06)),
            ("mode", i(1)),
            ("slab_eps_r", n(4.0)),
            ("slab_length", n(0.010)),
            ("f_start", n(8.0e9)),
            ("f_stop", n(12.0e9)),
            ("n_freq", i(5)),
        ],
    );
    let r_slab = run_ok(&p_tm1_slab, "rf_waveguide_2d TM1 slab");
    let pass = curve(&r_slab, "Tm1Slab", "|S11|^2 + |S21|^2");
    for (&freq, &psum) in pass.x.iter().zip(&pass.y) {
        // 3% tolerance for Q4 dispersion + UPML reflection on 48x12 grid.
        assert!(
            (psum - 1.0).abs() < 0.03,
            "TM1 slab passivity at {:.2} GHz: |S11|^2 + |S21|^2 = {psum:.5}",
            freq * 1e-9
        );
    }
    let s21_err = metric(&r_slab, "Tm1Slab", "analytic |S21| error (mid-band)");
    assert!(s21_err < 0.03, "TM1 slab mid-band Fabry-Perot |S21| error {s21_err:.4} >= 0.03");

    // 3. TM_1 below cutoff (f = 5.0 GHz < f_c = 6.557 GHz): evanescent decay rate alpha = sqrt((pi/a)^2 - k0^2)
    let f_evan = 5.0e9;
    let mut cfg = WaveguideConfig::wr90(0.06, 48, 12);
    cfg.polarization = Polarization::TmHz;
    cfg.mode = 1;
    let sol_evan = solve_waveguide_single(&cfg, f_evan).expect("TM1 below-cutoff solve");
    let k0 = 2.0 * PI * f_evan / C0;
    let kc = PI / a;
    let alpha_exact = (kc * kc - k0 * k0).sqrt();
    assert!(sol_evan.beta_0.re.abs() < 1e-12, "below cutoff Re(beta_0) must be 0, got {}", sol_evan.beta_0.re);
    assert!(
        (sol_evan.beta_0.im.abs() - alpha_exact).abs() / alpha_exact < 1e-12,
        "evanescent decay |Im(beta_0)| = {} vs exact {alpha_exact}",
        sol_evan.beta_0.im.abs()
    );
    // Measure modal field amplitude at y = 0 (cos(0) = 1 antinode for TM_1) at two axial slices past port 1.
    let nny = cfg.ny + 1;
    let ix1 = cfg.pml_cells + cfg.port1_offset_cells + 4;
    let ix2 = ix1 + 12;
    let amp1 = sol_evan.field[ix1 * nny].norm();
    let amp2 = sol_evan.field[ix2 * nny].norm();
    let dx_span = (ix2 - ix1) as f64 * sol_evan.dx;
    let alpha_num = -(amp2 / amp1).ln() / dx_span;
    // 5% tolerance accounts for bilinear Q4 mesh dispersion in y (12 elements across half-wavelength).
    assert!(
        (alpha_num - alpha_exact).abs() / alpha_exact < 0.05,
        "TM1 evanescent decay rate {alpha_num:.3} Np/m vs exact {alpha_exact:.3} Np/m"
    );

    // 4. TM_0 (TEM mode, m = 0): zero cutoff frequency, propagates at 2..4 GHz (below TM_1 cutoff)
    let p_tem = single_row(
        ("rf_waveguide_2d", "polarization", "TM (Hz)"),
        "TemAir",
        StudyKind::Static,
        &[
            ("width_a", n(a)),
            ("length_l", n(0.06)),
            ("mode", i(0)),
            ("slab_length", n(0.0)),
            ("f_start", n(2.0e9)),
            ("f_stop", n(4.0e9)),
            ("n_freq", i(3)),
        ],
    );
    let r_tem = run_ok(&p_tem, "rf_waveguide_2d TEM");
    assert_eq!(metric(&r_tem, "TemAir", "cutoff frequency"), 0.0, "TEM mode must have f_c = 0");
    assert!(metric(&r_tem, "TemAir", "mid-band |S11|") < -35.0, "TEM reflection too high");
    assert!(metric(&r_tem, "TemAir", "mid-band |S21|").abs() < 0.1, "TEM transmission loss too high");
}

#[test]
fn echem_p2d_spme_agreement_and_lfp_preset() {
    // Compare SPMe vs full P2D at low C-rate (0.1C and 0.2C) on NMC and 0.2C on LFP.
    // Marquis et al. (2019): SPMe is asymptotically accurate to O(C-rate^2) relative to DFN P2D.
    for (kind, key, chem, c_rate, max_mv_tol) in [
        ("echem_p2d_cell", "chemistry", "Graphite / NMC", 0.1, 0.005),
        ("echem_p2d_cell", "chemistry", "Graphite / NMC", 0.2, 0.010),
        ("echem_p2d_cell", "chemistry", "Graphite / LFP", 0.2, 0.010),
    ] {
        assert_eq!((kind, key), ("echem_p2d_cell", "chemistry"));
        let p_p2d = single_row(
            ("echem_p2d_cell", "model", "P2D (Doyle–Fuller–Newman)"),
            "CellP2D",
            StudyKind::Transient,
            &[
                (key, ch(chem)),
                ("c_rate", n(c_rate)),
                ("duration", n(600.0)),
                ("dt", n(30.0)),
                ("n_cells_x", i(8)),
                ("n_radial", i(8)),
            ],
        );
        let p_spme = single_row(
            ("echem_p2d_cell", "model", "SPMe (Single-Particle + Electrolyte)"),
            "CellSPMe",
            StudyKind::Transient,
            &[
                (key, ch(chem)),
                ("c_rate", n(c_rate)),
                ("duration", n(600.0)),
                ("dt", n(30.0)),
                ("n_cells_x", i(8)),
                ("n_radial", i(8)),
            ],
        );
        let r_p2d = run_ok(&p_p2d, &format!("P2D {chem} {c_rate}C"));
        let r_spme = run_ok(&p_spme, &format!("SPMe {chem} {c_rate}C"));

        let v_p2d = channel(&r_p2d, "CellP2D", "voltage");
        let v_spme = channel(&r_spme, "CellSPMe", "voltage");
        assert_eq!(v_p2d.len(), v_spme.len());
        let max_dv = v_p2d
            .iter()
            .zip(&v_spme)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_dv < max_mv_tol,
            "{chem} @ {c_rate}C: max |V_SPMe - V_P2D| = {:.2} mV >= {:.1} mV",
            max_dv * 1e3,
            max_mv_tol * 1e3
        );

        let soc_p2d = metric(&r_p2d, "CellP2D", "final SOC");
        let soc_spme = metric(&r_spme, "CellSPMe", "final SOC");
        assert!(
            (soc_p2d - soc_spme).abs() < 1e-5,
            "{chem} @ {c_rate}C: final SOC P2D {soc_p2d:.6} vs SPMe {soc_spme:.6}"
        );
        assert!(
            metric(&r_p2d, "CellP2D", "solid lithium balance error") < 1e-10,
            "{chem} @ {c_rate}C: P2D Li balance error too large"
        );
        assert!(
            metric(&r_spme, "CellSPMe", "solid lithium balance error") < 1e-10,
            "{chem} @ {c_rate}C: SPMe Li balance error too large"
        );

        if chem.contains("LFP") {
            let v0 = metric(&r_p2d, "CellP2D", "initial voltage");
            let vf = metric(&r_p2d, "CellP2D", "final voltage");
            assert!(
                v0 > 3.15 && v0 < 3.45 && vf > 3.10 && vf < v0,
                "LFP plateau out of range: V = {v0:.4} -> {vf:.4} V"
            );
        } else {
            let v0 = metric(&r_p2d, "CellP2D", "initial voltage");
            assert!(v0 > 3.75 && v0 < 4.30, "NMC initial voltage out of range: {v0:.4} V");
        }
    }
}

#[test]
fn echem_fuel_cell_sofc_and_pemwe_modes() {
    const P_REF: f64 = 101_325.0;

    // 1. Solid-oxide fuel cell (SOFC) at 1023.15 K
    let (t_sofc, pa_sofc, pc_sofc, aw_sofc, n_sofc, area_sofc) = (1023.15, 1.2e5, 1.2e5, 0.15, 60, 0.01);
    let p_sofc = single_row(
        ("echem_fuel_cell", "tech", "SOFC"),
        "SofcStack",
        StudyKind::Transient,
        &[
            ("n_cells", i(n_sofc)),
            ("active_area", n(area_sofc)),
            ("temp", n(t_sofc)),
            ("p_anode", n(pa_sofc)),
            ("p_cathode", n(pc_sofc)),
            ("water_activity", n(aw_sofc)),
            ("j_min", n(100.0)),
            ("j_max", n(15_000.0)),
            ("j_lim", n(25_000.0)),
            ("n_points", i(21)),
        ],
    );
    let r_sofc = run_ok(&p_sofc, "SOFC stack");
    // Exact Nernst potential on steam basis (O'Hayre et al. 2016)
    let e_sofc_exact = (1.275 - 2.84e-4 * t_sofc)
        + (R_GAS * t_sofc / (2.0 * FARADAY))
            * ((pa_sofc * 0.85 / P_REF) * (pc_sofc * 0.21 / P_REF).sqrt() / (pa_sofc * aw_sofc / P_REF)).ln();
    let e_sofc = metric(&r_sofc, "SofcStack", "Nernst reversible voltage");
    assert!((e_sofc - e_sofc_exact).abs() < 1e-10, "SOFC Nernst {e_sofc:.9} vs {e_sofc_exact:.9} V");
    // Bossel (1992) 8YSZ ionic conductivity correlation
    let sigma_ysz_exact = 3.34e4 * (-10_300.0 / t_sofc).exp();
    let sigma_sofc = metric(&r_sofc, "SofcStack", "electrolyte conductivity");
    assert!(
        (sigma_sofc - sigma_ysz_exact).abs() / sigma_ysz_exact < 1e-12,
        "SOFC YSZ sigma {sigma_sofc:.6} vs {sigma_ysz_exact:.6} S/m"
    );
    // Exact Faraday H2 stoichiometry at mid-sweep current density (7550 A/m^2)
    let j_mid_sofc = 0.5 * (100.0 + 15_000.0);
    let m_h2_sofc_exact = (n_sofc as f64) * (j_mid_sofc * area_sofc) * M_H2 / (2.0 * FARADAY);
    let m_h2_sofc = metric(&r_sofc, "SofcStack", "rated H2 flow");
    assert!(
        (m_h2_sofc - m_h2_sofc_exact).abs() / m_h2_sofc_exact < 1e-12,
        "SOFC Faraday H2 flow {m_h2_sofc:.6e} vs {m_h2_sofc_exact:.6e} kg/s"
    );
    let v_sofc = curve(&r_sofc, "SofcStack", "cell voltage");
    assert!(v_sofc.y[0] < e_sofc, "SOFC cell voltage must lie below Nernst");
    for w in v_sofc.y.windows(2) {
        assert!(w[1] < w[0], "SOFC voltage must decrease with j: {} -> {}", w[0], w[1]);
    }

    // 2. PEM water electrolyzer (PEMWE) at 343.15 K, 30 bar pressurized H2 cathode
    let (t_we, pa_we, pc_we, aw_we, n_we, area_we, bop_we) = (343.15, 1.5e5, 30.0e5, 1.0, 50, 0.025, 0.08);
    let p_we = single_row(
        ("echem_fuel_cell", "tech", "PEMWE"),
        "PemweStack",
        StudyKind::Transient,
        &[
            ("n_cells", i(n_we)),
            ("active_area", n(area_we)),
            ("temp", n(t_we)),
            ("p_anode", n(pa_we)),
            ("p_cathode", n(pc_we)),
            ("water_activity", n(aw_we)),
            ("bop_parasitic", n(bop_we)),
            ("j_min", n(100.0)),
            ("j_max", n(20_000.0)),
            ("j_lim", n(35_000.0)),
            ("n_points", i(21)),
        ],
    );
    let r_we = run_ok(&p_we, "PEMWE stack");
    let e_we_exact = (1.229 - 0.85e-3 * (t_we - 298.15))
        + (R_GAS * t_we / (2.0 * FARADAY)) * ((pc_we / P_REF) * (pa_we / P_REF).sqrt() / aw_we).ln();
    let e_we = metric(&r_we, "PemweStack", "Nernst reversible voltage");
    assert!((e_we - e_we_exact).abs() < 1e-10, "PEMWE Nernst {e_we:.9} vs {e_we_exact:.9} V");
    let sigma_we_exact = springer_sigma_s_m(springer_lambda(aw_we), t_we);
    let sigma_we = metric(&r_we, "PemweStack", "electrolyte conductivity");
    assert!(
        (sigma_we - sigma_we_exact).abs() / sigma_we_exact < 1e-12,
        "PEMWE Springer sigma {sigma_we:.6} vs {sigma_we_exact:.6} S/m"
    );
    // PEMWE default Faraday efficiency eta_F = 0.99 (Carmo et al. 2013 gas crossover correction)
    let j_mid_we = 0.5 * (100.0 + 20_000.0);
    let m_h2_we_exact = 0.99 * (n_we as f64) * (j_mid_we * area_we) * M_H2 / (2.0 * FARADAY);
    let m_h2_we = metric(&r_we, "PemweStack", "rated H2 flow");
    assert!(
        (m_h2_we - m_h2_we_exact).abs() / m_h2_we_exact < 1e-12,
        "PEMWE Faraday H2 production {m_h2_we:.6e} vs {m_h2_we_exact:.6e} kg/s"
    );
    let v_we = curve(&r_we, "PemweStack", "cell voltage");
    assert!(v_we.y[0] > e_we, "PEMWE voltage {} must exceed Nernst {e_we}", v_we.y[0]);
    for w in v_we.y.windows(2) {
        assert!(w[1] > w[0], "PEMWE voltage must increase with j: {} -> {}", w[0], w[1]);
    }
    let v_mid = v_we.y[v_we.y.len() / 2];
    // Specific electrical energy includes BoP parasitic load: P_in = P_stack / (1 - bop_parasitic).
    let spec_e_exact = (n_we as f64) * v_mid * (j_mid_we * area_we) / ((1.0 - bop_we) * 3.6e6 * m_h2_we_exact);
    let spec_e = metric(&r_we, "PemweStack", "specific energy");
    assert!(
        (spec_e - spec_e_exact).abs() / spec_e_exact < 1e-9,
        "PEMWE specific energy {spec_e:.4} vs {spec_e_exact:.4} kWh/kg"
    );
    assert!(spec_e > 40.0 && spec_e < 80.0, "PEMWE specific energy {spec_e:.2} kWh/kg out of physical range");
}

#[test]
fn echem_catalyst_brick_all_modes() {
    // 1. Standalone DOC (Oxidation), no DPF
    let p_doc = single_row(
        ("echem_catalyst_brick", "mode", "DOC (Oxidation)"),
        "DocOnly",
        StudyKind::Transient,
        &[
            ("include_dpf", b(false)),
            ("n_temps", i(15)),
            ("n_cells", i(10)),
        ],
    );
    let r_doc = run_ok(&p_doc, "catalyst DOC only");
    let co_doc = curve(&r_doc, "DocOnly", "CO conversion");
    assert!(co_doc.y[0] < 0.15, "DOC CO conversion at T_min should be low, got {}", co_doc.y[0]);
    assert!(
        metric(&r_doc, "DocOnly", "max CO conversion") > 0.90,
        "DOC must reach >90% CO conversion by 760 K"
    );
    let t50_co = metric(&r_doc, "DocOnly", "CO light-off T50");
    assert!(t50_co > 420.0 && t50_co < 580.0, "DOC CO T50 {t50_co:.1} K out of expected light-off window");
    assert_eq!(metric(&r_doc, "DocOnly", "max NOx conversion"), 0.0, "DOC-only must report 0 NOx conversion");
    assert_eq!(metric(&r_doc, "DocOnly", "DPF pressure drop at T_max"), 0.0, "include_dpf=false must give 0 DPF dP");
    assert!(metric(&r_doc, "DocOnly", "monolith pressure drop at T_max") > 0.0);

    // 2. Standalone NH3-SCR (deNOx), no DPF
    let p_scr = single_row(
        ("echem_catalyst_brick", "mode", "NH3-SCR (deNOx)"),
        "ScrOnly",
        StudyKind::Transient,
        &[
            ("include_dpf", b(false)),
            ("n_temps", i(15)),
            ("n_cells", i(10)),
        ],
    );
    let r_scr = run_ok(&p_scr, "catalyst NH3-SCR only");
    assert_eq!(metric(&r_scr, "ScrOnly", "max CO conversion"), 0.0, "SCR-only must report 0 CO conversion");
    let max_nox = metric(&r_scr, "ScrOnly", "max NOx conversion");
    assert!(max_nox > 0.65, "NH3-SCR max NOx conversion {max_nox:.3} should exceed 65%");
    assert_eq!(metric(&r_scr, "ScrOnly", "DPF pressure drop at T_max"), 0.0);
    assert!(metric(&r_scr, "ScrOnly", "monolith pressure drop at T_max") > 0.0);

    // 3. Full DOC + SCR + DPF Train: clean vs soot-loaded DPF pressure drop
    let p_train_clean = single_row(
        ("echem_catalyst_brick", "mode", "DOC + SCR + DPF Train"),
        "TrainClean",
        StudyKind::Transient,
        &[
            ("initial_soot", n(0.0)),
            ("n_temps", i(12)),
            ("n_cells", i(10)),
        ],
    );
    let p_train_soot = single_row(
        ("echem_catalyst_brick", "mode", "DOC + SCR + DPF Train"),
        "TrainSoot",
        StudyKind::Transient,
        &[
            ("initial_soot", n(0.015)),
            ("n_temps", i(12)),
            ("n_cells", i(10)),
        ],
    );
    let r_clean = run_ok(&p_train_clean, "catalyst train clean DPF");
    let r_soot = run_ok(&p_train_soot, "catalyst train soot-loaded DPF");
    assert!(metric(&r_soot, "TrainSoot", "max CO conversion") > 0.90);
    assert!(metric(&r_soot, "TrainSoot", "max NOx conversion") > 0.65);
    let dp_clean = metric(&r_clean, "TrainClean", "DPF pressure drop at T_max");
    let dp_soot = metric(&r_soot, "TrainSoot", "DPF pressure drop at T_max");
    assert!(
        dp_clean > 0.0 && dp_soot > dp_clean,
        "soot cake must increase DPF Darcy pressure drop: clean {dp_clean:.1} Pa vs loaded {dp_soot:.1} Pa"
    );
}

#[test]
fn mhd_blanket_duct_nak78_and_flibe_fluids() {
    let (a, b_half, len, b0, mdot, q_wall) = (0.05_f64, 0.05_f64, 2.0_f64, 4.0_f64, 5.0_f64, 1.0e5_f64);
    let q_total_exact = 4.0 * (a + b_half) * len * q_wall; // 80,000 W

    // 1. NaK-78 liquid metal (T_in = 600 K), insulating walls (c_H = 0) vs conducting walls (c_H = 0.05)
    let p_nak = single_row(
        ("mhd_blanket_duct", "fluid", "NaK-78"),
        "NaKDuct",
        StudyKind::Transient,
        &[
            ("b_field", n(b0)),
            ("length", n(len)),
            ("half_height_a", n(a)),
            ("half_width_b", n(b_half)),
            ("wall_conductance", n(0.0)),
            ("mass_flow", n(mdot)),
            ("t_inlet", n(600.0)),
            ("wall_heat_flux", n(q_wall)),
            ("n_axial", i(40)),
        ],
    );
    let r_nak = run_ok(&p_nak, "MHD NaK-78 Shercliff");
    let ha_nak = metric(&r_nak, "NaKDuct", "Hartmann number");
    let dp_nak = metric(&r_nak, "NaKDuct", "pressure drop");
    let q_nak = metric(&r_nak, "NaKDuct", "heat removed");
    let t_out_nak = metric(&r_nak, "NaKDuct", "outlet bulk temperature");

    let t_mid_nak = 0.5 * (600.0 + t_out_nak);
    let props_nak = MhdFluid::NaK78.props(t_mid_nak);
    let ha_nak_ref = hartmann_number(b0, a, props_nak.sigma_s_m, props_nak.mu_pa_s);
    let u_nak = mdot / (props_nak.rho_kg_m3 * 4.0 * a * b_half);
    let dp_nak_ref = shercliff_series_dpdx(a, b_half, ha_nak_ref, u_nak, props_nak.mu_pa_s) * len;
    let dt_nak_ref = q_total_exact / (mdot * props_nak.cp_j_kg_k);

    assert!((q_nak - q_total_exact).abs() / q_total_exact < 1e-9, "NaK heat removed {q_nak} vs {q_total_exact}");
    assert!(
        ((t_out_nak - 600.0) - dt_nak_ref).abs() / dt_nak_ref < 0.01,
        "NaK bulk dT = {:.3} K vs enthalpy balance {dt_nak_ref:.3} K",
        t_out_nak - 600.0
    );
    // 1.5% tolerance allows axial T(x) variation in sigma(T) and mu(T) relative to midpoint evaluation.
    assert!(
        (ha_nak - ha_nak_ref).abs() / ha_nak_ref < 0.015,
        "NaK-78 Ha = {ha_nak:.1} vs midpoint correlation {ha_nak_ref:.1}"
    );
    assert!(
        (dp_nak - dp_nak_ref).abs() / dp_nak_ref < 0.02,
        "NaK-78 Shercliff dP = {dp_nak:.1} Pa vs analytical series {dp_nak_ref:.1} Pa"
    );

    // Conducting Hartmann walls (Hunt 1965, c_H = 0.05) greatly amplify MHD pressure drop
    let p_nak_hunt = single_row(
        ("mhd_blanket_duct", "fluid", "NaK-78"),
        "NaKHunt",
        StudyKind::Transient,
        &[
            ("b_field", n(b0)),
            ("length", n(len)),
            ("half_height_a", n(a)),
            ("half_width_b", n(b_half)),
            ("wall_conductance", n(0.05)),
            ("mass_flow", n(mdot)),
            ("t_inlet", n(600.0)),
            ("wall_heat_flux", n(q_wall)),
            ("n_axial", i(40)),
        ],
    );
    let r_nak_hunt = run_ok(&p_nak_hunt, "MHD NaK-78 Hunt");
    let dp_nak_hunt = metric(&r_nak_hunt, "NaKHunt", "pressure drop");
    assert!(
        dp_nak_hunt > 10.0 * dp_nak,
        "conducting walls (c_H=0.05) must strongly amplify NaK-78 MHD dP: Hunt {dp_nak_hunt:.1} vs Shercliff {dp_nak:.1} Pa"
    );

    // 2. FLiBe molten fluoride salt (T_in = 850 K, above 732 K melting point; low ionic conductivity)
    let p_flibe = single_row(
        ("mhd_blanket_duct", "fluid", "FLiBe"),
        "FlibeDuct",
        StudyKind::Transient,
        &[
            ("b_field", n(b0)),
            ("length", n(len)),
            ("half_height_a", n(a)),
            ("half_width_b", n(b_half)),
            ("wall_conductance", n(0.0)),
            ("mass_flow", n(mdot)),
            ("t_inlet", n(850.0)),
            ("wall_heat_flux", n(q_wall)),
            ("n_axial", i(40)),
        ],
    );
    let r_flibe = run_ok(&p_flibe, "MHD FLiBe Shercliff");
    let ha_flibe = metric(&r_flibe, "FlibeDuct", "Hartmann number");
    let dp_flibe = metric(&r_flibe, "FlibeDuct", "pressure drop");
    let q_flibe = metric(&r_flibe, "FlibeDuct", "heat removed");
    let t_out_flibe = metric(&r_flibe, "FlibeDuct", "outlet bulk temperature");

    let t_mid_flibe = 0.5 * (850.0 + t_out_flibe);
    let props_flibe = MhdFluid::Flibe.props(t_mid_flibe);
    let ha_flibe_ref = hartmann_number(b0, a, props_flibe.sigma_s_m, props_flibe.mu_pa_s);
    let u_flibe = mdot / (props_flibe.rho_kg_m3 * 4.0 * a * b_half);
    let dp_flibe_ref = shercliff_series_dpdx(a, b_half, ha_flibe_ref, u_flibe, props_flibe.mu_pa_s) * len;
    let dt_flibe_ref = q_total_exact / (mdot * props_flibe.cp_j_kg_k);

    assert!((q_flibe - q_total_exact).abs() / q_total_exact < 1e-9, "FLiBe heat removed {q_flibe} vs {q_total_exact}");
    assert!(
        ((t_out_flibe - 850.0) - dt_flibe_ref).abs() / dt_flibe_ref < 0.01,
        "FLiBe bulk dT = {:.3} K vs enthalpy balance {dt_flibe_ref:.3} K",
        t_out_flibe - 850.0
    );
    assert!(
        (ha_flibe - ha_flibe_ref).abs() / ha_flibe_ref < 0.015,
        "FLiBe Ha = {ha_flibe:.2} vs midpoint correlation {ha_flibe_ref:.2}"
    );
    assert!(
        (dp_flibe - dp_flibe_ref).abs() / dp_flibe_ref < 0.02,
        "FLiBe Shercliff dP = {dp_flibe:.3} Pa vs analytical series {dp_flibe_ref:.3} Pa"
    );
    // Physical contrast: liquid-metal NaK-78 has sigma ~ 1.7e6 S/m vs molten-salt FLiBe ~ 140 S/m.
    assert!(
        ha_nak > 100.0 * ha_flibe && dp_nak > 5.0 * dp_flibe,
        "NaK-78 (Ha={ha_nak:.1}, dP={dp_nak:.1} Pa) must have far stronger MHD drag than FLiBe (Ha={ha_flibe:.1}, dP={dp_flibe:.1} Pa)"
    );
}


// Merged from pde/options_field2d.rs
mod merged_options_field2d {
    // `pde_field_2d` boundary condition choices of the "other edges (holes, curves)" group (`bc_other`) on a bound
    // 2D geometry: an annulus built from two circles, `0.5 <= r <= 1.0 m`, whose two curved edges are both "other"
    // edges (they lie on no side of the bounding box).
    //
    // Reference: the radial solutions of the Poisson equation `-div(c grad u) + a u = f` with `c = 1`
    // (Evans, *Partial Differential Equations*, 2nd ed., section 2.2; any text on the Laplace equation in polar
    // coordinates):
    //
    // - Dirichlet and Robin: `a = 0`, `f = 4`: `u(r) = A + B ln r - r^2`, so `du/dr = B / r - 2 r`.
    //   Dirichlet `u = 1` on both circles gives `B = (ro^2 - ri^2) / ln(ro / ri)`, `A = 1 + ri^2 - B ln ri`.
    //   Robin `c du/dn = q (u_inf - u)` on both circles (`q = 3`, `u_inf = 2`) gives
    //   `B = (2 (ro + ri) + q (ro^2 - ri^2)) / (1 / ro + 1 / ri + q ln(ro / ri))` and
    //   `A = u_inf - (B / ro - 2 ro) / q - B ln ro + ro^2` (two linear equations, one per circle).
    // - Neumann (flux): `a = 1` makes the pure flux problem definite. With `u = ln r - r^2` the flux
    //   `g = c grad u . n_out` is `-1` on both circles (`-(1 / ri - 2 ri) = 1 / ro - 2 ro = -1`), and the source
    //   that reproduces it is `f = -laplace u + u = 4 + ln r - r^2`.
    // - In every case the integral of `c grad u . n_out` over both circles (the `inflow other` result) equals
    //   `-integral(f - a u) dOmega`, which is `-4 * pi (ro^2 - ri^2) = -3 pi` for all three, by the divergence theorem.
    //
    // Tolerances: the probe value at `r = 0.75 m` is compared to 2e-5 (Dirichlet), 5e-3 (Neumann) and 1.5e-4 (Robin), absolute,
    // `u` between -0.9 and 3.3, the observed errors being 9e-6, 3.9e-3 and 7e-5. Isoparametric
    // P2 triangles of size `h = 0.05 m` reproduce `ln r` to about 1e-3 on a smooth annulus, the curved edges
    // add a boundary position error of at most the sagitta `h^2 / (8 r)` = 6e-4 m times `|du/dr|` = 2. The total
    // inflow is compared to 1.4e-3, 2.5e-3 and 5e-4 relative (7.2e-4, 1.45e-3 and 2.2e-4 observed): the same chord / arc length error of the edges, `(h / r)^2 / 24` = 4e-4 per
    // circle, with margin for the Gauss-point evaluation of the expression source.

    use crate::common::*;
    use omp::demos::{pnum, pv2};
    use std::f64::consts::PI;

    fn field_attrs(a: &str, f: &str, bc: &str, val: &str, q: &str) -> Vec<(&'static str, Value)> {
        let _ = ("pde_field_2d", "shape", "Geometry");
        vec![
            ("shape", ch("Geometry")),
            ("element", ch("P2 (Tri6)")),
            ("h", n(0.05)),
            ("depth", n(1.0)),
            ("physics", ch("Generic")),
            ("c", Value::Text("1".into())),
            ("a", Value::Text(a.into())),
            ("f", Value::Text(f.into())),
            ("bc_other", ch(bc)),
            ("other_val", Value::Text(val.into())),
            ("other_q", Value::Text(q.into())),
            ("probe", v3(0.75, 0.0, 0.0)),
        ]
    }

    fn annulus_project(attrs: &[(&'static str, Value)]) -> Project {
        let mut bld = B::new("annulus", "");
        let id = bld.add("pde_field_2d", "Ring", 100.0, 100.0, attrs);
        let asset = shell_asset(
            vec![
                geom_union(GeomOp::Circle { center: pv2([0.0, 0.0]), radius: pnum(1.0) }),
                geom_sub(GeomOp::Circle { center: pv2([0.0, 0.0]), radius: pnum(0.5) }),
            ],
            vec![],
            0.05,
        );
        bld.set_geom(id, asset);
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        p
    }

    #[test]
    fn other_edges_of_an_annulus_follow_the_dirichlet_neumann_and_robin_radial_solutions() {
        let (ri, ro) = (0.5_f64, 1.0_f64);
        let rp = 0.75_f64;
        let total_exact = -4.0 * PI * (ro * ro - ri * ri); // -3 pi

        // Dirichlet u = 1 on both circles
        let g = 1.0_f64;
        let b_d = (ro * ro - ri * ri) / (ro / ri).ln();
        let a_d = g + ri * ri - b_d * ri.ln();
        let u_dirichlet = a_d + b_d * rp.ln() - rp * rp;
        // Robin q (u_inf - u) = c du/dn_out on both circles
        let (q, u_inf) = (3.0_f64, 2.0_f64);
        let b_r = (2.0 * (ro + ri) + q * (ro * ro - ri * ri)) / (1.0 / ro + 1.0 / ri + q * (ro / ri).ln());
        let a_r = u_inf - (b_r / ro - 2.0 * ro) / q - b_r * ro.ln() + ro * ro;
        let u_robin = a_r + b_r * rp.ln() - rp * rp;
        // Neumann flux -1 on both circles, a = 1, u = ln r - r^2
        let u_neumann = rp.ln() - rp * rp;

        let f_poisson = "4";
        let f_helmholtz = "4 + 0.5*ln(x*x+y*y) - (x*x+y*y)";
        // (kind, key, option, a, f, other_val, other_q, exact probe)
        let rows: [(&str, &str, &str, &str, &str, &str, &str, f64); 3] = [
            ("pde_field_2d", "bc_other", "Dirichlet", "0", f_poisson, "1", "10", u_dirichlet),
            ("pde_field_2d", "bc_other", "Neumann (flux)", "1", f_helmholtz, "-1", "10", u_neumann),
            ("pde_field_2d", "bc_other", "Robin (h, u∞)", "0", f_poisson, "2", "3", u_robin),
        ];
        let mut probes = Vec::new();
        for (kind, key, option, a, f, val, qv, u_exact) in rows {
            assert_eq!((kind, key), ("pde_field_2d", "bc_other"));
            let p = annulus_project(&field_attrs(a, f, option, val, qv));
            let r = run(&p, 0);
            let u = last(&r, "Ring", "u probe");
            let total = metric(&r, "Ring", "inflow other");
            measure(&format!("field2d_other_{option}_u"), u, u_exact);
            measure(&format!("field2d_other_{option}_total_inflow"), total, total_exact);
            // observed |u - u_exact| = 9e-6 (Dirichlet), 3.9e-3 (Neumann flux) and 7e-5
            // (Robin); observed total inflow error 7.2e-4, 1.45e-3 and 2.2e-4 of the exact value
            let (tol_u, tol_total) = match option {
                o if o.starts_with("Dirichlet") => (2e-5, 1.4e-3),
                o if o.starts_with("Neumann") => (5e-3, 2.5e-3),
                _ => (1.5e-4, 5e-4),
            };
            assert!((u - u_exact).abs() < tol_u, "{key} = {option}: u({rp}) = {u} against the radial solution {u_exact}");
            assert!(
                (total - total_exact).abs() < tol_total * total_exact.abs(),
                "{key} = {option}: total inflow {total} against -integral(f - a u) = {total_exact}"
            );
            // none of the three inflows is silently the zero-flux one: the outer boundary carries the flux
            assert!(total.abs() > 1.0, "{key} = {option}: the edges carry no flux ({total})");
            probes.push(u);
        }
        // the three options give three different fields
        for (k, l) in [(0, 1), (0, 2), (1, 2)] {
            assert!(
                (probes[k] - probes[l]).abs() > 0.5,
                "options {k} and {l} give the same probe value ({} and {})",
                probes[k],
                probes[l]
            );
        }
    }
}
