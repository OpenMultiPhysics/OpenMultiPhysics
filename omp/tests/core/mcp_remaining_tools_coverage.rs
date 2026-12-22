//! Headless MCP dispatch coverage and physics/geometry checks for the 16 MCP tools not exercised
//! by the other `core/mcp_*.rs` tests:
//! `calibrate_model`, `analyze_psychoacoustics`, `pcb_kpis`, `optimize_pcb`, `export_pcb_changes`,
//! `render_view`, `render_animation`, `cad_brep_help`, `cad_brep_skill`, `cad_brep_batch`,
//! `cad_brep_measure`, `cad_brep_topology`, `cad_prep`, `cad_set_physics_role`,
//! `cad_detect_contacts_and_mates`, and `cad_connect_ports`.
//!
//! Independent references:
//! - RC step response (`calibrate_model`): for a series RC circuit driven by a step voltage `V = 5 V`,
//!   `v_C(t) = V (1 - exp(-t / (R C)))` and `i_R(t) = (V / R) exp(-t / (R C))`. Observing both
//!   `C1.voltage` and `R1.current` uniquely identifies `R` and `C`; Levenberg-Marquardt recovers
//!   `(R_true = 1500 Ohm, C_true = 1.8 uF)` from initial `(700 Ohm, 0.8 uF)` to within 1 %.
//! - Psychoacoustics (`analyze_psychoacoustics`): a 1 kHz pure sine tone with RMS pressure
//!   `p_rms = p_0 * 10^(60 / 20) = 0.02 Pa` (`p_0 = 20 uPa`) has unweighted SPL `L_Z = 60.0 dB SPL`,
//!   IEC 61672 A/C-weighted levels `L_A = L_C = 60.0 dB` (0 dB weighting at 1 kHz), free-field
//!   loudness level `L_N = 60 phon` by definition of the phon scale, loudness `N = 2^((60 - 40)/10)
//!   = 4.0 sone` (Zwicker / Stevens power law), sharpness `~1.0 acum` (reference 1 kHz 60 dB tone),
//!   prominent tone at `1000 Hz`, and zero modulation roughness/fluctuation.
//! - Microstrip PCB (`pcb_kpis`, `optimize_pcb`, `export_pcb_changes`): for a trace of width `0.28 mm`
//!   and thickness `0.035 mm` over `0.2 mm` FR-4 (`eps_r = 4.2`), static effective permittivity obeys
//!   `1 < eps_eff < eps_r` and Hammerstad-Jensen characteristic impedance is `~59 Ohm`.
//! - B-rep and assembly geometry (`cad_brep_*`, `cad_prep`, `cad_detect_contacts_and_mates`,
//!   `cad_connect_ports`): an axis-aligned box `0.2 x 0.1 x 0.05 m` has volume `1.0e-3 m^3`, surface
//!   area `0.07 m^2`, centroid `[0.1, 0.05, 0.025] m`, 6 planar faces, and 12 edges (Euler
//!   characteristic `V - E + F = 2`). Two identical boxes stacked with `dz = 0.05 m` meet flush on a
//!   `0.02 m^2` interface with normal `[0, 0, 1]` and zero gap. Mating `conveyor_out` at
//!   `[1.2, 0.0, 0.85] m` (`n = [+1, 0, 0]`) to `conveyor_in` at `[-1.2, 0.0, 0.85] m`
//!   (`n = [-1, 0, 0]`) translates the second conveyor by `+2.4 m` along `+x`, making the two ports
//!   coincident with anti-parallel normals (`dot = -1`).

use crate::common::{measure, rel};
use omp::mcp::tools::{Local, call_tool};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn call(l: &Local, tool: &str, args: Value) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn ok(l: &Local, tool: &str, args: Value) -> String {
    call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
}

fn json_of(l: &Local, tool: &str, args: Value) -> Value {
    let t = ok(l, tool, args);
    serde_json::from_str(&t).unwrap_or_else(|e| panic!("{tool}: not JSON ({e}): {t}"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("omp_mcp_remaining_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn close(got: f64, expected: f64, rel: f64, label: &str) {
    let denom = expected.abs().max(1e-12);
    let err = (got - expected).abs() / denom;
    assert!(
        got.is_finite() && err <= rel,
        "{label}: got={got:.9e}, expected={expected:.9e}, rel_err={err:.3e} > {rel:.1e}"
    );
}

#[test]
fn calibrate_model_recovers_rc_resistance_and_capacitance() {
    let dir = temp_dir("calibrate");
    let csv_path = dir.join("rc_synthetic.csv");

    // Exact analytic series-RC step response for V = 5 V, R_true = 1500 Ohm, C_true = 1.8 uF.
    let v_step = 5.0_f64;
    let r_true = 1500.0_f64;
    let c_true = 1.8e-6_f64;
    let tau = r_true * c_true;
    let mut csv = String::from("time,C1_voltage,R1_current\n");
    for k in 0..=50 {
        let t = (k as f64) * 1e-4; // 0 to 5 ms
        let e = (-t / tau).exp();
        let vc = v_step * (1.0 - e);
        let ir = (v_step / r_true) * e;
        csv.push_str(&format!("{t:.6},{vc:.8},{ir:.10}\n"));
    }
    std::fs::write(&csv_path, csv).expect("write synthetic RC CSV");

    let l = Local::new();
    ok(&l, "load_example", json!({"name": "el_rc_step"}));
    // Deliberately start far from truth (700 Ohm vs 1500 Ohm; 0.8 uF vs 1.8 uF).
    ok(&l, "set_case_param", json!({"name": "R_fit", "values": [700.0], "unit": "Ohm"}));
    ok(&l, "set_case_param", json!({"name": "C_fit", "values": [0.8e-6], "unit": "F"}));
    ok(&l, "set_param", json!({"component": "R1", "key": "r", "value": "[R_fit]"}));
    ok(&l, "set_param", json!({"component": "C1", "key": "c", "value": "[C_fit]"}));

    let out = ok(
        &l,
        "calibrate_model",
        json!({
            "data": csv_path.display().to_string(),
            "params": [
                {"name": "R_fit", "lo": 200.0, "hi": 5000.0, "initial": 700.0},
                {"name": "C_fit", "lo": 1.0e-7, "hi": 1.0e-5, "initial": 0.8e-6}
            ],
            "channels": [
                {"measured": "C1_voltage", "model": "C1.voltage"},
                {"measured": "R1_current", "model": "R1.current"}
            ],
            "method": "lm",
            "max_evals": 60,
            "apply": true
        }),
    );
    assert!(out.contains("fitted values written to the case parameters"), "{out}");
    assert!(out.contains("R2 1.000") || out.contains("R2 0.999"), "expected near-unity R^2: {out}");

    // Read back the applied case parameters from the live model via model_summary.
    let summary = ok(&l, "model_summary", json!({}));
    let parse_case_param = |name: &str| -> f64 {
        let prefix = format!("case param {name} [");
        let line = summary
            .lines()
            .find(|ln| ln.contains(&prefix))
            .unwrap_or_else(|| panic!("missing {name} in model_summary:\n{summary}"));
        let rhs = line.split("]: ").nth(1).unwrap_or_else(|| panic!("malformed line: {line}"));
        rhs.split_whitespace()
            .next()
            .unwrap()
            .parse::<f64>()
            .unwrap_or_else(|e| panic!("parse {name} from '{line}': {e}"))
    };
    let r_got = parse_case_param("R_fit");
    let c_got = parse_case_param("C_fit");
    // Trapezoidal/BDF integration step dt = 1e-5 s << tau = 2.7 ms gives < 1 % discretization error;
    // Levenberg-Marquardt recovers both R and C to better than 1e-3 relative accuracy.
    close(r_got, r_true, 1e-2, "calibrated R_fit [Ohm]");
    close(c_got, c_true, 1e-2, "calibrated C_fit [F]");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn analyze_psychoacoustics_matches_1khz_60db_reference_tone() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "psycho_1khz_60db"}));
    ok(&l, "add_component", json!({"kind": "el_ground", "name": "G"}));
    // 60 dB SPL re 20 uPa => p_rms = 0.02 Pa, peak amplitude = 0.02 * sqrt(2) Pa.
    let amp = 0.02_f64 * 2.0_f64.sqrt();
    ok(
        &l,
        "add_component",
        json!({"kind": "el_vsource", "name": "V1", "params": {"wave": "Sine", "amp": amp, "freq": 1000.0}}),
    );
    ok(&l, "add_component", json!({"kind": "el_resistor", "name": "R1", "params": {"r": 100.0}}));
    ok(&l, "connect", json!({"a": "V1", "interface_a": "p", "b": "R1", "interface_b": "p"}));
    ok(&l, "connect", json!({"a": "V1", "interface_a": "n", "b": "G", "interface_b": "p"}));
    ok(&l, "connect", json!({"a": "R1", "interface_a": "n", "b": "G", "interface_b": "p"}));
    let dt = 1.0 / 24000.0;
    ok(&l, "set_study", json!({"kind": "Transient", "t_end": 0.1, "dt": dt, "out_dt": dt}));
    ok(&l, "run_study", json!({}));

    let r = json_of(
        &l,
        "analyze_psychoacoustics",
        json!({"channel": "R1 | voltage", "field": "free", "time_varying": true}),
    );
    let lzeq = r["lzeq_db_spl"].as_f64().unwrap();
    let laeq = r["laeq_dba"].as_f64().unwrap();
    let lceq = r["lceq_dbc"].as_f64().unwrap();
    let phon = r["loudness_phon"].as_f64().unwrap();
    let sone = r["loudness_sone"].as_f64().unwrap();
    let acum = r["sharpness_acum"].as_f64().unwrap();
    let rough = r["roughness_asper"].as_f64().unwrap();
    let fluc = r["fluctuation_vacil"].as_f64().unwrap();
    let tone_hz = r["tonality"]["tone_freq_hz"].as_f64().unwrap();

    // Exact 60 dB SPL at 1 kHz; A- and C-weightings are 0 dB at 1 kHz (within 0.1 dB).
    assert!((lzeq - 60.0).abs() < 0.1, "L_Zeq={lzeq} vs 60.0 dB SPL");
    assert!((laeq - 60.0).abs() < 0.1, "L_Aeq={laeq} vs 60.0 dBA");
    assert!((lceq - 60.0).abs() < 0.1, "L_Ceq={lceq} vs 60.0 dBC");
    // 1 kHz 60 dB free-field tone => 60 phon, 4.0 sone (1/3-octave filterbank discretization ~1-3 %).
    assert!((phon - 60.0).abs() < 1.0, "loudness_phon={phon} vs 60 phon");
    assert!((sone - 4.0).abs() < 0.25, "loudness_sone={sone} vs 4.0 sone");
    // Reference 1 kHz 60 dB narrowband sound has sharpness ~1.0 acum (within 15 %).
    assert!((acum - 1.0).abs() < 0.15, "sharpness_acum={acum} vs 1.0 acum");
    // Pure unmodulated sinusoid has negligible roughness and fluctuation strength.
    assert!(rough < 1e-3, "roughness_asper={rough}");
    assert!(fluc < 1e-3, "fluctuation_vacil={fluc}");
    // Tone detector locates the 1 kHz spectral peak within one FFT bin (~6 Hz at 24 kHz).
    assert_eq!(r["tonality"]["prominent"].as_bool(), Some(true), "{r}");
    assert!((tone_hz - 1000.0).abs() < 10.0, "tone_freq_hz={tone_hz} vs 1000 Hz");
    // Stationary tone has consistent time-varying loudness percentiles.
    let n5 = r["time_varying_loudness"]["n5_sone"].as_f64().unwrap();
    let n50 = r["time_varying_loudness"]["n50_sone"].as_f64().unwrap();
    assert!(r["time_varying_loudness"]["frames"].as_u64().unwrap_or(0) > 10, "{r}");
    assert!((n5 - n50).abs() < 0.2 && (n50 - sone).abs() < 0.3, "n5={n5}, n50={n50}, sone={sone}");
}

/// Clean-room minimal 4-layer KiCad 8 board used to exercise `pcb_kpis`, `optimize_pcb`, and
/// `export_pcb_changes` sequentially (the MCP PCB tools share a session state).
const MINIMAL_KICAD8_PCB: &str = r#"(kicad_pcb (version 20240108) (generator "pcbnew")
  (title_block (title "McpPcbCoverage_4L"))
  (layers
    (0 "F.Cu" signal)
    (1 "In1.Cu" power)
    (2 "In2.Cu" power)
    (31 "B.Cu" signal)
  )
  (setup
    (stackup
      (layer "F.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 1" (type "prepreg") (thickness 0.2) (epsilon_r 4.2) (loss_tangent 0.018))
      (layer "In1.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 2" (type "core") (thickness 1.06) (epsilon_r 4.4) (loss_tangent 0.02))
      (layer "In2.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 3" (type "prepreg") (thickness 0.2) (epsilon_r 4.2) (loss_tangent 0.018))
      (layer "B.Cu" (type "copper") (thickness 0.035))
    )
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "VDD_3V3")
  (net 3 "SIG_A")
  (gr_rect (start 0 0) (end 80 60) (layer "Edge.Cuts"))
  (footprint "Package_QFN:QFN-32" (layer "F.Cu")
    (at 40 30 0)
    (property "Reference" "U1")
    (property "Value" "MCU_TEST")
    (property "Power" "2.5W")
    (pad "1" smd rect (at -2 0) (size 0.5 0.5) (layers "F.Cu") (net 2 "VDD_3V3"))
    (pad "2" smd rect (at 2 0) (size 0.5 0.5) (layers "F.Cu") (net 1 "GND"))
  )
  (footprint "Capacitor_SMD:C_0402" (layer "F.Cu")
    (at 35 30 90)
    (property "Reference" "C1")
    (property "Value" "100nF")
    (pad "1" smd rect (at -0.5 0) (size 0.5 0.5) (layers "F.Cu") (net 2 "VDD_3V3"))
    (pad "2" smd rect (at 0.5 0) (size 0.5 0.5) (layers "F.Cu") (net 1 "GND"))
  )
  (segment (start 40 25) (end 60 25) (width 0.28) (layer "F.Cu") (net 3))
  (via (at 35 31) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1))
  (zone (net 1) (net_name "GND") (layer "In1.Cu")
    (polygon (pts (xy 1 1) (xy 79 1) (xy 79 59) (xy 1 59)))
    (filled_polygon (pts (xy 1 1) (xy 79 1) (xy 79 59) (xy 1 59)))
  )
)"#;

/// Static Hammerstad-Jensen microstrip impedance with the finite strip thickness correction (E. Hammerstad and
/// O. Jensen, "Accurate models for microstrip computer-aided design", IEEE MTT-S Digest, 1980, pp. 407-409).
/// `w`, `h`, `t` in the same unit. Returns the characteristic impedance [Ohm] and the effective permittivity.
fn hammerstad_jensen(w: f64, h: f64, t: f64, er: f64) -> (f64, f64) {
    use std::f64::consts::{E, PI};
    const ETA0: f64 = 376.730_313_668; // impedance of free space [Ohm]
    let z01 = |u: f64| {
        let fu = 6.0 + (2.0 * PI - 6.0) * (-(30.666 / u).powf(0.7528)).exp();
        ETA0 / (2.0 * PI) * (fu / u + (1.0 + (2.0 / u).powi(2)).sqrt()).ln()
    };
    let (u, th) = (w / h, t / h);
    // width correction for the strip thickness (eqs. 6 and 7), for the vacuum and the dielectric line
    let coth = (6.517 * u).sqrt().cosh() / (6.517 * u).sqrt().sinh();
    let du1 = th / PI * (1.0 + 4.0 * E / (th * coth * coth)).ln();
    let dur = 0.5 * (1.0 + 1.0 / (er - 1.0).sqrt().cosh()) * du1;
    let (u1, ur) = (u + du1, u + dur);
    // effective permittivity of the line of width ur (eqs. 3 to 5), thickness correction (eq. 9)
    let a = 1.0
        + ((ur.powi(4) + (ur / 52.0).powi(2)) / (ur.powi(4) + 0.432)).ln() / 49.0
        + (1.0 + (ur / 18.1).powi(3)).ln() / 18.7;
    let b = 0.564 * ((er - 0.9) / (er + 3.0)).powf(0.053);
    let ee0 = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / ur).powf(-a * b);
    let ee = ee0 * (z01(u1) / z01(ur)).powi(2);
    (z01(ur) / ee.sqrt(), ee)
}

/// The L1 cross-section of `pcb_kpis` against the Hammerstad-Jensen microstrip formulas and a converged field solution.
///
/// The tool solves the 2-D quasi-TEM field problem (Galerkin linear triangles on a graded mesh, 4 refinements, open
/// box 32 substrate heights beyond the strip) for the stack-up of the board: w = 0.28 mm over h = 0.2 mm,
/// t = 35 um, eps_r = 4.2 (t / h = 0.175).
/// - Converged reference: an independent Galerkin solve with bilinear rectangles (graded mesh, element 4.5 um at the
///   strip, open box with a margin of 32 h at each side and above the trace, then twice that margin) gives eps_eff = 2.9919 and Z0 = 57.594 Ohm,
///   the same to 0.1 % as in the box with the 32 h margin. Stored here as numbers.
/// - Hammerstad-Jensen with the thickness correction gives eps_eff = 2.9837 (-0.27 % from the field) but Z0 = 59.143 Ohm
///   (+2.7 % from the field): its thickness correction is for t / h of a few percent. Without the correction
///   (zero thickness) the same independent solve at t = 2 um agrees with Hammerstad-Jensen within 0.3 % in eps_eff and
///   0.75 % in Z0, which is the accuracy of the closed form.
/// - The tool on its 4-refinement mesh: eps_eff = 3.0105 (+0.64 % from the field, +0.90 % from the closed form) and
///   Z0 = 56.889 Ohm (-1.22 % from the field, -3.81 % from the closed form: the sum of the closed form's +2.7 % and the
///   tool's mesh error).
#[test]
fn pcb_l1_cross_section_matches_microstrip_closed_form() {
    let l = Local::new();
    json_of(&l, "import_pcb", json!({"kicad_text": MINIMAL_KICAD8_PCB}));
    let kpis = json_of(&l, "pcb_kpis", json!({"fidelity": "L1"}));
    let z0 = kpis["l1_xsec"]["z0_ohm"].as_f64().unwrap();
    let eps_eff = kpis["l1_xsec"]["eps_eff"].as_f64().unwrap();
    let (z_hj, ee_hj) = hammerstad_jensen(0.28, 0.2, 0.035, 4.2);
    let (z_field, ee_field) = (57.594, 2.9919);
    measure("xsec_z0", z0, z_field);
    measure("xsec_eps_eff", eps_eff, ee_hj);
    // the closed form itself is 2.7 % above the field in Z0 and 0.3 % below it in eps_eff (thickness correction)
    assert!(rel(z_hj, z_field) < 0.035, "Hammerstad-Jensen Z0 {z_hj:.3} vs converged field {z_field} Ohm");
    assert!(rel(ee_hj, ee_field) < 0.005, "Hammerstad-Jensen eps_eff {ee_hj:.4} vs converged field {ee_field}");
    // the tool against the converged field: mesh error of the 4-refinement grid (observed -1.22 % in Z0, +0.64 % in
    // eps_eff), so 1.8 % and 1.0 %
    assert!(rel(z0, z_field) < 1.8e-2, "quasi-TEM solve z0_ohm={z0} vs converged field {z_field} Ohm");
    assert!(rel(eps_eff, ee_field) < 1.0e-2, "quasi-TEM solve eps_eff={eps_eff} vs converged field {ee_field}");
    // the tool against the closed form: eps_eff +0.90 % observed (1.5 % bound); Z0 -3.81 % observed = closed form
    // +2.7 % (thickness correction) and mesh -1.2 %, bound 4.2 %
    assert!(rel(eps_eff, ee_hj) < 1.5e-2, "quasi-TEM solve eps_eff={eps_eff} vs Hammerstad-Jensen {ee_hj:.4}");
    assert!(rel(z0, z_hj) < 4.2e-2, "quasi-TEM solve z0_ohm={z0} vs Hammerstad-Jensen {z_hj:.3} Ohm");
}

#[test]
fn pcb_kpis_optimize_pcb_and_export_pcb_changes_workflow() {
    let dir = temp_dir("pcb");
    let out_pcb = dir.join("patched.kicad_pcb");
    let l = Local::new();

    let imp = json_of(&l, "import_pcb", json!({"kicad_text": MINIMAL_KICAD8_PCB}));
    assert_eq!(imp["board_name"].as_str(), Some("McpPcbCoverage_4L"), "{imp}");
    assert_eq!(imp["copper_layers"].as_u64(), Some(4), "{imp}");

    // 1. pcb_kpis at L1 fidelity: check physical microstrip bounds (1 < eps_eff < eps_r = 4.2, Z0 ~ 59 Ohm).
    let kpis = json_of(&l, "pcb_kpis", json!({"fidelity": "L1"}));
    assert_eq!(kpis["board_name"].as_str(), Some("McpPcbCoverage_4L"), "{kpis}");
    assert_eq!(kpis["fidelity"].as_str(), Some("L1"), "{kpis}");
    let z0 = kpis["l1_xsec"]["z0_ohm"].as_f64().unwrap();
    let eps_eff = kpis["l1_xsec"]["eps_eff"].as_f64().unwrap();
    assert!(eps_eff > 1.0 && eps_eff < 4.2, "microstrip eps_eff={eps_eff} outside (1, 4.2)");
    assert!(z0 > 45.0 && z0 < 75.0, "microstrip z0_ohm={z0} outside physical range");
    // The comparison of this cross-section with the closed form is in `pcb_l1_cross_section_matches_microstrip_closed_form`.
    assert!(kpis["l1_pdn_dc"]["worst_ir_drop_mv"].as_f64().is_some_and(f64::is_finite), "{kpis}");

    // 2. optimize_pcb in decap mode and trace_yield mode (plus bad-mode rejection).
    let decap = json_of(&l, "optimize_pcb", json!({"mode": "decap", "max_evals": 10, "wall_budget_s": 5.0}));
    assert!(decap["initial_peak_z_ohm"].as_f64().is_some_and(|v| v > 0.0 && v.is_finite()), "{decap}");
    assert!(decap["optimized_peak_z_ohm"].as_f64().is_some_and(|v| v > 0.0 && v.is_finite()), "{decap}");
    assert!(!decap["selected_decaps"].as_array().unwrap().is_empty(), "{decap}");

    let ty = json_of(
        &l,
        "optimize_pcb",
        json!({"mode": "trace_yield", "max_evals": 200, "target_z_ohm": 59.0, "tol_pct": 10.0, "seed": 42}),
    );
    assert_eq!(ty["n_samples"].as_u64(), Some(200), "{ty}");
    let nom_z = ty["nominal_z_ohm"].as_f64().unwrap();
    // Reference: Hammerstad-Jensen microstrip written out below for w = 0.28 mm, h = 0.2 mm (prepreg between F.Cu and
    // In1.Cu), t = 35 um, eps_r = 4.2: Z0 = 59.14 Ohm (without the thickness correction 61.03 Ohm; the closed forms
    // of Schneider / Wheeler give 61.1 Ohm and eps_eff = 3.117 for the thin strip). The tool evaluates the line at
    // 1 GHz, where the Kirschning-Jansen dispersion of this 0.2 mm line changes Z0 by less than 0.01 %; 0.5 % also
    // covers the rounding of the stack-up lookup.
    let (z_ref, _) = hammerstad_jensen(0.28, 0.2, 0.035, 4.2);
    assert!((z_ref - 59.14).abs() < 0.01, "reference implementation drifted: {z_ref}");
    assert!((nom_z - z_ref).abs() / z_ref < 5e-3, "nominal_z_ohm={nom_z} vs Hammerstad-Jensen {z_ref:.3} Ohm");
    assert!(ty["yield_pct"].as_f64().unwrap() > 80.0, "expected high yield centered on 59 Ohm: {ty}");

    let err = call(&l, "optimize_pcb", json!({"mode": "invalid_mode"})).unwrap_err();
    assert!(err.contains("unknown optimize_pcb mode"), "{err}");

    // 3. export_pcb_changes: move and re-value C1 while preserving existing copper routing verbatim.
    let exp = json_of(
        &l,
        "export_pcb_changes",
        json!({
            "changes": [{"refdes": "C1", "new_pos_mm": [36.5, 30.0], "new_value": "220nF"}],
            "out_path": out_pcb.display().to_string()
        }),
    );
    assert_eq!(exp["applied_refdes"], json!(["C1"]), "{exp}");
    assert_eq!(exp["missing_refdes"], json!([]), "{exp}");
    let diff = exp["unified_diff"].as_str().unwrap();
    assert!(diff.contains("36.5000") && diff.contains("220nF"), "{diff}");
    let written = std::fs::read_to_string(&out_pcb).expect("read patched.kicad_pcb");
    assert!(written.contains("(segment (start 40 25) (end 60 25) (width 0.28) (layer \"F.Cu\") (net 3))"));
    assert!(written.contains("\"220nF\""));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn render_view_and_render_animation_write_raster_images_and_gif() {
    let dir = temp_dir("render");
    let view_path = dir.join("pendulum_view.png");
    let anim_path = dir.join("pendulum_anim.png");

    let l = Local::new();
    ok(&l, "load_example", json!({"name": "pendulum"}));

    // 1. render_view with software raster preset (headless, no GPU required).
    let rv = json_of(
        &l,
        "render_view",
        json!({
            "preset": "raster",
            "width": 160,
            "height": 120,
            "out": view_path.display().to_string()
        }),
    );
    assert_eq!(rv["preset"].as_str(), Some("raster"), "{rv}");
    assert_eq!(rv["backend"].as_str(), Some("cpu_raster"), "{rv}");
    assert_eq!((rv["width"].as_u64(), rv["height"].as_u64()), (Some(160), Some(120)), "{rv}");
    let png_bytes = std::fs::read(&view_path).expect("read rendered PNG");
    assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "invalid PNG header");
    let sidecar = PathBuf::from(rv["sidecar"].as_str().unwrap());
    assert!(sidecar.is_file(), "missing sidecar {}", sidecar.display());

    // 2. render_animation turntable with 3 raster frames and built-in GIF encoding (no ffmpeg needed).
    let ra = json_of(
        &l,
        "render_animation",
        json!({
            "preset": "raster",
            "width": 160,
            "height": 120,
            "orbit": {"turns": 1.0, "frames": 3},
            "video": "gif",
            "fps": 5,
            "out": anim_path.display().to_string()
        }),
    );
    assert_eq!(ra["frames_requested"].as_u64(), Some(3), "{ra}");
    assert_eq!(ra["frames_written"].as_u64(), Some(3), "{ra}");
    let files = ra["files"].as_array().unwrap();
    assert_eq!(files.len(), 3, "{ra}");
    for f in files {
        let p = PathBuf::from(f.as_str().unwrap());
        let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("read frame {}: {e}", p.display()));
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "frame {} not PNG", p.display());
    }
    let gif_path = PathBuf::from(ra["video"].as_str().unwrap());
    let gif_bytes = std::fs::read(&gif_path).expect("read rendered GIF");
    assert!(gif_bytes.starts_with(b"GIF89a") || gif_bytes.starts_with(b"GIF87a"), "invalid GIF header");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cad_brep_help_skill_batch_measure_and_topology() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "brep_coverage"}));

    // 1. cad_brep_help filtered to solid.box.
    let help = json_of(&l, "cad_brep_help", json!({"filter": "solid.box"}));
    assert!(help["count"].as_u64().unwrap_or(0) >= 1, "{help}");
    assert!(
        help["commands"].as_array().unwrap().iter().any(|c| c["id"].as_str() == Some("solid.box")),
        "{help}"
    );

    // 2. cad_brep_skill list and specific skill retrieval.
    let skills = json_of(&l, "cad_brep_skill", json!({}));
    assert!(!skills["skills"].as_array().unwrap().is_empty(), "{skills}");
    let editing = json_of(&l, "cad_brep_skill", json!({"name": "editing"}));
    assert!(editing["content"].as_str().is_some_and(|s| s.len() > 100), "{editing}");

    // 3. cad_brep_batch creates a 200 x 100 x 50 mm B-rep box (0.2 x 0.1 x 0.05 m).
    let batch = json_of(
        &l,
        "cad_brep_batch",
        json!({
            "assembly": "brep_box",
            "steps": [
                {"command": "solid.box", "params": {"length": 200.0, "width": 100.0, "height": 50.0}}
            ]
        }),
    );
    assert_eq!(batch["assembly"].as_str(), Some("brep_box"), "{batch}");

    // 4. cad_brep_measure checks exact volume (1e-3 m^3), surface area (0.07 m^2) and centroid.
    let meas = json_of(&l, "cad_brep_measure", json!({"assembly": "brep_box"}));
    let m = &meas["measure"];
    assert_eq!(m["body_count"].as_u64(), Some(1), "{meas}");
    assert_eq!(m["closed_count"].as_u64(), Some(1), "{meas}");
    close(m["total_volume_m3"].as_f64().unwrap(), 0.2 * 0.1 * 0.05, 1e-9, "B-rep box volume");
    close(m["total_area_m2"].as_f64().unwrap(), 2.0 * (0.2 * 0.1 + 0.1 * 0.05 + 0.05 * 0.2), 1e-9, "B-rep box area");
    close(m["centroid_m"][0].as_f64().unwrap(), 0.1, 1e-9, "centroid x");
    close(m["centroid_m"][1].as_f64().unwrap(), 0.05, 1e-9, "centroid y");
    close(m["centroid_m"][2].as_f64().unwrap(), 0.025, 1e-9, "centroid z");

    // 5. cad_brep_topology checks 6 planar faces, 12 edges, and summed face area = 0.07 m^2.
    let topo = json_of(&l, "cad_brep_topology", json!({"assembly": "brep_box"}));
    let bodies = topo["bodies"].as_array().unwrap();
    assert_eq!(bodies.len(), 1, "{topo}");
    let faces = bodies[0]["faces"].as_array().unwrap();
    let edges = bodies[0]["edges"].as_array().unwrap();
    assert_eq!(faces.len(), 6, "box must have 6 faces");
    assert_eq!(edges.len(), 12, "box must have 12 edges");
    assert!(faces.iter().all(|f| f["surface_kind"].as_str() == Some("planar")));
    let sum_face_area: f64 = faces.iter().map(|f| f["area_m2"].as_f64().unwrap()).sum();
    close(sum_face_area, 0.07, 1e-9, "sum of B-rep face areas");
}

#[test]
fn cad_prep_physics_role_and_contact_mate_detection() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "cad_prep_mates"}));
    ok(
        &l,
        "cad_add_feature",
        json!({"kind": "Box", "name": "b1", "part": "p1", "assembly": "stack", "params": {"size": [0.2, 0.1, 0.05]}}),
    );
    ok(
        &l,
        "cad_add_feature",
        json!({"kind": "Box", "name": "b2", "part": "p2", "assembly": "stack", "params": {"size": [0.2, 0.1, 0.05]}}),
    );
    // Stack p2 flush on top of p1 (dz = 0.05 m => touching 0.2 x 0.1 = 0.02 m^2 interface).
    ok(&l, "cad_set_instance_transform", json!({"assembly": "stack", "instance": "p2", "pos": [0.0, 0.0, 0.05]}));

    // 1. cad_set_physics_role assigns FeSolid to p1.
    let role = json_of(&l, "cad_set_physics_role", json!({"assembly": "stack", "instance": "p1", "role": "FeSolid"}));
    assert_eq!(role["role"].as_str(), Some("FeSolid"), "{role}");
    assert_eq!(role["updated_instances"], json!(["p1"]), "{role}");

    // 2. cad_detect_contacts_and_mates finds the flush BondedContact and adds a fixed_joint.
    let mates = json_of(
        &l,
        "cad_detect_contacts_and_mates",
        json!({"assembly": "stack", "tolerance": 0.002, "apply": true}),
    );
    assert_eq!(mates["count"].as_u64(), Some(1), "{mates}");
    assert_eq!(mates["joints_added"].as_u64(), Some(1), "{mates}");
    assert_eq!(mates["added_joints"][0]["omp_kind"].as_str(), Some("fixed_joint"), "{mates}");
    let rel0 = &mates["relations"][0];
    close(rel0["contact_area_m2"].as_f64().unwrap(), 0.2 * 0.1, 1e-6, "bonded contact area");
    assert!(rel0["gap_m"].as_f64().unwrap().abs() < 1e-9, "gap_m={}", rel0["gap_m"]);
    assert!(rel0["axis"][2].as_f64().unwrap().abs() > 0.999, "expected z-normal axis: {rel0}");

    // 3. cad_prep heal_mesh verifies watertight 8-vertex, 12-triangle box mesh.
    let prep = json_of(&l, "cad_prep", json!({"assembly": "stack", "part": "p1", "op": "heal_mesh", "apply": false}));
    assert_eq!(prep["op"].as_str(), Some("heal_mesh"), "{prep}");
    assert_eq!(prep["result_verts"].as_u64(), Some(8), "{prep}");
    assert_eq!(prep["result_tris"].as_u64(), Some(12), "{prep}");
    assert_eq!(prep["report"]["is_watertight"].as_bool(), Some(true), "{prep}");
    assert_eq!(prep["report"]["open_boundary_edges"].as_u64(), Some(0), "{prep}");
    assert_eq!(prep["report"]["non_manifold_edges"].as_u64(), Some(0), "{prep}");
}

#[test]
fn cad_connect_ports_aligns_two_conveyors_flush_and_antiparallel() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "conveyor_line"}));
    let a = json_of(&l, "cad_insert_parametric_asset", json!({"asset_id": "powered_belt_conveyor", "name": "conv_a"}));
    let _b = json_of(&l, "cad_insert_parametric_asset", json!({"asset_id": "powered_belt_conveyor", "name": "conv_b"}));

    let port_of = |meta: &Value, name: &str| -> Value {
        meta["ports"]
            .as_array()
            .unwrap()
            .iter()
            .find(|pt| pt["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("port '{name}' not found in {meta}"))
            .clone()
    };
    let out_a = port_of(&a["metadata"], "conveyor_out");

    // Mate conv_b's conveyor_in flush and anti-parallel against conv_a's conveyor_out.
    let mated = json_of(
        &l,
        "cad_connect_ports",
        json!({
            "assembly_a": "conv_a",
            "port_a": "conveyor_out",
            "asset_id_a": "powered_belt_conveyor",
            "assembly_b": "conv_b",
            "port_b": "conveyor_in",
            "asset_id_b": "powered_belt_conveyor"
        }),
    );
    let in_b = port_of(&mated["updated_meta_b"], "conveyor_in");
    let out_b = port_of(&mated["updated_meta_b"], "conveyor_out");

    // Coincident port origins: conv_b.conveyor_in == conv_a.conveyor_out == [1.2, 0.0, 0.85] m.
    for k in 0..3 {
        let pa = out_a["pos_m"][k].as_f64().unwrap();
        let pb = in_b["pos_m"][k].as_f64().unwrap();
        assert!((pa - pb).abs() < 1e-9, "port coord {k}: {pa} vs {pb}");
    }
    // Anti-parallel normals: dot(n_a, n_b) = -1, aligned up vectors: dot(u_a, u_b) = +1.
    let dot = |u: &Value, v: &Value| -> f64 {
        (0..3).map(|k| u[k].as_f64().unwrap() * v[k].as_f64().unwrap()).sum()
    };
    let n_dot = dot(&out_a["normal"], &in_b["normal"]);
    let u_dot = dot(&out_a["up"], &in_b["up"]);
    assert!((n_dot + 1.0).abs() < 1e-9, "port normals not anti-parallel: dot={n_dot}");
    assert!((u_dot - 1.0).abs() < 1e-9, "port up vectors not aligned: dot={u_dot}");
    // Second conveyor outlet advances by one full 2.4 m conveyor length to x = +3.6 m.
    close(out_b["pos_m"][0].as_f64().unwrap(), 3.6, 1e-9, "conv_b conveyor_out x");
}
