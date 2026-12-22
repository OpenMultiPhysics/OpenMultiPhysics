//! Exports of a reduced system: the C99 header carries the operators as const arrays and the step /
//! output functions (text checked, not compiled), the ONNX model is a well-formed ModelProto, a
//! `.omprom` file round-trips, and the `ctl_rom` block runtime reproduces `ReducedSystem::simulate`.

use omp::rom::block::RomBlock;
use omp::rom::export_c::{pod_decoder_c99, reduced_system_c99};
use omp::rom::export_onnx::{pod_decoder_onnx, reduced_system_step_onnx};
use omp::rom::io::{load_system, save_system};
use omp::rom::linalg::DMat;
use omp::rom::{Pod, PodOptions, ReducedSystem, TimeMode};

fn system(quadratic: bool) -> ReducedSystem {
    let a = DMat::from_rows(&[vec![-1.0, 2.0], vec![-2.0, -1.0]]).unwrap();
    let b = DMat::from_rows(&[vec![1.0], vec![0.5]]).unwrap();
    let mut s = ReducedSystem::linear("test rom", a, b, TimeMode::Continuous { max_step: 0.01 });
    s.c = vec![0.1, -0.2];
    if quadratic {
        s.h = DMat::from_rows(&[vec![0.01, 0.02, 0.03], vec![-0.01, 0.0, 0.05]]).unwrap();
    }
    s.x0 = vec![0.5, -0.25];
    s.input_names = vec!["heat input".into()];
    s.input_units = vec!["W".into()];
    s
}

#[test]
fn c99_header_has_operators_and_functions() {
    let sys = system(true);
    let c = reduced_system_c99(&sys, "Heat Sink ROM");
    for needle in [
        "#ifndef HEAT_SINK_ROM_H",
        "#define HEAT_SINK_ROM_NX 2",
        "#define HEAT_SINK_ROM_NU 1",
        "#define HEAT_SINK_ROM_NQ 3",
        "static const double HEAT_SINK_ROM_A[2][2] = {",
        "static const double HEAT_SINK_ROM_H[2][3] = {",
        "static const double HEAT_SINK_ROM_B[2][1] = {",
        "static void heat_sink_rom_init(double x[HEAT_SINK_ROM_NX])",
        "static void heat_sink_rom_rhs(",
        "static void heat_sink_rom_step(double x[HEAT_SINK_ROM_NX], const double u[], double dt)",
        "static void heat_sink_rom_output(",
        "#endif",
    ] {
        assert!(c.contains(needle), "C99 export lacks `{needle}`:\n{c}");
    }
    // every operator entry survives the export bit for bit (shortest round-trip exponent notation, row-major)
    let array_values = |name: &str| -> Vec<f64> {
        let start = c.find(&format!("static const double {name}[")).expect(name);
        let body = &c[start..];
        let body = &body[body.find('{').unwrap() + 1..body.find("};").unwrap()];
        body.split(|ch: char| ch == ',' || ch.is_whitespace())
            .filter(|t| !t.is_empty())
            .map(|t| t.parse::<f64>().unwrap_or_else(|_| panic!("{name}: `{t}` is not a C double literal")))
            .collect()
    };
    assert_eq!(array_values("HEAT_SINK_ROM_A"), sys.a.data);
    assert_eq!(array_values("HEAT_SINK_ROM_H"), sys.h.data);
    assert_eq!(array_values("HEAT_SINK_ROM_B"), sys.b.data);
    assert_eq!(array_values("HEAT_SINK_ROM_C"), sys.c);
    assert_eq!(array_values("HEAT_SINK_ROM_X0"), sys.x0);
    // operator values survive in a C-parsable form (exponent notation)
    assert!(c.contains("-2e0"), "A[1][0] = -2 should appear as -2e0");
    assert!(!c.contains("NaN") && !c.contains("inf"));
    assert_eq!(c.matches('{').count(), c.matches('}').count(), "unbalanced braces");
    // POD decoder
    let snaps: Vec<Vec<f64>> = (0..5).map(|j| (0..10).map(|i| ((i * j) as f64 * 0.3).sin()).collect()).collect();
    let pod = Pod::fit(&snaps, &PodOptions::default()).unwrap();
    let d = pod_decoder_c99(&pod, "plate_T", "T");
    assert!(d.contains("#define PLATE_T_N 10") && d.contains("static void plate_t_decode("));
}

#[test]
fn onnx_models_are_well_formed() {
    for quadratic in [false, true] {
        let sys = system(quadratic);
        let bytes = reduced_system_step_onnx(&sys, 0.01);
        // ModelProto: field 1 (ir_version) varint 8 first, then the producer name
        assert_eq!(&bytes[..2], &[0x08, 0x08]);
        let text = String::from_utf8_lossy(&bytes);
        for needle in ["OpenMultiPhysics", "x_next", "Gemm", "transB"] {
            assert!(text.contains(needle), "ONNX model lacks {needle}");
        }
        assert_eq!(text.contains("Unsqueeze"), quadratic);
    }
    let snaps: Vec<Vec<f64>> = (0..5).map(|j| (0..10).map(|i| ((i * j) as f64 * 0.3).sin()).collect()).collect();
    let pod = Pod::fit(&snaps, &PodOptions::default()).unwrap();
    let bytes = pod_decoder_onnx(&pod);
    assert!(String::from_utf8_lossy(&bytes).contains("field"));
}

#[test]
fn rom_file_round_trip_and_block_runtime() {
    let sys = system(true);
    let path = std::env::temp_dir().join(format!("omp_rom_test_{}.omprom", std::process::id()));
    save_system(&path, &sys).unwrap();
    let back = load_system(&path).unwrap();
    assert_eq!(back, sys);
    let mut blk = RomBlock::load(path.to_str().unwrap(), "", false).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(blk.n_in, 1);
    let dt = 0.05;
    let inputs: Vec<Vec<f64>> = (0..40).map(|k| vec![(k as f64 * 0.2).sin()]).collect();
    let traj = sys.simulate(&sys.x0, &inputs, dt);
    // the block evaluates at the first sample, then advances with the input of the new instant held
    // over the interval before it (zero-order hold of the value set at the step)
    let y0 = blk.step(0.0, &inputs[0]);
    let e0 = sys.output(&traj[0], &inputs[0]);
    assert!((y0[0] - e0[0]).abs() < 1e-14);
    let mut x = sys.x0.clone();
    for k in 1..40 {
        let y = blk.step(dt, &inputs[k]);
        sys.step(&mut x, &inputs[k], dt);
        let want = sys.output(&x, &inputs[k]);
        for (a, b) in y.iter().zip(&want) {
            assert!((a - b).abs() < 1e-12);
        }
    }
}
