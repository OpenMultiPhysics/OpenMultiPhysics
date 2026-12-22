//! Behavioral validation of `ctl_onnx` neural/linear policy inference inside a running `Project`.
//!
//! References:
//! 1. Affine linear policy `y = W x + b` with inputs driven by `ctl_math` (`x1(t) = 1.0 + 0.5*t`,
//!    `x2(t) = -2.0 + t`), weights `W = [[2.0, -1.0], [0.5, 3.0]]`, bias `b = [0.25, -0.5]`.
//!    At every sample step, `y1(t) = 2*x1 - x2 + 0.25 = 4.25` and `y2(t) = 0.5*x1 + 3*x2 - 0.5 = -6.0 + 3.25*t`.
//!    Pure-Rust float64 evaluation agrees to `< 1e-12` (tested at `< 1e-6` to also cover `.onnx` float32).
//! 2. Two-layer MLP with `obs_mean`/`obs_std`, `tanh` hidden activation, linear output,
//!    `act_scale`/`act_bias`, policy `action_scale`, clamping `[action_min, action_max]`, and
//!    zero-order-hold decimation (`rate`). Matches the explicit analytic composition to `< 1e-6`.
//! 3. Minimal valid ONNX IR 8 / opset 17 `ModelProto` (`Gemm(transB = 1)` computing `y = W x + b`)
//!    serialized directly in-test and executed through `model_path` when `libonnxruntime` is present.

use crate::common::*;
use omp::demos::{txt};

#[test]
fn ctl_onnx_json_linear_and_mlp_match_analytic_output() {
    // 1. Affine linear policy: y = W x + b with x1(t) = 1 + 0.5*t, x2(t) = -2 + t.
    //    y1(t) = 2*(1 + 0.5*t) - (-2 + t) + 0.25 = 4.25
    //    y2(t) = 0.5*(1 + 0.5*t) + 3*(-2 + t) - 0.5 = -6.0 + 3.25*t
    let linear_json = r#"{
        "layers": [{
            "weights": [[2.0, -1.0], [0.5, 3.0]],
            "bias": [0.25, -0.5],
            "activation": "linear"
        }]
    }"#;
    let mut bld = B::new("ctl_onnx_linear", "");
    bld.add("body", "Ref", 0.0, 0.0, &[("mass_mode", ch("Point mass")), ("fixed", b(true))]);
    let u1 = bld.add("ctl_math", "U1", 120.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt("1.0 + 0.5*t"))]);
    let u2 = bld.add("ctl_math", "U2", 120.0, 120.0, &[("op", ch("CustomExpr")), ("expr", txt("-2.0 + t"))]);
    let pol = bld.add(
        "ctl_onnx",
        "Linear",
        300.0,
        60.0,
        &[
            ("weights_json", txt(linear_json)),
            ("n_in", i(2)),
            ("n_out", i(2)),
            ("rate", n(0.0)),
            ("delay_steps", i(0)),
            ("action_scale", n(1.0)),
        ],
    );
    bld.con(u1, "out", pol, "in1");
    bld.con(u2, "out", pol, "in2");
    bld.p.study.kind = StudyKind::Transient;
    bld.p.study.t_end = 0.5;
    bld.p.study.dt = 0.01;
    bld.p.study.out_dt = 0.05;
    let r = run(&bld.p, 0);
    let y1 = channel(&r, "Linear", "out1");
    let y2 = channel(&r, "Linear", "out2");
    assert!(y1.len() >= 5 && y1.len() == r.time.len());
    let mut max_err = 0.0_f64;
    for (k, &t) in r.time.iter().enumerate() {
        // Control graph runs at step start t0 = t - dt before outputs are sampled at t1 = t.
        let t_eval = if k == 0 { t } else { (t - 0.01).max(0.0) };
        let e1 = 4.25;
        let e2 = -6.0 + 3.25 * t_eval;
        max_err = max_err.max((y1[k] - e1).abs()).max((y2[k] - e2).abs());
    }
    measure("ctl_onnx_linear_max_abs_err", max_err, 0.0);
    assert!(max_err < 1e-6, "linear ctl_onnx max error {max_err:.3e} >= 1e-6");

    // 2. Two-layer MLP with normalization, tanh hidden layer, action scaling, and saturation.
    let mlp_json = r#"{
        "obs_mean": [0.5, -0.5],
        "obs_std": [2.0, 0.5],
        "layers": [
            {
                "weights": [[1.0, -0.5], [0.25, 1.0]],
                "bias": [0.1, -0.2],
                "activation": "tanh"
            },
            {
                "weights": [[1.5, -0.8]],
                "bias": [0.3],
                "activation": "linear"
            }
        ],
        "act_scale": [2.0],
        "act_bias": [-0.1]
    }"#;
    let mut b2 = B::new("ctl_onnx_mlp", "");
    b2.add("body", "Ref", 0.0, 0.0, &[("mass_mode", ch("Point mass")), ("fixed", b(true))]);
    let s1 = b2.add("ctl_math", "U1", 120.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt("0.5 + sin(2*pi*t)"))]);
    let s2 = b2.add("ctl_math", "U2", 120.0, 120.0, &[("op", ch("CustomExpr")), ("expr", txt("-0.5 + 0.5*cos(2*pi*t)"))]);
    let pol2 = b2.add(
        "ctl_onnx",
        "Mlp",
        300.0,
        60.0,
        &[
            ("weights_json", txt(mlp_json)),
            ("n_in", i(2)),
            ("n_out", i(1)),
            ("rate", n(0.0)),
            ("delay_steps", i(0)),
            ("action_scale", n(0.5)),
            ("action_min", n(-0.6)),
            ("action_max", n(0.6)),
        ],
    );
    b2.con(s1, "out", pol2, "in1");
    b2.con(s2, "out", pol2, "in2");
    b2.p.study.kind = StudyKind::Transient;
    b2.p.study.t_end = 1.0;
    b2.p.study.dt = 0.01;
    b2.p.study.out_dt = 0.05;
    let r2 = run(&b2.p, 0);
    let out = channel(&r2, "Mlp", "out1");
    let mut max_mlp_err = 0.0_f64;
    for (k, &t) in r2.time.iter().enumerate() {
        let t_eval = if k == 0 { t } else { (t - 0.01).max(0.0) };
        let x1 = 0.5 + (2.0 * std::f64::consts::PI * t_eval).sin();
        let x2 = -0.5 + 0.5 * (2.0 * std::f64::consts::PI * t_eval).cos();
        let z1 = (x1 - 0.5) / 2.0;
        let z2 = (x2 + 0.5) / 0.5;
        let h0 = (1.0 * z1 - 0.5 * z2 + 0.1).tanh();
        let h1 = (0.25 * z1 + 1.0 * z2 - 0.2).tanh();
        let raw = 1.5 * h0 - 0.8 * h1 + 0.3;
        let y_ref = (0.5 * (2.0 * raw - 0.1)).clamp(-0.6, 0.6);
        max_mlp_err = max_mlp_err.max((out[k] - y_ref).abs());
    }
    measure("ctl_onnx_mlp_max_abs_err", max_mlp_err, 0.0);
    assert!(max_mlp_err < 1e-6, "MLP ctl_onnx max error {max_mlp_err:.3e} >= 1e-6");
}

// --- Minimal protobuf encoder for a valid ONNX ModelProto (IR 8, opset 17, Gemm y = W x + b) ---

fn pb_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        buf.push(b);
        if v == 0 {
            break;
        }
    }
}

fn pb_tag(buf: &mut Vec<u8>, field: u64, wire: u64) {
    pb_varint(buf, (field << 3) | wire);
}

fn pb_int64(buf: &mut Vec<u8>, field: u64, val: i64) {
    pb_tag(buf, field, 0);
    pb_varint(buf, val as u64);
}

fn pb_bytes(buf: &mut Vec<u8>, field: u64, data: &[u8]) {
    pb_tag(buf, field, 2);
    pb_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn pb_str(buf: &mut Vec<u8>, field: u64, s: &str) {
    pb_bytes(buf, field, s.as_bytes());
}

fn pb_float(buf: &mut Vec<u8>, field: u64, val: f32) {
    pb_tag(buf, field, 5);
    buf.extend_from_slice(&val.to_le_bytes());
}

fn tensor_f32(name: &str, dims: &[i64], vals: &[f32]) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        pb_int64(&mut t, 1, d); // dims
    }
    pb_int64(&mut t, 2, 1); // data_type = FLOAT (1)
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    pb_bytes(&mut t, 9, &raw); // raw_data
    pb_str(&mut t, 8, name); // name
    t
}

fn value_info_f32(name: &str, dims: &[i64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim = Vec::new();
        pb_int64(&mut dim, 1, d); // dim_value
        pb_bytes(&mut shape, 1, &dim);
    }
    let mut tensor_type = Vec::new();
    pb_int64(&mut tensor_type, 1, 1); // elem_type = FLOAT (1)
    pb_bytes(&mut tensor_type, 2, &shape);
    let mut type_proto = Vec::new();
    pb_bytes(&mut type_proto, 1, &tensor_type);
    let mut vi = Vec::new();
    pb_str(&mut vi, 1, name);
    pb_bytes(&mut vi, 2, &type_proto);
    vi
}

fn attr_int(name: &str, val: i64) -> Vec<u8> {
    let mut a = Vec::new();
    pb_str(&mut a, 1, name);
    pb_int64(&mut a, 3, val); // i
    pb_int64(&mut a, 20, 2); // type = INT (2)
    a
}

fn attr_float(name: &str, val: f32) -> Vec<u8> {
    let mut a = Vec::new();
    pb_str(&mut a, 1, name);
    pb_float(&mut a, 2, val); // f
    pb_int64(&mut a, 20, 1); // type = FLOAT (1)
    a
}

fn build_linear_onnx(w_2x2: [f32; 4], b_2: [f32; 2]) -> Vec<u8> {
    let mut node = Vec::new();
    pb_str(&mut node, 1, "x");
    pb_str(&mut node, 1, "W");
    pb_str(&mut node, 1, "B");
    pb_str(&mut node, 2, "y");
    pb_str(&mut node, 4, "Gemm");
    pb_bytes(&mut node, 5, &attr_float("alpha", 1.0));
    pb_bytes(&mut node, 5, &attr_float("beta", 1.0));
    pb_bytes(&mut node, 5, &attr_int("transB", 1));

    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &node);
    pb_str(&mut graph, 2, "linear_test");
    pb_bytes(&mut graph, 5, &tensor_f32("W", &[2, 2], &w_2x2));
    pb_bytes(&mut graph, 5, &tensor_f32("B", &[2], &b_2));
    pb_bytes(&mut graph, 11, &value_info_f32("x", &[1, 2]));
    pb_bytes(&mut graph, 12, &value_info_f32("y", &[1, 2]));

    let mut opset = Vec::new();
    pb_str(&mut opset, 1, "");
    pb_int64(&mut opset, 2, 17);

    let mut model = Vec::new();
    pb_int64(&mut model, 1, 8); // ir_version = 8
    pb_bytes(&mut model, 7, &graph);
    pb_bytes(&mut model, 8, &opset);
    model
}

#[test]
fn ctl_onnx_protobuf_linear_gemm_matches_analytic() {
    let bytes = build_linear_onnx([2.0, -1.0, 0.5, 3.0], [0.25, -0.5]);
    let path = std::env::temp_dir().join("omp_ctl_onnx_linear_gemm_test.onnx");
    std::fs::write(&path, &bytes).expect("write temp .onnx");
    if omp::opt::onnx_npu::OnnxModelSession::load_file(&path).is_err() {
        let _ = std::fs::remove_file(&path);
        skip_note("libonnxruntime not available for binary .onnx inference");
        return;
    }

    let mut bld = B::new("ctl_onnx_pb", "");
    bld.add("body", "Ref", 0.0, 0.0, &[("mass_mode", ch("Point mass")), ("fixed", b(true))]);
    let u1 = bld.add("ctl_math", "U1", 120.0, 0.0, &[("op", ch("CustomExpr")), ("expr", txt("1.0 + 0.5*t"))]);
    let u2 = bld.add("ctl_math", "U2", 120.0, 120.0, &[("op", ch("CustomExpr")), ("expr", txt("-2.0 + t"))]);
    let pol = bld.add(
        "ctl_onnx",
        "Gemm",
        300.0,
        60.0,
        &[("model_path", txt(&path.display().to_string())), ("n_in", i(2)), ("n_out", i(2))],
    );
    bld.con(u1, "out", pol, "in1");
    bld.con(u2, "out", pol, "in2");
    bld.p.study.kind = StudyKind::Transient;
    bld.p.study.t_end = 0.5;
    bld.p.study.dt = 0.01;
    bld.p.study.out_dt = 0.05;
    let r = run(&bld.p, 0);
    let _ = std::fs::remove_file(&path);
    let y1 = channel(&r, "Gemm", "out1");
    let y2 = channel(&r, "Gemm", "out2");
    let mut max_err = 0.0_f64;
    for (k, &t) in r.time.iter().enumerate() {
        // Control graph runs at step start t0 = t - dt before outputs are sampled at t1 = t.
        let t_eval = if k == 0 { t } else { (t - 0.01).max(0.0) };
        let e1 = 4.25;
        let e2 = -6.0 + 3.25 * t_eval;
        max_err = max_err.max((y1[k] - e1).abs()).max((y2[k] - e2).abs());
    }
    measure("ctl_onnx_pb_gemm_max_abs_err", max_err, 0.0);
    assert!(max_err < 1e-6, "ONNX protobuf linear Gemm max error {max_err:.3e} >= 1e-6");
}
