//! ONNX export (IR version 8, opset 17, float32) of
//! * one time step of a reduced system ([`reduced_system_step_onnx`]): inputs `x [batch, r]`,
//!   `u [batch, m]` (when `m > 0`), outputs `x_next [batch, r]` and `y [batch, p]`; a continuous-time
//!   system is exported as one classical RK4 step of the fixed size given at export;
//! * a POD decoder ([`pod_decoder_onnx`]): input `a [batch, r]`, output `field [batch, n]`.
//!
//! The protobuf encoding follows `onnx.proto3` (same field numbers as the PINN exporter in
//! [`crate::opt::onnx_npu`], whose writer helpers are private to that module).

use super::opinf::{ReducedSystem, TimeMode};
use super::pod::Pod;

fn write_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            buf.push(byte);
            break;
        }
        buf.push(byte | 0x80);
    }
}

fn write_tag(buf: &mut Vec<u8>, field: u32, wire: u8) {
    write_varint(buf, ((field as u64) << 3) | wire as u64);
}

fn write_int(buf: &mut Vec<u8>, field: u32, v: i64) {
    write_tag(buf, field, 0);
    write_varint(buf, v as u64);
}

fn write_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
    write_tag(buf, field, 2);
    write_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn write_str(buf: &mut Vec<u8>, field: u32, s: &str) {
    write_bytes(buf, field, s.as_bytes());
}

/// `TensorProto` of float32 (`dims = 1`, `data_type = 2`, `name = 8`, `raw_data = 9`).
fn tensor_f32(name: &str, dims: &[i64], values: &[f64]) -> Vec<u8> {
    let mut out = Vec::new();
    for &d in dims {
        write_int(&mut out, 1, d);
    }
    write_int(&mut out, 2, 1); // FLOAT
    write_str(&mut out, 8, name);
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&(v as f32).to_le_bytes());
    }
    write_bytes(&mut out, 9, &raw);
    out
}

/// `TensorProto` of int64 (`data_type = 7`).
fn tensor_i64(name: &str, dims: &[i64], values: &[i64]) -> Vec<u8> {
    let mut out = Vec::new();
    for &d in dims {
        write_int(&mut out, 1, d);
    }
    write_int(&mut out, 2, 7); // INT64
    write_str(&mut out, 8, name);
    let mut raw = Vec::with_capacity(values.len() * 8);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    write_bytes(&mut out, 9, &raw);
    out
}

/// Integer `AttributeProto` (`name = 1`, `i = 3`, `type = 20 (INT)`).
fn attr_int(name: &str, v: i64) -> Vec<u8> {
    let mut out = Vec::new();
    write_str(&mut out, 1, name);
    write_int(&mut out, 3, v);
    write_int(&mut out, 20, 2);
    out
}

fn node(op: &str, name: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for i in inputs {
        write_str(&mut out, 1, i);
    }
    for o in outputs {
        write_str(&mut out, 2, o);
    }
    write_str(&mut out, 3, name);
    write_str(&mut out, 4, op);
    for a in attrs {
        write_bytes(&mut out, 5, a);
    }
    out
}

/// `ValueInfoProto` of a float32 `[batch, cols]` tensor.
fn value_info(name: &str, cols: i64) -> Vec<u8> {
    let mut d0 = Vec::new();
    write_str(&mut d0, 2, "batch");
    let mut d1 = Vec::new();
    write_int(&mut d1, 1, cols);
    let mut shape = Vec::new();
    write_bytes(&mut shape, 1, &d0);
    write_bytes(&mut shape, 1, &d1);
    let mut tt = Vec::new();
    write_int(&mut tt, 1, 1);
    write_bytes(&mut tt, 2, &shape);
    let mut tp = Vec::new();
    write_bytes(&mut tp, 1, &tt);
    let mut vi = Vec::new();
    write_str(&mut vi, 1, name);
    write_bytes(&mut vi, 2, &tp);
    vi
}

fn model(
    graph_name: &str,
    nodes: &[Vec<u8>],
    inits: &[Vec<u8>],
    inputs: &[(&str, i64)],
    outputs: &[(&str, i64)],
) -> Vec<u8> {
    let mut g = Vec::new();
    for n in nodes {
        write_bytes(&mut g, 1, n);
    }
    write_str(&mut g, 2, graph_name);
    for i in inits {
        write_bytes(&mut g, 5, i);
    }
    for (n, c) in inputs {
        write_bytes(&mut g, 11, &value_info(n, *c));
    }
    for (n, c) in outputs {
        write_bytes(&mut g, 12, &value_info(n, *c));
    }
    let mut opset = Vec::new();
    write_str(&mut opset, 1, "");
    write_int(&mut opset, 2, 17);
    let mut m = Vec::new();
    write_int(&mut m, 1, 8);
    write_str(&mut m, 2, "OpenMultiPhysics");
    write_str(&mut m, 3, crate::VERSION);
    write_int(&mut m, 5, 1);
    write_bytes(&mut m, 7, &g);
    write_bytes(&mut m, 8, &opset);
    m
}

/// Graph builder for the right-hand side `f(x, u) = c + A x + H (x ⊗ x) + B u` (as `x Aᵀ` row form).
struct Rhs<'a> {
    sys: &'a ReducedSystem,
    nodes: Vec<Vec<u8>>,
}

impl Rhs<'_> {
    /// Adds the nodes computing `f(x_in, u)` into tensor `out`; names are made unique by `tag`.
    fn emit(&mut self, x_in: &str, out: &str, tag: &str) {
        let tb = attr_int("transB", 1);
        let sys = self.sys;
        let lin = format!("{tag}_lin");
        // Gemm(x, A, c, transB) = x Aᵀ + c
        self.nodes.push(node("Gemm", &format!("{tag}_gemm_a"), &[x_in, "A", "c"], &[&lin], std::slice::from_ref(&tb)));
        let mut acc = lin;
        if sys.h.cols > 0 {
            // quadratic: outer product [batch, r, r] -> [batch, r²] -> Gemm with the expanded H (r × r²)
            let (xa, xb, outer, flat, quad, s1) = (
                format!("{tag}_xa"),
                format!("{tag}_xb"),
                format!("{tag}_outer"),
                format!("{tag}_flat"),
                format!("{tag}_quad"),
                format!("{tag}_s1"),
            );
            self.nodes.push(node("Unsqueeze", &format!("{tag}_unsq_a"), &[x_in, "axes2"], &[&xa], &[]));
            self.nodes.push(node("Unsqueeze", &format!("{tag}_unsq_b"), &[x_in, "axes1"], &[&xb], &[]));
            self.nodes.push(node("Mul", &format!("{tag}_outer"), &[&xa, &xb], &[&outer], &[]));
            self.nodes.push(node("Reshape", &format!("{tag}_reshape"), &[&outer, "shape_rr"], &[&flat], &[]));
            self.nodes.push(node(
                "Gemm",
                &format!("{tag}_gemm_h"),
                &[&flat, "Hfull"],
                &[&quad],
                std::slice::from_ref(&tb),
            ));
            self.nodes.push(node("Add", &format!("{tag}_add_h"), &[&acc, &quad], &[&s1], &[]));
            acc = s1;
        }
        if sys.m > 0 {
            let (bu, s2) = (format!("{tag}_bu"), format!("{tag}_s2"));
            self.nodes.push(node("Gemm", &format!("{tag}_gemm_b"), &["u", "B"], &[&bu], std::slice::from_ref(&tb)));
            self.nodes.push(node("Add", &format!("{tag}_add_b"), &[&acc, &bu], &[&s2], &[]));
            acc = s2;
        }
        self.nodes.push(node("Identity", &format!("{tag}_out"), &[&acc], &[out], &[]));
    }
}

/// ONNX model of one step of `sys`: `x_next = step(x, u)`, `y = y₀ + C x + D u` (outputs at the input
/// state `x`). `dt` [s] is the RK4 step of a continuous-time system (ignored in discrete time).
pub fn reduced_system_step_onnx(sys: &ReducedSystem, dt: f64) -> Vec<u8> {
    let (r, m, ny) = (sys.r, sys.m, sys.outputs.c.rows);
    let mut inits = vec![tensor_f32("A", &[r as i64, r as i64], &sys.a.data), tensor_f32("c", &[r as i64], &sys.c)];
    if sys.h.cols > 0 {
        // expand H (r × r(r+1)/2, products i ≤ j) to r × r² acting on the full outer product
        let mut hf = vec![0.0_f64; r * r * r];
        for row in 0..r {
            let mut q = 0;
            for i in 0..r {
                for j in i..r {
                    hf[row * r * r + i * r + j] = sys.h.at(row, q);
                    q += 1;
                }
            }
        }
        inits.push(tensor_f32("Hfull", &[r as i64, (r * r) as i64], &hf));
        inits.push(tensor_i64("axes2", &[1], &[2]));
        inits.push(tensor_i64("axes1", &[1], &[1]));
        inits.push(tensor_i64("shape_rr", &[2], &[0, (r * r) as i64]));
    }
    if m > 0 {
        inits.push(tensor_f32("B", &[r as i64, m as i64], &sys.b.data));
    }
    let mut rhs = Rhs { sys, nodes: vec![] };
    match sys.mode {
        TimeMode::Discrete { .. } => rhs.emit("x", "x_next", "f"),
        TimeMode::Continuous { .. } => {
            inits.push(tensor_f32("h_half", &[1], &[0.5 * dt]));
            inits.push(tensor_f32("h_full", &[1], &[dt]));
            inits.push(tensor_f32("h_sixth", &[1], &[dt / 6.0]));
            inits.push(tensor_f32("two", &[1], &[2.0]));
            rhs.emit("x", "k1", "s1");
            let stage = |k_prev: &str, scale: &str, k_out: &str, tag: &str, nodes: &mut Rhs| {
                let (d, xt) = (format!("{tag}_d"), format!("{tag}_x"));
                nodes.nodes.push(node("Mul", &format!("{tag}_mul"), &[k_prev, scale], &[&d], &[]));
                nodes.nodes.push(node("Add", &format!("{tag}_add"), &["x", &d], &[&xt], &[]));
                nodes.emit(&xt, k_out, tag);
            };
            stage("k1", "h_half", "k2", "s2", &mut rhs);
            stage("k2", "h_half", "k3", "s3", &mut rhs);
            stage("k3", "h_full", "k4", "s4", &mut rhs);
            let n = &mut rhs.nodes;
            n.push(node("Add", "rk_k23", &["k2", "k3"], &["k23"], &[]));
            n.push(node("Mul", "rk_2k23", &["k23", "two"], &["k23x2"], &[]));
            n.push(node("Add", "rk_k14", &["k1", "k4"], &["k14"], &[]));
            n.push(node("Add", "rk_sum", &["k14", "k23x2"], &["ksum"], &[]));
            n.push(node("Mul", "rk_scale", &["ksum", "h_sixth"], &["dx"], &[]));
            n.push(node("Add", "rk_update", &["x", "dx"], &["x_next"], &[]));
        }
    }
    let mut nodes = rhs.nodes;
    // outputs
    inits.push(tensor_f32("CY", &[ny as i64, r as i64], &sys.outputs.c.data));
    inits.push(tensor_f32("Y0", &[ny as i64], &sys.outputs.offset));
    let tb = attr_int("transB", 1);
    let has_d = sys.outputs.d.rows == ny && sys.outputs.d.cols > 0 && m > 0;
    if has_d {
        inits.push(tensor_f32("DY", &[ny as i64, m as i64], &sys.outputs.d.data));
        nodes.push(node("Gemm", "out_cx", &["x", "CY", "Y0"], &["y_cx"], std::slice::from_ref(&tb)));
        nodes.push(node("Gemm", "out_du", &["u", "DY"], &["y_du"], std::slice::from_ref(&tb)));
        nodes.push(node("Add", "out_add", &["y_cx", "y_du"], &["y"], &[]));
    } else {
        nodes.push(node("Gemm", "out_cx", &["x", "CY", "Y0"], &["y"], std::slice::from_ref(&tb)));
    }
    let mut ins: Vec<(&str, i64)> = vec![("x", r as i64)];
    if m > 0 {
        ins.push(("u", m as i64));
    }
    model("reduced_system_step", &nodes, &inits, &ins, &[("x_next", r as i64), ("y", ny as i64)])
}

/// ONNX model of the POD decoder `field = mean + a Φᵀ`.
pub fn pod_decoder_onnx(pod: &Pod) -> Vec<u8> {
    let (n, r) = (pod.n_dof, pod.rank);
    let inits = vec![tensor_f32("Phi", &[n as i64, r as i64], &pod.basis), tensor_f32("mean", &[n as i64], &pod.mean)];
    let nodes = vec![node("Gemm", "decode", &["a", "Phi", "mean"], &["field"], &[attr_int("transB", 1)])];
    model("pod_decoder", &nodes, &inits, &[("a", r as i64)], &[("field", n as i64)])
}
