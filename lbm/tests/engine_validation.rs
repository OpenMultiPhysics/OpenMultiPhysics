//! Engine-level physics & Protocol v3 validation suite for `omp-lbm`.
//!
//! Spawns `omp-lbm` via binary-safe stdin/stdout pipes and verifies:
//! 1. `fs_hydrostatic_rest`: Hydrostatic pressure gradient `dp/dy = rho * g_y` and mass conservation.
//! 2. `fs_laplace_droplet`: Young–Laplace pressure jump `sigma/R` (2D) and `2*sigma/R` (3D).
//! 3. `fs_dam_break_front`: 2D dam break surge front vs Martin & Moyce (1952) and mass conservation.
//! 4. `fs_mass_conservation`: Dynamic sloshing VOF mass conservation across `1,1,1` and `2,1,1` splits.
//! 5. `fs_capillary_wave`: 2D capillary standing-wave dispersion `omega^2 = (sigma/rho)*k^3*tanh(k*H)`.
//! 6. `particles_passive_follow_poiseuille`: Passive RK2 tracer advection in parabolic channel flow.
//! 7. `particles_stokes_settling`: Two-way coupled Schiller–Naumann/Stokes settling velocity.
//! 8. `particles_momentum_balance`: Exact fluid + particle momentum conservation, `SAVE`/`RESTORE`, split parity.
//! 9. `lbm_split_bitwise_fp32`: Bitwise-identical (`0.0` diff) `FP32` domain decomposition across D2Q9/D3Q19/D3Q27.
//! 10. `lbm_fp16s_vs_fp32_cylinder`: 3D sphere drag & peak speed agreement between `FP16S` and `FP32`.
//! 11. `lbm_runtime_agreement`: `wgpu` vs `cuda` agreement when both runtimes are present (skips cleanly if no CUDA).
//! 12. `protocol_v3_compatibility_matrix`: All §12 `@@OMP ERR` rules and non-fatal process recovery.
//! 13. `startup_ramp_removes_impulsive_pressure_wave`: `STARTUP ramp=` removes the impulsive start pulse.
//! 14. `startup_hydrostatic_free_surface_starts_at_rest`: `STARTUP hydro=1` starts a liquid in equilibrium.
//! 15. `startup_laplace_droplet_starts_in_equilibrium`: `STARTUP laplace=1` starts drops at `sigma * kappa`.
//! 16. `fs_submerged_moving_body_force_is_smooth`: no force spikes from cell flips of a body under a free surface.
//!
//! Every test needs a compute device. Without one it prints an `OMP-SKIP <test>: <reason>` line and returns;
//! `OMP_REQUIRE_LBM=1` (or `OMP_REQUIRE_DEVICE=1` / `gpu`) turns that skip into a failure.

mod common;

use std::f64::consts::PI;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::thread::JoinHandle;

const LBM_EXE: &str = env!("CARGO_BIN_EXE_omp-lbm");

#[derive(Clone, Debug)]
struct DeviceEntry {
    id: usize,
    is_gpu: bool,
    runtime: String,
    name: String,
}

#[derive(Clone, Debug)]
struct ReplyLine {
    body: String,
    payload: Vec<u8>,
}

#[derive(Clone, Debug)]
struct ReplyBlock {
    lines: Vec<ReplyLine>,
    is_err: bool,
}

impl ReplyBlock {
    fn first_line(&self) -> &str {
        self.lines.first().map(|l| l.body.as_str()).unwrap_or("")
    }

    fn find_prefix(&self, prefix: &str) -> Option<&ReplyLine> {
        self.lines.iter().find(|l| l.body.starts_with(prefix))
    }

    fn find_all_prefix(&self, prefix: &str) -> Vec<&ReplyLine> {
        self.lines.iter().filter(|l| l.body.starts_with(prefix)).collect()
    }
}

struct LbmClient {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    stderr_handle: Option<JoinHandle<String>>,
    finished: bool,
}

impl LbmClient {
    fn spawn(envs: &[(&str, &str)]) -> Self {
        let mut cmd = Command::new(LBM_EXE);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        for &(k, v) in envs {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn().expect("failed to spawn omp-lbm");
        let stdin = BufWriter::new(child.stdin.take().expect("missing child stdin"));
        let stdout = BufReader::new(child.stdout.take().expect("missing child stdout"));
        let stderr = child.stderr.take().expect("missing child stderr");
        let stderr_handle = std::thread::spawn(move || {
            let mut buf = String::new();
            let mut r = BufReader::new(stderr);
            let _ = r.read_to_string(&mut buf);
            buf
        });
        Self { child, stdin, stdout, stderr_handle: Some(stderr_handle), finished: false }
    }

    fn send_line(&mut self, line: &str) -> ReplyBlock {
        self.send_with_f32_payload(line, None, &[])
    }

    fn send_with_f32_payload(&mut self, line: &str, header_line: Option<&str>, payload: &[f32]) -> ReplyBlock {
        self.stdin.write_all(line.as_bytes()).expect("write command line");
        self.stdin.write_all(b"\n").expect("write newline");
        if let Some(hdr) = header_line {
            self.stdin.write_all(hdr.as_bytes()).expect("write payload header");
            self.stdin.write_all(b"\n").expect("write header newline");
        }
        for &v in payload {
            self.stdin.write_all(&v.to_le_bytes()).expect("write f32 payload");
        }
        self.stdin.flush().expect("flush stdin");
        self.read_reply_block()
    }

    fn send_ok(&mut self, line: &str) -> ReplyBlock {
        let b = self.send_line(line);
        assert!(!b.is_err, "expected OK reply for `{line}`, got `{}`", b.first_line());
        b
    }

    fn send_err(&mut self, line: &str) -> String {
        let b = self.send_line(line);
        assert!(b.is_err, "expected ERR reply for `{line}`, got `{}`", b.first_line());
        b.first_line().to_string()
    }

    fn read_reply_block(&mut self) -> ReplyBlock {
        let mut lines = Vec::new();
        let mut raw = Vec::new();
        loop {
            raw.clear();
            let n = self.stdout.read_until(b'\n', &mut raw).expect("read stdout line");
            if n == 0 {
                let err_txt = self.drain_stderr();
                panic!("omp-lbm closed stdout unexpectedly inside reply block; stderr:\n{err_txt}");
            }
            let text = String::from_utf8_lossy(&raw).trim_end_matches(['\r', '\n']).to_string();
            let Some(body) = text.strip_prefix("@@OMP ") else {
                continue;
            };
            let body_str = body.to_string();

            let payload_bytes = parse_payload_bytes(&body_str);
            let mut payload = Vec::new();
            if payload_bytes > 0 {
                payload.resize(payload_bytes, 0_u8);
                self.stdout.read_exact(&mut payload).expect("read binary protocol payload");
            }

            if body_str.starts_with("ERR ") {
                lines.push(ReplyLine { body: body_str, payload });
                return ReplyBlock { lines, is_err: true };
            }
            let done = body_str == "END";
            lines.push(ReplyLine { body: body_str, payload });
            if done {
                return ReplyBlock { lines, is_err: false };
            }
        }
    }

    fn enumerate_devices(&mut self) -> Vec<DeviceEntry> {
        let b = self.send_ok("DEVICES");
        let head: Vec<&str> = b.first_line().split_whitespace().collect();
        assert_eq!(head[0], "DEVICES", "unexpected DEVICES reply: {head:?}");
        let n: usize = head[1].parse().expect("DEVICES count");
        let dev_lines = b.find_all_prefix("DEVICE ");
        assert_eq!(dev_lines.len(), n, "DEVICES count mismatch");

        dev_lines
            .into_iter()
            .map(|l| {
                let toks: Vec<&str> = l.body.split_whitespace().collect();
                let id: usize = toks[1].parse().expect("device id");
                let is_gpu = toks[4] == "1";
                let mut runtime = String::new();
                let mut name_parts = Vec::new();
                for &tok in &toks[5..] {
                    if let Some(rt) = tok.strip_prefix("runtime=") {
                        runtime = rt.to_string();
                    } else if tok.starts_with("backend=") {
                        // tracked via runtime
                    } else {
                        name_parts.push(tok);
                    }
                }
                DeviceEntry { id, is_gpu, runtime, name: name_parts.join(" ") }
            })
            .collect()
    }

    fn drain_stderr(&mut self) -> String {
        if let Some(h) = self.stderr_handle.take() { h.join().unwrap_or_default() } else { String::new() }
    }

    fn quit(mut self) {
        let _ = self.stdin.write_all(b"QUIT\n");
        let _ = self.stdin.flush();
        self.finished = true;
        let status = self.child.wait().expect("wait omp-lbm");
        let stderr = self.drain_stderr();
        assert!(status.success(), "omp-lbm exited with {status}; stderr:\n{stderr}");
    }
}

impl Drop for LbmClient {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.child.kill();
            let _ = self.child.wait();
            if let Some(h) = self.stderr_handle.take() {
                let _ = h.join();
            }
        }
    }
}

fn parse_payload_bytes(body: &str) -> usize {
    let toks: Vec<&str> = body.split_whitespace().collect();
    match toks.first().copied() {
        Some("IBMF") | Some("PART") | Some("FIELD") => toks.get(3).and_then(|s| s.parse::<usize>().ok()).unwrap_or(0),
        Some("VOLUME") => toks.get(4).and_then(|s| s.parse::<usize>().ok()).unwrap_or(0),
        _ => 0,
    }
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0, "payload byte count not multiple of 4");
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn discover_devices() -> Vec<DeviceEntry> {
    let mut cli = LbmClient::spawn(&[]);
    let hello = cli.send_ok("HELLO");
    assert!(hello.first_line().starts_with("HELLO proto=3"), "expected proto=3 HELLO, got {}", hello.first_line());
    let devs = cli.enumerate_devices();
    cli.quit();
    devs
}

fn parse_step_line(b: &ReplyBlock) -> (u64, f64) {
    let l = b.find_prefix("STEP ").expect("missing @@OMP STEP line in STEP reply");
    let toks: Vec<&str> = l.body.split_whitespace().collect();
    let t: u64 = toks[1].parse().expect("step t");
    let max_u: f64 = toks[2].parse().expect("step max_u");
    assert!(max_u.is_finite(), "non-finite max_u: {}", l.body);
    (t, max_u)
}

fn parse_fs_line(b: &ReplyBlock) -> (f64, f64, f64) {
    let l = b.find_prefix("FS ").expect("missing @@OMP FS line in STEP reply");
    let toks: Vec<&str> = l.body.split_whitespace().collect();
    let vol: f64 = toks[1].parse().expect("FS vol");
    let mass: f64 = toks[2].parse().expect("FS mass");
    let area: f64 = toks[3].parse().expect("FS area");
    assert!(vol.is_finite() && mass.is_finite() && area.is_finite(), "non-finite FS metrics: {}", l.body);
    (vol, mass, area)
}

fn parse_probe_line(b: &ReplyBlock, idx: usize) -> [f64; 5] {
    let prefix = format!("P {idx} ");
    let l = b.find_prefix(&prefix).unwrap_or_else(|| panic!("missing probe {idx} in reply"));
    let toks: Vec<&str> = l.body.split_whitespace().collect();
    let mut vals = [0.0_f64; 5];
    for i in 0..5 {
        vals[i] = toks[2 + i].parse().expect("probe float");
        assert!(vals[i].is_finite(), "non-finite probe value in {}", l.body);
    }
    vals
}

fn parse_part_line(b: &ReplyBlock, id: u16) -> Vec<[f32; 6]> {
    let prefix = format!("PART {id} ");
    let l = b.find_prefix(&prefix).unwrap_or_else(|| panic!("missing PART {id} in reply"));
    let toks: Vec<&str> = l.body.split_whitespace().collect();
    let n_out: usize = toks[2].parse().expect("PART n_out");
    let floats = bytes_to_f32(&l.payload);
    assert_eq!(floats.len(), n_out * 6, "PART payload float count mismatch");
    floats
        .chunks_exact(6)
        .map(|c| {
            for &v in c {
                assert!(v.is_finite(), "non-finite PART value");
            }
            [c[0], c[1], c[2], c[3], c[4], c[5]]
        })
        .collect()
}

fn parse_force_line(b: &ReplyBlock, id: u16) -> [f64; 3] {
    let prefix = format!("F {id} ");
    let l = b.find_prefix(&prefix).unwrap_or_else(|| panic!("missing F {id} in reply"));
    let toks: Vec<&str> = l.body.split_whitespace().collect();
    let fx: f64 = toks[2].parse().expect("Fx");
    let fy: f64 = toks[3].parse().expect("Fy");
    let fz: f64 = toks[4].parse().expect("Fz");
    assert!(fx.is_finite() && fy.is_finite() && fz.is_finite(), "non-finite F");
    [fx, fy, fz]
}

fn parse_budget_vals(b: &ReplyBlock) -> [f64; 8] {
    let l = b.find_prefix("BUDGET ").expect("missing @@OMP BUDGET line");
    let toks: Vec<&str> = l.body.split_whitespace().collect();
    let mut out = [0.0_f64; 8];
    for i in 0..8 {
        out[i] = toks[1 + i].parse().expect("budget float");
        assert!(out[i].is_finite(), "non-finite budget val");
    }
    out
}

fn circle_poly(cx: f32, cy: f32, r: f32, n: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(n * 2);
    for k in 0..n {
        let th = 2.0 * PI * (k as f64) / (n as f64);
        v.push(cx + r * (th.cos() as f32));
        v.push(cy + r * (th.sin() as f32));
    }
    v
}

fn square_poly(cx: f32, cy: f32, half: f32) -> Vec<f32> {
    vec![cx - half, cy - half, cx + half, cy - half, cx + half, cy + half, cx - half, cy + half]
}

fn cube_mesh(cx: f32, cy: f32, cz: f32, half: f32) -> Vec<f32> {
    let c = [
        [cx - half, cy - half, cz - half],
        [cx + half, cy - half, cz - half],
        [cx + half, cy + half, cz - half],
        [cx - half, cy + half, cz - half],
        [cx - half, cy - half, cz + half],
        [cx + half, cy - half, cz + half],
        [cx + half, cy + half, cz + half],
        [cx - half, cy + half, cz + half],
    ];
    let faces = [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [1, 2, 6],
        [1, 6, 5],
        [0, 4, 7],
        [0, 7, 3],
    ];
    let mut out = Vec::with_capacity(faces.len() * 9);
    for f in faces {
        for i in f {
            out.extend_from_slice(&c[i]);
        }
    }
    out
}

/// Builds a closed outward-wound geodesic icosphere mesh (`20 * 4^subdiv` triangles).
fn icosphere_mesh(cx: f32, cy: f32, cz: f32, radius: f32, subdiv: u32) -> Vec<f32> {
    let norm = |p: [f64; 3]| -> [f64; 3] {
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        [p[0] / len, p[1] / len, p[2] / len]
    };
    let phi = (1.0 + 5.0_f64.sqrt()) * 0.5;
    let mut verts: Vec<[f64; 3]> = vec![
        [-1.0, phi, 0.0],
        [1.0, phi, 0.0],
        [-1.0, -phi, 0.0],
        [1.0, -phi, 0.0],
        [0.0, -1.0, phi],
        [0.0, 1.0, phi],
        [0.0, -1.0, -phi],
        [0.0, 1.0, -phi],
        [phi, 0.0, -1.0],
        [phi, 0.0, 1.0],
        [-phi, 0.0, -1.0],
        [-phi, 0.0, 1.0],
    ]
    .into_iter()
    .map(norm)
    .collect();

    let mut tris: Vec<[usize; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    for _ in 0..subdiv {
        let mut mid_cache = std::collections::BTreeMap::<(usize, usize), usize>::new();
        let mut get_mid = |a: usize, b: usize, vs: &mut Vec<[f64; 3]>| -> usize {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = mid_cache.get(&key) {
                return idx;
            }
            let p = norm([0.5 * (vs[a][0] + vs[b][0]), 0.5 * (vs[a][1] + vs[b][1]), 0.5 * (vs[a][2] + vs[b][2])]);
            let idx = vs.len();
            vs.push(p);
            mid_cache.insert(key, idx);
            idx
        };

        let mut next = Vec::with_capacity(tris.len() * 4);
        for [a, b, c] in tris {
            let ab = get_mid(a, b, &mut verts);
            let bc = get_mid(b, c, &mut verts);
            let ca = get_mid(c, a, &mut verts);
            next.push([a, ab, ca]);
            next.push([b, bc, ab]);
            next.push([c, ca, bc]);
            next.push([ab, bc, ca]);
        }
        tris = next;
    }

    let mut out = Vec::with_capacity(tris.len() * 9);
    for [ia, ib, ic] in tris {
        let a = verts[ia];
        let mut b = verts[ib];
        let mut c = verts[ic];
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        let cent = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
        if n[0] * cent[0] + n[1] * cent[1] + n[2] * cent[2] < 0.0 {
            std::mem::swap(&mut b, &mut c);
        }
        for p in [a, b, c] {
            out.push(cx + radius * (p[0] as f32));
            out.push(cy + radius * (p[1] as f32));
            out.push(cz + radius * (p[2] as f32));
        }
    }
    out
}

// ============================================================================
// 1. Free-Surface Hydrostatic Equilibrium & Pressure Gradient
// ============================================================================

/// Reference: Hydrostatic equilibrium `dp/dy = rho * g_y` (`p = (rho - 1) / 3` in LBM with
/// `c_s^2 = 1/3`). For `24 x 32 x 1` (`y0/y1=wall`, liquid `y in [1, 17)`), `g_y = -1e-4`,
/// `nu = 0.1`, longitudinal acoustic damping `Gamma = nu * (pi/(2H))^2 ~ 9.6e-4/step` decays by
/// `e^-4.3 ~ 1.3%` over 4500 steps; `dp/dy` at `y1=2.5` vs `y2=13.5` must match `-g_y*(y2-y1)`
/// (`1.1e-3`) within 5%, `max|u| < 1e-4`, and relative mass conservation `< 1e-5`.
#[test]
fn fs_hydrostatic_rest() {
    if !common::gate_device("fs_hydrostatic_rest", discover_devices().len()) {
        return;
    }

    let mut cli = LbmClient::spawn(&[]);
    let gy = -1.0e-4_f64;
    cli.send_ok(&format!("INIT 24 32 1 0.1 0 {gy} 0 0 0 0 fs=1"));
    cli.send_ok("BOUNDARY x0 periodic 0 0 0 1 1");
    cli.send_ok("BOUNDARY x1 periodic 0 0 0 1 1");
    cli.send_ok("BOUNDARY y0 wall 0 0 0 1 1");
    cli.send_ok("BOUNDARY y1 wall 0 0 0 1 1");
    cli.send_ok("SURFTENS 0");
    cli.send_ok("FILL box 0 0 0 24 17 1");
    cli.send_with_f32_payload("PROBES 2", None, &[12.5_f32, 2.5, 0.5, 12.5, 13.5, 0.5]);
    cli.send_ok("START");

    let s0 = cli.send_ok("STEP 0 1 0");
    let (_vol0, mass0, _) = parse_fs_line(&s0);
    assert!(mass0 > 0.0, "initial liquid mass must be positive");

    let s1 = cli.send_ok("STEP 4500 1 0");
    let (_, max_u) = parse_step_line(&s1);
    let (_vol1, mass1, _) = parse_fs_line(&s1);
    let p_bot = parse_probe_line(&s1, 0);
    let p_top = parse_probe_line(&s1, 1);
    cli.quit();

    let mass_err = (mass1 - mass0).abs() / mass0;
    let dp_meas = (p_bot[0] - p_top[0]) / 3.0;
    let dp_exact = -gy * (13.5 - 2.5);
    let dp_rel_err = (dp_meas - dp_exact).abs() / dp_exact;

    assert!(max_u < 1.0e-4, "fs_hydrostatic_rest residual max|u| = {max_u:.3e} >= 1e-4");
    assert!(mass_err < 1.0e-5, "fs_hydrostatic_rest mass error = {mass_err:.3e} >= 1e-5");
    assert!(
        dp_rel_err < 0.05,
        "fs_hydrostatic_rest dp_meas = {dp_meas:.6e} vs exact = {dp_exact:.6e} (rel err {dp_rel_err:.4})"
    );
}

// ============================================================================
// 2. Free-Surface Young–Laplace Droplet (2D & 3D)
// ============================================================================

/// Reference: Young–Laplace law: `Delta p = sigma / R` in 2D and `Delta p = 2 * sigma / R` in 3D.
/// - 2D (`56x56x1`, `R=14`, `sigma=0.005`, `nu=0.1`, 2500 steps): `Delta p_exact = 3.571e-4`,
///   tolerance 5%, `max|u| < 5e-4`, mass error `< 1e-5`.
/// - 3D (`32x32x32`, `D3Q19`, `FP32`, `R=8`, `sigma=0.004`, `nu=0.1`, 700 steps):
///   `Delta p_exact = 1.0e-3`, tolerance 8% (8-cell radius curvature discretization), mass error `< 1e-5`.
#[test]
fn fs_laplace_droplet() {
    if !common::gate_device("fs_laplace_droplet", discover_devices().len()) {
        return;
    }

    // --- 2D circular droplet ---
    let mut cli2 = LbmClient::spawn(&[]);
    let sigma2 = 0.005_f64;
    let r2 = 14.0_f32;
    cli2.send_ok("INIT 56 56 1 0.1 0 0 0 0 0 0 fs=1");
    cli2.send_ok(&format!("SURFTENS {sigma2}"));
    let poly = circle_poly(28.0, 28.0, r2, 64);
    let b_poly = cli2.send_with_f32_payload("FILL poly", Some(&format!("POLY {}", poly.len() / 2)), &poly);
    assert!(!b_poly.is_err, "FILL poly failed: {}", b_poly.first_line());
    cli2.send_with_f32_payload("PROBES 1", None, &[28.5_f32, 28.5, 0.5]);
    cli2.send_ok("START");
    let s2_0 = cli2.send_ok("STEP 0 1 0");
    let (_, mass2_0, _) = parse_fs_line(&s2_0);
    let s2_1 = cli2.send_ok("STEP 2500 1 0");
    let (_, max_u2) = parse_step_line(&s2_1);
    let (_, mass2_1, _) = parse_fs_line(&s2_1);
    let rho2_in = parse_probe_line(&s2_1, 0)[0];
    cli2.quit();

    let mass2_err = (mass2_1 - mass2_0).abs() / mass2_0;
    let dp2_meas = (rho2_in - 1.0) / 3.0;
    let dp2_exact = sigma2 / (r2 as f64);
    let dp2_err = (dp2_meas - dp2_exact).abs() / dp2_exact;
    assert!(max_u2 < 5.0e-4, "2D droplet max|u| = {max_u2:.3e} >= 5e-4");
    assert!(mass2_err < 1.0e-5, "2D droplet mass_err = {mass2_err:.3e} >= 1e-5");
    assert!(dp2_err < 0.05, "2D Laplace dp={dp2_meas:.6e} vs sigma/R={dp2_exact:.6e} (err={dp2_err:.4})");

    // --- 3D spherical droplet ---
    let mut cli3 = LbmClient::spawn(&[]);
    let sigma3 = 0.004_f64;
    let r3 = 8.0_f32;
    cli3.send_ok("INIT 32 32 32 0.1 0 0 0 0 0 0 lattice=D3Q19 fp=FP32 les=0 fs=1");
    cli3.send_ok(&format!("SURFTENS {sigma3}"));
    let sphere = icosphere_mesh(16.0, 16.0, 16.0, r3, 2);
    let b_mesh = cli3.send_with_f32_payload("FILL mesh", Some(&format!("MESH {}", sphere.len() / 9)), &sphere);
    assert!(!b_mesh.is_err, "FILL mesh failed: {}", b_mesh.first_line());
    cli3.send_with_f32_payload("PROBES 1", None, &[16.5_f32, 16.5, 16.5]);
    cli3.send_ok("START");
    let s3_0 = cli3.send_ok("STEP 0 1 0");
    let (_, mass3_0, _) = parse_fs_line(&s3_0);
    let s3_1 = cli3.send_ok("STEP 700 1 0");
    let (_, max_u3) = parse_step_line(&s3_1);
    let (_, mass3_1, _) = parse_fs_line(&s3_1);
    let rho3_in = parse_probe_line(&s3_1, 0)[0];
    cli3.quit();

    let mass3_err = (mass3_1 - mass3_0).abs() / mass3_0;
    let dp3_meas = (rho3_in - 1.0) / 3.0;
    let dp3_exact = 2.0 * sigma3 / (r3 as f64);
    let dp3_err = (dp3_meas - dp3_exact).abs() / dp3_exact;
    assert!(max_u3 < 1.0e-3, "3D droplet max|u| = {max_u3:.3e} >= 1e-3");
    assert!(mass3_err < 1.0e-5, "3D droplet mass_err = {mass3_err:.3e} >= 1e-5");
    assert!(dp3_err < 0.08, "3D Laplace dp={dp3_meas:.6e} vs 2*sigma/R={dp3_exact:.6e} (err={dp3_err:.4})");
}

// ============================================================================
// 3. Free-Surface 2D Dam Break Surge Front (Martin & Moyce 1952)
// ============================================================================

/// Reference: J. C. Martin & W. J. Moyce, *Phil. Trans. R. Soc. Lond. A* 244, 312–324 (1952),
/// Table 1 for liquid column aspect ratio `H/a = 2` (`a = 24`, `H = 48`, `g = 3e-5`, `nu = 0.005`, `sigma = 0.0005`).
/// Using Martin & Moyce's dimensionless time `tau = t * sqrt(g * H) / a = t * sqrt(2*g/a)`,
/// the empirical front progression `X(tau)/a` is `[1.45, 2.65, 3.28]` at `tau = [1.0, 2.0, 2.5]`
/// (checked within 20% VOF LBM tolerance alongside relative mass error `< 1e-4`).
#[test]
fn fs_dam_break_front() {
    if !common::gate_device("fs_dam_break_front", discover_devices().len()) {
        return;
    }

    let nx = 144_usize;
    let ny = 64_usize;
    let a = 24.0_f64;
    let g = 3.0e-5_f64;

    let mut cli = LbmClient::spawn(&[]);
    cli.send_ok(&format!("INIT {nx} {ny} 1 0.005 0 {} 0 0 0 0 fs=1", -g));
    cli.send_ok("BOUNDARY x0 wall 0 0 0 1 1");
    cli.send_ok("BOUNDARY x1 wall 0 0 0 1 1");
    cli.send_ok("BOUNDARY y0 wall 0 0 0 1 1");
    cli.send_ok("BOUNDARY y1 wall 0 0 0 1 1");
    cli.send_ok("SURFTENS 0.0005");
    cli.send_ok("FILL box 1 1 0 25 49 1");
    cli.send_ok(&format!("SLICE z 0 {nx} {ny}"));
    cli.send_ok("START");

    let measure_front = |b: &ReplyBlock| -> f64 {
        let field = b.find_prefix("FIELD ").expect("missing FIELD");
        let vals = bytes_to_f32(&field.payload);
        let plane = nx * ny;
        assert_eq!(vals.len(), 7 * plane, "expected 7 FIELD planes with fs=1");
        let phi = &vals[6 * plane..7 * plane];
        let mut max_x = 0_usize;
        for y in 1..=3 {
            for x in 1..(nx - 1) {
                if phi[y * nx + x] >= 0.5 {
                    max_x = max_x.max(x);
                }
            }
        }
        (max_x as f64) / a
    };

    let s0 = cli.send_ok("STEP 0 1 1");
    let (_, mass0, _) = parse_fs_line(&s0);
    let x0_over_a = measure_front(&s0);
    assert!((x0_over_a - 1.0).abs() < 1e-6, "initial front X(0)/a = {x0_over_a}, expected 1.0");

    // tau = t * sqrt(2*g/a) = [1.0, 2.0, 2.5] -> t = [632, 1265, 1581]
    let targets: [(u64, f64); 3] = [(632, 1.45), (1265, 2.65), (1581, 3.28)];
    let mut prev_t = 0_u64;
    let mut prev_x = x0_over_a;
    let mut last_mass = mass0;
    for (t_target, ref_x_over_a) in targets {
        let dt = t_target - prev_t;
        let sb = cli.send_ok(&format!("STEP {dt} 1 1"));
        let (t_now, max_u) = parse_step_line(&sb);
        assert_eq!(t_now, t_target);
        assert!(max_u < 0.15, "dam break max|u| = {max_u} >= 0.15");
        let (_, mass_now, _) = parse_fs_line(&sb);
        last_mass = mass_now;
        let x_over_a = measure_front(&sb);
        let rel_err = (x_over_a - ref_x_over_a).abs() / ref_x_over_a;
        assert!(x_over_a > prev_x, "dam break front must advance monotonically: {x_over_a} <= {prev_x} at t={t_now}");
        assert!(
            rel_err < 0.20,
            "dam break t={t_now}: X/a = {x_over_a:.3} vs Martin & Moyce {ref_x_over_a:.3} (rel_err={rel_err:.3})"
        );
        prev_t = t_target;
        prev_x = x_over_a;
    }
    cli.quit();

    let mass_err = (last_mass - mass0).abs() / mass0;
    assert!(mass_err < 1.0e-4, "fs_dam_break_front mass error = {mass_err:.3e} >= 1e-4");
}

// ============================================================================
// 4. Dynamic Free-Surface Mass Conservation & Split Parity (`1,1,1` vs `2,1,1`)
// ============================================================================

/// Reference: Discrete VOF mass conservation (`sum_{FS_FLUID} rho + sum_{FS_INTERFACE} m = const`)
/// under vigorous topological wave collapse across `x=32` seam (`1,1,1` vs `OMP_LBM_SPLIT=2,1,1`).
#[test]
fn fs_mass_conservation() {
    if !common::gate_device("fs_mass_conservation", discover_devices().len()) {
        return;
    }

    let run_split = |split_env: &str| -> (f64, f64, f64, f64) {
        let mut cli = LbmClient::spawn(&[("OMP_LBM_SPLIT", split_env)]);
        cli.send_ok("INIT 64 48 1 0.03 0 -4e-5 0 0 0 0 fs=1");
        cli.send_ok("BOUNDARY x0 wall 0 0 0 1 1");
        cli.send_ok("BOUNDARY x1 wall 0 0 0 1 1");
        cli.send_ok("BOUNDARY y0 wall 0 0 0 1 1");
        cli.send_ok("BOUNDARY y1 wall 0 0 0 1 1");
        cli.send_ok("SURFTENS 0.002");
        cli.send_ok("FILL box 1 1 0 36 32 1");
        cli.send_ok("FILL box 1 1 0 63 14 1");
        cli.send_ok("START");
        let s0 = cli.send_ok("STEP 0 1 0");
        let (vol0, mass0, _) = parse_fs_line(&s0);
        let s1 = cli.send_ok("STEP 600 1 0");
        let (vol1, mass1, _) = parse_fs_line(&s1);
        cli.quit();
        (vol0, mass0, vol1, mass1)
    };

    let (v0_s1, m0_s1, v1_s1, m1_s1) = run_split("1,1,1");
    let (v0_s2, m0_s2, v1_s2, m1_s2) = run_split("2,1,1");

    let err_s1 = (m1_s1 - m0_s1).abs() / m0_s1;
    let err_s2 = (m1_s2 - m0_s2).abs() / m0_s2;
    let vol0_diff = (v0_s2 - v0_s1).abs() / v0_s1;
    let vol_diff = (v1_s2 - v1_s1).abs() / v1_s1;
    let mass_diff = (m1_s2 - m1_s1).abs() / m1_s1;

    assert!(err_s1 < 1.0e-5, "1,1,1 mass_err = {err_s1:.3e} >= 1e-5");
    assert!(err_s2 < 1.0e-5, "2,1,1 mass_err = {err_s2:.3e} >= 1e-5");
    assert!(vol0_diff < 1.0e-6, "initial vol diff = {vol0_diff:.3e}");
    assert!(
        vol_diff < 1.0e-4 && mass_diff < 1.0e-4,
        "2,1,1 vs 1,1,1 mismatch: vol_diff={vol_diff:.3e}, mass_diff={mass_diff:.3e}"
    );
}

/// Reference: a re-voxelized resting-or-moving body must not create or destroy liquid. A pose update
/// without cell events (tiny velocity, then back to rest) rewrites the cell phases of the body's
/// neighbourhood; they must be read back from the device first, because the free-surface kernels
/// convert interface cells every step. Total liquid mass is constant within `1e-3` lattice units
/// (about `3e-7` of the total).
#[test]
fn fs_moving_body_mass_conservation() {
    if !common::gate_device("fs_moving_body_mass_conservation", discover_devices().len()) {
        return;
    }

    let (nx, ny) = (80_u32, 64_u32);
    let nu = (0.659018_f64 - 0.5) / 3.0;
    let g_lat = 1.53125e-5_f64;
    let mut cli = LbmClient::spawn(&[]);
    cli.send_ok(&format!("INIT {nx} {ny} 1 {nu} 0 {} 0 0 0 -1 fs=1", -g_lat));
    for face in ["x0", "x1", "y0", "y1"] {
        cli.send_ok(&format!("BOUNDARY {face} wall 0 0 0 1 1"));
    }
    cli.send_ok("STARTUP hydro=1");
    cli.send_ok("SURFTENS 0");
    cli.send_ok(&format!("FILL box 0 0 0 {nx} 37 1"));
    cli.send_ok("FILL box 0 0 0 20 45 1");
    let body = circle_poly(0.0, 0.0, 2.0, 12);
    let b_obj = cli.send_with_f32_payload("OBJECT 0 poly 0", Some("POLY 12"), &body);
    assert!(!b_obj.is_err, "OBJECT failed: {}", b_obj.first_line());
    cli.send_ok("POSE 0 70 6 0.5 1 0 0 0 0 0 0 0 0 0");
    cli.send_ok("START");

    let mass = |cli: &mut LbmClient| -> f64 { parse_fs_line(&cli.send_ok("STEP 0 1 0")).1 };
    for cycle in 0..3 {
        cli.send_ok("STEP 300 1 0");
        let m0 = mass(&mut cli);
        cli.send_ok("POSE 0 70 6 0.5 1 0 0 0 0 0.0000001 0 0 0 0");
        let m1 = mass(&mut cli);
        cli.send_ok("POSE 0 70 6 0.5 1 0 0 0 0 0 0 0 0 0");
        let m2 = mass(&mut cli);
        assert!(
            (m1 - m0).abs() < 1.0e-3 && (m2 - m1).abs() < 1.0e-3,
            "cycle {cycle}: liquid mass changed by pose updates: {m0} -> {m1} -> {m2}"
        );
    }
    cli.quit();
}

/// Reference: a rigid body moving steadily through liquid at rest under a free surface feels a smooth force; the
/// staircase shape of the voxelized body changes by one cell at a time as it moves (covered and uncovered cells),
/// and that volume change must go to the free surface (the liquid is nearly incompressible), not compress the
/// liquid around the body.
///
/// A 2D cylinder (`R = 6` cells, 48-gon) starts 16 cells below the free surface of a `48 x 48` tank (liquid
/// `y < 36`, `g = 2e-5`, `nu = 0.08`, hydrostatic start) and rises at the prescribed speed `2e-4` cells/step for
/// 30000 steps (6 cells, a few dozen cell flips), re-voxelized every 10 steps. Over the last 80 % of the run:
/// - the fluctuation of `F_y` about its mean is bounded relative to the buoyancy of the body `F_b = g pi R^2`:
///   RMS `< 0.12 F_b`, largest deviation `< 0.4 F_b` (measured `0.040` and `0.153`; with the displaced mass
///   spread over the bulk liquid next to the body they were `3.1` and `26`);
/// - the mean stays positive (buoyancy minus Stokes drag, measured `0.81 F_b`);
/// - the liquid mass stays constant within `1e-5` relative (measured `4e-7`);
/// - and the `2,1,1` domain split gives the same mean force within `1e-3` (it exercises the multi-domain
///   surface deposit; measured identical).
#[test]
fn fs_submerged_moving_body_force_is_smooth() {
    if !common::gate_device("fs_submerged_moving_body_force_is_smooth", discover_devices().len()) {
        return;
    }

    let (nx, ny) = (48_u32, 48_u32);
    let (g_lat, radius, vy) = (2.0e-5_f64, 6.0_f32, 2.0e-4_f64);
    let f_b = g_lat * PI * (radius as f64).powi(2);
    let run_split = |split_env: &str| -> (f64, f64, f64, f64) {
        let mut cli = LbmClient::spawn(&[("OMP_LBM_SPLIT", split_env)]);
        cli.send_ok(&format!("INIT {nx} {ny} 1 0.08 0 {} 0 0 0 -1 fs=1", -g_lat));
        for face in ["x0", "x1", "y0", "y1"] {
            cli.send_ok(&format!("BOUNDARY {face} wall 0 0 0 1 1"));
        }
        cli.send_ok("STARTUP hydro=1");
        cli.send_ok("SURFTENS 0");
        cli.send_ok(&format!("FILL box 0 0 0 {nx} 36 1"));
        let body = circle_poly(0.0, 0.0, radius, 48);
        let b_obj = cli.send_with_f32_payload("OBJECT 0 poly 0", Some("POLY 48"), &body);
        assert!(!b_obj.is_err, "OBJECT failed: {}", b_obj.first_line());
        cli.send_ok(&format!("POSE 0 {} 14 0.5 1 0 0 0 0 {vy} 0 0 0 0", nx / 2));
        cli.send_ok("START");

        let n_ex = 3000_usize;
        let mut fy = Vec::with_capacity(n_ex);
        let mut mass = Vec::with_capacity(n_ex);
        for _ in 0..n_ex {
            let b = cli.send_ok("STEP 10 10 0");
            fy.push(parse_force_line(&b, 0)[1]);
            mass.push(parse_fs_line(&b).1);
        }
        cli.quit();

        let w = &fy[n_ex / 5..];
        let mean = w.iter().sum::<f64>() / w.len() as f64;
        let rms = (w.iter().map(|f| (f - mean).powi(2)).sum::<f64>() / w.len() as f64).sqrt();
        let max_dev = w.iter().fold(0.0_f64, |m, f| m.max((f - mean).abs()));
        let m_err = mass.iter().fold(0.0_f64, |m, x| m.max((x - mass[0]).abs())) / mass[0];
        (mean, rms, max_dev, m_err)
    };

    let mut means = Vec::new();
    for split in ["1,1,1", "2,1,1"] {
        let (mean, rms, max_dev, m_err) = run_split(split);
        means.push(mean);
        println!(
            "split {split}: F_y mean {:.4} F_b, RMS {:.4} F_b, max dev {:.4} F_b, liquid mass error {m_err:.3e}",
            mean / f_b,
            rms / f_b,
            max_dev / f_b
        );
        assert!(mean > 0.3 * f_b && mean < 1.1 * f_b, "split {split}: mean F_y = {mean:.4e} vs F_b = {f_b:.4e}");
        assert!(rms < 0.12 * f_b, "split {split}: F_y RMS {rms:.4e} >= 0.12 F_b ({f_b:.4e})");
        assert!(max_dev < 0.4 * f_b, "split {split}: F_y max deviation {max_dev:.4e} >= 0.4 F_b ({f_b:.4e})");
        assert!(m_err < 1.0e-5, "split {split}: liquid mass error {m_err:.3e} >= 1e-5");
    }
    let split_diff = (means[1] - means[0]).abs() / means[0].abs();
    assert!(split_diff < 1.0e-3, "2,1,1 vs 1,1,1 mean F_y differ by {split_diff:.3e} (relative)");
}

// ============================================================================
// 5. Free-Surface 2D Capillary Standing Wave Dispersion
// ============================================================================

/// Reference: Lamb (1932) / Prosperetti (1981) finite-depth capillary wave dispersion:
/// `omega_0 = sqrt((sigma / rho) * k^3 * tanh(k * H))` with `k = 2*pi/L` (`L=64`), `H=23`,
/// `sigma=0.01`, `nu=0.015` -> `omega_0 = 3.0426e-3 rad/step` (`T_0 = 2065` steps).
/// Verified via fundamental cosine mode `a_1(t)` zero-crossings within 12% plus mass conservation.
#[test]
fn fs_capillary_wave() {
    if !common::gate_device("fs_capillary_wave", discover_devices().len()) {
        return;
    }

    let nx = 64_usize;
    let ny = 48_usize;
    let l_dom = nx as f64;
    let amp = 2.5_f64;
    let y_mean = 24.0_f64;
    let h_depth = y_mean - 1.0; // y=0 is solid wall
    let sigma = 0.01_f64;

    let mut poly = Vec::new();
    poly.push(0.0_f32);
    poly.push(0.0_f32);
    poly.push(nx as f32);
    poly.push(0.0_f32);
    let n_top = 128_usize;
    for i in (0..=n_top).rev() {
        let x = l_dom * (i as f64) / (n_top as f64);
        let y = y_mean + amp * (2.0 * PI * x / l_dom).cos();
        poly.push(x as f32);
        poly.push(y as f32);
    }

    let mut cli = LbmClient::spawn(&[]);
    cli.send_ok(&format!("INIT {nx} {ny} 1 0.015 0 0 0 0 0 0 fs=1"));
    cli.send_ok("BOUNDARY x0 periodic 0 0 0 1 1");
    cli.send_ok("BOUNDARY x1 periodic 0 0 0 1 1");
    cli.send_ok("BOUNDARY y0 wall 0 0 0 1 1");
    cli.send_ok("BOUNDARY y1 wall 0 0 0 1 1");
    cli.send_ok(&format!("SURFTENS {sigma}"));
    let bp = cli.send_with_f32_payload("FILL poly", Some(&format!("POLY {}", poly.len() / 2)), &poly);
    assert!(!bp.is_err, "FILL poly failed: {}", bp.first_line());
    cli.send_ok(&format!("SLICE z 0 {nx} {ny}"));
    cli.send_ok("START");

    let mode1 = |b: &ReplyBlock| -> f64 {
        let field = b.find_prefix("FIELD ").expect("missing FIELD");
        let vals = bytes_to_f32(&field.payload);
        let plane = nx * ny;
        let phi = &vals[6 * plane..7 * plane];
        let mut a1 = 0.0_f64;
        for x in 0..nx {
            let mut h_col = 0.0_f64;
            for y in 1..(ny - 1) {
                h_col += phi[y * nx + x] as f64;
            }
            let theta = 2.0 * PI * ((x as f64) + 0.5) / l_dom;
            a1 += h_col * theta.cos();
        }
        2.0 * a1 / l_dom
    };

    let s0 = cli.send_ok("STEP 0 1 1");
    let (_, mass0, _) = parse_fs_line(&s0);
    let a0 = mode1(&s0);
    assert!(a0 > 1.5, "initial cosine amplitude a1(0) = {a0:.3} too small");

    let stride = 25_u64;
    let mut series = vec![(0.0_f64, a0)];
    let mut last_mass = mass0;
    for k in 1..=100_u64 {
        let sk = cli.send_ok(&format!("STEP {stride} 1 1"));
        let (_, m_now, _) = parse_fs_line(&sk);
        last_mass = m_now;
        series.push(((k * stride) as f64, mode1(&sk)));
    }
    cli.quit();

    let mass_err = (last_mass - mass0).abs() / mass0;
    assert!(mass_err < 1.0e-5, "capillary wave mass_err = {mass_err:.3e}");

    let mut t_cross_down = None;
    let mut t_cross_up = None;
    for w in series.windows(2) {
        let (t_a, v_a) = w[0];
        let (t_b, v_b) = w[1];
        if t_cross_down.is_none() && v_a > 0.0 && v_b <= 0.0 {
            t_cross_down = Some(t_a + (t_b - t_a) * v_a / (v_a - v_b));
        } else if t_cross_down.is_some() && t_cross_up.is_none() && v_a < 0.0 && v_b >= 0.0 {
            t_cross_up = Some(t_a + (t_b - t_a) * (-v_a) / (v_b - v_a));
        }
    }

    let t1 = t_cross_down.expect("capillary wave did not cross zero downward");
    let t2 = t_cross_up.expect("capillary wave did not cross zero upward");
    let half_period = t2 - t1;
    let omega_meas = PI / half_period;

    let k_wave = 2.0 * PI / l_dom;
    let omega_0 = (sigma * k_wave.powi(3) * (k_wave * h_depth).tanh()).sqrt();
    let rel_err = (omega_meas - omega_0).abs() / omega_0;

    assert!(
        rel_err < 0.12,
        "capillary wave omega_meas={omega_meas:.6e} vs Lamb omega_0={omega_0:.6e} (t1={t1:.1}, t2={t2:.1}, rel_err={rel_err:.4})"
    );
}

// ============================================================================
// 6. Passive Lagrangian Tracers in Poiseuille Flow
// ============================================================================

/// Reference: Steady laminar plane Poiseuille flow between parallel bounce-back walls at
/// `y=1.0` and `y=25.0` (`H = 24`, `fx = 2e-5`, `nu = 0.1`):
/// `u(y) = (fx / (2*nu)) * (y - 1) * (H - (y - 1))`.
/// Passive RK2 tracers at `y = [5, 9, 13, 19]` must match analytic displacement & velocity
/// within 2% and exert zero fluid perturbation compared to an unseeded run.
#[test]
fn particles_passive_follow_poiseuille() {
    if !common::gate_device("particles_passive_follow_poiseuille", discover_devices().len()) {
        return;
    }

    let fx = 2.0e-5_f64;
    let nu = 0.1_f64;
    let h = 24.0_f64;
    let y_heights = [5.0_f32, 9.0, 13.0, 19.0];

    // Unseeded control run to verify zero perturbation.
    let mut ctrl = LbmClient::spawn(&[]);
    ctrl.send_ok(&format!("INIT 64 26 1 {nu} {fx} 0 0 0 0 0"));
    ctrl.send_ok("BOUNDARY x0 periodic 0 0 0 1 1");
    ctrl.send_ok("BOUNDARY x1 periodic 0 0 0 1 1");
    ctrl.send_ok("BOUNDARY y0 wall 0 0 0 1 1");
    ctrl.send_ok("BOUNDARY y1 wall 0 0 0 1 1");
    ctrl.send_ok("START");
    ctrl.send_ok("STEP 3700 1 0");
    let ctrl_b = parse_budget_vals(&ctrl.send_ok("BUDGET"));
    ctrl.quit();

    // Seeded passive particle run.
    let mut cli = LbmClient::spawn(&[]);
    cli.send_ok(&format!("INIT 64 26 1 {nu} {fx} 0 0 0 0 0"));
    cli.send_ok("BOUNDARY x0 periodic 0 0 0 1 1");
    cli.send_ok("BOUNDARY x1 periodic 0 0 0 1 1");
    cli.send_ok("BOUNDARY y0 wall 0 0 0 1 1");
    cli.send_ok("BOUNDARY y1 wall 0 0 0 1 1");
    cli.send_ok("START");
    cli.send_ok("STEP 3500 1 0");

    let mut coords = Vec::with_capacity(y_heights.len() * 3);
    let x0 = 10.0_f32;
    for &y in &y_heights {
        coords.extend_from_slice(&[x0, y, 0.5]);
    }
    let bp = cli.send_with_f32_payload("PSEED 0 4 passive 1.0", None, &coords);
    assert!(!bp.is_err, "PSEED passive failed: {}", bp.first_line());

    let n_adv = 200_u64;
    let step_rep = cli.send_ok(&format!("STEP {n_adv} 1 0"));
    let part_b = parse_budget_vals(&cli.send_ok("BUDGET"));
    let parts = parse_part_line(&step_rep, 0);
    cli.quit();

    assert_eq!(parts.len(), 4, "expected 4 passive particles");
    for (idx, (&y, p)) in y_heights.iter().zip(parts.iter()).enumerate() {
        let yp = (y as f64) - 1.0;
        let u_exact = (fx / (2.0 * nu)) * yp * (h - yp);
        let vx_meas = p[3] as f64;
        let dx_rate = ((p[0] - x0) as f64) / (n_adv as f64);
        let vx_err = (vx_meas - u_exact).abs() / u_exact;
        let dx_err = (dx_rate - u_exact).abs() / u_exact;

        assert!((p[1] - y).abs() < 1e-5, "particle {idx} drifted vertically: {} vs {y}", p[1]);
        assert!(
            vx_err < 0.02 && dx_err < 0.02,
            "particle {idx} at y={y}: vx={vx_meas:.6e}, dx/dt={dx_rate:.6e}, exact={u_exact:.6e}"
        );
    }

    let mom_diff = (part_b[1] - ctrl_b[1]).abs() / ctrl_b[1].abs().max(1e-12);
    assert!(mom_diff < 1.0e-6, "passive tracers perturbed fluid momentum by rel_diff={mom_diff:.3e}");
}

// ============================================================================
// 7. Two-Way Coupled Stokes / Schiller–Naumann Particle Settling
// ============================================================================

/// Reference: Terminal settling velocity of a sphere under gravity in quiescent fluid:
/// `V_t = (rho_p - 1) * |g| * d^2 / (18 * nu * C_sn(Re_p))`, `C_sn = 1 + 0.15 * Re_p^0.687`.
/// Tested in a 3D bounded tank (`20x24x20`, `y0/y1=wall`, `x0/x1/z0/z1=periodic`, `nu=0.1`,
/// `g_y=-5e-4`, `rho_p=20`, `d=0.4`) after 3500-step fluid hydrostatic spin-up; checks
/// relative settling velocity `v_y - u_fluid_y(X_p)` against `-V_t` within 5%.
#[test]
fn particles_stokes_settling() {
    if !common::gate_device("particles_stokes_settling", discover_devices().len()) {
        return;
    }

    let nx = 20_usize;
    let ny = 24_usize;
    let nz = 20_usize;
    let nu = 0.1_f64;
    let gy = -5.0e-4_f64;
    let rho_p = 20.0_f64;
    let d = 0.4_f64;

    let mut cli = LbmClient::spawn(&[]);
    cli.send_ok(&format!("INIT {nx} {ny} {nz} {nu} 0 {gy} 0 0 0 0 lattice=D3Q19 fp=FP32 les=0"));
    cli.send_ok("BOUNDARY x0 periodic 0 0 0 1 1");
    cli.send_ok("BOUNDARY x1 periodic 0 0 0 1 1");
    cli.send_ok("BOUNDARY y0 wall 0 0 0 1 1");
    cli.send_ok("BOUNDARY y1 wall 0 0 0 1 1");
    cli.send_ok("BOUNDARY z0 periodic 0 0 0 1 1");
    cli.send_ok("BOUNDARY z1 periodic 0 0 0 1 1");
    cli.send_ok(&format!("SLICE z 10 {nx} {ny}"));
    cli.send_ok(&format!("VOLUME {nx} {ny} {nz}"));
    cli.send_ok("START");

    // Equilibrate hydrostatic pressure column so background u_f ~ 0.
    cli.send_ok("STEP 3500 1 0");

    let bp = cli.send_with_f32_payload(
        &format!("PSEED 0 1 coupled {rho_p} d={d} vx=0 vy=0 vz=0"),
        None,
        &[10.0_f32, 18.0, 10.0],
    );
    assert!(!bp.is_err, "PSEED coupled failed: {}", bp.first_line());

    let s1 = cli.send_ok("STEP 100 1 1");
    let parts = parse_part_line(&s1, 0);
    assert_eq!(parts.len(), 1);
    let [px, py, pz, _vx, vy, _vz] = parts[0];

    let vol_line = s1.find_prefix("VOLUME ").expect("missing VOLUME");
    let vol = bytes_to_f32(&vol_line.payload);
    let n_cells = nx * ny * nz;
    assert_eq!(vol.len(), 6 * n_cells);
    let uy_vol = &vol[n_cells..2 * n_cells];
    cli.quit();

    // Trilinear interpolation matching `part_stencil` (`floor(p - 0.5)`).
    let xa = (px as f64) - 0.5;
    let ya = (py as f64) - 0.5;
    let za = (pz as f64) - 0.5;
    let bx = xa.floor() as isize;
    let by = ya.floor() as isize;
    let bz = za.floor() as isize;
    let fx = xa - (bx as f64);
    let fy = ya - (by as f64);
    let fz = za - (bz as f64);
    let mut u_fy = 0.0_f64;
    for c in 0..8 {
        let ix = ((bx + ((c >> 2) & 1)) as usize).rem_euclid(nx);
        let iy = (by + ((c >> 1) & 1)).clamp(0, (ny - 1) as isize) as usize;
        let iz = ((bz + (c & 1)) as usize).rem_euclid(nz);
        let wx = if (c & 4) != 0 { fx } else { 1.0 - fx };
        let wy = if (c & 2) != 0 { fy } else { 1.0 - fy };
        let wz = if (c & 1) != 0 { fz } else { 1.0 - fz };
        u_fy += wx * wy * wz * (uy_vol[(iz * ny + iy) * nx + ix] as f64);
    }

    // Solve Schiller–Naumann fixed point: V_t * (1 + 0.15 * (V_t*d/nu)^0.687) = V_stokes.
    let v_stokes = (rho_p - 1.0) * gy.abs() * d * d / (18.0 * nu);
    let mut v_t = v_stokes;
    for _ in 0..40 {
        let re = v_t * d / nu;
        let c_sn = 1.0 + 0.15 * re.powf(0.687);
        v_t = v_stokes / c_sn;
    }

    let v_rel = (vy as f64) - u_fy;
    let rel_err = (v_rel - (-v_t)).abs() / v_t;
    assert!(vy < 0.0, "particle did not settle downward: vy={vy}");
    assert!(
        rel_err < 0.05,
        "settling v_rel={v_rel:.6e} vs -V_t={:.6e} (vy={vy:.6e}, u_fy={u_fy:.6e}, rel_err={rel_err:.4})",
        -v_t
    );
}

// ============================================================================
// 8. Two-Way Particle Momentum Conservation, `SAVE`/`RESTORE`, & Split Parity
// ============================================================================

/// Reference: Exact Newton's third-law momentum conservation in a periodic box:
/// - Zero external force (`g = 0`): `P_pool_x(t) + m_p * v_x(t) == m_p * v_x(0)` identically.
/// - Uniform gravity (`g_y = -1e-4`): `(P_pool_y(N) + m_p * v_y(N)) == N * (M_fluid + (rho_p - 1)*V_p) * g_y`.
/// Also checks `SAVE`/`RESTORE` trajectory bit-parity and `OMP_LBM_SPLIT=2,1,1` seam migration.
#[test]
fn particles_momentum_balance() {
    if !common::gate_device("particles_momentum_balance", discover_devices().len()) {
        return;
    }

    let d = 0.4_f64;
    let vp = (PI / 6.0) * d.powi(3);

    // --- Part A: Zero-gravity momentum exchange, SAVE/RESTORE, and 2,1,1 seam parity ---
    let run_zero_g = |split: &str, test_save_restore: bool| -> ([f32; 6], [f64; 8]) {
        let rho_p = 10.0_f64;
        let mp = rho_p * vp;
        let vx0 = 0.05_f64;
        let mut cli = LbmClient::spawn(&[("OMP_LBM_SPLIT", split)]);
        cli.send_ok("INIT 32 32 1 0.08 0 0 0 0 0 0");
        let bp = cli.send_with_f32_payload(
            &format!("PSEED 0 1 coupled {rho_p} d={d} vx={vx0} vy=0 vz=0"),
            None,
            &[15.98_f32, 16.0, 0.5],
        );
        assert!(!bp.is_err, "PSEED failed: {}", bp.first_line());
        cli.send_ok("START");

        cli.send_ok("STEP 20 1 0");
        if test_save_restore {
            let sv = cli.send_ok("SAVE");
            assert!(sv.first_line().starts_with("SAVED "));
        }
        let s60 = cli.send_ok("STEP 40 1 0");
        let p60 = parse_part_line(&s60, 0)[0];
        let b60 = parse_budget_vals(&cli.send_ok("BUDGET"));

        assert!(p60[3] > 0.0 && (p60[3] as f64) < vx0, "particle failed to decelerate by drag: vx(60) = {}", p60[3]);
        assert!(b60[5] > 0.0, "fluid failed to gain +x momentum: {}", b60[5]);
        let p_tot = b60[5] + mp * (p60[3] as f64);
        let p_init = mp * vx0;
        let rel_err = (p_tot - p_init).abs() / p_init;
        assert!(
            rel_err < 1.0e-5,
            "split={split}: momentum not conserved: tot={p_tot:.8e} vs init={p_init:.8e} (rel={rel_err:.3e})"
        );

        if test_save_restore {
            cli.send_ok("RESTORE");
            let s60_r = cli.send_ok("STEP 40 1 0");
            let p60_r = parse_part_line(&s60_r, 0)[0];
            let b60_r = parse_budget_vals(&cli.send_ok("BUDGET"));
            for i in 0..6 {
                assert!(
                    (p60_r[i] - p60[i]).abs() < 1.0e-7,
                    "RESTORE particle component {i} mismatch: {} vs {}",
                    p60_r[i],
                    p60[i]
                );
            }
            for i in 0..8 {
                assert!(
                    (b60_r[i] - b60[i]).abs() < 1.0e-10,
                    "RESTORE budget[{i}] mismatch: {} vs {}",
                    b60_r[i],
                    b60[i]
                );
            }
        }
        cli.quit();
        (p60, b60)
    };

    let (p_s1, b_s1) = run_zero_g("1,1,1", true);
    let (p_s2, b_s2) = run_zero_g("2,1,1", false);
    assert!(p_s1[0] > 16.0, "particle should cross x=16 seam: x={}", p_s1[0]);
    for i in 0..6 {
        assert!(
            (p_s2[i] - p_s1[i]).abs() < 1.0e-5,
            "2,1,1 vs 1,1,1 particle[{i}] mismatch across seam: {} vs {}",
            p_s2[i],
            p_s1[i]
        );
    }
    for i in 0..8 {
        assert!((b_s2[i] - b_s1[i]).abs() < 1.0e-5, "2,1,1 vs 1,1,1 budget[{i}] mismatch: {} vs {}", b_s2[i], b_s1[i]);
    }

    // --- Part B: Nonzero-gravity exact total impulse balance ---
    let gy = -1.0e-4_f64;
    let rho_p_b = 5.0_f64;
    let mp_b = rho_p_b * vp;
    let mut cli_g = LbmClient::spawn(&[]);
    cli_g.send_ok(&format!("INIT 32 32 1 0.08 0 {gy} 0 0 0 0"));
    cli_g.send_with_f32_payload(
        &format!("PSEED 0 1 coupled {rho_p_b} d={d} vx=0 vy=0 vz=0"),
        None,
        &[16.0_f32, 16.0, 0.5],
    );
    cli_g.send_ok("START");
    let n_steps = 40_u64;
    let sg = cli_g.send_ok(&format!("STEP {n_steps} 1 0"));
    let pg = parse_part_line(&sg, 0)[0];
    let bg = parse_budget_vals(&cli_g.send_ok("BUDGET"));
    cli_g.quit();

    let py_tot = bg[6] + mp_b * (pg[4] as f64);
    let m_fluid = 32.0 * 32.0;
    let py_expected = (n_steps as f64) * (m_fluid + (rho_p_b - 1.0) * vp) * gy;
    let g_rel_err = (py_tot - py_expected).abs() / py_expected.abs();
    assert!(
        g_rel_err < 1.0e-5,
        "gravity impulse mismatch: py_tot={py_tot:.8e} vs expected={py_expected:.8e} (rel={g_rel_err:.3e})"
    );

    // Regression (Finding 1): thermal=1 natural convection updates T during part_step_all and agrees 1,1,1 vs 2,1,1.
    let run_thermal_part = |split: Option<&str>| -> [f32; 6] {
        let envs = split.map(|s| vec![("OMP_LBM_SPLIT", s)]).unwrap_or_default();
        let mut cli = LbmClient::spawn(&envs);
        cli.send_ok("INIT 32 32 1 0.05 0 -1e-3 0 0.1 0.05 0 thermal=1");
        cli.send_ok("BOUNDARY x0 twall 0 0 0 1 1.5");
        cli.send_ok("BOUNDARY x1 twall 0 0 0 1 0.5");
        cli.send_ok("BOUNDARY y0 wall 0 0 0 1 1");
        cli.send_ok("BOUNDARY y1 wall 0 0 0 1 1");
        cli.send_ok("INITFLOW 0 0 0 1");
        let b = cli.send_with_f32_payload("PSEED 0 1 passive 1.0", None, &[3.0_f32, 16.0, 0.5]);
        assert!(!b.is_err, "thermal PSEED failed: {}", b.first_line());
        cli.send_ok("START");
        let step = cli.send_ok("STEP 120 1 0");
        let p = parse_part_line(&step, 0);
        cli.quit();
        assert_eq!(p.len(), 1);
        p[0]
    };
    let th_single = run_thermal_part(None);
    let th_split = run_thermal_part(Some("2,1,1"));
    assert!(
        (th_single[1] - 16.0).abs() > 1.0e-3 && th_single[4] > 1.0e-4,
        "thermal natural convection should advect passive particle (got {:?})",
        th_single
    );
    for k in 0..6 {
        let diff = (th_single[k] - th_split[k]).abs();
        assert!(
            diff < 1.0e-5,
            "thermal=1 particle split mismatch col {k}: single={} vs split={} (diff={diff:.3e})",
            th_single[k],
            th_split[k]
        );
    }

    // Regression (Finding 2): fast coupled particle crossing split seam preserves halo_w=2 parity.
    let run_seam_cross = |split: Option<&str>| -> ([f32; 6], f64) {
        let envs = split.map(|s| vec![("OMP_LBM_SPLIT", s)]).unwrap_or_default();
        let mut cli = LbmClient::spawn(&envs);
        cli.send_ok("INIT 32 32 1 0.1 0 0 0 0 0 0");
        cli.send_ok("BOUNDARY x0 periodic 0 0 0 1 1");
        cli.send_ok("BOUNDARY x1 periodic 0 0 0 1 1");
        cli.send_ok("BOUNDARY y0 wall 0 0 0 1 1");
        cli.send_ok("BOUNDARY y1 wall 0 0 0 1 1");
        let b = cli.send_with_f32_payload("PSEED 0 1 coupled 100.0 d=1.0 vx=0.6", None, &[15.7_f32, 16.0, 0.5]);
        assert!(!b.is_err, "seam coupled PSEED failed: {}", b.first_line());
        cli.send_ok("START");
        let step = cli.send_ok("STEP 10 1 0");
        let p = parse_part_line(&step, 0);
        let bg = parse_budget_vals(&cli.send_ok("BUDGET"));
        cli.quit();
        assert_eq!(p.len(), 1);
        (p[0], bg[5])
    };
    let (sc_single, px_single) = run_seam_cross(None);
    let (sc_split, px_split) = run_seam_cross(Some("2,1,1"));
    assert!(sc_single[0] > 18.0, "expected fast particle to cross seam: {:?}", sc_single);
    for k in 0..6 {
        let diff = (sc_single[k] - sc_split[k]).abs();
        assert!(
            diff < 1.0e-5,
            "fast coupled seam crossing mismatch col {k}: single={} vs split={} (diff={diff:.3e})",
            sc_single[k],
            sc_split[k]
        );
    }
    assert!((px_single - px_split).abs() < 1.0e-4, "fast coupled seam fluid Px mismatch: {px_single} vs {px_split}");

    // Regression (Finding 3): split closed-outer boundary exits farfield -X without wrapping to +X wall.
    let mut cli_exit = LbmClient::spawn(&[("OMP_LBM_SPLIT", "2,1,1")]);
    cli_exit.send_ok("INIT 32 16 1 0.1 0 0 0 0 0 0");
    cli_exit.send_ok("BOUNDARY x0 farfield -0.2 0 0 1 1");
    cli_exit.send_ok("BOUNDARY x1 wall 0 0 0 1 1");
    cli_exit.send_ok("BOUNDARY y0 wall 0 0 0 1 1");
    cli_exit.send_ok("BOUNDARY y1 wall 0 0 0 1 1");
    let b_ex = cli_exit.send_with_f32_payload("PSEED 0 1 passive 1.0 vx=-0.6", None, &[0.35_f32, 8.0, 0.5]);
    assert!(!b_ex.is_err, "split exit PSEED failed: {}", b_ex.first_line());
    cli_exit.send_ok("START");
    let st_ex = cli_exit.send_ok("STEP 3 1 0");
    assert!(
        parse_part_line(&st_ex, 0).is_empty(),
        "particle crossing split farfield -x must deactivate cleanly, got {:?}",
        parse_part_line(&st_ex, 0)
    );
    cli_exit.quit();
}

// ============================================================================
// 9. Bitwise `FP32` Split Parity Across `D2Q9`, `D3Q19`, `D3Q27`
// ============================================================================

/// Reference: Sequential axis-by-axis Esoteric Pull crossing halo exchange
/// produces exact bitwise (`max_abs_diff == 0.0`) equivalence across sub-domain splits.
#[test]
fn lbm_split_bitwise_fp32() {
    if !common::gate_device("lbm_split_bitwise_fp32", discover_devices().len()) {
        return;
    }

    struct CanonicalOut {
        proto_lines: Vec<String>,
        payloads: Vec<Vec<f32>>,
        budgets: Vec<[f64; 8]>,
    }

    let run_case = |init_cmd: &str, is_3d: bool, split_env: &str, with_save_restore: bool| -> CanonicalOut {
        let mut cli = LbmClient::spawn(&[("OMP_LBM_SPLIT", split_env)]);
        cli.send_ok(init_cmd);
        cli.send_ok("BOUNDARY x0 farfield 0.04 0 0 1 1");
        cli.send_ok("BOUNDARY x1 farfield 0.04 0 0 1 1");
        cli.send_ok("BOUNDARY y0 wall 0 0 0 1 1");
        cli.send_ok("BOUNDARY y1 wall 0 0 0 1 1");
        if is_3d {
            cli.send_ok("BOUNDARY z0 wall 0 0 0 1 1");
            cli.send_ok("BOUNDARY z1 wall 0 0 0 1 1");
            cli.send_ok("INITFLOW 0.04 0 0 1");
            let m = cube_mesh(0.0, 0.0, 0.0, 2.5);
            cli.send_with_f32_payload("OBJECT 0 mesh 0", Some(&format!("MESH {}", m.len() / 9)), &m);
            cli.send_ok("POSE 0 8 8 8 1 0 0 0 0 0 0 0 0 0");
            cli.send_with_f32_payload("PROBES 2", None, &[4.5_f32, 8.5, 8.5, 12.5, 8.5, 8.5]);
            cli.send_ok("SLICE y 8 16 16");
            cli.send_ok("VOLUME 16 16 16");
        } else {
            cli.send_ok("INITFLOW 0.04 0 0 1");
            let sq = square_poly(0.0, 0.0, 3.0);
            cli.send_with_f32_payload("OBJECT 0 poly 0", Some(&format!("POLY {}", sq.len() / 2)), &sq);
            cli.send_ok("POSE 0 12 12 0.5 1 0 0 0 0 0 0 0 0 0");
            cli.send_with_f32_payload("PROBES 2", None, &[6.5_f32, 12.5, 0.5, 18.5, 12.5, 0.5]);
            cli.send_ok("SLICE z 0 24 24");
        }
        cli.send_ok("START");

        let mut blocks = Vec::new();
        blocks.push(cli.send_ok("STEP 10 1 0"));
        if with_save_restore {
            cli.send_ok("SAVE");
            blocks.push(cli.send_ok("STEP 10 1 1"));
            cli.send_ok("RESTORE");
            blocks.push(cli.send_ok("STEP 10 1 1"));
        } else {
            blocks.push(cli.send_ok("STEP 10 1 1"));
        }
        let budget = parse_budget_vals(&cli.send_ok("BUDGET"));
        cli.quit();

        let mut proto_lines = Vec::new();
        let mut payloads = Vec::new();
        for b in blocks {
            for l in b.lines {
                if l.body.starts_with("STEP ") {
                    let toks: Vec<&str> = l.body.split_whitespace().collect();
                    proto_lines.push(format!("STEP {} {}", toks[1], toks[2]));
                } else if l.body.starts_with("FIELD ") || l.body.starts_with("VOLUME ") {
                    proto_lines.push(l.body.clone());
                    payloads.push(bytes_to_f32(&l.payload));
                } else {
                    proto_lines.push(l.body);
                }
            }
        }
        CanonicalOut { proto_lines, payloads, budgets: vec![budget] }
    };

    let assert_bitwise_eq = |label: &str, ref_out: &CanonicalOut, split_out: &CanonicalOut| {
        assert_eq!(
            ref_out.proto_lines.len(),
            split_out.proto_lines.len(),
            "{label}: canonicalized protocol line count differs"
        );
        for (li, (la, lb)) in ref_out.proto_lines.iter().zip(split_out.proto_lines.iter()).enumerate() {
            if la.starts_with("F ") && lb.starts_with("F ") {
                // Force reduction sums per-cell f32 contributions in subdomain order; allow
                // f32 floating-point associativity (<= 1e-6) while keeping all field cells bitwise exact.
                let ta: Vec<&str> = la.split_whitespace().collect();
                let tb: Vec<&str> = lb.split_whitespace().collect();
                assert_eq!(ta.len(), tb.len(), "{label}: line[{li}] token count differs: {la} vs {lb}");
                assert_eq!(ta[0..2], tb[0..2], "{label}: line[{li}] object id differs: {la} vs {lb}");
                for k in 2..ta.len() {
                    let va: f64 = ta[k].parse().expect("f64 force");
                    let vb: f64 = tb[k].parse().expect("f64 force");
                    assert!(
                        (va - vb).abs() <= 1.0e-6 * (1.0 + va.abs()),
                        "{label}: line[{li}] field[{k}] differs beyond f32 reduction associativity: {va} vs {vb}"
                    );
                }
            } else {
                assert_eq!(la, lb, "{label}: canonicalized protocol line[{li}] differs");
            }
        }
        assert_eq!(ref_out.payloads.len(), split_out.payloads.len());
        for (idx, (a, b)) in ref_out.payloads.iter().zip(split_out.payloads.iter()).enumerate() {
            assert_eq!(a.len(), b.len());
            let mut max_diff = 0.0_f32;
            let mut bit_mismatches = 0_usize;
            for (&va, &vb) in a.iter().zip(b.iter()) {
                let d = (va - vb).abs();
                if d > max_diff {
                    max_diff = d;
                }
                if va.to_bits() != vb.to_bits() {
                    bit_mismatches += 1;
                }
            }
            assert!(
                max_diff == 0.0 && bit_mismatches == 0,
                "{label} payload[{idx}]: max_abs_diff={max_diff:.3e}, bit_mismatches={bit_mismatches}"
            );
        }
        for i in 0..8 {
            let d = (ref_out.budgets[0][i] - split_out.budgets[0][i]).abs();
            assert!(d < 1.0e-11, "{label} budget[{i}] diff = {d:.3e}");
        }
    };

    // D2Q9 with SAVE/RESTORE
    let d2_ref = run_case("INIT 24 24 1 0.05 0 0 0 0 0 0 lattice=D2Q9 fp=FP32 les=0", false, "1,1,1", true);
    for split in ["2,1,1", "2,2,1"] {
        let d2_s = run_case("INIT 24 24 1 0.05 0 0 0 0 0 0 lattice=D2Q9 fp=FP32 les=0", false, split, true);
        assert_bitwise_eq(&format!("D2Q9 {split}"), &d2_ref, &d2_s);
    }

    // D3Q19
    let d3_19_ref = run_case("INIT 16 16 16 0.05 0 0 0 0 0 0 lattice=D3Q19 fp=FP32 les=1", true, "1,1,1", false);
    for split in ["2,1,1", "2,2,1", "2,2,2"] {
        let d3_19_s = run_case("INIT 16 16 16 0.05 0 0 0 0 0 0 lattice=D3Q19 fp=FP32 les=1", true, split, false);
        assert_bitwise_eq(&format!("D3Q19 {split}"), &d3_19_ref, &d3_19_s);
    }

    // D3Q27
    let d3_27_ref = run_case("INIT 16 16 16 0.05 0 0 0 0 0 0 lattice=D3Q27 fp=FP32 les=1", true, "1,1,1", false);
    for split in ["2,1,1", "2,2,2"] {
        let d3_27_s = run_case("INIT 16 16 16 0.05 0 0 0 0 0 0 lattice=D3Q27 fp=FP32 les=1", true, split, false);
        assert_bitwise_eq(&format!("D3Q27 {split}"), &d3_27_ref, &d3_27_s);
    }
}

// ============================================================================
// 10. `FP16S` vs `FP32` Accuracy on 3D Flow Around Sphere (`Re = 20`)
// ============================================================================

/// Reference: Lehmann et al. (*Phys. Rev. E* 106, 015308, 2022) shifted exponent-scaled FP16S
/// representation achieves ~`1e-4`–`1e-3` relative error vs `FP32`. Checks 3D sphere drag `F_x`
/// and `max|u|` (`40x24x24`, `D3Q19`, `Re = U*D/nu = 0.05*8/0.02 = 20`) within 1.5%.
#[test]
fn lbm_fp16s_vs_fp32_cylinder() {
    if !common::gate_device("lbm_fp16s_vs_fp32_cylinder", discover_devices().len()) {
        return;
    }

    let sphere = icosphere_mesh(0.0, 0.0, 0.0, 4.0, 2);
    let run_fp = |fp: &str| -> (f64, f64) {
        let mut cli = LbmClient::spawn(&[]);
        cli.send_ok(&format!("INIT 40 24 24 0.02 0 0 0 0 0 0 lattice=D3Q19 fp={fp} les=1"));
        cli.send_ok("BOUNDARY x0 farfield 0.05 0 0 1 1");
        cli.send_ok("BOUNDARY x1 farfield 0.05 0 0 1 1");
        cli.send_ok("BOUNDARY y0 periodic 0 0 0 1 1");
        cli.send_ok("BOUNDARY y1 periodic 0 0 0 1 1");
        cli.send_ok("BOUNDARY z0 periodic 0 0 0 1 1");
        cli.send_ok("BOUNDARY z1 periodic 0 0 0 1 1");
        cli.send_ok("INITFLOW 0.05 0 0 1");
        cli.send_with_f32_payload("OBJECT 0 mesh 0", Some(&format!("MESH {}", sphere.len() / 9)), &sphere);
        cli.send_ok("POSE 0 14 12 12 1 0 0 0 0 0 0 0 0 0");
        cli.send_ok("START");
        let s = cli.send_ok("STEP 300 1 0");
        let (_, max_u) = parse_step_line(&s);
        let f = parse_force_line(&s, 0);
        cli.quit();
        (f[0], max_u)
    };

    let (fx_32, umax_32) = run_fp("FP32");
    let (fx_16, umax_16) = run_fp("FP16S");

    assert!(fx_32 > 0.0 && fx_16 > 0.0, "expected positive drag: {fx_32}, {fx_16}");
    let fx_rel = (fx_16 - fx_32).abs() / fx_32;
    let u_rel = (umax_16 - umax_32).abs() / umax_32;
    assert!(
        fx_rel < 0.015 && u_rel < 0.015,
        "FP16S vs FP32 divergence: Fx=({fx_16:.6e} vs {fx_32:.6e}, rel={fx_rel:.4}), umax=({umax_16:.6e} vs {umax_32:.6e}, rel={u_rel:.4})"
    );
}

// ============================================================================
// 11. `wgpu` vs `cuda` Runtime Agreement (Skips Cleanly if CUDA Unavailable)
// ============================================================================

/// Reference: the same `FP32` simulation executed on `runtime=wgpu`
/// and `runtime=cuda` must agree within 0.5% on obstacle force and peak speed.
#[test]
fn lbm_runtime_agreement() {
    let devs = discover_devices();
    let wgpu_dev =
        devs.iter().find(|d| d.runtime == "wgpu" && d.is_gpu).or_else(|| devs.iter().find(|d| d.runtime == "wgpu"));
    let cuda_dev = devs.iter().find(|d| d.runtime == "cuda");

    let (Some(wdev), Some(cdev)) = (wgpu_dev, cuda_dev) else {
        // genuinely optional: most machines have no CUDA runtime, so this never turns into a failure
        common::skip_note(
            "lbm_runtime_agreement",
            &format!(
                "requires both wgpu and cuda runtimes (found: {:?})",
                devs.iter().map(|d| format!("{}:{}({})", d.id, d.runtime, d.name)).collect::<Vec<_>>()
            ),
        );
        return;
    };

    let sphere = icosphere_mesh(0.0, 0.0, 0.0, 4.0, 2);
    let run_dev = |dev_id: usize| -> (f64, f64) {
        let mut cli = LbmClient::spawn(&[]);
        cli.send_ok(&format!("INIT 32 24 24 0.04 0 0 0 0 0 {dev_id} lattice=D3Q19 fp=FP32 les=1"));
        cli.send_ok("BOUNDARY x0 farfield 0.05 0 0 1 1");
        cli.send_ok("BOUNDARY x1 farfield 0.05 0 0 1 1");
        cli.send_ok("BOUNDARY y0 periodic 0 0 0 1 1");
        cli.send_ok("BOUNDARY y1 periodic 0 0 0 1 1");
        cli.send_ok("BOUNDARY z0 periodic 0 0 0 1 1");
        cli.send_ok("BOUNDARY z1 periodic 0 0 0 1 1");
        cli.send_ok("INITFLOW 0.05 0 0 1");
        cli.send_with_f32_payload("OBJECT 0 mesh 0", Some(&format!("MESH {}", sphere.len() / 9)), &sphere);
        cli.send_ok("POSE 0 12 12 12 1 0 0 0 0 0 0 0 0 0");
        cli.send_ok("START");
        let s = cli.send_ok("STEP 200 1 0");
        let (_, max_u) = parse_step_line(&s);
        let f = parse_force_line(&s, 0);
        cli.quit();
        (f[0], max_u)
    };

    let (fx_w, u_w) = run_dev(wdev.id);
    let (fx_c, u_c) = run_dev(cdev.id);
    let fx_rel = (fx_w - fx_c).abs() / fx_c.abs().max(1e-12);
    let u_rel = (u_w - u_c).abs() / u_c.abs().max(1e-12);
    assert!(
        fx_rel < 0.005 && u_rel < 0.005,
        "wgpu vs cuda mismatch: Fx=({fx_w:.6e} vs {fx_c:.6e}), umax=({u_w:.6e} vs {u_c:.6e})"
    );
}

// ============================================================================
// 12. Protocol v3 §12 Feature Compatibility Matrix & Non-Fatal Error Recovery
// ============================================================================

/// Reference: the feature compatibility matrix of `lbm/PROTOCOL.md`:
/// verifies every forbidden feature combination emits `@@OMP ERR ...` without terminating
/// `omp-lbm`, leaving the helper responsive to subsequent `HELLO` and valid simulation commands.
#[test]
fn protocol_v3_compatibility_matrix() {
    if !common::gate_device("protocol_v3_compatibility_matrix", discover_devices().len()) {
        return;
    }

    let check_alive = |cli: &mut LbmClient| {
        let h = cli.send_ok("HELLO");
        assert!(h.first_line().starts_with("HELLO proto=3"), "unexpected HELLO after ERR: {}", h.first_line());
    };

    // --- Session 1: fs=1 + thermal=1 rejected, then valid fs=1 session tests all §12 ERR rules ---
    let mut cli = LbmClient::spawn(&[]);
    let e_init = cli.send_err("INIT 16 16 1 0.05 0 0 0 0 0 0 fs=1 thermal=1");
    assert_eq!(e_init, "ERR INIT: free surface (fs=1) cannot be combined with the thermal lattice (thermal=1)");
    check_alive(&mut cli);

    cli.send_ok("INIT 16 16 1 0.05 0 0 0 0 0 0 fs=1");

    assert_eq!(
        cli.send_err("SCALARS 1 0 0.01 0"),
        "ERR SCALARS: transported scalars are not supported with free surface (fs=1)"
    );
    check_alive(&mut cli);

    let b_src = cli.send_with_f32_payload("SOURCE 0 1 0.1 0 1", None, &[8.0_f32, 8.0, 0.5]);
    assert!(b_src.is_err);
    assert_eq!(b_src.first_line(), "ERR SOURCE: sources are not supported with free surface (fs=1)");
    check_alive(&mut cli);

    let sq = square_poly(0.0, 0.0, 2.0);
    let b_obj = cli.send_with_f32_payload("OBJECT 0 poly 0", Some("POLY 4"), &sq);
    assert!(!b_obj.is_err, "valid OBJECT failed: {}", b_obj.first_line());

    assert_eq!(cli.send_err("QWALL 0 0.1"), "ERR QWALL: wall heat sources are not supported with free surface (fs=1)");
    check_alive(&mut cli);

    assert_eq!(
        cli.send_err("REACT 0 101325 1e-3 1 300 2500 0 1"),
        "ERR REACT: reactions are not supported with free surface (fs=1)"
    );
    check_alive(&mut cli);

    // Moving POSE before START (v != 0 and w != 0) is now supported with free surface (fs=1)
    cli.send_ok("POSE 0 8 8 0.5 1 0 0 0 0.01 0 0 0 0 0");
    cli.send_ok("POSE 0 8 8 0.5 1 0 0 0 0 0 0 0 0 0.01");
    cli.send_ok("POSE 0 8 8 0.5 1 0 0 0 0 0 0 0 0 0");

    let b_ibm = cli.send_with_f32_payload(
        "IBM 0 1 8 8 0.5 0 0 0 0 0 0 0",
        None,
        &[8.0_f32, 8.0, 0.5, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    );
    assert!(b_ibm.is_err);
    assert_eq!(b_ibm.first_line(), "ERR IBM: immersed boundary markers are not supported with free surface (fs=1)");
    check_alive(&mut cli);

    let b_pcpl = cli.send_with_f32_payload("PSEED 0 1 coupled 2.0", None, &[4.0_f32, 4.0, 0.5]);
    assert!(!b_pcpl.is_err, "two-way coupled particles with fs=1 must succeed");
    cli.send_ok("PREMOVE 0");
    check_alive(&mut cli);

    assert!(cli.send_err("SURFTENS -0.01").contains("SURFTENS"), "expected negative SURFTENS error");
    check_alive(&mut cli);

    assert_eq!(cli.send_err("PREMOVE 99"), "ERR PREMOVE: unknown particle set 99");
    check_alive(&mut cli);

    // Valid passive particles + FILL + static POSE + START
    cli.send_ok("FILL box 2 2 0 10 10 1");
    cli.send_ok("POSE 0 13 13 0.5 1 0 0 0 0 0 0 0 0 0");
    let b_ppass = cli.send_with_f32_payload("PSEED 0 1 passive 1.0", None, &[4.0_f32, 4.0, 0.5]);
    assert!(!b_ppass.is_err, "passive particle with fs=1 must succeed");
    cli.send_ok("START");

    // Moving/relocating POSE after START while fs=1 succeeds and preserves finite wetted forces
    cli.send_ok("POSE 0 13 13 0.5 1 0 0 0 0.005 0 0 0 0 0");
    cli.send_ok("POSE 0 12 13 0.5 1 0 0 0 0 0 0 0 0 0");
    let step_mv = cli.send_ok("STEP 2 1 0");
    let force_line = step_mv.find_prefix("F 0 ").expect("F 0 report after fs=1 POSE move");
    assert!(
        force_line.body.split_whitespace().skip(2).all(|s| s.parse::<f64>().is_ok_and(|v| v.is_finite())),
        "non-finite fs=1 moving F 0: {}",
        force_line.body
    );
    cli.send_ok("POSE 0 13 13 0.5 1 0 0 0 0 0 0 0 0 0");

    let b_obj_post = cli.send_with_f32_payload("OBJECT 0 poly 0", Some("POLY 4"), &sq);
    assert!(b_obj_post.is_err);
    assert_eq!(
        b_obj_post.first_line(),
        "ERR OBJECT: modifying voxelized objects after START is not supported with free surface (fs=1)"
    );
    check_alive(&mut cli);

    // Same-pose resting POSE must still succeed post-START with fs=1
    cli.send_ok("POSE 0 13 13 0.5 1 0 0 0 0 0 0 0 0 0");

    let e_save = cli.send_err("SAVE");
    assert!(e_save.starts_with("ERR SAVE: free surface (fs=1)"), "unexpected SAVE err: {e_save}");
    check_alive(&mut cli);

    let s = cli.send_ok("STEP 2 1 0");
    assert_eq!(parse_step_line(&s).0, 4);
    cli.quit();

    // --- Session 2: thermal=1 + GFORCE and fs=0 + FILL/SURFTENS ---
    let mut cli_th = LbmClient::spawn(&[]);
    cli_th.send_ok("INIT 16 16 1 0.05 0 -1e-4 0 0.02 0.001 0 thermal=1");
    assert_eq!(
        cli_th.send_err("GFORCE 0 -2e-4 0"),
        "ERR GFORCE: thermal mode uses the INIT volume force as Boussinesq gravity"
    );
    check_alive(&mut cli_th);

    assert_eq!(cli_th.send_err("FILL box 0 0 0 4 4 1"), "ERR FILL: free surface is not enabled (fs=1 required)");
    check_alive(&mut cli_th);

    assert_eq!(cli_th.send_err("SURFTENS 0.01"), "ERR SURFTENS: free surface is not enabled (fs=1 required)");
    check_alive(&mut cli_th);

    // PSEED is supported with fs=0 & thermal=1
    let b_p0 = cli_th.send_with_f32_payload("PSEED 0 1 coupled 2.0", None, &[8.0_f32, 8.0, 0.5]);
    assert!(!b_p0.is_err, "PSEED with fs=0 failed: {}", b_p0.first_line());
    cli_th.send_ok("START");
    let st = cli_th.send_ok("STEP 2 1 0");
    assert_eq!(parse_step_line(&st).0, 2);
    cli_th.quit();
}

// ============================================================================
// 13. Startup ramp and hydrostatic initial state (`STARTUP`)
// ============================================================================

/// Reference: Joukowsky pressure pulse `Delta rho = U / c_s` of an impulsive start. A cylinder (`D = 20` cells) in a `240 × 120` box with
/// far-field faces at `U = 0.1`, `nu = 0.02` (`Re = 100`). The impulsive start (`INITFLOW` at `U`) sends the
/// Joukowsky pulse `Delta rho = U / c_s = 0.17` off the cylinder; in a D2Q9 test run the probe two diameters
/// upstream peaks at 12× its later stagnation value. With `STARTUP ramp=416` (one acoustic transit `sqrt(3) · 240`)
/// it rises to that value without overshoot (test run: 1.02×). Required: ramped peak below 35 % of the impulsive
/// peak, and both runs agree at the probe 784 steps after the ramp (wake development delayed by about `ramp / 2`).
#[test]
fn startup_ramp_removes_impulsive_pressure_wave() {
    if !common::gate_device("startup_ramp_removes_impulsive_pressure_wave", discover_devices().len()) {
        return;
    }
    let poly = circle_poly(0.0, 0.0, 10.0, 64);
    let run = |ramp: u64| -> (f64, f64) {
        let mut cli = LbmClient::spawn(&[]);
        cli.send_ok("INIT 240 120 1 0.02 0 0 0 0 0 0");
        for face in ["x0", "x1", "y0", "y1"] {
            cli.send_ok(&format!("BOUNDARY {face} farfield 0.1 0 0 1 1"));
        }
        cli.send_ok("INITFLOW 0.1 0 0 1");
        if ramp > 0 {
            cli.send_ok(&format!("STARTUP ramp={ramp}"));
        }
        cli.send_with_f32_payload("OBJECT 0 poly 0", Some(&format!("POLY {}", poly.len() / 2)), &poly);
        cli.send_ok("POSE 0 80 60 0.5 1 0 0 0 0 0 0 0 0 0");
        cli.send_with_f32_payload("PROBES 1", None, &[40.5_f32, 60.5, 0.5]);
        cli.send_ok("START");
        let mut peak = 0.0_f64;
        let mut last = 0.0_f64;
        for _ in 0..300 {
            let s = cli.send_ok("STEP 4 1 0");
            let p = parse_probe_line(&s, 0);
            peak = peak.max((p[0] - 1.0).abs());
            last = p[0] - 1.0;
        }
        cli.quit();
        (peak, last)
    };
    let (peak_imp, last_imp) = run(0);
    let (peak_ramp, last_ramp) = run(416);
    assert!(
        peak_imp > 3.0 * last_imp.abs(),
        "impulsive start: expected a startup pulse above the stagnation value (peak {peak_imp:.3e}, final {last_imp:.3e})"
    );
    assert!(
        peak_ramp < 0.35 * peak_imp,
        "startup ramp: probe peak {peak_ramp:.3e} not below 35 % of the impulsive peak {peak_imp:.3e}"
    );
    assert!(
        (last_ramp - last_imp).abs() < 0.2 * last_imp.abs() + 2.0e-4,
        "startup ramp changes the flow after the ramp: probe {last_ramp:.4e} vs impulsive {last_imp:.4e}"
    );
}

/// Reference: hydrostatic balance of the lattice with Guo forcing, `c_s^2 d rho / dy = g_y` (the setup of
/// `fs_hydrostatic_rest`, `g_y = -1e-4`, liquid 17 cells deep). With `STARTUP hydro=1` the liquid starts in
/// equilibrium: the probe pressure difference is exact from the first step and the liquid stays at rest (largest
/// speed over 300 steps, sampled every 20 steps, below 0.2× that of the uniform start). From a
/// uniform density the column falls onto its floor and rings at `rho g H` (a test run keeps 26 % of `rho g H`
/// after 200 steps), which is why `fs_hydrostatic_rest` needs 4500 steps to settle.
#[test]
fn startup_hydrostatic_free_surface_starts_at_rest() {
    if !common::gate_device("startup_hydrostatic_free_surface_starts_at_rest", discover_devices().len()) {
        return;
    }
    let gy = -1.0e-4_f64;
    let run = |hydro: bool| -> (f64, f64, f64, f64) {
        let mut cli = LbmClient::spawn(&[]);
        cli.send_ok(&format!("INIT 24 32 1 0.1 0 {gy} 0 0 0 0 fs=1"));
        cli.send_ok("BOUNDARY x0 periodic 0 0 0 1 1");
        cli.send_ok("BOUNDARY x1 periodic 0 0 0 1 1");
        cli.send_ok("BOUNDARY y0 wall 0 0 0 1 1");
        cli.send_ok("BOUNDARY y1 wall 0 0 0 1 1");
        cli.send_ok("SURFTENS 0");
        if hydro {
            cli.send_ok("STARTUP hydro=1");
        }
        cli.send_ok("FILL box 0 0 0 24 17 1");
        cli.send_with_f32_payload("PROBES 2", None, &[12.5_f32, 2.5, 0.5, 12.5, 13.5, 0.5]);
        cli.send_ok("START");
        let s0 = cli.send_ok("STEP 0 1 0");
        let (_, mass0, _) = parse_fs_line(&s0);
        let dp0 = (parse_probe_line(&s0, 0)[0] - parse_probe_line(&s0, 1)[0]) / 3.0;
        // the largest speed over the run (STEP reports the speed at the end of the call)
        let mut max_u = 0.0_f64;
        let mut s1 = cli.send_ok("STEP 20 1 0");
        max_u = max_u.max(parse_step_line(&s1).1);
        for _ in 1..15 {
            s1 = cli.send_ok("STEP 20 1 0");
            max_u = max_u.max(parse_step_line(&s1).1);
        }
        let (_, mass1, _) = parse_fs_line(&s1);
        let dp1 = (parse_probe_line(&s1, 0)[0] - parse_probe_line(&s1, 1)[0]) / 3.0;
        cli.quit();
        (dp0, dp1, max_u, (mass1 - mass0).abs() / mass0)
    };
    let dp_exact = -gy * (13.5 - 2.5);
    let (dp0_h, dp1_h, umax_h, mass_err_h) = run(true);
    let (_, _, umax_u, _) = run(false);
    assert!(
        (dp0_h - dp_exact).abs() < 0.05 * dp_exact,
        "hydrostatic start: initial dp {dp0_h:.4e} vs exact {dp_exact:.4e}"
    );
    assert!(
        (dp1_h - dp_exact).abs() < 0.05 * dp_exact,
        "hydrostatic start: dp after 300 steps {dp1_h:.4e} vs exact {dp_exact:.4e}"
    );
    assert!(mass_err_h < 1.0e-5, "hydrostatic start: mass error {mass_err_h:.3e}");
    assert!(
        umax_h < 0.2 * umax_u,
        "hydrostatic start: max|u| {umax_h:.3e} not well below the uniform start's {umax_u:.3e}"
    );
}

// ============================================================================
// 15. Young–Laplace start of a static droplet (`STARTUP laplace=1`)
// ============================================================================

/// Reference: Young–Laplace law `Delta p = sigma * kappa`, `kappa = 1/R` (2D) and `2/R` (3D); the setups of
/// `fs_laplace_droplet`. From a uniform density the free-surface step imposes `rho = 1 + 3 sigma kappa` at the
/// interface of a drop that is still at `rho = 1` inside: the drop is squeezed to its pressure and rings at
/// `sigma kappa` (the full jump) with acoustic velocities of order `3 sigma kappa c_s`. With `STARTUP laplace=1`
/// the drop starts at `1 + 3 sigma kappa` (`kappa` from the volume of the circle / sphere): the initial pressure
/// jump is within 3 % of `sigma kappa` (the 64-gon / level-2 icosphere fills have 0.16 % / 3.4 % less volume
/// than the circle / sphere, so `kappa` reads 0.08 % / 1.2 % high), the probe
/// pressure over the first 400 steps stays within a third of the uniform start's excursion, and the start-up
/// wave inside the drop is damped: the rms velocity of the liquid cells (`phi == 1`, read from a 1:1 `FIELD`
/// slice every 5 steps over the first 50 steps) stays below half of the uniform start's, and the mean radial
/// velocity of the liquid (the drop's breathing) below a fifth of it, and the largest speed in the drop's core
/// (`r < R/2`, where the converging start-up wave focuses after `R / (2 c_s) = 12` steps, with about
/// `sigma kappa / c_s = 6.2e-4`) below half of the uniform start's. The domain-wide max|u| is not compared: in both
/// runs it is the current at the interface in the first steps, set by the local curvature of the voxelized polygon
/// (1.1-1.4e-3), which the Laplace start does not remove. With the default bulk viscosity of `fs=1` the uniform
/// start's wave is damped enough that both maxima are that interface current (1.24e-3 Laplace, 1.21e-3 uniform;
/// with `bulk=bgk` 1.12e-3 and 1.41e-3). Measured core speeds: 1.04e-4 against 4.71e-4 (`bulk=bgk`: 1.20e-4 against
/// 7.14e-4).
#[test]
fn startup_laplace_droplet_starts_in_equilibrium() {
    if !common::gate_device("startup_laplace_droplet_starts_in_equilibrium", discover_devices().len()) {
        return;
    }
    let sigma2 = 0.005_f64;
    let r2 = 14.0_f32;
    let dp2_exact = sigma2 / r2 as f64;
    // returns (initial dp, largest |dp - exact| over 400 steps, largest max|u| over the first 50 steps,
    // mass error, largest liquid u_rms, largest |mean radial velocity of the liquid|, largest speed in r < R/2)
    let run2 = |laplace: bool| -> (f64, f64, f64, f64, f64, f64, f64) {
        let mut cli = LbmClient::spawn(&[]);
        cli.send_ok("INIT 56 56 1 0.1 0 0 0 0 0 0 fs=1");
        cli.send_ok(&format!("SURFTENS {sigma2}"));
        if laplace {
            cli.send_ok("STARTUP laplace=1");
        }
        let poly = circle_poly(28.0, 28.0, r2, 64);
        let b_poly = cli.send_with_f32_payload("FILL poly", Some(&format!("POLY {}", poly.len() / 2)), &poly);
        assert!(!b_poly.is_err, "FILL poly failed: {}", b_poly.first_line());
        cli.send_with_f32_payload("PROBES 1", None, &[28.5_f32, 28.5, 0.5]);
        cli.send_ok("SLICE z 0 56 56");
        cli.send_ok("START");
        let s0 = cli.send_ok("STEP 0 1 0");
        let (_, mass0, _) = parse_fs_line(&s0);
        let dp0 = (parse_probe_line(&s0, 0)[0] - 1.0) / 3.0;
        let mut dev = 0.0_f64;
        let mut umax = 0.0_f64;
        let mut urms = 0.0_f64;
        let mut ur_mean = 0.0_f64;
        let mut u_core = 0.0_f64;
        let mut mass1 = mass0;
        // the first 50 steps every 5 steps (the start-up wave crosses the drop in R / c_s = 24 steps; later the
        // parasitic currents of the interface, ~1e-3, would mask the difference), then every 25 steps to 400
        for k in 0..24 {
            let n = if k < 10 { 5 } else { 25 };
            let want_field = if k < 10 { 1 } else { 0 };
            let s = cli.send_ok(&format!("STEP {n} 1 {want_field}"));
            let dp = (parse_probe_line(&s, 0)[0] - 1.0) / 3.0;
            dev = dev.max((dp - dp2_exact).abs());
            if k < 10 {
                umax = umax.max(parse_step_line(&s).1);
                // liquid cells (phi == 1) only: planes are u_a, u_b, u_n, rho, T, solid, phi
                let field = s.find_prefix("FIELD ").expect("missing FIELD");
                let vals = bytes_to_f32(&field.payload);
                let plane = 56 * 56;
                assert_eq!(vals.len(), 7 * plane, "expected 7 FIELD planes with fs=1");
                let (mut sum2, mut sum_r, mut n_liq) = (0.0_f64, 0.0_f64, 0_usize);
                for y in 0..56 {
                    for x in 0..56 {
                        let i = y * 56 + x;
                        if vals[6 * plane + i] >= 1.0 - 1.0e-6 {
                            let (ux, uy) = (vals[i] as f64, vals[plane + i] as f64);
                            let (dx, dy) = (x as f64 + 0.5 - 28.0, y as f64 + 0.5 - 28.0);
                            let rr = (dx * dx + dy * dy).sqrt().max(1.0e-9);
                            if rr < 0.5 * r2 as f64 {
                                u_core = u_core.max((ux * ux + uy * uy).sqrt());
                            }
                            sum2 += ux * ux + uy * uy;
                            sum_r += (ux * dx + uy * dy) / rr;
                            n_liq += 1;
                        }
                    }
                }
                assert!(n_liq > 100, "too few liquid cells: {n_liq}");
                urms = urms.max((sum2 / n_liq as f64).sqrt());
                ur_mean = ur_mean.max((sum_r / n_liq as f64).abs());
            }
            mass1 = parse_fs_line(&s).1;
        }
        cli.quit();
        (dp0, dev, umax, (mass1 - mass0).abs() / mass0, urms, ur_mean, u_core)
    };
    let (dp0_l, dev_l, umax_l, mass_err_l, urms_l, ur_l, core_l) = run2(true);
    let (dp0_u, dev_u, umax_u, _, urms_u, ur_u, core_u) = run2(false);
    println!(
        "2D drop, first 50 steps: max|u| {umax_l:.3e} (Laplace) / {umax_u:.3e} (uniform), liquid u_rms {urms_l:.3e} / \
         {urms_u:.3e}, core speed {core_l:.3e} / {core_u:.3e}; pressure excursion {dev_l:.3e} / {dev_u:.3e}"
    );
    assert!(
        (dp0_l - dp2_exact).abs() < 0.03 * dp2_exact,
        "2D Laplace start: initial dp {dp0_l:.4e} vs sigma/R {dp2_exact:.4e}"
    );
    assert!(dp0_u.abs() < 0.01 * dp2_exact, "uniform start: initial dp {dp0_u:.4e} should be 0");
    assert!(
        dev_l < dev_u / 3.0,
        "Laplace start: pressure excursion {dev_l:.3e} not well below the uniform start's {dev_u:.3e}"
    );
    assert!(
        urms_l < 0.5 * urms_u,
        "Laplace start: liquid u_rms {urms_l:.3e} not well below the uniform start's {urms_u:.3e}"
    );
    assert!(
        ur_l < 0.2 * ur_u,
        "Laplace start: mean radial velocity {ur_l:.3e} not well below the uniform start's {ur_u:.3e}"
    );
    assert!(
        core_l < 0.5 * core_u,
        "Laplace start: speed in the drop's core {core_l:.3e} not well below the uniform start's {core_u:.3e}"
    );
    assert!(mass_err_l < 1.0e-5, "Laplace start: mass error {mass_err_l:.3e}");

    // 3D sphere: the initial jump only
    let sigma3 = 0.004_f64;
    let r3 = 8.0_f32;
    let mut cli3 = LbmClient::spawn(&[]);
    cli3.send_ok("INIT 32 32 32 0.1 0 0 0 0 0 0 lattice=D3Q19 fp=FP32 les=0 fs=1");
    cli3.send_ok(&format!("SURFTENS {sigma3}"));
    cli3.send_ok("STARTUP laplace=1");
    let sphere = icosphere_mesh(16.0, 16.0, 16.0, r3, 2);
    let b_mesh = cli3.send_with_f32_payload("FILL mesh", Some(&format!("MESH {}", sphere.len() / 9)), &sphere);
    assert!(!b_mesh.is_err, "FILL mesh failed: {}", b_mesh.first_line());
    cli3.send_with_f32_payload("PROBES 1", None, &[16.5_f32, 16.5, 16.5]);
    cli3.send_ok("START");
    let s3 = cli3.send_ok("STEP 0 1 0");
    let dp3 = (parse_probe_line(&s3, 0)[0] - 1.0) / 3.0;
    cli3.quit();
    let dp3_exact = 2.0 * sigma3 / r3 as f64;
    assert!(
        (dp3 - dp3_exact).abs() < 0.03 * dp3_exact,
        "3D Laplace start: initial dp {dp3:.4e} vs 2 sigma/R {dp3_exact:.4e}"
    );
}

#[test]
fn lbm_curved_wall_ibb_subgrid_couette_and_cylinder_drag() {
    if !common::gate_device("lbm_curved_wall_ibb_subgrid_couette_and_cylinder_drag", discover_devices().len()) {
        return;
    }

    // Part A: Sub-grid planar wall location accuracy in D2Q9 Couette flow.
    // Cell y=1 has center 1.5 (solid) and cell y=2 has center 2.5 (fluid) for both y_w = 1.75 (q = 0.75)
    // and y_w = 2.20 (q = 0.30). IBB 1 must extrapolate u_x = 0 to the exact sub-grid y_w, whereas
    // IBB 0 locks both offsets to the staircase wall midpoint (~2.0).
    let run_couette = |y_w: f32, ibb: bool| -> f64 {
        let mut cli = LbmClient::spawn(&[]);
        cli.send_ok("INIT 8 16 1 0.15 0 0 0 0 0 0 fp=FP32 les=0");
        if ibb {
            cli.send_ok("IBB 1");
        } else {
            cli.send_ok("IBB 0");
        }
        cli.send_ok("BOUNDARY x0 periodic 0 0 0 1 1");
        cli.send_ok("BOUNDARY x1 periodic 0 0 0 1 1");
        cli.send_ok("BOUNDARY y0 wall 0 0 0 1 1");
        cli.send_ok("BOUNDARY y1 wall 0.02 0 0 1 1");
        let slab = [-1.0_f32, -1.0, 9.0, -1.0, 9.0, y_w, -1.0, y_w];
        let b_obj = cli.send_with_f32_payload("OBJECT 1 poly 0", Some("POLY 4"), &slab);
        assert!(!b_obj.is_err, "OBJECT failed: {}", b_obj.first_line());
        cli.send_ok("POSE 1 0 0 0.5 1 0 0 0 0 0 0 0 0 0");
        cli.send_with_f32_payload("PROBES 2", None, &[4.5_f32, 5.5, 0.5, 4.5, 11.5, 0.5]);
        cli.send_ok("START");
        let rep = cli.send_ok("STEP 4000 1 0");
        let u1 = parse_probe_line(&rep, 0)[1];
        let u2 = parse_probe_line(&rep, 1)[1];
        cli.quit();
        5.5 - u1 * (11.5 - 5.5) / (u2 - u1)
    };

    let y0_175_ibb = run_couette(1.75, true);
    let y0_220_ibb = run_couette(2.20, true);
    let y0_175_stair = run_couette(1.75, false);
    let y0_220_stair = run_couette(2.20, false);

    assert!(
        (y0_175_ibb - 1.75).abs() < 0.05,
        "IBB 1 wall intercept for y_w=1.75: got {y0_175_ibb:.4} (staircase {y0_175_stair:.4})"
    );
    assert!(
        (y0_220_ibb - 2.20).abs() < 0.05,
        "IBB 1 wall intercept for y_w=2.20: got {y0_220_ibb:.4} (staircase {y0_220_stair:.4})"
    );
    assert!(
        ((y0_220_ibb - y0_175_ibb) - 0.45).abs() < 0.05,
        "IBB 1 wall shift: got {:.4} vs expected 0.45 (staircase shift {:.4})",
        y0_220_ibb - y0_175_ibb,
        y0_220_stair - y0_175_stair
    );

    // Part B: Force-consistent reflected momentum exchange on a curved cylinder (Re = U D / nu = 0.04 * 12 / 0.03 = 16,
    // blockage D / H = 12 / 48). Reference: the same physical flow on a mesh refined by 2 (acoustic scaling: the Mach
    // number, i.e. U = 0.04, and Re stay fixed, so nu = 0.06, D = 24, H = 96, twice the steps). The drag coefficient
    // Cd = 2 F_x / (rho U^2 D) is resolution independent to leading order, so the claim to check is that IBB at the
    // coarse resolution is closer to the refined result than the staircase wall at the same resolution (the point of
    // the sub-grid wall treatment), not just that the two coarse results are near each other.
    let run_cyl = |scale: usize, ibb: bool| -> f64 {
        let s = scale as f32;
        let mut cli = LbmClient::spawn(&[]);
        cli.send_ok(&format!("INIT {} {} 1 {} 0 0 0 0 0 0 fp=FP32 les=0", 140 * scale, 48 * scale, 0.03 * scale as f64));
        if ibb {
            cli.send_ok("IBB 1");
        } else {
            cli.send_ok("IBB 0");
        }
        cli.send_ok("BOUNDARY x0 farfield 0.04 0 0 1 1");
        cli.send_ok("BOUNDARY x1 farfield 0.04 0 0 1 1");
        cli.send_ok("BOUNDARY y0 wall 0 0 0 1 1");
        cli.send_ok("BOUNDARY y1 wall 0 0 0 1 1");
        cli.send_ok("INITFLOW 0.04 0 0 1");
        let poly = circle_poly(36.0 * s, 24.0 * s, 6.0 * s, 64);
        let b_obj = cli.send_with_f32_payload("OBJECT 1 poly 0", Some(&format!("POLY {}", poly.len() / 2)), &poly);
        assert!(!b_obj.is_err, "OBJECT cylinder failed: {}", b_obj.first_line());
        cli.send_ok("POSE 1 0 0 0.5 1 0 0 0 0 0 0 0 0 0");
        cli.send_ok("START");
        cli.send_ok(&format!("STEP {} 1 0", 1200 * scale));
        let rep = cli.send_ok(&format!("STEP {} 1 0", 200 * scale));
        let f = parse_force_line(&rep, 1);
        cli.quit();
        // drag coefficient, rho = 1, D = 12 * scale cells
        2.0 * f[0] / (0.04 * 0.04 * 12.0 * scale as f64)
    };

    let cd_stair = run_cyl(1, false);
    let cd_ibb = run_cyl(1, true);
    let cd_ref = run_cyl(2, true);
    eprintln!("OMP-MEASURE lbm_curved_wall_ibb_subgrid_couette_and_cylinder_drag cd_stair value={cd_stair:.6e} ref={cd_ref:.6e} dev={:+.4e}", (cd_stair - cd_ref) / cd_ref);
    eprintln!("OMP-MEASURE lbm_curved_wall_ibb_subgrid_couette_and_cylinder_drag cd_ibb value={cd_ibb:.6e} ref={cd_ref:.6e} dev={:+.4e}", (cd_ibb - cd_ref) / cd_ref);
    assert!(cd_stair.is_finite() && cd_stair > 0.0, "staircase cylinder Cd invalid: {cd_stair}");
    assert!(cd_ibb.is_finite() && cd_ibb > 0.0, "IBB cylinder Cd invalid: {cd_ibb}");
    assert!(cd_ref.is_finite() && cd_ref > 0.0, "refined cylinder Cd invalid: {cd_ref}");
    let err_stair = (cd_stair - cd_ref).abs();
    let err_ibb = (cd_ibb - cd_ref).abs();
    assert!(
        err_ibb < err_stair,
        "IBB drag error {:.2}% not below the staircase error {:.2}% (Cd stair {cd_stair:.4}, IBB {cd_ibb:.4}, refined {cd_ref:.4})",
        100.0 * err_ibb / cd_ref,
        100.0 * err_stair / cd_ref
    );
}
