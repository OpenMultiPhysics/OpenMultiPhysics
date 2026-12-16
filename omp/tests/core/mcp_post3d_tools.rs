//! The 3D post-processing and structural post-processing tools through the tool layer: `probe_line`,
//! `field_calculator`, `vortex_cores`, `map_field`, `diff_cases` (all on ASCII `.vtu` files) and `post_structural`
//! (`mac`, `clt_laminate`, `linearize_stress`).
//!
//! The meshes are written by the test (one tetrahedron of the unit simplex, vertices (0,0,0), (1,0,0), (0,1,0), (0,0,1)),
//! with fields whose results are known in closed form:
//! - T = 1 + 2x + 3y + 5z (linear): along a line inside the tetrahedron the samples are linear, the exact line integral is
//!   length x mean of the end values; grad T = (2, 3, 5), |grad T| = sqrt(38). A line that leaves the tetrahedron is cut at
//!   x + y + z = 1.
//! - u = (-w y, w x, 0) with w = 2 (rigid rotation): curl u = (0, 0, 2w) so |curl u| = 4; the velocity gradient has no
//!   strain part, so Q = (|Omega|^2 - |S|^2)/2 = w^2 = 4 and lambda2 = -w^2 = -4.
//! - Linear fields are reproduced exactly by shape-function ("consistent") mapping to a smaller tetrahedron inside the
//!   source; the P1 integral of a field over a tetrahedron is V x (mean of the 4 nodal values), V = 1/6 for the unit
//!   simplex and 0.3^3 / 6 for the target.
//! - The difference of two fields that differ by 0.5 at every node has L_inf = 0.5 and relative L2 = 0.5 / rms(T nodes)
//!   with rms^2 = (1 + 9 + 16 + 36) / 4 (nodal values 1, 3, 4, 6).
//! - Modal assurance criterion MAC(a, b) = (a.b)^2 / (|a|^2 |b|^2): 1 for parallel modes, 0 for orthogonal ones, 1/2 at 45 degrees.
//! - A linear stress through the thickness splits into the membrane part (mean) and the bending part (half the end-to-end
//!   difference), as in the stress classification of pressure vessel analysis.
//! - Classical laminate theory: a symmetric layup has B = 0, a cross-ply [0/90]s layup has A11 = A22 and A66 = G12 h;
//!   the mid-plane strain follows from A eps = N.
//!
//! The tools are the interface for agents: bad arguments must name the missing field or the valid choices.

use omp::mcp::tools::{Local, call_tool};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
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

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
}

type Pt = [f64; 3];

/// A point array: name, number of components, value at a node.
struct Arr<'a> {
    name: &'a str,
    nc: usize,
    f: &'a dyn Fn(Pt) -> Vec<f64>,
}

/// Writes an ASCII VTU of tetrahedra.
fn write_vtu(path: &Path, pts: &[Pt], tets: &[[usize; 4]], arrays: &[Arr]) {
    let mut s = String::from(
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n<UnstructuredGrid>\n",
    );
    s += &format!("<Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">\n<PointData>\n", pts.len(), tets.len());
    for Arr { name, nc, f } in arrays {
        s += &format!("<DataArray type=\"Float64\" Name=\"{name}\" NumberOfComponents=\"{nc}\" format=\"ascii\">\n");
        for p in pts {
            s += &f(*p).iter().map(|v| format!("{v:?}")).collect::<Vec<_>>().join(" ");
            s += "\n";
        }
        s += "</DataArray>\n";
    }
    s += "</PointData>\n<Points>\n<DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for p in pts {
        s += &format!("{:?} {:?} {:?}\n", p[0], p[1], p[2]);
    }
    s += "</DataArray>\n</Points>\n<Cells>\n<DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n";
    s += &tets.iter().flatten().map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
    s += "\n</DataArray>\n<DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n";
    s += &(1..=tets.len()).map(|i| (4 * i).to_string()).collect::<Vec<_>>().join(" ");
    s += "\n</DataArray>\n<DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n";
    s += &tets.iter().map(|_| "10").collect::<Vec<_>>().join(" ");
    s += "\n</DataArray>\n</Cells>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n";
    std::fs::write(path, s).unwrap();
}

const SIMPLEX: [Pt; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
const W: f64 = 2.0;

fn t_field(p: Pt) -> f64 {
    1.0 + 2.0 * p[0] + 3.0 * p[1] + 5.0 * p[2]
}

struct Files {
    dir: PathBuf,
    src: String,
    shifted: String,
    inner: String,
}

fn files(tag: &str) -> Files {
    let dir = std::env::temp_dir().join(format!("omp_mcp_post3d_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let t = |p: Pt| vec![t_field(p)];
    let t_shift = |p: Pt| vec![t_field(p) + 0.5];
    let u = |p: Pt| vec![-W * p[1], W * p[0], 0.0];
    let zero = |_p: Pt| vec![0.0];
    let tet = [[0usize, 1, 2, 3]];
    write_vtu(
        &dir.join("src.vtu"),
        &SIMPLEX,
        &tet,
        &[Arr { name: "T", nc: 1, f: &t }, Arr { name: "u", nc: 3, f: &u }],
    );
    write_vtu(&dir.join("shifted.vtu"), &SIMPLEX, &tet, &[Arr { name: "T", nc: 1, f: &t_shift }]);
    let inner: Vec<Pt> = SIMPLEX.iter().map(|p| [0.1 + 0.3 * p[0], 0.1 + 0.3 * p[1], 0.1 + 0.3 * p[2]]).collect();
    write_vtu(&dir.join("inner.vtu"), &inner, &tet, &[Arr { name: "T", nc: 1, f: &zero }]);
    let s = |n: &str| dir.join(n).display().to_string();
    Files { src: s("src.vtu"), shifted: s("shifted.vtu"), inner: s("inner.vtu"), dir }
}

#[test]
fn probe_line_gives_samples_and_the_exact_integral() {
    let f = files("probe");
    let l = Local::new();
    // a line inside the tetrahedron from the origin to (a, a, a): T goes from 1 to 1 + 10 a
    let a = 0.25;
    let len = a * 3f64.sqrt();
    let r =
        json_of(&l, "probe_line", json!({"path": f.src, "field": "T", "start": [0, 0, 0], "end": [a, a, a], "n": 5}));
    assert!(close(r["length_inside"].as_f64().unwrap(), len, 1e-9), "{r}");
    let end = 1.0 + 10.0 * a;
    assert!(close(r["exact_integral"].as_f64().unwrap(), len * (1.0 + end) / 2.0, 1e-9), "{r}");
    assert!(close(r["trapezoid_integral"].as_f64().unwrap(), len * (1.0 + end) / 2.0, 1e-9));
    let s = r["samples"].as_array().unwrap();
    assert_eq!(s.len(), 5);
    for (k, p) in s.iter().enumerate() {
        let frac = k as f64 / 4.0;
        assert!(close(p[0].as_f64().unwrap(), frac * len, 1e-9) || frac == 0.0);
        assert!(close(p[1].as_f64().unwrap(), 1.0 + 10.0 * a * frac, 1e-9), "sample {k}: {p}");
    }
    assert!(close(r["min"].as_f64().unwrap(), 1.0, 1e-9) && close(r["max"].as_f64().unwrap(), end, 1e-9), "{r}");

    // a line that leaves the tetrahedron is cut where x + y + z = 1, at 1/3 of the way to (1, 1, 1):
    // integral of (1 + 10 s) |d| ds over [0, 1/3] = sqrt(3) (1/3 + 5/9)
    let r = json_of(&l, "probe_line", json!({"path": f.src, "field": "T", "start": [0, 0, 0], "end": [1, 1, 1]}));
    assert!(close(r["length_inside"].as_f64().unwrap(), 3f64.sqrt() / 3.0, 1e-9), "{r}");
    assert!(close(r["exact_integral"].as_f64().unwrap(), 3f64.sqrt() * (1.0 / 3.0 + 5.0 / 9.0), 1e-9), "{r}");
    // a component of a vector field: u.y = w x
    let r = json_of(
        &l,
        "probe_line",
        json!({"path": f.src, "field": "u.y", "start": [0, 0, 0], "end": [0.5, 0, 0], "n": 3}),
    );
    assert!(close(r["max"].as_f64().unwrap(), W * 0.5, 1e-9), "{r}");

    // bad arguments name the problem
    let e = call(&l, "probe_line", json!({"path": f.src, "field": "nope", "start": [0, 0, 0], "end": [1, 0, 0]}))
        .unwrap_err();
    assert!(e.contains("no field 'nope'") && e.contains("point data: T, u"), "{e}");
    let e =
        call(&l, "probe_line", json!({"path": f.src, "field": "T", "start": [0, 0], "end": [1, 0, 0]})).unwrap_err();
    assert!(e.contains("'start' must have 3 numbers"), "{e}");
    let e = call(&l, "probe_line", json!({"path": f.dir.join("missing.vtu").display().to_string(), "field": "T", "start": [0, 0, 0], "end": [1, 0, 0]})).unwrap_err();
    assert!(e.contains("missing.vtu") && e.contains("No such file"), "{e}");
    let e = call(&l, "probe_line", json!({"field": "T", "start": [0, 0, 0], "end": [1, 0, 0]})).unwrap_err();
    assert!(e.contains("missing required argument 'path'"), "{e}");
    let _ = std::fs::remove_dir_all(&f.dir);
}

#[test]
fn field_calculator_and_vortex_cores_match_closed_forms() {
    let f = files("calc");
    let l = Local::new();
    let v = 1.0 / 6.0;
    let r = json_of(&l, "field_calculator", json!({"path": f.src, "expression": "mag(grad(T))", "name": "g"}));
    let (mean, count) = (r["stats"]["mean"].as_f64().unwrap(), r["stats"]["count"].as_u64().unwrap());
    assert_eq!(count, 4);
    assert!(close(mean, 38f64.sqrt(), 1e-9), "|grad T| = {mean}");
    assert!(
        close(r["stats"]["min"].as_f64().unwrap(), r["stats"]["max"].as_f64().unwrap(), 1e-9),
        "uniform gradient: {r}"
    );
    assert!(close(r["stats"]["integral"].as_f64().unwrap(), 38f64.sqrt() * v, 1e-9), "{r}");
    let r = json_of(&l, "field_calculator", json!({"path": f.src, "expression": "mag(curl(u))"}));
    assert!(close(r["stats"]["mean"].as_f64().unwrap(), 2.0 * W, 1e-9), "|curl u| = 2 w: {r}");
    // the result can be written next to the input fields
    let out = f.dir.join("calc_out.vtu");
    let r = json_of(
        &l,
        "field_calculator",
        json!({"path": f.src, "expression": "T * 2 + 1", "name": "t2", "output": out.display().to_string()}),
    );
    assert!(close(r["stats"]["max"].as_f64().unwrap(), 2.0 * 6.0 + 1.0, 1e-9), "{r}");
    let text = std::fs::read_to_string(&out).unwrap();
    assert!(text.contains("Name=\"t2\"") && text.contains("Name=\"T\""), "output lacks the result or the input field");
    let e = call(&l, "field_calculator", json!({"path": f.src, "expression": "foo(T)"})).unwrap_err();
    assert!(e.contains("unknown function 'foo'"), "{e}");

    // rigid rotation: Q = w^2, lambda2 = -w^2, vorticity 2 w, everything is a core
    let r = json_of(&l, "vortex_cores", json!({"path": f.src}));
    assert!(
        close(r["q_max"].as_f64().unwrap(), W * W, 1e-9) && close(r["q_min"].as_f64().unwrap(), W * W, 1e-9),
        "{r}"
    );
    assert!(close(r["lambda2_max"].as_f64().unwrap(), -W * W, 1e-9), "{r}");
    assert!(close(r["vorticity_max"].as_f64().unwrap(), 2.0 * W, 1e-9), "{r}");
    assert!(
        close(r["total_volume"].as_f64().unwrap(), v, 1e-9)
            && close(r["core_volume_fraction"].as_f64().unwrap(), 1.0, 1e-9),
        "{r}"
    );
    // a threshold above Q removes the core
    let r = json_of(&l, "vortex_cores", json!({"path": f.src, "q_threshold": 10.0}));
    assert_eq!(r["core_points"].as_u64(), Some(0), "{r}");
    // a file without a velocity array says which arrays it has
    let e = call(&l, "vortex_cores", json!({"path": f.shifted})).unwrap_err();
    assert!(e.contains("no field") && e.contains("point data: T"), "{e}");
    let e = call(&l, "vortex_cores", json!({})).unwrap_err();
    assert!(e.contains("'path' is required"), "{e}");
    let _ = std::fs::remove_dir_all(&f.dir);
}

#[test]
fn map_field_and_diff_cases_conserve_and_difference() {
    let f = files("map");
    let l = Local::new();
    // consistent mapping of a linear field onto a smaller tetrahedron is exact at its nodes
    let out = f.dir.join("mapped.vtu");
    let r = json_of(
        &l,
        "map_field",
        json!({"source": f.src, "target": f.inner, "field": "T", "method": "consistent", "output": out.display().to_string()}),
    );
    let m = &r["fields"][0];
    let nodal: Vec<f64> =
        SIMPLEX.iter().map(|p| t_field([0.1 + 0.3 * p[0], 0.1 + 0.3 * p[1], 0.1 + 0.3 * p[2]])).collect();
    assert!(close(m["min"].as_f64().unwrap(), nodal.iter().cloned().fold(f64::INFINITY, f64::min), 1e-9), "{m}");
    assert!(close(m["max"].as_f64().unwrap(), nodal.iter().cloned().fold(f64::NEG_INFINITY, f64::max), 1e-9), "{m}");
    assert!(close(m["integral_src"].as_f64().unwrap(), (1.0 + 3.0 + 4.0 + 6.0) / 4.0 / 6.0, 1e-9), "{m}");
    let v_t = 0.3f64.powi(3) / 6.0;
    assert!(close(m["integral_dst"].as_f64().unwrap(), v_t * nodal.iter().sum::<f64>() / 4.0, 1e-9), "{m}");
    assert_eq!(m["target_nodes_outside_source"], 0);
    // the written file holds the mapped values: probe it along an edge of the inner tetrahedron
    let p = json_of(
        &l,
        "probe_line",
        json!({"path": out.display().to_string(), "field": "T", "start": [0.1, 0.1, 0.1], "end": [0.4, 0.1, 0.1], "n": 2}),
    );
    assert!(
        close(p["samples"][0][1].as_f64().unwrap(), t_field([0.1, 0.1, 0.1]), 1e-9)
            && close(p["samples"][1][1].as_f64().unwrap(), t_field([0.4, 0.1, 0.1]), 1e-9),
        "{p}"
    );

    // a conservative mapping between identical meshes keeps the integral to round-off
    let r = json_of(
        &l,
        "map_field",
        json!({"source": f.src, "target": f.shifted, "field": "T", "method": "conservative_l2"}),
    );
    let m = &r["fields"][0];
    assert!(close(m["integral_src"].as_f64().unwrap(), m["integral_dst"].as_f64().unwrap(), 1e-9), "{m}");
    assert!(m["rel_conservation_error"].as_f64().unwrap() < 1e-9, "{m}");
    let e = call(&l, "map_field", json!({"source": f.src, "target": f.inner, "method": "teleport"})).unwrap_err();
    assert!(
        e.contains("unknown method 'teleport'") && e.contains("conservative_l2") && e.contains("consistent"),
        "{e}"
    );

    // difference of two fields: A - B = -0.5 at every node
    let d = json_of(&l, "diff_cases", json!({"a": f.src, "b": f.shifted, "field": "T"}));
    let fd = &d["fields"][0];
    assert_eq!(d["same_mesh"], true);
    assert!(close(fd["linf"].as_f64().unwrap(), 0.5, 1e-9) && close(fd["l1"].as_f64().unwrap(), 0.5, 1e-9), "{fd}");
    assert!(close(fd["max_value"].as_f64().unwrap(), -0.5, 1e-9), "A - B is negative: {fd}");
    assert!(close(fd["rel_l2"].as_f64().unwrap(), 0.5 / ((1.0 + 9.0 + 16.0 + 36.0) / 4.0f64).sqrt(), 1e-9), "{fd}");
    let same = json_of(&l, "diff_cases", json!({"a": f.src, "b": f.src, "field": "T"}));
    assert_eq!(same["fields"][0]["linf"].as_f64(), Some(0.0));
    let e = call(&l, "diff_cases", json!({"a": f.src, "b": f.shifted, "field": "nope"})).unwrap_err();
    assert!(e.contains("no field 'nope'") && e.contains("point data: T, u"), "{e}");
    let e = call(&l, "diff_cases", json!({"a": f.src})).unwrap_err();
    assert!(e.contains("missing required argument 'b'"), "{e}");
    let _ = std::fs::remove_dir_all(&f.dir);
}

#[test]
fn structural_post_processing_matches_the_closed_forms() {
    let l = Local::new();
    // MAC: parallel 1, orthogonal 0, 45 degrees 1/2, and invariant to the scale of a mode
    let r = json_of(
        &l,
        "post_structural",
        json!({"action": "mac", "modes_a": [[1, 0, 0], [0, 1, 0]], "modes_b": [[1, 0, 0], [0, 0, 1], [1, 1, 0]]}),
    );
    let mac = &r["mac"];
    let want = [[1.0, 0.0, 0.5], [0.0, 0.0, 0.5]];
    for i in 0..2 {
        for j in 0..3 {
            assert!(
                (mac[i][j].as_f64().unwrap() - want[i][j]).abs() < 1e-12,
                "MAC[{i}][{j}] = {} (want {})",
                mac[i][j],
                want[i][j]
            );
        }
    }
    let r = json_of(&l, "post_structural", json!({"action": "mac", "modes_a": [[1, 2, 3]], "modes_b": [[2, 4, 6]]}));
    assert!((r["mac"][0][0].as_f64().unwrap() - 1.0).abs() < 1e-12);

    // linear stress through 10 mm: 50 MPa at one face, 150 MPa at the other
    let r = json_of(
        &l,
        "post_structural",
        json!({"action": "linearize_stress", "p_start": [0, 0, 0], "p_end": [0, 0, 0.01], "stress_exprs": {"sxx": "100e6 + 50e6*(z-0.005)/0.005"}, "n_samples": 51}),
    );
    assert!(close(r["membrane"]["von_mises"].as_f64().unwrap(), 100e6, 1e-6), "{}", r["membrane"]);
    assert!(close(r["bending"]["von_mises"].as_f64().unwrap(), 50e6, 1e-6), "{}", r["bending"]);
    assert!(
        close(r["total_start"]["von_mises"].as_f64().unwrap(), 50e6, 1e-6)
            && close(r["total_end"]["von_mises"].as_f64().unwrap(), 150e6, 1e-6)
    );
    assert!(close(r["thickness_m"].as_f64().unwrap(), 0.01, 1e-12));
    assert!(
        r["peak_start"]["von_mises"].as_f64().unwrap().abs() < 1e-3 * 100e6,
        "a linear distribution has no peak part"
    );

    // laminate [0/90]s of a carbon / epoxy preset, 4 plies of 0.125 mm, loaded by Nx = 1 kN/m
    let r = json_of(
        &l,
        "post_structural",
        json!({"action": "clt_laminate", "stackup": "[0/90]s", "material": "carbon_epoxy", "ply_thickness": 0.000125, "n_force": [1000, 0, 0]}),
    );
    assert_eq!(r["ply_count"], 4);
    let h = r["total_thickness_m"].as_f64().unwrap();
    assert!(close(h, 4.0 * 0.000125, 1e-12));
    let a = |i: usize, j: usize| r["A"][i][j].as_f64().unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                r["B"][i][j].as_f64().unwrap().abs() < 1e-9 * a(0, 0),
                "a symmetric layup has no coupling: B[{i}][{j}] = {}",
                r["B"][i][j]
            );
        }
    }
    assert!(close(a(0, 0), a(1, 1), 1e-9), "cross-ply: A11 = A22");
    assert!(close(a(2, 2), r["effective_moduli"]["Gxy_pa"].as_f64().unwrap() * h, 1e-9), "A66 = G12 h");
    let det = a(0, 0) * a(1, 1) - a(0, 1) * a(0, 1);
    let eps = &r["midplane_strain"];
    assert!(
        close(eps[0].as_f64().unwrap(), 1000.0 * a(1, 1) / det, 1e-6),
        "eps_x {} vs {}",
        eps[0],
        1000.0 * a(1, 1) / det
    );
    assert!(
        close(eps[1].as_f64().unwrap(), -1000.0 * a(0, 1) / det, 1e-6),
        "eps_y {} vs {}",
        eps[1],
        -1000.0 * a(0, 1) / det
    );
    assert!(r["first_ply_failure"]["load_factor"].as_f64().unwrap() > 1.0, "{}", r["first_ply_failure"]);

    // bad arguments
    let e = call(&l, "post_structural", json!({"action": "nope"})).unwrap_err();
    assert!(
        e.contains("unknown post_structural action 'nope'") && e.contains("clt_laminate") && e.contains("mesh_expr"),
        "{e}"
    );
    let e = call(&l, "post_structural", json!({"action": "mac"})).unwrap_err();
    assert!(e.contains("mac requires 'modes_a'"), "{e}");
    let e = call(&l, "post_structural", json!({"action": "combine_cases", "cases": [{"case": 0, "factor": 1}]}))
        .unwrap_err();
    assert!(e.contains("no simulation results") && e.contains("run_study"), "{e}");
    let e = call(&l, "post_structural", json!({})).unwrap_err();
    assert!(e.contains("missing required argument 'action'"), "{e}");
}
