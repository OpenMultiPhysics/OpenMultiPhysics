//! Standalone C99 export: the reduced operators as `static const double` arrays and allocation-free
//! step / output functions in one self-contained header (no library, no `malloc`, `<math.h>` not
//! needed). Embedded targets and HIL rigs include it in one translation unit.
//!
//! Generated API (prefix `p`, `R` states, `M` inputs, `P` outputs):
//! ```c
//! void p_init(double x[P_NX]);                                   /* x = x0 */
//! void p_rhs(const double x[P_NX], const double u[P_NU], double f[P_NX]);
//! void p_step(double x[P_NX], const double u[P_NU], double dt);  /* RK4 substeps or discrete map */
//! void p_output(const double x[P_NX], const double u[P_NU], double y[P_NY]);
//! ```
//! plus, with [`pod_decoder_c99`], `p_decode(const double a[R], double field[N])` for a POD basis.

use super::opinf::{ReducedSystem, TimeMode};
use super::pod::Pod;
use std::fmt::Write;

/// Identifier made of letters, digits and `_` (not starting with a digit).
pub fn c_identifier(s: &str) -> String {
    let mut out: String =
        s.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
    if out.is_empty() || out.starts_with(|c: char| c.is_ascii_digit()) {
        out.insert_str(0, "rom_");
    }
    out
}

/// Self-contained C99 header implementing a [`super::pino::PinoModel`] forward pass.
pub fn pino_c99(model: &super::pino::PinoModel, prefix: &str) -> String {
    model.export_c99(prefix)
}

fn num(v: f64) -> String {
    if v.is_finite() {
        // shortest round-trip representation, always with an exponent (a valid C double literal)
        format!("{v:e}")
    } else {
        "0.0".into()
    }
}

fn write_array(out: &mut String, name: &str, dims: &[usize], data: &[f64]) {
    let dim_txt: String = dims.iter().map(|d| format!("[{}]", d.max(&1))).collect();
    let _ = write!(out, "static const double {name}{dim_txt} = {{");
    if data.is_empty() {
        out.push_str("0.0");
    }
    for (k, v) in data.iter().enumerate() {
        if k % 6 == 0 {
            out.push_str("\n    ");
        }
        out.push_str(&num(*v));
        if k + 1 < data.len() {
            out.push_str(", ");
        }
    }
    out.push_str("\n};\n");
}

/// C99 header implementing `sys` with function and macro prefix `prefix`.
pub fn reduced_system_c99(sys: &ReducedSystem, prefix: &str) -> String {
    let p = c_identifier(prefix);
    let up = p.to_ascii_uppercase();
    let (r, m, ny) = (sys.r, sys.m, sys.outputs.c.rows);
    let nq = sys.h.cols;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "/* {p}.h: reduced-order model \"{}\" exported by OpenMultiPhysics {}.",
        sys.name.replace("*/", "* /"),
        crate::VERSION
    );
    let _ = writeln!(
        s,
        " * {r} states, {m} inputs, {ny} outputs, {}.",
        match sys.mode {
            TimeMode::Continuous { .. } =>
                "continuous time dx/dt = c + A x + H (x (x) x) + B u, RK4 integration".to_string(),
            TimeMode::Discrete { dt } =>
                format!("discrete time x[k+1] = c + A x[k] + H (x[k] (x) x[k]) + B u[k], sample time {dt:e} s"),
        }
    );
    let _ = writeln!(s, " * The quadratic term uses the unique products x_i x_j, i <= j, row-major over i.");
    for (k, n) in sys.input_names.iter().enumerate() {
        let _ = writeln!(
            s,
            " * input  u[{k}]: {} [{}]",
            n.replace("*/", "* /"),
            sys.input_units.get(k).map(|u| u.as_str()).unwrap_or("")
        );
    }
    for (k, n) in sys.outputs.names.iter().enumerate() {
        let _ = writeln!(
            s,
            " * output y[{k}]: {} [{}]",
            n.replace("*/", "* /"),
            sys.outputs.units.get(k).map(|u| u.as_str()).unwrap_or("")
        );
    }
    let _ = writeln!(s, " * C99, self-contained: include in one translation unit. */");
    let _ = writeln!(s, "#ifndef {up}_H\n#define {up}_H\n");
    let _ = writeln!(s, "#define {up}_NX {r}\n#define {up}_NU {m}\n#define {up}_NY {ny}\n#define {up}_NQ {nq}");
    match sys.mode {
        TimeMode::Continuous { max_step } => {
            let _ = writeln!(s, "#define {up}_DISCRETE 0\n#define {up}_MAX_STEP {}", num(max_step));
        }
        TimeMode::Discrete { dt } => {
            let _ = writeln!(s, "#define {up}_DISCRETE 1\n#define {up}_DT {}", num(dt));
        }
    }
    s.push('\n');
    write_array(&mut s, &format!("{up}_X0"), &[r], &sys.x0);
    write_array(&mut s, &format!("{up}_C"), &[r], &sys.c);
    write_array(&mut s, &format!("{up}_A"), &[r, r], &sys.a.data);
    if nq > 0 {
        write_array(&mut s, &format!("{up}_H"), &[r, nq], &sys.h.data);
    }
    if m > 0 {
        write_array(&mut s, &format!("{up}_B"), &[r, m], &sys.b.data);
    }
    write_array(&mut s, &format!("{up}_Y0"), &[ny], &sys.outputs.offset);
    write_array(&mut s, &format!("{up}_CY"), &[ny, r], &sys.outputs.c.data);
    let has_d = sys.outputs.d.rows == ny && sys.outputs.d.cols > 0 && m > 0;
    if has_d {
        write_array(&mut s, &format!("{up}_DY"), &[ny, m], &sys.outputs.d.data);
    }
    // init
    let _ = writeln!(
        s,
        "\nstatic void {p}_init(double x[{up}_NX]) {{\n    int i;\n    for (i = 0; i < {up}_NX; ++i) x[i] = {up}_X0[i];\n}}"
    );
    // rhs
    let _ = writeln!(s, "\nstatic void {p}_rhs(const double x[{up}_NX], const double u[], double f[{up}_NX]) {{");
    let _ = writeln!(s, "    int i, j;");
    if nq > 0 {
        let _ = writeln!(
            s,
            "    int a, b, q;\n    double xx[{up}_NQ];\n    q = 0;\n    for (a = 0; a < {up}_NX; ++a)\n        for (b = a; b < {up}_NX; ++b) xx[q++] = x[a] * x[b];"
        );
    }
    if m == 0 {
        let _ = writeln!(s, "    (void)u;");
    }
    let _ = writeln!(
        s,
        "    for (i = 0; i < {up}_NX; ++i) {{\n        double acc = {up}_C[i];\n        for (j = 0; j < {up}_NX; ++j) acc += {up}_A[i][j] * x[j];"
    );
    if nq > 0 {
        let _ = writeln!(s, "        for (j = 0; j < {up}_NQ; ++j) acc += {up}_H[i][j] * xx[j];");
    }
    if m > 0 {
        let _ = writeln!(s, "        for (j = 0; j < {up}_NU; ++j) acc += {up}_B[i][j] * u[j];");
    }
    let _ = writeln!(s, "        f[i] = acc;\n    }}\n}}");
    // step
    let _ = writeln!(
        s,
        "\n/* advances x over dt [s] with u held */\nstatic void {p}_step(double x[{up}_NX], const double u[], double dt) {{"
    );
    match sys.mode {
        TimeMode::Discrete { .. } => {
            let _ = writeln!(
                s,
                "    double xn[{up}_NX];\n    int i, k, n;\n    n = (int)(dt / {up}_DT + 0.5);\n    if (n < 1) n = 1;\n    for (k = 0; k < n; ++k) {{\n        {p}_rhs(x, u, xn);\n        for (i = 0; i < {up}_NX; ++i) x[i] = xn[i];\n    }}\n}}"
            );
        }
        TimeMode::Continuous { .. } => {
            let _ = writeln!(
                s,
                "    double k1[{up}_NX], k2[{up}_NX], k3[{up}_NX], k4[{up}_NX], xt[{up}_NX];\n    double h;\n    int i, k, n;\n    if (!(dt > 0.0)) return;\n    n = 1;\n    if ({up}_MAX_STEP > 0.0) {{\n        n = (int)(dt / {up}_MAX_STEP);\n        if ((double)n * {up}_MAX_STEP < dt) ++n;\n        if (n < 1) n = 1;\n    }}\n    h = dt / (double)n;"
            );
            let _ = writeln!(
                s,
                "    for (k = 0; k < n; ++k) {{\n        {p}_rhs(x, u, k1);\n        for (i = 0; i < {up}_NX; ++i) xt[i] = x[i] + 0.5 * h * k1[i];\n        {p}_rhs(xt, u, k2);\n        for (i = 0; i < {up}_NX; ++i) xt[i] = x[i] + 0.5 * h * k2[i];\n        {p}_rhs(xt, u, k3);\n        for (i = 0; i < {up}_NX; ++i) xt[i] = x[i] + h * k3[i];\n        {p}_rhs(xt, u, k4);\n        for (i = 0; i < {up}_NX; ++i) x[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);\n    }}\n}}"
            );
        }
    }
    // output
    let _ = writeln!(
        s,
        "\nstatic void {p}_output(const double x[{up}_NX], const double u[], double y[]) {{\n    int i, j;"
    );
    if !has_d {
        let _ = writeln!(s, "    (void)u;");
    }
    let _ = writeln!(
        s,
        "    for (i = 0; i < {up}_NY; ++i) {{\n        double acc = {up}_Y0[i];\n        for (j = 0; j < {up}_NX; ++j) acc += {up}_CY[i][j] * x[j];"
    );
    if has_d {
        let _ = writeln!(s, "        for (j = 0; j < {up}_NU; ++j) acc += {up}_DY[i][j] * u[j];");
    }
    let _ = writeln!(s, "        y[i] = acc;\n    }}\n}}");
    let _ = writeln!(s, "\n#endif /* {up}_H */");
    s
}

/// C99 header with a POD decoder `field = mean + Φ a` (`{prefix}_decode`).
pub fn pod_decoder_c99(pod: &Pod, prefix: &str, field_name: &str) -> String {
    let p = c_identifier(prefix);
    let up = p.to_ascii_uppercase();
    let (n, r) = (pod.n_dof, pod.rank);
    let mut s = String::new();
    let _ = writeln!(
        s,
        "/* {p}.h: POD decoder of field \"{}\" ({n} values, {r} modes) exported by OpenMultiPhysics {}.\n * C99, self-contained. */",
        field_name.replace("*/", "* /"),
        crate::VERSION
    );
    let _ = writeln!(s, "#ifndef {up}_H\n#define {up}_H\n\n#define {up}_N {n}\n#define {up}_R {r}\n");
    write_array(&mut s, &format!("{up}_MEAN"), &[n], &pod.mean);
    write_array(&mut s, &format!("{up}_PHI"), &[n, r], &pod.basis);
    let _ = writeln!(
        s,
        "\nstatic void {p}_decode(const double a[{up}_R], double field[{up}_N]) {{\n    int i, k;\n    for (i = 0; i < {up}_N; ++i) {{\n        double acc = {up}_MEAN[i];\n        for (k = 0; k < {up}_R; ++k) acc += {up}_PHI[i][k] * a[k];\n        field[i] = acc;\n    }}\n}}\n\n#endif /* {up}_H */"
    );
    s
}
