# Your First Component in OpenMultiPhysics

[← Contributing](../CONTRIBUTING.md) · [Architecture Map](../ARCHITECTURE.md) · [User Manual](../omp/README.md) · [Bibliography](../BIBLIOGRAPHY.md)

This worked tutorial walks through adding a complete, clean-room physics component to OpenMultiPhysics from scratch: defining its typed parameter schema and validation rules, registering it through `DomainDescriptor`, wiring its runtime into assembly and co-simulation, adding an icon and MCP channel metadata, building an example model, writing a closed-form validation test, and verifying everything with `scripts/dev.py`, `omp-cli`, and `cargo test`.

> **Before writing Rust:** if you only need a parameter sweep, a reusable multi-component block, a custom control law, or an external co-simulated plant, check [Extending OpenMultiPhysics without a fork](../CONTRIBUTING.md#extending-openmultiphysics-without-a-fork) first — `CaseParam`, `.ompsub.json` subassemblies, sandboxed WebAssembly `usercode`, and FMI 2.0/3.0 FMUs require zero changes to `omp-core`.

---

## What we are building

As a small, self-contained example, we will build a **Cubic Spring-Damper** (`cubic_damper`) connecting two 3D rigid bodies (or one body and ground) along an axial line of action — a Duffing-type nonlinear spring with viscous damping (Kovacic & Brennan, 2011, *The Duffing Equation: Nonlinear Oscillators and Their Behaviour*, Wiley).

Let $\mathbf{p}_A, \mathbf{p}_B \in \mathbb{R}^3$ be the world attachment points on bodies $A$ and $B$, $L = \|\mathbf{p}_B - \mathbf{p}_A\|$ [m] the current separation, $\hat{\mathbf{u}} = (\mathbf{p}_B - \mathbf{p}_A) / L$ the unit vector from $A$ to $B$, $\delta = L - L_0$ [m] the axial extension relative to rest length $L_0$, and $\dot{\delta} = \hat{\mathbf{u}} \cdot (\mathbf{v}_B - \mathbf{v}_A)$ [m/s] the extension rate. The scalar restoring tension is:

$$F = k_1 \delta + k_3 \delta^3 + c \dot{\delta} \quad [\mathrm{N}],$$

applied as equal-and-opposite world forces $+\mathbf{F}_A = +F\hat{\mathbf{u}}$ at $\mathbf{p}_A$ on body $A$ and $\mathbf{F}_B = -F\hat{\mathbf{u}}$ at $\mathbf{p}_B$ on body $B$ so linear and angular momentum are conserved identically ($\mathbf{F}_A + \mathbf{F}_B = \mathbf{0}$ and $\mathbf{p}_A \times \mathbf{F}_A + \mathbf{p}_B \times \mathbf{F}_B = \mathbf{0}$).

**Closed-form verification targets** for a mass $m$ hanging vertically under gravity $g$ (with $L_0 = 0$):

1. **Static equilibrium:** $k_1 \delta_{\text{eq}} + k_3 \delta_{\text{eq}}^3 = m g$ (exact unique real root for $k_1 > 0, k_3 \ge 0$).
2. **Mechanical energy conservation** when $c = 0$:
   $$E(t) = \tfrac{1}{2} m v^2 + \tfrac{1}{2} k_1 \delta^2 + \tfrac{1}{4} k_3 \delta^4 - m g \delta = \text{const}.$$
3. **Small-amplitude natural period** ($k_3 = 0, c = 0$): $T_0 = 2\pi\sqrt{m/k_1}$.

This mirrors the pure-Rust domain architecture already used by `omp-core/src/tendon/mod.rs` and `omp-core/src/hydroelastic/mod.rs`.

---

## Step 1: Plan the domain folder layout

You can print a domain-tailored reminder checklist at any time with:

```bash
python3 scripts/dev.py new component cubic_damper --domain mechanics
```

Keep each physics domain self-contained inside its own module directory under `omp-core/src/<domain>/`:

```text
omp-core/src/<domain>/
├── mod.rs    # Constants, define_params!, defs(), validate(), specific_help(),
│             # channel_notes(), and the pure-Rust physics kernel + unit tests
└── link.rs   # Assembly from Project/Ctx/Target into Chrono handles, substep
              # execution, reset_state(), and Probe::Vt result channels
```

Larger domains (see `omp-core/src/valvetrain/`) split definitions into `defs.rs`, the numerical kernel into `engine.rs`, and assembly into `link.rs`, re-exporting `defs`, `validate`, `specific_help`, and `channel_notes` from `mod.rs`.

> **Architecture layer rule:** `omp-core` enforces a strict module dependency DAG checked by `python3 scripts/dev.py audit --layers`. Domain modules (`domains` layer) may import `kernel` (`issue`, `comp_types`), `schema` (`comp_def`, `typed_params`, `model`, `params`), and `assemble` / `chrono` inside `link.rs`, while `typed_params` and `comp_def` stay free of upward edges.

---

## Step 2: Declare parameters, `CompDef`, help, and validation (`mod.rs`)

### 2.1 Typed parameter schema with `define_params!`

`crate::define_params!` (defined in `omp-core/src/typed_params.rs`) declares every attribute once and generates:

1. A strongly-typed Rust struct (`f64`, `i64`, `[f64; 3]`, `bool`, `String`, `FnSpec`) so parameter-key typos fail at compile time.
2. `Self::param_defs() -> Vec<ParamDef>` for `CompDef::params`.
3. `Self::try_read(&P<'_>) -> Result<Self, String>` for strict case-parameter-aware reads during assembly.
4. `Self::read(&P<'_>) -> Self` for infallible reads with default fallback during validation or inspection.

Supported field kinds are `num(label, group, unit, default)`, `int(label, group, default)`, `vec3(label, group, unit, default)`, `boolean(label, group, default)` (or `bool`), `choice(label, group, options, default)`, `func(label, group, x_unit, y_unit, default)`, `text(label, group, default)`, and `file(label, group, desc, extensions)`. Append `.when(key, &[...])` for conditional visibility and `.help("...")` for inline inspector documentation. If a JSON attribute key is a Rust keyword or differs from the field name, write `field_name("json_key"): ...`.

Create `mod.rs` inside your domain folder (for our worked example, `cubic_damper/mod.rs`):

```rust
//! Pure-Rust axial cubic spring-damper (`cubic_damper`).
//!
//! Reference: Kovacic, I., & Brennan, M. J. (2011). *The Duffing Equation: Nonlinear
//! Oscillators and Their Behaviour*. Wiley.

pub mod link;

use crate::comp_def::{Cat, CompDef, Dim, Domain, Side, interface};
use crate::issue::Issue;
use crate::model::{Project, StudyKind};
use crate::params::P;

pub const KIND: &str = "cubic_damper";

/// Result channels emitted by `cubic_damper`: `(name, unit)`.
pub const CHANNELS: &[(&str, &str)] = &[
    ("extension", "m"),
    ("rate", "m/s"),
    ("force", "N"),
    ("potential_energy", "J"),
];

pub const LAW_MODES: &[&str] = &["Linear + Cubic", "Linear only"];

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `cubic_damper`.
    pub struct CubicDamperParams {
        law("mode"): choice("Force law", "Main", LAW_MODES, LAW_MODES[0])
            .help("Select linear-only (k1·δ) or Duffing cubic stiffening (k1·δ + k3·δ³)."),
        k1: num("Linear stiffness k1", "Main", "N/m", 1.0e3)
            .help("Linear axial stiffness k1 [N/m] in F = k1·δ + k3·δ³ + c·δ̇."),
        k3: num("Cubic stiffness k3", "Main", "N/m³", 5.0e4)
            .when("mode", &["Linear + Cubic"])
            .help("Cubic axial stiffness k3 [N/m³] (>= 0 for hardening Duffing spring)."),
        damping: num("Viscous damping c", "Main", "N·s/m", 5.0)
            .help("Axial viscous damping coefficient c [N·s/m] (>= 0)."),
        rest_length: num("Rest length L0 (< 0 = auto)", "Main", "m", -1.0)
            .help("Unstretched length L0 [m]. Values < 0 adopt the assembled t = 0 distance."),
        local_a: vec3("Attachment on A (local)", "Placement", "m", [0.0, 0.0, 0.0])
            .help("Attachment point in body A's local reference frame [m]."),
        local_b: vec3("Attachment on B (local)", "Placement", "m", [0.0, 0.0, 0.0])
            .help("Attachment point in body B's local reference frame [m]."),
    }
}
```

### 2.2 Library definition, help overrides, channel notes, and validation

Expose the four hook functions expected by `DomainDescriptor` (`omp-core/src/domain_registry.rs`):

```rust
/// Library definitions contributed by this domain.
pub fn defs() -> Vec<CompDef> {
    vec![CompDef {
        kind: KIND,
        name: "Cubic Spring-Damper",
        dim: Dim::D3,
        cat: Cat::Connection,
        also: &[],
        icon: "∿",
        chrono: "Pure-Rust Duffing cubic spring-damper (Chrono body-load accumulators)",
        description: "Axial nonlinear spring-damper F = k1·δ + k3·δ³ + c·δ̇ between two 3D rigid bodies or ground, conserving linear and angular momentum identically.",
        interfaces: vec![
            interface("A", Domain::Mech, false, Side::Left),
            interface("B", Domain::Mech, false, Side::Right),
        ],
        params: CubicDamperParams::param_defs(),
    }]
}

/// Optional per-attribute help overrides (inline `.help(...)` already covers most keys).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes shown in the inspector reference page and MCP `describe_component`.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    if kind == KIND {
        Some(
            "Applies equal-and-opposite axial forces F = k1·δ + k3·δ³ + c·δ̇ along the line \
             joining the local attachment points on bodies A and B (Duffing stiffening law).\n\n\
             - Channels: extension [m], rate [m/s], force [N], potential_energy [J].",
        )
    } else {
        None
    }
}

/// Static model validation hook invoked by `omp_core::validate::check`.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    for c in p.components.iter().filter(|c| c.kind == KIND) {
        let pp = P { comp: c, project: p, case: 0 };
        let err = |out: &mut Vec<Issue>, msg: String| {
            out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
        };
        let warn = |out: &mut Vec<Issue>, msg: String| {
            out.push(Issue { error: false, comp: Some(c.id), conn: None, msg });
        };

        if p.study.kind != StudyKind::Transient {
            warn(out, format!("{}: active in Transient studies only", c.name));
        }

        // Check required mechanical ports A and B are wired
        for port in ["A", "B"] {
            let wired = p.connections.iter().any(|k| {
                (k.a.comp == c.id && k.a.interface == port)
                    || (k.b.comp == c.id && k.b.interface == port)
            });
            if !wired {
                err(out, format!("mechanical interface '{port}' must be connected to a body or ground"));
            }
        }

        let params = CubicDamperParams::read(&pp);
        if params.k1 < 0.0 {
            err(out, "k1 must be >= 0 N/m".into());
        }
        if params.law == LAW_MODES[0] && params.k3 < 0.0 {
            err(out, "k3 must be >= 0 N/m³".into());
        }
        if params.damping < 0.0 {
            err(out, "damping must be >= 0 N·s/m".into());
        }
    }
}
```

### 2.3 Pure-Rust kernel + unit test

Keep the core force law pure and dependency-free in `mod.rs` so it can be unit-tested instantaneously with `cargo test --release -p omp-core --lib`:

```rust
#[derive(Clone, Copy, Debug)]
pub struct CubicEval {
    pub extension: f64,
    pub rate: f64,
    pub force: f64,
    pub potential_energy: f64,
}

/// Evaluates the Duffing restoring force and elastic potential energy.
pub fn eval_cubic(length: f64, length_rate: f64, rest_length: f64, k1: f64, k3: f64, c: f64) -> CubicEval {
    let delta = length - rest_length;
    let force = k1 * delta + k3 * delta.powi(3) + c * length_rate;
    let potential_energy = 0.5 * k1 * delta * delta + 0.25 * k3 * delta.powi(4);
    CubicEval { extension: delta, rate: length_rate, force, potential_energy }
}
```

---

## Step 3: Implement assembly and stepping (`link.rs`)

Follow the exact assembly pattern in `omp-core/src/tendon/link.rs` and `omp-core/src/hydroelastic/link.rs`:

1. **Resolve connected bodies** from `targets: &HashMap<(u32, String), Target>` (created when `omp-core/src/assemble/pipeline.rs` builds rigid bodies and ground).
2. **Read typed parameters** using `CubicDamperParams::try_read(&P { comp: c, project, case })?` so Case Setup expressions (`"[k1]"`, dropdown choices) resolve automatically.
3. **Attach local-frame 6-DOF Chrono body-load accumulators** via `cx.sim.function(0, &[0.0])` and `cx.sim.body_load(bid, is_torque, [0.0; 3], axis, true, fid)`.
4. **Register result channels** in a shared `Arc<Mutex<Vec<f64>>>` buffer via `cx.ch(&c.name, cname, unit, Probe::Vt(buf.clone(), base + i))`.
5. **Step before each Chrono substep** inside `omp-core/src/cosim.rs`: read body poses/velocities via `sim.body_get(bid)`, evaluate `eval_cubic(...)`, rotate equal-and-opposite world wrenches into each body's local frame, update the load functions with `sim.function_set_const(fid, val)`, and publish channel values to `buf`.
6. **Expose `reset_state(&mut self)`** so `CoSim::reset_in_place` (used by `pyomp`'s `Stepper.reset()` and `VecEnv`) stays fast and deterministic.

Sketch of `link.rs`:

```rust
use super::{CHANNELS, CubicDamperParams, KIND, LAW_MODES, eval_cubic};
use crate::assemble::{Ctx, P, Probe, Target};
use crate::chrono::Sim;
use crate::model::Project;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub struct CubicDamperRt {
    // Resolved items, Chrono body ids, load function handles, and channel output buffer
    pub buf: Arc<Mutex<Vec<f64>>>,
    out: Vec<f64>,
    // ...
}

pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    targets: &HashMap<(u32, String), Target>,
) -> Result<Option<CubicDamperRt>, String> {
    let comps: Vec<_> = project.components.iter().filter(|c| c.kind == KIND).collect();
    if comps.is_empty() {
        return Ok(None);
    }

    let mut out = Vec::new();
    let mut reg = Vec::new();
    for c in &comps {
        let p = P { comp: c, project, case };
        let cp = CubicDamperParams::try_read(&p).map_err(|e| format!("{}: {e}", c.name))?;
        let _k3 = if cp.law == LAW_MODES[0] { cp.k3 } else { 0.0 };
        // Look up body handles wired to ports "A" and "B" via project.connections + targets,
        // attach shared body-load accumulators (see `ensure_body_loads` in omp-core/src/tendon/link.rs),
        // and reserve CHANNELS.len() slots in `out`.
        let base = out.len();
        out.extend(std::iter::repeat_n(0.0, CHANNELS.len()));
        reg.push((c.name.clone(), base));
    }

    let buf = Arc::new(Mutex::new(out.clone()));
    for (name, base) in reg {
        for (i, &(cname, unit)) in CHANNELS.iter().enumerate() {
            cx.ch(&name, cname, unit, Probe::Vt(buf.clone(), base + i));
        }
    }

    Ok(Some(CubicDamperRt { buf, out /*, ... */ }))
}
```

Then wire the runtime struct into two places in `omp-core/src/`:

* **`omp-core/src/assemble/mod.rs` & `omp-core/src/assemble/pipeline.rs`**: register your runtime in `DomainStore` and call your domain's `link::build(...)` during assembly.
* **`omp-core/src/cosim.rs`**: call `rt.step(&mut self.sim, t, Some(dt))` before each Chrono step (mirroring how `self.tendon` is stepped, including any explicit stability substep ceiling `max_stable_dt()`).

---

## Step 4: Register the domain via `DomainDescriptor`

### Option A — Built-in domain (in-tree contribution)

1. Expose your module in `omp-core/src/lib.rs` (`pub mod cubic_damper;`) and assign it to the `domains` layer in `scripts/layer_baseline.json` before running `python3 scripts/dev.py audit`.
2. Add one `DomainDescriptor` entry to `BUILTIN_DOMAINS` in `omp-core/src/domain_registry.rs`:

```rust
DomainDescriptor {
    id: "cubic_damper",
    kind_prefixes: &["cubic_damper"],
    defs: crate::cubic_damper::defs,
    validate: Some(crate::cubic_damper::validate),
    specific_help: Some(crate::cubic_damper::specific_help),
    channel_notes: Some(crate::cubic_damper::channel_notes),
    migrate: None,
},
```

Because `omp-core/src/library.rs`, `omp-core/src/validate.rs`, and `omp-core/src/docs.rs` all query `crate::domain_registry`, your component automatically appears in:

* the GUI component palette and inspector (`library::all()`, `library::def(kind)`),
* `omp-cli check` and GUI pre-run checks (`validate_all`),
* inspector tooltips and component reference pages (`specific_help`, `channel_notes`),
* `pyomp` and `omp-mcp` (`list_components`, `describe_component`, `add_component`).

If you add a new top-level family, you can also add a variant to `CompFamily` in `omp-core/src/comp_def.rs` (note that `library::kind_family` and `library::is_kind_family` already consult `domain_registry::domain_id_for_kind` first).

### Option B — Out-of-tree domain (external Rust crate, zero fork)

External crates depending on `omp-core` can register a domain at process startup without patching `omp-core` by calling `omp_core::domain_registry::register_domain`:

```rust
omp_core::domain_registry::register_domain(omp_core::domain_registry::DomainDescriptor {
    id: "my_custom_domain",
    kind_prefixes: &["my_"],
    defs: my_domain::defs,
    validate: Some(my_domain::validate),
    specific_help: Some(my_domain::specific_help),
    channel_notes: Some(my_domain::channel_notes),
    migrate: None,
});
```

Built-in domain IDs cannot be overwritten; re-registering a custom ID replaces its previous descriptor. See `runtime_register_domain_roundtrip` in `omp-core/src/domain_registry.rs` for a complete working test.

---

## Step 5: Add a vector icon and MCP channel metadata

### 5.1 Vector icon (GUI model map)

Every component kind falls back to its category icon if omitted, or you can bind a dedicated crisp vector icon in `omp/src/app/icons/comp_mech.rs` (for mechanics/FEA/acoustics/vehicles) or `omp/src/app/icons/comp_phys.rs` (for thermal/circuit/fluid/chemistry):

1. To reuse an existing icon (for example `Icon("spring_damper")`), add one line to `BY_KIND` in `omp/src/app/icons/comp_mech.rs`:

   ```rust
   ("cubic_damper", Icon("spring_damper")),
   ```

2. To draw a custom icon, add `Icon("cubic_damper")` to `ALL`, map `("cubic_damper", Icon("cubic_damper"))` in `BY_KIND`, add a drawing arm in `draw(name, p)` using `Pen` primitives on the 24×24 grid (`omp/src/app/icons/pen.rs`), and preview every icon with `scripts/icon_gallery.sh`.

### 5.2 MCP channel notes and static channel listing

* **Documentation notes:** already wired automatically via `DomainDescriptor::channel_notes` → `omp-core/src/docs.rs`.
* **Fast static channel list:** in `omp/src/mcp/channels.rs`, add an arm to `fixed_channels(kind)` so `describe_component` returns every channel name and SI unit immediately without needing to run a probe simulation:

```rust
"cubic_damper" => Some(collapse(
    omp_core::cubic_damper::CHANNELS
        .iter()
        .map(|(n, u)| (n.to_string(), u.to_string()))
        .collect(),
)),
```

---

## Step 6: Add a minimal example in `omp-demos`

Scaffold a new example file and optionally register it with one command:

```bash
python3 scripts/dev.py new demo cubic_damper_duffing \
    --domain mechanics \
    --topic "Springs" \
    --dim 3D \
    --title "Cubic spring-damper - Duffing oscillator" \
    --complexity Simple \
    --register
```

Every example file under `omp-demos/src/<domain>/` imports `use crate::prelude::*;` (defined in `omp-demos/src/prelude.rs`), which brings in the model builder `B`, value helpers (`n`, `v3`, `ch`, `txt`, `yes`, `no`, `fc`), geometry helpers (`box_asset`, `cyl_asset`, `sphere_asset`), and core types (`Project`, `StudyKind`, `Integrator`, `Value`).

Keep the model-map layout clean: space components evenly, avoid crossing wires, and document the analytic reference in the module doc comment:

```rust
//! Nonlinear Duffing spring-damper benchmark verifying `cubic_damper`.
use crate::prelude::*;

const MASS: f64 = 2.0;
const G: f64 = 9.81;
const K1: f64 = 200.0;
const K3: f64 = 5.0e4;

pub fn build() -> Project {
    let mut b = B::new(
        "Cubic spring-damper - Duffing oscillator",
        "A 2.0 kg mass suspended on a vertical prismatic guide by a Duffing cubic spring-damper \
         (k1 = 200 N/m, k3 = 5e4 N/m³, c = 0). Checks static equilibrium k1·δ + k3·δ³ = m·g and \
         mechanical energy conservation E = 0.5·m·v² + 0.5·k1·δ² + 0.25·k3·δ⁴ − m·g·δ.",
    );

    let ground = b.add("ground", "Frame", 120.0, 220.0, &[]);
    let mass = b.add("body", "Mass", 440.0, 220.0, &[("mass", n(MASS)), ("pos", v3(0.0, 0.0, -0.50))]);
    b.set_geom(mass, box_asset("Mass", [0.0; 3], [0.12, 0.12, 0.12], [0.0; 3]));

    let guide = b.add(
        "prismatic",
        "Guide",
        280.0,
        320.0,
        &[("pos", v3(0.0, 0.0, -0.50)), ("axis", v3(0.0, 0.0, 1.0))],
    );
    b.con(guide, "A", mass, "frame");
    b.con(guide, "B", ground, "frame");

    let damper = b.add(
        "cubic_damper",
        "DuffingSpring",
        280.0,
        140.0,
        &[
            ("mode", ch("Linear + Cubic")),
            ("k1", n(K1)),
            ("k3", n(K3)),
            ("damping", n(0.0)),
            ("rest_length", n(-1.0)),
        ],
    );
    b.con(damper, "A", ground, "frame");
    b.con(damper, "B", mass, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 2.0;
    s.dt = 5e-4;
    s.out_dt = 5e-3;
    b.p
}
```

Confirm the registration entry appears inside `crate::demo_group! { ... }` in `omp-demos/src/mechanics/mod.rs`:

```rust
crate::demo_group! {
    // ... existing entries ...
    cubic_damper_duffing: "3D", "Springs", "Cubic spring-damper - Duffing oscillator", "", Simple;
}
```

`crate::demo_group!` (defined in `omp-demos/src/lib.rs`) automatically declares the module, applies the automatic model-map layout pass, and registers the demo in the global `demos()` slice.

---

## Step 7: Add a closed-form validation test in `omp/tests/`

Integration tests are partitioned by physics module under `omp/tests/<module>/` so you only compile and link the single module your change touches. Scaffold and register a test file in `omp/tests/mechanics/` with:

```bash
python3 scripts/dev.py new test mechanics cubic_damper_energy_and_equilibrium \
    --demo cubic_damper_duffing \
    --desc "Verify Duffing cubic spring-damper energy conservation and static equilibrium"
```

This creates a new test module under `omp/tests/mechanics/` and inserts `mod cubic_damper_energy_and_equilibrium;` into `omp/tests/mechanics/main.rs`. Every test file imports `use crate::common::*;` (`omp/tests/common/mod.rs`), which provides `demo_id`, `run`, `channel`, `last`, `assert_rel_close`, and `close`:

```rust
//! Checks mechanical energy conservation (c = 0) and damped static equilibrium
//! k1·δ + k3·δ³ = m·g for the `cubic_damper` component against closed-form solutions.

use crate::common::*;

#[test]
fn cubic_damper_conserves_energy_and_matches_static_equilibrium() {
    // 1. Undamped transient run: check exact Hamiltonian energy conservation
    let p = demo_id("cubic_damper_duffing");
    let m = 2.0;
    let g = -p.study.gravity[2];
    let r = run(&p, 0);

    let ext = channel(&r, "DuffingSpring", "extension");
    let pe_spring = channel(&r, "DuffingSpring", "potential_energy");
    let vz = channel(&r, "Mass", "velocity z");
    let z = channel(&r, "Mass", "position z");

    let e0 = 0.5 * m * vz[0] * vz[0] + pe_spring[0] + m * g * z[0];
    let e_span = pe_spring.iter().copied().fold(0.0_f64, f64::max).max(1.0);
    for i in 1..r.time.len() {
        let ei = 0.5 * m * vz[i] * vz[i] + pe_spring[i] + m * g * z[i];
        close(ei, e0, 1e-3 * e_span, "total mechanical energy conservation");
    }

    // 2. Damped run: settle to exact static equilibrium k1·δ + k3·δ³ = m·g
    let mut p_damped = p;
    p_damped
        .components
        .iter_mut()
        .find(|c| c.name == "DuffingSpring")
        .unwrap()
        .params
        .insert("damping".into(), Value::Num(40.0));
    p_damped.study.t_end = 4.0;

    let rd = run(&p_damped, 0);
    let delta_eq = last(&rd, "DuffingSpring", "extension");
    let f_eq = last(&rd, "DuffingSpring", "force");
    // Exact residual: k1·δ + k3·δ³ = m·g
    assert_rel_close(f_eq, m * g, 1e-3, "static equilibrium force equals weight");
    assert_rel_close(200.0 * delta_eq + 5.0e4 * delta_eq.powi(3), m * g, 1e-3, "Duffing cubic root");
}
```

State the physical justification for every tolerance in the test's doc comment (discretization order, HHT numerical dissipation, settling time) rather than choosing arbitrary numbers.

---

## Step 8: Build, run, and verify

Follow the standard incremental loop from the repository root:

```bash
# 1. Fast zero-compile static audit (test/demo registration, doc paths, layer DAG, file sizes, DCO)
python3 scripts/dev.py audit

# 2. Incremental release build of omp binaries (rebuilds the C++ bridge only if stale)
python3 scripts/dev.py build --omp

# 3. Validate and run your new example with omp-cli
target/release/omp-cli check cubic_damper_duffing
target/release/omp-cli run cubic_damper_duffing

# 4. Run your targeted integration test (compiles only the `mechanics` test binary)
cargo test --release -p omp --test mechanics -- cubic_damper

# 5. Run core unit tests if you added pure-Rust kernel tests in omp-core/src/<domain>/
cargo test --release -p omp-core --lib -- cubic_damper

# 6. Check which test modules & V&V scorecard domains your git diff affects, then run them
python3 scripts/dev.py impact
python3 scripts/dev.py check
```

Keep cargo flags identical (`--release -p omp --test <module>`) so Cargo reuses build artifacts and never compiles all 36 integration test binaries during iteration.

---

## Step 9: Documentation, clean-room provenance, and commit checklist

Before opening a pull request:

* **Citations:** Cite the open textbook or peer-reviewed paper for your governing equations in the module doc comment and add an entry to [BIBLIOGRAPHY.md](../BIBLIOGRAPHY.md). Never copy vendor manuals, proprietary tables, or non-permissive code.
* **License:** All first-party contributions are licensed under `MIT OR Apache-2.0`.
* **No dead paths:** Run `python3 scripts/dev.py audit --paths` after editing any Markdown file to verify every quoted repository path and link resolves.
* **Commit format & DCO:** Use Conventional Commits (`feat(mechanics): add cubic_damper nonlinear spring-damper`) and sign off with `git commit -s` (`Signed-off-by:`).

For complete, production-scale reference implementations of every step above, inspect:

* `omp-core/src/tendon/mod.rs` and `omp-core/src/tendon/link.rs` (`spatial_tendon`, `mimic_joint`)
* `omp-core/src/hydroelastic/mod.rs` and `omp-core/src/hydroelastic/link.rs` (`hydroelastic_contact`)
* `omp-core/src/valvetrain/mod.rs` and `omp-core/src/valvetrain/defs.rs` (`vt_*` multi-component domain)
* `omp-core/src/domain_registry.rs` (`DomainDescriptor`, `BUILTIN_DOMAINS`, `register_domain`)
* `omp-core/src/typed_params.rs` (`define_params!`)
