//! FabKit OpenUSD SimReady asset cache, loader, and rigid-hierarchy merger for OpenMultiPhysics
//! [`Project`] models.
//!
//! Locates downloaded FabKit `*_default_simready.zip` (or `*_default_usd.zip`) OpenUSD archives
//! from environment / workspace / user cache directories, parses each archive once into a cached
//! template [`Project`] (writing binary `.stl` meshes into `<cache_dir>/.cache/<asset_id>/`), and
//! merges the articulated rigid-body hierarchy into any target [`Project`] with an arbitrary rigid
//! world placement `(pos, rot_deg)`.
//!
//! # Rigid Placement Transform
//!
//! Given a world translation $\mathbf{t}_w \in \mathbb{R}^3$ (`opts.pos`, SI meters) and Euler
//! XYZ orientation $\mathbf{q}_w = \operatorname{quat}(\text{rot\_deg}) \in SO(3)$, every merged
//! body pose $(\mathbf{p}, \mathbf{q})$, velocity $(\mathbf{v}, \boldsymbol{\omega})$, and joint
//! frame $(\mathbf{p}_j, \hat{\mathbf{a}}_j)$ is transformed by:
//! $$\mathbf{p}' = \mathbf{t}_w + \mathbf{R}(\mathbf{q}_w)\,\mathbf{p}, \qquad
//!   \mathbf{q}' = \mathbf{q}_w \otimes \mathbf{q}, \qquad
//!   \hat{\mathbf{a}}_j' = \mathbf{R}(\mathbf{q}_w)\,\hat{\mathbf{a}}_j,$$
//! preserving all body-local COM offsets, inertia tensors, and relative joint coordinates.
//!
//! FabKit OpenUSD SimReady assets are licensed under CC BY 4.0 (attribution: FabKit).

use crate::assemble::{euler_quat, qmul, qrot, quat_euler};
use crate::library;
use crate::model::{FnSpec, Project, Value};
use crate::usd_import::{UsdImportOptions, import_usd_pack_bytes_with_options};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

static TEMPLATE_CACHE: OnceLock<Mutex<HashMap<String, Project>>> = OnceLock::new();

fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v3_unit(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if n > 1e-12 && n.is_finite() {
        [a[0] / n, a[1] / n, a[2] / n]
    } else {
        fallback
    }
}

/// Discovers the local FabKit OpenUSD asset cache directory using the following search order:
///
/// 1. `OMP_FABKIT_DIR` environment variable (if non-empty and exists)
/// 2. `<CARGO_MANIFEST_DIR>/../assets/fabkit` (workspace checkout fallback)
/// 3. `./assets/fabkit` (current working directory)
/// 4. Executable parent directories (`../assets/fabkit`, `../../assets/fabkit`, `../../../assets/fabkit`)
/// 5. User cache (`$HOME/.cache/omp/fabkit` or `$HOME/Library/Caches/omp/fabkit`)
pub fn fabkit_cache_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("OMP_FABKIT_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_dir() {
                return Some(p);
            }
        }
    }

    let manifest_candidate = Path::new(env!("CARGO_MANIFEST_DIR")).join("../assets/fabkit");
    if manifest_candidate.is_dir() {
        return Some(manifest_candidate);
    }

    let cwd_candidate = PathBuf::from("assets/fabkit");
    if cwd_candidate.is_dir() {
        return Some(cwd_candidate);
    }

    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..4 {
            let Some(dir) = cur else { break };
            let cand = dir.join("assets/fabkit");
            if cand.is_dir() {
                return Some(cand);
            }
            cur = dir.parent();
        }
    }

    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let home_path = PathBuf::from(home);
        for rel in [".cache/omp/fabkit", "Library/Caches/omp/fabkit"] {
            let cand = home_path.join(rel);
            if cand.is_dir() {
                return Some(cand);
            }
        }
    }

    None
}

/// Returns `true` when every asset ID in `asset_ids` is present in the local FabKit cache.
pub fn has_fabkit_assets(asset_ids: &[&str]) -> bool {
    asset_ids.iter().all(|id| fabkit_zip_path(id).is_some())
}

/// Locates the ZIP archive for `asset_id` in [`fabkit_cache_dir`], checking
/// `<asset_id>_default_simready.zip` first and `<asset_id>_default_usd.zip` second.
pub fn fabkit_zip_path(asset_id: &str) -> Option<PathBuf> {
    let dir = fabkit_cache_dir()?;
    for suffix in ["_default_simready.zip", "_default_usd.zip"] {
        let cand = dir.join(format!("{asset_id}{suffix}"));
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn cache_key_for_zip(zip_path: &Path) -> String {
    let canon = zip_path.canonicalize().unwrap_or_else(|_| zip_path.to_path_buf());
    let (len, mtime_ns) = std::fs::metadata(&canon)
        .map(|m| {
            let ns = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            (m.len(), ns)
        })
        .unwrap_or((0, 0));
    format!("v2|{}|{}|{}", canon.display(), len, mtime_ns)
}

/// Loads (and caches in memory) a FabKit OpenUSD SimReady archive as a template [`Project`].
///
/// Extracted triangle meshes are cached once on disk as binary `.stl` files under
/// `<cache_dir>/.cache/<asset_id>/`, bodies default to `collide = false`, and redundant
/// companion `*_Limits` joints on actuated drives are omitted (`drop_driven_limits = true`).
pub fn load_fabkit_template(asset_id: &str) -> Result<Project, String> {
    let zip_path = fabkit_zip_path(asset_id)
        .ok_or_else(|| format!("FabKit asset '{asset_id}' not found in local cache"))?;
    let key = cache_key_for_zip(&zip_path);
    let cache = TEMPLATE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(hit) = guard.get(&key)
    {
        return Ok(hit.clone());
    }

    let bytes = std::fs::read(&zip_path)
        .map_err(|e| format!("cannot read FabKit archive {}: {e}", zip_path.display()))?;
    let mut h: u64 = 0xcbf29ce484222325;
    for b in key.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let mesh_cache_dir = zip_path
        .parent()
        .map(|d| d.join(".cache").join(format!("{asset_id}_{h:016x}_v2")))
        .unwrap_or_else(|| PathBuf::from(".cache").join(format!("{asset_id}_{h:016x}_v2")));
    let opts = UsdImportOptions {
        mesh_cache_dir: Some(mesh_cache_dir),
        default_collide: Some(false),
        drop_driven_limits: true,
    };
    let archive_name = zip_path.file_name().and_then(|s| s.to_str());
    let proj = import_usd_pack_bytes_with_options(&bytes, archive_name, &opts)?;

    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, proj.clone());
    }
    Ok(proj)
}

/// Placement, naming, collision, and cleanup options for [`merge_fabkit_into_project`].
#[derive(Clone, Debug)]
pub struct FabKitMergeOpts {
    /// Prefix prepended to merged body, joint, and geometry asset names (e.g. `"Vmc_"` or `""`).
    pub prefix: String,
    /// World translation [m] applied to the imported rigid-body hierarchy.
    pub pos: [f64; 3],
    /// World Euler XYZ rotation [deg] applied to the imported rigid-body hierarchy.
    pub rot_deg: [f64; 3],
    /// Top-left canvas coordinates `[x, y]` for laying out merged bodies (row 0) and joints (row 1).
    pub canvas_origin: [f32; 2],
    /// When `Some(b)`, forces the imported root body's `"fixed"` parameter to `b`.
    pub fix_root: Option<bool>,
    /// Original (unprefixed) USD body names on which to enable `collide = true`.
    pub collide_bodies: Vec<String>,
    /// When `true` (default), any non-fixed imported rigid body with zero incident joint
    /// connections is marked `fixed = true` so decorative or auxiliary links do not free-fall.
    pub disable_unconnected_aux_bodies: bool,
}

impl Default for FabKitMergeOpts {
    fn default() -> Self {
        Self {
            prefix: String::new(),
            pos: [0.0; 3],
            rot_deg: [0.0; 3],
            canvas_origin: [100.0, 120.0],
            fix_root: None,
            collide_bodies: Vec::new(),
            disable_unconnected_aux_bodies: true,
        }
    }
}

/// Handle to a FabKit rigid-body assembly merged into a target [`Project`], mapping original
/// unprefixed USD body and joint names to their new project component IDs.
#[derive(Clone, Debug)]
pub struct MergedFabKit {
    pub asset_id: String,
    pub root_body: Option<u32>,
    /// Original USD body name -> component ID in the target [`Project`].
    pub bodies: BTreeMap<String, u32>,
    /// Original USD joint name -> component ID in the target [`Project`].
    pub joints: BTreeMap<String, u32>,
}

fn default_params_for(kind: &str) -> BTreeMap<String, Value> {
    library::def(kind)
        .map(|d| d.params.iter().map(|p| (p.key.to_string(), p.default.clone())).collect())
        .unwrap_or_default()
}

fn remap_comp_interfaces(proj: &mut Project, cid: u32, pairs: &[(&str, &str)]) {
    for cn in &mut proj.connections {
        for r in [&mut cn.a, &mut cn.b] {
            if r.comp == cid {
                for &(from, to) in pairs {
                    if r.interface == from {
                        r.interface = to.to_string();
                        break;
                    }
                }
            }
        }
    }
}

impl MergedFabKit {
    /// Returns the target-project component ID for an imported USD body name.
    pub fn body(&self, name: &str) -> Option<u32> {
        self.bodies.get(name).copied()
    }

    /// Returns the target-project component ID for an imported USD joint name.
    pub fn joint(&self, name: &str) -> Option<u32> {
        self.joints.get(name).copied()
    }

    /// Returns the current world position [m] of an imported USD body in `proj`.
    pub fn body_pos(&self, proj: &Project, name: &str) -> Option<[f64; 3]> {
        let cid = self.body(name)?;
        match proj.comp(cid)?.params.get("pos") {
            Some(Value::Vec3(p)) => Some(*p),
            _ => None,
        }
    }

    /// Returns the current world `(pos [m], axis [-])` of an imported USD joint in `proj`.
    pub fn joint_pos_axis(&self, proj: &Project, name: &str) -> Option<([f64; 3], [f64; 3])> {
        let cid = self.joint(name)?;
        let c = proj.comp(cid)?;
        let pos = match c.params.get("pos") {
            Some(Value::Vec3(p)) => *p,
            _ => return None,
        };
        let axis = match c.params.get("axis") {
            Some(Value::Vec3(a)) => *a,
            _ => [0.0, 0.0, 1.0],
        };
        Some((pos, axis))
    }

    /// Configures `joint_name` as an actuated rotary or linear motor with `mode` and `fn_spec`.
    ///
    /// If the joint is currently a passive `revolute` or `prismatic` joint, converts it in-place to
    /// `motor_rot` or `motor_lin` while preserving `pos`, `axis`, and connections (remapping
    /// `A`/`B` to `rotor`/`stator` or `slider`/`guide`).
    pub fn set_motor(&self, proj: &mut Project, joint_name: &str, mode: &str, fn_spec: FnSpec) -> Option<u32> {
        let cid = self.joint(joint_name)?;
        let kind = proj.comp(cid)?.kind.clone();
        match kind.as_str() {
            "motor_rot" | "motor_lin" => {
                proj.set(cid, "mode", Value::Choice(mode.to_string()));
                proj.set(cid, "fn", Value::Func(fn_spec));
                Some(cid)
            }
            "revolute" | "prismatic" => {
                let is_rot = kind == "revolute";
                let new_kind = if is_rot { "motor_rot" } else { "motor_lin" };
                let old_params = proj.comp(cid)?.params.clone();
                let mut params = default_params_for(new_kind);
                for key in ["loc_mode", "pos", "axis_mode", "axis"] {
                    if let Some(v) = old_params.get(key) {
                        params.insert(key.to_string(), v.clone());
                    }
                }
                params.insert("mode".into(), Value::Choice(mode.to_string()));
                params.insert("fn".into(), Value::Func(fn_spec));
                if let Some(c) = proj.comp_mut(cid) {
                    c.kind = new_kind.to_string();
                    c.params = params;
                }
                if is_rot {
                    remap_comp_interfaces(proj, cid, &[("A", "rotor"), ("B", "stator")]);
                } else {
                    remap_comp_interfaces(proj, cid, &[("A", "slider"), ("B", "guide")]);
                }
                Some(cid)
            }
            _ => None,
        }
    }

    /// Converts an actuated `motor_rot` -> `revolute` or `motor_lin` -> `prismatic`, remapping
    /// `rotor`/`stator` or `slider`/`guide` back to `A`/`B` while preserving `pos`, `axis`, and
    /// connections. Useful when an external controller, PLC actuator, or spring drives that DOF.
    pub fn set_joint_passive(&self, proj: &mut Project, joint_name: &str) -> Option<u32> {
        let cid = self.joint(joint_name)?;
        let kind = proj.comp(cid)?.kind.clone();
        match kind.as_str() {
            "motor_rot" | "motor_lin" => {
                let is_rot = kind == "motor_rot";
                let new_kind = if is_rot { "revolute" } else { "prismatic" };
                let old_params = proj.comp(cid)?.params.clone();
                let mut params = default_params_for(new_kind);
                for key in ["loc_mode", "pos", "axis_mode", "axis"] {
                    if let Some(v) = old_params.get(key) {
                        params.insert(key.to_string(), v.clone());
                    }
                }
                if let Some(c) = proj.comp_mut(cid) {
                    c.kind = new_kind.to_string();
                    c.params = params;
                }
                if is_rot {
                    remap_comp_interfaces(proj, cid, &[("rotor", "A"), ("stator", "B")]);
                } else {
                    remap_comp_interfaces(proj, cid, &[("slider", "A"), ("guide", "B")]);
                }
                Some(cid)
            }
            "revolute" | "prismatic" | "spherical" => Some(cid),
            _ => None,
        }
    }

    /// Locks `joint_name` at its assembled `t = 0` relative pose (`Angle = 0` / `Position = 0` for
    /// actuated motors, or converts a passive `revolute`/`prismatic`/`spherical` joint into a
    /// `fixed_joint`).
    pub fn lock_joint(&self, proj: &mut Project, joint_name: &str) {
        let Some(cid) = self.joint(joint_name) else {
            return;
        };
        let Some(kind) = proj.comp(cid).map(|c| c.kind.clone()) else {
            return;
        };
        match kind.as_str() {
            "motor_rot" => {
                proj.set(cid, "mode", Value::Choice("Angle".into()));
                proj.set(cid, "fn", Value::Func(FnSpec::Const { v: 0.0 }));
            }
            "motor_lin" => {
                proj.set(cid, "mode", Value::Choice("Position".into()));
                proj.set(cid, "fn", Value::Func(FnSpec::Const { v: 0.0 }));
            }
            "revolute" | "prismatic" | "spherical" => {
                let old_params = match proj.comp(cid) {
                    Some(c) => c.params.clone(),
                    None => return,
                };
                let mut params = default_params_for("fixed_joint");
                for key in ["loc_mode", "pos"] {
                    if let Some(v) = old_params.get(key) {
                        params.insert(key.to_string(), v.clone());
                    }
                }
                if let Some(c) = proj.comp_mut(cid) {
                    c.kind = "fixed_joint".into();
                    c.params = params;
                }
            }
            _ => {}
        }
    }

    /// Sets the `"fixed"` flag on an imported USD body.
    pub fn set_body_fixed(&self, proj: &mut Project, body_name: &str, fixed: bool) {
        if let Some(cid) = self.body(body_name) {
            proj.set(cid, "fixed", Value::Bool(fixed));
        }
    }

    /// Sets the `"collide"` flag on an imported USD body.
    pub fn set_body_collide(&self, proj: &mut Project, body_name: &str, collide: bool) {
        if let Some(cid) = self.body(body_name) {
            proj.set(cid, "collide", Value::Bool(collide));
        }
    }
}

fn unique_comp_name(proj: &Project, exclude_id: u32, desired: &str) -> String {
    if !proj.components.iter().any(|c| c.id != exclude_id && c.name == desired) {
        return desired.to_string();
    }
    let mut k = 2usize;
    loop {
        let cand = format!("{desired}_{k}");
        if !proj.components.iter().any(|c| c.id != exclude_id && c.name == cand) {
            return cand;
        }
        k += 1;
    }
}

/// Loads `asset_id` via [`load_fabkit_template`] and merges its entire rigid-body, joint,
/// material, and geometry hierarchy into `proj` with placement and options from `opts`.
///
/// Returns `None` cleanly if the asset is not present in the local FabKit cache (enabling
/// seamless offline fallback in demos).
pub fn merge_fabkit_into_project(
    proj: &mut Project,
    asset_id: &str,
    opts: &FabKitMergeOpts,
) -> Option<MergedFabKit> {
    let tpl = load_fabkit_template(asset_id).ok()?;
    Some(merge_template_into_project(proj, asset_id, &tpl, opts))
}

/// Internal merge implementation separated from filesystem lookup so unit tests can verify
/// transforms, material/geometry/ID remapping, and helper methods without external ZIPs.
fn merge_template_into_project(
    proj: &mut Project,
    asset_id: &str,
    tpl: &Project,
    opts: &FabKitMergeOpts,
) -> MergedFabKit {
    let has_rot = opts.rot_deg.iter().any(|a| a.abs() > 1e-12);
    let q_w = if has_rot { euler_quat(opts.rot_deg) } else { [1.0, 0.0, 0.0, 0.0] };
    let xf_pt = |p: [f64; 3]| -> [f64; 3] {
        if has_rot {
            v3_add(opts.pos, qrot(q_w, p))
        } else {
            v3_add(opts.pos, p)
        }
    };
    let xf_dir = |d: [f64; 3]| -> [f64; 3] {
        if has_rot {
            v3_unit(qrot(q_w, d), d)
        } else {
            d
        }
    };
    let xf_rot = |rot_deg: [f64; 3]| -> [f64; 3] {
        if has_rot {
            quat_euler(qmul(q_w, euler_quat(rot_deg)))
        } else {
            rot_deg
        }
    };

    // 1. Remap / deduplicate PBR materials into `proj.materials`
    let mut mat_map: HashMap<String, String> = HashMap::with_capacity(tpl.materials.len());
    for tm in &tpl.materials {
        if let Some(existing) = proj.materials.iter().find(|m| m.id == tm.id)
            && existing.color == tm.color
            && existing.appearance == tm.appearance
        {
            mat_map.insert(tm.id.clone(), existing.id.clone());
            continue;
        }
        let mut new_id = tm.id.clone();
        if proj.materials.iter().any(|m| m.id == new_id) {
            let mut k = 2usize;
            loop {
                let cand = format!("{}_{k}", tm.id);
                if !proj.materials.iter().any(|m| m.id == cand) {
                    new_id = cand;
                    break;
                }
                k += 1;
            }
        }
        let mut cloned = tm.clone();
        cloned.id = new_id.clone();
        proj.materials.push(cloned);
        mat_map.insert(tm.id.clone(), new_id);
    }

    // 2. Remap geometry assets into `proj.geometries`
    let mut geom_map: HashMap<u32, u32> = HashMap::with_capacity(tpl.geometries.len());
    for tg in &tpl.geometries {
        let mut cloned = tg.clone();
        if !opts.prefix.is_empty() {
            cloned.name = format!("{}{}", opts.prefix, cloned.name);
        }
        let new_gid = proj.add_geometry(cloned);
        geom_map.insert(tg.id, new_gid);
    }

    // 3. Remap components with neat two-row canvas placement (row 0 = bodies, row 1 = joints)
    let mut id_map: HashMap<u32, u32> = HashMap::with_capacity(tpl.components.len());
    let mut bodies: BTreeMap<String, u32> = BTreeMap::new();
    let mut joints: BTreeMap<String, u32> = BTreeMap::new();
    let mut root_body: Option<u32> = None;
    let mut body_col = 0usize;
    let mut joint_col = 0usize;
    let dx = 165.0_f32;
    let dy = 150.0_f32;

    for tc in &tpl.components {
        let is_body_row = matches!(tc.kind.as_str(), "body" | "ground" | "floor");
        let canvas_pos = if is_body_row {
            let p = [opts.canvas_origin[0] + (body_col as f32) * dx, opts.canvas_origin[1]];
            body_col += 1;
            p
        } else {
            let p = [opts.canvas_origin[0] + (joint_col as f32) * dx, opts.canvas_origin[1] + dy];
            joint_col += 1;
            p
        };

        let cid = proj.add(&tc.kind, canvas_pos);
        let auto_gid = proj.comp(cid).and_then(|c| c.geom.as_ref().map(|g| g.asset_id));

        // When `usd_import` creates a joint whose OpenUSD leaf name matches another component
        // (e.g. body `"Turret"` and joint `"Turret"`), `Project::rename` disambiguates the joint
        // inside `tpl` with `"-2"` (`"-3"`, …; hyphens are illegal in OpenUSD prim names).
        // Recover the original leaf name so `MergedFabKit::joint("<leaf>")` lookups and
        // `unique_comp_name` (`_2`) merge naming stay consistent.
        let tpl_leaf: &str = if tc.kind != "body" && !matches!(tc.kind.as_str(), "ground" | "floor") {
            tc.name
                .rsplit_once('-')
                .filter(|(base, suf)| {
                    !suf.is_empty()
                        && suf.bytes().all(|b| b.is_ascii_digit())
                        && suf.parse::<usize>().is_ok_and(|k| k >= 2)
                        && tpl.components.iter().any(|other| other.id != tc.id && other.name == *base)
                })
                .map(|(base, _)| base)
                .unwrap_or(tc.name.as_str())
        } else {
            tc.name.as_str()
        };
        let desired_name = if opts.prefix.is_empty() {
            tpl_leaf.to_string()
        } else {
            format!("{}{}", opts.prefix, tpl_leaf)
        };
        let final_name = unique_comp_name(proj, cid, &desired_name);
        proj.rename(cid, &final_name);

        // Copy & transform parameters
        let mut params = tc.params.clone();
        if let Some(Value::Vec3(p)) = params.get_mut("pos") {
            *p = xf_pt(*p);
        }
        if let Some(Value::Vec3(r)) = params.get_mut("rot") {
            *r = xf_rot(*r);
        }
        if let Some(Value::Vec3(a)) = params.get_mut("axis") {
            *a = xf_dir(*a);
        }
        if let Some(Value::Vec3(pa)) = params.get_mut("pa") {
            *pa = xf_pt(*pa);
        }
        if let Some(Value::Vec3(pb)) = params.get_mut("pb") {
            *pb = xf_pt(*pb);
        }
        if has_rot {
            if let Some(Value::Vec3(v)) = params.get_mut("vel") {
                *v = qrot(q_w, *v);
            }
            if let Some(Value::Vec3(w)) = params.get_mut("angvel") {
                *w = qrot(q_w, *w);
            }
        }

        let remapped_mat = tc.material.as_ref().map(|m| mat_map.get(m).cloned().unwrap_or_else(|| m.clone()));
        if let Some(c) = proj.comp_mut(cid) {
            c.params = params;
            c.material = remapped_mat;
            c.note = tc.note.clone();
            c.units = tc.units.clone();
            c.fn_exprs = tc.fn_exprs.clone();
            c.table_links = tc.table_links.clone();
        }

        // Bind remapped geometry (and discard auto-created default geometry asset)
        if let Some(ref gr) = tc.geom
            && let Some(&new_gid) = geom_map.get(&gr.asset_id)
        {
            proj.bind_geometry(cid, new_gid, gr.region.clone(), gr.profile.clone());
        } else if let Some(c) = proj.comp_mut(cid) {
            c.geom = None;
        }
        if let Some(old) = auto_gid {
            proj.geometries.retain(|g| g.id != old);
        }

        id_map.insert(tc.id, cid);
        if tc.kind == "body" {
            if root_body.is_none() {
                root_body = Some(cid);
            }
            bodies.insert(tc.name.clone(), cid);
        } else if !matches!(tc.kind.as_str(), "ground" | "floor") {
            joints.insert(tpl_leaf.to_string(), cid);
            if tpl_leaf != tc.name {
                joints.entry(tc.name.clone()).or_insert(cid);
            }
        }
    }

    // 4. Remap connections
    for cn in &tpl.connections {
        if let (Some(&na), Some(&nb)) = (id_map.get(&cn.a.comp), id_map.get(&cn.b.comp)) {
            proj.connect((na, &cn.a.interface), (nb, &cn.b.interface));
        }
    }

    // 5. Apply fix_root & collide_bodies overrides
    if let (Some(fix), Some(rb)) = (opts.fix_root, root_body) {
        proj.set(rb, "fixed", Value::Bool(fix));
    }
    for bname in &opts.collide_bodies {
        if let Some(&cid) = bodies.get(bname) {
            proj.set(cid, "collide", Value::Bool(true));
        }
    }

    // 6. Auto-fix unconnected auxiliary bodies so decorative links do not free-fall under gravity.
    // Ignore companion visual glass welds (`note == "usd_glass_companion"`) when determining whether
    // a parent body has real kinematic joint connections.
    if opts.disable_unconnected_aux_bodies {
        let companion_welds: HashSet<u32> = proj
            .components
            .iter()
            .filter(|c| c.kind == "fixed_joint" && c.note == "usd_glass_companion")
            .map(|c| c.id)
            .collect();
        let mut connected: HashSet<u32> = HashSet::with_capacity(proj.connections.len() * 2);
        for cn in &proj.connections {
            if companion_welds.contains(&cn.a.comp) || companion_welds.contains(&cn.b.comp) {
                continue;
            }
            connected.insert(cn.a.comp);
            connected.insert(cn.b.comp);
        }
        for &cid in bodies.values() {
            if Some(cid) == root_body && opts.fix_root == Some(false) {
                continue;
            }
            let is_companion_body = proj.comp(cid).is_some_and(|c| c.note == "usd_glass_companion");
            if is_companion_body {
                continue;
            }
            if !connected.contains(&cid) {
                let already_fixed = proj
                    .comp(cid)
                    .and_then(|c| c.params.get("fixed"))
                    .is_some_and(|v| matches!(v, Value::Bool(true)));
                if !already_fixed {
                    proj.set(cid, "fixed", Value::Bool(true));
                }
            }
        }
    }

    // 7. Record CC BY 4.0 attribution in project description
    let attr = format!("FabKit OpenUSD SimReady asset: {asset_id} (CC BY 4.0).");
    if !proj.description.contains(&attr) {
        if proj.description.trim().is_empty() {
            proj.description = attr;
        } else {
            proj.description = format!("{}\n{attr}", proj.description.trim_end());
        }
    }

    MergedFabKit {
        asset_id: asset_id.to_string(),
        root_body,
        bodies,
        joints,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::usd_import::import_usd_physics_str;

    #[test]
    fn merge_template_transforms_hierarchy_and_joint_helpers() {
        let usda = r#"#usda 1.0
(
    defaultPrim = "Arm"
    upAxis = "Z"
    metersPerUnit = 1
)
def Xform "Arm" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
) {
    float physics:mass = 10.0
    def Xform "Link1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    ) {
        double3 xformOp:translate = (0.5, 0.0, 0.2)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        float physics:mass = 2.0
    }
    def Xform "AuxDecor" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    ) {
        double3 xformOp:translate = (0.0, 0.3, 0.1)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        float physics:mass = 0.5
    }
    def PhysicsFixedJoint "FixedToWorld" {
        rel physics:body1 = </Arm>
    }
    def PhysicsRevoluteJoint "Shoulder" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    ) {
        rel physics:body0 = </Arm>
        rel physics:body1 = </Arm/Link1>
        point3f physics:localPos0 = (0.0, 0.0, 0.2)
        point3f physics:localPos1 = (-0.5, 0.0, 0.0)
        uniform token physics:axis = "Y"
        float drive:angular:physics:stiffness = 50.0
        float drive:angular:physics:targetPosition = 0
    }
}
"#;
        let tpl = import_usd_physics_str(usda).expect("import template");
        let mut proj = Project::default();
        let opts = FabKitMergeOpts {
            prefix: "R1_".into(),
            pos: [1.0, 2.0, 0.5],
            rot_deg: [0.0, 0.0, 90.0],
            canvas_origin: [200.0, 100.0],
            fix_root: Some(true),
            collide_bodies: vec!["Link1".into()],
            disable_unconnected_aux_bodies: true,
        };
        let merged = merge_template_into_project(&mut proj, "test_arm", &tpl, &opts);

        assert_eq!(merged.root_body, merged.body("Arm"));
        assert!(proj.description.contains("FabKit OpenUSD SimReady asset: test_arm (CC BY 4.0)."));

        // Link1 local (0.5, 0, 0.2) rotated +90 deg about Z -> (0, 0.5, 0.2) + (1, 2, 0.5) = (1.0, 2.5, 0.7)
        let l1_pos = merged.body_pos(&proj, "Link1").expect("Link1 pos");
        assert!((l1_pos[0] - 1.0).abs() < 1e-6);
        assert!((l1_pos[1] - 2.5).abs() < 1e-6);
        assert!((l1_pos[2] - 0.7).abs() < 1e-6);

        // Shoulder axis Y rotated +90 deg about Z -> -X
        let (jpos, jaxis) = merged.joint_pos_axis(&proj, "Shoulder").expect("Shoulder joint");
        assert!((jpos[0] - 1.0).abs() < 1e-6 && (jpos[1] - 2.0).abs() < 1e-6 && (jpos[2] - 0.7).abs() < 1e-6);
        assert!((jaxis[0] + 1.0).abs() < 1e-6 && jaxis[1].abs() < 1e-6 && jaxis[2].abs() < 1e-6);

        // AuxDecor had no joint connections -> auto-fixed
        let aux_id = merged.body("AuxDecor").expect("AuxDecor");
        assert_eq!(proj.comp(aux_id).unwrap().params.get("fixed"), Some(&Value::Bool(true)));

        // Link1 collide override applied
        let l1_id = merged.body("Link1").expect("Link1");
        assert_eq!(proj.comp(l1_id).unwrap().params.get("collide"), Some(&Value::Bool(true)));

        // set_joint_passive converts motor_rot -> revolute & remaps rotor/stator -> A/B
        let jid = merged.set_joint_passive(&mut proj, "Shoulder").expect("passive Shoulder");
        assert_eq!(proj.comp(jid).unwrap().kind, "revolute");
        assert!(proj.connections.iter().any(|c| (c.a.comp == jid && c.a.interface == "A") || (c.b.comp == jid && c.b.interface == "A")));

        // set_motor converts revolute -> motor_rot & remaps A/B -> rotor/stator
        let jid2 = merged
            .set_motor(&mut proj, "Shoulder", "Speed", FnSpec::Const { v: 1.5 })
            .expect("motor Shoulder");
        assert_eq!(jid2, jid);
        assert_eq!(proj.comp(jid).unwrap().kind, "motor_rot");
        assert!(proj.connections.iter().any(|c| (c.a.comp == jid && c.a.interface == "rotor") || (c.b.comp == jid && c.b.interface == "rotor")));

        // lock_joint sets motor_rot to Angle = 0
        merged.lock_joint(&mut proj, "Shoulder");
        assert_eq!(proj.comp(jid).unwrap().params.get("mode"), Some(&Value::Choice("Angle".into())));
    }
}
