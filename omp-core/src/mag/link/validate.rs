use super::build::{is_reluctance_kind, magnetic_nets, parse_bh_fn, parse_regions_json};
use crate::fe::geom::Region;
use crate::issue::Issue;
use crate::library;
use crate::mag::materials::MagMaterial;
use crate::mag::{MU0, is_magnetic};
use crate::model::{FnSpec, Project, StudyKind};
use crate::params::P;
use std::collections::{BTreeMap, HashMap, HashSet};

// ===================================================================================================
// Validation Checks (called from validate.rs)
// ===================================================================================================

pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&crate::model::Component> = p.components.iter().filter(|c| is_magnetic(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let err = |out: &mut Vec<Issue>, c: Option<u32>, msg: String| {
        out.push(Issue { error: true, comp: c, conn: None, msg });
    };
    let warn = |out: &mut Vec<Issue>, c: Option<u32>, msg: String| {
        out.push(Issue { error: false, comp: c, conn: None, msg });
    };

    // Build magnetic net connectivity
    let nets = magnetic_nets(p);
    let net_of = &nets.net_of;
    let net_members = &nets.members;

    // Disallow mixing 0D reluctance components and FE domain pins on the same magnetic node
    for members in net_members {
        let has_fe_dom = members.iter().any(|(cid, _)| {
            p.comp(*cid).is_some_and(|c| {
                matches!(
                    c.kind.as_str(),
                    "mag_domain_2d"
                        | "mag_domain_axi"
                        | "mag_domain_3d"
                        | "mag_winding"
                        | "mag_magnet"
                        | "mag_motion_link"
                        | "mag_field_probe"
                )
            })
        });
        let has_0d = members.iter().any(|(cid, _)| p.comp(*cid).is_some_and(|c| is_reluctance_kind(&c.kind)));
        if has_fe_dom && has_0d {
            err(
                out,
                Some(members[0].0),
                "cannot mix 0D reluctance network pins and 2D/3D FE domain pins on the same Magnetic node".into(),
            );
        }
    }

    // Check every 0D island has at least one mag_ground
    let tier0: Vec<&crate::model::Component> = comps.iter().copied().filter(|c| is_reluctance_kind(&c.kind)).collect();
    if !tier0.is_empty() {
        let mut branch_nets: Vec<(usize, usize)> = vec![];
        for c in &tier0 {
            if c.kind != "mag_ground"
                && let (Some(&na), Some(&nb)) = (net_of.get(&(c.id, "a".into())), net_of.get(&(c.id, "b".into())))
            {
                branch_nets.push((na, nb));
            }
        }
        let islands = nets.join(branch_nets);
        // per island: its first reluctance component and whether it has a reference; reported in net order
        let mut has_ground: HashMap<usize, bool> = HashMap::new();
        let mut rep_comp: BTreeMap<usize, u32> = BTreeMap::new();
        for c in &tier0 {
            let iface = if c.kind == "mag_ground" { "m" } else { "a" };
            if let Some(&nid) = net_of.get(&(c.id, iface.into())) {
                let r = islands.of(nid);
                rep_comp.entry(r).or_insert(c.id);
                if c.kind == "mag_ground" {
                    has_ground.insert(r, true);
                }
            }
        }
        for (r, cid) in rep_comp {
            if !has_ground.get(&r).copied().unwrap_or(false) {
                err(out, Some(cid), "0D reluctance island has no Magnetic Reference (mag_ground)".into());
            }
        }
    }

    // Domain -> connected child components (windings, motion links, probes)
    let mut dom_children: HashMap<u32, Vec<&crate::model::Component>> = HashMap::new();
    for c in &comps {
        if matches!(c.kind.as_str(), "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d")
            && let Some(&nid) = net_of.get(&(c.id, "domain".into()))
            && let Some(members) = net_members.get(nid)
        {
            let kids = members.iter().filter(|(cid, _)| *cid != c.id).filter_map(|(cid, _)| p.comp(*cid)).collect();
            dom_children.insert(c.id, kids);
        }
    }

    // Per-component physical parameter and numerical-artifact checks
    let any_wired = |cid: u32, iface: &str| {
        p.connections
            .iter()
            .any(|x| (x.a.comp == cid && x.a.interface == iface) || (x.b.comp == cid && x.b.interface == iface))
    };
    for c in &comps {
        if matches!(c.kind.as_str(), "mag_winding" | "mag_magnet" | "mag_motion_link" | "mag_field_probe")
            && let Some(&nid) = net_of.get(&(c.id, "domain".into()))
            && let Some(members) = net_members.get(nid)
        {
            let doms: HashSet<u32> = members
                .iter()
                .filter_map(|(cid, _)| {
                    p.comp(*cid)
                        .filter(|x| matches!(x.kind.as_str(), "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d"))
                        .map(|x| x.id)
                })
                .collect();
            if doms.len() > 1 {
                err(out, Some(c.id), "is wired to more than one magnetic FE domain".into());
            }
        }
        if c.kind == "mag_motion_link" {
            let q = P { comp: c, project: p, case: 0 };
            let links_in_domain =
                net_of.get(&(c.id, "domain".into())).and_then(|nid| net_members.get(*nid)).map_or(1, |m| {
                    m.iter().filter(|(cid, _)| p.comp(*cid).is_some_and(|x| x.kind == "mag_motion_link")).count()
                });
            // The reaction goes to ground unless a stator is wired. Warn when the rotor body hangs on a joint or
            // connector whose other side is a movable body (a candidate free housing); a rotor whose bearing
            // goes to ground or to a fixed body is the normal case and stays quiet.
            let peers = |comp: u32, iface: &str| -> Vec<u32> {
                p.connections
                    .iter()
                    .filter_map(|x| {
                        if x.a.comp == comp && x.a.interface == iface {
                            Some(x.b.comp)
                        } else if x.b.comp == comp && x.b.interface == iface {
                            Some(x.a.comp)
                        } else {
                            None
                        }
                    })
                    .collect()
            };
            let movable_body = |id: u32| {
                p.comp(id).is_some_and(|x| x.kind == "body" && !(P { comp: x, project: p, case: 0 }.boolean("fixed")))
            };
            let free_housing_candidate =
                peers(c.id, "body").into_iter().filter(|r| p.comp(*r).is_some_and(|x| x.kind == "body")).any(|rotor| {
                    p.connections.iter().any(|x| {
                        let other = if x.a.comp == rotor {
                            &x.b
                        } else if x.b.comp == rotor {
                            &x.a
                        } else {
                            return false;
                        };
                        // `other` is an interface of a joint-like connector (interfaces A and B): look at its far side
                        let far = match other.interface.as_str() {
                            "A" => "B",
                            "B" => "A",
                            _ => return false,
                        };
                        p.comp(other.comp)
                            .is_some_and(|j| library::def(&j.kind).is_some_and(|d| d.cat == library::Cat::Connection))
                            && peers(other.comp, far).into_iter().any(|h| h != rotor && movable_body(h))
                    })
                });
            if q.choice("motion") == "Rotation"
                && free_housing_candidate
                && !any_wired(c.id, "stator_body")
                && !any_wired(c.id, "stator_shaft")
                && links_in_domain <= 1
            {
                warn(
                    out,
                    Some(c.id),
                    "applies the field torque to the rotor body only and the reaction goes to ground: a free housing receives no opposite torque. Wire the stator body to 'stator_body' (or the stator shaft to 'stator_shaft'), or wire 'stator_body' to a ground to confirm a fixed stator".into(),
                );
            }
        }
        let q = P { comp: c, project: p, case: 0 };
        match c.kind.as_str() {
            "mag_core" => {
                if q.num("length").unwrap_or(0.0) <= 0.0 || q.num("area").unwrap_or(0.0) <= 0.0 {
                    err(out, Some(c.id), "core length and area must be positive".into());
                }
                if let Ok(ks) = q.num("k_stack")
                    && (ks <= 0.0 || ks > 1.0)
                {
                    err(out, Some(c.id), "stacking factor k_stack must lie in (0, 1]".into());
                }
                if q.choice("material") == "Custom" {
                    let bh_spec = q.func("bh_curve");
                    if let Err(e) = parse_bh_fn(&bh_spec) {
                        err(out, Some(c.id), format!("invalid B-H curve: {e}"));
                    } else if let FnSpec::Table { pts } | FnSpec::File { pts, .. } = &bh_spec {
                        let mut spts: Vec<[f64; 2]> = pts
                            .iter()
                            .copied()
                            .filter(|[h, b]| h.is_finite() && b.is_finite() && *h >= 0.0 && *b >= 0.0)
                            .collect();
                        spts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
                        if spts.len() >= 2 {
                            let [h0, b0] = spts[spts.len() - 2];
                            let [h1, b1] = spts[spts.len() - 1];
                            if h1 > h0 {
                                let mu_r_end = ((b1 - b0) / (h1 - h0)) / MU0;
                                if mu_r_end > 50.0 {
                                    warn(
                                        out,
                                        Some(c.id),
                                        format!(
                                            "custom B-H table ends at H = {} A/m, B = {} T while still unsaturated (end slope μ_r ≈ {:.0}): a linear vacuum tail (slope μ₀) is appended above H_max, creating an artificial saturation knee; extend the table into saturation (e.g. H ≥ 50–100 kA/m)",
                                            crate::model::fmt_num(h1),
                                            crate::model::fmt_num(b1),
                                            mu_r_end
                                        ),
                                    );
                                }
                            }
                        }
                    }
                }
                if q.choice("loss_model") == "Jiles-Atherton" {
                    let ms = q.num("Ms").unwrap_or(0.0);
                    let a = q.num("a").unwrap_or(0.0);
                    let alpha_ja = q.num("alpha_ja").unwrap_or(0.0);
                    let c_ja = q.num("c_ja").unwrap_or(0.2);
                    if ms > 0.0 && a > 0.0 && alpha_ja > 0.0 {
                        let crit = alpha_ja * ms / (3.0 * a);
                        if crit >= 0.95 {
                            warn(
                                out,
                                Some(c.id),
                                format!(
                                    "Jiles–Atherton mean-field ratio α·M_s/(3a) = {:.2} ≥ 0.95 approaches or exceeds the singularity limit 1, making the anhysteretic curve multi-valued and causing clamped dM/dH jumps or solver divergence; lower α or M_s, or increase a",
                                    crit
                                ),
                            );
                        }
                    }
                    if !(0.0..1.0).contains(&c_ja) {
                        warn(
                            out,
                            Some(c.id),
                            format!(
                                "Jiles–Atherton reversibility c = {} is outside [0, 1) (clamped internally to [0, 0.9999]), distorting the reversible/irreversible magnetization split",
                                crate::model::fmt_num(c_ja)
                            ),
                        );
                    }
                }
            }
            "mag_reluctance" => {
                if any_wired(c.id, "shaft") && any_wired(c.id, "mech") {
                    err(
                        out,
                        Some(c.id),
                        "wire either 'shaft' or 'mech', not both (when both are wired, 'mech' is ignored)".into(),
                    );
                }
                if any_wired(c.id, "stator_shaft") && any_wired(c.id, "stator_body") {
                    err(out, Some(c.id), "wire either 'stator_shaft' or 'stator_body', not both".into());
                }
                if q.choice("model") == "Direct reluctance" {
                    if q.num("R_mag").unwrap_or(0.0) <= 0.0 {
                        err(out, Some(c.id), "reluctance R_mag must be positive".into());
                    }
                } else if q.num("gap").unwrap_or(0.0) <= 0.0 || q.num("area").unwrap_or(0.0) <= 0.0 {
                    err(out, Some(c.id), "air gap and pole area must be positive".into());
                }
            }
            "mag_winding" => {
                if q.num("turns").unwrap_or(0.0) <= 0.0 {
                    err(out, Some(c.id), "winding turns must be positive".into());
                }
                if q.choice("type") == "Solid conductor" && q.num("sigma").unwrap_or(0.0) <= 0.0 {
                    err(out, Some(c.id), "solid conductor winding requires positive conductivity σ > 0".into());
                }
            }
            "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d" => {
                let kids = dom_children.get(&c.id).map(Vec::as_slice).unwrap_or(&[]);
                let inline_regs = parse_regions_json(c, &q).ok();
                if c.kind == "mag_domain_axi"
                    && let Some(regs) = &inline_regs
                {
                    for ir in regs {
                        if let Ok(reg) = Region::new(&ir.features) {
                            let (lo, _) = reg.bbox();
                            if lo[0] < -1e-9 {
                                err(
                                    out,
                                    Some(c.id),
                                    format!("axisymmetric region '{}' has coordinates r = {:.4e} < 0", ir.name, lo[0]),
                                );
                            }
                        }
                    }
                }
                let solver_choice = q.choice("solver");
                let elem = q.choice("elem");
                let formulation = q.choice("formulation");
                if c.kind == "mag_domain_3d" {
                    if solver_choice.starts_with("Edge") && elem == "Tet10" {
                        err(
                            out,
                            Some(c.id),
                            "3D H(curl) edge elements currently require Tet4 elements (Tet10 is supported by Scalar potential)".into(),
                        );
                    }
                    // The two 3D solvers drive different winding shapes; the other shape would carry no current at all.
                    for k in kids.iter().filter(|k| k.kind == "mag_winding") {
                        let shape = P { comp: k, project: p, case: 0 }.choice("coil_shape");
                        let region_winding = shape == "Region / Mesh" || shape.is_empty();
                        if !solver_choice.starts_with("Edge") && region_winding {
                            err(
                                out,
                                Some(k.id),
                                format!(
                                    "winding '{}' is a Region / Mesh winding; Region / Mesh windings need the edge (vector potential) formulation in 3D \
                                     (set '3D solver' of '{}' to 'Edge elements (H(curl) A-V)', or use a Circular loop / Coaxial solenoid / Rect loop shape)",
                                    k.name, c.name
                                ),
                            );
                        } else if solver_choice.starts_with("Edge") && !region_winding {
                            err(
                                out,
                                Some(k.id),
                                format!(
                                    "winding '{}' has the analytic coil shape '{shape}', a Biot-Savart source of the scalar potential solver; \
                                     the edge solver drives only Region / Mesh windings (set the shape to 'Region / Mesh')",
                                    k.name
                                ),
                            );
                        }
                    }
                    if p.study.kind == StudyKind::Frequency && !solver_choice.starts_with("Edge") {
                        warn(
                            out,
                            Some(c.id),
                            "3D time-harmonic MQS requires solver \"Edge (A-V, H(curl))\"; Scalar potential domains are skipped in Frequency studies".into(),
                        );
                    }
                    if !solver_choice.starts_with("Edge")
                        && (p.study.kind == StudyKind::Transient || formulation == "Transient (MQS)")
                    {
                        let has_conductor = inline_regs.as_ref().is_some_and(|regs| {
                            regs.iter().any(|ir| {
                                let mat = MagMaterial::preset(&ir.material);
                                ir.sigma.unwrap_or(mat.sigma) > 1.0
                            })
                        }) || kids.iter().any(|k| {
                            k.kind == "mag_winding"
                                && P { comp: k, project: p, case: 0 }.choice("type") == "Solid conductor"
                        });
                        if has_conductor {
                            warn(
                                out,
                                Some(c.id),
                                "3D Scalar potential (φ_m/φ_r) is magnetostatic and omits σ·∂A/∂t eddy currents in conducting regions during Transient MQS; switch '3D solver' to 'Edge elements (H(curl) A-V)'".into(),
                            );
                        }
                    }
                    if solver_choice.starts_with("Edge")
                        && q.choice("gauge") == "Regularized"
                        && (p.study.kind == StudyKind::Static || formulation == "Magnetostatic")
                    {
                        warn(
                            out,
                            Some(c.id),
                            "pure 'Regularized' edge gauge without tree-cotree elimination adds an artificial Lorentz mass penalty ε_reg·ν₀·h⁻²·A that slightly perturbs static fields and worsens matrix conditioning; prefer 'Tree-cotree' (or 'Tree-cotree + reg' for disconnected non-conducting islands)".into(),
                        );
                    }
                }

                // Electromagnetic skin-depth resolution check (2D planar, 2D axi, 3D edge)
                let f_check = if p.study.kind == StudyKind::Frequency {
                    (c.kind != "mag_domain_3d" || solver_choice.starts_with("Edge"))
                        .then_some(p.study.f_max)
                        .filter(|f| *f > 0.0)
                } else if formulation == "Time-harmonic (MQS)" {
                    q.num("freq").ok().filter(|f| *f > 0.0)
                } else if p.study.kind == StudyKind::Transient && formulation == "Transient (MQS)" {
                    kids.iter()
                        .filter(|k| k.kind == "mag_winding" && !any_wired(k.id, "p") && !any_wired(k.id, "n"))
                        .filter_map(|k| match (P { comp: k, project: p, case: 0 }).func("i_src") {
                            FnSpec::Sine { freq, amp, .. } if freq > 0.0 && amp.abs() > 0.0 => Some(freq),
                            _ => None,
                        })
                        .fold(None, |a: Option<f64>, f| Some(a.map_or(f, |x| x.max(f))))
                } else {
                    None
                };
                if let (Some(freq), Ok(h)) = (f_check, q.num("size"))
                    && h > 0.0
                {
                    let is_quad = matches!(elem.as_str(), "Tri6" | "Tet10");
                    let factor_lim = if is_quad { 1.5 } else { 1.0 };
                    let mut worst: Option<(f64, String, f64, f64, f64)> = None;
                    let mut check_reg = |rname: String, sigma: f64, mu_r: f64| {
                        if sigma <= 1.0 || mu_r <= 0.0 {
                            return;
                        }
                        let delta = (1.0 / (std::f64::consts::PI * freq * MU0 * mu_r * sigma)).sqrt();
                        if h > factor_lim * delta {
                            let ratio = h / delta;
                            if worst.as_ref().is_none_or(|w| ratio > w.0) {
                                worst = Some((ratio, rname, delta, sigma, mu_r));
                            }
                        }
                    };
                    if let Some(regs) = &inline_regs {
                        for ir in regs {
                            let mat = MagMaterial::preset(&ir.material);
                            let sigma = ir.sigma.unwrap_or(mat.sigma);
                            let mu_r = mat.bh.mu_r_init().max(1.0);
                            check_reg(ir.name.clone(), sigma, mu_r);
                        }
                    }
                    for k in kids.iter().filter(|k| k.kind == "mag_winding") {
                        let wq = P { comp: k, project: p, case: 0 };
                        if wq.choice("type") == "Solid conductor"
                            && let Ok(sigma) = wq.num("sigma")
                        {
                            check_reg(k.name.clone(), sigma, 1.0);
                        }
                    }
                    if let Some((_, rname, delta, sigma, mu_r)) = worst {
                        let quad_hint = if !is_quad && c.kind != "mag_domain_3d" {
                            ", or switch to quadratic 'Tri6' elements"
                        } else {
                            ""
                        };
                        warn(
                            out,
                            Some(c.id),
                            format!(
                                "electromagnetic skin depth in '{}' is δ ≈ {} m at {} Hz (σ = {} S/m, μ_r ≈ {:.0}), smaller than target element size {} m ({elem}): under-resolved eddy-current skin layers cause spatial oscillations and biased eddy-loss / AC impedance results. Reduce 'Target element size' to ≤ {} m (≥ 2 elements per skin depth){quad_hint}",
                                rname,
                                crate::model::fmt_sci(delta),
                                crate::model::fmt_num(freq),
                                crate::model::fmt_sci(sigma),
                                mu_r,
                                crate::model::fmt_num(h),
                                crate::model::fmt_sci(0.5 * delta)
                            ),
                        );
                    }
                }

                // Potential probe: A_z is defined only in 2D planar and axisymmetric domains
                if c.kind == "mag_domain_3d" {
                    for k in kids.iter().filter(|k| k.kind == "mag_field_probe") {
                        let pq = P { comp: k, project: p, case: 0 };
                        if pq.choice("component") == "Az" {
                            err(
                                out,
                                Some(k.id),
                                "probe component 'Az' (vector potential) is defined only in 2D planar and axisymmetric magnetic domains: the 3D formulations have no unique A_z (the scalar-potential solver has no A, the edge solver's A depends on the gauge). Use Bx / By / Bz / |B| / |H| here".into(),
                            );
                        }
                    }
                }

                // 2D axisymmetric Tri3 on-axis probe accuracy
                if c.kind == "mag_domain_axi"
                    && elem == "Tri3"
                    && let Ok(h) = q.num("size")
                    && h > 0.0
                {
                    for k in kids.iter().filter(|k| k.kind == "mag_field_probe") {
                        let pq = P { comp: k, project: p, case: 0 };
                        if let Ok(pos) = pq.vec3("pos")
                            && pos[0].abs() < h
                        {
                            warn(
                                out,
                                Some(k.id),
                                "probe lies on or within one element of the symmetry axis r = 0 on a linear Tri3 axisymmetric domain: linear Tri3 cannot evaluate L'Hôpital's rule ∂²u/∂r²|_{r=0} and falls back to extrapolation for on-axis B_z. Switch the axisymmetric domain to quadratic 'Tri6' (or refine 'Target element size')".into(),
                            );
                        }
                    }
                }

                // 2D sliding-band circumferential resolution and disjoint mover-region check
                if c.kind == "mag_domain_2d" {
                    let mut seen_sliding_regs: HashMap<String, String> = HashMap::new();
                    for k in kids.iter().filter(|k| k.kind == "mag_motion_link") {
                        let mq = P { comp: k, project: p, case: 0 };
                        if !mq.boolean("sliding_band") {
                            continue;
                        }
                        let raw_r = {
                            let t = mq.text("rotor_region");
                            if t.trim().is_empty() { mq.text("region") } else { t }
                        };
                        for tok in raw_r.split(|ch: char| ch == ',' || ch == ';' || ch.is_whitespace()) {
                            let key = tok.trim().to_ascii_lowercase();
                            if key.is_empty() {
                                continue;
                            }
                            if let Some(prev) = seen_sliding_regs.insert(key.clone(), k.name.clone())
                                && prev != k.name
                            {
                                err(
                                    out,
                                    Some(k.id),
                                    format!(
                                        "sliding-band region '{}' is shared with '{}'; multiple sliding bands on one domain must have disjoint moving regions",
                                        key, prev
                                    ),
                                );
                            }
                        }
                        if let Ok(h) = q.num("size")
                            && h > 0.0
                            && let Ok(r_gap) = mq.num("gap_radius")
                            && r_gap > 0.0
                        {
                            let n_circ = std::f64::consts::TAU * r_gap / h;
                            if n_circ < 36.0 {
                                let dtheta = 360.0 / n_circ;
                                warn(
                                    out,
                                    Some(k.id),
                                    format!(
                                        "sliding-band mortar interface has only ~{:.0} elements around the air-gap circumference (2π·r_gap / size, angular step {:.1}°), causing artificial cogging-torque ripple and mortar interpolation error; reduce the domain 'Target element size' to ≤ {} m (≥ 60 elements around the gap) or use 'Tri6'",
                                        n_circ,
                                        dtheta,
                                        crate::model::fmt_sci(std::f64::consts::TAU * r_gap / 60.0)
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if p.study.kind == StudyKind::Modal {
        warn(
            out,
            None,
            "Modal study skips magnetics solves (except pre-stressed static Maxwell loads when pre-load is enabled)"
                .into(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::build::random_mag_project;
    use super::*;

    const ISLAND_TEXT: &str = "0D reluctance island has no Magnetic Reference (mag_ground)";

    /// Former island check, verbatim apart from returning the components it reports (in its own order).
    fn legacy_floating_islands(p: &Project) -> Vec<u32> {
        fn find_uf(p: &mut [usize], mut i: usize) -> usize {
            while p[i] != i {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        let comps: Vec<&crate::model::Component> = p.components.iter().filter(|c| is_magnetic(&c.kind)).collect();
        let mut keys = Vec::new();
        for c in &comps {
            for iface in library::interfaces_of(c) {
                if iface.domain == crate::comp_types::Domain::Magnetic {
                    keys.push((c.id, iface.name.clone()));
                }
            }
        }
        let idx: HashMap<(u32, String), usize> = keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
        let mut parent: Vec<usize> = (0..keys.len()).collect();
        for con in &p.connections {
            if let (Some(&ia), Some(&ib)) =
                (idx.get(&(con.a.comp, con.a.interface.clone())), idx.get(&(con.b.comp, con.b.interface.clone())))
            {
                let ra = find_uf(&mut parent, ia);
                let rb = find_uf(&mut parent, ib);
                parent[ra] = rb;
            }
        }
        let mut net_members: HashMap<usize, Vec<(u32, String)>> = HashMap::new();
        let mut net_of: HashMap<(u32, String), usize> = HashMap::new();
        for (i, k) in keys.iter().enumerate() {
            let r = find_uf(&mut parent, i);
            net_members.entry(r).or_default().push(k.clone());
            net_of.insert(k.clone(), r);
        }
        let tier0: Vec<&crate::model::Component> = comps
            .iter()
            .copied()
            .filter(|c| {
                matches!(
                    c.kind.as_str(),
                    "mag_ground" | "mag_mmf" | "mag_reluctance" | "mag_core" | "mag_pm" | "mag_flux_probe"
                )
            })
            .collect();
        let mut found = vec![];
        if !tier0.is_empty() {
            let mut net_ids: Vec<usize> = net_members.keys().copied().collect();
            net_ids.sort_unstable();
            let net_pos: HashMap<usize, usize> = net_ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
            let mut isl_p: Vec<usize> = (0..net_ids.len()).collect();
            for c in &tier0 {
                if c.kind != "mag_ground"
                    && let (Some(&na), Some(&nb)) = (net_of.get(&(c.id, "a".into())), net_of.get(&(c.id, "b".into())))
                {
                    let ra = find_uf(&mut isl_p, net_pos[&na]);
                    let rb = find_uf(&mut isl_p, net_pos[&nb]);
                    isl_p[ra] = rb;
                }
            }
            let mut has_ground: HashMap<usize, bool> = HashMap::new();
            let mut rep_comp: HashMap<usize, u32> = HashMap::new();
            for c in &tier0 {
                let iface = if c.kind == "mag_ground" { "m" } else { "a" };
                if let Some(&nid) = net_of.get(&(c.id, iface.into())) {
                    let r = find_uf(&mut isl_p, net_pos[&nid]);
                    rep_comp.entry(r).or_insert(c.id);
                    if c.kind == "mag_ground" {
                        has_ground.insert(r, true);
                    }
                }
            }
            for (r, cid) in rep_comp {
                if !has_ground.get(&r).copied().unwrap_or(false) {
                    found.push(cid);
                }
            }
        }
        found
    }

    #[test]
    fn island_check_reports_the_former_components_in_a_fixed_order() {
        let zero_d = ["mag_ground", "mag_mmf", "mag_reluctance", "mag_reluctance", "mag_core", "mag_pm", "mag_flux_probe"];
        let mut reported = 0;
        for seed in 0..400u64 {
            let p = random_mag_project(seed, &zero_d);
            let mut before = legacy_floating_islands(&p);
            let mut out = vec![];
            validate(&p, &mut out);
            let now: Vec<u32> = out.iter().filter(|i| i.msg == ISLAND_TEXT).filter_map(|i| i.comp).collect();
            let mut again = vec![];
            validate(&p, &mut again);
            let repeated: Vec<u32> = again.iter().filter(|i| i.msg == ISLAND_TEXT).filter_map(|i| i.comp).collect();
            assert_eq!(now, repeated, "seed {seed}: the order is fixed");
            let mut sorted = now.clone();
            before.sort_unstable();
            sorted.sort_unstable();
            assert_eq!(sorted, before, "seed {seed}");
            reported += now.len();
        }
        assert!(reported > 20, "{reported}");
    }
}
