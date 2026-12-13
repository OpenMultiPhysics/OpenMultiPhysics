//! `solid_contact_2d`: mortar contact between two plane bodies with non-matching meshes: a cylinder
//! pressed on a block (Hertz line contact), or a block pressed on a base and dragged until it slides
//! (Coulomb friction), with frictional heating and thermal contact conductance.

use super::{Checks, FieldMesh, NodeField, Out, PLANES, count, iso, nf, plane, plane_fields, pos};
use crate::assemble::P;
use crate::library::{Cat, CompDef, Dim, ParamDef, boolean, choice, int, num};
use crate::pde::solid::contact::{ContactMode, ContactOptions, ContactState, LmBasis, Mortar2d, cmy_conductance, effusivity_partition, solve_contact};
use crate::pde::solid::mesh2d::{BlendOptions, ElemKind, Mesh2d, graded, uniform};
use crate::pde::solid::solid2d::{Conduction2d, Solid2d, fix_nodes, residual, solve_dirichlet};
use std::f64::consts::PI;

const CONFIGS: &[&str] = &["Cylinder on block (Hertz)", "Block on block (sliding)"];
const HERTZ: &[&str] = &["Cylinder on block (Hertz)"];
const SLIDE: &[&str] = &["Block on block (sliding)"];
const MODES: &[&str] = &["Frictionless", "Coulomb friction", "Tied (bonded)"];
const COULOMB: &[&str] = &["Coulomb friction"];
const BASES: &[&str] = &["Standard", "Dual"];
const TCC: &[&str] = &["None (bodies insulated from each other)", "Constant conductance", "Cooper-Mikic-Yovanovich (pressure dependent)"];
const TCC_CONST: &[&str] = &["Constant conductance"];
const TCC_CMY: &[&str] = &["Cooper-Mikic-Yovanovich (pressure dependent)"];
const PARTITION: &[&str] = &["Effusivity ratio (Blok)", "Given fraction"];
const PART_GIVEN: &[&str] = &["Given fraction"];
const TRUE: &[&str] = &["true"];

pub(super) const NOTES: &str = "Segment-to-segment mortar contact of two plane bodies with non-matching meshes (small deformation), solved \
by the primal-dual active set (semi-smooth Newton) method: frictionless, Coulomb friction or tied (bonded) interfaces; standard or dual \
Lagrange multipliers (Wohlmuth 2000; Popp et al. 2009; Hüeber, Stadler & Wohlmuth 2008).\n\n\
• Cylinder on block (Hertz): a quarter cylinder of radius R pressed by the approach δ of its centre line onto a block 4R × 4R (symmetry \
on x = 0). Reference: Hertz line contact, a = √(4 P R / (π E*)), p0 = 2 P / (π a), 1/E* = (1 − ν1²)/E1 + (1 − ν2²)/E2 \
(Johnson 1985, Contact Mechanics, §4.2), with P the FE contact force per unit thickness.\n\
• Block on block (sliding): an upper block (width L, height H1) pressed by p onto a base (L × H2) and dragged by the tangential \
displacement δ_t of its top face. In full slip the Coulomb law gives T = μ N. Sliding at the speed v generates the frictional power \
Q = μ p v per unit area (Q = μ N v in total), split between the bodies by the fraction f (effusivity ratio e1 / (e1 + e2), \
e = √(k ρ c_p), Blok 1937, or a given value); the interface also conducts heat by the contact conductance h (constant, or \
Cooper–Mikic–Yovanovich h = 1.25 k_s (m/σ)(p/H_c)^0.95 from the local contact pressure). The top of the block and the bottom of \
the base are held at the sink temperature. Energy balance: the heat leaving through these faces equals Q.\n\
• Results: contact force, contact half-width / pressure peak (Hertz), tangential force, frictional power, heat to each body, interface \
temperatures; curves of the contact pressure (and traction) along the interface; fields of displacement, stresses and temperature.";

pub(super) fn def() -> CompDef {
    let (g_cfg, g_mat, g_ct, g_th, g_mesh) = ("Configuration", "Materials", "Contact", "Frictional heating and conduction", "Mesh");
    let params: Vec<ParamDef> = vec![
        choice("config", "Configuration", g_cfg, CONFIGS, "Cylinder on block (Hertz)"),
        num("radius", "Cylinder radius R", g_cfg, "m", 0.01).when("config", HERTZ),
        num("approach", "Approach δ of the cylinder", g_cfg, "m", 1.0e-4).when("config", HERTZ).help("Prescribed downward displacement of the cylinder centre line."),
        num("width", "Block width L", g_cfg, "m", 1.0).when("config", SLIDE),
        num("h_top", "Upper block height H1", g_cfg, "m", 0.5).when("config", SLIDE),
        num("h_base", "Base height H2", g_cfg, "m", 0.5).when("config", SLIDE),
        num("pressure", "Pressure p on the upper block", g_cfg, "Pa", 2.0e6).when("config", SLIDE),
        num("drag", "Tangential drag δ_t of the top face", g_cfg, "m", 5.0e-3).when("config", SLIDE).help("Large enough for full slip: δ_t ≫ μ p H1 / G."),
        num("e1", "E of body 1 (cylinder / upper block)", g_mat, "Pa", 210.0e9),
        num("nu1", "ν of body 1", g_mat, "-", 0.3),
        num("e2", "E of body 2 (block / base)", g_mat, "Pa", 210.0e9),
        num("nu2", "ν of body 2", g_mat, "-", 0.3),
        choice("plane", "Plane state", g_mat, PLANES, "Plane strain"),
        num("thickness", "Thickness", g_mat, "m", 1.0),
        choice("mode", "Interface", g_ct, MODES, "Frictionless"),
        num("mu", "Friction coefficient μ", g_ct, "-", 0.3).when("mode", COULOMB),
        choice("basis", "Lagrange multiplier basis", g_ct, BASES, "Standard").help("Standard: robust default. Dual (biorthogonal): localized constraints, same accuracy on the patch test."),
        boolean("thermal", "Frictional heating and conduction", g_th, false).when("config", SLIDE),
        num("speed", "Sliding speed v", g_th, "m/s", 0.005).when("thermal", TRUE).when("config", SLIDE),
        num("k1", "Conductivity of body 1", g_th, "W/(m·K)", 50.0).when("thermal", TRUE).when("config", SLIDE),
        num("rho1", "Density of body 1", g_th, "kg/m³", 7850.0).when("thermal", TRUE).when("config", SLIDE),
        num("cp1", "Specific heat of body 1", g_th, "J/(kg·K)", 460.0).when("thermal", TRUE).when("config", SLIDE),
        num("k2", "Conductivity of body 2", g_th, "W/(m·K)", 60.0).when("thermal", TRUE).when("config", SLIDE),
        num("rho2", "Density of body 2", g_th, "kg/m³", 8800.0).when("thermal", TRUE).when("config", SLIDE),
        num("cp2", "Specific heat of body 2", g_th, "J/(kg·K)", 380.0).when("thermal", TRUE).when("config", SLIDE),
        choice("partition", "Heat partition", g_th, PARTITION, "Effusivity ratio (Blok)").when("thermal", TRUE).when("config", SLIDE),
        num("f_upper", "Fraction into body 1", g_th, "-", 0.5).when("partition", PART_GIVEN).when("thermal", TRUE).when("config", SLIDE),
        choice("tcc", "Contact conductance", g_th, TCC, "Constant conductance").when("thermal", TRUE).when("config", SLIDE),
        num("h_c", "Conductance h", g_th, "W/(m²·K)", 5.0e4).when("tcc", TCC_CONST).when("thermal", TRUE).when("config", SLIDE),
        num("slope", "Mean asperity slope m", g_th, "-", 0.1).when("tcc", TCC_CMY).when("thermal", TRUE).when("config", SLIDE),
        num("roughness", "RMS roughness σ", g_th, "m", 1.0e-6).when("tcc", TCC_CMY).when("thermal", TRUE).when("config", SLIDE),
        num("hardness", "Microhardness H_c", g_th, "Pa", 1.0e9).when("tcc", TCC_CMY).when("thermal", TRUE).when("config", SLIDE),
        num("t_sink", "Sink temperature (outer faces)", g_th, "K", 300.0).when("thermal", TRUE).when("config", SLIDE),
        int("n_mesh", "Mesh density", g_mesh, 60).help("Hertz: elements along the contact arc and the block edge (60: a ≈ 2–3 elements per half-width at δ = R/100). Sliding: elements across the base (the upper block gets 1.4× as many, non-matching)."),
    ];
    CompDef {
        kind: super::CONTACT,
        name: "Contact 2D (mortar, friction, thermal contact)",
        dim: Dim::D2,
        cat: Cat::Flexible,
        also: &[],
        icon: "⊓",
        chrono: "native mortar contact (primal-dual active set)",
        description: "Mortar segment-to-segment contact of two plane bodies on non-matching meshes: frictionless, Coulomb friction or tied, \
                      solved by the primal-dual active set method. Cylinder on block (checked against Hertz) or a block sliding on a base, \
                      with frictional heating μ p v split between the bodies and thermal contact conductance (constant or \
                      Cooper–Mikic–Yovanovich). Wire 'part' to FE solid/shell parts and 'thermal' to thermal sink BCs on the model map (also runs standalone).",
        interfaces: super::part_interfaces(),
        params,
    }
}

fn mode(p: &P) -> Result<ContactMode, String> {
    Ok(match p.choice("mode").as_str() {
        "Coulomb friction" => {
            let mu = p.num("mu")?.max(0.0);
            if mu > 0.0 { ContactMode::Coulomb(mu) } else { ContactMode::Frictionless }
        }
        "Tied (bonded)" => ContactMode::Tied,
        _ => ContactMode::Frictionless,
    })
}

fn basis(p: &P) -> LmBasis {
    if p.choice("basis") == BASES[1] { LmBasis::Dual } else { LmBasis::Standard }
}

pub(super) fn run(p: &P, out: &mut Out, log: &mut dyn FnMut(String)) -> Result<(), String> {
    if p.choice("config") == SLIDE[0] { sliding(p, out, log) } else { hertz(p, out, log) }
}

/// Contact pressure and traction along the slave chain as curves (x of the slave nodes).
fn interface_curves(out: &mut Out, m: &Mesh2d, slave: &[usize], st: &ContactState) {
    let xs: Vec<f64> = slave.iter().map(|&n| m.nodes[n][0]).collect();
    let mut idx: Vec<usize> = (0..slave.len()).collect();
    idx.sort_by(|&a, &b| xs[a].partial_cmp(&xs[b]).unwrap_or(std::cmp::Ordering::Equal));
    out.curve("contact pressure", "x", "m", "Pa", idx.iter().map(|&j| xs[j]).collect(), idx.iter().map(|&j| st.lambda_n[j]).collect());
    if st.lambda_t.iter().any(|v| *v != 0.0) {
        out.curve("tangential contact traction", "x", "m", "Pa", idx.iter().map(|&j| xs[j]).collect(), idx.iter().map(|&j| st.lambda_t[j]).collect());
    }
}

fn hertz(p: &P, out: &mut Out, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let r = pos(p, "radius")?;
    let delta = pos(p, "approach")?;
    let t = pos(p, "thickness")?;
    let (d1, e1, nu1) = iso(p, "e1", "nu1")?;
    let (d2, e2, nu2) = iso(p, "e2", "nu2")?;
    let n = count(p, "n_mesh", 8, 400)?;
    let ts = graded(0.0, 1.0, n, 1.06);
    let mut rhos: Vec<f64> = graded(1.0, 0.0, (n * 7 / 12).max(4), 1.12);
    rhos.reverse();
    let centre = [0.0, r];
    let inner = move |_s: f64| centre;
    let outer = move |s: f64| {
        let th = -PI / 2.0 + s * PI / 2.0;
        [r * th.cos(), r + r * th.sin()]
    };
    let mut mesh = Mesh2d::blended(&inner, &outer, &ts, &rhos, ElemKind::Q4, BlendOptions { collapse_inner: true, ..Default::default() });
    let ne_cyl = mesh.elems.len();
    let xs = graded(0.0, 4.0 * r, n, 1.08);
    let mut ys = graded(0.0, -4.0 * r, n, 1.08);
    ys.reverse();
    let mut block = Mesh2d::tensor(&xs, &ys, ElemKind::Q4);
    block.mat = vec![1; block.elems.len()];
    mesh.append(&block);
    let on_arc = |q: [f64; 2]| (q[0].hypot(q[1] - r) - r).abs() < 1e-9 * r;
    let slave_edges: Vec<_> = mesh.edges_where(on_arc).into_iter().filter(|ed| ed.elem < ne_cyl).collect();
    let master_edges: Vec<_> = mesh.edges_where(|q| q[1].abs() < 1e-14 * r.max(1.0)).into_iter().filter(|ed| ed.elem >= ne_cyl).collect();
    let slave = mesh.edge_chain(&slave_edges)?;
    let master = mesh.edge_chain(&master_edges)?;
    let solid = Solid2d::new(mesh, vec![d1, d2], t);
    let m = &solid.mesh;
    let mortar = Mortar2d::new(&m.nodes, &slave, &master, basis(p), t, 4, 0.2 * r)?;
    let mut in_cyl = vec![false; m.n_nodes()];
    for e in &m.elems[..ne_cyl] {
        for &nd in e {
            in_cyl[nd] = true;
        }
    }
    let mut fixed = Vec::new();
    for nd in 0..m.n_nodes() {
        let q = m.nodes[nd];
        if in_cyl[nd] {
            if (q[1] - r).abs() < 1e-12 * r.max(1.0) {
                fixed.push((2 * nd + 1, -delta));
            }
            if q[0].abs() < 1e-12 * r.max(1.0) {
                fixed.push((2 * nd, 0.0));
            }
        } else {
            if q[0].abs() < 1e-12 * r.max(1.0) {
                fixed.push((2 * nd, 0.0));
            }
            if (q[1] + 4.0 * r).abs() < 1e-12 * r.max(1.0) {
                fixed.extend(fix_nodes(&[nd], Some(1), 0.0));
            }
        }
    }
    fixed.sort_by_key(|f| f.0);
    fixed.dedup_by_key(|f| f.0);
    let st = solve_contact(solid.ndof(), &solid.stiffness(), &vec![0.0; solid.ndof()], &fixed, &mortar, mode(p)?, None, ContactOptions::default())?;
    // symmetric half: the full contact force per unit thickness is twice the quarter model's
    let p_line = 2.0 * st.normal_force(&mortar) / t;
    let e_star = 1.0 / ((1.0 - nu1 * nu1) / e1 + (1.0 - nu2 * nu2) / e2);
    let a = (4.0 * p_line * r / (PI * e_star)).sqrt();
    let p0 = 2.0 * p_line / (PI * a);
    let p0_fe = st.lambda_n.iter().cloned().fold(0.0f64, f64::max);
    let a_fe = (0..slave.len()).filter(|&j| st.active[j]).map(|j| m.nodes[slave[j]][0]).fold(0.0f64, f64::max);
    log(format!(
        "{}: {} DOFs, {} PDAS iterations; P = {:.4e} N/m, a = {:.4e} m (Hertz {:.4e}), p0 = {:.4e} Pa (Hertz {:.4e}, {:+.2} %)",
        p.comp.name,
        solid.ndof(),
        st.iterations,
        p_line,
        a_fe,
        a,
        p0_fe,
        p0,
        100.0 * (p0_fe / p0 - 1.0)
    ));
    out.both("contact force per unit thickness", "N/m", p_line);
    out.both("contact force", "N", p_line * t);
    out.both("peak contact pressure", "Pa", p0_fe);
    out.both("contact half-width (last active node)", "m", a_fe);
    out.metric("Hertz peak pressure p0", p0, "Pa");
    out.metric("Hertz half-width a", a, "m");
    out.metric("peak pressure deviation from Hertz", p0_fe / p0 - 1.0, "-");
    out.metric("active-set iterations", st.iterations as f64, "-");
    interface_curves(out, m, &slave, &st);
    let xs: Vec<f64> = (0..=50).map(|i| a * i as f64 / 50.0).collect();
    let hz: Vec<f64> = xs.iter().map(|x| p0 * (1.0 - (x / a).powi(2)).max(0.0).sqrt()).collect();
    out.curve("Hertz pressure p0 √(1 − x²/a²)", "x", "m", "Pa", xs, hz);
    let fm = FieldMesh::from_mesh2d(m);
    let mut fr = plane_fields(&solid, &st.u, plane(p), 0.5 * (nu1 + nu2));
    fr.push(nf("body", "-", (0..m.n_nodes()).map(|i| if in_cyl[i] { 1.0 } else { 2.0 }).collect()));
    out.fields(&fm, &[0.0], &[fr], "");
    Ok(())
}

fn sliding(p: &P, out: &mut Out, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let (l, h1, h2) = (pos(p, "width")?, pos(p, "h_top")?, pos(p, "h_base")?);
    let pr = pos(p, "pressure")?;
    let drag = p.num("drag")?;
    let t = pos(p, "thickness")?;
    let (d1, _e1, nu1) = iso(p, "e1", "nu1")?;
    let (d2, _e2, nu2) = iso(p, "e2", "nu2")?;
    let n = count(p, "n_mesh", 2, 400)?;
    let nb = n;
    let nt = (n * 7).div_ceil(5).max(nb + 1);
    let lower = Mesh2d::tensor(&uniform(0.0, l, nb), &uniform(0.0, h2, ((nb as f64 * h2 / l).round() as usize).max(1)), ElemKind::Q4);
    let mut upper = Mesh2d::tensor(&uniform(0.0, l, nt), &uniform(h2, h2 + h1, ((nt as f64 * h1 / l).round() as usize).max(1)), ElemKind::Q4);
    upper.mat = vec![1; upper.elems.len()];
    let nl = lower.elems.len();
    let mut mesh = lower;
    mesh.append(&upper);
    let tol = 1e-12 * (h1 + h2);
    let at = |y: f64| move |q: [f64; 2]| (q[1] - y).abs() < tol;
    let slave = mesh.edge_chain(&mesh.edges_where(at(h2)).into_iter().filter(|e| e.elem >= nl).collect::<Vec<_>>())?;
    let master = mesh.edge_chain(&mesh.edges_where(at(h2)).into_iter().filter(|e| e.elem < nl).collect::<Vec<_>>())?;
    let solid = Solid2d::new(mesh.clone(), vec![d2, d1], t);
    let mortar = Mortar2d::new(&mesh.nodes, &slave, &master, basis(p), t, 4, f64::INFINITY)?;
    let k = solid.stiffness();
    let f = solid.edge_load(&mesh.edges_where(at(h1 + h2)), &|_, _| [0.0, -pr]);
    let bottom = fix_nodes(&mesh.nodes_where(at(0.0)), None, 0.0);
    let top = mesh.nodes_where(at(h1 + h2));
    let md = mode(p)?;
    let opt = ContactOptions::default();
    let mut fixed = bottom.clone();
    fixed.extend(fix_nodes(&top, Some(0), 0.0));
    let s1 = solve_contact(solid.ndof(), &k, &f, &fixed, &mortar, md, None, opt)?;
    let mut fixed = bottom;
    fixed.extend(fix_nodes(&top, Some(0), drag));
    let st = solve_contact(solid.ndof(), &k, &f, &fixed, &mortar, md, Some(&s1), opt)?;
    let nf_ = st.normal_force(&mortar);
    let tf = st.tangential_force(&mortar);
    let n_act = st.active.iter().filter(|a| **a).count();
    let n_slip = (0..slave.len()).filter(|&j| st.active[j] && !st.stick[j]).count();
    log(format!("{}: {} DOFs; N = {:.4e} N, T = {:.4e} N, T/N = {:.5}; {n_act} of {} slave nodes in contact, {n_slip} slipping; {} + {} PDAS iterations", p.comp.name, solid.ndof(), nf_, tf, tf.abs() / nf_.max(1e-300), slave.len(), s1.iterations, st.iterations));
    out.both("normal contact force N", "N", nf_);
    out.both("tangential contact force T", "N", tf.abs());
    out.both("T / N", "-", tf.abs() / nf_.max(1e-300));
    out.both("slipping nodes", "-", n_slip as f64);
    out.metric("nodes in contact", n_act as f64, "-");
    interface_curves(out, &mesh, &slave, &st);
    let fm = FieldMesh::from_mesh2d(&mesh);
    let mut fr: Vec<NodeField> = plane_fields(&solid, &st.u, plane(p), 0.5 * (nu1 + nu2));
    if p.boolean("thermal") {
        let v = p.num("speed")?.abs();
        let (k1, k2) = (pos(p, "k1")?, pos(p, "k2")?);
        let fs = if p.choice("partition") == PART_GIVEN[0] { p.num("f_upper")?.clamp(0.0, 1.0) } else { effusivity_partition(k1, pos(p, "rho1")?, pos(p, "cp1")?, k2, pos(p, "rho2")?, pos(p, "cp2")?) };
        let nn = mesh.n_nodes();
        let (qn, q_tot) = mortar.frictional_heat(&st.lambda_t, &|_| v, fs, nn);
        let cond = Conduction2d::new(mesh.clone(), &[k2, k1], t);
        let mut a = cond.matrix();
        let tcc = p.choice("tcc");
        if tcc == TCC_CONST[0] {
            let h = pos(p, "h_c")?;
            a.extend(mortar.conductance(&|_, _| h, None));
        } else if tcc == TCC_CMY[0] {
            let ks = 2.0 * k1 * k2 / (k1 + k2);
            let (sl, sg, hc) = (pos(p, "slope")?, pos(p, "roughness")?, pos(p, "hardness")?);
            a.extend(mortar.conductance(&|pp, _| cmy_conductance(ks, sl, sg, hc, 0.0, pp), Some(&st.lambda_n)));
        }
        let mut t_sink = p.num("t_sink")?;
        if !crate::validate::analysis_map::is_param_driven(p.comp, "t_sink")
            && !crate::validate::analysis_map::has_explicit_param(p.comp, "t_sink")
            && let Some(tv) = super::map_temp(p)
        {
            t_sink = tv;
        }
        let bot_n = mesh.nodes_where(at(0.0));
        let top_n = mesh.nodes_where(at(h1 + h2));
        let mut fix: Vec<(usize, f64)> = bot_n.iter().map(|&i| (i, t_sink)).collect();
        fix.extend(top_n.iter().map(|&i| (i, t_sink)));
        let temp = solve_dirichlet(nn, &a, &qn, &fix, true)?;
        let r = residual(nn, &a, &temp, &qn);
        let q_base: f64 = -bot_n.iter().map(|&i| r[i]).sum::<f64>();
        let q_top: f64 = -top_n.iter().map(|&i| r[i]).sum::<f64>();
        let t_slave = slave.iter().map(|&i| temp[i]).fold(f64::MIN, f64::max);
        let t_master = master.iter().map(|&i| temp[i]).fold(f64::MIN, f64::max);
        let mu_nv = match md {
            ContactMode::Coulomb(mu) => mu * v * nf_,
            _ => 0.0,
        };
        log(format!("{}: frictional power {:.4e} W (μ v N = {:.4e} W), f into body 1 = {fs:.4}; heat out through the top {:.4e} W, the bottom {:.4e} W", p.comp.name, q_tot, mu_nv, q_top, q_base));
        out.both("frictional power Q", "W", q_tot);
        out.metric("μ v N", mu_nv, "W");
        out.metric("heat partition into body 1", fs, "-");
        out.both("heat out through the block top", "W", q_top);
        out.both("heat out through the base bottom", "W", q_base);
        out.metric("energy balance (heat out − Q) / Q", if q_tot > 0.0 { (q_top + q_base - q_tot) / q_tot } else { 0.0 }, "-");
        out.both("max interface temperature (body 1)", "K", t_slave);
        out.both("max interface temperature (body 2)", "K", t_master);
        let xs: Vec<f64> = slave.iter().map(|&n| mesh.nodes[n][0]).collect();
        let mut idx: Vec<usize> = (0..slave.len()).collect();
        idx.sort_by(|&a, &b| xs[a].partial_cmp(&xs[b]).unwrap_or(std::cmp::Ordering::Equal));
        out.curve("interface temperature (body 1)", "x", "m", "K", idx.iter().map(|&j| xs[j]).collect(), idx.iter().map(|&j| temp[slave[j]]).collect());
        fr.push(nf("temperature T", "K", temp));
    }
    out.fields(&fm, &[0.0], &[fr], "");
    Ok(())
}

pub(super) fn validate(p: &P, v: &mut Checks) {
    v.positive(p, &["e1", "e2", "thickness", "n_mesh"]);
    v.range(p, "nu1", -0.99, 0.499);
    v.range(p, "nu2", -0.99, 0.499);
    if p.choice("mode") == COULOMB[0] {
        v.range(p, "mu", 0.0, 10.0);
    }
    if p.choice("config") == SLIDE[0] {
        v.positive(p, &["width", "h_top", "h_base", "pressure"]);
        if p.boolean("thermal") {
            v.positive(p, &["k1", "k2", "rho1", "rho2", "cp1", "cp2"]);
            if p.choice("mode") != COULOMB[0] {
                v.warn("frictional heating needs Coulomb friction: without it no heat is generated".into());
            }
            match p.choice("tcc").as_str() {
                x if x == TCC_CONST[0] => v.positive(p, &["h_c"]),
                x if x == TCC_CMY[0] => v.positive(p, &["slope", "roughness", "hardness"]),
                _ => {}
            }
            if p.choice("partition") == PART_GIVEN[0] {
                v.range(p, "f_upper", 0.0, 1.0);
            }
        }
    } else {
        v.positive(p, &["radius", "approach"]);
        if p.num("approach").unwrap_or(0.0) > 0.05 * p.num("radius").unwrap_or(1.0) {
            v.warn("an approach above 5 % of the radius leaves the small-deformation range of Hertz theory".into());
        }
        if p.choice("mode") == "Tied (bonded)" {
            v.err("a tied (bonded) interface closes every initial gap within the search band, which pulls the curved \
                   surface flat: use Frictionless or Coulomb friction for the Hertz contact, Tied for Block on block"
                .into());
        }
    }
}
