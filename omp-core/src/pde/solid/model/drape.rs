//! `solid_drape`: kinematic (fishnet) draping of a woven ply over a hemisphere or a half cylinder, the
//! fibre angles and shear per surface element, and the draped laminate ABD matrices.

use super::{Checks, FieldMesh, Out, count, map_temp, nf, pos};
use crate::assemble::P;
use crate::comp::{AbdMatrix, LaminateLayup, PlyLayer, PlyMaterial, compute_abd};
use crate::library::{Cat, CompDef, Dim, ParamDef, boolean, choice, int, num, text};
use crate::pde::solid::drape::{DrapeOptions, TriSurface, draped_abd, drape, map_to_elements, sphere_fishnet_shear};
use std::f64::consts::PI;

const SURFACES: &[&str] = &["Hemisphere", "Half cylinder"];
const CYL: &[&str] = &["Half cylinder"];

pub(super) const NOTES: &str = "Kinematic draping of a woven fabric (pin-jointed net of inextensible warp and weft yarns, cell length d) \
over a surface: from a seed point, the warp and weft generators are laid along geodesic-like paths and every further node is placed at \
distance d from its two neighbours on the surface (fishnet algorithm, Mack & Taylor 1956; Van Der Weeën 1991). The shear angle γ = \
90° − angle(warp, weft) measures how much the fabric deforms in plane.\n\n\
• Hemisphere (radius R, seed at the pole): doubly curved, so the net must shear. On a sphere the continuum net satisfies \
(s f′)′ = cos f with s = K u v (K = 1/R², u, v the yarn lengths from the seed; Chebyshev net); the node shears are compared with it.\n\
• Half cylinder (radius R, length L, axis x, seed on the crest): developable, the fabric drapes without shear for any warp direction.\n\
• Per surface triangle: warp and weft angles from the reference direction (x projected on the triangle), shear, thickness factor \
1/cos γ (yarn volume conserved). A nominal layup (ply angles from the warp) becomes warp + θ (weft − warp)/90° per element, and its \
ABD matrix follows from classical lamination theory (the composite module). The most sheared element's ABD is reported next to the flat one.\n\
• Limits: kinematic only (no fabric stiffness, no friction with the tool); the net locks in reality beyond the locking angle \
(≈ 30–50° for most fabrics), shown here as larger shear.";

pub(super) fn def() -> CompDef {
    let (g_s, g_net, g_lam) = ("Surface", "Fabric net", "Laminate");
    let params: Vec<ParamDef> = vec![
        choice("surface", "Surface", g_s, SURFACES, "Hemisphere"),
        num("radius", "Radius R", g_s, "m", 0.1),
        num("length", "Cylinder length L", g_s, "m", 0.3).when("surface", CYL),
        int("n_lat", "Surface resolution", g_s, 60).help("Triangles along the meridian (hemisphere) or around the half circumference (cylinder)."),
        num("cell", "Yarn cell length d", g_net, "m", 0.00625),
        num("warp_angle", "Warp direction at the seed (from x)", g_net, "deg", 0.0),
        int("max_cells", "Maximum cells from the seed", g_net, 30),
        text("angles", "Ply angles from the warp (deg)", g_lam, "0, 90, 90, 0").help("Comma-separated, bottom to top."),
        num("t_ply", "Ply thickness", g_lam, "m", 0.25e-3),
        num("e1", "Ply E1", g_lam, "Pa", 147.0e9),
        num("e2", "Ply E2", g_lam, "Pa", 10.3e9),
        num("g12", "Ply G12", g_lam, "Pa", 7.0e9),
        num("nu12", "Ply ν12", g_lam, "-", 0.27),
        num("alpha1", "Ply longitudinal CTE α_1", g_lam, "1/K", -0.9e-6),
        num("alpha2", "Ply transverse CTE α_2", g_lam, "1/K", 27.0e-6),
        num("t_ref", "Reference temperature T_ref", g_lam, "K", 293.15),
        boolean("thickness_corr", "Thicken sheared plies (1/cos γ)", g_lam, true),
    ];
    CompDef {
        kind: super::DRAPE,
        name: "Fabric draping (fishnet) and draped laminate",
        dim: Dim::D3,
        cat: Cat::Flexible,
        also: &[],
        icon: "#",
        chrono: "native kinematic draping (fishnet), classical lamination theory",
        description: "Kinematic fishnet draping of a woven ply over a hemisphere or a half cylinder: shear angle and fibre directions per \
                      surface element, ply thickness change, and the ABD matrix of the draped layup per element. Checked against the \
                      Chebyshev-net solution on the sphere and zero shear on the developable cylinder. Wire 'part' to the mold/laminate FE part and 'thermal' to thermal BCs on the model map (also runs standalone).",
        interfaces: super::part_interfaces(),
        params,
    }
}

fn half_cylinder(r: f64, l: f64, n_c: usize, n_l: usize) -> TriSurface {
    let mut verts = Vec::with_capacity((n_c + 1) * (n_l + 1));
    for j in 0..=n_l {
        let x = -0.5 * l + l * j as f64 / n_l as f64;
        for i in 0..=n_c {
            let th = PI * i as f64 / n_c as f64;
            verts.push([x, r * th.cos(), r * th.sin()]);
        }
    }
    let id = |i: usize, j: usize| j * (n_c + 1) + i;
    let mut tris = Vec::with_capacity(2 * n_c * n_l);
    for j in 0..n_l {
        for i in 0..n_c {
            // outward normals (+radial)
            tris.push([id(i, j), id(i + 1, j + 1), id(i + 1, j)]);
            tris.push([id(i, j), id(i, j + 1), id(i + 1, j + 1)]);
        }
    }
    TriSurface::new(verts, tris)
}

fn parse_angles(s: &str) -> Result<Vec<f64>, String> {
    s.split([',', ';', ' '])
        .filter(|t| !t.trim().is_empty())
        .map(|t| t.trim().parse::<f64>().map_err(|_| format!("ply angle '{t}' is not a number")))
        .collect()
}

/// Classical Lamination Theory thermal force/moment resultants N^T [N/m], M^T [N] and free
/// laminate mid-plane thermal strain ε^0_T [-], curvature κ_T [1/m] for uniform ΔT = T − T_ref:
///   α_xy(θ) = [c² α1 + s² α2,  s² α1 + c² α2,  2 c s (α1 − α2)]ᵀ,
///   N^T = ΔT Σ_k Q̄_k α_xy,k (z_top − z_bot),   M^T = ½ ΔT Σ_k Q̄_k α_xy,k (z_top² − z_bot²),
///   [ε^0_T, κ_T]ᵀ = [A B; B D]⁻¹ [N^T, M^T]ᵀ.
fn clt_thermal(abd: &AbdMatrix, alpha1: f64, alpha2: f64, dt: f64) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
    let mut nt = [0.0f64; 3];
    let mut mt = [0.0f64; 3];
    if dt != 0.0 {
        for ply in &abd.plies {
            let rad = ply.angle_deg.to_radians();
            let (c, s) = (rad.cos(), rad.sin());
            let a_xy = [c * c * alpha1 + s * s * alpha2, s * s * alpha1 + c * c * alpha2, 2.0 * c * s * (alpha1 - alpha2)];
            let dz = ply.z_top - ply.z_bot;
            let dz2 = 0.5 * (ply.z_top * ply.z_top - ply.z_bot * ply.z_bot);
            for i in 0..3 {
                let qa = ply.q_bar[i][0] * a_xy[0] + ply.q_bar[i][1] * a_xy[1] + ply.q_bar[i][2] * a_xy[2];
                nt[i] += dt * qa * dz;
                mt[i] += dt * qa * dz2;
            }
        }
    }
    let rhs = [nt[0], nt[1], nt[2], mt[0], mt[1], mt[2]];
    let mut sol = [0.0f64; 6];
    for i in 0..6 {
        for j in 0..6 {
            sol[i] += abd.compliance[i][j] * rhs[j];
        }
    }
    (nt, mt, [sol[0], sol[1], sol[2]], [sol[3], sol[4], sol[5]])
}

pub(super) fn run(p: &P, out: &mut Out, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let r = pos(p, "radius")?;
    let n_lat = count(p, "n_lat", 4, 400)?;
    let cyl = p.choice("surface") == CYL[0];
    let surf = if cyl {
        let l = pos(p, "length")?;
        half_cylinder(r, l, n_lat, ((n_lat as f64 * l / (PI * r)).ceil() as usize).max(2))
    } else {
        TriSurface::hemisphere(r, n_lat, (n_lat * 8 / 3).max(8))
    };
    let d = pos(p, "cell")?;
    let wa = p.num("warp_angle")?.to_radians();
    let net = drape(&surf, &DrapeOptions { seed: [0.0, 0.0, r], warp_dir: [wa.cos(), wa.sin(), 0.0], cell: d, max_cells: count(p, "max_cells", 1, 1000)? })?;
    let els = map_to_elements(&net, &surf, [1.0, 0.0, 0.0]);
    let draped: Vec<_> = els.iter().filter(|e| e.draped).collect();
    let n = net.n as i64;
    let mut shears = Vec::new();
    for i in -n..=n {
        for j in -n..=n {
            if let Some(g) = net.shear(i, j) {
                shears.push(g.to_degrees());
            }
        }
    }
    let gmax = shears.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
    let gmean = shears.iter().map(|g| g.abs()).sum::<f64>() / shears.len().max(1) as f64;
    log(format!("{}: {} draped nodes, {} of {} surface triangles covered; max shear {gmax:.2}°", p.comp.name, net.n_draped(), draped.len(), els.len()));
    out.both("draped nodes", "-", net.n_draped() as f64);
    out.both("covered surface fraction", "-", draped.len() as f64 / els.len().max(1) as f64);
    out.both("max shear angle", "deg", gmax);
    out.both("mean shear angle", "deg", gmean);
    if !cyl {
        // Chebyshev-net continuum on the sphere: γ = f(K u v), interior nodes with K u v ≤ 1.2
        let arc = 2.0 * r * (d / (2.0 * r)).asin();
        let k = 1.0 / (r * r);
        let mut err = 0.0f64;
        let mut cnt = 0usize;
        let (mut xs, mut fe, mut th) = (Vec::new(), Vec::new(), Vec::new());
        for i in 1..=n {
            for j in 1..=n {
                let Some(g) = net.shear(i, j) else { continue };
                if net.node(i + 1, j).is_none() || net.node(i, j + 1).is_none() {
                    continue;
                }
                let s = k * (i as f64 * arc) * (j as f64 * arc);
                if s > 1.2 {
                    continue;
                }
                err = err.max((g - sphere_fishnet_shear(s)).abs());
                cnt += 1;
                if i == j {
                    xs.push(s);
                    fe.push(g.to_degrees());
                    th.push(sphere_fishnet_shear(s).to_degrees());
                }
            }
        }
        out.metric("max |γ − γ_Chebyshev| (K u v ≤ 1.2)", err.to_degrees(), "deg");
        out.metric("nodes compared with the Chebyshev net", cnt as f64, "-");
        out.curve("shear on the diagonal (net)", "K u v", "-", "deg", xs.clone(), fe);
        out.curve("shear on the diagonal (Chebyshev net)", "K u v", "-", "deg", xs, th);
    }
    // laminate
    let angles = parse_angles(&p.text("angles"))?;
    if angles.is_empty() {
        return Err(format!("{}: no ply angles", p.comp.name));
    }
    let mut mat = PlyMaterial::carbon_epoxy_as4_3501_6();
    mat.name = "ply".into();
    mat.e1 = pos(p, "e1")?;
    mat.e2 = pos(p, "e2")?;
    mat.g12 = pos(p, "g12")?;
    mat.nu12 = p.num("nu12")?;
    let tp = pos(p, "t_ply")?;
    let alpha1 = p.num("alpha1")?;
    let alpha2 = p.num("alpha2")?;
    let t_ref = pos(p, "t_ref")?;
    let t_op = map_temp(p).unwrap_or(t_ref);
    let dt = t_op - t_ref;
    let layup = LaminateLayup { layers: angles.iter().map(|&a| PlyLayer { thickness: tp, angle_deg: a, material: mat.clone() }).collect(), symmetric: false, offset: 0.0 };
    let flat = compute_abd(&layup)?;
    let (nt_flat, _, eps_flat, _) = clt_thermal(&flat, alpha1, alpha2, dt);
    out.metric("operating temperature", t_op, "K");
    out.both("N_Tx flat", "N/m", nt_flat[0]);
    out.both("thermal strain ε_Tx flat", "-", eps_flat[0]);
    let tc = p.boolean("thickness_corr");
    if let Some(worst) = draped.iter().copied().max_by(|a, b| a.shear_deg.abs().partial_cmp(&b.shear_deg.abs()).unwrap_or(std::cmp::Ordering::Equal)) {
        let dr = draped_abd(&layup, worst, tc)?;
        let (nt_dr, _, eps_dr, _) = clt_thermal(&dr, alpha1, alpha2, dt);
        out.metric("most sheared element: shear", worst.shear_deg, "deg");
        out.metric("most sheared element: warp angle", worst.warp_angle_deg, "deg");
        out.metric("most sheared element: weft angle", worst.weft_angle_deg, "deg");
        for (nm, fl, dv) in [("A11", flat.a[0][0], dr.a[0][0]), ("A22", flat.a[1][1], dr.a[1][1]), ("A12", flat.a[0][1], dr.a[0][1]), ("A66", flat.a[2][2], dr.a[2][2])] {
            out.metric(format!("{nm} flat"), fl, "N/m");
            out.metric(format!("{nm} draped (most sheared)"), dv, "N/m");
        }
        out.metric("laminate thickness flat", flat.total_thickness, "m");
        out.metric("laminate thickness draped (most sheared)", dr.total_thickness, "m");
        out.both("N_Tx draped (most sheared)", "N/m", nt_dr[0]);
        out.both("N_Txy draped (most sheared)", "N/m", nt_dr[2]);
        out.both("thermal strain ε_Tx draped (most sheared)", "-", eps_dr[0]);
        out.both("thermal shear γ_Txy draped (most sheared)", "-", eps_dr[2]);
    }
    // fields on the surface: element values averaged to the vertices (NaN where the fabric did not reach)
    let nv = surf.verts.len();
    let mut acc = vec![[0.0f64; 6]; nv];
    for (t, e) in els.iter().enumerate() {
        if !e.draped {
            continue;
        }
        let dr_e = draped_abd(&layup, e, tc).ok();
        let a11 = dr_e.as_ref().map(|x| x.a[0][0]).unwrap_or(f64::NAN);
        let n_tx = dr_e.as_ref().map(|x| clt_thermal(x, alpha1, alpha2, dt).0[0]).unwrap_or(f64::NAN);
        for &v in &surf.tris[t] {
            acc[v][0] += e.shear_deg;
            acc[v][1] += e.warp_angle_deg;
            acc[v][2] += e.thickness_factor;
            acc[v][3] += a11;
            acc[v][4] += n_tx;
            acc[v][5] += 1.0;
        }
    }
    let col = |k: usize| -> Vec<f64> { acc.iter().map(|a| if a[5] > 0.0 { a[k] / a[5] } else { f64::NAN }).collect() };
    let fm = FieldMesh {
        verts: surf.verts.iter().map(|q| [q[0] as f32, q[1] as f32, q[2] as f32]).collect(),
        tris: surf.tris.iter().map(|t| [t[0] as u32, t[1] as u32, t[2] as u32]).collect(),
        lines: vec![],
        points: vec![[0.0, 0.0, r as f32]],
    };
    out.fields(&fm, &[0.0], &[vec![nf("shear angle γ", "deg", col(0)), nf("warp angle", "deg", col(1)), nf("ply thickness factor", "-", col(2)), nf("A11 of the draped layup", "N/m", col(3)), nf("thermal resultant N_Tx", "N/m", col(4))]], "");
    Ok(())
}

pub(super) fn validate(p: &P, v: &mut Checks) {
    v.positive(p, &["radius", "cell", "t_ply", "e1", "e2", "g12", "n_lat", "max_cells"]);
    if p.choice("surface") == CYL[0] {
        v.positive(p, &["length"]);
    }
    let (r, d) = (p.num("radius").unwrap_or(1.0), p.num("cell").unwrap_or(0.0));
    if d > 0.5 * r {
        v.err("the yarn cell must be much shorter than the radius (d < R/2)".into());
    }
    let n_lat = p.int("n_lat").unwrap_or(0) as f64;
    if n_lat > 0.0 && PI * r / (2.0 * n_lat) > d {
        v.warn("the surface triangles are coarser than the yarn cell: refine the surface resolution".into());
    }
    if parse_angles(&p.text("angles")).map(|a| a.is_empty()).unwrap_or(true) {
        v.err("the ply angles must be a comma-separated list of numbers".into());
    }
}
