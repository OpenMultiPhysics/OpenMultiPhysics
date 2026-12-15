//! `solid_rve`: effective elastic stiffness and thermal conductivity of a two-phase composite from a
//! periodic voxel RVE (fibres, spheres, layers), or of a short-fibre composite from the two-step
//! Mori–Tanaka / orientation-averaging model.

use super::{Checks, FieldMesh, Out, count, map_temp, nf, pos};
use crate::assemble::P;
use crate::library::{Cat, CompDef, Dim, ParamDef, choice, int, num};
use crate::pde::solid::mat::{C6, engineering_constants, inv6, iso3d};
use crate::pde::solid::micromech::{
    Closure, eshelby_spheroid, halpin_tsai, hashin_shtrikman, kg_from_enu, layered_stiffness, mori_tanaka, mori_tanaka_conductivity, rayleigh_square_array, rule_of_mixtures, short_fibre_stiffness,
};
use crate::pde::solid::rve::VoxelRve;
use std::f64::consts::PI;

const INCLUSIONS: &[&str] = &["Fibres (square array)", "Spheres (cubic array)", "Layers", "Short fibres (Mori-Tanaka, analytic)"];
const VOXEL: &[&str] = &["Fibres (square array)", "Spheres (cubic array)", "Layers"];
const SHORT: &[&str] = &["Short fibres (Mori-Tanaka, analytic)"];
const CLOSURES: &[&str] = &["Hybrid", "Linear", "Quadratic"];

pub(super) const NOTES: &str = "Effective properties of a two-phase composite (isotropic matrix and inclusion phases).\n\n\
• Voxel RVE (Fibres along x in a square array, Spheres in a simple cubic array, Layers normal to z): n³ hexahedral voxels take the \
phase of their centre; periodic displacement fluctuations by master–slave elimination; six unit macroscopic strains give the columns \
of C (volume-averaged stresses, Hill–Mandel), three unit temperature gradients give k (Suquet 1987; Michel, Moulinec & Suquet 1999). \
The inclusion boundary is a staircase: the voxel volume fraction is reported and used by the references.\n\
• References: fibres — E1 rule of mixtures, E2 Halpin–Tsai (ξ = 2) and Mori–Tanaka (lower estimate), transverse conductivity \
Rayleigh (1892); spheres — Hashin–Shtrikman bounds (1963) on the bulk and shear moduli, Mori–Tanaka = lower bound; layers — exact \
(Backus 1962) for stiffness and conductivity.\n\
• Short fibres (analytic): Mori–Tanaka unit cell of aligned spheroids of aspect ratio ℓ/d (Eshelby tensor, Mura 1987; Benveniste 1987), \
averaged over the orientation tensor a_ij (a11, a22, a33 = 1 − a11 − a22, principal axes x, y, z) with the linear, quadratic or \
hybrid closure for a_ijkl (Advani & Tucker 1987, 1990). Conductivity: Mori–Tanaka of aligned spheroids averaged the same way.\n\
• Results: C_ij (Voigt notation, engineering shear strains), engineering constants E1, E2, E3, G23, G13, G12, ν12, ν13, ν23, the \
conductivity tensor, the reference values and the voxel phase map of the mid cross-section.";

pub(super) fn def() -> CompDef {
    let (g_geo, g_ph) = ("Microstructure", "Phases");
    let params: Vec<ParamDef> = vec![
        choice("inclusion", "Inclusion", g_geo, INCLUSIONS, "Fibres (square array)"),
        num("vf", "Inclusion volume fraction", g_geo, "-", 0.5).help("Fibres ≤ 0.785, spheres ≤ 0.524 (touching inclusions)."),
        int("n_vox", "Voxels per edge", g_geo, 16).when("inclusion", VOXEL).help("n³ voxels, 3(n³) displacement unknowns: 16 → 12 k, 24 → 41 k DOFs. The staircase error of E2 falls about as 1/n."),
        num("aspect", "Fibre aspect ratio ℓ/d", g_geo, "-", 20.0).when("inclusion", SHORT),
        num("a11", "Orientation a11", g_geo, "-", 0.7).when("inclusion", SHORT),
        num("a22", "Orientation a22", g_geo, "-", 0.25).when("inclusion", SHORT),
        choice("closure", "Closure of a_ijkl", g_geo, CLOSURES, "Hybrid").when("inclusion", SHORT),
        num("em", "Matrix E", g_ph, "Pa", 3.5e9),
        num("num", "Matrix ν", g_ph, "-", 0.35),
        num("km", "Matrix conductivity", g_ph, "W/(m·K)", 0.2),
        num("alpha_m", "Matrix CTE α_m", g_ph, "1/K", 60.0e-6),
        num("ef", "Inclusion E", g_ph, "Pa", 72.0e9),
        num("nuf", "Inclusion ν", g_ph, "-", 0.22),
        num("kf", "Inclusion conductivity", g_ph, "W/(m·K)", 1.0),
        num("alpha_f", "Inclusion CTE α_f", g_ph, "1/K", 5.0e-6),
        num("t_ref", "Reference temperature T_ref", g_ph, "K", 293.15),
    ];
    CompDef {
        kind: super::RVE,
        name: "RVE homogenization (periodic voxels, Mori-Tanaka)",
        dim: Dim::D3,
        cat: Cat::Flexible,
        also: &[],
        icon: "RVE",
        chrono: "native periodic voxel FE homogenization",
        description: "Effective stiffness C (6 × 6) and conductivity k (3 × 3) of a two-phase composite from a periodic voxel RVE \
                      (fibres in a square array, spheres in a cubic array, layers), or of a short-fibre composite from Mori–Tanaka and \
                      orientation averaging. Engineering constants with rule-of-mixtures, Halpin–Tsai, Hashin–Shtrikman and Backus references. \
                      Wire 'part' to a composite FE part and 'thermal' to thermal BCs on the model map (also runs standalone).",
        interfaces: super::part_interfaces(),
        params,
    }
}

fn report_c(out: &mut Out, c: &C6) -> Result<(), String> {
    // Voigt indices 1…6 = 11, 22, 33, 23, 13, 12
    for i in 0..6 {
        for j in i..6 {
            if c[i][j].abs() > 1e-9 * c[0][0].abs() || i == j {
                out.metric(format!("C{}{}", i + 1, j + 1), c[i][j], "Pa");
            }
        }
    }
    let e = engineering_constants(c)?;
    out.both("E1", "Pa", e.e[0]);
    out.both("E2", "Pa", e.e[1]);
    out.both("E3", "Pa", e.e[2]);
    out.both("G23", "Pa", e.g[0]);
    out.both("G13", "Pa", e.g[1]);
    out.both("G12", "Pa", e.g[2]);
    out.both("ν12", "-", e.nu12);
    out.both("ν13", "-", e.nu13);
    out.both("ν23", "-", e.nu23);
    Ok(())
}

/// Exact two-phase effective CTE tensor (Voigt notation, [1/K]) by Levin's theorem (Levin 1967;
/// Rosen & Hashin 1970):
///   α_eff = α_m I_2 + ((α_f − α_m) / (1/(3 K_f) − 1/(3 K_m))) · (S_eff I_2 − I_2 / (3 K_m))
/// where S_eff = C_eff⁻¹ and I_2 = [1, 1, 1, 0, 0, 0]ᵀ.
#[allow(clippy::too_many_arguments)]
fn report_thermal(out: &mut Out, c: &C6, em: f64, num_: f64, am: f64, ef: f64, nuf: f64, af: f64, vf: f64, t_op: f64, dt: f64) -> Result<(), String> {
    let s = inv6(c)?;
    let km_bulk = em / (3.0 * (1.0 - 2.0 * num_));
    let kf_bulk = ef / (3.0 * (1.0 - 2.0 * nuf));
    let cm_vol = 1.0 / (3.0 * km_bulk);
    let cf_vol = 1.0 / (3.0 * kf_bulk);
    let denom = cf_vol - cm_vol;
    let mut alpha_eff = [0.0f64; 6];
    if denom.abs() > 1e-15 * cm_vol.abs().max(1e-30) {
        let ratio = (af - am) / denom;
        for i in 0..6 {
            let s_i = s[i][0] + s[i][1] + s[i][2];
            let id = if i < 3 { 1.0 } else { 0.0 };
            alpha_eff[i] = am * id + ratio * (s_i - cm_vol * id);
        }
    } else {
        let a_mix = (1.0 - vf) * am + vf * af;
        alpha_eff[0] = a_mix;
        alpha_eff[1] = a_mix;
        alpha_eff[2] = a_mix;
    }
    let mut sigma_th = [0.0f64; 6];
    for i in 0..6 {
        let mut sum = 0.0;
        for j in 0..6 {
            sum += c[i][j] * alpha_eff[j];
        }
        sigma_th[i] = -sum * dt;
    }
    out.metric("operating temperature", t_op, "K");
    out.both("effective CTE α1", "1/K", alpha_eff[0]);
    out.both("effective CTE α2", "1/K", alpha_eff[1]);
    out.both("effective CTE α3", "1/K", alpha_eff[2]);
    out.both("thermal strain ε_th1", "-", alpha_eff[0] * dt);
    out.both("thermal strain ε_th2", "-", alpha_eff[1] * dt);
    out.both("thermal strain ε_th3", "-", alpha_eff[2] * dt);
    out.both("clamped thermal stress σ_th1", "Pa", sigma_th[0]);
    out.both("clamped thermal stress σ_th2", "Pa", sigma_th[1]);
    Ok(())
}

pub(super) fn run(p: &P, out: &mut Out, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let (em, num_, km) = (pos(p, "em")?, p.num("num")?, pos(p, "km")?);
    let (ef, nuf, kf) = (pos(p, "ef")?, p.num("nuf")?, pos(p, "kf")?);
    let (am, af) = (p.num("alpha_m")?, p.num("alpha_f")?);
    let t_ref = pos(p, "t_ref")?;
    let t_op = map_temp(p).unwrap_or(t_ref);
    let dt = t_op - t_ref;
    let vf_t = p.num("vf")?;
    let (cm, cf) = (iso3d(em, num_), iso3d(ef, nuf));
    let inc = p.choice("inclusion");
    if inc == SHORT[0] {
        let (a11, a22) = (p.num("a11")?, p.num("a22")?);
        let a33 = 1.0 - a11 - a22;
        if a11 < 0.0 || a22 < 0.0 || a33 < -1e-12 {
            return Err(format!("{}: the orientation tensor needs a11, a22 ≥ 0 and a11 + a22 ≤ 1", p.comp.name));
        }
        let a2 = [[a11, 0.0, 0.0], [0.0, a22, 0.0], [0.0, 0.0, a33.max(0.0)]];
        let cl = match p.choice("closure").as_str() {
            "Linear" => Closure::Linear,
            "Quadratic" => Closure::Quadratic,
            _ => Closure::Hybrid,
        };
        let aspect = pos(p, "aspect")?;
        let c = short_fibre_stiffness(em, num_, ef, nuf, vf_t, aspect, &a2, cl)?;
        let ud = mori_tanaka(&cm, &cf, vf_t, &eshelby_spheroid(num_, aspect))?;
        let eud = engineering_constants(&ud)?;
        log(format!("{}: short fibres ℓ/d = {aspect}, v_f = {vf_t}, a = diag({a11}, {a22}, {:.3}); aligned E1 = {:.4e} Pa", p.comp.name, a33, eud.e[0]));
        out.metric("aligned unit cell E1 (Mori-Tanaka)", eud.e[0], "Pa");
        out.metric("aligned unit cell E2 (Mori-Tanaka)", eud.e[1], "Pa");
        out.metric("volume fraction", vf_t, "-");
        report_c(out, &c)?;
        report_thermal(out, &c, em, num_, am, ef, nuf, af, vf_t, t_op, dt)?;
        let kmt = mori_tanaka_conductivity(km, kf, vf_t, aspect);
        // orientation average of the transversely isotropic conductivity: k = k_T I + (k_A − k_T) a
        let kd = [kmt[1] + (kmt[0] - kmt[1]) * a11, kmt[1] + (kmt[0] - kmt[1]) * a22, kmt[1] + (kmt[0] - kmt[1]) * a33.max(0.0)];
        out.both("k11", "W/(m·K)", kd[0]);
        out.both("k22", "W/(m·K)", kd[1]);
        out.both("k33", "W/(m·K)", kd[2]);
        return Ok(());
    }
    let n = count(p, "n_vox", 2, 64)?;
    let size = 1.0f64;
    let rve = match inc.as_str() {
        "Spheres (cubic array)" => {
            let r = (3.0 * vf_t / (4.0 * PI)).cbrt() * size;
            VoxelRve::from_indicator(n, size, 1, &move |x| ((x[0] - 0.5).powi(2) + (x[1] - 0.5).powi(2) + (x[2] - 0.5).powi(2)).sqrt() < r)
        }
        "Layers" => VoxelRve::from_indicator(n, size, 1, &move |x| x[2] < vf_t * size),
        _ => {
            let r = (vf_t / PI).sqrt() * size;
            VoxelRve::from_indicator(n, size, 1, &move |x| (x[1] - 0.5).hypot(x[2] - 0.5) < r)
        }
    };
    let res = rve.homogenize(&cm, &cf, km, kf)?;
    let vf = res.vf;
    log(format!("{}: {n}³ voxels, {} DOFs, voxel volume fraction {vf:.4} (target {vf_t})", p.comp.name, res.n_dof));
    out.both("volume fraction (voxels)", "-", vf);
    report_c(out, &res.c)?;
    report_thermal(out, &res.c, em, num_, am, ef, nuf, af, vf, t_op, dt)?;
    for (i, nm) in ["k11", "k22", "k33"].iter().enumerate() {
        out.both(nm, "W/(m·K)", res.k[i][i]);
    }
    let eng = engineering_constants(&res.c)?;
    match inc.as_str() {
        "Spheres (cubic array)" => {
            let (k1, g1) = kg_from_enu(em, num_);
            let (k2, g2) = kg_from_enu(ef, nuf);
            let ((klo, glo), (khi, ghi)) = hashin_shtrikman(k1, g1, 1.0 - vf, k2, g2);
            // effective bulk modulus of the cubic RVE: K = (C11 + C22 + C33 + 2 (C12 + C13 + C23)) / 9
            let c = &res.c;
            let kfe = (c[0][0] + c[1][1] + c[2][2] + 2.0 * (c[0][1] + c[0][2] + c[1][2])) / 9.0;
            out.metric("bulk modulus K (RVE)", kfe, "Pa");
            out.metric("HS lower bound K", klo, "Pa");
            out.metric("HS upper bound K", khi, "Pa");
            out.metric("HS lower bound G", glo, "Pa");
            out.metric("HS upper bound G", ghi, "Pa");
            let mt = engineering_constants(&mori_tanaka(&cm, &cf, vf, &eshelby_spheroid(num_, 1.0))?)?;
            out.metric("E Mori-Tanaka (spheres)", mt.e[0], "Pa");
        }
        "Layers" => {
            let exact = layered_stiffness(&[cm, cf], &[1.0 - vf, vf], 2)?;
            let mut err = 0.0f64;
            for i in 0..6 {
                for j in 0..6 {
                    err = err.max((res.c[i][j] - exact[i][j]).abs() / exact[0][0]);
                }
            }
            out.metric("max |C − C_Backus| / C11", err, "-");
            out.metric("k_in-plane rule of mixtures", rule_of_mixtures(kf, km, vf), "W/(m·K)");
            out.metric("k_normal series", 1.0 / (vf / kf + (1.0 - vf) / km), "W/(m·K)");
        }
        _ => {
            let e1 = rule_of_mixtures(ef, em, vf);
            let e2_ht = halpin_tsai(ef, em, vf, 2.0);
            let mt = engineering_constants(&mori_tanaka(&cm, &cf, vf, &eshelby_spheroid(num_, 1.0e6))?)?;
            out.metric("E1 rule of mixtures", e1, "Pa");
            out.metric("E1 deviation from the rule of mixtures", eng.e[0] / e1 - 1.0, "-");
            out.metric("E2 Halpin-Tsai (ξ = 2)", e2_ht, "Pa");
            out.metric("E2 deviation from Halpin-Tsai", eng.e[1] / e2_ht - 1.0, "-");
            out.metric("E2 Mori-Tanaka (lower estimate)", mt.e[1], "Pa");
            out.metric("k11 rule of mixtures", rule_of_mixtures(kf, km, vf), "W/(m·K)");
            let kr = rayleigh_square_array(km, kf, vf);
            out.metric("k22 Rayleigh square array", kr, "W/(m·K)");
            out.metric("k22 deviation from Rayleigh", res.k[1][1] / kr - 1.0, "-");
        }
    }
    // phase map of the mid cross-section (fibres: y-z plane at x = ½; spheres and layers: x-z plane at y = ½)
    let fibres = inc == VOXEL[0];
    let (verts, tris, vals) = phase_slice(&rve, n, fibres);
    let fm = FieldMesh { verts, tris, lines: vec![], points: vec![] };
    out.fields(&fm, &[0.0], &[vec![nf("inclusion phase (mid section)", "-", vals)]], "");
    Ok(())
}

/// Vertices, triangles and vertex-averaged phase of the mid section of the voxel grid.
fn phase_slice(rve: &VoxelRve, n: usize, fibres: bool) -> (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<f64>) {
    let h = rve.size / n as f64;
    let m = n / 2;
    let frac = |i: usize, j: usize| -> f64 {
        // voxel index (ix, iy, iz) of the section cell (i, j)
        let (ix, iy, iz) = if fibres { (m, i, j) } else { (i, m, j) };
        rve.frac[ix + n * (iy + n * iz)]
    };
    let mut verts = Vec::with_capacity((n + 1) * (n + 1));
    let mut vals = Vec::with_capacity((n + 1) * (n + 1));
    for j in 0..=n {
        for i in 0..=n {
            let (u, v) = (i as f64 * h, j as f64 * h);
            verts.push(if fibres { [0.5 * rve.size as f32, u as f32, v as f32] } else { [u as f32, 0.5 * rve.size as f32, v as f32] });
            let mut s = 0.0;
            let mut c = 0.0;
            for (a, b) in [(i.wrapping_sub(1), j.wrapping_sub(1)), (i, j.wrapping_sub(1)), (i.wrapping_sub(1), j), (i, j)] {
                if a < n && b < n {
                    s += frac(a, b);
                    c += 1.0;
                }
            }
            vals.push(s / c);
        }
    }
    let mut tris = Vec::with_capacity(2 * n * n);
    for j in 0..n {
        for i in 0..n {
            let a = (j * (n + 1) + i) as u32;
            let b = a + 1;
            let c = a + (n + 1) as u32;
            let d = c + 1;
            tris.push([a, b, d]);
            tris.push([a, d, c]);
        }
    }
    (verts, tris, vals)
}

pub(super) fn validate(p: &P, v: &mut Checks) {
    v.positive(p, &["em", "km", "ef", "kf", "vf"]);
    v.range(p, "num", -0.99, 0.499);
    v.range(p, "nuf", -0.99, 0.499);
    let vf = p.num("vf").unwrap_or(0.0);
    match p.choice("inclusion").as_str() {
        "Fibres (square array)" if vf > PI / 4.0 => v.err("fibres in a square array touch above v_f = π/4 = 0.785".into()),
        "Spheres (cubic array)" if vf > PI / 6.0 => v.err("spheres in a cubic array touch above v_f = π/6 = 0.524".into()),
        "Layers" if vf >= 1.0 => v.err("the layer fraction must be below 1".into()),
        "Short fibres (Mori-Tanaka, analytic)" => {
            v.positive(p, &["aspect"]);
            if vf > 0.4 {
                v.warn("Mori–Tanaka is calibrated for moderate fibre fractions (v_f ≲ 0.4 for short fibres)".into());
            }
            let (a, b) = (p.num("a11").unwrap_or(0.0), p.num("a22").unwrap_or(0.0));
            if a < 0.0 || b < 0.0 || a + b > 1.0 + 1e-12 {
                v.err("the orientation tensor needs a11, a22 ≥ 0 and a11 + a22 ≤ 1".into());
            }
        }
        _ => {}
    }
    if VOXEL.contains(&p.choice("inclusion").as_str()) {
        let n = p.int("n_vox").unwrap_or(0);
        if n < 4 {
            v.err("at least 4 voxels per edge are needed".into());
        } else if n > 40 {
            v.warn(format!("{n}³ voxels: {} DOFs, the direct solve may take long", 3 * n * n * n));
        }
    }
}
