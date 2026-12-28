//! Harmonic response of a clamped rectangular plate (SDLV124), harmonic axial and bending response
//! of a straight hollow pipe (SHLL101), and Rayleigh-damped transient step response of a
//! clamped-clamped beam (SDLS123).
//!
//! Note on Rayleigh damping conventions: OpenMultiPhysics uses `C = ray_alpha * M + beta * K`
//! (`ray_alpha` [1/s] mass-proportional, `beta` [s] stiffness-proportional), which is the opposite
//! symbol naming from Code_Aster's `AMOR_ALPHA` (stiffness [s]) / `AMOR_BETA` (mass [1/s]).
//!
//! 1. **Clamped rectangular steel plate under harmonic pressure (SDLV124 / Mindlin plate theory)**:
//!    - `0.35 x 0.25 x 0.01 m` plate, `E = 180 GPa`, `nu = 0.3`, `rho = 7800 kg/m^3`,
//!      `ray_alpha = 0.001 1/s`, `beta = 3.0e-5 s` (`loss_factor = 0`), all 4 side faces clamped,
//!      uniform harmonic pressure `p = 1.0e5 Pa` on `z = 0`.
//!    - Mindlin-Reissner clamped rectangular plate Ritz reference (`kappa = pi^2/12`, `t/b = 0.04`):
//!      fundamental frequency `f_11 = 1019.05 Hz` (Kirchhoff `1033.98 Hz`), static/quasi-static
//!      center deflection `w_z(center) = 5.0158e-5 m` (Timoshenko & Woinowsky-Krieger, *Theory of
//!      Plates and Shells*, Table 35 Kirchhoff `4.9010e-5 m` + 2.3 % transverse shear).
//!    - At `f = 1500 Hz` (above `f_11`, mass-dominated regime): Mindlin center amplitude
//!      `|w_z(center)| = 4.8183e-5 m` (Kirchhoff `4.9216e-5 m`) with ~169 deg phase inversion from
//!      the quasi-static response, and off-center surface bending displacement `|u_x(E)|` at
//!      `E = (0.1575, 0.125, 0.0)` in `[5.0e-7, 1.1e-6] m` (Mindlin `6.77e-7 m`, 3D solid shear
//!      and Poisson clamping up to `~9.0e-7 m`, vs zero at the symmetric center).
//!
//! 2. **Straight hollow circular pipe under harmonic axial & bending tip loads (SHLL101)**:
//!    - `R_o = 0.0925 m`, `R_i = 0.08638 m`, `L = 10.0 m`, `E = 165.8 GPa`, `nu = 0.3`,
//!      `rho = 13404.106 kg/m^3` (`A = 3.439245e-3 m^2`, `I = 1.377224e-5 m^4`), clamped at `x = 0`,
//!      harmonic tip force `F_x = 3000 N` (axial) or `F_y = 3000 N` (bending) at `f = 10.0 Hz`,
//!      undamped (`beta = 0`) and stiffness-damped (`beta = 0.001 s`, `ray_alpha = 0`, `loss_factor = 0`).
//!    - Closed-form 1D axial wave equation (`E_eff = E * (1 + i * omega * beta)`,
//!      `k = sqrt(rho * omega^2 / E_eff)`, `u(L) = F_0 * tan(k * L) / (E_eff * A * k)`):
//!      - Undamped: `u_x = +5.31776e-5 + 0 i m`,
//!      - Damped (`beta = 0.001 s`): `u_x = +5.29640e-5 - 3.36376e-6 i m`.
//!    - Closed-form Euler-Bernoulli cantilever harmonic solution
//!      (`lam = (rho * A * omega^2 / (E_eff * I))^(1/4)`,
//!      `w(L) = F_0 / (E_eff * I * lam^3) * (sin(lam*L)*cosh(lam*L) - cos(lam*L)*sinh(lam*L)) / (1 + cos(lam*L)*cosh(lam*L))`):
//!      - Undamped: `u_y = -2.11654e-2 + 0 i m`,
//!      - Damped (`beta = 0.001 s`): `u_y = -2.10189e-2 - 1.82363e-3 i m`.
//!
//! 3. **Clamped-clamped beam under step pressure with Rayleigh damping (SDLS123)**:
//!    - `10.0 x 1.0 x 1.0 m` solid beam, `E = 35 GPa`, `nu = 0.22`, `rho = 2500 kg/m^3`,
//!      `ray_alpha = 20.06 1/s`, `beta = 6.69e-5 s` (`zeta_1 ~= 0.0496` at `f_1 ~= 38.5 Hz`,
//!      envelope decay time constant `tau ~= 0.0834 s`), both ends fixed, step pressure
//!      `p = 1.0e5 Pa` (`q = 1.0e5 N/m`) ramped over `1e-4 s` on the top face `z = 1.0 m`.
//!    - Exact clamped-clamped midspan static deflection: Euler-Bernoulli `q*L^4/(384*E*I) = 8.9286e-4 m`
//!      plus Timoshenko shear `q*L^2/(8*kappa*G*A) = 1.0300e-4 m` (`kappa = 10(1+nu)/(12+11nu)`),
//!      total `delta_timo = 9.9586e-4 m`. Verifies underdamped step overshoot, exponential decay,
//!      and steady-state convergence to `delta_timo`.

use crate::common::*;
use std::f64::consts::{PI, TAU};

/// Minimal complex helper (avoids extra crate dependency in the integration test).
#[derive(Clone, Copy)]
struct C64(f64, f64);

impl C64 {
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: Self) -> Self {
        let d = o.0 * o.0 + o.1 * o.1;
        Self((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }
    fn abs(self) -> f64 {
        self.0.hypot(self.1)
    }
    fn sqrt(self) -> Self {
        let r = self.abs().sqrt();
        let th = 0.5 * self.1.atan2(self.0);
        Self(r * th.cos(), r * th.sin())
    }
    fn sin(self) -> Self {
        Self(self.0.sin() * self.1.cosh(), self.0.cos() * self.1.sinh())
    }
    fn cos(self) -> Self {
        Self(self.0.cos() * self.1.cosh(), -self.0.sin() * self.1.sinh())
    }
    fn tan(self) -> Self {
        self.sin().div(self.cos())
    }
    fn sinh(self) -> Self {
        Self(self.0.sinh() * self.1.cos(), self.0.cosh() * self.1.sin())
    }
    fn cosh(self) -> Self {
        Self(self.0.cosh() * self.1.cos(), self.0.sinh() * self.1.sin())
    }
}

/// Writes a structured Cartesian box `Hexa 20` (Gmsh v2 type 17) mesh on `[0, lx] x [0, ly] x [0, lz]`.
fn write_box_hex20(path: &str, lx: f64, ly: f64, lz: f64, nx: usize, ny: usize, nz: usize) {
    let (na, nb, nc) = (2 * nx, 2 * ny, 2 * nz);
    let nid = |a: usize, b: usize, c: usize| (a * (nb + 1) + b) * (nc + 1) + c + 1;
    let n_nodes = (na + 1) * (nb + 1) * (nc + 1);
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n_nodes}\n");
    for a in 0..=na {
        let x = lx * a as f64 / na as f64;
        for b in 0..=nb {
            let y = ly * b as f64 / nb as f64;
            for c in 0..=nc {
                let z = lz * c as f64 / nc as f64;
                s += &format!("{} {:.15e} {:.15e} {:.15e}\n", nid(a, b, c), x, y, z);
            }
        }
    }
    s += "$EndNodes\n";
    let corner = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
    let mid = |p: [usize; 3], q: [usize; 3]| [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
    let edges = [(0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 7), (5, 6), (6, 7)];
    let mut elems: Vec<[usize; 20]> = Vec::with_capacity(nx * ny * nz);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let cell: Vec<[usize; 3]> =
                    corner.iter().map(|d| [2 * (i + d[0]), 2 * (j + d[1]), 2 * (k + d[2])]).collect();
                let mut ids = [0usize; 20];
                for (m, p) in cell.iter().enumerate() {
                    ids[m] = nid(p[0], p[1], p[2]);
                }
                for (m, &(p, q)) in edges.iter().enumerate() {
                    let mp = mid(cell[p], cell[q]);
                    ids[8 + m] = nid(mp[0], mp[1], mp[2]);
                }
                elems.push(ids);
            }
        }
    }
    s += &format!("$Elements\n{}\n", elems.len());
    for (idx, e) in elems.iter().enumerate() {
        let joined = e.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ");
        s += &format!("{} 17 2 0 1 {joined}\n", idx + 1);
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write box hex20 mesh");
}

/// Looks up `(amplitude, phase_deg)` at frequency index `k` from a `Frequency` study result.
fn spectrum_amp_phase(r: &CaseResult, comp: &str, base_name: &str, k: usize) -> (f64, f64) {
    let amp_name = format!("{base_name} amplitude");
    let phase_name = format!("{base_name} phase");
    let amp = r
        .spectra
        .iter()
        .find(|s| s.comp == comp && s.name == amp_name)
        .unwrap_or_else(|| panic!("missing spectrum {comp}:{amp_name}"))
        .data[k];
    let phase = r
        .spectra
        .iter()
        .find(|s| s.comp == comp && s.name == phase_name)
        .unwrap_or_else(|| panic!("missing spectrum {comp}:{phase_name}"))
        .data[k];
    (amp, phase)
}

#[test]
fn harmonic_clamped_rectangular_plate() {
    let (a, b_dim, t, e, nu, rho, p_amp) = (0.35f64, 0.25f64, 0.01f64, 180.0e9f64, 0.3f64, 7800.0f64, 1.0e5f64);
    let path = std::env::temp_dir()
        .join(format!("omp_paving_stone_harmonic_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    // nx = 20, ny = 16, nz = 2 puts exact nodes at both center (0.175, 0.125, 0) and point E (0.1575, 0.125, 0).
    write_box_hex20(&path, a, b_dim, t, 20, 16, 2);

    let mut bld = B::new("harmonic clamped plate", "");
    let plate = bld.add(
        "fe_solid",
        "Plate",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa 20 (corotational)")),
            ("E", n(e)),
            ("nu", n(nu)),
            ("rho", n(rho)),
            // Rayleigh damping: C = ray_alpha * M + beta * K (SDLV124: mass 0.001 1/s, stiffness 3e-5 s).
            ("ray_alpha", n(0.001)),
            ("beta", n(3.0e-5)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        plate,
        FePart {
            dim: PartDim::Solid,
            features: vec![union(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("x1", [a, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("y1", [0.0, b_dim, 0.0], [0.0, 1.0, 0.0]),
                plane_area("bottom", [0.0; 3], [0.0, 0.0, 1.0]),
                near_area("center", [0.5 * a, 0.5 * b_dim, 0.0]),
                near_area("point_e", [0.45 * a, 0.5 * b_dim, 0.0]),
            ],
        },
    );
    for (k, side) in ["x0", "x1", "y0", "y1"].iter().enumerate() {
        bld.fix(plate, side, 100.0, 50.0 + 50.0 * k as f32);
    }
    let pr = bld.add("pressure", "HarmonicPress", 500.0, 100.0, &[("p", n(p_amp)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", plate, "bottom");

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Frequency;
    prj.study.gravity = [0.0; 3];
    prj.study.f_min = 10.0;
    prj.study.f_max = 1500.0;
    prj.study.n_freq = 2; // evaluates exactly [10.0 Hz, 1500.0 Hz]
    prj.study.freq_log = false;
    prj.study.loss_factor = 0.0;
    let r = run(&prj, 0);
    let _ = std::fs::remove_file(&path);

    let (wz_c_10, ph_c_10) = spectrum_amp_phase(&r, "Plate", "center displacement z", 0);
    let (wz_c_1500, ph_c_1500) = spectrum_amp_phase(&r, "Plate", "center displacement z", 1);
    let (ux_e_1500, _) = spectrum_amp_phase(&r, "Plate", "point_e displacement x", 1);

    // 1. Quasi-static limit (10 Hz << f_11 ~= 1019 Hz) vs Mindlin-Reissner clamped plate 5.0158e-5 m.
    // 5 % tolerance: single-layer 3D Hex20 clamped edge vs 2D Mindlin plate boundary condition.
    assert_rel_below(wz_c_10, 5.0158e-5, 0.05, "clamped plate quasi-static center |w_z| at 10 Hz");

    // 2. Above fundamental resonance (1500 Hz > f_11 ~= 1019 Hz) vs Mindlin Ritz 4.8183e-5 m.
    // 8 % tolerance: dynamic amplification at f/f_11 ~= 1.47 magnifies 1-2 % 3D edge stiffening by ~2-3x.
    assert_rel_below(wz_c_1500, 4.8183e-5, 0.08, "clamped plate harmonic center |w_z| at 1500 Hz");

    // 3. Phase inversion across f_11 (10 Hz in-phase, 1500 Hz mass-dominated near opposite phase).
    let dphi = (ph_c_1500 - ph_c_10).to_radians();
    assert!(
        dphi.cos() < -0.8,
        "expected phase inversion across f_11 ~= 1019 Hz: phase(10 Hz) = {ph_c_10:.1} deg, phase(1500 Hz) = {ph_c_1500:.1} deg"
    );

    // 4. Off-center surface bending-induced horizontal displacement at E = (0.1575, 0.125, 0.0).
    // Mindlin plate gives 6.77e-7 m and 3D solid shear/clamping gives up to ~9.04e-7 m (SDLV124).
    assert!(
        (5.0e-7..=1.1e-6).contains(&ux_e_1500),
        "point E horizontal amplitude |u_x| = {ux_e_1500:.4e} m outside physical range [5.0e-7, 1.1e-6] m"
    );
    // By symmetry the center node has negligible x-displacement (spectrum may be omitted if < 1e-300).
    let ux_c_1500 = r
        .spectra
        .iter()
        .find(|s| s.comp == "Plate" && s.name == "center displacement x amplitude")
        .map(|s| s.data[1])
        .unwrap_or(0.0);
    assert_abs_below(ux_c_1500, 0.0, 1e-10, "center x-displacement must vanish by symmetry");
}

/// Writes a closed hollow circular pipe `Hexa 20` (Gmsh v2 type 17) mesh along the +X axis
/// (`x in [0, l]`, `r in [ri, ro]`) with right-handed element orientation (`e_r x e_theta = +e_x`).
fn write_hollow_pipe_x_hex20(path: &str, ri: f64, ro: f64, l: f64, nr: usize, nt: usize, nx: usize) {
    let (na, nb, nc) = (2 * nr, 2 * nt, 2 * nx);
    let nid = |a: usize, b: usize, c: usize| (a * nb + (b % nb)) * (nc + 1) + c + 1;
    let n_nodes = (na + 1) * nb * (nc + 1);
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n_nodes}\n");
    for a in 0..=na {
        let r = ri + (ro - ri) * a as f64 / na as f64;
        for b in 0..nb {
            let th = TAU * b as f64 / nb as f64;
            for c in 0..=nc {
                let x = l * c as f64 / nc as f64;
                let id = nid(a, b, c);
                s += &format!("{id} {:.15e} {:.15e} {:.15e}\n", x, r * th.cos(), r * th.sin());
            }
        }
    }
    s += "$EndNodes\n";
    let corner = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
    let mid = |p: [usize; 3], q: [usize; 3]| [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
    let edges = [(0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 7), (5, 6), (6, 7)];
    let mut elems: Vec<[usize; 20]> = Vec::with_capacity(nr * nt * nx);
    for i in 0..nr {
        for j in 0..nt {
            for k in 0..nx {
                let cell: Vec<[usize; 3]> =
                    corner.iter().map(|d| [2 * (i + d[0]), 2 * (j + d[1]), 2 * (k + d[2])]).collect();
                let mut ids = [0usize; 20];
                for (m, p) in cell.iter().enumerate() {
                    ids[m] = nid(p[0], p[1], p[2]);
                }
                for (m, &(p, q)) in edges.iter().enumerate() {
                    let mp = mid(cell[p], cell[q]);
                    ids[8 + m] = nid(mp[0], mp[1], mp[2]);
                }
                elems.push(ids);
            }
        }
    }
    s += &format!("$Elements\n{}\n", elems.len());
    for (idx, e) in elems.iter().enumerate() {
        let joined = e.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ");
        s += &format!("{} 17 2 0 1 {joined}\n", idx + 1);
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write hollow pipe mesh");
}

/// Runs the SHLL101 hollow pipe harmonic study at 10 Hz for axial (`axial = true`) or transverse
/// bending (`axial = false`) load of 3000 N and Rayleigh stiffness damping `beta` [s]. Returns the
/// complex centerline tip displacement `(re, im)` [m].
fn run_pipe_harmonic(mesh_path: &str, axial: bool, beta: f64) -> (f64, f64) {
    let (l, e, nu, rho, f0) = (10.0f64, 165.8e9f64, 0.3f64, 13404.106f64, 3000.0f64);
    let mut bld = B::new("pipe harmonic", "");
    let pipe = bld.add(
        "fe_solid",
        "Pipe",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa 20 (corotational)")),
            ("E", n(e)),
            ("nu", n(nu)),
            ("rho", n(rho)),
            ("ray_alpha", n(0.0)),
            ("beta", n(beta)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        pipe,
        FePart {
            dim: PartDim::Solid,
            features: vec![union(Shape::VolumeMesh { path: mesh_path.into(), scale: 1.0, offset: [0.0; 3] })],
            plane: Plane::default(),
            areas: vec![
                plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
        },
    );
    bld.fix(pipe, "root", 100.0, 100.0);

    // Couple tip annulus via RBE2 to a negligible-mass centerline reference body at (L, 0, 0):
    // prevents local shell ovalization under the concentrated tip load and reads exact centerline motion.
    let tip_ref = bld.add(
        "body",
        "Reference",
        700.0,
        100.0,
        &[("mass_mode", ch("Point mass")), ("mass", n(1e-4)), ("pos", v3(l, 0.0, 0.0))],
    );
    let rbe2 = bld.add("fe_rbe2", "TipRBE2", 500.0, 100.0, &[]);
    bld.con(rbe2, "nodes", pipe, "tip");
    bld.con(rbe2, "ref", tip_ref, "frame");

    let dir = if axial { v3(f0, 0.0, 0.0) } else { v3(0.0, f0, 0.0) };
    let load = bld.add(
        "force",
        "TipForce",
        700.0,
        240.0,
        &[("dir", dir), ("point", v3(l, 0.0, 0.0)), ("fn", f(FnSpec::Const { v: 1.0 }))],
    );
    bld.con(load, "to", tip_ref, "frame");

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Frequency;
    prj.study.gravity = [0.0; 3];
    prj.study.f_min = 10.0;
    prj.study.f_max = 10.0;
    prj.study.n_freq = 1;
    prj.study.freq_log = false;
    prj.study.loss_factor = 0.0;
    let r = run(&prj, 0);

    let ch_name = if axial { "position x" } else { "position y" };
    let (amp, phase_deg) = spectrum_amp_phase(&r, "Reference", ch_name, 0);
    let ph = phase_deg.to_radians();
    (amp * ph.cos(), amp * ph.sin())
}

#[test]
fn straight_pipe_harmonic_axial_and_bending() {
    let (ro, ri, l, e, rho, f0, freq) = (0.0925f64, 0.08638f64, 10.0f64, 165.8e9f64, 13404.106f64, 3000.0f64, 10.0f64);
    let area = PI * (ro * ro - ri * ri);
    let inertia = PI * (ro.powi(4) - ri.powi(4)) / 4.0;
    let om = TAU * freq;

    let axial_exact = |beta: f64| -> C64 {
        let e_eff = C64(e, e * om * beta);
        let k = C64(rho * om * om, 0.0).div(e_eff).sqrt();
        let kl = C64(k.0 * l, k.1 * l);
        C64(f0, 0.0).mul(kl.tan()).div(e_eff.mul(C64(area, 0.0)).mul(k))
    };
    let bend_exact = |beta: f64| -> C64 {
        let ei_eff = C64(e * inertia, e * inertia * om * beta);
        let lam2 = C64(rho * area * om * om, 0.0).div(ei_eff).sqrt();
        let lam = lam2.sqrt();
        let lam3 = lam2.mul(lam);
        let z = C64(lam.0 * l, lam.1 * l);
        let num = z.sin().mul(z.cosh()).sub(z.cos().mul(z.sinh()));
        let den = C64(1.0, 0.0).add(z.cos().mul(z.cosh()));
        C64(f0, 0.0).div(ei_eff.mul(lam3)).mul(num.div(den))
    };

    let path = std::env::temp_dir()
        .join(format!("omp_shll101_pipe_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    // 1 radial x 12 circumferential x 16 axial Hex20 elements: 0.016 % area error, > 8 quadratic
    // elements per half-wavelength at 10 Hz (just above f_2 = 7.80 Hz).
    write_hollow_pipe_x_hex20(&path, ri, ro, l, 1, 12, 16);

    // 1. Axial undamped (beta = 0)
    let ax_u_ref = axial_exact(0.0);
    let (ax_u_re, ax_u_im) = run_pipe_harmonic(&path, true, 0.0);
    // 1.5 % tolerance: 3D Hex20 pipe continuum vs 1D axial wave theory (3D Poisson restraint at root).
    assert_rel_below(ax_u_re, ax_u_ref.0, 0.015, "SHLL101 axial undamped Re(u_x)");
    assert_abs_below(ax_u_im, 0.0, 1e-4 * ax_u_ref.abs(), "SHLL101 axial undamped Im(u_x)");

    // 2. Axial Rayleigh stiffness-damped (beta = 0.001 s)
    let ax_d_ref = axial_exact(0.001);
    let (ax_d_re, ax_d_im) = run_pipe_harmonic(&path, true, 0.001);
    assert_rel_below(ax_d_re, ax_d_ref.0, 0.015, "SHLL101 axial damped Re(u_x)");
    assert_rel_below(ax_d_im, ax_d_ref.1, 0.02, "SHLL101 axial damped Im(u_x)");

    // 3. Bending undamped (beta = 0)
    let bn_u_ref = bend_exact(0.0);
    let (bn_u_re, bn_u_im) = run_pipe_harmonic(&path, false, 0.0);
    // 2.5 % tolerance: 10 Hz sits near f_2 = 7.80 Hz, amplifying small 3D shear/rotary-inertia
    // differences between the 3D Hex20 hollow tube and 1D Euler-Bernoulli theory.
    assert_rel_below(bn_u_re, bn_u_ref.0, 0.025, "SHLL101 bending undamped Re(u_y)");
    assert_abs_below(bn_u_im, 0.0, 1e-3 * bn_u_ref.abs(), "SHLL101 bending undamped Im(u_y)");

    // 4. Bending Rayleigh stiffness-damped (beta = 0.001 s)
    let bn_d_ref = bend_exact(0.001);
    let (bn_d_re, bn_d_im) = run_pipe_harmonic(&path, false, 0.001);
    assert_rel_below(bn_d_re, bn_d_ref.0, 0.025, "SHLL101 bending damped Re(u_y)");
    // 3 % tolerance on imaginary bending component (~8.6 % of real part) near f_2.
    assert_rel_below(bn_d_im, bn_d_ref.1, 0.03, "SHLL101 bending damped Im(u_y)");

    let _ = std::fs::remove_file(&path);
}

#[test]
fn clamped_beam_rayleigh_damped_step_response() {
    let (l, bw, h, e, nu, rho, p_step) = (10.0f64, 1.0f64, 1.0f64, 35.0e9f64, 0.22f64, 2500.0f64, 1.0e5f64);
    let q = p_step * bw;
    let inertia = bw * h.powi(3) / 12.0;
    let g = e / (2.0 * (1.0 + nu));
    let kappa = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu);
    let delta_eb = q * l.powi(4) / (384.0 * e * inertia);
    let delta_sh = q * l * l / (8.0 * kappa * g * bw * h);
    let delta_timo = delta_eb + delta_sh;

    let mut bld = B::new("rayleigh damped clamped beam", "");
    let beam = bld.add(
        "fe_solid",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa 20 (corotational)")),
            ("size", n(0.5)),
            ("min_size", n(0.5)),
            ("E", n(e)),
            ("nu", n(nu)),
            ("rho", n(rho)),
            // SDLS123 Rayleigh damping: mass-proportional 20.06 1/s, stiffness-proportional 6.69e-5 s
            // (gives zeta_1 ~= 0.0496 at f_1 ~= 38.5 Hz, envelope decay tau ~= 0.0834 s).
            ("ray_alpha", n(20.06)),
            ("beta", n(6.69e-5)),
            ("gravity", b(false)),
        ],
    );
    let mid_probe = Area {
        name: "mid".into(),
        sel: vec![Selector::Nearest { point: [0.5 * l, 0.5 * bw, 0.5 * h] }],
        surface_only: false,
    };
    bld.set_fe(
        beam,
        solid_box(
            [0.0; 3],
            [l, bw, h],
            vec![
                plane_area("end_a", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("end_b", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("top", [0.0, 0.0, h], [0.0, 0.0, 1.0]),
                mid_probe,
            ],
        ),
    );
    bld.fix(beam, "end_a", 100.0, 60.0);
    bld.fix(beam, "end_b", 100.0, 140.0);

    // Linear ramp to p_step over 1e-4 s, then constant.
    let load = bld.add(
        "pressure",
        "StepPressure",
        500.0,
        100.0,
        &[
            ("p", n(p_step)),
            ("fn", f(FnSpec::Table { pts: vec![[0.0, 0.0], [1.0e-4, 1.0], [10.0, 1.0]] })),
        ],
    );
    bld.con(load, "surface", beam, "top");

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Transient;
    prj.study.gravity = [0.0; 3];
    prj.study.t_end = 0.60;
    prj.study.dt = 2.0e-3;
    prj.study.out_dt = 2.0e-3;
    prj.study.integrator = Integrator::Hht;
    let r = run(&prj, 0);

    let uz = channel(&r, "Beam", "mid displacement z");
    let peak_down = uz.iter().map(|&z| -z).fold(0.0f64, f64::max);
    let final_down = -*uz.last().unwrap();

    // 1. Underdamped step response (zeta_1 ~= 0.05) must overshoot the static deflection substantially
    // (1-DOF analytic overshoot for zeta = 0.05 is 1.854 * delta_timo).
    assert!(
        peak_down > 1.5 * delta_timo,
        "peak midspan deflection {peak_down:.5e} m did not exhibit underdamped overshoot (> 1.5 * {delta_timo:.5e} m)"
    );

    // 2. Late-time oscillation amplitude over t in [0.50, 0.60] s must decay below 2 % of initial overshoot
    // (analytic envelope exp(-0.50 / 0.0834) ~= 2.5e-3).
    let i_late = index_at_time(&r.time, 0.50);
    let late_min = uz[i_late..].iter().map(|&z| -z).fold(f64::INFINITY, f64::min);
    let late_max = uz[i_late..].iter().map(|&z| -z).fold(f64::NEG_INFINITY, f64::max);
    let late_amp = 0.5 * (late_max - late_min);
    let init_overshoot = (peak_down - delta_timo).max(1e-12);
    assert!(
        late_amp < 0.02 * init_overshoot,
        "Rayleigh damping did not decay oscillation: late amplitude {late_amp:.3e} m vs 2 % of initial overshoot {init_overshoot:.3e} m"
    );

    // 3. Settled steady-state deflection matches Timoshenko clamped-clamped static deflection
    // (q*L^4/(384*E*I) + q*L^2/(8*kappa*G*A)). 3 % tolerance accounts for 3D Poisson clamping at the
    // two fixed ends (which stiffens a thick L/h = 10 solid slightly relative to 1D beam theory).
    assert_rel_below(final_down, delta_timo, 0.03, "settled clamped-clamped deflection vs Timoshenko static");
}
