use crate::prelude::*;

/// Centre crack in a finite panel: K_I from the J and interaction integrals.
///
/// Tada et al. (2000): K_I = 47.01 MPa√m; FE −0.04 % (interaction), −0.05 % (J).
pub fn build() -> Project {
    let mut b = B::new(
        "Centre-cracked panel - J integral and K_I against the Tada handbook (LEFM)",
        "Aluminium panel 0.2 m wide and 0.6 m high (E = 70 GPa, nu = 0.33, plane strain) with a central crack 2a = 0.1 m under 100 MPa tension (Crack 2D, quarter model, Q8 spider mesh with quarter-point tip elements). Analytic check (Tada, Paris & Irwin 2000, p. 2.2, a/b = 0.5): K_I = sigma sqrt(pi a) (1 - 0.025 lambda^2 + 0.06 lambda^4) sqrt(sec(pi lambda / 2)) = 47.01 MPa sqrt(m). The interaction integral gives 47.00 MPa sqrt(m) (-0.04 %), the J integral 28.11 kJ/m^2, i.e. K = sqrt(E' J) = 46.99 MPa sqrt(m) (-0.05 %), with E' = E / (1 - nu^2); K_II = 0 by symmetry. The three integration domains agree to 1e-4 (path independence). Curve: crack opening profile. Model map: the FE part (with the crack notch) carries the material; the load case is set by the attributes of the Crack 2D analysis (b, h, a, sigma = the 100 MPa remote tension, E, nu, plane state, thickness), which read only the material from the part. The symmetry on the ligament is part of the quarter model of the analysis, so there are no separate force or support components.",
    );
    // Quarter panel: half width b, half height h, half crack a, remote stress sigma, thickness t (the analysis attributes).
    let (bw, h, a, t, sigma) = (0.1, 0.3, 0.05, 0.01, 100.0e6);
    let part = b.add(
        "fe_solid",
        "AlPanel",
        280.0,
        160.0,
        &[("element", ch("Tetra 10 (corotational)")), ("E", n(70.0e9)), ("nu", n(0.33))],
    );
    let mut panel = solid_box_asset(
        [0.0, 0.0, 0.0],
        [bw, h, t],
        vec![all_iface("domain")],
        0.02,
    );
    // Crack notch (2 mm opening) along the symmetry line from the centre to the crack tip; the ligament is the rest of y = 0.
    panel.features.push(geom_sub(GeomOp::Box {
        center: pv3([(a - 0.001) / 2.0, 0.0, t / 2.0]),
        size: pv3([a + 0.001, 0.002, 3.0 * t]),
        rot_deg: pv3([0.0; 3]),
    }));
    b.set_geom_mesh(part, panel, ElemShape::Tet10, 0.02, 0.02, 1.3);
    let analysis = b.add(
        "solid_crack_2d",
        "Cracked panel",
        500.0,
        160.0,
        &[
            ("config", ch("Centre crack (tension)")),
            ("b", n(bw)),
            ("h", n(h)),
            ("a", n(a)),
            ("sigma", n(sigma)),
            ("e", n(70.0e9)),
            ("nu", n(0.33)),
            ("plane", ch("Plane strain")),
            ("thickness", n(t)),
            ("n_rings", i(22)),
            ("n_rays", i(14)),
            ("r_domain", n(0.6)),
        ],
    );
    b.con(analysis, "part", part, "domain");
    b.note(280.0, 50.0, "2a = 100 mm crack in a 200 mm panel, 100 MPa. K_I: FE 47.00, Tada 47.01 MPa sqrt(m).");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
