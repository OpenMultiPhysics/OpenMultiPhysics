use crate::prelude::*;

/// 3D steel machine base mounted on a distributed orthotropic Winkler elastic foundation
/// (`fe_elastic_support`, `"Distributed (per area)"`) in `StudyKind::Modal`, demonstrating the
/// six rigid-body bounce, yaw, and coupled sway-rocking isolation modes against closed-form
/// Winkler foundation dynamics.
///
/// Geometry & material: solid steel base block 0.60 x 0.40 x 0.30 m (Hexa 8 corotational, 6 x 4 x 3
/// = 72 elements; E = 210 GPa, nu = 0.30, rho = 7850 kg/m^3), mass m = 565.2 kg, footprint area
/// A = 0.24 m^2, COM height z_c = 0.15 m above the base plane z = 0.
///
/// Distributed Winkler moduli (elastomeric isolation pad on z = 0):
///   k_x = 60 MN/m^3, k_y = 40 MN/m^3, k_z = 200 MN/m^3
///   => total stiffnesses K_x = 14.4 MN/m, K_y = 9.6 MN/m, K_z = 48.0 MN/m.
///
/// Analytic rigid-body foundation modes (Winkler elastic bed; Harris & Piersol, Shock and Vibration
/// Handbook, ch. 3):
///   - Pure vertical bounce: omega_z = sqrt(K_z / m) = 291.42 rad/s => f_z = 46.38 Hz.
///   - Pure yaw about z:     K_rz = k_y (L_y L_x^3 / 12) + k_x (L_x L_y^3 / 12) = 4.80e5 N m/rad,
///                           I_zz = 24.492 kg m^2 => f_rz = 22.28 Hz.
///   - Coupled y-sway / x-roll (COM offset z_c = 0.15 m): 17.33 Hz and 44.40 Hz.
///   - Coupled x-sway / y-pitch (COM offset z_c = 0.15 m): 22.16 Hz and 47.57 Hz.
/// All six foundation isolation modes lie between 17.3 Hz and 47.6 Hz, well below the first elastic
/// bending/torsion modes of the stiff steel block (> 1.5 kHz).
pub fn build() -> Project {
    let mut b = B::new(
        "Machine base on a Winkler elastic foundation - bounce and rocking modes (3D modal)",
        "A 0.60 x 0.40 x 0.30 m steel machine base (72 Hexa 8 corotational elements, E = 210 GPa, \
         nu = 0.30, rho = 7850 kg/m^3, mass m = 565.2 kg, footprint A = 0.24 m^2) rests on a \
         distributed orthotropic elastomeric Winkler foundation (`fe_elastic_support`, 'Distributed \
         (per area)' mode: k_x = 60 MN/m^3, k_y = 40 MN/m^3, k_z = 200 MN/m^3 => total stiffnesses \
         K_x = 14.4 MN/m, K_y = 9.6 MN/m, K_z = 48.0 MN/m) in a Modal study. The Winkler foundation \
         integrates tributary face areas across the z = 0 base nodes and assembles exact diagonal \
         tangent stiffness into the eigenproblem, producing all six rigid-body isolation modes well \
         below the steel block's elastic modes (> 1.5 kHz). Analytic check (rigid block of mass m and \
         COM height z_c = 0.15 m on a Winkler elastic bed; Harris & Piersol): pure vertical bounce \
         f_z = (1 / 2 pi) sqrt(K_z / m) = 46.38 Hz (omega_z = 291.4 rad/s), pure yaw f_rz = 22.28 Hz, \
         coupled y-sway / x-roll modes at 17.33 Hz and 44.40 Hz, and coupled x-sway / y-pitch modes \
         at 22.16 Hz and 47.57 Hz. Finite-element discretization of the distributed springs over the \
         6 x 4 base grid shifts the rotational modes slightly (~1–3 %) while matching pure bounce \
         f_z = 46.38 Hz closely.",
    );

    let has_mat = b.add_pbr_color(
        "steel_s355",
        "base_steel",
        "Cast Machine-Base Steel",
        [118, 128, 138, 255],
        0.78,
        0.38,
    );

    let (lx, ly, h) = (0.60, 0.40, 0.30);
    let ifaces = vec![
        plane_iface("base", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        plane_iface("top", [0.0, 0.0, h], [0.0, 0.0, 1.0]),
    ];
    let base_block = b.add(
        "fe_solid",
        "MachineBase",
        240.0,
        200.0,
        &[
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(210e9)),
            ("nu", n(0.30)),
            ("rho", n(7850.0)),
            ("beta", n(0.0)),
            ("gravity", no()),
        ],
    );
    b.set_geom_mesh(
        base_block,
        solid_box_asset([-lx / 2.0, -ly / 2.0, 0.0], [lx / 2.0, ly / 2.0, h], ifaces, 0.10),
        ElemShape::Hex8,
        0.10,
        0.10,
        1.3,
    );
    if has_mat && let Some(c) = b.p.comp_mut(base_block) {
        c.material = Some("base_steel".into());
    }

    let winkler = b.add(
        "fe_elastic_support",
        "WinklerPad",
        520.0,
        200.0,
        &[
            ("mode", ch("Distributed (per area)")),
            ("kx", n(6.0e7)),
            ("ky", n(4.0e7)),
            ("kz", n(2.0e8)),
        ],
    );
    b.con(winkler, "surface", base_block, "base");

    b.note(
        60.0,
        20.0,
        "Winkler rigid-body modes (m=565.2 kg, Kz=48 MN/m): bounce f_z = 46.38 Hz; yaw 22.28 Hz; sway/rocking 17.33, 22.16, 44.40, 47.57 Hz.",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 8;
    s.solver_qr = false;
    s.gravity = [0.0; 3];
    b.p
}
