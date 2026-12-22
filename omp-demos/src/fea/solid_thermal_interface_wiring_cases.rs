use crate::prelude::*;

/// The `thermal` interface of the elastic, crack, cohesive, RVE and drape components wired to one Fixed Temperature
/// at 300 K and at 600 K. Each component imports the boundary temperature and produces its closed-form thermo-mechanical
/// response (thermal expansion, Levin effective CTE, CLT thermal resultants, and temperature-dependent cohesive properties).
pub fn build() -> Project {
    let mut b = B::new(
        "Solid analysis components with a thermal boundary wired - thermo-mechanical response at 300 K vs 600 K (cases)",
        "A Fixed Temperature wired to the 'thermal' interface of five solid analysis components (Elastic part 2D plate with a hole, Crack 2D centre crack, Cohesive zone 2D DCB, \
RVE homogenization, Fabric draping), run at the case parameter [t_sink] = 300 K and 600 K (Static). Each component reads the wired boundary temperature and computes its thermo-mechanical response \
(free thermal strain alpha * dT on elastic/crack plates, temperature-softened moduli and fracture energy on cohesive DCB, Levin effective CTE and clamped thermal stress on RVE, and CLT thermal resultants N_T/M_T on draped laminates) \
while preserving exact mechanical benchmarks at T = 300 K (plate with a hole K_t = 3.17, centre-crack K_I = 47.0 MPa sqrt(m) vs Tada 47.01, DCB compliance 3.041e-5 m/N, fibre RVE E1 = 39.7 GPa, dome shear within 0.07 deg of Chebyshev net). The components are standalone analyses (no FE part is wired), so the Sink temperature is the only coupling.",
    );
    let sink = b.add("th_temperature", "Sink", 480.0, 420.0, &[("T", Value::Param("t_sink".into()))]);
    let plate = b.add(
        "solid_elastic_2d",
        "Plate",
        100.0,
        200.0,
        &[
            ("shape", ch("Plate with hole")),
            ("half_w", n(0.1)),
            ("hole_r", n(0.01)),
            ("sigma", n(100.0e6)),
            ("e", n(200.0e9)),
            ("nu", n(0.3)),
            ("plane", ch("Plane stress")),
            ("thickness", n(0.01)),
            ("element", ch("Q8 (quadratic)")),
            ("n_t", i(16)),
            ("n_r", i(10)),
            ("submodel", no()),
        ],
    );
    let crack = b.add(
        "solid_crack_2d",
        "Cracked panel",
        290.0,
        200.0,
        &[
            ("config", ch("Centre crack (tension)")),
            ("b", n(0.1)),
            ("h", n(0.3)),
            ("a", n(0.05)),
            ("sigma", n(100.0e6)),
            ("e", n(70.0e9)),
            ("nu", n(0.33)),
            ("plane", ch("Plane strain")),
            ("thickness", n(0.01)),
            ("n_rings", i(22)),
            ("n_rays", i(14)),
            ("r_domain", n(0.6)),
        ],
    );
    let dcb = b.add(
        "solid_cohesive_2d",
        "DCB specimen",
        480.0,
        200.0,
        &[
            ("specimen", ch("DCB (mode I)")),
            ("length", n(0.1)),
            ("arm_h", n(1.5e-3)),
            ("width", n(0.02)),
            ("a0", n(0.03)),
            ("e11", n(135.3e9)),
            ("e22", n(9.0e9)),
            ("g12", n(5.2e9)),
            ("nu12", n(0.24)),
            ("k_pen", n(1.0e15)),
            ("sigma_max", n(30.0e6)),
            ("tau_max", n(30.0e6)),
            ("g_ic", n(280.0)),
            ("g_iic", n(1000.0)),
            ("eta_bk", n(2.0)),
            ("path", ch("Displacement control (+ viscous η)")),
            ("viscosity", n(1.0e-7)),
            ("delta_max", n(5.0e-3)),
            ("n_steps", i(20)),
            ("arc_steps", i(200)),
            ("a_stop", n(0.06)),
            ("nx", i(40)),
        ],
    );
    let rve = b.add(
        "solid_rve",
        "RVE",
        670.0,
        200.0,
        &[
            ("inclusion", ch("Fibres (square array)")),
            ("vf", n(0.5)),
            ("n_vox", i(12)),
            ("em", n(3.5e9)),
            ("num", n(0.35)),
            ("km", n(0.2)),
            ("ef", n(72.0e9)),
            ("nuf", n(0.22)),
            ("kf", n(1.0)),
        ],
    );
    let drape = b.add(
        "solid_drape",
        "Dome ply",
        860.0,
        200.0,
        &[
            ("surface", ch("Hemisphere")),
            ("radius", n(0.1)),
            ("n_lat", i(60)),
            ("cell", n(0.00625)),
            ("warp_angle", n(0.0)),
            ("max_cells", i(30)),
            ("angles", txt("0, 90, 90, 0")),
            ("t_ply", n(0.25e-3)),
            ("e1", n(147.0e9)),
            ("e2", n(10.3e9)),
            ("g12", n(7.0e9)),
            ("nu12", n(0.27)),
            ("thickness_corr", yes()),
        ],
    );
    for c in [plate, crack, dcb, rve, drape] {
        b.con(sink, "node", c, "thermal");
    }
    b.note(480.0, 60.0, "Each of the five components imports the wired temperature (operating temperature, thermal strain, effective CTE, thermal resultants): the 600 K case differs from 300 K in these terms.");
    b.p.cases.cases = vec![Case { name: "300 K".into(), active: true }, Case { name: "600 K".into(), active: true }];
    b.p.cases.params = vec![CaseParam { name: "t_sink".into(), unit: "K".into(), description: "temperature of the wired boundary".into(), values: vec![300.0, 600.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
