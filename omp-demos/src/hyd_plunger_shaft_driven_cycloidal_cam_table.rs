#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Jerk-pump element on a Chrono camshaft with a tabulated cam: the plunger (8 mm diameter, cycloidal lobe of 8 mm lift given as a lift table over the cam angle) is driven by a speed motor
/// through a Chrono shaft (Drive = Shaft, Profile = Table (cam angle, lift)) at 600 rpm and delivers diesel test oil through a delivery valve into a 300 bar rail. Cycloidal lift h = H (s - sin(2 pi s)/(2 pi)),
/// s = theta/180 deg on the rise and 1 - s on the fall: the plunger speed peaks at 2 H/beta = 5.09 mm/rad at mid-stroke (beta = pi). Delivery per stroke = A_p (h_spill - h_close) minus the compression of the trapped
/// volume V Dp/B; the cam torque is F dh/dtheta with F = (p - p_atm) A_p.
pub fn build() -> Project {
    let mut b = B::new(
        "Plunger pump on a Chrono camshaft - tabulated cycloidal cam, delivery per stroke and cam torque",
        concat!(
            "An 8 mm plunger element (200 mm^3 dead volume, port closes at 2.5 mm lift, spill at 6 mm, 2 x 2.5 mm ports, 2 micrometer clearance) takes diesel test oil (ISO 4113, 40 degC) from a 4 bar gallery and delivers through a 1.5 mm bore and a spring-loaded delivery valve into a 300 bar rail. Unlike the harmonic-cam example it is driven by a Chrono shaft (Drive = 'Shaft (shaft interface)': a speed motor at 600 rpm on a 0.01 kg m^2 camshaft, so the cam angle is the shaft angle and the plunger force loads the shaft with the torque F dh/dtheta) and the cam is a lift table (Profile = 'Table (cam angle, lift)') of a cycloidal lobe: 8 mm rise over the first 180 deg and the mirror image on the way back, at 5 deg resolution.
",
            "Analytic check: delivery per stroke = A_p (h_spill - h_close) - V(h_close) Dp/B - leakage = 50.27 mm^2 x 3.5 mm - 476.5 mm^3 x 296 bar/1.5 GPa - 0.5 mm^3 = 175.9 - 9.4 - 0.5 = 166.0 mm^3 (simulated 167.4 mm^3 per stroke, +0.8 %; the throttling at the closing ports builds some pressure before the geometric port closure). The cam torque is F dh/dtheta with the cycloidal plunger speed dh/dtheta = 2 H/pi = 5.09 mm/rad at mid-stroke: at the instant of peak torque the chamber pressure is 301.9 bar (its maximum, 318.4 bar, comes later in the stroke, where the plunger speed is lower) and the force (p - p_atm) A_p is 1.51 kN and the torque 7.70 N m (simulated peak 7.68 N m, -0.3 %); the torque the speed motor must supply is the plunger torque (same channel to 1e-9 N m), its mean value is 0.894 N m, i.e. 5.62 J of work per revolution and 56.2 W at 10 rev/s (rail pressure work 296 bar x 167 mm^3 = 5.0 J plus the compression work and the spill throttling), and the shaft speed stays exactly at 600 rpm. Once per revolution, when the plunger closes the spill port, the liquid network solver logs a few steps that end with a mass residual of about 5e-3 kg/s (reported as non-converged); they do not change the delivery or the torque.",
        ),
    );
    b.add(
        "hyd_setup",
        "HydraulicSettings",
        300.0,
        -160.0,
        &[
            ("cavitation", yes()),
        ],
    );
    let gallery = b.add(
        "hyd_ambient",
        "Gallery",
        0.0,
        0.0,
        &[
            ("fluid", ch("Diesel fuel (ISO 4113 test oil)")),
            ("p", fc(4.0)),
            ("T", fc(313.15)),
        ],
    );
    let plunger = b.add(
        "hyd_plunger",
        "Plunger",
        250.0,
        0.0,
        &[
            ("drive", ch("Shaft (shaft interface)")),
            ("phase", n(0.0)),
            ("profile", ch("Table (cam angle, lift)")),
            ("lift_tab", f(FnSpec::Table { pts: vec![[0.0, 0.0], [5.0, 0.0011264955454891867], [10.0, 0.008970872866214896], [15.0, 0.030046894299085358], [20.0, 0.07046628537019617], [25.0, 0.13575303310740228], [30.0, 0.23067554248974909], [35.0, 0.35910175087511376], [40.0, 0.5238816026808553], [45.0, 0.7267604552648372], [50.0, 0.9683260471252999], [55.0, 1.2479906397640026], [60.0, 1.5640088758230823], [65.0, 1.91353081088518], [70.0, 2.292688507592418], [75.0, 2.696713560965752], [80.0, 3.1200819839773257], [85.0, 3.556682051101044], [90.0, 4.0], [95.0, 4.443317948898955], [100.0, 4.879918016022674], [105.0, 5.303286439034249], [110.0, 5.707311492407582], [115.0, 6.086469189114819], [120.0, 6.435991124176917], [125.0, 6.752009360235997], [130.0, 7.0316739528747], [135.0, 7.273239544735163], [140.0, 7.476118397319144], [145.0, 7.640898249124886], [150.0, 7.769324457510251], [155.0, 7.8642469668925985], [160.0, 7.9295337146298035], [165.0, 7.969953105700915], [170.0, 7.991029127133785], [175.0, 7.998873504454511], [180.0, 8.0], [185.0, 7.998873504454511], [190.0, 7.991029127133785], [195.0, 7.969953105700915], [200.0, 7.9295337146298035], [205.0, 7.8642469668925985], [210.0, 7.769324457510251], [215.0, 7.640898249124886], [220.0, 7.476118397319144], [225.0, 7.273239544735163], [230.0, 7.0316739528747], [235.0, 6.752009360235997], [240.0, 6.435991124176917], [245.0, 6.086469189114819], [250.0, 5.707311492407582], [255.0, 5.303286439034249], [260.0, 4.879918016022674], [265.0, 4.443317948898955], [270.0, 4.0], [275.0, 3.556682051101044], [280.0, 3.1200819839773257], [285.0, 2.696713560965752], [290.0, 2.292688507592418], [295.0, 1.91353081088518], [300.0, 1.5640088758230823], [305.0, 1.2479906397640026], [310.0, 0.9683260471252999], [315.0, 0.7267604552648372], [320.0, 0.5238816026808553], [325.0, 0.35910175087511376], [330.0, 0.23067554248974909], [335.0, 0.13575303310740228], [340.0, 0.07046628537019617], [345.0, 0.030046894299085358], [350.0, 0.008970872866214896], [355.0, 0.0011264955454891867], [360.0, 0.0]] })),
            ("d_p", n(8.0)),
            ("v_dead", n(200.0)),
            ("h_close", n(2.5)),
            ("h_spill", fc(6.0)),
            ("d_port", n(2.5)),
            ("n_port", i(2)),
            ("cd_port", n(0.7)),
            ("d_out", n(1.5)),
            ("cd_out", n(0.75)),
            ("gap", n(2.0)),
            ("l_gap", n(20.0)),
        ],
    );
    let deliveryvalve = b.add(
        "hyd_check_valve",
        "DeliveryValve",
        500.0,
        0.0,
        &[
            ("p_crack", n(0.5)),
            ("p_full", n(5.0)),
            ("d_seat", n(4.0)),
            ("x_max", n(1.0)),
            ("cd", n(0.7)),
            ("m", n(2.0)),
            ("zeta", n(0.6)),
            ("a_leak", n(0.001)),
        ],
    );
    let rail = b.add(
        "hyd_ambient",
        "Rail",
        750.0,
        0.0,
        &[
            ("fluid", ch("Diesel fuel (ISO 4113 test oil)")),
            ("p", fc(300.0)),
            ("T", fc(313.15)),
        ],
    );
    let cam_drive = b.add(
        "motor_speed",
        "Cam drive",
        250.0,
        200.0,
        &[
            ("speed", fc(62.83185307)),
        ],
    );
    let camshaft = b.add(
        "shaft",
        "Camshaft",
        250.0,
        350.0,
        &[
            ("inertia", n(0.01)),
            ("angle0", n(0.0)),
            ("speed0", n(62.83185307)),
        ],
    );
    b.con(gallery, "node", plunger, "in");
    b.con(plunger, "out", deliveryvalve, "in");
    b.con(deliveryvalve, "out", rail, "node");
    b.con(cam_drive, "out", camshaft, "shaft");
    b.con(plunger, "shaft", camshaft, "shaft");
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 0.35;
s.dt = 2.0e-5;
s.out_dt = 0.0001;
    b.p
}
