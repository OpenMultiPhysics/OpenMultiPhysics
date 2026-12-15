#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Pipe with one heat interface per subvolume (Heat mode = Per subvolume, heat_1 ... heat_N): a 2 m, 20 mm water pipe is split into N = 4 cells in series, and each cell exchanges heat with
/// its own wall node at 310, 320, 330 and 340 K (Wall 1 ... Wall 4, Temperature Boundary). Each cell is an upwind control volume, m cp (T_i - T_(i-1)) = h A_i (T_w,i - T_i), so
/// T_i = (T_(i-1) + a_i T_w,i)/(1 + a_i) with a_i = h pi D (L/N)/(m cp) and the Gnielinski film coefficient h = Nu k/D at the cell temperature.
pub fn build() -> Project {
    let mut b = B::new(
        "Pipe with one heat interface per subvolume - four wall zones at 310 to 340 K (analytic cell energy balance)",
        concat!(
            "A 2 m pipe (20 mm bore, 15 micrometer roughness, 4 subvolumes) between a 1.006 bar and a 1.000 bar water reservoir (300 K) passes 12.29 L/min (0.204 kg/s, Re = 15 560). Its Heat mode is 'Per subvolume (heat_1 ... heat_N)': heat_1 to heat_4 connect the four cells to the temperature boundaries 'Wall 1' to 'Wall 4' of 310, 320, 330 and 340 K, so the wall temperature steps along the pipe like a heater with four zones.
",
            "Analytic check (Gnielinski 1976 with the Colebrook factor, water properties at the cell temperature from Incropera and DeWitt Table A.6, implicit upwind cells): the four cells take 951, 1829, 2668 and 3478 W from their walls (8.93 kW, outlet 310.5 K); simulated 939, 1814, 2651 and 3463 W, in total 8.87 kW (-0.7 %), i.e. each zone within 1.3 %. The zone flows grow with the wall temperature while the water warms from 300 K to about 310.4 K, and the first law holds: the four wall flows add up to m cp (T_out - T_in) = 0.204 kg/s x 4.18 kJ/(kg K) x 10.4 K = 8.87 kW, the channel 'Pipe | heat from wall'.",
        ),
    );
    let inlet = b.add(
        "hyd_ambient",
        "Inlet",
        0.0,
        0.0,
        &[
            ("fluid", ch("Water")),
            ("p", fc(1.006)),
            ("T", fc(300.0)),
        ],
    );
    let outlet = b.add(
        "hyd_ambient",
        "Outlet",
        500.0,
        0.0,
        &[
            ("fluid", ch("Water")),
            ("p", fc(1.0)),
            ("T", fc(300.0)),
        ],
    );
    let pipe = b.add(
        "hyd_pipe",
        "Pipe",
        250.0,
        0.0,
        &[
            ("len", n(2.0)),
            ("d", n(20.0)),
            ("rough", n(15.0)),
            ("nsub", i(4)),
            ("heat_mode", ch("Per subvolume (heat_1 … heat_N)")),
            ("T0", n(300.0)),
        ],
    );
    let wall_1 = b.add(
        "th_temperature",
        "Wall 1",
        150.0,
        200.0,
        &[
            ("T", fc(310.0)),
        ],
    );
    let wall_2 = b.add(
        "th_temperature",
        "Wall 2",
        250.0,
        200.0,
        &[
            ("T", fc(320.0)),
        ],
    );
    let wall_3 = b.add(
        "th_temperature",
        "Wall 3",
        350.0,
        200.0,
        &[
            ("T", fc(330.0)),
        ],
    );
    let wall_4 = b.add(
        "th_temperature",
        "Wall 4",
        450.0,
        200.0,
        &[
            ("T", fc(340.0)),
        ],
    );
    b.con(pipe, "heat_1", wall_1, "node");
    b.con(pipe, "heat_2", wall_2, "node");
    b.con(pipe, "heat_3", wall_3, "node");
    b.con(pipe, "heat_4", wall_4, "node");
    b.con(inlet, "node", pipe, "in");
    b.con(pipe, "out", outlet, "node");
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 300.0;
s.dt = 1.0;
s.out_dt = 10.0;
    b.p
}
