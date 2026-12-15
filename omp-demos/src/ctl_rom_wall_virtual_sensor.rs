#![allow(unused_imports)]
use super::rom_kit::{full_wall_row, train_wall_rom, Wall};
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};
use omp_core::rom::io::RomFile;

/// A reduced-order model as a virtual sensor in the signal graph (`ctl_rom`): the operator-inference ROM of a brick
/// wall (3 states, trained on the 8-slice RC ladder of the example `rom_thermal_wall` when this example is built and
/// embedded in the model) reads the measured room and outdoor temperatures
/// (Signal Sensors) and estimates the heat loss through the wall and its mid-plane temperature, next to the full wall
/// it stands for.
///
/// Analytic check: the room (0.2 MJ/K, 1 kW heater, outdoors 0 °C) settles at
/// `T_out + P (1/(h_in A) + L/(k A) + 1/(h_out A)) = 303.94 K`; there the heat loss through the wall is P = 1000 W
/// ('Wall ROM | out1' and 'Conduction 1 | heat flow'), the heat flow from the outdoors into the wall −1000 W
/// ('out2') and the mid-plane temperature `T_out + P (1/(h_out A) + L/(2 k A)) = 284.29 K` ('out3' and the mean of
/// Slice 4 and Slice 5). The block holds its inputs over a step (signal model, one step of lag), so during the
/// transient it follows the full wall to a few W.
pub fn build() -> Project {
    let w = Wall::default();
    // a training failure leaves the attribute empty, which the model check reports
    let rom_json = train_wall_rom(&w).and_then(|s| serde_json::to_string(&RomFile::System(s)).map_err(|e| e.to_string())).unwrap_or_default();
    let t0 = 273.15;
    let q_mid = t0 + w.p * (1.0 / (w.h_out * w.area) + w.l / (2.0 * w.k * w.area));
    let mut b = B::new(
        "ROM virtual sensor - wall heat loss from two temperatures (ctl_rom)",
        &format!(
            "A room (0.2 MJ/K) heated with 1 kW loses heat to the outdoors (0 °C) through a 0.1 m brick wall, built as 8 \
slices (Thermal Masses) and 9 conductances (bottom row). A reduced-order model of that wall runs in the signal graph as a \
virtual sensor: the ROM block (ctl_rom) takes the room and outdoor temperatures from two Signal Sensors and returns the heat \
flow from the room into the wall (out1), the heat flow from the outdoors into the wall (out2) and the wall's mid-plane \
temperature (out3), which no sensor measures. The ROM is a 3-state operator-inference model trained on the 8-slice wall when \
the example is built and stored in the model (retrain it from your own runs with omp-cli rom train). Analytic check: the \
room settles at T_out + P (1/(h_in A) + L/(k A) + 1/(h_out A)) = {:.2} K after about 72 h; then out1 = Conduction 1 | \
heat flow = 1000 W, out2 = -1000 W, and out3 = {q_mid:.2} K = the mean of Slice 4 and Slice 5. The block holds its inputs \
over a step (one step of lag), so during the transient it follows the full wall to a few W.",
            t0 + w.p * w.r_total()
        ),
    );
    // signal row: two sensors -> ROM block
    let s_room = b.add("ctl_sensor", "Room sensor", 130.0, 0.0, &[("meas", txt("Room | temperature")), ("default_val", n(t0))]);
    let s_out = b.add("ctl_sensor", "Outdoor sensor", 1290.0, 0.0, &[("meas", txt("Outdoor | temperature")), ("default_val", n(t0))]);
    let rom = b.add("ctl_rom", "Wall ROM", 700.0, 0.0, &[("source", ch("Embedded in the model")), ("rom_data", txt(&rom_json))]);
    b.con(s_room, "out", rom, "in1");
    b.con(s_out, "out", rom, "in2");
    // thermal row: the full wall the ROM stands for
    full_wall_row(&mut b, &w, 200.0, ("Heater", "Room", "Outdoor"), t0);
    for c in b.p.components.iter_mut() {
        if c.name == "Wall ROM" {
            c.size = Some([260.0, 90.0]);
        }
    }
    b.note(560.0, -90.0, "Virtual sensor: wall ROM in the signal graph (in1 = room temperature, in2 = outdoor temperature; out1 / out2 heat flows into the wall, out3 mid-plane temperature)");
    b.note(560.0, 340.0, "Full wall: 8 slices and 9 conductances (films + half slices at the ends)");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 72.0 * 3600.0;
    s.dt = 300.0;
    s.out_dt = 1800.0;
    b.p
}
