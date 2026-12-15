#![allow(unused_imports)]
use super::rom_kit::{full_wall_row, train_wall_rom, Wall};
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};
use omp_core::rom::io::RomFile;

/// A brick wall between a heated room and the outdoors, as a lumped RC ladder (the full model) and as
/// an operator-inference ROM on two heat interfaces (`rom_thermal`), side by side.
///
/// Wall: L = 0.1 m, k = 0.7 W/(m K), ρc = 1.4 MJ/(m³ K), A = 10 m², films h_in = 8 and h_out = 25 W/(m² K),
/// N = 8 slices (Incropera et al. 2007, *Fundamentals of Heat and Mass Transfer*, 6th ed., §3.1 and §5.10:
/// finite-volume RC network of a plane wall). Room: C = 0.2 MJ/K, heater 1 kW from t = 0, outdoors 0 °C.
///
/// Analytic check: steady room temperature `T_out + P (1/(h_in A) + L/(k A) + 1/(h_out A)) = 273.15 K + 30.79 K`,
/// steady mid-plane temperature `T_out + P (1/(h_out A) + L/(2 k A)) = 284.29 K`, steady heat flow through the
/// wall = P. The ROM (3 states, trained on the 8-node ladder) follows the full wall to about 0.01 K.
pub fn build() -> Project {
    let w = Wall::default();
    let rom_json = match train_wall_rom(&w).and_then(|s| serde_json::to_string(&RomFile::System(s)).map_err(|e| e.to_string())) {
        Ok(s) => s,
        Err(e) => format!("{{\"error\": \"{e}\"}}"),
    };
    let dt_total = w.r_total();
    let mut b = B::new(
        "Wall ROM on heat interfaces vs the full RC wall",
        &format!(
            "A room heated with 1 kW loses heat to the outdoors (0 °C) through a 0.1 m brick wall (k = 0.7 W/(m K), \
rho c = 1.4 MJ/(m^3 K), 10 m^2, film coefficients 8 W/(m^2 K) inside and 25 W/(m^2 K) outside). Top row: the wall is a \
reduced-order model (Thermal ROM, 3 states) with two heat interfaces, trained by operator inference on the 8-slice RC \
ladder when the example is built and embedded in the model; it takes the room and outdoor temperatures and returns the heat \
flows into the wall, solved implicitly with the network. Bottom row: the same 8-slice wall built from Thermal Masses and \
Conductions. Both rooms start at 0 °C and heat up over 72 h. Analytic check: the steady room temperature is \
T_out + P (1/(h_in A) + L/(k A) + 1/(h_out A)) = 273.15 K + {:.2} K = {:.2} K, reached by both rooms at the end \
(Room A | temperature, Room B | temperature); the steady mid-plane temperature is T_out + P (1/(h_out A) + L/(2 k A)) = \
{:.2} K (Wall ROM | mid-plane temperature; mean of Slice 4 and Slice 5 in the full wall); at steady state 'heat flow 1' \
(room into the wall) = 1000 W and 'heat flow 2' (outdoors into the wall) = -1000 W. Room A follows Room B to about 0.01 K \
during the whole transient. The heat the network gave to the ROM ('heat absorbed') equals the heat stored in the full wall \
plus the heat it passed to the outdoors, and the ROM's 'coupling residual' stays at round-off.",
            w.p * dt_total,
            273.15 + w.p * dt_total,
            273.15 + w.p * (1.0 / (w.h_out * w.area) + w.l / (2.0 * w.k * w.area))
        ),
    );
    let t0 = 273.15;
    // top row: reduced wall
    let heater_a = b.add("th_heat_source", "Heater A", 0.0, 0.0, &[("P", fc(w.p))]);
    let room_a = b.add("th_mass", "Room A", 130.0, 0.0, &[("c", n(w.c_room)), ("T0", n(t0))]);
    let rom = b.add("rom_thermal", "Wall ROM", 700.0, 0.0, &[("source", ch("Embedded in the model")), ("rom_data", txt(&rom_json))]);
    let out_a = b.add("th_temperature", "Outdoor A", 1290.0, 0.0, &[("T", fc(t0))]);
    b.con(heater_a, "node", room_a, "node");
    b.con(room_a, "node", rom, "heat1");
    b.con(rom, "heat2", out_a, "node");
    // bottom row: full 8-slice wall
    let y = 240.0;
    full_wall_row(&mut b, &w, y, ("Heater B", "Room B", "Outdoor B"), t0);
    for c in b.p.components.iter_mut() {
        if c.name == "Wall ROM" {
            c.size = Some([900.0, 64.0]);
        }
    }
    b.note(560.0, -70.0, "Reduced wall: 3-state operator-inference ROM, embedded (heat1 = room side, heat2 = outdoor side)");
    b.note(560.0, y + 140.0, "Full wall: 8 slices (Thermal Mass) and 9 conductances (films + half slices at the ends)");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 72.0 * 3600.0;
    s.dt = 300.0;
    s.out_dt = 1800.0;
    b.p
}
