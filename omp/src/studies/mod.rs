//! Study workflows on top of the component library: efficiency maps of permanent-magnet machines
//! ([`effmap`]: MTPA / field weakening / MTPV operation, torque-speed-efficiency maps exported as E1
//! lookup tables) and drive-cycle / mission studies ([`drive_cycle`]: WLTP class 3, FTP-75, NEDC and US06 speed
//! traces through a road-load model and the machine map).

pub mod cycle_data;
pub mod drive_cycle;
pub mod effmap;
