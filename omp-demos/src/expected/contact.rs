//! Expected values of the contact and friction examples (topic "Contact").
use super::*;

#[rustfmt::skip]
pub const ENTRIES: &[Expected] = &[
    // --- block on a carriage driven at 0.5 m/s, mu = 0.5: a = mu g = 4.905 m/s^2, the block grips after v / a = 0.102 s having slipped s = v^2 / (2 a) = 25.48 mm
    ex("contact_motor_carriage", 0, "Carriage", "position x", Stat::Final, 0.5, Tol::Rel(1e-6), "speed-mode motor: x = v t = 0.5 m at t = 1 s"),
    ex("contact_motor_carriage", 0, "Block", "velocity x", Stat::Final, 0.5, Tol::Rel(1e-3), "block has gripped: same speed as the carriage"),
    ex(
        "contact_motor_carriage",
        0,
        "Block",
        "position x",
        Stat::Final,
        0.5 - 0.5 * 0.5 / (2.0 * 0.5 * 9.81),
        Tol::Abs(5e-4),
        "block lags the carriage by s = v^2 / (2 mu g) = 25.5 mm (0.5 mm covers the grip transient of the contact)",
    ),
    // --- cube on a 30 deg slope with PlainCoulomb friction, mu = 0.3: a = g (sin 30 - mu cos 30) = 2.3563 m/s^2 (rate between 1 s and 3 s, after the stick-slip start)
    ex("contact_plain_coulomb_incline", 0, "Block", "velocity x", Stat::Slope(1.0, 3.0), 9.81 * (0.5 - 0.3 * 0.8660254037844386), Tol::Rel(2e-3), "sliding block: a = g (sin a - mu cos a)"),
    // --- virtual vibratory feeder: parts drift at exactly the commanded 0.2 m/s, the plate stays at rest
    ex("feeder_virtual", 0, "Part 1", "velocity x", Stat::Mean(1.0, 3.0), 0.2, Tol::Rel(1e-3), "commanded feeder speed along x"),
    ex("feeder_virtual", 0, "Part 3", "velocity x", Stat::Mean(1.0, 3.0), 0.2, Tol::Rel(1e-3), "commanded feeder speed along x"),
    ex("feeder_virtual", 0, "Plate", "position x", Stat::MaxAbs, 0.0, Tol::Abs(1e-9), "the plate does not move"),
    // --- 250 grains of radius 12 mm and density 2500 kg/m^3 rest on the dome and the floor: weight 250 m g = 44.38 N; a few grains still lean on the dome at 1.5 s (3 %)
    ex("particles_conveyor", 0, "Floor", "contact force z", Stat::Final, -44.379, Tol::Rel(0.03), "weight of 250 grains, N = 250 (4/3) pi r^3 rho g"),
    // --- steel and aluminium layers (10 mm each, E = 200 / 70 GPa, nu = 0.3 / 0.33) bonded by a tied mortar interface, top face dragged by 10 um (plane strain):
    // two layers in series carry the same shear stress, T = L t delta / (H1/G1 + H2/G2) = 9.804e5 N; the finite strip ends lower it by 0.6 to 0.7 % (2 %)
    ex("solid_bonded_strip_dual_multiplier_cases", 0, "Bonded strip", "tangential contact force T", Stat::Metric, 980392.0, Tol::Rel(0.02), "layers in series in simple shear, standard multipliers"),
    ex("solid_bonded_strip_dual_multiplier_cases", 1, "Bonded strip", "tangential contact force T", Stat::Metric, 980392.0, Tol::Rel(0.02), "layers in series in simple shear, dual multipliers"),
    ex(
        "solid_bonded_strip_dual_multiplier_cases",
        2,
        "Bonded strip",
        "tangential contact force T",
        Stat::Metric,
        980392.0,
        Tol::Rel(0.02),
        "layers in series in simple shear, dual multipliers, plane stress",
    ),
    ex("solid_bonded_strip_dual_multiplier_cases", 0, "Bonded strip", "normal contact force N", Stat::Metric, 10000.0, Tol::Rel(1e-6), "0.2 MPa over 1 m x 50 mm"),
    // --- resin pad (k = 5, rho c = 2.5e6) sliding on cast iron (k = 50, rho c = 3.6e6) at 0.1 m/s, mu = 0.4, N = 4000 N: T = mu N = 1600 N, Q = T v = 160 W.
    // Partition by the effusivity ratio f = sqrt(k rho c)_pad / (sum) = 0.20856 (33.37 W into the pad); with a constant interface conductance h A = 100 W/K
    // q_pad = Q (f + hA R_disc) / (1 + hA (R_pad + R_disc)) with R = H / (k A), R_pad = 1 K/W, R_disc = 0.1 K/W: 14.715 W.
    ex("solid_sliding_contact_conductance_cases", 0, "Pad on disc", "tangential contact force T", Stat::Metric, 1600.0, Tol::Rel(1e-3), "T = mu N"),
    ex("solid_sliding_contact_conductance_cases", 0, "Pad on disc", "frictional power Q", Stat::Metric, 160.0, Tol::Rel(1e-3), "Q = mu N v"),
    ex("solid_sliding_contact_conductance_cases", 0, "Pad on disc", "heat partition into body 1", Stat::Metric, 0.2085622, Tol::Rel(1e-3), "effusivity ratio"),
    ex(
        "solid_sliding_contact_conductance_cases",
        0,
        "Pad on disc",
        "heat out through the block top",
        Stat::Metric,
        33.36995,
        Tol::Rel(1e-3),
        "insulated interface: all of f Q leaves through the pad top",
    ),
    ex(
        "solid_sliding_contact_conductance_cases",
        1,
        "Pad on disc",
        "heat out through the block top",
        Stat::Metric,
        14.71504,
        Tol::Rel(1e-3),
        "constant conductance 5e4 W/(m^2 K): series thermal resistances",
    ),
    ex("solid_sliding_contact_conductance_cases", 1, "Pad on disc", "energy balance (heat out − Q) / Q", Stat::Metric, 0.0, Tol::Abs(1e-9), "all frictional heat leaves through the two sinks"),
    // given heat partition f = 0.1 ... 0.9 into the pad, insulated interface: heat out through the pad top f Q = 16, 48, 80, 112, 144 W
    ex("solid_sliding_contact_given_heat_partition_cases", 0, "Pad on disc", "heat out through the block top", Stat::Metric, 16.0, Tol::Rel(1e-3), "f Q with f = 0.1"),
    ex("solid_sliding_contact_given_heat_partition_cases", 1, "Pad on disc", "heat out through the block top", Stat::Metric, 48.0, Tol::Rel(1e-3), "f Q with f = 0.3"),
    ex("solid_sliding_contact_given_heat_partition_cases", 2, "Pad on disc", "heat out through the block top", Stat::Metric, 80.0, Tol::Rel(1e-3), "f Q with f = 0.5"),
    ex("solid_sliding_contact_given_heat_partition_cases", 3, "Pad on disc", "heat out through the block top", Stat::Metric, 112.0, Tol::Rel(1e-3), "f Q with f = 0.7"),
    ex("solid_sliding_contact_given_heat_partition_cases", 4, "Pad on disc", "heat out through the block top", Stat::Metric, 144.0, Tol::Rel(1e-3), "f Q with f = 0.9"),
    ex("solid_sliding_contact_given_heat_partition_cases", 4, "Pad on disc", "heat out through the base bottom", Stat::Metric, 16.0, Tol::Rel(1e-3), "(1 - f) Q with f = 0.9"),
    // --- spinning disc top (r = 4 cm, t = 1 cm steel -> m = 0.39207 kg, I3 = 3.13657e-4 kg m^2, l = 4 cm above 3 mm tip,
    // initial tilt 15 deg, w3(0) = 120 rad/s, constant axial drag M_drag = 3.1 mN m):
    // Euler axial deceleration dw3/dt = -M_drag / I3 = -9.88342 rad/s^2;
    // slow gyroscopic precession integral phi(t) = int_0^t m g l / (I3 w3(s)) ds = (m g l / M_drag) ln(w3(0)/w3(t)) reaches
    // pi/2 (wy crosses 0 upward) at t = 0.3783 s and pi (wx crosses 0 downward) at t = 0.7448 s (6 % covers cuspidal nutation
    // from release at zero initial precession); CM height stays at r_t + l cos 15 deg = 0.04164 m while w3 > 70 rad/s.
    ex("spinning_top", 0, "Top", "angular speed |ω|", Stat::Slope(0.5, 4.0), -9.88342, Tol::Rel(1e-3), "Euler axial spin deceleration -M_drag / I_3"),
    ex("spinning_top", 0, "Top", "angular velocity y", Stat::CrossUp(0.0), 0.3783, Tol::Rel(6e-2), "quarter-turn precession time from integral of Omega = m g l / (I_3 w_3(t))"),
    ex("spinning_top", 0, "Top", "angular velocity x", Stat::CrossDown(0.0), 0.7448, Tol::Rel(6e-2), "half-turn precession time from integral of Omega = m g l / (I_3 w_3(t))"),
    ex("spinning_top", 0, "Top", "position z", Stat::At(3.0), 0.041637, Tol::Abs(1e-3), "upright gyroscopic precession CM height r_t + l cos(15 deg) while w_3 > 70 rad/s"),
    // --- bouncing spheres under SMC Hertz contact (r = 0.1 m, h_0 = 0.9 m, t_hit = sqrt(2 h_0 / g) = 0.42835 s):
    // instantaneous rebound peak z = r + e^2 h_0 at t_peak = (1 + e) t_hit: Rubber (e = 0.8) -> 0.676 m at 0.7710 s,
    // Spinning (e = 0.6) -> 0.424 m at 0.6854 s (2 % covers gravity impulse during the finite Hertz contact duration).
    ex("bouncing_balls", 0, "Rubber", "position z", Stat::At(0.77103), 0.676, Tol::Rel(1e-2), "SMC Hertz first rebound peak r + e^2 h_0 for e = 0.8"),
    ex("bouncing_balls", 0, "Spinning", "position z", Stat::At(0.68536), 0.424, Tol::Rel(2e-2), "SMC Hertz first rebound peak r + e^2 h_0 for e = 0.6"),
    // --- NSC brick stack knocked down by an r = 0.08 m ball: ball comes to rest on the z = 0 floor at z = r = 0.08 m.
    ex("bricks", 0, "Ball", "position z", Stat::Final, 0.08, Tol::Abs(1e-3), "ball settles on the z = 0 floor with centre height z = r = 0.08 m"),
    // --- bouncing spheres under NSC complementarity contact (r = 0.1 m, h_0 = 0.9 m, dt = 2 ms):
    // first rebound peak z = r + e^2 h_0 at t_peak = (1 + e) sqrt(2 h_0 / g): 0.676 / 0.136 / 0.424 m
    // (2 % on e = 0.2 clay covers the 2 ms NSC time-step discretization).
    ex("collision_nsc", 0, "Rubber", "position z", Stat::At(0.77103), 0.676, Tol::Rel(1e-2), "NSC instantaneous rebound peak r + e^2 h_0 for e = 0.8"),
    ex("collision_nsc", 0, "Clay", "position z", Stat::At(0.51402), 0.136, Tol::Rel(2e-2), "NSC instantaneous rebound peak r + e^2 h_0 for e = 0.2"),
    ex("collision_nsc", 0, "Spinning", "position z", Stat::At(0.68536), 0.424, Tol::Rel(1e-2), "NSC instantaneous rebound peak r + e^2 h_0 for e = 0.6"),
    // --- three frictionless spheres dropped h_0 = 51 mm under Flores (2011) contact (v_imp = sqrt(2 g h_0) = 1.00031 m/s):
    // rebound speed v_r = e v_imp = 1.0003 / 0.9003 / 0.8002 m/s (2.5 % / 4.5 % for e = 0.9 / 0.8 reflect the Flores
    // hysteresis factor chi = 8 (1 - e) / (5 e v_0) derived for e near 1).
    ex("contact_flores_drop", 0, "Rubber", "velocity z", Stat::Max, 1.00031, Tol::Rel(1e-2), "Flores elastic rebound speed v_r = e sqrt(2 g h_0) for e = 1.0"),
    ex("contact_flores_drop", 0, "Clay", "velocity z", Stat::Max, 0.90028, Tol::Rel(2.5e-2), "Flores rebound speed e sqrt(2 g h_0) for e = 0.9"),
    ex("contact_flores_drop", 0, "Spinning", "velocity z", Stat::Max, 0.80025, Tol::Rel(4.5e-2), "Flores rebound speed e sqrt(2 g h_0) for e = 0.8"),
    // --- same 51 mm drop under linear Hooke stiff contact with implicit Newmark (out_dt = 2 ms):
    // rebound speed v_r = e sqrt(2 g h_0) = 1.0003 / 0.9003 / 0.8002 m/s (2..2.5 % covers 2 ms output sampling g dt ~ 0.02 m/s).
    ex("contact_hooke_stiff", 0, "Rubber", "velocity z", Stat::Max, 1.00031, Tol::Rel(2e-2), "Hooke linear spring-dashpot rebound speed e sqrt(2 g h_0) for e = 1.0"),
    ex("contact_hooke_stiff", 0, "Clay", "velocity z", Stat::Max, 0.90028, Tol::Rel(2e-2), "Hooke linear spring-dashpot rebound speed e sqrt(2 g h_0) for e = 0.9"),
    ex("contact_hooke_stiff", 0, "Spinning", "velocity z", Stat::Max, 0.80025, Tol::Rel(2.5e-2), "Hooke linear spring-dashpot rebound speed e sqrt(2 g h_0) for e = 0.8"),
    // --- boxes carried on a 0.8 m/s conveyor belt and discharged into the catch bin (floor z = -0.775 m, box half-height 0.05 m):
    // box travels at belt speed 0.8 m/s on the belt and settles at z = -0.725 m in the bin.
    ex("conveyor", 0, "Box1", "velocity x", Stat::At(0.8), 0.8, Tol::Rel(1e-3), "box locked to conveyor belt speed v_belt = 0.8 m/s"),
    ex("conveyor", 0, "Box1", "position z", Stat::Final, -0.725, Tol::Abs(1e-3), "discharged box rests on z = -0.775 m bin floor with centre z = -0.725 m"),
    // --- 2 kg rigid box on a 0.8 m/s conveyor belt with Coulomb friction mu = 0.25:
    // slip acceleration a = mu g = 2.4525 m/s^2, kinetic traction F_x = mu m g = 4.905 N over [0.08, 0.30] s,
    // stick speed v_x = 0.80 m/s with zero traction after t_s = v_belt / (mu g) = 0.3262 s, and normal load F_z = m g = 19.62 N.
    ex("conveyor_friction_force", 0, "Box", "velocity x", Stat::Slope(0.08, 0.30), 0.25 * 9.81, Tol::Rel(1e-3), "Coulomb slip acceleration a = mu g = 2.4525 m/s^2"),
    ex("conveyor_friction_force", 0, "Box", "velocity x", Stat::Final, 0.8, Tol::Rel(1e-4), "box locks to conveyor belt speed v_belt = 0.8 m/s after stick"),
    ex("conveyor_friction_force", 0, "Traction", "fx", Stat::Mean(0.08, 0.30), 0.25 * 2.0 * 9.81, Tol::Rel(1e-3), "kinetic Coulomb traction F_x = mu m g = 4.905 N during slip"),
    ex("conveyor_friction_force", 0, "Traction", "fx", Stat::Mean(0.5, 1.0), 0.0, Tol::Abs(1e-6), "zero net traction once the box sticks at constant belt speed"),
    ex("conveyor_friction_force", 0, "Traction", "fz", Stat::Mean(0.1, 1.0), 2.0 * 9.81, Tol::Rel(1e-4), "normal belt support balances box weight F_z = m g = 19.62 N"),
    // --- three solid spheres (r = 0.1 m) launched at v_0 = 3 m/s with mu = 0.05, 0.2, 0.6 (SMC Hertz):
    // sliding deceleration -mu g; pure rolling without slip at v* = (5/7) v_0 = 2.14286 m/s and w* = v* / r = 21.4286 rad/s.
    ex("friction", 0, "Ball_mu0.05", "velocity x", Stat::Slope(0.2, 1.4), -0.05 * 9.81, Tol::Rel(1e-3), "Coulomb sliding deceleration a = -mu g for mu = 0.05"),
    ex("friction", 0, "Ball_mu0.05", "velocity x", Stat::Final, 15.0 / 7.0, Tol::Rel(1e-3), "solid sphere pure-rolling speed (5/7) v_0 (mu = 0.05)"),
    ex("friction", 0, "Ball_mu0.2", "velocity x", Stat::Final, 15.0 / 7.0, Tol::Rel(1e-3), "solid sphere pure-rolling speed (5/7) v_0 (mu = 0.2)"),
    ex("friction", 0, "Ball_mu0.2", "angular velocity y", Stat::Final, 150.0 / 7.0, Tol::Rel(1e-3), "solid sphere pure-rolling spin w* = (5/7) v_0 / r"),
    ex("friction", 0, "Ball_mu0.6", "velocity x", Stat::Final, 15.0 / 7.0, Tol::Rel(1e-3), "solid sphere pure-rolling speed (5/7) v_0 (mu = 0.6)"),
    // --- sinusoidal heightfield terrain (A = 0.25 m, lambda = 4 m):
    // DropSphere dropped H_0 = 0.80 m reaches v_imp = -sqrt(2 g H_0) = -3.9618 m/s (1.5 % covers 10 ms output sampling);
    // RollSphere rolling down Delta z = 0.1031 m reaches v_max = sqrt((10/7) g Delta z) = 1.202 m/s (2.5 % covers initial clearance drop).
    ex("heightfield_bouncing_spheres", 0, "DropSphere", "velocity z", Stat::Min, -3.961818, Tol::Rel(1.5e-2), "free-fall impact speed -sqrt(2 g H_0) = -3.962 m/s on heightfield valley floor"),
    ex("heightfield_bouncing_spheres", 0, "RollSphere", "speed |v|", Stat::Max, 1.202, Tol::Rel(2.5e-2), "no-slip rolling energy conservation sqrt((10/7) g Delta z) into sinusoidal valley"),
    // --- ISO M20x3 hydroelastic nut-on-bolt thread rundown (P = 3 mm, r_m = 9.188 mm, alpha = 30 deg, mu = 0.15, F_z = 50 N, omega = 4 pi rad/s):
    // helical advance dz/dt = P omega / (2 pi) = 6.000 mm/s, axial support fz = +50.0 N,
    // V-thread power-screw torque |tau| = F_z r_m tan(lambda + atan(mu / cos 30 deg)) = 0.10439 N m (1 % covers 16-sample patch quadrature).
    ex("hydroelastic_nut_bolt_thread", 0, "Nut", "position z", Stat::Slope(0.1, 0.5), 0.006, Tol::Rel(1e-3), "helical lead rate dz/dt = P omega / (2 pi) = 6.000 mm/s"),
    ex("hydroelastic_nut_bolt_thread", 0, "ThreadContact", "fz", Stat::Mean(0.1, 0.5), 50.0, Tol::Rel(1e-3), "steady axial thread reaction balances 50.0 N applied load"),
    ex("hydroelastic_nut_bolt_thread", 0, "ThreadContact", "tz", Stat::Mean(0.1, 0.5), -0.104390, Tol::Rel(1e-2), "ISO 60 deg V-thread mechanical advantage -F_z r_m tan(lambda + phi')"),
    // --- 2 kg sphere (R = d_ref = 0.10 m, E_h = 1 MPa) resting on a plane through hydroelastic pressure-patch contact:
    // F_n = pi E_h delta^2 (R - delta / 3) / d_ref = m g = 19.62 N -> exact cubic root delta = 2.50957 mm,
    // peak pressure E_h delta / d_ref = 25095.7 Pa, circular patch area pi (2 R delta - delta^2) = 1.55702e-3 m^2.
    ex("hydroelastic_sphere_on_plane", 0, "Contact", "fz", Stat::Mean(1.0, 1.5), 2.0 * 9.81, Tol::Rel(5e-3), "hydroelastic normal contact force balances sphere weight m g = 19.62 N"),
    ex("hydroelastic_sphere_on_plane", 0, "Contact", "max_penetration", Stat::Mean(1.0, 1.5), 2.50957e-3, Tol::Rel(5e-3), "hydroelastic pressure-integral equilibrium penetration delta = 2.510 mm"),
    ex("hydroelastic_sphere_on_plane", 0, "Contact", "peak_pressure", Stat::Mean(1.0, 1.5), 25095.7, Tol::Rel(5e-3), "hydroelastic peak patch pressure E_h delta / d_ref = 25.10 kPa"),
    ex("hydroelastic_sphere_on_plane", 0, "Contact", "patch_area", Stat::Mean(1.0, 1.5), 1.55702e-3, Tol::Rel(5e-3), "hydroelastic circular patch area pi (2 R delta - delta^2)"),
    // --- five-ball Newton's cradle (R = 25 mm, L = 0.40 m, released at 30 deg -> h_0 = 53.590 mm, SMC Hertz e = 0.998):
    // Ball 1 impact speed v_1 = L sqrt(2 g h_0 / (L^2 + 0.4 R^2)) = 1.02459 m/s;
    // 4 sequential binary collisions transfer v_5 = v_1 ((1 + e) / 2)^4 = 1.02050 m/s and climb h_5 = h_0 ((1 + e) / 2)^8 = 53.163 mm.
    ex("newtons_cradle", 0, "Ball1", "velocity x", Stat::Max, 1.02459, Tol::Rel(5e-3), "Ball 1 bottom-of-swing speed from energy conservation with sphere rotary inertia"),
    ex("newtons_cradle", 0, "Ball5", "velocity x", Stat::Max, 1.02050, Tol::Rel(5e-3), "Ball 5 launch speed v_1 ((1 + e) / 2)^4 after four binary collisions (e = 0.998)"),
    ex("newtons_cradle", 0, "Ball5", "position z", Stat::Max, 0.053163, Tol::Rel(5e-3), "Ball 5 climb height h_0 ((1 + e) / 2)^8 = 53.16 mm"),
    // --- 3D LiDAR + bouncing box perception scene:
    // near face of TargetBox lies at exact range 3.000 m from Lidar; box (half-height 0.40 m, h_0 = 1.40 m, e = 0.85)
    // rebounds to z_peak = 0.40 + e^2 h_0 = 1.4115 m at t_peak = (1 + e) sqrt(2 h_0 / g) = 0.988 s.
    ex("sensor_camera_lidar_raw_capture", 0, "Lidar", "nearest range", Stat::At(0.10), 3.0, Tol::Abs(1e-3), "exact geometric range from Lidar origin to TargetBox near face = 3.000 m"),
    ex("sensor_camera_lidar_raw_capture", 0, "TargetBox", "position z", Stat::At(0.988), 0.40 + 0.85 * 0.85 * 1.40, Tol::Rel(5e-3), "TargetBox first rebound apex 0.40 + e^2 h_0 = 1.4115 m"),
    // --- plane-strain Hertz line contact of a 10 mm steel roller on a steel block (Johnson 1985, sec. 4.2):
    // for P = 4.2609 MN/m, E* = E / (2 (1 - nu^2)), Hertz peak pressure p_0 = 2 P / (pi a) = 3.95595 GPa.
    ex("solid_hertz_contact", 0, "Roller on plate", "peak contact pressure", Stat::Metric, 3.95595e9, Tol::Rel(5e-3), "Hertz line contact peak pressure p_0 = 2 P / (pi a), Johnson (1985) sec. 4.2"),
    ex("solid_hertz_contact", 0, "Roller on plate", "peak pressure deviation from Hertz", Stat::Metric, 0.0, Tol::Abs(5e-3), "FE mortar peak contact pressure agrees with Hertz solution within 0.5 %"),
    // --- resin brake pad sliding on cast iron (N = 4000 N, mu = 0.4, v = 0.1 m/s, h = 5e4 W/(m^2 K)):
    // T = mu N = 1600 N, Q = mu N v = 160 W, effusivity partition f = 0.208562, pad top heat out 14.715 W, energy balance = 0.
    ex("solid_sliding_frictional_heating", 0, "Pad on disc", "normal contact force N", Stat::Metric, 4000.0, Tol::Rel(1e-4), "applied normal load 2 MPa over 40 mm x 50 mm pad"),
    ex("solid_sliding_frictional_heating", 0, "Pad on disc", "tangential contact force T", Stat::Metric, 1600.0, Tol::Rel(1e-3), "full-slip Coulomb tangential force T = mu N = 1600 N"),
    ex("solid_sliding_frictional_heating", 0, "Pad on disc", "frictional power Q", Stat::Metric, 160.0, Tol::Rel(1e-3), "frictional dissipation Q = mu N v = 160 W"),
    ex("solid_sliding_frictional_heating", 0, "Pad on disc", "heat partition into body 1", Stat::Metric, 0.2085622, Tol::Rel(1e-3), "Blok (1937) thermal effusivity partition ratio"),
    ex(
        "solid_sliding_frictional_heating",
        0,
        "Pad on disc",
        "heat out through the block top",
        Stat::Metric,
        14.71504,
        Tol::Rel(1e-3),
        "steady series thermal resistance balance with interface conductance 5e4 W/(m^2 K)",
    ),
    ex("solid_sliding_frictional_heating", 0, "Pad on disc", "energy balance (heat out − Q) / Q", Stat::Metric, 0.0, Tol::Abs(1e-9), "global thermal energy conservation heat out = Q"),
    // --- VBD woven cloth (0.8 x 0.8 x 0.002 m, rho = 400 kg/m^3 -> m = 0.512 kg) draped over a fixed sphere:
    // entire skirt hangs clear of floor, so sphere carries full cloth weight -m g = -5.0227 N (2 % covers residual skirt sway at 0.6..1.0 s).
    ex("vbd_cloth_drape_contact", 0, "Cloth", "rigid_fz", Stat::Mean(0.6, 1.0), -0.512 * 9.81, Tol::Rel(2e-2), "draped cloth static equilibrium transfers full weight -m g = -5.023 N to sphere"),
    // --- VBD elastic cable (L = span = 1.00 m, R = 10 mm, rho = 1200 kg/m^3, E = 1.5 MPa) pinned at both ends:
    // exact Irvine (1981) elastic catenary gives H = 6.373 N, max sag 0.07205 m and mean drop 0.04784 m (com_z = 0.45216 m).
    ex("vbd_hanging_cable_catenary", 0, "Cable", "com_z", Stat::Final, 0.452158, Tol::Rel(2e-3), "Irvine (1981) elastic catenary centre-of-mass height 0.5 - 0.04784 m"),
    ex("vbd_hanging_cable_catenary", 0, "Cable", "max_disp", Stat::Final, 0.072052, Tol::Rel(5e-3), "Irvine (1981) elastic catenary maximum midpoint sag = 0.07205 m"),
    // --- VBD Neo-Hookean elastomer cube (0.12^3 m^3, rho = 1000 kg/m^3 -> m = 1.728 kg) pinched and lifted by rigid pads:
    // suspended vertical reaction equals exact block weight -m g = -16.9517 N.
    ex("vbd_soft_block_pinch_carry", 0, "SoftCube", "rigid_fz", Stat::Final, -1.728 * 9.81, Tol::Rel(2e-3), "lifted soft elastomer cube static weight balance -m g = -16.952 N"),
    // --- VBD Neo-Hookean column (h = 0.20 m, rho = 1000 kg/m^3, E = 100 kPa) on a frictionless floor under self weight:
    // uniaxial small-strain sag: top displacement rho g h^2 / (2 E) = 1.962 mm, CoM height h/2 - rho g h^2 / (3 E) = 0.098692 m
    // (2 % on max_disp covers Neo-Hookean geometric nonlinearity at 2 % base strain).
    ex(
        "vbd_soft_column_self_weight",
        0,
        "Column",
        "com_z",
        Stat::Final,
        0.1 - 1000.0 * 9.81 * 0.04 / (3.0 * 1.0e5),
        Tol::Rel(2e-3),
        "uniaxial self-weight CoM height h/2 - rho g h^2 / (3 E) = 0.098692 m",
    ),
    ex("vbd_soft_column_self_weight", 0, "Column", "max_disp", Stat::Final, 1000.0 * 9.81 * 0.04 / (2.0 * 1.0e5), Tol::Rel(2e-2), "uniaxial self-weight top compression rho g h^2 / (2 E) = 1.962 mm"),
];
