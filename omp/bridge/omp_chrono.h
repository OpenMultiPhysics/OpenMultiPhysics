// =============================================================================
// omp_chrono — flat C API over Project Chrono (Chrono::Core, Chrono::Modal, Chrono::Vehicle).
//
// Every physics object is a genuine Chrono object (ChBody, ChLinkMate*, ChLinkLock*,
// ChShaft*, all ChElement* types of Chrono::FEA, the multiphysics ChFEModel* framework,
// ChModalAssembly, ChHydraulicActuator2, Chrono::Vehicle vehicles, ...). This layer only
// creates them, steps the ChSystem, and reads state back for the Rust front end.
//
// Conventions
//  * All handles are small non-negative integers; a negative return value is an
//    error (see omp_last_error).
//  * Frame references (for joints and motors) are given as (kind, id):
//      kind = OMP_REF_GROUND (id ignored), OMP_REF_BODY, or OMP_REF_NODE (FEA node).
//  * Functions of time (ChFunction) are created with omp_function and referenced by id;
//    an id < 0 means "constant 1" (or "none" where documented).
// =============================================================================
#ifndef OMP_CHRONO_H
#define OMP_CHRONO_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Bridge ABI version. Increment on any breaking change to omp_chrono.h function
// signatures, enum discriminants, or struct layouts.
#define OMP_BRIDGE_ABI_VERSION 1

typedef struct OmpSys OmpSys;

enum { OMP_REF_GROUND = -1, OMP_REF_BODY = 0, OMP_REF_NODE = 1 };

// Named C ABI enums matching the integer discriminants passed across the FFI boundary.
// All C API function signatures continue taking `int` for 100% ABI and source compatibility.

enum OmpJointType {
    OMP_JOINT_REVOLUTE = 0,
    OMP_JOINT_SPHERICAL = 1,
    OMP_JOINT_PRISMATIC = 2,
    OMP_JOINT_CYLINDRICAL = 3,
    OMP_JOINT_UNIVERSAL = 4,
    OMP_JOINT_FIXED = 5,
    OMP_JOINT_DISTANCE = 6,
    OMP_JOINT_PLANAR = 7,
    OMP_JOINT_PARALLEL = 8,
    OMP_JOINT_ORTHOGONAL = 9,
    OMP_JOINT_DISTANCE_Z = 10,
    OMP_JOINT_POINT_LINE = 11,
    OMP_JOINT_POINT_PLANE = 12,
    OMP_JOINT_OLDHAM = 13,
    OMP_JOINT_REVOLUTE_PRISMATIC = 14,
    OMP_JOINT_ALIGN = 15,
    OMP_JOINT_GENERIC = 16,
    OMP_JOINT_REVOLUTE_LIMITS = 17,
    OMP_JOINT_PRISMATIC_LIMITS = 18,
    OMP_JOINT_REVOLUTE_SPHERICAL = 19,
    OMP_JOINT_REVOLUTE_TRANSLATIONAL = 20,
};

enum OmpSolverKind {
    OMP_SOLVER_SPARSE_LU = 0,
    OMP_SOLVER_SPARSE_QR = 1,
    OMP_SOLVER_BB = 2,
    OMP_SOLVER_APGD = 3,
    OMP_SOLVER_PSOR = 4,
    OMP_SOLVER_ADMM = 5,
    OMP_SOLVER_PARDISO_MKL = 6,
    OMP_SOLVER_MUMPS = 7,
    OMP_SOLVER_HYBRID_VI = 8,
};

enum OmpElemCode {
    OMP_ELEM_BEAM_EULER = 0,
    OMP_ELEM_BEAM_IGA = 1,
    OMP_ELEM_BEAM_TIMOSHENKO = 2,
    OMP_ELEM_BEAM_TIMOSHENKO_FPM = 3,
    OMP_ELEM_BEAM_ANCF_3243 = 4,
    OMP_ELEM_BEAM_ANCF_3333 = 5,
    OMP_ELEM_CABLE_ANCF = 6,
    OMP_ELEM_BAR = 7,
    OMP_ELEM_SPRING = 8,
    OMP_ELEM_SHELL_REISSNER4 = 20,
    OMP_ELEM_SHELL_ANCF_3423 = 21,
    OMP_ELEM_SHELL_ANCF_3443 = 22,
    OMP_ELEM_SHELL_ANCF_3833 = 23,
    OMP_ELEM_SHELL_BST = 24,
    OMP_ELEM_TETRA_4 = 40,
    OMP_ELEM_TETRA_10 = 41,
    OMP_ELEM_HEXA_8 = 42,
    OMP_ELEM_HEXA_20 = 43,
    OMP_ELEM_HEXA_ANCF_3813 = 44,
    OMP_ELEM_HEXA_ANCF_3813_9 = 45,
    OMP_ELEM_HEXA_ANCF_3843 = 46,
    OMP_ELEM_TETRA_4_P = 47,
};

enum OmpIntegratorKind {
    OMP_INTEGRATOR_EULER_IMPLICIT_LINEARIZED = 0,
    OMP_INTEGRATOR_EULER_IMPLICIT = 1,
    OMP_INTEGRATOR_HHT = 2,
    OMP_INTEGRATOR_NEWMARK = 3,
    OMP_INTEGRATOR_LEAPFROG = 4,
    OMP_INTEGRATOR_EULER_EXPLICIT_II = 5,
    OMP_INTEGRATOR_EULER_SEMI_IMPLICIT = 6,
};

enum OmpContactModel {
    OMP_CONTACT_HERTZ = 0,
    OMP_CONTACT_HOOKE = 1,
    OMP_CONTACT_FLORES = 2,
    OMP_CONTACT_PLAIN_COULOMB = 3,
};

// ---- system ------------------------------------------------------------------
// nsc != 0: ChSystemNSC (non-smooth complementarity contact), else ChSystemSMC (smooth penalty contact)
OmpSys* omp_create(int nsc);
// Steady-state frequency response of the system linearized at its current state:
// [K(1 + i·eta) + iωR − ω²M, Cqᵀ; Cq, 0] [x; λ] = [F; 0] at each frequency (Hz). The harmonic
// load vector F comes from the load functions, which must be sin(2πt + φ)·A during this call.
// Responses are kept for omp_freq_show / omp_freq_maxabs. Returns the number of DOF.
int omp_freq_response(OmpSys* s, const double* freqs, int nf, double eta);
// The same in two steps, so that results can be used while the rest is still to be solved:
// omp_freq_prepare linearizes the system and allocates the responses (returns the number of DOF),
// omp_freq_solve then solves the frequency indices [k0, k1) (in parallel); those columns can be
// shown right away.
int omp_freq_prepare(OmpSys* s, const double* freqs, int nf, double eta);
int omp_freq_solve(OmpSys* s, int k0, int k1);
// Cancel flag (one byte, nonzero = stop; null clears it) polled by long solves such as
// omp_freq_response, which then fail with "stopped by user". It must outlive its use.
void omp_set_cancel(OmpSys* s, const unsigned char* flag);
// state x0 + scale·Re(X_k e^{iφ}), velocity scale·Re(iω X_k e^{iφ})
int omp_freq_show(OmpSys* s, int k, double phase, double scale);
double omp_freq_maxabs(OmpSys* s, int k);
// multicore: ChSystemMulticoreSMC / NSC (Chrono::Multicore) when built with it; threads: OpenMP
// threads of the system (0 = all cores)
OmpSys* omp_create_ex(int nsc, int multicore, int threads);
int omp_multicore_available(void);
int omp_is_multicore(OmpSys* s);
// collision envelope of a Chrono::Multicore system (its collision system ignores the global defaults)
void omp_set_multicore_envelope(OmpSys* s, double envelope);
void omp_destroy(OmpSys* s);
const char* omp_last_error(const OmpSys* s);
const char* omp_chrono_version(void);
int omp_bridge_abi_version(void);
void omp_set_gravity(OmpSys* s, const double g[3]);
// Chrono data directory (vehicle JSON files etc.)
void omp_set_data_path(const char* path);

// ---- ChFunction --------------------------------------------------------------
// kind 0 const [v]; 1 ramp [y0, slope]; 2 sine [amp, freq_hz, phase_rad, offset];
//      3 sine-step [t0, y0, t1, y1]; 4 table [x0,y0, x1,y1, ...] (linear);
//      5 polynomial [c0, c1, ...]; 6 square pulse [t_on, t_off, value]
int omp_function(OmpSys* s, int kind, const double* p, int np);
double omp_function_eval(OmpSys* s, int fn, double t);
// time derivative of a function (analytic or finite difference, whatever ChFunction::GetDer gives)
double omp_function_der(OmpSys* s, int fn, double t);
// Sets the value of a constant function (kind 0) between steps: loads that read it pick the new
// value up in their next pre-step update (co-simulation with the lumped thermal network).
void omp_function_set_const(OmpSys* s, int fn, double v);
// Wraps an existing function (or constant 0 if base_fn < 0) in a live-overridable function.
int omp_function_wrap_live(OmpSys* s, int base_fn);
// Enables or disables the live override on a function created with omp_function_wrap_live (value v and first derivative dv).
void omp_function_set_override(OmpSys* s, int fn, int enable, double v, double dv);

// ---- rigid bodies -------------------------------------------------------------
// shape 0 box [lx, ly, lz]; 1 sphere [r]; 2 cylinder [r, length, axis 0/1/2];
//       3 ellipsoid [a, b, c]; 4 convex hull (pts);
//       5 triangle mesh (OBJ path, dims[0] = scale, dims[1] = optional collision swept sphere radius [m]:
//         0 = default 0.002 m, > 0 = explicit radius, < 0 = exact 0.0);
//       6 point mass (no geometry); 7 capsule [r, height, axis 0/1/2] (total length = height + 2*r);
//       8 cone [r, height, axis 0/1/2] (base at -height/2, apex at +height/2 along +axis; ChBodyAuxRef COM at -height/4)
// mass_mode 0 from density; 1 given mass, inertia scaled from the shape; 2 given mass and
//       inertia [Ixx, Iyy, Izz, Ixy, Ixz, Iyz]
// rolling / spinning: rolling and spinning friction coefficients [m] of the contact material (resistance torque =
//       coefficient x normal force, 0 = off)
int omp_body_add(OmpSys* s, int shape, const double dims[3], const double* pts, int npts, const char* path,
                 int mass_mode, double density, double mass, const double inertia[6], const double pos[3],
                 const double quat[4], const double vel[3], const double angvel[3], int fixed, int collide,
                 double friction, double restitution, double young, double rolling, double spinning);
// Standalone rigid heightfield body (ChBody + watertight ChTriangleMeshConnected collision & visual, no Chrono::Vehicle).
// Regular grid: nx >= 2 samples in [-lx/2, +lx/2], ny >= 2 samples in [-ly/2, +ly/2], row-major heights[iy * nx + ix] [m].
// swept_radius [m]: outward sphere-swept collision thickness (< 0 defaults to 0.002 m).
// fixed != 0: immovable terrain body; fixed == 0: movable body with mass [kg] and AABB inertia.
int omp_body_add_heightfield(OmpSys* s, int nx, int ny, double lx, double ly, const double* heights,
                             const double pos[3], const double quat[4], int fixed, double mass, double swept_radius,
                             double friction, double restitution, double young, double rolling, double spinning);
// out: pos[3], quat[4] (w,x,y,z), vel[3], angvel_abs[3], acc[3]   (16 values)
void omp_body_get(OmpSys* s, int body, double out[16]);
// Batched rigid-body state readout: writes 16 doubles per body (same layout as omp_body_get) into out16.
// Returns 0 on success, -1 on invalid arguments or body id.
int omp_bodies_get_batch(OmpSys* s, const int* ids, int count, double* out16);
// Lightweight O(1) active contact count of the system (0 if s is null).
int omp_num_contacts(OmpSys* s);
// Collision model of a body as applied: out = envelope [m], safe margin [m], number of collision shapes (a long cylinder or
// slender box collides as a compound of segments), 1 if collision is enabled
void omp_body_collision(OmpSys* s, int body, double out[4]);
// Slender boxes collide as compounds of segments too (boxes = 0: off): set when curved shapes can touch them; before the bodies
void omp_set_collision_split(OmpSys* s, int boxes);
int omp_nodes_set_vel(OmpSys* s, int first, int count, const double vel[3]);
int omp_body_set_com(OmpSys* s, int body, const double com[3]);
// out: angacc_abs[3], contact force[3], contact torque[3], kinetic energy, mass, potential energy
void omp_body_get_ext(OmpSys* s, int body, double out[12]);
// Force (is_torque = 0) or torque (1) applied each step: value = dir * f(t).
int omp_body_load(OmpSys* s, int body, int is_torque, const double point[3], const double dir[3], int local, int fn);
// out: kinetic energy of bodies, kinetic energy of shafts, gravitational potential energy, contacts
void omp_energy(OmpSys* s, double out[4]);
double omp_elastic_energy(OmpSys* s);
// Contact statistics: out = [contacts, deepest penetration, largest normal force, summed normal force,
// contacts of `body` (-1: none)]
void omp_contact_stats(OmpSys* s, int body, double out[5]);
// Tangential friction force statistics for a body (body_id >= 0) or the whole system (body_id < 0):
// tang_sum [N], tang_max [N], and count of sliding contacts (|Ft| >= 0.99 * mu * Fn or nonzero slip).
// Any output pointer may be NULL. Returns matched contact count (0 if none or invalid).
int omp_contact_friction_stats(OmpSys* s, int body_id, double* tang_sum, double* tang_max, int* sliding_count);
// FE contact force and pressure statistics for an FE part (part_id >= 0) or multiphysics solid (part_id < 0,
// solid = -part_id - 1): normal_sum [N], tang_sum [N], max_pressure [Pa]. Any output pointer may be NULL.
// Returns matched FE contact count (0 if none or invalid).
int omp_fe_contact_stats(OmpSys* s, int part_id, double* normal_sum, double* tang_sum, double* max_pressure);
// Time stepper / solver diagnostics of the last Chrono step: [Newton iterations of the implicit time stepper,
// iterative solver iterations, iterative solver error, Chrono step wall time [s], Chrono mechanics-only
// real-time factor (Chrono step wall time / Chrono step size)]
void omp_solver_stats(OmpSys* s, double out[5]);
// Detailed per-step Chrono internal timers [s] from the last Chrono step and cumulative counts:
// timers = [step, advance, setup, update, collision, collision_broad, collision_narrow,
//           jacobian, ls_setup, ls_solve] (10 doubles; nullable).
// total_steps and factorizations (nullable) receive cumulative counts since system creation.
void omp_solver_detail_timers(OmpSys* s, double timers[10], uint64_t* total_steps, uint64_t* factorizations);
// Largest norm of the constraint residual over all links of the system
double omp_max_violation(OmpSys* s);
// Contact points of the system with their forces (absolute frame): up to `cap` of the strongest, as
// x, y, z, fx, fy, fz per contact in `out` (6 * cap doubles). Returns the number written
int omp_contacts(OmpSys* s, int cap, double* out);
// ChConveyor
int omp_conveyor_add(OmpSys* s, const double pos[3], const double quat[4], double lx, double ly, double lz,
                     double speed, double friction);

// ---- links between frames ------------------------------------------------------
// type 0 revolute, 1 spherical, 2 prismatic, 3 cylindrical, 4 universal, 5 fixed,
//      6 distance (pos -> pos2), 7 planar (normal = axis), 8 parallel, 9 orthogonal,
//      10 distance along Z [d], 11 point-line, 12 point-plane, 13 oldham, 14 revolute-prismatic,
//      15 align, 16 generic [cx, cy, cz, crx, cry, crz], 17 revolute with limits [min, max],
//      18 prismatic with limits [min, max], 19 revolute-spherical (pos on A, axis, pos2 on B),
//      20 revolute-translational (pos on A, axis, pos2 on B, extra = translation dir x)
int omp_joint_add(OmpSys* s, int type, int ka, int ia, int kb, int ib, const double pos[3], const double axis[3],
                  const double pos2[3], const double* extra, int nextra);
// ChLinkTSDA (bodies; id < 0 = ground). Rest length l0 < 0: initial length.
// fn_defl >= 0: nonlinear spring force F(length - l0) (k ignored).
int omp_tsda_add(OmpSys* s, int ia, int ib, const double pa[3], const double pb[3], double k, double c, double l0,
                 int fn_force, int fn_defl);
int omp_rsda_add(OmpSys* s, int ia, int ib, const double pos[3], const double axis[3], double k, double c,
                 double angle0, int fn_torque);
// Bushing: type 0 generic 6-DOF (ChLoadBodyBodyBushingGeneric), 1 spherical.
// k = [kx ky kz krx kry krz], c likewise, frame at pos with Z = axis.
int omp_bushing_add(OmpSys* s, int type, int ia, int ib, const double pos[3], const double axis[3],
                    const double k[6], const double c[6]);
// Body-body load whose force law is evaluated by a callback (ChLoadBodyBody, numerical Jacobian), for force
// elements computed outside Chrono (bearings). The load frame is at pos with Z = axis on both bodies (ia / ib < 0:
// ground). law(ctx, mode, in, out, nout): in[13] = position, rotation (tilt of the Z axis of A about X and Y, angle of
// the X axis of A about Z), velocity and angular velocity of the frame on A relative to the frame on B (expressed in
// B), then the time; mode 0: out[0..6] = force and torque on A (in frame B, about the origin of frame A; the opposite
// wrench acts on B); mode 1: out[0..ndiag] = diagnostic values; mode 2: commit the state at the start of a time step
// (out unused). The bridge owns ctx and calls free_fn(ctx) when the load is destroyed, or at once when the call fails.
// Item outputs: the ndiag values.
typedef int (*omp_bodybody_law_fn)(void* ctx, int mode, const double* in, double* out, int nout);
typedef void (*omp_bodybody_free_fn)(void* ctx);
int omp_bodybody_law_add(OmpSys* s, int ia, int ib, const double pos[3], const double axis[3],
                         omp_bodybody_law_fn law, omp_bodybody_free_fn free_fn, void* ctx, int ndiag);
// 3D couplings between bodies:
//   type 0 gear (ChLinkLockGear):
//     np == 5:  p = [ra, rb, epicyclic, alpha_deg, beta_deg] (rigid, shaft origins at body origins)
//     np == 11: + [pos_a[3], pos_b[3]] (absolute shaft points; NaN in p[5] selects body origins)
//     np >= 15: + [compliant (>0.5), k_mean [N/m], c_damp [N*s/m], backlash_m [m]]
//     np >= 29: + [has_tvms (>0.5), z1, ak0,bk0,ak1,bk1,ak2,bk2 [N/m], ae0,be0,ae1,be1,ae2,be2 [rad]]
//     omp_item_get indices 0..13 match standard links; 14 = tooth contact force [N], 15 = mesh stiffness [N/m]
//   type 1 pulley (ChLinkLockPulley) p = [ra, rb], 2 screw (ChLinkLockScrew) p = [pitch],
//   type 3 rack-pinion (ChLinkMateRackPinion) p = [radius, alpha, rack dir x, y, z]
// For gear/pulley `axis` is the shaft axis in body A's frame (the same physical direction is
// transformed into body B's frame); for screw/rack `pos`/`axis` are absolute.
int omp_coupling3d_add(OmpSys* s, int type, int ia, int ib, const double pos[3], const double axis[3],
                       const double* p, int np);
// ChLinkMotorRotation{Angle=0, Speed=1, Torque=2}; ChLinkMotorLinear{Position=0, Speed=1, Force=2}
// guide: rotation 0 revolute, 1 cylindrical, 2 free; linear 0 prismatic, 1 free
int omp_motor_rot_add(OmpSys* s, int mode, int ka, int ia, int kb, int ib, const double pos[3], const double axis[3],
                      int fn, int guide);
int omp_motor_lin_add(OmpSys* s, int mode, int ka, int ia, int kb, int ib, const double pos[3], const double axis[3],
                      int fn, int guide);
// ChHydraulicActuator2 between two bodies. p = [pump_p, tank_p, L_chamber1, L_chamber2,
//   p_chamber1, p_chamber2, initial_load]
int omp_hydraulic_add(OmpSys* s, int ia, int ib, const double pa[3], const double pb[3], int fn_input, const double p[9]);
// Fixed support of a frame (body or rotational node) to ground, mask = [x y z rx ry rz].
int omp_support_add(OmpSys* s, int kind, int id, const double mask[6]);
// Fixed support of a translational (xyz) node, mask = [x y z].
int omp_node_support_add(OmpSys* s, int node, const double mask[3]);
// ChLinkMotionImposed between a body and ground: displacement fx, fy, fz (fn ids, -1 = 0)
// and rotation angle fa about `axis`, relative to the initial frame.
int omp_motion_add(OmpSys* s, int body, int fx, int fy, int fz, const double axis[3], int fa);

// ---- 1D power-train (ChShaft family) -------------------------------------------
int omp_shaft_add(OmpSys* s, double inertia, double pos0, double speed0, int fixed);
// out: angle, speed, acceleration
void omp_shaft_get(OmpSys* s, int shaft, double out[3]);
// type 0 torsion spring [k, c, rest phase]  (ChShaftsTorsionSpringDamper)
//      1 gear [ratio]                    (ChShaftsGear)
//      2 clutch [torque_limit]           (ChShaftsClutch, fn1 = modulation 0..1)
//      3 speed motor                     (ChShaftsMotorSpeed, fn1 = speed)
//      4 angle motor                     (ChShaftsMotorPosition, fn1 = angle)
//      5 torque motor                    (ChShaftsMotorLoad, fn1 = torque)
//      6 thermal engine                  (ChShaftsThermalEngine, fn1 = torque(speed), fn2 = throttle(t))
//      7 planetary [t0 ordinary ratio]   (ChShaftsPlanetary: s1 carrier, s2 ring, s3 sun)
//      8 torque converter                (ChShaftsTorqueConverter: s1 in, s2 out, s3 stator,
//                                         fn1 = capacity factor(speed ratio), fn2 = torque ratio(speed ratio))
//      9 elastic gear (ChShaftsElasticGear):
//          np == 5:  [ra, rb, internal, k, c]
//          np == 6:  [ra, rb, internal, k, c, backlash_m]
//          np == 19: [ra, rb, internal, k, c, z1, k_mean, ak0..bk2 (6), ae0..be2 (6)]
//          np >= 20: [..., (same 19), backlash_m]
//          omp_item_get: [0] contact force [N], [1] torque_a = ra*f [N*m],
//                        [2] torque_b = -(ra/ratio)*f [N*m], [3] teeth stiffness [N/m]
//     10 freewheel [mode 0 jamming / 1 ratcheting, teeth, free reverse] (ChShaftsFreewheel)
//     11 applied torque on s1 (ChShaftsAppliedTorque, fn1 = torque)
//     12 externally driven torque on s1 (ChShaftsAppliedTorque, set with omp_shaft_torque_set)
int omp_shaft_couple_add(OmpSys* s, int type, int s1, int s2, int s3, const double* p, int np, int fn1, int fn2);
// Sets the torque of a type-12 shaft coupling (electric motor torque of the circuit co-simulation).
void omp_shaft_torque_set(OmpSys* s, int item, double torque);
// Sets the accumulated wear backlash deadband [m] (added onto any initial geometric backlash) on a
// type-9 elastic gear coupling or a compliant type-0 3D gear coupling (no-op for rigid gear items).
void omp_shaft_gear_backlash_set(OmpSys* s, int item, double delta_m);
// ChShaftBodyRotation (type 0) / ChShaftBodyTranslation (type 1)
int omp_shaft_body_add(OmpSys* s, int type, int shaft, int body, const double dir[3], const double pos[3]);
// ChShaftsGearbox (type 0, dir1 = shaft direction) / ChShaftsGearboxAngled (type 1)
int omp_shaft_gearbox_add(OmpSys* s, int type, int s1, int s2, int body, double ratio, const double dir1[3],
                          const double dir2[3]);

// Output channels of any link / couple / actuator, returns number of values written.
int omp_item_get(OmpSys* s, int item, double* out, int max);

// ---- FEA (Chrono::FEA, ChMesh) --------------------------------------------------
int omp_mesh_add(OmpSys* s, int auto_gravity);
// Mesh inside a ChModalAssembly (Chrono::Modal component mode synthesis). Nodes flagged as
// boundary in omp_fe_part_add stay physical; all others are reduced to `nmodes` modes
// (method 0 Craig-Bampton, 1 Herting) when the system is initialized.
int omp_mesh_add_modal(OmpSys* s, int auto_gravity, int nmodes, int method, double alpha, double beta);
// Optional Chrono::Modal settings for a mesh created with omp_mesh_add_modal (static_correction != 0 enables
// mode-acceleration static correction; modal_zeta > 0 sets uniform modal damping ratios via ChCmsDampingFactorRayleigh).
int omp_mesh_set_modal_options(OmpSys* s, int mesh, int static_correction, double modal_zeta);
// Parametric parts (unchanged legacy helpers)
int omp_beam_add(OmpSys* s, int mesh, int nel, const double a[3], const double b[3], const double ydir[3],
                 const double mat[8], int* first_node);
int omp_cable_add(OmpSys* s, int mesh, int nel, const double a[3], const double b[3], const double mat[4], int* first_node);
int omp_plate_add(OmpSys* s, int mesh, const double origin[3], double lx, double ly, int nx, int ny,
                  const double mat[5], int* first_node);
// General finite element part. code (element):
//   0 Euler beam, 1 IGA beam, 2 tapered Timoshenko, 3 tapered Timoshenko FPM, 4 ANCF beam 3243,
//   5 ANCF beam 3333 (3 nodes: end, end, middle), 6 ANCF cable, 7 bar, 8 spring
//     mat = [E, nu, rho, section (0 rect, 1 circ), wy, wz, alpha, beta, ydir x, y, z, order, damping,
//            d (cable/bar diameter), k, c (spring)]
//   20 Reissner 4, 21 ANCF shell 3423, 22 ANCF shell 3443, 23 ANCF shell 3833 (8 nodes),
//   24 BST triangle (6 entries per element: 3 nodes + 3 opposite neighbour nodes, -1 = none)
//     mat = [t, orthotropic, E, nu, Ex, Ey, nuxy, Gxy, Gxz, Gyz, rho, beta|damping, fiber_deg]
//   40 tetra 4, 41 tetra 10, 42 hexa 8, 43 hexa 20, 44 hexa ANCF 3813, 45 hexa ANCF 3813_9,
//   46 hexa ANCF 3843, 47 tetra 4_P (scalar field)
//     mat = [E, nu, rho, beta]   (47: [kind 0 thermal / 1 electrostatics, k, rho, c, eps, T0])
// xyz: node positions; dirs: per node unit vector (beam tangent / shell normal), may be null;
// boundary: per node flag (modal meshes), may be null. Returns the number of nodes created;
// *first_node is the global id of the first one; *part is the part id (stress output).
int omp_fe_part_add(OmpSys* s, int mesh, int code, const double* xyz, int nnodes, const double* dirs,
                    const int* boundary, const int* conn, int nelem, int npe, const double* mat, int nmat,
                    int* first_node, int* part);
// Contact surface for a mesh: type 0 node cloud (radius), 1 triangle surface mesh (thickness = radius)
int omp_fe_contact(OmpSys* s, int mesh, int type, double radius, double friction, double young);
// the same with the restitution coefficient of the contact surface (omp_fe_contact: 0.2) and the rolling and spinning
// friction coefficients [m] (0 = off; omp_fe_contact: 0)
int omp_fe_contact_e(OmpSys* s, int mesh, int type, double radius, double friction, double young, double restitution,
                     double rolling, double spinning);
// contact surface of a multiphysics (ChFEModel) part: type 0 node cloud, 1 boundary faces; rolling and spinning friction
// coefficients [m] (0 = off)
int omp_mp_contact(OmpSys* s, int solid, int type, double radius, double friction, double young, double restitution,
                   double rolling, double spinning);
// von Mises stress per element (corotational solids; 0 for other elements). Returns count.
int omp_fe_part_stress(OmpSys* s, int part, double* out, int max);
double omp_beam_stress(OmpSys* s, int part, double c, double area, double inertia);
// Peak combined von Mises stress [Pa] (axial + biaxial bending + torsion) over any beam part
// (Euler, IGA, Timoshenko, Timoshenko FPM, ANCF 3243, ANCF 3333), writing the global position
// [x, y, z] [m] of the peak station to loc_out (if non-null).
double omp_beam_stress_loc(OmpSys* s, int part, double c, double area, double inertia, double* loc_out);
// per element of a part: what 0 von Mises, 1 max principal, 2 min principal, 3 mean hydrostatic stress
// (corotational solids; BST shells at the critical surface)
int omp_fe_part_stress_kind(OmpSys* s, int part, int what, double* out, int max);
// Single-pass elemental stress tensor, invariants, shell section resultants, and peak von Mises
// location for an FE part (part_id >= 0) or deforming multiphysics solid (part_id < 0, solid = -part_id - 1).
// Any output pointer may be NULL if not needed. Writes at most max_elems element entries (if max_elems > 0).
//  * tensor_out[6 * ne]:  Voigt stress tensor [sxx, syy, szz, sxy, syz, sxz] [Pa] at critical point per element
//  * vm_out[ne]:          von Mises equivalent stress [Pa]
//  * s1_out[ne]:          maximum principal stress sigma_1 [Pa]
//  * s3_out[ne]:          minimum principal stress sigma_3 [Pa]
//  * tresca_out[ne]:      Tresca stress intensity sigma_1 - sigma_3 [Pa]
//  * hydro_out[ne]:       mean hydrostatic stress (sxx + syy + szz) / 3 [Pa]
//  * shell_res_out[8*ne]: shell section resultants [Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qx, Qy]
//                         ([N/m] for N, Q; [N*m/m] for M) for shell parts (zero for non-shells)
//  * max_info_out[4]:     [max_vm [Pa], x [m], y [m], z [m]] of the peak von Mises element/station
//  * max_elem_out[1]:     0-based element index of peak von Mises (-1 if none)
// Returns total number of elements evaluated (0 on invalid part).
int omp_fe_part_stress_all(OmpSys* s, int part_id, int max_elems, double* tensor_out, double* vm_out,
                           double* s1_out, double* s3_out, double* tresca_out, double* hydro_out,
                           double* shell_res_out, double* max_info_out, int* max_elem_out);
// Zienkiewicz-Zhu (1992) Superconvergent Patch Recovery (SPR) nodal Cauchy stresses [Pa] in
// global frame Voigt order [sxx, syy, szz, sxy, syz, sxz] and corresponding world coordinates
// [x, y, z] [m] for an FE solid part (Tet4/Tet10/Hexa8/Hexa20/ANCF 3813/3813_9/3843) or a
// deforming multiphysics solid (Tet4/Hexa8). Either output pointer may be NULL. Writes up to
// max_nodes entries (if max_nodes > 0); returns total unique node count (0 on invalid id).
int omp_part_nodal_stresses(OmpSys* s, int part, double* out_voigt6, double* out_coords3, int max_nodes);
int omp_mp_nodal_stresses(OmpSys* s, int solid, double* out_voigt6, double* out_coords3, int max_nodes);
// Initial translational velocity v3 [m/s] on unique nodes of an FE part or multiphysics solid.
// Returns count of nodes updated, or -1 on error.
int omp_part_init_vel(OmpSys* s, int part, const double v3[3]);
int omp_fea_init_vel(OmpSys* s, int part, const double v3[3]);
int omp_mp_init_vel(OmpSys* s, int solid, const double v3[3]);
// Consistent centrifugal body load F_i = load_scale * fn(t) * omega^2 * sum_j M_ij * (I - u u^T) * (x_j - origin)
// about axis3 through origin3 [m] at angular speed omega [rad/s] (fn < 0 => constant 1).
// Returns 0 on success, -1 on error.
int omp_part_centrifugal_load(OmpSys* s, int part, const double axis3[3], const double origin3[3], double omega, int fn);
int omp_mp_centrifugal_load(OmpSys* s, int solid, const double axis3[3], const double origin3[3], double omega, int fn);
// section resultants of a line part (signed value of largest magnitude): N, Vy, Vz, T, My, Mz, bar stress
int omp_fe_part_section(OmpSys* s, int part, double out[7]);
int omp_part_count(OmpSys* s);
// velocity (0-2) and acceleration (3-5) of an FEA node, absolute frame
void omp_node_kin(OmpSys* s, int node, double out[6]);
int omp_node_count(OmpSys* s);
// out: pos[3], quat[4] (identity for nodes without rotation)
void omp_node_get(OmpSys* s, int node, double out[7]);
void omp_nodes_pos(OmpSys* s, int first, int count, double* out);
// scalar field value (temperature / potential) of ChNodeFEAxyzP nodes (0 for others)
void omp_nodes_field(OmpSys* s, int first, int count, double* out);
void omp_node_fix(OmpSys* s, int node, int fixed);
// fixes the position of a node only (ANCF nodes keep a free slope)
// Fixes position of a translational node. For plain ChNodeFEAxyz nodes this disables the
// position DOFs directly and returns -1. For ANCF slope nodes (ChNodeFEAxyzD/DD/DDD),
// disabling position while leaving slopes free causes a state-vs-descriptor DOF offset
// mismatch in Chrono's LoadResidual_CqL, so a 3-DOF ChLinkNodeFrameGeneric pin to ground
// is added instead and its item id (>= 0) is returned. Returns -2 on error.
int omp_node_fix_pos(OmpSys* s, int node);
// Constrains ANCF director-slope rotation components on a ChNodeFEAxyzD/DD/DDD node to ground
// according to rot_mask = [rx, ry, rz] (nonzero locks rotation about that global axis by
// constraining each nonzero slope vector orthogonal to the orthonormalized span of e_j x d0).
// Plain translational nodes are unaffected. Returns the number of slope constraints added (>= 0), or -1 on error.
int omp_node_slope_support_add(OmpSys* s, int node, const double rot_mask[3]);
// Clamps the boundary edges of BST shell elements whose two nodes are all in the node list (the slope across the
// edge keeps its reference orientation). Returns the number of clamped edges, -1 on error.
int omp_bst_clamp_edges(OmpSys* s, const int* nodes, int n);
// Rigidly attach a node to a body (ChLinkMateFix for xyzrot nodes, ChLinkNodeFrame plus director-slope
// constraints for ANCF xyzD/DD/DDD nodes, ChLinkNodeFrame for plain xyz nodes).
int omp_node_attach(OmpSys* s, int node, int body);
// Weld two nodes (ChLinkMateFix for xyzrot nodes, ChLinkNodeNode plus slope constraints for ANCF nodes).
int omp_node_weld(OmpSys* s, int a, int b);
// Nodal force f * fn(t), accumulated with other loads on the same node.
int omp_node_load(OmpSys* s, int node, const double f[3], int fn);
// Batched consistent nodal forces on standard FEA nodes: f_i(t) = forces3[3*i..3*i+3] * load_scale * fn(t).
// Registers a single time-load callback for all n nodes (works in Static, Modal pre-stress, Frequency, and Transient).
int omp_fea_nodal_force_add(OmpSys* s, const int* nodes, const double* forces3, int n, int fn);
// Grounded 3-axis linear nodal spring on an FEA node (ChLoadCustom with exact analytical diagonal tangent
// Jacobian K = diag(kx, ky, kz)): Q = -diag(kx, ky, kz) * (x - x0). Works in Static, Modal, Frequency, Transient.
int omp_fea_nodal_spring_add(OmpSys* s, int node_id, double kx, double ky, double kz);
// Oblique planar roller 1-DOF linear constraint on an FEA node: n_hat . (x - x0) = 0, leaving in-plane
// displacement free. Returns item id (>= 0) for reaction readout, or -1 on error.
int omp_fea_node_plane_roller_add(OmpSys* s, int node, const double normal[3]);
// Cyclic symmetry 3-DOF linear constraint tying slave_node to master_node via 3x3 row-major rotation rot9:
// (x_slave - x0_slave) - R * (x_master - x0_master) = 0, exact Jacobian Cq = [-R, +I].
// Returns item id (>= 0) for reaction readout, or -1 on error.
int omp_fea_node_cyclic_tie_add(OmpSys* s, int master_node, int slave_node, const double rot9[9]);
// Per-axis prescribed displacement on standard FEA nodes: mask_xyz bits 1=ux, 2=uy, 4=uz; imposes
// (x_node[a] - x0_node[a]) = load_scale * fn_a(t) on checked axes only (fn < 0 => constant 0).
// Returns item id (>= 0) for grouped reaction force readout, or -1 on error.
int omp_fea_nodes_disp_mask(OmpSys* s, const int* nodes, int n, int mask_xyz, int fn_x, int fn_y, int fn_z);
// Follower pressure over deformed FE surface triangles (ChLoadCustomMultiple with analytical load-stiffness
// Jacobian): f_a = (1/6) * p_scale * load_scale * fn(t) * (x1 - x0) x (x2 - x0) for a = 0,1,2.
// tri_nodes holds 3 * n_tris node indices. Pass p_scale = -p when triangle winding points outward.
// Returns the number of triangle loads added, or -1 on error.
int omp_fea_pressure_follower_add(OmpSys* s, const int* tri_nodes, int n_tris, double p_scale, int fn_id);
// State of the listed FEA nodes, 13 values per node (absolute frame): x y z, vx vy vz, orientation quaternion
// qw qx qy qz (identity for nodes without rotation), angular velocity wx wy wz (zero without rotation). Zeros and the
// identity for invalid ids.
void omp_nodes_state(OmpSys* s, const int* nodes, int n, double* out);
// External nodal torques (absolute frame, 3 per node) of a co-simulation on rotational (xyzrot) nodes, applied at every
// step until set again; other nodes are skipped. Returns the number of rotational nodes.
int omp_nodes_ext_torque(OmpSys* s, const int* nodes, int n, const double* t);
// External nodal forces (absolute frame, 3 per node) of a co-simulation, applied at every step until set again;
// they add to the other nodal loads. Nodes need a position degree of freedom (xyz, xyzrot).
int omp_nodes_ext_force(OmpSys* s, const int* nodes, int n, const double* f);
// Scalar-field node: fixed value v * fn(t) (fixed = 1) or nodal source v * fn(t) (fixed = 0).
int omp_node_scalar_bc(OmpSys* s, int node, int fixed, double v, int fn);
// Electrostatics: materials per element of a Tetra 4_P part (nelem = element count of the part). mode 0:
// ChContinuumElectrostatics with permittivity eps[e] (sigma ignored, may be null); mode 1:
// ChContinuumConductiveDielectric (conductivity sigma[e], rate term eps[e]). Returns the number of materials made.
int omp_scalar_part_materials(OmpSys* s, int part, const double* eps, const double* sigma, int nelem, int mode);
// Sets the scalar field of ChNodeFEAxyzP nodes first..first+count-1 (rate 0; other node types are skipped).
// Returns the number of nodes set.
int omp_nodes_set_field(OmpSys* s, int first, int count, const double* v);
// Electrode node: fixed potential v * fn(t), with the field rate set to the backward difference over the last
// step (needed by the rate term of conductive dielectrics).
int omp_node_potential_bc(OmpSys* s, int node, double v, int fn);
// Nodal source equal to the rate of q * fn(t) (backward difference over the last step): injected current [A]
// of a charge q * fn(t) [C] into a conductive dielectric.
int omp_node_scalar_rate_load(OmpSys* s, int node, double q, int fn);

// ---- FEA multiphysics (ChFEModelThermal / ChFEModelThermoDeformation / ChFEModelDeformation)
// mode 0 thermal, 1 thermo-elastic, 2 elastic (St.Venant-Kirchhoff), 3 hyperelastic Neo-Hookean
// etype 0 tetra 4 (ChFieldElementTetrahedron4), 1 hexa 8 (ChFieldElementHexahedron8)
// mat = [rho, E, nu, conductivity, specific_heat, expansion_coeff, T_initial, auto_gravity]
int omp_mp_part_add(OmpSys* s, int mode, int etype, const double* xyz, int nnodes, const int* conn, int nelem,
                    const double mat[8]);
// Node boundary conditions: type 0 fix displacement, 1 fix temperature T = v·fn(t),
//      2 attach to body (v = body id), 3 nodal force (f = v·[p0 p1 p2]... see omp_mp_node_load)
int omp_mp_nodes_bc(OmpSys* s, int solid, const int* nodes, int n, int type, double v, int fn);
// Per-axis displacement roller BC on multiphysics solid nodes: mask_xyz bits 1=ux, 2=uy, 4=uz.
// Uses fast SetFixed(true) when (mask_xyz & 7) == 7, otherwise bilateral linear constraints.
int omp_mp_nodes_bc_mask(OmpSys* s, int solid, const int* nodes, int n, int mask_xyz);
// Per-axis prescribed displacement on multiphysics solid nodes: mask_xyz bits 1=ux, 2=uy, 4=uz; imposes
// (x_node[a] - x0_node[a]) = load_scale * fn_a(t) on checked axes only, leaving unchecked transverse axes free
// for Poisson/incompressible contraction (fn < 0 => constant 0). Returns item id (>= 0) or -1 on error.
int omp_mp_nodes_disp_mask(OmpSys* s, int solid, const int* nodes, int n, int mask_xyz, int fn_x, int fn_y, int fn_z);
// Batched consistent nodal forces on multiphysics solid nodes: f_i(t) = forces3[3*i..3*i+3] * load_scale * fn(t).
int omp_mp_nodal_force_add(OmpSys* s, int solid, const int* nodes, const double* forces3, int n, int fn);
// Grounded 3-axis linear nodal spring on a multiphysics solid node (ChLoadCustom with exact analytical
// diagonal tangent Jacobian K = diag(kx, ky, kz)). Works in Static, Modal, Frequency, and Transient.
int omp_mp_nodal_spring_add(OmpSys* s, int solid, int node_id, double kx, double ky, double kz);
// Oblique planar roller 1-DOF linear constraint on a multiphysics solid node: n_hat . (x - x0) = 0.
// Returns item id (>= 0) for reaction readout, or -1 on error.
int omp_mp_node_plane_roller_add(OmpSys* s, int solid, int node, const double normal[3]);
// Cyclic symmetry 3-DOF linear constraint tying multiphysics slave_node to master_node via 3x3 row-major rot9:
// (x_slave - x0_slave) - R * (x_master - x0_master) = 0, exact Jacobian Cq = [-R, +I].
// Returns item id (>= 0) for reaction readout, or -1 on error.
int omp_mp_node_cyclic_tie_add(OmpSys* s, int master_solid, int master_node, int slave_solid, int slave_node,
                               const double rot9[9]);
// Viscoplastic power-law creep material (ChMaterial3DStressCreep) on a multiphysics deformation solid:
// law: 0 = Norton (eps_c_dot = A*q^N), 1 = TimeHardening (A*q^N*t^M), 2 = StrainHardening.
// Automatically advances SetStepEndTime(t_end) before each step via OmpSys::prestep.
int omp_mp_creep_add(OmpSys* s, int solid, double rho, double young, double poisson, double A, double N, double M,
                     int law);
// Per-element mean accumulated equivalent creep strain for a ChMaterial3DStressCreep solid (returns 0 if not creep).
int omp_mp_creep_strain(OmpSys* s, int solid, double* out, int max);
// Maximum accumulated equivalent creep strain across all material points of a ChMaterial3DStressCreep solid.
int omp_mp_creep_strain_max(OmpSys* s, int solid, double* out_max_eq);
// Three-term polynomial Signorini / unconstrained Mooney-Rivlin hyperelastic material (ChMaterial3DStressSignorini):
// W = C10*(I1_bar - 3) + C01*(I2_bar - 3) + C20*(I1_bar - 3)^2 + 0.5*kappa*(J - 1)^2; any real signs of C10, C01, C20 allowed.
int omp_mp_signorini_add(OmpSys* s, int solid, double rho, double c10, double c01, double c20, double kappa);
// Tie displacement of slave_node (in slave_solid) to weighted combination of master_nodes (in master_solid):
// (x_slave - x_slave_0) - sum_k weights[k] * (x_master_k - x_master_k_0) = 0.
// If weights is NULL, equal weights 1/nw are used. Returns item id (>= 0) or -1 on error.
int omp_mp_tie_node_face(OmpSys* s, int slave_solid, int slave_node, int master_solid,
                         const int* master_nodes, const double* weights, int nw);
// Per-node spatial temperature BC: T_i(t) = values[i] * fn(t) (fn < 0 => constant 1).
int omp_mp_nodes_temp_values(OmpSys* s, int solid, const int* nodes, const double* values, int n, int fn);
int omp_mp_node_load(OmpSys* s, int solid, int node, const double f[3], int fn);
// Follower pressure load on deformed triangles of a multiphysics displacement part (ChFieldDisplacement3D).
// Each triangle applies f_a = (1/6) * p_scale * load_scale * fn(t) * (x1 - x0) x (x2 - x0) per vertex
// with the exact analytical load-stiffness tangent Jacobian. Returns number of triangles added or -1 on error.
int omp_mp_pressure_follower_add(OmpSys* s, int solid, const int* tri_nodes, int n_tris, double p_scale, int fn_id);
// Face loads on boundary faces given by element index and corner nodes (ncorner per face):
//      type 2 heat flux q = fn(t), 3 convection [h] with T∞ = fn(t), 5 radiation [emissivity] T_env = fn(t)
int omp_mp_faces_bc(OmpSys* s, int solid, const int* elems, const int* corners, int nf, int ncorner, int type,
                    const double* p, int np, int fn);
// Volumetric heat source q = fn(t) on the given elements.
int omp_mp_volume_bc(OmpSys* s, int solid, const int* elems, int ne, int fn);
// Moving 3D volumetric heat source (kind 0=Goldak, 1=Gaussian) along piecewise-linear waypoints [t, px, py, pz, ux, uy, uz, power].
int omp_mp_moving_heat_source_add(OmpSys* s, int solid, const int* elems, int ne, int kind, const double* params,
                                  int np, const double* waypoints, int n_wp, int int_pts);
// Temperature-dependent CTE table on a ChFEModelThermoDeformation solid (mode 0=tangent, 1=secant).
int omp_mp_set_alpha_table(OmpSys* s, int solid, const double* temps, const double* alphas, int n, int mode,
                           double secant_ref_temp);
int omp_mp_node_count(OmpSys* s, int solid);
// 4 values per node: x, y, z, T (T = 0 when the model has no temperature field)
void omp_mp_nodes_get(OmpSys* s, int solid, double* out);
// Reads only scalar temperature T [K] for `count` specified local node indices into `out_temps`
// (0.0 for out-of-range indices or solids without a temperature field). Returns 0 on success, -1 on error.
int omp_mp_nodes_temp_subset(OmpSys* s, int mp_id, const int* indices, int count, double* out_temps);

// Total volume of the given elements of a multiphysics part (quadrature of the element Jacobian).
double omp_mp_volume(OmpSys* s, int solid, const int* elems, int ne);

// ---- output monitors on boundary nodes --------------------------------------------
// Created once after the model is built, read at every output sample.
//  kind 0: heat flow [W] injected into multiphysics part `id` through the fixed-temperature nodes (1 value)
//  kind 1: reaction force [N] of the supports (fixed nodes) of multiphysics part `id` (3 values)
//  kind 2: reaction force [N] of fixed FEA nodes (global node ids; 3 values, absolute frame)
//  kind 3: reaction torque [N·m] of the ground on the system through shaft `id` (couplings to that shaft; 1 value)
// Reaction = minus the internal element force on the node (the nodal loads of the elements on the fixed node).
int omp_monitor_add(OmpSys* s, int kind, int id, const int* nodes, int n);
// Writes the monitor values, returns their number
int omp_monitor_get(OmpSys* s, int mon, double* out, int max);

// ---- analysis ----------------------------------------------------------------
// integrator 0 Euler implicit linearized, 1 Euler implicit (Newton), 2 HHT, 3 Newmark
void omp_set_integrator(OmpSys* s, int type, int max_iters, double abs_tol);
// Sets Newmark (gamma, beta) parameters when the active timestepper is ChTimestepperNewmark
// (clamped by Chrono to 0.5 <= gamma <= 1.0, 0.0 <= beta <= 1.0).
void omp_set_newmark_params(OmpSys* s, double gamma, double beta);
// solver: 0 ChSolverSparseLU, 1 direct solver that tolerates redundant constraints (equilibrated fast
//         sparse LU / LDLᵀ, sparse QR for singular matrices), 2 ChSolverBB, 3 ChSolverAPGD,
//         4 ChSolverPSOR (iterative VI: clutches, brakes, freewheels; rigid systems only),
//         5 ChSolverADMM (VI with stiffness blocks: springs, FEA)
void omp_set_solver(OmpSys* s, int kind);
// Caps the maximum per-step iterations of iterative VI solvers (BB, APGD, PSOR, ADMM)
// when explicitly configured by study settings (cap <= 0 leaves the default unchanged).
void omp_set_vi_iteration_cap(OmpSys* s, int cap);
// Solver 1: which factorizations it used so far and why it fell back to QR ("" before the first one)
const char* omp_solver_note(const OmpSys* s);
int omp_initialize(OmpSys* s);
// Returns the cumulative number of Newton solves accepted without convergence (implicit integrators; 0
// otherwise), or -1 on error
int omp_step(OmpSys* s, double h);
/// Saves the state of the system for omp_state_restore (sub-iterations of a strongly coupled step). 0, or -1 when it
/// cannot be saved (contacts, vehicles, peridynamics, particle clouds; see the error text).
int omp_state_save(OmpSys* s);
/// Returns the system to the state of the last omp_state_save and clears solver caches for bit-exact replay. 0, or -1.
int omp_state_restore(OmpSys* s);
/// Same-step strong-FSI rollback to the last omp_state_save: restores Chrono state while preserving direct-solver
/// symbolic/equilibration caches and Jacobian reuse state when no contacts formed during the trial sub-iteration. 0, or -1.
int omp_state_restore_fsi(OmpSys* s);
// ---- adaptive stepping, frozen-Jacobian reuse, sleeping & quiescence --------
// Enables/disables JacobianUpdate::AUTOMATIC on multi-iteration implicit integrators
// (HHT, Euler implicit, Newmark). When enabled, omp_step forces a Jacobian refresh
// whenever |h - last_jac_h| > 0.02 * last_jac_h.
void omp_set_auto_jacobian(OmpSys* s, int enable);
// Enables/disables Chrono's inner Newton-failure step-size control on implicit integrators.
void omp_set_step_control(OmpSys* s, int enable);
// Cumulative dynamics steps and sparse matrix Setup/factorization calls since creation.
void omp_lu_stats(OmpSys* s, uint64_t* total_steps, uint64_t* factorizations);
// Rigid-body sleeping control (ChSystem::SetSleepingAllowed + per-body thresholds [m/s, rad/s, s]).
void omp_set_sleeping(OmpSys* s, int enable, double min_speed, double min_wvel, double sleep_time);
// Activity snapshot for event-driven adaptive mechanics stepping and FEA quiescence hibernation.
typedef struct OmpActivity {
    uint64_t n_contacts;
    uint64_t active_bodies;
    double max_v_contact_normal;  // max |(vA - vB) . n_c| across active contacts [m/s]
    double broadphase_min_toi;    // conservative AABB time-to-impact across colliding objects [s], INFINITY if none
    double ke_bodies;             // rigid body + particle cloud kinetic energy [J]
    double ke_fe;                 // finite-element nodal kinetic energy [J]
    double max_plastic_inc;       // max element equivalent plastic strain increment of the last step [-]
    int has_fe;                   // 1 if system contains FEA meshes or multiphysics FEA solids
    int fe_has_thermal;           // 1 if any FEA part has a thermal/scalar field
} OmpActivity;
void omp_activity_probe(OmpSys* s, OmpActivity* out);
// Returns 1 if mechanical hibernation / analytical coasting is provably safe for this system.
int omp_can_hibernate_mech(OmpSys* s);
// Advances system time by dt [s] and analytically coasts free / prismatic rigid bodies
// (pos += v*dt, rot = exp(0.5*w*dt)*rot) without calling DoStepDynamics. Returns 0 on success, -1 on error.
int omp_coast_step(OmpSys* s, double dt);
int omp_static(OmpSys* s, int nonlinear);
double omp_time(OmpSys* s);
int omp_num_coords(OmpSys* s, int* npos, int* nvel, int* ncon);

// ---- Chrono::Modal -----------------------------------------------------------
// Sets steady rotating-frame angular velocity omega [rad/s] for modal analysis: forces the complex
// state-space solve with skew-symmetric Coriolis/gyroscopic G(omega) and centrifugal spin-softening.
// Pass NULL or [0, 0, 0] to disable. Returns 0 on success, -1 on error.
int omp_modal_set_spin(OmpSys* s, const double omega[3]);
int omp_modal_solve(OmpSys* s, int nmodes, int damped, double* freq, double* damping_ratio);
int omp_modal_show(OmpSys* s, int mode, double amplitude, double phase);
// effective modal masses after omp_modal_solve: out[0..3] translating mass x y z, then 3 per mode; returns the
// number of modes (0: not available)
int omp_modal_effective_mass(OmpSys* s, double* out, int max);
// generalized masses of the modes of the last modal solution for the shapes of omp_modal_show [kg]
int omp_modal_generalized_mass(OmpSys* s, double* out, int max);
// Total free mass [kg] (3: x,y,z), total rotational inertia about system COM [kg*m^2] (3: Rx,Ry,Rz),
// signed 6-DOF modal participation factors Gamma_{k,j} (nmodes * 6: Tx,Ty,Tz,Rx,Ry,Rz; Gamma^2 = eff. mass/inertia),
// and per-FE-part modal strain energy fractions U_{k,p}/U_k in [0, 1] (nmodes * nparts) after omp_modal_solve.
// Any output pointer may be NULL. Returns the number of modes written (0 if unavailable).
int omp_modal_mass_summary(OmpSys* s, int max_modes, int max_parts, double* total_mass_out,
                           double* total_inertia_out, double* signed_pf_out, double* part_strain_energy_out);
void omp_modal_restore(OmpSys* s);

// ---- Buckling and arc-length statics ---------------------------------------------
// Linear buckling analysis (ChBucklingAnalysis) under the applied loads as reference loads: up to nmodes load factors
// (smallest magnitude first, negative = reversed loads) in load_factors; the buckling modes are shown with
// omp_modal_show / omp_modal_restore about the pre-buckling state. Returns the number found, or -1.
int omp_buckling_solve(OmpSys* s, int nmodes, double* load_factors);
// Vlasov-Wagner 1D open-section flexural-torsional & thermal buckling analysis (6 transverse+warping
// DOFs/node cubic Hermite FE). params[9] = [length, E, G, A, Iyy, Izz, J, Iw, Ip] (if Ip <= 0,
// computes Iyy + Izz + A*(ys^2 + zs^2)). offset_and_th[4] = [ys, zs, alpha, delta_t] (nullable).
// bc_kind: 0 pinned-pinned (warping free), 1 clamped-clamped (warping fixed), 2 cantilever,
//          3 pinned-clamped (warping free at 0, fixed at L).
// p_ref: reference axial compression [N]; if 0 and alpha*delta_t != 0 uses P_th = E*A*alpha*delta_t;
//        if both 0 returns critical loads P_cr [N]. Returns mode count found, or -1 on error.
int omp_buckling_solve_vlasov(OmpSys* s, const double params[9], const double offset_and_th[4],
                              int bc_kind, int nelem, double p_ref, int nmodes, double* load_factors);
// Arc-length static analysis (ChStaticArcLengthAnalysis): the loads of the load functions and gravity scaled by the
// load factor, from the equilibrium at 0 until the load factor reaches lambda_end (or max_steps steps); the first
// step increments the load factor by dlambda0. Writes the load factors of the converged points of the path (the
// start included) and returns their number, or -1.
int omp_arclength_solve(OmpSys* s, int max_steps, double dlambda0, double lambda_end, double* lambdas, int max_points);
// Sets the system to converged point k of the last arc-length path (state, reactions, loads). 0, or -1.
int omp_arclength_show(OmpSys* s, int k);

// ---- FE solid extensions (omp_fea_ext.cpp) ---------------------------------------
// Material of a multiphysics deformation part (omp_mp_part_add mode 1-3), set before the first step: kind 0 J2
// plasticity p = [rho, E, nu, sigma_y, H_iso, sigma_inf, delta, H_kin] (also thermo-elastic parts), 1 Mooney-Rivlin
// p = [rho, C10, C01, kappa], 2 Ogden p = [rho, kappa, mu1, alpha1, mu2, alpha2..],
// 3 Johnson-Cook + Taylor-Quinney (see omp_mp_add_jc), 4 Mooney-Rivlin + 1-term Prony (see omp_mp_add_prony).
int omp_mp_material_set(OmpSys* s, int solid, int kind, const double* p, int np);
// 3D Johnson-Cook viscoplasticity with Taylor-Quinney adiabatic heating (J2 radial return):
// p = [rho, E, nu, A, B, n, C, m, eps_dot_0, T_ref, T_melt, cp, beta_tq] (13 params),
// optionally followed by cumulative damage constants [D1, D2, D3, D4, D5] (18 params).
int omp_mp_add_jc(OmpSys* s, int solid, const double* p, int np);
// 3D hyperelastic Mooney-Rivlin (Neo-Hookean when C01 = 0) + 1-term Prony deviatoric Maxwell branch:
// p = [rho, C10, C01, kappa, g1, tau1], where G_inf = 2*(C10 + C01), G1 = g1 * G_inf (g1 >= 0),
// and tau1 [s] > 0 is the Maxwell relaxation time.
int omp_mp_add_prony(OmpSys* s, int solid, const double* p, int np);
// mean equivalent plastic strain per element; returns the count
int omp_mp_plastic_strain(OmpSys* s, int solid, double* out, int max);
// distributing (RBE3) coupling of xyz nodes to a body; weights null = equal. Item NodeLink/3
int omp_rbe3_add(OmpSys* s, const int* nodes, int n, const double* weights, int body);
// rigid (RBE2) coupling of FE nodes (xyz: position; xyzrot: position and rotation) to a body; mask = 6 flags
// x, y, z, rx, ry, rz in the body axes (nonzero = constrained), null = all. Item NodeLink/3
int omp_rbe2_add(OmpSys* s, const int* nodes, int n, const int* mask, int body);
// pretension section between the node sets of a cut (a on -axis side); item MotorLin/10:
// [section closure, rate, bolt force (tension > 0), power, acc]
int omp_bolt_pretension_add(OmpSys* s, const int* nodes_a, int na, const int* nodes_b, int nb, const double axis[3],
                            double force, int fn, double t_lock, double ref_mass);

// ---- Chrono::Vehicle (see omp_vehicle.cpp) --------------------------------------
// Wheeled vehicle. model: 0..N predefined (see omp_vehicle_models), or -1 = JSON file `json`.
// opts = [tire model, engine type, transmission type, drive type, brake type, steering type,
//         chassis fixed, contact method]
// init = [x, y, z, yaw_deg, forward speed]
int omp_vehicle_add(OmpSys* s, int model, const char* json, const char* engine_json, const char* trans_json,
                    const char* tire_json, const double* opts, int nopts, const double init[5]);
// Tracked vehicle (0 M113, 1 Marder)
int omp_tracked_vehicle_add(OmpSys* s, int model, const double* opts, int nopts, const double init[5]);
// Terrain: type 0 flat rigid plane, 1 rigid box patch, 2 rigid mesh (OBJ), 3 height map (BMP/PNG),
//          4 SCM deformable soil
// p = [length, width, height, friction, restitution, young, ... SCM: Bekker kphi, kc, n, cohesion,
//      friction angle, Janosi shear, elastic K, damping R, grid resolution]
int omp_terrain_add(OmpSys* s, int vehicle, int type, const char* file, const double* p, int np);
// Driver: type 0 open-loop inputs (fn throttle, steering, braking), 1 path follower (speed fn1,
//         path p = [shape 0 straight / 1 circle / 2 double lane change, length, radius, lateral offset],
//         2 data file (CSV: t, steering, throttle, braking)
int omp_driver_add(OmpSys* s, int vehicle, int type, int fn1, int fn2, int fn3, const double* p, int np,
                   const char* file);
// Index of the chassis body of a vehicle (usable as a rigid body by other components).
int omp_vehicle_chassis(OmpSys* s, int vehicle);
// out: x y z, vx vy vz, speed, yaw, roll, pitch, engine speed, engine torque, gear,
//      throttle, steering, braking, driveshaft speed, driveshaft torque, sprocket speed L R,
//      sprocket torque L R, track shoe tension L R (tracked vehicles), aero drag, roll rate,
//      pitch rate, torque converter [slippage, input torque, output torque, output speed],
//      direct yaw rate, chassis-frame longitudinal/lateral/vertical acceleration,
//      longitudinal/lateral load transfer [N], front/rear axle friction utilization [-],
//      then per wheel (up to 8): omega, tire longitudinal force, lateral force, vertical force,
//      slip, slip angle, tire moments Mx My Mz (tire forces and moments in the tire frame at
//      the contact patch), steer angle, wheel travel (spindle height in the chassis frame
//      relative to the first output), spring force, shock force, brake torque, driveline
//      torque on the spindle, camber, tire deflection, tire friction utilization [-], SCM sinkage
// Chassis aerodynamic drag 0.5 * rho * Cd * A * v^2 along the chassis x axis (off when cd <= 0)
int omp_vehicle_set_aero(OmpSys* s, int vehicle, double cd, double area, double rho);
// Enables or disables live manual driver inputs (throttle 0..1, steering -1..1, braking 0..1).
int omp_vehicle_set_inputs(OmpSys* s, int vehicle, int enable, double throttle, double steering, double braking);
// Sets the drive mode of an automatic transmission: 0 = Forward, 1 = Neutral, 2 = Reverse.
// Returns 0 if applied, 1 if manual / not automatic, -1 on invalid vehicle id.
int omp_vehicle_set_drive_mode(OmpSys* s, int vehicle, int mode);
// Replaces the vehicle's powertrain with a lossless ChShaftsGearbox coupling to an OMP ChShaft
// (`shaft` id in OmpSys::shafts), enforcing omega_driveshaft = ratio * omega_shaft and passing
// driveshaft torque & reaction torque two-way between the OMP shaft and the vehicle driveline.
int omp_vehicle_attach_shaft(OmpSys* s, int vehicle, int shaft, double ratio);
// 1 when the transmission is an automatic one with a torque converter
int omp_vehicle_has_converter(OmpSys* s, int vehicle);
int omp_vehicle_get(OmpSys* s, int vehicle, double* out, int max);
// Wheels of a wheeled vehicle in the order of omp_vehicle_get, 8 values each: axle index, side
// (0 left, 1 right), position on the axle (0 single, 1 inner, 2 outer), spindle position in the
// chassis frame x y z, tire radius, tire width. Returns the count.
int omp_vehicle_wheel_info(OmpSys* s, int vehicle, double* out, int max_wheels);
// Number of wheels / track shoes etc. for result channel naming.
int omp_vehicle_wheels(OmpSys* s, int vehicle);
// Visualization parts, 8 values each: body id, shape (0 box, 2 cylinder about Y), size x y z
// (cylinder: radius, width), geometry offset in the body frame x y z. Returns the count.
int omp_vehicle_parts(OmpSys* s, int vehicle, double* out, int max_parts);
// terrain heights of a vehicle's terrain on a regular grid (row-major, nx fastest)
int omp_terrain_heights(OmpSys* s, int vehicle, double x0, double y0, double dx, double dy, int nx, int ny, double* out);

// Triangulated visualization assets of a body (Chrono visual model: meshes, model files,
// primitives) in the body reference frame. Call with null buffers to get the sizes.
// CAD import & B-rep kernel (OpenCASCADE): omp_cad_available() is 1 when compiled with OpenCASCADE.
// Legacy helpers: omp_cad_load triangulates a STEP / IGES / BREP file (metres; chord deflection in m)
// and returns the sizes; omp_cad_get copies vertices (3 per vertex) and triangles (3 indices).
int omp_cad_available(void);
const char* omp_cad_error(void);
int omp_cad_load(const char* path, double deflection, int* nv, int* nt);
void omp_cad_get(double* verts, int* tris);

// Handle-based B-rep CAD API (handles > 0; <= 0 indicates error, see omp_cad_error).
// Thread-safe via internal registry mutex and thread-local error strings.
typedef struct OmpCadMesh OmpCadMesh;
void omp_cad_free(int64_t handle);
void omp_cad_free_buf(void* ptr);
int64_t omp_cad_from_file(const char* path);
int64_t omp_cad_from_brep(const unsigned char* data, int len);
int omp_cad_to_brep(int64_t handle, unsigned char** out_buf, int* out_len);
int64_t omp_cad_box(const double center[3], const double size[3], const double rot_deg[3]);
int64_t omp_cad_sphere(const double center[3], double r);
int64_t omp_cad_cylinder(const double a[3], const double b[3], double r);
int64_t omp_cad_cone(const double a[3], const double b[3], double ra, double rb);
int64_t omp_cad_torus(const double center[3], const double axis[3], double major, double minor);
int64_t omp_cad_prism(const double* poly2d, int npts, const double origin[3], const double rot_deg[3], const double dir[3]);
int64_t omp_cad_revol(const double* poly2d, int npts, const double origin[3], const double rot_deg[3],
                      const double axis_origin[3], const double axis_dir[3], double angle_deg);
int64_t omp_cad_transform(int64_t handle, const double translate[3], const double rot_deg[3], double scale);
// op: 0 = Fuse, 1 = Cut, 2 = Common, 3 = Partition (general fuse / conformal split)
int64_t omp_cad_boolean(int64_t a, int64_t b, int op);
int64_t omp_cad_fillet(int64_t handle, const unsigned int* edge_ids, int n_edges, double radius);
int64_t omp_cad_chamfer(int64_t handle, const unsigned int* edge_ids, int n_edges, double dist);
OmpCadMesh* omp_cad_tessellate(int64_t handle, double deflection,
                               int* nv, int* nt, int* nep, int* nes, int* nvert);
void omp_cad_mesh_get(const OmpCadMesh* mesh,
                      double* verts, unsigned int* tris, unsigned int* face_ids,
                      double* edge_pts, unsigned int* edge_segs, unsigned int* edge_ids,
                      double* vertices);
void omp_cad_mesh_free(OmpCadMesh* mesh);
int omp_cad_mass_props(int64_t handle, double* volume, double* area, double centroid[3], double inertia[6]);

// More Chrono classes. Lock links: 0 ChLinkLockBrake (p: Tmax, sticking; fn: command), 1
// ChLinkLockClearance (clearance, diameter, friction, restitution), 2 ChLinkLockLinActuator
// (offset <0: initial distance; fn: f(t)), 3 ChLinkLockPointSpline, 4 ChLinkLockTrajectory
// (fn: time law 0..1); curves through `pts` (absolute). Returns an item id.
int omp_lock_link_add(OmpSys* s, int type, int ia, int ib, const double pa[3], const double pb[3], const double axis[3],
                      const double* p, int np, int fn, const double* pts, int npts);
// ChLinkMotorRotationDriveline (linear=0) / ChLinkMotorLinearDriveline (1): inner shafts tied to
// shafts s1, s2 (and s3 = rotational shaft of the linear motor); -1 = free.
int omp_motor_driveline_add(OmpSys* s, int linear, int ka, int ia, int kb, int ib, const double pos[3], const double axis[3],
                            int s1, int s2, int s3);
// ChFeeder on a body: vibration v[0..2] translational, v[3..5] rotational amplitudes.
int omp_feeder_add(OmpSys* s, int body, const double pos[3], const double v[6]);
// ChParticleCloud of n spheres placed in a box or at explicit positions (3*n doubles). Returns a cloud id.
int omp_particles_add(OmpSys* s, int n, const double lo[3], const double hi[3], double radius, double density, double friction,
                      double young, int seed, double rolling, double spinning);
int omp_particles_add_positions(OmpSys* s, int n, const double* positions, double radius, double density, double friction,
                                double young, double rolling, double spinning);
int omp_particles_get(OmpSys* s, int cloud, double* out, int max);
// Particle linear velocities (absolute frame, 3 per particle). Returns count written.
int omp_particles_get_vel(OmpSys* s, int cloud, double* out, int max);
// Sets per-particle external force UserForce (absolute frame, 3 per particle); zeros any remaining particles.
int omp_particles_set_forces(OmpSys* s, int cloud, const double* forces, int n);
// ChLoadBodyInertia (added mass / inertia) and ChLoadHydrodynamics (6x6 diagonal added mass).
int omp_body_inertia_add(OmpSys* s, int body, const double offset[3], double mass, const double ixx[3], const double ixy[3]);
int omp_added_mass_add(OmpSys* s, int body, const double diag[6], int body_frame);

// Chrono::Peridynamics solid / liquid filling a box (shape 0, size xyz) or sphere (shape 1,
// radius size[0]). material: 0 ChMatterPeriBB, 1 ChMatterPeriBBimplicit, 2 ChMatterPeriLinearElastic,
// 3 ChMatterPeriSprings, 4 ChMatterPeriSpringsBreakable, 5 ChMatterPeriLiquid; mp = E, damping,
// max stretch (0: none), nu, k, r, viscosity, pressure stiffness. Nodes inside the box
// fix_lo..fix_hi are fixed (fix != 0); the others get the initial velocity. gravity == 0: the matter ignores
// the gravity of the system (set it before this call). Returns an id.
int omp_peri_add(OmpSys* s, int material, const double* mp, int nmp, int shape, const double size[3], const double pos[3],
                 const double quat[4], double spacing, double density, double horizon, double collision, const double fix_lo[3],
                 const double fix_hi[3], int fix, const double vel[3], double friction, double young, int gravity);
// node positions (3 per node); returns the node count (out may be null)
int omp_peri_nodes(OmpSys* s, int peri, double* out, int max);
// nodes, bonds, broken bonds, mean / max node speed
int omp_peri_get(OmpSys* s, int peri, double out[5]);
// SMC contact: stiff (implicit contact Jacobians) and force model 0 Hertz, 1 Hooke, 2 Flores, 3 plain Coulomb
void omp_set_contact(OmpSys* s, int stiff, int model);
// Per-system collision envelope / margin applied to collision models created afterwards on `s`
// (values <= 0 keep the contact-method defaults: SMC envelope 0, NSC 0.03 m, margin 0.01 m, and
// enable automatic size-relative margin/envelope scaling). Thread-safe across concurrent OmpSys instances.
void omp_sys_set_collision_envelope(OmpSys* s, double envelope, double margin);
// Per-system collision envelope and margin now in force on `s`: out[0] envelope, out[1] margin
void omp_sys_get_collision_envelope(const OmpSys* s, double out[2]);
// Legacy no-op / read-only wrappers kept for source compatibility; prefer omp_sys_set_collision_envelope.
void omp_set_collision_envelope(double envelope, double margin);
void omp_get_collision_envelope(double out[2]);
// 1 if the linear solver kind (omp_set_solver) is available in this build
int omp_solver_available(int kind);

// ChLinkNodeSlopeFrame on the xyzD nodes of a selection (body -1: ground; dir null: current
// slope). Returns the number of links.
int omp_node_slope_add(OmpSys* s, const int* nodes, int n, int body, const double* dir);
// ChLinkNodeFace: node tied to the triangle n1 n2 n3 (xyz or xyzrot nodes)
int omp_node_face_tie(OmpSys* s, int node, int n1, int n2, int n3);
// ChLinkBeamIGAFrame: the IGA beam elements using the given nodes slide through a body frame
// (outlet along the frame X axis) at pos. Returns an item id.
int omp_beam_sleeve_add(OmpSys* s, const int* nodes, int n, int body, const double pos[3]);

int omp_body_visual(OmpSys* s, int body, double* verts, int maxv, int* tris, int maxt, float rgb[3], int* nv, int* nt);

// ---- Chrono composite shell and plasticity wirings (see omp_chrono_c1.cpp) ---
int omp_fe_shell_laminate_add(OmpSys* s, int mesh, int code, const double* xyz, int nnodes, const double* dirs,
                              const int* boundary, const int* conn, int nelem, int npe, const double* plies,
                              int nplies, int stride, int z_ref_mode, double z_ref_val, int* first_node, int* part_id);
int omp_fe_shell_num_layers(OmpSys* s, int part);
int omp_fe_shell_plasticity_eval(int kind, double E, double nu, double sigma_y, double H, double thickness,
                                 double theta_deg, const double strain[6], double out_stress[6], double* out_eq_pstrain);
int omp_set_explicit_integrator(OmpSys* s, int type, int diagonal_lumping, double ck, double cr);

// HydroChrono ChFsiSystemTDPF (time-domain potential-flow FSI)
int omp_tdpf_available(void);
int omp_tdpf_create(OmpSys* s, const char* hydro_h5_file, double step_size);
int omp_tdpf_add_body(OmpSys* s, int body_id, const char* hydro_body_name, const double ref_pt[3]);
int omp_tdpf_set_waves(OmpSys* s, int wave_type, double amp_or_hs, double period_or_tp, double dir_deg,
                       double gamma, double depth, double ramp_s, int n_omega, int seed);
int omp_tdpf_set_radiation(OmpSys* s, int method, double trunc_s);
int omp_tdpf_initialize(OmpSys* s);
int omp_tdpf_step(OmpSys* s, double dt);
int omp_tdpf_body_force(OmpSys* s, int tdpf_body_idx, double out[6]);
double omp_tdpf_wave_elevation(OmpSys* s, double x, double y);
int omp_tdpf_wave_velocity(OmpSys* s, double x, double y, double z, double out[3]);

// Chrono::Sensor (0 = unavailable, 1 = dynamic IMU/GPS only, 2 = render backend active)
int omp_sensor_available(void);
int omp_sensor_manager_init(OmpSys* s, int max_engines, int verbose);
int omp_sensor_add_point_light(OmpSys* s, const double pos[3], const double color[3], double max_range);
int omp_sensor_add_camera(OmpSys* s, int body_id, float update_rate, const double offset_pos[3],
                          const double offset_quat[4], int width, int height, float hfov_rad, int depth_mode);
int omp_visual_set_hapke(OmpSys* s, int body_id, float w, float b, float c, float b_s0, float h_s, float phi,
                         float theta_p_deg);
int omp_sensor_add_phys_camera(OmpSys* s, int body_id, float update_rate, const double offset_pos[3],
                               const double offset_quat[4], int width, int height, int supersample, float gamma);
int omp_sensor_add_lidar(OmpSys* s, int body_id, float update_rate, const double offset_pos[3],
                         const double offset_quat[4], int h_samples, int v_channels, float hfov_rad,
                         float max_vert_rad, float min_vert_rad, float max_dist);
int omp_sensor_add_radar(OmpSys* s, int body_id, float update_rate, const double offset_pos[3],
                         const double offset_quat[4], int h_samples, int v_samples, float hfov_rad,
                         float vfov_rad, float max_dist);
int omp_sensor_add_imu(OmpSys* s, int kind, int body_id, float update_rate, const double offset_pos[3],
                       const double offset_quat[4], const double noise_stdev[3], const double gps_ref[3]);
int omp_sensor_add_gps(OmpSys* s, int body_id, float update_rate, const double offset_pos[3],
                       const double offset_quat[4], const double gps_ref[3], const double noise_stdev[3]);
int omp_sensor_update(OmpSys* s);
int omp_sensor_get_camera_summary(OmpSys* s, int sid, double out[8]);
int omp_sensor_get_camera_rgba(OmpSys* s, int sid, uint8_t* rgba_out, int max_bytes, int* width, int* height, double* timestamp);
int omp_sensor_get_camera_depth(OmpSys* s, int sid, float* depth_out, int max_pixels, int* width, int* height, double* timestamp);
int omp_sensor_get_lidar(OmpSys* s, int sid, float* xyzi_out, int max_pts, double* timestamp);
// Latest LiDAR scan buffer timestamp without copying the point cloud (*timestamp = NaN if no scan yet).
// Returns 1 if a scan buffer is available, 0 if no scan yet, -1 on error.
int omp_sensor_get_lidar_ts(OmpSys* s, int sid, double* timestamp);
int omp_sensor_get_radar(OmpSys* s, int sid, float* targets_out, int max_targets, double* timestamp);
int omp_sensor_get_imu(OmpSys* s, int sid, double out[4]);
int omp_sensor_get_gps(OmpSys* s, int sid, double out[4]);
int omp_contact_wrench(OmpSys* s, int body, int counterpart_body, double out[9]);
int omp_contact_wrenches_batch(OmpSys* s, int count, const int* bodies, const int* counterpart_bodies, double* out_9n);

// ---- PDE CPU matrix-engine kernels (see omp_accel.cpp) ----------------------
// Returns 1 on Apple Accelerate (AMX/SME), 2 on Intel oneMKL, 0 otherwise (faer fallback).
int omp_pde_matrix_backend(void);
// Toggle Accelerate BLAS single-threaded execution (no-op on platforms without BLASSetThreading).
void omp_set_blas_single_threaded(int single);
// Sparse direct factorization of an n x n 0-based CSC matrix.
// kind: 0 = SPD Cholesky (lower triangle only), 1 = symmetric indefinite LDL^T (lower triangle only),
//       2 = unsymmetric LU (or QR fallback on older macOS).
// Precondition: col_ptr/row_idx form a valid 0-based CSC matrix (validated once by the caller).
// Sets *out_actual_kind to 0 (Cholesky), 1 (LDLT), 2 (LU), or 3 (QR) on success; returns NULL on failure.
void* omp_pde_sparse_factor(int32_t n, const int64_t* col_ptr, const int32_t* row_idx, const double* vals,
                            int32_t kind, int32_t* out_actual_kind);
// Updates numeric CSC values in place and refactorizes reusing the cached symbolic factorization.
// vals must have length nnz matching the original omp_pde_sparse_factor call. Returns 0 on success.
int omp_pde_sparse_refactor(void* handle, const double* vals, int nnz);
// Multi-RHS solve A * X = B for column-major B and X of shape (n x nrhs). Returns 0 on success.
int32_t omp_pde_sparse_solve(void* handle, int32_t n, int32_t nrhs, const double* rhs_col_major,
                             double* sol_col_major);
void omp_pde_sparse_free(void* handle);
// Dense column-major BLAS-3 GEMM: C = alpha * A * B + beta * C. Returns 0 on success.
int32_t omp_pde_dense_dgemm(int32_t m, int32_t n, int32_t k, double alpha, const double* a_col, int32_t lda,
                            const double* b_col, int32_t ldb, double beta, double* c_col, int32_t ldc);
// Dense column-major linear solve A * X = B in place (overwrites A with factors and B with X).
// When spd != 0, tries Cholesky (dposv) first and falls back to LU (dgesv). Returns 0 on success.
int32_t omp_pde_dense_solve(int32_t n, int32_t nrhs, double* a_col_inout, double* b_col_inout, int32_t spd);

#ifdef __cplusplus
}
#endif

#endif
