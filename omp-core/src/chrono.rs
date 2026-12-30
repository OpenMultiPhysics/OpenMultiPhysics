//! Safe Rust wrapper over the `omp_chrono` C bridge (Project Chrono core, modal and vehicle).
//!
//! Every method maps one-to-one onto a function in `bridge/omp_chrono.h`; all physics is
//! done by Chrono.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_int, c_uint, c_void};

#[repr(C)]
struct OmpSys {
    _private: [u8; 0],
}

#[repr(C)]
struct OmpCadMesh {
    _private: [u8; 0],
}

/// Activity probe snapshot returned by [`Sim::activity_probe`], matching `OmpActivity` in `omp_chrono.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Activity {
    pub n_contacts: u64,
    pub active_bodies: u64,
    /// Maximum normal closing speed `|(vA - vB) . n_c|` across active contacts [m/s].
    pub max_v_contact_normal: f64,
    /// Conservative lower bound on time-to-impact across colliding AABBs [s] (`f64::INFINITY` if separating/none).
    pub broadphase_min_toi: f64,
    /// Rigid-body + particle-cloud kinetic energy [J].
    pub ke_bodies: f64,
    /// Finite-element nodal kinetic energy [J].
    pub ke_fe: f64,
    /// Maximum element equivalent plastic strain increment of the last dynamics step [-].
    pub max_plastic_inc: f64,
    /// Nonzero if the Chrono system contains FEA meshes or multiphysics FEA solids.
    pub has_fe: c_int,
    /// Nonzero if any FEA part has a thermal or scalar field.
    pub fe_has_thermal: c_int,
}

impl Default for Activity {
    fn default() -> Self {
        Self {
            n_contacts: 0,
            active_bodies: 0,
            max_v_contact_normal: 0.0,
            broadphase_min_toi: f64::INFINITY,
            ke_bodies: 0.0,
            ke_fe: 0.0,
            max_plastic_inc: 0.0,
            has_fe: 0,
            fe_has_thermal: 0,
        }
    }
}

type D = *const c_double;

// SAFETY: FFI declarations matching the C ABI in `omp/bridge/omp_chrono.h` (verified by `scripts/dev.py audit`).
unsafe extern "C" {
    fn omp_create_ex(nsc: c_int, multicore: c_int, threads: c_int) -> *mut OmpSys;
    fn omp_multicore_available() -> c_int;
    fn omp_freq_response(s: *mut OmpSys, freqs: *const f64, nf: c_int, eta: f64) -> c_int;
    fn omp_freq_prepare(s: *mut OmpSys, freqs: *const f64, nf: c_int, eta: f64) -> c_int;
    fn omp_freq_solve(s: *mut OmpSys, k0: c_int, k1: c_int) -> c_int;
    fn omp_set_cancel(s: *mut OmpSys, flag: *const u8);
    fn omp_freq_show(s: *mut OmpSys, k: c_int, phase: f64, scale: f64) -> c_int;
    fn omp_freq_maxabs(s: *mut OmpSys, k: c_int) -> f64;
    fn omp_is_multicore(s: *mut OmpSys) -> c_int;
    fn omp_set_multicore_envelope(s: *mut OmpSys, envelope: f64);
    fn omp_destroy(s: *mut OmpSys);
    fn omp_last_error(s: *const OmpSys) -> *const c_char;
    fn omp_chrono_version() -> *const c_char;
    fn omp_bridge_abi_version() -> c_int;
    fn omp_set_gravity(s: *mut OmpSys, g: D);
    fn omp_set_data_path(p: *const c_char);
    fn omp_function(s: *mut OmpSys, kind: c_int, p: D, np: c_int) -> c_int;
    fn omp_function_eval(s: *mut OmpSys, f: c_int, t: c_double) -> c_double;
    fn omp_function_der(s: *mut OmpSys, f: c_int, t: c_double) -> c_double;
    fn omp_mp_volume(s: *mut OmpSys, solid: c_int, elems: *const c_int, ne: c_int) -> c_double;
    fn omp_monitor_add(s: *mut OmpSys, kind: c_int, id: c_int, nodes: *const c_int, n: c_int) -> c_int;
    fn omp_monitor_get(s: *mut OmpSys, mon: c_int, out: *mut c_double, max: c_int) -> c_int;
    fn omp_function_set_const(s: *mut OmpSys, f: c_int, v: c_double);
    fn omp_function_wrap_live(s: *mut OmpSys, base_fn: c_int) -> c_int;
    fn omp_function_set_override(s: *mut OmpSys, f: c_int, enable: c_int, v: c_double, dv: c_double);
    fn omp_body_add(
        s: *mut OmpSys,
        shape: c_int,
        dims: D,
        pts: D,
        npts: c_int,
        path: *const c_char,
        mass_mode: c_int,
        density: c_double,
        mass: c_double,
        inertia: D,
        pos: D,
        quat: D,
        vel: D,
        angvel: D,
        fixed: c_int,
        collide: c_int,
        friction: c_double,
        restitution: c_double,
        young: c_double,
        rolling: c_double,
        spinning: c_double,
    ) -> c_int;
    fn omp_body_add_heightfield(
        s: *mut OmpSys,
        nx: c_int,
        ny: c_int,
        lx: c_double,
        ly: c_double,
        heights: D,
        pos: D,
        quat: D,
        fixed: c_int,
        mass: c_double,
        swept_radius: c_double,
        friction: c_double,
        restitution: c_double,
        young: c_double,
        rolling: c_double,
        spinning: c_double,
    ) -> c_int;
    fn omp_body_get(s: *mut OmpSys, body: c_int, out: *mut c_double);
    fn omp_bodies_get_batch(s: *mut OmpSys, ids: *const c_int, count: c_int, out16: *mut c_double) -> c_int;
    fn omp_num_contacts(s: *mut OmpSys) -> c_int;
    fn omp_nodes_set_vel(s: *mut OmpSys, first: c_int, count: c_int, vel: D) -> c_int;
    fn omp_body_set_com(s: *mut OmpSys, body: c_int, com: D) -> c_int;
    fn omp_beam_stress(s: *mut OmpSys, part: c_int, c: c_double, area: c_double, inertia: c_double) -> c_double;
    fn omp_beam_stress_loc(
        s: *mut OmpSys,
        part: c_int,
        c: c_double,
        area: c_double,
        inertia: c_double,
        loc_out: *mut c_double,
    ) -> c_double;
    fn omp_body_get_ext(s: *mut OmpSys, body: c_int, out: *mut c_double);
    fn omp_body_load(s: *mut OmpSys, body: c_int, is_torque: c_int, point: D, dir: D, local: c_int, f: c_int) -> c_int;
    fn omp_energy(s: *mut OmpSys, out: *mut c_double);
    fn omp_elastic_energy(s: *mut OmpSys) -> c_double;
    fn omp_contact_stats(s: *mut OmpSys, body: c_int, out: *mut c_double);
    fn omp_contact_friction_stats(
        s: *mut OmpSys,
        body_id: c_int,
        tang_sum: *mut c_double,
        tang_max: *mut c_double,
        sliding_count: *mut c_int,
    ) -> c_int;
    fn omp_fe_contact_stats(
        s: *mut OmpSys,
        part_id: c_int,
        normal_sum: *mut c_double,
        tang_sum: *mut c_double,
        max_pressure: *mut c_double,
    ) -> c_int;
    fn omp_solver_stats(s: *mut OmpSys, out: *mut c_double);
    fn omp_solver_detail_timers(
        s: *mut OmpSys,
        timers: *mut c_double,
        total_steps: *mut u64,
        factorizations: *mut u64,
    );
    fn omp_max_violation(s: *mut OmpSys) -> c_double;
    fn omp_contacts(s: *mut OmpSys, cap: c_int, out: *mut c_double) -> c_int;
    fn omp_conveyor_add(
        s: *mut OmpSys,
        pos: D,
        quat: D,
        lx: c_double,
        ly: c_double,
        lz: c_double,
        speed: c_double,
        friction: c_double,
    ) -> c_int;
    fn omp_joint_add(
        s: *mut OmpSys,
        ty: c_int,
        ka: c_int,
        ia: c_int,
        kb: c_int,
        ib: c_int,
        pos: D,
        axis: D,
        pos2: D,
        extra: D,
        nextra: c_int,
    ) -> c_int;
    fn omp_tsda_add(
        s: *mut OmpSys,
        ia: c_int,
        ib: c_int,
        pa: D,
        pb: D,
        k: c_double,
        c: c_double,
        l0: c_double,
        f: c_int,
        fd: c_int,
    ) -> c_int;
    fn omp_rsda_add(
        s: *mut OmpSys,
        ia: c_int,
        ib: c_int,
        pos: D,
        axis: D,
        k: c_double,
        c: c_double,
        a0: c_double,
        f: c_int,
    ) -> c_int;
    fn omp_bushing_add(s: *mut OmpSys, ty: c_int, ia: c_int, ib: c_int, pos: D, axis: D, k: D, c: D) -> c_int;
    fn omp_bodybody_law_add(
        s: *mut OmpSys,
        ia: c_int,
        ib: c_int,
        pos: D,
        axis: D,
        law: crate::bearing::law::LawFn,
        free: crate::bearing::law::FreeFn,
        ctx: *mut c_void,
        ndiag: c_int,
    ) -> c_int;
    fn omp_coupling3d_add(s: *mut OmpSys, ty: c_int, ia: c_int, ib: c_int, pos: D, axis: D, p: D, np: c_int) -> c_int;
    fn omp_motor_rot_add(
        s: *mut OmpSys,
        mode: c_int,
        ka: c_int,
        ia: c_int,
        kb: c_int,
        ib: c_int,
        pos: D,
        axis: D,
        f: c_int,
        guide: c_int,
    ) -> c_int;
    fn omp_motor_lin_add(
        s: *mut OmpSys,
        mode: c_int,
        ka: c_int,
        ia: c_int,
        kb: c_int,
        ib: c_int,
        pos: D,
        axis: D,
        f: c_int,
        guide: c_int,
    ) -> c_int;
    fn omp_hydraulic_add(s: *mut OmpSys, ia: c_int, ib: c_int, pa: D, pb: D, f: c_int, p: D) -> c_int;
    fn omp_support_add(s: *mut OmpSys, kind: c_int, id: c_int, mask: D) -> c_int;
    fn omp_node_support_add(s: *mut OmpSys, node: c_int, mask: D) -> c_int;
    fn omp_motion_add(s: *mut OmpSys, body: c_int, fx: c_int, fy: c_int, fz: c_int, axis: D, fa: c_int) -> c_int;
    fn omp_shaft_add(s: *mut OmpSys, j: c_double, pos0: c_double, speed0: c_double, fixed: c_int) -> c_int;
    fn omp_shaft_get(s: *mut OmpSys, shaft: c_int, out: *mut c_double);
    fn omp_shaft_couple_add(
        s: *mut OmpSys,
        ty: c_int,
        s1: c_int,
        s2: c_int,
        s3: c_int,
        p: D,
        np: c_int,
        f1: c_int,
        f2: c_int,
    ) -> c_int;
    fn omp_shaft_torque_set(s: *mut OmpSys, item: c_int, torque: c_double);
    fn omp_shaft_gear_backlash_set(s: *mut OmpSys, item: c_int, delta_m: c_double);
    fn omp_shaft_body_add(s: *mut OmpSys, ty: c_int, shaft: c_int, body: c_int, dir: D, pos: D) -> c_int;
    fn omp_shaft_gearbox_add(
        s: *mut OmpSys,
        ty: c_int,
        s1: c_int,
        s2: c_int,
        body: c_int,
        ratio: c_double,
        d1: D,
        d2: D,
    ) -> c_int;
    fn omp_item_get(s: *mut OmpSys, item: c_int, out: *mut c_double, max: c_int) -> c_int;
    fn omp_mesh_add(s: *mut OmpSys, gravity: c_int) -> c_int;
    fn omp_mesh_add_modal(
        s: *mut OmpSys,
        gravity: c_int,
        nmodes: c_int,
        method: c_int,
        alpha: c_double,
        beta: c_double,
    ) -> c_int;
    fn omp_mesh_set_modal_options(
        s: *mut OmpSys,
        mesh: c_int,
        static_correction: c_int,
        modal_zeta: c_double,
    ) -> c_int;
    fn omp_beam_add(s: *mut OmpSys, mesh: c_int, nel: c_int, a: D, b: D, ydir: D, mat: D, first: *mut c_int) -> c_int;
    fn omp_cable_add(s: *mut OmpSys, mesh: c_int, nel: c_int, a: D, b: D, mat: D, first: *mut c_int) -> c_int;
    fn omp_plate_add(
        s: *mut OmpSys,
        mesh: c_int,
        origin: D,
        lx: c_double,
        ly: c_double,
        nx: c_int,
        ny: c_int,
        mat: D,
        first: *mut c_int,
    ) -> c_int;
    fn omp_fe_part_add(
        s: *mut OmpSys,
        mesh: c_int,
        code: c_int,
        xyz: D,
        nnodes: c_int,
        dirs: D,
        boundary: *const c_int,
        conn: *const c_int,
        nelem: c_int,
        npe: c_int,
        mat: D,
        nmat: c_int,
        first: *mut c_int,
        part: *mut c_int,
    ) -> c_int;
    fn omp_fe_contact(
        s: *mut OmpSys,
        mesh: c_int,
        ty: c_int,
        radius: c_double,
        friction: c_double,
        young: c_double,
    ) -> c_int;
    fn omp_fe_contact_e(
        s: *mut OmpSys,
        mesh: c_int,
        ty: c_int,
        radius: c_double,
        friction: c_double,
        young: c_double,
        restitution: c_double,
        rolling: c_double,
        spinning: c_double,
    ) -> c_int;
    fn omp_lock_link_add(
        s: *mut OmpSys,
        ty: c_int,
        ia: c_int,
        ib: c_int,
        pa: *const c_double,
        pb: *const c_double,
        axis: *const c_double,
        p: *const c_double,
        np: c_int,
        f: c_int,
        pts: *const c_double,
        npts: c_int,
    ) -> c_int;
    fn omp_motor_driveline_add(
        s: *mut OmpSys,
        linear: c_int,
        ka: c_int,
        ia: c_int,
        kb: c_int,
        ib: c_int,
        pos: *const c_double,
        axis: *const c_double,
        s1: c_int,
        s2: c_int,
        s3: c_int,
    ) -> c_int;
    fn omp_feeder_add(s: *mut OmpSys, body: c_int, pos: *const c_double, v: *const c_double) -> c_int;
    fn omp_particles_add(
        s: *mut OmpSys,
        n: c_int,
        lo: *const c_double,
        hi: *const c_double,
        radius: c_double,
        density: c_double,
        friction: c_double,
        young: c_double,
        seed: c_int,
        rolling: c_double,
        spinning: c_double,
    ) -> c_int;
    fn omp_particles_add_positions(
        s: *mut OmpSys,
        n: c_int,
        positions: *const c_double,
        radius: c_double,
        density: c_double,
        friction: c_double,
        young: c_double,
        rolling: c_double,
        spinning: c_double,
    ) -> c_int;
    fn omp_particles_get(s: *mut OmpSys, cloud: c_int, out: *mut c_double, max: c_int) -> c_int;
    fn omp_particles_get_vel(s: *mut OmpSys, cloud: c_int, out: *mut c_double, max: c_int) -> c_int;
    fn omp_particles_set_forces(s: *mut OmpSys, cloud: c_int, forces: *const c_double, n: c_int) -> c_int;
    fn omp_body_inertia_add(
        s: *mut OmpSys,
        body: c_int,
        offset: *const c_double,
        mass: c_double,
        ixx: *const c_double,
        ixy: *const c_double,
    ) -> c_int;
    fn omp_added_mass_add(s: *mut OmpSys, body: c_int, diag: *const c_double, body_frame: c_int) -> c_int;
    fn omp_peri_add(
        s: *mut OmpSys,
        material: c_int,
        mp: *const c_double,
        nmp: c_int,
        shape: c_int,
        size: *const c_double,
        pos: *const c_double,
        quat: *const c_double,
        spacing: c_double,
        density: c_double,
        horizon: c_double,
        collision: c_double,
        fix_lo: *const c_double,
        fix_hi: *const c_double,
        fix: c_int,
        vel: *const c_double,
        friction: c_double,
        young: c_double,
        gravity: c_int,
    ) -> c_int;
    fn omp_peri_nodes(s: *mut OmpSys, peri: c_int, out: *mut c_double, max: c_int) -> c_int;
    fn omp_peri_get(s: *mut OmpSys, peri: c_int, out: *mut c_double) -> c_int;
    fn omp_solver_available(kind: c_int) -> c_int;
    fn omp_set_contact(s: *mut OmpSys, stiff: c_int, model: c_int);
    fn omp_sys_set_collision_envelope(s: *mut OmpSys, envelope: c_double, margin: c_double);
    fn omp_sys_get_collision_envelope(s: *const OmpSys, out: *mut c_double);
    fn omp_set_collision_envelope(envelope: c_double, margin: c_double);
    fn omp_get_collision_envelope(out: *mut c_double);
    fn omp_body_collision(s: *mut OmpSys, body: c_int, out: *mut c_double);
    fn omp_set_collision_split(s: *mut OmpSys, boxes: c_int);
    fn omp_node_slope_add(s: *mut OmpSys, nodes: *const c_int, n: c_int, body: c_int, dir: *const c_double) -> c_int;
    fn omp_node_face_tie(s: *mut OmpSys, node: c_int, n1: c_int, n2: c_int, n3: c_int) -> c_int;
    fn omp_beam_sleeve_add(s: *mut OmpSys, nodes: *const c_int, n: c_int, body: c_int, pos: *const c_double) -> c_int;
    fn omp_node_fix_pos(s: *mut OmpSys, node: c_int) -> c_int;
    fn omp_node_slope_support_add(s: *mut OmpSys, node: c_int, rot_mask: D) -> c_int;
    fn omp_bst_clamp_edges(s: *mut OmpSys, nodes: *const c_int, n: c_int) -> c_int;
    fn omp_terrain_heights(
        s: *mut OmpSys,
        vehicle: c_int,
        x0: c_double,
        y0: c_double,
        dx: c_double,
        dy: c_double,
        nx: c_int,
        ny: c_int,
        out: *mut c_double,
    ) -> c_int;
    fn omp_cad_available() -> c_int;
    fn omp_cad_error() -> *const std::os::raw::c_char;
    fn omp_cad_load(path: *const std::os::raw::c_char, deflection: c_double, nv: *mut c_int, nt: *mut c_int) -> c_int;
    fn omp_cad_get(verts: *mut c_double, tris: *mut c_int);
    fn omp_cad_free(handle: i64);
    fn omp_cad_free_buf(ptr: *mut c_void);
    fn omp_cad_from_file(path: *const c_char) -> i64;
    fn omp_cad_from_brep(data: *const u8, len: c_int) -> i64;
    fn omp_cad_to_brep(handle: i64, out_buf: *mut *mut u8, out_len: *mut c_int) -> c_int;
    fn omp_cad_box(center: D, size: D, rot_deg: D) -> i64;
    fn omp_cad_sphere(center: D, r: c_double) -> i64;
    fn omp_cad_cylinder(a: D, b: D, r: c_double) -> i64;
    fn omp_cad_cone(a: D, b: D, ra: c_double, rb: c_double) -> i64;
    fn omp_cad_torus(center: D, axis: D, major: c_double, minor: c_double) -> i64;
    fn omp_cad_prism(poly2d: D, npts: c_int, origin: D, rot_deg: D, dir: D) -> i64;
    fn omp_cad_revol(
        poly2d: D,
        npts: c_int,
        origin: D,
        rot_deg: D,
        axis_origin: D,
        axis_dir: D,
        angle_deg: c_double,
    ) -> i64;
    fn omp_cad_transform(handle: i64, translate: D, rot_deg: D, scale: c_double) -> i64;
    fn omp_cad_boolean(a: i64, b: i64, op: c_int) -> i64;
    fn omp_cad_fillet(handle: i64, edge_ids: *const c_uint, n_edges: c_int, radius: c_double) -> i64;
    fn omp_cad_chamfer(handle: i64, edge_ids: *const c_uint, n_edges: c_int, dist: c_double) -> i64;
    fn omp_cad_tessellate(
        handle: i64,
        deflection: c_double,
        nv: *mut c_int,
        nt: *mut c_int,
        nep: *mut c_int,
        nes: *mut c_int,
        nvert: *mut c_int,
    ) -> *mut OmpCadMesh;
    fn omp_cad_mesh_get(
        mesh: *const OmpCadMesh,
        verts: *mut c_double,
        tris: *mut c_uint,
        face_ids: *mut c_uint,
        edge_pts: *mut c_double,
        edge_segs: *mut c_uint,
        edge_ids: *mut c_uint,
        vertices: *mut c_double,
    );
    fn omp_cad_mesh_free(mesh: *mut OmpCadMesh);
    fn omp_cad_mass_props(
        handle: i64,
        volume: *mut c_double,
        area: *mut c_double,
        centroid: *mut c_double,
        inertia: *mut c_double,
    ) -> c_int;
    fn omp_body_visual(
        s: *mut OmpSys,
        body: c_int,
        verts: *mut c_double,
        maxv: c_int,
        tris: *mut c_int,
        maxt: c_int,
        rgb: *mut f32,
        nv: *mut c_int,
        nt: *mut c_int,
    ) -> c_int;
    fn omp_mp_contact(
        s: *mut OmpSys,
        solid: c_int,
        ty: c_int,
        radius: c_double,
        friction: c_double,
        young: c_double,
        restitution: c_double,
        rolling: c_double,
        spinning: c_double,
    ) -> c_int;
    fn omp_fe_part_stress(s: *mut OmpSys, part: c_int, out: *mut c_double, max: c_int) -> c_int;
    fn omp_fe_part_stress_kind(s: *mut OmpSys, part: c_int, what: c_int, out: *mut c_double, max: c_int) -> c_int;
    fn omp_fe_part_stress_all(
        s: *mut OmpSys,
        part_id: c_int,
        max_elems: c_int,
        tensor_out: *mut c_double,
        vm_out: *mut c_double,
        s1_out: *mut c_double,
        s3_out: *mut c_double,
        tresca_out: *mut c_double,
        hydro_out: *mut c_double,
        shell_res_out: *mut c_double,
        max_info_out: *mut c_double,
        max_elem_out: *mut c_int,
    ) -> c_int;
    fn omp_part_nodal_stresses(
        s: *mut OmpSys,
        part: c_int,
        out_voigt6: *mut c_double,
        out_coords3: *mut c_double,
        max_nodes: c_int,
    ) -> c_int;
    fn omp_mp_nodal_stresses(
        s: *mut OmpSys,
        solid: c_int,
        out_voigt6: *mut c_double,
        out_coords3: *mut c_double,
        max_nodes: c_int,
    ) -> c_int;
    fn omp_part_init_vel(s: *mut OmpSys, part: c_int, v3: D) -> c_int;
    fn omp_fea_init_vel(s: *mut OmpSys, part: c_int, v3: D) -> c_int;
    fn omp_mp_init_vel(s: *mut OmpSys, solid: c_int, v3: D) -> c_int;
    fn omp_part_centrifugal_load(
        s: *mut OmpSys,
        part: c_int,
        axis3: D,
        origin3: D,
        omega: c_double,
        fun: c_int,
    ) -> c_int;
    fn omp_mp_centrifugal_load(
        s: *mut OmpSys,
        solid: c_int,
        axis3: D,
        origin3: D,
        omega: c_double,
        fun: c_int,
    ) -> c_int;
    fn omp_fe_part_section(s: *mut OmpSys, part: c_int, out: *mut c_double) -> c_int;
    fn omp_part_count(s: *mut OmpSys) -> c_int;
    fn omp_node_kin(s: *mut OmpSys, node: c_int, out: *mut c_double);
    fn omp_node_count(s: *mut OmpSys) -> c_int;
    fn omp_node_get(s: *mut OmpSys, node: c_int, out: *mut c_double);
    fn omp_nodes_pos(s: *mut OmpSys, first: c_int, count: c_int, out: *mut c_double);
    fn omp_nodes_field(s: *mut OmpSys, first: c_int, count: c_int, out: *mut c_double);
    fn omp_node_fix(s: *mut OmpSys, node: c_int, fixed: c_int);
    fn omp_node_attach(s: *mut OmpSys, node: c_int, body: c_int) -> c_int;
    fn omp_node_weld(s: *mut OmpSys, a: c_int, b: c_int) -> c_int;
    fn omp_node_load(s: *mut OmpSys, node: c_int, f: D, fun: c_int) -> c_int;
    fn omp_fea_nodal_force_add(
        s: *mut OmpSys,
        nodes: *const c_int,
        forces3: *const c_double,
        n: c_int,
        fun: c_int,
    ) -> c_int;
    fn omp_fea_nodal_spring_add(s: *mut OmpSys, node_id: c_int, kx: c_double, ky: c_double, kz: c_double) -> c_int;
    fn omp_fea_node_plane_roller_add(s: *mut OmpSys, node: c_int, normal: D) -> c_int;
    fn omp_fea_node_cyclic_tie_add(s: *mut OmpSys, master_node: c_int, slave_node: c_int, rot9: D) -> c_int;
    fn omp_fea_nodes_disp_mask(
        s: *mut OmpSys,
        nodes: *const c_int,
        n: c_int,
        mask_xyz: c_int,
        fn_x: c_int,
        fn_y: c_int,
        fn_z: c_int,
    ) -> c_int;
    fn omp_fea_pressure_follower_add(
        s: *mut OmpSys,
        tri_nodes: *const c_int,
        n_tris: c_int,
        p_scale: c_double,
        fn_id: c_int,
    ) -> c_int;
    fn omp_nodes_state(s: *mut OmpSys, nodes: *const c_int, n: c_int, out: *mut c_double);
    fn omp_nodes_ext_force(s: *mut OmpSys, nodes: *const c_int, n: c_int, f: *const c_double) -> c_int;
    fn omp_nodes_ext_torque(s: *mut OmpSys, nodes: *const c_int, n: c_int, t: *const c_double) -> c_int;
    fn omp_node_scalar_bc(s: *mut OmpSys, node: c_int, fixed: c_int, v: c_double, fun: c_int) -> c_int;
    fn omp_scalar_part_materials(
        s: *mut OmpSys,
        part: c_int,
        eps: *const c_double,
        sigma: *const c_double,
        nelem: c_int,
        mode: c_int,
    ) -> c_int;
    fn omp_nodes_set_field(s: *mut OmpSys, first: c_int, count: c_int, v: *const c_double) -> c_int;
    fn omp_node_potential_bc(s: *mut OmpSys, node: c_int, v: c_double, fun: c_int) -> c_int;
    fn omp_node_scalar_rate_load(s: *mut OmpSys, node: c_int, q: c_double, fun: c_int) -> c_int;
    fn omp_mp_part_add(
        s: *mut OmpSys,
        mode: c_int,
        etype: c_int,
        xyz: D,
        nn: c_int,
        conn: *const c_int,
        ne: c_int,
        mat: D,
    ) -> c_int;
    fn omp_mp_nodes_bc(
        s: *mut OmpSys,
        solid: c_int,
        nodes: *const c_int,
        n: c_int,
        ty: c_int,
        v: c_double,
        fun: c_int,
    ) -> c_int;
    fn omp_mp_nodes_bc_mask(
        s: *mut OmpSys,
        solid: c_int,
        nodes: *const c_int,
        n: c_int,
        mask_xyz: c_int,
    ) -> c_int;
    fn omp_mp_nodes_disp_mask(
        s: *mut OmpSys,
        solid: c_int,
        nodes: *const c_int,
        n: c_int,
        mask_xyz: c_int,
        fn_x: c_int,
        fn_y: c_int,
        fn_z: c_int,
    ) -> c_int;
    fn omp_mp_nodal_force_add(
        s: *mut OmpSys,
        solid: c_int,
        nodes: *const c_int,
        forces3: *const c_double,
        n: c_int,
        fun: c_int,
    ) -> c_int;
    fn omp_mp_nodal_spring_add(
        s: *mut OmpSys,
        solid: c_int,
        node_id: c_int,
        kx: c_double,
        ky: c_double,
        kz: c_double,
    ) -> c_int;
    fn omp_mp_node_plane_roller_add(s: *mut OmpSys, solid: c_int, node: c_int, normal: D) -> c_int;
    fn omp_mp_node_cyclic_tie_add(
        s: *mut OmpSys,
        master_solid: c_int,
        master_node: c_int,
        slave_solid: c_int,
        slave_node: c_int,
        rot9: D,
    ) -> c_int;
    fn omp_mp_creep_add(
        s: *mut OmpSys,
        solid: c_int,
        rho: c_double,
        young: c_double,
        poisson: c_double,
        a: c_double,
        n: c_double,
        m: c_double,
        law: c_int,
    ) -> c_int;
    fn omp_mp_creep_strain(s: *mut OmpSys, solid: c_int, out: *mut c_double, max: c_int) -> c_int;
    fn omp_mp_creep_strain_max(s: *mut OmpSys, solid: c_int, out_max_eq: *mut c_double) -> c_int;
    fn omp_mp_signorini_add(
        s: *mut OmpSys,
        solid: c_int,
        rho: c_double,
        c10: c_double,
        c01: c_double,
        c20: c_double,
        kappa: c_double,
    ) -> c_int;
    fn omp_mp_tie_node_face(
        s: *mut OmpSys,
        slave_solid: c_int,
        slave_node: c_int,
        master_solid: c_int,
        master_nodes: *const c_int,
        weights: D,
        nw: c_int,
    ) -> c_int;
    fn omp_mp_nodes_temp_values(
        s: *mut OmpSys,
        solid: c_int,
        nodes: *const c_int,
        values: D,
        n: c_int,
        fun: c_int,
    ) -> c_int;
    fn omp_mp_node_load(s: *mut OmpSys, solid: c_int, node: c_int, f: D, fun: c_int) -> c_int;
    fn omp_mp_pressure_follower_add(
        s: *mut OmpSys,
        solid: c_int,
        tri_nodes: *const c_int,
        n_tris: c_int,
        p_scale: c_double,
        fn_id: c_int,
    ) -> c_int;
    fn omp_mp_faces_bc(
        s: *mut OmpSys,
        solid: c_int,
        elems: *const c_int,
        corners: *const c_int,
        nf: c_int,
        nc: c_int,
        ty: c_int,
        p: D,
        np: c_int,
        fun: c_int,
    ) -> c_int;
    fn omp_mp_volume_bc(s: *mut OmpSys, solid: c_int, elems: *const c_int, ne: c_int, fun: c_int) -> c_int;
    fn omp_mp_moving_heat_source_add(
        s: *mut OmpSys,
        solid: c_int,
        elems: *const c_int,
        ne: c_int,
        kind: c_int,
        params: D,
        np: c_int,
        waypoints: D,
        n_wp: c_int,
        int_pts: c_int,
    ) -> c_int;
    fn omp_mp_set_alpha_table(
        s: *mut OmpSys,
        solid: c_int,
        temps: D,
        alphas: D,
        n: c_int,
        mode: c_int,
        secant_ref_temp: c_double,
    ) -> c_int;
    fn omp_mp_node_count(s: *mut OmpSys, solid: c_int) -> c_int;
    fn omp_mp_nodes_get(s: *mut OmpSys, solid: c_int, out: *mut c_double);
    fn omp_mp_nodes_temp_subset(
        s: *mut OmpSys,
        mp_id: c_int,
        indices: *const c_int,
        count: c_int,
        out_temps: *mut c_double,
    ) -> c_int;
    fn omp_set_integrator(s: *mut OmpSys, ty: c_int, max_iters: c_int, tol: c_double);
    fn omp_set_newmark_params(s: *mut OmpSys, gamma: c_double, beta: c_double);
    fn omp_set_solver(s: *mut OmpSys, kind: c_int);
    fn omp_set_vi_iteration_cap(s: *mut OmpSys, cap: c_int);
    fn omp_solver_note(s: *const OmpSys) -> *const c_char;
    fn omp_initialize(s: *mut OmpSys) -> c_int;
    fn omp_step(s: *mut OmpSys, h: c_double) -> c_int;
    fn omp_state_save(s: *mut OmpSys) -> c_int;
    fn omp_state_restore(s: *mut OmpSys) -> c_int;
    fn omp_state_restore_fsi(s: *mut OmpSys) -> c_int;
    fn omp_set_auto_jacobian(s: *mut OmpSys, enable: c_int);
    fn omp_set_step_control(s: *mut OmpSys, enable: c_int);
    fn omp_lu_stats(s: *mut OmpSys, total_steps: *mut u64, factorizations: *mut u64);
    fn omp_set_sleeping(s: *mut OmpSys, enable: c_int, min_speed: c_double, min_wvel: c_double, sleep_time: c_double);
    fn omp_activity_probe(s: *mut OmpSys, out: *mut Activity);
    fn omp_can_hibernate_mech(s: *mut OmpSys) -> c_int;
    fn omp_coast_step(s: *mut OmpSys, dt: c_double) -> c_int;
    fn omp_static(s: *mut OmpSys, nonlinear: c_int) -> c_int;
    fn omp_time(s: *mut OmpSys) -> c_double;
    fn omp_num_coords(s: *mut OmpSys, npos: *mut c_int, nvel: *mut c_int, ncon: *mut c_int) -> c_int;
    fn omp_modal_set_spin(s: *mut OmpSys, omega: D) -> c_int;
    fn omp_modal_solve(
        s: *mut OmpSys,
        nmodes: c_int,
        damped: c_int,
        freq: *mut c_double,
        damping: *mut c_double,
    ) -> c_int;
    fn omp_modal_show(s: *mut OmpSys, mode: c_int, amplitude: c_double, phase: c_double) -> c_int;
    fn omp_modal_effective_mass(s: *mut OmpSys, out: *mut c_double, max: c_int) -> c_int;
    fn omp_modal_generalized_mass(s: *mut OmpSys, out: *mut c_double, max: c_int) -> c_int;
    fn omp_modal_mass_summary(
        s: *mut OmpSys,
        max_modes: c_int,
        max_parts: c_int,
        total_mass_out: *mut c_double,
        total_inertia_out: *mut c_double,
        signed_pf_out: *mut c_double,
        part_strain_energy_out: *mut c_double,
    ) -> c_int;
    fn omp_modal_restore(s: *mut OmpSys);
    fn omp_buckling_solve(s: *mut OmpSys, nmodes: c_int, load_factors: *mut c_double) -> c_int;
    fn omp_buckling_solve_vlasov(
        s: *mut OmpSys,
        params: D,
        offset_and_th: D,
        bc_kind: c_int,
        nelem: c_int,
        p_ref: c_double,
        nmodes: c_int,
        load_factors: *mut c_double,
    ) -> c_int;
    fn omp_arclength_solve(
        s: *mut OmpSys,
        max_steps: c_int,
        dlambda0: c_double,
        lambda_end: c_double,
        lambdas: *mut c_double,
        max_points: c_int,
    ) -> c_int;
    fn omp_arclength_show(s: *mut OmpSys, k: c_int) -> c_int;
    fn omp_mp_material_set(s: *mut OmpSys, solid: c_int, kind: c_int, p: D, np: c_int) -> c_int;
    fn omp_mp_add_jc(s: *mut OmpSys, solid: c_int, p: D, np: c_int) -> c_int;
    fn omp_mp_add_prony(s: *mut OmpSys, solid: c_int, p: D, np: c_int) -> c_int;
    fn omp_mp_plastic_strain(s: *mut OmpSys, solid: c_int, out: *mut c_double, max: c_int) -> c_int;
    fn omp_rbe3_add(s: *mut OmpSys, nodes: *const c_int, n: c_int, w: D, body: c_int) -> c_int;
    fn omp_rbe2_add(s: *mut OmpSys, nodes: *const c_int, n: c_int, mask: *const c_int, body: c_int) -> c_int;
    fn omp_bolt_pretension_add(
        s: *mut OmpSys,
        na: *const c_int,
        nna: c_int,
        nb: *const c_int,
        nnb: c_int,
        axis: D,
        force: c_double,
        fun: c_int,
        t_lock: c_double,
        ref_mass: c_double,
    ) -> c_int;
    fn omp_vehicle_add(
        s: *mut OmpSys,
        model: c_int,
        json: *const c_char,
        engine: *const c_char,
        trans: *const c_char,
        tire: *const c_char,
        opts: D,
        nopts: c_int,
        init: D,
    ) -> c_int;
    fn omp_tracked_vehicle_add(s: *mut OmpSys, model: c_int, opts: D, nopts: c_int, init: D) -> c_int;
    fn omp_terrain_add(s: *mut OmpSys, vehicle: c_int, ty: c_int, file: *const c_char, p: D, np: c_int) -> c_int;
    fn omp_driver_add(
        s: *mut OmpSys,
        vehicle: c_int,
        ty: c_int,
        f1: c_int,
        f2: c_int,
        f3: c_int,
        p: D,
        np: c_int,
        file: *const c_char,
    ) -> c_int;
    fn omp_vehicle_chassis(s: *mut OmpSys, vehicle: c_int) -> c_int;
    fn omp_vehicle_get(s: *mut OmpSys, vehicle: c_int, out: *mut c_double, max: c_int) -> c_int;
    fn omp_vehicle_wheels(s: *mut OmpSys, vehicle: c_int) -> c_int;
    fn omp_vehicle_set_aero(s: *mut OmpSys, vehicle: c_int, cd: c_double, area: c_double, rho: c_double) -> c_int;
    fn omp_vehicle_set_inputs(
        s: *mut OmpSys,
        vehicle: c_int,
        enable: c_int,
        throttle: c_double,
        steering: c_double,
        braking: c_double,
    ) -> c_int;
    fn omp_vehicle_set_drive_mode(s: *mut OmpSys, vehicle: c_int, mode: c_int) -> c_int;
    fn omp_vehicle_attach_shaft(s: *mut OmpSys, vehicle: c_int, shaft: c_int, ratio: c_double) -> c_int;
    fn omp_vehicle_has_converter(s: *mut OmpSys, vehicle: c_int) -> c_int;
    fn omp_vehicle_wheel_info(s: *mut OmpSys, vehicle: c_int, out: *mut c_double, max_wheels: c_int) -> c_int;
    fn omp_vehicle_parts(s: *mut OmpSys, vehicle: c_int, out: *mut c_double, max: c_int) -> c_int;
    fn omp_fe_shell_laminate_add(
        s: *mut OmpSys,
        mesh: c_int,
        code: c_int,
        xyz: D,
        nnodes: c_int,
        dirs: D,
        boundary: *const c_int,
        conn: *const c_int,
        nelem: c_int,
        npe: c_int,
        plies: D,
        nplies: c_int,
        stride: c_int,
        z_ref_mode: c_int,
        z_ref_val: c_double,
        first_node: *mut c_int,
        part_id: *mut c_int,
    ) -> c_int;
    fn omp_fe_shell_num_layers(s: *mut OmpSys, part: c_int) -> c_int;
    fn omp_fe_shell_plasticity_eval(
        kind: c_int,
        e: c_double,
        nu: c_double,
        sigma_y: c_double,
        h: c_double,
        thickness: c_double,
        theta_deg: c_double,
        strain: D,
        out_stress: *mut c_double,
        out_eq_pstrain: *mut c_double,
    ) -> c_int;
    fn omp_set_explicit_integrator(
        s: *mut OmpSys,
        ty: c_int,
        diagonal_lumping: c_int,
        ck: c_double,
        cr: c_double,
    ) -> c_int;

    fn omp_tdpf_available() -> c_int;
    fn omp_tdpf_create(s: *mut OmpSys, h5: *const c_char, step_size: c_double) -> c_int;
    fn omp_tdpf_add_body(s: *mut OmpSys, body_id: c_int, name: *const c_char, ref_pt: D) -> c_int;
    fn omp_tdpf_set_waves(
        s: *mut OmpSys,
        wave_type: c_int,
        amp_or_hs: c_double,
        period_or_tp: c_double,
        dir_deg: c_double,
        gamma: c_double,
        depth: c_double,
        ramp_s: c_double,
        n_omega: c_int,
        seed: c_int,
    ) -> c_int;
    fn omp_tdpf_set_radiation(s: *mut OmpSys, method: c_int, trunc_s: c_double) -> c_int;
    fn omp_tdpf_initialize(s: *mut OmpSys) -> c_int;
    fn omp_tdpf_step(s: *mut OmpSys, dt: c_double) -> c_int;
    fn omp_tdpf_body_force(s: *mut OmpSys, idx: c_int, out: *mut c_double) -> c_int;
    fn omp_tdpf_wave_elevation(s: *mut OmpSys, x: c_double, y: c_double) -> c_double;
    fn omp_tdpf_wave_velocity(s: *mut OmpSys, x: c_double, y: c_double, z: c_double, out: *mut c_double) -> c_int;

    fn omp_sensor_available() -> c_int;
    fn omp_contact_wrench(s: *mut OmpSys, body: c_int, counterpart_body: c_int, out: *mut c_double) -> c_int;
    fn omp_contact_wrenches_batch(
        s: *mut OmpSys,
        count: c_int,
        bodies: *const c_int,
        counterpart_bodies: *const c_int,
        out_9n: *mut c_double,
    ) -> c_int;
    fn omp_sensor_manager_init(s: *mut OmpSys, max_engines: c_int, verbose: c_int) -> c_int;
    fn omp_sensor_add_point_light(s: *mut OmpSys, pos: D, color: D, max_range: c_double) -> c_int;
    fn omp_sensor_add_camera(
        s: *mut OmpSys,
        body_id: c_int,
        rate: f32,
        pos: D,
        quat: D,
        w: c_int,
        h: c_int,
        hfov_rad: f32,
        depth_mode: c_int,
    ) -> c_int;
    fn omp_visual_set_hapke(
        s: *mut OmpSys,
        body_id: c_int,
        w: f32,
        b: f32,
        c: f32,
        b_s0: f32,
        h_s: f32,
        phi: f32,
        theta_p_deg: f32,
    ) -> c_int;
    fn omp_sensor_add_phys_camera(
        s: *mut OmpSys,
        body_id: c_int,
        rate: f32,
        pos: D,
        quat: D,
        w: c_int,
        h: c_int,
        supersample: c_int,
        gamma: f32,
    ) -> c_int;
    fn omp_set_blas_single_threaded(single: c_int);
    fn omp_sensor_add_lidar(
        s: *mut OmpSys,
        body_id: c_int,
        rate: f32,
        pos: D,
        quat: D,
        h_samples: c_int,
        v_channels: c_int,
        hfov_rad: f32,
        max_vert_rad: f32,
        min_vert_rad: f32,
        max_dist: f32,
    ) -> c_int;
    fn omp_sensor_add_radar(
        s: *mut OmpSys,
        body_id: c_int,
        rate: f32,
        pos: D,
        quat: D,
        h_samples: c_int,
        v_samples: c_int,
        hfov_rad: f32,
        vfov_rad: f32,
        max_dist: f32,
    ) -> c_int;
    fn omp_sensor_add_imu(
        s: *mut OmpSys,
        kind: c_int,
        body_id: c_int,
        rate: f32,
        pos: D,
        quat: D,
        noise: D,
        gps_ref: D,
    ) -> c_int;
    fn omp_sensor_add_gps(s: *mut OmpSys, body_id: c_int, rate: f32, pos: D, quat: D, gps_ref: D, noise: D) -> c_int;
    fn omp_sensor_update(s: *mut OmpSys) -> c_int;
    fn omp_sensor_get_camera_summary(s: *mut OmpSys, sid: c_int, out: *mut c_double) -> c_int;
    fn omp_sensor_get_camera_rgba(
        s: *mut OmpSys,
        sid: c_int,
        rgba_out: *mut u8,
        max_bytes: c_int,
        width: *mut c_int,
        height: *mut c_int,
        timestamp: *mut c_double,
    ) -> c_int;
    fn omp_sensor_get_camera_depth(
        s: *mut OmpSys,
        sid: c_int,
        depth_out: *mut f32,
        max_pixels: c_int,
        width: *mut c_int,
        height: *mut c_int,
        timestamp: *mut c_double,
    ) -> c_int;
    fn omp_sensor_get_lidar(s: *mut OmpSys, sid: c_int, out: *mut f32, max_pts: c_int, ts: *mut c_double) -> c_int;
    fn omp_sensor_get_lidar_ts(s: *mut OmpSys, sid: c_int, ts: *mut c_double) -> c_int;
    fn omp_sensor_get_radar(s: *mut OmpSys, sid: c_int, out: *mut f32, max_targets: c_int, ts: *mut c_double) -> c_int;
    fn omp_sensor_get_imu(s: *mut OmpSys, sid: c_int, out: *mut c_double) -> c_int;
    fn omp_sensor_get_gps(s: *mut OmpSys, sid: c_int, out: *mut c_double) -> c_int;
}

/// Chrono version shown in the app and the CLI: the branch of the Chrono source the library is built from (`develop`,
/// set by `build.rs`), or the library's own version when that is unknown.
pub fn chrono_version() -> String {
    match option_env!("OMP_CHRONO_REF") {
        Some(r) if !r.is_empty() => r.to_string(),
        _ => chrono_library_version(),
    }
}

/// Version number of the linked Chrono library (`CHRONO_VERSION` of its headers).
pub fn chrono_library_version() -> String {
    // SAFETY: `omp_chrono_version()` returns a static NUL-terminated C string from the bridge.
    unsafe { CStr::from_ptr(omp_chrono_version()).to_string_lossy().into_owned() }
}

/// Expected C++ bridge ABI version (`OMP_BRIDGE_ABI_VERSION` in `omp/bridge/omp_chrono.h`).
/// Increment alongside `OMP_BRIDGE_ABI_VERSION` on any breaking change to bridge signatures or structs.
pub const EXPECTED_BRIDGE_ABI_VERSION: i32 = 1;

/// Verifies that the linked C++ bridge matches [`EXPECTED_BRIDGE_ABI_VERSION`].
pub fn check_bridge_abi() -> Result<(), String> {
    // SAFETY: `omp_bridge_abi_version()` is a pure stateless C getter returning an integer constant.
    let got = unsafe { omp_bridge_abi_version() } as i32;
    if got != EXPECTED_BRIDGE_ABI_VERSION {
        return Err(format!(
            "bridge built for ABI {got}, application expects {EXPECTED_BRIDGE_ABI_VERSION}: \
             rebuild the bridge (cmake --build \"$(scripts/bridge_dir.sh)\" --config Release)"
        ));
    }
    Ok(())
}

/// Chrono data directory (vehicle JSON files, meshes etc.). Order: `OMP_CHRONO_DATA`, a `data/`
/// folder next to the executable (portable packages; for the macOS app bundle the `data/` next to the
/// `.app`, also `../Resources/data` and `../share/omp/data`), then the directory compiled into the build.
pub fn data_dir() -> String {
    if let Ok(d) = std::env::var("OMP_CHRONO_DATA") {
        return d;
    }
    for dir in crate::platform::roots() {
        for rel in ["data", "../Resources/data", "../share/omp/data"] {
            let c = dir.join(rel);
            if c.join("vehicle").is_dir() {
                return c.to_string_lossy().into_owned();
            }
        }
    }
    env!("OMP_CHRONO_DATA").to_string()
}

/// Reference to a frame for joints and motors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameRef {
    Ground,
    Body(i32),
    Node(i32),
}

impl FrameRef {
    fn raw(self) -> (c_int, c_int) {
        match self {
            FrameRef::Ground => (-1, -1),
            FrameRef::Body(i) => (0, i),
            FrameRef::Node(i) => (1, i),
        }
    }
    /// Body id usable by body-only Chrono items (-1 = ground).
    pub fn body_id(self) -> Option<i32> {
        match self {
            FrameRef::Ground => Some(-1),
            FrameRef::Body(i) => Some(i),
            FrameRef::Node(_) => None,
        }
    }
}

/// Rigid body creation data for [`Sim::body_add`].
#[derive(Clone, Debug)]
pub struct BodySpec {
    /// 0 box, 1 sphere, 2 cylinder, 3 ellipsoid, 4 convex hull, 5 OBJ mesh, 6 point mass, 7 capsule, 8 cone
    pub shape: i32,
    /// Shape-dependent dimensions. For shape 5 (OBJ mesh): `dims[0]` = uniform scale,
    /// `dims[1]` = optional collision swept sphere radius [m] (`0` = default 2 mm, `> 0` = explicit, `< 0` = exact 0.0).
    pub dims: [f64; 3],
    pub pts: Vec<f64>,
    pub path: String,
    /// 0 density, 1 mass (scaled inertia), 2 mass and inertia, 3 mass, inertia and center of mass
    pub mass_mode: i32,
    pub density: f64,
    pub mass: f64,
    pub inertia: [f64; 6],
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub vel: [f64; 3],
    pub angvel: [f64; 3],
    pub fixed: bool,
    pub collide: bool,
    pub friction: f64,
    pub restitution: f64,
    pub young: f64,
    /// rolling friction coefficient [m] of the contact material (resistance torque = coefficient · normal force, 0 = off)
    pub rolling_friction: f64,
    /// spinning friction coefficient [m] (resistance torque about the contact normal, 0 = off)
    pub spinning_friction: f64,
}

impl Default for BodySpec {
    fn default() -> Self {
        BodySpec {
            shape: 0,
            dims: [0.1; 3],
            pts: vec![],
            path: String::new(),
            mass_mode: 0,
            density: 1000.0,
            mass: 1.0,
            inertia: [1e-3, 1e-3, 1e-3, 0.0, 0.0, 0.0],
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [0.0; 3],
            angvel: [0.0; 3],
            fixed: false,
            collide: false,
            friction: 0.4,
            restitution: 0.5,
            young: 2e7,
            rolling_friction: 0.0,
            spinning_friction: 0.0,
        }
    }
}

/// Specification for a standalone rigid heightfield body (`omp_body_add_heightfield`).
#[derive(Clone, Debug)]
pub struct HeightfieldSpec {
    pub nx: usize,
    pub ny: usize,
    pub lx: f64,
    pub ly: f64,
    /// Row-major elevations `heights[iy * nx + ix]` [m] over `[-lx/2, lx/2] x [-ly/2, ly/2]`.
    pub heights: Vec<f64>,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub fixed: bool,
    pub mass: f64,
    /// Sphere-swept mesh collision thickness [m] (`< 0` defaults to 0.002 m).
    pub swept_radius: f64,
    pub friction: f64,
    pub restitution: f64,
    pub young: f64,
    pub rolling_friction: f64,
    pub spinning_friction: f64,
}

impl Default for HeightfieldSpec {
    fn default() -> Self {
        Self {
            nx: 2,
            ny: 2,
            lx: 10.0,
            ly: 10.0,
            heights: vec![0.0; 4],
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            fixed: true,
            mass: 100.0,
            swept_radius: 0.002,
            friction: 0.6,
            restitution: 0.2,
            young: 2e7,
            rolling_friction: 0.0,
            spinning_friction: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct InertFn {
    val: f64,
    deriv: f64,
    base: Option<usize>,
    override_on: bool,
}

/// Cumulative Chrono internal timer totals [s] and step / factorization counts across a run.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChronoDetailTimers {
    pub step: f64,
    pub advance: f64,
    pub setup: f64,
    pub update: f64,
    pub collision: f64,
    pub collision_broad: f64,
    pub collision_narrow: f64,
    pub jacobian: f64,
    pub ls_setup: f64,
    pub ls_solve: f64,
    pub total_steps: u64,
    pub factorizations: u64,
}

/// Per-domain cumulative wall-time accumulators [s] recorded across a co-simulated run.
#[derive(Clone, Copy, Debug, Default)]
pub struct DomainTimers {
    pub control: f64,
    pub circuit: f64,
    pub magnetics: f64,
    pub gas: f64,
    pub cfd: f64,
    pub sph: f64,
    pub mpm: f64,
    pub refrig: f64,
    pub hydraulics: f64,
    pub thermal: f64,
    pub rom: f64,
    pub vbd: f64,
    pub chrono: f64,
    pub output: f64,
}

/// Single-pass elemental stress tensor, invariants, shell section resultants, and peak location
/// returned by [`Sim::fe_part_stress_all`].
#[derive(Clone, Debug, Default)]
pub struct FeStressAll {
    /// Per-element Voigt stress tensors `[sxx, syy, szz, sxy, syz, sxz]` [Pa] at the critical point (when requested).
    pub tensors: Vec<[f64; 6]>,
    /// Per-element von Mises equivalent stress [Pa].
    pub vm: Vec<f64>,
    /// Per-element maximum principal stress `s1` [Pa].
    pub s1: Vec<f64>,
    /// Per-element minimum principal stress `s3` [Pa].
    pub s3: Vec<f64>,
    /// Per-element Tresca stress intensity `s1 - s3` [Pa].
    pub tresca: Vec<f64>,
    /// Per-element mean hydrostatic stress `(sxx + syy + szz) / 3` [Pa].
    pub hydro: Vec<f64>,
    /// Per-element shell section resultants `[Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qx, Qy]` (when requested).
    pub shell_res: Vec<[f64; 8]>,
    /// Peak von Mises stress [Pa] across the part.
    pub max_vm: f64,
    /// Global position `[x, y, z]` [m] of the peak von Mises element/station.
    pub max_pos: [f64; 3],
    /// 0-based element index of peak von Mises (`-1` if none).
    pub max_elem: i32,
}

/// Modal mass summary, signed 6-DOF participation factors, and per-FE-part modal strain energy
/// fractions returned by [`Sim::modal_mass_summary`].
#[derive(Clone, Debug, Default)]
pub struct ModalMassSummary {
    /// Total free translating mass along x, y, z [kg].
    pub total_mass: [f64; 3],
    /// Total free rotational inertia about the system COM along x, y, z [kg·m²].
    pub total_inertia: [f64; 3],
    /// Signed 6-DOF participation factors `[Tx, Ty, Tz, Rx, Ry, Rz]` per mode.
    /// Squaring each component gives the corresponding effective modal mass [kg] or inertia [kg·m²].
    pub signed_pf: Vec<[f64; 6]>,
    /// Per-mode, per-FE-part modal strain energy fractions `U_{k,p} / U_k` in `[0, 1]`.
    pub part_strain_energy: Vec<Vec<f64>>,
}

/// A Chrono `ChSystemSMC` with everything created through the bridge.
pub struct Sim {
    p: *mut OmpSys,
    /// Newton solves accepted without convergence so far (implicit integrators), as reported by the last step
    terminated: i32,
    /// Keeps an `Arc<AtomicBool>` cancel flag alive while `OmpSys::cancel` holds its raw pointer.
    cancel_arc: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Pure-0D Chrono clock bypass: when the study has zero real mechanical DOFs (only pure 0D
    /// circuit/hyd/thermal/gas/refrig/control), advance time in pure Rust without `omp_step`.
    pure_clock: bool,
    pure_clock_t: f64,
    pure_clock_saved_t: f64,
    /// Pure-Rust function storage used when `self.is_inert()` (e.g. control / PLC channels).
    inert_fns: Vec<InertFn>,
    /// Optional Newmark (gamma, beta) override applied whenever the Newmark integrator is selected.
    newmark_params: Option<(f64, f64)>,
    /// Whole-step wall time [s], simulated dt [s], and whole-step RTF (`wall / dt`) of the last `Built::step_inner`.
    last_whole_step_wall: f64,
    last_whole_step_dt: f64,
    last_whole_step_rtf: f64,
    /// Chrono step wall time [s] accumulated during the current macro step (handles substeps and skips).
    macro_chrono_wall: f64,
    /// Cumulative Chrono internal timers and factorization counts across `Sim::step` / `Sim::tdpf_step`.
    chrono_timers: ChronoDetailTimers,
    /// Per-domain cumulative wall times [s] for the active run.
    domain_timers: DomainTimers,
    /// Shared diagnostic buffer exposed via `Probe::Vt` (`[0]`: Chrono mechanics-only RTF).
    diag_buf: std::sync::Arc<std::sync::Mutex<Vec<f64>>>,
}

// SAFETY: The opaque `OmpSys*` bridge handle is uniquely owned by `Sim` and never aliased across threads.
unsafe impl Send for Sim {}

pub type R<T> = Result<T, String>;

impl Drop for Sim {
    fn drop(&mut self) {
        if !self.p.is_null() {
            // SAFETY: `self.p` is a valid non-null `OmpSys*` owned exclusively by `self` and destroyed once here.
            unsafe {
                omp_set_cancel(self.p, std::ptr::null());
                omp_destroy(self.p);
            }
        }
        self.cancel_arc = None;
    }
}

fn cs(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_default()
}

impl Sim {
    /// Inert placeholder `Sim` with no backing Chrono C++ system (`p == null`).
    ///
    /// Used when a model has no Chrono mechanical/FE/vehicle components so pure non-mechanical
    /// runs never invoke `omp_create_ex` or trigger delay-loading of Chrono shared libraries.
    /// Every method short-circuits safely in pure Rust (`pure_clock = true`) without calling
    /// any `extern "C"` Chrono bridge symbol.
    pub fn inert() -> Self {
        Sim {
            p: std::ptr::null_mut(),
            terminated: 0,
            cancel_arc: None,
            pure_clock: true,
            pure_clock_t: 0.0,
            pure_clock_saved_t: 0.0,
            inert_fns: Vec::new(),
            newmark_params: None,
            last_whole_step_wall: 0.0,
            last_whole_step_dt: 0.0,
            last_whole_step_rtf: 0.0,
            macro_chrono_wall: 0.0,
            chrono_timers: ChronoDetailTimers::default(),
            domain_timers: DomainTimers::default(),
            diag_buf: std::sync::Arc::new(std::sync::Mutex::new(vec![0.0; 1])),
        }
    }

    /// True when this `Sim` has no backing Chrono C++ system (created via [`Sim::inert`]).
    #[inline]
    pub fn is_inert(&self) -> bool {
        self.p.is_null()
    }

    /// New Chrono system: smooth (SMC, penalty) or non-smooth (NSC, complementarity) contact.
    pub fn new(nsc: bool) -> R<Sim> {
        Sim::new_ex(nsc, false, crate::exec::thread_budget())
    }

    /// New Chrono system; `multicore`: ChSystemMulticoreSMC / NSC (Chrono::Multicore, when built
    /// with it); `threads`: OpenMP threads of the system (`0` = [`crate::exec::thread_budget()`]).
    pub fn new_ex(nsc: bool, multicore: bool, threads: usize) -> R<Sim> {
        check_bridge_abi()?;
        ensure_exec_blas_hook();
        let eff_threads = if threads > 0 { threads } else { crate::exec::thread_budget() };
        // SAFETY: `omp_create_ex` allocates a new `OmpSys` or returns null on failure (checked below).
        let p = unsafe { omp_create_ex(nsc as c_int, multicore as c_int, eff_threads as c_int) };
        if p.is_null() {
            return Err("could not create the Chrono system".into());
        }
        static INIT_DATA_PATH: std::sync::Once = std::sync::Once::new();
        INIT_DATA_PATH.call_once(|| {
            let d = cs(&data_dir());
            // SAFETY: `d` is a valid NUL-terminated C string; `omp_set_data_path` copies it under `Once`.
            unsafe { omp_set_data_path(d.as_ptr()) };
        });
        Ok(Sim {
            p,
            terminated: 0,
            cancel_arc: None,
            pure_clock: false,
            pure_clock_t: 0.0,
            pure_clock_saved_t: 0.0,
            inert_fns: Vec::new(),
            newmark_params: None,
            last_whole_step_wall: 0.0,
            last_whole_step_dt: 0.0,
            last_whole_step_rtf: 0.0,
            macro_chrono_wall: 0.0,
            chrono_timers: ChronoDetailTimers::default(),
            domain_timers: DomainTimers::default(),
            diag_buf: std::sync::Arc::new(std::sync::Mutex::new(vec![0.0; 1])),
        })
    }

    /// Enables or disables pure-0D Rust clock bypass (skips Chrono `DoStepDynamics` when the study
    /// has zero real mechanical DOFs).
    pub fn set_pure_clock(&mut self, enable: bool) {
        self.pure_clock = enable || self.is_inert();
        self.pure_clock_t = 0.0;
        self.pure_clock_saved_t = 0.0;
    }

    /// True when the study advances time with the pure-Rust clock instead of stepping Chrono.
    pub fn is_pure_clock(&self) -> bool {
        self.pure_clock
    }

    /// Sets a cancel flag polled by long solves (e.g. frequency response), keeping the `Arc` alive
    /// inside this `Sim` until replaced or cleared via [`Sim::clear_cancel`].
    pub fn set_cancel_arc(&mut self, flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
        if !self.is_inert() {
            let p = flag.as_ref().map(|f| f.as_ptr() as *const u8).unwrap_or(std::ptr::null());
            // SAFETY: `self.p` is valid and `self.cancel_arc` keeps the `Arc` alive until replaced or dropped.
            unsafe { omp_set_cancel(self.p, p) };
        }
        self.cancel_arc = flag;
    }

    /// Sets a borrowed cancel flag polled by long solves without transferring ownership to `Sim`.
    ///
    /// # Safety
    /// The caller must guarantee that `flag` outlives its use on this `Sim`, or call
    /// [`Sim::clear_cancel`] before dropping `flag`.
    pub unsafe fn set_cancel_raw(&mut self, flag: Option<&std::sync::atomic::AtomicBool>) {
        if self.is_inert() {
            self.cancel_arc = None;
            return;
        }
        unsafe { omp_set_cancel(self.p, std::ptr::null()) };
        self.cancel_arc = None;
        if let Some(f) = flag {
            unsafe { omp_set_cancel(self.p, f.as_ptr() as *const u8) };
        }
    }

    /// Clears any installed cancel flag (owned or raw) and detaches its pointer from Chrono.
    pub fn clear_cancel(&mut self) {
        if !self.is_inert() {
            unsafe { omp_set_cancel(self.p, std::ptr::null()) };
        }
        self.cancel_arc = None;
    }

    /// Steady-state frequency response at `freqs` (Hz) with structural loss factor `eta`;
    /// returns the number of DOF. Loads must be A·sin(2πt + φ) (see `P::func`).
    pub fn freq_response(&mut self, freqs: &[f64], eta: f64) -> R<usize> {
        if freqs.is_empty() {
            return Err("frequency response: no frequencies given".into());
        }
        if self.is_inert() {
            return Ok(0);
        }
        let r = unsafe { omp_freq_response(self.p, freqs.as_ptr(), freqs.len() as c_int, eta) };
        self.check(r).map(|n| n as usize)
    }

    /// First half of [`Sim::freq_response`]: linearizes the system and allocates the responses at
    /// `freqs`; returns the number of DOF. [`Sim::freq_solve`] then fills them in chunks.
    pub fn freq_prepare(&mut self, freqs: &[f64], eta: f64) -> R<usize> {
        if freqs.is_empty() {
            return Err("frequency response: no frequencies given".into());
        }
        if self.is_inert() {
            return Ok(0);
        }
        let r = unsafe { omp_freq_prepare(self.p, freqs.as_ptr(), freqs.len() as c_int, eta) };
        self.check(r).map(|n| n as usize)
    }

    /// Solves the frequency indices `k0..k1` of a prepared response (those can be shown right away).
    pub fn freq_solve(&mut self, k0: usize, k1: usize) -> R<()> {
        if self.is_inert() {
            return Ok(());
        }
        let r = unsafe { omp_freq_solve(self.p, k0 as c_int, k1 as c_int) };
        self.check(r).map(|_| ())
    }

    /// Shows the response at frequency index `k`: state x0 + scale·Re(X e^{iφ}).
    pub fn freq_show(&mut self, k: usize, phase: f64, scale: f64) -> R<()> {
        if self.is_inert() {
            return Ok(());
        }
        let r = unsafe { omp_freq_show(self.p, k as c_int, phase, scale) };
        self.check(r).map(|_| ())
    }

    /// Largest |X| of the response at frequency index `k`.
    pub fn freq_maxabs(&mut self, k: usize) -> f64 {
        if self.is_inert() {
            return 0.0;
        }
        unsafe { omp_freq_maxabs(self.p, k as c_int) }
    }

    /// True if this system is a Chrono::Multicore system.
    pub fn is_multicore(&self) -> bool {
        if self.is_inert() {
            return false;
        }
        unsafe { omp_is_multicore(self.p) != 0 }
    }

    /// Collision envelope of a Chrono::Multicore system.
    pub fn set_multicore_envelope(&mut self, envelope: f64) {
        if self.is_inert() {
            return;
        }
        unsafe { omp_set_multicore_envelope(self.p, envelope) }
    }

    fn err(&self) -> String {
        if self.is_inert() {
            return "inert Chrono system (no mechanical subsystem)".into();
        }
        unsafe { CStr::from_ptr(omp_last_error(self.p)).to_string_lossy().into_owned() }
    }

    fn check(&self, r: c_int) -> R<i32> {
        if r < 0 { Err(self.err()) } else { Ok(r) }
    }

    pub fn set_contact(&mut self, stiff: bool, model: i32) {
        if self.is_inert() {
            return;
        }
        unsafe { omp_set_contact(self.p, stiff as c_int, model) }
    }

    pub fn set_gravity(&mut self, g: [f64; 3]) {
        if self.is_inert() {
            return;
        }
        unsafe { omp_set_gravity(self.p, g.as_ptr()) }
    }

    /// Creates a ChFunction; see `omp_function` for the kinds.
    pub fn function(&mut self, kind: i32, p: &[f64]) -> R<i32> {
        if self.is_inert() {
            let id = self.inert_fns.len() as i32;
            let val = p.first().copied().unwrap_or(0.0);
            self.inert_fns.push(InertFn { val, deriv: 0.0, base: None, override_on: false });
            return Ok(id);
        }
        let r = unsafe { omp_function(self.p, kind, p.as_ptr(), p.len() as c_int) };
        self.check(r)
    }

    pub fn function_eval(&mut self, f: i32, t: f64) -> f64 {
        if self.is_inert() {
            if f < 0 {
                return 0.0;
            }
            return match self.inert_fns.get(f as usize) {
                Some(entry) if entry.override_on => entry.val,
                Some(entry) => match entry.base {
                    Some(b) => self.inert_fns.get(b).map_or(0.0, |e| e.val),
                    None => entry.val,
                },
                None => 0.0,
            };
        }
        unsafe { omp_function_eval(self.p, f, t) }
    }

    /// Time derivative of a function.
    pub fn function_der(&mut self, f: i32, t: f64) -> f64 {
        if self.is_inert() {
            if f < 0 {
                return 0.0;
            }
            return match self.inert_fns.get(f as usize) {
                Some(entry) if entry.override_on => entry.deriv,
                Some(entry) => match entry.base {
                    Some(b) => self.inert_fns.get(b).map_or(0.0, |e| e.deriv),
                    None => entry.deriv,
                },
                None => 0.0,
            };
        }
        unsafe { omp_function_der(self.p, f, t) }
    }

    /// Total volume of elements of a multiphysics part.
    pub fn mp_volume(&mut self, solid: i32, elems: &[i32]) -> f64 {
        if self.is_inert() {
            return 0.0;
        }
        unsafe { omp_mp_volume(self.p, solid, elems.as_ptr(), elems.len() as c_int) }
    }

    /// Output monitor on boundary nodes (see `omp_monitor_add`): kind 0 heat flow of fixed-temperature nodes of an
    /// mp part, 1 reaction force of its fixed nodes, 2 reaction force of fixed FEA nodes, 3 ground reaction torque of a shaft.
    pub fn monitor_add(&mut self, kind: i32, id: i32, nodes: &[i32]) -> R<i32> {
        if self.is_inert() {
            return Err("monitor_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_monitor_add(self.p, kind, id, nodes.as_ptr(), nodes.len() as c_int) };
        self.check(r)
    }

    /// Values of a monitor (1 or 3).
    pub fn monitor_get(&mut self, mon: i32) -> Vec<f64> {
        if self.is_inert() {
            return Vec::new();
        }
        let mut o = [0.0; 8];
        let n = unsafe { omp_monitor_get(self.p, mon, o.as_mut_ptr(), 8) };
        o[..n.clamp(0, 8) as usize].to_vec()
    }

    /// New value of a constant function created with kind 0 (read by loads at their next pre-step).
    pub fn function_set_const(&mut self, f: i32, v: f64) {
        if self.is_inert() {
            if f >= 0
                && let Some(entry) = self.inert_fns.get_mut(f as usize)
            {
                entry.val = v;
            }
            return;
        }
        unsafe { omp_function_set_const(self.p, f, v) }
    }

    /// Wraps an existing function (or constant 0 when `base_fn < 0`) in a live-overridable function.
    pub fn function_wrap_live(&mut self, base_fn: i32) -> R<i32> {
        if self.is_inert() {
            let id = self.inert_fns.len() as i32;
            let base = (base_fn >= 0).then_some(base_fn as usize);
            self.inert_fns.push(InertFn { val: 0.0, deriv: 0.0, base, override_on: false });
            return Ok(id);
        }
        let r = unsafe { omp_function_wrap_live(self.p, base_fn) };
        self.check(r)
    }

    /// Enables or disables the live override value and first derivative on a function created with [`Self::function_wrap_live`].
    pub fn function_set_override(&mut self, fn_id: i32, enable: bool, value: f64, deriv: f64) {
        if self.is_inert() {
            if fn_id >= 0
                && let Some(entry) = self.inert_fns.get_mut(fn_id as usize)
            {
                entry.override_on = enable;
                entry.val = value;
                entry.deriv = deriv;
            }
            return;
        }
        unsafe { omp_function_set_override(self.p, fn_id, enable as c_int, value, deriv) }
    }

    pub fn body_add(&mut self, b: &BodySpec) -> R<i32> {
        if self.is_inert() {
            return Err("body_add requires an active Chrono system".into());
        }
        let path = cs(&b.path);
        let r = unsafe {
            omp_body_add(
                self.p,
                b.shape,
                b.dims.as_ptr(),
                b.pts.as_ptr(),
                (b.pts.len() / 3) as c_int,
                path.as_ptr(),
                b.mass_mode,
                b.density,
                b.mass,
                b.inertia.as_ptr(),
                b.pos.as_ptr(),
                b.quat.as_ptr(),
                b.vel.as_ptr(),
                b.angvel.as_ptr(),
                b.fixed as c_int,
                b.collide as c_int,
                b.friction,
                b.restitution,
                b.young,
                b.rolling_friction,
                b.spinning_friction,
            )
        };
        self.check(r)
    }

    /// Adds a standalone rigid heightfield terrain body (`ChBody` + connected triangle mesh).
    pub fn body_add_heightfield(&mut self, h: &HeightfieldSpec) -> R<i32> {
        if self.is_inert() {
            return Err("body_add_heightfield requires an active Chrono system".into());
        }
        if h.nx < 2 || h.ny < 2 {
            return Err("heightfield requires nx >= 2 and ny >= 2".into());
        }
        if h.heights.len() != h.nx * h.ny {
            return Err(format!(
                "heightfield expects {} heights ({}x{}), got {}",
                h.nx * h.ny,
                h.nx,
                h.ny,
                h.heights.len()
            ));
        }
        let r = unsafe {
            omp_body_add_heightfield(
                self.p,
                h.nx as c_int,
                h.ny as c_int,
                h.lx,
                h.ly,
                h.heights.as_ptr(),
                h.pos.as_ptr(),
                h.quat.as_ptr(),
                h.fixed as c_int,
                h.mass,
                h.swept_radius,
                h.friction,
                h.restitution,
                h.young,
                h.rolling_friction,
                h.spinning_friction,
            )
        };
        self.check(r)
    }

    /// Per-system collision envelope and safe margin for collision models created afterwards on this `Sim`.
    /// Values `<= 0` keep the contact-method defaults (SMC: envelope 0, NSC: 0.03 m; margin 0.01 m)
    /// and enable automatic size-relative margin/envelope scaling. Thread-safe across concurrent `Sim` instances.
    pub fn set_collision_envelope(&mut self, envelope: f64, margin: f64) {
        if self.is_inert() {
            return;
        }
        unsafe { omp_sys_set_collision_envelope(self.p, envelope, margin) }
    }

    /// Per-system collision envelope and safe margin now in force on this `Sim`: `(envelope, margin)`.
    pub fn collision_envelope(&self) -> (f64, f64) {
        if self.is_inert() {
            return (0.0, 0.0);
        }
        let mut o = [0.0f64; 2];
        unsafe { omp_sys_get_collision_envelope(self.p, o.as_mut_ptr()) };
        (o[0], o[1])
    }

    /// Collision model of a body as applied: [envelope, safe margin, number of collision shapes, 1 if enabled].
    pub fn body_collision(&mut self, body: i32) -> [f64; 4] {
        if self.is_inert() {
            return [0.0; 4];
        }
        let mut o = [0.0; 4];
        unsafe { omp_body_collision(self.p, body, o.as_mut_ptr()) };
        o
    }

    /// Slender boxes collide as compounds of segments too (set when curved shapes can touch them; before the bodies).
    pub fn set_collision_split(&mut self, boxes: bool) {
        if self.is_inert() {
            return;
        }
        unsafe { omp_set_collision_split(self.p, boxes as c_int) }
    }

    /// pos[3], quat[4], vel[3], angvel[3], acc[3]
    pub fn body_get(&mut self, body: i32) -> [f64; 16] {
        let mut o = [0.0; 16];
        if self.is_inert() {
            o[3] = 1.0;
            return o;
        }
        unsafe { omp_body_get(self.p, body, o.as_mut_ptr()) };
        o
    }

    /// Batched rigid-body state readout into `out` (`pos[3], quat[4], vel[3], angvel[3], acc[3]` per body).
    /// Requires `out.len() >= ids.len()`.
    pub fn bodies_get_batch(&self, ids: &[i32], out: &mut [[f64; 16]]) -> R<()> {
        if out.len() < ids.len() {
            return Err(format!("bodies_get_batch: output slice too short ({} < {})", out.len(), ids.len()));
        }
        if ids.is_empty() {
            return Ok(());
        }
        if self.is_inert() {
            for row in out.iter_mut().take(ids.len()) {
                *row = [0.0; 16];
                row[3] = 1.0;
            }
            return Ok(());
        }
        let r = unsafe {
            omp_bodies_get_batch(self.p, ids.as_ptr(), ids.len() as c_int, out.as_mut_ptr() as *mut c_double)
        };
        self.check(r).map(|_| ())
    }

    /// Lightweight O(1) active contact count of the system.
    pub fn num_contacts(&self) -> usize {
        if self.is_inert() {
            return 0;
        }
        unsafe { omp_num_contacts(self.p).max(0) as usize }
    }

    /// Initial velocity of `count` FE nodes starting at global node `first`.
    pub fn nodes_set_vel(&mut self, first: i32, count: i32, vel: [f64; 3]) -> R<i32> {
        if self.is_inert() {
            return Err("nodes_set_vel requires an active Chrono system".into());
        }
        let r = unsafe { omp_nodes_set_vel(self.p, first, count, vel.as_ptr()) };
        self.check(r)
    }

    /// Places the center of mass of a mesh body (ChBodyAuxRef) at `com` in the reference frame,
    /// keeping the reference frame in place (ChBodyAuxRef::SetFrameCOMToRef).
    pub fn body_set_com(&mut self, body: i32, com: [f64; 3]) -> R<i32> {
        if self.is_inert() {
            return Err("body_set_com requires an active Chrono system".into());
        }
        let r = unsafe { omp_body_set_com(self.p, body, com.as_ptr()) };
        self.check(r)
    }

    /// Peak combined von Mises stress [Pa] (axial + biaxial bending + torsion) over any beam part
    /// (Euler, IGA, Timoshenko, Timoshenko FPM, ANCF 3243/3333); NaN for non-beam parts.
    pub fn beam_stress(&mut self, part: i32, c: f64, area: f64, inertia: f64) -> f64 {
        if self.is_inert() {
            return f64::NAN;
        }
        unsafe { omp_beam_stress(self.p, part, c, area, inertia) }
    }

    /// Like [`Sim::beam_stress`], also returning the global coordinates `[x, y, z]` [m] of the peak station.
    pub fn beam_stress_loc(&mut self, part: i32, c: f64, area: f64, inertia: f64) -> (f64, [f64; 3]) {
        if self.is_inert() {
            return (f64::NAN, [0.0; 3]);
        }
        let mut loc = [0.0; 3];
        let vm = unsafe { omp_beam_stress_loc(self.p, part, c, area, inertia, loc.as_mut_ptr()) };
        (vm, loc)
    }

    /// angacc[3], contact force[3], contact torque[3], kinetic energy, mass, potential energy
    pub fn body_get_ext(&mut self, body: i32) -> [f64; 12] {
        if self.is_inert() {
            return [0.0; 12];
        }
        let mut o = [0.0; 12];
        unsafe { omp_body_get_ext(self.p, body, o.as_mut_ptr()) };
        o
    }

    pub fn body_load(
        &mut self,
        body: i32,
        torque: bool,
        point: [f64; 3],
        dir: [f64; 3],
        local: bool,
        f: i32,
    ) -> R<i32> {
        self.body_load_ex(body, torque, point, dir, local as i32, f)
    }

    /// Applies a concentrated body force or torque with explicit coordinate mode:
    /// `0` = global direction & global point, `1` = body-fixed direction & body-fixed point,
    /// `2` = global direction & body-fixed application point (e.g. vertical buoyancy at a hull CB).
    pub fn body_load_ex(
        &mut self,
        body: i32,
        torque: bool,
        point: [f64; 3],
        dir: [f64; 3],
        local_mode: i32,
        f: i32,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("body_load requires an active Chrono system".into());
        }
        let r = unsafe {
            omp_body_load(self.p, body, torque as c_int, point.as_ptr(), dir.as_ptr(), local_mode as c_int, f)
        };
        self.check(r)
    }

    /// The strongest contact points (up to `cap`) as (point, force on the second object), absolute
    /// frame. Empty when there are no contacts.
    pub fn contacts(&mut self, cap: usize) -> Vec<[f32; 6]> {
        if self.is_inert() || cap == 0 {
            return Vec::new();
        }
        let mut o = vec![0.0f64; 6 * cap];
        let n = unsafe { omp_contacts(self.p, cap as c_int, o.as_mut_ptr()) };
        o.as_chunks::<6>()
            .0
            .iter()
            .take(n.max(0) as usize)
            .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32, c[4] as f32, c[5] as f32])
            .collect()
    }

    /// Net contact wrench `[fn, ft, fx, fy, fz, tx, ty, tz, n_contacts]` acting on `body`
    /// (filtered to `counterpart >= 0` when specified, or all counterparts if `-1`).
    pub fn contact_wrench(&self, body: i32, counterpart: i32) -> R<[f64; 9]> {
        if self.is_inert() {
            return Ok([0.0; 9]);
        }
        let mut o = [0.0; 9];
        let r = unsafe { omp_contact_wrench(self.p, body as c_int, counterpart as c_int, o.as_mut_ptr()) };
        self.check(r).map(|_| o)
    }

    /// Batched contact wrench query across `bodies.len()` sensors in a single Chrono contact pass.
    pub fn contact_wrenches_batch(&self, bodies: &[i32], counterparts: &[i32], out: &mut [[f64; 9]]) -> R<()> {
        debug_assert_eq!(bodies.len(), counterparts.len());
        debug_assert_eq!(bodies.len(), out.len());
        if bodies.is_empty() {
            return Ok(());
        }
        if self.is_inert() {
            for row in out.iter_mut() {
                *row = [0.0; 9];
            }
            return Ok(());
        }
        let r = unsafe {
            omp_contact_wrenches_batch(
                self.p,
                bodies.len() as c_int,
                bodies.as_ptr() as *const c_int,
                counterparts.as_ptr() as *const c_int,
                out.as_mut_ptr() as *mut c_double,
            )
        };
        self.check(r).map(|_| ())
    }

    /// kinetic energy of bodies, of shafts, gravitational potential energy, number of contacts
    pub fn energy(&mut self) -> [f64; 4] {
        if self.pure_clock || self.is_inert() {
            return [0.0; 4];
        }
        let mut o = [0.0; 4];
        unsafe { omp_energy(self.p, o.as_mut_ptr()) };
        o
    }

    /// Elastic energy stored in the spring-dampers (linear TSDA), rotational springs (RSDA), linear
    /// bushings and torsion springs.
    pub fn elastic_energy(&mut self) -> f64 {
        if self.is_inert() {
            return 0.0;
        }
        unsafe { omp_elastic_energy(self.p) }
    }

    /// Contact statistics: [contacts, deepest penetration, largest normal force, summed normal force,
    /// contacts of `body`]; `body` < 0 for none.
    pub fn contact_stats(&mut self, body: i32) -> [f64; 5] {
        if self.is_inert() {
            return [0.0; 5];
        }
        let mut o = [0.0; 5];
        unsafe { omp_contact_stats(self.p, body, o.as_mut_ptr()) };
        o
    }

    /// Tangential friction force statistics for a body (`body_id >= 0`) or the whole system (`body_id < 0`):
    /// returns `(tang_sum [N], tang_max [N], sliding_count)`.
    pub fn contact_friction_stats(&mut self, body_id: i32) -> (f64, f64, i32) {
        if self.is_inert() {
            return (0.0, 0.0, 0);
        }
        let mut tang_sum = 0.0;
        let mut tang_max = 0.0;
        let mut sliding = 0 as c_int;
        unsafe { omp_contact_friction_stats(self.p, body_id, &mut tang_sum, &mut tang_max, &mut sliding) };
        (tang_sum, tang_max, sliding as i32)
    }

    /// FE contact force and pressure statistics for an FE part (`part_id >= 0`) or multiphysics solid
    /// (`part_id < 0`, `solid = -part_id - 1`): returns `(normal_sum [N], tang_sum [N], max_pressure [Pa])`.
    pub fn fe_contact_stats(&mut self, part_id: i32) -> (f64, f64, f64) {
        if self.is_inert() {
            return (0.0, 0.0, 0.0);
        }
        let mut normal_sum = 0.0;
        let mut tang_sum = 0.0;
        let mut max_pressure = 0.0;
        unsafe { omp_fe_contact_stats(self.p, part_id, &mut normal_sum, &mut tang_sum, &mut max_pressure) };
        (normal_sum, tang_sum, max_pressure)
    }

    /// Raw Chrono diagnostics of the last Chrono step: [Newton iterations, iterative solver iterations,
    /// iterative solver error, Chrono step wall time [s], Chrono mechanics-only real-time factor].
    pub fn chrono_solver_stats(&mut self) -> [f64; 5] {
        if self.pure_clock || self.is_inert() {
            return [0.0; 5];
        }
        let mut o = [0.0; 5];
        // SAFETY: `self.p` is a live `OmpSys*` (checked non-null above) and `o` has room for 5 doubles.
        unsafe { omp_solver_stats(self.p, o.as_mut_ptr()) };
        o
    }

    /// Diagnostics of the last time step: [Newton iterations, iterative solver iterations, iterative solver
    /// error, whole-step wall time [s], whole-step real-time factor (wall time / simulated time)]. Entries that
    /// do not apply to the active integrator / solver are 0; when stepped directly without `Built::step_inner`,
    /// wall time and real-time factor fall back to Chrono's step timer.
    pub fn solver_stats(&mut self) -> [f64; 5] {
        let mut o = self.chrono_solver_stats();
        if self.last_whole_step_dt > 0.0 {
            o[3] = self.last_whole_step_wall;
            o[4] = self.last_whole_step_rtf;
        }
        o
    }

    /// Shared diagnostic buffer exposed via `Probe::Vt` (`[0]`: Chrono mechanics-only real-time factor).
    pub fn diag_buf(&self) -> std::sync::Arc<std::sync::Mutex<Vec<f64>>> {
        std::sync::Arc::clone(&self.diag_buf)
    }

    /// Marks the start of a whole co-simulation macro step (`Built::step_inner`).
    #[inline]
    pub fn begin_whole_step(&mut self) {
        self.macro_chrono_wall = 0.0;
    }

    /// Records the whole-step wall time [s] and simulated `dt` [s] of a completed `Built::step_inner`,
    /// updating whole-step RTF and Chrono mechanics-only RTF diagnostics.
    #[inline]
    pub fn end_whole_step(&mut self, wall_secs: f64, dt: f64) {
        let wall = wall_secs.max(0.0);
        self.last_whole_step_wall = wall;
        self.last_whole_step_dt = dt;
        self.last_whole_step_rtf = if dt > 0.0 && dt.is_finite() { wall / dt } else { 0.0 };
        let chrono_rtf = if dt > 0.0 && dt.is_finite() { self.macro_chrono_wall / dt } else { 0.0 };
        if let Ok(mut buf) = self.diag_buf.lock() {
            if buf.is_empty() {
                buf.push(chrono_rtf);
            } else {
                buf[0] = chrono_rtf;
            }
        }
    }

    /// Resets accumulated whole-step, per-domain, and Chrono internal timer totals (used on in-place reset).
    pub fn reset_step_timing(&mut self) {
        self.last_whole_step_wall = 0.0;
        self.last_whole_step_dt = 0.0;
        self.last_whole_step_rtf = 0.0;
        self.macro_chrono_wall = 0.0;
        self.chrono_timers = ChronoDetailTimers::default();
        self.domain_timers = DomainTimers::default();
        if let Ok(mut buf) = self.diag_buf.lock() {
            buf.fill(0.0);
        }
    }

    /// Cumulative Chrono internal timer totals [s] and step / factorization counts.
    #[inline]
    pub fn chrono_detail_timers(&self) -> ChronoDetailTimers {
        self.chrono_timers
    }

    /// Cumulative per-domain wall times [s] for the current run.
    #[inline]
    pub fn domain_timers(&self) -> DomainTimers {
        self.domain_timers
    }

    /// Mutable access to the cumulative per-domain wall-time accumulators [s].
    #[inline]
    pub fn domain_timers_mut(&mut self) -> &mut DomainTimers {
        &mut self.domain_timers
    }

    fn accumulate_chrono_step_timers(&mut self, h: f64) {
        if self.pure_clock || self.is_inert() {
            return;
        }
        let mut t = [0.0_f64; 10];
        let (mut steps, mut facts) = (0u64, 0u64);
        // SAFETY: `self.p` is a live `OmpSys*` (checked non-null above), `t` has 10 doubles, and `steps`/`facts` are valid out-pointers.
        unsafe { omp_solver_detail_timers(self.p, t.as_mut_ptr(), &mut steps, &mut facts) };
        let nonneg = |v: f64| if v.is_finite() && v > 0.0 { v } else { 0.0 };
        let step_s = nonneg(t[0]);
        self.macro_chrono_wall += step_s;
        self.chrono_timers.step += step_s;
        self.chrono_timers.advance += nonneg(t[1]);
        self.chrono_timers.setup += nonneg(t[2]);
        self.chrono_timers.update += nonneg(t[3]);
        self.chrono_timers.collision += nonneg(t[4]);
        self.chrono_timers.collision_broad += nonneg(t[5]);
        self.chrono_timers.collision_narrow += nonneg(t[6]);
        self.chrono_timers.jacobian += nonneg(t[7]);
        self.chrono_timers.ls_setup += nonneg(t[8]);
        self.chrono_timers.ls_solve += nonneg(t[9]);
        self.chrono_timers.total_steps = if steps > 0 { steps } else { self.chrono_timers.total_steps + 1 };
        self.chrono_timers.factorizations = facts;
        if self.last_whole_step_dt == 0.0 && h > 0.0 && h.is_finite()
            && let Ok(mut buf) = self.diag_buf.lock()
        {
            if buf.is_empty() {
                buf.push(step_s / h);
            } else {
                buf[0] = step_s / h;
            }
        }
    }

    /// Largest constraint violation (norm of the constraint residual) over all links.
    pub fn max_violation(&mut self) -> f64 {
        if self.pure_clock || self.is_inert() {
            return 0.0;
        }
        unsafe { omp_max_violation(self.p) }
    }

    pub fn conveyor_add(
        &mut self,
        pos: [f64; 3],
        quat: [f64; 4],
        lx: f64,
        ly: f64,
        lz: f64,
        speed: f64,
        friction: f64,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("conveyor_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_conveyor_add(self.p, pos.as_ptr(), quat.as_ptr(), lx, ly, lz, speed, friction) };
        self.check(r)
    }

    pub fn joint_add(
        &mut self,
        ty: i32,
        a: FrameRef,
        b: FrameRef,
        pos: [f64; 3],
        axis: [f64; 3],
        pos2: [f64; 3],
    ) -> R<i32> {
        self.joint_add_x(ty, a, b, pos, axis, pos2, &[])
    }

    pub fn joint_add_x(
        &mut self,
        ty: i32,
        a: FrameRef,
        b: FrameRef,
        pos: [f64; 3],
        axis: [f64; 3],
        pos2: [f64; 3],
        extra: &[f64],
    ) -> R<i32> {
        if self.is_inert() {
            return Err("joint_add_x requires an active Chrono system".into());
        }
        let (ka, ia) = a.raw();
        let (kb, ib) = b.raw();
        let r = unsafe {
            omp_joint_add(
                self.p,
                ty,
                ka,
                ia,
                kb,
                ib,
                pos.as_ptr(),
                axis.as_ptr(),
                pos2.as_ptr(),
                extra.as_ptr(),
                extra.len() as c_int,
            )
        };
        self.check(r)
    }

    pub fn tsda_add(
        &mut self,
        a: i32,
        b: i32,
        pa: [f64; 3],
        pb: [f64; 3],
        k: f64,
        c: f64,
        l0: f64,
        f: i32,
        fdefl: i32,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("tsda_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_tsda_add(self.p, a, b, pa.as_ptr(), pb.as_ptr(), k, c, l0, f, fdefl) };
        self.check(r)
    }

    pub fn rsda_add(
        &mut self,
        a: i32,
        b: i32,
        pos: [f64; 3],
        axis: [f64; 3],
        k: f64,
        c: f64,
        a0: f64,
        f: i32,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("rsda_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_rsda_add(self.p, a, b, pos.as_ptr(), axis.as_ptr(), k, c, a0, f) };
        self.check(r)
    }

    pub fn bushing_add(
        &mut self,
        ty: i32,
        a: i32,
        b: i32,
        pos: [f64; 3],
        axis: [f64; 3],
        k: [f64; 6],
        c: [f64; 6],
    ) -> R<i32> {
        if self.is_inert() {
            return Err("bushing_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_bushing_add(self.p, ty, a, b, pos.as_ptr(), axis.as_ptr(), k.as_ptr(), c.as_ptr()) };
        self.check(r)
    }

    /// Body-body load with a force law evaluated in Rust (bearings); the bridge owns the law from here on.
    pub fn bodybody_law_add(
        &mut self,
        a: i32,
        b: i32,
        pos: [f64; 3],
        axis: [f64; 3],
        law: Box<dyn crate::bearing::BodyLaw>,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("bodybody_law_add requires an active Chrono system".into());
        }
        let h = crate::bearing::law::into_handle(law);
        let r = unsafe {
            omp_bodybody_law_add(self.p, a, b, pos.as_ptr(), axis.as_ptr(), h.call, h.free, h.ctx, h.n_diag as c_int)
        };
        self.check(r)
    }

    /// Adds a 3D coupling between two rigid bodies (`omp_coupling3d_add`).
    ///
    /// For `ty = 0` (`ChLinkLockGear`):
    /// - `p.len() == 5`: `[ra, rb, epicyclic, alpha_deg, beta_deg]` (rigid, body origins).
    /// - `p.len() == 11`: `+ [pos_a[3], pos_b[3]]` (absolute shaft points; `NaN` in `p[5]` uses body origins).
    /// - `p.len() >= 15`: `+ [compliant (>0.5), k_mean [N/m], c_damp [N·s/m], backlash_m [m]]`.
    /// - `p.len() >= 29`: `+ [has_tvms (>0.5), z1, ak0..bk2 (6) [N/m], ae0..be2 (6) [rad]]`.
    /// `item_get` appends `[14] = contact force [N]` and `[15] = active teeth stiffness [N/m]`.
    pub fn coupling3d_add(&mut self, ty: i32, a: i32, b: i32, pos: [f64; 3], axis: [f64; 3], p: &[f64]) -> R<i32> {
        if self.is_inert() {
            return Err("coupling3d_add requires an active Chrono system".into());
        }
        let r =
            unsafe { omp_coupling3d_add(self.p, ty, a, b, pos.as_ptr(), axis.as_ptr(), p.as_ptr(), p.len() as c_int) };
        self.check(r)
    }

    pub fn motor_rot_add(
        &mut self,
        mode: i32,
        a: FrameRef,
        b: FrameRef,
        pos: [f64; 3],
        axis: [f64; 3],
        f: i32,
        guide: i32,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("motor_rot_add requires an active Chrono system".into());
        }
        let (ka, ia) = a.raw();
        let (kb, ib) = b.raw();
        let r = unsafe { omp_motor_rot_add(self.p, mode, ka, ia, kb, ib, pos.as_ptr(), axis.as_ptr(), f, guide) };
        self.check(r)
    }

    pub fn motor_lin_add(
        &mut self,
        mode: i32,
        a: FrameRef,
        b: FrameRef,
        pos: [f64; 3],
        axis: [f64; 3],
        f: i32,
        guide: i32,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("motor_lin_add requires an active Chrono system".into());
        }
        let (ka, ia) = a.raw();
        let (kb, ib) = b.raw();
        let r = unsafe { omp_motor_lin_add(self.p, mode, ka, ia, kb, ib, pos.as_ptr(), axis.as_ptr(), f, guide) };
        self.check(r)
    }

    /// p: pump and tank pressure, initial chamber lengths (2) and pressures (2), initial load, piston and rod diameters
    pub fn hydraulic_add(&mut self, a: i32, b: i32, pa: [f64; 3], pb: [f64; 3], f: i32, p: [f64; 9]) -> R<i32> {
        if self.is_inert() {
            return Err("hydraulic_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_hydraulic_add(self.p, a, b, pa.as_ptr(), pb.as_ptr(), f, p.as_ptr()) };
        self.check(r)
    }

    pub fn support_add(&mut self, f: FrameRef, mask: [f64; 6]) -> R<i32> {
        if self.is_inert() {
            return Err("support_add requires an active Chrono system".into());
        }
        let (k, i) = f.raw();
        let r = unsafe { omp_support_add(self.p, k, i, mask.as_ptr()) };
        self.check(r)
    }

    pub fn node_support_add(&mut self, node: i32, mask: [f64; 3]) -> R<i32> {
        if self.is_inert() {
            return Err("node_support_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_node_support_add(self.p, node, mask.as_ptr()) };
        self.check(r)
    }

    pub fn motion_add(&mut self, body: i32, fx: i32, fy: i32, fz: i32, axis: [f64; 3], fa: i32) -> R<i32> {
        if self.is_inert() {
            return Err("motion_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_motion_add(self.p, body, fx, fy, fz, axis.as_ptr(), fa) };
        self.check(r)
    }

    pub fn shaft_add(&mut self, inertia: f64, pos0: f64, speed0: f64, fixed: bool) -> R<i32> {
        if self.is_inert() {
            return Ok(0);
        }
        let r = unsafe { omp_shaft_add(self.p, inertia, pos0, speed0, fixed as c_int) };
        self.check(r)
    }

    /// angle, speed, acceleration
    pub fn shaft_get(&mut self, shaft: i32) -> [f64; 3] {
        if self.is_inert() {
            return [0.0; 3];
        }
        let mut o = [0.0; 3];
        unsafe { omp_shaft_get(self.p, shaft, o.as_mut_ptr()) };
        o
    }

    /// Adds a 1D shaft coupling (`omp_shaft_couple_add`).
    ///
    /// For `ty = 9` (`ChShaftsElasticGear`):
    /// - `p.len() == 5`: `[ra, rb, internal, k, c]`.
    /// - `p.len() == 6`: `[ra, rb, internal, k, c, backlash_m]`.
    /// - `p.len() == 19`: `[..., z1, k_mean, ak0..bk2 (6), ae0..be2 (6)]`.
    /// - `p.len() >= 20`: `[..., (same 19), backlash_m]`.
    /// `item_get` returns `[contact_force [N], torque_a [N·m], torque_b [N·m], teeth_stiffness [N/m]]`.
    pub fn shaft_couple_add(&mut self, ty: i32, s1: i32, s2: i32, s3: i32, p: &[f64], f1: i32, f2: i32) -> R<i32> {
        if self.is_inert() {
            return Ok(0);
        }
        let r = unsafe { omp_shaft_couple_add(self.p, ty, s1, s2, s3, p.as_ptr(), p.len() as c_int, f1, f2) };
        self.check(r)
    }

    /// Sets the torque of an externally driven shaft coupling (type 12 of `shaft_couple_add`).
    pub fn shaft_torque_set(&mut self, item: i32, torque: f64) {
        if self.is_inert() {
            return;
        }
        unsafe { omp_shaft_torque_set(self.p, item, torque) }
    }

    /// Sets the accumulated wear backlash deadband [m] (added onto any initial geometric backlash)
    /// on a type-9 `elastic_gear` or compliant type-0 `gear_3d` coupling (no-op for rigid gear items).
    pub fn shaft_gear_backlash_set(&mut self, item: i32, delta_m: f64) {
        if self.is_inert() {
            return;
        }
        // SAFETY: `!self.is_inert()` ensures `self.p` points to a live `OmpSys`; `omp_shaft_gear_backlash_set` checks `item` bounds.
        unsafe { omp_shaft_gear_backlash_set(self.p, item, delta_m) }
    }

    pub fn shaft_body_add(&mut self, ty: i32, shaft: i32, body: i32, dir: [f64; 3], pos: [f64; 3]) -> R<i32> {
        if self.is_inert() {
            return Err("shaft_body_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_shaft_body_add(self.p, ty, shaft, body, dir.as_ptr(), pos.as_ptr()) };
        self.check(r)
    }

    pub fn shaft_gearbox_add(
        &mut self,
        ty: i32,
        s1: i32,
        s2: i32,
        body: i32,
        ratio: f64,
        d1: [f64; 3],
        d2: [f64; 3],
    ) -> R<i32> {
        if self.is_inert() {
            return Err("shaft_gearbox_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_shaft_gearbox_add(self.p, ty, s1, s2, body, ratio, d1.as_ptr(), d2.as_ptr()) };
        self.check(r)
    }

    pub fn item_get(&mut self, item: i32) -> Vec<f64> {
        if self.is_inert() {
            return Vec::new();
        }
        let mut o = [0.0; 32];
        let n = unsafe { omp_item_get(self.p, item, o.as_mut_ptr(), 32) };
        o[..n.max(0) as usize].to_vec()
    }

    pub fn mesh_add(&mut self, gravity: bool) -> R<i32> {
        if self.is_inert() {
            return Err("mesh_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_mesh_add(self.p, gravity as c_int) };
        self.check(r)
    }

    pub fn mesh_add_modal(&mut self, gravity: bool, nmodes: i32, method: i32, alpha: f64, beta: f64) -> R<i32> {
        if self.is_inert() {
            return Err("mesh_add_modal requires an active Chrono system".into());
        }
        let r = unsafe { omp_mesh_add_modal(self.p, gravity as c_int, nmodes, method, alpha, beta) };
        self.check(r)
    }

    pub fn mesh_set_modal_options(&mut self, mesh: i32, static_correction: bool, modal_zeta: f64) -> R<()> {
        if self.is_inert() {
            return Err("mesh_set_modal_options requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a valid live `OmpSim*` checked above; scalar arguments are passed by value.
        let r = unsafe { omp_mesh_set_modal_options(self.p, mesh, static_correction as c_int, modal_zeta) };
        self.check(r).map(|_| ())
    }

    /// Returns (first node, node count).
    pub fn beam_add(
        &mut self,
        mesh: i32,
        nel: i32,
        a: [f64; 3],
        b: [f64; 3],
        ydir: [f64; 3],
        mat: [f64; 8],
    ) -> R<(i32, i32)> {
        if self.is_inert() {
            return Err("beam_add requires an active Chrono system".into());
        }
        let mut first = 0;
        let r =
            unsafe { omp_beam_add(self.p, mesh, nel, a.as_ptr(), b.as_ptr(), ydir.as_ptr(), mat.as_ptr(), &mut first) };
        self.check(r).map(|n| (first, n))
    }

    pub fn cable_add(&mut self, mesh: i32, nel: i32, a: [f64; 3], b: [f64; 3], mat: [f64; 4]) -> R<(i32, i32)> {
        if self.is_inert() {
            return Err("cable_add requires an active Chrono system".into());
        }
        let mut first = 0;
        let r = unsafe { omp_cable_add(self.p, mesh, nel, a.as_ptr(), b.as_ptr(), mat.as_ptr(), &mut first) };
        self.check(r).map(|n| (first, n))
    }

    pub fn plate_add(
        &mut self,
        mesh: i32,
        origin: [f64; 3],
        lx: f64,
        ly: f64,
        nx: i32,
        ny: i32,
        mat: [f64; 5],
    ) -> R<(i32, i32)> {
        if self.is_inert() {
            return Err("plate_add requires an active Chrono system".into());
        }
        let mut first = 0;
        let r = unsafe { omp_plate_add(self.p, mesh, origin.as_ptr(), lx, ly, nx, ny, mat.as_ptr(), &mut first) };
        self.check(r).map(|n| (first, n))
    }

    /// General finite element part. Returns (first node, node count, part id).
    pub fn fe_part_add(
        &mut self,
        mesh: i32,
        code: i32,
        xyz: &[f64],
        dirs: Option<&[f64]>,
        boundary: Option<&[i32]>,
        conn: &[i32],
        npe: usize,
        mat: &[f64],
    ) -> R<(i32, i32, i32)> {
        if self.is_inert() {
            return Err("fe_part_add requires an active Chrono system".into());
        }
        let mut first = 0;
        let mut part = 0;
        let nn = (xyz.len() / 3) as c_int;
        let ne = (conn.len() / npe.max(1)) as c_int;
        let r = unsafe {
            omp_fe_part_add(
                self.p,
                mesh,
                code,
                xyz.as_ptr(),
                nn,
                dirs.map(|d| d.as_ptr()).unwrap_or(std::ptr::null()),
                boundary.map(|d| d.as_ptr()).unwrap_or(std::ptr::null()),
                conn.as_ptr(),
                ne,
                npe as c_int,
                mat.as_ptr(),
                mat.len() as c_int,
                &mut first,
                &mut part,
            )
        };
        self.check(r).map(|n| (first, n, part))
    }

    pub fn fe_contact(&mut self, mesh: i32, ty: i32, radius: f64, friction: f64, young: f64) -> R<()> {
        if self.is_inert() {
            return Err("fe_contact requires an active Chrono system".into());
        }
        let r = unsafe { omp_fe_contact(self.p, mesh, ty, radius, friction, young) };
        self.check(r).map(|_| ())
    }

    /// Contact surface of an FE mesh with its restitution coefficient (`fe_contact`: 0.2) and its rolling and spinning
    /// friction coefficients [m] (0 = off)
    pub fn fe_contact_restitution(
        &mut self,
        mesh: i32,
        ty: i32,
        radius: f64,
        friction: f64,
        young: f64,
        restitution: f64,
        rolling: f64,
        spinning: f64,
    ) -> R<()> {
        if self.is_inert() {
            return Err("fe_contact_restitution requires an active Chrono system".into());
        }
        let r = unsafe { omp_fe_contact_e(self.p, mesh, ty, radius, friction, young, restitution, rolling, spinning) };
        self.check(r).map(|_| ())
    }

    /// Triangulated Chrono visualization assets of a body (body reference frame) and its color.
    pub fn body_visual(&mut self, body: i32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>, [u8; 3]) {
        if self.is_inert() {
            return (vec![], vec![], [150; 3]);
        }
        let (mut nv, mut nt) = (0, 0);
        let mut rgb = [0.6f32; 3];
        unsafe {
            omp_body_visual(
                self.p,
                body,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                0,
                rgb.as_mut_ptr(),
                &mut nv,
                &mut nt,
            )
        };
        if nv <= 0 || nt <= 0 {
            return (vec![], vec![], [150; 3]);
        }
        let mut v = vec![0.0f64; nv as usize * 3];
        let mut t = vec![0i32; nt as usize * 3];
        unsafe {
            omp_body_visual(self.p, body, v.as_mut_ptr(), nv, t.as_mut_ptr(), nt, rgb.as_mut_ptr(), &mut nv, &mut nt)
        };
        let verts = v.chunks(3).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect();
        let tris = t
            .chunks(3)
            .filter(|c| c.iter().all(|k| *k >= 0 && *k < nv))
            .map(|c| [c[0] as u32, c[1] as u32, c[2] as u32])
            .collect();
        (verts, tris, rgb.map(|x| (x.clamp(0.0, 1.0) * 255.0) as u8))
    }

    /// ChLinkLock* family (brake, clearance, linear actuator, point-spline, trajectory).
    pub fn lock_link_add(
        &mut self,
        ty: i32,
        a: i32,
        b: i32,
        pa: [f64; 3],
        pb: [f64; 3],
        axis: [f64; 3],
        p: &[f64],
        f: i32,
        pts: &[[f64; 3]],
    ) -> R<i32> {
        if self.is_inert() {
            return Err("lock_link_add requires an active Chrono system".into());
        }
        let flat: Vec<f64> = pts.iter().flatten().copied().collect();
        let r = unsafe {
            omp_lock_link_add(
                self.p,
                ty,
                a,
                b,
                pa.as_ptr(),
                pb.as_ptr(),
                axis.as_ptr(),
                p.as_ptr(),
                p.len() as c_int,
                f,
                flat.as_ptr(),
                pts.len() as c_int,
            )
        };
        self.check(r)
    }

    pub fn motor_driveline_add(
        &mut self,
        linear: bool,
        a: FrameRef,
        b: FrameRef,
        pos: [f64; 3],
        axis: [f64; 3],
        s1: i32,
        s2: i32,
        s3: i32,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("motor_driveline_add requires an active Chrono system".into());
        }
        let (ka, ia) = a.raw();
        let (kb, ib) = b.raw();
        let r = unsafe {
            omp_motor_driveline_add(self.p, linear as c_int, ka, ia, kb, ib, pos.as_ptr(), axis.as_ptr(), s1, s2, s3)
        };
        self.check(r)
    }

    /// ChFeeder: the body acts as a vibratory feeder (NSC contact only).
    pub fn feeder_add(&mut self, body: i32, pos: [f64; 3], v: [f64; 6]) -> R<()> {
        if self.is_inert() {
            return Err("feeder_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_feeder_add(self.p, body, pos.as_ptr(), v.as_ptr()) };
        self.check(r).map(|_| ())
    }

    pub fn particles_add(
        &mut self,
        n: i32,
        lo: [f64; 3],
        hi: [f64; 3],
        radius: f64,
        density: f64,
        friction: f64,
        young: f64,
        seed: i32,
        rolling: f64,
        spinning: f64,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("particles_add requires an active Chrono system".into());
        }
        let r = unsafe {
            omp_particles_add(
                self.p,
                n,
                lo.as_ptr(),
                hi.as_ptr(),
                radius,
                density,
                friction,
                young,
                seed,
                rolling,
                spinning,
            )
        };
        self.check(r)
    }

    pub fn particles_add_positions(
        &mut self,
        positions: &[[f64; 3]],
        radius: f64,
        density: f64,
        friction: f64,
        young: f64,
        rolling: f64,
        spinning: f64,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("particles_add_positions requires an active Chrono system".into());
        }
        let mut flat = Vec::with_capacity(positions.len() * 3);
        for p in positions {
            flat.extend_from_slice(p);
        }
        let r = unsafe {
            omp_particles_add_positions(
                self.p,
                positions.len() as c_int,
                flat.as_ptr(),
                radius,
                density,
                friction,
                young,
                rolling,
                spinning,
            )
        };
        self.check(r)
    }

    pub fn particles_get(&mut self, cloud: i32, n: usize) -> Vec<[f32; 3]> {
        if self.is_inert() {
            return Vec::new();
        }
        let mut o = vec![0.0; 3 * n];
        let k = unsafe { omp_particles_get(self.p, cloud, o.as_mut_ptr(), n as c_int) }.max(0) as usize;
        o.chunks(3).take(k).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect()
    }

    pub fn particles_get_f64(&mut self, cloud: i32, n: usize) -> Vec<[f64; 3]> {
        if self.is_inert() {
            return Vec::new();
        }
        let mut o = vec![0.0; 3 * n];
        let k = unsafe { omp_particles_get(self.p, cloud, o.as_mut_ptr(), n as c_int) }.max(0) as usize;
        o.chunks_exact(3).take(k).map(|c| [c[0], c[1], c[2]]).collect()
    }

    pub fn particles_get_vel(&mut self, cloud: i32, n: usize) -> Vec<[f64; 3]> {
        if self.is_inert() {
            return Vec::new();
        }
        let mut o = vec![0.0; 3 * n];
        let k = unsafe { omp_particles_get_vel(self.p, cloud, o.as_mut_ptr(), n as c_int) }.max(0) as usize;
        o.chunks_exact(3).take(k).map(|c| [c[0], c[1], c[2]]).collect()
    }

    pub fn particles_set_forces(&mut self, cloud: i32, forces: &[[f64; 3]]) {
        if self.is_inert() {
            return;
        }
        let flat: Vec<f64> = forces.iter().flat_map(|f| *f).collect();
        unsafe { omp_particles_set_forces(self.p, cloud, flat.as_ptr(), forces.len() as c_int) };
    }

    pub fn body_inertia_add(&mut self, body: i32, offset: [f64; 3], mass: f64, ixx: [f64; 3], ixy: [f64; 3]) -> R<()> {
        if self.is_inert() {
            return Err("body_inertia_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_body_inertia_add(self.p, body, offset.as_ptr(), mass, ixx.as_ptr(), ixy.as_ptr()) };
        self.check(r).map(|_| ())
    }

    pub fn added_mass_add(&mut self, body: i32, diag: [f64; 6], body_frame: bool) -> R<()> {
        if self.is_inert() {
            return Err("added_mass_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_added_mass_add(self.p, body, diag.as_ptr(), body_frame as c_int) };
        self.check(r).map(|_| ())
    }

    /// Chrono::Peridynamics matter filling a box or sphere; returns its id.
    pub fn peri_add(
        &mut self,
        material: i32,
        mp: &[f64],
        shape: i32,
        size: [f64; 3],
        pos: [f64; 3],
        quat: [f64; 4],
        spacing: f64,
        density: f64,
        horizon: f64,
        collision: f64,
        fix: Option<([f64; 3], [f64; 3])>,
        vel: [f64; 3],
        friction: f64,
        young: f64,
        gravity: bool,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("peri_add requires an active Chrono system".into());
        }
        let (lo, hi) = fix.unwrap_or(([0.0; 3], [0.0; 3]));
        let r = unsafe {
            omp_peri_add(
                self.p,
                material,
                mp.as_ptr(),
                mp.len() as c_int,
                shape,
                size.as_ptr(),
                pos.as_ptr(),
                quat.as_ptr(),
                spacing,
                density,
                horizon,
                collision,
                lo.as_ptr(),
                hi.as_ptr(),
                fix.is_some() as c_int,
                vel.as_ptr(),
                friction,
                young,
                gravity as c_int,
            )
        };
        self.check(r)
    }

    pub fn peri_nodes(&mut self, peri: i32) -> Vec<[f32; 3]> {
        if self.is_inert() {
            return Vec::new();
        }
        let n = unsafe { omp_peri_nodes(self.p, peri, std::ptr::null_mut(), 0) }.max(0) as usize;
        let mut o = vec![0.0; 3 * n];
        unsafe { omp_peri_nodes(self.p, peri, o.as_mut_ptr(), n as c_int) };
        o.chunks(3).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect()
    }

    /// nodes, bonds, broken bonds (-1: not tracked), mean / max node speed
    pub fn peri_get(&mut self, peri: i32) -> [f64; 5] {
        if self.is_inert() {
            return [0.0; 5];
        }
        let mut o = [0.0; 5];
        unsafe { omp_peri_get(self.p, peri, o.as_mut_ptr()) };
        o
    }

    pub fn node_slope_add(&mut self, nodes: &[i32], body: i32, dir: Option<[f64; 3]>) -> R<i32> {
        if self.is_inert() {
            return Err("node_slope_add requires an active Chrono system".into());
        }
        let r = unsafe {
            omp_node_slope_add(
                self.p,
                nodes.as_ptr(),
                nodes.len() as c_int,
                body,
                dir.as_ref().map(|d| d.as_ptr()).unwrap_or(std::ptr::null()),
            )
        };
        self.check(r)
    }

    pub fn node_face_tie(&mut self, node: i32, tri: [i32; 3]) -> R<()> {
        if self.is_inert() {
            return Err("node_face_tie requires an active Chrono system".into());
        }
        let r = unsafe { omp_node_face_tie(self.p, node, tri[0], tri[1], tri[2]) };
        self.check(r).map(|_| ())
    }

    pub fn beam_sleeve_add(&mut self, nodes: &[i32], body: i32, pos: [f64; 3]) -> R<i32> {
        if self.is_inert() {
            return Err("beam_sleeve_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_beam_sleeve_add(self.p, nodes.as_ptr(), nodes.len() as c_int, body, pos.as_ptr()) };
        self.check(r)
    }

    /// Fixes the position of a node (ANCF nodes keep their slope free).
    pub fn node_fix_pos(&mut self, node: i32) -> R<Option<i32>> {
        if self.is_inert() {
            return Err("node_fix_pos requires an active Chrono system".into());
        }
        let r = unsafe { omp_node_fix_pos(self.p, node) };
        if r == -2 {
            self.check(-1).map(|_| None)
        } else if r >= 0 {
            Ok(Some(r))
        } else {
            Ok(None)
        }
    }

    /// Constrains ANCF director-slope rotation components (`[rx, ry, rz]`) on a `ChNodeFEAxyzD/DD/DDD`
    /// node to ground. Plain translational nodes are unaffected. Returns the number of slope constraints added.
    pub fn node_slope_support_add(&mut self, node: i32, rot_mask: [f64; 3]) -> R<i32> {
        if self.is_inert() {
            return Err("node_slope_support_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_node_slope_support_add(self.p, node, rot_mask.as_ptr()) };
        self.check(r)
    }

    /// Clamps the boundary edges of BST shells whose two nodes are in `nodes`; returns how many.
    pub fn bst_clamp_edges(&mut self, nodes: &[i32]) -> R<i32> {
        if self.is_inert() {
            return Err("bst_clamp_edges requires an active Chrono system".into());
        }
        let r = unsafe { omp_bst_clamp_edges(self.p, nodes.as_ptr(), nodes.len() as c_int) };
        self.check(r)
    }

    /// Terrain heights of a vehicle's terrain on a grid (nx fastest).
    pub fn terrain_heights(
        &mut self,
        vehicle: i32,
        x0: f64,
        y0: f64,
        dx: f64,
        dy: f64,
        nx: usize,
        ny: usize,
    ) -> Vec<f32> {
        if self.is_inert() {
            return vec![0.0; nx * ny];
        }
        let mut o = vec![0.0; nx * ny];
        unsafe { omp_terrain_heights(self.p, vehicle, x0, y0, dx, dy, nx as c_int, ny as c_int, o.as_mut_ptr()) };
        o.iter().map(|v| *v as f32).collect()
    }

    pub fn mp_contact(
        &mut self,
        solid: i32,
        ty: i32,
        radius: f64,
        friction: f64,
        young: f64,
        restitution: f64,
        rolling: f64,
        spinning: f64,
    ) -> R<()> {
        if self.is_inert() {
            return Err("mp_contact requires an active Chrono system".into());
        }
        let r = unsafe { omp_mp_contact(self.p, solid, ty, radius, friction, young, restitution, rolling, spinning) };
        self.check(r).map(|_| ())
    }

    pub fn fe_part_stress(&mut self, part: i32, n: usize) -> Vec<f64> {
        if self.is_inert() {
            return Vec::new();
        }
        let mut o = vec![0.0; n];
        let k = unsafe { omp_fe_part_stress(self.p, part, o.as_mut_ptr(), n as c_int) };
        o.truncate(k.max(0) as usize);
        o
    }

    /// Per element: `what` 0 von Mises, 1 max principal, 2 min principal, 3 mean hydrostatic stress.
    pub fn fe_part_stress_kind(&mut self, part: i32, what: i32, n: usize) -> Vec<f64> {
        if self.is_inert() {
            return Vec::new();
        }
        let mut o = vec![0.0; n];
        let k = unsafe { omp_fe_part_stress_kind(self.p, part, what, o.as_mut_ptr(), n as c_int) };
        o.truncate(k.max(0) as usize);
        o
    }

    /// Single-pass evaluation of elemental stress tensor, von Mises, principal stresses, Tresca,
    /// hydrostatic stress, optional shell section resultants, and peak von Mises element/location.
    pub fn fe_part_stress_all(
        &mut self,
        part: i32,
        n: usize,
        want_tensors: bool,
        want_shell_res: bool,
    ) -> FeStressAll {
        if self.is_inert() || n == 0 {
            return FeStressAll { max_elem: -1, ..Default::default() };
        }
        let mut tensors_raw = if want_tensors { vec![0.0; 6 * n] } else { Vec::new() };
        let mut vm = vec![0.0; n];
        let mut s1 = vec![0.0; n];
        let mut s3 = vec![0.0; n];
        let mut tresca = vec![0.0; n];
        let mut hydro = vec![0.0; n];
        let mut shell_raw = if want_shell_res { vec![0.0; 8 * n] } else { Vec::new() };
        let mut max_info = [0.0; 4];
        let mut max_elem: c_int = -1;
        let written = unsafe {
            omp_fe_part_stress_all(
                self.p,
                part,
                n as c_int,
                if want_tensors { tensors_raw.as_mut_ptr() } else { std::ptr::null_mut() },
                vm.as_mut_ptr(),
                s1.as_mut_ptr(),
                s3.as_mut_ptr(),
                tresca.as_mut_ptr(),
                hydro.as_mut_ptr(),
                if want_shell_res { shell_raw.as_mut_ptr() } else { std::ptr::null_mut() },
                max_info.as_mut_ptr(),
                &mut max_elem,
            )
        };
        let k = (written.max(0) as usize).min(n);
        vm.truncate(k);
        s1.truncate(k);
        s3.truncate(k);
        tresca.truncate(k);
        hydro.truncate(k);
        let tensors = if want_tensors {
            tensors_raw[..6 * k]
                .chunks_exact(6)
                .map(|c| [c[0], c[1], c[2], c[3], c[4], c[5]])
                .collect()
        } else {
            Vec::new()
        };
        let shell_res = if want_shell_res {
            shell_raw[..8 * k]
                .chunks_exact(8)
                .map(|c| [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                .collect()
        } else {
            Vec::new()
        };
        FeStressAll {
            tensors,
            vm,
            s1,
            s3,
            tresca,
            hydro,
            shell_res,
            max_vm: max_info[0],
            max_pos: [max_info[1], max_info[2], max_info[3]],
            max_elem: max_elem as i32,
        }
    }

    /// Section resultants of a line part (signed peak): N, Vy, Vz, T, My, Mz, bar axial stress.
    pub fn fe_part_section(&mut self, part: i32) -> [f64; 7] {
        if self.is_inert() {
            return [0.0; 7];
        }
        let mut o = [0.0; 7];
        unsafe { omp_fe_part_section(self.p, part, o.as_mut_ptr()) };
        o
    }

    pub fn part_count(&mut self) -> i32 {
        if self.is_inert() {
            return 0;
        }
        unsafe { omp_part_count(self.p) }
    }

    /// Velocity (0-2) and acceleration (3-5) of an FEA node.
    pub fn node_kin(&mut self, node: i32) -> [f64; 6] {
        if self.is_inert() {
            return [0.0; 6];
        }
        let mut o = [0.0; 6];
        unsafe { omp_node_kin(self.p, node, o.as_mut_ptr()) };
        o
    }

    pub fn node_count(&mut self) -> usize {
        if self.is_inert() {
            return 0;
        }
        unsafe { omp_node_count(self.p) as usize }
    }

    pub fn node_get(&mut self, node: i32) -> [f64; 7] {
        let mut o = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        if self.is_inert() {
            return o;
        }
        unsafe { omp_node_get(self.p, node, o.as_mut_ptr()) };
        o
    }

    pub fn nodes_pos(&mut self, first: i32, count: usize) -> Vec<f64> {
        let mut o = vec![0.0; 3 * count];
        if count > 0 && !self.is_inert() {
            unsafe { omp_nodes_pos(self.p, first, count as c_int, o.as_mut_ptr()) };
        }
        o
    }

    pub fn nodes_field(&mut self, first: i32, count: usize) -> Vec<f64> {
        let mut o = vec![0.0; count];
        if count > 0 && !self.is_inert() {
            unsafe { omp_nodes_field(self.p, first, count as c_int, o.as_mut_ptr()) };
        }
        o
    }

    pub fn node_fix(&mut self, node: i32, fixed: bool) {
        if self.is_inert() {
            return;
        }
        unsafe { omp_node_fix(self.p, node, fixed as c_int) }
    }

    pub fn node_attach(&mut self, node: i32, body: i32) -> R<i32> {
        if self.is_inert() {
            return Err("node_attach requires an active Chrono system".into());
        }
        let r = unsafe { omp_node_attach(self.p, node, body) };
        self.check(r)
    }

    pub fn node_weld(&mut self, a: i32, b: i32) -> R<i32> {
        if self.is_inert() {
            return Err("node_weld requires an active Chrono system".into());
        }
        let r = unsafe { omp_node_weld(self.p, a, b) };
        self.check(r)
    }

    pub fn node_load(&mut self, node: i32, f: [f64; 3], fun: i32) -> R<i32> {
        if self.is_inert() {
            return Err("node_load requires an active Chrono system".into());
        }
        let r = unsafe { omp_node_load(self.p, node, f.as_ptr(), fun) };
        self.check(r)
    }

    /// Batched consistent nodal forces on standard FEA nodes: `f_i(t) = forces[i] * load_scale * fn(t)`.
    pub fn fea_nodal_force_add(&mut self, nodes: &[i32], forces: &[[f64; 3]], fun: i32) -> R<i32> {
        if self.is_inert() {
            return Err("fea_nodal_force_add requires an active Chrono system".into());
        }
        if nodes.len() != forces.len() {
            return Err("fea_nodal_force_add: nodes and forces lengths must match".into());
        }
        if nodes.is_empty() {
            return Ok(0);
        }
        let flat: Vec<f64> = forces.iter().flatten().copied().collect();
        // SAFETY: `self.p` is a live `OmpSys`; `nodes` and `flat` match length `nodes.len()` and `3 * nodes.len()`.
        let r = unsafe { omp_fea_nodal_force_add(self.p, nodes.as_ptr(), flat.as_ptr(), nodes.len() as c_int, fun) };
        self.check(r)
    }

    /// Grounded 3-axis linear nodal spring on an FEA node (`ChLoadCustom` with analytical diagonal `K = diag(kx, ky, kz)`).
    pub fn fea_nodal_spring_add(&mut self, node_id: i32, k: [f64; 3]) -> R<()> {
        if self.is_inert() {
            return Err("fea_nodal_spring_add requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a live `OmpSys`.
        let r = unsafe { omp_fea_nodal_spring_add(self.p, node_id, k[0], k[1], k[2]) };
        self.check(r).map(|_| ())
    }

    /// Oblique planar roller 1-DOF linear constraint `n_hat . (x - x0) = 0` on an FEA node.
    pub fn fea_node_plane_roller_add(&mut self, node: i32, normal: [f64; 3]) -> R<i32> {
        if self.is_inert() {
            return Err("fea_node_plane_roller_add requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a live `OmpSys`; `normal` is a stack `[f64; 3]`.
        let r = unsafe { omp_fea_node_plane_roller_add(self.p, node, normal.as_ptr()) };
        self.check(r)
    }

    /// 3-DOF cyclic symmetry constraint `(x_slave - x0_slave) - R * (x_master - x0_master) = 0` on FEA nodes.
    pub fn fea_node_cyclic_tie_add(&mut self, master_node: i32, slave_node: i32, rot9: [f64; 9]) -> R<i32> {
        if self.is_inert() {
            return Err("fea_node_cyclic_tie_add requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a live `OmpSys`; `rot9` is a stack `[f64; 9]`.
        let r = unsafe { omp_fea_node_cyclic_tie_add(self.p, master_node, slave_node, rot9.as_ptr()) };
        self.check(r)
    }

    /// Per-axis prescribed displacement on standard FEA nodes (`mask_xyz`: 1=ux, 2=uy, 4=uz).
    pub fn fea_nodes_disp_mask(&mut self, nodes: &[i32], mask_xyz: i32, fns: [i32; 3]) -> R<i32> {
        if self.is_inert() {
            return Err("fea_nodes_disp_mask requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a live `OmpSys`; `nodes` is valid for `nodes.len()` entries.
        let r = unsafe {
            omp_fea_nodes_disp_mask(self.p, nodes.as_ptr(), nodes.len() as c_int, mask_xyz, fns[0], fns[1], fns[2])
        };
        self.check(r)
    }

    pub fn fea_pressure_follower_add(&mut self, tri_nodes: &[i32], p_scale: f64, fn_id: i32) -> R<i32> {
        if self.is_inert() {
            return Err("fea_pressure_follower_add requires an active Chrono system".into());
        }
        if tri_nodes.len() % 3 != 0 {
            return Err("fea_pressure_follower_add expects tri_nodes length multiple of 3".into());
        }
        let n_tris = (tri_nodes.len() / 3) as c_int;
        // SAFETY: `!self.is_inert()` ensures `self.p` is a live `OmpSys`, and `tri_nodes` holds `3 * n_tris` valid `c_int` entries.
        let r = unsafe { omp_fea_pressure_follower_add(self.p, tri_nodes.as_ptr(), n_tris, p_scale, fn_id) };
        self.check(r)
    }

    /// State of the listed FEA nodes (absolute frame): position, velocity, orientation quaternion (w, x, y, z; identity
    /// without rotation) and angular velocity per node.
    pub fn nodes_state(&mut self, nodes: &[i32]) -> Vec<[f64; 13]> {
        if self.is_inert() {
            let mut row = [0.0; 13];
            row[6] = 1.0;
            return vec![row; nodes.len()];
        }
        let mut o = vec![0.0; 13 * nodes.len()];
        if !nodes.is_empty() {
            unsafe { omp_nodes_state(self.p, nodes.as_ptr(), nodes.len() as c_int, o.as_mut_ptr()) };
        }
        o.chunks_exact(13).map(|c| std::array::from_fn(|k| c[k])).collect()
    }

    /// External nodal torques of a co-simulation (absolute frame) on the rotational nodes among `nodes`.
    pub fn nodes_ext_torque(&mut self, nodes: &[i32], t: &[[f64; 3]]) -> R<i32> {
        if self.is_inert() {
            return Ok(0);
        }
        let flat: Vec<f64> = t.iter().flatten().copied().collect();
        let n = nodes.len().min(t.len());
        if n == 0 {
            return Ok(0);
        }
        let r = unsafe { omp_nodes_ext_torque(self.p, nodes.as_ptr(), n as c_int, flat.as_ptr()) };
        self.check(r)
    }

    /// External nodal forces of a co-simulation (absolute frame), applied at every step until set again.
    pub fn nodes_ext_force(&mut self, nodes: &[i32], f: &[[f64; 3]]) -> R<()> {
        if self.is_inert() {
            return Ok(());
        }
        let flat: Vec<f64> = f.iter().flatten().copied().collect();
        let n = nodes.len().min(f.len());
        if n == 0 {
            return Ok(());
        }
        let r = unsafe { omp_nodes_ext_force(self.p, nodes.as_ptr(), n as c_int, flat.as_ptr()) };
        self.check(r).map(|_| ())
    }

    pub fn node_scalar_bc(&mut self, node: i32, fixed: bool, v: f64, fun: i32) -> R<()> {
        if self.is_inert() {
            return Err("node_scalar_bc requires an active Chrono system".into());
        }
        let r = unsafe { omp_node_scalar_bc(self.p, node, fixed as c_int, v, fun) };
        self.check(r).map(|_| ())
    }

    /// Electrostatics: materials per element of a Tetra 4_P part (mode 0: permittivity `eps`; mode 1: conductive
    /// dielectric with conductivity `sigma` and permittivity `eps` in the rate term).
    pub fn scalar_part_materials(&mut self, part: i32, eps: &[f64], sigma: &[f64], mode: i32) -> R<i32> {
        if self.is_inert() {
            return Err("scalar_part_materials requires an active Chrono system".into());
        }
        if sigma.len() != eps.len() {
            return Err("material lists of different lengths".into());
        }
        let r =
            unsafe { omp_scalar_part_materials(self.p, part, eps.as_ptr(), sigma.as_ptr(), eps.len() as c_int, mode) };
        self.check(r)
    }

    /// Sets the scalar field of the scalar-field nodes first.. (rate 0).
    pub fn nodes_set_field(&mut self, first: i32, v: &[f64]) -> R<i32> {
        if self.is_inert() {
            return Err("nodes_set_field requires an active Chrono system".into());
        }
        let r = unsafe { omp_nodes_set_field(self.p, first, v.len() as c_int, v.as_ptr()) };
        self.check(r)
    }

    /// Electrode node: fixed potential v·fn(t), with the field rate by backward difference over the step.
    pub fn node_potential_bc(&mut self, node: i32, v: f64, fun: i32) -> R<()> {
        if self.is_inert() {
            return Err("node_potential_bc requires an active Chrono system".into());
        }
        let r = unsafe { omp_node_potential_bc(self.p, node, v, fun) };
        self.check(r).map(|_| ())
    }

    /// Nodal source equal to the rate of q·fn(t) (injected current of a charge q·fn(t)).
    pub fn node_scalar_rate_load(&mut self, node: i32, q: f64, fun: i32) -> R<()> {
        if self.is_inert() {
            return Err("node_scalar_rate_load requires an active Chrono system".into());
        }
        let r = unsafe { omp_node_scalar_rate_load(self.p, node, q, fun) };
        self.check(r).map(|_| ())
    }

    pub fn mp_part_add(&mut self, mode: i32, etype: i32, xyz: &[f64], conn: &[i32], mat: [f64; 8]) -> R<i32> {
        if self.is_inert() {
            return Err("mp_part_add requires an active Chrono system".into());
        }
        let npe = if etype == 0 { 4 } else { 8 };
        let r = unsafe {
            omp_mp_part_add(
                self.p,
                mode,
                etype,
                xyz.as_ptr(),
                (xyz.len() / 3) as c_int,
                conn.as_ptr(),
                (conn.len() / npe) as c_int,
                mat.as_ptr(),
            )
        };
        self.check(r)
    }

    pub fn mp_nodes_bc(&mut self, solid: i32, nodes: &[i32], ty: i32, v: f64, fun: i32) -> R<()> {
        if self.is_inert() {
            return Err("mp_nodes_bc requires an active Chrono system".into());
        }
        let r = unsafe { omp_mp_nodes_bc(self.p, solid, nodes.as_ptr(), nodes.len() as c_int, ty, v, fun) };
        self.check(r).map(|_| ())
    }

    /// Per-axis displacement roller BC on multiphysics solid nodes (`mask_xyz`: 1=ux, 2=uy, 4=uz).
    pub fn mp_nodes_bc_mask(&mut self, solid: i32, nodes: &[i32], mask_xyz: i32) -> R<()> {
        if self.is_inert() {
            return Err("mp_nodes_bc_mask requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a valid live `OmpSim*`; `nodes.as_ptr()` is valid for `nodes.len()` elements for this synchronous call.
        let r = unsafe { omp_mp_nodes_bc_mask(self.p, solid, nodes.as_ptr(), nodes.len() as c_int, mask_xyz) };
        self.check(r).map(|_| ())
    }

    /// Per-axis prescribed displacement on multiphysics solid nodes (`mask_xyz`: 1=ux, 2=uy, 4=uz), leaving
    /// unchecked transverse axes free for Poisson/incompressible contraction.
    pub fn mp_nodes_disp_mask(&mut self, solid: i32, nodes: &[i32], mask_xyz: i32, fns: [i32; 3]) -> R<i32> {
        if self.is_inert() {
            return Err("mp_nodes_disp_mask requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a live `OmpSys`; `nodes` is valid for `nodes.len()` entries.
        let r = unsafe {
            omp_mp_nodes_disp_mask(
                self.p,
                solid,
                nodes.as_ptr(),
                nodes.len() as c_int,
                mask_xyz,
                fns[0],
                fns[1],
                fns[2],
            )
        };
        self.check(r)
    }

    /// Batched consistent nodal forces on multiphysics solid nodes: `f_i(t) = forces[i] * load_scale * fn(t)`.
    pub fn mp_nodal_force_add(&mut self, solid: i32, nodes: &[i32], forces: &[[f64; 3]], fun: i32) -> R<i32> {
        if self.is_inert() {
            return Err("mp_nodal_force_add requires an active Chrono system".into());
        }
        if nodes.len() != forces.len() {
            return Err("mp_nodal_force_add: nodes and forces lengths must match".into());
        }
        if nodes.is_empty() {
            return Ok(0);
        }
        let flat: Vec<f64> = forces.iter().flatten().copied().collect();
        // SAFETY: `self.p` is a live `OmpSys`; `nodes` and `flat` match length `nodes.len()` and `3 * nodes.len()`.
        let r = unsafe {
            omp_mp_nodal_force_add(self.p, solid, nodes.as_ptr(), flat.as_ptr(), nodes.len() as c_int, fun)
        };
        self.check(r)
    }

    /// Grounded 3-axis linear nodal spring on a multiphysics solid node (`ChLoadCustom` with analytical `K = diag(kx, ky, kz)`).
    pub fn mp_nodal_spring_add(&mut self, solid: i32, node_id: i32, k: [f64; 3]) -> R<()> {
        if self.is_inert() {
            return Err("mp_nodal_spring_add requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a live `OmpSys`.
        let r = unsafe { omp_mp_nodal_spring_add(self.p, solid, node_id, k[0], k[1], k[2]) };
        self.check(r).map(|_| ())
    }

    /// Oblique planar roller 1-DOF linear constraint `n_hat . (x - x0) = 0` on a multiphysics solid node.
    pub fn mp_node_plane_roller_add(&mut self, solid: i32, node: i32, normal: [f64; 3]) -> R<i32> {
        if self.is_inert() {
            return Err("mp_node_plane_roller_add requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a live `OmpSys`; `normal` is a stack `[f64; 3]`.
        let r = unsafe { omp_mp_node_plane_roller_add(self.p, solid, node, normal.as_ptr()) };
        self.check(r)
    }

    /// 3-DOF cyclic symmetry constraint `(x_slave - x0_slave) - R * (x_master - x0_master) = 0` on multiphysics nodes.
    pub fn mp_node_cyclic_tie_add(
        &mut self,
        master_solid: i32,
        master_node: i32,
        slave_solid: i32,
        slave_node: i32,
        rot9: [f64; 9],
    ) -> R<i32> {
        if self.is_inert() {
            return Err("mp_node_cyclic_tie_add requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a live `OmpSys`; `rot9` is a stack `[f64; 9]`.
        let r = unsafe {
            omp_mp_node_cyclic_tie_add(self.p, master_solid, master_node, slave_solid, slave_node, rot9.as_ptr())
        };
        self.check(r)
    }

    /// Attaches a viscoplastic power-law creep material (`ChMaterial3DStressCreep`) to a multiphysics solid.
    /// `law`: `0` = Norton, `1` = TimeHardening, `2` = StrainHardening.
    pub fn mp_creep_add(
        &mut self,
        solid: i32,
        rho: f64,
        young: f64,
        poisson: f64,
        a: f64,
        n: f64,
        m: f64,
        law: i32,
    ) -> R<()> {
        if self.is_inert() {
            return Err("mp_creep_add requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a live `OmpSys`.
        let r = unsafe { omp_mp_creep_add(self.p, solid, rho, young, poisson, a, n, m, law) };
        self.check(r).map(|_| ())
    }

    /// Per-element mean accumulated equivalent creep strain for a `ChMaterial3DStressCreep` solid.
    pub fn mp_creep_strain(&mut self, solid: i32, n_elems: usize) -> Vec<f64> {
        if self.is_inert() || n_elems == 0 {
            return Vec::new();
        }
        let mut o = vec![0.0; n_elems];
        // SAFETY: `self.p` is a live `OmpSys`; `o` has length `n_elems`.
        let n = unsafe { omp_mp_creep_strain(self.p, solid, o.as_mut_ptr(), n_elems as c_int) };
        o.truncate(n.max(0) as usize);
        o
    }

    /// Maximum accumulated equivalent creep strain across all material points of a creep solid.
    pub fn mp_creep_strain_max(&mut self, solid: i32) -> f64 {
        if self.is_inert() {
            return 0.0;
        }
        let mut mx = 0.0;
        // SAFETY: `self.p` is a live `OmpSys`; `mx` is a valid stack `f64`.
        let r = unsafe { omp_mp_creep_strain_max(self.p, solid, &mut mx) };
        if r == 0 && mx.is_finite() { mx } else { 0.0 }
    }

    /// Attaches a three-term polynomial Signorini / unconstrained Mooney-Rivlin hyperelastic material
    /// (`ChMaterial3DStressSignorini`) to a multiphysics solid; any real signs of `c10`, `c01`, `c20` are allowed.
    pub fn mp_signorini_add(&mut self, solid: i32, rho: f64, c10: f64, c01: f64, c20: f64, kappa: f64) -> R<()> {
        if self.is_inert() {
            return Err("mp_signorini_add requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a live `OmpSys`.
        let r = unsafe { omp_mp_signorini_add(self.p, solid, rho, c10, c01, c20, kappa) };
        self.check(r).map(|_| ())
    }

    /// Ties the displacement of `slave_node` (in `slave_solid`) to a weighted combination of `master_nodes`
    /// (in `master_solid`). When `weights` is empty, equal weights `1 / nw` are used.
    pub fn mp_tie_node_face(
        &mut self,
        slave_solid: i32,
        slave_node: i32,
        master_solid: i32,
        master_nodes: &[i32],
        weights: &[f64],
    ) -> R<i32> {
        if self.is_inert() {
            return Err("mp_tie_node_face requires an active Chrono system".into());
        }
        if !weights.is_empty() && weights.len() != master_nodes.len() {
            return Err("mp_tie_node_face: weights length must match master_nodes length".into());
        }
        let wp = if weights.is_empty() { std::ptr::null() } else { weights.as_ptr() };
        // SAFETY: `self.p` is a valid live `OmpSim*`; `master_nodes.as_ptr()` is valid for `master_nodes.len()` elements and `wp` is null or matches `master_nodes.len()`.
        let r = unsafe {
            omp_mp_tie_node_face(
                self.p,
                slave_solid,
                slave_node,
                master_solid,
                master_nodes.as_ptr(),
                wp,
                master_nodes.len() as c_int,
            )
        };
        self.check(r)
    }

    /// Per-node spatial temperature BC on multiphysics solid nodes: `T_i(t) = values[i] * fn(t)`.
    pub fn mp_nodes_temp_values(&mut self, solid: i32, nodes: &[i32], values: &[f64], fun: i32) -> R<()> {
        if self.is_inert() {
            return Err("mp_nodes_temp_values requires an active Chrono system".into());
        }
        if nodes.len() != values.len() {
            return Err("mp_nodes_temp_values: nodes and values lengths must match".into());
        }
        // SAFETY: `self.p` is a valid live `OmpSim*`; `nodes` and `values` have verified equal lengths and stay alive across the synchronous call.
        let r = unsafe {
            omp_mp_nodes_temp_values(self.p, solid, nodes.as_ptr(), values.as_ptr(), nodes.len() as c_int, fun)
        };
        self.check(r).map(|_| ())
    }

    /// Zienkiewicz-Zhu (1992) SPR-recovered nodal Cauchy stress tensors (`[sxx, syy, szz, sxy, syz, sxz]` [Pa])
    /// and world coordinates `[x, y, z]` [m] for an FE part.
    pub fn part_nodal_stresses(&mut self, part: i32) -> (Vec<[f32; 6]>, Vec<[f32; 3]>) {
        if self.is_inert() {
            return (Vec::new(), Vec::new());
        }
        // SAFETY: `self.p` is a valid live `OmpSim*`; passing null buffers with capacity 0 queries the required node count.
        let n = unsafe { omp_part_nodal_stresses(self.p, part, std::ptr::null_mut(), std::ptr::null_mut(), 0) };
        if n <= 0 {
            return (Vec::new(), Vec::new());
        }
        let nu = n as usize;
        let mut s6 = vec![0.0f64; 6 * nu];
        let mut c3 = vec![0.0f64; 3 * nu];
        // SAFETY: `self.p` is valid; `s6` holds `6 * nu` and `c3` holds `3 * nu` writable `f64` elements matching capacity `n`.
        let got = unsafe { omp_part_nodal_stresses(self.p, part, s6.as_mut_ptr(), c3.as_mut_ptr(), n) }.max(0) as usize;
        let k = got.min(nu);
        let tensors = (0..k)
            .map(|i| {
                [
                    s6[6 * i] as f32,
                    s6[6 * i + 1] as f32,
                    s6[6 * i + 2] as f32,
                    s6[6 * i + 3] as f32,
                    s6[6 * i + 4] as f32,
                    s6[6 * i + 5] as f32,
                ]
            })
            .collect();
        let coords = (0..k).map(|i| [c3[3 * i] as f32, c3[3 * i + 1] as f32, c3[3 * i + 2] as f32]).collect();
        (tensors, coords)
    }

    /// Zienkiewicz-Zhu (1992) SPR-recovered nodal Cauchy stress tensors and world coordinates for a multiphysics solid.
    pub fn mp_nodal_stresses(&mut self, solid: i32) -> (Vec<[f32; 6]>, Vec<[f32; 3]>) {
        if self.is_inert() {
            return (Vec::new(), Vec::new());
        }
        // SAFETY: `self.p` is a valid live `OmpSim*`; passing null buffers with capacity 0 queries the required node count.
        let n = unsafe { omp_mp_nodal_stresses(self.p, solid, std::ptr::null_mut(), std::ptr::null_mut(), 0) };
        if n <= 0 {
            return (Vec::new(), Vec::new());
        }
        let nu = n as usize;
        let mut s6 = vec![0.0f64; 6 * nu];
        let mut c3 = vec![0.0f64; 3 * nu];
        // SAFETY: `self.p` is valid; `s6` holds `6 * nu` and `c3` holds `3 * nu` writable `f64` elements matching capacity `n`.
        let got = unsafe { omp_mp_nodal_stresses(self.p, solid, s6.as_mut_ptr(), c3.as_mut_ptr(), n) }.max(0) as usize;
        let k = got.min(nu);
        let tensors = (0..k)
            .map(|i| {
                [
                    s6[6 * i] as f32,
                    s6[6 * i + 1] as f32,
                    s6[6 * i + 2] as f32,
                    s6[6 * i + 3] as f32,
                    s6[6 * i + 4] as f32,
                    s6[6 * i + 5] as f32,
                ]
            })
            .collect();
        let coords = (0..k).map(|i| [c3[3 * i] as f32, c3[3 * i + 1] as f32, c3[3 * i + 2] as f32]).collect();
        (tensors, coords)
    }

    /// Sets initial translational velocity `[vx, vy, vz]` [m/s] on unique nodes of an FE part.
    pub fn part_init_vel(&mut self, part: i32, v: [f64; 3]) -> R<i32> {
        if self.is_inert() {
            return Err("part_init_vel requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a valid live `OmpSim*`; `v` is a stack-allocated `[f64; 3]` valid for the synchronous call.
        let r = unsafe { omp_part_init_vel(self.p, part, v.as_ptr()) };
        self.check(r)
    }

    /// Sets initial translational velocity `[vx, vy, vz]` [m/s] on unique nodes of a standard FEA solid part.
    pub fn fea_init_vel(&mut self, part: i32, v: [f64; 3]) -> R<i32> {
        if self.is_inert() {
            return Err("fea_init_vel requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a live `OmpSys`; `v` is a stack `[f64; 3]`.
        let r = unsafe { omp_fea_init_vel(self.p, part, v.as_ptr()) };
        self.check(r)
    }

    /// Sets initial translational velocity `[vx, vy, vz]` [m/s] on all nodes of a multiphysics solid.
    pub fn mp_init_vel(&mut self, solid: i32, v: [f64; 3]) -> R<i32> {
        if self.is_inert() {
            return Err("mp_init_vel requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a valid live `OmpSim*`; `v` is a stack-allocated `[f64; 3]` valid for the synchronous call.
        let r = unsafe { omp_mp_init_vel(self.p, solid, v.as_ptr()) };
        self.check(r)
    }

    /// Applies consistent centrifugal body load on an FE part about `axis` through `origin` at `omega` [rad/s].
    pub fn part_centrifugal_load(&mut self, part: i32, axis: [f64; 3], origin: [f64; 3], omega: f64, fun: i32) -> R<()> {
        if self.is_inert() {
            return Err("part_centrifugal_load requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a valid live `OmpSim*`; `axis` and `origin` are valid `[f64; 3]` arrays for the synchronous call.
        let r = unsafe { omp_part_centrifugal_load(self.p, part, axis.as_ptr(), origin.as_ptr(), omega, fun) };
        self.check(r).map(|_| ())
    }

    /// Applies consistent centrifugal body load on a multiphysics solid about `axis` through `origin` at `omega` [rad/s].
    pub fn mp_centrifugal_load(&mut self, solid: i32, axis: [f64; 3], origin: [f64; 3], omega: f64, fun: i32) -> R<()> {
        if self.is_inert() {
            return Err("mp_centrifugal_load requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a valid live `OmpSim*`; `axis` and `origin` are valid `[f64; 3]` arrays for the synchronous call.
        let r = unsafe { omp_mp_centrifugal_load(self.p, solid, axis.as_ptr(), origin.as_ptr(), omega, fun) };
        self.check(r).map(|_| ())
    }

    pub fn mp_node_load(&mut self, solid: i32, node: i32, f: [f64; 3], fun: i32) -> R<()> {
        if self.is_inert() {
            return Err("mp_node_load requires an active Chrono system".into());
        }
        let r = unsafe { omp_mp_node_load(self.p, solid, node, f.as_ptr(), fun) };
        self.check(r).map(|_| ())
    }

    pub fn mp_pressure_follower_add(&mut self, solid: i32, tri_nodes: &[i32], p_scale: f64, fn_id: i32) -> R<i32> {
        if self.is_inert() {
            return Err("mp_pressure_follower_add requires an active Chrono system".into());
        }
        if !tri_nodes.len().is_multiple_of(3) {
            return Err("mp_pressure_follower_add expects tri_nodes length multiple of 3".into());
        }
        let n_tris = (tri_nodes.len() / 3) as c_int;
        // SAFETY: `!self.is_inert()` ensures `self.p` is a live `OmpSys`, and `tri_nodes` holds `3 * n_tris` valid `c_int` entries.
        let r = unsafe { omp_mp_pressure_follower_add(self.p, solid, tri_nodes.as_ptr(), n_tris, p_scale, fn_id) };
        self.check(r)
    }

    pub fn mp_faces_bc(
        &mut self,
        solid: i32,
        elems: &[i32],
        corners: &[i32],
        nc: usize,
        ty: i32,
        p: &[f64],
        fun: i32,
    ) -> R<()> {
        if self.is_inert() {
            return Err("mp_faces_bc requires an active Chrono system".into());
        }
        let r = unsafe {
            omp_mp_faces_bc(
                self.p,
                solid,
                elems.as_ptr(),
                corners.as_ptr(),
                elems.len() as c_int,
                nc as c_int,
                ty,
                p.as_ptr(),
                p.len() as c_int,
                fun,
            )
        };
        self.check(r).map(|_| ())
    }

    pub fn mp_volume_bc(&mut self, solid: i32, elems: &[i32], fun: i32) -> R<()> {
        if self.is_inert() {
            return Err("mp_volume_bc requires an active Chrono system".into());
        }
        let r = unsafe { omp_mp_volume_bc(self.p, solid, elems.as_ptr(), elems.len() as c_int, fun) };
        self.check(r).map(|_| ())
    }

    pub fn mp_moving_heat_source_add(
        &mut self,
        solid: i32,
        elems: &[i32],
        kind: i32,
        params: &[f64],
        waypoints: &[f64],
        int_pts: i32,
    ) -> R<()> {
        if self.is_inert() {
            return Err("mp_moving_heat_source_add requires an active Chrono system".into());
        }
        let n_wp = (waypoints.len() / 8) as c_int;
        let wp_ptr = if n_wp > 0 { waypoints.as_ptr() } else { std::ptr::null() };
        let r = unsafe {
            omp_mp_moving_heat_source_add(
                self.p,
                solid,
                elems.as_ptr(),
                elems.len() as c_int,
                kind,
                params.as_ptr(),
                params.len() as c_int,
                wp_ptr,
                n_wp,
                int_pts,
            )
        };
        self.check(r).map(|_| ())
    }

    pub fn mp_set_alpha_table(
        &mut self,
        solid: i32,
        temps: &[f64],
        alphas: &[f64],
        mode: i32,
        secant_ref_temp: f64,
    ) -> R<()> {
        if self.is_inert() {
            return Err("mp_set_alpha_table requires an active Chrono system".into());
        }
        let n = temps.len().min(alphas.len()) as c_int;
        let r =
            unsafe { omp_mp_set_alpha_table(self.p, solid, temps.as_ptr(), alphas.as_ptr(), n, mode, secant_ref_temp) };
        self.check(r).map(|_| ())
    }

    /// x, y, z, T per node
    pub fn mp_nodes(&mut self, solid: i32) -> Vec<f64> {
        if self.is_inert() {
            return Vec::new();
        }
        let n = unsafe { omp_mp_node_count(self.p, solid) } as usize;
        let mut o = vec![0.0; 4 * n];
        if n > 0 {
            unsafe { omp_mp_nodes_get(self.p, solid, o.as_mut_ptr()) };
        }
        o
    }

    /// Reads only scalar temperatures `T` [K] for the specified local node `indices` of
    /// multiphysics solid `mp_id` directly into `out_temps` (zero full-mesh copy).
    /// Returns `true` on success (`false` if inert or `mp_id` is invalid).
    pub fn mp_nodes_temp_subset(&mut self, mp_id: i32, indices: &[i32], out_temps: &mut [f64]) -> bool {
        if self.is_inert() {
            return false;
        }
        let count = indices.len().min(out_temps.len());
        if count == 0 {
            return true;
        }
        // SAFETY: `self.p` is a valid non-null `OmpSys*` (verified by `!self.is_inert()`),
        // `indices` has at least `count` readable `c_int` elements, and `out_temps` has at least
        // `count` writable `c_double` elements.
        let r = unsafe {
            omp_mp_nodes_temp_subset(self.p, mp_id, indices.as_ptr(), count as c_int, out_temps.as_mut_ptr())
        };
        r == 0
    }

    pub fn set_integrator(&mut self, ty: i32, max_iters: i32, tol: f64) {
        if self.is_inert() {
            return;
        }
        unsafe { omp_set_integrator(self.p, ty, max_iters, tol) };
        if ty == 3
            && let Some((gamma, beta)) = self.newmark_params
        {
            unsafe { omp_set_newmark_params(self.p, gamma, beta) };
        }
    }

    /// Stores and (if Newmark is active) applies optional Newmark `(gamma, beta)` parameters.
    pub fn set_newmark_params(&mut self, gamma: f64, beta: f64) {
        self.newmark_params = Some((gamma, beta));
        if self.is_inert() {
            return;
        }
        unsafe { omp_set_newmark_params(self.p, gamma, beta) };
    }

    /// 0 SparseLU, 1 SparseQR, 2 Barzilai-Borwein, 3 APGD, 4 PSOR
    pub fn set_solver(&mut self, kind: i32) {
        if self.is_inert() {
            return;
        }
        unsafe { omp_set_solver(self.p, kind) }
    }

    /// Caps the maximum per-step iterations of iterative VI solvers (BB, APGD, PSOR, ADMM)
    /// when explicitly configured by study settings.
    pub fn set_vi_iteration_cap(&mut self, cap: i32) {
        if self.is_inert() {
            return;
        }
        unsafe { omp_set_vi_iteration_cap(self.p, cap as c_int) }
    }

    /// Default direct solver (kind 1): the factorizations it used and why it fell back to sparse QR
    /// (empty before its first factorization or with another solver)
    pub fn solver_note(&self) -> String {
        if self.pure_clock || self.is_inert() {
            return String::new();
        }
        unsafe { CStr::from_ptr(omp_solver_note(self.p)).to_string_lossy().into_owned() }
    }

    pub fn initialize(&mut self) -> R<()> {
        if self.pure_clock || self.is_inert() {
            return Ok(());
        }
        let r = unsafe { omp_initialize(self.p) };
        self.check(r).map(|_| ())
    }

    pub fn step(&mut self, h: f64) -> R<()> {
        if self.pure_clock || self.is_inert() {
            self.pure_clock_t += h;
            return Ok(());
        }
        let r = unsafe { omp_step(self.p, h) };
        self.terminated = self.check(r)?;
        self.accumulate_chrono_step_timers(h);
        Ok(())
    }

    /// Saves the state of the system (positions, velocities, accelerations, multipliers, internal state of the items
    /// and of the time stepper) for `state_restore` (sub-iterations of a strongly coupled step).
    pub fn state_save(&mut self) -> R<i32> {
        if self.pure_clock || self.is_inert() {
            self.pure_clock_saved_t = self.pure_clock_t;
            return Ok(0);
        }
        let r = unsafe { omp_state_save(self.p) };
        self.check(r)
    }

    /// Returns the system to the state of the last `state_save`, wiping solver caches for bit-exact replay.
    pub fn state_restore(&mut self) -> R<i32> {
        if self.pure_clock || self.is_inert() {
            self.pure_clock_t = self.pure_clock_saved_t;
            return Ok(0);
        }
        let r = unsafe { omp_state_restore(self.p) };
        self.check(r)
    }

    /// Same-step strong-FSI rollback to the last `state_save`: restores Chrono state while preserving
    /// direct-solver symbolic/equilibration caches when no contacts formed during the trial sub-iteration.
    pub fn state_restore_fsi(&mut self) -> R<i32> {
        if self.pure_clock || self.is_inert() {
            self.pure_clock_t = self.pure_clock_saved_t;
            return Ok(0);
        }
        let r = unsafe { omp_state_restore_fsi(self.p) };
        self.check(r)
    }

    /// Enables or disables modified-Newton `JacobianUpdate::AUTOMATIC` on multi-iteration implicit integrators
    /// (HHT, Euler implicit, Newmark), with an automatic Jacobian refresh guard whenever `|h - h_last| > 0.02 * h_last`.
    pub fn set_auto_jacobian(&mut self, enable: bool) {
        if self.is_inert() {
            return;
        }
        unsafe { omp_set_auto_jacobian(self.p, enable as c_int) }
    }

    /// Enables or disables Chrono's inner Newton-failure step-size control on implicit integrators.
    pub fn set_step_control(&mut self, enable: bool) {
        if self.is_inert() {
            return;
        }
        unsafe { omp_set_step_control(self.p, enable as c_int) }
    }

    /// Returns cumulative `(total_steps, factorizations)` since system creation.
    pub fn lu_stats(&self) -> (u64, u64) {
        if self.pure_clock || self.is_inert() {
            return (0, 0);
        }
        let (mut steps, mut facts) = (0u64, 0u64);
        unsafe { omp_lu_stats(self.p, &mut steps, &mut facts) };
        (steps, facts)
    }

    /// Enables or disables rigid-body sleeping with thresholds `(min_speed [m/s], min_wvel [rad/s], sleep_time [s])`.
    pub fn set_sleeping(&mut self, enable: bool, min_speed: f64, min_wvel: f64, sleep_time: f64) {
        if self.is_inert() {
            return;
        }
        unsafe { omp_set_sleeping(self.p, enable as c_int, min_speed, min_wvel, sleep_time) }
    }

    /// Probes active contacts, closing speed, conservative broadphase TOI, kinetic energies, and plasticity activity.
    pub fn activity_probe(&self) -> Activity {
        let mut out = Activity::default();
        if self.pure_clock || self.is_inert() {
            return out;
        }
        unsafe { omp_activity_probe(self.p, &mut out) };
        out
    }

    /// Returns `true` when mechanical hibernation and analytical rigid-body coasting are provably safe for this system.
    pub fn can_hibernate_mech(&self) -> bool {
        if self.pure_clock || self.is_inert() {
            return false;
        }
        unsafe { omp_can_hibernate_mech(self.p) != 0 }
    }

    /// Advances Chrono system time by `dt` [s] and analytically coasts uncoupled rigid bodies without calling `DoStepDynamics`.
    pub fn coast_step(&mut self, dt: f64) -> R<()> {
        if self.pure_clock || self.is_inert() {
            self.pure_clock_t += dt;
            return Ok(());
        }
        let r = unsafe { omp_coast_step(self.p, dt) };
        self.check(r).map(|_| ())
    }

    /// Number of Newton solves of the implicit integrator (Euler implicit, HHT, Newmark) that hit the
    /// iteration limit without converging and were accepted as they were, since the start. A run with
    /// such steps is not a converged solution: raise the iterations, or lower the step or the tolerance.
    pub fn newton_terminated(&self) -> usize {
        self.terminated.max(0) as usize
    }

    pub fn do_static(&mut self, nonlinear: bool) -> R<()> {
        if self.is_inert() {
            return Ok(());
        }
        let r = unsafe { omp_static(self.p, nonlinear as c_int) };
        self.check(r).map(|_| ())
    }

    pub fn time(&mut self) -> f64 {
        if self.pure_clock || self.is_inert() {
            return self.pure_clock_t;
        }
        unsafe { omp_time(self.p) }
    }

    /// (position-level coordinates, velocity-level coordinates, constraints)
    pub fn num_coords(&mut self) -> R<(usize, usize, usize)> {
        if self.pure_clock || self.is_inert() {
            return Ok((0, 0, 0));
        }
        let (mut a, mut b, mut c) = (0, 0, 0);
        let r = unsafe { omp_num_coords(self.p, &mut a, &mut b, &mut c) };
        self.check(r).map(|_| (a as usize, b as usize, c as usize))
    }

    /// Returns (frequency [Hz], damping ratio) of the lowest modes.
    /// Sets steady rotating-frame angular velocity `[wx, wy, wz]` [rad/s] for modal analysis.
    /// Forces complex state-space modal solve with gyroscopic `G(omega)` and spin-softening.
    pub fn modal_set_spin(&mut self, omega: [f64; 3]) -> R<()> {
        if self.is_inert() {
            return Ok(());
        }
        // SAFETY: `self.p` is a valid live `OmpSim*`; `omega` is a valid `[f64; 3]` array for the synchronous call.
        let r = unsafe { omp_modal_set_spin(self.p, omega.as_ptr()) };
        self.check(r).map(|_| ())
    }

    pub fn modal_solve(&mut self, nmodes: usize, damped: bool) -> R<Vec<(f64, f64)>> {
        if self.is_inert() {
            return Ok(Vec::new());
        }
        let mut f = vec![0.0; nmodes];
        let mut z = vec![0.0; nmodes];
        let r = unsafe { omp_modal_solve(self.p, nmodes as c_int, damped as c_int, f.as_mut_ptr(), z.as_mut_ptr()) };
        let n = self.check(r)? as usize;
        Ok((0..n).map(|i| (f[i], z[i])).collect())
    }

    /// Effective modal masses of the last modal solution (call right after `modal_solve`): the translating mass
    /// along x, y, z [kg] and the effective mass of every mode along x, y, z [kg]. None when not available.
    pub fn modal_effective_mass(&mut self, nmodes: usize) -> Option<([f64; 3], Vec<[f64; 3]>)> {
        if self.is_inert() {
            return None;
        }
        let mut o = vec![0.0; 3 + 3 * nmodes];
        let n = unsafe { omp_modal_effective_mass(self.p, o.as_mut_ptr(), o.len() as c_int) };
        if n <= 0 {
            return None;
        }
        Some(([o[0], o[1], o[2]], (0..n as usize).map(|k| [o[3 + 3 * k], o[4 + 3 * k], o[5 + 3 * k]]).collect()))
    }

    /// Generalized masses of the modes of the last modal solution, for the shapes shown by `modal_show`
    /// (largest coordinate 1) [kg]. None when not available.
    pub fn modal_generalized_mass(&mut self, nmodes: usize) -> Option<Vec<f64>> {
        if self.is_inert() {
            return None;
        }
        let mut o = vec![0.0; nmodes.max(1)];
        let n = unsafe { omp_modal_generalized_mass(self.p, o.as_mut_ptr(), o.len() as c_int) };
        if n <= 0 {
            return None;
        }
        o.truncate(n as usize);
        Some(o)
    }

    /// Total free translating mass [kg], total rotational inertia about the system COM [kg·m²],
    /// signed 6-DOF participation factors (`Gamma^2 = effective modal mass / inertia`), and
    /// per-FE-part modal strain energy fractions `U_{k,p} / U_k` after [`Sim::modal_solve`].
    pub fn modal_mass_summary(&mut self, nmodes: usize, nparts: usize) -> Option<ModalMassSummary> {
        if self.is_inert() || nmodes == 0 {
            return None;
        }
        let mut total_mass = [0.0; 3];
        let mut total_inertia = [0.0; 3];
        let mut pf_raw = vec![0.0; 6 * nmodes];
        let mut se_raw = if nparts > 0 { vec![0.0; nmodes * nparts] } else { Vec::new() };
        let got = unsafe {
            omp_modal_mass_summary(
                self.p,
                nmodes as c_int,
                nparts as c_int,
                total_mass.as_mut_ptr(),
                total_inertia.as_mut_ptr(),
                pf_raw.as_mut_ptr(),
                if nparts > 0 { se_raw.as_mut_ptr() } else { std::ptr::null_mut() },
            )
        };
        if got <= 0 {
            return None;
        }
        let nm = (got as usize).min(nmodes);
        let signed_pf = pf_raw[..6 * nm]
            .chunks_exact(6)
            .map(|c| [c[0], c[1], c[2], c[3], c[4], c[5]])
            .collect();
        let part_strain_energy = if nparts > 0 {
            (0..nm).map(|k| se_raw[k * nparts..(k + 1) * nparts].to_vec()).collect()
        } else {
            Vec::new()
        };
        Some(ModalMassSummary { total_mass, total_inertia, signed_pf, part_strain_energy })
    }

    pub fn modal_show(&mut self, mode: usize, amplitude: f64, phase: f64) -> R<()> {
        if self.is_inert() {
            return Ok(());
        }
        let r = unsafe { omp_modal_show(self.p, mode as c_int, amplitude, phase) };
        self.check(r).map(|_| ())
    }

    pub fn modal_restore(&mut self) {
        if self.is_inert() {
            return;
        }
        unsafe { omp_modal_restore(self.p) }
    }

    /// Linear buckling analysis under the applied loads (the reference loads): the load factors of the lowest
    /// buckling modes, smallest magnitude first (negative: buckling under the reversed loads). The modes are shown
    /// with `modal_show` / `modal_restore` about the pre-buckling state.
    pub fn buckling_solve(&mut self, nmodes: usize) -> R<Vec<f64>> {
        if self.is_inert() {
            return Ok(Vec::new());
        }
        let mut lf = vec![0.0; nmodes.max(1)];
        let r = unsafe { omp_buckling_solve(self.p, nmodes.max(1) as c_int, lf.as_mut_ptr()) };
        let n = self.check(r)? as usize;
        lf.truncate(n);
        Ok(lf)
    }

    /// Vlasov-Wagner 1D open-section flexural-torsional and thermal buckling solver.
    /// `params = [length, E, G, A, Iyy, Izz, J, Iw, Ip]` (`Ip <= 0` uses `Iyy + Izz + A*(ys^2 + zs^2)`).
    /// `offset_and_th = [ys, zs, alpha, delta_t]`. `bc_kind`: 0 pinned-pinned, 1 clamped-clamped,
    /// 2 cantilever, 3 pinned-clamped.
    pub fn buckling_solve_vlasov(
        &mut self,
        params: [f64; 9],
        offset_and_th: Option<[f64; 4]>,
        bc_kind: i32,
        nelem: i32,
        p_ref: f64,
        nmodes: usize,
    ) -> R<Vec<f64>> {
        if self.is_inert() {
            return Ok(Vec::new());
        }
        let mut lf = vec![0.0; nmodes.max(1)];
        let op = offset_and_th.as_ref().map_or(std::ptr::null(), |a| a.as_ptr());
        // SAFETY: `self.p` is a valid live `OmpSim*`; `params` has 9 `f64`s, `op` is null or 4 `f64`s, and `lf` has capacity `nmodes.max(1)`.
        let r = unsafe {
            omp_buckling_solve_vlasov(
                self.p,
                params.as_ptr(),
                op,
                bc_kind,
                nelem,
                p_ref,
                nmodes.max(1) as c_int,
                lf.as_mut_ptr(),
            )
        };
        let n = self.check(r)? as usize;
        lf.truncate(n);
        Ok(lf)
    }

    /// Arc-length (Riks / Crisfield) static analysis: loads and gravity scaled by a load factor that follows the
    /// equilibrium path from 0 past limit points until it reaches `lambda_end` (or `max_steps` steps); `dlambda0`
    /// is the load factor increment of the first step. Returns the load factors of the converged points of the
    /// path, the start (0) included; `arclength_show(k)` sets the system to point k.
    pub fn arclength_solve(&mut self, max_steps: usize, dlambda0: f64, lambda_end: f64) -> R<Vec<f64>> {
        if self.is_inert() {
            return Ok(Vec::new());
        }
        let cap = max_steps.max(1) + 2;
        let mut lf = vec![0.0; cap];
        let r = unsafe {
            omp_arclength_solve(self.p, max_steps.max(1) as c_int, dlambda0, lambda_end, lf.as_mut_ptr(), cap as c_int)
        };
        let n = self.check(r)? as usize;
        lf.truncate(n);
        Ok(lf)
    }

    /// Sets the system to converged point `k` of the last arc-length path (state, reactions and loads).
    pub fn arclength_show(&mut self, k: usize) -> R<()> {
        if self.is_inert() {
            return Ok(());
        }
        let r = unsafe { omp_arclength_show(self.p, k as c_int) };
        self.check(r).map(|_| ())
    }

    // ---- FE solid extensions: J2 / hyperelastic materials, RBE3 / RBE2, bolt pretension
    pub fn mp_material_set(&mut self, solid: i32, kind: i32, p: &[f64]) -> R<()> {
        if self.is_inert() {
            return Err("mp_material_set requires an active Chrono system".into());
        }
        let r = unsafe { omp_mp_material_set(self.p, solid, kind, p.as_ptr(), p.len() as c_int) };
        self.check(r).map(|_| ())
    }

    /// Assigns 3D Johnson-Cook + Taylor-Quinney adiabatic viscoplasticity to a multiphysics deformation solid.
    /// `p = [rho, E, nu, A, B, n, C, m, edot0, T_ref, T_melt, cp, beta_tq]` (optional `[D1..D5]`).
    pub fn mp_add_jc(&mut self, solid: i32, p: &[f64]) -> R<()> {
        if self.is_inert() {
            return Err("mp_add_jc requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a valid live `OmpSim*`; `p.as_ptr()` is valid for `p.len()` `f64` elements across the synchronous call.
        let r = unsafe { omp_mp_add_jc(self.p, solid, p.as_ptr(), p.len() as c_int) };
        self.check(r).map(|_| ())
    }

    /// Assigns 3D Mooney-Rivlin (Neo-Hookean for `C01 = 0`) + 1-term Prony deviatoric Maxwell viscoelasticity.
    /// `p = [rho, C10, C01, kappa, g1, tau1]`.
    pub fn mp_add_prony(&mut self, solid: i32, p: &[f64]) -> R<()> {
        if self.is_inert() {
            return Err("mp_add_prony requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a valid live `OmpSim*`; `p.as_ptr()` is valid for `p.len()` `f64` elements across the synchronous call.
        let r = unsafe { omp_mp_add_prony(self.p, solid, p.as_ptr(), p.len() as c_int) };
        self.check(r).map(|_| ())
    }

    pub fn mp_plastic_strain(&mut self, solid: i32, n_elems: usize) -> Vec<f64> {
        if self.is_inert() {
            return Vec::new();
        }
        let mut o = vec![0.0; n_elems];
        // SAFETY: `self.p` is a live `OmpSys`; `o` has capacity `n_elems` matching the passed length.
        let nc = unsafe { omp_mp_creep_strain(self.p, solid, o.as_mut_ptr(), n_elems as c_int) };
        if nc > 0 {
            o.truncate(nc as usize);
            return o;
        }
        let n = unsafe { omp_mp_plastic_strain(self.p, solid, o.as_mut_ptr(), n_elems as c_int) };
        o.truncate(n.max(0) as usize);
        o
    }

    pub fn rbe3_add(&mut self, nodes: &[i32], weights: &[f64], body: i32) -> R<i32> {
        if self.is_inert() {
            return Err("rbe3_add requires an active Chrono system".into());
        }
        let w = if weights.is_empty() { std::ptr::null() } else { weights.as_ptr() };
        let r = unsafe { omp_rbe3_add(self.p, nodes.as_ptr(), nodes.len() as c_int, w, body) };
        self.check(r)
    }

    /// Rigid (RBE2) coupling of FE nodes to a body. `mask`: constrained components x, y, z, rx, ry, rz in the body
    /// axes (Nastran CM 123456); `None` constrains all. Rotations apply to nodes with rotations only.
    pub fn rbe2_add(&mut self, nodes: &[i32], mask: Option<[bool; 6]>, body: i32) -> R<i32> {
        if self.is_inert() {
            return Err("rbe2_add requires an active Chrono system".into());
        }
        let m = mask.map(|m| m.map(|c| c as c_int));
        let mp = m.as_ref().map_or(std::ptr::null(), |m| m.as_ptr());
        let r = unsafe { omp_rbe2_add(self.p, nodes.as_ptr(), nodes.len() as c_int, mp, body) };
        self.check(r)
    }

    pub fn bolt_pretension_add(
        &mut self,
        a: &[i32],
        b: &[i32],
        axis: [f64; 3],
        force: f64,
        fun: i32,
        t_lock: f64,
        ref_mass: f64,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("bolt_pretension_add requires an active Chrono system".into());
        }
        let r = unsafe {
            omp_bolt_pretension_add(
                self.p,
                a.as_ptr(),
                a.len() as c_int,
                b.as_ptr(),
                b.len() as c_int,
                axis.as_ptr(),
                force,
                fun,
                t_lock,
                ref_mass,
            )
        };
        self.check(r)
    }

    // ---- Chrono::Vehicle
    pub fn vehicle_add(
        &mut self,
        model: i32,
        json: &str,
        engine: &str,
        trans: &str,
        tire: &str,
        opts: &[f64],
        init: [f64; 5],
    ) -> R<i32> {
        if self.is_inert() {
            return Err("vehicle_add requires an active Chrono system".into());
        }
        let (a, b, c, d) = (cs(json), cs(engine), cs(trans), cs(tire));
        let r = unsafe {
            omp_vehicle_add(
                self.p,
                model,
                a.as_ptr(),
                b.as_ptr(),
                c.as_ptr(),
                d.as_ptr(),
                opts.as_ptr(),
                opts.len() as c_int,
                init.as_ptr(),
            )
        };
        self.check(r)
    }

    pub fn tracked_vehicle_add(&mut self, model: i32, opts: &[f64], init: [f64; 5]) -> R<i32> {
        if self.is_inert() {
            return Err("tracked_vehicle_add requires an active Chrono system".into());
        }
        let r = unsafe { omp_tracked_vehicle_add(self.p, model, opts.as_ptr(), opts.len() as c_int, init.as_ptr()) };
        self.check(r)
    }

    pub fn terrain_add(&mut self, vehicle: i32, ty: i32, file: &str, p: &[f64]) -> R<()> {
        if self.is_inert() {
            return Err("terrain_add requires an active Chrono system".into());
        }
        let f = cs(file);
        let r = unsafe { omp_terrain_add(self.p, vehicle, ty, f.as_ptr(), p.as_ptr(), p.len() as c_int) };
        self.check(r).map(|_| ())
    }

    pub fn driver_add(&mut self, vehicle: i32, ty: i32, f1: i32, f2: i32, f3: i32, p: &[f64], file: &str) -> R<()> {
        if self.is_inert() {
            return Err("driver_add requires an active Chrono system".into());
        }
        let f = cs(file);
        let r = unsafe { omp_driver_add(self.p, vehicle, ty, f1, f2, f3, p.as_ptr(), p.len() as c_int, f.as_ptr()) };
        self.check(r).map(|_| ())
    }

    /// Chassis aerodynamic drag 0.5·ρ·Cd·A·v² along the chassis x axis (nothing when `cd` ≤ 0).
    pub fn vehicle_set_aero(&mut self, vehicle: i32, cd: f64, area: f64, rho: f64) -> R<()> {
        if self.is_inert() {
            return Ok(());
        }
        let r = unsafe { omp_vehicle_set_aero(self.p, vehicle, cd, area, rho) };
        self.check(r).map(|_| ())
    }

    /// Enables or disables live manual driver inputs (throttle in `[0, 1]`, steering in `[-1, 1]`, braking in `[0, 1]`).
    pub fn vehicle_set_inputs(
        &mut self,
        vehicle: i32,
        enable: bool,
        throttle: f64,
        steering: f64,
        braking: f64,
    ) -> R<()> {
        if self.is_inert() {
            return Ok(());
        }
        let r = unsafe { omp_vehicle_set_inputs(self.p, vehicle, enable as c_int, throttle, steering, braking) };
        self.check(r).map(|_| ())
    }

    /// Sets the drive mode of an automatic transmission (`0` = Forward, `1` = Neutral, `2` = Reverse).
    /// Returns `Ok(true)` if applied, `Ok(false)` if the transmission is manual / not automatic.
    pub fn vehicle_set_drive_mode(&mut self, vehicle: i32, mode: i32) -> R<bool> {
        if self.is_inert() {
            return Ok(false);
        }
        let r = unsafe { omp_vehicle_set_drive_mode(self.p, vehicle, mode) };
        self.check(r).map(|code| code == 0)
    }

    /// Couples an external OMP `ChShaft` (`shaft`) to the vehicle's driveline input shaft with
    /// speed ratio `ratio = ω_driveshaft / ω_shaft`, replacing the built-in engine/transmission.
    pub fn vehicle_attach_shaft(&mut self, vehicle: i32, shaft: i32, ratio: f64) -> R<()> {
        if self.is_inert() {
            return Ok(());
        }
        let r = unsafe { omp_vehicle_attach_shaft(self.p, vehicle, shaft, ratio) };
        self.check(r).map(|_| ())
    }

    /// Whether the vehicle's transmission is an automatic one with a torque converter.
    pub fn vehicle_has_converter(&mut self, vehicle: i32) -> bool {
        if self.is_inert() {
            return false;
        }
        unsafe { omp_vehicle_has_converter(self.p, vehicle) != 0 }
    }

    pub fn vehicle_chassis(&mut self, vehicle: i32) -> i32 {
        if self.is_inert() {
            return -1;
        }
        unsafe { omp_vehicle_chassis(self.p, vehicle) }
    }

    pub fn vehicle_get(&mut self, vehicle: i32) -> Vec<f64> {
        if self.is_inert() {
            return Vec::new();
        }
        let mut o = vec![0.0; 320];
        let n = unsafe { omp_vehicle_get(self.p, vehicle, o.as_mut_ptr(), 320) };
        o.truncate(n.max(0) as usize);
        o
    }

    pub fn vehicle_wheels(&mut self, vehicle: i32) -> usize {
        if self.is_inert() {
            return 0;
        }
        unsafe { omp_vehicle_wheels(self.p, vehicle).max(0) as usize }
    }

    /// Per wheel (output order): axle index, side (0 left, 1 right), position on the axle
    /// (0 single, 1 inner, 2 outer), spindle position in the chassis frame, tire radius and width.
    pub fn vehicle_wheel_info(&mut self, vehicle: i32) -> Vec<[f64; 8]> {
        if self.is_inert() {
            return Vec::new();
        }
        let mut o = vec![0.0; 8 * 8];
        let n = unsafe { omp_vehicle_wheel_info(self.p, vehicle, o.as_mut_ptr(), 8) }.max(0) as usize;
        o.chunks(8).take(n).map(|c| [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]).collect()
    }

    /// (body id, shape, size, offset) per visual part
    pub fn vehicle_parts(&mut self, vehicle: i32) -> Vec<(i32, i32, [f64; 3], [f64; 3])> {
        if self.is_inert() {
            return Vec::new();
        }
        let mut o = vec![0.0; 8 * 4096];
        let n = unsafe { omp_vehicle_parts(self.p, vehicle, o.as_mut_ptr(), 4096) }.max(0) as usize;
        (0..n)
            .map(|i| {
                let p = &o[8 * i..8 * i + 8];
                (p[0] as i32, p[1] as i32, [p[2], p[3], p[4]], [p[5], p[6], p[7]])
            })
            .collect()
    }
}

/// True when the bridge was built with OpenCASCADE (STEP / IGES / BREP import).
pub fn cad_available() -> bool {
    unsafe { omp_cad_available() != 0 }
}

/// Triangulates a CAD file (STEP / IGES / BREP) with OpenCASCADE; coordinates in metres.
pub fn cad_load(path: &str, deflection: f64) -> Result<(Vec<[f64; 3]>, Vec<[u32; 3]>), String> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let c = std::ffi::CString::new(path).map_err(|e| e.to_string())?;
    let (mut nv, mut nt) = (0, 0);
    let r = unsafe { omp_cad_load(c.as_ptr(), deflection, &mut nv, &mut nt) };
    if r != 0 {
        let e = unsafe { std::ffi::CStr::from_ptr(omp_cad_error()) }.to_string_lossy().to_string();
        return Err(format!("{path}: {e}"));
    }
    let mut v = vec![0.0; nv as usize * 3];
    let mut t = vec![0i32; nt as usize * 3];
    unsafe { omp_cad_get(v.as_mut_ptr(), t.as_mut_ptr()) };
    Ok((
        v.chunks(3).map(|c| [c[0], c[1], c[2]]).collect(),
        t.chunks(3).map(|c| [c[0] as u32, c[1] as u32, c[2] as u32]).collect(),
    ))
}

/// Handle-based OpenCASCADE B-rep CAD kernel wrapper.
pub mod cad {
    use super::{
        CStr, CString, c_int, c_uint, omp_cad_boolean, omp_cad_box, omp_cad_chamfer, omp_cad_cone, omp_cad_cylinder,
        omp_cad_error, omp_cad_fillet, omp_cad_free, omp_cad_free_buf, omp_cad_from_brep, omp_cad_from_file,
        omp_cad_mass_props, omp_cad_mesh_free, omp_cad_mesh_get, omp_cad_prism, omp_cad_revol, omp_cad_sphere,
        omp_cad_tessellate, omp_cad_to_brep, omp_cad_torus, omp_cad_transform,
    };

    #[repr(i32)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum CadBoolOp {
        Fuse = 0,
        Cut = 1,
        Common = 2,
        Partition = 3,
    }

    #[derive(Clone, Debug, Default)]
    pub struct CadTessellation {
        pub verts: Vec<[f64; 3]>,
        pub tris: Vec<[u32; 3]>,
        pub face_ids: Vec<u32>,
        pub edge_pts: Vec<[f64; 3]>,
        pub edge_segs: Vec<[u32; 2]>,
        pub edge_ids: Vec<u32>,
        pub vertices: Vec<[f64; 3]>,
    }

    #[derive(Clone, Copy, Debug, Default)]
    pub struct CadMassProps {
        pub volume: f64,
        pub area: f64,
        pub centroid: [f64; 3],
        pub inertia: [f64; 6], // [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] about centroid, unit density
    }

    pub struct CadShape(i64);

    // SAFETY: The C++ side guards the handle registry with a mutex, tessellation with a mutex,
    // and stores error messages in thread_local storage.
    unsafe impl Send for CadShape {}
    unsafe impl Sync for CadShape {}

    impl Drop for CadShape {
        fn drop(&mut self) {
            unsafe { omp_cad_free(self.0) };
        }
    }

    fn last_error() -> String {
        unsafe { CStr::from_ptr(omp_cad_error()) }.to_string_lossy().into_owned()
    }

    fn wrap_handle(h: i64) -> Result<CadShape, String> {
        if h > 0 {
            Ok(CadShape(h))
        } else {
            let msg = last_error();
            Err(if msg.is_empty() { "OpenCASCADE operation failed".to_string() } else { msg })
        }
    }

    impl CadShape {
        pub fn from_file(path: &str) -> Result<Self, String> {
            let c = CString::new(path).map_err(|e| e.to_string())?;
            wrap_handle(unsafe { omp_cad_from_file(c.as_ptr()) })
        }

        pub fn from_brep_bytes(data: &[u8]) -> Result<Self, String> {
            let len = c_int::try_from(data.len()).map_err(|_| "BREP buffer too large".to_string())?;
            let ptr = if data.is_empty() { std::ptr::null() } else { data.as_ptr() };
            wrap_handle(unsafe { omp_cad_from_brep(ptr, len) })
        }

        pub fn to_brep_bytes(&self) -> Result<Vec<u8>, String> {
            let mut ptr: *mut u8 = std::ptr::null_mut();
            let mut len: c_int = 0;
            let rc = unsafe { omp_cad_to_brep(self.0, &mut ptr, &mut len) };
            if rc != 0 {
                return Err(last_error());
            }
            let out = if ptr.is_null() || len <= 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(ptr, len as usize) }.to_vec()
            };
            if !ptr.is_null() {
                unsafe { omp_cad_free_buf(ptr.cast()) };
            }
            Ok(out)
        }

        pub fn make_box(center: [f64; 3], size: [f64; 3], rot_deg: [f64; 3]) -> Result<Self, String> {
            wrap_handle(unsafe { omp_cad_box(center.as_ptr(), size.as_ptr(), rot_deg.as_ptr()) })
        }

        pub fn make_sphere(center: [f64; 3], r: f64) -> Result<Self, String> {
            wrap_handle(unsafe { omp_cad_sphere(center.as_ptr(), r) })
        }

        pub fn make_cylinder(a: [f64; 3], b: [f64; 3], r: f64) -> Result<Self, String> {
            wrap_handle(unsafe { omp_cad_cylinder(a.as_ptr(), b.as_ptr(), r) })
        }

        pub fn make_cone(a: [f64; 3], b: [f64; 3], ra: f64, rb: f64) -> Result<Self, String> {
            wrap_handle(unsafe { omp_cad_cone(a.as_ptr(), b.as_ptr(), ra, rb) })
        }

        pub fn make_torus(center: [f64; 3], axis: [f64; 3], major: f64, minor: f64) -> Result<Self, String> {
            wrap_handle(unsafe { omp_cad_torus(center.as_ptr(), axis.as_ptr(), major, minor) })
        }

        pub fn make_prism(
            poly2d: &[[f64; 2]],
            origin: [f64; 3],
            rot_deg: [f64; 3],
            dir: [f64; 3],
        ) -> Result<Self, String> {
            let npts = c_int::try_from(poly2d.len()).map_err(|_| "polygon too large".to_string())?;
            let ptr = if poly2d.is_empty() { std::ptr::null() } else { poly2d.as_ptr().cast::<f64>() };
            wrap_handle(unsafe { omp_cad_prism(ptr, npts, origin.as_ptr(), rot_deg.as_ptr(), dir.as_ptr()) })
        }

        pub fn make_revol(
            poly2d: &[[f64; 2]],
            origin: [f64; 3],
            rot_deg: [f64; 3],
            axis_origin: [f64; 3],
            axis_dir: [f64; 3],
            angle_deg: f64,
        ) -> Result<Self, String> {
            let npts = c_int::try_from(poly2d.len()).map_err(|_| "polygon too large".to_string())?;
            let ptr = if poly2d.is_empty() { std::ptr::null() } else { poly2d.as_ptr().cast::<f64>() };
            wrap_handle(unsafe {
                omp_cad_revol(
                    ptr,
                    npts,
                    origin.as_ptr(),
                    rot_deg.as_ptr(),
                    axis_origin.as_ptr(),
                    axis_dir.as_ptr(),
                    angle_deg,
                )
            })
        }

        pub fn transformed(&self, translate: [f64; 3], rot_deg: [f64; 3], scale: f64) -> Result<Self, String> {
            wrap_handle(unsafe { omp_cad_transform(self.0, translate.as_ptr(), rot_deg.as_ptr(), scale) })
        }

        pub fn boolean(&self, other: &Self, op: CadBoolOp) -> Result<Self, String> {
            wrap_handle(unsafe { omp_cad_boolean(self.0, other.0, op as c_int) })
        }

        pub fn fillet(&self, edge_ids: &[u32], radius: f64) -> Result<Self, String> {
            let n = c_int::try_from(edge_ids.len()).map_err(|_| "too many edges".to_string())?;
            let ptr = if edge_ids.is_empty() { std::ptr::null() } else { edge_ids.as_ptr().cast::<c_uint>() };
            wrap_handle(unsafe { omp_cad_fillet(self.0, ptr, n, radius) })
        }

        pub fn chamfer(&self, edge_ids: &[u32], dist: f64) -> Result<Self, String> {
            let n = c_int::try_from(edge_ids.len()).map_err(|_| "too many edges".to_string())?;
            let ptr = if edge_ids.is_empty() { std::ptr::null() } else { edge_ids.as_ptr().cast::<c_uint>() };
            wrap_handle(unsafe { omp_cad_chamfer(self.0, ptr, n, dist) })
        }

        pub fn tessellate(&self, deflection: f64) -> Result<CadTessellation, String> {
            let (mut nv, mut nt, mut nep, mut nes, mut nvert) = (0, 0, 0, 0, 0);
            let mesh =
                unsafe { omp_cad_tessellate(self.0, deflection, &mut nv, &mut nt, &mut nep, &mut nes, &mut nvert) };
            if mesh.is_null() {
                return Err(last_error());
            }
            let mut v = vec![0.0; nv.max(0) as usize * 3];
            let mut t = vec![0u32; nt.max(0) as usize * 3];
            let mut fids = vec![0u32; nt.max(0) as usize];
            let mut ep = vec![0.0; nep.max(0) as usize * 3];
            let mut es = vec![0u32; nes.max(0) as usize * 2];
            let mut eids = vec![0u32; nes.max(0) as usize];
            let mut verts = vec![0.0; nvert.max(0) as usize * 3];
            unsafe {
                omp_cad_mesh_get(
                    mesh,
                    v.as_mut_ptr(),
                    t.as_mut_ptr(),
                    fids.as_mut_ptr(),
                    ep.as_mut_ptr(),
                    es.as_mut_ptr(),
                    eids.as_mut_ptr(),
                    verts.as_mut_ptr(),
                );
                omp_cad_mesh_free(mesh);
            }
            Ok(CadTessellation {
                verts: v.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
                tris: t.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
                face_ids: fids,
                edge_pts: ep.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
                edge_segs: es.chunks_exact(2).map(|c| [c[0], c[1]]).collect(),
                edge_ids: eids,
                vertices: verts.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
            })
        }

        pub fn mass_props(&self) -> Result<CadMassProps, String> {
            let mut volume = 0.0;
            let mut area = 0.0;
            let mut centroid = [0.0; 3];
            let mut inertia = [0.0; 6];
            let rc = unsafe {
                omp_cad_mass_props(self.0, &mut volume, &mut area, centroid.as_mut_ptr(), inertia.as_mut_ptr())
            };
            if rc != 0 {
                return Err(last_error());
            }
            Ok(CadMassProps { volume, area, centroid, inertia })
        }
    }
}

/// True when the linear solver kind of `Sim::set_solver` is compiled in (PardisoMKL = 6,
/// MUMPS = 7 need Chrono built with those modules).
/// True if the bridge was built with Chrono::Multicore.
pub fn multicore_available() -> bool {
    unsafe { omp_multicore_available() != 0 }
}

pub fn solver_available(kind: i32) -> bool {
    unsafe { omp_solver_available(kind) != 0 }
}

/// Default collision envelope and margin of collision models created afterwards (a value of 0 keeps the default of the
/// contact method of the system just created; call it after the system is created).
pub fn set_collision_envelope(envelope: f64, margin: f64) {
    unsafe { omp_set_collision_envelope(envelope, margin) }
}

/// The default collision envelope and margin now in force: (envelope, margin).
pub fn collision_envelope() -> (f64, f64) {
    let mut o = [0.0f64; 2];
    unsafe { omp_get_collision_envelope(o.as_mut_ptr()) };
    (o[0], o[1])
}

impl Sim {
    /// Multi-ply composite laminate shell part (codes 20..=24).
    /// Each ply slice in `plies_flat` has `stride` (>= 13, up to 15) doubles.
    /// Returns `(first_node, node_count, part_id)`.
    pub fn fe_shell_laminate_add(
        &mut self,
        mesh: i32,
        code: i32,
        xyz: &[f64],
        dirs: Option<&[f64]>,
        boundary: Option<&[i32]>,
        conn: &[i32],
        npe: usize,
        plies_flat: &[f64],
        stride: usize,
        z_ref_from_bottom: Option<f64>,
    ) -> R<(i32, i32, i32)> {
        if self.is_inert() {
            return Err("fe_shell_laminate_add requires an active Chrono system".into());
        }
        let mut first = 0;
        let mut part = 0;
        let nn = (xyz.len() / 3) as c_int;
        let ne = (conn.len() / npe.max(1)) as c_int;
        let nplies = (plies_flat.len() / stride.max(1)) as c_int;
        let (z_mode, z_val) = match z_ref_from_bottom {
            Some(z) => (1, z),
            None => (0, 0.0),
        };
        let r = unsafe {
            omp_fe_shell_laminate_add(
                self.p,
                mesh,
                code,
                xyz.as_ptr(),
                nn,
                dirs.map(|d| d.as_ptr()).unwrap_or(std::ptr::null()),
                boundary.map(|b| b.as_ptr()).unwrap_or(std::ptr::null()),
                conn.as_ptr(),
                ne,
                npe as c_int,
                plies_flat.as_ptr(),
                nplies,
                stride as c_int,
                z_mode,
                z_val,
                &mut first,
                &mut part,
            )
        };
        self.check(r).map(|n| (first, n, part))
    }

    pub fn fe_shell_num_layers(&self, part: i32) -> i32 {
        if self.is_inert() {
            return 0;
        }
        unsafe { omp_fe_shell_num_layers(self.p, part) }
    }

    pub fn set_explicit_integrator(&mut self, ty: i32, diagonal_lumping: bool, ck: f64, cr: f64) -> R<()> {
        if self.is_inert() {
            return Ok(());
        }
        let r = unsafe { omp_set_explicit_integrator(self.p, ty, diagonal_lumping as c_int, ck, cr) };
        self.check(r).map(|_| ())
    }

    pub fn tdpf_create(&mut self, h5_path: &str, step_size: f64) -> R<()> {
        if self.is_inert() {
            return Err("tdpf_create requires an active Chrono system".into());
        }
        let c = CString::new(h5_path).map_err(|e| e.to_string())?;
        self.check(unsafe { omp_tdpf_create(self.p, c.as_ptr(), step_size) }).map(|_| ())
    }

    pub fn tdpf_add_body(&mut self, body_id: i32, hydro_name: &str, ref_pt: Option<[f64; 3]>) -> R<i32> {
        if self.is_inert() {
            return Err("tdpf_add_body requires an active Chrono system".into());
        }
        let c = CString::new(hydro_name).map_err(|e| e.to_string())?;
        let rp = ref_pt.as_ref().map(|p| p.as_ptr()).unwrap_or(std::ptr::null());
        self.check(unsafe { omp_tdpf_add_body(self.p, body_id, c.as_ptr(), rp) })
    }

    pub fn tdpf_set_waves(
        &mut self,
        wave_type: i32,
        amp_or_hs: f64,
        period_or_tp: f64,
        dir_deg: f64,
        gamma: f64,
        depth: f64,
        ramp_s: f64,
        n_omega: i32,
        seed: i32,
    ) -> R<()> {
        if self.is_inert() {
            return Err("tdpf_set_waves requires an active Chrono system".into());
        }
        let r = unsafe {
            omp_tdpf_set_waves(self.p, wave_type, amp_or_hs, period_or_tp, dir_deg, gamma, depth, ramp_s, n_omega, seed)
        };
        self.check(r).map(|_| ())
    }

    pub fn tdpf_set_radiation(&mut self, method: i32, trunc_s: f64) -> R<()> {
        if self.is_inert() {
            return Err("tdpf_set_radiation requires an active Chrono system".into());
        }
        self.check(unsafe { omp_tdpf_set_radiation(self.p, method, trunc_s) }).map(|_| ())
    }

    pub fn tdpf_initialize(&mut self) -> R<()> {
        if self.is_inert() {
            return Err("tdpf_initialize requires an active Chrono system".into());
        }
        self.check(unsafe { omp_tdpf_initialize(self.p) }).map(|_| ())
    }

    pub fn tdpf_step(&mut self, dt: f64) -> R<()> {
        if self.is_inert() {
            return Err("tdpf_step requires an active Chrono system".into());
        }
        self.check(unsafe { omp_tdpf_step(self.p, dt) }).map(|_| ())?;
        self.accumulate_chrono_step_timers(dt);
        Ok(())
    }

    pub fn tdpf_body_force(&self, idx: i32) -> R<[f64; 6]> {
        if self.is_inert() {
            return Ok([0.0; 6]);
        }
        let mut out = [0.0; 6];
        let r = unsafe { omp_tdpf_body_force(self.p, idx, out.as_mut_ptr()) };
        self.check(r).map(|_| out)
    }

    pub fn tdpf_wave_elevation(&self, x: f64, y: f64) -> f64 {
        if self.is_inert() {
            return 0.0;
        }
        unsafe { omp_tdpf_wave_elevation(self.p, x, y) }
    }

    pub fn tdpf_wave_velocity(&self, x: f64, y: f64, z: f64) -> R<[f64; 3]> {
        if self.is_inert() {
            return Ok([0.0; 3]);
        }
        let mut out = [0.0; 3];
        let r = unsafe { omp_tdpf_wave_velocity(self.p, x, y, z, out.as_mut_ptr()) };
        self.check(r).map(|_| out)
    }

    pub fn sensor_manager_init(&mut self, max_engines: i32, verbose: bool) -> R<()> {
        if self.is_inert() {
            return Err("sensor_manager_init requires an active Chrono system".into());
        }
        self.check(unsafe { omp_sensor_manager_init(self.p, max_engines, verbose as c_int) }).map(|_| ())
    }

    pub fn sensor_add_point_light(&mut self, pos: [f64; 3], color: [f64; 3], max_range: f64) -> R<()> {
        if self.is_inert() {
            return Err("sensor_add_point_light requires an active Chrono system".into());
        }
        self.check(unsafe { omp_sensor_add_point_light(self.p, pos.as_ptr(), color.as_ptr(), max_range) }).map(|_| ())
    }

    pub fn sensor_add_camera(
        &mut self,
        body_id: i32,
        rate: f32,
        offset_pos: [f64; 3],
        offset_quat: [f64; 4],
        width: i32,
        height: i32,
        hfov_rad: f32,
        depth_mode: bool,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("sensor_add_camera requires an active Chrono system".into());
        }
        let r = unsafe {
            omp_sensor_add_camera(
                self.p,
                body_id,
                rate,
                offset_pos.as_ptr(),
                offset_quat.as_ptr(),
                width,
                height,
                hfov_rad,
                depth_mode as c_int,
            )
        };
        self.check(r)
    }

    pub fn sensor_add_lidar(
        &mut self,
        body_id: i32,
        rate: f32,
        offset_pos: [f64; 3],
        offset_quat: [f64; 4],
        h_samples: i32,
        v_channels: i32,
        hfov_rad: f32,
        max_vert_rad: f32,
        min_vert_rad: f32,
        max_dist: f32,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("sensor_add_lidar requires an active Chrono system".into());
        }
        let r = unsafe {
            omp_sensor_add_lidar(
                self.p,
                body_id,
                rate,
                offset_pos.as_ptr(),
                offset_quat.as_ptr(),
                h_samples,
                v_channels,
                hfov_rad,
                max_vert_rad,
                min_vert_rad,
                max_dist,
            )
        };
        self.check(r)
    }

    pub fn sensor_add_radar(
        &mut self,
        body_id: i32,
        rate: f32,
        offset_pos: [f64; 3],
        offset_quat: [f64; 4],
        h_samples: i32,
        v_samples: i32,
        hfov_rad: f32,
        vfov_rad: f32,
        max_dist: f32,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("sensor_add_radar requires an active Chrono system".into());
        }
        let r = unsafe {
            omp_sensor_add_radar(
                self.p,
                body_id,
                rate,
                offset_pos.as_ptr(),
                offset_quat.as_ptr(),
                h_samples,
                v_samples,
                hfov_rad,
                vfov_rad,
                max_dist,
            )
        };
        self.check(r)
    }

    pub fn sensor_add_imu(
        &mut self,
        kind: i32,
        body_id: i32,
        rate: f32,
        offset_pos: [f64; 3],
        offset_quat: [f64; 4],
        noise_stdev: Option<[f64; 3]>,
        gps_ref: Option<[f64; 3]>,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("sensor_add_imu requires an active Chrono system".into());
        }
        let r = unsafe {
            omp_sensor_add_imu(
                self.p,
                kind,
                body_id,
                rate,
                offset_pos.as_ptr(),
                offset_quat.as_ptr(),
                noise_stdev.as_ref().map(|v| v.as_ptr()).unwrap_or(std::ptr::null()),
                gps_ref.as_ref().map(|v| v.as_ptr()).unwrap_or(std::ptr::null()),
            )
        };
        self.check(r)
    }

    pub fn sensor_add_gps(
        &mut self,
        body_id: i32,
        rate: f32,
        offset_pos: [f64; 3],
        offset_quat: [f64; 4],
        gps_ref: [f64; 3],
        noise_stdev: Option<[f64; 3]>,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("sensor_add_gps requires an active Chrono system".into());
        }
        let r = unsafe {
            omp_sensor_add_gps(
                self.p,
                body_id,
                rate,
                offset_pos.as_ptr(),
                offset_quat.as_ptr(),
                gps_ref.as_ptr(),
                noise_stdev.as_ref().map(|v| v.as_ptr()).unwrap_or(std::ptr::null()),
            )
        };
        self.check(r)
    }

    pub fn sensor_update(&mut self) -> R<()> {
        if self.is_inert() {
            return Ok(());
        }
        self.check(unsafe { omp_sensor_update(self.p) }).map(|_| ())
    }

    pub fn sensor_get_camera_summary(&self, sid: i32) -> R<Option<[f64; 8]>> {
        if self.is_inert() {
            return Ok(None);
        }
        let mut out = [0.0; 8];
        let r = unsafe { omp_sensor_get_camera_summary(self.p, sid, out.as_mut_ptr()) };
        self.check(r).map(|v| if v == 0 { None } else { Some(out) })
    }

    pub fn sensor_get_camera_rgba(&self, sid: i32, max_bytes: usize) -> R<Option<(u32, u32, f64, Vec<u8>)>> {
        if self.is_inert() {
            return Ok(None);
        }
        let mut buf = vec![0u8; max_bytes];
        let (mut w, mut h, mut ts) = (0 as c_int, 0 as c_int, f64::NAN);
        let n = self.check(unsafe {
            omp_sensor_get_camera_rgba(self.p, sid, buf.as_mut_ptr(), max_bytes as c_int, &mut w, &mut h, &mut ts)
        })?;
        if n == 0 || w <= 0 || h <= 0 {
            return Ok(None);
        }
        buf.truncate(n as usize);
        Ok(Some((w as u32, h as u32, ts, buf)))
    }

    pub fn sensor_get_camera_depth(&self, sid: i32, max_pixels: usize) -> R<Option<(u32, u32, f64, Vec<f32>)>> {
        if self.is_inert() {
            return Ok(None);
        }
        let mut buf = vec![0.0f32; max_pixels];
        let (mut w, mut h, mut ts) = (0 as c_int, 0 as c_int, f64::NAN);
        let n = self.check(unsafe {
            omp_sensor_get_camera_depth(self.p, sid, buf.as_mut_ptr(), max_pixels as c_int, &mut w, &mut h, &mut ts)
        })?;
        if n == 0 || w <= 0 || h <= 0 {
            return Ok(None);
        }
        buf.truncate(n as usize);
        Ok(Some((w as u32, h as u32, ts, buf)))
    }

    pub fn sensor_get_imu(&self, sid: i32) -> R<Option<[f64; 4]>> {
        if self.is_inert() {
            return Ok(None);
        }
        let mut out = [0.0; 4];
        let r = unsafe { omp_sensor_get_imu(self.p, sid, out.as_mut_ptr()) };
        self.check(r).map(|v| if v == 0 { None } else { Some(out) })
    }

    pub fn sensor_get_gps(&self, sid: i32) -> R<Option<[f64; 4]>> {
        if self.is_inert() {
            return Ok(None);
        }
        let mut out = [0.0; 4];
        let r = unsafe { omp_sensor_get_gps(self.p, sid, out.as_mut_ptr()) };
        self.check(r).map(|v| if v == 0 { None } else { Some(out) })
    }

    pub fn sensor_get_lidar(&self, sid: i32, max_pts: usize) -> R<(Vec<[f32; 4]>, f64)> {
        if self.is_inert() {
            return Ok((Vec::new(), f64::NAN));
        }
        let mut buf = vec![0.0f32; max_pts * 4];
        let mut ts = f64::NAN;
        let n =
            self.check(unsafe { omp_sensor_get_lidar(self.p, sid, buf.as_mut_ptr(), max_pts as c_int, &mut ts) })?;
        let pts = buf[..n as usize * 4].chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
        Ok((pts, ts))
    }

    /// Latest LiDAR scan buffer timestamp without copying the point cloud (`f64::NAN` if no scan yet).
    pub fn sensor_get_lidar_ts(&self, sid: i32) -> R<f64> {
        if self.is_inert() {
            return Ok(f64::NAN);
        }
        let mut ts = f64::NAN;
        self.check(unsafe { omp_sensor_get_lidar_ts(self.p, sid, &mut ts) })?;
        Ok(ts)
    }

    /// Detections of the last radar scan (x, y, z [m] in the sensor frame, velocity relative to the sensor [m/s],
    /// amplitude, object id) and the time stamp of the scan; the time stamp is NaN while there is no scan yet.
    pub fn sensor_get_radar(&self, sid: i32, max_targets: usize) -> R<(Vec<[f32; 8]>, f64)> {
        if self.is_inert() {
            return Ok((Vec::new(), f64::NAN));
        }
        let mut buf = vec![0.0f32; max_targets * 8];
        let mut ts = f64::NAN;
        let n =
            self.check(unsafe { omp_sensor_get_radar(self.p, sid, buf.as_mut_ptr(), max_targets as c_int, &mut ts) })?;
        let targets =
            buf[..n as usize * 8].chunks_exact(8).map(|c| [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]).collect();
        Ok((targets, ts))
    }
}

pub fn tdpf_available() -> bool {
    unsafe { omp_tdpf_available() != 0 }
}
pub fn sensor_available() -> i32 {
    unsafe { omp_sensor_available() }
}
/// Reports whether the Chrono::FMI C++ bridge is available (always `false`; use pure-Rust `omp_core::fmu_import`).
pub fn fmi_available() -> bool {
    false
}

/// Toggle single-threaded execution for Apple Accelerate BLAS (no-op on other platforms).
pub fn set_blas_single_threaded(single: bool) {
    // SAFETY: `omp_set_blas_single_threaded` is a process-global C entry point taking a plain `c_int` flag.
    unsafe { omp_set_blas_single_threaded(single as c_int) }
}

/// Ensures `exec::BlasSingleThreadGuard` forwards to the Chrono/Accelerate bridge hook.
pub(crate) fn ensure_exec_blas_hook() {
    crate::exec::register_blas_single_threaded_hook(set_blas_single_threaded);
}

impl Sim {
    /// Apply Hapke photometric BRDF parameters to every visual material on `body_id`.
    /// `theta_p_deg` is the effective macroscopic roughness angle in degrees.
    #[allow(clippy::too_many_arguments)]
    pub fn visual_set_hapke(
        &mut self,
        body_id: i32,
        w: f32,
        b: f32,
        c: f32,
        b_s0: f32,
        h_s: f32,
        phi: f32,
        theta_p_deg: f32,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("visual_set_hapke requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a valid live `OmpSim*`; all remaining arguments are plain scalar values.
        let r = unsafe { omp_visual_set_hapke(self.p, body_id, w, b, c, b_s0, h_s, phi, theta_p_deg) };
        self.check(r)
    }

    /// Add a Chrono::Sensor `ChPhysCameraSensor` attached to `body_id` (requires OptiX backend).
    #[allow(clippy::too_many_arguments)]
    pub fn sensor_add_phys_camera(
        &mut self,
        body_id: i32,
        rate: f32,
        offset_pos: [f64; 3],
        offset_quat: [f64; 4],
        width: i32,
        height: i32,
        supersample: i32,
        gamma: f32,
    ) -> R<i32> {
        if self.is_inert() {
            return Err("sensor_add_phys_camera requires an active Chrono system".into());
        }
        // SAFETY: `self.p` is a valid live `OmpSim*`; `offset_pos` (`[f64; 3]`) and `offset_quat` (`[f64; 4]`) stay valid during the synchronous call.
        let r = unsafe {
            omp_sensor_add_phys_camera(
                self.p,
                body_id,
                rate,
                offset_pos.as_ptr(),
                offset_quat.as_ptr(),
                width,
                height,
                supersample,
                gamma,
            )
        };
        self.check(r)
    }
}

pub fn shell_plasticity_eval(
    kind: i32,
    e: f64,
    nu: f64,
    sigma_y: f64,
    h: f64,
    thickness: f64,
    theta_deg: f64,
    strain: [f64; 6],
) -> Result<(bool, [f64; 6], f64), String> {
    let mut stress = [0.0; 6];
    let mut eq_p = 0.0;
    let r = unsafe {
        omp_fe_shell_plasticity_eval(
            kind,
            e,
            nu,
            sigma_y,
            h,
            thickness,
            theta_deg,
            strain.as_ptr(),
            stress.as_mut_ptr(),
            &mut eq_p,
        )
    };
    if r < 0 { Err("shell plasticity evaluation failed".to_string()) } else { Ok((r > 0, stress, eq_p)) }
}

/// Retired Chrono::FMI handle stub. Use pure-Rust [`crate::fmu_import`] for Co-Simulation FMU 2.0 / 3.0 loading.
pub struct FmiInstance(());

impl FmiInstance {
    const UNAVAILABLE: &'static str =
        "Chrono::FMI C++ bridge was removed; use pure-Rust omp_core::fmu_import instead";

    pub fn load(
        _sim: Option<&mut Sim>,
        _instance_name: &str,
        _fmu_path: &str,
        _unpack_dir: &str,
    ) -> Result<Self, String> {
        Err(Self::UNAVAILABLE.to_string())
    }

    pub fn set_param_real(&mut self, _name: &str, _val: f64) -> Result<(), String> {
        Err(Self::UNAVAILABLE.to_string())
    }

    pub fn set_initial_state(&mut self, _name: &str, _val: f64) -> Result<(), String> {
        Err(Self::UNAVAILABLE.to_string())
    }

    pub fn initialize(&mut self) -> Result<(), String> {
        Err(Self::UNAVAILABLE.to_string())
    }

    pub fn set_real(&mut self, _name: &str, _val: f64) -> Result<(), String> {
        Err(Self::UNAVAILABLE.to_string())
    }

    pub fn get_real(&self, _name: &str) -> Result<f64, String> {
        Err(Self::UNAVAILABLE.to_string())
    }

    pub fn step(&mut self, _dt: f64) -> Result<(), String> {
        Err(Self::UNAVAILABLE.to_string())
    }

    pub fn states(&self) -> Vec<f64> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    #[test]
    fn cancel_arc_and_clear_cancel() {
        let mut sim = Sim::new(false).expect("create SMC sim");
        let flag = Arc::new(AtomicBool::new(false));
        assert_eq!(Arc::strong_count(&flag), 1);

        sim.set_cancel_arc(Some(Arc::clone(&flag)));
        assert_eq!(Arc::strong_count(&flag), 2, "Sim must hold its own Arc clone");

        // Replacing with a new Arc drops the previous one safely after detaching its pointer.
        let flag2 = Arc::new(AtomicBool::new(true));
        sim.set_cancel_arc(Some(Arc::clone(&flag2)));
        assert_eq!(Arc::strong_count(&flag), 1);
        assert_eq!(Arc::strong_count(&flag2), 2);

        // Clearing releases the held Arc and nulls the bridge pointer.
        sim.clear_cancel();
        assert_eq!(Arc::strong_count(&flag2), 1);

        // Re-installing and dropping Sim releases the Arc before omp_destroy runs.
        flag.store(true, Ordering::Relaxed);
        sim.set_cancel_arc(Some(Arc::clone(&flag)));
        assert_eq!(Arc::strong_count(&flag), 2);
        drop(sim);
        assert_eq!(Arc::strong_count(&flag), 1);
    }

    #[test]
    fn bodies_get_batch_matches_body_get() {
        let mut sim = Sim::new(false).expect("create SMC sim");
        sim.set_gravity([0.0, 0.0, -9.81]);

        let b_box = sim
            .body_add(&BodySpec {
                shape: 0,
                dims: [0.2, 0.3, 0.4],
                pos: [0.0, 0.0, 1.0],
                vel: [0.5, -0.2, 0.0],
                angvel: [0.1, 0.2, 0.3],
                ..BodySpec::default()
            })
            .expect("add box");
        let b_sph = sim
            .body_add(&BodySpec {
                shape: 1,
                dims: [0.15, 0.0, 0.0],
                pos: [1.0, 2.0, 3.0],
                vel: [-0.3, 0.4, 0.1],
                ..BodySpec::default()
            })
            .expect("add sphere");
        // Shape 8 (cone) constructs a ChBodyAuxRef so both ChBody and ChBodyAuxRef paths are covered.
        let b_cone = sim
            .body_add(&BodySpec {
                shape: 8,
                dims: [0.1, 0.3, 2.0],
                pos: [-1.0, 0.5, 2.0],
                vel: [0.2, 0.1, -0.1],
                angvel: [0.4, -0.3, 0.2],
                ..BodySpec::default()
            })
            .expect("add cone");

        for _ in 0..5 {
            sim.step(0.005).expect("step");
        }

        let ids = [b_box, b_sph, b_cone, -1];
        let mut batch = [[0.0f64; 16]; 4];
        sim.bodies_get_batch(&ids, &mut batch).expect("bodies_get_batch");

        for (i, &id) in ids.iter().enumerate() {
            let single = sim.body_get(id);
            for k in 0..16 {
                assert!(
                    (batch[i][k] - single[k]).abs() <= 1e-15,
                    "mismatch for body {id} channel {k}: batch={} vs single={}",
                    batch[i][k],
                    single[k]
                );
            }
        }

        // Empty slice succeeds; undersized buffer and out-of-range id return Err.
        sim.bodies_get_batch(&[], &mut []).expect("empty batch");
        assert!(sim.bodies_get_batch(&ids, &mut batch[..2]).is_err());
        let mut bad = [[0.0f64; 16]; 1];
        assert!(sim.bodies_get_batch(&[999], &mut bad).is_err());
    }

    #[test]
    fn num_contacts_tracks_active_contacts() {
        let mut sim = Sim::new(false).expect("create SMC sim");
        sim.set_gravity([0.0, 0.0, -9.81]);

        sim.body_add(&BodySpec {
            shape: 0,
            dims: [4.0, 4.0, 0.2],
            pos: [0.0, 0.0, -0.1],
            fixed: true,
            collide: true,
            ..BodySpec::default()
        })
        .expect("add floor");
        sim.body_add(&BodySpec {
            shape: 1,
            dims: [0.1, 0.0, 0.0],
            pos: [0.0, 0.0, 0.15],
            collide: true,
            ..BodySpec::default()
        })
        .expect("add sphere");

        // Initially separated (0.05 m clearance): zero contacts.
        sim.step(0.001).expect("initial step");
        assert_eq!(sim.num_contacts(), 0);

        // After falling under gravity onto the floor, active contacts appear.
        let mut saw_contact = false;
        for _ in 0..150 {
            sim.step(0.002).expect("step");
            if sim.num_contacts() > 0 {
                saw_contact = true;
                break;
            }
        }
        assert!(saw_contact, "expected num_contacts() > 0 after sphere hits floor");
    }

    #[test]
    fn collision_envelope_isolated_per_sim() {
        let mut sim_nsc = Sim::new(true).expect("create NSC sim");
        sim_nsc.set_collision_envelope(0.004, 0.003);

        // Creating an SMC system afterwards invokes ChSystemSMC() which overwrites Chrono's static global
        // default envelope to 0; per-OmpSys storage must keep sim_nsc completely unaffected.
        let mut sim_smc = Sim::new(false).expect("create SMC sim");
        sim_smc.set_collision_envelope(0.0, 0.0);

        let mut sim_nsc_other = Sim::new(true).expect("create second NSC sim");
        sim_nsc_other.set_collision_envelope(0.015, 0.002);

        let (e1, m1) = sim_nsc.collision_envelope();
        let (e2, m2) = sim_smc.collision_envelope();
        let (e3, m3) = sim_nsc_other.collision_envelope();
        assert!((e1 - 0.004).abs() < 1e-12 && (m1 - 0.003).abs() < 1e-12, "sim_nsc: ({e1}, {m1})");
        assert!(e2.abs() < 1e-12 && (m2 - 0.01).abs() < 1e-12, "sim_smc: ({e2}, {m2})");
        assert!((e3 - 0.015).abs() < 1e-12 && (m3 - 0.002).abs() < 1e-12, "sim_nsc_other: ({e3}, {m3})");

        let spec =
            BodySpec { shape: 0, dims: [0.2, 0.2, 0.2], pos: [0.0, 0.0, 0.2], collide: true, ..BodySpec::default() };
        let b1 = sim_nsc.body_add(&spec).expect("box in sim_nsc");
        let b2 = sim_smc.body_add(&spec).expect("box in sim_smc");
        let b3 = sim_nsc_other.body_add(&spec).expect("box in sim_nsc_other");

        let c1 = sim_nsc.body_collision(b1);
        let c2 = sim_smc.body_collision(b2);
        let c3 = sim_nsc_other.body_collision(b3);

        // sim_nsc must keep its explicit (0.004, 0.003) despite sim_smc and sim_nsc_other created in between.
        assert!((c1[0] - 0.004).abs() < 1e-6 && (c1[1] - 0.003).abs() < 1e-6, "sim_nsc body_collision: {c1:?}");
        // sim_smc has automatic margin min(0.01, max(0.02 * 0.1, 1e-4)) = 0.002 and envelope 0.0.
        assert!(c2[0].abs() < 1e-6 && (c2[1] - 0.002).abs() < 1e-6, "sim_smc body_collision: {c2:?}");
        // sim_nsc_other keeps its own explicit (0.015, 0.002).
        assert!((c3[0] - 0.015).abs() < 1e-6 && (c3[1] - 0.002).abs() < 1e-6, "sim_nsc_other body_collision: {c3:?}");
    }

    #[test]
    fn inert_sim_never_touches_ffi_and_supports_clock_and_functions() {
        let mut sim = Sim::inert();
        assert!(sim.is_inert());
        assert!(sim.is_pure_clock());
        sim.set_pure_clock(false);
        assert!(sim.is_pure_clock(), "inert Sim must stay on the pure-Rust clock");

        sim.set_gravity([0.0, 0.0, -9.81]);
        sim.set_solver(0);
        sim.set_integrator(0, 10, 1e-6);
        sim.set_contact(false, 0);
        sim.set_collision_envelope(0.01, 0.005);
        assert_eq!(sim.collision_envelope(), (0.0, 0.0));
        assert!(!sim.is_multicore());

        sim.initialize().expect("inert initialize");
        assert_eq!(sim.num_coords().expect("inert num_coords"), (0, 0, 0));
        assert_eq!(sim.node_count(), 0);
        assert_eq!(sim.num_contacts(), 0);
        assert!(sim.contacts(32).is_empty());
        assert_eq!(sim.energy(), [0.0; 4]);
        assert_eq!(sim.solver_stats(), [0.0; 5]);
        assert_eq!(sim.max_violation(), 0.0);
        assert_eq!(sim.lu_stats(), (0, 0));
        assert!(!sim.can_hibernate_mech());
        assert_eq!(sim.activity_probe().n_contacts, 0);

        sim.step(0.01).expect("inert step");
        assert!((sim.time() - 0.01).abs() < 1e-15);
        sim.state_save().expect("inert state_save");
        sim.step(0.02).expect("inert step 2");
        assert!((sim.time() - 0.03).abs() < 1e-15);
        sim.state_restore().expect("inert state_restore");
        assert!((sim.time() - 0.01).abs() < 1e-15);

        let f0 = sim.function(0, &[42.0]).expect("inert const fn");
        assert_eq!(sim.function_eval(f0, 0.0), 42.0);
        sim.function_set_const(f0, -3.5);
        assert_eq!(sim.function_eval(f0, 1.0), -3.5);

        let fl = sim.function_wrap_live(f0).expect("inert wrap live");
        assert_eq!(sim.function_eval(fl, 1.0), -3.5);
        sim.function_set_override(fl, true, 9.25, 1.5);
        assert_eq!(sim.function_eval(fl, 1.0), 9.25);
        assert_eq!(sim.function_der(fl, 1.0), 1.5);
        sim.function_set_override(fl, false, 0.0, 0.0);
        assert_eq!(sim.function_eval(fl, 1.0), -3.5);

        assert!(sim.body_add(&BodySpec::default()).is_err());
        assert_eq!(sim.shaft_add(1.0, 0.0, 0.0, false).expect("inert dummy shaft"), 0);
        assert_eq!(sim.shaft_get(0), [0.0; 3]);

        let flag = Arc::new(AtomicBool::new(false));
        sim.set_cancel_arc(Some(Arc::clone(&flag)));
        sim.clear_cancel();
        assert_eq!(Arc::strong_count(&flag), 1);
        drop(sim);
    }
}
