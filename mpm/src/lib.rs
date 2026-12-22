//! Moving Least Squares Material Point Method (MLS-MPM / APIC) solver (`omp-mpm`).
//!
//! Built on CubeCL `0.11.4` (`wgpu` Metal/Vulkan/DX12 + CUDA) with an exact `f64` Rayon CPU
//! reference backend. Formulations follow open peer-reviewed literature:
//! - Y. Hu et al., "A Moving Least Squares Material Point Method with Displacement
//!   Discontinuity and Two-Way Rigid Body Coupling," ACM Trans. Graph. 37(4), 2018 (SIGGRAPH).
//! - G. Klar et al., "Drucker-Prager Elastoplasticity for Sand Animation,"
//!   ACM Trans. Graph. 35(4), 2016 (SIGGRAPH).
//! - A. Stomakhin et al., "A Material Point Method for Snow Simulation,"
//!   ACM Trans. Graph. 32(4), 2013 (SIGGRAPH).
//! - A. McAdams et al., "Computing the Singular Value Decomposition of 3x3 Matrices with
//!   Minimal Branching and Elementary Floating Point Operations," UW-Madison TR1690, 2011.

pub mod cpu;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
pub mod gpu_rt;
pub mod materials;
pub mod protocol;
#[cfg(feature = "gpu")]
pub mod selftest;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(feature = "gpu")]
fn print_usage() {
    println!(
        "omp-mpm {} (OpenMultiPhysics MLS-MPM Continuum & Granular Engine)\n\
         \n\
         USAGE:\n\
         \tomp-mpm [OPTIONS]\n\
         \n\
         Without options, runs the JSON-line stdin/stdout co-simulation loop \
         (commands: hello, init, step, particles, get_particles, quit).\n\
         \n\
         OPTIONS:\n\
         \t--info              Print active CubeCL compute runtimes and devices\n\
         \t--selftest          Run 3D Drucker-Prager sand slump check on CPU and GPU(s)\n\
         \t--require-device    With --selftest, fail if no GPU compute device is found\n\
         \t--version           Print version information and exit\n\
         \t-h, --help          Print this help message and exit",
        VERSION
    );
}

/// Shared CLI entry point used by both the standalone `omp-mpm` executable and the unified
/// multi-call `omp-gpu` helper (`omp-gpu mpm ...`).
#[cfg(feature = "gpu")]
pub fn run_cli(args: &[String]) -> std::process::ExitCode {
    use std::io::ErrorKind;
    use std::process::ExitCode;

    crate::gpu_rt::init_cubecl_cache();

    let mut info = false;
    let mut selftest = false;
    let mut require_device = false;

    for arg in args {
        match arg.as_str() {
            "--info" => info = true,
            "--selftest" => selftest = true,
            "--require-device" => require_device = true,
            "--version" | "-V" => {
                println!("omp-mpm {VERSION}");
                return ExitCode::SUCCESS;
            }
            "--help" | "-h" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("omp-mpm: unknown option '{other}'");
                print_usage();
                return ExitCode::from(2);
            }
        }
    }

    if require_device && !selftest {
        eprintln!("omp-mpm: --require-device must be paired with --selftest");
        return ExitCode::from(2);
    }

    if info {
        return match crate::selftest::print_info() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("omp-mpm --info failed: {err}");
                ExitCode::FAILURE
            }
        };
    }

    if selftest {
        return match crate::selftest::run_selftest(require_device) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("omp-mpm --selftest failed: {err}");
                ExitCode::FAILURE
            }
        };
    }

    match crate::protocol::run_stdio_loop() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) if err.kind() == ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("omp-mpm I/O error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use crate::cpu::MpmCpuEngine;
    use crate::materials::{
        MaterialKind, MeshSdfGrid, MpmParams, RigidBodyKind, RigidBodyState, SolverMode, advance_quat_f64, cross_f64,
        mat3_det_f64, qrot_f64, svd3_f64, u_diag_vt_f64,
    };
    use crate::protocol::run_loop;

    fn base_params(material: MaterialKind) -> MpmParams {
        MpmParams {
            material,
            box_min: [0.0, 0.0, 0.0],
            box_max: [1.0, 1.0, 1.0],
            seed_min: [0.3, 0.3, 0.3],
            seed_max: [0.7, 0.7, 0.7],
            dx: 0.08,
            rho: 1000.0,
            young: 5.0e4,
            nu: 0.3,
            friction_angle: 30.0,
            hardening: 10.0,
            viscosity: 1.0,
            wall_friction: 0.0,
            side_wall_friction: -1.0,
            ppc: 8,
            cfl: 0.4,
            gravity: [0.0, 0.0, -9.81],
            init_vel: [0.0, 0.0, 0.0],
            solver_mode: SolverMode::Explicit,
        }
    }

    #[test]
    fn svd3_accuracy_and_orthogonality() {
        let samples = [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, -1.5]],
            [[1.2, -0.4, 0.7], [0.3, 0.9, -1.1], [-0.5, 0.2, 1.4]],
            [[100.0, -2.0, 0.1], [0.5, 1.0, -0.2], [0.01, 0.02, 1.0e-3]],
        ];
        for f in samples {
            let (u, sig, v) = svd3_f64(f);
            let rec = u_diag_vt_f64(u, sig, v);
            let mut err2 = 0.0;
            let mut fn2 = 0.0;
            for r in 0..3 {
                for c in 0..3 {
                    let d = f[r][c] - rec[r][c];
                    err2 += d * d;
                    fn2 += f[r][c] * f[r][c];
                }
            }
            let rel = err2.sqrt() / fn2.sqrt().max(1.0);
            assert!(rel < 1e-12, "SVD reconstruction error {rel}");
            assert!((mat3_det_f64(u) - 1.0).abs() < 1e-12);
            assert!((mat3_det_f64(v) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn mass_conservation_below_1e12() {
        let mut p = base_params(MaterialKind::SoftSolid);
        p.box_max = [1.0, 1.0, 2.0];
        p.seed_min = [0.3, 0.3, 1.2];
        p.seed_max = [0.7, 0.7, 1.6];
        p.dx = 0.1;
        let mut sim = MpmCpuEngine::new(p).unwrap();
        let m0 = sim.total_mass;
        let mut max_p2g_err = 0.0_f64;
        for _ in 0..200 {
            let p2g_m = sim.step_sub(2e-4, &[], &mut []);
            max_p2g_err = max_p2g_err.max((p2g_m - m0).abs() / m0);
        }
        let st = sim.stats(200);
        let total_err = (st.total_mass - m0).abs() / m0;
        assert!(max_p2g_err < 1e-12, "P2G mass error {max_p2g_err}");
        assert!(total_err < 1e-12, "total mass error {total_err}");
    }

    #[test]
    fn free_fall_momentum_conservation() {
        let mut p = base_params(MaterialKind::Sand);
        p.box_max = [1.0, 1.0, 2.0];
        p.seed_min = [0.3, 0.3, 1.2];
        p.seed_max = [0.7, 0.7, 1.6];
        p.dx = 0.1;
        let mut sim = MpmCpuEngine::new(p).unwrap();
        let m0 = sim.total_mass;
        let z0 = sim.stats(0).com[2];
        let dt = 2e-4;
        let n_steps = 400;
        for step in 1..=n_steps {
            sim.step_sub(dt, &[], &mut []);
            let t = step as f64 * dt;
            let mut mom = [0.0; 3];
            for (vi, &mi) in sim.v.iter().zip(sim.m.iter()) {
                mom[0] += mi * vi[0];
                mom[1] += mi * vi[1];
                mom[2] += mi * vi[2];
            }
            let exact_pz = -9.81 * m0 * t;
            let err = ((mom[0] * mom[0] + mom[1] * mom[1] + (mom[2] - exact_pz).powi(2)).sqrt()) / (m0 * 9.81 * 0.08);
            assert!(err < 1e-12, "free-fall momentum error {err} at step {step}");
        }
        let t_tot = n_steps as f64 * dt;
        let z_exact = z0 - 0.5 * 9.81 * t_tot * t_tot;
        let z_err = (sim.stats(n_steps).com[2] - z_exact).abs();
        assert!(z_err < 2e-3, "free-fall z error {z_err}");
    }

    #[test]
    fn neohookean_elastic_bounce_and_apic_spin_energy() {
        // 1. Rigid APIC spin: angular momentum & rotational kinetic energy conservation
        let mut spin_p = base_params(MaterialKind::SoftSolid);
        spin_p.dx = 0.05;
        spin_p.seed_min = [0.35, 0.35, 0.35];
        spin_p.seed_max = [0.65, 0.65, 0.65];
        spin_p.gravity = [0.0; 3];
        let mut spin = MpmCpuEngine::new(spin_p).unwrap();
        let omega = [0.0, 0.0, 2.0];
        let c0 = [[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        for i in 0..spin.x.len() {
            let r = [spin.x[i][0] - 0.5, spin.x[i][1] - 0.5, spin.x[i][2] - 0.5];
            spin.v[i] = cross_f64(omega, r);
            spin.c[i] = c0;
        }
        let apic_ke = |s: &MpmCpuEngine| -> f64 {
            let mut e = 0.0;
            for i in 0..s.x.len() {
                let v2 = s.v[i][0] * s.v[i][0] + s.v[i][1] * s.v[i][1] + s.v[i][2] * s.v[i][2];
                let mut c2 = 0.0;
                for r in 0..3 {
                    for c in 0..3 {
                        c2 += s.c[i][r][c] * s.c[i][r][c];
                    }
                }
                e += 0.5 * s.m[i] * v2 + 0.125 * s.params.dx * s.params.dx * s.m[i] * c2;
            }
            e
        };
        let apic_ang_mom = |s: &MpmCpuEngine| -> [f64; 3] {
            let mut l = [0.0; 3];
            let d = 0.25 * s.params.dx * s.params.dx;
            for i in 0..s.x.len() {
                let r = [s.x[i][0] - 0.5, s.x[i][1] - 0.5, s.x[i][2] - 0.5];
                let rxv = cross_f64(r, s.v[i]);
                let c_ax = [s.c[i][2][1] - s.c[i][1][2], s.c[i][0][2] - s.c[i][2][0], s.c[i][1][0] - s.c[i][0][1]];
                for a in 0..3 {
                    l[a] += s.m[i] * (rxv[a] + d * c_ax[a]);
                }
            }
            l
        };
        let ke0 = apic_ke(&spin);
        let l0 = apic_ang_mom(&spin);
        for _ in 0..200 {
            spin.step_sub(1e-4, &[], &mut []);
        }
        let ke1 = apic_ke(&spin);
        let l1 = apic_ang_mom(&spin);
        let ke_drift = (ke1 - ke0).abs() / ke0;
        let l_err = ((l1[0] - l0[0]).powi(2) + (l1[1] - l0[1]).powi(2) + (l1[2] - l0[2]).powi(2)).sqrt()
            / (l0[0] * l0[0] + l0[1] * l0[1] + l0[2] * l0[2]).sqrt();
        assert!(ke_drift < 1e-2, "APIC spin KE drift {ke_drift}");
        assert!(l_err < 1e-12, "APIC angular momentum error {l_err}");

        // 2. Neo-Hookean elastic block impact & rebound off frictionless floor
        let mut p = base_params(MaterialKind::SoftSolid);
        p.dx = 0.05;
        p.seed_min = [0.4, 0.4, 0.16];
        p.seed_max = [0.6, 0.6, 0.36];
        p.init_vel = [0.0, 0.0, -1.5];
        let mut bounce = MpmCpuEngine::new(p).unwrap();
        let e0 = 0.5 * bounce.total_mass * 1.5 * 1.5
            + bounce.m.iter().zip(bounce.x.iter()).map(|(m, x)| m * 9.81 * x[2]).sum::<f64>();
        let mut max_vz_up = f64::NEG_INFINITY;
        for _ in 0..900 {
            bounce.step_sub(2e-4, &[], &mut []);
            let mean_vz = bounce.v.iter().map(|v| v[2]).sum::<f64>() / (bounce.v.len() as f64);
            max_vz_up = max_vz_up.max(mean_vz);
        }
        let st = bounce.stats(900);
        let pe_end: f64 = bounce.m.iter().zip(bounce.x.iter()).map(|(m, x)| m * 9.81 * x[2]).sum();
        let e_end = st.kinetic_energy + pe_end + bounce.elastic_energy();
        assert!(max_vz_up > 0.8, "elastic rebound vz_up={max_vz_up}");
        assert!(e_end > 0.65 * e0 && e_end <= 1.01 * e0, "elastic bounce energy E0={e0}, E1={e_end}");
    }

    #[test]
    fn drucker_prager_sand_column_angle_of_repose() {
        let slump_angle = |phi_deg: f64| -> f64 {
            let p = MpmParams {
                material: MaterialKind::Sand,
                box_min: [0.0, 0.0, 0.0],
                box_max: [1.0, 1.0, 0.6],
                seed_min: [0.36, 0.36, 0.0],
                seed_max: [0.64, 0.64, 0.28],
                dx: 0.04,
                rho: 1800.0,
                young: 5.0e5,
                nu: 0.25,
                friction_angle: phi_deg,
                hardening: 10.0,
                viscosity: 1.0,
                wall_friction: -1.0,
                side_wall_friction: -1.0,
                ppc: 8,
                cfl: 0.4,
                gravity: [0.0, 0.0, -9.81],
                init_vel: [0.0, 0.0, 0.0],
                solver_mode: SolverMode::Explicit,
            };
            let mut sim = MpmCpuEngine::new(p).unwrap();
            sim.step_macro(0.25, &[]).unwrap();
            let mut r_list = Vec::with_capacity(sim.x.len());
            let mut z_peak = 0.0_f64;
            for pt in &sim.x {
                let r = ((pt[0] - 0.5).powi(2) + (pt[1] - 0.5).powi(2)).sqrt();
                r_list.push(r);
                if r < 0.08 && pt[2] > z_peak {
                    z_peak = pt[2];
                }
            }
            r_list.sort_by(f64::total_cmp);
            let r_toe = r_list[(0.95 * r_list.len() as f64) as usize].max(1e-6);
            (z_peak / r_toe).atan().to_degrees()
        };

        let ang20 = slump_angle(20.0);
        let ang35 = slump_angle(35.0);
        assert!(ang20 > 10.0 && ang20 < 28.0, "ang20={ang20}");
        assert!(ang35 > ang20 + 6.0 && ang35 < 46.0, "ang35={ang35}, ang20={ang20}");
    }

    #[test]
    fn two_way_rigid_body_coupling_support() {
        let mut p = base_params(MaterialKind::SoftSolid);
        p.box_max = [0.6, 0.6, 0.6];
        p.seed_min = [0.1, 0.1, 0.0];
        p.seed_max = [0.5, 0.5, 0.2];
        p.dx = 0.06;
        p.young = 2.0e5;
        p.wall_friction = 0.3;
        let mut sim = MpmCpuEngine::new(p).unwrap();

        let m_ball = 5.0;
        let mut pos = [0.3, 0.3, 0.32];
        let mut vel = [0.0, 0.0, -1.0];
        let mut max_fz = 0.0_f64;
        let mut min_z = f64::INFINITY;
        let dt = 2e-4;
        let mut acc = vec![([0.0; 3], [0.0; 3]); 1];
        for _ in 0..500 {
            acc[0] = ([0.0; 3], [0.0; 3]);
            let b = RigidBodyState {
                id: 0,
                kind: RigidBodyKind::Sphere,
                pos,
                quat: [1.0, 0.0, 0.0, 0.0],
                vel,
                angvel: [0.0; 3],
                dims: [0.1, 0.0, 0.0],
                offset: [0.0; 3],
                mu: 0.3,
                mesh_sdf: None,
                mesh_sdf_id: None,
            };
            sim.step_sub(dt, &[b], &mut acc);
            let fz = acc[0].0[2] / dt;
            max_fz = max_fz.max(fz);
            vel[2] += dt * (-9.81 + fz / m_ball);
            pos[2] += dt * vel[2];
            min_z = min_z.min(pos[2]);
        }
        assert!(min_z > 0.22, "sphere penetrated pad too far: min_z={min_z}");
        assert!(max_fz > m_ball * 9.81, "peak Fz={max_fz} <= weight");
    }

    #[test]
    fn implicit_solver_stiff_elastomer_stability_and_momentum() {
        // 1. Free-fall linear momentum balance in Implicit mode at large dt
        let mut p_ff = base_params(MaterialKind::SoftSolid);
        p_ff.box_max = [1.0, 1.0, 2.0];
        p_ff.seed_min = [0.3, 0.3, 1.2];
        p_ff.seed_max = [0.7, 0.7, 1.6];
        p_ff.dx = 0.1;
        p_ff.young = 2.0e6;
        p_ff.nu = 0.35;
        p_ff.solver_mode = SolverMode::Implicit;
        let mut sim_ff = MpmCpuEngine::new(p_ff).unwrap();
        let m0 = sim_ff.total_mass;
        let dt_ff = 2.5e-3;
        for step in 1..=20 {
            sim_ff.step_sub(dt_ff, &[], &mut []);
            let t = step as f64 * dt_ff;
            let mut mom = [0.0; 3];
            for (vi, &mi) in sim_ff.v.iter().zip(sim_ff.m.iter()) {
                mom[0] += mi * vi[0];
                mom[1] += mi * vi[1];
                mom[2] += mi * vi[2];
            }
            let exact_pz = -9.81 * m0 * t;
            let err = (mom[0] * mom[0] + mom[1] * mom[1] + (mom[2] - exact_pz).powi(2)).sqrt() / (m0 * 9.81 * 0.05);
            assert!(err < 1e-11, "implicit free-fall momentum error {err} at step {step}");
        }

        // 2. Stiff Neo-Hookean elastomer impact at dt >> explicit CFL:
        //    E = 2e6 Pa, rho = 1000 kg/m^3, nu = 0.35 => c_p = 56.7 m/s, dx = 0.05 m
        //    explicit CFL dt = 0.4 * 0.05 / 56.7 = 3.5e-4 s; test at dt = 3.0e-3 s (~8.5x CFL).
        let mut p_stiff = base_params(MaterialKind::SoftSolid);
        p_stiff.dx = 0.05;
        p_stiff.young = 2.0e6;
        p_stiff.nu = 0.35;
        p_stiff.seed_min = [0.4, 0.4, 0.15];
        p_stiff.seed_max = [0.6, 0.6, 0.35];
        p_stiff.init_vel = [0.0, 0.0, -1.0];
        p_stiff.solver_mode = SolverMode::Implicit;

        let mut sim_imp = MpmCpuEngine::new(p_stiff.clone()).unwrap();
        let m_imp0 = sim_imp.total_mass;
        let e0 = 0.5 * m_imp0 * 1.0 + sim_imp.m.iter().zip(sim_imp.x.iter()).map(|(m, x)| m * 9.81 * x[2]).sum::<f64>();
        let dt_big = 3.0e-3;
        for _ in 0..60 {
            sim_imp.step_sub(dt_big, &[], &mut []);
        }
        let st_imp = sim_imp.stats(60);
        let e_imp = st_imp.kinetic_energy
            + sim_imp.m.iter().zip(sim_imp.x.iter()).map(|(m, x)| m * 9.81 * x[2]).sum::<f64>()
            + sim_imp.elastic_energy();
        assert!(st_imp.max_speed.is_finite() && st_imp.max_speed < 25.0, "implicit speed={}", st_imp.max_speed);
        assert!((st_imp.total_mass - m_imp0).abs() / m_imp0 < 1e-12);
        assert!(e_imp.is_finite() && e_imp < 1.5 * e0, "implicit energy grew: E0={e0}, E1={e_imp}");

        // Contrast with Explicit at the same CFL-violating step: energy explodes or turns non-finite
        p_stiff.solver_mode = SolverMode::Explicit;
        let mut sim_exp = MpmCpuEngine::new(p_stiff).unwrap();
        for _ in 0..60 {
            sim_exp.step_sub(dt_big, &[], &mut []);
        }
        let st_exp = sim_exp.stats(60);
        assert!(
            !st_exp.kinetic_energy.is_finite() || st_exp.kinetic_energy > 10.0 * e0,
            "expected explicit solver to blow up at ~8.5x CFL, got KE={}",
            st_exp.kinetic_energy
        );
    }

    #[test]
    fn mesh_sdf_trilinear_gradient_and_rigid_coupling() {
        // Sample analytic sphere of radius R = 0.10 m onto a regular 3D MeshSdfGrid
        let r_sph = 0.10_f64;
        let h = 0.015_f64;
        let dims = [20usize, 20, 20];
        let origin = [-0.5 * (dims[0] - 1) as f64 * h; 3];
        let mut values = Vec::with_capacity(dims[0] * dims[1] * dims[2]);
        for i in 0..dims[0] {
            let x = origin[0] + i as f64 * h;
            for j in 0..dims[1] {
                let y = origin[1] + j as f64 * h;
                for k in 0..dims[2] {
                    let z = origin[2] + k as f64 * h;
                    values.push(((x * x + y * y + z * z).sqrt() - r_sph) as f32);
                }
            }
        }
        let sdf = MeshSdfGrid { origin, h, dims, values };
        sdf.validate().unwrap();

        // Check trilinear SDF value and central-difference outward normal on surface
        let pt = [0.06, 0.08, 0.0]; // ||pt|| = 0.10 = r_sph
        let (phi, n) = sdf.eval_grad_local(pt);
        assert!(phi.abs() < 2e-3, "trilinear SDF error at surface: phi={phi}");
        let n_dot = n[0] * 0.6 + n[1] * 0.8;
        assert!(n_dot > 0.995, "central-diff normal misaligned: n={n:?}, dot={n_dot}");

        // Couple the MeshSdf body sweeping horizontally into a sand bed
        let mut p = base_params(MaterialKind::Sand);
        p.box_max = [0.8, 0.6, 0.5];
        p.seed_min = [0.30, 0.12, 0.0];
        p.seed_max = [0.62, 0.48, 0.20];
        p.dx = 0.05;
        p.young = 2.0e5;
        let mut sim = MpmCpuEngine::new(p).unwrap();
        sim.register_mesh_sdfs(vec![sdf]).unwrap();
        let m0 = sim.total_mass;

        let body = RigidBodyState {
            id: 7,
            kind: RigidBodyKind::MeshSdf,
            pos: [0.24, 0.30, 0.10],
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [0.8, 0.0, 0.0],
            angvel: [0.0; 3],
            dims: [0.0; 3],
            offset: [0.0; 3],
            mu: 0.4,
            mesh_sdf: None,
            mesh_sdf_id: Some(0),
        };
        let (st, wrenches) = sim.step_macro(0.08, &[body]).unwrap();
        assert!((st.total_mass - m0).abs() / m0 < 1e-12);
        assert_eq!(wrenches.len(), 1);
        assert!(
            wrenches[0].force[0] < -5.0,
            "expected horizontal digging resistance Fx < -5 N, got {:?}",
            wrenches[0].force
        );
    }

    fn decode_b64_test(s: &str) -> Vec<u8> {
        const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut val = [255u8; 256];
        for (i, &c) in B64.iter().enumerate() {
            val[c as usize] = i as u8;
        }
        let bytes: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
        let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
        for c in bytes.chunks_exact(4) {
            let mut n = 0u32;
            let mut pad = 0usize;
            for (k, &b) in c.iter().enumerate() {
                let v = if b == b'=' {
                    pad += 1;
                    0
                } else {
                    val[b as usize]
                };
                n = (n << 6) | u32::from(v);
                let _ = k;
            }
            out.push(((n >> 16) & 0xFF) as u8);
            if pad < 2 {
                out.push(((n >> 8) & 0xFF) as u8);
            }
            if pad < 1 {
                out.push((n & 0xFF) as u8);
            }
        }
        out
    }

    #[test]
    fn protocol_json_roundtrip_cpu() {
        let reqs = concat!(
            r#"{"cmd":"hello"}"#,
            "\n",
            r#"{"cmd":"init","backend":"cpu","params":{"material":"soft_solid","solver_mode":"implicit","box_min":[0,0,0],"box_max":[1,1,1],"seed_min":[0.3,0.3,0.3],"seed_max":[0.7,0.7,0.7],"dx":0.1,"rho":1000,"young":50000,"nu":0.3,"init_vel":[1.0,2.0,-2.0]}}"#,
            "\n",
            r#"{"cmd":"step","dt":0.01,"bodies":[]}"#,
            "\n",
            r#"{"cmd":"get_particles","max_particles":64}"#,
            "\n",
            r#"{"cmd":"get_particles","max_particles":64,"encoding":"json"}"#,
            "\n",
            r#"{"cmd":"quit"}"#,
            "\n"
        );
        let mut out = Vec::new();
        run_loop(Cursor::new(reqs.as_bytes()), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 6);
        for l in &lines {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            assert_eq!(v["ok"], true, "unexpected reply: {l}");
        }

        // Check t=0 InitReply includes exact kinetic_energy, com, max_speed for non-zero init_vel
        let init: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
        let tm = init["total_mass"].as_f64().unwrap();
        let ke = init["kinetic_energy"].as_f64().unwrap();
        let spd = init["max_speed"].as_f64().unwrap();
        assert!((spd - 3.0).abs() < 1e-12, "expected max_speed=3.0, got {spd}");
        assert!((ke - 0.5 * tm * 9.0).abs() < 1e-10, "expected KE={}, got {ke}", 0.5 * tm * 9.0);
        assert!((init["com"][0].as_f64().unwrap() - 0.5).abs() < 1e-12);

        // Default get_particles emits compact base64 LE f32 positions_b64
        let gp_b64: serde_json::Value = serde_json::from_str(lines[3]).unwrap();
        let raw = decode_b64_test(gp_b64["positions_b64"].as_str().unwrap());
        assert_eq!(raw.len(), 64 * 12, "expected 64*12 bytes in positions_b64");
        assert!(gp_b64["total_count"].as_u64().unwrap() == 512);

        // Legacy json encoding fallback
        let gp_json: serde_json::Value = serde_json::from_str(lines[4]).unwrap();
        let pts = gp_json["particles"].as_array().unwrap();
        assert_eq!(pts.len(), 64, "expected deterministic downsampling to 64 particles");
        assert!(gp_json["total_count"].as_u64().unwrap() > 64);
    }

    #[test]
    fn seed_box_exact_boundary_fractions() {
        let mut p = base_params(MaterialKind::SoftSolid);
        p.dx = 0.05;
        p.ppc = 8; // step = 0.025; (0.6 - 0.4) / 0.025 = 8 exact (IEEE-754 ~7.999999999999998)
        p.seed_min = [0.4, 0.4, 0.4];
        p.seed_max = [0.6, 0.6, 0.6];
        let (pts, vol0) = p.seed_box_particles().unwrap();
        assert_eq!(pts.len(), 8 * 8 * 8, "expected 512 particles, got {}", pts.len());
        assert!((vol0 - 0.025_f64.powi(3)).abs() < 1e-15);
    }

    #[test]
    fn implicit_free_rigid_rotation_preserves_angular_momentum() {
        let mut p = base_params(MaterialKind::SoftSolid);
        p.dx = 0.05;
        p.young = 2.0e6;
        p.nu = 0.35;
        p.seed_min = [0.35, 0.35, 0.35];
        p.seed_max = [0.65, 0.65, 0.65];
        p.gravity = [0.0; 3];
        p.solver_mode = SolverMode::Implicit;

        let mut sim = MpmCpuEngine::new(p).unwrap();
        let omega = [0.0, 0.0, 2.0];
        let c0 = [[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        for i in 0..sim.x.len() {
            let r = [sim.x[i][0] - 0.5, sim.x[i][1] - 0.5, sim.x[i][2] - 0.5];
            sim.v[i] = cross_f64(omega, r);
            sim.c[i] = c0;
        }
        let ang_mom = |s: &MpmCpuEngine| -> [f64; 3] {
            let mut l = [0.0; 3];
            let d = 0.25 * s.params.dx * s.params.dx;
            for i in 0..s.x.len() {
                let r = [s.x[i][0] - 0.5, s.x[i][1] - 0.5, s.x[i][2] - 0.5];
                let rxv = cross_f64(r, s.v[i]);
                let c_ax = [s.c[i][2][1] - s.c[i][1][2], s.c[i][0][2] - s.c[i][2][0], s.c[i][1][0] - s.c[i][0][1]];
                for a in 0..3 {
                    l[a] += s.m[i] * (rxv[a] + d * c_ax[a]);
                }
            }
            l
        };

        let l0 = ang_mom(&sim);
        let l0_norm = (l0[0] * l0[0] + l0[1] * l0[1] + l0[2] * l0[2]).sqrt();
        for _ in 0..20 {
            sim.step_sub(5.0e-3, &[], &mut []);
        }
        let l1 = ang_mom(&sim);
        let l_err = ((l1[0] - l0[0]).powi(2) + (l1[1] - l0[1]).powi(2) + (l1[2] - l0[2]).powi(2)).sqrt() / l0_norm;
        assert!(
            l_err < 1e-11,
            "implicit free rigid rotation destroyed angular momentum: rel_err={l_err}, L0={l0:?}, L1={l1:?}"
        );
    }

    #[test]
    fn implicit_viscous_spin_and_high_nu_elastomer() {
        // 1. Viscous fluid rigid rotation must not lose angular momentum
        let mut pv = base_params(MaterialKind::Viscous);
        pv.dx = 0.05;
        pv.viscosity = 10.0;
        pv.seed_min = [0.35, 0.35, 0.35];
        pv.seed_max = [0.65, 0.65, 0.65];
        pv.gravity = [0.0; 3];
        pv.solver_mode = SolverMode::Implicit;
        let mut sv = MpmCpuEngine::new(pv).unwrap();
        let omega = [0.0, 0.0, 2.0];
        let c0 = [[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        for i in 0..sv.x.len() {
            let r = [sv.x[i][0] - 0.5, sv.x[i][1] - 0.5, sv.x[i][2] - 0.5];
            sv.v[i] = cross_f64(omega, r);
            sv.c[i] = c0;
        }
        let ang_mom = |s: &MpmCpuEngine| -> [f64; 3] {
            let mut l = [0.0; 3];
            let d = 0.25 * s.params.dx * s.params.dx;
            for i in 0..s.x.len() {
                let r = [s.x[i][0] - 0.5, s.x[i][1] - 0.5, s.x[i][2] - 0.5];
                let rxv = cross_f64(r, s.v[i]);
                let c_ax = [s.c[i][2][1] - s.c[i][1][2], s.c[i][0][2] - s.c[i][2][0], s.c[i][1][0] - s.c[i][0][1]];
                for a in 0..3 {
                    l[a] += s.m[i] * (rxv[a] + d * c_ax[a]);
                }
            }
            l
        };
        let lv0 = ang_mom(&sv);
        let lv0_n = (lv0[0] * lv0[0] + lv0[1] * lv0[1] + lv0[2] * lv0[2]).sqrt();
        for _ in 0..20 {
            sv.step_sub(5.0e-3, &[], &mut []);
        }
        let lv1 = ang_mom(&sv);
        let lv_err = ((lv1[0] - lv0[0]).powi(2) + (lv1[1] - lv0[1]).powi(2) + (lv1[2] - lv0[2]).powi(2)).sqrt() / lv0_n;
        assert!(lv_err < 1e-8, "viscous implicit spin error {lv_err}");

        // 2. Near-incompressible elastomer (nu = 0.48) impact stability at dt = 3e-3 s
        let mut pe = base_params(MaterialKind::SoftSolid);
        pe.dx = 0.05;
        pe.young = 2.0e6;
        pe.nu = 0.48;
        pe.seed_min = [0.4, 0.4, 0.15];
        pe.seed_max = [0.6, 0.6, 0.35];
        pe.init_vel = [0.0, 0.0, -1.0];
        pe.solver_mode = SolverMode::Implicit;
        let mut se = MpmCpuEngine::new(pe).unwrap();
        let m0 = se.total_mass;
        let e0 = 0.5 * m0 + se.m.iter().zip(se.x.iter()).map(|(m, x)| m * 9.81 * x[2]).sum::<f64>();
        for _ in 0..40 {
            se.step_sub(3.0e-3, &[], &mut []);
        }
        let st = se.stats(40);
        let e_end = st.kinetic_energy
            + se.m.iter().zip(se.x.iter()).map(|(m, x)| m * 9.81 * x[2]).sum::<f64>()
            + se.elastic_energy();
        assert!(st.max_speed.is_finite() && st.max_speed < 25.0);
        assert!(e_end.is_finite() && e_end < 1.5 * e0, "nu=0.48 implicit E0={e0}, E1={e_end}");
    }

    #[test]
    fn substep_body_quaternion_integration() {
        let q0 = [1.0, 0.0, 0.0, 0.0];
        let omega = [0.0, 0.0, std::f64::consts::PI];
        let q1 = advance_quat_f64(q0, omega, 0.5);
        let v = qrot_f64(q1, [1.0, 0.0, 0.0]);
        assert!(v[0].abs() < 1e-12 && (v[1] - 1.0).abs() < 1e-12 && v[2].abs() < 1e-12);
    }
}
