//! Wall erosion by impacting droplets / particles: Finnie (1960) and Oka et al. (2005) angle dependence, and the
//! erosion map of the Lagrangian run.
//!
//! * Finnie, `K = 2` (`ψ = 2`, flow stress `p = 1 GPa`): `V ∝ sin2α − 3 sin²α` for `tanα ≤ 1/3`, `V ∝ cos²α/3` above;
//!   maximum at `tan2α = K/3` → α* = 16.85° (to 0.1° on a 0.05° sweep), `V(0) = V(90°) = 0`, continuity at `tanα = 1/3`
//!   (18.43°, values equal to 1e-12), peak value `(1/K)(sin2α* − 3sin²α*) = 0.15139` of `m v²/(pψ)`, and
//!   `V(45°)/V(α*) = (cos²45°/6)/0.15139 = 0.5504`.
//! * Oka (steel `H_v = 1.5 GPa`, sand constants): `E90 = 65·1.5^−0.12 = 61.913 mm³/kg` at `v = 104 m/s`, `d = 326 µm`;
//!   `g(90°) = 1`; `n1 = 0.7515`, `n2 = 1.6394`; maximum of `g` at about 31.5° (between 25° and 38°) with `g_max = 1.488` (1 %).
//! * Lagrangian run: ballistic droplets (`d = 100 µm`, 30 m/s, weight 1000) in still gas hit a wall at 10°, 30°, 60°, 90°; the eroded volume of the
//!   map equals `weight · V_Finnie(m, v, α)` (1e-12), one impact is counted per droplet in exactly one bin, the mass equals `weight·m`, and a
//!   reflecting wall (`e_n = 0.5`, `e_t = 0.8`) returns the droplet with the restituted velocity; a sticking wall captures it.

use omp::cfd::spray::*;

#[test]
fn erosion_models_angle_dependence_and_map() {
    let (psi, k, p) = (2.0, 2.0, 1.0e9);
    let (m, v) = (1.0e-9, 50.0);
    let vol = |deg: f64| finnie_volume(m, v, deg.to_radians(), p, psi, k);
    let unit = m * v * v / (p * psi);
    // peak angle
    let mut best = (0.0, 0.0);
    let mut a = 0.05;
    while a < 89.95 {
        if vol(a) > best.1 {
            best = (a, vol(a));
        }
        a += 0.05;
    }
    let alpha_star = finnie_peak_angle(k).to_degrees();
    assert!((alpha_star - 16.845).abs() < 1e-3, "α* = {alpha_star}");
    assert!((best.0 - alpha_star).abs() < 0.1, "sweep maximum at {}°, expected {alpha_star}°", best.0);
    assert!((best.1 - 0.151_388 * unit).abs() < 1e-5 * unit, "peak value {} vs {}", best.1 / unit, 0.151_388);
    assert!(vol(0.0).abs() < 1e-30 && vol(90.0).abs() < 1e-24 * unit, "V(0) = {}, V(90°) = {}", vol(0.0), vol(90.0));
    let crit = (k / 6.0f64).atan().to_degrees();
    assert!((vol(crit - 1e-9) - vol(crit + 1e-9)).abs() < 1e-8 * unit, "continuity at {crit}°");
    assert!((vol(45.0) / vol(alpha_star) - 0.5504).abs() < 2e-3, "V(45°)/V(α*) = {}", vol(45.0) / vol(alpha_star));

    // Oka
    let oka = OkaParams::sand_on_metal(1.5);
    assert!((oka.e90(104.0, 326.0e-6) - 61.913).abs() < 1e-3, "E90 = {}", oka.e90(104.0, 326.0e-6));
    assert!((oka.g(std::f64::consts::FRAC_PI_2) - 1.0).abs() < 1e-12);
    let mut gb = (0.0, 0.0);
    let mut a: f64 = 1.0;
    while a < 90.0 {
        let g = oka.g(a.to_radians());
        if g > gb.1 {
            gb = (a, g);
        }
        a += 0.25;
    }
    assert!(gb.0 > 25.0 && gb.0 < 38.0, "Oka maximum at {}°", gb.0);
    assert!((gb.1 - 1.4884).abs() < 0.015, "g_max = {}", gb.1);
    // volume = E · m
    let (mm, vv, dd) = (2.0e-9, 80.0, 200.0e-6);
    let want = oka.g(0.5) * oka.e90(vv, dd) * mm * 1e-9;
    assert!((oka.volume(mm, vv, dd, 0.5) - want).abs() < 1e-18, "Oka volume");

    // Lagrangian run
    let liq = Liquid::water();
    let d: f64 = 100.0e-6;
    let speed = 30.0;
    let weight = 1000.0;
    let mass = liq.rho * std::f64::consts::PI * d.powi(3) / 6.0;
    let field = FrozenField::uniform([-2.0; 3], [4.0; 3], [0.0; 3]);
    for deg in [10.0f64, 30.0, 60.0, 90.0] {
        let a = deg.to_radians();
        // wall z = 0 facing +z, patch ±1 m; the droplet starts 0.05 m above and flies with the given angle to the wall
        let wall = Wall::new(
            "floor",
            [0.0; 3],
            [0.0, 0.0, 1.0],
            [-1.0, 1.0, -1.0, 1.0],
            8,
            8,
            WallResponse::Stick,
            ErosionModel::Finnie { flow_stress: p, psi, k },
        );
        let start = [0.0, 0.0, 0.05];
        let vel = [speed * a.cos(), 0.0, -speed * a.sin()];
        let cfg = SprayConfig {
            liquid: liq,
            gas: Gas::air_300k(),
            evaporation: Evaporation::Off,
            drag: false,
            gravity: [0.0; 3],
            dt_max: 1e-4,
            cfl: 10.0,
            t_end: 0.02,
            d_min: 0.0,
        };
        let res = simulate(&field, &cfg, vec![Droplet::new(start, vel, d, 300.0, weight)], vec![wall]);
        assert_eq!(res.impacts, 1, "{deg}°: impacts");
        let w = &res.walls[0];
        let expect = weight * finnie_volume(mass, speed, a, p, psi, k);
        assert!(
            (w.total_volume() - expect).abs() <= 1e-12 * expect.max(1e-30),
            "{deg}°: eroded volume {} vs {expect}",
            w.total_volume()
        );
        assert_eq!(w.map.volume.iter().filter(|x| **x > 0.0).count(), if expect > 0.0 { 1 } else { 0 });
        assert_eq!(w.map.count.iter().filter(|x| **x > 0.0).count(), 1);
        assert!((w.map.mass.iter().sum::<f64>() - weight * mass).abs() < 1e-12 * weight * mass);
        assert_eq!(res.droplets[0].fate, Fate::Deposited);
    }
    // the largest erosion at 10° exceeds that at 60° and 90° (angle dependence through the run)
    let run_at = |deg: f64| {
        let a = deg.to_radians();
        let wall = Wall::new(
            "floor",
            [0.0; 3],
            [0.0, 0.0, 1.0],
            [-1.0, 1.0, -1.0, 1.0],
            4,
            4,
            WallResponse::Stick,
            ErosionModel::Finnie { flow_stress: p, psi, k },
        );
        let cfg = SprayConfig {
            liquid: liq,
            gas: Gas::air_300k(),
            evaporation: Evaporation::Off,
            drag: false,
            gravity: [0.0; 3],
            dt_max: 1e-4,
            cfl: 10.0,
            t_end: 0.02,
            d_min: 0.0,
        };
        simulate(
            &field,
            &cfg,
            vec![Droplet::new([0.0, 0.0, 0.05], [speed * a.cos(), 0.0, -speed * a.sin()], d, 300.0, weight)],
            vec![wall],
        )
        .walls[0]
            .total_volume()
    };
    assert!(
        run_at(17.0) > run_at(60.0) && run_at(60.0) > run_at(89.0) && run_at(89.0) < 1e-3 * run_at(17.0),
        "angle ordering"
    );

    // reflecting wall
    let wall = Wall::new(
        "floor",
        [0.0; 3],
        [0.0, 0.0, 1.0],
        [-1.0, 1.0, -1.0, 1.0],
        2,
        2,
        WallResponse::Reflect { e_n: 0.5, e_t: 0.8 },
        ErosionModel::None,
    );
    let cfg = SprayConfig {
        liquid: liq,
        gas: Gas::air_300k(),
        evaporation: Evaporation::Off,
        drag: false,
        gravity: [0.0; 3],
        dt_max: 1e-4,
        cfl: 10.0,
        t_end: 0.003,
        d_min: 0.0,
    };
    let res =
        simulate(&field, &cfg, vec![Droplet::new([0.0, 0.0, 0.05], [10.0, 0.0, -20.0], d, 300.0, 1.0)], vec![wall]);
    let dr = &res.droplets[0];
    assert_eq!(res.impacts, 1);
    assert!((dr.v[0] - 8.0).abs() < 1e-9 && (dr.v[2] - 10.0).abs() < 1e-9, "rebound velocity {:?}", dr.v);
}
