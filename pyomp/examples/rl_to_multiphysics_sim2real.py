"""Flagship RL-to-Multiphysics Sim-to-Real workflow with pyomp.

Demonstrates the full closed-loop pipeline in one self-contained script:
  1. Fast vectorized policy search (Cross-Entropy Method, CEM) on a Rayon-parallel
     `pyomp.VecEnv` (3D rigid-body inverted cart-pole) using fast in-place `t = 0`
     resets (`reset_in_place`) and zero-copy CPU DLPack observation exchange
     (`pyomp.as_dlpack` -> `numpy.from_dlpack`, identical pattern for `torch.from_dlpack`
     and `jax.dlpack.from_dlpack`).
  2. Exporting the learned 2-layer MLP (`4 -> 4 tanh -> 1 linear`) to OpenMultiPhysics'
     pure-Rust inline `ctl_onnx` JSON weight schema (no external ONNX runtime required).
  3. Validating closed-loop sim-to-real deployment inside a coupled multiphysics model:
     3D cart-pole mechanics + sampled-data `ctl_onnx` policy (100 Hz ZOH, 1-tick = 10 ms
     inference/actuator latency, +-40 N saturation) + motor Joule copper heating
     `P_cu = (F / K_f)^2 * R_w` driving a lumped winding thermal network, reporting
     vectorized throughput (`steps/s`), policy tracking accuracy, and thermal margin.

Run:  python pyomp/examples/rl_to_multiphysics_sim2real.py
"""
from __future__ import annotations

import json
import math
import time
from typing import Tuple

import numpy as np

import pyomp as po

# --------------------------------------------------------------------------- Plant constants (SI)
M_CART = 1.0          # Cart mass [kg]
M_POLE = 0.20         # Slender uniform pole mass [kg]
L_POLE = 0.80         # Full pole length [m]
L_COM = 0.5 * L_POLE  # Pivot-to-CoM distance [m]
I_COM = M_POLE * L_POLE**2 / 12.0  # Pole CoM transverse inertia [kg*m^2]
Z_PIVOT = 0.05        # Pivot height above cart origin [m]
THETA0_DEG = 8.0      # Initial upright tilt perturbation [deg]
U_LIMIT = 40.0        # Actuator force saturation [N]

# Linear motor electrical & thermal parameters for sim-to-real validation
MOTOR_KF = 2.5        # Linear motor force constant K_f [N/A]
MOTOR_RW = 1.2        # Winding resistance R_w [Ohm]
WINDING_C = 45.0      # Lumped winding thermal capacity C [J/K]
HOUSING_G = 2.5       # Winding-to-ambient thermal conductance G [W/K]
T_AMB = 300.0         # Ambient temperature [K]
T_LIMIT = 353.15      # Continuous winding thermal limit (80 degC) [K]

# State scaling for the 2-layer 4->4 tanh->1 linear MLP policy
STATE_SCALE = np.array([0.25, 0.20, 0.50, 0.25], dtype=np.float64)
HADAMARD_4 = 0.5 * np.array(
    [
        [1.0, 1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0, 1.0],
    ],
    dtype=np.float64,
)


def gains_to_mlp(k: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Packs a 4-state feedback vector `k` into a 2-layer MLP (`4 -> 4 tanh -> 1 linear`).

    With orthonormal 4x4 Hadamard projection `H` and state scaling `s`:
        W1 = H * diag(s),   W2 = (k / s) * H^T
    so the exact small-signal Jacobian at the upright equilibrium equals `k` while the
    `tanh` hidden layer provides smooth nonlinear roll-off at larger excursions.
    """
    w1 = HADAMARD_4 * STATE_SCALE[None, :]
    w2 = ((k / STATE_SCALE) @ HADAMARD_4.T).reshape(1, 4)
    return w1, w2


def export_ctl_onnx_json(w1: np.ndarray, w2: np.ndarray) -> str:
    """Exports a 2-layer MLP (`4 -> 4 tanh -> 1 linear`) to `ctl_onnx` inline `weights_json`."""
    payload = {
        "layers": [
            {
                "weights": [[round(float(x), 8) for x in row] for row in w1],
                "bias": [0.0, 0.0, 0.0, 0.0],
                "activation": "tanh",
            },
            {
                "weights": [[round(float(x), 8) for x in row] for row in w2],
                "bias": [0.0],
                "activation": "linear",
            },
        ]
    }
    return json.dumps(payload, separators=(",", ":"))


def eval_batch_mlp(states: np.ndarray, w1: np.ndarray, w2_batch: np.ndarray) -> np.ndarray:
    """Evaluates `num_envs` candidate MLP policies in parallel on states `(N, 4)` -> `(N, 1)`."""
    hidden = np.tanh(states @ w1.T)  # (N, 4)
    actions = np.einsum("ni,ni->n", hidden, w2_batch)  # (N,)
    return np.clip(actions, -U_LIMIT, U_LIMIT).reshape(-1, 1)


def _add_cartpole_mechanics(m: po.Model) -> None:
    """Adds the 3D rigid-body cart-pole plant shared by training and sim-to-real validation."""
    th0 = math.radians(THETA0_DEG)
    m.add_component("ground", name="Track")
    m.add_component("body", name="Cart", params={"mass": M_CART, "pos": [0.0, 0.0, 0.0]})
    m.add_component(
        "motor_lin",
        name="CartDrive",
        params={
            "mode": "Force",
            "pos": [0.0, 0.0, 0.0],
            "axis": [1.0, 0.0, 0.0],
            "guide": "Prismatic",
            "fn": 0.0,
        },
    )
    m.add_component(
        "body",
        name="Pole",
        params={
            "mass_mode": "Given mass and inertia",
            "mass": M_POLE,
            "inertia": [I_COM, I_COM, 2.0e-5],
            "pos": [L_COM * math.sin(th0), 0.0, Z_PIVOT + L_COM * math.cos(th0)],
            "rot": [0.0, THETA0_DEG, 0.0],
        },
    )
    m.add_component(
        "revolute",
        name="Pivot",
        params={"pos": [0.0, 0.0, Z_PIVOT], "axis": [0.0, 1.0, 0.0]},
    )
    m.connect("CartDrive", "Cart", interface_a="slider", interface_b="frame")
    m.connect("CartDrive", "Track", interface_a="guide", interface_b="frame")
    m.connect("Pivot", "Pole", interface_a="A", interface_b="frame")
    m.connect("Pivot", "Cart", interface_a="B", interface_b="frame")


def build_training_model(t_end: float = 2.0, dt: float = 0.002) -> po.Model:
    """Pure 3D mechanics model supporting fast in-place `t = 0` snapshot resets on `VecEnv`."""
    m = po.Model("cartpole_rl_train")
    _add_cartpole_mechanics(m)
    m.set_study(kind="transient", integrator="hht", gravity=[0.0, 0.0, -9.81], t_end=t_end, dt=dt, out_dt=0.01)
    return m


def build_multiphysics_validation_model(policy_json: str, t_end: float = 4.0, dt: float = 0.001) -> po.Model:
    """Coupled sim-to-real model: 3D mechanics + 100 Hz delayed `ctl_onnx` + motor Joule thermal network."""
    m = po.Model("cartpole_sim2real_multiphysics")
    _add_cartpole_mechanics(m)

    # Control-graph state sensors -> ctl_onnx neural policy -> CartDrive force actuator
    m.add_component("ctl_sensor", name="CartPos", params={"meas": "CartDrive | position", "scale": 1.0, "offset": 0.0, "default_val": 0.0})
    m.add_component("ctl_sensor", name="CartVel", params={"meas": "CartDrive | speed", "scale": 1.0, "offset": 0.0, "default_val": 0.0})
    m.add_component(
        "ctl_sensor",
        name="PoleAngle",
        params={"meas": "Pole | orientation pitch (Y)", "scale": math.pi / 180.0, "offset": 0.0, "default_val": math.radians(THETA0_DEG)},
    )
    m.add_component("ctl_sensor", name="PoleRate", params={"meas": "Pole | angular velocity y", "scale": 1.0, "offset": 0.0, "default_val": 0.0})

    m.add_component(
        "ctl_onnx",
        name="Policy",
        params={
            "model_path": "",
            "weights_json": policy_json,
            "n_in": 4,
            "n_out": 1,
            "rate": 100.0,        # 100 Hz sampled-data ZOH
            "delay_steps": 1,     # 1-tick (10 ms) inference + actuator latency
            "action_scale": 1.0,
            "action_min": -U_LIMIT,
            "action_max": U_LIMIT,
        },
    )
    m.add_component(
        "ctl_actuator",
        name="CartForceAct",
        params={"target": "CartDrive | fn", "scale": 1.0, "offset": 0.0, "u_min": -U_LIMIT, "u_max": U_LIMIT},
    )

    m.connect("CartPos", "Policy", interface_a="out", interface_b="in1")
    m.connect("CartVel", "Policy", interface_a="out", interface_b="in2")
    m.connect("PoleAngle", "Policy", interface_a="out", interface_b="in3")
    m.connect("PoleRate", "Policy", interface_a="out", interface_b="in4")
    m.connect("Policy", "CartForceAct", interface_a="out1", interface_b="in")

    # Electro-thermal Joule loss coupling: P_cu = (F / K_f)^2 * R_w -> winding thermal mass -> ambient
    m.add_component(
        "ctl_math",
        name="JouleLoss",
        params={"op": "CustomExpr", "expr": f"(u1 / {MOTOR_KF})^2 * {MOTOR_RW}"},
    )
    m.add_component(
        "ctl_actuator",
        name="MotorHeatAct",
        params={"target": "MotorHeat | P", "scale": 1.0, "offset": 0.0, "u_min": 0.0, "u_max": 500.0},
    )
    m.add_component("th_heat_source", name="MotorHeat", params={"P": 0.0})
    m.add_component("th_mass", name="Winding", params={"mode": "Heat capacity", "c": WINDING_C, "T0": T_AMB})
    m.add_component("th_conduction", name="HousingLoss", params={"mode": "Thermal conductance", "g": HOUSING_G})
    m.add_component("th_temperature", name="Ambient", params={"T": T_AMB})

    m.connect("Policy", "JouleLoss", interface_a="out1", interface_b="in1")
    m.connect("JouleLoss", "MotorHeatAct", interface_a="out", interface_b="in")
    m.connect("MotorHeat", "Winding", interface_a="node", interface_b="node")
    m.connect("HousingLoss", "Winding", interface_a="a", interface_b="node")
    m.connect("HousingLoss", "Ambient", interface_a="b", interface_b="node")

    m.set_study(kind="transient", integrator="hht", gravity=[0.0, 0.0, -9.81], t_end=t_end, dt=dt, out_dt=0.01)
    return m


def train_policy_cem(
    num_envs: int = 8,
    generations: int = 8,
    elite_k: int = 3,
    action_repeat: int = 5,
    horizon_steps: int = 200,
    seed: int = 42,
) -> Tuple[np.ndarray, float, float]:
    """Runs parallel Cross-Entropy Method (CEM) policy search on `pyomp.VecEnv`."""
    m_train = build_training_model(t_end=horizon_steps * action_repeat * 0.002, dt=0.002)
    ve = m_train.vec_env(
        num_envs=num_envs,
        inputs=["CartDrive | Force"],
        outputs=[
            "CartDrive | position",
            "CartDrive | speed",
            "Pole | orientation pitch (Y)",
            "Pole | angular velocity y",
        ],
        action_repeat=action_repeat,
    )
    print(f"[train] VecEnv ready: {ve.num_envs} parallel envs, dt_ctrl={ve.dt:.3f} s, can_reset_in_place={ve.can_reset_in_place}")

    rng = np.random.default_rng(seed)
    mu = np.array([6.0, 8.0, 55.0, 14.0], dtype=np.float64)
    sigma = np.array([6.0, 6.0, 25.0, 8.0], dtype=np.float64)
    sigma_floor = np.array([0.4, 0.4, 2.0, 0.5], dtype=np.float64)

    w1 = HADAMARD_4 * STATE_SCALE[None, :]
    best_k = mu.copy()
    best_ret = -np.inf
    total_phys_steps = 0
    zero_copy_verified = False

    t_start = time.perf_counter()
    for gen in range(generations):
        candidates = np.maximum(rng.normal(mu, sigma, size=(num_envs, 4)), 0.5)
        candidates[0] = best_k if gen > 0 else mu
        w2_batch = (candidates / STATE_SCALE[None, :]) @ HADAMARD_4.T  # (N, 4)

        obs, info0 = ve.reset()
        assert info0["in_place_reset"].all(), "expected fast in-place t=0 snapshot reset"

        returns = np.zeros(num_envs, dtype=np.float64)
        fallen = np.zeros(num_envs, dtype=bool)
        for _ in range(horizon_steps):
            # Zero-copy DLPack observation hand-off (same protocol used by torch.from_dlpack / jax.dlpack.from_dlpack)
            dl_obs = po.as_dlpack(obs)
            obs_view = np.from_dlpack(dl_obs)
            if not zero_copy_verified:
                assert dl_obs.__dlpack_device__() == (1, 0)
                assert obs_view.ctypes.data == obs.ctypes.data
                zero_copy_verified = True

            states = obs_view.copy()
            states[:, 2] *= math.pi / 180.0  # pitch deg -> rad
            actions = eval_batch_mlp(states, w1, w2_batch)
            obs, _, term, _, _ = ve.step(actions)
            total_phys_steps += num_envs * action_repeat

            x, xd = obs[:, 0], obs[:, 1]
            th = obs[:, 2] * (math.pi / 180.0)
            thd = obs[:, 3]
            u = actions[:, 0]
            fallen |= term | (np.abs(th) > math.radians(35.0)) | (np.abs(x) > 1.5)
            step_cost = 5.0 * x**2 + 0.5 * xd**2 + 80.0 * th**2 + 4.0 * thd**2 + 0.02 * u**2
            returns -= np.where(fallen, 25.0 + step_cost, step_cost) * ve.dt

        order = np.argsort(returns)[::-1]
        elites = candidates[order[:elite_k]]
        mu = elites.mean(axis=0)
        sigma = np.maximum(elites.std(axis=0), sigma_floor)
        if returns[order[0]] > best_ret:
            best_ret = float(returns[order[0]])
            best_k = candidates[order[0]].copy()

        print(
            f"  gen {gen:2d}: best_ret={returns[order[0]]:8.3f}  mean_ret={returns.mean():8.3f}  "
            f"k=[{best_k[0]:5.2f}, {best_k[1]:5.2f}, {best_k[2]:6.2f}, {best_k[3]:5.2f}]"
        )

    elapsed = time.perf_counter() - t_start
    throughput = total_phys_steps / max(elapsed, 1e-9)
    print(
        f"[train] Done in {elapsed:.2f} s ({total_phys_steps:,} physics steps -> {throughput:,.0f} steps/s, "
        f"zero-copy DLPack verified={zero_copy_verified})"
    )
    return best_k, best_ret, throughput


def main() -> None:
    best_k, best_ret, throughput = train_policy_cem()

    w1, w2 = gains_to_mlp(best_k)
    policy_json = export_ctl_onnx_json(w1, w2)
    print(f"[export] Exported 4->4(tanh)->1(linear) ctl_onnx JSON ({len(policy_json)} bytes)")

    # Deploy into coupled 3D mechanics + delayed ctl_onnx + motor thermal validation model
    m_val = build_multiphysics_validation_model(policy_json, t_end=4.0, dt=0.001)
    res = m_val.run()

    t = res.time()
    theta_deg = res["Pole | orientation pitch (Y)"]
    cart_x = res["CartDrive | position"]
    force = res["CartDrive | force"]
    t_winding = res["Winding | temperature"]

    peak_theta = float(np.max(np.abs(theta_deg)))
    final_theta = float(np.max(np.abs(theta_deg[t >= 3.0])))
    peak_x = float(np.max(np.abs(cart_x)))
    final_x = float(abs(cart_x[-1]))
    peak_force = float(np.max(np.abs(force)))
    t_peak = float(np.max(t_winding))
    delta_t = t_peak - T_AMB
    thermal_margin = T_LIMIT - t_peak

    print("\n=== Sim-to-Real Multiphysics Validation Summary ===")
    print(f"  Training throughput   : {throughput:,.0f} physics steps/s (best CEM return {best_ret:.3f})")
    print(f"  Policy deployment     : ctl_onnx 100 Hz ZOH, 1-tick (10 ms) latency, +-{U_LIMIT:.0f} N clamp")
    print(f"  Pole angle tracking   : theta_0={THETA0_DEG:.1f} deg -> peak={peak_theta:.2f} deg -> tail |theta|={final_theta:.3f} deg (t >= 3 s)")
    print(f"  Cart excursion        : peak |x|={peak_x:.3f} m -> final |x|={final_x:.3f} m, peak force={peak_force:.2f} N")
    print(f"  Motor winding thermal : T_0={T_AMB:.2f} K -> T_peak={t_peak:.2f} K (Delta T=+{delta_t:.2f} K)")
    print(f"  Thermal safety margin : {thermal_margin:.2f} K below {T_LIMIT:.2f} K rated limit")


if __name__ == "__main__":
    main()
