"""Reinforcement-learning style `step(u) -> y` loop: tune a proportional heater controller by random search.

The environment is the lumped thermal plant of `_thermal_plant.py`. The action is the heater power [W] (the live control
'Heater | Heat flow'), the observation the plant temperature [K]. The reward penalizes the squared tracking error of a
330 K set-point. A policy `P = Kp (T_set - T)` has the closed-loop steady state T_ss = (Kp T_set + G T_amb) / (Kp + G),
which the best policy found is compared with.

Run:  python examples/rl_step_loop.py
"""
import numpy as np

import _thermal_plant as plant

T_SET = 330.0


def main() -> None:
    m = plant.build("rl thermal plant", t_end=200.0, dt=0.5)
    env = m.env(
        inputs=["Heater | Heat flow"],
        outputs=["Plant | temperature"],
        reward=lambda obs, act, t: -float((obs[0] - T_SET) ** 2),  # integral of the squared error, 1 s per agent step
        action_repeat=2,  # the agent acts every 1 s
    )
    print(f"actions {env.action_names} in [{env.action_low[0]:g}, {env.action_high[0]:g}], observations {env.observation_names}")

    def rollout(kp: float):
        obs, _ = env.reset()
        total = 0.0
        while True:
            action = [kp * (T_SET - obs[0])]
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            if terminated or truncated:
                return total, float(obs[0])

    rng = np.random.default_rng(0)
    best_kp, (best_ret, best_final) = 1.0, rollout(1.0)
    for it in range(12):
        kp = float(np.clip(best_kp * np.exp(rng.normal(0.0, 0.6)), 0.1, 200.0))
        ret, final = rollout(kp)
        if ret > best_ret:
            best_kp, best_ret, best_final = kp, ret, final
        print(f"iteration {it:2d}: Kp = {kp:8.3f}  return = {ret:12.1f}  best Kp = {best_kp:8.3f}")

    t_ss = (best_kp * T_SET + plant.G * plant.T_AMB) / (best_kp + plant.G)
    print(f"best Kp = {best_kp:.3f}: final temperature {best_final:.2f} K, analytic steady state {t_ss:.2f} K")


if __name__ == "__main__":
    main()
