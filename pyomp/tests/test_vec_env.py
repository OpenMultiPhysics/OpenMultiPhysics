"""Tests for fast in-place reset, BoxSpace, and Rayon-parallel VecEnv."""
from __future__ import annotations

import numpy as np
import pytest


def _phys_indices(names):
    return [
        i
        for i, n in enumerate(names)
        if "wall time" not in n.lower()
        and "real-time factor" not in n.lower()
        and "newton iterations" not in n.lower()
    ]


def test_stepper_reset_in_place_matches_initial_trajectory(po):
    m = po.load_example("pendulum")
    s = m.stepper()
    assert s.can_reset_in_place
    phys = _phys_indices(s.output_names)

    y0 = s.step(n=5)
    t1 = s.time
    assert abs(t1 - 5 * s.dt) < 1e-12

    obs_r, used_in_place = s.reset_in_place()
    assert used_in_place
    assert abs(s.time) < 1e-12
    assert obs_r.shape == (len(s.output_names),)

    y1 = s.step(n=5)
    assert np.allclose(y0[phys], y1[phys], atol=1e-12)

    # In-place gravity mutation updates physics without rebuilding
    s.reset_in_place()
    s.set_gravity([0.0, 0.0, 0.0])
    y_zero_g = s.step(n=5)
    assert not np.allclose(y_zero_g[phys], y0[phys], atol=1e-6)


def test_box_space_sampling_and_containment(po):
    sp = po.BoxSpace(low=[-1.0, -2.0], high=[1.0, 2.0])
    assert sp.shape == (2,)
    sp.seed(123)
    sample = sp.sample()
    assert sample.shape == (2,)
    assert sp.contains(sample)
    assert not sp.contains([2.5, 0.0])


def test_vec_env_parallel_stepping_and_partial_reset(po):
    m = po.load_example("pendulum")
    ve = m.vec_env(num_envs=4)
    assert ve.num_envs == 4
    assert ve.can_reset_in_place
    phys = _phys_indices(ve.observation_names)

    obs0, info0 = ve.reset(seed=7)
    assert obs0.shape == (4, len(ve.observation_names))
    assert info0["in_place_reset"].all()

    for _ in range(10):
        obs1, rew, term, trunc, info = ve.step(None)
    assert obs1.shape == obs0.shape
    assert rew.shape == (4,)
    assert not term.any() and not trunc.any()
    assert np.allclose(info["time"], 10 * ve.dt)
    # Identical initial conditions produce identical trajectories across parallel workers
    for i in range(1, 4):
        assert np.allclose(obs1[i, phys], obs1[0, phys], atol=1e-12)

    # Partial reset only resets selected indices
    obs2, info2 = ve.reset(indices=[0, 2])
    assert abs(info2["time"][0]) < 1e-12 and abs(info2["time"][2]) < 1e-12
    assert abs(info2["time"][1] - 10 * ve.dt) < 1e-12
    assert abs(info2["time"][3] - 10 * ve.dt) < 1e-12
    assert np.allclose(obs2[0, phys], obs0[0, phys], atol=1e-12)
    assert np.allclose(obs2[1, phys], obs1[1, phys], atol=1e-12)
