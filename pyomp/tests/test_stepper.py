"""step(u) -> y: a stepped model against the analytic response (needs the built extension; not run by CI yet)."""
import numpy as np
import pytest

import _thermal_plant as plant


def stepper(po, **kw):
    m = plant.build("pytest stepper", t_end=100.0, dt=0.25)
    return m.stepper(inputs=["Heater | Heat flow"], outputs=["Plant | temperature"], **kw)


def test_inputs_and_outputs_are_named_like_the_tools(po):
    s = stepper(po)
    assert s.input_names == ["Heater | Heat flow"]
    assert s.output_names == ["Plant | temperature"]
    assert s.dt == pytest.approx(0.25)
    assert s.input_low[0] < 0.0 < s.input_high[0]


def test_step_response_matches_the_analytic_solution(po):
    s = stepper(po)
    y0 = s.reset()
    assert y0[0] == pytest.approx(plant.T_AMB)
    p = 500.0
    for k in range(1, 201):  # 50 s
        y = s.step([p])
    t = s.time
    assert t == pytest.approx(50.0)
    exact = plant.T_AMB + p / plant.G * (1.0 - np.exp(-t * plant.G / plant.C))
    assert abs(y[0] - exact) < 0.3


def test_held_input_and_dict_form(po):
    s = stepper(po)
    s.reset()
    a = s.step({"Heater | Heat flow": 300.0}, n=40)
    b = s.step(None, n=40)  # the input stays set
    assert b[0] > a[0]


def test_reset_restarts_from_time_zero(po):
    s = stepper(po)
    s.step([500.0], n=100)
    y = s.reset()
    assert s.time == 0.0 and y[0] == pytest.approx(plant.T_AMB)


def test_wrong_number_of_inputs_is_an_error(po):
    s = stepper(po)
    with pytest.raises(ValueError):
        s.step([1.0, 2.0])


def test_env_clips_actions_and_truncates_at_the_end(po):
    m = plant.build("pytest env", t_end=5.0, dt=0.25)
    env = m.env(inputs=["Heater | Heat flow"], outputs=["Plant | temperature"], reward=lambda o, a, t: float(-o[0]))
    obs, info = env.reset()
    assert obs.shape == (1,)
    truncated = False
    steps = 0
    while not truncated:
        obs, reward, terminated, truncated, info = env.step([1e9])  # clipped to the control's range
        assert not terminated and reward == pytest.approx(-obs[0])
        steps += 1
    assert steps == 20 and info["time"] == pytest.approx(5.0)
    assert obs[0] < plant.T_AMB + 20.0  # at most the upper bound of the control acted for 5 s
