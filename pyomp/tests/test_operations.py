"""Every operation of the tool layer as a method of Model, the generated stub, and Model.fork.

Reference for the run check: RC step response (el_rc_step: V0 = 5 V, R = 1 kOhm, C = 1 uF), the capacitor voltage
tends to V0; a fork with R doubled keeps the same final value, and the original model keeps R = 1 kOhm.
"""
import os
import re

import pytest


def stub_names():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", "python", "pyomp", "_ops.pyi"), encoding="utf-8") as f:
        return set(re.findall(r"^    def ([a-z_0-9]+)\(", f.read(), flags=re.M)) - {"call"}


def test_operations_are_methods_with_keyword_arguments(po):
    m = po.load_example("el_rc_step")
    assert m.model_summary() == m.call("model_summary")
    assert m.describe_component(kind="el_resistor") == m.call("describe_component", kind="el_resistor")
    assert m.fatigue_analysis.__name__ == "fatigue_analysis"
    assert "fatigue_analysis" in dir(m) and "run_doe" in dir(m)


def test_unknown_names_are_attribute_errors(po):
    m = po.Model("empty")
    assert not hasattr(m, "no_such_operation")
    assert not hasattr(m, "_private")
    with pytest.raises(AttributeError, match="no_such_operation"):
        m.no_such_operation()


def test_hand_written_methods_take_precedence(po):
    # `validate` and `summary` are methods of the class; `__getattr__` is not consulted for them
    assert po.Model.validate.__qualname__ == "Model.validate"
    m = po.Model("empty")
    assert isinstance(m.summary(), str)


def test_stub_lists_exactly_the_operations_of_the_native_layer(po):
    assert stub_names() == set(po.tools())


def test_fork_is_an_independent_copy(po):
    m = po.load_example("el_rc_step")
    before = m.project
    f = m.fork()
    assert f.project == before and f.results is None
    f.call("add_component", kind="el_resistor", name="Extra")
    assert len(f.components) == len(before["components"]) + 1
    assert m.project == before, "editing the fork must not change the original"
    m.call("add_component", kind="el_capacitor", name="Other")
    assert all(c["name"] != "Other" for c in f.components)
