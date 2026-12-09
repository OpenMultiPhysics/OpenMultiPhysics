"""A lumped thermal plant shared by the examples: heater -> thermal mass -> conductance -> ambient.

    C dT/dt = P - G (T - T_amb),   C = 500 J/K,  G = 10 W/K (or the case parameter [g]),  T_amb = 300 K

Step response for a constant heater power P: T(t) = T_amb + P/G (1 - exp(-t G / C)), time constant C/G = 50 s.
"""
import pyomp as po

C = 500.0
G = 10.0
T_AMB = 300.0


def build(name: str = "thermal plant", g_param: bool = False, t_end: float = 200.0, dt: float = 0.5) -> po.Model:
    m = po.Model(name)
    m.add_component("th_heat_source", name="Heater", params={"P": 0})
    m.add_component("th_mass", name="Plant", params={"mode": "Heat capacity", "c": C, "T0": T_AMB})
    m.add_component("th_conduction", name="Loss", params={"mode": "Thermal conductance", "g": "[g]" if g_param else G})
    m.add_component("th_temperature", name="Ambient", params={"T": T_AMB})
    m.connect("Heater", "Plant", interface_a="node", interface_b="node")
    m.connect("Loss", "Plant", interface_a="a", interface_b="node")
    m.connect("Loss", "Ambient", interface_a="b", interface_b="node")
    m.set_study(kind="transient", t_end=t_end, dt=dt, out_dt=1.0, gravity=[0, 0, 0])
    if g_param:
        m.set_case_param("g", G, unit="W/K", description="thermal conductance to ambient")
    return m
