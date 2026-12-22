use crate::prelude::*;

/// Direct-acting piezo common-rail injector: the circuit charges a piezo stack, the stack lifts the needle.
pub fn build() -> Project {
    let mut b = B::new(
        "Piezo injector - stack actuator lifting the needle of a 1600 bar nozzle",
        "A driver pulse (0 → 160 V, 0.15 ms ramps, 1 ms plateau, from t = 0.5 ms) charges a multilayer piezo stack (free stroke 40 µm and blocking force 3000 N at 160 V, 6 µF, 5 g moving mass, ζ = 0.1) through 10 Ω. The stack lifts the needle of a diesel injector directly (stroke ratio 1, 2 µm lash, contact stiffness 2·10⁷ N/m) against its 20 N preload, a 10⁵ N/m spring and the rail pressure on 0.5 mm² of net needle area; the nozzle (1.5 mm seat at 45°, C_d 0.8; 8 holes of 110 µm, C_d 0.8) sprays diesel test oil from a 1600 bar rail into a 60 bar chamber (the nozzle back pressure is the fixed attribute p_back and the injector's 'cyl' interface is left open: the bench isolates the stack and needle dynamics; the injector coupled to a gas cylinder is 'Diesel injector spraying into a motored cylinder' in this group). Checks of the linear piezo law F = n·V − k·x (n = F_block/V_nom = 18.75 N/V, k = F_block/x_free = 7.5·10⁷ N/m; resonance √(k/m)/2π = 19.5 kHz, resolved by the 1 µs step): the needle opens once the contact force reaches F₀ = 20 N + 1540 bar × 0.5 mm² = 97 N; on the plateau the stack stands where n·V = k·x_s + F with F = F₀ + 10⁵ N/m·x_n = 100.2 N, so Stack | stack stroke = 38.66 µm (1.34 µm below the free stroke), and the needle lifts x_n = (x_s − lash − F₀/k_c)/(1 + k_spring/k_c) = 31.66 µm (Injector | needle lift). With that lift the seat area C_d·π·d_s·sin α·x = 0.0844 mm² in series with the holes C_d·n·π·d_h²/4 = 0.0608 mm² gives A_eff = 0.0493 mm², and Bernoulli with ρ = 852 kg/m³ (Tait, mean pressure 830 bar) gives ṁ = A_eff·√(2·Δp·ρ) = 25.3 mg/ms (Injector | injection rate) on the plateau, about 28 mg per shot (Injector | injected mass). Electrically the stack takes the charge q = C₀·V + n·x_s = 0.935 mC (clamped capacitance C₀ = C − n²/k = 1.31 µF), and its current dies out within a few R·C = 60 µs after each ramp. The needle force reaches the stack one step later (explicit exchange between the circuit and the hydraulics, stable while k_c·Δt = 20 N·s/m stays below the stack damping 2ζ·√(k·m) = 122 N·s/m).",
    );
    let src = b.add(
        "el_vsource",
        "Driver",
        0.0,
        -200.0,
        &[("wave", ch("Pulse")), ("v1", n(0.0)), ("v2", n(160.0)), ("delay", n(0.5e-3)), ("rise", n(0.15e-3)), ("fall", n(0.15e-3)), ("width", n(1.0e-3)), ("period", n(0.0))],
    );
    let r = b.add("el_resistor", "R", 200.0, -260.0, &[("r", n(10.0))]);
    let stack = b.add(
        "el_piezo",
        "Stack",
        400.0,
        -200.0,
        &[("v_nom", n(160.0)), ("x_free", n(40.0)), ("f_block", n(3000.0)), ("c", n(6.0)), ("m_eff", n(5.0)), ("zeta", n(0.1)), ("k_load", n(0.0))],
    );
    let gnd = b.add("el_ground", "Ground", 200.0, -100.0, &[]);
    b.con(src, "p", r, "p");
    b.con(r, "n", stack, "p");
    b.con(stack, "n", gnd, "p");
    b.con(src, "n", gnd, "p");
    let rail = b.add("hyd_ambient", "Rail", 0.0, 100.0, &[("fluid", ch("Diesel fuel (ISO 4113 test oil)")), ("p", f(FnSpec::Const { v: 1600.0 })), ("T", f(FnSpec::Const { v: 313.15 }))]);
    let line = b.add("hyd_pipe", "InjectorLine", 200.0, 100.0, &[("len", n(0.1)), ("d", n(3.0)), ("rough", n(1.5))]);
    let inj = b.add(
        "hyd_injector",
        "Injector",
        400.0,
        100.0,
        &[
            ("drive", ch("Piezo stack (act interface)")),
            ("ratio", n(1.0)),
            ("lash", n(2.0)),
            ("x_max", n(80.0)),
            ("k_spring", n(1e5)),
            ("f_pre", n(20.0)),
            ("a_hyd", n(0.5)),
            ("k_c", n(2e7)),
            ("d_seat", n(1.5)),
            ("seat_angle", n(45.0)),
            ("cd_seat", n(0.8)),
            ("n_holes", i(8)),
            ("d_hole", n(110.0)),
            ("cd_hole", n(0.8)),
            ("p_back", n(60.0)),
        ],
    );
    b.con(rail, "node", line, "in");
    b.con(line, "out", inj, "in");
    b.con(stack, "act", inj, "act");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 3e-3;
    s.dt = 1e-6;
    s.out_dt = 2e-6; // 25 samples per period of the 19.5 kHz stack resonance
    s.gravity = [0.0; 3];
    b.p
}
