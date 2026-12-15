#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Horn profiles in the frequency domain: a 1 m pipe with a 20 mm throat (closed, volume-velocity source) and a 200 mm mouth (pressure release), whose cross-section
/// is given by the case choice: 'Exponential horn' (generated from the end diameters), 'Area table A(x)' (the same exponential area as a table of 21 points) and 'Conical
/// (linear diameter)'. Webster's horn equation p'' + (S'/S) p' + k^2 p = 0 with S = S0 exp(m x), m = ln(100)/L = 4.605 1/m, has the solutions p = exp(-m x/2) (A cos(kappa x) + B sin(kappa x))
/// with kappa^2 = k^2 - m^2/4: the horn cuts off below f_c = m c/(4 pi) = 127 Hz and, with a rigid throat and p(L) = 0 at the mouth, resonates where 2 kappa cos(kappa L) + m sin(kappa L) = 0.
/// For the cone with the apex at distance r1 = a1 L/(a2 - a1) = 0.111 m behind the throat the spherical waves resonate where k r1 cos(kL) + sin(kL) = 0.
pub fn build() -> Project {
    let mut b = B::new(
        "Horn profiles - exponential horn cut-off, area table and cone resonances (cases)",
        concat!(
            "A 1 m horn of 20 mm throat and 200 mm mouth diameter (area ratio 100, 100 cells, lossless, air at 300 K) is excited at the closed throat by a volume-velocity source; its mouth is the ideal pressure release of a Gas Ambient. The cases change the profile of the pipe: 'Exponential horn' (Profile = Exponential horn between the end diameters), 'Area table A(x)' (Profile = Area table: the area of the exponential horn tabulated at 21 stations, 5 cm apart, interpolated linearly) and 'Conical (linear diameter)'. The frequency study sweeps 20 to 700 Hz in 0.5 Hz steps.
",
            "Analytic check (Webster's horn equation; Kinsler et al., Fundamentals of Acoustics): for S = S0 exp(m x), m = ln(100)/1 m = 4.605 1/m, the horn cuts off below f_c = m c/(4 pi) = 127 Hz (c = 347.8 m/s, the speed of sound of the simulated air). With a rigid throat and p = 0 at the mouth the resonances solve 2 kappa cos(kappa L) + m sin(kappa L) = 0 with f = c/(2 pi) sqrt(kappa^2 + m^2/4): 182.0, 311.5, 467.7 and 632.8 Hz (the pressure at the source peaks at 182.0, 311.5, 467.5 and 633.0 Hz for the exponential horn, and at 182.0, 311.5, 467.5 and 633.0 Hz for the area table, with peak amplitudes within 3 %); there is no resonance below the cut-off, the first is above it. The cone of the linear-diameter profile (apex 0.111 m behind the throat) resonates where k r1 cos(kL) + sin(kL) = 0: 157.0, 316.5, 479.3 and 645.1 Hz (simulated 157.0, 316.5, 479.0 and 645.0 Hz), a different series from the exponential horn.",
        ),
    );
    let source = b.add(
        "gas_source",
        "Source",
        100.0,
        100.0,
        &[
            ("q_amp", n(0.0001)),
            ("anechoic", no()),
        ],
    );
    let horn = b.add(
        "gas_pipe",
        "Horn",
        300.0,
        100.0,
        &[
            ("length", n(1.0)),
            ("d_a", n(0.02)),
            ("d_b", n(0.2)),
            ("profile", Value::Param("profile".into())),
            ("area_tab", f(FnSpec::Table { pts: vec![[0.0, 0.0003141592653589793], [0.05, 0.0003955030825110061], [0.1, 0.0004979088810160309], [0.15, 0.0006268301430690797], [0.2, 0.0007891323959882378], [0.25, 0.0009934588265796101], [0.3, 0.0012506905623522859], [0.35, 0.0015745261312364298], [0.4, 0.0019822109581474996], [0.45, 0.0024954557467487524], [0.5, 0.0031415926535897937], [0.55, 0.003955030825110062], [0.6, 0.004979088810160309], [0.65, 0.0062683014306907986], [0.7, 0.007891323959882377], [0.75, 0.009934588265796108], [0.8, 0.01250690562352286], [0.85, 0.0157452613123643], [0.9, 0.019822109581475008], [0.95, 0.02495455746748753], [1.0, 0.03141592653589794]] })),
            ("ncells", i(100)),
            ("losses", no()),
        ],
    );
    let mouth = b.add(
        "gas_ambient",
        "Mouth",
        500.0,
        100.0,
        &[
            ("term", ch("Pressure release (p = 0)")),
        ],
    );
    b.add(
        "gas_setup",
        "GasSetup",
        300.0,
        260.0,
        &[
        ],
    );
    b.con(source, "node", horn, "a");
    b.con(horn, "b", mouth, "node");
    b.p.cases.cases = vec![Case { name: "Exponential horn".into(), active: true }, Case { name: "Area table A(x)".into(), active: true }, Case { name: "Conical (linear diameter)".into(), active: true }];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "profile".into(), description: String::new(), options: vec!["Exponential horn".into(), "Area table A(x)".into(), "Conical (linear diameter)".into()], values: vec!["Exponential horn".into(), "Area table A(x)".into(), "Conical (linear diameter)".into()] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Frequency;
s.gravity = [0.0, 0.0, 0.0];
s.f_min = 20.0;
s.f_max = 700.0;
s.n_freq = 1361;
s.freq_log = false;
    b.p
}
