//! Unit families and conversions for display: attribute inputs keep their stored value in the unit of
//! the attribute definition (mostly SI), and the GUI can show / accept it in any other unit of the same
//! family; plots can show a channel in another unit of its family.
//!
//! Every unit of a family maps to the family's reference unit by `ref = value · factor + offset`
//! (the offset is non-zero only for temperatures).

/// One unit of a family.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Unit {
    pub name: &'static str,
    /// reference units per one of this unit
    pub factor: f64,
    /// reference value of zero of this unit (temperatures)
    pub offset: f64,
}

const fn u(name: &'static str, factor: f64) -> Unit {
    Unit { name, factor, offset: 0.0 }
}

const PI: f64 = std::f64::consts::PI;

/// Unit families. The first entry of each is the reference unit.
pub const FAMILIES: &[(&str, &[Unit])] = &[
    (
        "length",
        &[u("m", 1.0), u("mm", 1e-3), u("cm", 1e-2), u("km", 1e3), u("µm", 1e-6), u("in", 0.0254), u("ft", 0.3048)],
    ),
    ("area", &[u("m²", 1.0), u("mm²", 1e-6), u("cm²", 1e-4), u("in²", 6.4516e-4)]),
    ("volume", &[u("m³", 1.0), u("L", 1e-3), u("cm³", 1e-6), u("mm³", 1e-9), u("in³", 1.6387064e-5)]),
    ("mass", &[u("kg", 1.0), u("g", 1e-3), u("t", 1e3), u("lb", 0.45359237)]),
    ("time", &[u("s", 1.0), u("ms", 1e-3), u("µs", 1e-6), u("ns", 1e-9), u("ps", 1e-12), u("min", 60.0), u("h", 3600.0)]),
    ("angle", &[u("rad", 1.0), u("deg", PI / 180.0), u("rev", 2.0 * PI)]),
    ("angular velocity", &[u("rad/s", 1.0), u("rpm", 2.0 * PI / 60.0), u("deg/s", PI / 180.0), u("rev/s", 2.0 * PI)]),
    ("angular acceleration", &[u("rad/s²", 1.0), u("deg/s²", PI / 180.0)]),
    ("frequency", &[u("Hz", 1.0), u("kHz", 1e3), u("MHz", 1e6), u("GHz", 1e9)]),
    ("velocity", &[u("m/s", 1.0), u("mm/s", 1e-3), u("km/h", 1.0 / 3.6), u("mph", 0.44704), u("ft/s", 0.3048)]),
    ("acceleration", &[u("m/s²", 1.0), u("mm/s²", 1e-3), u("g", 9.80665)]),
    ("force", &[u("N", 1.0), u("kN", 1e3), u("mN", 1e-3), u("MN", 1e6), u("lbf", 4.4482216152605)]),
    ("torque", &[u("N·m", 1.0), u("kN·m", 1e3), u("N·mm", 1e-3), u("lbf·ft", 1.3558179483314)]),
    (
        "pressure",
        &[
            u("Pa", 1.0),
            u("kPa", 1e3),
            u("MPa", 1e6),
            u("GPa", 1e9),
            u("bar", 1e5),
            u("mbar", 100.0),
            u("psi", 6894.757293168),
            u("atm", 101325.0),
        ],
    ),
    ("energy", &[u("J", 1.0), u("mJ", 1e-3), u("kJ", 1e3), u("MJ", 1e6), u("Wh", 3600.0), u("kWh", 3.6e6)]),
    ("power", &[u("W", 1.0), u("mW", 1e-3), u("kW", 1e3), u("MW", 1e6), u("hp", 745.69987158227)]),
    (
        "temperature",
        &[
            u("K", 1.0),
            Unit { name: "°C", factor: 1.0, offset: 273.15 },
            Unit { name: "°F", factor: 5.0 / 9.0, offset: 273.15 - 32.0 * 5.0 / 9.0 },
        ],
    ),
    ("voltage", &[u("V", 1.0), u("mV", 1e-3), u("µV", 1e-6), u("kV", 1e3)]),
    ("current", &[u("A", 1.0), u("mA", 1e-3), u("µA", 1e-6), u("kA", 1e3)]),
    ("resistance", &[u("Ω", 1.0), u("mΩ", 1e-3), u("kΩ", 1e3), u("MΩ", 1e6)]),
    ("conductance", &[u("S", 1.0), u("mS", 1e-3), u("µS", 1e-6)]),
    ("inductance", &[u("H", 1.0), u("mH", 1e-3), u("µH", 1e-6), u("nH", 1e-9)]),
    ("capacitance", &[u("F", 1.0), u("mF", 1e-3), u("µF", 1e-6), u("nF", 1e-9), u("pF", 1e-12)]),
    ("magnetic flux", &[u("Wb", 1.0), u("mWb", 1e-3)]),
    ("charge", &[u("C", 1.0), u("mC", 1e-3), u("A·h", 3600.0), u("mA·h", 3.6)]),
    ("density", &[u("kg/m³", 1.0), u("g/cm³", 1e3), u("kg/L", 1e3)]),
    ("mass flow", &[u("kg/s", 1.0), u("g/s", 1e-3), u("kg/h", 1.0 / 3600.0), u("kg/min", 1.0 / 60.0)]),
    ("volume flow", &[u("m³/s", 1.0), u("L/s", 1e-3), u("L/min", 1.0 / 60000.0), u("m³/h", 1.0 / 3600.0)]),
    ("stiffness", &[u("N/m", 1.0), u("N/mm", 1e3), u("kN/m", 1e3), u("kN/mm", 1e6)]),
    ("damping", &[u("N·s/m", 1.0), u("kN·s/m", 1e3), u("N·s/mm", 1e3)]),
    ("rotational stiffness", &[u("N·m/rad", 1.0), u("N·m/deg", 180.0 / PI), u("kN·m/rad", 1e3)]),
    ("inertia", &[u("kg·m²", 1.0), u("g·cm²", 1e-7), u("kg·mm²", 1e-6)]),
    ("thermal resistance", &[u("K/W", 1.0), u("mK/W", 1e-3)]),
    ("heat capacity", &[u("J/K", 1.0), u("kJ/K", 1e3)]),
    ("specific heat", &[u("J/(kg·K)", 1.0), u("kJ/(kg·K)", 1e3)]),
];

/// Spellings of the same unit that appear in channel / attribute units.
const ALIASES: &[(&str, &str)] = &[
    ("m/s^2", "m/s²"),
    ("m/s2", "m/s²"),
    ("rad/s^2", "rad/s²"),
    ("N*m", "N·m"),
    ("Nm", "N·m"),
    ("N.m", "N·m"),
    ("m^2", "m²"),
    ("m^3", "m³"),
    ("kg/m^3", "kg/m³"),
    ("m^3/s", "m³/s"),
    ("°", "deg"),
    ("degC", "°C"),
    ("ohm", "Ω"),
    ("kg*m^2", "kg·m²"),
    ("KHz", "kHz"),
    ("khz", "kHz"),
    ("mhz", "MHz"),
    ("ghz", "GHz"),
    ("hz", "Hz"),
    ("N s/m", "N·s/m"),
];

fn canon(unit: &str) -> &str {
    let t = unit.trim();
    ALIASES.iter().find(|(a, _)| *a == t).map(|(_, c)| *c).unwrap_or(t)
}

/// The unit called `name` (aliases allowed) and its family.
pub fn find(name: &str) -> Option<(&'static str, &'static [Unit], Unit)> {
    let n = canon(name);
    FAMILIES.iter().find_map(|(fam, us)| us.iter().find(|x| x.name == n).map(|x| (*fam, *us, *x)))
}

/// Units the value of `unit` can be shown in (the unit itself first), or empty if `unit` belongs to no
/// known family (dimensionless, compound or unusual units).
pub fn alternatives(unit: &str) -> Vec<&'static str> {
    match find(unit) {
        Some((_, us, own)) => {
            std::iter::once(own.name).chain(us.iter().map(|x| x.name).filter(|n| *n != own.name)).collect()
        }
        None => vec![],
    }
}

/// Converts `v` from unit `from` to unit `to` (same family); `None` if either is unknown or the families differ.
pub fn convert(v: f64, from: &str, to: &str) -> Option<f64> {
    if canon(from) == canon(to) {
        return Some(v);
    }
    let (fa, _, a) = find(from)?;
    let (fb, _, b) = find(to)?;
    (fa == fb).then(|| (v * a.factor + a.offset - b.offset) / b.factor)
}

/// Converts `v` from `from` to `to`, or returns `v` unchanged when the conversion is not defined.
pub fn convert_or_same(v: f64, from: &str, to: &str) -> f64 {
    convert(v, from, to).unwrap_or(v)
}

/// Linear map `y_to = a · y_from + b` between two units of a family (for converting whole series / plot
/// axes); identity when not convertible.
pub fn affine(from: &str, to: &str) -> (f64, f64) {
    match (convert(0.0, from, to), convert(1.0, from, to)) {
        (Some(b), Some(one)) => (one - b, b),
        _ => (1.0, 0.0),
    }
}

// ---------------------------------------------------------------------------------------------------
// Dimensions and compound unit text (`N/m^2`, `kg·m²`, `W/(m·K)`): used by the expression checker
// (`expr.rs`) to tell whether a combination of quantities has the dimension an attribute needs.
// ---------------------------------------------------------------------------------------------------

/// Physical dimension: exponents of m, kg, s, A, K, mol, cd, each stored in twelfths so square and cube
/// roots of dimensioned quantities stay exact. Angles are dimensionless (rad, deg, rev are plain factors).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Dim(pub [i32; 7]);

const DEN: i32 = 12;
/// Base unit symbols in the order of [`Dim`].
const BASE_SYMBOLS: [&str; 7] = ["m", "kg", "s", "A", "K", "mol", "cd"];

const fn dm(l: i32, m: i32, t: i32, i: i32, th: i32, n: i32, j: i32) -> Dim {
    Dim([l * DEN, m * DEN, t * DEN, i * DEN, th * DEN, n * DEN, j * DEN])
}

impl Dim {
    pub const NONE: Dim = Dim([0; 7]);
    pub fn is_none(self) -> bool {
        self == Dim::NONE
    }
    pub fn mul(self, o: Dim) -> Dim {
        let mut r = self.0;
        for (a, b) in r.iter_mut().zip(o.0) {
            *a += b;
        }
        Dim(r)
    }
    pub fn div(self, o: Dim) -> Dim {
        let mut r = self.0;
        for (a, b) in r.iter_mut().zip(o.0) {
            *a -= b;
        }
        Dim(r)
    }
    /// `self^e`; `None` when an exponent would not be a multiple of 1/12.
    pub fn pow(self, e: f64) -> Option<Dim> {
        let mut r = self.0;
        for a in r.iter_mut() {
            let x = *a as f64 * e;
            if (x - x.round()).abs() > 1e-6 {
                return None;
            }
            *a = x.round() as i32;
        }
        Some(Dim(r))
    }
    /// Base-unit formula in plain ASCII, e.g. `kg*m/s^2`.
    pub fn formula(self) -> String {
        if self.is_none() {
            return "1".into();
        }
        let fmt = |sym: &str, e: i32| -> String {
            let g = gcd(e.abs(), DEN);
            let (n, d) = (e.abs() / g, DEN / g);
            match (n, d) {
                (1, 1) => sym.to_string(),
                (n, 1) => format!("{sym}^{n}"),
                (n, d) => format!("{sym}^({n}/{d})"),
            }
        };
        let num: Vec<String> = (0..7).filter(|&i| self.0[i] > 0).map(|i| fmt(BASE_SYMBOLS[i], self.0[i])).collect();
        let den: Vec<String> = (0..7).filter(|&i| self.0[i] < 0).map(|i| fmt(BASE_SYMBOLS[i], self.0[i])).collect();
        let n = if num.is_empty() { "1".to_string() } else { num.join("*") };
        match den.len() {
            0 => n,
            1 => format!("{n}/{}", den[0]),
            _ => format!("{n}/({})", den.join("*")),
        }
    }
    /// Human description: the quantity names of the unit families with this dimension, then the base-unit formula.
    pub fn describe(self) -> String {
        if self.is_none() {
            return "dimensionless".into();
        }
        let mut names: Vec<&str> = vec![];
        for (fam, us) in FAMILIES {
            if parse_unit(us[0].name).map(|u| u.dim == self).unwrap_or(false) && !names.contains(fam) {
                names.push(*fam);
            }
        }
        names.truncate(2);
        if names.is_empty() { self.formula() } else { format!("{} ({})", names.join(" / "), self.formula()) }
    }
}

fn gcd(a: i32, b: i32) -> i32 {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}

/// A unit as a map to SI: `si = value · factor + offset` (the offset is non-zero for °C and °F alone).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnitVal {
    pub dim: Dim,
    pub factor: f64,
    pub offset: f64,
}

/// (name, dimension, SI factor, SI offset, takes SI prefixes)
type Atom = (&'static str, Dim, f64, f64, bool);

const DIMLESS: Dim = Dim::NONE;
const LEN: Dim = dm(1, 0, 0, 0, 0, 0, 0);
const MASS: Dim = dm(0, 1, 0, 0, 0, 0, 0);
const TIME: Dim = dm(0, 0, 1, 0, 0, 0, 0);
const CUR: Dim = dm(0, 0, 0, 1, 0, 0, 0);
const TEMP: Dim = dm(0, 0, 0, 0, 1, 0, 0);
const FORCE: Dim = dm(1, 1, -2, 0, 0, 0, 0);
const PRESS: Dim = dm(-1, 1, -2, 0, 0, 0, 0);
const ENERGY: Dim = dm(2, 1, -2, 0, 0, 0, 0);
const POWER: Dim = dm(2, 1, -3, 0, 0, 0, 0);
const VOLT: Dim = dm(2, 1, -3, -1, 0, 0, 0);
const OHM: Dim = dm(2, 1, -3, -2, 0, 0, 0);

const ATOMS: &[Atom] = &[
    ("m", LEN, 1.0, 0.0, true),
    ("g", MASS, 1e-3, 0.0, true),
    ("s", TIME, 1.0, 0.0, true),
    ("A", CUR, 1.0, 0.0, true),
    ("K", TEMP, 1.0, 0.0, true),
    ("mol", dm(0, 0, 0, 0, 0, 1, 0), 1.0, 0.0, true),
    ("cd", dm(0, 0, 0, 0, 0, 0, 1), 1.0, 0.0, true),
    ("rad", DIMLESS, 1.0, 0.0, true),
    ("deg", DIMLESS, PI / 180.0, 0.0, false),
    ("°", DIMLESS, PI / 180.0, 0.0, false),
    ("rev", DIMLESS, 2.0 * PI, 0.0, false),
    ("%", DIMLESS, 0.01, 0.0, false),
    ("ppm", DIMLESS, 1e-6, 0.0, false),
    ("Hz", dm(0, 0, -1, 0, 0, 0, 0), 1.0, 0.0, true),
    ("rpm", dm(0, 0, -1, 0, 0, 0, 0), 2.0 * PI / 60.0, 0.0, false),
    ("N", FORCE, 1.0, 0.0, true),
    ("Pa", PRESS, 1.0, 0.0, true),
    ("bar", PRESS, 1e5, 0.0, true),
    ("atm", PRESS, 101325.0, 0.0, false),
    ("psi", PRESS, 6894.757293168, 0.0, false),
    ("J", ENERGY, 1.0, 0.0, true),
    ("Wh", ENERGY, 3600.0, 0.0, true),
    ("W", POWER, 1.0, 0.0, true),
    ("hp", POWER, 745.69987158227, 0.0, false),
    ("V", VOLT, 1.0, 0.0, true),
    ("Ω", OHM, 1.0, 0.0, true),
    ("\u{2126}", OHM, 1.0, 0.0, true),
    ("ohm", OHM, 1.0, 0.0, true),
    ("S", dm(-2, -1, 3, 2, 0, 0, 0), 1.0, 0.0, true),
    ("F", dm(-2, -1, 4, 2, 0, 0, 0), 1.0, 0.0, true),
    ("H", dm(2, 1, -2, -2, 0, 0, 0), 1.0, 0.0, true),
    ("Wb", dm(2, 1, -2, -1, 0, 0, 0), 1.0, 0.0, true),
    ("T", dm(0, 1, -2, -1, 0, 0, 0), 1.0, 0.0, true),
    ("C", dm(0, 0, 1, 1, 0, 0, 0), 1.0, 0.0, true),
    ("L", dm(3, 0, 0, 0, 0, 0, 0), 1e-3, 0.0, true),
    ("l", dm(3, 0, 0, 0, 0, 0, 0), 1e-3, 0.0, true),
    ("min", TIME, 60.0, 0.0, false),
    ("h", TIME, 3600.0, 0.0, false),
    ("hr", TIME, 3600.0, 0.0, false),
    ("t", MASS, 1e3, 0.0, false),
    ("lb", MASS, 0.45359237, 0.0, false),
    ("lbf", FORCE, 4.4482216152605, 0.0, false),
    ("in", LEN, 0.0254, 0.0, false),
    ("ft", LEN, 0.3048, 0.0, false),
    ("mph", dm(1, 0, -1, 0, 0, 0, 0), 0.44704, 0.0, false),
    ("°C", TEMP, 1.0, 273.15, false),
    ("degC", TEMP, 1.0, 273.15, false),
    ("°F", TEMP, 5.0 / 9.0, 273.15 - 32.0 * 5.0 / 9.0, false),
    ("degF", TEMP, 5.0 / 9.0, 273.15 - 32.0 * 5.0 / 9.0, false),
];

const PREFIXES: &[(&str, f64)] = &[
    ("G", 1e9),
    ("M", 1e6),
    ("k", 1e3),
    ("c", 1e-2),
    ("m", 1e-3),
    ("µ", 1e-6),
    ("μ", 1e-6),
    ("u", 1e-6),
    ("n", 1e-9),
    ("p", 1e-12),
    ("T", 1e12),
    ("f", 1e-15),
];

fn atom(name: &str) -> Option<(Dim, f64, f64)> {
    if let Some(a) = ATOMS.iter().find(|a| a.0 == name) {
        return Some((a.1, a.2, a.3));
    }
    // "kg" is the kilo of the gram; prefix + unit symbol for the others
    for (p, f) in PREFIXES {
        if let Some(rest) = name.strip_prefix(p)
            && let Some(a) = ATOMS.iter().find(|a| a.0 == rest && a.4)
        {
            return Some((a.1, a.2 * f, 0.0));
        }
    }
    None
}

/// Parses unit text such as `N/m^2`, `kg·m²`, `m/s^2`, `W/(m·K)`, `N s/m`, `mm`, `L/min`, `°C`, `-`.
/// `*`, `·`, `.` and a space multiply, `/` divides (left to right, so `J/kg·K` is `(J/kg)·K`; use
/// parentheses for `J/(kg·K)`), `^n` or a superscript raises a unit to an integer power. An empty
/// text, `-` and `1` are dimensionless. Temperature in °C / °F carries its offset only when written alone.
pub fn parse_unit(text: &str) -> Result<UnitVal, String> {
    let t = canon(text).trim();
    if t.is_empty() || t == "-" || t == "1" {
        return Ok(UnitVal { dim: Dim::NONE, factor: 1.0, offset: 0.0 });
    }
    let chars: Vec<char> = t.chars().collect();
    let mut p = UnitParser { c: &chars, i: 0, terms: 0, last_offset: 0.0, single_power: 1 };
    let (dim, factor) = p.product()?;
    if p.i < chars.len() {
        return Err(format!("unexpected '{}' in unit '{t}'", chars[p.i]));
    }
    let offset = if p.terms == 1 && p.single_power == 1 { p.last_offset } else { 0.0 };
    Ok(UnitVal { dim, factor, offset })
}

struct UnitParser<'a> {
    c: &'a [char],
    i: usize,
    terms: usize,
    last_offset: f64,
    single_power: i32,
}

const SUPERSCRIPTS: &str = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻";

impl UnitParser<'_> {
    fn ws(&mut self) {
        while self.i < self.c.len() && self.c[self.i].is_whitespace() {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<char> {
        self.ws();
        self.c.get(self.i).copied()
    }
    fn product(&mut self) -> Result<(Dim, f64), String> {
        let (mut d, mut f) = self.power()?;
        loop {
            self.ws();
            match self.c.get(self.i).copied() {
                Some('*') | Some('·') | Some('.') | Some('\u{22c5}') => {
                    self.i += 1;
                    let (d2, f2) = self.power()?;
                    d = d.mul(d2);
                    f *= f2;
                }
                Some('/') => {
                    self.i += 1;
                    let (d2, f2) = self.power()?;
                    d = d.div(d2);
                    f /= f2;
                }
                // a space between two units multiplies them (N s/m)
                Some(c) if self.i > 0 && self.c[self.i - 1].is_whitespace() && c != ')' => {
                    let (d2, f2) = self.power()?;
                    d = d.mul(d2);
                    f *= f2;
                }
                _ => return Ok((d, f)),
            }
        }
    }
    fn power(&mut self) -> Result<(Dim, f64), String> {
        let (d, f, off) = self.base()?;
        let mut e: i32 = 1;
        if self.peek() == Some('^') {
            self.i += 1;
            let mut neg = false;
            self.ws();
            if matches!(self.c.get(self.i), Some('-') | Some('−')) {
                neg = true;
                self.i += 1;
            } else if self.c.get(self.i) == Some(&'+') {
                self.i += 1;
            }
            let st = self.i;
            while self.i < self.c.len() && self.c[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if st == self.i {
                return Err("missing exponent after '^' in unit".into());
            }
            let n: i32 = self.c[st..self.i]
                .iter()
                .collect::<String>()
                .parse()
                .map_err(|_| "bad exponent in unit".to_string())?;
            e = if neg { -n } else { n };
        } else if self.i < self.c.len() && SUPERSCRIPTS.contains(self.c[self.i]) {
            let mut neg = false;
            let mut n = 0;
            while self.i < self.c.len() && SUPERSCRIPTS.contains(self.c[self.i]) {
                match self.c[self.i] {
                    '⁻' => neg = true,
                    '⁰' => n = n * 10,
                    '¹' => n = n * 10 + 1,
                    '²' => n = n * 10 + 2,
                    '³' => n = n * 10 + 3,
                    '⁴' => n = n * 10 + 4,
                    '⁵' => n = n * 10 + 5,
                    '⁶' => n = n * 10 + 6,
                    '⁷' => n = n * 10 + 7,
                    '⁸' => n = n * 10 + 8,
                    _ => n = n * 10 + 9,
                }
                self.i += 1;
            }
            e = if neg { -n } else { n };
        }
        self.terms += 1;
        self.last_offset = off;
        self.single_power = e;
        let dp = d.pow(e as f64).ok_or("bad unit exponent")?;
        Ok((dp, f.powi(e)))
    }
    fn base(&mut self) -> Result<(Dim, f64, f64), String> {
        match self.peek() {
            Some('(') => {
                self.i += 1;
                let saved = (self.terms, self.last_offset);
                let (d, f) = self.product()?;
                if self.peek() != Some(')') {
                    return Err("missing ')' in unit".into());
                }
                self.i += 1;
                // a parenthesized group is a compound: no offset
                self.terms = saved.0 + 2;
                Ok((d, f, 0.0))
            }
            Some('1') if !self.c.get(self.i + 1).is_some_and(|c| c.is_ascii_digit() || *c == '.') => {
                self.i += 1;
                Ok((Dim::NONE, 1.0, 0.0))
            }
            Some(c) if is_unit_char(c) => {
                let st = self.i;
                while self.i < self.c.len() && is_unit_char(self.c[self.i]) {
                    self.i += 1;
                }
                let name: String = self.c[st..self.i].iter().collect();
                match atom(&name) {
                    Some((d, f, off)) => Ok((d, f, off)),
                    None => Err(format!("unknown unit '{name}'")),
                }
            }
            Some(c) => Err(format!("unexpected '{c}' in unit")),
            None => Err("incomplete unit".into()),
        }
    }
}

fn is_unit_char(c: char) -> bool {
    c.is_alphabetic() || matches!(c, '°' | '%' | 'µ' | 'μ' | '\u{2126}')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions() {
        assert!((convert(1.0, "m", "mm").unwrap() - 1000.0).abs() < 1e-9);
        assert!((convert(0.0, "°C", "K").unwrap() - 273.15).abs() < 1e-9);
        assert!((convert(212.0, "°F", "°C").unwrap() - 100.0).abs() < 1e-9);
        assert!((convert(60.0, "rpm", "rad/s").unwrap() - 2.0 * PI).abs() < 1e-9);
        assert!((convert(180.0, "deg", "rad").unwrap() - PI).abs() < 1e-12);
        assert!(convert(1.0, "m", "kg").is_none());
        assert_eq!(alternatives("mm")[0], "mm");
        assert!(alternatives("-").is_empty());
        let (a, b) = affine("K", "°C");
        assert!((a - 1.0).abs() < 1e-12 && (b + 273.15).abs() < 1e-9);
    }

    #[test]
    fn compound_units() {
        let u = parse_unit("N/m^2").unwrap();
        assert_eq!(u.dim, parse_unit("Pa").unwrap().dim);
        assert!((u.factor - 1.0).abs() < 1e-12);
        assert_eq!(parse_unit("kg·m²").unwrap().dim, dm(2, 1, 0, 0, 0, 0, 0));
        assert_eq!(parse_unit("W/(m·K)").unwrap().dim, dm(1, 1, -3, 0, -1, 0, 0));
        assert_eq!(parse_unit("N s/m").unwrap().dim, dm(0, 1, -1, 0, 0, 0, 0));
        assert_eq!(parse_unit("m/s²").unwrap().dim, parse_unit("m/s^2").unwrap().dim);
        let mm = parse_unit("mm").unwrap();
        assert!((mm.factor - 1e-3).abs() < 1e-15 && mm.dim == LEN);
        assert_eq!(parse_unit("min").unwrap().dim, TIME);
        assert!((parse_unit("L/min").unwrap().factor - 1.0 / 60000.0).abs() < 1e-12);
        assert!((parse_unit("kWh").unwrap().factor - 3.6e6).abs() < 1e-3);
        let c = parse_unit("°C").unwrap();
        assert!((c.offset - 273.15).abs() < 1e-12 && c.dim == TEMP);
        assert_eq!(parse_unit("W/°C").unwrap().offset, 0.0);
        assert!(parse_unit("-").unwrap().dim.is_none());
        assert!((parse_unit("deg").unwrap().factor - PI / 180.0).abs() < 1e-15);
        assert!((parse_unit("rpm").unwrap().factor - 2.0 * PI / 60.0).abs() < 1e-12);
        assert!(parse_unit("deg BTDC").is_err());
        assert!(parse_unit("foo").is_err());
        // every unit of the display families is understood and has the family's reference dimension
        for (fam, us) in FAMILIES {
            let r = parse_unit(us[0].name).unwrap_or_else(|e| panic!("{fam}: {e}"));
            for x in us.iter() {
                let v = parse_unit(x.name).unwrap_or_else(|e| panic!("{}: {e}", x.name));
                if x.name != "g" {
                    assert_eq!(v.dim, r.dim, "{} in {fam}", x.name);
                }
            }
        }
    }

    #[test]
    fn dim_algebra() {
        let force = parse_unit("N").unwrap().dim;
        let area = parse_unit("m²").unwrap().dim;
        assert_eq!(force.div(area), parse_unit("Pa").unwrap().dim);
        assert_eq!(area.pow(0.5), Some(LEN));
        assert_eq!(LEN.pow(0.5).unwrap().pow(2.0), Some(LEN));
        assert_eq!(parse_unit("kg·m/s²").unwrap().dim.describe().starts_with("force"), true);
        assert_eq!(Dim::NONE.describe(), "dimensionless");
    }
}
