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
    ("length", &[u("m", 1.0), u("mm", 1e-3), u("cm", 1e-2), u("km", 1e3), u("µm", 1e-6), u("in", 0.0254), u("ft", 0.3048)]),
    ("area", &[u("m²", 1.0), u("mm²", 1e-6), u("cm²", 1e-4), u("in²", 6.4516e-4)]),
    ("volume", &[u("m³", 1.0), u("L", 1e-3), u("cm³", 1e-6), u("mm³", 1e-9), u("in³", 1.6387064e-5)]),
    ("mass", &[u("kg", 1.0), u("g", 1e-3), u("t", 1e3), u("lb", 0.45359237)]),
    ("time", &[u("s", 1.0), u("ms", 1e-3), u("µs", 1e-6), u("min", 60.0), u("h", 3600.0)]),
    ("angle", &[u("rad", 1.0), u("deg", PI / 180.0), u("rev", 2.0 * PI)]),
    ("angular velocity", &[u("rad/s", 1.0), u("rpm", 2.0 * PI / 60.0), u("deg/s", PI / 180.0), u("rev/s", 2.0 * PI)]),
    ("angular acceleration", &[u("rad/s²", 1.0), u("deg/s²", PI / 180.0)]),
    ("frequency", &[u("Hz", 1.0), u("kHz", 1e3), u("MHz", 1e6), u("GHz", 1e9)]),
    ("velocity", &[u("m/s", 1.0), u("mm/s", 1e-3), u("km/h", 1.0 / 3.6), u("mph", 0.44704), u("ft/s", 0.3048)]),
    ("acceleration", &[u("m/s²", 1.0), u("mm/s²", 1e-3), u("g", 9.80665)]),
    ("force", &[u("N", 1.0), u("kN", 1e3), u("mN", 1e-3), u("MN", 1e6), u("lbf", 4.4482216152605)]),
    ("torque", &[u("N·m", 1.0), u("kN·m", 1e3), u("N·mm", 1e-3), u("lbf·ft", 1.3558179483314)]),
    ("pressure", &[u("Pa", 1.0), u("kPa", 1e3), u("MPa", 1e6), u("GPa", 1e9), u("bar", 1e5), u("mbar", 100.0), u("psi", 6894.757293168), u("atm", 101325.0)]),
    ("energy", &[u("J", 1.0), u("mJ", 1e-3), u("kJ", 1e3), u("MJ", 1e6), u("Wh", 3600.0), u("kWh", 3.6e6)]),
    ("power", &[u("W", 1.0), u("mW", 1e-3), u("kW", 1e3), u("MW", 1e6), u("hp", 745.69987158227)]),
    ("temperature", &[u("K", 1.0), Unit { name: "°C", factor: 1.0, offset: 273.15 }, Unit { name: "°F", factor: 5.0 / 9.0, offset: 273.15 - 32.0 * 5.0 / 9.0 }]),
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
        Some((_, us, own)) => std::iter::once(own.name).chain(us.iter().map(|x| x.name).filter(|n| *n != own.name)).collect(),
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
}
