//! Scientific-notation input of numbers: `parse_sci` accepts "1e-6", "1x10^-6", "2.5×10^3", a leading unicode minus and
//! surrounding blanks, and refuses empty, non-numeric, non-finite and overflowing text; `fmt_sci` prints tiny values in a
//! form that parses back to the same number (relative 1e-8) and keeps 1e-6, 1e-8 and 0.5 short. Exact text and
//! round-trip checks, no numerical tolerance beyond f64 rounding (1e-12 on the parsed values).

use crate::common::*;
use omp::model::{fmt_sci, parse_sci};

#[test]
fn scientific_notation_is_parsed_and_printed() {
    for (s, v) in [
        ("1e-6", 1e-6),
        ("2.5E-8", 2.5e-8),
        ("1e+3", 1e3),
        ("0.001", 1e-3),
        (" 5 ", 5.0),
        ("1x10^-6", 1e-6),
        ("2.5×10^3", 2500.0),
        ("−1e-3", -1e-3),
        ("1e-8", 1e-8),
    ] {
        let p = parse_sci(s).unwrap_or_else(|| panic!("{s}"));
        assert!(rel(p, v) < 1e-12, "{s}: {p}");
    }
    for s in ["", "abc", "1e", "nan", "inf", "1e999", "x10^3"] {
        assert!(parse_sci(s).is_none(), "{s}");
    }
    // formatting round-trips and keeps tiny values visible
    for v in [1e-8, 2.5e-7, 1e-6, 0.001, 0.5, 12.0, 99999.0, 1e5, 3.3e9, 0.1 + 0.2] {
        let t = fmt_sci(v);
        assert!(rel(parse_sci(&t).unwrap(), v) < 1e-8, "{v} → {t}");
    }
    assert_eq!(fmt_sci(1e-6), "1e-6");
    assert_eq!(fmt_sci(1e-8), "1e-8");
    assert_eq!(fmt_sci(0.5), "0.5");
}
