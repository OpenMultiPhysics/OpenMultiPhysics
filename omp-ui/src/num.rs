//! Engineering and scientific number formatting and parsing shared by desktop and web UIs.

/// Formats a result value with up to 2 decimal places inside `[1e-2, 1e5)` and compact
/// scientific notation outside, trimming trailing zeros. NaN shows as "–", infinities as "∞" / "-∞".
pub fn fmt2(v: f64) -> String {
    if v.is_nan() {
        return "\u{2013}".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "\u{221e}".into() } else { "-\u{221e}".into() };
    }
    let a = v.abs();
    if a == 0.0 {
        return "0".into();
    }
    let sci = || {
        let s = format!("{v:.2e}");
        match s.split_once('e') {
            Some((m, e)) => format!("{}e{e}", trim_zeros(m)),
            None => s,
        }
    };
    if !(1e-2..1e5).contains(&a) {
        return sci();
    }
    let s = format!("{v:.2}");
    if s.parse::<f64>().is_ok_and(|r| r.abs() >= 1e5) {
        return sci();
    }
    trim_zeros(&s)
}

fn trim_zeros(s: &str) -> String {
    let t = if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.') } else { s };
    if t == "-0" { "0".into() } else { t.to_string() }
}

/// Plot axis tick label matching [`fmt2`], adding decimals only when `step < 0.01`.
pub fn fmt_tick(v: f64, step: f64) -> String {
    if !(step > 0.0) || step >= 0.01 || !v.is_finite() || v == 0.0 {
        return fmt2(v);
    }
    let a = v.abs();
    if !(1e-3..1e5).contains(&a) {
        return fmt2(v);
    }
    let dec = (-step.log10()).ceil().clamp(2.0, 9.0) as usize;
    trim_zeros(&format!("{v:.dec$}"))
}

/// Human-readable tick label for a log10-transformed axis (`0.01`, `0.1`, `1`, `10`, `100`, `1e3`, `1e-3`).
pub fn log_tick(log10_v: f64) -> String {
    if !log10_v.is_finite() {
        return String::new();
    }
    let rounded = log10_v.round();
    if (log10_v - rounded).abs() < 1e-6 {
        match rounded as i32 {
            -2 => "0.01".into(),
            -1 => "0.1".into(),
            0 => "1".into(),
            1 => "10".into(),
            2 => "100".into(),
            d => format!("1e{d}"),
        }
    } else {
        fmt2(10f64.powf(log10_v))
    }
}

/// Compact text of a number for editing: scientific notation (`1e-6`, `2.5e7`) outside of
/// `[1e-3, 1e5)`, plain decimals inside, rounded to 9 significant digits so dragging adds no noise.
pub fn fmt_sci(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return if v == 0.0 { "0".into() } else { format!("{v}") };
    }
    let r: f64 = format!("{v:.8e}").parse().unwrap_or(v);
    if r.abs() >= 1e5 || r.abs() < 1e-3 { format!("{r:e}") } else { format!("{r}") }
}

/// Parses a number the way users type it: plain decimals, scientific notation (`1e-6`, `2.5E-8`,
/// `1e+3`) and the written-out forms `1x10^-6` / `1×10^-6` / `1*10^-6`. Whitespace and a unicode
/// minus are tolerated; non-finite results are rejected.
pub fn parse_sci(text: &str) -> Option<f64> {
    let t: String = text
        .trim()
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '_')
        .map(|c| if c == '\u{2212}' { '-' } else { c })
        .collect();
    if t.is_empty() {
        return None;
    }
    let lower = t.to_lowercase();
    let v = match lower.split_once('^') {
        Some((m, e)) => {
            let m = m.strip_suffix("10")?;
            let m = m.strip_suffix(['x', '*', '\u{d7}', '\u{b7}'])?;
            m.parse::<f64>().ok()? * 10f64.powf(e.parse::<f64>().ok()?)
        }
        None => lower.parse::<f64>().ok()?,
    };
    v.is_finite().then_some(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sci_and_log_formatters_work() {
        assert_eq!(parse_sci("1e-5"), Some(1e-5));
        assert_eq!(parse_sci("2.5×10^-3"), Some(2.5e-3));
        assert_eq!(parse_sci("NaN"), None);
        assert_eq!(fmt_sci(1e-5), "1e-5");
        assert_eq!(log_tick(0.0), "1");
        assert_eq!(log_tick(3.0), "1e3");
        assert_eq!(log_tick(-2.0), "0.01");
    }
}
