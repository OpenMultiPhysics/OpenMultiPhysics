//! `psycho_report`: the psychoacoustic metrics of one acoustic channel as a one-screen text (or flat JSON), as
//! `omp-cli psycho` prints them. The metrics come from the same code as `analyze_psychoacoustics`
//! ([`super::post_tools::psycho_metrics`]); that tool keeps its nested JSON, this operation adds the text rendering and
//! the command-line options. It is callable by name and through `omp_call` but is not on the tool list.

use super::post_tools::{PsychoMetrics, extract_acoustic_signal, field_of, psycho_metrics};
use super::tools::{Ctx, Effect, ToolEntry};
use omp_core::ops::args::{b_arg, s_arg, u_arg};
use omp_core::ops::registry::{CliAlias, CliMeta, Needs};
use serde_json::{Value as Json, json};

fn psycho_report(c: &Ctx<'_>, a: &Json) -> Result<String, String> {
    let field = field_of(a)?;
    let r = crate::export::select_case(c.results, u_arg(a, "case")?)?;
    let (samples, fs, label) = extract_acoustic_signal(r, s_arg(a, "channel"))?;
    let m = psycho_metrics(&samples, fs, field, b_arg(a, "tv")?.unwrap_or(false), b_arg(a, "epnl")?.unwrap_or(false));
    if b_arg(a, "json")?.unwrap_or(false) {
        return Ok(flat_json(r.case, &label, fs, samples.len(), field, &m));
    }
    Ok(text(r.case, &label, fs, samples.len(), field, &m))
}

fn flat_json(
    case: usize,
    label: &str,
    fs: f64,
    n: usize,
    field: crate::psychoacoustics::FieldType,
    m: &PsychoMetrics,
) -> String {
    let mut map = serde_json::Map::new();
    map.insert("case".into(), json!(case));
    map.insert("channel".into(), json!(label));
    map.insert("sample_rate_hz".into(), json!(fs));
    map.insert("samples".into(), json!(n));
    map.insert("field".into(), json!(field));
    map.insert("laeq_dba".into(), json!(m.laeq));
    map.insert("lceq_dbc".into(), json!(m.lceq));
    map.insert("lzeq_db_spl".into(), json!(m.lzeq));
    map.insert("loudness_sone".into(), json!(m.loud.loudness_sone));
    map.insert("loudness_phon".into(), json!(m.loud.loudness_phon));
    map.insert("sharpness_acum".into(), json!(m.sharp));
    map.insert("roughness_asper".into(), json!(m.rough));
    map.insert("fluctuation_vacil".into(), json!(m.fluc));
    map.insert("tnr_db".into(), json!(m.ton.tnr_db));
    map.insert("pr_db".into(), json!(m.ton.pr_db));
    map.insert("prominent_tone".into(), json!(m.ton.prominent));
    map.insert("tone_freq_hz".into(), json!(m.ton.tone_freq_hz));
    map.insert("din_kt_db".into(), json!(m.ton.din_kt_db));
    map.insert("aures_tu".into(), json!(m.ton.aures_tu));
    if let Some(t) = &m.tv {
        map.insert("time_varying".into(), json!({"n5_sone": t.n5, "n50_sone": t.n50, "n_max_sone": t.n_max}));
    }
    if let Some(e) = &m.ep {
        map.insert("epnl_epndb".into(), json!(e.epnl_epndb));
    }
    serde_json::to_string_pretty(&Json::Object(map)).unwrap_or_default()
}

fn text(
    case: usize,
    label: &str,
    fs: f64,
    n: usize,
    field: crate::psychoacoustics::FieldType,
    m: &PsychoMetrics,
) -> String {
    let mut s = format!("Psychoacoustics — {label} (case {case}, {fs:.1} Hz, {n} samples, {field:?} field):\n");
    s += &format!("  SPL:         LAeq = {:.2} dBA, LCeq = {:.2} dBC, LZeq = {:.2} dB\n", m.laeq, m.lceq, m.lzeq);
    s += &format!("  Loudness:    {:.2} sone ({:.2} phon)\n", m.loud.loudness_sone, m.loud.loudness_phon);
    s += &format!("  Sharpness:   {:.3} acum\n", m.sharp);
    s += &format!("  Roughness:   {:.3} asper\n", m.rough);
    s += &format!("  Fluctuation: {:.3} vacil\n", m.fluc);
    let t = &m.ton;
    s += &format!(
        "  Tonality:    TNR = {:.2} dB, PR = {:.2} dB (prominent={}, f = {:.1} Hz), DIN K_T = {:.2} dB, Aures = {:.3} tu",
        t.tnr_db, t.pr_db, t.prominent, t.tone_freq_hz, t.din_kt_db, t.aures_tu
    );
    if let Some(t) = &m.tv {
        s += &format!(
            "\n  Time-varying loudness: N5 = {:.2} sone, N50 = {:.2} sone, N_max = {:.2} sone",
            t.n5, t.n50, t.n_max
        );
    }
    if let Some(e) = &m.ep {
        s += &format!(
            "\n  EPNL:        {:.2} EPNdB (PNLTM = {:.2} PNdB, D = {:.2} dB)",
            e.epnl_epndb, e.pnltm, e.duration_corr_d
        );
    }
    s
}

static PSYCHO_CLI: CliMeta = CliMeta {
    aliases: &[CliAlias {
        command: "psycho",
        positionals: &["model"],
        flag_map: &[],
        fixed: &[],
        purpose: "psychoacoustic metrics of an acoustic channel",
    }],
    synopsis: "<file.ompr|demo|model.json> [--case N] [--channel <comp|name>] [--field free|diffuse] [--tv] [--epnl] [--json]",
    examples: &["omp-cli psycho el_rc_step --channel voltage --tv"],
    status: None,
};

pub(super) fn entries() -> Vec<ToolEntry> {
    vec![
        ToolEntry::read_ctx(
            "psycho_report",
            Effect::ReadOnly,
            "ISO 532-1 Zwicker loudness (sone, phon), DIN 45692 sharpness (acum), roughness (asper), fluctuation strength (vacil), tonality (TNR, PR, DIN K_T, Aures) and A / C / Z-weighted equivalent levels of one acoustic channel of the results, as a short text (or flat JSON), optionally with time-varying loudness and EPNL. The same metrics as analyze_psychoacoustics, which returns nested JSON and adds order tracking, FRF and binaural audio. Not on the tool list: call it by name or through omp_call.",
            crate::mcp_tool_args! {
                case: integer => "case index (default 0)",
                channel: string => "audio track or channel selector ('comp | name' or a substring; default: the first acoustic track or Pa channel)",
                field: string => "ISO 532-1 field incidence: free | diffuse (default free)",
                tv: boolean => "also compute time-varying loudness N5, N50, N_max (default false)",
                epnl: boolean => "also compute EPNL [EPNdB] (default false)",
                json: boolean => "flat JSON instead of the text (default false)",
            },
            psycho_report,
        )
        .with_cli(Needs::ModelAndResults, None, &PSYCHO_CLI)
        .unlisted(),
    ]
}
