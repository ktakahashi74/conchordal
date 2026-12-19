use super::{
    Manifest, Result, SCHEMA_VERSION, Status, check_version, read_json, render::Analysis,
    telemetry::Section, write_json,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt::Write,
    fs::OpenOptions,
    io::Write as _,
    path::Path,
};

const DEFINITIONS: &str = "- Ranges show the median [min, max] across successful runs, using the first requested run for each effective seed per variant. Counts of ok and failed runs cover all requests.
- WAV peak is max(abs(PCM i16)) / 32768. dBFS is 20 log10(peak); silence is −∞ (JSON null inside a dBFS range). Clipped samples count |PCM i16| >= 32767, the renderer’s quantization limit after output conditioning. Duration comes from WAV frames / sample rate.
- Peak log warnings are wall-clock-throttled diagnostics; peak warning seeds count independent runs with any such line. Script warnings count emitted diagnostic lines.
- Population totals count Voice spawn, respawn and death records separately. Extinction means the sum of alive_count across Populations reached zero on a reported hop strictly before score_end_sec after a positive count; rhythm_observation marks empty hops as well. Death lifetime pools only observed death.lifetime_sec events, with the event count shown.
- Sections use scene_marker name and occurrence ordered by time_sec and order. Only dispatched markers count. Sections stop at the next marker or the end of the performed score, excluding release and room tails after the score.
- Section consonance uses population_step.mean_c_field_score and mean_c_field_level, each weighted by alive_count. Beat confidence and stability use sample means of listener_state.beat_confidence and stability_level. Onsets count Voice attacks. Rain counts impacts by sample time. Flora samples count reports. Flora activity is the mean of flora.total_biomass_mass across reported Flora samples.
- N/A indicates no applicable observations.";

#[derive(Serialize, Deserialize)]
struct Range {
    median: Option<f64>,
    min: Option<f64>,
    max: Option<f64>,
}

impl Range {
    fn of(values: impl IntoIterator<Item = f64>) -> Option<Self> {
        let mut values: Vec<_> = values.into_iter().collect();
        let midpoint = median(&mut values)?;
        let json_value = |x: f64| x.is_finite().then_some(x);
        Some(Self {
            median: json_value(midpoint),
            min: json_value(values[0]),
            max: json_value(values[values.len() - 1]),
        })
    }
}

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    let len = values.len();
    Some(if len.is_multiple_of(2) {
        (values[len / 2 - 1] + values[len / 2]) / 2.0
    } else {
        values[len / 2]
    })
}

#[derive(Serialize, Deserialize)]
struct PopulationSummary {
    total_spawns: Range,
    total_respawns: Range,
    total_deaths: Range,
    extinction_seeds: usize,
    death_lifetime_sec_median: Option<f64>,
    observed_deaths: usize,
}

#[derive(Serialize, Deserialize)]
struct SectionSummary {
    name: String,
    occurrence: usize,
    samples: usize,
    start_sec: Option<Range>,
    end_sec: Option<Range>,
    duration_sec: Option<Range>,
    mean_consonance_score: Option<Range>,
    mean_consonance_level: Option<Range>,
    mean_beat_confidence: Option<Range>,
    mean_stability_level: Option<Range>,
    onset_count: Option<Range>,
    rain_impact_count: Option<Range>,
    flora_samples: Option<Range>,
    mean_flora_biomass_mass: Option<Range>,
}

#[derive(Serialize, Deserialize)]
struct VariantSummary {
    variant: String,
    ok_runs: usize,
    failed_runs: usize,
    unique_effective_seeds: usize,
    wav_max_peak_linear: Option<Range>,
    wav_max_peak_dbfs: Option<Range>,
    wav_clipped_samples: Option<Range>,
    duration_sec: Option<Range>,
    peak_log_warnings: Option<Range>,
    peak_warning_seeds: usize,
    script_warnings: Option<Range>,
    population_stats: Option<PopulationSummary>,
    sections: Vec<SectionSummary>,
}

#[derive(Serialize, Deserialize)]
struct Summary {
    schema_version: u32,
    warnings: Vec<String>,
    metric_definitions: String,
    variants: Vec<VariantSummary>,
}

impl VariantSummary {
    fn new(variant: String, counts: (usize, usize), samples: &[&Analysis]) -> Self {
        let range =
            |measure: fn(&Analysis) -> f64| Range::of(samples.iter().map(|sample| measure(sample)));
        let population_stats = samples
            .iter()
            .any(|s| s.report.spawns > 0 || s.report.respawns > 0)
            .then(|| {
                let mut lifetimes: Vec<_> = samples
                    .iter()
                    .flat_map(|s| s.report.death_lifetimes.iter().copied())
                    .collect();
                PopulationSummary {
                    total_spawns: range(|s| s.report.spawns as f64).expect("Voice samples"),
                    total_respawns: range(|s| s.report.respawns as f64).expect("Voice samples"),
                    total_deaths: range(|s| s.report.death_lifetimes.len() as f64)
                        .expect("Voice samples"),
                    extinction_seeds: samples.iter().filter(|s| s.report.extinct).count(),
                    death_lifetime_sec_median: median(&mut lifetimes),
                    observed_deaths: lifetimes.len(),
                }
            });

        let mut sections: BTreeMap<(&str, usize), Vec<&Section>> = BTreeMap::new();
        for sample in samples {
            for section in &sample.report.sections {
                sections
                    .entry((&section.name, section.occurrence))
                    .or_default()
                    .push(section);
            }
        }
        let mut sections: Vec<_> = sections
            .into_iter()
            .map(|((name, occurrence), group)| {
                let range =
                    |measure: fn(&Section) -> f64| Range::of(group.iter().map(|s| measure(s)));
                let [score, level, beat, stability, flora] =
                    std::array::from_fn(|i| Range::of(group.iter().filter_map(|s| s.means()[i])));
                SectionSummary {
                    name: name.into(),
                    occurrence,
                    samples: group.len(),
                    start_sec: range(|s| s.start_sec),
                    end_sec: range(|s| s.start_sec + s.duration_sec),
                    duration_sec: range(|s| s.duration_sec),
                    mean_consonance_score: score,
                    mean_consonance_level: level,
                    mean_beat_confidence: beat,
                    mean_stability_level: stability,
                    onset_count: range(|s| s.onset_count as f64),
                    rain_impact_count: range(|s| s.rain_impact_count as f64),
                    flora_samples: range(|s| s.flora_samples as f64),
                    mean_flora_biomass_mass: flora,
                }
            })
            .collect();
        sections.sort_by(|a, b| {
            let start = |s: &SectionSummary| s.start_sec.as_ref().and_then(|r| r.median);
            start(a)
                .partial_cmp(&start(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        Self {
            variant,
            ok_runs: counts.0,
            failed_runs: counts.1,
            unique_effective_seeds: samples.len(),
            wav_max_peak_linear: range(|s| s.wav.wav_max_peak_linear),
            wav_max_peak_dbfs: range(|s| s.wav.wav_max_peak_dbfs.unwrap_or(f64::NEG_INFINITY)),
            wav_clipped_samples: range(|s| s.wav.wav_clipped_samples as f64),
            duration_sec: range(|s| s.wav.duration_sec),
            peak_log_warnings: range(|s| s.log.peak_log_warnings as f64),
            peak_warning_seeds: samples
                .iter()
                .filter(|s| s.log.peak_log_warnings != 0)
                .count(),
            script_warnings: range(|s| s.log.script_warnings as f64),
            population_stats,
            sections,
        }
    }
}

pub(super) fn write(
    directory: &Path,
    manifest: &Manifest,
    analyses: Vec<Option<Analysis>>,
) -> Result<()> {
    let mut summary = Summary {
        schema_version: SCHEMA_VERSION,
        warnings: Vec::new(),
        metric_definitions: DEFINITIONS.into(),
        variants: Vec::new(),
    };
    let mut results = manifest.runs.iter().zip(&analyses).peekable();
    for variant in &manifest.variants {
        let mut seeds = HashMap::new();
        let mut samples = Vec::new();
        let mut ok = 0;
        let mut failed = 0;
        while let Some((run, analysis)) = results.next_if(|(run, _)| run.variant == variant.name) {
            if let Some(analysis) = analysis {
                ok += 1;
                let seed = analysis.report.effective_seed;
                match seeds.entry(seed) {
                    std::collections::hash_map::Entry::Occupied(entry) => {
                        summary.warnings.push(format!(
                            "{}: duplicate effective seed {seed}; requested seed {} was excluded from independent statistics (kept requested seed {}).",
                            variant.name, run.requested_seed, entry.get()
                        ));
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(run.requested_seed);
                        samples.push(analysis);
                    }
                }
            } else {
                failed += 1;
            }
        }
        summary.variants.push(VariantSummary::new(
            variant.name.clone(),
            (ok, failed),
            &samples,
        ));
    }
    let failures = manifest
        .runs
        .iter()
        .filter(|run| run.status == Status::Failed)
        .count();
    if failures > 0 {
        summary.warnings.insert(0, format!(
            "{failures} of {} runs failed and were excluded from statistics. See manifest.json and the individual logs.",
            manifest.runs.len()
        ));
    }

    let markdown = markdown(&summary)?;
    write_json(&directory.join("summary.json"), &summary)?;
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(directory.join("summary.md"))?
        .write_all(markdown.as_bytes())?;
    println!(
        "{} runs, {failures} failed. Summaries in {}",
        manifest.runs.len(),
        directory.display()
    );
    if failures == manifest.runs.len() {
        return Err("all renders failed; see manifest.json and individual logs".into());
    }
    Ok(())
}

fn cell(value: &Value, field: &str) -> String {
    if let Some(number) = value.as_number() {
        return number.as_f64().map_or_else(|| "N/A".into(), format_number);
    }
    if value.is_object() {
        let format = |name: &str| {
            stat_number(&value[name], field).map_or_else(|| "N/A".into(), format_number)
        };
        return format!(
            "{} [{}, {}]",
            format("median"),
            format("min"),
            format("max")
        );
    }
    "N/A".into()
}

fn stat_number(value: &Value, field: &str) -> Option<f64> {
    if value.is_null() && field == "wav_max_peak_dbfs" {
        return Some(f64::NEG_INFINITY);
    }
    value.as_f64()
}

fn format_number(number: f64) -> String {
    if number.is_finite() {
        format!("{number:.6}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .into()
    } else if number.is_sign_negative() {
        "−∞".into()
    } else {
        "+∞".into()
    }
}

const WAV_FIELDS: &[&str] = &[
    "ok_runs",
    "failed_runs",
    "unique_effective_seeds",
    "wav_max_peak_linear",
    "wav_max_peak_dbfs",
    "wav_clipped_samples",
    "duration_sec",
    "peak_log_warnings",
    "peak_warning_seeds",
    "script_warnings",
];
const POPULATION_FIELDS: &[&str] = &[
    "total_spawns",
    "total_respawns",
    "total_deaths",
    "extinction_seeds",
    "death_lifetime_sec_median",
    "observed_deaths",
];
const SECTION_FIELDS: &[&str] = &[
    "samples",
    "start_sec",
    "end_sec",
    "duration_sec",
    "mean_consonance_score",
    "mean_consonance_level",
    "mean_beat_confidence",
    "mean_stability_level",
    "onset_count",
    "rain_impact_count",
    "flora_samples",
    "mean_flora_biomass_mass",
];

fn markdown(summary: &Summary) -> Result<String> {
    let mut output = String::from("# Trial summary\n\n");
    for warning in &summary.warnings {
        writeln!(output, "- **{warning}**")?;
    }
    if !summary.warnings.is_empty() {
        writeln!(output)?;
    }
    let variants: Vec<_> = summary
        .variants
        .iter()
        .map(serde_json::to_value)
        .collect::<serde_json::Result<_>>()?;
    write!(output, "| Metric |")?;
    for variant in &summary.variants {
        write!(output, " {} |", variant.variant)?;
    }
    writeln!(output, "\n|---|{} ", "---:|".repeat(variants.len()))?;
    for &field in WAV_FIELDS.iter().chain(POPULATION_FIELDS) {
        write!(output, "| `{field}` |")?;
        for variant in &variants {
            let value = variant
                .get(field)
                .unwrap_or(&variant["population_stats"][field]);
            write!(output, " {} |", cell(value, field))?;
        }
        writeln!(output)?;
    }
    if summary.variants.iter().any(|v| !v.sections.is_empty()) {
        writeln!(output, "\n## Sections\n")?;
        write!(output, "| Variant | Marker (occurrence) |")?;
        for field in SECTION_FIELDS {
            write!(output, " `{field}` |")?;
        }
        writeln!(
            output,
            "\n|---|---|{}",
            "---:|".repeat(SECTION_FIELDS.len())
        )?;
        for variant in &summary.variants {
            for section in &variant.sections {
                let name = section.name.replace('|', "\\|").replace(['\r', '\n'], " ");
                write!(
                    output,
                    "| {} | {} ({}) |",
                    variant.variant, name, section.occurrence
                )?;
                let section = serde_json::to_value(section)?;
                for &field in SECTION_FIELDS {
                    write!(output, " {} |", cell(&section[field], field))?;
                }
                writeln!(output)?;
            }
        }
    }
    writeln!(output, "\n## Metric definitions\n\n{DEFINITIONS}")?;
    Ok(output)
}

pub(super) fn diff(directory: &Path, a: &str, b: &str) -> Result<()> {
    let summary: Summary = read_json(&directory.join("summary.json"))?;
    check_version(summary.schema_version, "summary")?;
    let variant = |name: &str| {
        summary
            .variants
            .iter()
            .find(|v| v.variant == name)
            .ok_or_else(|| format!("unknown variant {name:?}"))
    };
    let (summary_a, summary_b) = (variant(a)?, variant(b)?);
    let manifest: Manifest = read_json(&directory.join("manifest.json"))?;
    check_version(manifest.schema_version, "manifest")?;
    let seeds = |name: &str| {
        manifest
            .runs
            .iter()
            .filter(|run| run.status == Status::Ok && run.variant == name)
            .filter_map(|run| run.effective_seed)
            .collect::<BTreeSet<_>>()
    };
    let (sa, sb) = (seeds(a), seeds(b));
    let common = sa.intersection(&sb).count();
    println!(
        "Common effective seeds: {common} (A only: {}, B only: {}).",
        sa.len() - common,
        sb.len() - common
    );
    if common == 0 || sa != sb {
        println!(
            "Unpaired descriptive statistics. Each column uses its own successful effective seeds."
        );
    }
    println!("| Metric | {a} | {b} | Δ B − A (median for ranges) |");
    println!("|---|---:|---:|---:|");
    let (a, b) = (
        serde_json::to_value(summary_a)?,
        serde_json::to_value(summary_b)?,
    );
    compare_rows(WAV_FIELDS, &a, &b);
    if summary_a.population_stats.is_some() || summary_b.population_stats.is_some() {
        compare_rows(
            POPULATION_FIELDS,
            &a["population_stats"],
            &b["population_stats"],
        );
    }
    for a in &summary_a.sections {
        if let Some(b) = summary_b
            .sections
            .iter()
            .find(|b| a.name == b.name && a.occurrence == b.occurrence)
        {
            println!("\nSection {:?}, occurrence {}", a.name, a.occurrence);
            compare_rows(
                SECTION_FIELDS,
                &serde_json::to_value(a)?,
                &serde_json::to_value(b)?,
            );
        }
    }
    Ok(())
}

fn compare_rows(fields: &[&str], a: &Value, b: &Value) {
    for &field in fields {
        let (a, b) = (&a[field], &b[field]);
        let number = |v: &Value| {
            if let Some(median) = v.get("median") {
                stat_number(median, field)
            } else {
                v.as_f64()
            }
        };
        let delta = match (number(a), number(b)) {
            (Some(a), Some(b)) if (b - a).is_finite() || a != b => format_number(b - a),
            _ => "N/A".into(),
        };
        println!(
            "| {field} | {} | {} | {delta} |",
            cell(a, field),
            cell(b, field)
        );
    }
}
