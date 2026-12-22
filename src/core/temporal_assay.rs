//! Offline port comparison and acoustic observer export, unavailable to the instrument.

use super::{AcousticTemporalExpectation, TemporalExpectation};
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    step_sec: f32,
    bands: Vec<u8>,
}

#[test]
#[ignore = "offline recurrence comparison; set CONCHORDAL_TEMPORAL_ASSAY_DIR"]
fn export_temporal_assay() -> anyhow::Result<()> {
    let root = std::env::var_os("CONCHORDAL_TEMPORAL_ASSAY_DIR")
        .ok_or_else(|| anyhow::anyhow!("CONCHORDAL_TEMPORAL_ASSAY_DIR is required"))?;
    let mut cases = fs::read_dir(Path::new(&root))?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<Result<Vec<_>, _>>()?;
    cases.retain(|p| {
        p.is_dir() && (p.join("input.json").is_file() || p.join("audio.wav").is_file())
    });
    cases.sort();
    anyhow::ensure!(!cases.is_empty(), "no inputs");
    for case in cases {
        for (input_name, output_name) in [
            ("input.json", "recurrence.csv"),
            ("audio.wav", "acoustic_recurrence.csv"),
        ] {
            let input = case.join(input_name);
            if !input.is_file() {
                continue;
            }
            let mut out = BufWriter::new(
                OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(case.join(output_name))?,
            );
            writeln!(
                out,
                "time_sec,observed_band,event_probability,null_event_probability,recurrence_weight,best_period_sec,recent_onsets,gain_bits"
            )?;
            let mut rows = Vec::new();
            if input_name == "input.json" {
                let input: Input = serde_json::from_slice(&fs::read(input)?)?;
                let mut model = TemporalExpectation::new(input.step_sec);
                for (tick, band) in input.bands.into_iter().enumerate() {
                    let (prediction, gain) = model.observe(band);
                    rows.push((
                        (tick + 1) as f64 * input.step_sec as f64,
                        band,
                        prediction,
                        gain,
                    ));
                }
            } else {
                let mut reader = hound::WavReader::open(input)?;
                let spec = reader.spec();
                anyhow::ensure!(
                    spec.channels == 1
                        && spec.bits_per_sample == 16
                        && spec.sample_format == hound::SampleFormat::Int,
                    "expected mono PCM16"
                );
                let audio = reader
                    .samples::<i16>()
                    .map(|s| s.map(|v| v as f32 / 32768.0))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut observer = AcousticTemporalExpectation::new(spec.sample_rate)
                    .ok_or_else(|| anyhow::anyhow!("unsupported observation rate"))?;
                observer.process(0, &audio, |row| {
                    rows.push((
                        row.end_frame as f64 / spec.sample_rate as f64,
                        row.band,
                        row.prediction,
                        row.gain_bits,
                    ));
                });
            }
            for (time, band, prediction, gain) in rows {
                let period = prediction
                    .leading_period_sec
                    .map(|p| format!("{p:.9}"))
                    .unwrap_or_default();
                writeln!(
                    out,
                    "{time:.9},{band},{:.9},{:.9},{:.9},{period},{:.9},{gain:.9}",
                    1.0 - prediction.probability[0],
                    1.0 - prediction.null_probability[0],
                    prediction.recurrence_weight,
                    prediction.recent_onsets
                )?;
            }
            out.flush()?;
        }
        println!("observed {}", case.display());
    }
    Ok(())
}
