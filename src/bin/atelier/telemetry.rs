use super::Result;
use serde::Deserialize;
use std::{
    collections::HashMap,
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

#[derive(Deserialize)]
struct Record<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
    seed: Option<u64>,
    score_end_sec: Option<f64>,
    script_failed: Option<bool>,
    sample: Option<u64>,
    sample_rate: Option<f64>,
    time_sec: Option<f64>,
    order: Option<u64>,
    name: Option<String>,
    alive_count: Option<u64>,
    mean_c_field_score: Option<f64>,
    mean_c_field_level: Option<f64>,
    lifetime_sec: Option<f64>,
    beat_confidence: Option<f64>,
    stability_level: Option<f64>,
    total_biomass_mass: Option<f64>,
}

pub(super) struct Marker {
    pub(super) name: String,
    pub(super) time_sec: f64,
    order: u64,
}

#[derive(Default)]
struct Mean {
    weighted_sum: f64,
    weight: u64,
}

impl Mean {
    fn add(&mut self, value: Option<f64>, weight: u64) {
        if let Some(value) = value {
            self.weighted_sum += value * weight as f64;
            self.weight += weight;
        }
    }

    fn value(&self) -> Option<f64> {
        (self.weight != 0).then_some(self.weighted_sum / self.weight as f64)
    }
}

pub(super) struct Section {
    pub(super) name: String,
    pub(super) occurrence: usize,
    pub(super) start_sec: f64,
    pub(super) duration_sec: f64,
    pub(super) onset_count: u64,
    pub(super) rain_impact_count: u64,
    pub(super) flora_samples: u64,
    consonance_score: Mean,
    consonance_level: Mean,
    beat_confidence: Mean,
    stability_level: Mean,
    flora_biomass_mass: Mean,
}

impl Section {
    pub(super) fn means(&self) -> [Option<f64>; 5] {
        [
            self.consonance_score.value(),
            self.consonance_level.value(),
            self.beat_confidence.value(),
            self.stability_level.value(),
            self.flora_biomass_mass.value(),
        ]
    }
}

pub(super) struct Analysis {
    pub(super) effective_seed: u64,
    pub(super) spawns: u64,
    pub(super) respawns: u64,
    pub(super) death_lifetimes: Vec<f64>,
    pub(super) extinct: bool,
    pub(super) sections: Vec<Section>,
}

enum Observation {
    Population {
        count: u64,
        score: Option<f64>,
        level: Option<f64>,
    },
    Listener {
        confidence: Option<f64>,
        stability: Option<f64>,
    },
    Flora(Option<f64>),
    Onset,
    RainImpact,
}

#[derive(Default)]
struct Alive {
    current: Option<(f64, u64)>,
    ever_positive: bool,
    first_extinction: Option<f64>,
}

impl Alive {
    fn add(&mut self, time: f64, count: u64) {
        if let Some((at, total)) = &mut self.current
            && *at == time
        {
            *total += count;
            return;
        }
        self.finish_hop();
        self.current = Some((time, count));
    }

    fn finish_hop(&mut self) {
        if let Some((time, count)) = self.current.take() {
            if self.ever_positive && count == 0 {
                self.first_extinction.get_or_insert(time);
            }
            self.ever_positive |= count > 0;
        }
    }
}

fn records(path: &Path, mut visit: impl FnMut(Record<'_>) -> Result<()>) -> Result<(u64, f64)> {
    let mut seed = None;
    let mut end = None;
    let file = File::open(path).map_err(|err| format!("open report {}: {err}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut number = 0;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return Ok((
                seed.ok_or("missing report meta.seed")?,
                end.ok_or("missing performance_end")?,
            ));
        }
        number += 1;
        if !line.trim().is_empty() {
            let result = serde_json::from_str::<Record<'_>>(&line)
                .map_err(Into::into)
                .and_then(|record| {
                    if end.is_some() {
                        return Err("unexpected record after performance_end".into());
                    }
                    match record.kind {
                        "meta" => {
                            if seed
                                .replace(record.seed.ok_or("meta missing seed")?)
                                .is_some()
                            {
                                return Err("duplicate meta record".into());
                            }
                        }
                        "performance_end" => {
                            if record.script_failed.ok_or("missing script_failed")? {
                                return Err("renderer reported a script failure".into());
                            }
                            end = Some(
                                record
                                    .score_end_sec
                                    .filter(|s| *s >= 0.)
                                    .ok_or("invalid score_end_sec")?,
                            );
                        }
                        _ => visit(record)?,
                    }
                    Ok(())
                });
            result.map_err(|err: Box<dyn std::error::Error + Send + Sync>| {
                format!("report {} line {number}: {err}", path.display())
            })?;
        }
    }
}

pub(super) fn completed_seed(path: &Path) -> Result<u64> {
    records(path, |_| Ok(())).map(|(seed, _)| seed)
}

// A failed renderer can leave just the header.
pub(super) fn read_seed(path: &Path) -> Result<u64> {
    let mut line = String::new();
    BufReader::new(File::open(path)?).read_line(&mut line)?;
    let record: Record<'_> = serde_json::from_str(&line)?;
    match (record.kind, record.seed) {
        ("meta", Some(seed)) => Ok(seed),
        _ => Err("report must begin with meta.seed".into()),
    }
}

fn marker(record: Record<'_>) -> Result<Marker> {
    Ok(Marker {
        name: record.name.ok_or("scene_marker missing name")?,
        time_sec: record.time_sec.ok_or("scene_marker missing time_sec")?,
        order: record.order.ok_or("scene_marker missing order")?,
    })
}

fn sort_markers(markers: &mut [Marker]) {
    markers.sort_by(|a, b| {
        a.time_sec
            .total_cmp(&b.time_sec)
            .then_with(|| a.order.cmp(&b.order))
    });
}

pub(super) fn read_markers(path: &Path) -> Result<(Vec<Marker>, f64)> {
    let mut markers = Vec::new();
    let (_, end) = records(path, |record| {
        if record.kind == "scene_marker" {
            markers.push(marker(record)?);
        }
        Ok(())
    })?;
    sort_markers(&mut markers);
    Ok((markers, end))
}

pub(super) fn analyze(path: &Path, duration: f64) -> Result<Analysis> {
    let mut spawns = 0;
    let mut respawns = 0;
    let mut death_lifetimes = Vec::new();
    let mut alive = Alive::default();
    let mut markers = Vec::new();
    let mut observations = Vec::new();
    let (effective_seed, score_end) = records(path, |record| {
        let time = || record.time_sec.ok_or("record missing time_sec");
        let observation = match record.kind {
            "scene_marker" => {
                markers.push(marker(record)?);
                return Ok(());
            }
            "spawn" => {
                spawns += 1;
                return Ok(());
            }
            "respawn" => {
                respawns += 1;
                return Ok(());
            }
            "death" => {
                death_lifetimes.push(record.lifetime_sec.ok_or("death missing lifetime_sec")?);
                return Ok(());
            }
            "rhythm_observation" => {
                // The producer emits this after all population rows, including empty hops.
                alive.add(time()?, 0);
                alive.finish_hop();
                return Ok(());
            }
            "population_step" => {
                let count = record
                    .alive_count
                    .ok_or("population_step missing alive_count")?;
                alive.add(time()?, count);
                Observation::Population {
                    count,
                    score: record.mean_c_field_score,
                    level: record.mean_c_field_level,
                }
            }
            "listener_state" => Observation::Listener {
                confidence: record.beat_confidence,
                stability: record.stability_level,
            },
            "flora" => Observation::Flora(record.total_biomass_mass),
            "onset" => Observation::Onset,
            "rain_impact" => {
                let sample = record.sample.ok_or("rain impact missing sample")?;
                let rate = record
                    .sample_rate
                    .filter(|r| *r > 0.0)
                    .ok_or("invalid rain sample rate")?;
                observations.push((sample as f64 / rate, Observation::RainImpact));
                return Ok(());
            }
            _ => return Ok(()),
        };
        observations.push((time()?, observation));
        Ok(())
    })?;
    let duration = duration.min(score_end);
    alive.finish_hop();
    sort_markers(&mut markers);
    let mut occurrences = HashMap::new();
    let mut sections = Vec::new();
    for (index, mark) in markers.iter().enumerate() {
        if mark.time_sec >= duration {
            break;
        }
        let end = markers
            .get(index + 1)
            .map_or(duration, |next| next.time_sec.min(duration));
        let occurrence = occurrences.entry(&mark.name).or_insert(0);
        *occurrence += 1;
        sections.push(Section {
            name: mark.name.clone(),
            occurrence: *occurrence,
            start_sec: mark.time_sec,
            duration_sec: end - mark.time_sec,
            onset_count: 0,
            rain_impact_count: 0,
            flora_samples: 0,
            consonance_score: Mean::default(),
            consonance_level: Mean::default(),
            beat_confidence: Mean::default(),
            stability_level: Mean::default(),
            flora_biomass_mass: Mean::default(),
        });
    }
    for (time, observation) in observations {
        let index = sections.partition_point(|section| section.start_sec <= time);
        if index == 0 || time >= duration {
            continue;
        }
        let section = &mut sections[index - 1];
        match observation {
            Observation::Population {
                count,
                score,
                level,
            } => {
                section.consonance_score.add(score, count);
                section.consonance_level.add(level, count);
            }
            Observation::Listener {
                confidence,
                stability,
            } => {
                section.beat_confidence.add(confidence, 1);
                section.stability_level.add(stability, 1);
            }
            Observation::Flora(mass) => {
                section.flora_samples += 1;
                section.flora_biomass_mass.add(mass, 1);
            }
            Observation::RainImpact => section.rain_impact_count += 1,
            Observation::Onset => section.onset_count += 1,
        }
    }
    Ok(Analysis {
        effective_seed,
        spawns,
        respawns,
        death_lifetimes,
        extinct: alive.first_extinction.is_some_and(|at| at < score_end),
        sections,
    })
}
