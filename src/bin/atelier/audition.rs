use super::{
    Manifest, Result, Run, SCHEMA_VERSION, Status, check_version, hex_digest, parse_positive,
    parse_seeds, read_json, safe_name, sha256, telemetry, timestamp, write_json,
};
use clap::Args;
use conchordal::cli::parse_duration;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Args)]
pub(super) struct Options {
    dir: PathBuf,
    #[arg(long, value_delimiter = ',')]
    variants: Vec<String>,
    #[arg(long)]
    seeds: Option<String>,
    #[arg(long, conflicts_with = "from")]
    section: Option<String>,
    #[arg(long, requires = "section", value_parser = parse_positive)]
    occurrence: Option<usize>,
    #[arg(long, value_name = "SEC", value_parser = parse_duration)]
    from: Option<f64>,
    #[arg(long, value_name = "SEC", value_parser = parse_duration)]
    len: Option<f64>,
    #[arg(long)]
    blind: bool,
    #[arg(long, requires = "blind")]
    blind_seed: Option<u64>,
    #[arg(long)]
    dry_run: bool,
}

#[derive(Serialize)]
struct Entry {
    label: String,
    path: PathBuf,
    start_sec: Option<f64>,
    length_sec: Option<f64>,
}

#[derive(Serialize, Deserialize)]
struct BlindEntry {
    label: String,
    entry_label: String,
    variant: String,
    requested_seed: u64,
    effective_seed: u64,
    original_wav_path: PathBuf,
    wav_sha256: String,
    start_sec: Option<f64>,
    length_sec: Option<f64>,
}

#[derive(Serialize, Deserialize)]
struct BlindKey {
    schema_version: u32,
    audition_id: String,
    timestamp: u64,
    blind_seed: u64,
    manifest_sha256: String,
    entries: Vec<BlindEntry>,
}

#[derive(Serialize, Deserialize)]
struct Latest {
    audition_id: String,
}

fn manifest(directory: &Path) -> Result<(Manifest, String)> {
    let path = directory.join("manifest.json");
    let bytes = fs::read(&path).map_err(|err| format!("read {}: {err}", path.display()))?;
    let manifest: Manifest =
        serde_json::from_slice(&bytes).map_err(|err| format!("parse {}: {err}", path.display()))?;
    check_version(manifest.schema_version, "manifest")?;
    Ok((manifest, hex_digest(&Sha256::digest(&bytes))))
}

fn verify(path: &Path, digest: &str, label: &str, kind: &str) -> Result<()> {
    // Never reveal the original variant path in blind diagnostics.
    if !sha256(path).is_ok_and(|actual| actual == digest) {
        return Err(format!("{label}: {kind} is missing or its SHA-256 has changed").into());
    }
    Ok(())
}

impl Run {
    fn verify<'a>(&'a self, directory: &Path, label: &str) -> Result<&'a str> {
        let digest = self.wav_sha256.as_deref().ok_or("missing WAV digest")?;
        verify(&directory.join(&self.wav_path), digest, label, "WAV")?;
        verify(
            &directory.join(&self.report_path),
            self.report_sha256
                .as_deref()
                .ok_or("missing report digest")?,
            label,
            "report",
        )?;
        Ok(digest)
    }
}

fn letter_label(mut index: usize) -> String {
    let mut digits = Vec::new();
    loop {
        digits.push(char::from(b'A' + (index % 26) as u8));
        if index < 26 {
            break;
        }
        index = index / 26 - 1;
    }
    digits.into_iter().rev().collect()
}

fn audition_dir(directory: &Path) -> Result<(PathBuf, String)> {
    let root = directory.join("auditions");
    fs::create_dir_all(&root)?;
    loop {
        let id = format!("audition-{}-{:016x}", timestamp(), rand::random::<u64>());
        let path = root.join(&id);
        match fs::create_dir(&path) {
            Ok(()) => return Ok((path, id)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err.into()),
        }
    }
}

pub(super) fn play(options: Options) -> Result<()> {
    let directory = std::path::absolute(&options.dir)?;
    let (manifest, manifest_sha256) = manifest(&directory)?;
    for name in &options.variants {
        if !manifest
            .variants
            .iter()
            .any(|variant| variant.name == *name)
        {
            return Err(if options.blind {
                "unknown variant in --variants".into()
            } else {
                format!("unknown variant {name:?}").into()
            });
        }
    }

    let seeds: Option<HashSet<_>> = options
        .seeds
        .as_deref()
        .map(parse_seeds)
        .transpose()?
        .map(|seeds| seeds.into_iter().collect());
    let mut seen = HashSet::new();
    let mut groups: HashMap<&str, Vec<&Run>> = HashMap::new();
    for run in &manifest.runs {
        if run.status == Status::Ok
            && (options.variants.is_empty() || options.variants.contains(&run.variant))
            && seeds
                .as_ref()
                .is_none_or(|seeds| seeds.contains(&run.requested_seed))
            && seen.insert((&run.variant, run.effective_seed))
        {
            groups.entry(&run.variant).or_default().push(run);
        }
    }
    let mut names: Vec<_> = manifest
        .variants
        .iter()
        .map(|v| v.name.as_str())
        .filter(|name| groups.contains_key(name))
        .collect();
    if names.is_empty() {
        return Err("no successful runs match the audition filters".into());
    }
    let blind_seed = options
        .blind
        .then(|| options.blind_seed.unwrap_or_else(rand::random));
    if let Some(seed) = blind_seed {
        names.shuffle(&mut StdRng::seed_from_u64(seed));
    }

    let mut entries = Vec::new();
    let mut key_entries = Vec::new();
    let mut marker_notes = Vec::new();
    for (index, name) in names.into_iter().enumerate() {
        let label = if options.blind {
            letter_label(index)
        } else {
            name.to_owned()
        };
        for (index, run) in groups[name].iter().enumerate() {
            let entry_label = if options.blind {
                format!("{label}_{:02}", index + 1)
            } else {
                format!("{label}_s{}", run.requested_seed)
            };
            let wav_sha256 = run.verify(&directory, &entry_label)?;
            let wav = directory.join(&run.wav_path);
            let duration = run
                .wav_metrics
                .as_ref()
                .ok_or("missing WAV duration")?
                .duration_sec;
            if options.from.is_some_and(|start| start >= duration) {
                return Err(format!("{entry_label}: --from is outside the rendered audio").into());
            }
            let mut start = options.from;
            let mut length = options.len;
            if let Some(section) = &options.section {
                let (markers, score_end) =
                    telemetry::read_markers(&directory.join(&run.report_path)).map_err(|err| {
                        if options.blind {
                            format!("cannot read scene markers for {entry_label}")
                        } else {
                            format!("cannot read scene markers for {entry_label}: {err}")
                        }
                    })?;
                let matching: Vec<_> = markers
                    .iter()
                    .enumerate()
                    .filter(|(_, marker)| marker.name == *section)
                    .collect();
                let occurrence = options.occurrence.unwrap_or(1);
                let Some(&(marker_index, marker)) = matching.get(occurrence - 1) else {
                    let available: Vec<_> = markers
                        .iter()
                        .map(|marker| {
                            if options.blind
                                && manifest
                                    .variants
                                    .iter()
                                    .any(|v| marker.name.contains(&v.name))
                            {
                                "\"[redacted]\"".into()
                            } else {
                                format!("{:?}", marker.name)
                            }
                        })
                        .collect();
                    let available = if available.is_empty() {
                        "none".into()
                    } else {
                        available.join(", ")
                    };
                    let requested = if options.blind {
                        "requested section".into()
                    } else {
                        format!("section {section:?}")
                    };
                    return Err(format!(
                        "{entry_label}: {requested} occurrence {occurrence} is missing ({} matches); available markers: {available}",
                        matching.len()
                    ).into());
                };
                if matching.len() > 1 {
                    marker_notes.push(format!(
                        "{entry_label}: {} matching markers; using occurrence {occurrence}",
                        matching.len()
                    ));
                }
                let limit = duration.min(score_end);
                let end = markers
                    .get(marker_index + 1)
                    .map_or(limit, |next| next.time_sec.min(limit));
                if end <= marker.time_sec {
                    return Err(format!("{entry_label}: empty marker interval").into());
                }
                start = Some(marker.time_sec);
                let available = end - marker.time_sec;
                length = Some(length.map_or(available, |requested| requested.min(available)));
            }
            let path = if options.blind {
                let effective_seed = run.effective_seed.ok_or_else(|| {
                    format!("{entry_label}: successful run has no effective seed")
                })?;
                key_entries.push(BlindEntry {
                    label: label.clone(),
                    entry_label: entry_label.clone(),
                    variant: name.into(),
                    requested_seed: run.requested_seed,
                    effective_seed,
                    original_wav_path: run.wav_path.clone(),
                    wav_sha256: wav_sha256.to_owned(),
                    start_sec: start,
                    length_sec: length,
                });
                PathBuf::from(format!("{entry_label}.wav"))
            } else {
                wav
            };
            entries.push(Entry {
                label: entry_label,
                path,
                start_sec: start,
                length_sec: length,
            });
        }
    }

    let mut argv = vec!["--no-video".to_owned()];
    for entry in &entries {
        argv.push("--{".into());
        let path = entry.path.to_str().ok_or("audition path is not UTF-8")?;
        argv.push(path.into());
        if let Some(start) = entry.start_sec {
            argv.push(format!("--start={start}"));
        }
        if let Some(length) = entry.length_sec {
            argv.push(format!("--length={length}"));
        }
        argv.push(format!("--force-media-title={}", entry.label));
        argv.push("--}".into());
    }

    let (path, id) = audition_dir(&directory)?;
    let artifacts = (|| -> Result<()> {
        if let Some(seed) = blind_seed {
            for (entry, blind) in entries.iter().zip(&key_entries) {
                let source = directory.join(&blind.original_wav_path);
                let target = path.join(&entry.path);
                fs::copy(&source, &target).map_err(|err| {
                    format!(
                        "cannot create anonymous WAV for {}: {}",
                        entry.label,
                        err.kind()
                    )
                })?;
                verify(&target, &blind.wav_sha256, &entry.label, "anonymous WAV")?;
            }
            write_json(
                &path.join("blind-key.json"),
                &BlindKey {
                    schema_version: SCHEMA_VERSION,
                    audition_id: id.clone(),
                    timestamp: timestamp(),
                    blind_seed: seed,
                    manifest_sha256,
                    entries: key_entries,
                },
            )?;
        }
        write_json(&path.join("playlist.json"), &entries)?;
        if options.blind {
            let pending = path.join("latest-audition.tmp");
            write_json(
                &pending,
                &Latest {
                    audition_id: id.clone(),
                },
            )?;
            fs::rename(pending, directory.join("latest-audition.json"))?;
        }
        Ok(())
    })();
    if let Err(err) = artifacts {
        let _ = fs::remove_dir_all(&path);
        return Err(err);
    }

    println!("Audition {id}");
    for note in marker_notes {
        println!("{note}");
    }
    for entry in &entries {
        println!(
            "{}  {:?}  start={}  end={}  length={}",
            entry.label,
            entry.path,
            seconds(entry.start_sec, "beginning"),
            seconds(
                entry.length_sec.map(|s| entry.start_sec.unwrap_or(0.0) + s),
                "WAV end"
            ),
            seconds(entry.length_sec, "full")
        );
    }
    if options.dry_run {
        let argv: Vec<_> = std::iter::once("mpv")
            .chain(argv.iter().map(String::as_str))
            .collect();
        println!("mpv cwd: auditions/{id} (relative to trial directory)");
        println!("mpv argv: {}", serde_json::to_string(&argv)?);
    } else {
        let status = Command::new("mpv")
            .current_dir(path)
            .args(argv)
            .status()
            .map_err(|err| format!("start mpv: {err}"))?;
        if !status.success() {
            return Err(format!("mpv {status}").into());
        }
    }
    Ok(())
}

fn seconds(value: Option<f64>, default: &str) -> String {
    value.map_or_else(|| default.into(), |value| format!("{value}s"))
}

fn blind_key(directory: &Path, id: Option<&str>) -> Result<Option<BlindKey>> {
    let latest;
    let id = match id {
        Some(id) => id,
        None => {
            let path = directory.join("latest-audition.json");
            if !path.try_exists()? {
                return Ok(None);
            }
            latest = read_json::<Latest>(&path)?;
            &latest.audition_id
        }
    };
    if !safe_name(id) {
        return Err(format!("invalid audition ID {id:?}").into());
    }
    let key: BlindKey = read_json(&directory.join("auditions").join(id).join("blind-key.json"))?;
    check_version(key.schema_version, "blind key")?;
    if key.audition_id != id {
        return Err(format!("blind key ID {} does not match {id}", key.audition_id).into());
    }
    Ok(Some(key))
}

pub(super) fn reveal(directory: &Path, id: Option<&str>) -> Result<()> {
    let key = blind_key(directory, id)?.ok_or("no recorded blind audition")?;
    println!("Audition {}", key.audition_id);
    println!(
        "| Label | Entry | Variant | Requested seed | Effective seed | Start | End | Length |"
    );
    println!("|---|---|---|---:|---:|---:|---:|---:|");
    for entry in key.entries {
        println!(
            "| {} | {} | {} | {} | {} | {} | {} | {} |",
            entry.label,
            entry.entry_label,
            entry.variant,
            entry.requested_seed,
            entry.effective_seed,
            seconds(entry.start_sec, "beginning"),
            seconds(
                entry.length_sec.map(|s| entry.start_sec.unwrap_or(0.0) + s),
                "WAV end"
            ),
            seconds(entry.length_sec, "full")
        );
    }
    Ok(())
}

pub(super) fn decide(directory: &Path, pick: &str, id: Option<&str>, note: &str) -> Result<()> {
    let (manifest, manifest_sha256) = manifest(directory)?;
    let key = if id.is_some() {
        blind_key(directory, id)?
    } else {
        None
    };
    let name = if let Some(key) = &key {
        if key.manifest_sha256 != manifest_sha256 {
            return Err(format!(
                "manifest SHA-256 changed since audition {}",
                key.audition_id
            )
            .into());
        }
        let audition = directory.join("auditions").join(&key.audition_id);
        for entry in &key.entries {
            let run = manifest
                .runs
                .iter()
                .find(|run| {
                    run.status == Status::Ok
                        && run.variant == entry.variant
                        && run.requested_seed == entry.requested_seed
                        && run.effective_seed == Some(entry.effective_seed)
                        && run.wav_path == entry.original_wav_path
                })
                .ok_or("blind entry does not match trial")?;
            let digest = run.verify(directory, &entry.entry_label)?;
            if entry.wav_sha256 != digest || !safe_name(&entry.entry_label) {
                return Err("blind entry changed since trial".into());
            }
            verify(
                &audition.join(format!("{}.wav", entry.entry_label)),
                digest,
                &entry.entry_label,
                "anonymous WAV",
            )?;
        }
        &key.entries
            .iter()
            .find(|entry| entry.label == pick || entry.entry_label == pick)
            .ok_or_else(|| format!("unknown blind label {pick:?} for {}", key.audition_id))?
            .variant
    } else {
        pick
    };
    if !manifest
        .runs
        .iter()
        .any(|run| run.variant == name && run.status == Status::Ok)
    {
        return Err(format!("no successful run for variant {name:?}").into());
    }
    let variant = manifest
        .variants
        .iter()
        .find(|variant| variant.name == name)
        .ok_or_else(|| format!("unknown variant or blind label {pick:?}"))?;
    if key.is_none() {
        for run in manifest
            .runs
            .iter()
            .filter(|r| r.variant == name && r.status == Status::Ok)
        {
            run.verify(directory, name)?;
        }
    }
    verify(
        &directory.join(&variant.snapshot_path),
        &variant.script.sha256,
        pick,
        "score",
    )?;
    verify(
        &directory.join(&manifest.effective_config.path),
        &manifest.effective_config.sha256,
        pick,
        "config",
    )?;
    let mut line = serde_json::to_vec(&serde_json::json!({
        "timestamp": timestamp(),
        "manifest_sha256": manifest_sha256,
        "audition_id": key.as_ref().map(|key| &key.audition_id),
        "picked_label": key.as_ref().map(|_| pick),
        "variant": variant.name,
        "script_path": variant.script.path,
        "script_sha256": variant.script.sha256,
        "config_sha256": manifest.effective_config.sha256,
        "renderer_sha256": manifest.renderer.sha256,
        "note": note,
    }))?;
    line.push(b'\n');
    let mut file = OpenOptions::new()
        .create(true)
        .read(true)
        .append(true)
        .open(directory.join("decisions.jsonl"))?;
    file.lock()?;
    file.write_all(&line)?;
    println!("Recorded decision for {}", variant.name);
    Ok(())
}
