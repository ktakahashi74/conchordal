use super::{
    Manifest, Result, Run, SCHEMA_VERSION, Status, check_version, hex_digest, parse_positive,
    parse_seeds, read_json, safe_name, telemetry, timestamp, write_json,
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
    let mut groups: HashMap<&str, Vec<&Run>> = HashMap::new();
    for run in &manifest.runs {
        if run.status == Status::Ok
            && (options.variants.is_empty() || options.variants.contains(&run.variant))
            && seeds
                .as_ref()
                .is_none_or(|seeds| seeds.contains(&run.requested_seed))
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
            let wav = directory.join(&run.wav_path);
            let mut start = options.from;
            if let Some(section) = &options.section {
                let markers =
                    telemetry::read_markers(&directory.join(&run.report_path)).map_err(|err| {
                        if options.blind {
                            format!("cannot read scene markers for {entry_label}")
                        } else {
                            format!("cannot read scene markers for {entry_label}: {err}")
                        }
                    })?;
                let matching: Vec<_> = markers
                    .iter()
                    .filter(|marker| marker.name == *section)
                    .collect();
                let occurrence = options.occurrence.unwrap_or(1);
                let Some(marker) = matching.get(occurrence - 1) else {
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
                if let Some(wav) = &run.wav_metrics
                    && marker.time_sec >= wav.duration_sec
                {
                    return Err(format!(
                        "{entry_label}: section occurrence {occurrence} starts at {}s, outside the rendered audio ({}s)",
                        marker.time_sec, wav.duration_sec
                    ).into());
                }
                start = Some(marker.time_sec);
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
                    start_sec: start,
                    length_sec: options.len,
                });
                PathBuf::from(format!("{entry_label}.wav"))
            } else {
                wav
            };
            entries.push(Entry {
                label: entry_label,
                path,
                start_sec: start,
                length_sec: options.len,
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
                let link = source.canonicalize().and_then(|source| {
                    fs::hard_link(&source, &target)
                        .or_else(|_| fs::copy(&source, &target).map(|_| ()))
                });
                link.map_err(|err| {
                    format!(
                        "cannot create anonymous WAV for {}: {}",
                        entry.label,
                        err.kind()
                    )
                })?;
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
            "{}  {:?}  start={}  length={}",
            entry.label,
            entry.path,
            seconds(entry.start_sec, "beginning"),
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
    println!("| Label | Entry | Variant | Requested seed | Effective seed | Start | Length |");
    println!("|---|---|---|---:|---:|---:|---:|");
    for entry in key.entries {
        println!(
            "| {} | {} | {} | {} | {} | {} | {} |",
            entry.label,
            entry.entry_label,
            entry.variant,
            entry.requested_seed,
            entry.effective_seed,
            seconds(entry.start_sec, "beginning"),
            seconds(entry.length_sec, "full")
        );
    }
    Ok(())
}

pub(super) fn decide(directory: &Path, pick: &str, id: Option<&str>, note: &str) -> Result<()> {
    let (manifest, manifest_sha256) = manifest(directory)?;
    let key = blind_key(directory, id)?;
    let blind = key.as_ref().and_then(|key| {
        key.entries
            .iter()
            .find(|entry| entry.label == pick || entry.entry_label == pick)
            .map(|entry| (key, entry))
    });
    if let Some((key, _)) = blind
        && key.manifest_sha256 != manifest_sha256
    {
        return Err(format!(
            "manifest SHA-256 changed since audition {}",
            key.audition_id
        )
        .into());
    }
    let name = blind.map_or(pick, |(_, entry)| &entry.variant);
    let variant = manifest
        .variants
        .iter()
        .find(|variant| variant.name == name)
        .ok_or_else(|| format!("unknown variant or blind label {pick:?}"))?;
    let mut line = serde_json::to_vec(&serde_json::json!({
        "timestamp": timestamp(),
        "audition_id": blind.map(|(key, _)| &key.audition_id),
        "picked_label": blind.map(|_| pick),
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
