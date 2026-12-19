use super::{
    Manifest, Provenance, RenderOptions, Result, Run, SCHEMA_VERSION, Status, Variant, hex_digest,
    safe_name, sha256, summary, telemetry, timestamp, write_json,
};
use conchordal::config::AppConfig;
use hound::{SampleFormat, WavReader, WavSpec};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    env,
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Command, ExitStatus},
    sync::Mutex,
    thread,
};

fn private_workspace() -> Result<tempfile::TempDir> {
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(fs::Permissions::from_mode(0o700));
    }
    Ok(builder.prefix("conchordal-atelier-").tempdir()?)
}

struct Renderer {
    path: PathBuf,
    executable: PathBuf,
    _snapshot: tempfile::TempDir,
    config: PathBuf,
    duration: Option<f64>,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(super) struct WavMetrics {
    pub(super) wav_max_peak_linear: f64,
    pub(super) wav_max_peak_dbfs: Option<f64>,
    pub(super) wav_clipped_samples: u64,
    pub(super) duration_sec: f64,
    pub(super) sample_rate: u32,
    pub(super) channels: u16,
}

#[derive(Clone, Copy, Default, Serialize, Deserialize)]
pub(super) struct LogMetrics {
    pub(super) peak_log_warnings: u64,
    pub(super) script_warnings: u64,
}

pub(super) struct Analysis {
    pub(super) wav: WavMetrics,
    pub(super) log: LogMetrics,
    pub(super) report: telemetry::Analysis,
}

fn snapshot_score(path: &Path, snapshot: &Path) -> Result<String> {
    let source = fs::read(path)?;
    File::create_new(snapshot)?.write_all(&source)?;
    Ok(hex_digest(&Sha256::digest(&source)))
}

fn file_path(path: &Path) -> Result<PathBuf> {
    let path = std::path::absolute(path)?;
    if !path.is_file() {
        return Err(format!("expected an existing file at {}", path.display()).into());
    }
    Ok(path)
}

fn renderer_path(explicit: Option<PathBuf>) -> Result<PathBuf> {
    let candidate = match explicit.or_else(|| env::var_os("CONCHORDAL_RENDER_BIN").map(Into::into))
    {
        Some(path) => path,
        None => env::current_exe()?
            .with_file_name(format!("conchordal-render{}", env::consts::EXE_SUFFIX)),
    };
    let hint = "use --renderer or CONCHORDAL_RENDER_BIN to specify conchordal-render";
    let path = file_path(&candidate).map_err(|err| format!("renderer: {err}; {hint}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if path.metadata()?.permissions().mode() & 0o111 == 0 {
            return Err(format!("renderer is not executable: {}; {hint}", path.display()).into());
        }
    }
    Ok(path)
}

impl Renderer {
    fn new(options: RenderOptions, directory: &Path) -> Result<Self> {
        let path = renderer_path(options.renderer)?;
        let config = match options.config {
            Some(path) => Some(path),
            None => Path::new("config.toml")
                .try_exists()?
                .then(|| "config.toml".into()),
        };
        let config = match config {
            Some(path) => {
                let source = fs::read_to_string(&path)
                    .map_err(|err| format!("read config {}: {err}", path.display()))?;
                AppConfig::from_toml(&source)
                    .map_err(|err| format!("invalid config {}: {err:#}", path.display()))?
            }
            None => AppConfig::from_toml("")?,
        };
        let config_text = toml::to_string_pretty(&config)?;
        fs::create_dir_all(directory)?;
        let config = directory.join("effective-config.toml");
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&config)
            .map_err(|err| format!("create {}: {err}", config.display()))?;
        file.write_all(config_text.as_bytes())?;
        // Pin the bytes used by every seed, even across a concurrent rebuild.
        let snapshot = private_workspace()?;
        let executable = snapshot
            .path()
            .join(path.file_name().ok_or("renderer has no file name")?);
        fs::copy(&path, &executable)?;
        Ok(Self {
            path,
            executable,
            _snapshot: snapshot,
            config,
            duration: options.duration,
        })
    }

    fn run(
        &self,
        score: &Path,
        seed: u64,
        wav: &Path,
        report: Option<&Path>,
        log: &Path,
    ) -> Result<ExitStatus> {
        let log_file = OpenOptions::new().write(true).create_new(true).open(log)?;
        let mut command = Command::new(&self.executable);
        command
            .arg(score)
            .arg("-o")
            .arg(wav)
            .arg("--config")
            .arg(&self.config)
            .arg("--seed")
            .arg(seed.to_string())
            .env("NO_COLOR", "1")
            .stdout(log_file.try_clone()?)
            .stderr(log_file);
        if let Some(path) = report {
            command.arg("--report").arg(path);
        }
        if let Some(sec) = self.duration {
            command.arg("--duration").arg(sec.to_string());
        }
        command.status().map_err(|err| {
            format!(
                "execute renderer {} for {}: {err}",
                self.path.display(),
                score.display()
            )
            .into()
        })
    }
}

pub(super) fn trial(
    directory: &Path,
    seeds: &[u64],
    jobs: Option<usize>,
    options: RenderOptions,
    inputs: &[String],
) -> Result<()> {
    let directory = std::path::absolute(directory)?;
    let mut names = HashSet::new();
    let mut variants: Vec<_> = inputs
        .iter()
        .map(|input| {
            let Some((name, script)) = input.split_once('=') else {
                return Err(format!("expected NAME=PATH, got {input:?}").into());
            };
            if !safe_name(name) || !names.insert(name) {
                return Err(format!("invalid or duplicate variant name {name:?}").into());
            }
            let path = file_path(Path::new(script))?;
            if !path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("rhai"))
            {
                return Err(format!("expected a .rhai script: {}", path.display()).into());
            }
            Ok(Variant {
                name: name.into(),
                script: Provenance {
                    sha256: String::new(),
                    path,
                },
                snapshot_path: PathBuf::from("scores").join(format!("{name}.rhai")),
            })
        })
        .collect::<Result<_>>()?;

    let snapshots = directory.join("scores");
    if snapshots.try_exists()? {
        return Err(format!("trial output already exists: {}", snapshots.display()).into());
    }
    let mut runs = Vec::new();
    for (index, variant) in variants.iter().enumerate() {
        for &seed in seeds {
            let prefix = format!("{}_s{seed}", variant.name);
            runs.push((
                index,
                Run {
                    variant: variant.name.clone(),
                    requested_seed: seed,
                    effective_seed: None,
                    status: Status::Failed,
                    exit_code: None,
                    partial_output: false,
                    error: None,
                    wav_path: format!("{prefix}.wav").into(),
                    report_path: format!("{prefix}.jsonl").into(),
                    log_path: format!("{prefix}.log").into(),
                    wav_metrics: None,
                    log_metrics: None,
                    wav_sha256: None,
                    report_sha256: None,
                },
            ));
        }
    }
    let outputs = [
        "manifest.json",
        "summary.json",
        "summary.md",
        "effective-config.toml",
    ];
    for path in outputs.iter().map(Path::new).chain(
        runs.iter()
            .flat_map(|(_, run)| [&*run.wav_path, &*run.report_path, &*run.log_path]),
    ) {
        let path = directory.join(path);
        match fs::symlink_metadata(&path) {
            Ok(_) => return Err(format!("trial output already exists: {}", path.display()).into()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(format!("inspect {}: {err}", path.display()).into()),
        }
    }

    let renderer = Renderer::new(options, &directory)?;
    // All seeds consume the same bytes even if the composer edits the original mid-trial.
    fs::create_dir(&snapshots)?;
    for variant in &mut variants {
        variant.script.sha256 = snapshot_score(
            &variant.script.path,
            &directory.join(&variant.snapshot_path),
        )?;
    }
    let renderer_hash = sha256(&renderer.executable)?;
    let config_hash = sha256(&renderer.config)?;
    let timestamp = timestamp();
    let jobs = jobs
        .unwrap_or_else(|| thread::available_parallelism().map_or(1, |n| n.get().min(4)))
        .min(runs.len());
    let work = Mutex::new(runs.into_iter().enumerate());
    let mut completed = thread::scope(|scope| -> Result<_> {
        let mut workers = Vec::new();
        for _ in 0..jobs {
            workers.push(thread::Builder::new().spawn_scoped(scope, || {
                let mut completed = Vec::new();
                loop {
                    let next = work.lock().expect("trial queue").next();
                    let Some((index, (variant, run))) = next else {
                        break;
                    };
                    let (run, analysis) = trial_run(
                        &renderer,
                        &directory,
                        &directory.join(&variants[variant].snapshot_path),
                        run,
                    );
                    completed.push((index, run, analysis));
                }
                completed
            })?);
        }
        let mut completed = Vec::new();
        for worker in workers {
            completed.extend(worker.join().map_err(|_| "trial worker panicked")?);
        }
        Ok(completed)
    })?;
    completed.sort_unstable_by_key(|&(index, ..)| index);
    let (runs, analyses) = completed
        .into_iter()
        .map(|(_, run, analysis)| (run, analysis))
        .unzip();
    let manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        timestamp,
        renderer: Provenance {
            path: renderer.path,
            sha256: renderer_hash,
        },
        effective_config: Provenance {
            path: "effective-config.toml".into(),
            sha256: config_hash,
        },
        duration_limit_sec: renderer.duration,
        variants,
        runs,
    };
    write_json(&directory.join("manifest.json"), &manifest)?;
    summary::write(&directory, &manifest, analyses)
}

fn trial_run(
    renderer: &Renderer,
    directory: &Path,
    script: &Path,
    mut run: Run,
) -> (Run, Option<Analysis>) {
    let wav_path = directory.join(&run.wav_path);
    let report_path = directory.join(&run.report_path);
    let log_path = directory.join(&run.log_path);
    let result = (|| -> Result<_> {
        let status = renderer.run(
            script,
            run.requested_seed,
            &wav_path,
            Some(&report_path),
            &log_path,
        )?;
        run.exit_code = status.code();
        if !status.success() {
            return Err(format!("renderer {status}; see {}", run.log_path.display()).into());
        }
        let log = log_metrics(&log_path)?;
        run.log_metrics = Some(log);
        let wav = wav_metrics(&wav_path)?;
        run.wav_metrics = Some(wav);
        let report = telemetry::analyze(&report_path, wav.duration_sec)?;
        run.effective_seed = Some(report.effective_seed);
        run.wav_sha256 = Some(sha256(&wav_path)?);
        run.report_sha256 = Some(sha256(&report_path)?);
        Ok(Analysis { wav, log, report })
    })();
    match result {
        Ok(analysis) => {
            run.status = Status::Ok;
            (run, Some(analysis))
        }
        Err(err) => {
            run.effective_seed = telemetry::read_seed(&report_path).ok();
            run.partial_output = wav_path.exists() || report_path.exists();
            run.error = Some(err.to_string());
            (run, None)
        }
    }
}

fn log_metrics(path: &Path) -> Result<LogMetrics> {
    let mut metrics = LogMetrics::default();
    for line in BufReader::new(File::open(path)?).lines() {
        let line = line?;
        if let Some(message) = line.split_once("Audio peak ").map(|(_, message)| message)
            && (message.starts_with("high: ") || message.starts_with("nearing clip: "))
        {
            metrics.peak_log_warnings += 1;
        }
        if line.contains(": warning: ") {
            metrics.script_warnings += 1;
        }
    }
    Ok(metrics)
}

fn open_wav(path: &Path) -> Result<WavReader<BufReader<File>>> {
    Ok(WavReader::open(path).map_err(|err| format!("read WAV {}: {err}", path.display()))?)
}

fn check_i16(spec: WavSpec) -> Result<()> {
    if spec.bits_per_sample != 16
        || spec.sample_format != SampleFormat::Int
        || spec.channels == 0
        || spec.sample_rate == 0
    {
        return Err(format!("expected a valid 16-bit PCM WAV, got {spec:?}").into());
    }
    Ok(())
}

fn wav_metrics(path: &Path) -> Result<WavMetrics> {
    let mut wav = open_wav(path)?;
    let spec = wav.spec();
    check_i16(spec)?;
    let duration_sec = f64::from(wav.duration()) / f64::from(spec.sample_rate);
    let mut peak = 0;
    let mut clipped = 0;
    for sample in wav.samples::<i16>() {
        let sample = sample?;
        peak = peak.max(sample.unsigned_abs());
        clipped += u64::from(sample.unsigned_abs() >= i16::MAX as u16);
    }
    let linear = f64::from(peak) / 32768.0;
    Ok(WavMetrics {
        wav_max_peak_linear: linear,
        wav_max_peak_dbfs: (peak != 0).then(|| 20.0 * linear.log10()),
        wav_clipped_samples: clipped,
        duration_sec,
        sample_rate: spec.sample_rate,
        channels: spec.channels,
    })
}

pub(super) fn identity(seeds: &[u64], options: RenderOptions, scores: [&Path; 2]) -> Result<bool> {
    let scores = [file_path(scores[0])?, file_path(scores[1])?];
    let temp = private_workspace()?;
    let renderer = Renderer::new(options, temp.path())?;
    let mut scores = scores;
    for (side, score) in ["a", "b"].into_iter().zip(&mut scores) {
        let dir = temp.path().join(side);
        fs::create_dir(&dir)?;
        let snapshot = dir.join(score.file_name().ok_or("score has no file name")?);
        snapshot_score(score, &snapshot)?;
        *score = snapshot;
    }
    let mut identical = true;
    let mut observed = HashSet::new();
    for &seed in seeds {
        let wavs = [
            temp.path().join(format!("a_s{seed}.wav")),
            temp.path().join(format!("b_s{seed}.wav")),
        ];
        let mut effective = [0; 2];
        for (index, (score, wav)) in scores.iter().zip(&wavs).enumerate() {
            let log = wav.with_extension("log");
            let report = wav.with_extension("jsonl");
            let status = renderer.run(score, seed, wav, Some(&report), &log)?;
            if !status.success() {
                let output = fs::read_to_string(log)?;
                return Err(format!(
                    "identity seed {seed} score {}: renderer {status}\n{}",
                    if index == 0 { "A" } else { "B" },
                    output
                        .lines()
                        .rev()
                        .take(8)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>()
                        .join("\n")
                )
                .into());
            }
            effective[index] = telemetry::completed_seed(&report)?;
            fs::remove_file(report)?;
        }
        let repeated = !observed.insert(effective);
        let label = if effective != [seed; 2] || repeated {
            format!(
                "requested seed {seed}, effective seeds A={} B={}{}",
                effective[0],
                effective[1],
                if repeated { " (repeated pair)" } else { "" }
            )
        } else {
            format!("seed {seed}")
        };
        identical &= compare_wavs(&label, &wavs)?;
        for wav in wavs {
            fs::remove_file(wav.with_extension("log"))?;
            fs::remove_file(wav)?;
        }
    }
    Ok(identical)
}

fn compare_wavs(label: &str, paths: &[PathBuf; 2]) -> Result<bool> {
    let mut a = open_wav(&paths[0])?;
    let mut b = open_wav(&paths[1])?;
    let spec = a.spec();
    let frames = a.duration();
    let other_frames = b.duration();
    if spec != b.spec() {
        println!(
            "MISMATCH {label}: WAV format A={spec:?}, B={:?}; frames A={frames}, B={other_frames}",
            b.spec()
        );
        return Ok(false);
    }
    check_i16(spec)?;
    let mut a_samples = a.samples::<i16>();
    let mut b_samples = b.samples::<i16>();
    let mut hash = Sha256::new();
    let mut first_diff = None;
    let mut max_diff = 0;
    let mut index = 0;
    loop {
        let a = a_samples.next().transpose()?;
        let b = b_samples.next().transpose()?;
        if let (Some(a), Some(b)) = (a, b) {
            max_diff = max_diff.max(a.abs_diff(b));
            if a == b && first_diff.is_none() {
                hash.update(a.to_le_bytes());
            }
        } else if a.is_none() && b.is_none() {
            break;
        }
        if a != b && first_diff.is_none() {
            first_diff = Some((index, a, b));
        }
        index += 1;
    }
    if let Some((index, a, b)) = first_diff {
        let channels = u64::from(spec.channels);
        let frame = index / channels;
        let channel = index % channels;
        let time = frame as f64 / f64::from(spec.sample_rate);
        let display = |sample: Option<i16>| sample.map_or_else(|| "EOF".into(), |s| s.to_string());
        println!(
            "MISMATCH {label}: first differing frame {frame} at {time:.9} sec, channel {channel} (zero-based), A={}, B={}; frames A={frames}, B={other_frames}; max absolute difference {max_diff} over shared samples",
            display(a),
            display(b)
        );
        return Ok(false);
    }
    let duration = f64::from(frames) / f64::from(spec.sample_rate);
    println!(
        "IDENTICAL {label}: {} channels, {} Hz, PCM i16, {frames} frames, {duration:.9} sec, PCM SHA-256 {}",
        spec.channels,
        spec.sample_rate,
        hex_digest(&hash.finalize())
    );
    Ok(true)
}
