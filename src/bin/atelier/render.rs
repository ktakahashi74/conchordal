use super::{
    Manifest, Provenance, RenderOptions, Result, Run, SCHEMA_VERSION, Status, Variant,
    check_version, hex_digest, read_json, safe_name, sha256, summary, telemetry, timestamp,
    write_json,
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
    process::{Command, ExitStatus, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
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
    stop: Arc<AtomicBool>,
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
    /// Pin the renderer and read the configuration. The caller stores the
    /// returned text at `config`, where every render reads it.
    fn new(options: RenderOptions, config: PathBuf) -> Result<(Self, String)> {
        let path = renderer_path(options.renderer)?;
        let source = match options.config {
            Some(path) => Some(path),
            None => Path::new("config.toml")
                .try_exists()?
                .then(|| "config.toml".into()),
        };
        let effective = match source {
            Some(path) => {
                let source = fs::read_to_string(&path)
                    .map_err(|err| format!("read config {}: {err}", path.display()))?;
                AppConfig::from_toml(&source)
                    .map_err(|err| format!("invalid config {}: {err:#}", path.display()))?
            }
            None => AppConfig::from_toml("")?,
        };
        // Returning normally after Ctrl-C lets the temporary directories go.
        let stop = Arc::new(AtomicBool::new(false));
        let stop_on_interrupt = Arc::clone(&stop);
        ctrlc::set_handler(move || stop_on_interrupt.store(true, Ordering::SeqCst))?;
        // Pin the bytes used by every seed, even across a concurrent rebuild.
        let snapshot = private_workspace()?;
        let executable = snapshot
            .path()
            .join(path.file_name().ok_or("renderer has no file name")?);
        fs::copy(&path, &executable)?;
        let renderer = Self {
            path,
            executable,
            _snapshot: snapshot,
            config,
            duration: options.duration,
            stop,
        };
        Ok((renderer, toml::to_string_pretty(&effective)?))
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    /// Render once. `None` means that the trial stopped first and the render was killed.
    fn run(
        &self,
        score: &Path,
        seed: u64,
        wav: &Path,
        report: Option<&Path>,
        log: &Path,
    ) -> Result<Option<ExitStatus>> {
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
            .stdin(Stdio::null())
            .stdout(log_file.try_clone()?)
            .stderr(log_file);
        // A terminal sends Ctrl-C to its whole foreground group. The renderer would
        // take it as a request to end early and leave a shortened, valid file.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut command, 0);
        if let Some(path) = report {
            command.arg("--report").arg(path);
        }
        if let Some(sec) = self.duration {
            command.arg("--duration").arg(sec.to_string());
        }
        let failed = |err: std::io::Error| {
            format!(
                "execute renderer {} for {}: {err}",
                self.path.display(),
                score.display()
            )
        };
        let mut child = command.spawn().map_err(failed)?;
        loop {
            if self.stopped() {
                let _ = child.kill();
                child.wait().map_err(failed)?;
                return Ok(None);
            }
            if let Some(status) = child.try_wait().map_err(failed)? {
                return Ok(Some(status));
            }
            thread::sleep(Duration::from_millis(20));
        }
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
    let variants: Vec<_> = inputs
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

    let runs: Vec<_> = variants
        .iter()
        .flat_map(|variant| {
            seeds.iter().map(|&seed| {
                let prefix = format!("{}_s{seed}", variant.name);
                Run {
                    variant: variant.name.clone(),
                    requested_seed: seed,
                    effective_seed: None,
                    status: Status::Pending,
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
                }
            })
        })
        .collect();
    // The manifest records every run as it finishes, and the summary comes last.
    let resuming = directory.join("manifest.json").try_exists()?
        && !directory.join("summary.md").try_exists()?;
    if !resuming {
        refuse_existing_outputs(&directory, &runs)?;
    }

    let (renderer, config) = Renderer::new(options, directory.join("effective-config.toml"))?;
    fs::create_dir_all(&directory)?;
    let lock_path = directory.join(".lock");
    let lock = File::create(&lock_path)?;
    lock.try_lock()
        .map_err(|err| format!("another trial is writing to {}: {err}", directory.display()))?;
    let mut manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        timestamp: timestamp(),
        renderer: Provenance {
            path: renderer.path.clone(),
            sha256: sha256(&renderer.executable)?,
        },
        effective_config: Provenance {
            path: "effective-config.toml".into(),
            sha256: hex_digest(&Sha256::digest(&config)),
        },
        duration_limit_sec: renderer.duration,
        variants,
        runs,
    };
    let mut analyses = Vec::new();
    if resuming {
        manifest = unfinished_manifest(&directory, manifest)?;
        for run in &manifest.runs {
            analyses.push(match run.status {
                Status::Ok => Some(finished_run(&directory, run)?),
                Status::Pending | Status::Failed => None,
            });
        }
    } else {
        File::create_new(&renderer.config)
            .map_err(|err| format!("create {}: {err}", renderer.config.display()))?
            .write_all(config.as_bytes())?;
        // All seeds consume the same bytes even if the composer edits the original mid-trial.
        fs::create_dir(directory.join("scores"))?;
        for variant in &mut manifest.variants {
            variant.script.sha256 = snapshot_score(
                &variant.script.path,
                &directory.join(&variant.snapshot_path),
            )?;
        }
        analyses.resize_with(manifest.runs.len(), || None);
        write_manifest(&directory, &manifest)?;
    }

    let total = manifest.runs.len();
    let pending: Vec<_> = (0..total)
        .filter(|&index| manifest.runs[index].status == Status::Pending)
        .collect();
    let finished = total - pending.len();
    if resuming {
        eprintln!("resuming: {finished} of {total} runs are already finished");
    }
    let jobs = jobs
        .unwrap_or_else(|| thread::available_parallelism().map_or(1, |n| n.get().min(4)))
        .min(pending.len());
    let queue = Mutex::new(pending.into_iter());
    let results = Mutex::new((manifest, analyses, finished));
    let work = || -> Result<()> {
        while !renderer.stopped()
            && let Some(index) = queue.lock().expect("trial queue").next()
        {
            let (run, script) = {
                let (manifest, ..) = &*results.lock().expect("trial results");
                let run = manifest.runs[index].clone();
                let script = directory
                    .join("scores")
                    .join(format!("{}.rhai", run.variant));
                (run, script)
            };
            let started = Instant::now();
            let Some((run, analysis)) = trial_run(&renderer, &directory, &script, run)? else {
                break;
            };
            let (manifest, analyses, finished) = &mut *results.lock().expect("trial results");
            *finished += 1;
            eprintln!(
                "[{finished}/{total}] {} seed {}: {}",
                run.variant,
                run.requested_seed,
                match (&run.wav_metrics, &run.error) {
                    (_, Some(error)) => format!("failed: {error}"),
                    (Some(wav), None) => format!(
                        "{:.1} s of audio in {:.1} s",
                        wav.duration_sec,
                        started.elapsed().as_secs_f64()
                    ),
                    (None, None) => "finished".into(),
                }
            );
            manifest.runs[index] = run;
            analyses[index] = analysis;
            write_manifest(&directory, manifest)?;
        }
        Ok(())
    };
    let interrupted = thread::scope(|scope| -> Result<bool> {
        let workers = (0..jobs)
            .map(|_| {
                thread::Builder::new().spawn_scoped(scope, || {
                    // One failure to record a run ends the others too.
                    work().inspect_err(|_| renderer.stop.store(true, Ordering::SeqCst))
                })
            })
            .collect::<std::io::Result<Vec<_>>>()?;
        for worker in workers {
            worker.join().map_err(|_| "trial worker panicked")??;
        }
        Ok(renderer.stopped())
    })?;
    let (manifest, analyses, finished) = results.into_inner().expect("trial results");
    if interrupted && finished < total {
        return Err(format!(
            "interrupted; {finished} of {total} runs are finished. Repeat the command to render the rest"
        )
        .into());
    }
    summary::write(&directory, &manifest, analyses)?;
    drop(lock);
    fs::remove_file(lock_path)?;
    Ok(())
}

fn refuse_existing_outputs(directory: &Path, runs: &[Run]) -> Result<()> {
    let outputs = [
        "scores",
        "manifest.json",
        "summary.json",
        "summary.md",
        "effective-config.toml",
    ];
    for path in outputs.iter().map(Path::new).chain(
        runs.iter()
            .flat_map(|run| [&*run.wav_path, &*run.report_path, &*run.log_path]),
    ) {
        let path = directory.join(path);
        match fs::symlink_metadata(&path) {
            Ok(_) => return Err(format!("trial output already exists: {}", path.display()).into()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(format!("inspect {}: {err}", path.display()).into()),
        }
    }
    Ok(())
}

/// Read the manifest of an interrupted trial and check that `planned` asks for the
/// same renders, so that one trial never mixes two scores, renderers or settings.
fn unfinished_manifest(directory: &Path, planned: Manifest) -> Result<Manifest> {
    let saved: Manifest = read_json(&directory.join("manifest.json"))?;
    check_version(saved.schema_version, "manifest")?;
    let differs = |what: &str| -> Result<Manifest> {
        Err(format!(
            "{what} changed since the interrupted trial in {}; restore it or use another --out",
            directory.display()
        )
        .into())
    };
    let requests = |manifest: &Manifest| -> Vec<_> {
        manifest
            .runs
            .iter()
            .map(|run| (run.variant.clone(), run.requested_seed))
            .collect()
    };
    if requests(&saved) != requests(&planned) {
        return differs("the list of variants or seeds");
    }
    if saved.duration_limit_sec != planned.duration_limit_sec {
        return differs("--duration");
    }
    if saved.renderer.sha256 != planned.renderer.sha256 {
        return differs("the renderer");
    }
    if saved.effective_config.sha256 != planned.effective_config.sha256 {
        return differs("the configuration");
    }
    for (saved, planned) in saved.variants.iter().zip(&planned.variants) {
        let snapshot = directory.join(&saved.snapshot_path);
        if saved.script.sha256 != sha256(&planned.script.path)? {
            return Err(format!(
                "{} changed since the interrupted trial; use another --out, or finish this one with {}={}",
                planned.script.path.display(),
                saved.name,
                snapshot.display()
            )
            .into());
        }
        if saved.script.sha256 != sha256(&snapshot)? {
            return differs(&snapshot.display().to_string());
        }
    }
    if saved.effective_config.sha256 != sha256(&directory.join(&saved.effective_config.path))? {
        return differs("effective-config.toml");
    }
    for run in &saved.runs {
        if run.status == Status::Pending {
            remove_outputs(directory, run)?;
        }
    }
    remove_if_present(&directory.join("summary.json"))?;
    Ok(saved)
}

fn remove_if_present(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Err(err) if err.kind() != std::io::ErrorKind::NotFound => {
            Err(format!("remove {}: {err}", path.display()).into())
        }
        _ => Ok(()),
    }
}

/// Drop what a killed render left behind.
fn remove_outputs(directory: &Path, run: &Run) -> Result<()> {
    for path in [&run.wav_path, &run.report_path, &run.log_path] {
        remove_if_present(&directory.join(path))?;
    }
    Ok(())
}

/// Replace the manifest in one step, so that readers never see half of it.
fn write_manifest(directory: &Path, manifest: &Manifest) -> Result<()> {
    let path = directory.join("manifest.json");
    let next = directory.join(".manifest.json");
    remove_if_present(&next)?;
    write_json(&next, manifest)?;
    fs::rename(&next, &path).map_err(|err| format!("write {}: {err}", path.display()).into())
}

/// Read a recorded run again for the summary.
fn finished_run(directory: &Path, run: &Run) -> Result<Analysis> {
    for (path, recorded) in [
        (&run.wav_path, &run.wav_sha256),
        (&run.report_path, &run.report_sha256),
    ] {
        let path = directory.join(path);
        if Some(sha256(&path)?) != *recorded {
            return Err(format!("{} changed since it was rendered", path.display()).into());
        }
    }
    analyze(directory, run)
}

fn analyze(directory: &Path, run: &Run) -> Result<Analysis> {
    let log = log_metrics(&directory.join(&run.log_path))?;
    let wav = wav_metrics(&directory.join(&run.wav_path))?;
    let report = telemetry::analyze(&directory.join(&run.report_path), wav.duration_sec)?;
    Ok(Analysis { wav, log, report })
}

/// Render and analyze one run. `None` means that the trial stopped first.
fn trial_run(
    renderer: &Renderer,
    directory: &Path,
    script: &Path,
    mut run: Run,
) -> Result<Option<(Run, Option<Analysis>)>> {
    let wav_path = directory.join(&run.wav_path);
    let report_path = directory.join(&run.report_path);
    let status = renderer.run(
        script,
        run.requested_seed,
        &wav_path,
        Some(&report_path),
        &directory.join(&run.log_path),
    );
    if let Ok(None) = status {
        remove_outputs(directory, &run)?;
        return Ok(None);
    }
    let result = (|| -> Result<_> {
        let status = status?.expect("stopped runs return above");
        run.exit_code = status.code();
        if !status.success() {
            return Err(format!("renderer {status}; see {}", run.log_path.display()).into());
        }
        let analysis = analyze(directory, &run)?;
        run.wav_sha256 = Some(sha256(&wav_path)?);
        run.report_sha256 = Some(sha256(&report_path)?);
        Ok(analysis)
    })();
    Ok(Some(match result {
        Ok(analysis) => {
            run.status = Status::Ok;
            run.log_metrics = Some(analysis.log);
            run.wav_metrics = Some(analysis.wav);
            run.effective_seed = Some(analysis.report.effective_seed);
            (run, Some(analysis))
        }
        Err(err) => {
            run.status = Status::Failed;
            run.effective_seed = telemetry::read_seed(&report_path).ok();
            run.partial_output = wav_path.exists() || report_path.exists();
            run.error = Some(err.to_string());
            (run, None)
        }
    }))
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
    let (renderer, config) = Renderer::new(options, temp.path().join("effective-config.toml"))?;
    fs::write(&renderer.config, config)?;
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
            let status = renderer
                .run(score, seed, wav, Some(&report), &log)?
                .ok_or("interrupted")?;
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
