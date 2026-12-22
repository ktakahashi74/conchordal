use clap::{Args, Parser, Subcommand};
use conchordal::cli::parse_duration;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    error::Error,
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    time::{SystemTime, UNIX_EPOCH},
};

#[path = "atelier/audition.rs"]
mod audition;
#[path = "atelier/render.rs"]
mod render;
#[path = "atelier/summary.rs"]
mod summary;
#[path = "atelier/telemetry.rs"]
mod telemetry;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
const SCHEMA_VERSION: u32 = 2;

#[derive(Parser)]
#[command(
    name = "conchordal-atelier",
    about = "Offline composition trials and auditions"
)]
struct Cli {
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Render and summarize variants across requested seeds. Repeat the command to finish an interrupted trial.
    Trial {
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        seeds: String,
        #[arg(long, value_parser = parse_positive)]
        jobs: Option<usize>,
        #[command(flatten)]
        render: RenderOptions,
        #[arg(required = true, value_name = "NAME=PATH")]
        variants: Vec<String>,
    },
    /// Audition the successful runs in a trial.
    Audition(audition::Options),
    /// Reveal the labels in a recorded blind audition.
    Reveal {
        dir: PathBuf,
        #[arg(long)]
        audition: Option<String>,
    },
    /// Compare variant summaries and show B minus A.
    Diff {
        dir: PathBuf,
        variant_a: String,
        variant_b: String,
    },
    /// Compare WAV format, frame count and every interleaved i16 PCM sample.
    Identity {
        #[arg(long, default_value = "1")]
        seeds: String,
        #[command(flatten)]
        render: RenderOptions,
        score_a: PathBuf,
        score_b: PathBuf,
    },
    /// Append a choice with the provenance of the trial.
    Decide {
        dir: PathBuf,
        /// Select a variant by its real name, independent of blind auditions.
        #[arg(long, conflicts_with_all = ["pick", "audition"], required_unless_present = "pick")]
        variant: Option<String>,
        /// Select a blind label in the specified audition.
        #[arg(long, requires = "audition")]
        pick: Option<String>,
        #[arg(long, requires = "pick")]
        audition: Option<String>,
        #[arg(long)]
        note: String,
    },
}

#[derive(Args)]
struct RenderOptions {
    #[arg(long, value_name = "SEC", value_parser = parse_duration)]
    duration: Option<f64>,
    #[arg(long, value_name = "TOML")]
    config: Option<PathBuf>,
    #[arg(long, value_name = "PATH")]
    renderer: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
struct Provenance {
    path: PathBuf,
    sha256: String,
}

#[derive(Serialize, Deserialize)]
struct Variant {
    name: String,
    script: Provenance,
    snapshot_path: PathBuf,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Status {
    /// Not rendered yet; an interrupted trial resumes with these runs.
    Pending,
    Ok,
    Failed,
}

#[derive(Clone, Serialize, Deserialize)]
struct Run {
    variant: String,
    requested_seed: u64,
    effective_seed: Option<u64>,
    status: Status,
    exit_code: Option<i32>,
    partial_output: bool,
    error: Option<String>,
    wav_path: PathBuf,
    wav_sha256: Option<String>,
    report_path: PathBuf,
    report_sha256: Option<String>,
    log_path: PathBuf,
    wav_metrics: Option<render::WavMetrics>,
    log_metrics: Option<render::LogMetrics>,
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    schema_version: u32,
    timestamp: u64,
    renderer: Provenance,
    effective_config: Provenance,
    duration_limit_sec: Option<f64>,
    variants: Vec<Variant>,
    runs: Vec<Run>,
}

fn main() -> ExitCode {
    match execute(Cli::parse().command) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(err) => {
            eprintln!("conchordal-atelier: {err}");
            ExitCode::FAILURE
        }
    }
}

fn execute(action: Action) -> Result<bool> {
    match action {
        Action::Trial {
            out,
            seeds,
            jobs,
            render,
            variants,
        } => render::trial(&out, &parse_seeds(&seeds)?, jobs, render, &variants)?,
        Action::Audition(options) => audition::play(options)?,
        Action::Reveal { dir, audition } => audition::reveal(&dir, audition.as_deref())?,
        Action::Diff {
            dir,
            variant_a,
            variant_b,
        } => summary::diff(&dir, &variant_a, &variant_b)?,
        Action::Identity {
            seeds,
            render,
            score_a,
            score_b,
        } => return render::identity(&parse_seeds(&seeds)?, render, [&score_a, &score_b]),
        Action::Decide {
            dir,
            variant,
            pick,
            audition,
            note,
        } => audition::decide(
            &dir,
            &variant.or(pick).expect("clap requires a selection"),
            audition.as_deref(),
            &note,
        )?,
    }
    Ok(true)
}

fn parse_positive(input: &str) -> std::result::Result<usize, String> {
    input
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| "expected a positive integer".into())
}

fn parse_seeds(spec: &str) -> Result<Vec<u64>> {
    let parse = |seed: &str| {
        seed.trim()
            .parse::<u64>()
            .map_err(|_| format!("invalid seed {seed:?}; expected an unsigned integer"))
    };
    let mut seeds = Vec::new();
    let mut seen = HashSet::new();
    for item in spec.split(',') {
        let (first, last) = match item.split_once("..=").or_else(|| item.split_once("..")) {
            Some((first, last)) => (parse(first)?, parse(last)?),
            None => {
                let seed = parse(item)?;
                (seed, seed)
            }
        };
        if first > last {
            return Err(format!("descending seed range {item:?}").into());
        }
        let count = usize::try_from(u128::from(last) - u128::from(first) + 1)?;
        seeds.try_reserve(count)?;
        for seed in first..=last {
            if seen.insert(seed) {
                seeds.push(seed);
            }
        }
    }
    Ok(seeds)
}

fn safe_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
}

fn timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn sha256(path: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    let mut file = File::open(path).map_err(|err| format!("open {}: {err}", path.display()))?;
    let mut buffer = [0; 32 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hex_digest(&hasher.finalize()))
}

fn hex_digest(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(2 * bytes.len());
    for byte in bytes {
        write!(hex, "{byte:02x}").expect("format hash");
    }
    hex
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let file = File::open(path).map_err(|err| format!("open {}: {err}", path.display()))?;
    Ok(serde_json::from_reader(io::BufReader::new(file))
        .map_err(|err| format!("read {}: {err}", path.display()))?)
}

fn write_json(path: &Path, data: &impl Serialize) -> Result<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|err| format!("create {}: {err}", path.display()))?;
    serde_json::to_writer_pretty(&mut file, data)?;
    file.write_all(b"\n")?;
    Ok(())
}

fn check_version(version: u32, artifact: &str) -> Result<()> {
    if version != SCHEMA_VERSION {
        return Err(format!("unsupported {artifact} schema version {version}").into());
    }
    Ok(())
}
