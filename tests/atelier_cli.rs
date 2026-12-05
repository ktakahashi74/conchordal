#![cfg(feature = "native")]

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

const RENDERER: &str = env!("CARGO_BIN_EXE_conchordal-render");
const VOICE: &str = r#"
    place(sine().amp(0.12).sustain().anchor().adsr(0.01, 0.02, 0.8, 0.03), at(220.0));
    wait(0.12);
"#;

struct Workspace(PathBuf);

impl Workspace {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "conchordal-atelier-test-{}-{:016x}",
            std::process::id(),
            rand::random::<u64>()
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn write(&self, name: &str, content: &str) {
        fs::write(self.0.join(name), content).unwrap();
    }

    fn read(&self, name: &str) -> String {
        fs::read_to_string(self.0.join(name)).unwrap()
    }

    fn json(&self, name: &str) -> Value {
        serde_json::from_str(&self.read(name)).unwrap()
    }

    fn cli(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_conchordal-atelier"))
            .current_dir(&self.0)
            .env_remove("CONCHORDAL_RENDER_BIN")
            .env("RUST_LOG", "warn")
            .args(args)
            .output()
            .unwrap()
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn ok(output: Output) -> String {
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        output.status.success(),
        "{}\nstdout: {stdout}\nstderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    stdout
}

fn hash(path: impl AsRef<Path>) -> String {
    Sha256::digest(fs::read(path).unwrap())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[test]
fn identity_checks_all_seeds_and_reports_the_first_i16_difference() {
    let ws = Workspace::new();
    ws.write("a.rhai", VOICE);
    ws.write("copy.rhai", &format!("// Equivalent score\n{VOICE}"));
    ws.write("different.rhai", &VOICE.replace("220.0", "330.0"));
    let output = ok(ws.cli(&[
        "identity",
        "--seeds",
        "2,1..2",
        "--renderer",
        RENDERER,
        "a.rhai",
        "copy.rhai",
    ]));
    let lines: Vec<_> = output.lines().collect();
    assert_eq!(lines.len(), 2);
    assert!(
        lines[0].starts_with("IDENTICAL seed 2: 2 channels, 48000 Hz, PCM i16"),
        "{}",
        lines[0]
    );
    assert!(
        lines[1].starts_with("IDENTICAL seed 1: 2 channels, 48000 Hz, PCM i16"),
        "{}",
        lines[1]
    );
    assert_eq!(lines[0].split_whitespace().last().unwrap().len(), 64);
    let mismatch = ws.cli(&[
        "identity",
        "--renderer",
        RENDERER,
        "a.rhai",
        "different.rhai",
    ]);
    assert_eq!(mismatch.status.code(), Some(1));
    let stdout = String::from_utf8(mismatch.stdout).unwrap();
    assert!(
        stdout.contains("MISMATCH seed 1: first differing frame "),
        "{stdout}"
    );
    let (_, location) = stdout.split_once("first differing frame ").unwrap();
    let (frame, time) = location.split_once(" at ").unwrap();
    let (time, samples) = time.split_once(" sec, channel 0 (zero-based), A=").unwrap();
    let (a, remaining) = samples.split_once(", B=").unwrap();
    let b = remaining.split_once(';').unwrap().0;
    let frame: u32 = frame.parse().unwrap();
    assert!((time.parse::<f64>().unwrap() - f64::from(frame) / 48_000.0).abs() < 1e-9);
    assert_ne!(a.parse::<i16>().unwrap(), b.parse::<i16>().unwrap());
    assert!(stdout.contains("max absolute difference "), "{stdout}");
    assert!(!ws.0.join("config.toml").exists());
}

#[test]
fn trial_audition_reveal_diff_and_decide_use_real_renderer_artifacts() {
    let ws = Workspace::new();
    let voice = r#"
        seed(42);
        place(sine().amp(0.15).sustain().anchor().adsr(0.01, 0.02, 0.8, 0.03), at(220.0));
        section("entry", || { wait(0.06); });
        section("entry", || { wait(0.06); });
    "#;
    let flora = r#"
        place(flora().amp(0.05).fade(0.02), consonance(110.0, 880.0));
        wait(0.03);
        section("entry", || { wait(0.06); });
        section("entry", || { wait(0.06); });
    "#;
    ws.write("voice.rhai", voice);
    ws.write("flora.rhai", flora);
    let trial = "voice-private-flora-private-trial";
    ok(ws.cli(&[
        "trial",
        "--out",
        trial,
        "--seeds",
        "1..=2",
        "--jobs",
        "2",
        "--renderer",
        RENDERER,
        "voice-private=voice.rhai",
        "flora-private=flora.rhai",
    ]));
    assert!(!ws.0.join("config.toml").exists());

    let manifest = ws.json(&format!("{trial}/manifest.json"));
    assert_eq!(manifest["schema_version"], 1);
    assert_eq!(manifest["renderer"]["sha256"], hash(RENDERER));
    assert_eq!(
        manifest["effective_config"]["sha256"],
        hash(ws.0.join(trial).join("effective-config.toml"))
    );
    assert_eq!(
        manifest["variants"][0]["script"]["sha256"],
        hash(ws.0.join("voice.rhai"))
    );
    let runs = manifest["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 4);
    for (index, run) in runs.iter().enumerate() {
        let requested = (index % 2 + 1) as u64;
        assert_eq!(run["requested_seed"], requested);
        assert_eq!(
            run["effective_seed"],
            if index < 2 { 42 } else { requested }
        );
        assert_eq!(run["status"], "ok", "{run}");
        assert_eq!(run["exit_code"], 0);
        let wav = ws.0.join(trial).join(run["wav_path"].as_str().unwrap());
        let mut reader = hound::WavReader::open(wav).unwrap();
        assert_eq!(run["wav_metrics"]["sample_rate"], reader.spec().sample_rate);
        assert_eq!(run["wav_metrics"]["channels"], reader.spec().channels);
        let peak = reader
            .samples::<i16>()
            .map(|s| s.unwrap().unsigned_abs())
            .max()
            .unwrap();
        assert_eq!(
            run["wav_metrics"]["wav_max_peak_linear"],
            f64::from(peak) / 32768.0
        );
    }
    let summary = ws.json(&format!("{trial}/summary.json"));
    assert_eq!(summary["variants"][0]["ok_runs"], 2);
    assert_eq!(summary["variants"][0]["unique_effective_seeds"], 1);
    assert_eq!(
        summary["variants"][0]["population_stats"]["total_spawns"]["median"],
        1.0
    );
    assert_eq!(summary["variants"][1]["unique_effective_seeds"], 2);
    assert!(summary["variants"][1]["population_stats"].is_null());
    assert!(summary["variants"][0]["sections"][0]["mean_consonance_score"]["median"].is_number());
    assert!(summary["variants"][0]["sections"][0]["mean_beat_confidence"]["median"].is_number());
    assert!(summary["variants"][1]["sections"][0]["mean_consonance_score"].is_null());
    assert!(!summary["variants"][1]["sections"][0]["mean_flora_biomass_mass"].is_null());
    let text = ws.read(&format!("{trial}/summary.md"));
    assert!(text.contains("duplicate effective seed 42"));
    assert!(text.contains("wall-clock-throttled"));
    assert!(text.contains("death.lifetime_sec"));
    assert!(
        summary["warnings"][0]
            .as_str()
            .unwrap()
            .contains("duplicate effective seed 42")
    );

    let args = [
        "audition",
        trial,
        "--seeds",
        "1",
        "--blind",
        "--blind-seed",
        "123",
        "--dry-run",
        "--section",
        "entry",
        "--occurrence",
        "2",
        "--len",
        "0.04",
    ];
    let dry_run = ok(ws.cli(&args));
    assert!(
        !dry_run.contains("voice-private") && !dry_run.contains("flora-private"),
        "{dry_run}"
    );
    assert!(
        dry_run.contains("2 matching markers; using occurrence 2"),
        "{dry_run}"
    );
    let argv: Vec<String> = serde_json::from_str(
        dry_run
            .lines()
            .find_map(|line| line.strip_prefix("mpv argv: "))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(&argv[..2], &["mpv", "--no-video"]);
    assert!(argv.iter().any(|arg| arg == "--start=0.06"));
    assert!(argv.iter().any(|arg| arg == "--start=0.09"));
    assert_eq!(argv.iter().filter(|&arg| arg == "--length=0.04").count(), 2);
    assert_eq!(argv.iter().filter(|&arg| arg == "--{").count(), 2);
    assert_eq!(argv.iter().filter(|&arg| arg == "--}").count(), 2);

    let latest = || {
        ws.json(&format!("{trial}/latest-audition.json"))["audition_id"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    let first = latest();
    let first_dir = format!("{trial}/auditions/{first}");
    let first_key = ws.read(&format!("{first_dir}/blind-key.json"));
    let playlist = ws.read(&format!("{first_dir}/playlist.json"));
    assert!(!playlist.contains("voice-private") && !playlist.contains("flora-private"));
    assert!(ws.0.join(&first_dir).join("A_01.wav").is_file());
    assert!(ws.0.join(&first_dir).join("B_01.wav").is_file());
    let key: Value = serde_json::from_str(&first_key).unwrap();
    assert_eq!(
        key["manifest_sha256"],
        hash(ws.0.join(trial).join("manifest.json"))
    );
    for entry in key["entries"].as_array().unwrap() {
        let expected = if entry["variant"] == "voice-private" {
            0.06
        } else {
            0.09
        };
        assert!((entry["start_sec"].as_f64().unwrap() - expected).abs() < 1e-10);
        assert_eq!(entry["length_sec"], 0.04);
        assert_eq!(entry["requested_seed"], 1);
    }
    ok(ws.cli(&args));
    let second = latest();
    assert_ne!(first, second);
    assert_eq!(first_key, ws.read(&format!("{first_dir}/blind-key.json")));
    let second_key = ws.json(&format!("{trial}/auditions/{second}/blind-key.json"));
    assert_eq!(second_key["entries"], key["entries"]);

    let missing = ws.cli(&[
        "audition",
        trial,
        "--blind",
        "--section",
        "unknown",
        "--dry-run",
    ]);
    assert_eq!(missing.status.code(), Some(1));
    let missing = String::from_utf8(missing.stderr).unwrap();
    assert!(
        missing.contains("A_01")
            && missing.contains("available markers")
            && missing.contains("entry")
    );
    assert!(!missing.contains("voice-private") && !missing.contains("flora-private"));
    assert_eq!(latest(), second);
    let reveal = ok(ws.cli(&["reveal", trial, "--audition", &first]));
    assert!(
        reveal.contains(&first)
            && reveal.contains("voice-private")
            && reveal.contains("flora-private")
    );
    assert!(ok(ws.cli(&["reveal", trial])).contains(&second));
    let comparison = ok(ws.cli(&["diff", trial, "voice-private", "flora-private"]));
    assert!(comparison.contains("Δ B − A") && comparison.contains("wav_max_peak_dbfs"));
    assert!(
        comparison.contains("total_spawns")
            && comparison.contains("Section \"entry\", occurrence 2")
    );

    ok(ws.cli(&[
        "decide",
        trial,
        "--pick",
        "A",
        "--audition",
        &first,
        "--note",
        "Keep the opening.",
    ]));
    ok(ws.cli(&[
        "decide",
        trial,
        "--pick",
        "voice-private",
        "--note",
        "Direct selection.",
    ]));
    let decisions = ws.read(&format!("{trial}/decisions.jsonl"));
    let decisions: Vec<Value> = decisions
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(decisions.len(), 2);
    assert_eq!(decisions[0]["audition_id"], first);
    assert_eq!(decisions[0]["picked_label"], "A");
    assert_eq!(decisions[0]["variant"], key["entries"][0]["variant"]);
    let chosen = manifest["variants"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == decisions[0]["variant"])
        .unwrap();
    assert_eq!(decisions[0]["script_sha256"], chosen["script"]["sha256"]);
    assert_eq!(
        decisions[0]["config_sha256"],
        manifest["effective_config"]["sha256"]
    );
    assert_eq!(
        decisions[0]["renderer_sha256"],
        manifest["renderer"]["sha256"]
    );
    assert_eq!(decisions[0]["note"], "Keep the opening.");
    assert_eq!(decisions[1]["variant"], "voice-private");
    assert!(decisions[1]["audition_id"].is_null());
}

#[test]
fn trial_keeps_failed_runs_out_of_statistics() {
    let ws = Workspace::new();
    ws.write("ok.rhai", VOICE);
    ws.write("bad.rhai", "this is not a valid Rhai score!");
    ok(ws.cli(&[
        "trial",
        "--out",
        "out",
        "--seeds",
        "7,7..=7,2",
        "--jobs",
        "1",
        "--renderer",
        RENDERER,
        "good=ok.rhai",
        "broken=bad.rhai",
    ]));
    let manifest = ws.json("out/manifest.json");
    let runs = manifest["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 4);
    for failed in &runs[2..] {
        assert_eq!(failed["status"], "failed");
        assert_eq!(failed["exit_code"], 1);
        assert!(failed["effective_seed"].is_null());
        assert_eq!(failed["partial_output"], false);
        assert!(
            ws.0.join("out")
                .join(failed["log_path"].as_str().unwrap())
                .is_file()
        );
    }
    let summary = ws.json("out/summary.json");
    assert_eq!(summary["variants"][0]["unique_effective_seeds"], 2);
    assert_eq!(summary["variants"][1]["failed_runs"], 2);
    assert_eq!(summary["variants"][1]["unique_effective_seeds"], 0);
    assert!(summary["variants"][1]["wav_max_peak_linear"].is_null());
    assert!(ws.read("out/summary.md").contains("2 of 4 runs failed"));
    let audition = ok(ws.cli(&["audition", "out", "--dry-run", "--from", "0.01"]));
    assert!(!audition.contains("broken"));
    assert!(audition.contains("--start=0.01"));
}

#[cfg(unix)]
#[test]
fn renderer_precedence_config_validation_and_partial_output() {
    use std::os::unix::fs::PermissionsExt;

    let ws = Workspace::new();
    ws.write("score.rhai", VOICE);
    ws.write("config.toml", "invalid config");
    ws.write("configured.toml", "[audio]\nsample_rate = 24000\n");
    let output = ws.cli(&["identity", "score.rhai", "score.rhai"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("invalid config"));
    let non_executable = ws.0.join("renderer");
    fs::write(&non_executable, "not an executable").unwrap();
    let output = ws.cli(&[
        "trial",
        "--out",
        "unstarted",
        "--seeds",
        "1",
        "--renderer",
        "renderer",
        "valid=score.rhai",
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("not executable"));
    assert!(!ws.0.join("unstarted").exists());

    ws.write("renderer", "#!/bin/sh\n\"$REAL_RENDERER\" \"$@\" || exit $?\nprintf '%s\\n' 'simulated failure after recording' >&2\nexit 19\n");
    fs::set_permissions(&non_executable, fs::Permissions::from_mode(0o700)).unwrap();
    let run = |out: &str, more: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_conchordal-atelier"))
            .current_dir(&ws.0)
            .env("REAL_RENDERER", RENDERER)
            .env("CONCHORDAL_RENDER_BIN", &non_executable)
            .env("RUST_LOG", "warn")
            .args([
                "trial",
                "--out",
                out,
                "--seeds",
                "3",
                "--config",
                "configured.toml",
                "valid=score.rhai",
            ])
            .args(more)
            .output()
            .unwrap()
    };
    ok(run("partial", &[]));
    let manifest = ws.json("partial/manifest.json");
    let partial = &manifest["runs"][0];
    assert_eq!(partial["exit_code"], 19);
    assert_eq!(partial["status"], "failed");
    assert_eq!(partial["effective_seed"], 3);
    assert_eq!(partial["partial_output"], true);
    assert!(
        ws.read("partial/valid_s3.log")
            .contains("simulated failure after recording")
    );
    assert!(ws.json("partial/summary.json")["variants"][0]["duration_sec"].is_null());

    ok(run("explicit", &["--renderer", RENDERER]));
    let manifest = ws.json("explicit/manifest.json");
    assert_eq!(manifest["runs"][0]["status"], "ok");
    assert_eq!(manifest["runs"][0]["wav_metrics"]["sample_rate"], 24000);
    assert_eq!(ws.read("config.toml"), "invalid config");
}

#[cfg(unix)]
#[test]
fn identity_distinguishes_wav_headers_frame_counts_and_stereo_channels() {
    use std::os::unix::fs::PermissionsExt;

    let ws = Workspace::new();
    ws.write("renderer", "#!/bin/sh\ncp \"$1.wav\" \"$3\"\n");
    let renderer = ws.0.join("renderer");
    fs::set_permissions(&renderer, fs::Permissions::from_mode(0o700)).unwrap();

    for (name, rate, values) in [
        ("a", 48_000, &[0, 0, 0, -10, 100, -1][..]),
        ("b", 48_000, &[0, 0, 0, 10, i16::MIN, -1][..]),
        ("short", 48_000, &[0, 0, 0, -10][..]),
        ("other-rate", 24_000, &[0, 0, 0, -10, 100, -1][..]),
    ] {
        ws.write(&format!("{name}.rhai"), VOICE);
        let mut wav = hound::WavWriter::create(
            ws.0.join(format!("{name}.rhai.wav")),
            hound::WavSpec {
                channels: 2,
                sample_rate: rate,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )
        .unwrap();
        for &sample in values {
            wav.write_sample(sample).unwrap();
        }
        wav.finalize().unwrap();
    }

    let mismatch = |other| {
        let output = ws.cli(&["identity", "--renderer", "renderer", "a.rhai", other]);
        assert_eq!(output.status.code(), Some(1));
        String::from_utf8(output.stdout).unwrap()
    };
    let samples = mismatch("b.rhai");
    assert!(
        samples.contains(
            "first differing frame 1 at 0.000020833 sec, channel 1 (zero-based), A=-10, B=10"
        ),
        "{samples}"
    );
    assert!(
        samples.contains("max absolute difference 32868"),
        "{samples}"
    );
    let frames = mismatch("short.rhai");
    assert!(
        frames.contains(
            "first differing frame 2 at 0.000041667 sec, channel 0 (zero-based), A=100, B=EOF"
        ),
        "{frames}"
    );
    assert!(frames.contains("frames A=3, B=2"), "{frames}");
    let format = mismatch("other-rate.rhai");
    assert!(
        format.contains("WAV format")
            && format.contains("sample_rate: 48000")
            && format.contains("sample_rate: 24000"),
        "{format}"
    );
}
