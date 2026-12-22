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
    assert_eq!(manifest["schema_version"], 2);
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
    assert!(
        comparison.contains("Common effective seeds: 0")
            && comparison.contains("Unpaired descriptive")
    );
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
        "--variant",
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
fn an_interrupted_trial_keeps_its_finished_runs_and_resumes() {
    use std::os::unix::fs::PermissionsExt;
    let ws = Workspace::new();
    ws.write("a.rhai", VOICE);
    fs::create_dir(ws.0.join("tmp")).unwrap();
    ws.write(
        "renderer",
        &format!(
            "#!/bin/sh\ncase \"$*\" in *'--seed 2 '*) [ -e go ] || {{ echo partial > out/a_s2.wav; exec sleep 60; }};; esac\nexec '{RENDERER}' \"$@\"\n"
        ),
    );
    fs::set_permissions(ws.0.join("renderer"), fs::Permissions::from_mode(0o700)).unwrap();
    let args = [
        "trial",
        "--out",
        "out",
        "--seeds",
        "1..3",
        "--jobs",
        "1",
        "--renderer",
        "renderer",
        "a=a.rhai",
    ];
    let started = std::time::Instant::now();
    let trial = Command::new(env!("CARGO_BIN_EXE_conchordal-atelier"))
        .current_dir(&ws.0)
        .env("TMPDIR", ws.0.join("tmp"))
        .args(args)
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    while !ws.0.join("out/a_s2.wav").exists() {
        assert!(started.elapsed().as_secs() < 30);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let busy = ws.cli(&args);
    assert!(String::from_utf8_lossy(&busy.stderr).contains("another trial is writing to"));
    assert!(
        Command::new("kill")
            .args(["-INT", &trial.id().to_string()])
            .status()
            .unwrap()
            .success()
    );
    let output = trial.wait_with_output().unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("[1/3] a seed 1: "), "{stderr}");
    assert!(
        stderr.contains("interrupted; 1 of 3 runs are finished"),
        "{stderr}"
    );
    assert_eq!(fs::read_dir(ws.0.join("tmp")).unwrap().count(), 0);
    let statuses = || {
        ws.json("out/manifest.json")["runs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|run| run["status"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(statuses(), ["ok", "pending", "pending"]);
    assert!(!ws.0.join("out/a_s2.wav").exists());
    // The finished runs can be heard before the rest is rendered.
    assert!(ok(ws.cli(&["audition", "out", "--dry-run"])).contains("a_s1.wav"));

    let first = fs::metadata(ws.0.join("out/a_s1.wav")).unwrap();
    ws.write("a.rhai", &VOICE.replace("220.0", "330.0"));
    let changed = ws.cli(&args);
    assert_eq!(changed.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&changed.stderr);
    assert!(
        stderr.contains("a.rhai changed since the interrupted trial"),
        "{stderr}"
    );
    ws.write("a.rhai", VOICE);
    ws.write("go", "");
    let resumed = ws.cli(&args);
    let stderr = String::from_utf8_lossy(&resumed.stderr).into_owned();
    ok(resumed);
    assert!(
        stderr.contains("resuming: 1 of 3 runs are already finished"),
        "{stderr}"
    );
    assert!(stderr.contains("[3/3] a seed 3: "), "{stderr}");
    assert_eq!(statuses(), ["ok", "ok", "ok"]);
    assert_eq!(
        fs::metadata(ws.0.join("out/a_s1.wav"))
            .unwrap()
            .modified()
            .unwrap(),
        first.modified().unwrap()
    );
    assert_eq!(ws.json("out/summary.json")["variants"][0]["ok_runs"], 3);
    let again = ws.cli(&args);
    assert!(String::from_utf8_lossy(&again.stderr).contains("trial output already exists"));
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
    assert!(!run("partial", &[]).status.success());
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
    ws.write(
        "renderer",
        r#"#!/bin/sh
cp "$(basename "$1").wav" "$3"
printf '{"type":"meta","seed":1}\n{"type":"performance_end","score_end_sec":0.1,"script_failed":false}\n' > "$9"
"#,
    );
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

#[test]
fn decisions_are_bound_to_an_explicit_audition_or_a_successful_variant() {
    let ws = Workspace::new();
    ws.write("a.rhai", &format!("seed(7); {VOICE}"));
    ws.write("b.rhai", &VOICE.replace("220.0", "330.0"));
    ws.write("bad.rhai", "wait(mistake);");
    ok(ws.cli(&[
        "trial",
        "--out",
        "out",
        "--seeds",
        "1,2",
        "--renderer",
        RENDERER,
        "A=a.rhai",
        "B=b.rhai",
        "bad=bad.rhai",
    ]));
    ok(ws.cli(&[
        "audition",
        "out",
        "--blind",
        "--blind-seed",
        "3",
        "--dry-run",
    ]));
    let latest = ws.json("out/latest-audition.json");
    let id = latest["audition_id"].as_str().unwrap();
    let key = ws.json(&format!("out/auditions/{id}/blind-key.json"));
    assert_eq!(key["entries"].as_array().unwrap().len(), 3);
    ok(ws.cli(&["audition", "out", "--variants", "A", "--dry-run"]));
    for args in [
        vec!["--pick", "A"],
        vec!["--variant", "bad"],
        vec!["--pick", "bad", "--audition", id],
        vec!["--variant", "A", "--audition", id],
    ] {
        let mut command = vec!["decide", "out", "--note", "ambiguous"];
        command.extend(args);
        assert!(!ws.cli(&command).status.success());
    }
    ok(ws.cli(&["decide", "out", "--variant", "A", "--note", "name"]));
    let decision = ws.json("out/decisions.jsonl");
    assert_eq!(decision["variant"], "A");
    assert!(decision["audition_id"].is_null());
    let identity = ok(ws.cli(&[
        "identity",
        "--seeds",
        "1,2",
        "--renderer",
        RENDERER,
        "a.rhai",
        "a.rhai",
    ]));
    assert!(
        identity.contains("IDENTICAL requested seed 2, effective seeds A=7 B=7 (repeated pair):")
    );
}

#[cfg(unix)]
#[test]
fn later_seeds_use_the_snapshot_even_after_an_edit() {
    use std::os::unix::fs::PermissionsExt;
    let ws = Workspace::new();
    ws.write("a.rhai", VOICE);
    let original = hash(ws.0.join("a.rhai"));
    ws.write(
        "edit",
        &format!(
            r#"#!/bin/sh
"{}" "$@" || exit $?
echo 'wait(mistake);' > a.rhai
printf '#!/bin/sh\\nexit 19\\n' > edit
"#,
            RENDERER
        ),
    );
    fs::set_permissions(ws.0.join("edit"), fs::Permissions::from_mode(0o700)).unwrap();
    ok(ws.cli(&[
        "trial",
        "--jobs",
        "1",
        "--out",
        "out",
        "--seeds",
        "1,2",
        "--renderer",
        "edit",
        "a=a.rhai",
    ]));
    let m = ws.json("out/manifest.json");
    assert_ne!(hash(ws.0.join("a.rhai")), original);
    assert_eq!(m["variants"][0]["script"]["sha256"], original);
    assert_eq!(
        hash(
            ws.0.join("out")
                .join(m["variants"][0]["snapshot_path"].as_str().unwrap())
        ),
        original
    );
    assert_eq!(m["runs"][1]["status"], "ok");
    assert_ne!(m["renderer"]["sha256"], hash(ws.0.join("edit")));
}

#[cfg(unix)]
#[test]
fn identity_pins_both_scores_before_the_first_render() {
    use std::os::unix::fs::PermissionsExt;
    let ws = Workspace::new();
    ws.write("a.rhai", VOICE);
    ws.write("b.rhai", VOICE);
    ws.write(
        "edit",
        &format!(
            "#!/bin/sh\necho 'wait(mistake);' > b.rhai\nexec \"{}\" \"$@\"\n",
            RENDERER
        ),
    );
    fs::set_permissions(ws.0.join("edit"), fs::Permissions::from_mode(0o700)).unwrap();
    ok(ws.cli(&[
        "identity",
        "--seeds",
        "1,2",
        "--renderer",
        "edit",
        "a.rhai",
        "b.rhai",
    ]));
    assert_ne!(ws.read("b.rhai"), VOICE);
}

#[test]
fn rain_impacts_and_marker_boundaries_are_independent_of_voice_onsets() {
    let ws = Workspace::new();
    ws.write(
        "rain.rhai",
        r#"
        room("off");
        let r=place(rain().rate(150.0).fade(0.02), random(200.0, 2000.0));
        section("drops", || { wait(0.2); });
        section("fade", || { release(r); wait(0.1); });
    "#,
    );
    ok(ws.cli(&[
        "trial",
        "--out",
        "out",
        "--seeds",
        "1",
        "--renderer",
        RENDERER,
        "rain=rain.rhai",
    ]));
    let rows: Vec<Value> = ws
        .read("out/rain_s1.jsonl")
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    let rhythm = rows.iter().find(|r| r["type"] == "rhythm_summary").unwrap();
    assert!(rhythm["window_end_sec"].is_null());
    assert!(rhythm["onset_density_hz"].is_null());
    assert!(rhythm["observation_end_sec"].as_f64().unwrap() >= 0.2);
    let impacts: Vec<_> = rows.iter().filter(|r| r["type"] == "rain_impact").collect();
    assert_eq!(rhythm["rain_impact_count"], impacts.len());
    let count = impacts
        .iter()
        .filter(|r| r["sample"].as_u64().unwrap() < 9600)
        .count();
    assert!(count > 0);
    let summary = ws.json("out/summary.json");
    let first = &summary["variants"][0]["sections"][0];
    assert_eq!(first["end_sec"]["median"], 0.2);
    assert_eq!(first["rain_impact_count"]["median"], count as f64);
    assert_eq!(first["onset_count"]["median"], 0.0);
    let audition = ok(ws.cli(&["audition", "out", "--section", "drops", "--dry-run"]));
    assert!(audition.contains("--length=0.2"), "{audition}");
}

#[test]
fn trial_rejects_replaced_audio_report_and_blind_copy_at_the_point_of_use() {
    let ws = Workspace::new();
    ws.write("a.rhai", VOICE);
    ws.write("b.rhai", &VOICE.replace("220.0", "440.0"));
    ws.write("dry.toml", "[room]\nmode='off'");
    ok(ws.cli(&[
        "trial",
        "--config",
        "dry.toml",
        "--out",
        "out",
        "--seeds",
        "7",
        "low=a.rhai",
        "high=b.rhai",
    ]));
    let audition = [
        "audition",
        "out",
        "--blind",
        "--blind-seed",
        "7",
        "--dry-run",
    ];
    ok(ws.cli(&audition));
    let latest = ws.json("out/latest-audition.json");
    let id = latest["audition_id"].as_str().unwrap();
    let key = ws.json(&format!("out/auditions/{id}/blind-key.json"));
    let label = key["entries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["variant"] == "low")
        .unwrap()["entry_label"]
        .as_str()
        .unwrap();
    let choose = [
        "decide",
        "out",
        "--audition",
        id,
        "--pick",
        label,
        "--note",
        "test",
    ];
    let original = ws.0.join("out/low_s7.wav");
    let blind = ws.0.join(format!("out/auditions/{id}/{label}.wav"));
    let low = fs::read(&original).unwrap();
    let high = fs::read(ws.0.join("out/high_s7.wav")).unwrap();
    assert_ne!(low, high);
    fs::write(&original, &high).unwrap();
    assert_eq!(fs::read(&blind).unwrap(), low);
    let refused = ws.cli(&audition);
    assert!(!refused.status.success());
    let err = String::from_utf8(refused.stderr).unwrap();
    assert!(err.contains("SHA-256") && !err.contains("low"), "{err}");
    assert!(!ws.cli(&choose).status.success());
    assert!(
        !ws.cli(&["decide", "out", "--variant", "low", "--note", "test"])
            .status
            .success()
    );
    fs::write(&original, &low).unwrap();
    fs::write(&blind, &high).unwrap();
    assert!(!ws.cli(&choose).status.success());
    fs::write(&blind, &low).unwrap();
    ws.write("out/low_s7.jsonl", "{}\n");
    assert!(!ws.cli(&audition).status.success());
    assert!(!ws.cli(&choose).status.success());
    assert!(!ws.0.join("out/decisions.jsonl").exists());
}

#[test]
fn sections_stop_at_performed_end_but_explicit_offsets_can_reach_the_tail() {
    let ws = Workspace::new();
    ws.write(
        "short.rhai",
        r#"
        let v=place(sine().anchor().sustain().adsr(0.01,0.1,1.0,0.5), at(220));
        section("first", || {wait(0.20);});
        section("later", || {place(sine().sustain(), at(880));wait(0.5);});
        release(v);wait(1.0);
    "#,
    );
    ws.write("dry.toml", "[room]\nmode='off'");
    ok(ws.cli(&[
        "trial",
        "--out",
        "out",
        "--seeds",
        "8",
        "--duration",
        "0.10",
        "--config",
        "dry.toml",
        "cut=short.rhai",
    ]));
    let report = ws.read("out/cut_s8.jsonl");
    assert!(!report.contains("\"later\""));
    let summary = ws.json("out/summary.json");
    let sections = summary["variants"][0]["sections"].as_array().unwrap();
    assert_eq!(sections.len(), 1);
    let end = sections[0]["end_sec"]["median"].as_f64().unwrap();
    assert!((0.10..0.12).contains(&end));
    let clip = |flag: &str, arg: &str| ws.cli(&["audition", "out", "--dry-run", flag, arg]);
    assert!(!clip("--section", "later").status.success());
    assert!(ok(clip("--section", "first")).contains(&format!("--length={end}")));
    assert!(ok(clip("--from", "0.2")).contains("--start=0.2"));
    assert!(!clip("--from", "9000").status.success());
}

#[test]
fn script_outcome_is_independent_of_printed_diagnostics() {
    let ws = Workspace::new();
    ws.write(
        "printed.rhai",
        &format!("print(\"info\\nscript: demonstration\"); {VOICE}"),
    );
    ws.write(
        "failed.rhai",
        r#"endless(); place(sine().sustain(), at(220)); wait(0.03); throw "intentional";"#,
    );
    ws.write("dry.toml", "[room]\nmode='off'");
    ok(ws.cli(&[
        "trial",
        "--out",
        "out",
        "--seeds",
        "1",
        "--config",
        "dry.toml",
        "--duration",
        "0.1",
        "printed=printed.rhai",
        "failed=failed.rhai",
    ]));
    let m = ws.json("out/manifest.json");
    let runs = &m["runs"];
    assert_eq!(runs[0]["status"], "ok");
    assert_eq!(runs[1]["exit_code"], 1);
    assert_eq!(runs[1]["status"], "failed");
    for (name, expected) in [("printed.rhai", true), ("failed.rhai", false)] {
        let result = ws.cli(&[
            "identity",
            "--config",
            "dry.toml",
            "--duration",
            "0.1",
            name,
            name,
        ]);
        assert_eq!(result.status.success(), expected, "{result:?}");
    }
}

#[test]
fn clipped_samples_include_both_signs_at_the_renderers_quantization_limit() {
    let ws = Workspace::new();
    ws.write(
        "peak.toml",
        "[room]\nmode='off'\n[audio]\nlimiter='none'\noutput_gain_db=12.0",
    );
    ws.write(
        "peak.rhai",
        "place(sine().anchor().sustain().amp(0.8).adsr(0.005,0.1,1.0,0.1),at(220));wait(0.35);",
    );
    ok(ws.cli(&[
        "trial",
        "--out",
        "out",
        "--config",
        "peak.toml",
        "--seeds",
        "1",
        "peak=peak.rhai",
    ]));
    let mut wav = hound::WavReader::open(ws.0.join("out/peak_s1.wav")).unwrap();
    let samples = wav.samples::<i16>().collect::<Result<Vec<_>, _>>().unwrap();
    let positive = samples.iter().filter(|&&x| x == 32767).count();
    let negative = samples.iter().filter(|&&x| x == -32767).count();
    assert!(positive > 0 && negative > 0);
    assert_eq!(
        ws.json("out/manifest.json")["runs"][0]["wav_metrics"]["wav_clipped_samples"],
        positive + negative
    );
}

#[test]
fn final_release_and_shutdown_do_not_extend_sections_or_count_as_extinction() {
    let ws = Workspace::new();
    ws.write("dry.toml", "[room]\nmode='off'\n");
    let voice = "let v=place(sine().sustain().adsr(0.005,0.1,1.0,0.06),at(220));";
    ws.write(
        "alive.rhai",
        &format!("{voice} section(\"a\",||{{wait(0.20);}});"),
    );
    ws.write(
        "tail.rhai",
        &format!("section(\"a\",||{{{voice} wait(0.20);}});"),
    );
    ws.write(
        "early.rhai",
        &format!("{voice} wait(0.04);release(v);wait(0.16);"),
    );
    ok(ws.cli(&[
        "trial",
        "--out",
        "out",
        "--seeds",
        "21",
        "--config",
        "dry.toml",
        "alive=alive.rhai",
        "tail=tail.rhai",
        "early=early.rhai",
    ]));
    let summary = ws.json("out/summary.json");
    let variants = summary["variants"].as_array().unwrap();
    assert_eq!(
        variants[0]["sections"][0]["end_sec"],
        variants[1]["sections"][0]["end_sec"]
    );
    for (variant, expected) in variants.iter().zip([0, 0, 1]) {
        assert_eq!(variant["population_stats"]["extinction_seeds"], expected);
    }
}
