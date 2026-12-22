use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

#[path = "support/test_output_directory.rs"]
mod test_output_directory;
use test_output_directory::TestOutputDirectory;

fn fixture() -> (PathBuf, TestOutputDirectory) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "conchordal-open-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let cleanup = TestOutputDirectory::new(dir.clone());
    fs::write(
        dir.join("config.toml"),
        "[analysis]\nnfft = 2048\n[room]\nmode = 'off'\n",
    )
    .unwrap();
    (dir, cleanup)
}

fn instrument(dir: &Path, arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_conchordal"))
        .env("RUST_LOG", "warn")
        .arg(dir.join("input.rhai"))
        .args(["--nogui", "--play=false", "--config"])
        .arg(dir.join("config.toml"))
        .args(arguments)
        .output()
        .unwrap()
}

fn render(dir: &Path, name: &str, arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_conchordal-render"))
        .env("RUST_LOG", "warn")
        .arg(dir.join("input.rhai"))
        .arg("--config")
        .arg(dir.join("config.toml"))
        .arg("--output")
        .arg(dir.join(name))
        .args(arguments)
        .output()
        .unwrap()
}

#[test]
fn open_compile_only_and_cli_bounds_are_explicit() {
    let (dir, _cleanup) = fixture();
    fs::write(
        dir.join("input.rhai"),
        "seed(21); endless(); place(sine().sustain(), at(220));",
    )
    .unwrap();
    let unbounded = instrument(&dir, &["--compile-only"]);
    assert!(!unbounded.status.success());
    assert!(String::from_utf8_lossy(&unbounded.stderr).contains("requires --duration"));
    let compiled = instrument(&dir, &["--compile-only", "--duration", "1"]);
    assert!(compiled.status.success(), "{:?}", compiled);
    assert!(String::from_utf8_lossy(&compiled.stderr).contains("end: open"));
    for (arguments, message) in [
        (
            vec!["--report", "unused.jsonl"],
            "--report with an open scenario requires --duration",
        ),
        (
            vec!["--profile", "unused.json"],
            "--profile with an open scenario requires --duration",
        ),
        (
            vec!["--duration", "2000", "--profile", "unused.json"],
            "PROFILE_HOP_CAPACITY",
        ),
    ] {
        let output = instrument(&dir, &arguments);
        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(message),
            "{:?}",
            output
        );
    }
    for arguments in [vec![], vec!["--duration", "50000"]] {
        let output = render(&dir, "rejected.wav", &arguments);
        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(if arguments.is_empty() {
                "require --duration"
            } else {
                "WAV size limit"
            }),
            "{:?}",
            output
        );
        assert!(!dir.join("rejected.wav").exists());
    }
    for value in ["--duration=-1", "--duration=NaN", "--duration=inf"] {
        for output in [
            instrument(&dir, &[value]),
            render(&dir, "invalid.wav", &[value]),
        ] {
            assert!(!output.status.success());
            assert!(
                String::from_utf8_lossy(&output.stderr)
                    .contains("duration must be finite and non-negative")
            );
        }
    }
    let report = dir.join("bounded.jsonl");
    let profile = dir.join("bounded.json");
    let output = instrument(
        &dir,
        &[
            "--duration",
            "0.04",
            "--report",
            report.to_str().unwrap(),
            "--profile",
            profile.to_str().unwrap(),
        ],
    );
    assert!(output.status.success(), "{:?}", output);
    let rows = fs::read_to_string(report).unwrap();
    let meta: serde_json::Value = serde_json::from_str(rows.lines().next().unwrap()).unwrap();
    assert_eq!(meta["type"], "meta");
    assert_eq!(meta["seed"], 21);
    assert_eq!(meta["sample_rate"], 48000);
    assert_eq!(meta["hop_size"], 512);
    assert_eq!(meta["room_mode"], "off");
    assert_eq!(meta.get("room_kind"), Some(&serde_json::Value::Null));
    let profile: serde_json::Value = serde_json::from_slice(&fs::read(profile).unwrap()).unwrap();
    assert!(profile.is_object());
    assert!(!Path::new("unused.jsonl").exists());
    assert!(!Path::new("unused.json").exists());
}

#[test]
fn finite_script_may_end_with_an_expression() {
    let (dir, _cleanup) = fixture();
    fs::write(dir.join("input.rhai"), "seed(21); place(sine(), at(220));").unwrap();
    let output = instrument(&dir, &["--compile-only"]);
    assert!(output.status.success(), "{output:?}");
}

#[test]
fn finite_script_that_never_ends_is_diagnosed_or_cut_at_the_duration() {
    let (dir, _cleanup) = fixture();
    fs::write(dir.join("input.rhai"), "wait(1);\nloop {}").unwrap();
    let output = instrument(&dir, &["--compile-only"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(
        stderr.contains("input.rhai:2:")
            && stderr.contains("the script has not ended")
            && stderr.contains("call endless()"),
        "{stderr}"
    );
    fs::write(
        dir.join("input.rhai"),
        "loop { let v = place(sine().sustain(), at(220)); wait(1); release(v); }",
    )
    .unwrap();
    let output = render(&dir, "cut.wav", &["--duration", "0.05"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(stderr.contains("warning: the score went on"), "{stderr}");
    let reader = hound::WavReader::open(dir.join("cut.wav")).unwrap();
    assert!(reader.duration() < reader.spec().sample_rate);
}

#[test]
fn duration_keeps_the_release_tail_and_is_deterministic() {
    let (dir, _cleanup) = fixture();
    let body = "place(sine().anchor().sustain().amp(0.1).adsr(0,0,1,0.1), at(220));";
    fs::write(
        dir.join("input.rhai"),
        format!("seed(21); endless(); {body}"),
    )
    .unwrap();
    for name in ["open-a.wav", "open-b.wav"] {
        let output = render(&dir, name, &["--duration", "0.08"]);
        assert!(output.status.success(), "{:?}", output);
    }
    let first = fs::read(dir.join("open-a.wav")).unwrap();
    assert_eq!(first, fs::read(dir.join("open-b.wav")).unwrap());
    let mut reader = hound::WavReader::open(dir.join("open-a.wav")).unwrap();
    let rate = reader.spec().sample_rate;
    assert!(reader.duration() >= (rate as f64 * 0.18) as u32);
    assert!(
        reader.duration() < rate,
        "a pending Finish or missing end must not extend the run"
    );
    let samples: Vec<_> = reader.samples::<i16>().map(Result::unwrap).collect();
    let fade_start = (rate as f64 * 0.10) as usize;
    let fade_end = (rate as f64 * 0.14) as usize;
    assert!(
        samples[fade_start..fade_end]
            .iter()
            .any(|sample| *sample != 0),
        "the Voice must sound during its fade"
    );
    fs::write(
        dir.join("input.rhai"),
        format!("seed(21); {body} wait(100);"),
    )
    .unwrap();
    let output = render(&dir, "finite-cut.wav", &["--duration", "0.08"]);
    assert!(output.status.success(), "{:?}", output);
    assert_eq!(first, fs::read(dir.join("finite-cut.wav")).unwrap());
}

#[test]
fn finite_render_without_duration_keeps_its_normal_finish() {
    let (dir, _cleanup) = fixture();
    fs::write(dir.join("input.rhai"), "seed(21); play(|| { place(sine().anchor().sustain().adsr(0,0,1,0.03), at(220)); wait(0.04); });").unwrap();
    for (name, args) in [
        ("normal.wav", vec![]),
        ("later.wav", vec!["--duration", "10"]),
    ] {
        let output = render(&dir, name, &args);
        assert!(output.status.success(), "{:?}", output);
    }
    assert_eq!(
        fs::read(dir.join("normal.wav")).unwrap(),
        fs::read(dir.join("later.wav")).unwrap()
    );
}

#[cfg(unix)]
#[test]
fn first_ctrl_c_fades_and_second_ctrl_c_exits_immediately() {
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    for second in [false, true] {
        let (dir, _cleanup) = fixture();
        fs::write(
            dir.join("input.rhai"),
            format!(
                "seed(21); endless(); place(sine().anchor().sustain().adsr(0,0,1,{}), at(220));",
                if second { 3600.0 } else { 0.1 }
            ),
        )
        .unwrap();
        let stdout = dir.join("stdout.log");
        let stderr = dir.join("stderr.log");
        let mut child = Command::new(env!("CARGO_BIN_EXE_conchordal"))
            .env("RUST_LOG", "info")
            .arg(dir.join("input.rhai"))
            .args(["--nogui", "--play=false", "--config"])
            .arg(dir.join("config.toml"))
            .stdout(fs::File::create(&stdout).unwrap())
            .stderr(Stdio::from(fs::File::create(&stderr).unwrap()))
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !fs::read_to_string(&stdout)
            .unwrap()
            .contains("Event: Spawn")
            && child.try_wait().unwrap().is_none()
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(2));
        }
        if child.try_wait().unwrap().is_some() || Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "instrument did not start: {}",
                fs::read_to_string(stderr).unwrap()
            );
        }
        assert!(
            Command::new("kill")
                .args(["-INT", &child.id().to_string()])
                .status()
                .unwrap()
                .success()
        );
        while !fs::read_to_string(&stderr)
            .unwrap()
            .contains("ending (fade)…")
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(2));
        }
        if second {
            std::thread::sleep(Duration::from_millis(20));
            assert!(
                child.try_wait().unwrap().is_none(),
                "first Ctrl-C must preserve the long fade"
            );
            assert!(
                Command::new("kill")
                    .args(["-INT", &child.id().to_string()])
                    .status()
                    .unwrap()
                    .success()
            );
        }
        while child.try_wait().unwrap().is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        let result = child.try_wait().unwrap();
        if result.is_none() {
            let _ = child.kill();
        }
        let status = child.wait().unwrap();
        assert!(
            result.is_some() && status.success(),
            "Ctrl-C must end the instrument: {}",
            fs::read_to_string(&stderr).unwrap()
        );
        assert!(
            fs::read_to_string(stderr)
                .unwrap()
                .contains("ending (fade)…")
        );
    }
}

#[test]
fn incremental_render_and_compile_overflow_at_the_same_score_hop() {
    for source in [
        "endless(); wait(0.02); loop { set_global_coupling(0.25); }",
        "endless(); wait(0.02); let name = \"x\"; loop { section(name, || {}); name += name; }",
    ] {
        let (dir, _cleanup) = fixture();
        fs::write(dir.join("input.rhai"), source).unwrap();
        for output in [
            instrument(&dir, &["--compile-only", "--duration", "0.04"]),
            render(&dir, "overflow.wav", &["--duration", "0.04"]),
        ] {
            assert!(!output.status.success());
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains(
                    "score items within one hop exceed the ring capacity at t=0.021333333"
                ),
                "{stderr}"
            );
        }
    }
}

#[test]
fn looping_endless_render_reports_repeat_at_duration_bound() {
    let (dir, _cleanup) = fixture();
    fs::write(
        dir.join("input.rhai"),
        r#"
        seed(21); endless();
        section("loop", || {
            let p = place(sine().anchor().sustain().adsr(0,0,1,0.02), at(220));
            loop { p.amp(0.1); wait(0.02); }
        });
    "#,
    )
    .unwrap();
    let mut reports = Vec::new();
    for name in ["a", "b"] {
        let report = dir.join(format!("{name}.jsonl"));
        let output = render(
            &dir,
            &format!("{name}.wav"),
            &["--duration", "0.08", "--report", report.to_str().unwrap()],
        );
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let rows: Vec<serde_json::Value> = fs::read_to_string(report)
            .unwrap()
            .lines()
            .map(|line| {
                let mut row: serde_json::Value = serde_json::from_str(line).unwrap();
                if row["type"] == "hop_timing" {
                    for key in ["elapsed_us", "analysis_wait_us", "listener_wait_us"] {
                        row.as_object_mut().unwrap().remove(key);
                    }
                }
                row
            })
            .collect();
        reports.push(rows);
    }
    assert_eq!(reports[0].len(), reports[1].len());
    assert!(reports[0].iter().any(|r| r["type"] == "scene_marker"));
    for (a, b) in reports[0].iter().zip(&reports[1]) {
        assert_eq!(a, b);
    }
}

#[test]
fn oversized_item_after_header_is_reported_and_the_instrument_continues() {
    let (dir, _cleanup) = fixture();
    // 128 MiB exceeds the calibrated 77,594,624-byte payload capacity.
    fs::write(
        dir.join("input.rhai"),
        r#"
        endless(); place(sine().sustain(), at(220)); wait(0.02);
        let name = "x"; for i in 0..27 { name += name; }
        section(name, || {});
    "#,
    )
    .unwrap();
    let compiled = instrument(&dir, &["--compile-only", "--duration", "0.04"]);
    assert!(!compiled.status.success());
    assert!(
        String::from_utf8_lossy(&compiled.stderr).contains("score item exceeds the ring capacity")
    );
    let played = instrument(&dir, &["--duration", "0.04"]);
    assert!(!played.status.success());
    let stderr = String::from_utf8_lossy(&played.stderr);
    assert!(
        stderr.contains("input.rhai:4:9: score item exceeds the ring capacity")
            && stderr.contains("continues without the script"),
        "{stderr}"
    );
}

#[test]
fn render_of_a_failing_script_keeps_the_previous_wav() {
    let (dir, _cleanup) = fixture();
    let source = "endless();
fn change(v) { v.ampp(0.2); }
let v = place(sine().sustain().amp(0.1), at(220)); wait(0.05);
let w = place(sine().sustain().amp(0.1), at(330)); release(w); wait(0.01);
for i in 0..3 { w.amp(0.2); }
change(v);";
    fs::write(dir.join("input.rhai"), source).unwrap();
    fs::write(dir.join("saved.wav"), b"previous WAV").unwrap();
    let failed = render(&dir, "saved.wav", &["--duration", "600"]);
    assert!(!failed.status.success());
    let stderr = String::from_utf8_lossy(&failed.stderr);
    // The statement that failed, not the call that led to it.
    assert!(
        stderr.contains("input.rhai:2:18: Function not found: ampp"),
        "{stderr}"
    );
    // A warning raised after the start is printed once.
    let warning = "input.rhai:5:19: warning: amp ignored for inactive population 2";
    assert_eq!(stderr.matches(warning).count(), 1, "{stderr}");
    assert_eq!(fs::read(dir.join("saved.wav")).unwrap(), b"previous WAV");
    let partial = stderr.split_once("(partial WAV ").unwrap().1;
    let partial = hound::WavReader::open(partial.split_once(')').unwrap().0).unwrap();
    let seconds = f64::from(partial.duration()) / f64::from(partial.spec().sample_rate);
    assert!((0.05..0.2).contains(&seconds), "{seconds}");
}

#[cfg(unix)]
#[test]
fn interrupted_render_ends_early_once_and_aborts_twice() {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;

    let interrupt = |id: u32| {
        let status = Command::new("kill")
            .args(["-INT", &id.to_string()])
            .status();
        assert!(status.unwrap().success());
    };
    for abort in [false, true] {
        let (dir, _cleanup) = fixture();
        let release = if abort { 3600.0 } else { 0.05 };
        fs::write(
            dir.join("input.rhai"),
            format!("endless(); place(sine().sustain().adsr(0,0,1,{release}), at(220));"),
        )
        .unwrap();
        fs::write(dir.join("saved.wav"), b"previous WAV").unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_conchordal-render"))
            .env("RUST_LOG", "info")
            .arg(dir.join("input.rhai"))
            .args(["--duration", "3600", "--config"])
            .arg(dir.join("config.toml"))
            .arg("--output")
            .arg(dir.join("saved.wav"))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // The log goes on during the run; read it so that the pipe cannot fill.
        let (started, start) = std::sync::mpsc::channel();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let log = std::thread::spawn(move || {
            for line in stdout.lines().map_while(Result::ok) {
                if line.contains("Event: Spawn") {
                    let _ = started.send(());
                }
            }
        });
        start.recv().unwrap();
        interrupt(child.id());
        let mut stderr = BufReader::new(child.stderr.take().unwrap());
        let mut text = String::new();
        while !text.contains("press Ctrl-C again") {
            assert!(stderr.read_line(&mut text).unwrap() > 0, "{text}");
        }
        if abort {
            interrupt(child.id());
        }
        std::io::Read::read_to_string(&mut stderr, &mut text).unwrap();
        let status = child.wait().unwrap();
        log.join().unwrap();
        assert_eq!(status.success(), !abort, "{text}");
        let saved = fs::read(dir.join("saved.wav")).unwrap();
        assert_eq!(saved == b"previous WAV", abort, "{text}");
        let expected = if abort {
            "render interrupted at"
        } else {
            "render ended early at score time"
        };
        assert!(text.contains(expected), "{text}");
    }
}

#[test]
fn compile_only_identifies_an_offline_only_site_without_rejecting_the_score() {
    let (dir, _cleanup) = fixture();
    fs::write(
        dir.join("input.rhai"),
        "room(\"off\");\nplace(sine(), at(220.0).site(0, 1)); wait(0.032);",
    )
    .unwrap();
    let compiled = instrument(&dir, &["--compile-only"]);
    let diagnostics = String::from_utf8_lossy(&compiled.stderr);
    assert!(compiled.status.success(), "{diagnostics}");
    assert!(
        diagnostics.contains("input.rhai:2:")
            && diagnostics.contains("finite offline rendering with conchordal-render"),
        "{diagnostics}"
    );
    assert!(render(&dir, "site.wav", &[]).status.success());
}

#[test]
fn stereo_wav_bounds_are_checked_before_creating_outputs() {
    let (dir, _cleanup) = fixture();
    fs::write(
        dir.join("input.rhai"),
        "room(\"presentation\"); wait(23000.0);",
    )
    .unwrap();
    // An invalid report directory bounds this test even if WAV preflight regresses.
    for args in [vec![], vec!["--duration", "22500"]] {
        let mut arguments = args;
        arguments.extend(["--report", dir.to_str().unwrap()]);
        let result = render(&dir, "large.wav", &arguments);
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(
            !result.status.success() && error.contains("WAV size limit"),
            "{error}"
        );
        assert!(!dir.join("large.wav").exists());
    }
}

#[test]
fn render_and_instrument_protect_inputs_and_output_aliases() {
    let (dir, _cleanup) = fixture();
    let input = dir.join("input.rhai");
    let config = dir.join("config.toml");
    let original = b"room(\"off\"); wait(0.032);";
    fs::write(&input, original).unwrap();
    let config_bytes = fs::read(&config).unwrap();
    let alias = dir.join("alias");
    fs::hard_link(&input, &alias).unwrap();
    let previous = dir.join("saved.wav");
    fs::write(&previous, b"previous output").unwrap();
    for outcome in [
        render(&dir, "input.rhai", &[]),
        render(&dir, "config.toml", &[]),
        render(&dir, "saved.wav", &["--report", previous.to_str().unwrap()]),
        instrument(&dir, &["--report", alias.to_str().unwrap()]),
        instrument(&dir, &["--profile", input.to_str().unwrap()]),
    ] {
        let stderr = String::from_utf8_lossy(&outcome.stderr);
        assert!(
            !outcome.status.success() && stderr.contains("paths must differ"),
            "{stderr}"
        );
    }
    assert_eq!(fs::read(input).unwrap(), original);
    assert_eq!(fs::read(config).unwrap(), config_bytes);
    assert_eq!(fs::read(previous).unwrap(), b"previous output");
}

#[cfg(target_os = "linux")]
#[test]
fn failed_render_preserves_existing_wav_and_keeps_its_new_partial() {
    let (dir, _cleanup) = fixture();
    fs::write(dir.join("input.rhai"), "wait(0.032);").unwrap();
    let wav = dir.join("saved.wav");
    fs::write(&wav, b"previous WAV").unwrap();
    let failed = render(&dir, "saved.wav", &["--report", "/dev/full"]);
    assert!(!failed.status.success());
    assert_eq!(fs::read(&wav).unwrap(), b"previous WAV");
    let partial = fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path().join("partial.wav"))
        .find(|file| file.is_file())
        .unwrap();
    assert!(hound::WavReader::open(&partial).unwrap().duration() > 0);
    assert!(
        String::from_utf8_lossy(&failed.stderr)
            .contains(partial.parent().unwrap().to_str().unwrap())
    );
    let report = dir.join("saved.jsonl");
    fs::write(&report, b"previous report").unwrap();
    assert!(
        render(&dir, "saved.wav", &["--report", report.to_str().unwrap()])
            .status
            .success()
    );
    assert!(hound::WavReader::open(wav).unwrap().duration() > 0);
    assert!(
        fs::read_to_string(report)
            .unwrap()
            .contains("\"type\":\"meta\"")
    );
}

#[test]
fn compile_only_resolves_finite_and_endless_rooms_without_creating_a_template() {
    let (dir, _cleanup) = fixture();
    fs::remove_file(dir.join("config.toml")).unwrap();
    fs::write(dir.join("input.rhai"), "wait(0.01);").unwrap();
    let compile = || {
        Command::new(env!("CARGO_BIN_EXE_conchordal"))
            .current_dir(&dir)
            .args(["input.rhai", "--compile-only"])
            .output()
            .unwrap()
    };
    let result = compile();
    assert!(result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("room: presentation (default)"));
    assert!(!dir.join("config.toml").exists());

    fs::write(
        dir.join("config.toml"),
        "[room]\nmode='both'\nself_return='strict'",
    )
    .unwrap();
    for (source, success, expected) in [
        (
            "wait(0.01);",
            true,
            "room: both (TOML), self_return: strict (TOML)",
        ),
        (
            r#"room("presentation"); wait(0.01); room("off");"#,
            true,
            "room: off (script), self_return: inactive (TOML strict)",
        ),
        (
            r#"endless(); room("presentation"); place(sine(), at(220)); loop { wait(0.01); }"#,
            true,
            "room: presentation (script)",
        ),
        (
            r#"endless(); room("off"); place(sine(), at(220)); wait(0.01);
room("presentation");"#,
            false,
            "before time advances",
        ),
        (
            r#"endless(); room("off"); place(sine(), at(220)); wait(0.01);
at(220).site(1, 0);"#,
            false,
            "site requires a finite score",
        ),
    ] {
        fs::write(dir.join("input.rhai"), source).unwrap();
        let out = instrument(&dir, &["--compile-only", "--duration", "0.04"]);
        let msg = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.success(), success, "{msg}");
        assert!(msg.contains(expected), "{msg}");
        if !success {
            assert!(msg.contains("line 2") || msg.contains("2:"), "{msg}");
        }
    }
}

#[test]
fn native_entries_validate_the_rate_after_resolving_the_score() {
    let (dir, _cleanup) = fixture();
    fs::write(
        dir.join("config.toml"),
        "[audio]\nsample_rate=44100\n[room]\nmode='both'\nself_return='strict'",
    )
    .unwrap();
    for (mode, success) in [("off", true), ("presentation", false), ("both", false)] {
        fs::write(
            dir.join("input.rhai"),
            format!(r#"wait(0.01); room("{mode}");"#),
        )
        .unwrap();
        let wav = format!("{mode}.wav");
        let report = dir.join(format!("{mode}.jsonl"));
        for output in [
            instrument(&dir, &["--compile-only"]),
            instrument(&dir, &["--report", report.to_str().unwrap()]),
            render(&dir, &wav, &[]),
        ] {
            let msg = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.success(), success, "{msg}");
            if !success {
                assert!(
                    msg.contains("requires 48000 Hz (runtime rate 44100 Hz)"),
                    "{msg}"
                );
            }
        }
        assert_eq!(dir.join(wav).exists(), success);
        assert_eq!(report.exists(), success);
    }
}
