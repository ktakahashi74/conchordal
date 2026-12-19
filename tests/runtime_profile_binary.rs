use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

fn fixture(dcc: bool) -> PathBuf {
    static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let sequence = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "conchordal-profile-{}-{stamp}-{sequence}",
        std::process::id(),
    ));
    fs::create_dir(&dir).unwrap();
    fs::write(
        dir.join("scenario.rhai"),
        r#"
seed(42);
let voice = place(sine().anchor().sustain().amp(0.01)
    .adsr(0.01, 0.01, 1.0, 0.02), at(220.0));
wait(0.05);
release(voice);
wait(0.05);
"#,
    )
    .unwrap();
    fs::write(
        dir.join("config.toml"),
        format!(
            "[analysis]\nnfft = 1024\nhop_size = 512\n[dcc]\ncoupling_strength = {}\n",
            if dcc { "0.5" } else { "0.0" },
        ),
    )
    .unwrap();
    dir
}

fn profile_command(dir: &Path, path: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_conchordal"));
    cmd.env("RUST_LOG", "warn")
        .env_remove("CONCHORDAL_LIMITER")
        .arg(dir.join("scenario.rhai"))
        .arg("--config")
        .arg(dir.join("config.toml"))
        .args(["--nogui", "--play=false", "--profile"])
        .arg(path);
    cmd
}

fn assert_success(output: &Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn device_free_profile_is_independent_of_report_and_tracks_effective_listener() {
    for (dcc, observe) in [
        (false, false),
        (true, false),
        #[cfg(feature = "research")]
        (false, true),
        #[cfg(feature = "research")]
        (true, true),
    ] {
        for report in [false, true] {
            let dir = fixture(dcc);
            if observe {
                let config_path = dir.join("config.toml");
                let mut config = fs::read_to_string(&config_path).unwrap();
                config.push_str("\n[temporal_body]\nmeans = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\ndeviations = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]\naccent_means = [0.0, 0.0]\naccent_deviations = [1.0, 1.0]\n");
                fs::write(config_path, config).unwrap();
                let script_path = dir.join("scenario.rhai");
                let script = fs::read_to_string(&script_path).unwrap();
                fs::write(
                    script_path,
                    format!("temporal_mode(\"observe\");\n{script}"),
                )
                .unwrap();
            }
            let path = dir.join("profile.json");
            let mut cmd = profile_command(&dir, &path);
            if report {
                cmd.arg("--report").arg(dir.join("report.jsonl"));
            }
            assert_success(&cmd.output().unwrap());
            let profile: serde_json::Value =
                serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            assert_eq!(profile["schema_version"], 5);
            let background = &profile["background"];
            assert!(background["scope"].as_str().unwrap().contains("terminal"));
            for bus in 0..2 {
                if observe {
                    assert_eq!(background["shared"][bus]["state"], "finished");
                    assert!(
                        background["shared"][bus]["received_frames"]
                            .as_u64()
                            .unwrap()
                            > 0
                    );
                } else {
                    assert!(background["shared"][bus].is_null());
                }
            }
            if observe {
                let body = &background["body"];
                assert_eq!(body["finished"], true);
                let resources = &body["worker_resources"];
                assert_eq!(resources["frames"]["count"], body["processed_frames"]);
                assert_eq!(
                    resources["windows"]["total_ns"],
                    resources["frames"]["total_ns"]
                );
                assert_eq!(resources["finish"]["count"], 1);
                assert!(resources["open_window"].is_null());
                assert!(background.get("candidate_energy").is_none());
                if report {
                    let rows: Vec<serde_json::Value> = fs::read_to_string(dir.join("report.jsonl"))
                        .unwrap()
                        .lines()
                        .map(|line| serde_json::from_str(line).unwrap())
                        .collect();
                    let final_body = rows
                        .iter()
                        .rev()
                        .find(|r| r["type"] == "body_observation")
                        .unwrap();
                    for (key, value) in body.as_object().unwrap() {
                        assert_eq!(value, &final_body[key], "{key}");
                    }
                }
            } else {
                assert!(background["body"].is_null());
                assert!(background.get("candidate_energy").is_none());
            }
            assert_eq!(profile["seed"], 42);
            assert_eq!(profile["report_enabled"], report);
            assert_eq!(profile["listener_enabled"], dcc || report || observe);
            assert_eq!(profile["audio_output"], "no_device");
            assert!(profile["audio"].is_null());
            assert_eq!(profile["truncated"], false);
            assert_eq!(profile["dropped_hops"], 0);
            assert_eq!(
                profile["allocation_instrumented"],
                cfg!(feature = "profile-alloc")
            );
            let hops = profile["hops"].as_array().unwrap();
            assert!(!hops.is_empty());
            assert!(hops.iter().any(|hop| hop["alive_voice_count"] == 1));
            let mut total_allocations = 0;
            for (idx, hop) in hops.iter().enumerate() {
                assert_eq!(hop["frame_idx"], idx as u64);
                assert!(hop["alive_voice_count"].as_u64().unwrap() <= 1);
                let expected_time = idx as f64 * 512.0 / 48_000.0;
                assert!((hop["time_sec"].as_f64().unwrap() - expected_time).abs() < 1e-6);
                let elapsed = hop["elapsed_us"].as_f64().unwrap();
                let phases: f64 = [
                    "analysis_wait_us",
                    "listener_wait_us",
                    "landscape_update_us",
                    "population_us",
                    "reports_us",
                    "render_route_us",
                    "post_render_us",
                ]
                .iter()
                .map(|key| {
                    let value = hop[key].as_f64().unwrap();
                    assert!(value.is_finite() && value >= 0.0);
                    value
                })
                .sum();
                // The phases lie within the hop; their f64 sum can exceed it by rounding.
                assert!(elapsed.is_finite() && elapsed + 1e-6 >= phases);
                assert!(
                    hop["synthesis_us"].as_f64().unwrap()
                        <= hop["render_route_us"].as_f64().unwrap()
                );
                let rendering = hop["rendering"].as_object().unwrap();
                assert_eq!(rendering.len(), 5);
                let renderer_phases: f64 = [
                    "setup_us",
                    "commands_us",
                    "samples_us",
                    "history_us",
                    "capture_delivery_us",
                ]
                .iter()
                .map(|key| {
                    let elapsed = rendering[*key].as_f64().unwrap();
                    assert!(elapsed.is_finite() && elapsed >= 0.0);
                    elapsed
                })
                .sum();
                // The sub-phases partition synthesis; their f64 sum can exceed it by rounding.
                assert!(renderer_phases <= hop["synthesis_us"].as_f64().unwrap() + 1e-6);
                assert!(hop["rendered_tone_count"].as_u64().is_some());
                assert!(hop["underrun_frames_total"].is_null());
                if cfg!(feature = "profile-alloc") {
                    total_allocations += hop["worker_allocations"]["count"].as_u64().unwrap();
                    assert!(hop["worker_allocations"]["bytes"].as_u64().is_some());
                } else {
                    assert!(hop["worker_allocations"].is_null());
                }
            }
            if cfg!(feature = "profile-alloc") {
                assert!(total_allocations > 0);
            }
            assert_eq!(profile["summary"]["hop_count"], hops.len());
            let mut elapsed: Vec<f64> = hops
                .iter()
                .map(|row| row["elapsed_us"].as_f64().unwrap())
                .collect();
            elapsed.sort_unstable_by(f64::total_cmp);
            assert_eq!(
                profile["summary"]["elapsed_max_us"].as_f64(),
                elapsed.last().copied()
            );
            assert!(
                profile["summary"]["elapsed_p99_us"].as_f64().unwrap() <= *elapsed.last().unwrap()
            );
            assert_eq!(dir.join("report.jsonl").exists(), report);
            assert!(fs::read_dir(&dir).unwrap().all(|entry| {
                entry
                    .unwrap()
                    .path()
                    .extension()
                    .is_none_or(|ext| ext != "wav")
            }));
            fs::remove_dir_all(dir).unwrap();
        }
    }
}

#[test]
fn profile_creation_failure_exits_nonzero() {
    let dir = fixture(false);
    let report = dir.join("previous.jsonl");
    fs::write(&report, b"saved report").unwrap();
    let output = profile_command(&dir, &dir)
        .arg("--report")
        .arg(&report)
        .output()
        .unwrap();
    assert_eq!(fs::read(report).unwrap(), b"saved report");
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("create profile"));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn profile_and_report_must_not_share_a_file() {
    let dir = fixture(false);
    let path = dir.join("profile.json");
    fs::write(&path, b"original contents").unwrap();
    let output = profile_command(&dir, &path)
        .arg("--report")
        .arg(&path)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("profile and report paths must differ")
    );
    assert_eq!(fs::read(&path).unwrap(), b"original contents");
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn profile_write_failure_exits_nonzero() {
    let dir = fixture(false);
    let output = profile_command(&dir, Path::new("/dev/full"))
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("profile:"));
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn requested_audio_cannot_silently_fall_back_to_device_free_execution() {
    let dir = fixture(false);
    let alsa = dir.join("invalid-alsa.conf");
    fs::write(
        &alsa,
        "pcm.!default { type nonexistent_conchordal_test_plugin }\n",
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_conchordal"))
        // Hide native PipeWire before making the ALSA fallback unavailable.
        .env_remove("PIPEWIRE_RUNTIME_DIR")
        .env_remove("XDG_RUNTIME_DIR")
        .env("ALSA_CONFIG_PATH", alsa)
        .arg(dir.join("scenario.rhai"))
        .arg("--config")
        .arg(dir.join("config.toml"))
        .args(["--nogui", "--play=true"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("Audio init failed:"));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn finite_profile_uses_the_shorter_score_bound() {
    let dir = fixture(false);
    let out = profile_command(&dir, &dir.join("profile.json"))
        .args(["--duration", "2000"])
        .output()
        .unwrap();
    fs::remove_dir_all(dir).unwrap();
    assert_success(&out);
}
