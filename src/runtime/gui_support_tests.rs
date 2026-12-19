use super::*;
use std::sync::Mutex;

fn options(ui_tx: Option<Sender<UiFrame>>) -> WiringOptions {
    WiringOptions {
        score: None,
        end_request: Arc::new(AtomicBool::new(false)),
        duration_sec: None,
        offline_body_probe: None,
        #[cfg(test)]
        raw_t2_delay: Duration::ZERO,
        ui_tx,
        listener_forced: true,
        wait_user_exit: false,
        start_playing: true,
        audio_prod: None,
        pcm_output: PcmOutput::Disabled,
        reporter: None,
        deterministic_analysis: true,
        deterministic_footprints: false,
        guard_meter: None,
        underrun_frames: None,
        reserve_runtime_ids_through: 0,
        profile: None,
        telemetry: false,
        audio_counters: None,
    }
}

#[test]
fn gui_support_preserves_zero_weight_pcm_events_rng_and_clocks() {
    let root = std::env::temp_dir().join(format!("conchordal-gui-support-{}", std::process::id()));
    let _cleanup = test_output_directory::TestOutputDirectory::new(root.clone());
    std::fs::create_dir_all(&root).unwrap();
    let script = root.join("scene.rhai");
    let source = r#"
seed(735);
place(sine().amp(0.02).sustain().leave_self_out(true), consonance(220, 880).count(2));
place(harmonic().amp(0.02).flow().cycles(3), at(330));
place(flora().amp(0.02).fade(0).sine(), consonance(220, 880));
wait(0.5);
RESEARCH_CONTROLS
place(sine().amp(0.02), consonance(220, 880).count(2));
wait(0.5);
"#;
    #[cfg(feature = "research")]
    let controls = "set_support_focus_preference(0); set_support_conflict_preference(0); set_related_novelty_preference(0); follow_harmonic_relations(0); follow_harmonic_continuation(0);";
    #[cfg(not(feature = "research"))]
    let controls = "";
    std::fs::write(&script, source.replace("RESEARCH_CONTROLS", controls)).unwrap();
    let mut baseline = None;
    for (case, gui, enabled) in [
        ("baseline", true, false),
        ("display", true, true),
        ("report-only", false, false),
    ] {
        let rows = Arc::new(Mutex::new(Vec::new()));
        let captured = rows.clone();
        let probe: OfflineBodyProbe = Box::new(move |state, start, _, pcm| {
            #[cfg(feature = "research")]
            {
                assert!(state.temporal.harmonic_relations.is_none());
                assert!(
                    !state
                        .current_landscape
                        .harmonic
                        .research
                        .support_weights
                        .active()
                );
            }
            if start >= 48_000 / 2 {
                assert_eq!(state.current_landscape.harmonic.support.is_some(), enabled);
                assert!(
                    state
                        .current_landscape
                        .ecology
                        .observations
                        .iter()
                        .filter(|s| s.owner.namespace == crate::life::owner::VOICE)
                        .filter_map(|s| s.perception.as_ref())
                        .all(|s| s.support.is_none())
                );
            }
            let voices: Vec<_> = state
                .pop
                .voices
                .iter()
                .map(|voice| {
                    use crate::life::phonation_engine::PhonationClock;
                    let clock = match &voice.phonation_engine.clock {
                        PhonationClock::None => "none".to_owned(),
                        PhonationClock::Coupling(c) => format!("{c:?}"),
                        PhonationClock::Participation(c) => format!(
                            "{:?}",
                            (
                                c.hop_frames,
                                c.policy.as_ref().map(|p| p.rng_clock_state_for_test())
                            )
                        ),
                        PhonationClock::Custom(_) => panic!("fixture cannot use a custom clock"),
                    };
                    serde_json::json!({
                        "id":voice.id(), "pitch_rng":voice.pitch_ctl.rng_state_for_test(),
                        "sway_rng":format!("{:?}", voice.phonation_engine.sway_rng),
                        "clock":clock,
                    })
                })
                .collect();
            captured.lock().unwrap().push((
                pcm.map(|bus| bus.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
                serde_json::json!({"tick":start, "frame":state.frame_idx,
                    "community_rng":state.pop.rng_state_for_test(), "voices":voices,
                    "flora_rng":state.pop.flora.iter().map(|f| f.rng_state_for_test()).collect::<Vec<_>>() }),
            ));
        });
        let (tx, rx) = bounded::<UiFrame>(UI_CHANNEL_CAPACITY);
        let receiver = thread::spawn(move || {
            let mut seen = false;
            for frame in rx {
                seen |= frame.landscape.harmonic.support.is_some();
            }
            seen
        });
        let report_path = root.join(format!("{case}.jsonl"));
        let mut opts = options(gui.then_some(tx));
        opts.offline_body_probe = Some(probe);
        opts.reporter = Some(JsonlReporter::create(report_path.to_str().unwrap()).unwrap());
        wiring::DISABLE_GUI_SUPPORT.set(!enabled);
        let wiring = wire_runtime(
            &AppConfig::default(),
            48_000,
            "GUI support".into(),
            compile_scenario_from_script(&script, Some(735)).unwrap(),
            Arc::new(AtomicBool::new(false)),
            opts,
        );
        wiring::DISABLE_GUI_SUPPORT.set(false);
        let wiring = wiring.unwrap();
        join_runtime(
            Some(wiring.worker_handle),
            [
                ("analysis", Some(wiring.analysis_handle)),
                ("listener", wiring.listener_analysis_handle),
            ],
        )
        .unwrap();
        assert_eq!(receiver.join().unwrap(), enabled);
        let records: Vec<serde_json::Value> = std::fs::read_to_string(report_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .filter(|r: &serde_json::Value| r["type"] != "hop_timing")
            .collect();
        assert!(!records.is_empty());
        let rows = Arc::try_unwrap(rows).unwrap().into_inner().unwrap();
        assert!(
            rows.iter()
                .any(|(pcm, _)| pcm.iter().flatten().any(|&v| v != 0))
        );
        if let Some((previous_rows, previous_records)) = &baseline {
            assert!(*previous_rows == rows, "PCM/RNG/clock mismatch: {case}");
            assert!(*previous_records == records, "event mismatch: {case}");
        } else {
            baseline = Some((rows, records));
        }
    }
}

#[test]
#[ignore = "GUI-4 paced ABBA acquisition requires the timing lock and L1 environment"]
fn gui_support_timing_acquisition() {
    let path = std::env::var("L1_SAMPLE").unwrap();
    let disabled = std::env::var("GUI4_SUPPORT").unwrap() == "off";
    let (tx, rx) = bounded::<UiFrame>(UI_CHANNEL_CAPACITY);
    let receiver = thread::spawn(move || {
        let mut supported = 0;
        let mut current = None;
        for frame in rx {
            if frame.landscape.harmonic.support.is_some() {
                supported += 1;
            }
            current = Some(frame);
        }
        std::hint::black_box(current);
        supported
    });
    let mut opts = options(Some(tx));
    opts.duration_sec = Some(12.0);
    opts.deterministic_analysis = false;
    wiring::DISABLE_GUI_SUPPORT.set(disabled);
    let wiring = wire_runtime(
        &AppConfig::default(),
        48_000,
        path.clone(),
        compile_scenario_from_script(Path::new(&path), Some(21)).unwrap(),
        Arc::new(AtomicBool::new(false)),
        opts,
    );
    wiring::DISABLE_GUI_SUPPORT.set(false);
    let wiring = wiring.unwrap();
    join_runtime(
        Some(wiring.worker_handle),
        [
            ("analysis", Some(wiring.analysis_handle)),
            ("listener", wiring.listener_analysis_handle),
        ],
    )
    .unwrap();
    assert_eq!(receiver.join().unwrap() > 0, !disabled);
}

/// Explicit acquisition: the instrument itself has no snapshot-file option.
#[test]
#[ignore = "WP-3 native DEMO-B1 display snapshot acquisition"]
fn capture_web_gui_frames() {
    use std::io::Write;
    let input = std::env::var("WP3_SCRIPT").expect("WP3_SCRIPT");
    let output = std::env::var("WP3_FRAMES").expect("WP3_FRAMES");
    let statistics = std::env::var("WP3_CAPTURE_STATS").ok();
    let (tx, rx) = bounded::<UiFrame>(UI_CHANNEL_CAPACITY);
    let exiting = Arc::new(AtomicBool::new(false));
    let stop = exiting.clone();
    let receiver = thread::spawn(move || {
        let mut out = std::io::BufWriter::new(std::fs::File::create(output).unwrap());
        let mut encoder = crate::viewdata::WebSnapshotEncoder::default();
        let mut count = 0;
        let mut rows = Vec::new();
        for frame in rx {
            let started = Instant::now();
            let snapshot = frame.web_snapshot();
            let projected = Instant::now();
            let bytes = encoder.encode(snapshot).unwrap();
            if statistics.is_some() {
                rows.push(
                    serde_json::json!({"time_sec":frame.meta.time_sec,"bytes":bytes.len(),
                    "projection_ms":(projected-started).as_secs_f64()*1000.,
                    "encode_ms":projected.elapsed().as_secs_f64()*1000.}),
                );
            }
            out.write_all(&(bytes.len() as u32).to_le_bytes()).unwrap();
            out.write_all(&bytes).unwrap();
            count += 1;
            if count == 512 {
                stop.store(true, Ordering::SeqCst);
            }
        }
        out.flush().unwrap();
        if let Some(path) = statistics {
            std::fs::write(path, serde_json::to_vec(&rows).unwrap()).unwrap();
        }
        count
    });
    let wiring = wire_runtime(
        &AppConfig::default(),
        48_000,
        "DEMO-B1".into(),
        compile_scenario_from_script(std::path::Path::new(&input), Some(21)).unwrap(),
        exiting,
        options(Some(tx)),
    )
    .unwrap();
    join_runtime(
        Some(wiring.worker_handle),
        [
            ("analysis", Some(wiring.analysis_handle)),
            ("listener", wiring.listener_analysis_handle),
        ],
    )
    .unwrap();
    let count = receiver.join().unwrap();
    println!("WP3 captured {count} GUI frames");
    assert!(count >= 200, "need hundreds of actual UI frames");
}
