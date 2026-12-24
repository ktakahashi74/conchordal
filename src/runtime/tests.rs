#[test]
fn participation_outcome_waits_for_actual_audio_and_keeps_gaps_unknown() {
    let prediction = super::ParticipationPrediction {
        issued_frame: 5,
        onset_frame: 11,
        forecast_observed_frame: 0,
        target_start_frame: 20,
        target_end_frame: 30,
        pred_continuation_habitat_band_energy: [0.4; 3],
    };
    let mut observer =
        crate::core::temporal_expectation::AcousticTemporalExpectation::new(1000).unwrap();
    let mut observations = Vec::new();
    observer.process(0, &[0.0; 30], |o| observations.push(o));
    assert!(super::participation_outcome(1, 1000, prediction, Some(observations[1])).is_none());
    let observed =
        super::participation_outcome(1, 1000, prediction, Some(observations[2])).unwrap();
    assert_eq!(observed.status, "observed");
    assert_eq!(observed.observed_habitat_band_energy, Some([0.0; 3]));
    let mut shifted = observations[2];
    shifted.start_frame += 1;
    shifted.end_frame += 1;
    let gap = super::participation_outcome(1, 1000, prediction, Some(shifted)).unwrap();
    assert_eq!(gap.status, "input_gap");
    assert_eq!(gap.observed_habitat_band_energy, None);
    let unfinished = super::participation_outcome(1, 1000, prediction, None).unwrap();
    assert_eq!(unfinished.status, "end_of_input");
    assert_eq!(unfinished.observed_habitat_band_energy, None);
}
use super::*;
use crate::core::harmonicity_kernel::{HarmonicityKernel, HarmonicityParams};
use crate::core::roughness_kernel::{KernelParams, RoughnessKernel};
use crate::core::timebase::Timebase;

#[test]
fn analysis_ok_truth_table() {
    assert!(analysis_ok(0, None, MAX_LANDSCAPE_LAG_FRAMES));
    assert!(analysis_ok(1, Some(0), MAX_LANDSCAPE_LAG_FRAMES));
    assert!(analysis_ok(10, Some(9), MAX_LANDSCAPE_LAG_FRAMES));
    assert!(!analysis_ok(10, Some(8), MAX_LANDSCAPE_LAG_FRAMES));
    assert!(!analysis_ok(10, None, MAX_LANDSCAPE_LAG_FRAMES));
}

#[test]
fn analysis_runtime_core_uses_config_values() {
    let mut config = AppConfig::default();
    config.analysis.nfft = 2048;
    config.analysis.hop_size = 256;
    config.analysis.tau_ms = 25.0;
    config.psychoacoustics.loudness_exp = 0.31;
    config.psychoacoustics.roughness_k = 0.2;
    config.psychoacoustics.consonance.field.kernel.a = 0.9;
    config.psychoacoustics.consonance.field.level.beta = 3.0;
    config.psychoacoustics.consonance.density.roughness_gain = 1.5;

    let core = build_analysis_runtime_core(&config, 44_100);

    assert!(core.lparams.habituation.enabled);
    assert_eq!(core.fs, 44_100.0);
    assert_eq!(core.hop, 256);
    assert!((core.hop_duration.as_secs_f32() - 256.0 / 44_100.0).abs() < 1e-9);
    assert_eq!(core.lparams.tau_ms, 25.0);
    assert_eq!(core.lparams.loudness_exp, 0.31);
    assert_eq!(core.lparams.roughness_k, 0.2);
    assert_eq!(core.lparams.consonance_kernel.a, 0.9);
    assert_eq!(core.lparams.consonance_representation.beta, 3.0);
    assert_eq!(core.lparams.consonance_density_roughness_gain, 1.5);
    assert_eq!(
        core.landscape.acoustic.space.n_bins(),
        core.geometry.space.n_bins()
    );
}

#[test]
#[cfg(feature = "research")]
fn footprint_only_wiring_leaves_observation_and_candidate_analysis_off() {
    use crate::config::{FootprintSource, TemporalOnsetComparisonConfig};
    let script = std::env::temp_dir().join(format!(
        "conchordal-footprint-only-{}-{}.rhai",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    ));
    std::fs::write(
        &script,
        r#"
seed(20261007);
let group = place(sine().amp(0.03).flow().cycles(3), at(440.0));
wait(0.08);
release(group);
wait(0.08);
"#,
    )
    .unwrap();
    for comparison in [
        None,
        Some(FootprintSource::Body),
        Some(FootprintSource::Proxy),
    ] {
        let mut config = AppConfig::default();
        config.analysis.nfft = 2048;
        config.dcc.coupling_strength = 0.0;
        config.temporal_onset_comparison =
            comparison.map(|footprint| TemporalOnsetComparisonConfig {
                footprint,
                ..Default::default()
            });
        config.validate().unwrap();
        let scenario = compile_scenario_from_script(&script, None).unwrap();
        assert_eq!(scenario.temporal_mode, crate::scenario::TemporalMode::Off);
        let saw_request = Arc::new(AtomicBool::new(false));
        let observed = Arc::clone(&saw_request);
        let probe: OfflineBodyProbe = Box::new(move |state, _, _, _| {
            assert!(state.schedule_renderer.body_capture.as_ref().is_none());
            assert!(state.temporal.observation.body_snapshot.is_none());
            assert!(
                state
                    .temporal
                    .observation
                    .temporal_frames
                    .iter()
                    .all(|frame| frame.received_frames == 0)
            );
            assert_eq!(
                state.temporal.onset.footprint_worker().is_some(),
                comparison.is_some()
            );
            if let Some(worker) = state.temporal.onset.footprint_worker()
                && worker.stats.footprint_requested > 0
            {
                observed.store(true, Ordering::Relaxed);
            }
        });
        let wiring = wire_runtime(
            &config,
            config.audio.sample_rate,
            "footprint only".into(),
            scenario,
            Arc::new(AtomicBool::new(false)),
            WiringOptions {
                score: None,
                end_request: Arc::new(AtomicBool::new(false)),
                duration_sec: None,
                offline_body_probe: Some(probe),
                #[cfg(test)]
                #[cfg(test)]
                raw_t2_delay: Duration::ZERO,
                ui_tx: None,
                listener_forced: false,
                wait_user_exit: false,
                start_playing: true,
                audio_prod: None,
                pcm_output: PcmOutput::Disabled,
                reporter: None,
                deterministic_analysis: true,
                deterministic_footprints: true,
                guard_meter: None,
                underrun_frames: None,
                reserve_runtime_ids_through: 0,
                profile: None,
                telemetry: false,
                audio_counters: None,
            },
        )
        .unwrap();
        assert!(wiring.listener_analysis_handle.is_none());
        join_thread("worker", wiring.worker_handle)
            .unwrap()
            .unwrap();
        join_thread("analysis", wiring.analysis_handle).unwrap();
        assert_eq!(saw_request.load(Ordering::Relaxed), comparison.is_some());
    }
    std::fs::remove_file(script).unwrap();
}

#[test]
fn instrument_ring_wiring_retains_tails_and_gui_waits_after_finish() {
    use ringbuf::traits::{Consumer, Split};
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "conchordal-instrument-renderer-{}-{stamp}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).unwrap();
    for wait_user_exit in [false, true] {
        #[cfg(feature = "research")]
        let mut native_hops = Vec::new();
        for body in ["sine", "harmonic", "modal"] {
            #[cfg(feature = "profile-alloc")]
            #[cfg(feature = "research")]
            let mut legacy_counts = Vec::new();
            for prototype in [
                false,
                #[cfg(feature = "research")]
                true,
            ] {
                let script = dir.join(format!("scenario-{prototype}.rhai"));
                std::fs::write(&script, format!(
                    "let a = place({body}().sustain().anchor().amp(0.05).adsr(0.01, 0.0, 1.0, 0.01), at(220.0));\nwait(0.1);\nrelease(a);\nwait(0.03);\n"
                )).unwrap();
                let mut config = AppConfig {
                    #[cfg(feature = "research")]
                    render_prototype: prototype,
                    ..Default::default()
                };
                config.analysis.nfft = 2048;
                config.dcc.coupling_strength = 0.0;
                let scenario = compile_scenario_from_script(&script, Some(73)).unwrap();
                let stop = Arc::new(AtomicBool::new(false));
                let consume_stop = Arc::clone(&stop);
                let (prod, mut cons) = ringbuf::HeapRb::<f32>::new(2048).split();
                let consumer = thread::spawn(move || {
                    let mut scratch = [0.0_f32; 512];
                    let mut peak = 0.0_f32;
                    loop {
                        let count = cons.pop_slice(&mut scratch);
                        for &sample in &scratch[..count] {
                            assert!(sample.is_finite());
                            peak = peak.max(sample.abs());
                        }
                        if count == 0 && consume_stop.load(Ordering::SeqCst) {
                            return peak;
                        }
                        thread::yield_now();
                    }
                });
                let profile_path = dir.join("profile.json");
                let profile = RunProfile::create(
                    profile_path.to_str().unwrap(),
                    73,
                    false,
                    0.0,
                    wait_user_exit,
                    48_000,
                    512,
                    None,
                )
                .unwrap();
                let probe: OfflineBodyProbe = Box::new(move |state, _, _, _| {
                    #[cfg(feature = "research")]
                    assert_eq!(state.schedule_renderer.phase3_enabled(), prototype);
                    // Exclude wall-clock UI publication from the allocation control.
                    state.ui.last_ui_update = Instant::now();
                });
                let (ui_tx, ui_rx) = bounded(UI_CHANNEL_CAPACITY);
                let wiring = wire_runtime(
                    &config,
                    48_000,
                    "instrument renderer".into(),
                    scenario,
                    Arc::clone(&stop),
                    WiringOptions {
                        score: None,
                        end_request: Arc::new(AtomicBool::new(false)),
                        duration_sec: None,
                        offline_body_probe: Some(probe),
                        #[cfg(test)]
                        #[cfg(test)]
                        raw_t2_delay: Duration::ZERO,
                        ui_tx: Some(ui_tx),
                        listener_forced: wait_user_exit,
                        wait_user_exit,
                        start_playing: true,
                        audio_prod: Some(prod),
                        pcm_output: PcmOutput::Disabled,
                        reporter: None,
                        deterministic_analysis: true,
                        deterministic_footprints: false,
                        guard_meter: None,
                        underrun_frames: None,
                        reserve_runtime_ids_through: 0,
                        profile: Some(profile),
                        telemetry: false,
                        audio_counters: None,
                    },
                )
                .unwrap();
                loop {
                    let frame = ui_rx.recv_timeout(Duration::from_secs(30)).unwrap();
                    if frame.meta.playback_state == PlaybackState::Finished {
                        break;
                    }
                }
                if wait_user_exit {
                    assert!(!wiring.worker_handle.is_finished());
                    stop.store(true, Ordering::SeqCst);
                }
                join_thread("worker", wiring.worker_handle)
                    .unwrap()
                    .unwrap();
                join_thread("analysis", wiring.analysis_handle).unwrap();
                if let Some(handle) = wiring.listener_analysis_handle {
                    join_thread("listener", handle).unwrap();
                }
                assert!(consumer.join().unwrap() > 0.0);
                let profile: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&profile_path).unwrap()).unwrap();
                let hops = profile["hops"].as_array().unwrap();
                assert!(!hops.is_empty());
                #[cfg(feature = "research")]
                if prototype {
                    native_hops.push(hops.len());
                }
                #[cfg(feature = "profile-alloc")]
                {
                    let counts: Vec<_> = hops
                        .iter()
                        .filter(|h| (0.02..0.08).contains(&h["time_sec"].as_f64().unwrap()))
                        .map(|h| {
                            (
                                h["worker_allocations"]["count"].as_u64().unwrap(),
                                h["worker_allocations"]["bytes"].as_u64().unwrap(),
                            )
                        })
                        .collect();
                    assert!(!counts.is_empty());
                    #[cfg(feature = "research")]
                    if prototype {
                        assert_eq!(counts, legacy_counts, "{body} GUI={wait_user_exit}");
                        println!(
                            "INSTRUMENT_ALLOC body={body} GUI={wait_user_exit} quiet_hops={} counts={counts:?}",
                            counts.len()
                        );
                    } else {
                        legacy_counts = counts;
                    }
                }
            }
        }
        #[cfg(feature = "research")]
        assert!(native_hops[2] > native_hops[0] && native_hops[2] > native_hops[1]);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

fn build_test_params(space: &Log2Space) -> LandscapeParams {
    LandscapeParams {
        fs: 48_000.0,
        roughness_kernel: RoughnessKernel::new(KernelParams::default(), 0.005),
        harmonicity_kernel: HarmonicityKernel::new(space, HarmonicityParams::default()),
        consonance_kernel: ConsonanceKernel::default(),
        consonance_representation: ConsonanceRepresentationParams::default(),
        consonance_density_roughness_gain: 1.0,
        roughness_aversion: 1.0,
        harmonicity_preference: 1.0,
        habituation: crate::core::habituation::HabituationParams::default(),
        loudness_exp: 1.0,
        ref_power: 1.0,
        tau_ms: 1.0,
        roughness_k: 1.0,
        roughness_ref_f0_hz: 1000.0,
        roughness_ref_sep_erb: 0.25,
        roughness_ref_mass_split: 0.5,
        roughness_ref_eps: 1e-12,
    }
}

#[test]
fn scenario_dispatch_after_ten_minutes_uses_audio_frame_time() {
    let fs = 48_000.0;
    let hop = 512;
    let timebase = Timebase { fs, hop };
    let cfg = WorkerConfig {
        felt: Default::default(),
        end_request: Arc::new(AtomicBool::new(false)),
        duration_tick: None,
        #[cfg(feature = "research")]
        harmonic_relations: None,
        render_prototype: Default::default(),
        temporal_config: Default::default(),
        onset: Default::default(),
        scenario_name: "clock regression".into(),
        output_gain: 1.0,
        wait_user_exit: false,
        start_flag: Arc::new(AtomicBool::new(true)),
        exiting: Arc::new(AtomicBool::new(false)),
        scaffold: Default::default(),
        harmonic_rhythm: 0,
        meter_shaping: Default::default(),
        guard_meter: None,
        underrun_frames: None,
        telemetry: false,
        audio_counters: None,
        dcc_coupler: DccCoupler::new(Default::default()),
        hop,
        hop_duration: Duration::from_secs_f64(hop as f64 / fs as f64),
        fs,
        deterministic_analysis: true,
    };
    let scenario = crate::scenario::Scenario {
        #[cfg(feature = "research")]
        research: Default::default(),

        temporal_mode: crate::scenario::TemporalMode::Off,
        seed: 1,
        output_gain_db: 0.0,
        room: None,
        room_kind: None,
        sites: Vec::new(),
        output_gain_position: None,
        control_update_mode: Default::default(),
        scaffold: Default::default(),
        harmonic_rhythm: 0,

        meter_shaping: Default::default(),
        score_end_sec: None,
        scene_markers: Vec::new(),
        events: vec![crate::scenario::TimedEvent {
            time: 605.0,
            order: 0,
            actions: vec![Action::Finish],
        }],
        end: crate::scenario::ScenarioEnd::Finite {
            duration_sec: 605.0,
        },
    };
    let space = Log2Space::new(200.0, 4_000.0, 12);
    let mut state = WorkerState::new(
        Community::new(timebase),
        Conductor::from_scenario(scenario, timebase),
        Landscape::new(space.clone()),
        build_test_params(&space),
        DorsalStream::new(fs),
        None,
        &cfg,
    );
    for frame in [56_680, 56_718, 56_719] {
        state.frame_idx = frame;
        let now_tick = timebase.frame_start_tick(frame);
        state.generator_model.advance_to(now_tick);
        advance_population(&mut state, &cfg, now_tick, ListenerPressure::default());
        assert_eq!(state.pop.abort_requested, frame == 56_719);
        assert_eq!(state.lifecycle.finish_begun(), frame == 56_719);
    }
}

#[test]
fn explicitly_disabled_habituation_preserves_base_view_bits() {
    let config: AppConfig =
        toml::from_str("[psychoacoustics.habituation]\nenabled = false\n").unwrap();
    let mut core = build_analysis_runtime_core(&config, 48_000);
    assert!(!core.lparams.habituation.enabled);
    let mut hab = crate::core::habituation::HabituationField::new(
        &core.lparams.habituation,
        core.lparams.consonance_representation.theta,
        core.landscape.acoustic.space.n_bins(),
    );
    for hop in 0..3 {
        for i in 0..core.landscape.acoustic.space.n_bins() {
            core.landscape.acoustic.harmonicity01[i] = ((i + hop) % 7) as f32 / 7.0;
            core.landscape.acoustic.roughness01[i] = ((i + hop) % 11) as f32 / 11.0;
            core.landscape.acoustic.subjective_intensity[i] = 0.25;
        }
        core.landscape.recompute_consonance(&core.lparams);
        drive_and_apply_habituation(
            &mut core.landscape,
            &mut hab,
            &core.lparams,
            core.hop as f32 / core.fs,
        );
        for (base, effective) in [
            (
                &core.landscape.acoustic.consonance_field_score,
                &core.landscape.acoustic.consonance_field_score_eff,
            ),
            (
                &core.landscape.acoustic.consonance_field_level,
                &core.landscape.acoustic.consonance_field_level_eff,
            ),
            (
                &core.landscape.acoustic.consonance_density_mass,
                &core.landscape.acoustic.consonance_density_mass_eff,
            ),
        ] {
            assert!(
                base.iter()
                    .zip(effective)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        assert!(hab.state().iter().all(|h| h.to_bits() == 0.0f32.to_bits()));
    }
}

#[test]
fn listener_memory_is_independent_of_receive_batching() {
    let space = Log2Space::new(200.0, 4_000.0, 12);
    let mut params = build_test_params(&space);
    params.habituation.enabled = true;
    params.habituation.satiation_sec = 0.5;
    params.habituation.recovery_sec = 1.0;
    let timebase = Timebase {
        fs: params.fs,
        hop: 4_800,
    };
    let mut outcomes = Vec::new();
    for batch_size in [1, 3, 24] {
        let mut listener = ListenerTwin::with_sample_rate(params.fs, Default::default());
        let mut hab = crate::core::habituation::HabituationField::new(
            &params.habituation,
            params.consonance_representation.theta,
            space.n_bins(),
        );
        let (tx, rx) = bounded(batch_size);
        let mut last_frame = None;
        let mut last_state = None;
        for start in (0..24).step_by(batch_size) {
            let end = (start + batch_size).min(24);
            for frame_id in start..end {
                let mut frame = Landscape::new(space.clone());
                if frame_id < 18 {
                    frame.acoustic.subjective_intensity[10] = 1.0;
                    frame.acoustic.harmonicity[10] = 10.0;
                }
                tx.send((frame_id as u64, Some(frame))).unwrap();
            }
            let (update, disconnected) = observe_listener_analysis_results(
                Some(&rx),
                &mut listener,
                &params,
                &mut hab,
                timebase,
                end as u64,
                0,
                &mut last_frame,
            );
            assert!(!disconnected);
            let state = update.unwrap().unwrap();
            assert_eq!(state.analysis_frame_id, end as u64 - 1);
            last_state = Some(state);
        }
        let retained = hab.state().to_vec();
        assert!(retained.iter().any(|&value| value > 0.0));
        let (update, _) = observe_listener_analysis_results(
            Some(&rx),
            &mut listener,
            &params,
            &mut hab,
            timebase,
            25,
            0,
            &mut last_frame,
        );
        assert!(update.is_none());
        assert_eq!(hab.state(), retained);
        let state = last_state.unwrap();
        outcomes.push((retained, state.stability_level, state.static_pull_level));
    }
    assert_eq!(outcomes[0], outcomes[1]);
    assert_eq!(outcomes[0], outcomes[2]);
}

#[test]
fn listener_analysis_gap_clears_state_instead_of_reusing_prior_pressure() {
    let space = Log2Space::new(200.0, 4_000.0, 12);
    let params = build_test_params(&space);
    let mut listener = ListenerTwin::with_sample_rate(params.fs, Default::default());
    let mut hab = crate::core::habituation::HabituationField::new(
        &params.habituation,
        params.consonance_representation.theta,
        space.n_bins(),
    );
    let timebase = Timebase {
        fs: params.fs,
        hop: 128,
    };
    let mut last_frame = Some(0);
    let (tx, rx) = bounded(2);
    let coupler = DccCoupler::new(crate::config::DccConfig {
        coupling_strength: 0.25,
        max_temperature_bonus: 0.1,
    });
    let mut evidence = Landscape::new(space.clone());
    evidence.acoustic.subjective_intensity[2] = 1.0;
    evidence.acoustic.harmonicity[3] = 10.0;
    tx.send((1, Some(evidence.clone()))).unwrap();
    let (update, _) = observe_listener_analysis_results(
        Some(&rx),
        &mut listener,
        &params,
        &mut hab,
        timebase,
        2,
        0,
        &mut last_frame,
    );
    let mut current = update.expect("initial evidence update");
    let initial_pressure = coupler.pressure(current);
    assert!(initial_pressure.temperature_bonus > 0.0);
    tx.send((3, None)).unwrap();
    let (update, disconnected) = observe_listener_analysis_results(
        Some(&rx),
        &mut listener,
        &params,
        &mut hab,
        timebase,
        4,
        0,
        &mut last_frame,
    );
    assert!(
        matches!(update, Some(None)),
        "a gap must invalidate the previous observation"
    );
    assert!(!disconnected);
    assert!(last_frame.is_none());
    current = update.unwrap();
    assert_eq!(coupler.pressure(current), ListenerPressure::default());
    let (update, _) = observe_listener_analysis_results(
        Some(&rx),
        &mut listener,
        &params,
        &mut hab,
        timebase,
        5,
        0,
        &mut last_frame,
    );
    assert!(
        update.is_none(),
        "an empty queue is distinct from invalidation"
    );
    assert_eq!(coupler.pressure(current), ListenerPressure::default());
    tx.send((4, Some(Landscape::new(space)))).unwrap();
    let (update, _) = observe_listener_analysis_results(
        Some(&rx),
        &mut listener,
        &params,
        &mut hab,
        timebase,
        6,
        5,
        &mut last_frame,
    );
    assert!(
        update.is_none(),
        "late pre-gap results must not restore pressure"
    );
    assert!(last_frame.is_none());
    assert_eq!(coupler.pressure(current), ListenerPressure::default());
    tx.send((5, Some(evidence))).unwrap();
    let (update, _) = observe_listener_analysis_results(
        Some(&rx),
        &mut listener,
        &params,
        &mut hab,
        timebase,
        6,
        5,
        &mut last_frame,
    );
    current = update.expect("post-gap evidence update");
    assert_eq!(last_frame, Some(5));
    assert_eq!(coupler.pressure(current), initial_pressure);
}

#[test]
fn pending_update_does_not_panic_when_analysis_channel_is_disconnected() {
    let space = Log2Space::new(80.0, 2_000.0, 96);
    let mut params = build_test_params(&space);
    let mut landscape = Landscape::new(space);
    let mut pop = Community::new(Timebase {
        fs: 48_000.0,
        hop: 256,
    });

    pop.apply_action(
        Action::UpdateLandscape {
            update: LandscapeUpdate {
                roughness_aversion: Some(2.0),
                ..Default::default()
            },
        },
        &landscape,
    );

    let (analysis_update_tx, analysis_update_rx) = bounded::<LandscapeUpdate>(1);
    drop(analysis_update_rx);
    let changed = apply_pending_landscape_update(
        &mut pop,
        &mut params,
        &mut landscape,
        &analysis_update_tx,
        None,
    );
    assert!(changed);
}

#[test]
fn roughness_aversion_update_reaches_kernel_and_fields_without_touching_sensation() {
    let space = Log2Space::new(80.0, 2_000.0, 96);
    let mut params = build_test_params(&space);
    let mut landscape = Landscape::new(space);
    let n = landscape.acoustic.roughness01.len();
    landscape.acoustic.harmonicity = vec![0.6; n];
    landscape.acoustic.roughness01 = vec![0.5; n];
    landscape.recompute_consonance(&params);
    let r01_before = landscape.acoustic.roughness01.clone();
    let h01_before = landscape.acoustic.harmonicity01.clone();
    let score_before = landscape.acoustic.consonance_field_score[0];
    let mut pop = Community::new(Timebase {
        fs: 48_000.0,
        hop: 256,
    });
    let (tx, rx) = bounded::<LandscapeUpdate>(4);

    pop.apply_action(
        Action::UpdateLandscape {
            update: LandscapeUpdate {
                roughness_aversion: Some(0.0),
                ..Default::default()
            },
        },
        &landscape,
    );
    assert!(apply_pending_landscape_update(
        &mut pop,
        &mut params,
        &mut landscape,
        &tx,
        None,
    ));

    assert_eq!(params.roughness_aversion, 0.0);
    assert_eq!(
        rx.try_recv()
            .expect("forwarded to analysis")
            .roughness_aversion,
        Some(0.0)
    );
    let kernel = params.consonance_field_kernel();
    assert_eq!(
        landscape.acoustic.consonance_kernel.b.to_bits(),
        kernel.b.to_bits()
    );
    assert_eq!(
        landscape.acoustic.consonance_kernel.c.to_bits(),
        kernel.c.to_bits()
    );
    assert_eq!(landscape.acoustic.roughness01, r01_before);
    assert_eq!(landscape.acoustic.harmonicity01, h01_before);
    assert_ne!(landscape.acoustic.consonance_field_score[0], score_before);
}

#[test]
fn harmonicity_preference_update_reaches_kernel_and_fields_without_touching_sensation() {
    let space = Log2Space::new(80.0, 2_000.0, 96);
    let mut params = build_test_params(&space);
    let mut landscape = Landscape::new(space);
    landscape.acoustic.harmonicity.fill(0.6);
    landscape.acoustic.roughness01.fill(0.2);
    landscape.recompute_consonance(&params);
    let h_before = landscape.acoustic.harmonicity01.clone();
    let r_before = landscape.acoustic.roughness01.clone();
    let score_before = landscape.acoustic.consonance_field_score[0];
    let mut pop = Community::new(Timebase {
        fs: 48_000.0,
        hop: 256,
    });
    let (tx, rx) = bounded::<LandscapeUpdate>(4);
    let (listener_tx, listener_rx) = bounded::<LandscapeUpdate>(4);
    // Both setters at one cursor must survive merging and both must be applied.
    pop.apply_action(Action::SetHarmonicityPreference { value: 0.0 }, &landscape);
    pop.apply_action(Action::SetRoughnessAversion { value: 2.0 }, &landscape);
    assert!(apply_pending_landscape_update(
        &mut pop,
        &mut params,
        &mut landscape,
        &tx,
        Some((&listener_tx, &mut None, true)),
    ));
    assert_eq!(params.harmonicity_preference, 0.0);
    assert_eq!(params.roughness_aversion, 2.0);
    for update in [rx.try_recv().unwrap(), listener_rx.try_recv().unwrap()] {
        assert_eq!(update.harmonicity_preference, Some(0.0));
        assert_eq!(update.roughness_aversion, Some(2.0));
    }
    let kernel = params.consonance_field_kernel();
    assert_eq!(
        landscape.acoustic.consonance_kernel.a.to_bits(),
        kernel.a.to_bits()
    );
    assert_eq!(
        landscape.acoustic.consonance_field_score[0].to_bits(),
        kernel.score(0.6, 0.2).to_bits()
    );
    assert_eq!(
        landscape.acoustic.consonance_field_level[0].to_bits(),
        params
            .consonance_representation
            .level(kernel.score(0.6, 0.2))
            .to_bits()
    );
    assert_eq!(
        landscape.acoustic.consonance_density_mass[0].to_bits(),
        0.6_f32.to_bits()
    );
    assert_ne!(landscape.acoustic.consonance_field_score[0], score_before);
    assert!(
        landscape
            .acoustic
            .harmonicity01
            .iter()
            .zip(h_before)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert!(
        landscape
            .acoustic
            .roughness01
            .iter()
            .zip(r_before)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );

    // A harmonicity-only UpdateLandscape must also trigger revaluation.
    pop.apply_action(
        Action::UpdateLandscape {
            update: LandscapeUpdate {
                harmonicity_preference: Some(2.0),
                ..Default::default()
            },
        },
        &landscape,
    );
    assert!(apply_pending_landscape_update(
        &mut pop,
        &mut params,
        &mut landscape,
        &tx,
        None,
    ));
    assert_eq!(landscape.acoustic.consonance_kernel.a, 2.0);
    assert_eq!(rx.try_recv().unwrap().harmonicity_preference, Some(2.0));
}

#[test]
fn pcm_loo_late_scenario_patch_keeps_history_from_birth() {
    let dir = std::env::temp_dir().join(format!(
        "conchordal-loo-late-patch-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    ));
    let _output = test_output_directory::TestOutputDirectory::new(dir.clone());
    let script = dir.join("scenario.rhai");
    std::fs::write(
        &script,
        r#"
let own = place(sine().sustain().anchor().amp(0.1)
    .adsr(0.001, 0.0, 1.0, 0.01).leave_self_out(false), at(440.0));
let other = place(sine().sustain().anchor().amp(0.06)
    .adsr(0.001, 0.0, 1.0, 0.01), at(660.0));
wait(0.08);
own.leave_self_out(true);
wait(0.08);
release(own);
release(other);
wait(0.03);
"#,
    )
    .unwrap();
    let mut config = AppConfig::default();
    config.analysis.nfft = 2048;
    config.dcc.coupling_strength = 0.0;
    config.psychoacoustics.habituation.enabled = false;
    let scenario = compile_scenario_from_script(&script, Some(21)).unwrap();
    let (enable_time, population) = scenario
        .events
        .iter()
        .find_map(|event| {
            event.actions.iter().find_map(|action| match action {
                Action::UpdatePopulation {
                    population_id,
                    patch,
                } if patch.leave_self_out == Some(true) => Some((event.time, *population_id)),
                _ => None,
            })
        })
        .unwrap();
    let core = build_analysis_runtime_core(&config, config.audio.sample_rate);
    let mut reference = AnalysisStream::new(core.lparams.clone(), core.geometry);
    let mut previous: Option<Landscape> = None;
    let counts = Arc::new(std::sync::Mutex::new([0_usize; 2]));
    let observed = counts.clone();
    let probe: OfflineBodyProbe = Box::new(move |state, tick, _, audio| {
        let Some(voice) = state
            .pop
            .voices
            .iter()
            .find(|voice| voice.metadata.population_id == population)
        else {
            return;
        };
        let enabled = voice.base_control.pitch.leave_self_out;
        assert_eq!(enabled, tick as f64 / 48_000.0 >= enable_time);
        let source = state
            .schedule_renderer
            .loo_pcm
            .iter()
            .find(|source| {
                source.owner == crate::life::owner::voice(voice.id(), voice.metadata.generation)
            })
            .expect("a future self-exclusion consumer must be captured from birth");
        if let Some(expected) = &previous {
            assert_eq!(
                state.listener.last_analysis_frame,
                Some(state.frame_idx - 1)
            );
            assert_eq!(state.current_landscape.ecology.observations.len(), 1);
            let actual = state
                .current_landscape
                .ecology
                .observation(source.owner)
                .and_then(|o| o.perception.as_ref())
                .expect("the observation belongs to the captured source");
            assert_eq!(actual.h_scan, expected.acoustic.harmonicity01);
            assert_eq!(actual.r_scan, expected.acoustic.roughness01);
            assert_eq!(
                &*actual.score_scan,
                &expected.acoustic.consonance_field_score
            );
            observed.lock().unwrap()[usize::from(enabled)] += 1;
        }
        let removed: Vec<_> = audio[0]
            .iter()
            .zip(&source.habitat)
            .map(|(mix, own)| mix - own)
            .collect();
        let mut expected = reference.process(&removed).clone();
        expected.recompute_consonance(&core.lparams);
        assert!(expected.acoustic.harmonicity01.iter().any(|h| *h > 0.));
        previous = Some(expected);
    });
    let wiring = wire_runtime(
        &config,
        config.audio.sample_rate,
        "late self-exclusion".into(),
        scenario,
        Arc::new(AtomicBool::new(false)),
        WiringOptions {
            score: None,
            end_request: Arc::new(AtomicBool::new(false)),
            duration_sec: None,
            offline_body_probe: Some(probe),
            #[cfg(test)]
            raw_t2_delay: Duration::ZERO,
            ui_tx: None,
            listener_forced: false,
            wait_user_exit: false,
            start_playing: true,
            audio_prod: None,
            pcm_output: PcmOutput::Disabled,
            reporter: None,
            deterministic_analysis: true,
            deterministic_footprints: true,
            guard_meter: None,
            underrun_frames: None,
            reserve_runtime_ids_through: 0,
            profile: None,
            telemetry: false,
            audio_counters: None,
        },
    )
    .unwrap();
    join_thread("worker", wiring.worker_handle)
        .unwrap()
        .unwrap();
    join_thread("analysis", wiring.analysis_handle).unwrap();
    assert!(wiring.listener_analysis_handle.is_none());
    let counts = counts.lock().unwrap();
    assert!(
        counts[0] > 0 && counts[1] > 0,
        "both sides of the patch must be checked"
    );
}

#[test]
fn unified_habitat_meter_publishes_the_same_beat_to_voice_and_flora() {
    #[cfg(feature = "research")]
    let modes = [false, true];
    #[cfg(not(feature = "research"))]
    let modes = [false];
    for _continuous in modes {
        let fs = 48_000.0;
        let hop = 512;
        let timebase = Timebase { fs, hop };
        let cfg = WorkerConfig {
            felt: Default::default(),
            end_request: Arc::new(AtomicBool::new(false)),
            duration_tick: None,
            #[cfg(feature = "research")]
            harmonic_relations: None,
            render_prototype: Default::default(),
            temporal_config: super::temporal_ports::TemporalConfig::from_enabled(_continuous),
            onset: Default::default(),
            scenario_name: "clock regression".into(),
            output_gain: 1.0,
            wait_user_exit: false,
            start_flag: Arc::new(AtomicBool::new(true)),
            exiting: Arc::new(AtomicBool::new(false)),
            scaffold: Default::default(),
            harmonic_rhythm: 0,
            meter_shaping: Default::default(),
            guard_meter: None,
            underrun_frames: None,
            telemetry: false,
            audio_counters: None,
            dcc_coupler: DccCoupler::new(Default::default()),
            hop,
            hop_duration: Duration::from_secs_f64(hop as f64 / fs as f64),
            fs,
            deterministic_analysis: true,
        };
        let scenario = crate::scenario::Scenario {
            #[cfg(feature = "research")]
            research: Default::default(),

            temporal_mode: crate::scenario::TemporalMode::Off,
            seed: 1,
            output_gain_db: 0.0,
            room: None,
            room_kind: None,
            sites: Vec::new(),
            output_gain_position: None,
            control_update_mode: Default::default(),
            scaffold: Default::default(),
            harmonic_rhythm: 0,

            meter_shaping: Default::default(),
            score_end_sec: None,
            scene_markers: Vec::new(),
            events: vec![crate::scenario::TimedEvent {
                time: 605.0,
                order: 0,
                actions: vec![Action::Finish],
            }],
            end: crate::scenario::ScenarioEnd::Finite {
                duration_sec: 605.0,
            },
        };
        let space = Log2Space::new(200.0, 4_000.0, 12);
        let state = WorkerState::new(
            Community::new(timebase),
            Conductor::from_scenario(scenario, timebase),
            Landscape::new(space.clone()),
            build_test_params(&space),
            DorsalStream::new(fs),
            None,
            &cfg,
        );

        #[cfg(feature = "research")]
        let make_channels = |inbox| super::temporal_ports::TemporalChannels {
            t2_inbox: inbox,
            temporal_snapshots: [None, None],
        };
        let mut state = state;
        #[cfg(feature = "research")]
        let (output, inbox) = crate::temporal_cognition::t2::runtime_input::channel(48000, 512);
        #[cfg(feature = "research")]
        let mut input = crate::temporal_cognition::t2::runtime_input::Input::new(
            48000,
            512,
            _continuous.then_some(output),
        )
        .unwrap();
        #[cfg(feature = "research")]
        let mut channels = make_channels(_continuous.then_some(inbox));
        #[cfg(not(feature = "research"))]
        let mut channels = Default::default();
        let mut pcm = [0.; 512];
        let mut confirmed = false;
        for frame in 0..1000 {
            for (i, x) in pcm.iter_mut().enumerate() {
                let sample = frame * 512 + i as u64;
                let beat = sample % 24000;
                *x = if beat < 2400 {
                    0.15 * (-(beat as f32) / 700.).exp()
                        * (sample as f32 * std::f32::consts::TAU * 440. / 48000.).sin()
                } else {
                    0.
                };
            }
            #[cfg(feature = "research")]
            if _continuous {
                input.observe(frame, &pcm);
            }
            state.frame_idx = frame;
            drive_habitat_meter(&mut state, &cfg, &mut channels, &pcm);
            let acoustic = state.temporal.habitat_rhythm;
            let voice = state.current_landscape.rhythm;
            assert_eq!(
                serde_json::to_value(acoustic.state.beat).unwrap(),
                serde_json::to_value(voice.beat).unwrap()
            );
            assert_eq!(voice.subdivision.confidence, acoustic.state.beat.confidence);
            assert_eq!(acoustic.observed_end, Some((frame + 1) * 512));
            confirmed |= acoustic.state.beat.confidence > 0.;
        }
        assert!(
            confirmed,
            "the acoustic input must produce supported opportunities"
        );
    }
}

#[test]
fn realtime_listener_update_does_not_block_on_a_full_queue() {
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    // Pre-fix this blocks forever, so the work runs on its own thread with a deadline.
    thread::spawn(move || {
        let fs = 48_000.0;
        let hop = 512;
        let timebase = Timebase { fs, hop };
        let cfg = WorkerConfig {
            felt: Default::default(),
            end_request: Arc::new(AtomicBool::new(false)),
            duration_tick: None,
            #[cfg(feature = "research")]
            harmonic_relations: None,
            render_prototype: Default::default(),
            temporal_config: Default::default(),
            onset: Default::default(),
            scenario_name: "listener update".into(),
            output_gain: 1.0,
            wait_user_exit: false,
            start_flag: Arc::new(AtomicBool::new(true)),
            exiting: Arc::new(AtomicBool::new(false)),
            scaffold: Default::default(),
            harmonic_rhythm: 0,
            meter_shaping: Default::default(),
            guard_meter: None,
            underrun_frames: None,
            telemetry: false,
            audio_counters: None,
            dcc_coupler: DccCoupler::new(Default::default()),
            hop,
            hop_duration: Duration::from_secs_f64(hop as f64 / fs as f64),
            fs,
            deterministic_analysis: false,
        };
        let scenario = crate::scenario::Scenario {
            #[cfg(feature = "research")]
            research: Default::default(),

            temporal_mode: crate::scenario::TemporalMode::Off,
            seed: 1,
            output_gain_db: 0.0,
            room: None,
            room_kind: None,
            sites: Vec::new(),
            output_gain_position: None,
            control_update_mode: Default::default(),
            scaffold: Default::default(),
            harmonic_rhythm: 0,

            meter_shaping: Default::default(),
            score_end_sec: None,
            scene_markers: Vec::new(),
            events: Vec::new(),
            end: crate::scenario::ScenarioEnd::Finite { duration_sec: 1.0 },
        };
        let space = Log2Space::new(200.0, 4_000.0, 12);
        let mut state = WorkerState::new(
            Community::new(timebase),
            Conductor::from_scenario(scenario, timebase),
            Landscape::new(space.clone()),
            build_test_params(&space),
            DorsalStream::new(fs),
            None,
            &cfg,
        );
        let (listener_tx, listener_rx) = bounded::<LandscapeUpdate>(1);
        listener_tx.send(LandscapeUpdate::default()).unwrap();
        let channels = WorkerChannels {
            observation: Default::default(),
            ui_tx: None,
            audio_prod: None,
            pcm_output: PcmOutput::Disabled,
            audio_to_analysis_tx: None,
            analysis_result_rx: bounded(1).1,
            analysis_update_tx: bounded(1).0,
            presentation_to_listener_tx: None,
            listener_result_rx: None,
            listener_analysis_update_tx: Some(listener_tx),
        };
        for update in [
            LandscapeUpdate {
                roughness_aversion: Some(0.5),
                ..Default::default()
            },
            LandscapeUpdate {
                harmonicity_preference: Some(0.25),
                ..Default::default()
            },
        ] {
            state
                .pop
                .apply_action(Action::UpdateLandscape { update }, &state.current_landscape);
            apply_landscape_updates(&mut state, &channels, &cfg, false, 0);
        }
        assert_eq!(listener_rx.len(), 1);
        assert!(listener_rx.recv().unwrap().roughness_aversion.is_none());
        apply_landscape_updates(&mut state, &channels, &cfg, false, 0);
        let merged = listener_rx.try_recv().unwrap();
        assert_eq!(
            (merged.roughness_aversion, merged.harmonicity_preference),
            (Some(0.5), Some(0.25))
        );
        done_tx.send(()).unwrap();
    });
    done_rx
        .recv_timeout(Duration::from_secs(60))
        .expect("real-time listener update blocked or failed");
}

#[test]
fn runtime_filters_self_sound_without_offline_body_probe() {
    let script = r#"
        seed(21);
        let drone = place(sine().sustain().anchor().amp(0.05), at(220.0));
        let actor = place(sine().entrained().anchor().cycles(1).amp(0.05), at(330.0));
        wait(0.2);
        release([drone, actor]);
        wait(0.1);
    "#;
    let config = AppConfig::default();
    let (scenario, _) = crate::scripting::ScriptHost::compile_source(script, Some(21)).unwrap();
    let score = wiring::prepare_score(&config, 48_000, scenario, false).unwrap();
    let (wav_tx, _wav_rx) = bounded(4);
    let prepared = wiring::prepare_runtime(
        &config,
        48_000,
        "self_sound_filter_test".into(),
        score,
        Arc::new(AtomicBool::new(false)),
        wiring::WiringOptions {
            score: None,
            end_request: Arc::new(AtomicBool::new(false)),
            duration_sec: None,
            offline_body_probe: None,
            raw_t2_delay: Duration::ZERO,
            ui_tx: None,
            listener_forced: false,
            wait_user_exit: false,
            start_playing: true,
            audio_prod: None,
            pcm_output: PcmOutput::Render(wav_tx),
            reporter: None,
            deterministic_analysis: true,
            deterministic_footprints: true,
            guard_meter: None,
            underrun_frames: None,
            reserve_runtime_ids_through: 0,
            profile: None,
            telemetry: false,
            audio_counters: None,
        },
        true,
    )
    .unwrap();
    let mut state = (prepared.state)(&prepared.cfg);
    let mut channels = prepared.channels;
    let mut analysis = prepared.analysis_handle;
    assert!(state.offline_body_probe.is_none());
    for _ in 0..4 {
        process_hop(&prepared.cfg, &mut channels, &mut state).unwrap();
        assert!(analysis.step());
    }
    assert_eq!(state.pop.voices.len(), 2);
    let mut non_part = 0usize;
    let mut part = 0usize;
    for voice in &state.pop.voices {
        let tracked = state
            .schedule_renderer
            .self_sound_history(voice.id(), voice.metadata.generation)
            .is_some();
        if voice.phonation_engine.uses_participation() {
            assert!(tracked, "participating voice must be tracked");
            part += 1;
        } else {
            assert!(!tracked, "non-participating voice must not be tracked");
            non_part += 1;
        }
    }
    assert_eq!((non_part, part), (1, 1));
}

/// Voices act with the beat they hear, and each attack is heard 20 ms after its command.
#[test]
fn voices_that_make_the_beat_do_not_slow_it_down() {
    use crate::core::meter::{MeterNetwork, MeterShaping};
    use crate::core::onset::{Heard, Onset};
    use crate::life::time::beat_clock::BeatClock;

    let (fs, hop) = (48_000.0_f32, 512_usize);
    let tempo = |learns: bool| {
        let mut meter = MeterNetwork::new();
        meter.set_shaping(MeterShaping {
            stability: 0.85,
            basin_hz: Some((1.6, 2.4)),
        });
        let mut clock = BeatClock::new(1.0, 2.0, 0.0, 0.0, 1);
        let (mut beat, mut points, mut heard_at) = (Default::default(), Vec::new(), Vec::new());
        let mut lead = BeatLead::default();
        for i in 0..(60.0 * fs) as usize / hop {
            let (start, end) = ((i * hop) as u64, ((i + 1) * hop) as u64);
            clock.gather(fs, start..end, beat, &mut points);
            heard_at.extend(points.drain(..).map(|p| p.tick + 960));
            let onset = match heard_at.first() {
                Some(&at) if at < end => {
                    heard_at.remove(0);
                    Onset {
                        fired: true,
                        frac: (at - start) as f32 / hop as f32,
                    }
                }
                _ => Onset::default(),
            };
            let salience = if onset.fired { 0.5 } else { 0.0 };
            let state = meter.process_at(start, hop, fs, Some(Heard { salience, onset }));
            if onset.fired && learns {
                lead.learn(&meter, state.beat.confidence);
            }
            beat = lead.applied_to(state).beat;
        }
        beat.freq_hz
    };
    let [plain, learned] = [tempo(false), tempo(true)];
    assert!(plain < 1.85, "without a lead: {plain} Hz");
    assert!((learned / 2.0 - 1.0).abs() < 0.04, "{learned} Hz");
}
