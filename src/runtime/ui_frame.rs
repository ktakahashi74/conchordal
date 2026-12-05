use super::*;
use crate::viewdata::{HabitatFrame, HabitatGroup, HabitatPoint};

pub(super) struct RuntimeUiFrameInput<'a> {
    pub(super) observation: &'a super::temporal_ports::TemporalObservation,
    pub(super) scenario_name: &'a str,
    pub(super) conductor: &'a Conductor,
    pub(super) pop: &'a Community,
    pub(super) schedule_renderer: &'a crate::life::schedule_renderer::ScheduleRenderer,
    pub(super) generator_model: &'a crate::life::generator_model::GeneratorModel,
    pub(super) current_landscape: &'a Landscape,
    pub(super) log_space: &'a Log2Space,
    pub(super) presentation_chunk: Arc<[f32]>,
    pub(super) output_gain: f32,
    pub(super) listener_fast_state: Option<ListenerFastState>,
    pub(super) listener_state: Option<ListenerState>,
    pub(super) current_time: f64,
    pub(super) playback_state: PlaybackState,
    pub(super) peak_level: f32,
    pub(super) channel_peak: [f32; 2],
    pub(super) now_tick: Tick,
    pub(super) hop: usize,
    pub(super) fs: f32,
}

pub(super) fn build_initial_ui_frame(
    scenario_name: &str,
    conductor: &Conductor,
    pop: &Community,
    current_landscape: &Landscape,
    now_tick: Tick,
    playback_state: PlaybackState,
    fs: f32,
) -> UiFrame {
    #[cfg(test)]
    UI_FRAME_BUILDS.with(|count| count.set(count.get() + 1));
    UiFrame {
        observation: Default::default(),
        wave: WaveFrame {
            fs,
            samples: Arc::from(Vec::<f32>::new()),
            gain: 1.0,
        },
        spec: SpecFrame {
            spec_hz: current_landscape.acoustic.space.centers_hz.clone(),
            amps: vec![0.0; current_landscape.acoustic.space.n_bins()],
        },
        listener: ListenerFrame::default(),
        listener_rhythm: Vec::new(),
        landscape: current_landscape.clone_for_ui(),
        meta: SimulationMeta {
            #[cfg(feature = "native")]
            script: conductor.score.as_ref().map(|s| s.stream.status()),
            #[cfg(not(feature = "native"))]
            script: None,
            time_sec: now_tick as f64 / fs as f64,
            end: conductor.end(),
            population_count: pop.population_count(),
            slow_hops: 0,
            voice_count: pop.voices.len(),
            event_queue_len: conductor.pending_events(),
            estimator_freezes: crate::core::history_prediction::freeze_status().0,
            estimator_last_frozen_issue: crate::core::history_prediction::freeze_status().1,
            audio_xruns: 0,
            audio_rebuilds: 0,
            audio_recovering: false,
            peak_level: 0.0,
            scenario_name: scenario_name.to_string(),
            scene_name: conductor.current_scene_name(now_tick),
            playback_state,
            channel_peak: [0.0; 2],
            window_peak: [0.0; 2],
            kuramoto_order_r: None,
            kuramoto_active_count: 0,
        },
        prediction: PredictionFrame::default(),
        voices: Vec::new(),
        habitat: HabitatFrame::default(),
    }
}

/// Voices by Population, then each placed source, as display primitives. Header floats
/// are made finite: JSON would turn NaN into null and the decoder would reject it.
fn habitat_frame(input: &RuntimeUiFrameInput<'_>) -> HabitatFrame {
    use crate::core::float::{finite_or, sanitize01};
    let (births_total, deaths_total) = input.pop.lifecycle_totals();
    let level_eff = &input.current_landscape.acoustic.consonance_field_level_eff;
    input
        .current_landscape
        .acoustic
        .space
        .assert_scan_len_named(level_eff, "consonance_field_level_eff");
    let mut habitat = HabitatFrame {
        consonance_field_level_eff: level_eff.iter().map(|&x| sanitize01(x)).collect(),
        births_total,
        deaths_total,
        ..Default::default()
    };
    for voice in &input.pop.voices {
        let population = voice.metadata.population_id;
        let group = habitat
            .groups
            .iter()
            .position(|g| g.namespace == crate::life::owner::VOICE && g.id == population)
            .unwrap_or_else(|| {
                habitat.groups.push(HabitatGroup {
                    namespace: crate::life::owner::VOICE,
                    id: population,
                    label: format!("Population {population}"),
                });
                habitat.groups.len() - 1
            }) as u32;
        let freq_hz = finite_or(voice.body.base_freq_hz(), 0.0);
        habitat.points.push(HabitatPoint {
            group,
            id: voice.id(),
            generation: voice.metadata.generation,
            freq_hz,
            target_freq_hz: finite_or(voice.target_pitch_log2().exp2(), freq_hz),
            level: sanitize01(
                input
                    .current_landscape
                    .at_site(voice.effective_control.body.site_id)
                    .evaluate_pitch_level(freq_hz),
            ),
            weight: sanitize01(voice.energy()),
            sounding: input
                .schedule_renderer
                .is_source_sounding(voice.id(), voice.metadata.generation),
        });
    }
    for source in input.pop.placed() {
        source.collect_habitat(
            input.current_landscape.at_site(source.site_id()),
            &mut habitat,
        );
    }
    habitat
}

pub(super) fn build_runtime_ui_frame(input: RuntimeUiFrameInput<'_>) -> UiFrame {
    #[cfg(test)]
    UI_FRAME_BUILDS.with(|count| count.set(count.get() + 1));
    let habitat = habitat_frame(&input);
    let wave = WaveFrame {
        fs: input.fs,
        samples: input.presentation_chunk,
        gain: input.output_gain,
    };
    let spec = SpecFrame {
        spec_hz: input.log_space.centers_hz.clone(),
        amps: input
            .current_landscape
            .acoustic
            .nsgt_power
            .iter()
            .map(|&x| x.sqrt())
            .collect(),
    };
    let voices: Vec<VoiceStateInfo> = input
        .pop
        .voices
        .iter()
        .map(|agent| {
            let freq_hz = agent.body.base_freq_hz();
            VoiceStateInfo {
                support_template: agent.support.template.clone(),
                support: input
                    .current_landscape
                    .ecology
                    .observation(crate::life::owner::voice(
                        agent.id,
                        agent.metadata.generation,
                    ))
                    .and_then(|s| s.perception.as_ref())
                    .and_then(|s| s.support.clone()),
                support_single_density: input
                    .current_landscape
                    .support_single_density(agent.body.amp()),
                id: agent.id,
                freq_hz,
                target_freq: 2.0f32.powf(agent.target_pitch_log2()),
                integration_window: agent.integration_window(),
                consonance: input
                    .current_landscape
                    .at_site(agent.effective_control.body.site_id)
                    .evaluate_pitch_level(freq_hz),
            }
        })
        .collect();
    let pred_stats = input.pop.last_pred_gate_stats();
    let (entrain_phases, kuramoto_order_r) = input.pop.entrain_phases_and_order();
    let theta_hz = positive_hz(input.current_landscape.rhythm.subdivision.freq_hz);
    let delta_hz = positive_hz(input.current_landscape.rhythm.beat.freq_hz);
    let (pred_tau_tick, pred_horizon_tick) = input
        .generator_model
        .predictor_tau_horizon_ticks(&input.current_landscape.rhythm);
    let frame_end = input.now_tick.saturating_add((input.hop as Tick).max(1));
    let pred_next_gate = input.generator_model.last_pred_next_gate();
    let pred_available_in_hop = pred_next_gate
        .as_ref()
        .is_some_and(|(gate_tick, _)| *gate_tick >= input.now_tick && *gate_tick < frame_end);
    let pred_c_field_level_next_gate = pred_next_gate.map(|(_, scan)| scan);
    let mut landscape = input.current_landscape.clone_for_ui();
    // Display-only support is projected for delivered frames alone.
    if let Some(support) = landscape.harmonic.support.as_mut().filter(|s| s.deferred()) {
        Arc::make_mut(support).finish();
    }

    UiFrame {
        wave,
        observation: input.observation.ui_snapshot(),
        spec,
        listener: listener_frame_from_states(input.listener_fast_state, input.listener_state),
        listener_rhythm: Vec::new(),
        landscape,
        meta: SimulationMeta {
            #[cfg(feature = "native")]
            script: input.conductor.score.as_ref().map(|s| s.stream.status()),
            #[cfg(not(feature = "native"))]
            script: None,
            time_sec: input.current_time,
            end: input.conductor.end(),
            population_count: input.pop.population_count(),
            slow_hops: 0,
            voice_count: input.pop.voices.len(),
            event_queue_len: input.conductor.pending_events(),
            estimator_freezes: crate::core::history_prediction::freeze_status().0,
            estimator_last_frozen_issue: crate::core::history_prediction::freeze_status().1,
            audio_xruns: 0,
            audio_rebuilds: 0,
            audio_recovering: false,
            peak_level: input.peak_level,
            scenario_name: input.scenario_name.to_string(),
            scene_name: input.conductor.current_scene_name(input.now_tick),
            playback_state: input.playback_state,
            channel_peak: input.channel_peak,
            window_peak: [0.0; 2],
            kuramoto_order_r,
            kuramoto_active_count: entrain_phases.len(),
        },
        prediction: PredictionFrame {
            next_gate_tick_est: input.generator_model.next_gate_tick_est,
            theta_hz,
            delta_hz,
            pred_n_theta_per_delta: Some(
                input
                    .generator_model
                    .predictor_n_theta_per_delta(&input.current_landscape.rhythm),
            ),
            pred_tau_tick: Some(pred_tau_tick),
            pred_horizon_tick: Some(pred_horizon_tick),
            pred_c_field_level_next_gate,
            pred_gain_raw_mean: pred_stats.map(|stats| stats.raw_mean),
            pred_gain_raw_min: pred_stats.map(|stats| stats.raw_min),
            pred_gain_raw_max: pred_stats.map(|stats| stats.raw_max),
            pred_gain_mixed_mean: pred_stats.map(|stats| stats.mixed_mean),
            pred_gain_mixed_min: pred_stats.map(|stats| stats.mixed_min),
            pred_gain_mixed_max: pred_stats.map(|stats| stats.mixed_max),
            pred_sync_mean: pred_stats.map(|stats| stats.sync_mean),
            gate_boundary_in_hop: input.pop.last_gate_boundary_in_hop(),
            pred_available_in_hop: Some(pred_available_in_hop),
            phonation_onsets_in_hop: input.pop.last_phonation_onsets_in_hop(),
        },
        voices,
        habitat,
    }
}

pub(super) fn positive_hz(hz: f32) -> Option<f32> {
    (hz.is_finite() && hz > 0.0).then_some(hz)
}

pub(super) fn listener_frame_from_states(
    fast_state: Option<ListenerFastState>,
    state: Option<ListenerState>,
) -> ListenerFrame {
    let mut frame = ListenerFrame::default();
    if let Some(fast) = fast_state {
        frame.time_sec = fast.time_sec;
        frame.generated_frame_id = fast.generated_frame_id;
        frame.attention_level = fast.attention_level;
        frame.attention = DorsalFrame {
            e_low: fast.attention_metrics.e_low,
            e_mid: fast.attention_metrics.e_mid,
            e_high: fast.attention_metrics.e_high,
            flux: fast.attention_metrics.flux,
        };
        frame.meter = fast.meter_state;
        frame.has_fast_state = fast.has_state;
    }
    if let Some(state) = state {
        frame.time_sec = state.time_sec;
        frame.generated_frame_id = state.generated_frame_id;
        frame.analysis_frame_id = state.analysis_frame_id;
        frame.analysis_lag_frames = state.analysis_lag_frames;
        frame.stability_level = state.stability_level;
        frame.prediction = state.prediction;
        frame.nearby_improvement_level = state.nearby_improvement_level;
        frame.static_pull_level = state.static_pull_level;
        frame.has_state = true;
    }
    frame
}

pub(super) fn buffer_listener_rhythm_hop(state: &mut WorkerState, cfg: &WorkerConfig) {
    let Some(fast) = state
        .listener
        .latest_listener_fast_state
        .filter(|fast| fast.has_state)
    else {
        return;
    };
    let hops = &mut state.ui.ui_rhythm_hops;
    let capacity =
        (crate::viewdata::RHYTHM_HISTORY_SEC * cfg.fs as f64 / cfg.hop as f64).ceil() as usize;
    if hops.capacity() == 0 {
        hops.reserve(capacity);
    }
    while hops.len() >= capacity
        || hops
            .front()
            .is_some_and(|hop| hop.time_sec < fast.time_sec - crate::viewdata::RHYTHM_HISTORY_SEC)
    {
        hops.pop_front();
    }
    hops.push_back(crate::viewdata::ListenerRhythmHop {
        time_sec: fast.time_sec,
        attention: DorsalFrame {
            e_low: fast.attention_metrics.e_low,
            e_mid: fast.attention_metrics.e_mid,
            e_high: fast.attention_metrics.e_high,
            flux: fast.attention_metrics.flux,
        },
        meter: fast.meter_state,
    });
}

pub(super) fn send_runtime_ui_frame(
    state: &mut WorkerState,
    channels: &WorkerChannels,
    cfg: &WorkerConfig,
    presentation_chunk: Arc<[f32]>,
    peak_level: f32,
    channel_peak: [f32; 2],
    now_tick: Tick,
) {
    let Some(tx) = &channels.ui_tx else {
        return;
    };
    let mut frame = build_runtime_ui_frame(RuntimeUiFrameInput {
        observation: &state.temporal.observation,
        scenario_name: &cfg.scenario_name,
        conductor: &state.conductor,
        pop: &state.pop,
        schedule_renderer: &state.schedule_renderer,
        generator_model: &state.generator_model,
        current_landscape: &state.current_landscape,
        log_space: &state.log_space,
        presentation_chunk,
        output_gain: cfg.output_gain,
        listener_fast_state: state.listener.latest_listener_fast_state,
        listener_state: state.listener.latest_listener_state,
        current_time: state.current_time(),
        playback_state: state.lifecycle.playback_state,
        peak_level,
        channel_peak,
        now_tick,
        hop: cfg.hop,
        fs: cfg.fs,
    });
    frame.listener_rhythm = state.ui.ui_rhythm_hops.iter().copied().collect();
    frame.meta.slow_hops = state.ui.monitor.slow_hops_total;
    if let Some(counters) = &cfg.audio_counters {
        frame.meta.audio_xruns = counters.xruns_total.load(Ordering::Relaxed);
        frame.meta.audio_rebuilds = counters.rebuilds_total.load(Ordering::Relaxed);
        frame.meta.audio_recovering = counters.recovering.load(Ordering::Acquire);
    }
    // A newer terminal snapshot supersedes an undelivered one from the last hop.
    state.ui.pending_final_ui_frame = None;
    match tx.try_send(frame) {
        Ok(()) => state.ui.ui_rhythm_hops.clear(),
        Err(crate::handoff::TrySendError::Full(frame))
            if state.lifecycle.playback_state == PlaybackState::Finished
                || cfg.exiting.load(Ordering::SeqCst) =>
        {
            state.ui.pending_final_ui_frame = Some(frame);
        }
        _ => {}
    }
    state.ui.last_ui_update = Instant::now();
}
