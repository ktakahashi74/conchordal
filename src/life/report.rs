#[cfg(feature = "research")]
#[path = "report/onset_comparison.rs"]
mod onset_comparison;

#[cfg(feature = "research")]
#[path = "report/temporal.rs"]
mod temporal;
#[cfg(feature = "research")]
pub(crate) use temporal::TemporalMeterSample;

#[cfg(feature = "research")]
#[path = "report/felt.rs"]
mod felt;

use std::collections::BTreeMap;
#[cfg(feature = "native")]
use std::collections::BTreeSet;
#[cfg(feature = "native")]
use std::fs::File;
use std::io::{BufWriter, Write};

use serde::Serialize;

use crate::core::landscape::Landscape;
use crate::core::timebase::Tick;
use crate::dcc_coupler::ListenerPressure;
use crate::life::community::{PhonationGateOpenEvent, RuntimeEvent, SpawnReason};
use crate::life::telemetry::LifeRecord;
use crate::life::voice::Voice;
use crate::life::voice::sound_body::SoundBody;
use crate::scenario::ScaffoldConfig;
#[cfg(any(feature = "native", feature = "research"))]
use crate::scenario::SceneMarker;

#[derive(Debug)]
pub struct JsonlReporter {
    pub(crate) path: String,
    #[cfg(feature = "native")]
    writer: BufWriter<File>,
    #[cfg(not(feature = "native"))]
    writer: BufWriter<Vec<u8>>,
    pending_hop: Vec<u8>,
    staging_hop: bool,
    rhythm_onsets: Vec<OnsetSample>,
    rhythm_observations: Vec<RhythmObservation>,
    listener_beat_confidence: Vec<(f64, f32)>,
    rain_impact_count: u64,
    flora_samples: u64,
    rhythm_summary_written: bool,
    spectral_history: bool,
    /// Research builds add a record only on request; this one answers `CONCHORDAL_REPORT_BODY`.
    #[cfg(feature = "research")]
    body_state: bool,
    pub(crate) failure: Option<String>,
}

#[derive(Debug, Clone)]
pub struct OnsetSample {
    pub time_sec: f64,
    pub onset_frame: u64,
    pub population_id: u64,
    pub voice_id: u64,
    pub generation: u32,
    pub freq_hz: f32,
    pub strength: f32,
    pub plv: Option<f32>,
    pub scaffold_mode: &'static str,
    pub scaffold_phase_0_1: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PopulationStepSummary {
    pub time_sec: f64,
    pub population_id: u64,
    pub alive_count: usize,
    pub mean_freq_hz: f32,
    pub mean_c_field_score: f32,
    pub mean_c_field_level: f32,
    pub freq_entropy_log2: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct RhythmObservation {
    pub time_sec: f64,
    pub kuramoto_order_r: Option<f32>,
    pub kuramoto_active_count: usize,
    pub onsets_in_hop: usize,
    pub theta_hz: Option<f32>,
    pub delta_hz: Option<f32>,
    pub env_open: f32,
    pub env_level: f32,
    pub measure_hz: Option<f32>,
    pub measure_phase: f32,
    pub measure_confidence: f32,
    pub measure_ratio: u8,
}

/// Listener-side per-hop sample, filled in by the caller so this module does not
/// depend on the perception layer's own state type.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct ListenerStateSample {
    pub(crate) prediction: crate::viewdata::ListenerPrediction,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tonal_context: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tonal_context_end: Option<u64>,
    pub(crate) time_sec: f64,
    pub(crate) generated_frame_id: u64,
    pub(crate) analysis_frame_id: u64,
    pub(crate) analysis_lag_frames: u64,
    pub(crate) stability_level: f32,
    pub(crate) nearby_improvement_level: f32,
    pub(crate) static_pull_level: f32,
    pub(crate) attention_level: f32,
    pub(crate) beat_hz: f32,
    pub(crate) beat_phase: f32,
    pub(crate) beat_confidence: f32,
    pub(crate) subdivision_ratio: u8,
    pub(crate) subdivision_confidence: f32,
    pub(crate) measure_hz: f32,
    pub(crate) measure_ratio: u8,
    pub(crate) measure_confidence: f32,
}

/// Wall-clock telemetry only; never used by the synthesis or ecology controls.
#[derive(Debug, Serialize)]
pub(crate) struct HopTimingSample {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) room_streams: Option<crate::life::schedule_renderer::RoomStreamCounts>,
    pub(crate) frame_idx: u64,
    pub(crate) time_sec: f64,
    pub(crate) elapsed_us: f64,
    pub(crate) analysis_wait_us: f64,
    pub(crate) listener_wait_us: f64,
    pub(crate) hop_budget_us: f64,
    pub(crate) audio_output: &'static str,
    pub(crate) underrun_frames_total: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
#[cfg(any(test, feature = "native"))]
pub struct RhythmSummary {
    pub time_sec: f64,
    pub window_start_sec: f64,
    pub window_end_sec: f64,
    pub population_id: Option<u64>,
    pub onset_count: usize,
    pub onset_density_hz: f32,
    pub ioi_mean_sec: Option<f32>,
    pub ioi_cv: Option<f32>,
    pub beat_stability: Option<f32>,
    pub mean_plv: Option<f32>,
    pub kuramoto_order_mean: Option<f32>,
    pub kuramoto_order_max: Option<f32>,
    pub sync_emergence_sec: Option<f64>,
    pub burstiness: Option<f32>,
    pub one_over_f_slope: Option<f32>,
    pub ioi_one_over_f_slope: Option<f32>,
}

#[derive(Debug, Serialize)]
pub(crate) struct ListenerContourSample {
    pub(crate) generated_frame_id: u64,
    pub(crate) time_sec: f64,
    pub(crate) event: &'static str,
    pub(crate) onset_sec: Option<f64>,
    pub(crate) periodic_frequency_hz: Option<f32>,
    pub(crate) periodicity: Option<f32>,
    pub(crate) delta_log2: Option<f32>,
    pub(crate) gain_bits: Option<f32>,
    pub(crate) loss_bits: Option<f32>,
    pub(crate) context_support: Option<f32>,
    pub(crate) error_threshold_bits: Option<f32>,
    pub(crate) calibration_events: Option<usize>,
    pub(crate) error_candidate: bool,
    pub(crate) gap_threshold_sec: Option<f64>,
    pub(crate) missing_start_sec: Option<f64>,
}

#[derive(Debug, Serialize)]
pub(crate) struct ParticipationOutcomeSample {
    pub(crate) voice_id: u64,
    pub(crate) sample_rate: u32,
    #[serde(flatten)]
    pub(crate) prediction: crate::life::phonation_engine::ParticipationPrediction,
    pub(crate) status: &'static str,
    pub(crate) observed_start_frame: Option<u64>,
    pub(crate) observed_end_frame: Option<u64>,
    pub(crate) observed_habitat_band_energy: Option<[f32; 3]>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ReportRecord<'a> {
    #[cfg(feature = "research")]
    BodyState {
        time_sec: f64,
        /// An attack was heard in this hop.
        attack: bool,
        parts: &'a [crate::core::body_meter::Moving],
    },
    #[cfg(feature = "research")]
    PhraseBoundary {
        #[serde(flatten)]
        boundary: &'a crate::life::phrase_boundary::Boundary,
    },
    #[cfg(feature = "research")]
    PhraseExecution {
        #[serde(flatten)]
        receipt: &'a crate::life::phrase_boundary::Receipt,
    },
    #[cfg(feature = "research")]
    MelodicContinuity {
        voice_id: u64,
        generation: u32,
        sample_rate: u32,
        #[serde(flatten)]
        record: &'a crate::life::melodic_continuity::Decision,
    },
    #[cfg(feature = "research")]
    MelodicContinuityState {
        voice_id: u64,
        generation: u32,
        epoch: u64,
        retained_onsets: usize,
        resource_stopped: bool,
        reason: Option<&'static str>,
    },
    #[cfg(feature = "research")]
    PitchSet {
        voice_id: u64,
        generation: u32,
        sample_rate: u32,
        #[serde(flatten)]
        record: &'a crate::core::tonal_context::pitch_set::Decision,
    },
    #[cfg(feature = "research")]
    TonalContext {
        voice_id: u64,
        generation: u32,
        sample_rate: u32,
        #[serde(flatten)]
        record: &'a crate::core::tonal_context::Record,
    },
    #[cfg(feature = "research")]
    OwnSequenceLearning {
        voice_id: u64,
        generation: u32,
        sample_rate: u32,
        #[serde(flatten)]
        record: &'a crate::life::own_sequence::SequenceLearning,
    },
    #[cfg(feature = "research")]
    SelfExecution {
        sample_rate: u32,
        #[serde(flatten)]
        record: &'a crate::life::own_sequence::ExecutionRecord,
    },
    #[cfg(feature = "research")]
    OwnSequence {
        voice_id: u64,
        generation: u32,
        sample_rate: u32,
        #[serde(flatten)]
        record: &'a crate::life::own_sequence::SequenceDecision,
    },
    #[cfg(feature = "research")]
    OwnSequenceState {
        voice_id: u64,
        generation: u32,
        epoch: u64,
        history_version: u64,
        retained_intervals: usize,
        resource_stopped: bool,
        reason: Option<&'static str>,
    },
    Flora(crate::life::flora::FloraReport<'a>),
    #[cfg(feature = "native")]
    Meta {
        seed: u64,
        engine_version: &'static str,
        sample_rate: u32,
        hop_size: usize,
        room_mode: crate::config::RoomMode,
        room_kind: Option<crate::core::room::RoomKind>,
        hop_timing_scope: &'static str,
    },
    #[cfg(feature = "native")]
    PerformanceEnd {
        score_end_sec: f64,
        script_failed: bool,
    },
    #[cfg(any(feature = "native", feature = "research"))]
    SceneMarker {
        time_sec: f64,
        order: u64,
        name: &'a str,
    },
    Spawn {
        time_sec: f64,
        population_id: u64,
        voice_id: u64,
        generation: u32,
        member_idx: usize,
        freq_hz: f32,
    },
    Respawn {
        time_sec: f64,
        population_id: u64,
        voice_id: u64,
        generation: u32,
        member_idx: usize,
        freq_hz: f32,
        parent_id: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        spacing_met: Option<bool>,
    },
    Death {
        time_sec: f64,
        population_id: u64,
        voice_id: u64,
        generation: u32,
        lifetime_sec: f32,
        configured_endurance_sec: Option<f32>,
        energy_depletion_sec: Option<f32>,
        first_k_mean: f32,
        plv_at_death: Option<f32>,
    },
    Onset {
        time_sec: f64,
        onset_frame: u64,
        population_id: u64,
        voice_id: u64,
        generation: u32,
        freq_hz: f32,
        strength: f32,
        plv: Option<f32>,
        scaffold_mode: &'a str,
        scaffold_phase_0_1: Option<f32>,
    },
    PopulationStep {
        time_sec: f64,
        population_id: u64,
        alive_count: usize,
        mean_freq_hz: f32,
        mean_c_field_score: f32,
        mean_c_field_level: f32,
        freq_entropy_log2: f32,
    },
    RhythmObservation {
        time_sec: f64,
        kuramoto_order_r: Option<f32>,
        kuramoto_active_count: usize,
        onsets_in_hop: usize,
        theta_hz: Option<f32>,
        delta_hz: Option<f32>,
        env_open: f32,
        env_level: f32,
        measure_hz: Option<f32>,
        measure_phase: f32,
        measure_confidence: f32,
        measure_ratio: u8,
        #[cfg(feature = "research")]
        #[serde(skip_serializing_if = "Vec::is_empty")]
        voice_bodies: Vec<super::temporal_participation::VoiceBodySample>,
    },
    ListenerState(&'a ListenerStateSample),
    ListenerContour(&'a ListenerContourSample),
    ParticipationOutcome(&'a ParticipationOutcomeSample),
    ParticipationContext {
        voice_id: u64,
        sample_rate: u32,
        #[serde(flatten)]
        update: &'a crate::life::temporal_participation::ParticipationContextUpdate,
    },
    #[cfg(feature = "research")]
    Dwell {
        voice_id: u64,
        generation: u32,
        sample_rate: u32,
        #[serde(flatten)]
        state: &'a crate::life::voice::pitch_controller::DwellRecord,
    },
    Respond {
        voice_id: u64,
        generation: u32,
        sample_rate: u32,
        #[serde(flatten)]
        record: &'a crate::life::voice::pitch_controller::RespondRecord,
    },
    SpanGap {
        voice_id: u64,
        generation: u32,
        sample_rate: u32,
        #[serde(flatten)]
        transition: &'a crate::life::span_gap::Transition,
    },
    #[serde(rename = "span_gap")]
    FloraSpanGap {
        flora_id: u64,
        generation: u32,
        sample_rate: u32,
        #[serde(flatten)]
        transition: &'a crate::life::span_gap::Transition,
    },
    /// What a Rain read over its extent; arrays start at `first_bin` and are not scans.
    RainField {
        time_sec: f64,
        rain_id: u64,
        fmin_hz: f32,
        bins_per_octave: u32,
        first_bin: usize,
        n_bins: usize,
        observed: bool,
        source: &'static str,
        raw_score: &'a [f32],
        eff_score: &'a [f32],
        mass: &'a [f32],
        object_hz: Vec<f32>,
    },
    RainImpact {
        rain_id: u64,
        sample: u64,
        sample_rate: u32,
        centre_hz: f32,
        first_mode_hz: f32,
        ring_gain: f32,
        level: f32,
        object: Option<usize>,
        object_hz: Option<f32>,
        replaced: bool,
        replace_blocked: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        meter_weight: Option<f32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        beat_phase: Option<f32>,
    },
    OnsetHabituationScan {
        time_sec: f64,
        observation_end: u64,
        known: bool,
        fmin_hz: f32,
        bins_per_octave: u32,
        state_scan: &'a [f32],
    },
    EstimatorStatus {
        freeze_count: u64,
        frozen_at_issue: u64,
    },
    LocalPredictionError {
        voice_id: u64,
        sample_rate: u32,
        observed_from_frame: u64,
        observed_through_frame: u64,
        window_frames: usize,
        horizon_frames: [usize; 7],
        #[serde(flatten)]
        errors: &'a crate::core::history_prediction::PredictionErrorTotals,
    },
    LocalPredictionMatch {
        voice_id: u64,
        sample_rate: u32,
        window_frames: usize,
        forecast_observed_frame: u64,
        target_start_frame: u64,
        target_end_frame: u64,
        #[serde(flatten)]
        matched: &'a crate::core::history_prediction::PredictionMatch<'a>,
    },
    HopTiming(&'a HopTimingSample),
    DccPressure {
        time_sec: f64,
        tension_pressure: f32,
        temperature_bonus: f32,
    },
    SpectralHistory {
        bus: &'static str,
        generated_through_sample: u64,
        observed_through_sample: u64,
        sample_rate: f64,
        window_samples: usize,
        fmin_hz: f32,
        fmax_hz: f32,
        bins_per_octave: u32,
        ages_sec: [f32; 8],
        post_order: usize,
        known_rms_by_age_scan: &'a [[f32; 8]],
        known_coverage_by_age: [f32; 8],
    },
    /// Mixed habitat sensation averaged over sounding components (see
    /// `listener_twin::component_weighted_sensation`); null without audible evidence.
    HabitatSensation {
        time_sec: f64,
        harmonicity01: Option<f32>,
        roughness01: Option<f32>,
    },
    Habituation {
        time_sec: f64,
        mean_h: f32,
        max_h: f32,
        mean_erosion: f32,
        tracked_bin: usize,
        tracked_h: f32,
        tracked_raw_score: f32,
        tracked_eff_score: f32,
    },
    HabituationScan {
        time_sec: f64,
        fmin_hz: f32,
        bins_per_octave: u32,
        n_bins: usize,
        state_scan: &'a [f32],
        raw_score_scan: &'a [f32],
        eff_score_scan: &'a [f32],
    },
    #[cfg(feature = "native")]
    RhythmSummary {
        time_sec: f64,
        window_start_sec: Option<f64>,
        window_end_sec: Option<f64>,
        observation_start_sec: Option<f64>,
        observation_end_sec: Option<f64>,
        population_id: Option<u64>,
        onset_count: usize,
        onset_density_hz: Option<f32>,
        rain_impact_count: Option<u64>,
        flora_samples: Option<u64>,
        ioi_mean_sec: Option<f32>,
        ioi_cv: Option<f32>,
        beat_stability: Option<f32>,
        mean_plv: Option<f32>,
        kuramoto_order_mean: Option<f32>,
        kuramoto_order_max: Option<f32>,
        sync_emergence_sec: Option<f64>,
        burstiness: Option<f32>,
        one_over_f_slope: Option<f32>,
        ioi_one_over_f_slope: Option<f32>,
    },
    #[cfg(feature = "native")]
    ListenerConfidenceSummary {
        window_start_sec: f64,
        window_end_sec: f64,
        sample_count: usize,
        beat_confidence_peak: f32,
        beat_confidence_late_mean: f32,
    },
    PhonationGateOpen {
        time_sec: f64,
        population_id: u64,
        voice_id: u64,
        consonance: f32,
    },
}

impl JsonlReporter {
    pub(crate) fn write_flora(
        &mut self,
        flora: &crate::life::flora::Flora,
        time_sec: f64,
        landscape: &crate::core::landscape::Landscape,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::Flora(flora.report(time_sec, landscape)))?;
        self.flora_samples += 1;
        Ok(())
    }

    #[cfg(all(feature = "native", test))]
    pub(crate) fn create(path: &str) -> Result<Self, String> {
        let file = File::create(path).map_err(|err| format!("create report {path}: {err}"))?;
        Ok(Self::from_file(path, file))
    }

    #[cfg(feature = "native")]
    pub(crate) fn from_file(path: &str, file: File) -> Self {
        Self {
            path: path.to_owned(),
            writer: BufWriter::new(file),
            pending_hop: Vec::new(),
            staging_hop: false,
            rhythm_onsets: Vec::new(),
            rhythm_observations: Vec::new(),
            listener_beat_confidence: Vec::new(),
            rain_impact_count: 0,
            flora_samples: 0,
            rhythm_summary_written: false,
            spectral_history: false,
            #[cfg(feature = "research")]
            body_state: std::env::var_os("CONCHORDAL_REPORT_BODY").is_some(),
            failure: None,
        }
    }

    /// Record the retained spectrum of both buses, which outweighs all other records together.
    #[cfg(feature = "native")]
    pub(crate) fn with_spectral_history(mut self, enabled: bool) -> Self {
        self.spectral_history = enabled;
        self
    }

    pub(crate) fn spectral_history(&self) -> bool {
        self.spectral_history
    }

    pub(crate) fn write_estimator_status(&mut self) -> Result<(), String> {
        let (freeze_count, frozen_at_issue) = crate::core::history_prediction::freeze_status();
        self.write_record(&ReportRecord::EstimatorStatus {
            freeze_count,
            frozen_at_issue,
        })
    }

    #[cfg(feature = "native")]
    pub(crate) fn write_meta(
        &mut self,
        seed: u64,
        sample_rate: u32,
        config: &crate::config::AppConfig,
    ) -> Result<(), String> {
        let room_mode = config.room_mode();
        self.write_record(&ReportRecord::Meta {
            seed,
            engine_version: env!("CARGO_PKG_VERSION"),
            sample_rate,
            hop_size: config.analysis.hop_size,
            room_mode,
            room_kind: (room_mode != crate::config::RoomMode::Off).then(|| config.room_kind()),
            hop_timing_scope: "process_hop entry through end; excludes hop_timing serialization/write",
        })
    }

    pub(crate) fn write_hop_timing(&mut self, sample: &HopTimingSample) -> Result<(), String> {
        self.write_record(&ReportRecord::HopTiming(sample))
    }

    pub(crate) fn write_spectral_history(
        &mut self,
        bus: &'static str,
        generated_through_sample: u64,
        snapshot: &crate::core::spectral_history::SpectralHistorySnapshot,
    ) -> Result<(), String> {
        let space = &snapshot.space;
        space.assert_scan_len_named(&snapshot.known_rms_by_age_scan, "known_rms_by_age_scan");
        assert!(snapshot.observed_through_sample <= generated_through_sample);
        self.write_record(&ReportRecord::SpectralHistory {
            bus,
            generated_through_sample,
            observed_through_sample: snapshot.observed_through_sample,
            sample_rate: snapshot.sample_rate,
            window_samples: snapshot.window_samples,
            fmin_hz: space.fmin,
            fmax_hz: space.fmax,
            bins_per_octave: space.bins_per_oct,
            ages_sec: crate::core::temporal_history::HISTORY_AGES_SEC,
            post_order: snapshot.post_order,
            known_rms_by_age_scan: &snapshot.known_rms_by_age_scan,
            known_coverage_by_age: snapshot.known_coverage_by_age,
        })
    }

    pub(crate) fn write_participation_outcome(
        &mut self,
        sample: &ParticipationOutcomeSample,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::ParticipationOutcome(sample))
    }

    pub(crate) fn write_participation_context(
        &mut self,
        voice_id: u64,
        sample_rate: u32,
        update: &crate::life::temporal_participation::ParticipationContextUpdate,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::ParticipationContext {
            voice_id,
            sample_rate,
            update,
        })
    }

    pub(crate) fn write_local_prediction_match(
        &mut self,
        voice_id: u64,
        sample_rate: u32,
        target_start_frame: u64,
        window_frames: usize,
        matched: &crate::core::history_prediction::PredictionMatch<'_>,
    ) -> Result<(), String> {
        let horizon_frames = (matched.target_step - matched.issued_step) * window_frames as u64;
        self.write_record(&ReportRecord::LocalPredictionMatch {
            voice_id,
            sample_rate,
            window_frames,
            forecast_observed_frame: target_start_frame - horizon_frames,
            target_start_frame,
            target_end_frame: target_start_frame + window_frames as u64,
            matched,
        })
    }

    pub(crate) fn write_local_prediction_errors(
        &mut self,
        voice_id: u64,
        sample_rate: u32,
        observed_from_frame: u64,
        observed_through_frame: u64,
        window_frames: usize,
        errors: &crate::core::history_prediction::PredictionErrorTotals,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::LocalPredictionError {
            voice_id,
            sample_rate,
            observed_from_frame,
            observed_through_frame,
            window_frames,
            horizon_frames: crate::core::history_prediction::SCORE_LEADS
                .map(|lead| lead * 2 * window_frames),
            errors,
        })
    }

    #[cfg(feature = "native")]
    pub(crate) fn write_performance_end(
        &mut self,
        score_end_sec: f64,
        script_failed: bool,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::PerformanceEnd {
            score_end_sec,
            script_failed,
        })
    }

    #[cfg(any(feature = "native", feature = "research"))]
    pub fn write_scene_markers(&mut self, markers: &[SceneMarker]) -> Result<(), String> {
        for marker in markers {
            self.write_record(&ReportRecord::SceneMarker {
                time_sec: marker.time,
                order: marker.order,
                name: &marker.name,
            })?;
        }
        Ok(())
    }

    pub fn write_runtime_events(&mut self, events: &[RuntimeEvent]) -> Result<(), String> {
        for event in events {
            match event.reason {
                SpawnReason::Initial => self.write_record(&ReportRecord::Spawn {
                    time_sec: event.time_sec,
                    population_id: event.population_id,
                    voice_id: event.voice_id,
                    generation: event.generation,
                    member_idx: event.member_idx,
                    freq_hz: event.freq_hz,
                })?,
                SpawnReason::Respawn => self.write_record(&ReportRecord::Respawn {
                    time_sec: event.time_sec,
                    population_id: event.population_id,
                    voice_id: event.voice_id,
                    generation: event.generation,
                    member_idx: event.member_idx,
                    freq_hz: event.freq_hz,
                    parent_id: event.parent_id,
                    spacing_met: event.spacing_met,
                })?,
            }
        }
        Ok(())
    }

    pub fn write_deaths(
        &mut self,
        records: &[LifeRecord],
        hop: usize,
        fs: f32,
    ) -> Result<(), String> {
        let frame_sec = hop as f32 / fs.max(1.0);
        for record in records {
            self.write_record(&ReportRecord::Death {
                time_sec: record.death_frame as f64 * hop as f64 / fs.max(1.0) as f64,
                population_id: record.population_id,
                voice_id: record.voice_id,
                generation: record.generation,
                lifetime_sec: record.death_frame.saturating_sub(record.birth_frame) as f32
                    * frame_sec,
                configured_endurance_sec: record.configured_endurance_sec,
                energy_depletion_sec: record.energy_depletion_sec,
                first_k_mean: record.c_level_firstk_mean,
                plv_at_death: record.plv_at_death,
            })?;
        }
        Ok(())
    }

    pub fn write_onsets(&mut self, onsets: &[OnsetSample]) -> Result<(), String> {
        for onset in onsets {
            self.write_record(&ReportRecord::Onset {
                time_sec: onset.time_sec,
                onset_frame: onset.onset_frame,
                population_id: onset.population_id,
                voice_id: onset.voice_id,
                generation: onset.generation,
                freq_hz: onset.freq_hz,
                strength: onset.strength,
                plv: onset.plv,
                scaffold_mode: onset.scaffold_mode,
                scaffold_phase_0_1: onset.scaffold_phase_0_1,
            })?;
        }
        if !onsets.is_empty() {
            self.rhythm_onsets.extend_from_slice(onsets);
            self.rhythm_summary_written = false;
        }
        Ok(())
    }

    pub fn write_phonation_gate_opens(
        &mut self,
        events: &[PhonationGateOpenEvent],
    ) -> Result<(), String> {
        for event in events {
            self.write_record(&ReportRecord::PhonationGateOpen {
                time_sec: event.time_sec,
                population_id: event.population_id,
                voice_id: event.voice_id,
                consonance: event.consonance,
            })?;
        }
        Ok(())
    }

    pub fn write_population_steps(
        &mut self,
        steps: &[PopulationStepSummary],
    ) -> Result<(), String> {
        for step in steps {
            self.write_record(&ReportRecord::PopulationStep {
                time_sec: step.time_sec,
                population_id: step.population_id,
                alive_count: step.alive_count,
                mean_freq_hz: step.mean_freq_hz,
                mean_c_field_score: step.mean_c_field_score,
                mean_c_field_level: step.mean_c_field_level,
                freq_entropy_log2: step.freq_entropy_log2,
            })?;
        }
        Ok(())
    }

    pub fn write_rhythm_observation(
        &mut self,
        observation: RhythmObservation,
        #[cfg(feature = "research")] voices: &[Voice],
        #[cfg(feature = "research")] rhythm: Option<&crate::core::attack_rhythm::AttackRhythm>,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::RhythmObservation {
            time_sec: observation.time_sec,
            kuramoto_order_r: observation.kuramoto_order_r,
            kuramoto_active_count: observation.kuramoto_active_count,
            onsets_in_hop: observation.onsets_in_hop,
            theta_hz: observation.theta_hz,
            delta_hz: observation.delta_hz,
            env_open: observation.env_open,
            env_level: observation.env_level,
            measure_hz: observation.measure_hz,
            measure_phase: observation.measure_phase,
            measure_confidence: observation.measure_confidence,
            measure_ratio: observation.measure_ratio,
            #[cfg(feature = "research")]
            voice_bodies: if self.body_state {
                voices
                    .iter()
                    .filter_map(|voice| {
                        let super::phonation_engine::PhonationClock::Participation(clock) =
                            &voice.phonation_engine.clock
                        else {
                            return None;
                        };
                        clock.policy.as_ref()?.body_sample(
                            voice.id(),
                            clock.gate_index,
                            observation.time_sec,
                            rhythm?,
                        )
                    })
                    .collect()
            } else {
                Vec::new()
            },
        })?;
        self.rhythm_observations.push(observation);
        self.rhythm_summary_written = false;
        Ok(())
    }

    pub(crate) fn write_listener_state(
        &mut self,
        state: &ListenerStateSample,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::ListenerState(state))?;
        if state.time_sec.is_finite() && state.beat_confidence.is_finite() {
            self.listener_beat_confidence
                .push((state.time_sec, state.beat_confidence));
        }
        Ok(())
    }

    /// The listener's body, a research candidate that only observes. Written only when
    /// `CONCHORDAL_REPORT_BODY` is set.
    #[cfg(feature = "research")]
    pub(crate) fn write_body_state(
        &mut self,
        time_sec: f64,
        attack: bool,
        parts: &[crate::core::body_meter::Moving],
    ) -> Result<(), String> {
        if !self.body_state {
            return Ok(());
        }
        self.write_record(&ReportRecord::BodyState {
            time_sec,
            attack,
            parts,
        })
    }

    pub(crate) fn write_listener_contour(
        &mut self,
        sample: &ListenerContourSample,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::ListenerContour(sample))
    }

    pub(crate) fn write_dcc_pressure(
        &mut self,
        time_sec: f64,
        pressure: ListenerPressure,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::DccPressure {
            time_sec,
            tension_pressure: pressure.tension_pressure,
            temperature_bonus: pressure.temperature_bonus,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_habituation(
        &mut self,
        time_sec: f64,
        mean_h: f32,
        max_h: f32,
        mean_erosion: f32,
        tracked_bin: usize,
        tracked_h: f32,
        tracked_raw_score: f32,
        tracked_eff_score: f32,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::Habituation {
            time_sec,
            mean_h,
            max_h,
            mean_erosion,
            tracked_bin,
            tracked_h,
            tracked_raw_score,
            tracked_eff_score,
        })
    }

    pub(crate) fn write_habitat_sensation(
        &mut self,
        time_sec: f64,
        landscape: &Landscape,
    ) -> Result<(), String> {
        let sensation = crate::listener_twin::component_weighted_sensation(landscape);
        self.write_record(&ReportRecord::HabitatSensation {
            time_sec,
            harmonicity01: sensation.map(|(h, _)| h),
            roughness01: sensation.map(|(_, r)| r),
        })
    }

    pub(crate) fn write_respond(
        &mut self,
        voice_id: u64,
        generation: u32,
        sample_rate: u32,
        record: &crate::life::voice::pitch_controller::RespondRecord,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::Respond {
            voice_id,
            generation,
            sample_rate,
            record,
        })
    }

    pub(crate) fn write_span_gap(
        &mut self,
        voice_id: u64,
        generation: u32,
        sample_rate: u32,
        transition: &crate::life::span_gap::Transition,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::SpanGap {
            voice_id,
            generation,
            sample_rate,
            transition,
        })
    }

    pub(crate) fn write_flora_span_gap(
        &mut self,
        flora_id: u64,
        sample_rate: u32,
        transition: &crate::life::span_gap::Transition,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::FloraSpanGap {
            flora_id,
            generation: 0,
            sample_rate,
            transition,
        })
    }

    pub(crate) fn write_rain_field(
        &mut self,
        time_sec: f64,
        rain: &crate::life::rain::Rain,
        space: &crate::core::log2space::Log2Space,
    ) -> Result<(), String> {
        let trace = &rain.field_trace;
        self.write_record(&ReportRecord::RainField {
            time_sec,
            rain_id: rain.id(),
            fmin_hz: space.fmin,
            bins_per_octave: space.bins_per_oct,
            first_bin: trace.first_bin,
            n_bins: trace.mass.len(),
            observed: trace.source == "observed",
            source: trace.source,
            raw_score: &trace.raw_score,
            eff_score: &trace.eff_score,
            mass: &trace.mass,
            object_hz: rain.object_hz().collect(),
        })
    }

    pub(crate) fn write_rain_impact(
        &mut self,
        rain_id: u64,
        sample: u64,
        sample_rate: u32,
        impact: &crate::life::rain::ImpactRecord,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::RainImpact {
            rain_id,
            sample,
            sample_rate,
            centre_hz: impact.centre_hz,
            first_mode_hz: impact.first_mode_hz,
            ring_gain: impact.ring_gain,
            level: impact.level,
            object: impact.object,
            object_hz: impact.object_hz,
            replaced: impact.replaced,
            replace_blocked: impact.replace_blocked,
            meter_weight: impact.meter_weight,
            beat_phase: impact.beat_phase,
        })?;
        self.rain_impact_count += 1;
        Ok(())
    }

    pub(crate) fn write_habituation_scan(
        &mut self,
        time_sec: f64,
        landscape: &crate::core::landscape::Landscape,
    ) -> Result<(), String> {
        let space = &landscape.acoustic.space;
        for (scan, name) in [
            (
                &landscape.acoustic.perc_habituation_state_scan,
                "state_scan",
            ),
            (&landscape.acoustic.consonance_field_score, "raw_score_scan"),
            (
                &landscape.acoustic.consonance_field_score_eff,
                "eff_score_scan",
            ),
        ] {
            space.assert_scan_len_named(scan, name);
        }
        if !landscape.acoustic.onset_habituation_state_scan.is_empty() {
            space.assert_scan_len(&landscape.acoustic.onset_habituation_state_scan);
            self.write_record(&ReportRecord::OnsetHabituationScan {
                time_sec,
                observation_end: landscape.acoustic.onset_habituation_end,
                known: landscape.acoustic.onset_habituation_known,
                fmin_hz: space.fmin,
                bins_per_octave: space.bins_per_oct,
                state_scan: &landscape.acoustic.onset_habituation_state_scan,
            })?;
        }
        // Borrow the scans; reporting must not add a per-hop snapshot allocation.
        self.write_record(&ReportRecord::HabituationScan {
            time_sec,
            fmin_hz: space.fmin,
            bins_per_octave: space.bins_per_oct,
            n_bins: space.n_bins(),
            state_scan: &landscape.acoustic.perc_habituation_state_scan,
            raw_score_scan: &landscape.acoustic.consonance_field_score,
            eff_score_scan: &landscape.acoustic.consonance_field_score_eff,
        })
    }

    #[cfg(feature = "native")]
    pub fn write_rhythm_summary(&mut self) -> Result<(), String> {
        if self.rhythm_summary_written {
            return Ok(());
        }
        let summary = summarize_rhythm(&self.rhythm_onsets, &self.rhythm_observations, None);
        self.write_summary_record(&summary)?;

        let mut populations = BTreeSet::new();
        for onset in &self.rhythm_onsets {
            populations.insert(onset.population_id);
        }
        for population_id in populations {
            let summary = summarize_rhythm(
                &self.rhythm_onsets,
                &self.rhythm_observations,
                Some(population_id),
            );
            self.write_summary_record(&summary)?;
        }
        self.rhythm_summary_written = true;
        Ok(())
    }

    /// Emit a trajectory-aware summary of listener beat confidence. Entrainment
    /// is a process, so a grand mean over the run blurs warmup, settled lock,
    /// and voice die-off together; the peak and a late-window mean capture the
    /// shape instead.
    #[cfg(feature = "native")]
    pub fn write_listener_confidence_summary(&mut self) -> Result<(), String> {
        let samples = &self.listener_beat_confidence;
        if samples.is_empty() {
            return Ok(());
        }
        let window_start_sec = samples.first().map(|s| s.0).unwrap_or(0.0);
        let window_end_sec = samples.last().map(|s| s.0).unwrap_or(window_start_sec);
        let span = (window_end_sec - window_start_sec).max(0.0);
        let late_cutoff = window_start_sec + 0.75 * span;

        let mut peak = 0.0f32;
        let mut late_sum = 0.0f32;
        let mut late_n = 0usize;
        for &(t, c) in samples {
            peak = peak.max(c);
            if t >= late_cutoff {
                late_sum += c;
                late_n += 1;
            }
        }
        let beat_confidence_late_mean = if late_n > 0 {
            late_sum / late_n as f32
        } else {
            0.0
        };

        self.write_record(&ReportRecord::ListenerConfidenceSummary {
            window_start_sec,
            window_end_sec,
            sample_count: samples.len(),
            beat_confidence_peak: peak,
            beat_confidence_late_mean,
        })
    }

    #[cfg(feature = "native")]
    fn write_summary_record(&mut self, summary: &RhythmSummary) -> Result<(), String> {
        let scene = summary.population_id.is_none();
        let observations = if scene {
            self.rhythm_observations.as_slice()
        } else {
            &[]
        };
        self.write_record(&ReportRecord::RhythmSummary {
            time_sec: observations.last().map_or(summary.time_sec, |o| o.time_sec),
            window_start_sec: (summary.onset_count > 0).then_some(summary.window_start_sec),
            window_end_sec: (summary.onset_count > 0).then_some(summary.window_end_sec),
            observation_start_sec: observations.first().map(|o| o.time_sec),
            observation_end_sec: observations.last().map(|o| o.time_sec),
            population_id: summary.population_id,
            onset_count: summary.onset_count,
            onset_density_hz: (summary.window_end_sec > summary.window_start_sec)
                .then_some(summary.onset_density_hz),
            rain_impact_count: scene.then_some(self.rain_impact_count),
            flora_samples: scene.then_some(self.flora_samples),
            ioi_mean_sec: summary.ioi_mean_sec,
            ioi_cv: summary.ioi_cv,
            beat_stability: summary.beat_stability,
            mean_plv: summary.mean_plv,
            kuramoto_order_mean: summary.kuramoto_order_mean,
            kuramoto_order_max: summary.kuramoto_order_max,
            sync_emergence_sec: summary.sync_emergence_sec,
            burstiness: summary.burstiness,
            one_over_f_slope: summary.one_over_f_slope,
            ioi_one_over_f_slope: summary.ioi_one_over_f_slope,
        })
    }

    #[cfg(feature = "native")]
    pub fn flush(&mut self) -> Result<(), String> {
        self.writer
            .flush()
            .map_err(|err| format!("flush report: {err}"))
    }

    pub(crate) fn write_harmonic_clock(
        &mut self,
        now: u64,
        observed_end: Option<u64>,
        observed: bool,
        ticks: &[u64],
    ) -> Result<(), String> {
        self.write_record(&serde_json::json!({"type": "harmonic_rhythm", "hop_start": now,
            "observed_end": observed_end, "source": if observed { "observed" } else { "prior_only" }, "ticks": ticks}))
    }

    pub(crate) fn write_harmonic_voice(
        &mut self,
        id: u64,
        generation: u32,
        event: &super::harmonic_rhythm::VoiceEvent,
    ) -> Result<(), String> {
        self.write_record(&serde_json::json!({"type": "harmonic_voice", "voice_id": id, "generation": generation, "event": event}))
    }

    pub(crate) fn begin_room_hop(&mut self) {
        self.pending_hop.clear();
        self.staging_hop = true;
    }

    pub(crate) fn publish_room_hop(&mut self) -> Result<(), String> {
        self.staging_hop = false;
        self.writer
            .write_all(&self.pending_hop)
            .map_err(|e| format!("write room hop report: {e}"))
    }

    fn write_record<T: Serialize>(&mut self, record: &T) -> Result<(), String> {
        let writer: &mut dyn Write = if self.staging_hop {
            &mut self.pending_hop
        } else {
            &mut self.writer
        };
        serde_json::to_writer(&mut *writer, record)
            .map_err(|err| format!("encode report record: {err}"))?;
        writer
            .write_all(b"\n")
            .map_err(|err| format!("write report newline: {err}"))?;
        Ok(())
    }
}

#[cfg(feature = "research")]
impl JsonlReporter {
    pub(crate) fn write_pitch_set(
        &mut self,
        voice_id: u64,
        generation: u32,
        sample_rate: u32,
        record: &crate::core::tonal_context::pitch_set::Decision,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::PitchSet {
            voice_id,
            generation,
            sample_rate,
            record,
        })
    }

    pub(crate) fn write_tonal_context(
        &mut self,
        voice_id: u64,
        generation: u32,
        sample_rate: u32,
        record: &crate::core::tonal_context::Record,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::TonalContext {
            voice_id,
            generation,
            sample_rate,
            record,
        })
    }

    pub(crate) fn write_dwell(
        &mut self,
        voice_id: u64,
        generation: u32,
        sample_rate: u32,
        state: &crate::life::voice::pitch_controller::DwellRecord,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::Dwell {
            voice_id,
            generation,
            sample_rate,
            state,
        })
    }

    pub(crate) fn write_phrase_boundary(
        &mut self,
        boundary: &crate::life::phrase_boundary::Boundary,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::PhraseBoundary { boundary })
    }

    pub(crate) fn write_phrase_execution(
        &mut self,
        receipt: &crate::life::phrase_boundary::Receipt,
    ) -> Result<(), String> {
        self.write_record(&ReportRecord::PhraseExecution { receipt })
    }

    pub(crate) fn write_melodic_continuity(
        &mut self,
        voice_id: u64,
        generation: u32,
        sample_rate: u32,
        me: &mut crate::life::melodic_continuity::MelodicContinuity,
        emit_executions: bool,
    ) -> Result<(), String> {
        let changed = !me.executions.is_empty() || !me.decisions.is_empty();
        for record in me.executions.drain(..) {
            if emit_executions {
                self.write_record(&ReportRecord::SelfExecution {
                    sample_rate,
                    record: &record,
                })?;
            }
        }
        for record in me.decisions.drain(..) {
            self.write_record(&ReportRecord::MelodicContinuity {
                voice_id,
                generation,
                sample_rate,
                record: &record,
            })?;
        }
        if changed {
            self.write_record(&ReportRecord::MelodicContinuityState {
                voice_id,
                generation,
                epoch: me.epoch,
                retained_onsets: me.prefix.n,
                resource_stopped: me.resource_stopped,
                reason: me.reason,
            })?;
        }
        Ok(())
    }

    pub(crate) fn write_own_sequence(
        &mut self,
        voice_id: u64,
        generation: u32,
        sample_rate: u32,
        sequence: &mut crate::life::own_sequence::OwnSequence,
        decisions: &mut Vec<crate::life::own_sequence::SequenceDecision>,
    ) -> Result<(), String> {
        let changed = !sequence.executions.is_empty() || !decisions.is_empty();
        for record in sequence.executions.drain(..) {
            self.write_record(&ReportRecord::SelfExecution {
                sample_rate,
                record: &record,
            })?;
        }
        for record in sequence.learning.drain(..) {
            self.write_record(&ReportRecord::OwnSequenceLearning {
                voice_id,
                generation,
                sample_rate,
                record: &record,
            })?;
        }
        for record in decisions.drain(..) {
            self.write_record(&ReportRecord::OwnSequence {
                voice_id,
                generation,
                sample_rate,
                record: &record,
            })?;
        }
        if changed {
            self.write_record(&ReportRecord::OwnSequenceState {
                voice_id,
                generation,
                epoch: sequence.epoch,
                history_version: sequence.version,
                retained_intervals: sequence.model.symbols.len(),
                resource_stopped: sequence.resource_stopped,
                reason: sequence.reason,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
pub fn summarize_rhythm_onsets(
    onsets: &[OnsetSample],
    population_id: Option<u64>,
) -> RhythmSummary {
    summarize_rhythm(onsets, &[], population_id)
}

#[cfg(any(test, feature = "native"))]
pub fn summarize_rhythm(
    onsets: &[OnsetSample],
    observations: &[RhythmObservation],
    population_id: Option<u64>,
) -> RhythmSummary {
    let filtered: Vec<&OnsetSample> = onsets
        .iter()
        .filter(|onset| match population_id {
            Some(id) => onset.population_id == id,
            None => true,
        })
        .collect();

    let mut times: Vec<f64> = filtered
        .iter()
        .filter_map(|onset| onset.time_sec.is_finite().then_some(onset.time_sec))
        .collect();
    times.sort_by(|a, b| a.total_cmp(b));

    let window_start_sec = times.first().copied().unwrap_or(0.0);
    let window_end_sec = times.last().copied().unwrap_or(window_start_sec);
    let window_duration = (window_end_sec - window_start_sec).max(0.0);
    let onset_count = filtered.len();
    let onset_density_hz = if window_duration > f64::EPSILON {
        (onset_count as f64 / window_duration) as f32
    } else {
        0.0
    };

    let iois: Vec<f32> = times
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).max(0.0) as f32)
        .collect();
    let (ioi_mean_sec, ioi_std_sec) = mean_and_std(&iois).unwrap_or((0.0, 0.0));
    let has_ioi = !iois.is_empty() && ioi_mean_sec.is_finite() && ioi_mean_sec > f32::EPSILON;
    let ioi_cv = if has_ioi {
        Some(ioi_std_sec / ioi_mean_sec)
    } else {
        None
    };
    let beat_stability = ioi_cv.map(|cv| (1.0 - cv).clamp(0.0, 1.0));
    let burstiness = if has_ioi {
        let denom = ioi_std_sec + ioi_mean_sec;
        if denom > f32::EPSILON {
            Some((ioi_std_sec - ioi_mean_sec) / denom)
        } else {
            None
        }
    } else {
        None
    };

    let plvs: Vec<f32> = filtered
        .iter()
        .filter_map(|onset| onset.plv.filter(|value| value.is_finite()))
        .collect();
    let mean_plv = mean_and_std(&plvs).map(|(mean, _)| mean);
    let observation_summary = (population_id.is_none())
        .then(|| summarize_rhythm_observations(observations))
        .flatten();
    let one_over_f_slope = estimate_one_over_f_slope(&times);
    let ioi_one_over_f_slope = estimate_voice_ioi_one_over_f_slope(&filtered);

    RhythmSummary {
        time_sec: window_end_sec,
        window_start_sec,
        window_end_sec,
        population_id,
        onset_count,
        onset_density_hz,
        ioi_mean_sec: has_ioi.then_some(ioi_mean_sec),
        ioi_cv,
        beat_stability,
        mean_plv,
        kuramoto_order_mean: observation_summary
            .as_ref()
            .and_then(|summary| summary.mean),
        kuramoto_order_max: observation_summary.as_ref().and_then(|summary| summary.max),
        sync_emergence_sec: observation_summary
            .as_ref()
            .and_then(|summary| summary.sync_emergence_sec),
        burstiness,
        one_over_f_slope,
        ioi_one_over_f_slope,
    }
}

#[cfg(any(test, feature = "native"))]
#[derive(Debug, Clone, Copy)]
struct RhythmObservationSummary {
    mean: Option<f32>,
    max: Option<f32>,
    sync_emergence_sec: Option<f64>,
}

#[cfg(any(test, feature = "native"))]
fn summarize_rhythm_observations(
    observations: &[RhythmObservation],
) -> Option<RhythmObservationSummary> {
    let mut values: Vec<(f64, f32)> = observations
        .iter()
        .filter_map(|observation| {
            let r = observation.kuramoto_order_r?;
            (observation.time_sec.is_finite()
                && r.is_finite()
                && observation.kuramoto_active_count > 0)
                .then_some((observation.time_sec, r.clamp(0.0, 1.0)))
        })
        .collect();
    values.sort_by(|a, b| a.0.total_cmp(&b.0));
    if values.is_empty() {
        return None;
    }

    let mean = values.iter().map(|(_, r)| *r).sum::<f32>() / values.len() as f32;
    let max = values
        .iter()
        .map(|(_, r)| *r)
        .fold(0.0f32, |acc, value| acc.max(value));
    let sync_emergence_sec = sync_emergence_sec(&values, 0.70, 2.0);

    Some(RhythmObservationSummary {
        mean: Some(mean),
        max: Some(max),
        sync_emergence_sec,
    })
}

#[cfg(any(test, feature = "native"))]
fn sync_emergence_sec(values: &[(f64, f32)], threshold: f32, min_duration_sec: f64) -> Option<f64> {
    let mut run_start = None;
    for &(time_sec, order) in values {
        if order >= threshold {
            let start = *run_start.get_or_insert(time_sec);
            if time_sec - start >= min_duration_sec {
                return Some(start);
            }
        } else {
            run_start = None;
        }
    }
    None
}

#[cfg(any(test, feature = "native"))]
fn estimate_one_over_f_slope(times: &[f64]) -> Option<f32> {
    if times.len() < 8 {
        return None;
    }
    let start = *times.first()?;
    let end = *times.last()?;
    let duration = end - start;
    if !duration.is_finite() || duration <= f64::EPSILON {
        return None;
    }

    let bin_count = ((duration / 0.5).round() as usize).clamp(16, 128);
    let mut counts = vec![0.0f32; bin_count];
    for &time in times {
        if !time.is_finite() {
            continue;
        }
        let pos = ((time - start) / duration).clamp(0.0, 1.0);
        let idx = ((pos * bin_count as f64).floor() as usize).min(bin_count - 1);
        counts[idx] += 1.0;
    }
    estimate_series_power_slope(&counts)
}

#[cfg(any(test, feature = "native"))]
fn estimate_ioi_one_over_f_slope(iois: &[f32]) -> Option<f32> {
    estimate_series_power_slope(iois)
}

#[cfg(any(test, feature = "native"))]
fn estimate_voice_ioi_one_over_f_slope(onsets: &[&OnsetSample]) -> Option<f32> {
    let mut by_voice: BTreeMap<(u64, u64, u32), Vec<f64>> = BTreeMap::new();
    for onset in onsets {
        if onset.time_sec.is_finite() {
            by_voice
                .entry((onset.population_id, onset.voice_id, onset.generation))
                .or_default()
                .push(onset.time_sec);
        }
    }

    let mut slopes = Vec::new();
    for times in by_voice.values_mut() {
        times.sort_by(|a, b| a.total_cmp(b));
        let iois: Vec<f32> = times
            .windows(2)
            .map(|pair| (pair[1] - pair[0]).max(0.0) as f32)
            .collect();
        if let Some(slope) = estimate_ioi_one_over_f_slope(&iois) {
            slopes.push(slope);
        }
    }
    mean_and_std(&slopes).map(|(mean, _)| mean)
}

#[cfg(any(test, feature = "native"))]
fn estimate_series_power_slope(values: &[f32]) -> Option<f32> {
    let mut values: Vec<f32> = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    if values.len() < 8 {
        return None;
    }
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    for value in &mut values {
        *value -= mean;
    }
    let n_values = values.len();
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for k in 1..(n_values / 2) {
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (n, value) in values.iter().copied().enumerate() {
            let phase = std::f32::consts::TAU * k as f32 * n as f32 / n_values as f32;
            re += value * phase.cos();
            im -= value * phase.sin();
        }
        let power = re * re + im * im;
        if power > 1e-8 && power.is_finite() {
            xs.push((k as f32 / n_values as f32).ln());
            ys.push(power.ln());
        }
    }
    linear_regression_slope(&xs, &ys)
}

#[cfg(any(test, feature = "native"))]
fn linear_regression_slope(xs: &[f32], ys: &[f32]) -> Option<f32> {
    if xs.len() != ys.len() || xs.len() < 3 {
        return None;
    }
    let n = xs.len() as f32;
    let mean_x = xs.iter().sum::<f32>() / n;
    let mean_y = ys.iter().sum::<f32>() / n;
    let mut cov = 0.0f32;
    let mut var = 0.0f32;
    for (&x, &y) in xs.iter().zip(ys) {
        let dx = x - mean_x;
        cov += dx * (y - mean_y);
        var += dx * dx;
    }
    (var > f32::EPSILON).then_some(cov / var)
}

#[cfg(any(test, feature = "native"))]
fn mean_and_std(values: &[f32]) -> Option<(f32, f32)> {
    if values.is_empty() {
        return None;
    }
    let mut sum = 0.0f32;
    let mut n = 0usize;
    for value in values.iter().copied().filter(|value| value.is_finite()) {
        sum += value;
        n += 1;
    }
    if n == 0 {
        return None;
    }
    let mean = sum / n as f32;
    let variance = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .map(|value| {
            let d = value - mean;
            d * d
        })
        .sum::<f32>()
        / n as f32;
    Some((mean, variance.max(0.0).sqrt()))
}

pub fn summarize_populations(
    voices: &[Voice],
    active_population_ids: &[u64],
    landscape: &Landscape,
    time_sec: f64,
) -> Vec<PopulationStepSummary> {
    #[derive(Default)]
    struct PopulationAccum {
        count: usize,
        sum_freq: f32,
        sum_score: f32,
        sum_level: f32,
        bins: BTreeMap<usize, usize>,
    }

    let mut by_population: BTreeMap<u64, PopulationAccum> = active_population_ids
        .iter()
        .copied()
        .map(|population_id| (population_id, PopulationAccum::default()))
        .collect();
    for agent in voices {
        if !agent.is_alive() {
            continue;
        }
        let freq_hz = agent.body.base_freq_hz();
        let population = by_population
            .entry(agent.metadata.population_id)
            .or_default();
        population.count += 1;
        population.sum_freq += freq_hz;
        let landscape = landscape.at_site(agent.effective_control.body.site_id);
        population.sum_score += landscape.evaluate_pitch_score(freq_hz);
        population.sum_level += landscape.evaluate_pitch_level(freq_hz);
        if let Some(bin) = landscape.acoustic.space.index_of_freq(freq_hz) {
            *population.bins.entry(bin).or_default() += 1;
        }
    }

    by_population
        .into_iter()
        .map(|(population_id, population)| {
            let inv = if population.count > 0 {
                1.0 / population.count as f32
            } else {
                0.0
            };
            let mut entropy = 0.0f32;
            for count in population.bins.values().copied() {
                if count == 0 || population.count == 0 {
                    continue;
                }
                let p = count as f32 / population.count as f32;
                entropy -= p * p.log2();
            }
            PopulationStepSummary {
                time_sec,
                population_id,
                alive_count: population.count,
                mean_freq_hz: population.sum_freq * inv,
                mean_c_field_score: population.sum_score * inv,
                mean_c_field_level: population.sum_level * inv,
                freq_entropy_log2: entropy,
            }
        })
        .collect()
}

pub fn scaffold_mode_name(config: ScaffoldConfig) -> &'static str {
    match config {
        ScaffoldConfig::Off => "off",
        ScaffoldConfig::Shared { .. } => "shared",
        ScaffoldConfig::Scrambled { .. } => "scrambled",
    }
}

pub fn scaffold_phase_0_1(
    config: ScaffoldConfig,
    tick: Tick,
    fs: f32,
    frame_idx: u64,
) -> Option<f32> {
    match config {
        ScaffoldConfig::Off => None,
        ScaffoldConfig::Shared { freq_hz } => {
            Some(((tick as f64) * freq_hz.max(0.0) as f64 / fs as f64).fract() as f32)
        }
        ScaffoldConfig::Scrambled { seed, .. } => {
            let phase = hash01(seed ^ frame_idx.rotate_left(17));
            Some(phase)
        }
    }
}

pub fn onset_samples_from_batches(
    voices: &[Voice],
    batches: &[crate::life::voice::PhonationBatch],
    sample_rate: f32,
    scaffold: ScaffoldConfig,
    frame_idx: u64,
) -> Vec<OnsetSample> {
    let mut by_agent = BTreeMap::new();
    for agent in voices {
        by_agent.insert(agent.id(), agent);
    }

    let scaffold_mode = scaffold_mode_name(scaffold);
    let mut out = Vec::new();
    for batch in batches {
        let Some(agent) = by_agent.get(&batch.source_id).copied() else {
            continue;
        };
        let plv = None;
        let freq_hz = agent.body.base_freq_hz();
        for onset in &batch.onsets {
            let freq_hz = if agent.reports_onset_pitch() {
                batch
                    .tones
                    .iter()
                    .find(|tone| tone.onset == onset.onset_tick)
                    .map_or(freq_hz, |tone| tone.freq_hz)
            } else {
                freq_hz
            };
            let time_sec = onset.onset_tick as f64 / sample_rate as f64;
            out.push(OnsetSample {
                time_sec,
                onset_frame: onset.onset_tick,
                population_id: agent.metadata.population_id,
                voice_id: agent.id(),
                generation: agent.metadata.generation,
                freq_hz,
                strength: onset.strength,
                plv,
                scaffold_mode,
                scaffold_phase_0_1: scaffold_phase_0_1(
                    scaffold,
                    onset.onset_tick,
                    sample_rate,
                    frame_idx,
                ),
            });
        }
    }
    out
}

fn hash01(mut x: u64) -> f32 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x as f64 / u64::MAX as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indefinite_shared_scaffold_preserves_phase_at_large_tick() {
        let tick = (1u64 << 40) + 512;
        let fs = 48_000.0f32;
        let freq = 2.0f32;
        let phase = scaffold_phase_0_1(
            ScaffoldConfig::Shared { freq_hz: freq },
            tick,
            fs,
            tick / 512,
        )
        .unwrap();
        let expected = ((tick as f64) * freq as f64 / fs as f64).fract() as f32;
        assert!((phase - expected).abs() < 1e-6, "{phase} != {expected}");
    }

    fn onset(time_sec: f64, plv: Option<f32>) -> OnsetSample {
        OnsetSample {
            time_sec,
            onset_frame: (time_sec * 48_000.0).round() as u64,
            population_id: 1,
            voice_id: 1,
            generation: 0,
            freq_hz: 440.0,
            strength: 1.0,
            plv,
            scaffold_mode: "off",
            scaffold_phase_0_1: None,
        }
    }

    #[test]
    fn population_step_keeps_active_population_visible_when_empty() {
        let landscape = Landscape::default();
        let steps = summarize_populations(&[], &[7], &landscape, 1.5);

        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].population_id, 7);
        assert_eq!(steps[0].alive_count, 0);
        assert_eq!(steps[0].mean_freq_hz, 0.0);
    }

    fn rhythm_observation(time_sec: f64, order: Option<f32>) -> RhythmObservation {
        RhythmObservation {
            time_sec,
            kuramoto_order_r: order,
            kuramoto_active_count: order.map(|_| 4).unwrap_or(0),
            onsets_in_hop: 0,
            theta_hz: Some(6.0),
            delta_hz: Some(1.0),
            env_open: 1.0,
            env_level: 1.0,
            measure_hz: None,
            measure_phase: 0.0,
            measure_confidence: 0.0,
            measure_ratio: 0,
        }
    }

    #[test]
    fn habituation_scan_serializes_fixed_coordinates_and_rejects_misalignment() {
        use crate::core::landscape::Landscape;
        use crate::core::log2space::Log2Space;
        let path = std::env::temp_dir().join(format!(
            "conchordal-hab-scan-{}-{}.jsonl",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut reporter = JsonlReporter::create(path.to_str().unwrap()).unwrap();
        let mut landscape = Landscape::new(Log2Space::new(55.0, 110.0, 1));
        landscape.acoustic.perc_habituation_state_scan = vec![0.25, 0.5];
        landscape.acoustic.consonance_field_score = vec![-0.2, 0.8];
        landscape.acoustic.consonance_field_score_eff = vec![-0.15, 0.4];
        reporter.write_habituation_scan(2.0, &landscape).unwrap();
        reporter.flush().unwrap();
        let value: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(value["fmin_hz"], 55.0);
        assert_eq!(value["bins_per_octave"], 1);
        assert_eq!(value["n_bins"], 2);
        for key in ["state_scan", "raw_score_scan", "eff_score_scan"] {
            assert_eq!(value[key].as_array().unwrap().len(), 2);
        }
        assert_eq!(value["state_scan"][1], 0.5);
        assert_eq!(value["eff_score_scan"][1], 0.4);
        for index in 0..3 {
            let mut broken = landscape.clone();
            match index {
                0 => {
                    broken.acoustic.perc_habituation_state_scan.pop();
                }
                1 => {
                    broken.acoustic.consonance_field_score.pop();
                }
                _ => {
                    broken.acoustic.consonance_field_score_eff.pop();
                }
            }
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    reporter.write_habituation_scan(3.0, &broken).unwrap();
                }))
                .is_err()
            );
        }
        drop(reporter);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn shared_scaffold_phase_wraps_consistently() {
        let phase =
            scaffold_phase_0_1(ScaffoldConfig::Shared { freq_hz: 2.0 }, 36_000, 48_000.0, 0)
                .expect("shared scaffold phase");
        assert!((phase - 0.5).abs() <= 1e-6);
    }

    #[test]
    fn scrambled_scaffold_phase_is_frame_stable() {
        let config = ScaffoldConfig::Scrambled {
            freq_hz: 3.0,
            seed: 17,
        };
        let a = scaffold_phase_0_1(config, 0, 48_000.0, 42).expect("phase");
        let b = scaffold_phase_0_1(config, 99 * 48_000, 48_000.0, 42).expect("phase");
        let c = scaffold_phase_0_1(config, 99 * 48_000, 48_000.0, 43).expect("phase");
        assert!((a - b).abs() <= f32::EPSILON);
        assert!((a - c).abs() > f32::EPSILON);
    }

    #[test]
    fn regular_iois_have_high_beat_stability() {
        let onsets = vec![
            onset(0.0, None),
            onset(0.5, None),
            onset(1.0, None),
            onset(1.5, None),
        ];

        let summary = summarize_rhythm_onsets(&onsets, None);

        assert_eq!(summary.onset_count, 4);
        assert!((summary.ioi_mean_sec.unwrap() - 0.5).abs() <= 1e-6);
        assert!(summary.ioi_cv.unwrap().abs() <= 1e-6);
        assert!((summary.beat_stability.unwrap() - 1.0).abs() <= 1e-6);
        assert!(summary.burstiness.unwrap() < -0.99);
    }

    #[test]
    fn irregular_iois_reduce_stability_and_set_burstiness() {
        let onsets = vec![
            onset(0.0, None),
            onset(0.25, None),
            onset(1.25, None),
            onset(2.25, None),
        ];

        let summary = summarize_rhythm_onsets(&onsets, None);

        let stability = summary.beat_stability.unwrap();
        assert!(stability > 0.0);
        assert!(stability < 0.8);
        assert!(summary.ioi_cv.unwrap() > 0.2);
        assert!(summary.burstiness.unwrap().abs() > 0.1);
    }

    #[test]
    fn empty_and_single_onset_windows_are_defined() {
        let empty = summarize_rhythm_onsets(&[], None);
        assert_eq!(empty.onset_count, 0);
        assert_eq!(empty.onset_density_hz, 0.0);
        assert!(empty.ioi_mean_sec.is_none());
        assert!(empty.beat_stability.is_none());

        let single = summarize_rhythm_onsets(&[onset(2.0, None)], None);
        assert_eq!(single.onset_count, 1);
        assert_eq!(single.window_start_sec, 2.0);
        assert_eq!(single.window_end_sec, 2.0);
        assert!(single.ioi_mean_sec.is_none());
        assert!(single.beat_stability.is_none());
    }

    #[test]
    fn mean_plv_ignores_missing_values() {
        let onsets = vec![
            onset(0.0, Some(0.5)),
            onset(0.5, None),
            onset(1.0, Some(0.9)),
        ];

        let summary = summarize_rhythm_onsets(&onsets, None);

        assert!((summary.mean_plv.unwrap() - 0.7).abs() <= 1e-6);
    }

    #[test]
    fn population_filter_limits_rhythm_summary() {
        let mut onsets = vec![onset(0.0, None), onset(1.0, None)];
        let mut other = onset(10.0, None);
        other.population_id = 2;
        onsets.push(other);

        let summary = summarize_rhythm_onsets(&onsets, Some(1));

        assert_eq!(summary.population_id, Some(1));
        assert_eq!(summary.onset_count, 2);
        assert_eq!(summary.window_end_sec, 1.0);
    }

    #[test]
    fn rhythm_observations_populate_kuramoto_summary() {
        let onsets = vec![onset(0.0, None), onset(1.0, None), onset(2.0, None)];
        let observations = vec![
            rhythm_observation(0.0, Some(0.2)),
            rhythm_observation(1.0, Some(0.8)),
            rhythm_observation(2.0, Some(0.9)),
            rhythm_observation(3.0, Some(0.85)),
        ];

        let summary = summarize_rhythm(&onsets, &observations, None);

        assert!((summary.kuramoto_order_mean.unwrap() - 0.6875).abs() <= 1e-6);
        assert!((summary.kuramoto_order_max.unwrap() - 0.9).abs() <= 1e-6);
        assert_eq!(summary.sync_emergence_sec, Some(1.0));
    }

    #[test]
    fn population_filtered_summary_omits_global_kuramoto_fields() {
        let onsets = vec![onset(0.0, None), onset(1.0, None), onset(2.0, None)];
        let observations = vec![rhythm_observation(0.0, Some(0.9))];

        let summary = summarize_rhythm(&onsets, &observations, Some(1));

        assert!(summary.kuramoto_order_mean.is_none());
        assert!(summary.sync_emergence_sec.is_none());
    }

    #[test]
    fn one_over_f_slope_estimate_is_finite_for_multiscale_onsets() {
        let mut onsets = Vec::new();
        for block in 0..32 {
            let base = block as f64;
            onsets.push(onset(base, None));
            if block % 2 == 0 {
                onsets.push(onset(base + 0.08, None));
            }
            if block % 4 == 0 {
                onsets.push(onset(base + 0.16, None));
            }
            if block % 8 == 0 {
                onsets.push(onset(base + 0.24, None));
            }
        }

        let summary = summarize_rhythm_onsets(&onsets, None);

        assert!(
            summary
                .one_over_f_slope
                .is_some_and(|slope| slope.is_finite())
        );
    }

    #[test]
    fn ioi_one_over_f_slope_estimate_is_finite_for_multiscale_iois() {
        let mut time = 0.0;
        let mut onsets = vec![onset(time, None)];
        for step in 0..48 {
            let ioi = 0.18
                + if step % 2 == 0 { 0.03 } else { 0.0 }
                + if step % 4 == 0 { 0.05 } else { 0.0 }
                + if step % 8 == 0 { 0.08 } else { 0.0 };
            time += ioi;
            onsets.push(onset(time, None));
        }

        let summary = summarize_rhythm_onsets(&onsets, None);

        assert!(
            summary
                .ioi_one_over_f_slope
                .is_some_and(|slope| slope.is_finite())
        );
    }

    /// The record is a newtype variant, so serde injects the tag and then flattens
    /// the sample's fields. Pin the encoding: consumers parse these key names.
    #[test]
    fn listener_state_record_stays_flat_and_tagged() {
        let sample = ListenerStateSample {
            prediction: Default::default(),
            tonal_context: None,
            tonal_context_end: None,
            time_sec: 1.25,
            generated_frame_id: 7,
            analysis_frame_id: 5,
            analysis_lag_frames: 2,
            stability_level: 0.5,
            nearby_improvement_level: 0.125,
            static_pull_level: 0.0625,
            attention_level: 0.75,
            beat_hz: 2.5,
            beat_phase: 0.375,
            beat_confidence: 0.875,
            subdivision_ratio: 2,
            subdivision_confidence: 0.25,
            measure_hz: 0.625,
            measure_ratio: 4,
            measure_confidence: 0.1875,
        };
        let json = serde_json::to_string(&ReportRecord::ListenerState(&sample)).unwrap();
        assert_eq!(
            json,
            r#"{"type":"listener_state","prediction":{"forecast":null,"completed":null,"censored":null},"time_sec":1.25,"generated_frame_id":7,"analysis_frame_id":5,"analysis_lag_frames":2,"stability_level":0.5,"nearby_improvement_level":0.125,"static_pull_level":0.0625,"attention_level":0.75,"beat_hz":2.5,"beat_phase":0.375,"beat_confidence":0.875,"subdivision_ratio":2,"subdivision_confidence":0.25,"measure_hz":0.625,"measure_ratio":4,"measure_confidence":0.1875}"#
        );
    }
}
