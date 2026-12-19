#[cfg(feature = "research")]
pub use crate::core::felt_beat::FeltBeatParams;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
#[cfg(feature = "native")]
use std::fs;
#[cfg(feature = "native")]
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioConfig {
    #[serde(default = "AudioConfig::default_latency_ms")]
    pub latency_ms: f32,
    #[serde(default = "AudioConfig::default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default)]
    pub limiter: LimiterSetting,
    /// Optional pre-limiter playback/WAV gain. Omission selects the room-mode calibration.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_gain_db: Option<f32>,
}

impl AudioConfig {
    fn default_latency_ms() -> f32 {
        50.0
    }
    fn default_sample_rate() -> u32 {
        48_000
    }
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            latency_ms: Self::default_latency_ms(),
            sample_rate: Self::default_sample_rate(),
            limiter: LimiterSetting::default(),
            output_gain_db: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "kebab-case")]
pub enum LimiterSetting {
    None,
    SoftClip,
    #[default]
    PeakLimiter,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalysisConfig {
    /// Research observation; omission disables it. Parameters are source figure values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg(feature = "research")]
    pub felt_beat: Option<FeltBeatParams>,
    /// Analysis window in samples: the warm-up after a gap before power and onset
    /// history publish, and the source span of temporal taps. Auditory H/R resolution
    /// is fixed independently of this window.
    #[serde(default = "AnalysisConfig::default_nfft")]
    pub nfft: usize,
    #[serde(default = "AnalysisConfig::default_hop_size")]
    pub hop_size: usize,
    /// S6 subjective-intensity smoothing time constant in milliseconds.
    #[serde(default = "AnalysisConfig::default_tau_ms")]
    pub tau_ms: f32,
}

impl AnalysisConfig {
    fn default_nfft() -> usize {
        16_384
    }
    fn default_hop_size() -> usize {
        512
    }
    fn default_tau_ms() -> f32 {
        10.0
    }
}

impl Default for AnalysisConfig {
    fn default() -> Self {
        Self {
            #[cfg(feature = "research")]
            felt_beat: None,
            nfft: Self::default_nfft(),
            hop_size: Self::default_hop_size(),
            tau_ms: Self::default_tau_ms(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsonanceKernelConfig {
    #[serde(default = "ConsonanceKernelConfig::default_a")]
    pub a: f32,
    #[serde(default = "ConsonanceKernelConfig::default_b")]
    pub b: f32,
    #[serde(default = "ConsonanceKernelConfig::default_c")]
    pub c: f32,
    #[serde(default = "ConsonanceKernelConfig::default_d")]
    pub d: f32,
}

impl ConsonanceKernelConfig {
    fn default_a() -> f32 {
        1.0
    }
    fn default_b() -> f32 {
        -1.35
    }
    fn default_c() -> f32 {
        1.0
    }
    fn default_d() -> f32 {
        0.0
    }
}

impl Default for ConsonanceKernelConfig {
    fn default() -> Self {
        Self {
            a: Self::default_a(),
            b: Self::default_b(),
            c: Self::default_c(),
            d: Self::default_d(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsonanceLevelConfig {
    #[serde(default = "ConsonanceLevelConfig::default_beta")]
    pub beta: f32,
    #[serde(default = "ConsonanceLevelConfig::default_theta")]
    pub theta: f32,
}

impl ConsonanceLevelConfig {
    fn default_beta() -> f32 {
        2.0
    }
    fn default_theta() -> f32 {
        0.0
    }
}

impl Default for ConsonanceLevelConfig {
    fn default() -> Self {
        Self {
            beta: Self::default_beta(),
            theta: Self::default_theta(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ConsonanceFieldConfig {
    #[serde(default)]
    pub kernel: ConsonanceKernelConfig,
    #[serde(default)]
    pub level: ConsonanceLevelConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsonanceDensityConfig {
    /// rho in density kernel H * (1 - rho * R). Used to absorb roughness scale arbitrariness.
    #[serde(default = "ConsonanceDensityConfig::default_roughness_gain")]
    pub roughness_gain: f32,
}

impl ConsonanceDensityConfig {
    fn default_roughness_gain() -> f32 {
        1.0
    }
}

impl Default for ConsonanceDensityConfig {
    fn default() -> Self {
        Self {
            roughness_gain: Self::default_roughness_gain(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HabituationConfig {
    #[serde(default = "HabituationConfig::default_enabled")]
    pub enabled: bool,
    #[serde(default = "HabituationConfig::default_satiation_sec")]
    pub satiation_sec: f32,
    #[serde(default = "HabituationConfig::default_recovery_sec")]
    pub recovery_sec: f32,
    #[serde(default = "HabituationConfig::default_ref_drive")]
    pub ref_drive: f32,
    #[serde(default)]
    pub drive: crate::core::habituation::HabituationDrive,
}

impl HabituationConfig {
    fn default_enabled() -> bool {
        crate::core::habituation::HabituationParams::default().enabled
    }
    fn default_satiation_sec() -> f32 {
        crate::core::habituation::HabituationParams::default().satiation_sec
    }
    fn default_recovery_sec() -> f32 {
        crate::core::habituation::HabituationParams::default().recovery_sec
    }
    fn default_ref_drive() -> f32 {
        crate::core::habituation::HabituationParams::default().ref_drive
    }
}

impl Default for HabituationConfig {
    fn default() -> Self {
        Self {
            drive: Default::default(),
            enabled: Self::default_enabled(),
            satiation_sec: Self::default_satiation_sec(),
            recovery_sec: Self::default_recovery_sec(),
            ref_drive: Self::default_ref_drive(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ConsonanceConfig {
    #[serde(default)]
    pub field: ConsonanceFieldConfig,
    #[serde(default)]
    pub density: ConsonanceDensityConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PsychoAcousticsConfig {
    #[serde(default = "PsychoAcousticsConfig::default_loudness_exp")]
    pub loudness_exp: f32,
    #[serde(default = "PsychoAcousticsConfig::default_roughness_k")]
    pub roughness_k: f32,
    #[serde(default)]
    pub consonance: ConsonanceConfig,
    #[serde(default)]
    pub habituation: HabituationConfig,
}

impl PsychoAcousticsConfig {
    fn default_loudness_exp() -> f32 {
        0.23
    }
    fn default_roughness_k() -> f32 {
        0.428571
    }
}

impl Default for PsychoAcousticsConfig {
    fn default() -> Self {
        Self {
            loudness_exp: Self::default_loudness_exp(),
            roughness_k: Self::default_roughness_k(),
            consonance: ConsonanceConfig::default(),
            habituation: HabituationConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RoomMode {
    Off,
    Presentation,
    Both,
}

impl RoomMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Presentation => "presentation",
            Self::Both => "both",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SelfReturn {
    Strict,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoomConfig {
    pub mode: RoomMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<crate::core::room::RoomKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub self_return: Option<SelfReturn>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct AppConfig {
    /// Input protected from output overwrites when this configuration was read from disk.
    #[cfg(feature = "native")]
    #[serde(skip)]
    pub source_path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub room: Option<RoomConfig>,
    /// Body-weighted energy metabolism; omission leaves the point path unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg(feature = "research")]
    pub body_metabolism: Option<BodyMetabolismConfig>,
    /// Opt-in excitation renderer; omission preserves the legacy path.
    #[serde(default)]
    #[cfg(feature = "research")]
    pub render_prototype: bool,
    /// Raw habitat T2 recurrence for the production meter; independent of group events.
    #[serde(default)]
    #[cfg(feature = "research")]
    pub temporal_meter_t2: bool,
    #[serde(default)]
    pub audio: AudioConfig,
    #[serde(default)]
    pub analysis: AnalysisConfig,
    #[serde(default)]
    pub psychoacoustics: PsychoAcousticsConfig,
    #[serde(default)]
    pub dcc: DccConfig,
    #[serde(default)]
    pub playback: PlaybackConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg(feature = "research")]
    pub temporal_ridge: Option<TemporalRidgeConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg(feature = "research")]
    pub temporal_acoustic: Option<TemporalAcousticConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg(feature = "research")]
    pub temporal_period: Option<TemporalPeriodConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg(feature = "research")]
    pub temporal_t2: Option<TemporalT2Config>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg(feature = "research")]
    pub temporal_body: Option<TemporalBodyConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg(feature = "research")]
    pub temporal_body_prototypes: Option<TemporalBodyPrototypesConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg(feature = "research")]
    pub temporal_onset_comparison: Option<TemporalOnsetComparisonConfig>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(feature = "research")]
pub struct BodyMetabolismConfig {
    #[serde(default)]
    pub enabled: bool,
    pub updates_per_hop: usize,
    pub observation_frames: usize,
    pub representative_hold_sec: f32,
}

/// Which footprint the participation onset comparison consumes (I11-1 §4.10).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
#[cfg(feature = "research")]
pub enum FootprintSource {
    #[default]
    Body,
    Proxy,
}

/// Absent keeps the legacy 64-point proxy path; present selects the bounded comparison.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(feature = "research")]
pub struct TemporalOnsetComparisonConfig {
    #[serde(default)]
    pub footprint: FootprintSource,
    #[serde(default)]
    pub arrival: bool,
    // Omission uses unit weight, matching the context term by convention, not principle.
    pub arrival_weight: Option<f32>,
}

/// Frozen development scales for private body diagnostics; no adopted calibration.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(feature = "research")]
pub struct TemporalBodyConfig {
    pub means: [f64; 6],
    pub deviations: [f64; 6],
    pub accent_means: [f64; 2],
    pub accent_deviations: [f64; 2],
}

/// Frozen descriptive medoids; these do not authorize counterfactual action projections.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(feature = "research")]
pub struct TemporalBodyPrototypesConfig {
    pub model_version: String,
    pub sample_rate: u32,
    pub nfft: usize,
    pub hop_size: usize,
    pub means: [f64; 6],
    pub deviations: [f64; 6],
    pub accent_means: [f64; 2],
    pub accent_deviations: [f64; 2],
    pub medoids: Vec<TemporalBodyMedoid>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(feature = "research")]
pub struct TemporalBodyMedoid {
    pub record_id: String,
    pub raw_values: [f64; 6],
    pub mask: u8,
}

/// Explicit research scales for passive ridge diagnostics, not an adopted fit.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(feature = "research")]
pub struct TemporalRidgeConfig {
    pub means: [f64; 3],
    pub deviations: [f64; 3],
}

/// Frozen inputs for uncalibrated acoustic diagnostics; no implicit fit scales.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(feature = "research")]
pub struct TemporalAcousticConfig {
    pub group_means: [f64; 3],
    pub group_deviations: [f64; 3],
    pub accent_means: [f64; 2],
    pub accent_deviations: [f64; 2],
    pub group_retirement_sec: f64,
    pub inactive_energy_max: f64,
    pub correlation_window_sec: f64,
    pub min_pairs: usize,
    pub min_coverage: f64,
    pub persistence_hops: u8,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[cfg(feature = "research")]
pub enum ArrivalModel {
    Periodic,
}

/// Explicit horizon for the uncalibrated Periodic arrival model.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(feature = "research")]
pub struct TemporalPeriodConfig {
    pub model: ArrivalModel,
    pub horizon_sec: f64,
}

/// Explicit author rules for whole-bus T2 attribution and direct accent events.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg(feature = "research")]
pub struct TemporalT2Config {
    pub component_weights: [f64; 4],
    pub gain: f64,
    pub threshold: f64,
    pub weight_gain: f64,
    pub window: T2Window,
    pub combination: T2Combination,
    pub attribution: T2Attribution,
    pub unknown: T2Unknown,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg(feature = "research")]
pub enum T2Window {
    HopMean,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg(feature = "research")]
pub enum T2Combination {
    PositiveComponentRise,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg(feature = "research")]
pub enum T2Attribution {
    FirstHopMassFraction,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg(feature = "research")]
pub enum T2Unknown {
    Suppress,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DccConfig {
    #[serde(default = "DccConfig::default_coupling_strength")]
    pub coupling_strength: f32,
    #[serde(default = "DccConfig::default_max_temperature_bonus")]
    pub max_temperature_bonus: f32,
}

impl DccConfig {
    fn default_coupling_strength() -> f32 {
        0.0
    }

    fn default_max_temperature_bonus() -> f32 {
        0.10
    }
}

impl Default for DccConfig {
    fn default() -> Self {
        Self {
            coupling_strength: Self::default_coupling_strength(),
            max_temperature_bonus: Self::default_max_temperature_bonus(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlaybackConfig {
    #[serde(default = "PlaybackConfig::default_wait_user_exit")]
    pub wait_user_exit: bool,
    #[serde(default = "PlaybackConfig::default_wait_user_start")]
    pub wait_user_start: bool,
}

impl PlaybackConfig {
    fn default_wait_user_exit() -> bool {
        true
    }
    fn default_wait_user_start() -> bool {
        false
    }
}

impl Default for PlaybackConfig {
    fn default() -> Self {
        Self {
            wait_user_exit: Self::default_wait_user_exit(),
            wait_user_start: Self::default_wait_user_start(),
        }
    }
}

impl AppConfig {
    /// Without a declared room, presentation where the measured responses run (48 kHz), dry elsewhere.
    pub(crate) fn room_mode(&self) -> RoomMode {
        self.room.map(|room| room.mode).unwrap_or(
            if self.audio.sample_rate == crate::core::room::SAMPLE_RATE {
                RoomMode::Presentation
            } else {
                RoomMode::Off
            },
        )
    }

    pub(crate) fn room_kind(&self) -> crate::core::room::RoomKind {
        self.room.and_then(|room| room.kind).unwrap_or_default()
    }

    fn resolved_output_gain_db(&self, has_sites: bool) -> f32 {
        use crate::core::room::RoomKind;
        self.audio
            .output_gain_db
            .unwrap_or_else(|| match (self.room_mode(), self.room_kind()) {
                // Dry calibration: 18 samples x seeds 21..=23, peak 0.6136277.
                (RoomMode::Off, _) => 4.0,
                // Legacy 23.5 m research mix.
                (RoomMode::Both, RoomKind::YorkMinster) if !has_sites => -10.5,
                // The 12 m audience calibration is documented in the README.
                (_, RoomKind::YorkMinster) => -5.0,
                // Presentation calibrations by the same procedure (README); both reuses them.
                (_, RoomKind::MaesHowe) => -0.5,
                (_, RoomKind::StAndrewsLyddington) => -6.5,
                (_, RoomKind::R1ReactorHall) => -11.0,
            })
    }

    pub(crate) fn output_gain(&self, scene_db: f32, has_sites: bool) -> f32 {
        10.0f32.powf((self.resolved_output_gain_db(has_sites) + scene_db) / 20.0)
    }

    #[cfg(feature = "native")]
    pub(crate) fn output_channels(&self) -> usize {
        1 + usize::from(self.room_mode() != RoomMode::Off)
    }

    /// Call after resolving the device, offline or host rate.
    pub(crate) fn validate_runtime(&self) -> Result<()> {
        let required = crate::core::room::SAMPLE_RATE;
        let rate = self.audio.sample_rate;
        ensure!(
            self.room_mode() == RoomMode::Off || rate == required,
            "room requires {required} Hz (runtime rate {rate} Hz)"
        );
        self.validate()
    }

    /// Validate the dimensions shared by the runtime and its analysis streams.
    pub fn validate(&self) -> Result<()> {
        if let Some(room) = self.room {
            ensure!(
                room.mode != RoomMode::Off || room.self_return.is_none(),
                "room.self_return requires an enabled room.mode"
            );
        }
        self.validate_settings()
    }

    /// Validate the parsed settings before a score has selected the room.
    fn validate_settings(&self) -> Result<()> {
        #[cfg(feature = "research")]
        if let Some(p) = self.analysis.felt_beat {
            ensure!(
                p.lambda + p.weak_lambda + p.lambda_0 > 0.0,
                "analysis.felt_beat requires a positive event rate"
            );
            for (name, value, positive) in [
                ("sigma2", p.sigma2, false),
                ("v", p.v, true),
                ("lambda", p.lambda, false),
                ("lambda_0", p.lambda_0, false),
                ("weak_v", p.weak_v, true),
                ("weak_lambda", p.weak_lambda, false),
            ] {
                ensure!(
                    value.is_finite() && if positive { value > 0.0 } else { value >= 0.0 },
                    "analysis.felt_beat.{name} must be finite and {}",
                    if positive { "positive" } else { "nonnegative" }
                );
            }
        }

        let psycho = &self.psychoacoustics;
        for (name, value, minimum) in [
            (
                "psychoacoustics.habituation.satiation_sec",
                psycho.habituation.satiation_sec,
                1e-3,
            ),
            (
                "psychoacoustics.habituation.recovery_sec",
                psycho.habituation.recovery_sec,
                1e-3,
            ),
            (
                "psychoacoustics.habituation.ref_drive",
                psycho.habituation.ref_drive,
                1e-6,
            ),
            ("psychoacoustics.loudness_exp", psycho.loudness_exp, 0.01),
            ("analysis.tau_ms", self.analysis.tau_ms, 1.0),
            ("psychoacoustics.roughness_k", psycho.roughness_k, 1e-6),
            (
                "psychoacoustics.consonance.density.roughness_gain",
                psycho.consonance.density.roughness_gain,
                0.0,
            ),
            (
                "psychoacoustics.consonance.field.level.beta",
                psycho.consonance.field.level.beta,
                0.0,
            ),
            (
                "dcc.max_temperature_bonus",
                self.dcc.max_temperature_bonus,
                0.0,
            ),
        ] {
            ensure!(
                value.is_finite() && value >= minimum,
                "{name} must be finite and at least {minimum}"
            );
        }
        ensure!(
            psycho.consonance.density.roughness_gain <= 1_000_000.0,
            "psychoacoustics.consonance.density.roughness_gain exceeds the kernel limit 1000000"
        );
        let field = &psycho.consonance.field;
        for (name, value) in [
            ("a", field.kernel.a),
            ("b", field.kernel.b),
            ("c", field.kernel.c),
            ("d", field.kernel.d),
            ("beta", field.level.beta),
            ("theta", field.level.theta),
        ] {
            ensure!(
                value.is_finite(),
                "psychoacoustics.consonance.field {name} must be finite"
            );
        }
        ensure!(
            self.dcc.coupling_strength.is_finite()
                && (0.0..=1.0).contains(&self.dcc.coupling_strength),
            "dcc.coupling_strength must be finite and in [0, 1]"
        );
        #[cfg(feature = "research")]
        {
            if let Some(body) = self.body_metabolism.filter(|body| body.enabled) {
                ensure!(
                    body.updates_per_hop > 0,
                    "body_metabolism updates_per_hop must be positive"
                );
                ensure!(
                    body.observation_frames > 0,
                    "body_metabolism observation_frames must be positive"
                );
                ensure!(
                    body.representative_hold_sec.is_finite() && body.representative_hold_sec > 0.,
                    "body_metabolism representative_hold_sec must be finite and positive"
                );
                ensure!(
                    f64::from(body.representative_hold_sec) * f64::from(self.audio.sample_rate)
                        < u64::MAX as f64,
                    "body_metabolism representative hold exceeds the sample clock"
                );
            }
            if let Some(ridge) = self.temporal_ridge {
                ensure!(
                    ridge.means.iter().all(|v| v.is_finite())
                        && ridge.deviations.iter().all(|v| v.is_finite() && *v >= 0.0),
                    "temporal_ridge requires finite means and finite nonnegative deviations"
                );
            }
        }
        ensure!(
            self.audio.sample_rate > 0,
            "audio.sample_rate must be positive"
        );
        // Keep the widest provisional grid whose margin channels are below Nyquist.
        // The minimum production bank retains the integer 16351 Hz rate boundary.
        crate::core::log2space::production_space(self.audio.sample_rate)
            .map_err(anyhow::Error::msg)?;
        ensure!(
            self.audio.latency_ms.is_finite() && self.audio.latency_ms > 0.0,
            "audio.latency_ms must be finite and positive"
        );
        if let Some(db) = self.audio.output_gain_db {
            let gain = 10.0f32.powf(db / 20.0);
            ensure!(
                gain.is_finite() && gain > 0.0,
                "audio.output_gain_db must be finite and yield a finite, positive f32 amplitude gain"
            );
        }
        let buffer_frames =
            self.audio.sample_rate as f64 * self.audio.latency_ms as f64 / 1000.0 * 2.0;
        ensure!(
            buffer_frames < (isize::MAX as usize / std::mem::size_of::<f32>()) as f64,
            "audio.latency_ms exceeds the addressable audio buffer size"
        );
        ensure!(
            self.analysis.hop_size > 0 && self.analysis.hop_size <= self.analysis.nfft,
            "analysis.hop_size must be positive and no greater than analysis.nfft"
        );
        ensure!(
            !std::time::Duration::from_secs_f32(
                self.analysis.hop_size as f32 / self.audio.sample_rate as f32
            )
            .is_zero(),
            "analysis.hop_size / audio.sample_rate must produce a nonzero hop duration"
        );
        #[cfg(feature = "research")]
        {
            if let Some(body) = self.temporal_body {
                crate::temporal_cognition::body::validate(body).map_err(anyhow::Error::msg)?;
                if let Some(acoustic) = self.temporal_acoustic {
                    ensure!(
                        body.accent_means == acoustic.accent_means
                            && body.accent_deviations == acoustic.accent_deviations,
                        "temporal_body and temporal_acoustic must share frozen accent scales"
                    );
                }
            }
            crate::temporal_cognition::body_model::validate(self)?;
            if self.temporal_meter_t2 || self.temporal_t2.is_some() {
                crate::temporal_cognition::t2::Producer::new(self.audio.sample_rate)
                    .map_err(anyhow::Error::msg)?;
            }
            if self.temporal_meter_t2 {
                crate::core::meter::MeterNetwork::continuous_geometry(
                    self.audio.sample_rate,
                    self.analysis.hop_size as u64,
                )
                .map_err(anyhow::Error::msg)?;
            }
            if let Some(t2) = self.temporal_t2 {
                crate::temporal_cognition::t2::validate_config(t2).map_err(anyhow::Error::msg)?;
                ensure!(
                    self.temporal_acoustic.is_some() && self.temporal_period.is_some(),
                    "temporal_t2 requires temporal_acoustic and temporal_period"
                );
            }
            if let Some(acoustic) = self.temporal_acoustic {
                let ridge = self
                    .temporal_ridge
                    .context("temporal_acoustic requires temporal_ridge scales")?;
                crate::temporal_cognition::proposals::frontend::Frontend::configured(
                    crate::core::log2space::Log2Space::new(100.0, 200.0, 1),
                    0,
                    (0, 0),
                    self.audio.sample_rate,
                    self.analysis.hop_size as u64,
                    ridge,
                    acoustic,
                )
                .map_err(anyhow::Error::msg)?;
            }

            if let Some(period) = self.temporal_period {
                ensure!(
                    self.temporal_acoustic.is_some(),
                    "temporal_period requires temporal_acoustic"
                );
                crate::temporal_cognition::arrival::Engine::new(period)
                    .map_err(anyhow::Error::msg)?;
            }
            if let Some(onset) = self.temporal_onset_comparison {
                if let Some(weight) = onset.arrival_weight {
                    ensure!(
                        weight.is_finite() && weight >= 0.,
                        "arrival_weight must be finite and nonnegative"
                    );
                }
                if onset.arrival {
                    ensure!(
                        self.temporal_period.is_some(),
                        "arrival requires temporal_period"
                    );
                }
            }
        }
        Ok(())
    }

    fn round_f32(x: f32) -> f32 {
        if x.abs() > f32::MAX / 1_000_000.0 {
            x
        } else {
            (x * 1_000_000.0).round() / 1_000_000.0
        }
    }

    #[cfg(feature = "native")]
    fn format_f32_compact(x: f32) -> String {
        let mut s = format!("{:.6}", x);
        while s.contains('.') && s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
        if s.is_empty() { "0".to_string() } else { s }
    }

    pub fn round_f32_inplace(&mut self) {
        self.audio.latency_ms = Self::round_f32(self.audio.latency_ms);
        self.audio.output_gain_db = self.audio.output_gain_db.map(Self::round_f32);
        self.analysis.tau_ms = Self::round_f32(self.analysis.tau_ms);
        self.psychoacoustics.loudness_exp = Self::round_f32(self.psychoacoustics.loudness_exp);
        self.psychoacoustics.roughness_k = Self::round_f32(self.psychoacoustics.roughness_k);

        let kernel = &mut self.psychoacoustics.consonance.field.kernel;
        kernel.a = Self::round_f32(kernel.a);
        kernel.b = Self::round_f32(kernel.b);
        kernel.c = Self::round_f32(kernel.c);
        kernel.d = Self::round_f32(kernel.d);

        let level = &mut self.psychoacoustics.consonance.field.level;
        level.beta = Self::round_f32(level.beta);
        level.theta = Self::round_f32(level.theta);

        let density = &mut self.psychoacoustics.consonance.density;
        density.roughness_gain = Self::round_f32(density.roughness_gain);
        self.dcc.coupling_strength = Self::round_f32(self.dcc.coupling_strength);
        self.dcc.max_temperature_bonus = Self::round_f32(self.dcc.max_temperature_bonus);
    }

    #[cfg(feature = "native")]
    fn rounded(mut self) -> Self {
        self.round_f32_inplace();
        self
    }

    /// Parse, validate and round configuration supplied by a host. Empty input uses defaults.
    pub fn from_toml(source: &str) -> Result<Self> {
        let mut config: Self = toml::from_str(source).context("failed to parse configuration")?;
        config.validate_settings()?;
        config.round_f32_inplace();
        Ok(config)
    }

    /// Loads an explicit path, or creates config.toml when no path was given.
    /// An existing but unreadable or malformed file (including unknown keys)
    /// is a hard error: a mistyped key must not silently fall back to a default.
    #[cfg(feature = "native")]
    pub fn load_or_default(path: Option<&str>) -> Result<Self> {
        Self::load_config(path.unwrap_or("config.toml"), path.is_none())
    }

    /// Inspect an implicit file when present, without creating one during compile-only.
    #[cfg(feature = "native")]
    pub(crate) fn load_for_compile(path: Option<&str>) -> Result<Self> {
        if path.is_none() && !Path::new("config.toml").try_exists()? {
            return Ok(Self::default().rounded());
        }
        Self::load_config(path.unwrap_or("config.toml"), false)
    }

    #[cfg(feature = "native")]
    fn load_config(path: &str, create_default: bool) -> Result<Self> {
        let path_obj = Path::new(path);
        if path_obj
            .try_exists()
            .with_context(|| format!("failed to inspect config file '{path}'"))?
        {
            let contents = fs::read_to_string(path_obj)
                .with_context(|| format!("failed to read config file '{path}'"))?;
            let mut cfg: Self = toml::from_str(&contents)
                .with_context(|| format!("failed to parse config file '{path}'"))?;
            cfg.validate_settings()
                .with_context(|| format!("invalid config file '{path}'"))?;
            cfg.source_path = Some(fs::canonicalize(path_obj)?);
            cfg.round_f32_inplace();
            return Ok(cfg);
        }

        ensure!(create_default, "config file does not exist: '{path}'");

        // Only the implicit config.toml path may create a template.
        let mut default_cfg = Self::default().rounded();
        let mut template = default_cfg.clone();
        template.audio.output_gain_db = Some(default_cfg.resolved_output_gain_db(false));
        if let Ok(text) = toml::to_string_pretty(&template) {
            let mut commented = String::new();
            for line in text.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    commented.push('\n');
                } else if trimmed.starts_with('[') && trimmed.ends_with(']') {
                    commented.push_str(line);
                    commented.push('\n');
                } else {
                    let mut out_line = line.to_string();
                    if let Some((lhs, rhs)) = line.split_once('=') {
                        let rhs_trim = rhs.trim();
                        let has_decimal = rhs_trim.contains('.');
                        if (has_decimal || rhs_trim.contains('e') || rhs_trim.contains('E'))
                            && !rhs_trim.contains('"')
                            && rhs_trim != "true"
                            && rhs_trim != "false"
                            && let Ok(val) = rhs_trim.parse::<f32>()
                        {
                            let mut formatted = Self::format_f32_compact(val);
                            if has_decimal && !formatted.contains('.') {
                                formatted.push_str(".0");
                            }
                            out_line = format!("{} = {}", lhs.trim(), formatted);
                        }
                    }
                    commented.push_str("# ");
                    commented.push_str(&out_line);
                    commented.push('\n');
                }
            }
            match fs::File::create_new(path_obj) {
                Ok(mut file) => {
                    use std::io::Write;
                    default_cfg.source_path = Some(fs::canonicalize(path_obj)?);
                    if let Err(err) = file.write_all(commented.as_bytes()) {
                        eprintln!("Failed to write default config to {path}: {err}");
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    return Self::load_config(path, false);
                }
                Err(err) => eprintln!("Failed to write default config to {path}: {err}"),
            }
        } else {
            eprintln!("Failed to serialize default config; continuing with defaults");
        }
        Ok(default_cfg)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "research")]
    mod research {
        use super::*;

        #[test]
        fn body_metabolism_requires_explicit_budget_and_probe_settings() {
            assert!(AppConfig::default().body_metabolism.is_none());
            let missing = "[body_metabolism]\nenabled = true\nobservation_frames = 8\nrepresentative_hold_sec = 1.0\n";
            assert!(toml::from_str::<AppConfig>(missing).is_err());
            let valid = "[body_metabolism]\nenabled = true\nupdates_per_hop = 2\nobservation_frames = 8\nrepresentative_hold_sec = 1.0\n";
            let config: AppConfig = toml::from_str(valid).unwrap();
            config.validate().unwrap();
            let zero = valid.replace("updates_per_hop = 2", "updates_per_hop = 0");
            assert!(
                toml::from_str::<AppConfig>(&zero)
                    .unwrap()
                    .validate()
                    .is_err()
            );
            let typo = valid.replace("updates_per_hop", "update_per_hop");
            assert!(toml::from_str::<AppConfig>(&typo).is_err());
        }

        #[test]
        fn t2_has_no_implicit_author_values_and_requires_its_consumers() {
            use super::*;
            let empty: AppConfig = toml::from_str("").unwrap();
            assert!(empty.temporal_t2.is_none());
            assert!(!toml::to_string(&empty).unwrap().contains("temporal_t2"));
            assert!(toml::from_str::<TemporalT2Config>("gain = 1.0").is_err());
            let explicit = "component_weights = [0.0,0.0,1.0,0.0]\ngain = 1.0\nthreshold = 0.0\nweight_gain = 1.0\nwindow = 'hop_mean'\ncombination = 'positive_component_rise'\nattribution = 'first_hop_mass_fraction'\nunknown = 'suppress'\n";
            let t2: TemporalT2Config = toml::from_str(explicit).unwrap();
            crate::temporal_cognition::t2::validate_config(t2).unwrap();
            let config = AppConfig {
                temporal_t2: Some(t2),
                ..AppConfig::default()
            };
            assert!(
                config
                    .validate()
                    .unwrap_err()
                    .to_string()
                    .contains("temporal_t2 requires")
            );
            for field in [
                "component_weights",
                "gain",
                "threshold",
                "weight_gain",
                "window",
                "combination",
                "attribution",
                "unknown",
            ] {
                let partial = explicit
                    .lines()
                    .filter(|line| !line.starts_with(field))
                    .collect::<Vec<_>>()
                    .join("\n");
                assert!(
                    toml::from_str::<TemporalT2Config>(&partial).is_err(),
                    "{field} must be explicit"
                );
            }
            for c in [
                TemporalT2Config {
                    gain: f64::NAN,
                    ..t2
                },
                TemporalT2Config {
                    threshold: -1.0,
                    ..t2
                },
                TemporalT2Config {
                    component_weights: [0.0; 4],
                    ..t2
                },
            ] {
                assert!(crate::temporal_cognition::t2::validate_config(c).is_err());
            }
        }

        #[test]
        fn ridge_diagnostics_require_explicit_finite_scales() {
            assert!(AppConfig::default().temporal_ridge.is_none());
            let config =
                "[temporal_ridge]\nmeans = [0.0, 0.0, 0.0]\ndeviations = [0.05, 4.0, 1.0]\n";
            let valid: AppConfig = toml::from_str(config).unwrap();
            valid.validate().unwrap();
            for text in [
                "[temporal_ridge]\nmeans = [0.0, 0.0, 0.0]\n",
                "[temporal_ridge]\ndeviations = [0.05, 4.0, 1.0]\n",
                "[temporal_ridge]\nmeans = [0.0, 0.0, 0.0]\ndeviatons = [0.05, 4.0, 1.0]\n",
            ] {
                assert!(toml::from_str::<AppConfig>(text).is_err());
            }
            for value in [f64::NAN, f64::INFINITY, -1.0] {
                let mut invalid = valid.clone();
                invalid.temporal_ridge.as_mut().unwrap().deviations[0] = value;
                assert!(invalid.validate().is_err());
            }
            let restored: AppConfig = toml::from_str(&toml::to_string(&valid).unwrap()).unwrap();
            assert_eq!(
                restored.temporal_ridge.unwrap().deviations,
                [0.05, 4.0, 1.0]
            );
        }

        #[test]
        fn onset_comparison_defaults_to_body_and_requires_period_for_arrival() {
            assert!(AppConfig::default().temporal_onset_comparison.is_none());
            let bare: AppConfig = toml::from_str("[temporal_onset_comparison]\n").unwrap();
            bare.validate().unwrap();
            let bare = bare.temporal_onset_comparison.unwrap();
            assert_eq!(bare.footprint, FootprintSource::Body);
            assert!(!bare.arrival);
            assert!(bare.arrival_weight.is_none());

            let proxy: AppConfig =
                toml::from_str("[temporal_onset_comparison]\nfootprint = \"proxy\"\n").unwrap();
            assert_eq!(
                proxy.temporal_onset_comparison.unwrap().footprint,
                FootprintSource::Proxy
            );
            assert!(
                toml::from_str::<AppConfig>("[temporal_onset_comparison]\nfootprnt = \"proxy\"\n")
                    .is_err()
            );

            let off: AppConfig =
                toml::from_str("[temporal_onset_comparison]\narrival = false\n").unwrap();
            off.validate().unwrap();
            for keys in [
                "arrival = true",
                "arrival = true\narrival_weight = 4.0",
                "arrival_weight = -1.0",
                "arrival_weight = inf",
            ] {
                let config: AppConfig =
                    toml::from_str(&format!("[temporal_onset_comparison]\n{keys}\n")).unwrap();
                assert!(config.validate().is_err());
            }
        }

        #[test]
        fn render_prototype_is_a_false_by_default_bool() {
            let legacy: AppConfig = toml::from_str("").unwrap();
            assert!(!legacy.render_prototype);
            assert!(!AppConfig::default().render_prototype);
            assert!(
                toml::to_string(&legacy)
                    .unwrap()
                    .contains("render_prototype = false")
            );
            for enabled in [false, true] {
                let config: AppConfig =
                    toml::from_str(&format!("render_prototype = {enabled}\n")).unwrap();
                assert_eq!(config.render_prototype, enabled);
                config.validate().unwrap();
            }
            assert!(toml::from_str::<AppConfig>("[render_prototype]\n").is_err());
            assert!(
                toml::from_str::<AppConfig>("render_prototype = true\nkick_gain = 1.0\n").is_err()
            );
        }

        #[test]
        fn period_configuration_requires_explicit_valid_model_inputs() {
            let period = TemporalPeriodConfig {
                model: ArrivalModel::Periodic,
                horizon_sec: 0.1,
            };
            let cfg = AppConfig {
                temporal_period: Some(period),
                ..Default::default()
            };
            assert!(
                cfg.validate()
                    .unwrap_err()
                    .to_string()
                    .contains("temporal_acoustic")
            );
            for horizon_sec in [f64::NAN, f64::INFINITY, -1., 0., 33.] {
                assert!(
                    crate::temporal_cognition::arrival::Engine::new(TemporalPeriodConfig {
                        horizon_sec,
                        ..period
                    })
                    .is_err()
                );
            }
            let text = toml::to_string(&period).unwrap();
            let parsed: TemporalPeriodConfig = toml::from_str(&text).unwrap();
            assert_eq!(parsed.model, period.model);
            assert_eq!(parsed.horizon_sec, period.horizon_sec);
            for model in ["hazard", "other_model"] {
                assert!(
                    toml::from_str::<TemporalPeriodConfig>(&text.replace("periodic", model))
                        .is_err()
                );
            }
            assert!(
                toml::from_str::<TemporalPeriodConfig>(
                    &text.replace("horizon_sec", "horizon_secs")
                )
                .is_err()
            );
            for field in ["coefficients", "means", "deviations"] {
                assert!(
                    toml::from_str::<TemporalPeriodConfig>(&format!("{text}\n{field} = []\n"))
                        .is_err()
                );
            }
        }
    }

    use super::*;
    use std::fs;

    fn unique_path(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "conchordal_config_test_{}_{}",
            name,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        p
    }

    #[test]
    fn load_or_default_writes_defaults_cleanly() {
        let path = unique_path("defaults.toml");
        let path_str = path.to_string_lossy().to_string();
        // Ensure clean slate
        let _ = fs::remove_file(&path);

        let cfg = AppConfig::load_config(&path_str, true).expect("write and load defaults");
        assert!(path.exists(), "config file should be created");
        assert_eq!(cfg.audio.latency_ms, 50.0);
        assert_eq!(cfg.audio.sample_rate, 48_000);
        assert_eq!(cfg.audio.limiter, LimiterSetting::PeakLimiter);
        assert_eq!(cfg.psychoacoustics.loudness_exp, 0.23);
        assert!((cfg.psychoacoustics.roughness_k - 0.428571).abs() < 1e-6);
        assert_eq!(cfg.psychoacoustics.consonance.field.kernel.a, 1.0);
        assert!((cfg.psychoacoustics.consonance.field.kernel.b + 1.35).abs() < 1e-6);
        assert_eq!(cfg.psychoacoustics.consonance.field.kernel.c, 1.0);
        assert_eq!(cfg.psychoacoustics.consonance.field.kernel.d, 0.0);
        assert_eq!(cfg.psychoacoustics.consonance.field.level.beta, 2.0);
        assert_eq!(cfg.psychoacoustics.consonance.field.level.theta, 0.0);
        assert_eq!(cfg.psychoacoustics.consonance.density.roughness_gain, 1.0);
        assert_eq!(cfg.dcc.coupling_strength, 0.0);
        assert_eq!(cfg.dcc.max_temperature_bonus, 0.10);

        let contents = fs::read_to_string(&path).expect("read written config");
        assert!(
            contents.contains("# loudness_exp = 0.23"),
            "should write commented loudness_exp"
        );
        assert!(
            contents.contains("# roughness_k = 0.428571"),
            "should write commented roughness_k"
        );
        assert!(
            contents.contains("# a = 1.0"),
            "should write commented consonance.field.kernel.a"
        );
        assert!(
            contents.contains("# beta = 2.0"),
            "should write commented consonance.field.level.beta"
        );
        assert!(!contents.contains("use_incoherent_power"));
        assert!(!contents.contains("birth_surrogate"));
        assert!(
            contents.contains("# coupling_strength = 0.0"),
            "should write commented dcc.coupling_strength"
        );

        assert!(contents.contains("[psychoacoustics.habituation]\n# enabled = true"));

        // Written defaults must survive a reload under deny_unknown_fields.
        AppConfig::load_or_default(Some(&path_str)).expect("written defaults must reload");

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn load_or_default_reads_existing() {
        let path = unique_path("custom.toml");
        let path_str = path.to_string_lossy().to_string();
        let custom = AppConfig {
            #[cfg(feature = "native")]
            source_path: None,
            room: None,
            #[cfg(feature = "research")]
            body_metabolism: None,
            #[cfg(feature = "research")]
            render_prototype: false,
            #[cfg(feature = "research")]
            temporal_meter_t2: false,
            #[cfg(feature = "research")]
            temporal_ridge: None,
            #[cfg(feature = "research")]
            temporal_acoustic: None,
            #[cfg(feature = "research")]
            temporal_period: None,
            #[cfg(feature = "research")]
            temporal_t2: None,
            #[cfg(feature = "research")]
            temporal_body: None,
            #[cfg(feature = "research")]
            temporal_body_prototypes: None,
            #[cfg(feature = "research")]
            temporal_onset_comparison: None,
            audio: AudioConfig {
                latency_ms: 75.0,
                sample_rate: 44_100,
                limiter: LimiterSetting::SoftClip,
                output_gain_db: Some(-3.0),
            },
            analysis: AnalysisConfig {
                #[cfg(feature = "research")]
                felt_beat: None,
                nfft: 8192,
                hop_size: 256,
                tau_ms: 60.0,
            },
            psychoacoustics: PsychoAcousticsConfig {
                loudness_exp: 0.3,
                roughness_k: 0.2,
                consonance: ConsonanceConfig {
                    field: ConsonanceFieldConfig {
                        kernel: ConsonanceKernelConfig {
                            a: 0.9,
                            b: -0.7,
                            c: 0.4,
                            d: 0.2,
                        },
                        level: ConsonanceLevelConfig {
                            beta: 3.25,
                            theta: -0.15,
                        },
                    },
                    density: ConsonanceDensityConfig {
                        roughness_gain: 0.5,
                    },
                },
                habituation: HabituationConfig::default(),
            },
            playback: PlaybackConfig {
                wait_user_exit: false,
                wait_user_start: true,
            },
            dcc: DccConfig {
                coupling_strength: 0.25,
                max_temperature_bonus: 0.12,
            },
        };
        let text = toml::to_string_pretty(&custom).unwrap();
        fs::write(&path, text).unwrap();

        let cfg = AppConfig::load_or_default(Some(&path_str)).expect("load existing config");
        assert_eq!(cfg.audio.latency_ms, 75.0);
        assert_eq!(cfg.audio.sample_rate, 44_100);
        assert_eq!(cfg.audio.limiter, LimiterSetting::SoftClip);
        assert_eq!(cfg.audio.output_gain_db, Some(-3.0));
        assert_eq!(cfg.analysis.nfft, 8192);
        assert_eq!(cfg.analysis.hop_size, 256);
        assert_eq!(cfg.analysis.tau_ms, 60.0);
        assert_eq!(cfg.psychoacoustics.loudness_exp, 0.3);
        assert_eq!(cfg.psychoacoustics.roughness_k, 0.2);
        assert_eq!(cfg.psychoacoustics.consonance.field.kernel.a, 0.9);
        assert_eq!(cfg.psychoacoustics.consonance.field.kernel.b, -0.7);
        assert_eq!(cfg.psychoacoustics.consonance.field.kernel.c, 0.4);
        assert_eq!(cfg.psychoacoustics.consonance.field.kernel.d, 0.2);
        assert_eq!(cfg.psychoacoustics.consonance.field.level.beta, 3.25);
        assert_eq!(cfg.psychoacoustics.consonance.field.level.theta, -0.15);
        assert_eq!(cfg.psychoacoustics.consonance.density.roughness_gain, 0.5);
        assert_eq!(cfg.dcc.coupling_strength, 0.25);
        assert_eq!(cfg.dcc.max_temperature_bonus, 0.12);
        assert!(!cfg.playback.wait_user_exit);
        assert!(cfg.playback.wait_user_start);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rejects_unknown_top_level_key() {
        let path = unique_path("unknown_top.toml");
        let path_str = path.to_string_lossy().to_string();
        fs::write(&path, "[features]\nmulti_agent = true\n").unwrap();

        let err =
            AppConfig::load_or_default(Some(&path_str)).expect_err("unknown section must fail");
        let msg = format!("{err:#}");
        assert!(msg.contains(&path_str), "error must name the file: {msg}");
        assert!(
            msg.contains("unknown field `features`"),
            "error must name the offending key: {msg}"
        );

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rejects_unknown_nested_key() {
        let path = unique_path("unknown_nested.toml");
        let path_str = path.to_string_lossy().to_string();
        fs::write(&path, "[audio]\nlatency_msec = 30.0\n").unwrap();

        let err = AppConfig::load_or_default(Some(&path_str)).expect_err("mistyped key must fail");
        let msg = format!("{err:#}");
        assert!(msg.contains(&path_str), "error must name the file: {msg}");
        assert!(
            msg.contains("unknown field `latency_msec`"),
            "error must name the offending key: {msg}"
        );

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn missing_keys_fall_back_to_defaults() {
        let path = unique_path("partial.toml");
        let path_str = path.to_string_lossy().to_string();
        fs::write(&path, "[audio]\nsample_rate = 44100\n").unwrap();

        let cfg = AppConfig::load_or_default(Some(&path_str)).expect("partial config must load");
        assert_eq!(cfg.audio.sample_rate, 44_100);
        assert_eq!(cfg.audio.latency_ms, AudioConfig::default_latency_ms());
        assert_eq!(cfg.audio.limiter, LimiterSetting::default());
        assert_eq!(cfg.audio.output_gain_db, None);
        assert_eq!(cfg.resolved_output_gain_db(false), 4.0);
        assert_eq!(cfg.analysis.nfft, AnalysisConfig::default_nfft());
        assert_eq!(
            cfg.psychoacoustics.loudness_exp,
            PsychoAcousticsConfig::default_loudness_exp()
        );
        assert!(cfg.playback.wait_user_exit);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn output_gain_override_survives_config_roundtrip() {
        for mode in ["off", "presentation", "both"] {
            for requested in [None, Some(0.0), Some(4.5)] {
                let mut text = format!("[room]\nmode='{mode}'");
                if let Some(db) = requested {
                    text.push_str(&format!("\n[audio]\noutput_gain_db={db}"));
                }
                let cfg = AppConfig::from_toml(&text).unwrap();
                let restored = AppConfig::from_toml(&toml::to_string(&cfg).unwrap()).unwrap();
                assert_eq!(restored.audio.output_gain_db, requested);
                let default = match mode {
                    "off" => 4.0,
                    "presentation" => -5.0,
                    _ => -10.5,
                };
                assert_eq!(
                    restored.resolved_output_gain_db(false),
                    requested.unwrap_or(default)
                );
            }
        }
    }

    #[test]
    fn output_gain_requires_representable_finite_amplitude() {
        for gain_db in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1000.0, -1000.0] {
            let mut config = AppConfig::default();
            config.audio.output_gain_db = Some(gain_db);
            assert!(
                config
                    .validate()
                    .unwrap_err()
                    .to_string()
                    .contains("audio.output_gain_db")
            );
        }
        for gain_db in [-120.0, 0.0, 60.0] {
            let mut config = AppConfig::default();
            config.audio.output_gain_db = Some(gain_db);
            config.validate().unwrap();
        }
    }

    #[test]
    fn rejects_invalid_runtime_dimensions_when_loading() {
        for (name, contents, key) in [
            (
                "zero_rate",
                "[audio]\nsample_rate = 0\n",
                "audio.sample_rate",
            ),
            (
                "zero_latency",
                "[audio]\nlatency_ms = 0.0\n",
                "audio.latency_ms",
            ),
            (
                "negative_latency",
                "[audio]\nlatency_ms = -1.0\n",
                "audio.latency_ms",
            ),
            (
                "nan_latency",
                "[audio]\nlatency_ms = nan\n",
                "audio.latency_ms",
            ),
            (
                "infinite_latency",
                "[audio]\nlatency_ms = inf\n",
                "audio.latency_ms",
            ),
            (
                "huge_latency",
                "[audio]\nlatency_ms = 1e30\n",
                "audio.latency_ms",
            ),
            ("zero_fft", "[analysis]\nnfft = 0\n", "analysis.nfft"),
            (
                "zero_hop",
                "[analysis]\nhop_size = 0\n",
                "analysis.hop_size",
            ),
            (
                "oversized_hop",
                "[analysis]\nnfft = 256\nhop_size = 257\n",
                "analysis.hop_size",
            ),
            (
                "zero_duration",
                "[audio]\nsample_rate = 4294967295\n[analysis]\nnfft = 8\nhop_size = 1\n",
                "analysis.hop_size",
            ),
        ] {
            let path = unique_path(name);
            fs::write(&path, contents).unwrap();
            let err = AppConfig::load_or_default(path.to_str())
                .expect_err("invalid dimensions must fail before runtime startup");
            let message = format!("{err:#}");
            assert!(message.contains(key), "{name}: {message}");
            assert!(message.contains(path.to_str().unwrap()), "{message}");
            fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn auditory_sample_rate_is_validated_before_construction() {
        for rate in [8000, 16000, 16350] {
            let mut config = AppConfig::default();
            config.audio.sample_rate = rate;
            let error = config.validate().unwrap_err().to_string();
            assert!(
                error.contains("audio.sample_rate") && error.contains("Nyquist"),
                "{error}"
            );
        }
        for rate in [16351, 22050, 44100, 48000, 96000] {
            let mut config = AppConfig::default();
            config.audio.sample_rate = rate;
            config.validate().unwrap();
        }
        let path = unique_path("auditory_rate");
        fs::write(&path, "[audio]\nsample_rate = 16000\n").unwrap();
        let error = AppConfig::load_or_default(path.to_str()).unwrap_err();
        assert!(format!("{error:#}").contains("Nyquist"));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn research_configuration_keys_are_explicitly_rejected() {
        for key in [
            #[cfg(not(feature = "research"))]
            "temporal_meter_t2",
            #[cfg(not(feature = "research"))]
            "temporal_t2",
            #[cfg(not(feature = "research"))]
            "temporal_ridge",
            #[cfg(not(feature = "research"))]
            "temporal_acoustic",
            #[cfg(not(feature = "research"))]
            "temporal_period",
            #[cfg(not(feature = "research"))]
            "temporal_body",
            #[cfg(not(feature = "research"))]
            "temporal_body_prototypes",
            #[cfg(not(feature = "research"))]
            "temporal_onset_comparison",
            "temporal_memory",
            "temporal_gesture",
            "temporal_private_trace",
            "temporal_action_profiles",
        ] {
            let error = toml::from_str::<AppConfig>(&format!("[{key}]\n"))
                .unwrap_err()
                .to_string();
            assert!(error.contains(key), "{error}");
        }
    }

    #[test]
    fn removed_incoherent_power_key_is_rejected() {
        for value in [true, false] {
            let source = format!("[psychoacoustics]\nuse_incoherent_power = {value}\n");
            let error = AppConfig::from_toml(&source).unwrap_err();
            assert!(format!("{error:#}").contains("use_incoherent_power"));
        }
    }

    #[test]
    fn accepts_supported_window_and_hop_boundaries() {
        let mut cfg = AppConfig::default();
        cfg.validate().unwrap();
        for (nfft, hop_size) in [(16384, 1), (256, 256), (1 << 20, 512), (100, 2)] {
            cfg.analysis.nfft = nfft;
            cfg.analysis.hop_size = hop_size;
            cfg.validate().unwrap();
        }
    }

    #[test]
    fn repo_config_toml_has_no_unknown_keys() {
        // config.toml is gitignored, so a fresh checkout may not have one.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("config.toml");
        if !path.exists() {
            return;
        }
        let contents = fs::read_to_string(&path).expect("read repo config.toml");
        toml::from_str::<AppConfig>(&contents).expect("repo config.toml must have no unknown keys");
    }

    #[test]
    fn parse_nested_consonance_density_keys() {
        let text = r#"
[psychoacoustics.consonance.density]
roughness_gain = 0.5
"#;
        let parsed: AppConfig = toml::from_str(text).expect("parse consonance density keys");
        assert_eq!(
            parsed.psychoacoustics.consonance.density.roughness_gain,
            0.5
        );
    }

    #[test]
    fn habituation_drive_defaults_to_channel_p_and_is_strict() {
        use crate::core::habituation::HabituationDrive;
        assert_eq!(
            AppConfig::from_toml("")
                .unwrap()
                .psychoacoustics
                .habituation
                .drive,
            HabituationDrive::ChannelP
        );
        for (name, expected) in [
            ("root_projection", HabituationDrive::RootProjection),
            ("channel_q", HabituationDrive::ChannelQ),
            ("channel_p", HabituationDrive::ChannelP),
        ] {
            let text = format!("[psychoacoustics.habituation]\ndrive = \"{name}\"\n");
            let cfg = AppConfig::from_toml(&text).unwrap();
            assert_eq!(cfg.psychoacoustics.habituation.drive, expected);
        }
        assert!(
            AppConfig::from_toml("[psychoacoustics.habituation]\ndrive = \"channel_x\"").is_err()
        );
    }

    #[test]
    fn habituation_defaults_on_and_parses() {
        let cfg = AppConfig::default();
        assert!(cfg.psychoacoustics.habituation.enabled);
        assert_eq!(cfg.psychoacoustics.habituation.satiation_sec, 5.0);
        assert_eq!(cfg.psychoacoustics.habituation.recovery_sec, 8.0);
        assert_eq!(cfg.psychoacoustics.habituation.ref_drive, 0.25);

        let text = "\
[psychoacoustics.habituation]
enabled = false
satiation_sec = 3.0
recovery_sec = 6.0
ref_drive = 0.4
";
        let parsed: AppConfig = toml::from_str(text).expect("parse habituation keys");
        assert!(!parsed.psychoacoustics.habituation.enabled);
        assert_eq!(parsed.psychoacoustics.habituation.satiation_sec, 3.0);
        assert_eq!(parsed.psychoacoustics.habituation.recovery_sec, 6.0);
        assert_eq!(parsed.psychoacoustics.habituation.ref_drive, 0.4);
        for text in ["", "[psychoacoustics.habituation]\nsatiation_sec = 3.0\n"] {
            let omitted: AppConfig = toml::from_str(text).unwrap();
            assert!(omitted.psychoacoustics.habituation.enabled);
        }
    }

    #[test]
    fn validate_rejects_invalid_psychoacoustics_and_dcc_values() {
        for text in [
            "[psychoacoustics.consonance.density]\nroughness_gain = -1.0",
            "[psychoacoustics.consonance.field.kernel]\na = nan",
            "[psychoacoustics.consonance.field.level]\nbeta = inf",
            "[psychoacoustics]\nloudness_exp = 0.0",
            "[psychoacoustics]\nroughness_k = nan",
            "[analysis]\ntau_ms = -0.1",
            "[psychoacoustics.habituation]\nsatiation_sec = 0.0",
            "[psychoacoustics.habituation]\nrecovery_sec = inf",
            "[psychoacoustics.habituation]\nref_drive = 0.0",
            "[dcc]\ncoupling_strength = 2.0",
            "[dcc]\nmax_temperature_bonus = nan",
        ] {
            let config: AppConfig = toml::from_str(text).unwrap();
            assert!(config.validate().is_err(), "accepted {text}");
        }
    }
}
