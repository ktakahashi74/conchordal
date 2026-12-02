pub mod control;
pub(crate) mod expression;
pub(crate) mod lifecycle;

use std::fmt;

use crate::core::float::{sanitize_nonnegative_finite, sanitize01};
use crate::core::landscape::LandscapeUpdate;
use crate::core::meter::MeterShaping;
use control::{BodyMethod, ControlUpdate, VoiceControl};
use lifecycle::LifecycleConfig;

// Bounds acquired at 48 kHz / hop 512 on the default 690-bin grid.
// The minimum protects finite retirement at 0.5 Hz; the maximum budgets 4 Hz advance.
pub(crate) const FLORA_PACE_MIN: f32 = 1.0 / 64.0;

#[derive(Debug, Clone, Copy)]
pub struct FloraSpec {
    pub(crate) site_id: u32,
    pub pace: f32,
    pub amp: f32,
    pub fade_sec: f32,
    pub tone: FloraTone,
    pub pitch_apply_mode: control::PitchApplyMode,
    pub rest_on_habituation: f32,
    pub respond_to_onsets: f32,
    pub residual: bool,
    pub leave_self_out: bool,
    pub routing: control::Routing,
}

impl Default for FloraSpec {
    fn default() -> Self {
        Self {
            site_id: 0,
            pace: 1.0,
            amp: 0.03,
            fade_sec: 2.0,
            tone: FloraTone::Sine,
            pitch_apply_mode: control::PitchApplyMode::Glide,
            rest_on_habituation: 0.0,
            respond_to_onsets: 0.0,
            residual: false,
            leave_self_out: true,
            routing: control::Routing::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloraTone {
    Sine,
    Resonant,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FloraPatch {
    pub pitch_apply_mode: Option<control::PitchApplyMode>,
    pub pace: Option<f32>,
    pub amp: Option<f32>,
}

#[derive(Debug, Clone, Copy)]
pub enum FloraSeeding {
    Consonance,
    Uniform,
}

/// Impacts drawn one by one over a frequency extent, with resonant objects they strike.
#[derive(Debug, Clone)]
pub struct RainSpec {
    pub(crate) site_id: u32,
    pub amp: f32,
    pub fade_sec: f32,
    /// Mean impacts per second.
    pub rate: f32,
    /// Standard deviation, in octaves of `rate`, of a 1/f fluctuation of the impact rate.
    pub sway: f32,
    /// Probability that an impact lands on one of the objects.
    pub hit: f32,
    /// Material of every impact; its ratios are taken at placement.
    pub impact_modes: crate::core::mode_pattern::ModePattern,
    /// Half range, in octaves, by which each impact mode strays from `impact_modes`.
    pub width: f32,
    /// Octaves by which an impact's decay lengthens at the most consonant place of the
    /// extent; 0 leaves every decay unchanged.
    pub ring: f32,
    /// Focus with which the impact rate follows the habitat meter's expected beat,
    /// subdivision and measure positions; 0 leaves the rate unweighted.
    pub follow_meter: f32,
    pub objects: u32,
    /// Objects keep their placement pitch instead of drifting toward consonance.
    pub anchored: bool,
    pub object_modes: crate::core::mode_pattern::ModePattern,
    /// T60 of an object's first mode, in seconds.
    pub object_decay: f32,
    pub routing: control::Routing,
    /// Read a habitat field without this Rain's own impacts; its objects stay in it.
    pub leave_drops_out: bool,
    /// An object holds its pitch only while it rings: once its longest T60 has passed
    /// since its last strike, it takes the centre pitch of the next impact that strikes it.
    pub objects_follow_drops: bool,
}

impl Default for RainSpec {
    fn default() -> Self {
        Self {
            site_id: 0,
            amp: 0.02,
            fade_sec: 2.0,
            rate: 40.0,
            sway: 0.0,
            hit: 0.06,
            impact_modes: crate::core::mode_pattern::ModePattern::modal_table("wine_glass")
                .expect("built-in modal table"),
            width: 0.05,
            ring: 0.0,
            follow_meter: 0.0,
            objects: 3,
            anchored: false,
            object_modes: crate::core::mode_pattern::ModePattern::modal_table("vibraphone_1")
                .expect("built-in modal table"),
            object_decay: 2.0,
            routing: control::Routing::default(),
            leave_drops_out: false,
            objects_follow_drops: false,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RainPatch {
    pub amp: Option<f32>,
    pub rate: Option<f32>,
    pub sway: Option<f32>,
    pub hit: Option<f32>,
    pub width: Option<f32>,
    pub ring: Option<f32>,
    pub follow_meter: Option<f32>,
}

/// Placement in metres from the shared listening point; internal to the finite score.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Site {
    pub x: f64,
    pub y: f64,
    pub position: rhai::Position,
}

pub(crate) fn implicit_site(id: &u32) -> bool {
    *id == 0
}

impl Site {
    pub(crate) const DEFAULT: Self = Self {
        x: 0.,
        y: 12.,
        position: rhai::Position::NONE,
    };

    /// Zero is the implicit placement, shared by all unspecified sources.
    pub(crate) fn register(sites: &mut Vec<Site>, explicit: Option<Site>) -> u32 {
        let Some(site) = explicit else { return 0 };
        if sites.is_empty() {
            sites.push(Self {
                position: site.position,
                ..Self::DEFAULT
            });
        }
        let i = sites
            .iter()
            .position(|s| s.x == site.x && s.y == site.y)
            .unwrap_or_else(|| {
                let i = sites.len();
                sites.push(site);
                i
            });
        u32::try_from(i).expect("more than 2^32 distinct placements")
    }

    pub(crate) fn check(&self, previous: &[Site]) -> Result<(), &'static str> {
        if !self.x.is_finite() || !self.y.is_finite() {
            return Err("site coordinates must be finite");
        }
        if !self.x.hypot(self.y).is_finite()
            || previous
                .iter()
                .any(|p| !(self.x - p.x).hypot(self.y - p.y).is_finite())
        {
            return Err("site distance is not representable");
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Scenario {
    pub(crate) room: Option<crate::config::RoomMode>,
    pub(crate) room_kind: Option<crate::core::room::RoomKind>,
    pub(crate) sites: Vec<Site>,
    pub(crate) observe_tonal_context: bool,
    #[cfg(feature = "research")]
    pub(crate) observe_felt_beat: bool,
    pub(crate) harmonic_relation_sources: Option<usize>,
    pub(crate) expression: Option<expression::Expression>,
    pub(crate) expression_cursor: Option<f64>,
    pub seed: u64,
    /// Scene playback gain, added to the audio config in dB before output guards.
    pub output_gain_db: f32,
    /// Source coordinates for combined config/scene gain diagnostics.
    pub(crate) output_gain_position: Option<(usize, usize)>,
    pub temporal_mode: TemporalMode,
    pub control_update_mode: ControlUpdateMode,
    pub scaffold: ScaffoldConfig,
    /// Scene-global shaping of the emergent production meter (composer-set soft
    /// priors: attractor depth + frequency basin). Default = neutral.
    pub harmonic_rhythm: u64,
    pub remember_pitch_set: f64,
    pub(crate) pitch_set_position: Option<(usize, usize)>,
    pub meter_shaping: MeterShaping,
    pub scene_markers: Vec<SceneMarker>,
    pub events: Vec<TimedEvent>,
    pub end: ScenarioEnd,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScenarioEnd {
    Finite { duration_sec: f64 },
    Open,
}

impl ScenarioEnd {
    pub(crate) fn duration_sec(self) -> Option<f64> {
        match self {
            Self::Finite { duration_sec } => Some(duration_sec),
            Self::Open => None,
        }
    }
}

/// New temporal cognition is opt-in; observation never adds action pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TemporalMode {
    #[default]
    Off,
    Observe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ControlUpdateMode {
    #[default]
    SnapshotPhased,
    SequentialRotating,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ScaffoldConfig {
    #[default]
    Off,
    Shared {
        freq_hz: f32,
    },
    Scrambled {
        freq_hz: f32,
        seed: u64,
    },
}

#[derive(Debug, Clone)]
pub struct SceneMarker {
    pub name: String,
    pub time: f64,
    pub order: u64,
}

#[derive(Debug, Clone)]
pub struct TimedEvent {
    pub time: f64,
    pub order: u64,
    pub actions: Vec<Action>,
}

#[derive(Debug, Clone)]
pub struct EnvelopeConfig {
    pub attack_sec: f32,
    pub decay_sec: f32,
    pub sustain_level: f32,
    pub release_sec: f32,
}

impl Default for EnvelopeConfig {
    fn default() -> Self {
        Self {
            attack_sec: 0.01,
            decay_sec: 0.1,
            sustain_level: 0.0,
            release_sec: 0.03,
        }
    }
}

impl EnvelopeConfig {
    pub fn for_body_method(method: BodyMethod) -> Self {
        match method {
            BodyMethod::Sine => Self {
                attack_sec: 0.005,
                decay_sec: 0.05,
                sustain_level: 0.9,
                release_sec: 0.050,
            },
            BodyMethod::Harmonic => Self {
                attack_sec: 0.030,
                decay_sec: 0.10,
                sustain_level: 0.9,
                release_sec: 0.300,
            },
            BodyMethod::Modal => Self {
                attack_sec: 0.005,
                decay_sec: 0.10,
                sustain_level: 0.9,
                release_sec: 0.800,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HarmonicMode {
    Harmonic, // Integer multiples (1, 2, 3...)
    Metallic, // Non-integer ratios (e.g., k^1.4)
}

#[derive(Debug, Clone)]
pub struct TimbreGenotype {
    pub mode: HarmonicMode,

    // --- Structure ---
    pub stiffness: f32, // Inharmonicity coefficient

    // --- Color ---
    pub spectral_slope: f32, // Harmonic spectral decay exponent
    pub comb: f32,           // Even harmonic attenuation

    // --- Physics (Time-variant) ---
    pub damping: f32, // High-frequency decay factor based on energy level

    // --- Fluctuation & Texture ---
    pub vibrato_rate: f32,
    pub vibrato_depth: f32,
    pub jitter: f32, // 1/f Pink Noise FM strength
}

impl Default for TimbreGenotype {
    fn default() -> Self {
        Self {
            mode: HarmonicMode::Harmonic,
            stiffness: 0.0,
            spectral_slope: 0.6,
            comb: 0.0,
            damping: 0.5,
            vibrato_rate: 5.0,
            vibrato_depth: 0.0,
            jitter: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum OnsetConfig {
    None,
    /// Fire on every candidate the clock emits (gated only by liveness). The
    /// coupling clock already emits candidates exactly at onset times, so the
    /// onset rule does not need to re-decide timing. Each onset carries
    /// `strength`: 1.0 is a plain beat, > 1.0 marks an accent that drives the
    /// shared meter harder so a recurring downbeat can seed an emergent measure.
    Always {
        strength: f32,
    },
    Accumulator {
        rate: f32,
        refractory: u32,
    },
}

impl Default for OnsetConfig {
    fn default() -> Self {
        OnsetConfig::Accumulator {
            rate: 1.0,
            refractory: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) enum PhonationClockConfig {
    #[default]
    ThetaGate,
    /// Per-voice phase oscillator that entrains its onset phase to the shared
    /// production meter beat for explicit synchronization. `base_rate_hz` is the intrinsic onset rate the
    /// voice free-runs at before/while it entrains; `flow_depth` shapes the
    /// renewal clustering (0 = regular); `microtiming` is a signed beat-phase
    /// offset applied to the lock target.
    Coupling {
        coupling: f32,
        base_rate_hz: f32,
        flow_depth: f32,
        microtiming: f32,
    },
    /// Bodily pace with learned acoustic context, without a shared onset phase.
    Participation {
        coupling: f32,
        base_rate_hz: f32,
        flow_depth: f32,
        steady: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum DurationConfig {
    FixedGate {
        length_gates: u32,
    },
    Field {
        hold_min_theta: f32,
        hold_max_theta: f32,
        curve_k: f32,
        curve_x0: f32,
        drop_gain: f32,
    },
}

impl Default for DurationConfig {
    fn default() -> Self {
        DurationConfig::FixedGate { length_gates: 8 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PhonationMode {
    #[default]
    Gated,
    Hold,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PhonationConfig {
    pub(crate) mode: PhonationMode,
    pub(crate) onset: OnsetConfig,
    pub(crate) duration: DurationConfig,
    pub(crate) clock: PhonationClockConfig,
    pub(crate) measure_accent: f32,
}

// --- Rhythm intention and phonation specification ---

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum PhonationTiming {
    #[default]
    Once,
    Pulse {
        rate_hz: f32,
        sync: f32,
        social: f32,
    },
    /// A bodily timing policy with an explicit relation to temporal evidence.
    Coupled(CoupledTimingSpec),
}

/// What metrical job a coupled voice does. The role tunes its onset emphasis and
/// (for accent) lets a recurring strong onset seed an emergent measure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RhythmRole {
    /// Carries the tactus.
    #[default]
    Beat,
    /// Fills between beats (lighter onsets).
    Subdivision,
    /// Emphasized onset: drives the shared meter harder so a recurring downbeat
    /// can induce a measure.
    Accent,
    /// Non-metric texture (lightest onsets); pairs with low coupling.
    Texture,
}

/// Sharing temporal evidence and aligning onsets are separate musical intentions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RhythmRelation {
    #[default]
    Synchronized,
    Participating,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoupledTimingSpec {
    pub relation: RhythmRelation,
    /// Influence in [0, 1]: acoustic context for participation, phase attraction for synchronization.
    pub coupling: f32,
    /// Intrinsic bodily rate and renewal mean. Only synchronized timing can lock to the shared meter.
    pub base_rate_hz: f32,
    /// Renewal clustering for the low-coupling (flow) limit; 0 = regular.
    pub flow_depth: f32,
    /// Keep private opportunities fixed; acoustic context only chooses sound or skip.
    pub steady: bool,
    /// Signed beat-phase offset in [-0.5, 0.5], used only by synchronized timing.
    pub microtiming: f32,
    /// Confidence-weighted measure emphasis, 0..1; zero leaves onset strength unchanged.
    pub measure_accent: f32,
    pub role: RhythmRole,
    /// Survival coupling. Non-zero only when the voice's timing should feed its
    /// life cycle (the entrained preset); zero leaves the life cycle untouched.
    pub social: f32,
    pub vitality_lambda: f32,
    pub vitality_floor: f32,
    pub reward: f32,
}

impl Default for CoupledTimingSpec {
    fn default() -> Self {
        Self {
            relation: RhythmRelation::Synchronized,
            coupling: 0.5,
            base_rate_hz: 2.0,
            flow_depth: 0.0,
            steady: false,
            microtiming: 0.0,
            measure_accent: 0.0,
            role: RhythmRole::Beat,
            social: 0.0,
            vitality_lambda: 0.0,
            vitality_floor: 0.0,
            reward: 0.0,
        }
    }
}

impl CoupledTimingSpec {
    pub fn sanitized(self) -> Self {
        Self {
            relation: self.relation,
            coupling: sanitize01(self.coupling),
            base_rate_hz: sanitize_positive_rate_hz(self.base_rate_hz),
            flow_depth: sanitize01(self.flow_depth),
            steady: self.steady
                && self.relation == RhythmRelation::Participating
                && self.flow_depth == 0.0,
            microtiming: if self.microtiming.is_finite() {
                self.microtiming.clamp(-0.5, 0.5)
            } else {
                0.0
            },
            role: self.role,
            measure_accent: sanitize01(self.measure_accent),
            social: sanitize01(self.social),
            vitality_lambda: sanitize_nonnegative_finite(self.vitality_lambda),
            vitality_floor: sanitize_v_floor(self.vitality_floor),
            reward: sanitize_nonnegative_finite(self.reward),
        }
    }
}

fn sanitize_positive_rate_hz(rate_hz: f32) -> f32 {
    if rate_hz.is_finite() {
        rate_hz.max(0.01)
    } else {
        1.0
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PhonationSpec {
    pub timing: PhonationTiming,
    pub duration: DurationSpec,
    /// Explicit sustained coupled timing; default WhileAlive alone does not imply this mode.
    pub sustain_participation: bool,
}

impl PhonationSpec {
    pub(crate) fn is_sustained_participation(&self) -> bool {
        self.sustain_participation
            && matches!(self.duration, DurationSpec::WhileAlive)
            && matches!(self.timing, PhonationTiming::Coupled(_))
    }
    pub fn social_coupling(&self) -> f32 {
        match self.timing {
            PhonationTiming::Coupled(spec) => spec.sanitized().social,
            PhonationTiming::Pulse { social, .. } => sanitize01(social),
            PhonationTiming::Once => 0.0,
        }
    }

    pub fn prediction_sync(&self) -> f32 {
        match self.timing {
            PhonationTiming::Coupled(spec) => sanitize01(spec.sanitized().coupling * 0.25),
            PhonationTiming::Pulse { sync, .. } => sanitize01(sync),
            PhonationTiming::Once => 0.0,
        }
    }

    pub(crate) fn timing_update_kind(&self) -> PhonationTimingUpdateKind {
        match self.timing {
            PhonationTiming::Once => PhonationTimingUpdateKind::Once,
            PhonationTiming::Pulse { .. } | PhonationTiming::Coupled(_) => {
                PhonationTimingUpdateKind::Repeating
            }
        }
    }
}

impl Default for PhonationSpec {
    fn default() -> Self {
        Self {
            timing: PhonationTiming::Once,
            duration: DurationSpec::WhileAlive,
            sustain_participation: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PhonationTimingUpdateKind {
    Once,
    Repeating,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DurationSpec {
    WhileAlive,
    Gates(u32),
    Field(FieldDurationSpec),
}

#[derive(Debug, Clone, PartialEq)]
pub struct FieldDurationSpec {
    pub hold_min_theta: f32,
    pub hold_max_theta: f32,
    pub curve_k: f32,
    pub curve_x0: f32,
    pub drop_gain: f32,
}

impl Default for FieldDurationSpec {
    fn default() -> Self {
        Self {
            hold_min_theta: 0.2,
            hold_max_theta: 0.8,
            curve_k: 2.0,
            curve_x0: 0.5,
            drop_gain: 0.5,
        }
    }
}

#[derive(Debug, Clone)]
pub struct VoiceSpec {
    pub control: VoiceControl,
    pub articulation: ArticulationCoreConfig,
}

#[derive(Debug, Clone)]
pub enum SoundBodyConfig {
    Sine { phase: Option<f32> },
}

impl Default for SoundBodyConfig {
    fn default() -> Self {
        SoundBodyConfig::Sine { phase: None }
    }
}

#[derive(Debug, Clone)]
pub enum ArticulationCoreConfig {
    Entrain {
        lifecycle: LifecycleConfig,
        rhythm_freq: Option<f32>,
        rhythm_coupling: RhythmCouplingMode,
        rhythm_reward: Option<MetabolismRhythmReward>,
        breath_gain_init: Option<f32>,
    },
    Seq {
        duration: f32,
        breath_gain_init: Option<f32>,
    },
    Drone {
        sway: Option<f32>,
        breath_gain_init: Option<f32>,
        /// Energy economy of a sustained voice; `None` keeps it immortal.
        lifecycle: Option<LifecycleConfig>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RhythmCouplingMode {
    #[default]
    TemporalOnly,
    TemporalTimesVitality {
        lambda_v: f32,
        v_floor: f32,
    },
}

impl RhythmCouplingMode {
    pub fn sanitized(self) -> Self {
        match self {
            RhythmCouplingMode::TemporalOnly => RhythmCouplingMode::TemporalOnly,
            RhythmCouplingMode::TemporalTimesVitality { lambda_v, v_floor } => {
                RhythmCouplingMode::TemporalTimesVitality {
                    lambda_v: sanitize_nonnegative_finite(lambda_v),
                    v_floor: sanitize_v_floor(v_floor),
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RhythmRewardMetric {
    AttackPhaseMatch,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetabolismRhythmReward {
    pub rho_t: f32,
    pub metric: RhythmRewardMetric,
}

impl MetabolismRhythmReward {
    pub fn sanitized(self) -> Self {
        Self {
            rho_t: sanitize_nonnegative_finite(self.rho_t),
            metric: self.metric,
        }
    }
}

fn sanitize_v_floor(v_floor: f32) -> f32 {
    if v_floor.is_finite() {
        // Keep denominator in g(v) = (v - v_floor) / (1 - v_floor) stable.
        v_floor.clamp(0.0, 0.999)
    } else {
        0.0
    }
}

impl Default for ArticulationCoreConfig {
    fn default() -> Self {
        ArticulationCoreConfig::Entrain {
            lifecycle: LifecycleConfig::default(),
            rhythm_freq: None,
            rhythm_coupling: RhythmCouplingMode::TemporalOnly,
            rhythm_reward: None,
            breath_gain_init: None,
        }
    }
}

// Scenes are represented by SceneMarker and do not own events.

// VoiceSpec -> Voice construction (`spawn`, `spawn_with_landscape`) lives in
// `src/life/voice.rs`: the domain layer consumes the IR, never the reverse.

impl fmt::Display for VoiceSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Voice(control={:?})", self.control)
    }
}

/// Which region of the consonance field a placement targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldTarget {
    /// Consonance maxima (fusion, harmonic centers).
    Consonance,
    /// Consonance minima (tension, clusters, color).
    Dissonance,
    /// The consonance/dissonance boundary (C near its midpoint).
    Edge,
    /// Empty registers (low subjective intensity).
    Gap,
    /// Ignore the field: a flat (log-uniform) measure.
    Uniform,
}

/// How a field target is realized into positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FieldSampling {
    /// Deterministic extremum of the target.
    Peak,
    /// Stochastic cloud weighted by the target (the default).
    #[default]
    Density,
}

#[derive(Debug, Clone)]
pub enum SpawnStrategy {
    /// Field-relative placement: a `target` realized by a `sampling` mode.
    Field {
        target: FieldTarget,
        sampling: FieldSampling,
        min_freq: f32,
        max_freq: f32,
        min_dist_erb: f32,
        /// Tension degree in [0,1] (Consonance target only): 0 aims at the
        /// strongest consonance, higher aims at a weaker metastable step
        /// (`target = L_max - tension*(L_max - L_min)` over the range, in
        /// field_score). Ignored by other targets.
        tension: f32,
    },
    Linear {
        start_freq: f32,
        end_freq: f32,
    },
}

impl SpawnStrategy {
    pub fn freq_range_hz(&self) -> (f32, f32) {
        match self {
            SpawnStrategy::Field {
                min_freq, max_freq, ..
            }
            | SpawnStrategy::Linear {
                start_freq: min_freq,
                end_freq: max_freq,
            } => (*min_freq, *max_freq),
        }
    }

    pub fn min_dist_erb(&self) -> f32 {
        match self {
            SpawnStrategy::Field { min_dist_erb, .. } => *min_dist_erb,
            _ => 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RespawnPolicy {
    #[default]
    None,
    Random,
    Hereditary {
        sigma_oct: f32,
    },
    PeakBiased {
        config: RespawnPeakBiasConfig,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RespawnPeakBiasConfig {
    pub proposal_sigma_st: f32,
    pub same_band_discount: f32,
    pub same_band_window_cents: f32,
    pub octave_discount: f32,
    pub octave_window_cents: f32,
    pub local_search_radius_st: f32,
    pub local_search_step_st: f32,
    pub scene_score_exponent: f32,
    /// Minimum distance in cents between a replacement and every living voice; 0 disables it.
    pub min_separation_cents: f32,
}

impl Default for RespawnPeakBiasConfig {
    fn default() -> Self {
        Self {
            proposal_sigma_st: 9.0,
            same_band_discount: 0.08,
            same_band_window_cents: 35.0,
            octave_discount: 0.20,
            octave_window_cents: 35.0,
            local_search_radius_st: 0.50,
            local_search_step_st: 0.05,
            scene_score_exponent: 0.35,
            min_separation_cents: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpawnIds {
    Assigned(Vec<u64>),
    Allocate(usize),
}

impl SpawnIds {
    pub fn len(&self) -> usize {
        match self {
            Self::Assigned(ids) => ids.len(),
            Self::Allocate(count) => *count,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub(crate) fn assigned(&self) -> &[u64] {
        match self {
            Self::Assigned(ids) => ids,
            Self::Allocate(_) => &[],
        }
    }
}

impl From<Vec<u64>> for SpawnIds {
    fn from(ids: Vec<u64>) -> Self {
        Self::Assigned(ids)
    }
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Action {
    PlaceFlora {
        flora_id: u64,
        spec: FloraSpec,
        extent_hz: (f32, f32),
        seeding: FloraSeeding,
    },
    UpdateFlora {
        flora_id: u64,
        patch: FloraPatch,
    },
    ReleaseFlora {
        flora_id: u64,
        fade_sec: f32,
    },
    PlaceRain {
        rain_id: u64,
        spec: RainSpec,
        extent_hz: (f32, f32),
        /// Distribution of impact band centres over the extent.
        target: FieldTarget,
    },
    UpdateRain {
        rain_id: u64,
        patch: RainPatch,
    },
    ReleaseRain {
        rain_id: u64,
        fade_sec: f32,
    },

    Spawn {
        population_id: u64,
        ids: SpawnIds,
        spec: VoiceSpec,
        strategy: Option<SpawnStrategy>,
    },
    UpdatePopulation {
        population_id: u64,
        /// Partial control patch applied to runtime current members of `population_id`.
        patch: ControlUpdate,
    },
    ReleasePopulation {
        population_id: u64,
        fade_sec: f32,
    },
    SetRespawnPolicy {
        population_id: u64,
        policy: RespawnPolicy,
        settle_strategy: Option<SpawnStrategy>,
        capacity: usize,
        min_c_level: Option<f32>,
        background_death_rate_per_sec: f32,
    },
    SetPopulationCrowdingTarget {
        population_id: u64,
        same_population_visible: bool,
        other_population_visible: bool,
    },
    UpdateLandscape {
        update: LandscapeUpdate,
    },
    SetGlobalCoupling {
        value: f32,
    },
    SetRoughnessAversion {
        value: f32,
    },
    SetSupportPreference {
        axis: usize,
        value: f64,
    },
    FollowHarmonicRelations {
        weight: f64,
    },
    FollowHarmonicContinuation {
        weight: f64,
    },
    SetHarmonicityPreference {
        value: f32,
    },
    Finish,
}

impl Action {
    pub(crate) fn heap_bytes(&self) -> usize {
        match self {
            Self::Spawn { ids, spec, .. } => {
                let ids = match ids {
                    SpawnIds::Assigned(ids) => ids.capacity() * size_of::<u64>(),
                    SpawnIds::Allocate(_) => 0,
                };
                ids + spec
                    .control
                    .body
                    .modes
                    .as_ref()
                    .map_or(0, |m| m.heap_bytes())
            }
            Self::PlaceRain { spec, .. } => {
                spec.object_modes.heap_bytes() + spec.impact_modes.heap_bytes()
            }
            _ => 0,
        }
    }

    pub(crate) fn set_founder_basin(&mut self, rate: f32) {
        if let Self::Spawn { spec, .. } = self
            && let PhonationTiming::Coupled(timing) = &mut spec.control.phonation.spec.timing
            && timing.relation == RhythmRelation::Synchronized
        {
            timing.base_rate_hz = rate;
        }
    }
}

impl fmt::Display for Action {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Action::PlaceFlora { flora_id, .. } => write!(f, "Place Flora={flora_id}"),
            Action::UpdateFlora { flora_id, .. } => write!(f, "Update Flora={flora_id}"),
            Action::ReleaseFlora { flora_id, fade_sec } => {
                write!(f, "Release Flora={flora_id} fade={fade_sec:.3}")
            }
            Action::PlaceRain { rain_id, .. } => write!(f, "Place Rain={rain_id}"),
            Action::UpdateRain { rain_id, .. } => write!(f, "Update Rain={rain_id}"),
            Action::ReleaseRain { rain_id, fade_sec } => {
                write!(f, "Release Rain={rain_id} fade={fade_sec:.3}")
            }
            Action::Spawn {
                population_id, ids, ..
            } => {
                write!(f, "Spawn population={} count={}", population_id, ids.len())
            }
            Action::UpdatePopulation { population_id, .. } => {
                write!(f, "Update population={}", population_id)
            }
            Action::ReleasePopulation {
                population_id,
                fade_sec,
            } => {
                write!(
                    f,
                    "Release population={} fade={:.3}",
                    population_id, fade_sec
                )
            }
            Action::SetRespawnPolicy {
                population_id,
                policy,
                capacity,
                background_death_rate_per_sec,
                ..
            } => {
                write!(
                    f,
                    "SetRespawnPolicy population={} policy={:?} capacity={} background_death_rate_per_sec={:.3}",
                    population_id, policy, capacity, background_death_rate_per_sec
                )
            }
            Action::SetPopulationCrowdingTarget {
                population_id,
                same_population_visible,
                other_population_visible,
            } => write!(
                f,
                "SetPopulationCrowdingTarget population={} same={} other={}",
                population_id, same_population_visible, other_population_visible
            ),
            Action::UpdateLandscape { update } => write!(
                f,
                "UpdateLandscape roughness_aversion={:?} harmonicity_preference={:?} pitch_objective={:?}",
                update.roughness_aversion,
                update.harmonicity_preference,
                update.pitch_objective_mode
            ),
            Action::SetGlobalCoupling { value } => {
                write!(f, "SetGlobalCoupling value={:.3}", value)
            }
            Action::SetRoughnessAversion { value } => {
                write!(f, "SetRoughnessAversion value={:.3}", value)
            }
            Action::SetSupportPreference { axis, value } => {
                write!(f, "SetSupportPreference axis={axis} value={value}")
            }
            Action::FollowHarmonicContinuation { weight } => {
                write!(f, "FollowHarmonicContinuation weight={weight}")
            }
            Action::FollowHarmonicRelations { weight } => {
                write!(f, "FollowHarmonicRelations weight={weight}")
            }
            Action::SetHarmonicityPreference { value } => {
                write!(f, "SetHarmonicityPreference value={:.3}", value)
            }
            Action::Finish => write!(f, "Finish"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rhythm_sanitizers_handle_nonfinite_and_negative_inputs() {
        let mode = RhythmCouplingMode::TemporalTimesVitality {
            lambda_v: f32::NAN,
            v_floor: f32::INFINITY,
        }
        .sanitized();
        assert_eq!(
            mode,
            RhythmCouplingMode::TemporalTimesVitality {
                lambda_v: 0.0,
                v_floor: 0.0
            }
        );

        let reward = MetabolismRhythmReward {
            rho_t: -1.0,
            metric: RhythmRewardMetric::AttackPhaseMatch,
        }
        .sanitized();
        assert_eq!(reward.rho_t, 0.0);
    }
}
