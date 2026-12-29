const RANGE_OCT_MAX: f32 = 6.0;
pub const MIN_FREQ_HZ: f32 = 1.0;
pub const MAX_FREQ_HZ: f32 = 20_000.0;
const DEFAULT_CROWDING_SIGMA_CENTS: f32 = 60.0;
pub(crate) const MIN_CROWDING_SIGMA_CENTS: f32 = 1e-3;
const DEFAULT_MOVE_COST_COEFF: f32 = 0.5;
const DEFAULT_GLOBAL_PEAK_MIN_SEP_CENTS: f32 = 0.0;
const DEFAULT_PITCH_GLIDE_TAU_SEC: f32 = 0.0;
pub(crate) const DEFAULT_TIMBRE_SPREAD: f32 = 0.0;
pub(crate) const DEFAULT_TIMBRE_UNISON: usize = 1;
pub(crate) const MAX_TIMBRE_UNISON: usize = 9;
/// Failure upper bound keeping `1 + delta > 0` across all 6-octave draws
/// (`1200 / (ln 2 * 6 * sqrt(2)) ≈ 204.0` cents RMS).
pub(crate) const MAX_TIMBRE_MOTION_CENTS: f32 = 200.0;
/// Failure upper bound of the continuous drive: a driven resonator rises about 40 times
/// above it, and the f32 band energies of a full Population must stay finite.
pub(crate) const MAX_CONTINUOUS_DRIVE: f32 = 1e12;
/// `noise()` preset fluctuation in cents RMS (matches former ±34.6 c sine RMS).
pub(crate) const NOISE_TIMBRE_MOTION_CENTS: f32 = 24.5;

#[inline]
pub(crate) fn sanitize_motion_cents(cents: f32) -> f32 {
    if cents.is_finite() {
        cents.clamp(0.0, MAX_TIMBRE_MOTION_CENTS)
    } else {
        0.0
    }
}

use crate::core::mode_pattern::ModePattern;
use crate::scenario::EnvelopeConfig;

#[derive(Debug, Clone, Default)]
pub struct VoiceControl {
    pub body: BodyControl,
    pub pitch: PitchControl,
    pub phonation: PhonationControl,
    pub adaptation: AdaptationControl,
}

impl VoiceControl {
    pub(crate) fn supports_harmonic_rhythm(&self) -> bool {
        matches!(
            self.phonation.spec.timing,
            crate::scenario::PhonationTiming::None
        ) && matches!(
            self.phonation.spec.duration,
            crate::scenario::DurationSpec::WhileAlive
        ) && self.pitch.mode == PitchMode::Free
            && self.pitch.pitch_apply_mode == PitchApplyMode::Rearticulate
            && self.pitch.rearticulate_above_cents == 0.0
    }

    pub(crate) fn supports_tie(&self) -> bool {
        self.pitch.mode == PitchMode::Free
            && matches!(
                self.pitch.pitch_apply_mode,
                PitchApplyMode::GateSnap | PitchApplyMode::Rearticulate
            )
            && self.phonation.spec.is_sustained_participation()
    }

    pub(crate) fn supports_articulation_persistence(&self) -> bool {
        self.pitch.mode == PitchMode::Free
            && self.pitch.pitch_apply_mode == PitchApplyMode::Rearticulate
            && self.pitch.rearticulate_above_cents > 0.0
            && self.phonation.spec.is_sustained_participation()
    }

    pub(crate) fn validate_pitch_application(&self) -> Result<(), String> {
        if self.phonation.rest_periods.is_some() {
            if !self.phonation.spec.is_sustained_participation() {
                return Err("rest() requires sustained participation".into());
            }
            if !matches!(
                self.phonation.finite_duration,
                Some(crate::scenario::DurationSpec::Gates(_))
            ) {
                return Err("rest() requires a finite gate duration".into());
            }
        }
        self.validate_pitch_mode(self.pitch.pitch_apply_mode)
    }

    pub(crate) fn validate_pitch_mode(&self, mode: PitchApplyMode) -> Result<(), String> {
        if self.pitch.mode == PitchMode::Free
            && mode == PitchApplyMode::Rearticulate
            && !self.phonation.spec.is_sustained_participation()
            && !(matches!(
                self.phonation.spec.timing,
                crate::scenario::PhonationTiming::None
            ) && matches!(
                self.phonation.spec.duration,
                crate::scenario::DurationSpec::WhileAlive
            ))
        {
            return Err(r#"free-pitch Gated phonation is incompatible with reattack_above(); use sustain(), gate_snap(), or glide()"#.into());
        }
        Ok(())
    }

    #[inline]
    pub fn set_amp_clamped(&mut self, amp: f32) {
        self.body.amp = crate::core::float::sanitize01(amp);
    }

    #[inline]
    pub fn set_timbre_brightness_clamped(&mut self, brightness: f32) {
        self.body.timbre.brightness = crate::core::float::sanitize01(brightness);
    }

    #[inline]
    pub fn set_timbre_inharmonic_clamped(&mut self, inharmonic: f32) {
        self.body.timbre.inharmonic = crate::core::float::sanitize01(inharmonic);
    }

    #[inline]
    pub fn set_timbre_motion_clamped(&mut self, motion: f32) {
        self.body.timbre.motion = sanitize_motion_cents(motion);
    }

    #[inline]
    pub fn set_timbre_spread_clamped(&mut self, spread: f32) {
        self.body.timbre.spread = if spread.is_finite() {
            spread.clamp(0.0, 1.0)
        } else {
            DEFAULT_TIMBRE_SPREAD
        };
    }

    #[inline]
    pub fn set_timbre_unison_clamped(&mut self, unison: i64) {
        self.body.timbre.unison = unison.clamp(1, MAX_TIMBRE_UNISON as i64) as usize;
    }

    #[inline]
    pub fn set_continuous_drive_clamped(&mut self, value: f32) {
        self.body.continuous_drive = if value.is_finite() {
            value.clamp(0.0, MAX_CONTINUOUS_DRIVE)
        } else {
            0.0
        };
    }
}

#[cfg(feature = "research")]
impl VoiceControl {
    pub(crate) fn supports_phrase_boundary(&self) -> bool {
        self.body.method.reports_phrase_pitch()
            && self.phonation.spec.is_sustained_participation()
            && matches!(
                self.pitch.pitch_apply_mode,
                PitchApplyMode::GateSnap | PitchApplyMode::Rearticulate
            )
    }

    pub(crate) fn supports_own_sequence(&self) -> bool {
        self.pitch.mode == PitchMode::Free
            && self.pitch.core_kind == PitchCoreKind::HillClimb
            && matches!(
                self.pitch.pitch_apply_mode,
                PitchApplyMode::GateSnap | PitchApplyMode::Rearticulate
            )
            && self.pitch.rearticulate_above_cents == 0.0
            && self.phonation.spec.is_sustained_participation()
            && self.phonation.articulation_persistence == 0.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BodyMethod {
    #[default]
    Sine,
    Harmonic,
    Modal,
}

impl BodyMethod {
    #[cfg(feature = "research")]
    pub(crate) fn reports_phrase_pitch(self) -> bool {
        // Tone::phrase_pitch reports the executed pitch of a single sine carrier.
        self == Self::Sine
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(serde::Serialize, serde::Deserialize))]
pub struct Routing {
    pub to_presentation: bool,
    pub to_habitat: bool,
}

impl Default for Routing {
    fn default() -> Self {
        Self {
            to_presentation: true,
            to_habitat: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TimbreControl {
    /// Initial burst RMS relative to a unit strike, before the note envelope.
    pub attack_noise: f32,
    pub brightness: f32,
    pub inharmonic: f32,
    pub motion: f32,
    pub spread: f32,
    pub unison: usize,
}

impl Default for TimbreControl {
    fn default() -> Self {
        Self {
            brightness: 0.6,
            attack_noise: 0.,
            inharmonic: 0.0,
            motion: 0.0,
            spread: DEFAULT_TIMBRE_SPREAD,
            unison: DEFAULT_TIMBRE_UNISON,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BodyControl {
    pub(crate) site_id: u32,
    pub method: BodyMethod,
    pub amp: f32,
    pub timbre: TimbreControl,
    pub modes: Option<ModePattern>,
    pub continuous_drive: f32,
    pub envelope: EnvelopeConfig,
    pub routing: Routing,
}

impl Default for BodyControl {
    fn default() -> Self {
        let method = BodyMethod::default();
        Self {
            method,
            site_id: 0,
            amp: 0.18,
            timbre: TimbreControl::default(),
            modes: None,
            continuous_drive: 0.0,
            envelope: EnvelopeConfig::for_body_method(method),
            routing: Routing::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PitchMode {
    #[default]
    Free,
    Lock,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PitchCoreKind {
    #[default]
    HillClimb,
    PeakSampler,
}

impl PitchCoreKind {
    /// Default search temperature when the script leaves `temperature` unset:
    /// the hill-climb settles greedily, the peak sampler stays mildly stochastic.
    #[inline]
    pub fn default_temperature(self) -> f32 {
        match self {
            PitchCoreKind::HillClimb => 0.0,
            PitchCoreKind::PeakSampler => 0.08,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoveCostTimeScale {
    #[default]
    LegacyIntegrationWindow,
    ProposalInterval,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PitchApplyMode {
    #[default]
    GateSnap,
    Glide,
    Rearticulate,
}

#[derive(Debug, Clone)]
pub struct PitchControl {
    pub mode: PitchMode,
    pub core_kind: PitchCoreKind,
    /// Frequency in Hz: center for free mode, fixed output for lock.
    pub freq: f32,
    pub range_oct: f32,
    pub gravity: f32,
    pub neighbor_step_cents: Option<f32>,
    pub tessitura_gravity: Option<f32>,
    pub landscape_weight: f32,
    pub crowding_strength: f32,
    pub crowding_sigma_cents: f32,
    pub leave_self_out: bool,
    /// Author rule: departures per second from a settled pitch (0 = off).
    pub(crate) move_on: f32,
    #[cfg(feature = "research")]
    pub research: ResearchPitchControl,
    pub move_cost_coeff: f32,
    pub move_cost_exp: Option<u8>,
    pub proposal_interval_sec: Option<f32>,
    /// Author rule: heard external onsets advance the proposal clock (0 = off).
    pub(crate) respond_to_onsets: f32,
    pub global_peak_count: usize,
    pub global_peak_min_sep_cents: f32,
    pub use_ratio_candidates: bool,
    pub ratio_candidate_count: usize,
    pub window_cents: Option<f32>,
    pub top_k: Option<usize>,
    pub temperature: Option<f32>,
    pub sigma_cents: Option<f32>,
    pub random_candidates: Option<usize>,
    pub move_cost_time_scale: MoveCostTimeScale,
    pub pitch_apply_mode: PitchApplyMode,
    pub pitch_glide_tau_sec: f32,
    pub rearticulate_above_cents: f32,
}

#[cfg(feature = "research")]
#[derive(Clone, Debug, Default)]
pub struct ResearchPitchControl {
    pub tail_roughness_aversion: f32,
    pub(crate) dwell: f32,
    pub(crate) follow_own_sequence: f64,
    pub(crate) melodic_continuity: f64,
    pub(crate) follow_tonal_context: f64,
}

impl Default for PitchControl {
    fn default() -> Self {
        Self {
            mode: PitchMode::Free,
            core_kind: PitchCoreKind::HillClimb,
            freq: 220.0,
            range_oct: RANGE_OCT_MAX,
            gravity: 0.5,
            neighbor_step_cents: None,
            tessitura_gravity: None,
            landscape_weight: 1.0,
            crowding_strength: 0.0,
            crowding_sigma_cents: DEFAULT_CROWDING_SIGMA_CENTS,
            leave_self_out: false,
            move_on: 0.0,
            #[cfg(feature = "research")]
            research: Default::default(),

            move_cost_coeff: DEFAULT_MOVE_COST_COEFF,
            move_cost_exp: None,
            proposal_interval_sec: None,

            respond_to_onsets: 0.0,

            global_peak_count: 0,
            global_peak_min_sep_cents: DEFAULT_GLOBAL_PEAK_MIN_SEP_CENTS,
            use_ratio_candidates: false,
            ratio_candidate_count: 0,
            window_cents: None,
            top_k: None,
            temperature: None,
            sigma_cents: None,
            random_candidates: None,
            move_cost_time_scale: MoveCostTimeScale::LegacyIntegrationWindow,
            pitch_apply_mode: PitchApplyMode::GateSnap,
            pitch_glide_tau_sec: DEFAULT_PITCH_GLIDE_TAU_SEC,
            rearticulate_above_cents: 0.0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct PhonationControl {
    #[cfg(feature = "research")]
    pub(crate) research: ResearchPhonationControl,
    pub spec: crate::scenario::PhonationSpec,
    pub gate: PhonationGate,
    pub(crate) finite_duration: Option<crate::scenario::DurationSpec>,
    pub(crate) rest_periods: Option<f32>,
    pub(crate) rest_on_habituation: f32,
    /// Population participation sway in octaves (`sway()`); 0 disables it.
    pub(crate) sway: f32,
    pub(crate) articulation_persistence: f32,
    pub(crate) tie: f32,
    /// Whether `tie` compares the sounding and intended frequencies instead of
    /// asking for a pending pitch change.
    pub(crate) tie_repeats: bool,
    /// Candidate: fraction of initial clock motion given up to heard attacks.
    pub(crate) listen_first: f32,
    /// Author rule: weight of the rhythm heard from all of them (0 = off).
    pub(crate) follow_rhythm: f32,
    /// Candidate: a moving body of a trunk and limbs gives the Voice its turns. The
    /// value is how much that body keeps moving on its own.
    pub(crate) move_along: Option<f32>,
    /// Candidate: how surely the Voice keeps a moved pitch for a turn at which more
    /// of that body arrives.
    pub(crate) gather_moves: f32,
    #[cfg(test)]
    pub(crate) force_tie_attack: bool,
    #[cfg(test)]
    pub(crate) force_articulation_base: bool,
    #[cfg(test)]
    pub(crate) observe_articulation: bool,
}

#[cfg(feature = "research")]
#[derive(Clone, Debug, Default)]
pub(crate) struct ResearchPhonationControl {
    pub(crate) syncopate: f32,
    pub(crate) phrase_boundary: f64,
}

/// When a voice is allowed to phonate its first onset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PhonationGate {
    /// Phonate immediately at spawn (existing behavior).
    #[default]
    Immediate,
    /// Withhold the first onset until perceived consonance reaches the low
    /// bound of the voice's consonance-viability window, then latch open.
    /// The latch never re-closes; a later consonance drop is the
    /// energy/viability system's business, not the gate's.
    WhenViable,
}

#[derive(Debug, Clone)]
pub struct AdaptationControl {
    pub enabled: bool,
    pub adaptation: f32,
    pub novelty_bias: f32,
    pub environment_weight: f32,
}

impl Default for AdaptationControl {
    fn default() -> Self {
        Self {
            enabled: true,
            adaptation: 0.5,
            novelty_bias: 1.0,
            environment_weight: 1.0 - 0.15,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ControlUpdate {
    pub amp: Option<f32>,
    pub freq: Option<f32>,
    pub neighbor_step_cents: Option<f32>,
    pub tessitura_gravity: Option<f32>,
    pub landscape_weight: Option<f32>,
    pub crowding_strength: Option<f32>,
    pub crowding_sigma_cents: Option<f32>,
    pub leave_self_out: Option<bool>,
    #[cfg(feature = "research")]
    pub tail_roughness_aversion: Option<f32>,
    pub timbre_brightness: Option<f32>,
    pub timbre_inharmonic: Option<f32>,
    pub timbre_motion: Option<f32>,
    pub timbre_spread: Option<f32>,
    pub timbre_unison: Option<i64>,
    pub continuous_drive: Option<f32>,
    pub move_cost_coeff: Option<f32>,
    pub move_cost_exp: Option<i64>,
    pub proposal_interval_sec: Option<f32>,
    pub global_peak_count: Option<i64>,
    pub global_peak_min_sep_cents: Option<f32>,
    pub use_ratio_candidates: Option<bool>,
    pub ratio_candidate_count: Option<i64>,
    pub window_cents: Option<f32>,
    pub top_k: Option<i64>,
    pub temperature: Option<f32>,
    pub sigma_cents: Option<f32>,
    pub random_candidates: Option<i64>,
    pub move_cost_time_scale: Option<MoveCostTimeScale>,
    pub pitch_apply_mode: Option<PitchApplyMode>,
    pub pitch_glide_tau_sec: Option<f32>,
    pub rearticulate_above_cents: Option<f32>,
}

impl PitchControl {
    #[inline]
    pub fn resolved_tessitura_gravity(&self) -> f32 {
        self.tessitura_gravity
            .unwrap_or_else(|| crate::core::float::sanitize01(self.gravity) * 0.2)
    }

    #[inline]
    pub fn set_freq_lock_clamped(&mut self, freq: f32) {
        self.freq = freq.clamp(MIN_FREQ_HZ, MAX_FREQ_HZ);
        self.mode = PitchMode::Lock;
    }

    #[inline]
    pub fn set_landscape_weight_clamped(&mut self, weight: f32) {
        self.landscape_weight = if weight.is_finite() {
            weight.max(0.0)
        } else {
            1.0
        };
    }

    #[inline]
    pub fn set_neighbor_step_cents_clamped(&mut self, value: f32) {
        self.neighbor_step_cents = Some(if value.is_finite() {
            value.max(0.0)
        } else {
            0.0
        });
    }

    #[inline]
    pub fn set_tessitura_gravity_clamped(&mut self, value: f32) {
        self.tessitura_gravity = Some(if value.is_finite() {
            value.max(0.0)
        } else {
            0.0
        });
    }

    #[inline]
    pub fn set_crowding_strength_clamped(&mut self, value: f32) {
        self.crowding_strength = if value.is_finite() {
            value.max(0.0)
        } else {
            0.0
        };
    }

    #[inline]
    pub fn set_crowding_sigma_cents_clamped(&mut self, value: f32) {
        self.crowding_sigma_cents = if value.is_finite() {
            value.max(MIN_CROWDING_SIGMA_CENTS)
        } else {
            DEFAULT_CROWDING_SIGMA_CENTS
        };
    }

    #[inline]
    pub fn set_leave_self_out(&mut self, enabled: bool) {
        self.leave_self_out = enabled;
    }

    #[inline]
    pub fn set_move_cost_coeff_clamped(&mut self, value: f32) {
        self.move_cost_coeff = if value.is_finite() {
            value.max(0.0)
        } else {
            DEFAULT_MOVE_COST_COEFF
        };
    }

    #[inline]
    pub fn set_move_cost_exp_clamped(&mut self, value: i64) {
        self.move_cost_exp = Some(if value == 2 { 2 } else { 1 });
    }

    #[inline]
    pub fn set_proposal_interval_sec_clamped(&mut self, value: f32) {
        self.proposal_interval_sec = if value.is_finite() && value > 0.0 {
            Some(value)
        } else {
            None
        };
    }

    #[inline]
    pub fn set_global_peak_count_clamped(&mut self, value: i64) {
        self.global_peak_count = value.max(0) as usize;
    }

    #[inline]
    pub fn set_global_peak_min_sep_cents_clamped(&mut self, value: f32) {
        self.global_peak_min_sep_cents = if value.is_finite() {
            value.max(0.0)
        } else {
            DEFAULT_GLOBAL_PEAK_MIN_SEP_CENTS
        };
    }

    #[inline]
    pub fn set_use_ratio_candidates(&mut self, enabled: bool) {
        self.use_ratio_candidates = enabled;
    }

    #[inline]
    pub fn set_ratio_candidate_count_clamped(&mut self, value: i64) {
        self.ratio_candidate_count = value.max(0) as usize;
    }

    #[inline]
    pub fn set_window_cents_clamped(&mut self, value: f32) {
        self.window_cents = Some(if value.is_finite() {
            value.max(1.0)
        } else {
            1.0
        });
    }

    #[inline]
    pub fn set_top_k_clamped(&mut self, value: i64) {
        self.top_k = Some(value.max(1) as usize);
    }

    #[inline]
    pub fn set_temperature_clamped(&mut self, value: f32) {
        self.temperature = Some(if value.is_finite() {
            value.max(0.0)
        } else {
            0.0
        });
    }

    #[inline]
    pub fn set_sigma_cents_clamped(&mut self, value: f32) {
        self.sigma_cents = Some(if value.is_finite() {
            value.max(0.0)
        } else {
            0.0
        });
    }

    #[inline]
    pub fn set_random_candidates_clamped(&mut self, value: i64) {
        self.random_candidates = Some(value.max(0) as usize);
    }

    #[inline]
    pub fn set_move_cost_time_scale(&mut self, value: MoveCostTimeScale) {
        self.move_cost_time_scale = value;
    }

    #[inline]
    pub fn set_pitch_apply_mode(&mut self, value: PitchApplyMode) {
        self.pitch_apply_mode = value;
    }

    #[inline]
    pub fn set_pitch_glide_tau_sec_clamped(&mut self, value: f32) {
        self.pitch_glide_tau_sec = if value.is_finite() {
            value.max(0.0)
        } else {
            DEFAULT_PITCH_GLIDE_TAU_SEC
        };
    }

    pub fn set_rearticulate_above_cents_clamped(&mut self, value: f32) {
        self.rearticulate_above_cents = if value.is_finite() {
            value.max(0.0)
        } else {
            0.0
        };
    }

    pub fn apply_update(&mut self, update: &ControlUpdate) {
        self.apply_pitch_patch(update);
    }

    fn apply_pitch_patch(&mut self, update: &ControlUpdate) -> bool {
        let mut touched = false;
        #[cfg(feature = "research")]
        if let Some(weight) = update.tail_roughness_aversion {
            touched = true;
            self.research.tail_roughness_aversion = crate::core::float::sanitize01(weight);
        }
        if let Some(cents) = update.rearticulate_above_cents {
            touched = true;
            self.set_rearticulate_above_cents_clamped(cents);
        }
        if let Some(freq) = update.freq {
            touched = true;
            self.set_freq_lock_clamped(freq);
        }
        if let Some(cents) = update.neighbor_step_cents {
            touched = true;
            self.set_neighbor_step_cents_clamped(cents);
        }
        if let Some(gravity) = update.tessitura_gravity {
            touched = true;
            self.set_tessitura_gravity_clamped(gravity);
        }
        if let Some(weight) = update.landscape_weight {
            touched = true;
            self.set_landscape_weight_clamped(weight);
        }
        if let Some(strength) = update.crowding_strength {
            touched = true;
            self.set_crowding_strength_clamped(strength);
        }
        if let Some(sigma) = update.crowding_sigma_cents {
            touched = true;
            self.set_crowding_sigma_cents_clamped(sigma);
        }
        if let Some(enabled) = update.leave_self_out {
            touched = true;
            self.set_leave_self_out(enabled);
        }
        if let Some(coeff) = update.move_cost_coeff {
            touched = true;
            self.set_move_cost_coeff_clamped(coeff);
        }
        if let Some(exp) = update.move_cost_exp {
            touched = true;
            self.set_move_cost_exp_clamped(exp);
        }
        if let Some(interval) = update.proposal_interval_sec {
            touched = true;
            self.set_proposal_interval_sec_clamped(interval);
        }
        if let Some(count) = update.global_peak_count {
            touched = true;
            self.set_global_peak_count_clamped(count);
        }
        if let Some(min_sep) = update.global_peak_min_sep_cents {
            touched = true;
            self.set_global_peak_min_sep_cents_clamped(min_sep);
        }
        if let Some(enabled) = update.use_ratio_candidates {
            touched = true;
            self.set_use_ratio_candidates(enabled);
        }
        if let Some(count) = update.ratio_candidate_count {
            touched = true;
            self.set_ratio_candidate_count_clamped(count);
        }
        if let Some(cents) = update.window_cents {
            touched = true;
            self.set_window_cents_clamped(cents);
        }
        if let Some(top_k) = update.top_k {
            touched = true;
            self.set_top_k_clamped(top_k);
        }
        if let Some(temperature) = update.temperature {
            touched = true;
            self.set_temperature_clamped(temperature);
        }
        if let Some(cents) = update.sigma_cents {
            touched = true;
            self.set_sigma_cents_clamped(cents);
        }
        if let Some(count) = update.random_candidates {
            touched = true;
            self.set_random_candidates_clamped(count);
        }
        if let Some(scale) = update.move_cost_time_scale {
            touched = true;
            self.set_move_cost_time_scale(scale);
        }
        if let Some(mode) = update.pitch_apply_mode {
            touched = true;
            self.set_pitch_apply_mode(mode);
        }
        if let Some(tau) = update.pitch_glide_tau_sec {
            touched = true;
            self.set_pitch_glide_tau_sec_clamped(tau);
        }
        touched
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AppliedControls {
    pub(crate) body: bool,
    pub(crate) pitch: bool,
}

impl VoiceControl {
    pub fn apply_update(&mut self, update: &ControlUpdate) {
        self.apply_patch(update);
    }

    pub(crate) fn apply_patch(&mut self, update: &ControlUpdate) -> AppliedControls {
        let mut body = false;
        if let Some(amp) = update.amp {
            body = true;
            self.set_amp_clamped(amp);
        }
        if let Some(brightness) = update.timbre_brightness {
            body = true;
            self.set_timbre_brightness_clamped(brightness);
        }
        if let Some(inharmonic) = update.timbre_inharmonic {
            body = true;
            self.set_timbre_inharmonic_clamped(inharmonic);
        }
        if let Some(motion) = update.timbre_motion {
            body = true;
            self.set_timbre_motion_clamped(motion);
        }
        if let Some(spread) = update.timbre_spread {
            body = true;
            self.set_timbre_spread_clamped(spread);
        }
        if let Some(unison) = update.timbre_unison {
            body = true;
            self.set_timbre_unison_clamped(unison);
        }
        if let Some(drive) = update.continuous_drive {
            self.set_continuous_drive_clamped(drive);
        }
        AppliedControls {
            body,
            pitch: self.pitch.apply_pitch_patch(update),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_update_clamps_and_locks_freq() {
        let mut control = VoiceControl::default();
        control.pitch.mode = PitchMode::Free;
        let update = ControlUpdate {
            amp: Some(1.2),
            freq: Some(99_999.0),
            neighbor_step_cents: Some(-25.0),
            tessitura_gravity: Some(-0.3),
            landscape_weight: Some(-2.0),
            crowding_strength: Some(-4.0),
            crowding_sigma_cents: Some(-3.0),
            leave_self_out: Some(true),
            #[cfg(feature = "research")]
            tail_roughness_aversion: Some(0.5),
            timbre_brightness: Some(-0.1),
            timbre_inharmonic: Some(2.0),
            timbre_motion: Some(0.5),
            timbre_spread: Some(2.0),
            timbre_unison: Some(99),
            continuous_drive: None,
            move_cost_coeff: Some(-0.2),
            move_cost_exp: Some(7),
            proposal_interval_sec: Some(-1.0),
            global_peak_count: Some(8),
            global_peak_min_sep_cents: Some(-9.0),
            use_ratio_candidates: Some(true),
            ratio_candidate_count: Some(6),
            window_cents: Some(-5.0),
            top_k: Some(0),
            temperature: Some(-0.4),
            sigma_cents: Some(-10.0),
            random_candidates: Some(-3),
            move_cost_time_scale: Some(MoveCostTimeScale::ProposalInterval),
            pitch_apply_mode: Some(PitchApplyMode::Glide),
            pitch_glide_tau_sec: Some(-0.2),
            rearticulate_above_cents: None,
        };
        control.apply_update(&update);

        assert!((control.body.amp - 1.0).abs() <= 1e-6);
        assert_eq!(control.pitch.mode, PitchMode::Lock);
        assert!((control.pitch.freq - MAX_FREQ_HZ).abs() <= 1e-6);
        assert!((control.pitch.landscape_weight - 0.0).abs() <= 1e-6);
        assert!((control.pitch.crowding_strength - 0.0).abs() <= 1e-6);
        assert!((control.pitch.crowding_sigma_cents - 1e-3).abs() <= 1e-6);
        assert!(control.pitch.leave_self_out);
        assert_eq!(control.pitch.neighbor_step_cents, Some(0.0));
        assert_eq!(control.pitch.tessitura_gravity, Some(0.0));
        assert!((control.pitch.move_cost_coeff - 0.0).abs() <= 1e-6);
        assert_eq!(control.pitch.move_cost_exp, Some(1));
        assert_eq!(control.pitch.window_cents, Some(1.0));
        assert_eq!(control.pitch.top_k, Some(1));
        assert_eq!(control.pitch.temperature, Some(0.0));
        assert_eq!(control.pitch.sigma_cents, Some(0.0));
        assert_eq!(control.pitch.random_candidates, Some(0));
        assert_eq!(control.pitch.proposal_interval_sec, None);
        assert_eq!(control.pitch.global_peak_count, 8);
        assert!((control.pitch.global_peak_min_sep_cents - 0.0).abs() <= 1e-6);
        assert!(control.pitch.use_ratio_candidates);
        assert_eq!(control.pitch.ratio_candidate_count, 6);
        assert_eq!(
            control.pitch.move_cost_time_scale,
            MoveCostTimeScale::ProposalInterval
        );
        assert_eq!(control.pitch.pitch_apply_mode, PitchApplyMode::Glide);
        assert!((control.pitch.pitch_glide_tau_sec - 0.0).abs() <= 1e-6);
        assert!((control.body.timbre.brightness - 0.0).abs() <= 1e-6);
        assert!((control.body.timbre.inharmonic - 1.0).abs() <= 1e-6);
        assert!((control.body.timbre.motion - 0.5).abs() <= 1e-6);
        assert!((control.body.timbre.spread - 1.0).abs() <= 1e-6);
        assert_eq!(control.body.timbre.unison, MAX_TIMBRE_UNISON);
    }

    #[test]
    fn set_freq_lock_uses_min_bound() {
        let mut control = VoiceControl::default();
        control.pitch.set_freq_lock_clamped(-10.0);
        assert_eq!(control.pitch.mode, PitchMode::Lock);
        assert!((control.pitch.freq - MIN_FREQ_HZ).abs() <= 1e-6);
    }
}
