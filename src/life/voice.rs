use crate::core::landscape::Landscape;
use crate::core::log2space::Log2Space;
use crate::core::meter::MeterState;
use crate::core::timebase::{Tick, Timebase};
use crate::dcc_coupler::ListenerPressure;
use crate::life::control_adapters::adaptation_config_from_control;
use crate::life::phonation_engine::{
    CoreState, CoreTickCtx, OnsetEvent, PhonationClock, PhonationEngine, ToneCmd, ToneId,
    ToneOnEvent, ToneUpdate,
};
#[cfg(feature = "research")]
pub use crate::life::phrase_boundary::PhraseTone;
use crate::life::sound::{BodySnapshot, RenderModulatorSpec};
use crate::scenario::control::{
    BodyMethod, PhonationGate, PitchApplyMode, PitchMode, VoiceControl,
};
use crate::scenario::{LifecycleConfig, PhonationMode, PhonationTimingUpdateKind, VoiceSpec};
use rand::{RngExt, SeedableRng};
#[cfg(any(test, feature = "research"))]
use voice_phonation::onset_distance_cents;
use voice_phonation::select_pitch_application;
use voice_render::TrackedRenderNote;

#[path = "harmonic_voice.rs"]
mod harmonic_voice;
#[path = "pitch_controller.rs"]
pub(crate) mod pitch_controller;
#[path = "pitch_core.rs"]
pub(crate) mod pitch_core;
#[path = "sequence_execution.rs"]
#[cfg(feature = "research")]
pub(crate) mod sequence_execution;
#[path = "sound_body.rs"]
pub(crate) mod sound_body;

#[path = "voice_actuator.rs"]
mod voice_actuator;
#[path = "voice_control.rs"]
mod voice_control;
#[path = "voice_life.rs"]
pub(crate) mod voice_life;
#[path = "voice_phonation.rs"]
mod voice_phonation;
#[path = "voice_render.rs"]
mod voice_render;

pub(crate) use voice_life::VoiceLife;

#[cfg(feature = "research")]
#[derive(Clone, Copy, Default)]
pub(crate) struct SequenceField<'a>(pub(crate) Option<&'a Landscape>);

#[cfg(not(feature = "research"))]
#[derive(Clone, Copy, Default)]
pub(crate) struct SequenceField<'a>(std::marker::PhantomData<&'a Landscape>);

pub use pitch_controller::PitchController;
pub use pitch_core::{
    AnyPitchCore, PitchCore, PitchHillClimbPitchCore, PitchPeakSamplerCore, TargetProposal,
};
pub use sound_body::{AnySoundBody, HarmonicBody, SineBody, SoundBody};

#[derive(Debug, Clone, Copy)]
pub struct ArticulationSignal {
    pub amplitude: f32,
    /// Gain at excitation, before the note envelope.
    pub strike_gain: f32,
    pub is_active: bool,
    pub relaxation: f32,
    pub tension: f32,
}

impl Default for ArticulationSignal {
    fn default() -> Self {
        Self {
            amplitude: 0.,
            strike_gain: 1.,
            is_active: false,
            relaxation: 0.,
            tension: 0.,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct VoiceMetadata {
    pub population_id: u64,
    pub member_idx: usize,
    pub generation: u32,
    pub parent_id: Option<u64>,
}

#[derive(Debug)]
#[cfg(feature = "research")]
pub(crate) struct VoiceSupportState {
    pub(crate) body: super::support_action::Body,
    pub(crate) renderer_phase3: crate::life::sound::render_prototype::RenderPrototype,
    onset: Option<(BodySnapshot, crate::life::sound::Tone)>,
    held_opportunities: Vec<(Tick, Option<Tick>)>,
    clock_fs: f32,
    clock_step: u64,
    pub(crate) template: Option<std::sync::Arc<[(isize, f32)]>>,
    template_key: Option<(f32, f32, u32, f32, f32)>,
}

#[derive(Debug)]
pub(crate) struct VoiceHarmonicState {
    pub(crate) member: bool,
    pub(crate) temperature_bonus: f32,
    pub(crate) events: Vec<super::harmonic_rhythm::VoiceEvent>,
    waiting: bool,
    pub(crate) neighbors: (Vec<f32>, Vec<f32>),
}

#[derive(Debug)]
pub struct Voice {
    #[cfg(feature = "research")]
    pub(crate) research: ResearchVoice,
    pub(crate) harmonic: VoiceHarmonicState,
    pub(crate) birth_tick: Option<Tick>,
    pub id: u64,
    pub metadata: VoiceMetadata,
    fixed_body_method: BodyMethod,
    fixed_phonation_timing: PhonationTimingUpdateKind,
    pub base_control: VoiceControl,
    pub effective_control: VoiceControl,
    pub(crate) life: VoiceLife,
    pub(super) planned_gate: f32,
    pub(super) drone_sway: crate::life::sound::RenderModulator,
    pub(crate) pitch_ctl: PitchController,
    pub phonation_engine: PhonationEngine,
    pub body: AnySoundBody,
    pub last_signal: ArticulationSignal,
    pub(crate) phonation_scratch: PhonationScratch,
    active_render_notes: Vec<TrackedRenderNote>,
    pending_motion_amount: Option<f32>,
    amp_update_pending: bool,
    /// Target amplitude at the previous update, to recognise a settled value.
    previous_target_amp: f32,
    sustain_participation: bool,
    participation_pitch: ParticipationPitchState,
    pub(crate) release: ReleaseState,
    control_tick: Option<Tick>,
    pub(crate) life_accumulator: Option<super::telemetry::LifeAccumulator>,
    voice_adsr: Option<super::sound::ToneAdsr>,
    /// One-way latch for `phonate_when_viable()`: starts open for
    /// `PhonationGate::Immediate` (the default), starts closed for
    /// `PhonationGate::WhenViable` until perceived consonance reaches the low
    /// bound of the viability window, then never re-closes.
    phonation_gate_open: bool,
}

#[cfg(feature = "research")]
#[derive(Debug)]
pub(crate) struct ResearchVoice {
    pub(crate) support: VoiceSupportState,
    pub(super) sequence_control: Option<sequence_execution::DeferredPitch>,
}

#[derive(Debug)]
struct ParticipationPitchState {
    steps: Vec<ParticipationPitchStep>,
    application: PitchApplyMode,
    adopted: bool,
    adoption_application: PitchApplyMode,
    last_onset_log2: Option<f32>,
    pending: Option<f32>,
    glide_target: Option<f32>,
    rearticulations: Vec<Rearticulation>,
}

#[derive(Debug)]
pub(crate) struct ReleaseState {
    pub(crate) gain: f32,
    pub(crate) sec: f32,
    pub(crate) pending: bool,
    pub(crate) remove_pending: bool,
}

#[derive(Clone, Debug)]
#[cfg_attr(test, derive(serde::Serialize, serde::Deserialize))]
pub struct ToneSpec {
    #[cfg_attr(test, serde(default, skip_serializing_if = "Option::is_none"))]
    #[cfg(feature = "research")]
    pub phrase: Option<PhraseTone>,
    /// Whether this onset came from a clock candidate.
    pub participation_onset: bool,
    pub tone_id: ToneId,
    pub onset: Tick,
    pub hold_ticks: Option<Tick>,
    pub freq_hz: f32,
    pub amp: f32,
    pub smoothing_tau_sec: f32,
    pub body: BodySnapshot,
    pub render_modulator: RenderModulatorSpec,
    pub adsr: Option<super::sound::ToneAdsr>,
}

impl ToneSpec {
    fn from_event(
        event: ToneOnEvent,
        freq_hz: f32,
        amp: f32,
        hold_ticks: Option<Tick>,
        body: BodySnapshot,
        render_modulator: RenderModulatorSpec,
        adsr: Option<super::sound::ToneAdsr>,
    ) -> Self {
        Self {
            #[cfg(feature = "research")]
            phrase: None,
            participation_onset: event.participation_onset,
            tone_id: event.tone_id,
            onset: event.onset_tick,
            hold_ticks,
            freq_hz,
            amp,
            smoothing_tau_sec: Voice::PHONATION_UPDATE_SMOOTH_TAU_SEC,
            body,
            render_modulator,
            adsr,
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct PhonationScratch {
    events: Vec<ToneOnEvent>,
}

#[derive(Clone, Copy, Debug)]
struct ParticipationPitchStep {
    at: Tick,
    before_log2: f32,
    target_log2: f32,
    dt: f32,
}

#[derive(Clone, Copy, Debug)]
struct Rearticulation {
    at: Tick,
    pitch_log2: f32,
}

#[derive(Clone, Debug, Default)]
#[cfg_attr(test, derive(serde::Serialize, serde::Deserialize))]
pub struct PhonationBatch {
    #[cfg_attr(test, serde(default, skip_serializing_if = "Option::is_none"))]
    pub motion_clock: Option<super::sound::pitch_motion::MotionClock>,
    #[cfg_attr(test, serde(default, skip_serializing_if = "Option::is_none"))]
    pub motion_update: Option<f32>,
    pub body_policy: Option<super::action_candidates::PolicySnapshot>,
    pub source_id: u64,
    pub source_generation: u32,
    pub routing: crate::scenario::control::Routing,
    pub cmds: Vec<ToneCmd>,
    pub tones: Vec<ToneSpec>,
    pub onsets: Vec<OnsetEvent>,
}

impl PhonationBatch {
    pub(crate) fn clear(&mut self) {
        self.motion_clock = None;
        self.motion_update = None;
        self.body_policy = None;
        self.cmds.clear();
        self.tones.clear();
        self.onsets.clear();
    }
}

impl Voice {
    pub(crate) const AMP_EPS: f32 = 1e-6;

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_from_control(
        control: VoiceControl,
        lifecycle: LifecycleConfig,
        assigned_id: u64,
        start_frame: u64,
        metadata: VoiceMetadata,
        fs: f32,
        landscape: Option<&Landscape>,
        seed_offset: u64,
    ) -> Self {
        let seed = seed_offset ^ assigned_id ^ start_frame.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);

        control
            .validate_pitch_application()
            .expect("valid voice pitch application");
        let effective_control = control.clone();
        let pitch_application = select_pitch_application(&effective_control.pitch, None);
        let target_freq = effective_control.pitch.freq.max(1.0);
        let target_pitch_log2 = target_freq.log2();
        let integration_window = PitchController::integration_window_for_freq(target_freq);
        let life = VoiceLife::from_config(&lifecycle);
        let phase = rng.random_range(0.0..std::f32::consts::TAU);
        // Presentation-only voices have no coupling to the habitat meter.
        let modulator = if effective_control.body.routing.to_habitat {
            RenderModulatorSpec::DroneSway {
                phase,
                sway_rate: 0.05,
            }
        } else {
            RenderModulatorSpec::Unmodulated
        };
        let drone_sway = crate::life::sound::RenderModulator::from_spec(modulator);

        let mut phonation_engine =
            PhonationEngine::from_spec(&effective_control.phonation.spec, seed);
        phonation_engine.configure_felt_voice(
            &effective_control.phonation,
            seed_offset,
            assigned_id,
            metadata.generation,
        );
        #[cfg(feature = "research")]
        if effective_control.phonation.research.phrase_boundary > 0.0
            && effective_control.supports_phrase_boundary()
            && let Some(period) = phonation_engine.clock.intrinsic_period_sec()
        {
            // Author mapping: one initial bodily cycle is a quarter note.
            phonation_engine.research.phrase_boundary =
                Some(crate::life::phrase_boundary::PhraseBoundary::new(
                    assigned_id,
                    metadata.generation,
                    fs,
                    effective_control.phonation.research.phrase_boundary,
                    [12., 4. * period, 4. * period],
                ));
        }
        if effective_control.phonation.rest_on_habituation > 0.0 {
            phonation_engine.span.habituation = Some(crate::life::span_gap::SpanGap::new(
                effective_control.phonation.rest_on_habituation,
                seed_offset,
                assigned_id,
                metadata.generation,
                fs,
                target_freq,
            ));
        }
        if effective_control.phonation.sway > 0.0 {
            phonation_engine.sway_rng = Some(rand::SeedableRng::seed_from_u64(
                seed_offset
                    ^ assigned_id.rotate_left(17)
                    ^ u64::from(metadata.generation).rotate_left(39)
                    ^ 0x5357_4159_5f56_4f49,
            ));
        }
        if let Some(periods) = effective_control.phonation.rest_periods {
            let mut finite = effective_control.phonation.spec.clone();
            finite.duration = effective_control
                .phonation
                .finite_duration
                .clone()
                .expect("validated finite rest duration");
            finite.sustain_participation = false;
            let config = crate::life::control_adapters::phonation_config_from_spec(&finite);
            phonation_engine.enable_rest(&config.duration, periods);
        }
        let sustain_participation = effective_control
            .phonation
            .spec
            .is_sustained_participation();
        let tie = effective_control.phonation.tie;
        #[cfg(test)]
        let force_tie = effective_control.phonation.force_tie_attack;
        #[cfg(not(test))]
        let force_tie = false;
        let persistence = effective_control.phonation.articulation_persistence;
        #[cfg(test)]
        let force_base = effective_control.phonation.force_articulation_base;
        #[cfg(not(test))]
        let force_base = false;
        // An inherited policy starts in Base even while mode or J suspends its use.
        if effective_control.pitch.mode == PitchMode::Free
            && sustain_participation
            && ((persistence > 0.0 && persistence < 1.0) || force_base || tie > 0.0 || force_tie)
            && matches!(
                phonation_engine.clock,
                PhonationClock::Participation(_) | PhonationClock::Coupling(_)
            )
        {
            let mut shape = super::shape_policy::ShapePolicy::new(
                if force_base || !(persistence > 0.0 && persistence < 1.0) {
                    1.0
                } else {
                    persistence
                },
                seed,
                fs,
            );
            shape.retention_active = force_base || (persistence > 0.0 && persistence < 1.0);
            shape.enabled =
                effective_control.supports_articulation_persistence() && shape.retention_active;
            if tie > 0.0 || force_tie {
                shape.tie = Some(super::shape_policy::TiePolicy::new(tie, seed));
            }
            #[cfg(test)]
            if effective_control.phonation.observe_articulation {
                shape.observations = Some(vec![(start_frame, super::shape_policy::Shape::Base)]);
            }
            phonation_engine.shape = Some(shape);
        }

        let mut pitch = AnyPitchCore::from_control(&effective_control.pitch, target_pitch_log2);
        let adaptation_config = adaptation_config_from_control(&effective_control.adaptation);
        let adaptation =
            crate::life::adaptation::AdaptationContext::from_config(&adaptation_config, 0);

        let mut body = sound_body::build_sound_body_from_control(
            &effective_control,
            target_freq,
            fs,
            landscape,
            &mut rng,
        );

        body.seed_motion_for_generation(metadata.generation);

        // Perceive with your own body: the LOO pitch search subtracts the voice's
        // own partials. Ratios are fixed at spawn (timbre patches never change the
        // base ratios), so this one-time wiring is sufficient.
        pitch.set_body_ratios(body.snapshot().ratios);

        #[cfg(feature = "research")]
        let initial_dwell = (effective_control.pitch.research.dwell > 0.0).then(|| {
            let (level, excluded) = landscape.map_or((0.5, false), |landscape| {
                pitch.dwell_level(
                    landscape,
                    target_freq,
                    effective_control.pitch.leave_self_out,
                )
            });
            pitch_controller::DwellRecord {
                at: None,
                event: "state",
                elapsed_sec: 0.0,
                phase: 0.0,
                remainder: 0.0,
                level,
                source: if excluded { "self_excluded" } else { "mixed" },
                freq_hz: target_freq,
                weight: effective_control.pitch.research.dwell,
            }
        });
        let mut pitch_ctl = PitchController::new(
            pitch,
            adaptation,
            target_pitch_log2,
            integration_window,
            rng,
        );
        pitch_ctl.set_adaptation_enabled(effective_control.adaptation.enabled);
        #[cfg(feature = "research")]
        {
            pitch_ctl.research.dwell_state = initial_dwell;
        }
        let respond = effective_control.pitch.respond_to_onsets;
        if respond.is_finite() && respond > 0.0 {
            pitch_ctl.respond = Some(pitch_controller::OnsetResponse::new(
                respond,
                landscape.map_or(0, |landscape| landscape.acoustic.space.n_bins()),
            ));
        }
        #[cfg(feature = "research")]
        {
            if effective_control.pitch.research.follow_own_sequence > 0.0
                && effective_control.supports_own_sequence()
            {
                let half = effective_control.pitch.range_oct.clamp(0.0, 6.0) * 0.5;
                pitch_ctl.research.own_sequence =
                    Some(crate::life::own_sequence::OwnSequence::new(
                        seed_offset,
                        assigned_id,
                        metadata.generation,
                        fs,
                        effective_control.pitch.research.follow_own_sequence,
                        (target_pitch_log2 - half, target_pitch_log2 + half),
                    ));
            }

            if effective_control.pitch.research.melodic_continuity > 0.0
                && effective_control.supports_own_sequence()
            {
                let half = effective_control.pitch.range_oct.clamp(0.0, 6.0) * 0.5;
                pitch_ctl.research.melodic =
                    Some(crate::life::melodic_continuity::MelodicContinuity::new(
                        fs,
                        effective_control.pitch.research.melodic_continuity,
                        (target_pitch_log2 - half, target_pitch_log2 + half),
                    ));
            }
        }
        let body_envelope = &effective_control.body.envelope;
        let voice_adsr = Some(super::sound::ToneAdsr {
            attack_sec: body_envelope.attack_sec,
            decay_sec: body_envelope.decay_sec,
            sustain_level: body_envelope.sustain_level,
            release_sec: body_envelope.release_sec,
        });

        let phonation_gate_open =
            !matches!(effective_control.phonation.gate, PhonationGate::WhenViable);

        let voice = Voice {
            pending_motion_amount: None,
            #[cfg(feature = "research")]
            research: ResearchVoice {
                support: VoiceSupportState {
                    body: Default::default(),
                    renderer_phase3: Default::default(),
                    onset: None,
                    held_opportunities: Vec::new(),
                    clock_fs: 0.,
                    clock_step: 1,
                    template: None,
                    template_key: None,
                },
                sequence_control: ((effective_control.pitch.research.follow_own_sequence > 0.0
                    || effective_control.pitch.research.melodic_continuity > 0.0)
                    && effective_control.supports_own_sequence())
                .then(sequence_execution::DeferredPitch::default),
            },

            harmonic: VoiceHarmonicState {
                member: false,
                temperature_bonus: 0.0,
                events: Vec::new(),
                waiting: false,
                neighbors: Default::default(),
            },
            birth_tick: None,

            participation_pitch: ParticipationPitchState {
                steps: Vec::new(),
                application: pitch_application,
                adopted: false,
                adoption_application: pitch_application,
                last_onset_log2: None,
                pending: None,
                glide_target: None,
                rearticulations: Vec::new(),
            },
            release: ReleaseState {
                gain: 1.0,
                sec: 0.03,
                pending: false,
                remove_pending: false,
            },
            sustain_participation,
            id: assigned_id,
            metadata,
            fixed_body_method: effective_control.body.method,
            fixed_phonation_timing: effective_control.phonation.spec.timing_update_kind(),
            base_control: control,
            effective_control,
            life,
            planned_gate: 1.0,
            drone_sway,
            pitch_ctl,
            phonation_engine,
            body,
            last_signal: Default::default(),
            phonation_scratch: Default::default(),
            active_render_notes: Vec::new(),
            amp_update_pending: false,
            previous_target_amp: 0.0,
            control_tick: None,
            life_accumulator: None,
            voice_adsr,
            phonation_gate_open,
        };
        voice.with_initial_support(landscape)
    }

    #[cfg(feature = "research")]
    fn with_initial_support(mut self, landscape: Option<&Landscape>) -> Self {
        if let Some(landscape) = landscape.filter(|l| l.harmonic.research.support_weights.active())
            && self.effective_control.pitch.leave_self_out
        {
            self.refresh_support_template(landscape);
        }
        self
    }

    #[cfg(not(feature = "research"))]
    #[inline(always)]
    fn with_initial_support(self, _: Option<&Landscape>) -> Self {
        self
    }

    pub fn metadata(&self) -> &VoiceMetadata {
        &self.metadata
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    /// Whether the `phonate_when_viable()` gate has latched open. Always
    /// `true` for the default `Immediate` gate; a one-way latch for
    /// `WhenViable` (see `update_phonation_gate`).
    pub fn phonation_gate_open(&self) -> bool {
        self.phonation_gate_open
    }

    pub fn target_pitch_log2(&self) -> f32 {
        self.pitch_ctl.target_pitch_log2()
    }

    pub fn integration_window(&self) -> f32 {
        self.pitch_ctl.integration_window()
    }

    pub fn release_gain(&self) -> f32 {
        self.release.gain
    }

    pub fn energy(&self) -> f32 {
        self.life.energy
    }
}

// Spec -> Voice construction lives here so the IR layer (`scenario`) never
// depends on the domain layer: life consumes the IR, not the reverse.
impl VoiceSpec {
    pub fn spawn(
        &self,
        assigned_id: u64,
        start_frame: u64,
        metadata: VoiceMetadata,
        fs: f32,
        seed_offset: u64,
    ) -> Voice {
        self.spawn_with_landscape(assigned_id, start_frame, metadata, fs, None, seed_offset)
    }

    pub fn spawn_with_landscape(
        &self,
        assigned_id: u64,
        start_frame: u64,
        metadata: VoiceMetadata,
        fs: f32,
        landscape: Option<&Landscape>,
        seed_offset: u64,
    ) -> Voice {
        Voice::spawn_from_control(
            self.control.clone(),
            self.lifecycle.clone(),
            assigned_id,
            start_frame,
            metadata,
            fs,
            landscape,
            seed_offset,
        )
    }
}

#[cfg(test)]
#[path = "voice_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "pitch_application_tests.rs"]
mod pitch_application_tests;

#[cfg(test)]
#[path = "sustained_participation.rs"]
mod sustained_participation;

#[cfg(test)]
#[path = "rearticulation_boundary_tests.rs"]
mod rearticulation_boundary_tests;

#[cfg(test)]
#[path = "tie_tests.rs"]
mod tie_tests;

#[cfg(test)]
#[path = "synchronized_tests.rs"]
mod synchronized_tests;
