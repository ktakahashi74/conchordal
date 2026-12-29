pub(crate) const MAX_EXTRA_GATES: u64 = 4096;

use crate::life::arrival_cost::ArrivalContext;
use rand::{RngExt, rngs::SmallRng};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::f32::consts::TAU;
use std::fmt;

use crate::core::float::sanitize01;
use crate::core::meter::MeterState;
use crate::core::temporal_expectation::TemporalForecast;
use crate::core::timebase::Tick;
use crate::life::control_adapters::phonation_config_from_spec;
use crate::life::gate_clock::next_gate_tick;
use crate::life::temporal_participation::TemporalParticipation;
use crate::scenario::{
    DurationConfig, OnsetConfig, PhonationClockConfig, PhonationConfig, PhonationMode,
    PhonationSpec,
};

#[path = "phonation_clock.rs"]
mod clock;
#[cfg(feature = "research")]
#[path = "phonation_engine/felt/active.rs"]
mod felt;
#[cfg(not(feature = "research"))]
#[path = "phonation_engine/felt/inactive.rs"]
mod felt;
#[path = "phonation_rules.rs"]
mod rules;
#[path = "phonation_timing.rs"]
mod timing;
#[cfg(feature = "research")]
pub(crate) use felt::FeltRhythmRecord;
pub(crate) use felt::FeltVoice;

#[cfg(feature = "research")]
#[path = "phonation_engine/clock_onset/active.rs"]
mod clock_onset;
#[cfg(not(feature = "research"))]
#[path = "phonation_engine/clock_onset/inactive.rs"]
mod clock_onset;

pub use crate::life::time::beat_clock::CandidatePoint;
pub(crate) use crate::life::time::span::{ParticipationSpan, RestPhase, RestState};
use clock::COUPLING_PULL_K;
pub use clock::{CouplingClock, ParticipationClock, PhonationClock};
pub(crate) use clock::{MAX_ONSET_RATE_HZ, ParticipationPrediction};
pub use rules::{DurationPlan, DurationRule, OnsetContext, OnsetRule};
pub use timing::{GateBoundary, ThetaGrid};

pub type ToneId = u64;

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(test, derive(serde::Serialize, serde::Deserialize))]
pub struct OnsetKick {
    pub strength: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(test, derive(serde::Serialize, serde::Deserialize))]
pub struct ToneUpdate {
    pub target_freq_hz: Option<f32>,
    /// Final output target amp (linear).
    pub target_amp: Option<f32>,
    pub continuous_drive: Option<f32>,
}

impl ToneUpdate {
    pub fn is_empty(&self) -> bool {
        self.target_freq_hz.is_none()
            && self.target_amp.is_none()
            && self.continuous_drive.is_none()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(test, derive(serde::Serialize, serde::Deserialize))]
pub enum ToneCmd {
    On {
        tone_id: ToneId,
        kick: OnsetKick,
    },
    Off {
        tone_id: ToneId,
        off_tick: Tick,
    },
    Update {
        tone_id: ToneId,
        at_tick: Option<Tick>,
        update: ToneUpdate,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct IntervalInput {
    pub gate: u64,
    pub tick: Tick,
    pub dt_sec: f32,
    pub weight: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct CoreTickCtx {
    pub now_tick: Tick,
    pub frame_end: Tick,
    pub fs: f32,
    pub rhythms: MeterState,
}

#[derive(Debug, Clone, Copy)]
pub struct CoreState {
    pub is_alive: bool,
    /// Whether a new onset may be materialized this tick. `false` suppresses
    /// onset emission (Hold and candidate-processing paths alike) without
    /// touching clock/candidate generation, so entrainment keeps advancing
    /// while a voice is gated (e.g. `phonate_when_viable()`) and can join the
    /// beat the moment it opens.
    pub onset_allowed: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct ToneOnEvent {
    pub tone_id: ToneId,
    pub onset_tick: Tick,
    pub participation_onset: bool,
}

#[derive(Debug, Clone, Copy)]
#[cfg_attr(test, derive(serde::Serialize, serde::Deserialize))]
pub struct OnsetEvent {
    pub gate: u64,
    pub onset_tick: Tick,
    pub strength: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingOff {
    off_tick: Tick,
    tone_id: ToneId,
}

impl Ord for PendingOff {
    fn cmp(&self, other: &Self) -> Ordering {
        self.off_tick
            .cmp(&other.off_tick)
            .then_with(|| self.tone_id.cmp(&other.tone_id))
    }
}

impl PartialOrd for PendingOff {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Default)]
struct HoldCore {
    note_on_sent: bool,
    tone_id: Option<ToneId>,
}

#[cfg(feature = "research")]
#[derive(Default)]
struct PhraseReservation(Option<crate::life::phrase_boundary::Reservation>);

#[cfg(feature = "research")]
impl PhraseReservation {
    fn at_opportunity(engine: &mut PhonationEngine, tick: Tick) -> Self {
        Self(
            engine
                .research
                .phrase_boundary
                .as_mut()
                .and_then(|p| p.opportunity(tick)),
        )
    }

    fn select(self, engine: &mut PhonationEngine, tone_id: ToneId) {
        if let Some(mut reservation) = self.0 {
            reservation.tone = tone_id;
            engine.research.phrase_boundary.as_mut().unwrap().selected = Some(reservation);
        }
    }
}

#[cfg(not(feature = "research"))]
#[derive(Default)]
struct PhraseReservation;

#[cfg(not(feature = "research"))]
impl PhraseReservation {
    #[inline(always)]
    fn at_opportunity(_: &mut PhonationEngine, _: Tick) -> Self {
        Self
    }

    #[inline(always)]
    fn select(self, _: &mut PhonationEngine, _: ToneId) {}
}

pub struct PhonationEngine {
    pub(crate) felt: FeltVoice,
    #[cfg(feature = "research")]
    pub(crate) research: ResearchPhonationEngine,
    pub(crate) span: ParticipationSpan,
    pub(crate) shape: Option<crate::life::shape_policy::ShapePolicy>,
    /// Probability that a participation opportunity is taken, from the Population's
    /// shared sway; below 1 an opportunity is skipped on a private draw.
    pub(crate) participation_activity: f32,
    /// Present only for Voices whose Population sways.
    pub(crate) sway_rng: Option<SmallRng>,
    pub(crate) sustain_participation: bool,
    #[cfg(test)]
    pub(crate) synchronized_counts: [usize; 4],
    pub clock: PhonationClock,
    pub onset_rule: OnsetRule,
    pub duration_rule: DurationRule,
    pub mode: PhonationMode,
    measure_accent: f32,
    hold: HoldCore,
    pub next_tone_id: ToneId,
    last_tick: Option<Tick>,
    active_notes: u32,
    pending_off: BinaryHeap<Reverse<PendingOff>>,
    scratch_candidates: Vec<CandidatePoint>,
    scratch_merged: Vec<CandidatePoint>,
    scratch_grid: ThetaGrid,
}

#[cfg(feature = "research")]
#[derive(Default)]
pub(crate) struct ResearchPhonationEngine {
    pub(crate) phrase_boundary: Option<crate::life::phrase_boundary::PhraseBoundary>,
    pub(crate) expression_active: bool,
    pub(crate) support_action: Option<crate::life::support_action::Context>,
    pub(crate) support_held_enabled: bool,
    pub(crate) held_window: Option<(Tick, Option<Tick>)>,
    pub(crate) held_next: Option<Tick>,
    held_consumed: Option<Tick>,
    held_started: bool,
    #[cfg(test)]
    pub(crate) held_comparison: Option<(Tick, Tick)>,
}

impl fmt::Debug for PhonationEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhonationEngine")
            .field("next_tone_id", &self.next_tone_id)
            .field("active_notes", &self.active_notes)
            .field("mode", &self.mode)
            .finish()
    }
}

impl PhonationEngine {
    #[cfg(feature = "research")]
    pub(super) fn expression_active(&self) -> bool {
        self.research.expression_active
    }

    #[cfg(not(feature = "research"))]
    #[inline(always)]
    pub(super) fn expression_active(&self) -> bool {
        false
    }

    #[cfg(not(feature = "research"))]
    #[inline(always)]
    pub(super) fn support_held_active(&self) -> bool {
        false
    }

    pub(crate) fn tracks_tails(&self) -> bool {
        self.span.tracks_tails()
    }

    pub(crate) fn advance_span(&mut self, at: Tick) {
        self.span.advance(at);
    }

    pub(crate) fn set_span_pitch(&mut self, at: Tick, current: f32, next: f32) {
        self.advance_span(at);
        if let Some(gap) = &mut self.span.habituation {
            gap.set_pitch_readout(current, next);
        }
    }

    fn span_opportunity(&mut self, at: Tick, fs: f32, out: &mut Vec<ToneCmd>) {
        if !self.span.on_opportunity(at) {
            return;
        }
        if let Some(tone_id) = self.hold.tone_id.take() {
            self.pending_off.retain(|off| off.0.tone_id != tone_id);
            let already_quiet = self
                .span
                .habituation
                .as_ref()
                .is_some_and(|gap| gap.acoustic_quiet);
            if !already_quiet {
                out.push(ToneCmd::Off {
                    tone_id,
                    off_tick: at,
                });
            }
            self.active_notes = self.active_notes.saturating_sub(1);
            if let Some(rest) = &mut self.span.fixed {
                rest.phase = RestPhase::Waiting(at);
            }
            if let Some(gap) = &mut self.span.habituation {
                gap.off(at);
            }
            if already_quiet {
                self.rest_tail_finished(at, fs);
            }
        } else if let Some(gap) = &mut self.span.habituation {
            gap.off(at);
            gap.quiet(at, Some(at));
        }
    }

    pub(crate) fn reserve_synchronized_hop(&mut self, hop: usize, fs: f32) -> usize {
        // Phase pull is bounded by the existing half-cycle error range.
        let count = (hop as f64 / f64::from(fs)
            * f64::from(MAX_ONSET_RATE_HZ)
            * f64::from(1.0 + COUPLING_PULL_K * 0.5))
        .ceil() as usize
            + 1;
        self.scratch_candidates.reserve(count);
        self.scratch_merged.reserve(count);
        let hold = if self.span.fixed.is_some() {
            self.duration_rule
                .estimate_hold()
                .unwrap_or(0.0)
                .ceil()
                .min(MAX_EXTRA_GATES as f32) as usize
        } else {
            0
        };
        self.scratch_grid.boundaries.reserve(count + hold + 2);
        count
    }

    pub(crate) fn configure_felt_voice(
        &mut self,
        control: &crate::scenario::control::PhonationControl,
        seed: u64,
        id: u64,
        generation: u32,
    ) {
        self.felt = FeltVoice::new(control, seed, id, generation);
        if let PhonationClock::Coupling(clock) = &mut self.clock {
            clock.listen_first(control.listen_first);
        }
        if let PhonationClock::Participation(clock) = &mut self.clock {
            #[cfg(feature = "research")]
            {
                clock.listen_first = control.listen_first > 0.0 && control.move_along.is_some();
            }
            let gather = control.gather_moves;
            clock.moving_body = (control.move_along)
                .map(|sway| crate::life::temporal_participation::MovingBody { sway, gather });
        }
    }

    pub(crate) fn prepare_synchronized_hop(&mut self, ctx: &CoreTickCtx) {
        if self.sustain_participation && matches!(self.clock, PhonationClock::Coupling(_)) {
            self.scratch_candidates.clear();
            if !self.try_gather_felt_candidates(ctx) {
                self.clock
                    .gather_candidates(ctx, &mut self.scratch_candidates);
            }
            Self::merge_candidates_into(&mut self.scratch_merged, &mut self.scratch_candidates);
        }
    }

    pub(crate) fn enable_rest(&mut self, duration: &DurationConfig, periods: f32) {
        assert!(self.sustain_participation);
        self.duration_rule = DurationRule::from_config(duration);
        self.span.fixed = Some(RestState {
            periods,
            phase: RestPhase::Ready,
        });
        self.pending_off.reserve(1);
    }

    pub(crate) fn rest_tail_finished(&mut self, at: Tick, fs: f32) {
        let period = self.clock.intrinsic_period_sec();
        self.span.on_tail_quiet(at, fs, period);
    }

    pub(crate) fn rest_resume(&mut self, at: Tick) {
        self.span.resume_fixed(at);
    }

    pub(crate) fn observe_participation_context(
        &mut self,
        own: &crate::core::temporal_expectation::OwnSoundHistory,
        emit: impl FnMut(crate::life::temporal_participation::ParticipationContextUpdate),
    ) {
        if let PhonationClock::Participation(clock) = &mut self.clock
            && let Some(policy) = clock.policy.as_mut()
        {
            policy.observe_context(own, emit);
        }
    }

    pub(crate) fn set_outcome_forecast(&mut self, forecast: Option<&TemporalForecast>) {
        if let PhonationClock::Participation(clock) = &mut self.clock {
            clock.outcome_forecast = forecast.copied();
        }
    }

    pub(crate) fn drain_participation_predictions(
        &mut self,
    ) -> impl Iterator<Item = ParticipationPrediction> + '_ {
        match &mut self.clock {
            PhonationClock::Participation(clock) => Some(&mut clock.issued_predictions),
            _ => None,
        }
        .into_iter()
        .flat_map(|predictions| predictions.drain(..))
    }

    pub(crate) fn uses_participation(&self) -> bool {
        matches!(self.clock, PhonationClock::Participation(_))
    }

    pub(crate) fn needs_temporal_context(&self, now: Tick, end: Tick) -> bool {
        matches!(&self.clock, PhonationClock::Participation(clock)
            if clock.coupling > 0.0 && clock.policy.as_ref().is_none_or(|p| p.needs_forecast(now, end)))
    }

    pub(crate) fn set_sound_adsr(&mut self, adsr: Option<crate::life::sound::ToneAdsr>) {
        if let PhonationClock::Participation(clock) = &mut self.clock {
            clock.adsr = adsr;
        }
    }

    pub(crate) fn set_temporal_context(
        &mut self,
        forecast: Option<&TemporalForecast>,
        own_profile: [f32; 3],
    ) {
        if let PhonationClock::Participation(clock) = &mut self.clock {
            clock.forecast = forecast.copied();
            clock.own_profile = own_profile;
        }
    }

    /// Lend the shared rhythm for one round of decisions, or take it back.
    pub(crate) fn set_heard_rhythm(
        &mut self,
        heard: Option<crate::life::rhythm_follower::HeardRhythm>,
    ) {
        if let PhonationClock::Participation(clock) = &mut self.clock {
            if heard.is_none()
                && let Some(policy) = &mut clock.policy
            {
                policy.rhythm.forget();
            }
            clock.rhythm = heard;
        }
    }

    pub fn from_spec(spec: &PhonationSpec, seed: u64) -> Self {
        let config = phonation_config_from_spec(spec);
        Self::from_config(&config, seed)
    }

    pub(crate) fn from_config(config: &PhonationConfig, seed: u64) -> Self {
        let onset_rule = OnsetRule::from_config(&config.onset);
        let duration_rule = DurationRule::from_config(&config.duration);
        Self {
            #[cfg(feature = "research")]
            research: Default::default(),

            span: ParticipationSpan::default(),
            shape: None,
            participation_activity: 1.0,
            sway_rng: None,
            #[cfg(test)]
            synchronized_counts: [0; 4],
            sustain_participation: config.mode == PhonationMode::Hold
                && matches!(
                    config.clock,
                    PhonationClockConfig::Participation { .. }
                        | PhonationClockConfig::Coupling { .. }
                ),
            felt: Default::default(),
            clock: PhonationClock::from_config(&config.clock, seed),
            onset_rule,
            duration_rule,
            mode: config.mode,
            measure_accent: sanitize01(config.measure_accent),
            hold: HoldCore::default(),

            next_tone_id: 0,
            last_tick: None,
            active_notes: 0,
            pending_off: BinaryHeap::new(),

            scratch_candidates: Vec::new(),
            scratch_merged: Vec::new(),
            scratch_grid: ThetaGrid::default(),
        }
    }

    pub fn has_active_notes(&self) -> bool {
        self.active_notes > 0
    }

    fn tick_hold(
        &mut self,
        ctx: &CoreTickCtx,
        state: &CoreState,
        min_allowed_onset_tick: Option<Tick>,
        out_cmds: &mut Vec<ToneCmd>,
        out_events: &mut Vec<ToneOnEvent>,
        out_onsets: &mut Vec<OnsetEvent>,
    ) {
        self.advance_span(ctx.now_tick);
        let allow_onset = self.span.allows_on()
            && min_allowed_onset_tick
                .map(|min_tick| ctx.now_tick >= min_tick)
                .unwrap_or(true);
        let baseline_onset =
            allow_onset && state.onset_allowed && state.is_alive && !self.hold.note_on_sent;
        #[cfg(feature = "research")]
        if state.is_alive && self.support_held_active() {
            use crate::life::support_action::Action;
            let baseline = if baseline_onset {
                Action::Onset
            } else {
                Action::Continue
            };
            let Some(selected) = self.choose_held(ctx.now_tick, baseline) else {
                return;
            };
            if selected == Action::Release {
                if let Some(tone_id) = self.hold.tone_id.take() {
                    out_cmds.push(ToneCmd::Off {
                        tone_id,
                        off_tick: ctx.now_tick,
                    });
                    self.active_notes = self.active_notes.saturating_sub(1);
                    self.hold.note_on_sent = false;
                    let context = self.research.support_action.as_mut().unwrap();
                    context.body = crate::life::support_action::Body::Unknown;
                }
                return;
            }
            if baseline_onset && selected == Action::Continue {
                return;
            }
        }
        if baseline_onset {
            let tone_id = self.next_tone_id;
            self.next_tone_id = self.next_tone_id.wrapping_add(1);
            self.hold.note_on_sent = true;
            self.hold.tone_id = Some(tone_id);
            if let Some(gap) = &mut self.span.habituation {
                gap.on(ctx.now_tick, false);
            }
            out_cmds.push(ToneCmd::On {
                tone_id,
                kick: OnsetKick { strength: 1.0 },
            });
            self.active_notes = self.active_notes.saturating_add(1);
            #[cfg(feature = "research")]
            if let Some(context) = &mut self.research.support_action {
                context.body = crate::life::support_action::Body::Unknown;
            }
            out_events.push(ToneOnEvent {
                tone_id,
                onset_tick: ctx.now_tick,
                participation_onset: false,
            });
            out_onsets.push(OnsetEvent {
                gate: 0,
                onset_tick: ctx.now_tick,
                strength: 1.0,
            });
        }
        if !state.is_alive
            && let Some(gap) = &mut self.span.habituation
        {
            gap.finish(ctx.now_tick);
        }
        if !state.is_alive
            && let Some(tone_id) = self.hold.tone_id.take()
        {
            out_cmds.push(ToneCmd::Off {
                tone_id,
                off_tick: ctx.now_tick,
            });
            self.active_notes = self.active_notes.saturating_sub(1);
        }
    }

    /// Restart a held tone at the requested sample, independent of pitch selection.
    pub(crate) fn rearticulate_hold(
        &mut self,
        ctx: &CoreTickCtx,
        state: &CoreState,
        out_cmds: &mut Vec<ToneCmd>,
        out_events: &mut Vec<ToneOnEvent>,
        out_onsets: &mut Vec<OnsetEvent>,
    ) -> bool {
        debug_assert!(matches!(self.mode, PhonationMode::Hold));
        // Release ignores a held-tone restart on another phonation mode.
        if !matches!(self.mode, PhonationMode::Hold) {
            return false;
        }
        if !state.is_alive || !state.onset_allowed {
            return false;
        }
        #[cfg(feature = "research")]
        if self.support_held_active() {
            use crate::life::support_action::Action;
            let Some(chosen) = self.choose_held(ctx.now_tick, Action::Onset) else {
                return false;
            };
            if chosen == Action::Continue {
                return false;
            }
            if chosen == Action::Release {
                if let Some(tone_id) = self.hold.tone_id.take() {
                    out_cmds.push(ToneCmd::Off {
                        tone_id,
                        off_tick: ctx.now_tick,
                    });
                    self.active_notes = self.active_notes.saturating_sub(1);
                    self.hold.note_on_sent = false;
                }
                let context = self.research.support_action.as_mut().unwrap();
                context.body = crate::life::support_action::Body::Unknown;
                return false;
            }
        }
        if let Some(tone_id) = self.hold.tone_id.take() {
            out_cmds.push(ToneCmd::Off {
                tone_id,
                off_tick: ctx.now_tick,
            });
            self.active_notes = self.active_notes.saturating_sub(1);
        }
        self.hold.note_on_sent = false;
        #[cfg(feature = "research")]
        if let Some(context) = &mut self.research.support_action {
            context.body = crate::life::support_action::Body::Unknown;
        }
        #[cfg(feature = "research")]
        let context = self.research.support_action.take();
        #[cfg(feature = "research")]
        let enabled = std::mem::replace(&mut self.research.support_held_enabled, false);
        self.tick_hold(ctx, state, None, out_cmds, out_events, out_onsets);
        #[cfg(feature = "research")]
        {
            self.research.support_action = context;
            self.research.support_held_enabled = enabled;
        }
        true
    }

    pub(crate) fn initial_participating_hold(
        &mut self,
        ctx: &CoreTickCtx,
        state: &CoreState,
        cmds: &mut Vec<ToneCmd>,
        events: &mut Vec<ToneOnEvent>,
        onsets: &mut Vec<OnsetEvent>,
    ) {
        let before = onsets.len();
        if !state.is_alive
            && let Some(rest) = self.span.fixed.as_mut()
        {
            self.pending_off.clear();
            rest.phase = RestPhase::Finished;
        }
        // A waiting Voice starts its hold through the same candidate as a reattack.
        #[cfg(feature = "research")]
        if matches!(&self.clock, PhonationClock::Participation(c) if c.listen_first)
            && state.is_alive
        {
            return;
        }
        self.tick_hold(ctx, state, None, cmds, events, onsets);
        if onsets.len() > before
            && let PhonationClock::Participation(c) = &mut self.clock
        {
            c.initial_hold_on = Some(ctx.now_tick);
        }
        if onsets.len() > before && self.span.fixed.is_some() {
            debug_assert!(self.hold.tone_id.is_some());
            // Release skips duration scheduling when no held tone can receive its Off.
            let Some(tone_id) = self.hold.tone_id else {
                return;
            };
            let onset = OnsetContext {
                tone_id,
                tick: ctx.now_tick,
                gate: 0,
            };
            let mut grid = std::mem::take(&mut self.scratch_grid);
            grid.rebuild_from_candidates(&[CandidatePoint {
                tick: ctx.now_tick,
                gate: 0,
            }]);
            let period = self.clock.fixed_period_ticks(ctx.fs);
            self.schedule_duration(onset, ctx, &mut grid, period);
            self.scratch_grid = grid;
        }
    }

    pub(crate) fn set_adoption_candidate(&mut self, at: Option<Tick>) {
        if let PhonationClock::Participation(c) = &mut self.clock {
            c.adoption_candidate = at;
        }
    }

    fn schedule_note_off(&mut self, tone_id: ToneId, off_tick: Tick) {
        self.pending_off
            .push(Reverse(PendingOff { off_tick, tone_id }));
    }

    fn drain_note_offs(&mut self, up_to_tick: Tick, out_cmds: &mut Vec<ToneCmd>) {
        while let Some(Reverse(next)) = self.pending_off.peek().copied() {
            if next.off_tick > up_to_tick {
                break;
            }
            self.advance_span(next.off_tick);
            self.pending_off.pop();
            if let Some(gap) = &mut self.span.habituation {
                gap.off(next.off_tick);
            }
            if let Some(rest) = self.span.fixed.as_mut()
                && self.hold.tone_id == Some(next.tone_id)
            {
                self.hold.tone_id = None;
                rest.phase = RestPhase::Waiting(next.off_tick);
            }
            out_cmds.push(ToneCmd::Off {
                tone_id: next.tone_id,
                off_tick: next.off_tick,
            });
            self.active_notes = self.active_notes.saturating_sub(1);
        }
    }

    fn schedule_hold_theta(
        &mut self,
        onset: OnsetContext,
        hold_theta: f32,
        ctx: &CoreTickCtx,
        timing_grid: &mut ThetaGrid,
        fixed_period: Option<f64>,
    ) -> Tick {
        let hold_theta = if hold_theta.is_finite() {
            hold_theta.max(0.0)
        } else {
            0.0
        };
        let off_pos = onset.gate as f64 + hold_theta as f64;
        let mapped_off = match &self.clock {
            #[cfg(feature = "research")]
            PhonationClock::Coupling(clock)
                if clock.research.expression.is_some_and(|e| {
                    onset.tick >= (e.start * f64::from(ctx.fs)).round() as Tick
                }) =>
            {
                clock.expression_gate_tick(self.felt.hold_position(off_pos), ctx.fs)
            }
            _ => None,
        };
        let off_tick_opt =
            mapped_off.or_else(|| Self::tick_for_gate_pos(off_pos, ctx, timing_grid, fixed_period));
        let fallback = timing_grid
            .boundaries
            .last()
            .map(|boundary| boundary.tick)
            .unwrap_or(onset.tick);
        let off_tick = off_tick_opt.unwrap_or(fallback).max(onset.tick);
        self.schedule_note_off(onset.tone_id, off_tick);
        off_tick
    }

    /// Map a fractional gate position to a tick on the timing grid.
    fn tick_for_gate_pos(
        gate_pos: f64,
        ctx: &CoreTickCtx,
        timing_grid: &mut ThetaGrid,
        fixed_period: Option<f64>,
    ) -> Option<Tick> {
        if !gate_pos.is_finite() || gate_pos < 0.0 {
            return None;
        }
        let off_gate_f = gate_pos.floor();
        if off_gate_f >= u64::MAX as f64 {
            return None;
        }
        let mut off_gate = off_gate_f as u64;
        let mut off_phase = (gate_pos - off_gate_f).clamp(0.0, 1.0);
        if off_phase >= 1.0 {
            off_phase = 0.0;
            off_gate = off_gate.saturating_add(1);
        }
        timing_grid.ensure_boundaries_until(ctx, off_gate.saturating_add(1), fixed_period);
        timing_grid.tick_at(off_gate, off_phase as f32)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tick(
        &mut self,
        ctx: &CoreTickCtx,
        state: &CoreState,
        min_allowed_onset_tick: Option<Tick>,
        out_cmds: &mut Vec<ToneCmd>,
        out_events: &mut Vec<ToneOnEvent>,
        out_onsets: &mut Vec<OnsetEvent>,
    ) {
        if let PhonationClock::Participation(clock) = &mut self.clock {
            clock.hop_frames = ctx.frame_end.saturating_sub(ctx.now_tick);
        }
        self.tick_with_arrival(
            ctx,
            state,
            min_allowed_onset_tick,
            None,
            out_cmds,
            out_events,
            out_onsets,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tick_with_arrival(
        &mut self,
        ctx: &CoreTickCtx,
        state: &CoreState,
        min_allowed_onset_tick: Option<Tick>,
        arrival: Option<&ArrivalContext<'_>>,
        out_cmds: &mut Vec<ToneCmd>,
        out_events: &mut Vec<ToneOnEvent>,
        out_onsets: &mut Vec<OnsetEvent>,
    ) {
        if matches!(self.mode, PhonationMode::Hold) && !self.sustain_participation {
            self.tick_hold(
                ctx,
                state,
                min_allowed_onset_tick,
                out_cmds,
                out_events,
                out_onsets,
            );
            return;
        }
        if self.sustain_participation && matches!(self.clock, PhonationClock::Coupling(_)) {
            let merged = std::mem::take(&mut self.scratch_merged);
            let start = merged.partition_point(|c| c.tick < ctx.now_tick);
            let end = merged.partition_point(|c| c.tick < ctx.frame_end);
            let candidates = &merged[start..end];
            let mut grid = std::mem::take(&mut self.scratch_grid);
            grid.rebuild_from_candidates(candidates);
            self.process_candidates(
                ctx,
                candidates,
                &mut grid,
                state,
                min_allowed_onset_tick,
                out_cmds,
                out_events,
                out_onsets,
            );
            self.scratch_merged = merged;
            self.scratch_grid = grid;
            return;
        }
        if self.uses_participation() {
            if let PhonationClock::Participation(clock) = &mut self.clock {
                clock.hold_theta = self.duration_rule.estimate_hold().unwrap_or(0.0);
            }
            let mut timing_grid = std::mem::take(&mut self.scratch_grid);
            let mut cursor = ctx.now_tick;
            while cursor < ctx.frame_end {
                let (boundary, segment_ctx, effective_state) = if self.span.fixed.is_some() {
                    self.drain_note_offs(cursor, out_cmds);
                    self.advance_span(cursor);
                    self.rest_resume(cursor);
                    let boundary = self
                        .span
                        .next_fixed_boundary(cursor)
                        .unwrap_or(ctx.frame_end)
                        .min(ctx.frame_end);
                    let mut state = *state;
                    state.onset_allowed &= self.span.fixed_allows_on();
                    (
                        boundary,
                        CoreTickCtx {
                            frame_end: boundary,
                            ..*ctx
                        },
                        state,
                    )
                } else {
                    (ctx.frame_end, *ctx, *state)
                };
                if let Some(shape) = self.shape.as_mut() {
                    shape.has_tone = self.hold.tone_id.is_some();
                }
                let PhonationClock::Participation(clock) = &mut self.clock else {
                    unreachable!()
                };
                let Some(candidate) = clock.candidate(
                    &segment_ctx,
                    cursor,
                    effective_state.is_alive && effective_state.onset_allowed,
                    arrival,
                    self.shape.as_mut(),
                ) else {
                    if boundary == ctx.frame_end {
                        break;
                    }
                    self.drain_note_offs(boundary.saturating_sub(1), out_cmds);
                    cursor = boundary;
                    continue;
                };
                timing_grid.rebuild_from_candidates(&[candidate]);
                let before = out_onsets.len();
                // Process in timestamp order so earlier outcomes inform later candidates.
                let segment = CoreTickCtx {
                    frame_end: candidate.tick.saturating_add(1),
                    ..*ctx
                };
                self.process_candidates(
                    &segment,
                    &[candidate],
                    &mut timing_grid,
                    &effective_state,
                    min_allowed_onset_tick,
                    out_cmds,
                    out_events,
                    out_onsets,
                );
                let PhonationClock::Participation(clock) = &mut self.clock else {
                    unreachable!()
                };
                clock.resolve(candidate.tick, out_onsets.len() > before);
                if let Some(shape) = self.shape.as_mut() {
                    shape.veto_plan = false;
                    if out_onsets.len() > before
                        && let Some(tie) = shape.tie.as_mut()
                    {
                        tie.pending_pitch = false;
                    }
                }
                cursor = candidate.tick.saturating_add(1);
            }
            self.drain_note_offs(ctx.frame_end.saturating_sub(1), out_cmds);
            self.scratch_grid = timing_grid;
            return;
        }
        self.scratch_candidates.clear();
        if !self.try_gather_felt_candidates(ctx) {
            self.clock
                .gather_candidates(ctx, &mut self.scratch_candidates);
        }
        Self::merge_candidates_into(&mut self.scratch_merged, &mut self.scratch_candidates);
        let merged = std::mem::take(&mut self.scratch_merged);
        let mut timing_grid = std::mem::take(&mut self.scratch_grid);
        timing_grid.rebuild_from_candidates(&merged);
        self.process_candidates(
            ctx,
            &merged,
            &mut timing_grid,
            state,
            min_allowed_onset_tick,
            out_cmds,
            out_events,
            out_onsets,
        );
        self.scratch_merged = merged;
        self.scratch_grid = timing_grid;
    }

    fn dt_for_candidate(&self, c: &CandidatePoint, fs: f32) -> f32 {
        if self.last_tick == Some(c.tick) {
            0.0
        } else {
            match self.last_tick {
                Some(prev_tick) => {
                    if c.tick < prev_tick {
                        debug_assert!(false, "candidate ticks must be non-decreasing");
                        0.0
                    } else {
                        let dt_ticks = c.tick - prev_tick;
                        let dt = dt_ticks as f32 / fs;
                        if dt.is_finite() { dt } else { 0.0 }
                    }
                }
                None => 0.0,
            }
        }
    }

    fn schedule_duration(
        &mut self,
        onset: OnsetContext,
        ctx: &CoreTickCtx,
        timing_grid: &mut ThetaGrid,
        fixed_period: Option<f64>,
    ) -> Option<Tick> {
        let plan = self.duration_rule.on_note_on(onset);
        match plan {
            DurationPlan::HoldTheta(hold_theta) => {
                let off =
                    self.schedule_hold_theta(onset, hold_theta, ctx, timing_grid, fixed_period);
                if let Some(a) = self.span.fixed.as_mut() {
                    a.phase = RestPhase::Continue(off);
                }
                Some(off)
            }
            DurationPlan::None => None,
        }
    }

    /// A swayed Population leaves an otherwise eligible opportunity on a private draw.
    fn sway_skips(&mut self) -> bool {
        self.participation_activity < 1.0
            && self
                .sway_rng
                .as_mut()
                .is_some_and(|rng| rng.random::<f32>() >= self.participation_activity)
    }

    /// A Voice with a moving body keeps a moved pitch for a later turn when little
    /// of its body arrives with this one. Only a listening Voice gathers its entry.
    fn body_holds(&mut self, tick: Tick) -> bool {
        let sounding = self.hold.tone_id.is_some();
        let PhonationClock::Participation(clock) = &mut self.clock else {
            return false;
        };
        #[cfg(feature = "research")]
        let sounding = sounding || clock.listen_first;
        sounding
            && clock
                .policy
                .as_mut()
                .is_some_and(|policy| policy.body_holds(tick))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_candidate(
        &mut self,
        ctx: &CoreTickCtx,
        c: &CandidatePoint,
        mut kick: OnsetKick,
        phrase: PhraseReservation,
        timing_grid: &mut ThetaGrid,
        fixed_period: Option<f64>,
        out_cmds: &mut Vec<ToneCmd>,
        out_events: &mut Vec<ToneOnEvent>,
        out_onsets: &mut Vec<OnsetEvent>,
    ) {
        let measure = ctx.rhythms.measure;
        if self.measure_accent > 0.0
            && ctx.rhythms.measure_ratio > 0
            && measure.freq_hz > 0.0
            && measure.freq_hz.is_finite()
            && measure.phase.is_finite()
        {
            let dt = c.tick.saturating_sub(ctx.now_tick) as f32 / ctx.fs;
            let phase = measure.phase + TAU * measure.freq_hz * dt;
            // Weak, symmetric emphasis; no onset is scheduled by the measure.
            kick.strength *=
                1.0 + 0.35 * self.measure_accent * sanitize01(measure.confidence) * phase.cos();
        }
        if self.sustain_participation {
            if out_events.iter().any(|e| e.onset_tick == c.tick) {
                return;
            }
            if let Some(tone_id) = self.hold.tone_id.take() {
                out_cmds.push(ToneCmd::Off {
                    tone_id,
                    off_tick: c.tick,
                });
                self.active_notes = self.active_notes.saturating_sub(1);
            }
        }
        let tone_id = self.next_tone_id;
        phrase.select(self, tone_id);
        self.next_tone_id = self.next_tone_id.wrapping_add(1);
        if self.sustain_participation {
            self.hold.tone_id = Some(tone_id);
            self.hold.note_on_sent = true;
        }
        if let Some(gap) = &mut self.span.habituation {
            gap.on(c.tick, true);
        }
        out_cmds.push(ToneCmd::On { tone_id, kick });
        #[cfg(feature = "research")]
        if let Some(context) = &mut self.research.support_action {
            context.body = crate::life::support_action::Body::Unknown;
        }
        self.active_notes = self.active_notes.saturating_add(1);
        out_events.push(ToneOnEvent {
            tone_id,
            onset_tick: c.tick,
            participation_onset: true,
        });
        out_onsets.push(OnsetEvent {
            gate: c.gate,
            onset_tick: c.tick,
            strength: kick.strength,
        });
        let onset = OnsetContext {
            tone_id,
            tick: c.tick,
            gate: c.gate,
        };
        if !self.sustain_participation || self.span.fixed.is_some() {
            self.schedule_duration(onset, ctx, timing_grid, fixed_period);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn process_candidates(
        &mut self,
        ctx: &CoreTickCtx,
        candidates: &[CandidatePoint],
        timing_grid: &mut ThetaGrid,
        state: &CoreState,
        min_allowed_onset_tick: Option<Tick>,
        out_cmds: &mut Vec<ToneCmd>,
        out_events: &mut Vec<ToneOnEvent>,
        out_onsets: &mut Vec<OnsetEvent>,
    ) {
        let fixed_period = self.clock.fixed_period_ticks(ctx.fs);
        self.drain_note_offs(ctx.now_tick, out_cmds);
        let points = self.felt.take_points();
        let work = points.as_deref().unwrap_or(candidates);
        for c in work
            .iter()
            .filter(|c| c.tick >= ctx.now_tick && c.tick < ctx.frame_end)
        {
            if self.deliver_felt_candidate(
                ctx,
                candidates,
                c,
                state,
                fixed_period,
                out_cmds,
                out_events,
                out_onsets,
            ) {
                continue;
            }
            let phrase = PhraseReservation::at_opportunity(self, c.tick);
            self.drain_note_offs(c.tick, out_cmds);
            self.advance_span(c.tick);
            if state.is_alive {
                self.span_opportunity(c.tick, ctx.fs, out_cmds);
            }
            let span_allowed = self.span.habituation_allows_on();
            let synchronized =
                self.sustain_participation && matches!(self.clock, PhonationClock::Coupling(_));
            if synchronized {
                self.rest_resume(c.tick);
            }
            let rest_allowed = span_allowed && (!synchronized || self.span.fixed_allows_on());
            let live_tone = self.hold.tone_id.is_some();
            if synchronized && let Some(shape) = self.shape.as_mut() {
                shape.has_tone = live_tone;
                if shape.enabled {
                    shape.propose(
                        crate::life::shape_policy::Shape::Base,
                        c.tick,
                        !state.is_alive || !state.onset_allowed || !rest_allowed,
                    );
                    shape.veto_plan =
                        shape.state == crate::life::shape_policy::Shape::Connect && live_tone;
                }
            }
            let onset_before = out_onsets.len();
            #[cfg(test)]
            if synchronized {
                self.synchronized_counts[0] += 1;
            }
            let dt_sec = self.dt_for_candidate(c, ctx.fs);
            let allow_onset = min_allowed_onset_tick
                .map(|min_tick| c.tick >= min_tick)
                .unwrap_or(true);
            let input = IntervalInput {
                gate: c.gate,
                tick: c.tick,
                dt_sec,
                weight: 1.0,
            };
            let intentional = allow_onset
                && rest_allowed
                && state.is_alive
                && state.onset_allowed
                && self.hold.tone_id.is_some()
                && (self.uses_participation() || synchronized)
                && self.shape.as_mut().is_some_and(|s| s.veto_onset(c.tick));
            let trace_before = self.felt.trace_len();
            if allow_onset
                && rest_allowed
                && !intentional
                && state.onset_allowed
                && !self.sway_skips()
                && !self.body_holds(c.tick)
                && let Some(kick) = self.onset_rule.on_candidate(&input, state)
            {
                #[cfg(not(feature = "research"))]
                let allowed = true;
                #[cfg(feature = "research")]
                let allowed = self.support_allows_candidate(ctx, c, timing_grid, fixed_period);
                if allowed && self.felt.allow_candidate(c, kick, ctx) {
                    self.emit_candidate(
                        ctx,
                        c,
                        kick,
                        phrase,
                        timing_grid,
                        fixed_period,
                        out_cmds,
                        out_events,
                        out_onsets,
                    );
                }
            }
            self.felt.record_veto(c, ctx, trace_before);
            if synchronized {
                let sounded = out_onsets.len() > onset_before;
                #[cfg(test)]
                {
                    self.synchronized_counts[if sounded {
                        1
                    } else if intentional {
                        2
                    } else {
                        3
                    }] += 1;
                }
                if sounded && let Some(tie) = self.shape.as_mut().and_then(|s| s.tie.as_mut()) {
                    tie.pending_pitch = false;
                }
            }
            self.last_tick = Some(c.tick);
        }
        self.felt.restore_points(points);
        self.drain_note_offs(ctx.frame_end.saturating_sub(1), out_cmds);
    }

    /// Sort by (tick, gate) and drop duplicate (tick, gate) candidates.
    #[cfg(test)]
    fn merge_candidates(mut candidates: Vec<CandidatePoint>) -> Vec<CandidatePoint> {
        let mut merged = Vec::with_capacity(candidates.len());
        Self::merge_candidates_into(&mut merged, &mut candidates);
        merged
    }

    fn merge_candidates_into(out: &mut Vec<CandidatePoint>, candidates: &mut Vec<CandidatePoint>) {
        // Unstable sort: equal (tick, gate) keys are identical points, and it
        // avoids the stable sort's scratch allocation on the per-hop path.
        candidates.sort_unstable_by(|a, b| a.tick.cmp(&b.tick).then_with(|| a.gate.cmp(&b.gate)));
        out.clear();
        out.reserve(candidates.len());
        for candidate in candidates.drain(..) {
            if let Some(last) = out.last()
                && last.tick == candidate.tick
                && last.gate == candidate.gate
            {
                continue;
            }
            out.push(candidate);
        }
    }
}

#[cfg(feature = "research")]
impl PhonationEngine {
    pub(crate) fn support_held_active(&self) -> bool {
        self.research.support_held_enabled || self.research.support_action.is_some()
    }

    fn choose_held(
        &mut self,
        at: Tick,
        baseline: crate::life::support_action::Action,
    ) -> Option<crate::life::support_action::Action> {
        use crate::life::support_action::Action;
        if !self.support_held_active() {
            return Some(baseline);
        }
        let window = self.research.held_window.filter(|(tick, _)| *tick == at);
        let initial = !self.research.held_started && baseline == Action::Onset;
        if self.research.held_consumed == Some(at) || (window.is_none() && !initial) {
            return None;
        }
        self.research.held_started = true;
        self.research.held_consumed = Some(at);
        let next = window.map_or(self.research.held_next, |(_, end)| end);
        self.research.held_next = next;
        #[cfg(test)]
        {
            self.research.held_comparison = Some((at, next.unwrap_or(at)));
        }
        Some(
            self.research
                .support_action
                .as_ref()
                .map_or(baseline, |context| {
                    context.choose(at, next.unwrap_or(at), baseline)
                }),
        )
    }

    fn support_allows_candidate(
        &self,
        ctx: &CoreTickCtx,
        c: &CandidatePoint,
        timing_grid: &mut ThetaGrid,
        fixed_period: Option<f64>,
    ) -> bool {
        let Some(mut context) = self.research.support_action.clone() else {
            return true;
        };
        let Some(end) = Self::tick_for_gate_pos(c.gate as f64 + 1., ctx, timing_grid, fixed_period)
            .filter(|&end| end > c.tick)
        else {
            return true;
        };
        // Finite tones use the duration rule and the same gate map as materialization.
        if !self.sustain_participation {
            let Some(hold) = self.duration_rule.estimate_hold() else {
                return true;
            };
            let pos = c.gate as f64 + f64::from(hold);
            let expression = match &self.clock {
                PhonationClock::Coupling(clock)
                    if clock.research.expression.is_some_and(|e| {
                        c.tick >= (e.start * f64::from(ctx.fs)).round() as Tick
                    }) =>
                {
                    clock.expression_gate_tick(pos, ctx.fs)
                }
                _ => None,
            };
            let Some(off) =
                expression.or_else(|| Self::tick_for_gate_pos(pos, ctx, timing_grid, fixed_period))
            else {
                return true;
            };
            let Some(onset) = context.onset.as_mut() else {
                return true;
            };
            onset.envelope.onset = c.tick;
            onset.envelope = onset.envelope.with_release(off.max(c.tick));
        }
        context.replace = self.sustain_participation;
        context.allow_release = false;
        context.choose(c.tick, end, crate::life::support_action::Action::Onset)
            == crate::life::support_action::Action::Onset
    }
}

#[cfg(test)]
#[path = "phonation_engine_tests.rs"]
mod tests;
